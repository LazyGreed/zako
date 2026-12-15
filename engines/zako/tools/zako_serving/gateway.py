"""Tier-A/B decoupled heterogeneous cluster router (zako-gateway) for Zako.

Routes OpenAI-compatible inference traffic across heterogeneous backend nodes
(e.g. fast low-latency GPU tier vs. high-capacity long-context tier) with:
- Tier-A context-length & saturation routing
- Tier-B prefix-sticky Highest Random Weight (HRW) rendezvous hashing for CoW KV reuse
- Automatic pre-response failover and background health/model probing
- Full AccessController RBAC, quota enforcement, and Admin API integration

Zero external dependencies: imports only Python stdlib and `.access_control`.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import parse_qs, unquote, urlsplit

from .access_control import (
    AccessControlError,
    AccessController,
    AuthContext,
    RequestLease,
    calculate_model_resources,
)
from .web_access import authorize_page, filter_documentation
from .model_discovery import public_model, positive_int
from .http_transport import drain_request_body, read_json_body, validate_request_framing, send_inference_cors
from .operator_api import handle_operator_read, handle_operator_write
from .telemetry import collect_system_resources

__all__ = [
    "BackendNode",
    "ClusterSaturatedError",
    "parse_node_spec",
    "extract_prefix_key",
    "estimate_prompt_tokens",
    "ClusterRouter",
    "ZakoGatewayServer",
    "make_gateway_handler",
    "create_gateway_server",
]

_VALID_TIERS = frozenset({"fast", "capacity", "auto"})
_TRUTHY_STR = frozenset({"1", "true", "yes", "on"})
_FALSY_STR = frozenset({"0", "false", "no", "off"})
_CODE_SYMBOL_CHARS = frozenset("{}[]();:<>/*=+-_\\|&^%$#@~`\"'")


class ClusterSaturatedError(RuntimeError):
    """Raised when all eligible backend nodes are at max_concurrent capacity."""


@dataclass
class BackendNode:
    """Configuration and live health/load state for a single Zako backend node."""

    name: str
    url: str
    tier: str = "auto"
    max_ctx: int = 262144
    max_concurrent: int = 8
    models: List[str] = field(default_factory=lambda: ["*"])
    weight: int = 1
    api_key: Optional[str] = None
    enabled: bool = True

    # Runtime state
    healthy: bool = True
    last_rtt_ms: Optional[float] = None
    active_requests: int = 0
    total_requests: int = 0
    total_errors: int = 0
    discovered_models: List[str] = field(default_factory=list)
    discovered_metadata: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    last_check_ts: float = 0.0
    last_error: Optional[str] = None

    # Live telemetry & dynamic cluster lifecycle
    vram_total_mib: float = 0.0
    vram_free_mib: float = 0.0
    ram_available_mib: float = 0.0
    queue_depth: int = 0
    draining: bool = False
    operator_hold: bool = False
    operator_weight: Optional[int] = None
    operator_concurrency_cap: Optional[int] = None

    last_heartbeat_at: Optional[float] = None
    heartbeat_ttl_s: float = 20.0
    system_resources: Optional[Dict[str, Any]] = None

    # Per-node performance & prefix-cache metrics
    total_requests_completed: int = 0
    total_completion_tokens: int = 0
    total_decode_s: float = 0.0
    total_ttft_ms: float = 0.0
    ttft_samples: int = 0
    cache_hits: int = 0
    cache_lookups: int = 0
    _recent_prefixes: collections.OrderedDict = field(
        default_factory=collections.OrderedDict, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        self.name = str(self.name).strip()
        if not self.name:
            raise ValueError("BackendNode.name must be a non-empty string")
        raw_url = str(self.url).strip().rstrip("/")
        if not raw_url:
            raise ValueError("BackendNode.url must be a non-empty URL")
        parsed = urlsplit(raw_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Invalid BackendNode.url: {self.url!r}")
        self.url = raw_url

        self.tier = str(self.tier or "auto").strip().lower()
        if self.tier not in _VALID_TIERS:
            raise ValueError(
                f"Invalid tier {self.tier!r}; expected one of {sorted(_VALID_TIERS)}"
            )

        if isinstance(self.max_ctx, bool) or int(self.max_ctx) < 1:
            raise ValueError("BackendNode.max_ctx must be a positive integer")
        self.max_ctx = int(self.max_ctx)

        if isinstance(self.max_concurrent, bool) or int(self.max_concurrent) < 1:
            raise ValueError("BackendNode.max_concurrent must be a positive integer")
        self.max_concurrent = int(self.max_concurrent)

        if isinstance(self.weight, bool) or int(self.weight) < 1:
            raise ValueError("BackendNode.weight must be a positive integer")
        self.weight = int(self.weight)

        if not self.models:
            self.models = ["*"]
        else:
            self.models = [str(m).strip() for m in self.models if str(m).strip()] or ["*"]

        if self.api_key is not None:
            cleaned_key = str(self.api_key).strip()
            self.api_key = cleaned_key if cleaned_key else None

        self.enabled = bool(self.enabled)

    @property
    def effective_weight(self) -> int:
        return self.operator_weight if self.operator_weight is not None else self.weight

    @property
    def effective_concurrency(self) -> int:
        return min(self.max_concurrent, self.operator_concurrency_cap) if self.operator_concurrency_cap is not None else self.max_concurrent

    def context_limit(self, model: str) -> int:
        info = self.discovered_metadata.get(model) or {}
        value = positive_int(info.get("context_window"))
        return min(self.max_ctx, value) if value else self.max_ctx

    def supports_model(self, model: str) -> bool:
        """Return True if this node can serve the requested model ID."""
        if not model or not str(model).strip():
            return True
        target = str(model).strip()
        if "*" in self.models:
            return True
        if target in self.models:
            return True
        if target in self.discovered_models:
            return True
        return False

    def to_dict(self) -> Dict[str, Any]:
        """Serialize node metadata and live runtime status without exposing api_key."""
        return {
            "name": self.name,
            "url": self.url,
            "tier": self.tier,
            "max_ctx": self.max_ctx,
            "max_concurrent": self.max_concurrent,
            "models": list(self.models),
            "weight": self.weight,
            "has_api_key": self.api_key is not None,
            "enabled": self.enabled,
            "healthy": self.healthy,
            "last_rtt_ms": round(self.last_rtt_ms, 2) if self.last_rtt_ms is not None else None,
            "active_requests": self.active_requests,
            "total_requests": self.total_requests,
            "total_errors": self.total_errors,
            "discovered_models": list(self.discovered_models),
            "last_check_ts": self.last_check_ts,
            "last_error": self.last_error,
            "vram_total_mib": round(float(self.vram_total_mib), 2),
            "vram_free_mib": round(float(self.vram_free_mib), 2),
            "ram_available_mib": round(float(self.ram_available_mib), 2),
            "queue_depth": self.queue_depth,
            "draining": self.draining,
            "operator_hold": self.operator_hold,
            "operator_weight": self.operator_weight,
            "operator_concurrency_cap": self.operator_concurrency_cap,
            "effective_weight": self.effective_weight,
            "effective_concurrency": self.effective_concurrency,
            "last_heartbeat_at": self.last_heartbeat_at,
            "system_resources": dict(self.system_resources) if isinstance(self.system_resources, dict) else None,
            "utilization": round(self.active_requests / max(1, self.effective_concurrency), 4),
            "avg_tps": (
                round(self.total_completion_tokens / self.total_decode_s, 2)
                if self.total_decode_s > 0
                else 0.0
            ),
            "avg_ttft_ms": (
                round(self.total_ttft_ms / self.ttft_samples, 2)
                if self.ttft_samples > 0
                else 0.0
            ),
            "cache_hit_rate": (
                round(self.cache_hits / self.cache_lookups, 4)
                if self.cache_lookups > 0
                else 0.0
            ),
        }


def _parse_bool_str(key: str, raw: str) -> bool:
    low = raw.strip().lower()
    if low in _TRUTHY_STR:
        return True
    if low in _FALSY_STR:
        return False
    raise ValueError(f"Invalid boolean value for '{key}': {raw!r}")


def parse_node_spec(spec: str) -> BackendNode:
    """Parse comma-separated `key=val` backend node spec into a BackendNode.

    Example:
        name=ftc,url=http://100.64.0.2:8989,tier=fast,max_ctx=32768,max_concurrent=4
    """
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("Node spec must be a non-empty string")

    raw_fields: Dict[str, str] = {}
    for token in spec.split(","):
        part = token.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Malformed node spec segment (expected key=value): {part!r}")
        k, v = part.split("=", 1)
        key = k.strip().lower()
        val = v.strip()
        if not key:
            raise ValueError(f"Empty key in node spec segment: {part!r}")
        raw_fields[key] = val

    allowed_keys = {
        "name",
        "url",
        "tier",
        "max_ctx",
        "max_concurrent",
        "models",
        "weight",
        "api_key",
        "enabled",
    }
    unknown = set(raw_fields.keys()) - allowed_keys
    if unknown:
        raise ValueError(f"Unknown node spec key(s): {', '.join(sorted(unknown))}")

    if "name" not in raw_fields or not raw_fields["name"]:
        raise ValueError("Node spec requires 'name'")
    if "url" not in raw_fields or not raw_fields["url"]:
        raise ValueError("Node spec requires 'url'")

    kwargs: Dict[str, Any] = {
        "name": raw_fields["name"],
        "url": raw_fields["url"],
    }
    if "tier" in raw_fields:
        kwargs["tier"] = raw_fields["tier"]
    if "max_ctx" in raw_fields:
        kwargs["max_ctx"] = int(raw_fields["max_ctx"])
    if "max_concurrent" in raw_fields:
        kwargs["max_concurrent"] = int(raw_fields["max_concurrent"])
    if "weight" in raw_fields:
        kwargs["weight"] = int(raw_fields["weight"])
    if "api_key" in raw_fields:
        kwargs["api_key"] = raw_fields["api_key"] or None
    if "enabled" in raw_fields:
        kwargs["enabled"] = _parse_bool_str("enabled", raw_fields["enabled"])
    if "models" in raw_fields:
        sep = "|" if "|" in raw_fields["models"] else ";"
        parsed_models = [m.strip() for m in raw_fields["models"].split(sep) if m.strip()]
        kwargs["models"] = parsed_models or ["*"]

    return BackendNode(**kwargs)


def _node_from_json(payload: Dict[str, Any]) -> BackendNode:
    """Build a BackendNode from a JSON object (used by config files and Admin API)."""
    if not isinstance(payload, dict):
        raise ValueError("Node definition must be a JSON object")
    if "name" not in payload or not str(payload.get("name") or "").strip():
        raise ValueError("Field 'name' is required")
    if "url" not in payload or not str(payload.get("url") or "").strip():
        raise ValueError("Field 'url' is required")

    models_raw = payload.get("models")
    if models_raw is None:
        models = ["*"]
    elif isinstance(models_raw, str):
        models = [m.strip() for m in models_raw.split(",") if m.strip()] or ["*"]
    elif isinstance(models_raw, list):
        models = [str(m).strip() for m in models_raw if str(m).strip()] or ["*"]
    else:
        raise ValueError("Field 'models' must be a list of strings")

    return BackendNode(
        name=str(payload["name"]),
        url=str(payload["url"]),
        tier=str(payload.get("tier", "auto")),
        max_ctx=int(payload.get("max_ctx", 262144)),
        max_concurrent=int(payload.get("max_concurrent", 8)),
        models=models,
        weight=int(payload.get("weight", 1)),
        api_key=payload.get("api_key"),
        enabled=bool(payload.get("enabled", True)),
        vram_total_mib=float(payload.get("vram_total_mib", 0.0) or 0.0),
        vram_free_mib=float(payload.get("vram_free_mib", 0.0) or 0.0),
        ram_available_mib=float(payload.get("ram_available_mib", 0.0) or 0.0),
        queue_depth=max(0, int(payload.get("queue_depth", 0) or 0)),
        heartbeat_ttl_s=float(payload.get("heartbeat_ttl_s", 20.0) or 20.0),
        system_resources=(
            dict(payload["system_resources"])
            if isinstance(payload.get("system_resources"), dict)
            else None
        ),
    )


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return ""


def extract_prefix_key(body: Dict[str, Any], *, max_chars: int = 2048) -> str:
    """Build a deterministic prefix key from model + early messages/prompt.

    Multi-turn conversations and shared system prompts produce the same prefix
    key so Tier-B HRW hashing pins them to the same backend for CoW KV reuse.
    Even when a shared system prompt exceeds `max_chars`, a short discriminator
    from the first user turn (up to 256 chars) and/or `body["user"]` is
    appended so distinct conversations spread across nodes while multi-turn
    follow-ups of the same conversation remain sticky.
    """
    if not isinstance(body, dict) or max_chars <= 0:
        return ""

    model = str(body.get("model") or "").strip()
    chunks: List[str] = []
    acc = 0
    first_user_text = ""

    raw_messages = body.get("messages")
    if isinstance(raw_messages, list) and raw_messages:
        for msg in raw_messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "").strip()
            text = _extract_message_text(msg.get("content"))
            if not first_user_text and role.lower() == "user" and text:
                first_user_text = text[:256]
            if acc < max_chars:
                seg = f"{role}:{text}\n"
                chunks.append(seg)
                acc += len(seg)
            elif first_user_text:
                break
    elif "prompt" in body and body["prompt"] is not None:
        raw_prompt = body["prompt"]
        if isinstance(raw_prompt, str):
            chunks.append(raw_prompt[:max_chars])
        elif isinstance(raw_prompt, list):
            for item in raw_prompt:
                if isinstance(item, str):
                    chunks.append(item)
                    acc += len(item)
                    if acc >= max_chars:
                        break

    prefix_text = "".join(chunks)[:max_chars]
    if not prefix_text:
        return ""

    session_user = str(body.get("user") or "").strip()[:256]
    disc_parts: List[str] = []
    if session_user:
        disc_parts.append(f"uid:{session_user}")
    if first_user_text:
        disc_parts.append(f"u0:{first_user_text}")
    if disc_parts:
        return f"{model}|{prefix_text}|{'|'.join(disc_parts)}"
    return f"{model}|{prefix_text}"


def _estimate_text_tokens(text: str) -> float:
    """Script-aware token estimator for multilingual (Khmer/CJK), code, and ASCII prose."""
    if not text:
        return 0.0
    total = 0.0
    code_syms = _CODE_SYMBOL_CHARS
    for ch in text:
        if ord(ch) >= 0x80:
            total += 1.0
        elif ch.isdigit() or ch in code_syms:
            total += 0.4
        else:
            total += 0.25
    return total


def estimate_prompt_tokens(body: Dict[str, Any]) -> int:
    """Fast script-aware prompt token estimator for routing and quotas."""
    if not isinstance(body, dict):
        return 0
    total = 0.0
    has_content = False
    raw_messages = body.get("messages")
    if isinstance(raw_messages, list):
        for msg in raw_messages:
            if not isinstance(msg, dict):
                continue
            has_content = True
            total += 4.0  # per-message framing overhead
            role = str(msg.get("role") or "")
            if role:
                total += _estimate_text_tokens(role)
            content_text = _extract_message_text(msg.get("content"))
            if content_text:
                total += _estimate_text_tokens(content_text)
            tool_calls = msg.get("tool_calls")
            if tool_calls:
                try:
                    total += _estimate_text_tokens(json.dumps(tool_calls, ensure_ascii=False))
                except Exception:
                    pass
    elif "prompt" in body and body["prompt"] is not None:
        raw_prompt = body["prompt"]
        if isinstance(raw_prompt, str):
            if raw_prompt:
                has_content = True
                total += _estimate_text_tokens(raw_prompt)
        elif isinstance(raw_prompt, list):
            for item in raw_prompt:
                if isinstance(item, str):
                    if item:
                        has_content = True
                        total += _estimate_text_tokens(item)
                elif isinstance(item, list):
                    # Token-ID list
                    return len(item)
    tools = body.get("tools")
    if isinstance(tools, list) and tools:
        try:
            serialized_tools = json.dumps(tools, ensure_ascii=False)
            if serialized_tools:
                has_content = True
                total += _estimate_text_tokens(serialized_tools)
        except Exception:
            pass
    if not has_content or total <= 0.0:
        return 0
    return max(1, int(math.ceil(total)))


def _open_http_connection(
    url: str, timeout: float
) -> Tuple[http.client.HTTPConnection, str]:
    """Open an HTTPConnection or HTTPSConnection for `url` and return (conn, base_path)."""
    parsed = urlsplit(url)
    host = parsed.hostname
    if not host:
        raise ValueError(f"URL missing hostname: {url!r}")
    port = parsed.port
    base_path = parsed.path.rstrip("/")
    if parsed.scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            host, port=port, timeout=timeout
        )
    else:
        conn = http.client.HTTPConnection(host, port=port, timeout=timeout)
    return conn, base_path


class ClusterRouter:
    """Thread-safe Tier-A/B cluster router with health probing and HRW stickiness."""

    def __init__(
        self,
        nodes: Optional[List[BackendNode]] = None,
        *,
        fast_ctx_threshold: int = 32768,
        health_interval_s: float = 10.0,
        probe_timeout_s: float = 3.0,
        strict_node_concurrency: bool = True,
        worker_secret: str = "",
    ) -> None:
        self._lock = threading.RLock()
        self._nodes: Dict[str, BackendNode] = {}
        self._node_policies: Dict[str, Dict[str, Any]] = {}
        self.fast_ctx_threshold = max(1, int(fast_ctx_threshold))
        self.health_interval_s = max(0.5, float(health_interval_s))
        self.probe_timeout_s = max(0.2, float(probe_timeout_s))
        self.strict_node_concurrency = bool(strict_node_concurrency)
        self.worker_secret = str(worker_secret or "")

        self._stop_event = threading.Event()
        self._health_thread: Optional[threading.Thread] = None

        if nodes:
            for node in nodes:
                self.add_node(node)

    # ------------------------------------------------------------------
    # Node CRUD & Status
    # ------------------------------------------------------------------

    def _apply_node_policy(self, node: BackendNode) -> None:
        policy = self._node_policies.get(node.name, {})
        node.operator_hold = bool(policy.get("hold", False))
        node.operator_weight = policy.get("weight")
        node.operator_concurrency_cap = policy.get("concurrency_cap")

    def load_node_policies(self, policies: Dict[str, Dict[str, Any]]) -> None:
        with self._lock:
            self._node_policies = dict(policies)
            for node in self._nodes.values():
                self._apply_node_policy(node)

    def set_node_policy(self, name: str, policy: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        with self._lock:
            previous = self._node_policies.get(name)
            if previous is None or policy.get("updated_at", 0) >= previous.get("updated_at", 0):
                self._node_policies[name] = dict(policy)
            node = self._nodes.get(name)
            if node is None:
                return None
            self._apply_node_policy(node)
            return node.to_dict()

    def add_node(self, node: BackendNode) -> Dict[str, Any]:
        if not isinstance(node, BackendNode):
            raise TypeError("node must be a BackendNode instance")
        with self._lock:
            if node.name in self._nodes:
                raise ValueError(f"Node '{node.name}' already exists")
            self._apply_node_policy(node)
            self._nodes[node.name] = node
            return node.to_dict()

    def register_node(self, node: BackendNode) -> Dict[str, Any]:
        if not isinstance(node, BackendNode):
            raise TypeError("node must be a BackendNode instance")
        with self._lock:
            existing = self._nodes.get(node.name)
            node.healthy = True
            node.draining = False
            node.last_heartbeat_at = time.time()
            node.last_error = None
            if existing is not None:
                node.active_requests = existing.active_requests
                node.total_requests = existing.total_requests
                node.total_errors = existing.total_errors
                node.total_requests_completed = existing.total_requests_completed
                node.total_completion_tokens = existing.total_completion_tokens
                node.total_decode_s = existing.total_decode_s
                node.total_ttft_ms = existing.total_ttft_ms
                node.ttft_samples = existing.ttft_samples
                node.cache_hits = existing.cache_hits
                node.cache_lookups = existing.cache_lookups
                node._recent_prefixes = existing._recent_prefixes
                if not node.discovered_models and existing.discovered_models:
                    node.discovered_models = list(existing.discovered_models)
                node.discovered_metadata = dict(existing.discovered_metadata)
                if node.system_resources is None and isinstance(existing.system_resources, dict):
                    node.system_resources = dict(existing.system_resources)
            self._apply_node_policy(node)
            self._nodes[node.name] = node
            return node.to_dict()

    def heartbeat_node(
        self,
        name: str,
        *,
        active_requests: Optional[int] = None,
        queue_depth: Optional[int] = None,
        vram_total_mib: Optional[float] = None,
        vram_free_mib: Optional[float] = None,
        ram_available_mib: Optional[float] = None,
        models: Optional[List[str]] = None,
        draining: Optional[bool] = None,
        system_resources: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            node = self._nodes.get(name)
            if node is None:
                return None
            if active_requests is not None:
                node.active_requests = max(0, int(active_requests))
            if queue_depth is not None:
                node.queue_depth = max(0, int(queue_depth))
            if vram_total_mib is not None:
                node.vram_total_mib = max(0.0, float(vram_total_mib))
            if vram_free_mib is not None:
                node.vram_free_mib = max(0.0, float(vram_free_mib))
            if ram_available_mib is not None:
                node.ram_available_mib = max(0.0, float(ram_available_mib))
            if models is not None:
                cleaned = [str(m).strip() for m in models if str(m).strip()]
                node.discovered_models = cleaned
                if node.models != ["*"] and cleaned:
                    node.models = cleaned
            if draining is not None:
                node.draining = bool(draining)
            if isinstance(system_resources, dict):
                node.system_resources = dict(system_resources)
            node.last_heartbeat_at = time.time()
            if not node.draining:
                node.healthy = True
                node.last_error = None
            return node.to_dict()

    def drain_node(self, name: str, draining: bool = True) -> Optional[Dict[str, Any]]:
        with self._lock:
            node = self._nodes.get(name)
            if node is None:
                return None
            node.draining = bool(draining)
            return node.to_dict()

    def record_node_metrics(
        self,
        name: str,
        *,
        ttft_ms: float = 0.0,
        decode_s: float = 0.0,
        completion_tokens: int = 0,
        prefix_key: str = "",
    ) -> None:
        with self._lock:
            node = self._nodes.get(name)
            if node is None:
                return
            node.total_requests_completed += 1
            if completion_tokens > 0:
                node.total_completion_tokens += int(completion_tokens)
            if decode_s > 0.0:
                node.total_decode_s += float(decode_s)
            if ttft_ms > 0.0:
                node.total_ttft_ms += float(ttft_ms)
                node.ttft_samples += 1
            if prefix_key:
                node.cache_lookups += 1
                if prefix_key in node._recent_prefixes:
                    node.cache_hits += 1
                    node._recent_prefixes.move_to_end(prefix_key)
                else:
                    node._recent_prefixes[prefix_key] = True
                    while len(node._recent_prefixes) > 256:
                        node._recent_prefixes.popitem(last=False)

    def remove_node(self, name: str) -> bool:
        with self._lock:
            return self._nodes.pop(name, None) is not None

    def get_node(self, name: str) -> Optional[BackendNode]:
        with self._lock:
            return self._nodes.get(name)

    def list_nodes(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [n.to_dict() for n in self._nodes.values()]

    def get_cluster_status(self) -> Dict[str, Any]:
        with self._lock:
            nodes_list = list(self._nodes.values())
            healthy_count = sum(1 for n in nodes_list if n.enabled and n.healthy)
            active_total = sum(n.active_requests for n in nodes_list)
            total_reqs = sum(n.total_requests for n in nodes_list)
            total_errs = sum(n.total_errors for n in nodes_list)
            return {
                "fast_ctx_threshold": self.fast_ctx_threshold,
                "health_interval_s": self.health_interval_s,
                "strict_node_concurrency": self.strict_node_concurrency,
                "total_nodes": len(nodes_list),
                "healthy_nodes": healthy_count,
                "eligible_nodes": sum(1 for n in nodes_list if n.enabled and n.healthy and not n.draining and not n.operator_hold),
                "held_nodes": sum(1 for n in nodes_list if n.operator_hold),
                "active_requests": active_total,
                "total_requests": total_reqs,
                "total_errors": total_errs,
                "nodes": [n.to_dict() for n in nodes_list],
            }

    # ------------------------------------------------------------------
    # Tier-A + Tier-B Selection & Load Accounting
    # ------------------------------------------------------------------

    @staticmethod
    def _hrw_score(prefix_key: str, node: BackendNode) -> float:
        digest = hashlib.sha256(f"{prefix_key}:{node.name}".encode("utf-8")).digest()
        # Uniform in (0, 1] scaled by effective weight / (1 + eff_load)
        unit = (int.from_bytes(digest[:8], "big") + 1) / float((1 << 64) + 1)
        eff_load = max(0, node.active_requests) + max(0, node.queue_depth)
        return unit * (float(node.effective_weight) / float(1 + eff_load))

    def select_node(
        self,
        *,
        model: str = "",
        prompt_tokens_est: int = 0,
        max_tokens: int = 0,
        prefix_key: str = "",
        exclude: Optional[Set[str]] = None,
    ) -> Tuple[BackendNode, str]:
        """Select the best backend node using Tier-A context/saturation + Tier-B HRW."""
        excluded = exclude or set()
        prompt_est = max(0, int(prompt_tokens_est))
        output_est = max(0, int(max_tokens))
        required_ctx = prompt_est + output_est

        with self._lock:
            eligible = [
                n
                for n in self._nodes.values()
                if n.enabled
                and n.healthy
                and not n.draining
                and not n.operator_hold
                and n.name not in excluded
                and n.supports_model(model)
            ]
            if not eligible:
                raise LookupError("No healthy backend nodes available")

            ctx_capable = [n for n in eligible if required_ctx <= n.context_limit(model)]
            if not ctx_capable:
                raise LookupError("No healthy backend supports requested context length")

            non_saturated = [
                n for n in ctx_capable if n.active_requests < n.effective_concurrency
            ]
            if not non_saturated:
                if self.strict_node_concurrency:
                    raise ClusterSaturatedError(
                        "All eligible backend nodes are at max_concurrent capacity"
                    )
                pool = [n for n in ctx_capable if n.operator_concurrency_cap is None
                        or n.active_requests < n.operator_concurrency_cap]
                if not pool:
                    raise ClusterSaturatedError("All eligible nodes reached operator concurrency caps")
                saturated_fallback = True
            else:
                pool = non_saturated
                saturated_fallback = False

            ctx_overflow = required_ctx > self.fast_ctx_threshold
            if ctx_overflow:
                tier_order = ("capacity", "auto", "fast")
            else:
                tier_order = ("fast", "auto", "capacity")

            chosen_tier = ""
            tier_candidates: List[BackendNode] = []
            for tier_name in tier_order:
                cands = [n for n in pool if n.tier == tier_name]
                if cands:
                    chosen_tier = tier_name
                    tier_candidates = cands
                    break

            assert tier_candidates, "pool was non-empty so at least one tier must match"

            if prefix_key:
                chosen = max(
                    tier_candidates,
                    key=lambda n: (self._hrw_score(prefix_key, n), n.name),
                )
                strategy_tag = "sticky"
            else:
                chosen = min(
                    tier_candidates,
                    key=lambda n: (
                        float(1 + max(0, n.active_requests) + max(0, n.queue_depth)) / float(n.effective_weight),
                        max(0, n.active_requests) + max(0, n.queue_depth),
                        n.last_rtt_ms if n.last_rtt_ms is not None else 0.0,
                        n.name,
                    ),
                )
                strategy_tag = "least_loaded"

            if excluded:
                reason = f"failover:{chosen_tier}"
            elif ctx_overflow:
                reason = f"tier:{chosen_tier}+ctx_overflow"
            elif chosen_tier != tier_order[0]:
                reason = f"spill:{chosen_tier}+{strategy_tag}"
            elif saturated_fallback:
                reason = f"tier:{chosen_tier}+saturated"
            else:
                reason = f"tier:{chosen_tier}+{strategy_tag}"

            return chosen, reason

    def select_and_acquire_node(
        self,
        *,
        model: str = "",
        prompt_tokens_est: int = 0,
        max_tokens: int = 0,
        prefix_key: str = "",
        exclude: Optional[Set[str]] = None,
    ) -> Tuple[BackendNode, str]:
        """Atomically select a backend node and reserve an active slot under one lock."""
        with self._lock:
            chosen, reason = self.select_node(
                model=model,
                prompt_tokens_est=prompt_tokens_est,
                max_tokens=max_tokens,
                prefix_key=prefix_key,
                exclude=exclude,
            )
            chosen.active_requests += 1
            return chosen, reason

    def acquire_node(self, node_name: str) -> None:
        with self._lock:
            node = self._nodes.get(node_name)
            if node is not None:
                node.active_requests += 1

    def release_node(self, node_name: str, *, ok: bool = True) -> None:
        with self._lock:
            node = self._nodes.get(node_name)
            if node is not None:
                node.active_requests = max(0, node.active_requests - 1)
                node.total_requests += 1
                if not ok:
                    node.total_errors += 1

    def mark_unhealthy(self, node_name: str, error: Optional[str] = None) -> None:
        with self._lock:
            node = self._nodes.get(node_name)
            if node is not None:
                node.healthy = False
                node.last_check_ts = time.time()
                if error:
                    node.last_error = error

    # ------------------------------------------------------------------
    # Health & Model Probing
    # ------------------------------------------------------------------

    def probe_node(self, node: BackendNode) -> bool:
        """Probe GET <url>/health and GET <url>/v1/models on a backend node."""
        headers: Dict[str, str] = {"Accept": "application/json"}
        if node.api_key:
            headers["Authorization"] = f"Bearer {node.api_key}"
        if self.worker_secret:
            headers["X-Zako-Worker-Secret"] = self.worker_secret

        t0 = time.monotonic()
        healthy = False
        rtt_ms: Optional[float] = None
        last_error: Optional[str] = None
        discovered: Optional[List[str]] = None
        discovered_metadata: Optional[Dict[str, Dict[str, Any]]] = None
        probed_sys_res: Optional[Dict[str, Any]] = None

        conn: Optional[http.client.HTTPConnection] = None
        try:
            conn, base_path = _open_http_connection(node.url, timeout=self.probe_timeout_s)
            conn.request("GET", f"{base_path}/health", headers=headers)
            resp = conn.getresponse()
            raw_health = resp.read()
            rtt_ms = (time.monotonic() - t0) * 1000.0
            if 200 <= resp.status < 300:
                healthy = True
                try:
                    parsed_health = json.loads(raw_health.decode("utf-8"))
                    if isinstance(parsed_health, dict) and isinstance(
                        parsed_health.get("system_resources"), dict
                    ):
                        probed_sys_res = dict(parsed_health["system_resources"])
                except Exception:
                    pass
            else:
                last_error = f"HTTP {resp.status} from /health"
        except Exception as exc:
            last_error = str(exc)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

        if healthy:
            mconn: Optional[http.client.HTTPConnection] = None
            try:
                mconn, base_path = _open_http_connection(
                    node.url, timeout=self.probe_timeout_s
                )
                mconn.request("GET", f"{base_path}/v1/models", headers=headers)
                mresp = mconn.getresponse()
                raw = mresp.read()
                if 200 <= mresp.status < 300:
                    parsed = json.loads(raw.decode("utf-8"))
                    data = parsed.get("data") if isinstance(parsed, dict) else None
                    if isinstance(data, list):
                        ids = [
                            str(item["id"]).strip()
                            for item in data
                            if isinstance(item, dict) and item.get("id")
                        ]
                        discovered = ids
                        discovered_metadata = {
                            str(item["id"]).strip(): public_model(item)
                            for item in data if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip()
                        }
            except Exception:
                pass
            finally:
                if mconn is not None:
                    try:
                        mconn.close()
                    except Exception:
                        pass

        now = time.time()
        with self._lock:
            node.healthy = healthy
            node.last_rtt_ms = rtt_ms
            node.last_check_ts = now
            node.last_error = last_error
            if discovered is not None:
                node.discovered_models = discovered
                node.discovered_metadata = discovered_metadata or {}
            if probed_sys_res is not None:
                node.system_resources = probed_sys_res
        return healthy

    def probe_all(self) -> List[Dict[str, Any]]:
        with self._lock:
            nodes = list(self._nodes.values())
        now = time.time()
        for node in nodes:
            if not node.enabled:
                continue
            with self._lock:
                hb_at = node.last_heartbeat_at
                hb_ttl = node.heartbeat_ttl_s
            if hb_at is not None and (now - hb_at) > hb_ttl:
                with self._lock:
                    node.healthy = False
                    node.last_check_ts = now
                    node.last_error = "heartbeat expired"
                continue
            self.probe_node(node)
        with self._lock:
            return [n.to_dict() for n in self._nodes.values()]

    def _health_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.probe_all()
            except Exception:
                pass
            self._stop_event.wait(self.health_interval_s)

    def start_health_loop(self) -> None:
        with self._lock:
            if self._health_thread is not None and self._health_thread.is_alive():
                return
            self._stop_event.clear()
            self._health_thread = threading.Thread(
                target=self._health_loop,
                name="zako-gateway-health",
                daemon=True,
            )
            self._health_thread.start()

    def stop_health_loop(self) -> None:
        self._stop_event.set()
        thread = self._health_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._health_thread = None

    def fetch_live_models(self, node: BackendNode) -> List[Dict[str, Any]]:
        """Query GET <url>/v1/models on a node and return model objects."""
        headers: Dict[str, str] = {"Accept": "application/json"}
        if node.api_key:
            headers["Authorization"] = f"Bearer {node.api_key}"
        if self.worker_secret:
            headers["X-Zako-Worker-Secret"] = self.worker_secret
        conn: Optional[http.client.HTTPConnection] = None
        try:
            conn, base_path = _open_http_connection(node.url, timeout=self.probe_timeout_s)
            conn.request("GET", f"{base_path}/v1/models", headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            if 200 <= resp.status < 300:
                parsed = json.loads(raw.decode("utf-8"))
                data = parsed.get("data") if isinstance(parsed, dict) else None
                if isinstance(data, list):
                    entries = [
                        item for item in data if isinstance(item, dict) and item.get("id")
                    ]
                    with self._lock:
                        node.discovered_models = [str(e["id"]).strip() for e in entries]
                        node.discovered_metadata = {str(e["id"]).strip(): public_model(e) for e in entries if isinstance(e.get("id"),str)}
                    return entries
        except Exception:
            pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        return []


# ----------------------------------------------------------------------
# HTTP Gateway Server
# ----------------------------------------------------------------------


class ZakoGatewayServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128


def _extract_usage_from_obj(obj: Any) -> Tuple[Optional[int], Optional[int]]:
    if not isinstance(obj, dict):
        return None, None
    usage = obj.get("usage")
    if not isinstance(usage, dict):
        return None, None
    pt = usage.get("prompt_tokens")
    ct = usage.get("completion_tokens")
    p_val = int(pt) if isinstance(pt, (int, float)) and not isinstance(pt, bool) else None
    c_val = int(ct) if isinstance(ct, (int, float)) and not isinstance(ct, bool) else None
    return p_val, c_val


def make_gateway_handler(
    router: ClusterRouter,
    access_controller: Optional[AccessController] = None,
    *,
    upstream_timeout_s: float = 300.0,
    worker_secret: str = "",
) -> type[BaseHTTPRequestHandler]:
    """Construct a BaseHTTPRequestHandler bound to `router` and `access_controller`."""

    if access_controller is not None:
        router.load_node_policies(access_controller.list_node_policies())
    effective_worker_secret = str(worker_secret or router.worker_secret or "")
    web_dir = Path(__file__).resolve().parent / "web"
    ui_assets: Dict[str, Tuple[str, str]] = {
        "/": ("chat_ui.html", "text/html; charset=utf-8"),
        "/index.html": ("chat_ui.html", "text/html; charset=utf-8"),
        "/chat": ("chat_ui.html", "text/html; charset=utf-8"),
        "/chat.css": ("chat_ui.css", "text/css; charset=utf-8"),
        "/chat_ui.css": ("chat_ui.css", "text/css; charset=utf-8"),
        "/chat.js": ("chat_ui.js", "application/javascript; charset=utf-8"),
        "/chat_ui.js": ("chat_ui.js", "application/javascript; charset=utf-8"),
        "/favicon.svg": ("favicon.svg", "image/svg+xml"),
        "/favicon.ico": ("favicon.svg", "image/svg+xml"),
        "/admin": ("admin_ui.html", "text/html; charset=utf-8"),
        "/admin/": ("admin_ui.html", "text/html; charset=utf-8"),
        "/admin/admin_ui.css": ("admin_ui.css", "text/css; charset=utf-8"),
        "/admin/admin_ui.js": ("admin_ui.js", "application/javascript; charset=utf-8"),
        "/account": ("account_ui.html", "text/html; charset=utf-8"),
        "/account/": ("account_ui.html", "text/html; charset=utf-8"),
        "/account/account_ui.css": ("account_ui.css", "text/css; charset=utf-8"),
        "/account/account_ui.js": ("account_ui.js", "application/javascript; charset=utf-8"),
        "/theme_init.js": ("theme_init.js", "application/javascript; charset=utf-8"),
        "/docs": ("docs/index.html", "text/html; charset=utf-8"),
        "/docs/": ("docs/index.html", "text/html; charset=utf-8"),
        "/docs/user": ("docs/user.html", "text/html; charset=utf-8"),
        "/docs/admin": ("docs/admin.html", "text/html; charset=utf-8"),
        "/docs/super-admin": ("docs/super-admin.html", "text/html; charset=utf-8"),
        "/docs/operations": ("docs/operations.html", "text/html; charset=utf-8"),
        "/docs/serving": ("docs/serving.html", "text/html; charset=utf-8"),
        "/docs/api": ("docs/api.html", "text/html; charset=utf-8"),
        "/docs/cli": ("docs/cli.html", "text/html; charset=utf-8"),
        "/docs/architecture": ("docs/architecture.html", "text/html; charset=utf-8"),
        "/docs/models": ("docs/models.html", "text/html; charset=utf-8"),
        "/docs/benchmarks": ("docs/benchmarks.html", "text/html; charset=utf-8"),
        "/docs/research": ("docs/research.html", "text/html; charset=utf-8"),
        "/docs/provenance": ("docs/provenance.html", "text/html; charset=utf-8"),
        "/docs/docs.css": ("docs/docs.css", "text/css; charset=utf-8"),
        "/docs/docs.js": ("docs/docs.js", "application/javascript; charset=utf-8"),
        "/console.css": ("console.css", "text/css; charset=utf-8"),
    }

    class GatewayHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        _body_consumed: bool = False
        _MAX_DRAIN_BYTES: int = 1024 * 1024

        def _drain_request_body(self) -> None:
            drain_request_body(self, max_drain_bytes=self._MAX_DRAIN_BYTES)

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[gateway] {self.address_string()} - {fmt % args}\n")

        def parse_request(self) -> bool:
            return super().parse_request() and validate_request_framing(self)

        def _send_cors(self) -> None:
            send_inference_cors(self)

        def _send_json(
            self,
            code: int,
            payload: Dict[str, Any],
            extra_headers: Optional[Dict[str, str]] = None,
        ) -> bool:
            self._drain_request_body()
            actor = getattr(self, "_operator_actor", None)
            route = self.path.split("?", 1)[0]
            if actor is not None and access_controller is not None and self.command in ("POST", "PATCH", "DELETE") and (
                    route.startswith("/admin/api/") or route.startswith("/model/")):
                self._operator_actor = None
                try:
                    access_controller.record_operator_event(actor, self.command, route, code)
                except Exception as exc:
                    sys.stderr.write(f"[audit] Failed to record operator event: {type(exc).__name__}\n")
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(code)
                self._send_cors()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                if self.close_connection and not any(
                    hk.lower() == "connection" for hk in (extra_headers or {})
                ):
                    self.send_header("Connection", "close")
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return False

        def _send_error(
            self,
            status_code: int,
            message: str,
            err_type: str = "invalid_request_error",
            code: Optional[str] = None,
            extra_headers: Optional[Dict[str, str]] = None,
        ) -> bool:
            return self._send_json(
                status_code,
                {
                    "error": {
                        "message": message,
                        "type": err_type,
                        "param": None,
                        "code": code,
                    }
                },
                extra_headers=extra_headers,
            )

        def _send_access_error(self, exc: AccessControlError) -> bool:
            extra_headers: Optional[Dict[str, str]] = None
            if exc.retry_after is not None:
                extra_headers = {"Retry-After": str(max(1, math.ceil(exc.retry_after)))}
            return self._send_json(exc.http_status, exc.to_dict(), extra_headers=extra_headers)

        def _require_worker_secret(self) -> bool:
            if not effective_worker_secret:
                self._send_error(
                    503,
                    "Worker registration secret (ZAKO_WORKER_SECRET) is not configured on this gateway",
                    "server_error",
                    "worker_secret_not_configured",
                )
                return False
            provided = self.headers.get("X-Zako-Worker-Secret") or ""
            if not provided or not hmac.compare_digest(provided, effective_worker_secret):
                self._send_error(
                    401,
                    "Invalid or missing X-Zako-Worker-Secret header",
                    "authentication_error",
                    "invalid_worker_secret",
                )
                return False
            return True

        def _require_admin(self) -> Optional[AuthContext]:
            if access_controller is None:
                self._send_error(
                    503,
                    "Access control is not configured on this gateway",
                    "server_error",
                    "service_unavailable",
                )
                return None
            try:
                auth_ctx = access_controller.authenticate_request(self.headers, require_admin=True)
                if auth_ctx.role not in ("admin", "super_admin"):
                    self._send_error(
                        403,
                        "Admin privileges required",
                        "invalid_request_error",
                        "admin_required",
                    )
                    return None
                self._operator_actor = auth_ctx
                return auth_ctx
            except AccessControlError as exc:
                self._send_access_error(exc)
                return None

        def _require_super_admin(self) -> Optional[AuthContext]:
            auth_ctx = self._require_admin()
            if auth_ctx is None:
                return None
            if auth_ctx.role != "super_admin":
                self._send_error(
                    403,
                    "Super-admin privileges required",
                    "invalid_request_error",
                    "super_admin_required",
                )
                return None
            return auth_ctx

        def _require_user(
            self, *, allow_password_change_pending: bool = False
        ) -> Optional[AuthContext]:
            if access_controller is None:
                self._send_error(
                    503,
                    "Access control is not configured on this gateway",
                    "server_error",
                    "service_unavailable",
                )
                return None
            try:
                return access_controller.authenticate_request(
                    self.headers,
                    require_admin=False,
                    allow_password_change_pending=allow_password_change_pending,
                )
            except AccessControlError as exc:
                self._send_access_error(exc)
                return None

        def _authenticate_inference(self) -> Optional[AuthContext]:
            assert access_controller is not None
            try:
                return access_controller.authenticate_request(
                    self.headers,
                    require_admin=False,
                    allow_password_change_pending=False,
                )
            except AccessControlError as exc:
                self._send_access_error(exc)
                return None

        def _read_json_object(self) -> Optional[Dict[str, Any]]:
            try:
                return read_json_body(self)
            except Exception as exc:
                self._send_error(
                    400, f"Invalid JSON body: {exc}", "invalid_request_error", "invalid_json"
                )
                return None

        @staticmethod
        def _parse_expires_at(raw: Any) -> Optional[float]:
            if raw is None:
                return None
            if isinstance(raw, bool):
                raise AccessControlError(
                    "expires_at must be a Unix timestamp, ISO-8601 string, or null",
                    http_status=400,
                    error_code="invalid_request",
                )
            if isinstance(raw, (int, float)):
                return float(raw)
            if isinstance(raw, str):
                s = raw.strip()
                if not s:
                    return None
                try:
                    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    return dt.timestamp()
                except ValueError as exc:
                    raise AccessControlError(
                        f"Invalid expires_at timestamp: {raw!r}",
                        http_status=400,
                        error_code="invalid_request",
                    ) from exc
            raise AccessControlError(
                "expires_at must be a Unix timestamp, ISO-8601 string, or null",
                http_status=400,
                error_code="invalid_request",
            )

        def do_OPTIONS(self) -> None:
            self._body_consumed = False
            drain_request_body(self)
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            self._operator_actor = None
            try:
                path, _, query_str = self.path.partition("?")
                if handle_operator_read(self, access_controller, path, query_str, router):
                    return
                if path in ui_assets:
                    role = authorize_page(self, access_controller, path)
                    if role is None:
                        return
                    name, content_type = ui_assets[path]
                    if path in ("/docs", "/docs/"):
                        name = "docs/" + {"user":"user","admin":"admin","super_admin":"super-admin"}.get(role,"user") + ".html"
                    ui_path = web_dir / name
                    if not ui_path.is_file():
                        self._send_error(404, "UI asset not installed", code="not_found")
                        return
                    raw = ui_path.read_bytes()
                    if name.startswith("docs/") and name.endswith(".html"):
                        raw = filter_documentation(raw, role)
                    self.send_response(200)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("Referrer-Policy", "no-referrer")
                    self.send_header(
                        "Content-Security-Policy",
                        "default-src 'none'; script-src 'self' https://cdn.jsdelivr.net; "
                        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
                        "font-src 'self' https://fonts.gstatic.com; "
                        "connect-src 'self'; img-src 'self' data:; "
                        "base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
                    )
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                if path in ("/health", "/v1/health"):
                    status = router.get_cluster_status()
                    healthy_nodes = status["healthy_nodes"]
                    total_nodes = status["total_nodes"]
                    is_ok = healthy_nodes >= 1 or total_nodes == 0
                    self._send_json(
                        200 if is_ok else 503,
                        {
                            "status": "ok" if is_ok else "degraded",
                            "role": "gateway",
                            "healthy_nodes": healthy_nodes,
                            "total_nodes": total_nodes,
                        },
                    )
                    return

                if path == "/api/me":
                    auth_ctx = self._require_user(allow_password_change_pending=True)
                    if auth_ctx is None:
                        return
                    assert access_controller is not None
                    self._send_json(200, access_controller.get_user_usage(auth_ctx.user_id))
                    return

                if path == "/api/me/keys":
                    auth_ctx = self._require_user(allow_password_change_pending=False)
                    if auth_ctx is None:
                        return
                    assert access_controller is not None
                    self._send_json(200, {"keys": access_controller.list_keys(user_id=auth_ctx.user_id)})
                    return

                if path in ("/admin/api/summary", "/admin/api/overview"):
                    auth_ctx = self._require_admin()
                    if auth_ctx is None:
                        return
                    assert access_controller is not None
                    summary = dict(access_controller.get_dashboard_summary())
                    summary["current_user"] = {
                        "id": auth_ctx.user_id,
                        "username": auth_ctx.username,
                        "role": auth_ctx.role,
                        "totp_enabled": bool(getattr(auth_ctx, "totp_enabled", False)),
                    }
                    summary["models"] = access_controller.list_model_configs()
                    sys_res = self._collect_cluster_system_resources()
                    summary["system_resources"] = {
                        "host": sys_res["host"],
                        "nodes": sys_res["nodes"],
                    }
                    self._send_json(200, summary)
                    return

                if path == "/admin/api/system-resources":
                    if self._require_admin() is None:
                        return
                    self._send_json(200, self._collect_cluster_system_resources())
                    return

                if path in ("/admin/api/models", "/model/info"):
                    if self._require_admin() is None:
                        return
                    assert access_controller is not None
                    self._send_json(200, {"models": access_controller.list_model_configs()})
                    return

                if path == "/admin/api/users":
                    if self._require_admin() is None:
                        return
                    assert access_controller is not None
                    self._send_json(200, {"users": access_controller.list_users()})
                    return

                if path == "/admin/api/keys":
                    if self._require_admin() is None:
                        return
                    assert access_controller is not None
                    qs = parse_qs(query_str) if query_str else {}
                    uid_list = qs.get("user_id")
                    filter_uid = uid_list[0] if uid_list else None
                    self._send_json(
                        200, {"keys": access_controller.list_keys(user_id=filter_uid)}
                    )
                    return

                if path == "/admin/api/cluster":
                    if self._require_admin() is None:
                        return
                    self._send_json(200, router.get_cluster_status())
                    return

                if path in ("/v1/models", "/models"):
                    auth = None
                    if access_controller is not None and access_controller.is_auth_enabled():
                        auth = self._authenticate_inference()
                        if auth is None:
                            return
                    self._handle_list_models(auth)
                    return

                self._send_error(404, f"Not found: {path}", "invalid_request_error", "not_found")
            except AccessControlError as exc:
                self._send_access_error(exc)
            except Exception as exc:
                sys.stderr.write(f"[gateway] GET failed: {exc}\n")
                self._send_error(500, str(exc), "server_error", "internal_error")

        def _collect_cluster_system_resources(self) -> Dict[str, Any]:
            host_res = collect_system_resources()
            with router._lock:
                node_entries: List[Dict[str, Any]] = []
                for node in router._nodes.values():
                    if not node.enabled:
                        node_status = "disabled"
                    elif node.draining:
                        node_status = "draining"
                    elif node.healthy:
                        node_status = "healthy"
                    else:
                        node_status = "unhealthy"
                    node_models = (
                        list(node.discovered_models)
                        if node.discovered_models
                        else list(node.models)
                    )
                    node_entries.append(
                        {
                            "name": node.name,
                            "tier": node.tier,
                            "status": node_status,
                            "url": node.url,
                            "active_requests": node.active_requests,
                            "models": node_models,
                            "system_resources": (
                                dict(node.system_resources)
                                if isinstance(node.system_resources, dict)
                                else None
                            ),
                        }
                    )
            return {
                "timestamp": time.time(),
                "host": host_res,
                "nodes": node_entries,
            }

        def _handle_list_models(self, auth=None) -> None:
            candidates: Dict[str, List[Dict[str, Any]]] = {}
            with router._lock:
                nodes = [n for n in router._nodes.values()
                         if n.enabled and n.healthy and not n.draining and not n.operator_hold]
            for node in nodes:
                # Polling retains metadata; use a live query only before first successful discovery.
                entries = [v for k,v in node.discovered_metadata.items() if not node.discovered_models or k in node.discovered_models]
                if not entries:
                    entries = router.fetch_live_models(node)
                if not entries:
                    entries = [{"id":mid,"metadata_source":"node_advertisement"}
                               for mid in node.discovered_models or node.models if mid != "*"]
                for entry in entries:
                    if not entry:
                        continue
                    mid = entry.get("id")
                    if not isinstance(mid,str) or not mid or mid == "*" or not node.supports_model(mid) or (node.discovered_models and mid not in node.discovered_models):
                        continue
                    ctx = positive_int(entry.get("context_window"))
                    entry = {**entry, "context_window": min(ctx, node.max_ctx) if ctx else node.max_ctx,
                             "max_concurrent":min(positive_int(entry.get("max_concurrent")) or node.effective_concurrency, node.effective_concurrency),
                             "available_slots":max(0,node.effective_concurrency-node.active_requests),
                             "metadata_source":entry.get("metadata_source","worker"),
                             "routing_eligible":True}
                    scoped = public_model(entry,auth)
                    if scoped is not None:
                        candidates.setdefault(mid,[]).append(scoped)
            merged = []
            for mid, entries in sorted(candidates.items()):
                # Keep model-specific limits from one coherent worker capability set.
                best = max(entries,key=lambda e:(e.get("context_window") or 0,e.get("max_output_tokens") or 0))
                best = dict(best,worker_count=len(entries),available_slots=sum(e["available_slots"] for e in entries))
                if auth is not None:
                    best["available_slots"] = min(best["available_slots"],auth.eff_max_concurrent)
                merged.append(best)
            self._send_json(200, {"object":"list","data":merged})

        def do_PATCH(self) -> None:
            self._operator_actor = None
            self._body_consumed = False
            try:
                path = self.path.split("?", 1)[0]
                if path == "/admin/api/settings":
                    if self._require_admin() is None:
                        return
                    body = self._read_json_object()
                    if body is None:
                        return
                    assert access_controller is not None
                    self._send_json(200, access_controller.update_settings(body))
                    return

                if path.startswith("/admin/api/users/"):
                    raw_uid = path[len("/admin/api/users/") :]
                    if raw_uid and "/" not in raw_uid:
                        auth_ctx = self._require_admin()
                        if auth_ctx is None:
                            return
                        body = self._read_json_object()
                        if body is None:
                            return
                        assert access_controller is not None
                        updated = access_controller.update_user(
                            unquote(raw_uid), body, actor_role=auth_ctx.role
                        )
                        self._send_json(200, updated)
                        return

                if path.startswith("/admin/api/models/"):
                    raw_mid = path[len("/admin/api/models/") :]
                    if raw_mid and "/" not in raw_mid:
                        if self._require_admin() is None:
                            return
                        body = self._read_json_object()
                        if body is None:
                            return
                        assert access_controller is not None
                        model_id = unquote(raw_mid)
                        self._send_json(
                            200,
                            access_controller.upsert_model_config({**body, "model_id": model_id}),
                        )
                        return

                self._send_error(404, f"Not found: {path}", "invalid_request_error", "not_found")
            except AccessControlError as exc:
                self._send_access_error(exc)
            except Exception as exc:
                sys.stderr.write(f"[gateway] PATCH failed: {exc}\n")
                self._send_error(500, str(exc), "server_error", "internal_error")
            finally:
                self._drain_request_body()

        def do_DELETE(self) -> None:
            self._operator_actor = None
            self._body_consumed = False
            try:
                path = self.path.split("?", 1)[0]
                if path.startswith("/admin/api/users/"):
                    raw_uid = path[len("/admin/api/users/") :]
                    if raw_uid and "/" not in raw_uid:
                        auth_ctx = self._require_admin()
                        if auth_ctx is None:
                            return
                        assert access_controller is not None
                        user_id = unquote(raw_uid)
                        if not access_controller.delete_user(user_id, actor_role=auth_ctx.role):
                            self._send_error(
                                404,
                                f"User '{user_id}' not found",
                                "invalid_request_error",
                                "user_not_found",
                            )
                            return
                        self._send_json(200, {"deleted": True})
                        return

                if path.startswith("/admin/api/models/"):
                    raw_mid = path[len("/admin/api/models/") :]
                    if raw_mid and "/" not in raw_mid:
                        if self._require_admin() is None:
                            return
                        assert access_controller is not None
                        model_id = unquote(raw_mid)
                        deleted = access_controller.delete_model_config(model_id)
                        if deleted is False:
                            self._send_error(
                                404,
                                f"Model '{model_id}' not found",
                                "invalid_request_error",
                                "model_not_found",
                            )
                            return
                        self._send_json(
                            200,
                            deleted if isinstance(deleted, dict) else {"deleted": True, "model_id": model_id},
                        )
                        return

                if path.startswith("/api/me/keys/"):
                    raw_kid = path[len("/api/me/keys/") :]
                    if raw_kid and "/" not in raw_kid:
                        auth_ctx = self._require_user(allow_password_change_pending=False)
                        if auth_ctx is None:
                            return
                        assert access_controller is not None
                        key_id = unquote(raw_kid)
                        if not access_controller.revoke_own_key(auth_ctx.user_id, key_id):
                            self._send_error(
                                404,
                                f"API key '{key_id}' not found",
                                "invalid_request_error",
                                "key_not_found",
                            )
                            return
                        self._send_json(200, {"revoked": True})
                        return

                if path.startswith("/admin/api/keys/"):
                    raw_kid = path[len("/admin/api/keys/") :]
                    if raw_kid and "/" not in raw_kid:
                        if self._require_admin() is None:
                            return
                        assert access_controller is not None
                        key_id = unquote(raw_kid)
                        if not access_controller.revoke_key(key_id):
                            self._send_error(
                                404,
                                f"API key '{key_id}' not found",
                                "invalid_request_error",
                                "key_not_found",
                            )
                            return
                        self._send_json(200, {"revoked": True})
                        return

                if path.startswith("/admin/api/cluster/nodes/"):
                    raw_name = path[len("/admin/api/cluster/nodes/") :]
                    if raw_name and "/" not in raw_name:
                        if self._require_admin() is None:
                            return
                        name = unquote(raw_name)
                        if not router.remove_node(name):
                            self._send_error(
                                404,
                                f"Node '{name}' not found",
                                "invalid_request_error",
                                "node_not_found",
                            )
                            return
                        self._send_json(200, {"deleted": True, "name": name})
                        return

                self._send_error(404, f"Not found: {path}", "invalid_request_error", "not_found")
            except AccessControlError as exc:
                self._send_access_error(exc)
            except Exception as exc:
                sys.stderr.write(f"[gateway] DELETE failed: {exc}\n")
                self._send_error(500, str(exc), "server_error", "internal_error")
            finally:
                self._drain_request_body()

        def do_POST(self) -> None:
            self._operator_actor = None
            self._body_consumed = False
            try:
                path = self.path.split("?", 1)[0]
                if handle_operator_write(self, access_controller, path):
                    return
                if path == "/auth/login":
                    if access_controller is None:
                        self._send_error(
                            503,
                            "Access control is not configured on this gateway",
                            "server_error",
                            "service_unavailable",
                        )
                        return
                    body = self._read_json_object()
                    if body is None:
                        return
                    identifier = (
                        body.get("identifier")
                        or body.get("username")
                        or body.get("email")
                        or ""
                    )
                    client_ip = self.client_address[0] if self.client_address else ""
                    totp_raw = body.get("totp_code") or body.get("code")
                    res = access_controller.login(
                        str(identifier),
                        str(body.get("password") or ""),
                        client_ip=client_ip,
                        totp_code=str(totp_raw).strip() if totp_raw is not None else None,
                    )
                    is_https = (self.headers.get("X-Forwarded-Proto") or "").lower() == "https"
                    cookie_hdr = access_controller.build_session_cookie_header(
                        res["session_token"], secure=is_https
                    )
                    self._send_json(
                        200,
                        {
                            "user": res["user"],
                            "must_change_password": res["must_change_password"],
                        },
                        extra_headers={"Set-Cookie": cookie_hdr},
                    )
                    return

                if path == "/auth/logout":
                    self._drain_request_body()
                    if access_controller is not None:
                        access_controller.revoke_session(access_controller.extract_session_cookie(self.headers))
                    is_https = (self.headers.get("X-Forwarded-Proto") or "").lower() == "https"
                    clear_hdr = AccessController.build_clear_session_cookie_header(secure=is_https)
                    self._send_json(
                        200,
                        {"logged_out": True},
                        extra_headers={"Set-Cookie": clear_hdr},
                    )
                    return

                if path == "/auth/password":
                    auth_ctx = self._require_user(allow_password_change_pending=True)
                    if auth_ctx is None:
                        return
                    body = self._read_json_object()
                    if body is None:
                        return
                    assert access_controller is not None
                    updated_u = access_controller.change_password(
                        auth_ctx.user_id,
                        str(body.get("current_password") or ""),
                        str(body.get("new_password") or ""),
renew_session=auth_ctx.auth_method == "session",
                    )
                    token = updated_u.pop("session_token", None)
                    headers = None
                    if token:
                        secure = (self.headers.get("X-Forwarded-Proto") or "").lower() == "https"
                        headers = {"Set-Cookie": access_controller.build_session_cookie_header(token, secure=secure)}
                    self._send_json(
                        200,
                        {
                            "user": updated_u,
                            "must_change_password": bool(updated_u["must_change_password"]),
                        },
                        extra_headers=headers,
                    )
                    return

                if path == "/api/me/keys":
                    auth_ctx = self._require_user(allow_password_change_pending=False)
                    if auth_ctx is None:
                        return
                    body = self._read_json_object()
                    if body is None:
                        return
                    assert access_controller is not None
                    expires_at = self._parse_expires_at(body.get("expires_at"))
                    created_key = access_controller.create_own_key(
                        auth_ctx.user_id,
                        name=body.get("name", "default"),
                        expires_at=expires_at,
                    )
                    self._send_json(201, created_key)
                    return

                if path == "/api/me/2fa/setup":
                    auth_ctx = self._require_user(allow_password_change_pending=True)
                    if auth_ctx is None:
                        return
                    assert access_controller is not None
                    self._send_json(200, access_controller.setup_totp(auth_ctx.user_id))
                    return

                if path == "/api/me/2fa/enable":
                    auth_ctx = self._require_user(allow_password_change_pending=True)
                    if auth_ctx is None:
                        return
                    body = self._read_json_object()
                    if body is None:
                        return
                    assert access_controller is not None
                    self._send_json(
                        200,
                        access_controller.enable_totp(
                            auth_ctx.user_id, str(body.get("code") or "")
                        ),
                    )
                    return

                if path == "/api/me/2fa/disable":
                    auth_ctx = self._require_user(allow_password_change_pending=False)
                    if auth_ctx is None:
                        return
                    body = self._read_json_object()
                    if body is None:
                        return
                    assert access_controller is not None
                    self._send_json(
                        200,
                        access_controller.disable_totp(
                            auth_ctx.user_id,
                            code=body.get("code"),
                            password=body.get("password"),
                        ),
                    )
                    return

                if path.startswith("/admin/api/users/") and path.endswith("/reset-password"):
                    if self._require_admin() is None:
                        return
                    raw_uid = path[len("/admin/api/users/") : -len("/reset-password")]
                    if raw_uid and "/" not in raw_uid:
                        body = self._read_json_object() if int(self.headers.get("Content-Length") or "0") > 0 else {}
                        if body is None:
                            return
                        assert access_controller is not None
                        kwargs: Dict[str, Any] = {}
                        if body.get("password") is not None:
                            kwargs["new_password"] = str(body["password"])
                        if body.get("must_change_password") is not None:
                            kwargs["must_change_password"] = bool(body["must_change_password"])
                        updated_u = access_controller.reset_user_password(unquote(raw_uid), **kwargs)
                        self._send_json(200, updated_u)
                        return

                if path == "/admin/api/users":
                    auth_ctx = self._require_admin()
                    if auth_ctx is None:
                        return
                    body = self._read_json_object()
                    if body is None:
                        return
                    assert access_controller is not None
                    created_user = access_controller.create_user(
                        username=body.get("username"),  # type: ignore[arg-type]
                        email=body.get("email"),
                        password=body.get("password"),
                        must_change_password=body.get("must_change_password"),
                        role=body.get("role", "user"),
                        max_ctx=body.get("max_ctx"),
                        max_tokens=body.get("max_tokens"),
                        max_rpm=body.get("max_rpm"),
                        max_concurrent=body.get("max_concurrent"),
                        allowed_models=body.get("allowed_models"),
                        enabled=body.get("enabled", True),
                        actor_role=auth_ctx.role,
                    )
                    self._send_json(201, created_user)
                    return

                if path == "/admin/api/password":
                    auth_ctx = self._require_admin()
                    if auth_ctx is None:
                        return
                    body = self._read_json_object()
                    if body is None:
                        return
                    assert access_controller is not None
                    res = access_controller.change_admin_password(
                        auth_ctx.user_id,
                        str(body.get("current_password") or ""),
                        str(body.get("new_password") or ""),
renew_session=auth_ctx.auth_method == "session",
                    )
                    token = res.pop("session_token", None)
                    headers = None
                    if token:
                        secure = (self.headers.get("X-Forwarded-Proto") or "").lower() == "https"
                        headers = {"Set-Cookie": access_controller.build_session_cookie_header(token, secure=secure)}
                    self._send_json(200, res, extra_headers=headers)
                    return

                if path == "/admin/api/super-admin/link":
                    auth_ctx = self._require_admin()
                    if auth_ctx is None:
                        return
                    body = self._read_json_object()
                    if body is None:
                        return
                    assert access_controller is not None
                    res = access_controller.link_admin_to_account(
                        str(body.get("user_id") or ""),
                        actor_role=auth_ctx.role,
                    )
                    self._send_json(200, res)
                    return

                if path in ("/admin/api/models", "/model/new"):
                    if self._require_admin() is None:
                        return
                    body = self._read_json_object()
                    if body is None:
                        return
                    assert access_controller is not None
                    self._send_json(201, access_controller.upsert_model_config(body))
                    return

                if path == "/model/update":
                    if self._require_admin() is None:
                        return
                    body = self._read_json_object()
                    if body is None:
                        return
                    assert access_controller is not None
                    model_id = str(
                        body.get("model_id") or body.get("model_name") or body.get("id") or ""
                    ).strip()
                    if not model_id:
                        self._send_error(
                            400,
                            "Field 'model_id' is required",
                            "invalid_request_error",
                            "invalid_request",
                        )
                        return
                    self._send_json(
                        200,
                        access_controller.upsert_model_config({**body, "model_id": model_id}),
                    )
                    return

                if path == "/model/delete":
                    if self._require_admin() is None:
                        return
                    body = self._read_json_object()
                    if body is None:
                        return
                    assert access_controller is not None
                    model_id = str(
                        body.get("model_id") or body.get("id") or body.get("model_name") or ""
                    ).strip()
                    if not model_id:
                        self._send_error(
                            400,
                            "Field 'model_id' is required",
                            "invalid_request_error",
                            "invalid_request",
                        )
                        return
                    deleted = access_controller.delete_model_config(model_id)
                    if deleted is False:
                        self._send_error(
                            404,
                            f"Model '{model_id}' not found",
                            "invalid_request_error",
                            "model_not_found",
                        )
                        return
                    self._send_json(
                        200,
                        deleted if isinstance(deleted, dict) else {"deleted": True, "model_id": model_id},
                    )
                    return

                if path == "/admin/api/models/calculate":
                    if self._require_admin() is None:
                        return
                    body = self._read_json_object()
                    if body is None:
                        return
                    try:
                        resources = calculate_model_resources(body)
                    except (ValueError, TypeError) as exc:
                        self._send_error(
                            400,
                            str(exc),
                            "invalid_request_error",
                            "invalid_request",
                        )
                        return
                    self._send_json(200, {"resources": resources})
                    return

                if path == "/admin/api/keys":
                    if self._require_admin() is None:
                        return
                    body = self._read_json_object()
                    if body is None:
                        return
                    assert access_controller is not None
                    raw_uid = body.get("user_id")
                    if not isinstance(raw_uid, str) or not raw_uid.strip():
                        self._send_error(
                            400,
                            "Field 'user_id' must be a non-empty string",
                            "invalid_request_error",
                            "invalid_request",
                        )
                        return
                    expires_at = self._parse_expires_at(body.get("expires_at"))
                    created_key = access_controller.create_key(
                        user_id=raw_uid.strip(),
                        name=body.get("name", "default"),
                        expires_at=expires_at,
                    )
                    self._send_json(201, created_key)
                    return

                if path == "/admin/api/operations/node-policy":
                    if self._require_super_admin() is None:
                        return
                    body = self._read_json_object()
                    if body is None:
                        return
                    name = body.get("node")
                    if not isinstance(name, str) or not name or len(name) > 128:
                        raise AccessControlError("Valid node name required", http_status=400,
                                                 error_code="invalid_node_policy")
                    assert access_controller is not None
                    if router.get_node(name) is None and name not in access_controller.list_node_policies():
                        raise AccessControlError("Unknown node", http_status=404, error_code="node_not_found")
                    policy = access_controller.set_node_policy(name, {k:v for k,v in body.items() if k != "node"})
                    node = router.set_node_policy(name, policy)
                    self._send_json(200, {"node": node, "policy": policy})
                    return

                if path == "/admin/api/cluster/nodes":
                    if self._require_admin() is None:
                        return
                    body = self._read_json_object()
                    if body is None:
                        return
                    try:
                        node = _node_from_json(body)
                        added = router.add_node(node)
                    except ValueError as exc:
                        self._send_error(
                            400, str(exc), "invalid_request_error", "invalid_node"
                        )
                        return
                    self._send_json(201, added)
                    return

                if path.startswith("/admin/api/cluster/nodes/") and path.endswith("/drain"):
                    raw_name = path[len("/admin/api/cluster/nodes/") : -len("/drain")]
                    if raw_name and "/" not in raw_name:
                        if self._require_admin() is None:
                            return
                        name = unquote(raw_name)
                        body = (
                            self._read_json_object()
                            if int(self.headers.get("Content-Length") or "0") > 0
                            else {}
                        )
                        if body is None:
                            return
                        if "draining" in body:
                            draining_flag = bool(body["draining"])
                        else:
                            existing_node = router.get_node(name)
                            if existing_node is None:
                                self._send_error(
                                    404,
                                    f"Node '{name}' not found",
                                    "invalid_request_error",
                                    "node_not_found",
                                )
                                return
                            draining_flag = not existing_node.draining
                        updated_node = router.drain_node(name, draining=draining_flag)
                        if updated_node is None:
                            self._send_error(
                                404,
                                f"Node '{name}' not found",
                                "invalid_request_error",
                                "node_not_found",
                            )
                            return
                        self._send_json(
                            200,
                            {
                                "draining": updated_node["draining"],
                                "active_requests": updated_node["active_requests"],
                                "node": updated_node,
                            },
                        )
                        return

                if path == "/admin/api/cluster/probe":
                    if self._require_admin() is None:
                        return
                    self._send_json(200, {"nodes": router.probe_all()})
                    return

                if path == "/internal/cluster/register":
                    if not self._require_worker_secret():
                        return
                    body = self._read_json_object()
                    if body is None:
                        return
                    try:
                        node = _node_from_json(body)
                        registered_node = router.register_node(node)
                    except ValueError as exc:
                        self._send_error(
                            400, str(exc), "invalid_request_error", "invalid_node"
                        )
                        return
                    self._send_json(200, {"registered": True, "node": registered_node})
                    return

                if path == "/internal/cluster/heartbeat":
                    if not self._require_worker_secret():
                        return
                    body = self._read_json_object()
                    if body is None:
                        return
                    name = str(body.get("name") or "").strip()
                    if not name:
                        self._send_error(
                            400,
                            "Field 'name' is required",
                            "invalid_request_error",
                            "invalid_request",
                        )
                        return
                    hb_models = body.get("models")
                    if hb_models is not None and not isinstance(hb_models, list):
                        self._send_error(
                            400,
                            "Field 'models' must be a list of strings",
                            "invalid_request_error",
                            "invalid_request",
                        )
                        return
                    hb_sys_res = body.get("system_resources")
                    if hb_sys_res is not None and not isinstance(hb_sys_res, dict):
                        self._send_error(
                            400,
                            "Field 'system_resources' must be an object",
                            "invalid_request_error",
                            "invalid_request",
                        )
                        return
                    updated_node = router.heartbeat_node(
                        name,
                        active_requests=body.get("active_requests"),
                        queue_depth=body.get("queue_depth"),
                        vram_total_mib=body.get("vram_total_mib"),
                        vram_free_mib=body.get("vram_free_mib"),
                        ram_available_mib=body.get("ram_available_mib"),
                        models=hb_models,
                        draining=body.get("draining"),
                        system_resources=hb_sys_res,
                    )
                    if updated_node is None:
                        self._send_error(
                            404,
                            f"Node '{name}' not found",
                            "invalid_request_error",
                            "node_not_found",
                        )
                        return
                    self._send_json(200, {"ok": True, "node": updated_node})
                    return

                if path == "/internal/cluster/drain":
                    if not self._require_worker_secret():
                        return
                    body = self._read_json_object()
                    if body is None:
                        return
                    name = str(body.get("name") or "").strip()
                    if not name:
                        self._send_error(
                            400,
                            "Field 'name' is required",
                            "invalid_request_error",
                            "invalid_request",
                        )
                        return
                    draining_flag = bool(body.get("draining", True))
                    updated_node = router.drain_node(name, draining=draining_flag)
                    if updated_node is None:
                        self._send_error(
                            404,
                            f"Node '{name}' not found",
                            "invalid_request_error",
                            "node_not_found",
                        )
                        return
                    self._send_json(
                        200,
                        {
                            "draining": updated_node["draining"],
                            "active_requests": updated_node["active_requests"],
                            "node": updated_node,
                        },
                    )
                    return

                if path == "/internal/cluster/deregister":
                    if not self._require_worker_secret():
                        return
                    body = self._read_json_object()
                    if body is None:
                        return
                    name = str(body.get("name") or "").strip()
                    if not name:
                        self._send_error(
                            400,
                            "Field 'name' is required",
                            "invalid_request_error",
                            "invalid_request",
                        )
                        return
                    removed = router.remove_node(name)
                    self._send_json(200, {"deregistered": removed, "name": name})
                    return

                if path == "/admin/api/flush":
                    if self._require_admin() is None:
                        return
                    assert access_controller is not None
                    access_controller.flush_usage_to_db()
                    self._send_json(200, {"flushed": True})
                    return

                if path in ("/v1/chat/completions", "/v1/completions"):
                    self._handle_inference_proxy(path)
                    return

                self._send_error(404, f"Not found: {path}", "invalid_request_error", "not_found")
            except AccessControlError as exc:
                self._send_access_error(exc)
            except Exception as exc:
                sys.stderr.write(f"[gateway] POST failed: {exc}\n")
                self._send_error(500, str(exc), "server_error", "internal_error")
            finally:
                self._drain_request_body()

        def _handle_inference_proxy(self, path: str) -> None:
            auth_ctx: Optional[AuthContext] = None
            if access_controller is not None and access_controller.is_auth_enabled():
                auth_ctx = self._authenticate_inference()
                if auth_ctx is None:
                    return

            body = self._read_json_object()
            if body is None:
                return

            model = str(body.get("model") or "").strip()
            prompt_tokens_est = estimate_prompt_tokens(body)
            prefix_key = extract_prefix_key(body)
            is_stream = bool(body.get("stream", False))

            requested_max_tokens: Optional[int] = None
            if body.get("max_completion_tokens") is not None:
                raw_mt = body["max_completion_tokens"]
                if isinstance(raw_mt, bool) or not isinstance(raw_mt, int) or raw_mt < 1:
                    self._send_error(
                        400,
                        "`max_completion_tokens` must be a positive integer",
                        "invalid_request_error",
                        "invalid_request",
                    )
                    return
                requested_max_tokens = raw_mt
            elif body.get("max_tokens") is not None:
                raw_mt = body["max_tokens"]
                if isinstance(raw_mt, bool) or not isinstance(raw_mt, int) or raw_mt < 1:
                    self._send_error(
                        400,
                        "`max_tokens` must be a positive integer",
                        "invalid_request_error",
                        "invalid_request",
                    )
                    return
                requested_max_tokens = raw_mt

            lease: Optional[RequestLease] = None
            forwarded_body = dict(body)
            if auth_ctx is not None and access_controller is not None:
                lease = access_controller.check_and_acquire(
                    auth_ctx,
                    model=model,
                    prompt_tokens_est=prompt_tokens_est,
                    requested_max_tokens=requested_max_tokens,
                )
                forwarded_body["max_tokens"] = lease.clamped_max_tokens
                if "max_completion_tokens" in forwarded_body and forwarded_body["max_completion_tokens"] is not None:
                    forwarded_body["max_completion_tokens"] = lease.clamped_max_tokens

            if lease is not None:
                effective_max_tokens = lease.clamped_max_tokens
            elif requested_max_tokens is not None:
                effective_max_tokens = requested_max_tokens
            elif access_controller is not None:
                effective_max_tokens = access_controller.get_settings().default_max_tokens
            else:
                effective_max_tokens = 0

            req_t0 = time.monotonic()
            recorded_prompt_tokens = prompt_tokens_est
            recorded_completion_tokens = 0
            recorded_error = True
            try:
                encoded_body = json.dumps(forwarded_body, ensure_ascii=False).encode("utf-8")
                tried: Set[str] = set()
                max_attempts = 3
                last_exc: Optional[Exception] = None

                for _attempt in range(max_attempts):
                    try:
                        node, reason = router.select_and_acquire_node(
                            model=model,
                            prompt_tokens_est=prompt_tokens_est,
                            max_tokens=effective_max_tokens,
                            prefix_key=prefix_key,
                            exclude=tried,
                        )
                    except ClusterSaturatedError as exc:
                        self._send_error(
                            429,
                            str(exc),
                            "rate_limit_error",
                            "cluster_saturated",
                            extra_headers={"Retry-After": "1"},
                        )
                        return
                    except LookupError as exc:
                        if last_exc is not None:
                            self._send_error(
                                502,
                                f"All backend nodes failed: {last_exc}",
                                "server_error",
                                "bad_gateway",
                            )
                        else:
                            msg = str(exc)
                            status_code = 400 if "context length" in msg.lower() else 503
                            err_code = (
                                "context_length_exceeded"
                                if status_code == 400
                                else "service_unavailable"
                            )
                            self._send_error(
                                status_code,
                                msg,
                                "invalid_request_error" if status_code == 400 else "server_error",
                                err_code,
                            )
                        return

                    conn: Optional[http.client.HTTPConnection] = None
                    upstream_ok = False
                    response_started = False
                    try:
                        conn, base_path = _open_http_connection(
                            node.url, timeout=upstream_timeout_s
                        )
                        fwd_headers: Dict[str, str] = {
                            "Content-Type": "application/json",
                            "Content-Length": str(len(encoded_body)),
                            "Accept": "text/event-stream" if is_stream else "application/json",
                        }
                        if node.api_key:
                            fwd_headers["Authorization"] = f"Bearer {node.api_key}"
                        if effective_worker_secret:
                            fwd_headers["X-Zako-Worker-Secret"] = effective_worker_secret

                        upstream_t0 = time.monotonic()
                        conn.request("POST", f"{base_path}{path}", body=encoded_body, headers=fwd_headers)
                        resp = conn.getresponse()
                        resp_headers_t = time.monotonic()

                        # Response received from backend — no more failover retries.
                        response_started = True
                        upstream_ok = 200 <= resp.status < 500
                        if 200 <= resp.status < 400:
                            recorded_error = False
                        upstream_ct = resp.getheader("Content-Type") or (
                            "text/event-stream; charset=utf-8"
                            if is_stream
                            else "application/json; charset=utf-8"
                        )

                        if is_stream and (
                            "text/event-stream" in upstream_ct.lower()
                            or (200 <= resp.status < 300)
                        ):
                            self.send_response(resp.status)
                            self._send_cors()
                            self.send_header("Content-Type", upstream_ct)
                            self.send_header("Cache-Control", "no-cache")
                            self.send_header("Connection", "close")
                            self.send_header("X-Zako-Node", node.name)
                            self.send_header("X-Zako-Route", reason)
                            self.end_headers()
                            self.close_connection = True

                            first_chunk_t: Optional[float] = None
                            while True:
                                line = resp.readline()
                                if not line:
                                    break
                                if line.startswith(b"data:"):
                                    payload_bytes = line[5:].strip()
                                    if payload_bytes and payload_bytes != b"[DONE]":
                                        if first_chunk_t is None:
                                            first_chunk_t = time.monotonic()
                                        try:
                                            chunk_obj = json.loads(payload_bytes.decode("utf-8"))
                                            pt, ct = _extract_usage_from_obj(chunk_obj)
                                            if pt is not None:
                                                recorded_prompt_tokens = pt
                                            if ct is not None:
                                                recorded_completion_tokens = ct
                                        except Exception:
                                            pass
                                self.wfile.write(line)
                                self.wfile.flush()
                            done_t = time.monotonic()
                            if 200 <= resp.status < 300:
                                t_first = first_chunk_t if first_chunk_t is not None else resp_headers_t
                                ttft_ms = max(0.0, (t_first - upstream_t0) * 1000.0)
                                decode_s = max(0.0, done_t - t_first)
                                if decode_s <= 0.0:
                                    decode_s = max(0.0, done_t - upstream_t0)
                                router.record_node_metrics(
                                    node.name,
                                    ttft_ms=ttft_ms,
                                    decode_s=decode_s,
                                    completion_tokens=recorded_completion_tokens,
                                    prefix_key=prefix_key,
                                )
                            return

                        raw_resp = resp.read()
                        done_t = time.monotonic()
                        try:
                            resp_obj = json.loads(raw_resp.decode("utf-8"))
                            pt, ct = _extract_usage_from_obj(resp_obj)
                            if pt is not None:
                                recorded_prompt_tokens = pt
                            if ct is not None:
                                recorded_completion_tokens = ct
                        except Exception:
                            pass

                        if 200 <= resp.status < 300:
                            ttft_ms = max(0.0, (resp_headers_t - upstream_t0) * 1000.0)
                            decode_s = max(0.0, done_t - upstream_t0)
                            router.record_node_metrics(
                                node.name,
                                ttft_ms=ttft_ms,
                                decode_s=decode_s,
                                completion_tokens=recorded_completion_tokens,
                                prefix_key=prefix_key,
                            )

                        self.send_response(resp.status)
                        self._send_cors()
                        self.send_header("Content-Type", upstream_ct)
                        self.send_header("Content-Length", str(len(raw_resp)))
                        self.send_header("X-Zako-Node", node.name)
                        self.send_header("X-Zako-Route", reason)
                        self.end_headers()
                        self.wfile.write(raw_resp)
                        self.wfile.flush()
                        return

                    except (OSError, http.client.HTTPException) as exc:
                        if response_started:
                            # Client disconnect or mid-stream break: do not retry.
                            return
                        last_exc = exc
                        tried.add(node.name)
                        router.mark_unhealthy(node.name, str(exc))
                        continue
                    finally:
                        router.release_node(node.name, ok=upstream_ok)
                        if conn is not None:
                            try:
                                conn.close()
                            except Exception:
                                pass

                self._send_error(
                    502,
                    f"All backend retry attempts failed: {last_exc}",
                    "server_error",
                    "bad_gateway",
                )
            finally:
                if lease is not None:
                    lease.release(
                        prompt_tokens=recorded_prompt_tokens,
                        completion_tokens=recorded_completion_tokens,
                        error=recorded_error,
                        latency_ms=(time.monotonic() - req_t0) * 1000.0,
                        model=model,
                    )

    return GatewayHandler


def create_gateway_server(
    host: str,
    port: int,
    router: ClusterRouter,
    access_controller: Optional[AccessController] = None,
    *,
    upstream_timeout_s: float = 300.0,
    worker_secret: str = "",
) -> ZakoGatewayServer:
    """Create a configured ZakoGatewayServer ready to `serve_forever()`."""
    handler_cls = make_gateway_handler(
        router,
        access_controller,
        upstream_timeout_s=upstream_timeout_s,
        worker_secret=worker_secret,
    )
    return ZakoGatewayServer((host, port), handler_cls)
