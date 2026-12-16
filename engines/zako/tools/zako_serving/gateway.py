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
import importlib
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
)
from .model_discovery import (
    positive_int,
    public_model,
    reconcile_model_catalog,
    resolve_model_alias,
)
from .http_transport import (
    ClientDisconnectMonitor,
    close_http_connection_immediately,
    drain_request_body,
    read_json_body,
    send_inference_cors,
    validate_request_framing,
)
from .operator_api import (
    handle_management_delete,
    handle_management_get,
    handle_management_patch,
    handle_management_post,
    parse_expires_at,
    require_admin,
    require_super_admin,
    require_user,
    send_access_error,
)
from .telemetry import collect_system_resources

_SERVING_PKG = __package__ or "zako_serving"
_protocol_translation = importlib.import_module(".protocol_translation", _SERVING_PKG)
_routing_policy = importlib.import_module(".routing_policy", _SERVING_PKG)
_key_policies = importlib.import_module(".key_policies", _SERVING_PKG)

RoutingGroupRegistry = _routing_policy.RoutingGroupRegistry
NodeCooldownTracker = _routing_policy.NodeCooldownTracker
StickySessionStore = _routing_policy.StickySessionStore
RoutingDecisionLog = _routing_policy.RoutingDecisionLog
KeyPolicyEnforcer = _key_policies.KeyPolicyEnforcer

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
_EDITABLE_NODE_FIELDS = frozenset({
    "url",
    "tier",
    "max_ctx",
    "max_concurrent",
    "max_memory_gib",
    "weight",
    "draining",
})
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
    max_ctx: int = 131072
    max_concurrent: int = 1
    max_memory_gib: float = 0.0
    models: List[str] = field(default_factory=lambda: ["*"])
    weight: float = 1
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
    model_slots: Dict[str, int] = field(default_factory=dict)
    max_queue: int = 0
    last_check_ts: float = 0.0
    last_error: Optional[str] = None

    # Live telemetry & dynamic cluster lifecycle
    vram_total_mib: float = 0.0
    vram_free_mib: float = 0.0
    ram_available_mib: float = 0.0
    queue_depth: int = 0
    draining: bool = False
    operator_hold: bool = False
    operator_weight: Optional[float] = None
    operator_concurrency_cap: Optional[int] = None
    operator_max_memory_gib: Optional[float] = None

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

        if isinstance(self.max_memory_gib, bool) or float(self.max_memory_gib or 0.0) < 0.0:
            raise ValueError("BackendNode.max_memory_gib must be a non-negative number")
        self.max_memory_gib = max(0.0, float(self.max_memory_gib or 0.0))

        if (
            isinstance(self.weight, bool)
            or not isinstance(self.weight, (int, float))
            or not math.isfinite(self.weight)
            or float(self.weight) <= 0.0
        ):
            raise ValueError("BackendNode.weight must be a positive number")
        self.weight = int(self.weight) if type(self.weight) is int else float(self.weight)

        if not self.models:
            self.models = ["*"]
        else:
            self.models = [str(m).strip() for m in self.models if str(m).strip()] or ["*"]

        if self.api_key is not None:
            cleaned_key = str(self.api_key).strip()
            self.api_key = cleaned_key if cleaned_key else None

        self.enabled = bool(self.enabled)
        if isinstance(self.model_slots, dict):
            self.model_slots = {
                str(k).strip(): int(v)
                for k, v in self.model_slots.items()
                if str(k).strip() and not isinstance(v, bool) and int(v) > 0
            }
        else:
            self.model_slots = {}
        self.max_queue = max(0, int(self.max_queue or 0)) if not isinstance(self.max_queue, bool) else 0

    @property
    def effective_weight(self) -> float:
        return self.operator_weight if self.operator_weight is not None else self.weight

    @property
    def effective_concurrency(self) -> int:
        return min(self.max_concurrent, self.operator_concurrency_cap) if self.operator_concurrency_cap is not None else self.max_concurrent

    @property
    def effective_max_memory_gib(self) -> float:
        if self.operator_max_memory_gib is not None:
            return max(0.0, float(self.operator_max_memory_gib))
        return max(0.0, float(self.max_memory_gib or 0.0))

    def memory_used_gib(self) -> Optional[float]:
        if self.vram_total_mib > 0.0:
            used_mib = max(0.0, float(self.vram_total_mib) - max(0.0, float(self.vram_free_mib)))
            return used_mib / 1024.0
        if isinstance(self.system_resources, dict):
            raw_used = self.system_resources.get("memory_used_gib")
            if isinstance(raw_used, (int, float)) and not isinstance(raw_used, bool):
                return max(0.0, float(raw_used))
            raw_total = self.system_resources.get("memory_total_gib")
            raw_avail = self.system_resources.get("memory_available_gib")
            if (
                isinstance(raw_total, (int, float))
                and not isinstance(raw_total, bool)
                and isinstance(raw_avail, (int, float))
                and not isinstance(raw_avail, bool)
                and float(raw_total) > 0.0
            ):
                return max(0.0, float(raw_total) - max(0.0, float(raw_avail)))
        return None

    def is_memory_over_budget(self) -> bool:
        budget = self.effective_max_memory_gib
        if budget <= 0.0:
            return False
        used = self.memory_used_gib()
        return used is not None and used > budget

    def concurrency_limit(self, model: str = "") -> int:
        cap = self.effective_concurrency
        target = str(model or "").strip()
        if target:
            slot = positive_int(self.model_slots.get(target))
            if slot is not None:
                return min(cap, slot)
            info = self.discovered_metadata.get(target) or {}
            meta_slot = positive_int(info.get("execution_slots")) or positive_int(info.get("max_concurrent"))
            if meta_slot is not None:
                return min(cap, meta_slot)
        return cap

    def context_limit(self, model: str) -> int:
        info = self.discovered_metadata.get(model) or {}
        value = positive_int(info.get("context_window"))
        return min(self.max_ctx, value) if value else self.max_ctx

    def supports_model(self, model: str) -> bool:
        """Return True if this node can serve the requested model ID or alias."""
        if not model or not str(model).strip():
            return True
        target = str(model).strip()
        if "*" in self.models:
            return True
        if target in self.models:
            return True
        if target in self.discovered_models:
            return True
        entries: List[Dict[str, Any]] = []
        for mid, meta in self.discovered_metadata.items():
            if isinstance(meta, dict):
                entries.append({"id": mid, **meta})
        for mid in self.discovered_models:
            if mid and mid != "*":
                entries.append({"id": mid})
        for mid in self.models:
            if mid and mid != "*":
                entries.append({"id": mid})
        resolved = resolve_model_alias(target, entries)
        if resolved != target:
            return resolved in self.models or resolved in self.discovered_models
        return False

    def to_dict(self) -> Dict[str, Any]:
        """Serialize node metadata and live runtime status without exposing api_key."""
        return {
            "name": self.name,
            "url": self.url,
            "tier": self.tier,
            "max_ctx": self.max_ctx,
            "max_concurrent": self.max_concurrent,
            "execution_slots": self.max_concurrent,
            "max_memory_gib": round(float(self.max_memory_gib), 2),
            "operator_max_memory_gib": self.operator_max_memory_gib,
            "effective_max_memory_gib": round(float(self.effective_max_memory_gib), 2),
            "memory_used_gib": (
                round(float(mem_used), 2)
                if (mem_used := self.memory_used_gib()) is not None
                else None
            ),
            "memory_over_budget": self.is_memory_over_budget(),
            "max_queue": self.max_queue,
            "model_slots": dict(self.model_slots),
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
        name=ftc,url=http://100.64.0.11:8989,tier=fast,max_ctx=131072,max_concurrent=1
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
        "max_memory_gib",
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
    if "max_memory_gib" in raw_fields:
        kwargs["max_memory_gib"] = float(raw_fields["max_memory_gib"])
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


def _validate_node_updates(updates: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize partial worker update fields strictly."""
    if not isinstance(updates, dict):
        raise ValueError("Update payload must be a JSON object")
    unknown = sorted(set(updates) - _EDITABLE_NODE_FIELDS)
    if unknown:
        raise ValueError(f"Unsupported field(s): {', '.join(unknown)}")
    if not updates:
        raise ValueError("At least one editable field must be provided")

    cleaned: Dict[str, Any] = {}
    if "url" in updates:
        raw_url = updates["url"]
        if not isinstance(raw_url, str):
            raise ValueError("Field 'url' must be a valid http or https URL")
        clean_url = raw_url.strip().rstrip("/")
        parsed = urlsplit(clean_url)
        if (
            not clean_url
            or any(ch.isspace() for ch in clean_url)
            or parsed.scheme not in ("http", "https")
            or not parsed.netloc
        ):
            raise ValueError("Field 'url' must be a valid http or https URL")
        cleaned["url"] = clean_url

    if "tier" in updates:
        raw_tier = updates["tier"]
        if not isinstance(raw_tier, str):
            raise ValueError(f"Field 'tier' must be one of {sorted(_VALID_TIERS)}")
        tier = raw_tier.strip().lower()
        if tier not in _VALID_TIERS:
            raise ValueError(f"Field 'tier' must be one of {sorted(_VALID_TIERS)}")
        cleaned["tier"] = tier

    if "max_ctx" in updates:
        raw_ctx = updates["max_ctx"]
        if isinstance(raw_ctx, bool) or not isinstance(raw_ctx, int) or raw_ctx <= 0:
            raise ValueError("Field 'max_ctx' must be a positive integer")
        cleaned["max_ctx"] = int(raw_ctx)

    if "max_concurrent" in updates:
        raw_mc = updates["max_concurrent"]
        if isinstance(raw_mc, bool) or not isinstance(raw_mc, int) or raw_mc <= 0:
            raise ValueError("Field 'max_concurrent' must be a positive integer")
        cleaned["max_concurrent"] = int(raw_mc)

    if "max_memory_gib" in updates:
        raw_mem = updates["max_memory_gib"]
        if (
            isinstance(raw_mem, bool)
            or not isinstance(raw_mem, (int, float))
            or not math.isfinite(raw_mem)
            or float(raw_mem) < 0.0
        ):
            raise ValueError("Field 'max_memory_gib' must be a non-negative number")
        cleaned["max_memory_gib"] = float(raw_mem)

    if "weight" in updates:
        raw_w = updates["weight"]
        if (
            isinstance(raw_w, bool)
            or not isinstance(raw_w, (int, float))
            or not math.isfinite(raw_w)
            or float(raw_w) <= 0.0
        ):
            raise ValueError("Field 'weight' must be a positive number")
        cleaned["weight"] = int(raw_w) if type(raw_w) is int else float(raw_w)

    if "draining" in updates:
        raw_drain = updates["draining"]
        if not isinstance(raw_drain, bool):
            raise ValueError("Field 'draining' must be a boolean")
        cleaned["draining"] = raw_drain

    return cleaned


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

    raw_slots = payload.get("model_slots")
    model_slots: Dict[str, int] = {}
    if isinstance(raw_slots, dict):
        for k, v in raw_slots.items():
            mid = str(k).strip()
            if mid and not isinstance(v, bool):
                try:
                    iv = int(v)
                    if iv > 0:
                        model_slots[mid] = iv
                except (TypeError, ValueError):
                    pass
    raw_mc = payload.get("execution_slots") if payload.get("execution_slots") is not None else payload.get("max_concurrent", 1)
    return BackendNode(
        name=str(payload["name"]),
        url=str(payload["url"]),
        tier=str(payload.get("tier", "auto")),
        max_ctx=int(payload.get("max_ctx", 131072)),
        max_concurrent=int(raw_mc),
        max_memory_gib=max(0.0, float(payload.get("max_memory_gib", 0.0) or 0.0)),
        models=models,
        model_slots=model_slots,
        max_queue=max(0, int(payload.get("max_queue", 0) or 0)),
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
        access_control: Optional[AccessController] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._nodes: Dict[str, BackendNode] = {}
        self._node_policies: Dict[str, Dict[str, Any]] = {}
        self._model_policies: Dict[str, Dict[str, Any]] = {}
        self.fast_ctx_threshold = max(1, int(fast_ctx_threshold))
        self.health_interval_s = max(0.5, float(health_interval_s))
        self.probe_timeout_s = max(0.2, float(probe_timeout_s))
        self.strict_node_concurrency = bool(strict_node_concurrency)
        self.worker_secret = str(worker_secret or "")

        self.routing_groups = RoutingGroupRegistry()
        self.cooldowns = NodeCooldownTracker()
        self.sticky_sessions = StickySessionStore()
        self.routing_log = RoutingDecisionLog()
        if access_control is not None:
            try:
                self.routing_groups.load_groups(access_control.list_routing_groups())
            except Exception:
                pass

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
        node.operator_max_memory_gib = policy.get("max_memory_gib")
        if policy.get("url") is not None:
            node.url = str(policy["url"])
        if policy.get("tier") is not None:
            node.tier = str(policy["tier"])
        if policy.get("max_ctx") is not None:
            node.max_ctx = int(policy["max_ctx"])
        if policy.get("max_concurrent") is not None:
            node.max_concurrent = int(policy["max_concurrent"])
        if policy.get("max_memory_gib") is not None:
            node.max_memory_gib = max(0.0, float(policy["max_memory_gib"]))
        if policy.get("weight") is not None:
            w = policy["weight"]
            node.weight = int(w) if type(w) is int else float(w)
        if policy.get("draining") is not None:
            node.draining = bool(policy["draining"])

    def load_node_policies(self, policies: Dict[str, Dict[str, Any]]) -> None:
        with self._lock:
            self._node_policies = dict(policies)
            for node in self._nodes.values():
                self._apply_node_policy(node)

    def load_model_policies(self, configs: List[Dict[str, Any]]) -> None:
        with self._lock:
            self._model_policies = {}
            for cfg in configs:
                mid = str(cfg.get("model_id") or "").strip()
                if not mid:
                    continue
                self._model_policies[mid.lower()] = {
                    "model_id": mid,
                    "pin": bool(cfg.get("keep_hot", False)),
                    "idle_timeout_sec": max(0.0, float(cfg.get("idle_timeout_sec", 0.0) or 0.0)),
                }

    def set_model_policy(self, cfg: Dict[str, Any], *, sync: bool = True) -> None:
        mid = str(cfg.get("model_id") or "").strip()
        if not mid:
            return
        policy = {
            "model_id": mid,
            "pin": bool(cfg.get("keep_hot", False)),
            "idle_timeout_sec": max(0.0, float(cfg.get("idle_timeout_sec", 0.0) or 0.0)),
        }
        with self._lock:
            self._model_policies[mid.lower()] = policy
            targets = [
                n for n in self._nodes.values()
                if n.enabled and n.healthy and not n.draining and n.supports_model(mid)
            ] if sync else []
        for node in targets:
            self._sync_model_policy_to_node(node, mid, policy)

    def _lookup_model_policy_locked(self, model_id: str, meta: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        if not self._model_policies:
            return None
        key = str(model_id or "").strip().lower()
        if key in self._model_policies:
            return self._model_policies[key]
        if isinstance(meta, dict):
            aliases = meta.get("aliases")
            if isinstance(aliases, (list, tuple)):
                for alias in aliases:
                    ak = str(alias or "").strip().lower()
                    if ak in self._model_policies:
                        return self._model_policies[ak]
        return None

    def _sync_model_policy_to_node(self, node: BackendNode, model_id: str, policy: Dict[str, Any]) -> bool:
        """Best-effort push of catalog keep_hot / idle_timeout_sec policy to a worker node."""
        headers: Dict[str, str] = {
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        if node.api_key:
            headers["Authorization"] = f"Bearer {node.api_key}"
        if self.worker_secret:
            headers["X-Zako-Worker-Secret"] = self.worker_secret
        payload = json.dumps({
            "model": model_id,
            "pin": bool(policy["pin"]),
            "idle_timeout_sec": float(policy["idle_timeout_sec"]),
        }).encode("utf-8")
        conn: Optional[http.client.HTTPConnection] = None
        try:
            conn, base_path = _open_http_connection(node.url, timeout=self.probe_timeout_s)
            conn.request("POST", f"{base_path}/internal/engine/policy", body=payload, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            if 200 <= resp.status < 300:
                try:
                    updated = json.loads(raw.decode("utf-8"))
                except Exception:
                    updated = None
                if isinstance(updated, dict):
                    with self._lock:
                        meta = node.discovered_metadata.get(model_id)
                        if isinstance(meta, dict):
                            meta["pin"] = bool(updated.get("pin", policy["pin"]))
                            meta["idle_timeout_sec"] = float(
                                updated.get("idle_timeout_sec", policy["idle_timeout_sec"])
                            )
                return True
        except Exception:
            pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        return False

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

    def update_node(self, name: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Validate and apply partial operator edits to a registered node and its policy."""
        cleaned = _validate_node_updates(updates)
        with self._lock:
            node = self._nodes.get(name)
            if node is None:
                return None
            policy = dict(self._node_policies.get(name, {}))
            policy.update(cleaned)
            policy["updated_at"] = time.time()
            self._node_policies[name] = policy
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
                if not node.model_slots and existing.model_slots:
                    node.model_slots = dict(existing.model_slots)
                if node.max_queue == 0 and existing.max_queue > 0:
                    node.max_queue = existing.max_queue
                if node.max_memory_gib <= 0.0 and existing.max_memory_gib > 0.0:
                    node.max_memory_gib = existing.max_memory_gib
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
        max_concurrent: Optional[int] = None,
        execution_slots: Optional[int] = None,
        max_memory_gib: Optional[float] = None,
        max_queue: Optional[int] = None,
        model_slots: Optional[Dict[str, int]] = None,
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
            hb_slots = execution_slots if execution_slots is not None else max_concurrent
            if hb_slots is not None and not isinstance(hb_slots, bool) and int(hb_slots) > 0:
                node.max_concurrent = int(hb_slots)
            if max_memory_gib is not None and not isinstance(max_memory_gib, bool):
                try:
                    mm = float(max_memory_gib)
                    if mm >= 0.0:
                        node.max_memory_gib = mm
                except (TypeError, ValueError):
                    pass
            if max_queue is not None and not isinstance(max_queue, bool) and int(max_queue) >= 0:
                node.max_queue = int(max_queue)
            if isinstance(model_slots, dict):
                cleaned_slots = {
                    str(k).strip(): int(v)
                    for k, v in model_slots.items()
                    if str(k).strip() and not isinstance(v, bool) and int(v) > 0
                }
                if cleaned_slots:
                    node.model_slots = cleaned_slots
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
            self._apply_node_policy(node)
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
            policy = self._node_policies.get(name)
            if policy is not None and policy.get("draining") is not None:
                policy["draining"] = bool(draining)
                policy["updated_at"] = time.time()
            return node.to_dict()

    def forward_drain_to_node(self, name: str, draining: bool = True) -> Tuple[bool, Optional[int]]:
        """Forward graceful drain state to a worker's /internal/drain endpoint."""
        with self._lock:
            node = self._nodes.get(name)
            if node is None:
                return False, None
            node_url = node.url
            node_api_key = node.api_key
        headers: Dict[str, str] = {
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        if node_api_key:
            headers["Authorization"] = f"Bearer {node_api_key}"
        if self.worker_secret:
            headers["X-Zako-Worker-Secret"] = self.worker_secret
        payload = json.dumps({"draining": bool(draining)}).encode("utf-8")
        conn: Optional[http.client.HTTPConnection] = None
        try:
            conn, base_path = _open_http_connection(node_url, timeout=self.probe_timeout_s)
            conn.request("POST", f"{base_path}/internal/drain", body=payload, headers=headers)
            resp = conn.getresponse()
            resp.read()
            return (200 <= resp.status < 300), int(resp.status)
        except Exception:
            return False, None
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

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

    def _serialize_node(self, node: BackendNode) -> Dict[str, Any]:
        data = node.to_dict()
        data["cooldown"] = self.cooldowns.status(node.name)
        return data

    def list_nodes(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [self._serialize_node(n) for n in self._nodes.values()]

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
                "nodes": [self._serialize_node(n) for n in nodes_list],
            }

    def collect_observed_models(self) -> Dict[str, Dict[str, Any]]:
        """Build per-model observed runtime configuration from live cluster nodes."""
        with self._lock:
            nodes_list = list(self._nodes.values())

        by_model: Dict[str, List[Dict[str, Any]]] = {}
        for node in nodes_list:
            eligible = bool(
                node.enabled and node.healthy and not node.draining and not node.operator_hold
            )
            mids: List[str] = []
            seen: Set[str] = set()
            source_ids = (
                list(node.discovered_models)
                if node.discovered_models
                else [m for m in node.models if m != "*"]
            )
            for mid in source_ids + list(node.model_slots.keys()) + list(node.discovered_metadata.keys()):
                mid_s = str(mid or "").strip()
                if not mid_s or mid_s == "*" or mid_s in seen:
                    continue
                if node.discovered_models and mid_s not in node.discovered_models:
                    continue
                seen.add(mid_s)
                mids.append(mid_s)

            for mid in mids:
                meta = node.discovered_metadata.get(mid) or {}
                slots = node.concurrency_limit(mid)
                ctx_val = positive_int(meta.get("context_window"))
                max_seq = min(ctx_val, node.max_ctx) if ctx_val is not None else node.max_ctx
                max_out = (
                    positive_int(meta.get("max_output_tokens"))
                    or positive_int(meta.get("default_max_tokens"))
                )
                raw_q = meta.get("max_queue")
                max_q = (
                    raw_q
                    if type(raw_q) is int and raw_q >= 0
                    else (node.max_queue if node.max_queue > 0 else None)
                )
                kv_val = meta.get("kv_mode")
                if isinstance(kv_val, str):
                    kv_val = kv_val.strip().lower() or None
                else:
                    kv_val = None
                by_model.setdefault(mid, []).append(
                    {
                        "name": node.name,
                        "url": node.url,
                        "tier": node.tier,
                        "enabled": node.enabled,
                        "healthy": node.healthy,
                        "draining": node.draining,
                        "operator_hold": node.operator_hold,
                        "routing_eligible": eligible,
                        "max_seq": max_seq,
                        "max_output": max_out,
                        "execution_slots": slots,
                        "max_concurrent": slots,
                        "max_queue": max_q,
                        "kv": kv_val,
                        "engine_state": meta.get("engine_state"),
                    }
                )

        observed: Dict[str, Dict[str, Any]] = {}
        for mid, node_entries in sorted(by_model.items()):
            elig = [e for e in node_entries if e["routing_eligible"]]
            if elig:
                seqs = [e["max_seq"] for e in elig if e["max_seq"] is not None]
                outs = [e["max_output"] for e in elig if e["max_output"] is not None]
                slot_vals = [e["execution_slots"] for e in elig if e["execution_slots"] is not None]
                queues = [e["max_queue"] for e in elig if e["max_queue"] is not None]
                kvs = sorted({e["kv"] for e in elig if e["kv"]})
                states = [e["engine_state"] for e in elig if e["engine_state"]]
                peak_slots = max(slot_vals) if slot_vals else None
                observed[mid] = {
                    "model_id": mid,
                    "available": True,
                    "worker_count": len(elig),
                    "max_seq": max(seqs) if seqs else None,
                    "max_output": max(outs) if outs else None,
                    "max_concurrent": peak_slots,
                    "execution_slots": peak_slots,
                    "total_slots": sum(slot_vals) if slot_vals else 0,
                    "max_queue": max(queues) if queues else None,
                    "kv": kvs[0] if len(kvs) == 1 else (",".join(kvs) if kvs else None),
                    "engine_state": "loaded" if "loaded" in states else (states[0] if states else None),
                    "nodes": node_entries,
                }
            else:
                observed[mid] = {
                    "model_id": mid,
                    "available": False,
                    "worker_count": 0,
                    "max_seq": None,
                    "max_output": None,
                    "max_concurrent": None,
                    "execution_slots": None,
                    "total_slots": 0,
                    "max_queue": None,
                    "kv": None,
                    "engine_state": None,
                    "nodes": node_entries,
                }
        return observed

    # ------------------------------------------------------------------
    # Tier-A + Tier-B Selection & Load Accounting
    # ------------------------------------------------------------------

    @staticmethod
    def _hrw_score(prefix_key: str, node: BackendNode) -> float:
        digest = hashlib.sha256(f"{prefix_key}:{node.name}".encode("utf-8")).digest()
        # Uniform in (0, 1] scaled by effective weight / (1 + eff_load)
        unit = (int.from_bytes(digest[:8], "big") + 1) / float((1 << 64) + 1)
        eff_load = max(0, node.active_requests) + max(0, node.queue_depth)
        base = (1.0 + unit) if (prefix_key and prefix_key in node._recent_prefixes) else unit
        return base * (float(node.effective_weight) / float(1 + eff_load))

    def _resolve_model_id_locked(self, requested_model: str) -> str:
        raw = str(requested_model or "").strip()
        if not raw:
            return ""
        entries: List[Dict[str, Any]] = []
        nodes_ordered = sorted(
            self._nodes.values(),
            key=lambda n: (
                0 if (n.enabled and n.healthy and not n.draining and not n.operator_hold) else 1,
                n.name,
            ),
        )
        for node in nodes_ordered:
            for mid, meta in node.discovered_metadata.items():
                if isinstance(meta, dict):
                    entries.append({"id": mid, **meta})
            for mid in node.discovered_models:
                if mid and mid != "*":
                    entries.append({"id": mid})
            for mid in node.models:
                if mid and mid != "*":
                    entries.append({"id": mid})
        return resolve_model_alias(raw, entries)

    def resolve_model_id(self, requested_model: str) -> str:
        """Resolve a requested model ID or alias (case-insensitively) to its canonical model ID."""
        with self._lock:
            return self._resolve_model_id_locked(requested_model)

    def _select_node_locked(
        self,
        *,
        model: str = "",
        prompt_tokens_est: int = 0,
        max_tokens: int = 0,
        prefix_key: str = "",
        messages: Optional[Sequence[Dict[str, Any]]] = None,
        exclude: Optional[Set[str]] = None,
    ) -> Tuple[BackendNode, str, str]:
        """Internal locked selection returning (node, reason, resolved_model)."""
        excluded = exclude or set()
        prompt_est = max(0, int(prompt_tokens_est))
        output_est = max(0, int(max_tokens))
        required_ctx = prompt_est + output_est
        if not prefix_key and messages:
            prefix_key = extract_prefix_key({"model": model, "messages": list(messages)})

        candidates = self.routing_groups.resolve_candidates(model) if model else [""]
        last_error: Optional[Exception] = None
        fallback_cooling: Optional[Tuple[BackendNode, str, str, bool, int]] = None

        for cand_idx, cand_raw in enumerate(candidates):
            canonical_model = self._resolve_model_id_locked(cand_raw) if cand_raw else ""
            eligible = [
                n
                for n in self._nodes.values()
                if n.enabled
                and n.healthy
                and not n.draining
                and not n.operator_hold
                and n.name not in excluded
                and n.supports_model(canonical_model)
            ]
            if not eligible:
                if last_error is None:
                    last_error = LookupError("No healthy backend nodes available")
                continue

            ctx_capable = [n for n in eligible if required_ctx <= n.context_limit(canonical_model)]
            if not ctx_capable:
                if not isinstance(last_error, ClusterSaturatedError):
                    last_error = LookupError("No healthy backend supports requested context length")
                continue

            within_memory = [n for n in ctx_capable if not n.is_memory_over_budget()]
            if not within_memory:
                last_error = ClusterSaturatedError(
                    "All eligible backend nodes exceed their configured memory budget"
                )
                continue

            non_saturated = [
                n for n in within_memory if n.active_requests < n.concurrency_limit(canonical_model)
            ]
            if not non_saturated:
                if self.strict_node_concurrency:
                    last_error = ClusterSaturatedError(
                        "All eligible backend nodes are at max_concurrent capacity"
                    )
                    continue
                pool = [
                    n
                    for n in within_memory
                    if n.operator_concurrency_cap is None
                    or n.active_requests < n.operator_concurrency_cap
                ]
                if not pool:
                    last_error = ClusterSaturatedError("All eligible nodes reached operator concurrency caps")
                    continue
                saturated_fallback = True
            else:
                pool = non_saturated
                saturated_fallback = False

            non_cooling = [n for n in pool if not self.cooldowns.is_cooling_down(n.name)]
            used_cooling = not bool(non_cooling)
            active_pool = non_cooling if non_cooling else pool

            ctx_overflow = required_ctx > self.fast_ctx_threshold
            if ctx_overflow:
                tier_order = ("capacity", "auto", "fast")
            else:
                tier_order = ("fast", "auto", "capacity")

            chosen_tier = ""
            tier_candidates: List[BackendNode] = []
            for tier_name in tier_order:
                cands = [n for n in active_pool if n.tier == tier_name]
                if cands:
                    chosen_tier = tier_name
                    tier_candidates = cands
                    break

            assert tier_candidates, "pool was non-empty so at least one tier must match"

            sticky_hit = False
            chosen: Optional[BackendNode] = None
            if prefix_key:
                pinned_name = self.sticky_sessions.get(prefix_key, canonical_model or model)
                if pinned_name:
                    for cand_node in tier_candidates:
                        if cand_node.name == pinned_name:
                            chosen = cand_node
                            sticky_hit = True
                            break

            if chosen is not None:
                strategy_tag = "sticky"
            elif prefix_key:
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
            elif chosen_tier != tier_order[0] and not sticky_hit:
                reason = f"spill:{chosen_tier}+{strategy_tag}"
            elif saturated_fallback:
                reason = f"tier:{chosen_tier}+saturated"
            else:
                reason = f"tier:{chosen_tier}+{strategy_tag}"

            if used_cooling:
                if fallback_cooling is None:
                    fallback_cooling = (chosen, reason, canonical_model, sticky_hit, cand_idx)
                continue

            self.routing_log.record(
                {
                    "requested_model": model,
                    "resolved_model": canonical_model,
                    "node": chosen.name,
                    "reason": reason,
                    "sticky_hit": sticky_hit,
                    "candidates": list(candidates),
                    "candidate_index": cand_idx,
                    "failover": bool(excluded) or cand_idx > 0,
                    "cooling_fallback": False,
                }
            )
            return chosen, reason, canonical_model

        if fallback_cooling is not None:
            chosen, reason, canonical_model, sticky_hit, cand_idx = fallback_cooling
            self.routing_log.record(
                {
                    "requested_model": model,
                    "resolved_model": canonical_model,
                    "node": chosen.name,
                    "reason": reason,
                    "sticky_hit": sticky_hit,
                    "candidates": list(candidates),
                    "candidate_index": cand_idx,
                    "failover": bool(excluded) or cand_idx > 0,
                    "cooling_fallback": True,
                }
            )
            return chosen, reason, canonical_model

        raise last_error if last_error is not None else LookupError("No healthy backend nodes available")

    def select_node(
        self,
        *,
        model: str = "",
        prompt_tokens_est: int = 0,
        max_tokens: int = 0,
        prefix_key: str = "",
        messages: Optional[Sequence[Dict[str, Any]]] = None,
        exclude: Optional[Set[str]] = None,
    ) -> Tuple[BackendNode, str]:
        """Select the best backend node using Tier-A context/memory/saturation + Tier-B HRW."""
        with self._lock:
            chosen, reason, _ = self._select_node_locked(
                model=model,
                prompt_tokens_est=prompt_tokens_est,
                max_tokens=max_tokens,
                prefix_key=prefix_key,
                messages=messages,
                exclude=exclude,
            )
            return chosen, reason

    def select_and_acquire_node_with_model(
        self,
        *,
        model: str = "",
        prompt_tokens_est: int = 0,
        max_tokens: int = 0,
        prefix_key: str = "",
        exclude: Optional[Set[str]] = None,
    ) -> Tuple[BackendNode, str, str]:
        """Atomically select a backend node + resolved model and reserve an active slot."""
        with self._lock:
            chosen, reason, resolved_model = self._select_node_locked(
                model=model,
                prompt_tokens_est=prompt_tokens_est,
                max_tokens=max_tokens,
                prefix_key=prefix_key,
                exclude=exclude,
            )
            chosen.active_requests += 1
            return chosen, reason, resolved_model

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
        chosen, reason, _ = self.select_and_acquire_node_with_model(
            model=model,
            prompt_tokens_est=prompt_tokens_est,
            max_tokens=max_tokens,
            prefix_key=prefix_key,
            exclude=exclude,
        )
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
        probed_max_concurrent: Optional[int] = None
        probed_max_memory_gib: Optional[float] = None
        probed_max_queue: Optional[int] = None
        probed_model_slots: Dict[str, int] = {}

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
                    if isinstance(parsed_health, dict):
                        if isinstance(parsed_health.get("system_resources"), dict):
                            probed_sys_res = dict(parsed_health["system_resources"])
                        mc = positive_int(parsed_health.get("execution_slots")) or positive_int(
                            parsed_health.get("max_concurrent")
                        )
                        if mc is not None:
                            probed_max_concurrent = mc
                        mm = parsed_health.get("max_memory_gib")
                        if isinstance(mm, (int, float)) and not isinstance(mm, bool) and float(mm) >= 0.0:
                            probed_max_memory_gib = float(mm)
                        mq = parsed_health.get("max_queue")
                        if type(mq) is int and mq >= 0:
                            probed_max_queue = mq
                        ms = parsed_health.get("model_slots")
                        if isinstance(ms, dict):
                            for k, v in ms.items():
                                mid_k = str(k).strip()
                                iv = positive_int(v)
                                if mid_k and iv is not None:
                                    probed_model_slots[mid_k] = iv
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
                        for mid_k, meta in discovered_metadata.items():
                            if not isinstance(meta, dict):
                                continue
                            ms_val = positive_int(meta.get("execution_slots")) or positive_int(
                                meta.get("max_concurrent")
                            )
                            if ms_val is not None and mid_k not in probed_model_slots:
                                probed_model_slots[mid_k] = ms_val
            except Exception:
                pass
            finally:
                if mconn is not None:
                    try:
                        mconn.close()
                    except Exception:
                        pass

        pending_policy_syncs: List[Tuple[str, Dict[str, Any]]] = []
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
            if probed_model_slots:
                node.model_slots = dict(probed_model_slots)
            if probed_max_concurrent is not None:
                node.max_concurrent = probed_max_concurrent
            if probed_max_memory_gib is not None:
                node.max_memory_gib = probed_max_memory_gib
            if probed_max_queue is not None:
                node.max_queue = probed_max_queue
            self._apply_node_policy(node)
            if healthy and discovered_metadata and self._model_policies:
                for mid_k, meta in discovered_metadata.items():
                    if not isinstance(meta, dict):
                        continue
                    pol = self._lookup_model_policy_locked(mid_k, meta)
                    if pol is None:
                        continue
                    obs_pin = meta.get("pin")
                    obs_idle = meta.get("idle_timeout_sec")
                    if obs_pin is None and obs_idle is None:
                        continue
                    pin_mismatch = (obs_pin is not None and bool(obs_pin) != bool(pol["pin"]))
                    idle_mismatch = (
                        obs_idle is not None
                        and abs(float(obs_idle) - float(pol["idle_timeout_sec"])) > 1e-6
                    )
                    if pin_mismatch or idle_mismatch:
                        pending_policy_syncs.append((mid_k, dict(pol)))
        for mid_k, pol in pending_policy_syncs:
            self._sync_model_policy_to_node(node, mid_k, pol)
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
        router.load_model_policies(access_controller.list_model_configs())
        try:
            router.routing_groups.load_groups(access_controller.list_routing_groups())
        except Exception:
            pass
    effective_worker_secret = str(worker_secret or router.worker_secret or "")
    key_policy_enforcer = KeyPolicyEnforcer()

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
            if actor is not None and access_controller is not None and self.command in ("POST", "PUT", "PATCH", "DELETE") and (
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
            return send_access_error(self, exc)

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
            return require_admin(self, access_controller, server_label="gateway")

        def _require_super_admin(self) -> Optional[AuthContext]:
            return require_super_admin(self, access_controller, server_label="gateway")

        def _require_user(
            self, *, allow_password_change_pending: bool = False
        ) -> Optional[AuthContext]:
            return require_user(
                self,
                access_controller,
                allow_password_change_pending=allow_password_change_pending,
                server_label="gateway",
            )

        def _authenticate_inference(self, query_str: str = "") -> Optional[AuthContext]:
            assert access_controller is not None
            headers_for_auth: Any = self.headers
            if not (self.headers.get("Authorization") or "").strip():
                alt_key = (
                    (self.headers.get("x-api-key") or "").strip()
                    or (self.headers.get("x-goog-api-key") or "").strip()
                )
                if not alt_key and query_str:
                    qs = parse_qs(query_str)
                    q_keys = qs.get("key")
                    if q_keys and q_keys[0].strip():
                        alt_key = q_keys[0].strip()
                if alt_key:
                    headers_copy: Dict[str, str] = {k: v for k, v in self.headers.items()}
                    headers_copy["Authorization"] = f"Bearer {alt_key}"
                    headers_for_auth = headers_copy
            try:
                return access_controller.authenticate_request(
                    headers_for_auth,
                    require_admin=False,
                    allow_password_change_pending=False,
                )
            except AccessControlError as exc:
                self._send_access_error(exc)
                return None

        def _enforce_key_policy(
            self,
            auth_ctx: Optional[AuthContext],
            *,
            model: str = "",
            estimated_tokens: int = 0,
        ) -> bool:
            if auth_ctx is None or not auth_ctx.key_id or not auth_ctx.policy:
                return True
            try:
                pol = _key_policies.validate_key_policy(auth_ctx.policy)
            except ValueError as exc:
                self._send_error(403, str(exc), "permission_error", "invalid_key_policy")
                return False
            decision = key_policy_enforcer.check_request(
                auth_ctx.key_id,
                pol,
                model=model or None,
                estimated_tokens=max(0, int(estimated_tokens)),
                total_tokens_used=max(0, int(getattr(auth_ctx, "total_tokens_used", 0) or 0)),
            )
            if not decision.allowed:
                err_type = (
                    "authentication_error"
                    if decision.status_code == 401
                    else ("permission_error" if decision.status_code == 403 else "rate_limit_error")
                )
                extra_headers = (
                    {"Retry-After": str(decision.retry_after_s)}
                    if decision.retry_after_s is not None
                    else None
                )
                self._send_error(
                    decision.status_code,
                    decision.message,
                    err_type,
                    decision.error_code,
                    extra_headers=extra_headers,
                )
                return False
            return True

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
            return parse_expires_at(raw)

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
                if handle_management_get(
                    self,
                    access_controller,
                    path,
                    query_str,
                    observed_models_fn=router.collect_observed_models,
                    system_resources_fn=lambda: {
                        "host": (sr := self._collect_cluster_system_resources())["host"],
                        "nodes": sr["nodes"],
                    },
                    router=router,
                ):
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

                if path == "/admin/api/system-resources":
                    if self._require_admin() is None:
                        return
                    self._send_json(200, self._collect_cluster_system_resources())
                    return

                if path == "/admin/api/cluster":
                    if self._require_admin() is None:
                        return
                    cluster_status = router.get_cluster_status()
                    observed_map = router.collect_observed_models()
                    cluster_status["observed_models"] = [
                        dict(v) for _, v in sorted(observed_map.items())
                    ]
                    if access_controller is not None:
                        reconciled = reconcile_model_catalog(
                            access_controller.list_model_configs(),
                            observed_map,
                        )
                        cluster_status["config_drift"] = reconciled["config_drift"]
                        cluster_status["unplanned_models"] = reconciled["unplanned_models"]
                    self._send_json(200, cluster_status)
                    return

                if path == "/admin/api/routing/groups":
                    if self._require_admin() is None:
                        return
                    self._send_json(200, {"groups": router.routing_groups.list_groups()})
                    return

                if path == "/admin/api/routing/decisions":
                    if self._require_admin() is None:
                        return
                    qs = parse_qs(query_str)
                    raw_limit = (qs.get("limit") or ["100"])[0]
                    try:
                        limit = max(1, min(1000, int(raw_limit)))
                    except (TypeError, ValueError):
                        limit = 100
                    self._send_json(
                        200,
                        {
                            "decisions": router.routing_log.list_recent(limit),
                            "sticky": router.sticky_sessions.stats(),
                            "cooldowns": router.cooldowns.all_statuses(),
                        },
                    )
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
                    model_limit = node.concurrency_limit(mid)
                    entry_slots = (
                        positive_int(entry.get("execution_slots"))
                        or positive_int(entry.get("max_concurrent"))
                        or model_limit
                    )
                    eff_slots = min(entry_slots, model_limit)
                    entry = {**entry, "context_window": min(ctx, node.max_ctx) if ctx else node.max_ctx,
                             "execution_slots": eff_slots,
                             "max_concurrent": eff_slots,
                             "max_queue": entry.get("max_queue") if type(entry.get("max_queue")) is int else node.max_queue,
                             "available_slots": max(0, eff_slots - node.active_requests),
                             "metadata_source": entry.get("metadata_source", "worker"),
                             "routing_eligible": True}
                    scoped = public_model(entry,auth)
                    if scoped is not None:
                        candidates.setdefault(mid,[]).append(scoped)
            merged = []
            for mid, entries in sorted(candidates.items()):
                # Keep model-specific limits from one coherent worker capability set.
                best = max(entries, key=lambda e: (e.get("context_window") or 0, e.get("max_output_tokens") or 0))
                total_slots = sum(
                    positive_int(e.get("max_concurrent")) or positive_int(e.get("execution_slots")) or 0
                    for e in entries
                )
                avail_slots = sum(max(0, int(e.get("available_slots") or 0)) for e in entries)
                if total_slots > 0:
                    avail_slots = min(avail_slots, total_slots)
                best = dict(best, worker_count=len(entries), available_slots=avail_slots)
                if auth is not None:
                    best["available_slots"] = min(best["available_slots"], auth.eff_max_concurrent)
                    if isinstance(best.get("limits"), dict):
                        limits = dict(best["limits"])
                        if total_slots > 0:
                            limits["max_concurrent_requests"] = min(auth.eff_max_concurrent, total_slots)
                        ctx_win = positive_int(best.get("context_window"))
                        if ctx_win is not None:
                            limits["max_context_tokens"] = min(auth.eff_max_ctx, ctx_win)
                        best["limits"] = limits
                merged.append(best)
            self._send_json(200, {"object": "list", "data": merged})

        def _handle_cluster_node_update(self, path: str) -> bool:
            if not path.startswith("/admin/api/cluster/nodes/"):
                return False
            raw_name = path[len("/admin/api/cluster/nodes/") :]
            if not raw_name or "/" in raw_name:
                return False
            actor = self._require_admin()
            if actor is None:
                return True
            name = unquote(raw_name)
            existing = router.get_node(name)
            if existing is None:
                self._send_error(
                    404,
                    f"Node '{name}' not found",
                    "invalid_request_error",
                    "node_not_found",
                )
                return True
            body = self._read_json_object()
            if body is None:
                return True
            try:
                cleaned = _validate_node_updates(body)
            except ValueError as exc:
                self._send_error(
                    400, str(exc), "invalid_request_error", "invalid_node"
                )
                return True
            old_draining = existing.draining
            if access_controller is not None:
                persisted = access_controller.set_node_policy(
                    name,
                    cleaned,
                    strict_policy_bounds=False,
                    actor_id=actor.user_id,
                    actor_name=actor.username,
                    event_type="node.updated",
                )
                updated_node = router.set_node_policy(name, persisted)
            else:
                updated_node = router.update_node(name, cleaned)
            if updated_node is None:
                self._send_error(
                    404,
                    f"Node '{name}' not found",
                    "invalid_request_error",
                    "node_not_found",
                )
                return True
            if "draining" in cleaned and bool(cleaned["draining"]) != old_draining:
                router.forward_drain_to_node(name, draining=bool(cleaned["draining"]))
            self._send_json(200, {"ok": True, "node": updated_node})
            return True

        def do_PATCH(self) -> None:
            self._operator_actor = None
            self._body_consumed = False
            try:
                path = self.path.split("?", 1)[0]
                if path.startswith("/admin/api/keys/") and path.endswith("/policy"):
                    raw_kid = path[len("/admin/api/keys/") : -len("/policy")]
                    if raw_kid and "/" not in raw_kid:
                        if self._require_admin() is None:
                            return
                        assert access_controller is not None
                        key_id = unquote(raw_kid)
                        body = self._read_json_object()
                        if body is None:
                            return
                        policy_raw = body["policy"] if "policy" in body else body
                        if policy_raw is not None and not isinstance(policy_raw, dict):
                            self._send_error(
                                400,
                                "Field 'policy' must be a JSON object or null",
                                "invalid_request_error",
                                "invalid_policy",
                            )
                            return
                        try:
                            validated = _key_policies.validate_key_policy(policy_raw)
                        except ValueError as exc:
                            self._send_error(
                                400, str(exc), "invalid_request_error", "invalid_policy"
                            )
                            return
                        updated = access_controller.update_api_key_policy(key_id, policy_raw)
                        if not updated:
                            self._send_error(
                                404,
                                f"API key '{key_id}' not found",
                                "invalid_request_error",
                                "key_not_found",
                            )
                            return
                        self._send_json(
                            200,
                            {"ok": True, "policy": _key_policies.policy_to_dict(validated)},
                        )
                        return

                if handle_management_patch(
                    self,
                    access_controller,
                    path,
                    on_model_config_updated=router.set_model_policy,
                ):
                    return
                if self._handle_cluster_node_update(path):
                    return
                self._send_error(404, f"Not found: {path}", "invalid_request_error", "not_found")
            except AccessControlError as exc:
                self._send_access_error(exc)
            except Exception as exc:
                sys.stderr.write(f"[gateway] PATCH failed: {exc}\n")
                self._send_error(500, str(exc), "server_error", "internal_error")
            finally:
                self._drain_request_body()

        def do_PUT(self) -> None:
            self._operator_actor = None
            self._body_consumed = False
            try:
                path = self.path.split("?", 1)[0]
                if path.startswith("/admin/api/routing/groups/"):
                    raw_name = path[len("/admin/api/routing/groups/") :]
                    if raw_name and "/" not in raw_name:
                        if self._require_admin() is None:
                            return
                        name = unquote(raw_name)
                        body = self._read_json_object()
                        if body is None:
                            return
                        try:
                            group = router.routing_groups.set_group(
                                name,
                                members=body.get("members") or [],
                                strategy=str(body.get("strategy") or "priority"),
                                description=str(body.get("description") or ""),
                            )
                            if access_controller is not None:
                                access_controller.upsert_routing_group(
                                    name,
                                    group["members"],
                                    strategy=group["strategy"],
                                    description=group["description"],
                                )
                        except ValueError as exc:
                            self._send_error(
                                400, str(exc), "invalid_request_error", "invalid_routing_group"
                            )
                            return
                        self._send_json(200, {"ok": True, "group": group})
                        return

                if self._handle_cluster_node_update(path):
                    return
                self._send_error(404, f"Not found: {path}", "invalid_request_error", "not_found")
            except AccessControlError as exc:
                self._send_access_error(exc)
            except Exception as exc:
                sys.stderr.write(f"[gateway] PUT failed: {exc}\n")
                self._send_error(500, str(exc), "server_error", "internal_error")
            finally:
                self._drain_request_body()

        def do_DELETE(self) -> None:
            self._operator_actor = None
            self._body_consumed = False
            try:
                path = self.path.split("?", 1)[0]
                if handle_management_delete(self, access_controller, path):
                    return

                if path.startswith("/admin/api/routing/groups/"):
                    raw_name = path[len("/admin/api/routing/groups/") :]
                    if raw_name and "/" not in raw_name:
                        if self._require_admin() is None:
                            return
                        name = unquote(raw_name)
                        deleted_mem = router.routing_groups.delete_group(name)
                        deleted_db = (
                            access_controller.delete_routing_group(name)
                            if access_controller is not None
                            else False
                        )
                        if not (deleted_mem or deleted_db):
                            self._send_error(
                                404,
                                f"Routing group '{name}' not found",
                                "invalid_request_error",
                                "routing_group_not_found",
                            )
                            return
                        self._send_json(200, {"ok": True})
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
                path, _, query_str = self.path.partition("?")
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
                    expires_at = parse_expires_at(body.get("expires_at"))
                    policy_raw = body.get("policy")
                    if policy_raw is not None and not isinstance(policy_raw, dict):
                        self._send_error(
                            400,
                            "Field 'policy' must be a JSON object",
                            "invalid_request_error",
                            "invalid_policy",
                        )
                        return
                    if policy_raw is not None:
                        try:
                            _key_policies.validate_key_policy(policy_raw)
                        except ValueError as exc:
                            self._send_error(
                                400, str(exc), "invalid_request_error", "invalid_policy"
                            )
                            return
                    created_key = access_controller.create_key(
                        user_id=raw_uid.strip(),
                        name=body.get("name", "default"),
                        expires_at=expires_at,
                        policy=policy_raw,
                    )
                    self._send_json(201, created_key)
                    return

                if path == "/admin/api/routing/groups":
                    if self._require_admin() is None:
                        return
                    body = self._read_json_object()
                    if body is None:
                        return
                    name = str(body.get("name") or "").strip()
                    try:
                        group = router.routing_groups.set_group(
                            name,
                            members=body.get("members") or [],
                            strategy=str(body.get("strategy") or "priority"),
                            description=str(body.get("description") or ""),
                        )
                        if access_controller is not None:
                            access_controller.upsert_routing_group(
                                name,
                                group["members"],
                                strategy=group["strategy"],
                                description=group["description"],
                            )
                    except ValueError as exc:
                        self._send_error(
                            400, str(exc), "invalid_request_error", "invalid_routing_group"
                        )
                        return
                    self._send_json(200, {"ok": True, "group": group})
                    return

                if path.startswith("/admin/api/cluster/nodes/") and path.endswith("/cooldown/clear"):
                    raw_name = path[len("/admin/api/cluster/nodes/") : -len("/cooldown/clear")]
                    if raw_name and "/" not in raw_name:
                        if self._require_admin() is None:
                            return
                        name = unquote(raw_name)
                        if router.get_node(name) is None:
                            self._send_error(
                                404,
                                f"Node '{name}' not found",
                                "invalid_request_error",
                                "node_not_found",
                            )
                            return
                        router.cooldowns.clear(name)
                        self._send_json(
                            200,
                            {"ok": True, "cooldown": router.cooldowns.status(name)},
                        )
                        return

                if handle_management_post(
                    self,
                    access_controller,
                    path,
                    server_label="gateway",
                    on_model_config_updated=router.set_model_policy,
                ):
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
                        if access_controller is not None:
                            existing_pol = access_controller.list_node_policies().get(name)
                            if existing_pol is not None and existing_pol.get("draining") is not None:
                                access_controller.set_node_policy(
                                    name,
                                    {"draining": draining_flag},
                                    strict_policy_bounds=False,
                                )
                        worker_forwarded, worker_status = router.forward_drain_to_node(
                            name, draining=draining_flag
                        )
                        self._send_json(
                            200,
                            {
                                "draining": updated_node["draining"],
                                "active_requests": updated_node["active_requests"],
                                "worker_forwarded": worker_forwarded,
                                "worker_status": worker_status,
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
                    hb_model_slots = body.get("model_slots")
                    if hb_model_slots is not None and not isinstance(hb_model_slots, dict):
                        self._send_error(
                            400,
                            "Field 'model_slots' must be an object",
                            "invalid_request_error",
                            "invalid_request",
                        )
                        return
                    updated_node = router.heartbeat_node(
                        name,
                        active_requests=body.get("active_requests"),
                        queue_depth=body.get("queue_depth"),
                        max_concurrent=body.get("max_concurrent"),
                        execution_slots=body.get("execution_slots"),
                        max_memory_gib=body.get("max_memory_gib"),
                        max_queue=body.get("max_queue"),
                        model_slots=hb_model_slots,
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

                if path in ("/v1/chat/completions", "/v1/completions"):
                    self._handle_inference_proxy(path, protocol="openai", query_str=query_str)
                    return

                if path == "/v1/messages":
                    self._handle_inference_proxy(
                        "/v1/chat/completions", protocol="anthropic", query_str=query_str
                    )
                    return

                if path == "/v1/responses":
                    self._handle_inference_proxy(
                        "/v1/chat/completions", protocol="responses", query_str=query_str
                    )
                    return

                if path.startswith("/v1beta/models/") and (
                    path.endswith(":generateContent") or path.endswith(":streamGenerateContent")
                ):
                    is_gem_stream = path.endswith(":streamGenerateContent")
                    suffix = ":streamGenerateContent" if is_gem_stream else ":generateContent"
                    raw_model_part = path[len("/v1beta/models/") : -len(suffix)]
                    if raw_model_part and "/" not in raw_model_part:
                        self._handle_inference_proxy(
                            "/v1/chat/completions",
                            protocol="gemini",
                            query_str=query_str,
                            gemini_model=unquote(raw_model_part),
                            gemini_stream=is_gem_stream,
                        )
                        return

                self._send_error(404, f"Not found: {path}", "invalid_request_error", "not_found")
            except AccessControlError as exc:
                self._send_access_error(exc)
            except Exception as exc:
                sys.stderr.write(f"[gateway] POST failed: {exc}\n")
                self._send_error(500, str(exc), "server_error", "internal_error")
            finally:
                self._drain_request_body()

        def _handle_inference_proxy(
            self,
            path: str,
            *,
            protocol: str = "openai",
            query_str: str = "",
            gemini_model: str = "",
            gemini_stream: bool = False,
        ) -> None:
            auth_ctx: Optional[AuthContext] = None
            if access_controller is not None and access_controller.is_auth_enabled():
                auth_ctx = self._authenticate_inference(query_str=query_str)
                if auth_ctx is None:
                    return

            raw_body = self._read_json_object()
            if raw_body is None:
                return

            try:
                if protocol == "anthropic":
                    body = _protocol_translation.anthropic_to_openai_request(raw_body)
                elif protocol == "responses":
                    body = _protocol_translation.responses_to_openai_request(raw_body)
                elif protocol == "gemini":
                    body = _protocol_translation.gemini_to_openai_request(raw_body, gemini_model)
                    body["stream"] = bool(gemini_stream)
                else:
                    body = raw_body
            except (ValueError, TypeError, KeyError) as exc:
                self._send_error(400, str(exc), "invalid_request_error", "invalid_request")
                return

            raw_model = str(body.get("model") or "").strip()
            model = router.resolve_model_id(raw_model) if raw_model else ""
            prompt_tokens_est = estimate_prompt_tokens(body)
            if not self._enforce_key_policy(
                auth_ctx,
                model=raw_model or model,
                estimated_tokens=prompt_tokens_est,
            ):
                return

            forwarded_body = dict(body)
            if model and model != raw_model:
                forwarded_body["model"] = model
            prefix_key = extract_prefix_key(forwarded_body)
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
                tried: Set[str] = set()
                max_attempts = max(3, min(8, len(router.list_nodes()) + 1))
                last_exc: Optional[Exception] = None
                last_5xx: Optional[Tuple[int, str, bytes, str, str]] = None

                def _send_saved_5xx(saved: Tuple[int, str, bytes, str, str]) -> None:
                    st_code, st_ct, st_body, st_node, st_reason = saved
                    self.send_response(st_code)
                    self._send_cors()
                    self.send_header("Content-Type", st_ct)
                    self.send_header("Content-Length", str(len(st_body)))
                    self.send_header("X-Zako-Node", st_node)
                    self.send_header("X-Zako-Route", st_reason)
                    self.end_headers()
                    self.wfile.write(st_body)
                    self.wfile.flush()

                for _attempt in range(max_attempts):
                    try:
                        node, reason, resolved_model = router.select_and_acquire_node_with_model(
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
                        if last_5xx is not None:
                            _send_saved_5xx(last_5xx)
                        elif last_exc is not None:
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

                    attempt_body = dict(forwarded_body)
                    if resolved_model:
                        attempt_body["model"] = resolved_model
                    encoded_body = json.dumps(attempt_body, ensure_ascii=False).encode("utf-8")

                    conn: Optional[http.client.HTTPConnection] = None
                    resp: Optional[http.client.HTTPResponse] = None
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
                        if is_stream:
                            with ClientDisconnectMonitor(
                                getattr(self, "connection", None),
                                on_disconnect=lambda: close_http_connection_immediately(conn, resp),
                            ) as disc_mon:
                                resp = conn.getresponse()
                                resp_headers_t = time.monotonic()
                                if disc_mon.cancel_event.is_set():
                                    response_started = True
                                    upstream_ok = True
                                    close_http_connection_immediately(conn, resp)
                                    return

                                if resp.status >= 500:
                                    err_body = resp.read()
                                    err_ct = resp.getheader("Content-Type") or "application/json; charset=utf-8"
                                    router.cooldowns.record_failure(node.name, f"HTTP {resp.status}")
                                    tried.add(node.name)
                                    last_5xx = (resp.status, err_ct, err_body, node.name, reason)
                                    continue

                                # Response received from backend — no more failover retries.
                                response_started = True
                                upstream_ok = 200 <= resp.status < 500
                                if 200 <= resp.status < 400:
                                    recorded_error = False
                                if 200 <= resp.status < 300:
                                    router.cooldowns.record_success(node.name)
                                    if prefix_key:
                                        router.sticky_sessions.pin(
                                            prefix_key, node.name, resolved_model or model
                                        )
                                upstream_ct = resp.getheader("Content-Type") or "text/event-stream; charset=utf-8"

                                if (
                                    "text/event-stream" in upstream_ct.lower()
                                    or (200 <= resp.status < 300)
                                ):
                                    out_ct = (
                                        "text/event-stream; charset=utf-8"
                                        if protocol != "openai"
                                        else upstream_ct
                                    )
                                    try:
                                        self.send_response(resp.status)
                                        self._send_cors()
                                        self.send_header("Content-Type", out_ct)
                                        self.send_header("Cache-Control", "no-cache")
                                        self.send_header("Connection", "close")
                                        self.send_header("X-Zako-Node", node.name)
                                        self.send_header("X-Zako-Route", reason)
                                        self.end_headers()
                                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                                        close_http_connection_immediately(conn, resp)
                                        return
                                    self.close_connection = True

                                    stream_translator: Any = None
                                    if protocol == "anthropic":
                                        stream_translator = _protocol_translation.AnthropicStreamTranslator(
                                            requested_model=raw_model or resolved_model or None
                                        )
                                    elif protocol == "responses":
                                        stream_translator = _protocol_translation.ResponsesStreamTranslator(
                                            requested_model=raw_model or resolved_model or None
                                        )
                                    stream_finished = False
                                    first_chunk_t: Optional[float] = None
                                    while not disc_mon.cancel_event.is_set():
                                        try:
                                            line = resp.readline()
                                        except (OSError, http.client.HTTPException):
                                            close_http_connection_immediately(conn, resp)
                                            return
                                        if not line:
                                            break
                                        chunk_obj: Any = None
                                        is_done_marker = False
                                        if line.startswith(b"data:"):
                                            payload_bytes = line[5:].strip()
                                            if payload_bytes == b"[DONE]":
                                                is_done_marker = True
                                            elif payload_bytes:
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
                                        try:
                                            if protocol == "openai":
                                                self.wfile.write(line)
                                                self.wfile.flush()
                                            elif stream_translator is not None:
                                                if isinstance(chunk_obj, dict):
                                                    for ev_name, ev_data in stream_translator.feed_chunk(chunk_obj):
                                                        ev_bytes = (
                                                            f"event: {ev_name}\n"
                                                            f"data: {json.dumps(ev_data, ensure_ascii=False)}\n\n"
                                                        ).encode("utf-8")
                                                        self.wfile.write(ev_bytes)
                                                    self.wfile.flush()
                                                elif is_done_marker and not stream_finished:
                                                    stream_finished = True
                                                    for ev_name, ev_data in stream_translator.finish():
                                                        ev_bytes = (
                                                            f"event: {ev_name}\n"
                                                            f"data: {json.dumps(ev_data, ensure_ascii=False)}\n\n"
                                                        ).encode("utf-8")
                                                        self.wfile.write(ev_bytes)
                                                    self.wfile.flush()
                                            elif protocol == "gemini":
                                                if isinstance(chunk_obj, dict):
                                                    gem_chunk = _protocol_translation.openai_chunk_to_gemini_chunk(
                                                        chunk_obj
                                                    )
                                                    if gem_chunk is not None:
                                                        self.wfile.write(
                                                            f"data: {json.dumps(gem_chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                                                        )
                                                        self.wfile.flush()
                                        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                                            close_http_connection_immediately(conn, resp)
                                            return

                                    if (
                                        stream_translator is not None
                                        and not stream_finished
                                        and not disc_mon.cancel_event.is_set()
                                    ):
                                        try:
                                            for ev_name, ev_data in stream_translator.finish():
                                                ev_bytes = (
                                                    f"event: {ev_name}\n"
                                                    f"data: {json.dumps(ev_data, ensure_ascii=False)}\n\n"
                                                ).encode("utf-8")
                                                self.wfile.write(ev_bytes)
                                            self.wfile.flush()
                                        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                                            close_http_connection_immediately(conn, resp)
                                            return

                                    if disc_mon.cancel_event.is_set():
                                        close_http_connection_immediately(conn, resp)
                                        return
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
                        else:
                            resp = conn.getresponse()
                            resp_headers_t = time.monotonic()

                            if resp.status >= 500:
                                err_body = resp.read()
                                err_ct = resp.getheader("Content-Type") or "application/json; charset=utf-8"
                                router.cooldowns.record_failure(node.name, f"HTTP {resp.status}")
                                tried.add(node.name)
                                last_5xx = (resp.status, err_ct, err_body, node.name, reason)
                                continue

                            # Response received from backend — no more failover retries.
                            response_started = True
                            upstream_ok = 200 <= resp.status < 500
                            if 200 <= resp.status < 400:
                                recorded_error = False
                            if 200 <= resp.status < 300:
                                router.cooldowns.record_success(node.name)
                                if prefix_key:
                                    router.sticky_sessions.pin(
                                        prefix_key, node.name, resolved_model or model
                                    )
                            upstream_ct = resp.getheader("Content-Type") or "application/json; charset=utf-8"

                        raw_resp = resp.read()
                        done_t = time.monotonic()
                        resp_obj: Any = None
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
                            if protocol != "openai" and isinstance(resp_obj, dict):
                                if protocol == "anthropic":
                                    translated = _protocol_translation.openai_to_anthropic_response(
                                        resp_obj, requested_model=raw_model or resolved_model or None
                                    )
                                elif protocol == "responses":
                                    translated = _protocol_translation.openai_to_responses_response(
                                        resp_obj, requested_model=raw_model or resolved_model or None
                                    )
                                else:
                                    translated = _protocol_translation.openai_to_gemini_response(
                                        resp_obj
                                    )
                                raw_resp = json.dumps(translated, ensure_ascii=False).encode("utf-8")
                                upstream_ct = "application/json; charset=utf-8"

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
                        router.cooldowns.record_failure(node.name, str(exc))
                        router.mark_unhealthy(node.name, str(exc))
                        continue
                    finally:
                        router.release_node(node.name, ok=upstream_ok)
                        if resp is not None or conn is not None:
                            close_http_connection_immediately(conn, resp)

                if last_5xx is not None:
                    _send_saved_5xx(last_5xx)
                    return

                self._send_error(
                    502,
                    f"All backend retry attempts failed: {last_exc}",
                    "server_error",
                    "bad_gateway",
                )
            finally:
                if auth_ctx is not None and auth_ctx.key_id and not recorded_error:
                    total_toks = max(0, int(recorded_prompt_tokens)) + max(
                        0, int(recorded_completion_tokens)
                    )
                    if total_toks > 0:
                        key_policy_enforcer.record_tokens(auth_ctx.key_id, total_toks)
                if lease is not None:
                    lease.release(
                        prompt_tokens=recorded_prompt_tokens,
                        completion_tokens=recorded_completion_tokens,
                        error=recorded_error,
                        latency_ms=(time.monotonic() - req_t0) * 1000.0,
                        model=model,
                    )

    GatewayHandler.key_policy_enforcer = key_policy_enforcer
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
