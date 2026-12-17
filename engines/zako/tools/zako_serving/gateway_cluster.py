"""Worker node registry, health polling, and routing selection for zako-gateway."""
from __future__ import annotations

import collections
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import hashlib
import http.client
import importlib
import json
import math
import re
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .model_discovery import (
    positive_int,
    public_model,
    reconcile_model_catalog,
    resolve_model_alias,
)

_SERVING_PKG = __package__ or "zako_serving"
_routing_policy = importlib.import_module(".routing_policy", _SERVING_PKG)

RoutingGroupRegistry = _routing_policy.RoutingGroupRegistry
NodeCooldownTracker = _routing_policy.NodeCooldownTracker
StickySessionStore = _routing_policy.StickySessionStore
RoutingDecisionLog = _routing_policy.RoutingDecisionLog

__all__ = [
    "BackendNode",
    "ClusterSaturatedError",
    "parse_node_spec",
    "extract_prefix_key",
    "RADIX_PAGE_TOKENS",
    "FNV1A_64_OFFSET_BASIS",
    "FNV1A_64_PRIME",
    "hash_single_page",
    "hash_page_chain",
    "compute_prefix_page_hashes",
    "match_resident_prefix_pages",
    "estimate_prompt_tokens",
    "evaluate_warm_schedule",
    "ClusterRouter",
    "_VALID_TIERS",
    "_EDITABLE_NODE_FIELDS",
    "_TRUTHY_STR",
    "_FALSY_STR",
    "_CODE_SYMBOL_CHARS",
    "_parse_bool_str",
    "_validate_node_updates",
    "_node_from_json",
    "_extract_message_text",
    "_estimate_text_tokens",
    "_open_http_connection",
    "RoutingGroupRegistry",
    "NodeCooldownTracker",
    "StickySessionStore",
    "RoutingDecisionLog",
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


RADIX_PAGE_TOKENS: int = 256
FNV1A_64_OFFSET_BASIS: int = 0xCBF29CE484222325
FNV1A_64_PRIME: int = 0x100000001B3
_UINT64_MASK: int = 0xFFFFFFFFFFFFFFFF


def hash_page_chain(
    prev_hash: int,
    tokens: Sequence[int],
    page_tokens: int = RADIX_PAGE_TOKENS,
) -> int:
    """FNV-1a 64-bit page hash chained from `prev_hash`, matching `RadixKvTree::hash_page_chain` verbatim."""
    h = int(prev_hash) & _UINT64_MASK
    for i in range(int(page_tokens)):
        h ^= int(tokens[i]) & _UINT64_MASK
        h = (h * FNV1A_64_PRIME) & _UINT64_MASK
    return h


def hash_single_page(
    tokens: Sequence[int],
    page_tokens: int = RADIX_PAGE_TOKENS,
) -> int:
    """Standalone FNV-1a 64-bit hash of one `page_tokens`-token block, matching `RadixKvTree::hash_single_page`."""
    return hash_page_chain(FNV1A_64_OFFSET_BASIS, tokens, page_tokens)


def compute_prefix_page_hashes(
    token_ids: Sequence[int],
    page_tokens: int = RADIX_PAGE_TOKENS,
) -> List[int]:
    """Compute prefix-chained 64-bit FNV-1a page hashes for every full `page_tokens` chunk of `token_ids`."""
    pt = max(1, int(page_tokens))
    n_pages = len(token_ids) // pt
    if n_pages <= 0:
        return []
    out: List[int] = []
    h = FNV1A_64_OFFSET_BASIS
    for p in range(n_pages):
        base = p * pt
        for i in range(pt):
            h ^= int(token_ids[base + i]) & _UINT64_MASK
            h = (h * FNV1A_64_PRIME) & _UINT64_MASK
        out.append(h)
    return out


def match_resident_prefix_pages(
    page_hashes: Sequence[int],
    resident_pages: AbstractSet[int],
) -> int:
    """Return the longest contiguous prefix match (in pages) present in `resident_pages`."""
    if not page_hashes or not resident_pages:
        return 0
    matched = 0
    for h in page_hashes:
        if h in resident_pages:
            matched += 1
        else:
            break
    return matched


def _parse_page_hash(raw: Any) -> Optional[int]:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw & _UINT64_MASK
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        if s[0] in ("+", "-"):
            s = s[1:]
        try:
            return int(s, 16) & _UINT64_MASK
        except ValueError:
            return None
    return None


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
    _radix_pages_by_model: Dict[str, Set[int]] = field(
        default_factory=dict, repr=False, compare=False
    )
    _radix_seq_by_model: Dict[str, int] = field(
        default_factory=dict, repr=False, compare=False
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

    def _host_memory_used_gib(self) -> Optional[float]:
        if not isinstance(self.system_resources, dict):
            return None
        mem_obj = self.system_resources.get("memory")
        sources = [mem_obj, self.system_resources] if isinstance(mem_obj, dict) else [self.system_resources]
        for src in sources:
            for key in ("used_gib", "memory_used_gib"):
                raw_used = src.get(key)
                if isinstance(raw_used, (int, float)) and not isinstance(raw_used, bool):
                    return max(0.0, float(raw_used))
            raw_total = src.get("total_gib") if "total_gib" in src else src.get("memory_total_gib")
            raw_avail = src.get("available_gib") if "available_gib" in src else src.get("memory_available_gib")
            if (
                isinstance(raw_total, (int, float))
                and not isinstance(raw_total, bool)
                and isinstance(raw_avail, (int, float))
                and not isinstance(raw_avail, bool)
                and float(raw_total) > 0.0
            ):
                return max(0.0, float(raw_total) - max(0.0, float(raw_avail)))
        return None

    def _is_unified_memory_gpu(self) -> bool:
        if not isinstance(self.system_resources, dict):
            return False
        gpus = self.system_resources.get("gpus")
        if isinstance(gpus, list):
            return any(isinstance(g, dict) and bool(g.get("unified_memory")) for g in gpus)
        return False

    def memory_used_gib(self) -> Optional[float]:
        if self._is_unified_memory_gpu():
            host_used = self._host_memory_used_gib()
            if host_used is not None:
                return host_used
        if self.vram_total_mib > 0.0:
            used_mib = max(0.0, float(self.vram_total_mib) - max(0.0, float(self.vram_free_mib)))
            return used_mib / 1024.0
        return self._host_memory_used_gib()

    def is_memory_over_budget(self) -> bool:
        budget = self.effective_max_memory_gib
        if budget <= 0.0:
            return False
        used = self.memory_used_gib()
        return used is not None and used > budget

    def is_model_loaded(self, model: str) -> bool:
        """Return True if the canonical model is currently resident on this node."""
        target = str(model or "").strip()
        if not target:
            return False
        meta = self.discovered_metadata.get(target)
        if not isinstance(meta, dict):
            low = target.lower()
            for key, val in self.discovered_metadata.items():
                if str(key).strip().lower() == low and isinstance(val, dict):
                    meta = val
                    break
        if not isinstance(meta, dict):
            return False
        raw_loaded = meta.get("engine_loaded")
        if isinstance(raw_loaded, bool):
            return raw_loaded
        engine_state = meta.get("engine_state")
        return isinstance(engine_state, str) and engine_state.strip().lower() == "loaded"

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

    def _serialize_model_details(self) -> List[Dict[str, Any]]:
        mids: List[str] = []
        seen: Set[str] = set()
        source_ids = (
            list(self.discovered_models)
            if self.discovered_models
            else [m for m in self.models if m != "*"]
        )
        for mid in source_ids + list(self.model_slots.keys()) + list(self.discovered_metadata.keys()):
            mid_s = str(mid or "").strip()
            if not mid_s or mid_s == "*" or mid_s in seen:
                continue
            if self.discovered_models and mid_s not in self.discovered_models:
                continue
            seen.add(mid_s)
            mids.append(mid_s)

        details: List[Dict[str, Any]] = []
        for mid in mids:
            meta = self.discovered_metadata.get(mid) or {}
            slots = self.concurrency_limit(mid)
            raw_avail = meta.get("available_slots")
            avail_slots = (
                min(max(0, int(raw_avail)), slots)
                if isinstance(raw_avail, int) and not isinstance(raw_avail, bool)
                else None
            )
            engine_state = meta.get("engine_state") if isinstance(meta.get("engine_state"), str) else None
            raw_loaded = meta.get("engine_loaded")
            if isinstance(raw_loaded, bool):
                engine_loaded: Optional[bool] = raw_loaded
            elif engine_state == "loaded":
                engine_loaded = True
            elif engine_state == "unloaded":
                engine_loaded = False
            else:
                engine_loaded = None
            raw_kv = meta.get("kv_mode")
            kv_mode = raw_kv.strip() if isinstance(raw_kv, str) and raw_kv.strip() else None
            details.append(
                {
                    "id": mid,
                    "engine_state": engine_state,
                    "engine_loaded": engine_loaded,
                    "kv_mode": kv_mode,
                    "execution_slots": slots,
                    "available_slots": avail_slots,
                    "pin": bool(meta["pin"]) if isinstance(meta.get("pin"), bool) else None,
                    "lazy_load": bool(meta["lazy_load"]) if isinstance(meta.get("lazy_load"), bool) else None,
                    "context_window": self.context_limit(mid),
                }
            )
        return details

    def radix_cached_pages(self) -> int:
        return sum(len(s) for s in self._radix_pages_by_model.values())

    def _apply_single_model_radix_update(self, model_key: str, entry: Dict[str, Any]) -> None:
        if not isinstance(entry, dict):
            return
        pages = self._radix_pages_by_model.setdefault(model_key, set())
        seq_raw = entry.get("seq")
        if isinstance(seq_raw, int) and not isinstance(seq_raw, bool):
            prev_seq = self._radix_seq_by_model.get(model_key, -1)
            if seq_raw < prev_seq and not entry.get("clear") and "resident_hashes" not in entry:
                return
            self._radix_seq_by_model[model_key] = seq_raw

        if isinstance(entry.get("resident_hashes"), list):
            new_pages: Set[int] = set()
            for item in entry["resident_hashes"]:
                h = _parse_page_hash(item)
                if h is not None:
                    new_pages.add(h)
            self._radix_pages_by_model[model_key] = new_pages
            return

        if entry.get("clear"):
            pages.clear()
        evict_list = entry.get("evict")
        if isinstance(evict_list, list):
            for item in evict_list:
                h = _parse_page_hash(item)
                if h is not None:
                    pages.discard(h)
        ins_list = entry.get("ins")
        if isinstance(ins_list, list):
            for item in ins_list:
                h = _parse_page_hash(item)
                if h is not None:
                    pages.add(h)

    def apply_radix_update(self, radix_kv: Any, *, default_model: str = "") -> None:
        if not isinstance(radix_kv, dict):
            return
        flat_keys = ("ins", "evict", "clear", "resident_hashes")
        if any(k in radix_kv for k in flat_keys):
            mkey = (
                str(default_model).strip()
                or (self.models[0] if self.models else "")
                or (self.discovered_models[0] if self.discovered_models else "")
            )
            self._apply_single_model_radix_update(mkey, radix_kv)
            return
        for mid, entry in radix_kv.items():
            if isinstance(entry, dict):
                self._apply_single_model_radix_update(str(mid).strip(), entry)

    def radix_prefix_match_pages(self, model: str, page_hashes: Sequence[int]) -> int:
        if not page_hashes or not self._radix_pages_by_model:
            return 0
        mkey = str(model or "").strip()
        resident = self._radix_pages_by_model.get(mkey)
        if not resident and mkey:
            low = mkey.lower()
            for k, v in self._radix_pages_by_model.items():
                if k.lower() == low:
                    resident = v
                    break
        if not resident:
            resident = self._radix_pages_by_model.get("")
        if not resident and len(self._radix_pages_by_model) == 1:
            sole_key, sole_val = next(iter(self._radix_pages_by_model.items()))
            if not mkey or not sole_key or self.supports_model(mkey):
                resident = sole_val
        if not resident:
            return 0
        return match_resident_prefix_pages(page_hashes, resident)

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
            "model_details": self._serialize_model_details(),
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
            "radix_cached_pages": self.radix_cached_pages(),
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


_SCHEDULE_WEEKDAYS: Tuple[str, ...] = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_SCHEDULE_HHMM_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
_SCHEDULE_OFFSET_RE = re.compile(r"^([+-])(\d{2}):(\d{2})$")


def _parse_schedule_tz(tz_raw: Any) -> Any:
    tz_str = str(tz_raw or "+07:00").strip()
    if not tz_str or tz_str.upper() in ("UTC", "Z"):
        return timezone.utc
    m = _SCHEDULE_OFFSET_RE.match(tz_str)
    if m:
        sign = 1 if m.group(1) == "+" else -1
        hh = int(m.group(2))
        mm = int(m.group(3))
        if hh <= 23 and mm <= 59:
            return timezone(timedelta(hours=sign * hh, minutes=sign * mm))
        raise ValueError(f"Invalid timezone offset: {tz_str!r}")
    try:
        return ZoneInfo(tz_str)
    except (ZoneInfoNotFoundError, ValueError, KeyError) as exc:
        raise ValueError(f"Invalid timezone: {tz_str!r}") from exc


def _parse_hhmm_parts(raw: Any, default: Tuple[int, int]) -> Tuple[int, int]:
    if not isinstance(raw, str):
        return default
    m = _SCHEDULE_HHMM_RE.match(raw.strip())
    if not m:
        raise ValueError(f"Invalid HH:MM time: {raw!r}")
    return int(m.group(1)), int(m.group(2))


def _is_local_dt_in_warm_window(
    local_dt: datetime,
    days_set: Set[str],
    start_min: int,
    end_min: int,
) -> bool:
    if not days_set:
        return False
    today_name = _SCHEDULE_WEEKDAYS[local_dt.weekday()]
    cur_min = local_dt.hour * 60 + local_dt.minute
    if start_min == end_min:
        return today_name in days_set
    if start_min < end_min:
        return today_name in days_set and start_min <= cur_min < end_min
    if cur_min >= start_min:
        return today_name in days_set
    if cur_min < end_min:
        yesterday_name = _SCHEDULE_WEEKDAYS[(local_dt.weekday() - 1) % 7]
        return yesterday_name in days_set
    return False


def evaluate_warm_schedule(
    schedule: Dict[str, Any],
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Pure evaluator for a warm/cold schedule at `now_utc`.

    Returns `{"in_warm_window": bool, "phase": "warm"|"cold"|"disabled",
    "local_time": str, "next_transition": str | None}`.
    """
    if now_utc is None:
        ref_utc = datetime.now(timezone.utc)
    elif now_utc.tzinfo is None:
        ref_utc = now_utc.replace(tzinfo=timezone.utc)
    else:
        ref_utc = now_utc.astimezone(timezone.utc)

    tz = _parse_schedule_tz(schedule.get("timezone", "+07:00"))
    local_dt = ref_utc.astimezone(tz)
    local_time_str = local_dt.isoformat(timespec="minutes")

    if not bool(schedule.get("enabled", True)):
        return {
            "in_warm_window": False,
            "phase": "disabled",
            "local_time": local_time_str,
            "next_transition": None,
        }

    raw_days = schedule.get("days")
    if raw_days is None and "days_json" in schedule:
        try:
            raw_days = json.loads(str(schedule["days_json"]))
        except Exception:
            raw_days = list(_SCHEDULE_WEEKDAYS)
    if raw_days is None:
        raw_days = list(_SCHEDULE_WEEKDAYS)
    days_set = {
        str(d).strip().lower()
        for d in raw_days
        if str(d).strip().lower() in _SCHEDULE_WEEKDAYS
    }

    sh, sm = _parse_hhmm_parts(schedule.get("warm_start", "08:00"), (8, 0))
    eh, em = _parse_hhmm_parts(schedule.get("warm_end", "23:00"), (23, 0))
    start_min = sh * 60 + sm
    end_min = eh * 60 + em

    in_warm = _is_local_dt_in_warm_window(local_dt, days_set, start_min, end_min)
    phase = "warm" if in_warm else "cold"

    next_transition: Optional[str] = None
    if days_set and not (start_min == end_min and len(days_set) == 7):
        base_date = local_dt.date()
        candidates: List[datetime] = []
        boundary_times = [(sh, sm), (eh, em)] if start_min != end_min else [(0, 0)]
        for day_offset in range(0, 9):
            d = base_date + timedelta(days=day_offset)
            for hh, mm in boundary_times:
                cand = datetime(d.year, d.month, d.day, hh, mm, tzinfo=tz)
                if cand > local_dt:
                    candidates.append(cand)
        candidates.sort()
        for cand in candidates:
            state_at = _is_local_dt_in_warm_window(cand, days_set, start_min, end_min)
            state_before = _is_local_dt_in_warm_window(
                cand - timedelta(minutes=1), days_set, start_min, end_min
            )
            if state_at != in_warm and state_before == in_warm:
                next_transition = cand.isoformat(timespec="minutes")
                break

    return {
        "in_warm_window": in_warm,
        "phase": phase,
        "local_time": local_time_str,
        "next_transition": next_transition,
    }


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
        tokenizer_fn: Optional[Callable[[Dict[str, Any], str], Optional[Sequence[int]]]] = None,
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
        self._access_control: Optional[Any] = access_control
        if access_control is not None:
            try:
                self.routing_groups.load_groups(access_control.list_routing_groups())
            except Exception:
                pass

        self._stop_event = threading.Event()
        self._health_thread: Optional[threading.Thread] = None
        self._warm_schedule_interval_s: float = 30.0
        self._warm_schedule_backoff_s: float = 60.0
        self._warm_schedule_wakeup = threading.Event()
        self._warm_schedule_thread: Optional[threading.Thread] = None
        self._warm_schedule_state: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._warm_schedule_enabled_keys: Set[Tuple[str, str]] = set()
        self._tokenizer_fn = tokenizer_fn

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
                if n.enabled
                and n.healthy
                and not n.draining
                and n.supports_model(mid)
                and (n.name, mid.lower()) not in self._warm_schedule_enabled_keys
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

    def set_tokenizer(
        self, tokenizer_fn: Optional[Callable[[Dict[str, Any], str], Optional[Sequence[int]]]]
    ) -> None:
        with self._lock:
            self._tokenizer_fn = tokenizer_fn

    def compute_request_page_hashes(
        self, body: Dict[str, Any], model: str = ""
    ) -> Tuple[int, ...]:
        """Compute 256-token Radix page hashes for an incoming request body when tokens are available."""
        raw_ids = body.get("prompt_token_ids")
        if isinstance(raw_ids, (list, tuple)) and len(raw_ids) >= RADIX_PAGE_TOKENS:
            try:
                tok_ids = [int(t) for t in raw_ids]
                return tuple(compute_prefix_page_hashes(tok_ids))
            except (TypeError, ValueError):
                pass
        tok_fn = self._tokenizer_fn
        if tok_fn is not None:
            try:
                tok_ids_opt = tok_fn(body, model)
                if tok_ids_opt is not None and len(tok_ids_opt) >= RADIX_PAGE_TOKENS:
                    return tuple(compute_prefix_page_hashes(tok_ids_opt))
            except Exception:
                pass
        return ()

    def update_node_radix_telemetry(self, name: str, radix_kv: Any) -> bool:
        with self._lock:
            node = self._nodes.get(name)
            if node is None:
                return False
            node.apply_radix_update(radix_kv)
            return True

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
                if not node._radix_pages_by_model and existing._radix_pages_by_model:
                    node._radix_pages_by_model = existing._radix_pages_by_model
                    node._radix_seq_by_model = existing._radix_seq_by_model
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
            node_dict = node.to_dict()
        self.trigger_warm_schedule_reconcile(node_name=node.name, reset_phase=True)
        return node_dict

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
        radix_kv: Optional[Dict[str, Any]] = None,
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
            if isinstance(radix_kv, dict):
                node.apply_radix_update(radix_kv)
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

    def forward_model_lifecycle_to_node(
        self,
        name: str,
        model_id: str,
        action: str,
        *,
        force: bool = False,
        timeout_s: Optional[float] = None,
    ) -> Tuple[bool, Optional[int], Dict[str, Any]]:
        """Forward a per-model unload or warm command to a worker and re-probe the node."""
        if action not in ("unload", "warm"):
            raise ValueError(f"Unsupported model lifecycle action: {action!r}")
        with self._lock:
            node = self._nodes.get(name)
            if node is None:
                return False, None, {"error": f"Node '{name}' not found"}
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

        payload_obj: Dict[str, Any] = {"model": str(model_id)}
        if action == "unload" and force:
            payload_obj["force"] = True
        payload = json.dumps(payload_obj).encode("utf-8")

        req_timeout = (
            float(timeout_s)
            if timeout_s is not None
            else (max(self.probe_timeout_s, 120.0) if action == "warm" else max(self.probe_timeout_s, 30.0))
        )
        conn: Optional[http.client.HTTPConnection] = None
        ok = False
        status_code: Optional[int] = None
        parsed_body: Dict[str, Any] = {}
        try:
            conn, base_path = _open_http_connection(node_url, timeout=req_timeout)
            conn.request("POST", f"{base_path}/internal/{action}", body=payload, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            status_code = int(resp.status)
            ok = 200 <= status_code < 300
            if raw:
                try:
                    decoded = json.loads(raw.decode("utf-8"))
                    parsed_body = decoded if isinstance(decoded, dict) else {"value": decoded}
                except Exception:
                    parsed_body = {"raw": raw.decode("utf-8", errors="replace")}
        except Exception as exc:
            parsed_body = {"error": str(exc)}
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

        refreshed_node = self.get_node(name)
        if refreshed_node is not None:
            try:
                self.probe_node(refreshed_node)
            except Exception:
                pass
        return ok, status_code, parsed_body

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
        prompt_page_hashes: Optional[Sequence[int]] = None,
        prompt_token_ids: Optional[Sequence[int]] = None,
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

            within_memory = [
                n
                for n in ctx_capable
                if not n.is_memory_over_budget() or n.is_model_loaded(canonical_model)
            ]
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
            sticky_hit = False
            radix_matched_pages = 0
            chosen: Optional[BackendNode] = None

            resolved_page_hashes: Sequence[int] = ()
            if prompt_page_hashes:
                resolved_page_hashes = prompt_page_hashes
            elif prompt_token_ids and len(prompt_token_ids) >= RADIX_PAGE_TOKENS:
                resolved_page_hashes = compute_prefix_page_hashes(prompt_token_ids)

            # Live Radix KV residency-aware routing: score eligible workers by longest
            # resident 256-token page-hash prefix match, breaking ties by load/slot availability.
            if resolved_page_hashes:
                radix_pool = active_pool
                if ctx_overflow:
                    for tier_name in tier_order:
                        cands = [n for n in active_pool if n.tier == tier_name]
                        if cands:
                            radix_pool = cands
                            break
                radix_model = canonical_model or model
                best_radix: Optional[Tuple[int, Tuple[float, int, float, str], BackendNode]] = None
                for cand_node in radix_pool:
                    m_pages = cand_node.radix_prefix_match_pages(radix_model, resolved_page_hashes)
                    if m_pages <= 0:
                        continue
                    load_key = (
                        float(1 + max(0, cand_node.active_requests) + max(0, cand_node.queue_depth))
                        / float(cand_node.effective_weight),
                        max(0, cand_node.active_requests) + max(0, cand_node.queue_depth),
                        cand_node.last_rtt_ms if cand_node.last_rtt_ms is not None else 0.0,
                        cand_node.name,
                    )
                    if best_radix is None or m_pages > best_radix[0] or (
                        m_pages == best_radix[0] and load_key < best_radix[1]
                    ):
                        best_radix = (m_pages, load_key, cand_node)
                if best_radix is not None:
                    radix_matched_pages = best_radix[0]
                    chosen = best_radix[2]
                    chosen_tier = chosen.tier

            # Preserve warm prefix-cache affinity across tiers when not in ctx_overflow:
            # if a session spilled to a capacity node while fast was busy, keep it pinned
            # to that healthy, non-saturated node instead of bouncing it back to fast and
            # thrashing both nodes' prefix caches.
            if chosen is None and prefix_key and not ctx_overflow:
                pinned_name = self.sticky_sessions.get(prefix_key, canonical_model or model)
                if pinned_name:
                    for cand_node in active_pool:
                        if cand_node.name == pinned_name:
                            chosen = cand_node
                            chosen_tier = cand_node.tier
                            sticky_hit = True
                            break

            if chosen is None:
                for tier_name in tier_order:
                    cands = [n for n in active_pool if n.tier == tier_name]
                    if cands:
                        chosen_tier = tier_name
                        tier_candidates = cands
                        break

                assert tier_candidates, "pool was non-empty so at least one tier must match"

                if prefix_key:
                    pinned_name = self.sticky_sessions.get(prefix_key, canonical_model or model)
                    if pinned_name:
                        for cand_node in tier_candidates:
                            if cand_node.name == pinned_name:
                                chosen = cand_node
                                sticky_hit = True
                                break

            if chosen is not None:
                strategy_tag = "radix_kv" if radix_matched_pages > 0 else "sticky"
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
            elif chosen_tier != tier_order[0] and not sticky_hit and radix_matched_pages == 0:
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
                    "radix_matched_pages": radix_matched_pages,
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
                    "radix_matched_pages": radix_matched_pages,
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
        prompt_page_hashes: Optional[Sequence[int]] = None,
        prompt_token_ids: Optional[Sequence[int]] = None,
    ) -> Tuple[BackendNode, str]:
        """Select the best backend node using Tier-A context/memory/saturation + live Radix KV residency / HRW."""
        with self._lock:
            chosen, reason, _ = self._select_node_locked(
                model=model,
                prompt_tokens_est=prompt_tokens_est,
                max_tokens=max_tokens,
                prefix_key=prefix_key,
                messages=messages,
                exclude=exclude,
                prompt_page_hashes=prompt_page_hashes,
                prompt_token_ids=prompt_token_ids,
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
        prompt_page_hashes: Optional[Sequence[int]] = None,
        prompt_token_ids: Optional[Sequence[int]] = None,
    ) -> Tuple[BackendNode, str, str]:
        """Atomically select a backend node + resolved model and reserve an active slot."""
        with self._lock:
            chosen, reason, resolved_model = self._select_node_locked(
                model=model,
                prompt_tokens_est=prompt_tokens_est,
                max_tokens=max_tokens,
                prefix_key=prefix_key,
                exclude=exclude,
                prompt_page_hashes=prompt_page_hashes,
                prompt_token_ids=prompt_token_ids,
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
        prompt_page_hashes: Optional[Sequence[int]] = None,
        prompt_token_ids: Optional[Sequence[int]] = None,
    ) -> Tuple[BackendNode, str]:
        """Atomically select a backend node and reserve an active slot under one lock."""
        chosen, reason, _ = self.select_and_acquire_node_with_model(
            model=model,
            prompt_tokens_est=prompt_tokens_est,
            max_tokens=max_tokens,
            prefix_key=prefix_key,
            exclude=exclude,
            prompt_page_hashes=prompt_page_hashes,
            prompt_token_ids=prompt_token_ids,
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
        probed_health_models: Dict[str, Dict[str, Any]] = {}
        probed_radix_kv: Optional[Dict[str, Any]] = None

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
                        rk = parsed_health.get("radix_kv")
                        if isinstance(rk, dict):
                            probed_radix_kv = rk
                        hm = parsed_health.get("models")
                        if isinstance(hm, dict):
                            for mk, mv in hm.items():
                                mid_k = str(mk).strip()
                                if not mid_k or not isinstance(mv, dict):
                                    continue
                                m_entry = dict(mv)
                                m_entry.setdefault("id", mid_k)
                                if "max_seq" in m_entry and "context_window" not in m_entry:
                                    m_entry["context_window"] = m_entry["max_seq"]
                                pub = public_model(m_entry)
                                if pub:
                                    probed_health_models[mid_k] = pub
                                ms_v = positive_int(mv.get("execution_slots")) or positive_int(
                                    mv.get("max_concurrent")
                                )
                                if ms_v is not None and mid_k not in probed_model_slots:
                                    probed_model_slots[mid_k] = ms_v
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
                merged_meta: Dict[str, Dict[str, Any]] = {}
                for mid_k, hmeta in probed_health_models.items():
                    merged_meta[mid_k] = dict(hmeta)
                for mid_k, mmeta in (discovered_metadata or {}).items():
                    base = merged_meta.get(mid_k, {})
                    combined = dict(base)
                    combined.update({k: v for k, v in mmeta.items() if v is not None})
                    merged_meta[mid_k] = combined
                node.discovered_models = discovered
                node.discovered_metadata = merged_meta
            elif probed_health_models:
                node.discovered_models = list(probed_health_models.keys())
                node.discovered_metadata = dict(probed_health_models)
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
            if probed_radix_kv is not None:
                node.apply_radix_update(probed_radix_kv)
            self._apply_node_policy(node)
            if healthy and discovered_metadata and self._model_policies:
                for mid_k, meta in discovered_metadata.items():
                    if not isinstance(meta, dict):
                        continue
                    if (node.name, mid_k.lower()) in self._warm_schedule_enabled_keys:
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
            if self._health_thread is None or not self._health_thread.is_alive():
                self._stop_event.clear()
                self._health_thread = threading.Thread(
                    target=self._health_loop,
                    name="zako-gateway-health",
                    daemon=True,
                )
                self._health_thread.start()
        self.start_warm_schedule_loop()

    def stop_health_loop(self) -> None:
        self._stop_event.set()
        self._warm_schedule_wakeup.set()
        thread = self._health_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._health_thread = None
        self.stop_warm_schedule_loop()

    # ------------------------------------------------------------------
    # Warm / Cold Schedule Reconciliation
    # ------------------------------------------------------------------

    def attach_access_control(self, access_control: Optional[Any]) -> None:
        with self._lock:
            self._access_control = access_control
        if access_control is not None:
            self.trigger_warm_schedule_reconcile()

    def trigger_warm_schedule_reconcile(
        self,
        *,
        node_name: Optional[str] = None,
        model_id: Optional[str] = None,
        reset_phase: bool = False,
    ) -> None:
        if reset_phase:
            with self._lock:
                for key, st in list(self._warm_schedule_state.items()):
                    if node_name is not None and key[0] != node_name:
                        continue
                    if model_id is not None and key[1] != model_id:
                        continue
                    st["last_applied_phase"] = None
                    st["last_warm_attempt_at"] = 0.0
        self._warm_schedule_wakeup.set()

    def _is_model_unloaded_on_node(self, node: BackendNode, model_id: str) -> Optional[bool]:
        """Return True if metadata explicitly reports model unloaded, False if loaded, None if unknown."""
        meta = node.discovered_metadata.get(model_id)
        if not isinstance(meta, dict):
            low = model_id.strip().lower()
            for k, v in node.discovered_metadata.items():
                if str(k).strip().lower() == low and isinstance(v, dict):
                    meta = v
                    break
        if not isinstance(meta, dict):
            return None
        if "engine_loaded" in meta and meta["engine_loaded"] is not None:
            return not bool(meta["engine_loaded"])
        state_val = meta.get("engine_state")
        if isinstance(state_val, str) and state_val.strip():
            low_state = state_val.strip().lower()
            if low_state in ("unloaded", "cold", "idle_unloaded"):
                return True
            if low_state in ("loaded", "ready", "warm", "hot"):
                return False
        return None

    def _execute_warm_worker(self, node_name: str, model_id: str) -> None:
        key = (node_name, model_id)
        ok = False
        err_msg: Optional[str] = None
        try:
            ok, status_code, body = self.forward_model_lifecycle_to_node(
                node_name, model_id, "warm"
            )
            if not ok:
                err_obj = body.get("error") if isinstance(body, dict) else None
                if isinstance(err_obj, dict):
                    err_msg = str(err_obj.get("message") or f"HTTP {status_code}")
                elif isinstance(err_obj, str) and err_obj:
                    err_msg = err_obj
                else:
                    err_msg = f"warm failed (HTTP {status_code})"
        except Exception as exc:
            err_msg = str(exc)
        with self._lock:
            st = self._warm_schedule_state.setdefault(key, {})
            st["warm_in_flight"] = False
            st["last_action_at"] = time.time()
            if ok:
                st["last_applied_phase"] = "warm"
                st["last_action"] = "pin+warm"
                st["last_error"] = None
            else:
                st["last_action"] = "warm_failed"
                st["last_error"] = err_msg or "warm failed"

    def reconcile_warm_schedules_once(
        self,
        *,
        now_utc: Optional[datetime] = None,
        blocking_warm: bool = False,
    ) -> List[Dict[str, Any]]:
        """Evaluate all persisted warm schedules and reconcile worker policies/residency."""
        ac = self._access_control
        if ac is None or not hasattr(ac, "list_warm_schedules"):
            return []
        try:
            schedules = ac.list_warm_schedules()
        except Exception:
            return []

        enabled_keys: Set[Tuple[str, str]] = {
            (str(s["node_name"]), str(s["model_id"]).lower())
            for s in schedules
            if s.get("enabled")
        }
        with self._lock:
            self._warm_schedule_enabled_keys = enabled_keys

        now_mono = time.monotonic()
        results: List[Dict[str, Any]] = []

        for sched in schedules:
            node_name = str(sched["node_name"])
            model_id = str(sched["model_id"])
            key = (node_name, model_id)
            try:
                ev = evaluate_warm_schedule(sched, now_utc=now_utc)
            except Exception as exc:
                with self._lock:
                    st = self._warm_schedule_state.setdefault(key, {})
                    st["last_error"] = str(exc)
                results.append({"node_name": node_name, "model_id": model_id, "error": str(exc)})
                continue

            if not sched.get("enabled"):
                results.append({"node_name": node_name, "model_id": model_id, **ev})
                continue

            with self._lock:
                node = self._nodes.get(node_name)
                if (
                    node is None
                    or not node.enabled
                    or not node.healthy
                    or node.draining
                    or not node.supports_model(model_id)
                ):
                    results.append({"node_name": node_name, "model_id": model_id, **ev, "skipped": "node_unavailable"})
                    continue
                st = self._warm_schedule_state.setdefault(key, {})
                last_phase = st.get("last_applied_phase")
                warm_in_flight = bool(st.get("warm_in_flight"))
                last_attempt = float(st.get("last_warm_attempt_at") or 0.0)
                unloaded_flag = self._is_model_unloaded_on_node(node, model_id)
                active_reqs = int(node.active_requests)

            cold_timeout = float(sched.get("cold_idle_timeout_sec", 300))

            if ev["in_warm_window"]:
                need_warm = (last_phase != "warm") or (unloaded_flag is True)
                if need_warm:
                    if warm_in_flight:
                        results.append({"node_name": node_name, "model_id": model_id, **ev, "action": "warm_in_flight"})
                        continue
                    if last_attempt > 0.0 and (now_mono - last_attempt) < self._warm_schedule_backoff_s:
                        results.append({"node_name": node_name, "model_id": model_id, **ev, "action": "backoff"})
                        continue
                    policy_ok = self._sync_model_policy_to_node(
                        node, model_id, {"pin": True, "idle_timeout_sec": cold_timeout}
                    )
                    if not policy_ok:
                        with self._lock:
                            st = self._warm_schedule_state.setdefault(key, {})
                            st["last_warm_attempt_at"] = now_mono
                            st["last_action"] = "policy_failed"
                            st["last_action_at"] = time.time()
                            st["last_error"] = "POST /internal/engine/policy failed"
                        results.append({"node_name": node_name, "model_id": model_id, **ev, "action": "policy_failed"})
                        continue

                    with self._lock:
                        st = self._warm_schedule_state.setdefault(key, {})
                        st["warm_in_flight"] = True
                        st["last_warm_attempt_at"] = now_mono
                        st["last_action"] = "warming"
                        st["last_action_at"] = time.time()

                    if blocking_warm:
                        self._execute_warm_worker(node_name, model_id)
                    else:
                        t = threading.Thread(
                            target=self._execute_warm_worker,
                            args=(node_name, model_id),
                            name=f"zako-warm-{node_name}-{model_id}",
                            daemon=True,
                        )
                        t.start()
                    results.append({"node_name": node_name, "model_id": model_id, **ev, "action": "pin+warm"})
                else:
                    results.append({"node_name": node_name, "model_id": model_id, **ev, "action": "noop"})
            else:
                if last_phase != "cold":
                    policy_ok = self._sync_model_policy_to_node(
                        node, model_id, {"pin": False, "idle_timeout_sec": cold_timeout}
                    )
                    if not policy_ok:
                        with self._lock:
                            st = self._warm_schedule_state.setdefault(key, {})
                            st["last_action"] = "policy_failed"
                            st["last_action_at"] = time.time()
                            st["last_error"] = "POST /internal/engine/policy failed"
                        results.append({"node_name": node_name, "model_id": model_id, **ev, "action": "policy_failed"})
                        continue
                    action_str = "unpin"
                    err_str: Optional[str] = None
                    if bool(sched.get("unload_on_cold", False)) and active_reqs == 0:
                        u_ok, u_status, u_body = self.forward_model_lifecycle_to_node(
                            node_name, model_id, "unload", force=False
                        )
                        if u_ok:
                            action_str = "unpin+unload"
                        else:
                            action_str = "unpin+unload_skipped"
                            err_obj = u_body.get("error") if isinstance(u_body, dict) else None
                            if isinstance(err_obj, dict):
                                err_str = str(err_obj.get("message") or f"unload HTTP {u_status}")
                            elif isinstance(err_obj, str) and err_obj:
                                err_str = err_obj
                            else:
                                err_str = f"unload failed (HTTP {u_status})"
                    with self._lock:
                        st = self._warm_schedule_state.setdefault(key, {})
                        st["last_applied_phase"] = "cold"
                        st["last_action"] = action_str
                        st["last_action_at"] = time.time()
                        st["last_error"] = err_str
                    results.append({"node_name": node_name, "model_id": model_id, **ev, "action": action_str})
                else:
                    results.append({"node_name": node_name, "model_id": model_id, **ev, "action": "noop"})

        return results

    def reset_warm_schedule_policy(self, node_name: str, model_id: str) -> None:
        """Clear runtime schedule tracking and reset worker pin=False after schedule deletion."""
        key = (node_name, model_id)
        with self._lock:
            self._warm_schedule_state.pop(key, None)
            self._warm_schedule_enabled_keys.discard((node_name, model_id.lower()))
            node = self._nodes.get(node_name)
            static_pol = self._lookup_model_policy_locked(model_id)
            idle_sec = float(static_pol["idle_timeout_sec"]) if static_pol else 300.0
        if node is not None and node.enabled and node.healthy and not node.draining:
            self._sync_model_policy_to_node(
                node, model_id, {"pin": False, "idle_timeout_sec": idle_sec}
            )

    def get_warm_schedules_status(
        self,
        *,
        now_utc: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """Return all persisted warm schedules enriched with live computed phase and status."""
        ac = self._access_control
        if ac is None or not hasattr(ac, "list_warm_schedules"):
            return []
        try:
            schedules = ac.list_warm_schedules()
        except Exception:
            return []
        out: List[Dict[str, Any]] = []
        with self._lock:
            nodes_snap = dict(self._nodes)
            state_snap = {k: dict(v) for k, v in self._warm_schedule_state.items()}
        for sched in schedules:
            node_name = str(sched["node_name"])
            model_id = str(sched["model_id"])
            key = (node_name, model_id)
            try:
                ev = evaluate_warm_schedule(sched, now_utc=now_utc)
            except Exception as exc:
                ev = {
                    "in_warm_window": False,
                    "phase": "disabled",
                    "local_time": "",
                    "next_transition": None,
                    "eval_error": str(exc),
                }
            st = state_snap.get(key, {})
            node = nodes_snap.get(node_name)
            node_online = bool(node is not None and node.enabled and node.healthy and not node.draining)
            out.append({
                **sched,
                **ev,
                "node_online": node_online,
                "last_applied_phase": st.get("last_applied_phase"),
                "last_action": st.get("last_action"),
                "last_action_at": st.get("last_action_at"),
                "last_error": st.get("last_error"),
                "warm_in_flight": bool(st.get("warm_in_flight", False)),
            })
        return out

    def _warm_schedule_loop(self) -> None:
        while not self._stop_event.is_set():
            self._warm_schedule_wakeup.clear()
            try:
                self.reconcile_warm_schedules_once()
            except Exception:
                pass
            self._warm_schedule_wakeup.wait(self._warm_schedule_interval_s)

    def start_warm_schedule_loop(self) -> None:
        with self._lock:
            if self._warm_schedule_thread is not None and self._warm_schedule_thread.is_alive():
                return
            self._warm_schedule_wakeup.clear()
            self._warm_schedule_thread = threading.Thread(
                target=self._warm_schedule_loop,
                name="zako-gateway-warm-scheduler",
                daemon=True,
            )
            self._warm_schedule_thread.start()

    def stop_warm_schedule_loop(self) -> None:
        self._warm_schedule_wakeup.set()
        thread = self._warm_schedule_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._warm_schedule_thread = None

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
