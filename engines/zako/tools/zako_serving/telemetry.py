"""Native completion receipts, token accounting and prefix-cache observations."""
from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple


def _parse_done_kv_extras(parts: List[str], start_idx: int) -> Dict[str, Any]:
    """Parse optional trailing key=value telemetry on engine DONE lines.

    Supports engine-reported prefix-cache fields such as `cached_tokens=<n>`,
    `cached=<n>`, `start=<n>`, `start_p=<n>`, `cache_hit=<n|0|1|true|false>`,
    and `prefix_cached=<n>`.
    """
    extras: Dict[str, str] = {}
    for tok in parts[start_idx:]:
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        extras[k.strip().lower()] = v.strip()
    if not extras:
        return {}

    out: Dict[str, Any] = {}
    cached_val: Optional[int] = None
    for key in (
        "cached_tokens",
        "cached",
        "prefix_cached",
        "prefix_hit_tokens",
        "kv_cached",
        "prompt_cached",
        "cached_prefix",
        "start",
        "start_p",
    ):
        if key in extras:
            try:
                cached_val = max(0, int(extras[key]))
                break
            except ValueError:
                pass

    if "cache_hit" in extras:
        raw_hit = extras["cache_hit"].lower()
        if raw_hit in ("true", "yes"):
            out["cache_hit"] = True
        elif raw_hit in ("false", "no"):
            out["cache_hit"] = False
            if cached_val is None:
                cached_val = 0
        else:
            try:
                hit_int = int(raw_hit)
                out["cache_hit"] = hit_int > 0
                if cached_val is None:
                    cached_val = max(0, hit_int)
            except ValueError:
                pass

    if cached_val is not None:
        out["cached_tokens"] = cached_val
        if "cache_hit" not in out:
            out["cache_hit"] = cached_val > 0
    for vkey in ("vram_mib", "ledger_vram_mib"):
        if vkey in extras:
            try:
                out[vkey] = float(extras[vkey])
            except ValueError:
                pass
    return out


def build_usage_payload(
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int = 0,
) -> Dict[str, Any]:
    """Build OpenAI-compatible usage payload including prompt_tokens_details.cached_tokens."""
    pt = max(0, int(prompt_tokens))
    ct = max(0, int(completion_tokens))
    cached = max(0, min(int(cached_tokens), pt))
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "total_tokens": pt + ct,
        "prompt_tokens_details": {
            "cached_tokens": cached,
        },
    }


def build_chat_metrics(
    stats: Dict[str, Any], prompt_tokens: int, completion_tokens: int,
    cached_tokens: int, context_window: Optional[int], max_output_tokens: int,
    ttft_ms: Optional[float], elapsed_ms: float, done_reported: bool,
    cache_tracker_enabled: bool,
) -> Dict[str, Any]:
    """Opt-in SSE telemetry. A prefix match is not proof of an engine cache read."""
    def reported(key: str) -> Optional[float]:
        val = stats.get(key)
        if not done_reported or not isinstance(val, (int, float)) or not math.isfinite(val):
            return None
        return val if val >= 0 else None

    source = ("engine" if done_reported and stats.get("cached_tokens") is not None
              else "estimated" if cache_tracker_enabled and done_reported else "unavailable")
    cache_read = max(0, min(cached_tokens, prompt_tokens)) if source != "unavailable" else None
    return {
        "phase": "complete",
        "prompt_tokens": prompt_tokens,
        "output_tokens": completion_tokens,
        "context_used": prompt_tokens + completion_tokens,
        "context_window": context_window,
        "max_output_tokens": max_output_tokens,
        "prefill_tps": reported("prefill_tps"),
        "decode_tps": reported("decode_tps"),
        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
        "elapsed_ms": round(elapsed_ms, 1),
        "cache_read_tokens": cache_read,
        "cache_hit_rate": cache_read / prompt_tokens if cache_read is not None and prompt_tokens else None,
        "cache_source": source,
        "spec_avg_accept": reported("avg_accept"),
        "vram_mib": reported("vram_mib") if reported("vram_mib") is not None else reported("ledger_vram_mib"),
        "engine_done": done_reported,
    }


class PrefixCacheTracker:
    """Thread-safe multi-session LRU tracker for prompt prefix-cache telemetry.

    When the engine reports an explicit prefix-cache hit count on DONE
    (`cached_tokens=`, `start=`, `cache_hit=`), that value is authoritative.
    Otherwise, computes the longest shared prompt prefix against tracked LRU
    entries so multi-turn and multi-session clients see accurate cached-token
    accounting and `/health` exposes hit/miss/eviction metrics.
    """

    def __init__(self, max_entries: int = 8, min_prefix_tokens: int = 1, enabled: bool = True):
        self.max_entries = max(0, int(max_entries))
        self.min_prefix_tokens = max(1, int(min_prefix_tokens))
        self.enabled = bool(enabled) and self.max_entries > 0
        self._lock = threading.Lock()
        self._entries: "OrderedDict[Tuple[int, ...], float]" = OrderedDict()
        self._hits: int = 0
        self._misses: int = 0
        self._cached_tokens_total: int = 0
        self._last_cached_tokens: int = 0
        self._evictions: int = 0
        self._seen_restarts: int = 0

    @staticmethod
    def _lcp_len(a: Tuple[int, ...], b: List[int]) -> int:
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        return i

    def invalidate(self) -> None:
        with self._lock:
            self._entries.clear()

    def observe(
        self,
        prompt_ids: List[int],
        engine_cached_tokens: Optional[int] = None,
        worker_restarts: int = 0,
    ) -> int:
        pt = len(prompt_ids)
        with self._lock:
            if worker_restarts != self._seen_restarts:
                self._entries.clear()
                self._seen_restarts = int(worker_restarts)

            best_key: Optional[Tuple[int, ...]] = None
            best_lcp = 0
            if self.enabled and pt > 0:
                for key in self._entries.keys():
                    lcp = self._lcp_len(key, prompt_ids)
                    if lcp >= self.min_prefix_tokens and lcp > best_lcp:
                        best_lcp = lcp
                        best_key = key

            if engine_cached_tokens is not None:
                cached = max(0, min(int(engine_cached_tokens), pt))
            elif self.enabled:
                cached = best_lcp
            else:
                cached = 0

            if best_key is not None:
                self._entries.move_to_end(best_key)

            if self.enabled and pt > 0:
                new_key = tuple(prompt_ids)
                if new_key in self._entries:
                    self._entries.move_to_end(new_key)
                    self._entries[new_key] = time.monotonic()
                else:
                    self._entries[new_key] = time.monotonic()
                    while len(self._entries) > self.max_entries:
                        self._entries.popitem(last=False)
                        self._evictions += 1

            if cached > 0:
                self._hits += 1
                self._cached_tokens_total += cached
            else:
                self._misses += 1
            self._last_cached_tokens = cached
            return cached

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "enabled": self.enabled,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 4) if total > 0 else 0.0,
                "cached_tokens_total": self._cached_tokens_total,
                "last_cached_tokens": self._last_cached_tokens,
                "entries": len(self._entries),
                "max_entries": self.max_entries,
                "evictions": self._evictions,
            }
