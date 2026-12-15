"""Native completion receipts, token accounting and prefix-cache observations."""
from __future__ import annotations

import math
import os
import shutil
import socket
import subprocess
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


_CPU_LOCK = threading.Lock()
_PREV_CPU_TOTAL: Optional[int] = None
_PREV_CPU_IDLE: Optional[int] = None
_PREV_CPU_PCT: float = 0.0

_GPU_LOCK = threading.Lock()
_GPU_CACHE_TS: float = 0.0
_GPU_CACHE: List[Dict[str, Any]] = []
_GPU_CACHE_TTL_S: float = 2.0
_GPU_FAILED_AT: float = 0.0
_GPU_FAILURE_RETRY_S = 0.5
_GPU_REFRESHING = False
_GPU_CMD_TIMEOUT_S: float = 1.5


def _read_proc_stat_cpu() -> Optional[Tuple[int, int]]:
    """Return ``(total_ticks, idle_ticks)`` from ``/proc/stat`` aggregate cpu line."""
    try:
        with open("/proc/stat", "r", encoding="utf-8") as fh:
            first_line = fh.readline()
    except OSError:
        return None
    parts = first_line.split()
    if len(parts) < 5 or parts[0] != "cpu":
        return None
    try:
        vals = [int(x) for x in parts[1:]]
    except ValueError:
        return None
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    total = sum(vals)
    return total, idle


def _sample_cpu_percent() -> float:
    """Compute CPU utilization percent using stateful ``/proc/stat`` deltas."""
    global _PREV_CPU_TOTAL, _PREV_CPU_IDLE, _PREV_CPU_PCT
    with _CPU_LOCK:
        if _PREV_CPU_TOTAL is None or _PREV_CPU_IDLE is None:
            s1 = _read_proc_stat_cpu()
            if s1 is None:
                return 0.0
            time.sleep(0.05)
            s2 = _read_proc_stat_cpu()
            if s2 is None:
                s2 = s1
            t1, i1 = s1
            t2, i2 = s2
            dt = t2 - t1
            di = i2 - i1
            if dt > 0:
                pct = 100.0 * (dt - di) / dt
            elif t2 > 0:
                pct = 100.0 * (t2 - i2) / t2
            else:
                pct = 0.0
            _PREV_CPU_TOTAL, _PREV_CPU_IDLE = t2, i2
            _PREV_CPU_PCT = round(max(0.0, min(100.0, pct)), 1)
            return _PREV_CPU_PCT

        sample = _read_proc_stat_cpu()
        if sample is None:
            return _PREV_CPU_PCT
        t, i = sample
        dt = t - _PREV_CPU_TOTAL
        di = i - _PREV_CPU_IDLE
        if dt > 0:
            pct = 100.0 * (dt - di) / dt
            _PREV_CPU_TOTAL, _PREV_CPU_IDLE = t, i
            _PREV_CPU_PCT = round(max(0.0, min(100.0, pct)), 1)
        return _PREV_CPU_PCT


def _read_uptime_s() -> float:
    try:
        with open("/proc/uptime", "r", encoding="utf-8") as fh:
            raw = fh.read().split()[0]
        return round(float(raw), 1)
    except (OSError, IndexError, ValueError):
        return 0.0


def _read_memory_info() -> Dict[str, float]:
    total_kb = 0
    avail_kb = 0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
                if total_kb and avail_kb:
                    break
    except (OSError, IndexError, ValueError):
        pass
    used_kb = max(0, total_kb - avail_kb)
    gib_div = 1024.0 * 1024.0
    return {
        "used_gib": round(used_kb / gib_div, 2),
        "total_gib": round(total_kb / gib_div, 2),
        "available_gib": round(avail_kb / gib_div, 2),
        "percent": round(100.0 * used_kb / total_kb, 1) if total_kb > 0 else 0.0,
    }


def _read_disk_info(path: str = "/") -> Dict[str, Any]:
    try:
        usage = shutil.disk_usage(path)
        gib_div = float(1024 ** 3)
        pct = round(100.0 * usage.used / usage.total, 1) if usage.total > 0 else 0.0
        return {
            "path": path,
            "used_gib": round(usage.used / gib_div, 2),
            "total_gib": round(usage.total / gib_div, 2),
            "free_gib": round(usage.free / gib_div, 2),
            "percent": pct,
        }
    except OSError:
        return {
            "path": path,
            "used_gib": 0.0,
            "total_gib": 0.0,
            "free_gib": 0.0,
            "percent": 0.0,
        }


def _parse_smi_float(raw: str) -> Optional[float]:
    val = raw.strip()
    if not val or val.lower() in {"n/a", "[n/a]", "not supported", "[not supported]", "none", "-"}:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _parse_smi_int(raw: str, fallback: int) -> int:
    parsed = _parse_smi_float(raw)
    if parsed is None:
        return fallback
    return int(parsed)


def _query_nvidia_gpus() -> List[Dict[str, Any]]:
    global _GPU_CACHE_TS, _GPU_CACHE, _GPU_REFRESHING, _GPU_FAILED_AT
    def cached():
        age = max(0.0, time.monotonic() - _GPU_CACHE_TS) if _GPU_CACHE_TS else None
        return [dict(g, sample_age_s=age, sample_stale=bool(_GPU_FAILED_AT) or
                     (age is not None and age > _GPU_CACHE_TTL_S)) for g in _GPU_CACHE]
    now = time.monotonic()
    with _GPU_LOCK:
        if _GPU_CACHE_TS > 0.0 and (now - _GPU_CACHE_TS) < _GPU_CACHE_TTL_S:
            return cached()

        if _GPU_REFRESHING or (_GPU_FAILED_AT and now - _GPU_FAILED_AT < _GPU_FAILURE_RETRY_S):
            return cached()
        _GPU_REFRESHING = True

    gpus: List[Dict[str, Any]] = []
    success = False
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=_GPU_CMD_TIMEOUT_S,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            for row_idx, line in enumerate(proc.stdout.splitlines()):
                line = line.strip()
                if not line:
                    continue
                fields = [f.strip() for f in line.split(",")]
                if len(fields) < 8:
                    continue
                idx = _parse_smi_int(fields[0], row_idx)
                name = fields[1]
                util = _parse_smi_float(fields[2])
                mem_used = _parse_smi_float(fields[3])
                mem_total = _parse_smi_float(fields[4])
                temp_c = _parse_smi_float(fields[5])
                power_w = _parse_smi_float(fields[6])
                power_limit_w = _parse_smi_float(fields[7])
                unified = mem_total is None
                mem_pct = (
                    round(100.0 * mem_used / mem_total, 1)
                    if (mem_used is not None and mem_total is not None and mem_total > 0)
                    else None
                )
                gpus.append({
                    "index": idx,
                    "name": name,
                    "utilization_pct": util,
                    "memory_used_mib": mem_used,
                    "memory_total_mib": mem_total,
                    "memory_pct": mem_pct,
                    "temperature_c": temp_c,
                    "power_w": power_w,
                    "power_limit_w": power_limit_w,
                    "unified_memory": unified,
                })
        success = proc.returncode == 0 and bool(gpus)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass

    finally:
        with _GPU_LOCK:
            if success:
                _GPU_CACHE = gpus
                _GPU_CACHE_TS = time.monotonic()
                _GPU_FAILED_AT = 0.0
            else:
                _GPU_FAILED_AT = time.monotonic()
            _GPU_REFRESHING = False
            result = cached()
    return result



def collect_system_resources() -> Dict[str, Any]:
    """Collect lightweight realtime host CPU, memory, disk, and GPU telemetry."""
    try:
        l1, l5, l15 = os.getloadavg()
    except (OSError, AttributeError):
        l1 = l5 = l15 = 0.0

    return {
        "hostname": socket.gethostname(),
        "timestamp": time.time(),
        "uptime_s": _read_uptime_s(),
        "cpu": {
            "percent": _sample_cpu_percent(),
            "cores": os.cpu_count() or 1,
            "load_1m": round(float(l1), 2),
            "load_5m": round(float(l5), 2),
            "load_15m": round(float(l15), 2),
        },
        "memory": _read_memory_info(),
        "disk": _read_disk_info("/"),
        "gpus": _query_nvidia_gpus(),
    }
