#!/usr/bin/env python3
"""Reproducible baseline-vs-candidate measurement for streaming serving endpoints.

Talks to two OpenAI-compatible ``/v1/chat/completions`` endpoints with the same
prompt, temperature, seed, request count, and concurrency levels.  Per request
it records time-to-first-token (TTFT), inter-token latencies (ITL, arrival gaps
between streamed token chunks), completion tokens, and end-to-end throughput.
Cache counters are taken from the usage payload or cache response headers, and
server memory is sampled from ``/proc/<pid>`` plus NVML when available.

Usage:
    python benchmarks/compare_serving.py \
        --baseline-url http://127.0.0.1:8989/v1 \
        --candidate-url http://127.0.0.1:8990/v1 \
        --model qwen4 --max-tokens 128 \
        --concurrency 1,4,8 --requests 8 --warmup 1 \
        --json-out serving-comparison.json

No weights, provider configuration, or network access beyond the two endpoints
is touched.  Missing counters are reported as ``null``, never fabricated.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from bench_cross_engine import percentile  # noqa: E402

SCHEMA_VERSION = "serving_comparison_v1"
DEFAULT_PROMPT = "Explain in three short sentences why streaming metrics need percentiles."
DEFAULT_TIMEOUT_S = 300.0

CACHE_TOKEN_KEYS: Tuple[str, ...] = (
    "cached_tokens",
    "cache_read_input_tokens",
    "prompt_cache_hit_tokens",
)
CACHE_HEADER_KEYS: Tuple[str, ...] = (
    "x-cache-hit-tokens",
    "x-prefix-cache-hit-tokens",
    "x-cached-tokens",
)

# (dotted metric path, unit, direction) used by the baseline-vs-candidate table.
COMPARE_METRICS: Tuple[Tuple[str, str, str], ...] = (
    ("ttft_ms.p50", "ms", "lower"),
    ("ttft_ms.p95", "ms", "lower"),
    ("ttft_ms.p99", "ms", "lower"),
    ("itl_ms.p50", "ms", "lower"),
    ("itl_ms.p95", "ms", "lower"),
    ("itl_ms.p99", "ms", "lower"),
    ("decode_tps.mean", "tok/s", "higher"),
    ("completion_tps.mean", "tok/s", "higher"),
    ("throughput_tps", "tok/s", "higher"),
    ("cache_hit_rate", "ratio", "higher"),
    ("memory.rss_mib_max", "MiB", "lower"),
    ("memory.gpu_mem_mib_max", "MiB", "lower"),
)

# Paired AB/BA inference is only reported for these named metrics.
PAIRED_METRICS: Tuple[Tuple[str, str], ...] = (
    ("throughput_tps", "tok/s"),
    ("ttft_ms.p50", "ms"),
)
MIN_PAIRED_TRIALS = 5
BOOTSTRAP_RESAMPLES = 2000


def _int_or_none(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _float_or_none(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _rate(tokens: Optional[int], seconds: Optional[float]) -> Optional[float]:
    if tokens is None or seconds is None or seconds <= 0:
        return None
    return tokens / seconds


def summarize(values: Iterable[Optional[float]]) -> Dict[str, Optional[float]]:
    """Percentile summary over the non-null values of one metric."""
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {"n": 0, "mean": None, "p50": None, "p90": None, "p95": None, "p99": None, "max": None}
    return {
        "n": len(clean),
        "mean": round(statistics.mean(clean), 3),
        "p50": round(percentile(clean, 50.0), 3),
        "p90": round(percentile(clean, 90.0), 3),
        "p95": round(percentile(clean, 95.0), 3),
        "p99": round(percentile(clean, 99.0), 3),
        "max": round(max(clean), 3),
    }


def chat_url(base_url: str) -> str:
    """Normalize a base URL or /v1 URL to the chat-completions route."""
    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return f"{url}/chat/completions"


@dataclass(frozen=True)
class RequestSample:
    ok: bool
    ttft_ms: Optional[float] = None
    itl_ms: Tuple[float, ...] = ()
    completion_tokens: Optional[int] = None
    prompt_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    cache_hit: Optional[bool] = None
    total_ms: Optional[float] = None
    chunks: int = 0
    error: Optional[str] = None

    @property
    def total_s(self) -> Optional[float]:
        return self.total_ms / 1000.0 if self.total_ms is not None else None

    @property
    def completion_tps(self) -> Optional[float]:
        return _rate(self.completion_tokens, self.total_s)

    @property
    def decode_tps(self) -> Optional[float]:
        if self.completion_tokens is None or self.ttft_ms is None or self.total_ms is None:
            return None
        if self.completion_tokens < 2 or self.total_ms <= self.ttft_ms:
            return self.completion_tps
        return _rate(self.completion_tokens - 1, (self.total_ms - self.ttft_ms) / 1000.0)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "ttft_ms": self.ttft_ms,
            "itl_ms": list(self.itl_ms),
            "completion_tokens": self.completion_tokens,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "cache_hit": self.cache_hit,
            "total_ms": self.total_ms,
            "chunks": self.chunks,
            "error": self.error,
        }


def extract_cache_counters(
    usage: Optional[Mapping[str, Any]], headers: Optional[Mapping[str, str]] = None
) -> Dict[str, Optional[Any]]:
    """Read cached-token counters, preferring an explicit usage payload."""
    cached: Optional[int] = None
    if isinstance(usage, Mapping):
        details = usage.get("prompt_tokens_details")
        if isinstance(details, Mapping):
            cached = _int_or_none(details.get("cached_tokens"))
        for key in CACHE_TOKEN_KEYS:
            if cached is not None:
                break
            cached = _int_or_none(usage.get(key))

    header_hit: Optional[bool] = None
    if headers is not None:
        if cached is None:
            for key in CACHE_HEADER_KEYS:
                raw_count = _header(headers, key)
                try:
                    cached = _int_or_none(int(raw_count)) if raw_count is not None else None
                except ValueError:
                    cached = None
                if cached is not None:
                    break
        raw_hit = _header(headers, "x-cache-hit")
        if raw_hit is not None:
            lowered = raw_hit.strip().lower()
            if lowered in ("1", "true", "yes", "hit"):
                header_hit = True
            elif lowered in ("0", "false", "no", "miss"):
                header_hit = False

    hit = header_hit if header_hit is not None else (cached > 0 if cached is not None else None)
    return {"cached_tokens": cached, "cache_hit": hit}


def _header(headers: Mapping[str, str], name: str) -> Optional[str]:
    for key, value in headers.items():
        if key.lower() == name:
            return str(value)
    return None


def _sse_events(response: Any) -> Iterator[Mapping[str, Any]]:
    for raw_line in response:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            event = json.loads(data)
        except json.JSONDecodeError:
            continue
        if isinstance(event, Mapping):
            yield event


def _apply_usage(
    usage: Any,
    completion: Optional[int],
    prompt: Optional[int],
    cached: Optional[int],
) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    if not isinstance(usage, Mapping):
        return completion, prompt, cached
    counters = extract_cache_counters(usage)
    usage_completion = _int_or_none(usage.get("completion_tokens"))
    usage_prompt = _int_or_none(usage.get("prompt_tokens"))
    if usage_completion is not None:
        completion = usage_completion
    if usage_prompt is not None:
        prompt = usage_prompt
    if counters["cached_tokens"] is not None:
        cached = counters["cached_tokens"]
    return completion, prompt, cached


def measure_request(
    base_url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int = 128,
    temperature: float = 0.0,
    seed: Optional[int] = None,
    api_key: Optional[str] = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    include_usage: bool = True,
) -> RequestSample:
    """Run one streaming request and time TTFT, ITL, and completion."""
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    if seed is not None:
        payload["seed"] = seed
    if include_usage:
        payload["stream_options"] = {"include_usage": True}
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        chat_url(base_url), data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )

    t0 = time.perf_counter()
    ttft_ms: Optional[float] = None
    last_token_t: Optional[float] = None
    itls: List[float] = []
    token_chunks = 0
    completion: Optional[int] = None
    prompt_tokens: Optional[int] = None
    cached: Optional[int] = None
    cache_hit: Optional[bool] = None

    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            header_counters = extract_cache_counters(None, dict(response.headers.items()))
            ctype = (response.headers.get("Content-Type") or "").lower()
            if "text/event-stream" in ctype:
                for event in _sse_events(response):
                    now = time.perf_counter()
                    completion, prompt_tokens, cached = _apply_usage(
                        event.get("usage"), completion, prompt_tokens, cached
                    )
                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content") or delta.get("reasoning_content") or ""
                    if not piece:
                        continue
                    token_chunks += 1
                    if ttft_ms is None:
                        ttft_ms = (now - t0) * 1000.0
                    else:
                        itls.append((now - last_token_t) * 1000.0)  # type: ignore[operator]
                    last_token_t = now
            else:
                body = json.loads(response.read().decode("utf-8"))
                choices = body.get("choices") or []
                message = (choices[0].get("message") or {}) if choices else {}
                if message.get("content") or message.get("reasoning_content"):
                    token_chunks = 1
                completion, prompt_tokens, cached = _apply_usage(
                    body.get("usage"), completion, prompt_tokens, cached
                )
                ttft_ms = (time.perf_counter() - t0) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        if completion is None:
            completion = token_chunks
        if cached is None:
            cached = header_counters["cached_tokens"]
        if cache_hit is None:
            cache_hit = header_counters["cache_hit"]
            if cache_hit is None and cached is not None:
                cache_hit = cached > 0
        return RequestSample(
            ok=True,
            ttft_ms=round(ttft_ms, 3) if ttft_ms is not None else None,
            itl_ms=tuple(round(v, 3) for v in itls),
            completion_tokens=completion,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached,
            cache_hit=cache_hit,
            total_ms=round(total_ms, 3),
            chunks=token_chunks,
        )
    except Exception as exc:  # network, HTTP, JSON, or timeout failure
        return RequestSample(
            ok=False,
            total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            error=f"{type(exc).__name__}: {exc}",
        )


def aggregate_level(
    samples: Sequence[RequestSample],
    concurrency: int,
    wall_s: float,
    memory: Optional[Mapping[str, Optional[float]]] = None,
    include_requests: bool = False,
) -> Dict[str, Any]:
    ok = [s for s in samples if s.ok]
    output_tokens = sum(s.completion_tokens or 0 for s in ok)
    prompt_tokens = sum(s.prompt_tokens or 0 for s in ok)
    cached_values = [s.cached_tokens for s in ok if s.cached_tokens is not None]
    cached_tokens = sum(cached_values) if cached_values else None
    level: Dict[str, Any] = {
        "concurrency": concurrency,
        "requests": len(samples),
        "ok": len(ok),
        "errors": len(samples) - len(ok),
        "error_examples": sorted({s.error for s in samples if s.error})[:3],
        "wall_s": round(wall_s, 4),
        "output_tokens": output_tokens,
        "prompt_tokens": prompt_tokens if prompt_tokens else None,
        "cached_tokens": cached_tokens,
        "cache_hit_rate": round(cached_tokens / prompt_tokens, 4)
        if cached_tokens is not None and prompt_tokens > 0
        else None,
        "throughput_tps": round(output_tokens / wall_s, 3) if wall_s > 0 else None,
        "ttft_ms": summarize(s.ttft_ms for s in ok),
        "itl_ms": summarize(v for s in ok for v in s.itl_ms),
        "completion_tps": summarize(s.completion_tps for s in ok),
        "decode_tps": summarize(s.decode_tps for s in ok),
        "memory": {
            "rss_mib_max": (memory or {}).get("rss_mib_max"),
            "gpu_mem_mib_max": (memory or {}).get("gpu_mem_mib_max"),
        },
    }
    if include_requests:
        level["samples"] = [s.as_dict() for s in samples]
    return level


def read_proc_rss_mib(pid: int) -> Optional[float]:
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) / 1024.0
    return None


class MemorySampler:
    """Sample server RSS (and optional GPU memory) in a background thread."""

    def __init__(self, pid: Optional[int] = None, gpu_index: Optional[int] = None, interval_s: float = 0.1):
        self.pid = pid
        self.gpu_index = gpu_index
        self.interval_s = interval_s
        self._rss: List[float] = []
        self._gpu: List[float] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._nvml: Optional[Tuple[Any, Any]] = None
        if gpu_index is not None:
            try:
                import pynvml

                pynvml.nvmlInit()
                self._nvml = (pynvml, pynvml.nvmlDeviceGetHandleByIndex(gpu_index))
            except Exception:
                self._nvml = None

    def _sample_once(self) -> None:
        if self.pid is not None:
            rss = read_proc_rss_mib(self.pid)
            if rss is not None:
                self._rss.append(rss)
        if self._nvml is not None:
            pynvml, handle = self._nvml
            try:
                info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                self._gpu.append(info.used / (1024.0 * 1024.0))
            except Exception:
                pass

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample_once()

    def __enter__(self) -> "MemorySampler":
        self._sample_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._sample_once()
        if self._nvml is not None:
            try:
                self._nvml[0].nvmlShutdown()
            except Exception:
                pass

    def result(self) -> Dict[str, Optional[float]]:
        return {
            "rss_mib_max": round(max(self._rss), 3) if self._rss else None,
            "gpu_mem_mib_max": round(max(self._gpu), 3) if self._gpu else None,
        }


def _run_round(
    base_url: str,
    model: str,
    prompt: str,
    concurrency: int,
    requests: int,
    kwargs: Mapping[str, Any],
) -> Tuple[List[RequestSample], float]:
    """Run one concurrent round and return its samples plus wall time."""
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(concurrency, requests))) as pool:
        futures = [pool.submit(measure_request, base_url, model, prompt, **kwargs) for _ in range(requests)]
        samples = [future.result() for future in futures]
    return samples, time.perf_counter() - started


def run_endpoint(
    name: str,
    base_url: str,
    model: str,
    prompt: str,
    *,
    levels: Sequence[int],
    requests: int = 8,
    warmup: int = 1,
    max_tokens: int = 128,
    temperature: float = 0.0,
    seed: Optional[int] = None,
    api_key: Optional[str] = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    include_usage: bool = True,
    pid: Optional[int] = None,
    gpu_index: Optional[int] = None,
    include_requests: bool = False,
) -> Dict[str, Any]:
    """Measure one endpoint at each concurrency level."""
    kwargs = {
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "api_key": api_key,
        "timeout_s": timeout_s,
        "include_usage": include_usage,
    }
    out_levels: List[Dict[str, Any]] = []
    for concurrency in levels:
        for _ in range(max(0, warmup)):
            measure_request(base_url, model, prompt, **kwargs)
        with MemorySampler(pid=pid, gpu_index=gpu_index) as sampler:
            samples, wall_s = _run_round(base_url, model, prompt, concurrency, requests, kwargs)
        out_levels.append(
            aggregate_level(
                samples, concurrency, wall_s, sampler.result(), include_requests=include_requests
            )
        )
    return {"name": name, "url": base_url, "levels": out_levels}


def _lookup(level: Mapping[str, Any], dotted: str) -> Optional[float]:
    value: Any = level
    for part in dotted.split("."):
        if not isinstance(value, Mapping):
            return None
        value = value.get(part)
    return _float_or_none(value)


def compare_endpoints(baseline: Mapping[str, Any], candidate: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Pair levels by concurrency and diff the comparable metrics."""
    candidate_levels = {level["concurrency"]: level for level in candidate.get("levels", [])}
    rows: List[Dict[str, Any]] = []
    for base_level in baseline.get("levels", []):
        cand_level = candidate_levels.get(base_level["concurrency"])
        if cand_level is None:
            continue
        for dotted, unit, direction in COMPARE_METRICS:
            base_value = _lookup(base_level, dotted)
            cand_value = _lookup(cand_level, dotted)
            if base_value is None or cand_value is None:
                continue
            if base_value == cand_value:
                verdict = "same"
            elif (cand_value < base_value) == (direction == "lower"):
                verdict = "better"
            else:
                verdict = "worse"
            rows.append(
                {
                    "concurrency": base_level["concurrency"],
                    "metric": dotted,
                    "unit": unit,
                    "baseline": round(base_value, 4),
                    "candidate": round(cand_value, 4),
                    "delta_pct": round((cand_value - base_value) / abs(base_value) * 100.0, 2)
                    if base_value
                    else None,
                    "verdict": verdict,
                }
            )
    return rows


def bootstrap_mean_ci(
    values: Iterable[Optional[float]],
    *,
    confidence: float = 0.95,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 0,
) -> Dict[str, Any]:
    """Seeded percentile-bootstrap interval for the mean.

    Returns null bounds with a reason when fewer than ``MIN_PAIRED_TRIALS``
    values are available, so no inference is claimed from tiny samples.
    """
    clean = [float(v) for v in values if v is not None]
    stats: Dict[str, Any] = {
        "n": len(clean),
        "mean": round(statistics.mean(clean), 4) if clean else None,
        "ci_low": None,
        "ci_high": None,
        "confidence": confidence,
    }
    if len(clean) < MIN_PAIRED_TRIALS:
        stats["reason"] = f"needs at least {MIN_PAIRED_TRIALS} valid pairs"
        return stats
    rng = random.Random(seed)
    means = [
        statistics.mean(clean[rng.randrange(len(clean))] for _ in range(len(clean)))
        for _ in range(resamples)
    ]
    tail = (1.0 - confidence) / 2.0 * 100.0
    stats["ci_low"] = round(percentile(means, tail), 4)
    stats["ci_high"] = round(percentile(means, 100.0 - tail), 4)
    return stats


def paired_intervals(
    pairs: Sequence[Mapping[str, Any]],
    *,
    confidence: float = 0.95,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 0,
) -> Dict[str, Any]:
    """Reject invalid AB/BA pairs and bootstrap candidate - baseline deltas.

    A pair is invalid when either side had a failed request or no successful
    request.  Each metric additionally skips pairs where it is missing.
    """
    valid: List[Mapping[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for pair in pairs:
        base = pair.get("baseline") or {}
        cand = pair.get("candidate") or {}
        if base.get("errors") or cand.get("errors") or not base.get("ok") or not cand.get("ok"):
            rejected.append({"trial": pair.get("trial"), "reason": "failed requests"})
        else:
            valid.append(pair)
    metrics: Dict[str, Dict[str, Any]] = {}
    for dotted, unit in PAIRED_METRICS:
        diffs = []
        for pair in valid:
            base_value = _lookup(pair["baseline"], dotted)
            cand_value = _lookup(pair["candidate"], dotted)
            if base_value is not None and cand_value is not None:
                diffs.append(cand_value - base_value)
        stats = bootstrap_mean_ci(diffs, confidence=confidence, resamples=resamples, seed=seed)
        stats.update({"metric": dotted, "unit": unit})
        metrics[dotted] = stats
    return {
        "pairs": len(pairs),
        "valid_pairs": len(valid),
        "rejected_pairs": rejected,
        "metrics": metrics,
    }


def _compact_level(level: Mapping[str, Any]) -> Dict[str, Any]:
    ttft = level.get("ttft_ms") or {}
    return {
        "ok": level.get("ok", 0),
        "errors": level.get("errors", 0),
        "throughput_tps": level.get("throughput_tps"),
        "ttft_ms": {"p50": ttft.get("p50")},
    }


def run_paired_endpoints(
    baseline_name: str,
    baseline_url: str,
    candidate_name: str,
    candidate_url: str,
    model: str,
    prompt: str,
    *,
    levels: Sequence[int],
    trials: int,
    requests: int = 8,
    warmup: int = 1,
    max_tokens: int = 128,
    temperature: float = 0.0,
    seed: Optional[int] = None,
    api_key: Optional[str] = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    include_usage: bool = True,
    baseline_pid: Optional[int] = None,
    candidate_pid: Optional[int] = None,
    gpu_index: Optional[int] = None,
    bootstrap_seed: int = 0,
    include_requests: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    """Run alternating AB/BA paired trials and summarize per level.

    Odd trials run baseline then candidate (AB); even trials run BA, so slow
    drift affects both endpoints symmetrically.  Endpoint levels pool every
    trial's samples so the existing comparison table keeps working.
    """
    kwargs = {
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "api_key": api_key,
        "timeout_s": timeout_s,
        "include_usage": include_usage,
    }
    roles = {
        "baseline": (baseline_name, baseline_url, baseline_pid),
        "candidate": (candidate_name, candidate_url, candidate_pid),
    }
    endpoint_reports = {
        role: {"name": name, "url": url, "levels": []} for role, (name, url, _) in roles.items()
    }
    paired_levels: List[Dict[str, Any]] = []
    for concurrency in levels:
        for _, url, _ in roles.values():
            for _ in range(max(0, warmup)):
                measure_request(url, model, prompt, **kwargs)
        samples_by_role: Dict[str, List[RequestSample]] = {"baseline": [], "candidate": []}
        wall_by_role = {"baseline": 0.0, "candidate": 0.0}
        memory_by_role: Dict[str, Dict[str, Optional[float]]] = {
            role: {"rss_mib_max": None, "gpu_mem_mib_max": None} for role in roles
        }
        pairs: List[Dict[str, Any]] = []
        for trial in range(trials):
            order = ["baseline", "candidate"] if trial % 2 == 0 else ["candidate", "baseline"]
            round_levels: Dict[str, Dict[str, Any]] = {}
            for role in order:
                _, url, pid = roles[role]
                with MemorySampler(pid=pid, gpu_index=gpu_index) as sampler:
                    samples, wall_s = _run_round(url, model, prompt, concurrency, requests, kwargs)
                memory = sampler.result()
                samples_by_role[role].extend(samples)
                wall_by_role[role] += wall_s
                for key, value in memory.items():
                    if value is not None:
                        current = memory_by_role[role][key]
                        memory_by_role[role][key] = value if current is None else max(current, value)
                round_levels[role] = aggregate_level(
                    samples, concurrency, wall_s, memory, include_requests=include_requests
                )
            pairs.append(
                {
                    "trial": trial + 1,
                    "order": "AB" if order[0] == "baseline" else "BA",
                    "baseline": _compact_level(round_levels["baseline"]),
                    "candidate": _compact_level(round_levels["candidate"]),
                }
            )
        for role in roles:
            endpoint_reports[role]["levels"].append(
                aggregate_level(
                    samples_by_role[role],
                    concurrency,
                    wall_by_role[role],
                    memory_by_role[role],
                    include_requests=include_requests,
                )
            )
        summary = paired_intervals(pairs, seed=bootstrap_seed)
        summary.update({"concurrency": concurrency, "trials": trials})
        if include_requests:
            summary["records"] = pairs
        paired_levels.append(summary)
    return endpoint_reports["baseline"], endpoint_reports["candidate"], paired_levels


def _fmt(value: Optional[float], digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _level_line(endpoint: str, level: Mapping[str, Any]) -> str:
    memory = level.get("memory") or {}
    return (
        f"| {endpoint} | {level['concurrency']} | {level['ok']}/{level['requests']} | "
        f"{_fmt(level['ttft_ms']['p50'])}/{_fmt(level['ttft_ms']['p95'])}/{_fmt(level['ttft_ms']['p99'])} | "
        f"{_fmt(level['itl_ms']['p50'])}/{_fmt(level['itl_ms']['p95'])}/{_fmt(level['itl_ms']['p99'])} | "
        f"{_fmt(level['decode_tps']['mean'])} | {_fmt(level['throughput_tps'])} | "
        f"{_fmt(level['cache_hit_rate'], 3)} | {_fmt(memory.get('rss_mib_max'))} | "
        f"{_fmt(memory.get('gpu_mem_mib_max'))} |"
    )


def render_markdown(report: Mapping[str, Any]) -> str:
    config = report["config"]
    endpoints = report["endpoints"]
    lines = [
        "# Serving Comparison",
        "",
        f"- **Baseline**: {endpoints[0]['name']} ({endpoints[0]['url']})",
        f"- **Candidate**: {endpoints[1]['name']} ({endpoints[1]['url']})",
        f"- **Model**: {config['model']}",
        f"- **Prompt SHA-256**: `{config['prompt_sha256'][:16]}` ({config['prompt_chars']} chars)",
        f"- **Max tokens**: {config['max_tokens']} | **Requests/level**: {config['requests']} | "
        f"**Warmup**: {config['warmup']} | **Concurrency**: {','.join(map(str, config['concurrency']))}",
        f"- **Generated**: {report['generated_at']}",
        "",
        "TTFT/ITL cells are p50/p95/p99 in ms. ITL is the gap between streamed token chunks.",
        "",
        "| Endpoint | Conc | OK/Req | TTFT ms | ITL ms | Decode tok/s | Throughput tok/s | Cache hit | RSS MiB | GPU MiB |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for endpoint in endpoints:
        for level in endpoint["levels"]:
            lines.append(_level_line(endpoint["name"], level))

    rows = report.get("comparison") or []
    if rows:
        lines += [
            "",
            "## Baseline vs candidate",
            "",
            "| Conc | Metric | Unit | Baseline | Candidate | Delta % | Verdict |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for row in rows:
            delta = "n/a" if row["delta_pct"] is None else f"{row['delta_pct']:+.2f}%"
            lines.append(
                f"| {row['concurrency']} | {row['metric']} | {row['unit']} | "
                f"{row['baseline']} | {row['candidate']} | {delta} | {row['verdict']} |"
            )

    paired = report.get("paired") or []
    if paired:
        lines += [
            "",
            "## Paired AB/BA trials",
            "",
            "Alternating order per trial.  Deltas are candidate - baseline; intervals are seeded "
            f"bootstrap {int(round(report.get('paired_confidence', 0.95) * 100))}% (seed {config.get('bootstrap_seed', 0)}). "
            f"Inference requires at least {MIN_PAIRED_TRIALS} valid pairs.",
            "",
            "| Conc | Metric | Unit | Valid/All | Mean diff | 95% CI |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for level in paired:
            for metric, stats in level["metrics"].items():
                mean = "n/a" if stats["mean"] is None else f"{stats['mean']:+.3f}"
                if stats["ci_low"] is None or stats["ci_high"] is None:
                    interval = "insufficient"
                else:
                    interval = f"[{stats['ci_low']:+.3f}, {stats['ci_high']:+.3f}]"
                lines.append(
                    f"| {level['concurrency']} | {metric} | {stats['unit']} | "
                    f"{level['valid_pairs']}/{level['pairs']} | {mean} | {interval} |"
                )
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare streaming serving endpoints")
    parser.add_argument("--baseline-url", required=True, help="OpenAI-compatible baseline base URL")
    parser.add_argument("--candidate-url", required=True, help="OpenAI-compatible candidate base URL")
    parser.add_argument("--baseline-name", default="baseline")
    parser.add_argument("--candidate-name", default="candidate")
    parser.add_argument("--model", default="default")
    prompt_group = parser.add_mutually_exclusive_group()
    prompt_group.add_argument("--prompt", default=DEFAULT_PROMPT)
    prompt_group.add_argument("--prompt-file", type=Path)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--concurrency", default="1,4", help="Comma-separated concurrency levels")
    parser.add_argument("--requests", type=int, default=8, help="Measured requests per level")
    parser.add_argument("--warmup", type=int, default=1, help="Unmeasured warmup requests per level")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--no-stream-options", action="store_true", help="Omit stream_options.include_usage")
    parser.add_argument("--baseline-pid", type=int, default=None, help="Baseline server PID for RSS sampling")
    parser.add_argument("--candidate-pid", type=int, default=None, help="Candidate server PID for RSS sampling")
    parser.add_argument("--gpu-index", type=int, default=None, help="NVML GPU index for memory sampling")
    parser.add_argument("--per-request", action="store_true", help="Embed raw per-request samples in JSON")
    parser.add_argument(
        "--paired-trials",
        type=int,
        default=0,
        help="Alternating AB/BA paired trials per concurrency level (0 disables)",
    )
    parser.add_argument(
        "--bootstrap-seed", type=int, default=0, help="Seed for reproducible paired bootstrap intervals"
    )
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    return parser


def _parse_levels(raw: str) -> List[int]:
    levels = sorted({int(part) for part in raw.split(",") if part.strip()})
    if not levels or levels[0] < 1:
        raise ValueError("--concurrency needs positive integers")
    return levels


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        levels = _parse_levels(args.concurrency)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.requests < 1:
        print("error: --requests must be >= 1", file=sys.stderr)
        return 2
    if args.paired_trials < 0:
        print("error: --paired-trials must be >= 0", file=sys.stderr)
        return 2

    prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
    common = {
        "levels": levels,
        "requests": args.requests,
        "warmup": args.warmup,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "seed": args.seed,
        "api_key": args.api_key,
        "timeout_s": args.timeout,
        "include_usage": not args.no_stream_options,
        "gpu_index": args.gpu_index,
        "include_requests": args.per_request,
    }
    paired: List[Dict[str, Any]] = []
    if args.paired_trials:
        baseline, candidate, paired = run_paired_endpoints(
            args.baseline_name,
            args.baseline_url,
            args.candidate_name,
            args.candidate_url,
            args.model,
            prompt,
            trials=args.paired_trials,
            baseline_pid=args.baseline_pid,
            candidate_pid=args.candidate_pid,
            bootstrap_seed=args.bootstrap_seed,
            **common,
        )
    else:
        baseline = run_endpoint(
            args.baseline_name, args.baseline_url, args.model, prompt, pid=args.baseline_pid, **common
        )
        candidate = run_endpoint(
            args.candidate_name, args.candidate_url, args.model, prompt, pid=args.candidate_pid, **common
        )
    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {
            "model": args.model,
            "prompt": prompt,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "prompt_chars": len(prompt),
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "seed": args.seed,
            "requests": args.requests,
            "warmup": args.warmup,
            "concurrency": levels,
            "timeout_s": args.timeout,
            "stream_options_usage": not args.no_stream_options,
            "baseline_pid": args.baseline_pid,
            "candidate_pid": args.candidate_pid,
            "gpu_index": args.gpu_index,
            "paired_trials": args.paired_trials,
            "bootstrap_seed": args.bootstrap_seed,
        },
        "endpoints": [baseline, candidate],
        "comparison": compare_endpoints(baseline, candidate),
    }
    if paired:
        report["paired"] = paired
        report["paired_confidence"] = 0.95
    markdown = render_markdown(report)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(markdown, encoding="utf-8")
    print(markdown)
    healthy = all(level["ok"] > 0 for endpoint in report["endpoints"] for level in endpoint["levels"])
    return 0 if healthy else 1


if __name__ == "__main__":
    raise SystemExit(main())
