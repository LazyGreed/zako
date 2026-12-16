#!/usr/bin/env python3
"""Dragstrip (arXiv:2612.21036v1) GPU benchmark measurement & trace decomposition.

Pure Python stdlib library providing:
- Host-wide GPU timing isolation via exclusive ``fcntl.flock`` locking.
- Paired alternating-order benchmarking with geometric speedup, clipped log10
  score, narrow-lead and high-jitter diagnostics.
- Exact interval-union GPU trace decomposition (kernel, non-overlapped copy,
  and residual host time) plus Chrome/CUPTI/PyTorch JSON trace parsing.
- Speedup coverage summaries and deterministic paired bootstrap 95% CIs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import fcntl
import json
import math
from pathlib import Path
import random
import statistics
import time
from typing import Any, Callable, Iterable, Mapping, Sequence, TextIO

DEFAULT_LOCK_PATH = Path("/tmp/zako-gpu-bench.lock")

_MIN_TIME_SEC = 1e-12
_CLIP_MIN = 0.0
_CLIP_MAX = 4.0
_NARROW_LEAD_LOW = 0.85
_NARROW_LEAD_HIGH = 1.20
_HIGH_JITTER_SPAN = 1.25


class HostGpuLock:
    """Exclusive host-wide file lock enforcing GPU timing isolation.

    Prevents concurrent benchmark processes from contending on the GPU,
    avoiding the ~0.64x speedup degradation and up to 7.2x fast-kernel
    contention observed in Dragstrip without host isolation.
    """

    def __init__(
        self,
        lock_path: str | Path = DEFAULT_LOCK_PATH,
        *,
        non_blocking: bool = False,
    ) -> None:
        self.lock_path = Path(lock_path)
        self.non_blocking = non_blocking
        self._fh: TextIO | None = None

    @property
    def is_locked(self) -> bool:
        return self._fh is not None

    def acquire(self) -> HostGpuLock:
        if self._fh is not None:
            return self
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = self.lock_path.open("a+", encoding="utf-8")
        flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if self.non_blocking else 0)
        try:
            fcntl.flock(fh.fileno(), flags)
        except Exception:
            fh.close()
            raise
        self._fh = fh
        return self

    def release(self) -> None:
        fh = self._fh
        if fh is None:
            return
        self._fh = None
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()

    def __enter__(self) -> HostGpuLock:
        return self.acquire()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()


@dataclass(frozen=True)
class PairedBenchmarkResult:
    """Summary of a paired alternating-order Dragstrip benchmark run."""

    valid: bool
    rounds: int
    warmup: int
    baseline_ms: list[float]
    candidate_ms: list[float]
    round_orders: list[tuple[str, str]]
    ratios: list[float]
    geo_speedup: float
    clipped_log_score: float
    median_baseline_ms: float
    median_candidate_ms: float
    round_span: float
    narrow_lead_warning: bool
    high_jitter_warning: bool
    lock_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)


def _clip_log10(ratio: float) -> float:
    val = math.log10(max(ratio, _MIN_TIME_SEC))
    if val < _CLIP_MIN:
        return _CLIP_MIN
    if val > _CLIP_MAX:
        return _CLIP_MAX
    return val


def run_paired_benchmark(
    baseline_fn: Callable[[], Any],
    candidate_fn: Callable[[], Any],
    *,
    rounds: int = 8,
    warmup: int = 1,
    check_fn: Callable[[Any, Any], bool] | None = None,
    lock_path: str | Path | None = None,
) -> PairedBenchmarkResult:
    """Run an isolated, paired, alternating-order benchmark.

    Executes ``warmup`` untimed calls of each function, followed by ``rounds``
    timed pairs alternating execution order (baseline first on even rounds,
    candidate first on odd rounds) under ``HostGpuLock``.
    """
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")

    effective_lock = Path(lock_path) if lock_path is not None else DEFAULT_LOCK_PATH
    baseline_ms: list[float] = []
    candidate_ms: list[float] = []
    round_orders: list[tuple[str, str]] = []
    valid = True

    with HostGpuLock(effective_lock):
        for _ in range(warmup):
            baseline_fn()
            candidate_fn()

        for round_idx in range(rounds):
            if round_idx % 2 == 0:
                t0 = time.perf_counter()
                base_out = baseline_fn()
                t1 = time.perf_counter()

                t2 = time.perf_counter()
                cand_out = candidate_fn()
                t3 = time.perf_counter()

                base_dt = max(t1 - t0, _MIN_TIME_SEC)
                cand_dt = max(t3 - t2, _MIN_TIME_SEC)
                round_orders.append(("baseline", "candidate"))
            else:
                t0 = time.perf_counter()
                cand_out = candidate_fn()
                t1 = time.perf_counter()

                t2 = time.perf_counter()
                base_out = baseline_fn()
                t3 = time.perf_counter()

                cand_dt = max(t1 - t0, _MIN_TIME_SEC)
                base_dt = max(t3 - t2, _MIN_TIME_SEC)
                round_orders.append(("candidate", "baseline"))

            baseline_ms.append(base_dt * 1000.0)
            candidate_ms.append(cand_dt * 1000.0)

            if check_fn is not None and not bool(check_fn(base_out, cand_out)):
                valid = False

    ratios = [b / c for b, c in zip(baseline_ms, candidate_ms)]
    geo_speedup = math.exp(statistics.fmean(math.log(r) for r in ratios))
    clipped_log_score = (
        statistics.fmean(_clip_log10(r) for r in ratios) if valid else 0.0
    )
    median_baseline_ms = statistics.median(baseline_ms)
    median_candidate_ms = statistics.median(candidate_ms)
    round_span = max(ratios) / min(ratios)
    narrow_lead_warning = _NARROW_LEAD_LOW <= geo_speedup <= _NARROW_LEAD_HIGH
    high_jitter_warning = round_span > _HIGH_JITTER_SPAN

    return PairedBenchmarkResult(
        valid=valid,
        rounds=rounds,
        warmup=warmup,
        baseline_ms=baseline_ms,
        candidate_ms=candidate_ms,
        round_orders=round_orders,
        ratios=ratios,
        geo_speedup=geo_speedup,
        clipped_log_score=clipped_log_score,
        median_baseline_ms=median_baseline_ms,
        median_candidate_ms=median_candidate_ms,
        round_span=round_span,
        narrow_lead_warning=narrow_lead_warning,
        high_jitter_warning=high_jitter_warning,
        lock_path=str(effective_lock),
    )


def _merge_intervals(
    intervals: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    cleaned: list[tuple[float, float]] = []
    for start, end in intervals:
        s = float(start)
        e = float(end)
        if math.isfinite(s) and math.isfinite(e) and e > s:
            cleaned.append((s, e))
    if not cleaned:
        return []
    cleaned.sort(key=lambda item: (item[0], item[1]))
    merged: list[tuple[float, float]] = [cleaned[0]]
    for s, e in cleaned[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            if e > prev_e:
                merged[-1] = (prev_s, e)
        else:
            merged.append((s, e))
    return merged


def _interval_intersection_len(
    intervals_a: Sequence[tuple[float, float]],
    intervals_b: Sequence[tuple[float, float]],
) -> float:
    i = 0
    j = 0
    overlap = 0.0
    n_a = len(intervals_a)
    n_b = len(intervals_b)
    while i < n_a and j < n_b:
        lo = max(intervals_a[i][0], intervals_b[j][0])
        hi = min(intervals_a[i][1], intervals_b[j][1])
        if hi > lo:
            overlap += hi - lo
        if intervals_a[i][1] < intervals_b[j][1]:
            i += 1
        else:
            j += 1
    return overlap


def decompose_trace_intervals(
    wall_ms: float,
    kernel_intervals: list[tuple[float, float]],
    copy_intervals: list[tuple[float, float]],
) -> dict[str, Any]:
    """Decompose wall time into kernel, non-overlapped copy, and host time.

    Computes the exact interval union of ``kernel_intervals``, then subtracts
    any overlap with kernels from the union of ``copy_intervals``. Caps active
    GPU time at ``wall_ms`` (Dragstrip Appendix E clipping) and assigns the
    residual to ``host_ms``.
    """
    wall = float(wall_ms)
    if not math.isfinite(wall) or wall < 0.0:
        raise ValueError(f"wall_ms must be finite and >= 0, got {wall_ms}")

    if wall == 0.0:
        return {
            "wall_ms": 0.0,
            "kernel_ms": 0.0,
            "copy_ms": 0.0,
            "host_ms": 0.0,
            "kernel_pct": 0.0,
            "copy_pct": 0.0,
            "host_pct": 0.0,
            "host_bound": False,
        }

    merged_kernels = _merge_intervals(kernel_intervals)
    merged_copies = _merge_intervals(copy_intervals)

    raw_kernel_ms = sum(e - s for s, e in merged_kernels)
    raw_copy_union = sum(e - s for s, e in merged_copies)
    copy_kernel_overlap = _interval_intersection_len(merged_copies, merged_kernels)
    raw_copy_ms = max(0.0, raw_copy_union - copy_kernel_overlap)

    kernel_ms = min(raw_kernel_ms, wall)
    copy_ms = min(raw_copy_ms, max(0.0, wall - kernel_ms))
    host_ms = max(0.0, wall - kernel_ms - copy_ms)

    kernel_pct = (kernel_ms / wall) * 100.0
    copy_pct = (copy_ms / wall) * 100.0
    host_pct = (host_ms / wall) * 100.0

    return {
        "wall_ms": wall,
        "kernel_ms": kernel_ms,
        "copy_ms": copy_ms,
        "host_ms": host_ms,
        "kernel_pct": kernel_pct,
        "copy_pct": copy_pct,
        "host_pct": host_pct,
        "host_bound": host_pct > 50.0,
    }


_COPY_CAT_TOKENS = frozenset(
    {"gpu_memcpy", "cuda_memcpy", "memcpy", "gpu_memset", "memset"}
)
_KERNEL_CAT_TOKENS = frozenset({"kernel", "gpu_kernel", "cuda_kernel"})
_HOST_CAT_TOKENS = frozenset(
    {"cuda_runtime", "cpu_op", "user_annotation", "python_function", "runtime"}
)


def _classify_trace_event(cat: str, name: str) -> str | None:
    cat_tokens = {tok.strip().lower() for tok in cat.split(",") if tok.strip()}
    name_l = name.strip().lower()

    if cat_tokens & _COPY_CAT_TOKENS:
        return "copy"
    if cat_tokens & _KERNEL_CAT_TOKENS:
        return "kernel"
    if cat_tokens & _HOST_CAT_TOKENS:
        return None
    if name_l.startswith(("memcpy", "memset")) or "memcpy (" in name_l:
        return "copy"
    return None


def parse_chrome_trace_intervals(trace_json_path: str | Path) -> dict[str, Any]:
    """Extract GPU kernel and memcpy ``(start_ms, end_ms)`` intervals from JSON.

    Supports standard Chrome Trace Event Format (both ``{"traceEvents": [...]}``
    and bare event lists) emitted by CUPTI and PyTorch profiler, converting
    microsecond ``ts``/``dur`` timestamps into milliseconds.
    """
    path = Path(trace_json_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        events = payload.get("traceEvents", [])
    elif isinstance(payload, list):
        events = payload
    else:
        raise ValueError("Unsupported Chrome trace JSON root structure")

    kernel_intervals: list[tuple[float, float]] = []
    copy_intervals: list[tuple[float, float]] = []
    min_start_ms: float | None = None
    max_end_ms: float | None = None

    for event in events:
        if not isinstance(event, Mapping):
            continue
        if event.get("ph") != "X":
            continue
        ts = event.get("ts")
        dur = event.get("dur")
        if not isinstance(ts, (int, float)) or not isinstance(dur, (int, float)):
            continue
        if dur <= 0:
            continue

        start_ms = float(ts) / 1000.0
        end_ms = (float(ts) + float(dur)) / 1000.0
        if not (math.isfinite(start_ms) and math.isfinite(end_ms)):
            continue

        if min_start_ms is None or start_ms < min_start_ms:
            min_start_ms = start_ms
        if max_end_ms is None or end_ms > max_end_ms:
            max_end_ms = end_ms

        kind = _classify_trace_event(
            str(event.get("cat", "")),
            str(event.get("name", "")),
        )
        if kind == "kernel":
            kernel_intervals.append((start_ms, end_ms))
        elif kind == "copy":
            copy_intervals.append((start_ms, end_ms))

    wall_ms = (
        max(0.0, max_end_ms - min_start_ms)
        if min_start_ms is not None and max_end_ms is not None
        else 0.0
    )
    return {
        "wall_ms": wall_ms,
        "kernel_intervals": kernel_intervals,
        "copy_intervals": copy_intervals,
    }


def _extract_record_speedup(record: Any) -> tuple[bool, float, float | None]:
    if isinstance(record, PairedBenchmarkResult):
        return record.valid, record.geo_speedup, record.clipped_log_score
    if isinstance(record, Mapping):
        valid = bool(record.get("valid", True))
        raw_speedup = record.get("geo_speedup", record.get("speedup", 0.0))
        speedup = float(raw_speedup)
        clipped = record.get("clipped_log_score")
        return valid, speedup, (float(clipped) if clipped is not None else None)
    if isinstance(record, (int, float)):
        speedup = float(record)
        return speedup > 0.0, speedup, None
    raise TypeError(f"Unsupported benchmark record type: {type(record).__name__}")


def compute_speedup_coverage(
    records: Iterable[Any],
    thresholds: Sequence[float] = (1.0, 5.0, 10.0, 100.0),
) -> dict[str, Any]:
    """Compute Dragstrip speedup coverage across threshold tiers."""
    parsed = [_extract_record_speedup(rec) for rec in records]
    total = len(parsed)
    valid_speedups: list[float] = []
    clipped_scores: list[float] = []

    for valid, speedup, clipped in parsed:
        if valid and speedup > 0.0 and math.isfinite(speedup):
            valid_speedups.append(speedup)
            clipped_scores.append(
                clipped if clipped is not None else _clip_log10(speedup)
            )
        else:
            clipped_scores.append(0.0)

    counts: dict[float, int] = {}
    coverage: dict[float, float] = {}
    for thresh in thresholds:
        t = float(thresh)
        cnt = sum(1 for s in valid_speedups if s >= t)
        counts[t] = cnt
        coverage[t] = (cnt / total) if total > 0 else 0.0

    geo_mean_speedup = (
        math.exp(statistics.fmean(math.log(s) for s in valid_speedups))
        if valid_speedups
        else 0.0
    )
    mean_clipped_log_score = statistics.fmean(clipped_scores) if total > 0 else 0.0

    return {
        "total": total,
        "valid_count": len(valid_speedups),
        "valid_rate": (len(valid_speedups) / total) if total > 0 else 0.0,
        "counts": counts,
        "coverage": coverage,
        "geo_mean_speedup": geo_mean_speedup,
        "mean_clipped_log_score": mean_clipped_log_score,
    }


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    weight = pos - lo
    return sorted_vals[lo] * (1.0 - weight) + sorted_vals[hi] * weight


def paired_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 20261216,
) -> dict[str, Any]:
    """Compute paired mean difference (A - B) and 95% bootstrap percentile CI."""
    if len(values_a) != len(values_b):
        raise ValueError(
            f"values_a and values_b must have equal length, got {len(values_a)} vs {len(values_b)}"
        )
    n = len(values_a)
    if n == 0:
        raise ValueError("values_a and values_b must be non-empty")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")

    diffs = [float(a) - float(b) for a, b in zip(values_a, values_b)]
    mean_diff = statistics.fmean(diffs)

    rng = random.Random(seed)
    boot_means = [
        statistics.fmean(diffs[rng.randrange(n)] for _ in range(n))
        for _ in range(n_resamples)
    ]
    boot_means.sort()

    ci_low = _percentile(boot_means, 0.025)
    ci_high = _percentile(boot_means, 0.975)

    return {
        "mean_diff": mean_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci": [ci_low, ci_high],
        "n_pairs": n,
        "n_resamples": n_resamples,
        "seed": seed,
        "significant": (ci_low > 0.0) or (ci_high < 0.0),
    }
