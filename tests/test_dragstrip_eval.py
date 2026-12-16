#!/usr/bin/env python3
"""Unit tests for benchmarks/dragstrip_eval.py (Dragstrip arXiv:2612.21036v1)."""
from __future__ import annotations

import json
import math
import multiprocessing
from pathlib import Path
import sys
import time

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import dragstrip_eval as de


# ---------------------------------------------------------------------------
# 1. HostGpuLock exclusivity
# ---------------------------------------------------------------------------


def _child_try_nonblocking_lock(lock_path: str, queue: multiprocessing.Queue) -> None:
    try:
        with de.HostGpuLock(lock_path, non_blocking=True):
            queue.put("acquired")
    except BlockingIOError:
        queue.put("blocked")


def _child_hold_and_release(
    lock_path: str,
    acquired_evt: multiprocessing.Event,
    release_evt: multiprocessing.Event,
) -> None:
    with de.HostGpuLock(lock_path):
        acquired_evt.set()
        release_evt.wait(timeout=5.0)


def test_host_gpu_lock_exclusivity_across_processes(tmp_path: Path) -> None:
    lock_file = tmp_path / "nested" / "gpu-bench.lock"
    ctx = multiprocessing.get_context("spawn")
    q: multiprocessing.Queue = ctx.Queue()

    with de.HostGpuLock(lock_file) as lock:
        assert lock.is_locked
        proc = ctx.Process(
            target=_child_try_nonblocking_lock,
            args=(str(lock_file), q),
        )
        proc.start()
        proc.join(timeout=5.0)
        assert proc.exitcode == 0
        assert q.get(timeout=2.0) == "blocked"

    assert not lock.is_locked

    # After release, another process can acquire immediately.
    proc2 = ctx.Process(
        target=_child_try_nonblocking_lock,
        args=(str(lock_file), q),
    )
    proc2.start()
    proc2.join(timeout=5.0)
    assert proc2.exitcode == 0
    assert q.get(timeout=2.0) == "acquired"


def test_host_gpu_lock_blocks_until_holder_releases(tmp_path: Path) -> None:
    lock_file = tmp_path / "wait.lock"
    ctx = multiprocessing.get_context("spawn")
    acquired = ctx.Event()
    release = ctx.Event()

    holder = ctx.Process(
        target=_child_hold_and_release,
        args=(str(lock_file), acquired, release),
    )
    holder.start()
    try:
        assert acquired.wait(timeout=5.0)
        # Non-blocking must fail while holder has lock.
        with pytest.raises(BlockingIOError):
            with de.HostGpuLock(lock_file, non_blocking=True):
                pass
        release.set()
        holder.join(timeout=5.0)
        assert holder.exitcode == 0

        # Blocking acquire succeeds cleanly after release.
        with de.HostGpuLock(lock_file) as lock:
            assert lock.is_locked
    finally:
        release.set()
        if holder.is_alive():
            holder.terminate()
            holder.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 2. Paired benchmark: alternating order, warmup, check_fn, & Dragstrip math
# ---------------------------------------------------------------------------


def test_run_paired_benchmark_alternating_order_and_warmup(tmp_path: Path) -> None:
    events: list[str] = []

    def base() -> int:
        events.append("base")
        return 42

    def cand() -> int:
        events.append("cand")
        return 42

    res = de.run_paired_benchmark(
        base,
        cand,
        rounds=4,
        warmup=2,
        check_fn=lambda a, b: a == b,
        lock_path=tmp_path / "bench.lock",
    )

    # 2 warmup pairs (base, cand) + 4 alternating timed rounds:
    # r0: base, cand | r1: cand, base | r2: base, cand | r3: cand, base
    assert events == [
        "base", "cand",
        "base", "cand",
        "base", "cand",
        "cand", "base",
        "base", "cand",
        "cand", "base",
    ]
    assert res.valid is True
    assert res.rounds == 4
    assert res.warmup == 2
    assert res.round_orders == [
        ("baseline", "candidate"),
        ("candidate", "baseline"),
        ("baseline", "candidate"),
        ("candidate", "baseline"),
    ]


def test_run_paired_benchmark_exact_metrics_and_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Deterministic perf_counter: 4 rounds with exact durations (in seconds):
    # r0 (base first): base=0.020, cand=0.010 -> ratio=2.0
    # r1 (cand first): cand=0.005, base=0.020 -> ratio=4.0
    # r2 (base first): base=0.010, cand=0.005 -> ratio=2.0
    # r3 (cand first): cand=0.005, base=0.020 -> ratio=4.0
    durations = iter([0.020, 0.010, 0.005, 0.020, 0.010, 0.005, 0.005, 0.020])
    clock_state = {"t": 100.0, "inside": False}

    def fake_perf_counter() -> float:
        if not clock_state["inside"]:
            clock_state["inside"] = True
            return clock_state["t"]
        clock_state["inside"] = False
        clock_state["t"] += next(durations)
        return clock_state["t"]

    monkeypatch.setattr(de.time, "perf_counter", fake_perf_counter)

    res = de.run_paired_benchmark(
        lambda: 1,
        lambda: 1,
        rounds=4,
        warmup=0,
        lock_path=tmp_path / "metrics.lock",
    )

    assert res.ratios == pytest.approx([2.0, 4.0, 2.0, 4.0])
    expected_geo = math.sqrt(8.0)  # (2*4*2*4)^(1/4) = sqrt(8)
    expected_s = (math.log10(2.0) + math.log10(4.0)) / 2.0
    assert res.geo_speedup == pytest.approx(expected_geo)
    assert res.clipped_log_score == pytest.approx(expected_s)
    assert res.median_baseline_ms == pytest.approx(20.0)
    assert res.median_candidate_ms == pytest.approx(5.0)
    assert res.round_span == pytest.approx(2.0)
    assert res.narrow_lead_warning is False
    assert res.high_jitter_warning is True
    # Dict-style access compatibility
    assert res["geo_speedup"] == pytest.approx(expected_geo)


def test_run_paired_benchmark_narrow_lead_clipping_and_invalid_zeroing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 2 rounds: ratio=1.10 and ratio=1.10 -> narrow_lead_warning=True, high_jitter=False
    durations = iter([0.011, 0.010, 0.010, 0.011])
    state = {"t": 0.0, "inside": False}

    def fake_clock() -> float:
        if not state["inside"]:
            state["inside"] = True
            return state["t"]
        state["inside"] = False
        state["t"] += next(durations)
        return state["t"]

    monkeypatch.setattr(de.time, "perf_counter", fake_clock)

    res_narrow = de.run_paired_benchmark(
        lambda: "ok",
        lambda: "ok",
        rounds=2,
        warmup=0,
        check_fn=lambda a, b: a == b,
        lock_path=tmp_path / "narrow.lock",
    )
    assert res_narrow.geo_speedup == pytest.approx(1.1)
    assert res_narrow.narrow_lead_warning is True
    assert res_narrow.high_jitter_warning is False

    # Extreme ratios: 0.1 (clips to 0.0) and 1e6 (clips to 4.0) -> S = 2.0
    durations_extreme = iter([0.001, 0.010, 1e-6, 1.0])
    state_ext = {"t": 0.0, "inside": False}

    def fake_clock_ext() -> float:
        if not state_ext["inside"]:
            state_ext["inside"] = True
            return state_ext["t"]
        state_ext["inside"] = False
        state_ext["t"] += next(durations_extreme)
        return state_ext["t"]

    monkeypatch.setattr(de.time, "perf_counter", fake_clock_ext)
    res_clip = de.run_paired_benchmark(
        lambda: 1,
        lambda: 1,
        rounds=2,
        warmup=0,
        lock_path=tmp_path / "clip.lock",
    )
    assert res_clip.clipped_log_score == pytest.approx(2.0)

    # Invalid output forces clipped_log_score == 0.0
    durations_inv = iter([0.050, 0.010, 0.010, 0.050])
    state_inv = {"t": 0.0, "inside": False}

    def fake_clock_inv() -> float:
        if not state_inv["inside"]:
            state_inv["inside"] = True
            return state_inv["t"]
        state_inv["inside"] = False
        state_inv["t"] += next(durations_inv)
        return state_inv["t"]

    monkeypatch.setattr(de.time, "perf_counter", fake_clock_inv)
    res_inv = de.run_paired_benchmark(
        lambda: 1,
        lambda: 2,
        rounds=2,
        warmup=0,
        check_fn=lambda a, b: a == b,
        lock_path=tmp_path / "inv.lock",
    )
    assert res_inv.valid is False
    assert res_inv.clipped_log_score == 0.0


# ---------------------------------------------------------------------------
# 3. Trace interval decomposition & Chrome trace parsing
# ---------------------------------------------------------------------------


def test_decompose_trace_intervals_exact_union_and_nonoverlapped_copy() -> None:
    # Kernels: [0, 10] and [5, 15] -> union [0, 15] = 15ms (no double counting)
    #          [20, 25] -> 5ms; total kernel_ms = 20ms
    # Copies:  [10, 18] (overlaps kernel [10, 15] by 5ms -> 3ms non-overlapped)
    #          [17, 22] (merges with [10, 18] -> [10, 22], overlaps [10, 15] and [20, 22] = 7ms -> 5ms non-overlapped)
    # Wall: 100ms -> kernel=20, copy=5, host=75 (host_bound=True)
    out = de.decompose_trace_intervals(
        wall_ms=100.0,
        kernel_intervals=[(0.0, 10.0), (5.0, 15.0), (20.0, 25.0)],
        copy_intervals=[(10.0, 18.0), (17.0, 22.0)],
    )
    assert out["wall_ms"] == pytest.approx(100.0)
    assert out["kernel_ms"] == pytest.approx(20.0)
    assert out["copy_ms"] == pytest.approx(5.0)
    assert out["host_ms"] == pytest.approx(75.0)
    assert out["kernel_pct"] == pytest.approx(20.0)
    assert out["copy_pct"] == pytest.approx(5.0)
    assert out["host_pct"] == pytest.approx(75.0)
    assert out["host_bound"] is True


def test_decompose_trace_intervals_appendix_e_clipping() -> None:
    # Active GPU time exceeds wall_ms (e.g., clock skew between host and CUPTI)
    out = de.decompose_trace_intervals(
        wall_ms=10.0,
        kernel_intervals=[(0.0, 8.0)],
        copy_intervals=[(8.0, 15.0)],
    )
    assert out["kernel_ms"] == pytest.approx(8.0)
    assert out["copy_ms"] == pytest.approx(2.0)
    assert out["host_ms"] == pytest.approx(0.0)
    assert out["kernel_pct"] == pytest.approx(80.0)
    assert out["copy_pct"] == pytest.approx(20.0)
    assert out["host_pct"] == pytest.approx(0.0)
    assert out["host_bound"] is False


def test_parse_chrome_trace_intervals(tmp_path: Path) -> None:
    trace = {
        "displayTimeUnit": "ms",
        "traceEvents": [
            # Host runtime event (should be ignored for GPU intervals, contributes to wall span)
            {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 1000, "dur": 500},
            # Concurrent GPU kernels: [2.0, 5.0] and [3.0, 6.0] -> union 4.0ms
            {"ph": "X", "cat": "kernel", "name": "gemm_fp16", "ts": 2000, "dur": 3000},
            {"ph": "X", "cat": "gpu_kernel", "name": "layernorm", "ts": 3000, "dur": 3000},
            # GPU memcpy overlapping end of kernel: [5.0, 8.0] -> 2.0ms non-overlapped
            {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy HtoD (Pinned -> Device)", "ts": 5000, "dur": 3000},
            # Trailing host sync event up to 11.0ms -> total wall_ms = 11.0 - 1.0 = 10.0ms
            {"ph": "X", "cat": "cuda_runtime", "name": "cudaDeviceSynchronize", "ts": 8000, "dur": 3000},
            # Metadata event (non-X, ignored)
            {"ph": "M", "name": "process_name", "args": {"name": "python"}},
        ],
    }
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(json.dumps(trace), encoding="utf-8")

    parsed = de.parse_chrome_trace_intervals(trace_path)
    assert parsed["wall_ms"] == pytest.approx(10.0)
    assert parsed["kernel_intervals"] == [(2.0, 5.0), (3.0, 6.0)]
    assert parsed["copy_intervals"] == [(5.0, 8.0)]

    decomp = de.decompose_trace_intervals(
        parsed["wall_ms"],
        parsed["kernel_intervals"],
        parsed["copy_intervals"],
    )
    assert decomp["kernel_ms"] == pytest.approx(4.0)
    assert decomp["copy_ms"] == pytest.approx(2.0)
    assert decomp["host_ms"] == pytest.approx(4.0)
    assert decomp["host_bound"] is False


# ---------------------------------------------------------------------------
# 4. Speedup coverage & paired bootstrap CI
# ---------------------------------------------------------------------------


def test_compute_speedup_coverage() -> None:
    records = [
        {"geo_speedup": 0.9, "valid": True},
        {"geo_speedup": 2.0, "valid": True},
        {"geo_speedup": 8.0, "valid": True},
        {"geo_speedup": 150.0, "valid": True},
        {"geo_speedup": 500.0, "valid": False},  # invalid must not count
    ]
    cov = de.compute_speedup_coverage(records, thresholds=(1.0, 5.0, 10.0, 100.0))
    assert cov["total"] == 5
    assert cov["valid_count"] == 4
    assert cov["valid_rate"] == pytest.approx(0.8)
    assert cov["counts"] == {1.0: 3, 5.0: 2, 10.0: 1, 100.0: 1}
    assert cov["coverage"] == {
        1.0: pytest.approx(0.6),
        5.0: pytest.approx(0.4),
        10.0: pytest.approx(0.2),
        100.0: pytest.approx(0.2),
    }


def test_paired_bootstrap_ci_determinism_and_bounds() -> None:
    a = [2.0, 2.2, 2.1, 1.9, 2.3, 2.0, 2.1, 2.2]
    b = [1.0, 1.1, 1.0, 0.9, 1.2, 1.0, 1.1, 1.0]

    ci1 = de.paired_bootstrap_ci(a, b, n_resamples=2000, seed=20261216)
    ci2 = de.paired_bootstrap_ci(a, b, n_resamples=2000, seed=20261216)

    assert ci1 == ci2
    assert ci1["mean_diff"] == pytest.approx(sum(x - y for x, y in zip(a, b)) / len(a))
    assert ci1["ci_low"] < ci1["mean_diff"] < ci1["ci_high"]
    assert ci1["ci"] == [ci1["ci_low"], ci1["ci_high"]]
    assert ci1["ci_low"] > 0.0
    assert ci1["significant"] is True

    # Identical pairs -> zero diff and zero-width CI
    ci_zero = de.paired_bootstrap_ci(b, b, n_resamples=500, seed=42)
    assert ci_zero["mean_diff"] == 0.0
    assert ci_zero["ci"] == [0.0, 0.0]
    assert ci_zero["significant"] is False


def test_paired_bootstrap_ci_validation_errors() -> None:
    with pytest.raises(ValueError):
        de.paired_bootstrap_ci([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        de.paired_bootstrap_ci([], [])
    with pytest.raises(ValueError):
        de.paired_bootstrap_ci([1.0], [1.0], n_resamples=0)
