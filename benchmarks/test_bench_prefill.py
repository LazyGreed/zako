#!/usr/bin/env python3
"""Offline tests for the cold-prefill ZAKO_PF_CHUNK sweep (no engine, no GPU)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import bench_prefill as bp


class FakeWorker:
    def __init__(self, events, fail: bool = False):
        self.events = list(events)
        self.fail = fail
        self.calls = []
        self.stopped = False

    def stream_tokens(self, prompt_ids, max_new, stop_ids, **kwargs):
        self.calls.append(
            {
                "prompt_ids": list(prompt_ids),
                "max_new": max_new,
                "stop_ids": list(stop_ids),
                **kwargs,
            }
        )
        if self.fail:
            raise RuntimeError("engine died")
        yield from self.events

    def stop(self):
        self.stopped = True


def _clock(times):
    it = iter(times)
    return lambda: next(it)


def _factory(tokens_by_chunk, fail_on=None):
    workers = {}

    def make(chunk):
        events = [
            ("tokens", list(tokens_by_chunk[chunk])),
            ("done", {"prefill_tps": float(chunk)}),
        ]
        worker = FakeWorker(events, fail=chunk == fail_on)
        workers[chunk] = worker
        return worker

    return make, workers


def test_validate_pf_chunks_accepts_supported_values_and_dedupes():
    assert bp.validate_pf_chunks([4096, 128, 128, 512]) == (4096, 128, 512)


@pytest.mark.parametrize(
    "chunks",
    [
        [],
        [64],  # zako-core only
        [8192],  # zako-core only
        [100],  # not a multiple of 128
        [0],
        [-128],
        [True],
        ["512"],
        [128, 333],
    ],
)
def test_validate_pf_chunks_rejects_unsupported_values(chunks):
    with pytest.raises(ValueError):
        bp.validate_pf_chunks(chunks)


def test_parse_chunks_and_ids():
    assert bp.parse_chunks("512, 1024") == (512, 1024)
    assert bp.parse_ids("1,2, 3") == (1, 2, 3)
    assert bp.parse_ids("", required=False) == ()
    for text in ("512,abc", ""):
        with pytest.raises(ValueError):
            bp.parse_chunks(text)
    for text in ("", "-1"):
        with pytest.raises(ValueError):
            bp.parse_ids(text)
    with pytest.raises(ValueError):
        bp.parse_ids("-1", required=False)


def test_worker_env_pins_chunk_and_disables_cache():
    assert bp.worker_env(1024) == {"ZAKO_PF_CHUNK": "1024", "ZAKO_PREFIX_CACHE": "0"}


def test_prefill_timing_from_done():
    assert bp.prefill_timing(1024, {"prefill_tps": 512.0}) == (512.0, 2000.0)


@pytest.mark.parametrize(
    "stats",
    [
        {},
        {"prefill_tps": 0},
        {"prefill_tps": -5},
        {"prefill_tps": float("nan")},
        {"prefill_tps": "100"},
        {"prefill_tps": True},
    ],
)
def test_prefill_timing_ignores_missing_or_invalid(stats):
    assert bp.prefill_timing(1024, stats) == (None, None)


def test_run_once_measures_ttft_and_compares_greedy_ids():
    worker = FakeWorker(
        [
            ("tokens", [7, 8]),
            ("tokens", [9]),
            ("done", {"prefill_tps": 2000.0, "decode_tps": 50.0}),
        ]
    )
    run = bp.run_once(worker, [1, 2, 3, 4], 3, clock=_clock([10.0, 10.25]))
    assert run.token_ids == (7, 8, 9)
    assert run.ttft_ms == 250.0
    assert run.prefill_tps == 2000.0
    assert run.prefill_ms == 2.0
    assert worker.calls[0]["sampling"] == {"temperature": 0.0}
    assert worker.calls[0]["prompt_ids"] == [1, 2, 3, 4]


def test_run_once_without_done_telemetry_keeps_ttft():
    worker = FakeWorker([("tokens", [1]), ("done", {})])
    run = bp.run_once(worker, [1, 2], 1, clock=_clock([0.0, 0.5]))
    assert run.ttft_ms == 500.0
    assert run.prefill_tps is None
    assert run.prefill_ms is None


def test_run_sweep_requires_exact_greedy_match():
    factory, workers = _factory({512: [1, 2, 3], 1024: [1, 2, 3], 2048: [1, 2, 3]})
    report = bp.run_sweep(
        factory, [10, 11], [512, 1024, 2048], 3, clock=_clock([0.0, 0.1] * 3)
    )
    assert report.exact_match
    assert report.mismatches() == ()
    assert report.baseline_chunk == 512
    assert report.fastest_ttft().pf_chunk == 512
    assert all(worker.stopped for worker in workers.values())


def test_run_sweep_flags_greedy_mismatch():
    factory, _ = _factory({512: [1, 2, 3], 1024: [1, 2, 4], 2048: [1, 2, 3]})
    report = bp.run_sweep(factory, [10], [512, 1024, 2048], 3, clock=_clock([0.0, 0.1] * 3))
    assert not report.exact_match
    assert report.mismatches() == (1024,)
    payload = report.to_dict()
    assert payload["exact_match"] is False
    assert payload["mismatched_chunks"] == [1024]


def test_run_sweep_stops_workers_when_stream_fails():
    factory, workers = _factory({512: [1], 1024: [1]}, fail_on=1024)
    with pytest.raises(RuntimeError):
        bp.run_sweep(factory, [10], [512, 1024], 1)
    assert workers[512].stopped
    assert workers[1024].stopped


@pytest.mark.parametrize("prompt,max_new", [([], 1), ([1], 0)])
def test_run_sweep_rejects_invalid_input(prompt, max_new):
    factory, workers = _factory({512: [1]})
    with pytest.raises(ValueError):
        bp.run_sweep(factory, prompt, [512], max_new)
    assert workers == {}


def test_run_sweep_validates_chunks_before_spawning():
    factory, workers = _factory({512: [1]})
    with pytest.raises(ValueError):
        bp.run_sweep(factory, [1], [64])
    assert workers == {}


def test_main_exit_codes(monkeypatch):
    factory, _ = _factory({512: [1], 1024: [2]})
    monkeypatch.setattr(bp, "make_worker_factory", lambda *a, **k: factory)
    argv = ["--prompt-ids", "10", "--chunks", "512,1024", "--max-new", "1", "--", "engine"]
    assert bp.main(argv) == 1
    monkeypatch.setattr(
        bp, "make_worker_factory", lambda *a, **k: _factory({512: [1], 1024: [1]})[0]
    )
    assert bp.main(argv) == 0
    assert bp.main(["--prompt-ids", "10", "--chunks", "64", "--", "engine"]) == 2
