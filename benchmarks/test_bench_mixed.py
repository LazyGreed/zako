#!/usr/bin/env python3
"""Offline fake-clock/fake-transport tests for benchmarks/bench_mixed.py."""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import bench_mixed as bm
import compare_serving as cs


class FakeClock:
    def __init__(self, start: float = 0.0):
        self._now = start
        self._lock = threading.Lock()

    def now(self) -> float:
        with self._lock:
            return self._now

    def advance(self, seconds: float) -> None:
        with self._lock:
            self._now += seconds

    def sleep(self, seconds: float) -> None:
        self.advance(seconds)


def make_item(index: int, *, at: float = 0.0, deadline: float = 10.0, kind: str = "short") -> bm.TraceItem:
    return bm.TraceItem(
        index=index,
        request_id=f"r{index}",
        at=at,
        prompt=f"PROMPT-{index}",
        max_tokens=8,
        deadline_s=deadline,
        kind=kind,
    )


def sample(*, ok: bool = True, chunks: int = 2, completion_tokens: int = 2, error=None) -> cs.RequestSample:
    return cs.RequestSample(
        ok=ok,
        ttft_ms=1.0,
        completion_tokens=completion_tokens,
        total_ms=2.0,
        chunks=chunks,
        error=error,
    )


def duration_send(clock: FakeClock, durations):
    def send(item):
        clock.advance(durations[item.request_id])
        return sample()

    return send


def test_load_trace_parses_defaults_and_overrides(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text(
        '{"at": 0, "prompt": "short"}\n'
        "\n"
        '{"at": 0.5, "prompt": "long", "deadline": 2.5, "max_tokens": 64, "kind": "long", "id": "L1"}\n',
        encoding="utf-8",
    )
    items = bm.load_trace(path, default_deadline_s=5.0)
    assert [item.request_id for item in items] == ["req-0", "L1"]
    assert items[0].index == 0 and items[0].kind == "default"
    assert items[0].deadline_s == 5.0 and items[0].max_tokens is None
    assert items[1].at == 0.5 and items[1].deadline_s == 2.5
    assert items[1].max_tokens == 64 and items[1].kind == "long"


@pytest.mark.parametrize(
    ("lines", "match"),
    [
        (["not json"], "invalid JSON"),
        (["[1, 2]"], "JSON object"),
        (['{"prompt": "x"}'], "at must be a number"),
        (['{"at": -1, "prompt": "x"}'], "at must be >= 0"),
        (['{"at": 0}'], "prompt must be"),
        (['{"at": 0, "prompt": 5}'], "prompt must be"),
        (['{"at": 0, "prompt": "x", "deadline": 0}'], "deadline must be > 0"),
        (['{"at": 0, "prompt": "x", "max_tokens": 0}'], "max_tokens must be"),
        (['{"at": 0, "prompt": "x", "kind": ""}'], "kind must be"),
        (['{"at": 0, "prompt": "x", "id": 3}'], "id must be"),
        (['{"at": 1, "prompt": "x"}', '{"at": 0, "prompt": "y"}'], "non-decreasing"),
        (['{"at": 0, "prompt": "x", "id": "dup"}', '{"at": 0, "prompt": "y", "id": "dup"}'], "duplicate id"),
    ],
)
def test_load_trace_rejects_invalid_records(tmp_path, lines, match):
    path = tmp_path / "bad.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        bm.load_trace(path)


def test_goodput_counts_on_time_requests_once_with_queue_and_drain():
    clock = FakeClock()
    items = [
        make_item(0, at=0.0, deadline=10.0, kind="short"),
        make_item(1, at=0.5, deadline=1.0, kind="long"),
    ]
    report = bm.run_replay(
        items,
        duration_send(clock, {"r0": 2.0, "r1": 1.0}),
        clock=clock.now,
        sleep=clock.sleep,
        max_in_flight=1,
        include_outcomes=True,
    )
    assert report["requests"] == 2
    assert report["good"] == 1
    assert report["late"] == 1
    assert report["errors"] == 0 and report["unexpected_output"] == 0
    assert report["window_s"] == pytest.approx(3.0)  # drain tail past the last arrival
    assert report["goodput_rps"] == pytest.approx(1.0 / 3.0)
    assert report["queue_ms"]["max"] == pytest.approx(1500.0)
    assert report["e2e_ms"]["max"] == pytest.approx(2500.0)
    second = report["outcomes"][1]
    assert second["started_s"] == pytest.approx(2.0)
    assert second["on_time"] is False and second["good"] is False
    assert report["by_kind"]["short"]["good"] == 1
    assert report["by_kind"]["long"]["late"] == 1


def test_completion_at_deadline_is_on_time():
    clock = FakeClock()
    report = bm.run_replay(
        [make_item(0, at=0.0, deadline=1.0)],
        duration_send(clock, {"r0": 1.0}),
        clock=clock.now,
        sleep=clock.sleep,
    )
    assert report["good"] == 1
    assert report["late"] == 0


def test_replay_waits_for_arrival_timestamp():
    clock = FakeClock()
    report = bm.run_replay(
        [make_item(0, at=2.0)],
        duration_send(clock, {"r0": 0.5}),
        clock=clock.now,
        sleep=clock.sleep,
        include_outcomes=True,
    )
    outcome = report["outcomes"][0]
    assert outcome["started_s"] == pytest.approx(2.0)
    assert outcome["queue_ms"] == pytest.approx(0.0)
    assert report["window_s"] == pytest.approx(0.5)


def test_error_sample_is_not_goodput():
    clock = FakeClock()

    def send(item):
        clock.advance(0.5)
        return sample(ok=False, chunks=0, completion_tokens=None, error="boom")

    report = bm.run_replay(
        [make_item(0)], send, clock=clock.now, sleep=clock.sleep, include_outcomes=True
    )
    assert (report["good"], report["errors"], report["late"], report["unexpected_output"]) == (0, 1, 0, 0)
    assert report["outcomes"][0]["error"] == "boom"


def test_unexpected_empty_output_is_not_goodput():
    clock = FakeClock()

    def send(item):
        clock.advance(0.5)
        return sample(chunks=0, completion_tokens=0)

    report = bm.run_replay(
        [make_item(0)], send, clock=clock.now, sleep=clock.sleep, include_outcomes=True
    )
    assert report["good"] == 0
    assert report["unexpected_output"] == 1
    assert report["outcomes"][0]["status"] == "unexpected_output"


def test_sender_exception_is_recorded_as_error():
    def send(item):
        raise RuntimeError("kaboom")

    report = bm.run_replay(
        [make_item(0)], send, include_outcomes=True
    )
    assert report["errors"] == 1 and report["good"] == 0
    assert "RuntimeError: kaboom" in report["outcomes"][0]["error"]


def test_report_never_contains_prompt_text(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text('{"at": 0, "prompt": "TOP-SECRET-PROMPT", "id": "s1"}\n', encoding="utf-8")
    items = bm.load_trace(path)
    clock = FakeClock()
    report = bm.run_replay(
        items,
        duration_send(clock, {"s1": 0.1}),
        clock=clock.now,
        sleep=clock.sleep,
        include_outcomes=True,
    )
    assert "TOP-SECRET-PROMPT" not in json.dumps(report)
    assert "prompt" not in report["outcomes"][0]
    assert report["outcomes"][0]["id"] == "s1"


def test_replay_bounds_in_flight_requests():
    clock = FakeClock()
    lock = threading.Lock()
    both_started = threading.Event()
    active = 0
    peak = 0

    def send(item):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            if active == 2:
                both_started.set()
        assert both_started.wait(timeout=5)
        clock.advance(0.1)
        with lock:
            active -= 1
        return sample()

    items = [make_item(index, at=0.0) for index in range(4)]
    report = bm.run_replay(
        items, send, clock=clock.now, sleep=clock.sleep, max_in_flight=2
    )
    assert peak == 2
    assert report["good"] == 4


def test_replay_rejects_non_positive_max_in_flight():
    with pytest.raises(ValueError, match="max_in_flight"):
        bm.run_replay([], lambda item: sample(), max_in_flight=0)


def test_empty_trace_reports_no_goodput():
    report = bm.run_replay([], lambda item: sample())
    assert report["requests"] == 0
    assert report["window_s"] == 0.0
    assert report["goodput_rps"] is None
