"""Sustained cancel/reuse and admission-recovery stress for Qwen QSA slots.

Reuses the helpers and opt-in fixture from ``test_qwen_slot_parity.py``::

    ZAKO_QWEN_SLOT_PARITY_CMD='./engines/zako/zako-core --model ... \
        --serve-batch --max-slots 2 --max-seq 4096' \
        pytest tests/test_qwen_batch_stress.py

The real-engine soak is skipped without that command. ``ZAKO_QWEN_SOAK_ROUNDS``
sets its alternating-slot rounds (default 2) and
``ZAKO_QWEN_SOAK_CASE_TIMEOUT_S`` bounds each round (default the fixture
timeout). The offline tests drive ``EngineWorker`` admission bookkeeping with a
fake batch stdin and exercise the soak telemetry, so they run without weights,
GPU, or a provider.
"""
from __future__ import annotations

import math
import os
import queue
import sys
import threading
import time

import pytest

import test_qwen_slot_parity as parity
from test_qwen_slot_parity import (
    MAX_NEW,
    PREFILL_LENS,
    REPLACEMENT_TOKEN_ID,
    _assert_token_parity,
    _engine_cmd,
    _engine_worker_class,
    _isolated,
    _prompt,
    _require_running,
    _start,
    _stop,
    _wait,
)

SOAK_ROUNDS = max(1, int(os.environ.get("ZAKO_QWEN_SOAK_ROUNDS", "2")))
CASE_TIMEOUT_S = float(
    os.environ.get("ZAKO_QWEN_SOAK_CASE_TIMEOUT_S", str(parity.TIMEOUT_S)))
CLEANUP_TIMEOUT_S = 5.0


class _FakeProc:
    """Batch stdin double: streams tokens until the worker cancels the rid."""

    def __init__(self, worker, silent_prompt=None, error_prompt=None):
        self.worker = worker
        self.stdin = self
        self.stdout = None
        self.writes = []
        self.silent_prompt = silent_prompt
        self.error_prompt = error_prompt
        self._stops = {}

    def poll(self):
        return None

    def flush(self):
        pass

    def write(self, line):
        self.writes.append(line)
        parts = line.split()
        if parts[0] == "ADD":
            rid, prompt = parts[1], parts[4].split(",")
            self._stops[rid] = stop = threading.Event()
            with self.worker._q_lock:
                q = self.worker._queues[rid]
            if self.error_prompt is not None and str(self.error_prompt) in prompt:
                q.put(("err", "synthetic engine failure"))
            elif self.silent_prompt is None or str(self.silent_prompt) not in prompt:
                threading.Thread(
                    target=self._feed, args=(q, stop), daemon=True).start()
        elif parts[0] == "CANCEL":
            stop = self._stops.get(parts[1])
            if stop is not None:
                stop.set()

    @staticmethod
    def _feed(q, stop):
        while not stop.is_set():
            try:
                q.put(("tokens", [1]), timeout=0.05)
            except queue.Full:
                pass


def _fake_worker(**kwargs):
    from zako_serving.native import EngineWorker

    return EngineWorker(
        ["zako-core", "--serve-batch", "--max-slots", "2"],
        auto_start=False,
        **kwargs,
    )


def _short_timeouts(monkeypatch, timeout_s=2.0):
    monkeypatch.setattr(parity, "TIMEOUT_S", timeout_s)


def _quantile(samples, q):
    """Nearest-rank quantile; ``None`` for no samples."""
    if not samples:
        return None
    ordered = sorted(samples)
    rank = max(1, math.ceil(q * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def _latency_summary(samples):
    return {
        "count": len(samples),
        "p50": _quantile(samples, 0.5),
        "p90": _quantile(samples, 0.9),
        "max": max(samples) if samples else None,
    }


class _SoakTelemetry:
    """Per-round cancellation/reuse latency samples and exact stream IDs."""

    def __init__(self):
        self.cancel_latencies = []
        self.reuse_latencies = []
        self.survivor_ids = []
        self.replacement_ids = []

    def record(self, cancel_s, reuse_s, survivor_tokens, replacement_tokens):
        self.cancel_latencies.append(cancel_s)
        self.reuse_latencies.append(reuse_s)
        self.survivor_ids.append(tuple(survivor_tokens))
        self.replacement_ids.append(tuple(replacement_tokens))

    def summary(self):
        rounds = len(self.cancel_latencies)
        return {
            "rounds": rounds,
            "cancels": rounds,
            "reuses": len(self.reuse_latencies),
            "survivors": len(self.survivor_ids),
            "cancel_s": _latency_summary(self.cancel_latencies),
            "reuse_s": _latency_summary(self.reuse_latencies),
            "survivor_ids": self.survivor_ids,
            "replacement_ids": self.replacement_ids,
        }


def _remaining(deadline, what):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        pytest.fail(f"{what} exceeded per-case deadline {CASE_TIMEOUT_S:g}s")
    return remaining


def _stop_bounded(rec, budget=None):
    """Cancel and join within ``budget``; True once the record is finished."""
    if rec is None or rec.thread is None or rec.finished.is_set():
        return True
    if budget is None:
        budget = CLEANUP_TIMEOUT_S
    rec.cancel.set()
    rec.thread.join(max(0.0, budget))
    return rec.finished.is_set()


def _cleanup(recs):
    """Best-effort bounded cleanup that never hides an active failure."""
    cleanup_deadline = time.monotonic() + CLEANUP_TIMEOUT_S
    pending = [
        rec for rec in recs
        if rec is not None
        and not _stop_bounded(rec, cleanup_deadline - time.monotonic())
    ]
    if not pending:
        return
    message = (
        f"cleanup left {len(pending)} request(s) running after "
        f"{CLEANUP_TIMEOUT_S:g}s")
    exc = sys.exc_info()[1]
    if exc is None:
        pytest.fail(message)
    elif hasattr(exc, "add_note"):
        exc.add_note(message)


def _wait_bounded(rec, event, what, deadline):
    while True:
        if event.is_set():
            break
        if rec.error is not None:
            _stop_bounded(rec)
            raise rec.error
        if rec.finished.is_set():
            _stop_bounded(rec)
            pytest.fail(f"{what} timed out within the per-case deadline")
        remaining = _remaining(deadline, what)
        event.wait(min(0.05, remaining))
    if rec.error is not None:
        _stop_bounded(rec)
        raise rec.error


def _join_bounded(thread, deadline, what):
    thread.join(max(0.0, deadline - time.monotonic()))
    if thread.is_alive():
        pytest.fail(f"{what} did not finish within the per-case deadline")


def _timed_round(worker, survivor_len, victim_len):
    """One cancel-and-reuse round; returns streams plus latency samples."""
    deadline = time.monotonic() + CASE_TIMEOUT_S
    replacement_prompt = _prompt(victim_len, REPLACEMENT_TOKEN_ID)
    survivor = _start(worker, _prompt(survivor_len), MAX_NEW)
    victim = _start(worker, _prompt(victim_len), MAX_NEW)
    replacement = None
    try:
        _wait_bounded(
            survivor, survivor.started, f"survivor prefill {survivor_len}", deadline)
        _wait_bounded(
            victim, victim.started, f"victim prefill {victim_len}", deadline)
        _require_running(victim, "victim")
        _require_running(survivor, "survivor")
        cancelled_at = time.monotonic()
        victim.cancel.set()
        _join_bounded(victim.thread, deadline, "cancelled request")
        cancel_s = time.monotonic() - cancelled_at
        assert victim.finished.is_set(), "cancelled request did not finish"
        if victim.error is not None:
            raise victim.error
        if victim.done:
            pytest.skip(
                "victim finished before cancellation; raise "
                f"ZAKO_QWEN_SLOT_PARITY_MAX_NEW (currently {MAX_NEW})")
        _require_running(survivor, "survivor")
        # stream_tokens wrote CANCEL before returning, so this ADD is read
        # after it and the engine holds the draining slot against reuse.
        replacement = _start(worker, replacement_prompt, MAX_NEW)
        _wait_bounded(
            replacement, replacement.started,
            f"replacement prefill {victim_len}", deadline)
        reuse_s = time.monotonic() - cancelled_at
        _require_running(survivor, "survivor")
        for rec in (survivor, replacement):
            _join_bounded(rec.thread, deadline, "request")
            assert rec.finished.is_set(), "request did not finish"
            if rec.error is not None:
                raise rec.error
    finally:
        _cleanup((survivor, victim, replacement))
    return survivor, victim, replacement, cancel_s, reuse_s


def test_soak_telemetry_records_counts_quantiles_and_exact_ids():
    telemetry = _SoakTelemetry()
    telemetry.record(0.1, 0.2, [11, 12], [21, 22])
    telemetry.record(0.3, 0.4, [13], [23])
    summary = telemetry.summary()
    assert summary["rounds"] == 2
    assert summary["cancels"] == 2
    assert summary["reuses"] == 2
    assert summary["survivors"] == 2
    assert summary["cancel_s"] == {
        "count": 2, "p50": 0.1, "p90": 0.3, "max": 0.3}
    assert summary["reuse_s"] == {
        "count": 2, "p50": 0.2, "p90": 0.4, "max": 0.4}
    assert summary["survivor_ids"] == [(11, 12), (13,)]
    assert summary["replacement_ids"] == [(21, 22), (23,)]
    assert _latency_summary([]) == {
        "count": 0, "p50": None, "p90": None, "max": None}


def test_soak_exact_id_check_rejects_mismatch():
    reference = [31, 32, 33]
    _assert_token_parity("exact", list(reference), reference)
    with pytest.raises(AssertionError, match="mismatch at index 1"):
        _assert_token_parity("negative", [31, 99, 33], reference)


def test_case_deadline_bounds_each_round():
    with pytest.raises(pytest.fail.Exception, match="per-case deadline"):
        _remaining(time.monotonic() - 1.0, "expired case")
    assert _remaining(time.monotonic() + 60.0, "live case") > 0


def test_join_bounded_accepts_finished_thread():
    thread = threading.Thread(target=lambda: None)
    thread.start()
    thread.join()
    _join_bounded(thread, time.monotonic() + 60.0, "finished request")


def test_join_bounded_fails_when_thread_outlives_deadline():
    release = threading.Event()
    thread = threading.Thread(target=release.wait)
    thread.start()
    began = time.monotonic()
    try:
        with pytest.raises(
                pytest.fail.Exception,
                match="did not finish within the per-case deadline"):
            _join_bounded(thread, time.monotonic() + 0.1, "stuck request")
        assert time.monotonic() - began < 5.0
    finally:
        release.set()
        thread.join()


def test_wait_bounded_fails_fast_on_pre_token_error():
    rec = parity._Stream()
    rec.error = RuntimeError("synthetic pre-token failure")
    rec.finished.set()
    began = time.monotonic()
    with pytest.raises(RuntimeError, match="synthetic pre-token failure"):
        _wait_bounded(
            rec, rec.started, "pre-token request", time.monotonic() + 60.0)
    assert time.monotonic() - began < 5.0


def test_join_bounded_accepts_finished_thread_past_deadline():
    thread = threading.Thread(target=lambda: None)
    thread.start()
    thread.join()
    _join_bounded(thread, time.monotonic() - 1.0, "finished request")


def test_wait_bounded_accepts_set_event_past_deadline():
    rec = parity._Stream()
    rec.started.set()
    _wait_bounded(rec, rec.started, "started request", time.monotonic() - 1.0)


def test_wait_bounded_fails_finished_record_past_deadline():
    rec = parity._Stream()
    rec.finished.set()
    with pytest.raises(pytest.fail.Exception, match="per-case deadline"):
        _wait_bounded(rec, rec.started, "never started", time.monotonic() - 1.0)


def _stuck_record():
    release = threading.Event()
    rec = parity._Stream()

    def run():
        release.wait()
        rec.finished.set()

    rec.thread = threading.Thread(target=run)
    rec.thread.start()
    return rec, release


def test_stop_bounded_honors_budget():
    rec, release = _stuck_record()
    began = time.monotonic()
    try:
        assert _stop_bounded(rec, 0.1) is False
        assert time.monotonic() - began < 2.0
    finally:
        release.set()
        rec.thread.join()
    assert _stop_bounded(rec, 0.1) is True


def test_cleanup_reports_failure_without_masking(monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "CLEANUP_TIMEOUT_S", 0.1)
    rec, release = _stuck_record()
    try:
        with pytest.raises(pytest.fail.Exception, match="cleanup left"):
            _cleanup([rec])
        with pytest.raises(RuntimeError, match="original failure"):
            try:
                raise RuntimeError("original failure")
            finally:
                _cleanup([rec])
    finally:
        release.set()
        rec.thread.join()


def test_admission_recovers_after_cancel(monkeypatch):
    _short_timeouts(monkeypatch)
    worker = _fake_worker(
        max_inflight=2, token_stall_timeout_s=2.0, request_timeout_s=0.0)
    worker.proc = _FakeProc(worker)
    recs = []
    try:
        recs = [_start(worker, _prompt(4), MAX_NEW) for _ in range(2)]
        for rec in recs:
            _wait(rec, rec.started, "initial prefill")

        rejected = _start(worker, _prompt(4), MAX_NEW)
        with pytest.raises(RuntimeError, match="overloaded"):
            _wait(rejected, rejected.finished, "third prefill")

        _stop(recs[0])
        assert len(worker._queues) == 1

        replacement = _start(worker, _prompt(4), MAX_NEW)
        recs.append(replacement)
        _wait(replacement, replacement.started, "replacement prefill")
    finally:
        for rec in recs:
            _stop(rec)
    assert not worker._queues


def test_admission_recovers_after_stream_error(monkeypatch):
    _short_timeouts(monkeypatch)
    worker = _fake_worker(
        max_inflight=1, token_stall_timeout_s=2.0, request_timeout_s=0.0)
    worker.proc = _FakeProc(worker, error_prompt=13)
    rec = _start(worker, [13, 13], MAX_NEW)
    with pytest.raises(ValueError, match="synthetic engine failure"):
        _wait(rec, rec.finished, "failing prefill")
    assert not worker._queues

    follow_up = _start(worker, _prompt(4), MAX_NEW)
    try:
        _wait(follow_up, follow_up.started, "follow-up prefill")
    finally:
        _stop(follow_up)
    assert not worker._queues


def test_timeout_releases_admission_slot(monkeypatch):
    _short_timeouts(monkeypatch, 0.5)
    worker = _fake_worker(
        max_inflight=1, token_stall_timeout_s=0.0, request_timeout_s=0.0)
    worker.proc = _FakeProc(worker, silent_prompt=13)
    rec = _start(worker, [13, 13], MAX_NEW)
    try:
        rec.thread.join(parity.TIMEOUT_S * 4)
        assert rec.finished.is_set()
        assert isinstance(rec.error, TimeoutError)
    finally:
        _stop(rec)
    assert not worker._queues

    follow_up = _start(worker, _prompt(4), MAX_NEW)
    try:
        _wait(follow_up, follow_up.started, "follow-up prefill")
    finally:
        _stop(follow_up)
    assert not worker._queues


def test_sustained_cancel_and_reuse_keeps_admission(monkeypatch):
    _short_timeouts(monkeypatch)
    worker = _fake_worker(
        max_inflight=2, token_stall_timeout_s=2.0, request_timeout_s=0.0)
    worker.proc = _FakeProc(worker)
    for round_index in range(10):
        recs = [_start(worker, _prompt(4), MAX_NEW) for _ in range(2)]
        try:
            for rec in recs:
                _wait(rec, rec.started, f"round {round_index} prefill")
        finally:
            for rec in recs:
                _stop(rec)
        assert not worker._queues, f"round {round_index} leaked admission slots"


def test_qwen_qsa_alternating_slot_soak():
    cmd = _engine_cmd()
    engine_worker = _engine_worker_class()
    worker = engine_worker(
        cmd,
        max_inflight=2,
        token_stall_timeout_s=parity.TIMEOUT_S,
        extra_env={"ZAKO_PREFIX_CACHE": "0"},
    )
    telemetry = _SoakTelemetry()
    try:
        reference = {}
        for length in PREFILL_LENS:
            for token_id in (None, REPLACEMENT_TOKEN_ID):
                prompt = _prompt(length, token_id)
                reference[tuple(prompt)] = _isolated(worker, prompt)
        for round_index in range(SOAK_ROUNDS):
            survivor_len = PREFILL_LENS[round_index % 2]
            victim_len = PREFILL_LENS[(round_index + 1) % 2]
            survivor, _, replacement, cancel_s, reuse_s = _timed_round(
                worker, survivor_len, victim_len)
            _assert_token_parity(
                f"round {round_index} survivor {survivor_len}",
                survivor.tokens, reference[tuple(_prompt(survivor_len))])
            _assert_token_parity(
                f"round {round_index} replacement {victim_len}",
                replacement.tokens,
                reference[tuple(_prompt(victim_len, REPLACEMENT_TOKEN_ID))])
            telemetry.record(
                cancel_s, reuse_s, survivor.tokens, replacement.tokens)
            assert not worker._queues, (
                f"round {round_index} leaked admission slots: "
                f"{sorted(worker._queues)}")
    finally:
        worker.stop()
    summary = telemetry.summary()
    assert summary["rounds"] == SOAK_ROUNDS
    assert summary["cancels"] == summary["reuses"] == SOAK_ROUNDS
    assert summary["survivors"] == SOAK_ROUNDS
    print(
        f"Qwen slot soak: rounds={summary['rounds']} "
        f"cancel_s={summary['cancel_s']} reuse_s={summary['reuse_s']}")
