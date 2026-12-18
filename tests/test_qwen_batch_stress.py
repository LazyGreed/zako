"""Sustained cancel/reuse and admission-recovery stress for Qwen QSA slots.

Reuses the helpers and opt-in fixture from ``test_qwen_slot_parity.py``::

    ZAKO_QWEN_SLOT_PARITY_CMD='./engines/zako/zako-core --model ... \
        --serve-batch --max-slots 2 --max-seq 4096' \
        pytest tests/test_qwen_batch_stress.py

The real-engine test is skipped without that command. The offline tests drive
``EngineWorker`` admission bookkeeping with a fake batch stdin, so they run
without weights, GPU, or a provider.
"""
from __future__ import annotations

import os
import queue
import threading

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
    _round,
    _start,
    _stop,
    _wait,
)

STRESS_ROUNDS = max(1, int(os.environ.get("ZAKO_QWEN_STRESS_ROUNDS", "2")))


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


def test_qwen_qsa_sustained_cancel_reuse_and_admission():
    cmd = _engine_cmd()
    engine_worker = _engine_worker_class()
    worker = engine_worker(
        cmd,
        max_inflight=2,
        token_stall_timeout_s=parity.TIMEOUT_S,
        extra_env={"ZAKO_PREFIX_CACHE": "0"},
    )
    try:
        reference = {}
        for length in PREFILL_LENS:
            for token_id in (None, REPLACEMENT_TOKEN_ID):
                prompt = _prompt(length, token_id)
                reference[tuple(prompt)] = _isolated(worker, prompt)
        for round_index in range(STRESS_ROUNDS):
            survivor_len = PREFILL_LENS[round_index % 2]
            victim_len = PREFILL_LENS[(round_index + 1) % 2]
            survivor, _, replacement = _round(worker, survivor_len, victim_len)
            _assert_token_parity(
                f"round {round_index} survivor {survivor_len}",
                survivor.tokens, reference[tuple(_prompt(survivor_len))])
            _assert_token_parity(
                f"round {round_index} replacement {victim_len}",
                replacement.tokens,
                reference[tuple(_prompt(victim_len, REPLACEMENT_TOKEN_ID))])
            assert not worker._queues, (
                f"round {round_index} leaked admission slots: "
                f"{sorted(worker._queues)}")
    finally:
        worker.stop()
