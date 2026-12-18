"""Tests for batch-mode CANCEL {rid} propagation in EngineWorker."""
import os
import queue
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engines/zako/tools"))
from zako_serving.native import EngineWorker


class _FakeProc:
    def __init__(self, on_write=None, fail_on_cancel=None):
        self._on_write = on_write
        self._fail_on_cancel = fail_on_cancel
        self.writes = []
        self.flushes = 0
        self.stdin = self
        self.stdout = None

    def poll(self):
        return None

    def write(self, data: str):
        self.writes.append(data)
        if data.startswith("CANCEL ") and self._fail_on_cancel is not None:
            raise self._fail_on_cancel
        if self._on_write is not None:
            self._on_write(data)

    def flush(self):
        self.flushes += 1


def _make_batch_worker(**kwargs) -> EngineWorker:
    return EngineWorker(
        ["zako-core", "--serve-batch", "--max-slots", "2"],
        auto_start=False,
        **kwargs,
    )


def test_batch_reader_ignores_cancelled_request_after_detach():
    worker = _make_batch_worker()
    proc = _FakeProc()
    worker.proc = proc
    peer = queue.Queue()
    worker._queues["peer"] = peer
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb") as proc.stdout, os.fdopen(write_fd, "w") as writer:
        writer.write("DONE gone 0 0.0 0.0 1.0 cached_tokens=0 cancelled=1\n"
                     "TOK peer 42\nDONE peer 1 1.0 0.0 cached_tokens=0\n")
        writer.close()
        worker._batch_reader_loop()
    assert peer.get_nowait() == ("tokens", [42])
    event, stats = peer.get_nowait()
    assert event == "done" and stats["completion_tokens"] == 1
    assert peer.empty() and not worker._queues


def test_batch_cancel_event_writes_cancel_rid():
    worker = _make_batch_worker(token_stall_timeout_s=5.0, request_timeout_s=0.0)
    cancel_ev = threading.Event()

    def _on_write(line: str):
        if not line.startswith("ADD "):
            return
        rid = line.split()[1]

        def _feed():
            with worker._q_lock:
                q = worker._queues.get(rid)
            if q is None:
                return
            q.put(("tokens", [10]))
            time.sleep(0.05)
            cancel_ev.set()

        threading.Thread(target=_feed, daemon=True).start()

    proc = _FakeProc(_on_write)
    worker.proc = proc

    events = list(worker.stream_tokens([1, 2, 3], max_new=10, stop_ids=[], cancel_event=cancel_ev))
    assert events == [("tokens", [10])]
    assert len(proc.writes) == 2
    assert proc.writes[0].startswith("ADD ")
    rid = proc.writes[0].split()[1]
    assert proc.writes[1] == f"CANCEL {rid}\n"


def test_batch_generator_exit_writes_cancel_rid():
    worker = _make_batch_worker(token_stall_timeout_s=5.0, request_timeout_s=0.0)

    def _on_write(line: str):
        if not line.startswith("ADD "):
            return
        rid = line.split()[1]
        with worker._q_lock:
            q = worker._queues.get(rid)
        if q is not None:
            q.put(("tokens", [42]))
            q.put(("tokens", [43]))

    proc = _FakeProc(_on_write)
    worker.proc = proc

    gen = worker.stream_tokens([1, 2, 3], max_new=10, stop_ids=[])
    first = next(gen)
    assert first == ("tokens", [42])
    gen.close()  # raises GeneratorExit inside stream_tokens

    assert len(proc.writes) == 2
    rid = proc.writes[0].split()[1]
    assert proc.writes[1] == f"CANCEL {rid}\n"


def test_batch_normal_done_does_not_write_cancel():
    worker = _make_batch_worker(token_stall_timeout_s=5.0, request_timeout_s=0.0)

    def _on_write(line: str):
        if not line.startswith("ADD "):
            return
        rid = line.split()[1]
        with worker._q_lock:
            q = worker._queues.get(rid)
        if q is not None:
            q.put(("tokens", [7]))
            q.put(("done", {"completion_tokens": 1}))

    proc = _FakeProc(_on_write)
    worker.proc = proc

    events = list(worker.stream_tokens([1, 2, 3], max_new=5, stop_ids=[]))
    assert events == [("tokens", [7]), ("done", {"completion_tokens": 1})]
    assert len(proc.writes) == 1
    assert proc.writes[0].startswith("ADD ")
    assert not any(w.startswith("CANCEL ") for w in proc.writes)


def test_batch_timeout_writes_cancel_rid_and_ignores_broken_pipe():
    worker = _make_batch_worker(token_stall_timeout_s=0.08, request_timeout_s=0.0)
    proc = _FakeProc(fail_on_cancel=BrokenPipeError("pipe closed"))
    worker.proc = proc

    with pytest.raises(TimeoutError, match="stalled without tokens"):
        list(worker.stream_tokens([1, 2, 3], max_new=5, stop_ids=[]))

    assert len(proc.writes) == 2
    rid = proc.writes[0].split()[1]
    assert proc.writes[1] == f"CANCEL {rid}\n"
