"""Tests for rolling per-token stall timeout vs hard request deadline in EngineWorker."""
import threading
import time
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engines/zako/tools'))
from zako_serving.native import EngineWorker


class _FakeProc:
    def __init__(self, on_write):
        self._on_write = on_write
        self.stdin = self
        self.stdout = None

    def poll(self):
        return None

    def write(self, data: str):
        self._on_write(data)

    def flush(self):
        pass


def test_batch_stream_survives_longer_than_stall_window_while_tokens_flow():
    worker = EngineWorker(
        ["zako-core", "--serve-batch", "--max-slots", "2"],
        auto_start=False,
        token_stall_timeout_s=0.18,
        request_timeout_s=0.0,
    )

    def _on_write(line: str):
        rid = line.split()[1]
        def _feed():
            with worker._q_lock:
                q = worker._queues[rid]
            # Total ~0.35s (> 0.18s stall window), but each gap is 0.06s (< 0.18s)
            for tok in range(5):
                time.sleep(0.06)
                q.put(("tokens", [tok]))
            time.sleep(0.05)
            q.put(("done", {"gen": 5, "pf_tps": 100.0, "dec_tps": 50.0, "avg_accept": 1.0}))
        threading.Thread(target=_feed, daemon=True).start()

    worker.proc = _FakeProc(_on_write)
    events = list(worker.stream_tokens([1, 2, 3], max_new=5, stop_ids=[]))
    toks = [p[0] for ev, p in events if ev == "tokens"]
    assert toks == [0, 1, 2, 3, 4]


def test_batch_stream_raises_on_true_token_stall():
    worker = EngineWorker(
        ["zako-core", "--serve-batch", "--max-slots", "2"],
        auto_start=False,
        token_stall_timeout_s=0.12,
        request_timeout_s=0.0,
    )
    worker.proc = _FakeProc(lambda _line: None)
    with pytest.raises(TimeoutError, match="stalled without tokens"):
        list(worker.stream_tokens([1, 2, 3], max_new=5, stop_ids=[]))


def test_batch_stream_respects_explicit_hard_timeout():
    worker = EngineWorker(
        ["zako-core", "--serve-batch", "--max-slots", "2"],
        auto_start=False,
        token_stall_timeout_s=5.0,
        request_timeout_s=0.0,
    )

    def _on_write(line: str):
        rid = line.split()[1]
        def _feed():
            with worker._q_lock:
                q = worker._queues.get(rid)
            if q is None:
                return
            for tok in range(20):
                time.sleep(0.04)
                q.put(("tokens", [tok]))
        threading.Thread(target=_feed, daemon=True).start()

    worker.proc = _FakeProc(_on_write)
    with pytest.raises(TimeoutError, match="exceeded deadline"):
        list(worker.stream_tokens([1, 2, 3], max_new=20, stop_ids=[], timeout_s=0.14))
