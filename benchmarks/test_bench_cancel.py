#!/usr/bin/env python3
"""Offline fake-transport tests for benchmarks/bench_cancel.py."""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import bench_cancel as bc


def token(text: str = " tok") -> dict:
    return {"choices": [{"index": 0, "delta": {"content": text}}]}


def usage_event(prompt: int = 5, completion: int = 3, cached: int = 1) -> dict:
    return {
        "choices": [],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "prompt_tokens_details": {"cached_tokens": cached},
        },
    }


def done_event() -> dict:
    return {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}


class FakeStream:
    """SSE-like stream whose reads stop when close() is called."""

    def __init__(self, script):
        self.script = list(script)
        self.closed = threading.Event()
        self.close_calls = 0

    def events(self):
        for delay, item in self.script:
            if self.closed.wait(delay):
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    def close(self) -> None:
        self.close_calls += 1
        self.closed.set()


class SequenceTransport:
    """Hands out fake streams in call order: abort, survivor, follow-up."""

    def __init__(self, streams):
        self.streams = list(streams)
        self.calls = []
        self.lock = threading.Lock()

    def __call__(self):
        with self.lock:
            stream = self.streams.pop(0)
            self.calls.append(stream)
            return stream


def run(streams, mode="first-token", before_first_ms=100.0, timeout_s=2.0):
    return bc.run_probe(
        SequenceTransport(streams),
        mode=mode,
        before_first_ms=before_first_ms,
        timeout_s=timeout_s,
        survivor_timeout_s=2.0,
        followup_timeout_s=2.0,
    )


def test_chat_url_normalizes_base_and_v1():
    assert bc.chat_url("http://host:1") == "http://host:1/v1/chat/completions"
    assert bc.chat_url("http://host:1/v1/") == "http://host:1/v1/chat/completions"
    assert bc.chat_url("http://host:1/v1/chat/completions") == "http://host:1/v1/chat/completions"


def test_parse_modes_dedupes_and_rejects_unknown():
    assert bc.parse_modes("before-first,first-token,before-first") == ["before-first", "first-token"]
    with pytest.raises(ValueError):
        bc.parse_modes("nope")


def test_observe_stream_collects_usage_finish_and_latency():
    stream = FakeStream([(0.0, token()), (0.0, usage_event()), (0.0, done_event())])
    obs = bc.observe_stream(lambda: stream, timeout_s=1.0)
    assert obs.completed
    assert not obs.failed
    assert obs.chunks == 1
    assert obs.first_token_ms is not None
    assert obs.prompt_tokens == 5
    assert obs.completion_tokens == 3
    assert obs.cached_tokens == 1
    assert obs.finish_reason == "stop"
    assert obs.reader_stopped is True


def test_first_token_cancel_closes_stream_and_reports_abort():
    abort_stream = FakeStream([(0.0, token("a")), (10.0, token("b"))])
    survivor_stream = FakeStream([(0.0, token("s")), (0.0, done_event())])
    followup_stream = FakeStream([(0.0, token("f")), (0.0, usage_event()), (0.0, done_event())])
    transport = SequenceTransport([abort_stream, survivor_stream, followup_stream])
    result = bc.run_probe(
        transport,
        mode="first-token",
        before_first_ms=100.0,
        timeout_s=2.0,
        survivor_timeout_s=2.0,
        followup_timeout_s=2.0,
    )
    assert transport.calls == [abort_stream, survivor_stream, followup_stream]
    assert result["abort"]["cancel_reason"] == "first_token"
    assert result["abort"]["aborted"] is True
    assert result["abort"]["first_token_ms"] is not None
    assert result["abort"]["abort_ms"] is not None
    assert result["abort"]["reader_stopped"] is True
    assert result["abort_exercised"] is True
    assert abort_stream.close_calls == 1
    assert result["survivor"]["completed"] is True
    assert result["followup"]["completed"] is True
    assert result["followup"]["usage"]["completion_tokens"] == 3
    assert result["observable_recovery"]["recovered"] is True
    assert result["internal_release"] == {
        "observed": False,
        "status": "NOT OBSERVED",
        "note": "Closing the client stream does not observe worker/engine lease release.",
    }


def test_before_first_deadline_cancels_without_a_token():
    abort_stream = FakeStream([(10.0, token("late"))])
    survivor_stream = FakeStream([(0.0, done_event())])
    followup_stream = FakeStream([(0.0, done_event())])
    result = run(
        [abort_stream, survivor_stream, followup_stream],
        mode="before-first",
        before_first_ms=20.0,
    )
    assert result["abort"]["cancel_reason"] == "deadline"
    assert result["abort"]["aborted"] is True
    assert result["abort"]["first_token_ms"] is None
    assert result["abort"]["chunks"] == 0
    assert result["abort"]["abort_ms"] < 1000.0
    assert result["abort"]["reader_stopped"] is True
    assert abort_stream.close_calls == 1
    assert result["abort_exercised"] is True
    assert result["observable_recovery"]["recovered"] is True


def test_before_first_negative_token_arrives_first_is_not_claimed_as_abort():
    abort_stream = FakeStream([(0.0, token("early")), (0.0, done_event())])
    survivor_stream = FakeStream([(0.0, done_event())])
    followup_stream = FakeStream([(0.0, done_event())])
    result = run(
        [abort_stream, survivor_stream, followup_stream],
        mode="before-first",
        before_first_ms=1000.0,
    )
    assert result["abort"]["completed"] is True
    assert result["abort"]["cancel_reason"] is None
    assert result["abort"]["first_token_ms"] is not None
    assert result["abort"]["aborted"] is False
    assert result["abort_exercised"] is False


def test_followup_failure_is_not_reported_as_recovery():
    abort_stream = FakeStream([(0.0, token("a")), (10.0, token("b"))])
    survivor_stream = FakeStream([(0.0, done_event())])
    followup_stream = FakeStream([(0.0, OSError("follow-up boom"))])
    result = run([abort_stream, survivor_stream, followup_stream])
    assert result["followup"]["completed"] is False
    assert "OSError" in result["followup"]["error"]
    assert result["observable_recovery"]["followup_completed"] is False
    assert result["observable_recovery"]["recovered"] is False
    assert result["internal_release"]["status"] == "NOT OBSERVED"


def test_survivor_failure_is_not_reported_as_recovery():
    abort_stream = FakeStream([(0.0, token("a")), (10.0, token("b"))])
    survivor_stream = FakeStream([(0.0, OSError("survivor boom"))])
    followup_stream = FakeStream([(0.0, done_event())])
    result = run([abort_stream, survivor_stream, followup_stream])
    assert result["survivor"]["completed"] is False
    assert "OSError" in result["survivor"]["error"]
    assert result["observable_recovery"]["survivor_completed"] is False
    assert result["observable_recovery"]["recovered"] is False


def test_timeout_is_reported_as_failure_not_abort():
    abort_stream = FakeStream([(10.0, token("never"))])
    survivor_stream = FakeStream([(0.0, done_event())])
    followup_stream = FakeStream([(0.0, done_event())])
    result = run(
        [abort_stream, survivor_stream, followup_stream],
        timeout_s=0.02,
    )
    assert result["abort"]["cancel_reason"] == "timeout"
    assert result["abort"]["aborted"] is False
    assert result["abort"]["failed"] is True
    assert "TimeoutError" in result["abort"]["error"]
    assert result["abort"]["reader_stopped"] is True


def test_reader_error_is_recorded():
    abort_stream = FakeStream([(0.0, ValueError("bad stream"))])
    survivor_stream = FakeStream([(0.0, done_event())])
    followup_stream = FakeStream([(0.0, done_event())])
    result = run([abort_stream, survivor_stream, followup_stream])
    assert result["abort"]["completed"] is False
    assert result["abort"]["failed"] is True
    assert "ValueError" in result["abort"]["error"]


def test_open_failure_is_recorded_without_crashing():
    def broken():
        raise ConnectionError("endpoint down")

    result = bc.run_probe(
        broken,
        mode="first-token",
        before_first_ms=100.0,
        timeout_s=0.1,
        survivor_timeout_s=0.1,
        followup_timeout_s=0.1,
    )
    assert result["abort"]["failed"] is True
    assert "ConnectionError" in result["abort"]["error"]
    assert result["survivor"]["completed"] is False
    assert result["followup"]["completed"] is False
    assert result["observable_recovery"]["recovered"] is False


def test_compare_endpoints_only_reports_observed_pair_metrics():
    endpoints = [
        {
            "name": "gateway",
            "runs": [
                {
                    "mode": "first-token",
                    "abort": {"abort_ms": 12.0},
                    "survivor": {"stop_ms": 40.0},
                    "followup": {
                        "first_token_ms": 8.0,
                        "stop_ms": 20.0,
                        "usage": {"completion_tokens": 4},
                    },
                }
            ],
        },
        {
            "name": "direct",
            "runs": [
                {
                    "mode": "first-token",
                    "abort": {"abort_ms": 10.0},
                    "survivor": {"stop_ms": 50.0},
                    "followup": {
                        "first_token_ms": 6.0,
                        "stop_ms": 18.0,
                        "usage": {"completion_tokens": 4},
                    },
                }
            ],
        },
    ]
    rows = {row["metric"]: row for row in bc.compare_endpoints(endpoints)}
    assert rows["abort_ms"]["gateway_minus_direct"] == 2.0
    assert rows["survivor_total_ms"]["gateway_minus_direct"] == -10.0
    assert rows["followup_ttft_ms"]["gateway_minus_direct"] == 2.0
    assert rows["followup_completion_tokens"]["gateway_minus_direct"] == 0.0
