"""SSE client assembly for fragmented Pi reasoning and indexed tool arguments.

Exercises the production streaming client ``scripts/bench_workloads.chat_req``
against a real local HTTP SSE endpoint: fragments are replayed as Pi sends them
(reasoning_content and indexed tool_calls deltas), and one of two concurrent
streams is aborted mid-flight.
"""
from __future__ import annotations

import http.client
import http.server
import json
import sys
import threading
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bench_workloads as bw  # noqa: E402


def _sse(payload: dict) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


def _delta(**delta) -> bytes:
    return _sse({"choices": [{"delta": delta}]})


class _PiStreamHandler(http.server.BaseHTTPRequestHandler):
    aborted = False
    peer_started = threading.Event()

    def log_message(self, format, *args):
        return

    def _open_stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        prompt = body["messages"][-1]["content"]
        self._open_stream()
        if prompt == "abort-me":
            # Wait until the peer is live so both SSE streams overlap, then cut
            # this one without [DONE] or usage.
            type(self).peer_started.wait(timeout=2.0)
            for event in (
                _delta(reasoning_content="half a thought"),
                _delta(tool_calls=[{"index": 0, "function": {"name": "read_file", "arguments": '{"path":"a'}}]),
            ):
                self.wfile.write(event)
                self.wfile.flush()
            type(self).aborted = True
            self.close_connection = True
            return
        type(self).peer_started.set()
        # Fragmented reasoning, interleaved indexed tool arguments in reverse
        # index order, and content split across several events.
        events = [
            _delta(reasoning_content="plan "),
            _delta(tool_calls=[{"index": 2, "function": {"name": "search", "arguments": '{"q":"ru'}}]),
            _delta(reasoning_content="étape "),
            _delta(tool_calls=[{"index": 0, "function": {"name": "read_file", "arguments": '{"path":'}}]),
            _delta(tool_calls=[{"index": 2, "function": {"arguments": 'st","limit":'}}]),
            _delta(reasoning_content="✓ "),
            _delta(tool_calls=[{"index": 0, "function": {"arguments": '"a.py"}'}}]),
            _delta(tool_calls=[{"index": 2, "function": {"arguments": "3}"}}]),
            _delta(content="fi"),
            _delta(content="nal"),
            _sse({"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 7}}),
            b"data: [DONE]\n\n",
        ]
        for event in events:
            self.wfile.write(event)
            self.wfile.flush()


@pytest.fixture()
def pi_server():
    _PiStreamHandler.peer_started = threading.Event()
    _PiStreamHandler.aborted = False
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _PiStreamHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_fragmented_reasoning_and_indexed_tool_arguments_survive(pi_server):
    out = bw.chat_req(pi_server, [{"role": "user", "content": "pi"}], max_tokens=64)

    assert out["reasoning"] == "plan étape ✓ "
    assert out["text"] == "final"
    assert out["reasoning"] != out["text"]
    calls = out["tool_calls"]
    assert [c["name"] for c in calls] == ["read_file", "search"]
    assert calls[0]["arguments"] == '{"path":"a.py"}'
    assert calls[1]["arguments"] == '{"q":"rust","limit":3}'
    # Arguments must still be one complete JSON object per index, not merged.
    assert json.loads(calls[0]["arguments"]) == {"path": "a.py"}
    assert json.loads(calls[1]["arguments"]) == {"q": "rust", "limit": 3}
    assert out["completion_tokens"] == 7


def test_abort_one_stream_leaves_peer_complete(pi_server):
    results: dict[str, object] = {}

    def run(name: str) -> None:
        try:
            results[name] = bw.chat_req(pi_server, [{"role": "user", "content": name}], max_tokens=64)
        except Exception as exc:  # aborted stream must surface, not return partial data
            results[name] = exc

    peer = threading.Thread(target=run, args=("peer",))
    aborted = threading.Thread(target=run, args=("abort-me",))
    peer.start()
    aborted.start()
    peer.join(timeout=10)
    aborted.join(timeout=10)

    assert _PiStreamHandler.aborted
    assert isinstance(results["abort-me"], (RuntimeError, http.client.HTTPException, OSError))
    assert not isinstance(results["peer"], BaseException)
    assert results["peer"]["reasoning"] == "plan étape ✓ "
    assert results["peer"]["text"] == "final"
    assert [(c["name"], c["arguments"]) for c in results["peer"]["tool_calls"]] == [
        ("read_file", '{"path":"a.py"}'),
        ("search", '{"q":"rust","limit":3}'),
    ]
