"""SSE client assembly for fragmented Pi reasoning and indexed tool arguments.

Exercises the production streaming client ``scripts/bench_workloads.chat_req``
against a real local HTTP SSE endpoint: fragments are replayed as Pi sends them
(reasoning_content and indexed tool_calls deltas), tool arguments are split
across HTTP chunk boundaries and multibyte UTF-8 sequences, malformed/truncated
streams are surfaced, and one of two concurrent streams is aborted mid-flight.
"""
from __future__ import annotations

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


def _usage(prompt: int = 11, completion: int = 7) -> bytes:
    return _sse({"choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": completion}})


DONE = b"data: [DONE]\n\n"


def _split_after_multibyte_prefix(data: bytes) -> tuple[bytes, bytes]:
    """Split so the first fragment ends inside a multibyte UTF-8 sequence."""
    for i, byte in enumerate(data):
        if byte >= 0xC0:
            return data[: i + 1], data[i + 1 :]
    raise AssertionError("fixture payload contains no multibyte character")


class _PiStreamHandler(http.server.BaseHTTPRequestHandler):
    aborted = False
    peer_started = threading.Event()
    barrier: threading.Barrier | None = None

    def log_message(self, format, *args):
        return

    def _open_stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

    def _write(self, payload: bytes) -> None:
        self.wfile.write(payload)
        self.wfile.flush()

    def _write_chunk(self, payload: bytes) -> None:
        self.wfile.write(f"{len(payload):x}\r\n".encode() + payload + b"\r\n")
        self.wfile.flush()

    def _finish_chunked(self) -> None:
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        prompt = body["messages"][-1]["content"]
        scenario = getattr(self, "_scenario_" + prompt.replace("-", "_"), self._scenario_pi)
        scenario()

    def _scenario_pi(self):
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
            _usage(),
            DONE,
        ]
        self._open_stream()
        for event in events:
            self._write(event)

    def _scenario_abort_me(self):
        # Wait until the peer is live so both SSE streams overlap, then cut
        # this one without [DONE] or usage.
        type(self).peer_started.wait(timeout=10)
        self._open_stream()
        for event in (
            _delta(reasoning_content="half a thought"),
            _delta(tool_calls=[{"index": 0, "function": {"name": "read_file", "arguments": '{"path":"a'}}]),
        ):
            self._write(event)
        type(self).aborted = True
        self.close_connection = True

    def _scenario_multibyte(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        arguments = '{"path":"déjà/日本語.py","note":"✓"}'
        payload = {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"name": "read_file", "arguments": arguments}},
        ]}}]}
        event = f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
        head, tail = _split_after_multibyte_prefix(event)
        for piece in (head, tail[:7], tail[7:]):
            self._write_chunk(piece)
        self._write_chunk(_usage(3, 2))
        self._write_chunk(DONE)
        self._finish_chunked()

    def _scenario_malformed(self):
        self._open_stream()
        self._write(b"data: {not json}\n\n")

    def _scenario_multiline(self):
        self._open_stream()
        # Legal SSE: one event's data may span several data: lines.
        self._write(b'data: {"choices": [{"delta":\n')
        self._write(b'data: {"content": "joined"}}]}\n\n')
        self._write(_usage())
        self._write(DONE)

    def _scenario_optional_space(self):
        self._open_stream()
        # SSE allows omitting the single space after "data:"; mixed per line.
        self._write(b'data:{"choices": [{"delta":\n')
        self._write(b'data: {"content": "compact"}}]}\n\n')
        self._write(_usage())
        self._write(DONE)

    def _scenario_truncated_line(self):
        self._open_stream()
        self._write(_delta(content="ok"))
        self._write(b'data: {"choices": [{"delta": {"content": "half')

    def _scenario_no_usage(self):
        self._open_stream()
        self._write(_delta(content="done"))
        self._write(DONE)

    def _scenario_keepalive(self):
        self._open_stream()
        for line in (b": keep-alive\n\n", b"event: message\n", b"id: 7\n", b"retry: 100\n\n"):
            self._write(line)
        self._write(_delta(content="hi"))
        self._write(_usage())
        self._write(DONE)

    def _scenario_invalid_utf8(self):
        self._open_stream()
        # Decoded with errors="replace": invalid bytes become U+FFFD silently.
        self._write(b'data: {"choices": [{"delta": {"content": "a\xffb"}}]}\n\n')
        self._write(_usage())
        self._write(DONE)

    def _two_way(self, tag: str):
        self._open_stream()
        for i in range(3):
            self._write(_delta(content=f"{tag}{i}-"))
            type(self).barrier.wait(timeout=10)
        self._write(_usage(1, 3))
        self._write(DONE)

    def _scenario_stream_a(self):
        self._two_way("A")

    def _scenario_stream_b(self):
        self._two_way("B")


@pytest.fixture()
def pi_server():
    _PiStreamHandler.peer_started = threading.Event()
    _PiStreamHandler.aborted = False
    _PiStreamHandler.barrier = threading.Barrier(2)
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
    assert isinstance(results["abort-me"], RuntimeError)
    assert "usage.completion_tokens" in str(results["abort-me"])
    assert not isinstance(results["peer"], BaseException)
    assert results["peer"]["reasoning"] == "plan étape ✓ "
    assert results["peer"]["text"] == "final"
    assert [(c["name"], c["arguments"]) for c in results["peer"]["tool_calls"]] == [
        ("read_file", '{"path":"a.py"}'),
        ("search", '{"q":"rust","limit":3}'),
    ]


def test_multibyte_tool_arguments_split_across_http_chunks(pi_server):
    out = bw.chat_req(pi_server, [{"role": "user", "content": "multibyte"}], max_tokens=16)

    assert out["text"] == ""
    assert len(out["tool_calls"]) == 1
    assert json.loads(out["tool_calls"][0]["arguments"]) == {"path": "déjà/日本語.py", "note": "✓"}
    assert out["completion_tokens"] == 2


def test_two_concurrent_streams_keep_state_separate(pi_server):
    results: dict[str, object] = {}

    def run(name: str) -> None:
        try:
            results[name] = bw.chat_req(pi_server, [{"role": "user", "content": name}], max_tokens=16)
        except Exception as exc:
            results[name] = exc

    threads = [threading.Thread(target=run, args=(name,)) for name in ("stream-a", "stream-b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert results["stream-a"]["text"] == "A0-A1-A2-"
    assert results["stream-b"]["text"] == "B0-B1-B2-"
    assert results["stream-a"]["completion_tokens"] == results["stream-b"]["completion_tokens"] == 3


def test_malformed_data_line_raises_json_decode_error(pi_server):
    with pytest.raises(json.JSONDecodeError):
        bw.chat_req(pi_server, [{"role": "user", "content": "malformed"}], max_tokens=16)


def test_multiline_data_field_is_reassembled(pi_server):
    out = bw.chat_req(pi_server, [{"role": "user", "content": "multiline"}], max_tokens=16)

    assert out["text"] == "joined"


def test_data_field_space_is_optional(pi_server):
    out = bw.chat_req(pi_server, [{"role": "user", "content": "optional-space"}], max_tokens=16)

    assert out["text"] == "compact"


def test_truncated_final_data_line_raises(pi_server):
    with pytest.raises(json.JSONDecodeError):
        bw.chat_req(pi_server, [{"role": "user", "content": "truncated-line"}], max_tokens=16)


def test_missing_usage_raises_even_after_done(pi_server):
    with pytest.raises(RuntimeError, match="usage.completion_tokens"):
        bw.chat_req(pi_server, [{"role": "user", "content": "no-usage"}], max_tokens=16)


def test_keepalive_and_non_data_fields_are_ignored(pi_server):
    out = bw.chat_req(pi_server, [{"role": "user", "content": "keepalive"}], max_tokens=16)

    assert out["text"] == "hi"
    assert out["completion_tokens"] == 7


def test_invalid_utf8_raises_unicode_decode_error(pi_server):
    # Corrupt bytes must surface, not be hidden behind U+FFFD replacement.
    with pytest.raises(UnicodeDecodeError):
        bw.chat_req(pi_server, [{"role": "user", "content": "invalid-utf8"}], max_tokens=16)
