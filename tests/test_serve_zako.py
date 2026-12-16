import http.client
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engines" / "zako" / "tools"))
import serve_zako as srv
from zako_serving import configuration as serving_configuration


class FakeTokenizer:
    """Deterministic minimal tokenizer for HTTP/SSE integration tests."""

    SPECIALS = {
        "<|im_end|>": srv.STOP_TOKEN_IM_END,
        "<|endoftext|>": srv.STOP_TOKEN_EOS,
        "<think>": srv.TOK_THINK_START,
        "</think>": srv.TOK_THINK_END,
        "<tool_call>": srv.TOK_TOOL_CALL_START,
        "</tool_call>": srv.TOK_TOOL_CALL_END,
    }
    ID_TO_STR = {
        10: "Hello",
        11: " ",
        12: "world",
        13: "!",
        14: "ST",
        15: "OP",
        16: "AFTER",
        17: "CUT",
        18: "REQ1",
        19: "REQ2",
        20: "A",
        21: "B",
        22: "C",
    }

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        return self.SPECIALS.get(tok_str, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if not text:
            return []
        # 1 token per word (plus deterministic marker for specific words)
        words = text.split()
        out: List[int] = []
        for w in words:
            if w == "REQ1":
                out.append(18)
            elif w == "REQ2":
                out.append(19)
            elif w == "STOPTEST":
                out.append(14)
            elif w == "SLOW":
                out.append(20)
            else:
                out.append(100 + (sum(ord(c) for c in w) % 50))
        return out

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        parts: List[str] = []
        for tid in ids:
            if tid in self.ID_TO_STR:
                parts.append(self.ID_TO_STR[tid])
            elif not skip_special_tokens:
                parts.append(f"<{tid}>")
        return "".join(parts)

    def apply_chat_template(self, messages: List[Dict[str, Any]], **kwargs: Any) -> List[int]:
        ids: List[int] = [1]
        for m in messages:
            content = m.get("content") or ""
            ids.extend(self.encode(str(content)))
        return ids


MOCK_ENGINE_SCRIPT = r"""
import os, sys, time

log_path = os.environ.get("MOCK_GEN_LOG")
startup_delay = float(os.environ.get("MOCK_STARTUP_DELAY", "0.0"))
slow_delay = float(os.environ.get("MOCK_SLOW_DELAY", "0.0"))
token_delay = float(os.environ.get("MOCK_TOKEN_DELAY", "0.0"))
if startup_delay > 0:
    time.sleep(startup_delay)
print("READY", flush=True)

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line == "QUIT":
        break
    if line.startswith("ADD "):
        parts = line.split()
        rid = parts[1]
        max_new = int(parts[2])
        if slow_delay > 0:
            time.sleep(slow_delay)
        seq = [10, 11, 12, 13][:max_new]
        for tid in seq:
            print(f"TOK {rid} {tid}", flush=True)
            if token_delay > 0:
                time.sleep(token_delay)
        print(f"DONE {rid} {len(seq)} 500.0 100.0 1.00", flush=True)
        continue
    if line.startswith("GEN "):
        if log_path:
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(line + "\n")
        parts = line.split()
        max_new = int(parts[2])
        prompt_ids = [int(x) for x in parts[4].split(",") if x]
        if slow_delay > 0:
            time.sleep(slow_delay)
        if 14 in prompt_ids:
            # Multi-token stop sequence test: "Hello ST OP AFTER"
            seq = [10, 11, 14, 15, 16]
        elif 18 in prompt_ids:
            seq = [18, 11, 17, 11, 12]
        elif 19 in prompt_ids:
            seq = [19, 11, 17, 11, 13]
        elif 20 in prompt_ids:
            # Long slow stream for disconnect testing
            seq = [20] * 16
        else:
            seq = [10, 11, 12, 13]
        emitted = seq[:max_new]
        for tid in emitted:
            print(f"T {tid}", flush=True)
            if token_delay > 0:
                time.sleep(token_delay)
        print(f"DONE {len(emitted)} 500.0 100.0 1.00", flush=True)
"""


def _start_test_server(
    *,
    max_queue: int = 8,
    max_seq: Optional[int] = 64,
    context_safety_margin: int = 4,
    slow_delay: float = 0.0,
    token_delay: float = 0.0,
    startup_delay: float = 0.0,
    log_path: Optional[str] = None,
    sampling_preset: str = "qwen4",
    idle_timeout_sec: float = 0.0,
    lazy_load: bool = False,
    batch_mode: bool = False,
    access_controller=None,
) -> Tuple[srv.ZakoHTTPServer, srv.ServerContext, threading.Thread, int]:
    env_prefix = []
    if startup_delay > 0:
        env_prefix.append(f"os.environ['MOCK_STARTUP_DELAY']={str(startup_delay)!r}")
    if slow_delay > 0:
        env_prefix.append(f"os.environ['MOCK_SLOW_DELAY']={str(slow_delay)!r}")
    if token_delay > 0:
        env_prefix.append(f"os.environ['MOCK_TOKEN_DELAY']={str(token_delay)!r}")
    if log_path:
        env_prefix.append(f"os.environ['MOCK_GEN_LOG']={log_path!r}")
    script = "import os\n" + "\n".join(env_prefix) + "\n" + MOCK_ENGINE_SCRIPT
    cmd = [sys.executable, "-u", "-c", script]
    if batch_mode:
        cmd.append("--serve-batch")
    worker = srv.EngineWorker(
        cmd,
        default_mode="nospec",
        startup_timeout_s=5.0,
        request_timeout_s=15.0,
        auto_start=not lazy_load,
    )
    ctx = srv.ServerContext(
        worker=worker,
        tokenizer=FakeTokenizer(),
        model_id="zako-test-model",
        default_reasoning_effort="off",
        default_max_tokens=32,
        backend_desc="mock-zako (sm_86)",
        sampling_preset=sampling_preset,
        max_queue=max_queue,
        max_seq=max_seq,
        context_safety_margin=context_safety_margin,
        idle_timeout_sec=idle_timeout_sec,
        lazy_load=lazy_load,
    )
    httpd = srv.ZakoHTTPServer(("127.0.0.1", 0), srv.make_handler(ctx, access_controller=access_controller))
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, ctx, t, port


def _stop_test_server(httpd: srv.ZakoHTTPServer, ctx: srv.ServerContext, t: threading.Thread) -> None:
    ctx.begin_shutdown()
    httpd.shutdown()
    httpd.server_close()
    ctx.worker.stop()
    t.join(timeout=3.0)


def _http_json(
    port: int,
    method: str,
    path: str,
    body: Optional[Any] = None,
    raw_body: Optional[bytes] = None,
) -> Tuple[int, Dict[str, str], Dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
    try:
        headers: Dict[str, str] = {}
        payload: Optional[bytes] = None
        if raw_body is not None:
            payload = raw_body
            headers["Content-Type"] = "application/json"
        elif body is not None:
            payload = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        data = resp.read().decode("utf-8")
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, json.loads(data)
    finally:
        conn.close()


class TestServeZakoProduction(unittest.TestCase):
    def test_health_and_models_endpoints(self):
        httpd, ctx, t, port = _start_test_server(max_queue=4, max_seq=128)
        try:
            code, _, health = _http_json(port, "GET", "/health")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")
            self.assertTrue(health["ready"])
            self.assertEqual(health["backend_status"], "ready")
            self.assertEqual(health["active_requests"], 0)
            self.assertEqual(health["queued_requests"], 0)
            self.assertEqual(health["requests_active"], 0)
            self.assertEqual(health["queue_depth"], 0)
            self.assertEqual(health["requests_total"], 0)
            self.assertEqual(health["requests_cancelled"], 0)
            self.assertEqual(health["engine_restarts"], 0)
            self.assertIsInstance(health["rss_mib"], (int, float))
            self.assertGreater(health["rss_mib"], 0.0)
            self.assertEqual(health["max_queue"], 4)
            self.assertEqual(health["max_seq"], 128)
            self.assertEqual(health["model"], "zako-test-model")

            code_m, _, models = _http_json(port, "GET", "/v1/models")
            self.assertEqual(code_m, 200)
            self.assertEqual(models["object"], "list")
            self.assertEqual(len(models["data"]), 1)
            self.assertEqual(models["data"][0]["id"], "zako-test-model")
            self.assertEqual(models["data"][0]["object"], "model")

            # Stop worker -> /health reports 503 unavailable
            ctx.worker.stop()
            code_down, _, health_down = _http_json(port, "GET", "/health")
            self.assertEqual(code_down, 503)
            self.assertFalse(health_down["ready"])
            self.assertEqual(health_down["backend_status"], "stopped")
        finally:
            _stop_test_server(httpd, ctx, t)

    def test_non_streaming_max_completion_tokens_and_stop(self):
        httpd, ctx, t, port = _start_test_server()
        try:
            # max_completion_tokens alias limits output to 2 tokens ("Hello ")
            code, _, resp = _http_json(port, "POST", "/v1/chat/completions", {
                "model": "zako-test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "max_completion_tokens": 2,
                "temperature": 0.0,
            })
            self.assertEqual(code, 200)
            self.assertEqual(resp["choices"][0]["message"]["content"], "Hello ")
            self.assertEqual(resp["choices"][0]["finish_reason"], "length")
            self.assertEqual(resp["usage"]["completion_tokens"], 2)
            self.assertEqual(
                resp["usage"]["total_tokens"],
                resp["usage"]["prompt_tokens"] + resp["usage"]["completion_tokens"],
            )

            # String stop sequence
            code2, _, resp2 = _http_json(port, "POST", "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "stop": "world",
                "temperature": 0.0,
            })
            self.assertEqual(code2, 200)
            self.assertEqual(resp2["choices"][0]["message"]["content"], "Hello ")
            self.assertEqual(resp2["choices"][0]["finish_reason"], "stop")

            # List stop sequence (earliest match wins)
            code3, _, resp3 = _http_json(port, "POST", "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "STOPTEST"}],
                "stop": ["AFTER", "STOP"],
                "temperature": 0.0,
            })
            self.assertEqual(code3, 200)
            self.assertEqual(resp3["choices"][0]["message"]["content"], "Hello ")
            self.assertEqual(resp3["choices"][0]["finish_reason"], "stop")
        finally:
            _stop_test_server(httpd, ctx, t)

    def test_streaming_sse_include_usage_and_multitoken_stop(self):
        httpd, ctx, t, port = _start_test_server()
        try:
            # 1. Standard stream with stream_options.include_usage=True
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
            body = json.dumps({
                "model": "zako-test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "stream_options": {"include_usage": True},
                "temperature": 0.0,
            }).encode("utf-8")
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            raw = resp.read().decode("utf-8")
            conn.close()

            data_lines = [ln[6:] for ln in raw.splitlines() if ln.startswith("data: ")]
            self.assertGreaterEqual(len(data_lines), 4)
            self.assertEqual(data_lines[-1], "[DONE]")
            events = [json.loads(x) for x in data_lines[:-1]]

            content_joined = "".join(
                c["delta"].get("content", "")
                for ev in events
                for c in ev.get("choices", [])
            )
            self.assertEqual(content_joined, "Hello world!")

            # Second-to-last event has finish_reason; last JSON event is usage chunk with choices=[]
            self.assertEqual(events[-2]["choices"][0]["finish_reason"], "stop")
            self.assertEqual(events[-1]["choices"], [])
            self.assertIn("usage", events[-1])
            self.assertEqual(events[-1]["usage"]["completion_tokens"], 4)
            self.assertEqual(
                events[-1]["usage"]["total_tokens"],
                events[-1]["usage"]["prompt_tokens"] + 4,
            )

            # 2. Multi-token stop sequence ("ST" + "OP") must NOT leak "ST"
            conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
            body2 = json.dumps({
                "messages": [{"role": "user", "content": "STOPTEST"}],
                "stream": True,
                "stop": ["STOP"],
                "temperature": 0.0,
            }).encode("utf-8")
            conn2.request("POST", "/v1/chat/completions", body=body2, headers={"Content-Type": "application/json"})
            resp2 = conn2.getresponse()
            raw2 = resp2.read().decode("utf-8")
            conn2.close()
            data_lines2 = [ln[6:] for ln in raw2.splitlines() if ln.startswith("data: ")]
            self.assertEqual(data_lines2[-1], "[DONE]")
            events2 = [json.loads(x) for x in data_lines2[:-1]]
            content2 = "".join(
                c["delta"].get("content", "")
                for ev in events2
                for c in ev.get("choices", [])
            )
            self.assertEqual(content2, "Hello ")
            self.assertEqual(events2[-1]["choices"][0]["finish_reason"], "stop")
        finally:
            _stop_test_server(httpd, ctx, t)

    def test_400_error_envelope_for_bad_and_oversized_inputs(self):
        httpd, ctx, t, port = _start_test_server(max_seq=16, context_safety_margin=4)
        try:
            # Malformed JSON
            code, _, err = _http_json(port, "POST", "/v1/chat/completions", raw_body=b"{not-json")
            self.assertEqual(code, 400)
            self.assertEqual(err["error"]["type"], "invalid_request_error")
            self.assertEqual(err["error"]["code"], "invalid_json")
            self.assertTrue(err["error"]["message"])

            # Non-object JSON
            code, _, err = _http_json(port, "POST", "/v1/chat/completions", raw_body=b"[1, 2, 3]")
            self.assertEqual(code, 400)
            self.assertEqual(err["error"]["code"], "invalid_json")

            # Missing messages
            code, _, err = _http_json(port, "POST", "/v1/chat/completions", {"model": "zako-test-model"})
            self.assertEqual(code, 400)
            self.assertEqual(err["error"]["code"], "invalid_messages")

            # Invalid max_tokens
            code, _, err = _http_json(port, "POST", "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": -5,
            })
            self.assertEqual(code, 400)
            self.assertEqual(err["error"]["code"], "invalid_max_tokens")

            # Invalid sampling
            code, _, err = _http_json(port, "POST", "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "top_p": 1.5,
            })
            self.assertEqual(code, 400)
            self.assertEqual(err["error"]["code"], "invalid_sampling")

            # Oversized prompt (> max_seq - margin = 12) for both non-stream and stream
            big_prompt = " ".join(f"w{i}" for i in range(15))
            for is_stream in (False, True):
                code, _, err = _http_json(port, "POST", "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": big_prompt}],
                    "stream": is_stream,
                })
                self.assertEqual(code, 400)
                self.assertEqual(err["error"]["type"], "invalid_request_error")
                self.assertEqual(err["error"]["code"], "context_length_exceeded")
        finally:
            _stop_test_server(httpd, ctx, t)

    def test_backpressure_429_when_queue_saturated(self):
        httpd, ctx, t, port = _start_test_server(max_queue=1, slow_delay=0.35)
        try:
            results: Dict[str, Tuple[int, Dict[str, str], Dict[str, Any]]] = {}

            def run_req(name: str) -> None:
                results[name] = _http_json(port, "POST", "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "hi"}],
                    "temperature": 0.0,
                })

            t1 = threading.Thread(target=run_req, args=("r1",))
            t2 = threading.Thread(target=run_req, args=("r2",))
            t1.start()
            time.sleep(0.05)  # r1 is active
            t2.start()
            time.sleep(0.05)  # r2 is queued (queue full: 1/1)

            # Check /health shows active=1, queued=1
            h_code, _, health = _http_json(port, "GET", "/health")
            self.assertEqual(h_code, 200)
            self.assertEqual(health["active_requests"], 1)
            self.assertEqual(health["queued_requests"], 1)

            # 3rd request must be rejected immediately with 429
            t0 = time.monotonic()
            c3, h3, b3 = _http_json(port, "POST", "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.0,
            })
            dt3 = time.monotonic() - t0
            self.assertEqual(c3, 429)
            self.assertLess(dt3, 0.25)
            self.assertEqual(h3.get("retry-after"), "1")
            self.assertEqual(b3["error"]["type"], "rate_limit_error")
            self.assertEqual(b3["error"]["code"], "server_overloaded")

            t1.join(timeout=5.0)
            t2.join(timeout=5.0)
            self.assertEqual(results["r1"][0], 200)
            self.assertEqual(results["r2"][0], 200)

            # Queue drained back to 0
            _, _, health_after = _http_json(port, "GET", "/health")
            self.assertEqual(health_after["active_requests"], 0)
            self.assertEqual(health_after["queued_requests"], 0)
        finally:
            _stop_test_server(httpd, ctx, t)

    def test_client_disconnect_mid_stream_does_not_desync_or_wedge(self):
        httpd, ctx, t, port = _start_test_server(token_delay=0.02)
        try:
            # Open raw TCP socket, start streaming slow 16-token response, read first chunk, hard-close socket
            s = socket.create_connection(("127.0.0.1", port), timeout=5.0)
            payload = json.dumps({
                "messages": [{"role": "user", "content": "SLOW"}],
                "stream": True,
                "temperature": 0.0,
            }).encode("utf-8")
            req = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(payload)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("utf-8") + payload
            s.sendall(req)
            chunk = s.recv(4096)
            self.assertIn(b"200 OK", chunk)
            s.close()

            # Immediately issue a clean follow-up request: must NOT get any "A" tokens from SLOW turn!
            code, _, resp = _http_json(port, "POST", "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.0,
            })
            self.assertEqual(code, 200)
            self.assertEqual(resp["choices"][0]["message"]["content"], "Hello world!")
            self.assertTrue(ctx.worker.is_ready())

            _, _, health = _http_json(port, "GET", "/health")
            self.assertEqual(health["active_requests"], 0)
            self.assertEqual(health["queued_requests"], 0)
            self.assertEqual(health["requests_active"], 0)
            self.assertEqual(health["queue_depth"], 0)
            self.assertGreaterEqual(health["requests_cancelled"], 1)
            self.assertGreaterEqual(health["requests_total"], 2)
            self.assertGreater(health["rss_mib"], 0.0)
        finally:
            _stop_test_server(httpd, ctx, t)

    def test_rapid_multi_request_soak_mixed_cancels_and_completions(self):
        httpd, ctx, t, port = _start_test_server(token_delay=0.008, max_queue=32)
        try:
            total_ops = 20
            expected_cancels = 0
            completed_ok = 0

            def _do_cancel() -> None:
                s = socket.create_connection(("127.0.0.1", port), timeout=5.0)
                try:
                    payload = json.dumps({
                        "messages": [{"role": "user", "content": "SLOW"}],
                        "stream": True,
                        "temperature": 0.0,
                    }).encode("utf-8")
                    req = (
                        f"POST /v1/chat/completions HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{port}\r\n"
                        f"Content-Type: application/json\r\n"
                        f"Content-Length: {len(payload)}\r\n"
                        f"Connection: close\r\n\r\n"
                    ).encode("utf-8") + payload
                    s.sendall(req)
                    chunk = s.recv(4096)
                    self.assertIn(b"200 OK", chunk)
                finally:
                    s.close()

            def _do_complete() -> int:
                code, _, resp = _http_json(port, "POST", "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "hi"}],
                    "temperature": 0.0,
                })
                self.assertEqual(code, 200)
                self.assertEqual(resp["choices"][0]["message"]["content"], "Hello world!")
                return code

            # 12 sequential mixed ops (every 3rd is a mid-stream cancel) + 8 concurrent completions
            for i in range(12):
                if i % 3 == 0:
                    _do_cancel()
                    expected_cancels += 1
                else:
                    _do_complete()
                    completed_ok += 1

            # 8 concurrent completion requests in parallel
            results: list[int] = []
            errs: list[Exception] = []
            lock = threading.Lock()

            def _worker() -> None:
                try:
                    c = _do_complete()
                    with lock:
                        results.append(c)
                except Exception as e:
                    with lock:
                        errs.append(e)

            threads = [threading.Thread(target=_worker) for _ in range(8)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=20.0)

            self.assertEqual(errs, [])
            self.assertEqual(len(results), 8)
            completed_ok += len(results)
            self.assertEqual(expected_cancels + completed_ok, total_ops)

            # Poll briefly for any drained cancelled handler to finish releasing its slot
            health = {}
            for _ in range(50):
                _, _, health = _http_json(port, "GET", "/health")
                if health.get("requests_active") == 0 and health.get("queue_depth") == 0:
                    break
                time.sleep(0.02)

            self.assertTrue(ctx.worker.is_ready())
            self.assertEqual(health["requests_active"], 0)
            self.assertEqual(health["queue_depth"], 0)
            self.assertEqual(health["requests_total"], total_ops)
            self.assertGreaterEqual(health["requests_cancelled"], expected_cancels)
            self.assertEqual(health["engine_restarts"], 0)
            self.assertGreater(health["rss_mib"], 0.0)
        finally:
            _stop_test_server(httpd, ctx, t)

    def test_session_isolation_keepalive_and_concurrent(self):
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            log_path = tf.name
        httpd, ctx, t, port = _start_test_server(max_queue=8, log_path=log_path)
        try:
            # Sequential requests over the SAME HTTP/1.1 keep-alive connection
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
            try:
                # Req 1: custom sampling + seed + stop="CUT"
                b1 = json.dumps({
                    "messages": [{"role": "user", "content": "REQ1"}],
                    "temperature": 0.8,
                    "top_p": 0.5,
                    "seed": 12345,
                    "stop": "CUT",
                }).encode("utf-8")
                conn.request("POST", "/v1/chat/completions", body=b1, headers={"Content-Type": "application/json"})
                r1 = conn.getresponse()
                d1 = json.loads(r1.read().decode("utf-8"))
                self.assertEqual(r1.status, 200)
                self.assertEqual(d1["choices"][0]["message"]["content"], "REQ1 ")

                # Req 2: no stop, no seed, default sampling -> must NOT inherit stop="CUT" or seed=12345
                b2 = json.dumps({
                    "messages": [{"role": "user", "content": "REQ2"}],
                }).encode("utf-8")
                conn.request("POST", "/v1/chat/completions", body=b2, headers={"Content-Type": "application/json"})
                r2 = conn.getresponse()
                d2 = json.loads(r2.read().decode("utf-8"))
                self.assertEqual(r2.status, 200)
                self.assertEqual(d2["choices"][0]["message"]["content"], "REQ2 CUT !")

                # Req 3: greedy temperature=0.0 -> must NOT inherit top_p=0.5 or seed=12345
                b3 = json.dumps({
                    "messages": [{"role": "user", "content": "hi"}],
                    "temperature": 0.0,
                }).encode("utf-8")
                conn.request("POST", "/v1/chat/completions", body=b3, headers={"Content-Type": "application/json"})
                r3 = conn.getresponse()
                d3 = json.loads(r3.read().decode("utf-8"))
                self.assertEqual(r3.status, 200)
                self.assertEqual(d3["choices"][0]["message"]["content"], "Hello world!")
            finally:
                conn.close()

            gen_lines = Path(log_path).read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(gen_lines), 3)
            self.assertIn("temp=0.8", gen_lines[0])
            self.assertIn("top_p=0.5", gen_lines[0])
            self.assertIn("seed=12345", gen_lines[0])

            # Req 2 must NOT have seed=12345 or top_p=0.5
            self.assertNotIn("seed=", gen_lines[1])
            self.assertNotIn("top_p=0.5", gen_lines[1])

            # Req 3 greedy must NOT have temp=, top_p=, or seed=
            self.assertNotIn("temp=", gen_lines[2])
            self.assertNotIn("top_p=", gen_lines[2])
            self.assertNotIn("seed=", gen_lines[2])

            # Concurrent requests with distinct stop/content stay isolated
            conc_out: Dict[int, str] = {}
            def worker_fn(idx: int) -> None:
                if idx % 2 == 0:
                    c, _, d = _http_json(port, "POST", "/v1/chat/completions", {
                        "messages": [{"role": "user", "content": "REQ1"}],
                        "stop": ["CUT"],
                        "seed": 100 + idx,
                    })
                else:
                    c, _, d = _http_json(port, "POST", "/v1/chat/completions", {
                        "messages": [{"role": "user", "content": "REQ2"}],
                        "temperature": 0.0,
                    })
                self.assertEqual(c, 200)
                conc_out[idx] = d["choices"][0]["message"]["content"]

            threads = [threading.Thread(target=worker_fn, args=(i,)) for i in range(4)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=10.0)
            self.assertEqual(conc_out[0], "REQ1 ")
            self.assertEqual(conc_out[1], "REQ2 CUT !")
            self.assertEqual(conc_out[2], "REQ1 ")
            self.assertEqual(conc_out[3], "REQ2 CUT !")
        finally:
            _stop_test_server(httpd, ctx, t)
            Path(log_path).unlink(missing_ok=True)

    def test_early_generator_close_drains_engine_pipe(self):
        script = (
            "import sys\n"
            "print('READY', flush=True)\n"
            "for line in sys.stdin:\n"
            "    if line.startswith('QUIT'): break\n"
            "    if line.startswith('GEN '):\n"
            "        p = line.split()[4]\n"
            "        if p == '1':\n"
            "            for i in range(5): print(f'T {10 + i}', flush=True)\n"
            "            print('DONE 5 100 50 1.0', flush=True)\n"
            "        else:\n"
            "            print('T 99', flush=True)\n"
            "            print('DONE 1 100 50 1.0', flush=True)\n"
        )
        w = srv.EngineWorker([sys.executable, "-u", "-c", script], startup_timeout_s=3.0, request_timeout_s=5.0)
        try:
            gen = w.stream_tokens([1], 5, [])
            first = next(gen)
            self.assertEqual(first, ("tokens", [10]))
            gen.close()  # Abandon mid-turn without reading remaining 4 tokens + DONE

            # Next turn must receive ONLY [99] (zero bleed from turn 1)
            evs = list(w.stream_tokens([2], 5, []))
            toks = [tid for ev, pay in evs if ev == "tokens" for tid in pay]
            self.assertEqual(toks, [99])
            self.assertTrue(w.is_ready())
        finally:
            w.stop()


    def test_256k_context_and_32k_max_tokens(self):
        httpd, ctx, t, port = _start_test_server(max_seq=262144, context_safety_margin=16)
        ctx.default_max_tokens = 32768
        try:
            # Verify health advertises 256K max_seq
            st, _hdrs, health = _http_json(port, "GET", "/health")
            self.assertEqual(st, 200)
            self.assertEqual(health["max_seq"], 262144)
            # Verify validate_prompt_bounds allows 32768 max_tokens at 256K context
            self.assertEqual(ctx.validate_prompt_bounds(229360, 32768), 32768)
            self.assertEqual(ctx.validate_prompt_bounds(229376, 32768), 32752)
            self.assertEqual(ctx.validate_prompt_bounds(262000, 32768), 128)
            # Verify 32768 max_tokens request is accepted without clamping to 16384
            st, _hdrs, resp = _http_json(port, "POST", "/v1/chat/completions", {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 32768,
            })
            self.assertEqual(st, 200)
            self.assertIn("choices", resp)
        finally:
            _stop_test_server(httpd, ctx, t)



class TestDflashOverridePrecedence(unittest.TestCase):
    def _make_fake_layout(self, root: Path):
        repo_root = root / "engines" / "zako"
        models_dir = root / "models"
        repo_root.mkdir(parents=True)
        for bin_name in ("zako-lamq14", "qwen4_fast", "zako-core"):
            (repo_root / bin_name).write_text("#!/bin/sh\n", encoding="utf-8")
        (models_dir / "Qwen4-35B-A3B-LookAtMyQuant-14.7GB").mkdir(parents=True)
        (models_dir / "DFlash2").mkdir(parents=True)
        (models_dir / "DFlash2" / "dflash2_q4.q4iq").write_bytes(b"df")
        (models_dir / "nvfp4").mkdir(parents=True)
        (models_dir / "nvfp4" / "qwen4_gpu.q4b").write_bytes(b"w")
        (models_dir / "iq3_xxs").mkdir(parents=True)
        (models_dir / "iq3_xxs" / "qwen4_iq.q4iq").write_bytes(b"w")
        return repo_root, models_dir

    @staticmethod
    def _extract_flag(cmd, flag):
        idx = cmd.index(flag)
        return cmd[idx + 1]

    def test_serve_zako_explicit_dflash_override_all_tracks(self):
        from unittest import mock

        custom_df = "/tmp/custom_coding_dflash2.q4iq"
        with tempfile.TemporaryDirectory() as td:
            repo_root, models_dir = self._make_fake_layout(Path(td))
            with mock.patch.object(serving_configuration, "detect_nvidia_gpu", return_value=("RTX 3050", 6144.0, 8)):
                for track in ("core", "iq3_xxs", "nvfp4", "lamq14"):
                    cmd, _ = srv.build_default_engine_cmd(
                        repo_root=repo_root,
                        models_dir=models_dir,
                        track=track,
                        prec_flag="--fp6",
                        max_seq=262144,
                        kv_mode="int4",
                        expert_profile=None,
                        spec_mode="hybrid",
                        dflash_path=custom_df,
                    )
                    self.assertEqual(self._extract_flag(cmd, "--dflash"), custom_df, f"track={track}")

                # Explicit override also wins under track="auto"
                cmd_auto, _ = srv.build_default_engine_cmd(
                    repo_root=repo_root,
                    models_dir=models_dir,
                    track="auto",
                    prec_flag="--fp6",
                    max_seq=262144,
                    kv_mode="int4",
                    expert_profile=None,
                    spec_mode="hybrid",
                    dflash_path=custom_df,
                )
                self.assertEqual(self._extract_flag(cmd_auto, "--dflash"), custom_df)

    def test_serve_zako_default_dflash_fallback_all_tracks(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            repo_root, models_dir = self._make_fake_layout(Path(td))
            expected = {
                "core": str(models_dir / "iq3_xxs" / "dflash2_q4.q4iq"),
                "iq3_xxs": str(models_dir / "iq3_xxs" / "dflash2_q4.q4iq"),
                "nvfp4": str(models_dir / "nvfp4" / "dflash2.q4b"),
                "lamq14": str(models_dir / "DFlash2" / "dflash2_q4.q4iq"),
            }
            with mock.patch.object(serving_configuration, "detect_nvidia_gpu", return_value=("RTX 3050", 6144.0, 8)):
                for track, exp_df in expected.items():
                    for empty_val in (None, "", "   "):
                        cmd, _ = srv.build_default_engine_cmd(
                            repo_root=repo_root,
                            models_dir=models_dir,
                            track=track,
                            prec_flag="--fp6",
                            max_seq=262144,
                            kv_mode="int4",
                            expert_profile=None,
                            spec_mode="hybrid",
                            dflash_path=empty_val,
                        )
                        self.assertEqual(self._extract_flag(cmd, "--dflash"), exp_df, f"track={track} val={empty_val!r}")

    def test_bench_p2_matrix_dflash_precedence(self):
        import importlib.util

        bench_path = Path(__file__).resolve().parents[1] / "scripts" / "bench_p2_matrix.py"
        spec = importlib.util.spec_from_file_location("bench_p2_matrix", bench_path)
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)

        for track, default_df in (
            ("core", "models/Cyber-Q4_K_M/dflash2_q4.q4iq"),
            ("lamq14", "models/DFlash2/dflash2_q4.q4iq"),
        ):
            # 1. Track default when neither CLI nor env is set
            cmd_def = bench.build_bench_engine_cmd(track, 262144, cli_dflash=None, env={})
            self.assertEqual(self._extract_flag(cmd_def, "--dflash"), default_df)

            # 2. DFLASH env var overrides track default
            cmd_env = bench.build_bench_engine_cmd(track, 262144, cli_dflash=None, env={"DFLASH": "/env/df.q4iq"})
            self.assertEqual(self._extract_flag(cmd_env, "--dflash"), "/env/df.q4iq")

            # 3. Explicit --dflash CLI overrides both DFLASH env var and track default
            cmd_cli = bench.build_bench_engine_cmd(track, 262144, cli_dflash="/cli/df.q4iq", env={"DFLASH": "/env/df.q4iq"})
            self.assertEqual(self._extract_flag(cmd_cli, "--dflash"), "/cli/df.q4iq")

            # 4. Blank CLI falls back to DFLASH env; blank env falls back to default
            cmd_blank_cli = bench.build_bench_engine_cmd(track, 262144, cli_dflash="   ", env={"DFLASH": "/env/df.q4iq"})
            self.assertEqual(self._extract_flag(cmd_blank_cli, "--dflash"), "/env/df.q4iq")
            cmd_blank_both = bench.build_bench_engine_cmd(track, 262144, cli_dflash="", env={"DFLASH": "  "})
            self.assertEqual(self._extract_flag(cmd_blank_both, "--dflash"), default_df)

    def test_spec_distribution_dflash_precedence(self):
        import importlib.util

        spec_dist_path = Path(__file__).resolve().parents[1] / "tests" / "test_spec_distribution.py"
        spec = importlib.util.spec_from_file_location("test_spec_distribution", spec_dist_path)
        spec_dist = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(spec_dist)

        repo_root = Path(__file__).resolve().parents[1]
        for track, default_df in (
            ("core", str(repo_root / "models/Cyber-Q4_K_M/dflash2_q4.q4iq")),
            ("lamq14", str(repo_root / "models/DFlash2/dflash2_q4.q4iq")),
        ):
            # 1. Track default when neither CLI nor env is set
            cmd_def = spec_dist.default_engine_cmd(track, cli_dflash=None, env={})
            self.assertEqual(self._extract_flag(cmd_def, "--dflash"), default_df)

            # 2. DFLASH env var overrides track default
            cmd_env = spec_dist.default_engine_cmd(track, cli_dflash=None, env={"DFLASH": "  /env/df.q4iq  "})
            self.assertEqual(self._extract_flag(cmd_env, "--dflash"), "/env/df.q4iq")

            # 3. Explicit --dflash CLI overrides both DFLASH env var and track default
            cmd_cli = spec_dist.default_engine_cmd(track, cli_dflash=" /cli/df.q4iq ", env={"DFLASH": "/env/df.q4iq"})
            self.assertEqual(self._extract_flag(cmd_cli, "--dflash"), "/cli/df.q4iq")

            # 4. Blank CLI falls back to DFLASH env; blank env falls back to track default
            cmd_blank_cli = spec_dist.default_engine_cmd(track, cli_dflash="   ", env={"DFLASH": "/env/df.q4iq"})
            self.assertEqual(self._extract_flag(cmd_blank_cli, "--dflash"), "/env/df.q4iq")
            cmd_blank_both = spec_dist.default_engine_cmd(track, cli_dflash="", env={"DFLASH": "  \t "})
            self.assertEqual(self._extract_flag(cmd_blank_both, "--dflash"), default_df)

        with self.assertRaises(ValueError):
            spec_dist.resolve_dflash_path("unknown_track", cli_dflash=None, env={})



class TestUnifiedRegistryServeWiring(unittest.TestCase):
    """Focused tests for Wave 13A unified model_registry wiring in serve_zako.py."""

    def _make_unified_layout(self, root: Path):
        repo_root = root / "engines" / "zako"
        models_dir = root / "models"
        repo_root.mkdir(parents=True)
        for bin_name in ("zako-lamq14", "qwen4_fast", "zako-core"):
            (repo_root / bin_name).write_text("#!/bin/sh\n", encoding="utf-8")

        # 1. Stock LAMQ14 pack
        lamq14_dir = models_dir / "Qwen4-35B-A3B-LookAtMyQuant-14.7GB"
        lamq14_dir.mkdir(parents=True)
        (lamq14_dir / "manifest.json").write_text("{}", encoding="utf-8")
        (lamq14_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

        # 2. Cyber-Q4_K_M core pack
        cyber_dir = models_dir / "Qwen4-35B-A3B-Cyber-Q4_K_M"
        cyber_dir.mkdir(parents=True)
        (cyber_dir / "qwen4_cyber_q4km.q4iq").write_bytes(b"q4iq")
        (cyber_dir / "Qwen4-35B-A3B-ngram-Q4_K_M.gguf").write_bytes(b"ple")
        (cyber_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

        # 3. LAMQ-5.3 hot-expert overlay
        lamq53_dir = models_dir / "LookAtMyQuant-5.3-13.5GB"
        lamq53_dir.mkdir(parents=True)
        (lamq53_dir / "lamq_experts.bin").write_bytes(b"exp")
        (lamq53_dir / "lamq_meta.bin").write_bytes(b"meta")

        # 4. Swift-Qwen4-35B-A3B packs (both core .q4iq and GGUF)
        swift_dir = models_dir / "Swift-Qwen4-35B-A3B"
        swift_dir.mkdir(parents=True)
        (swift_dir / "swift_qwen4_q4km.q4iq").write_bytes(b"swift")
        (swift_dir / "Swift-Qwen4-35B-A3B-Q4_K_M.gguf").write_bytes(b"ple")
        (swift_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

        # 5. IQ3_XXS and NVFP4
        iq3_dir = models_dir / "iq3_xxs"
        iq3_dir.mkdir(parents=True)
        (iq3_dir / "qwen4_iq.q4iq").write_bytes(b"iq3")
        (iq3_dir / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf").write_bytes(b"ple")

        nvfp4_dir = models_dir / "nvfp4"
        nvfp4_dir.mkdir(parents=True)
        (nvfp4_dir / "qwen4_gpu.q4b").write_bytes(b"nvfp4")
        (nvfp4_dir / "dflash2.q4b").write_bytes(b"df4b")

        # 6. Drafters: v4, v3, base dflash2_q4.q4iq
        df_dir = models_dir / "DFlash2"
        df_dir.mkdir(parents=True)
        (df_dir / "dflash2_m4_coding_v4.q4iq").write_bytes(b"v4")
        (df_dir / "dflash2_m4_coding_v3.q4iq").write_bytes(b"v3")
        (df_dir / "dflash2_q4.q4iq").write_bytes(b"base")

        return repo_root, models_dir

    @staticmethod
    def _flag(cmd, flag):
        idx = cmd.index(flag)
        return cmd[idx + 1]

    def test_track_auto_detects_sm86_sm120a_and_gb10(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            repo_root, models_dir = self._make_unified_layout(Path(td))

            # sm_86 -> core (Cyber-Q4_K_M + LAMQ-5.3 hot overlay)
            with mock.patch.object(serving_configuration, "detect_nvidia_gpu", return_value=("NVIDIA GeForce RTX 3050 Laptop GPU", 6144, 8)):
                cmd, desc = srv.build_default_engine_cmd(
                    repo_root=repo_root, models_dir=models_dir, track="auto",
                    prec_flag="--fp6", max_seq=262144, kv_mode="int4",
                    expert_profile=None, env={},
                )
                self.assertTrue(cmd[0].endswith("zako-core"))
                self.assertIn("qwen4_cyber_q4km.q4iq", self._flag(cmd, "--model"))
                self.assertIn("lamq_experts.bin", self._flag(cmd, "--lamq-experts"))
                self.assertIn("core (", desc)

            # sm_120a -> lamq14 (prefers v4 drafter)
            with mock.patch.object(serving_configuration, "detect_nvidia_gpu", return_value=("NVIDIA GeForce RTX 5070 Ti", 16384, 12)):
                cmd, desc = srv.build_default_engine_cmd(
                    repo_root=repo_root, models_dir=models_dir, track="auto",
                    prec_flag="--fp6", max_seq=262144, kv_mode="int8",
                    expert_profile=None, env={},
                )
                self.assertTrue(cmd[0].endswith("zako-lamq14"))
                self.assertIn("Qwen4-35B-A3B-LookAtMyQuant-14.7GB", self._flag(cmd, "--model-dir"))
                self.assertTrue(self._flag(cmd, "--dflash").endswith("dflash2_m4_coding_v4.q4iq"))
                self.assertIn("lamq14 (", desc)

            # gb10 -> gb10 track
            with mock.patch.object(serving_configuration, "detect_nvidia_gpu", return_value=("NVIDIA GB10", 131072, 12)):
                cmd, desc = srv.build_default_engine_cmd(
                    repo_root=repo_root, models_dir=models_dir, track="auto",
                    prec_flag="--fp6", max_seq=262144, kv_mode="int8",
                    expert_profile=None, env={},
                )
                self.assertIn("gb10 (", desc)
                self.assertIn("sm_121", desc)

    def test_model_resolution_lamq14_core_swift_and_direct_path(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            repo_root, models_dir = self._make_unified_layout(Path(td))
            with mock.patch.object(serving_configuration, "detect_nvidia_gpu", return_value=("NVIDIA GeForce RTX 3050 Laptop GPU", 6144, 8)):
                # Explicit --model lamq14 even on sm_86 selects lamq14 track & model dir
                spec, trk, _prof, df = srv.resolve_model_selection(models_dir, model_arg="lamq14", track="auto", env={})
                self.assertIsNotNone(spec)
                self.assertEqual(trk, "lamq14")
                self.assertEqual(spec.recommended_reasoning_effort, "high")
                self.assertTrue(df.endswith("dflash2_m4_coding_v4.q4iq"))

                # Explicit --model Cyber-Q4_K_M and LookAtMyQuant-5.3-13.5GB both resolve core + hot overlay
                for alias in ("Cyber-Q4_K_M", "LookAtMyQuant-5.3-13.5GB", "core"):
                    spec_c, trk_c, _, _ = srv.resolve_model_selection(models_dir, model_arg=alias, track="auto", env={})
                    self.assertIsNotNone(spec_c, alias)
                    self.assertEqual(trk_c, "core", alias)
                    self.assertIsNotNone(spec_c.lamq_hot_dir, alias)

                # Swift-Qwen4-35B-A3B defaults to xhigh reasoning effort
                spec_sw, trk_sw, _, _ = srv.resolve_model_selection(
                    models_dir, model_arg="Swift-Qwen4-35B-A3B", track="auto", env={}
                )
                self.assertIsNotNone(spec_sw)
                self.assertEqual(spec_sw.family, "swift-qwen4-35b-a3b")
                self.assertEqual(spec_sw.recommended_reasoning_effort, "xhigh")
                self.assertEqual(trk_sw, "core")
                cmd_sw, _ = srv.build_default_engine_cmd(
                    repo_root=repo_root, models_dir=models_dir, track="auto",
                    prec_flag="--fp6", max_seq=65536, kv_mode="int4",
                    expert_profile=None, model="Swift-Qwen4-35B-A3B", env={},
                )
                self.assertIn("swift_qwen4_q4km.q4iq", self._flag(cmd_sw, "--model"))

                # Direct file path works
                direct_file = models_dir / "Swift-Qwen4-35B-A3B" / "swift_qwen4_q4km.q4iq"
                spec_dir, trk_dir, _, _ = srv.resolve_model_selection(
                    models_dir, model_arg=str(direct_file), track="auto", env={}
                )
                self.assertEqual(spec_dir.model_file, str(direct_file))
                self.assertEqual(spec_dir.recommended_reasoning_effort, "xhigh")
                self.assertEqual(trk_dir, "core")

    def test_drafter_precedence_cli_over_env_over_registry(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            repo_root, models_dir = self._make_unified_layout(Path(td))
            with mock.patch.object(serving_configuration, "detect_nvidia_gpu", return_value=("NVIDIA GeForce RTX 5070 Ti", 16384, 12)):
                # 1. Registry default picks v4 > v3 > dflash2_q4.q4iq
                cmd_reg, _ = srv.build_default_engine_cmd(
                    repo_root=repo_root, models_dir=models_dir, track="lamq14",
                    prec_flag="--fp6", max_seq=262144, kv_mode="int8",
                    expert_profile=None, dflash_path=None, env={},
                )
                self.assertTrue(self._flag(cmd_reg, "--dflash").endswith("dflash2_m4_coding_v4.q4iq"))

                # 2. $DFLASH overrides registry default
                env_df = "/tmp/env_dflash_override.q4iq"
                cmd_env, _ = srv.build_default_engine_cmd(
                    repo_root=repo_root, models_dir=models_dir, track="lamq14",
                    prec_flag="--fp6", max_seq=262144, kv_mode="int8",
                    expert_profile=None, dflash_path=None, env={"DFLASH": env_df},
                )
                self.assertEqual(self._flag(cmd_env, "--dflash"), env_df)

                # 3. Explicit --dflash overrides $DFLASH
                cli_df = "/tmp/cli_dflash_override.q4iq"
                cmd_cli, _ = srv.build_default_engine_cmd(
                    repo_root=repo_root, models_dir=models_dir, track="lamq14",
                    prec_flag="--fp6", max_seq=262144, kv_mode="int8",
                    expert_profile=None, dflash_path=cli_df, env={"DFLASH": env_df},
                )
                self.assertEqual(self._flag(cmd_cli, "--dflash"), cli_df)

    def test_v1_models_enrichment_preserves_openai_compat(self):
        httpd, ctx, t, port = _start_test_server(max_queue=4, max_seq=128)
        try:
            ctx.model_aliases = ["qwen4-35b-a3b", "lamq14"]
            ctx.resolved_track = "lamq14"
            ctx.resolved_family = "qwen4-35b-a3b"
            ctx.resolved_weight_format = "lamq14"
            code, _, models = _http_json(port, "GET", "/v1/models")
            self.assertEqual(code, 200)
            self.assertEqual(models["object"], "list")
            self.assertEqual(len(models["data"]), 1)
            entry = models["data"][0]
            self.assertEqual(entry["id"], "zako-test-model")
            self.assertEqual(entry["object"], "model")
            self.assertEqual(entry["owned_by"], "zako")
            self.assertEqual(entry["aliases"], ["qwen4-35b-a3b", "lamq14"])
            self.assertEqual(entry["track"], "lamq14")
            self.assertEqual(entry["family"], "qwen4-35b-a3b")
            self.assertEqual(entry["weight_format"], "lamq14")
        finally:
            _stop_test_server(httpd, ctx, t)




class TestDefaultModelsDirResolution(unittest.TestCase):
    def test_prefers_repo_root_models_over_engine_models(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eng = root / "engines" / "zako"
            eng.mkdir(parents=True)
            root_models = root / "models"
            eng_models = eng / "models"
            root_models.mkdir()
            eng_models.mkdir()
            self.assertEqual(
                srv.resolve_default_models_dir(eng),
                root_models.resolve(),
            )

    def test_falls_back_to_engine_models_when_repo_root_missing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eng = root / "engines" / "zako"
            eng.mkdir(parents=True)
            eng_models = eng / "models"
            eng_models.mkdir()
            self.assertEqual(
                srv.resolve_default_models_dir(eng),
                eng_models.resolve(),
            )

    def test_defaults_to_repo_root_models_when_neither_exists(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eng = root / "engines" / "zako"
            eng.mkdir(parents=True)
            self.assertEqual(
                srv.resolve_default_models_dir(eng),
                (root / "models").resolve(),
            )

    def test_live_default_resolves_to_repo_root_models(self):
        expected = (Path(__file__).resolve().parent.parent / "models").resolve()
        self.assertEqual(srv.resolve_default_models_dir(), expected)


class TestEngineSubprocessEnv(unittest.TestCase):
    def test_preserves_existing_ld_library_path_order(self):
        env = srv._engine_subprocess_env({"LD_LIBRARY_PATH": "/custom/lib"})
        parts = env["LD_LIBRARY_PATH"].split(":")
        self.assertEqual(parts[0], "/custom/lib")
        self.assertEqual(len(parts), len(set(parts)))

    def test_gb10_profile_and_cpu_thread_cap(self):
        # Unset -> ZAKO_PROFILE=gb10 and OMP_NUM_THREADS=8
        env = srv._engine_subprocess_env({}, gpu_profile="gb10")
        self.assertEqual(env["ZAKO_PROFILE"], "gb10")
        self.assertEqual(env["OMP_NUM_THREADS"], "8")

        # Oversized / invalid / non-positive values -> clamped to 8
        for raw in ("20", "16", "0", "-4", "not-a-number"):
            env_clamped = srv._engine_subprocess_env({"OMP_NUM_THREADS": raw}, gpu_profile="gb10")
            self.assertEqual(env_clamped["OMP_NUM_THREADS"], "8", raw)

        # Valid values <= 8 are respected
        for raw in ("1", "4", "8"):
            env_ok = srv._engine_subprocess_env({"OMP_NUM_THREADS": raw}, gpu_profile="gb10")
            self.assertEqual(env_ok["OMP_NUM_THREADS"], raw, raw)

    def test_engine_worker_passes_gb10_env_to_subprocess(self):
        import os
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            dump_path = Path(td) / "worker_env.json"
            probe_script = (
                "import json, os, sys\n"
                f"open({str(dump_path)!r}, 'w').write(json.dumps({{"
                "'ZAKO_PROFILE': os.environ.get('ZAKO_PROFILE'), "
                "'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS')"
                "}))\n"
                "print('READY', flush=True)\n"
                "for line in sys.stdin:\n"
                "    if line.strip() == 'QUIT': break\n"
            )
            with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "20"}, clear=False):
                os.environ.pop("ZAKO_PROFILE", None)
                worker = srv.EngineWorker(
                    [sys.executable, "-u", "-c", probe_script],
                    default_mode="nospec",
                    startup_timeout_s=5.0,
                    gpu_profile="gb10",
                )
                try:
                    recorded = json.loads(dump_path.read_text(encoding="utf-8"))
                    self.assertEqual(recorded["ZAKO_PROFILE"], "gb10")
                    self.assertEqual(int(recorded["OMP_NUM_THREADS"]), 8)
                finally:
                    worker.stop()


class TestGB10SwiftQ4IQRouting(unittest.TestCase):
    @staticmethod
    def _flag(cmd, flag):
        idx = cmd.index(flag)
        return cmd[idx + 1]

    def _make_gb10_swift_layout(self, root: Path, include_lamq14: bool = False):
        repo_root = root / "engines" / "zako"
        models_dir = root / "models"
        repo_root.mkdir(parents=True)
        for bin_name in ("zako-core", "zako-lamq14", "zako-gb10"):
            (repo_root / bin_name).write_text("#!/bin/sh\n", encoding="utf-8")

        swift_dir = models_dir / "Swift-Qwen4-35B-A3B-Q5_K_M"
        swift_dir.mkdir(parents=True)
        (swift_dir / "swift_q5km.q4iq").write_bytes(b"q4iq")
        (swift_dir / "Swift-Qwen4-35B-A3B-Q5_K_M-00001-of-00002.gguf").write_bytes(b"g1")
        (swift_dir / "Swift-Qwen4-35B-A3B-Q5_K_M-00002-of-00002.gguf").write_bytes(b"g2")
        (swift_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

        if include_lamq14:
            lamq_dir = models_dir / "Qwen4-35B-A3B-LookAtMyQuant-14.7GB"
            lamq_dir.mkdir(parents=True)
            (lamq_dir / "manifest.json").write_text("{}", encoding="utf-8")
            (lamq_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

        return repo_root, models_dir, swift_dir

    def test_gb10_track_auto_and_gb10_spawn_zako_core_for_swift_q4iq(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            repo_root, models_dir, swift_dir = self._make_gb10_swift_layout(Path(td), include_lamq14=False)
            with mock.patch.object(serving_configuration, "detect_nvidia_gpu", return_value=("NVIDIA GB10", 131072, 12)):
                for track in ("auto", "gb10"):
                    spec, resolved_track, prof, _ = srv.resolve_model_selection(
                        models_dir, model_arg=None, track=track, env={}
                    )
                    self.assertIsNotNone(spec, track)
                    self.assertEqual(prof, "gb10", track)
                    self.assertEqual(resolved_track, "core", track)
                    self.assertEqual(spec.family, "swift-qwen4-35b-a3b", track)
                    self.assertEqual(spec.recommended_reasoning_effort, "xhigh", track)

                    cmd, desc = srv.build_default_engine_cmd(
                        repo_root=repo_root,
                        models_dir=models_dir,
                        track=track,
                        prec_flag="--fp6",
                        max_seq=262144,
                        kv_mode="auto",
                        expert_profile=None,
                        max_tokens=32768,
                        env={},
                    )
                    self.assertTrue(cmd[0].endswith("zako-core"), f"track={track} cmd={cmd}")
                    self.assertNotIn("zako-lamq14", cmd[0])
                    self.assertEqual(self._flag(cmd, "--model"), str(swift_dir / "swift_q5km.q4iq"))
                    self.assertEqual(
                        self._flag(cmd, "--ple-gguf"),
                        str(swift_dir / "Swift-Qwen4-35B-A3B-Q5_K_M-00002-of-00002.gguf"),
                    )
                    self.assertEqual(self._flag(cmd, "--max-seq"), "262144")
                    self.assertEqual(self._flag(cmd, "--max-new"), "32768")
                    self.assertEqual(self._flag(cmd, "--kv"), "int8")
                    self.assertIn("profile=gb10", desc)
                    self.assertIn("sm_121", desc)

    def test_gb10_preserves_lamq14_when_present_and_routes_explicit_swift_to_core(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            repo_root, models_dir, swift_dir = self._make_gb10_swift_layout(Path(td), include_lamq14=True)
            with mock.patch.object(serving_configuration, "detect_nvidia_gpu", return_value=("NVIDIA GB10", 131072, 12)):
                # Default on GB10 with LAMQ14 present -> zako-gb10 / zako-lamq14
                cmd_lamq, desc_lamq = srv.build_default_engine_cmd(
                    repo_root=repo_root,
                    models_dir=models_dir,
                    track="gb10",
                    prec_flag="--fp6",
                    max_seq=262144,
                    kv_mode="int8",
                    expert_profile=None,
                    env={},
                )
                self.assertTrue(
                    cmd_lamq[0].endswith("zako-gb10") or cmd_lamq[0].endswith("zako-lamq14"),
                    cmd_lamq,
                )
                self.assertIn("gb10 (", desc_lamq)

                # Explicit Swift .q4iq model on GB10 -> zako-core
                cmd_sw, desc_sw = srv.build_default_engine_cmd(
                    repo_root=repo_root,
                    models_dir=models_dir,
                    track="gb10",
                    prec_flag="--fp6",
                    max_seq=262144,
                    kv_mode="auto",
                    expert_profile=None,
                    model="Swift-Qwen4-35B-A3B-Q5_K_M",
                    max_tokens=32768,
                    env={},
                )
                self.assertTrue(cmd_sw[0].endswith("zako-core"), cmd_sw)
                self.assertEqual(self._flag(cmd_sw, "--model"), str(swift_dir / "swift_q5km.q4iq"))
                self.assertEqual(self._flag(cmd_sw, "--kv"), "int8")
                self.assertEqual(self._flag(cmd_sw, "--max-new"), "32768")
                self.assertIn("profile=gb10", desc_sw)


class TestReasoningEffortAndThinkParsing(unittest.TestCase):
    def _make_swift_ctx(self, tokenizer=None, default_effort: str = "xhigh") -> srv.ServerContext:
        dummy_worker = srv.EngineWorker(
            [sys.executable, "-u", "-c", "print('READY', flush=True)"],
            auto_start=False,
        )
        return srv.ServerContext(
            worker=dummy_worker,
            tokenizer=tokenizer or FakeTokenizer(),
            model_id="swift-qwen4-35b-a3b-q5km",
            default_reasoning_effort=default_effort,
            default_max_tokens=32768,
            backend_desc="core (profile=gb10, sm_121)",
        )

    def test_all_four_reasoning_modes_and_request_param_variants(self):
        ctx = self._make_swift_ctx(default_effort="xhigh")

        # 1. Direct reasoning_effort
        for mode in ("off", "low", "high", "xhigh"):
            effort, enable_thinking, _ = ctx.resolve_thinking_config({"reasoning_effort": mode})
            self.assertEqual(effort, mode)
            self.assertIsNone(enable_thinking)

        # 2. Aliases (none/disabled -> off, minimal -> low, medium -> high, max -> xhigh)
        self.assertEqual(ctx.resolve_thinking_config({"reasoning_effort": "none"})[0], "off")
        self.assertEqual(ctx.resolve_thinking_config({"reasoning_effort": "disabled"})[0], "off")
        self.assertEqual(ctx.resolve_thinking_config({"reasoning_effort": "minimal"})[0], "low")
        self.assertEqual(ctx.resolve_thinking_config({"reasoning_effort": "medium"})[0], "high")
        self.assertEqual(ctx.resolve_thinking_config({"reasoning_effort": "max"})[0], "xhigh")

        # 3. Nested reasoning.effort
        for mode in ("off", "low", "high", "xhigh"):
            self.assertEqual(ctx.resolve_thinking_config({"reasoning": {"effort": mode}})[0], mode)

        # 4. chat_template_kwargs.reasoning_effort and enable_thinking
        for mode in ("off", "low", "high", "xhigh"):
            self.assertEqual(
                ctx.resolve_thinking_config({"chat_template_kwargs": {"reasoning_effort": mode}})[0],
                mode,
            )
        self.assertEqual(
            ctx.resolve_thinking_config({"chat_template_kwargs": {"enable_thinking": False}})[1],
            False,
        )
        self.assertEqual(
            ctx.resolve_thinking_config({"chat_template_kwargs": {"enable_thinking": True}})[1],
            True,
        )

        # 5. Top-level enable_thinking and thinking.type
        self.assertEqual(ctx.resolve_thinking_config({"enable_thinking": False})[1], False)
        self.assertEqual(ctx.resolve_thinking_config({"enable_thinking": True})[1], True)
        self.assertEqual(ctx.resolve_thinking_config({"thinking": {"type": "disabled"}})[1], False)
        self.assertEqual(ctx.resolve_thinking_config({"thinking": {"type": "enabled"}})[1], True)

    def test_encode_chat_preserves_swift_xhigh_default_and_overrides(self):
        recorded: List[Dict[str, Any]] = []

        class RecordingTokenizer(FakeTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                recorded.append(dict(kwargs))
                return super().apply_chat_template(messages, **kwargs)

        ctx = self._make_swift_ctx(tokenizer=RecordingTokenizer(), default_effort="xhigh")
        msgs = [{"role": "user", "content": "hi"}]

        # Default (empty body) -> Swift xhigh
        _, starts = ctx.encode_chat(msgs, None, {})
        self.assertTrue(starts)
        self.assertEqual(recorded[-1]["reasoning_effort"], "xhigh")

        # enable_thinking=True without explicit effort -> inherits Swift xhigh default
        _, starts = ctx.encode_chat(msgs, None, {"enable_thinking": True})
        self.assertTrue(starts)
        self.assertEqual(recorded[-1]["enable_thinking"], True)
        self.assertEqual(recorded[-1]["reasoning_effort"], "xhigh")

        # thinking.type=enabled -> inherits Swift xhigh default
        _, starts = ctx.encode_chat(msgs, None, {"thinking": {"type": "enabled"}})
        self.assertTrue(starts)
        self.assertEqual(recorded[-1]["reasoning_effort"], "xhigh")

        # Explicit off / low / high / xhigh via all supported request keys
        for body_key, mode in (
            ({"reasoning_effort": "off"}, "off"),
            ({"reasoning": {"effort": "low"}}, "low"),
            ({"chat_template_kwargs": {"reasoning_effort": "high"}}, "high"),
            ({"reasoning_effort": "xhigh"}, "xhigh"),
            ({"thinking": {"type": "disabled"}}, "off"),
            ({"enable_thinking": False}, "off"),
        ):
            _, starts = ctx.encode_chat(msgs, None, body_key)
            if mode == "off":
                self.assertFalse(starts, body_key)
                self.assertEqual(recorded[-1]["enable_thinking"], False, body_key)
                self.assertNotIn("reasoning_effort", recorded[-1], body_key)
            else:
                self.assertTrue(starts, body_key)
                self.assertEqual(recorded[-1]["reasoning_effort"], mode, body_key)

    def test_qwen4_think_block_parsing_sync_and_stream(self):
        class ThinkTokenizer(FakeTokenizer):
            ID_TO_STR = {
                **FakeTokenizer.ID_TO_STR,
                30: "plan",
                31: " step",
                32: "\n\n",
                33: "Answer",
            }

        think_engine_script = (
            "import sys\n"
            "print('READY', flush=True)\n"
            "for raw in sys.stdin:\n"
            "    line = raw.strip()\n"
            "    if not line: continue\n"
            "    if line == 'QUIT': break\n"
            "    if line.startswith('GEN '):\n"
            "        parts = line.split()\n"
            "        prompt_ids = [int(x) for x in parts[4].split(',') if x]\n"
            "        if 19 in prompt_ids:\n"
            f"            seq = [{srv.TOK_THINK_START}, {srv.TOK_THINK_END}, 32, 33, {srv.STOP_TOKEN_IM_END}]\n"
            "        else:\n"
            f"            seq = [{srv.TOK_THINK_START}, 30, 31, {srv.TOK_THINK_END}, 32, 33, {srv.STOP_TOKEN_IM_END}]\n"
            "        for tid in seq:\n"
            "            print(f'T {tid}', flush=True)\n"
            "        print(f'DONE {len(seq)} 500.0 100.0 1.00', flush=True)\n"
        )

        worker = srv.EngineWorker(
            [sys.executable, "-u", "-c", think_engine_script],
            default_mode="nospec",
            startup_timeout_s=5.0,
            request_timeout_s=10.0,
        )
        ctx = srv.ServerContext(
            worker=worker,
            tokenizer=ThinkTokenizer(),
            model_id="swift-qwen4-35b-a3b-q5km",
            default_reasoning_effort="xhigh",
            default_max_tokens=32,
            backend_desc="core (profile=gb10, sm_121)",
        )
        httpd = srv.ZakoHTTPServer(("127.0.0.1", 0), srv.make_handler(ctx))
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            # Non-streaming: <think>plan step</think>\n\nAnswer
            code, _, resp = _http_json(port, "POST", "/v1/chat/completions", {
                "model": "swift-qwen4-35b-a3b-q5km",
                "messages": [{"role": "user", "content": "solve"}],
                "reasoning_effort": "xhigh",
                "max_tokens": 16,
            })
            self.assertEqual(code, 200)
            msg = resp["choices"][0]["message"]
            self.assertEqual(msg["reasoning_content"], "plan step")
            self.assertEqual(msg["content"], "Answer")

            # Non-streaming empty think block: <think></think>\n\nAnswer -> strips leading \n
            code_e, _, resp_e = _http_json(port, "POST", "/v1/chat/completions", {
                "model": "swift-qwen4-35b-a3b-q5km",
                "messages": [{"role": "user", "content": "REQ2"}],
                "reasoning_effort": "off",
                "max_tokens": 16,
            })
            self.assertEqual(code_e, 200)
            msg_e = resp_e["choices"][0]["message"]
            self.assertNotIn("reasoning_content", msg_e)
            self.assertEqual(msg_e["content"], "Answer")

            # Streaming: <think>plan step</think>\n\nAnswer
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
            try:
                body = json.dumps({
                    "model": "swift-qwen4-35b-a3b-q5km",
                    "messages": [{"role": "user", "content": "solve"}],
                    "reasoning_effort": "high",
                    "stream": True,
                    "max_tokens": 16,
                }).encode("utf-8")
                conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
                r = conn.getresponse()
                self.assertEqual(r.status, 200)
                raw = r.read().decode("utf-8")
            finally:
                conn.close()

            reasoning_chunks: List[str] = []
            content_chunks: List[str] = []
            for line in raw.splitlines():
                if not line.startswith("data: "):
                    continue
                payload = line[6:].strip()
                if payload == "[DONE]":
                    break
                obj = json.loads(payload)
                delta = obj["choices"][0].get("delta") or {}
                if delta.get("reasoning_content"):
                    reasoning_chunks.append(delta["reasoning_content"])
                if delta.get("content"):
                    content_chunks.append(delta["content"])
            self.assertEqual("".join(reasoning_chunks), "plan step")
            self.assertEqual("".join(content_chunks), "Answer")
        finally:
            _stop_test_server(httpd, ctx, t)



class TestServeZakoIdleUnload(unittest.TestCase):
    def _wait_until(self, pred, timeout: float = 3.0, interval: float = 0.03) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if pred():
                return True
            time.sleep(interval)
        return bool(pred())

    def test_lazy_load_health_and_models_do_not_spawn(self):
        httpd, ctx, t, port = _start_test_server(lazy_load=True, idle_timeout_sec=0.0)
        try:
            self.assertIsNone(ctx.worker.proc)
            code, _, health = _http_json(port, "GET", "/health")
            self.assertEqual(code, 200)
            self.assertTrue(health["ready"])
            self.assertFalse(health["engine_loaded"])
            self.assertEqual(health["engine_state"], "unloaded")
            self.assertTrue(health["lazy_load"])
            self.assertEqual(health["idle_timeout_sec"], 0.0)
            self.assertEqual(health["load_count"], 0)
            self.assertEqual(health["unload_count"], 0)
            self.assertEqual(health["active_requests"], 0)
            self.assertIsNone(ctx.worker.proc)

            code_m, _, models = _http_json(port, "GET", "/v1/models")
            self.assertEqual(code_m, 200)
            self.assertEqual(models["data"][0]["id"], "zako-test-model")
            self.assertIsNone(ctx.worker.proc)
            self.assertEqual(ctx.load_count, 0)

            code_c, _, resp = _http_json(port, "POST", "/v1/chat/completions", {
                "model": "zako-test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
            })
            self.assertEqual(code_c, 200)
            self.assertEqual(resp["choices"][0]["message"]["content"], "Hello world!")

            code_h2, _, health2 = _http_json(port, "GET", "/health")
            self.assertEqual(code_h2, 200)
            self.assertTrue(health2["ready"])
            self.assertTrue(health2["engine_loaded"])
            self.assertEqual(health2["engine_state"], "loaded")
            self.assertEqual(health2["load_count"], 1)
            self.assertEqual(health2["unload_count"], 0)
            self.assertIsNotNone(ctx.worker.proc)
        finally:
            _stop_test_server(httpd, ctx, t)

    def test_idle_timeout_auto_unloads_and_reloads_seamlessly(self):
        import os

        httpd, ctx, t, port = _start_test_server(lazy_load=True, idle_timeout_sec=0.4)
        try:
            code, _, resp = _http_json(port, "POST", "/v1/chat/completions", {
                "model": "zako-test-model",
                "messages": [{"role": "user", "content": "first"}],
                "max_tokens": 4,
            })
            self.assertEqual(code, 200)
            self.assertEqual(resp["choices"][0]["message"]["content"], "Hello world!")
            self.assertEqual(ctx.load_count, 1)
            self.assertEqual(ctx.engine_state, "loaded")
            self.assertIsNotNone(ctx.worker.proc)
            first_pid = ctx.worker.proc.pid

            unloaded = self._wait_until(
                lambda: ctx.engine_state == "unloaded" and ctx.unload_count >= 1 and ctx.worker.proc is None,
                timeout=3.0,
            )
            self.assertTrue(unloaded, f"Engine did not auto-unload: state={ctx.engine_state} unloads={ctx.unload_count}")

            # Verify subprocess is terminated and reaped (no orphan/zombie)
            with self.assertRaises(ProcessLookupError):
                os.kill(first_pid, 0)

            code_h, _, health = _http_json(port, "GET", "/health")
            self.assertEqual(code_h, 200)
            self.assertTrue(health["ready"])
            self.assertFalse(health["engine_loaded"])
            self.assertEqual(health["engine_state"], "unloaded")
            self.assertGreaterEqual(health["unload_count"], 1)
            self.assertEqual(health["load_count"], 1)

            # Next request transparently reloads engine
            code2, _, resp2 = _http_json(port, "POST", "/v1/chat/completions", {
                "model": "zako-test-model",
                "messages": [{"role": "user", "content": "second"}],
                "max_tokens": 4,
            })
            self.assertEqual(code2, 200)
            self.assertEqual(resp2["choices"][0]["message"]["content"], "Hello world!")
            self.assertEqual(ctx.load_count, 2)
            self.assertEqual(ctx.engine_state, "loaded")
            self.assertIsNotNone(ctx.worker.proc)
            self.assertNotEqual(ctx.worker.proc.pid, first_pid)
        finally:
            _stop_test_server(httpd, ctx, t)

    def test_concurrent_cold_start_single_flight_and_inflight_blocks_unload(self):
        # Part 1: Concurrent requests on unloaded batch server trigger single-flight (load_count == 1)
        httpd, ctx, t, port = _start_test_server(
            lazy_load=True,
            idle_timeout_sec=0.6,
            startup_delay=0.2,
            batch_mode=True,
        )
        try:
            results: List[Tuple[int, Dict[str, Any]]] = []
            res_lock = threading.Lock()
            barrier = threading.Barrier(4)

            def _worker_req(idx: int) -> None:
                barrier.wait(timeout=5.0)
                code, _, data = _http_json(port, "POST", "/v1/chat/completions", {
                    "model": "zako-test-model",
                    "messages": [{"role": "user", "content": f"hello {idx}"}],
                    "max_tokens": 4,
                })
                with res_lock:
                    results.append((code, data))

            threads = [threading.Thread(target=_worker_req, args=(i,)) for i in range(4)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=10.0)

            self.assertEqual(len(results), 4)
            for code, data in results:
                self.assertEqual(code, 200)
                self.assertEqual(data["choices"][0]["message"]["content"], "Hello world!")
            self.assertEqual(ctx.load_count, 1)
            self.assertEqual(ctx.engine_state, "loaded")
        finally:
            _stop_test_server(httpd, ctx, t)

        # Part 2: Active in-flight request prevents idle unload until finished
        httpd2, ctx2, t2, port2 = _start_test_server(
            lazy_load=False,
            idle_timeout_sec=0.3,
            slow_delay=0.75,
        )
        try:
            req_done: List[int] = []

            def _slow_req() -> None:
                code, _, _ = _http_json(port2, "POST", "/v1/chat/completions", {
                    "model": "zako-test-model",
                    "messages": [{"role": "user", "content": "slow"}],
                    "max_tokens": 4,
                })
                req_done.append(code)

            th = threading.Thread(target=_slow_req)
            th.start()
            self.assertTrue(self._wait_until(lambda: ctx2.active_requests == 1, timeout=2.0))
            time.sleep(0.5)  # Exceeds idle_timeout_sec=0.3 while still in-flight
            code_h, _, health = _http_json(port2, "GET", "/health")
            self.assertEqual(code_h, 200)
            self.assertEqual(health["active_requests"], 1)
            self.assertEqual(health["engine_state"], "loaded")
            self.assertEqual(health["unload_count"], 0)
            self.assertEqual(health["idle_seconds"], 0.0)

            th.join(timeout=5.0)
            self.assertEqual(req_done, [200])

            # Now idle -> should auto-unload
            unloaded = self._wait_until(
                lambda: ctx2.engine_state == "unloaded" and ctx2.unload_count == 1,
                timeout=3.0,
            )
            self.assertTrue(unloaded)
        finally:
            _stop_test_server(httpd2, ctx2, t2)

    def test_manual_unload_and_load_endpoints(self):
        import os

        httpd, ctx, t, port = _start_test_server(
            lazy_load=False,
            idle_timeout_sec=0.0,
            slow_delay=0.5,
        )
        try:
            req_done: List[int] = []

            def _busy_req() -> None:
                code, _, _ = _http_json(port, "POST", "/v1/chat/completions", {
                    "model": "zako-test-model",
                    "messages": [{"role": "user", "content": "busy"}],
                    "max_tokens": 4,
                })
                req_done.append(code)

            th = threading.Thread(target=_busy_req)
            th.start()
            self.assertTrue(self._wait_until(lambda: ctx.active_requests == 1, timeout=2.0))

            # Unload while busy -> 409 Conflict
            code_busy, _, body_busy = _http_json(port, "POST", "/v1/engine/unload")
            self.assertEqual(code_busy, 409)
            self.assertEqual(body_busy["engine_state"], "loaded")
            self.assertEqual(body_busy["unload_count"], 0)

            th.join(timeout=5.0)
            self.assertEqual(req_done, [200])
            self.assertIsNotNone(ctx.worker.proc)
            pid1 = ctx.worker.proc.pid

            # Unload while idle -> 200 OK
            code_u, _, body_u = _http_json(port, "POST", "/v1/engine/unload")
            self.assertEqual(code_u, 200)
            self.assertEqual(body_u["engine_state"], "unloaded")
            self.assertFalse(body_u["engine_loaded"])
            self.assertEqual(body_u["unload_count"], 1)
            self.assertIsNone(ctx.worker.proc)
            with self.assertRaises(ProcessLookupError):
                os.kill(pid1, 0)

            # /health stays 200 OK ready=True after intentional unload
            code_h, _, health = _http_json(port, "GET", "/health")
            self.assertEqual(code_h, 200)
            self.assertTrue(health["ready"])
            self.assertFalse(health["engine_loaded"])
            self.assertEqual(health["engine_state"], "unloaded")

            # POST /v1/engine/load warms engine on demand
            code_l, _, body_l = _http_json(port, "POST", "/v1/engine/load")
            self.assertEqual(code_l, 200)
            self.assertEqual(body_l["engine_state"], "loaded")
            self.assertTrue(body_l["engine_loaded"])
            self.assertEqual(body_l["load_count"], 2)
            self.assertIsNotNone(ctx.worker.proc)

            # /v1/completions works cleanly after reload
            code_txt, _, resp_txt = _http_json(port, "POST", "/v1/completions", {
                "model": "zako-test-model",
                "prompt": "hi",
                "max_tokens": 4,
            })
            self.assertEqual(code_txt, 200)
            self.assertEqual(resp_txt["choices"][0]["text"], "Hello world!")
        finally:
            _stop_test_server(httpd, ctx, t)


class TestQwen4SamplingDefaultsAndThinkTemp(unittest.TestCase):
    def _make_ctx(self, default_sampling=None, cmd=None):
        worker = unittest.mock.MagicMock(spec=srv.EngineWorker)
        worker.cmd = cmd or ["./engines/zako/zako-core", "--serve-stdin"]
        return srv.ServerContext(
            model_id="zako-test-model",
            tokenizer=FakeTokenizer(),
            worker=worker,
            default_max_tokens=64,
            default_reasoning_effort="low",
            backend_desc="zako-core",
            max_seq=4096,
            default_sampling=default_sampling,
        )

    def test_thinking_on_and_off_defaults(self) -> None:
        ctx = self._make_ctx()
        # Thinking ON default: 1.0 / 0.95 / 20 / min_p=0.05 / presence_penalty=1.5
        on = ctx.resolve_sampling({}, is_thinking=True)
        self.assertEqual(on["temperature"], 1.0)
        self.assertEqual(on["top_p"], 0.95)
        self.assertEqual(on["top_k"], 20)
        self.assertEqual(on["min_p"], 0.05)
        self.assertEqual(on["presence_penalty"], 1.5)
        self.assertEqual(on["thinking_token_budget"], 65536)
        self.assertIsNone(on["think_temperature"])
        self.assertTrue(on["starts_in_think"])

        # Thinking OFF default: official Qwen4 non-thinking (0.7 / 0.80 / 20 / pres=1.5)
        off = ctx.resolve_sampling({}, is_thinking=False)
        self.assertEqual(off["temperature"], 0.7)
        self.assertEqual(off["top_p"], 0.80)
        self.assertEqual(off["top_k"], 20)
        self.assertEqual(off["min_p"], 0.0)
        self.assertEqual(off["presence_penalty"], 1.5)
        self.assertIsNone(off["think_temperature"])
        self.assertFalse(off["starts_in_think"])

    def test_explicit_caller_overrides_preserved(self) -> None:
        ctx = self._make_ctx()
        # Thinking ON with explicit overrides
        on_ov = ctx.resolve_sampling(
            {"temperature": 0.3, "top_p": 0.8, "top_k": 50, "min_p": 0.05},
            is_thinking=True,
        )
        self.assertEqual(on_ov["temperature"], 0.3)
        self.assertEqual(on_ov["top_p"], 0.8)
        self.assertEqual(on_ov["top_k"], 50)
        self.assertEqual(on_ov["min_p"], 0.05)

        # Thinking OFF with explicit overrides (non-zero temp)
        off_ov = ctx.resolve_sampling(
            {"temperature": 0.6, "top_p": 0.9, "top_k": 10, "min_p": 0.02},
            is_thinking=False,
        )
        self.assertEqual(off_ov["temperature"], 0.6)
        self.assertEqual(off_ov["top_p"], 0.9)
        self.assertEqual(off_ov["top_k"], 10)
        self.assertEqual(off_ov["min_p"], 0.02)

        # Explicit temperature=0.0 without think_temperature preserves greedy 0-DIFF contract
        greedy = ctx.resolve_sampling({"temperature": 0.0}, is_thinking=True)
        self.assertEqual(greedy["temperature"], 0.0)
        self.assertEqual(greedy["top_p"], 1.0)
        self.assertEqual(greedy["top_k"], 0)
        self.assertEqual(greedy["min_p"], 0.0)

    def test_think_temperature_phase_split_resolution_and_validation(self) -> None:
        ctx = self._make_ctx()
        # Phase-split: think_temperature=1.0, answer temperature=0.7
        ps = ctx.resolve_sampling(
            {"think_temperature": 1.0, "temperature": 0.7},
            is_thinking=True,
        )
        self.assertEqual(ps["think_temperature"], 1.0)
        self.assertEqual(ps["temperature"], 0.7)
        self.assertEqual(ps["top_p"], 0.95)
        self.assertEqual(ps["top_k"], 20)
        self.assertEqual(ps["min_p"], 0.05)
        self.assertEqual(ps["presence_penalty"], 1.5)
        self.assertTrue(ps["starts_in_think"])

        # Phase-split with greedy answer (temperature=0.0, think_temperature=1.0)
        ps_greedy = ctx.resolve_sampling(
            {"think_temp": 1.0, "temperature": 0.0},
            is_thinking=True,
        )
        self.assertEqual(ps_greedy["think_temperature"], 1.0)
        self.assertEqual(ps_greedy["temperature"], 0.0)
        self.assertEqual(ps_greedy["top_p"], 0.95)
        self.assertEqual(ps_greedy["top_k"], 20)

        # Thinking OFF ignores think_temperature
        ps_off = ctx.resolve_sampling(
            {"think_temperature": 1.0},
            is_thinking=False,
        )
        self.assertIsNone(ps_off["think_temperature"])
        self.assertEqual(ps_off["temperature"], 0.7)

        # Validation errors
        with self.assertRaises(ValueError):
            ctx.resolve_sampling({"think_temperature": -0.1}, is_thinking=True)
        with self.assertRaises(ValueError):
            ctx.resolve_sampling({"min_p": 1.5}, is_thinking=True)

        # Server default think_temperature via CLI/default_sampling
        ctx_def = self._make_ctx(default_sampling={"think_temperature": 1.0, "temperature": 0.7})
        ps_def = ctx_def.resolve_sampling({}, is_thinking=True)
        self.assertEqual(ps_def["think_temperature"], 1.0)
        self.assertEqual(ps_def["temperature"], 0.7)

    def test_worker_wire_formatting_for_phase_split_and_min_p(self) -> None:
        # Capture the exact GEN line sent over stdin to the worker subprocess.
        sent_lines = []

        class _FakeStdin:
            def write(self, data: str) -> None:
                sent_lines.append(data.strip())
            def flush(self) -> None:
                pass

        worker = srv.EngineWorker.__new__(srv.EngineWorker)
        worker.cmd = ["./engines/zako/zako-core", "--serve-stdin"]
        worker.default_mode = "nospec"
        worker.batch_mode = False
        worker._lazy_load = False
        worker._state_lock = threading.Lock()
        worker._busy = False
        worker._unloaded = False
        worker.startup_timeout_s = 5.0
        worker.request_timeout_s = 5.0
        worker.lock = threading.Lock()
        worker._lifecycle_lock = threading.Lock()
        worker._inflight_count = 0
        worker._last_used = 0.0
        worker._intentionally_unloaded = False
        worker._stop_ev = threading.Event()
        worker._stdout_buf = bytearray()
        worker.extra_env = {}
        worker.gpu_profile = "auto"
        worker.max_cpu_threads = None
        worker.proc = unittest.mock.MagicMock()
        worker.proc.poll.return_value = None
        worker.proc.stdin = _FakeStdin()
        worker.proc.stdout = unittest.mock.MagicMock()
        worker.proc.stdout.fileno.return_value = 999

        # Mock _read_line_fd to return DONE immediately.
        worker._read_line_fd = unittest.mock.MagicMock(return_value="DONE 1 1.0 1.0 1 1")

        # 1) Thinking ON default (1.0 / 0.95 / 20 / min_p=0.0): min_p omitted because 0.0
        list(worker.stream_tokens([1, 2], 8, [], sampling={
            "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
            "think_temperature": None, "starts_in_think": True,
        }))
        self.assertIn("temp=1", sent_lines[-1])
        self.assertIn("top_p=0.95", sent_lines[-1])
        self.assertIn("top_k=20", sent_lines[-1])
        self.assertNotIn("min_p=", sent_lines[-1])
        self.assertNotIn("think_temp=", sent_lines[-1])

        # 2) Thinking OFF default (0.0 greedy): no sampling flags emitted
        list(worker.stream_tokens([1, 2], 8, [], sampling={
            "temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
            "think_temperature": None, "starts_in_think": False,
        }))
        self.assertNotIn("temp=", sent_lines[-1])
        self.assertNotIn("think_temp=", sent_lines[-1])

        # 3) Phase-split: think_temperature=1.0, temperature=0.7, min_p=0.05
        list(worker.stream_tokens([1, 2], 8, [], sampling={
            "temperature": 0.7, "top_p": 0.95, "top_k": 20, "min_p": 0.05,
            "think_temperature": 1.0, "starts_in_think": True,
        }))
        self.assertIn("temp=0.7", sent_lines[-1])
        self.assertIn("top_p=0.95", sent_lines[-1])
        self.assertIn("top_k=20", sent_lines[-1])
        self.assertIn("min_p=0.05", sent_lines[-1])
        self.assertIn("think_temp=1", sent_lines[-1])
        self.assertIn("in_think=1", sent_lines[-1])

        # 4) Phase-split with greedy post-think (temp=0.0, think_temp=1.0)
        list(worker.stream_tokens([1, 2], 8, [], sampling={
            "temperature": 0.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
            "think_temperature": 1.0, "starts_in_think": True,
        }))
        self.assertIn("temp=0", sent_lines[-1])
        self.assertIn("think_temp=1", sent_lines[-1])
        self.assertIn("in_think=1", sent_lines[-1])

        # 5) thinking_token_budget forwards as think_budget=<N>; 0 omits it
        list(worker.stream_tokens([1, 2], 8, [], sampling={
            "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.05,
            "presence_penalty": 1.5, "thinking_token_budget": 65536, "starts_in_think": True,
        }))
        self.assertIn("think_budget=65536", sent_lines[-1])
        self.assertIn("min_p=0.05", sent_lines[-1])
        self.assertIn("pres=1.5", sent_lines[-1])

        list(worker.stream_tokens([1, 2], 8, [], sampling={
            "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.05,
            "presence_penalty": 1.5, "thinking_token_budget": 0, "starts_in_think": True,
        }))
        self.assertNotIn("think_budget=", sent_lines[-1])

    def test_stop_ids_qwen4_excludes_eos_gemma4_keeps_both(self) -> None:
        # Qwen4 drops STOP_TOKEN_EOS (248044) and keeps only STOP_TOKEN_IM_END (248046).
        qwen_ctx = self._make_ctx()
        self.assertFalse(qwen_ctx._is_gemma4)
        self.assertEqual(qwen_ctx.stop_ids, [srv.STOP_TOKEN_IM_END])
        self.assertNotIn(srv.STOP_TOKEN_EOS, qwen_ctx.stop_ids)

        # Gemma 4 keeps both <eos> (1) and <turn|> (106).
        class _FakeGemmaTok:
            def convert_tokens_to_ids(self, tok: str) -> int:
                return {"<turn|>": 106, "<eos>": 1, "<|channel>": 100, "<channel|>": 101}.get(tok, -1)

        gemma_ctx = srv.ServerContext(
            worker=unittest.mock.MagicMock(),
            tokenizer=_FakeGemmaTok(),
            model_id="gemma-4-26b-a4b-it",
            default_max_tokens=64,
            default_reasoning_effort="off",
            backend_desc="zako-core",
            max_seq=4096,
            resolved_family="gemma4",
        )
        self.assertTrue(gemma_ctx._is_gemma4)
        self.assertEqual(gemma_ctx.stop_ids, [1, 106])

    def test_thinking_token_budget_default_env_and_override(self) -> None:
        import os
        # Default is 65536 when env unset
        with unittest.mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ZAKO_THINKING_TOKEN_BUDGET", None)
            ctx = self._make_ctx()
            self.assertEqual(ctx.default_thinking_token_budget, 65536)
            self.assertEqual(ctx.resolve_sampling({}, is_thinking=True)["thinking_token_budget"], 65536)
            # Disabled when thinking is off
            self.assertEqual(ctx.resolve_sampling({}, is_thinking=False)["thinking_token_budget"], 0)
            # Per-request override and 0=disabled
            self.assertEqual(
                ctx.resolve_sampling({"thinking_token_budget": 4096}, is_thinking=True)["thinking_token_budget"],
                4096,
            )
            self.assertEqual(
                ctx.resolve_sampling({"thinking_token_budget": 0}, is_thinking=True)["thinking_token_budget"],
                0,
            )
            with self.assertRaises(ValueError):
                ctx.resolve_sampling({"thinking_token_budget": -1}, is_thinking=True)
            with self.assertRaises(ValueError):
                ctx.resolve_sampling({"thinking_token_budget": "bad"}, is_thinking=True)

        # Env override ZAKO_THINKING_TOKEN_BUDGET
        with unittest.mock.patch.dict(os.environ, {"ZAKO_THINKING_TOKEN_BUDGET": "16384"}):
            ctx_env = self._make_ctx()
            self.assertEqual(ctx_env.default_thinking_token_budget, 16384)
            self.assertEqual(ctx_env.resolve_sampling({}, is_thinking=True)["thinking_token_budget"], 16384)
            # Per-request still overrides env
            self.assertEqual(
                ctx_env.resolve_sampling({"thinking_token_budget": 2048}, is_thinking=True)["thinking_token_budget"],
                2048,
            )



class TestPrefixCacheAndService(unittest.TestCase):
    def test_parse_done_kv_extras_variants(self) -> None:
        self.assertEqual(srv._parse_done_kv_extras(["DONE", "4", "100.0", "25.0", "1.5"], 1), {})
        e1 = srv._parse_done_kv_extras(["DONE", "4", "100.0", "25.0", "1.5", "start=64", "cache_hit=1"], 1)
        self.assertEqual(e1["cached_tokens"], 64)
        self.assertTrue(e1["cache_hit"])

        e2 = srv._parse_done_kv_extras(["DONE", "4", "100.0", "25.0", "1.5", "cache_hit=48"], 1)
        self.assertEqual(e2["cached_tokens"], 48)
        self.assertTrue(e2["cache_hit"])

        e3 = srv._parse_done_kv_extras(["DONE", "4", "100.0", "25.0", "1.5", "cached_tokens=128"], 1)
        self.assertEqual(e3["cached_tokens"], 128)
        self.assertTrue(e3["cache_hit"])

        e4 = srv._parse_done_kv_extras(["DONE", "4", "100.0", "25.0", "1.5", "cache_hit=0"], 1)
        self.assertEqual(e4["cached_tokens"], 0)
        self.assertFalse(e4["cache_hit"])

    def test_prefix_cache_tracker_multi_session_lru_and_restart_invalidation(self) -> None:
        tracker = srv.PrefixCacheTracker(max_entries=2, min_prefix_tokens=1, enabled=True)

        # Session A cold miss
        self.assertEqual(tracker.observe([1, 2, 3, 4]), 0)
        # Session B cold miss
        self.assertEqual(tracker.observe([10, 20, 30]), 0)
        # Session A turn 2 hits shared prefix and refreshes A as MRU
        self.assertEqual(tracker.observe([1, 2, 3, 4, 5, 6]), 4)
        # Session C inserts and evicts Session B (LRU), keeping Session A
        self.assertEqual(tracker.observe([100, 200]), 0)
        snap = tracker.snapshot()
        self.assertEqual(snap["hits"], 1)
        self.assertEqual(snap["misses"], 3)
        self.assertEqual(snap["cached_tokens_total"], 4)
        self.assertEqual(snap["entries"], 2)
        self.assertEqual(snap["max_entries"], 2)
        self.assertGreaterEqual(snap["evictions"], 1)

        # Session B was evicted -> miss
        self.assertEqual(tracker.observe([10, 20, 30, 40]), 0)

        # Authoritative engine_cached_tokens overrides local estimate and clamps to prompt length
        self.assertEqual(tracker.observe([10, 20, 30, 40, 50], engine_cached_tokens=99), 5)
        self.assertEqual(tracker.snapshot()["last_cached_tokens"], 5)

        # Engine restart invalidates cached LRU entries
        self.assertEqual(tracker.observe([10, 20, 30, 40, 50], worker_restarts=1), 0)

    def test_chat_and_completions_usage_cached_tokens_sync_and_sse(self) -> None:
        httpd, ctx, t, port = _start_test_server(max_queue=4, max_seq=256)
        try:
            # 1) Chat non-streaming Turn 1 (cold) -> cached_tokens == 0
            sys_msg = {"role": "system", "content": "You are a helpful coding assistant."}
            c1, _, r1 = _http_json(port, "POST", "/v1/chat/completions", {
                "model": "zako-test-model",
                "messages": [sys_msg, {"role": "user", "content": "hello world"}],
                "max_tokens": 4,
            })
            self.assertEqual(c1, 200)
            self.assertIn("prompt_tokens_details", r1["usage"])
            self.assertEqual(r1["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

            # 2) Chat non-streaming Turn 2 (shared prefix) -> cached_tokens > 0
            c2, _, r2 = _http_json(port, "POST", "/v1/chat/completions", {
                "model": "zako-test-model",
                "messages": [
                    sys_msg,
                    {"role": "user", "content": "hello world"},
                    {"role": "assistant", "content": "hi"},
                    {"role": "user", "content": "follow up"},
                ],
                "max_tokens": 4,
            })
            self.assertEqual(c2, 200)
            self.assertGreater(r2["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
            self.assertLessEqual(
                r2["usage"]["prompt_tokens_details"]["cached_tokens"],
                r2["usage"]["prompt_tokens"],
            )

            # 3) Chat streaming SSE with include_usage=True on shared prefix -> cached_tokens > 0
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
            try:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps({
                        "model": "zako-test-model",
                        "messages": [sys_msg, {"role": "user", "content": "hello world"}],
                        "max_tokens": 4,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                raw = resp.read().decode("utf-8")
            finally:
                conn.close()
            events = [
                json.loads(line[6:])
                for line in raw.splitlines()
                if line.startswith("data: ") and line[6:].strip() != "[DONE]"
            ]
            self.assertIn("usage", events[-1])
            self.assertGreater(events[-1]["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

            # 4) /v1/completions non-streaming + SSE include_usage
            ct1, _, rt1 = _http_json(port, "POST", "/v1/completions", {
                "model": "zako-test-model",
                "prompt": "unique completion prefix alpha beta gamma",
                "max_tokens": 3,
            })
            self.assertEqual(ct1, 200)
            self.assertIn("prompt_tokens_details", rt1["usage"])

            conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
            try:
                conn2.request(
                    "POST",
                    "/v1/completions",
                    body=json.dumps({
                        "model": "zako-test-model",
                        "prompt": "unique completion prefix alpha beta gamma delta",
                        "max_tokens": 3,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                resp2 = conn2.getresponse()
                self.assertEqual(resp2.status, 200)
                raw2 = resp2.read().decode("utf-8")
            finally:
                conn2.close()
            events2 = [
                json.loads(line[6:])
                for line in raw2.splitlines()
                if line.startswith("data: ") and line[6:].strip() != "[DONE]"
            ]
            self.assertIn("usage", events2[-1])
            self.assertGreater(events2[-1]["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

            # 5) /health exposes prefix_cache counters
            ch, _, health = _http_json(port, "GET", "/health")
            self.assertEqual(ch, 200)
            pc = health["prefix_cache"]
            self.assertTrue(pc["enabled"])
            self.assertGreaterEqual(pc["hits"], 3)
            self.assertGreaterEqual(pc["misses"], 1)
            self.assertGreater(pc["cached_tokens_total"], 0)
            self.assertGreater(pc["hit_rate"], 0.0)
            self.assertGreaterEqual(pc["entries"], 1)
        finally:
            _stop_test_server(httpd, ctx, t)

    def test_worker_done_line_parses_engine_cached_tokens(self) -> None:
        worker = srv.EngineWorker.__new__(srv.EngineWorker)
        worker.cmd = ["zako-core", "--serve-stdin"]
        worker.default_mode = "hybrid"
        worker.batch_mode = False
        worker.lock = threading.Lock()
        worker.restarts = 0
        worker.request_timeout_s = 30.0
        worker._stdout_buf = bytearray()
        worker.proc = unittest.mock.MagicMock()
        worker.proc.poll.return_value = None
        worker.proc.stdin = unittest.mock.MagicMock()
        worker.proc.stdout = unittest.mock.MagicMock()
        worker.proc.stdout.fileno.return_value = 999
        worker._read_line_fd = unittest.mock.MagicMock(
            side_effect=["T 42", "DONE 1 120.0 35.0 2.5 start=64 cache_hit=1"]
        )
        events = list(worker.stream_tokens([1] * 80, 4, []))
        self.assertEqual(events[-1][0], "done")
        self.assertEqual(events[-1][1]["cached_tokens"], 64)
        self.assertTrue(events[-1][1]["cache_hit"])

    def test_systemd_user_service_template_present(self) -> None:
        svc = Path(__file__).resolve().parent.parent / "deploy" / "zako-serve.service"
        self.assertTrue(svc.is_file(), f"missing {svc}")
        txt = svc.read_text(encoding="utf-8")
        self.assertIn("[Unit]", txt)
        self.assertIn("[Service]", txt)
        self.assertIn("[Install]", txt)
        self.assertIn("ZAKO_PROFILE", txt)
        self.assertIn("OMP_NUM_THREADS", txt)
        self.assertIn("ZAKO_UV_BIN=/usr/bin/uv", txt)
        self.assertIn('"${ZAKO_UV_BIN:-/usr/bin/uv}" run', txt)
        self.assertIn("UMask=0077", txt)
        self.assertIn("Restart=on-failure", txt)

    def test_systemd_cluster_unit_templates_present(self) -> None:
        deploy_dir = Path(__file__).resolve().parent.parent / "deploy"

        gw_svc = deploy_dir / "zako-gateway.service"
        self.assertTrue(gw_svc.is_file(), f"missing {gw_svc}")
        gw_txt = gw_svc.read_text(encoding="utf-8")
        for token in (
            "[Unit]",
            "[Service]",
            "[Install]",
            "serve_gateway.py",
            "ZAKO_USAGE_FLUSH_INTERVAL=10.0",
            "CUDA_CACHE_DISABLE=1",
            "CUDA_CACHE_PATH=/dev/shm/zako-cuda-cache",
            "Restart=on-failure",
        ):
            self.assertIn(token, gw_txt)

        wk_svc = deploy_dir / "zako-worker.service"
        self.assertTrue(wk_svc.is_file(), f"missing {wk_svc}")
        wk_txt = wk_svc.read_text(encoding="utf-8")
        for token in (
            "[Unit]",
            "[Service]",
            "[Install]",
            "serve_zako.py",
            "--gateway-url",
            "CUDA_CACHE_DISABLE=1",
            "CUDA_CACHE_PATH=/dev/shm/zako-cuda-cache",
            "Restart=on-failure",
        ):
            self.assertIn(token, wk_txt)

class TestStreamingToolCallParser(unittest.TestCase):
    """Unit & SSE integration tests for incremental StreamingToolCallParser + keepalives."""

    @staticmethod
    def _collect_args(deltas: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
        """Reconstruct OpenAI streaming tool_calls deltas by index."""
        acc: Dict[int, Dict[str, Any]] = {}
        for d in deltas:
            for tc in d.get("tool_calls", []):
                idx = tc["index"]
                if idx not in acc:
                    acc[idx] = {
                        "id": tc.get("id"),
                        "type": tc.get("type"),
                        "name": (tc.get("function") or {}).get("name", ""),
                        "arguments": "",
                        "chunk_count": 0,
                    }
                else:
                    if tc.get("id") is not None:
                        acc[idx]["id"] = tc["id"]
                    if (tc.get("function") or {}).get("name"):
                        acc[idx]["name"] += tc["function"]["name"]
                arg_piece = (tc.get("function") or {}).get("arguments", "")
                acc[idx]["arguments"] += arg_piece
                acc[idx]["chunk_count"] += 1
        return acc

    def test_large_multichunk_write_file_streams_incrementally_and_matches_batch_parser(self) -> None:
        tools = [{
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                },
            },
        }]
        file_content = (
            '#!/usr/bin/env python3\n'
            '"""Quotes: "double" and \'single\', backslash: C:\\Users\\zako\\test."""\n'
            'GREETING = "សួស្តី こんにちは 🚀"\n'
            'def compute(x):\n'
            '    return f"line1\\nline2\\t{x}"\n'
            + "\n".join(f"row_{i} = \"val_{i}\"" for i in range(25))
        )
        body = (
            "<function=write_file>\n"
            "<parameter=path>\n/tmp/demo_module.py\n</parameter>\n"
            f"<parameter=content>\n{file_content}\n</parameter>\n"
            "</function>"
        )
        expected = srv.parse_qwen4_tool_call(body, tools)
        assert expected is not None
        expected_args = json.loads(expected["function"]["arguments"])

        # Stream in 7-char chunks to split tags, escapes, newlines, and unicode boundaries
        parser = srv.StreamingToolCallParser(index=0, tools=tools)
        deltas: List[Dict[str, Any]] = []
        for i in range(0, len(body), 7):
            deltas.extend(parser.feed(body[i : i + 7]))
        final_deltas, parsed = parser.finish()
        deltas.extend(final_deltas)

        self.assertIsNotNone(parsed)
        assert parsed is not None
        acc = self._collect_args(deltas)
        self.assertIn(0, acc)
        # Must emit many incremental chunks mid-stream, not a single buffered blob
        self.assertGreater(acc[0]["chunk_count"], 15)
        self.assertEqual(acc[0]["name"], "write_file")
        self.assertEqual(acc[0]["id"], parsed["id"])
        self.assertEqual(acc[0]["arguments"], parsed["function"]["arguments"])
        decoded = json.loads(acc[0]["arguments"])
        self.assertEqual(decoded, expected_args)
        self.assertEqual(decoded["path"], "/tmp/demo_module.py")
        self.assertEqual(decoded["content"], file_content)

        # Also verify 1-char-at-a-time streaming with CRLF around </parameter>
        crlf_body = (
            "<function=write_file>"
            "<parameter=path>\r\n/tmp/a.txt\r\n</parameter>"
            "<parameter=content>\r\nhello \"world\"\\path\r\nline2\r\n</parameter>"
            "</function>"
        )
        p1 = srv.StreamingToolCallParser(index=0, tools=tools)
        d1: List[Dict[str, Any]] = []
        for ch in crlf_body:
            d1.extend(p1.feed(ch))
        fd1, parsed1 = p1.finish()
        d1.extend(fd1)
        assert parsed1 is not None
        exp1 = srv.parse_qwen4_tool_call(crlf_body, tools)
        assert exp1 is not None
        self.assertEqual(json.loads(self._collect_args(d1)[0]["arguments"]), json.loads(exp1["function"]["arguments"]))

    def test_typed_parameters_coerce_and_produce_valid_json(self) -> None:
        tools = [{
            "type": "function",
            "function": {
                "name": "run_query",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sql": {"type": "string"},
                        "limit": {"type": "integer"},
                        "threshold": {"type": "number"},
                        "dry_run": {"type": "boolean"},
                        "tags": {"type": "array"},
                        "meta": {"type": "object"},
                    },
                },
            },
        }]
        body = (
            "<function=run_query>\n"
            "<parameter=sql>\nSELECT * FROM items WHERE name = \"a\"\n</parameter>\n"
            "<parameter=limit>\n42\n</parameter>\n"
            "<parameter=threshold>\n0.875\n</parameter>\n"
            "<parameter=dry_run>\ntrue\n</parameter>\n"
            "<parameter=tags>\n[\"fast\", \"v1\", 3]\n</parameter>\n"
            "<parameter=meta>\n{\"env\": \"prod\", \"retries\": 2}\n</parameter>\n"
            "</function>"
        )
        expected = srv.parse_qwen4_tool_call(body, tools)
        assert expected is not None

        parser = srv.StreamingToolCallParser(index=0, tools=tools)
        deltas: List[Dict[str, Any]] = []
        for i in range(0, len(body), 5):
            deltas.extend(parser.feed(body[i : i + 5]))
        fd, parsed = parser.finish()
        deltas.extend(fd)
        assert parsed is not None

        acc = self._collect_args(deltas)
        decoded = json.loads(acc[0]["arguments"])
        self.assertEqual(decoded, json.loads(expected["function"]["arguments"]))
        self.assertIs(decoded["dry_run"], True)
        self.assertEqual(decoded["limit"], 42)
        self.assertAlmostEqual(decoded["threshold"], 0.875)
        self.assertEqual(decoded["tags"], ["fast", "v1", 3])
        self.assertEqual(decoded["meta"], {"env": "prod", "retries": 2})

    def test_empty_arg_tool_call_produces_empty_json_object(self) -> None:
        parser = srv.StreamingToolCallParser(index=0, tools=None)
        deltas = parser.feed("<function=ping>")
        deltas.extend(parser.feed("</function>"))
        fd, parsed = parser.finish()
        deltas.extend(fd)
        assert parsed is not None
        acc = self._collect_args(deltas)
        self.assertEqual(acc[0]["name"], "ping")
        self.assertEqual(acc[0]["arguments"], "{}")
        self.assertEqual(json.loads(acc[0]["arguments"]), {})
        self.assertEqual(parsed["function"]["arguments"], "{}")

    def test_raw_json_fallback_parser(self) -> None:
        body = '{"name":"get_weather","arguments":{"city":"Tokyo"}}'
        parser = srv.StreamingToolCallParser(index=0, tools=None)
        deltas: List[Dict[str, Any]] = []
        for i in range(0, len(body), 6):
            # Must not emit partial deltas while buffering raw JSON
            self.assertEqual(parser.feed(body[i : i + 6]), [])
        fd, parsed = parser.finish()
        deltas.extend(fd)
        assert parsed is not None
        acc = self._collect_args(deltas)
        self.assertEqual(acc[0]["name"], "get_weather")
        self.assertEqual(json.loads(acc[0]["arguments"]), {"city": "Tokyo"})

    def test_sse_streaming_multiple_tool_calls_raw_json_and_keepalive(self) -> None:
        class PieceTokenizer:
            SPECIALS = {
                "<|im_end|>": srv.STOP_TOKEN_IM_END,
                "<|endoftext|>": srv.STOP_TOKEN_EOS,
                "<think>": srv.TOK_THINK_START,
                "</think>": srv.TOK_THINK_END,
                "<tool_call>": srv.TOK_TOOL_CALL_START,
                "</tool_call>": srv.TOK_TOOL_CALL_END,
            }

            def __init__(self, pieces: Dict[int, str]) -> None:
                self.pieces = pieces

            def convert_tokens_to_ids(self, tok_str: str) -> int:
                return self.SPECIALS.get(tok_str, -1)

            def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
                return [1, 2, 3]

            def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
                return "".join(self.pieces.get(tid, "") for tid in ids)

            def apply_chat_template(self, messages: List[Dict[str, Any]], **kwargs: Any) -> List[int]:
                return [1, 2, 3]

        class ScriptedWorker:
            def __init__(self, seq: List[Tuple[int, float]]) -> None:
                self.seq = seq
                self.batch_mode = False
                self.restarts = 0

            def is_ready(self) -> bool:
                return True

            def backend_status(self) -> str:
                return "ready"

            def stop(self) -> None:
                pass

            def stream_tokens(self, prompt_ids, max_new, stop_ids, **kwargs):
                for tid, delay in self.seq:
                    if delay > 0:
                        time.sleep(delay)
                    yield ("tokens", [tid])
                yield ("done", {"completion_tokens": len(self.seq), "prefill_tps": 100.0, "decode_tps": 50.0})

        # Scenario 1: Two <tool_call> blocks (1 XML multi-chunk + 1 raw JSON fallback with slow tokens -> keepalive)
        pieces: Dict[int, str] = {
            100: "<function=write_file>",
            101: "<parameter=path>\n/tmp/x.py\n</parameter>",
            102: "<parameter=content>\n",
            103: "alpha_line_0123456789\n",
            104: "beta_line_\"quoted\"_0123456789\n",
            105: "gamma_line_end\n</parameter></function>",
            # Raw JSON fallback tokens (slow to trigger SSE keepalive)
            200: '{"name":"get_weather",',
            201: '"arguments":',
            202: '{"city":"Tokyo"}}',
        }
        seq: List[Tuple[int, float]] = [
            (srv.TOK_TOOL_CALL_START, 0.0),
            (100, 0.0),
            (101, 0.0),
            (102, 0.0),
            (103, 0.0),
            (104, 0.0),
            (105, 0.0),
            (srv.TOK_TOOL_CALL_END, 0.0),
            (srv.TOK_TOOL_CALL_START, 0.0),
            (200, 0.03),
            (201, 0.04),
            (202, 0.04),
            (srv.TOK_TOOL_CALL_END, 0.0),
            (srv.STOP_TOKEN_IM_END, 0.0),
        ]
        ctx = srv.ServerContext(
            worker=ScriptedWorker(seq),
            tokenizer=PieceTokenizer(pieces),
            model_id="zako-stream-tc-test",
            default_reasoning_effort="off",
            default_max_tokens=64,
            backend_desc="scripted",
        )
        httpd = srv.ZakoHTTPServer(("127.0.0.1", 0), srv.make_handler(ctx, keepalive_interval_s=0.05))
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
            body = json.dumps({
                "model": "zako-stream-tc-test",
                "messages": [{"role": "user", "content": "do two tools"}],
                "stream": True,
            }).encode("utf-8")
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            raw = resp.read().decode("utf-8")
            conn.close()
        finally:
            ctx.begin_shutdown()
            httpd.shutdown()
            httpd.server_close()
            t.join(timeout=3.0)

        # Verify SSE keepalive comment was emitted while raw JSON was buffering
        self.assertIn(": keepalive", raw)

        data_lines = [ln[6:] for ln in raw.splitlines() if ln.startswith("data: ")]
        self.assertEqual(data_lines[-1], "[DONE]")
        events = [json.loads(x) for x in data_lines[:-1]]
        deltas = [c["delta"] for ev in events for c in ev.get("choices", []) if c.get("delta")]
        acc = self._collect_args(deltas)

        self.assertEqual(sorted(acc.keys()), [0, 1])
        self.assertNotEqual(acc[0]["id"], acc[1]["id"])
        self.assertEqual(acc[0]["name"], "write_file")
        self.assertGreater(acc[0]["chunk_count"], 3)
        self.assertEqual(
            json.loads(acc[0]["arguments"]),
            {
                "path": "/tmp/x.py",
                "content": 'alpha_line_0123456789\nbeta_line_"quoted"_0123456789\ngamma_line_end',
            },
        )
        self.assertEqual(acc[1]["name"], "get_weather")
        self.assertEqual(json.loads(acc[1]["arguments"]), {"city": "Tokyo"})
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "tool_calls")


class TestDefaultContextAndMaxTokens(unittest.TestCase):
    """Enforce canonical Qwen4 (131072 ctx / 32768 max_tokens) and Gemma4 (65536 ctx) defaults."""

    def test_canonical_constants_and_presets(self) -> None:
        import model_registry
        from zako_serving import model_configs

        self.assertEqual(model_registry.QWEN4_DEFAULT_MAX_CTX, 131072)
        self.assertEqual(model_registry.QWEN4_DEFAULT_MAX_TOKENS, 32768)
        self.assertEqual(model_registry.GEMMA4_DEFAULT_MAX_CTX, 65536)

        self.assertEqual(serving_configuration.DEFAULT_QWEN4_MAX_CTX, 131072)
        self.assertEqual(serving_configuration.DEFAULT_QWEN4_MAX_TOKENS, 32768)
        self.assertEqual(serving_configuration.DEFAULT_MAX_TOKENS, 32768)
        self.assertEqual(serving_configuration.DEFAULT_GEMMA4_MAX_CTX, 65536)

        presets = {p["model_id"]: p for p in model_configs.DEFAULT_MODEL_PRESETS}
        self.assertEqual(presets["qwen4-35b-a3b"]["max_ctx"], 131072)
        self.assertEqual(presets["qwen4-35b-a3b"]["max_tokens"], 32768)
        self.assertEqual(presets["gemma-4-26b-a4b-it"]["max_ctx"], 65536)

    def test_launch_script_defaults(self) -> None:
        launch = (Path(__file__).resolve().parent.parent / "scripts" / "launch.sh").read_text(encoding="utf-8")
        self.assertIn('MAX_SEQ="${MAX_SEQ:-131072}"', launch)
        self.assertIn('MAX_TOKENS="${MAX_TOKENS:-32768}"', launch)
        self.assertIn('MAX_SEQ_GB10:-131072', launch)
        self.assertIn('MAX_TOKENS_GB10:-32768', launch)
        self.assertIn('MAX_SEQ_LAMQ14:-131072', launch)
        self.assertNotIn('MAX_SEQ_LAMQ14:-32768', launch)
        self.assertIn('GEMMA4_MAX_SEQ="${GEMMA4_MAX_SEQ:-65536}"', launch)

    def test_pool_direct_engine_default_ctx_and_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tok_dir = root / "tok"
            tok_dir.mkdir()
            (tok_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            with unittest.mock.patch.object(srv, "load_qwen4_tokenizer", return_value=unittest.mock.MagicMock()):
                router = srv.build_pool_from_config(
                    [
                        {
                            "model_id": "qwen4-def",
                            "engine": "/bin/zako-core",
                            "model": "/tmp/q.q4iq",
                            "tokenizer": str(tok_dir),
                            "lazy_load": True,
                        },
                        {
                            "model_id": "gemma4-def",
                            "engine": "/bin/zako-gemma4",
                            "model": "/tmp/g.g4fp4",
                            "tokenizer": str(tok_dir),
                            "track": "gemma4",
                            "family": "gemma4-26b-a4b",
                            "kv": "fp8",
                            "lazy_load": True,
                        },
                        {
                            "model_id": "qwen4-ovr",
                            "engine": "/bin/zako-core",
                            "model": "/tmp/q2.q4iq",
                            "tokenizer": str(tok_dir),
                            "max_seq": 262144,
                            "max_tokens": 16384,
                            "lazy_load": True,
                        },
                    ],
                    repo_root=root,
                    models_dir=root,
                )
            q_ctx = router.contexts["qwen4-def"]
            g_ctx = router.contexts["gemma4-def"]
            o_ctx = router.contexts["qwen4-ovr"]
            self.assertEqual(q_ctx.max_seq, 131072)
            self.assertEqual(q_ctx.default_max_tokens, 32768)
            self.assertEqual(g_ctx.max_seq, 65536)
            self.assertEqual(o_ctx.max_seq, 262144)
            self.assertEqual(o_ctx.default_max_tokens, 16384)


if __name__ == "__main__":
    unittest.main()


def test_sm120_unify_core_env_toggle_and_vram_budget(tmp_path: Path, monkeypatch) -> None:
    """ZAKO_UNIFY_SM120_CORE=1 switches sm_120a from lamq14 to unified zako-core with --vram-budget."""
    from zako_serving.configuration import build_default_engine_cmd, track_for_gpu_profile

    assert track_for_gpu_profile("sm_120a", env={}) == "lamq14"
    assert track_for_gpu_profile("sm_120a", env={"ZAKO_UNIFY_SM120_CORE": "1"}) == "core"

    repo = tmp_path / "repo"
    models = tmp_path / "models"
    (repo / "profiles").mkdir(parents=True)
    models.mkdir(parents=True)
    (repo / "zako-core").write_text("#!/bin/sh\n")
    (repo / "zako-core").chmod(0o755)
    (repo / "zako-lamq14").write_text("#!/bin/sh\n")
    (repo / "zako-lamq14").chmod(0o755)
    (repo / "profiles" / "expert_profile_q4ep.bin").write_bytes(b"Q4EP")
    (models / "Cyber-Q4_K_M").mkdir()
    (models / "Cyber-Q4_K_M" / "qwen4_q4km.q4iq").write_bytes(b"Q4IQ")

    monkeypatch.setattr(
        "zako_serving.configuration.detect_nvidia_gpu",
        lambda: ("NVIDIA GeForce RTX 5070 Ti", 16303, 12),
    )
    monkeypatch.setenv("ZAKO_UNIFY_SM120_CORE", "1")
    cmd, desc = build_default_engine_cmd(
        repo_root=repo,
        models_dir=models,
        track="auto",
        prec_flag="--fp6",
        max_seq=131072,
        kv_mode="int8",
        expert_profile=None,
        vram_target_mib=14336.0,
        max_slots=2,
        env={"ZAKO_UNIFY_SM120_CORE": "1"},
    )
    assert Path(cmd[0]).name == "zako-core"
    assert "--vram-budget" in cmd and cmd[cmd.index("--vram-budget") + 1] == "14336"
    assert "--serve-batch" in cmd and "--max-slots" in cmd and cmd[cmd.index("--max-slots") + 1] == "2"
    assert "--expert-profile" in cmd
    assert "core" in desc
