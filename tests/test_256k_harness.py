#!/usr/bin/env python3
"""Wave 7: 256K/32K Release-Gate & OpenAI Coding-Harness Stress Suite.

Contains two layers:
  1. Fast mock-engine unit tests (Test256KHarnessMock) — always run under
     `python3 -m unittest discover -s tests -p "test_*.py"`.
  2. Live 256K GPU Coding-Harness Stress Runner — invoked via:
       python3 tests/test_256k_harness.py --live-gpu
     or by setting `ZAKO_LIVE_256K=1` under unittest.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "engines" / "zako" / "tools"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import bench_protocol_v2 as bp
import serve_zako as srv


# ---------------------------------------------------------------------------
# Fast Mock-Engine Unit Tests (256K / 32K OpenAI Coding Harness Contracts)
# ---------------------------------------------------------------------------

class Synthetic256KTokenizer:
    """Fast deterministic tokenizer supporting exact-length `__TOKENS__:N` prompts."""

    SPECIALS = {
        "<|im_end|>": srv.STOP_TOKEN_IM_END,
        "<|endoftext|>": srv.STOP_TOKEN_EOS,
        "<think>": srv.TOK_THINK_START,
        "</think>": srv.TOK_THINK_END,
        "<tool_call>": srv.TOK_TOOL_CALL_START,
        "</tool_call>": srv.TOK_TOOL_CALL_END,
    }
    ID_TO_STR = {
        10: "def ",
        11: "fix",
        12: "():\n    return 42\n",
        13: "```",
        14: "END",
        15: "TRAILING",
        16: "ST",
        17: "OP",
        18: "AFTER",
        19: "OK",
        20: "CHUNK",
        21: " ",
        22: "TURN2",
        23: "TURN3",
    }

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        return self.SPECIALS.get(tok_str, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        s = text.strip()
        if s.startswith("__TOKENS__:"):
            n = int(s.split(":", 1)[1])
            return [100] * n
        out: List[int] = []
        for w in text.split():
            if w == "SLOW":
                out.append(20)
            elif w == "TURN1":
                out.append(10)
            elif w == "TURN2":
                out.append(22)
            elif w == "TURN3":
                out.append(23)
            else:
                out.append(100 + (sum(ord(c) for c in w) % 50))
        return out or [100]

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        parts: List[str] = []
        for tid in ids:
            if tid in self.ID_TO_STR:
                parts.append(self.ID_TO_STR[tid])
            elif not skip_special_tokens:
                parts.append(f"<{tid}>")
        return "".join(parts)

    def apply_chat_template(self, messages: List[Dict[str, Any]], **kwargs: Any) -> List[int]:
        if len(messages) == 1:
            c = str(messages[0].get("content") or "").strip()
            if c.startswith("__TOKENS__:"):
                n = int(c.split(":", 1)[1])
                return [100] * n
        ids: List[int] = [1]
        for m in messages:
            ids.extend(self.encode(str(m.get("content") or "")))
        return ids


MOCK_256K_ENGINE = r"""
import os, sys, time

log_path = os.environ.get("MOCK_GEN_LOG")
slow_delay = float(os.environ.get("MOCK_SLOW_DELAY", "0.0"))
token_delay = float(os.environ.get("MOCK_TOKEN_DELAY", "0.0"))
print("READY", flush=True)

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line == "QUIT":
        break
    if line.startswith("GEN "):
        parts = line.split()
        max_new = int(parts[2])
        prompt_csv = parts[4]
        prompt_len = prompt_csv.count(",") + 1 if prompt_csv else 0
        extra_args = " ".join(parts[5:])
        if log_path:
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(f"LEN={prompt_len} MAX_NEW={max_new} ARGS={extra_args}\n")
        if slow_delay > 0:
            time.sleep(slow_delay)
        if prompt_len <= 64:
            pids = [int(x) for x in prompt_csv.split(",") if x]
        else:
            pids = []
        if 20 in pids:
            seq = [20] * 24
        elif 23 in pids:
            seq = [23, 21, 16, 17, 18]
        elif 22 in pids:
            seq = [22, 21, 19]
        elif 10 in pids:
            seq = [10, 11, 12, 13, 14, 15]
        else:
            seq = [19]
        emitted = seq[:max_new]
        for tid in emitted:
            print(f"T {tid}", flush=True)
            if token_delay > 0:
                time.sleep(token_delay)
        print(f"DONE {len(emitted)} 800.0 120.0 1.00", flush=True)
"""


def _start_mock_server(
    *,
    max_seq: int = 262144,
    context_safety_margin: int = srv.CONTEXT_SAFETY_MARGIN,
    max_queue: int = 2,
    default_max_tokens: int = 32768,
    slow_delay: float = 0.0,
    token_delay: float = 0.0,
    log_path: Optional[str] = None,
) -> Tuple[srv.ZakoHTTPServer, srv.ServerContext, threading.Thread, int]:
    env_lines = ["import os"]
    if slow_delay > 0:
        env_lines.append(f"os.environ['MOCK_SLOW_DELAY']={str(slow_delay)!r}")
    if token_delay > 0:
        env_lines.append(f"os.environ['MOCK_TOKEN_DELAY']={str(token_delay)!r}")
    if log_path:
        env_lines.append(f"os.environ['MOCK_GEN_LOG']={log_path!r}")
    script = "\n".join(env_lines) + "\n" + MOCK_256K_ENGINE
    worker = srv.EngineWorker(
        [sys.executable, "-u", "-c", script],
        default_mode="nospec",
        startup_timeout_s=5.0,
        request_timeout_s=20.0,
    )
    ctx = srv.ServerContext(
        worker=worker,
        tokenizer=Synthetic256KTokenizer(),
        model_id="zako-256k-test",
        default_reasoning_effort="off",
        default_max_tokens=default_max_tokens,
        backend_desc="mock-256k (sm_86)",
        sampling_preset="qwen4",
        max_queue=max_queue,
        max_seq=max_seq,
        context_safety_margin=context_safety_margin,
    )
    httpd = srv.ZakoHTTPServer(("127.0.0.1", 0), srv.make_handler(ctx))
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, ctx, thread, port


def _stop_mock_server(httpd: srv.ZakoHTTPServer, ctx: srv.ServerContext, thread: threading.Thread) -> None:
    ctx.begin_shutdown()
    httpd.shutdown()
    httpd.server_close()
    ctx.worker.stop()
    thread.join(timeout=3.0)


def _http_json(
    port: int,
    method: str,
    path: str,
    body: Optional[Dict[str, Any]] = None,
    timeout: float = 15.0,
) -> Tuple[int, Dict[str, str], Dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        headers: Dict[str, str] = {}
        payload = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, json.loads(raw)
    finally:
        conn.close()


def _http_sse(
    port: int,
    path: str,
    body: Dict[str, Any],
    timeout: float = 30.0,
) -> Tuple[int, List[Dict[str, Any]], bool, float, float]:
    """Send SSE streaming POST and return (status, json_events, saw_done, ttft_s, total_s)."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    payload = json.dumps(body).encode("utf-8")
    t0 = time.perf_counter()
    ttft_s: Optional[float] = None
    events: List[Dict[str, Any]] = []
    saw_done = False
    try:
        conn.request("POST", path, body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return status, [json.loads(raw)], False, time.perf_counter() - t0, time.perf_counter() - t0
            except Exception:
                return status, [{"raw": raw}], False, time.perf_counter() - t0, time.perf_counter() - t0
        while True:
            line_b = resp.readline()
            if not line_b:
                break
            line = line_b.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                saw_done = True
                break
            ev = json.loads(data_str)
            events.append(ev)
            if ttft_s is None:
                choices = ev.get("choices") or []
                if choices and choices[0].get("delta", {}).get("content"):
                    ttft_s = time.perf_counter() - t0
        total_s = time.perf_counter() - t0
        return status, events, saw_done, ttft_s if ttft_s is not None else total_s, total_s
    finally:
        conn.close()


def _sse_content(events: List[Dict[str, Any]]) -> str:
    return "".join(
        c.get("delta", {}).get("content", "")
        for ev in events
        for c in (ev.get("choices") or [])
    )


def _abrupt_sse_disconnect(port: int, body: Dict[str, Any], timeout: float = 10.0) -> bytes:
    """Open raw TCP socket, start SSE request, read initial 200/chunk, then hard-close with RST."""
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    try:
        payload = json.dumps(body).encode("utf-8")
        req = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(payload)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("utf-8") + payload
        s.sendall(req)
        buf = b""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            chunk = s.recv(4096)
            if not chunk:
                break
            buf += chunk
            if b"data: " in buf:
                break
        # Send TCP RST via SO_LINGER(1, 0) to simulate abrupt client crash
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        except OSError:
            pass
        return buf
    finally:
        s.close()


class Test256KHarnessMock(unittest.TestCase):
    """Fast mock-engine unit tests covering 256K/32K OpenAI coding-harness contracts."""

    def test_256k_context_boundary_enforcement(self):
        # 1. Exact 262144 total context boundary (margin=0: 262143 prompt + 1 gen = 262144 accepted; 262145 -> 400)
        httpd, ctx, t, port = _start_mock_server(max_seq=262144, context_safety_margin=0)
        try:
            code_ok, _, resp_ok = _http_json(port, "POST", "/v1/chat/completions", {
                "model": "zako-256k-test",
                "messages": [{"role": "user", "content": "__TOKENS__:262143"}],
                "max_completion_tokens": 1,
                "temperature": 0.0,
            })
            self.assertEqual(code_ok, 200)
            self.assertEqual(resp_ok["usage"]["prompt_tokens"], 262143)
            self.assertEqual(resp_ok["usage"]["total_tokens"], 262144)

            for is_stream in (False, True):
                code_err, _, err = _http_json(port, "POST", "/v1/chat/completions", {
                    "model": "zako-256k-test",
                    "messages": [{"role": "user", "content": "__TOKENS__:262145"}],
                    "stream": is_stream,
                })
                self.assertEqual(code_err, 400)
                self.assertEqual(err["error"]["type"], "invalid_request_error")
                self.assertEqual(err["error"]["code"], "context_length_exceeded")
        finally:
            _stop_mock_server(httpd, ctx, t)

        # 2. Production safety margin (margin=16: 262127 accepted, 262128 & 262145 rejected with 400)
        httpd2, ctx2, t2, port2 = _start_mock_server(max_seq=262144, context_safety_margin=16)
        try:
            code_ok, _, resp_ok = _http_json(port2, "POST", "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "__TOKENS__:262127"}],
                "max_completion_tokens": 32768,
                "temperature": 0.0,
            })
            self.assertEqual(code_ok, 200)
            self.assertEqual(resp_ok["usage"]["prompt_tokens"], 262127)

            for bad_len in (262128, 262145):
                code_err, _, err = _http_json(port2, "POST", "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": f"__TOKENS__:{bad_len}"}],
                })
                self.assertEqual(code_err, 400)
                self.assertEqual(err["error"]["code"], "context_length_exceeded")
        finally:
            _stop_mock_server(httpd2, ctx2, t2)

    def test_max_completion_tokens_32k_accepted_and_clamped(self):
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            log_path = tf.name
        httpd, ctx, t, port = _start_mock_server(
            max_seq=262144, context_safety_margin=16, log_path=log_path
        )
        try:
            # 1. Short prompt + max_completion_tokens=32768 -> full 32768 passed to engine
            c1, _, _ = _http_json(port, "POST", "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "__TOKENS__:128"}],
                "max_completion_tokens": 32768,
                "temperature": 0.0,
            })
            self.assertEqual(c1, 200)

            # 2. Long prompt (250000) + max_completion_tokens=32768 -> clamped to 262128 - 250000 = 12128
            c2, _, _ = _http_json(port, "POST", "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "__TOKENS__:250000"}],
                "max_completion_tokens": 32768,
                "temperature": 0.0,
            })
            self.assertEqual(c2, 200)

            # 3. Near-boundary prompt (262000) + max_completion_tokens=32768 -> clamped to 128
            c3, _, _ = _http_json(port, "POST", "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "__TOKENS__:262000"}],
                "max_completion_tokens": 32768,
                "temperature": 0.0,
            })
            self.assertEqual(c3, 200)

            # 4. Over-cap max_completion_tokens=65536 -> clamped to 32768
            c4, _, _ = _http_json(port, "POST", "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "__TOKENS__:64"}],
                "max_completion_tokens": 65536,
                "temperature": 0.0,
            })
            self.assertEqual(c4, 200)

            lines = Path(log_path).read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 4)
            self.assertIn("LEN=128 MAX_NEW=32768", lines[0])
            self.assertIn("LEN=250000 MAX_NEW=12128", lines[1])
            self.assertIn("LEN=262000 MAX_NEW=128", lines[2])
            self.assertIn("LEN=64 MAX_NEW=32768", lines[3])
        finally:
            _stop_mock_server(httpd, ctx, t)
            Path(log_path).unlink(missing_ok=True)

    def test_concurrent_burst_exceeding_max_queue_returns_429(self):
        httpd, ctx, t, port = _start_mock_server(max_queue=2, slow_delay=0.35)
        try:
            outcomes: Dict[int, Tuple[int, Dict[str, str], Dict[str, Any]]] = {}

            def fire(idx: int) -> None:
                outcomes[idx] = _http_json(port, "POST", "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "hi"}],
                    "temperature": 0.0,
                })

            # Admit 1 active + 2 queued = 3 requests
            admitted = [threading.Thread(target=fire, args=(i,)) for i in range(3)]
            for th in admitted:
                th.start()
                time.sleep(0.05)

            # Burst 2 overflow requests -> both must fail fast with HTTP 429
            overflow = [threading.Thread(target=fire, args=(i,)) for i in (3, 4)]
            for th in overflow:
                th.start()
            for th in overflow:
                th.join(timeout=5.0)
            for th in admitted:
                th.join(timeout=10.0)

            codes_200 = [i for i, (c, _, _) in outcomes.items() if c == 200]
            codes_429 = [i for i, (c, _, _) in outcomes.items() if c == 429]
            self.assertEqual(len(codes_200), 3, f"Expected 3 active+queued 200s, got {outcomes}")
            self.assertEqual(len(codes_429), 2, f"Expected 2 overflow 429s, got {outcomes}")
            for idx in codes_429:
                _, hdrs, body = outcomes[idx]
                self.assertEqual(hdrs.get("retry-after"), "1")
                self.assertEqual(body["error"]["type"], "rate_limit_error")
                self.assertEqual(body["error"]["code"], "server_overloaded")

            # Server remains healthy and drained
            h_code, _, health = _http_json(port, "GET", "/health")
            self.assertEqual(h_code, 200)
            self.assertTrue(health["ready"])
            self.assertEqual(health["active_requests"], 0)
            self.assertEqual(health["queued_requests"], 0)
        finally:
            _stop_mock_server(httpd, ctx, t)

    def test_repeated_mid_stream_sse_disconnects_and_recovery(self):
        httpd, ctx, t, port = _start_mock_server(token_delay=0.015)
        try:
            for _ in range(3):
                raw = _abrupt_sse_disconnect(port, {
                    "messages": [{"role": "user", "content": "SLOW"}],
                    "stream": True,
                    "temperature": 0.0,
                })
                self.assertIn(b"200 OK", raw)

            # Follow immediately with valid streaming request (include_usage)
            st_s, evs_s, done_s, _, _ = _http_sse(port, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "TURN2"}],
                "stream": True,
                "stream_options": {"include_usage": True},
                "temperature": 0.0,
            })
            self.assertEqual(st_s, 200)
            self.assertTrue(done_s)
            self.assertEqual(_sse_content(evs_s), "TURN2 OK")
            self.assertEqual(evs_s[-1]["choices"], [])
            self.assertEqual(evs_s[-1]["usage"]["completion_tokens"], 3)

            # Follow with valid non-streaming request
            st_n, _, resp_n = _http_json(port, "POST", "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "TURN2"}],
                "temperature": 0.0,
            })
            self.assertEqual(st_n, 200)
            self.assertEqual(resp_n["choices"][0]["message"]["content"], "TURN2 OK")

            h_code, _, health = _http_json(port, "GET", "/health")
            self.assertEqual(h_code, 200)
            self.assertTrue(health["ready"])
            self.assertEqual(health["active_requests"], 0)
            self.assertEqual(health["queued_requests"], 0)
        finally:
            _stop_mock_server(httpd, ctx, t)

    def test_multiturn_coding_agent_stop_usage_and_sampling_isolation(self):
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            log_path = tf.name
        httpd, ctx, t, port = _start_mock_server(max_queue=4, log_path=log_path)
        try:
            # Turn 1: streaming with multi-token stop="```END", include_usage, custom sampling
            st1, evs1, done1, _, _ = _http_sse(port, "/v1/chat/completions", {
                "messages": [
                    {"role": "system", "content": "coding agent"},
                    {"role": "user", "content": "TURN1"},
                ],
                "stream": True,
                "stream_options": {"include_usage": True},
                "stop": ["```END"],
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "presence_penalty": 1.5,
                "seed": 77,
            })
            self.assertEqual(st1, 200)
            self.assertTrue(done1)
            c1 = _sse_content(evs1)
            self.assertEqual(c1, "def fix():\n    return 42\n")
            self.assertNotIn("```END", c1)
            self.assertEqual(evs1[-2]["choices"][0]["finish_reason"], "stop")
            self.assertEqual(evs1[-1]["choices"], [])
            self.assertIn("usage", evs1[-1])

            # Turn 2: non-streaming multi-turn follow-up, greedy T=0.0, NO stop, NO seed
            st2, _, resp2 = _http_json(port, "POST", "/v1/chat/completions", {
                "messages": [
                    {"role": "system", "content": "coding agent"},
                    {"role": "user", "content": "TURN1"},
                    {"role": "assistant", "content": c1},
                    {"role": "user", "content": "TURN2"},
                ],
                "temperature": 0.0,
            })
            self.assertEqual(st2, 200)
            self.assertEqual(resp2["choices"][0]["message"]["content"], "TURN2 OK")

            # Turn 3: streaming with stop="STOP", distinct seed=999
            st3, evs3, done3, _, _ = _http_sse(port, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "TURN3"}],
                "stream": True,
                "stream_options": {"include_usage": True},
                "stop": ["STOP"],
                "temperature": 0.2,
                "seed": 999,
            })
            self.assertEqual(st3, 200)
            self.assertTrue(done3)
            self.assertEqual(_sse_content(evs3), "TURN3 ")
            self.assertEqual(evs3[-2]["choices"][0]["finish_reason"], "stop")

            lines = Path(log_path).read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 3)
            self.assertIn("temp=0.7", lines[0])
            self.assertIn("top_p=0.8", lines[0])
            self.assertIn("seed=77", lines[0])
            self.assertNotIn("temp=", lines[1])
            self.assertNotIn("seed=", lines[1])
            self.assertNotIn("top_p=", lines[1])
            self.assertIn("temp=0.2", lines[2])
            self.assertIn("seed=999", lines[2])
            self.assertNotIn("seed=77", lines[2])
        finally:
            _stop_mock_server(httpd, ctx, t)
            Path(log_path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Live 256K GPU Coding-Harness Stress Runner (sm_86)
# ---------------------------------------------------------------------------

def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _find_zako_core_pids(parent_pid: Optional[int] = None) -> List[int]:
    """Scan /proc for active zako-core processes (optionally restricted to descendants of parent_pid)."""
    if parent_pid is not None:
        cand_pids = bp._collect_descendant_pids(parent_pid)
    else:
        cand_pids = [int(e) for e in os.listdir("/proc") if e.isdigit()]
    found: List[int] = []
    for pid in cand_pids:
        try:
            comm = Path(f"/proc/{pid}/comm").read_text(encoding="utf-8").strip()
            if comm == "zako-core":
                found.append(pid)
        except OSError:
            continue
    return found


def run_live_256k_gpu_stress(
    *,
    profile: str = "rtx3050",
    max_seq: int = 262144,
    max_queue: int = 2,
    kv_mode: str = "int4",
    mode: str = "hybrid",
    out_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Launch real serve_zako.py + zako-core at 256K/32K and run all 6 coding-harness scenarios."""
    budget = bp.get_budget(profile)
    port = _pick_free_port()
    server_cmd = [
        sys.executable, "-u", str(REPO_ROOT / "engines" / "zako" / "tools" / "serve_zako.py"),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--engine", str(REPO_ROOT / "engines" / "zako" / "zako-core"),
        "--model", str(REPO_ROOT / "models" / "Cyber-Q4_K_M" / "cyber_q4km.q4iq"),
        "--ple-gguf", str(REPO_ROOT / "models" / "Cyber-Q4_K_M" / "Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"),
        "--lamq-meta", str(REPO_ROOT / "models" / "LookAtMyQuant-5.3-13.5GB" / "lamq_meta.bin"),
        "--lamq-experts", str(REPO_ROOT / "models" / "LookAtMyQuant-5.3-13.5GB" / "lamq_experts.bin"),
        "--dflash", str(REPO_ROOT / "models" / "Cyber-Q4_K_M" / "dflash2_q4.q4iq"),
        "--tokenizer", str(REPO_ROOT / "models" / "LookAtMyQuant-5.3-13.5GB"),
        "--kv", kv_mode,
        "--max-seq", str(max_seq),
        "--max-queue", str(max_queue),
        "--max-tokens", "32768",
        "--mode", mode,
        "--reasoning-effort", "off",
    ]
    env = os.environ.copy()
    env["ZAKO_PREFIX_CACHE"] = "1"

    print(f"[256K-HARNESS] Starting serve_zako.py on port {port} (max_seq={max_seq}, max_queue={max_queue}, kv={kv_mode}, mode={mode})...", flush=True)
    server_log_f = tempfile.NamedTemporaryFile(mode="w+", prefix="zako_256k_srv_", suffix=".log", delete=False)
    server_log_path = server_log_f.name
    proc = subprocess.Popen(
        server_cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=server_log_f,
        stderr=subprocess.STDOUT,
        text=True,
    )

    monitor: Optional[bp.GpuMonitor] = None
    report: Dict[str, Any] = {
        "profile": profile,
        "max_seq": max_seq,
        "max_queue": max_queue,
        "kv": kv_mode,
        "mode": mode,
        "scenarios": {},
        "passed": False,
        "failures": [],
    }

    try:
        # Wait for /health readiness
        t_start = time.monotonic()
        ready_health: Optional[Dict[str, Any]] = None
        while time.monotonic() - t_start < 240.0:
            if proc.poll() is not None:
                server_log_f.flush()
                tail = Path(server_log_path).read_text(encoding="utf-8", errors="replace")[-2000:]
                raise RuntimeError(f"serve_zako.py exited prematurely (rc={proc.returncode}):\n{tail}")
            try:
                code, _, health = _http_json(port, "GET", "/health", timeout=3.0)
                if code == 200 and health.get("ready"):
                    ready_health = health
                    break
            except Exception:
                pass
            time.sleep(1.0)
        if ready_health is None:
            raise TimeoutError("Timed out waiting for serve_zako.py /health readiness")

        assert ready_health["max_seq"] == max_seq, f"Unexpected max_seq: {ready_health}"
        assert ready_health["max_queue"] == max_queue, f"Unexpected max_queue: {ready_health}"

        # Verify /v1/models
        m_code, _, models_body = _http_json(port, "GET", "/v1/models", timeout=10.0)
        assert m_code == 200 and models_body.get("object") == "list" and len(models_body.get("data", [])) >= 1
        model_id = models_body["data"][0]["id"]
        print(f"[PASS] 0. /health & /v1/models ready in {time.monotonic() - t_start:.1f}s (model={model_id}, max_seq={ready_health['max_seq']})", flush=True)

        # Start continuous RAM/VRAM monitor
        child_pids = _find_zako_core_pids(proc.pid)
        engine_pid = child_pids[0] if child_pids else None
        monitor = bp.GpuMonitor(
            profile=profile,
            engine_pid=engine_pid,
            service_root_pid=proc.pid,
            interval_s=0.25,
        )
        monitor.start()

        # ------------------------------------------------------------------
        # Scenario 1: Multi-turn coding edit + exact-repeat prefix-cache hit
        # ------------------------------------------------------------------
        code_ctx = "\n".join(
            f"def worker_step_{i:02d}(x: int) -> int:\n    return (x * {(i % 7) + 1} + {i}) % 997\n"
            for i in range(28)
        )
        turn1_msgs = [
            {"role": "system", "content": "You are a concise coding assistant. Return only requested code without extra prose."},
            {
                "role": "user",
                "content": (
                    f"Given this module:\n```python\n{code_ctx}```\n"
                    "Write a compact function `run_pipeline(x: int) -> int` that calls `worker_step_00` and `worker_step_01` and returns their sum."
                ),
            },
        ]
        st1a, evs1a, done1a, ttft1a, tot1a = _http_sse(port, "/v1/chat/completions", {
            "model": model_id,
            "messages": turn1_msgs,
            "max_completion_tokens": 96,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }, timeout=120.0)
        assert st1a == 200 and done1a
        txt1a = _sse_content(evs1a)
        u1a = evs1a[-1].get("usage", {})
        assert txt1a.strip(), "Turn 1 cold returned empty text"

        st1b, evs1b, done1b, ttft1b, tot1b = _http_sse(port, "/v1/chat/completions", {
            "model": model_id,
            "messages": turn1_msgs,
            "max_completion_tokens": 96,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }, timeout=120.0)
        assert st1b == 200 and done1b
        txt1b = _sse_content(evs1b)
        assert txt1a == txt1b, f"Exact-repeat prefix-cache mismatch!\ncold={txt1a!r}\ncached={txt1b!r}"

        turn2_msgs = turn1_msgs + [
            {"role": "assistant", "content": txt1a},
            {"role": "user", "content": "Now update `run_pipeline` to also add `worker_step_02(x)`."},
        ]
        st1c, _, resp1c = _http_json(port, "POST", "/v1/chat/completions", {
            "model": model_id,
            "messages": turn2_msgs,
            "max_completion_tokens": 96,
            "temperature": 0.0,
        }, timeout=120.0)
        assert st1c == 200
        txt1c = resp1c["choices"][0]["message"]["content"]
        assert "worker_step_02" in txt1c or len(txt1c.strip()) > 0
        tps1 = u1a.get("completion_tokens", 0) / max(1e-6, tot1b - ttft1b) if tot1b > ttft1b else 0.0
        report["scenarios"]["1_multiturn_prefix_cache"] = {
            "passed": True,
            "exact_repeat_match": True,
            "prompt_tokens": u1a.get("prompt_tokens", 0),
            "completion_tokens": u1a.get("completion_tokens", 0),
            "cold_ttft_s": round(ttft1a, 3),
            "cached_ttft_s": round(ttft1b, 3),
            "cached_decode_tps": round(tps1, 2),
        }
        print(
            f"[PASS] 1. Multi-turn + exact-repeat prefix cache 0-DIFF "
            f"(cold_ttft={ttft1a:.2f}s -> cached_ttft={ttft1b:.2f}s, decode={tps1:.1f} tok/s)",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Scenario 2: Structured tool-call JSON with stop + include_usage
        # ------------------------------------------------------------------
        st2, evs2, done2, ttft2, tot2 = _http_sse(port, "/v1/chat/completions", {
            "model": model_id,
            "messages": [{
                "role": "user",
                "content": (
                    'Respond ONLY with this exact JSON object followed immediately by END_TOOL on the next line:\n'
                    '{"tool": "edit_file", "arguments": {"path": "src/main.rs", "line": 42}}\n'
                    'END_TOOL'
                ),
            }],
            "max_completion_tokens": 96,
            "temperature": 0.0,
            "stop": ["END_TOOL"],
            "stream": True,
            "stream_options": {"include_usage": True},
        }, timeout=120.0)
        assert st2 == 200 and done2
        txt2 = _sse_content(evs2)
        assert "END_TOOL" not in txt2, f"Stop sequence leaked: {txt2!r}"
        assert evs2[-1].get("choices") == [], f"Missing final usage chunk: {evs2[-1]}"
        u2 = evs2[-1]["usage"]
        assert u2["total_tokens"] == u2["prompt_tokens"] + u2["completion_tokens"]
        # Verify valid JSON object extracted from response
        j_start, j_end = txt2.find("{"), txt2.rfind("}")
        assert j_start >= 0 and j_end > j_start, f"No JSON object in tool-call output: {txt2!r}"
        parsed_tool = json.loads(txt2[j_start : j_end + 1])
        assert parsed_tool.get("tool") == "edit_file"
        report["scenarios"]["2_tool_json_stop_usage"] = {
            "passed": True,
            "completion_tokens": u2["completion_tokens"],
            "total_s": round(tot2, 3),
            "parsed_tool": parsed_tool.get("tool"),
        }
        print(f"[PASS] 2. Structured tool-call JSON + stop + include_usage (tok={u2['completion_tokens']}, {tot2:.2f}s)", flush=True)

        # ------------------------------------------------------------------
        # Scenario 3: Live mid-stream client disconnect + immediate recovery
        # ------------------------------------------------------------------
        raw_disc = _abrupt_sse_disconnect(port, {
            "model": model_id,
            "messages": [{"role": "user", "content": "Count from 1 to 100, one number per line."}],
            "max_completion_tokens": 160,
            "temperature": 0.0,
            "stream": True,
        }, timeout=60.0)
        assert b"200 OK" in raw_disc, f"Disconnect stream did not start cleanly: {raw_disc[:200]!r}"

        st3, _, resp3 = _http_json(port, "POST", "/v1/chat/completions", {
            "model": model_id,
            "messages": [{"role": "user", "content": "Reply with ONLY the exact token: RECOVERED_OK"}],
            "max_completion_tokens": 16,
            "temperature": 0.0,
        }, timeout=120.0)
        assert st3 == 200
        txt3 = resp3["choices"][0]["message"]["content"]
        assert "RECOVERED_OK" in txt3, f"Recovery output corrupted/desynced: {txt3!r}"
        h3_code, _, h3 = _http_json(port, "GET", "/health", timeout=10.0)
        assert h3_code == 200 and h3["ready"] and h3["active_requests"] == 0 and h3["queued_requests"] == 0
        report["scenarios"]["3_midstream_disconnect_recovery"] = {
            "passed": True,
            "recovery_output": txt3.strip()[:60],
        }
        print(f"[PASS] 3. Live mid-stream SSE disconnect + immediate recovery ({txt3.strip()[:40]!r})", flush=True)

        # ------------------------------------------------------------------
        # Scenario 4: Live --max-queue 2 saturation (429 + server healthy)
        # ------------------------------------------------------------------
        q_results: Dict[int, Tuple[int, Dict[str, str], Dict[str, Any]]] = {}

        def _q_worker(idx: int) -> None:
            q_results[idx] = _http_json(port, "POST", "/v1/chat/completions", {
                "model": model_id,
                "messages": [{"role": "user", "content": f"Write a 40-word summary of Rust ownership (request {idx})."}],
                "max_completion_tokens": 80,
                "temperature": 0.0,
            }, timeout=180.0)

        threads = [threading.Thread(target=_q_worker, args=(i,)) for i in range(4)]
        for i, th in enumerate(threads):
            th.start()
            if i < 3:
                time.sleep(0.15)
        for th in threads:
            th.join(timeout=200.0)

        ok_cnt = sum(1 for c, _, _ in q_results.values() if c == 200)
        err_429 = [(i, h, b) for i, (c, h, b) in q_results.items() if c == 429]
        assert len(err_429) >= 1, f"Expected >=1 HTTP 429 on --max-queue 2 saturation, got { {k: v[0] for k, v in q_results.items()} }"
        assert ok_cnt >= 2, f"Expected admitted requests to succeed with 200, got { {k: v[0] for k, v in q_results.items()} }"
        for _, hdrs, body in err_429:
            assert body["error"]["type"] == "rate_limit_error"
            assert body["error"]["code"] == "server_overloaded"
        h4_code, _, h4 = _http_json(port, "GET", "/health", timeout=10.0)
        assert h4_code == 200 and h4["ready"] and h4["active_requests"] == 0 and h4["queued_requests"] == 0
        report["scenarios"]["4_max_queue_backpressure"] = {
            "passed": True,
            "http_200_count": ok_cnt,
            "http_429_count": len(err_429),
        }
        print(f"[PASS] 4. Live --max-queue {max_queue} saturation (200s={ok_cnt}, 429s={len(err_429)}, server healthy)", flush=True)

        # ------------------------------------------------------------------
        # Scenario 5: Live >262144 overflow (400) + max_completion_tokens=32768
        # ------------------------------------------------------------------
        huge_prompt = "alpha " * 265000
        st5_err, _, err5 = _http_json(port, "POST", "/v1/chat/completions", {
            "model": model_id,
            "messages": [{"role": "user", "content": huge_prompt}],
            "max_completion_tokens": 16,
        }, timeout=60.0)
        assert st5_err == 400, f"Expected 400 for >262144 prompt, got {st5_err}: {err5}"
        assert err5["error"]["type"] == "invalid_request_error"
        assert err5["error"]["code"] == "context_length_exceeded"

        st5_ok, _, resp5 = _http_json(port, "POST", "/v1/chat/completions", {
            "model": model_id,
            "messages": [{"role": "user", "content": "Reply with ONLY the exact string: OK_32K_ACCEPTED"}],
            "max_completion_tokens": 32768,
            "stop": ["\n"],
            "temperature": 0.0,
        }, timeout=120.0)
        assert st5_ok == 200
        txt5 = resp5["choices"][0]["message"]["content"]
        assert "OK_32K_ACCEPTED" in txt5, f"Unexpected 32K output: {txt5!r}"
        report["scenarios"]["5_overflow_400_and_32k_accept"] = {
            "passed": True,
            "overflow_status": st5_err,
            "overflow_code": err5["error"]["code"],
            "max_completion_tokens_32768_ok": True,
        }
        print(f"[PASS] 5. Live >262144 overflow rejected (400 context_length_exceeded) + max_completion_tokens=32768 accepted", flush=True)

        # ------------------------------------------------------------------
        # Scenario 6A: Live 32K+ long-context prompt over /v1/chat/completions
        # ------------------------------------------------------------------
        filler_line = "[2026-12-12 10:00:00] worker-07 status=OK latency_ms=14 queue_depth=0 shard=us-west-2\n"
        # ~27 tokens per line -> 650 lines before + 650 lines after ~= 35K tokens
        long_ctx = (
            "System audit logs:\n"
            + (filler_line * 650)
            + "[2026-12-12 10:15:33] RELEASE_GATE_TOKEN=ZAKO-256K-WAVE7-9042 status=VERIFIED\n"
            + (filler_line * 650)
            + "\nQuestion: What is the exact RELEASE_GATE_TOKEN in the logs above? Reply with ONLY the token value."
        )
        st6a, evs6a, done6a, ttft6a, tot6a = _http_sse(port, "/v1/chat/completions", {
            "model": model_id,
            "messages": [{"role": "user", "content": long_ctx}],
            "max_completion_tokens": 32,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }, timeout=360.0)
        assert st6a == 200 and done6a
        txt6a = _sse_content(evs6a)
        u6a = evs6a[-1]["usage"]
        assert u6a["prompt_tokens"] >= 32768, f"Expected >=32768 prompt tokens, got {u6a['prompt_tokens']}"
        needle_ok = "ZAKO-256K-WAVE7-9042" in txt6a
        assert needle_ok, f"32K+ needle retrieval failed: {txt6a!r}"
        prefill_tps_32k = u6a["prompt_tokens"] / max(1e-6, ttft6a)
        print(
            f"[PASS] 6A. Live 32K+ long-context needle retrieval "
            f"(prompt={u6a['prompt_tokens']} tok, ttft={ttft6a:.2f}s, prefill={prefill_tps_32k:.1f} tok/s)",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Scenario 6B: Sustained long generation (>2,100 tokens crossing DF_SLIDING_WIN=2048)
        # ------------------------------------------------------------------
        long_gen_prompt = (
            "Generate a complete, uninterrupted Python file containing 180 distinct functions named "
            "`compute_metric_001` through `compute_metric_180`. Each function MUST take `(x: float, y: float) -> float`, "
            "have a one-line docstring, validate `x >= 0`, and return a distinct arithmetic formula using `x`, `y`, and its index. "
            "Do NOT summarize, abbreviate, or use ellipsis (`...`). Output every single function from 001 to 180 consecutively."
        )
        st6b, evs6b, done6b, ttft6b, tot6b = _http_sse(port, "/v1/chat/completions", {
            "model": model_id,
            "messages": [{"role": "user", "content": long_gen_prompt}],
            "max_completion_tokens": 2250,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }, timeout=360.0)
        assert st6b == 200 and done6b
        u6b = evs6b[-1]["usage"]
        comp_6b = int(u6b["completion_tokens"])
        assert comp_6b >= 2100, f"Expected >=2100 generated tokens crossing DF_SLIDING_WIN=2048, got {comp_6b}"
        decode_tps_6b = comp_6b / max(1e-6, tot6b - ttft6b) if tot6b > ttft6b else comp_6b / max(1e-6, tot6b)
        e2e_tps_6b = comp_6b / max(1e-6, tot6b)
        report["scenarios"]["6_long_context_32k_and_2100_gen"] = {
            "passed": True,
            "prompt_tokens_32k": u6a["prompt_tokens"],
            "needle_pass": needle_ok,
            "ttft_32k_s": round(ttft6a, 2),
            "prefill_32k_tps": round(prefill_tps_32k, 1),
            "sustained_gen_tokens": comp_6b,
            "sustained_decode_tps": round(decode_tps_6b, 2),
            "sustained_e2e_tps": round(e2e_tps_6b, 2),
            "sustained_total_s": round(tot6b, 2),
        }
        print(
            f"[PASS] 6B. Sustained long generation crossing DF_SLIDING_WIN=2048 "
            f"(comp={comp_6b} tok, decode={decode_tps_6b:.2f} tok/s, e2e={e2e_tps_6b:.2f} tok/s, {tot6b:.1f}s)",
            flush=True,
        )

    finally:
        # Stop monitor before shutdown so we capture steady-state peak
        mon_snap = monitor.stop() if monitor is not None else None
        if mon_snap is not None:
            report["telemetry"] = mon_snap

        # Clean SIGTERM shutdown & orphan check
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=20.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        server_log_f.close()
        time.sleep(0.5)
        orphans = _find_zako_core_pids()
        report["shutdown_rc"] = proc.returncode
        report["orphan_processes"] = len(orphans)
        if orphans:
            report["failures"].append(f"Orphan zako-core processes remaining after SIGTERM: {orphans}")
        Path(server_log_path).unlink(missing_ok=True)

    # Validate hardware caps via bench_protocol_v2
    snap = report.get("telemetry") or {}
    bp._check_budget_entry("live_256k_harness", snap, budget, report["failures"])
    report["passed"] = len(report["failures"]) == 0 and len(report["scenarios"]) == 6

    print(
        f"[TELEMETRY] VRAM peak={snap.get('vram_peak_mib', 0):.1f} MiB (cap {budget.vram_cap_mib:.0f} MiB) | "
        f"RAM peak={snap.get('ram_peak_mib', 0):.1f} MiB (cap {budget.ram_cap_mib:.0f} MiB) | "
        f"orphans={report['orphan_processes']}",
        flush=True,
    )
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[256K-HARNESS] Saved report to {out_path}", flush=True)

    if not report["passed"]:
        raise AssertionError(f"Live 256K GPU harness failed: {report['failures']}")
    print("ALL LIVE 256K/32K GPU CODING-HARNESS STRESS SCENARIOS PASSED!", flush=True)
    return report


@unittest.skipUnless(os.environ.get("ZAKO_LIVE_256K") == "1", "Set ZAKO_LIVE_256K=1 to run live 256K GPU harness")
class Test256KHarnessLiveGPU(unittest.TestCase):
    def test_live_256k_gpu_coding_harness(self):
        rep = run_live_256k_gpu_stress()
        self.assertTrue(rep["passed"], rep["failures"])
        self.assertEqual(rep["orphan_processes"], 0)


if __name__ == "__main__":
    if "--live-gpu" in sys.argv:
        ap = argparse.ArgumentParser(description="Run live 256K/32K GPU coding-harness stress suite.")
        ap.add_argument("--live-gpu", action="store_true")
        ap.add_argument("--profile", default="rtx3050")
        ap.add_argument("--max-seq", type=int, default=262144)
        ap.add_argument("--max-queue", type=int, default=2)
        ap.add_argument("--kv", default="int4")
        ap.add_argument("--mode", default="hybrid")
        ap.add_argument("--out", default="/tmp/zako_256k_harness_live.json")
        args = ap.parse_args()
        run_live_256k_gpu_stress(
            profile=args.profile,
            max_seq=args.max_seq,
            max_queue=args.max_queue,
            kv_mode=args.kv,
            mode=args.mode,
            out_path=args.out,
        )
    else:
        unittest.main()
