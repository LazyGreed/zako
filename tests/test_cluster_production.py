"""Production cluster integration tests for zako-gateway and http_adapter.

Covers:
1. Worker-secret auth, dynamic registration, heartbeat telemetry, and heartbeat TTL expiry.
2. Queue-depth-aware routing, pre-stream failover without duplicate usage accounting,
   and client-history KV reconstruction across worker failure.
3. Zero-downtime rolling worker upgrade (drain -> deregister -> re-register) under load.
4. Per-node avg_tps, avg_ttft_ms, utilization, and prefix cache_hit_rate metrics.
5. 20 concurrent heterogeneous users (32K fast + 256K capacity) with SQLite WAL
   persistence and independent gateway/worker restart recovery.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import sys
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pytest

_TOOLS_DIR = Path(__file__).resolve().parent.parent / "engines" / "zako" / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from zako_serving.access_control import AccessController
from zako_serving.gateway import (
    BackendNode,
    ClusterRouter,
    create_gateway_server,
    estimate_prompt_tokens,
)
from zako_serving.http_adapter import ZakoHTTPServer, make_handler


# ----------------------------------------------------------------------
# Shared HTTP & Mock Worker Helpers
# ----------------------------------------------------------------------


def _http_request(
    port: int,
    method: str,
    path: str,
    *,
    body: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 15.0,
) -> Tuple[int, Dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        hdrs = dict(headers or {})
        raw_body: Optional[bytes] = None
        if body is not None:
            raw_body = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
            hdrs["Content-Length"] = str(len(raw_body))
        conn.request(method, path, body=raw_body, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, data
    finally:
        conn.close()


def _http_json(
    port: int,
    method: str,
    path: str,
    *,
    body: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 15.0,
) -> Tuple[int, Dict[str, str], Any]:
    status, resp_headers, data = _http_request(
        port, method, path, body=body, headers=headers, timeout=timeout
    )
    parsed = json.loads(data.decode("utf-8")) if data else None
    return status, resp_headers, parsed


class _MockWorkerState:
    def __init__(
        self,
        name: str,
        *,
        models: Optional[List[str]] = None,
        delay_s: float = 0.0,
        stream_chunk_delay_s: float = 0.0,
        prompt_tokens: int = 24,
        completion_tokens: int = 32,
        worker_secret: str = "",
        hold_event: Optional[threading.Event] = None,
        entered_event: Optional[threading.Event] = None,
    ) -> None:
        self.name = name
        self.models = list(models or ["qwen4-fast", "qwen4-long"])
        self.delay_s = delay_s
        self.stream_chunk_delay_s = stream_chunk_delay_s
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.worker_secret = worker_secret
        self.hold_event = hold_event
        self.entered_event = entered_event

        self.lock = threading.Lock()
        self.request_count = 0
        self.in_flight = 0
        self.max_in_flight = 0
        self.captured_bodies: List[Dict[str, Any]] = []
        self.request_timestamps: List[float] = []


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128


def _start_mock_worker(state: _MockWorkerState) -> Tuple[_QuietThreadingHTTPServer, int, threading.Thread]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()

        def _check_secret(self) -> bool:
            if not state.worker_secret:
                return True
            if self.headers.get("X-Zako-Worker-Secret") != state.worker_secret:
                self._send_json(401, {"error": {"message": "unauthorized"}})
                return False
            return True

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(200, {"status": "ok", "node": state.name})
                return
            if path == "/v1/models":
                if not self._check_secret():
                    return
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": m, "object": "model"} for m in state.models],
                    },
                )
                return
            self._send_json(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": "not found"}})
                return
            if not self._check_secret():
                return

            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))
            is_stream = bool(body.get("stream", False))
            model = str(body.get("model") or state.models[0])

            with state.lock:
                state.request_count += 1
                state.in_flight += 1
                if state.in_flight > state.max_in_flight:
                    state.max_in_flight = state.in_flight
                state.captured_bodies.append(body)
                state.request_timestamps.append(time.monotonic())

            try:
                if state.entered_event is not None:
                    state.entered_event.set()
                if state.hold_event is not None:
                    state.hold_event.wait(timeout=5.0)
                if state.delay_s > 0:
                    time.sleep(state.delay_s)

                pt = state.prompt_tokens
                ct = state.completion_tokens

                if is_stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True

                    chunk1 = {
                        "id": f"chatcmpl-{state.name}-1",
                        "object": "chat.completion.chunk",
                        "model": model,
                        "choices": [{"index": 0, "delta": {"content": "hello "}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk1)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                    if state.stream_chunk_delay_s > 0:
                        time.sleep(state.stream_chunk_delay_s)

                    chunk2 = {
                        "id": f"chatcmpl-{state.name}-1",
                        "object": "chat.completion.chunk",
                        "model": model,
                        "choices": [{"index": 0, "delta": {"content": "world"}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": pt,
                            "completion_tokens": ct,
                            "total_tokens": pt + ct,
                        },
                    }
                    self.wfile.write(f"data: {json.dumps(chunk2)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                self._send_json(
                    200,
                    {
                        "id": f"chatcmpl-{state.name}",
                        "object": "chat.completion",
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": f"reply from {state.name}"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": pt,
                            "completion_tokens": ct,
                            "total_tokens": pt + ct,
                        },
                    },
                )
            finally:
                with state.lock:
                    state.in_flight = max(0, state.in_flight - 1)

    server = _QuietThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port, thread


class _DropBeforeHeadersServer:
    """Raw TCP server that accepts a connection, increments hit_count, and closes immediately.

    Deterministic trigger for pre-stream HTTPException / RemoteDisconnected failover.
    """

    def __init__(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(16)
        self._sock.settimeout(0.2)
        self.port: int = self._sock.getsockname()[1]
        self.hit_count: int = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with self._lock:
                self.hit_count += 1
            try:
                conn.settimeout(0.2)
                try:
                    conn.recv(4096)
                except OSError:
                    pass
                conn.close()
            except OSError:
                pass

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


def _start_gateway(
    router: ClusterRouter,
    ac: Optional[AccessController] = None,
    *,
    worker_secret: str = "",
) -> Tuple[Any, int, threading.Thread]:
    srv = create_gateway_server(
        "127.0.0.1",
        0,
        router,
        ac,
        upstream_timeout_s=10.0,
        worker_secret=worker_secret,
    )
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port, t


# ----------------------------------------------------------------------
# Minimal Stub Context for http_adapter.make_handler
# ----------------------------------------------------------------------


class _StubTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [ord(ch) % 251 + 1 for ch in text] or [1]

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return "ok " * max(1, len(ids))


class _StubWorker:
    def stream_tokens(
        self,
        prompt_ids: List[int],
        max_tokens: int,
        stop_ids: Any,
        cancel_event: Optional[threading.Event] = None,
        sampling: Optional[Dict[str, Any]] = None,
    ) -> Iterable[Tuple[str, Any]]:
        out_count = min(max_tokens, 3)
        yield ("tokens", [10] * out_count)
        yield (
            "done",
            {
                "completion_tokens": out_count,
                "prefill_tps": 100.0,
                "decode_tps": 50.0,
                "avg_accept": 1.0,
            },
        )


class _StubPrefixCache:
    enabled: bool = False


class _StubServiceContext:
    def __init__(self) -> None:
        self.worker = _StubWorker()
        self.tokenizer = _StubTokenizer()
        self.model_id = "zako-test-model"
        self.max_seq = 32768
        self.max_concurrent = 4
        self.default_max_tokens = 256
        self.default_reasoning_effort = "off"
        self.model_aliases: List[str] = []
        self.resolved_track = "core"
        self.resolved_family = "qwen4"
        self.resolved_weight_format = "q4iq_core"
        self.stop_ids = frozenset({999})
        self.id_think_start = -1
        self.id_think_end = -2
        self.id_tc_start = -3
        self.id_tc_end = -4
        self._is_gemma4 = False
        self.prefix_cache = _StubPrefixCache()

    def queue_stats(self) -> Dict[str, Any]:
        return {"active_requests": 0, "queue_depth": 0, "max_concurrent": self.max_concurrent}

    def health_snapshot(self) -> Tuple[int, Dict[str, Any]]:
        return 200, {"status": "ok", "model": self.model_id}

    def encode_chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Any,
        body: Dict[str, Any],
    ) -> Tuple[List[int], bool]:
        joined = " ".join(str(m.get("content", "")) for m in messages)
        return self.tokenizer.encode(joined), False

    def resolve_sampling(self, body: Dict[str, Any], *, is_thinking: bool = False) -> Dict[str, Any]:
        return {"temperature": 0.0}


# ----------------------------------------------------------------------
# 1. Worker Secret Auth, Dynamic Registration, Heartbeat Telemetry & TTL
# ----------------------------------------------------------------------


def test_worker_secret_auth_and_dynamic_registration_heartbeat_ttl() -> None:
    router = ClusterRouter([], worker_secret="topsecret")
    gw_srv, gw_port, gw_thread = _start_gateway(router, worker_secret="topsecret")

    adapter_ctx = _StubServiceContext()
    adapter_handler = make_handler(adapter_ctx, worker_secret="topsecret")
    adapter_srv = ZakoHTTPServer(("127.0.0.1", 0), adapter_handler)
    adapter_port = adapter_srv.server_address[1]
    adapter_thread = threading.Thread(target=adapter_srv.serve_forever, daemon=True)
    adapter_thread.start()

    try:
        reg_payload = {
            "name": "worker-dyn-1",
            "url": f"http://127.0.0.1:{adapter_port}",
            "tier": "fast",
            "max_ctx": 32768,
            "max_concurrent": 4,
            "models": ["zako-test-model"],
            "heartbeat_ttl_s": 0.15,
        }

        # Gateway rejects /internal/cluster/register without or with wrong secret (401)
        st_missing, _, _ = _http_json(
            gw_port, "POST", "/internal/cluster/register", body=reg_payload
        )
        assert st_missing == 401

        st_wrong, _, _ = _http_json(
            gw_port,
            "POST",
            "/internal/cluster/register",
            body=reg_payload,
            headers={"X-Zako-Worker-Secret": "wrong-secret"},
        )
        assert st_wrong == 401

        # Valid X-Zako-Worker-Secret registers node
        valid_hdr = {"X-Zako-Worker-Secret": "topsecret"}
        st_reg, _, reg_resp = _http_json(
            gw_port,
            "POST",
            "/internal/cluster/register",
            body=reg_payload,
            headers=valid_hdr,
        )
        assert st_reg == 200
        assert reg_resp["registered"] is True
        assert reg_resp["node"]["name"] == "worker-dyn-1"
        assert reg_resp["node"]["healthy"] is True

        # Heartbeat updates telemetry fields
        st_hb, _, hb_resp = _http_json(
            gw_port,
            "POST",
            "/internal/cluster/heartbeat",
            body={
                "name": "worker-dyn-1",
                "queue_depth": 5,
                "vram_free_mib": 14336.5,
                "ram_available_mib": 65536.25,
            },
            headers=valid_hdr,
        )
        assert st_hb == 200
        assert hb_resp["ok"] is True
        node_dict = hb_resp["node"]
        assert node_dict["queue_depth"] == 5
        assert node_dict["vram_free_mib"] == pytest.approx(14336.5)
        assert node_dict["ram_available_mib"] == pytest.approx(65536.25)

        # Heartbeat for unknown node returns 404
        st_unk, _, unk_resp = _http_json(
            gw_port,
            "POST",
            "/internal/cluster/heartbeat",
            body={"name": "unknown-node", "queue_depth": 1},
            headers=valid_hdr,
        )
        assert st_unk == 404
        assert unk_resp["error"]["code"] == "node_not_found"

        # Wait past heartbeat_ttl_s -> probe_all() marks node unhealthy
        time.sleep(0.22)
        probed = router.probe_all()
        by_name = {n["name"]: n for n in probed}
        assert by_name["worker-dyn-1"]["healthy"] is False
        assert by_name["worker-dyn-1"]["last_error"] == "heartbeat expired"

        # http_adapter.make_handler(..., worker_secret="topsecret") enforcement
        st_m_no, _, _ = _http_json(adapter_port, "GET", "/v1/models")
        assert st_m_no == 401
        st_m_bad, _, _ = _http_json(
            adapter_port, "GET", "/v1/models", headers={"X-Zako-Worker-Secret": "nope"}
        )
        assert st_m_bad == 401
        st_m_ok, _, m_body = _http_json(
            adapter_port, "GET", "/v1/models", headers=valid_hdr
        )
        assert st_m_ok == 200
        assert any(item["id"] == "zako-test-model" for item in m_body["data"])

        for path in ("/admin/api/summary", "/admin/api/models", "/admin/api/system-resources", "/account"):
            assert _http_json(adapter_port, "GET", path)[0] == 404
        # /internal/drain auth check
        st_d_no, _, _ = _http_json(adapter_port, "POST", "/internal/drain", body={})
        assert st_d_no == 401
        st_d_ok, _, d_body = _http_json(
            adapter_port, "POST", "/internal/drain", body={}, headers=valid_hdr
        )
        assert st_d_ok == 200
        assert d_body["draining"] is True
        assert d_body["active_requests"] == 0

        # GET /v1/node/capabilities exposed with live load + draining state
        st_cap, _, cap_body = _http_json(adapter_port, "GET", "/v1/node/capabilities")
        assert st_cap == 200
        assert cap_body["models"] == ["zako-test-model"]
        assert cap_body["max_ctx"] == 32768
        assert cap_body["max_concurrent"] == 4
        assert cap_body["draining"] is True
        assert "ram_available_mib" in cap_body
    finally:
        adapter_srv.shutdown()
        adapter_srv.server_close()
        adapter_thread.join(timeout=2.0)
        gw_srv.shutdown()
        gw_srv.server_close()
        gw_thread.join(timeout=2.0)


# ----------------------------------------------------------------------
# 2. Queue-Depth Routing, Pre-Stream Failover (No Duplicate Usage),
#    and Client-History KV Reconstruction
# ----------------------------------------------------------------------


def test_queue_depth_routing_and_prestream_failover_no_duplicate_usage() -> None:
    # Part A: Queue-depth-aware routing prefers lower (active_requests + queue_depth)
    peer_a = BackendNode(
        name="peer-a", url="http://127.0.0.1:19001", tier="fast", max_ctx=32768, max_concurrent=8
    )
    peer_b = BackendNode(
        name="peer-b", url="http://127.0.0.1:19002", tier="fast", max_ctx=32768, max_concurrent=8
    )
    qd_router = ClusterRouter([peer_a, peer_b])

    qd_router.heartbeat_node("peer-a", active_requests=1, queue_depth=5)  # sum = 6
    qd_router.heartbeat_node("peer-b", active_requests=1, queue_depth=1)  # sum = 2
    chosen, _ = qd_router.select_node(model="qwen4-fast", prompt_tokens_est=100, prefix_key="")
    assert chosen.name == "peer-b"

    qd_router.heartbeat_node("peer-a", active_requests=0, queue_depth=1)  # sum = 1
    qd_router.heartbeat_node("peer-b", active_requests=2, queue_depth=2)  # sum = 4
    chosen2, _ = qd_router.select_node(model="qwen4-fast", prompt_tokens_est=100, prefix_key="")
    assert chosen2.name == "peer-a"

    # Part B: Pre-stream failover + zero duplicate usage accounting + client-history forwarding
    ac = AccessController(
        ":memory:",
        require_auth=True,
        bootstrap_admin_key="admin-secret-key",
        flush_on_close=False,
    )
    user = ac.create_user("failover-user", role="user", max_ctx=65536, max_tokens=4096)
    key_info = ac.create_key(user["id"], name="primary")
    user_api_key = key_info["raw_key"]

    failing_node = _DropBeforeHeadersServer()
    healthy_state = _MockWorkerState("node-2", prompt_tokens=42, completion_tokens=18)
    healthy_srv, healthy_port, healthy_thread = _start_mock_worker(healthy_state)

    # Give node-1 huge weight so it is guaranteed to be selected 1st before failing pre-stream
    node_1 = BackendNode(
        name="node-1",
        url=f"http://127.0.0.1:{failing_node.port}",
        tier="fast",
        max_ctx=32768,
        max_concurrent=8,
        weight=10000,
    )
    node_2 = BackendNode(
        name="node-2",
        url=f"http://127.0.0.1:{healthy_port}",
        tier="fast",
        max_ctx=32768,
        max_concurrent=8,
        weight=1,
    )
    router = ClusterRouter([node_1, node_2])
    gw_srv, gw_port, gw_thread = _start_gateway(router, ac)

    try:
        user_hdrs = {"Authorization": f"Bearer {user_api_key}"}

        # Request 1: node-1 drops connection pre-stream -> gateway fails over to node-2
        st1, hdrs1, body1 = _http_json(
            gw_port,
            "POST",
            "/v1/chat/completions",
            body={
                "model": "qwen4-fast",
                "messages": [
                    {"role": "system", "content": "You are a concise assistant."},
                    {"role": "user", "content": "Hello turn 1"},
                ],
                "max_tokens": 64,
            },
            headers=user_hdrs,
        )
        assert st1 == 200
        assert failing_node.hit_count == 1
        assert hdrs1.get("x-zako-node") == "node-2"
        assert "failover:" in (hdrs1.get("x-zako-route") or "")
        assert body1["choices"][0]["message"]["content"] == "reply from node-2"

        # Verify AccessController recorded exactly 1 request (zero duplicate usage across retry)
        # Allow a brief moment for the gateway handler thread's finally: lease.release() to run.
        deadline = time.monotonic() + 1.0
        summary = ac.get_dashboard_summary()
        while summary["stats"]["total_requests"] < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
            summary = ac.get_dashboard_summary()
        assert summary["stats"]["total_requests"] == 1
        assert summary["stats"]["total_errors"] == 0
        user_usage = ac.get_user_usage(user["id"])["user"]
        assert user_usage["total_requests"] == 1
        assert user_usage["total_prompt_tokens"] == 42
        assert user_usage["total_completion_tokens"] == 18
        keys = ac.list_keys(user_id=user["id"])
        assert len(keys) == 1
        assert keys[0]["total_requests"] == 1

        # Request 2: Client-history KV reconstruction after node-1 is dead
        multiturn_messages = [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Hello turn 1"},
            {"role": "assistant", "content": "reply from node-2"},
            {"role": "user", "content": "Follow-up turn 2 referencing turn 1"},
        ]
        st2, hdrs2, _ = _http_json(
            gw_port,
            "POST",
            "/v1/chat/completions",
            body={
                "model": "qwen4-fast",
                "messages": multiturn_messages,
                "max_tokens": 64,
            },
            headers=user_hdrs,
        )
        assert st2 == 200
        assert hdrs2.get("x-zako-node") == "node-2"
        assert len(healthy_state.captured_bodies) == 2
        assert healthy_state.captured_bodies[1]["messages"] == multiturn_messages
    finally:
        gw_srv.shutdown()
        gw_srv.server_close()
        gw_thread.join(timeout=2.0)
        healthy_srv.shutdown()
        healthy_srv.server_close()
        healthy_thread.join(timeout=2.0)
        failing_node.close()
        ac.close()


# ----------------------------------------------------------------------
# 3. Zero-Downtime Rolling Worker Upgrade
# ----------------------------------------------------------------------


def test_rolling_worker_upgrade_zero_downtime() -> None:
    secret = "rolling-secret"
    state_a = _MockWorkerState("fast-a", delay_s=0.015, worker_secret=secret)
    state_b = _MockWorkerState("fast-b", delay_s=0.015, worker_secret=secret)
    srv_a, port_a, th_a = _start_mock_worker(state_a)
    srv_b, port_b, th_b = _start_mock_worker(state_b)

    router = ClusterRouter([], worker_secret=secret)
    gw_srv, gw_port, gw_thread = _start_gateway(router, worker_secret=secret)

    try:
        hdrs = {"X-Zako-Worker-Secret": secret}
        for name, port in (("fast-a", port_a), ("fast-b", port_b)):
            st, _, _ = _http_json(
                gw_port,
                "POST",
                "/internal/cluster/register",
                body={
                    "name": name,
                    "url": f"http://127.0.0.1:{port}",
                    "tier": "fast",
                    "max_ctx": 32768,
                    "max_concurrent": 32,
                    "models": ["qwen4-fast"],
                },
                headers=hdrs,
            )
            assert st == 200

        stop_traffic = threading.Event()
        results: List[Tuple[int, str]] = []
        results_lock = threading.Lock()
        req_counter = [0]

        def _client_loop() -> None:
            while not stop_traffic.is_set():
                with results_lock:
                    idx = req_counter[0]
                    req_counter[0] += 1
                try:
                    st, resp_hdrs, _ = _http_json(
                        gw_port,
                        "POST",
                        "/v1/chat/completions",
                        body={
                            "model": "qwen4-fast",
                            "messages": [{"role": "user", "content": f"ping-{idx}"}],
                            "max_tokens": 16,
                        },
                    )
                    node_used = resp_hdrs.get("x-zako-node") or ""
                except Exception:
                    st, node_used = 0, ""
                with results_lock:
                    results.append((st, node_used))

        clients = [threading.Thread(target=_client_loop, daemon=True) for _ in range(4)]
        for t in clients:
            t.start()

        # Warmup until requests are flowing
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            with results_lock:
                if len(results) >= 8:
                    break
            time.sleep(0.01)

        # 1. Drain fast-a
        st_drain, _, drain_body = _http_json(
            gw_port,
            "POST",
            "/internal/cluster/drain",
            body={"name": "fast-a", "draining": True},
            headers=hdrs,
        )
        assert st_drain == 200
        assert drain_body["draining"] is True

        # Wait for any in-flight requests on fast-a to complete
        drain_wait_deadline = time.monotonic() + 2.0
        while time.monotonic() < drain_wait_deadline:
            node_a = router.get_node("fast-a")
            if node_a is not None and node_a.active_requests == 0 and state_a.in_flight == 0:
                break
            time.sleep(0.01)

        with state_a.lock:
            count_a_while_draining_start = state_a.request_count

        # Keep serving traffic while fast-a is draining -> 0 new requests may hit fast-a
        time.sleep(0.25)
        with state_a.lock:
            count_a_while_draining_end = state_a.request_count
        assert count_a_while_draining_end == count_a_while_draining_start

        # 2. Deregister fast-a while traffic continues on fast-b
        st_dereg, _, dereg_body = _http_json(
            gw_port,
            "POST",
            "/internal/cluster/deregister",
            body={"name": "fast-a"},
            headers=hdrs,
        )
        assert st_dereg == 200
        assert dereg_body["deregistered"] is True
        time.sleep(0.15)

        # 3. Re-register fast-a
        st_rereg, _, rereg_body = _http_json(
            gw_port,
            "POST",
            "/internal/cluster/register",
            body={
                "name": "fast-a",
                "url": f"http://127.0.0.1:{port_a}",
                "tier": "fast",
                "max_ctx": 32768,
                "max_concurrent": 32,
                "models": ["qwen4-fast"],
            },
            headers=hdrs,
        )
        assert st_rereg == 200
        assert rereg_body["registered"] is True
        assert rereg_body["node"]["draining"] is False
        assert rereg_body["node"]["healthy"] is True

        time.sleep(0.15)
        stop_traffic.set()
        for t in clients:
            t.join(timeout=3.0)

        assert len(results) >= 20
        failures = [r for r in results if r[0] != 200]
        assert failures == [], f"Expected 0 failed requests during rolling upgrade, got: {failures}"
        assert state_b.request_count > 0
    finally:
        gw_srv.shutdown()
        gw_srv.server_close()
        gw_thread.join(timeout=2.0)
        srv_a.shutdown()
        srv_a.server_close()
        th_a.join(timeout=2.0)
        srv_b.shutdown()
        srv_b.server_close()
        th_b.join(timeout=2.0)


# ----------------------------------------------------------------------
# 4. Per-Node TPS, TTFT, Utilization, and Prefix Cache Hit Metrics
# ----------------------------------------------------------------------


def test_per_node_tps_ttft_utilization_and_cache_hit_metrics() -> None:
    ac = AccessController(
        ":memory:",
        require_auth=True,
        bootstrap_admin_key="admin-metrics-key",
        flush_on_close=False,
    )
    admin_hdrs = {"Authorization": "Bearer admin-metrics-key"}

    hold_event = threading.Event()
    entered_event = threading.Event()
    # Initially unblocked so first two requests complete immediately
    hold_event.set()

    w_state = _MockWorkerState(
        "metrics-node",
        delay_s=0.015,
        stream_chunk_delay_s=0.015,
        prompt_tokens=30,
        completion_tokens=40,
        hold_event=hold_event,
        entered_event=entered_event,
    )
    w_srv, w_port, w_thread = _start_mock_worker(w_state)
    node = BackendNode(
        name="metrics-node",
        url=f"http://127.0.0.1:{w_port}",
        tier="fast",
        max_ctx=32768,
        max_concurrent=4,
    )
    router = ClusterRouter([node])
    gw_srv, gw_port, gw_thread = _start_gateway(router, ac)

    try:
        shared_system = "Shared system prefix for cache hit tracking across turns. " * 60
        first_user = "Initial conversation turn for prefix stickiness."

        # 1. Non-streaming request (populates prefix cache, avg_tps, avg_ttft_ms)
        st1, _, _ = _http_json(
            gw_port,
            "POST",
            "/v1/chat/completions",
            body={
                "model": "qwen4-fast",
                "messages": [
                    {"role": "system", "content": shared_system},
                    {"role": "user", "content": first_user},
                ],
                "stream": False,
                "max_tokens": 64,
            },
            headers=admin_hdrs,
        )
        assert st1 == 200

        # 2. Streaming follow-up with SAME prefix (triggers cache hit + SSE TTFT/TPS)
        st2, _, raw_sse = _http_request(
            gw_port,
            "POST",
            "/v1/chat/completions",
            body={
                "model": "qwen4-fast",
                "messages": [
                    {"role": "system", "content": shared_system},
                    {"role": "user", "content": first_user},
                    {"role": "assistant", "content": "reply 1"},
                    {"role": "user", "content": "turn 2 stream"},
                ],
                "stream": True,
                "max_tokens": 64,
            },
            headers=admin_hdrs,
        )
        assert st2 == 200
        assert b"[DONE]" in raw_sse

        # 3. Hold a 3rd follow-up mid-flight to observe non-zero utilization on /admin/api/cluster
        hold_event.clear()
        entered_event.clear()
        inflight_status: List[int] = []

        def _run_held() -> None:
            st, _, _ = _http_json(
                gw_port,
                "POST",
                "/v1/chat/completions",
                body={
                    "model": "qwen4-fast",
                    "messages": [
                        {"role": "system", "content": shared_system},
                        {"role": "user", "content": first_user},
                        {"role": "assistant", "content": "reply 1"},
                        {"role": "user", "content": "turn 2 stream"},
                        {"role": "assistant", "content": "hello world"},
                        {"role": "user", "content": "turn 3 held"},
                    ],
                    "stream": False,
                    "max_tokens": 64,
                },
                headers=admin_hdrs,
            )
            inflight_status.append(st)

        t_held = threading.Thread(target=_run_held, daemon=True)
        t_held.start()
        assert entered_event.wait(timeout=3.0), "Held request never reached mock worker"

        st_cl_mid, _, cl_mid = _http_json(
            gw_port, "GET", "/admin/api/cluster", headers=admin_hdrs
        )
        assert st_cl_mid == 200
        mid_node = next(n for n in cl_mid["nodes"] if n["name"] == "metrics-node")
        assert mid_node["utilization"] == pytest.approx(0.25)  # 1 active / 4 max_concurrent
        assert mid_node["avg_tps"] > 0.0
        assert mid_node["avg_ttft_ms"] > 0.0
        assert mid_node["cache_hit_rate"] > 0.0

        hold_event.set()
        t_held.join(timeout=3.0)
        assert inflight_status == [200]

        st_cl_end, _, cl_end = _http_json(
            gw_port, "GET", "/admin/api/cluster", headers=admin_hdrs
        )
        assert st_cl_end == 200
        end_node = next(n for n in cl_end["nodes"] if n["name"] == "metrics-node")
        assert end_node["avg_tps"] > 0.0
        assert end_node["avg_ttft_ms"] > 0.0
        assert end_node["cache_hit_rate"] == pytest.approx(2.0 / 3.0, abs=1e-3)
        assert end_node["utilization"] == 0.0
    finally:
        hold_event.set()
        gw_srv.shutdown()
        gw_srv.server_close()
        gw_thread.join(timeout=2.0)
        w_srv.shutdown()
        w_srv.server_close()
        w_thread.join(timeout=2.0)
        ac.close()


# ----------------------------------------------------------------------
# 5. Heterogeneous 20 Concurrent Users & Independent Restart Recovery
# ----------------------------------------------------------------------


def test_heterogeneous_20_concurrent_users_and_independent_restart_recovery(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "cluster_wal.db"
    worker_secret = "cluster-prod-secret"

    ac = AccessController(
        db_path,
        require_auth=True,
        bootstrap_admin_key="admin-wal-key",
        no_nvme_writes=False,
        flush_interval_s=0.2,
        flush_on_close=True,
    )
    ac.update_settings(
        {
            "max_users": 64,
            "global_max_concurrent": 64,
            "default_max_ctx": 262144,
            "default_max_tokens": 32768,
            "default_max_concurrent": 8,
            "default_max_rpm": 600,
        }
    )

    users: List[Dict[str, Any]] = []
    for i in range(20):
        u = ac.create_user(f"user-{i:02d}", role="user")
        k = ac.create_key(u["id"], name=f"key-{i:02d}")
        users.append(
            {
                "index": i,
                "user_id": u["id"],
                "username": u["username"],
                "key_id": k["key"]["id"],
                "raw_key": k["raw_key"],
                "is_long": (i % 2 == 1),
            }
        )

    fast_state = _MockWorkerState(
        "fast-32k",
        models=["qwen4-fast"],
        delay_s=0.015,
        prompt_tokens=100,
        completion_tokens=20,
        worker_secret=worker_secret,
    )
    cap_state = _MockWorkerState(
        "cap-256k",
        models=["qwen4-long"],
        delay_s=0.015,
        prompt_tokens=24000,
        completion_tokens=50,
        worker_secret=worker_secret,
    )
    fast_srv, fast_port, fast_thread = _start_mock_worker(fast_state)
    cap_srv, cap_port, cap_thread = _start_mock_worker(cap_state)

    fast_node = BackendNode(
        name="fast-32k",
        url=f"http://127.0.0.1:{fast_port}",
        tier="fast",
        max_ctx=32768,
        max_concurrent=16,
        models=["qwen4-fast"],
    )
    cap_node = BackendNode(
        name="cap-256k",
        url=f"http://127.0.0.1:{cap_port}",
        tier="capacity",
        max_ctx=262144,
        max_concurrent=16,
        models=["qwen4-long"],
    )
    router = ClusterRouter(
        [fast_node, cap_node],
        fast_ctx_threshold=32768,
        strict_node_concurrency=True,
        worker_secret=worker_secret,
    )
    gw_srv, gw_port, gw_thread = _start_gateway(router, ac, worker_secret=worker_secret)

    # Pre-build a ~24K-token prompt (96,000 ASCII chars * 0.25 = 24,000 tokens)
    long_prompt_text = "a " * 48000
    assert estimate_prompt_tokens({"messages": [{"role": "user", "content": long_prompt_text}]}) >= 24000

    gw2_srv = None
    gw2_thread = None
    ac2: Optional[AccessController] = None

    try:
        def _run_user_request(u: Dict[str, Any]) -> Tuple[int, int, str]:
            if u["is_long"]:
                payload = {
                    "model": "qwen4-long",
                    "messages": [{"role": "user", "content": long_prompt_text}],
                    "max_tokens": 16384,  # 24K + 16K = 40K > 32K -> capacity tier
                }
            else:
                payload = {
                    "model": "qwen4-fast",
                    "messages": [{"role": "user", "content": f"short prompt {u['index']}"}],
                    "max_tokens": 64,
                }
            st, resp_hdrs, _ = _http_json(
                gw_port,
                "POST",
                "/v1/chat/completions",
                body=payload,
                headers={"Authorization": f"Bearer {u['raw_key']}"},
                timeout=20.0,
            )
            return u["index"], st, resp_hdrs.get("x-zako-node") or ""

        outcomes: Dict[int, Tuple[int, str]] = {}
        with ThreadPoolExecutor(max_workers=20) as pool:
            futs = [pool.submit(_run_user_request, u) for u in users]
            for fut in as_completed(futs):
                idx, st, node_name = fut.result()
                outcomes[idx] = (st, node_name)

        # Verify 100% completion (zero 5xx) and correct tier routing
        assert len(outcomes) == 20
        for u in users:
            st, node_name = outcomes[u["index"]]
            assert st == 200, f"User {u['username']} got status {st}"
            expected_node = "cap-256k" if u["is_long"] else "fast-32k"
            assert node_name == expected_node

        # Verify zero oversubscription on both workers
        assert fast_state.max_in_flight <= fast_node.max_concurrent
        assert cap_state.max_in_flight <= cap_node.max_concurrent

        # Wait for all 20 server handler threads to finish post-response lease.release()
        deadline = time.monotonic() + 2.0
        summary_before = ac.get_dashboard_summary()
        while (
            summary_before["stats"].get("active_requests", 0) > 0
            or summary_before["stats"]["total_requests"] < 20
        ) and time.monotonic() < deadline:
            time.sleep(0.01)
            summary_before = ac.get_dashboard_summary()

        # Verify exact per-user, per-key, and per-model usage accounting before restart
        assert summary_before["stats"]["total_requests"] == 20
        assert summary_before["stats"]["total_errors"] == 0
        assert summary_before["stats"]["total_prompt_tokens"] == 10 * 100 + 10 * 24000
        assert summary_before["stats"]["total_completion_tokens"] == 10 * 20 + 10 * 50

        users_by_id = {u["id"]: u for u in ac.list_users()}
        keys_by_id = {k["id"]: k for k in ac.list_keys()}
        for u in users:
            u_row = users_by_id[u["user_id"]]
            k_row = keys_by_id[u["key_id"]]
            assert u_row["total_requests"] == 1
            assert u_row["total_prompt_tokens"] == (24000 if u["is_long"] else 100)
            assert u_row["total_completion_tokens"] == (50 if u["is_long"] else 20)
            assert k_row["total_requests"] == 1

        model_rows = ac.list_model_usage()
        fast_model_reqs = sum(r["total_requests"] for r in model_rows if r["model"] == "qwen4-fast")
        long_model_reqs = sum(r["total_requests"] for r in model_rows if r["model"] == "qwen4-long")
        assert fast_model_reqs == 10
        assert long_model_reqs == 10

        # Shut down gateway #1 and close AccessController (flush_on_close=True flushes WAL)
        gw_srv.shutdown()
        gw_srv.server_close()
        gw_thread.join(timeout=2.0)
        ac.close()

        # Restart gateway #2 on the SAME SQLite WAL database with an empty router
        ac2 = AccessController(
            db_path,
            require_auth=True,
            no_nvme_writes=False,
            flush_interval_s=0.2,
            flush_on_close=True,
        )
        router2 = ClusterRouter(
            [],
            fast_ctx_threshold=32768,
            strict_node_concurrency=True,
            worker_secret=worker_secret,
        )
        gw2_srv, gw2_port, gw2_thread = _start_gateway(router2, ac2, worker_secret=worker_secret)

        # Verify all 20 users (+ bootstrap admin), 20 user keys, and flushed counters survived
        summary_after = ac2.get_dashboard_summary()
        assert summary_after["stats"]["total_users"] == 21
        assert summary_after["stats"]["total_requests"] == 20
        assert summary_after["stats"]["total_prompt_tokens"] == 10 * 100 + 10 * 24000
        assert summary_after["stats"]["total_completion_tokens"] == 10 * 20 + 10 * 50

        users_after = {u["id"]: u for u in ac2.list_users()}
        keys_after = {k["id"]: k for k in ac2.list_keys()}
        for u in users:
            assert u["user_id"] in users_after
            assert users_after[u["user_id"]]["total_requests"] == 1
            assert u["key_id"] in keys_after
            assert keys_after[u["key_id"]]["total_requests"] == 1

        # Independent worker restart recovery: heartbeat -> 404 -> re-register -> 200
        w_hdrs = {"X-Zako-Worker-Secret": worker_secret}
        st_hb_404, _, hb_err = _http_json(
            gw2_port,
            "POST",
            "/internal/cluster/heartbeat",
            body={"name": "fast-32k", "queue_depth": 0},
            headers=w_hdrs,
        )
        assert st_hb_404 == 404
        assert hb_err["error"]["code"] == "node_not_found"

        st_rereg, _, rereg_resp = _http_json(
            gw2_port,
            "POST",
            "/internal/cluster/register",
            body={
                "name": "fast-32k",
                "url": f"http://127.0.0.1:{fast_port}",
                "tier": "fast",
                "max_ctx": 32768,
                "max_concurrent": 16,
                "models": ["qwen4-fast"],
            },
            headers=w_hdrs,
        )
        assert st_rereg == 200
        assert rereg_resp["registered"] is True

        st_hb_ok, _, hb_ok = _http_json(
            gw2_port,
            "POST",
            "/internal/cluster/heartbeat",
            body={"name": "fast-32k", "queue_depth": 0},
            headers=w_hdrs,
        )
        assert st_hb_ok == 200
        assert hb_ok["ok"] is True

        # Verify persisted user key still authenticates and routes to recovered worker
        st_post, hdrs_post, _ = _http_json(
            gw2_port,
            "POST",
            "/v1/chat/completions",
            body={
                "model": "qwen4-fast",
                "messages": [{"role": "user", "content": "post-restart check"}],
                "max_tokens": 32,
            },
            headers={"Authorization": f"Bearer {users[0]['raw_key']}"},
        )
        assert st_post == 200
        assert hdrs_post.get("x-zako-node") == "fast-32k"
    finally:
        if gw2_srv is not None:
            gw2_srv.shutdown()
            gw2_srv.server_close()
        if gw2_thread is not None:
            gw2_thread.join(timeout=2.0)
        if ac2 is not None:
            ac2.close()
        try:
            gw_srv.shutdown()
            gw_srv.server_close()
        except Exception:
            pass
        gw_thread.join(timeout=2.0)
        try:
            ac.close()
        except Exception:
            pass
        fast_srv.shutdown()
        fast_srv.server_close()
        fast_thread.join(timeout=2.0)
        cap_srv.shutdown()
        cap_srv.server_close()
        cap_thread.join(timeout=2.0)
