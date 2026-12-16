"""Unit and live HTTP integration tests for zako_serving.gateway (zako-gateway)."""
from __future__ import annotations

import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import pytest

_TOOLS_DIR = Path(__file__).resolve().parent.parent / "engines" / "zako" / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from zako_serving.access_control import AccessController
from zako_serving.gateway import (
    BackendNode,
    ClusterRouter,
    ClusterSaturatedError,
    create_gateway_server,
    estimate_prompt_tokens,
    extract_prefix_key,
    parse_node_spec,
)


# ----------------------------------------------------------------------
# Unit Tests: parse_node_spec, BackendNode, extract_prefix_key
# ----------------------------------------------------------------------


def test_parse_node_spec_and_serialization() -> None:
    node = parse_node_spec(
        "name=ftc,url=http://100.64.0.11:8989/,tier=fast,"
        "max_ctx=131072,max_concurrent=1,weight=2,models=qwen4|gemma4,api_key=secret_123"
    )
    assert node.name == "ftc"
    assert node.url == "http://100.64.0.11:8989"
    assert node.tier == "fast"
    assert node.max_ctx == 131072
    assert node.max_concurrent == 1
    assert node.weight == 2
    assert node.models == ["qwen4", "gemma4"]
    assert node.api_key == "secret_123"
    assert node.supports_model("qwen4")
    assert node.supports_model("gemma4")
    assert not node.supports_model("llama3")

    d = node.to_dict()
    assert "api_key" not in d
    assert d["has_api_key"] is True
    assert d["name"] == "ftc"
    assert d["tier"] == "fast"

    with pytest.raises(ValueError):
        parse_node_spec("url=http://127.0.0.1:8000")
    with pytest.raises(ValueError):
        parse_node_spec("name=bad,url=http://127.0.0.1:8000,tier=invalid")


def test_extract_prefix_key_determinism_and_multiturn_stickiness() -> None:
    sys_prompt = "You are a helpful coding assistant. " * 80  # > 2048 chars
    turn1 = {
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "Write quicksort"},
        ],
    }
    turn2 = {
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "Write quicksort"},
            {"role": "assistant", "content": "Here is quicksort..."},
            {"role": "user", "content": "Now make it iterative"},
        ],
    }
    k1 = extract_prefix_key(turn1)
    k2 = extract_prefix_key(turn2)
    assert k1 == k2
    assert k1.startswith("qwen4-35b-a3b|")

    # Different model yields different key
    turn_other_model = dict(turn1, model="gemma4-26b")
    assert extract_prefix_key(turn_other_model) != k1

    # Raw completions prompt works deterministically
    pk_a = extract_prefix_key({"model": "qwen4", "prompt": "def fib(n):"})
    pk_b = extract_prefix_key({"model": "qwen4", "prompt": "def fib(n):"})
    assert pk_a == pk_b and pk_a == "qwen4|def fib(n):"

    assert extract_prefix_key({}) == ""


# ----------------------------------------------------------------------
# Unit Tests: Tier-A Routing (Context, Saturation, Unhealthy Failover)
# ----------------------------------------------------------------------


def test_tier_a_routing_context_saturation_and_failover() -> None:
    ftc = BackendNode(
        name="ftc",
        url="http://127.0.0.1:18001",
        tier="fast",
        max_ctx=32768,
        max_concurrent=2,
    )
    dgx = BackendNode(
        name="dgx",
        url="http://127.0.0.1:18002",
        tier="capacity",
        max_ctx=262144,
        max_concurrent=8,
    )
    router = ClusterRouter([ftc, dgx], fast_ctx_threshold=32768)

    # 1. Short ctx -> fast tier (ftc)
    node, reason = router.select_node(model="qwen4", prompt_tokens_est=1024, prefix_key="k1")
    assert node.name == "ftc"
    assert "fast" in reason

    # 2. Long ctx > 32768 -> capacity tier (dgx)
    node, reason = router.select_node(model="qwen4", prompt_tokens_est=65536, prefix_key="k1")
    assert node.name == "dgx"
    assert "capacity" in reason and "ctx_overflow" in reason

    # 3. Saturate ftc -> short ctx spills to dgx
    router.acquire_node("ftc")
    router.acquire_node("ftc")
    node, reason = router.select_node(model="qwen4", prompt_tokens_est=512, prefix_key="k1")
    assert node.name == "dgx"
    assert "capacity" in reason
    router.release_node("ftc")
    router.release_node("ftc")

    # 4. ftc unhealthy -> short ctx fails over to dgx
    ftc.healthy = False
    node, reason = router.select_node(model="qwen4", prompt_tokens_est=512, prefix_key="k1")
    assert node.name == "dgx"

    # 5. Context exceeding all healthy nodes raises LookupError
    with pytest.raises(LookupError, match="context length"):
        router.select_node(model="qwen4", prompt_tokens_est=500_000)


# ----------------------------------------------------------------------
# Unit Tests: Tier-B Prefix-Sticky HRW Hashing
# ----------------------------------------------------------------------


def test_tier_b_prefix_sticky_hrw_and_failover() -> None:
    nodes = [
        BackendNode(name=f"fast-{i}", url=f"http://127.0.0.1:{18100 + i}", tier="fast", max_ctx=32768)
        for i in range(4)
    ]
    router = ClusterRouter(nodes, fast_ctx_threshold=32768)

    # Same prefix consistently maps to the exact same node
    prefix = "qwen4|system:You are a Rust compiler expert."
    pinned, reason = router.select_node(model="qwen4", prompt_tokens_est=256, prefix_key=prefix)
    assert "sticky" in reason
    for _ in range(15):
        again, _ = router.select_node(model="qwen4", prompt_tokens_est=256, prefix_key=prefix)
        assert again.name == pinned.name

    # Diverse prefixes distribute across multiple nodes
    chosen_names = {
        router.select_node(
            model="qwen4", prompt_tokens_est=128, prefix_key=f"qwen4|session-{i}"
        )[0].name
        for i in range(40)
    }
    assert len(chosen_names) >= 3

    # Marking pinned node unhealthy deterministically fails over to another fast node
    pinned.healthy = False
    backup, _ = router.select_node(model="qwen4", prompt_tokens_est=256, prefix_key=prefix)
    assert backup.name != pinned.name
    for _ in range(10):
        again_backup, _ = router.select_node(model="qwen4", prompt_tokens_est=256, prefix_key=prefix)
        assert again_backup.name == backup.name


# ----------------------------------------------------------------------
# Live Ephemeral HTTP Integration Tests
# ----------------------------------------------------------------------


class _StubBackend:
    """Minimal OpenAI-compatible HTTP backend for live gateway integration tests."""

    def __init__(self, node_name: str, model_ids: List[str]) -> None:
        self.node_name = node_name
        self.model_ids = list(model_ids)
        self.received_bodies: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send_json(200, {"status": "ok", "node": parent.node_name})
                    return
                if self.path == "/v1/models":
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [
                                {"id": mid, "object": "model", "owned_by": parent.node_name}
                                for mid in parent.model_ids
                            ],
                        },
                    )
                    return
                self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                clen = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(clen).decode("utf-8"))
                with parent._lock:
                    parent.received_bodies.append(body)

                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    chunks = [
                        {
                            "id": "chatcmpl-stream-1",
                            "object": "chat.completion.chunk",
                            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello "}, "finish_reason": None}],
                        },
                        {
                            "id": "chatcmpl-stream-1",
                            "object": "chat.completion.chunk",
                            "choices": [{"index": 0, "delta": {"content": f"from {parent.node_name}!"}, "finish_reason": "stop"}],
                        },
                        {
                            "id": "chatcmpl-stream-1",
                            "object": "chat.completion.chunk",
                            "choices": [],
                            "usage": {"prompt_tokens": 25, "completion_tokens": 11, "total_tokens": 36},
                        },
                    ]
                    for ch in chunks:
                        self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                self._send_json(
                    200,
                    {
                        "id": f"chatcmpl-{parent.node_name}",
                        "object": "chat.completion",
                        "model": body.get("model", parent.model_ids[0]),
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": f"reply-from-{parent.node_name}",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 42, "completion_tokens": 17, "total_tokens": 59},
                    },
                )

        class _Server(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self.server = _Server(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _http_req(
    port: int,
    method: str,
    path: str,
    *,
    body: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, Dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
    try:
        hdrs = dict(headers or {})
        raw_body: Optional[bytes] = None
        if body is not None:
            raw_body = json.dumps(body).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
            hdrs["Content-Length"] = str(len(raw_body))
        conn.request(method, path, body=raw_body, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, data
    finally:
        conn.close()


def test_live_gateway_integration_auth_routing_streaming_failover_and_admin() -> None:
    ftc_backend = _StubBackend("ftc", ["qwen4-35b-a3b", "shared-model"])
    dgx_backend = _StubBackend("dgx", ["shared-model", "gemma4-26b"])

    ac = AccessController(
        ":memory:",
        require_auth=True,
        bootstrap_admin_key="zako_adm_gwtest",
    )
    user = ac.create_user(username="alice", role="user", max_tokens=256)
    user_key = ac.create_key(user["id"], name="alice-key")["raw_key"]

    router = ClusterRouter(
        [
            BackendNode(
                name="ftc",
                url=ftc_backend.url,
                tier="fast",
                max_ctx=32768,
                max_concurrent=4,
            ),
            BackendNode(
                name="dgx",
                url=dgx_backend.url,
                tier="capacity",
                max_ctx=262144,
                max_concurrent=8,
            ),
        ],
        fast_ctx_threshold=32768,
    )
    gateway = create_gateway_server("127.0.0.1", 0, router, ac)
    gw_port = gateway.server_address[1]
    gw_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    gw_thread.start()

    admin_hdrs = {"Authorization": "Bearer zako_adm_gwtest"}
    user_hdrs = {"Authorization": f"Bearer {user_key}"}

    try:
        # 1. Gateway health & static UI
        status, _, raw = _http_req(gw_port, "GET", "/health")
        assert status == 200
        health = json.loads(raw)
        assert health["role"] == "gateway"
        assert health["healthy_nodes"] == 2
        assert health["total_nodes"] == 2

        status, _, _ = _http_req(gw_port, "GET", "/admin")
        assert status == 200

        # 2. Auth enforcement: 401 without key, 200 with user key
        status, _, _ = _http_req(gw_port, "GET", "/v1/models")
        assert status == 401

        status, _, raw = _http_req(gw_port, "GET", "/v1/models", headers=user_hdrs)
        assert status == 200
        model_ids = {m["id"] for m in json.loads(raw)["data"]}
        assert model_ids == {"qwen4-35b-a3b", "shared-model", "gemma4-26b"}

        # 3. Short prompt -> X-Zako-Node: ftc, with clamped max_tokens injected
        short_payload = {
            "model": "shared-model",
            "messages": [{"role": "user", "content": "Say hi"}],
            "max_tokens": 9999,
        }
        status, hdrs, raw = _http_req(
            gw_port, "POST", "/v1/chat/completions", body=short_payload, headers=user_hdrs
        )
        assert status == 200
        assert hdrs["x-zako-node"] == "ftc"
        assert "fast" in hdrs["x-zako-route"]
        assert json.loads(raw)["choices"][0]["message"]["content"] == "reply-from-ftc"
        assert ftc_backend.received_bodies[-1]["max_tokens"] == 256

        # 4. Long prompt (> 32768 tokens est -> > 131072 chars) -> X-Zako-Node: dgx
        long_text = "x" * (35_000 * 4)
        assert estimate_prompt_tokens({"messages": [{"role": "user", "content": long_text}]}) > 32768
        long_payload = {
            "model": "shared-model",
            "messages": [{"role": "user", "content": long_text}],
        }
        status, hdrs, raw = _http_req(
            gw_port, "POST", "/v1/chat/completions", body=long_payload, headers=user_hdrs
        )
        assert status == 200
        assert hdrs["x-zako-node"] == "dgx"
        assert "capacity" in hdrs["x-zako-route"]
        assert json.loads(raw)["choices"][0]["message"]["content"] == "reply-from-dgx"

        # 5. Streaming SSE (stream: true) streams all chunks and updates usage in AccessController
        # Wait briefly for prior handler thread's finally: lease.release() to commit
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            before_users = {u["username"]: u for u in ac.list_users()}
            if before_users["alice"]["total_requests"] >= 2:
                break
            time.sleep(0.01)
        before_pt = before_users["alice"]["total_prompt_tokens"]
        before_ct = before_users["alice"]["total_completion_tokens"]

        stream_payload = {
            "model": "shared-model",
            "messages": [{"role": "user", "content": "Stream hello"}],
            "stream": True,
        }
        status, hdrs, raw = _http_req(
            gw_port, "POST", "/v1/chat/completions", body=stream_payload, headers=user_hdrs
        )
        assert status == 200
        assert hdrs["x-zako-node"] == "ftc"
        assert "text/event-stream" in hdrs["content-type"]
        sse_text = raw.decode("utf-8")
        assert "Hello " in sse_text
        assert "from ftc!" in sse_text
        assert "data: [DONE]" in sse_text

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            after_users = {u["username"]: u for u in ac.list_users()}
            if after_users["alice"]["total_requests"] >= 3:
                break
            time.sleep(0.01)
        assert after_users["alice"]["total_prompt_tokens"] == before_pt + 25
        assert after_users["alice"]["total_completion_tokens"] == before_ct + 11

        # 6. Live failover: stop ftc backend -> next short prompt fails over cleanly to dgx
        ftc_backend.stop()
        status, hdrs, raw = _http_req(
            gw_port, "POST", "/v1/chat/completions", body=short_payload, headers=user_hdrs
        )
        assert status == 200
        assert hdrs["x-zako-node"] == "dgx"
        assert "failover" in hdrs["x-zako-route"]
        assert json.loads(raw)["choices"][0]["message"]["content"] == "reply-from-dgx"
        assert router.get_node("ftc").healthy is False

        # 7. Admin cluster endpoints: 403 for non-admin, 200/201 for admin
        status, _, _ = _http_req(gw_port, "GET", "/admin/api/cluster", headers=user_hdrs)
        assert status == 403

        status, _, raw = _http_req(gw_port, "GET", "/admin/api/cluster", headers=admin_hdrs)
        assert status == 200
        cluster = json.loads(raw)
        assert cluster["total_nodes"] == 2
        assert cluster["healthy_nodes"] == 1

        # POST /admin/api/cluster/nodes
        status, _, raw = _http_req(
            gw_port,
            "POST",
            "/admin/api/cluster/nodes",
            body={
                "name": "spare",
                "url": dgx_backend.url,
                "tier": "auto",
                "max_ctx": 65536,
                "max_concurrent": 4,
            },
            headers=admin_hdrs,
        )
        assert status == 201
        assert json.loads(raw)["name"] == "spare"

        # POST /admin/api/cluster/probe
        status, _, raw = _http_req(
            gw_port, "POST", "/admin/api/cluster/probe", headers=admin_hdrs
        )
        assert status == 200
        probed = {n["name"]: n for n in json.loads(raw)["nodes"]}
        assert probed["ftc"]["healthy"] is False
        assert probed["dgx"]["healthy"] is True
        assert probed["spare"]["healthy"] is True

        # DELETE /admin/api/cluster/nodes/<name>
        status, _, raw = _http_req(
            gw_port, "DELETE", "/admin/api/cluster/nodes/spare", headers=admin_hdrs
        )
        assert status == 200
        assert json.loads(raw)["deleted"] is True

        status, _, _ = _http_req(
            gw_port, "DELETE", "/admin/api/cluster/nodes/nonexistent", headers=admin_hdrs
        )
        assert status == 404

        # Standard RBAC admin endpoint sanity check
        status, _, raw = _http_req(gw_port, "GET", "/admin/api/summary", headers=admin_hdrs)
        assert status == 200
        assert json.loads(raw)["stats"]["total_users"] == 2

        # POST /admin/api/flush: 403 for non-admin, 200 {"flushed": True} for admin
        status, _, _ = _http_req(gw_port, "POST", "/admin/api/flush", headers=user_hdrs)
        assert status == 403

        status, _, raw = _http_req(gw_port, "POST", "/admin/api/flush", headers=admin_hdrs)
        assert status == 200
        assert json.loads(raw) == {"flushed": True}
    finally:
        gateway.shutdown()
        gateway.server_close()
        ftc_backend.stop()
        dgx_backend.stop()
        ac.close()


# ----------------------------------------------------------------------
# Audit Fix Tests: #1 (/admin/api/flush), #2 (Multilingual tokens),
#                  #3 (Session/User-Turn prefix key), #6 (Hard concurrency)
# ----------------------------------------------------------------------


def test_estimate_prompt_tokens_multilingual_code_and_khmer_routing() -> None:
    khmer_sample = "សួស្តីពិភពលោក" * 2000  # 26,000 Khmer chars
    cjk_sample = "你好世界人工智能" * 2000  # 16,000 CJK chars
    code_sample = "def f(x): return {k: v*2 + (x[0] & 0xff) for k, v in enumerate(x)};\n" * 400
    english_sample = "the quick brown fox jumps over the lazy dog in the morning sun " * 412

    # Same-length comparison: Khmer/CJK > dense code > English prose
    n = 4000
    est_khmer_n = estimate_prompt_tokens({"prompt": khmer_sample[:n]})
    est_cjk_n = estimate_prompt_tokens({"prompt": cjk_sample[:n]})
    est_code_n = estimate_prompt_tokens({"prompt": code_sample[:n]})
    est_eng_n = estimate_prompt_tokens({"prompt": english_sample[:n]})

    assert est_khmer_n == n  # 1.0 token/char for non-ASCII Khmer
    assert est_cjk_n == n    # 1.0 token/char for non-ASCII CJK
    assert est_khmer_n > est_code_n > est_eng_n
    assert est_eng_n == n // 4  # 0.25 token/char for plain ASCII prose

    # Full "សួស្តីពិភពលោក" * 2000 message includes +4 framing overhead
    est_khmer_msg = estimate_prompt_tokens(
        {"messages": [{"role": "user", "content": khmer_sample}]}
    )
    assert est_khmer_msg >= len(khmer_sample) + 4

    # 40K-char Khmer prompt estimates >= 35,000 tokens and routes to dgx (capacity), not ftc (fast)
    khmer_40k = ("សួស្តីពិភពលោក" * 3200)[:40_000]
    est_40k = estimate_prompt_tokens({"messages": [{"role": "user", "content": khmer_40k}]})
    assert est_40k >= 35_000

    ftc = BackendNode(
        name="ftc",
        url="http://127.0.0.1:18201",
        tier="fast",
        max_ctx=32768,
        max_concurrent=4,
    )
    dgx = BackendNode(
        name="dgx",
        url="http://127.0.0.1:18202",
        tier="capacity",
        max_ctx=262144,
        max_concurrent=8,
    )
    router = ClusterRouter([ftc, dgx], fast_ctx_threshold=32768)
    node, reason = router.select_node(model="qwen4", prompt_tokens_est=est_40k, prefix_key="khmer")
    assert node.name == "dgx"
    assert "capacity" in reason and "ctx_overflow" in reason

    # Empty body still returns 0
    assert estimate_prompt_tokens({}) == 0
    assert estimate_prompt_tokens({"prompt": ""}) == 0


def test_extract_prefix_key_long_shared_system_prompt_session_discrimination() -> None:
    shared_sys = "System policy and instructions. " * 100  # 3200 chars > default max_chars=2048
    assert len(shared_sys) >= 3000

    conv_a_turn1 = {
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": "Draft a Phnom Penh fintech compliance checklist."},
        ],
    }
    conv_a_turn2 = {
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": "Draft a Phnom Penh fintech compliance checklist."},
            {"role": "assistant", "content": "Sure, here is the checklist..."},
            {"role": "user", "content": "Now translate section 2 into Khmer."},
        ],
    }
    conv_b_turn1 = {
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": "Debug a CUDA paged attention kernel crash."},
        ],
    }

    key_a1 = extract_prefix_key(conv_a_turn1)
    key_a2 = extract_prefix_key(conv_a_turn2)
    key_b1 = extract_prefix_key(conv_b_turn1)

    # Same conversation multi-turn keeps identical prefix key for CoW KV reuse
    assert key_a1 == key_a2
    # Distinct conversations sharing a 3000+ char system prompt get different keys
    assert key_a1 != key_b1

    # Distinct body["user"] also discriminates even with identical messages
    conv_user_1 = dict(conv_a_turn1, user="session-alpha")
    conv_user_2 = dict(conv_a_turn1, user="session-beta")
    assert extract_prefix_key(conv_user_1) != extract_prefix_key(conv_user_2)


def test_strict_node_concurrency_and_live_429() -> None:
    backend = _StubBackend("ftc", ["qwen4"])
    try:
        # 1. Unit test: strict_node_concurrency=True (default) raises ClusterSaturatedError
        strict_node = BackendNode(
            name="ftc",
            url=backend.url,
            tier="fast",
            max_ctx=32768,
            max_concurrent=1,
        )
        strict_router = ClusterRouter([strict_node], fast_ctx_threshold=32768)
        assert strict_router.strict_node_concurrency is True
        assert strict_router.get_cluster_status()["strict_node_concurrency"] is True

        strict_router.acquire_node("ftc")
        with pytest.raises(ClusterSaturatedError):
            strict_router.select_node(model="qwen4", prompt_tokens_est=128)

        # 2. Unit test: strict_node_concurrency=False falls back to saturated node
        soft_node = BackendNode(
            name="ftc",
            url=backend.url,
            tier="fast",
            max_ctx=32768,
            max_concurrent=1,
        )
        soft_router = ClusterRouter(
            [soft_node], fast_ctx_threshold=32768, strict_node_concurrency=False
        )
        assert soft_router.get_cluster_status()["strict_node_concurrency"] is False
        soft_router.acquire_node("ftc")
        chosen, reason = soft_router.select_node(model="qwen4", prompt_tokens_est=128)
        assert chosen.name == "ftc"
        assert "saturated" in reason
        soft_router.release_node("ftc")

        # 3. Live gateway returns HTTP 429 + Retry-After: 1 when saturated
        gateway = create_gateway_server("127.0.0.1", 0, strict_router, access_controller=None)
        gw_port = gateway.server_address[1]
        gw_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
        gw_thread.start()
        try:
            payload = {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "Hello"}],
            }
            status, hdrs, raw = _http_req(gw_port, "POST", "/v1/chat/completions", body=payload)
            assert status == 429
            assert hdrs.get("retry-after") == "1"
            err = json.loads(raw)["error"]
            assert err["type"] == "rate_limit_error"
            assert err["code"] == "cluster_saturated"

            # Releasing the active slot allows requests again
            strict_router.release_node("ftc")
            status, _, raw = _http_req(gw_port, "POST", "/v1/chat/completions", body=payload)
            assert status == 200
            assert json.loads(raw)["choices"][0]["message"]["content"] == "reply-from-ftc"
        finally:
            gateway.shutdown()
            gateway.server_close()
    finally:
        backend.stop()


def test_select_and_acquire_node_atomic_under_concurrency() -> None:
    """32 threads racing for 4 slots must never oversubscribe max_concurrent."""
    router = ClusterRouter(
        [
            BackendNode(
                name="ftc",
                url="http://127.0.0.1:8989",
                tier="fast",
                max_ctx=32768,
                max_concurrent=4,
            )
        ],
        strict_node_concurrency=True,
    )
    n_threads = 32
    barrier = threading.Barrier(n_threads)
    acquired: list[str] = []
    saturated_count = 0
    res_lock = threading.Lock()

    def worker() -> None:
        nonlocal saturated_count
        barrier.wait()
        try:
            node, _ = router.select_and_acquire_node(
                model="shared-model",
                prompt_tokens_est=128,
                prefix_key="race-test",
            )
            with res_lock:
                acquired.append(node.name)
        except ClusterSaturatedError:
            with res_lock:
                saturated_count += 1

    threads = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert len(acquired) == 4
    assert saturated_count == n_threads - 4
    status = router.get_cluster_status()
    assert status["active_requests"] == 4
    assert status["nodes"][0]["active_requests"] == 4

    for name in acquired:
        router.release_node(name, ok=True)
    assert router.get_cluster_status()["active_requests"] == 0


def test_routing_evaluates_prompt_plus_effective_max_tokens() -> None:
    """24K prompt + 16K output (40K total) must skip a 32K backend and route to 256K."""
    ftc = BackendNode(
        name="ftc",
        url="http://127.0.0.1:18301",
        tier="fast",
        max_ctx=32768,
        max_concurrent=4,
    )
    dgx = BackendNode(
        name="dgx",
        url="http://127.0.0.1:18302",
        tier="capacity",
        max_ctx=262144,
        max_concurrent=8,
    )
    router = ClusterRouter([ftc, dgx], fast_ctx_threshold=32768)

    # 24K input + 16K output = 40K > 32K -> must route to capacity (dgx), never 32K ftc
    chosen, reason = router.select_node(
        model="qwen4",
        prompt_tokens_est=24576,
        max_tokens=16384,
        prefix_key="ctx-sum",
    )
    assert chosen.name == "dgx"
    assert "ctx_overflow" in reason

    # Same via atomic select_and_acquire_node
    acquired, acq_reason = router.select_and_acquire_node(
        model="qwen4",
        prompt_tokens_est=24576,
        max_tokens=16384,
        prefix_key="ctx-sum",
    )
    assert acquired.name == "dgx"
    assert "ctx_overflow" in acq_reason
    router.release_node(acquired.name, ok=True)

    # 24K input + 4K output = 28K <= 32K -> still fits on 32K fast tier
    fast_chosen, _ = router.select_node(
        model="qwen4",
        prompt_tokens_est=24576,
        max_tokens=4096,
        prefix_key="ctx-sum",
    )
    assert fast_chosen.name == "ftc"

    # If only a 32K backend exists, 24K + 16K must fail context check
    ftc_only = ClusterRouter([ftc], fast_ctx_threshold=32768)
    with pytest.raises(LookupError, match="context length"):
        ftc_only.select_node(model="qwen4", prompt_tokens_est=24576, max_tokens=16384)

    # Live HTTP proxy test: ~24K prompt + 16K max_tokens routes to dgx; RBAC clamp to 256 routes to ftc
    ftc_backend = _StubBackend("ftc", ["shared-model"])
    dgx_backend = _StubBackend("dgx", ["shared-model"])
    try:
        ac = AccessController(
            ":memory:",
            require_auth=True,
            bootstrap_admin_key="zako_adm_ctxsum",
        )
        user_high = ac.create_user(username="high_out", role="user", max_tokens=32768, max_ctx=262144)
        key_high = ac.create_key(user_high["id"], name="high-key")["raw_key"]
        user_low = ac.create_user(username="low_out", role="user", max_tokens=256, max_ctx=262144)
        key_low = ac.create_key(user_low["id"], name="low-key")["raw_key"]

        live_router = ClusterRouter(
            [
                BackendNode(name="ftc", url=ftc_backend.url, tier="fast", max_ctx=32768),
                BackendNode(name="dgx", url=dgx_backend.url, tier="capacity", max_ctx=262144),
            ],
            fast_ctx_threshold=32768,
        )
        gateway = create_gateway_server("127.0.0.1", 0, live_router, ac)
        gw_port = gateway.server_address[1]
        gw_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
        gw_thread.start()
        try:
            # ~24K tokens (96,000 ASCII chars -> ~24,000 tokens)
            prompt_24k = "a" * 96000
            status, headers, _ = _http_req(
                gw_port,
                "POST",
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key_high}"},
                body={
                    "model": "shared-model",
                    "messages": [{"role": "user", "content": prompt_24k}],
                    "max_tokens": 16384,
                },
            )
            assert status == 200
            assert headers.get("x-zako-node") == "dgx"

            # Same 24K prompt & 16K requested, but RBAC clamps effective_max_tokens to 256 -> ~24.3K <= 32K -> ftc
            status2, headers2, _ = _http_req(
                gw_port,
                "POST",
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key_low}"},
                body={
                    "model": "shared-model",
                    "messages": [{"role": "user", "content": prompt_24k}],
                    "max_tokens": 16384,
                },
            )
            assert status2 == 200
            assert headers2.get("x-zako-node") == "ftc"
        finally:
            gateway.shutdown()
            gateway.server_close()
    finally:
        ftc_backend.stop()
        dgx_backend.stop()


def test_gateway_user_accounts_first_login_password_change_self_keys_and_usage() -> None:
    """E2E gateway flow: admin creates user (username+email -> zako666), user logs in via cookie,
    is blocked until password change, mints own API key, runs inference, views usage, revokes key."""
    backend = _StubBackend("dgx", ["shared-model"])
    try:
        ac = AccessController(
            ":memory:",
            require_auth=True,
            bootstrap_admin_key="zako_adm_portal_test",
        )
        router = ClusterRouter(
            [BackendNode(name="dgx", url=backend.url, tier="capacity", max_ctx=262144)],
            fast_ctx_threshold=32768,
        )
        gateway = create_gateway_server("127.0.0.1", 0, router, ac)
        gw_port = gateway.server_address[1]
        gw_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
        gw_thread.start()
        try:
            # 0. /account UI assets serve 200
            for asset in ("/account", "/account/account_ui.css", "/account/account_ui.js"):
                st, _, _ = _http_req(gw_port, "GET", asset)
                assert st == 200

            # 1. Admin creates user with username + email (default password zako666)
            st, _, raw = _http_req(
                gw_port,
                "POST",
                "/admin/api/users",
                headers={"Authorization": "Bearer zako_adm_portal_test"},
                body={"username": "koko", "email": "koko@example.com", "role": "user"},
            )
            assert st == 201
            created = json.loads(raw)
            assert created["email"] == "koko@example.com"
            assert created["must_change_password"] is True

            # 2. User logs in with default password zako666 -> gets HttpOnly session cookie + must_change_password
            st, hdrs, raw = _http_req(
                gw_port,
                "POST",
                "/auth/login",
                body={"identifier": "koko", "password": "zako666"},
            )
            assert st == 200
            login_body = json.loads(raw)
            assert login_body["must_change_password"] is True
            set_cookie = hdrs.get("set-cookie", "")
            assert "zako_session=" in set_cookie and "HttpOnly" in set_cookie
            cookie_val = set_cookie.split(";", 1)[0]

            # 3. Before changing password, user is blocked from creating keys and inference
            st, _, raw = _http_req(
                gw_port,
                "POST",
                "/api/me/keys",
                headers={"Cookie": cookie_val},
                body={"name": "early-key"},
            )
            assert st == 403
            assert json.loads(raw)["error"]["code"] == "password_change_required"

            st, _, raw = _http_req(
                gw_port,
                "POST",
                "/v1/chat/completions",
                headers={"Cookie": cookie_val},
                body={"model": "shared-model", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert st == 403
            assert json.loads(raw)["error"]["code"] == "password_change_required"

            # 4. User changes password on first login
            st, headers, raw = _http_req(
                gw_port,
                "POST",
                "/auth/password",
                headers={"Cookie": cookie_val},
                body={"current_password": "zako666", "new_password": "KokoNewPassword123"},
            )
            assert st == 200
            assert json.loads(raw)["must_change_password"] is False
            cookie_val = headers["set-cookie"].split(";", 1)[0]

            # 5. User mints their own API key
            st, _, raw = _http_req(
                gw_port,
                "POST",
                "/api/me/keys",
                headers={"Cookie": cookie_val},
                body={"name": "my-cli-key"},
            )
            assert st == 201
            key_res = json.loads(raw)
            raw_key = key_res["raw_key"]
            key_id = key_res["key"]["id"]

            # 6. User runs inference using their own API key
            st, _, raw = _http_req(
                gw_port,
                "POST",
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                body={"model": "shared-model", "messages": [{"role": "user", "content": "hello"}]},
            )
            assert st == 200

            # 7. User views their own usage (requests, tokens, errors, latency, per-model, per-key)
            st, _, raw = _http_req(gw_port, "GET", "/api/me", headers={"Cookie": cookie_val})
            assert st == 200
            me = json.loads(raw)
            assert me["user"]["total_requests"] == 1
            assert me["user"]["total_errors"] == 0
            assert me["user"]["avg_latency_ms"] >= 0.0
            assert len(me["by_model"]) == 1
            assert me["by_model"][0]["model"] == "shared-model"
            assert len(me["by_key"]) == 1
            assert me["by_key"][0]["total_requests"] == 1

            # 8. User revokes their own key
            st, _, raw = _http_req(
                gw_port,
                "DELETE",
                f"/api/me/keys/{key_id}",
                headers={"Cookie": cookie_val},
            )
            assert st == 200
            assert json.loads(raw)["revoked"] is True
        finally:
            gateway.shutdown()
            gateway.server_close()
    finally:
        backend.stop()


def test_gateway_admin_password_super_admin_2fa_and_model_configs(tmp_path: Path) -> None:
    from zako_serving.totp import compute_totp_code

    ctrl = AccessController(tmp_path / "gw_features.db", bootstrap_admin_key="gw_adm_key")
    router = ClusterRouter([])
    gateway = create_gateway_server(
        host="127.0.0.1",
        port=0,
        router=router,
        access_controller=ctrl,
    )
    gw_port = gateway.server_address[1]
    threading.Thread(target=gateway.serve_forever, daemon=True).start()
    try:
        # 1. Create a user, promote via /admin/api/super-admin/link using bootstrap admin
        st, _, raw = _http_req(
            gw_port,
            "POST",
            "/admin/api/users",
            headers={"Authorization": "Bearer gw_adm_key"},
            body={"username": "boss", "password": "boss-password-123", "role": "user"},
        )
        assert st == 201
        boss_id = json.loads(raw)["id"]

        st, _, raw = _http_req(
            gw_port,
            "POST",
            "/admin/api/super-admin/link",
            headers={"Authorization": "Bearer gw_adm_key"},
            body={"user_id": boss_id},
        )
        assert st == 200
        assert json.loads(raw)["linked_user"]["role"] == "super_admin"

        # 2. Regular admin (non-super_admin) cannot add another admin -> 403
        st, _, raw = _http_req(
            gw_port,
            "POST",
            "/admin/api/users",
            headers={"Authorization": "Bearer gw_adm_key"},
            body={"username": "reg_admin", "password": "reg-admin-pw-123", "role": "admin"},
        )
        assert st == 201
        st, hdrs, _ = _http_req(
            gw_port,
            "POST",
            "/auth/login",
            body={"username": "reg_admin", "password": "reg-admin-pw-123"},
        )
        assert st == 200
        reg_admin_cookie = hdrs["set-cookie"].split(";")[0]
        st, _, raw = _http_req(
            gw_port,
            "POST",
            "/admin/api/users",
            headers={"Cookie": reg_admin_cookie},
            body={"username": "ops1", "role": "admin"},
        )
        assert st == 403
        assert json.loads(raw)["error"]["code"] == "super_admin_required"

        # Fail-closed _require_worker_secret when gateway has no worker_secret configured -> 503
        st, _, raw = _http_req(
            gw_port,
            "POST",
            "/internal/cluster/heartbeat",
            body={"name": "rogue", "url": "http://127.0.0.1:9999"},
        )
        assert st == 503
        assert json.loads(raw)["error"]["code"] == "worker_secret_not_configured"

        # 3. Change admin password via /admin/api/password
        st, _, raw = _http_req(
            gw_port,
            "POST",
            "/admin/api/password",
            headers={"Cookie": reg_admin_cookie},
            body={"current_password": "reg-admin-pw-123", "new_password": "brand-new-admin-pw"},
        )
        assert st == 200
        assert json.loads(raw)["must_change_password"] is False

        # 4. Boss logs in, sets up 2FA, enables 2FA, verifies login requires TOTP
        st, hdrs, raw = _http_req(
            gw_port,
            "POST",
            "/auth/login",
            body={"username": "boss", "password": "boss-password-123"},
        )
        assert st == 200
        boss_cookie = hdrs["set-cookie"].split(";")[0]

        # Empty body with no Content-Length and with Content-Length: 0 must both succeed
        st, _, raw = _http_req(gw_port, "POST", "/api/me/2fa/setup", headers={"Cookie": boss_cookie})
        assert st == 200
        assert json.loads(raw)["secret"]
        st, _, raw = _http_req(
            gw_port,
            "POST",
            "/api/me/2fa/setup",
            headers={"Cookie": boss_cookie, "Content-Length": "0"},
        )
        assert st == 200
        secret = json.loads(raw)["secret"]

        st, _, raw = _http_req(
            gw_port,
            "POST",
            "/api/me/2fa/enable",
            headers={"Cookie": boss_cookie},
            body={"code": compute_totp_code(secret)},
        )
        assert st == 200
        assert json.loads(raw)["totp_enabled"] is True

        st, _, raw = _http_req(
            gw_port,
            "POST",
            "/auth/login",
            body={"username": "boss", "password": "boss-password-123"},
        )
        assert st == 401
        assert json.loads(raw)["error"]["code"] == "totp_required"

        st, hdrs, _ = _http_req(
            gw_port,
            "POST",
            "/auth/login",
            body={"username": "boss", "password": "boss-password-123", "totp_code": compute_totp_code(secret, for_time=time.time()+30)},
        )
        assert st == 200
        boss_cookie = hdrs["set-cookie"].split(";")[0]

        # 5. Super admin creates another admin via session cookie
        st, _, raw = _http_req(
            gw_port,
            "POST",
            "/admin/api/users",
            headers={"Cookie": boss_cookie},
            body={"username": "ops2", "role": "admin"},
        )
        assert st == 201
        assert json.loads(raw)["role"] == "admin"

        # 6. Per-model config CRUD + keep_hot + LiteLLM /model/* endpoints + calculator
        st, _, raw = _http_req(
            gw_port,
            "POST",
            "/model/new",
            headers={"Cookie": boss_cookie},
            body={
                "model_id": "qwen4-35b-a3b",
                "weights_gib": 20.5,
                "max_ctx": 65536,
                "max_slots": 2,
                "keep_hot": True,
                "idle_timeout_sec": 0,
                "host_vram_gib": 128.0,
            },
        )
        assert st == 201
        created_cfg = json.loads(raw)
        assert created_cfg["keep_hot"] is True
        assert created_cfg["resources"]["residency_mode"] == "hot_pinned"

        st, _, raw = _http_req(gw_port, "GET", "/model/info", headers={"Cookie": boss_cookie})
        assert st == 200
        info = json.loads(raw)
        assert any((m.get("model_name") == "qwen4-35b-a3b" or m.get("model_id") == "qwen4-35b-a3b") for m in info["models"])

        st, _, raw = _http_req(
            gw_port,
            "POST",
            "/admin/api/models/calculate",
            headers={"Cookie": boss_cookie},
            body={"weights_gib": 16.0, "max_ctx": 32768, "keep_hot": False, "idle_timeout_sec": 180},
        )
        assert st == 200
        calc = json.loads(raw)["resources"]
        assert calc["keep_hot"] is False
        assert calc["residency_mode"] == "on_demand"

        # 7. Boss disables 2FA and can log in again without TOTP
        st, _, raw = _http_req(
            gw_port,
            "POST",
            "/api/me/2fa/disable",
            headers={"Cookie": boss_cookie},
            body={"password": "boss-password-123"},
        )
        assert st == 200
        assert json.loads(raw)["totp_enabled"] is False

        st, _, _ = _http_req(
            gw_port,
            "POST",
            "/auth/login",
            body={"username": "boss", "password": "boss-password-123"},
        )
        assert st == 200
    finally:
        gateway.shutdown()
        gateway.server_close()
        ctrl.close()


def test_gateway_keepalive_logout_body_does_not_corrupt_next_login(tmp_path: Path) -> None:
    ctrl = AccessController(tmp_path / "gw_keepalive.db", bootstrap_admin_key="gw_adm_key")
    router = ClusterRouter([])
    gateway = create_gateway_server(
        host="127.0.0.1",
        port=0,
        router=router,
        access_controller=ctrl,
    )
    gw_port = gateway.server_address[1]
    threading.Thread(target=gateway.serve_forever, daemon=True).start()
    conn = http.client.HTTPConnection("127.0.0.1", gw_port, timeout=10)
    try:
        # 1. POST /auth/logout with JSON body "{}" on keep-alive connection
        conn.request(
            "POST",
            "/auth/logout",
            body="{}",
            headers={"Content-Type": "application/json", "Connection": "keep-alive"},
        )
        resp1 = conn.getresponse()
        raw1 = resp1.read()
        assert resp1.status == 200
        assert json.loads(raw1)["logged_out"] is True

        # 2. Immediately send POST /auth/login on the SAME keep-alive socket
        conn.request(
            "POST",
            "/auth/login",
            body=json.dumps({"identifier": "admin", "password": "admin"}),
            headers={"Content-Type": "application/json", "Connection": "keep-alive"},
        )
        resp2 = conn.getresponse()
        raw2 = resp2.read()
        assert resp2.status == 200, f"Expected 200, got {resp2.status}: {raw2!r}"
        data2 = json.loads(raw2)
        assert data2["user"]["username"] == "admin"

        # 3. Early-return 401/403 with unread body must also keep socket clean
        conn.request(
            "POST",
            "/admin/api/flush",
            body='{"unused": true}',
            headers={"Content-Type": "application/json", "Connection": "keep-alive"},
        )
        resp3 = conn.getresponse()
        resp3.read()
        assert resp3.status in (401, 403)

        conn.request(
            "POST",
            "/auth/login",
            body=json.dumps({"identifier": "admin", "password": "admin"}),
            headers={"Content-Type": "application/json", "Connection": "keep-alive"},
        )
        resp4 = conn.getresponse()
        raw4 = resp4.read()
        assert resp4.status == 200, f"Expected 200 after early-return error, got {resp4.status}: {raw4!r}"
    finally:
        conn.close()
        gateway.shutdown()
        gateway.server_close()
        ctrl.close()


def test_gateway_system_resources_and_worker_telemetry(tmp_path: Path) -> None:
    health_sys_res = {
        "hostname": "worker-health-node",
        "timestamp": 1700000000.0,
        "uptime_s": 1234.5,
        "cpu": {"percent": 14.2, "cores": 8, "load_1m": 0.5, "load_5m": 0.4, "load_15m": 0.3},
        "memory": {"total_mib": 32768.0, "available_mib": 16384.0, "used_mib": 16384.0, "percent": 50.0},
        "disk": {"total_gib": 500.0, "used_gib": 100.0, "free_gib": 400.0, "percent": 20.0},
        "gpus": [],
    }
    hb_sys_res = {
        "hostname": "worker-hb-node",
        "timestamp": 1700000010.0,
        "uptime_s": 5678.0,
        "cpu": {"percent": 42.0, "cores": 16, "load_1m": 2.0, "load_5m": 1.8, "load_15m": 1.5},
        "memory": {"total_mib": 65536.0, "available_mib": 40000.0, "used_mib": 25536.0, "percent": 39.0},
        "disk": {"total_gib": 1000.0, "used_gib": 250.0, "free_gib": 750.0, "percent": 25.0},
        "gpus": [{"index": 0, "name": "RTX 5070 Ti", "vram_used_mib": 8192.0, "vram_total_mib": 16384.0}],
    }

    class _HealthTelemetryHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/health":
                raw = json.dumps({"status": "ok", "system_resources": health_sys_res}).encode("utf-8")
            elif self.path == "/v1/models":
                raw = json.dumps({"object": "list", "data": [{"id": "qwen4-probed"}]}).encode("utf-8")
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    worker_srv = ThreadingHTTPServer(("127.0.0.1", 0), _HealthTelemetryHandler)
    worker_port = worker_srv.server_address[1]
    threading.Thread(target=worker_srv.serve_forever, daemon=True).start()

    ctrl = AccessController(tmp_path / "gw_sysres.db", bootstrap_admin_key="gw_sysres_admin")
    regular_user = ctrl.create_user("sysres_user", role="user")
    user_key = ctrl.create_key(regular_user["id"], name="u")["raw_key"]

    router = ClusterRouter(
        [
            BackendNode(
                name="probed-worker",
                url=f"http://127.0.0.1:{worker_port}",
                tier="fast",
            )
        ],
        worker_secret="gw-secret",
    )
    gateway = create_gateway_server(
        host="127.0.0.1",
        port=0,
        router=router,
        access_controller=ctrl,
    )
    gw_port = gateway.server_address[1]
    threading.Thread(target=gateway.serve_forever, daemon=True).start()

    admin_hdrs = {"Authorization": "Bearer gw_sysres_admin"}
    user_hdrs = {"Authorization": f"Bearer {user_key}"}
    worker_hdrs = {"X-Zako-Worker-Secret": "gw-secret"}
    try:
        # 1. Auth guards on /admin/api/system-resources
        st, _, _ = _http_req(gw_port, "GET", "/admin/api/system-resources")
        assert st == 401
        st, _, _ = _http_req(gw_port, "GET", "/admin/api/system-resources", headers=user_hdrs)
        assert st == 403

        # 2. Probe worker /health to ingest system_resources
        st, _, _ = _http_req(gw_port, "POST", "/admin/api/cluster/probe", headers=admin_hdrs)
        assert st == 200

        # 3. Register a second worker and push system_resources via heartbeat
        st, _, _ = _http_req(
            gw_port,
            "POST",
            "/internal/cluster/register",
            headers=worker_hdrs,
            body={
                "name": "hb-worker",
                "url": "http://127.0.0.1:19999",
                "tier": "capacity",
                "models": ["qwen4-hb"],
            },
        )
        assert st == 200
        st, _, raw = _http_req(
            gw_port,
            "POST",
            "/internal/cluster/heartbeat",
            headers=worker_hdrs,
            body={
                "name": "hb-worker",
                "active_requests": 2,
                "system_resources": hb_sys_res,
            },
        )
        assert st == 200
        hb_resp = json.loads(raw)
        assert hb_resp["node"]["system_resources"]["hostname"] == "worker-hb-node"

        # 4. GET /admin/api/system-resources surfaces host + both workers' telemetry
        st, _, raw = _http_req(gw_port, "GET", "/admin/api/system-resources", headers=admin_hdrs)
        assert st == 200
        payload = json.loads(raw)
        assert isinstance(payload.get("timestamp"), (int, float))
        assert isinstance(payload.get("host"), dict)
        for key in ("cpu", "memory", "disk", "gpus"):
            assert key in payload["host"]
        by_name = {n["name"]: n for n in payload["nodes"]}
        assert "probed-worker" in by_name
        assert "hb-worker" in by_name
        assert by_name["probed-worker"]["status"] == "healthy"
        assert by_name["probed-worker"]["models"] == ["qwen4-probed"]
        assert by_name["probed-worker"]["system_resources"]["hostname"] == "worker-health-node"
        assert by_name["hb-worker"]["tier"] == "capacity"
        assert by_name["hb-worker"]["active_requests"] == 2
        assert by_name["hb-worker"]["system_resources"]["hostname"] == "worker-hb-node"
        assert by_name["hb-worker"]["system_resources"]["gpus"][0]["name"] == "RTX 5070 Ti"

        # 5. GET /admin/api/overview and /admin/api/summary include system_resources {host, nodes}
        for ep in ("/admin/api/overview", "/admin/api/summary"):
            st, _, raw = _http_req(gw_port, "GET", ep, headers=admin_hdrs)
            assert st == 200
            ov = json.loads(raw)
            assert isinstance(ov.get("system_resources"), dict)
            assert "host" in ov["system_resources"]
            assert isinstance(ov["system_resources"].get("nodes"), list)
            assert len(ov["system_resources"]["nodes"]) == 2
    finally:
        gateway.shutdown()
        gateway.server_close()
        worker_srv.shutdown()
        worker_srv.server_close()
        ctrl.close()

def test_operator_controls_persist_and_enforce_rbac(tmp_path):
    from zako_serving.access_control import UnauthorizedError
    db = tmp_path / "operator.db"
    ac = AccessController(db, bootstrap_admin_key="fixture-admin-key")
    node = BackendNode("node-a", "http://127.0.0.1:1", max_concurrent=4, models=["model-a"])
    router = ClusterRouter([node], strict_node_concurrency=False)
    gateway = create_gateway_server("127.0.0.1", 0, router, ac)
    port = gateway.server_address[1]
    thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    thread.start()
    admin = {"Authorization": "Bearer fixture-admin-key"}
    def req(method, path, body=None, headers=admin):
        st, _, raw = _http_req(port, method, path, body=body, headers=headers)
        return st, json.loads(raw)
    try:
        assert req("GET","/admin/api/operations/overview",headers={})[0] == 401
        regular = ac.create_user("operator", role="admin", password="fixture-operator-password", must_change_password=False)
        regular_key = ac.create_key(regular["id"], "fixture")["raw_key"]
        regular_headers = {"Authorization": "Bearer " + regular_key}
        assert req("GET","/admin/api/operations/overview",headers=regular_headers)[0] == 200
        assert req("GET","/admin/api/operations/sessions",headers=regular_headers)[0] == 403
        assert req("POST","/admin/api/operations/node-policy",{"node":"node-a","hold":True},regular_headers)[0] == 403
        assert req("POST","/admin/api/operations/node-policy",{"node":"node-a","weight":101})[0] == 400
        assert req("POST","/admin/api/operations/node-policy",{"node":"node-a","hold":True,"weight":3,"concurrency_cap":1})[0] == 200
        router.heartbeat_node("node-a",draining=False)
        assert router.get_node("node-a").operator_hold
        with pytest.raises(LookupError):
            router.select_node(model="model-a")
        router.register_node(BackendNode("node-a","http://127.0.0.1:1",max_concurrent=4,models=["model-a"]))
        assert router.get_node("node-a").operator_hold
        assert req("POST","/admin/api/operations/node-policy",{"node":"node-a","hold":False})[0] == 200
        assert router.get_node("node-a").effective_weight == 3
        assert router.get_node("node-a").effective_concurrency == 1
        router.acquire_node("node-a")
        with pytest.raises(ClusterSaturatedError):
            router.select_node(model="model-a")
        router.release_node("node-a")
        session = ac.login("operator","fixture-operator-password")["session_token"]
        st, sessions = req("GET","/admin/api/operations/sessions")
        assert st == 200
        sid = next(row["id"] for row in sessions["sessions"] if row["user_id"] == regular["id"])
        assert req("POST","/admin/api/operations/sessions/revoke",{"id":sid}) == (200, {"revoked":True})
        with pytest.raises(UnauthorizedError):
            ac.authenticate_session(session)
        st, snapshot = req("GET","/admin/api/operations/export")
        assert st == 200 and "users" in snapshot and "node_policies" in snapshot
        serialized = json.dumps(snapshot)
        assert "fixture-admin-key" not in serialized and "fixture-operator-password" not in serialized
        st, audit = req("GET","/admin/api/operations/audit?limit=3")
        assert st == 200 and len(audit["events"]) == 3
        assert all("timestamp" in row and "route" in row for row in audit["events"])
        st, older = req("GET","/admin/api/operations/audit?before="+str(audit["next_before"]))
        assert st == 200
        assert all(row["id"] < audit["next_before"] for row in older["events"])
        assert _http_req(port,"GET","/docs")[0] == 302
        assert _http_req(port,"GET","/chat",headers=admin)[0] == 302
        uid = ac.login("admin","admin")["user"]["id"]
        ac.change_password(uid,"admin","fixture-docs-password")
        super_cookie = {"Cookie":"zako_session="+ac.login("admin","fixture-docs-password")["session_token"]}
        user = ac.create_user("docs-reader",role="user",password="fixture-reader-password",must_change_password=False)
        user_cookie = {"Cookie":"zako_session="+ac.login("docs-reader","fixture-reader-password")["session_token"]}
        assert _http_req(port,"GET","/docs/operations",headers=user_cookie)[0] == 403
        status, _, raw = _http_req(port,"GET","/docs",headers=user_cookie)
        assert status == 200 and b"User guide" in raw and b'href="/docs/operations"' not in raw
        for path in ("/docs","/docs/user","/docs/admin","/docs/super-admin","/docs/operations","/docs/api","/docs/cli","/docs/architecture","/docs/models","/docs/benchmarks","/docs/research","/docs/provenance","/docs/serving","/docs/docs.css","/docs/docs.js","/chat"):
            status, headers, raw = _http_req(port,"GET",path,headers=super_cookie)
            assert status == 200 and raw, path
        assert _http_req(port,"GET","/docs/../access_control.py")[0] == 404
    finally:
        gateway.shutdown()
        gateway.server_close()
        thread.join(timeout=2)
        ac.close()
    reopened=AccessController(db)
    try:
        restored=ClusterRouter([BackendNode("node-a","http://127.0.0.1:1",max_concurrent=4)])
        restored.load_node_policies(reopened.list_node_policies())
        assert restored.get_node("node-a").effective_weight == 3
        assert restored.get_node("node-a").effective_concurrency == 1
        assert not restored.get_node("node-a").operator_hold
        assert reopened.list_operator_events()
    finally:
        reopened.close()

def test_model_specific_context_limit_in_mixed_pool():
    node=BackendNode("mixed","http://127.0.0.1:1",max_ctx=262144,
                     models=["short","long"])
    node.discovered_metadata={"short":{"context_window":65536},
                              "long":{"context_window":262144}}
    router=ClusterRouter([node])
    assert router.select_node(model="long",prompt_tokens_est=100000,max_tokens=100)[0] is node
    with pytest.raises(LookupError):
        router.select_node(model="short",prompt_tokens_est=100000,max_tokens=100)


def test_gateway_model_alias_resolution_and_canonical_forwarding() -> None:
    backend = _StubBackend("dgx", ["gemma-4-26b-a4b-it"])
    ac = AccessController(
        ":memory:",
        require_auth=True,
        bootstrap_admin_key="zako_adm_alias",
    )
    ac.upsert_model_config(
        {
            "model_id": "gemma-4-26b-a4b-it",
            "aliases": ["gemma4", "Gemma-4-26B-A4B-IT"],
            "max_ctx": 65536,
            "max_slots": 1,
            "enabled": True,
        }
    )
    user = ac.create_user(username="alias-user", role="user", max_ctx=131072, max_concurrent=60)
    user_key = ac.create_key(user["id"], name="alias-key")["raw_key"]
    user_hdrs = {"Authorization": f"Bearer {user_key}"}

    node = BackendNode(
        name="dgx",
        url=backend.url,
        tier="capacity",
        max_ctx=65536,
        max_concurrent=1,
        models=["gemma-4-26b-a4b-it"],
    )
    node.discovered_metadata = {
        "gemma-4-26b-a4b-it": {
            "id": "gemma-4-26b-a4b-it",
            "aliases": ["gemma4", "Gemma-4-26B-A4B-IT"],
            "context_window": 65536,
            "max_concurrent": 1,
        }
    }
    router = ClusterRouter([node])
    gw = create_gateway_server("127.0.0.1", 0, router, ac)
    gw_port = gw.server_address[1]
    t = threading.Thread(target=gw.serve_forever, daemon=True)
    t.start()
    try:
        for alias in ("gemma4", "GEMMA4", "Gemma-4-26B-A4B-IT"):
            st, hdrs, raw = _http_req(
                gw_port,
                "POST",
                "/v1/chat/completions",
                body={
                    "model": alias,
                    "messages": [{"role": "user", "content": "ping"}],
                },
                headers=user_hdrs,
            )
            assert st == 200, f"Alias {alias!r} failed with {st}: {raw!r}"
            assert hdrs["x-zako-node"] == "dgx"
            assert backend.received_bodies[-1]["model"] == "gemma-4-26b-a4b-it"
    finally:
        gw.shutdown()
        gw.server_close()
        backend.stop()
        ac.close()


def test_mid_stream_client_disconnect_propagates_cancellation_standalone_and_gateway() -> None:
    from zako_serving.http_adapter import ZakoHTTPServer, make_handler
    from zako_serving.service import ServerContext

    class _SlowTokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
            if tokenize:
                return [1, 2, 3]
            return "user: stream forever\nassistant:"

        def encode(self, text: str, add_special_tokens: bool = False):
            return [1, 2, 3]

        def decode(self, ids, skip_special_tokens: bool = False):
            return "".join(f"tok{i} " for i in ids)

        def convert_tokens_to_ids(self, tok: str):
            return -1

    class _SlowCancelWorker:
        def __init__(self) -> None:
            self.max_concurrent = 1
            self.kv_mode = "fp16"
            self.cancelled_ev = threading.Event()
            self.started_ev = threading.Event()
            self.tokens_emitted = 0

        def is_alive(self) -> bool:
            return True

        def stream_tokens(self, prompt_ids, max_tokens, stop_ids, cancel_event=None, sampling=None):
            self.started_ev.set()
            self.tokens_emitted = 0
            try:
                # Yield one token immediately so SSE headers + first chunk reach the client
                self.tokens_emitted += 1
                yield ("tokens", [10])
                for idx in range(200):
                    if cancel_event is not None and cancel_event.is_set():
                        self.cancelled_ev.set()
                        return
                    time.sleep(0.025)
                    if cancel_event is not None and cancel_event.is_set():
                        self.cancelled_ev.set()
                        return
                    self.tokens_emitted += 1
                    yield ("tokens", [11 + (idx % 5)])
                yield ("done", {"completion_tokens": self.tokens_emitted, "prefill_tps": 100.0, "decode_tps": 40.0})
            finally:
                if cancel_event is not None and cancel_event.is_set():
                    self.cancelled_ev.set()

    worker = _SlowCancelWorker()
    ctx = ServerContext(
        worker=worker,
        tokenizer=_SlowTokenizer(),
        model_id="gemma-4-26b-a4b-it",
        default_max_tokens=256,
        default_reasoning_effort="none",
        backend_desc="stub",
        max_seq=65536,
        max_queue=4,
    )
    standalone = ZakoHTTPServer(("127.0.0.1", 0), make_handler(ctx))
    standalone_port = standalone.server_address[1]
    st_thread = threading.Thread(target=standalone.serve_forever, daemon=True)
    st_thread.start()

    node = BackendNode(
        name="worker-1",
        url=f"http://127.0.0.1:{standalone_port}",
        tier="capacity",
        max_ctx=65536,
        max_concurrent=1,
        models=["gemma-4-26b-a4b-it"],
    )
    router = ClusterRouter([node])
    gw = create_gateway_server("127.0.0.1", 0, router, None)
    gw_port = gw.server_address[1]
    gw_thread = threading.Thread(target=gw.serve_forever, daemon=True)
    gw_thread.start()

    def _connect_read_one_chunk_and_abort(target_port: int) -> None:
        conn = http.client.HTTPConnection("127.0.0.1", target_port, timeout=5.0)
        payload = json.dumps(
            {
                "model": "gemma-4-26b-a4b-it",
                "messages": [{"role": "user", "content": "stream forever"}],
                "stream": True,
                "max_tokens": 200,
            }
        ).encode("utf-8")
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=payload,
            headers={"Content-Type": "application/json", "Content-Length": str(len(payload))},
        )
        resp = conn.getresponse()
        assert resp.status == 200
        # Read at least the first SSE line, then disconnect abruptly
        line = resp.readline()
        assert line.startswith(b"data:")
        resp.close()
        conn.close()

    try:
        # 1. Standalone direct SSE disconnect
        worker.cancelled_ev.clear()
        worker.started_ev.clear()
        _connect_read_one_chunk_and_abort(standalone_port)
        assert worker.cancelled_ev.wait(timeout=2.0), "Standalone worker did not observe cancel_event on disconnect"
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            _, snap = ctx.health_snapshot()
            if snap["active_requests"] == 0 and snap["requests_cancelled"] >= 1:
                break
            time.sleep(0.02)
        _, snap = ctx.health_snapshot()
        assert snap["active_requests"] == 0
        assert snap["requests_cancelled"] >= 1
        assert worker.tokens_emitted < 50

        # 2. Gateway -> Worker SSE disconnect propagation
        prev_cancelled = snap["requests_cancelled"]
        worker.cancelled_ev.clear()
        worker.started_ev.clear()
        _connect_read_one_chunk_and_abort(gw_port)
        assert worker.cancelled_ev.wait(timeout=2.0), "Gateway did not propagate disconnect cancellation to worker"
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            _, snap2 = ctx.health_snapshot()
            if snap2["active_requests"] == 0 and snap2["requests_cancelled"] > prev_cancelled and node.active_requests == 0:
                break
            time.sleep(0.02)
        _, snap2 = ctx.health_snapshot()
        assert snap2["active_requests"] == 0
        assert node.active_requests == 0
        assert snap2["requests_cancelled"] > prev_cancelled
        assert worker.tokens_emitted < 50
    finally:
        gw.shutdown()
        gw.server_close()
        standalone.shutdown()
        standalone.server_close()


def test_cluster_router_update_node_unit() -> None:
    node = BackendNode(
        "worker-1",
        "http://127.0.0.1:8081",
        tier="auto",
        max_ctx=32768,
        max_concurrent=2,
        max_memory_gib=16.0,
        weight=1,
    )
    router = ClusterRouter([node])

    assert router.update_node("missing", {"tier": "fast"}) is None

    updated = router.update_node(
        "worker-1",
        {
            "url": "https://worker-1.internal:9443/",
            "tier": "FAST",
            "max_ctx": 65536,
            "max_concurrent": 4,
            "max_memory_gib": 24.5,
            "weight": 1.5,
            "draining": True,
        },
    )
    assert updated is not None
    assert updated["url"] == "https://worker-1.internal:9443"
    assert updated["tier"] == "fast"
    assert updated["max_ctx"] == 65536
    assert updated["max_concurrent"] == 4
    assert updated["max_memory_gib"] == 24.5
    assert updated["effective_max_memory_gib"] == 24.5
    assert updated["weight"] == 1.5
    assert updated["effective_weight"] == 1.5
    assert updated["draining"] is True

    # Heartbeat must not overwrite operator edits
    after_hb = router.heartbeat_node(
        "worker-1",
        max_concurrent=1,
        max_memory_gib=8.0,
        draining=False,
    )
    assert after_hb is not None
    assert after_hb["max_concurrent"] == 4
    assert after_hb["max_memory_gib"] == 24.5
    assert after_hb["draining"] is True

    with pytest.raises(ValueError, match="Unsupported field"):
        router.update_node("worker-1", {"unknown_field": 1})
    with pytest.raises(ValueError, match="At least one editable field"):
        router.update_node("worker-1", {})
    with pytest.raises(ValueError, match="weight"):
        router.update_node("worker-1", {"weight": 0})


def test_admin_edit_registered_worker_patch_put_validation_and_persistence(tmp_path: Path) -> None:
    db = tmp_path / "edit_worker.db"
    ac = AccessController(db, require_auth=True, bootstrap_admin_key="adm-edit-key")
    user = ac.create_user("regular-user", role="user", password="UserPass123!", must_change_password=False)
    user_key = ac.create_key(user["id"], "u1")["raw_key"]
    admin = ac.create_user("ops-admin", role="admin", password="AdminPass123!", must_change_password=False)
    admin_key = ac.create_key(admin["id"], "a1")["raw_key"]

    drain_calls: List[bool] = []

    class _DrainHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            if self.path == "/internal/drain":
                payload = json.loads(raw.decode("utf-8"))
                drain_calls.append(bool(payload.get("draining")))
                body = json.dumps({"ok": True, "draining": drain_calls[-1]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    drain_srv = ThreadingHTTPServer(("127.0.0.1", 0), _DrainHandler)
    drain_port = drain_srv.server_address[1]
    drain_thread = threading.Thread(target=drain_srv.serve_forever, daemon=True)
    drain_thread.start()

    node = BackendNode(
        "dgx-1",
        f"http://127.0.0.1:{drain_port}",
        tier="auto",
        max_ctx=32768,
        max_concurrent=2,
        max_memory_gib=64.0,
        weight=1,
        models=["model-x"],
    )
    router = ClusterRouter([node])
    gateway = create_gateway_server("127.0.0.1", 0, router, ac)
    gw_port = gateway.server_address[1]
    gw_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    gw_thread.start()

    admin_hdrs = {"Authorization": f"Bearer {admin_key}"}
    user_hdrs = {"Authorization": f"Bearer {user_key}"}

    try:
        # 1. Auth checks: 401 without auth, 403 for non-admin
        st, _, _ = _http_req(gw_port, "PATCH", "/admin/api/cluster/nodes/dgx-1", body={"tier": "fast"})
        assert st == 401
        st, _, _ = _http_req(gw_port, "PUT", "/admin/api/cluster/nodes/dgx-1", body={"tier": "fast"}, headers=user_hdrs)
        assert st == 403

        # 2. Unknown node -> 404 for both PATCH and PUT
        st, _, raw = _http_req(gw_port, "PATCH", "/admin/api/cluster/nodes/ghost", body={"tier": "fast"}, headers=admin_hdrs)
        assert st == 404
        assert "not found" in json.loads(raw)["error"]["message"].lower()

        st, _, raw = _http_req(gw_port, "PUT", "/admin/api/cluster/nodes/ghost", body={"tier": "fast"}, headers=admin_hdrs)
        assert st == 404

        # 3. Strict validation errors -> 400
        invalid_payloads = [
            {},
            {"unknown": 123},
            {"url": "ftp://127.0.0.1:8080"},
            {"url": "not-a-url"},
            {"url": "http://bad host:8080"},
            {"url": 123},
            {"tier": "turbo"},
            {"tier": 1},
            {"max_ctx": 0},
            {"max_ctx": -100},
            {"max_ctx": 1.5},
            {"max_ctx": True},
            {"max_concurrent": 0},
            {"max_concurrent": -1},
            {"max_concurrent": 2.5},
            {"max_concurrent": False},
            {"max_memory_gib": -0.1},
            {"max_memory_gib": True},
            {"max_memory_gib": "16"},
            {"weight": 0},
            {"weight": -1.5},
            {"weight": True},
            {"weight": "2"},
            {"draining": "true"},
            {"draining": 1},
            {"draining": None},
        ]
        for bad in invalid_payloads:
            st, _, raw = _http_req(
                gw_port, "PATCH", "/admin/api/cluster/nodes/dgx-1", body=bad, headers=admin_hdrs
            )
            assert st == 400, f"Expected 400 for {bad!r}, got {st}: {raw!r}"
            assert json.loads(raw)["error"]["message"]

        # 4. Valid partial PATCH update (including draining=True -> forwards drain)
        st, _, raw = _http_req(
            gw_port,
            "PATCH",
            "/admin/api/cluster/nodes/dgx-1",
            body={"tier": "capacity", "max_ctx": 131072, "draining": True},
            headers=admin_hdrs,
        )
        assert st == 200
        resp = json.loads(raw)
        assert resp["ok"] is True
        assert resp["node"]["name"] == "dgx-1"
        assert resp["node"]["tier"] == "capacity"
        assert resp["node"]["max_ctx"] == 131072
        assert resp["node"]["max_concurrent"] == 2
        assert resp["node"]["draining"] is True
        assert drain_calls == [True]

        # 5. Valid full PUT update
        st, _, raw = _http_req(
            gw_port,
            "PUT",
            "/admin/api/cluster/nodes/dgx-1",
            body={
                "url": f"http://127.0.0.1:{drain_port}/",
                "tier": "fast",
                "max_ctx": 65536,
                "max_concurrent": 6,
                "max_memory_gib": 48.5,
                "weight": 2.5,
                "draining": False,
            },
            headers=admin_hdrs,
        )
        assert st == 200
        resp2 = json.loads(raw)
        assert resp2["ok"] is True
        n2 = resp2["node"]
        assert n2["url"] == f"http://127.0.0.1:{drain_port}"
        assert n2["tier"] == "fast"
        assert n2["max_ctx"] == 65536
        assert n2["max_concurrent"] == 6
        assert n2["max_memory_gib"] == 48.5
        assert n2["effective_max_memory_gib"] == 48.5
        assert n2["weight"] == 2.5
        assert n2["effective_weight"] == 2.5
        assert n2["draining"] is False
        assert drain_calls == [True, False]

        # 6. Persistence across subsequent worker heartbeat and re-registration
        hb = router.heartbeat_node(
            "dgx-1",
            max_concurrent=1,
            max_memory_gib=128.0,
            draining=True,
        )
        assert hb is not None
        assert hb["tier"] == "fast"
        assert hb["max_ctx"] == 65536
        assert hb["max_concurrent"] == 6
        assert hb["max_memory_gib"] == 48.5
        assert hb["weight"] == 2.5
        assert hb["draining"] is False

        rereg = router.register_node(
            BackendNode("dgx-1", "http://127.0.0.1:9999", tier="auto", max_ctx=8192, max_concurrent=1, max_memory_gib=0.0, weight=1)
        )
        assert rereg["url"] == f"http://127.0.0.1:{drain_port}"
        assert rereg["tier"] == "fast"
        assert rereg["max_ctx"] == 65536
        assert rereg["max_concurrent"] == 6
        assert rereg["max_memory_gib"] == 48.5
        assert rereg["weight"] == 2.5
        assert rereg["draining"] is False

        # 7. Audit & operator events recorded
        audit_events = ac.list_audit_events(limit=20, event_type="node.updated")
        assert len(audit_events) >= 2
        assert audit_events[0]["target_id"] == "dgx-1"
        assert audit_events[0]["actor_name"] == "ops-admin"
        op_methods = {e["method"] for e in ac.list_operator_events(limit=20)}
        assert {"PATCH", "PUT"} <= op_methods
    finally:
        gateway.shutdown()
        gateway.server_close()
        gw_thread.join(timeout=2)
        drain_srv.shutdown()
        drain_srv.server_close()
        drain_thread.join(timeout=2)
        ac.close()

    # 8. Persistence across gateway restart (fresh AccessController + ClusterRouter)
    reopened = AccessController(db)
    try:
        fresh_node = BackendNode("dgx-1", "http://127.0.0.1:1111", tier="auto", max_ctx=4096, max_concurrent=1, max_memory_gib=0.0, weight=1)
        restored_router = ClusterRouter([fresh_node])
        restored_router.load_node_policies(reopened.list_node_policies())
        restored = restored_router.get_node("dgx-1")
        assert restored is not None
        assert restored.url == f"http://127.0.0.1:{drain_port}"
        assert restored.tier == "fast"
        assert restored.max_ctx == 65536
        assert restored.max_concurrent == 6
        assert restored.max_memory_gib == 48.5
        assert restored.effective_max_memory_gib == 48.5
        assert restored.weight == 2.5
        assert restored.effective_weight == 2.5
        assert restored.draining is False
    finally:
        reopened.close()


# ----------------------------------------------------------------------
# Multi-protocol translation, routing groups, cooldowns & scoped keys
# ----------------------------------------------------------------------


def test_multi_protocol_translation_routes_and_auth() -> None:
    backend = _StubBackend("proto-node", ["shared-model"])
    ac = AccessController(
        ":memory:",
        require_auth=True,
        bootstrap_admin_key="zako_adm_proto",
    )
    user = ac.create_user(username="proto_user", role="user", max_tokens=512)
    user_key = ac.create_key(user["id"], name="proto-key")["raw_key"]

    router = ClusterRouter(
        [
            BackendNode(
                name="proto-node",
                url=backend.url,
                tier="fast",
                max_ctx=32768,
                max_concurrent=4,
                models=["shared-model"],
            )
        ]
    )
    gateway = create_gateway_server("127.0.0.1", 0, router, ac)
    gw_port = gateway.server_address[1]
    gw_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    gw_thread.start()

    try:
        # 1. Anthropic /v1/messages non-streaming via x-api-key
        st, _, raw = _http_req(
            gw_port,
            "POST",
            "/v1/messages",
            headers={"x-api-key": user_key},
            body={
                "model": "shared-model",
                "max_tokens": 128,
                "system": "Be concise",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert st == 200, raw
        anth = json.loads(raw)
        assert anth["type"] == "message"
        assert anth["role"] == "assistant"
        assert anth["content"][0]["text"] == "reply-from-proto-node"

        # 2. Anthropic /v1/messages streaming via x-api-key
        st, hdrs, raw = _http_req(
            gw_port,
            "POST",
            "/v1/messages",
            headers={"x-api-key": user_key},
            body={
                "model": "shared-model",
                "max_tokens": 128,
                "stream": True,
                "messages": [{"role": "user", "content": "Stream me"}],
            },
        )
        assert st == 200
        assert "text/event-stream" in hdrs.get("content-type", "")
        sse_text = raw.decode("utf-8")
        assert "event: message_start" in sse_text
        assert "event: content_block_delta" in sse_text
        assert "event: message_stop" in sse_text

        # 3. OpenAI Responses /v1/responses non-streaming via Authorization: Bearer
        st, _, raw = _http_req(
            gw_port,
            "POST",
            "/v1/responses",
            headers={"Authorization": f"Bearer {user_key}"},
            body={
                "model": "shared-model",
                "input": "Hello responses",
            },
        )
        assert st == 200, raw
        resp_obj = json.loads(raw)
        assert resp_obj["object"] == "response"
        assert resp_obj["status"] == "completed"
        assert resp_obj["output"][0]["content"][0]["text"] == "reply-from-proto-node"

        # 4. OpenAI Responses /v1/responses streaming
        st, hdrs, raw = _http_req(
            gw_port,
            "POST",
            "/v1/responses",
            headers={"Authorization": f"Bearer {user_key}"},
            body={
                "model": "shared-model",
                "input": "Stream responses",
                "stream": True,
            },
        )
        assert st == 200
        sse_resp = raw.decode("utf-8")
        assert "event: response.created" in sse_resp
        assert "event: response.output_text.delta" in sse_resp
        assert "event: response.completed" in sse_resp

        # 5. Gemini :generateContent via x-goog-api-key
        st, _, raw = _http_req(
            gw_port,
            "POST",
            "/v1beta/models/shared-model:generateContent",
            headers={"x-goog-api-key": user_key},
            body={
                "contents": [{"role": "user", "parts": [{"text": "Hello Gemini"}]}],
            },
        )
        assert st == 200, raw
        gem = json.loads(raw)
        assert gem["candidates"][0]["content"]["parts"][0]["text"] == "reply-from-proto-node"

        # 6. Gemini :streamGenerateContent via ?key= query param
        st, hdrs, raw = _http_req(
            gw_port,
            "POST",
            f"/v1beta/models/shared-model:streamGenerateContent?key={user_key}",
            body={
                "contents": [{"role": "user", "parts": [{"text": "Stream Gemini"}]}],
            },
        )
        assert st == 200, raw
        assert "text/event-stream" in hdrs.get("content-type", "")
        assert "candidates" in raw.decode("utf-8")

        # 7. Missing auth rejected with 401
        st, _, _ = _http_req(
            gw_port,
            "POST",
            "/v1/messages",
            body={"model": "shared-model", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert st == 401
    finally:
        gateway.shutdown()
        gateway.server_close()
        gw_thread.join(timeout=2)
        backend.stop()
        ac.close()


def test_routing_groups_crud_persistence_and_5xx_failover(tmp_path: Path) -> None:
    db = tmp_path / "routing_groups.db"
    ac = AccessController(
        str(db),
        require_auth=True,
        bootstrap_admin_key="zako_adm_rg",
    )
    user = ac.create_user(username="rg_user", role="user", max_tokens=256)
    user_key = ac.create_key(user["id"], name="rg-key")["raw_key"]

    # Primary backend always returns HTTP 500
    primary_hits: List[Dict[str, Any]] = []

    class _Failing500Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            primary_hits.append(body)
            raw = json.dumps({"error": {"message": "upstream boom"}}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    fail_srv = ThreadingHTTPServer(("127.0.0.1", 0), _Failing500Handler)
    fail_port = fail_srv.server_address[1]
    fail_thread = threading.Thread(target=fail_srv.serve_forever, daemon=True)
    fail_thread.start()

    backup_backend = _StubBackend("backup-node", ["backup-model"])

    router = ClusterRouter(
        [
            BackendNode(
                name="primary-node",
                url=f"http://127.0.0.1:{fail_port}",
                tier="fast",
                max_ctx=32768,
                max_concurrent=4,
                models=["primary-model"],
            ),
            BackendNode(
                name="backup-node",
                url=backup_backend.url,
                tier="fast",
                max_ctx=32768,
                max_concurrent=4,
                models=["backup-model"],
            ),
        ],
        access_control=ac,
    )
    gateway = create_gateway_server("127.0.0.1", 0, router, ac)
    gw_port = gateway.server_address[1]
    gw_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    gw_thread.start()

    admin_hdrs = {"Authorization": "Bearer zako_adm_rg"}
    user_hdrs = {"Authorization": f"Bearer {user_key}"}

    try:
        # 1. Create routing group via POST
        st, _, raw = _http_req(
            gw_port,
            "POST",
            "/admin/api/routing/groups",
            headers=admin_hdrs,
            body={
                "name": "coding-group",
                "members": ["primary-model", "backup-model"],
                "strategy": "priority",
                "description": "Primary with failover",
            },
        )
        assert st == 200, raw
        assert json.loads(raw)["ok"] is True

        # 2. List groups via GET
        st, _, raw = _http_req(gw_port, "GET", "/admin/api/routing/groups", headers=admin_hdrs)
        assert st == 200
        groups = json.loads(raw)["groups"]
        assert "coding-group" in groups
        assert groups["coding-group"]["members"] == ["primary-model", "backup-model"]

        # 3. Send inference request to "coding-group": primary-node 500s -> failover to backup-node
        st, hdrs, raw = _http_req(
            gw_port,
            "POST",
            "/v1/chat/completions",
            headers=user_hdrs,
            body={
                "model": "coding-group",
                "messages": [{"role": "user", "content": "Hello failover"}],
            },
        )
        assert st == 200, raw
        assert hdrs.get("x-zako-node") == "backup-node"
        assert len(primary_hits) == 1
        assert primary_hits[0]["model"] == "primary-model"
        assert backup_backend.received_bodies[-1]["model"] == "backup-model"
        assert router.cooldowns.status("primary-node")["consecutive_failures"] == 1

        # 4. PUT update group
        st, _, raw = _http_req(
            gw_port,
            "PUT",
            "/admin/api/routing/groups/coding-group",
            headers=admin_hdrs,
            body={"members": ["backup-model"], "strategy": "round_robin", "description": "Updated"},
        )
        assert st == 200
        assert json.loads(raw)["group"]["strategy"] == "round_robin"

        # 5. Persistence across fresh ClusterRouter
        fresh_router = ClusterRouter(access_control=ac)
        assert "coding-group" in fresh_router.routing_groups.list_groups()
        assert fresh_router.routing_groups.list_groups()["coding-group"]["strategy"] == "round_robin"

        # 6. DELETE group (200 then 404)
        st, _, raw = _http_req(
            gw_port, "DELETE", "/admin/api/routing/groups/coding-group", headers=admin_hdrs
        )
        assert st == 200
        assert json.loads(raw)["ok"] is True

        st, _, _ = _http_req(
            gw_port, "DELETE", "/admin/api/routing/groups/coding-group", headers=admin_hdrs
        )
        assert st == 404
    finally:
        gateway.shutdown()
        gateway.server_close()
        gw_thread.join(timeout=2)
        fail_srv.shutdown()
        fail_srv.server_close()
        fail_thread.join(timeout=2)
        backup_backend.stop()
        ac.close()


def test_circuit_breaker_cooldown_clear_and_routing_decisions_log() -> None:
    node_a_backend = _StubBackend("node-a", ["shared-model"])
    node_b_backend = _StubBackend("node-b", ["shared-model"])
    ac = AccessController(
        ":memory:",
        require_auth=True,
        bootstrap_admin_key="zako_adm_cb",
    )
    user = ac.create_user(username="cb_user", role="user", max_tokens=256)
    user_key = ac.create_key(user["id"], name="cb-key")["raw_key"]

    router = ClusterRouter(
        [
            BackendNode(name="node-a", url=node_a_backend.url, tier="fast", max_ctx=32768, max_concurrent=4),
            BackendNode(name="node-b", url=node_b_backend.url, tier="fast", max_ctx=32768, max_concurrent=4),
        ]
    )
    gateway = create_gateway_server("127.0.0.1", 0, router, ac)
    gw_port = gateway.server_address[1]
    gw_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    gw_thread.start()

    admin_hdrs = {"Authorization": "Bearer zako_adm_cb"}
    user_hdrs = {"Authorization": f"Bearer {user_key}"}

    try:
        # Trip circuit breaker on node-a (3 consecutive failures)
        for i in range(3):
            router.cooldowns.record_failure("node-a", f"err-{i}")
        assert router.cooldowns.is_cooling_down("node-a") is True

        # list_nodes() includes cooldown status
        nodes_info = {n["name"]: n for n in router.list_nodes()}
        assert nodes_info["node-a"]["cooldown"]["cooling_down"] is True
        assert nodes_info["node-b"]["cooldown"]["cooling_down"] is False

        # Requests avoid cooling-down node-a and route to node-b
        for _ in range(3):
            st, hdrs, _ = _http_req(
                gw_port,
                "POST",
                "/v1/chat/completions",
                headers=user_hdrs,
                body={"model": "shared-model", "messages": [{"role": "user", "content": "ping"}]},
            )
            assert st == 200
            assert hdrs.get("x-zako-node") == "node-b"

        # Routing decisions log endpoint returns decisions, sticky stats, and cooldowns
        st, _, raw = _http_req(
            gw_port, "GET", "/admin/api/routing/decisions?limit=10", headers=admin_hdrs
        )
        assert st == 200
        dec = json.loads(raw)
        assert len(dec["decisions"]) >= 3
        assert dec["decisions"][0]["node"] == "node-b"
        assert dec["sticky"]["active_entries"] >= 1
        assert dec["cooldowns"]["node-a"]["cooling_down"] is True

        # Clear cooldown via admin API
        st, _, raw = _http_req(
            gw_port,
            "POST",
            "/admin/api/cluster/nodes/node-a/cooldown/clear",
            headers=admin_hdrs,
        )
        assert st == 200
        cleared = json.loads(raw)
        assert cleared["ok"] is True
        assert cleared["cooldown"]["cooling_down"] is False
        assert router.cooldowns.is_cooling_down("node-a") is False

        # Unknown node returns 404
        st, _, _ = _http_req(
            gw_port,
            "POST",
            "/admin/api/cluster/nodes/missing-node/cooldown/clear",
            headers=admin_hdrs,
        )
        assert st == 404
    finally:
        gateway.shutdown()
        gateway.server_close()
        gw_thread.join(timeout=2)
        node_a_backend.stop()
        node_b_backend.stop()
        ac.close()


def test_scoped_virtual_key_policy_enforcement() -> None:
    backend = _StubBackend("kp-node", ["model-a", "model-b"])
    ac = AccessController(
        ":memory:",
        require_auth=True,
        bootstrap_admin_key="zako_adm_kp",
    )
    user = ac.create_user(username="kp_user", role="user", max_tokens=256)

    router = ClusterRouter(
        [
            BackendNode(
                name="kp-node",
                url=backend.url,
                tier="fast",
                max_ctx=32768,
                max_concurrent=4,
                models=["model-a", "model-b"],
            )
        ]
    )
    gateway = create_gateway_server("127.0.0.1", 0, router, ac)
    gw_port = gateway.server_address[1]
    gw_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    gw_thread.start()

    admin_hdrs = {"Authorization": "Bearer zako_adm_kp"}

    try:
        # 1. Create scoped key via POST /admin/api/keys with policy
        st, _, raw = _http_req(
            gw_port,
            "POST",
            "/admin/api/keys",
            headers=admin_hdrs,
            body={
                "user_id": user["id"],
                "name": "scoped-key",
                "policy": {"allowed_models": ["model-a"], "rpm_limit": 2},
            },
        )
        assert st == 201, raw
        created = json.loads(raw)
        key_id = created["key"]["id"]
        scoped_raw_key = created["raw_key"]
        assert created["key"]["policy"]["allowed_models"] == ["model-a"]
        assert created["key"]["policy"]["rpm_limit"] == 2

        # Verify list_api_keys and verify_api_key include policy
        listed = {k["id"]: k for k in ac.list_api_keys(user["id"])}
        assert listed[key_id]["policy"]["allowed_models"] == ["model-a"]
        auth_ctx = ac.verify_api_key(scoped_raw_key)
        assert auth_ctx.policy is not None
        assert auth_ctx.policy["rpm_limit"] == 2

        key_hdrs = {"Authorization": f"Bearer {scoped_raw_key}"}

        # 2. Disallowed model -> 403
        st, _, raw = _http_req(
            gw_port,
            "POST",
            "/v1/chat/completions",
            headers=key_hdrs,
            body={"model": "model-b", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert st == 403
        assert json.loads(raw)["error"]["code"] == "model_not_allowed"

        # 3. Allowed model succeeds up to rpm_limit=2, then 3rd hits 429 with Retry-After
        for _ in range(2):
            st, _, _ = _http_req(
                gw_port,
                "POST",
                "/v1/chat/completions",
                headers=key_hdrs,
                body={"model": "model-a", "messages": [{"role": "user", "content": "ok"}]},
            )
            assert st == 200

        st, hdrs, raw = _http_req(
            gw_port,
            "POST",
            "/v1/chat/completions",
            headers=key_hdrs,
            body={"model": "model-a", "messages": [{"role": "user", "content": "over"}]},
        )
        assert st == 429
        assert "retry-after" in hdrs
        assert json.loads(raw)["error"]["code"] == "rate_limit_rpm"

        # 4. PATCH /admin/api/keys/<key_id>/policy updates allowed_models & rpm_limit
        st, _, raw = _http_req(
            gw_port,
            "PATCH",
            f"/admin/api/keys/{key_id}/policy",
            headers=admin_hdrs,
            body={"allowed_models": ["model-a", "model-b"], "rpm_limit": 10},
        )
        assert st == 200, raw
        patched = json.loads(raw)
        assert patched["ok"] is True
        assert patched["policy"]["allowed_models"] == ["model-a", "model-b"]
        assert patched["policy"]["rpm_limit"] == 10

        # model-b now succeeds
        st, _, _ = _http_req(
            gw_port,
            "POST",
            "/v1/chat/completions",
            headers=key_hdrs,
            body={"model": "model-b", "messages": [{"role": "user", "content": "now allowed"}]},
        )
        assert st == 200

        # Unknown key_id -> 404
        st, _, _ = _http_req(
            gw_port,
            "PATCH",
            "/admin/api/keys/nonexistent-key/policy",
            headers=admin_hdrs,
            body={"rpm_limit": 5},
        )
        assert st == 404
    finally:
        gateway.shutdown()
        gateway.server_close()
        gw_thread.join(timeout=2)
        backend.stop()
        ac.close()


def test_model_policy_sync_on_probe_and_admin_patch(tmp_path):
    """probe_node must populate discovered_metadata and auto-reconcile pin/idle_timeout_sec,
    and PATCH /admin/api/models/<id> must immediately push policy updates to live workers."""
    import http.server

    policy_calls = []
    worker_state = {"pin": False, "idle_timeout_sec": 0.0}

    class _PolicyWorkerHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args, **kwargs):
            return

        def do_GET(self):
            if self.path == "/health":
                payload = json.dumps({"status": "ok"}).encode()
            elif self.path == "/v1/models":
                payload = json.dumps({
                    "object": "list",
                    "data": [{
                        "id": "qwen4-35b-a3b",
                        "object": "model",
                        "pin": worker_state["pin"],
                        "idle_timeout_sec": worker_state["idle_timeout_sec"],
                        "engine_state": "loaded",
                    }],
                }).encode()
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            if self.path == "/internal/engine/policy":
                length = int(self.headers.get("Content-Length", "0") or "0")
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                policy_calls.append(body)
                worker_state["pin"] = bool(body.get("pin", worker_state["pin"]))
                worker_state["idle_timeout_sec"] = float(
                    body.get("idle_timeout_sec", worker_state["idle_timeout_sec"])
                )
                resp = json.dumps({
                    "model": body.get("model", "qwen4-35b-a3b"),
                    "pin": worker_state["pin"],
                    "idle_timeout_sec": worker_state["idle_timeout_sec"],
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return
            self.send_response(404)
            self.end_headers()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _PolicyWorkerHandler)
    w_port = srv.server_address[1]
    w_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    w_thread.start()

    ac = AccessController(
        db_path=str(tmp_path / "access.db"),
        require_auth=True,
        bootstrap_admin_key="sk-zako-admin-policy-test",
    )
    ac.upsert_model_config({
        "model_id": "qwen4-35b-a3b",
        "keep_hot": False,
        "idle_timeout_sec": 300,
    })
    node = BackendNode(
        name="worker-1",
        url=f"http://127.0.0.1:{w_port}",
        tier="capacity",
        models=["qwen4-35b-a3b"],
    )
    router = ClusterRouter(nodes=[node], probe_timeout_s=2.0)
    gateway = create_gateway_server("127.0.0.1", 0, router, ac)
    gw_port = gateway.server_address[1]
    gw_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    gw_thread.start()
    try:
        # 1. probe_node discovers metadata and reconciles idle_timeout_sec=0.0 -> 300.0
        assert router.probe_node(node) is True
        assert "qwen4-35b-a3b" in node.discovered_metadata
        assert worker_state["idle_timeout_sec"] == 300.0
        assert len(policy_calls) == 1
        assert policy_calls[0]["pin"] is False
        assert policy_calls[0]["idle_timeout_sec"] == 300.0

        # 2. PATCH /admin/api/models/<id> immediately pushes keep_hot=True, idle_timeout_sec=0
        admin_hdrs = {"Authorization": "Bearer sk-zako-admin-policy-test"}
        st, _, raw = _http_req(
            gw_port,
            "PATCH",
            "/admin/api/models/qwen4-35b-a3b",
            headers=admin_hdrs,
            body={"keep_hot": True, "idle_timeout_sec": 0},
        )
        assert st == 200, raw
        assert worker_state["pin"] is True
        assert worker_state["idle_timeout_sec"] == 0.0
        assert len(policy_calls) == 2

        # 3. Fallback idle_timeout_s alias also accepted and synced
        st, _, raw = _http_req(
            gw_port,
            "PATCH",
            "/admin/api/models/qwen4-35b-a3b",
            headers=admin_hdrs,
            body={"keep_hot": False, "idle_timeout_s": 180},
        )
        assert st == 200, raw
        assert worker_state["pin"] is False
        assert worker_state["idle_timeout_sec"] == 180.0
        assert len(policy_calls) == 3
    finally:
        gateway.shutdown()
        gateway.server_close()
        gw_thread.join(timeout=2)
        srv.shutdown()
        srv.server_close()
        w_thread.join(timeout=2)
        ac.close()


def test_unified_memory_gpu_excludes_page_cache_from_budget():
    """On unified-memory GPUs (e.g. GB10), memory_used_gib() must use host MemTotal-MemAvailable
    instead of raw cudaMemGetInfo vram_total-vram_free which counts reclaimable page cache."""
    node = BackendNode(
        name="dgx",
        url="http://127.0.0.1:8989",
        tier="capacity",
        max_memory_gib=100.0,
        vram_total_mib=124610.0,
        vram_free_mib=10240.0,  # ~111.7 GiB if page cache counted
        system_resources={
            "memory": {"total_gib": 121.69, "used_gib": 86.5, "available_gib": 35.19},
            "gpus": [{"index": 0, "name": "NVIDIA GB10", "unified_memory": True}],
        },
    )
    assert abs(node.memory_used_gib() - 86.5) < 1e-6
    assert node.is_memory_over_budget() is False

    # Discrete GPU still uses VRAM total - free
    discrete = BackendNode(
        name="ftc",
        url="http://127.0.0.1:8989",
        tier="fast",
        max_memory_gib=14.0,
        vram_total_mib=16384.0,
        vram_free_mib=1024.0,  # 15 GiB used
        system_resources={
            "memory": {"total_gib": 64.0, "used_gib": 12.0, "available_gib": 52.0},
            "gpus": [{"index": 0, "name": "RTX 5070 Ti", "unified_memory": False}],
        },
    )
    assert abs(discrete.memory_used_gib() - 15.0) < 1e-6
    assert discrete.is_memory_over_budget() is True


def test_sticky_session_preserved_across_tier_after_fast_spillover() -> None:
    """Session spilled to capacity while fast is busy stays pinned on capacity when fast frees up."""
    ftc = BackendNode(
        name="ftc",
        url="http://127.0.0.1:18989",
        tier="fast",
        max_ctx=131072,
        max_concurrent=1,
        models=["qwen4-35b-a3b"],
    )
    dgx = BackendNode(
        name="dgx",
        url="http://127.0.0.1:18990",
        tier="capacity",
        max_ctx=131072,
        max_concurrent=8,
        models=["qwen4-35b-a3b"],
    )
    router = ClusterRouter([ftc, dgx], fast_ctx_threshold=131072)

    # Occupy ftc's single slot with Session A
    node_a, _ = router.select_node(
        model="qwen4-35b-a3b",
        prompt_tokens_est=4000,
        max_tokens=1024,
        prefix_key="qwen4-35b-a3b|sys|u0:session-a",
    )
    assert node_a.name == "ftc"
    router.sticky_sessions.pin("qwen4-35b-a3b|sys|u0:session-a", node_a.name, "qwen4-35b-a3b")
    ftc.active_requests = 1

    # Session B arrives while ftc is saturated -> spills to dgx and pins there
    node_b1, reason_b1 = router.select_node(
        model="qwen4-35b-a3b",
        prompt_tokens_est=4000,
        max_tokens=1024,
        prefix_key="qwen4-35b-a3b|sys|u0:session-b",
    )
    assert node_b1.name == "dgx"
    assert "capacity" in reason_b1
    router.sticky_sessions.pin("qwen4-35b-a3b|sys|u0:session-b", node_b1.name, "qwen4-35b-a3b")

    # ftc frees up; Session B's next turn must stay pinned on dgx (no cache bounce!)
    ftc.active_requests = 0
    node_b2, reason_b2 = router.select_node(
        model="qwen4-35b-a3b",
        prompt_tokens_est=4500,
        max_tokens=1024,
        prefix_key="qwen4-35b-a3b|sys|u0:session-b",
    )
    assert node_b2.name == "dgx"
    assert "sticky" in reason_b2

    # Session A still stays pinned on ftc
    node_a2, reason_a2 = router.select_node(
        model="qwen4-35b-a3b",
        prompt_tokens_est=4500,
        max_tokens=1024,
        prefix_key="qwen4-35b-a3b|sys|u0:session-a",
    )
    assert node_a2.name == "ftc"
    assert "sticky" in reason_a2
