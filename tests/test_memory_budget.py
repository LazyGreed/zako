"""Unit tests for v0.2.0 model/host defaults, DGX memory-budget scaling, and Phase 2/3 upgrades."""
from __future__ import annotations

import http.client
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1] / "engines" / "zako" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import serve_zako
from zako_serving.access_control import AccessController, GlobalSettings, LimitExceededError
from zako_serving.gateway import (
    BackendNode,
    ClusterRouter,
    ClusterSaturatedError,
    extract_prefix_key,
    make_gateway_handler,
    parse_node_spec,
)
from zako_serving.http_adapter import ZakoHTTPServer, make_handler
from zako_serving.model_configs import DEFAULT_MODEL_PRESETS, compute_budget_max_slots
from zako_serving.service import ServerContext


class _FakeTokenizer:
    def apply_chat_template(
        self,
        messages: List[Dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> Any:
        text = "".join(f"<|im_start|>{m.get('role','')}\n{m.get('content','')}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
        return self.encode(text) if tokenize else text

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [100 + (ord(c) % 50) for c in text[:64]] or [100]

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return " ".join(f"tok{i}" for i in ids)

    def convert_ids_to_tokens(self, ids: Any) -> Any:
        if isinstance(ids, list):
            return [f"t{i}" for i in ids]
        return f"t{ids}"

    def convert_tokens_to_ids(self, tok: str) -> int:
        mapping = {
            "<|im_end|>": 248046,
            "<|endoftext|>": 248044,
            "<think>": 248068,
            "</think>": 248069,
            "<tool_call>": 248058,
            "</tool_call>": 248059,
        }
        return mapping.get(tok, -1)


class _FakeWorker:
    def __init__(self, *, max_memory_gib: float = 0.0) -> None:
        self.cmd = ["fake-engine", "--serve-stdin"]
        self.batch_mode = False
        self.execution_slots = 1
        self.max_inflight = 1
        self.kv_mode = "int8"
        self.restarts = 0
        self.max_memory_gib = max_memory_gib

    def is_ready(self) -> bool:
        return True

    def backend_status(self) -> str:
        return "ready"

    def stream_tokens(self, req_id, prompt_ids, *args, **kwargs):
        n_prompt = len(prompt_ids) if isinstance(prompt_ids, (list, tuple)) else 4
        yield ("tokens", [101, 102])
        yield (
            "done",
            {
                "prompt_tokens": n_prompt,
                "completion_tokens": 2,
                "decode_ms": 10.0,
                "prefill_ms": 5.0,
                "finish_reason": "stop",
            },
        )


def test_model_and_host_defaults(tmp_path: Path) -> None:
    presets = {p["model_id"]: p for p in DEFAULT_MODEL_PRESETS}
    g4 = presets["gemma-4-26b-a4b-it"]
    assert g4["max_ctx"] == 65536
    assert g4["max_tokens"] == 8192
    assert g4["max_slots"] == 1
    assert g4["kv_mode"] == "fp8"
    assert g4["quant"] == "G4FP4"

    q4 = presets["qwen4-35b-a3b"]
    assert q4["max_ctx"] == 131072
    assert q4["max_tokens"] == 32768
    assert q4["max_slots"] == 1

    gs = GlobalSettings()
    assert gs.default_max_ctx == 131072
    assert gs.default_max_tokens == 32768

    node = BackendNode(name="ftc", url="http://100.64.0.11:8989")
    assert node.max_concurrent == 1
    assert node.max_ctx == 131072
    assert node.max_memory_gib == 0.0

    parsed = parse_node_spec(
        "name=dgx,url=http://100.64.0.12:8989,tier=capacity,max_ctx=131072,max_concurrent=1,max_memory_gib=96"
    )
    assert parsed.max_memory_gib == 96.0
    assert parsed.max_concurrent == 1

    ac = AccessController(tmp_path / "access.db")
    try:
        user = ac.create_user("tester", role="user")
        created = ac.create_key(user["id"], name="k1")
        auth_ctx = ac.authenticate_request({"Authorization": f"Bearer {created['raw_key']}"})
        assert auth_ctx.eff_max_ctx == 131072
        assert auth_ctx.eff_max_tokens == 32768

        # Qwen 4 allows up to 131072 ctx and 32768 tokens
        lease_q4 = ac.check_and_acquire(
            auth_ctx, model="qwen4-35b-a3b", prompt_tokens_est=70000, requested_max_tokens=32768
        )
        assert lease_q4.eff_max_ctx == 131072
        assert lease_q4.clamped_max_tokens == 32768
        lease_q4.release()

        # Gemma 4 clamps to 65536 ctx and 8192 tokens (both canonical and alias)
        lease_g4 = ac.check_and_acquire(
            auth_ctx, model="gemma-4-26b-a4b-it", prompt_tokens_est=1000, requested_max_tokens=32768
        )
        assert lease_g4.eff_max_ctx == 65536
        assert lease_g4.clamped_max_tokens == 8192
        lease_g4.release()

        with pytest.raises(LimitExceededError):
            ac.check_and_acquire(
                auth_ctx, model="gemma4-26b-a4b", prompt_tokens_est=70000, requested_max_tokens=1024
            )
    finally:
        ac.close()


def test_memory_budget_slot_calculation_and_proc_meminfo_fallback(tmp_path: Path) -> None:
    # Tight budget -> 1 slot minimum
    assert compute_budget_max_slots(
        16.0, model_id="qwen4-35b-a3b", max_ctx=131072, kv_mode="int8", max_slots_cap=8
    ) == 1

    # Generous DGX unified-memory budget -> scales up past 1 slot
    dgx_slots = compute_budget_max_slots(
        96.0, model_id="qwen4-35b-a3b", max_ctx=131072, kv_mode="int8", max_slots_cap=8
    )
    assert 2 <= dgx_slots <= 8

    # Gemma 4 capped at 4
    g4_slots = compute_budget_max_slots(
        96.0, model_id="gemma-4-26b-a4b-it", max_ctx=65536, kv_mode="fp8", max_slots_cap=4
    )
    assert 2 <= g4_slots <= 4

    # /proc/meminfo fallback when nvidia-smi reports [N/A] (GB10 unified memory)
    fake_meminfo = tmp_path / "meminfo"
    fake_meminfo.write_text(
        "MemTotal:       131072000 kB\n"
        "MemFree:         20000000 kB\n"
        "MemAvailable:    65536000 kB\n",
        encoding="utf-8",
    )
    ctx = ServerContext(
        worker=_FakeWorker(max_memory_gib=96.0),
        tokenizer=_FakeTokenizer(),
        model_id="qwen4-35b-a3b",
        default_reasoning_effort="high",
        default_max_tokens=32768,
        backend_desc="fake",
        max_seq=131072,
        max_memory_gib=96.0,
    )
    client = serve_zako._WorkerClusterClient(
        ctx=ctx,
        gateway_url=None,
        name="dgx-1",
        url="http://127.0.0.1:8989",
        tier="capacity",
    )
    fake_proc = subprocess.CompletedProcess(
        args=["nvidia-smi"], returncode=0, stdout="[N/A], [N/A]\n", stderr=""
    )
    orig_read_meminfo = serve_zako._WorkerClusterClient._read_proc_meminfo_mib
    with mock.patch("serve_zako.subprocess.run", return_value=fake_proc), mock.patch.object(
        serve_zako._WorkerClusterClient,
        "_read_proc_meminfo_mib",
        staticmethod(lambda path=str(fake_meminfo): orig_read_meminfo(str(fake_meminfo))),
    ):
        total_mib, free_mib = client._read_vram_mib()
    assert total_mib == pytest.approx(128000.0, abs=1.0)
    assert free_mib == pytest.approx(64000.0, abs=1.0)
    caps = client.capabilities()
    assert caps["max_memory_gib"] == 96.0


def test_dynamic_memory_budget_admission_and_policy(tmp_path: Path) -> None:
    dgx_over = BackendNode(
        name="dgx-over",
        url="http://100.64.0.12:8989",
        tier="capacity",
        max_concurrent=4,
        max_memory_gib=80.0,
        vram_total_mib=128.0 * 1024.0,
        vram_free_mib=30.0 * 1024.0,  # 98 GiB used > 80 GiB budget
    )
    dgx_ok = BackendNode(
        name="dgx-ok",
        url="http://100.64.0.13:8989",
        tier="capacity",
        max_concurrent=4,
        max_memory_gib=80.0,
        vram_total_mib=128.0 * 1024.0,
        vram_free_mib=80.0 * 1024.0,  # 48 GiB used <= 80 GiB budget
    )
    assert dgx_over.is_memory_over_budget() is True
    assert dgx_ok.is_memory_over_budget() is False

    router = ClusterRouter([dgx_over, dgx_ok])
    chosen, _ = router.select_node(model="qwen4-35b-a3b")
    assert chosen.name == "dgx-ok"

    # Now apply operator node_policy lowering dgx-ok's budget below its 48 GiB usage
    ac = AccessController(tmp_path / "access.db")
    try:
        pol = ac.set_node_policy("dgx-ok", {"max_memory_gib": 32.0})
        assert pol["max_memory_gib"] == 32.0
        router.load_node_policies(ac.list_node_policies())
        assert dgx_ok.effective_max_memory_gib == 32.0
        assert dgx_ok.is_memory_over_budget() is True
        with pytest.raises(ClusterSaturatedError):
            router.select_node(model="qwen4-35b-a3b")
    finally:
        ac.close()


def test_sse_stream_options_include_usage() -> None:
    ctx = ServerContext(
        worker=_FakeWorker(),
        tokenizer=_FakeTokenizer(),
        model_id="qwen4-35b-a3b",
        default_reasoning_effort="none",
        default_max_tokens=32768,
        backend_desc="fake",
        max_seq=131072,
    )
    srv = ZakoHTTPServer(("127.0.0.1", 0), make_handler(ctx))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        body = json.dumps(
            {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "stream_options": {"include_usage": True},
            }
        )
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        assert resp.status == 200
        raw = resp.read().decode("utf-8")
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()

    data_lines = [
        line[len("data: ") :].strip()
        for line in raw.splitlines()
        if line.startswith("data: ")
    ]
    assert data_lines[-1] == "[DONE]"
    usage_chunk = json.loads(data_lines[-2])
    assert usage_chunk["choices"] == []
    assert usage_chunk["usage"]["prompt_tokens"] > 0
    assert usage_chunk["usage"]["completion_tokens"] == 2
    assert usage_chunk["usage"]["total_tokens"] == (
        usage_chunk["usage"]["prompt_tokens"] + usage_chunk["usage"]["completion_tokens"]
    )


def test_audit_events_table_and_admin_endpoint(tmp_path: Path) -> None:
    ac = AccessController(tmp_path / "access.db", require_auth=True, bootstrap_admin_key="zako_adm_audit")
    try:
        admin_key = ac.bootstrap_admin_key
        assert admin_key
        user = ac.create_user("alice", role="user")
        ac.update_user(user["id"], {"max_rpm": 120})
        k = ac.create_key(user["id"], name="dev")
        ac.revoke_key(k["key"]["id"])
        ac.upsert_model_config({"model_id": "custom-model", "max_ctx": 65536, "max_tokens": 8192})
        ac.set_node_policy("dgx-1", {"max_memory_gib": 96.0})
        ac.update_settings({"default_max_rpm": 90})

        events = ac.list_audit_events(limit=50)
        types = {e["event_type"] for e in events}
        assert {"user.created", "user.updated", "key.created", "key.revoked", "model.upserted", "policy.updated", "settings.updated"} <= types

        ctx = ServerContext(
            worker=_FakeWorker(),
            tokenizer=_FakeTokenizer(),
            model_id="qwen4-35b-a3b",
            default_reasoning_effort="none",
            default_max_tokens=32768,
            backend_desc="fake",
            max_seq=131072,
        )
        srv = ZakoHTTPServer(("127.0.0.1", 0), make_handler(ctx, access_controller=ac))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/admin/api/audit?limit=10", headers={"Authorization": f"Bearer {admin_key}"})
            resp = conn.getresponse()
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            assert len(payload["events"]) >= 7
            conn.close()
        finally:
            srv.shutdown()
            srv.server_close()
    finally:
        ac.close()


def test_graceful_worker_drain_forwarding(tmp_path: Path) -> None:
    received: List[Dict[str, Any]] = []

    class _FakeWorkerDrainHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            received.append(
                {
                    "path": self.path,
                    "secret": self.headers.get("X-Zako-Worker-Secret"),
                    "body": body,
                }
            )
            out = json.dumps({"draining": bool(body.get("draining", True)), "active_requests": 0}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    worker_srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeWorkerDrainHandler)
    wport = worker_srv.server_address[1]
    wt = threading.Thread(target=worker_srv.serve_forever, daemon=True)
    wt.start()

    ac = AccessController(tmp_path / "access.db", require_auth=True, bootstrap_admin_key="zako_adm_drain")
    try:
        admin_key = ac.bootstrap_admin_key
        assert admin_key
        node = BackendNode(name="w1", url=f"http://127.0.0.1:{wport}", max_concurrent=1)
        router = ClusterRouter([node], worker_secret="top-secret")
        gw_srv = ZakoHTTPServer(("127.0.0.1", 0), make_gateway_handler(router, access_controller=ac))
        gport = gw_srv.server_address[1]
        gt = threading.Thread(target=gw_srv.serve_forever, daemon=True)
        gt.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", gport, timeout=5)
            conn.request(
                "POST",
                "/admin/api/cluster/nodes/w1/drain",
                body=json.dumps({"draining": True}),
                headers={
                    "Authorization": f"Bearer {admin_key}",
                    "Content-Type": "application/json",
                },
            )
            resp = conn.getresponse()
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["draining"] is True
            assert data["worker_forwarded"] is True
            assert data["worker_status"] == 200
            conn.close()
        finally:
            gw_srv.shutdown()
            gw_srv.server_close()
    finally:
        ac.close()
        worker_srv.shutdown()
        worker_srv.server_close()

    assert len(received) == 1
    assert received[0]["path"] == "/internal/drain"
    assert received[0]["secret"] == "top-secret"
    assert received[0]["body"] == {"draining": True}


def test_prefix_cache_sticky_routing() -> None:
    n1 = BackendNode(name="worker-a", url="http://100.64.0.11:8989", tier="fast", max_concurrent=2)
    n2 = BackendNode(name="worker-b", url="http://100.64.0.12:8989", tier="fast", max_concurrent=2)
    router = ClusterRouter([n1, n2])

    messages = [
        {"role": "system", "content": "You are Pi, a concise coding agent."},
        {"role": "user", "content": "Inspect gateway.py"},
    ]
    pkey = extract_prefix_key({"model": "qwen4-35b-a3b", "messages": messages})
    assert pkey

    # Find which node would normally lose cold HRW, warm its prefix cache, and confirm affinity wins
    cold_chosen, _ = router.select_node(model="qwen4-35b-a3b", messages=messages)
    other = n2 if cold_chosen.name == "worker-a" else n1
    router.record_node_metrics(other.name, prefix_key=pkey)
    assert pkey in other._recent_prefixes

    warm_chosen, reason = router.select_node(model="qwen4-35b-a3b", messages=messages)
    assert warm_chosen.name == other.name
    assert "sticky" in reason


def test_over_budget_node_resident_model_exemption() -> None:
    def _over_budget_node(discovered_metadata: Dict[str, Dict[str, Any]]) -> BackendNode:
        node = BackendNode(
            name="dgx-over",
            url="http://100.64.0.12:8989",
            tier="capacity",
            max_concurrent=4,
            max_memory_gib=80.0,
            vram_total_mib=128.0 * 1024.0,
            vram_free_mib=30.0 * 1024.0,  # 98 GiB used > 80 GiB budget
            discovered_metadata=discovered_metadata,
        )
        assert node.is_memory_over_budget() is True
        return node

    # (a) Over-budget node rejected when requested model is unloaded or absent
    for meta in (
        {},
        {"qwen4-35b-a3b": {"engine_loaded": False}},
        {"qwen4-35b-a3b": {"engine_state": "unloaded"}},
    ):
        node = _over_budget_node(meta)
        assert node.is_model_loaded("qwen4-35b-a3b") is False
        router = ClusterRouter([node])
        with pytest.raises(ClusterSaturatedError, match="memory budget"):
            router.select_node(model="qwen4-35b-a3b")

    # (b) Over-budget node ALLOWED when requested model is already loaded (engine_loaded=True or engine_state="loaded")
    for meta in (
        {"qwen4-35b-a3b": {"engine_loaded": True}},
        {"qwen4-35b-a3b": {"engine_state": "loaded"}},
    ):
        node = _over_budget_node(meta)
        assert node.is_model_loaded("qwen4-35b-a3b") is True
        router = ClusterRouter([node])
        chosen, _ = router.select_node(model="qwen4-35b-a3b")
        assert chosen.name == "dgx-over"

    # (c) Over-budget node still rejected when a DIFFERENT model is loaded
    other_loaded = _over_budget_node(
        {
            "gemma-4-26b-a4b-it": {"engine_loaded": True, "engine_state": "loaded"},
            "qwen4-35b-a3b": {"engine_loaded": False, "engine_state": "unloaded"},
        }
    )
    assert other_loaded.is_model_loaded("gemma-4-26b-a4b-it") is True
    assert other_loaded.is_model_loaded("qwen4-35b-a3b") is False
    router_other = ClusterRouter([other_loaded])
    with pytest.raises(ClusterSaturatedError, match="memory budget"):
        router_other.select_node(model="qwen4-35b-a3b")
