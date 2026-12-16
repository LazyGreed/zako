"""Unit tests for P0 concurrency reporting and P1 planned-vs-observed config drift."""
from __future__ import annotations

import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sys
import threading
from pathlib import Path
from typing import Any, Dict

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1] / "engines" / "zako" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from serve_zako import _WorkerClusterClient
from zako_serving.access_control import AccessController
from zako_serving.gateway import (
    BackendNode,
    ClusterRouter,
    ClusterSaturatedError,
    create_gateway_server,
)
from zako_serving.http_adapter import ZakoHTTPServer, _compute_live_load, make_handler
from zako_serving.model_discovery import compute_model_drift, reconcile_model_catalog
from zako_serving.native import EngineWorker, _extract_kv_mode_from_cmd, _extract_max_slots_from_cmd
from zako_serving.service import MultiModelRouter, ServerContext


class _StubTokenizer:
    def convert_tokens_to_ids(self, tok: str) -> int:
        return -1


class _StubWorker:
    """Minimal worker stub mimicking EngineWorker attributes without spawning subprocesses."""

    def __init__(
        self,
        *,
        batch_mode: bool = False,
        execution_slots: int = 1,
        max_inflight: int = 1,
        max_seq: int = 65536,
        kv_mode: str | None = None,
        cmd: list[str] | None = None,
    ) -> None:
        self.batch_mode = batch_mode
        self.execution_slots = execution_slots
        self.max_inflight = max_inflight
        self.max_seq = max_seq
        self.kv_mode = kv_mode
        self.cmd = cmd or []
        self.alive = True
        self.last_prompt_tokens = 0
        self.last_prompt_eval_ms = 0.0
        self.last_cache_hit = False
        self.last_prefix_reuse_tokens = 0

    def is_alive(self) -> bool:
        return self.alive

    def shutdown(self) -> None:
        self.alive = False


def _http_json(
    port: int,
    method: str,
    path: str,
    *,
    body: Dict[str, Any] | None = None,
    headers: Dict[str, str] | None = None,
) -> tuple[int, Dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        req_headers = {"Accept": "application/json"}
        if headers:
            req_headers.update(headers)
        payload = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            req_headers["Content-Type"] = "application/json"
        conn.request(method, path, body=payload, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw) if raw else {}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# P0: Native slots vs queue capacity & pooled node aggregation
# ---------------------------------------------------------------------------


def test_p0_engine_worker_parses_max_slots_and_kv_no_64_default() -> None:
    cmd = [
        "/opt/zako/bin/zako_runner",
        "--model",
        "/models/qwen4.gguf",
        "--serve-batch",
        "--max-slots",
        "2",
        "--max-seq",
        "131072",
        "--kv",
        "q4_0",
    ]
    assert _extract_max_slots_from_cmd(cmd) == 2
    assert _extract_kv_mode_from_cmd(cmd) == "q4_0"

    worker = EngineWorker(cmd=cmd, auto_start=False)
    assert worker.batch_mode is True
    assert worker.execution_slots == 2
    assert worker.max_inflight == 2
    assert worker.kv_mode == "q4_0"

    # Equals-sign flag format
    worker_eq = EngineWorker(cmd=["/opt/zako/bin/zako_runner", "--serve-batch", "--max-slots=4", "--kv=f16"], auto_start=False)
    assert worker_eq.execution_slots == 4
    assert worker_eq.max_inflight == 4
    assert worker_eq.kv_mode == "f16"

    # Non-batch stdin mode is always 1 slot even if max_inflight is passed
    worker_stdin = EngineWorker(cmd=["/opt/zako/bin/zako_runner", "--serve-stdin"], auto_start=False)
    assert worker_stdin.batch_mode is False
    assert worker_stdin.execution_slots == 1
    assert worker_stdin.max_inflight == 1


def test_p0_server_context_and_pool_report_true_slots_not_64_or_65() -> None:
    qwen_worker = _StubWorker(
        batch_mode=True,
        execution_slots=2,
        max_inflight=2,
        max_seq=131072,
        kv_mode="q4_0",
        cmd=["zako_runner", "--serve-batch", "--max-slots", "2", "--kv", "q4_0"],
    )
    gemma_worker = _StubWorker(
        batch_mode=False,
        execution_slots=1,
        max_inflight=1,
        max_seq=65536,
        kv_mode="fp16",
        cmd=["zako_runner", "--serve-stdin", "--kv", "fp16"],
    )

    qwen_ctx = ServerContext(
        worker=qwen_worker,
        tokenizer=_StubTokenizer(),
        model_id="qwen4-35b-a3b",
        default_max_tokens=4096,
        default_reasoning_effort="none",
        backend_desc="stub",
        max_seq=131072,
        max_queue=16,
    )
    gemma_ctx = ServerContext(
        worker=gemma_worker,
        tokenizer=_StubTokenizer(),
        model_id="gemma4-26b-a4b",
        default_max_tokens=2048,
        default_reasoning_effort="none",
        backend_desc="stub",
        max_seq=65536,
        max_queue=8,
    )

    # Single context health never reports 64 or confuses max_queue (16) with max_concurrent (2)
    _, qwen_health = qwen_ctx.health_snapshot()
    assert qwen_health["max_concurrent"] == 2
    assert qwen_health["execution_slots"] == 2
    assert qwen_health["max_queue"] == 16
    assert qwen_health["kv_mode"] == "q4_0"
    assert qwen_health["max_output_tokens"] == 4096

    # Pooled router reports per-model slots and peak slots (2), never summing to 65 or 3
    pool = MultiModelRouter(contexts=[qwen_ctx, gemma_ctx], default_model_id="qwen4-35b-a3b")
    _, pool_health = pool.health_snapshot()
    assert pool_health["model_slots"] == {"qwen4-35b-a3b": 2, "gemma4-26b-a4b": 1}
    assert pool_health["execution_slots"] == 2
    assert pool_health["max_concurrent"] == 2
    assert pool_health["max_queue"] == 24

    listed = {m["id"]: m for m in pool.list_models()}
    assert listed["qwen4-35b-a3b"]["execution_slots"] == 2
    assert listed["qwen4-35b-a3b"]["max_concurrent"] == 2
    assert listed["qwen4-35b-a3b"]["max_queue"] == 16
    assert listed["qwen4-35b-a3b"]["kv_mode"] == "q4_0"
    assert listed["gemma4-26b-a4b"]["execution_slots"] == 1
    assert listed["gemma4-26b-a4b"]["max_concurrent"] == 1

    # Cluster live load & capabilities helpers also report peak per-model slots + model_slots
    live_load = _compute_live_load(pool, True)
    assert live_load["max_concurrent"] == 2
    assert live_load["execution_slots"] == 2
    assert live_load["model_slots"] == {"qwen4-35b-a3b": 2, "gemma4-26b-a4b": 1}
    assert live_load["max_queue"] == 24

    pool_srv = ZakoHTTPServer(("127.0.0.1", 0), make_handler(pool))
    pool_port = pool_srv.server_address[1]
    pool_thread = threading.Thread(target=pool_srv.serve_forever, daemon=True)
    pool_thread.start()
    try:
        st_h, h_body = _http_json(pool_port, "GET", "/health")
        assert st_h == 200
        assert h_body["max_concurrent"] == 2
        assert h_body["execution_slots"] == 2
        assert h_body["model_slots"] == {"qwen4-35b-a3b": 2, "gemma4-26b-a4b": 1}
        assert h_body["max_queue"] == 24

        st_cap, caps = _http_json(pool_port, "GET", "/v1/node/capabilities")
        assert st_cap == 200
        assert caps["max_concurrent"] == 2
        assert caps["execution_slots"] == 2
        assert caps["model_slots"] == {"qwen4-35b-a3b": 2, "gemma4-26b-a4b": 1}
    finally:
        pool_srv.shutdown()
        pool_srv.server_close()

    client = _WorkerClusterClient(
        ctx=pool,
        gateway_url="http://127.0.0.1:19999",
        name="dgx",
        url="http://127.0.0.1:8990",
        tier="capacity",
        worker_secret="",
    )
    client_caps = client.capabilities()
    assert client_caps["max_concurrent"] == 2
    assert client_caps["execution_slots"] == 2
    assert client_caps["model_slots"] == {"qwen4-35b-a3b": 2, "gemma4-26b-a4b": 1}
    assert client_caps["max_queue"] == 24


def test_p0_gateway_per_model_slots_and_probe_update() -> None:
    # Start a tiny mock worker returning pooled /health + /v1/models
    class _MockWorkerHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                payload = {
                    "status": "ok",
                    "execution_slots": 2,
                    "max_concurrent": 2,
                    "max_queue": 16,
                    "model_slots": {"qwen4-35b-a3b": 2, "gemma4-26b-a4b": 1},
                }
            elif self.path == "/v1/models":
                payload = {
                    "object": "list",
                    "data": [
                        {
                            "id": "qwen4-35b-a3b",
                            "context_window": 131072,
                            "max_output_tokens": 4096,
                            "execution_slots": 2,
                            "max_concurrent": 2,
                            "max_queue": 16,
                            "kv_mode": "q4_0",
                            "engine_state": "loaded",
                        },
                        {
                            "id": "gemma4-26b-a4b",
                            "context_window": 65536,
                            "max_output_tokens": 2048,
                            "execution_slots": 1,
                            "max_concurrent": 1,
                            "max_queue": 8,
                            "kv_mode": "fp16",
                            "engine_state": "loaded",
                        },
                    ],
                }
            else:
                self.send_response(404)
                self.end_headers()
                return
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    mock_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockWorkerHandler)
    mock_port = mock_srv.server_address[1]
    t = threading.Thread(target=mock_srv.serve_forever, daemon=True)
    t.start()
    try:
        node = BackendNode(
            name="dgx",
            url=f"http://127.0.0.1:{mock_port}",
            tier="capacity",
            max_ctx=262144,
            max_concurrent=8,  # stale initial value should be corrected by probe
        )
        router = ClusterRouter([node], strict_node_concurrency=True)
        assert router.probe_node(node) is True

        assert node.max_concurrent == 2
        assert node.max_queue == 16
        assert node.model_slots == {"qwen4-35b-a3b": 2, "gemma4-26b-a4b": 1}
        assert node.concurrency_limit("qwen4-35b-a3b") == 2
        assert node.concurrency_limit("gemma4-26b-a4b") == 1

        # Simulate 1 active request: gemma (1 slot) is saturated, qwen (2 slots) still has capacity
        node.active_requests = 1
        chosen, _ = router.select_node(model="qwen4-35b-a3b", prompt_tokens_est=100, max_tokens=100)
        assert chosen.name == "dgx"
        with pytest.raises(ClusterSaturatedError):
            router.select_node(model="gemma4-26b-a4b", prompt_tokens_est=100, max_tokens=100)
    finally:
        mock_srv.shutdown()
        mock_srv.server_close()


# ---------------------------------------------------------------------------
# P1: Planned vs Observed model catalog & configuration drift
# ---------------------------------------------------------------------------


def test_p1_reconcile_model_catalog_in_sync_and_drift() -> None:
    planned_configs = [
        {
            "model_id": "qwen4-35b-a3b",
            "max_ctx": 131072,
            "max_tokens": 4096,
            "max_slots": 4,
            "kv_mode": "fp16",
            "enabled": True,
        },
        {
            "model_id": "gemma4-26b-a4b",
            "max_ctx": 65536,
            "max_tokens": 2048,
            "max_slots": 1,
            "kv_mode": "fp16",
            "enabled": True,
        },
        {
            "model_id": "offline-model",
            "max_ctx": 32768,
            "max_tokens": 2048,
            "max_slots": 2,
            "kv_mode": "int8",
            "enabled": True,
        },
    ]
    observed_by_model = {
        "qwen4-35b-a3b": {
            "model_id": "qwen4-35b-a3b",
            "available": True,
            "worker_count": 1,
            "max_seq": 65536,
            "max_output": 2048,
            "max_concurrent": 2,
            "execution_slots": 2,
            "total_slots": 2,
            "max_queue": 16,
            "kv": "q4_0",
            "engine_state": "loaded",
            "nodes": [],
        },
        "gemma4-26b-a4b": {
            "model_id": "gemma4-26b-a4b",
            "available": True,
            "worker_count": 1,
            "max_seq": 65536,
            "max_output": 2048,
            "max_concurrent": 1,
            "execution_slots": 1,
            "total_slots": 1,
            "max_queue": 8,
            "kv": "fp16",
            "engine_state": "loaded",
            "nodes": [],
        },
        "rogue-unplanned": {
            "model_id": "rogue-unplanned",
            "available": True,
            "worker_count": 1,
            "max_seq": 32768,
            "max_output": 4096,
            "max_concurrent": 2,
            "execution_slots": 2,
            "total_slots": 2,
            "max_queue": 8,
            "kv": "q4_0",
            "engine_state": "loaded",
            "nodes": [],
        },
    }

    reconciled = reconcile_model_catalog(planned_configs, observed_by_model)
    by_id = {m["model_id"]: m for m in reconciled["models"]}

    # gemma matches planned config -> in_sync
    assert by_id["gemma4-26b-a4b"]["drift"]["has_drift"] is False
    assert by_id["gemma4-26b-a4b"]["drift"]["status"] == "in_sync"
    assert by_id["gemma4-26b-a4b"]["planned"]["max_concurrent"] == 1
    assert by_id["gemma4-26b-a4b"]["observed"]["max_concurrent"] == 1

    # qwen drifted on all four runtime dimensions
    q_drift = by_id["qwen4-35b-a3b"]["drift"]
    assert q_drift["has_drift"] is True
    assert q_drift["status"] == "drifted"
    assert set(q_drift["fields"]) == {"max_seq", "max_output", "max_concurrent", "kv"}
    assert by_id["qwen4-35b-a3b"]["planned"]["max_concurrent"] == 4
    assert by_id["qwen4-35b-a3b"]["observed"]["max_concurrent"] == 2

    # offline-model is planned enabled but not observed -> availability error
    off_drift = by_id["offline-model"]["drift"]
    assert off_drift["has_drift"] is True
    assert off_drift["fields"] == ["availability"]
    assert off_drift["diffs"][0]["severity"] == "error"

    # rogue-unplanned shows up in unplanned_models and config_drift summary
    assert [u["model_id"] for u in reconciled["unplanned_models"]] == ["rogue-unplanned"]
    summary = reconciled["config_drift"]
    assert summary["has_drift"] is True
    assert summary["drifted_count"] == 3
    assert set(summary["drifted_models"]) == {"qwen4-35b-a3b", "offline-model", "rogue-unplanned"}
    assert summary["unplanned_models"] == ["rogue-unplanned"]

    # Planned disabled model that is still running -> availability warning
    disabled_drift = compute_model_drift(
        {"enabled": False, "max_seq": 32768, "max_output": 2048, "max_concurrent": 1, "kv": "fp16"},
        {"available": True, "max_seq": 32768, "max_output": 2048, "max_concurrent": 1, "kv": "fp16"},
    )
    assert disabled_drift["has_drift"] is True
    assert disabled_drift["fields"] == ["availability"]
    assert disabled_drift["diffs"][0]["severity"] == "warning"


def test_p1_standalone_http_adapter_admin_models_and_summary_expose_drift(tmp_path: Path) -> None:
    ac = AccessController(db_path=str(tmp_path / "standalone.db"), require_auth=False, bootstrap_admin_key="test-master-key")
    ac.upsert_model_config(
        {
            "model_id": "qwen4-35b-a3b",
            "max_ctx": 131072,
            "max_tokens": 4096,
            "max_slots": 4,
            "kv_mode": "fp16",
            "enabled": True,
        },
    )

    worker = _StubWorker(
        batch_mode=True,
        execution_slots=2,
        max_inflight=2,
        max_seq=65536,
        kv_mode="q4_0",
        cmd=["zako_runner", "--serve-batch", "--max-slots", "2", "--kv", "q4_0"],
    )
    ctx = ServerContext(
        worker=worker,
        tokenizer=_StubTokenizer(),
        model_id="qwen4-35b-a3b",
        default_max_tokens=4096,
        default_reasoning_effort="none",
        backend_desc="stub",
        max_seq=65536,
        max_queue=16,
    )

    server = ZakoHTTPServer(
        ("127.0.0.1", 0),
        make_handler(ctx, access_controller=ac),
    )
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        st, models_payload = _http_json(port, "GET", "/admin/api/models", headers={"Authorization": "Bearer test-master-key"})
        assert st == 200
        assert "planned_models" in models_payload
        assert "observed_models" in models_payload
        assert "config_drift" in models_payload
        assert models_payload["config_drift"]["has_drift"] is True
        entry = next(m for m in models_payload["models"] if m["model_id"] == "qwen4-35b-a3b")
        assert entry["planned"]["max_concurrent"] == 4
        assert entry["observed"]["max_concurrent"] == 2
        assert entry["observed"]["max_queue"] == 16
        assert set(entry["drift"]["fields"]) == {"max_seq", "max_concurrent", "kv"}

        st_sum, summary_payload = _http_json(port, "GET", "/admin/api/summary", headers={"Authorization": "Bearer test-master-key"})
        assert st_sum == 200
        assert summary_payload["config_drift"]["has_drift"] is True
        assert len(summary_payload["observed_models"]) == 1
    finally:
        server.shutdown()
        server.server_close()


def test_p1_gateway_admin_models_cluster_and_heartbeat_expose_drift(tmp_path: Path) -> None:
    ac = AccessController(db_path=str(tmp_path / "gateway.db"), require_auth=False, bootstrap_admin_key="test-master-key")
    ac.upsert_model_config(
        {
            "model_id": "qwen4-35b-a3b",
            "max_ctx": 131072,
            "max_tokens": 4096,
            "max_slots": 4,
            "kv_mode": "fp16",
            "enabled": True,
        },
    )
    ac.upsert_model_config(
        {
            "model_id": "missing-model",
            "max_ctx": 32768,
            "max_tokens": 2048,
            "max_slots": 1,
            "kv_mode": "int8",
            "enabled": True,
        },
    )

    dgx_node = BackendNode(
        name="dgx",
        url="http://127.0.0.1:18990",
        tier="capacity",
        max_ctx=131072,
        max_concurrent=2,
        models=["qwen4-35b-a3b", "extra-live"],
        model_slots={"qwen4-35b-a3b": 2, "extra-live": 1},
        max_queue=16,
    )
    dgx_node.discovered_models = ["qwen4-35b-a3b", "extra-live"]
    dgx_node.discovered_metadata = {
        "qwen4-35b-a3b": {
            "id": "qwen4-35b-a3b",
            "context_window": 131072,
            "max_output_tokens": 4096,
            "execution_slots": 2,
            "max_concurrent": 2,
            "max_queue": 16,
            "kv_mode": "q4_0",
            "engine_state": "loaded",
        },
        "extra-live": {
            "id": "extra-live",
            "context_window": 32768,
            "max_output_tokens": 2048,
            "execution_slots": 1,
            "max_concurrent": 1,
            "max_queue": 8,
            "kv_mode": "fp16",
            "engine_state": "loaded",
        },
    }

    router = ClusterRouter([dgx_node], worker_secret="test-secret")
    gw = create_gateway_server(
        router=router,
        host="127.0.0.1",
        port=0,
        access_controller=ac,
    )
    port = gw.server_address[1]
    t = threading.Thread(target=gw.serve_forever, daemon=True)
    t.start()
    try:
        # Heartbeat updates model_slots and max_queue cleanly
        st_hb, hb_res = _http_json(
            port,
            "POST",
            "/internal/cluster/heartbeat",
            headers={"X-Zako-Worker-Secret": "test-secret"},
            body={
                "name": "dgx",
                "active_requests": 0,
                "queue_depth": 0,
                "execution_slots": 2,
                "max_concurrent": 2,
                "max_queue": 16,
                "model_slots": {"qwen4-35b-a3b": 2, "extra-live": 1},
            },
        )
        assert st_hb == 200
        assert hb_res["node"]["execution_slots"] == 2
        assert hb_res["node"]["model_slots"] == {"qwen4-35b-a3b": 2, "extra-live": 1}
        assert hb_res["node"]["max_queue"] == 16

        # /admin/api/models separates planned vs observed and exposes drift + unplanned models
        st_m, m_payload = _http_json(port, "GET", "/admin/api/models", headers={"Authorization": "Bearer test-master-key"})
        assert st_m == 200
        by_id = {m["model_id"]: m for m in m_payload["models"]}
        assert set(by_id["qwen4-35b-a3b"]["drift"]["fields"]) == {"max_concurrent", "kv"}
        assert by_id["qwen4-35b-a3b"]["planned"]["max_concurrent"] == 4
        assert by_id["qwen4-35b-a3b"]["observed"]["max_concurrent"] == 2
        assert by_id["missing-model"]["drift"]["fields"] == ["availability"]
        assert [u["model_id"] for u in m_payload["unplanned_models"]] == ["extra-live"]
        assert m_payload["config_drift"]["has_drift"] is True
        assert {"qwen4-35b-a3b", "missing-model", "extra-live"}.issubset(set(m_payload["config_drift"]["drifted_models"]))

        # /admin/api/cluster exposes observed_models, config_drift, and node model_slots
        st_c, c_payload = _http_json(port, "GET", "/admin/api/cluster", headers={"Authorization": "Bearer test-master-key"})
        assert st_c == 200
        assert c_payload["config_drift"]["has_drift"] is True
        assert c_payload["nodes"][0]["model_slots"] == {"qwen4-35b-a3b": 2, "extra-live": 1}
        assert c_payload["nodes"][0]["execution_slots"] == 2
        assert c_payload["nodes"][0]["max_queue"] == 16
    finally:
        gw.shutdown()
        gw.server_close()


def test_p0_v1_models_clamps_slots_and_context_limits() -> None:
    """/v1/models clamps available_slots, max_concurrent_requests, and max_context_tokens."""
    gemma_worker = _StubWorker(execution_slots=1, max_inflight=1, max_seq=65536, kv_mode="fp16")
    gemma_ctx = ServerContext(
        worker=gemma_worker,
        tokenizer=_StubTokenizer(),
        model_id="gemma-4-26b-a4b-it",
        default_max_tokens=4096,
        default_reasoning_effort="none",
        backend_desc="stub",
        max_seq=65536,
        max_queue=4,
    )

    ac = AccessController(":memory:", require_auth=True, bootstrap_admin_key="test-clamp-admin")
    u = ac.create_user(
        "wide-quota-user",
        role="user",
        max_ctx=131072,
        max_tokens=32768,
        max_concurrent=60,
    )
    u_key = ac.create_key(u["id"], name="wide-key")["raw_key"]
    u_hdrs = {"Authorization": f"Bearer {u_key}"}

    # 1. Standalone /v1/models clamping
    srv = ZakoHTTPServer(("127.0.0.1", 0), make_handler(gemma_ctx, access_controller=ac))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        st, payload = _http_json(port, "GET", "/v1/models", headers=u_hdrs)
        assert st == 200
        item = payload["data"][0]
        assert item["id"] == "gemma-4-26b-a4b-it"
        assert item["context_window"] == 65536
        assert item["available_slots"] == 1
        assert item["limits"]["max_concurrent_requests"] == 1
        assert item["limits"]["max_context_tokens"] == 65536

        # When 1 slot is active, available_slots drops to 0 while limit stays 1
        gemma_ctx.acquire_slot()
        try:
            st2, payload2 = _http_json(port, "GET", "/v1/models", headers=u_hdrs)
            assert st2 == 200
            item2 = payload2["data"][0]
            assert item2["available_slots"] == 0
            assert item2["limits"]["max_concurrent_requests"] == 1
        finally:
            gemma_ctx.release_slot()
    finally:
        srv.shutdown()
        srv.server_close()

    # 2. Gateway /v1/models clamping
    node = BackendNode(
        name="dgx",
        url="http://127.0.0.1:19991",
        tier="capacity",
        max_ctx=131072,
        max_concurrent=1,
        models=["gemma-4-26b-a4b-it"],
    )
    node.healthy = True
    node.model_slots = {"gemma-4-26b-a4b-it": 1}
    node.discovered_metadata = {
        "gemma-4-26b-a4b-it": {
            "id": "gemma-4-26b-a4b-it",
            "context_window": 65536,
            "max_output_tokens": 4096,
            "max_concurrent": 1,
            "execution_slots": 1,
        }
    }
    router = ClusterRouter([node])
    gw = create_gateway_server(router=router, host="127.0.0.1", port=0, access_controller=ac)
    gw_port = gw.server_address[1]
    gt = threading.Thread(target=gw.serve_forever, daemon=True)
    gt.start()
    try:
        st, payload = _http_json(gw_port, "GET", "/v1/models", headers=u_hdrs)
        assert st == 200
        item = payload["data"][0]
        assert item["id"] == "gemma-4-26b-a4b-it"
        assert item["context_window"] == 65536
        assert item["available_slots"] == 1
        assert item["limits"]["max_concurrent_requests"] == 1
        assert item["limits"]["max_context_tokens"] == 65536

        node.active_requests = 1
        st2, payload2 = _http_json(gw_port, "GET", "/v1/models", headers=u_hdrs)
        assert st2 == 200
        item2 = payload2["data"][0]
        assert item2["available_slots"] == 0
        assert item2["limits"]["max_concurrent_requests"] == 1
    finally:
        gw.shutdown()
        gw.server_close()
        ac.close()
