"""Tests for dashboard-configurable Warm/Cold Schedules (DB CRUD, evaluator, reconcile, admin HTTP)."""
from __future__ import annotations

import http.client
import json
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.parse import quote

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from zako_serving.access_control import AccessController
from zako_serving.access_types import AccessControlError
from zako_serving.gateway import create_gateway_server
from zako_serving.gateway_cluster import BackendNode, ClusterRouter, evaluate_warm_schedule


# ---------------------------------------------------------------------------
# 1. Pure Schedule Evaluator
# ---------------------------------------------------------------------------

def test_evaluate_same_day_window_fixed_offset():
    sched = {
        "enabled": True,
        "timezone": "+07:00",
        "days": ["mon", "tue", "wed", "thu", "fri", "sat", "sun"],
        "warm_start": "08:00",
        "warm_end": "23:00",
    }
    # 02:00 UTC == 09:00 +07:00 -> warm
    res_warm = evaluate_warm_schedule(sched, datetime(2026, 12, 17, 2, 0, tzinfo=timezone.utc))
    assert res_warm["in_warm_window"] is True
    assert res_warm["phase"] == "warm"
    assert res_warm["next_transition"] is not None

    # 01:00 UTC == 08:00 +07:00 -> exact start is warm
    res_start = evaluate_warm_schedule(sched, datetime(2026, 12, 17, 1, 0, tzinfo=timezone.utc))
    assert res_start["in_warm_window"] is True
    assert res_start["phase"] == "warm"

    # 16:00 UTC == 23:00 +07:00 -> exact end is cold
    res_end = evaluate_warm_schedule(sched, datetime(2026, 12, 17, 16, 0, tzinfo=timezone.utc))
    assert res_end["in_warm_window"] is False
    assert res_end["phase"] == "cold"

    # 17:30 UTC == 00:30 +07:00 -> cold
    res_cold = evaluate_warm_schedule(sched, datetime(2026, 12, 17, 17, 30, tzinfo=timezone.utc))
    assert res_cold["in_warm_window"] is False
    assert res_cold["phase"] == "cold"


def test_evaluate_overnight_wrap_and_day_filtering():
    # Active Mon night 22:00 -> Tue 06:00 (+07:00)
    sched = {
        "enabled": True,
        "timezone": "Asia/Phnom_Penh",
        "days": ["mon"],
        "warm_start": "22:00",
        "warm_end": "06:00",
    }
    # 2026-12-14 is Monday. 15:30 UTC == Mon 22:30 +07:00 -> warm
    r1 = evaluate_warm_schedule(sched, datetime(2026, 12, 14, 15, 30, tzinfo=timezone.utc))
    assert r1["in_warm_window"] is True
    assert r1["phase"] == "warm"

    # 2026-12-14 21:30 UTC == Tue 04:30 +07:00 -> still inside Mon overnight wrap -> warm
    r2 = evaluate_warm_schedule(sched, datetime(2026, 12, 14, 21, 30, tzinfo=timezone.utc))
    assert r2["in_warm_window"] is True
    assert r2["phase"] == "warm"

    # 2026-12-15 21:30 UTC == Wed 04:30 +07:00 -> previous day Tue is NOT active -> cold
    r3 = evaluate_warm_schedule(sched, datetime(2026, 12, 15, 21, 30, tzinfo=timezone.utc))
    assert r3["in_warm_window"] is False
    assert r3["phase"] == "cold"

    # 2026-12-14 07:00 UTC == Mon 14:00 +07:00 -> daytime -> cold
    r4 = evaluate_warm_schedule(sched, datetime(2026, 12, 14, 7, 0, tzinfo=timezone.utc))
    assert r4["in_warm_window"] is False
    assert r4["phase"] == "cold"


def test_evaluate_disabled_and_utc():
    sched = {
        "enabled": False,
        "timezone": "UTC",
        "days": ["mon", "tue", "wed", "thu", "fri", "sat", "sun"],
        "warm_start": "00:00",
        "warm_end": "23:59",
    }
    res = evaluate_warm_schedule(sched, datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc))
    assert res["in_warm_window"] is False
    assert res["phase"] == "disabled"
    assert res["next_transition"] is None


# ---------------------------------------------------------------------------
# 2. Access DB CRUD & Validation
# ---------------------------------------------------------------------------

def test_warm_schedule_crud_and_validation(tmp_path):
    ac = AccessController(db_path=str(tmp_path / "access.db"))
    assert ac.list_warm_schedules() == []
    assert ac.get_warm_schedule("dgx", "qwen4-35b-a3b") is None

    created = ac.upsert_warm_schedule(
        "dgx",
        "qwen4-35b-a3b",
        enabled=True,
        timezone="+07:00",
        days=["mon", "tue", "wed", "thu", "fri"],
        warm_start="08:00",
        warm_end="22:30",
        cold_idle_timeout_sec=180,
        unload_on_cold=True,
    )
    assert created["node_name"] == "dgx"
    assert created["model_id"] == "qwen4-35b-a3b"
    assert created["enabled"] is True
    assert created["days"] == ["mon", "tue", "wed", "thu", "fri"]
    assert created["cold_idle_timeout_sec"] == 180
    assert created["unload_on_cold"] is True

    fetched = ac.get_warm_schedule("dgx", "qwen4-35b-a3b")
    assert fetched is not None
    assert fetched["warm_end"] == "22:30"
    assert len(ac.list_warm_schedules()) == 1

    # Update in place
    updated = ac.upsert_warm_schedule(
        "dgx",
        "qwen4-35b-a3b",
        enabled=False,
        timezone="Asia/Phnom_Penh",
        days=["sat", "sun"],
        warm_start="22:00",
        warm_end="06:00",
        cold_idle_timeout_sec=0,
        unload_on_cold=False,
    )
    assert updated["enabled"] is False
    assert updated["timezone"] == "Asia/Phnom_Penh"
    assert updated["cold_idle_timeout_sec"] == 0
    assert len(ac.list_warm_schedules()) == 1

    # Validation errors
    with pytest.raises((ValueError, AccessControlError)):
        ac.upsert_warm_schedule("dgx", "m1", warm_start="25:00")
    with pytest.raises((ValueError, AccessControlError)):
        ac.upsert_warm_schedule("dgx", "m1", timezone="Not/A_Zone")
    with pytest.raises((ValueError, AccessControlError)):
        ac.upsert_warm_schedule("dgx", "m1", days=["funday"])
    with pytest.raises((ValueError, AccessControlError)):
        ac.upsert_warm_schedule("dgx", "m1", days="monday")
    with pytest.raises((ValueError, AccessControlError)):
        ac.upsert_warm_schedule("dgx", "m1", cold_idle_timeout_sec=-5)

    assert ac.delete_warm_schedule("dgx", "qwen4-35b-a3b") is True
    assert ac.delete_warm_schedule("dgx", "qwen4-35b-a3b") is False
    assert ac.list_warm_schedules() == []


# ---------------------------------------------------------------------------
# 3. Gateway Reconcile Transitions & Backoff (Mock Worker HTTP Server)
# ---------------------------------------------------------------------------

class _MockWorkerState:
    def __init__(self) -> None:
        self.calls: List[Tuple[str, Dict[str, Any]]] = []
        self.warm_status: int = 200
        self.engine_loaded: bool = False
        self.engine_state: str = "unloaded"
        self.pin: bool = False
        self.models_401: bool = False


def _start_mock_worker(state: _MockWorkerState) -> Tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8")) if raw else {}

        def _send(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(
                    200,
                    {
                        "status": "ok",
                        "models": {
                            "qwen4-35b-a3b": {
                                "engine_loaded": state.engine_loaded,
                                "engine_state": state.engine_state,
                                "pin": state.pin,
                                "execution_slots": 24,
                                "kv_mode": "fp4",
                            }
                        },
                    },
                )
                return
            if self.path == "/v1/models":
                if state.models_401:
                    self._send(401, {"error": {"message": "unauthorized"}})
                    return
                self._send(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": "qwen4-35b-a3b",
                                "engine_loaded": state.engine_loaded,
                                "engine_state": state.engine_state,
                                "pin": state.pin,
                                "execution_slots": 24,
                            }
                        ],
                    },
                )
                return
            self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            body = self._read_json()
            state.calls.append((self.path, body))
            if self.path == "/internal/engine/policy":
                if "pin" in body:
                    state.pin = bool(body["pin"])
                self._send(200, {"ok": True, "pin": state.pin})
                return
            if self.path == "/internal/warm":
                if state.warm_status != 200:
                    self._send(state.warm_status, {"error": {"message": "busy"}})
                    return
                state.engine_loaded = True
                state.engine_state = "loaded"
                self._send(200, {"ok": True, "status": "loaded", "engine_loaded": True, "engine_state": "loaded"})
                return
            if self.path == "/internal/unload":
                state.engine_loaded = False
                state.engine_state = "unloaded"
                self._send(200, {"ok": True, "status": "unloaded", "engine_loaded": False, "engine_state": "unloaded"})
                return
            self._send(404, {"error": "not found"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


def test_reconcile_warm_and_cold_transitions_and_backoff(tmp_path):
    wstate = _MockWorkerState()
    srv, url = _start_mock_worker(wstate)
    try:
        ac = AccessController(db_path=str(tmp_path / "access.db"))
        router = ClusterRouter(access_control=ac)
        node = BackendNode(
            name="dgx",
            url=url,
            models=["qwen4-35b-a3b"],
            discovered_models=["qwen4-35b-a3b"],
            discovered_metadata={
                "qwen4-35b-a3b": {"id": "qwen4-35b-a3b", "engine_loaded": False, "engine_state": "unloaded"}
            },
            healthy=True,
        )
        router.add_node(node)

        ac.upsert_warm_schedule(
            "dgx",
            "qwen4-35b-a3b",
            enabled=True,
            timezone="+07:00",
            days=["mon", "tue", "wed", "thu", "fri", "sat", "sun"],
            warm_start="08:00",
            warm_end="23:00",
            cold_idle_timeout_sec=300,
            unload_on_cold=True,
        )

        # 1) Cold -> Warm (09:00 +07:00 == 02:00 UTC)
        t_warm = datetime(2026, 12, 17, 2, 0, tzinfo=timezone.utc)
        router.reconcile_warm_schedules_once(now_utc=t_warm, blocking_warm=True)
        paths = [c[0] for c in wstate.calls]
        assert paths == ["/internal/engine/policy", "/internal/warm"]
        assert wstate.calls[0][1]["pin"] is True
        assert wstate.calls[0][1]["idle_timeout_sec"] == 300
        assert wstate.calls[1][1] == {"model": "qwen4-35b-a3b"}

        # 2) Warm -> Cold while busy (active_requests > 0): unpin only, skip unload
        wstate.calls.clear()
        node.active_requests = 2
        t_cold = datetime(2026, 12, 17, 17, 0, tzinfo=timezone.utc)  # 00:00 +07:00
        router.reconcile_warm_schedules_once(now_utc=t_cold, blocking_warm=True)
        assert [c[0] for c in wstate.calls] == ["/internal/engine/policy"]
        assert wstate.calls[0][1]["pin"] is False

        # 3) Reset phase & Warm -> Cold when idle (active_requests == 0): policy pin=False THEN unload
        wstate.calls.clear()
        node.active_requests = 0
        router._warm_schedule_state[("dgx", "qwen4-35b-a3b")]["last_applied_phase"] = "warm"
        router.reconcile_warm_schedules_once(now_utc=t_cold, blocking_warm=True)
        assert [c[0] for c in wstate.calls] == ["/internal/engine/policy", "/internal/unload"]
        assert wstate.calls[0][1]["pin"] is False
        assert wstate.calls[1][1].get("model") == "qwen4-35b-a3b"
        assert not wstate.calls[1][1].get("force", False)

        # 4) Failure backoff: simulate 503 on /internal/warm
        wstate.calls.clear()
        wstate.warm_status = 503
        wstate.engine_loaded = False
        wstate.engine_state = "unloaded"
        node.discovered_metadata["qwen4-35b-a3b"]["engine_loaded"] = False
        node.discovered_metadata["qwen4-35b-a3b"]["engine_state"] = "unloaded"
        router._warm_schedule_state[("dgx", "qwen4-35b-a3b")]["last_warm_attempt_at"] = 0.0
        router.reconcile_warm_schedules_once(now_utc=t_warm, blocking_warm=True)
        assert [c[0] for c in wstate.calls] == ["/internal/engine/policy", "/internal/warm"]
        status = router.get_warm_schedules_status()[0]
        assert status["last_error"] is not None

        # Immediate second tick should be suppressed by 60s backoff
        wstate.calls.clear()
        router.reconcile_warm_schedules_once(now_utc=t_warm, blocking_warm=True)
        assert wstate.calls == []
    finally:
        srv.shutdown()
        srv.server_close()


def test_probe_node_merges_health_models_when_v1_models_401(tmp_path):
    wstate = _MockWorkerState()
    wstate.engine_loaded = True
    wstate.engine_state = "loaded"
    wstate.models_401 = True
    srv, url = _start_mock_worker(wstate)
    try:
        router = ClusterRouter()
        node = BackendNode(name="dgx", url=url, models=["qwen4-35b-a3b"])
        router.add_node(node)
        assert router.probe_node(node) is True
        details = node.to_dict()["model_details"]
        assert len(details) == 1
        assert details[0]["id"] == "qwen4-35b-a3b"
        assert details[0]["engine_loaded"] is True
        assert details[0]["engine_state"] == "loaded"
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 4. Admin HTTP API Endpoints
# ---------------------------------------------------------------------------

def _http_json(port: int, method: str, path: str, body: Any = None, token: str | None = None) -> Tuple[int, Dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers: Dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    raw = None
    if body is not None:
        raw = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    conn.request(method, path, body=raw, headers=headers)
    resp = conn.getresponse()
    data = resp.read().decode("utf-8")
    conn.close()
    return resp.status, (json.loads(data) if data else {})


def test_admin_warm_schedules_http_routes(tmp_path):
    admin_key = "sk-test-admin-warm-schedules"
    ac = AccessController(db_path=str(tmp_path / "access.db"), bootstrap_admin_key=admin_key)
    router = ClusterRouter(access_control=ac)
    router.add_node(
        BackendNode(
            name="dgx",
            url="http://127.0.0.1:9",
            models=["qwen4-35b-a3b", "gemma-4-26b-a4b-it:v1.0"],
            discovered_models=["qwen4-35b-a3b", "gemma-4-26b-a4b-it:v1.0"],
            healthy=False,
        )
    )
    server = create_gateway_server("127.0.0.1", 0, router, access_controller=ac)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # Unauthenticated rejected
        code, _ = _http_json(port, "GET", "/admin/api/cluster/schedules")
        assert code == 401

        # Empty GET
        code, payload = _http_json(port, "GET", "/admin/api/cluster/schedules", token=admin_key)
        assert code == 200
        assert payload["schedules"] == []
        assert any(t["node_name"] == "dgx" for t in payload["available_targets"])

        # PUT with URL-encoded model ID containing dots & colons
        model_id = "gemma-4-26b-a4b-it:v1.0"
        put_path = f"/admin/api/cluster/schedules/{quote('dgx', safe='')}/{quote(model_id, safe='')}"
        code, payload = _http_json(
            port,
            "PUT",
            put_path,
            body={
                "enabled": True,
                "timezone": "+07:00",
                "days": ["mon", "tue", "wed", "thu", "fri"],
                "warm_start": "08:00",
                "warm_end": "23:00",
                "cold_idle_timeout_sec": 300,
                "unload_on_cold": False,
            },
            token=admin_key,
        )
        assert code == 200
        assert payload["schedule"]["model_id"] == model_id
        assert payload["schedule"]["phase"] in ("warm", "cold")

        # POST validation error returns 400
        code, _ = _http_json(
            port,
            "POST",
            "/admin/api/cluster/schedules",
            body={"node_name": "dgx", "model_id": "qwen4-35b-a3b", "warm_start": "99:99"},
            token=admin_key,
        )
        assert code == 400

        # DELETE
        code, payload = _http_json(port, "DELETE", put_path, token=admin_key)
        assert code == 200
        assert payload["deleted"] is True

        code, payload = _http_json(port, "GET", "/admin/api/cluster/schedules", token=admin_key)
        assert code == 200
        assert payload["schedules"] == []
    finally:
        server.shutdown()
        server.server_close()
