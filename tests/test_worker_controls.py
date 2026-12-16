"""Tests for live per-worker model lifecycle controls (/internal/unload, /internal/warm, gateway routes, and UI)."""
from __future__ import annotations

import http.client
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import re
import sys
import threading
from typing import Any, Dict, Optional, Tuple
from urllib.parse import quote

_TOOLS_DIR = Path(__file__).resolve().parent.parent / "engines" / "zako" / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from zako_serving.access_control import AccessController
from zako_serving.gateway import create_gateway_server
from zako_serving.gateway_cluster import BackendNode, ClusterRouter
from zako_serving.http_adapter import make_handler
from zako_serving.service import MultiModelRouter, ServerContext

WEB = Path(__file__).resolve().parents[1] / "engines/zako/tools/zako_serving/web"


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):
        return [1] * max(1, len(str(text).split()))

    def decode(self, ids, skip_special_tokens: bool = False):
        return "ok"

    def convert_tokens_to_ids(self, tok: str) -> int:
        return -1


class _FakeWorker:
    def __init__(self, *, ready: bool = True, execution_slots: int = 2) -> None:
        self._ready = ready
        self.batch_mode = True
        self.execution_slots = execution_slots
        self.start_calls = 0
        self.stop_calls = 0
        self.restarts = 0

    def is_ready(self) -> bool:
        return self._ready

    def start(self) -> None:
        self.start_calls += 1
        self._ready = True

    def stop(self) -> None:
        self.stop_calls += 1
        self._ready = False

    def backend_status(self) -> str:
        return "ready" if self._ready else "stopped"


def _make_ctx(
    model_id: str,
    *,
    loaded: bool = True,
    pin: bool = False,
    kv_mode: str = "fp8",
    max_concurrent: int = 2,
) -> Tuple[ServerContext, _FakeWorker]:
    worker = _FakeWorker(ready=loaded, execution_slots=max_concurrent)
    ctx = ServerContext(
        worker=worker,
        tokenizer=_FakeTokenizer(),
        model_id=model_id,
        default_reasoning_effort="none",
        default_max_tokens=4096,
        backend_desc="fake",
        max_seq=32768,
        max_slots=max_concurrent,
        kv_mode=kv_mode,
        pin=pin,
        lazy_load=not loaded,
    )
    if not loaded:
        ctx.engine_state = "unloaded"
    return ctx, worker


def _http_json(
    port: int,
    method: str,
    path: str,
    *,
    body: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, Dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    hdrs = {"Accept": "application/json"}
    if headers:
        hdrs.update(headers)
    payload: Optional[bytes] = None
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    try:
        conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        data = json.loads(raw.decode("utf-8")) if raw else {}
        return resp.status, data
    finally:
        conn.close()


def test_worker_internal_unload_and_warm_single_model_and_auth() -> None:
    ctx, worker = _make_ctx("qwen3-4b", loaded=True, pin=False)
    secret = "worker-lifecycle-secret"
    handler_cls = make_handler(ctx, worker_secret=secret, cluster_worker=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    valid_hdr = {"X-Zako-Worker-Secret": secret}

    try:
        # Missing or wrong secret -> 401
        st, _ = _http_json(port, "POST", "/internal/unload", body={"model": "qwen3-4b"})
        assert st == 401
        st, _ = _http_json(
            port,
            "POST",
            "/internal/unload",
            body={"model": "qwen3-4b"},
            headers={"X-Zako-Worker-Secret": "wrong"},
        )
        assert st == 401
        st, _ = _http_json(port, "POST", "/internal/warm", body={"model": "qwen3-4b"})
        assert st == 401

        # Unknown model -> 404
        st, body = _http_json(
            port,
            "POST",
            "/internal/unload",
            body={"model": "does-not-exist"},
            headers=valid_hdr,
        )
        assert st == 404
        assert body["error"]["code"] == "model_not_found"

        # Valid unload -> 200
        st, body = _http_json(
            port,
            "POST",
            "/internal/unload",
            body={"model": "qwen3-4b"},
            headers=valid_hdr,
        )
        assert st == 200
        assert body["ok"] is True
        assert body["model"] == "qwen3-4b"
        assert body["engine_loaded"] is False
        assert body["engine_state"] == "unloaded"
        assert worker.stop_calls == 1

        # Valid warm -> 200
        st, body = _http_json(
            port,
            "POST",
            "/internal/warm",
            body={"model": "qwen3-4b"},
            headers=valid_hdr,
        )
        assert st == 200
        assert body["ok"] is True
        assert body["model"] == "qwen3-4b"
        assert body["engine_loaded"] is True
        assert body["engine_state"] == "loaded"
        assert worker.start_calls == 1

        # Pinned model returns 409 without force, 200 with force=True
        ctx.update_lifecycle_policy(pin=True)
        st, body = _http_json(
            port,
            "POST",
            "/internal/unload",
            body={"model": "qwen3-4b"},
            headers=valid_hdr,
        )
        assert st == 409
        assert body["error"]["code"] == "engine_pinned"
        assert body["engine_loaded"] is True

        st, body = _http_json(
            port,
            "POST",
            "/internal/unload",
            body={"model": "qwen3-4b", "force": True},
            headers=valid_hdr,
        )
        assert st == 200
        assert body["engine_loaded"] is False
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)


def test_worker_internal_unload_and_warm_multi_model_pool() -> None:
    ctx_a, w_a = _make_ctx("model-a", loaded=True, kv_mode="fp8", max_concurrent=4)
    ctx_b, w_b = _make_ctx("Qwen/Qwen3-4B", loaded=True, kv_mode="q8_0", max_concurrent=2)
    pool = MultiModelRouter([ctx_a, ctx_b], default_model_id="model-a")
    secret = "pool-secret"
    handler_cls = make_handler(pool, worker_secret=secret, cluster_worker=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    valid_hdr = {"X-Zako-Worker-Secret": secret}

    try:
        # Unload only model-b
        st, body = _http_json(
            port,
            "POST",
            "/internal/unload",
            body={"model": "Qwen/Qwen3-4B"},
            headers=valid_hdr,
        )
        assert st == 200
        assert body["model"] == "Qwen/Qwen3-4B"
        assert body["engine_loaded"] is False
        assert w_b.stop_calls == 1
        assert w_a.stop_calls == 0
        assert ctx_a.lifecycle_snapshot()["engine_loaded"] is True

        # Warm model-b back
        st, body = _http_json(
            port,
            "POST",
            "/internal/warm",
            body={"model": "Qwen/Qwen3-4B"},
            headers=valid_hdr,
        )
        assert st == 200
        assert body["model"] == "Qwen/Qwen3-4B"
        assert body["engine_loaded"] is True
        assert w_b.start_calls == 1
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)


def test_gateway_per_worker_model_unload_and_warm_end_to_end(tmp_path: Path) -> None:
    ctx_a, _ = _make_ctx("model-a", loaded=True, kv_mode="fp8", max_concurrent=4)
    ctx_b, _ = _make_ctx("Qwen/Qwen3-4B", loaded=True, kv_mode="q8_0", max_concurrent=2)
    pool = MultiModelRouter([ctx_a, ctx_b], default_model_id="model-a")
    secret = "cluster-shared-secret"

    worker_srv = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        make_handler(pool, worker_secret=secret, cluster_worker=True),
    )
    worker_port = worker_srv.server_address[1]
    worker_thread = threading.Thread(target=worker_srv.serve_forever, daemon=True)
    worker_thread.start()

    ac = AccessController(tmp_path / "gw_controls.db", require_auth=True, bootstrap_admin_key="adm-boot-key")
    user = ac.create_user("regular", role="user", password="UserPass123!", must_change_password=False)
    user_key = ac.create_api_key(user["id"], "u1")["raw_key"]
    admin = ac.create_user("ops", role="admin", password="AdminPass123!", must_change_password=False)
    admin_key = ac.create_api_key(admin["id"], "a1")["raw_key"]

    node = BackendNode(
        "dgx-worker",
        f"http://127.0.0.1:{worker_port}",
        tier="fast",
        max_ctx=32768,
        max_concurrent=4,
    )
    router = ClusterRouter([node], worker_secret=secret)
    assert router.probe_node(node) is True

    gw_srv = create_gateway_server("127.0.0.1", 0, router, ac)
    gw_port = gw_srv.server_address[1]
    gw_thread = threading.Thread(target=gw_srv.serve_forever, daemon=True)
    gw_thread.start()

    admin_hdrs = {"Authorization": f"Bearer {admin_key}"}
    user_hdrs = {"Authorization": f"Bearer {user_key}"}
    enc_model_b = quote("Qwen/Qwen3-4B", safe="")

    try:
        # 1. Auth checks: 401 unauthenticated, 403 non-admin
        st, _ = _http_json(
            gw_port,
            "POST",
            f"/admin/api/cluster/nodes/dgx-worker/models/{enc_model_b}/unload",
            body={},
        )
        assert st == 401
        st, _ = _http_json(
            gw_port,
            "POST",
            f"/admin/api/cluster/nodes/dgx-worker/models/{enc_model_b}/warm",
            body={},
            headers=user_hdrs,
        )
        assert st == 403

        # 2. Unknown node -> 404
        st, body = _http_json(
            gw_port,
            "POST",
            f"/admin/api/cluster/nodes/missing-node/models/{enc_model_b}/unload",
            body={},
            headers=admin_hdrs,
        )
        assert st == 404
        assert body["error"]["code"] == "node_not_found"

        # 3. Initial cluster status includes live model_details
        st, cluster = _http_json(gw_port, "GET", "/admin/api/cluster", headers=admin_hdrs)
        assert st == 200
        node_entry = cluster["nodes"][0]
        by_id = {m["id"]: m for m in node_entry["model_details"]}
        assert by_id["model-a"]["engine_loaded"] is True
        assert by_id["model-a"]["kv_mode"] == "fp8"
        assert by_id["model-a"]["execution_slots"] == 4
        assert by_id["Qwen/Qwen3-4B"]["engine_loaded"] is True
        assert by_id["Qwen/Qwen3-4B"]["kv_mode"] == "q8_0"
        assert by_id["Qwen/Qwen3-4B"]["execution_slots"] == 2

        # 4. Admin unload forwards to worker, re-probes, and reflects Unloaded in returned node
        st, resp = _http_json(
            gw_port,
            "POST",
            f"/admin/api/cluster/nodes/dgx-worker/models/{enc_model_b}/unload",
            body={},
            headers=admin_hdrs,
        )
        assert st == 200
        assert resp["ok"] is True
        assert resp["action"] == "unload"
        assert resp["engine_loaded"] is False
        reprobed = {m["id"]: m for m in resp["node"]["model_details"]}
        assert reprobed["Qwen/Qwen3-4B"]["engine_loaded"] is False
        assert reprobed["Qwen/Qwen3-4B"]["engine_state"] == "unloaded"
        assert reprobed["model-a"]["engine_loaded"] is True

        # 5. Admin warm forwards to worker, re-probes, and reflects Loaded in returned node
        st, resp = _http_json(
            gw_port,
            "POST",
            f"/admin/api/cluster/nodes/dgx-worker/models/{enc_model_b}/warm",
            body={},
            headers=admin_hdrs,
        )
        assert st == 200
        assert resp["ok"] is True
        assert resp["action"] == "warm"
        assert resp["engine_loaded"] is True
        reprobed = {m["id"]: m for m in resp["node"]["model_details"]}
        assert reprobed["Qwen/Qwen3-4B"]["engine_loaded"] is True
        assert reprobed["Qwen/Qwen3-4B"]["engine_state"] == "loaded"
    finally:
        gw_srv.shutdown()
        gw_srv.server_close()
        gw_thread.join(timeout=2.0)
        worker_srv.shutdown()
        worker_srv.server_close()
        worker_thread.join(timeout=2.0)


def test_workers_ui_and_css_table_alignment_guards() -> None:
    workers_js = (WEB / "admin" / "workers.js").read_text()
    css = (WEB / "admin_ui.css").read_text()

    assert "worker-model-pill" in workers_js
    assert "handleWorkerModelLifecycle" in workers_js
    assert "/admin/api/cluster/nodes/" in workers_js
    assert '"/models/"' in workers_js
    assert 'textContent: "Warm"' in workers_js
    assert 'textContent: "Unload"' in workers_js

    # Guard: never put display: flex on a <td> rule in our appended CSS
    tail_css = css.split("/* Per-worker model lifecycle pills", 1)[1]
    for match in re.finditer(r"([^{}]+)\{([^{}]+)\}", tail_css):
        selector, block = match.group(1), match.group(2)
        if re.search(r"\btd\b", selector):
            assert "display: flex" not in block and "display:flex" not in block
