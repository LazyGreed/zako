"""Deterministic unit and HTTP tests for model cold-sleep (idle unload) and policy sync."""
from __future__ import annotations

import http.client
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest

_TOOLS_DIR = Path(__file__).resolve().parent.parent / "engines" / "zako" / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from zako_serving.access_control import AccessController
from zako_serving.gateway import BackendNode, ClusterRouter, create_gateway_server
from zako_serving.http_adapter import ZakoHTTPServer, make_handler
from zako_serving.service import MultiModelRouter, ServerContext, parse_bool_flag


class _DummyTokenizer:
    def apply_chat_template(
        self,
        messages: List[Dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> Any:
        if tokenize:
            return [1, 2, 3]
        return "user: hi\nassistant:"

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [1, 2, 3]

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        if not ids:
            return ""
        return "Hello from reloaded engine!" if 42 in ids else "".join(f"tok{i}" for i in ids)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return -1


class _FakeLifecycleWorker:
    """Lightweight deterministic EngineWorker substitute tracking start/stop lifecycle."""

    def __init__(self, *, initially_alive: bool = True) -> None:
        self._alive = initially_alive
        self.max_concurrent = 1
        self.kv_mode = "fp16"
        self.cmd = ()
        self.batch_mode = False
        self.start_calls = 0
        self.stop_calls = 0
        self.infer_calls = 0
        self._lock = threading.Lock()

    def is_alive(self) -> bool:
        with self._lock:
            return self._alive

    def start(self) -> None:
        with self._lock:
            self.start_calls += 1
            self._alive = True

    def stop(self) -> None:
        with self._lock:
            self.stop_calls += 1
            self._alive = False

    def stream_tokens(
        self,
        prompt_ids: List[int],
        max_tokens: int,
        stop_ids: Any = None,
        cancel_event: Any = None,
        sampling: Any = None,
    ):
        with self._lock:
            assert self._alive, "stream_tokens called while worker is unloaded"
            self.infer_calls += 1
        yield ("tokens", [42])
        yield ("done", {"completion_tokens": 1, "prefill_tps": 120.0, "decode_tps": 60.0})


def _http_json(
    port: int,
    method: str,
    path: str,
    body: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, Dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        req_headers: Dict[str, str] = dict(headers or {})
        raw = b""
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
            req_headers["Content-Length"] = str(len(raw))
        conn.request(method, path, body=raw if body is not None else None, headers=req_headers)
        resp = conn.getresponse()
        data = resp.read().decode("utf-8", errors="replace")
        parsed = json.loads(data) if data.strip() else {}
        return resp.status, parsed
    finally:
        conn.close()


def _wait_until(pred: Callable[[], bool], timeout: float = 2.5, interval: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return bool(pred())


def _make_ctx(
    model_id: str = "qwen4-35b-a3b",
    *,
    pin: Any = False,
    lazy_load: Any = False,
    idle_timeout_sec: float = 0.15,
    initially_alive: bool = True,
) -> Tuple[ServerContext, _FakeLifecycleWorker]:
    worker = _FakeLifecycleWorker(initially_alive=initially_alive)
    ctx = ServerContext(
        worker=worker,  # type: ignore[arg-type]
        tokenizer=_DummyTokenizer(),
        model_id=model_id,
        default_reasoning_effort="none",
        default_max_tokens=64,
        backend_desc="fake-lifecycle",
        max_seq=8192,
        max_queue=4,
        idle_timeout_sec=idle_timeout_sec,
        lazy_load=lazy_load,
        pin=pin,
    )
    return ctx, worker


def test_cold_sleep_unloads_while_health_polled_and_reloads_cleanly() -> None:
    """With pin=False and idle_timeout_sec>0, model enters cold sleep even while /health is polled,
    and cleanly reloads on the next inference request."""
    ctx, worker = _make_ctx(pin=False, lazy_load=False, idle_timeout_sec=0.15, initially_alive=True)
    httpd = ZakoHTTPServer(("127.0.0.1", 0), make_handler(ctx))
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        st, health0 = _http_json(port, "GET", "/health")
        assert st == 200
        assert health0["engine_loaded"] is True
        assert health0["engine_state"] == "loaded"
        assert health0["load_count"] == 1
        assert health0["unload_count"] == 0

        # Poll /health and /v1/models aggressively past idle_timeout_sec;
        # neither probe may reset idle_seconds or block cold sleep.
        poll_count = 0
        unloaded_health: Optional[Dict[str, Any]] = None
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline:
            st_h, h = _http_json(port, "GET", "/health")
            assert st_h == 200
            poll_count += 1
            if poll_count % 2 == 0:
                st_m, _m = _http_json(port, "GET", "/v1/models")
                assert st_m == 200
            if h["engine_state"] == "unloaded" and h["engine_loaded"] is False:
                unloaded_health = h
                break
            time.sleep(0.03)

        assert poll_count >= 3
        assert unloaded_health is not None, f"Model did not enter cold sleep after {poll_count} /health polls"
        assert unloaded_health["unload_count"] == 1
        assert unloaded_health["load_count"] == 1
        assert worker.stop_calls == 1
        assert worker.is_alive() is False

        # /v1/models reflects unloaded state for single-model server too
        st_m, models = _http_json(port, "GET", "/v1/models")
        assert st_m == 200
        assert models["data"][0]["engine_state"] == "unloaded"
        assert models["data"][0]["engine_loaded"] is False

        # Next inference request cleanly reloads the engine and succeeds
        st_c, chat = _http_json(
            port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "wake up"}],
                "max_tokens": 8,
            },
        )
        assert st_c == 200
        msg = chat["choices"][0]["message"]
        assert (msg.get("content") or msg.get("reasoning_content")) == "Hello from reloaded engine!", f"chat={chat}"
        assert worker.start_calls == 1
        assert worker.infer_calls == 1
        assert worker.is_alive() is True

        st_h2, health2 = _http_json(port, "GET", "/health")
        assert st_h2 == 200
        assert health2["engine_loaded"] is True
        assert health2["engine_state"] == "loaded"
        assert health2["load_count"] == 2
        assert health2["unload_count"] == 1
    finally:
        ctx.begin_shutdown()
        httpd.shutdown()
        httpd.server_close()
        th.join(timeout=2.0)


def test_pinned_keep_hot_model_does_not_unload() -> None:
    """With pin=True (keep_hot), model stays loaded past idle_timeout_sec."""
    ctx, worker = _make_ctx(pin=True, lazy_load=False, idle_timeout_sec=0.15, initially_alive=True)
    httpd = ZakoHTTPServer(("127.0.0.1", 0), make_handler(ctx))
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        # Wait >3x idle_timeout_sec while polling /health
        end = time.monotonic() + 0.50
        while time.monotonic() < end:
            st, h = _http_json(port, "GET", "/health")
            assert st == 200
            assert h["engine_loaded"] is True
            assert h["engine_state"] == "loaded"
            assert h["pin"] is True
            assert h["unload_count"] == 0
            time.sleep(0.05)

        assert worker.stop_calls == 0
        assert worker.is_alive() is True
    finally:
        ctx.begin_shutdown()
        httpd.shutdown()
        httpd.server_close()
        th.join(timeout=2.0)


def test_pin_toggle_true_to_false_resumes_cold_sleep() -> None:
    """Toggling pin from True -> False at runtime starts/wakes the watchdog and unloads."""
    ctx, worker = _make_ctx(pin=True, lazy_load=False, idle_timeout_sec=0.15, initially_alive=True)
    try:
        time.sleep(0.30)
        assert ctx.engine_state == "loaded"
        assert ctx.unload_count == 0

        # Unpin at runtime; model has already been idle >0.15s so it should unload quickly
        snap = ctx.update_lifecycle_policy(pin=False)
        assert snap["pin"] is False

        ok = _wait_until(
            lambda: ctx.engine_state == "unloaded" and ctx.unload_count == 1 and not worker.is_alive(),
            timeout=2.0,
        )
        assert ok, f"Unpinned model did not enter cold sleep: {ctx.lifecycle_snapshot()}"
    finally:
        ctx.begin_shutdown()


def test_gateway_catalog_policy_syncs_to_cluster_worker_with_zero_idle_timeout(tmp_path: Path) -> None:
    """Reproduces DGX Qwen4 bug: worker starts with idle_timeout_sec=0.0, gateway catalog has
    keep_hot=False & idle_timeout_sec=0.15. Gateway syncs policy to worker -> worker enters
    cold sleep and reloads cleanly on subsequent gateway inference."""
    ctx, worker = _make_ctx(
        model_id="qwen4-35b-a3b",
        pin=False,
        lazy_load=False,
        idle_timeout_sec=0.0,  # omitted in worker-pool.json -> 0.0 on worker
        initially_alive=True,
    )
    pool = MultiModelRouter([ctx], default_model_id="qwen4-35b-a3b")
    worker_secret = "test-worker-secret"
    worker_httpd = ZakoHTTPServer(
        ("127.0.0.1", 0),
        make_handler(pool, cluster_worker=True, worker_secret=worker_secret),
    )
    worker_port = worker_httpd.server_address[1]
    worker_th = threading.Thread(target=worker_httpd.serve_forever, daemon=True)
    worker_th.start()

    ac = AccessController(str(tmp_path / "gateway.db"), require_auth=True, bootstrap_admin_key="adm-secret")
    ac.upsert_model_config(
        {
            "model_id": "qwen4-35b-a3b",
            "display_name": "Qwen4 35B",
            "enabled": True,
            "keep_hot": False,
            "idle_timeout_sec": 1,
        }
    )

    node = BackendNode(
        name="dgx-worker",
        url=f"http://127.0.0.1:{worker_port}",
        tier="capacity",
        max_ctx=8192,
        max_concurrent=1,
        models=["qwen4-35b-a3b"],
        api_key=worker_secret,
    )
    router = ClusterRouter([node], worker_secret=worker_secret)
    gw = create_gateway_server("127.0.0.1", 0, router, ac)
    gw_port = gw.server_address[1]
    gw_th = threading.Thread(target=gw.serve_forever, daemon=True)
    gw_th.start()

    try:
        # Before probe: worker has idle_timeout_sec=0.0 and stays loaded
        assert ctx.idle_timeout_sec == 0.0
        assert ctx.engine_state == "loaded"

        # Probe syncs gateway catalog policy (keep_hot=False, idle_timeout_sec=1) to worker
        router.probe_node(node)
        assert ctx.pin is False
        assert abs(ctx.idle_timeout_sec - 1.0) < 1e-6

        # Worker now automatically enters cold sleep
        ok = _wait_until(
            lambda: ctx.engine_state == "unloaded" and ctx.unload_count == 1 and not worker.is_alive(),
            timeout=3.5,
        )
        assert ok, f"Cluster worker did not enter cold sleep after policy sync: {ctx.lifecycle_snapshot()}"

        # Subsequent inference through gateway reloads worker cleanly
        st_c, chat = _http_json(
            gw_port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 8,
            },
            headers={"Authorization": "Bearer adm-secret"},
        )
        assert st_c == 200
        msg = chat["choices"][0]["message"]
        assert (msg.get("content") or msg.get("reasoning_content")) == "Hello from reloaded engine!", f"chat={chat}"
        assert ctx.load_count == 2
        assert ctx.engine_state == "loaded"

        # Live admin PATCH sets keep_hot=True -> propagates to worker so it stays hot
        st_p, patched = _http_json(
            gw_port,
            "PATCH",
            "/admin/api/models/qwen4-35b-a3b",
            {"keep_hot": True, "idle_timeout_sec": 1},
            headers={"Authorization": "Bearer adm-secret"},
        )
        assert st_p == 200
        assert patched["keep_hot"] is True
        assert _wait_until(lambda: ctx.pin is True, timeout=1.5)
        time.sleep(1.25)
        assert ctx.engine_state == "loaded"
        assert ctx.unload_count == 1
    finally:
        pool.begin_shutdown()
        gw.shutdown()
        gw.server_close()
        gw_th.join(timeout=2.0)
        worker_httpd.shutdown()
        worker_httpd.server_close()
        worker_th.join(timeout=2.0)


def test_standalone_admin_patch_propagates_to_local_context(tmp_path: Path) -> None:
    """PATCH /admin/api/models/<id> on standalone server updates local ServerContext policy."""
    ctx, worker = _make_ctx(
        model_id="qwen4-35b-a3b",
        pin=True,
        lazy_load=False,
        idle_timeout_sec=0.0,
        initially_alive=True,
    )
    ac = AccessController(str(tmp_path / "standalone.db"), require_auth=True, bootstrap_admin_key="adm-key")
    httpd = ZakoHTTPServer(("127.0.0.1", 0), make_handler(ctx, access_controller=ac))
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        st, resp = _http_json(
            port,
            "PATCH",
            "/admin/api/models/qwen4-35b-a3b",
            {"keep_hot": False, "idle_timeout_sec": 1},
            headers={"Authorization": "Bearer adm-key"},
        )
        assert st == 200
        assert resp["keep_hot"] is False
        assert ctx.pin is False
        assert abs(ctx.idle_timeout_sec - 1.0) < 1e-6

        ok = _wait_until(
            lambda: ctx.engine_state == "unloaded" and ctx.unload_count == 1 and not worker.is_alive(),
            timeout=3.5,
        )
        assert ok, f"Standalone context did not unload after admin PATCH: {ctx.lifecycle_snapshot()}"
    finally:
        ctx.begin_shutdown()
        httpd.shutdown()
        httpd.server_close()
        th.join(timeout=2.0)


def test_string_false_boolean_flags_not_coerced_to_true(tmp_path: Path) -> None:
    """String values like 'false', '0', 'no' must parse as False, not truthy True."""
    for falsy in ("false", "False", "FALSE", "0", "no", "off", ""):
        assert parse_bool_flag(falsy, True) is False
    for truthy in ("true", "True", "1", "yes", "on"):
        assert parse_bool_flag(truthy, False) is True

    ctx, _worker = _make_ctx(pin="false", lazy_load="false", idle_timeout_sec=0.0)
    try:
        assert ctx.pin is False
        assert ctx.lazy_load is False
    finally:
        ctx.begin_shutdown()

    ac = AccessController(str(tmp_path / "bools.db"), require_auth=False)
    cfg = ac.upsert_model_config(
        {
            "model_id": "qwen4-35b-a3b",
            "enabled": "true",
            "keep_hot": "false",
        }
    )
    assert cfg["enabled"] is True
    assert cfg["keep_hot"] is False
