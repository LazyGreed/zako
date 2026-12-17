"""Tests for MultiModelRouter VRAM-budget eviction and gemma-4-12b-it catalog presets."""
from __future__ import annotations

import http.client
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

import model_registry
from zako_serving.http_adapter import ZakoHTTPServer, make_handler
from zako_serving.model_configs import DEFAULT_MODEL_PRESETS, _preset_for_model
from zako_serving.service import (
    ModelBusyError,
    MultiModelRouter,
    ServerContext,
    ServiceUnavailableError,
)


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
        return "ok" if ids else ""

    def convert_tokens_to_ids(self, tok: str) -> int:
        return -1


class _FakeEvictableWorker:
    """Deterministic worker stub tracking start/stop calls and optional start delay."""

    def __init__(
        self,
        *,
        initially_ready: bool = False,
        start_delay_sec: float = 0.0,
        cmd: Tuple[str, ...] = (),
        kv_mode: str = "fp8",
        on_start: Optional[Any] = None,
    ) -> None:
        self._ready = initially_ready
        self._start_delay_sec = start_delay_sec
        self._on_start = on_start
        self.cmd = cmd
        self.batch_mode = False
        self.execution_slots = 1
        self.max_inflight = 1
        self.kv_mode = kv_mode
        self.restarts = 0
        self.start_calls = 0
        self.stop_calls = 0
        self._lock = threading.Lock()

    def is_ready(self) -> bool:
        with self._lock:
            return self._ready

    def backend_status(self) -> str:
        return "ready" if self.is_ready() else "stopped"

    def start(self) -> None:
        if self._start_delay_sec > 0.0:
            time.sleep(self._start_delay_sec)
        with self._lock:
            self.start_calls += 1
            self._ready = True
        if self._on_start is not None:
            self._on_start()

    def stop(self) -> None:
        with self._lock:
            self.stop_calls += 1
            self._ready = False

    def stream_tokens(self, *args: Any, **kwargs: Any):
        assert self.is_ready(), "stream_tokens called on unloaded worker"
        yield ("tokens", [42])
        yield ("done", {"completion_tokens": 1, "prefill_tps": 100.0, "decode_tps": 50.0})


def _make_ctx(
    model_id: str,
    *,
    initially_ready: bool = False,
    pin: bool = False,
    lazy_load: bool = True,
    max_memory_gib: float = 0.0,
    vram_target_mib: float = 0.0,
    max_seq: int = 8192,
    kv_mode: str = "fp8",
    start_delay_sec: float = 0.0,
    on_start: Optional[Any] = None,
) -> Tuple[ServerContext, _FakeEvictableWorker]:
    worker = _FakeEvictableWorker(
        initially_ready=initially_ready,
        start_delay_sec=start_delay_sec,
        kv_mode=kv_mode,
        on_start=on_start,
    )
    ctx = ServerContext(
        worker=worker,  # type: ignore[arg-type]
        tokenizer=_DummyTokenizer(),
        model_id=model_id,
        default_reasoning_effort="off",
        default_max_tokens=128,
        backend_desc="fake-evict",
        max_seq=max_seq,
        kv_mode=kv_mode,
        lazy_load=lazy_load,
        pin=pin,
        max_memory_gib=max_memory_gib,
        vram_target_mib=vram_target_mib,
    )
    return ctx, worker


def test_idle_model_evicted_before_loading_model_b_on_14gib_budget() -> None:
    """(a) On a 14 GiB GPU budget, idle model A is evicted before model B starts."""
    ctx_a, worker_a = _make_ctx(
        "qwen4-35b-a3b-lamq14",
        initially_ready=True,
        vram_target_mib=12350.0,
    )
    ctx_b, worker_b = _make_ctx(
        "gemma-4-12b-it",
        initially_ready=False,
        max_memory_gib=8.6,
    )
    # Track that A is already stopped before B starts.
    a_stopped_before_b_started = {"ok": False}

    def _check_a_stopped() -> None:
        a_stopped_before_b_started["ok"] = not worker_a.is_ready()

    worker_b._on_start = _check_a_stopped

    router = MultiModelRouter([ctx_a, ctx_b], max_memory_gib=14.0)
    assert ctx_a.engine_loaded is True
    assert ctx_b.engine_loaded is False

    ctx_b.ensure_engine_loaded()

    assert a_stopped_before_b_started["ok"] is True
    assert ctx_a.engine_loaded is False
    assert worker_a.stop_calls == 1
    assert ctx_a.unload_count == 1
    assert ctx_b.engine_loaded is True
    assert worker_b.start_calls == 1
    assert router.vram_evictions == 1


def test_lru_eviction_order_and_pin_protection() -> None:
    """Oldest idle unpinned model is evicted first; pinned models are never evicted."""
    ctx_pinned, worker_pinned = _make_ctx(
        "model-pinned", initially_ready=True, pin=True, max_memory_gib=4.0
    )
    ctx_old, worker_old = _make_ctx(
        "model-old", initially_ready=True, max_memory_gib=6.0
    )
    ctx_recent, worker_recent = _make_ctx(
        "model-recent", initially_ready=True, max_memory_gib=4.0
    )
    ctx_new, worker_new = _make_ctx(
        "model-new", initially_ready=False, max_memory_gib=5.0
    )

    ctx_old.last_used_time = 100.0
    ctx_recent.last_used_time = 200.0

    router = MultiModelRouter(
        [ctx_pinned, ctx_old, ctx_recent, ctx_new], max_memory_gib=14.0
    )
    # Total loaded = 4 + 6 + 4 = 14 GiB; loading 5 GiB needs 5 GiB freed -> evicting ctx_old (6 GiB) suffices.
    ctx_new.ensure_engine_loaded()

    assert ctx_pinned.engine_loaded is True
    assert worker_pinned.stop_calls == 0
    assert ctx_old.engine_loaded is False
    assert worker_old.stop_calls == 1
    assert ctx_recent.engine_loaded is True
    assert worker_recent.stop_calls == 0
    assert ctx_new.engine_loaded is True
    assert worker_new.start_calls == 1
    assert router.vram_evictions == 1


def test_active_model_not_evicted_returns_503_model_busy() -> None:
    """(b) Active model A is NOT evicted; loading model B raises ModelBusyError / HTTP 503."""
    ctx_a, worker_a = _make_ctx(
        "qwen4-35b-a3b-lamq14",
        initially_ready=True,
        vram_target_mib=12350.0,
    )
    ctx_b, worker_b = _make_ctx(
        "gemma-4-12b-it",
        initially_ready=False,
        max_memory_gib=8.6,
    )
    router = MultiModelRouter([ctx_a, ctx_b], max_memory_gib=14.0)

    # Simulate an in-flight request holding a slot on model A.
    ctx_a.acquire_slot()
    try:
        assert ctx_a.active_requests == 1
        with pytest.raises(ModelBusyError) as exc_info:
            ctx_b.acquire_slot()
        assert isinstance(exc_info.value, ServiceUnavailableError)
        assert "qwen4-35b-a3b-lamq14" in str(exc_info.value)
        assert ctx_a.engine_loaded is True
        assert worker_a.stop_calls == 0
        assert ctx_b.engine_loaded is False
        assert ctx_b.active_requests == 0
        assert worker_b.start_calls == 0

        # Verify HTTP layer translates ModelBusyError to 503 with Retry-After header.
        handler_cls = make_handler(router)
        server = ZakoHTTPServer(("127.0.0.1", 0), handler_cls)
        port = int(server.server_address[1])
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
            try:
                body = json.dumps({"model": "gemma-4-12b-it"}).encode("utf-8")
                conn.request(
                    "POST",
                    "/v1/engine/load",
                    body=body,
                    headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
                )
                resp = conn.getresponse()
                payload = json.loads(resp.read().decode("utf-8"))
                assert resp.status == 503
                assert resp.getheader("Retry-After") is not None
                assert payload["error"]["code"] == "service_unavailable"
            finally:
                conn.close()
        finally:
            server.shutdown()
            server.server_close()
    finally:
        ctx_a.release_slot()

    # Once A is idle, B can now evict A and load cleanly.
    ctx_b.ensure_engine_loaded()
    assert ctx_a.engine_loaded is False
    assert ctx_b.engine_loaded is True


def test_concurrent_loads_do_not_double_load_on_tight_budget() -> None:
    """Two concurrent requests for A and B on a 14 GiB GPU never double-load simultaneously."""
    ctx_a, worker_a = _make_ctx(
        "model-a",
        initially_ready=False,
        max_memory_gib=10.0,
        start_delay_sec=0.05,
    )
    ctx_b, worker_b = _make_ctx(
        "model-b",
        initially_ready=False,
        max_memory_gib=10.0,
        start_delay_sec=0.05,
    )
    MultiModelRouter([ctx_a, ctx_b], max_memory_gib=14.0)

    barrier = threading.Barrier(2)
    results: Dict[str, str] = {}
    hold_ev = threading.Event()

    def _run(name: str, ctx: ServerContext) -> None:
        barrier.wait()
        try:
            ctx.acquire_slot()
            results[name] = "ok"
            # Hold slot briefly so the second thread sees active_requests > 0.
            hold_ev.wait(timeout=0.3)
            ctx.release_slot()
        except ModelBusyError:
            results[name] = "busy"
            hold_ev.set()

    t1 = threading.Thread(target=_run, args=("a", ctx_a))
    t2 = threading.Thread(target=_run, args=("b", ctx_b))
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert sorted(results.values()) == ["busy", "ok"]
    assert worker_a.start_calls + worker_b.start_calls == 1
    assert int(ctx_a.engine_loaded) + int(ctx_b.engine_loaded) == 1


def test_models_coexist_within_105gib_dgx_budget() -> None:
    """(c) On 105 GiB DGX budget, qwen4-35b-a3b and gemma-4-26b-a4b-it coexist without eviction."""
    ctx_qwen, worker_qwen = _make_ctx(
        "qwen4-35b-a3b",
        initially_ready=True,
        max_memory_gib=105.0,
        max_seq=131072,
        kv_mode="fp4",
    )
    ctx_gemma, worker_gemma = _make_ctx(
        "gemma-4-26b-a4b-it",
        initially_ready=False,
        max_memory_gib=105.0,
        max_seq=65536,
        kv_mode="fp8",
    )
    router = MultiModelRouter([ctx_qwen, ctx_gemma])
    assert router.max_memory_gib == 105.0

    ctx_gemma.ensure_engine_loaded()

    assert ctx_qwen.engine_loaded is True
    assert worker_qwen.stop_calls == 0
    assert ctx_gemma.engine_loaded is True
    assert worker_gemma.start_calls == 1
    assert router.vram_evictions == 0


def test_gemma4_12b_preset_resolution_and_discovery(tmp_path: Path) -> None:
    """(d) gemma-4-12b-it preset resolves to 12B (weights_gib=8.6), distinct from 26B-A4B (15.2)."""
    presets = {p["model_id"]: p for p in DEFAULT_MODEL_PRESETS}
    assert "gemma-4-12b-it" in presets
    p12 = presets["gemma-4-12b-it"]
    assert p12["weights_gib"] == 8.6
    assert p12["num_layers"] == 48
    assert p12["num_kv_heads"] == 8
    assert p12["head_dim"] == 256
    assert p12["max_ctx"] == 131072
    assert p12["max_tokens"] == 32768
    assert p12["kv_mode"] == "fp8"
    assert p12["track"] == "gemma4"
    assert p12["display_name"] == "Gemma 4 12B IT"

    for alias in ("gemma-4-12b-it", "gemma4-12b", "gemma-4-12b", "Gemma-4-12B-IT"):
        resolved = _preset_for_model(alias)
        assert resolved["model_id"] == "gemma-4-12b-it"
        assert resolved["weights_gib"] == 8.6

    resolved_26b = _preset_for_model("gemma-4-26b-a4b-it")
    assert resolved_26b["model_id"] == "gemma-4-26b-a4b-it"
    assert resolved_26b["weights_gib"] == 15.2

    # Verify model_registry discovers Gemma-4-12B-IT directory with canonical 12B model_id.
    assert model_registry.GEMMA4_12B_CANONICAL_ID == "gemma-4-12b-it"
    g12_dir = tmp_path / "Gemma-4-12B-IT"
    g12_dir.mkdir()
    (g12_dir / "gemma-4-12b-it.g4fp4").write_bytes(b"stub")
    (g12_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    discovered = model_registry.discover_models(tmp_path, gpu_profile="sm_120a")
    assert len(discovered) == 1
    assert discovered[0].model_id == "gemma-4-12b-it"
    assert discovered[0].recommended_track == "gemma4"
    assert discovered[0].family == model_registry.FAMILY_GEMMA4
