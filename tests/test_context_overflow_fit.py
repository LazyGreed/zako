"""Tests for ContextOverflowError (OpenAI 400 schema), VramContextFitter (--fit),
_handle_post_engine_policy auth/malformed-JSON guards, and O(1) ns latency.
"""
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

from zako_serving.http_adapter import ZakoHTTPServer, make_handler
from zako_serving.http_adapter_common import AdapterRuntime
from zako_serving.http_adapter_routes import _handle_post_engine_policy
from zako_serving.service import (
    ContextBudgetResult,
    ContextOverflowError,
    ServerContext,
    VramContextFitter,
    fit_context_to_vram,
)


class _CountingTokenizer:
    """Deterministic tokenizer mapping each whitespace-separated word to one token."""

    def apply_chat_template(
        self,
        messages: List[Dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> Any:
        text = " ".join(str(m.get("content", "")) for m in messages)
        if tokenize:
            return self.encode(text)
        return text

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        words = str(text or "").split()
        return list(range(1, len(words) + 1))

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return " ".join(f"t{i}" for i in ids)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return -1


class _ReadyWorkerStub:
    def __init__(self, cmd: Tuple[str, ...] = ()) -> None:
        self.cmd = cmd
        self.batch_mode = False
        self.execution_slots = 1
        self.max_inflight = 1
        self.kv_mode = "fp8"
        self.restarts = 0

    def is_ready(self) -> bool:
        return True

    def backend_status(self) -> str:
        return "ready"

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def stream_tokens(self, *args: Any, **kwargs: Any):
        yield ("tokens", [42])
        yield ("done", {"completion_tokens": 1, "prefill_tps": 100.0, "decode_tps": 50.0})


def _make_ctx(
    max_seq: int = 128,
    safety_margin: int = 16,
    *,
    fit_vram: bool = False,
    free_vram_mib: Optional[float] = None,
    weights_mib: Optional[float] = None,
    kv_bytes_per_token: Optional[float] = None,
    cmd: Tuple[str, ...] = (),
) -> ServerContext:
    return ServerContext(
        worker=_ReadyWorkerStub(cmd=cmd),
        tokenizer=_CountingTokenizer(),
        model_id="test-model",
        default_reasoning_effort="low",
        default_max_tokens=64,
        backend_desc="stub",
        max_seq=max_seq,
        context_safety_margin=safety_margin,
        fit_vram=fit_vram,
        free_vram_mib=free_vram_mib,
        weights_mib=weights_mib,
        kv_bytes_per_token=kv_bytes_per_token,
    )


def _start_server(
    ctx: ServerContext,
    *,
    worker_secret: Optional[str] = None,
    is_cluster_worker: bool = False,
) -> Tuple[ZakoHTTPServer, threading.Thread, int]:
    handler_cls = make_handler(
        ctx,
        worker_secret=worker_secret,
        cluster_worker=is_cluster_worker,
    )
    srv = ZakoHTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, t, port


def _post_raw(
    port: int,
    path: str,
    raw_body: bytes,
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, Dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    hdrs = {"Content-Type": "application/json", "Content-Length": str(len(raw_body))}
    if headers:
        hdrs.update(headers)
    try:
        conn.request("POST", path, body=raw_body, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, json.loads(data.decode("utf-8"))
    finally:
        conn.close()


def test_context_overflow_chat_and_text_http_400_openai_schema() -> None:
    ctx = _make_ctx(max_seq=128, safety_margin=16)
    srv, _t, port = _start_server(ctx)
    try:
        # 120 tokens >= usable limit (128 - 16 = 112)
        long_text = " ".join(f"w{i}" for i in range(120))
        chat_body = json.dumps({
            "model": "test-model",
            "messages": [{"role": "user", "content": long_text}],
            "max_tokens": 16,
        }).encode("utf-8")
        status, payload = _post_raw(port, "/v1/chat/completions", chat_body)
        assert status == 400
        err = payload["error"]
        assert err["type"] == "invalid_request_error"
        assert err["param"] == "messages"
        assert err["code"] == "context_length_exceeded"
        assert err["prompt_tokens"] == 120
        assert err["max_context_tokens"] == 128
        assert "128" in err["message"] and "120" in err["message"]

        text_body = json.dumps({
            "model": "test-model",
            "prompt": long_text,
            "max_tokens": 16,
        }).encode("utf-8")
        status_t, payload_t = _post_raw(port, "/v1/completions", text_body)
        assert status_t == 400
        err_t = payload_t["error"]
        assert err_t["type"] == "invalid_request_error"
        assert err_t["param"] == "prompt"
        assert err_t["code"] == "context_length_exceeded"
        assert err_t["prompt_tokens"] == 120
        assert err_t["max_context_tokens"] == 128
    finally:
        srv.shutdown()
        srv.server_close()


def test_context_budget_result_and_o1_ns_latency() -> None:
    ctx = _make_ctx(max_seq=131072, safety_margin=16)
    res_ok = ctx.check_context_budget(1000, 32768)
    assert isinstance(res_ok, ContextBudgetResult)
    assert res_ok.fits is True
    assert res_ok.prompt_tokens == 1000
    assert res_ok.max_context_tokens == 131072
    assert res_ok.usable_context_tokens == 131056
    assert res_ok.effective_max_tokens == 32768

    res_clamp = ctx.check_context_budget(131000, 32768)
    assert res_clamp.fits is True
    assert res_clamp.available_completion_tokens == 56
    assert res_clamp.effective_max_tokens == 56

    with pytest.raises(ContextOverflowError) as ei:
        ctx.validate_prompt_bounds(131056, 64)
    assert ei.value.prompt_tokens == 131056
    assert ei.value.max_context_tokens == 131072

    iters = 10000
    t0 = time.perf_counter_ns()
    for _ in range(iters):
        ctx.check_context_budget(65536, 4096)
    elapsed_ns = time.perf_counter_ns() - t0
    per_call_ns = elapsed_ns / iters
    # Strict O(1): must average well under 50,000 ns (50 us) per call even on slow CI
    assert per_call_ns < 50_000.0, f"check_context_budget too slow: {per_call_ns:.1f} ns/call"


def test_fit_context_to_vram_edge_cases_and_ns_latency() -> None:
    # 1. 128 GiB DGX node: ample VRAM -> preserves requested_max_seq unchanged
    dgx_fit = VramContextFitter.fit(
        requested_max_seq=131072,
        free_vram_mib=124_600.0,
        weights_mib=20_000.0,
        kv_bytes_per_token=65_536.0,
        headroom_mib=1024.0,
    )
    assert dgx_fit.fitted_max_seq == 131072
    assert dgx_fit.clamped is False
    assert dgx_fit.insufficient_vram is False
    assert fit_context_to_vram(131072, 124_600.0, 20_000.0, 65_536.0) == 131072

    # 2. 16 GiB tight VRAM node (e.g. RTX 5070 Ti): clamps to 4096-aligned safe context
    # avail = 16303 - 12500 - 1024 = 2779 MiB -> 2779 * 16 = 44464 tokens -> 40960
    tight_16g = fit_context_to_vram(
        requested_max_seq=131072,
        free_vram_mib=16303.0,
        weights_mib=12500.0,
        kv_bytes_per_token=65_536.0,
        headroom_mib=1024.0,
    )
    assert tight_16g == 40960
    assert tight_16g % 4096 == 0
    assert tight_16g < 131072

    # 3. Very tight VRAM (< 4096 tokens, >= 512 tokens) -> power-of-two clamp
    # avail = 1200 - 0 - 1024 = 176 MiB -> 176 * 16 = 2816 tokens -> 2048
    pow2_fit = fit_context_to_vram(
        requested_max_seq=32768,
        free_vram_mib=1200.0,
        weights_mib=0.0,
        kv_bytes_per_token=65_536.0,
        headroom_mib=1024.0,
    )
    assert pow2_fit == 2048

    # 4. Insufficient VRAM (weights + headroom >= free VRAM) -> 0
    insuff = VramContextFitter.fit(
        requested_max_seq=65536,
        free_vram_mib=8192.0,
        weights_mib=8000.0,
        kv_bytes_per_token=65_536.0,
        headroom_mib=1024.0,
    )
    assert insuff.fitted_max_seq == 0
    assert insuff.insufficient_vram is True

    # 5. ServerContext integration with fit_vram=True and --fit CLI flag
    ctx_fit = _make_ctx(
        max_seq=131072,
        fit_vram=True,
        free_vram_mib=16303.0,
        weights_mib=12500.0,
        kv_bytes_per_token=65_536.0,
    )
    assert ctx_fit.max_seq == 40960

    ctx_cli_fit = _make_ctx(
        max_seq=131072,
        cmd=("zako-engine", "--fit"),
        free_vram_mib=16303.0,
        weights_mib=12500.0,
        kv_bytes_per_token=65_536.0,
    )
    assert ctx_cli_fit.fit_vram is True
    assert ctx_cli_fit.max_seq == 40960

    # 6. O(1) ns timing check
    iters = 10000
    t0 = time.perf_counter_ns()
    for _ in range(iters):
        fit_context_to_vram(131072, 16303.0, 12500.0, 65_536.0)
    per_call_ns = (time.perf_counter_ns() - t0) / iters
    assert per_call_ns < 50_000.0, f"fit_context_to_vram too slow: {per_call_ns:.1f} ns/call"


def test_engine_policy_malformed_json_guard_and_secret_auth() -> None:
    ctx = _make_ctx(max_seq=4096)
    # 0. Unit guard: if _read_optional_ctrl_body() returns None, _handle_post_engine_policy returns cleanly
    sent: List[Tuple[int, Any]] = []

    class _NoneBodyHandler:
        def _check_worker_secret(self, *, required: bool = False) -> bool:
            return True

        def _read_optional_ctrl_body(self) -> Optional[Dict[str, Any]]:
            return None

        def _send_json(self, status: int, obj: Any) -> None:
            sent.append((status, obj))

        def _send_error(self, status: int, msg: str, *args: Any, **kwargs: Any) -> None:
            sent.append((status, msg))

    rt = AdapterRuntime(
        ctx=ctx,
        is_pool=False,
        access_controller=None,
        expected_worker_secret="topsecret-xyz",
        is_cluster_worker=False,
        draining_flag=[False],
        keepalive_interval_s=15.0,
        node_capabilities_fn=lambda: {},
    )
    _handle_post_engine_policy(_NoneBodyHandler(), rt)
    assert sent == []
    assert ctx.pin is False

    # Non-cluster-worker with expected_worker_secret configured: auth must still be enforced!
    srv, _t, port = _start_server(ctx, worker_secret="topsecret-xyz", is_cluster_worker=False)
    try:
        # 1. Missing secret -> 401/403 rejected (aligned with _check_internal_lifecycle_auth)
        st_unauth, _ = _post_raw(port, "/internal/engine/policy", b'{"pin": true}')
        assert st_unauth in (401, 403)

        # 2. Malformed JSON with valid secret -> safe no-op (never 500 crash, pin stays False)
        st_bad, payload_bad = _post_raw(
            port,
            "/internal/engine/policy",
            b"{not-valid-json",
            headers={"X-Zako-Worker-Secret": "topsecret-xyz"},
        )
        assert st_bad in (200, 400)
        assert ctx.pin is False

        # 3. Valid JSON + valid secret -> 200 and updates pin
        st_ok, payload_ok = _post_raw(
            port,
            "/internal/engine/policy",
            b'{"pin": true, "idle_timeout_sec": 120}',
            headers={"X-Zako-Worker-Secret": "topsecret-xyz"},
        )
        assert st_ok == 200
        assert payload_ok["pin"] is True
        assert payload_ok["idle_timeout_sec"] == 120.0
    finally:
        srv.shutdown()
        srv.server_close()
