"""HTTP verb route dispatchers (GET, PATCH, DELETE, POST) for http_adapter."""
from __future__ import annotations

import sys
import time
import uuid
from typing import Any, Dict, List, Optional

from .access_control import AccessControlError, AuthContext, RequestLease
from .http_adapter_common import AdapterRuntime
from .http_adapter_metrics import _collect_observed_models, _compute_live_load
from .model_discovery import context_model, public_model
from .multimodal import AudioShmHandle, MultimodalError, VisionShmHandle
from .stt import (
    AudioValidationError,
    MAX_AUDIO_BYTES,
    SttUnavailableError,
    transcribe_audio_request,
)
from .operator_api import (
    handle_management_delete,
    handle_management_get,
    handle_management_patch,
    handle_management_post,
)
from .service import (
    ContextOverflowError,
    MultiModelRouter,
    ServerContext,
    ServerOverloadedError,
    ServiceUnavailableError,
    parse_response_format,
)
from .telemetry import collect_system_resources


def handle_get(handler: Any, rt: AdapterRuntime) -> None:
    handler._operator_actor = None
    try:
        path, _, query_str = handler.path.partition("?")
        if not handler._allow_worker_route(path):
            return
        if handle_management_get(
            handler,
            rt.access_controller,
            path,
            query_str,
            observed_models_fn=lambda: _collect_observed_models(
                rt.ctx, rt.is_pool, draining=rt.draining_flag[0]
            ),
            system_resources_fn=collect_system_resources,
        ):
            return
        if path == "/admin/api/system-resources":
            if handler._require_admin() is None:
                return
            res = collect_system_resources()
            load = _compute_live_load(rt.ctx, rt.is_pool)
            status_code, _snap = rt.ctx.health_snapshot()
            node_status = (
                "draining"
                if rt.draining_flag[0]
                else ("healthy" if 200 <= status_code < 300 else "unhealthy")
            )
            handler._send_json(
                200,
                {
                    "timestamp": time.time(),
                    "host": res,
                    "nodes": [
                        {
                            "name": "local",
                            "tier": "standalone",
                            "status": node_status,
                            "url": "",
                            "active_requests": load["active_requests"],
                            "models": list(load["models"]),
                            "system_resources": res,
                        }
                    ],
                },
            )
            return
        if path in ("/health", "/v1/health"):
            status_code, snap = rt.ctx.health_snapshot()
            snap_out = dict(snap)
            snap_out["system_resources"] = collect_system_resources()
            handler._send_json(status_code, snap_out)
            return
        if path == "/v1/node/capabilities":
            handler._send_json(200, rt.get_node_capabilities())
            return
        if path in ("/v1/models", "/models"):
            if not handler._check_worker_secret():
                return
            auth = None
            if not rt.is_cluster_worker and rt.access_controller is not None and rt.access_controller.is_auth_enabled():
                auth = handler._authenticate_inference()
                if auth is None:
                    return
            entries = rt.ctx.list_models() if rt.is_pool else [context_model(rt.ctx)]
            handler._send_json(200, {"object":"list","data":[item for e in entries
                if (item := public_model(e,auth)) is not None]})
            return
        handler._send_error(404, f"Not found: {path}", "invalid_request_error", "not_found")
    except AccessControlError as exc:
        handler._send_access_error(exc)
    except Exception as e:
        sys.stderr.write(f"[error] GET failed: {e}\n")
        handler._send_error(500, str(e), "server_error", "internal_error")

def handle_patch(handler: Any, rt: AdapterRuntime) -> None:
    handler._operator_actor = None
    handler._body_consumed = False
    try:
        path = handler.path.split("?", 1)[0]
        if not handler._allow_worker_route(path):
            return
        if handle_management_patch(
            handler,
            rt.access_controller,
            path,
            on_model_config_updated=handler._apply_local_model_config,
        ):
            return
        handler._send_error(404, f"Not found: {path}", "invalid_request_error", "not_found")
    except AccessControlError as exc:
        handler._send_access_error(exc)
    except Exception as e:
        sys.stderr.write(f"[error] PATCH failed: {e}\n")
        handler._send_error(500, str(e), "server_error", "internal_error")
    finally:
        handler._drain_request_body()

def handle_delete(handler: Any, rt: AdapterRuntime) -> None:
    handler._operator_actor = None
    handler._body_consumed = False
    try:
        path = handler.path.split("?", 1)[0]
        if not handler._allow_worker_route(path):
            return
        if handle_management_delete(handler, rt.access_controller, path):
            return
        handler._send_error(404, f"Not found: {path}", "invalid_request_error", "not_found")
    except AccessControlError as exc:
        handler._send_access_error(exc)
    except Exception as e:
        sys.stderr.write(f"[error] DELETE failed: {e}\n")
        handler._send_error(500, str(e), "server_error", "internal_error")
    finally:
        handler._drain_request_body()

def handle_post(handler: Any, rt: AdapterRuntime) -> None:
    handler._operator_actor = None
    handler._body_consumed = False
    request_started = time.monotonic()
    try:
        _do_post_inner(handler, rt, request_started)
    except AccessControlError as exc:
        handler._send_access_error(exc)
    except Exception as e:
        sys.stderr.write(f"[error] POST failed: {e}\n")
        handler._send_error(500, str(e), "server_error", "internal_error")
    finally:
        handler._drain_request_body()

def _do_post_inner(handler: Any, rt: AdapterRuntime, request_started: float) -> None:
    path = handler.path.split("?", 1)[0]
    if path == "/internal/unload":
        _handle_post_internal_unload(handler, rt)
        return
    if path in ("/internal/warm", "/internal/load"):
        _handle_post_internal_warm(handler, rt)
        return
    if path in ("/v1/audio/transcriptions", "/audio/transcriptions"):
        _handle_post_audio_transcriptions(handler, rt)
        return
    if not handler._allow_worker_route(path):
        return
    if handle_management_post(
        handler,
        rt.access_controller,
        path,
        on_model_config_updated=handler._apply_local_model_config,
    ):
        return
    if path in ("/v1/context/inspect", "/context/inspect"):
        _handle_post_context_inspect(handler, rt)
        return
    if path in ("/v1/engine/unload", "/engine/unload"):
        _handle_post_engine_unload(handler, rt)
        return
    if path in ("/v1/engine/load", "/engine/load"):
        _handle_post_engine_load(handler, rt)
        return
    if path == "/internal/engine/policy":
        _handle_post_engine_policy(handler, rt)
        return
    if path == "/internal/drain":
        _handle_post_drain(handler, rt)
        return
    _handle_post_completions(handler, rt, path, request_started)

def _handle_post_context_inspect(handler: Any, rt: AdapterRuntime) -> None:
    ctrl = handler._read_optional_ctrl_body()
    if rt.is_pool:
        try:
            rctx = rt.ctx.resolve(ctrl.get("model"))
        except KeyError as e:
            handler._send_error(404, str(e), "invalid_request_error", "model_not_found")
            return
    else:
        rctx = rt.ctx
    raw_msgs = ctrl.get("messages")
    messages = [m for m in raw_msgs if isinstance(m, dict)] if isinstance(raw_msgs, list) else []
    draft = ctrl.get("draft") if isinstance(ctrl.get("draft"), str) else ""
    try:
        eff_max_out = handler._parse_max_tokens(ctrl, rctx)
    except ValueError:
        eff_max_out = max(1, min(32768, int(rctx.default_max_tokens)))

    def _count_text(text: str) -> int:
        if not text:
            return 0
        return len(rctx.tokenizer.encode(text, add_special_tokens=False))

    system_toks = 0
    user_toks = 0
    assistant_toks = 0
    per_msg: List[Dict[str, Any]] = []
    for idx, m in enumerate(messages):
        role = str(m.get("role") or "user")
        raw_content = m.get("content")
        if isinstance(raw_content, str):
            text = raw_content
        elif isinstance(raw_content, list):
            text = "\n".join(
                str(part.get("text", ""))
                for part in raw_content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        else:
            text = ""
        toks = _count_text(text)
        if role in ("system", "developer"):
            system_toks += toks
        elif role == "assistant":
            assistant_toks += toks
        else:
            user_toks += toks
        preview = " ".join(text.split())
        if len(preview) > 72:
            preview = preview[:71] + "…"
        per_msg.append({
            "index": idx,
            "role": role,
            "tokens": toks,
            "chars": len(text),
            "preview": preview,
        })

    total_prompt_toks = 0
    if messages:
        try:
            prompt_ids, _ = rctx.encode_chat(messages, None, ctrl)
            total_prompt_toks = len(prompt_ids)
        except Exception:
            total_prompt_toks = system_toks + user_toks + assistant_toks
    template_toks = max(0, total_prompt_toks - (system_toks + user_toks + assistant_toks))
    draft_toks = _count_text(draft)
    handler._send_json(200, {
        "model": rctx.model_id,
        "exact": True,
        "context_window": rctx.max_seq,
        "max_output_tokens": eff_max_out,
        "total_prompt_tokens": total_prompt_toks,
        "draft_tokens": draft_toks,
        "categories": {
            "system": system_toks,
            "template": template_toks,
            "user": user_toks,
            "assistant": assistant_toks,
            "draft": draft_toks,
        },
        "messages": per_msg,
    })
    return


def _handle_post_engine_unload(handler: Any, rt: AdapterRuntime) -> None:
    if rt.is_cluster_worker and not handler._check_worker_secret(required=True):
        return
    ctrl = handler._read_optional_ctrl_body()
    if rt.is_pool:
        try:
            rctx = rt.ctx.resolve(ctrl.get("model"))
        except KeyError as e:
            handler._send_error(404, str(e), "invalid_request_error", "model_not_found")
            return
    else:
        rctx = rt.ctx
    ok, status_msg = rctx.unload_engine(reason="api", force=bool(ctrl.get("force", False)))
    lc = rctx.lifecycle_snapshot()
    if not ok:
        err_payload: Dict[str, Any] = {
            "error": {
                "message": status_msg,
                "type": "conflict_error",
                "code": "engine_pinned" if "pinned" in status_msg.lower() else "engine_busy",
            },
            "engine_state": lc["engine_state"],
            "engine_loaded": lc["engine_loaded"],
            "active_requests": lc["active_requests"],
            "load_count": lc["load_count"],
            "unload_count": lc["unload_count"],
        }
        if rt.is_pool:
            err_payload["model"] = rctx.model_id
        handler._send_json(409, err_payload)
        return
    ok_payload: Dict[str, Any] = {
        "status": status_msg,
        "engine_state": lc["engine_state"],
        "engine_loaded": lc["engine_loaded"],
        "active_requests": lc["active_requests"],
        "load_count": lc["load_count"],
        "unload_count": lc["unload_count"],
    }
    if rt.is_pool:
        ok_payload["model"] = rctx.model_id
    handler._send_json(200, ok_payload)
    return



def _handle_post_engine_load(handler: Any, rt: AdapterRuntime) -> None:
    if rt.is_cluster_worker and not handler._check_worker_secret(required=True):
        return
    ctrl = handler._read_optional_ctrl_body()
    if rt.is_pool:
        try:
            rctx = rt.ctx.resolve(ctrl.get("model"))
        except KeyError as e:
            handler._send_error(404, str(e), "invalid_request_error", "model_not_found")
            return
    else:
        rctx = rt.ctx
    try:
        rctx.ensure_engine_loaded()
    except ServiceUnavailableError as e:
        handler._send_error(503, str(e), "server_error", "service_unavailable", extra_headers={"Retry-After": "1"})
        return
    lc = rctx.lifecycle_snapshot()
    load_payload: Dict[str, Any] = {
        "status": "loaded",
        "engine_state": lc["engine_state"],
        "engine_loaded": lc["engine_loaded"],
        "active_requests": lc["active_requests"],
        "load_count": lc["load_count"],
        "unload_count": lc["unload_count"],
    }
    if rt.is_pool:
        load_payload["model"] = rctx.model_id
    handler._send_json(200, load_payload)
    return



def _handle_post_engine_policy(handler: Any, rt: AdapterRuntime) -> None:
    if not _check_internal_lifecycle_auth(handler, rt):
        return
    ctrl = handler._read_optional_ctrl_body()
    if ctrl is None:
        return
    req_model = ctrl.get("model") or ctrl.get("model_id")
    if rt.is_pool:
        try:
            rctx = rt.ctx.resolve(req_model)
        except KeyError as e:
            handler._send_error(404, str(e), "invalid_request_error", "model_not_found")
            return
    else:
        if req_model:
            req_low = str(req_model).strip().lower()
            known = {str(rt.ctx.model_id).strip().lower()} | {
                str(a).strip().lower() for a in (getattr(rt.ctx, "model_aliases", None) or [])
            }
            if req_low not in known:
                handler._send_error(
                    404,
                    f"Unknown model '{req_model}'",
                    "invalid_request_error",
                    "model_not_found",
                )
                return
        rctx = rt.ctx
    raw_pin = ctrl["pin"] if "pin" in ctrl else (ctrl["keep_hot"] if "keep_hot" in ctrl else None)
    raw_idle = ctrl.get("idle_timeout_sec")
    if raw_idle is not None:
        try:
            raw_idle = max(0.0, float(raw_idle))
        except (TypeError, ValueError):
            handler._send_error(400, "`idle_timeout_sec` must be a number", "invalid_request_error", "invalid_request")
            return
    lc = rctx.update_lifecycle_policy(pin=raw_pin, idle_timeout_sec=raw_idle)
    handler._send_json(200, {
        "model": rctx.model_id,
        "pin": lc["pin"],
        "idle_timeout_sec": lc["idle_timeout_sec"],
        "lazy_load": lc["lazy_load"],
        "engine_state": lc["engine_state"],
        "engine_loaded": lc["engine_loaded"],
        "load_count": lc["load_count"],
        "unload_count": lc["unload_count"],
    })
    return



def _handle_post_drain(handler: Any, rt: AdapterRuntime) -> None:
    if not handler._check_worker_secret(required=True):
        return
    body = handler._read_json_object() or {}
    draining_val = body.get("draining", True) if isinstance(body, dict) else True
    rt.draining_flag[0] = bool(draining_val)
    active = _compute_live_load(rt.ctx, rt.is_pool)["active_requests"]
    handler._send_json(200, {"draining": rt.draining_flag[0], "active_requests": active})
    return


def _check_internal_lifecycle_auth(handler: Any, rt: AdapterRuntime) -> bool:
    if rt.is_cluster_worker or rt.expected_worker_secret:
        return bool(handler._check_worker_secret(required=True))
    if rt.access_controller is not None and rt.access_controller.is_auth_enabled():
        return handler._require_admin() is not None
    return True


def _resolve_lifecycle_ctx(handler: Any, rt: AdapterRuntime, ctrl: Dict[str, Any]) -> Any:
    req_model = ctrl.get("model") or ctrl.get("model_id")
    if rt.is_pool:
        try:
            return rt.ctx.resolve(req_model)
        except KeyError as e:
            handler._send_error(404, str(e), "invalid_request_error", "model_not_found")
            return None
    if req_model:
        req_low = str(req_model).strip().lower()
        known = {str(rt.ctx.model_id).strip().lower()} | {
            str(a).strip().lower() for a in (getattr(rt.ctx, "model_aliases", None) or [])
        }
        if req_low not in known:
            handler._send_error(
                404,
                f"Unknown model '{req_model}'",
                "invalid_request_error",
                "model_not_found",
            )
            return None
    return rt.ctx


def _handle_post_internal_unload(handler: Any, rt: AdapterRuntime) -> None:
    if not _check_internal_lifecycle_auth(handler, rt):
        return
    ctrl = handler._read_optional_ctrl_body()
    if ctrl is None:
        return
    rctx = _resolve_lifecycle_ctx(handler, rt, ctrl)
    if rctx is None:
        return
    ok, status_msg = rctx.unload_engine(reason="admin_manual", force=bool(ctrl.get("force", False)))
    lc = rctx.lifecycle_snapshot()
    if not ok:
        handler._send_json(
            409,
            {
                "ok": False,
                "model": rctx.model_id,
                "error": {
                    "message": status_msg,
                    "type": "conflict_error",
                    "code": "engine_pinned" if "pinned" in status_msg.lower() else "engine_busy",
                },
                "engine_state": lc["engine_state"],
                "engine_loaded": lc["engine_loaded"],
                "active_requests": lc["active_requests"],
                "load_count": lc["load_count"],
                "unload_count": lc["unload_count"],
            },
        )
        return
    handler._send_json(
        200,
        {
            "ok": True,
            "status": status_msg,
            "model": rctx.model_id,
            "engine_state": lc["engine_state"],
            "engine_loaded": lc["engine_loaded"],
            "active_requests": lc["active_requests"],
            "load_count": lc["load_count"],
            "unload_count": lc["unload_count"],
        },
    )


def _handle_post_internal_warm(handler: Any, rt: AdapterRuntime) -> None:
    if not _check_internal_lifecycle_auth(handler, rt):
        return
    ctrl = handler._read_optional_ctrl_body()
    if ctrl is None:
        return
    rctx = _resolve_lifecycle_ctx(handler, rt, ctrl)
    if rctx is None:
        return
    try:
        rctx.ensure_engine_loaded()
    except ServiceUnavailableError as e:
        handler._send_error(
            503,
            str(e),
            "server_error",
            "service_unavailable",
            extra_headers={"Retry-After": "1"},
        )
        return
    lc = rctx.lifecycle_snapshot()
    handler._send_json(
        200,
        {
            "ok": True,
            "status": "loaded",
            "model": rctx.model_id,
            "engine_state": lc["engine_state"],
            "engine_loaded": lc["engine_loaded"],
            "active_requests": lc["active_requests"],
            "load_count": lc["load_count"],
            "unload_count": lc["unload_count"],
        },
    )



def _handle_post_audio_transcriptions(handler: Any, rt: AdapterRuntime) -> None:
    if not handler._check_worker_secret():
        return
    if not rt.is_cluster_worker and rt.access_controller is not None and rt.access_controller.is_auth_enabled():
        if handler._authenticate_inference() is None:
            return

    max_multipart_bytes = MAX_AUDIO_BYTES + 1024 * 1024
    raw_len = handler.headers.get("Content-Length")
    try:
        content_len = int(raw_len) if raw_len is not None else -1
    except (TypeError, ValueError):
        content_len = -1
    if content_len <= 0:
        handler._send_error(400, "Missing or empty multipart body", "invalid_request_error", "invalid_audio")
        return
    if content_len > max_multipart_bytes:
        handler._send_error(
            413,
            f"Audio upload exceeds maximum size of {MAX_AUDIO_BYTES} bytes",
            "invalid_request_error",
            "audio_too_large",
        )
        return

    raw_body = handler.rfile.read(content_len)
    if hasattr(handler, "_body_consumed"):
        handler._body_consumed = True
    content_type = str(handler.headers.get("Content-Type") or "")

    try:
        response_format, res = transcribe_audio_request(content_type, raw_body)
    except AudioValidationError as exc:
        handler._send_error(exc.http_status, str(exc), "invalid_request_error", exc.code)
        return
    except SttUnavailableError as exc:
        handler._send_error(exc.http_status, str(exc), "server_error", exc.code)
        return

    if response_format == "text":
        encoded = res.text.encode("utf-8")
        handler.send_response(200)
        handler.send_header("Content-Type", "text/plain; charset=utf-8")
        handler.send_header("Content-Length", str(len(encoded)))
        if hasattr(handler, "_send_cors_headers"):
            handler._send_cors_headers()
        handler.end_headers()
        handler.wfile.write(encoded)
        return

    handler._send_json(200, {"text": res.text})

def _handle_post_completions(handler: Any, rt: AdapterRuntime, path: str, request_started: float) -> None:
    is_chat = path in ("/v1/chat/completions", "/chat/completions")
    is_text = path in ("/v1/completions", "/completions")
    if not is_chat and not is_text:
        handler._send_error(404, f"Not found: {path}", "invalid_request_error", "not_found")
        return

    if not handler._check_worker_secret():
        return

    auth_ctx: Optional[AuthContext] = None
    if not rt.is_cluster_worker and rt.access_controller is not None and rt.access_controller.is_auth_enabled():
        auth_ctx = handler._authenticate_inference()
        if auth_ctx is None:
            return

    body = handler._read_json_object()
    if body is None:
        return

    if rt.is_pool:
        try:
            rctx = rt.ctx.resolve(body.get("model"))
        except KeyError as e:
            handler._send_error(404, str(e), "invalid_request_error", "model_not_found")
            return
    else:
        rctx = rt.ctx

    model_name = body.get("model") or rctx.model_id
    stream = bool(body.get("stream", False))
    stream_opts = body.get("stream_options")
    if stream_opts is not None and not isinstance(stream_opts, dict):
        handler._send_error(400, "`stream_options` must be an object", "invalid_request_error", "invalid_request")
        return
    include_usage = bool((stream_opts or {}).get("include_usage", False))
    include_zako_metrics = bool((stream_opts or {}).get("include_zako_metrics", False))

    try:
        max_tokens = handler._parse_max_tokens(body, rctx)
    except ValueError as e:
        handler._send_error(400, str(e), "invalid_request_error", "invalid_max_tokens")
        return

    try:
        stop_strings = handler._parse_stop_strings(body)
    except ValueError as e:
        handler._send_error(400, str(e), "invalid_request_error", "invalid_stop")
        return

    try:
        parse_response_format(body)
    except ValueError as e:
        handler._send_error(400, str(e), "invalid_request_error", "invalid_response_format")
        return

    created = int(time.time())

    if is_text:
        try:
            req_sampling = rctx.resolve_sampling(body, is_thinking=False)
        except Exception as e:
            handler._send_error(400, f"Invalid sampling parameter: {e}", "invalid_request_error", "invalid_sampling")
            return
        raw_prompt = body.get("prompt")
        echo = bool(body.get("echo", False))
        prompt_text = ""
        try:
            if isinstance(raw_prompt, str):
                prompt_text = raw_prompt
                prompt_ids = rctx.tokenizer.encode(prompt_text, add_special_tokens=False)
            elif isinstance(raw_prompt, list) and raw_prompt:
                if all(isinstance(x, int) and not isinstance(x, bool) for x in raw_prompt):
                    prompt_ids = list(raw_prompt)
                    if echo:
                        prompt_text = rctx.tokenizer.decode(prompt_ids, skip_special_tokens=False)
                elif isinstance(raw_prompt[0], str):
                    prompt_text = raw_prompt[0]
                    prompt_ids = rctx.tokenizer.encode(prompt_text, add_special_tokens=False)
                else:
                    raise ValueError("`prompt` must be a string, list of strings, or list of token IDs")
            else:
                raise ValueError("`prompt` must be a non-empty string or token ID list")
            if not prompt_ids:
                raise ValueError("`prompt` encoded to zero tokens")
        except Exception as e:
            handler._send_error(400, str(e), "invalid_request_error", "invalid_prompt")
            return

        prompt_tok_count = len(prompt_ids)
        try:
            eff_max_tokens = rctx.validate_prompt_bounds(prompt_tok_count, max_tokens, param="prompt")
        except ContextOverflowError as e:
            handler._send_json(e.http_status, e.to_openai_error(param="prompt"))
            return
        except ValueError as e:
            handler._send_error(400, str(e), "invalid_request_error", "context_length_exceeded")
            return

        lease: Optional[RequestLease] = None
        if auth_ctx is not None:
            assert rt.access_controller is not None
            try:
                lease = rt.access_controller.check_and_acquire(
                    auth_ctx,
                    model=model_name,
                    prompt_tokens_est=prompt_tok_count,
                    requested_max_tokens=max_tokens,
                )
            except AccessControlError as exc:
                handler._send_access_error(exc)
                return
            eff_max_tokens = min(eff_max_tokens, lease.clamped_max_tokens)

        reported_prompt_tokens = 0
        reported_comp_tokens = 0
        slot_acquired = False
        try:
            try:
                rctx.acquire_slot()
                slot_acquired = True
            except ServerOverloadedError as e:
                handler._send_error(429, str(e), "rate_limit_error", "server_overloaded", extra_headers={"Retry-After": "1"})
                return
            except ServiceUnavailableError as e:
                handler._send_error(503, str(e), "server_error", "service_unavailable", extra_headers={"Retry-After": "1"})
                return

            req_id = f"cmpl-{uuid.uuid4().hex[:24]}"
            reported_prompt_tokens = prompt_tok_count
            if stream:
                reported_comp_tokens = handler._handle_text_stream(
                    req_id, created, model_name, prompt_ids, prompt_tok_count,
                    eff_max_tokens, stop_strings, include_usage, prompt_text if echo else "",
                    req_sampling, rctx,
                )
            else:
                reported_comp_tokens = handler._handle_text_non_stream(
                    req_id, created, model_name, prompt_ids, prompt_tok_count,
                    eff_max_tokens, stop_strings, prompt_text if echo else "",
                    req_sampling, rctx,
                )
        finally:
            if slot_acquired:
                rctx.release_slot()
            if lease is not None:
                lease.release(
                    prompt_tokens=reported_prompt_tokens,
                    completion_tokens=reported_comp_tokens,
                    latency_ms=(time.time() - created) * 1000.0,
                    model=model_name,
                )
        return

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
        handler._send_error(
            400,
            "`messages` must be a non-empty list of message objects",
            "invalid_request_error",
            "invalid_messages",
        )
        return

    tools = body.get("tools")

    vis_handle: Optional[VisionShmHandle] = None
    aud_handle: Optional[AudioShmHandle] = None
    try:
        if hasattr(rctx, "prepare_multimodal_chat"):
            try:
                mm_res = rctx.prepare_multimodal_chat(messages, tools, body, return_audio_handle=True)
            except TypeError:
                mm_res = rctx.prepare_multimodal_chat(messages, tools, body)
            if len(mm_res) == 4:
                prompt_ids, starts_in_think, vis_handle, aud_handle = mm_res
            else:
                prompt_ids, starts_in_think, vis_handle = mm_res
        else:
            prompt_ids, starts_in_think = rctx.encode_chat(messages, tools, body)
    except MultimodalError as e:
        handler._send_error(e.http_status, str(e), "invalid_request_error", e.code)
        return
    except AudioValidationError as e:
        handler._send_error(e.http_status, str(e), "invalid_request_error", e.code)
        return
    except SttUnavailableError as e:
        handler._send_error(e.http_status, str(e), "server_error", e.code)
        return
    except Exception as e:
        handler._send_error(400, f"Chat template encoding failed: {e}", "invalid_request_error", "invalid_messages")
        return

    try:
        try:
            req_sampling = rctx.resolve_sampling(body, is_thinking=starts_in_think)
        except Exception as e:
            handler._send_error(400, f"Invalid sampling parameter: {e}", "invalid_request_error", "invalid_sampling")
            return

        if vis_handle is not None or aud_handle is not None:
            req_sampling = dict(req_sampling)
            if vis_handle is not None:
                req_sampling["vis_shm"] = vis_handle.shm_name
            if aud_handle is not None:
                req_sampling["aud_shm"] = aud_handle.shm_name

        prompt_tok_count = len(prompt_ids)
        try:
            eff_max_tokens = rctx.validate_prompt_bounds(prompt_tok_count, max_tokens, param="messages")
        except ContextOverflowError as e:
            handler._send_json(e.http_status, e.to_openai_error(param="messages"))
            return
        except ValueError as e:
            handler._send_error(400, str(e), "invalid_request_error", "context_length_exceeded")
            return

        lease = None
        if auth_ctx is not None:
            assert rt.access_controller is not None
            try:
                lease = rt.access_controller.check_and_acquire(
                    auth_ctx,
                    model=model_name,
                    prompt_tokens_est=prompt_tok_count,
                    requested_max_tokens=max_tokens,
                )
            except AccessControlError as exc:
                handler._send_access_error(exc)
                return
            eff_max_tokens = min(eff_max_tokens, lease.clamped_max_tokens)

        reported_prompt_tokens = 0
        reported_comp_tokens = 0
        slot_acquired = False
        try:
            try:
                rctx.acquire_slot()
                slot_acquired = True
            except ServerOverloadedError as e:
                handler._send_error(429, str(e), "rate_limit_error", "server_overloaded", extra_headers={"Retry-After": "1"})
                return
            except ServiceUnavailableError as e:
                handler._send_error(503, str(e), "server_error", "service_unavailable", extra_headers={"Retry-After": "1"})
                return

            req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            reported_prompt_tokens = prompt_tok_count
            if stream:
                reported_comp_tokens = handler._handle_stream(
                    req_id, created, model_name, prompt_ids, prompt_tok_count,
                    eff_max_tokens, starts_in_think, tools, stop_strings, include_usage,
                    req_sampling, rctx,
                    include_zako_metrics=include_zako_metrics, request_started=request_started,
                )
            else:
                reported_comp_tokens = handler._handle_non_stream(
                    req_id, created, model_name, prompt_ids, prompt_tok_count,
                    eff_max_tokens, starts_in_think, tools, stop_strings,
                    req_sampling, rctx,
                )
        finally:
            if slot_acquired:
                rctx.release_slot()
            if lease is not None:
                lease.release(
                    prompt_tokens=reported_prompt_tokens,
                    completion_tokens=reported_comp_tokens,
                    latency_ms=(time.time() - created) * 1000.0,
                    model=model_name,
                )
    finally:
        if vis_handle is not None:
            vis_handle.unlink()
        if aud_handle is not None:
            aud_handle.unlink()

