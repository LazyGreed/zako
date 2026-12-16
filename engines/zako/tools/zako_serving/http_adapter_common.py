"""Shared runtime context, auth, framing, and SSE helpers for http_adapter."""
from __future__ import annotations

import hmac
import json
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Union

from .access_control import AccessController
from .http_adapter_metrics import get_node_capabilities
from .http_transport import read_json_body
from .service import MultiModelRouter, ServerContext


@dataclass
class AdapterRuntime:
    """Immutable-shape configuration and shared state bound to an OpenAIHandler class."""

    ctx: Union[ServerContext, MultiModelRouter]
    is_pool: bool
    keepalive_interval_s: float
    access_controller: Optional[AccessController]
    expected_worker_secret: str
    is_cluster_worker: bool
    draining_flag: List[bool]
    node_capabilities_fn: Optional[Callable[[], Dict[str, Any]]]

    def get_node_capabilities(self) -> Dict[str, Any]:
        return get_node_capabilities(
            self.ctx,
            self.is_pool,
            self.node_capabilities_fn,
            self.draining_flag,
        )


def check_worker_secret(handler: Any, rt: AdapterRuntime, *, required: bool = False) -> bool:
    if not rt.expected_worker_secret:
        if required or rt.is_cluster_worker:
            handler._send_error(503, "Worker secret is not configured", "server_error", "worker_secret_not_configured")
            return False
        return True
    provided = handler.headers.get("X-Zako-Worker-Secret") or ""
    if not hmac.compare_digest(provided, rt.expected_worker_secret):
        handler._send_error(
            401,
            "Invalid or missing X-Zako-Worker-Secret header",
            "authentication_error",
            "unauthorized",
        )
        return False
    return True

def allow_worker_route(handler: Any, rt: AdapterRuntime, path: str) -> bool:
    if not rt.is_cluster_worker:
        return True
    if path in (
        "/health", "/v1/health", "/v1/node/capabilities",
        "/v1/models", "/models",
        "/v1/chat/completions", "/chat/completions",
        "/v1/completions", "/completions",
        "/v1/engine/unload", "/engine/unload",
        "/v1/engine/load", "/engine/load",
        "/internal/drain", "/internal/engine/policy",
    ):
        return True
    handler._send_error(404, "Use the cluster gateway for accounts and administration", "invalid_request_error", "not_found")
    return False

def send_json(
    handler: Any,
    rt: AdapterRuntime,
    code: int,
    payload: Dict[str, Any],
    extra_headers: Optional[Dict[str, str]] = None,
) -> bool:
    handler._drain_request_body()
    actor = getattr(handler, "_operator_actor", None)
    route = handler.path.split("?", 1)[0]
    if actor is not None and rt.access_controller is not None and handler.command in ("POST", "PATCH", "DELETE") and (
            route.startswith("/admin/api/") or route.startswith("/model/")):
        handler._operator_actor = None
        try:
            rt.access_controller.record_operator_event(actor, handler.command, route, code)
        except Exception as exc:
            sys.stderr.write(f"[audit] Failed to record operator event: {type(exc).__name__}\n")
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    try:
        handler.send_response(code)
        handler._send_cors()
        handler.send_header("Content-Type", "application/json; charset=utf-8")
        handler.send_header("Content-Length", str(len(raw)))
        if handler.close_connection and not any(
            hk.lower() == "connection" for hk in (extra_headers or {})
        ):
            handler.send_header("Connection", "close")
        if extra_headers:
            for hk, hv in extra_headers.items():
                handler.send_header(hk, hv)
        handler.end_headers()
        handler.wfile.write(raw)
        handler.wfile.flush()
        return True
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
        return False

def send_error(
    handler: Any,
    status_code: int,
    message: str,
    err_type: str = "invalid_request_error",
    code: Optional[str] = None,
    extra_headers: Optional[Dict[str, str]] = None,
) -> bool:
    return handler._send_json(
        status_code,
        {
            "error": {
                "message": message,
                "type": err_type,
                "param": None,
                "code": code,
            }
        },
        extra_headers=extra_headers,
    )

def read_json_object(handler: Any) -> Optional[Dict[str, Any]]:
    try:
        return read_json_body(handler)
    except Exception as e:
        handler._send_error(400, f"Invalid JSON body: {e}", "invalid_request_error", "invalid_json")
        return None

def apply_local_model_config(handler: Any, rt: AdapterRuntime, cfg: Dict[str, Any]) -> None:
    mid = str(cfg.get("model_id") or "").strip()
    if not mid:
        return
    pin_val = cfg.get("keep_hot")
    idle_val = cfg.get("idle_timeout_sec")
    if rt.is_pool:
        if hasattr(rt.ctx, "apply_model_policy"):
            rt.ctx.apply_model_policy(mid, pin=pin_val, idle_timeout_sec=idle_val)
    else:
        low = mid.lower()
        known = {str(getattr(rt.ctx, "model_id", "")).strip().lower()} | {
            str(a).strip().lower() for a in (getattr(rt.ctx, "model_aliases", None) or [])
        }
        if low in known and hasattr(rt.ctx, "update_lifecycle_policy"):
            rt.ctx.update_lifecycle_policy(pin=pin_val, idle_timeout_sec=idle_val)

def parse_max_tokens(body: Dict[str, Any], target_ctx: ServerContext) -> int:
    raw = None
    field_name = "max_tokens"
    if "max_completion_tokens" in body and body["max_completion_tokens"] is not None:
        raw = body["max_completion_tokens"]
        field_name = "max_completion_tokens"
    elif "max_tokens" in body and body["max_tokens"] is not None:
        raw = body["max_tokens"]
        field_name = "max_tokens"
    if raw is None:
        return max(1, min(32768, int(target_ctx.default_max_tokens)))
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"`{field_name}` must be a positive integer")
    if raw < 1:
        raise ValueError(f"`{field_name}` must be >= 1")
    return min(32768, raw)

def parse_stop_strings(body: Dict[str, Any]) -> List[str]:
    raw_stops = body.get("stop")
    if raw_stops is None:
        return []
    if isinstance(raw_stops, str):
        return [raw_stops] if raw_stops else []
    if isinstance(raw_stops, list):
        out: List[str] = []
        for item in raw_stops:
            if not isinstance(item, str):
                raise ValueError("`stop` list elements must be strings")
            if item:
                out.append(item)
        return out
    raise ValueError("`stop` must be a string or list of strings")

def read_optional_ctrl_body(handler: Any) -> Dict[str, Any]:
    ctrl: Dict[str, Any] = {}
    raw_clen = handler.headers.get("Content-Length")
    if raw_clen:
        try:
            clen = int(raw_clen)
            if clen > 0:
                raw = handler.rfile.read(clen)
                handler._body_consumed = True
                if len(raw) < clen:
                    handler.close_connection = True
                parsed = json.loads(raw.decode("utf-8"))
                if isinstance(parsed, dict):
                    ctrl.update(parsed)
        except Exception:
            pass
    if "?" in handler.path:
        from urllib.parse import parse_qs
        qs = parse_qs(handler.path.split("?", 1)[1])
        if "model" not in ctrl and qs.get("model"):
            ctrl["model"] = qs["model"][0]
        if "force" not in ctrl and qs.get("force"):
            ctrl["force"] = qs["force"][0].strip().lower() in ("1", "true", "yes")
    return ctrl

def send_sse(handler: Any, obj: Dict[str, Any]) -> bool:
    chunk = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
    try:
        handler.wfile.write(chunk)
        handler.wfile.flush()
        return True
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
        return False

def send_sse_comment(handler: Any, comment: str = "keepalive") -> bool:
    chunk = f": {comment}\n\n".encode("utf-8")
    try:
        handler.wfile.write(chunk)
        handler.wfile.flush()
        return True
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
        return False
