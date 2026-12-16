"""HTTP/SSE transport and OpenAI-compatible request/response mapping."""
from __future__ import annotations

import hmac
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Union

from .access_control import (
    AccessControlError,
    AccessController,
    AuthContext,
    RequestLease,
)
from .conversation import IncrementalDecoder, StreamingToolCallParser, _StopStringFilter, parse_qwen4_tool_call
from .model_discovery import context_model, public_model
from .http_transport import (
    ClientDisconnectMonitor,
    drain_request_body,
    read_json_body,
    send_inference_cors,
    validate_request_framing,
)
from .operator_api import (
    handle_management_delete,
    handle_management_get,
    handle_management_patch,
    handle_management_post,
    parse_expires_at,
    require_admin,
    require_super_admin,
    require_user,
    send_access_error,
)
from .service import MultiModelRouter, ServerContext, ServerOverloadedError, ServiceUnavailableError, parse_response_format
from .telemetry import build_chat_metrics, build_usage_payload, collect_system_resources


SSE_TOOL_KEEPALIVE_INTERVAL_S: float = 2.0

class ZakoHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

def _read_ram_available_mib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(float(parts[1]) / 1024.0, 1)
    except (OSError, ValueError):
        pass
    return 0.0


def _compute_live_load(
    ctx: Union[ServerContext, MultiModelRouter], is_pool: bool
) -> Dict[str, Any]:
    if is_pool:
        ctxs = list(ctx.contexts.values())
        models = [c.model_id for c in ctxs]
        max_ctx = max((int(getattr(c, "max_seq", 0) or 0) for c in ctxs), default=0)
        model_slots: Dict[str, int] = {}
        max_queue = 0
        active_requests = 0
        queue_depth = 0
        for c in ctxs:
            qs = c.queue_stats() if hasattr(c, "queue_stats") else {}
            slots = int(
                qs.get(
                    "execution_slots",
                    qs.get("max_concurrent", getattr(c, "execution_slots", getattr(c, "max_concurrent", 1))),
                )
                or 1
            )
            model_slots[c.model_id] = slots
            max_queue += int(qs.get("max_queue", getattr(c, "max_queue", 0)) or 0)
            active_requests += int(qs.get("active_requests", 0) or 0)
            queue_depth += int(qs.get("queue_depth", 0) or 0)
        max_concurrent = max(model_slots.values(), default=1)
        return {
            "models": models,
            "max_ctx": max_ctx,
            "execution_slots": max_concurrent,
            "max_concurrent": max_concurrent,
            "max_queue": max_queue,
            "model_slots": model_slots,
            "active_requests": active_requests,
            "queue_depth": queue_depth,
        }
    qs = ctx.queue_stats() if hasattr(ctx, "queue_stats") else {}
    model_id = getattr(ctx, "model_id", None)
    slots = int(
        qs.get(
            "execution_slots",
            qs.get("max_concurrent", getattr(ctx, "execution_slots", getattr(ctx, "max_concurrent", 1))),
        )
        or 1
    )
    return {
        "models": [model_id] if model_id else [],
        "max_ctx": int(getattr(ctx, "max_seq", 0) or 0),
        "execution_slots": slots,
        "max_concurrent": slots,
        "max_queue": int(qs.get("max_queue", getattr(ctx, "max_queue", 0)) or 0),
        "model_slots": {model_id: slots} if model_id else {},
        "active_requests": int(qs.get("active_requests", 0) or 0),
        "queue_depth": int(qs.get("queue_depth", 0) or 0),
    }


def _collect_observed_models(
    ctx: Union[ServerContext, MultiModelRouter],
    is_pool: bool,
    *,
    draining: bool = False,
) -> Dict[str, Dict[str, Any]]:
    ctxs = list(ctx.contexts.values()) if is_pool else [ctx]
    observed: Dict[str, Dict[str, Any]] = {}
    for c in ctxs:
        mid = str(getattr(c, "model_id", "") or "").strip()
        if not mid:
            continue
        code, snap = c.health_snapshot() if hasattr(c, "health_snapshot") else (200, {})
        ready = (200 <= int(code) < 300) and bool(snap.get("ready", True)) and not draining
        slots = int(
            snap.get(
                "execution_slots",
                snap.get("max_concurrent", getattr(c, "execution_slots", getattr(c, "max_concurrent", 1))),
            )
            or 1
        )
        max_seq = snap.get("max_seq", getattr(c, "max_seq", None))
        default_max_tokens = getattr(c, "default_max_tokens", None)
        max_output = snap.get(
            "max_output_tokens",
            min(32768, default_max_tokens) if isinstance(default_max_tokens, int) and default_max_tokens > 0 else None,
        )
        max_queue = snap.get("max_queue", getattr(c, "max_queue", None))
        kv_raw = snap.get("kv_mode", getattr(c, "kv_mode", None))
        kv_val = str(kv_raw).strip().lower() if isinstance(kv_raw, str) and kv_raw.strip() else None
        engine_state = snap.get("engine_state")
        observed[mid] = {
            "model_id": mid,
            "available": ready,
            "worker_count": 1 if ready else 0,
            "max_seq": max_seq if isinstance(max_seq, int) and max_seq > 0 else None,
            "max_output": max_output if isinstance(max_output, int) and max_output > 0 else None,
            "max_concurrent": slots,
            "execution_slots": slots,
            "total_slots": slots if ready else 0,
            "max_queue": int(max_queue) if isinstance(max_queue, int) and max_queue >= 0 else None,
            "kv": kv_val,
            "engine_state": engine_state,
            "nodes": [
                {
                    "node": "local",
                    "tier": "standalone",
                    "healthy": ready,
                    "eligible": ready,
                    "max_seq": max_seq if isinstance(max_seq, int) and max_seq > 0 else None,
                    "max_output": max_output if isinstance(max_output, int) and max_output > 0 else None,
                    "max_concurrent": slots,
                    "execution_slots": slots,
                    "max_queue": int(max_queue) if isinstance(max_queue, int) and max_queue >= 0 else None,
                    "kv": kv_val,
                    "engine_state": engine_state,
                    "engine_loaded": bool(snap.get("engine_loaded", ready)),
                }
            ],
        }
    return observed


def make_handler(
    ctx: Union[ServerContext, MultiModelRouter],
    *,
    keepalive_interval_s: Optional[float] = None,
    access_controller: Optional[AccessController] = None,
    worker_secret: str = "",
    cluster_worker: bool = False,
    node_capabilities_fn: Optional[Callable[[], Dict[str, Any]]] = None,
):
    if keepalive_interval_s is None:
        keepalive_interval_s = SSE_TOOL_KEEPALIVE_INTERVAL_S
    is_pool = isinstance(ctx, MultiModelRouter)
    expected_worker_secret = str(worker_secret or "")
    is_cluster_worker = cluster_worker or bool(expected_worker_secret)
    draining_flag = [False]

    def _get_node_capabilities() -> Dict[str, Any]:
        if node_capabilities_fn is not None:
            caps = dict(node_capabilities_fn())
            caps["draining"] = bool(caps.get("draining", False) or draining_flag[0])
            return caps
        load = _compute_live_load(ctx, is_pool)
        if is_pool:
            max_mem = max(
                (float(getattr(c, "max_memory_gib", 0.0) or 0.0) for c in ctx.contexts.values()),
                default=0.0,
            )
        else:
            max_mem = float(getattr(ctx, "max_memory_gib", 0.0) or 0.0)
        return {
            "models": load["models"],
            "max_ctx": load["max_ctx"],
            "execution_slots": load["execution_slots"],
            "max_concurrent": load["max_concurrent"],
            "max_memory_gib": max_mem,
            "max_queue": load["max_queue"],
            "model_slots": load["model_slots"],
            "active_requests": load["active_requests"],
            "queue_depth": load["queue_depth"],
            "vram_total_mib": 0.0,
            "vram_free_mib": 0.0,
            "ram_available_mib": _read_ram_available_mib(),
            "draining": bool(draining_flag[0]),
        }

    class OpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        _body_consumed: bool = False
        _MAX_DRAIN_BYTES: int = 1024 * 1024

        def _drain_request_body(self) -> None:
            drain_request_body(self, max_drain_bytes=self._MAX_DRAIN_BYTES)

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[http] {self.address_string()} - {fmt % args}\n")

        def parse_request(self) -> bool:
            return super().parse_request() and validate_request_framing(self)

        def _send_cors(self) -> None:
            send_inference_cors(self)

        def _check_worker_secret(self, *, required: bool = False) -> bool:
            if not expected_worker_secret:
                if required or is_cluster_worker:
                    self._send_error(503, "Worker secret is not configured", "server_error", "worker_secret_not_configured")
                    return False
                return True
            provided = self.headers.get("X-Zako-Worker-Secret") or ""
            if not hmac.compare_digest(provided, expected_worker_secret):
                self._send_error(
                    401,
                    "Invalid or missing X-Zako-Worker-Secret header",
                    "authentication_error",
                    "unauthorized",
                )
                return False
            return True

        def _allow_worker_route(self, path: str) -> bool:
            if not is_cluster_worker:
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
            self._send_error(404, "Use the cluster gateway for accounts and administration", "invalid_request_error", "not_found")
            return False

        def _send_json(
            self,
            code: int,
            payload: Dict[str, Any],
            extra_headers: Optional[Dict[str, str]] = None,
        ) -> bool:
            self._drain_request_body()
            actor = getattr(self, "_operator_actor", None)
            route = self.path.split("?", 1)[0]
            if actor is not None and access_controller is not None and self.command in ("POST", "PATCH", "DELETE") and (
                    route.startswith("/admin/api/") or route.startswith("/model/")):
                self._operator_actor = None
                try:
                    access_controller.record_operator_event(actor, self.command, route, code)
                except Exception as exc:
                    sys.stderr.write(f"[audit] Failed to record operator event: {type(exc).__name__}\n")
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(code)
                self._send_cors()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                if self.close_connection and not any(
                    hk.lower() == "connection" for hk in (extra_headers or {})
                ):
                    self.send_header("Connection", "close")
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return False

        def _send_error(
            self,
            status_code: int,
            message: str,
            err_type: str = "invalid_request_error",
            code: Optional[str] = None,
            extra_headers: Optional[Dict[str, str]] = None,
        ) -> bool:
            return self._send_json(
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

        def _send_access_error(self, exc: AccessControlError) -> bool:
            return send_access_error(self, exc)

        def _require_admin(self) -> Optional[AuthContext]:
            return require_admin(self, access_controller, server_label="server")

        def _require_super_admin(self) -> Optional[AuthContext]:
            return require_super_admin(self, access_controller, server_label="server")

        def _require_user(
            self, *, allow_password_change_pending: bool = False
        ) -> Optional[AuthContext]:
            return require_user(
                self,
                access_controller,
                allow_password_change_pending=allow_password_change_pending,
                server_label="server",
            )

        def _authenticate_inference(self) -> Optional[AuthContext]:
            assert access_controller is not None
            try:
                return access_controller.authenticate_request(
                    self.headers,
                    require_admin=False,
                    allow_password_change_pending=False,
                )
            except AccessControlError as exc:
                self._send_access_error(exc)
                return None

        def _read_json_object(self) -> Optional[Dict[str, Any]]:
            try:
                return read_json_body(self)
            except Exception as e:
                self._send_error(400, f"Invalid JSON body: {e}", "invalid_request_error", "invalid_json")
                return None

        @staticmethod
        def _parse_expires_at(raw: Any) -> Optional[float]:
            return parse_expires_at(raw)

        def do_OPTIONS(self) -> None:
            self._body_consumed = False
            drain_request_body(self)
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            self._operator_actor = None
            try:
                path, _, query_str = self.path.partition("?")
                if not self._allow_worker_route(path):
                    return
                if handle_management_get(
                    self,
                    access_controller,
                    path,
                    query_str,
                    observed_models_fn=lambda: _collect_observed_models(
                        ctx, is_pool, draining=draining_flag[0]
                    ),
                    system_resources_fn=collect_system_resources,
                ):
                    return
                if path == "/admin/api/system-resources":
                    if self._require_admin() is None:
                        return
                    res = collect_system_resources()
                    load = _compute_live_load(ctx, is_pool)
                    status_code, _snap = ctx.health_snapshot()
                    node_status = (
                        "draining"
                        if draining_flag[0]
                        else ("healthy" if 200 <= status_code < 300 else "unhealthy")
                    )
                    self._send_json(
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
                    status_code, snap = ctx.health_snapshot()
                    snap_out = dict(snap)
                    snap_out["system_resources"] = collect_system_resources()
                    self._send_json(status_code, snap_out)
                    return
                if path == "/v1/node/capabilities":
                    self._send_json(200, _get_node_capabilities())
                    return
                if path in ("/v1/models", "/models"):
                    if not self._check_worker_secret():
                        return
                    auth = None
                    if not is_cluster_worker and access_controller is not None and access_controller.is_auth_enabled():
                        auth = self._authenticate_inference()
                        if auth is None:
                            return
                    entries = ctx.list_models() if is_pool else [context_model(ctx)]
                    self._send_json(200, {"object":"list","data":[item for e in entries
                        if (item := public_model(e,auth)) is not None]})
                    return
                self._send_error(404, f"Not found: {path}", "invalid_request_error", "not_found")
            except AccessControlError as exc:
                self._send_access_error(exc)
            except Exception as e:
                sys.stderr.write(f"[error] GET failed: {e}\n")
                self._send_error(500, str(e), "server_error", "internal_error")

        def _apply_local_model_config(self, cfg: Dict[str, Any]) -> None:
            mid = str(cfg.get("model_id") or "").strip()
            if not mid:
                return
            pin_val = cfg.get("keep_hot")
            idle_val = cfg.get("idle_timeout_sec")
            if is_pool:
                if hasattr(ctx, "apply_model_policy"):
                    ctx.apply_model_policy(mid, pin=pin_val, idle_timeout_sec=idle_val)
            else:
                low = mid.lower()
                known = {str(getattr(ctx, "model_id", "")).strip().lower()} | {
                    str(a).strip().lower() for a in (getattr(ctx, "model_aliases", None) or [])
                }
                if low in known and hasattr(ctx, "update_lifecycle_policy"):
                    ctx.update_lifecycle_policy(pin=pin_val, idle_timeout_sec=idle_val)

        def do_PATCH(self) -> None:
            self._operator_actor = None
            self._body_consumed = False
            try:
                path = self.path.split("?", 1)[0]
                if not self._allow_worker_route(path):
                    return
                if handle_management_patch(
                    self,
                    access_controller,
                    path,
                    on_model_config_updated=self._apply_local_model_config,
                ):
                    return
                self._send_error(404, f"Not found: {path}", "invalid_request_error", "not_found")
            except AccessControlError as exc:
                self._send_access_error(exc)
            except Exception as e:
                sys.stderr.write(f"[error] PATCH failed: {e}\n")
                self._send_error(500, str(e), "server_error", "internal_error")
            finally:
                self._drain_request_body()

        def do_DELETE(self) -> None:
            self._operator_actor = None
            self._body_consumed = False
            try:
                path = self.path.split("?", 1)[0]
                if not self._allow_worker_route(path):
                    return
                if handle_management_delete(self, access_controller, path):
                    return
                self._send_error(404, f"Not found: {path}", "invalid_request_error", "not_found")
            except AccessControlError as exc:
                self._send_access_error(exc)
            except Exception as e:
                sys.stderr.write(f"[error] DELETE failed: {e}\n")
                self._send_error(500, str(e), "server_error", "internal_error")
            finally:
                self._drain_request_body()

        @staticmethod
        def _parse_max_tokens(body: Dict[str, Any], target_ctx: ServerContext) -> int:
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

        @staticmethod
        def _parse_stop_strings(body: Dict[str, Any]) -> List[str]:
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

        def do_POST(self) -> None:
            self._operator_actor = None
            self._body_consumed = False
            request_started = time.monotonic()
            try:
                self._do_post_inner(request_started)
            except AccessControlError as exc:
                self._send_access_error(exc)
            except Exception as e:
                sys.stderr.write(f"[error] POST failed: {e}\n")
                self._send_error(500, str(e), "server_error", "internal_error")
            finally:
                self._drain_request_body()

        def _read_optional_ctrl_body(self) -> Dict[str, Any]:
            ctrl: Dict[str, Any] = {}
            raw_clen = self.headers.get("Content-Length")
            if raw_clen:
                try:
                    clen = int(raw_clen)
                    if clen > 0:
                        raw = self.rfile.read(clen)
                        self._body_consumed = True
                        if len(raw) < clen:
                            self.close_connection = True
                        parsed = json.loads(raw.decode("utf-8"))
                        if isinstance(parsed, dict):
                            ctrl.update(parsed)
                except Exception:
                    pass
            if "?" in self.path:
                from urllib.parse import parse_qs
                qs = parse_qs(self.path.split("?", 1)[1])
                if "model" not in ctrl and qs.get("model"):
                    ctrl["model"] = qs["model"][0]
                if "force" not in ctrl and qs.get("force"):
                    ctrl["force"] = qs["force"][0].strip().lower() in ("1", "true", "yes")
            return ctrl

        def _do_post_inner(self, request_started: Optional[float] = None) -> None:
            path = self.path.split("?", 1)[0]
            if not self._allow_worker_route(path):
                return
            if handle_management_post(
                self,
                access_controller,
                path,
                server_label="server",
                on_model_config_updated=self._apply_local_model_config,
            ):
                return
            if path in ("/v1/context/inspect", "/context/inspect"):
                ctrl = self._read_optional_ctrl_body()
                if is_pool:
                    try:
                        rctx = ctx.resolve(ctrl.get("model"))
                    except KeyError as e:
                        self._send_error(404, str(e), "invalid_request_error", "model_not_found")
                        return
                else:
                    rctx = ctx
                raw_msgs = ctrl.get("messages")
                messages = [m for m in raw_msgs if isinstance(m, dict)] if isinstance(raw_msgs, list) else []
                draft = ctrl.get("draft") if isinstance(ctrl.get("draft"), str) else ""
                try:
                    eff_max_out = self._parse_max_tokens(ctrl, rctx)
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
                self._send_json(200, {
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
            if path in ("/v1/engine/unload", "/engine/unload"):
                if is_cluster_worker and not self._check_worker_secret(required=True):
                    return
                ctrl = self._read_optional_ctrl_body()
                if is_pool:
                    try:
                        rctx = ctx.resolve(ctrl.get("model"))
                    except KeyError as e:
                        self._send_error(404, str(e), "invalid_request_error", "model_not_found")
                        return
                else:
                    rctx = ctx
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
                    if is_pool:
                        err_payload["model"] = rctx.model_id
                    self._send_json(409, err_payload)
                    return
                ok_payload: Dict[str, Any] = {
                    "status": status_msg,
                    "engine_state": lc["engine_state"],
                    "engine_loaded": lc["engine_loaded"],
                    "active_requests": lc["active_requests"],
                    "load_count": lc["load_count"],
                    "unload_count": lc["unload_count"],
                }
                if is_pool:
                    ok_payload["model"] = rctx.model_id
                self._send_json(200, ok_payload)
                return

            if path in ("/v1/engine/load", "/engine/load"):
                if is_cluster_worker and not self._check_worker_secret(required=True):
                    return
                ctrl = self._read_optional_ctrl_body()
                if is_pool:
                    try:
                        rctx = ctx.resolve(ctrl.get("model"))
                    except KeyError as e:
                        self._send_error(404, str(e), "invalid_request_error", "model_not_found")
                        return
                else:
                    rctx = ctx
                try:
                    rctx.ensure_engine_loaded()
                except ServiceUnavailableError as e:
                    self._send_error(503, str(e), "server_error", "service_unavailable", extra_headers={"Retry-After": "1"})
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
                if is_pool:
                    load_payload["model"] = rctx.model_id
                self._send_json(200, load_payload)
                return

            if path == "/internal/engine/policy":
                if is_cluster_worker:
                    if not self._check_worker_secret(required=True):
                        return
                elif access_controller is not None and access_controller.is_auth_enabled():
                    if self._require_admin() is None:
                        return
                ctrl = self._read_optional_ctrl_body()
                req_model = ctrl.get("model") or ctrl.get("model_id")
                if is_pool:
                    try:
                        rctx = ctx.resolve(req_model)
                    except KeyError as e:
                        self._send_error(404, str(e), "invalid_request_error", "model_not_found")
                        return
                else:
                    if req_model:
                        req_low = str(req_model).strip().lower()
                        known = {str(ctx.model_id).strip().lower()} | {
                            str(a).strip().lower() for a in (getattr(ctx, "model_aliases", None) or [])
                        }
                        if req_low not in known:
                            self._send_error(
                                404,
                                f"Unknown model '{req_model}'",
                                "invalid_request_error",
                                "model_not_found",
                            )
                            return
                    rctx = ctx
                raw_pin = ctrl["pin"] if "pin" in ctrl else (ctrl["keep_hot"] if "keep_hot" in ctrl else None)
                raw_idle = ctrl.get("idle_timeout_sec")
                if raw_idle is not None:
                    try:
                        raw_idle = max(0.0, float(raw_idle))
                    except (TypeError, ValueError):
                        self._send_error(400, "`idle_timeout_sec` must be a number", "invalid_request_error", "invalid_request")
                        return
                lc = rctx.update_lifecycle_policy(pin=raw_pin, idle_timeout_sec=raw_idle)
                self._send_json(200, {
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

            if path == "/internal/drain":
                if not self._check_worker_secret(required=True):
                    return
                body = self._read_json_object() or {}
                draining_val = body.get("draining", True) if isinstance(body, dict) else True
                draining_flag[0] = bool(draining_val)
                active = _compute_live_load(ctx, is_pool)["active_requests"]
                self._send_json(200, {"draining": draining_flag[0], "active_requests": active})
                return

            is_chat = path in ("/v1/chat/completions", "/chat/completions")
            is_text = path in ("/v1/completions", "/completions")
            if not is_chat and not is_text:
                self._send_error(404, f"Not found: {path}", "invalid_request_error", "not_found")
                return

            if not self._check_worker_secret():
                return

            auth_ctx: Optional[AuthContext] = None
            if not is_cluster_worker and access_controller is not None and access_controller.is_auth_enabled():
                auth_ctx = self._authenticate_inference()
                if auth_ctx is None:
                    return

            body = self._read_json_object()
            if body is None:
                return

            if is_pool:
                try:
                    rctx = ctx.resolve(body.get("model"))
                except KeyError as e:
                    self._send_error(404, str(e), "invalid_request_error", "model_not_found")
                    return
            else:
                rctx = ctx

            model_name = body.get("model") or rctx.model_id
            stream = bool(body.get("stream", False))
            stream_opts = body.get("stream_options")
            if stream_opts is not None and not isinstance(stream_opts, dict):
                self._send_error(400, "`stream_options` must be an object", "invalid_request_error", "invalid_request")
                return
            include_usage = bool((stream_opts or {}).get("include_usage", False))
            include_zako_metrics = bool((stream_opts or {}).get("include_zako_metrics", False))

            try:
                max_tokens = self._parse_max_tokens(body, rctx)
            except ValueError as e:
                self._send_error(400, str(e), "invalid_request_error", "invalid_max_tokens")
                return

            try:
                stop_strings = self._parse_stop_strings(body)
            except ValueError as e:
                self._send_error(400, str(e), "invalid_request_error", "invalid_stop")
                return

            try:
                parse_response_format(body)
            except ValueError as e:
                self._send_error(400, str(e), "invalid_request_error", "invalid_response_format")
                return

            created = int(time.time())

            if is_text:
                try:
                    req_sampling = rctx.resolve_sampling(body, is_thinking=False)
                except Exception as e:
                    self._send_error(400, f"Invalid sampling parameter: {e}", "invalid_request_error", "invalid_sampling")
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
                    self._send_error(400, str(e), "invalid_request_error", "invalid_prompt")
                    return

                prompt_tok_count = len(prompt_ids)
                try:
                    eff_max_tokens = rctx.validate_prompt_bounds(prompt_tok_count, max_tokens)
                except ValueError as e:
                    self._send_error(400, str(e), "invalid_request_error", "context_length_exceeded")
                    return

                lease: Optional[RequestLease] = None
                if auth_ctx is not None:
                    assert access_controller is not None
                    try:
                        lease = access_controller.check_and_acquire(
                            auth_ctx,
                            model=model_name,
                            prompt_tokens_est=prompt_tok_count,
                            requested_max_tokens=max_tokens,
                        )
                    except AccessControlError as exc:
                        self._send_access_error(exc)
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
                        self._send_error(429, str(e), "rate_limit_error", "server_overloaded", extra_headers={"Retry-After": "1"})
                        return
                    except ServiceUnavailableError as e:
                        self._send_error(503, str(e), "server_error", "service_unavailable", extra_headers={"Retry-After": "1"})
                        return

                    req_id = f"cmpl-{uuid.uuid4().hex[:24]}"
                    reported_prompt_tokens = prompt_tok_count
                    if stream:
                        reported_comp_tokens = self._handle_text_stream(
                            req_id, created, model_name, prompt_ids, prompt_tok_count,
                            eff_max_tokens, stop_strings, include_usage, prompt_text if echo else "",
                            req_sampling, rctx,
                        )
                    else:
                        reported_comp_tokens = self._handle_text_non_stream(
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
                self._send_error(
                    400,
                    "`messages` must be a non-empty list of message objects",
                    "invalid_request_error",
                    "invalid_messages",
                )
                return

            tools = body.get("tools")

            try:
                prompt_ids, starts_in_think = rctx.encode_chat(messages, tools, body)
            except Exception as e:
                self._send_error(400, f"Chat template encoding failed: {e}", "invalid_request_error", "invalid_messages")
                return

            try:
                req_sampling = rctx.resolve_sampling(body, is_thinking=starts_in_think)
            except Exception as e:
                self._send_error(400, f"Invalid sampling parameter: {e}", "invalid_request_error", "invalid_sampling")
                return

            prompt_tok_count = len(prompt_ids)
            try:
                eff_max_tokens = rctx.validate_prompt_bounds(prompt_tok_count, max_tokens)
            except ValueError as e:
                self._send_error(400, str(e), "invalid_request_error", "context_length_exceeded")
                return

            lease = None
            if auth_ctx is not None:
                assert access_controller is not None
                try:
                    lease = access_controller.check_and_acquire(
                        auth_ctx,
                        model=model_name,
                        prompt_tokens_est=prompt_tok_count,
                        requested_max_tokens=max_tokens,
                    )
                except AccessControlError as exc:
                    self._send_access_error(exc)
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
                    self._send_error(429, str(e), "rate_limit_error", "server_overloaded", extra_headers={"Retry-After": "1"})
                    return
                except ServiceUnavailableError as e:
                    self._send_error(503, str(e), "server_error", "service_unavailable", extra_headers={"Retry-After": "1"})
                    return

                req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
                reported_prompt_tokens = prompt_tok_count
                if stream:
                    reported_comp_tokens = self._handle_stream(
                        req_id, created, model_name, prompt_ids, prompt_tok_count,
                        eff_max_tokens, starts_in_think, tools, stop_strings, include_usage,
                        req_sampling, rctx,
                        include_zako_metrics=include_zako_metrics, request_started=request_started,
                    )
                else:
                    reported_comp_tokens = self._handle_non_stream(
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

        def _handle_text_stream(
            self,
            req_id: str,
            created: int,
            model_name: str,
            prompt_ids: List[int],
            prompt_tok_count: int,
            max_tokens: int,
            stop_strings: List[str],
            include_usage: bool,
            echo_prefix: str,
            req_sampling: Dict[str, Any],
            rctx: ServerContext,
        ) -> int:
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            client_alive = True
            if echo_prefix:
                client_alive = self._send_sse({
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "text": echo_prefix, "logprobs": None, "finish_reason": None}],
                })
                if not client_alive:
                    rctx.record_cancelled()
                    return 0

            dec = IncrementalDecoder(rctx.tokenizer)
            stop_flt = _StopStringFilter(stop_strings)
            hit_eos_token = False
            emitted_tok_count = 0
            stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0}

            cancel_ev = threading.Event()
            try:
                with ClientDisconnectMonitor(getattr(self, "connection", None), cancel_ev):
                    for ev_type, payload in rctx.worker.stream_tokens(prompt_ids, max_tokens, rctx.stop_ids, cancel_event=cancel_ev, sampling=req_sampling):
                        if ev_type == "done":
                            stats = payload
                            if cancel_ev.is_set() and not stop_flt.triggered:
                                client_alive = False
                            break
                        emitted_tok_count += len(payload)
                        if cancel_ev.is_set() and not stop_flt.triggered:
                            client_alive = False
                        if not client_alive or stop_flt.triggered:
                            cancel_ev.set()
                            break
                        for tid in payload:
                            if cancel_ev.is_set() and not stop_flt.triggered:
                                client_alive = False
                            if stop_flt.triggered or not client_alive:
                                break
                            if tid in rctx.stop_ids:
                                hit_eos_token = True
                                continue
                            piece = dec.push(tid)
                            if not piece:
                                continue
                            out_piece = stop_flt.push(piece)
                            if out_piece and client_alive:
                                client_alive = self._send_sse({
                                    "id": req_id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [{"index": 0, "text": out_piece, "logprobs": None, "finish_reason": None}],
                                })
                            if stop_flt.triggered or not client_alive or cancel_ev.is_set():
                                if cancel_ev.is_set() and not stop_flt.triggered:
                                    client_alive = False
                                break
                        if cancel_ev.is_set() and not stop_flt.triggered:
                            client_alive = False
                        if not client_alive or stop_flt.triggered:
                            cancel_ev.set()
                            break
                if cancel_ev.is_set() and not stop_flt.triggered:
                    client_alive = False
            except Exception as e:
                if client_alive:
                    err_code = "context_length_exceeded" if "context" in str(e).lower() or "overflow" in str(e).lower() else "server_error"
                    self._send_sse({"error": {"message": str(e), "type": "server_error", "param": None, "code": err_code}})
                return emitted_tok_count

            if client_alive and not stop_flt.triggered:
                rem = dec.flush()
                tail = (stop_flt.push(rem) if rem else "") + stop_flt.flush()
                if tail:
                    client_alive = self._send_sse({
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "text": tail, "logprobs": None, "finish_reason": None}],
                    })

            comp_tokens = stats.get("completion_tokens", 0) or emitted_tok_count
            cached_tokens = rctx.record_prefix_cache(prompt_ids, stats) if (client_alive or stats) else 0
            finish_reason = "stop" if (hit_eos_token or stop_flt.triggered or comp_tokens < max_tokens) else "length"
            if client_alive:
                final_chunk: Dict[str, Any] = {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "text": "", "logprobs": None, "finish_reason": finish_reason}],
                }
                client_alive = self._send_sse(final_chunk)
            if client_alive and include_usage:
                client_alive = self._send_sse({
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [],
                    "usage": build_usage_payload(prompt_tok_count, comp_tokens, cached_tokens),
                })
            if client_alive:
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    client_alive = False
            if not client_alive:
                rctx.record_cancelled()
            return int(comp_tokens)

        def _handle_text_non_stream(
            self,
            req_id: str,
            created: int,
            model_name: str,
            prompt_ids: List[int],
            prompt_tok_count: int,
            max_tokens: int,
            stop_strings: List[str],
            echo_prefix: str,
            req_sampling: Dict[str, Any],
            rctx: ServerContext,
        ) -> int:
            out_ids: List[int] = []
            hit_eos_token = False
            emitted_tok_count = 0
            stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0}

            try:
                for ev_type, payload in rctx.worker.stream_tokens(prompt_ids, max_tokens, rctx.stop_ids, sampling=req_sampling):
                    if ev_type == "done":
                        stats = payload
                        break
                    emitted_tok_count += len(payload)
                    for tid in payload:
                        if tid in rctx.stop_ids:
                            hit_eos_token = True
                            continue
                        out_ids.append(tid)
            except ValueError as e:
                err_code = "context_length_exceeded" if "context" in str(e).lower() or "overflow" in str(e).lower() else "invalid_request"
                self._send_error(400, str(e), "invalid_request_error", err_code)
                return 0
            except Exception as e:
                self._send_error(500, str(e), "server_error", "internal_error")
                return 0

            text = rctx.tokenizer.decode(out_ids, skip_special_tokens=False) if out_ids else ""
            hit_stop_string = False
            earliest_idx: Optional[int] = None
            for ss in stop_strings:
                idx = text.find(ss)
                if idx != -1 and (earliest_idx is None or idx < earliest_idx):
                    earliest_idx = idx
            if earliest_idx is not None:
                text = text[:earliest_idx]
                hit_stop_string = True

            comp_tokens = stats.get("completion_tokens", 0) or emitted_tok_count
            cached_tokens = rctx.record_prefix_cache(prompt_ids, stats)
            finish_reason = "stop" if (hit_eos_token or hit_stop_string or comp_tokens < max_tokens) else "length"

            self._send_json(200, {
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "text": echo_prefix + text,
                    "logprobs": None,
                    "finish_reason": finish_reason,
                }],
                "usage": build_usage_payload(prompt_tok_count, comp_tokens, cached_tokens),
                "timings": {
                    "prefill_tokens_per_second": stats.get("prefill_tps", 0.0),
                    "decode_tokens_per_second": stats.get("decode_tps", 0.0),
                },
            })
            return int(comp_tokens)

        def _send_sse(self, obj: Dict[str, Any]) -> bool:
            chunk = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
            try:
                self.wfile.write(chunk)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return False

        def _send_sse_comment(self, comment: str = "keepalive") -> bool:
            chunk = f": {comment}\n\n".encode("utf-8")
            try:
                self.wfile.write(chunk)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return False

        def _handle_stream(
            self,
            req_id: str,
            created: int,
            model_name: str,
            prompt_ids: List[int],
            prompt_tok_count: int,
            max_tokens: int,
            starts_in_think: bool,
            tools: Optional[List[Dict[str, Any]]],
            stop_strings: List[str],
            include_usage: bool,
            req_sampling: Dict[str, Any],
            rctx: ServerContext,
            include_zako_metrics: bool = False,
            request_started: Optional[float] = None,
        ) -> int:
            started = request_started if request_started is not None else time.monotonic()
            first_token_ms: Optional[float] = None
            done_reported = False
            last_metrics_write = 0.0
            try:
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                rctx.record_cancelled()
                return 0
            self.close_connection = True

            # Initial role chunk
            client_alive = self._send_sse({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                **({"zako_metrics": {
                    "phase": "prefill",
                    "context_window": rctx.max_seq,
                    "prompt_tokens": prompt_tok_count,
                    "context_used": prompt_tok_count,
                    "max_output_tokens": max_tokens,
                }} if include_zako_metrics else {}),
            })
            if not client_alive:
                rctx.record_cancelled()
                return 0

            in_think = starts_in_think
            in_tool = False
            gemma_think_hdr_buf: Optional[str] = None
            just_left_think = False
            think_dec = IncrementalDecoder(rctx.tokenizer)
            content_dec = IncrementalDecoder(rctx.tokenizer)
            tool_dec = IncrementalDecoder(rctx.tokenizer)
            stop_flt = _StopStringFilter(stop_strings)
            tool_parser: Optional[StreamingToolCallParser] = None
            tool_calls_out: List[Dict[str, Any]] = []
            hit_eos_token = False
            emitted_tok_count = 0
            stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0}
            last_sse_write = time.monotonic()

            def emit_delta(delta: Dict[str, Any]) -> None:
                nonlocal client_alive, last_sse_write
                if not client_alive or not delta:
                    return
                client_alive = self._send_sse({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                })
                if client_alive:
                    last_sse_write = time.monotonic()

            cancel_ev = threading.Event()
            try:
                with ClientDisconnectMonitor(getattr(self, "connection", None), cancel_ev):
                    for ev_type, payload in rctx.worker.stream_tokens(prompt_ids, max_tokens, rctx.stop_ids, cancel_event=cancel_ev, sampling=req_sampling):
                        if ev_type == "done":
                            stats = payload
                            done_reported = True
                            if cancel_ev.is_set() and not stop_flt.triggered:
                                client_alive = False
                            break
                        if payload and first_token_ms is None:
                            first_token_ms = (time.monotonic() - started) * 1000.0
                        emitted_tok_count += len(payload)
                        # Token counts are exact worker emissions; engine throughput is
                        # only available on DONE. Throttle metadata to avoid SSE overhead.
                        now = time.monotonic()
                        if include_zako_metrics and client_alive and payload and now - last_metrics_write >= 0.75:
                            client_alive = self._send_sse({
                                "id": req_id, "object": "chat.completion.chunk",
                                "created": created, "model": model_name, "choices": [],
                                "zako_metrics": {
                                    "phase": "generating",
                                    "context_window": rctx.max_seq,
                                    "prompt_tokens": prompt_tok_count,
                                    "output_tokens": emitted_tok_count,
                                    "context_used": prompt_tok_count + emitted_tok_count,
                                    "ttft_ms": round(first_token_ms, 1) if first_token_ms is not None else None,
                                },
                            })
                            last_metrics_write = now
                        if cancel_ev.is_set() and not stop_flt.triggered:
                            client_alive = False
                        if not client_alive or stop_flt.triggered:
                            cancel_ev.set()
                            break
                        for tid in payload:
                            if cancel_ev.is_set() and not stop_flt.triggered:
                                client_alive = False
                            if not client_alive or stop_flt.triggered:
                                break
                            if tid in rctx.stop_ids:
                                hit_eos_token = True
                                continue
                            if in_tool:
                                if tid == rctx.id_tc_end:
                                    rem = tool_dec.flush()
                                    if rem and tool_parser is not None:
                                        for d in tool_parser.feed(rem):
                                            emit_delta(d)
                                    if tool_parser is not None:
                                        final_deltas, parsed = tool_parser.finish()
                                        for d in final_deltas:
                                            emit_delta(d)
                                        if parsed:
                                            tool_calls_out.append(parsed)
                                    tool_parser = None
                                    tool_dec.reset()
                                    in_tool = False
                                else:
                                    piece = tool_dec.push(tid)
                                    if piece and tool_parser is not None:
                                        for d in tool_parser.feed(piece):
                                            emit_delta(d)
                                    if client_alive and (time.monotonic() - last_sse_write) >= keepalive_interval_s:
                                        client_alive = self._send_sse_comment("keepalive")
                                        if client_alive:
                                            last_sse_write = time.monotonic()
                                continue

                            if tid == rctx.id_think_start:
                                in_think = True
                                gemma_think_hdr_buf = "" if rctx._is_gemma4 else None
                                continue
                            if tid == rctx.id_think_end and in_think:
                                rem = think_dec.flush()
                                if gemma_think_hdr_buf is not None:
                                    rem = gemma_think_hdr_buf + (rem or "")
                                    gemma_think_hdr_buf = None
                                    if rem.startswith("thought\r\n"):
                                        rem = rem[9:]
                                    elif rem.startswith("thought\n"):
                                        rem = rem[8:]
                                    elif rem == "thought":
                                        rem = ""
                                if rem:
                                    emit_delta({"reasoning_content": rem})
                                think_dec.reset()
                                in_think = False
                                just_left_think = True
                                continue
                            if tid == rctx.id_tc_start:
                                rem = content_dec.flush()
                                if rem:
                                    out_rem = stop_flt.push(rem)
                                    if out_rem:
                                        emit_delta({"content": out_rem})
                                tail = stop_flt.flush()
                                if tail:
                                    emit_delta({"content": tail})
                                content_dec.reset()
                                in_tool = True
                                tool_dec.reset()
                                tool_parser = StreamingToolCallParser(index=len(tool_calls_out), tools=tools)
                                continue

                            if in_think:
                                piece = think_dec.push(tid)
                                if piece:
                                    if gemma_think_hdr_buf is not None:
                                        gemma_think_hdr_buf += piece
                                        if "\n" in gemma_think_hdr_buf or len(gemma_think_hdr_buf) >= 16:
                                            buf = gemma_think_hdr_buf
                                            gemma_think_hdr_buf = None
                                            if buf.startswith("thought\r\n"):
                                                buf = buf[9:]
                                            elif buf.startswith("thought\n"):
                                                buf = buf[8:]
                                            if buf:
                                                emit_delta({"reasoning_content": buf})
                                    else:
                                        emit_delta({"reasoning_content": piece})
                            else:
                                piece = content_dec.push(tid)
                                if just_left_think and piece:
                                    piece = piece.lstrip("\n")
                                    if piece:
                                        just_left_think = False
                                if piece:
                                    out_piece = stop_flt.push(piece)
                                    if out_piece:
                                        emit_delta({"content": out_piece})
                        if cancel_ev.is_set() and not stop_flt.triggered:
                            client_alive = False
                        if not client_alive or stop_flt.triggered:
                            cancel_ev.set()
                            break
                if cancel_ev.is_set() and not stop_flt.triggered:
                    client_alive = False

                # Flush decoders & unclosed tool call if client is still connected
                if client_alive:
                    if in_think:
                        rem = think_dec.flush()
                        if gemma_think_hdr_buf is not None:
                            rem = gemma_think_hdr_buf + (rem or "")
                            gemma_think_hdr_buf = None
                            if rem.startswith("thought\r\n"):
                                rem = rem[9:]
                            elif rem.startswith("thought\n"):
                                rem = rem[8:]
                            elif rem == "thought":
                                rem = ""
                        if rem:
                            emit_delta({"reasoning_content": rem})
                    elif in_tool and tool_parser is not None:
                        rem = tool_dec.flush()
                        if rem:
                            for d in tool_parser.feed(rem):
                                emit_delta(d)
                        final_deltas, parsed = tool_parser.finish()
                        for d in final_deltas:
                            emit_delta(d)
                        if parsed:
                            tool_calls_out.append(parsed)
                        tool_parser = None
                        tool_dec.reset()
                    elif not stop_flt.triggered:
                        rem = content_dec.flush()
                        tail = (stop_flt.push(rem) if rem else "") + stop_flt.flush()
                        if tail:
                            emit_delta({"content": tail})

                comp_tokens = stats.get("completion_tokens", 0) or emitted_tok_count
                if tool_calls_out:
                    finish_reason = "tool_calls"
                elif hit_eos_token or stop_flt.triggered or comp_tokens < max_tokens:
                    finish_reason = "stop"
                else:
                    finish_reason = "length"

                if client_alive:
                    final_chunk: Dict[str, Any] = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    }
                    client_alive = self._send_sse(final_chunk)
                cached_tokens = rctx.record_prefix_cache(prompt_ids, stats) if (client_alive or stats) else 0
                if client_alive and (include_usage or include_zako_metrics):
                    metrics = {}
                    if include_zako_metrics:
                        metrics = {"zako_metrics": build_chat_metrics(
                            stats, prompt_tok_count, comp_tokens, cached_tokens,
                            rctx.max_seq, max_tokens, first_token_ms,
                            (time.monotonic() - started) * 1000.0, done_reported,
                            rctx.prefix_cache.enabled,
                        )}
                    client_alive = self._send_sse({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [],
                        **({"usage": build_usage_payload(prompt_tok_count, comp_tokens, cached_tokens)} if include_usage else {}),
                        **metrics,
                    })
                if client_alive:
                    try:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        client_alive = False
                if not client_alive:
                    rctx.record_cancelled()

                sys.stderr.write(
                    f"[gen] stream prompt={prompt_tok_count} comp={comp_tokens} "
                    f"prefill={stats.get('prefill_tps', 0):.0f} tok/s decode={stats.get('decode_tps', 0):.1f} tok/s "
                    f"accept={stats.get('avg_accept', 1.0):.2f}x finish={finish_reason} "
                    f"client_alive={client_alive}\n"
                )
                return int(comp_tokens)
            except Exception as e:
                sys.stderr.write(f"[error] stream failed: {e}\n")
                if client_alive:
                    err_code = "context_length_exceeded" if "context" in str(e).lower() or "overflow" in str(e).lower() else "server_error"
                    self._send_sse({"error": {"message": str(e), "type": "server_error", "param": None, "code": err_code}})
                return int(emitted_tok_count)

        def _handle_non_stream(
            self,
            req_id: str,
            created: int,
            model_name: str,
            prompt_ids: List[int],
            prompt_tok_count: int,
            max_tokens: int,
            starts_in_think: bool,
            tools: Optional[List[Dict[str, Any]]],
            stop_strings: List[str],
            req_sampling: Dict[str, Any],
            rctx: ServerContext,
        ) -> int:
            in_think = starts_in_think
            in_tool = False
            saw_think_end = False
            think_ids: List[int] = []
            content_ids: List[int] = []
            tool_blocks: List[List[int]] = []
            cur_tool: List[int] = []
            hit_eos_token = False
            emitted_tok_count = 0
            stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0}

            try:
                for ev_type, payload in rctx.worker.stream_tokens(prompt_ids, max_tokens, rctx.stop_ids, sampling=req_sampling):
                    if ev_type == "done":
                        stats = payload
                        break
                    emitted_tok_count += len(payload)
                    for tid in payload:
                        if tid in rctx.stop_ids:
                            hit_eos_token = True
                            continue
                        if in_tool:
                            if tid == rctx.id_tc_end:
                                tool_blocks.append(list(cur_tool))
                                cur_tool.clear()
                                in_tool = False
                            else:
                                cur_tool.append(tid)
                            continue
                        if tid == rctx.id_think_start:
                            in_think = True
                            continue
                        if tid == rctx.id_think_end and in_think:
                            in_think = False
                            saw_think_end = True
                            continue
                        if tid == rctx.id_tc_start:
                            in_tool = True
                            cur_tool.clear()
                            continue
                        if in_think:
                            think_ids.append(tid)
                        else:
                            content_ids.append(tid)
            except ValueError as e:
                err_code = "context_length_exceeded" if "context" in str(e).lower() or "overflow" in str(e).lower() else "invalid_request"
                self._send_error(400, str(e), "invalid_request_error", err_code)
                return 0
            except Exception as e:
                self._send_error(500, str(e), "server_error", "internal_error")
                return 0

            if cur_tool:
                tool_blocks.append(cur_tool)

            if think_ids:
                reasoning_raw = rctx.tokenizer.decode(think_ids, skip_special_tokens=False)
                if rctx._is_gemma4:
                    if reasoning_raw.startswith("thought\r\n"):
                        reasoning_raw = reasoning_raw[9:]
                    elif reasoning_raw.startswith("thought\n"):
                        reasoning_raw = reasoning_raw[8:]
                    elif reasoning_raw == "thought":
                        reasoning_raw = ""
                reasoning_text = reasoning_raw.strip()
            else:
                reasoning_text = ""
            content_text = rctx.tokenizer.decode(content_ids, skip_special_tokens=False) if content_ids else ""
            if reasoning_text or saw_think_end:
                content_text = content_text.lstrip("\n")

            hit_stop_string = False
            earliest_idx: Optional[int] = None
            for ss in stop_strings:
                idx = content_text.find(ss)
                if idx != -1 and (earliest_idx is None or idx < earliest_idx):
                    earliest_idx = idx
            if earliest_idx is not None:
                content_text = content_text[:earliest_idx]
                hit_stop_string = True

            tool_calls = []
            for blk in tool_blocks:
                parsed = parse_qwen4_tool_call(rctx.tokenizer.decode(blk, skip_special_tokens=False), tools)
                if parsed:
                    tool_calls.append(parsed)

            comp_tokens = stats.get("completion_tokens", 0) or emitted_tok_count
            if tool_calls:
                finish_reason = "tool_calls"
            elif hit_eos_token or hit_stop_string or comp_tokens < max_tokens:
                finish_reason = "stop"
            else:
                finish_reason = "length"

            msg: Dict[str, Any] = {
                "role": "assistant",
                "content": content_text if (content_text or not tool_calls) else None,
            }
            if reasoning_text:
                msg["reasoning_content"] = reasoning_text
            if tool_calls:
                msg["tool_calls"] = tool_calls

            cached_tokens = rctx.record_prefix_cache(prompt_ids, stats)
            resp = {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": build_usage_payload(prompt_tok_count, comp_tokens, cached_tokens),
                "timings": {
                    "prefill_tokens_per_second": stats.get("prefill_tps", 0.0),
                    "decode_tokens_per_second": stats.get("decode_tps", 0.0),
                    "spec_avg_accept": stats.get("avg_accept", 1.0),
                },
            }
            self._send_json(200, resp)
            sys.stderr.write(
                f"[gen] sync prompt={prompt_tok_count} comp={comp_tokens} "
                f"prefill={stats.get('prefill_tps', 0):.0f} tok/s decode={stats.get('decode_tps', 0):.1f} tok/s "
                f"accept={stats.get('avg_accept', 1.0):.2f}x finish={finish_reason}\n"
            )
            return int(comp_tokens)

    return OpenAIHandler
