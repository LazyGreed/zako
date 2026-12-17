"""Tier-A/B decoupled heterogeneous cluster router (zako-gateway) for Zako.

Routes OpenAI-compatible inference traffic across heterogeneous backend nodes
(e.g. fast low-latency GPU tier vs. high-capacity long-context tier) with:
- Tier-A context-length & saturation routing
- Tier-B prefix-sticky Highest Random Weight (HRW) rendezvous hashing for CoW KV reuse
- Automatic pre-response failover and background health/model probing
- Full AccessController RBAC, quota enforcement, and Admin API integration

Core entrypoint preserving all public symbols while delegating cluster state,
HTTP route dispatch, and inference proxying to `gateway_cluster`, `gateway_routes`,
and `gateway_proxy`.
"""
from __future__ import annotations

import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib
import json
import sys
from typing import Any, Dict, Optional

from .access_control import AccessControlError, AccessController, AuthContext
from .gateway_cluster import (
    BackendNode,
    ClusterRouter,
    ClusterSaturatedError,
    NodeCooldownTracker,
    RoutingDecisionLog,
    RoutingGroupRegistry,
    StickySessionStore,
    _CODE_SYMBOL_CHARS,
    _EDITABLE_NODE_FIELDS,
    _FALSY_STR,
    _TRUTHY_STR,
    _VALID_TIERS,
    _estimate_text_tokens,
    _extract_message_text,
    _node_from_json,
    _open_http_connection,
    _parse_bool_str,
    _validate_node_updates,
    estimate_prompt_tokens,
    extract_prefix_key,
    parse_node_spec,
)
from .gateway_proxy import (
    authenticate_inference,
    enforce_key_policy,
    extract_usage_from_obj as _extract_usage_from_obj,
    handle_inference_proxy,
)
from .gateway_routes import (
    collect_cluster_system_resources,
    dispatch_delete,
    dispatch_get,
    dispatch_patch,
    dispatch_post,
    dispatch_put,
    handle_cluster_node_update,
    handle_list_models,
)
from .http_transport import (
    drain_request_body,
    read_json_body,
    send_inference_cors,
    validate_request_framing,
)
from .operator_api import (
    parse_expires_at,
    require_admin,
    require_super_admin,
    require_user,
    send_access_error,
)

_SERVING_PKG = __package__ or "zako_serving"
_key_policies = importlib.import_module(".key_policies", _SERVING_PKG)
KeyPolicyEnforcer = _key_policies.KeyPolicyEnforcer

__all__ = [
    "BackendNode",
    "ClusterSaturatedError",
    "parse_node_spec",
    "extract_prefix_key",
    "estimate_prompt_tokens",
    "ClusterRouter",
    "ZakoGatewayServer",
    "make_gateway_handler",
    "create_gateway_server",
]


class ZakoGatewayServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128


class _GatewayHandlerBase(BaseHTTPRequestHandler):
    """Shared HTTP transport, auth helpers, and verb dispatch for GatewayHandler."""

    protocol_version = "HTTP/1.1"
    _body_consumed: bool = False
    _MAX_DRAIN_BYTES: int = 1024 * 1024
    _router: ClusterRouter
    _access_controller: Optional[AccessController] = None
    _upstream_timeout_s: float = 300.0
    _effective_worker_secret: str = ""
    key_policy_enforcer: Any = None

    def _drain_request_body(self) -> None:
        drain_request_body(self, max_drain_bytes=self._MAX_DRAIN_BYTES)

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[gateway] {self.address_string()} - {fmt % args}\n")

    def parse_request(self) -> bool:
        return super().parse_request() and validate_request_framing(self)

    def _send_cors(self) -> None:
        send_inference_cors(self)

    def _send_json(
        self,
        code: int,
        payload: Dict[str, Any],
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> bool:
        self._drain_request_body()
        actor = getattr(self, "_operator_actor", None)
        route = self.path.split("?", 1)[0]
        ac = self._access_controller
        if (
            actor is not None
            and ac is not None
            and self.command in ("POST", "PUT", "PATCH", "DELETE")
            and (route.startswith("/admin/api/") or route.startswith("/model/"))
        ):
            self._operator_actor = None
            try:
                ac.record_operator_event(actor, self.command, route, code)
            except Exception as exc:
                sys.stderr.write(
                    f"[audit] Failed to record operator event: {type(exc).__name__}\n"
                )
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

    def _require_worker_secret(self) -> bool:
        secret = self._effective_worker_secret
        if not secret:
            self._send_error(
                503,
                "Worker registration secret (ZAKO_WORKER_SECRET) is not configured on this gateway",
                "server_error",
                "worker_secret_not_configured",
            )
            return False
        provided = self.headers.get("X-Zako-Worker-Secret") or ""
        if not provided or not hmac.compare_digest(provided, secret):
            self._send_error(
                401,
                "Invalid or missing X-Zako-Worker-Secret header",
                "authentication_error",
                "invalid_worker_secret",
            )
            return False
        return True

    def _require_admin(self) -> Optional[AuthContext]:
        return require_admin(self, self._access_controller, server_label="gateway")

    def _require_super_admin(self) -> Optional[AuthContext]:
        return require_super_admin(self, self._access_controller, server_label="gateway")

    def _require_user(
        self, *, allow_password_change_pending: bool = False
    ) -> Optional[AuthContext]:
        return require_user(
            self,
            self._access_controller,
            allow_password_change_pending=allow_password_change_pending,
            server_label="gateway",
        )

    def _authenticate_inference(self, query_str: str = "") -> Optional[AuthContext]:
        assert self._access_controller is not None
        return authenticate_inference(self, self._access_controller, query_str=query_str)

    def _enforce_key_policy(
        self,
        auth_ctx: Optional[AuthContext],
        *,
        model: str = "",
        estimated_tokens: int = 0,
    ) -> bool:
        return enforce_key_policy(
            self,
            self.key_policy_enforcer,
            auth_ctx,
            model=model,
            estimated_tokens=estimated_tokens,
        )

    def _read_json_object(self) -> Optional[Dict[str, Any]]:
        try:
            return read_json_body(self)
        except Exception as exc:
            self._send_error(
                400, f"Invalid JSON body: {exc}", "invalid_request_error", "invalid_json"
            )
            return None

    @staticmethod
    def _parse_expires_at(raw: Any) -> Optional[float]:
        return parse_expires_at(raw)

    def _collect_cluster_system_resources(self) -> Dict[str, Any]:
        return collect_cluster_system_resources(self._router)

    def _handle_list_models(self, auth: Any = None) -> None:
        handle_list_models(self, self._router, auth)

    def _handle_cluster_node_update(self, path: str) -> bool:
        return handle_cluster_node_update(self, self._router, self._access_controller, path)

    def _handle_inference_proxy(
        self,
        path: str,
        *,
        protocol: str = "openai",
        query_str: str = "",
        gemini_model: str = "",
        gemini_stream: bool = False,
    ) -> None:
        handle_inference_proxy(
            self,
            self._router,
            self._access_controller,
            self.key_policy_enforcer,
            path=path,
            protocol=protocol,
            query_str=query_str,
            gemini_model=gemini_model,
            gemini_stream=gemini_stream,
            upstream_timeout_s=self._upstream_timeout_s,
            worker_secret=self._effective_worker_secret,
        )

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
            dispatch_get(self, self._router, self._access_controller, path, query_str)
        except AccessControlError as exc:
            self._send_access_error(exc)
        except Exception as exc:
            sys.stderr.write(f"[gateway] GET failed: {exc}\n")
            self._send_error(500, str(exc), "server_error", "internal_error")

    def do_PATCH(self) -> None:
        self._operator_actor = None
        self._body_consumed = False
        try:
            path = self.path.split("?", 1)[0]
            dispatch_patch(self, self._router, self._access_controller, path)
        except AccessControlError as exc:
            self._send_access_error(exc)
        except Exception as exc:
            sys.stderr.write(f"[gateway] PATCH failed: {exc}\n")
            self._send_error(500, str(exc), "server_error", "internal_error")
        finally:
            self._drain_request_body()

    def do_PUT(self) -> None:
        self._operator_actor = None
        self._body_consumed = False
        try:
            path = self.path.split("?", 1)[0]
            dispatch_put(self, self._router, self._access_controller, path)
        except AccessControlError as exc:
            self._send_access_error(exc)
        except Exception as exc:
            sys.stderr.write(f"[gateway] PUT failed: {exc}\n")
            self._send_error(500, str(exc), "server_error", "internal_error")
        finally:
            self._drain_request_body()

    def do_DELETE(self) -> None:
        self._operator_actor = None
        self._body_consumed = False
        try:
            path = self.path.split("?", 1)[0]
            dispatch_delete(self, self._router, self._access_controller, path)
        except AccessControlError as exc:
            self._send_access_error(exc)
        except Exception as exc:
            sys.stderr.write(f"[gateway] DELETE failed: {exc}\n")
            self._send_error(500, str(exc), "server_error", "internal_error")
        finally:
            self._drain_request_body()

    def do_POST(self) -> None:
        self._operator_actor = None
        self._body_consumed = False
        try:
            path, _, query_str = self.path.partition("?")
            dispatch_post(
                self,
                self._router,
                self._access_controller,
                path,
                query_str,
                proxy_fn=self._handle_inference_proxy,
            )
        except AccessControlError as exc:
            self._send_access_error(exc)
        except Exception as exc:
            sys.stderr.write(f"[gateway] POST failed: {exc}\n")
            self._send_error(500, str(exc), "server_error", "internal_error")
        finally:
            self._drain_request_body()


def make_gateway_handler(
    router: ClusterRouter,
    access_controller: Optional[AccessController] = None,
    *,
    upstream_timeout_s: float = 300.0,
    worker_secret: str = "",
) -> type[BaseHTTPRequestHandler]:
    """Construct a BaseHTTPRequestHandler bound to `router` and `access_controller`."""
    if access_controller is not None:
        router.attach_access_control(access_controller)
        router.load_node_policies(access_controller.list_node_policies())
        router.load_model_policies(access_controller.list_model_configs())
        try:
            router.routing_groups.load_groups(access_controller.list_routing_groups())
        except Exception:
            pass
    effective_worker_secret = str(worker_secret or router.worker_secret or "")
    key_policy_enforcer = KeyPolicyEnforcer()

    class GatewayHandler(_GatewayHandlerBase):
        _router = router
        _access_controller = access_controller
        _upstream_timeout_s = upstream_timeout_s
        _effective_worker_secret = effective_worker_secret

    GatewayHandler.key_policy_enforcer = key_policy_enforcer
    return GatewayHandler


def create_gateway_server(
    host: str,
    port: int,
    router: ClusterRouter,
    access_controller: Optional[AccessController] = None,
    *,
    upstream_timeout_s: float = 300.0,
    worker_secret: str = "",
) -> ZakoGatewayServer:
    """Create a configured ZakoGatewayServer ready to `serve_forever()`."""
    handler_cls = make_gateway_handler(
        router,
        access_controller,
        upstream_timeout_s=upstream_timeout_s,
        worker_secret=worker_secret,
    )
    return ZakoGatewayServer((host, port), handler_cls)
