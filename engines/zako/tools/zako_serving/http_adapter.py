"""HTTP/SSE transport and OpenAI-compatible request/response mapping."""
from __future__ import annotations

import importlib
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Union

from .access_control import AccessControlError, AccessController, AuthContext
from .http_transport import drain_request_body, send_inference_cors, validate_request_framing
from .operator_api import (
    parse_expires_at,
    require_admin,
    require_super_admin,
    require_user,
    send_access_error,
)
from .service import MultiModelRouter, ServerContext

_metrics = importlib.import_module(".http_adapter_metrics", __package__)
_common = importlib.import_module(".http_adapter_common", __package__)
_routes = importlib.import_module(".http_adapter_routes", __package__)
_inference = importlib.import_module(".http_adapter_inference", __package__)

_read_ram_available_mib = _metrics._read_ram_available_mib
_compute_live_load = _metrics._compute_live_load
_collect_observed_models = _metrics._collect_observed_models

SSE_TOOL_KEEPALIVE_INTERVAL_S: float = 2.0


class ZakoHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128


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
    rt = _common.AdapterRuntime(
        ctx=ctx,
        is_pool=isinstance(ctx, MultiModelRouter),
        keepalive_interval_s=keepalive_interval_s,
        access_controller=access_controller,
        expected_worker_secret=str(worker_secret or ""),
        is_cluster_worker=cluster_worker or bool(str(worker_secret or "")),
        draining_flag=[False],
        node_capabilities_fn=node_capabilities_fn,
    )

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
            return _common.check_worker_secret(self, rt, required=required)

        def _allow_worker_route(self, path: str) -> bool:
            return _common.allow_worker_route(self, rt, path)

        def _send_json(self, status: int, obj: Any, *, extra_headers: Optional[Dict[str, str]] = None) -> None:
            _common.send_json(self, rt, status, obj, extra_headers=extra_headers)

        def _send_error(self, status: int, message: str, err_type: str = "invalid_request_error", code: Optional[str] = None, *, extra_headers: Optional[Dict[str, str]] = None) -> None:
            _common.send_error(self, status, message, err_type, code, extra_headers=extra_headers)

        def _send_access_error(self, exc: AccessControlError) -> None:
            send_access_error(self, exc)

        def _require_admin(self) -> Optional[AuthContext]:
            return require_admin(self, access_controller, server_label="server")

        def _require_super_admin(self) -> Optional[AuthContext]:
            return require_super_admin(self, access_controller, server_label="server")

        def _require_user(self, **kwargs: Any) -> Optional[AuthContext]:
            return require_user(self, access_controller, server_label="server", **kwargs)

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
            return _common.read_json_object(self)

        @staticmethod
        def _parse_expires_at(raw: Any) -> Optional[float]:
            return parse_expires_at(raw)

        def _apply_local_model_config(self, cfg: Dict[str, Any]) -> None:
            _common.apply_local_model_config(self, rt, cfg)

        @staticmethod
        def _parse_max_tokens(body: Dict[str, Any], target_ctx: ServerContext) -> int:
            return _common.parse_max_tokens(body, target_ctx)

        @staticmethod
        def _parse_stop_strings(body: Dict[str, Any]) -> List[str]:
            return _common.parse_stop_strings(body)

        def _read_optional_ctrl_body(self) -> Optional[Dict[str, Any]]:
            return _common.read_optional_ctrl_body(self)

        def _send_sse(self, data: str) -> bool:
            return _common.send_sse(self, data)

        def _send_sse_comment(self, comment: str = "keepalive") -> bool:
            return _common.send_sse_comment(self, comment)

        def do_OPTIONS(self) -> None:
            self._body_consumed = False
            drain_request_body(self)
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            _routes.handle_get(self, rt)

        def do_PATCH(self) -> None:
            _routes.handle_patch(self, rt)

        def do_DELETE(self) -> None:
            _routes.handle_delete(self, rt)

        def do_POST(self) -> None:
            _routes.handle_post(self, rt)

        def _handle_text_stream(self, *args: Any, **kwargs: Any) -> Any:
            return _inference.handle_text_stream(self, *args, **kwargs)

        def _handle_text_non_stream(self, *args: Any, **kwargs: Any) -> Any:
            return _inference.handle_text_non_stream(self, *args, **kwargs)

        def _handle_stream(self, *args: Any, **kwargs: Any) -> Any:
            return _inference.handle_stream(self, rt.keepalive_interval_s, *args, **kwargs)

        def _handle_non_stream(self, *args: Any, **kwargs: Any) -> Any:
            return _inference.handle_non_stream(self, *args, **kwargs)

    return OpenAIHandler
