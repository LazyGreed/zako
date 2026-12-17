"""Inference proxy pipeline for zako-gateway.

Decomposes inference request handling into cohesive, testable stages:
- authentication and per-key policy enforcement
- request parsing, protocol translation, and token-budget validation
- AccessController lease acquisition and clamping
- candidate node selection, failover, and circuit-breaker recording
- streaming (SSE) and non-streaming upstream dispatch
"""
from __future__ import annotations

from dataclasses import dataclass
import http.client
import importlib
import json
import time
from typing import Any, Dict, Optional, Set, Tuple
from urllib.parse import parse_qs

from .access_control import AccessControlError, AccessController, AuthContext, RequestLease
from .gateway_cluster import (
    BackendNode,
    ClusterRouter,
    ClusterSaturatedError,
    _open_http_connection,
    estimate_prompt_tokens,
    extract_prefix_key,
)
from .http_transport import ClientDisconnectMonitor, close_http_connection_immediately

_SERVING_PKG = __package__ or "zako_serving"
_protocol_translation = importlib.import_module(".protocol_translation", _SERVING_PKG)
_key_policies = importlib.import_module(".key_policies", _SERVING_PKG)

Saved5xx = Tuple[int, str, bytes, str, str]

__all__ = [
    "ParsedInferenceRequest",
    "extract_usage_from_obj",
    "authenticate_inference",
    "enforce_key_policy",
    "parse_and_translate_request",
    "acquire_inference_lease",
    "select_candidate_node",
    "build_upstream_headers",
    "send_saved_5xx",
    "dispatch_streaming_upstream",
    "dispatch_non_streaming_upstream",
    "handle_inference_proxy",
]


@dataclass
class ParsedInferenceRequest:
    """Validated, protocol-normalized inference request ready for routing."""

    raw_model: str
    model: str
    forwarded_body: Dict[str, Any]
    prefix_key: str
    is_stream: bool
    prompt_tokens_est: int
    requested_max_tokens: Optional[int]
    prompt_page_hashes: Tuple[int, ...] = ()


@dataclass
class _AttemptOutcome:
    """Result of a single upstream dispatch attempt."""

    handled: bool = False
    upstream_ok: bool = False
    response_started: bool = False
    recorded_error: bool = True
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    saved_5xx: Optional[Saved5xx] = None


def extract_usage_from_obj(obj: Any) -> Tuple[Optional[int], Optional[int]]:
    """Extract `(prompt_tokens, completion_tokens)` from an OpenAI-shaped payload."""
    if not isinstance(obj, dict):
        return None, None
    usage = obj.get("usage")
    if not isinstance(usage, dict):
        return None, None
    pt = usage.get("prompt_tokens")
    ct = usage.get("completion_tokens")
    p_val = int(pt) if isinstance(pt, (int, float)) and not isinstance(pt, bool) else None
    c_val = int(ct) if isinstance(ct, (int, float)) and not isinstance(ct, bool) else None
    return p_val, c_val


def authenticate_inference(
    handler: Any,
    access_controller: AccessController,
    *,
    query_str: str = "",
) -> Optional[AuthContext]:
    """Authenticate an inference request using Bearer, provider API key headers, or `?key=`."""
    headers_for_auth: Any = handler.headers
    if not (handler.headers.get("Authorization") or "").strip():
        alt_key = (
            (handler.headers.get("x-api-key") or "").strip()
            or (handler.headers.get("x-goog-api-key") or "").strip()
        )
        if not alt_key and query_str:
            qs = parse_qs(query_str)
            q_keys = qs.get("key")
            if q_keys and q_keys[0].strip():
                alt_key = q_keys[0].strip()
        if alt_key:
            headers_copy: Dict[str, str] = {k: v for k, v in handler.headers.items()}
            headers_copy["Authorization"] = f"Bearer {alt_key}"
            headers_for_auth = headers_copy
    try:
        return access_controller.authenticate_request(
            headers_for_auth,
            require_admin=False,
            allow_password_change_pending=False,
        )
    except AccessControlError as exc:
        handler._send_access_error(exc)
        return None


def enforce_key_policy(
    handler: Any,
    key_policy_enforcer: Any,
    auth_ctx: Optional[AuthContext],
    *,
    model: str = "",
    estimated_tokens: int = 0,
) -> bool:
    """Validate and enforce per-API-key policy rules; send HTTP error on rejection."""
    if auth_ctx is None or not auth_ctx.key_id or not auth_ctx.policy:
        return True
    try:
        pol = _key_policies.validate_key_policy(auth_ctx.policy)
    except ValueError as exc:
        handler._send_error(403, str(exc), "permission_error", "invalid_key_policy")
        return False
    decision = key_policy_enforcer.check_request(
        auth_ctx.key_id,
        pol,
        model=model or None,
        estimated_tokens=max(0, int(estimated_tokens)),
        total_tokens_used=max(0, int(getattr(auth_ctx, "total_tokens_used", 0) or 0)),
    )
    if not decision.allowed:
        err_type = (
            "authentication_error"
            if decision.status_code == 401
            else ("permission_error" if decision.status_code == 403 else "rate_limit_error")
        )
        extra_headers = (
            {"Retry-After": str(decision.retry_after_s)}
            if decision.retry_after_s is not None
            else None
        )
        handler._send_error(
            decision.status_code,
            decision.message,
            err_type,
            decision.error_code,
            extra_headers=extra_headers,
        )
        return False
    return True


def _validate_requested_max_tokens(handler: Any, body: Dict[str, Any]) -> Tuple[bool, Optional[int]]:
    """Validate `max_completion_tokens` / `max_tokens`; return `(ok, value)`."""
    if body.get("max_completion_tokens") is not None:
        raw_mt = body["max_completion_tokens"]
        if isinstance(raw_mt, bool) or not isinstance(raw_mt, int) or raw_mt < 1:
            handler._send_error(
                400,
                "`max_completion_tokens` must be a positive integer",
                "invalid_request_error",
                "invalid_request",
            )
            return False, None
        return True, raw_mt
    if body.get("max_tokens") is not None:
        raw_mt = body["max_tokens"]
        if isinstance(raw_mt, bool) or not isinstance(raw_mt, int) or raw_mt < 1:
            handler._send_error(
                400,
                "`max_tokens` must be a positive integer",
                "invalid_request_error",
                "invalid_request",
            )
            return False, None
        return True, raw_mt
    return True, None


def parse_and_translate_request(
    handler: Any,
    router: ClusterRouter,
    auth_ctx: Optional[AuthContext],
    *,
    protocol: str,
    gemini_model: str,
    gemini_stream: bool,
) -> Optional[ParsedInferenceRequest]:
    """Read JSON body, translate protocol to OpenAI format, enforce key policy, and validate limits."""
    raw_body = handler._read_json_object()
    if raw_body is None:
        return None

    try:
        if protocol == "anthropic":
            body = _protocol_translation.anthropic_to_openai_request(raw_body)
        elif protocol == "responses":
            body = _protocol_translation.responses_to_openai_request(raw_body)
        elif protocol == "gemini":
            body = _protocol_translation.gemini_to_openai_request(raw_body, gemini_model)
            body["stream"] = bool(gemini_stream)
        else:
            body = raw_body
    except (ValueError, TypeError, KeyError) as exc:
        handler._send_error(400, str(exc), "invalid_request_error", "invalid_request")
        return None

    raw_model = str(body.get("model") or "").strip()
    model = router.resolve_model_id(raw_model) if raw_model else ""
    prompt_tokens_est = estimate_prompt_tokens(body)
    if not handler._enforce_key_policy(
        auth_ctx,
        model=raw_model or model,
        estimated_tokens=prompt_tokens_est,
    ):
        return None

    forwarded_body = dict(body)
    if model and model != raw_model:
        forwarded_body["model"] = model
    prefix_key = extract_prefix_key(forwarded_body)
    if prefix_key and auth_ctx is not None and getattr(auth_ctx, "user_id", "") and not str(body.get("user") or "").strip():
        prefix_key = f"{prefix_key}|auth:{auth_ctx.user_id}"
    is_stream = bool(body.get("stream", False))

    ok_mt, requested_max_tokens = _validate_requested_max_tokens(handler, body)
    if not ok_mt:
        return None

    prompt_page_hashes = router.compute_request_page_hashes(forwarded_body, model)
    return ParsedInferenceRequest(
        raw_model=raw_model,
        model=model,
        forwarded_body=forwarded_body,
        prefix_key=prefix_key,
        is_stream=is_stream,
        prompt_tokens_est=prompt_tokens_est,
        requested_max_tokens=requested_max_tokens,
        prompt_page_hashes=prompt_page_hashes,
    )


def acquire_inference_lease(
    access_controller: Optional[AccessController],
    auth_ctx: Optional[AuthContext],
    *,
    model: str,
    prompt_tokens_est: int,
    requested_max_tokens: Optional[int],
    forwarded_body: Dict[str, Any],
) -> Tuple[Optional[RequestLease], int]:
    """Acquire an AccessController lease, clamp max_tokens in `forwarded_body`, and return effective budget."""
    lease: Optional[RequestLease] = None
    if auth_ctx is not None and access_controller is not None:
        lease = access_controller.check_and_acquire(
            auth_ctx,
            model=model,
            prompt_tokens_est=prompt_tokens_est,
            requested_max_tokens=requested_max_tokens,
        )
        forwarded_body["max_tokens"] = lease.clamped_max_tokens
        if (
            "max_completion_tokens" in forwarded_body
            and forwarded_body["max_completion_tokens"] is not None
        ):
            forwarded_body["max_completion_tokens"] = lease.clamped_max_tokens

    if lease is not None:
        effective_max_tokens = lease.clamped_max_tokens
    elif requested_max_tokens is not None:
        effective_max_tokens = requested_max_tokens
    elif access_controller is not None:
        effective_max_tokens = access_controller.get_settings().default_max_tokens
    else:
        effective_max_tokens = 0
    return lease, effective_max_tokens


def send_saved_5xx(handler: Any, saved: Saved5xx) -> None:
    """Replay the last upstream 5xx response after exhausting failover candidates."""
    st_code, st_ct, st_body, st_node, st_reason = saved
    handler.send_response(st_code)
    handler._send_cors()
    handler.send_header("Content-Type", st_ct)
    handler.send_header("Content-Length", str(len(st_body)))
    handler.send_header("X-Zako-Node", st_node)
    handler.send_header("X-Zako-Route", st_reason)
    handler.end_headers()
    handler.wfile.write(st_body)
    handler.wfile.flush()


def select_candidate_node(
    handler: Any,
    router: ClusterRouter,
    *,
    model: str,
    prompt_tokens_est: int,
    effective_max_tokens: int,
    prefix_key: str,
    tried: Set[str],
    last_5xx: Optional[Saved5xx],
    last_exc: Optional[Exception],
    prompt_page_hashes: Tuple[int, ...] = (),
) -> Optional[Tuple[BackendNode, str, str]]:
    """Select and acquire the next candidate backend node, or write the terminal error response."""
    try:
        return router.select_and_acquire_node_with_model(
            model=model,
            prompt_tokens_est=prompt_tokens_est,
            max_tokens=effective_max_tokens,
            prefix_key=prefix_key,
            exclude=tried,
            prompt_page_hashes=prompt_page_hashes,
        )
    except ClusterSaturatedError as exc:
        handler._send_error(
            429,
            str(exc),
            "rate_limit_error",
            "cluster_saturated",
            extra_headers={"Retry-After": "1"},
        )
        return None
    except LookupError as exc:
        if last_5xx is not None:
            send_saved_5xx(handler, last_5xx)
        elif last_exc is not None:
            handler._send_error(
                502,
                f"All backend nodes failed: {last_exc}",
                "server_error",
                "bad_gateway",
            )
        else:
            msg = str(exc)
            status_code = 400 if "context length" in msg.lower() else 503
            err_code = (
                "context_length_exceeded" if status_code == 400 else "service_unavailable"
            )
            handler._send_error(
                status_code,
                msg,
                "invalid_request_error" if status_code == 400 else "server_error",
                err_code,
            )
        return None


def build_upstream_headers(
    node: BackendNode,
    encoded_body: bytes,
    *,
    is_stream: bool,
    worker_secret: str,
) -> Dict[str, str]:
    """Build outbound HTTP headers for forwarding an inference request to `node`."""
    headers: Dict[str, str] = {
        "Content-Type": "application/json",
        "Content-Length": str(len(encoded_body)),
        "Accept": "text/event-stream" if is_stream else "application/json",
    }
    if node.api_key:
        headers["Authorization"] = f"Bearer {node.api_key}"
    if worker_secret:
        headers["X-Zako-Worker-Secret"] = worker_secret
    return headers


def _record_upstream_success(
    router: ClusterRouter,
    node_name: str,
    prefix_key: str,
    resolved_model: str,
    model: str,
) -> None:
    router.cooldowns.record_success(node_name)
    if prefix_key:
        router.sticky_sessions.pin(prefix_key, node_name, resolved_model or model)


def _forward_buffered_response(
    handler: Any,
    router: ClusterRouter,
    node: BackendNode,
    resp: http.client.HTTPResponse,
    *,
    reason: str,
    protocol: str,
    raw_model: str,
    resolved_model: str,
    prefix_key: str,
    upstream_t0: float,
    resp_headers_t: float,
    upstream_ct: str,
    outcome: _AttemptOutcome,
) -> _AttemptOutcome:
    """Read a non-SSE upstream response, record usage/metrics, translate if needed, and send."""
    raw_resp = resp.read()
    done_t = time.monotonic()
    resp_obj: Any = None
    try:
        resp_obj = json.loads(raw_resp.decode("utf-8"))
        pt, ct = extract_usage_from_obj(resp_obj)
        if pt is not None:
            outcome.prompt_tokens = pt
        if ct is not None:
            outcome.completion_tokens = ct
    except Exception:
        pass

    if 200 <= resp.status < 300:
        ttft_ms = max(0.0, (resp_headers_t - upstream_t0) * 1000.0)
        decode_s = max(0.0, done_t - upstream_t0)
        router.record_node_metrics(
            node.name,
            ttft_ms=ttft_ms,
            decode_s=decode_s,
            completion_tokens=outcome.completion_tokens or 0,
            prefix_key=prefix_key,
        )
        if protocol != "openai" and isinstance(resp_obj, dict):
            if protocol == "anthropic":
                translated = _protocol_translation.openai_to_anthropic_response(
                    resp_obj, requested_model=raw_model or resolved_model or None
                )
            elif protocol == "responses":
                translated = _protocol_translation.openai_to_responses_response(
                    resp_obj, requested_model=raw_model or resolved_model or None
                )
            else:
                translated = _protocol_translation.openai_to_gemini_response(resp_obj)
            raw_resp = json.dumps(translated, ensure_ascii=False).encode("utf-8")
            upstream_ct = "application/json; charset=utf-8"

    handler.send_response(resp.status)
    handler._send_cors()
    handler.send_header("Content-Type", upstream_ct)
    handler.send_header("Content-Length", str(len(raw_resp)))
    handler.send_header("X-Zako-Node", node.name)
    handler.send_header("X-Zako-Route", reason)
    handler.end_headers()
    handler.wfile.write(raw_resp)
    handler.wfile.flush()
    outcome.handled = True
    return outcome


def _write_translated_sse_events(handler: Any, events: Any) -> None:
    for ev_name, ev_data in events:
        ev_bytes = (
            f"event: {ev_name}\n"
            f"data: {json.dumps(ev_data, ensure_ascii=False)}\n\n"
        ).encode("utf-8")
        handler.wfile.write(ev_bytes)
    handler.wfile.flush()


def dispatch_streaming_upstream(
    handler: Any,
    router: ClusterRouter,
    node: BackendNode,
    conn: http.client.HTTPConnection,
    *,
    reason: str,
    protocol: str,
    raw_model: str,
    model: str,
    resolved_model: str,
    prefix_key: str,
    upstream_t0: float,
) -> Tuple[Optional[http.client.HTTPResponse], _AttemptOutcome]:
    """Execute a streaming upstream request with disconnect monitoring and SSE translation."""
    resp: Optional[http.client.HTTPResponse] = None
    outcome = _AttemptOutcome()
    with ClientDisconnectMonitor(
        getattr(handler, "connection", None),
        on_disconnect=lambda: close_http_connection_immediately(conn, resp),
    ) as disc_mon:
        resp = conn.getresponse()
        resp_headers_t = time.monotonic()
        if disc_mon.cancel_event.is_set():
            outcome.response_started = True
            outcome.upstream_ok = True
            outcome.handled = True
            close_http_connection_immediately(conn, resp)
            return resp, outcome

        if resp.status >= 500:
            err_body = resp.read()
            err_ct = resp.getheader("Content-Type") or "application/json; charset=utf-8"
            router.cooldowns.record_failure(node.name, f"HTTP {resp.status}")
            outcome.saved_5xx = (resp.status, err_ct, err_body, node.name, reason)
            return resp, outcome

        outcome.response_started = True
        outcome.upstream_ok = 200 <= resp.status < 500
        if 200 <= resp.status < 400:
            outcome.recorded_error = False
        if 200 <= resp.status < 300:
            _record_upstream_success(router, node.name, prefix_key, resolved_model, model)
        upstream_ct = resp.getheader("Content-Type") or "text/event-stream; charset=utf-8"

        if "text/event-stream" in upstream_ct.lower() or (200 <= resp.status < 300):
            out_ct = (
                "text/event-stream; charset=utf-8" if protocol != "openai" else upstream_ct
            )
            try:
                handler.send_response(resp.status)
                handler._send_cors()
                handler.send_header("Content-Type", out_ct)
                handler.send_header("Cache-Control", "no-cache")
                handler.send_header("Connection", "close")
                handler.send_header("X-Zako-Node", node.name)
                handler.send_header("X-Zako-Route", reason)
                handler.end_headers()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                close_http_connection_immediately(conn, resp)
                outcome.handled = True
                return resp, outcome
            handler.close_connection = True

            stream_translator: Any = None
            if protocol == "anthropic":
                stream_translator = _protocol_translation.AnthropicStreamTranslator(
                    requested_model=raw_model or resolved_model or None
                )
            elif protocol == "responses":
                stream_translator = _protocol_translation.ResponsesStreamTranslator(
                    requested_model=raw_model or resolved_model or None
                )
            stream_finished = False
            first_chunk_t: Optional[float] = None
            while not disc_mon.cancel_event.is_set():
                try:
                    line = resp.readline()
                except (OSError, http.client.HTTPException):
                    close_http_connection_immediately(conn, resp)
                    outcome.handled = True
                    return resp, outcome
                if not line:
                    break
                chunk_obj: Any = None
                is_done_marker = False
                if line.startswith(b"data:"):
                    payload_bytes = line[5:].strip()
                    if payload_bytes == b"[DONE]":
                        is_done_marker = True
                    elif payload_bytes:
                        if first_chunk_t is None:
                            first_chunk_t = time.monotonic()
                        try:
                            chunk_obj = json.loads(payload_bytes.decode("utf-8"))
                            pt, ct = extract_usage_from_obj(chunk_obj)
                            if pt is not None:
                                outcome.prompt_tokens = pt
                            if ct is not None:
                                outcome.completion_tokens = ct
                        except Exception:
                            pass
                try:
                    if protocol == "openai":
                        handler.wfile.write(line)
                        handler.wfile.flush()
                    elif stream_translator is not None:
                        if isinstance(chunk_obj, dict):
                            _write_translated_sse_events(
                                handler, stream_translator.feed_chunk(chunk_obj)
                            )
                        elif is_done_marker and not stream_finished:
                            stream_finished = True
                            _write_translated_sse_events(handler, stream_translator.finish())
                    elif protocol == "gemini":
                        if isinstance(chunk_obj, dict):
                            gem_chunk = _protocol_translation.openai_chunk_to_gemini_chunk(
                                chunk_obj
                            )
                            if gem_chunk is not None:
                                handler.wfile.write(
                                    f"data: {json.dumps(gem_chunk, ensure_ascii=False)}\n\n".encode(
                                        "utf-8"
                                    )
                                )
                                handler.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    close_http_connection_immediately(conn, resp)
                    outcome.handled = True
                    return resp, outcome

            if (
                stream_translator is not None
                and not stream_finished
                and not disc_mon.cancel_event.is_set()
            ):
                try:
                    _write_translated_sse_events(handler, stream_translator.finish())
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    close_http_connection_immediately(conn, resp)
                    outcome.handled = True
                    return resp, outcome

            if disc_mon.cancel_event.is_set():
                close_http_connection_immediately(conn, resp)
                outcome.handled = True
                return resp, outcome
            done_t = time.monotonic()
            if 200 <= resp.status < 300:
                t_first = first_chunk_t if first_chunk_t is not None else resp_headers_t
                ttft_ms = max(0.0, (t_first - upstream_t0) * 1000.0)
                decode_s = max(0.0, done_t - t_first)
                if decode_s <= 0.0:
                    decode_s = max(0.0, done_t - upstream_t0)
                router.record_node_metrics(
                    node.name,
                    ttft_ms=ttft_ms,
                    decode_s=decode_s,
                    completion_tokens=outcome.completion_tokens or 0,
                    prefix_key=prefix_key,
                )
            outcome.handled = True
            return resp, outcome

    # Non-SSE 4xx response on a stream=True request: forward buffered payload.
    assert resp is not None
    outcome = _forward_buffered_response(
        handler,
        router,
        node,
        resp,
        reason=reason,
        protocol=protocol,
        raw_model=raw_model,
        resolved_model=resolved_model,
        prefix_key=prefix_key,
        upstream_t0=upstream_t0,
        resp_headers_t=resp_headers_t,
        upstream_ct=upstream_ct,
        outcome=outcome,
    )
    return resp, outcome


def dispatch_non_streaming_upstream(
    handler: Any,
    router: ClusterRouter,
    node: BackendNode,
    conn: http.client.HTTPConnection,
    *,
    reason: str,
    protocol: str,
    raw_model: str,
    model: str,
    resolved_model: str,
    prefix_key: str,
    upstream_t0: float,
) -> Tuple[Optional[http.client.HTTPResponse], _AttemptOutcome]:
    """Execute a non-streaming upstream request, handling 5xx failover and response translation."""
    outcome = _AttemptOutcome()
    resp = conn.getresponse()
    resp_headers_t = time.monotonic()

    if resp.status >= 500:
        err_body = resp.read()
        err_ct = resp.getheader("Content-Type") or "application/json; charset=utf-8"
        router.cooldowns.record_failure(node.name, f"HTTP {resp.status}")
        outcome.saved_5xx = (resp.status, err_ct, err_body, node.name, reason)
        return resp, outcome

    outcome.response_started = True
    outcome.upstream_ok = 200 <= resp.status < 500
    if 200 <= resp.status < 400:
        outcome.recorded_error = False
    if 200 <= resp.status < 300:
        _record_upstream_success(router, node.name, prefix_key, resolved_model, model)
    upstream_ct = resp.getheader("Content-Type") or "application/json; charset=utf-8"

    outcome = _forward_buffered_response(
        handler,
        router,
        node,
        resp,
        reason=reason,
        protocol=protocol,
        raw_model=raw_model,
        resolved_model=resolved_model,
        prefix_key=prefix_key,
        upstream_t0=upstream_t0,
        resp_headers_t=resp_headers_t,
        upstream_ct=upstream_ct,
        outcome=outcome,
    )
    return resp, outcome


def handle_inference_proxy(
    handler: Any,
    router: ClusterRouter,
    access_controller: Optional[AccessController],
    key_policy_enforcer: Any,
    *,
    path: str,
    protocol: str = "openai",
    query_str: str = "",
    gemini_model: str = "",
    gemini_stream: bool = False,
    upstream_timeout_s: float = 300.0,
    worker_secret: str = "",
) -> None:
    """Orchestrate auth, translation, lease clamping, routing failover, and upstream proxy."""
    auth_ctx: Optional[AuthContext] = None
    if access_controller is not None and access_controller.is_auth_enabled():
        auth_ctx = handler._authenticate_inference(query_str=query_str)
        if auth_ctx is None:
            return

    req = parse_and_translate_request(
        handler,
        router,
        auth_ctx,
        protocol=protocol,
        gemini_model=gemini_model,
        gemini_stream=gemini_stream,
    )
    if req is None:
        return

    lease, effective_max_tokens = acquire_inference_lease(
        access_controller,
        auth_ctx,
        model=req.model,
        prompt_tokens_est=req.prompt_tokens_est,
        requested_max_tokens=req.requested_max_tokens,
        forwarded_body=req.forwarded_body,
    )

    req_t0 = time.monotonic()
    recorded_prompt_tokens = req.prompt_tokens_est
    recorded_completion_tokens = 0
    recorded_error = True
    try:
        tried: Set[str] = set()
        max_attempts = max(3, min(8, len(router.list_nodes()) + 1))
        last_exc: Optional[Exception] = None
        last_5xx: Optional[Saved5xx] = None

        for _attempt in range(max_attempts):
            selected = select_candidate_node(
                handler,
                router,
                model=req.model,
                prompt_tokens_est=req.prompt_tokens_est,
                effective_max_tokens=effective_max_tokens,
                prefix_key=req.prefix_key,
                tried=tried,
                last_5xx=last_5xx,
                last_exc=last_exc,
                prompt_page_hashes=req.prompt_page_hashes,
            )
            if selected is None:
                return
            node, reason, resolved_model = selected

            attempt_body = dict(req.forwarded_body)
            if resolved_model:
                attempt_body["model"] = resolved_model
            encoded_body = json.dumps(attempt_body, ensure_ascii=False).encode("utf-8")

            conn: Optional[http.client.HTTPConnection] = None
            resp: Optional[http.client.HTTPResponse] = None
            upstream_ok = False
            response_started = False
            try:
                conn, base_path = _open_http_connection(node.url, timeout=upstream_timeout_s)
                fwd_headers = build_upstream_headers(
                    node, encoded_body, is_stream=req.is_stream, worker_secret=worker_secret
                )
                upstream_t0 = time.monotonic()
                conn.request("POST", f"{base_path}{path}", body=encoded_body, headers=fwd_headers)

                dispatcher = (
                    dispatch_streaming_upstream
                    if req.is_stream
                    else dispatch_non_streaming_upstream
                )
                resp, outcome = dispatcher(
                    handler,
                    router,
                    node,
                    conn,
                    reason=reason,
                    protocol=protocol,
                    raw_model=req.raw_model,
                    model=req.model,
                    resolved_model=resolved_model,
                    prefix_key=req.prefix_key,
                    upstream_t0=upstream_t0,
                )
                response_started = outcome.response_started
                upstream_ok = outcome.upstream_ok
                recorded_error = outcome.recorded_error
                if outcome.prompt_tokens is not None:
                    recorded_prompt_tokens = outcome.prompt_tokens
                if outcome.completion_tokens is not None:
                    recorded_completion_tokens = outcome.completion_tokens
                if outcome.saved_5xx is not None:
                    tried.add(node.name)
                    last_5xx = outcome.saved_5xx
                    continue
                if outcome.handled:
                    return
            except (OSError, http.client.HTTPException) as exc:
                if response_started:
                    return
                last_exc = exc
                tried.add(node.name)
                router.cooldowns.record_failure(node.name, str(exc))
                router.mark_unhealthy(node.name, str(exc))
                continue
            finally:
                router.release_node(node.name, ok=upstream_ok)
                if resp is not None or conn is not None:
                    close_http_connection_immediately(conn, resp)

        if last_5xx is not None:
            send_saved_5xx(handler, last_5xx)
            return

        handler._send_error(
            502,
            f"All backend retry attempts failed: {last_exc}",
            "server_error",
            "bad_gateway",
        )
    finally:
        if auth_ctx is not None and auth_ctx.key_id and not recorded_error:
            total_toks = max(0, int(recorded_prompt_tokens)) + max(
                0, int(recorded_completion_tokens)
            )
            if total_toks > 0:
                key_policy_enforcer.record_tokens(auth_ctx.key_id, total_toks)
        if lease is not None:
            lease.release(
                prompt_tokens=recorded_prompt_tokens,
                completion_tokens=recorded_completion_tokens,
                error=recorded_error,
                latency_ms=(time.monotonic() - req_t0) * 1000.0,
                model=req.model,
            )


def handle_audio_transcription_proxy(
    handler: Any,
    router: ClusterRouter,
    access_controller: Optional[AccessController],
    *,
    query_str: str = "",
    upstream_timeout_s: float = 120.0,
    worker_secret: str = "",
) -> None:
    """Handle `POST /v1/audio/transcriptions` locally via STT or by proxying to a worker."""
    if access_controller is not None and access_controller.is_auth_enabled():
        if handler._authenticate_inference(query_str=query_str) is None:
            return

    _stt = importlib.import_module(".stt", _SERVING_PKG)
    max_multipart_bytes = _stt.MAX_AUDIO_BYTES + 1024 * 1024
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
            f"Audio upload exceeds maximum size of {_stt.MAX_AUDIO_BYTES} bytes",
            "invalid_request_error",
            "audio_too_large",
        )
        return

    raw_body = handler.rfile.read(content_len)
    if hasattr(handler, "_body_consumed"):
        handler._body_consumed = True
    content_type = str(handler.headers.get("Content-Type") or "")

    backend = _stt.get_default_stt_backend()
    if backend.is_available():
        try:
            response_format, res = _stt.transcribe_audio_request(
                content_type, raw_body, backend=backend
            )
        except _stt.AudioValidationError as exc:
            handler._send_error(exc.http_status, str(exc), "invalid_request_error", exc.code)
            return
        except _stt.SttUnavailableError as exc:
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
        return

    # Local gateway STT unavailable -> try proxying raw multipart body to a healthy worker.
    nodes = [n for n in router.list_nodes() if getattr(n, "healthy", True)]
    last_501: Optional[Tuple[int, str, bytes]] = None
    for node in nodes:
        conn: Optional[http.client.HTTPConnection] = None
        resp: Optional[http.client.HTTPResponse] = None
        try:
            conn, base_path = _open_http_connection(node.url, timeout=upstream_timeout_s)
            headers: Dict[str, str] = {
                "Content-Type": content_type,
                "Content-Length": str(len(raw_body)),
            }
            if node.api_key:
                headers["Authorization"] = f"Bearer {node.api_key}"
            if worker_secret:
                headers["X-Zako-Worker-Secret"] = worker_secret
            target_path = f"{base_path.rstrip('/')}/v1/audio/transcriptions"
            conn.request("POST", target_path, body=raw_body, headers=headers)
            resp = conn.getresponse()
            resp_body = resp.read()
            resp_ct = resp.getheader("Content-Type") or "application/json; charset=utf-8"
            if resp.status == 501:
                last_501 = (resp.status, resp_ct, resp_body)
                continue
            handler.send_response(resp.status)
            handler.send_header("Content-Type", resp_ct)
            handler.send_header("Content-Length", str(len(resp_body)))
            if hasattr(handler, "_send_cors_headers"):
                handler._send_cors_headers()
            handler.end_headers()
            handler.wfile.write(resp_body)
            return
        except (OSError, http.client.HTTPException):
            continue
        finally:
            if resp is not None or conn is not None:
                close_http_connection_immediately(conn, resp)

    if last_501 is not None:
        st, ct, b = last_501
        handler.send_response(st)
        handler.send_header("Content-Type", ct)
        handler.send_header("Content-Length", str(len(b)))
        if hasattr(handler, "_send_cors_headers"):
            handler._send_cors_headers()
        handler.end_headers()
        handler.wfile.write(b)
        return

    err = _stt.SttUnavailableError(
        "Audio transcription is not configured. Set ZAKO_WHISPER_BIN and "
        "ZAKO_WHISPER_MODEL (whisper.cpp CLI) or install `faster-whisper`."
    )
    handler._send_error(err.http_status, str(err), "server_error", err.code)
