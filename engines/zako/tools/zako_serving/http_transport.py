"""Shared HTTP request body transport utilities (leaf module, stdlib only)."""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict


def request_content_length(headers: Any) -> int | None:
    """Reject ambiguous framing before dispatch, including duplicate identical CL."""
    def values(name):
        if hasattr(headers, "get_all"):
            return headers.get_all(name, []) or []
        value = headers.get(name)
        return [] if value is None else [value]
    if values("Transfer-Encoding"):
        raise ValueError("Transfer-Encoding is not supported")
    lengths = values("Content-Length")
    if not lengths:
        return None
    if len(lengths) != 1 or not re.fullmatch(r"[0-9]+", str(lengths[0]).strip()):
        raise ValueError("Invalid or duplicate Content-Length")
    return int(lengths[0])


def validate_request_framing(handler: Any) -> bool:
    try:
        request_content_length(handler.headers)
        return True
    except (ValueError, OverflowError):
        handler.close_connection = True
        handler.send_error(400, "Invalid HTTP request framing")
        return False


def send_inference_cors(handler: Any) -> None:
    """Same-origin by default. Explicit cross-origin bearer inference only."""
    origin = handler.headers.get("Origin")
    path = handler.path.split("?", 1)[0]
    if path not in ("/v1/models", "/models", "/v1/chat/completions",
                    "/chat/completions", "/v1/completions", "/completions"):
        return
    allowed = {o.strip() for o in os.environ.get("ZAKO_CORS_ORIGINS", "").split(",")
               if o.strip().startswith(("http://", "https://"))}
    handler.send_header("Vary", "Origin")
    if origin and origin in allowed:
        handler.send_header("Access-Control-Allow-Origin", origin)
        handler.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        handler.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key")


def drain_request_body(handler: Any, *, max_drain_bytes: int = 1024 * 1024) -> None:
    """Drain unread request body bytes so keep-alive connections stay aligned.

    Marks ``handler._body_consumed = True`` and sets ``handler.close_connection = True``
    on chunked transfer encoding, invalid/negative/oversized Content-Length,
    short reads, or socket/I/O errors.
    """
    if getattr(handler, "_body_consumed", False):
        return
    handler._body_consumed = True

    headers = getattr(handler, "headers", None)
    if headers is None:
        return

    try:
        clen = request_content_length(headers)
    except (ValueError, OverflowError):
        handler.close_connection = True
        return
    if clen is None:
        return

    if clen <= 0:
        if clen < 0:
            handler.close_connection = True
        return

    if clen > max_drain_bytes:
        handler.close_connection = True
        return

    try:
        remaining = clen
        while remaining > 0:
            chunk = handler.rfile.read(min(remaining, 65536))
            if not chunk:
                handler.close_connection = True
                break
            remaining -= len(chunk)
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
        handler.close_connection = True


def read_json_body(
    handler: Any,
    *,
    max_bytes: int = 10 * 1024 * 1024,
    allow_empty: bool = False,
) -> Dict[str, Any]:
    """Read and parse a JSON object request body from an HTTP request handler.

    Sets ``handler._body_consumed = True`` once reading is attempted, marks
    ``handler.close_connection = True`` on short read or invalid framing, and
    raises ``ValueError`` for invalid/negative/oversized Content-Length or
    invalid/non-dict JSON. Returns ``{}`` when ``allow_empty=True`` and the
    body is empty or zero-length.
    """
    headers = getattr(handler, "headers", None)
    if headers is None:
        if allow_empty:
            handler._body_consumed = True
            return {}
        raise ValueError("Missing request headers")

    try:
        clen = request_content_length(headers)
    except (ValueError, OverflowError):
        handler._body_consumed = True
        handler.close_connection = True
        raise
    if clen is None:
        if allow_empty:
            handler._body_consumed = True
            return {}
        raise ValueError("Missing Content-Length header")

    if clen > max_bytes:
        handler.close_connection = True
        raise ValueError(f"Request body exceeds maximum size of {max_bytes} bytes")

    if clen == 0:
        handler._body_consumed = True
        if allow_empty:
            return {}
        raise ValueError("Empty request body")

    raw_body = handler.rfile.read(clen)
    handler._body_consumed = True
    if len(raw_body) < clen:
        handler.close_connection = True
        raise ValueError("Incomplete request body")

    if not raw_body.strip():
        if allow_empty:
            return {}
        raise ValueError("Empty request body")

    body = json.loads(raw_body.decode("utf-8"))
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object")
    return body
