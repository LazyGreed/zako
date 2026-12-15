"""Shared HTTP request body transport utilities (leaf module, stdlib only)."""
from __future__ import annotations

import json
from typing import Any, Dict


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

    transfer_encoding = (headers.get("Transfer-Encoding") or "").strip()
    if transfer_encoding:
        handler.close_connection = True
        return

    raw_clen = headers.get("Content-Length")
    if raw_clen is None:
        return

    try:
        clen = int(raw_clen)
    except (TypeError, ValueError):
        handler.close_connection = True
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

    transfer_encoding = (headers.get("Transfer-Encoding") or "").strip()
    raw_clen = headers.get("Content-Length")
    if transfer_encoding:
        handler._body_consumed = True
        handler.close_connection = True
        raise ValueError("Transfer-Encoding is not supported")

    if raw_clen is None:
        if allow_empty:
            handler._body_consumed = True
            return {}
        raise ValueError("Missing Content-Length header")

    try:
        clen = int(raw_clen)
    except (TypeError, ValueError) as exc:
        handler.close_connection = True
        raise ValueError(f"Invalid Content-Length header: {raw_clen!r}") from exc

    if clen < 0:
        handler.close_connection = True
        raise ValueError("Negative Content-Length")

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
