"""Shared HTTP request body transport utilities (leaf module, stdlib only)."""
from __future__ import annotations

import json
import os
import re
import select
import socket
import threading
from typing import Any, Callable, Dict, Optional


_MAX_CHUNK_LINE_BYTES = 8192
_MAX_TRAILER_LINES = 64
_MAX_TRAILER_BYTES = 16384
_TRAILER_NAME_RE = re.compile(rb"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")


class UnsupportedTransferEncodingError(ValueError):
    """Raised when Transfer-Encoding specifies an unsupported coding."""


def _header_values(headers: Any, name: str) -> list[str]:
    if hasattr(headers, "get_all"):
        return headers.get_all(name, []) or []
    value = headers.get(name)
    return [] if value is None else [value]


def is_chunked_transfer(headers: Any) -> bool:
    """Validate Transfer-Encoding framing and return True iff chunked is active.

    Rejects simultaneous Transfer-Encoding + Content-Length (request smuggling),
    empty/malformed Transfer-Encoding values, duplicate chunked codings, and
    non-chunked transfer codings.
    """
    te_values = _header_values(headers, "Transfer-Encoding")
    if not te_values:
        return False
    if _header_values(headers, "Content-Length"):
        raise ValueError("Transfer-Encoding and Content-Length cannot both be present")

    codings: list[str] = []
    for raw in te_values:
        parts = str(raw).split(",")
        for part in parts:
            token = part.strip().lower()
            if not token:
                raise ValueError("Invalid Transfer-Encoding header")
            codings.append(token)

    if codings == ["chunked"]:
        return True
    if "chunked" in codings and len(codings) > 1 and all(c == "chunked" for c in codings):
        raise ValueError("Duplicate chunked Transfer-Encoding")
    raise UnsupportedTransferEncodingError(
        f"Unsupported Transfer-Encoding: {', '.join(codings)}"
    )


def request_content_length(headers: Any) -> int | None:
    """Reject ambiguous framing before dispatch, including duplicate identical CL.

    Returns ``None`` when neither Content-Length nor chunked Transfer-Encoding
    specifies a fixed byte length (valid ``Transfer-Encoding: chunked`` also
    returns ``None`` after validating framing).
    """
    if is_chunked_transfer(headers):
        return None
    lengths = _header_values(headers, "Content-Length")
    if not lengths:
        return None
    if len(lengths) != 1 or not re.fullmatch(r"[0-9]+", str(lengths[0]).strip()):
        raise ValueError("Invalid or duplicate Content-Length")
    return int(lengths[0])


def validate_request_framing(handler: Any) -> bool:
    try:
        request_content_length(handler.headers)
        return True
    except UnsupportedTransferEncodingError:
        handler.close_connection = True
        handler.send_error(501, "Unsupported Transfer-Encoding")
        return False
    except (ValueError, OverflowError):
        handler.close_connection = True
        handler.send_error(400, "Invalid HTTP request framing")
        return False


def _read_exact(rfile: Any, n: int) -> bytes:
    """Read exactly ``n`` bytes from ``rfile``, handling partial reads."""
    if n <= 0:
        return b""
    buf = bytearray()
    remaining = n
    while remaining > 0:
        chunk = rfile.read(remaining)
        if not chunk:
            raise ValueError("Incomplete request body")
        buf.extend(chunk)
        remaining -= len(chunk)
    return bytes(buf)


def read_chunked_body(rfile: Any, *, max_bytes: int = 10 * 1024 * 1024) -> bytes:
    """Decode an RFC 9112 chunked transfer-encoded request body with strict limits."""
    chunks: list[bytes] = []
    total_bytes = 0

    while True:
        line = rfile.readline(_MAX_CHUNK_LINE_BYTES + 1)
        if not line:
            raise ValueError("Incomplete chunked request body")
        if len(line) > _MAX_CHUNK_LINE_BYTES or not line.endswith(b"\r\n"):
            raise ValueError("Invalid chunk size line")
        body_line = line[:-2]
        if b"\r" in body_line or b"\n" in body_line:
            raise ValueError("Invalid chunk size line")

        if b";" in body_line:
            size_part, _ext = body_line.split(b";", 1)
            size_part = size_part.rstrip(b" \t")
        else:
            size_part = body_line

        if not size_part or len(size_part) > 16 or not re.fullmatch(rb"[0-9A-Fa-f]+", size_part):
            raise ValueError("Invalid chunk size")

        chunk_size = int(size_part, 16)
        if chunk_size == 0:
            break

        if total_bytes + chunk_size > max_bytes:
            raise ValueError(f"Request body exceeds maximum size of {max_bytes} bytes")

        data = _read_exact(rfile, chunk_size)
        crlf = _read_exact(rfile, 2)
        if crlf != b"\r\n":
            raise ValueError("Invalid chunk terminator")

        chunks.append(data)
        total_bytes += chunk_size

    # Consume optional trailer headers until terminating CRLF
    trailer_lines = 0
    trailer_bytes = 0
    while True:
        tline = rfile.readline(_MAX_CHUNK_LINE_BYTES + 1)
        if not tline:
            raise ValueError("Incomplete chunked trailer section")
        if len(tline) > _MAX_CHUNK_LINE_BYTES or not tline.endswith(b"\r\n"):
            raise ValueError("Invalid chunked trailer line")
        if tline == b"\r\n":
            break
        trailer_lines += 1
        trailer_bytes += len(tline)
        if trailer_lines > _MAX_TRAILER_LINES or trailer_bytes > _MAX_TRAILER_BYTES:
            raise ValueError("Chunked trailers exceed limit")
        raw_header = tline[:-2]
        if b"\r" in raw_header or b"\n" in raw_header or b":" not in raw_header:
            raise ValueError("Malformed chunked trailer header")
        name, _val = raw_header.split(b":", 1)
        if not _TRAILER_NAME_RE.fullmatch(name):
            raise ValueError("Malformed chunked trailer header name")

    return b"".join(chunks)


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
    on invalid/negative/oversized framing, short reads, or socket/I/O errors.
    """
    if getattr(handler, "_body_consumed", False):
        return
    handler._body_consumed = True

    headers = getattr(handler, "headers", None)
    if headers is None:
        return

    try:
        chunked = is_chunked_transfer(headers)
        clen = None if chunked else request_content_length(headers)
    except (ValueError, OverflowError):
        handler.close_connection = True
        return

    if chunked:
        try:
            read_chunked_body(handler.rfile, max_bytes=max_drain_bytes)
        except (ValueError, OverflowError, BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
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


def read_request_body(
    handler: Any,
    *,
    max_bytes: int = 10 * 1024 * 1024,
    allow_empty: bool = False,
) -> bytes:
    """Read raw request body bytes supporting both Content-Length and chunked transfer."""
    headers = getattr(handler, "headers", None)
    if headers is None:
        if allow_empty:
            handler._body_consumed = True
            return b""
        raise ValueError("Missing request headers")

    try:
        chunked = is_chunked_transfer(headers)
        clen = None if chunked else request_content_length(headers)
    except (ValueError, OverflowError):
        handler._body_consumed = True
        handler.close_connection = True
        raise

    if chunked:
        handler._body_consumed = True
        try:
            raw_body = read_chunked_body(handler.rfile, max_bytes=max_bytes)
        except (ValueError, OverflowError):
            handler.close_connection = True
            raise
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError) as exc:
            handler.close_connection = True
            raise ValueError("Incomplete chunked request body") from exc
        if not raw_body and not allow_empty:
            raise ValueError("Empty request body")
        return raw_body

    if clen is None:
        if allow_empty:
            handler._body_consumed = True
            return b""
        raise ValueError("Missing Content-Length header")

    if clen > max_bytes:
        handler.close_connection = True
        raise ValueError(f"Request body exceeds maximum size of {max_bytes} bytes")

    if clen == 0:
        handler._body_consumed = True
        if allow_empty:
            return b""
        raise ValueError("Empty request body")

    handler._body_consumed = True
    try:
        raw_body = _read_exact(handler.rfile, clen)
    except ValueError:
        handler.close_connection = True
        raise
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError) as exc:
        handler.close_connection = True
        raise ValueError("Incomplete request body") from exc
    return raw_body


def read_json_body(
    handler: Any,
    *,
    max_bytes: int = 10 * 1024 * 1024,
    allow_empty: bool = False,
) -> Dict[str, Any]:
    """Read and parse a JSON object request body from an HTTP request handler.

    Sets ``handler._body_consumed = True`` once reading is attempted, marks
    ``handler.close_connection = True`` on short read or invalid framing, and
    raises ``ValueError`` for invalid/negative/oversized bodies or
    invalid/non-dict JSON. Returns ``{}`` when ``allow_empty=True`` and the
    body is empty or zero-length.
    """
    raw_body = read_request_body(handler, max_bytes=max_bytes, allow_empty=allow_empty)

    if not raw_body.strip():
        if allow_empty:
            return {}
        raise ValueError("Empty request body")

    body = json.loads(raw_body.decode("utf-8"))
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object")
    return body


def is_socket_disconnected(sock: Any) -> bool:
    """Non-blocking check whether a peer has closed or reset a TCP socket."""
    if not isinstance(sock, socket.socket):
        return False
    try:
        fd = sock.fileno()
    except (OSError, ValueError):
        return True
    if fd < 0:
        return True
    try:
        readable, _, exceptional = select.select([sock], [], [sock], 0.0)
    except (OSError, ValueError):
        return True
    if exceptional:
        return True
    if readable:
        try:
            peek = sock.recv(1, socket.MSG_PEEK)
            if peek == b"":
                return True
        except BlockingIOError:
            return False
        except (OSError, ValueError):
            return True
    return False


def close_http_connection_immediately(conn: Any, resp: Any = None) -> None:
    """Force-close an upstream http.client connection + response so peer sees EOF/RST immediately."""
    sock = getattr(conn, "sock", None) if conn is not None else None
    if sock is None and resp is not None:
        fp = getattr(resp, "fp", None)
        sock = getattr(fp, "raw", None)
        if sock is not None:
            sock = getattr(sock, "_sock", None)
    if sock is not None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass
    if resp is not None:
        try:
            resp.close()
        except Exception:
            pass
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass


class ClientDisconnectMonitor:
    """Background watcher that signals ``cancel_event`` (and optional callback) on client disconnect."""

    def __init__(
        self,
        sock: Any,
        cancel_event: Optional[threading.Event] = None,
        *,
        on_disconnect: Optional[Callable[[], None]] = None,
        poll_s: float = 0.05,
    ) -> None:
        self._sock = sock if isinstance(sock, socket.socket) else None
        self.cancel_event = cancel_event if cancel_event is not None else threading.Event()
        self._on_disconnect = on_disconnect
        self._poll_s = max(0.01, float(poll_s))
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _run(self) -> None:
        sock = self._sock
        if sock is None:
            return
        while not self._stop_event.is_set() and not self.cancel_event.is_set():
            try:
                if sock.fileno() < 0:
                    break
                readable, _, exceptional = select.select([sock], [], [sock], self._poll_s)
            except (OSError, ValueError):
                if not self._stop_event.is_set():
                    self._trigger()
                return
            if self._stop_event.is_set():
                return
            if exceptional:
                self._trigger()
                return
            if readable:
                try:
                    peek = sock.recv(1, socket.MSG_PEEK)
                except BlockingIOError:
                    continue
                except (OSError, ValueError):
                    if not self._stop_event.is_set():
                        self._trigger()
                    return
                if peek == b"":
                    self._trigger()
                    return
                # Unexpected unread client bytes (e.g. pipelined request); avoid busy-spinning.
                self._stop_event.wait(self._poll_s)

    def _trigger(self) -> None:
        self.cancel_event.set()
        cb = self._on_disconnect
        if cb is not None:
            try:
                cb()
            except Exception:
                pass

    def __enter__(self) -> "ClientDisconnectMonitor":
        if self._sock is not None:
            try:
                if self._sock.fileno() >= 0:
                    self._thread = threading.Thread(
                        target=self._run,
                        name="zako-disconnect-watch",
                        daemon=True,
                    )
                    self._thread.start()
            except (OSError, ValueError):
                pass
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.25)
        self._thread = None
