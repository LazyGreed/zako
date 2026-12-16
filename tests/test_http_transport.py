"""Focused regressions for HTTP framing, CORS and GPU sampling."""
import io
import subprocess
import sys
from email.message import Message
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engines/zako/tools"))
from zako_serving import http_transport as transport, telemetry


@pytest.mark.parametrize("headers", [
    [("Content-Length","2"),("Content-Length","3")],
    [("Content-Length","2"),("Content-Length","2")],
    [("Content-Length","2, 2")],
    [("Content-Length","+2")],
    [("Transfer-Encoding","chunked"),("Content-Length","2")],
    [("Transfer-Encoding","")],
    [("Transfer-Encoding","chunked, chunked")],
    [("Transfer-Encoding","chunked"),("Transfer-Encoding","chunked")],
    [("Transfer-Encoding","gzip")],
    [("Transfer-Encoding","gzip, chunked")],
])
def test_ambiguous_framing_closes_without_consuming(headers):
    h = Message()
    for k,v in headers:
        h[k] = v
    handler = SimpleNamespace(headers=h,rfile=io.BytesIO(b"{}"),close_connection=False)
    with pytest.raises(ValueError):
        transport.read_json_body(handler)
    assert handler.close_connection and handler.rfile.tell() == 0
    handler._body_consumed = False
    handler.close_connection = False
    transport.drain_request_body(handler)
    assert handler.close_connection and handler.rfile.tell() == 0


def test_validate_request_framing_status_codes():
    def _check(hdrs):
        h = Message()
        for k, v in hdrs:
            h[k] = v
        errors = []
        handler = SimpleNamespace(
            headers=h,
            close_connection=False,
            send_error=lambda code, msg="": errors.append((code, msg)),
        )
        ok = transport.validate_request_framing(handler)
        return ok, handler.close_connection, errors

    assert _check([("Transfer-Encoding", "chunked")]) == (True, False, [])
    assert _check([("Transfer-Encoding", "Chunked")]) == (True, False, [])
    assert _check([("Content-Length", "12")]) == (True, False, [])

    ok, closed, errs = _check([("Transfer-Encoding", "chunked"), ("Content-Length", "2")])
    assert not ok and closed and errs[0][0] == 400

    ok, closed, errs = _check([("Transfer-Encoding", "chunked, chunked")])
    assert not ok and closed and errs[0][0] == 400

    ok, closed, errs = _check([("Transfer-Encoding", "gzip")])
    assert not ok and closed and errs[0][0] == 501

    ok, closed, errs = _check([("Transfer-Encoding", "gzip, chunked")])
    assert not ok and closed and errs[0][0] == 501


def test_chunked_json_body_with_extensions_trailers_and_keepalive():
    h = Message()
    h["Transfer-Encoding"] = "Chunked"
    wire = (
        b'7;ext=1;foo="bar"\r\n'
        b'{"hello'
        b"\r\n"
        b"B ; another=val\r\n"
        b'": "world"}'
        b"\r\n"
        b"0;final=yes\r\n"
        b"X-Checksum: deadbeef\r\n"
        b"X-Trace-Id: 42\r\n"
        b"\r\n"
        b"NEXT_REQUEST"
    )
    handler = SimpleNamespace(headers=h, rfile=io.BytesIO(wire), close_connection=False)
    parsed = transport.read_json_body(handler)
    assert parsed == {"hello": "world"}
    assert handler._body_consumed is True
    assert handler.close_connection is False
    # Next pipelined/keep-alive request bytes remain untouched
    assert handler.rfile.read() == b"NEXT_REQUEST"


def test_chunked_empty_body_respects_allow_empty():
    h = Message()
    h["Transfer-Encoding"] = "chunked"
    handler = SimpleNamespace(headers=h, rfile=io.BytesIO(b"0\r\n\r\n"), close_connection=False)
    assert transport.read_json_body(handler, allow_empty=True) == {}
    assert handler.close_connection is False

    handler2 = SimpleNamespace(headers=h, rfile=io.BytesIO(b"0\r\n\r\n"), close_connection=False)
    with pytest.raises(ValueError, match="Empty request body"):
        transport.read_json_body(handler2, allow_empty=False)


def test_chunked_enforces_max_bytes_limit():
    h = Message()
    h["Transfer-Encoding"] = "chunked"
    # First chunk 6 bytes, second chunk 6 bytes -> exceeds max_bytes=10
    wire = b"6\r\n123456\r\n6\r\n789012\r\n0\r\n\r\n"
    handler = SimpleNamespace(headers=h, rfile=io.BytesIO(wire), close_connection=False)
    with pytest.raises(ValueError, match="exceeds maximum size"):
        transport.read_request_body(handler, max_bytes=10)
    assert handler.close_connection is True


def test_chunked_drain_respects_limit_and_alignment():
    h = Message()
    h["Transfer-Encoding"] = "chunked"
    wire = b"4\r\nbody\r\n0\r\n\r\nTAIL"
    handler = SimpleNamespace(headers=h, rfile=io.BytesIO(wire), close_connection=False)
    transport.drain_request_body(handler, max_drain_bytes=16)
    assert handler.close_connection is False
    assert handler.rfile.read() == b"TAIL"

    handler_big = SimpleNamespace(headers=h, rfile=io.BytesIO(wire), close_connection=False)
    transport.drain_request_body(handler_big, max_drain_bytes=2)
    assert handler_big.close_connection is True


@pytest.mark.parametrize("bad_wire", [
    b"5\nhello\r\n0\r\n\r\n",           # bare LF on size line
    b"5\r\nhello\n0\r\n\r\n",           # bare LF on data terminator
    b"5\r\nhell",                       # truncated chunk data
    b"+5\r\nhello\r\n0\r\n\r\n",        # signed chunk size
    b"0x5\r\nhello\r\n0\r\n\r\n",       # 0x prefix
    b"5\r\nhello\r\n0\r\n",             # missing terminating CRLF
    b"5\r\nhello\r\n0\r\nBadTrailer\r\n\r\n",  # malformed trailer without colon
])
def test_chunked_rejects_malformed_wire_framing(bad_wire):
    h = Message()
    h["Transfer-Encoding"] = "chunked"
    handler = SimpleNamespace(headers=h, rfile=io.BytesIO(bad_wire), close_connection=False)
    with pytest.raises(ValueError):
        transport.read_request_body(handler)
    assert handler.close_connection is True


def test_inference_cors_is_explicit_and_not_for_admin(monkeypatch):
    monkeypatch.setenv("ZAKO_CORS_ORIGINS", "https://client.example")
    headers = []
    handler = SimpleNamespace(headers={"Origin":"https://client.example"},
                              path="/v1/models",send_header=lambda k,v:headers.append((k,v)))
    transport.send_inference_cors(handler)
    assert ("Access-Control-Allow-Origin","https://client.example") in headers
    assert not any(k == "Access-Control-Allow-Credentials" for k,v in headers)
    headers.clear()
    handler.path="/admin/api/summary"
    transport.send_inference_cors(handler)
    assert not headers
    handler.path="/v1/models"
    handler.headers={"Origin":"https://other.example"}
    transport.send_inference_cors(handler)
    assert not any(k == "Access-Control-Allow-Origin" for k,v in headers)


def test_gpu_failure_keeps_last_successful_sample(monkeypatch):
    monkeypatch.setattr(telemetry,"_GPU_CACHE", [{"index":0,"name":"fixture"}])
    monkeypatch.setattr(telemetry,"_GPU_CACHE_TS", 100.0)
    monkeypatch.setattr(telemetry,"_GPU_FAILED_AT",0.0)
    monkeypatch.setattr(telemetry,"_GPU_REFRESHING",False)
    monkeypatch.setattr(telemetry.time,"monotonic",lambda:103.0)
    def timeout(*args,**kwargs):
        raise subprocess.TimeoutExpired("nvidia-smi",1.5)
    monkeypatch.setattr(telemetry.subprocess,"run",timeout)
    samples = telemetry._query_nvidia_gpus()
    assert samples[0]["name"] == "fixture"
    assert samples[0]["sample_stale"] and samples[0]["sample_age_s"] == 3
    assert telemetry._GPU_CACHE_TS == 100.0
    assert telemetry._GPU_FAILED_AT == 103.0
    assert not telemetry._GPU_REFRESHING

def test_model_metadata_is_tenant_scoped():
    from zako_serving.model_discovery import public_model
    ctx = SimpleNamespace(allowed_models=["alpha"],eff_max_ctx=8192,
        eff_max_tokens=1024,eff_max_rpm=30,eff_max_concurrent=2)
    entry={"id":"alpha","context_window":65536,"max_output_tokens":32768,
           "max_concurrent":8,"api_key":"not-public","url":"http://internal"}
    out=public_model(entry,ctx)
    assert out["context_window"]==8192 and out["max_output_tokens"]==1024
    assert out["max_concurrent"]==2 and out["limits"]["max_requests_per_minute"]==30
    assert "api_key" not in out and "url" not in out
    assert public_model(dict(entry,id="beta"),ctx) is None
