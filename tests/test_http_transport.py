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
