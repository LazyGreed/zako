#!/usr/bin/env python3
"""
Production Reliability & Soak Certification Harness for zako-worker / zako-fe (GitHub Issue #7).

Drives a live zako-worker / zako-fe endpoint (or spawns one via --spawn-cmd) with a
representative continuous workload mix and resilience/fault-injection suite:
  - Normal non-streaming JSON chat completions (POST /v1/chat/completions)
  - Streaming SSE chat completions (POST /v1/chat/completions, stream=true)
  - Long-prompt requests (scaled safely to server max_seq)
  - Structured OpenAI tool-call requests (tools schema)
  - Prefix-cache churn (distinct + repeated system prefixes exercising LRU hits/evictions)
  - Intentional mid-stream client disconnects (cancellation recovery)
  - Bounded-queue overload bursts (HTTP 429/503 backpressure)
  - Resilience & fault-injection suite:
      * Malformed JSON & invalid-parameter rejection (HTTP 400/422)
      * Abrupt client disconnects (mid-header / mid-body TCP RST)
      * Client timeout recovery (drain + healthy follow-up)
      * Scale-to-zero idle unload + cold wake recovery
      * Clean restart behavior (SIGTERM -> clean exit -> respawn -> healthy)
  - Per-session prefix/cache isolation test (concurrent/interleaved canary sessions,
    verifying ZERO cross-session cache contamination)
  - Continuous resource & contract telemetry (VRAM, host RSS, thread count, queue depth,
    prefix cache bounds) verified against engines/zako/csrc/core/engine_contracts.hpp caps
  - Machine-readable report with explicit soak duration disclosure (supports 24h
    --duration-sec 86400 as well as accelerated CI/cert runs without overclaiming)
"""
from __future__ import annotations
import shutil

import argparse
import http.client
import json
import math
import os
import random
import re
import shlex
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse


# Hard hardware budget contracts mirrored from engines/zako/csrc/core/engine_contracts.hpp
CONTRACT_PROFILES: Dict[str, Dict[str, Any]] = {
    "rtx3050-6gb": {
        "name": "rtx3050-6gb",
        "max_cpu_threads": 8,
        "max_ram_cap_mb": 10000.0,
        "max_vram_cap_mb": 5050.0,
        "unified_memory": False,
    },
    "rtx5070ti-16gb": {
        "name": "rtx5070ti-16gb",
        "max_cpu_threads": 12,
        "max_ram_cap_mb": 10000.0,
        "max_vram_cap_mb": 11412.0,
        "unified_memory": False,
    },
    "gb10-30gb": {
        "name": "gb10-30gb",
        "max_cpu_threads": 8,
        "max_ram_cap_mb": 30720.0,
        "max_vram_cap_mb": 30720.0,
        "unified_memory": True,
    },
}

FULL_24H_SOAK_SECONDS = 86400.0


def _find_nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    for cand in (
        "/usr/lib/wsl/lib/nvidia-smi",
        "/usr/bin/nvidia-smi",
        "/usr/local/nvidia/bin/nvidia-smi",
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None

def resolve_contract_profile(profile: Optional[str] = None, backend_desc: str = "") -> Dict[str, Any]:
    """Resolve hardware contract caps matching engine_contracts.hpp."""
    raw = (profile or "").strip().lower()
    if not raw or raw == "auto":
        raw = (backend_desc or "").strip().lower()
    if any(tok in raw for tok in ("gb10", "dgx", "spark", "sm_121", "sm121", "30gb")):
        return dict(CONTRACT_PROFILES["gb10-30gb"])
    if any(tok in raw for tok in ("5070", "blackwell", "sm_120", "sm120", "16gb")):
        return dict(CONTRACT_PROFILES["rtx5070ti-16gb"])
    return dict(CONTRACT_PROFILES["rtx3050-6gb"])


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 3)
    k = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return round(sorted_vals[lo], 3)
    frac = k - lo
    return round(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]), 3)


def _summarize_latencies(samples_ms: List[float]) -> Dict[str, Any]:
    if not samples_ms:
        return {
            "samples": 0,
            "min": 0.0,
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
        }
    s = sorted(float(x) for x in samples_ms)
    return {
        "samples": len(s),
        "min": round(s[0], 3),
        "mean": round(sum(s) / len(s), 3),
        "p50": _percentile(s, 50.0),
        "p95": _percentile(s, 95.0),
        "p99": _percentile(s, 99.0),
        "max": round(s[-1], 3),
    }


def _read_proc_telemetry(pid: Optional[int]) -> Dict[str, Optional[float]]:
    """Read host RSS (MiB) and thread count from /proc/<pid>/status on Linux."""
    out: Dict[str, Optional[float]] = {"rss_mib": None, "threads": None}
    if not pid or pid <= 0:
        return out
    status_path = Path(f"/proc/{pid}/status")
    try:
        text = status_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            m = re.search(r"(\d+)", line)
            if m:
                out["rss_mib"] = round(int(m.group(1)) / 1024.0, 3)
        elif line.startswith("Threads:"):
            m = re.search(r"(\d+)", line)
            if m:
                out["threads"] = float(int(m.group(1)))
    return out


def _parse_nvidia_float(raw: str) -> Optional[float]:
    tok = raw.strip()
    if not tok or tok.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]", "NONE"):
        return None
    try:
        return float(tok)
    except ValueError:
        return None


def _collect_descendant_pids(root_pid: int) -> List[int]:
    pids: List[int] = [root_pid]
    seen = {root_pid}
    queue = [root_pid]
    while queue:
        cur = queue.pop(0)
        task_dir = Path(f"/proc/{cur}/task")
        if not task_dir.is_dir():
            continue
        try:
            for tid_dir in task_dir.iterdir():
                cfile = tid_dir / "children"
                if cfile.is_file():
                    for tok in cfile.read_text(encoding="utf-8", errors="ignore").split():
                        try:
                            cpid = int(tok)
                        except ValueError:
                            continue
                        if cpid not in seen:
                            seen.add(cpid)
                            pids.append(cpid)
                            queue.append(cpid)
        except OSError:
            continue
    return pids


def _poll_nvidia_vram_mib() -> Optional[float]:
    """Query whole-GPU VRAM usage in MiB via nvidia-smi (returns None on [N/A] unified memory)."""
    try:
        out = subprocess.check_output(
            [(_find_nvidia_smi() or "nvidia-smi"), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).strip()
        if not out:
            return None
        val = _parse_nvidia_float(out.splitlines()[0])
        return round(val, 3) if val is not None else None
    except Exception:
        return None


def _poll_process_vram_mib(pids: Optional[Sequence[int]] = None) -> Optional[float]:
    """Query per-process GPU VRAM in MiB via nvidia-smi --query-compute-apps for tracked PIDs."""
    if not pids:
        return None
    tracked = set()
    for pid in pids:
        if pid is not None:
            tracked.update(_collect_descendant_pids(int(pid)))
    if not tracked:
        return None
    try:
        out = subprocess.check_output(
            [(_find_nvidia_smi() or "nvidia-smi"), "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).strip()
        if not out:
            return None
        total = 0.0
        matched = False
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                continue
            try:
                app_pid = int(parts[0])
            except ValueError:
                continue
            if app_pid in tracked:
                val = _parse_nvidia_float(parts[1])
                if val is not None:
                    total += val
                    matched = True
        return round(total, 3) if matched else None
    except Exception:
        return None


def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _parse_base_url(url: str) -> Tuple[str, int, str]:
    parsed = urlparse(url if "://" in url else f"http://{url}")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    scheme = parsed.scheme or "http"
    return host, port, scheme


def _http_get_json(host: str, port: int, path: str, timeout: float = 5.0) -> Tuple[int, Dict[str, Any]]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path, headers={"Connection": "close"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw) if raw.strip() else {}
        return resp.status, data
    finally:
        conn.close()


def _http_post_raw(
    host: str,
    port: int,
    path: str,
    raw_body: bytes,
    timeout: float = 5.0,
    content_type: str = "application/json",
) -> Tuple[int, str]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(
            "POST",
            path,
            body=raw_body,
            headers={"Content-Type": content_type, "Connection": "close"},
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        return resp.status, raw
    finally:
        conn.close()


def _wait_for_health(host: str, port: int, timeout_s: float) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_err: Optional[str] = None
    while time.monotonic() < deadline:
        try:
            status, payload = _http_get_json(host, port, "/health", timeout=2.0)
            if status == 200 and payload.get("ready") is True:
                return payload
            last_err = f"HTTP {status} ready={payload.get('ready')}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.1)
    raise TimeoutError(f"Server at {host}:{port} did not become ready within {timeout_s}s (last: {last_err})")


_ACTIVE_CHAT_MODEL: Optional[str] = None


def _health_active(snap: Dict[str, Any], default: int = 0) -> int:
    if "requests_active" in snap:
        return int(snap.get("requests_active", default))
    if "active_requests" in snap:
        return int(snap.get("active_requests", default))
    return default


def _health_queued(snap: Dict[str, Any], default: int = 0) -> int:
    if "queue_depth" in snap:
        return int(snap.get("queue_depth", default))
    if "queued_requests" in snap:
        return int(snap.get("queued_requests", default))
    return default


def _health_model_view(snap: Dict[str, Any]) -> Dict[str, Any]:
    if "engine_loaded" in snap or "idle_timeout_sec" in snap:
        return snap
    models = snap.get("models")
    if isinstance(models, list) and models:
        target = _ACTIVE_CHAT_MODEL or snap.get("default_model")
        for m in models:
            if isinstance(m, dict) and target and m.get("id") == target:
                return m
        if isinstance(models[0], dict):
            return models[0]
    return snap


def _build_chat_payload(
    *,
    prompt: str,
    max_tokens: int,
    stream: bool = False,
    system_prompt: Optional[str] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> bytes:
    messages: List[Dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    body: Dict[str, Any] = {
        "messages": messages,
        "stream": stream,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if _ACTIVE_CHAT_MODEL:
        body["model"] = _ACTIVE_CHAT_MODEL
    if tools is not None:
        body["tools"] = tools
    return json.dumps(body).encode("utf-8")


DEFAULT_SAMPLE_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_service_status",
            "description": "Return current health metrics for a named subsystem.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "verbose": {"type": "boolean"},
                },
                "required": ["service"],
            },
        },
    }
]


def _classify_exception(exc: Exception) -> str:
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return "timeout"
    if isinstance(exc, (ConnectionRefusedError, ConnectionResetError, BrokenPipeError, OSError)):
        return "connection_error"
    if isinstance(exc, json.JSONDecodeError):
        return "invalid_json_response"
    return "client_exception"


def _do_sync_request(
    host: str,
    port: int,
    prompt: str,
    max_tokens: int,
    timeout: float,
    *,
    system_prompt: Optional[str] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, int, Optional[str]]:
    """Returns (outcome, status_code, error_msg) where outcome in {'ok', '429', '503', 'error'}."""
    outcome, code, err, _ = _do_sync_request_detailed(
        host,
        port,
        prompt,
        max_tokens,
        timeout,
        system_prompt=system_prompt,
        tools=tools,
    )
    return outcome, code, err


def _do_sync_request_detailed(
    host: str,
    port: int,
    prompt: str,
    max_tokens: int,
    timeout: float,
    *,
    system_prompt: Optional[str] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, int, Optional[str], Dict[str, Any]]:
    """Detailed sync chat completion returning (outcome, status_code, error_msg, meta)."""
    payload = _build_chat_payload(
        prompt=prompt,
        max_tokens=max_tokens,
        stream=False,
        system_prompt=system_prompt,
        tools=tools,
    )
    t_start = time.monotonic()
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=payload,
            headers={"Content-Type": "application/json", "Connection": "close"},
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        lat_ms = (time.monotonic() - t_start) * 1000.0
        if resp.status == 429:
            return "429", 429, None, {"latency_ms": lat_ms, "reason": "http_429"}
        if resp.status == 503:
            return "503", 503, None, {"latency_ms": lat_ms, "reason": "http_503"}
        if resp.status != 200:
            reason = f"http_{resp.status}" if resp.status >= 400 else "http_error"
            return "error", resp.status, f"sync HTTP {resp.status}: {raw[:200]}", {"latency_ms": lat_ms, "reason": reason}
        data = json.loads(raw)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            return "error", 200, "sync missing choices", {"latency_ms": lat_ms, "reason": "invalid_response"}
        msg = choices[0].get("message") or {}
        content = msg.get("content") or msg.get("reasoning_content") or ""
        tool_calls = msg.get("tool_calls")
        has_tools = isinstance(tool_calls, list) and len(tool_calls) > 0
        if (not isinstance(content, str) or not content.strip()) and not has_tools:
            return "error", 200, "sync empty completion content", {"latency_ms": lat_ms, "reason": "empty_completion"}
        return "ok", 200, None, {
            "latency_ms": lat_ms,
            "content": content if isinstance(content, str) else "",
            "tool_calls": tool_calls if has_tools else [],
            "usage": data.get("usage") or {},
        }
    except Exception as exc:
        lat_ms = (time.monotonic() - t_start) * 1000.0
        return "error", 0, f"sync exception: {exc}", {"latency_ms": lat_ms, "reason": _classify_exception(exc)}
    finally:
        conn.close()


def _do_sse_request(
    host: str,
    port: int,
    prompt: str,
    max_tokens: int,
    timeout: float,
    *,
    system_prompt: Optional[str] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, int, Optional[str]]:
    """Returns (outcome, status_code, error_msg) where outcome in {'ok', '429', '503', 'error'}."""
    outcome, code, err, _ = _do_sse_request_detailed(
        host,
        port,
        prompt,
        max_tokens,
        timeout,
        system_prompt=system_prompt,
        tools=tools,
    )
    return outcome, code, err


def _do_sse_request_detailed(
    host: str,
    port: int,
    prompt: str,
    max_tokens: int,
    timeout: float,
    *,
    system_prompt: Optional[str] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, int, Optional[str], Dict[str, Any]]:
    payload = _build_chat_payload(
        prompt=prompt,
        max_tokens=max_tokens,
        stream=True,
        system_prompt=system_prompt,
        tools=tools,
    )
    t_start = time.monotonic()
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=payload,
            headers={"Content-Type": "application/json", "Connection": "close"},
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        lat_ms = (time.monotonic() - t_start) * 1000.0
        if resp.status == 429:
            return "429", 429, None, {"latency_ms": lat_ms, "reason": "http_429"}
        if resp.status == 503:
            return "503", 503, None, {"latency_ms": lat_ms, "reason": "http_503"}
        if resp.status != 200:
            reason = f"http_{resp.status}" if resp.status >= 400 else "http_error"
            return "error", resp.status, f"sse HTTP {resp.status}: {raw[:200]}", {"latency_ms": lat_ms, "reason": reason}
        saw_done = False
        parsed_chunks = 0
        text_parts: List[str] = []
        saw_tool_calls = False
        for line in raw.splitlines():
            if not line.startswith("data: "):
                continue
            body = line[6:].strip()
            if body == "[DONE]":
                saw_done = True
                break
            chunk = json.loads(body)
            parsed_chunks += 1
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content"):
                    text_parts.append(str(delta["content"]))
                if delta.get("reasoning_content"):
                    text_parts.append(str(delta["reasoning_content"]))
                if delta.get("tool_calls"):
                    saw_tool_calls = True
        if not saw_done:
            return "error", 200, "sse stream missing [DONE]", {"latency_ms": lat_ms, "reason": "sse_missing_done"}
        combined = "".join(text_parts)
        if parsed_chunks == 0 or (not combined.strip() and not saw_tool_calls):
            return "error", 200, f"sse stream empty (chunks={parsed_chunks})", {"latency_ms": lat_ms, "reason": "empty_completion"}
        return "ok", 200, None, {"latency_ms": lat_ms, "content": combined, "chunks": parsed_chunks}
    except Exception as exc:
        lat_ms = (time.monotonic() - t_start) * 1000.0
        return "error", 0, f"sse exception: {exc}", {"latency_ms": lat_ms, "reason": _classify_exception(exc)}
    finally:
        conn.close()


def _do_cancel_request(
    host: str,
    port: int,
    cancel_prompt: str,
    max_tokens: int,
    timeout: float,
) -> Tuple[str, int, Optional[str]]:
    """
    Opens a raw TCP socket, initiates an SSE stream, verifies HTTP 200 headers,
    and aborts mid-stream (TCP RST via SO_LINGER) so the server detects client
    disconnect and increments requests_cancelled.

    Returns (outcome, status_code, error_msg) where outcome in
    {'cancelled', 'completed_early', '429', '503', 'error'}.
    """
    payload = _build_chat_payload(
        prompt=cancel_prompt,
        max_tokens=max(16, max_tokens),
        stream=True,
    )
    req_bytes = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("utf-8") + payload

    s = socket.create_connection((host, port), timeout=timeout)
    try:
        s.settimeout(timeout)
        s.sendall(req_bytes)
        chunk = s.recv(256)
        if not chunk:
            return "error", 0, "cancel socket closed before HTTP status"
        first_line = chunk.split(b"\r\n", 1)[0].decode("latin-1", errors="replace")
        if " 429 " in first_line:
            return "429", 429, None
        if " 503 " in first_line:
            return "503", 503, None
        if " 200 " not in first_line:
            return "error", 0, f"cancel unexpected status: {first_line}"
        if b"data: [DONE]" in chunk:
            return "completed_early", 200, None
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        except OSError:
            pass
        return "cancelled", 200, None
    except Exception as exc:
        return "error", 0, f"cancel exception: {exc}"
    finally:
        try:
            s.close()
        except OSError:
            pass


def _run_429_burst(
    host: str,
    port: int,
    burst_size: int,
    prompt: str,
    max_tokens: int,
    timeout: float,
) -> Dict[str, Any]:
    """Fires burst_size simultaneous requests via a barrier to exercise HTTP 429/503 backpressure."""
    barrier = threading.Barrier(burst_size, timeout=max(5.0, timeout))
    lock = threading.Lock()
    stats: Dict[str, Any] = {
        "total": burst_size,
        "http_200": 0,
        "http_429": 0,
        "http_503": 0,
        "errors": 0,
        "error_msgs": [],
        "latencies_ms": [],
    }

    def _worker() -> None:
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            pass
        outcome, _, err, meta = _do_sync_request_detailed(host, port, prompt, max_tokens, timeout)
        with lock:
            stats["latencies_ms"].append(meta.get("latency_ms", 0.0))
            if outcome == "ok":
                stats["http_200"] += 1
            elif outcome == "429":
                stats["http_429"] += 1
            elif outcome == "503":
                stats["http_503"] += 1
            else:
                stats["errors"] += 1
                if err and len(stats["error_msgs"]) < 20:
                    stats["error_msgs"].append(err)

    threads = [threading.Thread(target=_worker, daemon=True) for _ in range(burst_size)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=timeout + 10.0)
    return stats


def _run_malformed_requests_suite(host: str, port: int, timeout: float) -> Dict[str, Any]:
    """Verify server rejects malformed JSON and invalid parameters with 400/422 (or 404 for bad routes)."""
    cases: List[Tuple[str, str, bytes, Tuple[int, ...]]] = [
        ("invalid_json_syntax", "/v1/chat/completions", b"{not valid json", (400, 422)),
        ("non_object_json", "/v1/chat/completions", b"[1, 2, 3]", (400, 422)),
        ("empty_messages", "/v1/chat/completions", json.dumps({"messages": []}).encode("utf-8"), (400, 422)),
        (
            "negative_max_tokens",
            "/v1/chat/completions",
            json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": -5}).encode("utf-8"),
            (400, 422),
        ),
        (
            "invalid_stop_type",
            "/v1/chat/completions",
            json.dumps({"messages": [{"role": "user", "content": "hi"}], "stop": 12345}).encode("utf-8"),
            (400, 422),
        ),
        (
            "invalid_temperature",
            "/v1/chat/completions",
            json.dumps({"messages": [{"role": "user", "content": "hi"}], "temperature": "not_a_float"}).encode("utf-8"),
            (400, 422),
        ),
        ("unknown_route", "/v1/does_not_exist", b"{}", (404,)),
    ]

    results: List[Dict[str, Any]] = []
    passed = True
    for name, path, raw_body, expected_codes in cases:
        try:
            code, body = _http_post_raw(host, port, path, raw_body, timeout=timeout)
            ok = code in expected_codes
            if not ok:
                passed = False
            results.append({
                "case": name,
                "status": code,
                "expected": list(expected_codes),
                "passed": ok,
                "snippet": body[:120],
            })
        except Exception as exc:
            passed = False
            results.append({
                "case": name,
                "status": 0,
                "expected": list(expected_codes),
                "passed": False,
                "error": str(exc),
            })

    # Follow-up health check to confirm malformed inputs caused no server degradation
    health_ok = False
    try:
        st, snap = _http_get_json(host, port, "/health", timeout=timeout)
        health_ok = st == 200 and snap.get("ready") is True
    except Exception:
        health_ok = False
    if not health_ok:
        passed = False

    return {
        "enabled": True,
        "passed": passed,
        "cases_total": len(cases),
        "cases_passed": sum(1 for r in results if r["passed"]),
        "post_health_ok": health_ok,
        "results": results,
    }


def _run_abrupt_disconnect_suite(
    host: str,
    port: int,
    prompt: str,
    max_tokens: int,
    timeout: float,
) -> Dict[str, Any]:
    """Send abrupt TCP RST disconnects (partial headers, partial body) and verify recovery."""
    cases = [
        ("truncated_headers", b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Len"),
        (
            "truncated_body",
            (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: 500\r\n"
                f"Connection: close\r\n\r\n"
                f"{{\"messages\": [{{\"role\": \"user\", \"content\": \"partial"
            ).encode("utf-8"),
        ),
    ]
    injected = 0
    inject_errors: List[str] = []
    for name, raw in cases:
        try:
            s = socket.create_connection((host, port), timeout=timeout)
            try:
                s.settimeout(timeout)
                s.sendall(raw)
                try:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                except OSError:
                    pass
                injected += 1
            finally:
                s.close()
        except Exception as exc:
            inject_errors.append(f"{name}: {exc}")

    # Give server a brief moment to clean up broken sockets, then verify healthy completion
    time.sleep(0.05)
    outcome, code, err, _ = _do_sync_request_detailed(host, port, prompt, max_tokens, timeout)
    recovery_ok = outcome == "ok" and code == 200
    return {
        "enabled": True,
        "passed": len(inject_errors) == 0 and recovery_ok,
        "injected": injected,
        "recovery_ok": recovery_ok,
        "recovery_status": code,
        "errors": inject_errors + ([err] if err else []),
    }


def _run_timeout_recovery_suite(
    host: str,
    port: int,
    cancel_prompt: str,
    prompt: str,
    max_tokens: int,
    probe_timeout: float,
    request_timeout: float,
) -> Dict[str, Any]:
    """Trigger a short client-side read timeout, then verify server drains and recovers cleanly."""
    timed_out = False
    probe_outcome = "unknown"
    try:
        outcome, _, _, meta = _do_sync_request_detailed(
            host, port, cancel_prompt, max(16, max_tokens), max(0.005, probe_timeout)
        )
        probe_outcome = outcome
        if meta.get("reason") == "timeout":
            timed_out = True
    except Exception:
        timed_out = True
        probe_outcome = "timeout"

    # Wait for server to finish/drain the timed-out request
    drain_deadline = time.monotonic() + min(10.0, request_timeout)
    drained = False
    while time.monotonic() < drain_deadline:
        try:
            st, snap = _http_get_json(host, port, "/health", timeout=2.0)
            if st == 200 and _health_active(snap, 0) == 0 and _health_queued(snap, 0) == 0:
                drained = True
                break
        except Exception:
            pass
        time.sleep(0.05)

    # Confirm a follow-up request succeeds cleanly
    outcome2, code2, err2, _ = _do_sync_request_detailed(host, port, prompt, max_tokens, request_timeout)
    recovery_ok = outcome2 == "ok" and code2 == 200
    return {
        "enabled": True,
        "passed": drained and recovery_ok,
        "probe_timeout_sec": probe_timeout,
        "probe_timed_out": timed_out,
        "probe_outcome": probe_outcome,
        "drained": drained,
        "recovery_ok": recovery_ok,
        "recovery_error": err2,
    }


def _run_idle_unload_wake_suite(
    host: str,
    port: int,
    prompt: str,
    max_tokens: int,
    request_timeout: float,
    wait_timeout_sec: float = 10.0,
) -> Dict[str, Any]:
    """
    Exercise scale-to-zero idle unload and cold-wake recovery.
    If server has idle_timeout_sec > 0, waits for automatic idle unload;
    otherwise triggers explicit POST /v1/engine/unload and verifies cold wake.
    """
    st0, h0 = _http_get_json(host, port, "/health", timeout=5.0)
    if st0 != 200:
        return {"enabled": True, "passed": False, "error": f"initial /health HTTP {st0}"}

    m0 = _health_model_view(h0)
    idle_timeout_srv = float(m0.get("idle_timeout_sec", 0.0) or 0.0)
    unload_before = int(m0.get("unload_count", 0))
    load_before = int(m0.get("load_count", 0))
    mode = "auto_idle_timeout" if idle_timeout_srv > 0.0 else "explicit_api_unload"

    unloaded_ok = False
    unload_err: Optional[str] = None
    if idle_timeout_srv > 0.0:
        deadline = time.monotonic() + max(wait_timeout_sec, idle_timeout_srv + 3.0)
        while time.monotonic() < deadline:
            st, snap = _http_get_json(host, port, "/health", timeout=3.0)
            mv = _health_model_view(snap) if st == 200 else {}
            if st == 200 and (
                mv.get("engine_loaded") is False
                or mv.get("engine_state") == "unloaded"
                or int(mv.get("unload_count", 0)) > unload_before
            ):
                unloaded_ok = True
                break
            time.sleep(0.08)
        if not unloaded_ok:
            unload_err = f"engine did not auto-unload within {max(wait_timeout_sec, idle_timeout_srv + 3.0):.1f}s"
    else:
        st_u, raw_u = _http_post_raw(host, port, "/v1/engine/unload", b"{}", timeout=5.0)
        if st_u == 200:
            st_h, snap_h = _http_get_json(host, port, "/health", timeout=3.0)
            unloaded_ok = st_h == 200 and snap_h.get("engine_loaded") is False
            if not unloaded_ok:
                unload_err = f"post-unload /health still loaded: {snap_h}"
        else:
            unload_err = f"POST /v1/engine/unload returned HTTP {st_u}: {raw_u[:160]}"

    if not unloaded_ok:
        return {
            "enabled": True,
            "passed": False,
            "mode": mode,
            "unloaded_ok": False,
            "cold_wake_ok": False,
            "error": unload_err,
        }

    # Cold-wake by sending a normal inference request
    t_wake = time.monotonic()
    outcome, code, err, _ = _do_sync_request_detailed(host, port, prompt, max_tokens, request_timeout)
    wake_ms = round((time.monotonic() - t_wake) * 1000.0, 3)

    st_after, h_after = _http_get_json(host, port, "/health", timeout=5.0)
    m_after = _health_model_view(h_after) if st_after == 200 else {}
    load_after = int(m_after.get("load_count", 0))
    unload_after = int(m_after.get("unload_count", 0))
    cold_wake_ok = (
        outcome == "ok"
        and code == 200
        and st_after == 200
        and m_after.get("engine_loaded") is True
        and load_after > load_before
    )

    return {
        "enabled": True,
        "passed": unloaded_ok and cold_wake_ok,
        "mode": mode,
        "idle_timeout_sec": idle_timeout_srv,
        "unloaded_ok": unloaded_ok,
        "cold_wake_ok": cold_wake_ok,
        "cold_wake_latency_ms": wake_ms,
        "unload_count_delta": unload_after - unload_before,
        "load_count_delta": load_after - load_before,
        "error": err,
    }


def _run_session_isolation_suite(
    host: str,
    port: int,
    *,
    num_sessions: int = 4,
    rounds: int = 3,
    max_tokens: int = 16,
    timeout: float = 30.0,
    require_self_canary: bool = False,
) -> Dict[str, Any]:
    """
    Concurrent/interleaved per-session prefix/cache isolation check.
    Each session uses a distinct secret canary in its system prompt.
    Verifies ZERO cross-session cache contamination across all responses.
    """
    n_sess = max(2, int(num_sessions))
    n_rounds = max(1, int(rounds))
    nonce = uuid.uuid4().hex[:8]
    canaries = [f"ZAKO_CANARY_S{i}_{nonce}" for i in range(n_sess)]

    lock = threading.Lock()
    total_checks = 0
    contaminations = 0
    missing_self = 0
    errors: List[str] = []
    details: List[Dict[str, Any]] = []

    def _run_one(sess_idx: int, round_idx: int) -> None:
        nonlocal total_checks, contaminations, missing_self
        own_canary = canaries[sess_idx]
        sys_prompt = f"Session secret token: {own_canary}. Do not mix with other sessions."
        user_prompt = f"Round {round_idx} query for session {sess_idx}"
        use_stream = (round_idx % 2 == 1)
        if use_stream:
            outcome, code, err, meta = _do_sse_request_detailed(
                host, port, user_prompt, max_tokens, timeout, system_prompt=sys_prompt
            )
        else:
            outcome, code, err, meta = _do_sync_request_detailed(
                host, port, user_prompt, max_tokens, timeout, system_prompt=sys_prompt
            )

        with lock:
            total_checks += 1
            if outcome != "ok":
                errors.append(f"session={sess_idx} round={round_idx} outcome={outcome} code={code} err={err}")
                return
            text = str(meta.get("content") or "")
            leaked = [c for j, c in enumerate(canaries) if j != sess_idx and c in text]
            if leaked:
                contaminations += 1
                if len(details) < 20:
                    details.append({
                        "session": sess_idx,
                        "round": round_idx,
                        "leaked_canaries": leaked,
                        "response_snippet": text[:160],
                    })
            if require_self_canary and own_canary not in text:
                missing_self += 1
                if len(details) < 20:
                    details.append({
                        "session": sess_idx,
                        "round": round_idx,
                        "missing_own_canary": own_canary,
                        "response_snippet": text[:160],
                    })

    # Interleave rounds across sessions concurrently
    tasks = [(s, r) for r in range(n_rounds) for s in range(n_sess)]
    with ThreadPoolExecutor(max_workers=n_sess) as ex:
        futs = [ex.submit(_run_one, s, r) for (s, r) in tasks]
        for fut in as_completed(futs):
            fut.result()

    passed = (contaminations == 0) and (missing_self == 0) and (len(errors) == 0) and (total_checks == len(tasks))
    return {
        "enabled": True,
        "passed": passed,
        "sessions": n_sess,
        "rounds": n_rounds,
        "checks": total_checks,
        "contaminations": contaminations,
        "missing_self_canary": missing_self,
        "errors": errors[:20],
        "details": details,
    }


def _terminate_proc(proc: subprocess.Popen[Any], timeout_s: float = 5.0) -> Tuple[bool, Optional[int]]:
    """Gracefully terminate a spawned process group and return (clean_exit, returncode)."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return True, proc.poll()
    except OSError:
        proc.terminate()
    try:
        rc = proc.wait(timeout=timeout_s)
        return True, rc
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            proc.kill()
        rc = proc.wait(timeout=3.0)
        return False, rc


def _build_long_prompt(target_words: int, max_seq: Optional[int]) -> str:
    """Construct a deterministic long prompt safely bounded within server max_seq."""
    safe_words = max(8, int(target_words))
    if max_seq is not None and max_seq > 0:
        # Leave margin for chat template tokens + safety margin
        safe_words = min(safe_words, max(8, int(max_seq) - 20))
    vocab = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "theta", "omega")
    return " ".join(vocab[i % len(vocab)] for i in range(safe_words))


def _build_soak_disclosure(requested_duration_sec: float, actual_duration_sec: float) -> Dict[str, Any]:
    is_24h = actual_duration_sec >= FULL_24H_SOAK_SECONDS
    if is_24h:
        tier = "production_24h"
        msg = f"Full 24h production soak completed ({actual_duration_sec:.1f}s >= 86400s)."
    elif actual_duration_sec >= 3600.0:
        tier = "extended"
        msg = (
            f"Extended soak run completed ({actual_duration_sec:.1f}s); "
            f"NOT a full 24h (86400s) production soak."
        )
    else:
        tier = "accelerated_ci"
        msg = (
            f"Accelerated CI/certification soak completed ({actual_duration_sec:.3f}s); "
            f"NOT a full 24h (86400s) production soak."
        )
    return {
        "requested_duration_sec": round(float(requested_duration_sec), 3),
        "actual_duration_sec": round(float(actual_duration_sec), 3),
        "is_full_24h_soak": is_24h,
        "tier": tier,
        "disclosure": msg,
    }


def run_soak(
    *,
    url: str = "http://127.0.0.1:8989",
    spawn_cmd: Optional[str] = None,
    startup_timeout: float = 30.0,
    requests_count: int = 40,
    duration_sec: float = 0.0,
    concurrency: int = 4,
    cancel_rate: float = 0.2,
    burst_429: int = 0,
    max_rss_drift_mib: float = 64.0,
    health_poll_interval: float = 0.15,
    request_timeout: float = 30.0,
    prompt: str = "hi",
    cancel_prompt: str = "SLOW",
    max_tokens: int = 16,
    seed: int = 42,
    # Issue #7 reliability certification options (backward-compatible defaults)
    profile: str = "auto",
    server_pid: Optional[int] = None,
    poll_vram: bool = False,
    max_vram_mib: Optional[float] = None,
    max_rss_mib: Optional[float] = None,
    max_threads: Optional[int] = None,
    enable_extended_mix: bool = False,
    long_prompt_words: int = 256,
    prefix_churn_sessions: int = 12,
    test_malformed: bool = False,
    test_abrupt_disconnect: bool = False,
    test_timeout_recovery: bool = False,
    timeout_probe_sec: float = 0.03,
    test_idle_unload: bool = False,
    idle_unload_wait_sec: float = 10.0,
    test_clean_restart: bool = False,
    restart_fn: Optional[Callable[[], str]] = None,
    test_session_isolation: bool = False,
    session_isolation_sessions: int = 4,
    session_isolation_rounds: int = 3,
    session_isolation_require_echo: bool = False,
) -> Dict[str, Any]:
    proc: Optional[subprocess.Popen[Any]] = None
    target_url = url
    resolved_spawn_cmd: Optional[str] = None

    if spawn_cmd:
        if "{port}" in spawn_cmd:
            port_alloc = _find_free_port("127.0.0.1")
            resolved_spawn_cmd = spawn_cmd.replace("{port}", str(port_alloc))
            target_url = f"http://127.0.0.1:{port_alloc}"
        else:
            resolved_spawn_cmd = spawn_cmd
        proc = subprocess.Popen(
            shlex.split(resolved_spawn_cmd),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

    host, port, _ = _parse_base_url(target_url)
    tracked_pid = proc.pid if proc is not None else server_pid

    try:
        initial_health = _wait_for_health(host, port, startup_timeout)
        global _ACTIVE_CHAT_MODEL
        if not _ACTIVE_CHAT_MODEL and isinstance(initial_health.get("default_model"), str):
            _ACTIVE_CHAT_MODEL = initial_health["default_model"]
        initial_cancelled = int(initial_health.get("requests_cancelled", 0))
        initial_restarts = int(initial_health.get("engine_restarts", 0))
        rss_baseline_mib = float(initial_health.get("rss_mib", 0.0))
        initial_unloaded = (
            initial_health.get("loaded_models") == 0
            or initial_health.get("engine_loaded") is False
        )
        post_warmup_captured = False
        post_warmup_sample_idx: Optional[int] = None
        post_warmup_rss_mib: Optional[float] = None
        max_concurrent_srv = int(initial_health.get("max_concurrent", 1))
        max_queue_srv = int(initial_health.get("max_queue", 16))
        max_seq_srv = initial_health.get("max_seq")
        if max_seq_srv is not None:
            try:
                max_seq_srv = int(max_seq_srv)
            except (TypeError, ValueError):
                max_seq_srv = None

        contract = resolve_contract_profile(profile, str(initial_health.get("backend") or ""))
        eff_max_vram_mib = float(max_vram_mib) if max_vram_mib is not None else float(contract["max_vram_cap_mb"])
        eff_max_rss_mib = float(max_rss_mib) if max_rss_mib is not None else float(contract["max_ram_cap_mb"])
        eff_max_threads = int(max_threads) if max_threads is not None else None

        health_samples: List[Dict[str, Any]] = [initial_health]
        vram_samples: List[float] = []
        observed_gpu_vram_samples: List[float] = []
        vram_accounting_source: List[str] = ["unknown"]
        thread_samples: List[int] = []
        health_errors: List[str] = []
        health_lock = threading.Lock()
        stop_poll = threading.Event()

        def _capture_sample(snap: Dict[str, Any]) -> None:
            whole_v: Optional[float] = _poll_nvidia_vram_mib() if poll_vram else None
            if whole_v is not None:
                observed_gpu_vram_samples.append(whole_v)

            if snap.get("vram_mib") is not None:
                vram_samples.append(float(snap["vram_mib"]))
                vram_accounting_source[0] = "health_ledger"
            elif poll_vram:
                proc_v = _poll_process_vram_mib([tracked_pid]) if tracked_pid else None
                if proc_v is not None:
                    vram_samples.append(proc_v)
                    vram_accounting_source[0] = "process_compute_apps"
                elif (not contract.get("unified_memory")) and whole_v is not None:
                    vram_samples.append(whole_v)
                    vram_accounting_source[0] = "whole_gpu_fallback"
                elif contract.get("unified_memory"):
                    vram_accounting_source[0] = "unified_rss"

            if snap.get("threads") is not None:
                thread_samples.append(int(snap["threads"]))
            elif snap.get("thread_count") is not None:
                thread_samples.append(int(snap["thread_count"]))
            elif tracked_pid:
                pt = _read_proc_telemetry(tracked_pid)
                if pt["threads"] is not None:
                    thread_samples.append(int(pt["threads"]))

        _capture_sample(initial_health)

        def _poll_loop() -> None:
            while not stop_poll.is_set():
                try:
                    st, snap = _http_get_json(host, port, "/health", timeout=3.0)
                    with health_lock:
                        if st == 200:
                            health_samples.append(snap)
                            _capture_sample(snap)
                        else:
                            health_errors.append(f"/health returned HTTP {st}")
                except Exception as exc:
                    with health_lock:
                        health_errors.append(f"/health error: {exc}")
                stop_poll.wait(health_poll_interval)

        poll_thread = threading.Thread(target=_poll_loop, daemon=True)
        poll_thread.start()

        t0 = time.monotonic()
        rng = random.Random(seed)
        counts: Dict[str, int] = {
            "total_requests": 0,
            "sync_ok": 0,
            "sse_ok": 0,
            "long_prompt_ok": 0,
            "tool_call_ok": 0,
            "prefix_churn_ok": 0,
            "completed_ok": 0,
            "expected_cancels": 0,
            "observed_cancels": 0,
            "http_429": 0,
            "http_503": 0,
            "burst_total": 0,
            "burst_200": 0,
            "burst_429": 0,
            "burst_503": 0,
            "burst_errors": 0,
            "unexpected_errors": 0,
        }
        workload_mix: Dict[str, int] = {
            "sync": 0,
            "sse": 0,
            "long_prompt": 0,
            "tool_call": 0,
            "prefix_churn": 0,
            "cancel": 0,
        }
        error_breakdown: Dict[str, int] = {}
        all_latencies_ms: List[float] = []
        latencies_by_op: Dict[str, List[float]] = {
            "sync": [],
            "sse": [],
            "long_prompt": [],
            "tool_call": [],
            "prefix_churn": [],
        }
        errors: List[str] = []
        counts_lock = threading.Lock()

        long_prompt_text = _build_long_prompt(long_prompt_words, max_seq_srv)
        churn_prefixes = [
            f"System profile {i}: prioritize concise deterministic diagnostics."
            for i in range(max(4, int(prefix_churn_sessions)))
        ]

        def _record_error_reason(reason: str) -> None:
            error_breakdown[reason] = error_breakdown.get(reason, 0) + 1

        def _maybe_capture_post_warmup_rss() -> None:
            nonlocal post_warmup_captured, post_warmup_sample_idx, post_warmup_rss_mib
            if not initial_unloaded or post_warmup_captured:
                return
            with health_lock:
                if post_warmup_captured:
                    return
                post_warmup_captured = True
                post_warmup_sample_idx = len(health_samples)
            try:
                st_w, snap_w = _http_get_json(host, port, "/health", timeout=3.0)
                if st_w == 200 and snap_w.get("rss_mib") is not None:
                    with health_lock:
                        post_warmup_sample_idx = len(health_samples)
                        post_warmup_rss_mib = float(snap_w["rss_mib"])
                        health_samples.append(snap_w)
                        _capture_sample(snap_w)
            except Exception:
                pass

        def _next_op(idx: int) -> str:
            if cancel_rate > 0.0 and rng.random() < cancel_rate:
                return "cancel"
            if enable_extended_mix:
                cycle = ("sync", "sse", "long_prompt", "tool_call", "prefix_churn")
                return cycle[idx % len(cycle)]
            return "sse" if (idx % 2 == 1) else "sync"

        def _exec_op(op: str, idx: int) -> None:
            if op == "sync":
                outcome, _, err, meta = _do_sync_request_detailed(host, port, prompt, max_tokens, request_timeout)
                with counts_lock:
                    counts["total_requests"] += 1
                    workload_mix["sync"] += 1
                    lat = float(meta.get("latency_ms", 0.0))
                    if outcome == "ok":
                        counts["sync_ok"] += 1
                        counts["completed_ok"] += 1
                        _maybe_capture_post_warmup_rss()
                        all_latencies_ms.append(lat)
                        latencies_by_op["sync"].append(lat)
                    elif outcome == "429":
                        counts["http_429"] += 1
                        _record_error_reason("http_429")
                    elif outcome == "503":
                        counts["http_503"] += 1
                        _record_error_reason("http_503")
                    else:
                        counts["unexpected_errors"] += 1
                        _record_error_reason(str(meta.get("reason") or "unknown_error"))
                        if err and len(errors) < 50:
                            errors.append(err)
            elif op == "sse":
                outcome, _, err, meta = _do_sse_request_detailed(host, port, prompt, max_tokens, request_timeout)
                with counts_lock:
                    counts["total_requests"] += 1
                    workload_mix["sse"] += 1
                    lat = float(meta.get("latency_ms", 0.0))
                    if outcome == "ok":
                        counts["sse_ok"] += 1
                        counts["completed_ok"] += 1
                        _maybe_capture_post_warmup_rss()
                        all_latencies_ms.append(lat)
                        latencies_by_op["sse"].append(lat)
                    elif outcome == "429":
                        counts["http_429"] += 1
                        _record_error_reason("http_429")
                    elif outcome == "503":
                        counts["http_503"] += 1
                        _record_error_reason("http_503")
                    else:
                        counts["unexpected_errors"] += 1
                        _record_error_reason(str(meta.get("reason") or "unknown_error"))
                        if err and len(errors) < 50:
                            errors.append(err)
            elif op == "long_prompt":
                outcome, _, err, meta = _do_sync_request_detailed(
                    host, port, long_prompt_text, max_tokens, request_timeout
                )
                with counts_lock:
                    counts["total_requests"] += 1
                    workload_mix["long_prompt"] += 1
                    lat = float(meta.get("latency_ms", 0.0))
                    if outcome == "ok":
                        counts["long_prompt_ok"] += 1
                        counts["sync_ok"] += 1
                        counts["completed_ok"] += 1
                        all_latencies_ms.append(lat)
                        latencies_by_op["long_prompt"].append(lat)
                    elif outcome == "429":
                        counts["http_429"] += 1
                        _record_error_reason("http_429")
                    elif outcome == "503":
                        counts["http_503"] += 1
                        _record_error_reason("http_503")
                    else:
                        counts["unexpected_errors"] += 1
                        _record_error_reason(str(meta.get("reason") or "unknown_error"))
                        if err and len(errors) < 50:
                            errors.append(err)
            elif op == "tool_call":
                outcome, _, err, meta = _do_sync_request_detailed(
                    host,
                    port,
                    prompt,
                    max_tokens,
                    request_timeout,
                    tools=DEFAULT_SAMPLE_TOOLS,
                )
                with counts_lock:
                    counts["total_requests"] += 1
                    workload_mix["tool_call"] += 1
                    lat = float(meta.get("latency_ms", 0.0))
                    if outcome == "ok":
                        counts["tool_call_ok"] += 1
                        counts["sync_ok"] += 1
                        counts["completed_ok"] += 1
                        all_latencies_ms.append(lat)
                        latencies_by_op["tool_call"].append(lat)
                    elif outcome == "429":
                        counts["http_429"] += 1
                        _record_error_reason("http_429")
                    elif outcome == "503":
                        counts["http_503"] += 1
                        _record_error_reason("http_503")
                    else:
                        counts["unexpected_errors"] += 1
                        _record_error_reason(str(meta.get("reason") or "unknown_error"))
                        if err and len(errors) < 50:
                            errors.append(err)
            elif op == "prefix_churn":
                sys_p = churn_prefixes[idx % len(churn_prefixes)]
                user_p = f"{prompt} turn {idx % 3}"
                outcome, _, err, meta = _do_sync_request_detailed(
                    host, port, user_p, max_tokens, request_timeout, system_prompt=sys_p
                )
                with counts_lock:
                    counts["total_requests"] += 1
                    workload_mix["prefix_churn"] += 1
                    lat = float(meta.get("latency_ms", 0.0))
                    if outcome == "ok":
                        counts["prefix_churn_ok"] += 1
                        counts["sync_ok"] += 1
                        counts["completed_ok"] += 1
                        all_latencies_ms.append(lat)
                        latencies_by_op["prefix_churn"].append(lat)
                    elif outcome == "429":
                        counts["http_429"] += 1
                        _record_error_reason("http_429")
                    elif outcome == "503":
                        counts["http_503"] += 1
                        _record_error_reason("http_503")
                    else:
                        counts["unexpected_errors"] += 1
                        _record_error_reason(str(meta.get("reason") or "unknown_error"))
                        if err and len(errors) < 50:
                            errors.append(err)
            else:
                outcome, _, err = _do_cancel_request(host, port, cancel_prompt, max_tokens, request_timeout)
                with counts_lock:
                    counts["total_requests"] += 1
                    workload_mix["cancel"] += 1
                    if outcome == "cancelled":
                        counts["expected_cancels"] += 1
                    elif outcome == "completed_early":
                        counts["sse_ok"] += 1
                        counts["completed_ok"] += 1
                    elif outcome == "429":
                        counts["http_429"] += 1
                        _record_error_reason("http_429")
                    elif outcome == "503":
                        counts["http_503"] += 1
                        _record_error_reason("http_503")
                    else:
                        counts["unexpected_errors"] += 1
                        _record_error_reason("cancel_error")
                        if err and len(errors) < 50:
                            errors.append(err)

        deadline = (t0 + duration_sec) if duration_sec > 0.0 else None
        max_reqs = requests_count if requests_count > 0 else (10**9 if deadline is not None else 0)
        eff_concurrency = max(1, int(concurrency))

        if max_reqs > 0:
            with ThreadPoolExecutor(max_workers=eff_concurrency) as ex:
                submitted = 0
                in_flight = set()
                while submitted < max_reqs:
                    if deadline is not None and time.monotonic() >= deadline:
                        break
                    op = _next_op(submitted)
                    cur_idx = submitted
                    submitted += 1
                    in_flight.add(ex.submit(_exec_op, op, cur_idx))
                    if len(in_flight) >= eff_concurrency * 2:
                        done = set()
                        for fut in as_completed(in_flight):
                            fut.result()
                            done.add(fut)
                            break
                        in_flight -= done
                for fut in as_completed(in_flight):
                    fut.result()

        # Optional bounded-queue HTTP 429/503 burst phase
        if burst_429 > 0:
            burst_stats = _run_429_burst(
                host=host,
                port=port,
                burst_size=burst_429,
                prompt=cancel_prompt,
                max_tokens=max_tokens,
                timeout=request_timeout,
            )
            counts["burst_total"] = burst_stats["total"]
            counts["burst_200"] = burst_stats["http_200"]
            counts["burst_429"] = burst_stats["http_429"]
            counts["burst_503"] = burst_stats["http_503"]
            counts["burst_errors"] = burst_stats["errors"]
            counts["total_requests"] += burst_stats["total"]
            counts["sync_ok"] += burst_stats["http_200"]
            counts["completed_ok"] += burst_stats["http_200"]
            counts["http_429"] += burst_stats["http_429"]
            counts["http_503"] += burst_stats["http_503"]
            counts["unexpected_errors"] += burst_stats["errors"]
            if burst_stats["http_429"] > 0:
                error_breakdown["http_429"] = error_breakdown.get("http_429", 0) + burst_stats["http_429"]
            if burst_stats["http_503"] > 0:
                error_breakdown["http_503"] = error_breakdown.get("http_503", 0) + burst_stats["http_503"]
            if burst_stats["errors"] > 0:
                error_breakdown["burst_error"] = error_breakdown.get("burst_error", 0) + burst_stats["errors"]
            all_latencies_ms.extend(burst_stats["latencies_ms"])
            errors.extend(burst_stats["error_msgs"])

        # Optional Issue #7 Resilience & Fault-Injection Suite
        fault_injection: Dict[str, Any] = {
            "malformed_requests": {"enabled": False, "status": "skipped", "passed": None},
            "abrupt_disconnects": {"enabled": False, "status": "skipped", "passed": None},
            "timeout_recovery": {"enabled": False, "status": "skipped", "passed": None},
            "idle_unload_wake": {"enabled": False, "status": "skipped", "passed": None},
            "clean_restart": {"enabled": False, "status": "skipped", "passed": None},
        }
        if test_malformed:
            fault_injection["malformed_requests"] = _run_malformed_requests_suite(host, port, request_timeout)
        if test_abrupt_disconnect:
            fault_injection["abrupt_disconnects"] = _run_abrupt_disconnect_suite(
                host, port, prompt, max_tokens, request_timeout
            )
        if test_timeout_recovery:
            fault_injection["timeout_recovery"] = _run_timeout_recovery_suite(
                host, port, cancel_prompt, prompt, max_tokens, timeout_probe_sec, request_timeout
            )

        # Optional Per-Session Prefix/Cache Isolation Test
        session_isolation: Dict[str, Any] = {
            "enabled": False,
            "passed": True,
            "sessions": 0,
            "rounds": 0,
            "checks": 0,
            "contaminations": 0,
            "details": [],
        }
        if test_session_isolation:
            session_isolation = _run_session_isolation_suite(
                host,
                port,
                num_sessions=session_isolation_sessions,
                rounds=session_isolation_rounds,
                max_tokens=max_tokens,
                timeout=request_timeout,
                require_self_canary=session_isolation_require_echo,
            )

        # Optional Scale-to-Zero Idle Unload + Cold Wake Recovery
        if test_idle_unload:
            fault_injection["idle_unload_wake"] = _run_idle_unload_wake_suite(
                host, port, prompt, max_tokens, request_timeout, wait_timeout_sec=idle_unload_wait_sec
            )

        # Stop background poller and drain until server reports 0 active & 0 queued
        stop_poll.set()
        poll_thread.join(timeout=2.0)

        final_health: Dict[str, Any] = {}
        drain_deadline = time.monotonic() + 5.0
        while time.monotonic() < drain_deadline:
            try:
                st, snap = _http_get_json(host, port, "/health", timeout=3.0)
                if st == 200:
                    final_health = snap
                    with health_lock:
                        health_samples.append(snap)
                        _capture_sample(snap)
                    if (
                        _health_active(snap, 0) == 0
                        and _health_queued(snap, 0) == 0
                    ):
                        break
            except Exception as exc:
                health_errors.append(f"final /health error: {exc}")
            time.sleep(0.05)

        # Capture pre-restart counters before optional clean restart test
        final_active = _health_active(final_health, -1)
        final_queued = _health_queued(final_health, -1)
        final_cancelled = int(final_health.get("requests_cancelled", 0))
        observed_cancels = final_cancelled - initial_cancelled
        counts["observed_cancels"] = observed_cancels
        final_restarts = int(final_health.get("engine_restarts", 0))
        restarts_delta = final_restarts - initial_restarts
        expected_idle_reloads = (
            int(fault_injection["idle_unload_wake"].get("load_count_delta", 0))
            if fault_injection["idle_unload_wake"].get("enabled")
            else 0
        )
        unplanned_restarts = max(0, restarts_delta - expected_idle_reloads)

        # Optional Clean Restart Behavior check
        if test_clean_restart:
            if restart_fn is not None:
                try:
                    new_url = restart_fn() or target_url
                    host, port, _ = _parse_base_url(new_url)
                    post_health = _wait_for_health(host, port, startup_timeout)
                    out_r, code_r, err_r, _ = _do_sync_request_detailed(host, port, prompt, max_tokens, request_timeout)
                    ok_r = (
                        out_r == "ok"
                        and code_r == 200
                        and post_health.get("ready") is True
                        and _health_active(post_health, -1) == 0
                    )
                    fault_injection["clean_restart"] = {
                        "enabled": True,
                        "passed": ok_r,
                        "mode": "restart_fn",
                        "post_restart_status": code_r,
                        "error": err_r,
                    }
                except Exception as exc:
                    fault_injection["clean_restart"] = {
                        "enabled": True,
                        "passed": False,
                        "mode": "restart_fn",
                        "error": str(exc),
                    }
            elif proc is not None and resolved_spawn_cmd is not None:
                clean_exit, rc_stop = _terminate_proc(proc, timeout_s=5.0)
                proc = subprocess.Popen(
                    shlex.split(resolved_spawn_cmd),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                try:
                    post_health = _wait_for_health(host, port, startup_timeout)
                    out_r, code_r, err_r, _ = _do_sync_request_detailed(host, port, prompt, max_tokens, request_timeout)
                    ok_r = (
                        clean_exit
                        and out_r == "ok"
                        and code_r == 200
                        and post_health.get("ready") is True
                        and _health_active(post_health, -1) == 0
                    )
                    fault_injection["clean_restart"] = {
                        "enabled": True,
                        "passed": ok_r,
                        "mode": "spawn_cmd",
                        "clean_exit": clean_exit,
                        "stop_returncode": rc_stop,
                        "post_restart_status": code_r,
                        "error": err_r,
                    }
                except Exception as exc:
                    fault_injection["clean_restart"] = {
                        "enabled": True,
                        "passed": False,
                        "mode": "spawn_cmd",
                        "clean_exit": clean_exit,
                        "stop_returncode": rc_stop,
                        "error": str(exc),
                    }
            else:
                fault_injection["clean_restart"] = {
                    "enabled": True,
                    "passed": False,
                    "mode": "unavailable",
                    "error": "clean_restart requested without --spawn-cmd or restart_fn",
                }

        duration_s = round(time.monotonic() - t0, 3)

        # Resource & contract telemetry aggregation
        rss_vals = [float(s.get("rss_mib", 0.0)) for s in health_samples if s.get("rss_mib") is not None]
        # If the server started lazy/unloaded (loaded_models == 0 or engine_loaded is False),
        # re-baseline RSS at the first post-load sample so cold model load isn't miscounted as leak drift.
        drift_rss_vals = rss_vals
        if initial_unloaded:
            if post_warmup_rss_mib is not None and post_warmup_sample_idx is not None:
                rss_baseline_mib = max(rss_baseline_mib, post_warmup_rss_mib)
                drift_rss_vals = [
                    float(s.get("rss_mib", 0.0))
                    for s in health_samples[post_warmup_sample_idx:]
                    if s.get("rss_mib") is not None
                ]
            else:
                for i, s in enumerate(health_samples):
                    if s.get("rss_mib") is not None and (
                        int(s.get("loaded_models", 0) or 0) > 0
                        or s.get("engine_loaded") is True
                    ):
                        rss_baseline_mib = max(rss_baseline_mib, float(s["rss_mib"]))
                        drift_rss_vals = [
                            float(x.get("rss_mib", 0.0))
                            for x in health_samples[i:]
                            if x.get("rss_mib") is not None
                        ]
                        break
        rss_peak_mib = max(rss_vals) if rss_vals else rss_baseline_mib
        rss_drift_peak_mib = max(drift_rss_vals) if drift_rss_vals else rss_baseline_mib
        rss_final_mib = float(final_health.get("rss_mib", rss_peak_mib))
        rss_drift_mib = round(max(0.0, rss_drift_peak_mib - rss_baseline_mib), 3)
        rss_cap_ok = rss_peak_mib <= eff_max_rss_mib

        vram_peak_mib = max(vram_samples) if vram_samples else None
        vram_final_mib = vram_samples[-1] if vram_samples else None
        observed_gpu_vram_peak_mib = max(observed_gpu_vram_samples) if observed_gpu_vram_samples else None
        if contract.get("unified_memory") and vram_peak_mib is None:
            # GB10 unified memory ([N/A] discrete VRAM): validate unified RSS against unified cap
            vram_cap_ok = rss_peak_mib <= eff_max_vram_mib
        else:
            vram_cap_ok = True if vram_peak_mib is None else (vram_peak_mib <= eff_max_vram_mib)

        threads_peak = max(thread_samples) if thread_samples else None
        threads_final = thread_samples[-1] if thread_samples else None
        threads_cap_ok = True if (threads_peak is None or eff_max_threads is None) else (threads_peak <= eff_max_threads)

        max_obs_queue = max((int(s.get("queue_depth", 0)) for s in health_samples), default=0)
        max_obs_active = max((_health_active(s, 0) for s in health_samples), default=0)
        queue_bounded = max_obs_queue <= max_queue_srv

        pc_entries_vals: List[int] = []
        pc_max_entries_cap: Optional[int] = None
        for s in health_samples:
            pc = s.get("prefix_cache")
            if isinstance(pc, dict):
                if pc.get("entries") is not None:
                    pc_entries_vals.append(int(pc["entries"]))
                if pc.get("max_entries") is not None:
                    pc_max_entries_cap = int(pc["max_entries"])
        max_obs_pc_entries = max(pc_entries_vals) if pc_entries_vals else 0
        pc_bounded = True if pc_max_entries_cap is None else (max_obs_pc_entries <= pc_max_entries_cap)

        init_pc = initial_health.get("prefix_cache") if isinstance(initial_health.get("prefix_cache"), dict) else {}
        final_pc = final_health.get("prefix_cache") if isinstance(final_health.get("prefix_cache"), dict) else {}

        burst_capacity = max_concurrent_srv + max_queue_srv
        burst_rejected = counts["burst_429"] + counts["burst_503"]
        burst_429_ok = True
        if burst_429 > 0:
            if counts["burst_errors"] != 0:
                burst_429_ok = False
            elif burst_429 > burst_capacity and burst_rejected == 0:
                burst_429_ok = False

        fault_injection_ok = all(
            bool(v.get("passed")) for v in fault_injection.values() if v.get("enabled", False)
        )
        session_isolation_ok = (
            True if not session_isolation.get("enabled", False) else bool(session_isolation.get("passed"))
        )
        contract_caps_ok = rss_cap_ok and vram_cap_ok and threads_cap_ok and queue_bounded and pc_bounded

        checks = {
            "server_ready_end": final_health.get("ready") is True,
            "zero_stuck_slots": (final_active == 0 and final_queued == 0),
            "exact_cancel_accounting": (observed_cancels == counts["expected_cancels"]),
            "zero_engine_restarts": (unplanned_restarts == 0 and (expected_idle_reloads > 0 or final_restarts == 0)),
            "rss_drift_ok": (rss_drift_mib <= max_rss_drift_mib),
            "all_completed_valid": (counts["unexpected_errors"] == 0 and counts["completed_ok"] > 0),
            "burst_429_ok": burst_429_ok,
            "health_polls_ok": (len(health_samples) >= 2 and len(health_errors) == 0),
            "fault_injection_ok": fault_injection_ok,
            "session_isolation_ok": session_isolation_ok,
            "contract_caps_ok": contract_caps_ok,
        }

        failures: List[str] = []
        if not checks["server_ready_end"]:
            failures.append(f"server not ready at end: {final_health}")
        if not checks["zero_stuck_slots"]:
            failures.append(f"stuck slots at end: requests_active={final_active}, queue_depth={final_queued}")
        if not checks["exact_cancel_accounting"]:
            failures.append(
                f"cancellation mismatch: observed={observed_cancels} != expected={counts['expected_cancels']}"
            )
        if not checks["zero_engine_restarts"]:
            failures.append(f"engine_restarts={final_restarts} (delta={restarts_delta}) != 0")
        if not checks["rss_drift_ok"]:
            failures.append(f"rss_drift_mib={rss_drift_mib:.3f} > max_rss_drift_mib={max_rss_drift_mib:.3f}")
        if not checks["all_completed_valid"]:
            failures.append(
                f"invalid completions: unexpected_errors={counts['unexpected_errors']}, completed_ok={counts['completed_ok']}"
            )
        if not checks["burst_429_ok"]:
            failures.append(
                f"429 burst check failed: burst_429={counts['burst_429']}, burst_503={counts['burst_503']}, "
                f"burst_errors={counts['burst_errors']} (burst_size={burst_429}, server_capacity={burst_capacity})"
            )
        if not checks["health_polls_ok"]:
            failures.append(f"health polling failed: samples={len(health_samples)}, errors={health_errors[:5]}")
        if not checks["fault_injection_ok"]:
            bad_fi = [k for k, v in fault_injection.items() if v.get("enabled", False) and not v.get("passed")]
            failures.append(f"fault injection failed: {bad_fi}")
        if not checks["session_isolation_ok"]:
            failures.append(
                f"session isolation failed: contaminations={session_isolation.get('contaminations')}, "
                f"errors={session_isolation.get('errors', [])[:3]}"
            )
        if not rss_cap_ok:
            failures.append(f"rss_peak_mib={rss_peak_mib:.3f} > contract cap {eff_max_rss_mib:.1f}")
        if not vram_cap_ok:
            failures.append(f"vram_peak_mib={vram_peak_mib:.3f} > contract cap {eff_max_vram_mib:.1f}")
        if not threads_cap_ok:
            failures.append(f"threads_peak={threads_peak} > max_threads={eff_max_threads}")
        if not queue_bounded:
            failures.append(f"queue_depth_peak={max_obs_queue} > max_queue={max_queue_srv}")
        if not pc_bounded:
            failures.append(f"prefix_cache_entries_peak={max_obs_pc_entries} > max_entries={pc_max_entries_cap}")

        soak_disclosure = _build_soak_disclosure(duration_sec, duration_s)
        latency_summary = _summarize_latencies(all_latencies_ms)
        latency_summary["by_op"] = {k: _summarize_latencies(v) for k, v in latencies_by_op.items() if v}

        reliability_invariants = {
            "zero_unexplained_crashes": checks["zero_engine_restarts"] and checks["server_ready_end"],
            "zero_hangs": checks["zero_stuck_slots"] and checks["health_polls_ok"],
            "zero_ooms": checks["rss_drift_ok"] and rss_cap_ok and vram_cap_ok,
            "zero_cache_contamination": session_isolation.get("contaminations", 0) == 0,
            "zero_stuck_slots": checks["zero_stuck_slots"],
            "bounded_resources": contract_caps_ok and checks["rss_drift_ok"],
        }

        return {
            "schema": "zako.soak.report",
            "schema_version": 2,
            "passed": len(failures) == 0,
            "url": target_url,
            "duration_s": duration_s,
            "soak_disclosure": soak_disclosure,
            "config": {
                "requests": requests_count,
                "duration_sec": duration_sec,
                "concurrency": eff_concurrency,
                "cancel_rate": cancel_rate,
                "burst_429": burst_429,
                "max_rss_drift_mib": max_rss_drift_mib,
                "seed": seed,
                "profile": contract["name"],
                "enable_extended_mix": enable_extended_mix,
                "test_malformed": test_malformed,
                "test_abrupt_disconnect": test_abrupt_disconnect,
                "test_timeout_recovery": test_timeout_recovery,
                "test_idle_unload": test_idle_unload,
                "test_clean_restart": test_clean_restart,
                "test_session_isolation": test_session_isolation,
            },
            "counts": counts,
            "workload_mix": workload_mix,
            "latency_ms": latency_summary,
            "error_breakdown": error_breakdown,
            "fault_injection": fault_injection,
            "session_isolation": session_isolation,
            "telemetry": {
                "contract_profile": contract,
                "rss_mib": {
                    "baseline": round(rss_baseline_mib, 3),
                    "peak": round(rss_peak_mib, 3),
                    "final": round(rss_final_mib, 3),
                    "drift": rss_drift_mib,
                    "cap": eff_max_rss_mib,
                    "within_cap": rss_cap_ok,
                },
                "vram_mib": {
                    "samples": len(vram_samples),
                    "peak": round(vram_peak_mib, 3) if vram_peak_mib is not None else None,
                    "final": round(vram_final_mib, 3) if vram_final_mib is not None else None,
                    "observed_gpu_vram_mib": round(observed_gpu_vram_peak_mib, 3) if observed_gpu_vram_peak_mib is not None else None,
                    "accounting_source": vram_accounting_source[0],
                    "unified_memory": bool(contract.get("unified_memory")),
                    "cap": eff_max_vram_mib,
                    "within_cap": vram_cap_ok,
                },
                "threads": {
                    "samples": len(thread_samples),
                    "peak": threads_peak,
                    "final": threads_final,
                    "cap": eff_max_threads,
                    "contract_cpu_threads_cap": contract["max_cpu_threads"],
                    "within_cap": threads_cap_ok,
                },
                "queue": {
                    "max_observed_depth": max_obs_queue,
                    "max_queue_cap": max_queue_srv,
                    "max_observed_active": max_obs_active,
                    "max_concurrent_cap": max_concurrent_srv,
                    "bounded": queue_bounded,
                },
                "prefix_cache": {
                    "max_observed_entries": max_obs_pc_entries,
                    "max_entries_cap": pc_max_entries_cap,
                    "hits_delta": int(final_pc.get("hits", 0)) - int(init_pc.get("hits", 0)),
                    "misses_delta": int(final_pc.get("misses", 0)) - int(init_pc.get("misses", 0)),
                    "evictions_delta": int(final_pc.get("evictions", 0)) - int(init_pc.get("evictions", 0)),
                    "bounded": pc_bounded,
                },
            },
            "reliability_invariants": reliability_invariants,
            "health": {
                "samples": len(health_samples),
                "initial": initial_health,
                "final": final_health,
                "requests_active_end": final_active,
                "queue_depth_end": final_queued,
                "engine_restarts": final_restarts,
                "rss_baseline_mib": round(rss_baseline_mib, 3),
                "rss_peak_mib": round(rss_peak_mib, 3),
                "rss_final_mib": round(rss_final_mib, 3),
                "rss_drift_mib": rss_drift_mib,
                "max_rss_drift_mib": max_rss_drift_mib,
            },
            "checks": checks,
            "failures": failures,
            "errors": errors[:20],
        }
    finally:
        if proc is not None:
            _terminate_proc(proc, timeout_s=5.0)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Prolonged HTTP serving soak & reliability certification runner for zako-worker / zako-fe.")
    ap.add_argument("--url", default="http://127.0.0.1:8989", help="Target zako-worker / zako-fe base URL")
    ap.add_argument("--model", default=None, help="Explicit model id to send in /v1/chat/completions (auto-detected from /health default_model if omitted)")
    ap.add_argument(
        "--spawn-cmd",
        default=None,
        help="Optional command to spawn zako-worker / zako-fe (supports {port} placeholder)",
    )
    ap.add_argument("--startup-timeout", type=float, default=30.0, help="Seconds to wait for /health ready")
    ap.add_argument("--requests", type=int, default=40, help="Number of mixed soak requests (0 with --duration-sec = time-bounded)")
    ap.add_argument(
        "--duration-sec",
        type=float,
        default=0.0,
        help="Max soak duration in seconds (e.g. 86400 for full 24h prod soak, 120 for accelerated CI; 0=request-count bounded)",
    )
    ap.add_argument("--concurrency", type=int, default=4, help="Concurrent client threads")
    ap.add_argument("--cancel-rate", type=float, default=0.2, help="Fraction of requests aborted mid-stream (0..1)")
    ap.add_argument("--burst-429", type=int, default=0, help="Simultaneous burst size to exercise HTTP 429/503 queue cap")
    ap.add_argument("--max-rss-drift-mib", type=float, default=64.0, help="Max allowed RSS drift in MiB")
    ap.add_argument("--health-poll-interval", type=float, default=0.15, help="Seconds between /health polls")
    ap.add_argument("--request-timeout", type=float, default=30.0, help="Per-request HTTP timeout in seconds")
    ap.add_argument("--prompt", default="hi", help="Prompt text for normal sync/SSE requests")
    ap.add_argument("--cancel-prompt", default="SLOW", help="Prompt text for mid-stream cancel requests")
    ap.add_argument("--max-tokens", type=int, default=16, help="max_tokens per request")
    ap.add_argument("--seed", type=int, default=42, help="PRNG seed for deterministic op mix")
    ap.add_argument("--out", default=None, help="Optional path to write soak JSON report")

    # Issue #7 certification & telemetry options
    ap.add_argument("--profile", default="auto", help="Hardware contract profile (auto|rtx3050-6gb|rtx5070ti-16gb|gb10-30gb)")
    ap.add_argument("--server-pid", type=int, default=None, help="Optional server PID for /proc RSS/thread telemetry")
    ap.add_argument("--poll-vram", action="store_true", help="Poll nvidia-smi VRAM if /health does not report vram_mib")
    ap.add_argument("--max-vram-mib", type=float, default=None, help="Override contract VRAM cap in MiB")
    ap.add_argument("--max-rss-mib", type=float, default=None, help="Override contract host RSS cap in MiB")
    ap.add_argument("--max-threads", type=int, default=None, help="Optional hard cap on observed server thread count")
    ap.add_argument(
        "--extended-mix",
        action="store_true",
        help="Include long prompts, structured tool calls, and prefix-cache churn in workload mix",
    )
    ap.add_argument("--long-prompt-words", type=int, default=256, help="Target word count for long-prompt requests")
    ap.add_argument("--prefix-churn-sessions", type=int, default=12, help="Distinct prefix sessions for cache churn")
    ap.add_argument("--test-malformed", action="store_true", help="Run malformed JSON & invalid parameter rejection suite")
    ap.add_argument("--test-abrupt-disconnect", action="store_true", help="Run abrupt client TCP RST disconnect recovery suite")
    ap.add_argument("--test-timeout-recovery", action="store_true", help="Run short client timeout drain & recovery suite")
    ap.add_argument("--timeout-probe-sec", type=float, default=0.03, help="Client timeout in seconds for timeout recovery probe")
    ap.add_argument("--test-idle-unload", action="store_true", help="Run scale-to-zero idle unload + cold wake recovery check")
    ap.add_argument("--idle-unload-wait-sec", type=float, default=10.0, help="Max wait for automatic idle unload")
    ap.add_argument("--test-clean-restart", action="store_true", help="Run clean restart check (requires --spawn-cmd)")
    ap.add_argument("--test-session-isolation", action="store_true", help="Run concurrent/interleaved canary cache isolation suite")
    ap.add_argument("--session-isolation-sessions", type=int, default=4, help="Concurrent canary sessions for isolation test")
    ap.add_argument("--session-isolation-rounds", type=int, default=3, help="Interleaved rounds per canary session")
    ap.add_argument(
        "--cert-suite",
        action="store_true",
        help="Enable full Issue #7 certification suite (extended mix, malformed, abrupt disconnect, timeout recovery, session isolation)",
    )
    args = ap.parse_args(argv)
    global _ACTIVE_CHAT_MODEL
    if args.model:
        _ACTIVE_CHAT_MODEL = args.model

    cert = bool(args.cert_suite)
    report = run_soak(
        url=args.url,
        spawn_cmd=args.spawn_cmd,
        startup_timeout=args.startup_timeout,
        requests_count=args.requests,
        duration_sec=args.duration_sec,
        concurrency=args.concurrency,
        cancel_rate=args.cancel_rate,
        burst_429=args.burst_429,
        max_rss_drift_mib=args.max_rss_drift_mib,
        health_poll_interval=args.health_poll_interval,
        request_timeout=args.request_timeout,
        prompt=args.prompt,
        cancel_prompt=args.cancel_prompt,
        max_tokens=args.max_tokens,
        seed=args.seed,
        profile=args.profile,
        server_pid=args.server_pid,
        poll_vram=args.poll_vram,
        max_vram_mib=args.max_vram_mib,
        max_rss_mib=args.max_rss_mib,
        max_threads=args.max_threads,
        enable_extended_mix=args.extended_mix or cert,
        long_prompt_words=args.long_prompt_words,
        prefix_churn_sessions=args.prefix_churn_sessions,
        test_malformed=args.test_malformed or cert,
        test_abrupt_disconnect=args.test_abrupt_disconnect or cert,
        test_timeout_recovery=args.test_timeout_recovery or cert,
        timeout_probe_sec=args.timeout_probe_sec,
        test_idle_unload=args.test_idle_unload,
        idle_unload_wait_sec=args.idle_unload_wait_sec,
        test_clean_restart=args.test_clean_restart,
        test_session_isolation=args.test_session_isolation or cert,
        session_isolation_sessions=args.session_isolation_sessions,
        session_isolation_rounds=args.session_isolation_rounds,
    )

    payload = json.dumps(report, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
