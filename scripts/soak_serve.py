#!/usr/bin/env python3
"""
Prolonged HTTP Serving Soak Runner for serve_zako.py.

Drives a live serve_zako.py endpoint (or spawns one via --spawn-cmd) with a
configurable mix of:
  - Normal non-streaming JSON chat completions (POST /v1/chat/completions)
  - Streaming SSE chat completions (POST /v1/chat/completions, stream=true)
  - Intentional mid-stream client disconnects (cancellation recovery)
  - Bounded-queue overload bursts (HTTP 429 backpressure)

Periodically polls GET /health during and after the soak to verify:
  - Zero stuck slots (requests_active == 0 and queue_depth == 0 at end)
  - Exact cancellation accounting (requests_cancelled delta == expected_cancels)
  - Zero engine restarts (engine_restarts == 0)
  - Bounded RSS drift (rss_peak_mib - rss_baseline_mib <= --max-rss-drift-mib)
  - All non-cancelled, non-429 requests return HTTP 200 with valid completions
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import shlex
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse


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
        conn.request("GET", path)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw) if raw.strip() else {}
        return resp.status, data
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


def _do_sync_request(
    host: str,
    port: int,
    prompt: str,
    max_tokens: int,
    timeout: float,
) -> Tuple[str, int, Optional[str]]:
    """Returns (outcome, status_code, error_msg) where outcome in {'ok', '429', 'error'}."""
    payload = json.dumps(
        {
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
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
        if resp.status == 429:
            return "429", 429, None
        if resp.status != 200:
            return "error", resp.status, f"sync HTTP {resp.status}: {raw[:200]}"
        data = json.loads(raw)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            return "error", 200, "sync missing choices"
        msg = choices[0].get("message") or {}
        content = msg.get("content") or msg.get("reasoning_content") or ""
        if not isinstance(content, str) or not content.strip():
            return "error", 200, "sync empty completion content"
        return "ok", 200, None
    except Exception as exc:
        return "error", 0, f"sync exception: {exc}"
    finally:
        conn.close()


def _do_sse_request(
    host: str,
    port: int,
    prompt: str,
    max_tokens: int,
    timeout: float,
) -> Tuple[str, int, Optional[str]]:
    """Returns (outcome, status_code, error_msg) where outcome in {'ok', '429', 'error'}."""
    payload = json.dumps(
        {
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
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
        if resp.status == 429:
            return "429", 429, None
        if resp.status != 200:
            return "error", resp.status, f"sse HTTP {resp.status}: {raw[:200]}"
        saw_done = False
        parsed_chunks = 0
        text_parts: List[str] = []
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
        if not saw_done:
            return "error", 200, "sse stream missing [DONE]"
        if parsed_chunks == 0 or not "".join(text_parts).strip():
            return "error", 200, f"sse stream empty (chunks={parsed_chunks})"
        return "ok", 200, None
    except Exception as exc:
        return "error", 0, f"sse exception: {exc}"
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
    {'cancelled', 'completed_early', '429', 'error'}.
    """
    payload = json.dumps(
        {
            "messages": [{"role": "user", "content": cancel_prompt}],
            "stream": True,
            "temperature": 0.0,
            "max_tokens": max(16, max_tokens),
        }
    ).encode("utf-8")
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
        # Read only enough bytes to confirm HTTP status line + initial chunk
        chunk = s.recv(256)
        if not chunk:
            return "error", 0, "cancel socket closed before HTTP status"
        first_line = chunk.split(b"\r\n", 1)[0].decode("latin-1", errors="replace")
        if " 429 " in first_line:
            return "429", 429, None
        if " 200 " not in first_line:
            return "error", 0, f"cancel unexpected status: {first_line}"
        if b"data: [DONE]" in chunk:
            # Stream finished before client could abort
            return "completed_early", 200, None
        # Force immediate TCP RST on close so server's next SSE write fails deterministically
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
    """Fires burst_size simultaneous requests via a barrier to exercise HTTP 429 backpressure."""
    barrier = threading.Barrier(burst_size, timeout=max(5.0, timeout))
    lock = threading.Lock()
    stats = {"total": burst_size, "http_200": 0, "http_429": 0, "errors": 0, "error_msgs": []}

    def _worker() -> None:
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            pass
        outcome, code, err = _do_sync_request(host, port, prompt, max_tokens, timeout)
        with lock:
            if outcome == "ok":
                stats["http_200"] += 1
            elif outcome == "429":
                stats["http_429"] += 1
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


def run_soak(
    *,
    url: str = "http://127.0.0.1:8080",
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
) -> Dict[str, Any]:
    proc: Optional[subprocess.Popen[str]] = None
    target_url = url

    if spawn_cmd:
        if "{port}" in spawn_cmd:
            port = _find_free_port("127.0.0.1")
            cmd_str = spawn_cmd.replace("{port}", str(port))
            target_url = f"http://127.0.0.1:{port}"
        else:
            cmd_str = spawn_cmd
        proc = subprocess.Popen(
            shlex.split(cmd_str),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

    host, port, _ = _parse_base_url(target_url)

    try:
        initial_health = _wait_for_health(host, port, startup_timeout)
        initial_cancelled = int(initial_health.get("requests_cancelled", 0))
        initial_restarts = int(initial_health.get("engine_restarts", 0))
        rss_baseline_mib = float(initial_health.get("rss_mib", 0.0))
        max_concurrent_srv = int(initial_health.get("max_concurrent", 1))
        max_queue_srv = int(initial_health.get("max_queue", 16))

        health_samples: List[Dict[str, Any]] = [initial_health]
        health_errors: List[str] = []
        health_lock = threading.Lock()
        stop_poll = threading.Event()

        def _poll_loop() -> None:
            while not stop_poll.is_set():
                try:
                    st, snap = _http_get_json(host, port, "/health", timeout=3.0)
                    with health_lock:
                        if st == 200:
                            health_samples.append(snap)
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
            "completed_ok": 0,
            "expected_cancels": 0,
            "observed_cancels": 0,
            "http_429": 0,
            "burst_total": 0,
            "burst_200": 0,
            "burst_429": 0,
            "burst_errors": 0,
            "unexpected_errors": 0,
        }
        errors: List[str] = []
        counts_lock = threading.Lock()

        # Build operation schedule: mix of sync, sse, and mid-stream cancel
        # Ensure deterministic cancel_rate distribution
        def _next_op(idx: int) -> str:
            if cancel_rate > 0.0 and rng.random() < cancel_rate:
                return "cancel"
            return "sse" if (idx % 2 == 1) else "sync"

        def _exec_op(op: str) -> None:
            if op == "sync":
                outcome, _, err = _do_sync_request(host, port, prompt, max_tokens, request_timeout)
                with counts_lock:
                    counts["total_requests"] += 1
                    if outcome == "ok":
                        counts["sync_ok"] += 1
                        counts["completed_ok"] += 1
                    elif outcome == "429":
                        counts["http_429"] += 1
                    else:
                        counts["unexpected_errors"] += 1
                        if err and len(errors) < 50:
                            errors.append(err)
            elif op == "sse":
                outcome, _, err = _do_sse_request(host, port, prompt, max_tokens, request_timeout)
                with counts_lock:
                    counts["total_requests"] += 1
                    if outcome == "ok":
                        counts["sse_ok"] += 1
                        counts["completed_ok"] += 1
                    elif outcome == "429":
                        counts["http_429"] += 1
                    else:
                        counts["unexpected_errors"] += 1
                        if err and len(errors) < 50:
                            errors.append(err)
            else:
                outcome, _, err = _do_cancel_request(host, port, cancel_prompt, max_tokens, request_timeout)
                with counts_lock:
                    counts["total_requests"] += 1
                    if outcome == "cancelled":
                        counts["expected_cancels"] += 1
                    elif outcome == "completed_early":
                        counts["sse_ok"] += 1
                        counts["completed_ok"] += 1
                    elif outcome == "429":
                        counts["http_429"] += 1
                    else:
                        counts["unexpected_errors"] += 1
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
                    submitted += 1
                    in_flight.add(ex.submit(_exec_op, op))
                    # Bound queued futures to avoid unbounded memory growth on long duration runs
                    if len(in_flight) >= eff_concurrency * 2:
                        done = set()
                        for fut in as_completed(in_flight):
                            fut.result()
                            done.add(fut)
                            break
                        in_flight -= done
                for fut in as_completed(in_flight):
                    fut.result()

        # Optional bounded-queue HTTP 429 burst phase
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
            counts["burst_errors"] = burst_stats["errors"]
            counts["total_requests"] += burst_stats["total"]
            counts["sync_ok"] += burst_stats["http_200"]
            counts["completed_ok"] += burst_stats["http_200"]
            counts["http_429"] += burst_stats["http_429"]
            counts["unexpected_errors"] += burst_stats["errors"]
            errors.extend(burst_stats["error_msgs"])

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
                    if (
                        int(snap.get("requests_active", 0)) == 0
                        and int(snap.get("queue_depth", 0)) == 0
                    ):
                        break
            except Exception as exc:
                health_errors.append(f"final /health error: {exc}")
            time.sleep(0.05)

        duration_s = round(time.monotonic() - t0, 3)

        rss_vals = [float(s.get("rss_mib", 0.0)) for s in health_samples if s.get("rss_mib") is not None]
        rss_peak_mib = max(rss_vals) if rss_vals else rss_baseline_mib
        rss_final_mib = float(final_health.get("rss_mib", rss_peak_mib))
        rss_drift_mib = round(max(0.0, rss_peak_mib - rss_baseline_mib), 3)

        final_active = int(final_health.get("requests_active", -1))
        final_queued = int(final_health.get("queue_depth", -1))
        final_cancelled = int(final_health.get("requests_cancelled", 0))
        observed_cancels = final_cancelled - initial_cancelled
        counts["observed_cancels"] = observed_cancels
        final_restarts = int(final_health.get("engine_restarts", 0))
        restarts_delta = final_restarts - initial_restarts

        burst_capacity = max_concurrent_srv + max_queue_srv
        burst_429_ok = True
        if burst_429 > 0:
            if counts["burst_errors"] != 0:
                burst_429_ok = False
            elif burst_429 > burst_capacity and counts["burst_429"] == 0:
                burst_429_ok = False

        checks = {
            "server_ready_end": final_health.get("ready") is True,
            "zero_stuck_slots": (final_active == 0 and final_queued == 0),
            "exact_cancel_accounting": (observed_cancels == counts["expected_cancels"]),
            "zero_engine_restarts": (final_restarts == 0 and restarts_delta == 0),
            "rss_drift_ok": (rss_drift_mib <= max_rss_drift_mib),
            "all_completed_valid": (counts["unexpected_errors"] == 0 and counts["completed_ok"] > 0),
            "burst_429_ok": burst_429_ok,
            "health_polls_ok": (len(health_samples) >= 2 and len(health_errors) == 0),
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
                f"429 burst check failed: burst_429={counts['burst_429']}, burst_errors={counts['burst_errors']} "
                f"(burst_size={burst_429}, server_capacity={burst_capacity})"
            )
        if not checks["health_polls_ok"]:
            failures.append(f"health polling failed: samples={len(health_samples)}, errors={health_errors[:5]}")

        return {
            "passed": len(failures) == 0,
            "url": target_url,
            "duration_s": duration_s,
            "config": {
                "requests": requests_count,
                "duration_sec": duration_sec,
                "concurrency": eff_concurrency,
                "cancel_rate": cancel_rate,
                "burst_429": burst_429,
                "max_rss_drift_mib": max_rss_drift_mib,
                "seed": seed,
            },
            "counts": counts,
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
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            except OSError:
                proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    proc.kill()
                proc.wait(timeout=3.0)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Prolonged HTTP serving soak runner for serve_zako.py.")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="Target serve_zako.py base URL")
    ap.add_argument(
        "--spawn-cmd",
        default=None,
        help="Optional command to spawn serve_zako.py (supports {port} placeholder)",
    )
    ap.add_argument("--startup-timeout", type=float, default=30.0, help="Seconds to wait for /health ready")
    ap.add_argument("--requests", type=int, default=40, help="Number of mixed sync/SSE/cancel requests")
    ap.add_argument("--duration-sec", type=float, default=0.0, help="Optional max soak duration in seconds (0=no cap)")
    ap.add_argument("--concurrency", type=int, default=4, help="Concurrent client threads")
    ap.add_argument("--cancel-rate", type=float, default=0.2, help="Fraction of requests aborted mid-stream (0..1)")
    ap.add_argument("--burst-429", type=int, default=0, help="Simultaneous burst size to exercise HTTP 429 queue cap")
    ap.add_argument("--max-rss-drift-mib", type=float, default=64.0, help="Max allowed RSS drift in MiB")
    ap.add_argument("--health-poll-interval", type=float, default=0.15, help="Seconds between /health polls")
    ap.add_argument("--request-timeout", type=float, default=30.0, help="Per-request HTTP timeout in seconds")
    ap.add_argument("--prompt", default="hi", help="Prompt text for normal sync/SSE requests")
    ap.add_argument("--cancel-prompt", default="SLOW", help="Prompt text for mid-stream cancel requests")
    ap.add_argument("--max-tokens", type=int, default=16, help="max_tokens per request")
    ap.add_argument("--seed", type=int, default=42, help="PRNG seed for deterministic op mix")
    ap.add_argument("--out", default=None, help="Optional path to write soak JSON report")
    args = ap.parse_args(argv)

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
