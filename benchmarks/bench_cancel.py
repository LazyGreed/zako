#!/usr/bin/env python3
"""Opt-in paired gateway/direct-worker streaming abort probe.

For each endpoint and each cancel mode it opens an OpenAI-compatible streaming
chat request, starts a concurrent survivor request, aborts the first request
either on its first token or at a deadline before the first token, then runs a
follow-up request.  Only client-observable facts are reported: the abort itself,
survivor completion, and follow-up latency/usage.  Worker/engine lease release is
internal and is always reported separately as NOT OBSERVED.

Usage:
    python benchmarks/bench_cancel.py \
        --gateway-url http://127.0.0.1:8989/v1 \
        --direct-url http://127.0.0.1:8990/v1 \
        --model qwen4 --modes first-token,before-first \
        --before-first-ms 750 --json-out cancel-probe.json

No endpoint is contacted unless an explicit URL is supplied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import queue
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Protocol, Sequence, Tuple

SCHEMA_VERSION = "cancel_probe_v1"
DEFAULT_PROMPT = "Count from one to twenty, one number per line."
MODES = ("first-token", "before-first")
INTERNAL_RELEASE_UNOBSERVED = "NOT OBSERVED"


class StreamResponse(Protocol):
    def events(self) -> Iterator[Mapping[str, Any]]: ...

    def close(self) -> None: ...


OpenStream = Callable[[], StreamResponse]


def _int_or_none(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _round(value: Optional[float], digits: int = 3) -> Optional[float]:
    return None if value is None else round(value, digits)


def chat_url(base_url: str) -> str:
    """Normalize a base URL or /v1 URL to the chat-completions route."""
    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return f"{url}/chat/completions"


def iter_sse(lines: Iterable[bytes]) -> Iterator[Mapping[str, Any]]:
    for raw_line in lines:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            event = json.loads(data)
        except json.JSONDecodeError:
            continue
        if isinstance(event, Mapping):
            yield event


class HttpStreamResponse:
    def __init__(self, response: Any):
        self._response = response

    def events(self) -> Iterator[Mapping[str, Any]]:
        yield from iter_sse(self._response)

    def close(self) -> None:
        self._response.close()


def open_http_stream(
    base_url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int = 64,
    temperature: float = 0.0,
    seed: Optional[int] = None,
    api_key: Optional[str] = None,
    timeout_s: float = 120.0,
    include_usage: bool = True,
) -> StreamResponse:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    if seed is not None:
        payload["seed"] = seed
    if include_usage:
        payload["stream_options"] = {"include_usage": True}
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        chat_url(base_url), data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    return HttpStreamResponse(urllib.request.urlopen(request, timeout=timeout_s))


@dataclass
class StreamObservation:
    started_at: float
    first_token_ms: Optional[float] = None
    stop_ms: Optional[float] = None
    abort_ms: Optional[float] = None
    chunks: int = 0
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    finish_reason: Optional[str] = None
    cancel_reason: Optional[str] = None
    error: Optional[str] = None
    close_error: Optional[str] = None
    reader_stopped: Optional[bool] = None
    completed: bool = False

    @property
    def aborted(self) -> bool:
        return self.cancel_reason in ("first_token", "deadline")

    @property
    def failed(self) -> bool:
        return self.error is not None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "completed": self.completed,
            "aborted": self.aborted,
            "failed": self.failed,
            "first_token_ms": _round(self.first_token_ms),
            "stop_ms": _round(self.stop_ms),
            "abort_ms": _round(self.abort_ms),
            "chunks": self.chunks,
            "usage": {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "cached_tokens": self.cached_tokens,
            },
            "finish_reason": self.finish_reason,
            "cancel_reason": self.cancel_reason,
            "error": self.error,
            "close_error": self.close_error,
            "reader_stopped": self.reader_stopped,
        }


def _apply_event(obs: StreamObservation, event: Mapping[str, Any], at: float) -> None:
    usage = event.get("usage")
    if isinstance(usage, Mapping):
        for attr, key in (
            ("prompt_tokens", "prompt_tokens"),
            ("completion_tokens", "completion_tokens"),
        ):
            value = _int_or_none(usage.get(key))
            if value is not None:
                setattr(obs, attr, value)
        details = usage.get("prompt_tokens_details")
        if isinstance(details, Mapping):
            cached = _int_or_none(details.get("cached_tokens"))
            if cached is not None:
                obs.cached_tokens = cached

    choices = event.get("choices") or []
    if not choices or not isinstance(choices[0], Mapping):
        return
    choice = choices[0]
    finish = choice.get("finish_reason")
    if finish:
        obs.finish_reason = str(finish)
    delta = choice.get("delta")
    if not isinstance(delta, Mapping):
        return
    has_token = bool(delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"))
    if not has_token:
        return
    obs.chunks += 1
    if obs.first_token_ms is None:
        obs.first_token_ms = (at - obs.started_at) * 1000.0


def _read_events(
    response: StreamResponse,
    events: "queue.Queue[Tuple[str, float, Any]]",
    stop: threading.Event,
) -> None:
    try:
        for event in response.events():
            events.put(("event", time.perf_counter(), event))
            if stop.is_set():
                return
        events.put(("done", time.perf_counter(), None))
    except BaseException as exc:  # surface reader failures, including close races
        events.put(("error", time.perf_counter(), exc))


def observe_response(
    response: StreamResponse,
    *,
    timeout_s: float,
    cancel_mode: Optional[str] = None,
    before_first_ms: Optional[float] = None,
    started_at: Optional[float] = None,
) -> StreamObservation:
    """Consume one stream, optionally aborting on first token or a pre-token deadline."""
    if cancel_mode is not None and cancel_mode not in MODES:
        raise ValueError(f"unknown cancel mode: {cancel_mode}")
    if timeout_s <= 0:
        raise ValueError("timeout_s must be positive")

    obs = StreamObservation(started_at=started_at if started_at is not None else time.perf_counter())
    events: "queue.Queue[Tuple[str, float, Any]]" = queue.Queue()
    stop = threading.Event()
    reader = threading.Thread(target=_read_events, args=(response, events, stop), daemon=True)
    reader.start()

    deadline = obs.started_at + timeout_s
    cancel_deadline = (
        obs.started_at + before_first_ms / 1000.0
        if cancel_mode == "before-first" and before_first_ms is not None
        else None
    )
    try:
        while True:
            now = time.perf_counter()
            if now >= deadline:
                obs.cancel_reason = "timeout"
                obs.error = f"TimeoutError: stream exceeded {timeout_s:g}s"
                obs.stop_ms = (now - obs.started_at) * 1000.0
                break
            if cancel_deadline is not None and obs.first_token_ms is None and now >= cancel_deadline:
                obs.cancel_reason = "deadline"
                obs.stop_ms = (now - obs.started_at) * 1000.0
                break
            wait = deadline - now
            if cancel_deadline is not None and obs.first_token_ms is None:
                wait = min(wait, max(0.0, cancel_deadline - now))
            try:
                kind, at, payload = events.get(timeout=wait)
            except queue.Empty:
                now = time.perf_counter()
                if cancel_deadline is not None and obs.first_token_ms is None and now >= cancel_deadline:
                    obs.cancel_reason = "deadline"
                    obs.stop_ms = (now - obs.started_at) * 1000.0
                    break
                continue

            if kind == "event":
                _apply_event(obs, payload, at)
                if cancel_mode == "first-token" and obs.first_token_ms is not None:
                    obs.cancel_reason = "first_token"
                    obs.stop_ms = (at - obs.started_at) * 1000.0
                    break
            elif kind == "done":
                obs.completed = True
                obs.stop_ms = (at - obs.started_at) * 1000.0
                break
            else:  # reader error
                obs.error = f"{type(payload).__name__}: {payload}"
                obs.stop_ms = (at - obs.started_at) * 1000.0
                break
    finally:
        if obs.cancel_reason in ("first_token", "deadline"):
            obs.abort_ms = obs.stop_ms
        if obs.cancel_reason is not None or not obs.completed:
            stop.set()
        try:
            response.close()
        except Exception as exc:
            obs.close_error = f"{type(exc).__name__}: {exc}"
        reader.join(timeout=2.0)
        obs.reader_stopped = not reader.is_alive()
    return obs


def observe_stream(
    open_stream: OpenStream,
    *,
    timeout_s: float,
    cancel_mode: Optional[str] = None,
    before_first_ms: Optional[float] = None,
) -> StreamObservation:
    started = time.perf_counter()
    try:
        response = open_stream()
    except Exception as exc:
        return StreamObservation(
            started_at=started,
            stop_ms=(time.perf_counter() - started) * 1000.0,
            error=f"{type(exc).__name__}: {exc}",
        )
    return observe_response(
        response,
        timeout_s=timeout_s,
        cancel_mode=cancel_mode,
        before_first_ms=before_first_ms,
        started_at=started,
    )


def run_probe(
    open_stream: OpenStream,
    *,
    mode: str,
    before_first_ms: float,
    timeout_s: float,
    survivor_timeout_s: float,
    followup_timeout_s: float,
) -> Dict[str, Any]:
    """Abort one stream, keep a concurrent survivor, then measure a follow-up."""
    if mode not in MODES:
        raise ValueError(f"unknown cancel mode: {mode}")

    started = time.perf_counter()
    try:
        abort_response: Optional[StreamResponse] = open_stream()
        abort_open_error: Optional[str] = None
    except Exception as exc:
        abort_response = None
        abort_open_error = f"{type(exc).__name__}: {exc}"

    survivor_box: Dict[str, Any] = {}

    def run_survivor() -> None:
        try:
            survivor_box["result"] = observe_stream(open_stream, timeout_s=survivor_timeout_s).as_dict()
        except Exception as exc:
            survivor_box["result"] = {
                "completed": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

    survivor_thread = threading.Thread(target=run_survivor, daemon=True)
    survivor_thread.start()

    if abort_response is not None:
        abort = observe_response(
            abort_response,
            timeout_s=timeout_s,
            cancel_mode=mode,
            before_first_ms=before_first_ms if mode == "before-first" else None,
            started_at=started,
        ).as_dict()
    else:
        abort = StreamObservation(
            started_at=started,
            stop_ms=(time.perf_counter() - started) * 1000.0,
            error=abort_open_error,
        ).as_dict()

    survivor_thread.join(timeout=survivor_timeout_s + 5.0)
    survivor = survivor_box.get("result") or {
        "completed": False,
        "error": "survivor did not finish",
    }
    survivor["thread_finished"] = not survivor_thread.is_alive()

    followup_started = time.perf_counter()
    followup = observe_stream(open_stream, timeout_s=followup_timeout_s).as_dict()

    gap_ms: Optional[float] = None
    if abort.get("stop_ms") is not None:
        abort_finished_at = started + abort["stop_ms"] / 1000.0
        gap_ms = max(0.0, (followup_started - abort_finished_at) * 1000.0)

    expected_abort = "first_token" if mode == "first-token" else "deadline"
    abort_exercised = abort.get("cancel_reason") == expected_abort and (
        mode != "before-first" or abort.get("first_token_ms") is None
    )
    recovered = bool(survivor.get("completed")) and bool(followup.get("completed"))
    return {
        "mode": mode,
        "abort": abort,
        "survivor": survivor,
        "followup": followup,
        "abort_exercised": abort_exercised,
        "observable_recovery": {
            "survivor_completed": bool(survivor.get("completed")),
            "followup_completed": bool(followup.get("completed")),
            "recovered": recovered,
            "followup_started_after_abort_ms": _round(gap_ms),
            "followup_ttft_ms": followup.get("first_token_ms"),
            "followup_total_ms": followup.get("stop_ms"),
            "note": "Recovery is only what a completed survivor/follow-up stream shows.",
        },
        "internal_release": {
            "observed": False,
            "status": INTERNAL_RELEASE_UNOBSERVED,
            "note": "Closing the client stream does not observe worker/engine lease release.",
        },
    }


def probe_endpoint(
    name: str,
    url: str,
    open_stream: OpenStream,
    *,
    modes: Sequence[str],
    before_first_ms: float,
    timeout_s: float,
    survivor_timeout_s: float,
    followup_timeout_s: float,
) -> Dict[str, Any]:
    runs: List[Dict[str, Any]] = []
    for mode in modes:
        run = run_probe(
            open_stream,
            mode=mode,
            before_first_ms=before_first_ms,
            timeout_s=timeout_s,
            survivor_timeout_s=survivor_timeout_s,
            followup_timeout_s=followup_timeout_s,
        )
        run["endpoint"] = name
        run["url"] = url
        runs.append(run)
    return {"name": name, "url": url, "runs": runs}


def _lookup(run: Mapping[str, Any], path: Sequence[str]) -> Optional[float]:
    value: Any = run
    for part in path:
        if not isinstance(value, Mapping):
            return None
        value = value.get(part)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


COMPARE_METRICS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("abort_ms", ("abort", "abort_ms")),
    ("survivor_total_ms", ("survivor", "stop_ms")),
    ("followup_ttft_ms", ("followup", "first_token_ms")),
    ("followup_total_ms", ("followup", "stop_ms")),
    ("followup_completion_tokens", ("followup", "usage", "completion_tokens")),
)


def compare_endpoints(endpoints: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    by_name = {endpoint["name"]: endpoint for endpoint in endpoints}
    gateway = by_name.get("gateway")
    direct = by_name.get("direct")
    if gateway is None or direct is None:
        return []
    direct_runs = {run["mode"]: run for run in direct.get("runs", [])}
    rows: List[Dict[str, Any]] = []
    for gateway_run in gateway.get("runs", []):
        direct_run = direct_runs.get(gateway_run["mode"])
        if direct_run is None:
            continue
        for metric, path in COMPARE_METRICS:
            gateway_value = _lookup(gateway_run, path)
            direct_value = _lookup(direct_run, path)
            if gateway_value is None or direct_value is None:
                continue
            rows.append(
                {
                    "mode": gateway_run["mode"],
                    "metric": metric,
                    "gateway": _round(gateway_value),
                    "direct": _round(direct_value),
                    "gateway_minus_direct": _round(gateway_value - direct_value),
                }
            )
    return rows


def build_report(endpoints: Sequence[Mapping[str, Any]], config: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": dict(config),
        "endpoints": list(endpoints),
        "comparison": compare_endpoints(endpoints),
    }


def _fmt(value: Any) -> str:
    return "n/a" if value is None else str(value)


def render_summary(report: Mapping[str, Any]) -> str:
    lines = [
        "| Endpoint | Mode | Abort | First tok ms | Abort ms | Survivor | Follow-up TTFT ms | Follow-up total ms | Follow-up tokens | Recovery | Internal release |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for endpoint in report.get("endpoints", []):
        for run in endpoint.get("runs", []):
            abort = run["abort"]
            survivor = run["survivor"]
            followup = run["followup"]
            recovery = run["observable_recovery"]
            lines.append(
                f"| {endpoint['name']} | {run['mode']} | {_fmt(abort.get('cancel_reason'))} | "
                f"{_fmt(abort.get('first_token_ms'))} | {_fmt(abort.get('abort_ms'))} | "
                f"{'ok' if survivor.get('completed') else 'fail'} | "
                f"{_fmt(followup.get('first_token_ms'))} | {_fmt(followup.get('stop_ms'))} | "
                f"{_fmt(followup.get('usage', {}).get('completion_tokens'))} | "
                f"{'yes' if recovery.get('recovered') else 'no'} | "
                f"{run['internal_release']['status']} |"
            )
    return "\n".join(lines)


def parse_modes(raw: str) -> List[str]:
    modes: List[str] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if part not in MODES:
            raise ValueError(f"unknown mode {part!r}; choose from {', '.join(MODES)}")
        if part not in modes:
            modes.append(part)
    if not modes:
        raise ValueError("at least one mode is required")
    return modes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Paired gateway/direct-worker streaming abort probe")
    parser.add_argument("--gateway-url", help="Gateway OpenAI-compatible base URL")
    parser.add_argument("--direct-url", help="Direct worker OpenAI-compatible base URL")
    parser.add_argument("--model", default="default")
    prompt_group = parser.add_mutually_exclusive_group()
    prompt_group.add_argument("--prompt", default=DEFAULT_PROMPT)
    prompt_group.add_argument("--prompt-file", type=Path)
    parser.add_argument("--modes", default="first-token", help="Comma-separated: first-token,before-first")
    parser.add_argument("--before-first-ms", type=float, default=750.0)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--timeout", type=float, default=120.0, help="Abort stream timeout in seconds")
    parser.add_argument("--survivor-timeout", type=float, default=120.0)
    parser.add_argument("--followup-timeout", type=float, default=60.0)
    parser.add_argument("--no-stream-options", action="store_true", help="Omit stream_options.include_usage")
    parser.add_argument("--json-out", type=Path, default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    endpoints = [(name, url) for name, url in (("gateway", args.gateway_url), ("direct", args.direct_url)) if url]
    if not endpoints:
        print("error: pass --gateway-url and/or --direct-url", file=sys.stderr)
        return 2
    try:
        modes = parse_modes(args.modes)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.max_tokens < 1:
        print("error: --max-tokens must be >= 1", file=sys.stderr)
        return 2

    prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
    reports: List[Dict[str, Any]] = []
    for name, url in endpoints:
        def open_stream(url: str = url) -> StreamResponse:
            return open_http_stream(
                url,
                args.model,
                prompt,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                seed=args.seed,
                api_key=args.api_key,
                timeout_s=args.timeout,
                include_usage=not args.no_stream_options,
            )

        reports.append(
            probe_endpoint(
                name,
                url,
                open_stream,
                modes=modes,
                before_first_ms=args.before_first_ms,
                timeout_s=args.timeout,
                survivor_timeout_s=args.survivor_timeout,
                followup_timeout_s=args.followup_timeout,
            )
        )

    config = {
        "model": args.model,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "prompt_chars": len(prompt),
        "modes": modes,
        "before_first_ms": args.before_first_ms,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "seed": args.seed,
        "timeout_s": args.timeout,
        "survivor_timeout_s": args.survivor_timeout,
        "followup_timeout_s": args.followup_timeout,
        "stream_options_usage": not args.no_stream_options,
    }
    report = build_report(reports, config)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(render_summary(report))

    healthy = all(
        not run["abort"]["failed"] and run["observable_recovery"]["recovered"]
        for endpoint in report["endpoints"]
        for run in endpoint["runs"]
    )
    return 0 if healthy else 1


if __name__ == "__main__":
    raise SystemExit(main())
