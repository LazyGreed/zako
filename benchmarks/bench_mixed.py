#!/usr/bin/env python3
"""Bounded timestamped mixed-load replay over a JSONL trace.

Each non-empty trace line is one request::

    {"at": 0.0, "prompt": "short question", "deadline": 5.0, "max_tokens": 64, "kind": "short"}
    {"at": 0.5, "prompt": "long question ...", "deadline": 20.0, "max_tokens": 256, "kind": "long"}

``at`` is the arrival time in seconds from the trace start (non-decreasing) and
``deadline`` is seconds after arrival (default ``--deadline``).  ``id`` defaults
to ``req-<index>`` and ``kind`` to ``default``.  Requests replay through the
existing :func:`compare_serving.measure_request` streaming primitive with at
most ``max_in_flight`` concurrent calls.  A request joins the on-time goodput
count exactly once when it streamed non-empty output and completed by
``at + deadline``; queueing time counts against the deadline and the goodput
window runs through the drain tail.  Prompt text is sent to the endpoint but is
never written to the report.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import compare_serving as cs  # noqa: E402

SCHEMA_VERSION = "mixed_replay_v1"
DEFAULT_DEADLINE_S = 30.0
DEFAULT_MAX_IN_FLIGHT = 1


@dataclass(frozen=True)
class TraceItem:
    index: int
    request_id: str
    at: float
    prompt: str
    max_tokens: Optional[int]
    deadline_s: float
    kind: str = "default"


@dataclass(frozen=True)
class RequestOutcome:
    index: int
    request_id: str
    kind: str
    at: float
    started: float
    completed: float
    deadline_at: float
    status: str
    on_time: bool
    good: bool
    queue_ms: float
    e2e_ms: float
    error: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "id": self.request_id,
            "kind": self.kind,
            "at_s": round(self.at, 6),
            "started_s": round(self.started, 6),
            "completed_s": round(self.completed, 6),
            "deadline_at_s": round(self.deadline_at, 6),
            "status": self.status,
            "on_time": self.on_time,
            "good": self.good,
            "queue_ms": round(self.queue_ms, 3),
            "e2e_ms": round(self.e2e_ms, 3),
            "error": self.error,
        }


Send = Callable[[TraceItem], cs.RequestSample]
Clock = Callable[[], float]
Sleep = Callable[[float], None]


def _number(value: Any, field: str, line: int) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"line {line}: {field} must be a number")
    return float(value)


def load_trace(
    path: Path,
    *,
    default_deadline_s: float = DEFAULT_DEADLINE_S,
    default_max_tokens: Optional[int] = None,
) -> List[TraceItem]:
    """Parse and validate a JSONL trace without echoing prompt text."""
    items: List[TraceItem] = []
    seen_ids = set()
    previous_at: Optional[float] = None
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(record, Mapping):
                raise ValueError(f"line {line_number}: record must be a JSON object")
            at = _number(record.get("at"), "at", line_number)
            if at < 0:
                raise ValueError(f"line {line_number}: at must be >= 0")
            if previous_at is not None and at < previous_at:
                raise ValueError(f"line {line_number}: at must be non-decreasing")
            previous_at = at

            prompt = record.get("prompt")
            if not isinstance(prompt, str) or not prompt:
                raise ValueError(f"line {line_number}: prompt must be a non-empty string")

            deadline = _number(record.get("deadline", default_deadline_s), "deadline", line_number)
            if deadline <= 0:
                raise ValueError(f"line {line_number}: deadline must be > 0")

            max_tokens = record.get("max_tokens", default_max_tokens)
            if max_tokens is not None and (
                isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0
            ):
                raise ValueError(f"line {line_number}: max_tokens must be a positive integer")

            kind = record.get("kind", "default")
            if not isinstance(kind, str) or not kind:
                raise ValueError(f"line {line_number}: kind must be a non-empty string")

            request_id = record.get("id", f"req-{len(items)}")
            if not isinstance(request_id, str) or not request_id:
                raise ValueError(f"line {line_number}: id must be a non-empty string")
            if request_id in seen_ids:
                raise ValueError(f"line {line_number}: duplicate id")
            seen_ids.add(request_id)

            items.append(
                TraceItem(
                    index=len(items),
                    request_id=request_id,
                    at=at,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    deadline_s=deadline,
                    kind=kind,
                )
            )
    return items


def _sleep_until(target: float, clock: Clock, sleep: Sleep) -> None:
    while True:
        remaining = target - clock()
        if remaining <= 0:
            return
        sleep(remaining)


def _status(sample: cs.RequestSample) -> str:
    if not sample.ok:
        return "error"
    if not sample.chunks or not sample.completion_tokens:
        return "unexpected_output"
    return "ok"


def _outcome(
    future: "concurrent.futures.Future[cs.RequestSample]",
    item: TraceItem,
    started: float,
    completed: float,
) -> RequestOutcome:
    try:
        sample = future.result()
    except Exception as exc:  # transport or fixture failure
        sample = cs.RequestSample(ok=False, error=f"{type(exc).__name__}: {exc}")
    status = _status(sample)
    deadline_at = item.at + item.deadline_s
    on_time = completed <= deadline_at
    return RequestOutcome(
        index=item.index,
        request_id=item.request_id,
        kind=item.kind,
        at=item.at,
        started=started,
        completed=completed,
        deadline_at=deadline_at,
        status=status,
        on_time=on_time,
        good=status == "ok" and on_time,
        queue_ms=max(0.0, (started - item.at) * 1000.0),
        e2e_ms=max(0.0, (completed - item.at) * 1000.0),
        error=sample.error,
    )


def _window(outcomes: Sequence[RequestOutcome]) -> float:
    if not outcomes:
        return 0.0
    return max(0.0, max(o.completed for o in outcomes) - min(o.at for o in outcomes))


def summarize_outcomes(outcomes: Sequence[RequestOutcome]) -> Dict[str, Any]:
    """Count each request once: good, late, error, or unexpected output."""
    window = _window(outcomes)
    good = sum(1 for o in outcomes if o.good)
    return {
        "requests": len(outcomes),
        "good": good,
        "late": sum(1 for o in outcomes if o.status == "ok" and not o.on_time),
        "errors": sum(1 for o in outcomes if o.status == "error"),
        "unexpected_output": sum(1 for o in outcomes if o.status == "unexpected_output"),
        "window_s": round(window, 6),
        "goodput_rps": round(good / window, 6) if window > 0 else None,
    }


def build_report(
    outcomes: Sequence[RequestOutcome], *, include_outcomes: bool = False
) -> Dict[str, Any]:
    ordered = sorted(outcomes, key=lambda o: o.index)
    report: Dict[str, Any] = {"schema_version": SCHEMA_VERSION}
    report.update(summarize_outcomes(ordered))
    report["queue_ms"] = cs.summarize(o.queue_ms for o in ordered)
    report["e2e_ms"] = cs.summarize(o.e2e_ms for o in ordered)
    report["by_kind"] = {
        kind: summarize_outcomes([o for o in ordered if o.kind == kind])
        for kind in sorted({o.kind for o in ordered})
    }
    if include_outcomes:
        report["outcomes"] = [o.as_dict() for o in ordered]
    return report


def run_replay(
    items: Sequence[TraceItem],
    send: Send,
    *,
    clock: Clock = time.monotonic,
    sleep: Sleep = time.sleep,
    max_in_flight: int = DEFAULT_MAX_IN_FLIGHT,
    include_outcomes: bool = False,
) -> Dict[str, Any]:
    """Replay arrivals in order with bounded concurrency and timestamped starts."""
    if max_in_flight < 1:
        raise ValueError("max_in_flight must be >= 1")
    outcomes: List[RequestOutcome] = []
    pending = list(items)
    inflight: Dict["concurrent.futures.Future[cs.RequestSample]", Tuple[TraceItem, float]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_in_flight) as pool:
        while pending or inflight:
            now = clock()
            while pending and len(inflight) < max_in_flight and pending[0].at <= now:
                item = pending.pop(0)
                started = clock()
                inflight[pool.submit(send, item)] = (item, started)
            if not inflight:
                if pending:
                    _sleep_until(pending[0].at, clock, sleep)
                continue
            timeout = None
            if pending and len(inflight) < max_in_flight:
                timeout = max(0.0, pending[0].at - clock())
            done, _ = concurrent.futures.wait(
                inflight, timeout=timeout, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                item, started = inflight.pop(future)
                outcomes.append(_outcome(future, item, started, clock()))
    return build_report(outcomes, include_outcomes=include_outcomes)


def http_sender(
    base_url: str,
    model: str,
    *,
    temperature: float = 0.0,
    seed: Optional[int] = None,
    api_key: Optional[str] = None,
    timeout_s: float = cs.DEFAULT_TIMEOUT_S,
) -> Send:
    """Adapt the existing streaming request primitive to the replay protocol."""

    def send(item: TraceItem) -> cs.RequestSample:
        kwargs: Dict[str, Any] = {
            "temperature": temperature,
            "seed": seed,
            "api_key": api_key,
            "timeout_s": timeout_s,
        }
        if item.max_tokens is not None:
            kwargs["max_tokens"] = item.max_tokens
        return cs.measure_request(base_url, model, item.prompt, **kwargs)

    return send


def summary_line(report: Mapping[str, Any]) -> str:
    goodput = "n/a" if report["goodput_rps"] is None else f"{report['goodput_rps']:.3f} req/s"
    return (
        f"mixed: {report['good']}/{report['requests']} good, {report['late']} late, "
        f"{report['errors']} errors, {report['unexpected_output']} unexpected, "
        f"window {report['window_s']:.3f}s, goodput {goodput}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bounded timestamped mixed-load replay")
    parser.add_argument("--trace", type=Path, required=True, help="JSONL trace of timestamped requests")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible base URL")
    parser.add_argument("--model", default="default")
    parser.add_argument("--max-in-flight", type=int, default=DEFAULT_MAX_IN_FLIGHT)
    parser.add_argument("--deadline", type=float, default=DEFAULT_DEADLINE_S, help="Fallback deadline seconds")
    parser.add_argument("--max-tokens", type=int, default=None, help="Fallback max tokens per request")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=cs.DEFAULT_TIMEOUT_S)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--per-request", action="store_true", help="Embed per-request outcomes in JSON")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_in_flight < 1:
        print("error: --max-in-flight must be >= 1", file=sys.stderr)
        return 2
    try:
        items = load_trace(
            args.trace, default_deadline_s=args.deadline, default_max_tokens=args.max_tokens
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    report = run_replay(
        items,
        http_sender(
            args.base_url,
            args.model,
            temperature=args.temperature,
            seed=args.seed,
            api_key=args.api_key,
            timeout_s=args.timeout,
        ),
        max_in_flight=args.max_in_flight,
        include_outcomes=args.per_request,
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(summary_line(report))
    healthy = report["requests"] > 0 and report["errors"] == 0 and report["unexpected_output"] == 0
    return 0 if healthy else 1


if __name__ == "__main__":
    raise SystemExit(main())
