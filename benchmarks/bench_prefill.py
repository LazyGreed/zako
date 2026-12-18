#!/usr/bin/env python3
"""Focused cold-prefill ZAKO_PF_CHUNK sweep for Qwen on the native EngineWorker.

Each chunk size starts a fresh EngineWorker with the prefix cache disabled and
ZAKO_PF_CHUNK pinned, then runs the same prompt token IDs once under greedy
sampling. Generated token IDs must match the first (baseline) chunk exactly: a
chunk size may change timing, never the greedy result. TTFT is measured on the
token stream; prefill time is derived from the prefill_tps the engine reports on
its DONE line when available.

Chunk values are validated against the envelope both ZAKO loaders honor:
128..4096 in steps of 128. zako-core additionally accepts 64..32768 in steps of
64, while zako-lamq14 only accepts 128..4096 in steps of 128; staying inside the
common envelope keeps a requested value from being silently ignored or rounded.

Usage:
    python benchmarks/bench_prefill.py --prompt-ids 1,2,3 --chunks 512,1024 \
        --max-new 8 --out /tmp/zako-v59/prefill.json -- \
        ./engines/zako/zako-core --model ... --serve-stdin
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

PF_CHUNK_MIN = 128
PF_CHUNK_MAX = 4096
PF_CHUNK_STEP = 128
DEFAULT_PF_CHUNKS: Tuple[int, ...] = (512, 1024, 2048, 4096)
DEFAULT_MAX_NEW = 8

WorkerFactory = Callable[[int], Any]


def validate_pf_chunks(chunks: Iterable[int]) -> Tuple[int, ...]:
    """Deduplicate chunk sizes, rejecting values an engine would ignore or round."""
    out: List[int] = []
    for chunk in chunks:
        if isinstance(chunk, bool) or not isinstance(chunk, int):
            raise ValueError(f"ZAKO_PF_CHUNK must be an integer, got {chunk!r}")
        if chunk < PF_CHUNK_MIN or chunk > PF_CHUNK_MAX or chunk % PF_CHUNK_STEP:
            raise ValueError(
                f"ZAKO_PF_CHUNK={chunk} unsupported: use {PF_CHUNK_MIN}..{PF_CHUNK_MAX} "
                f"in steps of {PF_CHUNK_STEP} (the common zako-core/zako-lamq14 envelope)"
            )
        if chunk not in out:
            out.append(chunk)
    if not out:
        raise ValueError("ZAKO_PF_CHUNK sweep needs at least one chunk size")
    return tuple(out)


def worker_env(pf_chunk: int) -> Dict[str, str]:
    """Pin one cold-prefill run: fixed chunk, prefix cache explicitly off."""
    return {"ZAKO_PF_CHUNK": str(int(pf_chunk)), "ZAKO_PREFIX_CACHE": "0"}


def _positive_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        return None
    return value


def prefill_timing(
    prompt_tokens: int, stats: Mapping[str, Any]
) -> Tuple[Optional[float], Optional[float]]:
    """Return (prefill_tps, prefill_ms) from DONE telemetry, or (None, None)."""
    tps = _positive_float(stats.get("prefill_tps"))
    if tps is None:
        return None, None
    return round(tps, 3), round(prompt_tokens * 1000.0 / tps, 3)


@dataclass(frozen=True)
class PrefillRun:
    pf_chunk: int
    token_ids: Tuple[int, ...]
    ttft_ms: Optional[float]
    prefill_tps: Optional[float]
    prefill_ms: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pf_chunk": self.pf_chunk,
            "token_ids": list(self.token_ids),
            "ttft_ms": self.ttft_ms,
            "prefill_tps": self.prefill_tps,
            "prefill_ms": self.prefill_ms,
        }


@dataclass(frozen=True)
class SweepReport:
    prompt_tokens: int
    baseline_chunk: int
    runs: Tuple[PrefillRun, ...]

    def mismatches(self) -> Tuple[int, ...]:
        """Chunks whose greedy IDs differ from the baseline run."""
        if not self.runs:
            return ()
        baseline = self.runs[0].token_ids
        return tuple(run.pf_chunk for run in self.runs if run.token_ids != baseline)

    @property
    def exact_match(self) -> bool:
        return not self.mismatches()

    def fastest_ttft(self) -> Optional[PrefillRun]:
        timed = [run for run in self.runs if run.ttft_ms is not None]
        return min(timed, key=lambda run: run.ttft_ms) if timed else None

    def to_dict(self) -> Dict[str, Any]:
        fastest = self.fastest_ttft()
        return {
            "prompt_tokens": self.prompt_tokens,
            "baseline_chunk": self.baseline_chunk,
            "exact_match": self.exact_match,
            "mismatched_chunks": list(self.mismatches()),
            "fastest_ttft_chunk": fastest.pf_chunk if fastest else None,
            "runs": [run.to_dict() for run in self.runs],
        }


def run_once(
    worker: Any,
    prompt_ids: Sequence[int],
    max_new: int,
    stop_ids: Sequence[int] = (),
    pf_chunk: int = 0,
    clock: Callable[[], float] = time.perf_counter,
) -> PrefillRun:
    """One greedy cold-prefill request; TTFT is the first streamed token."""
    prompt = list(prompt_ids)
    start = clock()
    ttft_ms: Optional[float] = None
    token_ids: List[int] = []
    stats: Mapping[str, Any] = {}
    for event, payload in worker.stream_tokens(
        prompt, max_new, list(stop_ids), sampling={"temperature": 0.0}
    ):
        if event == "tokens":
            if ttft_ms is None:
                ttft_ms = round((clock() - start) * 1000.0, 3)
            token_ids.extend(payload)
        elif event == "done":
            stats = payload or {}
    tps, prefill_ms = prefill_timing(len(prompt), stats)
    return PrefillRun(
        pf_chunk=pf_chunk,
        token_ids=tuple(token_ids),
        ttft_ms=ttft_ms,
        prefill_tps=tps,
        prefill_ms=prefill_ms,
    )


def run_sweep(
    worker_factory: WorkerFactory,
    prompt_ids: Sequence[int],
    chunks: Iterable[int] = DEFAULT_PF_CHUNKS,
    max_new: int = DEFAULT_MAX_NEW,
    stop_ids: Sequence[int] = (),
    clock: Callable[[], float] = time.perf_counter,
) -> SweepReport:
    """Run the identical prompt once per chunk and compare greedy IDs exactly."""
    chunk_list = validate_pf_chunks(chunks)
    if not prompt_ids:
        raise ValueError("prompt_ids must not be empty")
    if max_new <= 0:
        raise ValueError("max_new must be positive")
    runs: List[PrefillRun] = []
    for chunk in chunk_list:
        worker = worker_factory(chunk)
        try:
            runs.append(
                run_once(worker, prompt_ids, max_new, stop_ids, pf_chunk=chunk, clock=clock)
            )
        finally:
            worker.stop()
    return SweepReport(
        prompt_tokens=len(prompt_ids), baseline_chunk=chunk_list[0], runs=tuple(runs)
    )


def make_worker_factory(
    cmd: Sequence[str],
    mode: str = "nospec",
    startup_timeout_s: float = 180.0,
    request_timeout_s: float = 300.0,
) -> WorkerFactory:
    """EngineWorker factory; the serving import stays out of offline test runs."""
    tools_dir = str(Path(__file__).resolve().parent.parent / "engines/zako/tools")

    def factory(pf_chunk: int) -> Any:
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        from zako_serving import native  # type: ignore

        return native.EngineWorker(
            list(cmd),
            default_mode=mode,
            startup_timeout_s=startup_timeout_s,
            request_timeout_s=request_timeout_s,
            extra_env=worker_env(pf_chunk),
        )

    return factory


def _csv_ints(text: str) -> List[int]:
    return [int(part) for part in text.split(",") if part.strip()]


def parse_chunks(text: str) -> Tuple[int, ...]:
    return validate_pf_chunks(_csv_ints(text))


def parse_ids(text: str, *, required: bool = True) -> Tuple[int, ...]:
    ids = tuple(_csv_ints(text))
    if required and not ids:
        raise ValueError("token ID list must not be empty")
    if any(token_id < 0 for token_id in ids):
        raise ValueError("token IDs must be non-negative")
    return ids


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Sweep ZAKO_PF_CHUNK for cold Qwen prefill and check greedy parity.",
    )
    ap.add_argument(
        "--prompt-ids",
        required=True,
        help="comma-separated prompt token IDs (identical for every chunk)",
    )
    ap.add_argument(
        "--chunks",
        default=",".join(str(chunk) for chunk in DEFAULT_PF_CHUNKS),
        help="comma-separated ZAKO_PF_CHUNK values",
    )
    ap.add_argument(
        "--max-new", type=int, default=DEFAULT_MAX_NEW, help="greedy tokens per chunk"
    )
    ap.add_argument("--stop-ids", default="", help="comma-separated stop token IDs")
    ap.add_argument(
        "--mode", default="nospec", help="EngineWorker default mode (default: nospec)"
    )
    ap.add_argument(
        "--timeout-s", type=float, default=300.0, help="per-request timeout in seconds"
    )
    ap.add_argument("--out", default=None, help="also write the JSON report here")
    ap.add_argument(
        "cmd",
        nargs=argparse.REMAINDER,
        help="engine command after --, e.g. ./engines/zako/zako-core --model ... --serve-stdin",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("engine command required after --")
    try:
        chunks = parse_chunks(args.chunks)
        prompt_ids = parse_ids(args.prompt_ids)
        stop_ids = parse_ids(args.stop_ids, required=False)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    factory = make_worker_factory(cmd, mode=args.mode, request_timeout_s=args.timeout_s)
    report = run_sweep(factory, prompt_ids, chunks, args.max_new, stop_ids)
    payload = json.dumps(report.to_dict(), indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if report.exact_match else 1


if __name__ == "__main__":
    raise SystemExit(main())
