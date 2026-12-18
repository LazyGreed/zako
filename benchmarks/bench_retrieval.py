#!/usr/bin/env python3
"""Long-context passcode retrieval over a native Qwen EngineWorker.

Builds needle-in-a-haystack prompts at 4K/32K/120K with a local tokenizer,
guards every request against the engine's ``--max-seq`` budget, records the
actual prompt length and needle depth, and compares greedy answer text and
token IDs across serving modes::

    ZAKO_RETRIEVAL_CMD='/path/to/zako-core --model /path/to/model \
        --max-seq 131072 --serve-batch --kv fp4' \
    ZAKO_RETRIEVAL_TOKENIZER=/path/to/tokenizer.json \
    python benchmarks/bench_retrieval.py --modes nospec,hybrid

Exit codes: 0 every mode retrieved the passcode, 1 a miss or cross-mode
mismatch, 2 missing configuration or no admitted case.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
CMD_ENV = "ZAKO_RETRIEVAL_CMD"
TOKENIZER_ENV = "ZAKO_RETRIEVAL_TOKENIZER"
CONTEXT_LENGTHS = (4096, 32768, 120000)
DEPTHS = (0.10, 0.50, 0.90)
DEFAULT_MODES = ("nospec", "hybrid")
DEFAULT_MAX_NEW = 32
DEFAULT_TIMEOUT_S = 900.0
FILLER_TEXT = (
    "The archive clerk logs each shelf, box, and folder in order. "
    "Nothing on this page is unusual, and the record continues below. "
)


class TokenizerLike(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str: ...


class LocalTokenizer:
    """Thin list-in/list-out adapter over a local ``tokenizer.json``."""

    def __init__(self, path: Path | str):
        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_file(str(path))

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return self._tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)


@dataclass(frozen=True)
class RetrievalCase:
    length: int
    depth: float
    passcode: str
    prompt_ids: tuple[int, ...]
    needle_at: int
    actual_tokens: int
    actual_depth: float


@dataclass(frozen=True)
class ModeResult:
    mode: str
    tokens: tuple[int, ...]
    answer: str
    hit: bool


@dataclass(frozen=True)
class RetrievalResult:
    case: RetrievalCase
    modes: tuple[ModeResult, ...]


def passcode_for(length: int, depth: float) -> str:
    """Deterministic five-digit passcode per (length, depth) case."""
    return f"{(length * 7919 + round(depth * 1000) * 104729) % 90000 + 10000:05d}"


def _fill(block_ids: Sequence[int], count: int) -> list[int]:
    if count <= 0:
        return []
    if not block_ids:
        raise ValueError("tokenizer produced no filler tokens")
    out: list[int] = []
    while len(out) < count:
        out.extend(block_ids)
    return out[:count]


def build_case(tok: TokenizerLike, length: int, depth: float) -> RetrievalCase:
    """Assemble one retrieval prompt of exactly ``length`` tokens."""
    if not 0.0 <= depth <= 1.0:
        raise ValueError(f"depth must be in [0, 1], got {depth}")
    passcode = passcode_for(length, depth)
    prefix = "You are auditing a long archive of routine records.\n"
    needle = f"\n[ARCHIVE RECORD] The vault passcode is {passcode}. Preserve it exactly.\n"
    suffix = (
        "\nQuestion: what is the vault passcode from the archive? "
        "Answer with the digits only.\n"
    )
    prefix_ids = tok.encode(prefix, add_special_tokens=False)
    needle_ids = tok.encode(needle, add_special_tokens=False)
    suffix_ids = tok.encode(suffix, add_special_tokens=False)
    filler_len = length - len(prefix_ids) - len(needle_ids) - len(suffix_ids)
    if filler_len < 0:
        raise ValueError(f"length {length} is too short for the retrieval prompt")
    block_ids = tok.encode(FILLER_TEXT, add_special_tokens=False)
    before = int(depth * filler_len)
    prompt_ids = (
        prefix_ids
        + _fill(block_ids, before)
        + needle_ids
        + _fill(block_ids, filler_len - before)
        + suffix_ids
    )
    needle_at = len(prefix_ids) + before
    actual_tokens = len(prompt_ids)
    return RetrievalCase(
        length=length,
        depth=depth,
        passcode=passcode,
        prompt_ids=tuple(prompt_ids),
        needle_at=needle_at,
        actual_tokens=actual_tokens,
        actual_depth=needle_at / actual_tokens,
    )


def parse_max_seq(cmd: Sequence[str]) -> int:
    """Read ``--max-seq N`` / ``--max-seq=N`` from an engine command; 0 = unset."""
    for index, arg in enumerate(cmd):
        if arg == "--max-seq":
            if index + 1 >= len(cmd):
                raise ValueError("--max-seq requires a value")
            return int(cmd[index + 1])
        if arg.startswith("--max-seq="):
            return int(arg.split("=", 1)[1])
    return 0


def admit(prompt_tokens: int, max_new: int, max_seq: int) -> tuple[bool, str]:
    """Max-seq guard: 0 disables it, otherwise prompt + generation must fit."""
    if prompt_tokens <= 0:
        return False, "empty prompt"
    if max_seq > 0 and prompt_tokens + max_new > max_seq:
        return False, (
            f"prompt {prompt_tokens} + max_new {max_new} exceeds --max-seq {max_seq}"
        )
    return True, ""


def build_plan(
    tok: TokenizerLike,
    lengths: Sequence[int],
    depths: Sequence[float],
    max_new: int,
    max_seq: int,
) -> tuple[list[RetrievalCase], list[tuple[int, float, str]]]:
    """Build admitted cases plus explicit (length, depth, reason) skips."""
    cases: list[RetrievalCase] = []
    skips: list[tuple[int, float, str]] = []
    for length in lengths:
        for depth in depths:
            case = build_case(tok, length, depth)
            admitted, reason = admit(case.actual_tokens, max_new, max_seq)
            if admitted:
                cases.append(case)
            else:
                skips.append((length, depth, reason))
    return cases, skips


def digits(text: str) -> str:
    return "".join(re.findall(r"\d", text))


def generate(
    worker: Any,
    prompt_ids: Sequence[int],
    mode: str,
    max_new: int,
    timeout_s: float,
) -> tuple[int, ...]:
    tokens: list[int] = []
    for event, payload in worker.stream_tokens(
        list(prompt_ids),
        max_new,
        [],
        mode=mode,
        sampling={"temperature": 0.0},
        timeout_s=timeout_s,
    ):
        if event in ("tokens", "tok"):
            tokens.extend(int(token) for token in payload)
    if not tokens:
        raise AssertionError(f"mode {mode}: engine produced no tokens")
    return tuple(tokens)


def compare_modes(case: RetrievalCase, modes: Sequence[ModeResult]) -> None:
    if not modes:
        raise AssertionError(f"{case.length}@{case.depth}: no mode results")
    first = modes[0]
    for other in modes[1:]:
        if other.tokens != first.tokens:
            raise AssertionError(
                f"{case.length}@{case.depth}: mode {other.mode} token IDs differ "
                f"from {first.mode}"
            )
        if other.answer != first.answer:
            raise AssertionError(
                f"{case.length}@{case.depth}: mode {other.mode} answer "
                f"{other.answer!r} differs from {first.mode} {first.answer!r}"
            )


def run_retrieval(
    tok: TokenizerLike,
    worker: Any,
    cases: Sequence[RetrievalCase],
    modes: Sequence[str],
    *,
    max_new: int = DEFAULT_MAX_NEW,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> list[RetrievalResult]:
    modes = tuple(modes)
    if not modes:
        raise ValueError("at least one mode is required")
    results: list[RetrievalResult] = []
    for case in cases:
        per_mode: list[ModeResult] = []
        for mode in modes:
            tokens = generate(worker, case.prompt_ids, mode, max_new, timeout_s)
            answer = tok.decode(list(tokens), skip_special_tokens=True).strip()
            per_mode.append(
                ModeResult(
                    mode=mode,
                    tokens=tokens,
                    answer=answer,
                    hit=digits(answer) == case.passcode,
                )
            )
        compare_modes(case, per_mode)
        results.append(RetrievalResult(case=case, modes=tuple(per_mode)))
    return results


def results_json(results: Sequence[RetrievalResult]) -> list[dict[str, Any]]:
    return [
        {
            "length": result.case.length,
            "depth": result.case.depth,
            "actual_tokens": result.case.actual_tokens,
            "actual_depth": result.case.actual_depth,
            "passcode": result.case.passcode,
            "modes": [
                {
                    "mode": mode.mode,
                    "tokens": list(mode.tokens),
                    "answer": mode.answer,
                    "hit": mode.hit,
                }
                for mode in result.modes
            ],
        }
        for result in results
    ]


def engine_worker(
    cmd: Sequence[str],
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_inflight: int = 1,
    extra_env: Optional[dict[str, str]] = None,
) -> Any:
    tools = REPO_ROOT / "engines/zako/tools"
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))
    from zako_serving.native import EngineWorker

    return EngineWorker(
        list(cmd),
        max_inflight=max_inflight,
        token_stall_timeout_s=timeout_s,
        extra_env=extra_env,
    )


def _csv(raw: str, cast: Any) -> tuple[Any, ...]:
    return tuple(cast(part) for part in raw.split(",") if part.strip())


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine-cmd", default=os.environ.get(CMD_ENV, ""))
    parser.add_argument("--tokenizer", default=os.environ.get(TOKENIZER_ENV, ""))
    parser.add_argument("--lengths", default=",".join(str(n) for n in CONTEXT_LENGTHS))
    parser.add_argument("--depths", default=",".join(str(d) for d in DEPTHS))
    parser.add_argument("--modes", default=",".join(DEFAULT_MODES))
    parser.add_argument("--max-new", type=int, default=DEFAULT_MAX_NEW)
    parser.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S)
    parser.add_argument("--json-out", default="")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not args.engine_cmd.strip():
        print(f"error: --engine-cmd or {CMD_ENV} required", file=sys.stderr)
        return 2
    if not args.tokenizer.strip():
        print(f"error: --tokenizer or {TOKENIZER_ENV} required", file=sys.stderr)
        return 2
    cmd = shlex.split(args.engine_cmd)
    max_seq = parse_max_seq(cmd)
    tok = LocalTokenizer(args.tokenizer)
    cases, skips = build_plan(
        tok,
        _csv(args.lengths, int),
        _csv(args.depths, float),
        args.max_new,
        max_seq,
    )
    for length, depth, reason in skips:
        print(f"SKIP {length}@{depth}: {reason}", file=sys.stderr)
    if not cases:
        print("error: no retrieval case fits the max-seq budget", file=sys.stderr)
        return 2
    worker = engine_worker(cmd, timeout_s=args.timeout_s)
    try:
        results = run_retrieval(
            tok,
            worker,
            cases,
            _csv(args.modes, str),
            max_new=args.max_new,
            timeout_s=args.timeout_s,
        )
    finally:
        worker.stop()
    failures = 0
    for result in results:
        for mode in result.modes:
            failures += not mode.hit
            print(
                f"{'PASS' if mode.hit else 'FAIL'} "
                f"{result.case.actual_tokens}@{result.case.actual_depth:.3f} "
                f"mode={mode.mode} answer={mode.answer!r}"
            )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results_json(results), indent=2))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
