#!/usr/bin/env python3
"""Greedy draft/verify sweep against the Qwen native batch CLI.

Spawns one ``zako-core --serve-batch`` process per configuration (nospec,
fixed ``--df-verify-t`` 2/4/8, adaptive) and drives the ADD/TOK/DONE protocol.
Greedy token ids must match the nospec baseline exactly. Decode throughput is
measured client-side; the engine-reported decode rate and ``avg_accept`` are
recorded when the DONE line exposes them.

Usage::

    python benchmarks/bench_draft.py \
        --engine-cmd "./engines/zako/zako-core --model /root/models/qwen4_iq.q4iq \
            --dflash /root/models/dflash2_q4.q4iq" \
        --prompt-ids 151644,872,198,9707,151645,198 --max-new 64
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_VERIFY_TS: Tuple[int, ...] = (2, 4, 8)
DEFAULT_TIMEOUT_S = 600.0
DEFAULT_MAX_SLOTS = 2
# Inherited engine knobs would silently change one arm of the sweep.
STALE_ENV_PREFIXES: Tuple[str, ...] = ("ZAKO_", "QWEN4_", "BW_")
MIN_VERIFY_T, MAX_VERIFY_T = 2, 8


class DraftMismatchError(RuntimeError):
    """Greedy token ids differ from the nospec baseline."""


class ProtocolError(RuntimeError):
    """The native batch CLI returned an unexpected line or count."""


@dataclass(frozen=True)
class DraftConfig:
    name: str
    mode: Optional[str] = None
    verify_t: Optional[int] = None

    def cli_args(self) -> List[str]:
        args: List[str] = []
        if self.mode is not None:
            args += ["--mode", self.mode]
        if self.verify_t is not None:
            args += ["--df-verify-t", str(self.verify_t)]
        return args


@dataclass
class DoneStats:
    completion_tokens: int
    prefill_tps: Optional[float] = None
    decode_tps: Optional[float] = None
    avg_accept: Optional[float] = None
    cached_tokens: Optional[int] = None
    extras: Dict[str, str] = field(default_factory=dict)

    @property
    def accepted(self) -> Optional[int]:
        for key in ("accepted", "accepted_tokens", "accept_count"):
            raw = self.extras.get(key)
            if raw is not None:
                try:
                    return int(raw)
                except ValueError:
                    return None
        return None


@dataclass
class RunResult:
    config: DraftConfig
    token_ids: List[int]
    wall_s: float
    prefill_tps: Optional[float]
    decode_tps: Optional[float]
    measured_decode_tps: Optional[float]
    e2e_tps: Optional[float]
    avg_accept: Optional[float]
    accepted: Optional[int]
    done_extras: Dict[str, str]

    @property
    def token_sha256(self) -> str:
        payload = ",".join(str(t) for t in self.token_ids).encode("ascii")
        return hashlib.sha256(payload).hexdigest()


def sweep_configs(verify_ts: Iterable[int] = DEFAULT_VERIFY_TS) -> List[DraftConfig]:
    ts = tuple(int(t) for t in verify_ts)
    bad = [t for t in ts if not MIN_VERIFY_T <= t <= MAX_VERIFY_T]
    if bad:
        raise ValueError(f"verify T outside {MIN_VERIFY_T}..{MAX_VERIFY_T}: {bad}")
    configs = [DraftConfig("nospec", mode="nospec")]
    configs += [DraftConfig(f"t{t}", verify_t=t) for t in ts]
    configs.append(DraftConfig("adaptive"))
    return configs


def select_configs(names: str, verify_ts: Iterable[int] = DEFAULT_VERIFY_TS) -> List[DraftConfig]:
    available = {c.name: c for c in sweep_configs(verify_ts)}
    selected: List[DraftConfig] = []
    for name in (n.strip() for n in names.split(",")):
        if not name:
            continue
        if name not in available:
            raise ValueError(f"unknown config {name!r}; choose from {sorted(available)}")
        selected.append(available[name])
    if not selected:
        raise ValueError("no configs selected")
    return selected


def clean_env(
    base: Optional[Dict[str, str]] = None,
    overrides: Optional[Sequence[str]] = None,
) -> Dict[str, str]:
    """Drop inherited engine knobs, then apply explicit KEY=VALUE overrides."""
    source = dict(os.environ if base is None else base)
    env = {k: v for k, v in source.items() if not k.startswith(STALE_ENV_PREFIXES)}
    for item in overrides or ():
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"expected KEY=VALUE, got {item!r}")
        env[key] = value
    return env


def parse_ids(text: str, what: str = "ids") -> List[int]:
    ids: List[int] = []
    for chunk in text.replace(",", " ").split():
        try:
            value = int(chunk)
        except ValueError:
            raise ValueError(f"invalid {what} token {chunk!r}") from None
        if value < 0:
            raise ValueError(f"negative {what} token {value}")
        ids.append(value)
    if not ids:
        raise ValueError(f"empty {what}")
    return ids


def parse_stop_ids(text: str) -> List[int]:
    return [] if text.strip() in ("", "-", "none") else parse_ids(text, "stop")


def parse_done(parts: Sequence[str]) -> DoneStats:
    if len(parts) < 3 or parts[0] != "DONE":
        raise ProtocolError(f"not a DONE line: {' '.join(parts)}")
    try:
        completion_tokens = int(parts[2])
    except ValueError:
        raise ProtocolError(f"bad DONE token count: {' '.join(parts)}") from None
    positional: List[float] = []
    extras: Dict[str, str] = {}
    for part in parts[3:]:
        if "=" in part:
            key, value = part.split("=", 1)
            extras[key] = value
        else:
            try:
                positional.append(float(part))
            except ValueError:
                raise ProtocolError(f"bad DONE field {part!r}") from None
    cached = extras.get("cached_tokens")
    return DoneStats(
        completion_tokens=completion_tokens,
        prefill_tps=positional[0] if len(positional) > 0 else None,
        decode_tps=positional[1] if len(positional) > 1 else None,
        avg_accept=positional[2] if len(positional) > 2 else None,
        cached_tokens=int(cached) if cached is not None and cached.isdigit() else None,
        extras=extras,
    )


class _BatchEngine:
    """Line-oriented child process with a bounded read timeout."""

    def __init__(self, cmd: Sequence[str], env: Dict[str, str]):
        self.cmd = list(cmd)
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
            env=env,
        )
        self.lines: "queue.Queue[Optional[str]]" = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.lines.put(line.rstrip("\n"))
        self.lines.put(None)

    def readline(self, timeout_s: float) -> str:
        try:
            line = self.lines.get(timeout=timeout_s)
        except queue.Empty:
            raise TimeoutError(
                f"engine produced no protocol line for {timeout_s:g}s: {shlex.join(self.cmd)}"
            ) from None
        if line is None:
            raise ProtocolError(
                f"engine exited with code {self.proc.poll()}: {shlex.join(self.cmd)}"
            )
        return line

    def write(self, line: str) -> None:
        if self.proc.stdin is None:
            raise ProtocolError("engine stdin is closed")
        self.proc.stdin.write(line)
        self.proc.stdin.flush()

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.write("QUIT\n")
            except (BrokenPipeError, ProtocolError):
                pass
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
        self.reader.join(timeout=2)


def run_config(
    engine_cmd: Sequence[str],
    prompt_ids: Sequence[int],
    max_new: int,
    config: DraftConfig,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    env: Optional[Dict[str, str]] = None,
    stop_ids: Sequence[int] = (),
    seed: int = 0,
) -> RunResult:
    if max_new < 1:
        raise ValueError("max_new must be >= 1")
    cmd = list(engine_cmd) + ["--serve-batch", "--max-slots", str(DEFAULT_MAX_SLOTS)] + config.cli_args()
    proc = _BatchEngine(cmd, env if env is not None else clean_env())
    rid = f"draft-{config.name}"
    try:
        ready = proc.readline(timeout_s)
        if not ready.startswith("READY"):
            raise ProtocolError(f"{config.name}: expected READY, got {ready!r}")
        stops = ",".join(str(t) for t in stop_ids) if stop_ids else "-"
        prompt = ",".join(str(t) for t in prompt_ids)
        request = f"ADD {rid} {max_new} {stops} {prompt} temp=0 think_temp=0 seed={seed}\n"
        started = time.perf_counter()
        proc.write(request)
        tokens: List[int] = []
        token_times: List[float] = []
        done: Optional[DoneStats] = None
        done_at = started
        while done is None:
            raw = proc.readline(timeout_s)
            parts = raw.split()
            if not parts:
                continue
            if parts[0] == "TOK" and len(parts) >= 3 and parts[1] == rid:
                tokens.append(int(parts[2]))
                token_times.append(time.perf_counter())
            elif parts[0] == "DONE" and len(parts) >= 3 and parts[1] == rid:
                done = parse_done(parts)
                done_at = time.perf_counter()
            elif parts[0] == "ERR":
                raise ProtocolError(f"{config.name}: engine error: {raw}")
        if done.completion_tokens != len(tokens):
            raise ProtocolError(
                f"{config.name}: DONE reports {done.completion_tokens} tokens, received {len(tokens)}"
            )
        wall_s = done_at - started
        measured = None
        if len(token_times) > 1:
            span = token_times[-1] - token_times[0]
            if span > 0:
                measured = (len(token_times) - 1) / span
        return RunResult(
            config=config,
            token_ids=tokens,
            wall_s=wall_s,
            prefill_tps=done.prefill_tps,
            decode_tps=done.decode_tps,
            measured_decode_tps=measured,
            e2e_tps=(len(tokens) / wall_s) if wall_s > 0 else None,
            avg_accept=done.avg_accept,
            accepted=done.accepted,
            done_extras=done.extras,
        )
    finally:
        proc.close()


def first_divergence(baseline: Sequence[int], other: Sequence[int]) -> Optional[int]:
    for index, (left, right) in enumerate(zip(baseline, other)):
        if left != right:
            return index
    return None if len(baseline) == len(other) else min(len(baseline), len(other))


def run_sweep(
    engine_cmd: Sequence[str],
    prompt_ids: Sequence[int],
    max_new: int,
    configs: Optional[Sequence[DraftConfig]] = None,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    env: Optional[Dict[str, str]] = None,
    stop_ids: Sequence[int] = (),
    seed: int = 0,
) -> List[RunResult]:
    selected = list(configs) if configs is not None else sweep_configs()
    if not any(c.mode == "nospec" for c in selected):
        raise ValueError("sweep needs the nospec config as the greedy baseline")
    child_env = env if env is not None else clean_env()
    results: List[RunResult] = []
    baseline: Optional[List[int]] = None
    for config in selected:
        result = run_config(
            engine_cmd,
            prompt_ids,
            max_new,
            config,
            timeout_s=timeout_s,
            env=child_env,
            stop_ids=stop_ids,
            seed=seed,
        )
        if config.mode == "nospec":
            baseline = result.token_ids
        elif baseline is not None:
            index = first_divergence(baseline, result.token_ids)
            if index is not None:
                raise DraftMismatchError(
                    f"{config.name}: greedy tokens diverged from nospec at index {index} "
                    f"(baseline={baseline[index] if index < len(baseline) else 'EOF'}, "
                    f"{config.name}={result.token_ids[index] if index < len(result.token_ids) else 'EOF'})"
                )
        results.append(result)
    return results


def _fmt(value: Optional[float], digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def build_payload(results: Sequence[RunResult], prompt_ids: Sequence[int], max_new: int) -> Dict[str, object]:
    baseline = next((r for r in results if r.config.mode == "nospec"), results[0])
    return {
        "prompt_tokens": len(prompt_ids),
        "max_new": max_new,
        "runs": [
            {
                "config": r.config.name,
                "mode": r.config.mode,
                "verify_t": r.config.verify_t,
                "completion_tokens": len(r.token_ids),
                "token_sha256": r.token_sha256,
                "matches_nospec": r.token_ids == baseline.token_ids,
                "wall_s": round(r.wall_s, 4),
                "prefill_tps": r.prefill_tps,
                "decode_tps": r.decode_tps,
                "measured_decode_tps": (
                    round(r.measured_decode_tps, 3) if r.measured_decode_tps is not None else None
                ),
                "e2e_tps": round(r.e2e_tps, 3) if r.e2e_tps is not None else None,
                "avg_accept": r.avg_accept,
                "accepted": r.accepted,
                "done_extras": r.done_extras,
            }
            for r in results
        ],
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine-cmd", required=True, help="Native engine command (model/dflash args included)")
    parser.add_argument("--prompt-ids", required=True, help="Comma/space separated prompt token ids")
    parser.add_argument("--max-new", type=int, default=64)
    parser.add_argument("--stop-ids", default="-", help="Comma separated stop ids, or '-' for none")
    parser.add_argument("--verify-ts", default="2,4,8", help="Fixed verify widths for the sweep")
    parser.add_argument("--configs", default=None, help="Subset of nospec,tN,adaptive (default: all)")
    parser.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                        help="Explicit engine env override after stale ZAKO_/QWEN4_/BW_ vars are dropped")
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        prompt_ids = parse_ids(args.prompt_ids, "prompt")
        stop_ids = parse_stop_ids(args.stop_ids)
        verify_ts = tuple(parse_ids(args.verify_ts, "verify T"))
        configs = select_configs(args.configs, verify_ts) if args.configs else sweep_configs(verify_ts)
        engine_cmd = shlex.split(args.engine_cmd)
        if not engine_cmd:
            raise ValueError("empty --engine-cmd")
        results = run_sweep(
            engine_cmd,
            prompt_ids,
            args.max_new,
            configs,
            timeout_s=args.timeout_s,
            env=clean_env(overrides=args.env),
            stop_ids=stop_ids,
            seed=args.seed,
        )
    except (ValueError, ProtocolError, DraftMismatchError, TimeoutError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    print(f"{'config':10s} {'tokens':>6s} {'decode':>8s} {'measured':>9s} {'e2e':>8s} {'accept':>6s} {'accepted':>8s}")
    for result in results:
        print(
            f"{result.config.name:10s} {len(result.token_ids):6d} "
            f"{_fmt(result.decode_tps):>8s} {_fmt(result.measured_decode_tps):>9s} "
            f"{_fmt(result.e2e_tps):>8s} {_fmt(result.avg_accept, 3):>6s} "
            f"{'-' if result.accepted is None else result.accepted:>8}"
        )
    payload = build_payload(results, prompt_ids, args.max_new)
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
