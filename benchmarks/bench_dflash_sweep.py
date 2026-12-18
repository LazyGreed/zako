#!/usr/bin/env python3
"""DFlash2 block length (L) and temperature (T) sweep driver for zako-core.

Stdlib-only CLI that sweeps ``ZAKO_DF_VERIFY_T`` across configurable block
lengths (default ``2,4,6,8``) and sampling temperatures (default ``0.0,0.6``)
against a ``zako-core`` binary via the ``--serve-batch`` ADD/TOK/DONE protocol,
emitting an empirical Markdown and/or JSON table of ``L``, ``T``,
``avg_accept``, ``decode_tok_s``, and ``prefill_tok_s``.

Architectural limit: ``DF_BLOCK_SIZE = 8`` in ``model_format_iq.hpp`` and
``verify_override.hpp`` restricts ``ZAKO_DF_VERIFY_T`` to ``[2, 8]`` unless
the engine's fixed-8 DFlash2 buffers, kernel grids/SMEM, ``StepOut``,
``graph_commit[8]``, and flat batch staging arrays are widened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import re
import shlex
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_LENGTHS: Tuple[int, ...] = (2, 4, 6, 8)
DEFAULT_TEMPS: Tuple[float, ...] = (0.0, 0.6)
DEFAULT_PROMPT_IDS: Tuple[int, ...] = (151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198)
DEFAULT_STOP_IDS: Tuple[int, ...] = (248046, 248044)
DEFAULT_MAX_NEW = 128
DEFAULT_SEED = 42
DEFAULT_TIMEOUT_S = 600.0
DEFAULT_MAX_SLOTS = 2

MIN_VERIFY_T = 2
MAX_VERIFY_T = 8  # Matches DF_BLOCK_SIZE=8 and verify_override.hpp clamp.

STALE_ENV_PREFIXES: Tuple[str, ...] = ("ZAKO_", "QWEN4_", "BW_")
PRESERVED_ENV_KEYS: Tuple[str, ...] = ("ZAKO_NO_NVME_WRITES",)


class SweepProtocolError(RuntimeError):
    """Engine returned an unexpected protocol line or exited prematurely."""


@dataclass(frozen=True)
class DoneMetrics:
    completion_tokens: int
    prefill_tok_s: Optional[float] = None
    decode_tok_s: Optional[float] = None
    avg_accept: Optional[float] = None
    extras: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class SweepRow:
    L: int
    T: float
    mode: str
    completion_tokens: int
    avg_accept: Optional[float]
    decode_tok_s: Optional[float]
    prefill_tok_s: Optional[float]
    measured_decode_tok_s: Optional[float]
    wall_s: float
    token_sha256: str
    extras: Dict[str, str] = field(default_factory=dict)


def parse_lengths(raw: str, *, allow_above_max: bool = False) -> Tuple[int, ...]:
    vals: List[int] = []
    for tok in raw.replace(",", " ").split():
        try:
            v = int(tok)
        except ValueError:
            raise ValueError(f"invalid block length {tok!r}") from None
        if v < MIN_VERIFY_T or (not allow_above_max and v > MAX_VERIFY_T):
            hi = "inf" if allow_above_max else str(MAX_VERIFY_T)
            raise ValueError(
                f"block length L={v} outside supported range [{MIN_VERIFY_T}, {hi}] "
                f"(DF_BLOCK_SIZE={MAX_VERIFY_T})"
            )
        if v not in vals:
            vals.append(v)
    if not vals:
        raise ValueError("empty --lengths")
    return tuple(vals)


def parse_temps(raw: str) -> Tuple[float, ...]:
    vals: List[float] = []
    for tok in raw.replace(",", " ").split():
        try:
            v = float(tok)
        except ValueError:
            raise ValueError(f"invalid temperature {tok!r}") from None
        if v < 0.0:
            raise ValueError(f"negative temperature {v}")
        if v not in vals:
            vals.append(v)
    if not vals:
        raise ValueError("empty --temps")
    return tuple(vals)


def parse_int_list(raw: str, label: str) -> Tuple[int, ...]:
    if raw.strip() in ("", "-", "none"):
        return ()
    out: List[int] = []
    for tok in raw.replace(",", " ").split():
        try:
            v = int(tok)
        except ValueError:
            raise ValueError(f"invalid {label} id {tok!r}") from None
        if v < 0:
            raise ValueError(f"negative {label} id {v}")
        out.append(v)
    return tuple(out)


def clean_child_env(
    base: Optional[Dict[str, str]] = None,
    overrides: Sequence[str] = (),
) -> Dict[str, str]:
    source = dict(os.environ if base is None else base)
    env: Dict[str, str] = {}
    for k, v in source.items():
        if k in PRESERVED_ENV_KEYS or not k.startswith(STALE_ENV_PREFIXES):
            env[k] = v
    for item in overrides:
        key, sep, val = item.partition("=")
        if not sep or not key:
            raise ValueError(f"expected KEY=VALUE for --env, got {item!r}")
        env[key] = val
    return env


def _resolve_tokenizer_json(path: Path) -> Path:
    if path.is_dir():
        cand = path / "tokenizer.json"
        if cand.is_file():
            return cand
        raise ValueError(f"tokenizer.json not found in directory {path}")
    if not path.is_file():
        raise ValueError(f"tokenizer file not found: {path}")
    return path


def encode_prompt_stdlib(prompt: str, tokenizer_path: Path) -> Tuple[int, ...]:
    """Minimal stdlib-only encoder for HuggingFace tokenizer.json (BPE/WordPiece vocab)."""
    tok_file = _resolve_tokenizer_json(tokenizer_path)
    data = json.loads(tok_file.read_text(encoding="utf-8"))
    vocab: Dict[str, int] = {}
    model = data.get("model") or {}
    raw_vocab = model.get("vocab")
    if isinstance(raw_vocab, dict):
        vocab.update({str(k): int(v) for k, v in raw_vocab.items()})
    for added in data.get("added_tokens") or ():
        content = added.get("content")
        tid = added.get("id")
        if isinstance(content, str) and isinstance(tid, int):
            vocab[content] = tid
    if not vocab:
        raise ValueError(f"no vocab found in {tok_file}; pass --prompt-ids instead")

    # Byte-level GPT2/Qwen unicode remapping for spaces/newlines when present.
    has_g_space = "\u0120" in "".join(list(vocab.keys())[:2048])
    specials = sorted(
        (t["content"] for t in (data.get("added_tokens") or ()) if isinstance(t.get("content"), str)),
        key=len,
        reverse=True,
    )
    special_re = re.compile("|".join(re.escape(s) for s in specials)) if specials else None

    def _encode_chunk(chunk: str) -> List[int]:
        if has_g_space:
            chunk = chunk.replace(" ", "\u0120").replace("\n", "\u010a")
        ids: List[int] = []
        i = 0
        n = len(chunk)
        while i < n:
            matched: Optional[int] = None
            max_len = min(32, n - i)
            for length in range(max_len, 0, -1):
                sub = chunk[i : i + length]
                tid = vocab.get(sub)
                if tid is not None:
                    matched = tid
                    i += length
                    break
            if matched is None:
                # Fallback to UTF-8 byte token <0xXX> if present.
                b = chunk[i].encode("utf-8")
                for bv in b:
                    bt = vocab.get(f"<0x{bv:02X}>")
                    if bt is not None:
                        ids.append(bt)
                i += 1
            else:
                ids.append(matched)
        return ids

    out: List[int] = []
    pos = 0
    if special_re is not None:
        for m in special_re.finditer(prompt):
            if m.start() > pos:
                out.extend(_encode_chunk(prompt[pos : m.start()]))
            out.append(vocab[m.group(0)])
            pos = m.end()
    if pos < len(prompt):
        out.extend(_encode_chunk(prompt[pos:]))
    if not out:
        raise ValueError("tokenizer produced 0 tokens; pass --prompt-ids instead")
    return tuple(out)


def parse_done_line(parts: Sequence[str]) -> DoneMetrics:
    if len(parts) < 3 or parts[0] != "DONE":
        raise SweepProtocolError(f"invalid DONE line: {' '.join(parts)}")
    try:
        comp = int(parts[2])
    except ValueError:
        raise SweepProtocolError(f"invalid DONE token count: {' '.join(parts)}") from None
    positional: List[float] = []
    extras: Dict[str, str] = {}
    for tok in parts[3:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            extras[k] = v
        else:
            try:
                positional.append(float(tok))
            except ValueError:
                raise SweepProtocolError(f"invalid DONE numeric field {tok!r}") from None
    return DoneMetrics(
        completion_tokens=comp,
        prefill_tok_s=positional[0] if len(positional) > 0 else None,
        decode_tok_s=positional[1] if len(positional) > 1 else None,
        avg_accept=positional[2] if len(positional) > 2 else None,
        extras=extras,
    )


class _BatchProcess:
    def __init__(self, cmd: Sequence[str], env: Dict[str, str]) -> None:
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
        self._lines: "queue.Queue[Optional[str]]" = queue.Queue()
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self._lines.put(line.rstrip("\n"))
        self._lines.put(None)

    def readline(self, timeout_s: float) -> str:
        try:
            line = self._lines.get(timeout=timeout_s)
        except queue.Empty:
            raise TimeoutError(f"timed out after {timeout_s:g}s waiting for engine: {shlex.join(self.cmd)}") from None
        if line is None:
            raise SweepProtocolError(f"engine exited ({self.proc.poll()}): {shlex.join(self.cmd)}")
        return line

    def write(self, payload: str) -> None:
        if self.proc.stdin is None:
            raise SweepProtocolError("engine stdin closed")
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.write("QUIT\n")
            except (BrokenPipeError, SweepProtocolError):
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
        self._reader.join(timeout=2)


def run_single_arm(
    *,
    engine: Path,
    model: Path,
    dflash: Path,
    length: int,
    temps: Sequence[float],
    prompt_ids: Sequence[int],
    stop_ids: Sequence[int],
    max_new: int,
    seed: int,
    timeout_s: float,
    base_env: Dict[str, str],
    mode: str = "spec",
    kv: Optional[str] = None,
    max_seq: Optional[int] = None,
    extra_args: Sequence[str] = (),
) -> List[SweepRow]:
    cmd: List[str] = [
        str(engine),
        "--model",
        str(model),
        "--dflash",
        str(dflash),
        "--serve-batch",
        "--max-slots",
        str(DEFAULT_MAX_SLOTS),
    ]
    if mode == "nospec":
        cmd += ["--mode", "nospec"]
    if kv:
        cmd += ["--kv", kv]
    if max_seq is not None:
        cmd += ["--max-seq", str(max_seq)]
    cmd += list(extra_args)

    child_env = dict(base_env)
    if mode != "nospec":
        child_env["ZAKO_DF_VERIFY_T"] = str(length)

    proc = _BatchProcess(cmd, child_env)
    rows: List[SweepRow] = []
    try:
        ready = proc.readline(timeout_s)
        if not ready.startswith("READY"):
            raise SweepProtocolError(f"L={length}: expected READY, got {ready!r}")

        stops = ",".join(str(t) for t in stop_ids) if stop_ids else "-"
        prompt_str = ",".join(str(t) for t in prompt_ids)

        for idx, temp in enumerate(temps):
            rid = f"sweep-L{length}-T{temp:g}-{idx}"
            req = f"ADD {rid} {max_new} {stops} {prompt_str} temp={temp:g} think_temp={temp:g} seed={seed}\n"
            t0 = time.perf_counter()
            proc.write(req)
            toks: List[int] = []
            tok_times: List[float] = []
            done: Optional[DoneMetrics] = None
            t_done = t0
            while done is None:
                raw = proc.readline(timeout_s)
                parts = raw.split()
                if not parts:
                    continue
                if parts[0] == "TOK" and len(parts) >= 3 and parts[1] == rid:
                    toks.append(int(parts[2]))
                    tok_times.append(time.perf_counter())
                elif parts[0] == "DONE" and len(parts) >= 3 and parts[1] == rid:
                    done = parse_done_line(parts)
                    t_done = time.perf_counter()
                elif parts[0] == "ERR":
                    raise SweepProtocolError(f"{rid}: engine error: {raw}")
            if done.completion_tokens != len(toks):
                raise SweepProtocolError(
                    f"{rid}: DONE reported {done.completion_tokens} tokens, got {len(toks)}"
                )
            wall_s = t_done - t0
            measured_decode: Optional[float] = None
            if len(tok_times) > 1:
                span = tok_times[-1] - tok_times[0]
                if span > 0:
                    measured_decode = (len(tok_times) - 1) / span
            sha = hashlib.sha256(",".join(str(t) for t in toks).encode("ascii")).hexdigest()
            rows.append(
                SweepRow(
                    L=length,
                    T=temp,
                    mode=mode,
                    completion_tokens=len(toks),
                    avg_accept=done.avg_accept,
                    decode_tok_s=done.decode_tok_s,
                    prefill_tok_s=done.prefill_tok_s,
                    measured_decode_tok_s=round(measured_decode, 3) if measured_decode is not None else None,
                    wall_s=round(wall_s, 4),
                    token_sha256=sha,
                    extras=done.extras,
                )
            )
    finally:
        proc.close()
    return rows


def _fmt(val: Optional[float], digits: int = 2) -> str:
    return "-" if val is None else f"{val:.{digits}f}"


def render_markdown(rows: Sequence[SweepRow]) -> str:
    lines = [
        "| L | T | mode | tokens | avg_accept | decode_tok_s | prefill_tok_s | measured_dec_s | wall_s |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.L} | {r.T:.2f} | {r.mode} | {r.completion_tokens} | "
            f"{_fmt(r.avg_accept, 3)} | {_fmt(r.decode_tok_s, 2)} | "
            f"{_fmt(r.prefill_tok_s, 2)} | {_fmt(r.measured_decode_tok_s, 2)} | {r.wall_s:.4f} |"
        )
    return "\n".join(lines)


def build_json_payload(
    rows: Sequence[SweepRow],
    *,
    lengths: Sequence[int],
    temps: Sequence[float],
    prompt_tokens: int,
    max_new: int,
) -> Dict[str, Any]:
    return {
        "df_block_size_limit": MAX_VERIFY_T,
        "lengths": list(lengths),
        "temperatures": list(temps),
        "prompt_tokens": prompt_tokens,
        "max_new": max_new,
        "results": [asdict(r) for r in rows],
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--engine", type=Path, required=True, help="Path to zako-core binary")
    p.add_argument("--model", type=Path, required=True, help="Path to target model (.q4iq)")
    p.add_argument("--dflash", type=Path, required=True, help="Path to DFlash2 drafter (.q4iq)")
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="Optional tokenizer.json (or model dir containing it) used when --prompt is given",
    )
    p.add_argument("--prompt", type=str, default=None, help="Raw text prompt (requires --tokenizer)")
    p.add_argument(
        "--prompt-ids",
        type=str,
        default=",".join(str(x) for x in DEFAULT_PROMPT_IDS),
        help="Comma/space-separated prompt token IDs (used when --prompt is omitted)",
    )
    p.add_argument(
        "--stop-ids",
        type=str,
        default=",".join(str(x) for x in DEFAULT_STOP_IDS),
        help="Comma/space-separated stop token IDs, or '-' for none",
    )
    p.add_argument(
        "--lengths",
        type=str,
        default=",".join(str(x) for x in DEFAULT_LENGTHS),
        help="DFlash2 block lengths L to sweep via ZAKO_DF_VERIFY_T (default: 2,4,6,8)",
    )
    p.add_argument(
        "--temps",
        type=str,
        default=",".join(f"{x:g}" for x in DEFAULT_TEMPS),
        help="Sampling temperatures T to sweep (default: 0.0,0.6)",
    )
    p.add_argument("--max-new", type=int, default=DEFAULT_MAX_NEW, help="Max new tokens per run")
    p.add_argument("--kv", type=str, default=None, help="Optional --kv mode forwarded to zako-core (e.g. fp4, bf16)")
    p.add_argument("--max-seq", type=int, default=None, help="Optional --max-seq forwarded to zako-core")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed for stochastic arms")
    p.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S, help="Per-line protocol timeout (seconds)")
    p.add_argument(
        "--include-nospec",
        action="store_true",
        help="Also run a baseline L=1 (--mode nospec) arm across all temperatures",
    )
    p.add_argument(
        "--allow-above-block-size",
        action="store_true",
        help="Allow L > 8 for experimental builds that lift DF_BLOCK_SIZE",
    )
    p.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Repeatable extra CLI argument forwarded verbatim to zako-core",
    )
    p.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Explicit engine env override applied after stripping stale ZAKO_/QWEN4_/BW_ vars",
    )
    p.add_argument(
        "--format",
        choices=("markdown", "json", "both"),
        default="markdown",
        help="Stdout output format (default: markdown)",
    )
    p.add_argument("--json-out", type=Path, default=None, help="Optional file path to write JSON results")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        lengths = parse_lengths(args.lengths, allow_above_max=args.allow_above_block_size)
        temps = parse_temps(args.temps)
        stop_ids = parse_int_list(args.stop_ids, "stop")
        if args.prompt is not None:
            if args.tokenizer is None:
                raise ValueError("--prompt requires --tokenizer")
            prompt_ids = encode_prompt_stdlib(args.prompt, args.tokenizer)
        else:
            prompt_ids = parse_int_list(args.prompt_ids, "prompt")
            if not prompt_ids:
                raise ValueError("empty --prompt-ids")
        if args.max_new < 1:
            raise ValueError("--max-new must be >= 1")
        base_env = clean_child_env(overrides=args.env)

        rows: List[SweepRow] = []
        if args.include_nospec:
            rows.extend(
                run_single_arm(
                    engine=args.engine,
                    model=args.model,
                    dflash=args.dflash,
                    length=1,
                    temps=temps,
                    prompt_ids=prompt_ids,
                    stop_ids=stop_ids,
                    max_new=args.max_new,
                    seed=args.seed,
                    timeout_s=args.timeout_s,
                    base_env=base_env,
                    mode="nospec",
                    kv=args.kv,
                    max_seq=args.max_seq,
                    extra_args=args.extra_arg,
                )
            )
        for length in lengths:
            rows.extend(
                run_single_arm(
                    engine=args.engine,
                    model=args.model,
                    dflash=args.dflash,
                    length=length,
                    temps=temps,
                    prompt_ids=prompt_ids,
                    stop_ids=stop_ids,
                    max_new=args.max_new,
                    seed=args.seed,
                    timeout_s=args.timeout_s,
                    base_env=base_env,
                    mode="spec",
                    kv=args.kv,
                    max_seq=args.max_seq,
                    extra_args=args.extra_arg,
                )
            )
    except (ValueError, SweepProtocolError, TimeoutError, OSError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    payload = build_json_payload(
        rows,
        lengths=lengths,
        temps=temps,
        prompt_tokens=len(prompt_ids),
        max_new=args.max_new,
    )
    if args.format in ("markdown", "both"):
        print(render_markdown(rows))
    if args.format in ("json", "both"):
        print(json.dumps(payload, indent=2))
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
