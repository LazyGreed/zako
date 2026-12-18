#!/usr/bin/env python3
"""Compare native Gemma KV cache precisions against BF16.

Every mode runs the engine's native ``--kv`` path (bf16, turbo3, turbo4, fp8)
with the prefix cache disabled (ZAKO_GEMMA4_PREFIX_CACHE=0) and PROBE_KV
unset. PROBE_OUT is still set, so the instrumented binary produced by
probe_gemma_kv.py dumps one-shot next-token logits.

Teacher forcing: BF16 picks the next token at each step and every mode is fed
that same prefix, so per-step inputs are identical across modes.

The needle prompt uses synthetic token IDs, so needle rank/top1 are KV
fidelity proxies, not semantic retrieval. Pass --prompt-ids (real tokenizer
IDs) and --expected for a real prompt.

Usage:
    python3 engines/zako/tests/compare_native_kv.py \
      --binary /scratch/probe-run/zako-gemma4 --model model.g4fp4 \
      --context-len 16384 --needle 9999 --steps 8 --out report.json

Prompt IDs travel as one CSV argv string. Linux caps a single argv string at
MAX_ARG_STRLEN (128 KiB): 3-digit filler IDs cost 4 bytes each, so 16384
context tokens (~64 KiB) is safe while the advertised 32768 context (~128
KiB) can fail with E2BIG.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

KV_MODES = ("bf16", "turbo3", "turbo4", "fp8")
MAX_ARGV_STRING = 128 * 1024  # Linux MAX_ARG_STRLEN, one argv string incl. NUL
FILLER_IDS = 89


def parse_prompt_ids(text: str) -> list[int]:
    ids = [int(part) for part in text.replace(",", " ").split()]
    if not ids or any(i < 0 for i in ids):
        raise ValueError("prompt ids must be non-negative")
    return ids


def prompt_csv(prompt_ids: list[int]) -> str:
    """Join IDs for --prompt-ids, rejecting argv strings the kernel will refuse."""
    csv = ",".join(str(i) for i in prompt_ids)
    size = len(csv.encode())
    if size >= MAX_ARGV_STRING:
        raise ValueError(
            f"prompt CSV is {size} bytes; Linux MAX_ARG_STRLEN is {MAX_ARGV_STRING}. "
            "Use a shorter --context-len (16384 with 3-digit filler IDs is ~64 KiB) "
            "or smaller token IDs."
        )
    return csv


def build_retrieval_prompt(context_len: int, needle: int, depth: float = 0.5,
                           bos: int = 2, query: int = 3,
                           filler_base: int = 100) -> list[int]:
    """Synthetic needle-in-a-haystack prompt: [bos, context..., query]."""
    if context_len < 1:
        raise ValueError("context_len must be >= 1")
    if not 0.0 <= depth <= 1.0:
        raise ValueError("depth must be in [0, 1]")
    if filler_base <= needle < filler_base + FILLER_IDS:
        raise ValueError("needle collides with filler ids")
    body = [filler_base + (i % FILLER_IDS) for i in range(context_len)]
    body[min(int(context_len * depth), context_len - 1)] = needle
    return [bos, *body, query]


def read_logits(path: Path) -> list[float]:
    data = Path(path).read_bytes()
    if not data or len(data) % 4:
        raise ValueError(f"{path}: expected non-empty float32 payload")
    logits = list(struct.unpack(f"<{len(data) // 4}f", data))
    meta = Path(str(path) + ".meta")
    if meta.is_file():
        fields = dict(line.split() for line in meta.read_text().splitlines() if line.split())
        vocab = int(fields.get("vocab", len(logits)))
        if vocab != len(logits):
            raise ValueError(f"{path}: vocab {vocab} != {len(logits)} logits")
    return logits


def top_k(logits: list[float], k: int) -> list[int]:
    return sorted(range(len(logits)), key=logits.__getitem__, reverse=True)[:min(k, len(logits))]


def rank_of(logits: list[float], token: int) -> int:
    if not 0 <= token < len(logits):
        raise ValueError(f"token {token} outside vocab {len(logits)}")
    score = logits[token]
    return 1 + sum(1 for value in logits if value > score)


def compare_logits(ref: list[float], cand: list[float]) -> dict[str, float | bool]:
    if not ref or len(ref) != len(cand):
        raise ValueError("logit vectors must be non-empty and equal length")
    ref_top = set(top_k(ref, 5))
    cand_top = set(top_k(cand, 5))
    deltas = [abs(a - b) for a, b in zip(ref, cand)]
    return {
        "top1_match": top_k(ref, 1) == top_k(cand, 1),
        "top5_overlap": len(ref_top & cand_top) / len(ref_top),
        "max_abs_delta": max(deltas),
        "mean_abs_delta": sum(deltas) / len(deltas),
    }


def build_command(binary, model, prompt_ids: list[int], mode: str, out: Path,
                  max_seq: int = 0) -> tuple[list[str], dict[str, str]]:
    if mode not in KV_MODES:
        raise ValueError(f"unsupported kv mode {mode!r}; expected one of {', '.join(KV_MODES)}")
    env = dict(os.environ)
    env["ZAKO_GEMMA4_PREFIX_CACHE"] = "0"
    env["PROBE_OUT"] = str(out)
    env.pop("PROBE_KV", None)
    cmd = [str(binary), "--model", str(model),
           "--prompt-ids", prompt_csv(prompt_ids), "--max-new", "1"]
    if max_seq > 0:
        cmd += ["--max-seq", str(max_seq)]
    cmd += ["--kv", mode]
    return cmd, env


def run_step(binary, model, prompt_ids: list[int], mode: str, workdir: Path,
             max_seq: int, step: int, timeout: float | None = None) -> list[float]:
    out = workdir / f"{mode}-s{step}.bin"
    out.unlink(missing_ok=True)
    Path(str(out) + ".meta").unlink(missing_ok=True)
    cmd, env = build_command(binary, model, prompt_ids, mode, out, max_seq)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        tail = proc.stderr[-2000:]
        raise RuntimeError(f"{mode} step {step} exited {proc.returncode}: {tail}")
    return read_logits(out)


def evaluate(binary, model, prompt_ids: list[int], steps: int, modes,
             workdir, max_seq: int = 0, expected: int | None = None,
             timeout: float | None = None,
             needle_kind: str = "synthetic_ids") -> dict:
    if steps < 1:
        raise ValueError("steps must be >= 1")
    unknown = set(modes) - set(KV_MODES)
    if unknown:
        raise ValueError(f"unsupported kv modes: {', '.join(sorted(unknown))}")
    modes = ["bf16"] + [m for m in dict.fromkeys(modes) if m != "bf16"]
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    # BF16 runs first and defines the teacher-forced prefix for every mode.
    ids = list(prompt_ids)
    ref_rows = []
    ref_tokens = []
    for step in range(steps):
        logits = run_step(binary, model, ids, "bf16", workdir, max_seq, step, timeout)
        token = top_k(logits, 1)[0]
        ref_rows.append({"token": token, "logits": logits})
        ref_tokens.append(token)
        ids.append(token)

    runs: dict[str, list[dict]] = {"bf16": ref_rows}
    for mode in modes[1:]:
        ids = list(prompt_ids)
        rows = []
        for step in range(steps):
            logits = run_step(binary, model, ids, mode, workdir, max_seq, step, timeout)
            rows.append({"token": top_k(logits, 1)[0], "logits": logits})
            ids.append(ref_tokens[step])
        runs[mode] = rows

    ref = runs["bf16"]
    report = {
        "binary": str(binary),
        "model": str(model),
        "cache_disabled": True,
        "teacher_forcing": "bf16",
        "probe_kv": "unset",
        "prompt_len": len(prompt_ids),
        "steps": steps,
        "expected": expected,
        "modes": {},
    }
    for mode in modes:
        rows = runs[mode]
        comparisons = [compare_logits(ref[i]["logits"], rows[i]["logits"]) for i in range(steps)]
        entry = {
            "tokens": [row["token"] for row in rows],
            "token_match": [row["token"] == ref[i]["token"] for i, row in enumerate(rows)],
            "top1_match_rate": sum(c["top1_match"] for c in comparisons) / steps,
            "top5_overlap_mean": sum(c["top5_overlap"] for c in comparisons) / steps,
            "max_abs_delta": max(c["max_abs_delta"] for c in comparisons),
            "mean_abs_delta": sum(c["mean_abs_delta"] for c in comparisons) / steps,
        }
        if expected is not None:
            entry["needle"] = {
                "kind": needle_kind,
                "rank": rank_of(rows[0]["logits"], expected),
                "top1": rows[0]["token"] == expected,
                "note": ("synthetic IDs: rank is a KV-fidelity proxy, not retrieval"
                         if needle_kind == "synthetic_ids"
                         else "rank of expected token; check semantic retrieval separately"),
            }
        report["modes"][mode] = entry
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, help="instrumented zako-gemma4")
    parser.add_argument("--model", required=True, help=".g4fp4 checkpoint")
    parser.add_argument("--prompt-ids", help="comma-separated prompt token IDs")
    parser.add_argument("--expected", type=int,
                        help="expected token for --prompt-ids (real prompt)")
    parser.add_argument("--context-len", type=int, default=0,
                        help="build a synthetic needle prompt of this length")
    parser.add_argument("--needle", type=int, help="needle token ID")
    parser.add_argument("--depth", type=float, default=0.5, help="needle position [0, 1]")
    parser.add_argument("--steps", type=int, default=4, help="teacher-forced steps per mode")
    parser.add_argument("--kv-modes", default="bf16,turbo3,turbo4,fp8")
    parser.add_argument("--max-seq", type=int, default=0)
    parser.add_argument("--workdir", help="scratch dir (default: temporary)")
    parser.add_argument("--out", help="JSON report path (default: stdout)")
    parser.add_argument("--timeout", type=float, default=0, help="per step seconds")
    args = parser.parse_args(argv)

    if args.prompt_ids:
        prompt_ids = parse_prompt_ids(args.prompt_ids)
        expected = args.expected
        needle_kind = "token_ids"
    elif args.context_len > 0 and args.needle is not None:
        prompt_ids = build_retrieval_prompt(args.context_len, args.needle, args.depth)
        expected = args.needle
        needle_kind = "synthetic_ids"
    else:
        parser.error("provide --prompt-ids or --context-len with --needle")

    try:
        prompt_csv(prompt_ids)
    except ValueError as exc:
        parser.error(str(exc))

    modes = [m.strip() for m in args.kv_modes.split(",") if m.strip()]
    max_seq = args.max_seq or max(len(prompt_ids) + args.steps + 8, 8192)
    timeout = args.timeout or None
    with tempfile.TemporaryDirectory(prefix="zako-kv-compare-") as tmp:
        report = evaluate(args.binary, args.model, prompt_ids, args.steps, modes,
                          args.workdir or tmp, max_seq, expected, timeout, needle_kind)

    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
