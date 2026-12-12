#!/usr/bin/env python3
"""Harvest scaled on-policy coding & agentic trajectories + exact target hidden-state taps from zako-lamq14.

Uses opt-in `--dump-dflash-train <path>` (zero overhead when off, stream-writes DFTRv001 records
directly to disk so host RAM stays low) and `--dump-embed-head <dir>` to capture:
  1. Target `embed_tokens.bf16` [248320, 2048] and `lm_head.bf16` [248320, 2048] (once, CPU-only).
  2. Binary `DFTRv001` trajectory file containing exact committed token IDs and 5-layer target
     hidden taps (`layers 20,24,28,32,36`, `[T, 10240]` BF16) for 300-400+ diverse coding/agentic prompts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_p2_matrix import PureQwen4Tokenizer
from prompt_bank import CORE_PROMPTS, CPP_CUDA_TASKS, PY_TASKS, RUST_TASKS, TS_GO_TASKS
from prompt_bank_ext import (
    DIFF_EDIT_SPECS,
    MULTITURN_TASKS,
    REASONING_TASKS,
    SQL_TASKS,
    TOOL_TASKS,
    build_long_context_prompts,
    build_longctx_supp_prompts,
    build_thinking_longctx_prompts,
)


def build_coding_prompts() -> List[Tuple[str, bool, str]]:
    raw: List[Tuple[str, bool, str]] = list(CORE_PROMPTS)
    for name, text in PY_TASKS + RUST_TASKS + CPP_CUDA_TASKS + TS_GO_TASKS + SQL_TASKS + TOOL_TASKS + MULTITURN_TASKS:
        raw.append((name, False, text))
    for name, fname, instr, snippet in DIFF_EDIT_SPECS:
        raw.append((
            name,
            False,
            f"Produce a unified diff (`--- {fname}` / `+++ {fname}`) that applies this fix: {instr}.\n{snippet}",
        ))
    for name, text in REASONING_TASKS:
        raw.append((name, True, text))
    raw.extend(build_long_context_prompts())

    seen = set()
    unique: List[Tuple[str, bool, str]] = []
    for name, thinking, text in raw:
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if h not in seen:
            seen.add(h)
            unique.append((name, thinking, text))
    return unique


CODING_PROMPTS: List[Tuple[str, bool, str]] = build_coding_prompts()


def format_prompt(tok: PureQwen4Tokenizer, text: str, thinking: bool = False) -> List[int]:
    if thinking:
        s = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    else:
        s = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return tok.encode(s)


def get_rss_mib(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return -1.0


def get_nvml_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            env={**os.environ, "PATH": "/usr/lib/wsl/lib:/usr/local/cuda/bin:" + os.environ.get("PATH", "")},
            text=True,
        ).strip().splitlines()[0]
        return int(out.strip())
    except Exception:
        return -1


def parse_dftr_stats(path: Path) -> dict:
    n_seqs = 0
    n_prompt_toks = 0
    n_gen_toks = 0
    with open(path, "rb") as f:
        magic = f.read(8)
        assert magic == b"DFTRv001", f"Bad DFTR magic: {magic!r}"
        hidden, n_taps = struct.unpack("<II", f.read(8))
        tap_bytes_per_tok = hidden * n_taps * 2
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            rec_type, n_tok = struct.unpack("<ii", hdr)
            if rec_type == 1:
                n_seqs += 1
            elif rec_type == 2:
                (is_prompt,) = struct.unpack("<i", f.read(4))
                f.seek(n_tok * (4 + tap_bytes_per_tok), os.SEEK_CUR)
                if is_prompt:
                    n_prompt_toks += n_tok
                else:
                    n_gen_toks += n_tok
            elif rec_type == 3:
                f.seek(4, os.SEEK_CUR)
            else:
                raise ValueError(f"Unknown DFTR rec_type={rec_type}")
    return {
        "file": str(path),
        "size_mib": round(path.stat().st_size / 1048576.0, 2),
        "n_seqs": n_seqs,
        "n_prompt_toks": n_prompt_toks,
        "n_gen_toks": n_gen_toks,
        "total_toks": n_prompt_toks + n_gen_toks,
    }


def main():
    ap = argparse.ArgumentParser(description="Harvest scaled on-policy coding trajectories + target hidden taps for M4 DFlash2.")
    ap.add_argument("--bin", default=str(ROOT / "engines/zako/zako-lamq14"))
    ap.add_argument("--model-dir", default=str(ROOT / "models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB"))
    ap.add_argument("--dflash", default=str(ROOT / "models/DFlash2/dflash2_q4.q4iq"))
    ap.add_argument("--out-dftr", default="/tmp/m4_coding_scaled.dftr")
    ap.add_argument("--io-dir", default="/tmp/m4_target_io")
    ap.add_argument("--num-prompts", type=int, default=360)
    ap.add_argument("--max-tokens", "--max-new-tokens", dest="max_new_tokens", type=int, default=320)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--vram-target-mib", type=int, default=10800)
    ap.add_argument("--spec-mode", default="dflash2")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-embed-head", action="store_true")
    ap.add_argument("--mode", choices=["coding", "longctx", "thinking_longctx"], default="coding", help="Prompt bank mode")
    ap.add_argument("--temp", type=float, default=None, help="Sampling temperature (default: 0.6 for thinking_longctx, else 0.0)")
    ap.add_argument("--top-p", type=float, default=0.95, help="Top-p for sampled harvesting")
    ap.add_argument("--top-k", type=int, default=20, help="Top-k for sampled harvesting")
    ap.add_argument("--max-minutes", type=float, default=0.0, help="Stop harvesting cleanly after N minutes (0=unlimited)")
    ap.add_argument("--dry-run", action="store_true", help="Print prompt bank stats and exit.")
    args = ap.parse_args()

    if args.mode == "longctx":
        all_prompts = list(build_longctx_supp_prompts())
    elif args.mode == "thinking_longctx":
        all_prompts = list(build_thinking_longctx_prompts())
    else:
        all_prompts = list(CODING_PROMPTS)
    eff_temp = (0.6 if args.mode == "thinking_longctx" else 0.0) if args.temp is None else args.temp
    rng = random.Random(args.seed)
    rng.shuffle(all_prompts)
    prompts = all_prompts[: min(args.num_prompts, len(all_prompts))]

    if args.dry_run:
        tok = PureQwen4Tokenizer(Path(args.model_dir) / "tokenizer.json")
        n_think = sum(1 for _, th, _ in prompts if th)
        plen = [len(format_prompt(tok, txt, thinking=th)) for _, th, txt in prompts]
        cats: Dict[str, int] = {}
        for name, _, _ in prompts:
            c = name.split("_")[0]
            cats[c] = cats.get(c, 0) + 1
        print(json.dumps({
            "bank_total_unique": len(CODING_PROMPTS),
            "selected": len(prompts),
            "thinking_prompts": n_think,
            "prompt_toks_sum": sum(plen),
            "prompt_toks_avg": round(sum(plen) / max(1, len(plen)), 1),
            "prompt_toks_min": min(plen) if plen else 0,
            "prompt_toks_max": max(plen) if plen else 0,
            "eff_temp": eff_temp,
            "categories": dict(sorted(cats.items())),
        }, indent=2))
        return

    io_dir = Path(args.io_dir)
    io_dir.mkdir(parents=True, exist_ok=True)
    emb_p = io_dir / "embed_tokens.bf16"
    head_p = io_dir / "lm_head.bf16"
    if not args.skip_embed_head and (not emb_p.exists() or not head_p.exists()):
        print(f"[harvest] Dumping target embed_tokens & lm_head BF16 to {io_dir} (CPU-only)...", flush=True)
        t0 = time.time()
        subprocess.run(
            [args.bin, "--model-dir", args.model_dir, "--dump-embed-head", str(io_dir)],
            check=True,
        )
        print(f"[harvest] Dumped embed/head in {time.time() - t0:.1f}s", flush=True)

    tok = PureQwen4Tokenizer(Path(args.model_dir) / "tokenizer.json")
    out_dftr = Path(args.out_dftr)
    out_dftr.parent.mkdir(parents=True, exist_ok=True)

    # Stream-write DFTRv001 directly to disk inside zako-lamq14 (constant host RAM)
    cmd = [
        args.bin,
        "--model-dir", args.model_dir,
        "--dflash", args.dflash,
        "--max-seq", str(args.max_seq),
        "--vram-target-mib", str(args.vram_target_mib),
        "--dump-dflash-train", str(out_dftr),
        "--no-prefix-cache",
        "--serve-stdin",
    ]
    print(f"[harvest] Launching engine for {len(prompts)}/{len(CODING_PROMPTS)} unique coding prompts (max_new={args.max_new_tokens})...", flush=True)
    t_all = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    ready = proc.stdout.readline().strip()
    if ready != "READY":
        err = proc.stderr.read()
        raise RuntimeError(f"Engine failed to start: ready={ready!r}\n{err}")

    total_prompt = 0
    total_gen = 0
    peak_vram = 0
    peak_rss = 0.0
    for idx, (name, thinking, text) in enumerate(prompts):
        if args.max_minutes > 0.0 and (time.time() - t_all) / 60.0 >= args.max_minutes:
            print(f"[harvest] Reached max_minutes={args.max_minutes:.1f} after {idx}/{len(prompts)} prompts; stopping cleanly.", flush=True)
            break
        pids = format_prompt(tok, text, thinking=thinking)
        if len(pids) + args.max_new_tokens + 16 > args.max_seq:
            pids = pids[: max(64, args.max_seq - args.max_new_tokens - 16)]
        csv = ",".join(str(x) for x in pids)
        if eff_temp > 0.0:
            req = f"GEN {args.spec_mode} {args.max_new_tokens} 248046,248044 {csv} temp={eff_temp} top_p={args.top_p} top_k={args.top_k} seed={args.seed + idx}\n"
        else:
            req = f"GEN {args.spec_mode} {args.max_new_tokens} 248046,248044 {csv} temp=0.0\n"
        t0 = time.time()
        proc.stdin.write(req)
        proc.stdin.flush()
        gen_toks = []
        done_line = ""
        while True:
            line = proc.stdout.readline().strip()
            if line.startswith("T "):
                gen_toks.extend(int(x) for x in line[2:].replace(",", " ").split())
            elif line.startswith("DONE "):
                done_line = line
                break
            elif line.startswith("ERR "):
                raise RuntimeError(f"Prompt {name} failed: {line}")
            elif not line:
                raise RuntimeError(f"EOF on prompt {name}")
        dt = time.time() - t0
        total_prompt += len(pids)
        total_gen += len(gen_toks)
        if (idx + 1) % 10 == 0 or idx == 0 or (idx + 1) == len(prompts):
            v = get_nvml_mib()
            r = get_rss_mib(proc.pid)
            peak_vram = max(peak_vram, v)
            peak_rss = max(peak_rss, r)
            elapsed = time.time() - t_all
            rate = (total_prompt + total_gen) / max(elapsed, 1e-3)
            print(
                f"  [{idx+1:3d}/{len(prompts)}] {name:24s} p={len(pids):3d} g={len(gen_toks):3d} "
                f"({len(gen_toks)/max(dt,1e-3):5.1f} tok/s) | cum={total_prompt+total_gen:,} tok "
                f"({rate:.1f} tok/s) VRAM={v}MiB RSS={r:.0f}MiB ({elapsed:.0f}s)",
                flush=True,
            )

    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait(timeout=30)

    stats = parse_dftr_stats(out_dftr)
    stats["elapsed_s"] = round(time.time() - t_all, 1)
    stats["peak_vram_mib"] = peak_vram
    stats["peak_rss_mib"] = round(peak_rss, 1)
    print("[harvest] COMPLETE:", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
