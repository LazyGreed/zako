#!/usr/bin/env python3
"""Harvest on-policy coding & agentic trajectories + exact target hidden-state taps from zako-lamq14.

Uses opt-in `--dump-dflash-train <path>` (zero overhead when off) and `--dump-embed-head <dir>`
to capture:
  1. Target `embed_tokens.bf16` [248320, 2048] and `lm_head.bf16` [248320, 2048] (once, CPU-only).
  2. Binary `DFTRv001` trajectory file containing exact committed token IDs and 5-layer target
     hidden taps (`layers 20,24,28,32,36`, `[T, 10240]` BF16) for diverse coding/agentic prompts.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from bench_p2_matrix import PureQwen4Tokenizer

# Diverse coding, bug-fix, refactoring, diff, SQL, tool-call JSON, and systems prompts
# (distinct from bench_workloads.py / bench_p2_matrix.py evaluation prompts).
CODING_PROMPTS: List[Tuple[str, bool, str]] = [
    ("py_bugfix_retry", False,
     "Fix the bug in this Python exponential backoff retry decorator so it preserves function metadata, handles jitter properly, and only retries specified exceptions. Return the corrected code only:\n```python\nimport time, random\ndef retry(tries=3, delay=1.0):\n    def deco(fn):\n        def wrap(*a, **kw):\n            for i in range(tries):\n                try:\n                    return fn(*a, **kw)\n                except Exception:\n                    time.sleep(delay * i)\n        return wrap\n    return deco\n```"),
    ("py_async_pool", False,
     "Write a clean Python 3.12 asyncio worker pool class `BoundedTaskPool` with `max_concurrency`, graceful shutdown via async context manager, per-task timeout, and structured error collection."),
    ("py_diff_refactor", False,
     "Produce a unified diff (`--- a/cache.py` / `+++ b/cache.py`) refactoring this dict-based TTL cache to use `collections.OrderedDict` with O(1) LRU eviction and monotonic clock:\n```python\nimport time\nclass TTLCache:\n    def __init__(self, cap=64, ttl=60):\n        self.cap, self.ttl, self.d = cap, ttl, {}\n    def get(self, k):\n        v = self.d.get(k)\n        if v and time.time() - v[1] < self.ttl: return v[0]\n        return None\n    def set(self, k, val):\n        if len(self.d) >= self.cap: self.d.pop(next(iter(self.d)))\n        self.d[k] = (val, time.time())\n```"),
    ("rust_arena_graph", False,
     "Implement a compact index-based directed graph in safe Rust (`struct DiGraph<T>`) with topological sort (Kahn's algorithm) returning `Result<Vec<usize>, CycleError>`, plus unit tests."),
    ("rust_cli_parser", False,
     "Write a zero-dependency Rust CLI argument parser for a build tool supporting `--jobs <n>`, `--release`, `--target <triple>`, and positional files, returning a typed `Config` struct with clear error messages."),
    ("cpp_ring_log", False,
     "Write a thread-safe C++17 bounded MPMC log queue using `std::mutex`, `std::condition_variable`, and a fixed-size circular buffer with `try_push`, `pop_batch`, and clean `shutdown()`."),
    ("cuda_rmsnorm", False,
     "Write a concise CUDA C++ warp-reduced RMSNorm kernel for `bf16` inputs `[B, H]` (`H=2048`, 256 threads/block) using `__shfl_xor_sync` and shared memory reduction."),
    ("sql_window_cohort", False,
     "Write a PostgreSQL query computing monthly user retention cohorts (month 0..6 retention rates as percentages) from `users(id, created_at)` and `events(user_id, occurred_at)` using CTEs and window functions."),
    ("sql_upsert_ledger", False,
     "Write a PostgreSQL transactional double-entry ledger schema (`accounts`, `journal_entries`, `postings`) with a `CHECK` constraint and PL/pgSQL function `transfer_funds(from_id, to_id, amount_cents)` preventing overdrafts with `SELECT ... FOR UPDATE`."),
    ("json_tool_call_1", False,
     "You have tools `search_code(query, path)`, `read_file(path, start_line, end_line)`, and `apply_patch(path, unified_diff)`. The user asks: 'Find where timeout_ms is parsed in src/config.rs and increase default from 5000 to 15000.' Output a JSON array of the exact sequential tool calls you would make, with realistic arguments."),
    ("json_tool_call_2", False,
     "Output a strict JSON OpenAPI 3.1 schema snippet for an endpoint `POST /v1/jobs/batch` accepting `{priority: 'low'|'normal'|'high', items: [{id, payload, max_retries}]}` and returning `202 Accepted` with `{batch_id, accepted_count, rejected}`."),
    ("ts_state_machine", False,
     "Write a strongly-typed TypeScript finite state machine for a WebSocket client (`disconnected | connecting | open | reconnecting | closed`) with exponential backoff, heartbeat ping/pong timeout, and typed event listeners."),
    ("go_http_ratelimit", False,
     "Implement an HTTP middleware in Go using a per-IP token bucket rate limiter with background stale-entry eviction and `Retry-After` response headers."),
    ("py_sqlite_mig", False,
     "Write a self-contained Python `sqlite3` schema migration runner that tracks applied versions in `schema_migrations`, executes each migration inside a transaction, and validates SHA-256 checksums against previously applied scripts."),
    ("py_parser_expr", False,
     "Write a recursive-descent arithmetic expression parser and evaluator in Python supporting `+ - * / **`, unary minus, parentheses, and variables dict, with clean syntax error positions."),
    ("bash_ci_script", False,
     "Write a hardened Bash CI script (`set -euo pipefail`) that builds a Docker image tagged with git short SHA, runs pytest inside the container with a 120s timeout, extracts junit XML, and cleans up dangling containers on EXIT trap."),
    ("py_ast_linter", False,
     "Write a Python `ast.NodeVisitor` linter that flags mutable default arguments (`list`, `dict`, `set`), bare `except:`, and `subprocess` calls with `shell=True`, outputting JSON diagnostics with line and column numbers."),
    ("rust_serde_config", False,
     "Write a Rust module using `serde` and `thiserror` to load, validate, and merge layered TOML + environment variable configuration for a microservice (host, port, db_url, pool_size, log_level)."),
    ("cpp_simd_dot", False,
     "Write a C++17 AVX2+FMA dot product function `float dot_f32_avx2(const float* a, const float* b, size_t n)` with 4x unrolled accumulators and clean scalar tail handling."),
    ("py_graph_dijkstra", True,
     "Given a weighted directed graph with non-negative edge weights, explain briefly why Dijkstra's algorithm fails with negative edges, then implement Dijkstra with path reconstruction and early-exit target optimization in Python."),
    ("py_patch_bug", False,
     "Find and fix the subtle concurrency and off-by-one bugs in this Python token-bucket rate limiter, then provide a pytest test verifying burst and refill behavior:\n```python\nimport time\nclass Bucket:\n    def __init__(self, rate, cap):\n        self.rate, self.cap, self.tok, self.t = rate, cap, cap, time.time()\n    def allow(self, n=1):\n        now = time.time()\n        self.tok = min(self.cap, self.tok + (now - self.t) * self.rate)\n        if self.tok > n:\n            self.tok -= n\n            return True\n        return False\n```"),
    ("ts_react_hook", False,
     "Write a production-ready React TypeScript custom hook `useDebouncedSearch<T>(fetcher, delayMs)` that cancels stale in-flight requests via `AbortController`, handles loading/error states, and avoids race conditions."),
    ("py_binary_format", False,
     "Write a Python `struct`-based encoder and decoder for a framed binary RPC protocol (`magic:4s, version:H, flags:H, seq:I, payload_len:I, crc32:I, payload`) supporting streaming chunked reads from a socket/buffer."),
    ("sql_query_opt", False,
     "Optimize this slow PostgreSQL query and propose the exact composite/partial indexes needed, explaining why:\n```sql\nSELECT o.id, o.total_cents, u.email\nFROM orders o JOIN users u ON u.id = o.user_id\nWHERE LOWER(o.status) = 'paid' AND o.created_at >= NOW() - INTERVAL '30 days'\nORDER BY o.created_at DESC LIMIT 50;\n```"),
]


def format_prompt(tok: PureQwen4Tokenizer, text: str, thinking: bool = False) -> List[int]:
    if thinking:
        s = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    else:
        s = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return tok.encode(s)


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
    ap = argparse.ArgumentParser(description="Harvest on-policy coding trajectories + target hidden taps for M4 DFlash2.")
    ap.add_argument("--bin", default=str(ROOT / "engines/zako/zako-lamq14"))
    ap.add_argument("--model-dir", default=str(ROOT / "models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB"))
    ap.add_argument("--dflash", default=str(ROOT / "models/DFlash2/dflash2_q4.q4iq"))
    ap.add_argument("--out-dftr", default="/tmp/m4_coding_train.dftr")
    ap.add_argument("--io-dir", default="/tmp/m4_target_io")
    ap.add_argument("--num-prompts", type=int, default=24)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--vram-target-mib", type=int, default=10800)
    ap.add_argument("--spec-mode", default="dflash2")
    ap.add_argument("--skip-embed-head", action="store_true")
    args = ap.parse_args()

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
    prompts = CODING_PROMPTS[: args.num_prompts]
    out_dftr = Path(args.out_dftr)
    out_dftr.parent.mkdir(parents=True, exist_ok=True)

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
    print(f"[harvest] Launching engine for {len(prompts)} coding prompts (max_new={args.max_new_tokens})...", flush=True)
    t_all = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    ready = proc.stdout.readline().strip()
    if ready != "READY":
        err = proc.stderr.read()
        raise RuntimeError(f"Engine failed to start: ready={ready!r}\n{err}")

    total_gen = 0
    for idx, (name, thinking, text) in enumerate(prompts):
        pids = format_prompt(tok, text, thinking=thinking)
        csv = ",".join(str(x) for x in pids)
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
        total_gen += len(gen_toks)
        print(f"  [{idx+1:2d}/{len(prompts)}] {name:20s} prompt={len(pids):3d} gen={len(gen_toks):3d} ({len(gen_toks)/max(dt,1e-3):5.1f} tok/s) | {done_line}", flush=True)

    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait(timeout=30)

    stats = parse_dftr_stats(out_dftr)
    stats["elapsed_s"] = round(time.time() - t_all, 1)
    print("[harvest] COMPLETE:", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
