#!/usr/bin/env python3
"""A/B Benchmark: Baseline DFlash2 (`dflash2_q4.q4iq`) vs M4 Candidate (`dflash2_m4_coding_cand.q4iq`)
on `zako-lamq14 --max-seq 262144` across a 9-workload matrix (coding, edits, diffs, SQL, tool-call,
reasoning, long-context needle, and sustained long generation).

Verifies:
  - 0-DIFF greedy token parity between Baseline and Candidate across every workload
  - Exact `avg_accept`, `decode_tps`, `e2e_tps`, `ttft_ms`, peak NVML VRAM, and host RSS
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from bench_p2_matrix import PureQwen4Tokenizer


def get_nvml_mib() -> Tuple[int, int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            env={**os.environ, "PATH": "/usr/lib/wsl/lib:/usr/local/cuda/bin:" + os.environ.get("PATH", "")},
            text=True,
        ).strip().splitlines()[0]
        u, t = [int(x.strip()) for x in out.split(",")]
        return u, t
    except Exception:
        return -1, -1


def get_rss_mib(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return -1.0


def build_9_workloads(tok: PureQwen4Tokenizer) -> List[Tuple[str, int, List[int]]]:
    long_doc = "\n".join(
        f"Record #{i:04d}: service=svc-{i%17}, region=ap-southeast-{(i%3)+1}, "
        f"latency_p99={12.4 + (i*7 % 89) * 0.3:.1f}ms, error_budget={99.5 - (i%11)*0.04:.2f}%, "
        f"owner=team-{(i*3)%13}, token=K{(i*2654435761) & 0xFFFF:04X}."
        for i in range(180)
    )
    long_doc += "\nRecord #0091-SPECIAL: service=billing-ledger, region=eu-central-1, latency_p99=418.7ms, secret_code=ZAKO-9472-OMEGA, owner=team-core.\n"
    long_doc += "\n".join(
        f"Record #{i:04d}: service=svc-{i%19}, region=us-east-{(i%2)+1}, "
        f"latency_p99={15.1 + (i*5 % 73) * 0.4:.1f}ms, owner=team-{(i*5)%11}."
        for i in range(180, 320)
    )

    specs = [
        ("novel_code", 256,
         "Write a clean, self-contained Python 3.12 implementation of an LRU-K cache with O(1) get/put, TTL expiration, and hit/miss stats, plus 3 pytest unit tests."),
        ("code_edit", 256,
         "Refactor this C++17 ring buffer to fix the wrap-around race condition, use std::atomic with acquire/release ordering, and add try_pop_batch(T* out, size_t n):\n```cpp\ntemplate<typename T, size_t N> struct Ring {\n  T buf[N]; size_t head = 0, tail = 0;\n  bool push(const T& v) { if ((tail + 1) % N == head) return false; buf[tail] = v; tail = (tail + 1) % N; return true; }\n  bool pop(T& out) { if (head == tail) return false; out = buf[head]; head = (head + 1) % N; return true; }\n};\n```"),
        ("rust_1k", 256,
         "Implement a lock-free single-producer single-consumer (SPSC) bounded ring buffer in Rust using `AtomicUsize`, `CachePadded` indices, and `UnsafeCell`, with unit tests."),
        ("verbatim_edit", 256,
         "Repeat the following Python module verbatim, changing ONLY `timeout=5` to `timeout=30` and adding type annotations to `fetch_all`:\n```python\nimport urllib.request\nDEFAULT_HEADERS = {'User-Agent': 'zako-client/1.0', 'Accept': 'application/json'}\ndef fetch_one(url, timeout=5):\n    req = urllib.request.Request(url, headers=DEFAULT_HEADERS)\n    with urllib.request.urlopen(req, timeout=timeout) as resp:\n        return resp.status, resp.read().decode('utf-8')\ndef fetch_all(urls, timeout=5):\n    return [fetch_one(u, timeout=timeout) for u in urls]\n```"),
        ("tool_call", 192,
         "You have tools: read_file(path), grep_search(pattern, path), run_tests(target). A user reports a crash in `engines/zako/tools/serve_zako.py` when `max_tokens` is negative. Emit the exact JSON tool calls to locate the validation logic and run the regression suite."),
        ("sql_analytics", 256,
         "Write a PostgreSQL query with CTEs and window functions that computes 7-day rolling revenue, rank per region, and WoW growth percentage from `orders(id, region, amount_cents, created_at)`."),
        ("reasoning", 256,
         "A CUDA kernel launches 128 thread blocks of 256 threads each on a GPU with 70 SMs. Each thread uses 48 registers and each block uses 24 KiB shared memory. Given 65536 registers/SM and 100 KiB shared memory/SM (max 48 warps/SM, max 16 blocks/SM), calculate the exact active warps per SM, theoretical occupancy, and identify the limiting resource."),
        ("long_needle", 192,
         f"Below is a telemetry log:\n{long_doc}\n\nFind the exact `secret_code`, `service`, `region`, and `latency_p99` for Record #0091-SPECIAL and explain what SLA alert should fire."),
        ("gen_1024", 1024,
         "Write a comprehensive, production-grade Python 3.12 asynchronous HTTP task scheduler module (`scheduler.py`) with priority queues, per-host concurrency limits, exponential backoff retries, circuit breaker, Prometheus-style metrics counters, and a full unittest suite."),
    ]
    out = []
    for name, max_new, prompt in specs:
        s = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        out.append((name, max_new, tok.encode(s)))
    return out


def run_suite(bin_path: str, model_dir: str, dflash_path: str, max_seq: int, vram_target: int, workloads: list, spec_mode: str = "dflash2") -> dict:
    cmd = [
        bin_path,
        "--model-dir", model_dir,
        "--dflash", dflash_path,
        "--max-seq", str(max_seq),
        "--vram-target-mib", str(vram_target),
        "--no-prefix-cache",
        "--serve-stdin",
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    ready = proc.stdout.readline().strip()
    if ready != "READY":
        raise RuntimeError(f"Engine failed to start: {ready!r}\n{proc.stderr.read()}")

    results: Dict[str, dict] = {}
    peak_vram = 0
    peak_rss = 0.0

    # Warmup 1 short request
    proc.stdin.write(f"GEN {spec_mode} 16 248046,248044 248045,846,198,9707,248046,198,248045,74455,198 temp=0.0\n")
    proc.stdin.flush()
    while True:
        ln = proc.stdout.readline().strip()
        if ln.startswith("DONE ") or ln.startswith("ERR ") or not ln:
            break

    for name, max_new, pids in workloads:
        csv = ",".join(str(x) for x in pids)
        t0 = time.perf_counter()
        proc.stdin.write(f"GEN {spec_mode} {max_new} 248046,248044 {csv} temp=0.0\n")
        proc.stdin.flush()
        toks = []
        done_parts = []
        while True:
            ln = proc.stdout.readline().strip()
            if ln.startswith("T "):
                toks.extend(int(x) for x in ln[2:].replace(",", " ").split())
            elif ln.startswith("DONE "):
                done_parts = ln.split()
                break
            elif ln.startswith("ERR ") or not ln:
                raise RuntimeError(f"Workload {name} failed: {ln}")
        wall_s = time.perf_counter() - t0
        v_used, _ = get_nvml_mib()
        rss = get_rss_mib(proc.pid)
        peak_vram = max(peak_vram, v_used)
        peak_rss = max(peak_rss, rss)

        # DONE <n_gen> <ttft_ms> <decode_tps> <avg_acc>
        n_gen = int(done_parts[1]) if len(done_parts) > 1 else len(toks)
        ttft_ms = float(done_parts[2]) if len(done_parts) > 2 else 0.0
        dec_tps = float(done_parts[3]) if len(done_parts) > 3 else (len(toks) / max(wall_s, 1e-6))
        avg_acc = float(done_parts[4]) if len(done_parts) > 4 else 1.0
        results[name] = {
            "n_gen": n_gen,
            "ttft_ms": ttft_ms,
            "decode_tps": dec_tps,
            "e2e_tps": n_gen / max(wall_s, 1e-6),
            "avg_accept": avg_acc,
            "tokens": toks,
        }
        print(f"  [{Path(dflash_path).name}] {name:14s} gen={n_gen:4d} acc={avg_acc:.3f} dec_tps={dec_tps:6.2f} ttft={ttft_ms:6.1f}ms", flush=True)

    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait(timeout=30)
    return {
        "dflash": dflash_path,
        "peak_vram_mib": peak_vram,
        "peak_rss_mib": round(peak_rss, 1),
        "workloads": results,
    }


def main():
    ap = argparse.ArgumentParser(description="A/B benchmark baseline vs M4 candidate DFlash2 at 256K context.")
    ap.add_argument("--bin", default=str(ROOT / "engines/zako/zako-lamq14"))
    ap.add_argument("--model-dir", default=str(ROOT / "models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB"))
    ap.add_argument("--baseline", default=str(ROOT / "models/DFlash2/dflash2_q4.q4iq"))
    ap.add_argument("--candidate", default=str(ROOT / "models/DFlash2/dflash2_m4_coding_cand.q4iq"))
    ap.add_argument("--max-seq", type=int, default=262144)
    ap.add_argument("--vram-target-mib", type=int, default=10800)
    ap.add_argument("--spec-mode", default="dflash2")
    ap.add_argument("--out-json", default="/tmp/m4_ab_256k.json")
    args = ap.parse_args()

    tok = PureQwen4Tokenizer(Path(args.model_dir) / "tokenizer.json")
    workloads = build_9_workloads(tok)

    print("=== Running BASELINE DFlash2 (256K, 9 workloads) ===", flush=True)
    base = run_suite(args.bin, args.model_dir, args.baseline, args.max_seq, args.vram_target_mib, workloads, args.spec_mode)

    print("\n=== Running M4 CANDIDATE DFlash2 (256K, 9 workloads) ===", flush=True)
    cand = run_suite(args.bin, args.model_dir, args.candidate, args.max_seq, args.vram_target_mib, workloads, args.spec_mode)

    print("\n=== A/B SUMMARY (256K, 0-DIFF Parity Check) ===", flush=True)
    total_diffs = 0
    base_accs, cand_accs = [], []
    base_tps, cand_tps = [], []
    rows = []
    for name, _, _ in workloads:
        b = base["workloads"][name]
        c = cand["workloads"][name]
        diffs = sum(1 for x, y in zip(b["tokens"], c["tokens"]) if x != y) + abs(len(b["tokens"]) - len(c["tokens"]))
        total_diffs += diffs
        base_accs.append(b["avg_accept"])
        cand_accs.append(c["avg_accept"])
        base_tps.append(b["decode_tps"])
        cand_tps.append(c["decode_tps"])
        d_acc = c["avg_accept"] - b["avg_accept"]
        d_tps_pct = (c["decode_tps"] - b["decode_tps"]) / max(b["decode_tps"], 1e-6) * 100.0
        rows.append({
            "workload": name,
            "base_acc": b["avg_accept"],
            "cand_acc": c["avg_accept"],
            "delta_acc": round(d_acc, 4),
            "base_tps": b["decode_tps"],
            "cand_tps": c["decode_tps"],
            "delta_tps_pct": round(d_tps_pct, 2),
            "token_diffs": diffs,
        })
        print(
            f"  {name:14s} | acc: {b['avg_accept']:.3f} -> {c['avg_accept']:.3f} ({d_acc:+.3f}) | "
            f"TPS: {b['decode_tps']:6.2f} -> {c['decode_tps']:6.2f} ({d_tps_pct:+5.2f}%) | diffs={diffs}",
            flush=True,
        )

    mean_b_acc = statistics.mean(base_accs)
    mean_c_acc = statistics.mean(cand_accs)
    mean_b_tps = statistics.mean(base_tps)
    mean_c_tps = statistics.mean(cand_tps)
    summary = {
        "max_seq": args.max_seq,
        "spec_mode": args.spec_mode,
        "total_token_diffs": total_diffs,
        "base_mean_acc": round(mean_b_acc, 4),
        "cand_mean_acc": round(mean_c_acc, 4),
        "delta_mean_acc": round(mean_c_acc - mean_b_acc, 4),
        "base_mean_tps": round(mean_b_tps, 2),
        "cand_mean_tps": round(mean_c_tps, 2),
        "delta_mean_tps_pct": round((mean_c_tps - mean_b_tps) / max(mean_b_tps, 1e-6) * 100.0, 2),
        "base_peak_vram_mib": base["peak_vram_mib"],
        "cand_peak_vram_mib": cand["peak_vram_mib"],
        "base_peak_rss_mib": base["peak_rss_mib"],
        "cand_peak_rss_mib": cand["peak_rss_mib"],
        "rows": rows,
    }
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\nALL-9 MEAN | acc: {mean_b_acc:.3f} -> {mean_c_acc:.3f} ({mean_c_acc-mean_b_acc:+.3f}) | "
        f"TPS: {mean_b_tps:.2f} -> {mean_c_tps:.2f} ({summary['delta_mean_tps_pct']:+.2f}%) | "
        f"0-DIFF={total_diffs == 0} | VRAM={cand['peak_vram_mib']}MiB RSS={cand['peak_rss_mib']}MiB",
        flush=True,
    )
    if total_diffs > 0:
        print(f"NOTE: {total_diffs} greedy token diffs observed (check BF16 verify-width tie-breaks across T=4/T=8)", flush=True)


if __name__ == "__main__":
    main()
