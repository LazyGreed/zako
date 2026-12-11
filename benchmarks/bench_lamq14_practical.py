#!/usr/bin/env python3
"""
P2 Empirical Verification & Profiling Benchmark for zako-lamq14 (Blackwell sm_120a).
Evaluates non-repetitive representative workloads across:
  - 4 modes: nospec, dflash2, lookup, hybrid
  - 2 decoding regimes: greedy (temp=0.0) and sampled (temp=0.7, top_p=0.9, top_k=20, pres=0.3)
  - 5 workloads: novel_code, code_edit, reasoning, tool_call, long_ctx_retrieval
Measures TTFT, decode TPS, E2E TPS, step p50/p95 latency, avg_accept, peak RSS & NVML VRAM.
"""
import json, os, statistics, subprocess, sys, time
from pathlib import Path

ROOT = Path("/home/kosal/gemini-workspace/zako")
BIN = ROOT / "engines/zako/zako-lamq14"
MODEL_DIR = ROOT / "models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB"
DFLASH = ROOT / "models/DFlash2/dflash2_q4.q4iq"
OUT_JSON = Path(sys.argv[1]) if len(sys.argv) > 1 else (ROOT / "benchmarks/results_lamq14_baseline.json")

sys.path.insert(0, str(ROOT / "engines/zako/tools"))
from serve_zako import load_qwen4_tokenizer

def get_nvml_mib():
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

def get_rss_gib(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            for l in f:
                if l.startswith("VmRSS:"):
                    return int(l.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return -1.0

def build_workloads(tok):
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

    prompts = {
        "novel_code": (
            "Write a clean, self-contained Python 3.12 implementation of a lock-free-style "
            "LRU-K cache with O(1) get/put, TTL expiration, and hit/miss stats, plus 3 pytest unit tests."
        ),
        "code_edit": (
            "Refactor the following C++17 ring buffer to fix the wrap-around race condition, "
            "use std::atomic with acquire/release ordering, and add try_pop_batch(T* out, size_t n):\n"
            "```cpp\n"
            "template<typename T, size_t N> struct Ring {\n"
            "  T buf[N]; size_t head = 0, tail = 0;\n"
            "  bool push(const T& v) { if ((tail + 1) % N == head) return false; buf[tail] = v; tail = (tail + 1) % N; return true; }\n"
            "  bool pop(T& out) { if (head == tail) return false; out = buf[head]; head = (head + 1) % N; return true; }\n"
            "};\n```"
        ),
        "reasoning": (
            "A CUDA kernel launches 128 thread blocks of 256 threads each on a GPU with 70 SMs. "
            "Each thread uses 48 registers and each block uses 24 KiB shared memory. "
            "Given 65536 registers/SM and 100 KiB shared memory/SM (max 48 warps/SM, max 16 blocks/SM), "
            "calculate the exact active warps per SM, theoretical occupancy, and identify the limiting resource."
        ),
        "tool_call": (
            "You have tools: read_file(path), grep_search(pattern, path), run_tests(target). "
            "A user reports a crash in `engines/zako/tools/serve_zako.py` when `max_tokens` is negative. "
            "Emit the exact JSON tool calls to locate the validation logic and run the regression suite."
        ),
        "long_ctx_retrieval": (
            f"Below is a telemetry log:\n{long_doc}\n\n"
            "Find the exact `secret_code`, `service`, `region`, and `latency_p99` for Record #0091-SPECIAL "
            "and explain what SLA alert should fire."
        ),
    }

    encoded = {}
    for name, text in prompts.items():
        msgs = [{"role": "user", "content": text}]
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        encoded[name] = ids
    return encoded

def main():
    tok = load_qwen4_tokenizer(MODEL_DIR)
    workloads = build_workloads(tok)
    for k, v in workloads.items():
        print(f"Workload {k}: prompt_len={len(v)} tokens", flush=True)

    env = os.environ.copy()
    env["PATH"] = "/usr/lib/wsl/lib:/usr/local/cuda/bin:" + env.get("PATH", "")

    cmd = [
        str(BIN),
        "--model-dir", str(MODEL_DIR),
        "--dflash", str(DFLASH),
        "--max-seq", "16384",
        "--vram-target-mib", "12350",
        "--serve-stdin",
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    ready = proc.stdout.readline().strip()
    assert ready == "READY", f"Expected READY, got {ready!r}"

    modes = ["nospec", "dflash2", "lookup", "hybrid"]
    regimes = [
        ("greedy", "temp=0.0"),
        ("sampled", "temp=0.7 top_p=0.9 top_k=20 pres=0.3 seed=42"),
    ]
    max_new = 192
    results = []
    peak_rss = 0.0
    peak_vram = 0

    for regime_name, sp_args in regimes:
        for mode in modes:
            for w_name, pids in workloads.items():
                pids_csv = ",".join(str(x) for x in pids)
                t0 = time.perf_counter()
                proc.stdin.write(f"GEN {mode} {max_new} 151645,151643 {pids_csv} {sp_args}\n")
                proc.stdin.flush()

                t_first = None
                step_ts = []
                toks = []
                done_line = ""
                while True:
                    line = proc.stdout.readline().strip()
                    now = time.perf_counter()
                    if line.startswith("T "):
                        if t_first is None:
                            t_first = now
                        step_ts.append(now)
                        toks.extend(int(x) for x in line[2:].replace(",", " ").split())
                    elif line.startswith("DONE "):
                        done_line = line
                        break
                    elif line.startswith("ERR "):
                        raise RuntimeError(f"Engine error: {line}")
                    elif not line:
                        raise RuntimeError("Unexpected EOF")
                t_end = time.perf_counter()

                parts = done_line.split()
                n_gen = int(parts[1])
                pf_tps = float(parts[2])
                dec_tps = float(parts[3])
                avg_acc = float(parts[4]) if len(parts) > 4 else 1.0

                ttft_ms = ((t_first or t_end) - t0) * 1000.0
                e2e_s = t_end - t0
                e2e_tps = n_gen / max(e2e_s, 1e-6)
                deltas_ms = [(step_ts[i] - step_ts[i-1]) * 1000.0 for i in range(1, len(step_ts))]
                p50_ms = statistics.median(deltas_ms) if deltas_ms else 0.0
                p95_ms = sorted(deltas_ms)[int(0.95 * (len(deltas_ms) - 1))] if deltas_ms else 0.0

                rss = get_rss_gib(proc.pid)
                vram, vtot = get_nvml_mib()
                peak_rss = max(peak_rss, rss)
                peak_vram = max(peak_vram, vram)

                rec = {
                    "regime": regime_name,
                    "mode": mode,
                    "workload": w_name,
                    "prompt_len": len(pids),
                    "gen_len": n_gen,
                    "ttft_ms": round(ttft_ms, 1),
                    "prefill_tps": round(pf_tps, 1),
                    "decode_tps": round(dec_tps, 2),
                    "e2e_tps": round(e2e_tps, 2),
                    "step_p50_ms": round(p50_ms, 2),
                    "step_p95_ms": round(p95_ms, 2),
                    "avg_accept": round(avg_acc, 3),
                    "rss_gib": round(rss, 2),
                    "vram_mib": vram,
                    "vram_total_mib": vtot,
                }
                results.append(rec)
                print(
                    f"[{regime_name:7s} | {mode:7s} | {w_name:18s}] "
                    f"gen={n_gen:3d} ttft={ttft_ms:6.1f}ms dec={dec_tps:6.2f} tok/s "
                    f"e2e={e2e_tps:6.2f} acc={avg_acc:5.2f} p50={p50_ms:5.1f}ms p95={p95_ms:5.1f}ms",
                    flush=True,
                )

    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait(timeout=10)

    summary = {}
    for regime_name, _ in regimes:
        for mode in modes:
            sub = [r for r in results if r["regime"] == regime_name and r["mode"] == mode]
            key = f"{regime_name}/{mode}"
            summary[key] = {
                "avg_decode_tps": round(statistics.mean(r["decode_tps"] for r in sub), 2),
                "avg_e2e_tps": round(statistics.mean(r["e2e_tps"] for r in sub), 2),
                "avg_accept": round(statistics.mean(r["avg_accept"] for r in sub), 3),
                "avg_ttft_ms": round(statistics.mean(r["ttft_ms"] for r in sub), 1),
            }

    payload = {
        "peak_rss_gib": round(peak_rss, 2),
        "peak_vram_mib": peak_vram,
        "summary": summary,
        "runs": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print("\n=== SUMMARY ===")
    for k, v in summary.items():
        print(f"  {k:16s}: decode={v['avg_decode_tps']:6.2f} tok/s | e2e={v['avg_e2e_tps']:6.2f} | acc={v['avg_accept']:.3f} | ttft={v['avg_ttft_ms']:.1f}ms")
    print(f"Peak RSS={peak_rss:.2f} GiB | Peak NVML VRAM={peak_vram} MiB")

if __name__ == "__main__":
    main()
