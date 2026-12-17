#!/usr/bin/env python3
"""
P2 Empirical Verification & Profiling Benchmark for zako-lamq14 (Blackwell sm_120a).
Evaluates non-repetitive representative workloads across:
  - 4 modes: nospec, dflash2, lookup, hybrid
  - 2 decoding regimes: greedy (temp=0.0) and sampled (temp=0.7, top_p=0.9, top_k=20, pres=0.3)
  - 5 workloads: novel_code, code_edit, reasoning, tool_call, long_ctx_retrieval
Measures TTFT, decode TPS, E2E TPS, step p50/p95 latency, avg_accept, peak RSS & NVML VRAM.

Hardened with Dragstrip (arXiv:2612.21036v1) measurement reliability practices:
  - Host-wide GPU isolation lock via fcntl.flock (/tmp/zako-gpu-bench.lock)
  - Paired geometric-mean speedup R, clipped log10 score S, narrow-lead (<15%) & jitter (span > 1.25x) flags
  - Host-vs-GPU wall-time decomposition with host_bound (>50% host/overhead share) flagging
"""
import argparse
import contextlib
import fcntl
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "engines/zako/zako-lamq14"
MODEL_DIR = ROOT / "models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB"
DFLASH = ROOT / "models/DFlash2/dflash2_q4.q4iq"
DEFAULT_OUT_JSON = ROOT / "benchmarks/results_lamq14_baseline.json"
GPU_LOCK_PATH = Path("/tmp/zako-gpu-bench.lock")

NARROW_LEAD_RATIO = 1.15   # <15% change flagged as narrow lead
HIGH_JITTER_SPAN = 1.25    # max/min paired ratio span > 1.25x flagged as high jitter
HOST_BOUND_THRESHOLD = 0.50  # >50% host/overhead wall-time share flagged as host_bound
DRAGSTRIP_SCORE_MIN = 0.0
DRAGSTRIP_SCORE_MAX = 4.0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "P2 empirical verification & profiling benchmark for zako-lamq14 "
            "with Dragstrip (arXiv:2612.21036v1) measurement reliability guards."
        )
    )
    parser.add_argument(
        "out_json",
        nargs="?",
        type=Path,
        default=DEFAULT_OUT_JSON,
        help=f"Output JSON results path (default: {DEFAULT_OUT_JSON})",
    )
    parser.add_argument(
        "--gpu-lock",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            f"Acquire exclusive host-wide fcntl.flock on {GPU_LOCK_PATH} to prevent "
            "concurrent GPU contention (default: enabled; pass --no-gpu-lock to opt out)."
        ),
    )
    parser.add_argument(
        "--compare-baseline",
        type=Path,
        default=None,
        metavar="RESULTS_JSON",
        help=(
            "Compare this run against a baseline results JSON using Dragstrip paired "
            "geometric-mean speedup R, clipped log10 score S, narrow-lead (<15%%), "
            "and run-to-run jitter (span > 1.25x) diagnostics."
        ),
    )
    return parser.parse_args(argv)


@contextlib.contextmanager
def gpu_isolation_lock(enabled: bool = True, lock_path: Path = GPU_LOCK_PATH):
    """Acquire an exclusive host-wide flock so concurrent GPU jobs never corrupt timings."""
    if not enabled:
        yield {"enabled": False, "path": str(lock_path), "wait_s": 0.0}
        return

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = open(lock_path, "a+")
    t_wait0 = time.perf_counter()
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        wait_s = time.perf_counter() - t_wait0
        try:
            lock_file.seek(0)
            lock_file.truncate()
            lock_file.write(
                f"pid={os.getpid()} script={Path(__file__).name} ts={time.time():.3f}\n"
            )
            lock_file.flush()
        except OSError:
            pass
        if wait_s >= 0.05:
            print(
                f"[gpu-lock] Acquired {lock_path} after waiting {wait_s:.2f}s",
                flush=True,
            )
        yield {"enabled": True, "path": str(lock_path), "wait_s": round(wait_s, 3)}
    finally:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        finally:
            lock_file.close()


def decompose_wall_time(wall_ms, prompt_len, pf_tps, gen_len, dec_tps):
    """Separate reported engine prefill+decode time from total client wall-clock/host overhead."""
    if (
        wall_ms is None
        or wall_ms <= 0.0
        or pf_tps is None
        or pf_tps <= 0.0
        or dec_tps is None
        or dec_tps <= 0.0
    ):
        return None

    engine_prefill_ms = (prompt_len / pf_tps) * 1000.0
    engine_decode_ms = (gen_len / dec_tps) * 1000.0
    engine_total_ms = engine_prefill_ms + engine_decode_ms
    # Cap active engine share at 1.0 when timer boundaries slightly overlap (Dragstrip App. E).
    engine_share = min(1.0, engine_total_ms / wall_ms)
    host_overhead_ms = max(0.0, wall_ms - engine_total_ms)
    host_share = max(0.0, 1.0 - engine_share)
    return {
        "wall_ms": round(wall_ms, 2),
        "engine_prefill_ms": round(engine_prefill_ms, 2),
        "engine_decode_ms": round(engine_decode_ms, 2),
        "engine_total_ms": round(engine_total_ms, 2),
        "host_overhead_ms": round(host_overhead_ms, 2),
        "engine_share": round(engine_share, 4),
        "host_share": round(host_share, 4),
        "host_bound": host_share > HOST_BOUND_THRESHOLD,
    }


def summarize_wall_time_decomposition(results, regimes, modes):
    """Aggregate host-vs-GPU wall-time decomposition overall and per regime/mode."""
    valid = [
        r
        for r in results
        if r.get("wall_ms") is not None and r.get("engine_total_ms") is not None
    ]
    if not valid:
        return {
            "runs_analyzed": 0,
            "host_bound_threshold": HOST_BOUND_THRESHOLD,
            "host_bound": False,
            "by_group": {},
        }

    def _agg(rows):
        total_wall = sum(r["wall_ms"] for r in rows)
        total_pf = sum(r["engine_prefill_ms"] for r in rows)
        total_dec = sum(r["engine_decode_ms"] for r in rows)
        total_eng = sum(r["engine_total_ms"] for r in rows)
        total_host = sum(r["host_overhead_ms"] for r in rows)
        med_eng_share = statistics.median(r["engine_share"] for r in rows)
        med_host_share = statistics.median(r["host_share"] for r in rows)
        mean_host_share = statistics.mean(r["host_share"] for r in rows)
        host_bound_runs = sum(1 for r in rows if r["host_bound"])
        agg_host_share = (total_host / total_wall) if total_wall > 0.0 else 0.0
        return {
            "runs_analyzed": len(rows),
            "total_wall_ms": round(total_wall, 2),
            "total_engine_prefill_ms": round(total_pf, 2),
            "total_engine_decode_ms": round(total_dec, 2),
            "total_engine_ms": round(total_eng, 2),
            "total_host_overhead_ms": round(total_host, 2),
            "median_engine_share": round(med_eng_share, 4),
            "median_host_share": round(med_host_share, 4),
            "mean_host_share": round(mean_host_share, 4),
            "aggregate_host_share": round(agg_host_share, 4),
            "host_bound_runs": host_bound_runs,
            "host_bound_fraction": round(host_bound_runs / len(rows), 4),
            "host_bound": med_host_share > HOST_BOUND_THRESHOLD,
        }

    overall = _agg(valid)
    by_group = {}
    for regime_name, _ in regimes:
        for mode in modes:
            sub = [
                r
                for r in valid
                if r["regime"] == regime_name and r["mode"] == mode
            ]
            if sub:
                by_group[f"{regime_name}/{mode}"] = _agg(sub)

    overall["host_bound_threshold"] = HOST_BOUND_THRESHOLD
    overall["by_group"] = by_group
    return overall


def compute_dragstrip_stats(ratios):
    """Compute Dragstrip geometric-mean speedup R, clipped log10 score S, and reliability flags."""
    valid = [r for r in ratios if r is not None and math.isfinite(r) and r > 0.0]
    if not valid:
        return None

    r_geomean = math.exp(sum(math.log(r) for r in valid) / len(valid))
    s_clipped = (
        sum(
            min(DRAGSTRIP_SCORE_MAX, max(DRAGSTRIP_SCORE_MIN, math.log10(r)))
            for r in valid
        )
        / len(valid)
    )
    min_r = min(valid)
    max_r = max(valid)
    span = max_r / min_r
    narrow_lead = max(r_geomean, 1.0 / r_geomean) < NARROW_LEAD_RATIO
    high_jitter = span > HIGH_JITTER_SPAN
    flags = []
    if narrow_lead:
        flags.append("narrow_lead")
    if high_jitter:
        flags.append("high_jitter")

    return {
        "n_pairs": len(valid),
        "R": round(r_geomean, 4),
        "S": round(s_clipped, 4),
        "pct_change": round((r_geomean - 1.0) * 100.0, 2),
        "min_ratio": round(min_r, 4),
        "max_ratio": round(max_r, 4),
        "span": round(span, 4),
        "narrow_lead": narrow_lead,
        "high_jitter": high_jitter,
        "flags": flags,
    }


def compare_against_baseline(current_runs, baseline_path: Path, regimes, modes):
    """Pair current runs against a baseline results JSON and compute Dragstrip metrics."""
    base_payload = json.loads(baseline_path.read_text())
    base_runs = base_payload.get("runs", [])
    base_index = {
        (r["regime"], r["mode"], r["workload"]): r
        for r in base_runs
        if all(k in r for k in ("regime", "mode", "workload"))
    }

    paired = []
    unmatched = []
    for cur in current_runs:
        key = (cur["regime"], cur["mode"], cur["workload"])
        base = base_index.get(key)
        if base is None:
            unmatched.append(f"{cur['regime']}/{cur['mode']}/{cur['workload']}")
            continue
        paired.append((cur, base))

    def _ratio_higher_better(cur, base, field):
        c_val = cur.get(field)
        b_val = base.get(field)
        if c_val is None or b_val is None or c_val <= 0 or b_val <= 0:
            return None
        return float(c_val) / float(b_val)

    def _ratio_lower_better(cur, base, field):
        c_val = cur.get(field)
        b_val = base.get(field)
        if c_val is None or b_val is None or c_val <= 0 or b_val <= 0:
            return None
        return float(b_val) / float(c_val)

    def _metric_bundle(pairs):
        return {
            "decode_tps": compute_dragstrip_stats(
                [_ratio_higher_better(c, b, "decode_tps") for c, b in pairs]
            ),
            "e2e_tps": compute_dragstrip_stats(
                [_ratio_higher_better(c, b, "e2e_tps") for c, b in pairs]
            ),
            "ttft_ms": compute_dragstrip_stats(
                [_ratio_lower_better(c, b, "ttft_ms") for c, b in pairs]
            ),
        }

    by_group = {}
    for regime_name, _ in regimes:
        for mode in modes:
            sub = [
                (c, b)
                for c, b in paired
                if c["regime"] == regime_name and c["mode"] == mode
            ]
            if sub:
                by_group[f"{regime_name}/{mode}"] = _metric_bundle(sub)

    return {
        "baseline_path": str(baseline_path),
        "paired_runs": len(paired),
        "unmatched_runs": len(unmatched),
        "thresholds": {
            "narrow_lead_ratio": NARROW_LEAD_RATIO,
            "high_jitter_span": HIGH_JITTER_SPAN,
            "score_clip_bounds": [DRAGSTRIP_SCORE_MIN, DRAGSTRIP_SCORE_MAX],
        },
        "overall": _metric_bundle(paired),
        "by_group": by_group,
    }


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


def print_wall_time_decomposition(decomp):
    print("\n=== HOST VS GPU WALL-TIME DECOMPOSITION ===")
    if decomp.get("runs_analyzed", 0) == 0:
        print("  No runs with both engine and client wall-clock timings.")
        return

    overall_flag = " [HOST_BOUND]" if decomp["host_bound"] else ""
    print(
        f"  {'overall':16s}: wall={decomp['total_wall_ms']:8.1f}ms | "
        f"engine={decomp['total_engine_ms']:8.1f}ms "
        f"(pf={decomp['total_engine_prefill_ms']:.1f}ms, dec={decomp['total_engine_decode_ms']:.1f}ms) | "
        f"host={decomp['total_host_overhead_ms']:7.1f}ms "
        f"(med_host={decomp['median_host_share']*100:5.1f}%, "
        f"host_bound={decomp['host_bound_runs']}/{decomp['runs_analyzed']}){overall_flag}"
    )
    for k, v in decomp.get("by_group", {}).items():
        flag = " [HOST_BOUND]" if v["host_bound"] else ""
        print(
            f"  {k:16s}: wall={v['total_wall_ms']:8.1f}ms | "
            f"engine={v['total_engine_ms']:8.1f}ms | "
            f"host={v['total_host_overhead_ms']:7.1f}ms "
            f"(med_host={v['median_host_share']*100:5.1f}%, "
            f"host_bound={v['host_bound_runs']}/{v['runs_analyzed']}){flag}"
        )


def print_baseline_comparison(cmp_report):
    print(f"\n=== DRAGSTRIP BASELINE COMPARISON (vs {cmp_report['baseline_path']}) ===")
    print(
        f"  Paired runs: {cmp_report['paired_runs']} | Unmatched: {cmp_report['unmatched_runs']}"
    )

    def _fmt(stats):
        if not stats:
            return "n/a"
        tags = ""
        if stats["flags"]:
            tags = " [" + ",".join(f.upper() for f in stats["flags"]) + "]"
        return (
            f"R={stats['R']:.3f}x ({stats['pct_change']:+.1f}%) "
            f"S={stats['S']:.3f} span={stats['span']:.2f}x{tags}"
        )

    ov = cmp_report["overall"]
    print(
        f"  {'overall':16s}: dec: {_fmt(ov['decode_tps'])} | "
        f"e2e: {_fmt(ov['e2e_tps'])} | ttft: {_fmt(ov['ttft_ms'])}"
    )
    for k, v in cmp_report.get("by_group", {}).items():
        print(
            f"  {k:16s}: dec: {_fmt(v['decode_tps'])} | "
            f"e2e: {_fmt(v['e2e_tps'])} | ttft: {_fmt(v['ttft_ms'])}"
        )


def main(argv=None):
    args = parse_args(argv)
    out_json = args.out_json

    if args.compare_baseline is not None and not args.compare_baseline.is_file():
        raise FileNotFoundError(f"Baseline results JSON not found: {args.compare_baseline}")

    sys.path.insert(0, str(ROOT / "engines/zako/tools"))
    from zako_serving.conversation import load_qwen4_tokenizer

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

    modes = ["nospec", "dflash2", "lookup", "hybrid"]
    regimes = [
        ("greedy", "temp=0.0"),
        ("sampled", "temp=0.7 top_p=0.9 top_k=20 pres=0.3 seed=42"),
    ]
    max_new = 192
    results = []
    peak_rss = 0.0
    peak_vram = 0

    with gpu_isolation_lock(enabled=args.gpu_lock) as lock_info:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            ready = proc.stdout.readline().strip()
            assert ready == "READY", f"Expected READY, got {ready!r}"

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
                        wall_ms = e2e_s * 1000.0
                        e2e_tps = n_gen / max(e2e_s, 1e-6)
                        deltas_ms = [(step_ts[i] - step_ts[i-1]) * 1000.0 for i in range(1, len(step_ts))]
                        p50_ms = statistics.median(deltas_ms) if deltas_ms else 0.0
                        p95_ms = sorted(deltas_ms)[int(0.95 * (len(deltas_ms) - 1))] if deltas_ms else 0.0

                        rss = get_rss_gib(proc.pid)
                        vram, vtot = get_nvml_mib()
                        peak_rss = max(peak_rss, rss)
                        peak_vram = max(peak_vram, vram)

                        decomp = decompose_wall_time(wall_ms, len(pids), pf_tps, n_gen, dec_tps)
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
                        if decomp is not None:
                            rec.update(decomp)
                        results.append(rec)

                        host_note = ""
                        if decomp is not None:
                            hb = " [HOST_BOUND]" if decomp["host_bound"] else ""
                            host_note = f" host={decomp['host_share']*100:4.1f}%{hb}"
                        print(
                            f"[{regime_name:7s} | {mode:7s} | {w_name:18s}] "
                            f"gen={n_gen:3d} ttft={ttft_ms:6.1f}ms dec={dec_tps:6.2f} tok/s "
                            f"e2e={e2e_tps:6.2f} acc={avg_acc:5.2f} p50={p50_ms:5.1f}ms p95={p95_ms:5.1f}ms"
                            f"{host_note}",
                            flush=True,
                        )

            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=10)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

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

    wall_time_decomposition = summarize_wall_time_decomposition(results, regimes, modes)

    payload = {
        "peak_rss_gib": round(peak_rss, 2),
        "peak_vram_mib": peak_vram,
        "gpu_lock": lock_info,
        "wall_time_decomposition": wall_time_decomposition,
        "summary": summary,
        "runs": results,
    }

    baseline_comparison = None
    if args.compare_baseline is not None:
        baseline_comparison = compare_against_baseline(
            results, args.compare_baseline, regimes, modes
        )
        payload["baseline_comparison"] = baseline_comparison

    out_json.write_text(json.dumps(payload, indent=2))
    print("\n=== SUMMARY ===")
    for k, v in summary.items():
        print(
            f"  {k:16s}: decode={v['avg_decode_tps']:6.2f} tok/s | "
            f"e2e={v['avg_e2e_tps']:6.2f} | acc={v['avg_accept']:.3f} | ttft={v['avg_ttft_ms']:.1f}ms"
        )
    print(f"Peak RSS={peak_rss:.2f} GiB | Peak NVML VRAM={peak_vram} MiB")
    print_wall_time_decomposition(wall_time_decomposition)
    if baseline_comparison is not None:
        print_baseline_comparison(baseline_comparison)


if __name__ == "__main__":
    main()
