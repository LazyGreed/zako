#!/usr/bin/env python3
"""True 256K Context Needle & True 32K Generation Validation Benchmark for zako.

Runs two real full-scale tests against zako-lamq14 (or zako-core) at max_seq=262144:
  1. True ~250K-256K context needle test: plants a unique verification code deep in
     a ~250,000-token haystack, validates exact needle retrieval, prefill tok/s, TTFT,
     decode tok/s, and hardware caps (RAM <= 10,000 MiB, NVML VRAM <= 11,412 MiB).
  2. True 32K generation (max_new=32768) sustained decode test: streams all 32,768
     tokens with EOS stopping disabled, records quartile decode TPS (0-8K, 8K-16K,
     16K-24K, 24K-32K), validates zero OOM / zero invalid token IDs / zero corruption,
     and enforces hardware caps throughout.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from bench_p2_matrix import PureQwen4Tokenizer, resolve_dflash_path

TOK_PATH_BY_TRACK = {
    "lamq14": ROOT / "models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB/tokenizer.json",
    "core": ROOT / "models/Qwen4-35B-A3B-Cyber-Q4_K_M/tokenizer.json",
}

DEFAULT_MODEL_BY_TRACK = {
    "lamq14": "models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB",
    "core": "models/Cyber-Q4_K_M/cyber_q4km.q4iq",
}

NEEDLE_CODE = "ZAKO-BLACKWELL-7394-OMEGA"
NEEDLE_TEXT = (
    f"\n[CRITICAL AUDIT RECORD 9941] The secret deployment verification code for "
    f"Project Kestrel-9 is: {NEEDLE_CODE}. Preserve this exact verification code.\n"
)

HAYSTACK_BLOCKS = [
    (
        "Cluster telemetry snapshot: node-alpha-04 reported PCIe Gen5 link speed 32.0 GT/s, "
        "NUMA node 0 memory bandwidth steady at 61.4 GB/s, thermal margin 24C, fan duty 48%, "
        "storage NVMe queue depth 16, zero uncorrected ECC errors across all DIMM channels.\n"
    ),
    (
        "Scheduler dispatch log: batch-id 48192 completed 64 micro-tasks with median latency "
        "1.42 ms and p99 latency 4.88 ms; worker pool utilization hovered around 72.5% while "
        "checkpoint compaction finished cleanly without stalling foreground RPC traffic.\n"
    ),
    (
        "Network fabric digest: RDMA RoCEv2 counters recorded 0.00% packet drop over the last "
        "300-second window, ECN markings stayed below 0.3%, ring buffer watermark remained at "
        "18%, and BGP session timers refreshed on schedule across all four spine switches.\n"
    ),
    (
        "Distributed KV store heartbeat: shard-17 replication lag measured 0.9 ms, write-ahead "
        "log fsync throughput sustained 14,200 IOPS, bloom filter false-positive rate held at "
        "0.008, and background scrub verified 4,096 contiguous 4 MiB blocks with zero drift.\n"
    ),
    (
        "Build pipeline artifact note: deterministic compiler cache hit rate reached 94.1%, "
        "container image layers verified via SHA-256 manifest digest, static analysis reported "
        "zero critical findings, and canary rollout progressed through zone-b without alerts.\n"
    ),
    (
        "Observability rollup: Prometheus scrape duration averaged 11.3 ms across 128 targets, "
        "time-series cardinality stayed within the 1.2M budget, alertmanager silence list had "
        "zero active overrides, and synthetic probe checks returned HTTP 200 in all regions.\n"
    ),
]


def find_nvidia_smi() -> str | None:
    p = shutil.which("nvidia-smi")
    if p:
        return p
    wsl_p = "/usr/lib/wsl/lib/nvidia-smi"
    if os.path.exists(wsl_p):
        return wsl_p
    return None


def query_nvml_vram_mib(smi_bin: str | None) -> float:
    if not smi_bin:
        return -1.0
    try:
        out = subprocess.check_output(
            [smi_bin, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return float(out.splitlines()[0])
    except Exception:
        return -1.0


def read_proc_mem_mib(pid: int) -> tuple[float, float]:
    """Return (VmRSS_MiB, VmHWM_MiB) for pid."""
    rss = -1.0
    hwm = -1.0
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) / 1024.0
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return rss, hwm


class ResourceMonitor:
    def __init__(self, pid: int, smi_bin: str | None, interval_s: float = 0.5):
        self.pid = pid
        self.smi_bin = smi_bin
        self.interval_s = interval_s
        self.peak_vram_mib = -1.0
        self.peak_rss_mib = -1.0
        self.peak_hwm_mib = -1.0
        self.samples = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.sample_once()
        self._thread.start()

    def sample_once(self):
        v = query_nvml_vram_mib(self.smi_bin)
        rss, hwm = read_proc_mem_mib(self.pid)
        if v > self.peak_vram_mib:
            self.peak_vram_mib = v
        if rss > self.peak_rss_mib:
            self.peak_rss_mib = rss
        if hwm > self.peak_hwm_mib:
            self.peak_hwm_mib = hwm
        self.samples += 1

    def _loop(self):
        while not self._stop.wait(self.interval_s):
            self.sample_once()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=3.0)
        self.sample_once()

    def reset_peaks(self):
        self.peak_vram_mib = -1.0
        self.peak_rss_mib = -1.0
        self.peak_hwm_mib = -1.0
        self.samples = 0
        self.sample_once()

    def peak_ram_mib(self) -> float:
        return max(self.peak_rss_mib, self.peak_hwm_mib)


def build_engine_cmd(track: str, max_seq: int, dflash_path: str, vram_target_mib: float | None) -> list[str]:
    if track == "lamq14":
        cmd = [
            str(ROOT / "engines/zako/zako-lamq14"),
            "--model-dir", str(ROOT / DEFAULT_MODEL_BY_TRACK["lamq14"]),
            "--dflash", dflash_path,
            "--max-seq", str(max_seq),
            "--serve-stdin",
        ]
        if vram_target_mib is not None:
            cmd.extend(["--vram-target-mib", f"{vram_target_mib:.1f}"])
        return cmd
    return [
        str(ROOT / "engines/zako/zako-core"),
        "--model", str(ROOT / DEFAULT_MODEL_BY_TRACK["core"]),
        "--dflash", dflash_path,
        "--max-seq", str(max_seq),
        "--serve-stdin",
    ]


def build_256k_needle_prompt_ids(tok: PureQwen4Tokenizer, target_tokens: int, needle_depth: float) -> tuple[list[int], int]:
    prefix = tok.encode(
        "<|im_start|>user\nYou are auditing a long system log archive. Read carefully.\n\n",
        add_special_tokens=False,
    )
    needle_ids = tok.encode(NEEDLE_TEXT, add_special_tokens=False)
    suffix = tok.encode(
        "\nBased on the audit logs above, what is the exact secret deployment verification code "
        "for Project Kestrel-9? Output ONLY the verification code with no extra commentary."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        add_special_tokens=False,
    )
    block_ids = [tok.encode(b, add_special_tokens=False) for b in HAYSTACK_BLOCKS]

    filler_budget = max(1024, target_tokens - len(prefix) - len(needle_ids) - len(suffix))
    before_target = int(filler_budget * max(0.05, min(0.95, needle_depth)))
    after_target = filler_budget - before_target

    before_ids: list[int] = []
    idx = 0
    while len(before_ids) < before_target:
        before_ids.extend(block_ids[idx % len(block_ids)])
        idx += 1
    before_ids = before_ids[:before_target]

    after_ids: list[int] = []
    while len(after_ids) < after_target:
        after_ids.extend(block_ids[idx % len(block_ids)])
        idx += 1
    after_ids = after_ids[:after_target]

    needle_pos = len(prefix) + len(before_ids)
    full_ids = prefix + before_ids + needle_ids + after_ids + suffix
    return full_ids, needle_pos


def build_32k_gen_prompt_ids(tok: PureQwen4Tokenizer) -> list[int]:
    prompt = (
        "Write an exhaustive, deeply detailed systems engineering manual for building a "
        "high-throughput GPU inference engine from scratch in CUDA C++ and Python. "
        "Organize it into numbered chapters (Chapter 1 through Chapter 200), each with "
        "concrete algorithms, memory layouts, kernel pseudocode, and performance equations. "
        "Continue writing seamlessly without summarizing or stopping early."
    )
    s = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return tok.encode(s, add_special_tokens=False)


def parse_done_metrics(done_line: str) -> dict:
    out = {"raw": done_line}
    for part in done_line.split()[1:]:
        if "=" in part:
            k, v = part.split("=", 1)
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def run_serve_request(
    proc: subprocess.Popen,
    mode: str,
    max_new: int,
    stops_csv: str,
    prompt_ids: list[int],
    extra_kv: str = "temp=0.0",
    quartile_size: int = 0,
) -> dict:
    prompt_csv = ",".join(str(x) for x in prompt_ids)
    req = f"GEN {mode} {max_new} {stops_csv} {prompt_csv} {extra_kv}\n"
    t_send = time.monotonic()
    proc.stdin.write(req)
    proc.stdin.flush()

    tokens: list[int] = []
    t_first: float | None = None
    quartile_marks: dict[int, float] = {}
    q_boundaries = [quartile_size * i for i in (1, 2, 3, 4)] if quartile_size > 0 else []
    next_q_idx = 0
    done_line = ""

    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("Engine process terminated unexpectedly (EOF on stdout)")
        s = line.strip()
        if not s:
            continue
        if s.startswith("T "):
            now = time.monotonic()
            if t_first is None:
                t_first = now
            chunk = [int(x) for x in s[2:].replace(",", " ").split() if x]
            tokens.extend(chunk)
            while next_q_idx < len(q_boundaries) and len(tokens) >= q_boundaries[next_q_idx]:
                quartile_marks[q_boundaries[next_q_idx]] = now
                next_q_idx += 1
        elif s.startswith("DONE "):
            done_line = s
            break
        elif s.startswith("ERR "):
            raise RuntimeError(f"Engine returned error: {s}")

    t_end = time.monotonic()
    metrics = parse_done_metrics(done_line)
    ttft_s = (t_first - t_send) if t_first is not None else (t_end - t_send)
    decode_wall_s = (t_end - t_first) if t_first is not None else 0.0
    decode_tps_wall = ((len(tokens) - 1) / decode_wall_s) if (len(tokens) > 1 and decode_wall_s > 0) else 0.0

    quartiles = {}
    if quartile_size > 0 and t_first is not None:
        prev_t = t_first
        prev_n = 1
        labels = ["0-8K", "8K-16K", "16K-24K", "24K-32K"]
        for i, bnd in enumerate(q_boundaries):
            lbl = labels[i] if i < len(labels) else f"q{i+1}"
            if bnd in quartile_marks:
                dt = max(1e-6, quartile_marks[bnd] - prev_t)
                dn = bnd - prev_n
                quartiles[lbl] = {
                    "tokens": dn,
                    "elapsed_s": round(dt, 3),
                    "decode_tps": round(dn / dt, 2),
                }
                prev_t = quartile_marks[bnd]
                prev_n = bnd

    return {
        "tokens": tokens,
        "gen_len": len(tokens),
        "ttft_s": round(ttft_s, 4),
        "total_wall_s": round(t_end - t_send, 4),
        "decode_wall_s": round(decode_wall_s, 4),
        "decode_tps_wall": round(decode_tps_wall, 2),
        "engine_done": metrics,
        "quartiles": quartiles,
    }


def main():
    ap = argparse.ArgumentParser(description="True 256K Context & 32K Generation Validator for zako")
    ap.add_argument("--track", choices=["core", "lamq14"], default="lamq14")
    ap.add_argument("--dflash", default=None, help="Override DFlash2 drafter .q4iq path")
    ap.add_argument("--mode", choices=["hybrid", "dflash2", "nospec", "lookup"], default="hybrid")
    ap.add_argument("--max-seq", type=int, default=262144)
    ap.add_argument("--max-ctx", type=int, default=250000, help="Target prompt token count for 256K needle test")
    ap.add_argument("--max-gen", type=int, default=32768, help="Target generation token count for 32K decode test")
    ap.add_argument("--needle-depth", type=float, default=0.62, help="Relative depth (0..1) to plant needle")
    ap.add_argument("--vram-target-mib", type=float, default=None, help="Optional --vram-target-mib override")
    ap.add_argument("--vram-cap-mib", type=float, default=11412.0)
    ap.add_argument("--ram-cap-mib", type=float, default=10000.0)
    ap.add_argument("--skip-needle", action="store_true")
    ap.add_argument("--skip-gen32k", action="store_true")
    ap.add_argument("--out", default="/tmp/bench_256k_full.json")
    args = ap.parse_args()

    dflash_path = resolve_dflash_path(args.track, cli_dflash=args.dflash)
    tok_path = TOK_PATH_BY_TRACK[args.track]
    if not tok_path.exists():
        raise FileNotFoundError(f"Tokenizer not found: {tok_path}")
    tok = PureQwen4Tokenizer(tok_path)
    vocab_size = max(tok.id_to_tok.keys()) + 1
    smi_bin = find_nvidia_smi()

    cmd = build_engine_cmd(args.track, args.max_seq, dflash_path, args.vram_target_mib)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "12"
    if smi_bin and "/usr/lib/wsl/lib" not in env.get("PATH", ""):
        env["PATH"] = f"/usr/lib/wsl/lib:{env.get('PATH', '')}"

    print(f"[bench_256k_full] Launching: {' '.join(cmd)}", flush=True)
    t_boot0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )

    stderr_lines: list[str] = []

    def _drain_stderr():
        assert proc.stderr is not None
        for ln in proc.stderr:
            stderr_lines.append(ln.rstrip("\n"))
            print(f"  [engine] {ln}", end="", flush=True)

    t_err = threading.Thread(target=_drain_stderr, daemon=True)
    t_err.start()

    ready = proc.stdout.readline().strip()
    if ready != "READY":
        proc.kill()
        raise RuntimeError(f"Engine failed to reach READY (got {ready!r})")
    boot_s = round(time.monotonic() - t_boot0, 2)
    print(f"[bench_256k_full] Engine READY in {boot_s}s (pid={proc.pid})", flush=True)

    mon = ResourceMonitor(proc.pid, smi_bin, interval_s=0.5)
    mon.start()

    results = {
        "track": args.track,
        "mode": args.mode,
        "dflash": dflash_path,
        "max_seq": args.max_seq,
        "boot_s": boot_s,
        "caps": {
            "ram_cap_mib": args.ram_cap_mib,
            "vram_cap_mib": args.vram_cap_mib,
        },
        "needle_256k": None,
        "gen_32k": None,
        "all_passed": True,
    }

    try:
        # 1. True ~250K-256K Context Needle Test
        if not args.skip_needle:
            mon.reset_peaks()
            prompt_ids, needle_pos = build_256k_needle_prompt_ids(tok, args.max_ctx, args.needle_depth)
            print(
                f"\n[1/2] Running True 256K Needle Test: prompt_len={len(prompt_ids)} "
                f"(needle at token {needle_pos}, depth={needle_pos/len(prompt_ids):.2%}), max_new=64...",
                flush=True,
            )
            res = run_serve_request(
                proc,
                mode=args.mode,
                max_new=64,
                stops_csv="151645,248046,248044",
                prompt_ids=prompt_ids,
                extra_kv="temp=0.0",
            )
            mon.sample_once()
            decoded = tok.decode(res["tokens"])
            exact_match = NEEDLE_CODE in decoded
            peak_ram = round(mon.peak_ram_mib(), 1)
            peak_vram = round(mon.peak_vram_mib, 1)
            ram_ok = (peak_ram > 0) and (peak_ram <= args.ram_cap_mib)
            vram_ok = (peak_vram > 0) and (peak_vram <= args.vram_cap_mib)
            pf_tps = res["engine_done"].get("prefill_tps", round(len(prompt_ids) / max(1e-6, res["ttft_s"]), 2))
            dec_tps = res["engine_done"].get("decode_tps", res["decode_tps_wall"])
            avg_acc = res["engine_done"].get("avg_acc", None)
            passed = exact_match and ram_ok and vram_ok

            results["needle_256k"] = {
                "passed": passed,
                "prompt_len": len(prompt_ids),
                "needle_pos": needle_pos,
                "needle_depth": round(needle_pos / len(prompt_ids), 4),
                "expected_needle": NEEDLE_CODE,
                "exact_match": exact_match,
                "output_text": decoded.strip(),
                "gen_len": res["gen_len"],
                "ttft_s": res["ttft_s"],
                "prefill_tps": round(float(pf_tps), 2),
                "decode_tps": round(float(dec_tps), 2),
                "decode_tps_wall": res["decode_tps_wall"],
                "avg_acc": avg_acc,
                "peak_ram_mib": peak_ram,
                "peak_vram_mib": peak_vram,
                "ram_cap_pass": ram_ok,
                "vram_cap_pass": vram_ok,
                "engine_done": res["engine_done"],
            }
            if not passed:
                results["all_passed"] = False
            print(
                f"  -> Needle PASS={passed} | exact_match={exact_match} | output={decoded.strip()!r} | "
                f"prefill_tps={pf_tps} | ttft={res['ttft_s']}s | decode_tps={dec_tps} | "
                f"peak_RAM={peak_ram} MiB | peak_VRAM={peak_vram} MiB",
                flush=True,
            )

        # 2. True 32K Generation Sustained Decode Test
        if not args.skip_gen32k:
            mon.reset_peaks()
            prompt_ids = build_32k_gen_prompt_ids(tok)
            q_size = args.max_gen // 4
            print(
                f"\n[2/2] Running True 32K Generation Test: prompt_len={len(prompt_ids)}, "
                f"max_new={args.max_gen} (stops_csv='-' / ignore-eos), quartile={q_size}...",
                flush=True,
            )
            res = run_serve_request(
                proc,
                mode=args.mode,
                max_new=args.max_gen,
                stops_csv="-",
                prompt_ids=prompt_ids,
                extra_kv="temp=0.0",
                quartile_size=q_size,
            )
            mon.sample_once()
            toks = res["tokens"]
            invalid_ids = [t for t in toks if (t < 0 or t >= vocab_size)]
            full_len_ok = (len(toks) == args.max_gen)
            # Sample-decode head, mid, tail to verify valid UTF-8 / non-corrupted output
            head_txt = tok.decode(toks[:128])
            mid_txt = tok.decode(toks[len(toks) // 2 : len(toks) // 2 + 128]) if len(toks) > 256 else ""
            tail_txt = tok.decode(toks[-128:]) if len(toks) >= 128 else ""
            # Check stderr for any NaN / inf / CUDA error messages
            err_blob = "\n".join(stderr_lines).lower()
            has_nan_or_err = any(k in err_blob for k in ("nan", "cuda error", "illegal memory", "out of memory"))

            peak_ram = round(mon.peak_ram_mib(), 1)
            peak_vram = round(mon.peak_vram_mib, 1)
            ram_ok = (peak_ram > 0) and (peak_ram <= args.ram_cap_mib)
            vram_ok = (peak_vram > 0) and (peak_vram <= args.vram_cap_mib)
            dec_tps = res["engine_done"].get("decode_tps", res["decode_tps_wall"])
            avg_acc = res["engine_done"].get("avg_acc", None)
            passed = full_len_ok and (len(invalid_ids) == 0) and (not has_nan_or_err) and ram_ok and vram_ok

            results["gen_32k"] = {
                "passed": passed,
                "prompt_len": len(prompt_ids),
                "target_gen_len": args.max_gen,
                "actual_gen_len": len(toks),
                "invalid_token_count": len(invalid_ids),
                "has_nan_or_cuda_err": has_nan_or_err,
                "ttft_s": res["ttft_s"],
                "decode_wall_s": res["decode_wall_s"],
                "decode_tps": round(float(dec_tps), 2),
                "decode_tps_wall": res["decode_tps_wall"],
                "avg_acc": avg_acc,
                "quartiles": res["quartiles"],
                "peak_ram_mib": peak_ram,
                "peak_vram_mib": peak_vram,
                "ram_cap_pass": ram_ok,
                "vram_cap_pass": vram_ok,
                "sample_head": head_txt[:240],
                "sample_mid": mid_txt[:240],
                "sample_tail": tail_txt[:240],
                "engine_done": res["engine_done"],
            }
            if not passed:
                results["all_passed"] = False
            print(
                f"  -> Gen32K PASS={passed} | gen_len={len(toks)}/{args.max_gen} | "
                f"decode_tps={dec_tps} (wall={res['decode_tps_wall']}) | avg_acc={avg_acc} | "
                f"quartiles={res['quartiles']} | peak_RAM={peak_ram} MiB | peak_VRAM={peak_vram} MiB",
                flush=True,
            )
    finally:
        mon.stop()
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        t_err.join(timeout=2.0)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[bench_256k_full] Saved report to {out_path} | ALL_PASSED={results['all_passed']}", flush=True)
    if not results["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
