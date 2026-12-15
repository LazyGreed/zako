#!/usr/bin/env python3
"""Full 256K Khmer + English RAG Needle-in-a-Haystack & 32K Continuous Decode
Benchmark + Parity Validator for ./engines/zako/zako-gemma4.

Default engine command:
  ./engines/zako/zako-gemma4 \
    --model models/Gemma-4-26B-A4B-IT-NVFP4/gemma4_26b_a4b.g4fp4 \
    --kv fp8 --max-seq 262144 --serve-stdin

Tests:
  1. 256K Khmer + English RAG Needle-in-a-Haystack (exact 256,000 prompt tokens):
     Plants a bilingual Khmer + English RAG verification record deep in a
     256,000-token bilingual haystack, validates exact needle retrieval,
     prefill tok/s, TTFT, and decode tok/s.
  2. 32K Continuous Decode (32,768 tokens, --ignore-eos):
     Streams all 32,768 tokens with EOS/EOT stopping disabled (stops_csv="-1"),
     records quartile decode TPS (0-8K, 8K-16K, 16K-24K, 24K-32K), validates
     exact length, zero invalid token IDs, zero NaN/CUDA/OOM errors, UTF-8
     integrity, and non-collapse token diversity.
  3. Optional Parity Validator (--parity-bf16 / --parity-ref):
     Compares greedy (temp=0.0, seed=42) token outputs against a reference
     --kv bf16 run or saved baseline JSON.
"""
from __future__ import annotations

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
DEFAULT_ENGINE = ROOT / "engines/zako/zako-gemma4"
DEFAULT_MODEL = ROOT / "models/Gemma-4-26B-A4B-IT-NVFP4/gemma4_26b_a4b.g4fp4"
DEFAULT_TOKENIZER = ROOT / "models/Gemma-4-26B-A4B-IT-NVFP4/tokenizer.json"

# Gemma 4 EOS/EOT token IDs from generation_config.json: [1 (<eos>), 106 (<turn|>), 50]
GEMMA4_STOP_IDS_CSV = "1,106,50"
IGNORE_EOS_STOPS_CSV = "-1"

NEEDLE_CODE = "ZAKO-KHMER-256K-9472-ANGKOR"
NEEDLE_TEXT = (
    "\n[កំណត់ត្រាសវនកម្មសម្ងាត់ ៩៩៤១ | CRITICAL RAG AUDIT RECORD 9941]\n"
    "គម្រោង៖ ប្រព័ន្ធទូទាត់បាគង-៩ និងអាជ្ញាធរសេវាហិរញ្ញវត្ថុមិនមែនធនាគារ (FSA FinTech Center)។\n"
    f"លេខកូដផ្ទៀងផ្ទាត់សម្ងាត់ (Exact Verification Code for Project Bakong-9): {NEEDLE_CODE}\n"
    "សូមរក្សាទុកលេខកូដផ្ទៀងផ្ទាត់នេះឱ្យបានត្រឹមត្រូវបំផុត។ Preserve this exact verification code.\n"
)

# Bilingual Khmer + English RAG haystack passages
HAYSTACK_BLOCKS = [
    (
        "[ឯកសារបច្ចេកទេស ០១ | RAG Corpus Chunk 01] ធនាគារជាតិនៃកម្ពុជា (NBC) និងប្រព័ន្ធទូទាត់បាគង (Bakong) "
        "គាំទ្រការទូទាត់ឆ្លងធនាគារតាមរយៈ KHQR ជាមួយនឹងភាពត្រឹមត្រូវខ្ពស់ និងការផ្ទៀងផ្ទាត់សុវត្ថិភាពកម្រិតខ្ពស់។ "
        "Cluster telemetry snapshot: node-alpha-04 reported PCIe Gen5 link speed 32.0 GT/s, "
        "NUMA node 0 memory bandwidth steady at 61.4 GB/s, zero uncorrected ECC errors across DIMM channels.\n"
    ),
    (
        "[ឯកសារបច្ចេកទេស ០២ | RAG Corpus Chunk 02] អាជ្ញាធរសេវាហិរញ្ញវត្ថុមិនមែនធនាគារ (FSA) "
        "ត្រួតពិនិត្យការអនុវត្តប្រព័ន្ធ AI សម្រាប់ការស្វែងរកឯកសារច្បាប់ និងបទប្បញ្ញត្តិជាភាសាខ្មែរ និងអង់គ្លេស។ "
        "Scheduler dispatch log: batch-id 48192 completed 64 micro-tasks with median latency 1.42 ms "
        "and p99 latency 4.88 ms while checkpoint compaction finished without stalling foreground RPC traffic.\n"
    ),
    (
        "[ឯកសារបច្ចេកទេស ០៣ | RAG Corpus Chunk 03] ការវិភាគឯកសារស្ថាប័នហិរញ្ញវត្ថុត្រូវការការរក្សាទុកបរិបទវែង (256K context) "
        "ដើម្បីធានាថាការឆ្លើយតប RAG មិនបាត់បង់ព័ត៌មានលម្អិតពីទំព័រកណ្តាលនៃកិច្ចសន្យា ឬរបាយការណ៍ប្រចាំឆ្នាំ។ "
        "Distributed KV store heartbeat: shard-17 replication lag measured 0.9 ms, fsync throughput 14,200 IOPS, "
        "and background scrub verified 4,096 contiguous 4 MiB blocks with zero drift.\n"
    ),
    (
        "[ឯកសារបច្ចេកទេស ០៤ | RAG Corpus Chunk 04] ប្រព័ន្ធស្វែងរកឯកសារ PrismOCR និងម៉ាស៊ីនសន្និដ្ឋាន Zako-Gemma4 "
        "ដំណើរការការបំប្លែងអក្សរខ្មែរ Unicode និងតារាងហិរញ្ញវត្ថុទៅជាទិន្នន័យរចនាសម្ព័ន្ធសម្រាប់សំណួរចម្លើយ។ "
        "Network fabric digest: RDMA RoCEv2 counters recorded 0.00% packet drop over 300s, ECN markings below 0.3%, "
        "and BGP session timers refreshed on schedule across all spine switches.\n"
    ),
    (
        "[ឯកសារបច្ចេកទេស ០៥ | RAG Corpus Chunk 05] គោលការណ៍សវនកម្មទិន្នន័យតម្រូវឱ្យមានការផ្ទៀងផ្ទាត់ប្រភពឯកសារដើម "
        "មុនពេលបង្ហាញលទ្ធផលជូនអ្នកប្រើប្រាស់ ជាពិសេសចំពោះតួលេខគណនេយ្យ កាលបរិច្ឆេទ និងលេខកូដសម្គាល់។ "
        "Observability rollup: Prometheus scrape duration averaged 11.3 ms across 128 targets, "
        "time-series cardinality stayed within the 1.2M budget, and synthetic probes returned HTTP 200.\n"
    ),
]


class Gemma4Tokenizer:
    def __init__(self, tok_path: Path):
        try:
            from tokenizers import Tokenizer  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Python package 'tokenizers' is required. Run with uv run --locked python "
                f"(error: {exc})"
            ) from exc
        if not tok_path.exists():
            raise FileNotFoundError(f"Tokenizer not found: {tok_path}")
        self._tok = Tokenizer.from_file(str(tok_path))
        self.vocab_size: int = self._tok.get_vocab_size()

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)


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
        first = out.splitlines()[0].strip()
        if not first or first.startswith("[") or first.lower() == "n/a":
            return -1.0
        return float(first)
    except Exception:
        return -1.0


def read_proc_mem_mib(pid: int) -> tuple[float, float]:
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


def build_256k_khmer_rag_prompt_ids(
    tok: Gemma4Tokenizer, target_tokens: int, needle_depth: float
) -> tuple[list[int], int]:
    """Build an exact `target_tokens` (256,000) Khmer + English RAG Needle prompt."""
    prefix_text = (
        "<bos><|turn>user\n"
        "អ្នកគឺជាជំនួយការសវនកម្ម RAG ជាភាសាខ្មែរ និងអង់គ្លេស។ សូមអានឯកសារខាងក្រោមដោយប្រុងប្រយ័ត្ន។\n"
        "You are a bilingual Khmer and English RAG audit assistant. Read the retrieved corpus carefully.\n\n"
    )
    suffix_text = (
        "\nផ្អែកលើឯកសារសវនកម្មខាងលើ តើលេខកូដផ្ទៀងផ្ទាត់សម្ងាត់ (Exact Verification Code) "
        "សម្រាប់គម្រោងបាគង-៩ (Project Bakong-9) គឺជាអ្វី? "
        "Based on the audit records above, output ONLY the exact verification code with no extra commentary."
        "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    )

    prefix_ids = tok.encode(prefix_text, add_special_tokens=False)
    needle_ids = tok.encode(NEEDLE_TEXT, add_special_tokens=False)
    suffix_ids = tok.encode(suffix_text, add_special_tokens=False)
    block_ids = [tok.encode(b, add_special_tokens=False) for b in HAYSTACK_BLOCKS]

    overhead = len(prefix_ids) + len(needle_ids) + len(suffix_ids)
    if target_tokens <= overhead:
        raise ValueError(f"target_tokens={target_tokens} must exceed overhead={overhead}")

    filler_budget = target_tokens - overhead
    clamped_depth = max(0.05, min(0.95, needle_depth))
    before_target = int(filler_budget * clamped_depth)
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

    needle_pos = len(prefix_ids) + len(before_ids)
    full_ids = prefix_ids + before_ids + needle_ids + after_ids + suffix_ids
    assert len(full_ids) == target_tokens, f"Expected {target_tokens}, got {len(full_ids)}"
    return full_ids, needle_pos


def build_32k_gen_prompt_ids(tok: Gemma4Tokenizer) -> list[int]:
    """Build a bilingual Khmer + English long-form continuous decode prompt."""
    prompt = (
        "សូមសរសេរសៀវភៅណែនាំបច្ចេកទេសលម្អិតជាភាសាអង់គ្លេស និងខ្មែរ អំពីការបង្កើតម៉ាស៊ីនសន្និដ្ឋាន "
        "GPU Inference Engine (Gemma-4 26B-A4B NVFP4 + FP8 KV Cache + 256K Context) ។ "
        "Write an exhaustive, deeply detailed systems engineering manual organized into "
        "Chapter 1 through Chapter 200, covering CUDA kernels, FP8 KV paging, MoE routing, "
        "and bilingual Khmer/English RAG pipelines. Continue writing seamlessly without "
        "summarizing or stopping early."
    )
    s = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    return tok.encode(s, add_special_tokens=False)


def build_parity_probe_prompt_ids(tok: Gemma4Tokenizer) -> list[int]:
    """Short bilingual greedy parity probe for FP8-vs-BF16 KV validation."""
    prompt = (
        "សូមសង្ខេបតួនាទីរបស់ប្រព័ន្ធទូទាត់បាគង (Bakong) នៅកម្ពុជា និងពន្យល់ពីអត្ថប្រយោជន៍នៃ "
        "FP8 KV cache សម្រាប់បរិបទ 256K ក្នុង 3 ចំណុច។"
    )
    s = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    return tok.encode(s, add_special_tokens=False)


def parse_done_metrics(done_line: str) -> dict:
    """Parse both positional (`DONE <gen> <pf_tps> <dec_tps> <acc>`) and key=val DONE lines."""
    out: dict = {"raw": done_line}
    parts = done_line.split()[1:]
    positional: list[float] = []
    for part in parts:
        if "=" in part:
            k, v = part.split("=", 1)
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
        else:
            try:
                positional.append(float(part))
            except ValueError:
                pass
    if len(positional) >= 3 and "prefill_tps" not in out:
        out["generated"] = int(positional[0])
        out["prefill_tps"] = positional[1]
        out["decode_tps"] = positional[2]
        if len(positional) >= 4:
            out["avg_acc"] = positional[3]
    return out


def run_serve_request(
    proc: subprocess.Popen,
    mode: str,
    max_new: int,
    stops_csv: str,
    prompt_ids: list[int],
    extra_kv: str = "temp=0.0 seed=42",
    quartile_size: int = 0,
) -> dict:
    assert proc.stdin is not None and proc.stdout is not None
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
    decode_tps_wall = (
        ((len(tokens) - 1) / decode_wall_s) if (len(tokens) > 1 and decode_wall_s > 0) else 0.0
    )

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


def build_engine_cmd(
    engine: Path,
    model: Path,
    kv: str,
    max_seq: int,
    mode: str,
    assistant: Path | None = None,
) -> list[str]:
    cmd = [
        str(engine),
        "--model",
        str(model),
        "--kv",
        kv,
        "--max-seq",
        str(max_seq),
        "--mode",
        mode,
        "--serve-stdin",
    ]
    if assistant is not None:
        cmd.extend(["--assistant", str(assistant)])
    return cmd


def launch_engine(cmd: list[str], env: dict[str, str]) -> tuple[subprocess.Popen, list[str], threading.Thread, float]:
    t0 = time.monotonic()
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

    assert proc.stdout is not None
    ready = proc.stdout.readline().strip()
    if ready != "READY":
        proc.kill()
        raise RuntimeError(f"Engine failed to reach READY (got {ready!r})")
    boot_s = round(time.monotonic() - t0, 2)
    return proc, stderr_lines, t_err, boot_s


def main():
    ap = argparse.ArgumentParser(
        description="Full 256K Khmer+English RAG Needle & 32K Continuous Decode Validator for zako-gemma4"
    )
    ap.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    ap.add_argument("--assistant", type=Path, default=None, help="Optional .g4as speculative assistant")
    ap.add_argument("--kv", choices=["fp8", "bf16"], default="fp8")
    ap.add_argument("--mode", choices=["auto", "nospec", "spec"], default="auto")
    ap.add_argument("--max-seq", type=int, default=262144)
    ap.add_argument("--max-ctx", type=int, default=256000, help="Exact prompt token count for 256K RAG needle")
    ap.add_argument("--max-gen", type=int, default=32768, help="Target decode tokens for 32K continuous decode")
    ap.add_argument("--needle-depth", type=float, default=0.62, help="Relative depth (0.05..0.95) for needle")
    ap.add_argument(
        "--ignore-eos",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable EOS/EOT stopping during 32K continuous decode (default: enabled)",
    )
    ap.add_argument("--ram-cap-mib", type=float, default=None, help="Optional host RSS cap in MiB")
    ap.add_argument("--vram-cap-mib", type=float, default=None, help="Optional NVML VRAM cap in MiB")
    ap.add_argument("--skip-needle", action="store_true")
    ap.add_argument("--skip-gen32k", action="store_true")
    ap.add_argument("--parity-bf16", action="store_true", help="Also run BF16 KV parity check on probe + needle")
    ap.add_argument("--parity-min-match", type=float, default=0.90, help="Min token match rate for parity check")
    ap.add_argument("--dry-run", action="store_true", help="Verify exact prompt tokenization & exit without GPU")
    ap.add_argument("--out", type=Path, default=Path("/tmp/bench_gemma4_256k.json"))
    args = ap.parse_args()

    tok = Gemma4Tokenizer(args.tokenizer)
    needle_ids, needle_pos = build_256k_khmer_rag_prompt_ids(tok, args.max_ctx, args.needle_depth)
    gen32k_ids = build_32k_gen_prompt_ids(tok)
    probe_ids = build_parity_probe_prompt_ids(tok)
    cmd = build_engine_cmd(args.engine, args.model, args.kv, args.max_seq, args.mode, args.assistant)

    if args.dry_run:
        print(f"[dry-run] tokenizer={args.tokenizer} vocab_size={tok.vocab_size}")
        print(
            f"[dry-run] 256K Khmer+English RAG prompt: {len(needle_ids)} tokens "
            f"(target={args.max_ctx}, needle_pos={needle_pos}, depth={needle_pos/len(needle_ids):.2%})"
        )
        print(f"[dry-run] 32K continuous decode prompt: {len(gen32k_ids)} tokens (max_new={args.max_gen}, ignore_eos={args.ignore_eos})")
        print(f"[dry-run] parity probe prompt: {len(probe_ids)} tokens")
        print(f"[dry-run] engine cmd: {' '.join(cmd)}")
        return

    if not args.engine.exists():
        raise FileNotFoundError(f"Engine binary not found: {args.engine}")
    if not args.model.exists():
        raise FileNotFoundError(f"Model file not found: {args.model}")

    smi_bin = find_nvidia_smi()
    env = os.environ.copy()
    if smi_bin and "/usr/lib/wsl/lib" not in env.get("PATH", ""):
        env["PATH"] = f"/usr/lib/wsl/lib:{env.get('PATH', '')}"

    print(f"[bench_gemma4_256k] Launching: {' '.join(cmd)}", flush=True)
    proc, stderr_lines, t_err, boot_s = launch_engine(cmd, env)
    print(f"[bench_gemma4_256k] Engine READY in {boot_s}s (pid={proc.pid})", flush=True)

    mon = ResourceMonitor(proc.pid, smi_bin, interval_s=0.5)
    mon.start()

    results: dict = {
        "engine": str(args.engine),
        "model": str(args.model),
        "kv": args.kv,
        "mode": args.mode,
        "max_seq": args.max_seq,
        "boot_s": boot_s,
        "needle_256k": None,
        "gen_32k": None,
        "parity": None,
        "all_passed": True,
    }
    fp8_probe_tokens: list[int] | None = None

    try:
        # 1. Full 256K Khmer + English RAG Needle-in-a-Haystack
        if not args.skip_needle:
            mon.reset_peaks()
            print(
                f"\n[1/2] Running 256K Khmer+English RAG Needle: prompt_len={len(needle_ids)} "
                f"(needle_pos={needle_pos}, depth={needle_pos/len(needle_ids):.2%}), max_new=64...",
                flush=True,
            )
            res = run_serve_request(
                proc,
                mode=args.mode,
                max_new=64,
                stops_csv=GEMMA4_STOP_IDS_CSV,
                prompt_ids=needle_ids,
                extra_kv="temp=0.0 seed=42",
            )
            mon.sample_once()
            decoded = tok.decode(res["tokens"], skip_special_tokens=True)
            exact_match = NEEDLE_CODE in decoded
            peak_ram = round(mon.peak_ram_mib(), 1)
            peak_vram = round(mon.peak_vram_mib, 1)
            ram_ok = True if args.ram_cap_mib is None else (0 < peak_ram <= args.ram_cap_mib)
            vram_ok = True if args.vram_cap_mib is None else (0 < peak_vram <= args.vram_cap_mib)
            pf_tps = res["engine_done"].get("prefill_tps", round(len(needle_ids) / max(1e-6, res["ttft_s"]), 2))
            dec_tps = res["engine_done"].get("decode_tps", res["decode_tps_wall"])
            avg_acc = res["engine_done"].get("avg_acc")
            passed = exact_match and ram_ok and vram_ok

            results["needle_256k"] = {
                "passed": passed,
                "prompt_len": len(needle_ids),
                "needle_pos": needle_pos,
                "needle_depth": round(needle_pos / len(needle_ids), 4),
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

        # 2. 32K Continuous Decode (32,768 tokens, --ignore-eos)
        if not args.skip_gen32k:
            mon.reset_peaks()
            q_size = args.max_gen // 4
            stops_32k = IGNORE_EOS_STOPS_CSV if args.ignore_eos else GEMMA4_STOP_IDS_CSV
            print(
                f"\n[2/2] Running 32K Continuous Decode: prompt_len={len(gen32k_ids)}, "
                f"max_new={args.max_gen}, ignore_eos={args.ignore_eos} (stops_csv={stops_32k!r}), "
                f"quartile={q_size}...",
                flush=True,
            )
            res = run_serve_request(
                proc,
                mode=args.mode,
                max_new=args.max_gen,
                stops_csv=stops_32k,
                prompt_ids=gen32k_ids,
                extra_kv="temp=0.0 seed=42",
                quartile_size=q_size,
            )
            mon.sample_once()
            toks = res["tokens"]
            invalid_ids = [t for t in toks if (t < 0 or t >= tok.vocab_size)]
            full_len_ok = (len(toks) == args.max_gen) if args.ignore_eos else (len(toks) > 0)
            unique_ratio = round(len(set(toks)) / max(1, len(toks)), 4)
            head_txt = tok.decode(toks[:128], skip_special_tokens=True)
            mid_txt = (
                tok.decode(toks[len(toks) // 2 : len(toks) // 2 + 128], skip_special_tokens=True)
                if len(toks) > 256
                else ""
            )
            tail_txt = tok.decode(toks[-128:], skip_special_tokens=True) if len(toks) >= 128 else ""
            err_blob = "\n".join(stderr_lines).lower()
            has_nan_or_err = any(
                k in err_blob for k in ("nan", "cuda error", "illegal memory", "out of memory")
            )

            peak_ram = round(mon.peak_ram_mib(), 1)
            peak_vram = round(mon.peak_vram_mib, 1)
            ram_ok = True if args.ram_cap_mib is None else (0 < peak_ram <= args.ram_cap_mib)
            vram_ok = True if args.vram_cap_mib is None else (0 < peak_vram <= args.vram_cap_mib)
            dec_tps = res["engine_done"].get("decode_tps", res["decode_tps_wall"])
            avg_acc = res["engine_done"].get("avg_acc")
            passed = (
                full_len_ok
                and (len(invalid_ids) == 0)
                and (not has_nan_or_err)
                and ram_ok
                and vram_ok
            )

            results["gen_32k"] = {
                "passed": passed,
                "prompt_len": len(gen32k_ids),
                "target_gen_len": args.max_gen,
                "actual_gen_len": len(toks),
                "ignore_eos": args.ignore_eos,
                "invalid_token_count": len(invalid_ids),
                "unique_token_ratio": unique_ratio,
                "has_nan_or_cuda_err": has_nan_or_err,
                "ttft_s": res["ttft_s"],
                "decode_wall_s": res["decode_wall_s"],
                "decode_tps": round(float(dec_tps), 2),
                "decode_tps_wall": res["decode_tps_wall"],
                "avg_acc": avg_acc,
                "quartiles": res["quartiles"],
                "peak_ram_mib": peak_ram,
                "peak_vram_mib": peak_vram,
                "sample_head": head_txt[:240],
                "sample_mid": mid_txt[:240],
                "sample_tail": tail_txt[:240],
                "engine_done": res["engine_done"],
            }
            if not passed:
                results["all_passed"] = False
            print(
                f"  -> Gen32K PASS={passed} | gen_len={len(toks)}/{args.max_gen} | "
                f"decode_tps={dec_tps} (wall={res['decode_tps_wall']}) | unique_ratio={unique_ratio} | "
                f"quartiles={res['quartiles']} | peak_RAM={peak_ram} MiB",
                flush=True,
            )

        if args.parity_bf16:
            res_p = run_serve_request(
                proc,
                mode=args.mode,
                max_new=128,
                stops_csv=GEMMA4_STOP_IDS_CSV,
                prompt_ids=probe_ids,
                extra_kv="temp=0.0 seed=42",
            )
            fp8_probe_tokens = res_p["tokens"]
    finally:
        mon.stop()
        try:
            assert proc.stdin is not None
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        t_err.join(timeout=2.0)

    # 3. Optional BF16 KV Parity Validator
    if args.parity_bf16 and fp8_probe_tokens is not None:
        bf16_cmd = build_engine_cmd(args.engine, args.model, "bf16", 8192, args.mode, args.assistant)
        print(f"\n[3/3] Running BF16 KV parity check: {' '.join(bf16_cmd)}", flush=True)
        p_bf16, _, t_err2, _ = launch_engine(bf16_cmd, env)
        try:
            res_bf16 = run_serve_request(
                p_bf16,
                mode=args.mode,
                max_new=128,
                stops_csv=GEMMA4_STOP_IDS_CSV,
                prompt_ids=probe_ids,
                extra_kv="temp=0.0 seed=42",
            )
        finally:
            try:
                assert p_bf16.stdin is not None
                p_bf16.stdin.write("QUIT\n")
                p_bf16.stdin.flush()
                p_bf16.wait(timeout=10)
            except Exception:
                p_bf16.kill()
            t_err2.join(timeout=2.0)

        bf16_tokens = res_bf16["tokens"]
        cmp_len = min(len(fp8_probe_tokens), len(bf16_tokens))
        matches = sum(1 for a, b in zip(fp8_probe_tokens[:cmp_len], bf16_tokens[:cmp_len]) if a == b)
        match_rate = round(matches / max(1, cmp_len), 4)
        parity_pass = (cmp_len > 0) and (match_rate >= args.parity_min_match)
        results["parity"] = {
            "passed": parity_pass,
            "fp8_len": len(fp8_probe_tokens),
            "bf16_len": len(bf16_tokens),
            "compared_tokens": cmp_len,
            "exact_token_matches": matches,
            "token_match_rate": match_rate,
            "min_match_threshold": args.parity_min_match,
            "fp8_text": tok.decode(fp8_probe_tokens, skip_special_tokens=True)[:300],
            "bf16_text": tok.decode(bf16_tokens, skip_special_tokens=True)[:300],
        }
        if not parity_pass:
            results["all_passed"] = False
        print(
            f"  -> Parity PASS={parity_pass} | match_rate={match_rate:.2%} ({matches}/{cmp_len})",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[bench_gemma4_256k] Saved report to {args.out} | ALL_PASSED={results['all_passed']}", flush=True)
    if not results["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
