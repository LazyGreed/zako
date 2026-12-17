#!/usr/bin/env python3
"""P2 Empirical Verification Matrix for zako-core (sm_86 RTX 3050 / sm_120a RTX 5070 Ti).
Independently benchmarks NOSPEC, DFLASH2-only, LOOKUP-only, and HYBRID modes
across both GREEDY (T=0) and SAMPLED (T=0.7, top_p=0.8, top_k=20, pres=1.5)
on 5 representative non-repetitive workloads:
  1. novel_code   (Rust lock-free SPSC ring buffer)
  2. code_edit    (Python async LRU cache refactor)
  3. tool_call    (Structured JSON tool call)
  4. reasoning    (Graph shortest path + path counting)
  5. long_needle  (Long-context retrieval)
Measures TTFT, prefill/decode/e2e TPS, p50/p95 token latency, avg_accept,
task accuracy, peak VRAM/RSS, and process I/O read MB. Saves raw JSON.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engines" / "zako" / "tools"))
from zako_serving import native as srv


class PureQwen4Tokenizer:
    """Zero-dependency pure-Python ByteLevel BPE tokenizer reading HuggingFace tokenizer.json."""

    def __init__(self, tok_json_path: Path):
        data = json.loads(tok_json_path.read_text(encoding="utf-8"))
        self.vocab = dict(data["model"]["vocab"])
        self.added = {}
        for at in data.get("added_tokens", []):
            self.vocab[at["content"]] = at["id"]
            self.added[at["content"]] = at["id"]
        self.id_to_tok = {v: k for k, v in self.vocab.items()}
        self.merges = {}
        for rank, m in enumerate(data["model"]["merges"]):
            if isinstance(m, str):
                a, b = m.split(" ", 1)
            else:
                a, b = m[0], m[1]
            self.merges[(a, b)] = rank
        self.b2u = self._bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self._bpe_cache = {}
        # Split on special tokens first, then GPT-2/Qwen-style pretokenization
        specials = sorted(self.added.keys(), key=len, reverse=True)
        self._spec_re = re.compile("(" + "|".join(re.escape(s) for s in specials) + ")") if specials else None
        self._pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+""")

    @staticmethod
    def _bytes_to_unicode():
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        return {b: chr(c) for b, c in zip(bs, cs)}

    def _bpe(self, token: str):
        if token in self._bpe_cache:
            return self._bpe_cache[token]
        word = list(token)
        while len(word) > 1:
            best_pair = None
            best_rank = 10**18
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self.merges.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
        self._bpe_cache[token] = word
        return word

    def encode(self, text: str, add_special_tokens: bool = False):
        ids = []
        parts = self._spec_re.split(text) if self._spec_re else [text]
        for part in parts:
            if not part:
                continue
            if part in self.added:
                ids.append(self.added[part])
                continue
            for m in self._pat.findall(part):
                enc = "".join(self.b2u[b] for b in m.encode("utf-8"))
                for piece in self._bpe(enc):
                    tid = self.vocab.get(piece)
                    if tid is not None:
                        ids.append(tid)
        return ids

    def decode(self, ids, skip_special_tokens: bool = True):
        special_ids = set(self.added.values()) if skip_special_tokens else set()
        out_bytes = bytearray()
        for tid in ids:
            if tid in special_ids:
                continue
            tok = self.id_to_tok.get(tid, "")
            if tok in self.added:
                out_bytes.extend(tok.encode("utf-8"))
            else:
                for ch in tok:
                    b = self.u2b.get(ch)
                    if b is not None:
                        out_bytes.append(b)
        return out_bytes.decode("utf-8", errors="replace")


WORKLOADS = {
    "novel_code": (
        "Implement a lock-free single-producer single-consumer (SPSC) bounded ring buffer in Rust "
        "using std::sync::atomic (AtomicUsize, align(64) padding), MaybeUninit<T>, try_push, try_pop, "
        "and a compact unit test. Be concise."
    ),
    "code_edit": (
        "Refactor this Python AsyncCache to add an asyncio.Lock for concurrent eviction safety and "
        "return the evicted key from put():\n```python\nimport asyncio, time\nclass AsyncCache:\n"
        "    def __init__(self, cap=128):\n        self.cap = cap\n        self.data = {}\n        self.ts = {}\n"
        "    async def get(self, k):\n        if k in self.data:\n            self.ts[k] = time.time()\n"
        "            return self.data[k]\n        return None\n"
        "    async def put(self, k, v):\n        if len(self.data) >= self.cap:\n"
        "            oldest = min(self.ts, key=self.ts.get)\n            del self.data[oldest]\n            del self.ts[oldest]\n"
        "        self.data[k] = v\n        self.ts[k] = time.time()\n```"
    ),
    "tool_call": (
        "You have a tool `get_weather(city: str, unit: str)`. Respond ONLY with a valid JSON object "
        '{"tool": "get_weather", "arguments": {"city": ..., "unit": ...}} to check Tokyo weather in celsius.'
    ),
    "reasoning": (
        "Directed weighted graph: 0->1(4), 0->2(2), 1->3(5), 2->1(1), 2->3(8), 2->4(10), 3->4(2), 3->5(6), 4->5(3). "
        "Compute the shortest path length from 0 to 5 and list the exact node sequence. Be concise."
    ),
    "long_needle": (
        "Background logs:\n"
        + "\n".join(f"[2026-12-01 10:{i//60:02d}:{i%60:02d}] worker-{i%8} heartbeat ok latency_ms={12 + (i*7)%31}" for i in range(180))
        + "\n[2026-12-01 10:03:01] SECURITY_AUDIT_CODE=ZAKO-86-DELTA-4091 status=VERIFIED\n"
        + "\n".join(f"[2026-12-01 10:{(i+185)//60:02d}:{(i+185)%60:02d}] worker-{i%8} heartbeat ok latency_ms={11 + (i*5)%29}" for i in range(180))
        + "\nQuestion: What is the exact SECURITY_AUDIT_CODE in the logs above? Reply with the code only."
    ),
    "bug_fix": (
        "Find and fix the two bugs (off-by-one and memory/handle leak) in this C++ helper, and return the fixed function:\n"
        "```cpp\nint sum_file_bytes(const char* path, int max_n) {\n"
        "    FILE* f = fopen(path, \"rb\");\n"
        "    if (!f) return -1;\n"
        "    unsigned char* buf = new unsigned char[max_n];\n"
        "    size_t n = fread(buf, 1, max_n, f);\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i <= n; ++i) total += buf[i];\n"
        "    return total;\n}\n```"
    ),
    "multi_tool_json": (
        "Return ONLY a compact JSON array of two tool calls to (1) read `config.toml` and (2) run `cargo test --lib`:\n"
        'Schema: [{"tool": "read_file", "args": {"path": "..."}}, {"tool": "run_cmd", "args": {"cmd": "..."}}]'
    ),
    "sql_analytics": (
        "Write a PostgreSQL query using a CTE and window function over `orders(id, customer_id, created_at, amount_cents)` "
        "to return each customer's rolling 7-day spend and rank per day for the last 30 days. Be concise."
    ),
    "synthetic_lookup_ceiling": (
        "Return the exact Python snippet below verbatim, changing ONLY `timeout_s = 30` to `timeout_s = 60`:\n"
        "```python\nclass ServerConfig:\n    host: str = '127.0.0.1'\n    port: int = 8989\n"
        "    workers: int = 4\n    timeout_s: int = 30\n    enable_metrics: bool = False\n"
        "    max_conns: int = 1024\n    keepalive_s: int = 15\n```"
    ),
}

WORKLOAD_CATEGORIES = {
    "novel_code": "practical",
    "code_edit": "practical",
    "tool_call": "practical",
    "reasoning": "practical",
    "long_needle": "practical",
    "bug_fix": "practical",
    "multi_tool_json": "practical",
    "sql_analytics": "practical",
    "synthetic_lookup_ceiling": "synthetic_ceiling",
}


def read_proc_io_mb(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/io") as f:
            for line in f:
                if line.startswith("read_bytes:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return -1.0


def read_proc_rss_mb(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return -1.0


def query_gpu_vram_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return float(out.splitlines()[0])
    except Exception:
        return -1.0


def format_prompt(tok, text: str) -> list:
    s = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return tok.encode(s, add_special_tokens=False)


DEFAULT_DFLASH_BY_TRACK = {
    "core": "models/Cyber-Q4_K_M/dflash2_q4.q4iq",
    "lamq14": "models/DFlash2/dflash2_q4.q4iq",
}


def resolve_dflash_path(track: str, cli_dflash=None, env=None) -> str:
    """Resolve DFlash2 drafter path with precedence: --dflash CLI > DFLASH env > track default."""
    if cli_dflash is not None and str(cli_dflash).strip():
        return str(cli_dflash).strip()
    env_map = os.environ if env is None else env
    env_val = env_map.get("DFLASH", "")
    if env_val and str(env_val).strip():
        return str(env_val).strip()
    if track not in DEFAULT_DFLASH_BY_TRACK:
        raise ValueError(f"Unsupported track: {track}")
    return DEFAULT_DFLASH_BY_TRACK[track]


def build_bench_engine_cmd(track: str, max_seq: int, cli_dflash=None, env=None) -> list:
    """Build zako-core / zako-lamq14 command line for bench_p2_matrix."""
    dflash_path = resolve_dflash_path(track, cli_dflash=cli_dflash, env=env)
    if track == "lamq14":
        return [
            "./engines/zako/zako-lamq14",
            "--model", "models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB",
            "--dflash", dflash_path,
            "--max-seq", str(max_seq),
            "--serve-stdin",
        ]
    return [
        "./engines/zako/zako-core",
        "--model", "models/Cyber-Q4_K_M/cyber_q4km.q4iq",
        "--ple-gguf", "models/Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf",
        "--lamq-meta", "models/LookAtMyQuant-5.3-13.5GB/lamq_meta.bin",
        "--lamq-experts", "models/LookAtMyQuant-5.3-13.5GB/lamq_experts.bin",
        "--dflash", dflash_path,
        "--kv", "int4",
        "--max-seq", str(max_seq),
        "--serve-stdin",
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=["256k", "16k"], default="256k",
                    help="Context window profile (default: 256k -> 262144; 16k -> 16384)")
    ap.add_argument("--max-seq", type=int, default=None,
                    help="Override context window length (defaults to profile: 262144 for 256k, 16384 for 16k)")
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--modes", default="nospec,dflash2,lookup,hybrid")
    ap.add_argument("--track", choices=["core", "lamq14"], default="core")
    ap.add_argument("--dflash", default=None, help="Override DFlash2 drafter .q4iq path (default: $DFLASH or track default)")
    ap.add_argument("--workloads", default="novel_code,code_edit,tool_call,reasoning,long_needle,bug_fix,multi_tool_json,sql_analytics,synthetic_lookup_ceiling")
    ap.add_argument("--regimes", default="greedy,sampled")
    ap.add_argument("--out", default="docs/p2_sm86_results.json")
    ap.add_argument("--dry-run-tok", action="store_true")
    args = ap.parse_args()
    if args.max_seq is None:
        args.max_seq = 262144 if args.profile == "256k" else 16384

    tok = PureQwen4Tokenizer(Path("models/LookAtMyQuant-5.3-13.5GB/tokenizer.json"))
    if args.dry_run_tok:
        for k, v in WORKLOADS.items():
            ids = format_prompt(tok, v)
            dec = tok.decode(ids, skip_special_tokens=False)
            assert v in dec, f"Roundtrip failed for {k}"
            print(f"[TOK OK] {k:11s}: {len(ids)} tokens")
        return

    dflash_path = resolve_dflash_path(args.track, cli_dflash=args.dflash)
    cmd = build_bench_engine_cmd(args.track, args.max_seq, cli_dflash=args.dflash)
    # Disable prefix cache during independent mode/workload benchmarking so each run is apples-to-apples
    os.environ["ZAKO_PREFIX_CACHE"] = "0"
    worker = srv.EngineWorker(cmd, default_mode="hybrid", startup_timeout_s=180.0, request_timeout_s=300.0)
    pid = worker.proc.pid
    stop_ids = [248046, 248044]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    w_names = [w.strip() for w in args.workloads.split(",") if w.strip()]
    all_regimes = {
        "greedy": {"temperature": 0.0},
        "sampled": {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "presence_penalty": 1.5, "seed": 42},
    }
    regimes = [(r.strip(), all_regimes[r.strip()]) for r in args.regimes.split(",") if r.strip()]

    results = []
    try:
        warm_ids = format_prompt(tok, "Say ok.")
        list(worker.stream_tokens(warm_ids, 4, stop_ids, mode="hybrid", sampling={"temperature": 0.0}))

        for regime_name, sp in regimes:
            for mode in modes:
                for wname in w_names:
                    pids = format_prompt(tok, WORKLOADS[wname])
                    io0 = read_proc_io_mb(pid)
                    t0 = time.perf_counter()
                    first_t = None
                    step_lat_ms = []
                    prev_t = t0
                    gen_ids = []
                    stats = {}
                    for ev, payload in worker.stream_tokens(pids, args.max_new, stop_ids, mode=mode, sampling=sp):
                        now = time.perf_counter()
                        if ev == "tokens":
                            if first_t is None:
                                first_t = now - t0
                            else:
                                step_lat_ms.append((now - prev_t) * 1000.0 / max(1, len(payload)))
                            prev_t = now
                            gen_ids.extend(payload)
                        elif ev == "done":
                            stats = payload
                    total_s = time.perf_counter() - t0
                    io1 = read_proc_io_mb(pid)
                    rss_mb = read_proc_rss_mb(pid)
                    vram_mb = query_gpu_vram_mb()
                    text = tok.decode(gen_ids, skip_special_tokens=True)
                    p50 = statistics.median(step_lat_ms) if step_lat_ms else 0.0
                    p95 = sorted(step_lat_ms)[int(0.95 * (len(step_lat_ms) - 1))] if step_lat_ms else 0.0
                    e2e_tps = len(gen_ids) / max(1e-6, total_s)
                    passed = True
                    if wname == "long_needle":
                        passed = "ZAKO-86-DELTA-4091" in text
                    elif wname == "tool_call":
                        passed = ("get_weather" in text and "Tokyo" in text)
                    elif wname == "reasoning":
                        passed = ("13" in text or "14" in text)  # 0->2(2)->1(3)->3(8)->4(10)->5(13)!
                        passed = ("13" in text)
                    rec = {
                        "regime": regime_name,
                        "mode": mode,
                        "workload": wname,
                        "category": WORKLOAD_CATEGORIES.get(wname, "practical"),
                        "prompt_tokens": len(pids),
                        "completion_tokens": len(gen_ids),
                        "ttft_s": round(first_t or total_s, 3),
                        "prefill_tps": round(stats.get("prefill_tps", 0.0), 1),
                        "decode_tps": round(stats.get("decode_tps", 0.0), 1),
                        "e2e_tps": round(e2e_tps, 1),
                        "avg_accept": round(stats.get("avg_accept", 1.0), 3),
                        "p50_ms_tok": round(p50, 2),
                        "p95_ms_tok": round(p95, 2),
                        "io_read_mb": round(max(0.0, io1 - io0), 1),
                        "peak_rss_mb": round(rss_mb, 1),
                        "vram_mb": round(vram_mb, 1),
                        "task_ok": passed,
                        "sample_preview": text[:160],
                    }
                    results.append(rec)
                    print(
                        f"[{regime_name:7s}][{mode:7s}][{wname:11s}] "
                        f"tok={rec['completion_tokens']:3d} dec={rec['decode_tps']:5.1f} e2e={rec['e2e_tps']:5.1f} "
                        f"acc={rec['avg_accept']:.2f} ttft={rec['ttft_s']:.2f}s io={rec['io_read_mb']:.0f}MB "
                        f"rss={rec['peak_rss_mb']:.0f}MB vram={rec['vram_mb']:.0f}MB ok={passed}",
                        flush=True,
                    )
    finally:
        worker.stop()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        # Separate practical vs synthetic ceiling aggregates
        summary = {}
        for cat in ("practical", "synthetic_ceiling"):
            cat_rows = [r for r in results if r.get("category") == cat]
            if not cat_rows:
                continue
            by_rm = {}
            for r in cat_rows:
                k = f"{r['regime']}/{r['mode']}"
                by_rm.setdefault(k, []).append(r["decode_tps"])
            summary[cat] = {k: round(statistics.mean(v), 2) for k, v in sorted(by_rm.items())}
        json.dump({"track": args.track, "dflash": dflash_path, "max_seq": args.max_seq, "max_new": args.max_new, "summary_mean_decode_tps": summary, "results": results}, f, indent=2)
    print(f"Saved {len(results)} rows to {out_path}", flush=True)


if __name__ == "__main__":
    main()
