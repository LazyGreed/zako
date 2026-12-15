#!/usr/bin/env python3
"""APX v0.1.1 Phase 0/1 unified microbenchmark & 0-DIFF parity harness.

Compares CPU full-vocab Top-K D2H (ZAKO_GEMMA4_TOPK_CPU=1) vs GPU 2-stage
Top-64 reduction (default) on zako-gemma4, measuring prefill TPS, decode TPS,
wall latency, speculative acceptance rate, GPU power (J/token), and exact
token-for-token 0-DIFF parity.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import threading
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DONE_RE = re.compile(
    r"DONE\s+n=(\d+)\s+pf=([0-9.]+)\s+tok/s\s+dec=([0-9.]+)\s+tok/s\s+acc=([0-9.]+)\s+avg_accept=([0-9.]+)"
)


class PowerSampler:
    """Best-effort NVML/nvidia-smi GPU power sampler in watts."""

    def __init__(self, interval_sec: float = 0.2) -> None:
        self.interval_sec = interval_sec
        self.samples_w: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL,
                    timeout=1.5,
                    text=True,
                ).strip()
                first = out.splitlines()[0].strip() if out else ""
                val = float(first)
                if val > 0.0:
                    self.samples_w.append(val)
            except Exception:
                pass
            self._stop.wait(self.interval_sec)

    def __enter__(self) -> "PowerSampler":
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    @property
    def avg_watts(self) -> float | None:
        return (sum(self.samples_w) / len(self.samples_w)) if self.samples_w else None


def resolve_default_paths() -> tuple[pathlib.Path, pathlib.Path, pathlib.Path | None]:
    binary = REPO_ROOT / "engines" / "zako" / "zako-gemma4"
    model = REPO_ROOT / "models" / "Gemma-4-26B-A4B-IT-NVFP4" / "gemma4_26b_a4b.g4fp4"
    asst = REPO_ROOT / "models" / "Gemma-4-26B-A4B-IT-Assistant" / "gemma4_assistant.g4as"
    return binary, model, (asst if asst.exists() else None)


def parse_tokens(stdout: str) -> list[int]:
    toks: list[int] = []
    for part in stdout.replace("\n", ",").split(","):
        s = part.strip()
        if s and (s.isdigit() or (s.startswith("-") and s[1:].isdigit())):
            toks.append(int(s))
    return toks


def run_once(
    cmd: list[str],
    env_override: dict[str, str],
    label: str,
) -> dict[str, Any]:
    env = os.environ.copy()
    env.update(env_override)
    t0 = time.perf_counter()
    with PowerSampler() as ps:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"[{label}] exited with code {proc.returncode}:\n{proc.stderr[-1000:]}"
        )
    m = DONE_RE.search(proc.stderr)
    if not m:
        raise RuntimeError(f"[{label}] DONE stats not found in stderr:\n{proc.stderr[-1000:]}")
    n_tok = int(m.group(1))
    pf_tps = float(m.group(2))
    dec_tps = float(m.group(3))
    acc = float(m.group(4))
    avg_accept = float(m.group(5))
    tokens = parse_tokens(proc.stdout)
    avg_w = ps.avg_watts
    j_per_tok = (avg_w / dec_tps) if (avg_w is not None and dec_tps > 0.0) else None
    return {
        "label": label,
        "generated": n_tok,
        "pf_tps": pf_tps,
        "dec_tps": dec_tps,
        "acc": acc,
        "avg_accept": avg_accept,
        "wall_s": round(wall_s, 3),
        "avg_watts": round(avg_w, 2) if avg_w is not None else None,
        "j_per_tok": round(j_per_tok, 4) if j_per_tok is not None else None,
        "tokens": tokens,
    }


def main() -> int:
    def_bin, def_model, def_asst = resolve_default_paths()
    ap = argparse.ArgumentParser(description="APX v0.1.1 Phase 0/1 benchmark & parity harness")
    ap.add_argument("--binary", type=pathlib.Path, default=def_bin)
    ap.add_argument("--model", type=pathlib.Path, default=def_model)
    ap.add_argument("--assistant", type=pathlib.Path, default=def_asst)
    ap.add_argument("--mode", default="auto", choices=["auto", "spec", "nospec"])
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--prompt-ids",
        default="2,105,2364,107,3852,1997,236764,4581,563,506,12573,236881,106,107,105,4368,107",
        help="Comma-separated Gemma-4 prompt token IDs",
    )
    ap.add_argument("--json-out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    if not args.binary.exists():
        print(f"ERROR: binary not found: {args.binary}", file=sys.stderr)
        return 2
    if not args.model.exists():
        print(f"ERROR: model not found: {args.model}", file=sys.stderr)
        return 2

    cmd = [
        str(args.binary),
        "--model", str(args.model),
        "--mode", args.mode,
        "--max-seq", str(args.max_seq),
        "--max-new", str(args.max_new),
        "--temp", str(args.temp),
        "--top-p", str(args.top_p),
        "--top-k", str(args.top_k),
        "--min-p", str(args.min_p),
        "--seed", str(args.seed),
        "--prompt-ids", args.prompt_ids,
    ]
    if args.assistant is not None and args.assistant.exists() and args.mode != "nospec":
        cmd.extend(["--assistant", str(args.assistant)])

    cpu = run_once(cmd, {"ZAKO_GEMMA4_TOPK_CPU": "1"}, "cpu_topk_d2h")
    gpu = run_once(cmd, {"ZAKO_GEMMA4_TOPK_CPU": "0"}, "gpu_topk64_apx")

    n_cmp = min(len(cpu["tokens"]), len(gpu["tokens"]))
    diffs = sum(1 for i in range(n_cmp) if cpu["tokens"][i] != gpu["tokens"][i])
    diffs += abs(len(cpu["tokens"]) - len(gpu["tokens"]))
    gain_pct = ((gpu["dec_tps"] - cpu["dec_tps"]) / cpu["dec_tps"] * 100.0) if cpu["dec_tps"] > 0 else 0.0

    summary = {
        "mode": args.mode,
        "sampling": {
            "temp": args.temp,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": args.min_p,
            "seed": args.seed,
        },
        "cpu_topk_d2h": {k: v for k, v in cpu.items() if k != "tokens"},
        "gpu_topk64_apx": {k: v for k, v in gpu.items() if k != "tokens"},
        "parity_checked": n_cmp,
        "parity_diffs": diffs,
        "decode_gain_pct": round(gain_pct, 2),
    }

    print(json.dumps(summary, indent=2))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return 0 if diffs == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
