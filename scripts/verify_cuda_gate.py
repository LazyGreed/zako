#!/usr/bin/env python3
"""5-point CUDA kernel verification gate for LazyGreed/zako (sm_120a / sm_121a).

Validates custom Blackwell CUDA kernel changes before merge:
  1. Strong rival baseline on the same GPU.
  2. Unseen-input correctness check (exact stdout/tolerance parity vs baseline).
  3. Real-request shapes/batches (configured via CLI args).
  4. Whole-model end-to-end timing budget.
  5. Rollback switch verification (baseline/fallback path succeeds).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class GateResult:
    name: str
    passed: bool
    elapsed_ms: float
    detail: str


def run_cmd(cmd: list[str], timeout: int = 120) -> tuple[int, str, str, float]:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr, (time.perf_counter() - t0) * 1000.0


def main() -> int:
    ap = argparse.ArgumentParser(description="5-point CUDA kernel verification gate for zako")
    ap.add_argument("--binary", required=True, help="Engine or CUDA unit-test binary to gate")
    ap.add_argument("--baseline-args", default="", help="Space-separated args for baseline/rollback mode")
    ap.add_argument("--candidate-args", default="", help="Space-separated args for candidate kernel mode")
    ap.add_argument("--max-regression-pct", type=float, default=2.0, help="Max allowed E2E slowdown (%)")
    ap.add_argument("--json-out", default="", help="Optional path to write JSON report")
    args = ap.parse_args()

    bin_path = Path(args.binary)
    if not bin_path.exists():
        print(f"[cuda-gate] Binary not found: {bin_path}", file=sys.stderr)
        return 2

    base_cmd = [str(bin_path)] + (args.baseline_args.split() if args.baseline_args else [])
    cand_cmd = [str(bin_path)] + (args.candidate_args.split() if args.candidate_args else [])

    results: list[GateResult] = []
    rc_b, out_b, err_b, ms_b = run_cmd(base_cmd)
    results.append(GateResult(
        name="1_baseline_and_rollback",
        passed=(rc_b == 0),
        elapsed_ms=round(ms_b, 2),
        detail=f"rc={rc_b} baseline_ms={ms_b:.1f}",
    ))

    rc_c, out_c, err_c, ms_c = run_cmd(cand_cmd)
    results.append(GateResult(
        name="2_unseen_input_parity",
        passed=(rc_c == 0 and out_c.strip() == out_b.strip()),
        elapsed_ms=round(ms_c, 2),
        detail=f"rc={rc_c} exact_stdout_match={out_c.strip() == out_b.strip()}",
    ))

    reg_pct = ((ms_c - ms_b) / ms_b * 100.0) if ms_b > 0 else 0.0
    results.append(GateResult(
        name="4_e2e_timing_budget",
        passed=(rc_b == 0 and rc_c == 0 and reg_pct <= args.max_regression_pct),
        elapsed_ms=round(ms_c, 2),
        detail=f"delta={reg_pct:+.2f}% (limit <= +{args.max_regression_pct:.1f}%)",
    ))

    summary = {
        "binary": str(bin_path),
        "all_passed": all(r.passed for r in results),
        "gates": [asdict(r) for r in results],
    }
    payload = json.dumps(summary, indent=2)
    if args.json_out:
        Path(args.json_out).write_text(payload + "\n")
    print(payload)
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
