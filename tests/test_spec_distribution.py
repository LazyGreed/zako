#!/usr/bin/env python3
"""Shared statistical speculative-sampling distribution-equivalence test for Zako.

Verifies on both zako-core (sm_86) and zako-lamq14 (sm_120a) that speculative
decoding (dflash2, hybrid) preserves the exact target-model output distribution
under non-greedy sampling (temperature > 0, top_p, top_k), rather than merely
checking seed sensitivity.

Tests:
  1. Greedy exact parity: dflash2 == nospec and hybrid == nospec (0/32 diffs).
  2. Two-sample permutation tests (TVD + Pearson chi-squared, B=2000) comparing
     independent i.i.d. draws of dflash2 and hybrid against nospec at:
       - Step 0 (prefill + sampler)
       - Step 1 (first speculative verify/rejection step)
       - Pooled steps 1..K-1 (speculative trajectory marginals)
  3. Non-greedy diversity check (rejects silent greedy fallback or collapsed support).
"""
import argparse
import collections
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engines" / "zako" / "tools"))
from zako_serving import native as srv


# Open-ended high-entropy prompt (Qwen4 chat template IDs)
DEFAULT_PROMPT_IDS = [
    248045, 846, 198, 7734, 264, 12654, 709, 310, 9637, 264, 1103, 13,
    248046, 198, 248045, 74455, 198, 248068, 198, 198, 248069, 198, 198,
]
STOP_IDS = [248046, 248044]


DEFAULT_DFLASH_BY_TRACK = {
    "core": str(ROOT / "models/Cyber-Q4_K_M/dflash2_q4.q4iq"),
    "lamq14": str(ROOT / "models/DFlash2/dflash2_q4.q4iq"),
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


def default_engine_cmd(track: str, cli_dflash=None, env=None) -> list[str]:
    dflash_path = resolve_dflash_path(track, cli_dflash=cli_dflash, env=env)
    if track == "lamq14":
        return [
            str(ROOT / "engines/zako/zako-lamq14"),
            "--model", str(ROOT / "models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB"),
            "--dflash", dflash_path,
            "--max-seq", "4096",
            "--serve-stdin",
        ]
    return [
        str(ROOT / "engines/zako/zako-core"),
        "--model", str(ROOT / "models/Cyber-Q4_K_M/cyber_q4km.q4iq"),
        "--ple-gguf", str(ROOT / "models/Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"),
        "--lamq-meta", str(ROOT / "models/LookAtMyQuant-5.3-13.5GB/lamq_meta.bin"),
        "--lamq-experts", str(ROOT / "models/LookAtMyQuant-5.3-13.5GB/lamq_experts.bin"),
        "--dflash", dflash_path,
        "--kv", "int4",
        "--max-seq", "4096",
        "--serve-stdin",
    ]


def tvd_from_counts(c1: dict, n1: int, c2: dict, n2: int) -> float:
    keys = set(c1.keys()) | set(c2.keys())
    return 0.5 * sum(abs(c1.get(k, 0) / n1 - c2.get(k, 0) / n2) for k in keys)


def chi2_from_counts(c1: dict, n1: int, c2: dict, n2: int) -> float:
    keys = set(c1.keys()) | set(c2.keys())
    tot = n1 + n2
    stat = 0.0
    for k in keys:
        a = c1.get(k, 0)
        b = c2.get(k, 0)
        ab = a + b
        if ab == 0:
            continue
        e1 = ab * (n1 / tot)
        e2 = ab * (n2 / tot)
        stat += (a - e1) ** 2 / e1 + (b - e2) ** 2 / e2
    return stat


def permutation_test(sample_a: list[int], sample_b: list[int], n_perm: int = 2000, seed: int = 12345) -> dict:
    n1, n2 = len(sample_a), len(sample_b)
    c1 = collections.Counter(sample_a)
    c2 = collections.Counter(sample_b)
    obs_tvd = tvd_from_counts(c1, n1, c2, n2)
    obs_chi2 = chi2_from_counts(c1, n1, c2, n2)

    pooled = list(sample_a) + list(sample_b)
    rng = random.Random(seed)
    ge_tvd = 0
    ge_chi2 = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        p1 = collections.Counter(pooled[:n1])
        p2 = collections.Counter(pooled[n1:])
        if tvd_from_counts(p1, n1, p2, n2) >= obs_tvd - 1e-12:
            ge_tvd += 1
        if chi2_from_counts(p1, n1, p2, n2) >= obs_chi2 - 1e-12:
            ge_chi2 += 1

    return {
        "n_a": n1,
        "n_b": n2,
        "tvd": round(obs_tvd, 5),
        "chi2": round(obs_chi2, 4),
        "p_tvd": round((ge_tvd + 1) / (n_perm + 1), 4),
        "p_chi2": round((ge_chi2 + 1) / (n_perm + 1), 4),
        "top5_a": c1.most_common(5),
        "top5_b": c2.most_common(5),
    }


def draw_one(worker: srv.EngineWorker, prompt_ids: list[int], max_new: int, mode: str, sampling: dict) -> list[int]:
    toks = []
    for ev, pay in worker.stream_tokens(prompt_ids, max_new, STOP_IDS, mode=mode, sampling=sampling):
        if ev == "tokens":
            toks.extend(pay)
    return toks


def main():
    ap = argparse.ArgumentParser(description="Statistical speculative-sampling distribution equivalence test")
    ap.add_argument("--track", choices=["core", "lamq14"], default="core")
    ap.add_argument("--dflash", default=None, help="Override DFlash2 drafter .q4iq path (default: $DFLASH or track default)")
    ap.add_argument("--draws", type=int, default=64, help="Independent draws per mode")
    ap.add_argument("--max-new", type=int, default=8, help="Tokens per sampled draw")
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--alpha", type=float, default=0.01, help="Permutation test significance threshold")
    ap.add_argument("--modes", nargs="+", default=["nospec", "dflash2", "hybrid"])
    ap.add_argument("--out", type=str, default="", help="Optional JSON output path")
    args = ap.parse_args()

    dflash_path = resolve_dflash_path(args.track, cli_dflash=args.dflash)
    cmd = default_engine_cmd(args.track, cli_dflash=args.dflash)
    print(f"[CONFIG] track={args.track} dflash={dflash_path} draws={args.draws} max_new={args.max_new}", flush=True)
    # Build a natural >=64-token prompt using the tokenizer (falls back to DEFAULT_PROMPT_IDS)
    tok_path = ROOT / "models/LookAtMyQuant-5.3-13.5GB/tokenizer.json"
    if not tok_path.exists():
        tok_path = ROOT / "models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB/tokenizer.json"
    if tok_path.exists():
        sys.path.insert(0, str(ROOT / "scripts"))
        from bench_p2_matrix import PureQwen4Tokenizer
        tok = PureQwen4Tokenizer(tok_path)
        prompt_text = (
            "<|im_start|>system\n"
            "You are a concise, precise systems programming assistant specializing in Rust, C++, "
            "CUDA kernels, lock-free concurrency, memory allocators, storage engines, and low-latency "
            "performance engineering for resource-constrained GPU workstations.<|im_end|>\n"
            "<|im_start|>user\n"
            "Name three interesting data structures for concurrent systems and briefly explain "
            "one key trade-off for each.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
    else:
        prompt_ids = list(DEFAULT_PROMPT_IDS)

    os.environ["ZAKO_PREFIX_CACHE"] = "1"
    t_start = time.perf_counter()
    worker = srv.EngineWorker(cmd, default_mode="nospec", startup_timeout_s=180.0)
    report = {
        "track": args.track,
        "dflash": dflash_path,
        "draws": args.draws,
        "max_new": args.max_new,
        "sampling": {"temperature": args.temp, "top_p": args.top_p, "top_k": args.top_k},
        "alpha": args.alpha,
        "greedy_parity": {},
        "diversity": {},
        "equivalence": {},
    }
    failures = []

    try:
        # 1. Greedy parity check (32 tokens on canonical DEFAULT_PROMPT_IDS)
        greedy_ref = draw_one(worker, DEFAULT_PROMPT_IDS, 32, "nospec", {"temperature": 0.0})
        report["greedy_parity"]["nospec_len"] = len(greedy_ref)
        for m in args.modes:
            if m == "nospec":
                continue
            g = draw_one(worker, DEFAULT_PROMPT_IDS, 32, m, {"temperature": 0.0})
            diffs = sum(1 for a, b in zip(greedy_ref, g) if a != b) + abs(len(greedy_ref) - len(g))
            report["greedy_parity"][m] = {"diffs": diffs, "len": len(g)}
            if diffs != 0:
                failures.append(f"Greedy parity failed for {m}: {diffs}/32 diffs")
            print(f"[GREEDY] {m} vs nospec: diffs={diffs}/{len(greedy_ref)}", flush=True)
        # Greedy reference on sampled prompt for non-greedy divergence check
        greedy_sampled_prompt = draw_one(worker, prompt_ids, args.max_new, "nospec", {"temperature": 0.0})

        # 2. Independent sampled draws per mode (disjoint seed ranges -> true i.i.d. two-sample test)
        draws_by_mode = {}
        seed_base = {"nospec": 10000, "dflash2": 20000, "hybrid": 30000, "lookup": 40000}
        for m in args.modes:
            t0 = time.perf_counter()
            seqs = []
            base = seed_base.get(m, 50000)
            for i in range(args.draws):
                samp = {
                    "temperature": args.temp,
                    "top_p": args.top_p,
                    "top_k": args.top_k,
                    "seed": base + i,
                }
                seqs.append(draw_one(worker, prompt_ids, args.max_new, m, samp))
            dt = time.perf_counter() - t0
            draws_by_mode[m] = seqs
            uniq = len({tuple(s) for s in seqs})
            diff_from_greedy = sum(1 for s in seqs if s != greedy_sampled_prompt[:len(s)])
            report["diversity"][m] = {
                "unique_seqs": uniq,
                "diff_from_greedy": diff_from_greedy,
                "draws": args.draws,
                "elapsed_s": round(dt, 2),
            }
            print(f"[DRAWS]  {m:8s}: {args.draws} draws x {args.max_new} tok in {dt:.1f}s | unique={uniq}/{args.draws} | non_greedy={diff_from_greedy}/{args.draws}")
            if uniq < max(2, args.draws // 4):
                failures.append(f"Low sequence diversity in {m}: unique={uniq}/{args.draws}")
            if diff_from_greedy < max(2, args.draws // 4):
                failures.append(f"Suspected greedy fallback in {m}: non_greedy={diff_from_greedy}/{args.draws}")

        # 3. Statistical equivalence tests vs nospec
        ref_seqs = draws_by_mode["nospec"]
        ref_s0 = [s[0] for s in ref_seqs if len(s) > 0]
        ref_s1 = [s[1] for s in ref_seqs if len(s) > 1]
        ref_spec_pool = [t for s in ref_seqs for t in s[1:]]

        for m in args.modes:
            if m == "nospec":
                continue
            cand_seqs = draws_by_mode[m]
            c_s0 = [s[0] for s in cand_seqs if len(s) > 0]
            c_s1 = [s[1] for s in cand_seqs if len(s) > 1]
            c_spec_pool = [t for s in cand_seqs for t in s[1:]]

            t_s0 = permutation_test(ref_s0, c_s0, n_perm=2000, seed=101)
            t_s1 = permutation_test(ref_s1, c_s1, n_perm=2000, seed=202)
            t_pool = permutation_test(ref_spec_pool, c_spec_pool, n_perm=2000, seed=303)
            report["equivalence"][m] = {"step0": t_s0, "step1": t_s1, "spec_steps_pool": t_pool}

            print(
                f"[EQUIV]  {m:8s} vs nospec | "
                f"step0: TVD={t_s0['tvd']:.3f} (p={t_s0['p_tvd']:.3f}) chi2_p={t_s0['p_chi2']:.3f} | "
                f"step1: TVD={t_s1['tvd']:.3f} (p={t_s1['p_tvd']:.3f}) chi2_p={t_s1['p_chi2']:.3f} | "
                f"pool[1..]: TVD={t_pool['tvd']:.3f} (p={t_pool['p_tvd']:.3f})"
            )
            if t_s0["p_tvd"] < args.alpha and t_s0["p_chi2"] < args.alpha:
                failures.append(f"{m} step0 distribution diverged from nospec (p_tvd={t_s0['p_tvd']}, p_chi2={t_s0['p_chi2']})")
            if t_s1["p_tvd"] < args.alpha and t_s1["p_chi2"] < args.alpha:
                failures.append(f"{m} step1 (speculative) distribution diverged from nospec (p_tvd={t_s1['p_tvd']}, p_chi2={t_s1['p_chi2']})")
    finally:
        worker.stop()

    report["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    report["passed"] = (len(failures) == 0)
    report["failures"] = failures

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
        print(f"[SAVED]  {args.out}")

    if failures:
        print("[FAIL] Distribution equivalence gate FAILED:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print(f"[PASS] Speculative sampling distribution equivalence verified ({args.track}, {args.draws} draws/mode)!")


if __name__ == "__main__":
    main()
