#!/usr/bin/env python3
"""SEAMS-style paired-rollout concurrency & prefix-sharing benchmark for Zako.

Inspired by SEAMS (arXiv:2612.44407), where an evolver runs 5-10 concurrent
multi-turn coding rollouts comparing a baseline harness (H_base) against a
candidate harness (H_cand) on identical task batches with shared system/tool
prefixes.

Measures:
- Paired correctness (isolated Python subprocess assertions per turn)
- Prefix-cache hit rate (cached_tokens / prompt_tokens) under concurrent slots
- TTFT mean / p50 / p95 latency
- Aggregate system decode throughput (tok/s) and mean per-stream decode TPS
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _shared_harness_contract() -> str:
    """~1.8K-token shared harness specification prefix reused across all paired rollouts."""
    rules = [
        "You are an autonomous Python coding executor operating inside a deterministic SEAMS evaluation harness.",
        "Runtime Contract:",
        "- Output ONLY a single ```python code block per turn with zero prose outside the fence.",
        "- Every function must match the exact signature, edge-case exception types, and return types requested.",
        "- Do not import third-party packages; use only Python 3.11+ stdlib.",
        "",
        "Atomic Component Registry (read-only harness reference):",
    ]
    components = [
        ("prompt.role", "System role and strict output-formatting contract"),
        ("prompt.recovery", "Failure-recovery checklist for edge cases and boundary validation"),
        ("tool.shell.schema", "Input schema for isolated command execution"),
        ("tool.shell.exec", "Subprocess execution wrapper with deterministic env and timeout"),
        ("tool.edit.leaf", "Localized atomic edit interface with fingerprint verification"),
        ("middleware.verify", "Post-turn assertion runner and rollback guard"),
        ("middleware.budget", "Token and turn budget enforcer"),
        ("memory.policy", "Cross-turn invariant retention and state-summary policy"),
    ]
    for cid, desc in components:
        rules.append(f"- `{cid}`: {desc}")
    rules.append("")
    rules.append("Standard Reference Patterns (read-only):")
    for i in range(18):
        rules.append(
            f"# pattern_{i:02d}: validate inputs upfront, preserve immutability on error, "
            f"avoid floating-point drift using Decimal/int cents where specified, "
            f"and return deterministic sorted keys for dictionary/list outputs (rule_id=SEAMS-{1000+i})."
        )
    return "\n".join(rules)


@dataclass(frozen=True)
class TaskTurn:
    prompt: str
    test_code: str


@dataclass(frozen=True)
class PairedTask:
    task_id: str
    turns: tuple[TaskTurn, ...]


TASKS: list[PairedTask] = [
    PairedTask(
        task_id="T1_ring_buffer",
        turns=(
            TaskTurn(
                prompt=(
                    "Implement `class RingBuffer` initialized with `capacity: int` (raise `ValueError` if `capacity <= 0`). "
                    "Support `push(item)` (overwrites oldest when full), `to_list() -> list` (oldest to newest), and `__len__`."
                ),
                test_code=(
                    "rb = RingBuffer(3)\n"
                    "for x in [1, 2, 3, 4]: rb.push(x)\n"
                    "assert len(rb) == 3 and rb.to_list() == [2, 3, 4]\n"
                ),
            ),
            TaskTurn(
                prompt=(
                    "Add `pop_oldest()` to `RingBuffer` (raising `IndexError` if empty) and `peek_latest()` "
                    "(raising `IndexError` if empty). Output the full updated `RingBuffer` class."
                ),
                test_code=(
                    "rb = RingBuffer(2)\n"
                    "rb.push('a'); rb.push('b'); rb.push('c')\n"
                    "assert rb.peek_latest() == 'c' and rb.pop_oldest() == 'b' and rb.to_list() == ['c']\n"
                ),
            ),
            TaskTurn(
                prompt=(
                    "Add `stats(rb: RingBuffer) -> dict` returning `{'len': len(rb), 'items': rb.to_list(), 'latest': rb.peek_latest() if len(rb) else None}`."
                ),
                test_code=(
                    "rb = RingBuffer(2)\n"
                    "assert stats(rb) == {'len': 0, 'items': [], 'latest': None}\n"
                    "rb.push(9); assert stats(rb) == {'len': 1, 'items': [9], 'latest': 9}\n"
                ),
            ),
            TaskTurn(
                prompt=(
                    "Write `merge_buffers(a: RingBuffer, b: RingBuffer, cap: int) -> RingBuffer` pushing all items from `a.to_list()` then `b.to_list()` into a new `RingBuffer(cap)`."
                ),
                test_code=(
                    "a, b = RingBuffer(3), RingBuffer(3)\n"
                    "a.push(1); a.push(2); b.push(3); b.push(4)\n"
                    "m = merge_buffers(a, b, 3)\n"
                    "assert m.to_list() == [2, 3, 4]\n"
                ),
            ),
        ),
    ),
    PairedTask(
        task_id="T2_semver_sort",
        turns=(
            TaskTurn(
                prompt=(
                    "Implement `parse_semver(s: str) -> tuple[int, int, int]` parsing `'MAJOR.MINOR.PATCH'` "
                    "(optional leading `'v'`), raising `ValueError` on invalid format or negative numbers."
                ),
                test_code=(
                    "assert parse_semver('v1.2.10') == (1, 2, 10)\n"
                    "assert parse_semver('0.3.4') == (0, 3, 4)\n"
                ),
            ),
            TaskTurn(
                prompt=(
                    "Implement `sort_versions(versions: list[str]) -> list[str]` returning versions sorted ascending by `parse_semver`."
                ),
                test_code=(
                    "assert sort_versions(['v1.10.0', 'v1.2.0', '0.9.9']) == ['0.9.9', 'v1.2.0', 'v1.10.0']\n"
                ),
            ),
            TaskTurn(
                prompt=(
                    "Implement `is_compatible(current: str, minimum: str) -> bool` returning True iff `parse_semver(current)[0] == parse_semver(minimum)[0]` and `parse_semver(current) >= parse_semver(minimum)`."
                ),
                test_code=(
                    "assert is_compatible('1.5.0', '1.2.3') is True\n"
                    "assert is_compatible('2.0.0', '1.2.3') is False\n"
                    "assert is_compatible('1.1.9', '1.2.0') is False\n"
                ),
            ),
            TaskTurn(
                prompt=(
                    "Implement `latest_compatible(versions: list[str], minimum: str) -> str | None` returning the highest version compatible with `minimum`, or `None`."
                ),
                test_code=(
                    "assert latest_compatible(['1.1.0', '1.4.2', '1.10.1', '2.0.0'], '1.2.0') == '1.10.1'\n"
                    "assert latest_compatible(['2.0.0'], '1.0.0') is None\n"
                ),
            ),
        ),
    ),
    PairedTask(
        task_id="T3_interval_merge",
        turns=(
            TaskTurn(
                prompt=(
                    "Implement `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
                    "merging overlapping or touching `[start, end]` intervals (where `next_start <= cur_end`), returning sorted merged tuples."
                ),
                test_code=(
                    "assert merge_intervals([(5, 7), (1, 3), (3, 5), (10, 12)]) == [(1, 7), (10, 12)]\n"
                    "assert merge_intervals([]) == []\n"
                ),
            ),
            TaskTurn(
                prompt=(
                    "Implement `covered_length(intervals: list[tuple[int, int]]) -> int` returning the total covered length after merging."
                ),
                test_code=(
                    "assert covered_length([(1, 4), (2, 6), (8, 10)]) == 7\n"
                ),
            ),
            TaskTurn(
                prompt=(
                    "Implement `find_gaps(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` returning all uncovered `(end_i, start_{i+1})` gaps between merged intervals."
                ),
                test_code=(
                    "assert find_gaps([(1, 3), (5, 7), (6, 9), (12, 15)]) == [(3, 5), (9, 12)]\n"
                ),
            ),
            TaskTurn(
                prompt=(
                    "Implement `largest_gap(intervals: list[tuple[int, int]]) -> tuple[int, int] | None` returning the widest gap (tie-break by earliest start) or `None`."
                ),
                test_code=(
                    "assert largest_gap([(1, 3), (5, 7), (10, 12)]) == (7, 10)\n"
                    "assert largest_gap([(1, 5)]) is None\n"
                ),
            ),
        ),
    ),
    PairedTask(
        task_id="T4_lru_kv",
        turns=(
            TaskTurn(
                prompt=(
                    "Implement `class MiniLRU` using `collections.OrderedDict` with `capacity: int` (raise `ValueError` if `<= 0`), "
                    "`get(key) -> Any | None` (marks recently used), and `put(key, val)` (evicts least-recently-used on overflow)."
                ),
                test_code=(
                    "c = MiniLRU(2)\n"
                    "c.put('a', 1); c.put('b', 2); assert c.get('a') == 1\n"
                    "c.put('c', 3); assert c.get('b') is None and c.get('c') == 3\n"
                ),
            ),
            TaskTurn(
                prompt=(
                    "Add `keys_mru() -> list` returning keys from most-recently-used to least-recently-used. Output the full updated `MiniLRU` class."
                ),
                test_code=(
                    "c = MiniLRU(3); c.put('x', 1); c.put('y', 2); c.get('x')\n"
                    "assert c.keys_mru() == ['x', 'y']\n"
                ),
            ),
            TaskTurn(
                prompt=(
                    "Implement `cache_hit_rate(ops: list[tuple[str, str, int | None]], cap: int) -> float` "
                    "simulating `('put', k, v)` and `('get', k, None)` on `MiniLRU(cap)` and returning `hits / total_gets` (or `0.0` if no gets)."
                ),
                test_code=(
                    "ops = [('put','a',1), ('put','b',2), ('get','a',None), ('put','c',3), ('get','b',None)]\n"
                    "assert abs(cache_hit_rate(ops, 2) - 0.5) < 1e-9\n"
                ),
            ),
            TaskTurn(
                prompt=(
                    "Implement `warm_cache(items: list[tuple[str, Any]], cap: int) -> MiniLRU` creating a `MiniLRU(cap)` populated in order."
                ),
                test_code=(
                    "c = warm_cache([('k1', 1), ('k2', 2), ('k3', 3)], 2)\n"
                    "assert c.keys_mru() == ['k3', 'k2']\n"
                ),
            ),
        ),
    ),
]


def extract_code(text: str) -> str:
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return "\n\n".join(x.strip() for x in m if x.strip()) if m else text.strip()


def run_test(module_src: str, test_src: str) -> tuple[bool, str]:
    header = "from __future__ import annotations\nfrom collections import OrderedDict\nfrom typing import Any\n\n"
    script = header + module_src + "\n\n# --- TEST ---\n" + test_src
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=10.0,
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONHASHSEED": "0"},
        )
    except subprocess.TimeoutExpired:
        return False, "timeout"
    if proc.returncode == 0:
        return True, ""
    return False, (proc.stderr or proc.stdout or "").strip()[-240:]


def stream_call(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    timeout_s: float,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_t: float | None = None
    content: list[str] = []
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or ""
                if (c or r) and first_t is None:
                    first_t = time.perf_counter()
                if c:
                    content.append(c)
    t1 = time.perf_counter()
    ttft_ms = ((first_t - t0) * 1000.0) if first_t is not None else ((t1 - t0) * 1000.0)
    decode_s = max(t1 - (first_t or t0), 1e-6)
    ptok = int(usage.get("prompt_tokens") or 0)
    ctok = int(usage.get("completion_tokens") or 0)
    cached = int(
        usage.get("cached_tokens")
        or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        or 0
    )
    return {
        "content": "".join(content),
        "prompt_tokens": ptok,
        "cached_tokens": cached,
        "completion_tokens": ctok,
        "ttft_ms": round(ttft_ms, 1),
        "decode_tps": round(ctok / decode_s, 2) if ctok > 0 else 0.0,
        "wall_s": round(t1 - t0, 3),
    }


def run_rollout(
    base_url: str,
    api_key: str,
    model: str,
    task: PairedTask,
    variant: str,
    shared_sys: str,
    max_tokens: int,
    timeout_s: float,
) -> dict[str, Any]:
    sys_prompt = shared_sys
    if variant == "cand":
        sys_prompt += (
            "\n\n[SEAMS Candidate Patch - prompt.recovery]\n"
            "- Double-check boundary conditions (empty inputs, capacity <= 0, touching intervals, tie-breaking) before emitting code.\n"
            "- When extending a class, include all previously defined methods cleanly."
        )
    messages = [{"role": "system", "content": sys_prompt}]
    acc_code: list[str] = []
    turns_out: list[dict[str, Any]] = []
    for idx, turn in enumerate(task.turns, 1):
        messages.append({"role": "user", "content": turn.prompt})
        try:
            r = stream_call(base_url, api_key, model, messages, max_tokens, timeout_s)
            code = extract_code(r["content"])
            ok, err = run_test("\n\n".join(acc_code + [code]), turn.test_code)
            if ok:
                acc_code.append(code)
            messages.append({"role": "assistant", "content": r["content"] or "```python\npass\n```"})
            turns_out.append({
                "turn": idx,
                "passed": ok,
                "error": err,
                "prompt_tokens": r["prompt_tokens"],
                "cached_tokens": r["cached_tokens"],
                "completion_tokens": r["completion_tokens"],
                "ttft_ms": r["ttft_ms"],
                "decode_tps": r["decode_tps"],
            })
        except Exception as exc:
            turns_out.append({
                "turn": idx,
                "passed": False,
                "error": f"request_error: {exc}",
                "prompt_tokens": 0,
                "cached_tokens": 0,
                "completion_tokens": 0,
                "ttft_ms": 0.0,
                "decode_tps": 0.0,
            })
            messages.append({"role": "assistant", "content": "```python\npass\n```"})
    return {"task_id": task.task_id, "variant": variant, "turns": turns_out}


def bench_model(
    base_url: str,
    api_key: str,
    model: str,
    concurrency: int,
    max_tokens: int,
    timeout_s: float,
) -> dict[str, Any]:
    shared_sys = _shared_harness_contract()
    # Warm-up 1 short call to ensure model is loaded and system prefix is seeded
    _ = stream_call(
        base_url,
        api_key,
        model,
        [{"role": "system", "content": shared_sys}, {"role": "user", "content": "Output ```python\nOK = True\n```"}],
        32,
        timeout_s,
    )
    jobs = [(t, v) for t in TASKS for v in ("base", "cand")]
    t0 = time.perf_counter()
    rollouts: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [
            ex.submit(run_rollout, base_url, api_key, model, t, v, shared_sys, max_tokens, timeout_s)
            for t, v in jobs
        ]
        for fut in concurrent.futures.as_completed(futs):
            rollouts.append(fut.result())
    wall_s = time.perf_counter() - t0

    all_turns = [tr for ro in rollouts for tr in ro["turns"]]
    base_turns = [tr for ro in rollouts if ro["variant"] == "base" for tr in ro["turns"]]
    cand_turns = [tr for ro in rollouts if ro["variant"] == "cand" for tr in ro["turns"]]
    ttfts = sorted(tr["ttft_ms"] for tr in all_turns if tr["ttft_ms"] > 0)
    tps_vals = [tr["decode_tps"] for tr in all_turns if tr["decode_tps"] > 0]
    tot_ptok = sum(tr["prompt_tokens"] for tr in all_turns)
    tot_cached = sum(tr["cached_tokens"] for tr in all_turns)
    tot_ctok = sum(tr["completion_tokens"] for tr in all_turns)
    req_errors = sum(1 for tr in all_turns if tr["error"].startswith("request_error:"))

    p95_idx = min(len(ttfts) - 1, int(0.95 * len(ttfts))) if ttfts else 0
    base_pass = sum(1 for tr in base_turns if tr["passed"])
    cand_pass = sum(1 for tr in cand_turns if tr["passed"])
    cache_hit_pct = round(100.0 * tot_cached / tot_ptok, 1) if tot_ptok > 0 else 0.0
    agg_tps = round(tot_ctok / max(wall_s, 1e-6), 2)

    return {
        "model": model,
        "concurrency": concurrency,
        "rollouts": len(rollouts),
        "turns_total": len(all_turns),
        "base_passed": base_pass,
        "base_total": len(base_turns),
        "cand_passed": cand_pass,
        "cand_total": len(cand_turns),
        "paired_delta_pp": round(100.0 * (cand_pass / len(cand_turns) - base_pass / len(base_turns)), 2),
        "request_errors": req_errors,
        "prompt_tokens_total": tot_ptok,
        "cached_tokens_total": tot_cached,
        "prefix_cache_hit_pct": cache_hit_pct,
        "completion_tokens_total": tot_ctok,
        "ttft_mean_ms": round(statistics.mean(ttfts), 1) if ttfts else 0.0,
        "ttft_p50_ms": round(statistics.median(ttfts), 1) if ttfts else 0.0,
        "ttft_p95_ms": round(ttfts[p95_idx], 1) if ttfts else 0.0,
        "stream_decode_tps_mean": round(statistics.mean(tps_vals), 2) if tps_vals else 0.0,
        "aggregate_decode_tps": agg_tps,
        "wall_s": round(wall_s, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="SEAMS paired-rollout concurrency benchmark for Zako")
    ap.add_argument("--base-url", default="http://127.0.0.1:8990")
    ap.add_argument("--api-key", default=os.environ.get("ZAKO_API_KEY", ""))
    ap.add_argument("--models", default="gemma-4-26b-a4b-it,qwen4-35b-a3b,muse-glimmer-1.5")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--timeout-s", type=float, default=180.0)
    ap.add_argument("--output-json", default="docs/seams_paired_sm121.json")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.dry_run:
        print(f"DRY-RUN OK: {len(TASKS)} paired tasks x 2 variants = {len(TASKS)*2} concurrent rollouts ({sum(len(t.turns) for t in TASKS)*2} turns/model), shared prefix ~{len(_shared_harness_contract())//4} tokens, models={models}")
        return 0

    if not args.api_key:
        print("ERROR: --api-key or ZAKO_API_KEY required", file=sys.stderr)
        return 2

    results = []
    for m in models:
        print(f"\n=== SEAMS Paired Concurrency ({args.concurrency}x): {m} ===", flush=True)
        r = bench_model(args.base_url, args.api_key, m, args.concurrency, args.max_tokens, args.timeout_s)
        results.append(r)
        print(
            f"[{m}] base={r['base_passed']}/{r['base_total']} cand={r['cand_passed']}/{r['cand_total']} "
            f"delta={r['paired_delta_pp']:+.1f}pp cache_hit={r['prefix_cache_hit_pct']}% "
            f"ttft(p50/p95)={r['ttft_p50_ms']}/{r['ttft_p95_ms']}ms "
            f"agg_tps={r['aggregate_decode_tps']} stream_tps={r['stream_decode_tps_mean']} "
            f"err={r['request_errors']} wall={r['wall_s']}s",
            flush=True,
        )

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"suite": "seams_paired_concurrency_v1", "concurrency": args.concurrency, "results": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved JSON: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
