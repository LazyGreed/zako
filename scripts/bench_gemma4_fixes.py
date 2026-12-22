#!/usr/bin/env python3
"""Verify DGX zako-gemma4 fixes:
1. Default reasoning_effort=off vs explicit reasoning_effort override
2. Prefix cache cold vs warm TTFT speedup on a multi-K static system prompt
3. Concurrent heavy prefills + interactive decode latency under max_slots=6 / chunk=256
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import statistics
import sys
import time
import urllib.error
import urllib.request
from typing import Any


def read_worker_env(env_path: pathlib.Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not env_path.is_file():
        return vals
    for raw in env_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        vals[k.strip()] = v.strip()
    return vals


def post_chat(
    base_url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float = 120.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    t0 = time.perf_counter()
    if payload.get("stream"):
        ttft: float | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        usage: dict[str, Any] = {}
        finish_reason = None
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                obj = json.loads(data_str)
                if obj.get("usage"):
                    usage = obj["usage"]
                for ch in obj.get("choices", []):
                    delta = ch.get("delta") or {}
                    c = delta.get("content")
                    r = delta.get("reasoning_content") or delta.get("reasoning")
                    if (c or r) and ttft is None:
                        ttft = time.perf_counter() - t0
                    if c:
                        content_parts.append(c)
                    if r:
                        reasoning_parts.append(r)
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
        total = time.perf_counter() - t0
        return {
            "total_s": total,
            "ttft_s": ttft if ttft is not None else total,
            "content": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
            "usage": usage,
            "finish_reason": finish_reason,
        }
    else:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        total = time.perf_counter() - t0
        msg = (obj.get("choices") or [{}])[0].get("message") or {}
        return {
            "total_s": total,
            "ttft_s": total,
            "content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "usage": obj.get("usage") or {},
            "finish_reason": (obj.get("choices") or [{}])[0].get("finish_reason"),
        }


def build_static_system_prompt(repeat: int = 220) -> str:
    chunk = (
        "Article 14: All regulated financial technology entities operating in Cambodia must "
        "maintain transparent fee schedules, accurate accounting ledgers, customer identity "
        "verification records, and timely quarterly reporting to the Financial Services Authority. "
    )
    return "You are a concise regulatory assistant. Answer in 1-2 sentences.\n\n" + (chunk * repeat)


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify DGX zako-gemma4 latency, reasoning, prefix cache & concurrency")
    ap.add_argument("--base-url", default="", help="Override base URL (default: worker URL from ~/.config/zako/worker.env)")
    ap.add_argument("--api-key", default=os.environ.get("ZAKO_API_KEY", ""), help="Optional Bearer API key (for zako-fe)")
    ap.add_argument("--model", default="gemma-4-26b-a4b-it")
    ap.add_argument("--concurrency", type=int, default=4, help="Concurrent heavy requests for Test 3")
    args = ap.parse_args()

    env = read_worker_env(pathlib.Path.home() / ".config/zako/worker.env")
    base_url = args.base_url or f"http://{env.get('ZAKO_HOST', '127.0.0.1')}:{env.get('ZAKO_PORT', '8989')}"
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"
    elif env.get("ZAKO_WORKER_SECRET"):
        headers["X-Zako-Worker-Secret"] = env["ZAKO_WORKER_SECRET"]

    print(f"Target: {base_url} | model={args.model}")
    ok_all = True

    # ------------------------------------------------------------------
    # Test 1: Default reasoning_effort=off vs explicit override
    # ------------------------------------------------------------------
    print("\n=== Test 1: Default reasoning_effort=off vs explicit override ===")
    r_default = post_chat(
        base_url,
        headers,
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
            "temperature": 0.0,
            "max_tokens": 128,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    r_override = post_chat(
        base_url,
        headers,
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
            "temperature": 0.0,
            "max_tokens": 256,
            "reasoning_effort": "low",
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    t1_def_ok = len(r_default["reasoning"].strip()) == 0
    t1_ovr_ok = len(r_override["reasoning"].strip()) > 0
    print(
        f"  default  : total={r_default['total_s']:.2f}s ttft={r_default['ttft_s']*1000:.0f}ms "
        f"reasoning_chars={len(r_default['reasoning'])} comp={r_default['usage'].get('completion_tokens')} "
        f"ans={r_default['content'].strip()!r} -> {'PASS' if t1_def_ok else 'FAIL'}"
    )
    print(
        f"  override : total={r_override['total_s']:.2f}s ttft={r_override['ttft_s']*1000:.0f}ms "
        f"reasoning_chars={len(r_override['reasoning'])} comp={r_override['usage'].get('completion_tokens')} "
        f"ans={r_override['content'].strip()!r} -> {'PASS' if t1_ovr_ok else 'FAIL'}"
    )
    ok_all &= t1_def_ok and t1_ovr_ok

    # ------------------------------------------------------------------
    # Test 2: Prefix cache cold vs warm TTFT (~6K-token static system prompt)
    # ------------------------------------------------------------------
    print("\n=== Test 2: Prefix Cache Cold vs Warm (~6K static system prompt) ===")
    sys_prompt = build_static_system_prompt(repeat=220)
    r_cold = post_chat(
        base_url,
        headers,
        {
            "model": args.model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "Which article covers quarterly reporting?"},
            ],
            "temperature": 0.0,
            "max_tokens": 64,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    r_warm = post_chat(
        base_url,
        headers,
        {
            "model": args.model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "Must regulated entities keep customer identity records?"},
            ],
            "temperature": 0.0,
            "max_tokens": 64,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    speedup = r_cold["ttft_s"] / max(1e-4, r_warm["ttft_s"])
    cached_warm = (r_warm["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    t2_ok = speedup >= 2.0 or cached_warm > 1000
    print(
        f"  cold : prompt={r_cold['usage'].get('prompt_tokens')} ttft={r_cold['ttft_s']*1000:.0f}ms "
        f"total={r_cold['total_s']:.2f}s"
    )
    print(
        f"  warm : prompt={r_warm['usage'].get('prompt_tokens')} cached={cached_warm} "
        f"ttft={r_warm['ttft_s']*1000:.0f}ms total={r_warm['total_s']:.2f}s "
        f"ttft_speedup={speedup:.1f}x -> {'PASS' if t2_ok else 'FAIL'}"
    )
    ok_all &= t2_ok

    # ------------------------------------------------------------------
    # Test 3: Concurrent heavy prefills + interactive decode (chunk=256, max_slots=6)
    # ------------------------------------------------------------------
    print(f"\n=== Test 3: Concurrency Stress ({args.concurrency}x uncached ~4K prompts + 1 interactive) ===")
    salt_base = int(time.time())

    def run_heavy(idx: int) -> dict[str, Any]:
        # Unique prefix per worker to force real concurrent prefill
        prompt = f"[bench-{salt_base}-{idx}] " + build_static_system_prompt(repeat=140)
        return post_chat(
            base_url,
            headers,
            {
                "model": args.model,
                "messages": [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": f"Summarize Article 14 in one sentence (item {idx})."},
                ],
                "temperature": 0.0,
                "max_tokens": 96,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )

    def run_interactive() -> dict[str, Any]:
        time.sleep(0.15)
        return post_chat(
            base_url,
            headers,
            {
                "model": args.model,
                "messages": [{"role": "user", "content": "List the 4 seasons in one short sentence."}],
                "temperature": 0.0,
                "max_tokens": 64,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )

    t_wall0 = time.perf_counter()
    errors: list[str] = []
    heavy_results: list[dict[str, Any]] = []
    interactive_res: dict[str, Any] | None = None
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency + 1) as ex:
        heavy_futs = [ex.submit(run_heavy, i) for i in range(args.concurrency)]
        inter_fut = ex.submit(run_interactive)
        for i, f in enumerate(heavy_futs):
            try:
                heavy_results.append(f.result())
            except Exception as exc:
                errors.append(f"heavy[{i}]: {exc}")
        try:
            interactive_res = inter_fut.result()
        except Exception as exc:
            errors.append(f"interactive: {exc}")
    wall_s = time.perf_counter() - t_wall0

    if heavy_results:
        h_totals = [r["total_s"] for r in heavy_results]
        h_ttfts = [r["ttft_s"] for r in heavy_results]
        print(
            f"  heavy ({len(heavy_results)}/{args.concurrency} ok): wall={wall_s:.2f}s "
            f"ttft_p50={statistics.median(h_ttfts):.2f}s total_p50={statistics.median(h_totals):.2f}s "
            f"max={max(h_totals):.2f}s"
        )
    if interactive_res:
        dec_s = max(1e-3, interactive_res["total_s"] - interactive_res["ttft_s"])
        comp = interactive_res["usage"].get("completion_tokens") or max(1, len(interactive_res["content"].split()))
        print(
            f"  interactive: ttft={interactive_res['ttft_s']:.2f}s total={interactive_res['total_s']:.2f}s "
            f"comp={comp} (~{comp/dec_s:.1f} tok/s)"
        )
    if errors:
        for e in errors:
            print(f"  ERROR: {e}")

    t3_ok = (len(errors) == 0) and (interactive_res is not None) and (interactive_res["total_s"] < 15.0)
    print(f"  concurrency -> {'PASS' if t3_ok else 'FAIL'}")
    ok_all &= t3_ok

    print(f"\nOVERALL: {'ALL PASS' if ok_all else 'SOME FAILED'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
