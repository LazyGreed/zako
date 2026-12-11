#!/usr/bin/env python3
"""Run official EvalPlus HumanEval / HumanEval+ against a running zako OpenAI endpoint."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from evalplus.data import get_human_eval_plus, write_jsonl
from evalplus.sanitize import sanitize


def extract_code(text: str, entry_point: str, prompt: str) -> str:
    # Prefer fenced python block if present
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    cand = blocks[-1] if blocks else text
    # If the model only emitted the function body without def, prepend the prompt
    if f"def {entry_point}" not in cand:
        cand = prompt + "\n" + cand
    try:
        cleaned = sanitize(cand, entrypoint=entry_point)
        if cleaned and f"def {entry_point}" in cleaned:
            return cleaned
    except Exception:
        pass
    return cand


def query_model(base_url: str, prompt: str, entry_point: str, max_tokens: int, reasoning_effort: str):
    sys_msg = (
        "You are an expert Python programmer. Complete the given Python function accurately, "
        "handling all edge cases. Return ONLY the complete Python code inside a single ```python``` block."
    )
    user_msg = f"Complete the following Python function:\n\n```python\n{prompt}```"
    body = {
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": reasoning_effort,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    dt = max(1e-6, time.perf_counter() - t0)
    choice = obj["choices"][0]["message"]
    content = choice.get("content") or ""
    usage = obj.get("usage") or {}
    comp_toks = usage.get("completion_tokens", 0)
    return content, comp_toks, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18080")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="0 = all 164 problems")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--reasoning-effort", default="off", choices=["off", "low", "high", "xhigh"])
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    problems = get_human_eval_plus()
    task_ids = list(problems.keys())
    if args.limit > 0:
        task_ids = task_ids[: args.limit]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done = {}
    if args.resume and out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["task_id"]] = rec
        print(f"[eval] Resuming with {len(done)}/{len(task_ids)} already completed", flush=True)

    tot_toks = 0
    tot_s = 0.0
    t_start = time.perf_counter()

    with out_path.open("a" if (args.resume and done) else "w") as fout:
        for idx, tid in enumerate(task_ids, 1):
            if tid in done:
                continue
            prob = problems[tid]
            raw, toks, dt = query_model(
                args.base_url, prob["prompt"], prob["entry_point"], args.max_tokens, args.reasoning_effort
            )
            solution = extract_code(raw, prob["entry_point"], prob["prompt"])
            rec = {"task_id": tid, "solution": solution}
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            tot_toks += toks
            tot_s += dt
            if idx % 5 == 0 or idx == len(task_ids):
                tps = tot_toks / max(1e-6, tot_s)
                rem = len(task_ids) - idx
                avg_s = tot_s / max(1, idx - len(done))
                print(
                    f"[eval] {idx:3d}/{len(task_ids)} | last={tid} ({toks} tok, {dt:.2f}s) "
                    f"| avg={tps:.2f} tok/s | eta={rem * avg_s / 60:.1f}m",
                    flush=True,
                )

    print(f"[eval] Generation finished in {(time.perf_counter() - t_start)/60:.2f}m. Running official evalplus.evaluate...", flush=True)
    cmd = [sys.executable, "-m", "evalplus.evaluate", "--dataset", "humaneval", "--samples", str(out_path)]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
