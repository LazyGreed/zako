#!/usr/bin/env python3
"""Real full-dataset LiveCodeBench v6 (livecodebench/code_generation_lite) evaluator.

Streams per-problem results to a resumable JSONL file and compares running pass@1
against official Qwen4-35B-A3B BF16 (70.86%) and GSQ-RCO-IQ3_XXS (71.24%) refs.

Run via:
  uv run --with datasets scripts/eval_lcb_v6.py --version release_v6 --out benchmarks/lcb_v6_gsq_256k_dflash2.jsonl
"""
import argparse
import base64
import json
import os
import pickle
import re
import subprocess
import sys
import time
import urllib.request
import zlib


OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def decode_tests(raw):
    if not raw:
        return []
    if isinstance(raw, list):
        return raw
    try:
        return json.loads(raw)
    except Exception:
        pass
    try:
        return json.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8"))).decode("utf-8"))
    except Exception:
        pass
    try:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8")))))
    except Exception:
        return []


def extract_python(text):
    blocks = re.findall(r"```(?:python3?|py)?\s*\n(.*?)```", text, re.S)
    return blocks[-1] if blocks else text


def chat(base_url, prompt, max_tokens=32768, effort="high", timeout=600):
    payload = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
        "chat_template_kwargs": {
            "enable_thinking": True,
            "reasoning_effort": effort,
            "preserve_thinking": True,
        },
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with OPENER.open(req, timeout=timeout) as r:
        j = json.loads(r.read().decode("utf-8"))
    wall = round(time.monotonic() - t0, 2)
    msg = (j.get("choices") or [{}])[0].get("message") or {}
    t = j.get("timings") or {}
    u = j.get("usage") or {}
    return {
        "content": msg.get("content") or "",
        "tg_tps": round(t.get("predicted_per_second") or 0.0, 2),
        "pp_tps": round(t.get("prompt_per_second") or 0.0, 2),
        "out_tokens": u.get("completion_tokens") or 0,
        "wall_s": wall,
    }


def grade_stdin_tests(code, tests, timeout=5):
    if not tests:
        return False, "no_tests"
    for idx, tc in enumerate(tests):
        if tc.get("testtype") and tc.get("testtype") != "stdin":
            return False, f"unsupported_testtype:{tc.get('testtype')}"
        inp = str(tc.get("input") or "")
        exp = str(tc.get("output") or "").strip()
        try:
            p = subprocess.run(
                [sys.executable, "-I", "-c", code],
                input=inp,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if p.returncode != 0:
                return False, f"rc={p.returncode} on tc {idx}"
            if p.stdout.strip() != exp:
                return False, f"wrong_answer on tc {idx}"
        except subprocess.TimeoutExpired:
            return False, f"timeout on tc {idx}"
        except Exception as e:
            return False, f"err:{e}"
    return True, "pass"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--jsonl", default="/nixcord/data/qwen4/datasets/lcb_v6/test6.jsonl")
    ap.add_argument("--effort", default="high", choices=["low", "high", "xhigh"])
    ap.add_argument("--limit", type=int, default=0, help="0 = full dataset")
    ap.add_argument("--out", default="benchmarks/lcb_v6_gsq_256k_dflash2.jsonl")
    args = ap.parse_args()

    print(f"Loading {args.jsonl}...", flush=True)
    with open(args.jsonl) as f:
        ds = [json.loads(line) for line in f if line.strip()]
    total = len(ds) if args.limit <= 0 else min(args.limit, len(ds))
    print(f"Loaded {len(ds)} problems (evaluating {total})", flush=True)

    done_ids = set()
    passed_count = 0
    eval_count = 0
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_ids.add(rec["question_id"])
                    eval_count += 1
                    passed_count += int(bool(rec.get("passed")))
        print(f"Resuming: {eval_count} already done ({passed_count}/{eval_count} passed)", flush=True)

    with open(args.out, "a") as out_f:
        for i in range(total):
            row = ds[i]
            qid = str(row.get("question_id") or i)
            if qid in done_ids:
                continue
            qcontent = row.get("question_content") or ""
            starter = row.get("starter_code") or ""
            pub_tests = decode_tests(row.get("public_test_cases"))
            priv_tests = decode_tests(row.get("private_test_cases"))
            all_tests = [t for t in (pub_tests + priv_tests) if t.get("testtype", "stdin") == "stdin"]
            if not all_tests:
                continue
            prompt = (
                "Solve the following competitive programming problem in Python 3.\n"
                "Read input from standard input and write output to standard output.\n"
                "Put your final complete solution in a single ```python code block.\n\n"
                f"{qcontent}\n"
            )
            if starter.strip():
                prompt += f"\nStarter code:\n```python\n{starter}\n```\n"
            try:
                res = chat(args.base_url, prompt, max_tokens=32768, effort=args.effort)
                code = extract_python(res["content"])
                ok, reason = grade_stdin_tests(code, all_tests)
                rec = {
                    "idx": i,
                    "question_id": qid,
                    "difficulty": row.get("difficulty"),
                    "passed": ok,
                    "reason": reason,
                    "n_tests": len(all_tests),
                    "tg_tps": res["tg_tps"],
                    "pp_tps": res["pp_tps"],
                    "out_tokens": res["out_tokens"],
                    "wall_s": res["wall_s"],
                }
            except Exception as e:
                rec = {"idx": i, "question_id": qid, "passed": False, "reason": f"req_err:{e}"}

            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            eval_count += 1
            passed_count += int(bool(rec.get("passed")))
            pct = 100.0 * passed_count / eval_count
            print(
                f"[{eval_count}/{total}] {qid} ({row.get('difficulty')}) "
                f"{'PASS' if rec['passed'] else 'FAIL'} ({rec['reason']}) | "
                f"tg={rec.get('tg_tps')} tok/s out={rec.get('out_tokens')} | "
                f"running={passed_count}/{eval_count} ({pct:.2f}% vs 70.86% BF16 / 71.24% GSQ-RCO)",
                flush=True,
            )

    print(f"=== COMPLETE: {passed_count}/{eval_count} ({100.0*passed_count/max(1,eval_count):.2f}%) ===", flush=True)


if __name__ == "__main__":
    main()
