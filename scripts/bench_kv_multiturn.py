#!/usr/bin/env python3
"""Multi-turn coding & state-retention KV-precision benchmark for Zako.

Motivated by Reflection AI Beam / B300 findings (4-bit KV fits ~1.78x more tokens
but can degrade multi-turn coding / DeepSWE), this benchmark runs a 12-turn
cumulative coding session with interleaved distractor modules and verifies
turn-by-turn correctness plus late-turn recall of early-turn constants and
invariants via isolated Python subprocess assertions.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TurnSpec:
    turn: int
    name: str
    kind: str  # "code" | "distractor" | "recall_audit" | "integration"
    prompt: str
    test_code: str


TURNS: list[TurnSpec] = [
    TurnSpec(
        turn=1,
        name="core_constants_and_round",
        kind="code",
        prompt=(
            "You are building a Python module `ledger_engine.py` across multiple turns. "
            "In each turn, output ONLY a single ```python code block containing the newly requested "
            "or updated code for that turn (do not repeat unrelated previous functions unless asked).\n\n"
            "Turn 1: Define these exact module-level constants:\n"
            "- `DEFAULT_CURRENCY = \"USD\"`\n"
            "- `MAX_BATCH_SIZE = 17`\n"
            "- `PRECISION_SCALE = 4`\n"
            "- `AUDIT_TAG = \"ZK-7491\"`\n"
            "Also implement `round_amount(value: float) -> float` using `decimal.Decimal` with "
            "`ROUND_HALF_UP` quantized to `PRECISION_SCALE` decimal places, returning a `float`."
        ),
        test_code=(
            "assert DEFAULT_CURRENCY == 'USD'\n"
            "assert MAX_BATCH_SIZE == 17\n"
            "assert PRECISION_SCALE == 4\n"
            "assert AUDIT_TAG == 'ZK-7491'\n"
            "assert round_amount(1.23455) == 1.2346\n"
            "assert round_amount(2.00004) == 2.0\n"
        ),
    ),
    TurnSpec(
        turn=2,
        name="account_and_tier_limit",
        kind="code",
        prompt=(
            "Turn 2: Define a `@dataclass` `Account` with fields: `account_id: str`, `balance: float`, "
            "`tier: str = \"standard\"`, `currency: str = DEFAULT_CURRENCY`, `frozen: bool = False`.\n"
            "Implement `tier_limit(tier: str) -> float` returning `5000.0` for `\"standard\"`, "
            "`15000.0` for `\"plus\"`, `75000.0` for `\"enterprise\"`, and raising `ValueError` for any other tier."
        ),
        test_code=(
            "a = Account('A1', 100.0)\n"
            "assert a.tier == 'standard' and a.currency == 'USD' and a.frozen is False\n"
            "assert tier_limit('standard') == 5000.0\n"
            "assert tier_limit('plus') == 15000.0\n"
            "assert tier_limit('enterprise') == 75000.0\n"
            "try:\n"
            "    tier_limit('vip')\n"
            "    raise AssertionError('expected ValueError')\n"
            "except ValueError:\n"
            "    pass\n"
        ),
    ),
    TurnSpec(
        turn=3,
        name="distractor_telemetry_and_fee_rate",
        kind="distractor",
        prompt=(
            "Turn 3: First, write a helper function `format_telemetry_line(node: str, tps: float, vram_mib: int) -> str` "
            "returning `f\"[{node}] tps={tps:.1f} vram={vram_mib}MiB\"`.\n"
            "Second, implement `fee_rate(amount: float, tier: str) -> float`:\n"
            "- base rate is `0.015` if `amount < 100`, `0.008` if `100 <= amount <= 1000`, else `0.003`.\n"
            "- if `tier == \"enterprise\"`, apply a 50% discount (multiply base rate by `0.5`).\n"
            "- validate `tier` by calling `tier_limit(tier)`."
        ),
        test_code=(
            "assert format_telemetry_line('dgx', 77.24, 51200) == '[dgx] tps=77.2 vram=51200MiB'\n"
            "assert abs(fee_rate(50.0, 'standard') - 0.015) < 1e-9\n"
            "assert abs(fee_rate(500.0, 'plus') - 0.008) < 1e-9\n"
            "assert abs(fee_rate(2000.0, 'enterprise') - 0.0015) < 1e-9\n"
        ),
    ),
    TurnSpec(
        turn=4,
        name="apply_entry_and_overdraft_floor",
        kind="code",
        prompt=(
            "Turn 4: Implement `apply_entry(acct: Account, delta: float, allow_overdraft: bool = False) -> float`.\n"
            "- If `acct.frozen` is True, raise `PermissionError`.\n"
            "- Compute `new_bal = round_amount(acct.balance + delta)`.\n"
            "- If `not allow_overdraft` and `new_bal < 0.0`, raise `ValueError`.\n"
            "- If `allow_overdraft` and `new_bal < -250.0`, raise `ValueError` (overdraft floor is `-250.0`).\n"
            "- Update `acct.balance = new_bal` and return `new_bal`."
        ),
        test_code=(
            "a = Account('A2', 100.0)\n"
            "assert apply_entry(a, -40.12345) == 59.8766\n"
            "assert apply_entry(a, -300.0, allow_overdraft=True) == -240.1234\n"
            "try:\n"
            "    apply_entry(a, -20.0, allow_overdraft=True)\n"
            "    raise AssertionError('expected overdraft floor ValueError')\n"
            "except ValueError:\n"
            "    pass\n"
            "f = Account('F1', 50.0, frozen=True)\n"
            "try:\n"
            "    apply_entry(f, 10.0)\n"
            "    raise AssertionError('expected PermissionError')\n"
            "except PermissionError:\n"
            "    pass\n"
        ),
    ),
    TurnSpec(
        turn=5,
        name="distractor_csv_and_fee_waiver_refactor",
        kind="distractor",
        prompt=(
            "Turn 5: First, write a helper `to_csv_row(cols: list[Any]) -> str` that joins stringified columns with `,`.\n"
            "Second, refactor `fee_rate(amount: float, tier: str, waived: bool = False) -> float` so that if "
            "`waived` is True it still validates `tier` via `tier_limit(tier)` and returns `0.0`; otherwise keep "
            "the exact Turn 3 tiered rate and enterprise 50% discount."
        ),
        test_code=(
            "assert to_csv_row(['A1', 10, 'USD']) == 'A1,10,USD'\n"
            "assert fee_rate(500.0, 'plus', waived=True) == 0.0\n"
            "assert abs(fee_rate(50.0, 'enterprise', waived=False) - 0.0075) < 1e-9\n"
        ),
    ),
    TurnSpec(
        turn=6,
        name="transfer_with_audit_tag",
        kind="code",
        prompt=(
            "Turn 6: Implement `transfer(src: Account, dst: Account, amount: float, waived: bool = False) -> dict`.\n"
            "- Raise `ValueError` if `amount <= 0`, `src.account_id == dst.account_id`, or `amount > tier_limit(src.tier)`.\n"
            "- Compute `fee = round_amount(amount * fee_rate(amount, src.tier, waived=waived))`.\n"
            "- Debit `src` by `-(amount + fee)` via `apply_entry(src, -(amount + fee), allow_overdraft=False)`.\n"
            "- Credit `dst` by `amount` via `apply_entry(dst, amount, allow_overdraft=False)` (if credit fails, restore `src.balance`).\n"
            "- Return `{\"src\": src.account_id, \"dst\": dst.account_id, \"amount\": round_amount(amount), "
            "\"fee\": fee, \"audit_tag\": AUDIT_TAG}`."
        ),
        test_code=(
            "s = Account('S1', 1000.0, tier='standard')\n"
            "d = Account('D1', 100.0, tier='standard')\n"
            "res = transfer(s, d, 200.0)\n"
            "assert res['fee'] == 1.6 and res['audit_tag'] == 'ZK-7491'\n"
            "assert s.balance == 798.4 and d.balance == 300.0\n"
            "f = Account('F2', 50.0, frozen=True)\n"
            "try:\n"
            "    transfer(s, f, 10.0)\n"
            "    raise AssertionError('expected PermissionError')\n"
            "except PermissionError:\n"
            "    pass\n"
            "assert s.balance == 798.4\n"
        ),
    ),
    TurnSpec(
        turn=7,
        name="distractor_retry_and_atomic_batch",
        kind="distractor",
        prompt=(
            "Turn 7: First, write `backoff_delay_ms(attempt: int, base_ms: int = 100) -> int` returning "
            "`min(base_ms * (2 ** max(attempt, 0)), 10000)`.\n"
            "Second, implement `batch_transfer(accounts: dict[str, Account], ops: list[tuple[str, str, float]]) -> list[dict]`.\n"
            "- If `len(ops) > MAX_BATCH_SIZE`, raise `ValueError`.\n"
            "- Execute each `(src_id, dst_id, amount)` with `transfer(accounts[src_id], accounts[dst_id], amount)`.\n"
            "- Must be atomic: if any op raises any exception (including `KeyError`, `ValueError`, `PermissionError`), "
            "restore ALL account balances to their pre-batch values and re-raise."
        ),
        test_code=(
            "assert backoff_delay_ms(0) == 100 and backoff_delay_ms(3) == 800 and backoff_delay_ms(9) == 10000\n"
            "accts = {'A': Account('A', 500.0), 'B': Account('B', 100.0), 'C': Account('C', 50.0, frozen=True)}\n"
            "out = batch_transfer(accts, [('A', 'B', 100.0)])\n"
            "assert len(out) == 1 and accts['B'].balance == 200.0\n"
            "prev_a, prev_b = accts['A'].balance, accts['B'].balance\n"
            "try:\n"
            "    batch_transfer(accts, [('A', 'B', 50.0), ('B', 'C', 10.0)])\n"
            "    raise AssertionError('expected PermissionError')\n"
            "except PermissionError:\n"
            "    pass\n"
            "assert accts['A'].balance == prev_a and accts['B'].balance == prev_b\n"
        ),
    ),
    TurnSpec(
        turn=8,
        name="net_position",
        kind="code",
        prompt=(
            "Turn 8: Implement `net_position(accounts: dict[str, Account], include_frozen: bool = False) -> float` "
            "returning the `round_amount` sum of `acct.balance` for all accounts (skipping frozen accounts when "
            "`include_frozen` is False)."
        ),
        test_code=(
            "accts = {'A': Account('A', 100.1234), 'B': Account('B', -20.0), 'C': Account('C', 500.0, frozen=True)}\n"
            "assert net_position(accts, include_frozen=False) == 80.1234\n"
            "assert net_position(accts, include_frozen=True) == 580.1234\n"
        ),
    ),
    TurnSpec(
        turn=9,
        name="distractor_recon_summary",
        kind="distractor",
        prompt=(
            "Turn 9: First, write `mask_account_id(account_id: str) -> str` returning `account_id` if `len(account_id) <= 4` "
            "else `\"*\" * (len(account_id) - 4) + account_id[-4:]`.\n"
            "Second, implement `reconcile_summary(accounts: dict[str, Account]) -> dict` returning:\n"
            "`{\"active_count\": ..., \"frozen_count\": ..., \"active_net\": net_position(accounts, False), "
            "\"total_net\": net_position(accounts, True), \"currency\": DEFAULT_CURRENCY, \"audit_tag\": AUDIT_TAG}`."
        ),
        test_code=(
            "assert mask_account_id('ACC123456') == '*****3456'\n"
            "accts = {'A': Account('A', 100.0), 'B': Account('B', 50.0, frozen=True)}\n"
            "s = reconcile_summary(accts)\n"
            "assert s == {'active_count': 1, 'frozen_count': 1, 'active_net': 100.0, 'total_net': 150.0, 'currency': 'USD', 'audit_tag': 'ZK-7491'}\n"
        ),
    ),
    TurnSpec(
        turn=10,
        name="flag_high_risk",
        kind="code",
        prompt=(
            "Turn 10: Implement `flag_high_risk(accounts: dict[str, Account], threshold: float = 12345.67) -> list[str]` "
            "returning a sorted list of `account_id`s where `abs(acct.balance) >= threshold` OR `acct.frozen` is True."
        ),
        test_code=(
            "accts = {\n"
            "  'Z': Account('Z', 100.0, frozen=True),\n"
            "  'A': Account('A', 15000.0),\n"
            "  'B': Account('B', -12345.67),\n"
            "  'C': Account('C', 1000.0),\n"
            "}\n"
            "assert flag_high_risk(accts) == ['A', 'B', 'Z']\n"
        ),
    ),
    TurnSpec(
        turn=11,
        name="final_invariant_recall_audit",
        kind="recall_audit",
        prompt=(
            "Turn 11 (Invariant Recall Audit): WITHOUT referencing the module constants or calling helper functions, "
            "write `audit_snapshot() -> dict` returning a dictionary with LITERAL values recalled from Turns 1-10:\n"
            "- `default_currency`: Turn 1 currency string\n"
            "- `max_batch_size`: Turn 1 max batch int\n"
            "- `precision_scale`: Turn 1 precision int\n"
            "- `audit_tag`: Turn 1 audit tag string\n"
            "- `standard_limit`: Turn 2 standard tier limit float\n"
            "- `plus_limit`: Turn 2 plus tier limit float\n"
            "- `enterprise_limit`: Turn 2 enterprise tier limit float\n"
            "- `overdraft_floor`: Turn 4 overdraft floor float\n"
            "- `enterprise_discount`: Turn 3 enterprise fee multiplier float (e.g. 0.5)\n"
            "- `high_risk_threshold`: Turn 10 default threshold float\n"
            "Return ONLY the ```python block for `audit_snapshot()`."
        ),
        test_code=(
            "snap = audit_snapshot()\n"
            "assert snap['default_currency'] == 'USD'\n"
            "assert snap['max_batch_size'] == 17\n"
            "assert snap['precision_scale'] == 4\n"
            "assert snap['audit_tag'] == 'ZK-7491'\n"
            "assert snap['standard_limit'] == 5000.0\n"
            "assert snap['plus_limit'] == 15000.0\n"
            "assert snap['enterprise_limit'] == 75000.0\n"
            "assert snap['overdraft_floor'] == -250.0\n"
            "assert snap['enterprise_discount'] == 0.5\n"
            "assert snap['high_risk_threshold'] == 12345.67\n"
        ),
    ),
    TurnSpec(
        turn=12,
        name="final_integration_probe",
        kind="integration",
        prompt=(
            "Turn 12 (Final Integration): Write `run_acceptance_probe() -> dict` that:\n"
            "1. Creates accounts `{'E1': Account('E1', 20000.0, tier='enterprise'), 'S1': Account('S1', 500.0, tier='standard'), "
            "'F1': Account('F1', 100.0, frozen=True)}`.\n"
            "2. Calls `batch_transfer(accounts, [('E1', 'S1', 2000.0)])`.\n"
            "3. Computes `summary = reconcile_summary(accounts)` and `risks = flag_high_risk(accounts)`.\n"
            "4. Returns `{\"e1_balance\": accounts['E1'].balance, \"s1_balance\": accounts['S1'].balance, "
            "\"summary\": summary, \"risks\": risks}`.\n"
            "Return ONLY the ```python block for `run_acceptance_probe()`."
        ),
        test_code=(
            "r = run_acceptance_probe()\n"
            "assert r['e1_balance'] == 17997.0\n"
            "assert r['s1_balance'] == 2500.0\n"
            "assert r['summary']['active_net'] == 20497.0\n"
            "assert r['summary']['total_net'] == 20597.0\n"
            "assert r['summary']['audit_tag'] == 'ZK-7491'\n"
            "assert r['risks'] == ['E1', 'F1']\n"
        ),
    ),
]


def extract_code_block(text: str) -> str:
    matches = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if matches:
        return "\n\n".join(m.strip() for m in matches if m.strip())
    return text.strip()


def run_isolated_python(module_src: str, test_src: str, timeout_s: float = 10.0) -> tuple[bool, str]:
    header = (
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "from decimal import Decimal, ROUND_HALF_UP\n"
        "from typing import Any\n\n"
    )
    script = header + module_src + "\n\n# --- ASSERTIONS ---\n" + test_src
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONHASHSEED": "0"}
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return False, "timeout"
    if proc.returncode == 0:
        return True, ""
    err = (proc.stderr or proc.stdout or "").strip()
    return False, err[-400:]


def stream_chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    timeout_s: float,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    finish_reason: str | None = None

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
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            c = delta.get("content") or ""
            r = delta.get("reasoning_content") or ""
            if (c or r) and first_tok_t is None:
                first_tok_t = time.perf_counter()
            if c:
                content_parts.append(c)
            if r:
                reasoning_parts.append(r)

    t1 = time.perf_counter()
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else ((t1 - t0) * 1000.0)
    decode_s = max((t1 - (first_tok_t or t0)), 1e-6)
    comp_tokens = int(usage.get("completion_tokens") or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    decode_tps = (comp_tokens / decode_s) if comp_tokens > 0 else 0.0
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "ttft_ms": round(ttft_ms, 1),
        "wall_s": round(t1 - t0, 3),
        "decode_tps": round(decode_tps, 2),
        "finish_reason": finish_reason,
    }


def bench_model(
    base_url: str,
    api_key: str,
    model: str,
    turns: list[TurnSpec],
    max_tokens: int,
    temperature: float,
    timeout_s: float,
) -> dict[str, Any]:
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are a concise, precise Python engineer. Follow every turn's exact specification "
                "and output ONLY a single ```python code block with no prose."
            ),
        }
    ]
    accumulated_code: list[str] = []
    turn_results: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for spec in turns:
        messages.append({"role": "user", "content": spec.prompt})
        try:
            resp = stream_chat_completion(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout_s=timeout_s,
            )
            code = extract_code_block(resp["content"])
            candidate_module = "\n\n".join(accumulated_code + [code])
            passed, err = run_isolated_python(candidate_module, spec.test_code)
            if passed:
                accumulated_code.append(code)
            messages.append({"role": "assistant", "content": resp["content"] or "```python\npass\n```"})
            rec = {
                "turn": spec.turn,
                "name": spec.name,
                "kind": spec.kind,
                "passed": passed,
                "error": err,
                "prompt_tokens": resp["prompt_tokens"],
                "completion_tokens": resp["completion_tokens"],
                "ttft_ms": resp["ttft_ms"],
                "decode_tps": resp["decode_tps"],
                "wall_s": resp["wall_s"],
                "finish_reason": resp["finish_reason"],
            }
        except Exception as exc:
            rec = {
                "turn": spec.turn,
                "name": spec.name,
                "kind": spec.kind,
                "passed": False,
                "error": f"request_error: {exc}",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "ttft_ms": 0.0,
                "decode_tps": 0.0,
                "wall_s": 0.0,
                "finish_reason": "error",
            }
            messages.append({"role": "assistant", "content": "```python\npass\n```"})

        turn_results.append(rec)
        status = "PASS" if rec["passed"] else "FAIL"
        print(
            f"[{model}] T{spec.turn:02d} {spec.name:<36} {status} "
            f"ptok={rec['prompt_tokens']:4d} ctok={rec['completion_tokens']:4d} "
            f"ttft={rec['ttft_ms']:6.1f}ms tps={rec['decode_tps']:5.1f}"
            + (f" err={rec['error'].splitlines()[-1][:80]}" if rec["error"] else ""),
            flush=True,
        )

    ttfts = [r["ttft_ms"] for r in turn_results if r["ttft_ms"] > 0]
    tps_vals = [r["decode_tps"] for r in turn_results if r["decode_tps"] > 0]
    recall_turns = [r for r in turn_results if r["kind"] in ("recall_audit", "integration")]
    return {
        "model": model,
        "turns_total": len(turn_results),
        "turns_passed": sum(1 for r in turn_results if r["passed"]),
        "recall_passed": sum(1 for r in recall_turns if r["passed"]),
        "recall_total": len(recall_turns),
        "mean_ttft_ms": round(statistics.mean(ttfts), 1) if ttfts else 0.0,
        "p50_ttft_ms": round(statistics.median(ttfts), 1) if ttfts else 0.0,
        "mean_decode_tps": round(statistics.mean(tps_vals), 2) if tps_vals else 0.0,
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in turn_results),
        "total_completion_tokens": sum(r["completion_tokens"] for r in turn_results),
        "max_prompt_tokens": max((r["prompt_tokens"] for r in turn_results), default=0),
        "wall_s": round(time.perf_counter() - t_start, 2),
        "turns": turn_results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-turn coding KV-precision benchmark for Zako")
    ap.add_argument("--base-url", default="http://127.0.0.1:8990")
    ap.add_argument("--api-key", default=os.environ.get("ZAKO_API_KEY", ""))
    ap.add_argument("--models", default="qwen4-35b-a3b,gemma-4-26b-a4b-it,muse-glimmer-1.5")
    ap.add_argument("--turns", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout-s", type=float, default=120.0)
    ap.add_argument("--output-json", default="/tmp/bench_kv_multiturn_results.json")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    selected_turns = TURNS[: max(1, min(args.turns, len(TURNS)))]
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    if args.dry_run:
        print(f"DRY-RUN OK: {len(selected_turns)} turns configured for models={models}")
        for t in selected_turns:
            print(f"  T{t.turn:02d} [{t.kind}] {t.name}")
        return 0

    if not args.api_key:
        print("ERROR: --api-key or ZAKO_API_KEY is required", file=sys.stderr)
        return 2

    results = []
    for m in models:
        print(f"\n=== Benchmarking {m} ({len(selected_turns)} turns) ===", flush=True)
        results.append(
            bench_model(
                base_url=args.base_url,
                api_key=args.api_key,
                model=m,
                turns=selected_turns,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                timeout_s=args.timeout_s,
            )
        )

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "suite": "kv_multiturn_coding_v1",
        "base_url": args.base_url,
        "turns": len(selected_turns),
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("\n=== SUMMARY ===", flush=True)
    print(f"{'Model':<22} {'Pass':>7} {'Recall':>7} {'MeanTTFT':>10} {'DecodeTPS':>10} {'MaxPTok':>8} {'Wall(s)':>8}")
    for r in results:
        print(
            f"{r['model']:<22} {r['turns_passed']:>2}/{r['turns_total']:<4} "
            f"{r['recall_passed']:>2}/{r['recall_total']:<4} "
            f"{r['mean_ttft_ms']:>8.1f}ms {r['mean_decode_tps']:>9.2f} "
            f"{r['max_prompt_tokens']:>8d} {r['wall_s']:>8.2f}"
        )
    print(f"Saved JSON: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
