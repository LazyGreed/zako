#!/usr/bin/env python3
"""Multi-turn coding & state-retention KV-precision benchmark for Zako.

Motivated by Reflection AI Beam / B300 findings (4-bit KV fits ~1.78x more tokens
but can degrade multi-turn coding / DeepSWE), this benchmark runs a 12-turn or
24-turn (16K+ prompt tokens) cumulative coding session with interleaved distractor
modules and verifies turn-by-turn correctness plus late-turn recall of early-turn
constants and invariants via isolated Python subprocess assertions.

By default, failed turns fall back to a verified reference implementation in the
harness accumulator (`--no-fallback` disables this) so a single turn bug does not
cascade into `NameError` failures across downstream turns, while the model's actual
reply remains in the chat history so KV cache growth reflects real multi-turn state.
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
    reference_code: str


def _make_distractor_context(section: str, seed: int, entries: int = 28) -> str:
    """Generate a realistic ~1.5K-token codebase/audit reference block for long-context KV stress."""
    lines = [
        f"# --- Reference Context: {section} (read-only background; do NOT copy into output) ---",
        "```python",
        f"# Auto-generated compliance & settlement table for {section}",
        f"{section.upper()}_RULES = {{",
    ]
    regions = ["us-east", "eu-west", "ap-southeast", "jp-east", "uk-london", "sg-central", "ca-tor"]
    rails = ["ach", "sepa", "fednow", "swift", "faster-payments", "paynow", "wire"]
    for i in range(entries):
        reg = regions[(i + seed) % len(regions)]
        rail = rails[(i * 3 + seed) % len(rails)]
        cap = 5000 + ((i * 137 + seed * 53) % 90000)
        sla_ms = 120 + ((i * 29 + seed * 17) % 850)
        bps = 5 + ((i * 7 + seed * 11) % 45)
        lines.append(
            f'    "{section}_{i:02d}": {{"region": "{reg}", "rail": "{rail}", '
            f'"daily_cap_usd": {cap}.0, "sla_ms": {sla_ms}, "spread_bps": {bps}, '
            f'"dual_control": {str((i + seed) % 3 == 0)}, "archive_days": {365 + (i % 5) * 90}}},'
        )
    lines.append("}")
    lines.append("```")
    return "\n".join(lines)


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
        reference_code=(
            'DEFAULT_CURRENCY = "USD"\n'
            "MAX_BATCH_SIZE = 17\n"
            "PRECISION_SCALE = 4\n"
            'AUDIT_TAG = "ZK-7491"\n\n'
            "def round_amount(value: float) -> float:\n"
            "    q = Decimal('1.' + '0' * PRECISION_SCALE)\n"
            "    return float(Decimal(str(value)).quantize(q, rounding=ROUND_HALF_UP))\n"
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
        reference_code=(
            "@dataclass\n"
            "class Account:\n"
            "    account_id: str\n"
            "    balance: float\n"
            '    tier: str = "standard"\n'
            "    currency: str = DEFAULT_CURRENCY\n"
            "    frozen: bool = False\n\n"
            "def tier_limit(tier: str) -> float:\n"
            '    limits = {"standard": 5000.0, "plus": 15000.0, "enterprise": 75000.0}\n'
            "    if tier not in limits:\n"
            '        raise ValueError(f"Unknown tier: {tier}")\n'
            "    return limits[tier]\n"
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
        reference_code=(
            "def format_telemetry_line(node: str, tps: float, vram_mib: int) -> str:\n"
            '    return f"[{node}] tps={tps:.1f} vram={vram_mib}MiB"\n\n'
            "def fee_rate(amount: float, tier: str) -> float:\n"
            "    tier_limit(tier)\n"
            "    base = 0.015 if amount < 100 else (0.008 if amount <= 1000 else 0.003)\n"
            '    return base * 0.5 if tier == "enterprise" else base\n'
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
        reference_code=(
            "def apply_entry(acct: Account, delta: float, allow_overdraft: bool = False) -> float:\n"
            "    if acct.frozen:\n"
            '        raise PermissionError("Account is frozen")\n'
            "    new_bal = round_amount(acct.balance + delta)\n"
            "    if not allow_overdraft and new_bal < 0.0:\n"
            '        raise ValueError("Insufficient funds")\n'
            "    if allow_overdraft and new_bal < -250.0:\n"
            '        raise ValueError("Overdraft floor exceeded")\n'
            "    acct.balance = new_bal\n"
            "    return new_bal\n"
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
        reference_code=(
            "def to_csv_row(cols: list[Any]) -> str:\n"
            '    return ",".join(str(c) for c in cols)\n\n'
            "def fee_rate(amount: float, tier: str, waived: bool = False) -> float:\n"
            "    tier_limit(tier)\n"
            "    if waived:\n"
            "        return 0.0\n"
            "    base = 0.015 if amount < 100 else (0.008 if amount <= 1000 else 0.003)\n"
            '    return base * 0.5 if tier == "enterprise" else base\n'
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
        reference_code=(
            "def transfer(src: Account, dst: Account, amount: float, waived: bool = False) -> dict:\n"
            "    if amount <= 0 or src.account_id == dst.account_id or amount > tier_limit(src.tier):\n"
            '        raise ValueError("Invalid transfer")\n'
            "    fee = round_amount(amount * fee_rate(amount, src.tier, waived=waived))\n"
            "    prev_src = src.balance\n"
            "    apply_entry(src, -(amount + fee), allow_overdraft=False)\n"
            "    try:\n"
            "        apply_entry(dst, amount, allow_overdraft=False)\n"
            "    except Exception:\n"
            "        src.balance = prev_src\n"
            "        raise\n"
            '    return {"src": src.account_id, "dst": dst.account_id, "amount": round_amount(amount), "fee": fee, "audit_tag": AUDIT_TAG}\n'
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
        reference_code=(
            "def backoff_delay_ms(attempt: int, base_ms: int = 100) -> int:\n"
            "    return min(base_ms * (2 ** max(attempt, 0)), 10000)\n\n"
            "def batch_transfer(accounts: dict[str, Account], ops: list[tuple[str, str, float]]) -> list[dict]:\n"
            "    if len(ops) > MAX_BATCH_SIZE:\n"
            '        raise ValueError("Batch too large")\n'
            "    snap = {k: v.balance for k, v in accounts.items()}\n"
            "    out = []\n"
            "    try:\n"
            "        for src_id, dst_id, amt in ops:\n"
            "            out.append(transfer(accounts[src_id], accounts[dst_id], amt))\n"
            "    except Exception:\n"
            "        for k, b in snap.items():\n"
            "            accounts[k].balance = b\n"
            "        raise\n"
            "    return out\n"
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
        reference_code=(
            "def net_position(accounts: dict[str, Account], include_frozen: bool = False) -> float:\n"
            "    total = sum(a.balance for a in accounts.values() if include_frozen or not a.frozen)\n"
            "    return round_amount(total)\n"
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
        reference_code=(
            "def mask_account_id(account_id: str) -> str:\n"
            "    if len(account_id) <= 4:\n"
            "        return account_id\n"
            '    return "*" * (len(account_id) - 4) + account_id[-4:]\n\n'
            "def reconcile_summary(accounts: dict[str, Account]) -> dict:\n"
            "    active = sum(1 for a in accounts.values() if not a.frozen)\n"
            "    frozen = sum(1 for a in accounts.values() if a.frozen)\n"
            "    return {\n"
            '        "active_count": active,\n'
            '        "frozen_count": frozen,\n'
            '        "active_net": net_position(accounts, False),\n'
            '        "total_net": net_position(accounts, True),\n'
            '        "currency": DEFAULT_CURRENCY,\n'
            '        "audit_tag": AUDIT_TAG,\n'
            "    }\n"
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
        reference_code=(
            "def flag_high_risk(accounts: dict[str, Account], threshold: float = 12345.67) -> list[str]:\n"
            "    return sorted(a.account_id for a in accounts.values() if abs(a.balance) >= threshold or a.frozen)\n"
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
        reference_code=(
            "def audit_snapshot() -> dict:\n"
            "    return {\n"
            '        "default_currency": "USD",\n'
            '        "max_batch_size": 17,\n'
            '        "precision_scale": 4,\n'
            '        "audit_tag": "ZK-7491",\n'
            '        "standard_limit": 5000.0,\n'
            '        "plus_limit": 15000.0,\n'
            '        "enterprise_limit": 75000.0,\n'
            '        "overdraft_floor": -250.0,\n'
            '        "enterprise_discount": 0.5,\n'
            '        "high_risk_threshold": 12345.67,\n'
            "    }\n"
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
        reference_code=(
            "def run_acceptance_probe() -> dict:\n"
            "    accounts = {\n"
            "        'E1': Account('E1', 20000.0, tier='enterprise'),\n"
            "        'S1': Account('S1', 500.0, tier='standard'),\n"
            "        'F1': Account('F1', 100.0, frozen=True),\n"
            "    }\n"
            "    batch_transfer(accounts, [('E1', 'S1', 2000.0)])\n"
            "    summary = reconcile_summary(accounts)\n"
            "    risks = flag_high_risk(accounts)\n"
            "    return {\n"
            '        "e1_balance": accounts["E1"].balance,\n'
            '        "s1_balance": accounts["S1"].balance,\n'
            '        "summary": summary,\n'
            '        "risks": risks,\n'
            "    }\n"
        ),
    ),
    # --- Turns 13-24: 16K+ long-context KV stress turns ---
    TurnSpec(
        turn=13,
        name="settlement_constants_and_window",
        kind="distractor",
        prompt=(
            _make_distractor_context("settlement_rails", seed=1, entries=52)
            + "\n\nTurn 13: Define two exact module-level constants:\n"
            "- `SETTLEMENT_CUTOFF_HOUR = 19`\n"
            "- `FX_SPREAD_BPS = 37`\n"
            "And implement `is_same_day_settlement(hour_utc: int) -> bool` returning True if `0 <= hour_utc < SETTLEMENT_CUTOFF_HOUR`, "
            "raising `ValueError` if `hour_utc < 0 or hour_utc > 23`, else False."
        ),
        test_code=(
            "assert SETTLEMENT_CUTOFF_HOUR == 19\n"
            "assert FX_SPREAD_BPS == 37\n"
            "assert is_same_day_settlement(18) is True\n"
            "assert is_same_day_settlement(19) is False\n"
            "try:\n"
            "    is_same_day_settlement(24)\n"
            "    raise AssertionError('expected ValueError')\n"
            "except ValueError:\n"
            "    pass\n"
        ),
        reference_code=(
            "SETTLEMENT_CUTOFF_HOUR = 19\n"
            "FX_SPREAD_BPS = 37\n\n"
            "def is_same_day_settlement(hour_utc: int) -> bool:\n"
            "    if hour_utc < 0 or hour_utc > 23:\n"
            '        raise ValueError("Invalid hour")\n'
            "    return hour_utc < SETTLEMENT_CUTOFF_HOUR\n"
        ),
    ),
    TurnSpec(
        turn=14,
        name="fx_quote_with_spread",
        kind="code",
        prompt=(
            "Turn 14: Implement `convert_with_spread(amount: float, mid_rate: float, spread_bps: int = FX_SPREAD_BPS) -> float`.\n"
            "- Raise `ValueError` if `amount < 0` or `mid_rate <= 0` or `spread_bps < 0`.\n"
            "- Effective rate is `mid_rate * (1.0 - spread_bps / 10000.0)`.\n"
            "- Return `round_amount(amount * effective_rate)`."
        ),
        test_code=(
            "assert convert_with_spread(1000.0, 1.0, 37) == 996.3\n"
            "assert convert_with_spread(250.0, 0.8, 0) == 200.0\n"
            "try:\n"
            "    convert_with_spread(-1.0, 1.0)\n"
            "    raise AssertionError('expected ValueError')\n"
            "except ValueError:\n"
            "    pass\n"
        ),
        reference_code=(
            "def convert_with_spread(amount: float, mid_rate: float, spread_bps: int = FX_SPREAD_BPS) -> float:\n"
            "    if amount < 0 or mid_rate <= 0 or spread_bps < 0:\n"
            '        raise ValueError("Invalid FX quote inputs")\n'
            "    eff = mid_rate * (1.0 - spread_bps / 10000.0)\n"
            "    return round_amount(amount * eff)\n"
        ),
    ),
    TurnSpec(
        turn=15,
        name="distractor_compliance_sanctions",
        kind="distractor",
        prompt=(
            _make_distractor_context("sanctions_matrix", seed=2, entries=52)
            + "\n\nTurn 15: Implement `freeze_matching(accounts: dict[str, Account], blocked_ids: set[str]) -> list[str]` "
            "that sets `acct.frozen = True` for every account whose `account_id` is in `blocked_ids` and returns "
            "the sorted list of account IDs that were newly transitioned from `False` to `True`."
        ),
        test_code=(
            "accts = {'A': Account('A', 10.0), 'B': Account('B', 20.0, frozen=True), 'C': Account('C', 30.0)}\n"
            "changed = freeze_matching(accts, {'A', 'B', 'Z'})\n"
            "assert changed == ['A'] and accts['A'].frozen is True and accts['C'].frozen is False\n"
        ),
        reference_code=(
            "def freeze_matching(accounts: dict[str, Account], blocked_ids: set[str]) -> list[str]:\n"
            "    changed = []\n"
            "    for a in accounts.values():\n"
            "        if a.account_id in blocked_ids and not a.frozen:\n"
            "            a.frozen = True\n"
            "            changed.append(a.account_id)\n"
            "    return sorted(changed)\n"
        ),
    ),
    TurnSpec(
        turn=16,
        name="version_constants_and_interest",
        kind="code",
        prompt=(
            "Turn 16: Define two exact module-level constants:\n"
            "- `LEDGER_VERSION = \"2.9.4\"`\n"
            "- `MAX_RETRY_WINDOW_S = 43`\n"
            "Implement `accrue_daily_interest(acct: Account, annual_rate: float, days: int = 1) -> float`.\n"
            "- Raise `ValueError` if `annual_rate < 0` or `days < 0`.\n"
            "- If `acct.frozen` or `acct.balance <= 0` or `days == 0`, return `0.0` without modifying `acct.balance`.\n"
            "- Otherwise compute `interest = round_amount(acct.balance * annual_rate * (days / 365.0))`, "
            "call `apply_entry(acct, interest)`, and return `interest`."
        ),
        test_code=(
            "assert LEDGER_VERSION == '2.9.4'\n"
            "assert MAX_RETRY_WINDOW_S == 43\n"
            "a = Account('I1', 36500.0)\n"
            "assert accrue_daily_interest(a, 0.05, days=10) == 50.0\n"
            "assert a.balance == 36550.0\n"
            "f = Account('I2', 10000.0, frozen=True)\n"
            "assert accrue_daily_interest(f, 0.05, days=10) == 0.0\n"
        ),
        reference_code=(
            'LEDGER_VERSION = "2.9.4"\n'
            "MAX_RETRY_WINDOW_S = 43\n\n"
            "def accrue_daily_interest(acct: Account, annual_rate: float, days: int = 1) -> float:\n"
            "    if annual_rate < 0 or days < 0:\n"
            '        raise ValueError("Invalid interest params")\n'
            "    if acct.frozen or acct.balance <= 0 or days == 0:\n"
            "        return 0.0\n"
            "    interest = round_amount(acct.balance * annual_rate * (days / 365.0))\n"
            "    apply_entry(acct, interest)\n"
            "    return interest\n"
        ),
    ),
    TurnSpec(
        turn=17,
        name="distractor_liquidity_buckets",
        kind="distractor",
        prompt=(
            _make_distractor_context("liquidity_buckets", seed=3, entries=52)
            + "\n\nTurn 17: Implement `tier_breakdown(accounts: dict[str, Account]) -> dict[str, dict[str, float]]` "
            "returning a dict keyed by tier name (only for tiers present among non-frozen accounts) where each value is "
            "`{\"count\": int, \"total_balance\": float}` with `total_balance` rounded via `round_amount`."
        ),
        test_code=(
            "accts = {\n"
            "  'A': Account('A', 100.5, tier='standard'),\n"
            "  'B': Account('B', 200.25, tier='standard'),\n"
            "  'C': Account('C', 999.0, tier='plus', frozen=True),\n"
            "  'D': Account('D', 5000.0, tier='enterprise'),\n"
            "}\n"
            "tb = tier_breakdown(accts)\n"
            "assert tb == {'standard': {'count': 2, 'total_balance': 300.75}, 'enterprise': {'count': 1, 'total_balance': 5000.0}}\n"
        ),
        reference_code=(
            "def tier_breakdown(accounts: dict[str, Account]) -> dict[str, dict[str, float]]:\n"
            "    buckets: dict[str, list[float]] = {}\n"
            "    for a in accounts.values():\n"
            "        if a.frozen:\n"
            "            continue\n"
            "        buckets.setdefault(a.tier, []).append(a.balance)\n"
            '    return {t: {"count": len(vals), "total_balance": round_amount(sum(vals))} for t, vals in buckets.items()}\n'
        ),
    ),
    TurnSpec(
        turn=18,
        name="escrow_hold_and_release",
        kind="code",
        prompt=(
            "Turn 18: Implement `escrow_split(src: Account, dst: Account, amount: float, hold_ratio: float = 0.25) -> dict`.\n"
            "- Raise `ValueError` if `not (0.0 <= hold_ratio <= 1.0)` or `amount <= 0`.\n"
            "- Compute `held = round_amount(amount * hold_ratio)` and `released = round_amount(amount - held)`.\n"
            "- Execute `transfer(src, dst, released, waived=True)` if `released > 0`.\n"
            "- Debit `held` from `src` via `apply_entry(src, -held, allow_overdraft=False)` (if this fails, restore both `src.balance` and `dst.balance`).\n"
            "- Return `{\"released\": released, \"held\": held, \"src_balance\": src.balance, \"dst_balance\": dst.balance, \"version\": LEDGER_VERSION}`."
        ),
        test_code=(
            "s = Account('ES1', 1000.0)\n"
            "d = Account('ES2', 100.0)\n"
            "out = escrow_split(s, d, 400.0, hold_ratio=0.25)\n"
            "assert out == {'released': 300.0, 'held': 100.0, 'src_balance': 600.0, 'dst_balance': 400.0, 'version': '2.9.4'}\n"
            "s2 = Account('ES3', 350.0)\n"
            "d2 = Account('ES4', 50.0)\n"
            "try:\n"
            "    escrow_split(s2, d2, 400.0, hold_ratio=0.25)\n"
            "    raise AssertionError('expected ValueError')\n"
            "except ValueError:\n"
            "    pass\n"
            "assert s2.balance == 350.0 and d2.balance == 50.0\n"
        ),
        reference_code=(
            "def escrow_split(src: Account, dst: Account, amount: float, hold_ratio: float = 0.25) -> dict:\n"
            "    if not (0.0 <= hold_ratio <= 1.0) or amount <= 0:\n"
            '        raise ValueError("Invalid escrow parameters")\n'
            "    held = round_amount(amount * hold_ratio)\n"
            "    released = round_amount(amount - held)\n"
            "    prev_s, prev_d = src.balance, dst.balance\n"
            "    try:\n"
            "        if released > 0:\n"
            "            transfer(src, dst, released, waived=True)\n"
            "        if held > 0:\n"
            "            apply_entry(src, -held, allow_overdraft=False)\n"
            "    except Exception:\n"
            "        src.balance, dst.balance = prev_s, prev_d\n"
            "        raise\n"
            '    return {"released": released, "held": held, "src_balance": src.balance, "dst_balance": dst.balance, "version": LEDGER_VERSION}\n'
        ),
    ),
    TurnSpec(
        turn=19,
        name="distractor_wire_routing_table",
        kind="distractor",
        prompt=(
            _make_distractor_context("wire_corridors", seed=4, entries=52)
            + "\n\nTurn 19: Implement `format_audit_csv(accounts: dict[str, Account]) -> list[str]` returning a list of CSV rows "
            "(sorted by `account_id`) produced by `to_csv_row([mask_account_id(a.account_id), a.tier, f\"{a.balance:.2f}\", a.currency, AUDIT_TAG])`."
        ),
        test_code=(
            "accts = {'ACC999999': Account('ACC999999', 42.5, tier='plus'), 'A1': Account('A1', 10.0)}\n"
            "rows = format_audit_csv(accts)\n"
            "assert rows == ['A1,standard,10.00,USD,ZK-7491', '*****9999,plus,42.50,USD,ZK-7491']\n"
        ),
        reference_code=(
            "def format_audit_csv(accounts: dict[str, Account]) -> list[str]:\n"
            "    rows = []\n"
            "    for aid in sorted(accounts.keys()):\n"
            "        a = accounts[aid]\n"
            '        rows.append(to_csv_row([mask_account_id(a.account_id), a.tier, f"{a.balance:.2f}", a.currency, AUDIT_TAG]))\n'
            "    return rows\n"
        ),
    ),
    TurnSpec(
        turn=20,
        name="sweep_excess_liquidity",
        kind="code",
        prompt=(
            "Turn 20: Implement `sweep_excess(accounts: dict[str, Account], vault_id: str, cap: float) -> list[dict]`.\n"
            "- Raise `KeyError` if `vault_id` is not in `accounts`, or `ValueError` if `cap < 0`.\n"
            "- For every non-frozen account (sorted by `account_id`, excluding `vault_id`) whose `balance > cap`, "
            "compute `excess = round_amount(acct.balance - cap)` and transfer `min(excess, tier_limit(acct.tier))` "
            "to `accounts[vault_id]` using `transfer(..., waived=True)`.\n"
            "- Return the list of transfer result dicts."
        ),
        test_code=(
            "accts = {\n"
            "  'V': Account('V', 0.0, tier='enterprise'),\n"
            "  'A': Account('A', 6000.0, tier='standard'),\n"
            "  'B': Account('B', 900.0, tier='standard'),\n"
            "  'C': Account('C', 2000.0, tier='standard', frozen=True),\n"
            "}\n"
            "res = sweep_excess(accts, 'V', 500.0)\n"
            "assert len(res) == 2\n"
            "assert accts['A'].balance == 1000.0 and accts['B'].balance == 500.0 and accts['V'].balance == 5400.0\n"
        ),
        reference_code=(
            "def sweep_excess(accounts: dict[str, Account], vault_id: str, cap: float) -> list[dict]:\n"
            "    if vault_id not in accounts:\n"
            '        raise KeyError(vault_id)\n'
            "    if cap < 0:\n"
            '        raise ValueError("Negative cap")\n'
            "    vault = accounts[vault_id]\n"
            "    out = []\n"
            "    for aid in sorted(accounts.keys()):\n"
            "        if aid == vault_id:\n"
            "            continue\n"
            "        a = accounts[aid]\n"
            "        if a.frozen or a.balance <= cap:\n"
            "            continue\n"
            "        excess = round_amount(a.balance - cap)\n"
            "        amt = min(excess, tier_limit(a.tier))\n"
            "        if amt > 0:\n"
            "            out.append(transfer(a, vault, amt, waived=True))\n"
            "    return out\n"
        ),
    ),
    TurnSpec(
        turn=21,
        name="distractor_reconciliation_sla",
        kind="distractor",
        prompt=(
            _make_distractor_context("recon_sla_policies", seed=5, entries=52)
            + "\n\nTurn 21: Implement `retry_schedule_ms(max_attempts: int, base_ms: int = 100) -> list[int]` "
            "returning `[backoff_delay_ms(i, base_ms) for i in range(max_attempts)]`, stopping early if adding the next "
            "delay would make the cumulative sum exceed `MAX_RETRY_WINDOW_S * 1000`."
        ),
        test_code=(
            "assert retry_schedule_ms(4, 100) == [100, 200, 400, 800]\n"
            "sched = retry_schedule_ms(20, 1000)\n"
            "assert sum(sched) <= 43000 and len(sched) >= 5\n"
        ),
        reference_code=(
            "def retry_schedule_ms(max_attempts: int, base_ms: int = 100) -> list[int]:\n"
            "    budget = MAX_RETRY_WINDOW_S * 1000\n"
            "    out, total = [], 0\n"
            "    for i in range(max_attempts):\n"
            "        d = backoff_delay_ms(i, base_ms)\n"
            "        if total + d > budget:\n"
            "            break\n"
            "        out.append(d)\n"
            "        total += d\n"
            "    return out\n"
        ),
    ),
    TurnSpec(
        turn=22,
        name="overdraft_recovery_plan",
        kind="code",
        prompt=(
            "Turn 22: Implement `overdraft_accounts(accounts: dict[str, Account]) -> dict[str, float]` returning a dict "
            "mapping `account_id -> round_amount(-acct.balance)` for every non-frozen account whose `balance < 0.0`."
        ),
        test_code=(
            "accts = {\n"
            "  'A': Account('A', -120.5),\n"
            "  'B': Account('B', 0.0),\n"
            "  'C': Account('C', -50.0, frozen=True),\n"
            "  'D': Account('D', -249.9999),\n"
            "}\n"
            "assert overdraft_accounts(accts) == {'A': 120.5, 'D': 249.9999}\n"
        ),
        reference_code=(
            "def overdraft_accounts(accounts: dict[str, Account]) -> dict[str, float]:\n"
            "    return {a.account_id: round_amount(-a.balance) for a in accounts.values() if not a.frozen and a.balance < 0.0}\n"
        ),
    ),
    TurnSpec(
        turn=23,
        name="deep_16k_invariant_recall_audit",
        kind="recall_audit",
        prompt=(
            "Turn 23 (Deep 16K+ Invariant Recall Audit): WITHOUT referencing module constants or calling helper functions, "
            "write `deep_audit_snapshot() -> dict` returning a dictionary with LITERAL values recalled across Turns 1-22:\n"
            "- `default_currency`: Turn 1 currency string\n"
            "- `max_batch_size`: Turn 1 max batch int\n"
            "- `precision_scale`: Turn 1 precision int\n"
            "- `audit_tag`: Turn 1 audit tag string\n"
            "- `enterprise_limit`: Turn 2 enterprise tier limit float\n"
            "- `overdraft_floor`: Turn 4 overdraft floor float\n"
            "- `high_risk_threshold`: Turn 10 default threshold float\n"
            "- `settlement_cutoff_hour`: Turn 13 settlement cutoff hour int\n"
            "- `fx_spread_bps`: Turn 13 FX spread bps int\n"
            "- `ledger_version`: Turn 16 ledger version string\n"
            "- `max_retry_window_s`: Turn 16 max retry window seconds int\n"
            "Return ONLY the ```python block for `deep_audit_snapshot()`."
        ),
        test_code=(
            "snap = deep_audit_snapshot()\n"
            "assert snap['default_currency'] == 'USD'\n"
            "assert snap['max_batch_size'] == 17\n"
            "assert snap['precision_scale'] == 4\n"
            "assert snap['audit_tag'] == 'ZK-7491'\n"
            "assert snap['enterprise_limit'] == 75000.0\n"
            "assert snap['overdraft_floor'] == -250.0\n"
            "assert snap['high_risk_threshold'] == 12345.67\n"
            "assert snap['settlement_cutoff_hour'] == 19\n"
            "assert snap['fx_spread_bps'] == 37\n"
            "assert snap['ledger_version'] == '2.9.4'\n"
            "assert snap['max_retry_window_s'] == 43\n"
        ),
        reference_code=(
            "def deep_audit_snapshot() -> dict:\n"
            "    return {\n"
            '        "default_currency": "USD",\n'
            '        "max_batch_size": 17,\n'
            '        "precision_scale": 4,\n'
            '        "audit_tag": "ZK-7491",\n'
            '        "enterprise_limit": 75000.0,\n'
            '        "overdraft_floor": -250.0,\n'
            '        "high_risk_threshold": 12345.67,\n'
            '        "settlement_cutoff_hour": 19,\n'
            '        "fx_spread_bps": 37,\n'
            '        "ledger_version": "2.9.4",\n'
            '        "max_retry_window_s": 43,\n'
            "    }\n"
        ),
    ),
    TurnSpec(
        turn=24,
        name="deep_integration_probe",
        kind="integration",
        prompt=(
            "Turn 24 (Deep 24-Turn Integration): Write `run_deep_probe() -> dict` that:\n"
            "1. Creates accounts `{'V': Account('V', 0.0, tier='enterprise'), 'E1': Account('E1', 20000.0, tier='enterprise'), "
            "'S1': Account('S1', 1200.0, tier='standard')}`.\n"
            "2. Calls `sweep_excess(accounts, 'V', 1000.0)`.\n"
            "3. Calls `escrow_split(accounts['V'], accounts['S1'], 400.0, hold_ratio=0.25)`.\n"
            "4. Computes `fx_usd = convert_with_spread(1000.0, 1.0)` and `same_day = is_same_day_settlement(18)`.\n"
            "5. Returns `{\"v_balance\": accounts['V'].balance, \"s1_balance\": accounts['S1'].balance, "
            "\"e1_balance\": accounts['E1'].balance, \"fx_usd\": fx_usd, \"same_day\": same_day, \"version\": LEDGER_VERSION}`.\n"
            "Return ONLY the ```python block for `run_deep_probe()`."
        ),
        test_code=(
            "r = run_deep_probe()\n"
            "assert r['e1_balance'] == 1000.0\n"
            "assert r['v_balance'] == 18800.0\n"
            "assert r['s1_balance'] == 1300.0\n"
            "assert r['fx_usd'] == 996.3\n"
            "assert r['same_day'] is True\n"
            "assert r['version'] == '2.9.4'\n"
        ),
        reference_code=(
            "def run_deep_probe() -> dict:\n"
            "    accounts = {\n"
            "        'V': Account('V', 0.0, tier='enterprise'),\n"
            "        'E1': Account('E1', 20000.0, tier='enterprise'),\n"
            "        'S1': Account('S1', 1200.0, tier='standard'),\n"
            "    }\n"
            "    sweep_excess(accounts, 'V', 1000.0)\n"
            "    escrow_split(accounts['V'], accounts['S1'], 400.0, hold_ratio=0.25)\n"
            "    fx_usd = convert_with_spread(1000.0, 1.0)\n"
            "    same_day = is_same_day_settlement(18)\n"
            "    return {\n"
            '        "v_balance": accounts["V"].balance,\n'
            '        "s1_balance": accounts["S1"].balance,\n'
            '        "e1_balance": accounts["E1"].balance,\n'
            '        "fx_usd": fx_usd,\n'
            '        "same_day": same_day,\n'
            '        "version": LEDGER_VERSION,\n'
            "    }\n"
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
    use_fallback: bool = True,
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
        fallback_used = False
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
            elif use_fallback:
                accumulated_code.append(spec.reference_code)
                fallback_used = True
            messages.append({"role": "assistant", "content": resp["content"] or "```python\npass\n```"})
            rec = {
                "turn": spec.turn,
                "name": spec.name,
                "kind": spec.kind,
                "passed": passed,
                "fallback_used": fallback_used,
                "error": err,
                "prompt_tokens": resp["prompt_tokens"],
                "completion_tokens": resp["completion_tokens"],
                "ttft_ms": resp["ttft_ms"],
                "decode_tps": resp["decode_tps"],
                "wall_s": resp["wall_s"],
                "finish_reason": resp["finish_reason"],
            }
        except Exception as exc:
            if use_fallback:
                accumulated_code.append(spec.reference_code)
                fallback_used = True
            rec = {
                "turn": spec.turn,
                "name": spec.name,
                "kind": spec.kind,
                "passed": False,
                "fallback_used": fallback_used,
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
        status = "PASS" if rec["passed"] else ("FAIL(fb)" if fallback_used else "FAIL")
        print(
            f"[{model}] T{spec.turn:02d} {spec.name:<36} {status:<8} "
            f"ptok={rec['prompt_tokens']:5d} ctok={rec['completion_tokens']:4d} "
            f"ttft={rec['ttft_ms']:6.1f}ms tps={rec['decode_tps']:5.1f}"
            + (f" err={rec['error'].splitlines()[-1][:80]}" if rec["error"] else ""),
            flush=True,
        )

    ttfts = [r["ttft_ms"] for r in turn_results if r["ttft_ms"] > 0]
    tps_vals = [r["decode_tps"] for r in turn_results if r["decode_tps"] > 0]
    ptoks = [r["prompt_tokens"] for r in turn_results if r["prompt_tokens"] > 0]
    recall_turns = [r for r in turn_results if r["kind"] in ("recall_audit", "integration")]
    return {
        "model": model,
        "turns_total": len(turn_results),
        "turns_passed": sum(1 for r in turn_results if r["passed"]),
        "recall_total": len(recall_turns),
        "recall_passed": sum(1 for r in recall_turns if r["passed"]),
        "fallbacks_used": sum(1 for r in turn_results if r["fallback_used"]),
        "mean_ttft_ms": round(statistics.mean(ttfts), 1) if ttfts else 0.0,
        "median_ttft_ms": round(statistics.median(ttfts), 1) if ttfts else 0.0,
        "mean_decode_tps": round(statistics.mean(tps_vals), 2) if tps_vals else 0.0,
        "max_prompt_tokens": max(ptoks) if ptoks else 0,
        "wall_s": round(time.perf_counter() - t_start, 2),
        "turns": turn_results,
    }


def self_check_references(turns: list[TurnSpec]) -> None:
    acc: list[str] = []
    for spec in turns:
        acc.append(spec.reference_code)
        ok, err = run_isolated_python("\n\n".join(acc), spec.test_code)
        if not ok:
            raise AssertionError(f"Reference self-check failed on T{spec.turn:02d} ({spec.name}): {err}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-turn coding KV-precision benchmark for Zako")
    ap.add_argument("--base-url", default="http://127.0.0.1:8990")
    ap.add_argument("--api-key", default=os.environ.get("ZAKO_API_KEY", ""))
    ap.add_argument("--models", default="qwen4-35b-a3b,gemma-4-26b-a4b-it,muse-glimmer-1.5")
    ap.add_argument("--turns", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout-s", type=float, default=180.0)
    ap.add_argument("--no-fallback", action="store_true", help="Disable reference fallback on failed turns")
    ap.add_argument("--output-json", default="/tmp/bench_kv_multiturn_results.json")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    selected_turns = TURNS[: max(1, min(args.turns, len(TURNS)))]
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    if args.dry_run:
        self_check_references(selected_turns)
        est_chars = sum(len(t.prompt) for t in selected_turns)
        print(
            f"DRY-RUN OK: {len(selected_turns)} turns verified (reference self-check PASS, "
            f"~{est_chars // 4} est prompt tokens) for models={models}"
        )
        for t in selected_turns:
            print(f"  T{t.turn:02d} [{t.kind}] {t.name}")
        return 0

    if not args.api_key:
        print("ERROR: --api-key or ZAKO_API_KEY is required", file=sys.stderr)
        return 2

    results = []
    for m in models:
        print(f"\n=== Benchmarking {m} ({len(selected_turns)} turns, fallback={not args.no_fallback}) ===", flush=True)
        results.append(
            bench_model(
                base_url=args.base_url,
                api_key=args.api_key,
                model=m,
                turns=selected_turns,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                timeout_s=args.timeout_s,
                use_fallback=not args.no_fallback,
            )
        )

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "suite": "kv_multiturn_coding_v2" if len(selected_turns) > 12 else "kv_multiturn_coding_v1",
        "base_url": args.base_url,
        "turns": len(selected_turns),
        "fallback_enabled": not args.no_fallback,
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
