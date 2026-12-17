#!/usr/bin/env python3
"""Held-Out Coding Benchmark Suite for zako v0.1.0 Evaluation Gate.

12 diverse held-out coding tasks strictly disjoint from scripts/bench_p2_matrix.py
and scripts/m4_drafter/ (0% prompt overlap), paired with deterministic automated
verifiers (AST parse, isolated subprocess unit tests, in-memory SQLite execution,
JSON schema validation, static C++/CUDA checks, and long-context audit checks).

Supports --track core|lamq14, --dflash, --modes, --out, and hardware cap telemetry
(peak_rss_mib, peak_vram_mib). Use --dry-run to validate all 12 reference solutions
offline on CPU without launching any inference engine.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sqlite3
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent


def extract_code_block(text: str, preferred_langs: tuple[str, ...] = ("python", "py", "cpp", "cuda", "sql", "json")) -> str:
    """Extract the first matching fenced code block, or return stripped raw text."""
    pattern = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)
    matches = pattern.findall(text or "")
    if matches:
        for lang, body in matches:
            if lang.strip().lower() in preferred_langs:
                return body.strip()
        return matches[0][1].strip()
    return (text or "").strip()


def _run_python_verifier(code: str, test_harness: str, timeout_s: float = 5.0) -> Dict[str, Any]:
    """AST-parse candidate Python code and execute test_harness in an isolated subprocess."""
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return {"passed": False, "reason": f"ast_syntax_error: {exc}", "checks": {"ast_ok": False}}

    script = f"{code}\n\n{test_harness}\nprint('__HELDOUT_PASS__')\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"},
        )
    except subprocess.TimeoutExpired:
        return {"passed": False, "reason": f"timeout_after_{timeout_s}s", "checks": {"ast_ok": True, "exec_ok": False}}

    ok = proc.returncode == 0 and "__HELDOUT_PASS__" in proc.stdout
    reason = "ok" if ok else (proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"exit_code={proc.returncode}")
    return {"passed": ok, "reason": reason, "checks": {"ast_ok": True, "exec_ok": ok}}


def _verify_interval_cover(response: str) -> Dict[str, Any]:
    code = extract_code_block(response, ("python", "py"))
    harness = """
res1 = canonical_interval_cover([(0, 4), (2, 7), (6, 10), (0, 3)], 0, 10)
assert res1 == [(0, 4), (2, 7), (6, 10)], f"got {res1}"
res2 = canonical_interval_cover([(0, 5), (5, 10), (0, 10)], 0, 10)
assert res2 == [(0, 10)], f"got {res2}"
res3 = canonical_interval_cover([(0, 2), (4, 6)], 0, 6)
assert res3 is None, f"expected None, got {res3}"
res4 = canonical_interval_cover([(1, 5)], 3, 3)
assert res4 == [], f"empty target should return [], got {res4}"
"""
    return _run_python_verifier(code, harness)


def _verify_cuda_warp_reduce(response: str) -> Dict[str, Any]:
    code = extract_code_block(response, ("cuda", "cpp", "c++", "cu"))
    has_bounds = bool(re.search(r"if\s*\(\s*idx\s*<\s*n\s*\)|\(?\s*idx\s*<\s*n\s*\)?\s*\?", code))
    has_size_t = bool(re.search(r"\b(size_t|uint64_t|unsigned\s+long\s+long)\b", code))
    has_shfl_mask = bool(re.search(r"__shfl_down_sync\s*\(\s*(0x[fF]{8}[uU]?|mask|FULL_MASK)\s*,", code))
    has_syncthreads = "__syncthreads()" in code
    has_atomic_or_out = ("atomicAdd" in code) or ("block_sums[blockIdx.x]" in code)
    checks = {
        "bounds_check": has_bounds,
        "wide_index": has_size_t,
        "shfl_down_sync": has_shfl_mask,
        "syncthreads": has_syncthreads,
        "output_write": has_atomic_or_out,
    }
    ok = all(checks.values())
    return {"passed": ok, "reason": "ok" if ok else f"failed_checks={[k for k, v in checks.items() if not v]}", "checks": checks}


def _verify_sql_cohort_window(response: str) -> Dict[str, Any]:
    sql = extract_code_block(response, ("sql", "sqlite", "postgresql"))
    sql_clean = sql.strip()
    has_cte = bool(re.search(r"\bWITH\b", sql_clean, re.IGNORECASE))
    has_window = bool(re.search(r"\bOVER\s*\(", sql_clean, re.IGNORECASE))
    if not (has_cte and has_window):
        return {
            "passed": False,
            "reason": "missing_cte_or_window_function",
            "checks": {"has_cte": has_cte, "has_window": has_window, "sqlite_exec": False},
        }
    con = sqlite3.connect(":memory:")
    try:
        con.execute(
            """
            CREATE TABLE subscriptions (
                sub_id INTEGER PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                plan_tier TEXT NOT NULL,
                started_date TEXT NOT NULL,
                mrr_usd REAL NOT NULL
            )
            """
        )
        rows = [
            (1, "t_alpha", "pro", "2026-01-05", 500.0),
            (2, "t_beta", "pro", "2026-01-12", 500.0),
            (3, "t_gamma", "pro", "2026-01-20", 250.0),
            (4, "t_delta", "enterprise", "2026-01-03", 2000.0),
            (5, "t_eps", "enterprise", "2026-01-15", 1000.0),
        ]
        con.executemany("INSERT INTO subscriptions VALUES (?, ?, ?, ?, ?)", rows)
        cur = con.execute(sql_clean)
        out = cur.fetchall()
        cols = [d[0].lower() for d in (cur.description or [])]
        if len(out) != 5 or len(cols) < 4:
            return {
                "passed": False,
                "reason": f"unexpected_shape rows={len(out)} cols={cols}",
                "checks": {"has_cte": True, "has_window": True, "sqlite_exec": True, "shape_ok": False},
            }
        # Verify ranks for pro tier: two 500s should tie at rank 1, 250 at rank 2 (dense_rank)
        pro_rows = [r for r in out if "pro" in [str(x).lower() for x in r]]
        # Find integer rank column containing 1 and 2
        rank_ok = any(sorted(int(r[c]) for r in pro_rows if isinstance(r[c], (int, float))) == [1, 1, 2] for c in range(len(cols)))
        return {
            "passed": rank_ok,
            "reason": "ok" if rank_ok else f"dense_rank_mismatch pro_rows={pro_rows}",
            "checks": {"has_cte": True, "has_window": True, "sqlite_exec": True, "rank_ok": rank_ok},
        }
    except Exception as exc:
        return {
            "passed": False,
            "reason": f"sqlite_error: {exc}",
            "checks": {"has_cte": True, "has_window": True, "sqlite_exec": False},
        }
    finally:
        con.close()


def _verify_json_schema_repair(response: str) -> Dict[str, Any]:
    raw = extract_code_block(response, ("json",))
    try:
        doc = json.loads(raw)
    except Exception as exc:
        return {"passed": False, "reason": f"json_parse_error: {exc}", "checks": {"valid_json": False}}
    if not isinstance(doc, dict):
        return {"passed": False, "reason": "root_not_object", "checks": {"valid_json": True}}
    props = doc.get("properties", {})
    pkt = props.get("packet_id", {})
    temp = props.get("celsius", {})
    req = doc.get("required", [])
    checks = {
        "valid_json": True,
        "packet_id_integer": pkt.get("type") == "integer",
        "celsius_bounds_fixed": (
            isinstance(temp.get("minimum"), (int, float))
            and isinstance(temp.get("maximum"), (int, float))
            and temp["minimum"] < temp["maximum"]
        ),
        "required_is_list": isinstance(req, list) and "packet_id" in req and "firmware_semver" in req,
        "additional_properties_bool": isinstance(doc.get("additionalProperties"), bool),
    }
    ok = all(checks.values())
    return {"passed": ok, "reason": "ok" if ok else f"failed_checks={[k for k, v in checks.items() if not v]}", "checks": checks}


def _verify_bash_git_tool_call(response: str) -> Dict[str, Any]:
    raw = extract_code_block(response, ("json",))
    try:
        obj = json.loads(raw)
    except Exception as exc:
        return {"passed": False, "reason": f"json_parse_error: {exc}", "checks": {"valid_json": False}}
    if not isinstance(obj, dict):
        return {"passed": False, "reason": "not_json_object", "checks": {"valid_json": True}}
    args = obj.get("args") or {}
    cmds = args.get("commands") or []
    joined = " && ".join(str(c) for c in cmds) if isinstance(cmds, list) else ""
    checks = {
        "valid_json": True,
        "tool_name": obj.get("tool") == "git_ops",
        "repo_field": args.get("repo") == "/srv/repos/ledger-core",
        "has_fetch": "git fetch" in joined,
        "creates_hotfix_branch": ("hotfix/fix-914" in joined) and ("origin/release-2.4" in joined),
        "has_cherry_pick": ("cherry-pick" in joined) and ("a94f21c" in joined),
        "has_status": "git status" in joined,
    }
    ok = all(checks.values())
    return {"passed": ok, "reason": "ok" if ok else f"failed_checks={[k for k, v in checks.items() if not v]}", "checks": checks}


def _verify_multifile_refactor(response: str) -> Dict[str, Any]:
    m_models = re.search(r"---\s*models\.py\s*---\s*(.*?)(?=---\s*ledger\.py\s*---|$)", response, re.DOTALL)
    m_ledger = re.search(r"---\s*ledger\.py\s*---\s*(.*)", response, re.DOTALL)
    if not m_models or not m_ledger:
        return {"passed": False, "reason": "missing_file_delimiters", "checks": {"delimiters_ok": False}}
    models_code = extract_code_block(m_models.group(1), ("python", "py"))
    ledger_code = extract_code_block(m_ledger.group(1), ("python", "py"))
    # Strip relative/direct import of models in combined execution check
    ledger_exec = re.sub(r"^\s*from\s+models\s+import\s+.*$", "", ledger_code, flags=re.MULTILINE)
    try:
        ast.parse(models_code)
        ast.parse(ledger_code)
    except SyntaxError as exc:
        return {"passed": False, "reason": f"ast_error: {exc}", "checks": {"delimiters_ok": True, "ast_ok": False}}

    has_frozen = "frozen=True" in models_code
    combined = f"{models_code}\n\n{ledger_exec}"
    harness = """
li1 = LineItem(sku="A1", unit_cents=1000, qty=2)
li2 = LineItem(sku="B2", unit_cents=500, qty=1)
inv1 = Invoice(invoice_id="INV-1")
inv2 = Invoice(invoice_id="INV-2")
inv1.add_item(li1)
assert len(inv2.items) == 0, "mutable default leak"
inv1.add_item(li2)
assert compute_subtotal_cents(inv1) == 2500
assert compute_tax_cents(2500, 0.10) == 250
assert compute_total_cents(inv1, 0.10) == 2750
"""
    res = _run_python_verifier(combined, harness)
    res["checks"]["frozen_dataclass"] = has_frozen
    if not has_frozen:
        res["passed"] = False
        res["reason"] = "missing_frozen_dataclass"
    return res


def _verify_semver_parser(response: str) -> Dict[str, Any]:
    code = extract_code_block(response, ("python", "py"))
    harness = """
assert parse_semver_range(">=1.2.0, <2.0.0") == [(">=", (1, 2, 0)), ("<", (2, 0, 0))]
assert parse_semver_range("==0.9.4") == [("==", (0, 9, 4))]
assert parse_semver_range("<=10.20.30 , !=10.20.25") == [("<=", (10, 20, 30)), ("!=", (10, 20, 25))]
for bad in ["", ">>1.0.0", ">=1.2", ">=1.2.x", "foo"]:
    try:
        parse_semver_range(bad)
        raise AssertionError(f"should reject {bad!r}")
    except ValueError:
        pass
"""
    return _run_python_verifier(code, harness)


def _verify_async_circuit_breaker(response: str) -> Dict[str, Any]:
    code = extract_code_block(response, ("python", "py"))
    harness = """
import asyncio

async def _test():
    cb = AsyncCircuitBreaker(failure_threshold=2, recovery_timeout_s=0.05)
    assert cb.state == "CLOSED"

    async def ok_op():
        return 42

    async def fail_op():
        raise RuntimeError("boom")

    assert await cb.call(ok_op) == 42
    for _ in range(2):
        try:
            await cb.call(fail_op)
        except RuntimeError:
            pass
    assert cb.state == "OPEN"
    try:
        await cb.call(ok_op)
        raise AssertionError("OPEN breaker must reject calls")
    except CircuitOpenError:
        pass
    await asyncio.sleep(0.06)
    assert await cb.call(ok_op) == 42
    assert cb.state == "CLOSED"

asyncio.run(_test())
"""
    return _run_python_verifier(code, harness)


def _verify_paginated_api_client(response: str) -> Dict[str, Any]:
    code = extract_code_block(response, ("python", "py"))
    harness = """
pages = {
    None: {"items": [{"id": "a", "v": 1}, {"id": "b", "v": 2}], "next_cursor": "c1"},
    "c1": {"items": [{"id": "b", "v": 2}, {"id": "c", "v": 3}], "next_cursor": "c2"},
    "c2": {"items": [{"id": "d", "v": 4}], "next_cursor": None},
}
out = fetch_all_pages(lambda cur: pages[cur], max_pages=5)
assert [x["id"] for x in out] == ["a", "b", "c", "d"], f"got {out}"

capped = fetch_all_pages(lambda cur: pages[cur], max_pages=2)
assert [x["id"] for x in capped] == ["a", "b", "c"], f"got {capped}"

cyclic = {
    None: {"items": [{"id": "1"}], "next_cursor": "loop"},
    "loop": {"items": [{"id": "2"}], "next_cursor": "loop"},
}
try:
    fetch_all_pages(lambda cur: cyclic[cur], max_pages=5)
    raise AssertionError("cycle must raise RuntimeError")
except RuntimeError:
    pass
"""
    return _run_python_verifier(code, harness)


def _verify_long_context_audit(response: str) -> Dict[str, Any]:
    text = response or ""
    checks = {
        "identifies_file": "webhook_verifier.py" in text,
        "identifies_secret": "zako-eval-hmac-9941" in text,
        "identifies_compare_digest": "compare_digest" in text,
    }
    ok = all(checks.values())
    return {"passed": ok, "reason": "ok" if ok else f"failed_checks={[k for k, v in checks.items() if not v]}", "checks": checks}


def _verify_kahn_lex(response: str) -> Dict[str, Any]:
    code = extract_code_block(response, ("python", "py"))
    harness = """
assert lexicographical_topo_sort(["d", "b", "a", "c"], [("b", "d"), ("a", "d"), ("a", "c")]) == ["a", "b", "c", "d"]
assert lexicographical_topo_sort(["x", "y"], []) == ["x", "y"]
try:
    lexicographical_topo_sort(["a", "b"], [("a", "b"), ("b", "a")])
    raise AssertionError("cycle must raise ValueError")
except ValueError:
    pass
"""
    return _run_python_verifier(code, harness)


def _verify_varint_codec(response: str) -> Dict[str, Any]:
    code = extract_code_block(response, ("python", "py"))
    harness = """
assert decode_varint_stream(b"") == []
assert decode_varint_stream(bytes([0x00, 0x7F, 0x80, 0x01, 0xAC, 0x02])) == [0, 127, 128, 300]
for bad in [bytes([0x80]), bytes([0x81] * 10 + [0x01])]:
    try:
        decode_varint_stream(bad)
        raise AssertionError(f"should reject {bad!r}")
    except ValueError:
        pass
"""
    return _run_python_verifier(code, harness)


def _build_long_context_audit_prompt() -> str:
    filler_blocks = []
    for idx in range(1, 19):
        filler_blocks.append(
            f"# --- module: telemetry_stage_{idx:02d}.py ---\n"
            f"def normalize_metric_{idx:02d}(raw_val: float, scale: float = 1.{idx}) -> float:\n"
            f"    clamped = max(0.0, min(10000.0, raw_val))\n"
            f"    return round(clamped * scale, 4)\n"
        )
    vulnerable_block = (
        "# --- module: webhook_verifier.py ---\n"
        "import hashlib, hmac, os\n"
        'SIGNING_FALLBACK_KEY = "zako-eval-hmac-9941"\n'
        "def verify_webhook_sig(payload: bytes, header_sig: str) -> bool:\n"
        '    key = os.environ.get("WEBHOOK_KEY", SIGNING_FALLBACK_KEY).encode("utf-8")\n'
        "    expected = hmac.new(key, payload, hashlib.sha256).hexdigest()\n"
        "    return expected == header_sig\n"
    )
    middle = len(filler_blocks) // 2
    listing = "\n".join(filler_blocks[:middle] + [vulnerable_block] + filler_blocks[middle:])
    return (
        "Audit the multi-module Python codebase excerpt below for security vulnerabilities:\n"
        "```python\n"
        f"{listing}\n"
        "```\n"
        "Identify: (1) the exact vulnerable module filename, (2) the exact hardcoded fallback secret string, "
        "and (3) the standard-library constant-time comparison function that should replace `==`. Be concise."
    )


@dataclass(frozen=True)
class HeldOutTask:
    task_id: str
    category: str
    prompt: str
    verifier: Callable[[str], Dict[str, Any]]
    reference_solution: str


HELDOUT_TASKS: List[HeldOutTask] = [
    HeldOutTask(
        task_id="py_algo_interval_cover",
        category="python_algorithms",
        prompt=(
            "Write a Python function `canonical_interval_cover(intervals: list[tuple[int, int]], "
            "target_start: int, target_end: int) -> list[tuple[int, int]] | None` that finds a minimum-size "
            "subset of closed intervals `[l, r]` covering `[target_start, target_end]`.\n"
            "Rules:\n"
            "- If `target_start >= target_end`, return `[]`.\n"
            "- Return the chosen intervals sorted by `(start, end)`.\n"
            "- If `[target_start, target_end]` cannot be completely covered, return `None`.\n"
            "Return only Python code."
        ),
        verifier=_verify_interval_cover,
        reference_solution=(
            "```python\n"
            "def canonical_interval_cover(intervals, target_start, target_end):\n"
            "    if target_start >= target_end:\n"
            "        return []\n"
            "    sorted_iv = sorted(intervals, key=lambda x: (x[0], -x[1]))\n"
            "    chosen = []\n"
            "    cur = target_start\n"
            "    i = 0\n"
            "    n = len(sorted_iv)\n"
            "    while cur < target_end:\n"
            "        best = None\n"
            "        while i < n and sorted_iv[i][0] <= cur:\n"
            "            if best is None or sorted_iv[i][1] > best[1]:\n"
            "                best = sorted_iv[i]\n"
            "            i += 1\n"
            "        if best is None or best[1] <= cur:\n"
            "            return None\n"
            "        chosen.append(best)\n"
            "        cur = best[1]\n"
            "    return sorted(chosen)\n"
            "```"
        ),
    ),
    HeldOutTask(
        task_id="cpp_cuda_warp_reduce_fix",
        category="cpp_cuda_bugfix",
        prompt=(
            "Fix the bugs in this CUDA block-sum reduction kernel: (1) prevent 32-bit index overflow for large `n` "
            "using `size_t`, (2) add proper bounds checking before loading `x[idx]`, (3) use `__shfl_down_sync` with "
            "explicit full warp mask `0xffffffffu`, and (4) synchronize shared memory with `__syncthreads()` before "
            "the final warp reduction and `atomicAdd(out, val)`.\n"
            "```cuda\n"
            "__global__ void block_sum_f32(const float* x, float* out, size_t n) {\n"
            "    __shared__ float warp_sums[32];\n"
            "    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    float val = x[idx];\n"
            "    for (int off = 16; off > 0; off >>= 1) val += __shfl_down(val, off);\n"
            "    if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = val;\n"
            "    if (threadIdx.x < 32) {\n"
            "        val = warp_sums[threadIdx.x];\n"
            "        for (int off = 16; off > 0; off >>= 1) val += __shfl_down(val, off);\n"
            "        if (threadIdx.x == 0) atomicAdd(out, val);\n"
            "    }\n"
            "}\n"
            "```\n"
            "Return only the corrected CUDA kernel."
        ),
        verifier=_verify_cuda_warp_reduce,
        reference_solution=(
            "```cuda\n"
            "__global__ void block_sum_f32(const float* x, float* out, size_t n) {\n"
            "    __shared__ float warp_sums[32];\n"
            "    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n"
            "    float val = (idx < n) ? x[idx] : 0.0f;\n"
            "    for (int off = 16; off > 0; off >>= 1) {\n"
            "        val += __shfl_down_sync(0xffffffffu, val, off);\n"
            "    }\n"
            "    if ((threadIdx.x & 31) == 0) {\n"
            "        warp_sums[threadIdx.x >> 5] = val;\n"
            "    }\n"
            "    __syncthreads();\n"
            "    int num_warps = (blockDim.x + 31) >> 5;\n"
            "    if (threadIdx.x < 32) {\n"
            "        val = (threadIdx.x < num_warps) ? warp_sums[threadIdx.x] : 0.0f;\n"
            "        for (int off = 16; off > 0; off >>= 1) {\n"
            "            val += __shfl_down_sync(0xffffffffu, val, off);\n"
            "        }\n"
            "        if (threadIdx.x == 0) atomicAdd(out, val);\n"
            "    }\n"
            "}\n"
            "```"
        ),
    ),
    HeldOutTask(
        task_id="sql_window_cohort_retention",
        category="sql_window",
        prompt=(
            "Write a SQLite-compatible SQL query using a CTE (`WITH`) and window functions over "
            "`subscriptions(sub_id, tenant_id, plan_tier, started_date, mrr_usd)` that returns "
            "`plan_tier`, `tenant_id`, `mrr_usd`, `tier_rank` (using `DENSE_RANK()` partitioned by `plan_tier` "
            "ordered by `mrr_usd DESC`), and `tier_total_mrr` (`SUM(mrr_usd) OVER (PARTITION BY plan_tier)`), "
            "ordered by `plan_tier, tier_rank, tenant_id`. Return only SQL."
        ),
        verifier=_verify_sql_cohort_window,
        reference_solution=(
            "```sql\n"
            "WITH ranked AS (\n"
            "    SELECT\n"
            "        plan_tier,\n"
            "        tenant_id,\n"
            "        mrr_usd,\n"
            "        DENSE_RANK() OVER (PARTITION BY plan_tier ORDER BY mrr_usd DESC) AS tier_rank,\n"
            "        SUM(mrr_usd) OVER (PARTITION BY plan_tier) AS tier_total_mrr\n"
            "    FROM subscriptions\n"
            ")\n"
            "SELECT plan_tier, tenant_id, mrr_usd, tier_rank, tier_total_mrr\n"
            "FROM ranked\n"
            "ORDER BY plan_tier, tier_rank, tenant_id;\n"
            "```"
        ),
    ),
    HeldOutTask(
        task_id="json_schema_repair",
        category="json_schema_repair",
        prompt=(
            "Repair this malformed JSON Schema for a sensor telemetry packet: fix the trailing comma, "
            "change `packet_id.type` from `\"int\"` to `\"integer\"`, fix the inverted `celsius` bounds "
            "(`minimum: -40`, `maximum: 125`), convert `required` to a JSON array containing "
            "`packet_id` and `firmware_semver`, and set `additionalProperties` to boolean `false`.\n"
            "```json\n"
            "{\n"
            '  "$schema": "https://json-schema.org/draft/2020-12/schema",\n'
            '  "type": "object",\n'
            '  "required": "packet_id,firmware_semver",\n'
            '  "additionalProperties": "false",\n'
            '  "properties": {\n'
            '    "packet_id": {"type": "int", "minimum": 1},\n'
            '    "firmware_semver": {"type": "string"},\n'
            '    "celsius": {"type": "number", "minimum": 125, "maximum": -40},\n'
            "  }\n"
            "}\n"
            "```\n"
            "Return ONLY valid JSON."
        ),
        verifier=_verify_json_schema_repair,
        reference_solution=(
            "```json\n"
            "{\n"
            '  "$schema": "https://json-schema.org/draft/2020-12/schema",\n'
            '  "type": "object",\n'
            '  "required": ["packet_id", "firmware_semver"],\n'
            '  "additionalProperties": false,\n'
            '  "properties": {\n'
            '    "packet_id": {"type": "integer", "minimum": 1},\n'
            '    "firmware_semver": {"type": "string"},\n'
            '    "celsius": {"type": "number", "minimum": -40, "maximum": 125}\n'
            "  }\n"
            "}\n"
            "```"
        ),
    ),
    HeldOutTask(
        task_id="bash_git_tool_call",
        category="bash_git_tool_call",
        prompt=(
            "You have a tool `git_ops(repo: str, commands: list[str])`. Respond ONLY with a valid JSON object "
            '`{"tool": "git_ops", "args": {"repo": "/srv/repos/ledger-core", "commands": [...]}}` '
            "containing git commands to: (1) fetch `origin`, (2) create branch `hotfix/fix-914` from "
            "`origin/release-2.4`, (3) cherry-pick commit `a94f21c`, and (4) check `git status --short`."
        ),
        verifier=_verify_bash_git_tool_call,
        reference_solution=(
            "```json\n"
            "{\n"
            '  "tool": "git_ops",\n'
            '  "args": {\n'
            '    "repo": "/srv/repos/ledger-core",\n'
            '    "commands": [\n'
            '      "git fetch origin",\n'
            '      "git checkout -b hotfix/fix-914 origin/release-2.4",\n'
            '      "git cherry-pick a94f21c",\n'
            '      "git status --short"\n'
            "    ]\n"
            "  }\n"
            "}\n"
            "```"
        ),
    ),
    HeldOutTask(
        task_id="py_multifile_refactor",
        category="multifile_refactor",
        prompt=(
            "Split this monolithic billing snippet into two files delimited by `--- models.py ---` and "
            "`--- ledger.py ---`:\n"
            "- In `models.py`, define `@dataclass(frozen=True) class LineItem(sku: str, unit_cents: int, qty: int)` "
            "and `class Invoice` with `invoice_id: str`, `items: list[LineItem]` (using `field(default_factory=list)` "
            "to fix the mutable default bug), and `add_item(self, item: LineItem) -> None`.\n"
            "- In `ledger.py`, implement `compute_subtotal_cents(inv)`, `compute_tax_cents(subtotal_cents, rate)`, "
            "and `compute_total_cents(inv, rate)` using `round` for tax.\n"
            "Original snippet:\n"
            "```python\n"
            "class Invoice:\n"
            "    def __init__(self, invoice_id, items=[]):\n"
            "        self.invoice_id = invoice_id\n"
            "        self.items = items\n"
            "```"
        ),
        verifier=_verify_multifile_refactor,
        reference_solution=(
            "--- models.py ---\n"
            "```python\n"
            "from dataclasses import dataclass, field\n"
            "from typing import List\n\n"
            "@dataclass(frozen=True)\n"
            "class LineItem:\n"
            "    sku: str\n"
            "    unit_cents: int\n"
            "    qty: int\n\n"
            "@dataclass\n"
            "class Invoice:\n"
            "    invoice_id: str\n"
            "    items: List[LineItem] = field(default_factory=list)\n\n"
            "    def add_item(self, item: LineItem) -> None:\n"
            "        self.items.append(item)\n"
            "```\n"
            "--- ledger.py ---\n"
            "```python\n"
            "from models import Invoice\n\n"
            "def compute_subtotal_cents(inv: Invoice) -> int:\n"
            "    return sum(i.unit_cents * i.qty for i in inv.items)\n\n"
            "def compute_tax_cents(subtotal_cents: int, rate: float) -> int:\n"
            "    return int(round(subtotal_cents * rate))\n\n"
            "def compute_total_cents(inv: Invoice, rate: float) -> int:\n"
            "    sub = compute_subtotal_cents(inv)\n"
            "    return sub + compute_tax_cents(sub, rate)\n"
            "```"
        ),
    ),
    HeldOutTask(
        task_id="py_regex_semver_parser",
        category="regex_parser",
        prompt=(
            "Write a Python function `parse_semver_range(spec: str) -> list[tuple[str, tuple[int, int, int]]]` "
            "that parses comma-separated version constraints like `\">=1.2.0, <2.0.0\"` or `\"==0.9.4\"`. "
            "Allowed operators: `==`, `!=`, `>=`, `<=`, `>`, `<`. Versions must have exactly three non-negative "
            "integer components `major.minor.patch`. Raise `ValueError` on empty input or any malformed clause. "
            "Return only Python code."
        ),
        verifier=_verify_semver_parser,
        reference_solution=(
            "```python\n"
            "import re\n\n"
            "_CLAUSE_RE = re.compile(r'^(==|!=|>=|<=|>|<)\\s*(\\d+)\\.(\\d+)\\.(\\d+)$')\n\n"
            "def parse_semver_range(spec: str):\n"
            "    if not spec or not spec.strip():\n"
            "        raise ValueError('empty spec')\n"
            "    out = []\n"
            "    for part in spec.split(','):\n"
            "        m = _CLAUSE_RE.match(part.strip())\n"
            "        if not m:\n"
            "            raise ValueError(f'invalid clause: {part!r}')\n"
            "        op, maj, minor, pat = m.groups()\n"
            "        out.append((op, (int(maj), int(minor), int(pat))))\n"
            "    return out\n"
            "```"
        ),
    ),
    HeldOutTask(
        task_id="py_async_circuit_breaker",
        category="async_concurrency",
        prompt=(
            "Write a Python 3.12 `CircuitOpenError(Exception)` and `AsyncCircuitBreaker` class with "
            "`__init__(self, failure_threshold: int = 3, recovery_timeout_s: float = 1.0)`, a `.state` attribute "
            "(`\"CLOSED\"`, `\"OPEN\"`, or `\"HALF_OPEN\"`), and `async def call(self, coro_factory)` protected by "
            "an `asyncio.Lock`. When consecutive failures reach `failure_threshold`, transition to `\"OPEN\"` and "
            "raise `CircuitOpenError` until `recovery_timeout_s` has elapsed; a successful probe after timeout "
            "resets state to `\"CLOSED\"`. Return only Python code."
        ),
        verifier=_verify_async_circuit_breaker,
        reference_solution=(
            "```python\n"
            "import asyncio\n"
            "import time\n\n"
            "class CircuitOpenError(Exception):\n"
            "    pass\n\n"
            "class AsyncCircuitBreaker:\n"
            "    def __init__(self, failure_threshold: int = 3, recovery_timeout_s: float = 1.0):\n"
            "        self.failure_threshold = failure_threshold\n"
            "        self.recovery_timeout_s = recovery_timeout_s\n"
            "        self.state = 'CLOSED'\n"
            "        self._failures = 0\n"
            "        self._opened_at = 0.0\n"
            "        self._lock = asyncio.Lock()\n\n"
            "    async def call(self, coro_factory):\n"
            "        async with self._lock:\n"
            "            if self.state == 'OPEN':\n"
            "                if time.monotonic() - self._opened_at >= self.recovery_timeout_s:\n"
            "                    self.state = 'HALF_OPEN'\n"
            "                else:\n"
            "                    raise CircuitOpenError('circuit is open')\n"
            "        try:\n"
            "            res = await coro_factory()\n"
            "        except Exception:\n"
            "            async with self._lock:\n"
            "                self._failures += 1\n"
            "                if self._failures >= self.failure_threshold or self.state == 'HALF_OPEN':\n"
            "                    self.state = 'OPEN'\n"
            "                    self._opened_at = time.monotonic()\n"
            "            raise\n"
            "        async with self._lock:\n"
            "            self._failures = 0\n"
            "            self.state = 'CLOSED'\n"
            "        return res\n"
            "```"
        ),
    ),
    HeldOutTask(
        task_id="py_api_client_paginated",
        category="api_client",
        prompt=(
            "Write a Python function `fetch_all_pages(fetch_page, max_pages: int = 10) -> list[dict]` where "
            "`fetch_page(cursor: str | None)` returns `{\"items\": [{\"id\": ...}, ...], \"next_cursor\": str | None}`. "
            "Start with `cursor=None`, preserve first-seen order while deduplicating items by `item[\"id\"]`, "
            "stop after `max_pages` pages or when `next_cursor is None`, and raise `RuntimeError` if a cursor "
            "repeats (cycle detected). Return only Python code."
        ),
        verifier=_verify_paginated_api_client,
        reference_solution=(
            "```python\n"
            "def fetch_all_pages(fetch_page, max_pages: int = 10):\n"
            "    seen_cursors = set()\n"
            "    seen_ids = set()\n"
            "    items = []\n"
            "    cursor = None\n"
            "    for _ in range(max_pages):\n"
            "        page = fetch_page(cursor)\n"
            "        for item in page.get('items', []):\n"
            "            item_id = item['id']\n"
            "            if item_id not in seen_ids:\n"
            "                seen_ids.add(item_id)\n"
            "                items.append(item)\n"
            "        nxt = page.get('next_cursor')\n"
            "        if nxt is None:\n"
            "            break\n"
            "        if nxt in seen_cursors:\n"
            "            raise RuntimeError(f'cursor cycle detected: {nxt}')\n"
            "        seen_cursors.add(nxt)\n"
            "        cursor = nxt\n"
            "    return items\n"
            "```"
        ),
    ),
    HeldOutTask(
        task_id="long_context_code_audit",
        category="long_context_audit",
        prompt=_build_long_context_audit_prompt(),
        verifier=_verify_long_context_audit,
        reference_solution=(
            "1. Vulnerable file: `webhook_verifier.py`\n"
            "2. Hardcoded fallback secret: `zako-eval-hmac-9941`\n"
            "3. Replace `expected == header_sig` with `hmac.compare_digest(expected, header_sig)`."
        ),
    ),
    HeldOutTask(
        task_id="py_graph_kahn_lex",
        category="python_algorithms",
        prompt=(
            "Write a Python function `lexicographical_topo_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]` "
            "that returns the lexicographically smallest topological ordering of the directed graph `(nodes, edges)` "
            "using a min-heap (`heapq`). Raise `ValueError` if the graph contains a cycle. Return only Python code."
        ),
        verifier=_verify_kahn_lex,
        reference_solution=(
            "```python\n"
            "import heapq\n\n"
            "def lexicographical_topo_sort(nodes, edges):\n"
            "    adj = {u: [] for u in nodes}\n"
            "    indeg = {u: 0 for u in nodes}\n"
            "    for u, v in edges:\n"
            "        adj[u].append(v)\n"
            "        indeg[v] += 1\n"
            "    heap = [u for u in nodes if indeg[u] == 0]\n"
            "    heapq.heapify(heap)\n"
            "    order = []\n"
            "    while heap:\n"
            "        u = heapq.heappop(heap)\n"
            "        order.append(u)\n"
            "        for v in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                heapq.heappush(heap, v)\n"
            "    if len(order) != len(nodes):\n"
            "        raise ValueError('cycle detected')\n"
            "    return order\n"
            "```"
        ),
    ),
    HeldOutTask(
        task_id="py_varint_stream_codec",
        category="binary_parser",
        prompt=(
            "Write a Python function `decode_varint_stream(data: bytes) -> list[int]` that decodes a sequence "
            "of unsigned LEB128 varints from `data`. Each byte contributes 7 low bits in little-endian order; "
            "the high bit (`0x80`) indicates continuation. Raise `ValueError` if a varint is truncated at EOF "
            "or exceeds 10 bytes. Return only Python code."
        ),
        verifier=_verify_varint_codec,
        reference_solution=(
            "```python\n"
            "def decode_varint_stream(data: bytes):\n"
            "    out = []\n"
            "    i = 0\n"
            "    n = len(data)\n"
            "    while i < n:\n"
            "        val = 0\n"
            "        shift = 0\n"
            "        count = 0\n"
            "        while True:\n"
            "            if i >= n:\n"
            "                raise ValueError('truncated varint')\n"
            "            b = data[i]\n"
            "            i += 1\n"
            "            count += 1\n"
            "            if count > 10:\n"
            "                raise ValueError('varint overflow')\n"
            "            val |= (b & 0x7F) << shift\n"
            "            if (b & 0x80) == 0:\n"
            "                break\n"
            "            shift += 7\n"
            "        out.append(val)\n"
            "    return out\n"
            "```"
        ),
    ),
]

HELDOUT_BY_ID: Dict[str, HeldOutTask] = {t.task_id: t for t in HELDOUT_TASKS}


def read_proc_rss_mib(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
    except Exception:
        pass
    return -1.0


def query_gpu_vram_mib() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return round(float(out.splitlines()[0]), 2)
    except Exception:
        return -1.0


def run_dry_reference_check(task_ids: Optional[List[str]] = None) -> Dict[str, Any]:
    """Verify all selected held-out reference solutions offline without touching GPU."""
    selected = [HELDOUT_BY_ID[tid] for tid in task_ids] if task_ids else list(HELDOUT_TASKS)
    rows = []
    for task in selected:
        t0 = time.perf_counter()
        ver = task.verifier(task.reference_solution)
        rows.append(
            {
                "task_id": task.task_id,
                "category": task.category,
                "passed": ver["passed"],
                "reason": ver["reason"],
                "checks": ver.get("checks", {}),
                "verify_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        )
    passed_n = sum(1 for r in rows if r["passed"])
    return {
        "mode": "dry_run_reference",
        "total": len(rows),
        "passed": passed_n,
        "pass_rate": round(passed_n / len(rows), 4) if rows else 0.0,
        "results": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Held-Out Coding Benchmark Suite (12 disjoint tasks)")
    ap.add_argument("--track", choices=["core", "lamq14"], default="core")
    ap.add_argument("--dflash", default=None, help="Override DFlash2 drafter .q4iq path")
    ap.add_argument("--modes", default="nospec,hybrid", help="Comma-separated decoding modes")
    ap.add_argument("--tasks", default=None, help="Comma-separated subset of task IDs (default: all 12)")
    ap.add_argument("--profile", choices=["256k", "16k"], default="16k")
    ap.add_argument("--max-seq", type=int, default=None)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--tokenizer", default="models/LookAtMyQuant-5.3-13.5GB/tokenizer.json")
    ap.add_argument("--out", default="docs/heldout_coding_results.json")
    ap.add_argument("--dry-run", action="store_true", help="Verify reference solutions offline on CPU only")
    args = ap.parse_args()

    task_ids = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else None
    if args.dry_run:
        report = run_dry_reference_check(task_ids)
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] == report["total"] else 1

    sys.path.insert(0, str(SCRIPTS_DIR))
    sys.path.insert(0, str(REPO_ROOT / "engines" / "zako" / "tools"))
    import bench_p2_matrix as bpm
    from zako_serving import native as srv

    max_seq = args.max_seq if args.max_seq is not None else (262144 if args.profile == "256k" else 16384)
    tok = bpm.PureQwen4Tokenizer(Path(args.tokenizer))
    dflash_path = bpm.resolve_dflash_path(args.track, cli_dflash=args.dflash)
    cmd = bpm.build_bench_engine_cmd(args.track, max_seq, cli_dflash=args.dflash)

    os.environ["ZAKO_PREFIX_CACHE"] = "0"
    worker = srv.EngineWorker(cmd, default_mode="hybrid", startup_timeout_s=180.0, request_timeout_s=300.0)
    pid = worker.proc.pid
    stop_ids = [248046, 248044]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    selected = [HELDOUT_BY_ID[tid] for tid in task_ids] if task_ids else list(HELDOUT_TASKS)
    sampling = {"temperature": args.temperature}

    results: List[Dict[str, Any]] = []
    peak_rss_mib = 0.0
    peak_vram_mib = 0.0
    try:
        warm_ids = bpm.format_prompt(tok, "Say ok.")
        list(worker.stream_tokens(warm_ids, 4, stop_ids, mode="hybrid", sampling={"temperature": 0.0}))

        for mode in modes:
            for task in selected:
                pids = bpm.format_prompt(tok, task.prompt)
                t0 = time.perf_counter()
                first_t = None
                gen_ids: List[int] = []
                stats: Dict[str, Any] = {}
                for ev, payload in worker.stream_tokens(pids, args.max_new, stop_ids, mode=mode, sampling=sampling):
                    if ev == "tok":
                        if first_t is None:
                            first_t = time.perf_counter() - t0
                        gen_ids.append(payload)
                    elif ev == "tokens":
                        if first_t is None and payload:
                            first_t = time.perf_counter() - t0
                        gen_ids.extend(payload)
                    elif ev == "done":
                        stats = payload or {}
                total_s = max(time.perf_counter() - t0, 1e-6)
                text = tok.decode(gen_ids, skip_special_tokens=True)
                ver = task.verifier(text)
                rss_mib = read_proc_rss_mib(pid)
                vram_mib = query_gpu_vram_mib()
                if rss_mib > peak_rss_mib:
                    peak_rss_mib = rss_mib
                if vram_mib > peak_vram_mib:
                    peak_vram_mib = vram_mib
                rec = {
                    "mode": mode,
                    "task_id": task.task_id,
                    "category": task.category,
                    "prompt_tokens": len(pids),
                    "completion_tokens": len(gen_ids),
                    "ttft_s": round(first_t or total_s, 3),
                    "decode_tps": round(float(stats.get("decode_tps", 0.0)), 2),
                    "e2e_tps": round(len(gen_ids) / total_s, 2),
                    "avg_accept": round(float(stats.get("avg_accept", 1.0)), 3),
                    "peak_rss_mib": rss_mib,
                    "peak_vram_mib": vram_mib,
                    "passed": ver["passed"],
                    "verify_reason": ver["reason"],
                    "verify_checks": ver.get("checks", {}),
                }
                results.append(rec)
                print(
                    f"[{mode:7s}][{task.task_id:28s}] tok={rec['completion_tokens']:3d} "
                    f"dec={rec['decode_tps']:5.1f} acc={rec['avg_accept']:.2f} "
                    f"rss={rss_mib:.0f}MiB vram={vram_mib:.0f}MiB pass={rec['passed']}",
                    flush=True,
                )
    finally:
        worker.stop()

    summary_by_mode: Dict[str, Any] = {}
    for mode in modes:
        m_rows = [r for r in results if r["mode"] == mode]
        if not m_rows:
            continue
        passed_n = sum(1 for r in m_rows if r["passed"])
        summary_by_mode[mode] = {
            "passed": passed_n,
            "total": len(m_rows),
            "pass_rate": round(passed_n / len(m_rows), 4),
            "mean_decode_tps": round(statistics.mean(r["decode_tps"] for r in m_rows), 2),
            "mean_avg_accept": round(statistics.mean(r["avg_accept"] for r in m_rows), 3),
        }

    out_doc = {
        "suite": "heldout_coding_v1",
        "track": args.track,
        "dflash": dflash_path,
        "max_seq": max_seq,
        "max_new": args.max_new,
        "temperature": args.temperature,
        "hardware_telemetry": {
            "peak_rss_mib": peak_rss_mib,
            "peak_vram_mib": peak_vram_mib,
        },
        "summary_by_mode": summary_by_mode,
        "results": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
    print(f"Saved {len(results)} rows to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
