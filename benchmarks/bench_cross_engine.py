#!/usr/bin/env python3
"""
Reproducible Matched Cross-Engine Benchmark Suite for Zako (GitHub Issue #2).

Supports cross-engine benchmarking and auditing across:
  - Engines: zako, llama.cpp, vllm, tintero, basalt, strata
  - Hardware contracts (from engines/zako/csrc/core/engine_contracts.hpp):
      * rtx3050-6gb   (sm_86):   VRAM <= 5,050 MiB,  RAM <= 10,000 MiB, threads <= 8
      * rtx5070ti-16gb(sm_120a): VRAM <= 11,412 MiB (70%), RAM <= 10,000 MiB, threads <= 12
      * gb10-30gb     (sm_121a): Unified <= 30,720 MiB, threads <= 8
  - Explicit separation of:
      (a) controlled comparisons (matched quantization, weights, and hardware budget)
      (b) unmatched comparisons (different quantization/weights/budget; never ranked as controlled)
      (c) synthetic lookup workloads (strictly separated from practical workloads)
      (d) speculative modes (nospec, lookup, dflash2, hybrid) and single-stream vs concurrent serving
  - All 8 practical greedy workloads + sampled coding (T > 0) + repeated-turn traces
    + separated synthetic lookup ceiling, each with deterministic output validators.
  - Repeated trials (--trials N, default 3) with p50, p95, mean, std, IQR, and paired
    bootstrap CI + Wilcoxon signed-rank uncertainty between NOSPEC and HYBRID.
  - Full provenance pinning, exact shell command archive, and raw per-trial receipts.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import importlib.util
import json
import math
import os
import platform
import random
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "cross_engine_benchmark_v1"
REPO_ROOT = Path(__file__).resolve().parent.parent

# Canonical metric identities. A trial value only pairs when its declared unit
# matches the unit of the metric it is filed under.
METRIC_UNITS: Dict[str, str] = {
    "fresh_prefill_tps": "tokens/s",
    "cached_prefill_tps": "tokens/s",
    "ttft_ms": "ms",
    "output_tps": "tokens/s",
    "e2e_latency_ms": "ms",
}

SUPPORTED_ENGINES: Tuple[str, ...] = (
    "zako",
    "llama.cpp",
    "vllm",
    "tintero",
    "basalt",
    "strata",
)

SPECULATIVE_MODES: Tuple[str, ...] = ("nospec", "lookup", "dflash2", "hybrid")

PRACTICAL_WORKLOAD_IDS: Tuple[str, ...] = (
    "novel_code",
    "code_edit",
    "tool_call",
    "reasoning",
    "long_needle",
    "bug_fix",
    "multi_tool_json",
    "sql",
)
SAMPLED_WORKLOAD_IDS: Tuple[str, ...] = ("sampled_coding",)
REPEATED_TURN_WORKLOAD_IDS: Tuple[str, ...] = ("repeated_turn_trace",)
SYNTHETIC_WORKLOAD_IDS: Tuple[str, ...] = ("synthetic_lookup_ceiling",)

WORKLOAD_ALIASES: Dict[str, str] = {
    "sql_analytics": "sql",
}

GREEDY_DECODING_PARAMS: Dict[str, Any] = {
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": 0,
    "presence_penalty": 0.0,
    "seed": 42,
}

SAMPLED_DECODING_PARAMS: Dict[str, Any] = {
    "temperature": 0.7,
    "top_p": 0.80,
    "top_k": 20,
    "presence_penalty": 1.5,
    "seed": 42,
}


# ---------------------------------------------------------------------------
# Hardware Contracts (mirrored from engines/zako/csrc/core/engine_contracts.hpp)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HardwareContract:
    profile: str
    sm_arch: str
    max_vram_cap_mib: float
    max_ram_cap_mib: float
    default_vram_mib: float
    max_cpu_threads: int
    unified_memory: bool
    vram_cap_pct: Optional[float] = None
    default_max_seq: int = 262144
    default_max_new: int = 32768
    source: str = "engines/zako/csrc/core/engine_contracts.hpp"


HARDWARE_CONTRACTS: Dict[str, HardwareContract] = {
    "rtx3050-6gb": HardwareContract(
        profile="rtx3050-6gb",
        sm_arch="sm_86",
        max_vram_cap_mib=5050.0,
        max_ram_cap_mib=10000.0,
        default_vram_mib=5050.0,
        max_cpu_threads=8,
        unified_memory=False,
        vram_cap_pct=None,
    ),
    "rtx5070ti-16gb": HardwareContract(
        profile="rtx5070ti-16gb",
        sm_arch="sm_120a",
        max_vram_cap_mib=11412.0,
        max_ram_cap_mib=10000.0,
        default_vram_mib=10850.0,
        max_cpu_threads=12,
        unified_memory=False,
        vram_cap_pct=70.0,
    ),
    "gb10-30gb": HardwareContract(
        profile="gb10-30gb",
        sm_arch="sm_121a",
        max_vram_cap_mib=30720.0,
        max_ram_cap_mib=30720.0,
        default_vram_mib=28672.0,
        max_cpu_threads=8,
        unified_memory=True,
        vram_cap_pct=None,
    ),
}


def _find_nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    for cand in (
        "/usr/lib/wsl/lib/nvidia-smi",
        "/usr/bin/nvidia-smi",
        "/usr/local/nvidia/bin/nvidia-smi",
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None

def resolve_hardware_contract(
    profile: str = "auto",
    gpu_info: Optional[Dict[str, Any]] = None,
) -> HardwareContract:
    key = (profile or "auto").strip().lower()
    if key in ("rtx3050", "rtx3050-6gb", "3050", "sm_86", "sm86", "ampere"):
        return HARDWARE_CONTRACTS["rtx3050-6gb"]
    if key in ("rtx5070ti", "rtx5070ti-16gb", "5070ti", "sm_120a", "sm_120", "sm120", "blackwell"):
        return HARDWARE_CONTRACTS["rtx5070ti-16gb"]
    if key in ("gb10", "gb10-30gb", "dgx", "spark", "sm_121a", "sm_121", "sm121", "30gb"):
        return HARDWARE_CONTRACTS["gb10-30gb"]
    if key != "auto":
        raise ValueError(
            f"Unknown hardware profile: {profile!r}. "
            f"Valid: auto, rtx3050-6gb, rtx5070ti-16gb, gb10-30gb"
        )

    info = gpu_info or {}
    name = str(info.get("name") or "").lower()
    cc = str(info.get("compute_capability") or "").lower()
    vram = float(info.get("vram_total_mib") or 0.0)
    integrated = bool(info.get("integrated", False))

    if integrated or "gb10" in name or "12.1" in cc or "sm_121" in cc:
        return HARDWARE_CONTRACTS["gb10-30gb"]
    if "5070" in name or "12.0" in cc or "sm_120" in cc or vram >= 12288.0:
        return HARDWARE_CONTRACTS["rtx5070ti-16gb"]
    return HARDWARE_CONTRACTS["rtx3050-6gb"]


def check_budget_compliance(
    peak_vram_mib: Optional[float],
    peak_host_rss_mib: Optional[float],
    contract: HardwareContract,
    vram_total_mib: Optional[float] = None,
    require_telemetry: bool = True,
    observed_gpu_vram_mib: Optional[float] = None,
) -> Dict[str, Any]:
    """Fail-closed hardware budget compliance check against engine_contracts.hpp caps."""
    violations: List[str] = []

    if contract.unified_memory:
        vals = [v for v in (peak_vram_mib, peak_host_rss_mib) if v is not None and v >= 0]
        if not vals:
            if require_telemetry:
                violations.append("missing_unified_memory_telemetry")
            vram_ok = not require_telemetry
            ram_ok = not require_telemetry
        else:
            combined_peak = max(vals)
            ok = combined_peak <= contract.max_vram_cap_mib
            if not ok:
                violations.append(
                    f"unified_memory_exceeded:{combined_peak:.1f}>{contract.max_vram_cap_mib:.1f}"
                )
            vram_ok = ok
            ram_ok = ok
    else:
        if peak_vram_mib is None or peak_vram_mib < 0:
            vram_ok = not require_telemetry
            if require_telemetry:
                violations.append("missing_vram_telemetry")
        else:
            vram_ok = peak_vram_mib <= contract.max_vram_cap_mib
            if not vram_ok:
                violations.append(
                    f"vram_cap_exceeded:{peak_vram_mib:.1f}>{contract.max_vram_cap_mib:.1f}"
                )
            if (
                contract.vram_cap_pct is not None
                and vram_total_mib is not None
                and vram_total_mib > 0
            ):
                pct = (peak_vram_mib / vram_total_mib) * 100.0
                if pct > contract.vram_cap_pct:
                    vram_ok = False
                    violations.append(
                        f"vram_pct_cap_exceeded:{pct:.2f}%>{contract.vram_cap_pct:.2f}%"
                    )

        if peak_host_rss_mib is None or peak_host_rss_mib < 0:
            ram_ok = not require_telemetry
            if require_telemetry:
                violations.append("missing_ram_telemetry")
        else:
            ram_ok = peak_host_rss_mib <= contract.max_ram_cap_mib
            if not ram_ok:
                violations.append(
                    f"ram_cap_exceeded:{peak_host_rss_mib:.1f}>{contract.max_ram_cap_mib:.1f}"
                )

    return {
        "budget_compliant": bool(vram_ok and ram_ok and not violations),
        "vram_ok": bool(vram_ok),
        "ram_ok": bool(ram_ok),
        "violations": violations,
        "profile": contract.profile,
        "max_vram_cap_mib": contract.max_vram_cap_mib,
        "max_ram_cap_mib": contract.max_ram_cap_mib,
        "unified_memory": contract.unified_memory,
        "observed_gpu_vram_mib": round(observed_gpu_vram_mib, 2) if observed_gpu_vram_mib is not None else None,
    }


# ---------------------------------------------------------------------------
# Workload Corpus & Deterministic Validators
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WorkloadSpec:
    workload_id: str
    category: str          # "practical" | "sampled" | "repeated_turn" | "synthetic_lookup"
    regime: str            # "greedy" | "sampled"
    prompt: str
    max_new: int
    validator_id: str
    turns: Optional[Tuple[str, ...]] = None  # For multi-turn repeated-turn traces
    description: str = ""


def _build_long_needle_prompt() -> str:
    prefix_lines = "\n".join(
        f"[2026-12-01 10:{i // 60:02d}:{i % 60:02d}] worker-{i % 8} heartbeat ok latency_ms={12 + (i * 7) % 31}"
        for i in range(180)
    )
    needle = "[2026-12-01 10:03:01] SECURITY_AUDIT_CODE=ZAKO-86-DELTA-4091 status=VERIFIED"
    suffix_lines = "\n".join(
        f"[2026-12-01 10:{(i + 185) // 60:02d}:{(i + 185) % 60:02d}] worker-{i % 8} heartbeat ok latency_ms={11 + (i * 5) % 29}"
        for i in range(180)
    )
    return (
        "Background logs:\n"
        f"{prefix_lines}\n"
        f"{needle}\n"
        f"{suffix_lines}\n"
        "Question: What is the exact SECURITY_AUDIT_CODE in the logs above? Reply with the code only."
    )


def _build_repeated_turn_prompts() -> Tuple[str, str]:
    shared_context = (
        "You are reviewing a Python cache module `src/lru.py`:\n"
        "```python\n"
        "class LRUCache:\n"
        "    def __init__(self, cap: int):\n"
        "        self.cap = cap\n"
        "        self.d = {}\n"
        "    def get(self, k):\n"
        "        return self.d.get(k)  # BUG: does not mark k as recently used\n"
        "    def put(self, k, v):\n"
        "        if k not in self.d and len(self.d) >= self.cap:\n"
        "            self.d.pop(next(iter(self.d)))\n"
        "        self.d[k] = v\n"
        "```\n"
        + "\n".join(
            f"# Context note {i:02d}: cache shard-{i % 4} target_hit_rate=0.{90 + (i % 9)} ttl_s={60 + i * 5}"
            for i in range(60)
        )
    )
    turn1 = (
        f"{shared_context}\n\n"
        "Turn 1: Briefly identify why `get(k)` causes active keys to be evicted early."
    )
    turn2 = (
        "Turn 2: Now return the complete fixed `LRUCache` class in Python using "
        "`collections.OrderedDict` with `move_to_end` and `popitem(last=False)`."
    )
    return (turn1, turn2)


def build_workload_corpus() -> Dict[str, WorkloadSpec]:
    """Return the canonical deterministic workload corpus (8 practical + sampled + repeated-turn + synthetic)."""
    rt_turns = _build_repeated_turn_prompts()
    specs: List[WorkloadSpec] = [
        # --- 8 Practical Greedy Workloads (aligned with scripts/bench_p2_matrix.py) ---
        WorkloadSpec(
            workload_id="novel_code",
            category="practical",
            regime="greedy",
            prompt=(
                "Implement a lock-free single-producer single-consumer (SPSC) bounded ring buffer in Rust "
                "using std::sync::atomic (AtomicUsize, align(64) padding), MaybeUninit<T>, try_push, try_pop, "
                "and a compact unit test. Be concise."
            ),
            max_new=256,
            validator_id="novel_code",
            description="Rust lock-free SPSC bounded ring buffer",
        ),
        WorkloadSpec(
            workload_id="code_edit",
            category="practical",
            regime="greedy",
            prompt=(
                "Refactor this Python AsyncCache to add an asyncio.Lock for concurrent eviction safety and "
                "return the evicted key from put():\n```python\nimport asyncio, time\nclass AsyncCache:\n"
                "    def __init__(self, cap=128):\n        self.cap = cap\n        self.data = {}\n        self.ts = {}\n"
                "    async def get(self, k):\n        if k in self.data:\n            self.ts[k] = time.time()\n"
                "            return self.data[k]\n        return None\n"
                "    async def put(self, k, v):\n        if len(self.data) >= self.cap:\n"
                "            oldest = min(self.ts, key=self.ts.get)\n            del self.data[oldest]\n            del self.ts[oldest]\n"
                "        self.data[k] = v\n        self.ts[k] = time.time()\n```"
            ),
            max_new=256,
            validator_id="code_edit",
            description="Python AsyncCache refactor with asyncio.Lock",
        ),
        WorkloadSpec(
            workload_id="tool_call",
            category="practical",
            regime="greedy",
            prompt=(
                "You have a tool `get_weather(city: str, unit: str)`. Respond ONLY with a valid JSON object "
                '{"tool": "get_weather", "arguments": {"city": ..., "unit": ...}} to check Tokyo weather in celsius.'
            ),
            max_new=128,
            validator_id="tool_call",
            description="Single structured JSON tool call",
        ),
        WorkloadSpec(
            workload_id="reasoning",
            category="practical",
            regime="greedy",
            prompt=(
                "Directed weighted graph: 0->1(4), 0->2(2), 1->3(5), 2->1(1), 2->3(8), 2->4(10), 3->4(2), 3->5(6), 4->5(3). "
                "Compute the shortest path length from 0 to 5 and list the exact node sequence. Be concise."
            ),
            max_new=256,
            validator_id="reasoning",
            description="Directed weighted graph shortest path",
        ),
        WorkloadSpec(
            workload_id="long_needle",
            category="practical",
            regime="greedy",
            prompt=_build_long_needle_prompt(),
            max_new=64,
            validator_id="long_needle",
            description="Long-context telemetry needle retrieval",
        ),
        WorkloadSpec(
            workload_id="bug_fix",
            category="practical",
            regime="greedy",
            prompt=(
                "Find and fix the two bugs (off-by-one and memory/handle leak) in this C++ helper, and return the fixed function:\n"
                "```cpp\nint sum_file_bytes(const char* path, int max_n) {\n"
                '    FILE* f = fopen(path, "rb");\n'
                "    if (!f) return -1;\n"
                "    unsigned char* buf = new unsigned char[max_n];\n"
                "    size_t n = fread(buf, 1, max_n, f);\n"
                "    int total = 0;\n"
                "    for (size_t i = 0; i <= n; ++i) total += buf[i];\n"
                "    return total;\n}\n```"
            ),
            max_new=256,
            validator_id="bug_fix",
            description="C++ off-by-one and resource leak bug fix",
        ),
        WorkloadSpec(
            workload_id="multi_tool_json",
            category="practical",
            regime="greedy",
            prompt=(
                "Return ONLY a compact JSON array of two tool calls to (1) read `config.toml` and (2) run `cargo test --lib`:\n"
                'Schema: [{"tool": "read_file", "args": {"path": "..."}}, {"tool": "run_cmd", "args": {"cmd": "..."}}]'
            ),
            max_new=128,
            validator_id="multi_tool_json",
            description="Multi-tool JSON array emission",
        ),
        WorkloadSpec(
            workload_id="sql",
            category="practical",
            regime="greedy",
            prompt=(
                "Write a PostgreSQL query using a CTE and window function over `orders(id, customer_id, created_at, amount_cents)` "
                "to return each customer's rolling 7-day spend and rank per day for the last 30 days. Be concise."
            ),
            max_new=256,
            validator_id="sql",
            description="PostgreSQL CTE + window function analytics",
        ),
        # --- Sampled Coding (T > 0) ---
        WorkloadSpec(
            workload_id="sampled_coding",
            category="sampled",
            regime="sampled",
            prompt=(
                "Write a clean, thread-safe Python 3.12 `TokenBucket` rate limiter class using `threading.Lock` "
                "and `time.monotonic` with `allow(tokens: float = 1.0) -> bool` and a compact unit test. "
                "Return valid Python code in a fenced ```python block."
            ),
            max_new=256,
            validator_id="sampled_coding",
            description="Sampled (T>0) thread-safe Python coding task",
        ),
        # --- Repeated-Turn Trace (measures fresh prefill on Turn 1 vs cached prefill on Turn 2) ---
        WorkloadSpec(
            workload_id="repeated_turn_trace",
            category="repeated_turn",
            regime="greedy",
            prompt=rt_turns[0],
            turns=rt_turns,
            max_new=256,
            validator_id="repeated_turn_trace",
            description="Two-turn debugging trace measuring fresh vs cached prefill",
        ),
        # --- Synthetic Lookup Ceiling (strictly separated from practical workloads) ---
        WorkloadSpec(
            workload_id="synthetic_lookup_ceiling",
            category="synthetic_lookup",
            regime="greedy",
            prompt=(
                "Return the exact Python snippet below verbatim, changing ONLY `timeout_s = 30` to `timeout_s = 60`:\n"
                "```python\nclass ServerConfig:\n    host: str = '127.0.0.1'\n    port: int = 8989\n"
                "    workers: int = 4\n    timeout_s: int = 30\n    enable_metrics: bool = False\n"
                "    max_conns: int = 1024\n    keepalive_s: int = 15\n```"
            ),
            max_new=192,
            validator_id="synthetic_lookup_ceiling",
            description="Verbatim copy-edit ceiling (strictly separated from practical aggregates)",
        ),
    ]
    return {s.workload_id: s for s in specs}


def compute_workload_corpus_hash(
    corpus: Optional[Dict[str, WorkloadSpec]] = None,
) -> str:
    """Compute deterministic SHA-256 hash over the canonical workload corpus."""
    items = corpus if corpus is not None else build_workload_corpus()
    canonical = [
        {
            "workload_id": w.workload_id,
            "category": w.category,
            "regime": w.regime,
            "prompt": w.prompt,
            "turns": list(w.turns) if w.turns else None,
            "max_new": w.max_new,
            "validator_id": w.validator_id,
        }
        for _, w in sorted(items.items())
    ]
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _extract_code_block(text: str, lang: Optional[str] = None) -> Optional[str]:
    if lang:
        pat = re.compile(rf"```{re.escape(lang)}\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
        matches = pat.findall(text)
        if matches:
            return max(matches, key=len)
    matches = re.findall(r"```(?:\w+)?\s*\n(.*?)```", text, re.DOTALL)
    if matches:
        return max(matches, key=len)
    return None


def _extract_json_payload(text: str) -> Any:
    raw = text.strip()
    fenced = _extract_code_block(raw, "json")
    candidates = [c for c in (fenced, raw) if c]
    for cand in candidates:
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
    # Fallback: locate outermost {...} or [...]
    for open_ch, close_ch in (("[", "]"), ("{", "}")):
        start = raw.find(open_ch)
        end = raw.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(raw[start : end + 1])
            except json.JSONDecodeError:
                pass
    return None


def validate_workload_output(workload_id: str, text: str) -> Dict[str, Any]:
    """Deterministic per-workload output validator."""
    wid = WORKLOAD_ALIASES.get(workload_id, workload_id)
    body = text or ""

    if wid == "novel_code":
        checks = {
            "has_atomic": "AtomicUsize" in body,
            "has_maybe_uninit": "MaybeUninit" in body,
            "has_try_push": "try_push" in body,
            "has_try_pop": "try_pop" in body,
            "has_fn": "fn " in body,
        }
        passed = all(checks.values())
        return {"passed": passed, "reason": "ok" if passed else f"failed:{checks}", "checks": checks}

    if wid == "code_edit":
        code = _extract_code_block(body, "python") or body
        ast_ok = False
        try:
            ast.parse(code)
            ast_ok = True
        except SyntaxError:
            ast_ok = False
        checks = {
            "python_ast_ok": ast_ok,
            "has_class": "AsyncCache" in code,
            "has_lock": "asyncio.Lock" in code or "Lock(" in code,
            "returns_evicted": ("return " in code and ("oldest" in code or "evicted" in code)),
        }
        passed = all(checks.values())
        return {"passed": passed, "reason": "ok" if passed else f"failed:{checks}", "checks": checks}

    if wid == "tool_call":
        obj = _extract_json_payload(body)
        is_dict = isinstance(obj, dict)
        tool_ok = is_dict and obj.get("tool") == "get_weather"
        args = obj.get("arguments") if is_dict else None
        if not isinstance(args, dict) and is_dict:
            args = obj.get("args")
        city_ok = isinstance(args, dict) and "tokyo" in str(args.get("city", "")).lower()
        unit_ok = isinstance(args, dict) and "celsius" in str(args.get("unit", "")).lower()
        checks = {"valid_json_obj": is_dict, "tool_name": tool_ok, "city_tokyo": city_ok, "unit_celsius": unit_ok}
        passed = all(checks.values())
        return {"passed": passed, "reason": "ok" if passed else f"failed:{checks}", "checks": checks}

    if wid == "reasoning":
        # Ground truth: 0->2(2)->1(3)->3(8)->4(10)->5(13), shortest path = 13
        has_13 = bool(re.search(r"\b13\b", body))
        has_seq = bool(re.search(r"0\s*(?:->|→|,)\s*2\s*(?:->|→|,)\s*1\s*(?:->|→|,)\s*3\s*(?:->|→|,)\s*4\s*(?:->|→|,)\s*5", body))
        checks = {"has_length_13": has_13, "has_node_sequence": has_seq}
        passed = all(checks.values())
        return {"passed": passed, "reason": "ok" if passed else f"failed:{checks}", "checks": checks}

    if wid == "long_needle":
        has_needle = "ZAKO-86-DELTA-4091" in body
        checks = {"exact_needle": has_needle}
        return {"passed": has_needle, "reason": "ok" if has_needle else "missing_needle", "checks": checks}

    if wid == "bug_fix":
        code = _extract_code_block(body, "cpp") or _extract_code_block(body, "c++") or body
        has_lt = bool(re.search(r"i\s*<\s*n", code))
        no_le = not bool(re.search(r"i\s*<=\s*n", code))
        has_fclose = "fclose(" in code
        has_free = any(tok in code for tok in ("delete[]", "delete []", "std::vector", "unique_ptr"))
        checks = {"off_by_one_fixed": has_lt and no_le, "closes_file": has_fclose, "frees_buffer": has_free}
        passed = all(checks.values())
        return {"passed": passed, "reason": "ok" if passed else f"failed:{checks}", "checks": checks}

    if wid == "multi_tool_json":
        arr = _extract_json_payload(body)
        is_list = isinstance(arr, list) and len(arr) == 2
        c1 = False
        c2 = False
        if is_list:
            e0, e1 = arr[0], arr[1]
            if isinstance(e0, dict):
                a0 = e0.get("args") or e0.get("arguments") or {}
                c1 = e0.get("tool") == "read_file" and isinstance(a0, dict) and "config.toml" in str(a0.get("path", ""))
            if isinstance(e1, dict):
                a1 = e1.get("args") or e1.get("arguments") or {}
                c2 = e1.get("tool") == "run_cmd" and isinstance(a1, dict) and "cargo test --lib" in str(a1.get("cmd", ""))
        checks = {"valid_json_array_len2": is_list, "read_config_toml": c1, "run_cargo_test": c2}
        passed = all(checks.values())
        return {"passed": passed, "reason": "ok" if passed else f"failed:{checks}", "checks": checks}

    if wid == "sql":
        upper = body.upper()
        checks = {
            "has_cte_with": bool(re.search(r"\bWITH\b", upper)),
            "has_window_over": bool(re.search(r"\bOVER\s*\(", upper)),
            "has_rank_fn": bool(re.search(r"\b(DENSE_RANK|RANK|ROW_NUMBER)\s*\(", upper)),
            "references_orders": bool(re.search(r"\bORDERS\b", upper)),
        }
        passed = all(checks.values())
        return {"passed": passed, "reason": "ok" if passed else f"failed:{checks}", "checks": checks}

    if wid == "sampled_coding":
        code = _extract_code_block(body, "python") or body
        ast_ok = False
        try:
            ast.parse(code)
            ast_ok = True
        except SyntaxError:
            ast_ok = False
        checks = {
            "python_ast_ok": ast_ok,
            "has_token_bucket": "TokenBucket" in code,
            "has_lock": "Lock" in code,
            "has_allow": "def allow" in code,
        }
        passed = all(checks.values())
        return {"passed": passed, "reason": "ok" if passed else f"failed:{checks}", "checks": checks}

    if wid == "repeated_turn_trace":
        code = _extract_code_block(body, "python") or body
        ast_ok = False
        try:
            ast.parse(code)
            ast_ok = True
        except SyntaxError:
            ast_ok = False
        checks = {
            "python_ast_ok": ast_ok,
            "has_lru_class": "LRUCache" in code,
            "has_ordered_dict_or_move": ("OrderedDict" in code or "move_to_end" in code),
        }
        passed = all(checks.values())
        return {"passed": passed, "reason": "ok" if passed else f"failed:{checks}", "checks": checks}

    if wid == "synthetic_lookup_ceiling":
        checks = {
            "has_server_config": "class ServerConfig" in body,
            "updated_timeout_60": bool(re.search(r"timeout_s\s*(?::\s*int)?\s*=\s*60", body)),
            "no_old_timeout_30": not bool(re.search(r"timeout_s\s*(?::\s*int)?\s*=\s*30", body)),
            "preserved_keepalive": "keepalive_s" in body and "15" in body,
        }
        passed = all(checks.values())
        return {"passed": passed, "reason": "ok" if passed else f"failed:{checks}", "checks": checks}

    return {"passed": False, "reason": f"unknown_workload:{wid}", "checks": {}}


# Canonical fixture outputs used ONLY in --mode dry-run to validate the pipeline & validators
DRY_RUN_FIXTURE_OUTPUTS: Dict[str, str] = {
    "novel_code": (
        "```rust\nuse std::mem::MaybeUninit;\nuse std::sync::atomic::{AtomicUsize, Ordering};\n"
        "#[repr(align(64))] struct Pad(AtomicUsize);\n"
        "pub struct SpscRing<T, const N: usize> { buf: [MaybeUninit<T>; N], head: Pad, tail: Pad }\n"
        "impl<T, const N: usize> SpscRing<T, N> {\n"
        "    pub fn try_push(&self, _v: T) -> Result<(), T> { Ok(()) }\n"
        "    pub fn try_pop(&self) -> Option<T> { None }\n"
        "}\n```"
    ),
    "code_edit": (
        "```python\nimport asyncio, time\nclass AsyncCache:\n"
        "    def __init__(self, cap=128):\n"
        "        self.cap = cap\n        self.data = {}\n        self.ts = {}\n        self._lock = asyncio.Lock()\n"
        "    async def get(self, k):\n"
        "        async with self._lock:\n"
        "            if k in self.data:\n                self.ts[k] = time.time()\n                return self.data[k]\n"
        "            return None\n"
        "    async def put(self, k, v):\n"
        "        async with self._lock:\n"
        "            evicted = None\n"
        "            if len(self.data) >= self.cap:\n"
        "                evicted = min(self.ts, key=self.ts.get)\n"
        "                del self.data[evicted]\n                del self.ts[evicted]\n"
        "            self.data[k] = v\n            self.ts[k] = time.time()\n            return evicted\n```"
    ),
    "tool_call": '{"tool": "get_weather", "arguments": {"city": "Tokyo", "unit": "celsius"}}',
    "reasoning": "Shortest path length is 13 via 0 -> 2 -> 1 -> 3 -> 4 -> 5.",
    "long_needle": "ZAKO-86-DELTA-4091",
    "bug_fix": (
        "```cpp\nint sum_file_bytes(const char* path, int max_n) {\n"
        '    FILE* f = fopen(path, "rb");\n'
        "    if (!f) return -1;\n"
        "    unsigned char* buf = new unsigned char[max_n];\n"
        "    size_t n = fread(buf, 1, max_n, f);\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < n; ++i) total += buf[i];\n"
        "    delete[] buf;\n"
        "    fclose(f);\n"
        "    return total;\n}\n```"
    ),
    "multi_tool_json": '[{"tool": "read_file", "args": {"path": "config.toml"}}, {"tool": "run_cmd", "args": {"cmd": "cargo test --lib"}}]',
    "sql": (
        "```sql\nWITH daily AS (\n"
        "  SELECT customer_id, DATE(created_at) AS day, SUM(amount_cents) AS spend\n"
        "  FROM orders WHERE created_at >= NOW() - INTERVAL '30 days' GROUP BY 1, 2\n"
        "), rolling AS (\n"
        "  SELECT customer_id, day, SUM(spend) OVER (PARTITION BY customer_id ORDER BY day RANGE BETWEEN INTERVAL '6 days' PRECEDING AND CURRENT ROW) AS spend_7d\n"
        "  FROM daily\n"
        ")\nSELECT customer_id, day, spend_7d, DENSE_RANK() OVER (PARTITION BY day ORDER BY spend_7d DESC) AS rnk FROM rolling;\n```"
    ),
    "sampled_coding": (
        "```python\nimport threading, time\nclass TokenBucket:\n"
        "    def __init__(self, rate: float, capacity: float):\n"
        "        self.rate = rate\n        self.capacity = capacity\n        self.tokens = capacity\n"
        "        self.last = time.monotonic()\n        self._lock = threading.Lock()\n"
        "    def allow(self, tokens: float = 1.0) -> bool:\n"
        "        with self._lock:\n"
        "            now = time.monotonic()\n"
        "            self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)\n"
        "            self.last = now\n"
        "            if self.tokens >= tokens:\n                self.tokens -= tokens\n                return True\n"
        "            return False\n```"
    ),
    "repeated_turn_trace": (
        "```python\nfrom collections import OrderedDict\nclass LRUCache:\n"
        "    def __init__(self, cap: int):\n        self.cap = cap\n        self.d = OrderedDict()\n"
        "    def get(self, k):\n"
        "        if k not in self.d:\n            return None\n"
        "        self.d.move_to_end(k)\n        return self.d[k]\n"
        "    def put(self, k, v):\n"
        "        self.d[k] = v\n        self.d.move_to_end(k)\n"
        "        if len(self.d) > self.cap:\n            self.d.popitem(last=False)\n```"
    ),
    "synthetic_lookup_ceiling": (
        "```python\nclass ServerConfig:\n    host: str = '127.0.0.1'\n    port: int = 8989\n"
        "    workers: int = 4\n    timeout_s: int = 60\n    enable_metrics: bool = False\n"
        "    max_conns: int = 1024\n    keepalive_s: int = 15\n```"
    ),
}


# ---------------------------------------------------------------------------
# Statistics: Dispersion (p50, p95, mean, std, IQR) & Paired CI / Wilcoxon
# ---------------------------------------------------------------------------

def percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolation percentile for pct in [0, 100]."""
    if not values:
        raise ValueError("percentile requires a non-empty sequence")
    s = sorted(float(v) for v in values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] + (s[c] - s[f]) * (k - f)


def compute_dispersion_stats(values: Sequence[Optional[float]]) -> Dict[str, Optional[float]]:
    """Compute n, mean, std, p50, p95, iqr, min, max over non-None numeric values."""
    clean = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not clean:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "p50": None,
            "p95": None,
            "iqr": None,
            "min": None,
            "max": None,
        }
    p25 = percentile(clean, 25.0)
    p50 = percentile(clean, 50.0)
    p75 = percentile(clean, 75.0)
    p95 = percentile(clean, 95.0)
    std = statistics.stdev(clean) if len(clean) >= 2 else 0.0
    return {
        "n": len(clean),
        "mean": round(statistics.mean(clean), 4),
        "std": round(std, 4),
        "p50": round(p50, 4),
        "p95": round(p95, 4),
        "iqr": round(p75 - p25, 4),
        "min": round(min(clean), 4),
        "max": round(max(clean), 4),
    }


def _trial_identity(
    receipt: Dict[str, Any], corpus_sha256: str, mode: str
) -> Optional[Tuple[str, int]]:
    """Identity (workload, trial) for a receipt in this corpus/mode, else None."""
    workload_id = receipt.get("workload_id")
    trial = receipt.get("trial")
    if workload_id is None or trial is None:
        return None
    rec_corpus = receipt.get("corpus_sha256") or receipt.get("workload_corpus_sha256")
    # An empty requested corpus is a wildcard: legacy receipts carry no corpus at all.
    if corpus_sha256 and rec_corpus is not None and rec_corpus != corpus_sha256:
        return None
    rec_mode = receipt.get("spec_mode", receipt.get("mode"))
    if rec_mode is not None and rec_mode != mode:
        return None
    # Convert only after scoping so a malformed trial cannot poison unrelated modes.
    try:
        trial = int(trial)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid trial index: {trial!r}") from exc
    return (str(workload_id), trial)


def _validated_trial_metrics(
    receipts: Sequence[Dict[str, Any]],
    *,
    corpus_sha256: str,
    mode: str,
    metric_units: Dict[str, str],
) -> Dict[Tuple[str, int], Dict[str, float]]:
    """Index validated finite metrics per (workload, trial); reject duplicate identities."""
    index: Dict[Tuple[str, int], Dict[str, float]] = {}
    validated_keys: set = set()
    for receipt in receipts:
        key = _trial_identity(receipt, corpus_sha256, mode)
        if key is None:
            continue
        validator = receipt.get("validator")
        validated = (
            receipt.get("status") == "ok"
            and receipt.get("task_passed") is True
            and not (isinstance(validator, dict) and validator.get("passed") is False)
        )
        declared_units = receipt.get("metric_units") or {}
        values: Dict[str, float] = {}
        if validated:
            for metric, unit in metric_units.items():
                declared_unit = declared_units.get(metric)
                if declared_unit is not None and declared_unit != unit:
                    continue
                raw = receipt.get(metric)
                if raw is None:
                    continue
                try:
                    value = float(raw)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    values[metric] = value
        if key in index:
            # A failed retry of the same identity is not a duplicate: keep the valid one.
            if not validated:
                continue
            if key in validated_keys:
                raise ValueError(
                    f"duplicate trial key for corpus={(corpus_sha256 or 'any')[:12]} mode={mode}: {key[0]}[{key[1]}]"
                )
        index[key] = values
        if validated:
            validated_keys.add(key)
    return index


def pair_validated_trials(
    baseline: Sequence[Dict[str, Any]],
    treatment: Sequence[Dict[str, Any]],
    *,
    corpus_sha256: str,
    baseline_mode: str = "nospec",
    treatment_mode: str = "hybrid",
    metric_units: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Pair validated finite trials across two modes, per metric unit.

    Samples must share corpus version, workload and trial; each mode is checked
    separately. Duplicate identities are rejected instead of silently overwritten.
    Metric values are only paired when both sides carry the metric's canonical
    unit. Per-metric counts are independent of input ordering.
    """
    units = dict(METRIC_UNITS if metric_units is None else metric_units)
    if not corpus_sha256:
        corpora = {
            r.get("corpus_sha256") or r.get("workload_corpus_sha256")
            for r in [*baseline, *treatment]
        } - {None}
        if len(corpora) > 1:
            raise ValueError(f"mixed corpora in receipts: {sorted(corpora)}")
    base = _validated_trial_metrics(
        baseline, corpus_sha256=corpus_sha256, mode=baseline_mode, metric_units=units
    )
    treat = _validated_trial_metrics(
        treatment, corpus_sha256=corpus_sha256, mode=treatment_mode, metric_units=units
    )
    shared_keys = sorted(set(base) & set(treat))

    metrics: Dict[str, Any] = {}
    paired_keys: set = set()
    for metric, unit in units.items():
        b_vals: List[float] = []
        t_vals: List[float] = []
        for key in shared_keys:
            if metric in base[key] and metric in treat[key]:
                b_vals.append(base[key][metric])
                t_vals.append(treat[key][metric])
                paired_keys.add(key)
        metrics[metric] = {
            "unit": unit,
            "n_pairs": len(b_vals),
            "baseline": b_vals,
            "treatment": t_vals,
        }

    if not paired_keys:
        return {
            "status": "N/A",
            "na_reason": "no_valid_paired_trials",
            "n_pairs": 0,
            "paired_workloads": [],
            "metrics": metrics,
        }
    return {
        "status": "ok",
        "n_pairs": len(paired_keys),
        "paired_workloads": sorted({key[0] for key in paired_keys}),
        "metrics": metrics,
    }


def paired_bootstrap_ci(
    baseline: Sequence[float],
    treatment: Sequence[float],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """Deterministic paired bootstrap confidence interval for diff and speedup ratio."""
    if len(baseline) != len(treatment):
        raise ValueError(f"Mismatched paired lengths: {len(baseline)} vs {len(treatment)}")
    n = len(baseline)
    if n == 0:
        return {
            "n_pairs": 0,
            "mean_diff": None,
            "median_diff": None,
            "diff_ci_low": None,
            "diff_ci_high": None,
            "speedup_ratio": None,
            "ratio_ci_low": None,
            "ratio_ci_high": None,
            "alpha": alpha,
            "n_resamples": n_resamples,
        }

    b = [float(x) for x in baseline]
    t = [float(x) for x in treatment]
    diffs = [ti - bi for bi, ti in zip(b, t)]
    obs_mean_diff = statistics.mean(diffs)
    obs_median_diff = statistics.median(diffs)
    b_mean = statistics.mean(b)
    obs_ratio = (statistics.mean(t) / b_mean) if abs(b_mean) > 1e-12 else None

    rng = random.Random(seed)
    boot_diffs: List[float] = []
    boot_ratios: List[float] = []
    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        sb = [b[i] for i in idxs]
        st = [t[i] for i in idxs]
        boot_diffs.append(statistics.mean(ti - bi for bi, ti in zip(sb, st)))
        mb = statistics.mean(sb)
        if abs(mb) > 1e-12:
            boot_ratios.append(statistics.mean(st) / mb)

    lo_p = (alpha / 2.0) * 100.0
    hi_p = (1.0 - alpha / 2.0) * 100.0
    return {
        "n_pairs": n,
        "mean_diff": round(obs_mean_diff, 4),
        "median_diff": round(obs_median_diff, 4),
        "diff_ci_low": round(percentile(boot_diffs, lo_p), 4),
        "diff_ci_high": round(percentile(boot_diffs, hi_p), 4),
        "speedup_ratio": round(obs_ratio, 4) if obs_ratio is not None else None,
        "ratio_ci_low": round(percentile(boot_ratios, lo_p), 4) if boot_ratios else None,
        "ratio_ci_high": round(percentile(boot_ratios, hi_p), 4) if boot_ratios else None,
        "alpha": alpha,
        "n_resamples": n_resamples,
    }


def wilcoxon_signed_rank(
    baseline: Sequence[float],
    treatment: Sequence[float],
) -> Dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test (exact for n<=16, normal approx for n>16)."""
    if len(baseline) != len(treatment):
        raise ValueError(f"Mismatched paired lengths: {len(baseline)} vs {len(treatment)}")
    diffs = [float(t) - float(b) for b, t in zip(baseline, treatment)]
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return {
            "n_pairs": len(diffs),
            "n_nonzero": 0,
            "w_plus": 0.0,
            "w_minus": 0.0,
            "w_stat": 0.0,
            "p_value": 1.0,
            "method": "degenerate_zero_diff",
        }

    # Rank absolute differences with average ranks for ties
    indexed = sorted(((abs(d), 1 if d > 0 else -1) for d in nz), key=lambda x: x[0])
    ranks: List[Tuple[float, int]] = []
    tie_sizes: List[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(indexed[j][0] - indexed[i][0]) <= 1e-12:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        tie_sizes.append(j - i)
        for k in range(i, j):
            ranks.append((avg_rank, indexed[k][1]))
        i = j

    w_plus = sum(r for r, s in ranks if s > 0)
    w_minus = sum(r for r, s in ranks if s < 0)
    w_stat = min(w_plus, w_minus)

    if n <= 16:
        # Exact two-sided distribution over all 2^n sign assignments
        rank_vals = [r for r, _ in ranks]
        total_assign = 1 << n
        extreme = 0
        for mask in range(total_assign):
            wp = 0.0
            for bit in range(n):
                if (mask >> bit) & 1:
                    wp += rank_vals[bit]
            wm = sum(rank_vals) - wp
            if min(wp, wm) <= w_stat + 1e-12:
                extreme += 1
        p_val = min(1.0, extreme / total_assign)
        method = "exact"
    else:
        mean_w = n * (n + 1) / 4.0
        tie_corr = sum(t * t * t - t for t in tie_sizes) / 48.0
        var_w = (n * (n + 1) * (2 * n + 1) / 24.0) - tie_corr
        if var_w <= 1e-12:
            p_val = 1.0
        else:
            z = (abs(w_stat - mean_w) - 0.5) / math.sqrt(var_w)
            p_val = math.erfc(max(0.0, z) / math.sqrt(2.0))
        method = "normal_approx"

    return {
        "n_pairs": len(diffs),
        "n_nonzero": n,
        "w_plus": round(w_plus, 4),
        "w_minus": round(w_minus, 4),
        "w_stat": round(w_stat, 4),
        "p_value": round(float(p_val), 6),
        "method": method,
    }


def compare_nospec_vs_hybrid(
    nospec_receipts: Sequence[Dict[str, Any]],
    hybrid_receipts: Sequence[Dict[str, Any]],
    n_resamples: int = 2000,
    seed: int = 42,
    corpus_sha256: str = "",
) -> Dict[str, Any]:
    """Paired bootstrap CI + Wilcoxon signed-rank comparison between NOSPEC and HYBRID."""
    def _comparable(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [r for r in rows if r.get("category") != "synthetic_lookup"]

    paired = pair_validated_trials(
        _comparable(nospec_receipts),
        _comparable(hybrid_receipts),
        corpus_sha256=corpus_sha256,
        baseline_mode="nospec",
        treatment_mode="hybrid",
        metric_units={
            "output_tps": METRIC_UNITS["output_tps"],
            "ttft_ms": METRIC_UNITS["ttft_ms"],
            "e2e_latency_ms": METRIC_UNITS["e2e_latency_ms"],
        },
    )
    if paired["status"] == "N/A":
        return paired

    out_metrics: Dict[str, Any] = {}
    for metric, record in paired["metrics"].items():
        b_vals = record["baseline"]
        t_vals = record["treatment"]
        out_metrics[metric] = {
            "unit": record["unit"],
            "n_pairs": record["n_pairs"],
            "bootstrap": paired_bootstrap_ci(b_vals, t_vals, n_resamples=n_resamples, seed=seed),
            "wilcoxon": wilcoxon_signed_rank(b_vals, t_vals),
        }

    return {
        "status": "ok",
        "n_pairs": paired["n_pairs"],
        "paired_workloads": paired["paired_workloads"],
        "metrics": out_metrics,
    }


# ---------------------------------------------------------------------------
# Provenance & Environment Pinning
# ---------------------------------------------------------------------------

def _run_cmd_text(cmd: Sequence[str], cwd: Optional[Path] = None, timeout: float = 5.0) -> Optional[str]:
    env = os.environ.copy()
    env["PATH"] = "/usr/lib/wsl/lib:/usr/local/cuda/bin:" + env.get("PATH", "")
    try:
        out = subprocess.check_output(
            list(cmd),
            cwd=str(cwd) if cwd else None,
            env=env,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
        )
        return out.strip()
    except Exception:
        return None


def collect_git_provenance(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    commit = _run_cmd_text(["git", "rev-parse", "HEAD"], cwd=repo_root)
    branch = _run_cmd_text(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root)
    dirty_out = _run_cmd_text(["git", "status", "--porcelain"], cwd=repo_root)
    return {
        "commit": commit or "unknown",
        "branch": branch or "unknown",
        "dirty": bool(dirty_out) if dirty_out is not None else None,
    }


def collect_gpu_provenance() -> Dict[str, Any]:
    fields = (
        "name,driver_version,compute_cap,memory.total,"
        "clocks.max.graphics,clocks.max.memory,power.limit"
    )
    raw = _run_cmd_text(
        [(_find_nvidia_smi() or "nvidia-smi"), f"--query-gpu={fields}", "--format=csv,noheader,nounits"]
    )
    cuda_ver = None
    smi_head = _run_cmd_text(["nvidia-smi"])
    if smi_head:
        m = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", smi_head)
        if m:
            cuda_ver = m.group(1)
    if not cuda_ver:
        nvcc = _run_cmd_text(["nvcc", "--version"])
        if nvcc:
            m = re.search(r"release\s+([0-9]+\.[0-9]+)", nvcc)
            if m:
                cuda_ver = m.group(1)

    if not raw:
        return {
            "detected": False,
            "name": "none",
            "driver_version": None,
            "cuda_version": cuda_ver,
            "compute_capability": None,
            "sm_arch": None,
            "vram_total_mib": None,
            "clocks_sm_max_mhz": None,
            "clocks_mem_max_mhz": None,
            "power_limit_w": None,
            "integrated": False,
        }

    parts = [p.strip() for p in raw.splitlines()[0].split(",")]

    def _f(idx: int) -> Optional[float]:
        if idx >= len(parts) or parts[idx] in ("", "N/A", "[N/A]", "[Not Supported]"):
            return None
        try:
            return float(parts[idx])
        except ValueError:
            return None

    name = parts[0] if len(parts) > 0 else "unknown"
    driver = parts[1] if len(parts) > 1 else None
    cc = parts[2] if len(parts) > 2 else None
    sm_arch = None
    if cc and "." in cc:
        maj, min_ = cc.split(".", 1)
        sm_arch = f"sm_{maj}{min_}"
        if sm_arch in ("sm_120", "sm_121"):
            sm_arch = sm_arch + "a"
    integrated = ("gb10" in name.lower()) or (cc == "12.1")
    return {
        "detected": True,
        "name": name,
        "driver_version": driver,
        "cuda_version": cuda_ver,
        "compute_capability": cc,
        "sm_arch": sm_arch,
        "vram_total_mib": _f(3),
        "clocks_sm_max_mhz": _f(4),
        "clocks_mem_max_mhz": _f(5),
        "power_limit_w": _f(6),
        "integrated": integrated,
    }


def collect_cpu_provenance() -> Dict[str, Any]:
    cpu_model = platform.processor() or "unknown"
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass

    host_ram_mib: Optional[float] = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    host_ram_mib = round(int(line.split()[1]) / 1024.0, 1)
                    break
    except OSError:
        pass

    return {
        "model": cpu_model,
        "arch": platform.machine(),
        "logical_cores": os.cpu_count() or 1,
        "host_ram_total_mib": host_ram_mib,
    }


def compute_model_sha256_prefix(model_path: Optional[str], prefix_len: int = 16) -> Optional[str]:
    """Deterministic SHA-256 prefix for a weight file (first 4 MiB + size) or model directory."""
    if not model_path:
        return None
    p = Path(model_path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    if p.is_file():
        st = p.stat()
        h.update(f"file:{p.name}:{st.st_size}:".encode("utf-8"))
        with open(p, "rb") as f:
            h.update(f.read(4 * 1024 * 1024))
        return h.hexdigest()[:prefix_len]
    if p.is_dir():
        h.update(f"dir:{p.name}:".encode("utf-8"))
        entries = sorted(x for x in p.iterdir() if x.is_file())
        for entry in entries:
            st = entry.stat()
            h.update(f"{entry.name}:{st.st_size};".encode("utf-8"))
            if entry.suffix in (".json", ".jinja"):
                h.update(entry.read_bytes()[:65536])
        return h.hexdigest()[:prefix_len]
    return None


def infer_model_format(model_path: Optional[str]) -> str:
    if not model_path:
        return "unknown"
    low = str(model_path).lower()
    if low.endswith(".q4iq"):
        return "q4iq"
    if low.endswith(".gguf"):
        return "gguf"
    if "lookatmyquant" in low or "lamq" in low:
        return "lamq14"
    if low.endswith(".safetensors") or Path(model_path).is_dir():
        return "safetensors"
    return "unknown"


def collect_provenance(
    repo_root: Path,
    contract: HardwareContract,
    gpu_info: Dict[str, Any],
    model_path: Optional[str],
    model_identity: str,
    quantization: str,
    model_format: str,
    max_seq: int,
    max_new: int,
    corpus_sha256: str,
    context_lengths: Optional[List[int]] = None,
) -> Dict[str, Any]:
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": os.environ.get("ZAKO_BENCH_HOST", "redacted"),
        "python_version": platform.python_version(),
        "git": collect_git_provenance(repo_root),
        "gpu": gpu_info,
        "cpu": collect_cpu_provenance(),
        "model": {
            "path": str(model_path) if model_path else None,
            "identity": model_identity,
            "sha256_prefix": compute_model_sha256_prefix(model_path),
            "quantization": quantization,
            "format": model_format,
        },
        "decoding_params": {
            "greedy": dict(GREEDY_DECODING_PARAMS),
            "sampled": dict(SAMPLED_DECODING_PARAMS),
        },
        "context_lengths": {
            "max_seq": max_seq,
            "max_new": max_new,
            "sweep": list(context_lengths) if context_lengths else [max_seq],
        },
        "resource_caps": asdict(contract),
        "workload_corpus_sha256": corpus_sha256,
    }


# ---------------------------------------------------------------------------
# Engine Auto-Detection, N/A Reporting, & Controlled vs Unmatched Separation
# ---------------------------------------------------------------------------

ENGINE_SUPPORTED_FORMATS: Dict[str, Tuple[str, ...]] = {
    "zako": ("q4iq", "lamq14", "gguf", "safetensors"),
    "llama.cpp": ("gguf",),
    "vllm": ("safetensors", "hf", "fp8", "awq", "gptq", "nvfp4"),
    "tintero": ("gguf", "safetensors", "tintero"),
    "basalt": ("gguf", "safetensors", "basalt"),
    "strata": ("gguf", "safetensors", "strata"),
}


def detect_engine_availability(
    engine: str,
    repo_root: Path = REPO_ROOT,
    gpu_info: Optional[Dict[str, Any]] = None,
    model_format: str = "unknown",
    model_path: Optional[str] = None,
    binary_override: Optional[str] = None,
    endpoint_url: Optional[str] = None,
    zako_track: str = "auto",
) -> Dict[str, Any]:
    """Auto-detect whether an engine is installed and compatible with GPU/model/format."""
    if engine not in SUPPORTED_ENGINES:
        return {
            "engine": engine,
            "available": False,
            "status": "N/A",
            "na_reason": "unknown_engine",
            "binary": None,
            "endpoint_url": None,
        }

    # Check explicit OpenAI-compatible HTTP endpoint first
    if endpoint_url:
        return {
            "engine": engine,
            "available": True,
            "status": "ready",
            "na_reason": None,
            "binary": None,
            "endpoint_url": endpoint_url,
            "transport": "openai_http",
        }

    binary: Optional[str] = None
    if binary_override:
        if Path(binary_override).exists() or shutil.which(binary_override):
            binary = binary_override
        else:
            return {
                "engine": engine,
                "available": False,
                "status": "N/A",
                "na_reason": "engine_binary_override_not_found",
                "binary": binary_override,
                "endpoint_url": None,
            }
    elif engine == "zako":
        cands = []
        if zako_track == "lamq14":
            cands = [repo_root / "engines/zako/zako-lamq14", repo_root / "engines/zako/zako"]
        elif zako_track == "core":
            cands = [repo_root / "engines/zako/zako-core", repo_root / "engines/zako/zako"]
        else:
            cands = [
                repo_root / "engines/zako/zako-lamq14",
                repo_root / "engines/zako/zako-core",
                repo_root / "engines/zako/zako",
            ]
        for c in cands:
            if c.exists():
                binary = str(c)
                break
    elif engine == "llama.cpp":
        for name in ("llama-server", "llama-cli", "llama-bench"):
            found = shutil.which(name)
            if found:
                binary = found
                break
    elif engine == "vllm":
        found = shutil.which("vllm")
        if found:
            binary = found
        elif importlib.util.find_spec("vllm") is not None:
            binary = f"{sys.executable} -m vllm"
    elif engine == "tintero":
        for name in ("tintero", "tintero-serve", "tintero-cli"):
            found = shutil.which(name)
            if found:
                binary = found
                break
    elif engine == "basalt":
        for name in ("basalt", "basalt-serve", "basalt-cli"):
            found = shutil.which(name)
            if found:
                binary = found
                break
    elif engine == "strata":
        for name in ("strata", "strata-serve", "strata-cli"):
            found = shutil.which(name)
            if found:
                binary = found
                break

    if not binary:
        return {
            "engine": engine,
            "available": False,
            "status": "N/A",
            "na_reason": "engine_not_installed",
            "binary": None,
            "endpoint_url": None,
        }

    # GPU architecture compatibility check
    cc = (gpu_info or {}).get("compute_capability")
    if cc and "." in str(cc):
        try:
            sm_major = int(str(cc).split(".")[0])
            if engine == "zako" and sm_major < 8:
                return {
                    "engine": engine,
                    "available": False,
                    "status": "N/A",
                    "na_reason": f"unsupported_gpu_arch:sm_{cc.replace('.', '')}",
                    "binary": binary,
                    "endpoint_url": None,
                }
        except ValueError:
            pass

    # Model format compatibility check
    allowed_formats = ENGINE_SUPPORTED_FORMATS.get(engine, ())
    if model_format != "unknown" and model_format not in allowed_formats:
        return {
            "engine": engine,
            "available": False,
            "status": "N/A",
            "na_reason": f"unsupported_model_format:{model_format}",
            "binary": binary,
            "endpoint_url": None,
        }

    if model_path and not Path(model_path).exists():
        return {
            "engine": engine,
            "available": False,
            "status": "N/A",
            "na_reason": "model_artifact_missing",
            "binary": binary,
            "endpoint_url": None,
        }

    return {
        "engine": engine,
        "available": True,
        "status": "ready",
        "na_reason": None,
        "binary": binary,
        "endpoint_url": None,
        "transport": "stdin" if engine == "zako" else "cli",
    }


def classify_comparison(
    reference_spec: Dict[str, Any],
    candidate_spec: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Strictly separate matched controlled comparisons from unmatched comparisons.
    Unmatched comparisons (different quantization, weights, or hardware budget) are
    explicitly marked ranking_eligible=False and never ranked as controlled.
    """
    mismatches: List[str] = []

    ref_q = str(reference_spec.get("quantization") or "").strip().lower()
    cand_q = str(candidate_spec.get("quantization") or "").strip().lower()
    if not ref_q or not cand_q or ref_q != cand_q:
        mismatches.append(f"quantization_mismatch:{ref_q or 'unknown'}!={cand_q or 'unknown'}")

    ref_w = str(reference_spec.get("weights_identity") or "").strip().lower()
    cand_w = str(candidate_spec.get("weights_identity") or "").strip().lower()
    if not ref_w or not cand_w or ref_w != cand_w:
        mismatches.append(f"weights_mismatch:{ref_w or 'unknown'}!={cand_w or 'unknown'}")

    ref_sha = reference_spec.get("sha256_prefix")
    cand_sha = candidate_spec.get("sha256_prefix")
    if ref_sha and cand_sha and ref_sha != cand_sha:
        mismatches.append(f"weights_sha256_mismatch:{ref_sha}!={cand_sha}")

    ref_b = str(reference_spec.get("budget_profile") or "").strip().lower()
    cand_b = str(candidate_spec.get("budget_profile") or "").strip().lower()
    if not ref_b or not cand_b or ref_b != cand_b:
        mismatches.append(f"budget_mismatch:{ref_b or 'unknown'}!={cand_b or 'unknown'}")

    is_controlled = len(mismatches) == 0
    return {
        "comparison_class": "controlled" if is_controlled else "unmatched",
        "ranking_eligible": is_controlled,
        "mismatch_reasons": mismatches,
    }


def make_na_engine_record(
    engine: str,
    na_reason: str,
    spec_mode: str = "nospec",
    serving_mode: str = "single_stream",
    quantization: str = "unknown",
    weights_identity: str = "unknown",
    budget_profile: str = "unknown",
    comparison_info: Optional[Dict[str, Any]] = None,
    detail: str = "",
) -> Dict[str, Any]:
    comp = comparison_info or {
        "comparison_class": "unmatched",
        "ranking_eligible": False,
        "mismatch_reasons": [na_reason],
    }
    return {
        "engine": engine,
        "spec_mode": spec_mode,
        "serving_mode": serving_mode,
        "status": "N/A",
        "na_reason": na_reason,
        "na_detail": detail,
        "quantization": quantization,
        "weights_identity": weights_identity,
        "budget_profile": budget_profile,
        "comparison_class": comp["comparison_class"],
        "ranking_eligible": False,
        "mismatch_reasons": comp["mismatch_reasons"],
        "commands": [],
        "practical_aggregate": None,
        "sampled_aggregate": None,
        "repeated_turn_aggregate": None,
        "synthetic_lookup_aggregate": None,
        "per_workload": {},
        "trial_receipts": [],
    }


# ---------------------------------------------------------------------------
# Telemetry Helpers
# ---------------------------------------------------------------------------

def read_proc_rss_mib(pid: int) -> Optional[float]:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:") or line.startswith("VmRSS:"):
                    if line.startswith("VmHWM:"):
                        return round(int(line.split()[1]) / 1024.0, 2)
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
    except OSError:
        return None
    return None


def _parse_smi_float(raw: str) -> Optional[float]:
    tok = raw.strip()
    if not tok or tok.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]", "NONE"):
        return None
    try:
        return float(tok)
    except ValueError:
        return None


def _collect_descendant_pids(root_pid: int) -> List[int]:
    pids: List[int] = [root_pid]
    seen = {root_pid}
    queue = [root_pid]
    while queue:
        cur = queue.pop(0)
        task_dir = Path(f"/proc/{cur}/task")
        if not task_dir.is_dir():
            continue
        try:
            for tid_dir in task_dir.iterdir():
                cfile = tid_dir / "children"
                if cfile.is_file():
                    for tok in cfile.read_text(encoding="utf-8", errors="ignore").split():
                        try:
                            cpid = int(tok)
                        except ValueError:
                            continue
                        if cpid not in seen:
                            seen.add(cpid)
                            pids.append(cpid)
                            queue.append(cpid)
        except OSError:
            continue
    return pids


def query_nvml_vram_mib() -> Optional[float]:
    """Query whole-GPU nvidia-smi memory.used (returns None on [N/A] unified memory)."""
    raw = _run_cmd_text([(_find_nvidia_smi() or "nvidia-smi"), "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    if not raw:
        return None
    val = _parse_smi_float(raw.splitlines()[0])
    return round(val, 2) if val is not None else None


def query_process_vram_mib(pids: Optional[Sequence[int]] = None) -> Optional[float]:
    """Query per-process GPU VRAM via nvidia-smi --query-compute-apps for tracked PIDs."""
    if not pids:
        return None
    tracked = set()
    for p in pids:
        if p is not None:
            tracked.update(_collect_descendant_pids(int(p)))
    if not tracked:
        return None
    raw = _run_cmd_text(
        [(_find_nvidia_smi() or "nvidia-smi"), "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]
    )
    if not raw:
        return None
    total = 0.0
    matched = False
    for line in raw.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            app_pid = int(parts[0])
        except ValueError:
            continue
        if app_pid in tracked:
            val = _parse_smi_float(parts[1])
            if val is not None:
                total += val
                matched = True
    return round(total, 2) if matched else None


def collect_vram_telemetry(
    pid: Optional[int] = None,
    ledger_vram_mib: Optional[float] = None,
    unified_memory: bool = False,
) -> Tuple[Optional[float], Optional[float], str]:
    """Return (zako_contract_vram_mib, observed_gpu_vram_mib, accounting_source)."""
    observed_gpu = query_nvml_vram_mib()
    proc_vram = query_process_vram_mib([pid]) if pid is not None else None
    if proc_vram is not None:
        return proc_vram, observed_gpu, "process_compute_apps"
    if ledger_vram_mib is not None and ledger_vram_mib >= 0.0:
        return round(float(ledger_vram_mib), 2), observed_gpu, "engine_ledger"
    if unified_memory or observed_gpu is None:
        return None, observed_gpu, "unified_rss_ledger"
    return observed_gpu, observed_gpu, "whole_gpu_fallback"


# ---------------------------------------------------------------------------
# Aggregation of Trial Receipts
# ---------------------------------------------------------------------------

def aggregate_receipts(
    receipts: Sequence[Dict[str, Any]],
    contract: HardwareContract,
    vram_total_mib: Optional[float] = None,
    require_telemetry: bool = True,
) -> Dict[str, Any]:
    """Aggregate per-trial receipts into per-workload and category-separated summaries."""
    by_wid: Dict[str, List[Dict[str, Any]]] = {}
    for r in receipts:
        by_wid.setdefault(r["workload_id"], []).append(r)

    def _summarize_group(rows: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not rows:
            return None
        ok_rows = [r for r in rows if r.get("status") == "ok"]
        err_count = sum(1 for r in rows if r.get("status") != "ok")
        passed_n = sum(1 for r in ok_rows if r.get("task_passed"))
        success_rate = round(passed_n / len(rows), 4) if rows else 0.0
        vram_vals = [float(r["peak_vram_mib"]) for r in ok_rows if r.get("peak_vram_mib") is not None]
        obs_vram_vals = [float(r["observed_gpu_vram_mib"]) for r in ok_rows if r.get("observed_gpu_vram_mib") is not None]
        rss_vals = [float(r["peak_host_rss_mib"]) for r in ok_rows if r.get("peak_host_rss_mib") is not None]
        peak_vram = max(vram_vals) if vram_vals else None
        peak_obs_vram = max(obs_vram_vals) if obs_vram_vals else None
        peak_rss = max(rss_vals) if rss_vals else None
        budget = check_budget_compliance(
            peak_vram_mib=peak_vram,
            peak_host_rss_mib=peak_rss,
            contract=contract,
            vram_total_mib=vram_total_mib,
            require_telemetry=require_telemetry,
            observed_gpu_vram_mib=peak_obs_vram,
        )
        return {
            "trials": len(rows),
            "error_count": err_count,
            "task_success_rate": success_rate,
            "fresh_prefill_tps": compute_dispersion_stats([r.get("fresh_prefill_tps") for r in ok_rows]),
            "cached_prefill_tps": compute_dispersion_stats([r.get("cached_prefill_tps") for r in ok_rows]),
            "ttft_ms": compute_dispersion_stats([r.get("ttft_ms") for r in ok_rows]),
            "output_tps": compute_dispersion_stats([r.get("output_tps") for r in ok_rows]),
            "e2e_latency_ms": compute_dispersion_stats([r.get("e2e_latency_ms") for r in ok_rows]),
            "peak_vram_mib": round(peak_vram, 2) if peak_vram is not None else None,
            "observed_gpu_vram_mib": round(peak_obs_vram, 2) if peak_obs_vram is not None else None,
            "peak_host_rss_mib": round(peak_rss, 2) if peak_rss is not None else None,
            "budget_compliant": budget["budget_compliant"],
            "budget_violations": budget["violations"],
        }

    per_workload = {wid: _summarize_group(rows) for wid, rows in sorted(by_wid.items())}

    # Strictly separate practical, sampled, repeated_turn, and synthetic_lookup!
    practical_rows = [r for r in receipts if r.get("category") == "practical"]
    sampled_rows = [r for r in receipts if r.get("category") == "sampled"]
    repeated_rows = [r for r in receipts if r.get("category") == "repeated_turn"]
    synthetic_rows = [r for r in receipts if r.get("category") == "synthetic_lookup"]

    return {
        "per_workload": per_workload,
        "practical_aggregate": _summarize_group(practical_rows),
        "sampled_aggregate": _summarize_group(sampled_rows),
        "repeated_turn_aggregate": _summarize_group(repeated_rows),
        "synthetic_lookup_aggregate": _summarize_group(synthetic_rows),
    }


# ---------------------------------------------------------------------------
# Engine Runners (Zako stdin, OpenAI-compatible HTTP, llama-cli, Dry-run)
# ---------------------------------------------------------------------------

def query_openai_chat(
    base_url: str,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int,
    decoding: Dict[str, Any],
    api_key: Optional[str] = None,
    timeout_s: float = 300.0,
) -> Dict[str, Any]:
    """Query an OpenAI-compatible /v1/chat/completions endpoint (zako-worker/zako-fe, vLLM, llama-server)."""
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        if not url.endswith("/v1"):
            url = f"{url}/v1"
        url = f"{url}/chat/completions"

    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": float(decoding.get("temperature", 0.0)),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if payload["temperature"] > 0.0:
        if decoding.get("top_p") is not None:
            payload["top_p"] = float(decoding["top_p"])
        if decoding.get("presence_penalty") is not None:
            payload["presence_penalty"] = float(decoding["presence_penalty"])
        if decoding.get("seed") is not None:
            payload["seed"] = int(decoding["seed"])

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    first_t: Optional[float] = None
    chunks: List[str] = []
    usage: Dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                ev = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if isinstance(ev.get("usage"), dict):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if first_t is None:
                        first_t = time.perf_counter() - t0
                    chunks.append(piece)

    total_s = max(time.perf_counter() - t0, 1e-6)
    ttft_s = first_t if first_t is not None else total_s
    text = "".join(chunks)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    comp_toks = int(usage.get("completion_tokens") or max(1, len(text.split())))
    decode_s = max(total_s - ttft_s, 1e-6)
    prefill_tps = (prompt_toks / max(ttft_s, 1e-6)) if prompt_toks > 0 else None
    return {
        "text": text,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "e2e_latency_ms": round(total_s * 1000.0, 2),
        "output_tps": round(comp_toks / decode_s, 2),
        "prefill_tps": round(prefill_tps, 2) if prefill_tps is not None else None,
    }


def _run_openai_workload_trial(
    base_url: str,
    model: str,
    workload: WorkloadSpec,
    trial_idx: int,
    max_new_cap: int,
    api_key: Optional[str] = None,
    concurrency: int = 1,
) -> Dict[str, Any]:
    decoding = SAMPLED_DECODING_PARAMS if workload.regime == "sampled" else GREEDY_DECODING_PARAMS
    max_toks = min(workload.max_new, max_new_cap)
    cmd_repr = f"HTTP POST {base_url.rstrip('/')}/v1/chat/completions model={model} concurrency={concurrency}"
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    try:
        if workload.turns and len(workload.turns) >= 2:
            # Turn 1: fresh prefill; Turn 2: cached prefill on shared prefix
            msgs1 = [{"role": "user", "content": workload.turns[0]}]
            r1 = query_openai_chat(base_url, model, msgs1, min(128, max_toks), decoding, api_key=api_key)
            msgs2 = msgs1 + [
                {"role": "assistant", "content": r1["text"]},
                {"role": "user", "content": workload.turns[1]},
            ]
            r2 = query_openai_chat(base_url, model, msgs2, max_toks, decoding, api_key=api_key)
            ver = validate_workload_output(workload.workload_id, r2["text"])
            vram = query_nvml_vram_mib()
            rss = read_proc_rss_mib(os.getpid())
            return {
                "workload_id": workload.workload_id,
                "category": workload.category,
                "regime": workload.regime,
                "trial": trial_idx,
                "timestamp_utc": ts,
                "status": "ok",
                "command": cmd_repr,
                "fresh_prefill_tps": r1["prefill_tps"],
                "cached_prefill_tps": r2["prefill_tps"],
                "ttft_ms": r2["ttft_ms"],
                "output_tps": r2["output_tps"],
                "e2e_latency_ms": round(r1["e2e_latency_ms"] + r2["e2e_latency_ms"], 2),
                "peak_vram_mib": vram,
                "observed_gpu_vram_mib": vram,
                "peak_host_rss_mib": rss,
                "task_passed": ver["passed"],
                "validator": ver,
                "output_sha256_prefix": hashlib.sha256(r2["text"].encode("utf-8")).hexdigest()[:16],
                "output_preview": r2["text"][:160],
            }

        def _one_call() -> Dict[str, Any]:
            return query_openai_chat(
                base_url, model, [{"role": "user", "content": workload.prompt}], max_toks, decoding, api_key=api_key
            )

        if concurrency > 1:
            t_batch0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                futs = [pool.submit(_one_call) for _ in range(concurrency)]
                outs = [f.result() for f in futs]
            batch_s = max(time.perf_counter() - t_batch0, 1e-6)
            tot_comp = sum(o["completion_tokens"] for o in outs)
            ver = validate_workload_output(workload.workload_id, outs[0]["text"])
            vram = query_nvml_vram_mib()
            rss = read_proc_rss_mib(os.getpid())
            return {
                "workload_id": workload.workload_id,
                "category": workload.category,
                "regime": workload.regime,
                "trial": trial_idx,
                "timestamp_utc": ts,
                "status": "ok",
                "command": cmd_repr,
                "fresh_prefill_tps": round(statistics.mean(o["prefill_tps"] for o in outs if o["prefill_tps"]), 2)
                if any(o["prefill_tps"] for o in outs)
                else None,
                "cached_prefill_tps": None,
                "ttft_ms": round(statistics.mean(o["ttft_ms"] for o in outs), 2),
                "output_tps": round(tot_comp / batch_s, 2),
                "e2e_latency_ms": round(batch_s * 1000.0, 2),
                "peak_vram_mib": vram,
                "observed_gpu_vram_mib": vram,
                "peak_host_rss_mib": rss,
                "task_passed": all(validate_workload_output(workload.workload_id, o["text"])["passed"] for o in outs),
                "validator": ver,
                "output_sha256_prefix": hashlib.sha256(outs[0]["text"].encode("utf-8")).hexdigest()[:16],
                "output_preview": outs[0]["text"][:160],
            }

        r = _one_call()
        ver = validate_workload_output(workload.workload_id, r["text"])
        vram = query_nvml_vram_mib()
        rss = read_proc_rss_mib(os.getpid())
        return {
            "workload_id": workload.workload_id,
            "category": workload.category,
            "regime": workload.regime,
            "trial": trial_idx,
            "timestamp_utc": ts,
            "status": "ok",
            "command": cmd_repr,
            "fresh_prefill_tps": r["prefill_tps"],
            "cached_prefill_tps": None,
            "ttft_ms": r["ttft_ms"],
            "output_tps": r["output_tps"],
            "e2e_latency_ms": r["e2e_latency_ms"],
            "peak_vram_mib": vram,
            "observed_gpu_vram_mib": vram,
            "peak_host_rss_mib": rss,
            "task_passed": ver["passed"],
            "validator": ver,
            "output_sha256_prefix": hashlib.sha256(r["text"].encode("utf-8")).hexdigest()[:16],
            "output_preview": r["text"][:160],
        }
    except Exception as exc:
        return {
            "workload_id": workload.workload_id,
            "category": workload.category,
            "regime": workload.regime,
            "trial": trial_idx,
            "timestamp_utc": ts,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "command": cmd_repr,
            "task_passed": False,
        }


def build_zako_stdin_cmd(
    repo_root: Path,
    track: str,
    max_seq: int,
    zako_bin: Optional[str] = None,
    model_path: Optional[str] = None,
    dflash_path: Optional[str] = None,
    vram_target_mib: Optional[float] = None,
) -> List[str]:
    """Build Zako --serve-stdin command compatible with zako-worker & bench_p2_matrix.py."""
    if track == "lamq14":
        bin_path = zako_bin or str(repo_root / "engines/zako/zako-lamq14")
        mdl = model_path or str(repo_root / "models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB")
        df = dflash_path or str(repo_root / "models/DFlash2/dflash2_q4.q4iq")
        cmd = [bin_path, "--model-dir", mdl, "--max-seq", str(max_seq), "--serve-stdin"]
        if df and Path(df).exists():
            cmd[3:3] = ["--dflash", df]
        if vram_target_mib is not None:
            cmd += ["--vram-target-mib", str(int(vram_target_mib))]
        return cmd

    bin_path = zako_bin or str(repo_root / "engines/zako/zako-core")
    mdl = model_path or str(repo_root / "models/Cyber-Q4_K_M/cyber_q4km.q4iq")
    ple = str(repo_root / "models/Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf")
    lamq_meta = str(repo_root / "models/LookAtMyQuant-5.3-13.5GB/lamq_meta.bin")
    lamq_exp = str(repo_root / "models/LookAtMyQuant-5.3-13.5GB/lamq_experts.bin")
    df = dflash_path or str(repo_root / "models/Cyber-Q4_K_M/dflash2_q4.q4iq")
    cmd = [bin_path, "--model", mdl, "--kv", "int4", "--max-seq", str(max_seq), "--serve-stdin"]
    if Path(ple).exists():
        cmd += ["--ple-gguf", ple]
    if Path(lamq_meta).exists() and Path(lamq_exp).exists():
        cmd += ["--lamq-meta", lamq_meta, "--lamq-experts", lamq_exp]
    if df and Path(df).exists():
        cmd += ["--dflash", df]
    return cmd


def _run_zako_stdin_suite(
    repo_root: Path,
    cmd: List[str],
    spec_mode: str,
    workloads: List[WorkloadSpec],
    trials: int,
    warmup_trials: int,
    max_new_cap: int,
    tokenizer_path: Path,
    corpus_sha256: str = "",
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Run workloads through Zako's persistent --serve-stdin EngineWorker protocol."""
    tools_dir = str(repo_root / "engines/zako/tools")
    scripts_dir = str(repo_root / "scripts")
    for p in (tools_dir, scripts_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    import bench_p2_matrix as bpm  # type: ignore
    from zako_serving import native as srv  # type: ignore

    tok = bpm.PureQwen4Tokenizer(tokenizer_path)
    stop_ids = [248046, 248044]
    cmd_str = " ".join(shlex.quote(c) for c in cmd)
    receipts: List[Dict[str, Any]] = []

    old_pc = os.environ.get("ZAKO_PREFIX_CACHE")
    os.environ["ZAKO_PREFIX_CACHE"] = "1"
    worker = srv.EngineWorker(cmd, default_mode=spec_mode, startup_timeout_s=180.0, request_timeout_s=300.0)
    pid = worker.proc.pid
    try:
        # Warmup
        warm_ids = bpm.format_prompt(tok, "Say ok.")
        for _ in range(max(1, warmup_trials)):
            list(worker.stream_tokens(warm_ids, 4, stop_ids, mode=spec_mode, sampling={"temperature": 0.0}))

        for w in workloads:
            decoding = SAMPLED_DECODING_PARAMS if w.regime == "sampled" else GREEDY_DECODING_PARAMS
            max_toks = min(w.max_new, max_new_cap)
            for trial_idx in range(trials):
                ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                try:
                    if w.turns and len(w.turns) >= 2:
                        pids1 = bpm.format_prompt(tok, w.turns[0])
                        t0 = time.perf_counter()
                        gen1: List[int] = []
                        st1: Dict[str, Any] = {}
                        for ev, payload in worker.stream_tokens(pids1, min(128, max_toks), stop_ids, mode=spec_mode, sampling=decoding):
                            if ev == "tokens":
                                gen1.extend(payload)
                            elif ev == "done":
                                st1 = payload or {}
                        t1_end = time.perf_counter()
                        ans1 = tok.decode(gen1, skip_special_tokens=True)

                        turn2_prompt = f"{w.turns[0]}\nAssistant: {ans1}\nUser: {w.turns[1]}"
                        pids2 = bpm.format_prompt(tok, turn2_prompt)
                        t2_0 = time.perf_counter()
                        first_t2: Optional[float] = None
                        gen2: List[int] = []
                        st2: Dict[str, Any] = {}
                        for ev, payload in worker.stream_tokens(pids2, max_toks, stop_ids, mode=spec_mode, sampling=decoding):
                            now = time.perf_counter()
                            if ev == "tokens":
                                if first_t2 is None:
                                    first_t2 = now - t2_0
                                gen2.extend(payload)
                            elif ev == "done":
                                st2 = payload or {}
                        t2_end = time.perf_counter()
                        text = tok.decode(gen2, skip_special_tokens=True)
                        ver = validate_workload_output(w.workload_id, text)
                        receipts.append({
                            "workload_id": w.workload_id,
                            "category": w.category,
                            "regime": w.regime,
                            "trial": trial_idx,
                            "timestamp_utc": ts,
                            "corpus_sha256": corpus_sha256,
                            "status": "ok",
                            "command": cmd_str,
                            "fresh_prefill_tps": round(float(st1.get("prefill_tps", 0.0)), 2),
                            "cached_prefill_tps": round(float(st2.get("prefill_tps", 0.0)), 2),
                            "ttft_ms": round((first_t2 or (t2_end - t2_0)) * 1000.0, 2),
                            "output_tps": round(float(st2.get("decode_tps", 0.0)), 2),
                            "e2e_latency_ms": round(((t1_end - t0) + (t2_end - t2_0)) * 1000.0, 2),
                            "avg_accept": round(float(st2.get("avg_accept", 1.0)), 3),
                            **(lambda _t: {"peak_vram_mib": _t[0], "observed_gpu_vram_mib": _t[1], "vram_accounting_source": _t[2]})(collect_vram_telemetry(pid=pid)),
                            "peak_host_rss_mib": read_proc_rss_mib(pid),
                            "task_passed": ver["passed"],
                            "validator": ver,
                            "output_sha256_prefix": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
                            "output_preview": text[:160],
                        })
                    else:
                        pids = bpm.format_prompt(tok, w.prompt)
                        t0 = time.perf_counter()
                        first_t: Optional[float] = None
                        gen_ids: List[int] = []
                        stats: Dict[str, Any] = {}
                        for ev, payload in worker.stream_tokens(pids, max_toks, stop_ids, mode=spec_mode, sampling=decoding):
                            now = time.perf_counter()
                            if ev == "tokens":
                                if first_t is None:
                                    first_t = now - t0
                                gen_ids.extend(payload)
                            elif ev == "done":
                                stats = payload or {}
                        total_s = max(time.perf_counter() - t0, 1e-6)
                        text = tok.decode(gen_ids, skip_special_tokens=True)
                        ver = validate_workload_output(w.workload_id, text)
                        receipts.append({
                            "workload_id": w.workload_id,
                            "category": w.category,
                            "regime": w.regime,
                            "trial": trial_idx,
                            "timestamp_utc": ts,
                            "corpus_sha256": corpus_sha256,
                            "status": "ok",
                            "command": cmd_str,
                            "fresh_prefill_tps": round(float(stats.get("prefill_tps", 0.0)), 2),
                            "cached_prefill_tps": None,
                            "ttft_ms": round((first_t or total_s) * 1000.0, 2),
                            "output_tps": round(float(stats.get("decode_tps", 0.0)), 2),
                            "e2e_latency_ms": round(total_s * 1000.0, 2),
                            "avg_accept": round(float(stats.get("avg_accept", 1.0)), 3),
                            **(lambda _t: {"peak_vram_mib": _t[0], "observed_gpu_vram_mib": _t[1], "vram_accounting_source": _t[2]})(collect_vram_telemetry(pid=pid)),
                            "peak_host_rss_mib": read_proc_rss_mib(pid),
                            "task_passed": ver["passed"],
                            "validator": ver,
                            "output_sha256_prefix": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
                            "output_preview": text[:160],
                        })
                except Exception as exc:
                    receipts.append({
                        "workload_id": w.workload_id,
                        "category": w.category,
                        "regime": w.regime,
                        "trial": trial_idx,
                        "timestamp_utc": ts,
                        "corpus_sha256": corpus_sha256,
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "command": cmd_str,
                        "task_passed": False,
                    })
    finally:
        worker.stop()
        if old_pc is None:
            os.environ.pop("ZAKO_PREFIX_CACHE", None)
        else:
            os.environ["ZAKO_PREFIX_CACHE"] = old_pc

    return receipts, [cmd_str]


def _build_dry_run_receipts(
    engine: str,
    spec_mode: str,
    serving_mode: str,
    workloads: Sequence[WorkloadSpec],
    trials: int,
    contract: HardwareContract,
    corpus_sha256: str = "",
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Deterministic zero-GPU dry-run receipts for schema/validator/statistics verification."""
    mode_mult = {"nospec": 1.0, "lookup": 1.12, "dflash2": 1.25, "hybrid": 1.38}.get(spec_mode, 1.0)
    serv_mult = 1.6 if serving_mode == "concurrent" else 1.0
    base_tps = 30.0 if contract.profile == "rtx3050-6gb" else 85.0
    vram_sim = round(contract.max_vram_cap_mib * 0.85, 2)
    rss_sim = round(contract.max_ram_cap_mib * 0.65, 2)
    cmd_str = f"[dry-run] {engine} --spec-mode {spec_mode} --serving-mode {serving_mode}"
    receipts: List[Dict[str, Any]] = []

    for wi, w in enumerate(workloads):
        fixture_text = DRY_RUN_FIXTURE_OUTPUTS[w.workload_id]
        ver = validate_workload_output(w.workload_id, fixture_text)
        for t in range(trials):
            jitter = 1.0 + ((wi * 3 + t) % 5 - 2) * 0.015
            out_tps = round(base_tps * mode_mult * serv_mult * jitter, 2)
            pf_tps = round(out_tps * 8.5, 2)
            cached_pf = round(pf_tps * 4.2, 2) if w.category == "repeated_turn" else None
            ttft_ms = round(max(18.0, 220.0 / (mode_mult * jitter)), 2)
            e2e_ms = round(ttft_ms + (128.0 / max(out_tps, 1.0)) * 1000.0, 2)
            receipts.append({
                "workload_id": w.workload_id,
                "category": w.category,
                "regime": w.regime,
                "trial": t,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "corpus_sha256": corpus_sha256,
                "status": "ok",
                "dry_run": True,
                "command": cmd_str,
                "fresh_prefill_tps": pf_tps,
                "cached_prefill_tps": cached_pf,
                "ttft_ms": ttft_ms,
                "output_tps": out_tps,
                "e2e_latency_ms": e2e_ms,
                "peak_vram_mib": vram_sim,
                "peak_host_rss_mib": rss_sim,
                "task_passed": ver["passed"],
                "validator": ver,
                "output_sha256_prefix": hashlib.sha256(fixture_text.encode("utf-8")).hexdigest()[:16],
                "output_preview": fixture_text[:160],
            })
    return receipts, [cmd_str]


# ---------------------------------------------------------------------------
# Report Builder & Orchestration
# ---------------------------------------------------------------------------

def build_benchmark_report(
    mode: str,
    provenance: Dict[str, Any],
    contract: HardwareContract,
    corpus: Dict[str, WorkloadSpec],
    engine_detection: Dict[str, Dict[str, Any]],
    engine_runs: List[Dict[str, Any]],
    trials: int,
    zako_spec_runs: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Assemble the final machine-readable cross-engine JSON report."""
    controlled: List[Dict[str, Any]] = []
    unmatched: List[Dict[str, Any]] = []
    na_entries: List[Dict[str, Any]] = []

    for run in engine_runs:
        if run.get("status") == "N/A":
            na_entries.append(run)
        elif run.get("comparison_class") == "controlled":
            controlled.append(run)
        else:
            unmatched.append(run)

    # Rank ONLY controlled, budget-compliant, non-N/A single-stream runs by practical output_tps p50
    controlled_ranking = []
    for r in controlled:
        pa = r.get("practical_aggregate") or {}
        out_p50 = (pa.get("output_tps") or {}).get("p50")
        if out_p50 is not None and r.get("serving_mode") == "single_stream":
            controlled_ranking.append({
                "engine": r["engine"],
                "spec_mode": r["spec_mode"],
                "practical_output_tps_p50": out_p50,
                "practical_ttft_ms_p50": (pa.get("ttft_ms") or {}).get("p50"),
                "task_success_rate": pa.get("task_success_rate"),
                "budget_compliant": pa.get("budget_compliant"),
            })
    controlled_ranking.sort(key=lambda x: x["practical_output_tps_p50"], reverse=True)

    spec_runs = zako_spec_runs or {}
    nospec_vs_hybrid = compare_nospec_vs_hybrid(
        spec_runs.get("nospec", []),
        spec_runs.get("hybrid", []),
        corpus_sha256=provenance["workload_corpus_sha256"],
    )

    single_stream_runs = [r for r in engine_runs if r.get("serving_mode") == "single_stream" and r.get("status") != "N/A"]
    concurrent_runs = [r for r in engine_runs if r.get("serving_mode") == "concurrent" and r.get("status") != "N/A"]

    return {
        "schema_version": SCHEMA_VERSION,
        "execution_mode": mode,
        "trials": trials,
        "provenance": provenance,
        "hardware_contract": asdict(contract),
        "workloads": {
            "corpus_sha256": provenance["workload_corpus_sha256"],
            "practical_greedy": list(PRACTICAL_WORKLOAD_IDS),
            "sampled_coding": list(SAMPLED_WORKLOAD_IDS),
            "repeated_turn": list(REPEATED_TURN_WORKLOAD_IDS),
            "synthetic_lookup": list(SYNTHETIC_WORKLOAD_IDS),
            "definitions": {
                wid: {
                    "category": w.category,
                    "regime": w.regime,
                    "max_new": w.max_new,
                    "validator_id": w.validator_id,
                    "description": w.description,
                }
                for wid, w in sorted(corpus.items())
            },
        },
        "engine_detection": engine_detection,
        "comparisons": {
            "controlled": controlled,
            "controlled_ranking": controlled_ranking,
            "unmatched": unmatched,
            "na_entries": na_entries,
        },
        "speculative_analysis": {
            "modes_evaluated": sorted(spec_runs.keys()),
            "nospec_vs_hybrid": nospec_vs_hybrid,
        },
        "serving_modes": {
            "single_stream_count": len(single_stream_runs),
            "concurrent_count": len(concurrent_runs),
        },
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Reproducible Matched Cross-Engine Benchmark Suite for Zako (Issue #2)"
    )
    ap.add_argument(
        "--mode",
        choices=["all", "zako-only", "dry-run"],
        default="all",
        help="Execution mode: all (auto-detected engines), zako-only, or dry-run (no GPU execution)",
    )
    ap.add_argument(
        "--output",
        default="benchmarks/results_cross_engine.json",
        help="Output JSON report path (e.g. benchmarks/results_cross_engine_sm86.json)",
    )
    ap.add_argument("--trials", type=int, default=3, help="Repeated trials per workload (default: 3)")
    ap.add_argument("--warmup-trials", type=int, default=1, help="Warmup trials before timed runs (default: 1)")
    ap.add_argument(
        "--profile",
        default="auto",
        help="Hardware budget profile from engine_contracts.hpp (auto, rtx3050-6gb, rtx5070ti-16gb, gb10-30gb)",
    )
    ap.add_argument("--max-seq", type=int, default=16384, help="Context window length (default: 16384)")
    ap.add_argument("--max-new", type=int, default=256, help="Max new tokens per workload (default: 256)")
    ap.add_argument(
        "--zako-track",
        choices=["auto", "core", "lamq14", "gb10"],
        default="auto",
        help="Zako backend track (default: auto)",
    )
    ap.add_argument(
        "--zako-modes",
        default="nospec,lookup,dflash2,hybrid",
        help="Comma-separated Zako speculative modes (default: nospec,lookup,dflash2,hybrid)",
    )
    ap.add_argument("--zako-bin", default=None, help="Override path to zako binary")
    ap.add_argument("--zako-model", default=None, help="Override path to Zako model file or directory")
    ap.add_argument("--zako-dflash", default=None, help="Override path to DFlash2 drafter .q4iq")
    ap.add_argument("--zako-url", default=None, help="Optional running zako-worker/zako-fe OpenAI HTTP URL")
    ap.add_argument("--zako-tokenizer", default=None, help="Override tokenizer.json path")
    ap.add_argument("--model-identity", default="Qwen4-35B-A3B", help="Canonical model identity")
    ap.add_argument("--quantization", default="Q4_K_M", help="Reference quantization tag for controlled matching")
    ap.add_argument("--concurrency", type=int, default=1, help="Concurrent streams for serving track (default: 1)")
    ap.add_argument(
        "--include-concurrent",
        action="store_true",
        help="Also run concurrent serving benchmark when an HTTP endpoint is available (or in dry-run)",
    )
    ap.add_argument(
        "--workloads",
        default=None,
        help="Optional comma-separated subset of workload IDs (default: full corpus)",
    )
    ap.add_argument("--no-synthetic", action="store_true", help="Exclude synthetic_lookup_ceiling workload")

    # External engine overrides
    ap.add_argument("--llama-bin", default=None, help="Path to llama-cli / llama-server binary")
    ap.add_argument("--llama-model", default=None, help="GGUF model path for llama.cpp")
    ap.add_argument("--llama-url", default=None, help="OpenAI-compatible URL for llama-server")
    ap.add_argument("--llama-quantization", default=None, help="Quantization tag for llama.cpp (defaults to --quantization)")

    ap.add_argument("--vllm-url", default=None, help="OpenAI-compatible URL for vLLM")
    ap.add_argument("--vllm-model", default=None, help="Model name/path for vLLM")
    ap.add_argument("--vllm-quantization", default="FP8", help="Quantization tag for vLLM")

    ap.add_argument("--tintero-bin", default=None, help="Path to tintero binary")
    ap.add_argument("--tintero-url", default=None, help="OpenAI-compatible URL for tintero")
    ap.add_argument("--tintero-model", default=None, help="Model path/name for tintero")

    ap.add_argument("--basalt-bin", default=None, help="Path to basalt binary")
    ap.add_argument("--basalt-url", default=None, help="OpenAI-compatible URL for basalt")
    ap.add_argument("--basalt-model", default=None, help="Model path/name for basalt")

    ap.add_argument("--strata-bin", default=None, help="Path to strata binary")
    ap.add_argument("--strata-url", default=None, help="OpenAI-compatible URL for strata")
    ap.add_argument("--strata-model", default=None, help="Model path/name for strata")

    return ap.parse_args(argv)


def run_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    corpus = build_workload_corpus()
    corpus_sha = compute_workload_corpus_hash(corpus)

    # Resolve selected workloads
    if args.workloads:
        req_ids = [WORKLOAD_ALIASES.get(w.strip(), w.strip()) for w in args.workloads.split(",") if w.strip()]
        selected_workloads = [corpus[wid] for wid in req_ids if wid in corpus]
        unknown = [wid for wid in req_ids if wid not in corpus]
        if unknown:
            raise ValueError(f"Unknown workload IDs: {unknown}")
    else:
        selected_workloads = list(corpus.values())
    if args.no_synthetic:
        selected_workloads = [w for w in selected_workloads if w.category != "synthetic_lookup"]

    gpu_info = collect_gpu_provenance()
    contract = resolve_hardware_contract(args.profile, gpu_info=gpu_info)

    zako_track = args.zako_track
    if zako_track == "auto":
        zako_track = "lamq14" if contract.profile == "rtx5070ti-16gb" else "core"

    default_model_path = args.zako_model
    if not default_model_path:
        if zako_track == "lamq14":
            default_model_path = str(REPO_ROOT / "models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB")
        else:
            default_model_path = str(REPO_ROOT / "models/Cyber-Q4_K_M/cyber_q4km.q4iq")
    model_format = infer_model_format(default_model_path)

    provenance = collect_provenance(
        repo_root=REPO_ROOT,
        contract=contract,
        gpu_info=gpu_info,
        model_path=default_model_path,
        model_identity=args.model_identity,
        quantization=args.quantization,
        model_format=model_format,
        max_seq=args.max_seq,
        max_new=args.max_new,
        corpus_sha256=corpus_sha,
    )

    ref_spec = {
        "quantization": args.quantization,
        "weights_identity": args.model_identity,
        "sha256_prefix": provenance["model"]["sha256_prefix"],
        "budget_profile": contract.profile,
    }

    overrides = {
        "zako": (args.zako_bin, args.zako_url, default_model_path, model_format),
        "llama.cpp": (
            args.llama_bin,
            args.llama_url,
            args.llama_model,
            infer_model_format(args.llama_model) if args.llama_model else model_format,
        ),
        "vllm": (
            None,
            args.vllm_url,
            args.vllm_model,
            infer_model_format(args.vllm_model) if args.vllm_model else model_format,
        ),
        "tintero": (
            args.tintero_bin,
            args.tintero_url,
            args.tintero_model,
            infer_model_format(args.tintero_model) if args.tintero_model else model_format,
        ),
        "basalt": (
            args.basalt_bin,
            args.basalt_url,
            args.basalt_model,
            infer_model_format(args.basalt_model) if args.basalt_model else model_format,
        ),
        "strata": (
            args.strata_bin,
            args.strata_url,
            args.strata_model,
            infer_model_format(args.strata_model) if args.strata_model else model_format,
        ),
    }

    engine_detection: Dict[str, Dict[str, Any]] = {}
    for eng in SUPPORTED_ENGINES:
        bin_ov, url_ov, mdl_ov, fmt_ov = overrides[eng]
        engine_detection[eng] = detect_engine_availability(
            engine=eng,
            repo_root=REPO_ROOT,
            gpu_info=gpu_info,
            model_format=fmt_ov,
            model_path=mdl_ov,
            binary_override=bin_ov,
            endpoint_url=url_ov,
            zako_track=zako_track,
        )

    zako_modes = [m.strip().lower() for m in args.zako_modes.split(",") if m.strip()]
    engine_runs: List[Dict[str, Any]] = []
    zako_spec_runs: Dict[str, List[Dict[str, Any]]] = {}

    if args.mode == "dry-run":
        # Dry-run: simulate Zako across requested speculative modes (controlled) + concurrent + external N/A or unmatched
        for sm in zako_modes:
            receipts, cmds = _build_dry_run_receipts(
                engine="zako",
                spec_mode=sm,
                serving_mode="single_stream",
                workloads=selected_workloads,
                trials=args.trials,
                contract=contract,
                corpus_sha256=corpus_sha,
            )
            zako_spec_runs[sm] = receipts
            agg = aggregate_receipts(receipts, contract=contract, vram_total_mib=gpu_info.get("vram_total_mib"))
            comp = classify_comparison(ref_spec, ref_spec)
            engine_runs.append({
                "engine": "zako",
                "spec_mode": sm,
                "serving_mode": "single_stream",
                "status": "dry_run",
                "na_reason": None,
                "quantization": args.quantization,
                "weights_identity": args.model_identity,
                "budget_profile": contract.profile,
                **comp,
                "commands": cmds,
                **agg,
                "trial_receipts": receipts,
            })

        if args.include_concurrent or args.concurrency > 1:
            conc_receipts, conc_cmds = _build_dry_run_receipts(
                engine="zako",
                spec_mode="hybrid",
                serving_mode="concurrent",
                workloads=selected_workloads,
                trials=args.trials,
                contract=contract,
                corpus_sha256=corpus_sha,
            )
            agg_c = aggregate_receipts(conc_receipts, contract=contract, vram_total_mib=gpu_info.get("vram_total_mib"))
            comp_c = classify_comparison(ref_spec, ref_spec)
            engine_runs.append({
                "engine": "zako",
                "spec_mode": "hybrid",
                "serving_mode": "concurrent",
                "status": "dry_run",
                "na_reason": None,
                "quantization": args.quantization,
                "weights_identity": args.model_identity,
                "budget_profile": contract.profile,
                **comp_c,
                "commands": conc_cmds,
                **agg_c,
                "trial_receipts": conc_receipts,
            })

        for eng in SUPPORTED_ENGINES:
            if eng == "zako":
                continue
            det = engine_detection[eng]
            reason = det["na_reason"] or "dry_run_external_not_executed"
            engine_runs.append(
                make_na_engine_record(
                    engine=eng,
                    na_reason=reason,
                    quantization=args.quantization,
                    weights_identity=args.model_identity,
                    budget_profile=contract.profile,
                )
            )
    else:
        # Live execution: Zako first
        zako_det = engine_detection["zako"]
        if not zako_det["available"]:
            for sm in zako_modes:
                engine_runs.append(
                    make_na_engine_record(
                        engine="zako",
                        na_reason=zako_det["na_reason"] or "engine_not_installed",
                        spec_mode=sm,
                        quantization=args.quantization,
                        weights_identity=args.model_identity,
                        budget_profile=contract.profile,
                    )
                )
        elif args.zako_url:
            receipts: List[Dict[str, Any]] = []
            for w in selected_workloads:
                for t in range(args.trials):
                    receipts.append(
                        _run_openai_workload_trial(
                            base_url=args.zako_url,
                            model=args.model_identity,
                            workload=w,
                            trial_idx=t,
                            max_new_cap=args.max_new,
                            concurrency=1,
                        )
                    )
            zako_spec_runs["hybrid"] = receipts
            agg = aggregate_receipts(receipts, contract=contract, vram_total_mib=gpu_info.get("vram_total_mib"), require_telemetry=False)
            comp = classify_comparison(ref_spec, ref_spec)
            engine_runs.append({
                "engine": "zako",
                "spec_mode": "hybrid",
                "serving_mode": "single_stream",
                "status": "ok",
                "na_reason": None,
                "quantization": args.quantization,
                "weights_identity": args.model_identity,
                "budget_profile": contract.profile,
                **comp,
                "commands": [f"HTTP {args.zako_url}"],
                **agg,
                "trial_receipts": receipts,
            })
            if args.include_concurrent or args.concurrency > 1:
                c_streams = max(2, args.concurrency)
                c_receipts = []
                for w in selected_workloads:
                    for t in range(args.trials):
                        c_receipts.append(
                            _run_openai_workload_trial(
                                base_url=args.zako_url,
                                model=args.model_identity,
                                workload=w,
                                trial_idx=t,
                                max_new_cap=args.max_new,
                                concurrency=c_streams,
                            )
                        )
                agg_c = aggregate_receipts(c_receipts, contract=contract, vram_total_mib=gpu_info.get("vram_total_mib"), require_telemetry=False)
                engine_runs.append({
                    "engine": "zako",
                    "spec_mode": "hybrid",
                    "serving_mode": "concurrent",
                    "status": "ok",
                    "na_reason": None,
                    "quantization": args.quantization,
                    "weights_identity": args.model_identity,
                    "budget_profile": contract.profile,
                    **comp,
                    "commands": [f"HTTP {args.zako_url} concurrency={c_streams}"],
                    **agg_c,
                    "trial_receipts": c_receipts,
                })
        else:
            tok_cands = [
                Path(args.zako_tokenizer) if args.zako_tokenizer else None,
                REPO_ROOT / "models/LookAtMyQuant-5.3-13.5GB/tokenizer.json",
                REPO_ROOT / "models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB/tokenizer.json",
                REPO_ROOT / "models/Cyber-Q4_K_M/tokenizer/tokenizer.json",
            ]
            tok_path = next((p for p in tok_cands if p is not None and p.exists()), None)
            if tok_path is None:
                for sm in zako_modes:
                    engine_runs.append(
                        make_na_engine_record(
                            engine="zako",
                            na_reason="tokenizer_not_found",
                            spec_mode=sm,
                            quantization=args.quantization,
                            weights_identity=args.model_identity,
                            budget_profile=contract.profile,
                        )
                    )
            else:
                cmd = build_zako_stdin_cmd(
                    repo_root=REPO_ROOT,
                    track=zako_track,
                    max_seq=args.max_seq,
                    zako_bin=args.zako_bin or zako_det.get("binary"),
                    model_path=args.zako_model,
                    dflash_path=args.zako_dflash,
                    vram_target_mib=contract.default_vram_mib if zako_track == "lamq14" else None,
                )
                for sm in zako_modes:
                    receipts, cmds = _run_zako_stdin_suite(
                        repo_root=REPO_ROOT,
                        cmd=cmd,
                        spec_mode=sm,
                        workloads=selected_workloads,
                        trials=args.trials,
                        warmup_trials=args.warmup_trials,
                        max_new_cap=args.max_new,
                        tokenizer_path=tok_path,
                        corpus_sha256=corpus_sha,
                    )
                    zako_spec_runs[sm] = receipts
                    agg = aggregate_receipts(receipts, contract=contract, vram_total_mib=gpu_info.get("vram_total_mib"))
                    comp = classify_comparison(ref_spec, ref_spec)
                    engine_runs.append({
                        "engine": "zako",
                        "spec_mode": sm,
                        "serving_mode": "single_stream",
                        "status": "ok",
                        "na_reason": None,
                        "quantization": args.quantization,
                        "weights_identity": args.model_identity,
                        "budget_profile": contract.profile,
                        **comp,
                        "commands": cmds,
                        **agg,
                        "trial_receipts": receipts,
                    })

        # External engines (never silently dropped!)
        for eng in SUPPORTED_ENGINES:
            if eng == "zako":
                continue
            if args.mode == "zako-only":
                engine_runs.append(
                    make_na_engine_record(
                        engine=eng,
                        na_reason="excluded_by_mode_zako_only",
                        quantization=args.quantization,
                        weights_identity=args.model_identity,
                        budget_profile=contract.profile,
                    )
                )
                continue

            det = engine_detection[eng]
            if not det["available"]:
                engine_runs.append(
                    make_na_engine_record(
                        engine=eng,
                        na_reason=det["na_reason"] or "engine_not_installed",
                        quantization=args.quantization,
                        weights_identity=args.model_identity,
                        budget_profile=contract.profile,
                    )
                )
                continue

            _, url_ov, mdl_ov, _ = overrides[eng]
            eng_quant = (
                args.llama_quantization or args.quantization
                if eng == "llama.cpp"
                else (args.vllm_quantization if eng == "vllm" else args.quantization)
            )
            cand_spec = {
                "quantization": eng_quant,
                "weights_identity": args.model_identity,
                "sha256_prefix": compute_model_sha256_prefix(mdl_ov),
                "budget_profile": contract.profile,
            }
            comp = classify_comparison(ref_spec, cand_spec)

            if url_ov:
                receipts = []
                for w in selected_workloads:
                    for t in range(args.trials):
                        receipts.append(
                            _run_openai_workload_trial(
                                base_url=url_ov,
                                model=mdl_ov or args.model_identity,
                                workload=w,
                                trial_idx=t,
                                max_new_cap=args.max_new,
                                concurrency=1,
                            )
                        )
                agg = aggregate_receipts(receipts, contract=contract, vram_total_mib=gpu_info.get("vram_total_mib"), require_telemetry=False)
                engine_runs.append({
                    "engine": eng,
                    "spec_mode": "nospec",
                    "serving_mode": "single_stream",
                    "status": "ok",
                    "na_reason": None,
                    "quantization": eng_quant,
                    "weights_identity": args.model_identity,
                    "budget_profile": contract.profile,
                    **comp,
                    "commands": [f"HTTP {url_ov}"],
                    **agg,
                    "trial_receipts": receipts,
                })
            else:
                engine_runs.append(
                    make_na_engine_record(
                        engine=eng,
                        na_reason="endpoint_or_model_not_configured",
                        quantization=eng_quant,
                        weights_identity=args.model_identity,
                        budget_profile=contract.profile,
                        comparison_info=comp,
                        detail=f"Detected {det.get('binary')} but no --{eng.split('.')[0]}-url/--model configured",
                    )
                )

    report = build_benchmark_report(
        mode=args.mode,
        provenance=provenance,
        contract=contract,
        corpus=corpus,
        engine_detection=engine_detection,
        engine_runs=engine_runs,
        trials=args.trials,
        zako_spec_runs=zako_spec_runs,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    report = run_benchmark(args)
    print(
        f"[cross-engine] mode={report['execution_mode']} "
        f"profile={report['hardware_contract']['profile']} "
        f"corpus_sha256={report['workloads']['corpus_sha256'][:16]} "
        f"controlled={len(report['comparisons']['controlled'])} "
        f"unmatched={len(report['comparisons']['unmatched'])} "
        f"na={len(report['comparisons']['na_entries'])} -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
