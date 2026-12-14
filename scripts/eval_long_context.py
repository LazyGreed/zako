#!/usr/bin/env python3
"""Long-Context Efficiency & Reasoning Evaluation Harness for zako (GitHub Issue #6).

Implements a rigorous, budget-guarded long-context evaluation suite integrated with
zako's `--serve-stdin` engine protocol, `engine_contracts.hpp` hardware profiles
(sm86 / sm120 / sm121), and existing 256K/32K harness conventions:

  - Hard 262,144 total sequence budget guard (`prompt_tokens + max_new_tokens <= 262144`)
    enforced before every test case (explicitly rejecting invalid 256K+32K claims).
  - Context tiers: 8K (8192), 32K (32768), 64K (65536), 128K (131072), near-capacity
    250K (250000 with max_new_tokens <= 2048), plus a separate 32K sustained-generation
    test (`gen32k`: short prompt + 32768 output tokens within the 262,144 budget).
  - Deterministic task suite with prespecified pass thresholds:
      1. single_needle     — single verification needle at configurable depth
      2. multi_needle      — 3+ needles planted at 10%, 50%, 90% depths
      3. multi_hop         — 3-hop chained facts across distant haystack segments
      4. distractor_coding — real buggy code module buried among distractor files
  - Strict separation of cold fresh prefill throughput/TTFT vs warm prefix-cached
    effective throughput/TTFT (never conflating cached speed with fresh prefill).
  - Profiling of chunked prefill, sparse QSA, KV format, GDN state, prefix reuse,
    decode tok/s, and peak VRAM/RSS against `engine_contracts.hpp` caps.
  - Same-weight `NOSPEC` reference comparison and automatic loading of prior-release
    baseline JSON (`docs/release_cert_256k_<profile>.json`) when present.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

# ---------------------------------------------------------------------------
# Hard Sequence Budget & Tier Constants
# ---------------------------------------------------------------------------

MAX_TOTAL_SEQ_TOKENS: int = 262144
CONTEXT_SAFETY_MARGIN: int = 16
NEAR_CAPACITY_MAX_NEW_TOKENS: int = 2048
SUSTAINED_GEN_TOKENS: int = 32768
DEFAULT_STOP_TOKENS_CSV: str = "151645,248046,248044"

CONTEXT_TIERS: Dict[str, int] = {
    "8k": 8192,
    "32k": 32768,
    "64k": 65536,
    "128k": 131072,
    "250k": 250000,
}

ALL_TIER_ORDER: Tuple[str, ...] = ("8k", "32k", "64k", "128k", "250k", "gen32k")
ALL_TASKS: Tuple[str, ...] = (
    "single_needle",
    "multi_needle",
    "multi_hop",
    "distractor_coding",
)

# Prespecified deterministic pass thresholds (score in [0.0, 1.0])
TASK_PASS_THRESHOLDS: Dict[str, float] = {
    "single_needle": 1.0,
    "multi_needle": 0.90,
    "multi_hop": 0.85,
    "distractor_coding": 0.85,
    "gen32k": 1.0,
}

DEFAULT_MAX_NEW_BY_TASK: Dict[str, int] = {
    "single_needle": 64,
    "multi_needle": 128,
    "multi_hop": 192,
    "distractor_coding": 256,
}


class SequenceBudgetError(ValueError):
    """Raised when prompt_tokens + max_new_tokens violates the 262,144 total budget."""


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

def assert_sequence_budget(
    prompt_tokens: int,
    max_new_tokens: int,
    *,
    max_seq: int = MAX_TOTAL_SEQ_TOKENS,
    safety_margin: int = 0,
    context_label: str = "",
) -> int:
    """Enforce hard runtime invariant: prompt_tokens + max_new_tokens <= 262,144.

    Explicitly rejects invalid combinations such as 256K prompt + 32K completion.
    Returns total_tokens when valid; raises SequenceBudgetError otherwise.
    """
    label = f"[{context_label}] " if context_label else ""
    if max_seq > MAX_TOTAL_SEQ_TOKENS:
        raise SequenceBudgetError(
            f"{label}max_seq ({max_seq}) exceeds hard zako architectural limit "
            f"({MAX_TOTAL_SEQ_TOKENS})."
        )
    if prompt_tokens <= 0:
        raise SequenceBudgetError(
            f"{label}prompt_tokens must be positive (got {prompt_tokens})."
        )
    if max_new_tokens <= 0:
        raise SequenceBudgetError(
            f"{label}max_new_tokens must be positive (got {max_new_tokens})."
        )
    if safety_margin < 0:
        raise SequenceBudgetError(
            f"{label}safety_margin must be non-negative (got {safety_margin})."
        )
    usable_ceiling = max_seq - safety_margin
    total = int(prompt_tokens) + int(max_new_tokens)
    if total > usable_ceiling:
        raise SequenceBudgetError(
            f"{label}Total sequence budget exceeded: prompt_tokens ({prompt_tokens}) + "
            f"max_new_tokens ({max_new_tokens}) = {total} > {usable_ceiling} "
            f"(hard cap {MAX_TOTAL_SEQ_TOKENS}, margin={safety_margin}). "
            f"256K prompt + 32K completion is invalid; evaluate 250K retrieval and "
            f"32K sustained generation separately."
        )
    return total


# ---------------------------------------------------------------------------
# Hardware Profiles (synced with engines/zako/csrc/core/engine_contracts.hpp)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProfileContract:
    profile: str
    contract_name: str
    default_track: str
    ram_cap_mib: float
    vram_cap_mib: float
    default_vram_mib: float
    max_cpu_threads: int
    unified_memory: bool
    baseline_glob: str


PROFILE_CONTRACTS: Dict[str, ProfileContract] = {
    "sm86": ProfileContract(
        profile="sm86",
        contract_name="rtx3050-6gb",
        default_track="core",
        ram_cap_mib=10000.0,
        vram_cap_mib=5050.0,
        default_vram_mib=5050.0,
        max_cpu_threads=8,
        unified_memory=False,
        baseline_glob="release_cert_256k_sm86*.json",
    ),
    "sm120": ProfileContract(
        profile="sm120",
        contract_name="rtx5070ti-16gb",
        default_track="lamq14",
        ram_cap_mib=10000.0,
        vram_cap_mib=11412.0,
        default_vram_mib=10850.0,
        max_cpu_threads=12,
        unified_memory=False,
        baseline_glob="release_cert_256k_sm120*.json",
    ),
    "sm121": ProfileContract(
        profile="sm121",
        contract_name="gb10-30gb",
        default_track="lamq14",
        ram_cap_mib=30720.0,
        vram_cap_mib=30720.0,
        default_vram_mib=28672.0,
        max_cpu_threads=8,
        unified_memory=True,
        baseline_glob="release_cert_256k_sm121*.json",
    ),
}


def resolve_profile_contract(profile: str) -> ProfileContract:
    key = profile.strip().lower().replace("_", "")
    aliases = {
        "sm86": "sm86",
        "rtx3050": "sm86",
        "rtx3050-6gb": "sm86",
        "ampere": "sm86",
        "sm120": "sm120",
        "sm120a": "sm120",
        "rtx5070ti": "sm120",
        "rtx5070ti-16gb": "sm120",
        "blackwell": "sm120",
        "sm121": "sm121",
        "sm121a": "sm121",
        "gb10": "sm121",
        "gb10-30gb": "sm121",
        "dgx": "sm121",
    }
    canonical = aliases.get(key)
    if canonical is None:
        raise ValueError(
            f"Unsupported profile {profile!r}; expected one of: sm86, sm120, sm121"
        )
    return PROFILE_CONTRACTS[canonical]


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


def query_process_vram_mib(pid: int, smi_bin: Optional[str] = None) -> Optional[float]:
    """Query per-process GPU VRAM via nvidia-smi --query-compute-apps for pid and descendants."""
    exe = smi_bin or "nvidia-smi"
    tracked = set(_collect_descendant_pids(int(pid)))
    try:
        out = subprocess.check_output(
            [exe, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
        ).strip()
        if not out:
            return None
        total = 0.0
        matched = False
        for line in out.splitlines():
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
    except Exception:
        return None


def parse_ledger_vram_mib(stderr_lines: Sequence[str]) -> Optional[float]:
    """Extract peak Zako engine [MEM]/ledger VRAM (MiB) reported on stderr."""
    peak: Optional[float] = None
    pat = re.compile(
        r"(?:\[MEM\][^\n]*?(?:vram|ledger)[^\d\n]*?(\d+(?:\.\d+)?)\s*MiB"
        r'|"(?:ledger_)?vram_mib"\s*:\s*(\d+(?:\.\d+)?))',
        re.I,
    )
    for ln in stderr_lines:
        for m in pat.finditer(ln):
            raw = m.group(1) or m.group(2)
            if raw is not None:
                val = float(raw)
                peak = val if peak is None else max(peak, val)
    return peak


def check_resource_caps(
    contract: ProfileContract,
    peak_vram_mib: Optional[float],
    peak_rss_mib: float,
    *,
    observed_gpu_vram_mib: Optional[float] = None,
    ledger_vram_mib: Optional[float] = None,
    vram_accounting_source: str = "unknown",
    unified_vram_na: bool = False,
) -> Dict[str, Any]:
    """Validate Zako process/ledger VRAM and RSS against engine_contracts.hpp caps.

    On unified-memory profiles (e.g. GB10 / sm_121a) where nvidia-smi reports [N/A]
    (peak_vram_mib is None or < 0), validates unified RSS / engine ledger against the
    unified memory cap instead of falsely failing discrete VRAM.
    """
    obs_gpu = round(observed_gpu_vram_mib, 1) if (observed_gpu_vram_mib is not None and observed_gpu_vram_mib >= 0.0) else None
    if contract.unified_memory:
        is_na = unified_vram_na or (peak_vram_mib is None) or (peak_vram_mib < 0.0)
        cap_unified = min(contract.vram_cap_mib, contract.ram_cap_mib)
        ram_ok = (peak_rss_mib >= 0.0) and (peak_rss_mib <= contract.ram_cap_mib)
        if is_na:
            eff_unified = max(max(0.0, peak_rss_mib), max(0.0, float(ledger_vram_mib or 0.0)))
            unified_ok = (peak_rss_mib >= 0.0) and (eff_unified <= cap_unified)
            vram_ok = unified_ok
            reported_vram = round(float(ledger_vram_mib), 1) if ledger_vram_mib is not None else None
        else:
            assert peak_vram_mib is not None
            eff_unified = max(0.0, peak_vram_mib) + max(0.0, peak_rss_mib)
            vram_ok = (peak_vram_mib >= 0.0) and (peak_vram_mib <= contract.vram_cap_mib)
            unified_ok = eff_unified <= cap_unified
            reported_vram = round(peak_vram_mib, 1)
        passed = vram_ok and ram_ok and unified_ok
        return {
            "passed": passed,
            "vram_cap_pass": vram_ok,
            "ram_cap_pass": ram_ok,
            "unified_cap_pass": unified_ok,
            "peak_vram_mib": reported_vram,
            "observed_gpu_vram_mib": obs_gpu,
            "vram_accounting_source": "unified_rss_ledger" if is_na else vram_accounting_source,
            "unified_vram_na": is_na,
            "peak_rss_mib": round(peak_rss_mib, 1),
            "combined_mib": round(eff_unified, 1),
            "vram_cap_mib": contract.vram_cap_mib,
            "ram_cap_mib": contract.ram_cap_mib,
            "unified_memory": True,
        }
    eff_vram = peak_vram_mib if peak_vram_mib is not None else -1.0
    vram_ok = (eff_vram >= 0.0) and (eff_vram <= contract.vram_cap_mib)
    ram_ok = (peak_rss_mib >= 0.0) and (peak_rss_mib <= contract.ram_cap_mib)
    return {
        "passed": vram_ok and ram_ok,
        "vram_cap_pass": vram_ok,
        "ram_cap_pass": ram_ok,
        "unified_cap_pass": None,
        "peak_vram_mib": round(eff_vram, 1) if eff_vram >= 0.0 else None,
        "observed_gpu_vram_mib": obs_gpu,
        "vram_accounting_source": vram_accounting_source,
        "unified_vram_na": False,
        "peak_rss_mib": round(peak_rss_mib, 1),
        "combined_mib": None,
        "vram_cap_mib": contract.vram_cap_mib,
        "ram_cap_mib": contract.ram_cap_mib,
        "unified_memory": False,
    }


# ---------------------------------------------------------------------------
# Tokenizer Protocol & Fast Deterministic Dry-Run Tokenizer
# ---------------------------------------------------------------------------


class TokenizerLike(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]: ...
    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str: ...


class DeterministicWhitespaceTokenizer:
    """Zero-dependency reversible word/punctuation tokenizer for dry-run & unit tests.

    Provides exact deterministic token counts and lossless round-trip decoding
    without requiring multi-megabyte model tokenizer files on disk.
    """

    _PAT = re.compile(r"\S+|\s+")

    def __init__(self) -> None:
        self._tok_to_id: Dict[str, int] = {}
        self._id_to_tok: Dict[int, str] = {}
        self._next_id = 100

    @property
    def vocab_size(self) -> int:
        return max(self._next_id + 1, 152064)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids: List[int] = []
        for piece in self._PAT.findall(text):
            tid = self._tok_to_id.get(piece)
            if tid is None:
                tid = self._next_id
                self._tok_to_id[piece] = tid
                self._id_to_tok[tid] = piece
                self._next_id += 1
            ids.append(tid)
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return "".join(self._id_to_tok.get(int(tid), "") for tid in ids)


def load_tokenizer(track: str, *, dry_run: bool = False) -> Tuple[TokenizerLike, int]:
    """Load PureQwen4Tokenizer for live runs, or DeterministicWhitespaceTokenizer for dry-run."""
    if dry_run:
        tok = DeterministicWhitespaceTokenizer()
        return tok, tok.vocab_size
    try:
        from bench_256k_full import TOK_PATH_BY_TRACK
        from bench_p2_matrix import PureQwen4Tokenizer

        tok_path = TOK_PATH_BY_TRACK[track]
        if tok_path.exists():
            tok = PureQwen4Tokenizer(tok_path)
            vocab_size = max(tok.id_to_tok.keys()) + 1
            return tok, vocab_size
    except Exception:
        pass
    tok = DeterministicWhitespaceTokenizer()
    return tok, tok.vocab_size


# ---------------------------------------------------------------------------
# Haystack & Prompt Generators
# ---------------------------------------------------------------------------

HAYSTACK_BLOCKS: Tuple[str, ...] = (
    (
        "Cluster telemetry snapshot: node-alpha-04 reported PCIe Gen5 link speed 32.0 GT/s, "
        "NUMA node 0 memory bandwidth steady at 61.4 GB/s, thermal margin 24C, fan duty 48%, "
        "storage NVMe queue depth 16, zero uncorrected ECC errors across all DIMM channels.\n"
    ),
    (
        "Scheduler dispatch log: batch-id 48192 completed 64 micro-tasks with median latency "
        "1.42 ms and p99 latency 4.88 ms; worker pool utilization hovered around 72.5% while "
        "checkpoint compaction finished cleanly without stalling foreground RPC traffic.\n"
    ),
    (
        "Network fabric digest: RDMA RoCEv2 counters recorded 0.00% packet drop over the last "
        "300-second window, ECN markings stayed below 0.3%, ring buffer watermark remained at "
        "18%, and BGP session timers refreshed on schedule across all four spine switches.\n"
    ),
    (
        "Distributed KV store heartbeat: shard-17 replication lag measured 0.9 ms, write-ahead "
        "log fsync throughput sustained 14,200 IOPS, bloom filter false-positive rate held at "
        "0.008, and background scrub verified 4,096 contiguous 4 MiB blocks with zero drift.\n"
    ),
    (
        "Build pipeline artifact note: deterministic compiler cache hit rate reached 94.1%, "
        "container image layers verified via SHA-256 manifest digest, static analysis reported "
        "zero critical findings, and canary rollout progressed through zone-b without alerts.\n"
    ),
    (
        "Observability rollup: Prometheus scrape duration averaged 11.3 ms across 128 targets, "
        "time-series cardinality stayed within the 1.2M budget, alertmanager silence list had "
        "zero active overrides, and synthetic probe checks returned HTTP 200 in all regions.\n"
    ),
)

DISTRACTOR_CODE_MODULES: Tuple[str, ...] = (
    (
        "\n# --- file: src/net/retry_policy.py ---\n"
        "def compute_backoff_ms(attempt: int, base_ms: int = 50, cap_ms: int = 5000) -> int:\n"
        "    if attempt < 0:\n"
        "        return base_ms\n"
        "    delay = base_ms * (2 ** min(attempt, 10))\n"
        "    return min(delay, cap_ms)\n"
    ),
    (
        "\n# --- file: src/storage/ring_buffer.py ---\n"
        "class FixedRing:\n"
        "    def __init__(self, capacity: int) -> None:\n"
        "        self.capacity = max(1, capacity)\n"
        "        self.items = []\n"
        "    def push(self, item):\n"
        "        if len(self.items) >= self.capacity:\n"
        "            self.items.pop(0)\n"
        "        self.items.append(item)\n"
    ),
    (
        "\n# --- file: src/metrics/histogram.py ---\n"
        "def quantile_index(count: int, q: float) -> int:\n"
        "    if count <= 0:\n"
        "        return 0\n"
        "    idx = int(round((count - 1) * max(0.0, min(1.0, q))))\n"
        "    return idx\n"
    ),
    (
        "\n# --- file: src/sched/token_bucket.py ---\n"
        "def refill_tokens(current: float, elapsed_s: float, rate: float, burst: float) -> float:\n"
        "    return min(burst, current + max(0.0, elapsed_s) * rate)\n"
    ),
)

TARGET_BUGGY_MODULE_PATH = "src/kv/paged_allocator.py"
TARGET_BUGGY_FUNCTION = "reserve_kv_blocks"
TARGET_BUGGY_MODULE = (
    f"\n# --- file: {TARGET_BUGGY_MODULE_PATH} ---\n"
    "def reserve_kv_blocks(prompt_tokens: int, max_new_tokens: int, max_seq: int = 262144, block_size: int = 16) -> int:\n"
    "    \"\"\"Return required KV blocks if total tokens fit within max_seq, else raise ValueError.\"\"\"\n"
    "    total_tokens = prompt_tokens + max_new_tokens\n"
    "    # BUG: uses '>' on prompt_tokens only instead of enforcing total_tokens > max_seq,\n"
    "    # and uses floor division '//' instead of ceiling division '(total_tokens + block_size - 1) // block_size'.\n"
    "    if prompt_tokens > max_seq:\n"
    "        raise ValueError('sequence budget exceeded')\n"
    "    return total_tokens // block_size\n"
)


@dataclass
class EvalPromptCase:
    case_id: str
    task_type: str
    tier: str
    target_context_tokens: int
    prompt_ids: List[int]
    prompt_tokens: int
    max_new_tokens: int
    expected: Dict[str, Any]
    needle_depths: List[float]
    prefix_salt: str
    warm_suffix_ids: Optional[List[int]] = None
    warm_prompt_ids: Optional[List[int]] = None
    warm_expected: Optional[Dict[str, Any]] = None
    threshold: float = 1.0


def _fill_tokens(block_id_lists: List[List[int]], target_len: int, start_idx: int = 0) -> Tuple[List[int], int]:
    """Deterministically fill exactly target_len tokens by cycling block_id_lists."""
    if target_len <= 0:
        return [], start_idx
    out: List[int] = []
    idx = start_idx
    n_blocks = len(block_id_lists)
    while len(out) < target_len:
        out.extend(block_id_lists[idx % n_blocks])
        idx += 1
    return out[:target_len], idx


def _assemble_haystack_with_inserts(
    tok: TokenizerLike,
    prefix_text: str,
    suffix_text: str,
    inserts: List[Tuple[float, str]],
    target_tokens: int,
    filler_blocks: Sequence[str] = HAYSTACK_BLOCKS,
) -> Tuple[List[int], List[float]]:
    """Place multiple ordered (depth_fraction, text) inserts at exact target depths."""
    prefix_ids = tok.encode(prefix_text, add_special_tokens=False)
    suffix_ids = tok.encode(suffix_text, add_special_tokens=False)
    insert_items = sorted(inserts, key=lambda x: x[0])
    insert_id_lists = [tok.encode(txt, add_special_tokens=False) for _, txt in insert_items]
    block_id_lists = [tok.encode(b, add_special_tokens=False) for b in filler_blocks]

    fixed_len = len(prefix_ids) + len(suffix_ids) + sum(len(x) for x in insert_id_lists)
    filler_budget = max(64, target_tokens - fixed_len)

    # Convert relative depth fractions into filler segment lengths
    clamped_depths = [max(0.02, min(0.98, d)) for d, _ in insert_items]
    seg_targets: List[int] = []
    prev_pos = 0
    for d in clamped_depths:
        pos = int(round(filler_budget * d))
        pos = max(prev_pos, min(filler_budget, pos))
        seg_targets.append(pos - prev_pos)
        prev_pos = pos
    seg_targets.append(filler_budget - prev_pos)

    full_ids: List[int] = list(prefix_ids)
    actual_positions: List[int] = []
    blk_idx = 0
    for i, ins_ids in enumerate(insert_id_lists):
        seg, blk_idx = _fill_tokens(block_id_lists, seg_targets[i], blk_idx)
        full_ids.extend(seg)
        actual_positions.append(len(full_ids))
        full_ids.extend(ins_ids)
    tail_seg, _ = _fill_tokens(block_id_lists, seg_targets[-1], blk_idx)
    full_ids.extend(tail_seg)
    full_ids.extend(suffix_ids)

    total_len = max(1, len(full_ids))
    actual_depths = [round(p / total_len, 4) for p in actual_positions]
    return full_ids, actual_depths


def _cap_max_new_for_tier(tier: str, requested_max_new: int) -> int:
    if tier == "250k":
        return min(requested_max_new, NEAR_CAPACITY_MAX_NEW_TOKENS)
    return requested_max_new


def build_single_needle_case(
    tok: TokenizerLike,
    tier: str,
    target_tokens: int,
    *,
    depth: float = 0.50,
    max_new_tokens: int = DEFAULT_MAX_NEW_BY_TASK["single_needle"],
    salt: str = "cold-single-01",
) -> EvalPromptCase:
    max_new = _cap_max_new_for_tier(tier, max_new_tokens)
    code = f"ZAKO-LC-{tier.upper()}-7394-OMEGA"
    needle = (
        f"\n[CRITICAL AUDIT RECORD {tier.upper()}] The secret deployment verification code "
        f"for Project Kestrel-9 is: {code}. Preserve this exact verification code.\n"
    )
    prefix = (
        f"<|im_start|>user\n[RUN_SALT={salt}]\n"
        "You are auditing a long system log archive. Read carefully.\n\n"
    )
    suffix = (
        "\nBased on the audit logs above, what is the exact secret deployment verification code "
        "for Project Kestrel-9? Output ONLY the verification code."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    warm_suffix = (
        "\nConfirm the exact secret deployment verification code for Project Kestrel-9 "
        "from the archive above in uppercase with no commentary."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    prompt_ids, depths = _assemble_haystack_with_inserts(
        tok, prefix, suffix, [(depth, needle)], target_tokens
    )
    suffix_ids = tok.encode(suffix, add_special_tokens=False)
    warm_suffix_ids = tok.encode(warm_suffix, add_special_tokens=False)
    shared_prefix_ids = prompt_ids[: len(prompt_ids) - len(suffix_ids)]
    warm_prompt_ids = shared_prefix_ids + warm_suffix_ids

    assert_sequence_budget(len(prompt_ids), max_new, context_label=f"single_needle:{tier}:cold")
    assert_sequence_budget(len(warm_prompt_ids), max_new, context_label=f"single_needle:{tier}:warm")

    return EvalPromptCase(
        case_id=f"single_needle_{tier}",
        task_type="single_needle",
        tier=tier,
        target_context_tokens=target_tokens,
        prompt_ids=prompt_ids,
        prompt_tokens=len(prompt_ids),
        max_new_tokens=max_new,
        expected={"code": code},
        needle_depths=depths,
        prefix_salt=salt,
        warm_suffix_ids=warm_suffix_ids,
        warm_prompt_ids=warm_prompt_ids,
        warm_expected={"code": code},
        threshold=TASK_PASS_THRESHOLDS["single_needle"],
    )


def build_multi_needle_case(
    tok: TokenizerLike,
    tier: str,
    target_tokens: int,
    *,
    depths: Sequence[float] = (0.10, 0.50, 0.90),
    max_new_tokens: int = DEFAULT_MAX_NEW_BY_TASK["multi_needle"],
    salt: str = "cold-multi-01",
) -> EvalPromptCase:
    if len(depths) < 3:
        raise ValueError("multi_needle requires at least 3 needle depths")
    max_new = _cap_max_new_for_tier(tier, max_new_tokens)
    needles = [
        (depths[0], f"ALPHA-{tier.upper()}-1042", "Shard Alpha checkpoint token"),
        (depths[1], f"BETA-{tier.upper()}-5589", "Shard Beta checkpoint token"),
        (depths[2], f"GAMMA-{tier.upper()}-9137", "Shard Gamma checkpoint token"),
    ]
    for idx in range(3, len(depths)):
        needles.append(
            (depths[idx], f"DELTA{idx}-{tier.upper()}-{2000 + idx}", f"Shard Delta-{idx} checkpoint token")
        )
    inserts = [
        (d, f"\n[CHECKPOINT MANIFEST] {label} = {val}. Record verbatim.\n")
        for d, val, label in needles
    ]
    prefix = (
        f"<|im_start|>user\n[RUN_SALT={salt}]\n"
        "You are inspecting a multi-shard telemetry archive containing checkpoint tokens.\n\n"
    )
    suffix = (
        "\nList ALL checkpoint tokens (Shard Alpha, Shard Beta, Shard Gamma"
        + ("" if len(needles) == 3 else ", and all Shard Delta tokens")
        + ") separated by commas."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    warm_suffix = (
        "\nRepeat ALL checkpoint tokens found in the archive above as a comma-separated list."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    prompt_ids, actual_depths = _assemble_haystack_with_inserts(
        tok, prefix, suffix, inserts, target_tokens
    )
    suffix_ids = tok.encode(suffix, add_special_tokens=False)
    warm_suffix_ids = tok.encode(warm_suffix, add_special_tokens=False)
    warm_prompt_ids = prompt_ids[: len(prompt_ids) - len(suffix_ids)] + warm_suffix_ids

    assert_sequence_budget(len(prompt_ids), max_new, context_label=f"multi_needle:{tier}:cold")
    assert_sequence_budget(len(warm_prompt_ids), max_new, context_label=f"multi_needle:{tier}:warm")

    expected_codes = [val for _, val, _ in needles]
    return EvalPromptCase(
        case_id=f"multi_needle_{tier}",
        task_type="multi_needle",
        tier=tier,
        target_context_tokens=target_tokens,
        prompt_ids=prompt_ids,
        prompt_tokens=len(prompt_ids),
        max_new_tokens=max_new,
        expected={"needles": expected_codes},
        needle_depths=actual_depths,
        prefix_salt=salt,
        warm_suffix_ids=warm_suffix_ids,
        warm_prompt_ids=warm_prompt_ids,
        warm_expected={"needles": expected_codes},
        threshold=TASK_PASS_THRESHOLDS["multi_needle"],
    )


def build_multi_hop_case(
    tok: TokenizerLike,
    tier: str,
    target_tokens: int,
    *,
    depths: Tuple[float, float, float] = (0.15, 0.50, 0.85),
    max_new_tokens: int = DEFAULT_MAX_NEW_BY_TASK["multi_hop"],
    salt: str = "cold-multihop-01",
) -> EvalPromptCase:
    max_new = _cap_max_new_for_tier(tier, max_new_tokens)
    project_name = f"Project Hyperion-{tier.upper()}"
    codename = f"CODENAME-ORION-{tier.upper()}"
    vault_id = f"VAULT-4418-{tier.upper()}"
    final_key = f"ROTATION-KEY-8821-{tier.upper()}"

    hop1 = f"\n[GOVERNANCE LOG A] {project_name} is assigned internal codename {codename}.\n"
    hop2 = f"\n[GOVERNANCE LOG B] All keys for {codename} are stored in hardware security module {vault_id}.\n"
    hop3 = f"\n[GOVERNANCE LOG C] Hardware security module {vault_id} active rotation key is {final_key}.\n"

    prefix = (
        f"<|im_start|>user\n[RUN_SALT={salt}]\n"
        "You are tracing a multi-hop governance audit trail across distant log segments.\n\n"
    )
    suffix = (
        f"\nBy following the governance chain from {project_name} to its codename, then its HSM vault, "
        "state the codename, vault ID, and active rotation key."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    warm_suffix = (
        f"\nSummarize the 3-hop chain for {project_name}: codename -> vault ID -> rotation key."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    prompt_ids, actual_depths = _assemble_haystack_with_inserts(
        tok,
        prefix,
        suffix,
        [(depths[0], hop1), (depths[1], hop2), (depths[2], hop3)],
        target_tokens,
    )
    suffix_ids = tok.encode(suffix, add_special_tokens=False)
    warm_suffix_ids = tok.encode(warm_suffix, add_special_tokens=False)
    warm_prompt_ids = prompt_ids[: len(prompt_ids) - len(suffix_ids)] + warm_suffix_ids

    assert_sequence_budget(len(prompt_ids), max_new, context_label=f"multi_hop:{tier}:cold")
    assert_sequence_budget(len(warm_prompt_ids), max_new, context_label=f"multi_hop:{tier}:warm")

    expected = {
        "hops": [codename, vault_id],
        "final_answer": final_key,
    }
    return EvalPromptCase(
        case_id=f"multi_hop_{tier}",
        task_type="multi_hop",
        tier=tier,
        target_context_tokens=target_tokens,
        prompt_ids=prompt_ids,
        prompt_tokens=len(prompt_ids),
        max_new_tokens=max_new,
        expected=expected,
        needle_depths=actual_depths,
        prefix_salt=salt,
        warm_suffix_ids=warm_suffix_ids,
        warm_prompt_ids=warm_prompt_ids,
        warm_expected=expected,
        threshold=TASK_PASS_THRESHOLDS["multi_hop"],
    )


def build_distractor_coding_case(
    tok: TokenizerLike,
    tier: str,
    target_tokens: int,
    *,
    depth: float = 0.60,
    max_new_tokens: int = DEFAULT_MAX_NEW_BY_TASK["distractor_coding"],
    salt: str = "cold-coding-01",
) -> EvalPromptCase:
    max_new = _cap_max_new_for_tier(tier, max_new_tokens)
    prefix = (
        f"<|im_start|>user\n[RUN_SALT={salt}]\n"
        "You are reviewing a large repository dump with many unrelated modules.\n\n"
    )
    suffix = (
        "\nLocate the module that reserves KV cache blocks (`reserve_kv_blocks`). "
        "State: (1) the exact file path, (2) the fixed boundary check (`total_tokens > max_seq`), "
        "and (3) the fixed ceiling division expression (`(total_tokens + block_size - 1) // block_size`)."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    warm_suffix = (
        "\nProvide the file path and exact corrected boundary check and ceiling-block return expression "
        "for `reserve_kv_blocks`."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    prompt_ids, actual_depths = _assemble_haystack_with_inserts(
        tok,
        prefix,
        suffix,
        [(depth, TARGET_BUGGY_MODULE)],
        target_tokens,
        filler_blocks=DISTRACTOR_CODE_MODULES,
    )
    suffix_ids = tok.encode(suffix, add_special_tokens=False)
    warm_suffix_ids = tok.encode(warm_suffix, add_special_tokens=False)
    warm_prompt_ids = prompt_ids[: len(prompt_ids) - len(suffix_ids)] + warm_suffix_ids

    assert_sequence_budget(len(prompt_ids), max_new, context_label=f"distractor_coding:{tier}:cold")
    assert_sequence_budget(len(warm_prompt_ids), max_new, context_label=f"distractor_coding:{tier}:warm")

    expected = {
        "file_path": TARGET_BUGGY_MODULE_PATH,
        "function": TARGET_BUGGY_FUNCTION,
        "required_clauses": [
            "total_tokens > max_seq",
            "(total_tokens + block_size - 1) // block_size",
        ],
    }
    return EvalPromptCase(
        case_id=f"distractor_coding_{tier}",
        task_type="distractor_coding",
        tier=tier,
        target_context_tokens=target_tokens,
        prompt_ids=prompt_ids,
        prompt_tokens=len(prompt_ids),
        max_new_tokens=max_new,
        expected=expected,
        needle_depths=actual_depths,
        prefix_salt=salt,
        warm_suffix_ids=warm_suffix_ids,
        warm_prompt_ids=warm_prompt_ids,
        warm_expected=expected,
        threshold=TASK_PASS_THRESHOLDS["distractor_coding"],
    )


def build_sustained_32k_gen_case(
    tok: TokenizerLike,
    *,
    max_new_tokens: int = SUSTAINED_GEN_TOKENS,
    salt: str = "cold-gen32k-01",
) -> EvalPromptCase:
    prompt_text = (
        f"<|im_start|>user\n[RUN_SALT={salt}]\n"
        "Write an exhaustive, deeply detailed systems engineering manual for building a "
        "high-throughput GPU inference engine from scratch in CUDA C++ and Python. "
        "Organize it into numbered chapters (Chapter 1 through Chapter 200), each with "
        "concrete algorithms, memory layouts, kernel pseudocode, and performance equations. "
        "Continue writing seamlessly without summarizing or stopping early."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
    assert_sequence_budget(len(prompt_ids), max_new_tokens, context_label="gen32k")
    return EvalPromptCase(
        case_id="sustained_gen_32k",
        task_type="gen32k",
        tier="gen32k",
        target_context_tokens=len(prompt_ids),
        prompt_ids=prompt_ids,
        prompt_tokens=len(prompt_ids),
        max_new_tokens=max_new_tokens,
        expected={"target_gen_tokens": max_new_tokens},
        needle_depths=[],
        prefix_salt=salt,
        threshold=TASK_PASS_THRESHOLDS["gen32k"],
    )


# ---------------------------------------------------------------------------
# Deterministic Scorers & Threshold Grading
# ---------------------------------------------------------------------------


def score_single_needle(output_text: str, expected: Dict[str, Any]) -> Dict[str, Any]:
    code = str(expected["code"])
    matched = code in output_text
    score = 1.0 if matched else 0.0
    threshold = TASK_PASS_THRESHOLDS["single_needle"]
    return {
        "score": score,
        "threshold": threshold,
        "passed": score >= threshold,
        "exact_match": matched,
        "expected": code,
    }


def score_multi_needle(output_text: str, expected: Dict[str, Any]) -> Dict[str, Any]:
    needles = [str(n) for n in expected["needles"]]
    found = [n for n in needles if n in output_text]
    missing = [n for n in needles if n not in output_text]
    score = round(len(found) / max(1, len(needles)), 4)
    threshold = TASK_PASS_THRESHOLDS["multi_needle"]
    return {
        "score": score,
        "threshold": threshold,
        "passed": score >= threshold,
        "found_count": len(found),
        "total_needles": len(needles),
        "missing_needles": missing,
    }


def score_multi_hop(output_text: str, expected: Dict[str, Any]) -> Dict[str, Any]:
    hops = [str(h) for h in expected.get("hops", [])]
    final_answer = str(expected["final_answer"])
    final_ok = final_answer in output_text
    hops_found = [h for h in hops if h in output_text]
    # Weight final derived answer 70% + intermediate hops 30%
    hop_frac = (len(hops_found) / len(hops)) if hops else 1.0
    score = round((0.70 if final_ok else 0.0) + 0.30 * hop_frac, 4)
    threshold = TASK_PASS_THRESHOLDS["multi_hop"]
    return {
        "score": score,
        "threshold": threshold,
        "passed": final_ok and (score >= threshold),
        "final_answer_match": final_ok,
        "hops_found": len(hops_found),
        "hops_total": len(hops),
    }


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def score_distractor_coding(output_text: str, expected: Dict[str, Any]) -> Dict[str, Any]:
    norm = _normalize_ws(output_text)
    file_ok = str(expected["file_path"]) in norm
    fn_ok = str(expected["function"]) in norm
    clauses = [str(c) for c in expected.get("required_clauses", [])]
    clauses_ok = [c for c in clauses if _normalize_ws(c) in norm]

    # 20% file path, 10% function name, 70% required fix clauses
    clause_frac = (len(clauses_ok) / len(clauses)) if clauses else 1.0
    score = round((0.20 if file_ok else 0.0) + (0.10 if fn_ok else 0.0) + 0.70 * clause_frac, 4)
    threshold = TASK_PASS_THRESHOLDS["distractor_coding"]
    return {
        "score": score,
        "threshold": threshold,
        "passed": (len(clauses_ok) == len(clauses)) and (score >= threshold),
        "file_path_match": file_ok,
        "function_match": fn_ok,
        "clauses_matched": len(clauses_ok),
        "clauses_total": len(clauses),
    }


def score_case(case: EvalPromptCase, output_text: str) -> Dict[str, Any]:
    if case.task_type == "single_needle":
        return score_single_needle(output_text, case.expected)
    if case.task_type == "multi_needle":
        return score_multi_needle(output_text, case.expected)
    if case.task_type == "multi_hop":
        return score_multi_hop(output_text, case.expected)
    if case.task_type == "distractor_coding":
        return score_distractor_coding(output_text, case.expected)
    raise ValueError(f"Unsupported task_type for text scoring: {case.task_type!r}")


# ---------------------------------------------------------------------------
# Cold vs Warm Separation & Telemetry Parsing
# ---------------------------------------------------------------------------


def compute_cold_vs_warm_metrics(
    prompt_tokens: int,
    cold_ttft_s: float,
    cold_prefill_tps: float,
    warm_ttft_s: float,
    warm_effective_tps: float,
    prefix_cache_hit_tokens: int,
    *,
    cold_cache_busted: bool = True,
) -> Dict[str, Any]:
    """Build strictly separated cold fresh prefill vs warm prefix-cache metrics."""
    if not cold_cache_busted:
        raise ValueError("Cold prefill measurement must have cold_cache_busted=True")
    if cold_ttft_s <= 0 or warm_ttft_s <= 0:
        raise ValueError("TTFT measurements must be positive")
    if prefix_cache_hit_tokens < 0 or prefix_cache_hit_tokens > prompt_tokens:
        raise ValueError(
            f"prefix_cache_hit_tokens ({prefix_cache_hit_tokens}) out of [0, {prompt_tokens}]"
        )
    reuse_ratio = round(prefix_cache_hit_tokens / max(1, prompt_tokens), 4)
    ttft_speedup = round(cold_ttft_s / max(1e-6, warm_ttft_s), 3)
    return {
        "cold_prefill": {
            "cache_busted": True,
            "fresh_prompt_tokens": prompt_tokens,
            "ttft_s": round(cold_ttft_s, 4),
            "fresh_prefill_tps": round(cold_prefill_tps, 2),
        },
        "warm_prefix_cache": {
            "prefix_reused": prefix_cache_hit_tokens > 0,
            "prefix_cache_hit_tokens": prefix_cache_hit_tokens,
            "prefix_reuse_ratio": reuse_ratio,
            "ttft_s": round(warm_ttft_s, 4),
            "effective_prefill_tps": round(warm_effective_tps, 2),
            "ttft_speedup_vs_cold": ttft_speedup,
        },
        "separation_verified": True,
    }


def parse_done_line(done_line: str) -> Dict[str, Any]:
    """Parse both positional (`DONE <gen> <pf_tps> <dec_tps> <avg_acc>`) and key=val DONE lines."""
    out: Dict[str, Any] = {"raw": done_line}
    parts = done_line.strip().split()[1:]
    positional: List[float] = []
    for part in parts:
        if "=" in part:
            k, v = part.split("=", 1)
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
        else:
            try:
                positional.append(float(part))
            except ValueError:
                pass
    if positional and "prefill_tps" not in out:
        if len(positional) >= 1:
            out.setdefault("gen_len", int(positional[0]))
        if len(positional) >= 2:
            out.setdefault("prefill_tps", positional[1])
        if len(positional) >= 3:
            out.setdefault("decode_tps", positional[2])
        if len(positional) >= 4:
            out.setdefault("avg_acc", positional[3])
    return out


def parse_engine_telemetry(stderr_lines: Sequence[str]) -> Dict[str, Any]:
    """Extract chunked prefill, sparse QSA, KV format, GDN state, and prefix reuse from engine logs."""
    blob = "\n".join(stderr_lines)
    kv_match = re.search(r"(?:kv[_ ]?format|kv[_ ]?cache)\s*[:=]\s*([A-Za-z0-9_.\-]+)", blob, re.I)
    chunk_match = re.search(r"chunk(?:ed)?[_ ]?prefill[^\n]*?(\d+)", blob, re.I)
    qsa_match = re.search(r"(?:sparse[_ ]?qsa|qsa)[^\n]*?(enabled|on|active|disabled|off|\d+)", blob, re.I)
    gdn_match = re.search(r"gdn[_ ]?state[^\n]*?([\d.]+\s*(?:MiB|MB|KB|layers?))", blob, re.I)
    prefix_match = re.search(r"prefix[_ ]?(?:cache|reuse)[^\n]*?(hit|enabled|on|disabled|off|\d+)", blob, re.I)
    has_nan_or_cuda_err = any(
        k in blob.lower() for k in ("nan", "cuda error", "illegal memory", "out of memory")
    )
    return {
        "chunked_prefill": {
            "detected": chunk_match is not None,
            "chunk_size_tokens": int(chunk_match.group(1)) if chunk_match else None,
        },
        "sparse_qsa": {
            "detected": qsa_match is not None,
            "status": qsa_match.group(1).lower() if qsa_match else "unreported",
        },
        "kv_format": kv_match.group(1) if kv_match else "unreported",
        "gdn_state": gdn_match.group(1) if gdn_match else "unreported",
        "prefix_reuse_log": prefix_match.group(1).lower() if prefix_match else "unreported",
        "has_nan_or_cuda_err": has_nan_or_cuda_err,
    }


# ---------------------------------------------------------------------------
# Prior-Release Baseline Loader & NOSPEC Comparison
# ---------------------------------------------------------------------------


def load_prior_release_baseline(
    profile: str,
    *,
    docs_dir: Optional[Path] = None,
    explicit_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load prior release certification JSON (`docs/release_cert_256k_<profile>.json`) if present."""
    contract = resolve_profile_contract(profile)
    base_dir = docs_dir if docs_dir is not None else (ROOT / "docs")
    target: Optional[Path] = None
    if explicit_path is not None:
        if explicit_path.exists():
            target = explicit_path
    else:
        candidates = sorted(base_dir.glob(contract.baseline_glob))
        if candidates:
            target = candidates[0]

    if target is None:
        return {
            "found": False,
            "path": str(explicit_path) if explicit_path else None,
            "profile": contract.profile,
            "note": f"No prior release baseline JSON matching {contract.baseline_glob} found in {base_dir}.",
        }

    data = json.loads(target.read_text(encoding="utf-8"))
    manifest = data.get("manifest") or {}
    return {
        "found": True,
        "path": str(target),
        "profile": data.get("profile", contract.profile),
        "passed": data.get("passed"),
        "git_sha": manifest.get("git_sha") or (manifest.get("git") or {}).get("sha"),
        "release_track": manifest.get("release_track"),
        "budget": data.get("budget"),
        "v010_gates": data.get("v010_gates"),
        "caps_match_contract": (
            (data.get("budget") or {}).get("ram_cap_mib") == contract.ram_cap_mib
            and (data.get("budget") or {}).get("vram_cap_mib") == contract.vram_cap_mib
        ),
    }


def compare_against_nospec(
    candidate_decode_tps: float,
    nospec_decode_tps: float,
    candidate_cold_prefill_tps: float,
    nospec_cold_prefill_tps: float,
    candidate_score: float,
    nospec_score: float,
    candidate_tokens: Sequence[int],
    nospec_tokens: Sequence[int],
) -> Dict[str, Any]:
    """Compare candidate speculative mode against same-weight NOSPEC reference."""
    decode_speedup = round(candidate_decode_tps / max(1e-6, nospec_decode_tps), 3)
    prefill_ratio = round(candidate_cold_prefill_tps / max(1e-6, nospec_cold_prefill_tps), 3)
    acc_delta = round(candidate_score - nospec_score, 4)
    exact_token_parity = list(candidate_tokens) == list(nospec_tokens)
    return {
        "candidate_decode_tps": round(candidate_decode_tps, 2),
        "nospec_decode_tps": round(nospec_decode_tps, 2),
        "decode_speedup_vs_nospec": decode_speedup,
        "prefill_ratio_vs_nospec": prefill_ratio,
        "accuracy_delta_vs_nospec": acc_delta,
        "greedy_token_parity": exact_token_parity,
    }


# ---------------------------------------------------------------------------
# Dry-Run Synthetic Executor & Live Engine Executor
# ---------------------------------------------------------------------------


def _synthetic_answer_for_case(case: EvalPromptCase) -> str:
    if case.task_type == "single_needle":
        return str(case.expected["code"])
    if case.task_type == "multi_needle":
        return ", ".join(str(x) for x in case.expected["needles"])
    if case.task_type == "multi_hop":
        hops = " -> ".join(str(x) for x in case.expected["hops"])
        return f"{hops} -> {case.expected['final_answer']}"
    if case.task_type == "distractor_coding":
        clauses = "; ".join(str(c) for c in case.expected["required_clauses"])
        return f"{case.expected['file_path']} ({case.expected['function']}): {clauses}"
    return "OK"


def _run_case_dry_run(
    case: EvalPromptCase,
    tok: TokenizerLike,
    contract: ProfileContract,
    mode: str,
    compare_nospec: bool,
) -> Dict[str, Any]:
    """Execute full budget checks, cold/warm separation, and deterministic scoring without GPU."""
    assert_sequence_budget(case.prompt_tokens, case.max_new_tokens, context_label=case.case_id)

    if case.task_type == "gen32k":
        base_tps = 72.0 if contract.profile == "sm120" else (58.0 if contract.profile == "sm121" else 22.0)
        quartiles = {
            "0-8K": {"tokens": 8192, "decode_tps": round(base_tps, 2)},
            "8K-16K": {"tokens": 8192, "decode_tps": round(base_tps * 0.97, 2)},
            "16K-24K": {"tokens": 8192, "decode_tps": round(base_tps * 0.94, 2)},
            "24K-32K": {"tokens": 8192, "decode_tps": round(base_tps * 0.91, 2)},
        }
        peak_vram = round(contract.default_vram_mib * 0.85, 1)
        peak_rss = round(contract.ram_cap_mib * 0.45, 1)
        caps_res = check_resource_caps(contract, peak_vram, peak_rss)
        return {
            "case_id": case.case_id,
            "task_type": "gen32k",
            "tier": "gen32k",
            "prompt_tokens": case.prompt_tokens,
            "max_new_tokens": case.max_new_tokens,
            "total_sequence_tokens": case.prompt_tokens + case.max_new_tokens,
            "budget_guard_passed": True,
            "actual_gen_tokens": case.max_new_tokens,
            "invalid_token_count": 0,
            "has_nan_or_cuda_err": False,
            "decode_tps": round(base_tps * 0.955, 2),
            "quartiles": quartiles,
            "resource_caps": caps_res,
            "score": 1.0,
            "threshold": TASK_PASS_THRESHOLDS["gen32k"],
            "passed": caps_res["passed"],
            "dry_run_synthetic": True,
        }

    # Cold fresh prefill vs warm prefix-cache synthetic timings
    cold_tps_base = 1800.0 if contract.profile == "sm120" else (1400.0 if contract.profile == "sm121" else 420.0)
    cold_ttft_s = max(0.05, case.prompt_tokens / cold_tps_base)
    warm_hit = max(0, case.prompt_tokens - len(case.warm_suffix_ids or []))
    warm_ttft_s = max(0.015, cold_ttft_s * 0.12)
    warm_eff_tps = case.prompt_tokens / warm_ttft_s

    cold_warm = compute_cold_vs_warm_metrics(
        prompt_tokens=case.prompt_tokens,
        cold_ttft_s=cold_ttft_s,
        cold_prefill_tps=cold_tps_base,
        warm_ttft_s=warm_ttft_s,
        warm_effective_tps=warm_eff_tps,
        prefix_cache_hit_tokens=warm_hit,
        cold_cache_busted=True,
    )

    answer_text = _synthetic_answer_for_case(case)
    answer_ids = tok.encode(answer_text, add_special_tokens=False)
    grading = score_case(case, answer_text)

    cand_dec = 68.0 if contract.profile == "sm120" else (55.0 if contract.profile == "sm121" else 19.5)
    nospec_dec = round(cand_dec / 1.55, 2) if mode != "nospec" else cand_dec
    nospec_cmp = (
        compare_against_nospec(
            candidate_decode_tps=cand_dec,
            nospec_decode_tps=nospec_dec,
            candidate_cold_prefill_tps=cold_tps_base,
            nospec_cold_prefill_tps=cold_tps_base,
            candidate_score=grading["score"],
            nospec_score=grading["score"],
            candidate_tokens=answer_ids,
            nospec_tokens=answer_ids,
        )
        if compare_nospec
        else None
    )

    peak_vram = round(contract.default_vram_mib * 0.82, 1)
    peak_rss = round(contract.ram_cap_mib * 0.42, 1)
    caps_res = check_resource_caps(contract, peak_vram, peak_rss)

    return {
        "case_id": case.case_id,
        "task_type": case.task_type,
        "tier": case.tier,
        "prompt_tokens": case.prompt_tokens,
        "max_new_tokens": case.max_new_tokens,
        "total_sequence_tokens": case.prompt_tokens + case.max_new_tokens,
        "budget_guard_passed": True,
        "needle_depths": case.needle_depths,
        "efficiency": cold_warm,
        "decode_tps": cand_dec,
        "grading": grading,
        "nospec_comparison": nospec_cmp,
        "resource_caps": caps_res,
        "passed": bool(grading["passed"] and caps_res["passed"]),
        "dry_run_synthetic": True,
    }


def _run_live_suite(
    cases: List[EvalPromptCase],
    tok: TokenizerLike,
    vocab_size: int,
    contract: ProfileContract,
    track: str,
    mode: str,
    dflash_override: Optional[str],
    compare_nospec: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[str]]:
    """Run evaluation cases against the live zako binary using `--serve-stdin`."""
    from bench_256k_full import (
        ResourceMonitor,
        build_engine_cmd,
        find_nvidia_smi,
        run_serve_request,
    )
    from bench_p2_matrix import resolve_dflash_path

    dflash_path = resolve_dflash_path(track, cli_dflash=dflash_override)
    smi_bin = find_nvidia_smi()
    cmd = build_engine_cmd(track, MAX_TOTAL_SEQ_TOKENS, dflash_path, contract.default_vram_mib)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(contract.max_cpu_threads)
    if smi_bin and "/usr/lib/wsl/lib" not in env.get("PATH", ""):
        env["PATH"] = f"/usr/lib/wsl/lib:{env.get('PATH', '')}"

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )
    stderr_lines: List[str] = []

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        for ln in proc.stderr:
            stderr_lines.append(ln.rstrip("\n"))

    t_err = threading.Thread(target=_drain_stderr, daemon=True)
    t_err.start()

    failure_modes: List[str] = []
    results: List[Dict[str, Any]] = []
    mon: Optional[ResourceMonitor] = None

    try:
        assert proc.stdout is not None
        ready = proc.stdout.readline().strip()
        if ready != "READY":
            raise RuntimeError(f"Engine failed to reach READY (got {ready!r})")
        mon = ResourceMonitor(proc.pid, smi_bin, interval_s=0.5)
        mon.start()

        for case in cases:
            assert_sequence_budget(case.prompt_tokens, case.max_new_tokens, context_label=case.case_id)
            mon.reset_peaks()

            if case.task_type == "gen32k":
                q_size = case.max_new_tokens // 4
                res = run_serve_request(
                    proc,
                    mode=mode,
                    max_new=case.max_new_tokens,
                    stops_csv="-",
                    prompt_ids=case.prompt_ids,
                    extra_kv="temp=0.0",
                    quartile_size=q_size,
                )
                mon.sample_once()
                toks = res["tokens"]
                invalid = [t for t in toks if t < 0 or t >= vocab_size]
                obs_gpu_vram = mon.peak_vram_mib if (mon.peak_vram_mib is not None and mon.peak_vram_mib >= 0.0) else None
                proc_vram = query_process_vram_mib(proc.pid, smi_bin=smi_bin)
                ledger_vram = parse_ledger_vram_mib(stderr_lines)
                if proc_vram is not None:
                    eff_vram, vsrc = proc_vram, "process_compute_apps"
                elif ledger_vram is not None:
                    eff_vram, vsrc = ledger_vram, "engine_ledger"
                elif (not contract.unified_memory) and obs_gpu_vram is not None:
                    eff_vram, vsrc = obs_gpu_vram, "whole_gpu_fallback"
                else:
                    eff_vram, vsrc = None, "unified_rss_ledger"
                caps_res = check_resource_caps(
                    contract,
                    eff_vram,
                    mon.peak_ram_mib(),
                    observed_gpu_vram_mib=obs_gpu_vram,
                    ledger_vram_mib=ledger_vram,
                    vram_accounting_source=vsrc,
                    unified_vram_na=(contract.unified_memory and obs_gpu_vram is None and proc_vram is None),
                )
                telemetry = parse_engine_telemetry(stderr_lines)
                passed = (
                    len(toks) == case.max_new_tokens
                    and len(invalid) == 0
                    and not telemetry["has_nan_or_cuda_err"]
                    and caps_res["passed"]
                )
                if not passed:
                    failure_modes.append(f"gen32k failed (len={len(toks)}/{case.max_new_tokens}, caps={caps_res['passed']})")
                results.append(
                    {
                        "case_id": case.case_id,
                        "task_type": "gen32k",
                        "tier": "gen32k",
                        "prompt_tokens": case.prompt_tokens,
                        "max_new_tokens": case.max_new_tokens,
                        "total_sequence_tokens": case.prompt_tokens + case.max_new_tokens,
                        "budget_guard_passed": True,
                        "actual_gen_tokens": len(toks),
                        "invalid_token_count": len(invalid),
                        "has_nan_or_cuda_err": telemetry["has_nan_or_cuda_err"],
                        "decode_tps": round(float(res["engine_done"].get("decode_tps", res["decode_tps_wall"])), 2),
                        "quartiles": res["quartiles"],
                        "resource_caps": caps_res,
                        "score": 1.0 if passed else 0.0,
                        "threshold": TASK_PASS_THRESHOLDS["gen32k"],
                        "passed": passed,
                        "dry_run_synthetic": False,
                    }
                )
                continue

            # 1. Cold fresh prefill run (unique salt guarantees cache miss)
            cold_res = run_serve_request(
                proc,
                mode=mode,
                max_new=case.max_new_tokens,
                stops_csv=DEFAULT_STOP_TOKENS_CSV,
                prompt_ids=case.prompt_ids,
                extra_kv="temp=0.0",
            )
            cold_done = parse_done_line(cold_res["engine_done"].get("raw", ""))
            cold_pf_tps = float(
                cold_done.get("prefill_tps", case.prompt_tokens / max(1e-6, cold_res["ttft_s"]))
            )
            cand_dec_tps = float(cold_done.get("decode_tps", cold_res["decode_tps_wall"]))
            decoded_cold = tok.decode(cold_res["tokens"], skip_special_tokens=True)
            grading = score_case(case, decoded_cold)

            # 2. Warm prefix-cached run (shared prefix + new suffix)
            warm_ids = case.warm_prompt_ids or case.prompt_ids
            assert_sequence_budget(len(warm_ids), case.max_new_tokens, context_label=f"{case.case_id}:warm")
            warm_res = run_serve_request(
                proc,
                mode=mode,
                max_new=case.max_new_tokens,
                stops_csv=DEFAULT_STOP_TOKENS_CSV,
                prompt_ids=warm_ids,
                extra_kv="temp=0.0",
            )
            warm_done = parse_done_line(warm_res["engine_done"].get("raw", ""))
            warm_eff_tps = float(
                warm_done.get("prefill_tps", len(warm_ids) / max(1e-6, warm_res["ttft_s"]))
            )
            prefix_hit_est = max(0, case.prompt_tokens - len(case.warm_suffix_ids or []))
            cold_warm = compute_cold_vs_warm_metrics(
                prompt_tokens=case.prompt_tokens,
                cold_ttft_s=max(1e-4, float(cold_res["ttft_s"])),
                cold_prefill_tps=cold_pf_tps,
                warm_ttft_s=max(1e-4, float(warm_res["ttft_s"])),
                warm_effective_tps=warm_eff_tps,
                prefix_cache_hit_tokens=prefix_hit_est,
                cold_cache_busted=True,
            )

            # 3. Optional same-weight NOSPEC reference comparison
            nospec_cmp = None
            if compare_nospec:
                ns_res = run_serve_request(
                    proc,
                    mode="nospec",
                    max_new=case.max_new_tokens,
                    stops_csv=DEFAULT_STOP_TOKENS_CSV,
                    prompt_ids=case.prompt_ids,
                    extra_kv="temp=0.0",
                )
                ns_done = parse_done_line(ns_res["engine_done"].get("raw", ""))
                ns_pf_tps = float(ns_done.get("prefill_tps", case.prompt_tokens / max(1e-6, ns_res["ttft_s"])))
                ns_dec_tps = float(ns_done.get("decode_tps", ns_res["decode_tps_wall"]))
                ns_decoded = tok.decode(ns_res["tokens"], skip_special_tokens=True)
                ns_grade = score_case(case, ns_decoded)
                nospec_cmp = compare_against_nospec(
                    candidate_decode_tps=cand_dec_tps,
                    nospec_decode_tps=ns_dec_tps,
                    candidate_cold_prefill_tps=cold_pf_tps,
                    nospec_cold_prefill_tps=ns_pf_tps,
                    candidate_score=grading["score"],
                    nospec_score=ns_grade["score"],
                    candidate_tokens=cold_res["tokens"],
                    nospec_tokens=ns_res["tokens"],
                )

            mon.sample_once()
            obs_gpu_vram = mon.peak_vram_mib if (mon.peak_vram_mib is not None and mon.peak_vram_mib >= 0.0) else None
            proc_vram = query_process_vram_mib(proc.pid, smi_bin=smi_bin)
            ledger_vram = parse_ledger_vram_mib(stderr_lines)
            if proc_vram is not None:
                eff_vram, vsrc = proc_vram, "process_compute_apps"
            elif ledger_vram is not None:
                eff_vram, vsrc = ledger_vram, "engine_ledger"
            elif (not contract.unified_memory) and obs_gpu_vram is not None:
                eff_vram, vsrc = obs_gpu_vram, "whole_gpu_fallback"
            else:
                eff_vram, vsrc = None, "unified_rss_ledger"
            caps_res = check_resource_caps(
                contract,
                eff_vram,
                mon.peak_ram_mib(),
                observed_gpu_vram_mib=obs_gpu_vram,
                ledger_vram_mib=ledger_vram,
                vram_accounting_source=vsrc,
                unified_vram_na=(contract.unified_memory and obs_gpu_vram is None and proc_vram is None),
            )
            passed = bool(grading["passed"] and caps_res["passed"])
            if not passed:
                failure_modes.append(
                    f"{case.case_id} failed (score={grading['score']}/{grading['threshold']}, caps={caps_res['passed']})"
                )

            results.append(
                {
                    "case_id": case.case_id,
                    "task_type": case.task_type,
                    "tier": case.tier,
                    "prompt_tokens": case.prompt_tokens,
                    "max_new_tokens": case.max_new_tokens,
                    "total_sequence_tokens": case.prompt_tokens + case.max_new_tokens,
                    "budget_guard_passed": True,
                    "needle_depths": case.needle_depths,
                    "efficiency": cold_warm,
                    "decode_tps": round(cand_dec_tps, 2),
                    "grading": grading,
                    "nospec_comparison": nospec_cmp,
                    "resource_caps": caps_res,
                    "passed": passed,
                    "dry_run_synthetic": False,
                }
            )
    finally:
        if mon is not None:
            mon.stop()
        try:
            assert proc.stdin is not None
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        t_err.join(timeout=2.0)

    telemetry = parse_engine_telemetry(stderr_lines)
    return results, telemetry, failure_modes


# ---------------------------------------------------------------------------
# Suite Orchestration & CLI
# ---------------------------------------------------------------------------


def parse_tiers_arg(tiers_str: str) -> Tuple[List[str], List[str]]:
    """Parse --tiers into (selected_tiers, skipped_tiers)."""
    raw = tiers_str.strip().lower()
    if raw in ("", "all"):
        return list(ALL_TIER_ORDER), []
    requested = [t.strip().lower() for t in raw.split(",") if t.strip()]
    invalid = [t for t in requested if t not in ALL_TIER_ORDER]
    if invalid:
        raise ValueError(
            f"Unsupported tier(s): {invalid}. Valid tiers: {', '.join(ALL_TIER_ORDER)} or 'all'."
        )
    selected = [t for t in ALL_TIER_ORDER if t in requested]
    skipped = [t for t in ALL_TIER_ORDER if t not in selected]
    return selected, skipped


def parse_tasks_arg(tasks_str: str) -> List[str]:
    raw = tasks_str.strip().lower()
    if raw in ("", "all"):
        return list(ALL_TASKS)
    requested = [t.strip().lower() for t in raw.split(",") if t.strip()]
    invalid = [t for t in requested if t not in ALL_TASKS]
    if invalid:
        raise ValueError(
            f"Unsupported task(s): {invalid}. Valid tasks: {', '.join(ALL_TASKS)} or 'all'."
        )
    return [t for t in ALL_TASKS if t in requested]


def build_eval_plan(
    tok: TokenizerLike,
    selected_tiers: Sequence[str],
    selected_tasks: Sequence[str],
    *,
    run_id: str = "run0",
) -> List[EvalPromptCase]:
    """Construct all budget-validated evaluation cases for the chosen tiers & tasks."""
    cases: List[EvalPromptCase] = []
    for tier in selected_tiers:
        if tier == "gen32k":
            cases.append(build_sustained_32k_gen_case(tok, salt=f"{run_id}-gen32k"))
            continue
        target_ctx = CONTEXT_TIERS[tier]
        for task in selected_tasks:
            salt = f"{run_id}-{tier}-{task}"
            if task == "single_needle":
                cases.append(build_single_needle_case(tok, tier, target_ctx, salt=salt))
            elif task == "multi_needle":
                cases.append(build_multi_needle_case(tok, tier, target_ctx, salt=salt))
            elif task == "multi_hop":
                cases.append(build_multi_hop_case(tok, tier, target_ctx, salt=salt))
            elif task == "distractor_coding":
                cases.append(build_distractor_coding_case(tok, tier, target_ctx, salt=salt))
    return cases


def run_evaluation(
    *,
    profile: str = "sm86",
    tiers: str = "all",
    tasks: str = "all",
    mode: str = "hybrid",
    track: str = "auto",
    dflash: Optional[str] = None,
    compare_nospec: bool = True,
    baseline_json: Optional[Path] = None,
    dry_run: bool = False,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    contract = resolve_profile_contract(profile)
    resolved_track = contract.default_track if track == "auto" else track
    selected_tiers, skipped_tiers = parse_tiers_arg(tiers)
    selected_tasks = parse_tasks_arg(tasks)

    tok, vocab_size = load_tokenizer(resolved_track, dry_run=dry_run)
    run_id = hashlib.sha256(f"{profile}:{mode}:{time.time_ns()}".encode()).hexdigest()[:10]
    cases = build_eval_plan(tok, selected_tiers, selected_tasks, run_id=run_id)

    prior_baseline = load_prior_release_baseline(contract.profile, explicit_path=baseline_json)
    failure_modes: List[str] = []

    if dry_run:
        case_results = [
            _run_case_dry_run(c, tok, contract, mode, compare_nospec) for c in cases
        ]
        engine_telemetry = {
            "chunked_prefill": {"detected": True, "chunk_size_tokens": 2048},
            "sparse_qsa": {"detected": True, "status": "enabled"},
            "kv_format": "fp8_e4m3" if contract.profile != "sm86" else "q8_0",
            "gdn_state": "36 layers recurrent",
            "prefix_reuse_log": "enabled",
            "has_nan_or_cuda_err": False,
            "dry_run_synthetic": True,
        }
    else:
        case_results, engine_telemetry, failure_modes = _run_live_suite(
            cases=cases,
            tok=tok,
            vocab_size=vocab_size,
            contract=contract,
            track=resolved_track,
            mode=mode,
            dflash_override=dflash,
            compare_nospec=compare_nospec,
        )

    all_passed = all(r["passed"] for r in case_results) and len(failure_modes) == 0
    notes: List[str] = []
    if dry_run:
        notes.append("Dry-run mode: throughput, VRAM/RSS, and model outputs are synthetic; budget guards and scorers ran live.")
    if skipped_tiers:
        notes.append(f"Skipped tiers by CLI filter: {', '.join(skipped_tiers)}.")
    if not prior_baseline.get("found"):
        notes.append(str(prior_baseline.get("note", "No prior baseline JSON found.")))

    report: Dict[str, Any] = {
        "schema_version": "1.0",
        "suite": "zako_long_context_eval_issue6",
        "profile": contract.profile,
        "contract": asdict(contract),
        "track": resolved_track,
        "mode": mode,
        "dry_run": dry_run,
        "max_total_seq_tokens": MAX_TOTAL_SEQ_TOKENS,
        "thresholds": dict(TASK_PASS_THRESHOLDS),
        "selected_tiers": selected_tiers,
        "selected_tasks": selected_tasks,
        "engine_telemetry": engine_telemetry,
        "prior_release_baseline": prior_baseline,
        "results": case_results,
        "summary": {
            "total_cases": len(case_results),
            "passed_cases": sum(1 for r in case_results if r["passed"]),
            "failed_cases": sum(1 for r in case_results if not r["passed"]),
            "all_passed": all_passed,
        },
        "disclosures": {
            "budget_guard_enforced": True,
            "cold_warm_separated": True,
            "skipped_tiers": skipped_tiers,
            "failure_modes": failure_modes,
            "notes": notes,
        },
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Zako Long-Context Efficiency & Reasoning Evaluation Suite (Issue #6)"
    )
    ap.add_argument(
        "--profile",
        choices=["sm86", "sm120", "sm121"],
        default="sm86",
        help="Target hardware contract profile (synced with engine_contracts.hpp).",
    )
    ap.add_argument(
        "--tiers",
        default="all",
        help="Comma-separated tiers from {8k,32k,64k,128k,250k,gen32k} or 'all'.",
    )
    ap.add_argument(
        "--tasks",
        default="all",
        help="Comma-separated tasks from {single_needle,multi_needle,multi_hop,distractor_coding} or 'all'.",
    )
    ap.add_argument(
        "--mode",
        choices=["hybrid", "dflash2", "nospec", "lookup"],
        default="hybrid",
    )
    ap.add_argument("--track", choices=["auto", "core", "lamq14"], default="auto")
    ap.add_argument("--dflash", default=None, help="Optional DFlash2 drafter .q4iq path override.")
    ap.add_argument(
        "--no-compare-nospec",
        action="store_true",
        help="Skip same-weight NOSPEC reference comparison.",
    )
    ap.add_argument(
        "--baseline-json",
        type=Path,
        default=None,
        help="Optional explicit path to prior release baseline JSON (docs/release_cert_256k_*.json).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Run prompt generation, 262,144 budget guards, deterministic scorers, and JSON report without GPU inference.",
    )
    ap.add_argument(
        "--output",
        "--out",
        dest="output",
        type=Path,
        default=None,
        help="Path to write JSON evaluation report.",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    report = run_evaluation(
        profile=args.profile,
        tiers=args.tiers,
        tasks=args.tasks,
        mode=args.mode,
        track=args.track,
        dflash=args.dflash,
        compare_nospec=not args.no_compare_nospec,
        baseline_json=args.baseline_json,
        dry_run=args.dry_run,
        output_path=args.output,
    )
    print(
        f"[eval_long_context] profile={report['profile']} mode={report['mode']} "
        f"dry_run={report['dry_run']} passed={report['summary']['passed_cases']}/{report['summary']['total_cases']}"
        + (f" output={args.output}" if args.output else ""),
        flush=True,
    )
    return 0 if report["summary"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
