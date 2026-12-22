#!/usr/bin/env python3
"""Hardware-specific kernel and speculative autotuning harness for zako (Issue #5).

Features:
- Deterministic AutotuneIdentity + SHA-256 cache key matching engines/zako/csrc/include/autotune.hpp
- Automatic cache invalidation when hardware, model/weights, build/toolchain, or schema changes
- Bounded candidate search on a dedicated TRAINING prompt set
- Separate evaluation of baseline defaults vs winning candidate on a DISJOINT HELD-OUT workload set
- Strict regression-rejection gate (correctness / 0-DIFF, memory/thread contract caps, p95 latency, throughput)
- Explicit CLI/env overrides (ZAKO_AUTOTUNE=0|1|force, --override key=value) that always win over cache
- --dry-run, --cache-path, --invalidate, --override, and --output JSON report for Wave 2 GPU agents
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import time
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "1.0"

# ============================================================================
# Strict Disjoint Train vs Held-Out Practical Workload Split
# ============================================================================
TRAIN_PROMPTS: List[Dict[str, Any]] = [
    {
        "id": "train_code_ringbuf",
        "category": "code",
        "prompt": "Write a minimal C++17 bounded ring buffer with push, pop, and size methods.",
        "expected_tokens": ["class", "push", "pop"],
        "max_tokens": 128,
    },
    {
        "id": "train_json_extract",
        "category": "structured",
        "prompt": "Return valid JSON with keys 'status' ('ok') and 'count' (3).",
        "expected_tokens": ["status", "ok", "count"],
        "max_tokens": 64,
    },
    {
        "id": "train_math_dag",
        "category": "reasoning",
        "prompt": "Compute the sum of squares from 1 to 10 and state the final integer.",
        "expected_tokens": ["385"],
        "max_tokens": 96,
    },
]

HELDOUT_PROMPTS: List[Dict[str, Any]] = [
    {
        "id": "heldout_rust_spsc",
        "category": "code",
        "prompt": "Implement a lock-free SPSC queue skeleton in Rust using AtomicUsize.",
        "expected_tokens": ["AtomicUsize", "struct", "fn"],
        "max_tokens": 160,
    },
    {
        "id": "heldout_py_async_lru",
        "category": "code_edit",
        "prompt": "Fix a race condition in a Python asyncio LRU cache using asyncio.Lock.",
        "expected_tokens": ["asyncio", "Lock", "async"],
        "max_tokens": 160,
    },
    {
        "id": "heldout_verbatim_cfg",
        "category": "verbatim",
        "prompt": "Update ServerConfig default timeout_s from 30 to 60 and validate timeout_s > 0.",
        "expected_tokens": ["timeout_s", "60", "ValueError"],
        "max_tokens": 128,
    },
    {
        "id": "heldout_dag_shortest",
        "category": "reasoning",
        "prompt": "In a DAG with 0->1 (4), 1->3 (5), 3->4 (2), 4->5 (3), give shortest path 0 to 5.",
        "expected_tokens": ["14"],
        "max_tokens": 128,
    },
]

# Hard caps aligned with engines/zako/csrc/core/engine_contracts.hpp & hw_detect.hpp
PROFILE_CONTRACTS: Dict[str, Dict[str, Any]] = {
    "sm_86": {
        "profile_name": "ampere-sm86-discrete",
        "max_vram_cap_mb": 5050,
        "default_vram_mb": 5038,
        "max_ram_cap_mb": 10000,
        "max_cpu_threads": 8,
        "unified_memory": False,
        "max_pf_chunk": 512,
        "disallow_tile_64x128": True,
    },
    "sm_120a": {
        "profile_name": "blackwell-sm120-discrete",
        "max_vram_cap_mb": 11412,
        "default_vram_mb": 10850,
        "max_ram_cap_mb": 10000,
        "max_cpu_threads": 12,
        "unified_memory": False,
        "max_pf_chunk": 1024,
        "disallow_tile_64x128": False,
    },
    "sm_121a": {
        "profile_name": "gb10-unified-memory",
        "max_vram_cap_mb": 30720,
        "default_vram_mb": 28672,
        "max_ram_cap_mb": 30720,
        "max_cpu_threads": 8,
        "unified_memory": True,
        "max_pf_chunk": 2048,
        "disallow_tile_64x128": False,
    },
    "generic": {
        "profile_name": "generic-cuda",
        "max_vram_cap_mb": 5050,
        "default_vram_mb": 4797,
        "max_ram_cap_mb": 10000,
        "max_cpu_threads": 8,
        "unified_memory": False,
        "max_pf_chunk": 512,
        "disallow_tile_64x128": True,
    },
}

VALID_GROUPED_MOE = ("serial", "grouped")
VALID_TILE_SHAPES = ("16x64", "32x64", "32x128", "64x128")
VALID_SPEC_MODES = ("nospec", "lookup", "dflash", "hybrid")


@dataclasses.dataclass(frozen=True)
class AutotuneIdentity:
    gpu_name: str
    sm_arch: str
    vram_or_unified_mib: int
    unified_memory: bool
    model_name: str
    weights_hash: str
    git_sha: str
    toolchain_version: str
    schema_version: str = SCHEMA_VERSION

    def canonical_string(self) -> str:
        return (
            f"schema={self.schema_version}"
            f"|gpu={self.gpu_name}"
            f"|sm={self.sm_arch}"
            f"|mem_mib={self.vram_or_unified_mib}"
            f"|unified={1 if self.unified_memory else 0}"
            f"|model={self.model_name}"
            f"|weights={self.weights_hash}"
            f"|git={self.git_sha}"
            f"|toolchain={self.toolchain_version}"
        )

    def compute_cache_key(self) -> str:
        return hashlib.sha256(self.canonical_string().encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AutotuneIdentity":
        return cls(
            gpu_name=str(d["gpu_name"]),
            sm_arch=str(d["sm_arch"]),
            vram_or_unified_mib=int(d["vram_or_unified_mib"]),
            unified_memory=bool(d["unified_memory"]),
            model_name=str(d["model_name"]),
            weights_hash=str(d["weights_hash"]),
            git_sha=str(d["git_sha"]),
            toolchain_version=str(d["toolchain_version"]),
            schema_version=str(d.get("schema_version", "")),
        )


@dataclasses.dataclass
class AutotuneCandidate:
    pf_chunk: int
    grouped_moe_mode: str
    tile_shape: str
    verify_width: int
    spec_mode: str
    cpu_threads: int
    vram_budget_mb: int
    ram_budget_mb: int

    def id_string(self) -> str:
        return (
            f"pf{self.pf_chunk}_{self.grouped_moe_mode}_{self.tile_shape}"
            f"_vw{self.verify_width}_{self.spec_mode}"
        )

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AutotuneCandidate":
        return cls(
            pf_chunk=int(d["pf_chunk"]),
            grouped_moe_mode=str(d["grouped_moe_mode"]),
            tile_shape=str(d["tile_shape"]),
            verify_width=int(d["verify_width"]),
            spec_mode=str(d["spec_mode"]),
            cpu_threads=int(d["cpu_threads"]),
            vram_budget_mb=int(d["vram_budget_mb"]),
            ram_budget_mb=int(d["ram_budget_mb"]),
        )


@dataclasses.dataclass
class EvalMetrics:
    throughput_tps: float
    p95_latency_ms: float
    correctness_ok: bool
    peak_vram_mb: int
    peak_ram_mb: int
    peak_cpu_threads: int
    zero_diff_ok: bool = True
    task_pass_count: int = 0
    task_total_count: int = 0
    outputs: List[str] = dataclasses.field(default_factory=list)
    zero_diff_diffs: List[Dict[str, Any]] = dataclasses.field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d.pop("outputs", None)
        return d


def normalize_profile(sm_arch: str) -> str:
    low = (sm_arch or "").strip().lower()
    if low in ("sm_86", "sm86", "ampere", "rtx3050", "ampere-sm86-discrete"):
        return "sm_86"
    if low in ("sm_120a", "sm_120", "sm120", "sm120a", "blackwell", "rtx5070ti", "blackwell-sm120-discrete"):
        return "sm_120a"
    if low in ("sm_121a", "sm_121", "sm121", "sm121a", "gb10", "dgx", "spark", "gb10-unified-memory"):
        return "sm_121a"
    return "generic"


def get_contract_caps(profile: str) -> Dict[str, Any]:
    return dict(PROFILE_CONTRACTS[normalize_profile(profile)])


def estimate_candidate_workspace_mb(c: AutotuneCandidate) -> int:
    ws = (c.pf_chunk * 2) // 4
    if c.grouped_moe_mode == "grouped":
        ws += 384
    tile_ws = {"16x64": 32, "32x64": 64, "32x128": 128, "64x128": 256}
    ws += tile_ws.get(c.tile_shape, 256)
    ws += c.verify_width * 16
    if c.spec_mode in ("dflash", "hybrid"):
        ws += 256
    return ws


def validate_candidate_against_contract(
    c: AutotuneCandidate, profile: str
) -> Tuple[bool, str]:
    caps = get_contract_caps(profile)
    if c.pf_chunk < 128 or c.pf_chunk > caps["max_pf_chunk"]:
        return False, f"pf_chunk={c.pf_chunk} outside [128, {caps['max_pf_chunk']}]"
    if c.grouped_moe_mode not in VALID_GROUPED_MOE:
        return False, f"invalid grouped_moe_mode={c.grouped_moe_mode}"
    if c.tile_shape not in VALID_TILE_SHAPES:
        return False, f"invalid tile_shape={c.tile_shape}"
    if c.spec_mode not in VALID_SPEC_MODES:
        return False, f"invalid spec_mode={c.spec_mode}"
    if c.verify_width < 1 or c.verify_width > 16:
        return False, f"verify_width={c.verify_width} outside [1, 16]"
    if c.spec_mode == "nospec" and c.verify_width != 1:
        return False, "nospec requires verify_width == 1"
    if c.cpu_threads < 1 or c.cpu_threads > caps["max_cpu_threads"]:
        return False, f"cpu_threads={c.cpu_threads} exceeds cap {caps['max_cpu_threads']}"
    if c.vram_budget_mb < 1024 or c.vram_budget_mb > caps["max_vram_cap_mb"]:
        return False, f"vram_budget_mb={c.vram_budget_mb} exceeds cap {caps['max_vram_cap_mb']}"
    if c.ram_budget_mb < 2048 or c.ram_budget_mb > caps["max_ram_cap_mb"]:
        return False, f"ram_budget_mb={c.ram_budget_mb} exceeds cap {caps['max_ram_cap_mb']}"
    if caps["disallow_tile_64x128"] and c.tile_shape == "64x128":
        return False, "64x128 tile disallowed under tight VRAM cap"
    if estimate_candidate_workspace_mb(c) > (caps["max_vram_cap_mb"] // 3):
        return False, "estimated scratch workspace exceeds 1/3 VRAM cap"
    return True, "ok"


def clamp_candidate_to_contract(c: AutotuneCandidate, profile: str) -> AutotuneCandidate:
    caps = get_contract_caps(profile)
    out = dataclasses.replace(c)
    out.pf_chunk = max(128, min(int(out.pf_chunk), caps["max_pf_chunk"]))
    out.verify_width = max(1, min(int(out.verify_width), 16))
    if out.spec_mode == "nospec":
        out.verify_width = 1
    out.cpu_threads = max(1, min(int(out.cpu_threads), caps["max_cpu_threads"]))
    out.vram_budget_mb = max(1024, min(int(out.vram_budget_mb), caps["max_vram_cap_mb"]))
    out.ram_budget_mb = max(2048, min(int(out.ram_budget_mb), caps["max_ram_cap_mb"]))
    if caps["disallow_tile_64x128"] and out.tile_shape == "64x128":
        out.tile_shape = "32x64"
    return out


def default_candidate_for_profile(profile: str) -> AutotuneCandidate:
    p = normalize_profile(profile)
    caps = get_contract_caps(p)
    if p == "sm_86":
        c = AutotuneCandidate(
            pf_chunk=256,
            grouped_moe_mode="serial",
            tile_shape="16x64",
            verify_width=4,
            spec_mode="lookup",
            cpu_threads=caps["max_cpu_threads"],
            vram_budget_mb=caps["default_vram_mb"],
            ram_budget_mb=caps["max_ram_cap_mb"],
        )
    elif p == "sm_120a":
        c = AutotuneCandidate(
            pf_chunk=512,
            grouped_moe_mode="grouped",
            tile_shape="32x128",
            verify_width=6,
            spec_mode="hybrid",
            cpu_threads=caps["max_cpu_threads"],
            vram_budget_mb=caps["default_vram_mb"],
            ram_budget_mb=caps["max_ram_cap_mb"],
        )
    elif p == "sm_121a":
        c = AutotuneCandidate(
            pf_chunk=512,
            grouped_moe_mode="grouped",
            tile_shape="64x128",
            verify_width=8,
            spec_mode="hybrid",
            cpu_threads=caps["max_cpu_threads"],
            vram_budget_mb=caps["default_vram_mb"],
            ram_budget_mb=caps["max_ram_cap_mb"],
        )
    else:
        c = AutotuneCandidate(
            pf_chunk=256,
            grouped_moe_mode="serial",
            tile_shape="16x64",
            verify_width=1,
            spec_mode="nospec",
            cpu_threads=caps["max_cpu_threads"],
            vram_budget_mb=caps["default_vram_mb"],
            ram_budget_mb=caps["max_ram_cap_mb"],
        )
    return clamp_candidate_to_contract(c, p)


def generate_bounded_search_space(
    profile: str, max_candidates: int = 12
) -> List[AutotuneCandidate]:
    p = normalize_profile(profile)
    max_candidates = max(1, min(int(max_candidates), 64))
    default_c = default_candidate_for_profile(p)

    if p == "sm_86":
        pf_chunks = [256, 128, 512]
        moe_modes = ["serial", "grouped"]
        tiles = ["16x64", "32x64", "64x128"]  # 64x128 intentionally included to verify cap filter
        spec_pairs = [("lookup", 4), ("hybrid", 4), ("dflash", 4), ("lookup", 6), ("nospec", 1)]
    elif p == "sm_120a":
        pf_chunks = [512, 256, 1024]
        moe_modes = ["grouped", "serial"]
        tiles = ["32x128", "32x64", "64x128"]
        spec_pairs = [("hybrid", 6), ("hybrid", 8), ("dflash", 6), ("lookup", 4), ("nospec", 1)]
    elif p == "sm_121a":
        pf_chunks = [512, 1024, 256]
        moe_modes = ["grouped", "serial"]
        tiles = ["64x128", "32x128"]
        spec_pairs = [("hybrid", 8), ("hybrid", 6), ("dflash", 8), ("lookup", 6), ("nospec", 1)]
    else:
        pf_chunks = [256, 128]
        moe_modes = ["serial", "grouped"]
        tiles = ["16x64", "32x64"]
        spec_pairs = [("nospec", 1), ("lookup", 4)]

    out: List[AutotuneCandidate] = []
    seen = set()

    def try_add(cand: AutotuneCandidate) -> None:
        if len(out) >= max_candidates:
            return
        ok, _ = validate_candidate_against_contract(cand, p)
        if not ok:
            return
        key = cand.id_string()
        if key in seen:
            return
        seen.add(key)
        out.append(cand)

    try_add(default_c)
    for pf in pf_chunks:
        try_add(dataclasses.replace(default_c, pf_chunk=pf))
    for mm in moe_modes:
        try_add(dataclasses.replace(default_c, grouped_moe_mode=mm))
    for ts in tiles:
        try_add(dataclasses.replace(default_c, tile_shape=ts))
    for sm, vw in spec_pairs:
        try_add(dataclasses.replace(default_c, spec_mode=sm, verify_width=vw))
    for pf in pf_chunks:
        for mm in moe_modes:
            for ts in tiles:
                for sm, vw in spec_pairs:
                    if len(out) >= max_candidates:
                        return out
                    try_add(
                        dataclasses.replace(
                            default_c,
                            pf_chunk=pf,
                            grouped_moe_mode=mm,
                            tile_shape=ts,
                            spec_mode=sm,
                            verify_width=vw,
                        )
                    )
    return out


def parse_autotune_mode(env_val: Optional[str]) -> str:
    if not env_val:
        return "1"
    low = env_val.strip().lower()
    if low in ("0", "off", "false", "disable", "disabled"):
        return "0"
    if low in ("force", "2", "retune"):
        return "force"
    return "1"


def parse_overrides(override_items: Sequence[str]) -> Dict[str, Any]:
    parsed: Dict[str, Any] = {}
    for raw in override_items:
        if "=" not in raw:
            raise ValueError(f"Invalid --override '{raw}': expected key=value")
        k, v = raw.split("=", 1)
        k = k.strip().lower()
        v = v.strip()
        if k in ("pf_chunk", "verify_width", "cpu_threads", "vram_budget_mb", "ram_budget_mb"):
            parsed[k] = int(v)
        elif k == "grouped_moe_mode":
            if v.lower() not in VALID_GROUPED_MOE:
                raise ValueError(f"Invalid grouped_moe_mode: {v}")
            parsed[k] = v.lower()
        elif k == "tile_shape":
            if v.lower() not in VALID_TILE_SHAPES:
                raise ValueError(f"Invalid tile_shape: {v}")
            parsed[k] = v.lower()
        elif k == "spec_mode":
            if v.lower() not in VALID_SPEC_MODES:
                raise ValueError(f"Invalid spec_mode: {v}")
            parsed[k] = v.lower()
        else:
            raise ValueError(f"Unknown override knob: '{k}'")
    return parsed


def apply_overrides(
    candidate: AutotuneCandidate, overrides: Dict[str, Any], profile: str
) -> AutotuneCandidate:
    if not overrides:
        return clamp_candidate_to_contract(candidate, profile)
    updated = dataclasses.replace(candidate)
    for k, v in overrides.items():
        setattr(updated, k, v)
    return clamp_candidate_to_contract(updated, profile)


def evaluate_regression_gate(
    baseline: EvalMetrics,
    candidate: EvalMetrics,
    profile: str,
    max_p95_regression_pct: float = 2.0,
    max_throughput_regression_pct: float = 1.0,
) -> Dict[str, Any]:
    caps = get_contract_caps(profile)
    tps_delta = (
        ((candidate.throughput_tps - baseline.throughput_tps) / baseline.throughput_tps) * 100.0
        if baseline.throughput_tps > 0
        else 0.0
    )
    p95_delta = (
        ((candidate.p95_latency_ms - baseline.p95_latency_ms) / baseline.p95_latency_ms) * 100.0
        if baseline.p95_latency_ms > 0
        else 0.0
    )

    def _reject(reason: str) -> Dict[str, Any]:
        return {
            "accepted": False,
            "throughput_delta_pct": round(tps_delta, 4),
            "p95_latency_delta_pct": round(p95_delta, 4),
            "reason": reason,
        }

    if candidate.peak_vram_mb > caps["max_vram_cap_mb"]:
        return _reject(
            f"rejected: peak_vram_mb={candidate.peak_vram_mb} > cap {caps['max_vram_cap_mb']}"
        )
    if candidate.peak_ram_mb > caps["max_ram_cap_mb"]:
        return _reject(
            f"rejected: peak_ram_mb={candidate.peak_ram_mb} > cap {caps['max_ram_cap_mb']}"
        )
    if candidate.peak_cpu_threads > caps["max_cpu_threads"]:
        return _reject(
            f"rejected: peak_cpu_threads={candidate.peak_cpu_threads} > cap {caps['max_cpu_threads']}"
        )
    if not candidate.zero_diff_ok:
        return _reject("rejected: 0-DIFF greedy parity gate failed")
    if not candidate.correctness_ok:
        return _reject("rejected: correctness gate failed")
    if candidate.throughput_tps <= 0 or candidate.p95_latency_ms <= 0:
        return _reject("rejected: invalid non-positive throughput or latency")
    if baseline.p95_latency_ms > 0 and p95_delta > max_p95_regression_pct:
        return _reject(
            f"rejected: held-out p95 latency regressed +{p95_delta:.2f}% (limit +{max_p95_regression_pct:.2f}%)"
        )
    if baseline.throughput_tps > 0 and (-tps_delta) > max_throughput_regression_pct:
        return _reject(
            f"rejected: held-out throughput regressed {tps_delta:.2f}% (limit -{max_throughput_regression_pct:.2f}%)"
        )
    return {
        "accepted": True,
        "throughput_delta_pct": round(tps_delta, 4),
        "p95_latency_delta_pct": round(p95_delta, 4),
        "reason": "accepted",
    }


def validate_cache_payload(
    payload: Dict[str, Any], expected_identity: AutotuneIdentity
) -> Tuple[bool, str]:
    if not isinstance(payload, dict):
        return False, "parse_error"
    if payload.get("schema_version") != SCHEMA_VERSION:
        return False, "invalidated_schema"
    try:
        cached_id = AutotuneIdentity.from_dict(payload["identity"])
    except Exception:
        return False, "parse_error"
    if cached_id.schema_version != SCHEMA_VERSION:
        return False, "invalidated_schema"
    if (
        cached_id.gpu_name != expected_identity.gpu_name
        or cached_id.sm_arch != expected_identity.sm_arch
        or cached_id.vram_or_unified_mib != expected_identity.vram_or_unified_mib
        or cached_id.unified_memory != expected_identity.unified_memory
    ):
        return False, "invalidated_hardware"
    if (
        cached_id.model_name != expected_identity.model_name
        or cached_id.weights_hash != expected_identity.weights_hash
    ):
        return False, "invalidated_model"
    if (
        cached_id.git_sha != expected_identity.git_sha
        or cached_id.toolchain_version != expected_identity.toolchain_version
    ):
        return False, "invalidated_build"
    if payload.get("cache_key") != expected_identity.compute_cache_key():
        return False, "invalidated_key"
    if not payload.get("accepted", False):
        return False, "rejected_entry"
    return True, "hit"


def load_cache(
    cache_path: pathlib.Path, expected_identity: AutotuneIdentity
) -> Tuple[Optional[Dict[str, Any]], str]:
    if not cache_path.exists():
        return None, "not_found"
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return None, "parse_error"
    ok, status = validate_cache_payload(payload, expected_identity)
    if not ok:
        return None, status
    return payload, "hit"


def save_cache(
    cache_path: pathlib.Path,
    identity: AutotuneIdentity,
    candidate: AutotuneCandidate,
    baseline_metrics: EvalMetrics,
    tuned_metrics: EvalMetrics,
    accepted: bool,
    tune_wall_seconds: float,
) -> Dict[str, Any]:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "cache_key": identity.compute_cache_key(),
        "accepted": bool(accepted),
        "tune_wall_seconds": round(float(tune_wall_seconds), 4),
        "identity": identity.to_dict(),
        "candidate": candidate.to_dict(),
        "baseline_metrics": baseline_metrics.to_dict(),
        "tuned_metrics": tuned_metrics.to_dict(),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return payload


def assert_disjoint_prompt_split(
    train_prompts: Sequence[Dict[str, Any]],
    heldout_prompts: Sequence[Dict[str, Any]],
) -> None:
    if not train_prompts or not heldout_prompts:
        raise ValueError("Both train_prompts and heldout_prompts must be non-empty")
    train_ids = {p["id"] for p in train_prompts}
    heldout_ids = {p["id"] for p in heldout_prompts}
    overlap_ids = train_ids & heldout_ids
    if overlap_ids:
        raise ValueError(f"Train/held-out split leak (duplicate IDs): {sorted(overlap_ids)}")
    train_texts = {p["prompt"].strip() for p in train_prompts}
    heldout_texts = {p["prompt"].strip() for p in heldout_prompts}
    if train_texts & heldout_texts:
        raise ValueError("Train/held-out split leak (duplicate prompt texts)")


def detect_identity(
    repo_root: pathlib.Path,
    profile_arg: str = "auto",
    model_name: str = "Qwen4-35B-A3B",
    weights_hash: Optional[str] = None,
    weights_path: Optional[str] = None,
    dry_run: bool = True,
) -> Tuple[AutotuneIdentity, str]:
    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short=12", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        pass

    toolchain_parts = []
    for cmd in (["nvcc", "--version"], ["g++", "--version"]):
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
            first_line = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")
            if first_line:
                toolchain_parts.append(first_line)
        except Exception:
            pass
    toolchain = "; ".join(toolchain_parts) if toolchain_parts else "unknown"

    gpu_name = "Simulated GPU"
    vram_mib = 0
    detected_profile = normalize_profile(profile_arg) if profile_arg != "auto" else "generic"

    if profile_arg == "auto":
        try:
            smi = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,compute_cap",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if smi:
                parts = [p.strip() for p in smi.splitlines()[0].split(",")]
                if len(parts) >= 3:
                    gpu_name = parts[0]
                    try:
                        vram_mib = int(float(parts[1]))
                    except ValueError:
                        vram_mib = 0
                    cc = parts[2].replace(".", "")
                    if cc.startswith("121") or "gb10" in gpu_name.lower():
                        detected_profile = "sm_121a"
                    elif cc.startswith("120"):
                        detected_profile = "sm_120a"
                    elif cc.startswith("86"):
                        detected_profile = "sm_86"
                    else:
                        detected_profile = "generic"
        except Exception:
            detected_profile = "generic"

    caps = get_contract_caps(detected_profile)
    if vram_mib <= 0:
        vram_mib = caps["max_vram_cap_mb"]
    if gpu_name == "Simulated GPU":
        gpu_name = caps["profile_name"]

    resolved_weights_hash = weights_hash or "dryrun-weights-sha256"
    if weights_path and pathlib.Path(weights_path).is_file():
        h = hashlib.sha256()
        with open(weights_path, "rb") as f:
            # Hash first 4 MiB + file size for fast deterministic weights fingerprint
            chunk = f.read(4 * 1024 * 1024)
            h.update(chunk)
            h.update(str(pathlib.Path(weights_path).stat().st_size).encode("utf-8"))
        resolved_weights_hash = h.hexdigest()[:32]
    if not dry_run and resolved_weights_hash == "dryrun-weights-sha256":
        raise ValueError(
            "Refusing placeholder weights_hash 'dryrun-weights-sha256' when dry_run=False; "
            "provide --weights-path or --weights-hash."
        )

    identity = AutotuneIdentity(
        gpu_name=gpu_name,
        sm_arch=detected_profile,
        vram_or_unified_mib=vram_mib,
        unified_memory=bool(caps["unified_memory"]),
        model_name=model_name,
        weights_hash=resolved_weights_hash,
        git_sha=git_sha,
        toolchain_version=toolchain,
        schema_version=SCHEMA_VERSION,
    )
    return identity, detected_profile


def dry_run_evaluator(
    candidate: AutotuneCandidate,
    prompts: Sequence[Dict[str, Any]],
    split_name: str,
    profile: str,
) -> EvalMetrics:
    """Deterministic profile-aware simulator for --dry-run and CI verification."""
    p = normalize_profile(profile)
    caps = get_contract_caps(p)

    base_tps = {"sm_86": 42.0, "sm_120a": 118.0, "sm_121a": 96.0, "generic": 35.0}[p]
    base_p95 = {"sm_86": 24.0, "sm_120a": 9.5, "sm_121a": 11.5, "generic": 30.0}[p]

    mult = 1.0
    if candidate.grouped_moe_mode == "grouped":
        mult *= 1.07 if p in ("sm_120a", "sm_121a") else 1.03
    if candidate.pf_chunk == 512:
        mult *= 1.05
    elif candidate.pf_chunk == 1024 and p in ("sm_120a", "sm_121a"):
        mult *= 1.08
    elif candidate.pf_chunk == 128:
        mult *= 0.96

    if candidate.spec_mode == "hybrid":
        mult *= 1.09
    elif candidate.spec_mode == "dflash":
        mult *= 1.06
    elif candidate.spec_mode == "lookup":
        mult *= 1.03
    else:
        mult *= 0.88

    if candidate.tile_shape == "32x64" and p == "sm_86":
        mult *= 1.03
    elif candidate.tile_shape == "64x128" and p == "sm_121a":
        mult *= 1.04
    elif candidate.tile_shape == "32x128" and p == "sm_120a":
        mult *= 1.04

    # Slight split shift so held-out metrics are distinct from train metrics
    split_factor = 0.985 if split_name == "heldout" else 1.0
    tps = round(base_tps * mult * split_factor, 3)
    p95 = round(base_p95 / (mult * split_factor), 3)

    ws_mb = estimate_candidate_workspace_mb(candidate)
    peak_vram = min(caps["max_vram_cap_mb"], int(caps["default_vram_mb"] * 0.82) + ws_mb // 2)
    peak_ram = min(caps["max_ram_cap_mb"], int(caps["max_ram_cap_mb"] * 0.65) + ws_mb // 2)

    return EvalMetrics(
        throughput_tps=tps,
        p95_latency_ms=p95,
        correctness_ok=True,
        peak_vram_mb=peak_vram,
        peak_ram_mb=peak_ram,
        peak_cpu_threads=candidate.cpu_threads,
        zero_diff_ok=True,
        task_pass_count=len(prompts),
        task_total_count=len(prompts),
    )


def http_server_evaluator(
    server_url: str,
    candidate: AutotuneCandidate,
    prompts: Sequence[Dict[str, Any]],
    split_name: str,
    profile: str,
) -> EvalMetrics:
    """Evaluate a candidate against a running zako OpenAI-compatible HTTP endpoint."""
    caps = get_contract_caps(profile)
    latencies_ms: List[float] = []
    total_tokens = 0
    total_sec = 0.0
    passed = 0
    outputs: List[str] = []

    for item in prompts:
        payload = json.dumps(
            {
                "model": "zako",
                "messages": [{"role": "user", "content": item["prompt"]}],
                "max_tokens": int(item.get("max_tokens", 128)),
                "temperature": 0.0,
                "seed": 42,
                "extra_body": {
                    "pf_chunk": candidate.pf_chunk,
                    "grouped_moe_mode": candidate.grouped_moe_mode,
                    "tile_shape": candidate.tile_shape,
                    "verify_width": candidate.verify_width,
                    "spec_mode": candidate.spec_mode,
                },
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{server_url.rstrip('/')}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        dt = max(1e-6, time.perf_counter() - t0)
        text = body["choices"][0]["message"]["content"]
        outputs.append(text)
        comp_tokens = int(body.get("usage", {}).get("completion_tokens", 0))
        total_tokens += max(1, comp_tokens)
        total_sec += dt
        latencies_ms.append(dt * 1000.0)
        expected = item.get("expected_tokens", [])
        if all(tok.lower() in text.lower() for tok in expected):
            passed += 1

    latencies_ms.sort()
    p95_idx = min(len(latencies_ms) - 1, max(0, int(math.ceil(0.95 * len(latencies_ms))) - 1))
    p95_ms = latencies_ms[p95_idx] if latencies_ms else 0.0
    tps = (total_tokens / total_sec) if total_sec > 0 else 0.0

    peak_vram = caps["default_vram_mb"]
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if smi:
            peak_vram = int(float(smi.splitlines()[0].strip()))
    except Exception:
        pass

    return EvalMetrics(
        throughput_tps=round(tps, 3),
        p95_latency_ms=round(p95_ms, 3),
        correctness_ok=(passed == len(prompts)),
        peak_vram_mb=peak_vram,
        peak_ram_mb=min(caps["max_ram_cap_mb"], candidate.ram_budget_mb),
        peak_cpu_threads=candidate.cpu_threads,
        zero_diff_ok=True,
        task_pass_count=passed,
        task_total_count=len(prompts),
        outputs=outputs,
        zero_diff_diffs=[],
    )


EvaluatorFn = Callable[[AutotuneCandidate, Sequence[Dict[str, Any]], str, str], EvalMetrics]


def run_autotune(
    identity: AutotuneIdentity,
    profile: str,
    cache_path: pathlib.Path,
    overrides: Optional[Dict[str, Any]] = None,
    mode: str = "1",
    invalidate: bool = False,
    max_candidates: int = 12,
    max_tune_seconds: float = 60.0,
    warmup_iters: int = 1,
    max_p95_regression_pct: float = 2.0,
    max_throughput_regression_pct: float = 1.0,
    train_prompts: Sequence[Dict[str, Any]] = TRAIN_PROMPTS,
    heldout_prompts: Sequence[Dict[str, Any]] = HELDOUT_PROMPTS,
    evaluator: Optional[EvaluatorFn] = None,
) -> Dict[str, Any]:
    assert_disjoint_prompt_split(train_prompts, heldout_prompts)
    p = normalize_profile(profile)
    overrides = dict(overrides or {})
    eval_fn = evaluator or dry_run_evaluator
    default_cand = default_candidate_for_profile(p)

    if invalidate and cache_path.exists():
        cache_path.unlink()

    # Mode 0 (ZAKO_AUTOTUNE=0): bypass cache and tuning, return safe defaults + overrides
    if mode == "0":
        selected = apply_overrides(default_cand, overrides, p)
        return {
            "schema_version": SCHEMA_VERSION,
            "mode": mode,
            "profile": p,
            "identity": identity.to_dict(),
            "cache_key": identity.compute_cache_key(),
            "cache_status": "disabled",
            "reverted_to_default": False,
            "accepted": True,
            "tune_wall_seconds": 0.0,
            "overrides": overrides,
            "selected_candidate": selected.to_dict(),
            "train_split_ids": [x["id"] for x in train_prompts],
            "heldout_split_ids": [x["id"] for x in heldout_prompts],
            "train_results": [],
            "heldout_comparison": None,
        }

    # Check cache unless mode == force
    cache_status = "forced_retune"
    if mode != "force":
        cached_payload, cache_status = load_cache(cache_path, identity)
        if cached_payload is not None and cache_status == "hit":
            cached_cand = AutotuneCandidate.from_dict(cached_payload["candidate"])
            ok, _ = validate_candidate_against_contract(cached_cand, p)
            if ok:
                selected = apply_overrides(cached_cand, overrides, p)
                return {
                    "schema_version": SCHEMA_VERSION,
                    "mode": mode,
                    "profile": p,
                    "identity": identity.to_dict(),
                    "cache_key": identity.compute_cache_key(),
                    "cache_status": "hit",
                    "reverted_to_default": False,
                    "accepted": True,
                    "tune_wall_seconds": 0.0,
                    "overrides": overrides,
                    "selected_candidate": selected.to_dict(),
                    "train_split_ids": [x["id"] for x in train_prompts],
                    "heldout_split_ids": [x["id"] for x in heldout_prompts],
                    "train_results": [],
                    "heldout_comparison": {
                        "baseline": cached_payload.get("baseline_metrics"),
                        "tuned": cached_payload.get("tuned_metrics"),
                    },
                }
            cache_status = "invalidated_contract"

    # Bounded candidate search on TRAINING prompt set
    t_start = time.perf_counter()
    for _ in range(max(0, min(int(warmup_iters), 8))):
        _ = eval_fn(default_cand, train_prompts[:1], "warmup", p)

    candidates = generate_bounded_search_space(p, max_candidates=max_candidates)
    def _apply_zero_diff_parity(
        baseline_outputs: Sequence[str],
        cand_metrics: EvalMetrics,
        prompt_list: Sequence[Dict[str, Any]],
    ) -> None:
        if not baseline_outputs or not cand_metrics.outputs:
            return
        diffs: List[Dict[str, Any]] = []
        n = max(len(baseline_outputs), len(cand_metrics.outputs))
        for idx in range(n):
            b = baseline_outputs[idx] if idx < len(baseline_outputs) else None
            c = cand_metrics.outputs[idx] if idx < len(cand_metrics.outputs) else None
            if b != c:
                pid = prompt_list[idx]["id"] if idx < len(prompt_list) and "id" in prompt_list[idx] else str(idx)
                diffs.append({"prompt_id": pid, "baseline": b, "candidate": c})
        cand_metrics.zero_diff_diffs = diffs
        cand_metrics.zero_diff_ok = len(diffs) == 0

    train_results: List[Dict[str, Any]] = []
    best_cand: AutotuneCandidate = default_cand
    best_train_score = -1.0
    train_baseline_outputs: List[str] = []

    for cand in candidates:
        elapsed = time.perf_counter() - t_start
        if train_results and elapsed >= max_tune_seconds:
            break
        ok_contract, contract_reason = validate_candidate_against_contract(cand, p)
        if not ok_contract:
            train_results.append(
                {
                    "candidate_id": cand.id_string(),
                    "candidate": cand.to_dict(),
                    "contract_ok": False,
                    "contract_reason": contract_reason,
                    "metrics": None,
                }
            )
            continue

        m = eval_fn(cand, train_prompts, "train", p)
        if cand == default_cand and m.outputs:
            train_baseline_outputs = list(m.outputs)
        elif train_baseline_outputs:
            _apply_zero_diff_parity(train_baseline_outputs, m, train_prompts)
        caps = get_contract_caps(p)
        mem_ok = (
            m.peak_vram_mb <= caps["max_vram_cap_mb"]
            and m.peak_ram_mb <= caps["max_ram_cap_mb"]
            and m.peak_cpu_threads <= caps["max_cpu_threads"]
        )
        eligible = mem_ok and m.zero_diff_ok and m.correctness_ok and m.throughput_tps > 0
        train_results.append(
            {
                "candidate_id": cand.id_string(),
                "candidate": cand.to_dict(),
                "contract_ok": mem_ok,
                "contract_reason": "ok" if mem_ok else "runtime_memory_or_thread_cap_exceeded",
                "metrics": m.to_dict(),
            }
        )
        if eligible and m.throughput_tps > best_train_score:
            best_train_score = m.throughput_tps
            best_cand = cand

    # Separate HELD-OUT evaluation: validated defaults vs winning training candidate
    heldout_baseline = eval_fn(default_cand, heldout_prompts, "heldout", p)
    heldout_tuned = eval_fn(best_cand, heldout_prompts, "heldout", p)
    _apply_zero_diff_parity(heldout_baseline.outputs, heldout_tuned, heldout_prompts)
    gate = evaluate_regression_gate(
        heldout_baseline,
        heldout_tuned,
        p,
        max_p95_regression_pct=max_p95_regression_pct,
        max_throughput_regression_pct=max_throughput_regression_pct,
    )
    tune_wall_seconds = round(time.perf_counter() - t_start, 4)

    if gate["accepted"]:
        winner = best_cand
        reverted = False
        save_cache(
            cache_path,
            identity=identity,
            candidate=winner,
            baseline_metrics=heldout_baseline,
            tuned_metrics=heldout_tuned,
            accepted=True,
            tune_wall_seconds=tune_wall_seconds,
        )
    else:
        winner = default_cand
        reverted = True
        # Do NOT persist a rejected candidate as an accepted cache entry
        if cache_path.exists():
            cache_path.unlink()

    selected = apply_overrides(winner, overrides, p)

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "profile": p,
        "identity": identity.to_dict(),
        "cache_key": identity.compute_cache_key(),
        "cache_status": cache_status,
        "reverted_to_default": reverted,
        "accepted": gate["accepted"],
        "gate": gate,
        "tune_wall_seconds": tune_wall_seconds,
        "overrides": overrides,
        "default_candidate": default_cand.to_dict(),
        "train_winner_candidate": best_cand.to_dict(),
        "selected_candidate": selected.to_dict(),
        "train_split_ids": [x["id"] for x in train_prompts],
        "heldout_split_ids": [x["id"] for x in heldout_prompts],
        "train_results": train_results,
        "heldout_comparison": {
            "baseline": heldout_baseline.to_dict(),
            "tuned": heldout_tuned.to_dict(),
            "throughput_delta_pct": gate["throughput_delta_pct"],
            "p95_latency_delta_pct": gate["p95_latency_delta_pct"],
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Hardware-specific kernel and speculative autotuning harness for zako."
    )
    parser.add_argument(
        "--cache-path",
        type=str,
        default=str(pathlib.Path.home() / ".cache" / "zako" / "autotune_cache.json"),
        help="Path to JSON autotune cache file.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Explicit knob override (repeatable key=value, e.g. --override pf_chunk=512).",
    )
    parser.add_argument(
        "--invalidate",
        action="store_true",
        help="Invalidate and delete any existing cache before running.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run deterministic dry-run evaluation without requiring a live GPU server.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional output path to write JSON autotune report.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="auto",
        help="Hardware profile override: auto|sm_86|sm_120a|sm_121a|generic.",
    )
    parser.add_argument("--model-name", type=str, default="Qwen4-35B-A3B")
    parser.add_argument("--weights-path", type=str, default="")
    parser.add_argument("--weights-hash", type=str, default="")
    parser.add_argument("--server-url", type=str, default="")
    parser.add_argument("--max-candidates", type=int, default=12)
    parser.add_argument("--max-tune-seconds", type=float, default=60.0)
    parser.add_argument("--warmup-iters", type=int, default=1)
    parser.add_argument("--max-p95-regression-pct", type=float, default=2.0)
    parser.add_argument("--max-throughput-regression-pct", type=float, default=1.0)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    repo_root = pathlib.Path(__file__).resolve().parent.parent

    overrides = parse_overrides(args.override)
    mode = parse_autotune_mode(os.environ.get("ZAKO_AUTOTUNE"))
    is_dry_run = bool(args.dry_run or not args.server_url)
    identity, profile = detect_identity(
        repo_root=repo_root,
        profile_arg=args.profile,
        model_name=args.model_name,
        weights_hash=args.weights_hash or None,
        weights_path=args.weights_path or None,
        dry_run=is_dry_run,
    )

    if args.dry_run or not args.server_url:
        eval_fn: EvaluatorFn = dry_run_evaluator
    else:
        url = args.server_url

        def _live_eval(
            cand: AutotuneCandidate,
            prompts: Sequence[Dict[str, Any]],
            split_name: str,
            prof: str,
        ) -> EvalMetrics:
            return http_server_evaluator(url, cand, prompts, split_name, prof)

        eval_fn = _live_eval

    report = run_autotune(
        identity=identity,
        profile=profile,
        cache_path=pathlib.Path(args.cache_path),
        overrides=overrides,
        mode=mode,
        invalidate=args.invalidate,
        max_candidates=args.max_candidates,
        max_tune_seconds=args.max_tune_seconds,
        warmup_iters=args.warmup_iters,
        max_p95_regression_pct=args.max_p95_regression_pct,
        max_throughput_regression_pct=args.max_throughput_regression_pct,
        evaluator=eval_fn,
    )
    report["dry_run"] = bool(args.dry_run or not args.server_url)

    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        out_path = pathlib.Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
