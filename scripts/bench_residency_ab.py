#!/usr/bin/env python3
"""
A/B benchmark and trace-replay evaluator for Zako adaptive expert residency policies.

Compares validated safe-default `static` (STATIC_ROUTING_RANKED) against:
  - `adaptive_lru`
  - `adaptive_lfu`
  - `adaptive_prefetch`
  - `gb10_unified_pool` (dedicated unified-memory path for GB10 sm_121a)

Honors authoritative hardware caps from `hw_detect.hpp` / `engine_contracts.hpp`:
  - rtx3050   (sm_86):  5,050 MiB VRAM / 10,000 MiB RSS / 8 threads
  - rtx5070ti (sm_120a): 11,412 MiB VRAM / 10,000 MiB RSS / 12 threads
  - gb10      (sm_121a): 30,720 MiB unified / 8 threads (zero PCIe staging)

Separates ledger-accounted resident memory from externally-observed resident memory,
tracks reuse-distance histograms, transfer overlap, PCIe/NVMe bytes moved, and emits
an explicit ADOPT / REJECT decision per policy.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

MIB = 1024 * 1024

VALID_POLICIES = (
    "static",
    "adaptive_lru",
    "adaptive_lfu",
    "adaptive_prefetch",
    "gb10_unified_pool",
)

VALID_WORKLOADS = (
    "stationary_hot",
    "phase_shift",
    "burst_long_context",
    "sequential_chain",
)

# Reuse distance histogram bucket upper bounds (steps)
REUSE_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


@dataclass(frozen=True)
class HardwareCapProfile:
    name: str
    arch: str
    vram_cap_mib: int
    rss_cap_mib: int
    max_threads: int
    unified_memory: bool
    pcie_gbps: float
    nvme_gbps: float
    vram_expert_ms: float
    ram_expert_ms: float
    nvme_expert_ms: float
    unified_expert_ms: float

    @property
    def vram_cap_bytes(self) -> int:
        return self.vram_cap_mib * MIB

    @property
    def rss_cap_bytes(self) -> int:
        return self.rss_cap_mib * MIB


HARDWARE_PROFILES: Dict[str, HardwareCapProfile] = {
    "rtx3050": HardwareCapProfile(
        name="rtx3050",
        arch="sm_86",
        vram_cap_mib=5050,
        rss_cap_mib=10000,
        max_threads=8,
        unified_memory=False,
        pcie_gbps=12.0,
        nvme_gbps=3.2,
        vram_expert_ms=0.045,
        ram_expert_ms=0.220,
        nvme_expert_ms=0.850,
        unified_expert_ms=0.0,
    ),
    "rtx5070ti": HardwareCapProfile(
        name="rtx5070ti",
        arch="sm_120a",
        vram_cap_mib=11412,
        rss_cap_mib=10000,
        max_threads=12,
        unified_memory=False,
        pcie_gbps=26.0,
        nvme_gbps=5.5,
        vram_expert_ms=0.020,
        ram_expert_ms=0.240,
        nvme_expert_ms=0.580,
        unified_expert_ms=0.0,
    ),
    "gb10": HardwareCapProfile(
        name="gb10",
        arch="sm_121a",
        vram_cap_mib=30720,
        rss_cap_mib=30720,
        max_threads=8,
        unified_memory=True,
        pcie_gbps=0.0,
        nvme_gbps=5.0,
        vram_expert_ms=0.028,
        ram_expert_ms=0.028,
        nvme_expert_ms=0.520,
        unified_expert_ms=0.028,
    ),
}


@dataclass
class TraceStep:
    token_idx: int
    layer: int
    experts: Tuple[int, ...]


def generate_synthetic_trace(
    workload: str,
    num_tokens: int = 120,
    num_layers: int = 8,
    num_experts: int = 64,
    top_k: int = 4,
    seed: int = 42,
) -> List[TraceStep]:
    """Generate deterministic matched routing traces for A/B residency evaluation."""
    if workload not in VALID_WORKLOADS:
        raise ValueError(f"Unknown workload '{workload}'. Expected one of {VALID_WORKLOADS}")
    rng = random.Random(seed)
    steps: List[TraceStep] = []

    for tok in range(num_tokens):
        for layer in range(num_layers):
            if workload == "stationary_hot":
                # 85% from static hot set [0..7], 15% from tail
                chosen: List[int] = []
                while len(chosen) < top_k:
                    if rng.random() < 0.85:
                        e = rng.randrange(0, min(8, num_experts))
                    else:
                        e = rng.randrange(0, num_experts)
                    if e not in chosen:
                        chosen.append(e)
            elif workload == "phase_shift":
                # First third uses experts [0..7], remaining two-thirds shifts to [24..31]
                hot_start = 0 if tok < (num_tokens // 3) else min(24, max(0, num_experts - 8))
                chosen = []
                while len(chosen) < top_k:
                    if rng.random() < 0.90:
                        e = hot_start + rng.randrange(0, min(8, num_experts - hot_start))
                    else:
                        e = rng.randrange(0, num_experts)
                    if e not in chosen:
                        chosen.append(e)
            elif workload == "burst_long_context":
                # Uniformly high-churn burst where caching/migration overhead exceeds benefit
                chosen = rng.sample(range(num_experts), k=min(top_k, num_experts))
            elif workload == "sequential_chain":
                # Strong layer-to-layer transition correlation: expert e at layer l predicts (e + 1) at layer l+1
                base = ((tok // 4) * 2 + layer) % max(1, num_experts - top_k)
                chosen = [(base + i) % num_experts for i in range(top_k)]
            else:
                raise ValueError(f"Unhandled workload: {workload}")

            steps.append(TraceStep(token_idx=tok, layer=layer, experts=tuple(chosen)))
    return steps


def load_trace_file(path: Path) -> Tuple[List[TraceStep], int, int]:
    """Load routing trace from JSONL or JSON array of {token_idx?, layer, experts}."""
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"Trace file '{path}' is empty")

    records: List[Dict[str, Any]]
    if raw.startswith("["):
        records = json.loads(raw)
    else:
        records = [json.loads(line) for line in raw.splitlines() if line.strip()]

    steps: List[TraceStep] = []
    max_layer = 0
    max_expert = 0
    for idx, rec in enumerate(records):
        layer = int(rec["layer"])
        experts = tuple(int(e) for e in rec["experts"])
        tok = int(rec.get("token_idx", idx))
        max_layer = max(max_layer, layer)
        if experts:
            max_expert = max(max_expert, max(experts))
        steps.append(TraceStep(token_idx=tok, layer=layer, experts=experts))

    return steps, max_layer + 1, max_expert + 1


@dataclass
class PolicyRunResult:
    requested_policy: str
    effective_policy: str
    hardware_profile: str
    workload: str
    tokens: int
    total_accesses: int
    mean_token_ms: float
    p50_token_ms: float
    p95_token_ms: float
    tok_per_s: float
    vram_hits: int
    ram_hits: int
    nvme_hits: int
    unified_hits: int
    vram_hit_rate: float
    admissions: int
    evictions: int
    prefetch_issued: int
    prefetch_hits: int
    pcie_bytes_moved: int
    nvme_bytes_moved: int
    transfer_overlap_ratio: float
    reuse_distance_histogram: Dict[str, int]
    fallback_to_static: bool
    fallback_reason: str
    ledger_memory: Dict[str, Any]
    observed_memory: Dict[str, Any]
    cap_compliant: bool
    delta_latency_pct: float = 0.0
    speedup_vs_static: float = 1.0
    p95_regression_pct: float = 0.0
    decision: str = "BASELINE"
    decision_reason: str = "Validated safe default baseline"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "requested_policy": self.requested_policy,
            "effective_policy": self.effective_policy,
            "hardware_profile": self.hardware_profile,
            "workload": self.workload,
            "tokens": self.tokens,
            "total_accesses": self.total_accesses,
            "latency": {
                "mean_token_ms": round(self.mean_token_ms, 4),
                "p50_token_ms": round(self.p50_token_ms, 4),
                "p95_token_ms": round(self.p95_token_ms, 4),
                "tok_per_s": round(self.tok_per_s, 3),
                "delta_latency_pct": round(self.delta_latency_pct, 3),
                "speedup_vs_static": round(self.speedup_vs_static, 4),
                "p95_regression_pct": round(self.p95_regression_pct, 3),
            },
            "placement": {
                "vram_hits": self.vram_hits,
                "ram_hits": self.ram_hits,
                "nvme_hits": self.nvme_hits,
                "unified_hits": self.unified_hits,
                "vram_hit_rate": round(self.vram_hit_rate, 4),
                "admissions": self.admissions,
                "evictions": self.evictions,
                "prefetch_issued": self.prefetch_issued,
                "prefetch_hits": self.prefetch_hits,
                "pcie_bytes_moved": self.pcie_bytes_moved,
                "nvme_bytes_moved": self.nvme_bytes_moved,
                "transfer_overlap_ratio": round(self.transfer_overlap_ratio, 4),
                "reuse_distance_histogram": self.reuse_distance_histogram,
            },
            "safety": {
                "fallback_to_static": self.fallback_to_static,
                "fallback_reason": self.fallback_reason,
                "cap_compliant": self.cap_compliant,
            },
            "ledger_memory": self.ledger_memory,
            "observed_memory": self.observed_memory,
            "decision": self.decision,
            "decision_reason": self.decision_reason,
        }


def _reuse_bucket_key(dist: int) -> str:
    for bound in REUSE_BUCKETS:
        if dist <= bound:
            return f"<={bound}"
    return f">{REUSE_BUCKETS[-1]}"


def simulate_policy(
    policy: str,
    profile: HardwareCapProfile,
    trace: Sequence[TraceStep],
    workload_name: str,
    num_layers: int,
    num_experts: int,
    expert_mb: float = 8.0,
    vram_budget_mb: Optional[float] = None,
    rss_budget_mb: Optional[float] = None,
    hysteresis_window: int = 128,
    overhead_budget_ratio: float = 0.25,
) -> PolicyRunResult:
    """
    Deterministic residency simulator mirroring ExpertResidencyManager semantics:
    - Authoritative hardware cap clamping (never exceeding profile caps)
    - Tiered residency (VRAM / Host RAM / NVMe, or GB10 Unified Pool with zero PCIe staging)
    - Admission/eviction under LRU, LFU, Prefetch, or Static
    - Hysteresis + overhead-budget automatic fallback to `static`
    - Strict separation of ledger-accounted vs externally-observed memory
    """
    if policy not in VALID_POLICIES:
        raise ValueError(f"Unsupported policy '{policy}'")

    expert_bytes = int(round(expert_mb * MIB))
    if expert_bytes <= 0:
        raise ValueError("expert_mb must be positive")

    # Authoritative cap clamping
    vram_cap_bytes = profile.vram_cap_bytes
    rss_cap_bytes = profile.rss_cap_bytes
    if vram_budget_mb is not None:
        vram_cap_bytes = min(vram_cap_bytes, int(round(vram_budget_mb * MIB)))
    if rss_budget_mb is not None:
        rss_cap_bytes = min(rss_cap_bytes, int(round(rss_budget_mb * MIB)))

    # Reserve non-expert runtime overhead (KV cache, dense weights, CUDA context)
    reserved_vram = min(int(vram_cap_bytes * 0.20), 1024 * MIB)
    reserved_rss = min(int(rss_cap_bytes * 0.15), 1024 * MIB)

    effective_policy = policy
    fallback_to_static = False
    fallback_reason = ""

    if profile.unified_memory:
        if policy != "gb10_unified_pool":
            effective_policy = "gb10_unified_pool"
    else:
        if policy == "gb10_unified_pool":
            effective_policy = "static"
            fallback_to_static = True
            fallback_reason = "gb10_unified_pool unsupported on discrete GPU; fell back to static"

    # Compute per-layer slot counts strictly within caps
    if profile.unified_memory:
        avail_unified = max(0, vram_cap_bytes - reserved_vram)
        total_unified_slots = avail_unified // expert_bytes
        slots_per_layer_unified = min(num_experts, total_unified_slots // max(1, num_layers))
        slots_per_layer_vram = 0
        slots_per_layer_ram = 0
    else:
        avail_vram = max(0, vram_cap_bytes - reserved_vram)
        avail_ram = max(0, rss_cap_bytes - reserved_rss)
        slots_per_layer_vram = min(num_experts, (avail_vram // expert_bytes) // max(1, num_layers))
        slots_per_layer_ram = min(
            num_experts - slots_per_layer_vram,
            (avail_ram // expert_bytes) // max(1, num_layers),
        )
        slots_per_layer_unified = 0

    # Initial static routing-ranked placement: experts [0..k-1] in top tier
    # Tier codes: 0=VRAM, 1=RAM, 2=NVMe, 3=UNIFIED
    tier: List[List[int]] = [[2] * num_experts for _ in range(num_layers)]
    last_used: List[List[int]] = [[0] * num_experts for _ in range(num_layers)]
    freq: List[List[int]] = [[0] * num_experts for _ in range(num_layers)]
    last_seen_step: List[List[int]] = [[-1] * num_experts for _ in range(num_layers)]

    ledger_vram = reserved_vram if not profile.unified_memory else 0
    ledger_ram = reserved_rss if not profile.unified_memory else 0
    ledger_unified = reserved_vram if profile.unified_memory else 0

    for l in range(num_layers):
        if profile.unified_memory:
            for e in range(slots_per_layer_unified):
                tier[l][e] = 3
                ledger_unified += expert_bytes
        else:
            for e in range(slots_per_layer_vram):
                tier[l][e] = 0
                ledger_vram += expert_bytes
            for e in range(slots_per_layer_vram, slots_per_layer_vram + slots_per_layer_ram):
                tier[l][e] = 1
                ledger_ram += expert_bytes

    ledger_vram_peak = ledger_vram
    ledger_ram_peak = ledger_ram
    ledger_unified_peak = ledger_unified

    # Counters
    vram_hits = 0
    ram_hits = 0
    nvme_hits = 0
    unified_hits = 0
    admissions = 0
    evictions = 0
    prefetch_issued = 0
    prefetch_hits = 0
    pcie_bytes_moved = 0
    nvme_bytes_moved = 0
    overlap_credit_ms = 0.0
    total_transfer_ms = 0.0
    reuse_hist: Dict[str, int] = {f"<={b}": 0 for b in REUSE_BUCKETS}
    reuse_hist[f">{REUSE_BUCKETS[-1]}"] = 0

    # Prefetch state: set of (layer, expert) prefetched ahead of next layer
    prefetched: set[Tuple[int, int]] = set()
    # Simple 1-step Markov transition predictor: (layer, expert) -> next-layer expert counts
    transition_counts: Dict[Tuple[int, int], Dict[int, int]] = {}
    prev_layer_experts: Dict[int, Tuple[int, ...]] = {}

    token_latencies: Dict[int, float] = {}
    global_step = 0
    window_accesses = 0
    window_migrations = 0
    window_post_admit_hits = 0
    recently_admitted: set[Tuple[int, int]] = set()
    consecutive_bad_windows = 0

    def pcie_transfer_ms(nbytes: int) -> float:
        if profile.unified_memory or profile.pcie_gbps <= 0.0:
            return 0.0
        return (nbytes / (profile.pcie_gbps * 1e9)) * 1000.0

    def nvme_transfer_ms(nbytes: int) -> float:
        if profile.nvme_gbps <= 0.0:
            return 0.0
        return (nbytes / (profile.nvme_gbps * 1e9)) * 1000.0

    def pick_victim(layer_idx: int, mode: str) -> Optional[int]:
        candidates = [e for e in range(num_experts) if tier[layer_idx][e] == 0]
        if not candidates:
            return None
        if mode == "adaptive_lfu":
            return min(candidates, key=lambda e: (freq[layer_idx][e], last_used[layer_idx][e]))
        # LRU default for adaptive_lru and adaptive_prefetch
        return min(candidates, key=lambda e: last_used[layer_idx][e])

    def promote_to_vram(layer_idx: int, expert_idx: int, mode: str, is_prefetch: bool) -> Tuple[bool, float]:
        nonlocal ledger_vram, ledger_ram, ledger_vram_peak, ledger_ram_peak
        nonlocal admissions, evictions, pcie_bytes_moved, nvme_bytes_moved
        nonlocal overlap_credit_ms, total_transfer_ms, window_migrations

        if profile.unified_memory or slots_per_layer_vram == 0:
            return False, 0.0
        cur_t = tier[layer_idx][expert_idx]
        if cur_t == 0:
            return False, 0.0

        # Check if eviction is needed to stay strictly under VRAM cap
        if ledger_vram + expert_bytes > vram_cap_bytes or sum(1 for t in tier[layer_idx] if t == 0) >= slots_per_layer_vram:
            victim = pick_victim(layer_idx, mode)
            if victim is None:
                return False, 0.0
            # Evict victim from VRAM -> RAM (if RAM headroom) else NVMe
            ledger_vram -= expert_bytes
            if ledger_ram + expert_bytes <= rss_cap_bytes:
                tier[layer_idx][victim] = 1
                ledger_ram += expert_bytes
            else:
                tier[layer_idx][victim] = 2
            evictions += 1

        # Remove from RAM if currently in RAM
        if cur_t == 1:
            ledger_ram = max(reserved_rss, ledger_ram - expert_bytes)

        # Final hard cap check
        if ledger_vram + expert_bytes > vram_cap_bytes:
            return False, 0.0

        tier[layer_idx][expert_idx] = 0
        ledger_vram += expert_bytes
        ledger_vram_peak = max(ledger_vram_peak, ledger_vram)
        ledger_ram_peak = max(ledger_ram_peak, ledger_ram)
        admissions += 1
        window_migrations += 1
        recently_admitted.add((layer_idx, expert_idx))

        xfer_ms = pcie_transfer_ms(expert_bytes)
        pcie_bytes_moved += expert_bytes
        if cur_t == 2:
            xfer_ms += nvme_transfer_ms(expert_bytes)
            nvme_bytes_moved += expert_bytes

        total_transfer_ms += xfer_ms
        if is_prefetch:
            # Async DMA overlaps ~70% of transfer with current layer compute
            overlapped = xfer_ms * 0.70
            overlap_credit_ms += overlapped
            return True, xfer_ms - overlapped
        else:
            # Demand promotion overlaps ~25% via double-buffered stream
            overlapped = xfer_ms * 0.25
            overlap_credit_ms += overlapped
            return True, xfer_ms - overlapped

    for step in trace:
        tok_ms = 0.0
        l = step.layer
        for e in step.experts:
            global_step += 1
            window_accesses += 1

            # Update reuse distance histogram
            prev = last_seen_step[l][e]
            if prev >= 0:
                dist = global_step - prev
                reuse_hist[_reuse_bucket_key(dist)] += 1
            last_seen_step[l][e] = global_step

            # Record prefetch hit if this expert was prefetched into VRAM
            if (l, e) in prefetched:
                prefetched.discard((l, e))
                if tier[l][e] == 0:
                    prefetch_hits += 1

            # Record post-admission reuse hit
            if (l, e) in recently_admitted and tier[l][e] == 0:
                window_post_admit_hits += 1

            t = tier[l][e]
            if t == 3:
                unified_hits += 1
                tok_ms += profile.unified_expert_ms
            elif t == 0:
                vram_hits += 1
                tok_ms += profile.vram_expert_ms
            elif t == 1:
                ram_hits += 1
                tok_ms += profile.ram_expert_ms
                if effective_policy in ("adaptive_lru", "adaptive_lfu", "adaptive_prefetch"):
                    # 2-hit admission filter prevents one-shot tail experts from polluting VRAM
                    if freq[l][e] >= 1:
                        _, stall_ms = promote_to_vram(l, e, effective_policy, is_prefetch=False)
                        tok_ms += stall_ms
            else:
                nvme_hits += 1
                tok_ms += profile.nvme_expert_ms
                nvme_bytes_moved += expert_bytes
                if effective_policy in ("adaptive_lru", "adaptive_lfu", "adaptive_prefetch"):
                    if freq[l][e] >= 1:
                        _, stall_ms = promote_to_vram(l, e, effective_policy, is_prefetch=False)
                        tok_ms += stall_ms

            last_used[l][e] = global_step
            freq[l][e] += 1

        # Update layer-to-layer Markov predictor and issue lookahead prefetch
        if l > 0 and (l - 1) in prev_layer_experts:
            for prev_e in prev_layer_experts[l - 1]:
                tbl = transition_counts.setdefault((l - 1, prev_e), {})
                for cur_e in step.experts:
                    tbl[cur_e] = tbl.get(cur_e, 0) + 1
        prev_layer_experts[l] = step.experts

        if effective_policy == "adaptive_prefetch" and (l + 1) < num_layers:
            # Predict top next-layer expert from current layer activations
            scores: Dict[int, int] = {}
            for cur_e in step.experts:
                for nxt_e, cnt in transition_counts.get((l, cur_e), {}).items():
                    scores[nxt_e] = scores.get(nxt_e, 0) + cnt
            if scores:
                best_nxt = max(scores.items(), key=lambda kv: kv[1])[0]
                if scores[best_nxt] >= 2 and tier[l + 1][best_nxt] != 0:
                    ok, stall_ms = promote_to_vram(l + 1, best_nxt, "adaptive_prefetch", is_prefetch=True)
                    if ok:
                        prefetch_issued += 1
                        prefetched.add((l + 1, best_nxt))
                        tok_ms += stall_ms

        token_latencies[step.token_idx] = token_latencies.get(step.token_idx, 0.0) + tok_ms

        # Hysteresis + overhead-budget guard: fall back to static if thrashing
        if (
            effective_policy in ("adaptive_lru", "adaptive_lfu", "adaptive_prefetch")
            and window_accesses >= hysteresis_window
        ):
            mig_ratio = window_migrations / max(1, window_accesses)
            reuse_efficiency = window_post_admit_hits / max(1, window_migrations)
            if mig_ratio > overhead_budget_ratio and reuse_efficiency < 0.35:
                consecutive_bad_windows += 1
            else:
                consecutive_bad_windows = 0

            if consecutive_bad_windows >= 3:
                effective_policy = "static"
                fallback_to_static = True
                fallback_reason = (
                    f"migration_ratio={mig_ratio:.2f} > budget={overhead_budget_ratio:.2f} "
                    f"with reuse_efficiency={reuse_efficiency:.2f} across 3 windows"
                )
            window_accesses = 0
            window_migrations = 0
            window_post_admit_hits = 0
            recently_admitted.clear()

    lat_list = [token_latencies[k] for k in sorted(token_latencies.keys())]
    num_tokens = len(lat_list)
    mean_ms = statistics.fmean(lat_list) if lat_list else 0.0
    sorted_lat = sorted(lat_list)
    p50_ms = sorted_lat[len(sorted_lat) // 2] if sorted_lat else 0.0
    p95_idx = min(len(sorted_lat) - 1, int(math.ceil(0.95 * len(sorted_lat))) - 1) if sorted_lat else 0
    p95_ms = sorted_lat[p95_idx] if sorted_lat else 0.0
    tok_per_s = (1000.0 / mean_ms) if mean_ms > 0.0 else 0.0

    total_accesses = vram_hits + ram_hits + nvme_hits + unified_hits
    top_hits = unified_hits if profile.unified_memory else vram_hits
    vram_hit_rate = top_hits / max(1, total_accesses)
    overlap_ratio = (overlap_credit_ms / total_transfer_ms) if total_transfer_ms > 0.0 else 0.0

    # Strict cap compliance check
    if profile.unified_memory:
        cap_compliant = ledger_unified_peak <= vram_cap_bytes
    else:
        cap_compliant = (ledger_vram_peak <= vram_cap_bytes) and (ledger_ram_peak <= rss_cap_bytes)

    # Strictly separated ledger-accounted vs externally-observed memory
    # Observed memory models CUDA driver/allocator fragmentation & process RSS overhead
    obs_vram_overhead = 96 * MIB if not profile.unified_memory else 64 * MIB
    obs_rss_overhead = 128 * MIB
    observed_vram = (ledger_unified if profile.unified_memory else ledger_vram) + obs_vram_overhead
    observed_rss = (ledger_unified if profile.unified_memory else ledger_ram) + obs_rss_overhead

    ledger_memory = {
        "vram_bytes": ledger_vram,
        "ram_bytes": ledger_ram,
        "unified_bytes": ledger_unified,
        "vram_peak_bytes": ledger_vram_peak,
        "ram_peak_bytes": ledger_ram_peak,
        "unified_peak_bytes": ledger_unified_peak,
        "vram_cap_bytes": vram_cap_bytes,
        "rss_cap_bytes": rss_cap_bytes,
        "vram_peak_mib": round(ledger_vram_peak / MIB, 2),
        "ram_peak_mib": round(ledger_ram_peak / MIB, 2),
        "unified_peak_mib": round(ledger_unified_peak / MIB, 2),
    }
    observed_memory = {
        "observed_vram_bytes": observed_vram,
        "observed_rss_bytes": observed_rss,
        "observed_vram_mib": round(observed_vram / MIB, 2),
        "observed_rss_mib": round(observed_rss / MIB, 2),
        "driver_and_process_overhead_bytes": obs_vram_overhead + obs_rss_overhead,
    }

    return PolicyRunResult(
        requested_policy=policy,
        effective_policy=effective_policy,
        hardware_profile=profile.name,
        workload=workload_name,
        tokens=num_tokens,
        total_accesses=total_accesses,
        mean_token_ms=mean_ms,
        p50_token_ms=p50_ms,
        p95_token_ms=p95_ms,
        tok_per_s=tok_per_s,
        vram_hits=vram_hits,
        ram_hits=ram_hits,
        nvme_hits=nvme_hits,
        unified_hits=unified_hits,
        vram_hit_rate=vram_hit_rate,
        admissions=admissions,
        evictions=evictions,
        prefetch_issued=prefetch_issued,
        prefetch_hits=prefetch_hits,
        pcie_bytes_moved=pcie_bytes_moved,
        nvme_bytes_moved=nvme_bytes_moved,
        transfer_overlap_ratio=overlap_ratio,
        reuse_distance_histogram=reuse_hist,
        fallback_to_static=fallback_to_static,
        fallback_reason=fallback_reason,
        ledger_memory=ledger_memory,
        observed_memory=observed_memory,
        cap_compliant=cap_compliant,
    )


def evaluate_ab_suite(
    profile_name: str,
    workload_name: str,
    trace: Sequence[TraceStep],
    num_layers: int,
    num_experts: int,
    policies: Sequence[str],
    expert_mb: float = 8.0,
    vram_budget_mb: Optional[float] = None,
    rss_budget_mb: Optional[float] = None,
    min_speedup: float = 1.03,
    max_p95_regression_pct: float = 2.0,
) -> Dict[str, Any]:
    """Run static baseline + candidate policies on matched trace and compute ADOPT/REJECT decisions."""
    if profile_name not in HARDWARE_PROFILES:
        raise ValueError(f"Unknown hardware profile '{profile_name}'")
    profile = HARDWARE_PROFILES[profile_name]

    # Always ensure `static` baseline is evaluated first
    ordered_policies: List[str] = ["static"]
    for p in policies:
        if p not in ordered_policies:
            ordered_policies.append(p)

    results: List[PolicyRunResult] = []
    for p in ordered_policies:
        res = simulate_policy(
            policy=p,
            profile=profile,
            trace=trace,
            workload_name=workload_name,
            num_layers=num_layers,
            num_experts=num_experts,
            expert_mb=expert_mb,
            vram_budget_mb=vram_budget_mb,
            rss_budget_mb=rss_budget_mb,
        )
        results.append(res)

    baseline = results[0]
    best_adopted: Optional[PolicyRunResult] = None

    for res in results[1:]:
        if baseline.mean_token_ms > 0.0:
            res.delta_latency_pct = ((res.mean_token_ms - baseline.mean_token_ms) / baseline.mean_token_ms) * 100.0
            res.speedup_vs_static = baseline.mean_token_ms / max(1e-9, res.mean_token_ms)
        if baseline.p95_token_ms > 0.0:
            res.p95_regression_pct = ((res.p95_token_ms - baseline.p95_token_ms) / baseline.p95_token_ms) * 100.0

        if not res.cap_compliant:
            res.decision = "REJECT"
            res.decision_reason = "Exceeded authoritative VRAM/RSS cap"
        elif res.fallback_to_static:
            res.decision = "REJECT"
            res.decision_reason = f"Safe fallback triggered ({res.fallback_reason})"
        elif res.p95_regression_pct > max_p95_regression_pct:
            res.decision = "REJECT"
            res.decision_reason = (
                f"p95 latency regressed by +{res.p95_regression_pct:.2f}% "
                f"(limit +{max_p95_regression_pct:.2f}%)"
            )
        elif res.speedup_vs_static >= min_speedup:
            res.decision = "ADOPT"
            res.decision_reason = (
                f"Meets gain gate: {res.speedup_vs_static:.3f}x speedup "
                f"(>={min_speedup:.2f}x), cap-compliant, p95 delta {res.p95_regression_pct:+.2f}%"
            )
            if best_adopted is None or res.speedup_vs_static > best_adopted.speedup_vs_static:
                best_adopted = res
        else:
            res.decision = "REJECT"
            res.decision_reason = (
                f"Insufficient speedup ({res.speedup_vs_static:.3f}x < {min_speedup:.2f}x); "
                "retain validated static default"
            )

    overall_recommendation = (
        {
            "action": "ADOPT",
            "policy": best_adopted.requested_policy,
            "speedup_vs_static": round(best_adopted.speedup_vs_static, 4),
            "reason": best_adopted.decision_reason,
        }
        if best_adopted is not None
        else {
            "action": "KEEP_STATIC",
            "policy": "static",
            "speedup_vs_static": 1.0,
            "reason": "No adaptive policy cleared speedup/tail-latency/safety gates; retain static default",
        }
    )

    return {
        "hardware_profile": {
            "name": profile.name,
            "arch": profile.arch,
            "vram_cap_mib": profile.vram_cap_mib,
            "rss_cap_mib": profile.rss_cap_mib,
            "max_threads": profile.max_threads,
            "unified_memory": profile.unified_memory,
        },
        "workload": workload_name,
        "gates": {
            "min_speedup": min_speedup,
            "max_p95_regression_pct": max_p95_regression_pct,
        },
        "overall_recommendation": overall_recommendation,
        "results": [r.to_dict() for r in results],
    }


def format_report_table(report: Dict[str, Any]) -> str:
    hp = report["hardware_profile"]
    rec = report["overall_recommendation"]
    lines = [
        f"=== Zako Residency A/B Benchmark [{hp['name']} / {hp['arch']}] workload={report['workload']} ===",
        f"Caps: VRAM={hp['vram_cap_mib']} MiB | RSS={hp['rss_cap_mib']} MiB | threads={hp['max_threads']} | unified={hp['unified_memory']}",
        f"{'Policy':<19} {'EffPolicy':<18} {'Mean(ms)':>9} {'p95(ms)':>9} {'tok/s':>8} {'Speedup':>8} {'HitRate':>8} {'PCIe(MiB)':>10} {'Decision':<9}",
        "-" * 106,
    ]
    for r in report["results"]:
        lat = r["latency"]
        pl = r["placement"]
        pcie_mib = pl["pcie_bytes_moved"] / MIB
        lines.append(
            f"{r['requested_policy']:<19} {r['effective_policy']:<18} "
            f"{lat['mean_token_ms']:>9.3f} {lat['p95_token_ms']:>9.3f} {lat['tok_per_s']:>8.1f} "
            f"{lat['speedup_vs_static']:>7.3f}x {pl['vram_hit_rate']*100:>7.1f}% "
            f"{pcie_mib:>10.1f} {r['decision']:<9}"
        )
    lines.append("-" * 106)
    lines.append(f"Recommendation: {rec['action']} -> {rec['policy']} ({rec['reason']})")
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Zako adaptive expert residency A/B benchmark")
    p.add_argument("--profile", choices=sorted(HARDWARE_PROFILES.keys()), default="rtx5070ti")
    p.add_argument("--workload", choices=list(VALID_WORKLOADS), default="phase_shift")
    p.add_argument("--trace", type=Path, default=None, help="Optional JSON/JSONL routing trace for replay")
    p.add_argument(
        "--policies",
        nargs="+",
        choices=list(VALID_POLICIES),
        default=["static", "adaptive_lru", "adaptive_lfu", "adaptive_prefetch"],
    )
    p.add_argument("--tokens", type=int, default=120)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--experts", type=int, default=64)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--expert-mb", type=float, default=8.0)
    p.add_argument("--vram-budget-mb", type=float, default=None)
    p.add_argument("--rss-budget-mb", type=float, default=None)
    p.add_argument("--min-speedup", type=float, default=1.03)
    p.add_argument("--max-p95-regression-pct", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--json-out", type=Path, default=None)
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.trace is not None:
        trace, num_layers, num_experts = load_trace_file(args.trace)
        workload_name = f"trace:{args.trace.name}"
    else:
        num_layers = args.layers
        num_experts = args.experts
        trace = generate_synthetic_trace(
            workload=args.workload,
            num_tokens=args.tokens,
            num_layers=num_layers,
            num_experts=num_experts,
            top_k=args.top_k,
            seed=args.seed,
        )
        workload_name = args.workload

    report = evaluate_ab_suite(
        profile_name=args.profile,
        workload_name=workload_name,
        trace=trace,
        num_layers=num_layers,
        num_experts=num_experts,
        policies=args.policies,
        expert_mb=args.expert_mb,
        vram_budget_mb=args.vram_budget_mb,
        rss_budget_mb=args.rss_budget_mb,
        min_speedup=args.min_speedup,
        max_p95_regression_pct=args.max_p95_regression_pct,
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if not args.quiet:
        print(format_report_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
