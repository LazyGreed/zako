"""Unit & A/B regression tests for scripts/bench_residency_ab.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import bench_residency_ab as ab  # noqa: E402


def test_authoritative_hardware_caps() -> None:
    assert ab.HARDWARE_PROFILES["rtx3050"].vram_cap_mib == 5050
    assert ab.HARDWARE_PROFILES["rtx3050"].rss_cap_mib == 10000
    assert ab.HARDWARE_PROFILES["rtx3050"].max_threads == 8
    assert not ab.HARDWARE_PROFILES["rtx3050"].unified_memory

    assert ab.HARDWARE_PROFILES["rtx5070ti"].vram_cap_mib == 11412
    assert ab.HARDWARE_PROFILES["rtx5070ti"].rss_cap_mib == 10000
    assert ab.HARDWARE_PROFILES["rtx5070ti"].max_threads == 12
    assert not ab.HARDWARE_PROFILES["rtx5070ti"].unified_memory

    assert ab.HARDWARE_PROFILES["gb10"].vram_cap_mib == 30720
    assert ab.HARDWARE_PROFILES["gb10"].rss_cap_mib == 30720
    assert ab.HARDWARE_PROFILES["gb10"].max_threads == 8
    assert ab.HARDWARE_PROFILES["gb10"].unified_memory


def test_phase_shift_adopts_adaptive_policy_under_tight_vram() -> None:
    trace = ab.generate_synthetic_trace(
        workload="phase_shift",
        num_tokens=90,
        num_layers=4,
        num_experts=48,
        top_k=4,
        seed=7,
    )
    # Tight VRAM budget (only ~8 experts/layer fit in VRAM) so static misses after shift
    report = ab.evaluate_ab_suite(
        profile_name="rtx5070ti",
        workload_name="phase_shift",
        trace=trace,
        num_layers=4,
        num_experts=48,
        policies=["static", "adaptive_lru", "adaptive_lfu", "adaptive_prefetch"],
        expert_mb=8.0,
        vram_budget_mb=320.0,
        rss_budget_mb=2048.0,
    )
    by_pol = {r["requested_policy"]: r for r in report["results"]}
    assert by_pol["static"]["decision"] == "BASELINE"
    assert by_pol["adaptive_lru"]["placement"]["vram_hit_rate"] > by_pol["static"]["placement"]["vram_hit_rate"]
    assert by_pol["adaptive_lru"]["decision"] == "ADOPT"
    assert report["overall_recommendation"]["action"] == "ADOPT"


def test_burst_long_context_triggers_safe_fallback_and_reject() -> None:
    trace = ab.generate_synthetic_trace(
        workload="burst_long_context",
        num_tokens=80,
        num_layers=4,
        num_experts=64,
        top_k=4,
        seed=99,
    )
    report = ab.evaluate_ab_suite(
        profile_name="rtx3050",
        workload_name="burst_long_context",
        trace=trace,
        num_layers=4,
        num_experts=64,
        policies=["static", "adaptive_lru", "adaptive_prefetch"],
        expert_mb=8.0,
        vram_budget_mb=256.0,
        rss_budget_mb=2048.0,
    )
    by_pol = {r["requested_policy"]: r for r in report["results"]}
    assert by_pol["adaptive_lru"]["safety"]["fallback_to_static"] is True
    assert by_pol["adaptive_lru"]["effective_policy"] == "static"
    assert by_pol["adaptive_lru"]["decision"] == "REJECT"
    assert by_pol["adaptive_lru"]["safety"]["cap_compliant"] is True
    assert report["overall_recommendation"]["action"] == "KEEP_STATIC"


def test_gb10_unified_pool_zero_pcie_staging() -> None:
    trace = ab.generate_synthetic_trace(
        workload="phase_shift",
        num_tokens=40,
        num_layers=4,
        num_experts=32,
        top_k=4,
        seed=13,
    )
    report = ab.evaluate_ab_suite(
        profile_name="gb10",
        workload_name="phase_shift",
        trace=trace,
        num_layers=4,
        num_experts=32,
        policies=["static", "gb10_unified_pool"],
        expert_mb=8.0,
    )
    gb10_res = [r for r in report["results"] if r["requested_policy"] == "gb10_unified_pool"][0]
    assert gb10_res["effective_policy"] == "gb10_unified_pool"
    assert gb10_res["placement"]["pcie_bytes_moved"] == 0
    assert gb10_res["placement"]["unified_hits"] == gb10_res["total_accesses"]
    assert gb10_res["safety"]["cap_compliant"] is True


def test_ledger_vs_observed_memory_strictly_separated() -> None:
    trace = ab.generate_synthetic_trace(
        workload="stationary_hot",
        num_tokens=30,
        num_layers=4,
        num_experts=32,
        top_k=4,
        seed=5,
    )
    res = ab.simulate_policy(
        policy="static",
        profile=ab.HARDWARE_PROFILES["rtx3050"],
        trace=trace,
        workload_name="stationary_hot",
        num_layers=4,
        num_experts=32,
        expert_mb=8.0,
        vram_budget_mb=5050.0,
        rss_budget_mb=10000.0,
    )
    assert res.cap_compliant is True
    assert res.ledger_memory["vram_peak_bytes"] <= 5050 * ab.MIB
    assert res.ledger_memory["ram_peak_bytes"] <= 10000 * ab.MIB
    assert res.observed_memory["observed_vram_bytes"] > res.ledger_memory["vram_bytes"]
    assert res.observed_memory["observed_rss_bytes"] > res.ledger_memory["ram_bytes"]
    assert sum(res.reuse_distance_histogram.values()) > 0


def test_trace_replay_jsonl_and_cli_json_out(tmp_path: Path) -> None:
    trace_file = tmp_path / "sample_trace.jsonl"
    out_json = tmp_path / "ab_out.json"
    rows = [
        {"token_idx": t, "layer": l, "experts": [(t + l) % 16, (t + l + 1) % 16]}
        for t in range(25)
        for l in range(4)
    ]
    trace_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    rc = ab.main(
        [
            "--profile",
            "rtx5070ti",
            "--trace",
            str(trace_file),
            "--vram-budget-mb",
            "256",
            "--expert-mb",
            "8",
            "--json-out",
            str(out_json),
            "--quiet",
        ]
    )
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["workload"] == "trace:sample_trace.jsonl"
    assert len(data["results"]) == 4
    assert data["overall_recommendation"]["policy"] in ab.VALID_POLICIES
