#!/usr/bin/env python3
"""Unit tests for Issue #8 energy and thermal efficiency benchmark harness."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import bench_energy_thermal as bet  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Trapezoidal Energy Integration (J = ∫ P dt)
# ---------------------------------------------------------------------------


def test_trapezoidal_constant_power():
    samples = [
        bet.TelemetrySample(timestamp_s=0.0, gpu_power_w=50.0, measurement_scope="gpu_only"),
        bet.TelemetrySample(timestamp_s=1.0, gpu_power_w=50.0, measurement_scope="gpu_only"),
        bet.TelemetrySample(timestamp_s=2.5, gpu_power_w=50.0, measurement_scope="gpu_only"),
    ]
    assert bet.integrate_energy_j(samples) == pytest.approx(125.0, rel=1e-9)


def test_trapezoidal_linear_ramp_and_nonuniform_dt():
    # P(t) = 20 + 10*t over [0, 4]: exact integral = 20*4 + 0.5*10*16 = 160 J
    ts = [0.0, 0.3, 1.1, 2.7, 4.0]
    samples = [
        bet.TelemetrySample(timestamp_s=t, gpu_power_w=20.0 + 10.0 * t, measurement_scope="gpu_only")
        for t in ts
    ]
    assert bet.integrate_energy_j(samples) == pytest.approx(160.0, rel=1e-9)


def test_trapezoidal_subinterval_boundary_interpolation_conserves_energy():
    # Split at a timestamp that does NOT coincide with any sample timestamp
    samples = [
        bet.TelemetrySample(timestamp_s=0.0, gpu_power_w=40.0, measurement_scope="gpu_only"),
        bet.TelemetrySample(timestamp_s=1.0, gpu_power_w=100.0, measurement_scope="gpu_only"),
        bet.TelemetrySample(timestamp_s=2.0, gpu_power_w=60.0, measurement_scope="gpu_only"),
    ]
    total = bet.integrate_energy_j(samples, 0.25, 1.75)
    part1 = bet.integrate_energy_j(samples, 0.25, 1.15)
    part2 = bet.integrate_energy_j(samples, 1.15, 1.75)
    assert part1 + part2 == pytest.approx(total, rel=1e-9)


# ---------------------------------------------------------------------------
# 2. Idle Baseline Computation & Subtraction
# ---------------------------------------------------------------------------


def test_idle_baseline_computation_and_subtraction():
    idle_samples = [
        bet.TelemetrySample(
            timestamp_s=0.0 + 0.1 * i,
            gpu_power_w=10.0 + (0.5 if i % 2 else -0.5),
            gpu_temp_c=40.0,
            sm_clock_mhz=300.0,
            measurement_scope="gpu_only",
        )
        for i in range(10)
    ]
    baseline = bet.compute_idle_baseline(idle_samples)
    assert baseline.measurement_scope == "gpu_only"
    assert baseline.sample_count == 10
    assert baseline.mean_power_w == pytest.approx(10.0, abs=1e-4)
    assert baseline.mean_gpu_temp_c == pytest.approx(40.0, abs=1e-2)

    # Gross 250 J over 5 s at 10 W idle => net 200 J
    net_clamped, net_raw = bet.subtract_idle_baseline(250.0, duration_s=5.0, idle_power_w=baseline.mean_power_w)
    assert net_clamped == pytest.approx(200.0, rel=1e-9)
    assert net_raw == pytest.approx(200.0, rel=1e-9)

    # Clamps to 0.0 when gross < idle * duration, while preserving signed raw value
    net_clamped_low, net_raw_low = bet.subtract_idle_baseline(40.0, duration_s=5.0, idle_power_w=10.0)
    assert net_clamped_low == 0.0
    assert net_raw_low == pytest.approx(-10.0, rel=1e-9)


# ---------------------------------------------------------------------------
# 3. Prefill vs Decode Energy Split at TTFT Boundary
# ---------------------------------------------------------------------------


def test_prefill_decode_energy_split_math():
    # Prefill: [0.0, 0.5] at 100 W -> 50 J gross, idle 10 W -> 45 J net; 200 input tokens
    # Decode:  [0.5, 2.5] at 60 W  -> 120 J gross, idle 10 W -> 100 J net; 100 output tokens
    samples = [
        bet.TelemetrySample(timestamp_s=0.0, gpu_power_w=100.0, measurement_scope="gpu_only"),
        bet.TelemetrySample(timestamp_s=0.499999, gpu_power_w=100.0, measurement_scope="gpu_only"),
        bet.TelemetrySample(timestamp_s=0.500001, gpu_power_w=60.0, measurement_scope="gpu_only"),
        bet.TelemetrySample(timestamp_s=2.5, gpu_power_w=60.0, measurement_scope="gpu_only"),
    ]
    split = bet.split_prefill_decode_energy(
        samples=samples,
        t_start_s=0.0,
        t_first_token_s=0.5,
        t_end_s=2.5,
        input_tokens=200,
        output_tokens=100,
        idle_power_w=10.0,
    )
    assert split.prefill_duration_s == pytest.approx(0.5, abs=1e-5)
    assert split.decode_duration_s == pytest.approx(2.0, abs=1e-5)
    assert split.prefill_gross_j == pytest.approx(50.0, abs=1e-3)
    assert split.prefill_net_j == pytest.approx(45.0, abs=1e-3)
    assert split.prefill_gross_j_per_input_tok == pytest.approx(0.25, abs=1e-4)
    assert split.prefill_net_j_per_input_tok == pytest.approx(0.225, abs=1e-4)

    assert split.decode_gross_j == pytest.approx(120.0, abs=1e-3)
    assert split.decode_net_j == pytest.approx(100.0, abs=1e-3)
    assert split.decode_gross_j_per_output_tok == pytest.approx(1.20, abs=1e-4)
    assert split.decode_net_j_per_output_tok == pytest.approx(1.00, abs=1e-4)

    # Energy conservation: prefill + decode == total
    assert split.prefill_gross_j + split.decode_gross_j == pytest.approx(split.total_gross_j, abs=1e-4)
    assert split.decode_tok_per_s == pytest.approx(50.0, abs=1e-2)
    assert split.prefill_tok_per_s == pytest.approx(400.0, abs=1e-2)


# ---------------------------------------------------------------------------
# 4. Thermal Stabilization & Throttling Detector
# ---------------------------------------------------------------------------


def test_thermal_stabilization_pass_and_fail():
    steady = [
        bet.TelemetrySample(timestamp_s=0.0, gpu_temp_c=45.0),
        bet.TelemetrySample(timestamp_s=1.0, gpu_temp_c=45.5),
    ]
    res_ok = bet.check_thermal_stabilization(steady, max_start_temp_c=60.0, max_temp_drift_c=2.0)
    assert res_ok.stabilized is True

    too_hot = [
        bet.TelemetrySample(timestamp_s=0.0, gpu_temp_c=68.0),
        bet.TelemetrySample(timestamp_s=1.0, gpu_temp_c=68.5),
    ]
    res_hot = bet.check_thermal_stabilization(too_hot, max_start_temp_c=60.0, max_temp_drift_c=2.0)
    assert res_hot.stabilized is False
    assert "exceeds_max_start" in res_hot.reason

    drifting = [
        bet.TelemetrySample(timestamp_s=0.0, gpu_temp_c=42.0),
        bet.TelemetrySample(timestamp_s=1.0, gpu_temp_c=48.0),
    ]
    res_drift = bet.check_thermal_stabilization(drifting, max_start_temp_c=60.0, max_temp_drift_c=2.0)
    assert res_drift.stabilized is False
    assert "drift" in res_drift.reason


def test_thermal_throttling_detector():
    # Clean run: below temp ceiling, steady clocks, no flags
    clean = [
        bet.TelemetrySample(timestamp_s=0.0, gpu_temp_c=64.0, sm_clock_mhz=1500.0),
        bet.TelemetrySample(timestamp_s=0.5, gpu_temp_c=68.0, sm_clock_mhz=1485.0),
        bet.TelemetrySample(timestamp_s=1.0, gpu_temp_c=71.0, sm_clock_mhz=1470.0),
    ]
    rep_clean = bet.detect_thermal_throttling(clean, temp_threshold_c=82.0, clock_drop_pct_threshold=10.0)
    assert rep_clean.throttled is False
    assert rep_clean.reasons == []

    # Temp breach
    overheated = [
        bet.TelemetrySample(timestamp_s=0.0, gpu_temp_c=75.0, sm_clock_mhz=1500.0),
        bet.TelemetrySample(timestamp_s=0.5, gpu_temp_c=84.0, sm_clock_mhz=1490.0),
    ]
    rep_temp = bet.detect_thermal_throttling(overheated, temp_threshold_c=82.0, clock_drop_pct_threshold=10.0)
    assert rep_temp.throttled is True
    assert any("temp_exceeded_threshold" in r for r in rep_temp.reasons)

    # SM clock droop > 10%
    droop = [
        bet.TelemetrySample(timestamp_s=0.0, gpu_temp_c=72.0, sm_clock_mhz=2000.0),
        bet.TelemetrySample(timestamp_s=0.5, gpu_temp_c=78.0, sm_clock_mhz=1600.0),
    ]
    rep_clk = bet.detect_thermal_throttling(droop, temp_threshold_c=85.0, clock_drop_pct_threshold=10.0)
    assert rep_clk.throttled is True
    assert rep_clk.clock_drop_pct == pytest.approx(20.0, abs=1e-2)
    assert any("sm_clock_drop" in r for r in rep_clk.reasons)

    # Hardware/software thermal throttle flag
    flagged = [
        bet.TelemetrySample(
            timestamp_s=0.0,
            gpu_temp_c=76.0,
            sm_clock_mhz=1500.0,
            throttle_reasons=["sw_thermal_slowdown"],
        ),
    ]
    rep_flag = bet.detect_thermal_throttling(flagged, temp_threshold_c=85.0, clock_drop_pct_threshold=10.0)
    assert rep_flag.throttled is True
    assert rep_flag.throttle_flag_samples == 1
    assert any("hardware_throttle_flags" in r for r in rep_flag.reasons)


# ---------------------------------------------------------------------------
# 5. Measurement Scope Guard (gpu_only vs gpu_plus_rapl vs whole_system)
# ---------------------------------------------------------------------------


def test_measurement_scope_guard_blocks_false_whole_system_claims():
    gpu_only_meta = bet.build_scope_metadata("gpu_only", interval_ms=50.0, gpu_backend="nvml")
    assert gpu_only_meta["claims_whole_system_energy"] is False
    bet.validate_measurement_scope({"scope_metadata": gpu_only_meta})

    # Must reject claiming whole-system energy from gpu_only
    with pytest.raises(bet.ScopeViolationError):
        bet.validate_measurement_scope("gpu_only", claims_whole_system=True)

    # Must reject claiming whole-system energy from gpu_plus_rapl
    with pytest.raises(bet.ScopeViolationError):
        bet.validate_measurement_scope("gpu_plus_rapl", claims_whole_system=True)

    # Must reject embedding a whole_system_energy_j field under gpu_only
    with pytest.raises(bet.ScopeViolationError):
        bet.validate_measurement_scope(
            {"scope_metadata": gpu_only_meta, "whole_system_energy_j": 123.4}
        )

    # Whole-system scope is allowed to claim whole-system energy
    ws_meta = bet.build_scope_metadata(
        "whole_system", interval_ms=50.0, gpu_backend="nvml", system_sensor="rapl:psys"
    )
    assert ws_meta["claims_whole_system_energy"] is True
    bet.validate_measurement_scope({"scope_metadata": ws_meta, "whole_system_energy_j": 123.4})


def test_total_power_never_double_counts_whole_system_and_gpu():
    s_ws = bet.TelemetrySample(
        timestamp_s=0.0,
        gpu_power_w=45.0,
        rapl_power_w=20.0,
        system_power_w=85.0,
        measurement_scope="whole_system",
    )
    assert s_ws.total_power_w == pytest.approx(85.0)

    s_gpu_rapl = bet.TelemetrySample(
        timestamp_s=0.0,
        gpu_power_w=45.0,
        rapl_power_w=20.0,
        measurement_scope="gpu_plus_rapl",
    )
    assert s_gpu_rapl.total_power_w == pytest.approx(65.0)

    s_gpu = bet.TelemetrySample(
        timestamp_s=0.0,
        gpu_power_w=45.0,
        rapl_power_w=20.0,
        measurement_scope="gpu_only",
    )
    assert s_gpu.total_power_w == pytest.approx(45.0)


# ---------------------------------------------------------------------------
# 6. Background TelemetrySampler Thread
# ---------------------------------------------------------------------------


def test_telemetry_sampler_background_thread():
    counter = {"n": 0}

    def fake_reader(ts: float) -> bet.TelemetrySample:
        counter["n"] += 1
        return bet.TelemetrySample(
            timestamp_s=ts,
            gpu_power_w=35.0,
            gpu_temp_c=52.0,
            sm_clock_mhz=1450.0,
            mem_clock_mhz=6001.0,
            pstate="P0",
            measurement_scope="gpu_only",
        )

    sampler = bet.TelemetrySampler(interval_ms=20.0, reader_fn=fake_reader)
    sampler.start()
    time.sleep(0.11)
    samples = sampler.stop()
    assert len(samples) >= 3
    assert sampler.inferred_scope(samples) == "gpu_only"
    assert bet.integrate_energy_j(samples) > 0.0


# ---------------------------------------------------------------------------
# 7. Pareto Frontier Solver & Policy Recommendations
# ---------------------------------------------------------------------------


def test_pareto_frontier_solver_and_recommendations():
    points = [
        # Dominated by HYBRID (higher J/tok, lower tok/s, same accuracy)
        bet.PolicyPoint("NOSPEC", joules_per_output_token=2.0, output_tok_per_s=25.0, task_success_rate=1.0),
        # Pareto-efficient: faster and more energy-efficient than NOSPEC
        bet.PolicyPoint("HYBRID", joules_per_output_token=1.3, output_tok_per_s=42.0, task_success_rate=1.0),
        # Pareto-efficient trade-off: even lower J/tok, slower tok/s, same accuracy
        bet.PolicyPoint("LOW_POWER", joules_per_output_token=1.0, output_tok_per_s=30.0, task_success_rate=1.0),
        # Dominated by HYBRID on all 3 objectives
        bet.PolicyPoint("BAD_SPEC", joules_per_output_token=1.8, output_tok_per_s=35.0, task_success_rate=0.80),
    ]
    frontier = bet.compute_pareto_frontier(points)
    by_name = {r["policy"]: r for r in frontier}

    assert by_name["HYBRID"]["pareto_efficient"] is True
    assert by_name["LOW_POWER"]["pareto_efficient"] is True
    assert by_name["NOSPEC"]["pareto_efficient"] is False
    assert "HYBRID" in by_name["NOSPEC"]["dominated_by"]
    assert by_name["BAD_SPEC"]["pareto_efficient"] is False
    assert "HYBRID" in by_name["BAD_SPEC"]["dominated_by"]

    recs = bet.recommend_default_policies(frontier, min_success_rate=0.90)
    assert recs["best_energy_efficiency"] == "LOW_POWER"
    assert recs["best_throughput"] == "HYBRID"
    assert recs["recommended_default"] == "HYBRID"


# ---------------------------------------------------------------------------
# 8. --dry-run CLI JSON Output Across Profiles
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("profile", ["sm86", "sm120", "sm121"])
def test_dry_run_cli_json_output(tmp_path: Path, profile: str):
    out_file = tmp_path / f"energy_{profile}.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "bench_energy_thermal.py"),
            "--dry-run",
            "--profile",
            profile,
            "--policies",
            "NOSPEC,HYBRID",
            "--output",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    assert out_file.is_file()

    report = json.loads(out_file.read_text(encoding="utf-8"))
    assert report["mode"] == "dry_run"
    assert report["profile"]["name"] == profile
    assert report["units"]["energy_per_token"] == "J/tok"
    assert report["units"]["power"] == "W"
    assert report["units"]["temperature"] == "°C"
    assert report["units"]["clock"] == "MHz"
    assert report["units"]["throughput"] == "tok/s"

    # Scope guard passes and explicitly documents scope & limits
    bet.validate_measurement_scope(report)
    assert report["scope_metadata"]["measurement_scope"] == "gpu_plus_rapl"
    assert report["scope_metadata"]["claims_whole_system_energy"] is False
    assert "measurement_limits" in report["scope_metadata"]

    # Idle baseline present
    assert report["idle_baseline"]["mean_power_w"] > 0.0

    # Matched NOSPEC vs HYBRID comparison with prefill/decode split
    policies_seen = [p["policy"] for p in report["policy_comparisons"]]
    assert policies_seen == ["NOSPEC", "HYBRID"]
    for p in report["policy_comparisons"]:
        agg = p["aggregate"]
        assert agg["mean_decode_gross_j_per_output_tok"] > agg["mean_decode_net_j_per_output_tok"] > 0.0
        assert agg["mean_prefill_gross_j_per_input_tok"] > agg["mean_prefill_net_j_per_input_tok"] > 0.0
        assert len(p["workloads"]) == len(bet.DEFAULT_WORKLOADS)
        for w in p["workloads"]:
            split = w["energy_phase_split"]
            assert split["prefill_gross_j"] + split["decode_gross_j"] == pytest.approx(
                split["total_gross_j"], abs=1e-4
            )

    # Pareto frontier & recommendation populated
    assert len(report["pareto_frontier"]) == 2
    assert report["recommendations"]["recommended_default"] in ("NOSPEC", "HYBRID")
