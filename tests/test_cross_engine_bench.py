#!/usr/bin/env python3
"""Unit & end-to-end dry-run tests for benchmarks/bench_cross_engine.py (Issue #2)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import bench_cross_engine as bce


# ---------------------------------------------------------------------------
# 1. Workload Corpus & Hash Determinism
# ---------------------------------------------------------------------------

def test_workload_corpus_contains_all_required_categories():
    corpus = bce.build_workload_corpus()

    expected_practical = {
        "novel_code",
        "code_edit",
        "tool_call",
        "reasoning",
        "long_needle",
        "bug_fix",
        "multi_tool_json",
        "sql",
    }
    actual_practical = {wid for wid, w in corpus.items() if w.category == "practical"}
    assert actual_practical == expected_practical
    for wid in expected_practical:
        assert corpus[wid].regime == "greedy"

    # Sampled coding (T > 0)
    assert "sampled_coding" in corpus
    assert corpus["sampled_coding"].category == "sampled"
    assert corpus["sampled_coding"].regime == "sampled"
    assert bce.SAMPLED_DECODING_PARAMS["temperature"] > 0.0

    # Repeated-turn trace (multi-turn for fresh vs cached prefill)
    assert "repeated_turn_trace" in corpus
    assert corpus["repeated_turn_trace"].category == "repeated_turn"
    assert corpus["repeated_turn_trace"].turns is not None
    assert len(corpus["repeated_turn_trace"].turns) == 2

    # Synthetic lookup strictly separated from practical
    assert "synthetic_lookup_ceiling" in corpus
    assert corpus["synthetic_lookup_ceiling"].category == "synthetic_lookup"
    assert "synthetic_lookup_ceiling" not in actual_practical


def test_workload_corpus_hash_is_deterministic_and_sensitive():
    h1 = bce.compute_workload_corpus_hash()
    h2 = bce.compute_workload_corpus_hash(bce.build_workload_corpus())
    assert len(h1) == 64
    assert h1 == h2

    # Mutating a single prompt must change the corpus SHA-256
    modified = dict(bce.build_workload_corpus())
    orig = modified["sql"]
    modified["sql"] = bce.WorkloadSpec(
        workload_id=orig.workload_id,
        category=orig.category,
        regime=orig.regime,
        prompt=orig.prompt + " EXTRA",
        max_new=orig.max_new,
        validator_id=orig.validator_id,
    )
    h3 = bce.compute_workload_corpus_hash(modified)
    assert h3 != h1


def test_all_workload_validators_pass_canonical_and_reject_invalid():
    corpus = bce.build_workload_corpus()
    for wid in corpus:
        good = bce.DRY_RUN_FIXTURE_OUTPUTS[wid]
        res_ok = bce.validate_workload_output(wid, good)
        assert res_ok["passed"] is True, f"Expected pass for {wid}, got {res_ok}"

        res_bad = bce.validate_workload_output(wid, "completely unrelated garbage output")
        assert res_bad["passed"] is False, f"Expected fail for {wid} on garbage output"

    # Alias compatibility with bench_p2_matrix.py (`sql_analytics` -> `sql`)
    assert bce.validate_workload_output("sql_analytics", bce.DRY_RUN_FIXTURE_OUTPUTS["sql"])["passed"] is True


# ---------------------------------------------------------------------------
# 2. Engine Auto-Detection & N/A Unsupported-Engine Reporting
# ---------------------------------------------------------------------------

def test_na_reporting_for_missing_and_incompatible_engines(tmp_path):
    # All 6 engines must be in SUPPORTED_ENGINES
    assert set(bce.SUPPORTED_ENGINES) == {"zako", "llama.cpp", "vllm", "tintero", "basalt", "strata"}

    # Missing binary override -> explicit status: "N/A" + na_reason
    det_missing = bce.detect_engine_availability(
        engine="tintero",
        repo_root=tmp_path,
        model_format="gguf",
        binary_override=str(tmp_path / "does_not_exist_bin"),
    )
    assert det_missing["available"] is False
    assert det_missing["status"] == "N/A"
    assert det_missing["na_reason"] == "engine_binary_override_not_found"

    # Present binary but incompatible format (llama.cpp cannot load q4iq)
    fake_llama = tmp_path / "llama-cli"
    fake_llama.write_text("#!/bin/sh\nexit 0\n")
    det_fmt = bce.detect_engine_availability(
        engine="llama.cpp",
        repo_root=tmp_path,
        model_format="q4iq",
        binary_override=str(fake_llama),
    )
    assert det_fmt["available"] is False
    assert det_fmt["status"] == "N/A"
    assert det_fmt["na_reason"] == "unsupported_model_format:q4iq"

    # Unsupported GPU arch for zako (compute cap < sm_80)
    fake_zako = tmp_path / "zako-core"
    fake_zako.write_text("#!/bin/sh\nexit 0\n")
    det_arch = bce.detect_engine_availability(
        engine="zako",
        repo_root=tmp_path,
        gpu_info={"compute_capability": "7.5"},
        model_format="q4iq",
        binary_override=str(fake_zako),
    )
    assert det_arch["available"] is False
    assert det_arch["status"] == "N/A"
    assert det_arch["na_reason"] == "unsupported_gpu_arch:sm_75"


# ---------------------------------------------------------------------------
# 3. Controlled vs Unmatched Separation & Ranking Guard
# ---------------------------------------------------------------------------

def test_controlled_vs_unmatched_classification_and_ranking():
    ref = {
        "quantization": "Q4_K_M",
        "weights_identity": "Qwen4-35B-A3B",
        "sha256_prefix": "abcdef1234567890",
        "budget_profile": "rtx3050-6gb",
    }

    matched = bce.classify_comparison(ref, dict(ref))
    assert matched["comparison_class"] == "controlled"
    assert matched["ranking_eligible"] is True
    assert matched["mismatch_reasons"] == []

    diff_quant = bce.classify_comparison(ref, {**ref, "quantization": "FP8"})
    assert diff_quant["comparison_class"] == "unmatched"
    assert diff_quant["ranking_eligible"] is False
    assert any("quantization_mismatch" in r for r in diff_quant["mismatch_reasons"])

    diff_budget = bce.classify_comparison(ref, {**ref, "budget_profile": "gb10-30gb"})
    assert diff_budget["comparison_class"] == "unmatched"
    assert diff_budget["ranking_eligible"] is False
    assert any("budget_mismatch" in r for r in diff_budget["mismatch_reasons"])

    # Verify build_benchmark_report never places unmatched runs in controlled_ranking
    contract = bce.HARDWARE_CONTRACTS["rtx3050-6gb"]
    corpus = bce.build_workload_corpus()
    prov = {"workload_corpus_sha256": bce.compute_workload_corpus_hash(corpus)}
    runs = [
        {
            "engine": "zako",
            "spec_mode": "hybrid",
            "serving_mode": "single_stream",
            "status": "ok",
            "comparison_class": "controlled",
            "ranking_eligible": True,
            "practical_aggregate": {
                "output_tps": {"p50": 32.0},
                "ttft_ms": {"p50": 140.0},
                "task_success_rate": 1.0,
                "budget_compliant": True,
            },
        },
        {
            "engine": "vllm",
            "spec_mode": "nospec",
            "serving_mode": "single_stream",
            "status": "ok",
            "comparison_class": "unmatched",
            "ranking_eligible": False,
            "practical_aggregate": {
                "output_tps": {"p50": 999.0},
                "ttft_ms": {"p50": 10.0},
                "task_success_rate": 1.0,
                "budget_compliant": False,
            },
        },
        bce.make_na_engine_record("strata", "engine_not_installed"),
    ]
    report = bce.build_benchmark_report(
        mode="all",
        provenance=prov,
        contract=contract,
        corpus=corpus,
        engine_detection={},
        engine_runs=runs,
        trials=3,
    )
    assert len(report["comparisons"]["controlled"]) == 1
    assert len(report["comparisons"]["unmatched"]) == 1
    assert len(report["comparisons"]["na_entries"]) == 1
    ranked_engines = [x["engine"] for x in report["comparisons"]["controlled_ranking"]]
    assert ranked_engines == ["zako"]


# ---------------------------------------------------------------------------
# 4. Dispersion Stats (p50, p95, mean, std, IQR) & Paired CI / Wilcoxon
# ---------------------------------------------------------------------------

def test_dispersion_stats_and_paired_ci_wilcoxon():
    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    stats = bce.compute_dispersion_stats(vals)
    assert stats["n"] == 5
    assert stats["mean"] == pytest.approx(30.0)
    assert stats["p50"] == pytest.approx(30.0)
    assert stats["p95"] == pytest.approx(48.0)
    assert stats["iqr"] == pytest.approx(20.0)
    assert stats["std"] > 0.0

    # Paired bootstrap CI + Wilcoxon exact (n <= 16)
    base = [25.0, 26.0, 24.5, 25.5, 26.2, 24.8, 25.1, 25.9]
    hyb = [35.0, 36.5, 34.0, 35.8, 37.0, 34.5, 35.2, 36.1]
    boot = bce.paired_bootstrap_ci(base, hyb, n_resamples=1000, seed=42)
    assert boot["n_pairs"] == 8
    assert boot["mean_diff"] > 9.0
    assert boot["diff_ci_low"] > 8.0
    assert boot["diff_ci_low"] <= boot["mean_diff"] <= boot["diff_ci_high"]
    assert boot["speedup_ratio"] > 1.35
    assert boot["ratio_ci_low"] <= boot["speedup_ratio"] <= boot["ratio_ci_high"]

    wilc = bce.wilcoxon_signed_rank(base, hyb)
    assert wilc["method"] == "exact"
    assert wilc["n_nonzero"] == 8
    assert wilc["w_stat"] == 0.0
    assert wilc["p_value"] < 0.01

    # Larger sample triggers normal approximation (n > 16)
    wilc_big = bce.wilcoxon_signed_rank([20.0] * 20, [25.0 + i * 0.1 for i in range(20)])
    assert wilc_big["method"] == "normal_approx"
    assert wilc_big["p_value"] < 0.001


# ---------------------------------------------------------------------------
# 5. Hardware Budget Compliance Checks (engine_contracts.hpp caps)
# ---------------------------------------------------------------------------

def test_budget_compliance_all_three_hardware_profiles():
    # sm_86 RTX 3050 6GB: VRAM <= 5050, RAM <= 10000
    c86 = bce.resolve_hardware_contract("rtx3050-6gb")
    assert c86.max_vram_cap_mib == 5050.0
    assert c86.max_ram_cap_mib == 10000.0
    assert bce.check_budget_compliance(4900.0, 8500.0, c86)["budget_compliant"] is True
    fail_vram = bce.check_budget_compliance(5200.0, 8500.0, c86)
    assert fail_vram["budget_compliant"] is False
    assert any("vram_cap_exceeded" in v for v in fail_vram["violations"])

    # sm_120a RTX 5070 Ti 16GB: VRAM <= 11412 (70% of 16303), RAM <= 10000
    c120 = bce.resolve_hardware_contract("rtx5070ti-16gb")
    assert c120.max_vram_cap_mib == 11412.0
    assert bce.check_budget_compliance(11000.0, 9500.0, c120, vram_total_mib=16303.0)["budget_compliant"] is True
    fail_ram = bce.check_budget_compliance(11000.0, 10500.0, c120, vram_total_mib=16303.0)
    assert fail_ram["budget_compliant"] is False
    assert any("ram_cap_exceeded" in v for v in fail_ram["violations"])

    # sm_121a GB10 30GB unified memory: combined <= 30720
    c121 = bce.resolve_hardware_contract("gb10-30gb")
    assert c121.unified_memory is True
    assert c121.max_vram_cap_mib == 30720.0
    assert bce.check_budget_compliance(28000.0, 29000.0, c121)["budget_compliant"] is True
    fail_uni = bce.check_budget_compliance(31000.0, 28000.0, c121)
    assert fail_uni["budget_compliant"] is False
    assert any("unified_memory_exceeded" in v for v in fail_uni["violations"])

    # Fail-closed on missing telemetry
    fail_missing = bce.check_budget_compliance(None, None, c86, require_telemetry=True)
    assert fail_missing["budget_compliant"] is False


# ---------------------------------------------------------------------------
# 6. End-to-End --mode dry-run CLI Execution
# ---------------------------------------------------------------------------

def test_cli_dry_run_end_to_end_json_output(tmp_path):
    out_json = tmp_path / "results_cross_engine_sm86.json"
    cmd = [
        sys.executable,
        str(BENCH_DIR / "bench_cross_engine.py"),
        "--mode",
        "dry-run",
        "--profile",
        "rtx3050-6gb",
        "--trials",
        "3",
        "--include-concurrent",
        "--output",
        str(out_json),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert out_json.exists()

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["schema_version"] == bce.SCHEMA_VERSION
    assert data["execution_mode"] == "dry-run"
    assert data["trials"] == 3

    # Provenance & corpus hash
    prov = data["provenance"]
    assert len(prov["workload_corpus_sha256"]) == 64
    assert prov["resource_caps"]["profile"] == "rtx3050-6gb"
    assert prov["resource_caps"]["max_vram_cap_mib"] == 5050.0
    assert "git" in prov and "gpu" in prov and "cpu" in prov and "model" in prov

    # All 6 engines detected/represented; external engines explicitly N/A with na_reason
    assert set(data["engine_detection"].keys()) == set(bce.SUPPORTED_ENGINES)
    na_engines = {e["engine"]: e for e in data["comparisons"]["na_entries"]}
    for ext in ("llama.cpp", "vllm", "tintero", "basalt", "strata"):
        assert ext in na_engines
        assert na_engines[ext]["status"] == "N/A"
        assert na_engines[ext]["na_reason"]

    # Zako ran all 4 speculative modes + concurrent serving
    controlled = data["comparisons"]["controlled"]
    zako_single_modes = {r["spec_mode"] for r in controlled if r["engine"] == "zako" and r["serving_mode"] == "single_stream"}
    assert zako_single_modes == {"nospec", "lookup", "dflash2", "hybrid"}
    assert data["serving_modes"]["concurrent_count"] == 1

    # Practical vs synthetic separation & full metrics present
    hyb_run = next(r for r in controlled if r["engine"] == "zako" and r["spec_mode"] == "hybrid" and r["serving_mode"] == "single_stream")
    assert hyb_run["practical_aggregate"]["trials"] == 8 * 3
    assert hyb_run["practical_aggregate"]["task_success_rate"] == 1.0
    assert hyb_run["practical_aggregate"]["budget_compliant"] is True
    assert hyb_run["practical_aggregate"]["error_count"] == 0
    assert hyb_run["synthetic_lookup_aggregate"]["trials"] == 1 * 3
    assert hyb_run["repeated_turn_aggregate"]["cached_prefill_tps"]["p50"] is not None
    assert len(hyb_run["commands"]) >= 1
    assert len(hyb_run["trial_receipts"]) == len(bce.build_workload_corpus()) * 3

    # Paired NOSPEC vs HYBRID statistical uncertainty
    nvh = data["speculative_analysis"]["nospec_vs_hybrid"]
    assert nvh["status"] == "ok"
    assert nvh["n_pairs"] > 0
    assert nvh["metrics"]["output_tps"]["bootstrap"]["speedup_ratio"] > 1.2
    assert nvh["metrics"]["output_tps"]["wilcoxon"]["p_value"] < 0.01


def test_vram_telemetry_separation_and_gb10_na_handling(monkeypatch):
    """Verify per-process VRAM vs whole-GPU observed_gpu_vram_mib separation and GB10 [N/A] fallback."""
    # FTC WSL2 RTX 5070 Ti: whole-GPU 13,120 MiB vs Zako PID 10,980 MiB
    def _fake_run_wsl2(cmd, **kw):
        if "--query-gpu=memory.used" in cmd:
            return "13120"
        if "--query-compute-apps=pid,used_memory" in cmd:
            return "31337, 10980\n40000, 2140"
        return None

    monkeypatch.setattr(bce, "_run_cmd_text", _fake_run_wsl2)
    zako_vram, obs_gpu, src = bce.collect_vram_telemetry(pid=31337, unified_memory=False)
    assert zako_vram == 10980.0
    assert obs_gpu == 13120.0
    assert src == "process_compute_apps"

    c120 = bce.resolve_hardware_contract("rtx5070ti-16gb")
    res_120 = bce.check_budget_compliance(
        peak_vram_mib=zako_vram,
        peak_host_rss_mib=5600.0,
        contract=c120,
        vram_total_mib=16303.0,
        observed_gpu_vram_mib=obs_gpu,
    )
    assert res_120["budget_compliant"] is True
    assert res_120["observed_gpu_vram_mib"] == 13120.0

    # GB10 unified memory: nvidia-smi prints [N/A] -> falls back to unified_rss_ledger without failing
    def _fake_run_gb10(cmd, **kw):
        if "--query-gpu=memory.used" in cmd:
            return "[N/A]"
        if "--query-compute-apps=pid,used_memory" in cmd:
            return ""
        return None

    monkeypatch.setattr(bce, "_run_cmd_text", _fake_run_gb10)
    z_gb10, obs_gb10, src_gb10 = bce.collect_vram_telemetry(pid=31337, unified_memory=True)
    assert z_gb10 is None
    assert obs_gb10 is None
    assert src_gb10 == "unified_rss_ledger"

    c121 = bce.resolve_hardware_contract("gb10-30gb")
    res_121 = bce.check_budget_compliance(
        peak_vram_mib=None,
        peak_host_rss_mib=26500.0,
        contract=c121,
        require_telemetry=True,
    )
    assert res_121["budget_compliant"] is True
