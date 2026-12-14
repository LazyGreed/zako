#!/usr/bin/env python3
"""Unit and integration tests for scripts/verify_equivalence_gates.py (GitHub Issue #3)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import random
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import verify_equivalence_gates as veg  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Statistical Equivalence: TOST, TVD, Chi2/G-test, Cramér's V, Power
# ---------------------------------------------------------------------------

def _draw_categorical_seqs(
    weights: list[float],
    n_draws: int,
    seq_len: int,
    seed: int,
) -> list[list[int]]:
    rng = random.Random(seed)
    vocab = [100 + i for i in range(len(weights))]
    seqs: list[list[int]] = []
    for _ in range(n_draws):
        seq: list[int] = []
        for _ in range(seq_len):
            u = rng.random()
            cum = 0.0
            chosen = vocab[-1]
            for v, w in zip(vocab, weights):
                cum += w
                if u <= cum:
                    chosen = v
                    break
            seq.append(chosen)
        seqs.append(seq)
    return seqs


def test_statistical_equivalence_passes_for_same_distribution():
    weights = [0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04]
    ref = _draw_categorical_seqs(weights, n_draws=120, seq_len=16, seed=1001)
    cand = _draw_categorical_seqs(weights, n_draws=120, seq_len=16, seed=2002)
    cfg = veg.StatisticalEquivalenceConfig(
        delta_tvd=0.10,
        delta_entropy=0.25,
        max_cramers_v=0.12,
        alpha=0.05,
        min_power=0.80,
        min_draws=32,
        n_boot=200,
    )
    res = veg.evaluate_statistical_equivalence_pair(ref, cand, config=cfg)
    assert res["status"] == "EQUIVALENT", res["reasons"]
    assert res["equivalent"] is True
    assert res["tvd_pool"] <= cfg.delta_tvd
    assert res["tvd_power"]["achieved_power"] >= cfg.min_power
    assert res["tost_entropy"]["equivalent"] is True
    assert res["chi2_g_pool"]["cramers_v"] <= cfg.max_cramers_v
    assert res["diversity"]["ok"] is True


def test_statistical_equivalence_rejects_shifted_distribution():
    ref_w = [0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04]
    # Biased speculative rejection sampling shifts mass heavily onto token 0
    bad_w = [0.60, 0.10, 0.08, 0.07, 0.05, 0.04, 0.03, 0.03]
    ref = _draw_categorical_seqs(ref_w, n_draws=100, seq_len=16, seed=3001)
    cand = _draw_categorical_seqs(bad_w, n_draws=100, seq_len=16, seed=3002)
    cfg = veg.StatisticalEquivalenceConfig(delta_tvd=0.08, n_boot=200)
    res = veg.evaluate_statistical_equivalence_pair(ref, cand, config=cfg)
    assert res["status"] == "NOT_EQUIVALENT"
    assert res["equivalent"] is False
    assert res["tvd_pool"] > cfg.delta_tvd
    assert res["chi2_g_pool"]["p_chi2"] < 0.01
    assert res["chi2_g_pool"]["p_g"] < 0.01
    assert res["chi2_g_pool"]["cramers_v"] > cfg.max_cramers_v


def test_statistical_equivalence_flags_insufficient_power_never_false_equiv():
    """A small sample with non-significant p-value MUST be flagged INSUFFICIENT_POWER."""
    weights = [0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04]
    ref = _draw_categorical_seqs(weights, n_draws=8, seq_len=4, seed=4001)
    cand = _draw_categorical_seqs(weights, n_draws=8, seq_len=4, seed=4002)
    cfg = veg.StatisticalEquivalenceConfig(
        delta_tvd=0.05,
        delta_entropy=0.20,
        alpha=0.05,
        min_power=0.80,
        min_draws=32,
        n_boot=100,
    )
    res = veg.evaluate_statistical_equivalence_pair(ref, cand, config=cfg)
    assert res["equivalent"] is False
    assert res["status"] in ("INSUFFICIENT_POWER", "NOT_EQUIVALENT")
    assert res["tvd_power"]["achieved_power"] < cfg.min_power
    assert any("INSUFFICIENT_POWER" in r for r in res["reasons"])


def test_tost_two_sample_equivalent_divergent_and_underpowered():
    rng = random.Random(77)
    a = [2.5 + rng.gauss(0.0, 0.15) for _ in range(120)]
    b_eq = [2.5 + rng.gauss(0.0, 0.15) for _ in range(120)]
    b_shift = [2.95 + rng.gauss(0.0, 0.15) for _ in range(120)]

    r_eq = veg.tost_two_sample(a, b_eq, delta=0.15, alpha=0.05, min_power=0.80)
    assert r_eq["status"] == "EQUIVALENT"
    assert r_eq["equivalent"] is True
    assert r_eq["p_tost"] < 0.05
    assert r_eq["ci90"][0] >= -0.15 and r_eq["ci90"][1] <= 0.15

    r_bad = veg.tost_two_sample(a, b_shift, delta=0.15, alpha=0.05, min_power=0.80)
    assert r_bad["status"] == "NOT_EQUIVALENT"
    assert r_bad["equivalent"] is False

    # Tiny noisy sample -> underpowered even if sample means happen to be close
    a_small = [2.0, 3.0, 2.5, 1.5, 3.5]
    b_small = [2.1, 2.9, 2.4, 1.6, 3.4]
    r_low = veg.tost_two_sample(a_small, b_small, delta=0.20, alpha=0.05, min_power=0.80)
    assert r_low["status"] == "INSUFFICIENT_POWER"
    assert r_low["equivalent"] is False
    assert r_low["achieved_power"] < 0.80


def test_statistical_equivalence_detects_greedy_collapse():
    weights = [0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04]
    ref = _draw_categorical_seqs(weights, n_draws=64, seq_len=12, seed=5001)
    # Candidate silently collapsed to greedy (identical sequence on every draw)
    cand = [[100] * 12 for _ in range(64)]
    res = veg.evaluate_statistical_equivalence_pair(
        ref, cand, config=veg.StatisticalEquivalenceConfig(n_boot=100)
    )
    assert res["status"] == "NOT_EQUIVALENT"
    assert res["diversity"]["ok"] is False


# ---------------------------------------------------------------------------
# 2. Deterministic Greedy Parity (0-DIFF), Corpus Hash & Scoped Exceptions
# ---------------------------------------------------------------------------

def test_corpus_pinned_sha256_and_required_categories():
    corpus = veg.build_deterministic_corpus()
    integrity = veg.verify_corpus_integrity(corpus)
    assert integrity["verified"] is True
    assert integrity["actual_sha256"] == veg.PINNED_CORPUS_SHA256

    categories = {c["category"] for c in corpus}
    for req in ("short_prompt", "code", "tool_call_json", "multi_turn_prefix_reuse", "chunk_boundary", "long_context_boundary"):
        assert req in categories

    # Verify exact prefill chunk boundary lengths (127, 128, 129)
    by_id = {c["id"]: c for c in corpus}
    assert len(by_id["chunk_boundary_minus_1"]["prompt_ids"]) == 127
    assert len(by_id["chunk_boundary_exact"]["prompt_ids"]) == 128
    assert len(by_id["chunk_boundary_plus_1"]["prompt_ids"]) == 129

    # Tampering with a single token must invalidate the pinned SHA-256
    tampered = copy.deepcopy(corpus)
    tampered[0]["prompt_ids"][0] += 1
    assert veg.verify_corpus_integrity(tampered)["verified"] is False


def test_greedy_parity_0_diff_and_scoped_exception():
    corpus = veg.build_deterministic_corpus()
    ref = {c["id"]: [10, 20, 30, 40] for c in corpus}
    cand_clean = {
        "lookup": copy.deepcopy(ref),
        "dflash2": copy.deepcopy(ref),
        "hybrid": copy.deepcopy(ref),
    }
    res_ok = veg.evaluate_greedy_parity_gate(ref, cand_clean, corpus, hardware_profile="sm_86")
    assert res_ok["passed"] is True
    assert res_ok["failures"] == []

    # Inject a 1-token divergence in dflash2 -> must fail hard
    cand_bad = copy.deepcopy(cand_clean)
    cand_bad["dflash2"]["code_generation"][2] = 999
    res_fail = veg.evaluate_greedy_parity_gate(ref, cand_bad, corpus, hardware_profile="sm_86")
    assert res_fail["passed"] is False
    assert any("mode=dflash2 case=code_generation diffs=1" in f for f in res_fail["failures"])

    # Documented scoped hardware exception allows only the explicitly scoped diff
    exc = [{
        "case_id": "code_generation",
        "mode": "dflash",  # alias normalized to dflash2
        "hardware_profile": "sm_86",
        "max_allowed_diffs": 1,
        "justification": "Verified BF16 tie-break rounding at logit delta < 1e-6 on sm_86",
    }]
    res_exc = veg.evaluate_greedy_parity_gate(
        ref, cand_bad, corpus, hardware_profile="sm_86", scoped_exceptions=exc
    )
    assert res_exc["passed"] is True
    assert len(res_exc["documented_exceptions"]) == 1

    # Same exception must NOT apply on a different hardware profile (sm_120a)
    res_wrong_hw = veg.evaluate_greedy_parity_gate(
        ref, cand_bad, corpus, hardware_profile="sm_120a", scoped_exceptions=exc
    )
    assert res_wrong_hw["passed"] is False


# ---------------------------------------------------------------------------
# 3. Stateful Rollback & Edge-Case Matrix
# ---------------------------------------------------------------------------

def test_rollback_edge_case_matrix_clean_passes():
    runner = veg.DryRunEngineRunner(hardware_profile="sm_86", max_seq=4096)
    res = veg.evaluate_rollback_edge_case_matrix(
        runner, spec_modes=("lookup", "dflash2", "hybrid"), prefill_chunk=128, max_seq=4096
    )
    assert res["passed"] is True, res["failures"]
    for key in (
        "gdn_ple_kv_qsa_rollback",
        "prefix_cache_multi_turn_reuse",
        "prefill_chunk_boundaries",
        "long_context_budget_cap",
        "mid_stream_cancellation_recovery",
        "sampling_presets",
    ):
        assert res["checks"][key]["passed"] is True, f"{key} failed"


def test_rollback_edge_case_matrix_catches_state_corruption():
    runner = veg.DryRunEngineRunner(
        hardware_profile="sm_86", max_seq=4096, inject_rollback_corruption=True
    )
    res = veg.evaluate_rollback_edge_case_matrix(
        runner, spec_modes=("dflash2", "hybrid"), prefill_chunk=128, max_seq=4096
    )
    assert res["passed"] is False
    assert res["checks"]["gdn_ple_kv_qsa_rollback"]["passed"] is False
    assert any("State rollback corruption" in f for f in res["failures"])


# ---------------------------------------------------------------------------
# 4. Independent Model Quality / Task Success Validator
# ---------------------------------------------------------------------------

def test_independent_task_quality_gate_passes_and_catches_failures():
    good_map = {c["id"]: c["dry_run_response"] for c in veg.DEFAULT_TASK_SUITE}
    res_ok = veg.evaluate_task_quality_gate(
        {"nospec": good_map, "lookup": good_map, "dflash2": good_map, "hybrid": good_map}
    )
    assert res_ok["passed"] is True
    assert res_ok["modes"]["hybrid"]["pass_rate"] == 1.0

    # Break each validator kind in turn
    bad_code = dict(good_map, code_merge_intervals="def merge_intervals(x): return []")
    bad_math = dict(good_map, math_modular_sum="The answer is 123.")
    bad_json = dict(good_map, json_tool_call_schema='{"tool": "wrong_tool", "query": "x", "limit": 99}')
    bad_needle = dict(good_map, needle_vault_code="WRONG-CODE")

    for name, bmap in (
        ("code", bad_code),
        ("math", bad_math),
        ("json", bad_json),
        ("needle", bad_needle),
    ):
        res = veg.evaluate_task_quality_gate({"nospec": good_map, "hybrid": bmap})
        assert res["passed"] is False, f"{name} failure should fail quality gate"
        assert res["modes"]["hybrid"]["pass_rate"] < 1.0


# ---------------------------------------------------------------------------
# 5. Resource Limits (engine_contracts.hpp) & No OOM / No Silent Fallback Gate
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("profile", ["sm_86", "sm_120a", "sm_121a"])
def test_resource_gate_passes_all_three_hardware_profiles(profile):
    runner = veg.DryRunEngineRunner(hardware_profile=profile)
    _ = runner.generate([248045, 846, 198, 1001], max_new=8, mode="nospec")
    res = veg.evaluate_resource_and_fallback_gate(runner.telemetry_snapshot(), hardware_profile=profile)
    assert res["passed"] is True, res["failures"]


def test_resource_gate_rejects_oom_silent_fallback_and_cap_breach():
    base_telem = {
        "gpu_samples": 10,
        "ram_samples": 10,
        "vram_peak_mib": 4800.0,
        "vram_peak_pct": None,
        "ram_peak_mib": 8000.0,
        "cpu_threads": 8,
        "oom_events": 0,
        "crashes": 0,
        "silent_fallbacks": 0,
    }
    assert veg.evaluate_resource_and_fallback_gate(base_telem, "sm_86")["passed"] is True

    # VRAM breach on sm_86 (> 5050 MiB)
    t_vram = dict(base_telem, vram_peak_mib=5200.0)
    assert veg.evaluate_resource_and_fallback_gate(t_vram, "sm_86")["passed"] is False

    # Unified memory breach on sm_121a (> 30720 MiB combined)
    t_gb10 = dict(base_telem, vram_peak_mib=20000.0, ram_peak_mib=12000.0, combined_peak_mib=32000.0)
    assert veg.evaluate_resource_and_fallback_gate(t_gb10, "sm_121a")["passed"] is False

    # OOM event
    t_oom = dict(base_telem, oom_events=1)
    assert veg.evaluate_resource_and_fallback_gate(t_oom, "sm_86")["passed"] is False

    # Silent fallback
    t_fb = dict(base_telem, silent_fallbacks=1)
    assert veg.evaluate_resource_and_fallback_gate(t_fb, "sm_86")["passed"] is False

    # Zero telemetry samples (fail-closed)
    t_zero = dict(base_telem, gpu_samples=0)
    assert veg.evaluate_resource_and_fallback_gate(t_zero, "sm_86")["passed"] is False


# ---------------------------------------------------------------------------
# 6. Dry-Run CLI JSON Output & CI Exit Codes
# ---------------------------------------------------------------------------

def test_dry_run_cli_json_output_and_exit_code(tmp_path: Path):
    out_file = tmp_path / "equiv_report.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "verify_equivalence_gates.py"),
            "--dry-run",
            "--profile", "sm_120a",
            "--mode", "all",
            "--draws", "128",
            "--max-new", "16",
            "--n-boot", "150",
            "--out", str(out_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout[:500]}"
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["schema"] == "zako.equivalence_gates.result"
    assert data["dry_run"] is True
    assert data["hardware_profile"] == "sm_120a"
    assert data["passed"] is True
    assert data["exit_code"] == 0
    assert set(data["gates"].keys()) == {
        "greedy_parity",
        "statistical_equivalence",
        "rollback_edge_cases",
        "task_quality",
        "resource_and_fallback",
    }
    for gname, gres in data["gates"].items():
        assert gres["passed"] is True, f"gate {gname} failed: {gres.get('failures')}"


def test_dry_run_cli_mode_subset_and_failure_exit_code():
    # Subset mode via main()
    rc = veg.main(["--dry-run", "--profile", "sm_121a", "--mode", "greedy,resource"])
    assert rc == 0

    # Failure exit code when greedy diff is injected
    bad_runner = veg.DryRunEngineRunner(hardware_profile="sm_86", inject_greedy_diff_mode="hybrid")
    report = veg.run_verification_suite(
        bad_runner,
        hardware_profile="sm_86",
        selected_gates=("greedy", "resource"),
        dry_run=True,
    )
    assert report["passed"] is False
    assert report["exit_code"] == 1
    assert report["gates"]["greedy_parity"]["passed"] is False
