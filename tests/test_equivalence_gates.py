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
    ref = _draw_categorical_seqs(weights, n_draws=1000, seq_len=16, seed=1001)
    cand = _draw_categorical_seqs(weights, n_draws=1000, seq_len=16, seed=2002)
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
        runner, spec_modes=("lookup", "dflash2", "hybrid"), prefill_chunk=128, max_seq=4096,
        require_prefix_cache_hit=False,
    )
    assert res["passed"] is True, res["failures"]
    repeat = res["checks"]["prefix_cache_multi_turn_reuse"]["cases"]["nospec_repeat"]
    assert repeat["prompt_len"] >= 128
    assert repeat["warm_cached_tokens"] is None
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
        runner, spec_modes=("dflash2", "hybrid"), prefill_chunk=128, max_seq=4096,
        require_prefix_cache_hit=False,
    )
    assert res["passed"] is False
    assert res["checks"]["gdn_ple_kv_qsa_rollback"]["passed"] is False
    assert any("State rollback corruption" in f for f in res["failures"])


class _CacheReportingRunner(veg.DryRunEngineRunner):
    """Mock runner that reports engine prefix-cache stats like a live worker."""

    def __init__(self, cached_tokens):
        super().__init__(hardware_profile="sm_86", max_seq=4096)
        self.cached_tokens = cached_tokens
        self._seen = set()

    def generate(self, prompt_ids, max_new, mode="nospec", sampling=None, **kwargs):
        res = super().generate(prompt_ids, max_new, mode=mode, sampling=sampling, **kwargs)
        key = tuple(prompt_ids)
        if key in self._seen and self.cached_tokens is not None:
            res["stats"]["cached_tokens"] = self.cached_tokens
        self._seen.add(key)
        return res


@pytest.mark.parametrize("cached_tokens", [0, 129, None])
def test_prefix_cache_reuse_fails_without_sane_observed_hit(cached_tokens):
    runner = _CacheReportingRunner(cached_tokens)
    res = veg.evaluate_rollback_edge_case_matrix(
        runner, spec_modes=("hybrid",), prefill_chunk=128, max_seq=4096
    )
    assert res["checks"]["prefix_cache_multi_turn_reuse"]["passed"] is False
    assert any("Prefix cache hit not observed" in f for f in res["failures"])


def test_prefix_cache_reuse_records_warm_hit_when_observed():
    runner = _CacheReportingRunner(128)
    res = veg.evaluate_rollback_edge_case_matrix(
        runner, spec_modes=("hybrid",), prefill_chunk=128, max_seq=4096
    )
    prefix = res["checks"]["prefix_cache_multi_turn_reuse"]
    assert prefix["passed"] is True, res["failures"]
    repeat = prefix["cases"]["nospec_repeat"]
    assert repeat["prompt_len"] == 128
    assert repeat["warm_cached_tokens"] == 128
    assert repeat["cache_hit_observed"] is True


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
            "--draws", "1000",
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


# ---------------------------------------------------------------------------
# Wave 2 Harness Fixes: Top-K Binned TVD/Power, Process vs Whole-GPU, GB10 [N/A]
# ---------------------------------------------------------------------------

def test_top_k_binned_multinomial_eliminates_sparse_vocab_bias_and_keeps_shift_detection():
    """Sparse 250-token vocab draws (N=2048) from identical dist pass after Top-15 + OTHER binning,
    while genuinely shifted distributions still fail NOT_EQUIVALENT."""
    rng = random.Random(2026)
    vocab = list(range(1000, 1250))
    # Zipf-like weights over 250 tokens
    weights = [1.0 / ((i + 1) ** 1.05) for i in range(len(vocab))]
    total_w = sum(weights)
    probs = [w / total_w for w in weights]

    def _draw_seqs(p_vec, seed_base, n_draws=1200, seq_len=32):
        r = random.Random(seed_base)
        return [r.choices(vocab, weights=p_vec, k=seq_len) for _ in range(n_draws)]

    ref = _draw_seqs(probs, 100)
    same_cand = _draw_seqs(probs, 200)
    cfg = veg.StatisticalEquivalenceConfig(delta_tvd=0.10, min_power=0.80, top_k_bins=15, n_boot=200)
    res_same = veg.evaluate_statistical_equivalence_pair(ref, same_cand, config=cfg)

    assert res_same["raw_k_categories"] > 50
    assert res_same["binned_k_categories"] <= 16
    assert res_same["tvd_power"]["achieved_power"] >= 0.80
    assert res_same["raw_unbinned_tvd_pool"] > res_same["tvd_pool"]
    assert res_same["status"] == "EQUIVALENT", f"Expected EQUIVALENT, got {res_same['reasons']}"

    # Shift probability mass significantly on top tokens -> must still be caught as NOT_EQUIVALENT
    shifted_probs = list(probs)
    shifted_probs[0] += 0.25
    shifted_probs[1] = max(1e-6, shifted_probs[1] * 0.1)
    s_tot = sum(shifted_probs)
    shifted_probs = [p / s_tot for p in shifted_probs]
    diff_cand = _draw_seqs(shifted_probs, 300)
    res_diff = veg.evaluate_statistical_equivalence_pair(ref, diff_cand, config=cfg)
    assert res_diff["status"] == "NOT_EQUIVALENT"
    assert res_diff["equivalent"] is False


def test_resource_gate_gb10_unified_memory_na_and_process_vs_whole_gpu_vram(monkeypatch):
    """GB10 [N/A] discrete VRAM passes via unified RSS/ledger <= 30,720 MiB, while discrete
    RTX 5070 Ti isolates Zako PID VRAM from compositor VRAM."""
    # GB10 unified memory with [N/A] VRAM (gpu_samples=0) and 26,000 MiB RSS -> PASS
    gb10_tel_ok = {
        "hardware_profile": "sm_121a",
        "gpu_samples": 0,
        "observed_gpu_samples": 0,
        "ram_samples": 97,
        "unified_vram_na": True,
        "vram_accounting_source": "unified_rss_ledger",
        "vram_peak_mib": 0.0,
        "vram_peak_pct": None,
        "observed_gpu_vram_mib": None,
        "ram_peak_mib": 26000.0,
        "combined_peak_mib": 26000.0,
        "cpu_threads": 8,
        "oom_events": 0,
        "crashes": 0,
        "silent_fallbacks": 0,
    }
    res_gb10_ok = veg.evaluate_resource_and_fallback_gate(gb10_tel_ok, hardware_profile="sm_121a")
    assert res_gb10_ok["passed"] is True, res_gb10_ok["failures"]

    # GB10 exceeding 30,720 MiB unified cap -> FAIL
    gb10_tel_over = {**gb10_tel_ok, "ram_peak_mib": 31500.0, "combined_peak_mib": 31500.0}
    res_gb10_over = veg.evaluate_resource_and_fallback_gate(gb10_tel_over, hardware_profile="sm_121a")
    assert res_gb10_over["passed"] is False

    # Discrete sm_120a with gpu_samples=0 STILL fails closed
    sm120_zero = {**gb10_tel_ok, "hardware_profile": "sm_120a", "unified_vram_na": False, "ram_peak_mib": 5000.0}
    res_sm120_zero = veg.evaluate_resource_and_fallback_gate(sm120_zero, hardware_profile="sm_120a")
    assert res_sm120_zero["passed"] is False
    assert any("Zero GPU telemetry" in f for f in res_sm120_zero["failures"])

    # Discrete sm_120a: Zako process VRAM 10,950 MiB (67.17%) passes even when whole-GPU is 13,085 MiB
    sm120_proc_ok = {
        "hardware_profile": "sm_120a",
        "gpu_samples": 20,
        "observed_gpu_samples": 20,
        "ram_samples": 20,
        "vram_accounting_source": "process_compute_apps",
        "unified_vram_na": False,
        "vram_peak_mib": 10950.0,
        "vram_peak_pct": 67.17,
        "observed_gpu_vram_mib": 13085.0,
        "observed_gpu_vram_pct": 80.26,
        "ram_peak_mib": 5655.5,
        "combined_peak_mib": None,
        "cpu_threads": 12,
        "oom_events": 0,
        "crashes": 0,
        "silent_fallbacks": 0,
    }
    res_sm120_ok = veg.evaluate_resource_and_fallback_gate(sm120_proc_ok, hardware_profile="sm_120a")
    assert res_sm120_ok["passed"] is True, res_sm120_ok["failures"]

    # Mock nvidia-smi helpers directly for [N/A] and per-process PID filtering
    def _fake_smi(cmd, **kwargs):
        if "--query-gpu=memory.used,memory.total" in cmd:
            return "[N/A], [N/A]\n"
        if "--query-compute-apps=pid,used_memory" in cmd:
            return "4242, 10950\n9999, 2135\n"
        raise RuntimeError("unexpected cmd")

    monkeypatch.setattr(veg.subprocess, "check_output", _fake_smi)
    used, tot, is_na = veg.query_whole_gpu_vram_mib()
    assert used is None and tot is None and is_na is True
    assert veg.query_process_vram_mib([4242]) == 10950.0


# ---------------------------------------------------------------------------
# Wave 723 M0b: repeated greedy NOSPEC reference stability gate
# ---------------------------------------------------------------------------

def test_greedy_reference_stability():
    """Identical NOSPEC repeats pass; drift or missing tokens fail with case and first index."""
    corpus = veg.build_deterministic_corpus()
    stop = veg.DEFAULT_STOP_IDS[0]
    ref = {c["id"]: [10, 20, 30, stop] for c in corpus}
    repeat = copy.deepcopy(ref)
    cand = {"lookup": copy.deepcopy(ref)}
    exc = [{
        "case_id": "short_prompt",
        "mode": "lookup",
        "hardware_profile": "sm_86",
        "max_allowed_diffs": 1,
        "justification": "scoped rounding exception",
    }]

    res_ok = veg.evaluate_greedy_parity_gate(
        ref, cand, corpus, hardware_profile="sm_86",
        scoped_exceptions=exc, ref_outputs_repeat=repeat,
    )
    assert res_ok["passed"] is True, res_ok["failures"]
    assert res_ok["unstable_reference_cases"] == []
    assert all(c["exact_match"] for c in res_ok["reference_stability"].values())

    # One changed NOSPEC token on repeat must fail even when an exception covers the candidate.
    repeat_changed = copy.deepcopy(repeat)
    repeat_changed["short_prompt"][2] = 999
    cand_bad = copy.deepcopy(cand)
    cand_bad["lookup"]["short_prompt"][2] = 123
    res_changed = veg.evaluate_greedy_parity_gate(
        ref, cand_bad, corpus, hardware_profile="sm_86",
        scoped_exceptions=exc, ref_outputs_repeat=repeat_changed,
    )
    assert res_changed["passed"] is False
    assert res_changed["documented_exceptions"] == []
    assert "short_prompt" in res_changed["unstable_reference_cases"]
    assert any(
        "case=short_prompt" in f and "first_diff_idx=2" in f for f in res_changed["failures"]
    )

    # A missing reference token (truncated repeat) must report the case and first index too.
    repeat_missing = copy.deepcopy(repeat)
    repeat_missing["code_generation"] = repeat_missing["code_generation"][:-1]
    res_missing = veg.evaluate_greedy_parity_gate(
        ref, {"lookup": copy.deepcopy(ref)}, corpus, hardware_profile="sm_86",
        ref_outputs_repeat=repeat_missing,
    )
    assert res_missing["passed"] is False
    assert "code_generation" in res_missing["unstable_reference_cases"]
    assert any(
        "case=code_generation" in f and "first_diff_idx=3" in f
        for f in res_missing["failures"]
    )

    # An absent repeat entry must fail even when the baseline is empty: two empty
    # token lists are not a stable reference, they are missing stop metadata.
    empty_ref = copy.deepcopy(ref)
    empty_ref["short_prompt"] = []
    empty_repeat = copy.deepcopy(repeat)
    empty_repeat["short_prompt"] = []
    res_empty = veg.evaluate_greedy_parity_gate(
        empty_ref, {"lookup": copy.deepcopy(empty_ref)}, corpus, hardware_profile="sm_86",
        ref_outputs_repeat=empty_repeat,
    )
    assert res_empty["passed"] is False
    assert "short_prompt" in res_empty["unstable_reference_cases"]
    assert any(
        "case=short_prompt" in f and "stop metadata unavailable" in f
        for f in res_empty["failures"]
    )

    absent_repeat = copy.deepcopy(repeat)
    del absent_repeat["short_prompt"]
    res_absent = veg.evaluate_greedy_parity_gate(
        empty_ref, {"lookup": copy.deepcopy(empty_ref)}, corpus, hardware_profile="sm_86",
        ref_outputs_repeat=absent_repeat,
    )
    assert res_absent["passed"] is False
    assert "short_prompt" in res_absent["unstable_reference_cases"]


# ---------------------------------------------------------------------------
# Wave 2 M0f: Step-1 (first speculative verify token, s[1]) power uses draw counts
# ---------------------------------------------------------------------------

def _alternating_binary_seqs(n_draws: int, seq_len: int = 100) -> list[list[int]]:
    """Balanced first speculative draws (s[1] alternates) inside long binary sequences."""
    return [[(i % 2 + j) % 2 for j in range(seq_len)] for i in range(n_draws)]


def test_step1_power_uses_draw_boundaries_not_pooled_tokens():
    """32 long balanced draws: pooled power ~0.947 but step-1 power ~0.049 -> INSUFFICIENT_POWER."""
    cfg = veg.StatisticalEquivalenceConfig(delta_tvd=0.05, n_boot=100)
    res = veg.evaluate_statistical_equivalence_pair(
        _alternating_binary_seqs(32), _alternating_binary_seqs(32), config=cfg
    )
    assert res["status"] == "INSUFFICIENT_POWER", res["reasons"]
    assert res["equivalent"] is False
    # Pooled token power stays high; the step-1 check is what catches the shortfall.
    assert res["tvd_power"]["achieved_power"] == pytest.approx(0.947352, abs=1e-5)
    assert res["tvd_power_step1"]["achieved_power"] == pytest.approx(0.049438, abs=1e-5)
    # Step 1 is s[1], not s[0]: the power is computed on one draw per sequence.
    assert res["tvd_power_step1"]["noncentrality"] == pytest.approx(64 * 0.05 ** 2, rel=1e-6)


def test_step1_power_passes_at_2000_balanced_draws():
    cfg = veg.StatisticalEquivalenceConfig(delta_tvd=0.05, n_boot=50)
    res = veg.evaluate_statistical_equivalence_pair(
        _alternating_binary_seqs(2000, seq_len=2),
        _alternating_binary_seqs(2000, seq_len=2),
        config=cfg,
    )
    assert res["tvd_power_step1"]["achieved_power"] == pytest.approx(0.865331, abs=1e-5)
    assert res["status"] == "EQUIVALENT", res["reasons"]


def test_missing_step1_stays_inconclusive():
    """Sequences with only s[0] cannot establish step-1 equivalence."""
    cfg = veg.StatisticalEquivalenceConfig(delta_tvd=0.20, n_boot=50)
    ref = [[i % 2] for i in range(64)]
    cand = [[i % 2] for i in range(64)]
    res = veg.evaluate_statistical_equivalence_pair(ref, cand, config=cfg)
    assert res["tvd_power_step1"] is None
    assert res["status"] == "INSUFFICIENT_POWER", res["reasons"]
    assert res["equivalent"] is False
    assert any("step-1" in r for r in res["reasons"])


def test_shifted_step1_draws_are_not_declared_equivalent():
    ref = _alternating_binary_seqs(32)
    cand = [[s[0], 0] + s[2:] for s in _alternating_binary_seqs(32)]
    cfg = veg.StatisticalEquivalenceConfig(delta_tvd=0.05, n_boot=100)
    res = veg.evaluate_statistical_equivalence_pair(ref, cand, config=cfg)
    assert res["tvd_step1"] == pytest.approx(0.5, abs=1e-6)
    assert res["equivalent"] is False
