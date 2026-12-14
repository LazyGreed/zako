#!/usr/bin/env python3
"""Unit tests for Zako Long-Context Efficiency & Reasoning Evaluation Harness (Issue #6).

Verifies:
  1. Strict 262,144 total sequence budget guard (explicitly rejecting 256K+32K and 250K+32K).
  2. Multi-needle (10%/50%/90%), multi-hop, distractor-coding, single-needle, and gen32k
     prompt generators & deterministic scorers + threshold grading.
  3. Cold fresh prefill vs warm prefix-cached throughput/TTFT separation.
  4. Hardware contract cap checks (sm86 / sm120 / sm121), prior-release baseline loading,
     NOSPEC comparison, and engine telemetry parsing.
  5. End-to-end `--dry-run` CLI execution and JSON report schema.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import eval_long_context as elc


# ---------------------------------------------------------------------------
# 1. Strict 262,144 Total Sequence Budget Guard
# ---------------------------------------------------------------------------


class TestSequenceBudgetGuard:
    def test_accepts_exact_262144_boundary(self):
        total = elc.assert_sequence_budget(260096, 2048)
        assert total == 262144
        assert elc.assert_sequence_budget(250000, 2048) == 252048
        assert elc.assert_sequence_budget(128, 32768) == 32896

    @pytest.mark.parametrize(
        "prompt_tokens,max_new_tokens",
        [
            (262144, 32768),  # invalid 256K prompt + 32K completion
            (250000, 32768),  # invalid 250K prompt + 32K completion
            (262144, 1),      # 262,145 > 262,144
            (260097, 2048),   # 262,145 > 262,144
            (0, 64),          # empty prompt
            (1024, 0),        # zero generation
        ],
    )
    def test_rejects_budget_violations(self, prompt_tokens: int, max_new_tokens: int):
        with pytest.raises(elc.SequenceBudgetError):
            elc.assert_sequence_budget(prompt_tokens, max_new_tokens)

    def test_rejects_safety_margin_overflow_and_max_seq_over_262144(self):
        with pytest.raises(elc.SequenceBudgetError):
            elc.assert_sequence_budget(262130, 1, safety_margin=16)
        with pytest.raises(elc.SequenceBudgetError):
            elc.assert_sequence_budget(1000, 100, max_seq=300000)

    def test_near_capacity_250k_clamps_max_new_to_2048(self):
        tok = elc.DeterministicWhitespaceTokenizer()
        case = elc.build_single_needle_case(
            tok, "250k", 4096, max_new_tokens=32768  # scaled down ctx for fast unit test
        )
        assert case.max_new_tokens == elc.NEAR_CAPACITY_MAX_NEW_TOKENS
        assert case.prompt_tokens + case.max_new_tokens <= elc.MAX_TOTAL_SEQ_TOKENS


# ---------------------------------------------------------------------------
# 2. Prompt Generators, Needle Depths & Deterministic Scorers
# ---------------------------------------------------------------------------


class TestPromptGeneratorsAndScorers:
    def setup_method(self):
        self.tok = elc.DeterministicWhitespaceTokenizer()

    def test_single_needle_generator_and_scorer(self):
        case = elc.build_single_needle_case(self.tok, "8k", 1024, depth=0.50, salt="s1")
        assert 0.40 <= case.needle_depths[0] <= 0.60
        assert case.prompt_tokens + case.max_new_tokens <= elc.MAX_TOTAL_SEQ_TOKENS

        ok = elc.score_case(case, f"The code is {case.expected['code']}.")
        assert ok["passed"] is True
        assert ok["score"] == 1.0

        bad = elc.score_case(case, "ZAKO-WRONG-0000")
        assert bad["passed"] is False
        assert bad["score"] == 0.0

    def test_multi_needle_3_depths_10_50_90_and_partial_scoring(self):
        case = elc.build_multi_needle_case(
            self.tok, "32k", 1500, depths=(0.10, 0.50, 0.90), salt="m1"
        )
        assert len(case.expected["needles"]) == 3
        assert len(case.needle_depths) == 3
        # Verify strictly increasing depths around 10%, 50%, 90%
        d0, d1, d2 = case.needle_depths
        assert d0 < d1 < d2
        assert abs(d0 - 0.10) < 0.08
        assert abs(d1 - 0.50) < 0.08
        assert abs(d2 - 0.90) < 0.08

        full_out = ", ".join(case.expected["needles"])
        res_full = elc.score_case(case, full_out)
        assert res_full["passed"] is True
        assert res_full["score"] == 1.0
        assert res_full["missing_needles"] == []

        partial_out = ", ".join(case.expected["needles"][:2])
        res_partial = elc.score_case(case, partial_out)
        assert res_partial["passed"] is False  # 0.6667 < 0.90 threshold
        assert res_partial["found_count"] == 2
        assert len(res_partial["missing_needles"]) == 1

    def test_multi_hop_generator_and_scorer(self):
        case = elc.build_multi_hop_case(self.tok, "64k", 1500, salt="h1")
        assert len(case.needle_depths) == 3
        assert case.needle_depths[0] < case.needle_depths[1] < case.needle_depths[2]

        full_out = (
            f"Chain: {case.expected['hops'][0]} -> {case.expected['hops'][1]} -> "
            f"{case.expected['final_answer']}"
        )
        res_ok = elc.score_case(case, full_out)
        assert res_ok["passed"] is True
        assert res_ok["score"] == 1.0

        # Intermediate hops without final answer must fail
        no_final = f"{case.expected['hops'][0]} -> {case.expected['hops'][1]}"
        res_fail = elc.score_case(case, no_final)
        assert res_fail["passed"] is False
        assert res_fail["final_answer_match"] is False

    def test_distractor_coding_generator_and_scorer(self):
        case = elc.build_distractor_coding_case(self.tok, "8k", 1500, depth=0.60, salt="c1")
        decoded_prompt = self.tok.decode(case.prompt_ids)
        assert elc.TARGET_BUGGY_MODULE_PATH in decoded_prompt
        assert "src/net/retry_policy.py" in decoded_prompt  # distractor present

        good_out = (
            f"File: {elc.TARGET_BUGGY_MODULE_PATH}, function {elc.TARGET_BUGGY_FUNCTION}. "
            "Fix: check `total_tokens > max_seq` and return `(total_tokens + block_size - 1) // block_size`."
        )
        res_ok = elc.score_case(case, good_out)
        assert res_ok["passed"] is True
        assert res_ok["score"] == 1.0

        partial_out = f"File: {elc.TARGET_BUGGY_MODULE_PATH}, check `total_tokens > max_seq`."
        res_bad = elc.score_case(case, partial_out)
        assert res_bad["passed"] is False

    def test_sustained_32k_gen_case_within_budget(self):
        case = elc.build_sustained_32k_gen_case(self.tok)
        assert case.tier == "gen32k"
        assert case.max_new_tokens == 32768
        assert case.prompt_tokens < 512
        assert case.prompt_tokens + case.max_new_tokens <= elc.MAX_TOTAL_SEQ_TOKENS


# ---------------------------------------------------------------------------
# 3. Cold vs Warm Separation, Contracts, Baselines & Telemetry
# ---------------------------------------------------------------------------


class TestEfficiencyAndContracts:
    def test_cold_vs_warm_separation_and_validation(self):
        metrics = elc.compute_cold_vs_warm_metrics(
            prompt_tokens=65536,
            cold_ttft_s=36.4,
            cold_prefill_tps=1800.4,
            warm_ttft_s=3.64,
            warm_effective_tps=18004.0,
            prefix_cache_hit_tokens=65480,
            cold_cache_busted=True,
        )
        assert metrics["separation_verified"] is True
        assert metrics["cold_prefill"]["cache_busted"] is True
        assert metrics["cold_prefill"]["fresh_prefill_tps"] == 1800.4
        assert metrics["warm_prefix_cache"]["prefix_reused"] is True
        assert metrics["warm_prefix_cache"]["effective_prefill_tps"] == 18004.0
        assert metrics["warm_prefix_cache"]["ttft_speedup_vs_cold"] == 10.0

        with pytest.raises(ValueError):
            elc.compute_cold_vs_warm_metrics(
                prompt_tokens=8192,
                cold_ttft_s=5.0,
                cold_prefill_tps=1600.0,
                warm_ttft_s=0.5,
                warm_effective_tps=16000.0,
                prefix_cache_hit_tokens=8100,
                cold_cache_busted=False,
            )

    def test_profile_contracts_match_engine_contracts_hpp(self):
        sm86 = elc.resolve_profile_contract("sm86")
        assert sm86.vram_cap_mib == 5050.0 and sm86.ram_cap_mib == 10000.0 and not sm86.unified_memory

        sm120 = elc.resolve_profile_contract("sm120")
        assert sm120.vram_cap_mib == 11412.0 and sm120.ram_cap_mib == 10000.0 and not sm120.unified_memory

        sm121 = elc.resolve_profile_contract("sm121")
        assert sm121.vram_cap_mib == 30720.0 and sm121.ram_cap_mib == 30720.0 and sm121.unified_memory

        assert elc.check_resource_caps(sm86, 4900.0, 9200.0)["passed"] is True
        assert elc.check_resource_caps(sm86, 5200.0, 9200.0)["passed"] is False
        assert elc.check_resource_caps(sm121, 18000.0, 15000.0)["passed"] is False  # combined 33000 > 30720

    def test_prior_release_baseline_loader(self):
        b86 = elc.load_prior_release_baseline("sm86")
        assert b86["found"] is True
        assert b86["passed"] is True
        assert b86["caps_match_contract"] is True

        b120 = elc.load_prior_release_baseline("sm120")
        assert b120["found"] is True
        assert b120["caps_match_contract"] is True

        b121 = elc.load_prior_release_baseline("sm121")
        assert b121["found"] is False
        assert "No prior release baseline" in b121["note"]

    def test_done_line_and_telemetry_parsers(self):
        pos = elc.parse_done_line("DONE 64 1720.5 68.2 3.125")
        assert pos["gen_len"] == 64
        assert pos["prefill_tps"] == 1720.5
        assert pos["decode_tps"] == 68.2
        assert pos["avg_acc"] == 3.125

        kv = elc.parse_done_line("DONE prefill_tps=1500.0 decode_tps=52.1 avg_acc=2.8")
        assert kv["prefill_tps"] == 1500.0
        assert kv["decode_tps"] == 52.1

        tel = elc.parse_engine_telemetry(
            [
                "[engine] chunked_prefill=2048 kv_format=fp8_e4m3",
                "[engine] sparse_qsa=enabled gdn_state=42.5 MiB prefix_reuse=hit",
            ]
        )
        assert tel["chunked_prefill"]["chunk_size_tokens"] == 2048
        assert tel["sparse_qsa"]["status"] == "enabled"
        assert tel["kv_format"] == "fp8_e4m3"
        assert tel["gdn_state"] == "42.5 MiB"
        assert tel["has_nan_or_cuda_err"] is False


# ---------------------------------------------------------------------------
# 4. Dry-Run CLI JSON Output End-to-End
# ---------------------------------------------------------------------------


class TestDryRunCLI:
    def test_dry_run_cli_emits_valid_json_report(self, tmp_path: Path):
        out_json = tmp_path / "lc_report.json"
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "eval_long_context.py"),
            "--profile",
            "sm120",
            "--tiers",
            "8k,gen32k",
            "--dry-run",
            "--output",
            str(out_json),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
        assert out_json.exists()

        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert data["profile"] == "sm120"
        assert data["dry_run"] is True
        assert data["max_total_seq_tokens"] == 262144
        assert data["summary"]["all_passed"] is True
        # 4 tasks at 8k + 1 gen32k case = 5 total cases
        assert data["summary"]["total_cases"] == 5
        assert data["disclosures"]["budget_guard_enforced"] is True
        assert data["disclosures"]["cold_warm_separated"] is True
        assert set(data["disclosures"]["skipped_tiers"]) == {"32k", "64k", "128k", "250k"}
        assert data["prior_release_baseline"]["found"] is True

        for row in data["results"]:
            assert row["total_sequence_tokens"] <= 262144
            assert row["budget_guard_passed"] is True
            assert row["passed"] is True
            if row["task_type"] != "gen32k":
                eff = row["efficiency"]
                assert eff["separation_verified"] is True
                assert eff["cold_prefill"]["cache_busted"] is True
                assert eff["warm_prefix_cache"]["prefix_reused"] is True
                assert row["nospec_comparison"]["greedy_token_parity"] is True


def test_gb10_unified_memory_na_and_process_vram_separation(monkeypatch):
    """GB10 [N/A] discrete VRAM (-1.0/None) passes via unified RSS cap; discrete sm120 separates
    Zako process/ledger VRAM from whole-GPU observed_gpu_vram_mib."""
    c121 = elc.resolve_profile_contract("sm121")
    res_na_ok = elc.check_resource_caps(
        c121,
        -1.0,
        26200.0,
        observed_gpu_vram_mib=None,
        unified_vram_na=True,
    )
    assert res_na_ok["passed"] is True
    assert res_na_ok["vram_cap_pass"] is True
    assert res_na_ok["unified_cap_pass"] is True
    assert res_na_ok["unified_vram_na"] is True
    assert res_na_ok["combined_mib"] == 26200.0

    res_na_over = elc.check_resource_caps(
        c121,
        None,
        31200.0,
        observed_gpu_vram_mib=None,
        unified_vram_na=True,
    )
    assert res_na_over["passed"] is False
    assert res_na_over["unified_cap_pass"] is False

    c120 = elc.resolve_profile_contract("sm120")
    res_proc = elc.check_resource_caps(
        c120,
        10920.0,
        5400.0,
        observed_gpu_vram_mib=13110.0,
        vram_accounting_source="process_compute_apps",
    )
    assert res_proc["passed"] is True
    assert res_proc["peak_vram_mib"] == 10920.0
    assert res_proc["observed_gpu_vram_mib"] == 13110.0

    assert elc.parse_ledger_vram_mib(["[MEM] ledger vram=10856.5 MiB", '{"vram_mib": 11010.0}']) == 11010.0

    monkeypatch.setattr(
        elc.subprocess,
        "check_output",
        lambda cmd, **kw: "1234, 10880\n5678, 1950\n",
    )
    assert elc.query_process_vram_mib(1234) == 10880.0
