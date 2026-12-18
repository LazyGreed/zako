#!/usr/bin/env python3
"""Replay/pairing tests for M0a: validated finite trials keyed by corpus, mode, workload, trial and metric unit."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "benchmarks"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for path in (BENCH_DIR, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import bench_cross_engine as bce
import bench_workloads as bw

CORPUS = "c" * 64


def receipt(
    workload_id: str,
    trial: int,
    *,
    mode: str = "nospec",
    corpus: str = CORPUS,
    status: str = "ok",
    task_passed: bool = True,
    validator_passed=None,
    metric_units=None,
    **metrics,
) -> dict:
    values = {"output_tps": 10.0, "ttft_ms": 5.0, "e2e_latency_ms": 20.0}
    values.update(metrics)
    record = {
        "workload_id": workload_id,
        "trial": trial,
        "spec_mode": mode,
        "corpus_sha256": corpus,
        "status": status,
        "task_passed": task_passed,
        "validator": {"passed": task_passed if validator_passed is None else validator_passed},
        **values,
    }
    if metric_units is not None:
        record["metric_units"] = metric_units
    return record


def pair(baseline, treatment, **kwargs):
    return bce.pair_validated_trials(
        baseline,
        treatment,
        corpus_sha256=kwargs.pop("corpus_sha256", CORPUS),
        baseline_mode=kwargs.pop("baseline_mode", "nospec"),
        treatment_mode=kwargs.pop("treatment_mode", "hybrid"),
        **kwargs,
    )


def test_reordering_preserves_per_metric_counts_and_values():
    baseline = [
        receipt("w1", 0, output_tps=10.0, ttft_ms=5.0),
        receipt("w1", 1, output_tps=12.0, ttft_ms=None),
        receipt("w2", 0, output_tps=8.0, ttft_ms=4.0),
    ]
    treatment = [
        receipt("w1", 0, mode="hybrid", output_tps=11.0, ttft_ms=6.0),
        receipt("w1", 1, mode="hybrid", output_tps=13.0, ttft_ms=None),
        receipt("w2", 0, mode="hybrid", output_tps=9.0, ttft_ms=5.0),
    ]

    expected = pair(baseline, treatment)
    assert expected["status"] == "ok"
    assert expected["n_pairs"] == 3
    assert expected["metrics"]["output_tps"]["n_pairs"] == 3
    assert expected["metrics"]["ttft_ms"]["n_pairs"] == 2

    rng = random.Random(7)
    shuffled_baseline = list(baseline)
    shuffled_treatment = list(treatment)
    rng.shuffle(shuffled_baseline)
    rng.shuffle(shuffled_treatment)
    assert pair(shuffled_baseline, shuffled_treatment) == expected


def test_duplicate_trial_identity_rejected():
    baseline = [receipt("w1", 0), receipt("w1", 0, output_tps=99.0)]
    treatment = [receipt("w1", 0, mode="hybrid")]

    with pytest.raises(ValueError, match="duplicate trial key"):
        pair(baseline, treatment)


def test_invalid_nonfinite_and_unit_mismatched_samples_excluded():
    baseline = [
        receipt("w1", 0, output_tps=10.0, ttft_ms=5.0),
        receipt("w1", 1, status="error", output_tps=999.0),
        receipt("w2", 0, task_passed=False, output_tps=999.0),
        receipt("w3", 0, output_tps=float("nan"), ttft_ms=7.0),
        receipt("w4", 0, output_tps=11.0, ttft_ms=8.0, metric_units={"output_tps": "ms"}),
        receipt("w5", 0, output_tps=12.0, validator_passed=False),
    ]
    treatment = [
        receipt("w1", 0, mode="hybrid"),
        receipt("w1", 1, mode="hybrid"),
        receipt("w2", 0, mode="hybrid"),
        receipt("w3", 0, mode="hybrid"),
        receipt("w4", 0, mode="hybrid"),
        receipt("w5", 0, mode="hybrid"),
    ]

    result = pair(baseline, treatment)

    assert result["status"] == "ok"
    assert result["n_pairs"] == 3
    assert result["paired_workloads"] == ["w1", "w3", "w4"]
    assert result["metrics"]["output_tps"]["n_pairs"] == 1
    assert result["metrics"]["output_tps"]["baseline"] == [10.0]
    assert result["metrics"]["ttft_ms"]["n_pairs"] == 3


def test_empty_pairs_report_na():
    result = pair([], [])
    assert result["status"] == "N/A"
    assert result["n_pairs"] == 0
    assert all(metric["n_pairs"] == 0 for metric in result["metrics"].values())

    disjoint = pair([receipt("w1", 0)], [receipt("w2", 0, mode="hybrid")])
    assert disjoint["status"] == "N/A"
    assert disjoint["na_reason"] == "no_valid_paired_trials"


def test_corpus_and_mode_identity_scope_pairs_only_matching_samples():
    baseline = [
        receipt("w1", 0, corpus="a" * 64),
        receipt("w1", 0, mode="hybrid"),
    ]
    treatment = [receipt("w1", 0, mode="hybrid")]

    assert pair(baseline, treatment)["status"] == "N/A"

    # Same workload/trial under a different corpus or mode is a distinct identity, not a duplicate.
    scoped = pair(
        [receipt("w1", 0), receipt("w1", 0, corpus="b" * 64)],
        [receipt("w1", 0, mode="hybrid")],
    )
    assert scoped["status"] == "ok"
    assert scoped["metrics"]["output_tps"]["n_pairs"] == 1


def test_empty_corpus_is_wildcard_for_legacy_and_corpus_receipts():
    legacy = [receipt("w1", 0, corpus=None)]
    legacy_treat = [receipt("w1", 0, mode="hybrid", corpus=None)]
    assert pair(legacy, legacy_treat, corpus_sha256="")["status"] == "ok"

    modern = pair([receipt("w1", 0)], [receipt("w1", 0, mode="hybrid")], corpus_sha256="")
    assert modern["status"] == "ok"

    with pytest.raises(ValueError, match="mixed corpora"):
        pair(
            [receipt("w1", 0, corpus="a" * 64)],
            [receipt("w1", 0, mode="hybrid", corpus="b" * 64)],
            corpus_sha256="",
        )


def test_invalid_trial_in_unrelated_mode_does_not_poison_pairing():
    baseline = [receipt("w1", 0), receipt("w1", "bad", mode="hybrid")]
    treatment = [receipt("w1", 0, mode="hybrid")]

    assert pair(baseline, treatment)["status"] == "ok"
    with pytest.raises(ValueError, match="invalid trial index"):
        pair([receipt("w1", "bad")], treatment)


def test_failed_retry_duplicate_does_not_abort_report():
    baseline = [receipt("w1", 0, status="error"), receipt("w1", 0)]
    treatment = [receipt("w1", 0, mode="hybrid")]

    result = pair(baseline, treatment)

    assert result["status"] == "ok"
    assert result["metrics"]["output_tps"]["baseline"] == [10.0]
    with pytest.raises(ValueError, match="duplicate trial key"):
        pair([receipt("w1", 0), receipt("w1", 0, output_tps=99.0)], treatment)


def test_generated_receipts_carry_corpus_identity_into_pairing():
    workload = bce.WorkloadSpec(
        workload_id=bce.PRACTICAL_WORKLOAD_IDS[0],
        category="practical",
        regime="greedy",
        prompt="p",
        max_new=8,
        validator_id="",
    )
    receipts, _ = bce._build_dry_run_receipts(
        engine="zako",
        spec_mode="nospec",
        serving_mode="single_stream",
        workloads=[workload],
        trials=1,
        contract=bce.HARDWARE_CONTRACTS["rtx3050-6gb"],
        corpus_sha256=CORPUS,
    )

    assert receipts and all(r["corpus_sha256"] == CORPUS for r in receipts)
    treatment = [dict(r, spec_mode="hybrid") for r in receipts]
    assert bce.pair_validated_trials(receipts, treatment, corpus_sha256=CORPUS)["status"] == "ok"
    assert pair(receipts, treatment, corpus_sha256="b" * 64)["status"] == "N/A"


def test_bench_workload_summary_ignores_failed_and_nonfinite_trials():
    runs = [
        {"ok": True, "tps": 10.0, "e2e_tps": 10.0, "ttft_s": 1.0, "prefill_ssd_mb": 2.0, "decode_ssd_mb": 1.0},
        {"ok": True, "tps": 20.0, "e2e_tps": 20.0, "ttft_s": 3.0, "prefill_ssd_mb": None, "decode_ssd_mb": 3.0},
        {"ok": False, "tps": 1000.0, "e2e_tps": 1000.0, "ttft_s": 0.1, "prefill_ssd_mb": 0.1, "decode_ssd_mb": 0.1},
        {"ok": True, "tps": float("inf"), "e2e_tps": 20.0, "ttft_s": 2.0, "prefill_ssd_mb": 4.0, "decode_ssd_mb": 2.0},
    ]

    summary = bw.summarize_valid_trials(runs)

    assert summary["tps_median"] == 15.0
    assert summary["ttft_median_s"] == 2.0
    assert summary["prefill_ssd_median_mb"] == 3.0
    assert summary["metric_counts"]["tps"] == 2
    assert summary["metric_counts"]["prefill_ssd_mb"] == 2
    assert summary["pass_rate"] == "3/4"

    empty = bw.summarize_valid_trials([{"ok": False, "tps": 5.0}])
    assert empty["tps_median"] is None
    assert empty["metric_counts"]["tps"] == 0
    assert empty["pass_rate"] == "0/1"
