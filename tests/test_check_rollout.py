#!/usr/bin/env python3
"""Focused tests for the offline rollout preflight (scripts/check_rollout.py)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_rollout as cr  # noqa: E402


def _release(tmp_path: Path, revision: str = "v1", digest: str | None = None) -> tuple[Path, str]:
    target = tmp_path / "releases" / revision
    target.mkdir(parents=True)
    binary = target / "zako-worker"
    binary.write_bytes(f"#!/bin/sh\necho {revision}\n".encode())
    binary.chmod(0o755)
    sha = hashlib.sha256(binary.read_bytes()).hexdigest()
    (target / "SHA256").write_text((digest or sha) + "\n")
    (target / "REVISION").write_text(revision + "\n")
    return target, sha


def _evidence() -> dict:
    rollback_checks = {
        key: {"passed": True}
        for key in cr.REQUIRED_ROLLBACK_CHECKS
    }
    rollback_checks["gdn_ple_kv_qsa_rollback"] = {
        "passed": True,
        "modes": {"hybrid": {"exact_match": True, "diffs": 0}},
    }
    rollback_checks["prefix_cache_multi_turn_reuse"] = {
        "passed": True,
        "cases": {
            "nospec_repeat": {
                "exact_match": True,
                "diffs": 0,
                "prompt_len": 128,
                "warm_cached_tokens": 128,
                "cache_hit_observed": True,
            }
        },
    }
    return {
        "schema": cr.EVIDENCE_SCHEMA,
        "schema_version": 1,
        "dry_run": False,
        "hardware_profile": "sm_86",
        "corpus_sha256": "a" * 64,
        "spec_modes": ["nospec", "hybrid"],
        "gates": {
            "greedy_parity": {
                "gate": "greedy_parity",
                "corpus": {"case_count": 3, "verified": True},
                "modes": {
                    "hybrid": {
                        "total_diffs": 0,
                        "cases": {"short": {"exact_match": True}, "long": {"exact_match": True}},
                        "passed": True,
                    }
                },
                "documented_exceptions": [],
                "passed": True,
                "failures": [],
            },
            "statistical_equivalence": {
                "gate": "statistical_equivalence",
                "config": {
                    "delta_tvd": 0.10,
                    "delta_entropy": 0.25,
                    "alpha": 0.05,
                    "min_power": 0.80,
                    "max_cramers_v": 0.12,
                },
                "modes": {
                    "hybrid": {
                        "status": "EQUIVALENT",
                        "equivalent": True,
                        "tvd_pool": 0.02,
                        "tvd_bootstrap": {"ci90": [0.01, 0.03]},
                        "tvd_power": {"achieved_power": 0.92},
                        "tvd_power_step1": {"achieved_power": 0.88},
                        "chi2_g_pool": {"cramers_v": 0.02},
                        "tost_entropy": {"status": "EQUIVALENT"},
                        "tost_length": {"status": "EQUIVALENT"},
                        "diversity": {"ok": True},
                        "reasons": [],
                    }
                },
                "passed": True,
                "failures": [],
            },
            "rollback_edge_cases": {
                "gate": "rollback_edge_cases",
                "checks": rollback_checks,
                "passed": True,
                "failures": [],
            },
            "task_quality": {
                "gate": "task_quality",
                "min_pass_rate": 1.0,
                "modes": {
                    "nospec": {"pass_rate": 1.0, "passed_cases": 4, "total_cases": 4, "passed": True},
                    "hybrid": {"pass_rate": 1.0, "passed_cases": 4, "total_cases": 4, "passed": True},
                },
                "passed": True,
                "failures": [],
            },
            "resource_and_fallback": {
                "gate": "resource_and_fallback",
                "contract": {
                    "profile": "sm_86",
                    "max_vram_cap_mb": 5050.0,
                    "max_ram_cap_mb": 10000.0,
                    "max_cpu_threads": 8,
                    "unified_memory": False,
                },
                "telemetry": {
                    "gpu_samples": 10,
                    "ram_samples": 10,
                    "vram_peak_mib": 1000.0,
                    "ram_peak_mib": 2000.0,
                    "cpu_threads": 8,
                    "oom_events": 0,
                    "crashes": 0,
                    "silent_fallbacks": 0,
                },
                "passed": True,
                "failures": [],
            },
        },
        "passed": True,
        "failures": [],
        "exit_code": 0,
    }


def _run(tmp_path: Path, baseline: dict | None = None, candidate: dict | None = None, **kwargs):
    release, _ = _release(tmp_path)
    return cr.check_rollout(
        baseline or _evidence(),
        candidate or _evidence(),
        rollback_ref=str(release),
        **kwargs,
    )


def test_preflight_passes_for_matching_evidence(tmp_path):
    report = _run(tmp_path)
    assert report["passed"] is True, report["failures"]
    assert report["exit_code"] == 0
    assert report["rollback"]["revision"] == "v1"
    assert report["rollback"]["sha256"]


def test_rejects_missing_gate(tmp_path):
    candidate = _evidence()
    del candidate["gates"]["task_quality"]
    report = _run(tmp_path, candidate=candidate)
    assert report["passed"] is False
    assert any("candidate.gates.task_quality" in f for f in report["failures"])


def test_rejects_missing_metric(tmp_path):
    candidate = _evidence()
    del candidate["gates"]["statistical_equivalence"]["modes"]["hybrid"]["tvd_power"]
    report = _run(tmp_path, candidate=candidate)
    assert report["passed"] is False
    assert any("statistical.hybrid.power" in f for f in report["failures"])


def test_rejects_correctness_failure_even_if_gate_claims_pass(tmp_path):
    candidate = _evidence()
    candidate["gates"]["greedy_parity"]["modes"]["hybrid"]["cases"]["long"] = {"exact_match": False}
    report = _run(tmp_path, candidate=candidate)
    assert report["passed"] is False
    assert any("greedy.hybrid.cases" in f for f in report["failures"])


def test_rejects_failed_candidate_gate(tmp_path):
    candidate = _evidence()
    candidate["gates"]["rollback_edge_cases"]["passed"] = False
    candidate["gates"]["rollback_edge_cases"]["failures"] = ["state corruption"]
    report = _run(tmp_path, candidate=candidate)
    assert report["passed"] is False
    assert any("candidate.gates.rollback_edge_cases.passed" in f for f in report["failures"])


def test_rejects_missing_rollback_ref(tmp_path):
    report = cr.check_rollout(_evidence(), _evidence(), rollback_ref=None, deploy_root=str(tmp_path / "empty"))
    assert report["passed"] is False
    assert any("rollback.ref" in f for f in report["failures"])


def test_rejects_rollback_digest_mismatch(tmp_path):
    release, _ = _release(tmp_path, digest="0" * 64)
    report = cr.check_rollout(_evidence(), _evidence(), rollback_ref=str(release))
    assert report["passed"] is False
    assert any("rollback.sha256_match" in f for f in report["failures"])


def test_rollback_ref_can_come_from_deploy_previous(tmp_path):
    release, sha = _release(tmp_path)
    deploy_root = tmp_path / "deploy"
    deploy_root.mkdir()
    (deploy_root / "previous").write_text(str(release) + "\n")
    report = cr.check_rollout(_evidence(), _evidence(), deploy_root=str(deploy_root))
    assert report["passed"] is True, report["failures"]
    assert report["rollback"]["sha256"] == sha


def test_rejects_loosened_statistical_thresholds(tmp_path):
    candidate = _evidence()
    candidate["gates"]["statistical_equivalence"]["config"]["delta_tvd"] = 0.50
    report = _run(tmp_path, candidate=candidate)
    assert report["passed"] is False
    assert any("statistical.config.delta_tvd" in f for f in report["failures"])


def test_rejects_quality_regression(tmp_path):
    candidate = _evidence()
    candidate["gates"]["task_quality"]["modes"]["hybrid"]["pass_rate"] = 0.5
    report = _run(tmp_path, candidate=candidate)
    assert report["passed"] is False
    assert any("quality.hybrid.no_regression" in f for f in report["failures"])


def test_rejects_resource_regression_and_runtime_events(tmp_path):
    candidate = _evidence()
    telemetry = candidate["gates"]["resource_and_fallback"]["telemetry"]
    telemetry["vram_peak_mib"] = 1200.0
    telemetry["oom_events"] = 1
    report = _run(tmp_path, candidate=candidate)
    assert report["passed"] is False
    assert any("resource.vram_peak_mib.no_regression" in f for f in report["failures"])
    assert any("candidate.resource.oom_events" in f for f in report["failures"])


def test_cli_exit_codes_and_json_output(tmp_path, capsys):
    release, _ = _release(tmp_path)
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    baseline.write_text(json.dumps(_evidence()))
    candidate.write_text(json.dumps(_evidence()))
    out = tmp_path / "report.json"

    assert cr.main([
        "--baseline", str(baseline),
        "--candidate", str(candidate),
        "--rollback-ref", str(release),
        "--json-out", str(out),
        "--quiet",
    ]) == 0
    assert json.loads(out.read_text())["passed"] is True

    bad = _evidence()
    bad["gates"]["task_quality"]["passed"] = False
    candidate.write_text(json.dumps(bad))
    assert cr.main([
        "--baseline", str(baseline),
        "--candidate", str(candidate),
        "--rollback-ref", str(release),
        "--quiet",
    ]) == 1
    assert cr.main(["--baseline", str(tmp_path / "nope.json"), "--candidate", str(candidate)]) == 2


def test_rejects_dry_run_or_unclear_run_mode(tmp_path):
    release, _ = _release(tmp_path)
    for field in ("baseline", "candidate"):
        for value in (True, "false", None):
            docs = {"baseline": _evidence(), "candidate": _evidence()}
            docs[field]["dry_run"] = value
            report = cr.check_rollout(docs["baseline"], docs["candidate"], rollback_ref=str(release))
            assert report["passed"] is False
            assert any(f"{field}.dry_run" in f for f in report["failures"])
        docs = {"baseline": _evidence(), "candidate": _evidence()}
        del docs[field]["dry_run"]
        report = cr.check_rollout(docs["baseline"], docs["candidate"], rollback_ref=str(release))
        assert report["passed"] is False
        assert any(f"{field}.dry_run" in f for f in report["failures"])


def test_rejects_missing_or_insane_prefix_cache_hit(tmp_path):
    release, _ = _release(tmp_path)
    mutations = (
        lambda case: case.update(warm_cached_tokens=0),
        lambda case: case.update(warm_cached_tokens=129),
        lambda case: case.update(cache_hit_observed=False),
        lambda case: case.pop("warm_cached_tokens"),
    )
    for mutate in mutations:
        candidate = _evidence()
        case = candidate["gates"]["rollback_edge_cases"]["checks"]["prefix_cache_multi_turn_reuse"]["cases"]["nospec_repeat"]
        mutate(case)
        report = cr.check_rollout(_evidence(), candidate, rollback_ref=str(release))
        assert report["passed"] is False
        assert any("candidate.prefix_cache.hit" in f for f in report["failures"])
