"""Unit tests for benchmarks/bench_aba_kv_drift.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_aba_kv_drift as harness


def _turn(idx: int, tokens: list[str], top_lp: list[dict[str, float]] | None = None) -> harness.TurnOutput:
    steps = []
    for i, tok in enumerate(tokens):
        tmap = top_lp[i] if top_lp is not None else {tok: -0.1, "alt": -2.5}
        steps.append(harness.StepLogprobs(token=tok, logprob=tmap[tok], top_logprobs=tmap))
    return harness.TurnOutput(
        turn_index=idx,
        tokens=tuple(tokens),
        text=" ".join(tokens),
        latency_ms=50.0,
        step_logprobs=tuple(steps),
    )


def test_aba_timing_passes_within_drift_and_computes_speedup() -> None:
    res = harness.evaluate_aba_timing(
        a1_ms=[100.0, 101.0, 99.0],
        b_ms=[80.0, 81.0, 79.0],
        a2_ms=[101.0, 102.0, 100.0],
        drift_threshold=0.03,
    )
    assert res.drift_passed is True
    assert res.drift_ratio == pytest.approx(0.01, abs=1e-6)
    assert res.a_pooled_median_ms == pytest.approx(100.5, abs=1e-6)
    assert res.speedup_ratio == pytest.approx(100.5 / 80.0, abs=1e-6)
    assert res.delta_pct < 0.0


def test_aba_timing_fails_when_a2_drifts_above_threshold() -> None:
    res = harness.evaluate_aba_timing(
        a1_ms=[100.0, 100.0, 100.0],
        b_ms=[85.0, 85.0, 85.0],
        a2_ms=[105.0, 105.0, 105.0],
        drift_threshold=0.03,
    )
    assert res.drift_passed is False
    assert res.drift_ratio == pytest.approx(0.05, abs=1e-6)


@pytest.mark.parametrize("cand_kv", ["fp4", "turbo4", "nvfp4"])
@pytest.mark.parametrize("ref_kv", ["fp8", "bf16"])
def test_validate_kv_modes_accepts_supported_modes(ref_kv: str, cand_kv: str) -> None:
    harness.validate_kv_modes(ref_kv, cand_kv)


def test_validate_kv_modes_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError):
        harness.validate_kv_modes("fp8", "int2")
    with pytest.raises(ValueError):
        harness.validate_kv_modes("fp4", "turbo4")


def test_aod_detects_increasing_multiturn_divergence_slope_and_kl_tvd() -> None:
    ref = [
        _turn(0, ["a", "b", "c", "d"]),
        _turn(1, ["e", "f", "g", "h"]),
        _turn(2, ["i", "j", "k", "l"]),
    ]
    # Turn 0 matches 100%, turn 1 diverges 25%, turn 2 diverges 50%
    cand = [
        _turn(0, ["a", "b", "c", "d"]),
        _turn(1, ["e", "f", "g", "X"]),
        _turn(2, ["i", "j", "Y", "Z"]),
    ]
    gates = harness.GateConfig(max_divergence_slope=0.10, max_mean_divergence=0.20)
    summary = harness.evaluate_aod(ref, cand, "fp8", "turbo4", gates)

    assert summary.exact_prefix_rate == pytest.approx(1.0 / 3.0)
    assert summary.mean_divergence_rate == pytest.approx(0.25)
    assert summary.divergence_slope_per_turn == pytest.approx(0.25)
    assert summary.mean_kl is not None and summary.mean_kl > 0.0
    assert summary.mean_tvd is not None and 0.0 < summary.mean_tvd <= 1.0
    assert summary.passed is False
    assert len(summary.failures) == 2


def test_cli_dry_run_pass_and_inject_drift_fail(tmp_path: Path) -> None:
    out_ok = tmp_path / "ok.json"
    rc_ok = harness.main(["--dry-run", "--ref-kv", "fp8", "--cand-kv", "nvfp4", "--json-out", str(out_ok)])
    assert rc_ok == 0
    doc = json.loads(out_ok.read_text(encoding="utf-8"))
    assert doc["schema_version"] == harness.SCHEMA_VERSION
    assert doc["overall_passed"] is True
    assert doc["aod"]["num_turns"] == 4

    rc_fail = harness.main(["--dry-run", "--inject-drift", "--drift-threshold", "0.03"])
    assert rc_fail == 1


def test_cli_fixture_mode_and_invalid_kv_exit_code(tmp_path: Path) -> None:
    fixture = {
        "timings": {"a1_ms": [10.0, 10.2], "b_ms": [9.0, 9.1], "a2_ms": [10.1, 10.2]},
        "reference_turns": [
            {"turn_index": 0, "tokens": ["hi", "there"], "text": "hi there", "latency_ms": 10.0},
            {"turn_index": 1, "tokens": ["ok"], "text": "ok", "latency_ms": 10.0},
        ],
        "candidate_turns": [
            {"turn_index": 0, "tokens": ["hi", "there"], "text": "hi there", "latency_ms": 9.0},
            {"turn_index": 1, "tokens": ["ok"], "text": "ok", "latency_ms": 9.0},
        ],
    }
    fp = tmp_path / "fixture.json"
    fp.write_text(json.dumps(fixture), encoding="utf-8")
    assert harness.main(["--fixture", str(fp), "--cand-kv", "fp4"]) == 0
    assert harness.main(["--dry-run", "--cand-kv", "bad_mode"]) == 2


def test_warmup_flag_behavior(monkeypatch, tmp_path):
    calls = []

    def fake_query(url, model, messages, max_new, top_k, api_key, timeout_s):
        calls.append(url)
        return harness.TurnOutput(turn_index=0, tokens=("a", "b"), text="a b", latency_ms=10.0, step_logprobs=())

    monkeypatch.setattr(harness, "query_openai_turn", fake_query)

    out0 = tmp_path / "w0.json"
    calls.clear()
    rc0 = harness.main(["--ref-url", "http://ref", "--cand-url", "http://cand", "--trials", "2", "--turns", "1", "--warmup", "0", "--json-out", str(out0)])
    assert rc0 == 0
    assert len(calls) == 8
    assert json.loads(out0.read_text())["warmup_trials"] == 0

    out1 = tmp_path / "w1.json"
    calls.clear()
    rc1 = harness.main(["--ref-url", "http://ref", "--cand-url", "http://cand", "--trials", "2", "--turns", "1", "--warmup", "1", "--json-out", str(out1)])
    assert rc1 == 0
    assert len(calls) == 10
    assert calls[:2] == ["http://ref", "http://cand"]
    assert json.loads(out1.read_text())["warmup_trials"] == 1
