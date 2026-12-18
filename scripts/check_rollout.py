#!/usr/bin/env python3
"""Offline promotion preflight for Zako rollouts.

Compares a candidate ``verify_equivalence_gates.py`` evidence document against a
baseline and validates the deploy rollback target.  No engine, GPU or network is
touched, so the check is safe to run before staging a release.

Evidence format (existing): ``zako.equivalence_gates.result`` v1 with a ``gates``
mapping of ``greedy_parity``, ``statistical_equivalence``,
``rollback_edge_cases``, ``task_quality`` and ``resource_and_fallback``.

Rollback reference: a staged release directory in the ``deploy-worker.sh``
layout (``zako-worker`` + ``SHA256`` + ``REVISION``).  It may be supplied with
``--rollback-ref``, recorded in the candidate evidence as
``"rollback": {"ref": ..., "sha256": ..., "revision": ...}``, or discovered from
``$ZAKO_DEPLOY_ROOT/previous``.

Exit codes: 0 = promote, 1 = reject, 2 = usage or unreadable input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

EVIDENCE_SCHEMA = "zako.equivalence_gates.result"
EVIDENCE_SCHEMA_VERSION = 1
REPORT_SCHEMA = "zako.rollout_preflight.result"

REQUIRED_GATES = (
    "greedy_parity",
    "statistical_equivalence",
    "rollback_edge_cases",
    "task_quality",
    "resource_and_fallback",
)
REQUIRED_ROLLBACK_CHECKS = (
    "gdn_ple_kv_qsa_rollback",
    "prefix_cache_multi_turn_reuse",
    "prefill_chunk_boundaries",
    "long_context_budget_cap",
    "mid_stream_cancellation_recovery",
    "sampling_presets",
)
REQUIRED_TELEMETRY = (
    "vram_peak_mib",
    "ram_peak_mib",
    "cpu_threads",
    "oom_events",
    "crashes",
    "silent_fallbacks",
)

_MISSING = object()


def _get(doc: Any, dotted: str) -> Any:
    cur = doc
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return _MISSING
    return cur


def _num(doc: Any, dotted: str) -> Optional[float]:
    value = _get(doc, dotted)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _count(doc: Any, dotted: str) -> Optional[int]:
    number = _num(doc, dotted)
    if number is None or number < 0 or not number.is_integer():
        return None
    return int(number)


def _is_sha256(value: Optional[str]) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value.lower())
    )


def _text(doc: Any, dotted: str) -> Optional[str]:
    value = _get(doc, dotted)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


class Preflight:
    def __init__(self) -> None:
        self.checks: List[Dict[str, Any]] = []
        self.failures: List[str] = []

    def check(self, name: str, ok: bool, detail: str) -> bool:
        self.checks.append({"check": name, "passed": bool(ok), "detail": detail})
        if not ok:
            self.failures.append(f"{name}: {detail}")
        return ok


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON number {value!r} is not valid evidence")


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh, parse_constant=_reject_json_constant)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_evidence_header(pf: Preflight, label: str, doc: Any) -> None:
    if not isinstance(doc, dict):
        pf.check(f"{label}.document", False, "evidence must be a JSON object")
        return
    pf.check(
        f"{label}.schema",
        _text(doc, "schema") == EVIDENCE_SCHEMA,
        f"expected {EVIDENCE_SCHEMA!r}, got {_get(doc, 'schema')!r}",
    )
    version = _get(doc, "schema_version")
    pf.check(
        f"{label}.schema_version",
        isinstance(version, int) and not isinstance(version, bool) and version == EVIDENCE_SCHEMA_VERSION,
        f"expected {EVIDENCE_SCHEMA_VERSION}, got {version!r}",
    )
    pf.check(f"{label}.passed", _get(doc, "passed") is True, f"passed={_get(doc, 'passed')!r}")
    failures = _get(doc, "failures")
    pf.check(
        f"{label}.failures",
        isinstance(failures, list) and not failures,
        f"failures={failures!r}",
    )
    dry_run = _get(doc, "dry_run")
    detail = (
        f"dry_run={dry_run!r}; promotion requires a live (non-dry-run) run"
        if dry_run is not _MISSING
        else "missing dry_run flag; promotion requires a live (non-dry-run) run"
    )
    pf.check(f"{label}.dry_run", isinstance(dry_run, bool) and dry_run is False, detail)


def _check_gate_headers(pf: Preflight, baseline: Any, candidate: Any) -> None:
    for gate in REQUIRED_GATES:
        for label, doc in (("baseline", baseline), ("candidate", candidate)):
            value = _get(doc, f"gates.{gate}")
            if not isinstance(value, dict):
                pf.check(f"{label}.gates.{gate}", False, "missing required gate evidence")
                continue
            pf.check(f"{label}.gates.{gate}.id", value.get("gate") == gate, f"gate={value.get('gate')!r}")
            pf.check(f"{label}.gates.{gate}.passed", value.get("passed") is True, f"passed={value.get('passed')!r}")
            failures = value.get("failures")
            pf.check(
                f"{label}.gates.{gate}.failures",
                isinstance(failures, list) and not failures,
                f"failures={failures!r}",
            )


def _mode_set(value: Any) -> Optional[set]:
    if not isinstance(value, list) or not value:
        return None
    if any(not isinstance(mode, str) or not mode for mode in value):
        return None
    if len(set(value)) != len(value):
        return None
    return set(value)


def _check_identity(pf: Preflight, baseline: Any, candidate: Any) -> None:
    for key in ("hardware_profile", "corpus_sha256"):
        b, c = _text(baseline, key), _text(candidate, key)
        ok = b is not None and b == c
        if key == "corpus_sha256":
            ok = ok and _is_sha256(b)
        pf.check(
            f"identity.{key}",
            ok,
            f"baseline={b!r} candidate={c!r}",
        )
    b_modes, c_modes = _get(baseline, "spec_modes"), _get(candidate, "spec_modes")
    b_set, c_set = _mode_set(b_modes), _mode_set(c_modes)
    pf.check(
        "identity.spec_modes",
        b_set is not None and c_set is not None and "nospec" in b_set and b_set == c_set,
        f"baseline={sorted(b_set) if b_set else b_modes!r} candidate={sorted(c_set) if c_set else c_modes!r}",
    )
    b_contract = _get(baseline, "gates.resource_and_fallback.contract")
    c_contract = _get(candidate, "gates.resource_and_fallback.contract")
    pf.check(
        "identity.contract",
        isinstance(b_contract, dict) and isinstance(c_contract, dict) and b_contract == c_contract,
        f"baseline={b_contract!r} candidate={c_contract!r}",
    )
    for label, doc in (("baseline", baseline), ("candidate", candidate)):
        contract = _get(doc, "gates.resource_and_fallback.contract")
        profile = _text(doc, "hardware_profile")
        pf.check(
            f"identity.{label}.profile",
            isinstance(contract, dict) and profile is not None and profile == contract.get("profile"),
            f"hardware_profile={profile!r} contract_profile={contract.get('profile') if isinstance(contract, dict) else None!r}",
        )
        top_contract = _get(doc, "contract")
        if top_contract is not _MISSING:
            pf.check(
                f"identity.{label}.contract",
                top_contract == contract,
                "top-level contract disagrees with resource gate contract",
            )


def _common_modes(pf: Preflight, gate: str, baseline: Any, candidate: Any) -> List[str]:
    b_modes = _get(baseline, f"gates.{gate}.modes")
    c_modes = _get(candidate, f"gates.{gate}.modes")
    b_keys = set(b_modes) if isinstance(b_modes, dict) else set()
    c_keys = set(c_modes) if isinstance(c_modes, dict) else set()
    pf.check(f"{gate}.modes", bool(b_keys) and bool(c_keys), f"baseline={sorted(b_keys)} candidate={sorted(c_keys)}")
    missing = sorted(b_keys - c_keys)
    pf.check(f"{gate}.modes.complete", not missing, f"missing candidate modes {missing}" if missing else "all baseline modes present")
    unexpected = sorted(c_keys - b_keys)
    pf.check(f"{gate}.modes.unexpected", not unexpected, f"unexpected candidate modes {unexpected}" if unexpected else "no extra modes")
    return sorted(b_keys & c_keys)


def _check_greedy(pf: Preflight, baseline: Any, candidate: Any) -> None:
    for label, doc in (("baseline", baseline), ("candidate", candidate)):
        cases = _count(doc, "gates.greedy_parity.corpus.case_count")
        pf.check(f"{label}.greedy.corpus", cases is not None and cases > 0, f"case_count={cases}")
        pf.check(
            f"{label}.greedy.corpus_verified",
            _get(doc, "gates.greedy_parity.corpus.verified") is True,
            f"verified={_get(doc, 'gates.greedy_parity.corpus.verified')!r}",
        )
    for mode in _common_modes(pf, "greedy_parity", baseline, candidate):
        base = _get(baseline, f"gates.greedy_parity.modes.{mode}")
        cand = _get(candidate, f"gates.greedy_parity.modes.{mode}")
        b_diffs = _count(base, "total_diffs")
        c_diffs = _count(cand, "total_diffs")
        pf.check(f"greedy.{mode}.total_diffs", c_diffs is not None and b_diffs is not None, f"baseline={b_diffs} candidate={c_diffs}")
        pf.check(
            f"greedy.{mode}.no_regression",
            b_diffs is not None and c_diffs is not None and c_diffs <= b_diffs,
            f"candidate total_diffs={c_diffs} baseline={b_diffs}",
        )
        cases = _get(cand, "cases")
        if isinstance(cases, dict) and cases:
            bad_cases = sorted(k for k, v in cases.items() if not (isinstance(v, dict) and v.get("exact_match") is True))
            pf.check(
                f"greedy.{mode}.cases",
                not bad_cases,
                f"non-parity cases={bad_cases[:5]}" if bad_cases else "all cases exact",
            )
        else:
            pf.check(f"greedy.{mode}.cases", False, f"cases={cases!r} (expected non-empty mapping)")

    b_exc = _get(baseline, "gates.greedy_parity.documented_exceptions")
    c_exc = _get(candidate, "gates.greedy_parity.documented_exceptions")
    b_n = len(b_exc) if isinstance(b_exc, list) else None
    c_n = len(c_exc) if isinstance(c_exc, list) else None
    pf.check(
        "greedy.documented_exceptions",
        b_n is not None and c_n is not None and c_n <= b_n,
        f"candidate={c_n} baseline={b_n}",
    )


def _check_statistical(pf: Preflight, baseline: Any, candidate: Any) -> None:
    for key in ("delta_tvd", "delta_entropy", "alpha", "min_power", "max_cramers_v"):
        b = _num(baseline, f"gates.statistical_equivalence.config.{key}")
        c = _num(candidate, f"gates.statistical_equivalence.config.{key}")
        pf.check(f"statistical.config.{key}", b is not None and b == c, f"baseline={b} candidate={c}")
    delta = _num(candidate, "gates.statistical_equivalence.config.delta_tvd")
    delta_entropy = _num(candidate, "gates.statistical_equivalence.config.delta_entropy")
    alpha = _num(candidate, "gates.statistical_equivalence.config.alpha")
    min_power = _num(candidate, "gates.statistical_equivalence.config.min_power")
    max_v = _num(candidate, "gates.statistical_equivalence.config.max_cramers_v")
    pf.check("statistical.config.delta_tvd.sane", delta is not None and 0 < delta <= 1, f"delta_tvd={delta}")
    pf.check(
        "statistical.config.delta_entropy.sane",
        delta_entropy is not None and delta_entropy > 0,
        f"delta_entropy={delta_entropy}",
    )
    pf.check("statistical.config.alpha.sane", alpha is not None and 0 < alpha < 1, f"alpha={alpha}")
    pf.check(
        "statistical.config.min_power.sane",
        min_power is not None and 0 < min_power <= 1,
        f"min_power={min_power}",
    )
    pf.check(
        "statistical.config.max_cramers_v.sane",
        max_v is not None and 0 <= max_v <= 1,
        f"max_cramers_v={max_v}",
    )
    for mode in _common_modes(pf, "statistical_equivalence", baseline, candidate):
        base = _get(baseline, f"gates.statistical_equivalence.modes.{mode}")
        cand = _get(candidate, f"gates.statistical_equivalence.modes.{mode}")
        pf.check(f"statistical.{mode}.status", _text(cand, "status") == "EQUIVALENT", f"status={_get(cand, 'status')!r}")
        pf.check(f"statistical.{mode}.equivalent", _get(cand, "equivalent") is True, f"equivalent={_get(cand, 'equivalent')!r}")
        reasons = _get(cand, "reasons")
        pf.check(f"statistical.{mode}.reasons", isinstance(reasons, list) and not reasons, f"reasons={reasons!r}")

        b_tvd, c_tvd = _num(base, "tvd_pool"), _num(cand, "tvd_pool")
        pf.check(
            f"statistical.{mode}.tvd_pool",
            c_tvd is not None and 0.0 <= c_tvd <= 1.0,
            f"tvd_pool={c_tvd}",
        )
        pf.check(
            f"statistical.{mode}.tvd_within_bound",
            c_tvd is not None and delta is not None and c_tvd <= delta,
            f"tvd_pool={c_tvd} delta_tvd={delta}",
        )
        pf.check(
            f"statistical.{mode}.tvd_no_regression",
            b_tvd is not None and c_tvd is not None and c_tvd <= b_tvd + 1e-9,
            f"candidate={c_tvd} baseline={b_tvd}",
        )
        lower = _num(cand, "tvd_bootstrap.ci90.0")
        upper = _num(cand, "tvd_bootstrap.ci90.1")
        pf.check(
            f"statistical.{mode}.tvd_ci",
            lower is not None and upper is not None and 0.0 <= lower <= upper <= 1.0
            and upper > 0.0
            and delta is not None and upper <= delta,
            f"ci90={[lower, upper]} delta_tvd={delta}",
        )
        power = _num(cand, "tvd_power.achieved_power")
        b_power = _num(base, "tvd_power.achieved_power")
        pf.check(
            f"statistical.{mode}.power",
            power is not None and 0.0 <= power <= 1.0 and min_power is not None and power >= min_power,
            f"achieved_power={power} min_power={min_power}",
        )
        pf.check(
            f"statistical.{mode}.power_no_regression",
            b_power is not None and power is not None and power + 1e-9 >= b_power,
            f"candidate={power} baseline={b_power}",
        )
        step1_power = _num(cand, "tvd_power_step1.achieved_power")
        pf.check(
            f"statistical.{mode}.step1_power",
            step1_power is not None and 0.0 <= step1_power <= 1.0
            and min_power is not None and step1_power >= min_power,
            f"achieved_power={step1_power} min_power={min_power}",
        )
        cramers = _num(cand, "chi2_g_pool.cramers_v")
        pf.check(
            f"statistical.{mode}.cramers_v",
            cramers is not None and 0.0 <= cramers <= 1.0 and (max_v is None or cramers <= max_v),
            f"cramers_v={cramers} max={max_v}",
        )
        entropy_status = _text(cand, "tost_entropy.status")
        pf.check(
            f"statistical.{mode}.tost_entropy",
            entropy_status == "EQUIVALENT",
            f"status={entropy_status!r}",
        )
        length_status = _text(cand, "tost_length.status")
        pf.check(
            f"statistical.{mode}.tost_length",
            length_status in ("EQUIVALENT", "INSUFFICIENT_POWER"),
            f"status={length_status!r}",
        )
        pf.check(
            f"statistical.{mode}.diversity",
            _get(cand, "diversity.ok") is True,
            f"diversity={_get(cand, 'diversity')!r}",
        )


def _check_rollback(pf: Preflight, baseline: Any, candidate: Any) -> None:
    for label, doc in (("baseline", baseline), ("candidate", candidate)):
        checks = _get(doc, "gates.rollback_edge_cases.checks")
        pf.check(f"{label}.rollback.checks", isinstance(checks, dict) and bool(checks), f"checks={type(checks).__name__}")
        for key in REQUIRED_ROLLBACK_CHECKS:
            value = _get(doc, f"gates.rollback_edge_cases.checks.{key}")
            pf.check(
                f"{label}.rollback.{key}",
                isinstance(value, dict) and value.get("passed") is True,
                f"passed={value.get('passed') if isinstance(value, dict) else None!r}",
            )
    rollback_modes = _get(candidate, "gates.rollback_edge_cases.checks.gdn_ple_kv_qsa_rollback.modes")
    pf.check(
        "candidate.rollback.modes",
        isinstance(rollback_modes, dict) and bool(rollback_modes),
        f"modes={sorted(rollback_modes) if isinstance(rollback_modes, dict) else rollback_modes!r}",
    )
    if isinstance(rollback_modes, dict):
        bad = sorted(k for k, v in rollback_modes.items() if not (isinstance(v, dict) and v.get("exact_match") is True))
        pf.check(
            "candidate.rollback.modes.exact",
            bool(rollback_modes) and not bad,
            f"non-exact modes={bad}" if bad else f"modes={sorted(rollback_modes)}",
        )
    repeat = _get(candidate, "gates.rollback_edge_cases.checks.prefix_cache_multi_turn_reuse.cases.nospec_repeat")
    cached = _get(repeat, "warm_cached_tokens") if isinstance(repeat, dict) else _MISSING
    prompt_len = _get(repeat, "prompt_len") if isinstance(repeat, dict) else _MISSING
    observed = _get(repeat, "cache_hit_observed") if isinstance(repeat, dict) else _MISSING
    exact = _get(repeat, "exact_match") if isinstance(repeat, dict) else _MISSING
    pf.check(
        "candidate.prefix_cache.repeat_exact",
        exact is True,
        f"exact_match={exact!r}",
    )
    sane_hit = (
        observed is True
        and isinstance(cached, int) and not isinstance(cached, bool)
        and isinstance(prompt_len, int) and not isinstance(prompt_len, bool)
        and 0 < cached <= prompt_len
    )
    pf.check(
        "candidate.prefix_cache.hit",
        sane_hit,
        f"cache_hit_observed={observed!r} warm_cached_tokens={cached!r} prompt_len={prompt_len!r}",
    )


def _check_quality(pf: Preflight, baseline: Any, candidate: Any) -> None:
    for mode in _common_modes(pf, "task_quality", baseline, candidate):
        b_rate = _num(baseline, f"gates.task_quality.modes.{mode}.pass_rate")
        c_rate = _num(candidate, f"gates.task_quality.modes.{mode}.pass_rate")
        total = _count(candidate, f"gates.task_quality.modes.{mode}.total_cases")
        passed = _count(candidate, f"gates.task_quality.modes.{mode}.passed_cases")
        min_rate = _num(candidate, "gates.task_quality.min_pass_rate")
        pf.check(
            f"quality.{mode}.counts",
            total is not None and total > 0 and passed is not None and passed <= total,
            f"total={total} passed={passed}",
        )
        pf.check(
            f"quality.{mode}.pass_rate",
            c_rate is not None and 0.0 <= c_rate <= 1.0,
            f"pass_rate={c_rate}",
        )
        pf.check(
            f"quality.{mode}.pass_rate_consistent",
            c_rate is not None and total is not None and total > 0 and passed is not None
            and abs(c_rate - passed / total) <= 1e-4,
            f"pass_rate={c_rate} passed={passed} total={total}",
        )
        pf.check(
            f"quality.{mode}.no_regression",
            b_rate is not None and c_rate is not None and c_rate + 1e-12 >= b_rate,
            f"candidate={c_rate} baseline={b_rate}",
        )
        pf.check(
            f"quality.{mode}.threshold",
            min_rate is not None and 0.0 <= min_rate <= 1.0
            and c_rate is not None and c_rate + 1e-12 >= min_rate,
            f"candidate={c_rate} min_pass_rate={min_rate}",
        )
    pf.check(
        "quality.nospec",
        isinstance(_get(candidate, "gates.task_quality.modes.nospec"), dict),
        "nospec reference mode present",
    )


def _check_resources(pf: Preflight, baseline: Any, candidate: Any) -> None:
    for key in ("profile", "max_vram_cap_mb", "max_ram_cap_mb", "max_cpu_threads"):
        b = _get(baseline, f"gates.resource_and_fallback.contract.{key}")
        c = _get(candidate, f"gates.resource_and_fallback.contract.{key}")
        pf.check(f"resource.contract.{key}", b is not None and b == c, f"baseline={b!r} candidate={c!r}")
    contract = _get(candidate, "gates.resource_and_fallback.contract")
    unified = isinstance(contract, dict) and contract.get("unified_memory") is True
    for key in REQUIRED_TELEMETRY:
        value = _num(candidate, f"gates.resource_and_fallback.telemetry.{key}")
        pf.check(f"candidate.resource.{key}", value is not None and value >= 0, f"{key}={value}")
    gpu = _count(candidate, "gates.resource_and_fallback.telemetry.gpu_samples")
    ram = _count(candidate, "gates.resource_and_fallback.telemetry.ram_samples")
    pf.check(
        "candidate.resource.gpu_samples",
        gpu is not None and (gpu > 0 or unified),
        f"gpu_samples={gpu} unified={unified}",
    )
    pf.check("candidate.resource.ram_samples", ram is not None and ram > 0, f"ram_samples={ram}")
    threads = _count(candidate, "gates.resource_and_fallback.telemetry.cpu_threads")
    thread_cap = _count(candidate, "gates.resource_and_fallback.contract.max_cpu_threads")
    pf.check(
        "candidate.resource.cpu_threads",
        threads is not None and threads > 0 and thread_cap is not None and threads <= thread_cap,
        f"cpu_threads={threads} cap={thread_cap}",
    )
    for key in ("oom_events", "crashes", "silent_fallbacks"):
        value = _count(candidate, f"gates.resource_and_fallback.telemetry.{key}")
        pf.check(f"candidate.resource.{key}", value == 0, f"{key}={value}")
    for key in ("vram_peak_mib", "ram_peak_mib"):
        b = _num(baseline, f"gates.resource_and_fallback.telemetry.{key}")
        c = _num(candidate, f"gates.resource_and_fallback.telemetry.{key}")
        pf.check(
            f"resource.{key}.no_regression",
            b is not None and b >= 0 and c is not None and c >= 0 and c <= b + 1.0,
            f"candidate={c} baseline={b}",
        )
    for key in ("max_vram_cap_mb", "max_ram_cap_mb"):
        cap = _num(candidate, f"gates.resource_and_fallback.contract.{key}")
        tele = _num(candidate, f"gates.resource_and_fallback.telemetry.{'vram_peak_mib' if key == 'max_vram_cap_mb' else 'ram_peak_mib'}")
        pf.check(
            f"resource.{key}.bound",
            cap is not None and cap > 0 and tele is not None and 0 <= tele <= cap,
            f"peak={tele} cap={cap}",
        )
    pct = _num(candidate, "gates.resource_and_fallback.telemetry.vram_peak_pct")
    pct_cap = _num(candidate, "gates.resource_and_fallback.contract.vram_cap_pct")
    if pct is not None:
        pf.check(
            "candidate.resource.vram_peak_pct",
            pct_cap is not None and 0 <= pct <= pct_cap,
            f"vram_peak_pct={pct} cap={pct_cap}",
        )
    if unified:
        vram = _num(candidate, "gates.resource_and_fallback.telemetry.vram_peak_mib")
        ram_peak = _num(candidate, "gates.resource_and_fallback.telemetry.ram_peak_mib")
        combined = _num(candidate, "gates.resource_and_fallback.telemetry.combined_peak_mib")
        ledger = _num(candidate, "gates.resource_and_fallback.telemetry.ledger_vram_peak_mib")
        vram_na = _get(candidate, "gates.resource_and_fallback.telemetry.unified_vram_na") is True
        if combined is None:
            combined = max(ram_peak or 0.0, ledger or 0.0) if vram_na else (vram or 0.0) + (ram_peak or 0.0)
        cap = _num(candidate, "gates.resource_and_fallback.contract.max_vram_cap_mb")
        components = [value for value in (vram, ram_peak, ledger) if value is not None]
        floor = max(components) if components else 0.0
        pf.check(
            "candidate.resource.unified_peak",
            cap is not None and cap > 0 and combined >= 0 and combined >= floor and combined <= cap,
            f"combined_peak={combined} components={components} cap={cap}",
        )


def _resolve_rollback_ref(
    pf: Preflight,
    candidate: Any,
    rollback_ref: Optional[str],
    deploy_root: Optional[str],
) -> Optional[str]:
    evidence_ref = _text(candidate, "rollback.ref")
    ref = rollback_ref or evidence_ref
    root = Path(deploy_root).expanduser() if deploy_root else None
    if not ref and root is not None:
        previous = root / "previous"
        if previous.is_file():
            ref = previous.read_text(encoding="utf-8").strip() or None
        pf.check("rollback.previous_record", ref is not None, f"no rollback target recorded in {previous}")
    pf.check("rollback.ref", ref is not None, "missing rollback ref (use --rollback-ref, evidence rollback.ref, or deploy previous)")
    if not ref:
        return None
    target = Path(ref).expanduser()
    if not target.is_absolute() and root is not None:
        target = root / target
    if target.is_file():
        target = Path(target.read_text(encoding="utf-8").strip()).expanduser()
    return str(target)


def _check_rollback_target(pf: Preflight, candidate: Any, ref: Optional[str]) -> Dict[str, Any]:
    if not ref:
        return {"ref": None, "revision": None, "sha256": None}
    target = Path(ref)
    pf.check("rollback.dir", target.is_dir(), f"release directory {target}")
    binary = target / "zako-worker"
    pf.check("rollback.binary", binary.is_file() and os.access(binary, os.X_OK), f"executable {binary}")
    recorded = target / "SHA256"
    revision_file = target / "REVISION"
    pf.check("rollback.sha256_file", recorded.is_file(), f"recorded digest {recorded}")
    pf.check("rollback.revision_file", revision_file.is_file(), f"recorded revision {revision_file}")
    recorded_sha = recorded.read_text(encoding="utf-8").strip() if recorded.is_file() else ""
    revision = revision_file.read_text(encoding="utf-8").strip() if revision_file.is_file() else ""
    pf.check("rollback.revision", bool(revision), f"revision={revision!r}")
    pf.check("rollback.sha256_format", len(recorded_sha) == 64 and all(ch in "0123456789abcdef" for ch in recorded_sha.lower()), f"sha256={recorded_sha!r}")
    actual = _sha256_file(binary) if binary.is_file() else ""
    pf.check("rollback.sha256_match", bool(recorded_sha) and actual == recorded_sha, f"recorded={recorded_sha} actual={actual}")
    evidence_sha = _text(candidate, "rollback.sha256")
    evidence_rev = _text(candidate, "rollback.revision")
    if evidence_sha:
        pf.check("rollback.evidence.sha256", evidence_sha == recorded_sha, f"evidence={evidence_sha} release={recorded_sha}")
    if evidence_rev:
        pf.check("rollback.evidence.revision", evidence_rev == revision, f"evidence={evidence_rev} release={revision}")
    return {"ref": str(target), "revision": revision or None, "sha256": recorded_sha or None}


def check_rollout(
    baseline: Any,
    candidate: Any,
    rollback_ref: Optional[str] = None,
    deploy_root: Optional[str] = None,
) -> Dict[str, Any]:
    pf = Preflight()
    _check_evidence_header(pf, "baseline", baseline)
    _check_evidence_header(pf, "candidate", candidate)
    if isinstance(baseline, dict) and isinstance(candidate, dict):
        _check_identity(pf, baseline, candidate)
        _check_gate_headers(pf, baseline, candidate)
        _check_greedy(pf, baseline, candidate)
        _check_statistical(pf, baseline, candidate)
        _check_rollback(pf, baseline, candidate)
        _check_quality(pf, baseline, candidate)
        _check_resources(pf, baseline, candidate)
    else:
        pf.check("evidence.object", False, "baseline and candidate must both be JSON objects")
    resolved = _resolve_rollback_ref(pf, candidate if isinstance(candidate, dict) else {}, rollback_ref, deploy_root)
    rollback = _check_rollback_target(pf, candidate if isinstance(candidate, dict) else {}, resolved)
    return {
        "schema": REPORT_SCHEMA,
        "schema_version": 1,
        "baseline": {
            "hardware_profile": _text(baseline, "hardware_profile") if isinstance(baseline, dict) else None,
            "corpus_sha256": _text(baseline, "corpus_sha256") if isinstance(baseline, dict) else None,
        },
        "candidate": {
            "hardware_profile": _text(candidate, "hardware_profile") if isinstance(candidate, dict) else None,
            "corpus_sha256": _text(candidate, "corpus_sha256") if isinstance(candidate, dict) else None,
        },
        "rollback": rollback,
        "checks": pf.checks,
        "passed": not pf.failures,
        "failures": pf.failures,
        "exit_code": 0 if not pf.failures else 1,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Offline rollout promotion preflight (no engine/GPU access).")
    ap.add_argument("--baseline", required=True, help="Baseline equivalence-gate evidence JSON")
    ap.add_argument("--candidate", required=True, help="Candidate equivalence-gate evidence JSON")
    ap.add_argument("--rollback-ref", default="", help="Staged release directory with zako-worker, SHA256 and REVISION")
    ap.add_argument(
        "--deploy-root",
        default=os.environ.get("ZAKO_DEPLOY_ROOT", ""),
        help="Deploy root; its 'previous' file supplies the rollback ref when omitted",
    )
    ap.add_argument("--json-out", default="", help="Optional path for the machine-readable report")
    ap.add_argument("--quiet", action="store_true", help="Do not print the JSON report to stdout")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        baseline = _load_json(Path(args.baseline))
        candidate = _load_json(Path(args.candidate))
    except (OSError, ValueError) as exc:
        print(f"check-rollout: cannot read evidence: {exc}", file=sys.stderr)
        return 2
    report = check_rollout(
        baseline,
        candidate,
        rollback_ref=args.rollback_ref or None,
        deploy_root=args.deploy_root or None,
    )
    rendered = json.dumps(report, indent=2)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered + "\n", encoding="utf-8")
    if not args.quiet:
        print(rendered)
    return int(report["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
