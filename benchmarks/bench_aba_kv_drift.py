#!/usr/bin/env python3
"""Automated A-B-A Kernel + Multi-Turn KV Append-Observational Distortion Harness.

Locks in:
  1. A-B-A timing protocol (stock -> candidate -> stock) with thermal/clock drift gate.
  2. Static single-turn parity checks (greedy token match, logprob max abs diff, cosine sim).
  3. Multi-turn Append-Observational Distortion (AOD, arXiv:2612.27765) continuation-fidelity
     checks for 4-bit KV modes (fp4, turbo4, nvfp4) against fp8/bf16 reference.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

SCHEMA_VERSION = "aba_kv_drift_v1"
VALID_REF_KV_MODES = frozenset({"fp8", "bf16"})
VALID_CAND_KV_MODES = frozenset({"fp4", "turbo4", "nvfp4"})

DEFAULT_MULTI_TURN_PROMPTS: tuple[str, ...] = (
    "List three prime numbers greater than 50 and label them A, B, and C.",
    "Add 10 to B from your previous answer and state the exact sum.",
    "Multiply that sum by 2 and compare it to C.",
    "Summarize A, B, C, and the final product in one concise JSON object.",
)


# ---------------------------------------------------------------------------
# Domain Models
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StepLogprobs:
    """Top-k log-probabilities for a single generated token step."""
    token: str
    logprob: float
    top_logprobs: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class TurnOutput:
    """Captured output of a single conversation turn."""
    turn_index: int
    tokens: tuple[str, ...]
    text: str
    latency_ms: float
    step_logprobs: tuple[StepLogprobs, ...] = ()


@dataclass(frozen=True)
class AbaTimingResult:
    """Paired A-B-A timing result with thermal/clock drift gate."""
    a1_ms: tuple[float, ...]
    b_ms: tuple[float, ...]
    a2_ms: tuple[float, ...]
    a1_median_ms: float
    b_median_ms: float
    a2_median_ms: float
    a_pooled_median_ms: float
    b_p95_ms: float
    a_pooled_p95_ms: float
    drift_ratio: float
    drift_threshold: float
    drift_passed: bool
    speedup_ratio: float
    delta_pct: float


@dataclass(frozen=True)
class StaticParityResult:
    """Turn-0 static parity metrics between reference and candidate."""
    greedy_token_match_rate: float
    matched_tokens: int
    compared_tokens: int
    logprob_max_abs_diff: float | None
    logprob_cosine_sim: float | None
    passed: bool
    failures: tuple[str, ...] = ()


@dataclass(frozen=True)
class TurnAodMetrics:
    """Per-turn Append-Observational Distortion (AOD) metrics."""
    turn_index: int
    exact_prefix_match: bool
    greedy_match_rate: float
    greedy_divergence_rate: float
    mean_kl: float | None
    mean_tvd: float | None
    top1_agreement: float | None


@dataclass(frozen=True)
class AodSummary:
    """Multi-turn continuation fidelity summary across appended turns."""
    ref_kv: str
    cand_kv: str
    num_turns: int
    per_turn: tuple[TurnAodMetrics, ...]
    exact_prefix_rate: float
    mean_divergence_rate: float
    divergence_slope_per_turn: float
    mean_kl: float | None
    mean_tvd: float | None
    passed: bool
    failures: tuple[str, ...] = ()


@dataclass(frozen=True)
class GateConfig:
    drift_threshold: float = 0.03
    min_greedy_match: float = 0.90
    max_logprob_abs_diff: float | None = None
    min_cosine_sim: float | None = None
    max_mean_divergence: float | None = None
    max_divergence_slope: float | None = None
    max_mean_kl: float | None = None
    max_mean_tvd: float | None = None
    min_exact_prefix_rate: float | None = None


@dataclass(frozen=True)
class BenchmarkReport:
    schema_version: str
    mode: str
    ref_kv: str
    cand_kv: str
    timing: AbaTimingResult
    static_parity: StaticParityResult
    aod: AodSummary
    overall_passed: bool
    failures: tuple[str, ...]
    warmup_trials: int = 0


# ---------------------------------------------------------------------------
# Pure Metric & Gate Functions
# ---------------------------------------------------------------------------

def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        raise ValueError("percentile requires non-empty values")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(ordered[lo])
    frac = idx - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def evaluate_aba_timing(
    a1_ms: Sequence[float],
    b_ms: Sequence[float],
    a2_ms: Sequence[float],
    drift_threshold: float = 0.03,
) -> AbaTimingResult:
    if not a1_ms or not b_ms or not a2_ms:
        raise ValueError("A1, B, and A2 timing series must all be non-empty")
    if drift_threshold < 0.0:
        raise ValueError("drift_threshold must be >= 0")

    a1_med = float(statistics.median(a1_ms))
    b_med = float(statistics.median(b_ms))
    a2_med = float(statistics.median(a2_ms))
    if a1_med <= 0.0 or b_med <= 0.0 or a2_med <= 0.0:
        raise ValueError("timing medians must be strictly positive")

    pooled_a = list(a1_ms) + list(a2_ms)
    a_med = float(statistics.median(pooled_a))
    drift_ratio = abs(a2_med - a1_med) / a1_med
    drift_passed = drift_ratio <= drift_threshold
    speedup_ratio = a_med / b_med
    delta_pct = ((b_med - a_med) / a_med) * 100.0

    return AbaTimingResult(
        a1_ms=tuple(float(x) for x in a1_ms),
        b_ms=tuple(float(x) for x in b_ms),
        a2_ms=tuple(float(x) for x in a2_ms),
        a1_median_ms=a1_med,
        b_median_ms=b_med,
        a2_median_ms=a2_med,
        a_pooled_median_ms=a_med,
        b_p95_ms=percentile(b_ms, 95.0),
        a_pooled_p95_ms=percentile(pooled_a, 95.0),
        drift_ratio=drift_ratio,
        drift_threshold=drift_threshold,
        drift_passed=drift_passed,
        speedup_ratio=speedup_ratio,
        delta_pct=delta_pct,
    )


def _normalize_distribution(top_logprobs: dict[str, float]) -> dict[str, float]:
    if not top_logprobs:
        return {}
    max_lp = max(top_logprobs.values())
    raw = {tok: math.exp(lp - max_lp) for tok, lp in top_logprobs.items()}
    total = sum(raw.values())
    if total <= 0.0:
        return {}
    return {tok: val / total for tok, val in raw.items()}


def compute_step_kl_tvd(
    ref_top: dict[str, float],
    cand_top: dict[str, float],
    eps: float = 1e-12,
) -> tuple[float, float] | None:
    p = _normalize_distribution(ref_top)
    q = _normalize_distribution(cand_top)
    if not p or not q:
        return None
    support = set(p.keys()) | set(q.keys())
    # Smooth floor on missing support so KL stays finite and well-defined
    p_s = {k: p.get(k, 0.0) + eps for k in support}
    q_s = {k: q.get(k, 0.0) + eps for k in support}
    p_z = sum(p_s.values())
    q_z = sum(q_s.values())
    p_n = {k: v / p_z for k, v in p_s.items()}
    q_n = {k: v / q_z for k, v in q_s.items()}

    kl = sum(p_n[k] * math.log(p_n[k] / q_n[k]) for k in support)
    tvd = 0.5 * sum(abs(p_n[k] - q_n[k]) for k in support)
    return max(0.0, kl), max(0.0, min(1.0, tvd))


def compute_logprob_cosine_and_max_diff(
    ref_steps: Sequence[StepLogprobs],
    cand_steps: Sequence[StepLogprobs],
) -> tuple[float | None, float | None]:
    n = min(len(ref_steps), len(cand_steps))
    if n == 0:
        return None, None
    max_diff: float | None = None
    cos_vals: list[float] = []
    for i in range(n):
        r_map = ref_steps[i].top_logprobs or {ref_steps[i].token: ref_steps[i].logprob}
        c_map = cand_steps[i].top_logprobs or {cand_steps[i].token: cand_steps[i].logprob}
        shared = sorted(set(r_map.keys()) & set(c_map.keys()))
        if not shared:
            continue
        r_vec = [r_map[k] for k in shared]
        c_vec = [c_map[k] for k in shared]
        step_max = max(abs(a - b) for a, b in zip(r_vec, c_vec))
        max_diff = step_max if max_diff is None else max(max_diff, step_max)
        r_norm = math.sqrt(sum(a * a for a in r_vec))
        c_norm = math.sqrt(sum(b * b for b in c_vec))
        if r_norm > 0.0 and c_norm > 0.0:
            cos_vals.append(sum(a * b for a, b in zip(r_vec, c_vec)) / (r_norm * c_norm))
    cos_mean = float(statistics.mean(cos_vals)) if cos_vals else None
    return max_diff, cos_mean


def evaluate_static_parity(
    ref_turn: TurnOutput,
    cand_turn: TurnOutput,
    gates: GateConfig,
) -> StaticParityResult:
    total = max(len(ref_turn.tokens), len(cand_turn.tokens))
    matched = sum(
        1 for a, b in zip(ref_turn.tokens, cand_turn.tokens) if a == b
    )
    match_rate = (matched / total) if total > 0 else 1.0
    max_diff, cos_sim = compute_logprob_cosine_and_max_diff(
        ref_turn.step_logprobs, cand_turn.step_logprobs
    )

    failures: list[str] = []
    if match_rate < gates.min_greedy_match:
        failures.append(
            f"static greedy_match_rate {match_rate:.4f} < {gates.min_greedy_match:.4f}"
        )
    if gates.max_logprob_abs_diff is not None and max_diff is not None:
        if max_diff > gates.max_logprob_abs_diff:
            failures.append(
                f"static logprob_max_abs_diff {max_diff:.4f} > {gates.max_logprob_abs_diff:.4f}"
            )
    if gates.min_cosine_sim is not None and cos_sim is not None:
        if cos_sim < gates.min_cosine_sim:
            failures.append(
                f"static logprob_cosine_sim {cos_sim:.4f} < {gates.min_cosine_sim:.4f}"
            )

    return StaticParityResult(
        greedy_token_match_rate=match_rate,
        matched_tokens=matched,
        compared_tokens=total,
        logprob_max_abs_diff=max_diff,
        logprob_cosine_sim=cos_sim,
        passed=not failures,
        failures=tuple(failures),
    )


def linear_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2 or n != len(ys):
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs)
    if denom == 0.0:
        return 0.0
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return num / denom


def evaluate_aod(
    ref_turns: Sequence[TurnOutput],
    cand_turns: Sequence[TurnOutput],
    ref_kv: str,
    cand_kv: str,
    gates: GateConfig,
) -> AodSummary:
    validate_kv_modes(ref_kv, cand_kv)
    if not ref_turns or len(ref_turns) != len(cand_turns):
        raise ValueError("ref_turns and cand_turns must be non-empty and equal length")

    per_turn: list[TurnAodMetrics] = []
    all_kl: list[float] = []
    all_tvd: list[float] = []

    for r, c in zip(ref_turns, cand_turns):
        total = max(len(r.tokens), len(c.tokens))
        matched = sum(1 for a, b in zip(r.tokens, c.tokens) if a == b)
        match_rate = (matched / total) if total > 0 else 1.0
        div_rate = 1.0 - match_rate
        exact_prefix = r.tokens == c.tokens

        turn_kls: list[float] = []
        turn_tvds: list[float] = []
        top1_hits = 0
        top1_total = 0
        for rs, cs in zip(r.step_logprobs, c.step_logprobs):
            res = compute_step_kl_tvd(rs.top_logprobs, cs.top_logprobs)
            if res is not None:
                kl, tvd = res
                turn_kls.append(kl)
                turn_tvds.append(tvd)
            r_top1 = max(rs.top_logprobs, key=rs.top_logprobs.get) if rs.top_logprobs else rs.token
            c_top1 = max(cs.top_logprobs, key=cs.top_logprobs.get) if cs.top_logprobs else cs.token
            top1_total += 1
            if r_top1 == c_top1:
                top1_hits += 1

        t_kl = float(statistics.mean(turn_kls)) if turn_kls else None
        t_tvd = float(statistics.mean(turn_tvds)) if turn_tvds else None
        t_top1 = (top1_hits / top1_total) if top1_total > 0 else None
        if t_kl is not None:
            all_kl.append(t_kl)
        if t_tvd is not None:
            all_tvd.append(t_tvd)

        per_turn.append(
            TurnAodMetrics(
                turn_index=r.turn_index,
                exact_prefix_match=exact_prefix,
                greedy_match_rate=match_rate,
                greedy_divergence_rate=div_rate,
                mean_kl=t_kl,
                mean_tvd=t_tvd,
                top1_agreement=t_top1,
            )
        )

    exact_prefix_rate = sum(1 for t in per_turn if t.exact_prefix_match) / len(per_turn)
    mean_div = float(statistics.mean(t.greedy_divergence_rate for t in per_turn))
    slope = linear_slope(
        [float(t.turn_index) for t in per_turn],
        [t.greedy_divergence_rate for t in per_turn],
    )
    overall_kl = float(statistics.mean(all_kl)) if all_kl else None
    overall_tvd = float(statistics.mean(all_tvd)) if all_tvd else None

    failures: list[str] = []
    if gates.max_mean_divergence is not None and mean_div > gates.max_mean_divergence:
        failures.append(
            f"aod mean_divergence_rate {mean_div:.4f} > {gates.max_mean_divergence:.4f}"
        )
    if gates.max_divergence_slope is not None and slope > gates.max_divergence_slope:
        failures.append(
            f"aod divergence_slope_per_turn {slope:.4f} > {gates.max_divergence_slope:.4f}"
        )
    if gates.max_mean_kl is not None and overall_kl is not None and overall_kl > gates.max_mean_kl:
        failures.append(f"aod mean_kl {overall_kl:.4f} > {gates.max_mean_kl:.4f}")
    if gates.max_mean_tvd is not None and overall_tvd is not None and overall_tvd > gates.max_mean_tvd:
        failures.append(f"aod mean_tvd {overall_tvd:.4f} > {gates.max_mean_tvd:.4f}")
    if gates.min_exact_prefix_rate is not None and exact_prefix_rate < gates.min_exact_prefix_rate:
        failures.append(
            f"aod exact_prefix_rate {exact_prefix_rate:.4f} < {gates.min_exact_prefix_rate:.4f}"
        )

    return AodSummary(
        ref_kv=ref_kv,
        cand_kv=cand_kv,
        num_turns=len(per_turn),
        per_turn=tuple(per_turn),
        exact_prefix_rate=exact_prefix_rate,
        mean_divergence_rate=mean_div,
        divergence_slope_per_turn=slope,
        mean_kl=overall_kl,
        mean_tvd=overall_tvd,
        passed=not failures,
        failures=tuple(failures),
    )


def validate_kv_modes(ref_kv: str, cand_kv: str) -> None:
    if ref_kv not in VALID_REF_KV_MODES:
        raise ValueError(
            f"invalid ref_kv '{ref_kv}'; expected one of {sorted(VALID_REF_KV_MODES)}"
        )
    if cand_kv not in VALID_CAND_KV_MODES:
        raise ValueError(
            f"invalid cand_kv '{cand_kv}'; expected one of {sorted(VALID_CAND_KV_MODES)}"
        )


def build_report(
    mode: str,
    ref_kv: str,
    cand_kv: str,
    a1_ms: Sequence[float],
    b_ms: Sequence[float],
    a2_ms: Sequence[float],
    ref_turns: Sequence[TurnOutput],
    cand_turns: Sequence[TurnOutput],
    gates: GateConfig,
    warmup_trials: int = 0,
) -> BenchmarkReport:
    timing = evaluate_aba_timing(a1_ms, b_ms, a2_ms, drift_threshold=gates.drift_threshold)
    static_parity = evaluate_static_parity(ref_turns[0], cand_turns[0], gates)
    aod = evaluate_aod(ref_turns, cand_turns, ref_kv, cand_kv, gates)

    failures: list[str] = []
    if not timing.drift_passed:
        failures.append(
            f"aba drift_ratio {timing.drift_ratio:.4f} > {timing.drift_threshold:.4f}"
        )
    failures.extend(static_parity.failures)
    failures.extend(aod.failures)

    return BenchmarkReport(
        schema_version=SCHEMA_VERSION,
        mode=mode,
        ref_kv=ref_kv,
        cand_kv=cand_kv,
        timing=timing,
        static_parity=static_parity,
        aod=aod,
        overall_passed=not failures,
        failures=tuple(failures),
        warmup_trials=warmup_trials,
    )


# ---------------------------------------------------------------------------
# I/O Backends (Dry-Run, Fixture, Live OpenAI /v1/chat/completions)
# ---------------------------------------------------------------------------

def generate_dry_run_data(
    trials: int,
    turns: int,
    inject_drift: bool = False,
) -> tuple[list[float], list[float], list[float], list[TurnOutput], list[TurnOutput]]:
    a1 = [100.0 + (i % 3) * 0.2 for i in range(trials)]
    b = [88.0 + (i % 3) * 0.2 for i in range(trials)]
    drift_mult = 1.06 if inject_drift else 1.005
    a2 = [x * drift_mult for x in a1]

    ref_turns: list[TurnOutput] = []
    cand_turns: list[TurnOutput] = []
    for t in range(turns):
        base_toks = tuple(f"t{t}_w{k}" for k in range(10))
        ref_steps = tuple(
            StepLogprobs(token=tok, logprob=-0.10, top_logprobs={tok: -0.10, "alt": -2.40})
            for tok in base_toks
        )
        # Mild synthetic 4-bit perturbation that stays well within default parity bounds
        cand_steps = tuple(
            StepLogprobs(token=tok, logprob=-0.12, top_logprobs={tok: -0.12, "alt": -2.35})
            for tok in base_toks
        )
        ref_turns.append(
            TurnOutput(
                turn_index=t,
                tokens=base_toks,
                text=" ".join(base_toks),
                latency_ms=100.0,
                step_logprobs=ref_steps,
            )
        )
        cand_turns.append(
            TurnOutput(
                turn_index=t,
                tokens=base_toks,
                text=" ".join(base_toks),
                latency_ms=88.0,
                step_logprobs=cand_steps,
            )
        )
    return a1, b, a2, ref_turns, cand_turns


def _parse_turn_output(raw: dict[str, Any]) -> TurnOutput:
    steps = tuple(
        StepLogprobs(
            token=str(s["token"]),
            logprob=float(s["logprob"]),
            top_logprobs={str(k): float(v) for k, v in s.get("top_logprobs", {}).items()},
        )
        for s in raw.get("step_logprobs", [])
    )
    tokens = tuple(str(t) for t in raw.get("tokens", []))
    return TurnOutput(
        turn_index=int(raw["turn_index"]),
        tokens=tokens,
        text=str(raw.get("text", " ".join(tokens))),
        latency_ms=float(raw.get("latency_ms", 0.0)),
        step_logprobs=steps,
    )


def load_fixture(
    path: Path,
) -> tuple[list[float], list[float], list[float], list[TurnOutput], list[TurnOutput]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    timings = data["timings"]
    a1 = [float(x) for x in timings["a1_ms"]]
    b = [float(x) for x in timings["b_ms"]]
    a2 = [float(x) for x in timings["a2_ms"]]
    ref_turns = [_parse_turn_output(t) for t in data["reference_turns"]]
    cand_turns = [_parse_turn_output(t) for t in data["candidate_turns"]]
    return a1, b, a2, ref_turns, cand_turns


def query_openai_turn(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    max_new: int,
    top_k: int,
    api_key: str,
    timeout_s: float,
) -> TurnOutput:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_new,
        "logprobs": True,
        "top_logprobs": top_k,
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        if api_key.startswith("zako_wk_"):
            headers["X-Zako-Worker-Secret"] = api_key
    elif os.environ.get("ZAKO_WORKER_SECRET"):
        headers["X-Zako-Worker-Secret"] = os.environ["ZAKO_WORKER_SECRET"]
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    choice = body["choices"][0]
    text = choice.get("message", {}).get("content") or ""
    lp_content = (choice.get("logprobs") or {}).get("content") or []
    steps: list[StepLogprobs] = []
    tokens: list[str] = []
    for item in lp_content:
        tok = str(item.get("token", ""))
        lp = float(item.get("logprob", 0.0))
        top_map = {
            str(e["token"]): float(e["logprob"])
            for e in (item.get("top_logprobs") or [])
            if "token" in e and "logprob" in e
        }
        tokens.append(tok)
        steps.append(StepLogprobs(token=tok, logprob=lp, top_logprobs=top_map))
    if not tokens and text:
        tokens = text.split()
    return TurnOutput(
        turn_index=0,
        tokens=tuple(tokens),
        text=text,
        latency_ms=elapsed_ms,
        step_logprobs=tuple(steps),
    )


def run_multi_turn_session(
    prompts: Sequence[str],
    turn_fn: Callable[[list[dict[str, str]]], TurnOutput],
) -> list[TurnOutput]:
    history: list[dict[str, str]] = []
    outputs: list[TurnOutput] = []
    for idx, prompt in enumerate(prompts):
        history.append({"role": "user", "content": prompt})
        out = turn_fn(list(history))
        indexed = TurnOutput(
            turn_index=idx,
            tokens=out.tokens,
            text=out.text,
            latency_ms=out.latency_ms,
            step_logprobs=out.step_logprobs,
        )
        outputs.append(indexed)
        history.append({"role": "assistant", "content": indexed.text})
    return outputs


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="A-B-A Kernel + Multi-Turn KV Append-Observational Distortion Harness"
    )
    p.add_argument("--dry-run", action="store_true", help="Run deterministic offline synthetic check")
    p.add_argument("--fixture", type=str, default="", help="Load offline JSON fixture")
    p.add_argument("--ref-url", type=str, default="", help="Reference OpenAI-compatible base URL")
    p.add_argument("--cand-url", type=str, default="", help="Candidate OpenAI-compatible base URL")
    p.add_argument("--ref-model", type=str, default="default", help="Reference model ID")
    p.add_argument("--cand-model", type=str, default="default", help="Candidate model ID")
    p.add_argument("--ref-kv", type=str, default="fp8", help="Reference KV mode (fp8, bf16)")
    p.add_argument("--cand-kv", type=str, default="fp4", help="Candidate KV mode (fp4, turbo4, nvfp4)")
    p.add_argument("--trials", type=int, default=5, help="Timing trials per A1/B/A2 phase")
    p.add_argument("--warmup", type=int, default=1, help="Untimed warmup requests sent to --ref-url and --cand-url before Phase A1 (0 disables)")
    p.add_argument("--turns", type=int, default=4, help="Multi-turn depth for AOD evaluation")
    p.add_argument("--max-new", type=int, default=32, help="Max new tokens per turn")
    p.add_argument("--top-k", type=int, default=5, help="Top-k logprobs per step")
    p.add_argument("--drift-threshold", type=float, default=0.03, help="Max allowed |A2-A1|/A1 drift")
    p.add_argument("--min-greedy-match", type=float, default=0.90, help="Min turn-0 greedy match rate")
    p.add_argument("--max-logprob-abs-diff", type=float, default=None)
    p.add_argument("--min-cosine-sim", type=float, default=None)
    p.add_argument("--max-mean-divergence", type=float, default=None)
    p.add_argument("--max-divergence-slope", type=float, default=None)
    p.add_argument("--max-mean-kl", type=float, default=None)
    p.add_argument("--max-mean-tvd", type=float, default=None)
    p.add_argument("--min-exact-prefix-rate", type=float, default=None)
    p.add_argument("--inject-drift", action="store_true", help="Inject >3%% drift in --dry-run")
    p.add_argument("--prompts-json", type=str, default="", help="Optional JSON list of turn prompts")
    p.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY", ""))
    p.add_argument("--timeout-s", type=float, default=120.0)
    p.add_argument("--json-out", type=str, default="", help="Write full JSON report to path")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        validate_kv_modes(args.ref_kv, args.cand_kv)
        if args.trials < 1 or args.turns < 1:
            raise ValueError("--trials and --turns must be >= 1")
        if args.warmup < 0:
            raise ValueError("--warmup must be >= 0")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    gates = GateConfig(
        drift_threshold=args.drift_threshold,
        min_greedy_match=args.min_greedy_match,
        max_logprob_abs_diff=args.max_logprob_abs_diff,
        min_cosine_sim=args.min_cosine_sim,
        max_mean_divergence=args.max_mean_divergence,
        max_divergence_slope=args.max_divergence_slope,
        max_mean_kl=args.max_mean_kl,
        max_mean_tvd=args.max_mean_tvd,
        min_exact_prefix_rate=args.min_exact_prefix_rate,
    )

    try:
        if args.dry_run:
            mode = "dry-run"
            a1, b, a2, ref_turns, cand_turns = generate_dry_run_data(
                trials=args.trials, turns=args.turns, inject_drift=args.inject_drift
            )
        elif args.fixture:
            mode = "fixture"
            a1, b, a2, ref_turns, cand_turns = load_fixture(Path(args.fixture))
        elif args.ref_url and args.cand_url:
            mode = "live-openai"
            if args.prompts_json:
                prompts = [str(p) for p in json.loads(Path(args.prompts_json).read_text(encoding="utf-8"))]
            else:
                prompts = list(DEFAULT_MULTI_TURN_PROMPTS[: args.turns])
            probe_msgs = [{"role": "user", "content": prompts[0]}]

            def _time_phase(url: str, model: str) -> list[float]:
                return [
                    query_openai_turn(url, model, probe_msgs, args.max_new, args.top_k, args.api_key, args.timeout_s).latency_ms
                    for _ in range(args.trials)
                ]

            # Untimed warmup to absorb cold CUDA graph capture / allocator growth
            for _ in range(args.warmup):
                query_openai_turn(args.ref_url, args.ref_model, probe_msgs, args.max_new, args.top_k, args.api_key, args.timeout_s)
                query_openai_turn(args.cand_url, args.cand_model, probe_msgs, args.max_new, args.top_k, args.api_key, args.timeout_s)

            # Strict A -> B -> A ordering
            a1 = _time_phase(args.ref_url, args.ref_model)
            b = _time_phase(args.cand_url, args.cand_model)
            a2 = _time_phase(args.ref_url, args.ref_model)

            ref_turns = run_multi_turn_session(
                prompts,
                lambda msgs: query_openai_turn(
                    args.ref_url, args.ref_model, msgs, args.max_new, args.top_k, args.api_key, args.timeout_s
                ),
            )
            cand_turns = run_multi_turn_session(
                prompts,
                lambda msgs: query_openai_turn(
                    args.cand_url, args.cand_model, msgs, args.max_new, args.top_k, args.api_key, args.timeout_s
                ),
            )
        else:
            print("error: specify --dry-run, --fixture PATH, or --ref-url + --cand-url", file=sys.stderr)
            return 2

        report = build_report(
            mode=mode,
            ref_kv=args.ref_kv,
            cand_kv=args.cand_kv,
            a1_ms=a1,
            b_ms=b,
            a2_ms=a2,
            ref_turns=ref_turns,
            cand_turns=cand_turns,
            gates=gates,
            warmup_trials=args.warmup,
        )
    except (KeyError, ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    payload = json.dumps(asdict(report), indent=2)
    if args.json_out:
        Path(args.json_out).write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if report.overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
