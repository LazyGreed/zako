"""End-to-end SEAMS paired-rollout evolution loop wired to ScopeController and Zako."""
from __future__ import annotations

import ast
import concurrent.futures
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .atomic import _extract_markdown_sections, _infer_namespace, diff_workspace, snapshot_workspace
from .controller import CandidateOutcome, ExpansionResult, ScopeController
from .zako_client import ExpansionProposal, ZakoClient, run_scope_reviewer


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    prompt: str
    expected_substr: str


@dataclass(frozen=True)
class TaskPairResult:
    task_id: str
    base_pass: bool
    cand_pass: bool
    base_tokens: int = 0
    cand_tokens: int = 0
    base_cached: int = 0
    cand_cached: int = 0
    base_error: str | None = None
    cand_error: str | None = None


@dataclass(frozen=True)
class PairedEvalReport:
    base_passed: int
    cand_passed: int
    total: int
    paired_gain_pp: float
    hard_crash: bool
    infra_invalid: bool
    tasks: list[TaskPairResult]
    wall_s: float


@dataclass(frozen=True)
class EvolutionStepReport:
    iteration: int
    rationale: str
    proposed_paths: list[str]
    diff_modified_ids: list[str]
    eval_report: dict[str, Any] | None
    candidate_outcome: dict[str, Any]
    expansion_applied: dict[str, Any] | None
    boundary_after: dict[str, Any]


@dataclass(frozen=True)
class EvolutionRunSummary:
    model: str
    reviewer_model: str
    iterations: int
    initial_s0: list[str]
    steps: list[EvolutionStepReport]
    final_boundary: dict[str, Any]
    wall_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ProposerFn = Callable[[dict[str, str], dict[str, Any], str], tuple[dict[str, str], str]]
EvaluatorFn = Callable[[dict[str, str], dict[str, str], list[TaskSpec]], PairedEvalReport]
ReviewerFn = Callable[[dict[str, Any], str, dict[str, Any]], ExpansionProposal]


def restore_workspace(root: Path, snapshot: dict[str, str]) -> None:
    """Deterministically restore workspace files to a prior text snapshot."""
    current = snapshot_workspace(root)
    for rel in sorted(set(current.keys()) - set(snapshot.keys())):
        target = root / rel
        if target.exists():
            target.unlink()
    for rel, content in snapshot.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if current.get(rel) != content:
            target.write_text(content, encoding="utf-8")


def apply_edits(root: Path, edits: dict[str, str]) -> list[str]:
    """Write relative-path edits safely inside root (rejecting path traversal)."""
    root_resolved = root.resolve()
    applied: list[str] = []
    for rel, content in edits.items():
        clean_rel = rel.lstrip("/")
        target = (root / clean_rel).resolve()
        if root_resolved not in target.parents and target != root_resolved:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        applied.append(clean_rel)
    return sorted(applied)


def check_python_syntax_crash(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """Return list of modified/created .py paths that fail ast.parse."""
    broken: list[str] = []
    for rel, content in after.items():
        if not rel.endswith(".py") or before.get(rel) == content:
            continue
        try:
            ast.parse(content)
        except SyntaxError:
            broken.append(rel)
    return sorted(broken)


def build_variant_system_prompt(
    snapshot: dict[str, str],
    editable_ids: set[str] | None = None,
) -> str:
    """Assemble harness prompt instructions from tracked Markdown files in snapshot.

    When `editable_ids` is provided, frozen/fixed sections are placed FIRST in stable
    sorted order and active/probationary mutable sections are placed LAST so `base` and
    `cand` paired rollouts share the longest possible KV prefix on Zako's radix cache.
    """
    if editable_ids is None:
        parts = [snapshot[k].strip() for k in sorted(snapshot.keys()) if k.endswith(".md") and snapshot[k].strip()]
        return "\n\n".join(parts) if parts else "You are a precise assistant. Follow instructions carefully."

    frozen_parts: list[str] = []
    mutable_parts: list[str] = []
    for rel in sorted(snapshot.keys()):
        if not rel.endswith(".md"):
            continue
        text = snapshot[rel]
        if not text.strip():
            continue
        ns = _infer_namespace(rel)
        for selector, chunk in _extract_markdown_sections(text):
            cleaned = chunk.strip()
            if not cleaned:
                continue
            cid = f"{ns}:{rel}#{selector}"
            if cid in editable_ids:
                mutable_parts.append(cleaned)
            else:
                frozen_parts.append(cleaned)
    combined = frozen_parts + mutable_parts
    return "\n\n".join(combined) if combined else "You are a precise assistant. Follow instructions carefully."


def _extract_usage_tokens(resp: dict[str, Any]) -> tuple[int, int]:
    usage = resp.get("usage") or {}
    comp = int(usage.get("completion_tokens") or 0)
    cached = int(
        usage.get("cached_tokens")
        or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        or 0
    )
    return comp, cached


def evaluate_paired_rollouts(
    client: ZakoClient,
    model: str,
    before_snapshot: dict[str, str],
    after_snapshot: dict[str, str],
    tasks: list[TaskSpec],
    concurrency: int = 4,
    max_tokens: int = 512,
    temperature: float = 0.0,
    editable_ids: set[str] | None = None,
) -> PairedEvalReport:
    """Run concurrent paired base vs. candidate rollouts over the Zako gateway."""
    t0 = time.perf_counter()
    base_sys = build_variant_system_prompt(before_snapshot, editable_ids=editable_ids)
    cand_sys = build_variant_system_prompt(after_snapshot, editable_ids=editable_ids)

    def _run_one(variant: str, sys_prompt: str, task: TaskSpec) -> tuple[str, str, bool, int, int, str | None]:
        try:
            resp = client.chat_completion(
                model=model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": task.prompt},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            content = (((resp.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
            passed = task.expected_substr in content
            comp, cached = _extract_usage_tokens(resp)
            return variant, task.task_id, passed, comp, cached, None
        except Exception as exc:
            return variant, task.task_id, False, 0, 0, str(exc)

    jobs: list[tuple[str, str, TaskSpec]] = []
    for task in tasks:
        jobs.append(("base", base_sys, task))
        jobs.append(("cand", cand_sys, task))

    raw: dict[tuple[str, str], tuple[bool, int, int, str | None]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = [pool.submit(_run_one, v, sp, t) for v, sp, t in jobs]
        for fut in concurrent.futures.as_completed(futs):
            v, tid, passed, comp, cached, err = fut.result()
            raw[(v, tid)] = (passed, comp, cached, err)

    pair_results: list[TaskPairResult] = []
    base_passed = 0
    cand_passed = 0
    error_count = 0
    for task in tasks:
        bp, bt, bc, be = raw[("base", task.task_id)]
        cp, ct, cc, ce = raw[("cand", task.task_id)]
        base_passed += int(bp)
        cand_passed += int(cp)
        if be is not None:
            error_count += 1
        if ce is not None:
            error_count += 1
        pair_results.append(
            TaskPairResult(
                task_id=task.task_id,
                base_pass=bp,
                cand_pass=cp,
                base_tokens=bt,
                cand_tokens=ct,
                base_cached=bc,
                cand_cached=cc,
                base_error=be,
                cand_error=ce,
            )
        )

    total = max(1, len(tasks))
    paired_gain_pp = round(((cand_passed - base_passed) / total) * 100.0, 2)
    infra_invalid = error_count > 0 and error_count >= len(tasks)
    return PairedEvalReport(
        base_passed=base_passed,
        cand_passed=cand_passed,
        total=len(tasks),
        paired_gain_pp=paired_gain_pp,
        hard_crash=False,
        infra_invalid=infra_invalid,
        tasks=pair_results,
        wall_s=round(time.perf_counter() - t0, 3),
    )


def _parse_edit_json(text: str) -> tuple[dict[str, str], str]:
    cleaned = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if m:
        cleaned = m.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        obj = json.loads(cleaned)
    except Exception:
        return {}, "unparseable_evolver_output"
    if not isinstance(obj, dict):
        return {}, "invalid_evolver_payload"
    raw_edits = obj.get("edits", {})
    if not isinstance(raw_edits, dict):
        return {}, "invalid_edits_map"
    edits = {str(k): str(v) for k, v in raw_edits.items() if isinstance(k, str) and isinstance(v, str)}
    rationale = str(obj.get("rationale", "")).strip() or "evolver_update"
    return edits, rationale


def propose_harness_edit(
    client: ZakoClient,
    model: str,
    snapshot: dict[str, str],
    boundary_summary: dict[str, Any],
    feedback_summary: str,
    max_tokens: int = 1024,
) -> tuple[dict[str, str], str]:
    """Ask the evolver model for an in-scope harness edit as JSON."""
    editable = sorted(set(boundary_summary.get("active", [])) | set(boundary_summary.get("probationary", [])))
    system_prompt = (
        "You are a SEAMS harness evolver. You may ONLY modify sections/functions listed in `editable_ids`. "
        "Keep every frozen section/function byte-identical. Output ONLY a single JSON object matching:\n"
        '{"edits": {"relative/path.md": "full updated file text"}, "rationale": "concise reason"}'
    )
    user_prompt = (
        f"Editable component IDs (strictly stay inside this boundary):\n{json.dumps(editable, indent=2)}\n\n"
        f"Current workspace files:\n{json.dumps(snapshot, indent=2)}\n\n"
        f"Latest feedback:\n{feedback_summary}\n\n"
        "Propose one targeted improvement strictly within `editable_ids` and return ONLY the JSON object."
    )
    resp = client.chat_completion(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=max_tokens,
        temperature=0.0,
    )
    content = (((resp.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
    return _parse_edit_json(content)


def run_evolution_loop(
    workspace: Path,
    controller: ScopeController,
    tasks: list[TaskSpec],
    client: ZakoClient | None = None,
    model: str = "qwen4-35b-a3b",
    reviewer_model: str | None = None,
    iterations: int = 2,
    concurrency: int = 4,
    review_interval: int = 1,
    max_tokens: int = 512,
    reviewer_max_tokens: int = 1024,
    state_dir: Path | None = None,
    proposer: ProposerFn | None = None,
    evaluator: EvaluatorFn | None = None,
    reviewer: ReviewerFn | None = None,
) -> EvolutionRunSummary:
    """Execute the SEAMS Stage 3 paired-rollout evolution loop with deterministic scope enforcement."""
    t_start = time.perf_counter()
    rev_model = reviewer_model or model
    initial_s0 = sorted(controller.editable_ids())
    steps: list[EvolutionStepReport] = []
    feedback = (
        "Initial baseline harness. Improve pass rate on verification tasks by tightening formatting "
        "and verification discipline within the active scope."
    )

    if proposer is None:
        if client is None:
            raise ValueError("client or proposer is required")
        proposer = lambda snap, bnd, fb: propose_harness_edit(
            client=client, model=model, snapshot=snap, boundary_summary=bnd, feedback_summary=fb, max_tokens=1024
        )
    if evaluator is None:
        if client is None:
            raise ValueError("client or evaluator is required")
        evaluator = lambda bef, aft, tks: evaluate_paired_rollouts(
            client=client,
            model=model,
            before_snapshot=bef,
            after_snapshot=aft,
            tasks=tks,
            concurrency=concurrency,
            max_tokens=max_tokens,
            editable_ids=controller.editable_ids(),
        )
    if reviewer is None and client is not None:
        reviewer = lambda bnd, rep, out: run_scope_reviewer(
            client=client,
            model=rev_model,
            boundary_summary=bnd,
            evolve_report=rep,
            controller_outcome=out,
            max_leaves=controller.config.max_expansions_per_review,
            max_tokens=reviewer_max_tokens,
        )

    for _ in range(iterations):
        before = snapshot_workspace(workspace)
        boundary_before = controller.boundary_summary()
        edits, rationale = proposer(before, boundary_before, feedback)
        applied_paths = apply_edits(workspace, edits) if edits else []
        after = snapshot_workspace(workspace)
        diff = diff_workspace(before, after, controller.components)

        editable = controller.editable_ids()
        out_of_scope = [cid for cid in diff.modified_ids if cid not in editable]
        syntax_broken = check_python_syntax_crash(before, after)

        eval_report: PairedEvalReport | None = None
        if diff.unmapped_paths or out_of_scope:
            outcome: CandidateOutcome = controller.verify_and_process_candidate(before, after, paired_gain=0.0)
            restore_workspace(workspace, before)
        elif syntax_broken:
            outcome = controller.verify_and_process_candidate(before, after, paired_gain=-100.0, hard_crash=True)
            restore_workspace(workspace, before)
        elif not diff.modified_ids:
            # No-op proposal: record zero-gain iteration without wasting rollouts
            outcome = controller.verify_and_process_candidate(before, after, paired_gain=0.0)
        else:
            eval_report = evaluator(before, after, tasks)
            outcome = controller.verify_and_process_candidate(
                before,
                after,
                paired_gain=eval_report.paired_gain_pp,
                hard_crash=eval_report.hard_crash,
                infra_invalid=eval_report.infra_invalid,
            )
            if outcome.rolled_back:
                restore_workspace(workspace, before)

        step_report_text = (
            f"Iteration {outcome.iteration}: rationale={rationale}; modified={diff.modified_ids}; "
            f"accepted={outcome.accepted}; reason={outcome.reason}; paired_gain_pp={outcome.paired_gain}."
        )
        if eval_report is not None:
            failing = [t.task_id for t in eval_report.tasks if not t.cand_pass]
            step_report_text += (
                f" Paired eval: base={eval_report.base_passed}/{eval_report.total}, "
                f"cand={eval_report.cand_passed}/{eval_report.total}, failing_cand={failing}."
            )

        expansion_dict: dict[str, Any] | None = None
        if reviewer is not None and review_interval > 0 and (outcome.iteration % review_interval == 0):
            prop = reviewer(controller.boundary_summary(), step_report_text, asdict(outcome))
            exp: ExpansionResult = controller.apply_reviewer_expansion(prop.leaf_ids, prop.reason)
            expansion_dict = {
                "proposal": {"leaf_ids": prop.leaf_ids, "reason": prop.reason},
                "admitted": exp.admitted,
                "rejected": exp.rejected,
                "usage": {
                    "prompt_tokens": prop.prompt_tokens,
                    "completion_tokens": prop.completion_tokens,
                    "cached_tokens": prop.cached_tokens,
                },
            }

        if state_dir is not None:
            controller.save_state(state_dir)

        steps.append(
            EvolutionStepReport(
                iteration=outcome.iteration,
                rationale=rationale,
                proposed_paths=applied_paths,
                diff_modified_ids=diff.modified_ids,
                eval_report=asdict(eval_report) if eval_report is not None else None,
                candidate_outcome=asdict(outcome),
                expansion_applied=expansion_dict,
                boundary_after=controller.boundary_summary(),
            )
        )
        feedback = step_report_text

    return EvolutionRunSummary(
        model=model,
        reviewer_model=rev_model,
        iterations=iterations,
        initial_s0=initial_s0,
        steps=steps,
        final_boundary=controller.boundary_summary(),
        wall_s=round(time.perf_counter() - t_start, 3),
    )
