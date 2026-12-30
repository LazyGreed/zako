"""Stage 2: Automated SEAMS Initial Prober (arXiv:2612.44407)."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from .atomic import diff_workspace, snapshot_workspace
from .controller import ScopeController
from .evolve import (
    EvaluatorFn,
    PairedEvalReport,
    TaskSpec,
    apply_edits,
    check_python_syntax_crash,
    evaluate_paired_rollouts,
    propose_harness_edit,
    restore_workspace,
)
from .zako_client import ZakoClient

ProbeProposerFn = Callable[[str, dict[str, str], str], tuple[dict[str, str], str]]


@dataclass(frozen=True)
class ProbeAttemptRecord:
    component_id: str
    attempt: int
    rationale: str
    modified_ids: list[str]
    paired_gain_pp: float
    hard_crash: bool
    admitted: bool
    fixed: bool
    wall_s: float


@dataclass(frozen=True)
class InitialProbeSummary:
    model: str
    probed_components: list[str]
    admitted_s0: list[str]
    fixed_components: list[str]
    attempts: list[ProbeAttemptRecord]
    wall_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_initial_probe(
    workspace: Path,
    controller: ScopeController,
    tasks: list[TaskSpec],
    client: ZakoClient | None = None,
    model: str = "qwen4-35b-a3b",
    max_attempts_per_component: int | None = None,
    max_components: int | None = None,
    include_create_perms: bool = False,
    concurrency: int = 4,
    max_tokens: int = 512,
    state_dir: Path | None = None,
    proposer: ProbeProposerFn | None = None,
    evaluator: EvaluatorFn | None = None,
) -> InitialProbeSummary:
    """Probe each eligible atomic component against H_0 and derive initial scope S_0."""
    t_start = time.perf_counter()
    h0 = snapshot_workspace(workspace)
    max_att = max_attempts_per_component or controller.config.probe_max_attempts_per_component

    if proposer is None:
        if client is None:
            raise ValueError("client or proposer is required")
        proposer = lambda cid, snap, fb: propose_harness_edit(
            client=client,
            model=model,
            snapshot=snap,
            boundary_summary={"active": [cid], "probationary": []},
            feedback_summary=fb,
            max_tokens=1024,
        )

    candidates = [
        cid
        for cid in controller.eligible_probe_components()
        if include_create_perms or not cid.startswith("create:")
    ]
    if max_components is not None:
        candidates = candidates[:max_components]

    records: list[ProbeAttemptRecord] = []
    for cid in candidates:
        for attempt in range(1, max_att + 1):
            if cid in controller.probe_fixed or cid in controller.probe_admitted:
                break
            t_att = time.perf_counter()
            restore_workspace(workspace, h0)
            fb = (
                f"Stage 2 initial probe (attempt {attempt}/{max_att}) targeting ONLY `{cid}`. "
                "Make one small, safe improvement strictly inside this single component."
            )
            edits, rationale = proposer(cid, h0, fb)
            if edits:
                apply_edits(workspace, edits)
            after = snapshot_workspace(workspace)
            diff = diff_workspace(h0, after, controller.components)
            syntax_broken = check_python_syntax_crash(h0, after)

            if syntax_broken:
                out = controller.record_probe_outcome([cid], paired_gain=-100.0, hard_crash=True)
                records.append(
                    ProbeAttemptRecord(
                        component_id=cid,
                        attempt=attempt,
                        rationale=rationale,
                        modified_ids=diff.modified_ids,
                        paired_gain_pp=-100.0,
                        hard_crash=True,
                        admitted=cid in out.admitted,
                        fixed=cid in out.fixed,
                        wall_s=round(time.perf_counter() - t_att, 3),
                    )
                )
                restore_workspace(workspace, h0)
                continue

            if not diff.modified_ids or any(m != cid for m in diff.modified_ids) or diff.unmapped_paths:
                out = controller.record_probe_outcome([cid], paired_gain=-1.0, hard_crash=False)
                records.append(
                    ProbeAttemptRecord(
                        component_id=cid,
                        attempt=attempt,
                        rationale=rationale,
                        modified_ids=diff.modified_ids,
                        paired_gain_pp=-1.0,
                        hard_crash=False,
                        admitted=cid in out.admitted,
                        fixed=cid in out.fixed,
                        wall_s=round(time.perf_counter() - t_att, 3),
                    )
                )
                restore_workspace(workspace, h0)
                continue

            if evaluator is not None:
                ev: PairedEvalReport = evaluator(h0, after, tasks)
            else:
                if client is None:
                    raise ValueError("client or evaluator is required")
                ev = evaluate_paired_rollouts(
                    client=client,
                    model=model,
                    before_snapshot=h0,
                    after_snapshot=after,
                    tasks=tasks,
                    concurrency=concurrency,
                    max_tokens=max_tokens,
                    editable_ids={cid},
                )
            out = controller.record_probe_outcome([cid], paired_gain=ev.paired_gain_pp, hard_crash=ev.hard_crash)
            records.append(
                ProbeAttemptRecord(
                    component_id=cid,
                    attempt=attempt,
                    rationale=rationale,
                    modified_ids=diff.modified_ids,
                    paired_gain_pp=ev.paired_gain_pp,
                    hard_crash=ev.hard_crash,
                    admitted=cid in out.admitted,
                    fixed=cid in out.fixed,
                    wall_s=round(time.perf_counter() - t_att, 3),
                )
            )
            restore_workspace(workspace, h0)

    restore_workspace(workspace, h0)
    s0 = controller.finalize_initial_scope()
    if state_dir is not None:
        controller.save_state(state_dir)

    fixed_list = sorted(cid for cid, comp in controller.components.items() if comp.state == "fixed")
    return InitialProbeSummary(
        model=model,
        probed_components=candidates,
        admitted_s0=s0,
        fixed_components=fixed_list,
        attempts=records,
        wall_s=round(time.perf_counter() - t_start, 3),
    )
