"""SEAMS (arXiv:2612.44407) Atomic Scope Controller wired to Zako."""
from .atomic import AtomicComponent, ComponentState, DiffReport, decompose_workspace, diff_workspace, snapshot_workspace
from .controller import CandidateOutcome, ExpansionResult, ProbeOutcome, ScopeConfig, ScopeController
from .evolve import (
    EvolutionRunSummary,
    EvolutionStepReport,
    PairedEvalReport,
    TaskPairResult,
    TaskSpec,
    build_variant_system_prompt,
    evaluate_paired_rollouts,
    restore_workspace,
    run_evolution_loop,
)
from .probe import InitialProbeSummary, ProbeAttemptRecord, run_initial_probe
from .tasks import EIGHT_TASK_SUITE, get_default_tasks
from .zako_client import ExpansionProposal, ZakoClient, run_scope_reviewer

__all__ = [
    "AtomicComponent",
    "CandidateOutcome",
    "ComponentState",
    "DiffReport",
    "EIGHT_TASK_SUITE",
    "EvolutionRunSummary",
    "EvolutionStepReport",
    "ExpansionProposal",
    "ExpansionResult",
    "InitialProbeSummary",
    "PairedEvalReport",
    "ProbeAttemptRecord",
    "ProbeOutcome",
    "ScopeConfig",
    "ScopeController",
    "TaskPairResult",
    "TaskSpec",
    "ZakoClient",
    "build_variant_system_prompt",
    "decompose_workspace",
    "diff_workspace",
    "evaluate_paired_rollouts",
    "get_default_tasks",
    "restore_workspace",
    "run_evolution_loop",
    "run_initial_probe",
    "run_scope_reviewer",
    "snapshot_workspace",
]
