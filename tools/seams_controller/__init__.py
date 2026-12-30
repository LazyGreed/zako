"""SEAMS (arXiv:2612.44407) Atomic Scope Controller wired to Zako."""
from .atomic import AtomicComponent, ComponentState, DiffReport, decompose_workspace, diff_workspace, snapshot_workspace
from .controller import CandidateOutcome, ExpansionResult, ProbeOutcome, ScopeConfig, ScopeController
from .evolve import (
    EvolutionRunSummary,
    EvolutionStepReport,
    PairedEvalReport,
    TaskPairResult,
    TaskSpec,
    evaluate_paired_rollouts,
    restore_workspace,
    run_evolution_loop,
)
from .zako_client import ExpansionProposal, ZakoClient, run_scope_reviewer

__all__ = [
    "AtomicComponent",
    "CandidateOutcome",
    "ComponentState",
    "DiffReport",
    "EvolutionRunSummary",
    "EvolutionStepReport",
    "ExpansionProposal",
    "ExpansionResult",
    "PairedEvalReport",
    "ProbeOutcome",
    "ScopeConfig",
    "ScopeController",
    "TaskPairResult",
    "TaskSpec",
    "ZakoClient",
    "decompose_workspace",
    "diff_workspace",
    "evaluate_paired_rollouts",
    "restore_workspace",
    "run_evolution_loop",
    "run_scope_reviewer",
    "snapshot_workspace",
]
