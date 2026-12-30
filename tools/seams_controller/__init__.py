"""SEAMS (arXiv:2612.44407) Atomic Scope Controller wired to Zako."""
from .atomic import AtomicComponent, ComponentState, DiffReport, decompose_workspace, diff_workspace, snapshot_workspace
from .controller import CandidateOutcome, ExpansionResult, ProbeOutcome, ScopeConfig, ScopeController
from .zako_client import ExpansionProposal, ZakoClient, run_scope_reviewer

__all__ = [
    "AtomicComponent",
    "CandidateOutcome",
    "ComponentState",
    "DiffReport",
    "ExpansionProposal",
    "ExpansionResult",
    "ProbeOutcome",
    "ScopeConfig",
    "ScopeController",
    "ZakoClient",
    "decompose_workspace",
    "diff_workspace",
    "run_scope_reviewer",
    "snapshot_workspace",
]
