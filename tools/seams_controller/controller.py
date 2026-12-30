"""Stages 2 & 3: SEAMS Deterministic Scope Controller (arXiv:2612.44407, Appendix C.1)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .atomic import AtomicComponent, DiffReport, decompose_workspace, diff_workspace


@dataclass(frozen=True)
class ScopeConfig:
    """Hyperparameters matching SEAMS Table 8."""
    recent_window: int = 5
    min_negative_outcomes: int = 3
    contraction_score_threshold: int = -2
    contraction_check_interval: int = 3
    max_contractions_per_update: int = 1
    max_expansions_per_review: int = 3
    cooldown_updates: int = 2
    probe_max_attempts_per_component: int = 2


@dataclass
class EditVote:
    fingerprint_pair: str  # "before_fp->after_fp"
    vote: int              # +1, 0, -1
    iteration: int
    paired_gain: float


@dataclass
class ProbeOutcome:
    admitted: list[str]
    fixed: list[str]
    exhausted: list[str]


@dataclass
class CandidateOutcome:
    iteration: int
    accepted: bool
    rolled_back: bool
    reason: str
    modified_ids: list[str]
    paired_gain: float
    frozen_this_step: list[str] = field(default_factory=list)
    promoted_this_step: list[str] = field(default_factory=list)


@dataclass
class ExpansionResult:
    admitted: list[str]
    rejected: dict[str, str]
    reason: str


class ScopeController:
    """Maintains atomic inventory, scope permissions, feedback windows, and deterministic transitions."""

    def __init__(
        self,
        components: dict[str, AtomicComponent],
        config: ScopeConfig | None = None,
    ) -> None:
        self.components: dict[str, AtomicComponent] = components
        self.config: ScopeConfig = config or ScopeConfig()
        self.iteration: int = 0
        self.scope_updates: int = 0
        # Recent distinct-edit windows per component (formal evolution)
        self.feedback_windows: dict[str, list[EditVote]] = {cid: [] for cid in components}
        # Stage 2 initial probe tracking
        self.probe_attempts: dict[str, int] = {cid: 0 for cid in components}
        self.probe_admitted: set[str] = set()
        self.probe_fixed: set[str] = set()
        self.history: list[dict[str, Any]] = []

    @classmethod
    def from_workspace(cls, workspace: Path, config: ScopeConfig | None = None) -> "ScopeController":
        return cls(decompose_workspace(workspace), config=config)

    # ------------------------------------------------------------------
    # Stage 2: Initial Probe
    # ------------------------------------------------------------------
    def eligible_probe_components(self) -> list[str]:
        return sorted(
            cid
            for cid, comp in self.components.items()
            if cid not in self.probe_fixed
            and comp.state != "fixed"
            and self.probe_attempts.get(cid, 0) < self.config.probe_max_attempts_per_component
        )

    def record_probe_outcome(
        self,
        modified_ids: list[str],
        paired_gain: float,
        hard_crash: bool = False,
    ) -> ProbeOutcome:
        admitted_now: list[str] = []
        fixed_now: list[str] = []
        exhausted_now: list[str] = []
        for cid in modified_ids:
            if cid not in self.components:
                continue
            self.probe_attempts[cid] = self.probe_attempts.get(cid, 0) + 1
            if hard_crash:
                self.probe_fixed.add(cid)
                self.probe_admitted.discard(cid)
                self.components[cid].state = "fixed"
                fixed_now.append(cid)
            elif paired_gain >= 0.0 and cid not in self.probe_fixed:
                self.probe_admitted.add(cid)
                admitted_now.append(cid)
            if self.probe_attempts[cid] >= self.config.probe_max_attempts_per_component:
                exhausted_now.append(cid)
        return ProbeOutcome(admitted=admitted_now, fixed=fixed_now, exhausted=exhausted_now)

    def finalize_initial_scope(self) -> list[str]:
        """Transition from Stage 2 probing to Stage 3 formal evolution (H_0, S_0)."""
        s0: list[str] = []
        for cid, comp in self.components.items():
            if cid in self.probe_fixed or comp.state == "fixed":
                comp.state = "fixed"
            elif cid in self.probe_admitted:
                comp.state = "active"
                s0.append(cid)
            else:
                comp.state = "frozen"
            comp.cooldown_remaining = 0
            self.feedback_windows[cid] = []
        self.iteration = 0
        self.scope_updates = 0
        return sorted(s0)

    # ------------------------------------------------------------------
    # Stage 3: Candidate Verification, Retention & Scope Contraction
    # ------------------------------------------------------------------
    def editable_ids(self) -> set[str]:
        return {cid for cid, c in self.components.items() if c.state in ("active", "probationary")}

    def eligible_frozen_ids(self) -> list[str]:
        return sorted(
            cid
            for cid, c in self.components.items()
            if c.state == "frozen" and c.cooldown_remaining == 0
        )

    def _dependency_closure(self, seeds: list[str]) -> list[str]:
        seen: set[str] = set()
        stack = list(seeds)
        while stack:
            cid = stack.pop()
            if cid in seen or cid not in self.components:
                continue
            seen.add(cid)
            for dep in self.components[cid].dependencies:
                if dep not in seen:
                    stack.append(dep)
        return sorted(seen)

    def _record_vote(self, cid: str, fp_pair: str, paired_gain: float) -> None:
        vote = 1 if paired_gain > 0.0 else (-1 if paired_gain < 0.0 else 0)
        win = self.feedback_windows.setdefault(cid, [])
        # Distinct-edit window: replace earlier observation with identical before->after fingerprint
        win[:] = [v for v in win if v.fingerprint_pair != fp_pair]
        win.append(EditVote(fingerprint_pair=fp_pair, vote=vote, iteration=self.iteration, paired_gain=paired_gain))
        if len(win) > self.config.recent_window:
            del win[: len(win) - self.config.recent_window]

    def _window_stats(self, cid: str) -> tuple[int, int]:
        win = self.feedback_windows.get(cid, [])
        neg = sum(1 for v in win if v.vote < 0)
        net = sum(v.vote for v in win)
        return neg, net

    def _scheduled_contraction(self) -> list[str]:
        if self.iteration == 0 or (self.iteration % self.config.contraction_check_interval) != 0:
            return []
        qualifying: list[tuple[int, str]] = []
        for cid, comp in self.components.items():
            if comp.state not in ("active", "probationary"):
                continue
            neg, net = self._window_stats(cid)
            if neg >= self.config.min_negative_outcomes and net <= self.config.contraction_score_threshold:
                qualifying.append((net, cid))
        if not qualifying:
            return []
        qualifying.sort(key=lambda x: (x[0], x[1]))
        frozen_now: list[str] = []
        for _, root_cid in qualifying[: self.config.max_contractions_per_update]:
            for cid in self._dependency_closure([root_cid]):
                if self.components[cid].state in ("active", "probationary"):
                    self.components[cid].state = "frozen"
                    self.components[cid].cooldown_remaining = self.config.cooldown_updates
                    frozen_now.append(cid)
        if frozen_now:
            self.scope_updates += 1
        return sorted(set(frozen_now))

    def verify_and_process_candidate(
        self,
        before_snapshot: dict[str, str],
        after_snapshot: dict[str, str],
        paired_gain: float,
        hard_crash: bool = False,
        infra_invalid: bool = False,
    ) -> CandidateOutcome:
        """Independently verify scope compliance, apply retention/rollback, and run scheduled contraction."""
        self.iteration += 1
        diff: DiffReport = diff_workspace(before_snapshot, after_snapshot, self.components)

        if infra_invalid:
            outcome = CandidateOutcome(
                iteration=self.iteration,
                accepted=False,
                rolled_back=True,
                reason="infrastructure_failure_invalidated",
                modified_ids=diff.modified_ids,
                paired_gain=0.0,
            )
            self.history.append(asdict(outcome))
            return outcome

        if diff.unmapped_paths:
            outcome = CandidateOutcome(
                iteration=self.iteration,
                accepted=False,
                rolled_back=True,
                reason=f"unmapped_or_protected_edit:{','.join(diff.unmapped_paths)}",
                modified_ids=diff.modified_ids,
                paired_gain=paired_gain,
            )
            self.history.append(asdict(outcome))
            return outcome

        editable = self.editable_ids()
        out_of_scope = [cid for cid in diff.modified_ids if cid not in editable]
        if out_of_scope:
            outcome = CandidateOutcome(
                iteration=self.iteration,
                accepted=False,
                rolled_back=True,
                reason=f"out_of_scope_edit:{','.join(out_of_scope)}",
                modified_ids=diff.modified_ids,
                paired_gain=paired_gain,
            )
            self.history.append(asdict(outcome))
            return outcome

        if hard_crash:
            frozen_now: list[str] = []
            for cid in diff.modified_ids:
                if self.components[cid].state in ("active", "probationary"):
                    self.components[cid].state = "frozen"
                    self.components[cid].cooldown_remaining = self.config.cooldown_updates
                    frozen_now.append(cid)
            if frozen_now:
                self.scope_updates += 1
            outcome = CandidateOutcome(
                iteration=self.iteration,
                accepted=False,
                rolled_back=True,
                reason="hard_execution_crash_rollback",
                modified_ids=diff.modified_ids,
                paired_gain=paired_gain,
                frozen_this_step=sorted(frozen_now),
            )
            self.history.append(asdict(outcome))
            return outcome

        # Cumulative retention: keep runnable, scope-compliant candidates even on negative paired_gain
        promoted: list[str] = []
        for cid in diff.modified_ids:
            b_fp, a_fp = diff.content_fingerprints.get(cid, ("", ""))
            self._record_vote(cid, f"{b_fp}->{a_fp}", paired_gain)
            if self.components[cid].state == "probationary" and paired_gain > 0.0:
                self.components[cid].state = "active"
                promoted.append(cid)

        frozen_scheduled = self._scheduled_contraction()
        outcome = CandidateOutcome(
            iteration=self.iteration,
            accepted=True,
            rolled_back=False,
            reason="retained_cumulative",
            modified_ids=diff.modified_ids,
            paired_gain=paired_gain,
            frozen_this_step=frozen_scheduled,
            promoted_this_step=sorted(promoted),
        )
        self.history.append(asdict(outcome))
        return outcome

    # ------------------------------------------------------------------
    # Stage 3: Read-Only Scope Reviewer Expansion & Cooldown Tick
    # ------------------------------------------------------------------
    def apply_reviewer_expansion(self, leaf_ids: list[str], reason: str) -> ExpansionResult:
        """Process submit_boundary_expansion(leaf_ids, reason) from the read-only Scope Reviewer."""
        # Tick cooldowns on scope update before checking next-round admission?
        # Per Appendix C.1: cooldown lasts 2 scope updates; expiry restores eligibility for future review.
        admitted: list[str] = []
        rejected: dict[str, str] = {}

        if len(leaf_ids) > self.config.max_expansions_per_review:
            for extra in leaf_ids[self.config.max_expansions_per_review :]:
                rejected[extra] = f"exceeds_expansion_limit_{self.config.max_expansions_per_review}"
            leaf_ids = leaf_ids[: self.config.max_expansions_per_review]

        for cid in leaf_ids:
            if cid not in self.components:
                rejected[cid] = "unknown_component"
                continue
            closure = self._dependency_closure([cid])
            blocked_reason = None
            for member in closure:
                comp = self.components[member]
                if comp.state == "fixed":
                    blocked_reason = f"dependency_fixed:{member}"
                    break
                if comp.state == "frozen" and comp.cooldown_remaining > 0:
                    blocked_reason = f"in_cooldown:{member}({comp.cooldown_remaining})"
                    break
            if blocked_reason:
                rejected[cid] = blocked_reason
                continue
            if self.components[cid].state != "frozen":
                rejected[cid] = f"already_{self.components[cid].state}"
                continue
            for member in closure:
                if self.components[member].state == "frozen":
                    self.components[member].state = "probationary"
                    self.feedback_windows[member] = []
                    admitted.append(member)

        # Decrement remaining cooldowns for components not just frozen in this tick
        for comp in self.components.values():
            if comp.state == "frozen" and comp.cooldown_remaining > 0:
                comp.cooldown_remaining = max(0, comp.cooldown_remaining - 1)
        self.scope_updates += 1

        return ExpansionResult(admitted=sorted(set(admitted)), rejected=rejected, reason=reason)

    # ------------------------------------------------------------------
    # Serialization (atomic_leaves.json & modification_boundary.json)
    # ------------------------------------------------------------------
    def boundary_summary(self) -> dict[str, Any]:
        active = sorted(cid for cid, c in self.components.items() if c.state == "active")
        probationary = sorted(cid for cid, c in self.components.items() if c.state == "probationary")
        eligible_frozen = self.eligible_frozen_ids()
        cooldown_count = sum(1 for c in self.components.values() if c.state == "frozen" and c.cooldown_remaining > 0)
        fixed_count = sum(1 for c in self.components.values() if c.state == "fixed")
        return {
            "iteration": self.iteration,
            "scope_updates": self.scope_updates,
            "active": active,
            "probationary": probationary,
            "eligible_frozen": eligible_frozen,
            "cooldown_frozen_count": cooldown_count,
            "fixed_count": fixed_count,
        }

    def save_state(self, state_dir: Path) -> None:
        state_dir.mkdir(parents=True, exist_ok=True)
        leaves = {cid: c.to_dict() for cid, c in sorted(self.components.items())}
        (state_dir / "atomic_leaves.json").write_text(json.dumps(leaves, indent=2) + "\n", encoding="utf-8")
        boundary = self.boundary_summary()
        boundary["config"] = asdict(self.config)
        boundary["feedback_windows"] = {
            cid: [asdict(v) for v in wins] for cid, wins in self.feedback_windows.items() if wins
        }
        (state_dir / "modification_boundary.json").write_text(json.dumps(boundary, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_state(cls, state_dir: Path) -> "ScopeController":
        leaves_raw = json.loads((state_dir / "atomic_leaves.json").read_text(encoding="utf-8"))
        comps = {cid: AtomicComponent.from_dict(v) for cid, v in leaves_raw.items()}
        b_raw = json.loads((state_dir / "modification_boundary.json").read_text(encoding="utf-8"))
        cfg = ScopeConfig(**b_raw.get("config", {}))
        ctrl = cls(comps, config=cfg)
        ctrl.iteration = int(b_raw.get("iteration", 0))
        ctrl.scope_updates = int(b_raw.get("scope_updates", 0))
        for cid, votes in b_raw.get("feedback_windows", {}).items():
            ctrl.feedback_windows[cid] = [EditVote(**v) for v in votes]
        return ctrl
