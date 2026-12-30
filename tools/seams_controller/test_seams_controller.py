"""Unit tests for the SEAMS Atomic Scope Controller and evolution runner."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tools.seams_controller.atomic import decompose_workspace, diff_workspace, snapshot_workspace
from tools.seams_controller.controller import ScopeConfig, ScopeController
from tools.seams_controller.evolve import (
    PairedEvalReport,
    TaskPairResult,
    TaskSpec,
    _parse_edit_json,
    build_variant_system_prompt,
    restore_workspace,
    run_evolution_loop,
)
from tools.seams_controller.probe import run_initial_probe
from tools.seams_controller.tasks import get_default_tasks
from tools.seams_controller.zako_client import ExpansionProposal, _parse_expansion_json


class TestSeamsController(unittest.TestCase):
    def _make_seed(self, root: Path) -> None:
        (root / "prompt.md").write_text("# Role\nBase role.\n\n# Recovery\nBase recovery.\n", encoding="utf-8")
        (root / "tools.py").write_text(
            "def run_shell(cmd: str) -> str:\n    return cmd\n\n"
            "class EditLeaf:\n    def apply(self) -> None:\n        pass\n",
            encoding="utf-8",
        )
        (root / "middleware.py").write_text("def check_stall() -> bool:\n    return False\n", encoding="utf-8")
        (root / "config.yaml").write_text("timeout: 30\nretries: 2\n", encoding="utf-8")

    def test_atomic_decomposition_and_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            self._make_seed(ws)
            idx = decompose_workspace(ws)
            self.assertIn("prompt:prompt.md#heading:role", idx)
            self.assertIn("prompt:prompt.md#heading:recovery", idx)
            self.assertIn("tool:tools.py#func:run_shell", idx)
            self.assertIn("tool:tools.py#class:EditLeaf", idx)
            self.assertIn("middleware:middleware.py#func:check_stall", idx)
            self.assertIn("create:middleware", idx)

            snap0 = snapshot_workspace(ws)
            (ws / "tools.py").write_text(
                "def run_shell(cmd: str) -> str:\n    return cmd.strip()\n\n"
                "class EditLeaf:\n    def apply(self) -> None:\n        pass\n",
                encoding="utf-8",
            )
            snap1 = snapshot_workspace(ws)
            diff = diff_workspace(snap0, snap1, idx)
            self.assertEqual(diff.modified_ids, ["tool:tools.py#func:run_shell"])
            self.assertEqual(diff.unmapped_paths, [])

    def test_initial_probe_and_hard_crash_fixed_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            self._make_seed(ws)
            ctrl = ScopeController.from_workspace(ws)
            c_rec = "prompt:prompt.md#heading:recovery"
            c_mw = "middleware:middleware.py#func:check_stall"

            ctrl.record_probe_outcome([c_rec], paired_gain=1.0, hard_crash=False)
            ctrl.record_probe_outcome([c_mw], paired_gain=1.0, hard_crash=False)
            ctrl.record_probe_outcome([c_mw], paired_gain=-10.0, hard_crash=True)
            s0 = ctrl.finalize_initial_scope()

            self.assertEqual(s0, [c_rec])
            self.assertEqual(ctrl.components[c_rec].state, "active")
            self.assertEqual(ctrl.components[c_mw].state, "fixed")

    def test_out_of_scope_rejection_and_scheduled_contraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            self._make_seed(ws)
            ctrl = ScopeController.from_workspace(ws, config=ScopeConfig())
            c_rec = "prompt:prompt.md#heading:recovery"
            ctrl.record_probe_outcome([c_rec], paired_gain=0.5)
            ctrl.finalize_initial_scope()

            snap0 = snapshot_workspace(ws)
            (ws / "middleware.py").write_text("def check_stall() -> bool:\n    return True\n", encoding="utf-8")
            snap_bad = snapshot_workspace(ws)
            bad = ctrl.verify_and_process_candidate(snap0, snap_bad, paired_gain=5.0)
            self.assertFalse(bad.accepted)
            self.assertTrue(bad.rolled_back)
            self.assertIn("out_of_scope_edit", bad.reason)
            restore_workspace(ws, snap0)

            prev = snapshot_workspace(ws)
            ctrl.iteration = 0
            for i in range(1, 4):
                (ws / "prompt.md").write_text(f"# Role\nBase role.\n\n# Recovery\nAttempt {i}.\n", encoding="utf-8")
                nxt = snapshot_workspace(ws)
                out = ctrl.verify_and_process_candidate(prev, nxt, paired_gain=-1.0)
                self.assertTrue(out.accepted)
                prev = nxt
            self.assertEqual(ctrl.components[c_rec].state, "frozen")
            self.assertEqual(ctrl.components[c_rec].cooldown_remaining, 2)

            r1 = ctrl.apply_reviewer_expansion([c_rec], "retry 1")
            self.assertEqual(r1.admitted, [])
            r2 = ctrl.apply_reviewer_expansion([c_rec], "retry 2")
            self.assertEqual(r2.admitted, [])
            r3 = ctrl.apply_reviewer_expansion([c_rec], "retry after cooldown")
            self.assertEqual(r3.admitted, [c_rec])
            self.assertEqual(ctrl.components[c_rec].state, "probationary")

            (ws / "prompt.md").write_text("# Role\nBase role.\n\n# Recovery\nFixed recovery.\n", encoding="utf-8")
            snap_good = snapshot_workspace(ws)
            out_good = ctrl.verify_and_process_candidate(prev, snap_good, paired_gain=3.0)
            self.assertIn(c_rec, out_good.promoted_this_step)
            self.assertEqual(ctrl.components[c_rec].state, "active")

    def test_state_roundtrip_and_parsers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            st = Path(tmp) / "state"
            ws.mkdir()
            self._make_seed(ws)
            ctrl = ScopeController.from_workspace(ws)
            ctrl.save_state(st)
            loaded = ScopeController.load_state(st)
            self.assertEqual(loaded.boundary_summary(), ctrl.boundary_summary())

        ids, reason = _parse_expansion_json('```json\n{"leaf_ids": ["a", "b", "c", "d"], "reason": "need mw"}\n```', 3)
        self.assertEqual(ids, ["a", "b", "c"])
        self.assertEqual(reason, "need mw")
        self.assertEqual(_parse_expansion_json("not json", 3)[0], [])

        edits, rat = _parse_edit_json('```json\n{"edits": {"prompt.md": "hi"}, "rationale": "tighten"}\n```')
        self.assertEqual(edits, {"prompt.md": "hi"})
        self.assertEqual(rat, "tighten")

    def test_evolution_loop_rollback_syntax_crash_and_promotion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            st = Path(tmp) / "state"
            ws.mkdir()
            self._make_seed(ws)
            ctrl = ScopeController.from_workspace(ws)
            c_rec = "prompt:prompt.md#heading:recovery"
            c_mw = "middleware:middleware.py#func:check_stall"
            ctrl.record_probe_outcome([c_rec], paired_gain=1.0)
            ctrl.finalize_initial_scope()

            tasks = [TaskSpec(task_id="t1", prompt="p", expected_substr="ok")]
            step_idx = {"n": 0}

            def fake_proposer(snap: dict[str, str], bnd: dict, fb: str) -> tuple[dict[str, str], str]:
                step_idx["n"] += 1
                n = step_idx["n"]
                if n == 1:
                    # Out-of-scope edit -> must rollback without running evaluator
                    return {"middleware.py": "def check_stall() -> bool:\n    return True\n"}, "sneak mw"
                if n == 2:
                    # Valid in-scope edit -> accepted & reviewer admits middleware into probationary
                    return {"prompt.md": "# Role\nBase role.\n\n# Recovery\nBetter recovery.\n"}, "improve recovery"
                if n == 3:
                    # Broken Python syntax in probationary middleware -> hard_crash rollback + freeze
                    return {"middleware.py": "def check_stall( -> broken\n"}, "break syntax"
                return {}, "noop"

            eval_calls = {"count": 0}

            def fake_eval(bef: dict[str, str], aft: dict[str, str], tks: list[TaskSpec]) -> PairedEvalReport:
                eval_calls["count"] += 1
                return PairedEvalReport(
                    base_passed=0,
                    cand_passed=1,
                    total=1,
                    paired_gain_pp=100.0,
                    hard_crash=False,
                    infra_invalid=False,
                    tasks=[TaskPairResult(task_id="t1", base_pass=False, cand_pass=True)],
                    wall_s=0.01,
                )

            def fake_reviewer(bnd: dict, rep: str, out: dict) -> ExpansionProposal:
                if out["iteration"] == 2:
                    return ExpansionProposal(leaf_ids=[c_mw], reason="admit mw")
                return ExpansionProposal(leaf_ids=[], reason="hold")

            summary = run_evolution_loop(
                workspace=ws,
                controller=ctrl,
                tasks=tasks,
                iterations=3,
                review_interval=1,
                state_dir=st,
                proposer=fake_proposer,
                evaluator=fake_eval,
                reviewer=fake_reviewer,
            )

            self.assertEqual(eval_calls["count"], 1)  # only step 2 ran evaluator
            self.assertFalse(summary.steps[0].candidate_outcome["accepted"])
            self.assertTrue(summary.steps[0].candidate_outcome["rolled_back"])
            self.assertIn("return False", (ws / "middleware.py").read_text(encoding="utf-8"))

            self.assertTrue(summary.steps[1].candidate_outcome["accepted"])
            self.assertEqual(summary.steps[1].expansion_applied["admitted"], [c_mw])

            self.assertFalse(summary.steps[2].candidate_outcome["accepted"])
            self.assertEqual(summary.steps[2].candidate_outcome["reason"], "hard_execution_crash_rollback")
            self.assertEqual(ctrl.components[c_mw].state, "frozen")
            self.assertIn("return False", (ws / "middleware.py").read_text(encoding="utf-8"))
            self.assertTrue((st / "atomic_leaves.json").exists())
            self.assertTrue((st / "modification_boundary.json").exists())


    def test_prefix_cache_prompt_ordering(self) -> None:
        snap = {
            "prompt.md": "# MutableFirst\nEdit me.\n\n# FrozenSecond\nKeep me stable.\n",
        }
        editable = {"prompt:prompt.md#heading:mutablefirst"}
        ordered = build_variant_system_prompt(snap, editable_ids=editable)
        self.assertLess(ordered.index("# FrozenSecond"), ordered.index("# MutableFirst"))
        # Backward compatibility when editable_ids is None
        legacy = build_variant_system_prompt(snap)
        self.assertLess(legacy.index("# MutableFirst"), legacy.index("# FrozenSecond"))

    def test_stage2_initial_prober_and_tasks(self) -> None:
        tasks = get_default_tasks()
        self.assertEqual(len(tasks), 8)
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            st = Path(tmp) / "state"
            ws.mkdir()
            self._make_seed(ws)
            ctrl = ScopeController.from_workspace(ws)
            c_rec = "prompt:prompt.md#heading:recovery"
            c_mw = "middleware:middleware.py#func:check_stall"

            def fake_proposer(cid: str, snap: dict[str, str], fb: str) -> tuple[dict[str, str], str]:
                if cid == c_rec:
                    return {"prompt.md": "# Role\nBase role.\n\n# Recovery\nImproved recovery.\n"}, "probe rec"
                if cid == c_mw:
                    return {"middleware.py": "def check_stall( -> broken\n"}, "probe broken mw"
                return {}, "skip"

            def fake_eval(bef: dict[str, str], aft: dict[str, str], tks: list[TaskSpec]) -> PairedEvalReport:
                return PairedEvalReport(
                    base_passed=1,
                    cand_passed=2,
                    total=2,
                    paired_gain_pp=50.0,
                    hard_crash=False,
                    infra_invalid=False,
                    tasks=[],
                    wall_s=0.01,
                )

            summary = run_initial_probe(
                workspace=ws,
                controller=ctrl,
                tasks=tasks[:2],
                max_attempts_per_component=1,
                state_dir=st,
                proposer=fake_proposer,
                evaluator=fake_eval,
            )
            self.assertIn(c_rec, summary.admitted_s0)
            self.assertIn(c_mw, summary.fixed_components)
            self.assertEqual(ctrl.components[c_rec].state, "active")
            self.assertEqual(ctrl.components[c_mw].state, "fixed")
            self.assertIn("Base recovery.", (ws / "prompt.md").read_text(encoding="utf-8"))
            self.assertIn("return False", (ws / "middleware.py").read_text(encoding="utf-8"))
            self.assertTrue((st / "modification_boundary.json").exists())


if __name__ == "__main__":
    unittest.main()
