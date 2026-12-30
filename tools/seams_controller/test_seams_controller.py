"""Unit tests for the SEAMS Atomic Scope Controller."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tools.seams_controller.atomic import decompose_workspace, diff_workspace, snapshot_workspace
from tools.seams_controller.controller import ScopeConfig, ScopeController
from tools.seams_controller.zako_client import _parse_expansion_json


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
            # Subsequent hard crash overrides earlier admission -> permanently fixed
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

            # Out-of-scope edit to frozen middleware must be rejected
            snap0 = snapshot_workspace(ws)
            (ws / "middleware.py").write_text("def check_stall() -> bool:\n    return True\n", encoding="utf-8")
            snap_bad = snapshot_workspace(ws)
            bad = ctrl.verify_and_process_candidate(snap0, snap_bad, paired_gain=5.0)
            self.assertFalse(bad.accepted)
            self.assertTrue(bad.rolled_back)
            self.assertIn("out_of_scope_edit", bad.reason)
            # Restore middleware
            (ws / "middleware.py").write_text(snap0["middleware.py"], encoding="utf-8")

            # Three distinct negative edits -> cumulative retention, then frozen on 3rd-multiple check
            prev = snapshot_workspace(ws)
            ctrl.iteration = 0  # align scheduled check to iterations 1, 2, 3
            for i in range(1, 4):
                (ws / "prompt.md").write_text(f"# Role\nBase role.\n\n# Recovery\nAttempt {i}.\n", encoding="utf-8")
                nxt = snapshot_workspace(ws)
                out = ctrl.verify_and_process_candidate(prev, nxt, paired_gain=-1.0)
                self.assertTrue(out.accepted)
                prev = nxt
            self.assertEqual(ctrl.components[c_rec].state, "frozen")
            self.assertEqual(ctrl.components[c_rec].cooldown_remaining, 2)

            # Cooldown blocks immediate readmission for 2 scope updates, then allows probationary readmission
            r1 = ctrl.apply_reviewer_expansion([c_rec], "retry 1")
            self.assertEqual(r1.admitted, [])
            self.assertIn(c_rec, r1.rejected)
            r2 = ctrl.apply_reviewer_expansion([c_rec], "retry 2")
            self.assertEqual(r2.admitted, [])
            r3 = ctrl.apply_reviewer_expansion([c_rec], "retry after cooldown")
            self.assertEqual(r3.admitted, [c_rec])
            self.assertEqual(ctrl.components[c_rec].state, "probationary")

            # Positive edit promotes probationary -> active
            (ws / "prompt.md").write_text("# Role\nBase role.\n\n# Recovery\nFixed recovery.\n", encoding="utf-8")
            snap_good = snapshot_workspace(ws)
            out_good = ctrl.verify_and_process_candidate(prev, snap_good, paired_gain=3.0)
            self.assertIn(c_rec, out_good.promoted_this_step)
            self.assertEqual(ctrl.components[c_rec].state, "active")

    def test_state_roundtrip_and_parser(self) -> None:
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


if __name__ == "__main__":
    unittest.main()
