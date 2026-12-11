import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_protocol_v2 as bp


def _passing_results():
    return {
        "greedy_parity": {"passed": True, "RUST_1K": {"matched": 256, "total": 256, "first_diff_idx": None}},
        "workloads": {
            "RUST_1K": {
                "samples": 120,
                "cap_vram_70_pass": True,
                "vram_peak_pct": 69.7,
                "cap_gpu_util_70_pass": True,
                "gpu_util_mean_pct": 49.3,
                "ram_samples": 120,
                "ram_peak_mib": 13498.0,
                "cap_ram_peak_15g_pass": True,
                "rss_mib": 13498.0,
                "cap_ram_15g_pass": True,
                "fidelity_gate": None,
            },
            "TOOL_CALLING": {
                "samples": 45,
                "cap_vram_70_pass": True,
                "vram_peak_pct": 69.7,
                "cap_gpu_util_70_pass": True,
                "gpu_util_mean_pct": 49.0,
                "ram_samples": 45,
                "ram_peak_mib": 13551.8,
                "cap_ram_peak_15g_pass": True,
                "rss_mib": 13551.8,
                "cap_ram_15g_pass": True,
                "fidelity_gate": {"passed": True, "checks": 5},
            },
        },
    }


class TestReleaseGate(unittest.TestCase):
    def test_clean_run_passes(self):
        gate = bp.evaluate_release_gate(_passing_results())
        self.assertTrue(gate["passed"], gate["failures"])

    def test_parity_failure_rejects(self):
        res = _passing_results()
        res["greedy_parity"]["passed"] = False
        gate = bp.evaluate_release_gate(res)
        self.assertFalse(gate["passed"])

    def test_missing_parity_rejects(self):
        res = _passing_results()
        res["greedy_parity"] = None
        gate = bp.evaluate_release_gate(res, require_parity=True)
        self.assertFalse(gate["passed"])

    def test_zero_ram_samples_never_passes(self):
        mon = bp.GpuMonitor()
        mon._query = lambda: (11000, 50.0, 20.0, 90.0, 45)
        mon._sample_ram = lambda: None
        snap = mon.snapshot()
        self.assertEqual(snap["ram_samples"], 0)
        self.assertFalse(snap["cap_ram_peak_15g_pass"])
        res = _passing_results()
        res["workloads"]["RUST_1K"].update(snap)
        gate = bp.evaluate_release_gate(res)
        self.assertFalse(gate["passed"])

    def test_zero_gpu_samples_rejects(self):
        mon = bp.GpuMonitor()
        mon._query = lambda: None
        mon._sample_ram = lambda: 13000.0
        snap = mon.snapshot()
        self.assertEqual(snap["samples"], 0)
        self.assertFalse(snap["cap_vram_70_pass"])
        self.assertFalse(snap["cap_gpu_util_70_pass"])

    def test_vram_or_ram_cap_violation_rejects(self):
        res = _passing_results()
        res["workloads"]["RUST_1K"]["cap_vram_70_pass"] = False
        self.assertFalse(bp.evaluate_release_gate(res)["passed"])
        res2 = _passing_results()
        res2["workloads"]["RUST_1K"]["cap_ram_peak_15g_pass"] = False
        self.assertFalse(bp.evaluate_release_gate(res2)["passed"])

    def test_tool_fidelity_failure_rejects(self):
        res = _passing_results()
        res["workloads"]["TOOL_CALLING"]["fidelity_gate"] = {"passed": False}
        self.assertFalse(bp.evaluate_release_gate(res)["passed"])

    def test_occupied_needle_failure_rejects(self):
        res = _passing_results()
        res["occupied_sweep"] = {
            "occ_124k": {
                "needle_pass": False,
                "samples": 50,
                "cap_vram_70_pass": True,
                "ram_samples": 50,
                "cap_ram_peak_15g_pass": True,
            }
        }
        self.assertFalse(bp.evaluate_release_gate(res)["passed"])


if __name__ == "__main__":
    unittest.main()
