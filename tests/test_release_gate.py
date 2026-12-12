import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_protocol_v2 as bp


def _passing_results(profile="rtx5070ti"):
    if profile == "rtx3050":
        vram_mib, vram_pct, ram_mib = 4900.0, 79.8, 9850.0
    else:
        vram_mib, vram_pct, ram_mib = 11250.0, 69.0, 7800.0
    return {
        "profile": profile,
        "greedy_parity": {"passed": True, "RUST_1K": {"matched": 256, "total": 256, "first_diff_idx": None}},
        "prefix_cache": {
            "cases": [
                {"case": "turn1_cold", "token_diffs": 0, "gen_len": 32},
                {"case": "turn1_exact_repeat", "token_diffs": 0, "gen_len": 32},
            ]
        },
        "spec_distribution": {"passed": True, "tvd": 0.02},
        "workloads": {
            "RUST_1K": {
                "samples": 120,
                "cap_vram_pass": True,
                "vram_peak_mib": vram_mib,
                "vram_peak_pct": vram_pct,
                "gpu_util_mean_pct": 49.3,
                "ram_samples": 120,
                "ram_peak_mib": ram_mib,
                "rss_mib": ram_mib,
                "cap_ram_peak_pass": True,
                "accounting": {
                    "engine": {"ram_peak_mib": ram_mib - 200.0, "vram_peak_mib": vram_mib},
                    "process": {"ram_peak_mib": 120.0},
                    "service": {"ram_peak_mib": ram_mib, "vram_peak_mib": vram_mib, "vram_peak_pct": vram_pct},
                },
                "fidelity_gate": None,
            },
            "TOOL_CALLING": {
                "samples": 45,
                "cap_vram_pass": True,
                "vram_peak_mib": vram_mib,
                "vram_peak_pct": vram_pct,
                "gpu_util_mean_pct": 49.0,
                "ram_samples": 45,
                "ram_peak_mib": ram_mib,
                "rss_mib": ram_mib,
                "cap_ram_peak_pass": True,
                "accounting": {
                    "engine": {"ram_peak_mib": ram_mib - 200.0, "vram_peak_mib": vram_mib},
                    "process": {"ram_peak_mib": 120.0},
                    "service": {"ram_peak_mib": ram_mib, "vram_peak_mib": vram_mib, "vram_peak_pct": vram_pct},
                },
                "fidelity_gate": {"passed": True, "checks": 5},
            },
        },
    }


class TestReleaseGate(unittest.TestCase):
    def test_clean_run_passes_both_profiles(self):
        for prof in ("rtx5070ti", "rtx3050"):
            gate = bp.evaluate_release_gate(_passing_results(prof), profile=prof, require_distribution_eq=True)
            self.assertTrue(gate["passed"], f"{prof}: {gate['failures']}")

    def test_obsolete_15g_ram_now_rejected(self):
        res = _passing_results("rtx5070ti")
        res["workloads"]["RUST_1K"]["ram_peak_mib"] = 13498.0
        res["workloads"]["RUST_1K"]["rss_mib"] = 13498.0
        gate = bp.evaluate_release_gate(res, profile="rtx5070ti")
        self.assertFalse(gate["passed"])
        self.assertTrue(any("10000.0 MiB" in f for f in gate["failures"]), gate["failures"])

    def test_service_wide_ram_overflow_rejected(self):
        res = _passing_results("rtx3050")
        res["workloads"]["RUST_1K"]["accounting"]["service"]["ram_peak_mib"] = 10050.0
        gate = bp.evaluate_release_gate(res, profile="rtx3050")
        self.assertFalse(gate["passed"])
        self.assertTrue(any("accounting.service.ram_peak_mib" in f for f in gate["failures"]), gate["failures"])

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

    def test_prefix_cache_exact_repeat_divergence_rejects(self):
        res = _passing_results()
        res["prefix_cache"]["cases"][1]["token_diffs"] = 30
        gate = bp.evaluate_release_gate(res)
        self.assertFalse(gate["passed"])
        self.assertTrue(any("turn1_exact_repeat" in f for f in gate["failures"]), gate["failures"])

    def test_spec_distribution_failure_rejects(self):
        res = _passing_results()
        res["spec_distribution"] = {"passed": False, "tvd": 0.41}
        gate = bp.evaluate_release_gate(res, require_distribution_eq=True)
        self.assertFalse(gate["passed"])

    def test_zero_ram_samples_never_passes(self):
        mon = bp.GpuMonitor(profile="rtx5070ti")
        mon._query = lambda: (11000.0, 67.5, 45.0, 90.0, 50.0)
        mon._sample_ram = lambda: None
        mon.sample_once()
        snap = mon.snapshot()
        self.assertEqual(snap["ram_samples"], 0)
        self.assertFalse(snap["cap_ram_peak_pass"])
        res = _passing_results()
        res["workloads"]["RUST_1K"].update(snap)
        gate = bp.evaluate_release_gate(res)
        self.assertFalse(gate["passed"])

    def test_zero_gpu_samples_rejects(self):
        mon = bp.GpuMonitor(profile="rtx5070ti")
        mon._query = lambda: None
        mon._sample_ram = lambda: 7500.0
        mon.sample_once()
        snap = mon.snapshot()
        self.assertEqual(snap["samples"], 0)
        self.assertFalse(snap["cap_vram_pass"])

    def test_gpu_monitor_standardized_accounting(self):
        mon = bp.GpuMonitor(profile="rtx5070ti")
        mon._query = lambda: (11100.0, 68.1, 60.0, 120.0, 55.0)
        mon._sample_ram = lambda: 8100.0
        mon._sample_engine_ram = lambda: 7900.0
        mon._sample_process_ram = lambda: 150.0
        mon.sample_once()
        snap = mon.snapshot()
        self.assertTrue(snap["cap_vram_pass"])
        self.assertTrue(snap["cap_ram_peak_pass"])
        self.assertEqual(snap["accounting"]["engine"]["ram_peak_mib"], 7900.0)
        self.assertEqual(snap["accounting"]["process"]["ram_peak_mib"], 150.0)
        self.assertEqual(snap["accounting"]["service"]["ram_peak_mib"], 8100.0)

    def test_vram_or_ram_cap_violation_rejects(self):
        res = _passing_results("rtx5070ti")
        res["workloads"]["RUST_1K"]["vram_peak_pct"] = 72.5
        self.assertFalse(bp.evaluate_release_gate(res, profile="rtx5070ti")["passed"])
        res2 = _passing_results("rtx3050")
        res2["workloads"]["RUST_1K"]["vram_peak_mib"] = 5100.0
        self.assertFalse(bp.evaluate_release_gate(res2, profile="rtx3050")["passed"])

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
                "cap_vram_pass": True,
                "vram_peak_mib": 11000.0,
                "vram_peak_pct": 67.5,
                "ram_samples": 50,
                "ram_peak_mib": 8200.0,
                "cap_ram_peak_pass": True,
            }
        }
        self.assertFalse(bp.evaluate_release_gate(res)["passed"])


    def test_harness_256k_gate_accepts_clean_and_rejects_orphans_or_short_seq(self):
        res = _passing_results("rtx3050")
        res["harness_256k"] = {
            "passed": True,
            "max_seq": 262144,
            "orphan_processes": 0,
            "telemetry": {
                "samples": 80,
                "cap_vram_pass": True,
                "vram_peak_mib": 4950.0,
                "vram_peak_pct": 80.5,
                "ram_samples": 80,
                "ram_peak_mib": 9850.0,
                "rss_mib": 9850.0,
                "cap_ram_peak_pass": True,
            },
        }
        gate = bp.evaluate_release_gate(res, profile="rtx3050")
        self.assertTrue(gate["passed"], gate["failures"])

        res_orphan = _passing_results("rtx3050")
        res_orphan["harness_256k"] = dict(res["harness_256k"], orphan_processes=1)
        gate_o = bp.evaluate_release_gate(res_orphan, profile="rtx3050")
        self.assertFalse(gate_o["passed"])
        self.assertTrue(any("orphan_processes" in f for f in gate_o["failures"]), gate_o["failures"])

        res_16k = _passing_results("rtx3050")
        res_16k["harness_256k"] = dict(res["harness_256k"], max_seq=16384)
        gate_s = bp.evaluate_release_gate(res_16k, profile="rtx3050")
        self.assertFalse(gate_s["passed"])
        self.assertTrue(any("max_seq" in f for f in gate_s["failures"]), gate_s["failures"])


if __name__ == "__main__":
    unittest.main()
