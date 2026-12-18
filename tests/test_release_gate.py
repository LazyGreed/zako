import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_protocol_v2 as bp

DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"
REQUIRED_PROFILES = {"rtx5070ti": "release_cert_256k_sm120.json", "rtx3050": "release_cert_256k_sm86.json"}
REQUIRED_V010_GATES = ("full_256k", "heldout", "quality", "soak", "spec_distribution", "manifest")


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


def _stored_receipt(name):
    return json.loads((DOCS_DIR / name).read_text(encoding="utf-8"))


def replay_certificate(receipt, profile):
    """Offline replay of one stored GPU certificate against the release-gate contract.

    Reads stored JSON only: it never samples hardware and the result is stamped as
    replay evidence so a passing replay cannot be counted as a GPU run.
    """
    failures = []
    if receipt.get("profile") != profile:
        failures.append(f"certificate: profile={receipt.get('profile')} != {profile}")
    if receipt.get("passed") is not True:
        failures.append("certificate: passed is not True")
    for recorded in receipt.get("failures") or []:
        failures.append(f"certificate: recorded failure: {recorded}")
    manifest = receipt.get("manifest") if isinstance(receipt.get("manifest"), dict) else {}
    if not manifest.get("git_sha") or manifest.get("git_sha") == "unknown":
        failures.append("manifest: missing git_sha")
    gates = (receipt.get("v010_gates") or {}).get("gates") or {}
    for name in REQUIRED_V010_GATES:
        if gates.get(name) is not True:
            failures.append(f"gate[{name}]: missing or failed")
    return {
        "passed": not failures,
        "profile": profile,
        "gates": {name: gates.get(name) is True for name in REQUIRED_V010_GATES},
        "failures": failures,
        "evidence_kind": "offline_replay",
        "gpu_run": False,
    }


def replay_stored_certificates(receipts):
    """Replay stored certificates for every required profile; missing profiles reject."""
    replayed = {}
    failures = []
    for profile in REQUIRED_PROFILES:
        receipt = receipts.get(profile)
        if receipt is None:
            failures.append(f"{profile}: missing stored receipt")
            continue
        result = replay_certificate(receipt, profile)
        replayed[profile] = result
        failures.extend(f"{profile}: {failure}" for failure in result["failures"])
    return {
        "passed": not failures,
        "profiles": replayed,
        "failures": failures,
        "evidence_kind": "offline_replay",
        "gpu_run": False,
    }


def replay_gate_inputs(receipt, profile):
    """Re-check a stored GPU receipt's raw gate inputs with the release-gate checkers."""
    budget = bp.get_budget(profile)
    failures = []
    gates = {}

    def run(name, data, checker):
        if data is None:
            failures.append(f"{name}: missing stored gate input")
            gates[name] = False
            return
        before = len(failures)
        checker(data)
        gates[name] = len(failures) == before

    run("full_256k", receipt.get("full_256k_32k"), lambda d: bp._check_full_256k_gate(d, budget, failures))
    run("heldout", receipt.get("heldout_coding_12"), lambda d: bp._check_heldout_gate(d, failures))
    quality = receipt.get("quality_20_pass_at_1", receipt.get("quality_pass_at_1_20"))
    run("quality", quality, lambda d: bp._check_quality_gate(d, failures))
    soak = receipt.get("http_soak", receipt.get("soak_serve"))
    run("soak", soak, lambda d: bp._check_soak_gate(d, failures))
    return {
        "passed": not failures,
        "profile": profile,
        "gates": gates,
        "failures": failures,
        "evidence_kind": "offline_replay",
        "gpu_run": False,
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


class TestStoredReceiptReplay(unittest.TestCase):
    def _required_receipts(self):
        return {profile: _stored_receipt(name) for profile, name in REQUIRED_PROFILES.items()}

    def test_required_profiles_replay_offline(self):
        replay = replay_stored_certificates(self._required_receipts())
        self.assertTrue(replay["passed"], replay["failures"])
        for profile, result in replay["profiles"].items():
            self.assertTrue(all(result["gates"].values()), f"{profile}: {result['gates']}")

    def test_missing_profile_rejects(self):
        replay = replay_stored_certificates({"rtx5070ti": _stored_receipt(REQUIRED_PROFILES["rtx5070ti"])})
        self.assertFalse(replay["passed"])
        self.assertTrue(any("rtx3050" in f and "missing" in f for f in replay["failures"]), replay["failures"])

    def test_missing_or_failed_gate_rejects(self):
        for mutation in ("missing", "failed", "certificate"):
            with self.subTest(mutation=mutation):
                cert = _stored_receipt(REQUIRED_PROFILES["rtx3050"])
                if mutation == "missing":
                    cert["v010_gates"]["gates"].pop("soak")
                elif mutation == "failed":
                    cert["v010_gates"]["gates"]["heldout"] = False
                else:
                    cert["passed"] = False
                replay = replay_stored_certificates({"rtx3050": cert, "rtx5070ti": _stored_receipt(REQUIRED_PROFILES["rtx5070ti"])})
                self.assertFalse(replay["passed"], mutation)

    def test_stored_raw_gate_inputs_pass_and_tamper_rejects(self):
        replay = replay_gate_inputs(_stored_receipt("eval_v010_sm86.json"), "rtx3050")
        self.assertTrue(replay["passed"], replay["failures"])
        self.assertTrue(all(replay["gates"].values()), replay["gates"])

        tampered = _stored_receipt("eval_v010_sm86.json")
        tampered["full_256k_32k"]["needle_256k"]["exact_match"] = False
        self.assertFalse(replay_gate_inputs(tampered, "rtx3050")["passed"])

        tampered = _stored_receipt("eval_v010_sm86.json")
        tampered["heldout_coding_12"]["summary_by_mode"]["hybrid"]["pass_rate"] = 0.1
        self.assertFalse(replay_gate_inputs(tampered, "rtx3050")["passed"])

        tampered = _stored_receipt("eval_v010_sm86.json")
        tampered["soak_serve"]["counts"]["observed_cancels"] += 1
        self.assertFalse(replay_gate_inputs(tampered, "rtx3050")["passed"])

    def test_offline_replay_never_counts_as_gpu_run(self):
        class _NoGpu:
            def __init__(self, *args, **kwargs):
                raise AssertionError("offline replay must not sample the GPU")

        with mock.patch.object(bp, "GpuMonitor", _NoGpu):
            cert_replay = replay_stored_certificates(self._required_receipts())
            raw_replay = replay_gate_inputs(_stored_receipt("eval_v010_sm86.json"), "rtx3050")
        for replay in (cert_replay, raw_replay):
            self.assertTrue(replay["passed"], replay["failures"])
            self.assertFalse(replay["gpu_run"])
            self.assertEqual(replay["evidence_kind"], "offline_replay")
            for field in ("samples", "ram_samples", "vram_peak_mib", "telemetry"):
                self.assertNotIn(field, replay)


if __name__ == "__main__":
    unittest.main()
