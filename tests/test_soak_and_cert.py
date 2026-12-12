#!/usr/bin/env python3
"""
Tests for Wave 12 Lane 5:
  - Prolonged HTTP serving soak runner (scripts/soak_serve.py) against live serve_zako.py + mock engine
  - Reproducible v0.1.0 release cert manifest embedding & fail-closed gate integration (scripts/bench_protocol_v2.py)
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "engines" / "zako" / "tools"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import bench_protocol_v2 as bp
import serve_zako as srv
import soak_serve as soak
from test_serve_zako import _start_test_server, _stop_test_server


def _passing_base_results(profile: str = "rtx5070ti") -> Dict[str, Any]:
    return {
        "profile": profile,
        "greedy_parity": {"passed": True, "diffs": 0},
        "spec_distribution": {"passed": True, "p_value": 0.42},
        "workloads": {
            "RUST_1K": {
                "samples": 40,
                "cap_vram_pass": True,
                "vram_peak_mib": 10800.0 if profile == "rtx5070ti" else 4900.0,
                "vram_peak_pct": 66.2 if profile == "rtx5070ti" else 80.0,
                "ram_samples": 40,
                "ram_peak_mib": 8400.0,
                "rss_mib": 8400.0,
                "cap_ram_peak_pass": True,
            },
        },
    }


def _passing_full_256k(profile: str = "rtx5070ti") -> Dict[str, Any]:
    vram = 11100.0 if profile == "rtx5070ti" else 4950.0
    return {
        "track": "lamq14",
        "mode": "hybrid",
        "max_seq": 262144,
        "all_passed": True,
        "needle_256k": {
            "passed": True,
            "prompt_len": 250000,
            "exact_match": True,
            "peak_ram_mib": 9100.0,
            "peak_vram_mib": vram,
            "ram_cap_pass": True,
            "vram_cap_pass": True,
        },
        "gen_32k": {
            "passed": True,
            "prompt_len": 512,
            "target_gen_len": 32768,
            "actual_gen_len": 32768,
            "invalid_token_count": 0,
            "has_nan_or_cuda_err": False,
            "peak_ram_mib": 9200.0,
            "peak_vram_mib": vram,
            "ram_cap_pass": True,
            "vram_cap_pass": True,
        },
    }


def _passing_heldout() -> Dict[str, Any]:
    return {
        "benchmark": "humaneval_plus",
        "total": 164,
        "passed_count": 132,
        "pass_at_1": 0.8049,
        "passed": True,
    }


def _passing_quality() -> Dict[str, Any]:
    return {
        "schema": "qwen4.quality.result",
        "schema_version": 1,
        "summary": {
            "cases": 20,
            "scored": 20,
            "passed": 18,
            "accuracy": 0.90,
        },
    }


def _passing_soak() -> Dict[str, Any]:
    return {
        "passed": True,
        "counts": {
            "total_requests": 48,
            "sync_ok": 18,
            "sse_ok": 18,
            "completed_ok": 36,
            "expected_cancels": 8,
            "observed_cancels": 8,
            "http_429": 4,
            "unexpected_errors": 0,
        },
        "health": {
            "samples": 25,
            "requests_active_end": 0,
            "queue_depth_end": 0,
            "engine_restarts": 0,
            "rss_baseline_mib": 42.0,
            "rss_peak_mib": 44.5,
            "rss_final_mib": 43.0,
            "rss_drift_mib": 2.5,
            "max_rss_drift_mib": 64.0,
        },
    }


class TestProlongedSoakServe(unittest.TestCase):
    def test_multi_client_soak_40plus_mixed_sync_sse_cancel_and_429(self) -> None:
        # max_queue=2 + max_concurrent=1 => capacity 3; burst_429=8 guarantees 429s
        # token_delay=0.008 ensures SLOW (16 tokens => ~128ms) stays mid-stream for deterministic cancel
        httpd, ctx, t, port = _start_test_server(token_delay=0.008, max_queue=2)
        try:
            report = soak.run_soak(
                url=f"http://127.0.0.1:{port}",
                requests_count=42,
                concurrency=2,
                cancel_rate=0.25,
                burst_429=8,
                max_rss_drift_mib=64.0,
                health_poll_interval=0.08,
                request_timeout=15.0,
                seed=7,
            )
            self.assertTrue(report["passed"], f"Soak failed: {report['failures']} | errors={report['errors']}")
            counts = report["counts"]
            health = report["health"]

            self.assertGreaterEqual(counts["total_requests"], 48)
            self.assertGreater(counts["sync_ok"], 0)
            self.assertGreater(counts["sse_ok"], 0)
            self.assertGreater(counts["expected_cancels"], 0)
            self.assertEqual(counts["observed_cancels"], counts["expected_cancels"])
            self.assertGreater(counts["burst_429"], 0)
            self.assertEqual(counts["unexpected_errors"], 0)

            self.assertEqual(health["requests_active_end"], 0)
            self.assertEqual(health["queue_depth_end"], 0)
            self.assertEqual(health["engine_restarts"], 0)
            self.assertLessEqual(health["rss_drift_mib"], 64.0)
            self.assertGreaterEqual(health["samples"], 2)
        finally:
            _stop_test_server(httpd, ctx, t)

    def test_soak_cli_writes_json_report(self) -> None:
        httpd, ctx, t, port = _start_test_server(token_delay=0.006, max_queue=4)
        try:
            with tempfile.TemporaryDirectory() as td:
                out_path = Path(td) / "soak_report.json"
                rc = soak.main(
                    [
                        "--url",
                        f"http://127.0.0.1:{port}",
                        "--requests",
                        "12",
                        "--concurrency",
                        "2",
                        "--cancel-rate",
                        "0.25",
                        "--burst-429",
                        "8",
                        "--max-rss-drift-mib",
                        "64",
                        "--out",
                        str(out_path),
                    ]
                )
                self.assertEqual(rc, 0)
                data = json.loads(out_path.read_text(encoding="utf-8"))
                self.assertTrue(data["passed"], data["failures"])
                self.assertEqual(data["health"]["requests_active_end"], 0)
                self.assertEqual(data["counts"]["observed_cancels"], data["counts"]["expected_cancels"])
        finally:
            _stop_test_server(httpd, ctx, t)


class TestV010CertIntegration(unittest.TestCase):
    def test_manifest_automatically_embedded_in_release_cert(self) -> None:
        cert = bp.evaluate_release_gate(_passing_base_results("rtx5070ti"), profile="rtx5070ti")
        self.assertTrue(cert["passed"], cert["failures"])
        self.assertIn("manifest", cert)
        m = cert["manifest"]
        self.assertIsInstance(m.get("git_sha"), str)
        self.assertNotEqual(m["git_sha"], "")
        self.assertNotEqual(m["git_sha"], "unknown")
        self.assertIsInstance(m.get("dirty"), bool)
        self.assertIn("cxx_version", m)
        self.assertIn("nvcc_version", m)
        self.assertIsInstance(m.get("binaries_sha256"), dict)
        self.assertIn("git", m)
        self.assertIn("toolchain", m)
        self.assertIn("binaries", m)

    def test_v010_gates_all_pass_and_cert_records_status(self) -> None:
        cert = bp.evaluate_release_gate(
            _passing_base_results("rtx5070ti"),
            profile="rtx5070ti",
            require_v010_gates=True,
            full_256k=_passing_full_256k("rtx5070ti"),
            heldout=_passing_heldout(),
            quality=_passing_quality(),
            soak=_passing_soak(),
        )
        self.assertTrue(cert["passed"], cert["failures"])
        self.assertIn("v010_gates", cert)
        gates = cert["v010_gates"]["gates"]
        for k in ("full_256k", "heldout", "quality", "soak", "spec_distribution", "manifest"):
            self.assertTrue(gates[k], f"Expected gate {k}=True, got {gates}")

    def test_v010_gates_fail_closed_when_any_gate_missing(self) -> None:
        base = _passing_base_results("rtx5070ti")
        full_kwargs = dict(
            full_256k=_passing_full_256k("rtx5070ti"),
            heldout=_passing_heldout(),
            quality=_passing_quality(),
            soak=_passing_soak(),
        )
        for missing_key in ("full_256k", "heldout", "quality", "soak"):
            kw = dict(full_kwargs)
            kw[missing_key] = None
            cert = bp.evaluate_release_gate(base, profile="rtx5070ti", require_v010_gates=True, **kw)
            self.assertFalse(cert["passed"], f"Should fail closed when {missing_key} is missing")
            self.assertTrue(
                any(missing_key in f for f in cert["failures"]),
                f"Expected failure mentioning {missing_key}, got {cert['failures']}",
            )

        # Missing spec_distribution must also fail closed under require_v010_gates
        no_dist = _passing_base_results("rtx5070ti")
        del no_dist["spec_distribution"]
        cert_nd = bp.evaluate_release_gate(no_dist, profile="rtx5070ti", require_v010_gates=True, **full_kwargs)
        self.assertFalse(cert_nd["passed"])
        self.assertTrue(any("spec_distribution" in f for f in cert_nd["failures"]), cert_nd["failures"])

    def test_v010_gates_fail_closed_when_any_gate_fails(self) -> None:
        base = _passing_base_results("rtx5070ti")

        # 1. full_256k short context (<245K) or short gen (<32K)
        bad_256k = _passing_full_256k("rtx5070ti")
        bad_256k["needle_256k"]["prompt_len"] = 65536
        cert = bp.evaluate_release_gate(
            base,
            profile="rtx5070ti",
            require_v010_gates=True,
            full_256k=bad_256k,
            heldout=_passing_heldout(),
            quality=_passing_quality(),
            soak=_passing_soak(),
        )
        self.assertFalse(cert["passed"])
        self.assertTrue(any("prompt_len" in f for f in cert["failures"]), cert["failures"])

        # 2. heldout below floor
        bad_heldout = _passing_heldout()
        bad_heldout["pass_at_1"] = 0.25
        bad_heldout["passed"] = False
        cert = bp.evaluate_release_gate(
            base,
            profile="rtx5070ti",
            require_v010_gates=True,
            full_256k=_passing_full_256k("rtx5070ti"),
            heldout=bad_heldout,
            quality=_passing_quality(),
            soak=_passing_soak(),
        )
        self.assertFalse(cert["passed"])
        self.assertTrue(any("heldout" in f for f in cert["failures"]), cert["failures"])

        # 3. quality below floor
        bad_quality = _passing_quality()
        bad_quality["summary"]["accuracy"] = 0.40
        cert = bp.evaluate_release_gate(
            base,
            profile="rtx5070ti",
            require_v010_gates=True,
            full_256k=_passing_full_256k("rtx5070ti"),
            heldout=_passing_heldout(),
            quality=bad_quality,
            soak=_passing_soak(),
        )
        self.assertFalse(cert["passed"])
        self.assertTrue(any("quality" in f for f in cert["failures"]), cert["failures"])

        # 4. soak stuck slot / cancel mismatch
        bad_soak = _passing_soak()
        bad_soak["health"]["requests_active_end"] = 1
        cert = bp.evaluate_release_gate(
            base,
            profile="rtx5070ti",
            require_v010_gates=True,
            full_256k=_passing_full_256k("rtx5070ti"),
            heldout=_passing_heldout(),
            quality=_passing_quality(),
            soak=bad_soak,
        )
        self.assertFalse(cert["passed"])
        self.assertTrue(any("soak" in f for f in cert["failures"]), cert["failures"])

        # 5. invalid manifest (unknown git_sha)
        bad_manifest = {"git": {"sha": "unknown", "dirty": False}, "toolchain": {}, "binaries": {}}
        cert = bp.evaluate_release_gate(
            base,
            profile="rtx5070ti",
            require_v010_gates=True,
            full_256k=_passing_full_256k("rtx5070ti"),
            heldout=_passing_heldout(),
            quality=_passing_quality(),
            soak=_passing_soak(),
            manifest=bad_manifest,
        )
        self.assertFalse(cert["passed"])
        self.assertTrue(any("manifest" in f for f in cert["failures"]), cert["failures"])

    def test_cli_end_to_end_with_v010_json_and_jsonl_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            inp = d / "bench.json"
            f256 = d / "full256k.json"
            heldout_jsonl = d / "heldout.jsonl"
            qual = d / "quality.json"
            soak_p = d / "soak.json"
            cert_out = d / "cert.json"

            inp.write_text(json.dumps(_passing_base_results("rtx5070ti")), encoding="utf-8")
            f256.write_text(json.dumps(_passing_full_256k("rtx5070ti")), encoding="utf-8")
            heldout_jsonl.write_text(
                "\n".join(json.dumps({"id": i, "passed": i < 8}) for i in range(10)) + "\n",
                encoding="utf-8",
            )
            qual.write_text(json.dumps(_passing_quality()), encoding="utf-8")
            soak_p.write_text(json.dumps(_passing_soak()), encoding="utf-8")

            rc_ok = bp.main(
                [
                    "--input", str(inp),
                    "--profile", "rtx5070ti",
                    "--full-256k-json", str(f256),
                    "--heldout-json", str(heldout_jsonl),
                    "--quality-json", str(qual),
                    "--soak-json", str(soak_p),
                    "--require-v010-gates",
                    "--out", str(cert_out),
                ]
            )
            self.assertEqual(rc_ok, 0)
            cert = json.loads(cert_out.read_text(encoding="utf-8"))
            self.assertTrue(cert["passed"], cert["failures"])
            self.assertIn("manifest", cert)
            self.assertTrue(cert["v010_gates"]["gates"]["soak"])

            # Fail-closed CLI rejection when --soak-json is omitted under --require-v010-gates
            rc_fail = bp.main(
                [
                    "--input", str(inp),
                    "--profile", "rtx5070ti",
                    "--full-256k-json", str(f256),
                    "--heldout-json", str(heldout_jsonl),
                    "--quality-json", str(qual),
                    "--require-v010-gates",
                ]
            )
            self.assertEqual(rc_fail, 1)


if __name__ == "__main__":
    unittest.main()
