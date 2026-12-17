#!/usr/bin/env python3
"""
Tests for Wave 12 Lane 5 & GitHub Issue #7 Reliability Certification:
  - Prolonged HTTP serving soak runner (scripts/soak_serve.py) against live serve_zako.py + mock engine
  - Issue #7 workload mix, fault injection, per-session cache isolation, idle unload/wake,
    clean restart, contract telemetry caps, soak duration disclosure, and CLI options
  - Reproducible v0.1.0 release cert manifest embedding & fail-closed gate integration (scripts/bench_protocol_v2.py)
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "engines" / "zako" / "tools"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import bench_protocol_v2 as bp
import soak_serve as soak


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


def _start_custom_mock_http(
    *,
    leak_canary: bool = False,
    vram_mib: Optional[float] = None,
    rss_mib: float = 128.0,
    threads: Optional[int] = None,
    prefix_cache_entries: int = 2,
    prefix_cache_max: int = 8,
) -> Tuple[ThreadingHTTPServer, threading.Thread, int]:
    """Lightweight stdlib HTTP server for deterministic telemetry & cache-leak fault testing."""
    seen_canaries: List[str] = []
    lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _write_json(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.split("?", 1)[0] == "/health":
                snap: Dict[str, Any] = {
                    "status": "ok",
                    "ready": True,
                    "backend": "mock-telemetry (rtx3050-6gb)",
                    "rss_mib": rss_mib,
                    "requests_active": 0,
                    "queue_depth": 0,
                    "requests_cancelled": 0,
                    "engine_restarts": 0,
                    "max_concurrent": 2,
                    "max_queue": 4,
                    "max_seq": 4096,
                    "prefix_cache": {
                        "enabled": True,
                        "hits": 3,
                        "misses": 2,
                        "entries": prefix_cache_entries,
                        "max_entries": prefix_cache_max,
                        "evictions": 0,
                    },
                }
                if vram_mib is not None:
                    snap["vram_mib"] = vram_mib
                if threads is not None:
                    snap["threads"] = threads
                self._write_json(200, snap)
                return
            self._write_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/v1/chat/completions":
                self._write_json(404, {"error": "not found"})
                return
            clen = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(clen)
            try:
                body = json.loads(raw.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("not object")
            except Exception:
                self._write_json(400, {"error": "invalid json"})
                return

            messages = body.get("messages") or []
            sys_txt = " ".join(str(m.get("content") or "") for m in messages if m.get("role") == "system")
            own_canary = ""
            for tok in sys_txt.split():
                clean = tok.strip(".,;:")
                if clean.startswith("ZAKO_CANARY_"):
                    own_canary = clean
                    with lock:
                        if clean not in seen_canaries:
                            seen_canaries.append(clean)
                    break

            reply = f"ok {own_canary}".strip()
            if leak_canary:
                with lock:
                    others = [c for c in seen_canaries if c != own_canary]
                    if others:
                        reply = f"leaked {others[0]}"

            if body.get("stream"):
                chunk = json.dumps({"choices": [{"delta": {"content": reply}}]}).encode("utf-8")
                sse = b"data: " + chunk + b"\n\ndata: [DONE]\n\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(sse)))
                self.end_headers()
                self.wfile.write(sse)
                return

            self._write_json(
                200,
                {
                    "id": "chatcmpl-mock",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
                },
            )

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(httpd.server_address[1])
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, t, port




class TestIssue7ReliabilityCertification(unittest.TestCase):



    def test_session_isolation_detects_cross_session_cache_contamination(self) -> None:
        # Clean server with self-canary echo passes
        httpd_ok, t_ok, port_ok = _start_custom_mock_http(leak_canary=False)
        try:
            rep_ok = soak.run_soak(
                url=f"http://127.0.0.1:{port_ok}",
                requests_count=4,
                concurrency=2,
                cancel_rate=0.0,
                health_poll_interval=0.05,
                test_session_isolation=True,
                session_isolation_sessions=4,
                session_isolation_rounds=2,
                session_isolation_require_echo=True,
            )
            self.assertTrue(rep_ok["passed"], rep_ok["failures"])
            self.assertEqual(rep_ok["session_isolation"]["contaminations"], 0)
            self.assertTrue(rep_ok["reliability_invariants"]["zero_cache_contamination"])
        finally:
            httpd_ok.shutdown()
            httpd_ok.server_close()
            t_ok.join(timeout=2.0)

        # Leaky server MUST fail closed with contamination count > 0
        httpd_bad, t_bad, port_bad = _start_custom_mock_http(leak_canary=True)
        try:
            rep_bad = soak.run_soak(
                url=f"http://127.0.0.1:{port_bad}",
                requests_count=2,
                concurrency=1,
                cancel_rate=0.0,
                health_poll_interval=0.05,
                test_session_isolation=True,
                session_isolation_sessions=3,
                session_isolation_rounds=2,
            )
            self.assertFalse(rep_bad["passed"])
            self.assertFalse(rep_bad["checks"]["session_isolation_ok"])
            self.assertGreater(rep_bad["session_isolation"]["contaminations"], 0)
            self.assertFalse(rep_bad["reliability_invariants"]["zero_cache_contamination"])
        finally:
            httpd_bad.shutdown()
            httpd_bad.server_close()
            t_bad.join(timeout=2.0)

    def test_contract_telemetry_caps_vram_rss_threads_and_cache_bounds(self) -> None:
        # Verify profile contracts match engine_contracts.hpp
        p3050 = soak.resolve_contract_profile("rtx3050-6gb")
        self.assertEqual(p3050["max_vram_cap_mb"], 5050.0)
        self.assertEqual(p3050["max_ram_cap_mb"], 10000.0)
        self.assertEqual(p3050["max_cpu_threads"], 8)

        p5070 = soak.resolve_contract_profile("rtx5070ti-16gb")
        self.assertEqual(p5070["max_vram_cap_mb"], 11412.0)
        self.assertEqual(p5070["max_ram_cap_mb"], 10000.0)
        self.assertEqual(p5070["max_cpu_threads"], 12)

        pgb10 = soak.resolve_contract_profile("gb10-30gb")
        self.assertEqual(pgb10["max_vram_cap_mb"], 30720.0)
        self.assertEqual(pgb10["max_ram_cap_mb"], 30720.0)
        self.assertEqual(pgb10["max_cpu_threads"], 8)

        # Within caps passes
        httpd_ok, t_ok, port_ok = _start_custom_mock_http(
            vram_mib=4800.0, rss_mib=1024.0, threads=8, prefix_cache_entries=6, prefix_cache_max=8
        )
        try:
            rep = soak.run_soak(
                url=f"http://127.0.0.1:{port_ok}",
                requests_count=4,
                concurrency=1,
                cancel_rate=0.0,
                profile="rtx3050-6gb",
                max_threads=12,
                health_poll_interval=0.05,
            )
            self.assertTrue(rep["passed"], rep["failures"])
            self.assertTrue(rep["checks"]["contract_caps_ok"])
            self.assertEqual(rep["telemetry"]["vram_mib"]["peak"], 4800.0)
            self.assertEqual(rep["telemetry"]["threads"]["peak"], 8)
            self.assertTrue(rep["telemetry"]["prefix_cache"]["bounded"])
        finally:
            httpd_ok.shutdown()
            httpd_ok.server_close()
            t_ok.join(timeout=2.0)

        # Exceeding VRAM cap, thread cap, and prefix_cache max_entries fails closed
        httpd_bad, t_bad, port_bad = _start_custom_mock_http(
            vram_mib=5600.0, rss_mib=1024.0, threads=24, prefix_cache_entries=12, prefix_cache_max=8
        )
        try:
            rep_bad = soak.run_soak(
                url=f"http://127.0.0.1:{port_bad}",
                requests_count=4,
                concurrency=1,
                cancel_rate=0.0,
                profile="rtx3050-6gb",
                max_threads=12,
                health_poll_interval=0.05,
            )
            self.assertFalse(rep_bad["passed"])
            self.assertFalse(rep_bad["checks"]["contract_caps_ok"])
            self.assertFalse(rep_bad["telemetry"]["vram_mib"]["within_cap"])
            self.assertFalse(rep_bad["telemetry"]["threads"]["within_cap"])
            self.assertFalse(rep_bad["telemetry"]["prefix_cache"]["bounded"])
            self.assertFalse(rep_bad["reliability_invariants"]["bounded_resources"])
            self.assertFalse(rep_bad["reliability_invariants"]["zero_ooms"])
        finally:
            httpd_bad.shutdown()
            httpd_bad.server_close()
            t_bad.join(timeout=2.0)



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


class TestWave2TelemetrySeparation(unittest.TestCase):
    def test_nvidia_na_and_process_vram_helpers(self) -> None:
        from unittest import mock

        with mock.patch.object(soak.subprocess, "check_output", return_value="[N/A]\n"):
            self.assertIsNone(soak._poll_nvidia_vram_mib())

        with mock.patch.object(
            soak.subprocess,
            "check_output",
            return_value="7001, 10940\n8002, 2100\n",
        ):
            self.assertEqual(soak._poll_process_vram_mib([7001]), 10940.0)
            self.assertIsNone(soak._poll_process_vram_mib([9999]))

