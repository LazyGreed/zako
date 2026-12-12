#!/usr/bin/env python3
"""Offline CPU-only unit tests for Wave 12 Evaluation Gate suite:
  - scripts/bench_heldout_coding.py (12 held-out tasks, 0% overlap with matrix & m4_drafter)
  - scripts/bench_quality.py (20 executable Python coding problems + pass@1 aggregation)
  - scripts/bench_baselines.py (comparison schema, honest not_installed/skipped, mock HTTP server)
"""
from __future__ import annotations

import http.server
import json
import re
import sys
import threading
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
M4_DIR = SCRIPTS_DIR / "m4_drafter"

for p in (str(SCRIPTS_DIR), str(M4_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import bench_baselines as bb
import bench_heldout_coding as bhc
import bench_p2_matrix as bpm
import bench_quality as bq
import bench_drafter_ab as bdab
import prompt_bank as pb
import prompt_bank_ext as pbe


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]{3,}", (text or "").lower()))


def _collect_existing_prompts() -> list[tuple[str, str]]:
    """Collect every prompt from bench_p2_matrix and scripts/m4_drafter/."""
    out: list[tuple[str, str]] = []

    for k, v in bpm.WORKLOADS.items():
        out.append((f"bench_p2_matrix:{k}", str(v)))

    for idx, item in enumerate(pb.CORE_PROMPTS):
        out.append((f"prompt_bank:CORE:{item[0]}:{idx}", str(item[-1])))
    for name in ("PY_TASKS", "RUST_TASKS", "CPP_CUDA_TASKS", "TS_GO_TASKS"):
        for idx, item in enumerate(getattr(pb, name, [])):
            text = item[-1] if isinstance(item, (tuple, list)) else str(item)
            out.append((f"prompt_bank:{name}:{idx}", str(text)))

    for name in ("DIFF_EDIT_SPECS", "SQL_TASKS", "TOOL_TASKS", "MULTITURN_TASKS", "REASONING_TASKS"):
        for idx, item in enumerate(getattr(pbe, name, [])):
            if isinstance(item, (tuple, list)):
                text = " ".join(str(x) for x in item[1:])
            elif isinstance(item, dict):
                text = json.dumps(item, sort_keys=True)
            else:
                text = str(item)
            out.append((f"prompt_bank_ext:{name}:{idx}", text))

    for fn_name in ("build_long_context_prompts", "build_longctx_supp_prompts"):
        fn = getattr(pbe, fn_name, None)
        if callable(fn):
            for idx, item in enumerate(fn()):
                text = item[-1] if isinstance(item, (tuple, list)) else str(item)
                out.append((f"prompt_bank_ext:{fn_name}:{idx}", str(text)))

    if hasattr(bdab, "build_9_workloads"):
        captured: list[str] = []
        class _CaptureTok:
            def encode(self, s, **kw):
                captured.append(str(s))
                return [0]
        bdab.build_9_workloads(_CaptureTok())
        for idx, text in enumerate(captured):
            out.append((f"bench_drafter_ab:{idx}", text))

    return out


class TestHeldOutCodingSuite(unittest.TestCase):
    def test_twelve_unique_tasks(self):
        self.assertEqual(len(bhc.HELDOUT_TASKS), 12)
        ids = [t.task_id for t in bhc.HELDOUT_TASKS]
        self.assertEqual(len(set(ids)), 12)

    def test_zero_prompt_overlap_with_matrix_and_m4_drafter(self):
        existing = _collect_existing_prompts()
        self.assertGreater(len(existing), 100, "Expected >100 existing prompts in matrix + m4_drafter")

        existing_norm = [(src, _normalize(txt), _token_set(txt)) for src, txt in existing]
        for task in bhc.HELDOUT_TASKS:
            h_norm = _normalize(task.prompt)
            h_toks = _token_set(task.prompt)
            for src, e_norm, e_toks in existing_norm:
                self.assertNotEqual(h_norm, e_norm, f"Exact overlap: {task.task_id} vs {src}")
                if len(e_norm) >= 40:
                    self.assertNotIn(e_norm, h_norm, f"Substring overlap ({src} in {task.task_id})")
                if len(h_norm) >= 40:
                    self.assertNotIn(h_norm, e_norm, f"Substring overlap ({task.task_id} in {src})")
                union = h_toks | e_toks
                if union:
                    jaccard = len(h_toks & e_toks) / len(union)
                    self.assertLess(
                        jaccard,
                        0.45,
                        f"High token overlap ({jaccard:.2f}) between {task.task_id} and {src}",
                    )

    def test_all_reference_solutions_pass_and_broken_fail(self):
        rep = bhc.run_dry_reference_check()
        self.assertEqual(rep["total"], 12)
        self.assertEqual(rep["passed"], 12, f"Failures: {[r for r in rep['results'] if not r['passed']]}")
        self.assertEqual(rep["pass_rate"], 1.0)

        for task in bhc.HELDOUT_TASKS:
            bad = task.verifier("not a valid solution at all")
            self.assertFalse(bad["passed"], f"Broken response unexpectedly passed for {task.task_id}")


class TestQualitySuite(unittest.TestCase):
    def test_twenty_unique_problems(self):
        self.assertEqual(len(bq.QUALITY_PROBLEMS), 20)
        ids = [p.task_id for p in bq.QUALITY_PROBLEMS]
        self.assertEqual(len(set(ids)), 20)

    def test_all_reference_solutions_pass_and_broken_fail(self):
        rep = bq.run_dry_reference_check(timeout_s=5.0)
        s = rep["summary_by_mode"]["reference"]
        self.assertEqual(s["total"], 20)
        self.assertEqual(s["passed"], 20, f"Failures: {[r for r in rep['results'] if not r['passed']]}")
        self.assertEqual(s["pass_at_1"], 1.0)

        # Broken solutions must fail
        for prob in bq.QUALITY_PROBLEMS:
            broken = f"def {prob.entry_point}(*args, **kwargs):\n    return None\n"
            if prob.entry_point[0].isupper():
                broken = f"class {prob.entry_point}:\n    def __init__(self, *a, **kw): pass\n    def get(self, k): return -999\n    def put(self, k, v): pass\n"
            res = bq.evaluate_solution(prob, broken, timeout_s=3.0)
            self.assertFalse(res["passed"], f"Broken solution unexpectedly passed {prob.task_id}")

    def test_syntax_error_and_timeout_handling(self):
        p0 = bq.QUALITY_PROBLEMS[0]
        syn = bq.evaluate_solution(p0, "def rle_encode(:\n    pass", timeout_s=2.0)
        self.assertFalse(syn["passed"])
        self.assertIn("syntax_error", syn["reason"])

        loop = bq.evaluate_solution(p0, "def rle_encode(s):\n    while True: pass\n", timeout_s=0.4)
        self.assertFalse(loop["passed"])
        self.assertIn("timeout", loop["reason"])

    def test_extract_and_summarize_quality_results(self):
        fenced = "Here is the solution:\n```python\ndef foo():\n    return 1\n```\nDone."
        self.assertEqual(bq.extract_python_code(fenced), "def foo():\n    return 1")

        rows = [
            {"mode": "nospec", "task_id": "HQ01", "passed": True, "decode_tps": 20.0},
            {"mode": "nospec", "task_id": "HQ02", "passed": True, "decode_tps": 20.0},
            {"mode": "hybrid", "task_id": "HQ01", "passed": True, "decode_tps": 35.0},
            {"mode": "hybrid", "task_id": "HQ02", "passed": True, "decode_tps": 37.0},
            {"mode": "dflash_bad", "task_id": "HQ01", "passed": True, "decode_tps": 40.0},
            {"mode": "dflash_bad", "task_id": "HQ02", "passed": False, "decode_tps": 40.0},
        ]
        summary = bq.summarize_quality_results(rows, max_allowed_drop=0.05)
        self.assertEqual(summary["nospec"]["pass_at_1"], 1.0)
        self.assertEqual(summary["hybrid"]["delta_vs_nospec"], 0.0)
        self.assertTrue(summary["hybrid"]["quality_preserved"])
        self.assertEqual(summary["dflash_bad"]["delta_vs_nospec"], -0.5)
        self.assertFalse(summary["dflash_bad"]["quality_preserved"])


class _MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    responses_by_prompt_substr: dict[str, str] = {}

    def log_message(self, format, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        prompt = body["messages"][-1]["content"]
        reply = ""
        for k, v in self.responses_by_prompt_substr.items():
            if k in prompt:
                reply = v
                break
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            # Split into 2 SSE chunks
            mid = max(1, len(reply) // 2)
            for chunk in (reply[:mid], reply[mid:]):
                ev = {"choices": [{"delta": {"content": chunk}}]}
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            out = {
                "choices": [{"message": {"role": "assistant", "content": reply}}],
                "usage": {"completion_tokens": max(1, len(reply.split()))},
            }
            self.wfile.write(json.dumps(out).encode("utf-8"))


class TestBaselinesHarness(unittest.TestCase):
    def test_honest_not_installed_and_schema(self):
        missing = bb.run_llama_cli_baseline(
            name="llama.cpp (llama-cli)",
            binary_path="/nonexistent/path/llama-cli",
            model_path=None,
            tasks=bhc.HELDOUT_TASKS[:2],
        )
        self.assertEqual(missing["status"], "not_installed")
        self.assertIsNone(missing["mean_decode_tps"])
        self.assertIsNone(missing["pass_rate"])

        rep = bb.build_comparison_report(
            task_ids=[t.task_id for t in bhc.HELDOUT_TASKS[:2]],
            max_new=256,
            engines=[missing],
            detected_binaries={"llama-cli": None, "ollama": "/usr/local/bin/ollama"},
        )
        self.assertEqual(rep["schema_version"], "baseline_comparison_v1")
        md = bb.render_markdown_table(rep)
        self.assertIn("`not_installed`", md)
        self.assertIn("llama.cpp (llama-cli)", md)

    def test_mock_openai_endpoint_streaming_and_nonstreaming(self):
        tasks = [bhc.HELDOUT_BY_ID["json_schema_repair"], bhc.HELDOUT_BY_ID["bash_git_tool_call"]]
        _MockOpenAIHandler.responses_by_prompt_substr = {
            "sensor telemetry packet": tasks[0].reference_solution,
            "git_ops": tasks[1].reference_solution,
        }
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{port}/v1"
            res_stream = bb.run_openai_baseline(
                name="mock-sse",
                base_url=url,
                model="mock-model",
                tasks=tasks,
                stream=True,
            )
            self.assertEqual(res_stream["status"], "ok")
            self.assertEqual(res_stream["passed"], 2)
            self.assertEqual(res_stream["pass_rate"], 1.0)
            self.assertGreater(res_stream["mean_decode_tps"], 0.0)

            res_sync = bb.run_openai_baseline(
                name="mock-json",
                base_url=url,
                model="mock-model",
                tasks=tasks,
                stream=False,
            )
            self.assertEqual(res_sync["status"], "ok")
            self.assertEqual(res_sync["passed"], 2)

            rep = bb.build_comparison_report(
                task_ids=[t.task_id for t in tasks],
                max_new=256,
                engines=[res_stream, res_sync],
                detected_binaries={"llama-cli": None},
            )
            md = bb.render_markdown_table(rep)
            self.assertIn("mock-sse", md)
            self.assertIn("mock-json", md)
            self.assertIn("2/2 (100.0%)", md)
        finally:
            server.shutdown()
            server.server_close()

    def test_llama_cli_nonzero_exit_returns_error(self):
        import os
        import stat
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            fake_cli = Path(td) / "llama-cli"
            fake_cli.write_text("#!/bin/sh\necho 'boom: failed to load model' >&2\nexit 2\n")
            fake_cli.chmod(fake_cli.stat().st_mode | stat.S_IXUSR)
            fake_model = Path(td) / "dummy.gguf"
            fake_model.write_bytes(b"GGUF")

            res = bb.run_llama_cli_baseline(
                name="llama.cpp (failing)",
                binary_path=str(fake_cli),
                model_path=str(fake_model),
                tasks=bhc.HELDOUT_TASKS[:1],
            )
            self.assertEqual(res["status"], "error")
            self.assertIsNone(res["passed"])
            self.assertIsNone(res["pass_rate"])
            self.assertIn("exit_code=2", res["reason"])
            self.assertIn("boom: failed to load model", res["reason"])

    def test_openai_sse_reasoning_content_parsing(self):
        class _ReasoningSSEHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                prompt = body["messages"][-1]["content"]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if "only_reasoning" in prompt:
                    events = [
                        {"choices": [{"delta": {"reasoning_content": "thinking step 1 "}}]},
                        {"choices": [{"delta": {"reasoning_content": "final thought"}}]},
                    ]
                else:
                    events = [
                        {"choices": [{"delta": {"reasoning_content": "step 1: analyze "}}]},
                        {"choices": [{"delta": {"reasoning_content": "step 2: answer"}}]},
                        {"choices": [{"delta": {"content": "42"}}]},
                    ]
                for ev in events:
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ReasoningSSEHandler)
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{port}/v1"
            both = bb.query_openai_compatible(url, "mock-r", "with_content", stream=True)
            self.assertEqual(both["text"], "42")
            self.assertEqual(both["reasoning_text"], "step 1: analyze step 2: answer")
            self.assertEqual(both["completion_tokens"], 3)
            self.assertGreater(both["decode_tps"], 0.0)

            only_r = bb.query_openai_compatible(url, "mock-r", "only_reasoning", stream=True)
            self.assertEqual(only_r["text"], "thinking step 1 final thought")
            self.assertEqual(only_r["reasoning_text"], "thinking step 1 final thought")
            self.assertEqual(only_r["completion_tokens"], 2)
            self.assertGreater(only_r["decode_tps"], 0.0)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
