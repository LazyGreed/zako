import http.client
import json
import sys
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engines" / "zako" / "tools"))
import serve_zako as srv
from zako_serving import configuration as serving_configuration
from zako_serving.service import parse_response_format
from zako_serving.telemetry import _parse_done_kv_extras


class _MinimalTokenizer:
    SPECIALS = {
        "<turn|>": 106,
        "<eos>": 1,
        "<|channel>": 100,
        "<channel|>": 101,
        "<|tool_call>": 48,
        "<tool_call|>": 49,
    }
    ID_TO_STR = {
        10: '{"name":"zako","ok":true}',
        11: "hello",
    }

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        return self.SPECIALS.get(tok_str, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [100 + i for i, _ in enumerate(text.split())] or [100]

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return "".join(self.ID_TO_STR.get(tid, f"<{tid}>") for tid in ids)

    def apply_chat_template(self, messages: List[Dict[str, Any]], **kwargs: Any) -> List[int]:
        self.last_messages = list(messages)
        ids = [2]
        for m in messages:
            ids.extend(self.encode(str(m.get("content") or "")))
        return ids


class _RecordingWorker:
    def __init__(self, *, cached_tokens: int = 12, batch_mode: bool = False):
        self.cmd = ["zako-gemma4", "--model", "fake.g4fp4"] + (
            ["--serve-batch", "--max-slots", "4"] if batch_mode else ["--serve-stdin"]
        )
        self.batch_mode = batch_mode
        self.max_inflight = 4 if batch_mode else 1
        self.restarts = 0
        self.cached_tokens = cached_tokens
        self.calls: List[Dict[str, Any]] = []

    def is_ready(self) -> bool:
        return True

    def backend_status(self) -> str:
        return "ready"

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def stream_tokens(
        self,
        prompt_ids: List[int],
        max_new: int,
        stop_ids: List[int],
        mode: Optional[str] = None,
        timeout_s: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
        sampling: Optional[Dict[str, Any]] = None,
    ):
        self.calls.append({
            "prompt_ids": list(prompt_ids),
            "max_new": max_new,
            "stop_ids": list(stop_ids),
            "sampling": dict(sampling or {}),
        })
        yield ("tokens", [10, 106])
        yield (
            "done",
            {
                "completion_tokens": 2,
                "prefill_tps": 1200.0,
                "decode_tps": 48.0,
                "avg_accept": 1.0,
                "cached_tokens": self.cached_tokens,
            },
        )


class TestResponseFormatAndGrammarForwarding(unittest.TestCase):
    def test_parse_response_format_modes(self):
        self.assertEqual(parse_response_format({})["grammar_mode"], "none")
        self.assertEqual(
            parse_response_format({"response_format": {"type": "text"}})["grammar_mode"],
            "none",
        )
        rf_obj = parse_response_format({"response_format": {"type": "json_object"}})
        self.assertEqual(rf_obj["grammar_mode"], "json_object")
        self.assertEqual(rf_obj["schema_keys"], [])

        rf_schema = parse_response_format({
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "person",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "age": {"type": "integer"},
                        },
                        "required": ["name"],
                    },
                },
            }
        })
        self.assertEqual(rf_schema["grammar_mode"], "json_object")
        self.assertEqual(rf_schema["schema_keys"], ["name", "age"])
        self.assertIn("person", rf_schema["schema_prompt"])
        self.assertIn('"properties"', rf_schema["schema_prompt"])

        rf_arr = parse_response_format({
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "nums",
                    "schema": {"type": "array", "items": {"type": "number"}},
                },
            }
        })
        self.assertEqual(rf_arr["grammar_mode"], "json_value")

        with self.assertRaises(ValueError):
            parse_response_format({"response_format": "json_object"})
        with self.assertRaises(ValueError):
            parse_response_format({"response_format": {"type": "xml"}})
        with self.assertRaises(ValueError):
            parse_response_format({"response_format": {"type": "json_schema"}})

    def test_worker_forwards_grammar_stdin_and_batch_and_parses_cached_tokens(self):
        # 1) --serve-stdin worker echoes received GEN line via stderr/token and emits cached_tokens on DONE
        stdin_script = (
            "import sys\n"
            "print('READY', flush=True)\n"
            "for line in sys.stdin:\n"
            "    s = line.strip()\n"
            "    if s == 'QUIT': break\n"
            "    if s.startswith('GEN '):\n"
            "        assert 'grammar=json_object' in s, f'missing grammar in {s}'\n"
            "        assert 'schema_keys=name,age' in s, f'missing schema_keys in {s}'\n"
            "        print('T 10', flush=True)\n"
            "        print('DONE 1 950.00 52.50 1.000 cached_tokens=7', flush=True)\n"
        )
        w = srv.EngineWorker([sys.executable, "-u", "-c", stdin_script], startup_timeout_s=3.0)
        try:
            events = list(
                w.stream_tokens(
                    [1, 2, 3, 4, 5, 6, 7, 8, 9],
                    16,
                    [106],
                    sampling={
                        "temperature": 0.0,
                        "grammar_mode": "json_object",
                        "schema_keys": ["name", "age"],
                    },
                )
            )
            self.assertEqual(events[0], ("tokens", [10]))
            self.assertEqual(events[1][0], "done")
            self.assertEqual(events[1][1]["cached_tokens"], 7)
        finally:
            w.stop()

        # 2) --serve-batch worker checks ADD line carries grammar=json_object and DONE carries cached_tokens
        batch_script = (
            "import sys\n"
            "print('READY', flush=True)\n"
            "for line in sys.stdin:\n"
            "    s = line.strip()\n"
            "    if s == 'QUIT': break\n"
            "    if s.startswith('ADD '):\n"
            "        rid = s.split()[1]\n"
            "        assert 'grammar=json_object' in s, f'missing grammar in {s}'\n"
            "        print(f'TOK {rid} 10', flush=True)\n"
            "        print(f'DONE {rid} 1 1100.00 60.00 1.250 cached_tokens=5', flush=True)\n"
        )
        wb = srv.EngineWorker(
            [sys.executable, "-u", "-c", batch_script, "--serve-batch", "--max-slots", "4"],
            startup_timeout_s=3.0,
        )
        try:
            events = list(
                wb.stream_tokens(
                    [1, 2, 3, 4, 5, 6],
                    16,
                    [106],
                    sampling={"temperature": 0.0, "grammar_mode": "json_object"},
                )
            )
            self.assertEqual(events[0], ("tokens", [10]))
            self.assertEqual(events[1][0], "done")
            self.assertEqual(events[1][1]["cached_tokens"], 5)
            self.assertAlmostEqual(events[1][1]["avg_accept"], 1.25, places=2)
        finally:
            wb.stop()

    def test_http_endpoints_forward_response_format_and_expose_cached_tokens(self):
        tok = _MinimalTokenizer()
        worker = _RecordingWorker(cached_tokens=3, batch_mode=True)
        ctx = srv.ServerContext(
            worker=worker,
            tokenizer=tok,
            model_id="gemma4-26b-a4b-it",
            default_reasoning_effort="off",
            default_max_tokens=128,
            backend_desc="gemma4 (batch x4, kv=fp8)",
            sampling_preset="gemma4",
            resolved_family="gemma4",
        )
        httpd = srv.ZakoHTTPServer(("127.0.0.1", 0), srv.make_handler(ctx))
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            # Chat completion with json_schema
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            payload = {
                "model": "gemma4-26b-a4b-it",
                "messages": [{"role": "user", "content": "Return JSON"}],
                "temperature": 0.0,
                "max_tokens": 32,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "status_obj",
                        "schema": {
                            "type": "object",
                            "properties": {"name": {"type": "string"}, "ok": {"type": "boolean"}},
                        },
                    },
                },
            }
            conn.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 200)
            self.assertEqual(body["usage"]["prompt_tokens_details"]["cached_tokens"], 3)
            self.assertEqual(worker.calls[-1]["sampling"]["grammar_mode"], "json_object")
            self.assertEqual(worker.calls[-1]["sampling"]["schema_keys"], ["name", "ok"])
            self.assertTrue(
                any("status_obj" in str(m.get("content", "")) for m in tok.last_messages),
                "schema prompt should be injected into system message",
            )

            # Text completion with json_object
            payload2 = {
                "model": "gemma4-26b-a4b-it",
                "prompt": "Generate json output now please",
                "max_tokens": 16,
                "response_format": {"type": "json_object"},
            }
            conn.request("POST", "/v1/completions", json.dumps(payload2), {"Content-Type": "application/json"})
            resp2 = conn.getresponse()
            body2 = json.loads(resp2.read().decode("utf-8"))
            self.assertEqual(resp2.status, 200)
            self.assertEqual(body2["usage"]["prompt_tokens_details"]["cached_tokens"], 3)
            self.assertEqual(worker.calls[-1]["sampling"]["grammar_mode"], "json_object")

            # Invalid response_format returns HTTP 400
            bad_payload = {
                "model": "gemma4-26b-a4b-it",
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {"type": "bogus"},
            }
            conn.request("POST", "/v1/chat/completions", json.dumps(bad_payload), {"Content-Type": "application/json"})
            resp3 = conn.getresponse()
            body3 = json.loads(resp3.read().decode("utf-8"))
            self.assertEqual(resp3.status, 400)
            self.assertEqual(body3["error"]["code"], "invalid_response_format")
            conn.close()
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_gemma4_max_slots_continuous_batching_cmd_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo_root = root / "engine"
            models_dir = root / "models"
            repo_root.mkdir()
            (models_dir / "Gemma-4-26B-A4B-IT-NVFP4").mkdir(parents=True)
            gemma_bin = repo_root / "zako-gemma4"
            gemma_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            model_file = models_dir / "Gemma-4-26B-A4B-IT-NVFP4" / "model.safetensors"
            model_file.write_bytes(b"fake")

            with unittest.mock.patch.object(
                serving_configuration, "detect_nvidia_gpu", return_value=("RTX 3050", 6144, 8)
            ):
                cmd1, desc1 = srv.build_default_engine_cmd(
                    repo_root=repo_root,
                    models_dir=models_dir,
                    track="gemma4",
                    prec_flag="--fp6",
                    max_seq=None,
                    kv_mode="fp8",
                    expert_profile=None,
                    max_slots=1,
                )
                self.assertIn("--serve-stdin", cmd1)
                self.assertNotIn("--serve-batch", cmd1)

                cmd4, desc4 = srv.build_default_engine_cmd(
                    repo_root=repo_root,
                    models_dir=models_dir,
                    track="gemma4",
                    prec_flag="--fp6",
                    max_seq=None,
                    kv_mode="fp8",
                    expert_profile=None,
                    max_slots=4,
                )
                self.assertIn("--serve-batch", cmd4)
                self.assertIn("--max-slots", cmd4)
                self.assertEqual(cmd4[cmd4.index("--max-slots") + 1], "4")
                self.assertIn("batch x4", desc4)

                # Clamp >4 down to 4 for gemma4
                cmd8, _ = srv.build_default_engine_cmd(
                    repo_root=repo_root,
                    models_dir=models_dir,
                    track="gemma4",
                    prec_flag="--fp6",
                    max_seq=None,
                    kv_mode="fp8",
                    expert_profile=None,
                    max_slots=8,
                )
                self.assertEqual(cmd8[cmd8.index("--max-slots") + 1], "4")

    def test_parse_done_kv_extras_cached_aliases(self):
        self.assertEqual(_parse_done_kv_extras(["DONE", "5", "cached_tokens=42"], 1)["cached_tokens"], 42)
        self.assertEqual(_parse_done_kv_extras(["DONE", "5", "kv_cached=19"], 1)["cached_tokens"], 19)
        self.assertEqual(_parse_done_kv_extras(["DONE", "5", "cached_prefix=8"], 1)["cached_tokens"], 8)


if __name__ == "__main__":
    unittest.main()
