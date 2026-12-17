#!/usr/bin/env python3
"""Offline unit tests for engines/zako/tools/model_registry.py."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "engines" / "zako" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import model_registry as mr  # noqa: E402


def _touch(path: Path, content: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


class TestModelRegistryDiscovery(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.models_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_missing_and_empty_dirs(self) -> None:
        missing = self.models_dir / "does-not-exist"
        self.assertEqual(mr.discover_models(missing, "sm_120a"), [])
        self.assertEqual(mr.discover_models(self.models_dir, "sm_86"), [])
        self.assertIsNone(mr.select_default_model([], "sm_120a"))
        self.assertIsNone(mr.resolve_best_drafter(missing, "lamq14", None))

        # Empty LAMQ14 directory with no weight/manifest files should be skipped.
        (self.models_dir / "Qwen4-35B-A3B-LookAtMyQuant-14.7GB").mkdir()
        self.assertEqual(mr.discover_models(self.models_dir, "sm_120a"), [])

    def test_stock_lamq14_and_custom_lamq14_detection(self) -> None:
        lamq_dir = self.models_dir / "Qwen4-35B-A3B-LookAtMyQuant-14.7GB"
        _touch(lamq_dir / "manifest.json", "{}")
        _touch(lamq_dir / "embed_packed.safetensors")
        _touch(lamq_dir / "tokenizer.json", "{}")

        alt_lamq = self.models_dir / "Qwen4-Custom-LookAtMyQuant-14.9GB"
        _touch(alt_lamq / "layer_0_packed.safetensors")

        _touch(self.models_dir / "DFlash2" / "dflash2_m4_coding_v4.q4iq")

        models = mr.discover_models(self.models_dir, "sm_120a")
        self.assertEqual(len(models), 2)
        by_dir = {Path(m.model_dir).name: m for m in models if m.model_dir}
        primary = by_dir["Qwen4-35B-A3B-LookAtMyQuant-14.7GB"]
        self.assertEqual(primary.family, "qwen4-35b-a3b")
        self.assertEqual(primary.weight_format, "lamq14")
        self.assertEqual(primary.recommended_track, "lamq14")
        self.assertEqual(primary.recommended_reasoning_effort, "high")
        self.assertEqual(primary.tokenizer_dir, str(lamq_dir))
        self.assertTrue(primary.default_dflash.endswith("dflash2_m4_coding_v4.q4iq"))

        alt = by_dir["Qwen4-Custom-LookAtMyQuant-14.9GB"]
        self.assertEqual(alt.weight_format, "lamq14")
        self.assertNotEqual(alt.model_id, primary.model_id)

    def test_cyber_q4km_with_lamq53_hot_dir_and_tokenizer_only_dir(self) -> None:
        cyber_dir = self.models_dir / "Cyber-Q4_K_M"
        _touch(cyber_dir / "cyber_q4km.q4iq")
        _touch(cyber_dir / "Qwen4-35B-A3B-Cyber-Q4_K_M.gguf")
        _touch(cyber_dir / "dflash2_q4.q4iq")
        _touch(cyber_dir / "tokenizer" / "tokenizer.json", "{}")

        # Tokenizer-only dir should NOT be discovered as a separate model.
        tok_only = self.models_dir / "Qwen4-35B-A3B-Cyber-Q4_K_M"
        _touch(tok_only / "tokenizer.json", "{}")

        # LAMQ-5.3 hot-expert overlay should attach to core, NOT appear as lamq14.
        hot_dir = self.models_dir / "LookAtMyQuant-5.3-13.5GB"
        _touch(hot_dir / "lamq_experts.bin")
        _touch(hot_dir / "lamq_meta.bin")
        _touch(hot_dir / "manifest.json", "{}")

        models = mr.discover_models(self.models_dir, "sm_86")
        self.assertEqual(len(models), 1)
        spec = models[0]
        self.assertEqual(spec.model_id, "qwen4-35b-a3b-cyber-q4km")
        self.assertEqual(spec.family, "qwen4-35b-a3b")
        self.assertEqual(spec.weight_format, "q4iq_core")
        self.assertEqual(spec.recommended_track, "core")
        self.assertEqual(spec.model_file, str(cyber_dir / "cyber_q4km.q4iq"))
        self.assertEqual(spec.ple_gguf, str(cyber_dir / "Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"))
        self.assertEqual(spec.lamq_hot_dir, str(hot_dir))
        self.assertEqual(spec.tokenizer_dir, str(cyber_dir / "tokenizer"))
        self.assertEqual(spec.default_dflash, str(cyber_dir / "dflash2_q4.q4iq"))
        self.assertEqual(spec.recommended_reasoning_effort, "high")

    def test_swift_all_formats_and_xhigh_reasoning_default(self) -> None:
        # 1. Swift LAMQ14
        s_lamq = self.models_dir / "Swift-Qwen4-35B-A3B-LookAtMyQuant-14.7GB"
        _touch(s_lamq / "manifest.json", "{}")
        _touch(s_lamq / "tokenizer.json", "{}")

        # 2. Swift .q4iq
        s_q4iq = self.models_dir / "Swift-Qwen4-35B-A3B-Q4IQ"
        _touch(s_q4iq / "swift_q4km.q4iq")
        _touch(s_q4iq / "swift_ple.gguf")

        # 3. Swift Q4_K_M GGUF directory
        s_q4km = self.models_dir / "Swift-Qwen4-35B-A3B-Q4_K_M"
        _touch(s_q4km / "Swift-Qwen4-35B-A3B-Q4_K_M.gguf")

        # 4. Swift GSQ-RCO GGUF top-level file
        _touch(self.models_dir / "Swift-Qwen4-35B-A3B-GSQ-RCO.gguf")

        models = mr.discover_models(self.models_dir, "sm_120a")
        self.assertEqual(len(models), 4)
        by_id = {m.model_id: m for m in models}

        self.assertIn("swift-qwen4-35b-a3b-lamq14", by_id)
        self.assertIn("swift-qwen4-35b-a3b-q4iq", by_id)
        self.assertIn("swift-qwen4-35b-a3b-q4km", by_id)
        self.assertIn("swift-qwen4-35b-a3b-gsq-rco", by_id)

        for spec in models:
            self.assertEqual(spec.family, "swift-qwen4-35b-a3b")
            self.assertEqual(spec.recommended_reasoning_effort, "xhigh")

        self.assertEqual(by_id["swift-qwen4-35b-a3b-lamq14"].weight_format, "lamq14")
        self.assertEqual(by_id["swift-qwen4-35b-a3b-lamq14"].recommended_track, "lamq14")

        self.assertEqual(by_id["swift-qwen4-35b-a3b-q4iq"].weight_format, "q4iq_core")
        self.assertEqual(by_id["swift-qwen4-35b-a3b-q4iq"].recommended_track, "core")
        self.assertTrue(by_id["swift-qwen4-35b-a3b-q4iq"].ple_gguf.endswith("swift_ple.gguf"))

        self.assertEqual(by_id["swift-qwen4-35b-a3b-q4km"].weight_format, "gguf")
        self.assertEqual(by_id["swift-qwen4-35b-a3b-gsq-rco"].weight_format, "gguf")

    def test_swift_q5km_q4iq_ple_auto_matching_and_xhigh_default(self) -> None:
        # 1. Swift-Qwen4-35B-A3B-Q5_K_M with .q4iq + split GGUF shards -> picks 00002-of-00002.gguf for PLE
        s_dir = self.models_dir / "Swift-Qwen4-35B-A3B-Q5_K_M"
        _touch(s_dir / "swift_q5km.q4iq")
        _touch(s_dir / "Swift-Qwen4-35B-A3B-Q5_K_M-00001-of-00002.gguf")
        _touch(s_dir / "Swift-Qwen4-35B-A3B-Q5_K_M-00002-of-00002.gguf")

        models = mr.discover_models(self.models_dir, "gb10")
        self.assertEqual(len(models), 1)
        spec = models[0]
        self.assertEqual(spec.family, "swift-qwen4-35b-a3b")
        self.assertEqual(spec.weight_format, "q4iq_core")
        self.assertEqual(spec.recommended_track, "core")
        self.assertEqual(spec.recommended_reasoning_effort, "xhigh")
        self.assertEqual(spec.model_file, str(s_dir / "swift_q5km.q4iq"))
        self.assertEqual(
            spec.ple_gguf,
            str(s_dir / "Swift-Qwen4-35B-A3B-Q5_K_M-00002-of-00002.gguf"),
        )

        # 2. Explicit *engram*.gguf* takes priority over *-00002-of-00002.gguf
        engram = _touch(s_dir / "swift_engram_ple.gguf.part")
        models_eng = mr.discover_models(self.models_dir, "gb10")
        self.assertEqual(models_eng[0].ple_gguf, str(engram))

        # 3. Swift Q5_K_M GGUF-only dir (no .q4iq yet) -> classified as q5km with 00002 PLE and xhigh
        s_gguf_only = self.models_dir / "Swift-Qwen4-35B-A3B-Q5_K_M-GGUF"
        _touch(s_gguf_only / "Swift-Qwen4-35B-A3B-Q5_K_M-00001-of-00002.gguf")
        _touch(s_gguf_only / "Swift-Qwen4-35B-A3B-Q5_K_M-00002-of-00002.gguf")
        by_dir = {Path(m.model_dir).name: m for m in mr.discover_models(self.models_dir, "gb10") if m.model_dir}
        gg = by_dir["Swift-Qwen4-35B-A3B-Q5_K_M-GGUF"]
        self.assertEqual(gg.model_id, "swift-qwen4-35b-a3b-q5km")
        self.assertEqual(gg.family, "swift-qwen4-35b-a3b")
        self.assertEqual(gg.recommended_reasoning_effort, "xhigh")
        self.assertTrue(gg.ple_gguf.endswith("-00002-of-00002.gguf"))

    def test_iq3_xxs_and_nvfp4_packs(self) -> None:
        iq_dir = self.models_dir / "iq3_xxs"
        _touch(iq_dir / "qwen4_iq.q4iq")
        _touch(iq_dir / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf")
        _touch(iq_dir / "dflash2_q4.q4iq")

        nv_dir = self.models_dir / "nvfp4"
        _touch(nv_dir / "qwen4_gpu.q4b")
        _touch(nv_dir / "dflash2.q4b")

        models = mr.discover_models(self.models_dir, "sm_120a")
        by_id = {m.model_id: m for m in models}
        self.assertIn("qwen4-35b-a3b-iq3-xxs", by_id)
        self.assertIn("qwen4-35b-a3b-nvfp4", by_id)

        iq = by_id["qwen4-35b-a3b-iq3-xxs"]
        self.assertEqual(iq.weight_format, "iq3_xxs")
        self.assertEqual(iq.recommended_track, "iq3_xxs")
        self.assertEqual(iq.ple_gguf, str(iq_dir / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf"))
        self.assertEqual(iq.default_dflash, str(iq_dir / "dflash2_q4.q4iq"))

        nv = by_id["qwen4-35b-a3b-nvfp4"]
        self.assertEqual(nv.weight_format, "nvfp4")
        self.assertEqual(nv.recommended_track, "nvfp4")
        self.assertEqual(nv.model_file, str(nv_dir / "qwen4_gpu.q4b"))
        self.assertEqual(nv.default_dflash, str(nv_dir / "dflash2.q4b"))


class TestDrafterResolution(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.models_dir = Path(self._tmp.name)
        self.df_dir = self.models_dir / "DFlash2"
        self.df_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_explicit_and_env_precedence(self) -> None:
        _touch(self.df_dir / "dflash2_m4_coding_v4.q4iq")
        spec = mr.ModelSpec(
            model_id="qwen4-35b-a3b-lamq14",
            family="qwen4-35b-a3b",
            weight_format="lamq14",
            recommended_track="lamq14",
        )
        # explicit > env > local
        self.assertEqual(
            mr.resolve_best_drafter(
                self.models_dir, "lamq14", spec,
                explicit_dflash="/explicit/df.q4iq",
                env_dflash="/env/df.q4iq",
            ),
            "/explicit/df.q4iq",
        )
        # env > local
        self.assertEqual(
            mr.resolve_best_drafter(
                self.models_dir, "lamq14", spec,
                explicit_dflash="   ",
                env_dflash="/env/df.q4iq",
            ),
            "/env/df.q4iq",
        )
        # local fallback
        self.assertEqual(
            mr.resolve_best_drafter(self.models_dir, "lamq14", spec),
            str(self.df_dir / "dflash2_m4_coding_v4.q4iq"),
        )

    def test_lamq14_drafter_preference_order(self) -> None:
        spec = mr.ModelSpec(
            model_id="qwen4-35b-a3b-lamq14",
            family="qwen4-35b-a3b",
            weight_format="lamq14",
            recommended_track="lamq14",
        )
        q4 = _touch(self.df_dir / "dflash2_q4.q4iq")
        self.assertEqual(mr.resolve_best_drafter(self.models_dir, "lamq14", spec), str(q4))

        v3 = _touch(self.df_dir / "dflash2_m4_coding_v3.q4iq")
        self.assertEqual(mr.resolve_best_drafter(self.models_dir, "lamq14", spec), str(v3))

        v4 = _touch(self.df_dir / "dflash2_m4_coding_v4.q4iq")
        self.assertEqual(mr.resolve_best_drafter(self.models_dir, "lamq14", spec), str(v4))

    def test_core_drafter_prefers_q4km_then_dflash2_q4(self) -> None:
        spec = mr.ModelSpec(
            model_id="qwen4-35b-a3b-cyber-q4km",
            family="qwen4-35b-a3b",
            weight_format="q4iq_core",
            recommended_track="core",
        )
        _touch(self.df_dir / "dflash2_m4_coding_v4.q4iq")
        _touch(self.df_dir / "dflash2_m4_coding_v3.q4iq")
        q4 = _touch(self.df_dir / "dflash2_q4.q4iq")

        # Without a q4km-matched drafter, core prefers dflash2_q4.q4iq over v4/v3.
        self.assertEqual(mr.resolve_best_drafter(self.models_dir, "core", spec), str(q4))

        # When a q4km-matched drafter exists, core prefers it.
        q4km_df = _touch(self.df_dir / "dflash2_q4km_v1.q4iq")
        self.assertEqual(mr.resolve_best_drafter(self.models_dir, "core", spec), str(q4km_df))

    def test_swift_drafter_preference_order(self) -> None:
        spec = mr.ModelSpec(
            model_id="swift-qwen4-35b-a3b-lamq14",
            family="swift-qwen4-35b-a3b",
            weight_format="lamq14",
            recommended_track="lamq14",
            recommended_reasoning_effort="xhigh",
        )
        q4 = _touch(self.df_dir / "dflash2_q4.q4iq")
        self.assertEqual(mr.resolve_best_drafter(self.models_dir, "lamq14", spec), str(q4))

        v3 = _touch(self.df_dir / "dflash2_m4_coding_v3.q4iq")
        self.assertEqual(mr.resolve_best_drafter(self.models_dir, "lamq14", spec), str(v3))

        v4 = _touch(self.df_dir / "dflash2_m4_coding_v4.q4iq")
        self.assertEqual(mr.resolve_best_drafter(self.models_dir, "lamq14", spec), str(v4))

        sw1 = _touch(self.df_dir / "dflash2_swift_v1.q4iq")
        self.assertEqual(mr.resolve_best_drafter(self.models_dir, "lamq14", spec), str(sw1))

        sw2 = _touch(self.df_dir / "dflash2_swift_v2.q4iq")
        self.assertEqual(mr.resolve_best_drafter(self.models_dir, "lamq14", spec), str(sw2))


class TestHardwareSelectionAndCLI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.models_dir = Path(self._tmp.name)

        # Populate a rich multi-model directory.
        _touch(self.models_dir / "Qwen4-35B-A3B-LookAtMyQuant-14.7GB" / "manifest.json", "{}")
        _touch(self.models_dir / "Swift-Qwen4-35B-A3B-LookAtMyQuant-14.7GB" / "manifest.json", "{}")
        _touch(self.models_dir / "Cyber-Q4_K_M" / "cyber_q4km.q4iq")
        _touch(self.models_dir / "Swift-Qwen4-35B-A3B-Q4_K_M" / "Swift-Qwen4-35B-A3B-Q4_K_M.gguf")
        _touch(self.models_dir / "iq3_xxs" / "qwen4_iq.q4iq")
        _touch(self.models_dir / "nvfp4" / "qwen4_gpu.q4b")
        _touch(self.models_dir / "DFlash2" / "dflash2_m4_coding_v4.q4iq")
        _touch(self.models_dir / "DFlash2" / "dflash2_q4.q4iq")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_select_default_model_by_gpu_profile(self) -> None:
        all_models = mr.discover_models(self.models_dir, "auto")

        # sm_120a & gb10 -> LAMQ14 first
        sel_120 = mr.select_default_model(all_models, "sm_120a")
        sel_gb10 = mr.select_default_model(all_models, "GB10")
        self.assertIsNotNone(sel_120)
        self.assertIsNotNone(sel_gb10)
        self.assertEqual(sel_120.model_id, "qwen4-35b-a3b-lamq14")
        self.assertEqual(sel_gb10.model_id, "qwen4-35b-a3b-lamq14")

        # Without stock LAMQ14, sm_120a / gb10 -> Swift-LAMQ14 first over core/nvfp4
        no_stock_lamq = [m for m in all_models if m.model_id != "qwen4-35b-a3b-lamq14"]
        self.assertEqual(
            mr.select_default_model(no_stock_lamq, "sm_120a").model_id,
            "swift-qwen4-35b-a3b-lamq14",
        )
        self.assertEqual(
            mr.select_default_model(no_stock_lamq, "gb10").model_id,
            "swift-qwen4-35b-a3b-lamq14",
        )

        # sm_86 -> core Q4_K_M first
        sel_86 = mr.select_default_model(all_models, "sm_86")
        self.assertIsNotNone(sel_86)
        self.assertEqual(sel_86.model_id, "qwen4-35b-a3b-cyber-q4km")

        # Without stock Cyber-Q4_K_M, sm_86 -> Swift-Q4_K_M before LAMQ14/NVFP4
        no_cyber = [m for m in all_models if m.model_id != "qwen4-35b-a3b-cyber-q4km"]
        self.assertEqual(
            mr.select_default_model(no_cyber, "sm_86").model_id,
            "swift-qwen4-35b-a3b-q4km",
        )

    def test_gb10_prefers_swift_q4iq_when_no_lamq14_without_breaking_sm120a_or_sm86(self) -> None:
        _touch(self.models_dir / "Swift-Qwen4-35B-A3B-Q5_K_M" / "swift_q5km.q4iq")
        _touch(
            self.models_dir / "Swift-Qwen4-35B-A3B-Q5_K_M" / "Swift-Qwen4-35B-A3B-Q5_K_M-00002-of-00002.gguf"
        )
        all_models = mr.discover_models(self.models_dir, "auto")
        no_lamq = [m for m in all_models if m.weight_format != "lamq14"]

        # gb10 without LAMQ14 -> prefers Swift .q4iq over stock core and nvfp4
        sel_gb10 = mr.select_default_model(no_lamq, "gb10")
        self.assertIsNotNone(sel_gb10)
        self.assertEqual(sel_gb10.family, "swift-qwen4-35b-a3b")
        self.assertEqual(sel_gb10.weight_format, "q4iq_core")
        self.assertTrue(sel_gb10.model_file.endswith("swift_q5km.q4iq"))

        # sm_120a without LAMQ14 -> still prefers nvfp4 over q4iq_core
        sel_120 = mr.select_default_model(no_lamq, "sm_120a")
        self.assertIsNotNone(sel_120)
        self.assertEqual(sel_120.model_id, "qwen4-35b-a3b-nvfp4")

        # sm_86 -> still prefers stock Cyber-Q4_K_M
        sel_86 = mr.select_default_model(no_lamq, "sm_86")
        self.assertIsNotNone(sel_86)
        self.assertEqual(sel_86.model_id, "qwen4-35b-a3b-cyber-q4km")

    def test_cli_json_output_and_env_override(self) -> None:
        buf = io.StringIO()
        with mock.patch.dict(os.environ, {"ZAKO_DFLASH": "/custom/env_dflash.q4iq"}, clear=False):
            with mock.patch("sys.stdout", buf):
                rc = mr.main(["--models-dir", str(self.models_dir), "--gpu-profile", "sm_86", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["gpu_profile"], "sm_86")
        self.assertEqual(data["default_model_id"], "qwen4-35b-a3b-cyber-q4km")
        self.assertEqual(len(data["models"]), 6)
        for item in data["models"]:
            self.assertEqual(item["default_dflash"], "/custom/env_dflash.q4iq")


    def test_qwen4_sampling_defaults_by_mode(self) -> None:
        on = mr.default_sampling_for_mode(True)
        self.assertEqual(on["temperature"], 1.0)
        self.assertEqual(on["top_p"], 0.95)
        self.assertEqual(on["top_k"], 20)
        self.assertEqual(on["min_p"], 0.05)
        self.assertEqual(on["presence_penalty"], 1.5)
        self.assertEqual(on, mr.QWEN4_THINKING_SAMPLING)

        off = mr.default_sampling_for_mode(False)
        self.assertEqual(off["temperature"], 0.7)
        self.assertEqual(off["top_p"], 0.80)
        self.assertEqual(off["top_k"], 20)
        self.assertEqual(off["min_p"], 0.0)
        self.assertEqual(off["presence_penalty"], 1.5)
        self.assertEqual(off, mr.QWEN4_NON_THINKING_SAMPLING)
        self.assertEqual(mr.GREEDY_SAMPLING["temperature"], 0.0)

    def test_gemma4_sampling_defaults_and_five_tier_budget_headroom(self) -> None:
        from types import SimpleNamespace
        from zako_serving.model_discovery import context_model
        from zako_serving.service import (
            GEMMA4_DEFAULT_SAMPLING,
            GEMMA4_EFFORT_THINK_BUDGETS,
            clamp_think_budget_headroom,
        )

        self.assertEqual(GEMMA4_DEFAULT_SAMPLING["temperature"], 1.0)
        self.assertEqual(GEMMA4_DEFAULT_SAMPLING["top_p"], 0.95)
        self.assertEqual(GEMMA4_DEFAULT_SAMPLING["top_k"], 64)
        self.assertEqual(GEMMA4_DEFAULT_SAMPLING["min_p"], 0.0)
        self.assertEqual(GEMMA4_DEFAULT_SAMPLING["repetition_penalty"], 1.08)

        self.assertEqual(
            GEMMA4_EFFORT_THINK_BUDGETS,
            {"off": 0, "low": 512, "medium": 2048, "high": 8192, "xhigh": 0},
        )
        self.assertEqual(clamp_think_budget_headroom(512, 4096), 512)
        self.assertEqual(clamp_think_budget_headroom(2048, 4096), 2048)
        self.assertEqual(clamp_think_budget_headroom(8192, 4096), 3277)
        self.assertEqual(clamp_think_budget_headroom(0, 4096), 3277)

        fake_ctx = SimpleNamespace(
            model_id="gemma-4-26b-a4b-it",
            resolved_family="gemma4-26b-a4b",
            max_seq=65536,
            default_max_tokens=32768,
            default_reasoning_effort="high",
            execution_slots=2,
            max_concurrent=2,
            active_requests=0,
        )
        card = context_model(fake_ctx)
        self.assertEqual(card["reasoning_efforts"], ["off", "low", "medium", "high", "xhigh"])

if __name__ == "__main__":
    unittest.main()
