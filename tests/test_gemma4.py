"""Dedicated automated regression & contract tests for Gemma 4 (zako-gemma4 + router)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "engines" / "zako" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import serve_zako  # noqa: E402


def test_gemma4_kv_validation_rejects_unsupported():
    assert serve_zako._normalize_gemma4_kv(None) == "fp8"
    assert serve_zako._normalize_gemma4_kv("auto") == "fp8"
    assert serve_zako._normalize_gemma4_kv("fp8") == "fp8"
    assert serve_zako._normalize_gemma4_kv("bf16") == "bf16"
    assert serve_zako._normalize_gemma4_kv("fp16") == "bf16"
    assert serve_zako._normalize_gemma4_kv("turbo4") == "turbo4"
    assert serve_zako._normalize_gemma4_kv("turbo3") == "turbo3"
    for bad in ("int8", "q4", "fp4", "bogus"):
        with pytest.raises(ValueError, match="Unsupported Gemma 4 KV mode"):
            serve_zako._normalize_gemma4_kv(bad)


def test_gemma4_assistant_path_validation_fails_loudly(tmp_path: Path):
    assert serve_zako._resolve_gemma4_assistant_path(None) is None
    assert serve_zako._resolve_gemma4_assistant_path("") is None

    # Valid .g4as file
    g4as = tmp_path / "gemma4_assistant.g4as"
    g4as.write_bytes(b"G4AS")
    assert serve_zako._resolve_gemma4_assistant_path(str(g4as)) == str(g4as)
    # Valid directory containing .g4as
    assert serve_zako._resolve_gemma4_assistant_path(str(tmp_path)) == str(g4as)

    # Non-existent path must raise (never silently disable speculation)
    with pytest.raises(FileNotFoundError):
        serve_zako._resolve_gemma4_assistant_path(str(tmp_path / "missing.g4as"))

    # Wrong extension file must raise
    bad_file = tmp_path / "model.safetensors"
    bad_file.write_bytes(b"nope")
    with pytest.raises(FileNotFoundError):
        serve_zako._resolve_gemma4_assistant_path(str(bad_file))

    # Empty directory without .g4as must raise
    empty_dir = tmp_path / "empty_assist"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        serve_zako._resolve_gemma4_assistant_path(str(empty_dir))


def test_gemma4_pool_config_translates_flags_and_rejects_bad_kv(tmp_path: Path, monkeypatch):
    model_file = tmp_path / "gemma4_26b_a4b.g4fp4"
    model_file.write_bytes(b"G4FP")
    assist_file = tmp_path / "gemma4_assistant.g4as"
    assist_file.write_bytes(b"G4AS")
    engine_bin = REPO_ROOT / "engines" / "zako" / "zako-gemma4"

    cfg = [
        {
            "model_id": "gemma-4-26b-a4b-it",
            "engine": str(engine_bin),
            "model": str(model_file),
            "dflash": str(tmp_path),
            "tokenizer": str(tmp_path),
            "track": "gemma4",
            "family": "gemma4-26b-a4b",
            "kv": "fp8",
            "max_seq": 262144,
            "pin": False,
            "lazy_load": True,
        }
    ]
    class _DummyTok:
        def convert_tokens_to_ids(self, _): return -1
    monkeypatch.setattr(serve_zako, 'load_qwen4_tokenizer', lambda _d: _DummyTok())
    router = serve_zako.build_pool_from_config(
        cfg,
        repo_root=REPO_ROOT / "engines" / "zako",
        models_dir=REPO_ROOT / "models",
    )
    ctx = router.contexts["gemma-4-26b-a4b-it"]
    cmd = ctx.worker.cmd
    assert "--assistant" in cmd and str(assist_file) in cmd
    assert "--dflash" not in cmd
    assert "--kv" in cmd and cmd[cmd.index("--kv") + 1] == "fp8"
    assert "--serve-stdin" in cmd

    # Unsupported KV mode in pool config must raise ValueError
    bad_cfg = [dict(cfg[0], kv="int8")]
    with pytest.raises(ValueError, match="Unsupported Gemma 4 KV mode"):
        serve_zako.build_pool_from_config(
            bad_cfg,
            repo_root=REPO_ROOT / "engines" / "zako",
            models_dir=REPO_ROOT / "models",
        )


def test_gemma4_vision_path_validation_and_pool_wiring(tmp_path: Path, monkeypatch):
    assert serve_zako._resolve_gemma4_vision_path(None) is None
    assert serve_zako._resolve_gemma4_vision_path("") is None

    vis_file = tmp_path / "gemma4_26b_a4b_vision.g4vis"
    vis_file.write_bytes(b"G4VS")
    assert serve_zako._resolve_gemma4_vision_path(str(vis_file)) == str(vis_file)
    assert serve_zako._resolve_gemma4_vision_path(str(tmp_path)) == str(vis_file)

    with pytest.raises(FileNotFoundError):
        serve_zako._resolve_gemma4_vision_path(str(tmp_path / "missing.g4vis"))

    bad_file = tmp_path / "vision.safetensors"
    bad_file.write_bytes(b"nope")
    with pytest.raises(FileNotFoundError):
        serve_zako._resolve_gemma4_vision_path(str(bad_file))

    empty_dir = tmp_path / "empty_vis"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        serve_zako._resolve_gemma4_vision_path(str(empty_dir))

    model_file = tmp_path / "gemma4_26b_a4b.g4fp4"
    model_file.write_bytes(b"G4FP")
    engine_bin = REPO_ROOT / "engines" / "zako" / "zako-gemma4"

    class _DummyTok:
        def convert_tokens_to_ids(self, _): return -1

    monkeypatch.setattr(serve_zako, "load_qwen4_tokenizer", lambda _d: _DummyTok())

    for key in ("vision", "vision_weights"):
        cfg = [
            {
                "model_id": "gemma-4-26b-a4b-it",
                "engine": str(engine_bin),
                "model": str(model_file),
                key: str(vis_file),
                "tokenizer": str(tmp_path),
                "track": "gemma4",
                "family": "gemma4-26b-a4b",
                "kv": "fp8",
                "max_seq": 65536,
                "max_slots": 4,
                "pin": False,
                "lazy_load": True,
            }
        ]
        router = serve_zako.build_pool_from_config(
            cfg,
            repo_root=REPO_ROOT / "engines" / "zako",
            models_dir=REPO_ROOT / "models",
        )
        ctx = router.contexts["gemma-4-26b-a4b-it"]
        cmd = ctx.worker.cmd
        assert "--vision" in cmd and cmd[cmd.index("--vision") + 1] == str(vis_file)
        assert ctx.supports_vision is True


def _read_gemma4_tu() -> str:
    g4_dir = REPO_ROOT / "engines" / "zako" / "csrc" / "gemma4"
    parts = [(g4_dir / "zako_gemma4.cu").read_text(encoding="utf-8")]
    for hdr in sorted(g4_dir.glob("zako_gemma4_*.cuh")):
        parts.append(hdr.read_text(encoding="utf-8"))
    return "\n".join(parts)


def test_gemma4_csrc_contracts():
    cu = _read_gemma4_tu()
    kernels = (REPO_ROOT / "engines" / "zako" / "csrc" / "gemma4" / "gemma4_kernels.cuh").read_text(encoding="utf-8")
    assert "Unsupported --kv mode" in cu
    assert "check_stdin_cancel" in cu
    assert "verify_graph_exec" in cu
    assert "gemma4_attn_splitk_phase1_kernel" in kernels
    assert "lm_head_bf16_softcap_batch_kernel" in kernels
    assert "lm_head_q4_softcap_kernel" in kernels
    assert "lm_head_q4_softcap_batch_kernel" in kernels
    assert "fa_online_softmax_kernel" in kernels
    assert "flash_attention_prefill_cublas" in cu
    assert "Unsupported --lm-head mode" in cu


def test_gemma4_default_context_256k_and_max_tokens_32k(tmp_path: Path, monkeypatch):
    import zako_serving.configuration as scfg
    g4_bin = tmp_path / "zako-gemma4"
    g4_bin.write_bytes(b"#!/bin/sh\n")
    g4_dir = tmp_path / "models" / "Gemma-4-26B-A4B-IT-NVFP4"
    g4_dir.mkdir(parents=True)
    (g4_dir / "gemma4_26b_a4b.g4fp4").write_bytes(b"G4FP")
    cmd, desc = scfg.build_default_engine_cmd(
        repo_root=tmp_path,
        models_dir=tmp_path / "models",
        track="gemma4",
        prec_flag="auto",
        max_seq=None,
        kv_mode="auto",
        expert_profile=None,
    )
    assert "--max-seq" in cmd
    assert cmd[cmd.index("--max-seq") + 1] == "65536"
    assert scfg.DEFAULT_MAX_TOKENS == 32768


def test_gemma4_sampling_and_bos_contracts():
    cu = _read_gemma4_tu()
    assert "build_filtered_dist" in cu
    kernels = (REPO_ROOT / "engines" / "zako" / "csrc" / "gemma4" / "gemma4_kernels.cuh").read_text(encoding="utf-8")
    assert "int half_head = head_dim >> 1;" in kernels
    assert "vec[j + half_head]" in kernels
    assert 'k == "top_k"' in cu
    assert 'k == "top_p"' in cu
    assert 'k == "min_p"' in cu
    conv = (REPO_ROOT / "engines" / "zako" / "tools" / "zako_serving" / "conversation.py").read_text(encoding="utf-8")
    assert '"bos_token": self._bos_token' in conv
    assert "topk64_stage1_kernel" in kernels
    assert "topk64_stage2_kernel" in kernels
    assert "run_gpu_topk_batch" in cu
    assert "ZAKO_GEMMA4_TOPK_CPU" in cu
    assert (REPO_ROOT / "scripts" / "bench_apx.py").exists()
    assert "swizzle_nvfp4_scales_kernel" in kernels
    assert "quantize_to_nvfp4_swiz_kernel" in kernels
    assert "ZAKO_GEMMA4_APX_NVFP4" in cu
    assert "fp8_amax_reduce_kernel" in kernels
    assert "ZAKO_GEMMA4_APX_FP8" in cu


def test_gemma4_12b_budget_allows_two_slots_turbo4_on_15gib(tmp_path: Path, monkeypatch):
    model_file = tmp_path / "gemma4_12b.g4fp4"
    model_file.write_bytes(b"G4FP")
    engine_bin = REPO_ROOT / "engines" / "zako" / "zako-gemma4"

    class _DummyTok:
        def convert_tokens_to_ids(self, _):
            return -1

    monkeypatch.setattr(serve_zako, "load_qwen4_tokenizer", lambda _d: _DummyTok())

    def _build(kv: str, max_slots=2, max_memory_gib: float = 15.0):
        entry = {
            "model_id": "gemma-4-12b-it",
            "engine": str(engine_bin),
            "model": str(model_file),
            "tokenizer": str(tmp_path),
            "track": "gemma4",
            "family": "gemma4-26b-a4b",
            "kv": kv,
            "max_seq": 65536,
            "max_memory_gib": max_memory_gib,
            "pin": False,
            "lazy_load": True,
        }
        if max_slots is not None:
            entry["max_slots"] = max_slots
        return serve_zako.build_pool_from_config(
            [entry],
            repo_root=REPO_ROOT / "engines" / "zako",
            models_dir=REPO_ROOT / "models",
        ).contexts["gemma-4-12b-it"]

    # 15 GiB GPU prod: Gemma 4 12B + turbo4 + 64K + 15 GiB budget -> 2 batch slots
    ctx_t4 = _build(kv="turbo4", max_slots=2)
    assert ctx_t4.worker.execution_slots == 2
    assert "--serve-batch" in ctx_t4.worker.cmd
    assert ctx_t4.worker.cmd[ctx_t4.worker.cmd.index("--max-slots") + 1] == "2"
    assert ctx_t4.worker.cmd[ctx_t4.worker.cmd.index("--kv") + 1] == "turbo4"

    # Auto-sized (no explicit max_slots) also picks 2 slots on 15 GiB with turbo4
    ctx_auto = _build(kv="turbo4", max_slots=None)
    assert ctx_auto.worker.execution_slots == 2
    assert "--serve-batch" in ctx_auto.worker.cmd

    # turbo3 also fits 2 slots on 15 GiB
    ctx_t3 = _build(kv="turbo3", max_slots=2)
    assert ctx_t3.worker.execution_slots == 2
    assert "--serve-batch" in ctx_t3.worker.cmd

    # fp8 KV at 64K exceeds 15 GiB for 2 slots -> safely clamped to 1
    ctx_fp8 = _build(kv="fp8", max_slots=2)
    assert ctx_fp8.worker.execution_slots == 1
    assert "--serve-stdin" in ctx_fp8.worker.cmd


def test_gemma4_26b_budget_clamped_on_15gib(tmp_path: Path, monkeypatch):
    model_file = tmp_path / "gemma4_26b_a4b.g4fp4"
    model_file.write_bytes(b"G4FP")
    engine_bin = REPO_ROOT / "engines" / "zako" / "zako-gemma4"

    class _DummyTok:
        def convert_tokens_to_ids(self, _):
            return -1

    monkeypatch.setattr(serve_zako, "load_qwen4_tokenizer", lambda _d: _DummyTok())

    for kv in ("turbo4", "fp8"):
        cfg = [
            {
                "model_id": "gemma-4-26b-a4b-it",
                "engine": str(engine_bin),
                "model": str(model_file),
                "tokenizer": str(tmp_path),
                "track": "gemma4",
                "family": "gemma4-26b-a4b",
                "kv": kv,
                "max_seq": 65536,
                "max_slots": 4,
                "max_memory_gib": 15.0,
                "pin": False,
                "lazy_load": True,
            }
        ]
        ctx = serve_zako.build_pool_from_config(
            cfg,
            repo_root=REPO_ROOT / "engines" / "zako",
            models_dir=REPO_ROOT / "models",
        ).contexts["gemma-4-26b-a4b-it"]
        assert ctx.worker.execution_slots == 1
        assert "--serve-stdin" in ctx.worker.cmd
        assert "--serve-batch" not in ctx.worker.cmd
