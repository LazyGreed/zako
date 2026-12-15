#!/usr/bin/env python3
"""
qwen4_fast OpenAI-compatible HTTP/SSE server (OpenCode / Cursor / OpenAI SDK ready).

Wraps the persistent `--serve-stdin` native C++/CUDA engine (`./qwen4_fast` or `./qwen4_fast_iq`)
using Python's stdlib ThreadingHTTPServer + Qwen4's exact Hugging Face tokenizer & Jinja chat template.
Zero extra dependencies beyond `transformers` / `tokenizers` / `jinja2` already installed by deploy.sh.

Supports:
  - GET  /health
  - GET  /v1/models
  - POST /v1/chat/completions (streaming SSE + non-streaming JSON)
  - Qwen4 <think>...</think> -> OpenAI `reasoning_content`
  - Qwen4 <tool_call><function=...><parameter=...> -> OpenAI `tool_calls` (multi-turn safe)
"""
from __future__ import annotations

import argparse
import codecs
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import queue
import select
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union


STOP_TOKEN_IM_END = 248046      # <|im_end|>
STOP_TOKEN_EOS = 248044         # <|endoftext|>
TOK_TOOL_CALL_START = 248058    # <tool_call>
TOK_TOOL_CALL_END = 248059      # </tool_call>
TOK_THINK_START = 248068        # <think>
TOK_THINK_END = 248069          # </think>

DEFAULT_MODEL_ID = "qwen4-35b-a3b"
DEFAULT_MAX_TOKENS = 32768
GB10_MAX_CPU_THREADS = 8

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
import model_registry as _model_registry  # noqa: E402


def detect_nvidia_gpu() -> Tuple[str, int, int]:
    """Return (gpu_name, vram_mb, sm_major) via nvidia-smi, or ('', 0, 0) if unavailable."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        name = parts[0]
        vram_mb = int(float(parts[1]))
        cc_major = int(parts[2].split(".")[0])
        return name, vram_mb, cc_major
    except Exception:
        return "", 0, 0


def detect_nvidia_compute_cap() -> Tuple[int, int]:
    """Return (cc_major, cc_minor) via nvidia-smi, or (0, 0) if unavailable."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=compute_cap",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0].strip()
        parts = out.split(".")
        return int(parts[0]), int(parts[1]) if len(parts) > 1 else 0
    except Exception:
        return 0, 0


def detect_gpu_profile(
    gpu_info: Optional[Tuple[str, int, int]] = None,
    compute_cap: Optional[Tuple[int, int]] = None,
) -> str:
    """Detect canonical GPU profile: 'sm_86', 'sm_120a', 'gb10', or 'auto'."""
    gpu_name, _vram_mb, cc_major = detect_nvidia_gpu() if gpu_info is None else gpu_info
    name_low = (gpu_name or "").strip().lower()
    if any(tok in name_low for tok in ("gb10", "dgx spark", "spark", "grace blackwell", "sm_121", "sm121")):
        return "gb10"
    if compute_cap is not None and compute_cap == (12, 1):
        return "gb10"
    if cc_major >= 12:
        if compute_cap is None and not name_low:
            cc_det = detect_nvidia_compute_cap()
            if cc_det == (12, 1):
                return "gb10"
        return "sm_120a"
    if cc_major > 0:
        return "sm_86"
    return "auto"


def track_for_gpu_profile(gpu_profile: str) -> str:
    """Map canonical GPU profile to default backend track (sm_86->core, sm_120a->lamq14, gb10->gb10)."""
    prof = _model_registry.normalize_gpu_profile(gpu_profile)
    if prof == "gb10":
        return "gb10"
    if prof == "sm_120a":
        return "lamq14"
    return "core"


def _exe(path: Path) -> Path:
    if os.name == "nt":
        win_p = path.with_suffix(".exe")
        if win_p.exists():
            return win_p
    return path


def _resolve_env_dflash(env: Optional[Dict[str, str]] = None) -> str:
    env_map = os.environ if env is None else env
    for key in ("DFLASH", "ZAKO_DFLASH"):
        val = env_map.get(key, "")
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _synthesize_spec_from_path(path: Path, models_dir: Path) -> Optional[_model_registry.ModelSpec]:
    """Build a ModelSpec from a direct file or directory path."""
    name = path.name
    low = name.lower()
    is_gemma4 = _model_registry._is_gemma4_name(name) or _model_registry._is_gemma4_name(path.parent.name)
    if is_gemma4:
        family = _model_registry.FAMILY_GEMMA4
        effort = _model_registry.REASONING_EFFORT_GEMMA4
        if path.is_dir():
            g4fp4_files = _model_registry._find_non_dflash_files(path, ".g4fp4")
            st_files = _model_registry._find_non_dflash_files(path, ".safetensors")
            base_id = "gemma4-26b-a4b-it-nvfp4" if "nvfp4" in low else "gemma4-26b-a4b-it"
            if g4fp4_files:
                return _model_registry.ModelSpec(
                    model_id=base_id,
                    family=family,
                    weight_format="g4fp4",
                    recommended_track="gemma4",
                    model_dir=str(path),
                    model_file=str(g4fp4_files[0]),
                    tokenizer_dir=_model_registry._find_tokenizer_dir(path, models_dir, family),
                    recommended_reasoning_effort=effort,
                )
            if st_files:
                primary_st = path / "model.safetensors"
                chosen_st = primary_st if primary_st.is_file() else st_files[0]
                return _model_registry.ModelSpec(
                    model_id=base_id,
                    family=family,
                    weight_format="gemma4_nvfp4" if "nvfp4" in low else "gemma4_safetensors",
                    recommended_track="gemma4",
                    model_dir=str(path),
                    model_file=str(chosen_st),
                    tokenizer_dir=_model_registry._find_tokenizer_dir(path, models_dir, family),
                    recommended_reasoning_effort=effort,
                )
            return None
        ext = path.suffix.lower()
        if ext in {".g4fp4", ".safetensors"}:
            parent_low = path.parent.name.lower()
            base_id = "gemma4-26b-a4b-it-nvfp4" if ("nvfp4" in low or "nvfp4" in parent_low) else "gemma4-26b-a4b-it"
            fmt = "g4fp4" if ext == ".g4fp4" else ("gemma4_nvfp4" if ("nvfp4" in low or "nvfp4" in parent_low) else "gemma4_safetensors")
            return _model_registry.ModelSpec(
                model_id=base_id,
                family=family,
                weight_format=fmt,
                recommended_track="gemma4",
                model_dir=str(path.parent),
                model_file=str(path),
                tokenizer_dir=_model_registry._find_tokenizer_dir(path.parent, models_dir, family),
                recommended_reasoning_effort=effort,
            )

    is_swift = _model_registry._is_swift_name(name) or _model_registry._is_swift_name(path.parent.name)
    family = _model_registry.FAMILY_SWIFT if is_swift else _model_registry.FAMILY_QWEN4
    effort = (
        _model_registry.REASONING_EFFORT_SWIFT
        if is_swift
        else _model_registry.REASONING_EFFORT_STOCK
    )
    lamq_hot = _model_registry._find_lamq_hot_dir(models_dir)
    lamq_hot_str = str(lamq_hot) if lamq_hot is not None else None

    if path.is_dir():
        if _model_registry._is_lamq14_dir(path) or ("lamq14" in low or ("lookatmyquant" in low and "14" in low)):
            return _model_registry.ModelSpec(
                model_id="swift-qwen4-35b-a3b-lamq14" if is_swift else "qwen4-35b-a3b-lamq14",
                family=family,
                weight_format="lamq14",
                recommended_track="lamq14",
                model_dir=str(path),
                tokenizer_dir=_model_registry._find_tokenizer_dir(path, models_dir, family),
                recommended_reasoning_effort=effort,
            )
        q4iq_files = _model_registry._find_non_dflash_files(path, ".q4iq")
        gguf_files = _model_registry._find_ple_gguf_files(path)
        q4b_files = _model_registry._find_non_dflash_files(path, ".q4b")
        if "nvfp4" in low and q4b_files:
            return _model_registry.ModelSpec(
                model_id="qwen4-35b-a3b-nvfp4",
                family=family,
                weight_format="nvfp4",
                recommended_track="nvfp4",
                model_dir=str(path),
                model_file=str(q4b_files[0]),
                tokenizer_dir=_model_registry._find_tokenizer_dir(path, models_dir, family),
                recommended_reasoning_effort=effort,
            )
        if ("iq3_xxs" in low or "iq3-xxs" in low) and q4iq_files:
            return _model_registry.ModelSpec(
                model_id="qwen4-35b-a3b-iq3-xxs",
                family=family,
                weight_format="iq3_xxs",
                recommended_track="iq3_xxs",
                model_dir=str(path),
                model_file=str(q4iq_files[0]),
                ple_gguf=_model_registry._pick_ple_gguf(gguf_files),
                tokenizer_dir=_model_registry._find_tokenizer_dir(path, models_dir, family),
                recommended_reasoning_effort=effort,
            )
        if q4iq_files:
            primary_q4iq = _model_registry._pick_primary_q4iq(q4iq_files, is_swift=is_swift)
            mid = "swift-qwen4-35b-a3b-q4iq" if is_swift else (
                "qwen4-35b-a3b-cyber-q4km" if ("cyber" in low or "q4_k_m" in low or "q4km" in low) else "qwen4-35b-a3b-core"
            )
            return _model_registry.ModelSpec(
                model_id=mid,
                family=family,
                weight_format="q4iq_core",
                recommended_track="core",
                model_dir=str(path),
                model_file=str(primary_q4iq),
                ple_gguf=_model_registry._pick_ple_gguf(gguf_files),
                lamq_hot_dir=None if is_swift else lamq_hot_str,
                tokenizer_dir=_model_registry._find_tokenizer_dir(path, models_dir, family),
                recommended_reasoning_effort=effort,
            )
        if gguf_files:
            mid = _model_registry._classify_swift_gguf_id(f"{name} {gguf_files[0].name}") if is_swift else "qwen4-35b-a3b-gguf"
            return _model_registry.ModelSpec(
                model_id=mid,
                family=family,
                weight_format="gguf",
                recommended_track="core",
                model_dir=str(path),
                model_file=str(gguf_files[0]),
                ple_gguf=_model_registry._pick_ple_gguf(gguf_files),
                tokenizer_dir=_model_registry._find_tokenizer_dir(path, models_dir, family),
                recommended_reasoning_effort=effort,
            )
        return None

    ext = path.suffix.lower()
    if ext == ".q4b":
        return _model_registry.ModelSpec(
            model_id="qwen4-35b-a3b-nvfp4",
            family=family,
            weight_format="nvfp4",
            recommended_track="nvfp4",
            model_dir=str(path.parent),
            model_file=str(path),
            tokenizer_dir=_model_registry._find_tokenizer_dir(path.parent, models_dir, family),
            recommended_reasoning_effort=effort,
        )
    if ext == ".gguf":
        mid = _model_registry._classify_swift_gguf_id(name) if is_swift else "qwen4-35b-a3b-gguf"
        return _model_registry.ModelSpec(
            model_id=mid,
            family=family,
            weight_format="gguf",
            recommended_track="core",
            model_dir=str(path.parent),
            model_file=str(path),
            ple_gguf=str(path),
            tokenizer_dir=_model_registry._find_tokenizer_dir(path.parent, models_dir, family),
            recommended_reasoning_effort=effort,
        )
    if ext == ".q4iq":
        is_iq3 = "iq3_xxs" in low or "iq3-xxs" in low or "iq3_xxs" in path.parent.name.lower()
        gguf_files = _model_registry._find_ple_gguf_files(path.parent) if path.parent.is_dir() else []
        if is_iq3:
            return _model_registry.ModelSpec(
                model_id="qwen4-35b-a3b-iq3-xxs",
                family=family,
                weight_format="iq3_xxs",
                recommended_track="iq3_xxs",
                model_dir=str(path.parent),
                model_file=str(path),
                ple_gguf=_model_registry._pick_ple_gguf(gguf_files),
                tokenizer_dir=_model_registry._find_tokenizer_dir(path.parent, models_dir, family),
                recommended_reasoning_effort=effort,
            )
        mid = "swift-qwen4-35b-a3b-q4iq" if is_swift else (
            "qwen4-35b-a3b-cyber-q4km" if ("cyber" in low or "q4_k_m" in low or "q4km" in low or "cyber" in path.parent.name.lower()) else "qwen4-35b-a3b-core"
        )
        return _model_registry.ModelSpec(
            model_id=mid,
            family=family,
            weight_format="q4iq_core",
            recommended_track="core",
            model_dir=str(path.parent),
            model_file=str(path),
            ple_gguf=_model_registry._pick_ple_gguf(gguf_files),
            lamq_hot_dir=None if is_swift else lamq_hot_str,
            tokenizer_dir=_model_registry._find_tokenizer_dir(path.parent, models_dir, family),
            recommended_reasoning_effort=effort,
        )
    return None


def _normalize_gemma4_kv(kv_mode: Optional[str]) -> str:
    raw = (kv_mode or "").strip().lower()
    if raw in ("", "auto", "fp8"):
        return "fp8"
    if raw in ("bf16", "fp16"):
        return "bf16"
    raise ValueError(f"Unsupported Gemma 4 KV mode: {kv_mode!r} (supported: fp8, bf16)")


def _resolve_gemma4_assistant_path(raw: Optional[str]) -> Optional[str]:
    if raw is None or not str(raw).strip():
        return None
    p = Path(str(raw).strip())
    if p.is_file():
        if p.suffix.lower() == ".g4as":
            return str(p)
        raise FileNotFoundError(
            f"Invalid Gemma 4 assistant file: {raw!r} (expected .g4as file)"
        )
    if p.is_dir():
        pref = p / "gemma4_assistant.g4as"
        if pref.is_file():
            return str(pref)
        cands = sorted(p.glob("*.g4as"))
        if cands:
            return str(cands[0])
        raise FileNotFoundError(
            f"No .g4as assistant file found in directory: {raw!r}"
        )
    raise FileNotFoundError(
        f"Gemma 4 assistant path does not exist: {raw!r}"
    )


def resolve_model_selection(
    models_dir: Path,
    model_arg: Optional[str] = None,
    track: str = "auto",
    gpu_profile: Optional[str] = None,
    explicit_dflash: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
) -> Tuple[Optional[_model_registry.ModelSpec], str, str, Optional[str]]:
    """Resolve (ModelSpec | None, resolved_track, gpu_profile, resolved_dflash) via model_registry.

    Supports registered model IDs/aliases (`lamq14`, `Cyber-Q4_K_M`, `LookAtMyQuant-5.3-13.5GB`,
    `Swift-Qwen4-35B-A3B*`, `iq3_xxs`, `nvfp4`) as well as direct file/directory paths.
    Drafter precedence: explicit `--dflash` > `$DFLASH` (> `$ZAKO_DFLASH`) > registry default.
    """
    prof = _model_registry.normalize_gpu_profile(gpu_profile) if gpu_profile else detect_gpu_profile()
    discovered = _model_registry.discover_models(models_dir, gpu_profile=prof)
    spec: Optional[_model_registry.ModelSpec] = None
    explicit_model = (model_arg or "").strip()

    if explicit_model:
        raw_path = Path(explicit_model)
        # 1. Direct path (existing file/dir, or explicit path syntax / weight suffix)
        looks_like_path = (
            raw_path.exists()
            or "/" in explicit_model
            or "\\" in explicit_model
            or raw_path.suffix.lower() in {".q4iq", ".gguf", ".q4b", ".g4fp4", ".safetensors"}
        )
        if looks_like_path:
            if raw_path.is_dir() and _model_registry._is_lamq53_hot_dir(raw_path):
                # Hot-expert overlay directory: attach to best core model.
                core_cands = [s for s in discovered if s.weight_format == "q4iq_core"]
                if core_cands:
                    base = _model_registry.select_default_model(core_cands, prof)
                    assert base is not None
                    spec = _model_registry.ModelSpec(**base.to_dict())
                    spec.lamq_hot_dir = str(raw_path)
            else:
                resolved_str = str(raw_path.resolve()) if raw_path.exists() else str(raw_path)
                for cand in discovered:
                    if cand.model_file and (
                        cand.model_file == str(raw_path)
                        or (Path(cand.model_file).exists() and str(Path(cand.model_file).resolve()) == resolved_str)
                    ):
                        spec = cand
                        break
                    if cand.model_dir and raw_path.is_dir() and (
                        cand.model_dir == str(raw_path)
                        or (Path(cand.model_dir).exists() and str(Path(cand.model_dir).resolve()) == resolved_str)
                    ):
                        spec = cand
                        break
                if spec is None:
                    spec = _synthesize_spec_from_path(raw_path, models_dir)

        # 2. Registry ID / friendly alias lookup
        if spec is None:
            q = explicit_model.lower()
            q_norm = re.sub(r"[^a-z0-9]+", "-", q).strip("-")

            # Exact model_id match
            for cand in discovered:
                if cand.model_id.lower() == q or cand.model_id.lower() == q_norm:
                    spec = cand
                    break

            # Exact dir basename or file name/stem match
            if spec is None:
                for cand in discovered:
                    names = []
                    if cand.model_dir:
                        names.append(Path(cand.model_dir).name.lower())
                    if cand.model_file:
                        pf = Path(cand.model_file)
                        names.extend([pf.name.lower(), pf.stem.lower()])
                    if q in names:
                        spec = cand
                        break

            # LAMQ-5.3 hot-expert overlay alias (e.g. LookAtMyQuant-5.3-13.5GB, lamq53, lamq-5.3)
            if spec is None and (
                ("lookatmyquant" in q and ("5.3" in q or "5_3" in q or "13.5" in q))
                or q_norm in {"lamq53", "lamq-5-3", "lamq-53"}
            ):
                core_cands = [s for s in discovered if s.weight_format == "q4iq_core"]
                if core_cands:
                    with_hot = [s for s in core_cands if s.lamq_hot_dir]
                    base = _model_registry.select_default_model(with_hot or core_cands, prof)
                    if base is not None:
                        spec = _model_registry.ModelSpec(**base.to_dict())
                        if not spec.lamq_hot_dir:
                            hot = _model_registry._find_lamq_hot_dir(models_dir)
                            if hot is not None:
                                spec.lamq_hot_dir = str(hot)

            # Canonical track / family aliases
            if spec is None:
                cands: List[_model_registry.ModelSpec] = []
                if q_norm in {"lamq14", "lookatmyquant-14-7gb", "qwen4-lamq14"}:
                    cands = [s for s in discovered if s.weight_format == "lamq14" and s.family == _model_registry.FAMILY_QWEN4]
                    if not cands:
                        cands = [s for s in discovered if s.weight_format == "lamq14"]
                elif q_norm in {"cyber-q4-k-m", "cyber-q4km", "q4-k-m", "q4km", "core"}:
                    cands = [s for s in discovered if s.weight_format == "q4iq_core" and s.family == _model_registry.FAMILY_QWEN4]
                    if not cands:
                        cands = [s for s in discovered if s.weight_format == "q4iq_core"]
                elif q_norm in {"iq3-xxs", "iq3xxs"}:
                    cands = [s for s in discovered if s.weight_format == "iq3_xxs"]
                elif q_norm in {"nvfp4"}:
                    cands = [s for s in discovered if s.weight_format == "nvfp4"]
                elif "gemma4" in q_norm or "gemma-4" in q_norm:
                    cands = [s for s in discovered if s.family == _model_registry.FAMILY_GEMMA4]
                elif "swift" in q:
                    swift_all = [s for s in discovered if s.family == _model_registry.FAMILY_SWIFT]
                    if "lamq14" in q:
                        cands = [s for s in swift_all if s.weight_format == "lamq14"] or swift_all
                    elif "gsq" in q or "rco" in q:
                        cands = [s for s in swift_all if "gsq" in s.model_id or "rco" in s.model_id] or swift_all
                    elif "q4km" in q or "q4_k_m" in q or "q4-k-m" in q:
                        cands = [s for s in swift_all if "q4km" in s.model_id or s.weight_format == "q4iq_core"] or swift_all
                    elif "q4iq" in q:
                        cands = [s for s in swift_all if s.weight_format == "q4iq_core"] or swift_all
                    else:
                        cands = swift_all
                else:
                    # Substring fallback on model_id / dir / file
                    for cand in discovered:
                        hay = " ".join(
                            x for x in (
                                cand.model_id,
                                Path(cand.model_dir).name if cand.model_dir else "",
                                Path(cand.model_file).name if cand.model_file else "",
                            ) if x
                        ).lower()
                        if q in hay or (q_norm and q_norm in re.sub(r"[^a-z0-9]+", "-", hay)):
                            cands.append(cand)
                if cands:
                    spec = _model_registry.select_default_model(cands, prof)

        if spec is None:
            avail = ", ".join(s.model_id for s in discovered) or "(none discovered)"
            raise FileNotFoundError(
                f"Model '{explicit_model}' not found in {models_dir} or as a direct path. Available: {avail}"
            )
    else:
        if track == "auto":
            spec = _model_registry.select_default_model(discovered, prof)
        elif track == "lamq14":
            cands = [s for s in discovered if s.weight_format == "lamq14"]
            spec = _model_registry.select_default_model(cands, prof) if cands else None
        elif track == "gb10":
            lamq_cands = [s for s in discovered if s.weight_format == "lamq14"]
            if lamq_cands:
                spec = _model_registry.select_default_model(lamq_cands, "gb10")
            else:
                core_cands = [s for s in discovered if s.weight_format in ("q4iq_core", "gguf")]
                spec = _model_registry.select_default_model(core_cands, "gb10") if core_cands else None
        elif track == "core":
            cands = [s for s in discovered if s.weight_format in ("q4iq_core", "gguf")]
            spec = _model_registry.select_default_model(cands, prof) if cands else None
        elif track == "nvfp4":
            cands = [s for s in discovered if s.weight_format == "nvfp4"]
            spec = _model_registry.select_default_model(cands, prof) if cands else None
        elif track == "iq3_xxs":
            cands = [s for s in discovered if s.weight_format == "iq3_xxs"]
            spec = _model_registry.select_default_model(cands, prof) if cands else None
        elif track == "gemma4":
            cands = [s for s in discovered if s.family == _model_registry.FAMILY_GEMMA4 or s.recommended_track == "gemma4"]
            spec = _model_registry.select_default_model(cands, prof) if cands else None

    # Determine resolved track
    if track == "gb10":
        if spec is not None and spec.weight_format in ("q4iq_core", "gguf"):
            resolved_track = "core"
        else:
            resolved_track = "gb10"
    elif track != "auto":
        resolved_track = track
    elif explicit_model and spec is not None:
        if prof == "gb10" and spec.recommended_track == "lamq14":
            resolved_track = "gb10"
        else:
            resolved_track = spec.recommended_track
    elif prof == "gb10":
        if spec is not None and spec.weight_format in ("q4iq_core", "gguf"):
            resolved_track = "core"
        else:
            resolved_track = "gb10"
    elif prof in ("sm_86", "sm_120a"):
        resolved_track = track_for_gpu_profile(prof)
    elif spec is not None:
        resolved_track = spec.recommended_track
    else:
        resolved_track = "core"

    env_df = _resolve_env_dflash(env)
    drafter_track = "lamq14" if resolved_track == "gb10" else resolved_track
    resolved_dflash = _model_registry.resolve_best_drafter(
        models_dir=models_dir,
        track=drafter_track,
        model_spec=spec,
        explicit_dflash=(explicit_dflash or ""),
        env_dflash=env_df,
    )
    return spec, resolved_track, prof, resolved_dflash


def build_default_engine_cmd(
    repo_root: Path,
    models_dir: Path,
    track: str,
    prec_flag: str,
    max_seq: Optional[int],
    kv_mode: Optional[str],
    expert_profile: Optional[str],
    spec_mode: str = "hybrid",
    dflash_path: Optional[str] = None,
    vram_target_mib: float = 12350.0,
    model_dir_override: Optional[str] = None,
    model: Optional[str] = None,
    ple_gguf: Optional[str] = None,
    lamq_experts: Optional[str] = None,
    lamq_meta: Optional[str] = None,
    router_mode: str = "stock",
    max_slots: int = 1,
    env: Optional[Dict[str, str]] = None,
    max_tokens: Optional[int] = None,
) -> Tuple[List[str], str]:
    """Auto-detect binary, weights, KV precision, and hardware-specific backend (core / lamq14 / gb10 / nvfp4 / iq3_xxs)."""
    gpu_name, vram_mb, cc_major = detect_nvidia_gpu()
    gpu_profile = detect_gpu_profile((gpu_name, vram_mb, cc_major))
    is_gb10_profile = (gpu_profile == "gb10" or track == "gb10")
    lamq14_bin = _exe(repo_root / "zako-lamq14")
    gb10_bin = _exe(repo_root / "zako-gb10") if _exe(repo_root / "zako-gb10").exists() else lamq14_bin
    gemma4_bin = _exe(repo_root / "zako-gemma4")
    nvfp4_bin = _exe(repo_root / "qwen4_fast")
    iq_bin = _exe(repo_root / "zako-core") if _exe(repo_root / "zako-core").exists() else _exe(repo_root / "qwen4_fast_iq")

    resolved_spec, resolved_track, _prof, resolved_dflash = resolve_model_selection(
        models_dir=models_dir,
        model_arg=model,
        track=track,
        gpu_profile=gpu_profile,
        explicit_dflash=dflash_path,
        env=env,
    )
    env_df = _resolve_env_dflash(env)
    explicit_or_env_df = (
        dflash_path.strip()
        if isinstance(dflash_path, str) and dflash_path.strip()
        else (env_df or None)
    )

    lamq_dir_cands = [
        Path(model_dir_override) if model_dir_override else None,
        Path(resolved_spec.model_dir) if (resolved_spec and resolved_spec.weight_format == "lamq14" and resolved_spec.model_dir) else None,
        models_dir / "Qwen4-35B-A3B-LookAtMyQuant-14.7GB",
        repo_root.parent.parent / "models" / "Qwen4-35B-A3B-LookAtMyQuant-14.7GB",
    ]
    lamq_dir = next((p for p in lamq_dir_cands if p is not None and p.exists()), None)

    effective_track = resolved_track
    if effective_track == "gb10" and resolved_spec is not None and resolved_spec.weight_format in ("q4iq_core", "gguf") and resolved_spec.model_file:
        effective_track = "core"
    if track == "auto" and not model:
        nvfp4_weights = models_dir / "nvfp4" / "qwen4_gpu.q4b"
        iq_weights = models_dir / "iq3_xxs" / "qwen4_iq.q4iq"
        if effective_track == "gb10" and gb10_bin.exists() and lamq_dir is not None:
            effective_track = "gb10"
        elif effective_track == "lamq14" and lamq14_bin.exists() and lamq_dir is not None:
            effective_track = "lamq14"
        elif effective_track == "core" and resolved_spec is not None and resolved_spec.weight_format in ("q4iq_core", "gguf") and iq_bin.exists():
            effective_track = "core"
        elif cc_major >= 12 and vram_mb >= 28000 and nvfp4_bin.exists() and nvfp4_weights.exists():
            effective_track = "nvfp4"
        elif resolved_spec is not None and resolved_spec.weight_format in ("q4iq_core", "gguf") and iq_bin.exists():
            effective_track = "core"
        elif iq_bin.exists() and iq_weights.exists():
            effective_track = "iq3_xxs"
        elif nvfp4_bin.exists() and nvfp4_weights.exists():
            effective_track = "nvfp4"
        else:
            effective_track = "core"

    if effective_track == "gemma4":
        binary = gemma4_bin
        if not binary.exists():
            raise FileNotFoundError(
                f"Gemma 4 engine binary not found: {binary}. Build `zako-gemma4` first."
            )
        seq = max_seq or 131072
        kv = _normalize_gemma4_kv(kv_mode)
        model_target = (
            resolved_spec.model_file
            if (resolved_spec and resolved_spec.model_file)
            else (
                resolved_spec.model_dir
                if (resolved_spec and resolved_spec.model_dir)
                else str(models_dir / "Gemma-4-26B-A4B-IT-NVFP4" / "model.safetensors")
            )
        )
        df = _resolve_gemma4_assistant_path(explicit_or_env_df or resolved_dflash)
        cmd = [str(binary), "--model", model_target]
        if df:
            cmd.extend(["--assistant", df])
        cmd.extend(["--max-seq", str(seq), "--kv", kv, "--serve-stdin"])
        model_label = f"{resolved_spec.model_id}, " if resolved_spec else ""
        desc = f"gemma4 ({model_label}kv={kv}, max_seq={seq}, gpu={gpu_name or 'CUDA'})"
        return cmd, desc

    if effective_track in ("lamq14", "gb10"):
        binary = gb10_bin if effective_track == "gb10" else lamq14_bin
        if not binary.exists():
            raise FileNotFoundError(
                f"Blackwell {'GB10' if effective_track == 'gb10' else 'LAMQ14'} binary not found: {binary}. "
                f"Run `make -C engines/zako lamq14`."
            )
        if lamq_dir is None:
            raise FileNotFoundError("LAMQ14 model directory not found (pass --model or --model-dir).")
        seq = max_seq or 262144
        eff_spec = "dflash2" if spec_mode == "dflash" else spec_mode
        if eff_spec == "hybrid-copy":
            eff_spec = "hybrid"
        df = explicit_or_env_df or resolved_dflash
        if not df:
            for cand in (
                models_dir / "DFlash2" / "dflash2_m4_coding_v4.q4iq",
                models_dir / "DFlash2" / "dflash2_m4_coding_v3.q4iq",
                models_dir / "DFlash2" / "dflash2_q4.q4iq",
                repo_root.parent.parent / "models" / "DFlash2" / "dflash2_m4_coding_v4.q4iq",
                repo_root.parent.parent / "models" / "DFlash2" / "dflash2_q4.q4iq",
            ):
                if cand.exists():
                    df = str(cand)
                    break
        cmd = [
            str(binary),
            "--model-dir", str(lamq_dir),
            "--max-seq", str(seq),
            "--vram-target-mib", f"{vram_target_mib:g}",
            "--spec-mode", eff_spec,
        ]
        if max_slots and max_slots > 1:
            cmd.extend(["--serve-batch", "--max-slots", str(max_slots)])
        else:
            cmd.append("--serve-stdin")
        if df and eff_spec in ("dflash2", "hybrid"):
            cmd.extend(["--dflash", df])
        arch_label = "sm_121" if effective_track == "gb10" else "sm_120a"
        model_label = f"{resolved_spec.model_id}, " if resolved_spec else ""
        desc = (
            f"{effective_track} ({model_label}{arch_label}, spec={eff_spec}, max_seq={seq}, "
            f"vram_target={vram_target_mib:g}MiB, gpu={gpu_name or ('GB10' if effective_track == 'gb10' else 'Blackwell')})"
        )
        return cmd, desc

    if effective_track == "nvfp4":
        binary = nvfp4_bin
        if not binary.exists():
            raise FileNotFoundError(f"Engine binary not found: {binary}. Run deploy.sh / deploy.ps1 first.")
        seq = max_seq or 262144
        kv = kv_mode if (kv_mode and kv_mode != "auto") else "fp8"
        model_file = (
            resolved_spec.model_file
            if (resolved_spec and resolved_spec.weight_format == "nvfp4" and resolved_spec.model_file)
            else str(models_dir / "nvfp4" / "qwen4_gpu.q4b")
        )
        model_parent = Path(model_file).parent
        df = explicit_or_env_df
        if not df:
            if resolved_dflash and resolved_dflash.lower().endswith(".q4b"):
                df = resolved_dflash
            else:
                df = str(model_parent / "dflash2.q4b")
        cmd = [
            str(binary),
            "--model", model_file,
            "--dflash", df,
            "--ple-dir", str(model_parent / "ple_fp8"),
            prec_flag,
            "--max-seq", str(seq),
            "--kv", kv,
            "--serve-stdin",
        ]
        desc = f"nvfp4 ({prec_flag}, kv={kv}, max_seq={seq}, gpu={gpu_name or 'CUDA'})"
        return cmd, desc

    if effective_track == "core" and resolved_spec is not None and resolved_spec.model_file:
        binary = iq_bin
        if not binary.exists():
            raise FileNotFoundError(f"Engine binary not found: {binary}. Run `make -C engines/zako core`.")
        seq = max_seq or 262144
        if kv_mode and kv_mode != "auto":
            kv = kv_mode
        elif is_gb10_profile:
            kv = "int8"
        elif vram_mb >= 22000:
            kv = "bf16"
        else:
            kv = "int8"
        df = explicit_or_env_df or resolved_dflash
        cmd = [
            str(binary),
            "--model", resolved_spec.model_file,
        ]
        eff_ple = ple_gguf or resolved_spec.ple_gguf
        if eff_ple:
            cmd.extend(["--ple-gguf", eff_ple])
        if df:
            cmd.extend(["--dflash", df])
        eff_lamq_experts = lamq_experts
        eff_lamq_meta = lamq_meta
        if not eff_lamq_experts and resolved_spec.lamq_hot_dir:
            cand_exp = Path(resolved_spec.lamq_hot_dir) / "lamq_experts.bin"
            cand_meta = Path(resolved_spec.lamq_hot_dir) / "lamq_meta.bin"
            if cand_exp.is_file() and cand_meta.is_file():
                eff_lamq_experts = str(cand_exp)
                eff_lamq_meta = eff_lamq_meta or str(cand_meta)
        if eff_lamq_experts:
            cmd.extend(["--lamq-experts", eff_lamq_experts])
        if eff_lamq_meta:
            cmd.extend(["--lamq-meta", eff_lamq_meta])
        if eff_lamq_experts and router_mode:
            cmd.extend(["--router-mode", router_mode])
        cmd.extend(["--max-seq", str(seq), "--kv", kv])
        if is_gb10_profile:
            eff_max_new = max_tokens or DEFAULT_MAX_TOKENS
            cmd.extend(["--max-new", str(eff_max_new)])
        prof = expert_profile
        if not prof and 0 < vram_mb < 15000:
            cand_a = repo_root / "profiles" / "expert_profile_q4ep.bin"
            cand_b = Path(resolved_spec.model_dir) / "expert_profile_q4ep.bin" if resolved_spec.model_dir else None
            if cand_a.exists():
                prof = str(cand_a)
            elif cand_b is not None and cand_b.exists():
                prof = str(cand_b)
        if prof:
            cmd.extend(["--expert-profile", prof])
        if max_slots and max_slots > 1:
            cmd.extend(["--serve-batch", "--max-slots", str(max_slots)])
        else:
            cmd.append("--serve-stdin")
        if is_gb10_profile:
            desc = (
                f"core ({resolved_spec.model_id}, profile=gb10, sm_121, kv={kv}, "
                f"max_seq={seq}, max_tokens={max_tokens or DEFAULT_MAX_TOKENS}, "
                f"gpu={gpu_name or 'GB10'})"
            )
        else:
            desc = f"core ({resolved_spec.model_id}, kv={kv}, max_seq={seq}, gpu={gpu_name or 'CUDA'})"
        return cmd, desc

    # Legacy iq3_xxs / fallback core path
    binary = iq_bin
    if not binary.exists():
        raise FileNotFoundError(f"Engine binary not found: {binary}. Run deploy.sh / deploy.ps1 first.")
    seq = max_seq or 262144
    if kv_mode:
        kv = kv_mode
    elif vram_mb >= 22000:
        kv = "bf16"
    else:
        kv = "int8"

    iq_model_file = (
        resolved_spec.model_file
        if (resolved_spec and resolved_spec.weight_format == "iq3_xxs" and resolved_spec.model_file)
        else str(models_dir / "iq3_xxs" / "qwen4_iq.q4iq")
    )
    iq_ple = (
        ple_gguf
        or (resolved_spec.ple_gguf if (resolved_spec and resolved_spec.weight_format == "iq3_xxs") else None)
        or str(models_dir / "iq3_xxs" / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf")
    )
    df = explicit_or_env_df
    if not df:
        if model and resolved_dflash:
            df = resolved_dflash
        else:
            df = str(models_dir / "iq3_xxs" / "dflash2_q4.q4iq")
    cmd = [
        str(binary),
        "--model", iq_model_file,
        "--ple-gguf", iq_ple,
        "--dflash", df,
        "--max-seq", str(seq),
        "--kv", kv,
        "--serve-stdin",
    ]
    prof = expert_profile
    if not prof and 0 < vram_mb < 15000:
        cand_a = repo_root / "profiles" / "expert_profile_q4ep.bin"
        cand_b = models_dir / "iq3_xxs" / "expert_profile_q4ep.bin"
        if cand_a.exists():
            prof = str(cand_a)
        elif cand_b.exists():
            prof = str(cand_b)
    if prof:
        cmd.extend(["--expert-profile", prof])
    desc = f"iq3_xxs (kv={kv}, max_seq={seq}, gpu={gpu_name or 'CUDA'})"
    return cmd, desc


def normalize_messages_for_qwen4(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize OpenAI messages so Qwen4's chat_template.jinja never trips on JSON-string tool args."""
    out: List[Dict[str, Any]] = []
    for raw in messages:
        msg = dict(raw)
        if msg.get("content") is None:
            msg["content"] = ""
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            fixed_calls = []
            for tc in msg["tool_calls"]:
                tc_copy = dict(tc)
                fn = dict(tc_copy.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    s = args.strip()
                    if not s:
                        fn["arguments"] = {}
                    else:
                        try:
                            parsed = json.loads(s)
                            fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                        except Exception:
                            fn["arguments"] = {"raw": s}
                elif args is None:
                    fn["arguments"] = {}
                tc_copy["function"] = fn
                fixed_calls.append(tc_copy)
            msg["tool_calls"] = fixed_calls
        out.append(msg)
    return out


def coerce_param_value(raw_val: str, schema: Optional[Dict[str, Any]]) -> Any:
    """Coerce XML parameter string according to the declared tool JSON schema when present."""
    val = raw_val
    ptype = (schema or {}).get("type")
    if ptype == "string":
        return val
    stripped = val.strip()
    if ptype == "boolean":
        if stripped.lower() == "true":
            return True
        if stripped.lower() == "false":
            return False
    if ptype == "integer":
        try:
            return int(stripped)
        except ValueError:
            pass
    if ptype == "number":
        try:
            return float(stripped)
        except ValueError:
            pass
    if ptype in ("array", "object") or ptype is None:
        if stripped and stripped[0] in "[{\"0123456789-tfn":
            try:
                parsed = json.loads(stripped)
                if ptype is None and isinstance(parsed, (dict, list, bool, int, float)):
                    return parsed
                if ptype == "array" and isinstance(parsed, list):
                    return parsed
                if ptype == "object" and isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
    return val


def _build_tool_prop_schemas(tools: Optional[List[Dict[str, Any]]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Build mapping of function name -> {param_name: param_schema} from OpenAI tools list."""
    prop_schemas: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for t in (tools or []):
        fn = t.get("function") if isinstance(t, dict) and "function" in t else t
        if isinstance(fn, dict) and fn.get("name"):
            params = fn.get("parameters") or {}
            props = params.get("properties") if isinstance(params, dict) else {}
            prop_schemas[fn["name"]] = props if isinstance(props, dict) else {}
    return prop_schemas


def parse_qwen4_tool_call(body: str, tools: Optional[List[Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
    """Parse a single Qwen4 <tool_call>...</tool_call> inner body into an OpenAI function call dict."""
    text = body.strip()
    if not text:
        return None

    # Build schema lookup by function name -> property schemas
    prop_schemas = _build_tool_prop_schemas(tools)

    # Primary Qwen4 format: <function=name><parameter=k>v</parameter></function>
    m_fn = re.search(r"<function=([^>\s]+)>([\s\S]*?)(?:</function>|$)", text)
    if m_fn:
        fn_name = m_fn.group(1).strip()
        fn_body = m_fn.group(2)
        fn_props = prop_schemas.get(fn_name, {})
        args: Dict[str, Any] = {}
        for pm in re.finditer(r"<parameter=([^>\s]+)>\r?\n?([\s\S]*?)\r?\n?</parameter>", fn_body):
            k = pm.group(1).strip()
            v = pm.group(2)
            args[k] = coerce_param_value(v, fn_props.get(k))
        return {
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {
                "name": fn_name,
                "arguments": json.dumps(args, ensure_ascii=False),
            },
        }

    # Fallback JSON format: {"name": "...", "arguments": {...}}
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and obj.get("name"):
            args = obj.get("arguments", {})
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            return {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {"name": str(obj["name"]), "arguments": args},
            }
    except Exception:
        pass
    return None


SSE_TOOL_KEEPALIVE_INTERVAL_S: float = 2.0

_TYPED_NON_STRING_JSON_TYPES = frozenset(("integer", "number", "boolean", "array", "object"))
_PARAM_CLOSE_TAG = "</parameter>"
_PARAM_CLOSE_HOLD_BACK = (len(_PARAM_CLOSE_TAG) - 1) + 2  # max partial tag (11) + optional \r\n (2) = 13
_RE_FN_OPEN = re.compile(r"<function=([^>\s]+)>")
_RE_PARAM_OPEN = re.compile(r"<parameter=([^>\s]+)>")


def _strip_single_leading_eol(s: str) -> str:
    if s.startswith("\r\n"):
        return s[2:]
    if s.startswith("\n") or s.startswith("\r"):
        return s[1:]
    return s


def _strip_single_trailing_eol(s: str) -> str:
    if s.endswith("\r\n"):
        return s[:-2]
    if s.endswith("\n") or s.endswith("\r"):
        return s[:-1]
    return s


class StreamingToolCallParser:
    """Incremental parser for a single Qwen4 <tool_call>...</tool_call> block during SSE streaming.

    Streams OpenAI ``tool_calls`` deltas incrementally for XML
    ``<function=NAME><parameter=KEY>VAL</parameter>...</function>`` tool calls:
    - Emits the opening ``{`` + function name as soon as ``<function=NAME>`` closes.
    - Streams JSON-escaped character chunks for ``string`` (or untyped) parameters
      while holding back only the 13-char tail needed to avoid splitting
      ``</parameter>`` or stripping its optional surrounding newline.
    - Buffers schema-typed non-string parameters (``integer``, ``number``,
      ``boolean``, ``array``, ``object``) until ``</parameter>``, then coerces via
      ``coerce_param_value`` and emits their JSON value immediately.
    - Falls back cleanly to ``parse_qwen4_tool_call`` on ``finish()`` if the body
      uses raw JSON (``{...}``) or an unexpected non-XML format.
    """

    _STATE_HEADER = 0
    _STATE_IN_FUNCTION = 1
    _STATE_IN_PARAM_STREAMING = 2
    _STATE_IN_PARAM_BUFFERED = 3
    _STATE_DONE_FUNCTION = 4
    _STATE_RAW_JSON = 5

    def __init__(
        self,
        index: int,
        tools: Optional[List[Dict[str, Any]]] = None,
        call_id: Optional[str] = None,
    ) -> None:
        self.index = index
        self.tools = tools
        self.call_id = call_id or f"call_{uuid.uuid4().hex[:24]}"
        self._prop_schemas = _build_tool_prop_schemas(tools)
        self._state = self._STATE_HEADER
        self._buf = ""
        self.fn_name: Optional[str] = None
        self._fn_props: Dict[str, Dict[str, Any]] = {}
        self._param_count = 0
        self._param_name = ""
        self._param_schema: Optional[Dict[str, Any]] = None
        self._param_prefix = ""
        self._param_leading_pending = False
        self._emitted_args: List[str] = []

    def _make_arg_delta(self, arg_chunk: str) -> Dict[str, Any]:
        self._emitted_args.append(arg_chunk)
        return {
            "tool_calls": [{
                "index": self.index,
                "function": {"arguments": arg_chunk},
            }]
        }

    def feed(self, text: str) -> List[Dict[str, Any]]:
        if not text:
            return []
        self._buf += text
        deltas: List[Dict[str, Any]] = []

        while True:
            if self._state == self._STATE_HEADER:
                stripped = self._buf.lstrip()
                if not stripped:
                    break
                if stripped.startswith("{"):
                    self._state = self._STATE_RAW_JSON
                    break
                if stripped.startswith("<"):
                    m = _RE_FN_OPEN.match(stripped)
                    if m:
                        self.fn_name = m.group(1).strip()
                        self._fn_props = self._prop_schemas.get(self.fn_name, {})
                        self._buf = stripped[m.end():]
                        self._state = self._STATE_IN_FUNCTION
                        self._emitted_args.append("{")
                        deltas.append({
                            "tool_calls": [{
                                "index": self.index,
                                "id": self.call_id,
                                "type": "function",
                                "function": {"name": self.fn_name, "arguments": "{"},
                            }]
                        })
                        continue
                    # Still accumulating "<function=NAME>"?
                    if "<function=".startswith(stripped) or (
                        stripped.startswith("<function=") and ">" not in stripped
                    ):
                        break
                    # Some other tag/prefix -> fall back to parse_qwen4_tool_call on finish
                    self._state = self._STATE_RAW_JSON
                    break
                # Non-XML, non-whitespace prefix -> fall back to parse_qwen4_tool_call on finish
                self._state = self._STATE_RAW_JSON
                break

            if self._state == self._STATE_IN_FUNCTION:
                m_param = _RE_PARAM_OPEN.search(self._buf)
                fn_close_pos = self._buf.find("</function>")
                if fn_close_pos != -1 and (m_param is None or fn_close_pos < m_param.start()):
                    self._buf = self._buf[fn_close_pos + len("</function>"):]
                    self._state = self._STATE_DONE_FUNCTION
                    break
                if m_param is not None:
                    self._param_name = m_param.group(1).strip()
                    self._param_schema = self._fn_props.get(self._param_name)
                    ptype = (self._param_schema or {}).get("type")
                    self._buf = self._buf[m_param.end():]
                    prefix = ("," if self._param_count > 0 else "") + json.dumps(self._param_name, ensure_ascii=False) + ":"
                    self._param_count += 1
                    if ptype in _TYPED_NON_STRING_JSON_TYPES:
                        self._param_prefix = prefix
                        self._state = self._STATE_IN_PARAM_BUFFERED
                    else:
                        self._param_leading_pending = True
                        deltas.append(self._make_arg_delta(prefix + '"'))
                        self._state = self._STATE_IN_PARAM_STREAMING
                    continue
                break

            if self._state == self._STATE_IN_PARAM_STREAMING:
                if self._param_leading_pending:
                    if not self._buf or self._buf == "\r":
                        break
                    self._buf = _strip_single_leading_eol(self._buf)
                    self._param_leading_pending = False

                close_pos = self._buf.find(_PARAM_CLOSE_TAG)
                if close_pos != -1:
                    val_tail = _strip_single_trailing_eol(self._buf[:close_pos])
                    escaped = json.dumps(val_tail, ensure_ascii=False)[1:-1] if val_tail else ""
                    deltas.append(self._make_arg_delta(escaped + '"'))
                    self._buf = self._buf[close_pos + len(_PARAM_CLOSE_TAG):]
                    self._state = self._STATE_IN_FUNCTION
                    continue

                if len(self._buf) > _PARAM_CLOSE_HOLD_BACK:
                    safe_len = len(self._buf) - _PARAM_CLOSE_HOLD_BACK
                    chunk = self._buf[:safe_len]
                    self._buf = self._buf[safe_len:]
                    escaped = json.dumps(chunk, ensure_ascii=False)[1:-1]
                    if escaped:
                        deltas.append(self._make_arg_delta(escaped))
                break

            if self._state == self._STATE_IN_PARAM_BUFFERED:
                close_pos = self._buf.find(_PARAM_CLOSE_TAG)
                if close_pos != -1:
                    raw_val = _strip_single_trailing_eol(_strip_single_leading_eol(self._buf[:close_pos]))
                    coerced = coerce_param_value(raw_val, self._param_schema)
                    val_json = json.dumps(coerced, ensure_ascii=False)
                    deltas.append(self._make_arg_delta(self._param_prefix + val_json))
                    self._buf = self._buf[close_pos + len(_PARAM_CLOSE_TAG):]
                    self._state = self._STATE_IN_FUNCTION
                    continue
                break

            # _STATE_DONE_FUNCTION or _STATE_RAW_JSON: wait for finish()
            break

        return deltas

    def finish(self) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Finalize the tool call on </tool_call> (or EOF). Returns (final_deltas, parsed_call)."""
        deltas: List[Dict[str, Any]] = []
        if self._state in (self._STATE_HEADER, self._STATE_RAW_JSON):
            parsed = parse_qwen4_tool_call(self._buf, self.tools)
            if not parsed:
                return [], None
            deltas.append({
                "tool_calls": [{
                    "index": self.index,
                    "id": parsed["id"],
                    "type": "function",
                    "function": parsed["function"],
                }]
            })
            return deltas, parsed

        if self._state == self._STATE_IN_PARAM_STREAMING:
            rem = _strip_single_leading_eol(self._buf) if self._param_leading_pending else self._buf
            rem = _strip_single_trailing_eol(rem)
            escaped = json.dumps(rem, ensure_ascii=False)[1:-1] if rem else ""
            deltas.append(self._make_arg_delta(escaped + '"}'))
            self._buf = ""
            self._state = self._STATE_DONE_FUNCTION
        elif self._state == self._STATE_IN_PARAM_BUFFERED:
            raw_val = _strip_single_trailing_eol(_strip_single_leading_eol(self._buf))
            coerced = coerce_param_value(raw_val, self._param_schema)
            val_json = json.dumps(coerced, ensure_ascii=False)
            deltas.append(self._make_arg_delta(self._param_prefix + val_json + "}"))
            self._buf = ""
            self._state = self._STATE_DONE_FUNCTION
        else:
            deltas.append(self._make_arg_delta("}"))

        parsed = {
            "id": self.call_id,
            "type": "function",
            "function": {
                "name": self.fn_name or "",
                "arguments": "".join(self._emitted_args),
            },
        }
        return deltas, parsed


def _build_byte_decoder_trans() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return str.maketrans({chr(c): chr(b) for b, c in zip(bs, cs)})


_BYTE_DECODER_TRANS = _build_byte_decoder_trans()


class IncrementalDecoder:
    """Exact O(1) UTF-8-safe streaming BPE decoder (ByteLevel fast path + bounded fallback)."""

    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._pending: List[int] = []
        backend = getattr(tokenizer, "backend_tokenizer", None) or getattr(tokenizer, "_tok", None)
        self._id_to_token = getattr(backend, "id_to_token", None) if backend is not None else None
        self._byte_level = False
        if self._id_to_token is not None:
            if type(getattr(backend, "decoder", None)).__name__ == "ByteLevel":
                self._byte_level = True
            else:
                try:
                    probe = backend.encode(" ", add_special_tokens=False).ids
                    self._byte_level = len(probe) == 1 and self._id_to_token(probe[0]) == "Ġ"
                except Exception:
                    self._byte_level = False
        self._added: Dict[int, str] = {}
        if self._byte_level:
            raw_added = (
                backend.get_added_tokens_decoder()
                if hasattr(backend, "get_added_tokens_decoder")
                else getattr(tokenizer, "added_tokens_decoder", None)
            )
            if raw_added:
                self._added = {int(k): str(v.content if hasattr(v, "content") else v) for k, v in raw_added.items()}

    def reset(self) -> None:
        self._utf8.reset()
        self._pending.clear()

    def push(self, token_id: int) -> str:
        if self._byte_level:
            added_str = self._added.get(token_id)
            if added_str is not None:
                prefix = self._utf8.decode(b"", final=True)
                self._utf8.reset()
                return prefix + added_str
            tok_str = self._id_to_token(token_id)
            if not tok_str:
                return ""
            try:
                raw = tok_str.translate(_BYTE_DECODER_TRANS).encode("latin-1")
            except UnicodeEncodeError:
                prefix = self._utf8.decode(b"", final=True)
                self._utf8.reset()
                return prefix + tok_str
            return self._utf8.decode(raw, final=False)
        self._pending.append(token_id)
        text = self.tokenizer.decode(self._pending, skip_special_tokens=False)
        if not text.endswith("\ufffd") or len(self._pending) >= 4:
            self._pending.clear()
            return text
        return ""

    def flush(self) -> str:
        if self._byte_level:
            rem = self._utf8.decode(b"", final=True)
            self._utf8.reset()
            return rem
        if not self._pending:
            return ""
        text = self.tokenizer.decode(self._pending, skip_special_tokens=False)
        self._pending.clear()
        return text


def _current_rss_mib() -> float:
    """Return live process RSS in MiB (Linux /proc/self/status with getrusage fallback)."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(int(parts[1]) / 1024.0, 2)
    except OSError:
        pass
    try:
        import resource
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB, macOS reports bytes
        divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        return round(ru / divisor, 2)
    except Exception:
        return 0.0


def _engine_subprocess_env(
    base_env: Optional[Dict[str, str]] = None,
    extra_env: Optional[Dict[str, str]] = None,
    gpu_profile: Optional[str] = None,
    max_cpu_threads: Optional[int] = None,
) -> Dict[str, str]:
    """Return subprocess env with CUDA lib64 dirs, profile defaults, and CPU thread cap."""
    env = dict(os.environ if base_env is None else base_env)
    if extra_env:
        for k, v in extra_env.items():
            if v is not None:
                env[str(k)] = str(v)

    existing = [x for x in env.get("LD_LIBRARY_PATH", "").split(":") if x]
    candidates = [
        "/usr/local/cuda/lib64",
        "/usr/local/cuda/targets/x86_64-linux/lib",
    ]
    cuda_root = Path("/usr/local")
    if cuda_root.is_dir():
        for d in sorted(cuda_root.glob("cuda-*/lib64"), reverse=True):
            candidates.append(str(d))
    for c in candidates:
        if c not in existing and os.path.isdir(c):
            existing.append(c)
    if existing:
        env["LD_LIBRARY_PATH"] = ":".join(existing)

    norm_prof = _model_registry.normalize_gpu_profile(gpu_profile) if gpu_profile else ""
    eff_thread_cap = max_cpu_threads
    if norm_prof == "gb10":
        if not (env.get("ZAKO_PROFILE") or "").strip():
            env["ZAKO_PROFILE"] = "gb10"
        eff_thread_cap = (
            min(eff_thread_cap, GB10_MAX_CPU_THREADS)
            if eff_thread_cap is not None
            else GB10_MAX_CPU_THREADS
        )

    if eff_thread_cap is not None and eff_thread_cap > 0:
        raw_omp = (env.get("OMP_NUM_THREADS") or "").strip()
        try:
            cur_omp = int(raw_omp) if raw_omp else 0
        except ValueError:
            cur_omp = 0
        if cur_omp <= 0 or cur_omp > eff_thread_cap:
            env["OMP_NUM_THREADS"] = str(eff_thread_cap)

    return env



def _parse_done_kv_extras(parts: List[str], start_idx: int) -> Dict[str, Any]:
    """Parse optional trailing key=value telemetry on engine DONE lines.

    Supports engine-reported prefix-cache fields such as `cached_tokens=<n>`,
    `cached=<n>`, `start=<n>`, `start_p=<n>`, `cache_hit=<n|0|1|true|false>`,
    and `prefix_cached=<n>`.
    """
    extras: Dict[str, str] = {}
    for tok in parts[start_idx:]:
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        extras[k.strip().lower()] = v.strip()
    if not extras:
        return {}

    out: Dict[str, Any] = {}
    cached_val: Optional[int] = None
    for key in ("cached_tokens", "cached", "prefix_cached", "prefix_hit_tokens", "start", "start_p"):
        if key in extras:
            try:
                cached_val = max(0, int(extras[key]))
                break
            except ValueError:
                pass

    if "cache_hit" in extras:
        raw_hit = extras["cache_hit"].lower()
        if raw_hit in ("true", "yes"):
            out["cache_hit"] = True
        elif raw_hit in ("false", "no"):
            out["cache_hit"] = False
            if cached_val is None:
                cached_val = 0
        else:
            try:
                hit_int = int(raw_hit)
                out["cache_hit"] = hit_int > 0
                if cached_val is None:
                    cached_val = max(0, hit_int)
            except ValueError:
                pass

    if cached_val is not None:
        out["cached_tokens"] = cached_val
        if "cache_hit" not in out:
            out["cache_hit"] = cached_val > 0
    for vkey in ("vram_mib", "ledger_vram_mib"):
        if vkey in extras:
            try:
                out[vkey] = float(extras[vkey])
            except ValueError:
                pass
    return out


def build_usage_payload(
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int = 0,
) -> Dict[str, Any]:
    """Build OpenAI-compatible usage payload including prompt_tokens_details.cached_tokens."""
    pt = max(0, int(prompt_tokens))
    ct = max(0, int(completion_tokens))
    cached = max(0, min(int(cached_tokens), pt))
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "total_tokens": pt + ct,
        "prompt_tokens_details": {
            "cached_tokens": cached,
        },
    }


def build_chat_metrics(
    stats: Dict[str, Any], prompt_tokens: int, completion_tokens: int,
    cached_tokens: int, context_window: Optional[int], max_output_tokens: int,
    ttft_ms: Optional[float], elapsed_ms: float, done_reported: bool,
    cache_tracker_enabled: bool,
) -> Dict[str, Any]:
    """Opt-in SSE telemetry. A prefix match is not proof of an engine cache read."""
    def reported(key: str) -> Optional[float]:
        val = stats.get(key)
        if not done_reported or not isinstance(val, (int, float)) or not math.isfinite(val):
            return None
        return val if val >= 0 else None

    source = ("engine" if done_reported and stats.get("cached_tokens") is not None
              else "estimated" if cache_tracker_enabled and done_reported else "unavailable")
    cache_read = max(0, min(cached_tokens, prompt_tokens)) if source != "unavailable" else None
    return {
        "phase": "complete",
        "prompt_tokens": prompt_tokens,
        "output_tokens": completion_tokens,
        "context_used": prompt_tokens + completion_tokens,
        "context_window": context_window,
        "max_output_tokens": max_output_tokens,
        "prefill_tps": reported("prefill_tps"),
        "decode_tps": reported("decode_tps"),
        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
        "elapsed_ms": round(elapsed_ms, 1),
        "cache_read_tokens": cache_read,
        "cache_hit_rate": cache_read / prompt_tokens if cache_read is not None and prompt_tokens else None,
        "cache_source": source,
        "spec_avg_accept": reported("avg_accept"),
        "vram_mib": reported("vram_mib") if reported("vram_mib") is not None else reported("ledger_vram_mib"),
        "engine_done": done_reported,
    }


class PrefixCacheTracker:
    """Thread-safe multi-session LRU tracker for prompt prefix-cache telemetry.

    When the engine reports an explicit prefix-cache hit count on DONE
    (`cached_tokens=`, `start=`, `cache_hit=`), that value is authoritative.
    Otherwise, computes the longest shared prompt prefix against tracked LRU
    entries so multi-turn and multi-session clients see accurate cached-token
    accounting and `/health` exposes hit/miss/eviction metrics.
    """

    def __init__(self, max_entries: int = 8, min_prefix_tokens: int = 1, enabled: bool = True):
        self.max_entries = max(0, int(max_entries))
        self.min_prefix_tokens = max(1, int(min_prefix_tokens))
        self.enabled = bool(enabled) and self.max_entries > 0
        self._lock = threading.Lock()
        self._entries: "OrderedDict[Tuple[int, ...], float]" = OrderedDict()
        self._hits: int = 0
        self._misses: int = 0
        self._cached_tokens_total: int = 0
        self._last_cached_tokens: int = 0
        self._evictions: int = 0
        self._seen_restarts: int = 0

    @staticmethod
    def _lcp_len(a: Tuple[int, ...], b: List[int]) -> int:
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        return i

    def invalidate(self) -> None:
        with self._lock:
            self._entries.clear()

    def observe(
        self,
        prompt_ids: List[int],
        engine_cached_tokens: Optional[int] = None,
        worker_restarts: int = 0,
    ) -> int:
        pt = len(prompt_ids)
        with self._lock:
            if worker_restarts != self._seen_restarts:
                self._entries.clear()
                self._seen_restarts = int(worker_restarts)

            best_key: Optional[Tuple[int, ...]] = None
            best_lcp = 0
            if self.enabled and pt > 0:
                for key in self._entries.keys():
                    lcp = self._lcp_len(key, prompt_ids)
                    if lcp >= self.min_prefix_tokens and lcp > best_lcp:
                        best_lcp = lcp
                        best_key = key

            if engine_cached_tokens is not None:
                cached = max(0, min(int(engine_cached_tokens), pt))
            elif self.enabled:
                cached = best_lcp
            else:
                cached = 0

            if best_key is not None:
                self._entries.move_to_end(best_key)

            if self.enabled and pt > 0:
                new_key = tuple(prompt_ids)
                if new_key in self._entries:
                    self._entries.move_to_end(new_key)
                    self._entries[new_key] = time.monotonic()
                else:
                    self._entries[new_key] = time.monotonic()
                    while len(self._entries) > self.max_entries:
                        self._entries.popitem(last=False)
                        self._evictions += 1

            if cached > 0:
                self._hits += 1
                self._cached_tokens_total += cached
            else:
                self._misses += 1
            self._last_cached_tokens = cached
            return cached

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "enabled": self.enabled,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 4) if total > 0 else 0.0,
                "cached_tokens_total": self._cached_tokens_total,
                "last_cached_tokens": self._last_cached_tokens,
                "entries": len(self._entries),
                "max_entries": self.max_entries,
                "evictions": self._evictions,
            }


class EngineWorker:
    """Thread-safe manager around `--serve-stdin` or concurrent `--serve-batch` CUDA engine.
    Enforces explicit lifecycle, bounded queues, request deadlines, and cancellation."""

    def __init__(
        self,
        cmd: List[str],
        default_mode: str = "hybrid",
        startup_timeout_s: float = 180.0,
        request_timeout_s: float = 600.0,
        max_queue_size: int = 4096,
        max_inflight: int = 64,
        auto_start: bool = True,
        extra_env: Optional[Dict[str, str]] = None,
        gpu_profile: Optional[str] = None,
        max_cpu_threads: Optional[int] = None,
    ):
        self.cmd = cmd
        self.default_mode = default_mode
        self.batch_mode = "--serve-batch" in cmd
        self.startup_timeout_s = startup_timeout_s
        self.request_timeout_s = request_timeout_s
        self.max_queue_size = max_queue_size
        self.max_inflight = max_inflight
        self.extra_env = dict(extra_env) if extra_env else None
        self.gpu_profile = gpu_profile
        self.max_cpu_threads = max_cpu_threads
        self.proc: Optional[subprocess.Popen[str]] = None
        self.lock = threading.Lock()
        self._q_lock = threading.Lock()
        self._queues: Dict[str, "queue.Queue[Tuple[str, Any]]"] = {}
        self._stop_ev = threading.Event()
        self._reader_thread: Optional[threading.Thread] = None
        self._stdout_buf = bytearray()
        self._start_count = 0
        self.restarts = 0
        if auto_start:
            self.start()

    def _read_line_fd(
        self,
        fd: int,
        deadline: Optional[float],
        cancel_event: Optional[threading.Event] = None,
        poll_s: float = 0.25,
    ) -> Optional[str]:
        """Read one newline-delimited line directly from fd without TextIOWrapper/select buffering deadlocks."""
        while True:
            nl = self._stdout_buf.find(b"\n")
            if nl != -1:
                raw = bytes(self._stdout_buf[: nl + 1])
                del self._stdout_buf[: nl + 1]
                return raw.decode("utf-8", errors="replace")
            if cancel_event is not None and cancel_event.is_set():
                return None
            timeout = poll_s
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("Engine read deadline exceeded")
                timeout = min(poll_s, rem)
            ready, _, _ = select.select([fd], [], [], timeout)
            if not ready:
                continue
            chunk = os.read(fd, 4096)
            if not chunk:
                if self._stdout_buf:
                    raw = bytes(self._stdout_buf)
                    self._stdout_buf.clear()
                    return raw.decode("utf-8", errors="replace")
                return ""
            self._stdout_buf.extend(chunk)

    @staticmethod
    def _readline_with_deadline(
        stream: Any,
        deadline: float,
        cancel_event: Optional[threading.Event] = None,
        poll_s: float = 0.25,
    ) -> Optional[str]:
        """Read one line without unbounded blocking; raises TimeoutError on deadline or returns None on cancel."""
        fd = stream.fileno()
        while True:
            if cancel_event is not None and cancel_event.is_set():
                return None
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("Engine read deadline exceeded")
            ready, _, _ = select.select([fd], [], [], min(poll_s, rem))
            if ready:
                return stream.readline()

    def _enqueue_bounded(self, q: "queue.Queue[Tuple[str, Any]]", item: Tuple[str, Any]) -> None:
        try:
            q.put(item, timeout=1.0)
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            try:
                q.put_nowait(item)
            except queue.Full:
                pass

    def _fail_all_queues(self, reason: str) -> None:
        with self._q_lock:
            for q in self._queues.values():
                self._enqueue_bounded(q, ("err", reason))
            self._queues.clear()

    def _batch_reader_loop(self) -> None:
        proc = self.proc
        if proc is None or proc.stdout is None:
            return
        fd = proc.stdout.fileno()
        while not self._stop_ev.is_set():
            try:
                line = self._read_line_fd(fd, deadline=None, cancel_event=self._stop_ev, poll_s=0.25)
            except (ValueError, OSError):
                break
            if line is None or line == "":
                break
            s = line.strip()
            if not s:
                continue
            parts = s.split()
            tag = parts[0]
            if tag == "TOK" and len(parts) >= 3:
                rid, tid = parts[1], int(parts[2])
                with self._q_lock:
                    q = self._queues.get(rid)
                if q is not None:
                    self._enqueue_bounded(q, ("tokens", [tid]))
            elif tag == "DONE" and len(parts) >= 2:
                rid = parts[1]
                stats: Dict[str, Any] = {
                    "completion_tokens": int(parts[2]) if len(parts) > 2 and "=" not in parts[2] else 0,
                    "prefill_tps": float(parts[3]) if len(parts) > 3 and "=" not in parts[3] else 0.0,
                    "decode_tps": float(parts[4]) if len(parts) > 4 and "=" not in parts[4] else 0.0,
                    "avg_accept": 1.0,
                }
                stats.update(_parse_done_kv_extras(parts, 2))
                with self._q_lock:
                    q = self._queues.pop(rid, None)
                if q is not None:
                    self._enqueue_bounded(q, ("done", stats))
            elif tag == "ERR" and len(parts) >= 2:
                rid = parts[1]
                msg = " ".join(parts[2:]) if len(parts) > 2 else "engine error"
                with self._q_lock:
                    q = self._queues.pop(rid, None)
                if q is not None:
                    self._enqueue_bounded(q, ("err", msg))
        self._fail_all_queues("Engine process exited unexpectedly")

    def start(self) -> None:
        self.stop()
        self._stop_ev.clear()
        self._stdout_buf.clear()
        print(f"[serve] Starting engine: {' '.join(shlex.quote(c) for c in self.cmd)}", flush=True)
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
            env=_engine_subprocess_env(
                extra_env=self.extra_env,
                gpu_profile=self.gpu_profile,
                max_cpu_threads=self.max_cpu_threads,
            ),
        )
        assert self.proc.stdout is not None
        stdout_fd = self.proc.stdout.fileno()
        deadline = time.monotonic() + self.startup_timeout_s
        while True:
            try:
                line = self._read_line_fd(stdout_fd, deadline, self._stop_ev)
            except TimeoutError:
                self.stop()
                raise TimeoutError(f"Engine did not emit READY within {self.startup_timeout_s:.1f}s")
            if line is None:
                self.stop()
                raise RuntimeError("Engine startup cancelled")
            if line == "":
                rc = self.proc.wait()
                self.proc = None
                raise RuntimeError(f"Engine exited before READY (rc={rc})")
            s = line.strip()
            if s == "READY" or s.startswith("READY "):
                if self._start_count > 0:
                    self.restarts += 1
                self._start_count += 1
                print(f"[serve] Engine {s} (batch_mode={self.batch_mode}).", flush=True)
                if self.batch_mode:
                    self._reader_thread = threading.Thread(target=self._batch_reader_loop, daemon=True)
                    self._reader_thread.start()
                return
            if s:
                print(f"[engine] {s}", flush=True)

    def stop(self) -> None:
        self._stop_ev.set()
        self._fail_all_queues("Engine worker stopped")
        proc = self.proc
        self.proc = None
        if proc is not None:
            if proc.poll() is None:
                try:
                    if proc.stdin is not None:
                        proc.stdin.write("QUIT\n")
                        proc.stdin.flush()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                        try:
                            proc.wait(timeout=2.0)
                        except Exception:
                            pass
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
            else:
                try:
                    proc.wait(timeout=0.5)
                except Exception:
                    pass
            for s in (proc.stdin, proc.stdout):
                if s is not None:
                    try:
                        s.close()
                    except Exception:
                        pass
        rt = self._reader_thread
        self._reader_thread = None
        if rt is not None and rt.is_alive() and rt is not threading.current_thread():
            rt.join(timeout=2.0)

    def is_ready(self) -> bool:
        proc = self.proc
        return proc is not None and proc.poll() is None and not self._stop_ev.is_set()

    def backend_status(self) -> str:
        proc = self.proc
        if proc is None:
            return "stopped"
        if proc.poll() is None:
            return "ready"
        return "crashed"

    def stream_tokens(
        self,
        prompt_ids: List[int],
        max_new: int,
        stop_ids: List[int],
        mode: Optional[str] = None,
        timeout_s: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
        sampling: Optional[Dict[str, Any]] = None,
    ) -> Iterable[Tuple[str, Any]]:
        stops_csv = ",".join(str(x) for x in stop_ids) if stop_ids else "-"
        prompt_csv = ",".join(str(x) for x in prompt_ids)
        deadline = time.monotonic() + (timeout_s if timeout_s is not None else self.request_timeout_s)
        if self.batch_mode:
            rid = uuid.uuid4().hex[:12]
            q: "queue.Queue[Tuple[str, Any]]" = queue.Queue(maxsize=self.max_queue_size)
            with self._q_lock:
                if len(self._queues) >= self.max_inflight:
                    raise RuntimeError(f"Server overloaded: {self.max_inflight} inflight requests")
                self._queues[rid] = q
            req_line = f"ADD {rid} {max_new} {stops_csv} {prompt_csv}\n"
            try:
                with self.lock:
                    if self.proc is None or self.proc.poll() is not None:
                        self.start()
                    assert self.proc is not None and self.proc.stdin is not None
                    self.proc.stdin.write(req_line)
                    self.proc.stdin.flush()
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError(f"Request {rid} exceeded deadline")
                    try:
                        ev, payload = q.get(timeout=min(0.25, rem))
                    except queue.Empty:
                        continue
                    if ev == "err":
                        raise ValueError(str(payload))
                    yield (ev, payload)
                    if ev == "done":
                        return
            finally:
                with self._q_lock:
                    self._queues.pop(rid, None)

        use_mode = mode or self.default_mode
        sp_suffix = ""
        if sampling:
            kv_parts: List[str] = []
            temp = float(sampling.get("temperature", 0.0) or 0.0)
            top_p = float(sampling.get("top_p", 1.0) if sampling.get("top_p") is not None else 1.0)
            top_k = int(sampling.get("top_k", 0) or 0)
            min_p = float(sampling.get("min_p", 0.0) or 0.0)
            raw_think_temp = sampling.get("think_temperature")
            think_temp = float(raw_think_temp) if raw_think_temp is not None else None
            starts_in_think = bool(sampling.get("starts_in_think", False))
            pres = float(sampling.get("presence_penalty", 0.0) or 0.0)
            freq = float(sampling.get("frequency_penalty", 0.0) or 0.0)
            rep = float(sampling.get("repetition_penalty", 1.0) if sampling.get("repetition_penalty") is not None else 1.0)
            seed = sampling.get("seed")
            cmd0 = Path(self.cmd[0]).name.lower() if self.cmd else ""
            supports_think_temp = ("qwen4_fast" not in cmd0 or "qwen4_fast_iq" in cmd0)
            has_nonzero_temp = temp > 0.0 or (
                supports_think_temp and think_temp is not None and think_temp > 0.0
            )
            if has_nonzero_temp:
                kv_parts.append(f"temp={temp:g}")
                if 0.0 < top_p < 1.0:
                    kv_parts.append(f"top_p={top_p:g}")
                if top_k > 0:
                    kv_parts.append(f"top_k={top_k}")
                if min_p > 0.0:
                    kv_parts.append(f"min_p={min_p:g}")
            if supports_think_temp and think_temp is not None:
                kv_parts.append(f"think_temp={think_temp:g}")
                if starts_in_think:
                    kv_parts.append("in_think=1")
            if pres != 0.0:
                kv_parts.append(f"pres={pres:g}")
            if freq != 0.0:
                kv_parts.append(f"freq={freq:g}")
            if rep != 1.0 and rep > 0.0:
                kv_parts.append(f"rep={rep:g}")
            if seed is not None:
                try:
                    kv_parts.append(f"seed={int(seed) & 0xFFFFFFFFFFFFFFFF}")
                except Exception:
                    pass
            if kv_parts:
                sp_suffix = " " + " ".join(kv_parts)
        req_line = f"GEN {use_mode} {max_new} {stops_csv} {prompt_csv}{sp_suffix}\n"
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self.start()
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
            try:
                self.proc.stdin.write(req_line)
                self.proc.stdin.flush()
            except BrokenPipeError:
                self.start()
                assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
                self.proc.stdin.write(req_line)
                self.proc.stdin.flush()

            stdout_fd = self.proc.stdout.fileno()
            turn_finished = False
            try:
                while True:
                    try:
                        line = self._read_line_fd(stdout_fd, deadline, cancel_event)
                    except TimeoutError:
                        turn_finished = True
                        self.stop()
                        raise TimeoutError("Single-user generation exceeded deadline; worker restarted")
                    if line is None:
                        # Cooperative CANCEL keeps warm engine + prefix KV cache intact!
                        cancelled_clean = False
                        if self.proc is not None and self.proc.poll() is None and self.proc.stdin is not None:
                            try:
                                self.proc.stdin.write("CANCEL\n")
                                self.proc.stdin.flush()
                                c_deadline = time.monotonic() + 2.0
                                while True:
                                    cline = self._read_line_fd(stdout_fd, c_deadline, None)
                                    if not cline:
                                        break
                                    cs = cline.strip()
                                    if cs.startswith("DONE ") or cs.startswith("ERR "):
                                        cancelled_clean = True
                                        break
                            except Exception:
                                cancelled_clean = False
                        turn_finished = True
                        if not cancelled_clean:
                            self.stop()
                        return
                    if line == "":
                        turn_finished = True
                        rc = self.proc.wait()
                        self.proc = None
                        raise RuntimeError(f"Engine process crashed mid-generation (rc={rc})")
                    s = line.strip()
                    if not s:
                        continue
                    if s.startswith("T "):
                        ids = [int(x) for x in s[2:].split(",") if x]
                        yield ("tokens", ids)
                    elif s.startswith("DONE "):
                        turn_finished = True
                        parts = s.split()
                        stats: Dict[str, Any] = {
                            "completion_tokens": int(parts[1]) if len(parts) > 1 and "=" not in parts[1] else 0,
                            "prefill_tps": float(parts[2]) if len(parts) > 2 and "=" not in parts[2] else 0.0,
                            "decode_tps": float(parts[3]) if len(parts) > 3 and "=" not in parts[3] else 0.0,
                            "avg_accept": float(parts[4]) if len(parts) > 4 and "=" not in parts[4] else 1.0,
                        }
                        stats.update(_parse_done_kv_extras(parts, 1))
                        yield ("done", stats)
                        return
                    elif s.startswith("ERR "):
                        turn_finished = True
                        raise ValueError(s[4:])
            finally:
                # If caller exited early (e.g. client disconnect / GeneratorExit), drain remaining
                # engine output up to DONE/ERR before releasing self.lock so --serve-stdin stays synced.
                if not turn_finished and self.proc is not None and self.proc.poll() is None:
                    if self.proc.stdin is not None:
                        try:
                            self.proc.stdin.write("CANCEL\n")
                            self.proc.stdin.flush()
                        except Exception:
                            pass
                    drain_deadline = min(deadline, time.monotonic() + 2.0)
                    if True:
                        try:
                            while True:
                                dline = self._read_line_fd(stdout_fd, drain_deadline, None)
                                if not dline:
                                    self.stop()
                                    break
                                ds = dline.strip()
                                if ds.startswith("DONE ") or ds.startswith("ERR "):
                                    break
                        except Exception:
                            self.stop()


QWEN4_THINKING_SAMPLING: Dict[str, Any] = dict(_model_registry.QWEN4_THINKING_SAMPLING)
QWEN4_NON_THINKING_SAMPLING: Dict[str, Any] = dict(_model_registry.QWEN4_NON_THINKING_SAMPLING)
GEMMA4_DEFAULT_SAMPLING: Dict[str, Any] = dict(_model_registry.GEMMA4_DEFAULT_SAMPLING)
GREEDY_SAMPLING: Dict[str, Any] = dict(_model_registry.GREEDY_SAMPLING)
EFFORT_ALIASES: Dict[str, str] = {
    "off": "off",
    "none": "off",
    "disabled": "off",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}


CONTEXT_SAFETY_MARGIN = 16


class ServerOverloadedError(RuntimeError):
    """Raised when the bounded request queue is saturated (HTTP 429)."""


class ServiceUnavailableError(RuntimeError):
    """Raised when the server or engine is shutting down or unavailable (HTTP 503)."""


class _StopStringFilter:
    """Per-request streaming stop-sequence filter holding back at most (max_stop_len - 1) chars."""

    def __init__(self, stop_strings: List[str]):
        self.stops = [s for s in stop_strings if s]
        self.max_hold = max((len(s) for s in self.stops), default=0) - 1
        self.buf = ""
        self.triggered = False

    def push(self, piece: str) -> str:
        if self.triggered or not piece:
            return ""
        if not self.stops:
            return piece
        self.buf += piece
        cut_at: Optional[int] = None
        for ss in self.stops:
            pos = self.buf.find(ss)
            if pos != -1 and (cut_at is None or pos < cut_at):
                cut_at = pos
        if cut_at is not None:
            out = self.buf[:cut_at]
            self.buf = ""
            self.triggered = True
            return out
        if self.max_hold <= 0:
            out = self.buf
            self.buf = ""
            return out
        if len(self.buf) > self.max_hold:
            emit_len = len(self.buf) - self.max_hold
            out = self.buf[:emit_len]
            self.buf = self.buf[emit_len:]
            return out
        return ""

    def flush(self) -> str:
        if self.triggered or not self.buf:
            self.buf = ""
            return ""
        out = self.buf
        self.buf = ""
        return out


class ZakoHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _extract_max_seq_from_cmd(cmd: List[str]) -> Optional[int]:
    for i, tok in enumerate(cmd):
        if tok == "--max-seq" and i + 1 < len(cmd):
            try:
                val = int(cmd[i + 1])
                if val > 0:
                    return val
            except ValueError:
                pass
    return None


_WEIGHT_CMD_FLAGS = frozenset({
    "--model",
    "--model-dir",
    "--ple-gguf",
    "--dflash",
    "--assistant",
    "--lamq-experts",
    "--lamq-meta",
    "--expert-profile",
})
_WEIGHT_FILE_SUFFIXES = frozenset({
    ".q4iq",
    ".gguf",
    ".q4b",
    ".g4fp4",
    ".safetensors",
    ".bin",
})


def _extract_weight_paths_from_cmd(cmd: Sequence[str]) -> List[str]:
    """Extract weight/drafter file or directory paths referenced by an engine command."""
    paths: List[str] = []
    seen: set[str] = set()
    items = list(cmd or ())
    for idx, tok in enumerate(items):
        if tok in _WEIGHT_CMD_FLAGS and idx + 1 < len(items):
            val = items[idx + 1]
            if val and val not in seen:
                seen.add(val)
                paths.append(val)
    return paths


def evict_page_cache(paths: Iterable[Union[str, Path]]) -> int:
    """Drop OS page cache for weight files via posix_fadvise(POSIX_FADV_DONTNEED).

    Safe no-op on platforms without os.posix_fadvise or for missing/unreadable paths.
    Returns the number of files advised.
    """
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None:
        return 0

    targets: List[Path] = []
    seen: set[str] = set()

    def _add_file(p: Path) -> None:
        try:
            if not p.is_file():
                return
            key = str(p.resolve())
        except OSError:
            return
        if key not in seen:
            seen.add(key)
            targets.append(p)

    for raw in paths or ():
        if not raw:
            continue
        p = Path(raw)
        try:
            if p.is_file():
                _add_file(p)
            elif p.is_dir():
                for child in sorted(p.iterdir()):
                    if child.is_file() and child.suffix.lower() in _WEIGHT_FILE_SUFFIXES:
                        _add_file(child)
        except OSError:
            continue

    advised = 0
    for target in targets:
        fd: Optional[int] = None
        try:
            fd = os.open(str(target), os.O_RDONLY)
            fadvise(fd, 0, 0, dontneed)
            advised += 1
        except OSError:
            pass
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
    return advised


class ServerContext:
    def __init__(
        self,
        worker: EngineWorker,
        tokenizer: Any,
        model_id: str,
        default_reasoning_effort: str,
        default_max_tokens: int,
        backend_desc: str,
        default_sampling: Optional[Dict[str, Any]] = None,
        sampling_preset: str = "qwen4",
        max_queue: int = 16,
        max_seq: Optional[int] = None,
        context_safety_margin: int = CONTEXT_SAFETY_MARGIN,
        model_aliases: Optional[List[str]] = None,
        resolved_track: Optional[str] = None,
        resolved_family: Optional[str] = None,
        resolved_weight_format: Optional[str] = None,
        idle_timeout_sec: float = 0.0,
        lazy_load: bool = False,
        pin: bool = False,
        evict_paths: Optional[List[str]] = None,
    ):
        self.worker = worker
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.model_aliases: List[str] = list(model_aliases or [])
        self.resolved_track = resolved_track
        self.resolved_family = resolved_family
        self.resolved_weight_format = resolved_weight_format
        self.default_reasoning_effort = default_reasoning_effort
        self.default_max_tokens = default_max_tokens
        self.backend_desc = backend_desc
        self.sampling_preset = sampling_preset
        self.default_sampling: Dict[str, Any] = {
            k: v for k, v in (default_sampling or {}).items() if v is not None
        }
        self.max_queue = max(0, int(max_queue))
        self.max_concurrent = (
            max(1, int(getattr(worker, "max_inflight", 1)))
            if getattr(worker, "batch_mode", False)
            else 1
        )
        self.max_seq = int(max_seq) if max_seq is not None and int(max_seq) > 0 else None
        self.context_safety_margin = max(0, int(context_safety_margin))
        self.pin = bool(pin)
        self.idle_timeout_sec = max(0.0, float(idle_timeout_sec or 0.0))
        self.lazy_load = False if self.pin else bool(lazy_load)
        self.evict_paths: List[str] = (
            list(evict_paths)
            if evict_paths is not None
            else _extract_weight_paths_from_cmd(getattr(worker, "cmd", ()))
        )
        self.page_cache_evictions: int = 0

        # Lock ordering invariant: whenever both locks are needed, ALWAYS acquire
        # _lifecycle_lock before _req_lock (never _req_lock -> _lifecycle_lock).
        self._req_lock = threading.Lock()
        self._req_cond = threading.Condition(self._req_lock)
        self._active_requests = 0
        self._queued_requests = 0
        self._requests_total = 0
        self._requests_cancelled = 0
        self._shutting_down = False

        # Dynamic allocation / scale-to-zero lifecycle state
        self._lifecycle_lock = threading.Lock()
        self._lifecycle_cond = threading.Condition(self._lifecycle_lock)
        initially_ready = worker.is_ready() if hasattr(worker, "is_ready") else True
        self.engine_state: str = "loaded" if initially_ready else "unloaded"
        self._unloading: bool = False
        self._intentionally_unloaded: bool = self.lazy_load and not initially_ready
        self.last_activity_monotonic: float = time.monotonic()
        self.load_count: int = 1 if initially_ready else 0
        self.unload_count: int = 0
        self._watchdog_stop_ev = threading.Event()
        self._watchdog_thread: Optional[threading.Thread] = None

        # Multi-session prompt prefix-cache telemetry & LRU tracker
        _pc_enabled = (os.environ.get("ZAKO_PREFIX_CACHE") or "1").strip().lower() not in ("0", "false", "no", "off")
        _pc_sessions_raw = (os.environ.get("ZAKO_PREFIX_CACHE_SESSIONS") or "8").strip()
        try:
            _pc_sessions = max(0, int(_pc_sessions_raw))
        except ValueError:
            _pc_sessions = 8
        self.prefix_cache = PrefixCacheTracker(
            max_entries=_pc_sessions,
            min_prefix_tokens=1,
            enabled=_pc_enabled,
        )

        # Resolve special token IDs dynamically from tokenizer (Qwen4 or Gemma 4)
        def tok_id(tok_str: str, fallback: int) -> int:
            v = tokenizer.convert_tokens_to_ids(tok_str)
            return int(v) if isinstance(v, int) and v >= 0 else fallback

        self._is_gemma4 = (
            resolved_family == _model_registry.FAMILY_GEMMA4
            or (tok_id("<turn|>", -1) >= 0 and tok_id("<|im_end|>", -1) < 0)
        )
        if self._is_gemma4:
            self.id_im_end = tok_id("<turn|>", 106)
            self.id_eos = tok_id("<eos>", 1)
            self.id_think_start = tok_id("<|channel>", 100)
            self.id_think_end = tok_id("<channel|>", 101)
            self.id_tc_start = tok_id("<|tool_call>", 48)
            self.id_tc_end = tok_id("<tool_call|>", 49)
        else:
            self.id_im_end = tok_id("<|im_end|>", STOP_TOKEN_IM_END)
            self.id_eos = tok_id("<|endoftext|>", STOP_TOKEN_EOS)
            self.id_think_start = tok_id("<think>", TOK_THINK_START)
            self.id_think_end = tok_id("</think>", TOK_THINK_END)
            self.id_tc_start = tok_id("<tool_call>", TOK_TOOL_CALL_START)
            self.id_tc_end = tok_id("</tool_call>", TOK_TOOL_CALL_END)
        self.stop_ids = sorted({self.id_im_end, self.id_eos})

        if self.idle_timeout_sec > 0.0 and not self.pin:
            self._watchdog_thread = threading.Thread(
                target=self._idle_watchdog_loop,
                name=f"zako-idle-watchdog-{self.model_id}",
                daemon=True,
            )
            self._watchdog_thread.start()

    @property
    def active_requests(self) -> int:
        with self._req_lock:
            return self._active_requests

    def ensure_engine_loaded(self) -> None:
        """Single-flight cold-start: spawns engine subprocess if unloaded, or waits if loading."""
        with self._lifecycle_cond:
            while self.engine_state == "loading" or self._unloading:
                if self._shutting_down:
                    raise ServiceUnavailableError("Server is shutting down")
                self._lifecycle_cond.wait(timeout=0.5)
            if self._shutting_down:
                raise ServiceUnavailableError("Server is shutting down")
            worker_ready = self.worker.is_ready() if hasattr(self.worker, "is_ready") else True
            if self.engine_state == "loaded" and worker_ready:
                self.last_activity_monotonic = time.monotonic()
                return
            self.engine_state = "loading"
            self._intentionally_unloaded = False

        try:
            self.worker.start()
        except Exception:
            with self._lifecycle_cond:
                self.engine_state = "unloaded"
                self._lifecycle_cond.notify_all()
            raise

        with self._lifecycle_cond:
            self.engine_state = "loaded"
            self.load_count += 1
            self.last_activity_monotonic = time.monotonic()
            self._lifecycle_cond.notify_all()

    def unload_engine(self, reason: str = "manual", force: bool = False) -> Tuple[bool, str]:
        """Cleanly unload engine subprocess if idle. Returns (ok, status_or_reason)."""
        with self._lifecycle_cond:
            if self.pin and not force and reason != "shutdown":
                return False, f"Model '{self.model_id}' is pinned warm"
            if self.engine_state == "loading":
                return False, "Engine is currently loading"
            if self._unloading:
                return False, "Engine is currently unloading"
            with self._req_lock:
                busy = (self._active_requests > 0 or self._queued_requests > 0)
            if busy:
                return False, "Engine has active requests"
            worker_ready = self.worker.is_ready() if hasattr(self.worker, "is_ready") else False
            if self.engine_state == "unloaded" and not worker_ready:
                self._intentionally_unloaded = True
                return True, "already_unloaded"
            self._unloading = True

        evicted = 0
        try:
            print(f"[serve] Unloading engine '{self.model_id}' (reason={reason})...", flush=True)
            self.worker.stop()
            self.prefix_cache.invalidate()
            if self.evict_paths:
                evicted = evict_page_cache(self.evict_paths)
        finally:
            with self._lifecycle_cond:
                self._unloading = False
                self.engine_state = "unloaded"
                self.unload_count += 1
                self.page_cache_evictions += evicted
                self._intentionally_unloaded = True
                self._lifecycle_cond.notify_all()
        return True, "unloaded"

    def _idle_watchdog_loop(self) -> None:
        poll_interval = min(1.0, max(0.05, self.idle_timeout_sec / 4.0))
        while not self._watchdog_stop_ev.wait(timeout=poll_interval):
            should_unload = False
            with self._lifecycle_cond:
                if self._shutting_down or self.pin:
                    return
                if self.engine_state == "loaded" and not self._unloading:
                    with self._req_lock:
                        busy = (self._active_requests > 0 or self._queued_requests > 0)
                    if not busy:
                        idle_for = time.monotonic() - self.last_activity_monotonic
                        if idle_for >= self.idle_timeout_sec:
                            self._unloading = True
                            should_unload = True
            if should_unload:
                evicted = 0
                try:
                    print(
                        f"[serve] Idle timeout ({self.idle_timeout_sec:.2f}s) reached for '{self.model_id}'; unloading engine...",
                        flush=True,
                    )
                    self.worker.stop()
                    self.prefix_cache.invalidate()
                    if self.evict_paths:
                        evicted = evict_page_cache(self.evict_paths)
                finally:
                    with self._lifecycle_cond:
                        self._unloading = False
                        self.engine_state = "unloaded"
                        self.unload_count += 1
                        self.page_cache_evictions += evicted
                        self._intentionally_unloaded = True
                        self._lifecycle_cond.notify_all()

    def acquire_slot(self, timeout_s: Optional[float] = None) -> None:
        with self._req_cond:
            if self._shutting_down:
                raise ServiceUnavailableError("Server is shutting down")
            if self._active_requests < self.max_concurrent:
                self._active_requests += 1
                self._requests_total += 1
            else:
                if self._queued_requests >= self.max_queue:
                    raise ServerOverloadedError(
                        f"Server overloaded: {self._active_requests} active, "
                        f"{self._queued_requests}/{self.max_queue} queued requests"
                    )
                self._queued_requests += 1
                try:
                    deadline = (time.monotonic() + timeout_s) if timeout_s is not None else None
                    while self._active_requests >= self.max_concurrent:
                        if self._shutting_down:
                            raise ServiceUnavailableError("Server is shutting down")
                        if deadline is not None:
                            rem = deadline - time.monotonic()
                            if rem <= 0:
                                raise ServerOverloadedError("Request timed out waiting in queue")
                            self._req_cond.wait(timeout=rem)
                        else:
                            self._req_cond.wait(timeout=0.5)
                    self._active_requests += 1
                    self._requests_total += 1
                finally:
                    self._queued_requests -= 1

        try:
            self.ensure_engine_loaded()
        except Exception:
            with self._req_cond:
                if self._active_requests > 0:
                    self._active_requests -= 1
                self._req_cond.notify()
            raise

    def release_slot(self) -> None:
        with self._lifecycle_lock:
            self.last_activity_monotonic = time.monotonic()
        with self._req_cond:
            if self._active_requests > 0:
                self._active_requests -= 1
            self._req_cond.notify()

    def begin_shutdown(self) -> None:
        self._watchdog_stop_ev.set()
        with self._lifecycle_cond:
            self._shutting_down = True
            self._lifecycle_cond.notify_all()
        with self._req_cond:
            self._shutting_down = True
            self._req_cond.notify_all()
        wt = self._watchdog_thread
        if wt is not None and wt.is_alive() and wt is not threading.current_thread():
            wt.join(timeout=2.0)

    def record_cancelled(self) -> None:
        with self._req_lock:
            self._requests_cancelled += 1

    def queue_stats(self) -> Dict[str, int]:
        with self._req_lock:
            return {
                "active_requests": self._active_requests,
                "queued_requests": self._queued_requests,
                "requests_active": self._active_requests,
                "queue_depth": self._queued_requests,
                "requests_total": self._requests_total,
                "requests_cancelled": self._requests_cancelled,
                "max_concurrent": self.max_concurrent,
                "max_queue": self.max_queue,
            }

    def lifecycle_snapshot(self) -> Dict[str, Any]:
        with self._lifecycle_lock:
            state = self.engine_state
            load_count = self.load_count
            unload_count = self.unload_count
            last_act = self.last_activity_monotonic
            intentionally_unloaded = self._intentionally_unloaded
        qstats = self.queue_stats()
        worker_ready = self.worker.is_ready() if hasattr(self.worker, "is_ready") else True
        effective_state = state
        if state == "loaded" and not worker_ready:
            effective_state = "unloaded"
        idle_seconds = 0.0 if qstats["active_requests"] > 0 else round(max(0.0, time.monotonic() - last_act), 3)
        return {
            "engine_state": effective_state,
            "engine_loaded": effective_state == "loaded" and bool(worker_ready),
            "pin": self.pin,
            "idle_timeout_sec": self.idle_timeout_sec,
            "lazy_load": self.lazy_load,
            "idle_seconds": idle_seconds,
            "load_count": load_count,
            "unload_count": unload_count,
            "page_cache_evictions": self.page_cache_evictions,
            "active_requests": qstats["active_requests"],
            "_worker_ready": bool(worker_ready),
            "_intentionally_unloaded": intentionally_unloaded,
            "_qstats": qstats,
        }

    def health_snapshot(self) -> Tuple[int, Dict[str, Any]]:
        lc = self.lifecycle_snapshot()
        worker_ready = lc["_worker_ready"]
        intentionally_unloaded = lc["_intentionally_unloaded"]
        qstats = lc["_qstats"]
        engine_state = lc["engine_state"]
        engine_loaded = lc["engine_loaded"]
        dynamic_mode = self.lazy_load or self.idle_timeout_sec > 0.0 or intentionally_unloaded

        if self._shutting_down:
            ready = False
            backend_status = "shutting_down"
        elif engine_state == "loading":
            ready = True
            backend_status = "loading"
        elif worker_ready:
            ready = True
            backend_status = (
                self.worker.backend_status()
                if hasattr(self.worker, "backend_status")
                else "ready"
            )
        elif dynamic_mode:
            ready = True
            backend_status = "unloaded"
        else:
            ready = False
            backend_status = (
                self.worker.backend_status()
                if hasattr(self.worker, "backend_status")
                else "stopped"
            )

        payload: Dict[str, Any] = {
            "status": "ok" if ready else "unavailable",
            "ready": ready,
            "engine_loaded": engine_loaded,
            "engine_state": engine_state,
            "pin": self.pin,
            "idle_timeout_sec": self.idle_timeout_sec,
            "lazy_load": self.lazy_load,
            "idle_seconds": lc["idle_seconds"],
            "load_count": lc["load_count"],
            "unload_count": lc["unload_count"],
            "page_cache_evictions": lc["page_cache_evictions"],
            "model": self.model_id,
            "backend": self.backend_desc,
            "backend_status": backend_status,
            "rss_mib": _current_rss_mib(),
            "engine_restarts": int(getattr(self.worker, "restarts", 0)),
            "prefix_cache": self.prefix_cache.snapshot(),
            **qstats,
            "max_seq": self.max_seq,
        }
        return (200 if ready else 503), payload

    def record_prefix_cache(self, prompt_ids: List[int], stats: Dict[str, Any]) -> int:
        engine_cached = stats.get("cached_tokens") if isinstance(stats, dict) else None
        restarts = int(getattr(self.worker, "restarts", 0))
        return self.prefix_cache.observe(
            prompt_ids,
            engine_cached_tokens=engine_cached,
            worker_restarts=restarts,
        )

    def validate_prompt_bounds(self, prompt_len: int, max_tokens: int) -> int:
        if prompt_len <= 0:
            raise ValueError("Prompt encoded to zero tokens")
        if self.max_seq is None:
            return max_tokens
        margin = self.context_safety_margin if self.max_seq > self.context_safety_margin else 0
        prompt_limit = self.max_seq - margin
        if prompt_len >= prompt_limit:
            raise ValueError(
                f"Prompt length ({prompt_len} tokens) exceeds maximum context length "
                f"({prompt_limit} usable of max_seq={self.max_seq})"
            )
        avail = max(1, prompt_limit - prompt_len)
        return min(max_tokens, avail)

    @staticmethod
    def _parse_float(val: Any, name: str) -> float:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"`{name}` must be a number")
        f = float(val)
        if f != f or f in (float("inf"), float("-inf")):
            raise ValueError(f"`{name}` must be finite")
        return f

    @staticmethod
    def _parse_int(val: Any, name: str) -> int:
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"`{name}` must be an integer")
        return int(val)

    def resolve_sampling(self, body: Dict[str, Any], is_thinking: bool = True) -> Dict[str, Any]:
        if self.sampling_preset == "qwen4":
            base = dict(QWEN4_THINKING_SAMPLING if is_thinking else QWEN4_NON_THINKING_SAMPLING)
        elif self.sampling_preset == "gemma4":
            base = dict(GEMMA4_DEFAULT_SAMPLING)
        else:
            base = dict(GREEDY_SAMPLING)
        base.update(self.default_sampling)
        has_temp = ("temperature" in body and body["temperature"] is not None)
        temp = self._parse_float(body["temperature"], "temperature") if has_temp else float(base["temperature"])
        if temp < 0.0:
            raise ValueError("`temperature` must be >= 0")
        raw_think_temp = body.get("think_temperature")
        if raw_think_temp is None and "think_temp" in body:
            raw_think_temp = body.get("think_temp")
        if raw_think_temp is None:
            raw_think_temp = base.get("think_temperature")
        think_temp: Optional[float] = None
        if raw_think_temp is not None:
            think_temp = self._parse_float(raw_think_temp, "think_temperature")
            if think_temp < 0.0:
                raise ValueError("`think_temperature` must be >= 0")
            if not is_thinking:
                think_temp = None
        raw_seed = body.get("seed")
        seed = self._parse_int(raw_seed, "seed") if raw_seed is not None else None
        # Explicit temperature=0 with no explicit penalties and no think_temperature preserves exact 0-DIFF greedy contract
        explicit_penalties = any(
            body.get(k) is not None for k in ("presence_penalty", "frequency_penalty", "repetition_penalty")
        )
        if has_temp and temp == 0.0 and not explicit_penalties and think_temp is None:
            return dict(GREEDY_SAMPLING, seed=seed, think_temperature=None, starts_in_think=bool(is_thinking))
        top_p = self._parse_float(body["top_p"], "top_p") if body.get("top_p") is not None else float(base["top_p"])
        if not (0.0 < top_p <= 1.0):
            raise ValueError("`top_p` must be in (0, 1]")
        top_k = self._parse_int(body["top_k"], "top_k") if body.get("top_k") is not None else int(base["top_k"])
        if top_k < 0:
            raise ValueError("`top_k` must be >= 0")
        min_p = self._parse_float(body["min_p"], "min_p") if body.get("min_p") is not None else float(base.get("min_p", 0.0))
        if not (0.0 <= min_p <= 1.0):
            raise ValueError("`min_p` must be in [0, 1]")
        pres = self._parse_float(body["presence_penalty"], "presence_penalty") if body.get("presence_penalty") is not None else float(base["presence_penalty"])
        freq = self._parse_float(body["frequency_penalty"], "frequency_penalty") if body.get("frequency_penalty") is not None else float(base["frequency_penalty"])
        rep = self._parse_float(body["repetition_penalty"], "repetition_penalty") if body.get("repetition_penalty") is not None else float(base["repetition_penalty"])
        if rep <= 0.0:
            raise ValueError("`repetition_penalty` must be > 0")
        return {
            "temperature": temp,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "think_temperature": think_temp,
            "starts_in_think": bool(is_thinking),
            "presence_penalty": pres,
            "frequency_penalty": freq,
            "repetition_penalty": rep,
            "seed": seed,
        }

    def resolve_thinking_config(self, body: Dict[str, Any]) -> Tuple[Optional[str], Optional[bool], Optional[bool]]:
        ctk = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
        reasoning_obj = body.get("reasoning") if isinstance(body.get("reasoning"), dict) else {}
        thinking_obj = body.get("thinking") if isinstance(body.get("thinking"), dict) else {}

        raw_effort = (
            body.get("reasoning_effort")
            or reasoning_obj.get("effort")
            or ctk.get("reasoning_effort")
        )
        effort: Optional[str] = None
        if isinstance(raw_effort, str) and raw_effort.strip():
            effort = EFFORT_ALIASES.get(raw_effort.strip().lower())

        enable_thinking = ctk.get("enable_thinking")
        if enable_thinking is None and "enable_thinking" in body:
            enable_thinking = body.get("enable_thinking")
        if enable_thinking is None and thinking_obj:
            t_type = str(thinking_obj.get("type", "")).strip().lower()
            if t_type == "disabled":
                enable_thinking = False
            elif t_type in ("enabled", "adaptive"):
                enable_thinking = True

        preserve_thinking = ctk.get("preserve_thinking")
        if preserve_thinking is None and "preserve_thinking" in body:
            preserve_thinking = body.get("preserve_thinking")
        return effort, enable_thinking, preserve_thinking

    def encode_chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        body: Dict[str, Any],
    ) -> Tuple[List[int], bool]:
        """Encode OpenAI chat messages using Qwen4's exact Jinja template. Returns (ids, starts_in_think)."""
        norm_msgs = normalize_messages_for_qwen4(messages)
        effort, enable_thinking, preserve_thinking = self.resolve_thinking_config(body)

        kwargs: Dict[str, Any] = {
            "add_generation_prompt": True,
            "tokenize": True,
        }
        if tools:
            kwargs["tools"] = tools
        if isinstance(preserve_thinking, bool):
            kwargs["preserve_thinking"] = preserve_thinking

        if self._is_gemma4:
            if enable_thinking is not None:
                kwargs["enable_thinking"] = bool(enable_thinking)
            elif effort is not None:
                kwargs["enable_thinking"] = effort != "off"
            else:
                kwargs["enable_thinking"] = self.default_reasoning_effort != "off"
            # Gemma 4 emits <|channel>thought\n...<channel|> inside generated output.
            starts_in_think = False
        elif enable_thinking is False or effort == "off":
            kwargs["enable_thinking"] = False
            starts_in_think = False
        elif effort in ("xhigh", "high", "low"):
            kwargs["reasoning_effort"] = effort
            starts_in_think = True
        elif enable_thinking is True:
            kwargs["enable_thinking"] = True
            if self.default_reasoning_effort in ("xhigh", "high", "low"):
                kwargs["reasoning_effort"] = self.default_reasoning_effort
            starts_in_think = True
        else:
            if self.default_reasoning_effort == "off":
                kwargs["enable_thinking"] = False
                starts_in_think = False
            else:
                kwargs["reasoning_effort"] = self.default_reasoning_effort
                starts_in_think = True

        encoded = self.tokenizer.apply_chat_template(norm_msgs, **kwargs)
        # Newer transformers may return BatchEncoding or dict with 'input_ids'
        if hasattr(encoded, "get") and "input_ids" in encoded:
            ids = list(encoded["input_ids"])
        elif isinstance(encoded, dict) and "input_ids" in encoded:
            ids = list(encoded["input_ids"])
        else:
            ids = list(encoded)
        return [int(x) for x in ids], starts_in_think


def _normalize_model_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (name or "").strip().lower()).strip("-")


class MultiModelRouter:
    """Multi-worker pool router dispatching OpenAI requests to per-model ServerContext instances."""

    def __init__(
        self,
        contexts: Sequence[ServerContext],
        default_model_id: Optional[str] = None,
    ) -> None:
        if not contexts:
            raise ValueError("MultiModelRouter requires at least one ServerContext")
        self.contexts: "OrderedDict[str, ServerContext]" = OrderedDict()
        self._alias_map: Dict[str, ServerContext] = {}
        for c in contexts:
            if c.model_id in self.contexts:
                raise ValueError(f"Duplicate model_id in pool: '{c.model_id}'")
            self.contexts[c.model_id] = c
            self._register_aliases(c)

        if default_model_id:
            self.default_model_id = self.resolve(default_model_id).model_id
        else:
            self.default_model_id = next(iter(self.contexts.keys()))
        self._shutting_down = False

    def _register_aliases(self, c: ServerContext) -> None:
        keys = [c.model_id] + list(c.model_aliases or [])
        for raw in keys:
            if not raw:
                continue
            low = raw.strip().lower()
            norm = _normalize_model_key(raw)
            if low and low not in self._alias_map:
                self._alias_map[low] = c
            if norm and norm not in self._alias_map:
                self._alias_map[norm] = c

    @property
    def default_context(self) -> ServerContext:
        return self.contexts[self.default_model_id]

    @property
    def model_id(self) -> str:
        return self.default_model_id

    def resolve(self, model_name: Optional[str] = None) -> ServerContext:
        if not model_name or not str(model_name).strip():
            return self.contexts[self.default_model_id]
        raw = str(model_name).strip()
        if raw in self.contexts:
            return self.contexts[raw]
        low = raw.lower()
        if low in self._alias_map:
            return self._alias_map[low]
        norm = _normalize_model_key(raw)
        if norm in self._alias_map:
            return self._alias_map[norm]
        avail = ", ".join(self.contexts.keys())
        raise KeyError(f"Unknown model '{raw}'. Available models: {avail}")

    def list_models(self) -> List[Dict[str, Any]]:
        now = int(time.time())
        entries: List[Dict[str, Any]] = []
        for c in self.contexts.values():
            lc = c.lifecycle_snapshot()
            entry: Dict[str, Any] = {
                "id": c.model_id,
                "object": "model",
                "created": now,
                "owned_by": "zako",
                "pin": c.pin,
                "lazy_load": c.lazy_load,
                "idle_timeout_sec": c.idle_timeout_sec,
                "engine_state": lc["engine_state"],
                "engine_loaded": lc["engine_loaded"],
                "context_window": c.max_seq,
                "max_output_tokens": min(32768, c.default_max_tokens),
            }
            if c.model_aliases:
                entry["aliases"] = list(c.model_aliases)
            if c.resolved_track:
                entry["track"] = c.resolved_track
            if c.resolved_family:
                entry["family"] = c.resolved_family
            if c.resolved_weight_format:
                entry["weight_format"] = c.resolved_weight_format
            entries.append(entry)
        return entries

    def health_snapshot(self) -> Tuple[int, Dict[str, Any]]:
        per_model: Dict[str, Dict[str, Any]] = {}
        all_ready = not self._shutting_down
        total_active = 0
        total_queued = 0
        total_requests = 0
        total_cancelled = 0
        for mid, c in self.contexts.items():
            code, snap = c.health_snapshot()
            per_model[mid] = snap
            if code != 200:
                all_ready = False
            total_active += int(snap.get("active_requests", 0))
            total_queued += int(snap.get("queued_requests", 0))
            total_requests += int(snap.get("requests_total", 0))
            total_cancelled += int(snap.get("requests_cancelled", 0))

        payload: Dict[str, Any] = {
            "status": "ok" if all_ready else "unavailable",
            "ready": all_ready,
            "mode": "multi-model",
            "model": self.default_model_id,
            "default_model": self.default_model_id,
            "models": per_model,
            "active_requests": total_active,
            "queued_requests": total_queued,
            "requests_active": total_active,
            "queue_depth": total_queued,
            "requests_total": total_requests,
            "requests_cancelled": total_cancelled,
            "rss_mib": _current_rss_mib(),
        }
        return (200 if all_ready else 503), payload

    def begin_shutdown(self) -> None:
        self._shutting_down = True
        for c in self.contexts.values():
            c.begin_shutdown()

    def stop_all(self, evict: bool = False) -> None:
        for c in self.contexts.values():
            c.worker.stop()
            if evict and c.evict_paths:
                evict_page_cache(c.evict_paths)


def build_pool_from_config(
    pool_entries: Sequence[Dict[str, Any]],
    *,
    repo_root: Path,
    models_dir: Path,
    default_model_id: Optional[str] = None,
    default_max_queue: int = 16,
    default_max_tokens: int = DEFAULT_MAX_TOKENS,
    default_gpu_profile: Optional[str] = None,
) -> MultiModelRouter:
    """Build a MultiModelRouter from a list of per-model configuration dicts."""
    contexts: List[ServerContext] = []
    for idx, cfg in enumerate(pool_entries):
        if not isinstance(cfg, dict):
            raise ValueError(f"Pool entry #{idx} must be a JSON object")
        pin = bool(cfg.get("pin", False))
        lazy_load = False if pin else bool(cfg.get("lazy_load", False))
        idle_timeout_sec = max(0.0, float(cfg.get("idle_timeout_sec", 0.0) or 0.0))
        track = str(cfg.get("track") or "auto")
        mode = str(cfg.get("mode") or "hybrid")
        kv = str(cfg.get("kv") or "int8")
        max_slots = int(cfg.get("max_slots") or 1)
        max_queue = int(cfg.get("max_queue", default_max_queue))
        max_tokens = int(cfg.get("max_tokens", default_max_tokens))
        max_seq = int(cfg["max_seq"]) if cfg.get("max_seq") is not None else None
        model_arg = cfg.get("model")
        dflash_arg = cfg.get("dflash")
        engine_arg = cfg.get("engine") or cfg.get("engine_bin")
        engine_cmd_arg = cfg.get("engine_cmd")

        resolved_spec: Optional[_model_registry.ModelSpec] = None
        resolved_track: Optional[str] = track if track != "auto" else None
        if not engine_cmd_arg and not (engine_arg and model_arg):
            resolved_spec, resolved_track, _prof, _df = resolve_model_selection(
                models_dir=models_dir,
                model_arg=model_arg,
                track=track,
                gpu_profile=default_gpu_profile,
                explicit_dflash=dflash_arg,
            )

        if engine_cmd_arg:
            cmd = shlex.split(engine_cmd_arg) if isinstance(engine_cmd_arg, str) else list(engine_cmd_arg)
            backend_desc = f"custom ({cmd[0]})"
        elif engine_arg and model_arg:
            is_gemma4_engine = (
                Path(str(engine_arg)).name == "zako-gemma4"
                or track == "gemma4"
                or str(cfg.get("family") or "").startswith("gemma4")
            )
            cmd = [str(engine_arg), "--model", str(model_arg)]
            if is_gemma4_engine:
                gemma_assistant = _resolve_gemma4_assistant_path(cfg.get("assistant") or dflash_arg)
                gemma_kv = _normalize_gemma4_kv(kv)
                if gemma_assistant:
                    cmd += ["--assistant", gemma_assistant]
                if max_seq:
                    cmd += ["--max-seq", str(max_seq)]
                cmd += ["--kv", gemma_kv, "--serve-stdin"]
                backend_desc = f"{Path(str(engine_arg)).name} (kv={gemma_kv})"
            else:
                if cfg.get("ple_gguf"):
                    cmd += ["--ple-gguf", str(cfg["ple_gguf"])]
                if dflash_arg:
                    cmd += ["--dflash", str(dflash_arg)]
                if cfg.get("expert_profile"):
                    cmd += ["--expert-profile", str(cfg["expert_profile"])]
                if cfg.get("lamq_experts"):
                    cmd += ["--lamq-experts", str(cfg["lamq_experts"])]
                if cfg.get("lamq_meta"):
                    cmd += ["--lamq-meta", str(cfg["lamq_meta"])]
                if cfg.get("lamq_experts") and cfg.get("router_mode"):
                    cmd += ["--router-mode", str(cfg["router_mode"])]
                if max_seq:
                    cmd += ["--max-seq", str(max_seq)]
                if kv:
                    cmd += ["--kv", kv]
                if max_slots > 1:
                    cmd += ["--serve-batch", "--max-slots", str(max_slots)]
                    backend_desc = f"{Path(str(engine_arg)).name} (batch x{max_slots}, kv={kv})"
                else:
                    cmd += ["--serve-stdin"]
                    backend_desc = f"{Path(str(engine_arg)).name} (kv={kv})"
        else:
            cmd, backend_desc = build_default_engine_cmd(
                repo_root=repo_root,
                models_dir=models_dir,
                track=track,
                prec_flag="--fp4" if cfg.get("fp4") else "--fp6",
                max_seq=max_seq,
                kv_mode=kv,
                expert_profile=cfg.get("expert_profile"),
                spec_mode=mode,
                dflash_path=dflash_arg,
                vram_target_mib=float(cfg.get("vram_target_mib", 12350.0)),
                model_dir_override=cfg.get("model_dir"),
                model=model_arg,
                ple_gguf=cfg.get("ple_gguf"),
                lamq_experts=cfg.get("lamq_experts"),
                lamq_meta=cfg.get("lamq_meta"),
                router_mode=str(cfg.get("router_mode") or "stock"),
                max_slots=max_slots,
                max_tokens=max_tokens,
            )

        tok_override = cfg.get("tokenizer")
        if tok_override:
            tok_dir = Path(tok_override)
        elif resolved_spec and resolved_spec.tokenizer_dir:
            tok_dir = Path(resolved_spec.tokenizer_dir)
        elif model_arg and Path(str(model_arg)).parent.is_dir() and (Path(str(model_arg)).parent / "tokenizer.json").exists():
            tok_dir = Path(str(model_arg)).parent
        else:
            tok_dir = models_dir / "tokenizer-compat"
        if not tok_dir.exists():
            raise FileNotFoundError(f"Tokenizer directory not found for pool entry #{idx}: {tok_dir}")

        print(f"[serve] Loading tokenizer for '{cfg.get('model_id') or tok_dir.name}' from {tok_dir}...", flush=True)
        tokenizer = load_qwen4_tokenizer(tok_dir)

        resolved_family = cfg.get("family") or (resolved_spec.family if resolved_spec else None)
        resolved_fmt = cfg.get("weight_format") or (resolved_spec.weight_format if resolved_spec else None)
        eff_model_id = str(cfg.get("model_id") or (resolved_spec.model_id if resolved_spec else f"model-{idx}"))
        eff_reasoning = str(
            cfg.get("reasoning_effort")
            or (resolved_spec.recommended_reasoning_effort if resolved_spec else "high")
        )
        eff_sampling_preset = str(
            cfg.get("sampling_preset")
            or ("gemma4" if resolved_family == _model_registry.FAMILY_GEMMA4 else "qwen4")
        )
        eff_max_seq = max_seq or _extract_max_seq_from_cmd(cmd)
        aliases = [str(a) for a in (cfg.get("aliases") or []) if a and str(a) != eff_model_id]
        evict_paths = cfg.get("evict_paths")

        worker = EngineWorker(
            cmd,
            default_mode=mode,
            auto_start=not lazy_load,
            gpu_profile=default_gpu_profile,
        )
        contexts.append(
            ServerContext(
                worker=worker,
                tokenizer=tokenizer,
                model_id=eff_model_id,
                default_reasoning_effort=eff_reasoning,
                default_max_tokens=max_tokens,
                backend_desc=backend_desc,
                sampling_preset=eff_sampling_preset,
                default_sampling=cfg.get("default_sampling"),
                max_queue=max_queue,
                max_seq=eff_max_seq,
                model_aliases=aliases,
                resolved_track=resolved_track,
                resolved_family=resolved_family,
                resolved_weight_format=resolved_fmt,
                idle_timeout_sec=idle_timeout_sec,
                lazy_load=lazy_load,
                pin=pin,
                evict_paths=evict_paths,
            )
        )
    return MultiModelRouter(contexts, default_model_id=default_model_id)


class LightweightQwen4Tokenizer:
    """Zero-transformers fallback using only `tokenizers` + `jinja2`."""

    def __init__(self, tok_dir: Path):
        from tokenizers import Tokenizer
        import jinja2

        self._tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
        tpl_text = (tok_dir / "chat_template.jinja").read_text(encoding="utf-8")
        # Strip HF training-only {% generation %} markers for inference rendering
        tpl_text = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", tpl_text)
        env = jinja2.Environment(
            trim_blocks=False,
            lstrip_blocks=False,
            keep_trailing_newline=True,
        )
        env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
        env.filters["items"] = lambda d: d.items()
        def _raise(msg: str):
            raise ValueError(msg)
        env.globals["raise_exception"] = _raise
        self._tpl = env.from_string(tpl_text)

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        tid = self._tok.token_to_id(tok_str)
        return int(tid) if tid is not None else -1

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return list(self._tok.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        add_generation_prompt: bool = True,
        tokenize: bool = True,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        **_extra: Any,
    ) -> Any:
        rendered = self._tpl.render(
            messages=messages,
            tools=tools or [],
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            **_extra,
        )
        if not tokenize:
            return rendered
        return self._tok.encode(rendered, add_special_tokens=False).ids


class PurePythonQwen4Tokenizer:
    """Zero-dependency pure-Python ByteLevel BPE + Jinja2 fallback when neither `tokenizers` nor `transformers` is installed."""

    def __init__(self, tok_dir: Path):
        import jinja2

        data = json.loads((tok_dir / "tokenizer.json").read_text(encoding="utf-8"))
        self.vocab: Dict[str, int] = dict(data["model"]["vocab"])
        self.added: Dict[str, int] = {}
        for at in data.get("added_tokens", []):
            self.vocab[at["content"]] = int(at["id"])
            self.added[at["content"]] = int(at["id"])
        self.id_to_tok: Dict[int, str] = {v: k for k, v in self.vocab.items()}
        self.merges: Dict[Tuple[str, str], int] = {}
        for rank, m in enumerate(data["model"]["merges"]):
            if isinstance(m, str):
                a, b = m.split(" ", 1)
            else:
                a, b = m[0], m[1]
            self.merges[(a, b)] = rank
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self._b2u: Dict[int, str] = {b: chr(c) for b, c in zip(bs, cs)}
        self._u2b: Dict[str, int] = {v: k for k, v in self._b2u.items()}
        self._bpe_cache: Dict[str, List[str]] = {}
        specials = sorted(self.added.keys(), key=len, reverse=True)
        self._spec_re = re.compile("(" + "|".join(re.escape(s) for s in specials) + ")") if specials else None
        self._pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+""")

        tpl_text = (tok_dir / "chat_template.jinja").read_text(encoding="utf-8")
        tpl_text = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", tpl_text)
        env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False, keep_trailing_newline=True)
        env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
        env.filters["items"] = lambda d: d.items()
        def _raise(msg: str):
            raise ValueError(msg)
        env.globals["raise_exception"] = _raise
        self._tpl = env.from_string(tpl_text)

    def _bpe(self, token: str) -> List[str]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = list(token)
        while len(word) > 1:
            best_pair = None
            best_rank = 10**18
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self.merges.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            new_word: List[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
        self._bpe_cache[token] = word
        return word

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        return int(self.vocab.get(tok_str, -1))

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids: List[int] = []
        parts = self._spec_re.split(text) if self._spec_re else [text]
        for part in parts:
            if not part:
                continue
            if part in self.added:
                ids.append(self.added[part])
                continue
            for m in self._pat.findall(part):
                enc = "".join(self._b2u[b] for b in m.encode("utf-8"))
                for piece in self._bpe(enc):
                    tid = self.vocab.get(piece)
                    if tid is not None:
                        ids.append(tid)
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        out_parts: List[str] = []
        byte_buf = bytearray()
        for tid in ids:
            tok = self.id_to_tok.get(int(tid))
            if tok is None:
                continue
            if tok in self.added:
                if byte_buf:
                    out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                if not skip_special_tokens:
                    out_parts.append(tok)
                continue
            for ch in tok:
                b = self._u2b.get(ch)
                if b is not None:
                    byte_buf.append(b)
                else:
                    if byte_buf:
                        out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                        byte_buf.clear()
                    out_parts.append(ch)
        if byte_buf:
            out_parts.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(out_parts)

    def apply_chat_template(
        self,
        messages: List[Dict[str, Any]],
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        tools: Optional[List[Dict[str, Any]]] = None,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        preserve_thinking: Optional[bool] = None,
        **kwargs: Any,
    ) -> Any:
        tpl_vars: Dict[str, Any] = {
            "messages": messages,
            "add_generation_prompt": add_generation_prompt,
            "tools": tools,
            "enable_thinking": enable_thinking,
            "reasoning_effort": reasoning_effort,
            "preserve_thinking": preserve_thinking,
            "bos_token": "",
            "eos_token": "<|im_end|>",
        }
        tpl_vars.update(kwargs)
        rendered = self._tpl.render(**tpl_vars)
        if not tokenize:
            return rendered
        return self.encode(rendered, add_special_tokens=False)


def load_qwen4_tokenizer(tok_dir: Path) -> Any:
    # Prefer LightweightQwen4Tokenizer (~135 MiB RSS vs ~930 MiB for transformers+torch)
    # so host RAM stays strictly < 10 GiB while maximizing engine DDR5 expert residency.
    if (tok_dir / "tokenizer.json").exists():
        try:
            return LightweightQwen4Tokenizer(tok_dir)
        except Exception:
            pass
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)
    except Exception:
        if (tok_dir / "tokenizer.json").exists():
            return PurePythonQwen4Tokenizer(tok_dir)
        raise


def make_handler(ctx: Union[ServerContext, MultiModelRouter]):
    is_pool = isinstance(ctx, MultiModelRouter)

    class OpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[http] {self.address_string()} - {fmt % args}\n")

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Requested-With")

        def _send_json(
            self,
            code: int,
            payload: Dict[str, Any],
            extra_headers: Optional[Dict[str, str]] = None,
        ) -> bool:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(code)
                self._send_cors()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return False

        def _send_error(
            self,
            status_code: int,
            message: str,
            err_type: str = "invalid_request_error",
            code: Optional[str] = None,
            extra_headers: Optional[Dict[str, str]] = None,
        ) -> bool:
            return self._send_json(
                status_code,
                {
                    "error": {
                        "message": message,
                        "type": err_type,
                        "param": None,
                        "code": code,
                    }
                },
                extra_headers=extra_headers,
            )

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            try:
                path = self.path.split("?", 1)[0]
                ui_assets = {
                    "/": ("chat_ui.html", "text/html; charset=utf-8"),
                    "/index.html": ("chat_ui.html", "text/html; charset=utf-8"),
                    "/chat": ("chat_ui.html", "text/html; charset=utf-8"),
                    "/chat.css": ("chat_ui.css", "text/css; charset=utf-8"),
                    "/chat.js": ("chat_ui.js", "application/javascript; charset=utf-8"),
                }
                if path in ui_assets:
                    name, content_type = ui_assets[path]
                    ui_path = Path(__file__).resolve().parent / name
                    if not ui_path.is_file():
                        self._send_error(404, "Chat asset not installed", code="not_found")
                        return
                    raw = ui_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("Referrer-Policy", "no-referrer")
                    self.send_header("Content-Security-Policy",
                        "default-src 'none'; script-src 'self'; style-src 'self'; "
                        "connect-src 'self'; img-src 'self' data:; "
                        "base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if path in ("/health", "/v1/health"):
                    status_code, snap = ctx.health_snapshot()
                    self._send_json(status_code, snap)
                    return
                if path in ("/v1/models", "/models"):
                    if is_pool:
                        self._send_json(200, {
                            "object": "list",
                            "data": ctx.list_models(),
                        })
                        return
                    now = int(time.time())
                    model_entry: Dict[str, Any] = {
                        "id": ctx.model_id,
                        "object": "model",
                        "created": now,
                        "owned_by": "zako",
                        "context_window": ctx.max_seq,
                        "max_output_tokens": min(32768, ctx.default_max_tokens),
                    }
                    if ctx.model_aliases:
                        model_entry["aliases"] = list(ctx.model_aliases)
                    if ctx.resolved_track:
                        model_entry["track"] = ctx.resolved_track
                    if ctx.resolved_family:
                        model_entry["family"] = ctx.resolved_family
                    if ctx.resolved_weight_format:
                        model_entry["weight_format"] = ctx.resolved_weight_format
                    self._send_json(200, {
                        "object": "list",
                        "data": [model_entry],
                    })
                    return
                self._send_error(404, f"Not found: {path}", "invalid_request_error", "not_found")
            except Exception as e:
                sys.stderr.write(f"[error] GET failed: {e}\n")
                self._send_error(500, str(e), "server_error", "internal_error")

        @staticmethod
        def _parse_max_tokens(body: Dict[str, Any], target_ctx: ServerContext) -> int:
            raw = None
            field_name = "max_tokens"
            if "max_completion_tokens" in body and body["max_completion_tokens"] is not None:
                raw = body["max_completion_tokens"]
                field_name = "max_completion_tokens"
            elif "max_tokens" in body and body["max_tokens"] is not None:
                raw = body["max_tokens"]
                field_name = "max_tokens"
            if raw is None:
                return max(1, min(32768, int(target_ctx.default_max_tokens)))
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise ValueError(f"`{field_name}` must be a positive integer")
            if raw < 1:
                raise ValueError(f"`{field_name}` must be >= 1")
            return min(32768, raw)

        @staticmethod
        def _parse_stop_strings(body: Dict[str, Any]) -> List[str]:
            raw_stops = body.get("stop")
            if raw_stops is None:
                return []
            if isinstance(raw_stops, str):
                return [raw_stops] if raw_stops else []
            if isinstance(raw_stops, list):
                out: List[str] = []
                for item in raw_stops:
                    if not isinstance(item, str):
                        raise ValueError("`stop` list elements must be strings")
                    if item:
                        out.append(item)
                return out
            raise ValueError("`stop` must be a string or list of strings")

        def do_POST(self) -> None:
            request_started = time.monotonic()
            try:
                self._do_post_inner(request_started)
            except Exception as e:
                sys.stderr.write(f"[error] POST failed: {e}\n")
                self._send_error(500, str(e), "server_error", "internal_error")

        def _read_optional_ctrl_body(self) -> Dict[str, Any]:
            ctrl: Dict[str, Any] = {}
            raw_clen = self.headers.get("Content-Length")
            if raw_clen:
                try:
                    clen = int(raw_clen)
                    if clen > 0:
                        raw = self.rfile.read(clen)
                        parsed = json.loads(raw.decode("utf-8"))
                        if isinstance(parsed, dict):
                            ctrl.update(parsed)
                except Exception:
                    pass
            if "?" in self.path:
                from urllib.parse import parse_qs
                qs = parse_qs(self.path.split("?", 1)[1])
                if "model" not in ctrl and qs.get("model"):
                    ctrl["model"] = qs["model"][0]
                if "force" not in ctrl and qs.get("force"):
                    ctrl["force"] = qs["force"][0].strip().lower() in ("1", "true", "yes")
            return ctrl

        def _do_post_inner(self, request_started: Optional[float] = None) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/v1/engine/unload", "/engine/unload"):
                ctrl = self._read_optional_ctrl_body()
                if is_pool:
                    try:
                        rctx = ctx.resolve(ctrl.get("model"))
                    except KeyError as e:
                        self._send_error(404, str(e), "invalid_request_error", "model_not_found")
                        return
                else:
                    rctx = ctx
                ok, status_msg = rctx.unload_engine(reason="api", force=bool(ctrl.get("force", False)))
                lc = rctx.lifecycle_snapshot()
                if not ok:
                    err_payload: Dict[str, Any] = {
                        "error": {
                            "message": status_msg,
                            "type": "conflict_error",
                            "code": "engine_pinned" if "pinned" in status_msg.lower() else "engine_busy",
                        },
                        "engine_state": lc["engine_state"],
                        "engine_loaded": lc["engine_loaded"],
                        "active_requests": lc["active_requests"],
                        "load_count": lc["load_count"],
                        "unload_count": lc["unload_count"],
                    }
                    if is_pool:
                        err_payload["model"] = rctx.model_id
                    self._send_json(409, err_payload)
                    return
                ok_payload: Dict[str, Any] = {
                    "status": status_msg,
                    "engine_state": lc["engine_state"],
                    "engine_loaded": lc["engine_loaded"],
                    "active_requests": lc["active_requests"],
                    "load_count": lc["load_count"],
                    "unload_count": lc["unload_count"],
                }
                if is_pool:
                    ok_payload["model"] = rctx.model_id
                self._send_json(200, ok_payload)
                return

            if path in ("/v1/engine/load", "/engine/load"):
                ctrl = self._read_optional_ctrl_body()
                if is_pool:
                    try:
                        rctx = ctx.resolve(ctrl.get("model"))
                    except KeyError as e:
                        self._send_error(404, str(e), "invalid_request_error", "model_not_found")
                        return
                else:
                    rctx = ctx
                try:
                    rctx.ensure_engine_loaded()
                except ServiceUnavailableError as e:
                    self._send_error(503, str(e), "server_error", "service_unavailable", extra_headers={"Retry-After": "1"})
                    return
                lc = rctx.lifecycle_snapshot()
                load_payload: Dict[str, Any] = {
                    "status": "loaded",
                    "engine_state": lc["engine_state"],
                    "engine_loaded": lc["engine_loaded"],
                    "active_requests": lc["active_requests"],
                    "load_count": lc["load_count"],
                    "unload_count": lc["unload_count"],
                }
                if is_pool:
                    load_payload["model"] = rctx.model_id
                self._send_json(200, load_payload)
                return

            is_chat = path in ("/v1/chat/completions", "/chat/completions")
            is_text = path in ("/v1/completions", "/completions")
            if not is_chat and not is_text:
                self._send_error(404, f"Not found: {path}", "invalid_request_error", "not_found")
                return

            try:
                raw_clen = self.headers.get("Content-Length")
                if raw_clen is None:
                    raise ValueError("Missing Content-Length header")
                clen = int(raw_clen)
                if clen < 0:
                    raise ValueError("Negative Content-Length")
                raw_body = self.rfile.read(clen)
                body = json.loads(raw_body.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("Request body must be a JSON object")
            except Exception as e:
                self._send_error(400, f"Invalid JSON body: {e}", "invalid_request_error", "invalid_json")
                return

            if is_pool:
                try:
                    rctx = ctx.resolve(body.get("model"))
                except KeyError as e:
                    self._send_error(404, str(e), "invalid_request_error", "model_not_found")
                    return
            else:
                rctx = ctx

            model_name = body.get("model") or rctx.model_id
            stream = bool(body.get("stream", False))
            stream_opts = body.get("stream_options")
            if stream_opts is not None and not isinstance(stream_opts, dict):
                self._send_error(400, "`stream_options` must be an object", "invalid_request_error", "invalid_request")
                return
            include_usage = bool((stream_opts or {}).get("include_usage", False))
            include_zako_metrics = bool((stream_opts or {}).get("include_zako_metrics", False))

            try:
                max_tokens = self._parse_max_tokens(body, rctx)
            except ValueError as e:
                self._send_error(400, str(e), "invalid_request_error", "invalid_max_tokens")
                return

            try:
                stop_strings = self._parse_stop_strings(body)
            except ValueError as e:
                self._send_error(400, str(e), "invalid_request_error", "invalid_stop")
                return

            created = int(time.time())

            if is_text:
                try:
                    req_sampling = rctx.resolve_sampling(body, is_thinking=False)
                except Exception as e:
                    self._send_error(400, f"Invalid sampling parameter: {e}", "invalid_request_error", "invalid_sampling")
                    return
                raw_prompt = body.get("prompt")
                echo = bool(body.get("echo", False))
                prompt_text = ""
                try:
                    if isinstance(raw_prompt, str):
                        prompt_text = raw_prompt
                        prompt_ids = rctx.tokenizer.encode(prompt_text, add_special_tokens=False)
                    elif isinstance(raw_prompt, list) and raw_prompt:
                        if all(isinstance(x, int) and not isinstance(x, bool) for x in raw_prompt):
                            prompt_ids = list(raw_prompt)
                            if echo:
                                prompt_text = rctx.tokenizer.decode(prompt_ids, skip_special_tokens=False)
                        elif isinstance(raw_prompt[0], str):
                            prompt_text = raw_prompt[0]
                            prompt_ids = rctx.tokenizer.encode(prompt_text, add_special_tokens=False)
                        else:
                            raise ValueError("`prompt` must be a string, list of strings, or list of token IDs")
                    else:
                        raise ValueError("`prompt` must be a non-empty string or token ID list")
                    if not prompt_ids:
                        raise ValueError("`prompt` encoded to zero tokens")
                except Exception as e:
                    self._send_error(400, str(e), "invalid_request_error", "invalid_prompt")
                    return

                try:
                    eff_max_tokens = rctx.validate_prompt_bounds(len(prompt_ids), max_tokens)
                except ValueError as e:
                    self._send_error(400, str(e), "invalid_request_error", "context_length_exceeded")
                    return

                try:
                    rctx.acquire_slot()
                except ServerOverloadedError as e:
                    self._send_error(429, str(e), "rate_limit_error", "server_overloaded", extra_headers={"Retry-After": "1"})
                    return
                except ServiceUnavailableError as e:
                    self._send_error(503, str(e), "server_error", "service_unavailable", extra_headers={"Retry-After": "1"})
                    return

                req_id = f"cmpl-{uuid.uuid4().hex[:24]}"
                prompt_tok_count = len(prompt_ids)
                try:
                    if stream:
                        self._handle_text_stream(
                            req_id, created, model_name, prompt_ids, prompt_tok_count,
                            eff_max_tokens, stop_strings, include_usage, prompt_text if echo else "",
                            req_sampling, rctx,
                        )
                    else:
                        self._handle_text_non_stream(
                            req_id, created, model_name, prompt_ids, prompt_tok_count,
                            eff_max_tokens, stop_strings, prompt_text if echo else "",
                            req_sampling, rctx,
                        )
                finally:
                    rctx.release_slot()
                return

            messages = body.get("messages")
            if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
                self._send_error(
                    400,
                    "`messages` must be a non-empty list of message objects",
                    "invalid_request_error",
                    "invalid_messages",
                )
                return

            tools = body.get("tools")

            try:
                prompt_ids, starts_in_think = rctx.encode_chat(messages, tools, body)
            except Exception as e:
                self._send_error(400, f"Chat template encoding failed: {e}", "invalid_request_error", "invalid_messages")
                return

            try:
                req_sampling = rctx.resolve_sampling(body, is_thinking=starts_in_think)
            except Exception as e:
                self._send_error(400, f"Invalid sampling parameter: {e}", "invalid_request_error", "invalid_sampling")
                return

            try:
                eff_max_tokens = rctx.validate_prompt_bounds(len(prompt_ids), max_tokens)
            except ValueError as e:
                self._send_error(400, str(e), "invalid_request_error", "context_length_exceeded")
                return

            try:
                rctx.acquire_slot()
            except ServerOverloadedError as e:
                self._send_error(429, str(e), "rate_limit_error", "server_overloaded", extra_headers={"Retry-After": "1"})
                return
            except ServiceUnavailableError as e:
                self._send_error(503, str(e), "server_error", "service_unavailable", extra_headers={"Retry-After": "1"})
                return

            req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            prompt_tok_count = len(prompt_ids)
            try:
                if stream:
                    self._handle_stream(
                        req_id, created, model_name, prompt_ids, prompt_tok_count,
                        eff_max_tokens, starts_in_think, tools, stop_strings, include_usage,
                        req_sampling, rctx,
                        include_zako_metrics=include_zako_metrics, request_started=request_started,
                    )
                else:
                    self._handle_non_stream(
                        req_id, created, model_name, prompt_ids, prompt_tok_count,
                        eff_max_tokens, starts_in_think, tools, stop_strings,
                        req_sampling, rctx,
                    )
            finally:
                rctx.release_slot()

        def _handle_text_stream(
            self,
            req_id: str,
            created: int,
            model_name: str,
            prompt_ids: List[int],
            prompt_tok_count: int,
            max_tokens: int,
            stop_strings: List[str],
            include_usage: bool,
            echo_prefix: str,
            req_sampling: Dict[str, Any],
            rctx: ServerContext,
        ) -> None:
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            client_alive = True
            if echo_prefix:
                client_alive = self._send_sse({
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "text": echo_prefix, "logprobs": None, "finish_reason": None}],
                })

            dec = IncrementalDecoder(rctx.tokenizer)
            stop_flt = _StopStringFilter(stop_strings)
            hit_eos_token = False
            emitted_tok_count = 0
            stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0}

            cancel_ev = threading.Event()
            try:
                for ev_type, payload in rctx.worker.stream_tokens(prompt_ids, max_tokens, rctx.stop_ids, cancel_event=cancel_ev, sampling=req_sampling):
                    if ev_type == "done":
                        stats = payload
                        break
                    emitted_tok_count += len(payload)
                    if not client_alive or stop_flt.triggered:
                        cancel_ev.set()
                        break
                    for tid in payload:
                        if tid in rctx.stop_ids:
                            hit_eos_token = True
                            continue
                        piece = dec.push(tid)
                        if not piece:
                            continue
                        out_piece = stop_flt.push(piece)
                        if out_piece and client_alive:
                            client_alive = self._send_sse({
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "text": out_piece, "logprobs": None, "finish_reason": None}],
                            })
                        if stop_flt.triggered or not client_alive:
                            break
            except Exception as e:
                if client_alive:
                    err_code = "context_length_exceeded" if "context" in str(e).lower() or "overflow" in str(e).lower() else "server_error"
                    self._send_sse({"error": {"message": str(e), "type": "server_error", "param": None, "code": err_code}})
                return

            if client_alive and not stop_flt.triggered:
                rem = dec.flush()
                tail = (stop_flt.push(rem) if rem else "") + stop_flt.flush()
                if tail:
                    client_alive = self._send_sse({
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "text": tail, "logprobs": None, "finish_reason": None}],
                    })

            comp_tokens = stats.get("completion_tokens", 0) or emitted_tok_count
            cached_tokens = rctx.record_prefix_cache(prompt_ids, stats) if (client_alive or stats) else 0
            finish_reason = "stop" if (hit_eos_token or stop_flt.triggered or comp_tokens < max_tokens) else "length"
            if client_alive:
                final_chunk: Dict[str, Any] = {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "text": "", "logprobs": None, "finish_reason": finish_reason}],
                }
                client_alive = self._send_sse(final_chunk)
            if client_alive and include_usage:
                client_alive = self._send_sse({
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [],
                    "usage": build_usage_payload(prompt_tok_count, comp_tokens, cached_tokens),
                })
            if client_alive:
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    client_alive = False
            if not client_alive:
                rctx.record_cancelled()

        def _handle_text_non_stream(
            self,
            req_id: str,
            created: int,
            model_name: str,
            prompt_ids: List[int],
            prompt_tok_count: int,
            max_tokens: int,
            stop_strings: List[str],
            echo_prefix: str,
            req_sampling: Dict[str, Any],
            rctx: ServerContext,
        ) -> None:
            out_ids: List[int] = []
            hit_eos_token = False
            emitted_tok_count = 0
            stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0}

            try:
                for ev_type, payload in rctx.worker.stream_tokens(prompt_ids, max_tokens, rctx.stop_ids, sampling=req_sampling):
                    if ev_type == "done":
                        stats = payload
                        break
                    emitted_tok_count += len(payload)
                    for tid in payload:
                        if tid in rctx.stop_ids:
                            hit_eos_token = True
                            continue
                        out_ids.append(tid)
            except ValueError as e:
                err_code = "context_length_exceeded" if "context" in str(e).lower() or "overflow" in str(e).lower() else "invalid_request"
                self._send_error(400, str(e), "invalid_request_error", err_code)
                return
            except Exception as e:
                self._send_error(500, str(e), "server_error", "internal_error")
                return

            text = rctx.tokenizer.decode(out_ids, skip_special_tokens=False) if out_ids else ""
            hit_stop_string = False
            earliest_idx: Optional[int] = None
            for ss in stop_strings:
                idx = text.find(ss)
                if idx != -1 and (earliest_idx is None or idx < earliest_idx):
                    earliest_idx = idx
            if earliest_idx is not None:
                text = text[:earliest_idx]
                hit_stop_string = True

            comp_tokens = stats.get("completion_tokens", 0) or emitted_tok_count
            cached_tokens = rctx.record_prefix_cache(prompt_ids, stats)
            finish_reason = "stop" if (hit_eos_token or hit_stop_string or comp_tokens < max_tokens) else "length"

            self._send_json(200, {
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "text": echo_prefix + text,
                    "logprobs": None,
                    "finish_reason": finish_reason,
                }],
                "usage": build_usage_payload(prompt_tok_count, comp_tokens, cached_tokens),
                "timings": {
                    "prefill_tokens_per_second": stats.get("prefill_tps", 0.0),
                    "decode_tokens_per_second": stats.get("decode_tps", 0.0),
                },
            })

        def _send_sse(self, obj: Dict[str, Any]) -> bool:
            chunk = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
            try:
                self.wfile.write(chunk)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return False

        def _send_sse_comment(self, comment: str = "keepalive") -> bool:
            chunk = f": {comment}\n\n".encode("utf-8")
            try:
                self.wfile.write(chunk)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return False

        def _handle_stream(
            self,
            req_id: str,
            created: int,
            model_name: str,
            prompt_ids: List[int],
            prompt_tok_count: int,
            max_tokens: int,
            starts_in_think: bool,
            tools: Optional[List[Dict[str, Any]]],
            stop_strings: List[str],
            include_usage: bool,
            req_sampling: Dict[str, Any],
            rctx: ServerContext,
            include_zako_metrics: bool = False,
            request_started: Optional[float] = None,
        ) -> None:
            started = request_started if request_started is not None else time.monotonic()
            first_token_ms: Optional[float] = None
            done_reported = False
            last_metrics_write = 0.0
            try:
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                rctx.record_cancelled()
                return
            self.close_connection = True

            # Initial role chunk
            client_alive = self._send_sse({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                **({"zako_metrics": {
                    "phase": "prefill",
                    "context_window": rctx.max_seq,
                    "prompt_tokens": prompt_tok_count,
                    "context_used": prompt_tok_count,
                    "max_output_tokens": max_tokens,
                }} if include_zako_metrics else {}),
            })

            in_think = starts_in_think
            in_tool = False
            just_left_think = False
            think_dec = IncrementalDecoder(rctx.tokenizer)
            content_dec = IncrementalDecoder(rctx.tokenizer)
            tool_dec = IncrementalDecoder(rctx.tokenizer)
            stop_flt = _StopStringFilter(stop_strings)
            tool_parser: Optional[StreamingToolCallParser] = None
            tool_calls_out: List[Dict[str, Any]] = []
            hit_eos_token = False
            emitted_tok_count = 0
            stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0}
            last_sse_write = time.monotonic()

            def emit_delta(delta: Dict[str, Any]) -> None:
                nonlocal client_alive, last_sse_write
                if not client_alive or not delta:
                    return
                client_alive = self._send_sse({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                })
                if client_alive:
                    last_sse_write = time.monotonic()

            cancel_ev = threading.Event()
            try:
                for ev_type, payload in rctx.worker.stream_tokens(prompt_ids, max_tokens, rctx.stop_ids, cancel_event=cancel_ev, sampling=req_sampling):
                    if ev_type == "done":
                        stats = payload
                        done_reported = True
                        break
                    if payload and first_token_ms is None:
                        first_token_ms = (time.monotonic() - started) * 1000.0
                    emitted_tok_count += len(payload)
                    # Token counts are exact worker emissions; engine throughput is
                    # only available on DONE. Throttle metadata to avoid SSE overhead.
                    now = time.monotonic()
                    if include_zako_metrics and client_alive and payload and now - last_metrics_write >= 0.75:
                        client_alive = self._send_sse({
                            "id": req_id, "object": "chat.completion.chunk",
                            "created": created, "model": model_name, "choices": [],
                            "zako_metrics": {
                                "phase": "generating",
                                "context_window": rctx.max_seq,
                                "prompt_tokens": prompt_tok_count,
                                "output_tokens": emitted_tok_count,
                                "context_used": prompt_tok_count + emitted_tok_count,
                                "ttft_ms": round(first_token_ms, 1) if first_token_ms is not None else None,
                            },
                        })
                        last_metrics_write = now
                    if not client_alive or stop_flt.triggered:
                        cancel_ev.set()
                        break
                    for tid in payload:
                        if not client_alive or stop_flt.triggered:
                            break
                        if tid in rctx.stop_ids:
                            hit_eos_token = True
                            continue
                        if in_tool:
                            if tid == rctx.id_tc_end:
                                rem = tool_dec.flush()
                                if rem and tool_parser is not None:
                                    for d in tool_parser.feed(rem):
                                        emit_delta(d)
                                if tool_parser is not None:
                                    final_deltas, parsed = tool_parser.finish()
                                    for d in final_deltas:
                                        emit_delta(d)
                                    if parsed:
                                        tool_calls_out.append(parsed)
                                tool_parser = None
                                tool_dec.reset()
                                in_tool = False
                            else:
                                piece = tool_dec.push(tid)
                                if piece and tool_parser is not None:
                                    for d in tool_parser.feed(piece):
                                        emit_delta(d)
                                if client_alive and (time.monotonic() - last_sse_write) >= SSE_TOOL_KEEPALIVE_INTERVAL_S:
                                    client_alive = self._send_sse_comment("keepalive")
                                    if client_alive:
                                        last_sse_write = time.monotonic()
                            continue

                        if tid == rctx.id_think_start:
                            in_think = True
                            continue
                        if tid == rctx.id_think_end and in_think:
                            rem = think_dec.flush()
                            if rem:
                                emit_delta({"reasoning_content": rem})
                            think_dec.reset()
                            in_think = False
                            just_left_think = True
                            continue
                        if tid == rctx.id_tc_start:
                            rem = content_dec.flush()
                            if rem:
                                out_rem = stop_flt.push(rem)
                                if out_rem:
                                    emit_delta({"content": out_rem})
                            tail = stop_flt.flush()
                            if tail:
                                emit_delta({"content": tail})
                            content_dec.reset()
                            in_tool = True
                            tool_dec.reset()
                            tool_parser = StreamingToolCallParser(index=len(tool_calls_out), tools=tools)
                            continue

                        if in_think:
                            piece = think_dec.push(tid)
                            if piece:
                                emit_delta({"reasoning_content": piece})
                        else:
                            piece = content_dec.push(tid)
                            if just_left_think and piece:
                                piece = piece.lstrip("\n")
                                if piece:
                                    just_left_think = False
                            if piece:
                                out_piece = stop_flt.push(piece)
                                if out_piece:
                                    emit_delta({"content": out_piece})

                # Flush decoders & unclosed tool call if client is still connected
                if client_alive:
                    if in_think:
                        rem = think_dec.flush()
                        if rem:
                            emit_delta({"reasoning_content": rem})
                    elif in_tool and tool_parser is not None:
                        rem = tool_dec.flush()
                        if rem:
                            for d in tool_parser.feed(rem):
                                emit_delta(d)
                        final_deltas, parsed = tool_parser.finish()
                        for d in final_deltas:
                            emit_delta(d)
                        if parsed:
                            tool_calls_out.append(parsed)
                        tool_parser = None
                        tool_dec.reset()
                    elif not stop_flt.triggered:
                        rem = content_dec.flush()
                        tail = (stop_flt.push(rem) if rem else "") + stop_flt.flush()
                        if tail:
                            emit_delta({"content": tail})

                comp_tokens = stats.get("completion_tokens", 0) or emitted_tok_count
                if tool_calls_out:
                    finish_reason = "tool_calls"
                elif hit_eos_token or stop_flt.triggered or comp_tokens < max_tokens:
                    finish_reason = "stop"
                else:
                    finish_reason = "length"

                if client_alive:
                    final_chunk: Dict[str, Any] = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    }
                    client_alive = self._send_sse(final_chunk)
                cached_tokens = rctx.record_prefix_cache(prompt_ids, stats) if (client_alive or stats) else 0
                if client_alive and (include_usage or include_zako_metrics):
                    metrics = {}
                    if include_zako_metrics:
                        metrics = {"zako_metrics": build_chat_metrics(
                            stats, prompt_tok_count, comp_tokens, cached_tokens,
                            rctx.max_seq, max_tokens, first_token_ms,
                            (time.monotonic() - started) * 1000.0, done_reported,
                            rctx.prefix_cache.enabled,
                        )}
                    client_alive = self._send_sse({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [],
                        **({"usage": build_usage_payload(prompt_tok_count, comp_tokens, cached_tokens)} if include_usage else {}),
                        **metrics,
                    })
                if client_alive:
                    try:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        client_alive = False
                if not client_alive:
                    rctx.record_cancelled()

                sys.stderr.write(
                    f"[gen] stream prompt={prompt_tok_count} comp={comp_tokens} "
                    f"prefill={stats.get('prefill_tps', 0):.0f} tok/s decode={stats.get('decode_tps', 0):.1f} tok/s "
                    f"accept={stats.get('avg_accept', 1.0):.2f}x finish={finish_reason} "
                    f"client_alive={client_alive}\n"
                )
            except Exception as e:
                sys.stderr.write(f"[error] stream failed: {e}\n")
                if client_alive:
                    err_code = "context_length_exceeded" if "context" in str(e).lower() or "overflow" in str(e).lower() else "server_error"
                    self._send_sse({"error": {"message": str(e), "type": "server_error", "param": None, "code": err_code}})

        def _handle_non_stream(
            self,
            req_id: str,
            created: int,
            model_name: str,
            prompt_ids: List[int],
            prompt_tok_count: int,
            max_tokens: int,
            starts_in_think: bool,
            tools: Optional[List[Dict[str, Any]]],
            stop_strings: List[str],
            req_sampling: Dict[str, Any],
            rctx: ServerContext,
        ) -> None:
            in_think = starts_in_think
            in_tool = False
            saw_think_end = False
            think_ids: List[int] = []
            content_ids: List[int] = []
            tool_blocks: List[List[int]] = []
            cur_tool: List[int] = []
            hit_eos_token = False
            emitted_tok_count = 0
            stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0}

            try:
                for ev_type, payload in rctx.worker.stream_tokens(prompt_ids, max_tokens, rctx.stop_ids, sampling=req_sampling):
                    if ev_type == "done":
                        stats = payload
                        break
                    emitted_tok_count += len(payload)
                    for tid in payload:
                        if tid in rctx.stop_ids:
                            hit_eos_token = True
                            continue
                        if in_tool:
                            if tid == rctx.id_tc_end:
                                tool_blocks.append(list(cur_tool))
                                cur_tool.clear()
                                in_tool = False
                            else:
                                cur_tool.append(tid)
                            continue
                        if tid == rctx.id_think_start:
                            in_think = True
                            continue
                        if tid == rctx.id_think_end and in_think:
                            in_think = False
                            saw_think_end = True
                            continue
                        if tid == rctx.id_tc_start:
                            in_tool = True
                            cur_tool.clear()
                            continue
                        if in_think:
                            think_ids.append(tid)
                        else:
                            content_ids.append(tid)
            except ValueError as e:
                err_code = "context_length_exceeded" if "context" in str(e).lower() or "overflow" in str(e).lower() else "invalid_request"
                self._send_error(400, str(e), "invalid_request_error", err_code)
                return
            except Exception as e:
                self._send_error(500, str(e), "server_error", "internal_error")
                return

            if cur_tool:
                tool_blocks.append(cur_tool)

            reasoning_text = rctx.tokenizer.decode(think_ids, skip_special_tokens=False).strip() if think_ids else ""
            content_text = rctx.tokenizer.decode(content_ids, skip_special_tokens=False) if content_ids else ""
            if reasoning_text or saw_think_end:
                content_text = content_text.lstrip("\n")

            hit_stop_string = False
            earliest_idx: Optional[int] = None
            for ss in stop_strings:
                idx = content_text.find(ss)
                if idx != -1 and (earliest_idx is None or idx < earliest_idx):
                    earliest_idx = idx
            if earliest_idx is not None:
                content_text = content_text[:earliest_idx]
                hit_stop_string = True

            tool_calls = []
            for blk in tool_blocks:
                parsed = parse_qwen4_tool_call(rctx.tokenizer.decode(blk, skip_special_tokens=False), tools)
                if parsed:
                    tool_calls.append(parsed)

            comp_tokens = stats.get("completion_tokens", 0) or emitted_tok_count
            if tool_calls:
                finish_reason = "tool_calls"
            elif hit_eos_token or hit_stop_string or comp_tokens < max_tokens:
                finish_reason = "stop"
            else:
                finish_reason = "length"

            msg: Dict[str, Any] = {
                "role": "assistant",
                "content": content_text if (content_text or not tool_calls) else None,
            }
            if reasoning_text:
                msg["reasoning_content"] = reasoning_text
            if tool_calls:
                msg["tool_calls"] = tool_calls

            cached_tokens = rctx.record_prefix_cache(prompt_ids, stats)
            resp = {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": build_usage_payload(prompt_tok_count, comp_tokens, cached_tokens),
                "timings": {
                    "prefill_tokens_per_second": stats.get("prefill_tps", 0.0),
                    "decode_tokens_per_second": stats.get("decode_tps", 0.0),
                    "spec_avg_accept": stats.get("avg_accept", 1.0),
                },
            }
            self._send_json(200, resp)
            sys.stderr.write(
                f"[gen] sync prompt={prompt_tok_count} comp={comp_tokens} "
                f"prefill={stats.get('prefill_tps', 0):.0f} tok/s decode={stats.get('decode_tps', 0):.1f} tok/s "
                f"accept={stats.get('avg_accept', 1.0):.2f}x finish={finish_reason}\n"
            )

    return OpenAIHandler


def resolve_default_models_dir(engine_dir: Optional[Path] = None) -> Path:
    """Resolve default --models-dir, preferring <repo_root>/models over <engine_dir>/models."""
    eng = (engine_dir or Path(__file__).resolve().parent.parent).resolve()
    git_root_models = eng.parent.parent / "models"
    engine_models = eng / "models"
    if git_root_models.is_dir():
        return git_root_models
    if engine_models.is_dir():
        return engine_models
    return git_root_models


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    default_models_dir = resolve_default_models_dir(repo_root)
    ap = argparse.ArgumentParser(description="qwen4_fast OpenAI-compatible HTTP/SSE server (OpenCode ready)")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8989, help="Bind port (default: 8989)")
    ap.add_argument("--models-dir", default=str(default_models_dir), help="Directory containing downloaded weights & tokenizer-compat (default: <repo_root>/models)")
    ap.add_argument("--tokenizer", default=None, help="Override tokenizer path (default: <models-dir>/tokenizer-compat)")
    ap.add_argument("--track", choices=["auto", "core", "lamq14", "gb10", "nvfp4", "iq3_xxs", "gemma4"], default="auto", help="Weight/backend track (default: auto-detects sm_86->core, sm_120a->lamq14, gb10->gb10)")
    ap.add_argument("--fp6", action="store_true", help="Use --fp6 (Zero-Loss default on Blackwell)")
    ap.add_argument("--fp4", action="store_true", help="Use --fp4 (Max Speed on Blackwell)")
    ap.add_argument("--max-seq", type=int, default=None, help="Context window limit (e.g. 65536, 262144)")
    ap.add_argument("--engine", "--engine-bin", dest="engine", default=None, help="Path to zako engine binary")
    ap.add_argument("--model", default=None, help="Registered model ID/alias (lamq14, Cyber-Q4_K_M, LookAtMyQuant-5.3-13.5GB, Swift-Qwen4-35B-A3B*, Gemma-4-26B-A4B-IT*, iq3_xxs, nvfp4) or direct path")
    ap.add_argument("--ple-gguf", dest="ple_gguf", default=None, help="Path to source GGUF for PLE weights")
    ap.add_argument("--dflash", default=None, help="Path to packed DFlash2 drafter .q4iq file")
    ap.add_argument("--kv", "--kv-mode", dest="kv", choices=["bf16", "fp8", "int8", "int4"], default="int8", help="KV cache precision (default: int8)")
    ap.add_argument("--expert-profile", default=None, help="Optional expert residency profile (.bin)")
    ap.add_argument("--lamq-experts", default=None, help="Path to packed native LAMQ experts (.bin)")
    ap.add_argument("--lamq-meta", default=None, help="Path to packed native LAMQ metadata (.bin)")
    ap.add_argument("--router-mode", choices=["stock", "balanced", "sweetspot", "turbo"], default="stock", help="LAMQ router mode (default: stock for max accuracy)")
    ap.add_argument("--mode", "--spec-mode", dest="mode", choices=["hybrid", "hybrid-copy", "dflash2", "lookup", "nospec"], default="hybrid", help="Speculative decode mode (default: hybrid)")
    ap.add_argument("--model-dir", default=None, help="LAMQ14 model directory override")
    ap.add_argument("--vram-target-mib", type=float, default=12350.0, help="VRAM allocator target MiB for lamq14 (default: 12350 <= 70%% NVML on 16GB)")
    ap.add_argument("--max-slots", type=int, default=1, help="Concurrent slots (>1 enables --serve-batch)")
    ap.add_argument("--max-queue", type=int, default=16, help="Max bounded pending requests before HTTP 429 (default: 16)")
    ap.add_argument("--reasoning-effort", choices=["xhigh", "high", "low", "off"], default=None, help="Default Qwen4 reasoning effort (auto: xhigh for Swift-Qwen4-35B-A3B*, high for stock)")
    ap.add_argument("--max-tokens", type=int, default=32768, help="Default max_tokens when omitted by client")
    ap.add_argument("--sampling-preset", choices=["qwen4", "gemma4", "greedy"], default="qwen4", help="Mode-aware sampling preset (qwen4: thinking 1.0/0.95/20/min_p=0.0, non-thinking 0.0 greedy; gemma4: 1.0/0.95/64; greedy: 0-DIFF)")
    ap.add_argument("--default-temperature", type=float, default=None, help="Optional static override for default sampling temperature")
    ap.add_argument("--think-temp", "--default-think-temperature", dest="think_temp", type=float, default=None, help="Optional phase-split temperature while inside <think>...</think> (switches to temperature after </think>)")
    ap.add_argument("--default-top-p", type=float, default=None, help="Optional static override for default nucleus top_p")
    ap.add_argument("--default-top-k", type=int, default=None, help="Optional static override for default top_k (0=disabled)")
    ap.add_argument("--default-min-p", type=float, default=None, help="Optional static override for default min_p (0.0=disabled)")
    ap.add_argument("--default-presence-penalty", type=float, default=None, help="Optional static override for default OpenAI presence_penalty")
    ap.add_argument("--default-repetition-penalty", type=float, default=None, help="Optional static override for default repetition_penalty")
    ap.add_argument("--model-id", default=None, help="Served OpenAI model ID (default: resolved registry model ID or qwen4-35b-a3b)")
    ap.add_argument("--open", action="store_true", help="Open local browser chat UI automatically")
    ap.add_argument("--engine-cmd", default=None, help="Advanced: override exact engine command (must support --serve-stdin or --serve-batch)")
    _env_idle_raw = (os.environ.get("ZAKO_IDLE_TIMEOUT") or "").strip()
    try:
        _default_idle_timeout = float(_env_idle_raw) if _env_idle_raw else 0.0
    except ValueError:
        _default_idle_timeout = 0.0
    _default_lazy_load = (os.environ.get("ZAKO_LAZY_LOAD") or "").strip().lower() in ("1", "true", "yes", "on")
    ap.add_argument(
        "--idle-timeout",
        type=float,
        default=_default_idle_timeout,
        help="Auto-unload engine subprocess after N idle seconds with 0 active requests (env ZAKO_IDLE_TIMEOUT, default: 0.0 = disabled)",
    )
    ap.add_argument(
        "--lazy-load",
        action="store_true",
        default=_default_lazy_load,
        help="Start HTTP server without spawning engine subprocess; spawn on first inference request (env ZAKO_LAZY_LOAD=1)",
    )
    ap.add_argument(
        "--pin",
        action="store_true",
        default=False,
        help="Pin engine subprocess warm (disables lazy_load and blocks idle/manual unload unless forced)",
    )
    ap.add_argument(
        "--pool-config",
        default=None,
        help="Multi-model pool configuration (path to JSON file or inline JSON list/object with 'models' list)",
    )
    ap.add_argument(
        "--default-model",
        default=None,
        help="Default model ID/alias when serving a multi-model pool (--pool-config)",
    )
    args = ap.parse_args()

    models_dir = Path(args.models_dir)
    if args.pool_config:
        raw_pool = str(args.pool_config).strip()
        pool_path = Path(raw_pool)
        if pool_path.is_file():
            pool_doc = json.loads(pool_path.read_text(encoding="utf-8"))
        else:
            pool_doc = json.loads(raw_pool)
        if isinstance(pool_doc, dict):
            pool_entries = pool_doc.get("models")
            cfg_default_model = pool_doc.get("default_model")
        elif isinstance(pool_doc, list):
            pool_entries = pool_doc
            cfg_default_model = None
        else:
            sys.exit("ERROR: --pool-config must be a JSON array or object containing a 'models' array.")
        if not isinstance(pool_entries, list) or not pool_entries:
            sys.exit("ERROR: --pool-config contains no model entries.")

        detected_gpu_prof = detect_gpu_profile()
        router = build_pool_from_config(
            pool_entries,
            repo_root=repo_root,
            models_dir=models_dir,
            default_model_id=args.default_model or cfg_default_model,
            default_max_queue=args.max_queue,
            default_max_tokens=args.max_tokens,
            default_gpu_profile=detected_gpu_prof,
        )
        httpd = ZakoHTTPServer((args.host, args.port), make_handler(router))

        def handle_pool_sig(signum: int, _frame: Any) -> None:
            print(f"\n[serve] Shutting down multi-model pool (signal {signum})...", flush=True)
            router.begin_shutdown()
            threading.Thread(target=httpd.shutdown, daemon=True).start()

        signal.signal(signal.SIGINT, handle_pool_sig)
        signal.signal(signal.SIGTERM, handle_pool_sig)

        ui_url = f"http://{args.host}:{args.port}"
        base_url = f"{ui_url}/v1"
        model_lines = "\n".join(
            f"    - {mid}: {c.backend_desc} (pin={c.pin}, lazy={c.lazy_load}, idle={c.idle_timeout_sec:g}s)"
            for mid, c in router.contexts.items()
        )
        print(
            f"\n=== zako multi-model router ready ===\n"
            f"  Chat UI  : {ui_url}\n"
            f"  API / v1 : {base_url}\n"
            f"  Default  : {router.default_model_id}\n"
            f"  Models   :\n{model_lines}\n",
            flush=True,
        )
        if args.open:
            threading.Timer(0.6, lambda: webbrowser.open(ui_url)).start()
        try:
            httpd.serve_forever()
        finally:
            httpd.server_close()
            router.stop_all(evict=True)
        return
    resolved_spec: Optional[_model_registry.ModelSpec] = None
    resolved_track: Optional[str] = None
    detected_gpu_prof: Optional[str] = None
    if not args.engine_cmd and not (args.engine and args.model):
        try:
            resolved_spec, resolved_track, detected_gpu_prof, _resolved_df = resolve_model_selection(
                models_dir=models_dir,
                model_arg=args.model,
                track=args.track,
                explicit_dflash=args.dflash,
            )
        except FileNotFoundError:
            if args.model:
                raise

    if args.tokenizer:
        tok_dir = Path(args.tokenizer)
    else:
        tok_cands = [
            Path(resolved_spec.tokenizer_dir) if (resolved_spec and resolved_spec.tokenizer_dir) else None,
            models_dir / "tokenizer-compat",
            Path(args.model_dir) if args.model_dir else None,
            models_dir / "Qwen4-35B-A3B-LookAtMyQuant-14.7GB",
            repo_root.parent.parent / "models" / "Qwen4-35B-A3B-LookAtMyQuant-14.7GB",
        ]
        tok_dir = next((p for p in tok_cands if p is not None and (p / "tokenizer.json").exists()), models_dir / "tokenizer-compat")
    if not tok_dir.exists():
        sys.exit(f"ERROR: Tokenizer directory not found: {tok_dir}. Pass --tokenizer or --model-dir.")

    print(f"[serve] Loading tokenizer from {tok_dir}...", flush=True)
    tokenizer = load_qwen4_tokenizer(tok_dir)

    if args.engine_cmd:
        cmd = shlex.split(args.engine_cmd)
        backend_desc = f"custom ({cmd[0]})"
    elif args.engine and args.model:
        cmd = [args.engine, "--model", args.model]
        if args.ple_gguf:
            cmd += ["--ple-gguf", args.ple_gguf]
        eff_df = (args.dflash or "").strip() or _resolve_env_dflash()
        if eff_df:
            cmd += ["--dflash", eff_df]
        if args.expert_profile:
            cmd += ["--expert-profile", args.expert_profile]
        if args.lamq_experts:
            cmd += ["--lamq-experts", args.lamq_experts]
        if args.lamq_meta:
            cmd += ["--lamq-meta", args.lamq_meta]
        if args.lamq_experts and args.router_mode:
            cmd += ["--router-mode", args.router_mode]
        if args.max_seq:
            cmd += ["--max-seq", str(args.max_seq)]
        if args.kv:
            cmd += ["--kv", args.kv]
        if args.max_slots and args.max_slots > 1:
            cmd += ["--serve-batch", "--max-slots", str(args.max_slots)]
            backend_desc = f"zako (batch x{args.max_slots}, kv={args.kv})"
        else:
            cmd += ["--serve-stdin"]
            backend_desc = f"zako (kv={args.kv})"
    else:
        prec_flag = "--fp4" if args.fp4 else "--fp6"
        cmd, backend_desc = build_default_engine_cmd(
            repo_root=repo_root,
            models_dir=models_dir,
            track=args.track,
            prec_flag=prec_flag,
            max_seq=args.max_seq,
            kv_mode=args.kv,
            expert_profile=args.expert_profile,
            spec_mode=args.mode,
            dflash_path=args.dflash,
            vram_target_mib=args.vram_target_mib,
            model_dir_override=args.model_dir,
            model=args.model,
            ple_gguf=args.ple_gguf,
            lamq_experts=args.lamq_experts,
            lamq_meta=args.lamq_meta,
            router_mode=args.router_mode,
            max_slots=args.max_slots,
            max_tokens=args.max_tokens,
        )

    effective_reasoning = (
        args.reasoning_effort
        if args.reasoning_effort is not None
        else (
            resolved_spec.recommended_reasoning_effort
            if resolved_spec
            else (
                _model_registry.REASONING_EFFORT_SWIFT
                if (args.model and _model_registry._is_swift_name(args.model))
                else "high"
            )
        )
    )
    effective_model_id = (
        args.model_id
        if args.model_id
        else (resolved_spec.model_id if resolved_spec else DEFAULT_MODEL_ID)
    )
    model_aliases: List[str] = []
    for alias in (
        DEFAULT_MODEL_ID,
        resolved_spec.model_id if resolved_spec else None,
        args.model if (args.model and not Path(args.model).exists()) else None,
    ):
        if alias and alias != effective_model_id and alias not in model_aliases:
            model_aliases.append(alias)
    args.model_id = effective_model_id
    args.reasoning_effort = effective_reasoning

    effective_max_seq = args.max_seq or _extract_max_seq_from_cmd(cmd)
    idle_timeout_sec = max(0.0, float(args.idle_timeout or 0.0))
    effective_pin = bool(args.pin)
    effective_lazy_load = False if effective_pin else bool(args.lazy_load)
    effective_gpu_profile = (
        "gb10"
        if (args.track == "gb10" or detected_gpu_prof == "gb10" or resolved_track == "gb10")
        else detected_gpu_prof
    )
    worker = EngineWorker(
        cmd,
        default_mode=args.mode,
        auto_start=not effective_lazy_load,
        gpu_profile=effective_gpu_profile,
    )
    ctx = ServerContext(
        worker=worker,
        tokenizer=tokenizer,
        model_id=effective_model_id,
        default_reasoning_effort=effective_reasoning,
        default_max_tokens=args.max_tokens,
        backend_desc=backend_desc,
        sampling_preset=args.sampling_preset,
        default_sampling={
            "temperature": args.default_temperature,
            "think_temperature": args.think_temp,
            "top_p": args.default_top_p,
            "top_k": args.default_top_k,
            "min_p": args.default_min_p,
            "presence_penalty": args.default_presence_penalty,
            "repetition_penalty": args.default_repetition_penalty,
        },
        max_queue=args.max_queue,
        max_seq=effective_max_seq,
        model_aliases=model_aliases,
        resolved_track=resolved_track,
        resolved_family=resolved_spec.family if resolved_spec else None,
        resolved_weight_format=resolved_spec.weight_format if resolved_spec else None,
        idle_timeout_sec=idle_timeout_sec,
        lazy_load=effective_lazy_load,
        pin=effective_pin,
        evict_paths=_extract_weight_paths_from_cmd(cmd),
    )

    httpd = ZakoHTTPServer((args.host, args.port), make_handler(ctx))

    def handle_sig(signum: int, _frame: Any) -> None:
        print(f"\n[serve] Shutting down (signal {signum})...", flush=True)
        ctx.begin_shutdown()
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    ui_url = f"http://{args.host}:{args.port}"
    base_url = f"{ui_url}/v1"
    print(
        f"\n=== zako ready ===\n"
        f"  Chat UI  : {ui_url}\n"
        f"  API / v1 : {base_url}\n"
        f"  Model ID : {args.model_id}\n"
        f"  Backend  : {backend_desc}\n"
        f"  Mode     : {args.mode} · reasoning={args.reasoning_effort}\n"
        f"  Lifecycle: lazy_load={bool(args.lazy_load)} · idle_timeout={idle_timeout_sec:g}s\n",
        flush=True,
    )
    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(ui_url)).start()
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        worker.stop()


if __name__ == "__main__":
    main()
