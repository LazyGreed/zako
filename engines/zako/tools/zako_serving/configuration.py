"""Hardware detection, model selection and native engine command construction."""
from __future__ import annotations

from dataclasses import dataclass
import os
import re
import subprocess
from pathlib import Path
from typing import Mapping, Any, Dict, List, Optional, Tuple

import model_registry as _model_registry

DEFAULT_MAX_TOKENS = 32768
DEFAULT_QWEN4_MAX_CTX = 131072
DEFAULT_QWEN4_MAX_TOKENS = 32768
DEFAULT_GEMMA4_MAX_CTX = 65536
DEFAULT_GEMMA4_MAX_TOKENS = 8192
DEFAULT_MAX_SLOTS = 1
DEFAULT_THINKING_TOKEN_BUDGET = 65536


def resolve_default_thinking_token_budget(env: Optional[Mapping[str, str]] = None) -> int:
    """Resolve default thinking token budget from ZAKO_THINKING_TOKEN_BUDGET (0 = disabled)."""
    source = os.environ if env is None else env
    raw = source.get("ZAKO_THINKING_TOKEN_BUDGET")
    if raw is None or not str(raw).strip():
        return DEFAULT_THINKING_TOKEN_BUDGET
    try:
        val = int(str(raw).strip())
    except ValueError:
        return DEFAULT_THINKING_TOKEN_BUDGET
    return max(0, val)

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
        try:
            vram_mb = int(float(parts[1]))
        except ValueError:
            vram_mb = 0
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


def unify_sm120_core_enabled(env: Optional[Dict[str, str]] = None) -> bool:
    """Return True when sm_120a (RTX 5070 Ti 16 GB) should route to unified zako-core."""
    src = env if env is not None else os.environ
    raw = str(src.get("ZAKO_UNIFY_SM120_CORE", "")).strip().lower()
    return raw in {"1", "true", "yes", "on"}


def track_for_gpu_profile(gpu_profile: str, env: Optional[Dict[str, str]] = None) -> str:
    """Map canonical GPU profile to default backend track (sm_86->core, sm_120a->lamq14|core, gb10->gb10)."""
    prof = _model_registry.normalize_gpu_profile(gpu_profile)
    if prof == "gb10":
        return "gb10"
    if prof == "sm_120a":
        return "core" if unify_sm120_core_enabled(env) else "lamq14"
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
            base_id = "gemma-4-26b-a4b-it-nvfp4" if "nvfp4" in low else "gemma-4-26b-a4b-it"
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
            base_id = "gemma-4-26b-a4b-it-nvfp4" if ("nvfp4" in low or "nvfp4" in parent_low) else "gemma-4-26b-a4b-it"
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
    if raw in ("turbo4", "turbo3"):
        return raw
    raise ValueError(f"Unsupported Gemma 4 KV mode: {kv_mode!r} (supported: fp8, bf16, turbo4, turbo3)")


def _normalize_lamq14_kv(kv_mode: Optional[str]) -> str:
    raw = (kv_mode or "").strip().lower()
    if raw in ("", "auto", "q8_0", "int8"):
        return "q8_0"
    if raw in ("fp4", "nvfp4", "e2m1", "int4"):
        return "fp4"
    raise ValueError(f"Unsupported LAMQ14 KV mode: {kv_mode!r} (supported: q8_0, int8, fp4, nvfp4, e2m1, int4)")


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


def _resolve_gemma4_vision_path(raw: Optional[str]) -> Optional[str]:
    if raw is None or not str(raw).strip():
        return None
    p = Path(str(raw).strip())
    if p.is_file():
        if p.suffix.lower() == ".g4vis":
            return str(p)
        raise FileNotFoundError(
            f"Invalid Gemma 4 vision file: {raw!r} (expected .g4vis file)"
        )
    if p.is_dir():
        pref = p / "gemma4_vision.g4vis"
        if pref.is_file():
            return str(pref)
        cands = sorted(p.glob("*.g4vis"))
        if cands:
            return str(cands[0])
        raise FileNotFoundError(
            f"No .g4vis vision file found in directory: {raw!r}"
        )
    raise FileNotFoundError(
        f"Gemma 4 vision path does not exist: {raw!r}"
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
            if prof == "sm_120a" and unify_sm120_core_enabled(env):
                core_cands = [s for s in discovered if s.weight_format in ("q4iq_core", "gguf")]
                spec = _model_registry.select_default_model(core_cands, prof) if core_cands else _model_registry.select_default_model(discovered, prof)
            else:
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
        resolved_track = track_for_gpu_profile(prof, env=env)
        if prof == "sm_120a" and resolved_track == "core" and spec is not None and spec.weight_format == "lamq14":
            resolved_track = "lamq14"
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
    vision_path: Optional[str] = None,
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
        seq = max_seq or DEFAULT_GEMMA4_MAX_CTX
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
        vis = _resolve_gemma4_vision_path(vision_path)
        cmd = [str(binary), "--model", model_target]
        if df:
            cmd.extend(["--assistant", df])
        if vis:
            cmd.extend(["--vision", vis])
        cmd.extend(["--max-seq", str(seq), "--kv", kv])
        if max_slots and max_slots > 1:
            gemma_slots = max(2, min(4, int(max_slots)))
            cmd.extend(["--serve-batch", "--max-slots", str(gemma_slots)])
            batch_label = f"batch x{gemma_slots}, "
        else:
            cmd.append("--serve-stdin")
            batch_label = ""
        model_label = f"{resolved_spec.model_id}, " if resolved_spec else ""
        desc = f"gemma4 ({model_label}{batch_label}kv={kv}, max_seq={seq}, gpu={gpu_name or 'CUDA'})"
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
        seq = max_seq or DEFAULT_QWEN4_MAX_CTX
        kv = _normalize_lamq14_kv(kv_mode)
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
            "--kv", kv,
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
            f"{effective_track} ({model_label}{arch_label}, kv={kv}, spec={eff_spec}, max_seq={seq}, "
            f"vram_target={vram_target_mib:g}MiB, gpu={gpu_name or ('GB10' if effective_track == 'gb10' else 'Blackwell')})"
        )
        return cmd, desc

    if effective_track == "nvfp4":
        binary = nvfp4_bin
        if not binary.exists():
            raise FileNotFoundError(f"Engine binary not found: {binary}. Run deploy.sh / deploy.ps1 first.")
        seq = max_seq or DEFAULT_QWEN4_MAX_CTX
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
        seq = max_seq or DEFAULT_QWEN4_MAX_CTX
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
        if not is_gb10_profile and vram_target_mib and vram_target_mib > 0 and (gpu_profile == "sm_120a" or abs(float(vram_target_mib) - 12350.0) > 1e-6):
            cmd.extend(["--vram-budget", str(int(round(float(vram_target_mib))))])
        if is_gb10_profile:
            eff_max_new = max_tokens or DEFAULT_MAX_TOKENS
            cmd.extend(["--max-new", str(eff_max_new)])
        prof = expert_profile
        if not prof and 0 < vram_mb < 20000:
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
    seq = max_seq or DEFAULT_QWEN4_MAX_CTX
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


@dataclass(frozen=True)
class AuthConfig:
    """Resolved CLI / environment settings for API key access control."""

    db_path: Optional[str] = None
    require_auth: Optional[bool] = None
    bootstrap_admin_key: Optional[str] = None


def resolve_auth_config(
    *,
    auth_db: Optional[str] = None,
    require_auth: Optional[bool] = None,
    admin_key: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> AuthConfig:
    """Resolve access-control settings with precedence: CLI > env > defaults."""
    environ = os.environ if env is None else env
    db = auth_db if auth_db is not None else (environ.get("ZAKO_AUTH_DB") or None)
    key = admin_key if admin_key is not None else (environ.get("ZAKO_ADMIN_KEY") or None)
    req: Optional[bool]
    if require_auth is not None:
        req = bool(require_auth)
    else:
        raw = environ.get("ZAKO_AUTH_ENABLED")
        if raw is None or raw.strip() == "":
            req = None
        else:
            req = raw.strip().lower() in ("1", "true", "yes", "on")
    return AuthConfig(db_path=db, require_auth=req, bootstrap_admin_key=key)
