#!/usr/bin/env python3
"""Unified multi-model & hardware auto-discovery registry for zako.

Supports stock Qwen4-35B-A3B and Swift-Qwen4-35B-A3B across weight formats
(LAMQ14, Q4_K_M / .q4iq core + optional LAMQ-5.3 hot experts, GGUF Q4_K_M /
GSQ-RCO, IQ3_XXS, NVFP4) and hardware profiles (sm_86, sm_120a, gb10).

Pure Python stdlib, CPU-only, zero GPU side effects.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


FAMILY_QWEN4 = "qwen4-35b-a3b"
FAMILY_SWIFT = "swift-qwen4-35b-a3b"
FAMILY_GEMMA4 = "gemma4-26b-a4b"

QWEN4_CANONICAL_ID = "qwen4-35b-a3b"
QWEN4_DEFAULT_MAX_CTX = 131072
QWEN4_DEFAULT_MAX_TOKENS = 32768
QWEN4_DEFAULT_MAX_SLOTS = 1

GEMMA4_CANONICAL_ID = "gemma-4-26b-a4b-it"
GEMMA4_DEFAULT_MAX_CTX = 65536
GEMMA4_DEFAULT_MAX_TOKENS = 8192
GEMMA4_DEFAULT_MAX_SLOTS = 1
GEMMA4_DEFAULT_KV_MODE = "fp8"
GEMMA4_DEFAULT_QUANT = "G4FP4"

GEMMA4_12B_CANONICAL_ID = "gemma-4-12b-it"
GEMMA4_12B_DEFAULT_MAX_CTX = 131072
GEMMA4_12B_DEFAULT_MAX_TOKENS = 32768

REASONING_EFFORT_STOCK = "high"
REASONING_EFFORT_SWIFT = "xhigh"
REASONING_EFFORT_GEMMA4 = "off"

GEMMA4_DEFAULT_SAMPLING: Dict[str, Any] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repetition_penalty": 1.08,
}

QWEN4_THINKING_SAMPLING: Dict[str, Any] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.05,
    "presence_penalty": 1.5,
    "frequency_penalty": 0.0,
    "repetition_penalty": 1.0,
}
QWEN4_NON_THINKING_SAMPLING: Dict[str, Any] = {
    "temperature": 0.7,
    "top_p": 0.80,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "frequency_penalty": 0.0,
    "repetition_penalty": 1.0,
}
GREEDY_SAMPLING: Dict[str, Any] = {
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repetition_penalty": 1.0,
}


def default_sampling_for_mode(is_thinking: bool = True) -> Dict[str, Any]:
    """Return canonical Qwen4 sampling defaults for Thinking ON vs Thinking OFF."""
    return dict(QWEN4_THINKING_SAMPLING if is_thinking else QWEN4_NON_THINKING_SAMPLING)

_TOKENIZER_SENTINELS = ("tokenizer.json", "tokenizer_config.json")
_LAMQ_SENTINELS = (
    "manifest.json",
    "embed_packed.safetensors",
    "head_packed.safetensors",
    "config.json",
)


@dataclass
class ModelSpec:
    """Canonical descriptor for a locally discovered zako model pack."""

    model_id: str
    family: str
    weight_format: str
    recommended_track: str
    model_dir: Optional[str] = None
    model_file: Optional[str] = None
    ple_gguf: Optional[str] = None
    lamq_hot_dir: Optional[str] = None
    tokenizer_dir: Optional[str] = None
    default_dflash: Optional[str] = None
    recommended_reasoning_effort: str = REASONING_EFFORT_STOCK

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def normalize_gpu_profile(gpu_profile: Optional[str]) -> str:
    """Normalize hardware profile aliases to canonical keys: sm_86, sm_120a, gb10, auto."""
    raw = (gpu_profile or "").strip().lower().replace("-", "_")
    if not raw or raw == "auto":
        return "auto"
    if raw in {"sm_86", "sm86", "ampere", "rtx3050", "rtx_3050", "centurion"}:
        return "sm_86"
    if raw in {
        "sm_120a",
        "sm_120",
        "sm120a",
        "sm120",
        "blackwell",
        "rtx5070ti",
        "rtx_5070_ti",
        "5070ti",
    }:
        return "sm_120a"
    if raw in {"gb10", "sm_121", "sm121", "dgx_spark", "dgxspark", "spark"}:
        return "gb10"
    return raw


def _is_dflash_name(name: str) -> bool:
    return "dflash" in name.lower()


def _is_swift_name(name: str) -> bool:
    low = name.lower()
    return "swift" in low


def _is_gemma4_name(name: str) -> bool:
    low = name.lower()
    return "gemma-4" in low or "gemma4" in low


def _is_gemma4_12b_name(name: str) -> bool:
    low = name.lower()
    return _is_gemma4_name(low) and "12b" in low


def _is_gemma4_assistant_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    low = path.name.lower()
    if _is_gemma4_name(low) and "assistant" in low:
        return True
    cfg = path / "config.json"
    if cfg.is_file():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("model_type") == "gemma4_assistant":
                return True
        except Exception:
            pass
    return False


def _find_gemma4_assistant_drafter(
    models_dir: Path,
    model_spec: Optional[ModelSpec] = None,
) -> Optional[str]:
    """Locate a Gemma 4 assistant drafter (e.g. models/Gemma-4-26B-A4B-IT-Assistant)."""
    search_roots: List[Path] = []
    if model_spec is not None and model_spec.model_dir:
        search_roots.append(Path(model_spec.model_dir))
    if models_dir.is_dir():
        search_roots.append(models_dir)

    candidates: List[Path] = []
    seen: set[str] = set()
    for root in search_roots:
        if not root.is_dir():
            continue
        try:
            entries = sorted(root.iterdir())
        except OSError:
            continue
        for child in entries:
            if _is_gemma4_assistant_dir(child):
                has_weights = any(
                    f.is_file() and f.suffix.lower() in {".g4fp4", ".safetensors", ".bin"}
                    for f in child.iterdir()
                )
                if not has_weights:
                    continue
                key = str(child.resolve()) if child.exists() else str(child)
                if key not in seen:
                    seen.add(key)
                    candidates.append(child)
            elif child.is_file() and _is_gemma4_name(child.name) and "assistant" in child.name.lower():
                if child.suffix.lower() in {".g4fp4", ".safetensors", ".bin"}:
                    key = str(child.resolve()) if child.exists() else str(child)
                    if key not in seen:
                        seen.add(key)
                        candidates.append(child)

    if not candidates:
        return None

    def _prio(p: Path) -> Tuple[int, str]:
        low = p.name.lower()
        if p.is_dir() and (p / "model.safetensors").is_file():
            return (0 if "26b" in low else 1, low)
        if p.is_file() and p.suffix.lower() == ".g4fp4":
            return (0, low)
        return (2, low)

    return str(min(candidates, key=_prio))


def _is_lamq53_hot_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    low = path.name.lower()
    if "lookatmyquant" in low and ("5.3" in low or "5_3" in low or "13.5" in low):
        return True
    if (path / "lamq_experts.bin").is_file() and (path / "lamq_meta.bin").is_file():
        # Distinguish hot-expert overlay from standalone LAMQ14 packs.
        if "14" not in low and "lamq14" not in low:
            return True
    return False


def _is_lamq14_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    if _is_lamq53_hot_dir(path):
        return False
    low = path.name.lower()
    name_matches = (
        "lamq14" in low
        or ("lookatmyquant" in low and "14" in low)
        or ("lamq" in low and "14" in low)
    )
    if not name_matches:
        return False
    # Require at least one weight/manifest/config file so empty dirs are skipped.
    try:
        entries = list(path.iterdir())
    except OSError:
        return False
    if not entries:
        return False
    for child in entries:
        cname = child.name.lower()
        if cname.endswith(".safetensors") or cname.endswith(".bin") or cname in _LAMQ_SENTINELS:
            return True
    return False


def _has_tokenizer(path: Path) -> bool:
    if not path.is_dir():
        return False
    return any((path / sentinel).is_file() for sentinel in _TOKENIZER_SENTINELS)


def _find_lamq_hot_dir(models_dir: Path) -> Optional[Path]:
    if not models_dir.is_dir():
        return None
    candidates: List[Path] = []
    for child in sorted(models_dir.iterdir()):
        if _is_lamq53_hot_dir(child):
            candidates.append(child)
    if not candidates:
        return None
    # Prefer one that explicitly contains packed lamq_experts.bin
    for cand in candidates:
        if (cand / "lamq_experts.bin").is_file():
            return cand
    return candidates[0]


def _find_tokenizer_dir(
    primary_dir: Optional[Path],
    models_dir: Path,
    family: str,
) -> Optional[str]:
    if primary_dir is not None and primary_dir.is_dir():
        if _has_tokenizer(primary_dir):
            return str(primary_dir)
        sub_tok = primary_dir / "tokenizer"
        if _has_tokenizer(sub_tok):
            return str(sub_tok)

    if not models_dir.is_dir():
        return None

    # Preferred fallback directories in models_dir
    if family == FAMILY_GEMMA4:
        preferred_names = [
            "Gemma-4-26B-A4B-IT-NVFP4",
            "Gemma-4-26B-A4B-IT",
            "Gemma-4-12B-IT-NVFP4",
            "Gemma-4-12B-IT",
            "Gemma-4-26B-A4B-IT-Assistant",
        ]
    elif family == FAMILY_SWIFT:
        preferred_names = [
            "Swift-Qwen4-35B-A3B",
            "Qwen4-35B-A3B-Cyber-Q4_K_M",
            "Qwen4-35B-A3B-LookAtMyQuant-14.7GB",
            "LookAtMyQuant-5.3-13.5GB",
        ]
    else:
        preferred_names = [
            "Qwen4-35B-A3B-Cyber-Q4_K_M",
            "Qwen4-35B-A3B-LookAtMyQuant-14.7GB",
            "LookAtMyQuant-5.3-13.5GB",
            "Cyber-Q4_K_M",
        ]
    for name in preferred_names:
        cand = models_dir / name
        if _has_tokenizer(cand):
            return str(cand)
        if _has_tokenizer(cand / "tokenizer"):
            return str(cand / "tokenizer")

    for child in sorted(models_dir.iterdir()):
        if not child.is_dir() or _is_dflash_name(child.name):
            continue
        if family == FAMILY_GEMMA4 and not _is_gemma4_name(child.name):
            continue
        if family != FAMILY_GEMMA4 and _is_gemma4_name(child.name):
            continue
        if _has_tokenizer(child):
            return str(child)
        if _has_tokenizer(child / "tokenizer"):
            return str(child / "tokenizer")
    return None


def _collect_local_drafters(
    models_dir: Path,
    model_spec: Optional[ModelSpec] = None,
) -> List[Path]:
    """Collect candidate drafter files (.q4iq, .q4b) under models_dir and model_spec.model_dir."""
    found: List[Path] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        if not p.is_file():
            return
        if not _is_dflash_name(p.name):
            return
        if p.suffix.lower() not in {".q4iq", ".q4b"}:
            return
        key = str(p.resolve()) if p.exists() else str(p)
        if key not in seen:
            seen.add(key)
            found.append(p)

    search_dirs: List[Path] = []
    if model_spec is not None and model_spec.model_dir:
        search_dirs.append(Path(model_spec.model_dir))
    if models_dir.is_dir():
        search_dirs.append(models_dir / "DFlash2")
        search_dirs.append(models_dir)
        for child in sorted(models_dir.iterdir()):
            if child.is_dir():
                search_dirs.append(child)

    for d in search_dirs:
        if not d.is_dir():
            continue
        try:
            for item in sorted(d.iterdir()):
                _add(item)
        except OSError:
            continue

    return found


def _drafter_dir_priority(path: Path, model_spec: Optional[ModelSpec], models_dir: Path) -> int:
    """Tie-breaker favoring drafters in the model's own dir or models_dir/DFlash2."""
    parent = path.parent
    if model_spec and model_spec.model_dir and parent == Path(model_spec.model_dir):
        return 0
    if parent == models_dir / "DFlash2":
        return 1
    if _is_dflash_name(parent.name):
        return 2
    return 3


def _version_rank(filename: str) -> int:
    """Extract descending version bonus (e.g. v4 -> -4, v3 -> -3) for sorting."""
    m = re.search(r"v(\d+)", filename.lower())
    return -int(m.group(1)) if m else 0


def resolve_best_drafter(
    models_dir: Union[Path, str],
    track: str,
    model_spec: Optional[ModelSpec],
    explicit_dflash: str = "",
    env_dflash: str = "",
) -> Optional[str]:
    """Resolve the best drafter path with strict precedence.

    Precedence:
      1. explicit_dflash (non-empty)
      2. env_dflash (non-empty)
      3. Target-matched best local drafter in models_dir:
         - swift (family starts with 'swift' or track == 'swift'):
             swift-matched drafter > dflash2_m4_coding_v4.q4iq > v3 > dflash2_q4.q4iq
         - lamq14:
             dflash2_m4_coding_v4.q4iq > dflash2_m4_coding_v3.q4iq > dflash2_q4.q4iq
         - core / iq3_xxs:
             q4km-matched drafter > dflash2_q4.q4iq > v4 > v3
         - nvfp4:
             dflash2*.q4b > dflash2_q4.q4iq
    """
    if isinstance(explicit_dflash, str) and explicit_dflash.strip():
        return explicit_dflash.strip()
    if isinstance(env_dflash, str) and env_dflash.strip():
        return env_dflash.strip()

    models_path = Path(models_dir)
    norm_track = (track or "").strip().lower()
    is_gemma4 = (
        norm_track == "gemma4"
        or (model_spec is not None and model_spec.family == FAMILY_GEMMA4)
        or (model_spec is not None and _is_gemma4_name(model_spec.model_id))
    )
    if is_gemma4:
        return _find_gemma4_assistant_drafter(models_path, model_spec)

    candidates = _collect_local_drafters(models_path, model_spec)
    if not candidates:
        return None

    is_swift = (
        norm_track == "swift"
        or (model_spec is not None and _is_swift_name(model_spec.family))
        or (model_spec is not None and _is_swift_name(model_spec.model_id))
    )

    def _score(p: Path) -> Tuple[int, int, int, str]:
        name = p.name.lower()
        ext = p.suffix.lower()
        dir_prio = _drafter_dir_priority(p, model_spec, models_path)
        ver = _version_rank(name)

        is_swift_df = "swift" in name
        is_q4km_df = ("q4km" in name) or ("q4_k_m" in name) or ("cyber" in name)
        is_v4 = name == "dflash2_m4_coding_v4.q4iq" or ("m4_coding_v4" in name and ext == ".q4iq")
        is_v3 = name == "dflash2_m4_coding_v3.q4iq" or ("m4_coding_v3" in name and ext == ".q4iq")
        is_q4_base = name == "dflash2_q4.q4iq"

        if norm_track == "nvfp4":
            if ext == ".q4b":
                tier = 0 if name == "dflash2.q4b" else 1
            elif is_q4_base:
                tier = 2
            else:
                tier = 3
            return (tier, dir_prio, ver, name)

        if is_swift:
            if is_swift_df and ext == ".q4iq":
                tier = 0
            elif is_v4:
                tier = 1
            elif is_v3:
                tier = 2
            elif is_q4_base:
                tier = 3
            elif ext == ".q4iq":
                tier = 4
            else:
                tier = 5
            return (tier, ver, dir_prio, name)

        if norm_track == "lamq14":
            if is_v4:
                tier = 0
            elif is_v3:
                tier = 1
            elif is_q4_base:
                tier = 2
            elif ext == ".q4iq" and not is_swift_df:
                tier = 3
            else:
                tier = 4
            return (tier, dir_prio, ver, name)

        # core / iq3_xxs / default
        if is_q4km_df and ext == ".q4iq" and not is_swift_df:
            tier = 0
        elif is_q4_base:
            tier = 1
        elif is_v4:
            tier = 2
        elif is_v3:
            tier = 3
        elif ext == ".q4iq" and not is_swift_df:
            tier = 4
        else:
            tier = 5
        return (tier, dir_prio, ver, name)

    best = min(candidates, key=_score)
    return str(best)


def _find_non_dflash_files(directory: Path, suffix: str) -> List[Path]:
    out: List[Path] = []
    try:
        for child in sorted(directory.iterdir()):
            if child.is_file() and child.suffix.lower() == suffix and not _is_dflash_name(child.name):
                out.append(child)
    except OSError:
        return []
    return out


def _find_ple_gguf_files(directory: Path) -> List[Path]:
    """Find candidate PLE/engram GGUF files (*.gguf and *engram*.gguf*) excluding dflash."""
    out: List[Path] = []
    try:
        for child in sorted(directory.iterdir()):
            if not child.is_file() or _is_dflash_name(child.name):
                continue
            low = child.name.lower()
            if child.suffix.lower() == ".gguf" or ("engram" in low and ".gguf" in low):
                out.append(child)
    except OSError:
        return []
    return out


def _pick_primary_q4iq(q4iq_files: Sequence[Path], is_swift: bool = False) -> Path:
    if is_swift:
        for f in q4iq_files:
            if "swift" in f.name.lower():
                return f
    return q4iq_files[0]


def _pick_ple_gguf(gguf_files: Sequence[Path]) -> Optional[str]:
    if not gguf_files:
        return None
    # 1. Prefer explicit engram / ngram / PLE-named GGUF (*engram*.gguf*, *ngram*, *ple*).
    for f in gguf_files:
        low = f.name.lower()
        if "engram" in low or "ngram" in low or "ple" in low:
            return str(f)
    # 2. Prefer split-GGUF shard 2 (*-00002-of-00002.gguf) where PLE/engram tables live.
    for f in gguf_files:
        if f.name.lower().endswith("-00002-of-00002.gguf"):
            return str(f)
    return str(gguf_files[0])


def _make_unique_model_id(base_id: str, used: set[str], hint: str = "") -> str:
    if base_id not in used:
        used.add(base_id)
        return base_id
    if hint:
        slug = re.sub(r"[^a-z0-9]+", "-", hint.lower()).strip("-")
        if slug and f"{base_id}-{slug}" not in used:
            cid = f"{base_id}-{slug}"
            used.add(cid)
            return cid
    idx = 2
    while f"{base_id}-{idx}" in used:
        idx += 1
    cid = f"{base_id}-{idx}"
    used.add(cid)
    return cid


def _classify_swift_gguf_id(name: str) -> str:
    low = name.lower()
    if "gsq" in low or "rco" in low:
        return "swift-qwen4-35b-a3b-gsq-rco"
    if "q5_k_m" in low or "q5km" in low:
        return "swift-qwen4-35b-a3b-q5km"
    if "q4_k_xl" in low or "q4kxl" in low:
        return "swift-qwen4-35b-a3b-q4kxl"
    if "q4_k_m" in low or "q4km" in low:
        return "swift-qwen4-35b-a3b-q4km"
    return "swift-qwen4-35b-a3b-gguf"


def _model_rank_key(spec: ModelSpec, gpu_profile: str) -> Tuple[int, int, str]:
    """Compute deterministic selection rank for a ModelSpec on a given GPU profile."""
    prof = normalize_gpu_profile(gpu_profile)
    is_swift = spec.family == FAMILY_SWIFT
    fmt = spec.weight_format

    if prof == "sm_120a":
        # Blackwell sm_120a: LAMQ14 / Swift-LAMQ14 first, then nvfp4, core q4iq, gguf, iq3_xxs.
        if fmt == "lamq14":
            tier = 0 if not is_swift else 1
        elif fmt == "nvfp4":
            tier = 2
        elif fmt == "q4iq_core":
            tier = 3 if not is_swift else 4
        elif fmt == "gguf":
            tier = 5
        elif fmt == "iq3_xxs":
            tier = 6
        else:
            tier = 7
    elif prof == "gb10":
        # GB10 (sm_121): LAMQ14 / Swift-LAMQ14 when present, else Swift .q4iq core first.
        if fmt == "lamq14":
            tier = 0 if not is_swift else 1
        elif fmt == "q4iq_core":
            tier = 2 if is_swift else 3
        elif fmt == "nvfp4":
            tier = 4
        elif fmt in ("g4fp4", "gemma4_nvfp4", "gemma4_safetensors"):
            tier = 5 if fmt == "g4fp4" else 6
        elif fmt == "gguf":
            tier = 7 if is_swift else 8
        elif fmt == "iq3_xxs":
            tier = 9
        else:
            tier = 10
    elif prof == "sm_86":
        # Ampere 6GB (RTX 3050): core Q4_K_M / Swift-Q4_K_M first, then Swift GGUF, iq3_xxs, lamq14, nvfp4.
        if fmt == "q4iq_core":
            tier = 0 if not is_swift else 1
        elif fmt == "gguf":
            tier = 2 if "q4km" in spec.model_id else 3
        elif fmt == "iq3_xxs":
            tier = 4
        elif fmt == "lamq14":
            tier = 5 if not is_swift else 6
        elif fmt == "nvfp4":
            tier = 7
        else:
            tier = 8
    else:
        # Generic auto fallback: prefer lamq14 > core q4iq > gguf > iq3_xxs > nvfp4.
        if fmt == "lamq14":
            tier = 0 if not is_swift else 1
        elif fmt == "q4iq_core":
            tier = 2 if not is_swift else 3
        elif fmt == "gguf":
            tier = 4
        elif fmt == "iq3_xxs":
            tier = 5
        elif fmt == "nvfp4":
            tier = 6
        else:
            tier = 7

    # Slight preference for models that already have a hot-expert overlay or drafter.
    has_dflash = 0 if spec.default_dflash else 1
    return (tier, has_dflash, spec.model_id)


def discover_models(
    models_dir: Union[Path, str],
    gpu_profile: str = "auto",
) -> List[ModelSpec]:
    """Scan models_dir and return all discovered ModelSpec entries sorted by GPU fit."""
    root = Path(models_dir)
    if not root.is_dir():
        return []

    lamq_hot_path = _find_lamq_hot_dir(root)
    lamq_hot_str = str(lamq_hot_path) if lamq_hot_path is not None else None

    specs: List[ModelSpec] = []
    used_ids: set[str] = set()

    for entry in sorted(root.iterdir()):
        name = entry.name
        low = name.lower()

        if name.startswith(".") or _is_dflash_name(name):
            continue

        # --- Top-level standalone weight files (.g4fp4 / Swift .q4iq / .gguf) ---
        if entry.is_file():
            ext = entry.suffix.lower()
            if ext == ".g4fp4" and "assistant" not in low:
                if "12b" in low:
                    base_id = "gemma-4-12b-it-nvfp4" if "nvfp4" in low else GEMMA4_12B_CANONICAL_ID
                else:
                    base_id = "gemma-4-26b-a4b-it-nvfp4" if "nvfp4" in low else GEMMA4_CANONICAL_ID
                mid = _make_unique_model_id(base_id, used_ids, entry.stem)
                specs.append(
                    ModelSpec(
                        model_id=mid,
                        family=FAMILY_GEMMA4,
                        weight_format="g4fp4",
                        recommended_track="gemma4",
                        model_dir=str(root),
                        model_file=str(entry),
                        tokenizer_dir=_find_tokenizer_dir(None, root, FAMILY_GEMMA4),
                        recommended_reasoning_effort=REASONING_EFFORT_GEMMA4,
                    )
                )
                continue
            if not _is_swift_name(name):
                continue
            if ext == ".q4iq":
                mid = _make_unique_model_id("swift-qwen4-35b-a3b-q4iq", used_ids, entry.stem)
                specs.append(
                    ModelSpec(
                        model_id=mid,
                        family=FAMILY_SWIFT,
                        weight_format="q4iq_core",
                        recommended_track="core",
                        model_dir=str(root),
                        model_file=str(entry),
                        tokenizer_dir=_find_tokenizer_dir(None, root, FAMILY_SWIFT),
                        recommended_reasoning_effort=REASONING_EFFORT_SWIFT,
                    )
                )
            elif ext == ".gguf":
                base_id = _classify_swift_gguf_id(name)
                mid = _make_unique_model_id(base_id, used_ids, entry.stem)
                specs.append(
                    ModelSpec(
                        model_id=mid,
                        family=FAMILY_SWIFT,
                        weight_format="gguf",
                        recommended_track="core",
                        model_dir=str(root),
                        model_file=str(entry),
                        ple_gguf=str(entry),
                        tokenizer_dir=_find_tokenizer_dir(None, root, FAMILY_SWIFT),
                        recommended_reasoning_effort=REASONING_EFFORT_SWIFT,
                    )
                )
            continue

        if not entry.is_dir():
            continue

        # Skip LAMQ-5.3 hot-expert overlay and Gemma 4 assistant drafter (attached, not standalone).
        if _is_lamq53_hot_dir(entry) or _is_gemma4_assistant_dir(entry):
            continue

        # --- 0. Gemma 4 directories (.g4fp4 / model.safetensors) ---
        if _is_gemma4_name(name):
            g4fp4_files = _find_non_dflash_files(entry, ".g4fp4")
            st_files = _find_non_dflash_files(entry, ".safetensors")
            if "12b" in low:
                base_id = "gemma-4-12b-it-nvfp4" if "nvfp4" in low else GEMMA4_12B_CANONICAL_ID
            else:
                base_id = "gemma-4-26b-a4b-it-nvfp4" if "nvfp4" in low else GEMMA4_CANONICAL_ID
            if g4fp4_files:
                mid = _make_unique_model_id(base_id, used_ids, name)
                specs.append(
                    ModelSpec(
                        model_id=mid,
                        family=FAMILY_GEMMA4,
                        weight_format="g4fp4",
                        recommended_track="gemma4",
                        model_dir=str(entry),
                        model_file=str(g4fp4_files[0]),
                        tokenizer_dir=_find_tokenizer_dir(entry, root, FAMILY_GEMMA4),
                        recommended_reasoning_effort=REASONING_EFFORT_GEMMA4,
                    )
                )
            elif st_files:
                primary_st = entry / "model.safetensors"
                chosen_st = primary_st if primary_st.is_file() else st_files[0]
                fmt = "gemma4_nvfp4" if "nvfp4" in low else "gemma4_safetensors"
                mid = _make_unique_model_id(base_id, used_ids, name)
                specs.append(
                    ModelSpec(
                        model_id=mid,
                        family=FAMILY_GEMMA4,
                        weight_format=fmt,
                        recommended_track="gemma4",
                        model_dir=str(entry),
                        model_file=str(chosen_st),
                        tokenizer_dir=_find_tokenizer_dir(entry, root, FAMILY_GEMMA4),
                        recommended_reasoning_effort=REASONING_EFFORT_GEMMA4,
                    )
                )
            continue

        q4iq_files = _find_non_dflash_files(entry, ".q4iq")
        gguf_files = _find_ple_gguf_files(entry)
        q4b_files = _find_non_dflash_files(entry, ".q4b")

        # --- 1. Swift-Qwen4-35B-A3B* directories ---
        if _is_swift_name(name):
            if _is_lamq14_dir(entry):
                mid = _make_unique_model_id("swift-qwen4-35b-a3b-lamq14", used_ids, name)
                specs.append(
                    ModelSpec(
                        model_id=mid,
                        family=FAMILY_SWIFT,
                        weight_format="lamq14",
                        recommended_track="lamq14",
                        model_dir=str(entry),
                        tokenizer_dir=_find_tokenizer_dir(entry, root, FAMILY_SWIFT),
                        recommended_reasoning_effort=REASONING_EFFORT_SWIFT,
                    )
                )
            elif q4iq_files:
                primary_q4iq = _pick_primary_q4iq(q4iq_files, is_swift=True)
                mid = _make_unique_model_id("swift-qwen4-35b-a3b-q4iq", used_ids, name)
                specs.append(
                    ModelSpec(
                        model_id=mid,
                        family=FAMILY_SWIFT,
                        weight_format="q4iq_core",
                        recommended_track="core",
                        model_dir=str(entry),
                        model_file=str(primary_q4iq),
                        ple_gguf=_pick_ple_gguf(gguf_files),
                        tokenizer_dir=_find_tokenizer_dir(entry, root, FAMILY_SWIFT),
                        recommended_reasoning_effort=REASONING_EFFORT_SWIFT,
                    )
                )
            elif gguf_files:
                base_id = _classify_swift_gguf_id(f"{name} {gguf_files[0].name}")
                mid = _make_unique_model_id(base_id, used_ids, name)
                specs.append(
                    ModelSpec(
                        model_id=mid,
                        family=FAMILY_SWIFT,
                        weight_format="gguf",
                        recommended_track="core",
                        model_dir=str(entry),
                        model_file=str(gguf_files[0]),
                        ple_gguf=_pick_ple_gguf(gguf_files),
                        tokenizer_dir=_find_tokenizer_dir(entry, root, FAMILY_SWIFT),
                        recommended_reasoning_effort=REASONING_EFFORT_SWIFT,
                    )
                )
            continue

        # --- 2. Stock Qwen4 LAMQ14 directories ---
        if _is_lamq14_dir(entry):
            mid = _make_unique_model_id("qwen4-35b-a3b-lamq14", used_ids, name)
            specs.append(
                ModelSpec(
                    model_id=mid,
                    family=FAMILY_QWEN4,
                    weight_format="lamq14",
                    recommended_track="lamq14",
                    model_dir=str(entry),
                    tokenizer_dir=_find_tokenizer_dir(entry, root, FAMILY_QWEN4),
                    recommended_reasoning_effort=REASONING_EFFORT_STOCK,
                )
            )
            continue

        # --- 3. NVFP4 packs ---
        if "nvfp4" in low and q4b_files:
            mid = _make_unique_model_id("qwen4-35b-a3b-nvfp4", used_ids, name)
            specs.append(
                ModelSpec(
                    model_id=mid,
                    family=FAMILY_QWEN4,
                    weight_format="nvfp4",
                    recommended_track="nvfp4",
                    model_dir=str(entry),
                    model_file=str(q4b_files[0]),
                    tokenizer_dir=_find_tokenizer_dir(entry, root, FAMILY_QWEN4),
                    recommended_reasoning_effort=REASONING_EFFORT_STOCK,
                )
            )
            continue

        # --- 4. IQ3_XXS packs ---
        if ("iq3_xxs" in low or "iq3-xxs" in low) and q4iq_files:
            mid = _make_unique_model_id("qwen4-35b-a3b-iq3-xxs", used_ids, name)
            specs.append(
                ModelSpec(
                    model_id=mid,
                    family=FAMILY_QWEN4,
                    weight_format="iq3_xxs",
                    recommended_track="iq3_xxs",
                    model_dir=str(entry),
                    model_file=str(q4iq_files[0]),
                    ple_gguf=_pick_ple_gguf(gguf_files),
                    tokenizer_dir=_find_tokenizer_dir(entry, root, FAMILY_QWEN4),
                    recommended_reasoning_effort=REASONING_EFFORT_STOCK,
                )
            )
            continue

        # --- 5. Cyber-Q4_K_M / Core .q4iq packs ---
        if q4iq_files:
            base_id = (
                "qwen4-35b-a3b-cyber-q4km"
                if ("cyber" in low or "q4_k_m" in low or "q4km" in low)
                else "qwen4-35b-a3b-core"
            )
            mid = _make_unique_model_id(base_id, used_ids, name)
            specs.append(
                ModelSpec(
                    model_id=mid,
                    family=FAMILY_QWEN4,
                    weight_format="q4iq_core",
                    recommended_track="core",
                    model_dir=str(entry),
                    model_file=str(q4iq_files[0]),
                    ple_gguf=_pick_ple_gguf(gguf_files),
                    lamq_hot_dir=lamq_hot_str,
                    tokenizer_dir=_find_tokenizer_dir(entry, root, FAMILY_QWEN4),
                    recommended_reasoning_effort=REASONING_EFFORT_STOCK,
                )
            )
            continue

    # Populate default_dflash for every discovered model.
    for spec in specs:
        spec.default_dflash = resolve_best_drafter(
            models_dir=root,
            track=spec.recommended_track,
            model_spec=spec,
        )

    specs.sort(key=lambda s: _model_rank_key(s, gpu_profile))
    return specs


def select_default_model(
    models: Sequence[ModelSpec],
    gpu_profile: str,
) -> Optional[ModelSpec]:
    """Select the optimal installed model for the given GPU profile."""
    if not models:
        return None
    return min(models, key=lambda s: _model_rank_key(s, gpu_profile))


def _build_cli_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Discover locally installed zako models and optimal drafters."
    )
    ap.add_argument(
        "--models-dir",
        default="models",
        help="Path to the models directory to scan (default: models).",
    )
    ap.add_argument(
        "--gpu-profile",
        default="auto",
        help="Target GPU profile: sm_86, sm_120a, gb10, or auto (default: auto).",
    )
    ap.add_argument(
        "--explicit-dflash",
        default="",
        help="Optional explicit drafter override path.",
    )
    ap.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = _build_cli_parser()
    args = ap.parse_args(argv)

    models_dir = Path(args.models_dir)
    gpu_profile = normalize_gpu_profile(args.gpu_profile)
    env_dflash = os.environ.get("ZAKO_DFLASH", "")

    models = discover_models(models_dir, gpu_profile=gpu_profile)
    if args.explicit_dflash or env_dflash:
        for spec in models:
            spec.default_dflash = resolve_best_drafter(
                models_dir=models_dir,
                track=spec.recommended_track,
                model_spec=spec,
                explicit_dflash=args.explicit_dflash,
                env_dflash=env_dflash,
            )

    default_spec = select_default_model(models, gpu_profile)
    payload = {
        "models_dir": str(models_dir),
        "gpu_profile": gpu_profile,
        "default_model_id": default_spec.model_id if default_spec else None,
        "default_model": default_spec.to_dict() if default_spec else None,
        "models": [m.to_dict() for m in models],
    }

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print(f"Models dir : {models_dir}")
    print(f"GPU profile: {gpu_profile}")
    print(f"Default    : {payload['default_model_id'] or '(none)'}")
    if not models:
        print("No models discovered.")
        return 0
    for spec in models:
        marker = "*" if default_spec and spec.model_id == default_spec.model_id else " "
        print(
            f" {marker} {spec.model_id} "
            f"[family={spec.family} fmt={spec.weight_format} "
            f"track={spec.recommended_track} reasoning={spec.recommended_reasoning_effort}]"
        )
        if spec.model_file:
            print(f"     file     : {spec.model_file}")
        elif spec.model_dir:
            print(f"     dir      : {spec.model_dir}")
        if spec.ple_gguf:
            print(f"     ple_gguf : {spec.ple_gguf}")
        if spec.lamq_hot_dir:
            print(f"     lamq_hot : {spec.lamq_hot_dir}")
        if spec.default_dflash:
            print(f"     dflash   : {spec.default_dflash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
