"""Multi-model pool construction and auto-discovery for serve_zako."""
from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import model_registry as _model_registry

from .configuration import (
    DEFAULT_GEMMA4_MAX_CTX,
    DEFAULT_MAX_TOKENS,
    DEFAULT_QWEN4_MAX_CTX,
    _exe,
    _normalize_gemma4_kv,
    _resolve_env_dflash,
    _resolve_gemma4_assistant_path,
    _resolve_gemma4_vision_path,
    _synthesize_spec_from_path,
    build_default_engine_cmd,
    detect_gpu_profile,
    resolve_model_selection,
)
from .conversation import load_qwen4_tokenizer
from .model_configs import compute_budget_max_slots
from .native import EngineWorker, _extract_kv_mode_from_cmd, _extract_max_seq_from_cmd, _extract_max_slots_from_cmd, _extract_weight_paths_from_cmd
from .service import MultiModelRouter, ServerContext

_GIB_BYTES = 1024**3
_MIN_WEIGHT_FILE_BYTES = _GIB_BYTES
_MIN_AUX_WEIGHT_FILE_BYTES = 64 * 1024 * 1024
_GEMMA4_12B_MAX_WEIGHT_GIB = 13.0
_GEMMA4_12B_DEFAULT_WEIGHTS_GIB = 10.3


def _existing_file_gib(path_val: Any, *, min_bytes: int = _MIN_WEIGHT_FILE_BYTES) -> Optional[float]:
    """Return file size in GiB when path_val points to a real file >= min_bytes."""
    if not path_val:
        return None
    try:
        p = Path(str(path_val))
        if p.is_file():
            size = p.stat().st_size
            if size >= min_bytes:
                return size / float(_GIB_BYTES)
    except OSError:
        return None
    return None


def _resolve_gemma4_budget_model_cfg(
    *,
    cfg: Dict[str, Any],
    model_id: str,
    family: Optional[str],
    model_arg: Any,
    assistant_arg: Any,
    vision_arg: Any,
    resolved_spec: Optional[_model_registry.ModelSpec],
) -> Optional[Dict[str, Any]]:
    """Build an accurate Gemma 4 resource model_cfg for compute_budget_max_slots().

    Dense Gemma 4 12B shares the generic ``gemma4-26b-a4b`` engine family and
    uses 5:1 hybrid sliding/global attention (only 8 of 48 layers scale KV with
    ``max_seq``; the 40 sliding-window layers use fixed ring buffers). Respect
    on-disk ``.g4`` weight size when present so 12B fits 2 slots under ``turbo4``
    on 15 GiB GPUs without weakening 26B/35B OOM protection.
    """
    weight_path = model_arg or (resolved_spec.model_file if resolved_spec else None)
    weight_file_gib = _existing_file_gib(weight_path)

    low_id = (model_id or "").strip().lower()
    low_fam = (family or "").strip().lower()
    low_model = str(weight_path or "").strip().lower()
    has_12b_hint = "12b" in low_id or "12b" in low_fam or "12b" in low_model
    has_large_hint = any(tag in low_id for tag in ("26b", "27b", "31b", "35b"))

    if weight_file_gib is not None:
        is_dense_12b = weight_file_gib < _GEMMA4_12B_MAX_WEIGHT_GIB
    else:
        is_dense_12b = has_12b_hint and not has_large_hint

    if not is_dense_12b:
        return None

    if cfg.get("weights_gib") is not None:
        weights_gib = float(cfg["weights_gib"])
    elif weight_file_gib is not None:
        weights_gib = weight_file_gib
    else:
        weights_gib = _GEMMA4_12B_DEFAULT_WEIGHTS_GIB

    dflash_gib = (
        (_existing_file_gib(assistant_arg, min_bytes=_MIN_AUX_WEIGHT_FILE_BYTES) or 0.8)
        if assistant_arg
        else 0.0
    )
    vision_gib = (
        (_existing_file_gib(vision_arg, min_bytes=_MIN_AUX_WEIGHT_FILE_BYTES) or 1.1)
        if vision_arg
        else 0.0
    )
    return {
        "model_id": model_id or "gemma-4-12b-it",
        "weights_gib": weights_gib + vision_gib,
        "num_layers": 8,
        "num_kv_heads": 4,
        "head_dim": 512,
        "dflash_gib": dflash_gib,
        "base_overhead_gib": 1.2,
    }


def build_pool_from_config(
    pool_entries: Sequence[Dict[str, Any]],
    *,
    repo_root: Path,
    models_dir: Path,
    default_model_id: Optional[str] = None,
    default_max_queue: int = 16,
    default_max_tokens: int = DEFAULT_MAX_TOKENS,
    default_gpu_profile: Optional[str] = None,
    default_max_memory_gib: float = 0.0,
    load_tokenizer_fn: Optional[Callable[[Path], Any]] = None,
) -> MultiModelRouter:
    """Build a MultiModelRouter from a list of per-model configuration dicts."""
    contexts: List[ServerContext] = []
    for idx, cfg in enumerate(pool_entries):
        if not isinstance(cfg, dict):
            raise ValueError(f"Pool entry #{idx} must be a JSON object")
        from zako_serving.service import parse_bool_flag
        pin = parse_bool_flag(cfg.get("pin", False), False)
        lazy_load = False if pin else parse_bool_flag(cfg.get("lazy_load", False), False)
        idle_timeout_sec = max(0.0, float(cfg.get("idle_timeout_sec", 0.0) or 0.0))
        track = str(cfg.get("track") or "auto")
        mode = str(cfg.get("mode") or "hybrid")
        kv = str(cfg.get("kv") or "int8")
        max_slots = int(cfg.get("max_slots") or 1)
        max_memory_gib = max(0.0, float(cfg.get("max_memory_gib", default_max_memory_gib) or 0.0))
        max_queue = int(cfg.get("max_queue", default_max_queue))
        max_tokens = int(cfg.get("max_tokens", default_max_tokens))
        max_seq = int(cfg["max_seq"]) if cfg.get("max_seq") is not None else None
        model_arg = cfg.get("model")
        dflash_arg = cfg.get("dflash")
        vision_arg = cfg.get("vision") or cfg.get("vision_weights")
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

        if max_memory_gib > 0.0:
            _fam_for_budget = cfg.get("family") or (resolved_spec.family if resolved_spec else None)
            _mid_for_budget = str(cfg.get("model_id") or (resolved_spec.model_id if resolved_spec else ""))
            _is_g4_budget = (
                track == "gemma4"
                or resolved_track == "gemma4"
                or str(_fam_for_budget or "").startswith("gemma4")
                or bool(engine_arg and Path(str(engine_arg)).name == "zako-gemma4")
            )
            _budget_model_cfg = (
                _resolve_gemma4_budget_model_cfg(
                    cfg=cfg,
                    model_id=_mid_for_budget,
                    family=_fam_for_budget,
                    model_arg=model_arg,
                    assistant_arg=cfg.get("assistant") or dflash_arg,
                    vision_arg=vision_arg,
                    resolved_spec=resolved_spec,
                )
                if _is_g4_budget
                else None
            )
            _explicit_slots = int(cfg["max_slots"]) if cfg.get("max_slots") is not None else 0
            _budget_slots = compute_budget_max_slots(
                max_memory_gib,
                model_id=_mid_for_budget,
                family=_fam_for_budget,
                max_ctx=max_seq or (DEFAULT_GEMMA4_MAX_CTX if _is_g4_budget else DEFAULT_QWEN4_MAX_CTX),
                kv_mode=_normalize_gemma4_kv(kv) if _is_g4_budget else kv,
                max_slots_cap=4 if _is_g4_budget else 32,
                model_cfg=_budget_model_cfg,
            )
            max_slots = min(_explicit_slots, _budget_slots) if _explicit_slots > 0 else _budget_slots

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
                gemma_vision = _resolve_gemma4_vision_path(vision_arg)
                gemma_kv = _normalize_gemma4_kv(kv)
                if gemma_assistant:
                    cmd += ["--assistant", gemma_assistant]
                if gemma_vision:
                    cmd += ["--vision", gemma_vision]
                eff_gemma_seq = max_seq or DEFAULT_GEMMA4_MAX_CTX
                cmd += ["--max-seq", str(eff_gemma_seq)]
                if max_slots > 1:
                    gemma_slots = max(2, min(4, int(max_slots)))
                    cmd += ["--kv", gemma_kv, "--serve-batch", "--max-slots", str(gemma_slots)]
                    backend_desc = f"{Path(str(engine_arg)).name} (batch x{gemma_slots}, kv={gemma_kv})"
                else:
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
                eff_qwen_seq = max_seq or DEFAULT_QWEN4_MAX_CTX
                cmd += ["--max-seq", str(eff_qwen_seq)]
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
                vision_path=vision_arg,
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
        tokenizer = (load_tokenizer_fn or load_qwen4_tokenizer)(tok_dir)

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
        if evict_paths is None:
            evict_paths = _extract_weight_paths_from_cmd(cmd)

        worker = EngineWorker(
            cmd,
            default_mode=mode,
            auto_start=not lazy_load,
            gpu_profile=default_gpu_profile,
            max_memory_gib=max_memory_gib,
        )
        contexts.append(
            ServerContext(
                worker=worker,
                tokenizer=tokenizer,
                model_id=eff_model_id,
                default_reasoning_effort=eff_reasoning,
                default_max_tokens=max_tokens,
                default_thinking_token_budget=cfg.get("default_thinking_token_budget"),
                backend_desc=backend_desc,
                sampling_preset=eff_sampling_preset,
                default_sampling=cfg.get("default_sampling"),
                max_queue=max_queue,
                max_seq=eff_max_seq,
                max_slots=max_slots,
                kv_mode=kv,
                model_aliases=aliases,
                resolved_track=resolved_track,
                resolved_family=resolved_family,
                resolved_weight_format=resolved_fmt,
                idle_timeout_sec=idle_timeout_sec,
                lazy_load=lazy_load,
                pin=pin,
                evict_paths=evict_paths,
                max_memory_gib=max_memory_gib,
            )
        )
    return MultiModelRouter(contexts, default_model_id=default_model_id)


def discover_auto_pool_entries(
    *,
    repo_root: Path,
    models_dir: Path,
    gpu_profile: str,
    args: Any,
) -> List[Dict[str, Any]]:
    """Discover all runnable local models for `--track auto` multi-model serving.

    Returns pool entry dicts for every discovered model whose engine binary and
    tokenizer are present. Callers launch `MultiModelRouter` when >= 2 runnable
    models are found and fall back to the single-model path otherwise.
    """
    discovered = _model_registry.discover_models(models_dir, gpu_profile=gpu_profile)
    if len(discovered) < 2:
        return []

    default_sampling = {
        "temperature": getattr(args, "default_temperature", None),
        "think_temperature": getattr(args, "think_temp", None),
        "top_p": getattr(args, "default_top_p", None),
        "top_k": getattr(args, "default_top_k", None),
        "min_p": getattr(args, "default_min_p", None),
        "presence_penalty": getattr(args, "default_presence_penalty", None),
        "repetition_penalty": getattr(args, "default_repetition_penalty", None),
    }
    has_static_sampling = any(v is not None for v in default_sampling.values())
    prec_flag = "--fp4" if getattr(args, "fp4", False) else "--fp6"
    idle_timeout_sec = max(0.0, float(getattr(args, "idle_timeout", 0.0) or 0.0))
    pin = bool(getattr(args, "pin", False))
    lazy_load = False if pin else bool(getattr(args, "lazy_load", False))

    entries: List[Dict[str, Any]] = []
    for spec in discovered:
        tok_override = getattr(args, "tokenizer", None)
        tok_dir = (
            Path(tok_override)
            if tok_override
            else (
                Path(spec.tokenizer_dir)
                if spec.tokenizer_dir
                else models_dir / "tokenizer-compat"
            )
        )
        if not (tok_dir.is_dir() and (tok_dir / "tokenizer.json").exists()):
            continue
        eff_track = (
            "gemma4"
            if spec.family == _model_registry.FAMILY_GEMMA4 or spec.recommended_track == "gemma4"
            else ("gb10" if gpu_profile == "gb10" and spec.recommended_track == "lamq14" else spec.recommended_track)
        )
        raw_kv = str(getattr(args, "kv", "int8") or "int8")
        eff_kv = (
            ("bf16" if raw_kv == "bf16" else "fp8")
            if eff_track == "gemma4"
            else raw_kv
        )
        try:
            build_default_engine_cmd(
                repo_root=repo_root,
                models_dir=models_dir,
                track=eff_track,
                prec_flag=prec_flag,
                max_seq=getattr(args, "max_seq", None),
                kv_mode=eff_kv,
                expert_profile=getattr(args, "expert_profile", None),
                spec_mode=getattr(args, "mode", "hybrid"),
                dflash_path=getattr(args, "dflash", None),
                vram_target_mib=float(getattr(args, "vram_target_mib", 12350.0)),
                model=spec.model_id,
                ple_gguf=getattr(args, "ple_gguf", None),
                lamq_experts=getattr(args, "lamq_experts", None),
                lamq_meta=getattr(args, "lamq_meta", None),
                router_mode=str(getattr(args, "router_mode", "stock") or "stock"),
                max_slots=int(getattr(args, "max_slots", 1) or 1),
                max_tokens=int(getattr(args, "max_tokens", DEFAULT_MAX_TOKENS) or DEFAULT_MAX_TOKENS),
            )
        except FileNotFoundError as exc:
            print(f"[serve] Skipping discovered model '{spec.model_id}': {exc}", flush=True)
            continue

        entry: Dict[str, Any] = {
            "model_id": spec.model_id,
            "model": spec.model_id,
            "track": eff_track,
            "tokenizer": str(tok_dir),
            "family": spec.family,
            "weight_format": spec.weight_format,
            "kv": eff_kv,
            "mode": getattr(args, "mode", "hybrid"),
            "max_slots": int(getattr(args, "max_slots", 1) or 1),
            "max_memory_gib": max(0.0, float(getattr(args, "max_memory_gib", 0.0) or 0.0)),
            "max_queue": int(getattr(args, "max_queue", 16) or 16),
            "max_tokens": int(getattr(args, "max_tokens", DEFAULT_MAX_TOKENS) or DEFAULT_MAX_TOKENS),
            "fp4": bool(getattr(args, "fp4", False)),
            "router_mode": str(getattr(args, "router_mode", "stock") or "stock"),
            "vram_target_mib": float(getattr(args, "vram_target_mib", 12350.0)),
            "sampling_preset": (
                "gemma4"
                if spec.family == _model_registry.FAMILY_GEMMA4
                else str(getattr(args, "sampling_preset", "qwen4") or "qwen4")
            ),
            "reasoning_effort": (
                getattr(args, "reasoning_effort", None)
                if getattr(args, "reasoning_effort", None) is not None
                else spec.recommended_reasoning_effort
            ),
            "lazy_load": lazy_load,
            "pin": pin,
            "idle_timeout_sec": idle_timeout_sec,
        }
        if getattr(args, "max_seq", None) is not None:
            entry["max_seq"] = int(args.max_seq)
        if getattr(args, "dflash", None):
            entry["dflash"] = args.dflash
        if getattr(args, "expert_profile", None):
            entry["expert_profile"] = args.expert_profile
        if getattr(args, "ple_gguf", None):
            entry["ple_gguf"] = args.ple_gguf
        if getattr(args, "lamq_experts", None):
            entry["lamq_experts"] = args.lamq_experts
        if getattr(args, "lamq_meta", None):
            entry["lamq_meta"] = args.lamq_meta
        if has_static_sampling:
            entry["default_sampling"] = default_sampling
        if getattr(args, "thinking_token_budget", None) is not None:
            entry["default_thinking_token_budget"] = args.thinking_token_budget
        entries.append(entry)
    return entries

