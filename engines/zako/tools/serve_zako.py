#!/usr/bin/env python3
"""Zako OpenAI-compatible serving CLI and composition root.

The implementation lives in zako_serving. Existing CLI and Python import
paths remain stable for launchers, integrations and benchmark harnesses.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("CUDA_CACHE_DISABLE", "1")
os.environ.setdefault("ZAKO_NO_NVME_WRITES", "1")
if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
    os.environ.setdefault("TMPDIR", "/dev/shm")
    os.environ.setdefault("CUDA_CACHE_PATH", "/dev/shm/zako-cuda-cache")

DEFAULT_MODEL_ID = "qwen4-35b-a3b"

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
import model_registry as _model_registry

# Explicit compatibility exports for existing clients and benchmark scripts.
from zako_serving.conversation import (
    STOP_TOKEN_IM_END, STOP_TOKEN_EOS, TOK_TOOL_CALL_START, TOK_TOOL_CALL_END,
    TOK_THINK_START, TOK_THINK_END, normalize_messages_for_qwen4,
    coerce_param_value, _build_tool_prop_schemas, parse_qwen4_tool_call,
    _strip_single_leading_eol, _strip_single_trailing_eol,
    StreamingToolCallParser, _build_byte_decoder_trans, _BYTE_DECODER_TRANS,
    IncrementalDecoder, _StopStringFilter, LightweightQwen4Tokenizer,
    PurePythonQwen4Tokenizer, load_qwen4_tokenizer,
)
from zako_serving.native import (
    GB10_MAX_CPU_THREADS, EngineWorker, _current_rss_mib, _engine_subprocess_env,
    _extract_kv_mode_from_cmd, _extract_max_seq_from_cmd, _extract_max_slots_from_cmd,
    _extract_weight_paths_from_cmd, evict_page_cache,
)
from zako_serving.telemetry import (
    collect_system_resources,
    _parse_done_kv_extras, build_usage_payload, build_chat_metrics, PrefixCacheTracker,
)
from zako_serving.service import (
    QWEN4_THINKING_SAMPLING, QWEN4_NON_THINKING_SAMPLING, GEMMA4_DEFAULT_SAMPLING,
    GREEDY_SAMPLING, EFFORT_ALIASES, CONTEXT_SAFETY_MARGIN, ServerOverloadedError,
    ServiceUnavailableError, ServerContext, MultiModelRouter, _normalize_model_key,
)
from zako_serving.access_control import AccessController, DEFAULT_USAGE_FLUSH_INTERVAL_S
from zako_serving.model_configs import compute_budget_max_slots
from zako_serving.http_adapter import SSE_TOOL_KEEPALIVE_INTERVAL_S, ZakoHTTPServer, make_handler
from zako_serving.configuration import (
    DEFAULT_GEMMA4_MAX_CTX, DEFAULT_MAX_TOKENS, DEFAULT_QWEN4_MAX_CTX,
    AuthConfig, resolve_auth_config, 
    detect_nvidia_gpu, detect_nvidia_compute_cap, detect_gpu_profile,
    track_for_gpu_profile, _exe, _resolve_env_dflash, _synthesize_spec_from_path,
    _normalize_gemma4_kv, _resolve_gemma4_assistant_path, resolve_model_selection,
    build_default_engine_cmd,
)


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
            )
            max_slots = compute_budget_max_slots(
                max_memory_gib,
                model_id=_mid_for_budget,
                family=_fam_for_budget,
                max_ctx=max_seq or (DEFAULT_GEMMA4_MAX_CTX if _is_g4_budget else DEFAULT_QWEN4_MAX_CTX),
                kv_mode=_normalize_gemma4_kv(kv) if _is_g4_budget else kv,
                max_slots_cap=4 if _is_g4_budget else 8,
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
        entries.append(entry)
    return entries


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



def _build_access_controller(
    auth_cfg,
    *,
    flush_interval_s: float = DEFAULT_USAGE_FLUSH_INTERVAL_S,
    flush_on_close: bool = True,
):
    return AccessController(
        db_path=auth_cfg.db_path,
        require_auth=auth_cfg.require_auth,
        bootstrap_admin_key=auth_cfg.bootstrap_admin_key,
        flush_interval_s=flush_interval_s,
        flush_on_close=flush_on_close,
    )


class _WorkerClusterClient:
    """Lightweight stdlib client for worker registration, heartbeat, drain, and deregister."""

    def __init__(
        self,
        *,
        ctx: Union[ServerContext, MultiModelRouter],
        gateway_url: Optional[str],
        name: str,
        url: str,
        tier: str = "auto",
        worker_secret: str = "",
        heartbeat_interval: float = 5.0,
        vram_cache_ttl_s: float = 5.0,
    ) -> None:
        self._ctx = ctx
        self._is_pool = isinstance(ctx, MultiModelRouter)
        self.gateway_url = (gateway_url or "").strip().rstrip("/") or None
        self.name = name
        self.url = url.rstrip("/")
        self.tier = tier
        self.worker_secret = str(worker_secret or "")
        self.heartbeat_interval = max(0.5, float(heartbeat_interval))
        self._vram_cache_ttl_s = max(0.5, float(vram_cache_ttl_s))
        self._vram_lock = threading.Lock()
        self._vram_cached: Tuple[float, float] = (0.0, 0.0)
        self._vram_cached_at: float = 0.0
        self._state_lock = threading.Lock()
        self._draining = False
        self._deregistered = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def draining(self) -> bool:
        with self._state_lock:
            return self._draining

    @staticmethod
    def _read_ram_available_mib() -> float:
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            return round(float(parts[1]) / 1024.0, 1)
        except (OSError, ValueError):
            pass
        return 0.0

    @staticmethod
    def _read_proc_meminfo_mib(path: str = "/proc/meminfo") -> Tuple[float, float]:
        total_mib = 0.0
        avail_mib = 0.0
        try:
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            total_mib = float(parts[1]) / 1024.0
                    elif line.startswith("MemAvailable:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            avail_mib = float(parts[1]) / 1024.0
                    if total_mib > 0.0 and avail_mib > 0.0:
                        break
        except (OSError, ValueError):
            pass
        return round(total_mib, 1), round(avail_mib, 1)

    def _read_vram_mib(self) -> Tuple[float, float]:
        now = time.monotonic()
        with self._vram_lock:
            if self._vram_cached_at > 0.0 and (now - self._vram_cached_at) < self._vram_cache_ttl_s:
                return self._vram_cached
        total_mib = 0.0
        free_mib = 0.0
        saw_na = False
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                for line in proc.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 2:
                        try:
                            total_mib += float(parts[0])
                            free_mib += float(parts[1])
                        except ValueError:
                            # Unified-memory GPUs (e.g. GB10) report [N/A]
                            saw_na = True
                            continue
        except (OSError, subprocess.SubprocessError):
            pass
        if total_mib <= 0.0 and saw_na:
            total_mib, free_mib = self._read_proc_meminfo_mib()
        result = (round(total_mib, 1), round(free_mib, 1))
        with self._vram_lock:
            self._vram_cached = result
            self._vram_cached_at = now
        return result

    def _live_load(self) -> Dict[str, Any]:
        if self._is_pool:
            ctxs = list(self._ctx.contexts.values())  # type: ignore[union-attr]
            models = [c.model_id for c in ctxs]
            max_ctx = max((int(getattr(c, "max_seq", 0) or 0) for c in ctxs), default=0)
            model_slots: Dict[str, int] = {}
            max_queue = 0
            active_requests = 0
            queue_depth = 0
            for c in ctxs:
                qs = c.queue_stats() if hasattr(c, "queue_stats") else {}
                slots = int(
                    qs.get(
                        "execution_slots",
                        qs.get("max_concurrent", getattr(c, "execution_slots", getattr(c, "max_concurrent", 1))),
                    )
                    or 1
                )
                model_slots[c.model_id] = slots
                max_queue += int(qs.get("max_queue", getattr(c, "max_queue", 0)) or 0)
                active_requests += int(qs.get("active_requests", 0) or 0)
                queue_depth += int(qs.get("queue_depth", 0) or 0)
            max_concurrent = max(model_slots.values(), default=1)
            max_memory_gib = max(
                (float(getattr(c, "max_memory_gib", 0.0) or 0.0) for c in ctxs),
                default=0.0,
            )
            return {
                "models": models,
                "max_ctx": max_ctx,
                "execution_slots": max_concurrent,
                "max_concurrent": max_concurrent,
                "max_memory_gib": max_memory_gib,
                "max_queue": max_queue,
                "model_slots": model_slots,
                "active_requests": active_requests,
                "queue_depth": queue_depth,
            }
        qs = self._ctx.queue_stats() if hasattr(self._ctx, "queue_stats") else {}
        model_id = getattr(self._ctx, "model_id", None)
        slots = int(
            qs.get(
                "execution_slots",
                qs.get("max_concurrent", getattr(self._ctx, "execution_slots", getattr(self._ctx, "max_concurrent", 1))),
            )
            or 1
        )
        return {
            "models": [model_id] if model_id else [],
            "max_ctx": int(getattr(self._ctx, "max_seq", 0) or 0),
            "execution_slots": slots,
            "max_concurrent": slots,
            "max_memory_gib": float(getattr(self._ctx, "max_memory_gib", 0.0) or 0.0),
            "max_queue": int(qs.get("max_queue", getattr(self._ctx, "max_queue", 0)) or 0),
            "model_slots": {model_id: slots} if model_id else {},
            "active_requests": int(qs.get("active_requests", 0) or 0),
            "queue_depth": int(qs.get("queue_depth", 0) or 0),
        }

    def capabilities(self) -> Dict[str, Any]:
        load = self._live_load()
        vram_total, vram_free = self._read_vram_mib()
        return {
            "models": load["models"],
            "max_ctx": load["max_ctx"],
            "execution_slots": load["execution_slots"],
            "max_concurrent": load["max_concurrent"],
            "max_memory_gib": load["max_memory_gib"],
            "max_queue": load["max_queue"],
            "model_slots": load["model_slots"],
            "active_requests": load["active_requests"],
            "queue_depth": load["queue_depth"],
            "vram_total_mib": vram_total,
            "vram_free_mib": vram_free,
            "ram_available_mib": self._read_ram_available_mib(),
            "draining": self.draining,
        }

    def _post(self, path: str, payload: Dict[str, Any], *, timeout_s: float = 3.0) -> Tuple[int, str]:
        if not self.gateway_url:
            return 0, ""
        url = f"{self.gateway_url}{path}"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.worker_secret:
            headers["X-Zako-Worker-Secret"] = self.worker_secret
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return int(getattr(resp, "status", 200)), resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                body = ""
            return int(exc.code), body
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            return 0, str(exc)

    def register(self) -> bool:
        if not self.gateway_url:
            return False
        caps = self.capabilities()
        payload = {
            "name": self.name,
            "url": self.url,
            "tier": self.tier,
            "max_ctx": caps["max_ctx"],
            "execution_slots": caps["execution_slots"],
            "max_concurrent": caps["max_concurrent"],
            "max_memory_gib": caps["max_memory_gib"],
            "max_queue": caps["max_queue"],
            "model_slots": caps["model_slots"],
            "models": caps["models"],
            "vram_total_mib": caps["vram_total_mib"],
            "vram_free_mib": caps["vram_free_mib"],
            "ram_available_mib": caps["ram_available_mib"],
            "system_resources": collect_system_resources(),
        }
        status, body = self._post("/internal/cluster/register", payload)
        if 200 <= status < 300:
            print(f"[cluster] Registered worker '{self.name}' ({self.url}) with {self.gateway_url}", flush=True)
            return True
        sys.stderr.write(f"[cluster] Register failed ({status}): {body}\n")
        return False

    def _heartbeat_once(self) -> bool:
        if not self.gateway_url:
            return False
        caps = self.capabilities()
        payload = {
            "name": self.name,
            "url": self.url,
            "tier": self.tier,
            **caps,
            "system_resources": collect_system_resources(),
        }
        status, body = self._post("/internal/cluster/heartbeat", payload)
        if status == 404:
            sys.stderr.write(f"[cluster] Heartbeat 404 from {self.gateway_url}; re-registering...\n")
            return self.register()
        if 200 <= status < 300:
            return True
        sys.stderr.write(f"[cluster] Heartbeat failed ({status}): {body}\n")
        return False

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.wait(self.heartbeat_interval):
            if self.draining:
                break
            self._heartbeat_once()

    def start(self) -> None:
        if not self.gateway_url:
            return
        self.register()
        self._thread = threading.Thread(target=self._heartbeat_loop, name="zako-cluster-heartbeat", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def drain_and_deregister(self, drain_timeout_s: float = 5.0) -> None:
        with self._state_lock:
            self._draining = True
            if self._deregistered:
                return
            self._deregistered = True
        self._stop_event.set()
        if not self.gateway_url:
            return
        drain_payload = {"name": self.name, "url": self.url}
        self._post("/internal/cluster/drain", drain_payload, timeout_s=2.0)
        deadline = time.monotonic() + max(0.0, float(drain_timeout_s))
        while time.monotonic() < deadline:
            if self._live_load()["active_requests"] <= 0:
                break
            time.sleep(0.1)
        self._post("/internal/cluster/deregister", drain_payload, timeout_s=2.0)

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
    ap.add_argument("--max-seq", type=int, default=None, help="Context window limit (default: 131072 for Qwen4, 65536 for Gemma4)")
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
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Default max_tokens when omitted by client (default: 32768)")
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
    _env_max_mem_raw = (os.environ.get("ZAKO_MAX_MEMORY_GIB") or "").strip()
    try:
        _default_max_memory_gib = max(0.0, float(_env_max_mem_raw)) if _env_max_mem_raw else 0.0
    except ValueError:
        _default_max_memory_gib = 0.0
    ap.add_argument(
        "--max-memory-gib",
        type=float,
        default=_default_max_memory_gib,
        help="Optional VRAM+RAM memory budget in GiB for dynamic concurrency slot scaling (0 = disabled, env ZAKO_MAX_MEMORY_GIB)",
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
    ap.add_argument(
        "--auth-db",
        default=None,
        help="Path to SQLite access-control DB (env ZAKO_AUTH_DB, default: ~/.config/zako/access.db)",
    )
    ap.add_argument(
        "--require-auth",
        action="store_true",
        default=None,
        help="Enforce API key authentication on /v1/* endpoints (env ZAKO_AUTH_ENABLED=1, default: disabled)",
    )
    ap.add_argument(
        "--admin-key",
        default=None,
        help="Optional bootstrap admin API key when initializing a fresh access DB (env ZAKO_ADMIN_KEY)",
    )
    _env_flush_shutdown = os.environ.get("ZAKO_FLUSH_USAGE_ON_SHUTDOWN")
    _default_flush_usage = not (
        _env_flush_shutdown is not None
        and _env_flush_shutdown.strip().lower() in ("0", "false", "no", "off")
    )
    ap.add_argument(
        "--flush-usage-on-shutdown",
        action=argparse.BooleanOptionalAction,
        default=_default_flush_usage,
        help="Flush in-memory usage counters to the auth SQLite DB on graceful shutdown (default: enabled; disable with --no-flush-usage-on-shutdown or ZAKO_FLUSH_USAGE_ON_SHUTDOWN=0)",
    )
    _env_flush_interval = (os.environ.get("ZAKO_USAGE_FLUSH_INTERVAL") or "").strip()
    try:
        _default_flush_interval = (
            float(_env_flush_interval) if _env_flush_interval else DEFAULT_USAGE_FLUSH_INTERVAL_S
        )
    except ValueError:
        _default_flush_interval = DEFAULT_USAGE_FLUSH_INTERVAL_S
    ap.add_argument(
        "--usage-flush-interval",
        type=float,
        default=_default_flush_interval,
        help="Periodic batched SQLite WAL usage flush interval in seconds (default: 60.0; 0 disables periodic flushing)",
    )
    _env_gateway_url = (os.environ.get("ZAKO_GATEWAY_URL") or "").strip() or None
    _env_node_name = (os.environ.get("ZAKO_NODE_NAME") or "").strip() or socket.gethostname()
    _env_node_tier_raw = (os.environ.get("ZAKO_NODE_TIER") or "auto").strip().lower()
    _env_node_tier = _env_node_tier_raw if _env_node_tier_raw in ("fast", "capacity", "auto") else "auto"
    _env_advertise_url = (os.environ.get("ZAKO_ADVERTISE_URL") or "").strip() or None
    _env_worker_secret = os.environ.get("ZAKO_WORKER_SECRET") or ""
    _env_hb_raw = (os.environ.get("ZAKO_HEARTBEAT_INTERVAL") or "").strip()
    try:
        _default_hb_interval = float(_env_hb_raw) if _env_hb_raw else 5.0
    except ValueError:
        _default_hb_interval = 5.0
    ap.add_argument(
        "--gateway-url",
        default=_env_gateway_url,
        help="Optional cluster gateway URL for worker registration/heartbeat (env ZAKO_GATEWAY_URL, default: None)",
    )
    ap.add_argument(
        "--node-name",
        default=_env_node_name,
        help="Worker node name advertised to cluster gateway (env ZAKO_NODE_NAME, default: hostname)",
    )
    ap.add_argument(
        "--node-tier",
        choices=["fast", "capacity", "auto"],
        default=_env_node_tier,
        help="Worker cluster tier (env ZAKO_NODE_TIER, default: auto)",
    )
    ap.add_argument(
        "--advertise-url",
        default=_env_advertise_url,
        help="URL advertised to gateway for this worker (env ZAKO_ADVERTISE_URL, default: http://{host}:{port})",
    )
    ap.add_argument(
        "--worker-secret",
        default=_env_worker_secret,
        help="Shared secret for X-Zako-Worker-Secret header validation & gateway calls (env ZAKO_WORKER_SECRET)",
    )
    ap.add_argument(
        "--heartbeat-interval",
        type=float,
        default=_default_hb_interval,
        help="Cluster heartbeat interval in seconds (env ZAKO_HEARTBEAT_INTERVAL, default: 5.0)",
    )
    args = ap.parse_args()
    if args.gateway_url and not args.worker_secret:
        ap.error("Cluster workers require ZAKO_WORKER_SECRET or --worker-secret")

    auth_cfg = resolve_auth_config(
        auth_db=args.auth_db,
        require_auth=args.require_auth,
        admin_key=args.admin_key,
    )
    access_controller = _build_access_controller(
        auth_cfg,
        flush_interval_s=args.usage_flush_interval,
        flush_on_close=args.flush_usage_on_shutdown,
    )

    models_dir = Path(args.models_dir)
    pool_entries: Optional[List[Dict[str, Any]]] = None
    cfg_default_model: Optional[str] = None
    detected_gpu_prof_early: Optional[str] = None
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
    elif (
        args.track == "auto"
        and not args.model
        and not args.engine
        and not args.engine_cmd
        and not args.model_dir
        and not args.model_id
    ):
        detected_gpu_prof_early = detect_gpu_profile()
        auto_entries = discover_auto_pool_entries(
            repo_root=repo_root,
            models_dir=models_dir,
            gpu_profile=detected_gpu_prof_early,
            args=args,
        )
        if len(auto_entries) >= 2:
            pool_entries = auto_entries
            cfg_default_model = auto_entries[0]["model_id"]

    if pool_entries:
        detected_gpu_prof = detected_gpu_prof_early or detect_gpu_profile()
        router = build_pool_from_config(
            pool_entries,
            repo_root=repo_root,
            models_dir=models_dir,
            default_model_id=args.default_model or cfg_default_model,
            default_max_queue=args.max_queue,
            default_max_tokens=args.max_tokens,
            default_gpu_profile=detected_gpu_prof,
            default_max_memory_gib=max(0.0, float(args.max_memory_gib or 0.0)),
        )
        advertise_url = (args.advertise_url or "").strip() or f"http://{args.host}:{args.port}"
        cluster_client = _WorkerClusterClient(
            ctx=router,
            gateway_url=args.gateway_url,
            name=args.node_name,
            url=advertise_url,
            tier=args.node_tier,
            worker_secret=args.worker_secret,
            heartbeat_interval=args.heartbeat_interval,
        )
        httpd = ZakoHTTPServer(
            (args.host, args.port),
            make_handler(
                router,
                access_controller=access_controller,
                worker_secret=args.worker_secret,
                cluster_worker=bool(args.gateway_url),
                node_capabilities_fn=cluster_client.capabilities,
            ),
        )

        def handle_pool_sig(signum: int, _frame: Any) -> None:
            print(f"\n[serve] Shutting down multi-model pool (signal {signum})...", flush=True)

            def _graceful_stop() -> None:
                cluster_client.drain_and_deregister()
                router.begin_shutdown()
                httpd.shutdown()

            threading.Thread(target=_graceful_stop, daemon=True).start()

        signal.signal(signal.SIGINT, handle_pool_sig)
        signal.signal(signal.SIGTERM, handle_pool_sig)
        cluster_client.start()

        ui_url = f"http://{args.host}:{args.port}"
        admin_url = f"{ui_url}/admin"
        base_url = f"{ui_url}/v1"
        if access_controller.bootstrap_admin_key:
            print(
                f"[auth] Bootstrap admin key created (save this!): {access_controller.bootstrap_admin_key}",
                flush=True,
            )
        model_lines = "\n".join(
            f"    - {mid}: {c.backend_desc} (pin={c.pin}, lazy={c.lazy_load}, idle={c.idle_timeout_sec:g}s)"
            for mid, c in router.contexts.items()
        )
        print(
            f"\n=== zako multi-model router ready ===\n"
            f"  Chat UI  : {ui_url}\n"
            f"  Admin UI : {admin_url}\n"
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
            cluster_client.stop()
            httpd.server_close()
            router.stop_all(evict=True)
            if args.flush_usage_on_shutdown:
                access_controller.flush_usage_to_db()
            access_controller.close()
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

    effective_max_memory_gib = max(0.0, float(args.max_memory_gib or 0.0))
    effective_max_slots = int(args.max_slots or 1)
    if effective_max_memory_gib > 0.0:
        _is_g4_single = (
            args.track == "gemma4"
            or resolved_track == "gemma4"
            or (resolved_spec is not None and resolved_spec.family == _model_registry.FAMILY_GEMMA4)
        )
        effective_max_slots = compute_budget_max_slots(
            effective_max_memory_gib,
            model_id=args.model_id or (resolved_spec.model_id if resolved_spec else ""),
            family=resolved_spec.family if resolved_spec else None,
            max_ctx=args.max_seq or (DEFAULT_GEMMA4_MAX_CTX if _is_g4_single else DEFAULT_QWEN4_MAX_CTX),
            kv_mode=_normalize_gemma4_kv(args.kv) if _is_g4_single else args.kv,
            max_slots_cap=4 if _is_g4_single else 8,
        )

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
        _is_g4_direct = (
            Path(str(args.engine)).name == "zako-gemma4"
            or args.track == "gemma4"
            or resolved_track == "gemma4"
            or (resolved_spec is not None and resolved_spec.family == _model_registry.FAMILY_GEMMA4)
        )
        eff_direct_seq = args.max_seq or (DEFAULT_GEMMA4_MAX_CTX if _is_g4_direct else DEFAULT_QWEN4_MAX_CTX)
        cmd += ["--max-seq", str(eff_direct_seq)]
        if args.kv:
            cmd += ["--kv", args.kv]
        if effective_max_slots > 1:
            cmd += ["--serve-batch", "--max-slots", str(effective_max_slots)]
            backend_desc = f"zako (batch x{effective_max_slots}, kv={args.kv})"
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
            max_slots=effective_max_slots,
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
        max_memory_gib=effective_max_memory_gib,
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
        max_slots=effective_max_slots,
        kv_mode=args.kv,
        model_aliases=model_aliases,
        resolved_track=resolved_track,
        resolved_family=resolved_spec.family if resolved_spec else None,
        resolved_weight_format=resolved_spec.weight_format if resolved_spec else None,
        idle_timeout_sec=idle_timeout_sec,
        lazy_load=effective_lazy_load,
        pin=effective_pin,
        evict_paths=_extract_weight_paths_from_cmd(cmd),
        max_memory_gib=effective_max_memory_gib,
    )

    advertise_url = (args.advertise_url or "").strip() or f"http://{args.host}:{args.port}"
    cluster_client = _WorkerClusterClient(
        ctx=ctx,
        gateway_url=args.gateway_url,
        name=args.node_name,
        url=advertise_url,
        tier=args.node_tier,
        worker_secret=args.worker_secret,
        heartbeat_interval=args.heartbeat_interval,
    )
    httpd = ZakoHTTPServer(
        (args.host, args.port),
        make_handler(
            ctx,
            access_controller=access_controller,
            worker_secret=args.worker_secret,
            cluster_worker=bool(args.gateway_url),
            node_capabilities_fn=cluster_client.capabilities,
        ),
    )

    def handle_sig(signum: int, _frame: Any) -> None:
        print(f"\n[serve] Shutting down (signal {signum})...", flush=True)

        def _graceful_stop() -> None:
            cluster_client.drain_and_deregister()
            ctx.begin_shutdown()
            httpd.shutdown()

        threading.Thread(target=_graceful_stop, daemon=True).start()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)
    cluster_client.start()

    ui_url = f"http://{args.host}:{args.port}"
    admin_url = f"{ui_url}/admin"
    base_url = f"{ui_url}/v1"
    if access_controller.bootstrap_admin_key:
        print(
            f"[auth] Bootstrap admin key created (save this!): {access_controller.bootstrap_admin_key}",
            flush=True,
        )
    print(
        f"\n=== zako ready ===\n"
        f"  Chat UI  : {ui_url}\n"
        f"  Admin UI : {admin_url}\n"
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
        cluster_client.stop()
        httpd.server_close()
        worker.stop()
        if args.flush_usage_on_shutdown:
            access_controller.flush_usage_to_db()
        access_controller.close()


if __name__ == "__main__":
    main()
