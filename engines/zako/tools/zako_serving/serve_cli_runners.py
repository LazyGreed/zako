"""Pool and standalone/worker server launchers for serve_zako."""
from __future__ import annotations

import argparse
import os
import shlex
import signal
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import model_registry as _model_registry

from .access_control import AccessController
from .configuration import (
    DEFAULT_GEMMA4_MAX_CTX,
    DEFAULT_QWEN4_MAX_CTX,
    _normalize_gemma4_kv,
    _resolve_env_dflash,
    _resolve_gemma4_assistant_path,
    build_default_engine_cmd,
    detect_gpu_profile,
    resolve_model_selection,
)
from .http_adapter import ZakoHTTPServer, make_handler
from .model_configs import compute_budget_max_slots
from .native import EngineWorker, _extract_kv_mode_from_cmd, _extract_max_seq_from_cmd, _extract_max_slots_from_cmd, _extract_weight_paths_from_cmd
from .service import MultiModelRouter, ServerContext

DEFAULT_MODEL_ID = "qwen4-35b-a3b"


def run_pool_server(
    args: argparse.Namespace,
    *,
    pool_entries: List[Dict[str, Any]],
    cfg_default_model: Optional[str],
    detected_gpu_prof_early: Optional[str],
    repo_root: Path,
    models_dir: Path,
    access_controller: AccessController,
    build_pool_fn: Callable[..., MultiModelRouter],
    cluster_client_cls: Any,
) -> None:
    detected_gpu_prof = detected_gpu_prof_early or detect_gpu_profile()
    router = build_pool_fn(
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
    cluster_client = cluster_client_cls(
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


def run_standalone_server(
    args: argparse.Namespace,
    *,
    repo_root: Path,
    models_dir: Path,
    access_controller: AccessController,
    cluster_client_cls: Any,
    load_tokenizer_fn: Callable[[Path], Any],
) -> None:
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
    tokenizer = load_tokenizer_fn(tok_dir)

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
            max_slots_cap=4 if _is_g4_single else 32,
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
        if (
            not _is_g4_direct
            and Path(str(args.engine)).name in ("zako-core", "zako-core.exe")
            and getattr(args, "vram_target_mib", None)
            and abs(float(args.vram_target_mib) - 12350.0) > 1e-6
        ):
            cmd += ["--vram-budget", str(int(round(float(args.vram_target_mib))))]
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
        default_thinking_token_budget=getattr(args, "thinking_token_budget", None),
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
    cluster_client = cluster_client_cls(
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

