"""CLI argument parsing and pool/env resolution for serve_zako."""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .access_control import DEFAULT_USAGE_FLUSH_INTERVAL_S
from .configuration import DEFAULT_MAX_TOKENS, detect_gpu_profile


def build_arg_parser(default_models_dir: Path) -> argparse.ArgumentParser:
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
    ap.add_argument("--kv", "--kv-mode", dest="kv", choices=["bf16", "fp8", "int8", "q8_0", "int4", "fp4", "turbo4", "turbo3"], default="int8", help="KV cache precision (default: int8)")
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
    ap.add_argument("--thinking-token-budget", dest="thinking_token_budget", type=int, default=None, help="Max thinking tokens before forcing </think> (default: env ZAKO_THINKING_TOKEN_BUDGET or 65536; 0=disabled)")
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
    return ap


def parse_cli_args(
    default_models_dir: Path,
    argv: Optional[Sequence[str]] = None,
) -> argparse.Namespace:
    ap = build_arg_parser(default_models_dir)
    args = ap.parse_args(argv)
    if args.gateway_url and not args.worker_secret:
        ap.error("Cluster workers require ZAKO_WORKER_SECRET or --worker-secret")
    return args


def resolve_pool_entries(
    args: argparse.Namespace,
    *,
    repo_root: Path,
    models_dir: Path,
    discover_fn: Callable[..., List[Dict[str, Any]]],
) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str], Optional[str]]:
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
        auto_entries = discover_fn(
            repo_root=repo_root,
            models_dir=models_dir,
            gpu_profile=detected_gpu_prof_early,
            args=args,
        )
        if len(auto_entries) >= 2:
            pool_entries = auto_entries
            cfg_default_model = auto_entries[0]["model_id"]

    return pool_entries, cfg_default_model, detected_gpu_prof_early
