#!/usr/bin/env python3
"""Zako Tier-A/B decoupled heterogeneous cluster gateway CLI (`zako-gateway`)."""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("CUDA_CACHE_DISABLE", "1")
os.environ.setdefault("ZAKO_NO_NVME_WRITES", "1")
if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
    os.environ.setdefault("TMPDIR", "/dev/shm")
    os.environ.setdefault("CUDA_CACHE_PATH", "/dev/shm/zako-cuda-cache")

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from zako_serving.access_control import AccessController, DEFAULT_USAGE_FLUSH_INTERVAL_S
from zako_serving.configuration import resolve_auth_config
from zako_serving.gateway import (
    BackendNode,
    ClusterRouter,
    create_gateway_server,
    parse_node_spec,
)


def _load_config_file(path: Path) -> Dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return {"nodes": raw}
    if isinstance(raw, dict):
        return raw
    raise ValueError(f"Gateway config {path} must be a JSON object or list of nodes")


def _build_node_from_entry(entry: Any) -> BackendNode:
    if isinstance(entry, str):
        return parse_node_spec(entry)
    if isinstance(entry, dict):
        models_raw = entry.get("models")
        if models_raw is None:
            models = ["*"]
        elif isinstance(models_raw, str):
            models = [m.strip() for m in models_raw.split(",") if m.strip()] or ["*"]
        elif isinstance(models_raw, list):
            models = [str(m).strip() for m in models_raw if str(m).strip()] or ["*"]
        else:
            raise ValueError("Node 'models' must be a list of strings")
        return BackendNode(
            name=str(entry["name"]),
            url=str(entry["url"]),
            tier=str(entry.get("tier", "auto")),
            max_ctx=int(entry.get("max_ctx", 131072)),
            max_concurrent=int(entry.get("max_concurrent", 1)),
            max_memory_gib=float(entry.get("max_memory_gib", 0.0) or 0.0),
            models=models,
            weight=int(entry.get("weight", 1)),
            api_key=entry.get("api_key"),
            enabled=bool(entry.get("enabled", True)),
        )
    raise ValueError(f"Unsupported node config entry: {entry!r}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="serve_gateway.py",
        description="Zako Tier-A/B heterogeneous cluster gateway (zako-gateway)",
    )
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8990, help="Bind port (default: 8990)")
    p.add_argument(
        "--node",
        action="append",
        default=[],
        help=(
            "Backend node spec (repeatable), e.g. "
            "name=ftc,url=http://100.64.0.11:8989,tier=fast,max_ctx=131072,max_concurrent=1"
        ),
    )
    p.add_argument(
        "--config",
        default=None,
        help="Optional JSON config file with nodes and router settings",
    )
    p.add_argument(
        "--fast-ctx-threshold",
        type=int,
        default=32768,
        help="Prompt token threshold above which capacity tier is preferred (default: 32768)",
    )
    p.add_argument(
        "--health-interval",
        type=float,
        default=10.0,
        help="Background health probe interval in seconds (default: 10.0)",
    )
    p.add_argument(
        "--auth-db",
        default=None,
        help="Path to SQLite access-control DB (defaults to ~/.config/zako/access.db)",
    )
    p.add_argument(
        "--require-auth",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable API key authentication for inference endpoints",
    )
    p.add_argument(
        "--admin-key",
        default=None,
        help="Bootstrap admin API key (used only when initializing a fresh auth DB)",
    )
    _env_flush_shutdown = os.environ.get("ZAKO_FLUSH_USAGE_ON_SHUTDOWN")
    _default_flush_usage = not (
        _env_flush_shutdown is not None
        and _env_flush_shutdown.strip().lower() in ("0", "false", "no", "off")
    )
    p.add_argument(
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
    p.add_argument(
        "--usage-flush-interval",
        type=float,
        default=_default_flush_interval,
        help="Periodic batched SQLite WAL usage flush interval in seconds (default: 60.0; 0 disables periodic flushing)",
    )
    p.add_argument(
        "--allow-node-oversubscribe",
        action="store_true",
        default=False,
        help="Allow routing requests to a node even when it is at max_concurrent (disables strict_node_concurrency)",
    )
    p.add_argument(
        "--worker-secret",
        default=os.environ.get("ZAKO_WORKER_SECRET", ""),
        help="Shared secret for gateway<->worker X-Zako-Worker-Secret authentication (env: ZAKO_WORKER_SECRET)",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    nodes: List[BackendNode] = []
    fast_ctx_threshold = args.fast_ctx_threshold
    health_interval = args.health_interval
    worker_secret = str(args.worker_secret or "")

    if args.config:
        cfg = _load_config_file(Path(args.config))
        if "fast_ctx_threshold" in cfg and "--fast-ctx-threshold" not in (argv or sys.argv[1:]):
            fast_ctx_threshold = int(cfg["fast_ctx_threshold"])
        if "health_interval" in cfg and "--health-interval" not in (argv or sys.argv[1:]):
            health_interval = float(cfg["health_interval"])
        elif "health_interval_s" in cfg and "--health-interval" not in (argv or sys.argv[1:]):
            health_interval = float(cfg["health_interval_s"])
        if "worker_secret" in cfg and "--worker-secret" not in (argv or sys.argv[1:]) and not worker_secret:
            worker_secret = str(cfg["worker_secret"] or "")
        for entry in cfg.get("nodes", []):
            nodes.append(_build_node_from_entry(entry))

    for spec in args.node:
        nodes.append(parse_node_spec(spec))

    auth_cfg = resolve_auth_config(
        auth_db=args.auth_db,
        require_auth=args.require_auth,
        admin_key=args.admin_key,
    )
    access_controller = AccessController(
        db_path=auth_cfg.db_path,
        require_auth=auth_cfg.require_auth,
        bootstrap_admin_key=auth_cfg.bootstrap_admin_key,
        flush_interval_s=args.usage_flush_interval,
        flush_on_close=args.flush_usage_on_shutdown,
    )

    router = ClusterRouter(
        nodes=nodes,
        fast_ctx_threshold=fast_ctx_threshold,
        health_interval_s=health_interval,
        strict_node_concurrency=not args.allow_node_oversubscribe,
        worker_secret=worker_secret,
    )
    if nodes:
        router.probe_all()
    router.start_health_loop()

    server = create_gateway_server(
        args.host,
        args.port,
        router,
        access_controller,
        worker_secret=worker_secret,
    )

    def _handle_sig(signum: int, _frame: Any) -> None:
        print(f"\n[gateway] Shutting down (signal {signum})...", flush=True)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    ui_url = f"http://{display_host}:{args.port}"
    admin_url = f"{ui_url}/admin"
    api_url = f"{ui_url}/v1"

    if access_controller.bootstrap_admin_key:
        print(
            f"[auth] Bootstrap admin key created (save this!): {access_controller.bootstrap_admin_key}",
            flush=True,
        )

    print(
        f"\n=== zako-gateway ready ===\n"
        f"  Chat UI  : {ui_url}\n"
        f"  Admin UI : {admin_url}\n"
        f"  API / v1 : {api_url}\n"
        f"  Auth     : {'enabled' if access_controller.is_auth_enabled() else 'disabled'}\n"
        f"  Fast Ctx : <= {fast_ctx_threshold} tokens\n"
        f"  Health   : every {health_interval:g}s\n"
        f"  Nodes ({len(nodes)}):",
        flush=True,
    )
    if not nodes:
        print("    (none configured — add via --node, --config, or POST /admin/api/cluster/nodes)", flush=True)
    else:
        for n in nodes:
            status = "healthy" if n.healthy else f"unhealthy ({n.last_error or 'unreachable'})"
            print(
                f"    - {n.name:12s} {n.url}  tier={n.tier} max_ctx={n.max_ctx} "
                f"max_conc={n.max_concurrent} [{status}]",
                flush=True,
            )

    try:
        server.serve_forever()
    finally:
        router.stop_health_loop()
        server.server_close()
        if args.flush_usage_on_shutdown:
            access_controller.flush_usage_to_db()
        access_controller.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
