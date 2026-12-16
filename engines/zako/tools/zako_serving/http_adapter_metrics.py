"""Live load, RAM, observed model inventory, and node capability metrics for http_adapter."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Union

from .model_discovery import context_model, public_model
from .service import MultiModelRouter, ServerContext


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


def _compute_live_load(
    ctx: Union[ServerContext, MultiModelRouter], is_pool: bool
) -> Dict[str, Any]:
    if is_pool:
        ctxs = list(ctx.contexts.values())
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
        return {
            "models": models,
            "max_ctx": max_ctx,
            "execution_slots": max_concurrent,
            "max_concurrent": max_concurrent,
            "max_queue": max_queue,
            "model_slots": model_slots,
            "active_requests": active_requests,
            "queue_depth": queue_depth,
        }
    qs = ctx.queue_stats() if hasattr(ctx, "queue_stats") else {}
    model_id = getattr(ctx, "model_id", None)
    slots = int(
        qs.get(
            "execution_slots",
            qs.get("max_concurrent", getattr(ctx, "execution_slots", getattr(ctx, "max_concurrent", 1))),
        )
        or 1
    )
    return {
        "models": [model_id] if model_id else [],
        "max_ctx": int(getattr(ctx, "max_seq", 0) or 0),
        "execution_slots": slots,
        "max_concurrent": slots,
        "max_queue": int(qs.get("max_queue", getattr(ctx, "max_queue", 0)) or 0),
        "model_slots": {model_id: slots} if model_id else {},
        "active_requests": int(qs.get("active_requests", 0) or 0),
        "queue_depth": int(qs.get("queue_depth", 0) or 0),
    }


def _collect_observed_models(
    ctx: Union[ServerContext, MultiModelRouter],
    is_pool: bool,
    *,
    draining: bool = False,
) -> Dict[str, Dict[str, Any]]:
    ctxs = list(ctx.contexts.values()) if is_pool else [ctx]
    observed: Dict[str, Dict[str, Any]] = {}
    for c in ctxs:
        mid = str(getattr(c, "model_id", "") or "").strip()
        if not mid:
            continue
        code, snap = c.health_snapshot() if hasattr(c, "health_snapshot") else (200, {})
        ready = (200 <= int(code) < 300) and bool(snap.get("ready", True)) and not draining
        slots = int(
            snap.get(
                "execution_slots",
                snap.get("max_concurrent", getattr(c, "execution_slots", getattr(c, "max_concurrent", 1))),
            )
            or 1
        )
        max_seq = snap.get("max_seq", getattr(c, "max_seq", None))
        default_max_tokens = getattr(c, "default_max_tokens", None)
        max_output = snap.get(
            "max_output_tokens",
            min(32768, default_max_tokens) if isinstance(default_max_tokens, int) and default_max_tokens > 0 else None,
        )
        max_queue = snap.get("max_queue", getattr(c, "max_queue", None))
        kv_raw = snap.get("kv_mode", getattr(c, "kv_mode", None))
        kv_val = str(kv_raw).strip().lower() if isinstance(kv_raw, str) and kv_raw.strip() else None
        engine_state = snap.get("engine_state")
        observed[mid] = {
            "model_id": mid,
            "available": ready,
            "worker_count": 1 if ready else 0,
            "max_seq": max_seq if isinstance(max_seq, int) and max_seq > 0 else None,
            "max_output": max_output if isinstance(max_output, int) and max_output > 0 else None,
            "max_concurrent": slots,
            "execution_slots": slots,
            "total_slots": slots if ready else 0,
            "max_queue": int(max_queue) if isinstance(max_queue, int) and max_queue >= 0 else None,
            "kv": kv_val,
            "engine_state": engine_state,
            "nodes": [
                {
                    "node": "local",
                    "tier": "standalone",
                    "healthy": ready,
                    "eligible": ready,
                    "max_seq": max_seq if isinstance(max_seq, int) and max_seq > 0 else None,
                    "max_output": max_output if isinstance(max_output, int) and max_output > 0 else None,
                    "max_concurrent": slots,
                    "execution_slots": slots,
                    "max_queue": int(max_queue) if isinstance(max_queue, int) and max_queue >= 0 else None,
                    "kv": kv_val,
                    "engine_state": engine_state,
                    "engine_loaded": bool(snap.get("engine_loaded", ready)),
                }
            ],
        }
    return observed


def get_node_capabilities(
    ctx: Union[ServerContext, MultiModelRouter],
    is_pool: bool,
    node_capabilities_fn: Optional[Callable[[], Dict[str, Any]]],
    draining_flag: List[bool],
) -> Dict[str, Any]:
    if node_capabilities_fn is not None:
        caps = dict(node_capabilities_fn())
        caps["draining"] = bool(caps.get("draining", False) or draining_flag[0])
        return caps
    load = _compute_live_load(ctx, is_pool)
    if is_pool:
        max_mem = max(
            (float(getattr(c, "max_memory_gib", 0.0) or 0.0) for c in ctx.contexts.values()),
            default=0.0,
        )
    else:
        max_mem = float(getattr(ctx, "max_memory_gib", 0.0) or 0.0)
    return {
        "models": load["models"],
        "max_ctx": load["max_ctx"],
        "execution_slots": load["execution_slots"],
        "max_concurrent": load["max_concurrent"],
        "max_memory_gib": max_mem,
        "max_queue": load["max_queue"],
        "model_slots": load["model_slots"],
        "active_requests": load["active_requests"],
        "queue_depth": load["queue_depth"],
        "vram_total_mib": 0.0,
        "vram_free_mib": 0.0,
        "ram_available_mib": _read_ram_available_mib(),
        "draining": bool(draining_flag[0]),
    }
