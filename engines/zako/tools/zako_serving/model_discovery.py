"""Public, tenant-scoped model metadata; never publish backend credentials or URLs."""
from __future__ import annotations

import time
from typing import Any

FIELDS = frozenset({"id", "object", "created", "owned_by", "aliases",
    "context_window", "max_output_tokens", "default_max_tokens",
    "default_reasoning_effort", "track", "family", "weight_format",
    "pin", "lazy_load", "idle_timeout_sec", "engine_state", "engine_loaded",
    "max_concurrent", "context_safety_margin", "kv_mode", "routing_eligible",
    "worker_count", "available_slots", "metadata_source"})


def positive_int(value: Any) -> int | None:
    return value if type(value) is int and value > 0 else None


def public_model(entry: dict, auth=None) -> dict | None:
    mid = entry.get("id")
    if not isinstance(mid, str) or not mid:
        return None
    if auth is not None and "*" not in auth.allowed_models and mid not in auth.allowed_models:
        return None
    result = {k:v for k,v in entry.items() if k in FIELDS}
    result.update(id=mid, object="model")
    result.setdefault("owned_by", "zako")
    result.setdefault("created", int(time.time()))
    if auth is not None:
        for field, limit in (("context_window", auth.eff_max_ctx),
                             ("max_output_tokens", auth.eff_max_tokens),
                             ("default_max_tokens", auth.eff_max_tokens),
                             ("max_concurrent", auth.eff_max_concurrent)):
            value = positive_int(result.get(field))
            if value is not None:
                result[field] = min(value, limit)
        result["limits"] = {"max_context_tokens": auth.eff_max_ctx,
                            "max_output_tokens": auth.eff_max_tokens,
                            "max_requests_per_minute": auth.eff_max_rpm,
                            "max_concurrent_requests": auth.eff_max_concurrent}
    context = positive_int(result.get("context_window"))
    output = positive_int(result.get("max_output_tokens"))
    if context and output:
        result["max_output_tokens"] = min(context, output)
    return result


def context_model(ctx) -> dict:
    entry = {"id":ctx.model_id, "object":"model", "owned_by":"zako",
             "created":int(time.time()), "context_window":ctx.max_seq,
             "max_output_tokens":min(32768, ctx.default_max_tokens),
             "default_max_tokens":ctx.default_max_tokens,
             "default_reasoning_effort":ctx.default_reasoning_effort,
             "max_concurrent":getattr(ctx,"max_concurrent",1),
             "context_safety_margin":getattr(ctx,"context_safety_margin",0),
             "metadata_source":"worker"}
    for attr,key in (("model_aliases","aliases"),("resolved_track","track"),
                     ("resolved_family","family"),("resolved_weight_format","weight_format"),
                     ("pin","pin"),("lazy_load","lazy_load"),("idle_timeout_sec","idle_timeout_sec")):
        value = getattr(ctx,attr,None)
        if value is not None:
            entry[key] = value
    return entry
