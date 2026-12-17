"""Public, tenant-scoped model metadata; never publish backend credentials or URLs."""
from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any

FIELDS = frozenset({"id", "object", "created", "owned_by", "aliases",
    "context_window", "max_output_tokens", "default_max_tokens",
    "default_reasoning_effort", "supports_thinking", "reasoning_efforts",
    "supports_vision", "supports_audio",
    "track", "family", "weight_format",
    "pin", "lazy_load", "idle_timeout_sec", "engine_state", "engine_loaded",
    "execution_slots", "max_concurrent", "max_queue", "context_safety_margin",
    "kv_mode", "routing_eligible", "worker_count", "available_slots",
    "max_memory_gib", "metadata_source"})


def positive_int(value: Any) -> int | None:
    return value if type(value) is int and value > 0 else None


def normalize_model_key(name: str) -> str:
    return str(name or "").strip().lower()


def resolve_model_alias(
    requested_model: str,
    catalog_entries: Iterable[dict[str, Any]],
) -> str:
    """Resolve a requested model ID or alias (case-insensitively) to its canonical model ID."""
    raw = str(requested_model or "").strip()
    if not raw:
        return ""
    norm = normalize_model_key(raw)
    alias_map: dict[str, str] = {}
    for entry in catalog_entries:
        if not isinstance(entry, dict):
            continue
        cid = str(entry.get("id") or entry.get("model_id") or "").strip()
        if not cid or cid == "*":
            continue
        if cid == raw:
            return cid
        alias_map.setdefault(normalize_model_key(cid), cid)
        raw_aliases = entry.get("aliases")
        if isinstance(raw_aliases, (list, tuple, set)):
            for alias in raw_aliases:
                if isinstance(alias, str) and alias.strip():
                    alias_map.setdefault(normalize_model_key(alias), cid)
    return alias_map.get(norm, raw)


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
    context = positive_int(result.get("context_window"))
    output = positive_int(result.get("max_output_tokens"))
    if context and output:
        result["max_output_tokens"] = min(context, output)
        output = result["max_output_tokens"]
    conc_cap = positive_int(result.get("max_concurrent")) or positive_int(result.get("execution_slots"))
    avail = result.get("available_slots")
    if type(avail) is int:
        avail = max(0, avail)
        if conc_cap is not None:
            avail = min(avail, conc_cap)
        result["available_slots"] = avail
    if auth is not None:
        eff_limit_ctx = min(auth.eff_max_ctx, context) if context is not None else auth.eff_max_ctx
        eff_limit_out = min(auth.eff_max_tokens, output) if output is not None else auth.eff_max_tokens
        if eff_limit_ctx and eff_limit_out:
            eff_limit_out = min(eff_limit_ctx, eff_limit_out)
        eff_limit_conc = (
            min(auth.eff_max_concurrent, conc_cap)
            if conc_cap is not None
            else auth.eff_max_concurrent
        )
        result["limits"] = {
            "max_context_tokens": eff_limit_ctx,
            "max_output_tokens": eff_limit_out,
            "max_requests_per_minute": auth.eff_max_rpm,
            "max_concurrent_requests": eff_limit_conc,
        }
    return result


def context_model(ctx) -> dict:
    slots = getattr(ctx, "execution_slots", getattr(ctx, "max_concurrent", 1))
    max_conc = getattr(ctx, "max_concurrent", slots)
    raw_active = getattr(ctx, "active_requests", 0)
    active = raw_active if type(raw_active) is int and raw_active >= 0 else 0
    is_gemma4 = "gemma" in str(getattr(ctx, "resolved_family", "") or ctx.model_id).lower()
    reasoning_efforts = ["off", "high"] if is_gemma4 else ["off", "low", "medium", "high", "xhigh"]
    entry = {"id": ctx.model_id, "object": "model", "owned_by": "zako",
             "created": int(time.time()), "context_window": ctx.max_seq,
             "max_output_tokens": min(32768, ctx.default_max_tokens),
             "default_max_tokens": ctx.default_max_tokens,
             "default_reasoning_effort": ctx.default_reasoning_effort,
             "supports_thinking": True,
             "reasoning_efforts": reasoning_efforts,
             "supports_vision": bool(getattr(ctx, "supports_vision", False)),
             "supports_audio": bool(getattr(ctx, "supports_audio", False)),
             "execution_slots": slots,
             "max_concurrent": max_conc,
             "available_slots": max(0, int(max_conc) - active),
             "max_queue": getattr(ctx, "max_queue", 0),
             "context_safety_margin": getattr(ctx, "context_safety_margin", 0),
             "metadata_source": "worker"}
    for attr, key in (("model_aliases", "aliases"), ("resolved_track", "track"),
                      ("resolved_family", "family"), ("resolved_weight_format", "weight_format"),
                      ("kv_mode", "kv_mode"), ("pin", "pin"), ("lazy_load", "lazy_load"),
                      ("idle_timeout_sec", "idle_timeout_sec"), ("max_memory_gib", "max_memory_gib")):
        value = getattr(ctx, attr, None)
        if value is not None:
            entry[key] = value
    if hasattr(ctx, "lifecycle_snapshot"):
        lc = ctx.lifecycle_snapshot()
        entry["engine_state"] = lc.get("engine_state")
        entry["engine_loaded"] = bool(lc.get("engine_loaded", False))
    return entry


def _norm_kv(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower()
    return cleaned or None


def _empty_observed(model_id: str) -> dict[str, Any]:
    return {
        "model_id": model_id,
        "available": False,
        "worker_count": 0,
        "max_seq": None,
        "max_output": None,
        "max_concurrent": None,
        "execution_slots": None,
        "total_slots": 0,
        "max_queue": None,
        "kv": None,
        "engine_state": None,
        "nodes": [],
    }


def _extract_planned_view(cfg: dict[str, Any]) -> dict[str, Any]:
    max_slots = positive_int(cfg.get("max_slots")) or 1
    return {
        "max_seq": positive_int(cfg.get("max_ctx")),
        "max_output": positive_int(cfg.get("max_tokens")),
        "max_concurrent": max_slots,
        "execution_slots": max_slots,
        "kv": _norm_kv(cfg.get("kv_mode")),
        "enabled": bool(cfg.get("enabled", True)),
        "keep_hot": bool(cfg.get("keep_hot", False)),
        "idle_timeout_sec": int(cfg.get("idle_timeout_sec", 0) or 0),
        "tier": cfg.get("tier"),
        "track": cfg.get("track"),
    }


POLICY_DRIFT_FIELDS = frozenset({"catalog", "availability", "max_seq", "max_output"})
WORKER_OWNED_DRIFT_FIELDS = frozenset({"max_concurrent", "kv"})


def compute_model_drift(
    planned: dict[str, Any] | None,
    observed: dict[str, Any],
    *,
    include_worker_fields: bool = True,
) -> dict[str, Any]:
    """Compare planned catalog config against observed live worker runtime config.

    Gateway-enforced policy fields (`catalog`, `availability`, `max_seq`, `max_output`)
    carry `scope="policy"` and warning/error severities. Worker-owned runtime fields
    (`max_concurrent`, `kv`) carry `scope="worker"` and `severity="info"` so callers
    can distinguish actionable policy drift (`has_policy_drift`, `policy_diffs`) from
    informational per-worker runtime differences (`worker_diffs`).
    """
    diffs: list[dict[str, Any]] = []
    worker_diffs: list[dict[str, Any]] = []
    obs_available = bool(observed.get("available", False))

    if planned is None:
        diffs.append({
            "field": "catalog",
            "planned": None,
            "observed": "running" if obs_available else "observed",
            "severity": "warning",
            "scope": "policy",
            "reason": "Model is observed on live workers but missing from planned catalog",
        })
        return {
            "has_drift": True,
            "has_policy_drift": True,
            "status": "unplanned",
            "policy_status": "unplanned",
            "count": len(diffs),
            "policy_count": len(diffs),
            "fields": [d["field"] for d in diffs],
            "policy_fields": [d["field"] for d in diffs],
            "diffs": diffs,
            "policy_diffs": list(diffs),
            "worker_diffs": [],
        }

    planned_enabled = bool(planned.get("enabled", True))
    if planned_enabled and not obs_available:
        diffs.append({
            "field": "availability",
            "planned": True,
            "observed": False,
            "severity": "error",
            "scope": "policy",
            "reason": "Planned enabled model has no healthy eligible worker",
        })
    elif not planned_enabled and obs_available:
        diffs.append({
            "field": "availability",
            "planned": False,
            "observed": True,
            "severity": "warning",
            "scope": "policy",
            "reason": "Planned disabled model is currently served by a live worker",
        })

    if obs_available:
        for field_name, label in (
            ("max_seq", "Context window (max_seq)"),
            ("max_output", "Max output tokens (max_output)"),
        ):
            p_val = planned.get(field_name)
            o_val = observed.get(field_name)
            if p_val is not None and o_val is not None and p_val != o_val:
                diffs.append({
                    "field": field_name,
                    "planned": p_val,
                    "observed": o_val,
                    "severity": "warning",
                    "scope": "policy",
                    "reason": f"{label} drifted: planned {p_val}, observed {o_val}",
                })

        p_conc = planned.get("max_concurrent")
        o_conc = observed.get("max_concurrent")
        if p_conc is not None and o_conc is not None and p_conc != o_conc:
            worker_diffs.append({
                "field": "max_concurrent",
                "planned": p_conc,
                "observed": o_conc,
                "severity": "info",
                "scope": "worker",
                "reason": f"Execution slots (max_concurrent) worker-owned difference: planned {p_conc}, observed {o_conc}",
            })

        p_kv = _norm_kv(planned.get("kv"))
        o_kv = _norm_kv(observed.get("kv"))
        if p_kv is not None and o_kv is not None and p_kv != o_kv:
            worker_diffs.append({
                "field": "kv",
                "planned": p_kv,
                "observed": o_kv,
                "severity": "info",
                "scope": "worker",
                "reason": f"KV cache mode worker-owned difference: planned {p_kv}, observed {o_kv}",
            })

    policy_diffs = list(diffs)
    if include_worker_fields and worker_diffs:
        diffs.extend(worker_diffs)

    return {
        "has_drift": bool(diffs),
        "has_policy_drift": bool(policy_diffs),
        "status": "drifted" if diffs else "in_sync",
        "policy_status": "drifted" if policy_diffs else "in_sync",
        "count": len(diffs),
        "policy_count": len(policy_diffs),
        "fields": [d["field"] for d in diffs],
        "policy_fields": [d["field"] for d in policy_diffs],
        "diffs": diffs,
        "policy_diffs": policy_diffs,
        "worker_diffs": worker_diffs,
    }


def reconcile_model_catalog(
    planned_configs: list[dict[str, Any]],
    observed_by_model: dict[str, dict[str, Any]],
    *,
    include_worker_fields: bool = True,
) -> dict[str, Any]:
    """Separate planned catalog config from observed runtime config and compute drift."""
    planned_ids: set[str] = set()
    reconciled: list[dict[str, Any]] = []
    drifted_items: list[dict[str, Any]] = []
    policy_drifted_items: list[dict[str, Any]] = []

    for cfg in planned_configs:
        mid = str(cfg.get("model_id") or "").strip()
        if not mid:
            continue
        planned_ids.add(mid)
        planned = _extract_planned_view(cfg)
        observed = dict(observed_by_model.get(mid) or _empty_observed(mid))
        observed.setdefault("model_id", mid)
        drift = compute_model_drift(
            planned,
            observed,
            include_worker_fields=include_worker_fields,
        )
        entry = dict(cfg)
        entry["planned"] = planned
        entry["observed"] = observed
        entry["drift"] = drift
        entry["config_drift"] = drift
        reconciled.append(entry)
        if drift["has_drift"]:
            item = {
                "model_id": mid,
                "status": drift["status"],
                "has_policy_drift": drift["has_policy_drift"],
                "fields": list(drift["fields"]),
                "policy_fields": list(drift["policy_fields"]),
                "diffs": list(drift["diffs"]),
            }
            drifted_items.append(item)
            if drift["has_policy_drift"]:
                policy_drifted_items.append(item)

    unplanned_models: list[dict[str, Any]] = []
    for mid, raw_obs in sorted(observed_by_model.items()):
        if mid in planned_ids:
            continue
        observed = dict(raw_obs)
        observed.setdefault("model_id", mid)
        drift = compute_model_drift(
            None,
            observed,
            include_worker_fields=include_worker_fields,
        )
        unplanned_entry = {
            "model_id": mid,
            "planned": None,
            "observed": observed,
            "drift": drift,
            "config_drift": drift,
        }
        unplanned_models.append(unplanned_entry)
        item = {
            "model_id": mid,
            "status": drift["status"],
            "has_policy_drift": drift["has_policy_drift"],
            "fields": list(drift["fields"]),
            "policy_fields": list(drift["policy_fields"]),
            "diffs": list(drift["diffs"]),
        }
        drifted_items.append(item)
        policy_drifted_items.append(item)

    return {
        "models": reconciled,
        "planned_models": [dict(c) for c in planned_configs],
        "observed_models": [dict(v) for _, v in sorted(observed_by_model.items())],
        "unplanned_models": unplanned_models,
        "config_drift": {
            "has_drift": bool(drifted_items),
            "has_policy_drift": bool(policy_drifted_items),
            "drifted_count": len(drifted_items),
            "policy_drifted_count": len(policy_drifted_items),
            "drifted_models": [item["model_id"] for item in drifted_items],
            "policy_drifted_models": [item["model_id"] for item in policy_drifted_items],
            "unplanned_models": [u["model_id"] for u in unplanned_models],
            "items": drifted_items,
        },
    }
