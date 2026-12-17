"""Per-model configuration schema & LiteLLM-inspired resource usage calculator."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

KV_BYTES_PER_ELEM: dict[str, float] = {
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
    "fp4": 0.5,
    "nvfp4": 0.5,
    "e2m1": 0.5,
    "turbo4": 132.0 / 256.0,
    "turbo3": 100.0 / 256.0,
}

DEFAULT_MODEL_PRESETS: list[dict[str, Any]] = [
    {
        "model_id": "qwen4-35b-a3b",
        "display_name": "Qwen4-35B-A3B",
        "track": "production",
        "quant": "Q4_K_M",
        "tier": "capacity",
        "max_ctx": 131072,
        "max_tokens": 32768,
        "max_slots": 1,
        "kv_mode": "fp8",
        "weights_gib": 20.4,
        "num_layers": 40,
        "num_kv_heads": 4,
        "head_dim": 128,
        "dflash_gib": 1.2,
        "runtime_overhead_gib": 1.1,
        "rpm_limit": 120,
        "tpm_limit": 240000,
        "enabled": True,
        "keep_hot": False,
        "idle_timeout_sec": 300,
        "notes": "128K dynamic paged KV MoE flagship (35B total / 3B active).",
    },
    {
        "model_id": "gemma-4-26b-a4b-it",
        "display_name": "Gemma-4-26B-A4B-IT",
        "track": "fast",
        "quant": "G4FP4",
        "tier": "fast",
        "max_ctx": 65536,
        "max_tokens": 8192,
        "max_slots": 1,
        "kv_mode": "fp8",
        "weights_gib": 15.2,
        "num_layers": 32,
        "num_kv_heads": 4,
        "head_dim": 128,
        "dflash_gib": 0.8,
        "runtime_overhead_gib": 1.7,
        "rpm_limit": 240,
        "tpm_limit": 480000,
        "enabled": True,
        "keep_hot": False,
        "idle_timeout_sec": 300,
        "notes": "Low-latency MoE workhorse (26B total / 4B active) for fast tier.",
    },
    {
        "model_id": "gemma-4-12b-it",
        "display_name": "Gemma 4 12B IT",
        "track": "gemma4",
        "quant": "G4FP4",
        "tier": "fast",
        "max_ctx": 131072,
        "max_tokens": 32768,
        "max_slots": 1,
        "kv_mode": "fp8",
        "weights_gib": 8.6,
        "num_layers": 48,
        "num_kv_heads": 8,
        "head_dim": 256,
        "dflash_gib": 0.0,
        "runtime_overhead_gib": 1.2,
        "rpm_limit": 240,
        "tpm_limit": 480000,
        "enabled": True,
        "keep_hot": False,
        "idle_timeout_sec": 300,
        "notes": "Dense 12B Gemma 4 instruct model (fits 16 GiB GPUs with FP8 KV).",
    },
]

_GIB = 1024**3


def calculate_model_resources(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Compute memory footprint, KV cache cost, tier recommendation, and VRAM fit."""
    kv_mode = str(cfg.get("kv_mode", "bf16")).lower()
    if kv_mode not in KV_BYTES_PER_ELEM:
        supported = ", ".join(sorted(KV_BYTES_PER_ELEM))
        raise ValueError(f"Unsupported kv_mode {kv_mode!r}; expected one of: {supported}")

    weights_gib = float(cfg.get("weights_gib", 0.0))
    num_layers = int(cfg.get("num_layers", 0))
    num_kv_heads = int(cfg.get("num_kv_heads", 0))
    head_dim = int(cfg.get("head_dim", 0))
    max_ctx = int(cfg.get("max_ctx", 0))
    max_slots = int(cfg.get("max_slots", 1))
    dflash_gib = float(cfg.get("dflash_gib", 0.0))

    bytes_per_elem = KV_BYTES_PER_ELEM[kv_mode]
    # 2 tensors per layer per token (Key + Value)
    kv_bytes_per_token = 2.0 * num_layers * num_kv_heads * head_dim * bytes_per_elem
    kv_per_slot_gib = (kv_bytes_per_token * max_ctx) / _GIB
    kv_total_gib = kv_per_slot_gib * max_slots

    explicit_overhead = cfg.get("runtime_overhead_gib")
    if explicit_overhead is not None:
        runtime_overhead_gib = float(explicit_overhead)
    else:
        base_overhead = float(cfg.get("base_overhead_gib", 0.5))
        runtime_overhead_gib = base_overhead + 0.15 * max_slots

    total_memory_gib = weights_gib + kv_total_gib + dflash_gib + runtime_overhead_gib
    recommended_tier = "fast" if max_ctx <= 32768 else "capacity"
    raw_keep_hot = cfg.get("keep_hot", False)
    if isinstance(raw_keep_hot, str):
        keep_hot = raw_keep_hot.strip().lower() not in ("0", "false", "no", "off", "")
    else:
        keep_hot = bool(raw_keep_hot)

    result: dict[str, Any] = {
        "weights_gib": round(weights_gib, 4),
        "kv_bytes_per_token": kv_bytes_per_token,
        "kv_per_slot_gib": round(kv_per_slot_gib, 4),
        "kv_total_gib": round(kv_total_gib, 4),
        "dflash_gib": round(dflash_gib, 4),
        "runtime_overhead_gib": round(runtime_overhead_gib, 4),
        "total_memory_gib": round(total_memory_gib, 4),
        "recommended_tier": recommended_tier,
        "keep_hot": keep_hot,
        "residency_mode": "hot_pinned" if keep_hot else "on_demand",
    }

    host_vram_raw = cfg.get("host_vram_gib")
    if host_vram_raw is not None:
        host_vram_gib = float(host_vram_raw)
        if host_vram_gib > 0:
            headroom_gib = host_vram_gib - total_memory_gib
            utilization_pct = (total_memory_gib / host_vram_gib) * 100.0
            result["host_vram_gib"] = round(host_vram_gib, 4)
            result["headroom_gib"] = round(headroom_gib, 4)
            result["utilization_pct"] = round(utilization_pct, 2)
            result["fits_host"] = total_memory_gib <= host_vram_gib

    return result


def _preset_for_model(model_id: str = "", family: str | None = None) -> dict[str, Any]:
    """Return best matching DEFAULT_MODEL_PRESETS entry for a model_id/family."""
    low_id = (model_id or "").strip().lower()
    low_fam = (family or "").strip().lower()
    is_gemma = "gemma" in low_id or "gemma" in low_fam
    if is_gemma:
        is_12b = "12b" in low_id or "12b" in low_fam
        target_id = "gemma-4-12b-it" if is_12b else "gemma-4-26b-a4b-it"
    else:
        target_id = "qwen4-35b-a3b"
    for preset in DEFAULT_MODEL_PRESETS:
        if preset["model_id"] == target_id:
            return dict(preset)
    return dict(DEFAULT_MODEL_PRESETS[0])


def compute_budget_max_slots(
    max_memory_gib: float,
    *,
    model_id: str = "",
    family: str | None = None,
    max_ctx: int | None = None,
    kv_mode: str | None = None,
    max_slots_cap: int = 8,
    model_cfg: Mapping[str, Any] | None = None,
) -> int:
    """Compute maximum safe concurrent slots fitting within max_memory_gib (min 1)."""
    budget = float(max_memory_gib or 0.0)
    if budget <= 0.0:
        return 1
    cap = max(1, int(max_slots_cap))
    base = dict(model_cfg) if model_cfg is not None else _preset_for_model(model_id, family)
    if max_ctx is not None and int(max_ctx) > 0:
        base["max_ctx"] = int(max_ctx)
    if kv_mode:
        norm_kv = str(kv_mode).strip().lower()
        if norm_kv in KV_BYTES_PER_ELEM:
            base["kv_mode"] = norm_kv
    best = 1
    for slots in range(1, cap + 1):
        probe = dict(base)
        probe["max_slots"] = slots
        probe["host_vram_gib"] = budget
        res = calculate_model_resources(probe)
        if res["total_memory_gib"] <= budget:
            best = slots
        else:
            break
    return max(1, best)
