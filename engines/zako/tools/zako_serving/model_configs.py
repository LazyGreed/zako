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
}

DEFAULT_MODEL_PRESETS: list[dict[str, Any]] = [
    {
        "model_id": "qwen4-35b-a3b",
        "display_name": "Qwen4-35B-A3B",
        "track": "production",
        "quant": "Q4_K_M",
        "tier": "capacity",
        "max_ctx": 262144,
        "max_tokens": 32768,
        "max_slots": 4,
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
        "notes": "256K dynamic paged KV MoE flagship (35B total / 3B active).",
    },
    {
        "model_id": "gemma4-26b-a4b",
        "display_name": "Gemma4-26B-A4B",
        "track": "fast",
        "quant": "Q4_K_M",
        "tier": "fast",
        "max_ctx": 32768,
        "max_tokens": 16384,
        "max_slots": 8,
        "kv_mode": "bf16",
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
    keep_hot = bool(cfg.get("keep_hot", False))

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
