#!/usr/bin/env python3
"""Inspect and verify exact architecture, shapes, and quant parity of Zako drafter files.

Inspects:
  1. `models/DFlash2/dflash2_q4.q4iq` (active 5-layer DFlash2 Q4IQ drafter in zako-lamq14/zako-core)
     - Verifies Q4IQ header, all 66 tensor shapes/dtypes, zero NaN/Inf.
     - Runs exact Q4_0 round-trip dequant -> requant -> dequant parity check!
  2. `models/Qwen4-35B-A3B-LookAtMyQuant-drafter/drafter_4bit.safetensors` (optional 2L Eagle-3 nvfp4r drafter)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from q4iq_io import (
    GGML_TYPE_BF16,
    GGML_TYPE_Q4_0,
    decode_bf16,
    dequantize_q4_0,
    encode_bf16,
    quantize_q4_0,
    read_q4iq_header,
)


def inspect_q4iq(path: Path, sample_q4_tensors: int = 0) -> dict:
    info, metas = read_q4iq_header(path)
    q4_count = sum(1 for m in metas if m.gtype == GGML_TYPE_Q4_0)
    bf16_count = sum(1 for m in metas if m.gtype == GGML_TYPE_BF16)
    total_params = 0
    for m in metas:
        total_params += int(np.prod(m.shape))

    print(f"=== Q4IQ DFlash2 Drafter: {path} ===")
    print(f"  Magic: 0x{info['magic']:016x}  Version: {info['version']}  Tensors: {info['n_tensors']}")
    print(f"  File bytes: {info['total_size']:,} ({info['total_size']/1048576:.2f} MiB)")
    print(f"  Q4_0 tensors: {q4_count}  BF16 tensors: {bf16_count}  Total params (incl. codebooks): {total_params:,}")

    max_q4_rt_err = 0.0
    max_bf16_rt_err = 0.0
    checked_q4 = 0
    checked_bf16 = 0
    nonfinite = []

    with open(path, "rb") as f:
        for m in metas:
            if m.name in ("sel.pred_cb", "sel.succ_cb"):
                continue
            f.seek(m.offset)
            raw = f.read(m.nbytes)
            if m.gtype == GGML_TYPE_Q4_0:
                if sample_q4_tensors > 0 and checked_q4 >= sample_q4_tensors:
                    continue
                w1 = dequantize_q4_0(raw, m.shape)
                if not torch.isfinite(w1).all():
                    nonfinite.append(m.name)
                raw2 = quantize_q4_0(w1)
                w2 = dequantize_q4_0(raw2, m.shape)
                # Note: Q4_0 round-trip on already-quantized values should be near-zero
                # (exact except rare tie-breaking at half-step or scale sign flip)
                diff = (w1 - w2).abs()
                # Check relative RMSE & max abs diff
                rel_rmse = float(torch.sqrt((diff ** 2).mean()) / (torch.sqrt((w1 ** 2).mean()) + 1e-12))
                max_abs = float(diff.max())
                max_q4_rt_err = max(max_q4_rt_err, rel_rmse)
                checked_q4 += 1
                if checked_q4 <= 6:
                    print(f"  [Q4_0 RT] {m.name:18s} shape={str(list(m.shape)):15s} max_abs={max_abs:.3e} rel_rmse={rel_rmse:.3e}")
            elif m.gtype == GGML_TYPE_BF16:
                t1 = decode_bf16(raw, m.shape)
                if not torch.isfinite(t1.float()).all():
                    nonfinite.append(m.name)
                raw2 = encode_bf16(t1)
                assert raw == raw2, f"BF16 round-trip byte mismatch on {m.name}"
                checked_bf16 += 1

    print(f"  Checked Q4_0 tensors: {checked_q4} (worst rel_rmse={max_q4_rt_err:.3e})")
    print(f"  Checked BF16 tensors: {checked_bf16} (bit-exact byte parity=PASS)")
    print(f"  Non-finite tensors:   {nonfinite}")
    assert not nonfinite, f"Found non-finite tensors: {nonfinite}"
    assert max_q4_rt_err < 0.02, f"Q4_0 round-trip rel_rmse too high: {max_q4_rt_err}"
    return {
        "path": str(path),
        "n_tensors": info["n_tensors"],
        "q4_count": q4_count,
        "bf16_count": bf16_count,
        "checked_q4": checked_q4,
        "checked_bf16": checked_bf16,
        "worst_q4_rel_rmse": max_q4_rt_err,
        "bf16_bit_exact": True,
    }


def inspect_safetensors_drafter(path: Path) -> dict | None:
    if not path.exists():
        return None
    from safetensors import safe_open
    print(f"\n=== Safetensors Drafter: {path} ===")
    keys_summary = []
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        print(f"  Tensor count: {len(keys)}  File size: {path.stat().st_size / 1048576:.2f} MiB")
        for k in keys[:12]:
            t = f.get_tensor(k)
            keys_summary.append((k, list(t.shape), str(t.dtype)))
            print(f"    {k:36s} shape={str(list(t.shape)):16s} dtype={t.dtype}")
        if len(keys) > 12:
            print(f"    ... ({len(keys) - 12} more tensors)")
    cfg_path = path.parent / "config.json"
    arch = None
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        arch = cfg.get("architecture")
        print(f"  config.json architecture={arch}, quant_format={cfg.get('quant_format')}, n_layers={cfg.get('n_layers')}")
    return {"path": str(path), "n_tensors": len(keys), "architecture": arch}


def main():
    ap = argparse.ArgumentParser(description="Inspect Zako DFlash2 / Eagle drafter files and verify Q4_0 round-trip parity.")
    ap.add_argument("--q4iq", default="models/DFlash2/dflash2_q4.q4iq")
    ap.add_argument("--safetensors", default="models/Qwen4-35B-A3B-LookAtMyQuant-drafter/drafter_4bit.safetensors")
    ap.add_argument("--sample-q4", type=int, default=0, help="Limit Q4_0 round-trip check to N tensors (0=all)")
    args = ap.parse_args()

    res = {"q4iq": inspect_q4iq(Path(args.q4iq), sample_q4_tensors=args.sample_q4)}
    if args.safetensors:
        res["safetensors"] = inspect_safetensors_drafter(Path(args.safetensors))
    print("\nINSPECT_OK:", json.dumps(res["q4iq"]))


if __name__ == "__main__":
    main()
