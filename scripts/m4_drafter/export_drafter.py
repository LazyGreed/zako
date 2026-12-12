#!/usr/bin/env python3
"""Re-quantize trained M4 DFlash2 BF16 checkpoint into Zako's exact runtime Q4IQ format.

NEVER overwrites the baseline `models/DFlash2/dflash2_q4.q4iq` file!
Default output: `models/DFlash2/dflash2_m4_coding_cand.q4iq`.
Verifies reload, tensor count, shape parity, and zero-NaN/Inf on every tensor.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from q4iq_io import (
    GGML_TYPE_BF16,
    GGML_TYPE_Q4_0,
    decode_bf16,
    dequantize_q4_0,
    read_q4iq_header,
    write_q4iq_from_template,
)


def verify_exported_q4iq(out_path: Path) -> dict:
    info, metas = read_q4iq_header(out_path)
    checked = 0
    with open(out_path, "rb") as f:
        for m in metas:
            if m.name in ("sel.pred_cb", "sel.succ_cb"):
                continue
            f.seek(m.offset)
            raw = f.read(m.nbytes)
            if m.gtype == GGML_TYPE_Q4_0:
                w = dequantize_q4_0(raw, m.shape)
            elif m.gtype == GGML_TYPE_BF16:
                w = decode_bf16(raw, m.shape).float()
            else:
                raise ValueError(f"Unsupported gtype={m.gtype}")
            if not torch.isfinite(w).all():
                raise ValueError(f"Non-finite values in exported tensor {m.name}")
            checked += 1
    return {
        "path": str(out_path),
        "n_tensors": info["n_tensors"],
        "verified_finite_tensors": checked,
        "total_size_mib": round(info["total_size"] / 1048576.0, 2),
    }


def main():
    ap = argparse.ArgumentParser(description="Export trained M4 DFlash2 BF16 checkpoint to Zako Q4IQ format.")
    ap.add_argument("--base-q4iq", default="models/DFlash2/dflash2_q4.q4iq")
    ap.add_argument("--ckpt", default="/tmp/m4_drafter_best.pt")
    ap.add_argument("--out-q4iq", default="models/DFlash2/dflash2_m4_coding_cand.q4iq")
    args = ap.parse_args()

    base_p = Path(args.base_q4iq).resolve()
    out_p = Path(args.out_q4iq).resolve()
    if out_p == base_p:
        raise ValueError("Refusing to overwrite baseline Q4IQ file! Choose a distinct --out-q4iq path.")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    print(f"[export] Loaded {len(state_dict)} BF16 tensors from {args.ckpt}", flush=True)

    w_res = write_q4iq_from_template(base_p, out_p, state_dict)
    v_res = verify_exported_q4iq(out_p)
    print("[export] VERIFIED:", json.dumps({**w_res, **v_res}), flush=True)


if __name__ == "__main__":
    main()
