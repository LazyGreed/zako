#!/usr/bin/env python3
"""Exact Q4IQ (DFlash2) binary reader, writer, and Q4_0 quant/dequant codec.

Matches `engines/zako/csrc/lamq14_sm120/lamq_dflash2_sm120.cuh` bit-for-bit:
  - Magic: 0x31514934514E434E ("NCNQ4IQ1"), version=1
  - GGML_TYPE_Q4_0 (gtype=2): block size 32, 18 bytes/block = fp16 scale d + 16 packed bytes.
    Low nibbles qs[0..15] & 0xF -> elements 0..15; high nibbles qs[0..15] >> 4 -> elements 16..31.
    Dequant: (q - 8) * float(fp16(d)).
  - GGML_TYPE_BF16 (gtype=30): raw uint16 bfloat16 little-endian.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

DF_Q4IQ_MAGIC = 0x31514934514E434E
Q4IQ_VERSION = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_BF16 = 30
Q4_0_BLOCK_SIZE = 32
Q4_0_BLOCK_BYTES = 18
HEADER_FMT = "<QIIQQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 32
ENTRY_FMT = "<128sQQIIqqqq"
ENTRY_SIZE = struct.calcsize(ENTRY_FMT)    # 176
DEFAULT_DATA_OFFSET = 524288
ALIGN_BYTES = 256


@dataclass
class Q4IQTensorMeta:
    name: str
    offset: int
    nbytes: int
    gtype: int
    ndim: int
    shape: Tuple[int, ...]


def read_q4iq_header(path: str | Path) -> Tuple[dict, List[Q4IQTensorMeta]]:
    path = Path(path)
    with open(path, "rb") as f:
        hdr = struct.unpack(HEADER_FMT, f.read(HEADER_SIZE))
        magic, version, n_tensors, data_offset, total_size = hdr
        if magic != DF_Q4IQ_MAGIC:
            raise ValueError(f"Bad Q4IQ magic: 0x{magic:016x} (expected 0x{DF_Q4IQ_MAGIC:016x})")
        metas: List[Q4IQTensorMeta] = []
        for _ in range(n_tensors):
            raw = f.read(ENTRY_SIZE)
            name_b, off, nb, gt, nd, s0, s1, s2, s3 = struct.unpack(ENTRY_FMT, raw)
            name = name_b.split(b"\x00", 1)[0].decode("utf-8")
            shape = tuple(int(x) for x in (s0, s1, s2, s3)[:nd])
            metas.append(Q4IQTensorMeta(name, off, nb, gt, nd, shape))
    info = {
        "magic": magic,
        "version": version,
        "n_tensors": n_tensors,
        "data_offset": data_offset,
        "total_size": total_size,
    }
    return info, metas


def dequantize_q4_0(raw_bytes: bytes | np.ndarray, shape: Tuple[int, ...]) -> torch.Tensor:
    """Dequantize Q4_0 raw bytes into float32 torch.Tensor of `shape` (last dim % 32 == 0)."""
    M = int(np.prod(shape[:-1]))
    N = int(shape[-1])
    assert N % Q4_0_BLOCK_SIZE == 0, f"N={N} must be divisible by 32"
    nb = N // Q4_0_BLOCK_SIZE
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(M * nb, Q4_0_BLOCK_BYTES)
    d = arr[:, :2].copy().view(np.float16).astype(np.float32)  # [M*nb, 1]
    qs = arr[:, 2:]  # [M*nb, 16]
    lo = (qs & 0x0F).astype(np.float32) - 8.0
    hi = (qs >> 4).astype(np.float32) - 8.0
    w = np.concatenate([lo, hi], axis=1) * d  # [M*nb, 32]
    return torch.from_numpy(w.reshape(shape).copy())


def quantize_q4_0(weight: torch.Tensor) -> bytes:
    """Quantize float32/bf16 tensor of shape [..., N] (N % 32 == 0) into exact GGML Q4_0 bytes."""
    w = weight.detach().to(torch.float32).cpu().numpy()
    shape = w.shape
    N = shape[-1]
    assert N % Q4_0_BLOCK_SIZE == 0, f"N={N} must be divisible by 32"
    blocks = w.reshape(-1, Q4_0_BLOCK_SIZE)
    # GGML Q4_0 standard: find element with largest abs value; d = max_signed / -8.0
    # Wait: symmetric absmax / 7.0 or signed max / -8.0; standard ggml uses max_val / -8.0
    idx = np.argmax(np.abs(blocks), axis=1)
    max_signed = blocks[np.arange(blocks.shape[0]), idx]
    d_f32 = (max_signed / -8.0).astype(np.float32)
    d_f16 = d_f32.astype(np.float16)
    d_rec = d_f16.astype(np.float32)
    inv_d = np.where(d_rec != 0.0, 1.0 / d_rec, 0.0)[:, None]
    q = np.floor(blocks * inv_d + 8.5).astype(np.int32)
    q = np.clip(q, 0, 15).astype(np.uint8)
    lo = q[:, :16]
    hi = q[:, 16:]
    packed = (lo | (hi << 4)).astype(np.uint8)
    out = np.empty((blocks.shape[0], Q4_0_BLOCK_BYTES), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes()


def decode_bf16(raw_bytes: bytes, shape: Tuple[int, ...]) -> torch.Tensor:
    u16 = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(shape).copy()
    return torch.from_numpy(u16).view(torch.bfloat16)


def encode_bf16(tensor: torch.Tensor) -> bytes:
    t = tensor.detach().to(torch.bfloat16).cpu().contiguous()
    return t.view(torch.uint16).numpy().tobytes()


def load_q4iq_tensors(
    path: str | Path,
    include_codebooks: bool = False,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[Dict[str, torch.Tensor], List[Q4IQTensorMeta]]:
    """Load DFlash2 Q4IQ tensors (dequantizing Q4_0 to `dtype`)."""
    _, metas = read_q4iq_header(path)
    tensors: Dict[str, torch.Tensor] = {}
    with open(path, "rb") as f:
        for m in metas:
            if not include_codebooks and m.name in ("sel.pred_cb", "sel.succ_cb"):
                continue
            f.seek(m.offset)
            raw = f.read(m.nbytes)
            if m.gtype == GGML_TYPE_Q4_0:
                tensors[m.name] = dequantize_q4_0(raw, m.shape).to(dtype)
            elif m.gtype == GGML_TYPE_BF16:
                tensors[m.name] = decode_bf16(raw, m.shape).to(dtype)
            else:
                raise ValueError(f"Unsupported ggml_type={m.gtype} for {m.name}")
    return tensors, metas


def write_q4iq_from_template(
    base_q4iq_path: str | Path,
    out_q4iq_path: str | Path,
    updated_tensors: Dict[str, torch.Tensor],
) -> dict:
    """Write a new Q4IQ file preserving exact tensor order, dtypes, and untouched codebooks."""
    base_info, metas = read_q4iq_header(base_q4iq_path)
    out_path = Path(out_q4iq_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data_offset = max(DEFAULT_DATA_OFFSET, HEADER_SIZE + len(metas) * ENTRY_SIZE)
    data_offset = ((data_offset + ALIGN_BYTES - 1) // ALIGN_BYTES) * ALIGN_BYTES

    payloads: List[bytes] = []
    new_metas: List[Q4IQTensorMeta] = []
    cur_off = data_offset

    with open(base_q4iq_path, "rb") as bf:
        for m in metas:
            if m.name in updated_tensors:
                t = updated_tensors[m.name]
                if tuple(t.shape) != m.shape:
                    raise ValueError(f"Shape mismatch for {m.name}: got {tuple(t.shape)} vs {m.shape}")
                if not torch.isfinite(t.float()).all():
                    raise ValueError(f"Non-finite values in updated tensor {m.name}")
                if m.gtype == GGML_TYPE_Q4_0:
                    raw = quantize_q4_0(t)
                elif m.gtype == GGML_TYPE_BF16:
                    raw = encode_bf16(t)
                else:
                    raise ValueError(f"Unsupported gtype={m.gtype}")
                if len(raw) != m.nbytes:
                    raise ValueError(f"Byte-size mismatch for {m.name}: {len(raw)} vs {m.nbytes}")
            else:
                bf.seek(m.offset)
                raw = bf.read(m.nbytes)

            cur_off = ((cur_off + ALIGN_BYTES - 1) // ALIGN_BYTES) * ALIGN_BYTES
            new_metas.append(Q4IQTensorMeta(m.name, cur_off, len(raw), m.gtype, m.ndim, m.shape))
            payloads.append(raw)
            cur_off += len(raw)

    total_size = cur_off
    with open(out_path, "wb") as out:
        out.write(struct.pack(HEADER_FMT, DF_Q4IQ_MAGIC, Q4IQ_VERSION, len(new_metas), data_offset, total_size))
        for nm in new_metas:
            name_b = nm.name.encode("utf-8")[:127].ljust(128, b"\x00")
            s = list(nm.shape) + [0] * (4 - len(nm.shape))
            out.write(struct.pack(ENTRY_FMT, name_b, nm.offset, nm.nbytes, nm.gtype, nm.ndim, s[0], s[1], s[2], s[3]))
        for nm, raw in zip(new_metas, payloads):
            pad = nm.offset - out.tell()
            if pad > 0:
                out.write(b"\x00" * pad)
            out.write(raw)
    return {
        "out_path": str(out_path),
        "n_tensors": len(new_metas),
        "updated_count": len(updated_tensors),
        "total_size": total_size,
    }
