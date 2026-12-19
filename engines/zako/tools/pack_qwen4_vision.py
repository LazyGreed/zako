#!/usr/bin/env python3
"""Pack upstream Qwen4-35B-A3B mmproj BF16 GGUF into Zako's compact `.q4vis` sidecar.

Format (`Q4VS` v1):
  - 4B magic: b"Q4VS"
  - u32 version = 1
  - u64 header_json_len (UTF-8 JSON metadata + tensor directory)
  - header_json bytes
  - zero-padding to 64-byte boundary
  - raw 64-byte-aligned tensor data (F32 / BF16)

For still-image inference (`temporal_patch_size = 2`), `v.patch_embd.weight` and
`v.patch_embd.weight.1` are pre-summed into `v.patch_embd.weight` (`[1152, 768]` F32)
so `ZKVI` v1 payloads keep `patch_dim = 768` (`16 * 16 * 3`).
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

Q4VS_MAGIC = b"Q4VS"
Q4VS_VERSION = 1
ALIGN = 64

GGML_F32 = 0
GGML_F16 = 1
GGML_BF16 = 30

TYPE_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
TYPE_FMTS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}


def parse_gguf(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {magic!r}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def read_str() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", errors="replace")

        def read_val(vt: int) -> Any:
            if vt == 8:
                return read_str()
            if vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                return [read_val(et) for _ in range(cnt)]
            return struct.unpack(TYPE_FMTS[vt], f.read(TYPE_SIZES[vt]))[0]

        kv: dict[str, Any] = {}
        for _ in range(n_kv):
            k = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            kv[k] = read_val(vt)

        tensors: list[dict[str, Any]] = []
        for _ in range(n_tensors):
            name = read_str()
            ndim = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{ndim}Q", f.read(8 * ndim)))
            gtype, off = struct.unpack("<IQ", f.read(12))
            numel = 1
            for d in dims:
                numel *= d
            bpe = 4 if gtype == GGML_F32 else 2 if gtype in (GGML_F16, GGML_BF16) else 0
            if bpe == 0:
                raise ValueError(f"Unsupported ggml_type {gtype} for tensor {name}")
            tensors.append({
                "name": name,
                "dims": dims,
                "ggml_type": gtype,
                "offset": off,
                "nbytes": numel * bpe,
            })

        alignment = int(kv.get("general.alignment", 32))
        pos = f.tell()
        data_offset = (pos + alignment - 1) // alignment * alignment
    return kv, tensors, data_offset


def pack_qwen4_vision(src_gguf: Path, dst_q4vis: Path) -> dict[str, Any]:
    kv, tensors, data_offset = parse_gguf(src_gguf)
    by_name = {t["name"]: t for t in tensors}

    meta = {
        "architecture": "qwen4_moe_vision",
        "block_count": int(kv.get("clip.vision.block_count", 27)),
        "embedding_length": int(kv.get("clip.vision.embedding_length", 1152)),
        "feed_forward_length": int(kv.get("clip.vision.feed_forward_length", 4304)),
        "head_count": int(kv.get("clip.vision.attention.head_count", 16)),
        "patch_size": int(kv.get("clip.vision.patch_size", 16)),
        "spatial_merge_size": int(kv.get("clip.vision.spatial_merge_size", 2)),
        "projection_dim": int(kv.get("clip.vision.projection_dim", 2048)),
        "layer_norm_epsilon": float(kv.get("clip.vision.attention.layer_norm_epsilon", 1e-6)),
        "image_mean": kv.get("clip.vision.image_mean", [0.5, 0.5, 0.5]),
        "image_std": kv.get("clip.vision.image_std", [0.5, 0.5, 0.5]),
        "still_fused_temporal_patch": "v.patch_embd.weight.1" in by_name,
    }

    blobs: list[tuple[str, list[int], str, bytes]] = []
    with src_gguf.open("rb") as f:
        def read_raw(t: dict[str, Any]) -> bytes:
            f.seek(data_offset + t["offset"])
            raw = f.read(t["nbytes"])
            if len(raw) != t["nbytes"]:
                raise EOFError(f"Short read on {t['name']}")
            return raw

        for t in sorted(tensors, key=lambda x: x["name"]):
            name = t["name"]
            if name == "v.patch_embd.weight.1":
                continue
            if name == "v.patch_embd.weight" and "v.patch_embd.weight.1" in by_name:
                w0 = np.frombuffer(read_raw(t), dtype=np.float32)
                w1 = np.frombuffer(read_raw(by_name["v.patch_embd.weight.1"]), dtype=np.float32)
                fused = (w0 + w1).astype(np.float32)
                blobs.append((name, t["dims"], "f32", fused.tobytes()))
            else:
                dtype_str = "f32" if t["ggml_type"] == GGML_F32 else "bf16" if t["ggml_type"] == GGML_BF16 else "f16"
                blobs.append((name, t["dims"], dtype_str, read_raw(t)))

    entries = []
    cur = 0
    for name, dims, dtype_str, raw in blobs:
        cur = (cur + ALIGN - 1) // ALIGN * ALIGN
        entries.append({
            "name": name,
            "dims": dims,
            "dtype": dtype_str,
            "offset": cur,
            "nbytes": len(raw),
        })
        cur += len(raw)

    header = {"meta": meta, "tensors": entries}
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    prefix_len = 4 + 4 + 8 + len(header_bytes)
    pad_len = (ALIGN - (prefix_len % ALIGN)) % ALIGN

    dst_q4vis.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_q4vis.with_suffix(dst_q4vis.suffix + ".tmp")
    with tmp.open("wb") as out:
        out.write(Q4VS_MAGIC)
        out.write(struct.pack("<IQ", Q4VS_VERSION, len(header_bytes)))
        out.write(header_bytes)
        if pad_len:
            out.write(b"\x00" * pad_len)
        data_start = out.tell()
        for entry, (_, _, _, raw) in zip(entries, blobs):
            target = data_start + entry["offset"]
            gap = target - out.tell()
            if gap > 0:
                out.write(b"\x00" * gap)
            out.write(raw)
    tmp.replace(dst_q4vis)
    return header


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack Qwen4 mmproj GGUF into .q4vis")
    ap.add_argument("src_gguf", type=Path)
    ap.add_argument("dst_q4vis", type=Path)
    args = ap.parse_args()
    hdr = pack_qwen4_vision(args.src_gguf, args.dst_q4vis)
    print(f"Packed {len(hdr['tensors'])} tensors -> {args.dst_q4vis} ({args.dst_q4vis.stat().st_size / (1024**2):.1f} MiB)")


if __name__ == "__main__":
    main()
