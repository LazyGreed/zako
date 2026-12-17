#!/usr/bin/env python3
"""
Zero-PyTorch safetensors -> 64B-aligned flat binary packer for Gemma-4 NVFP4 (.g4fp4,
both MoE e.g. 26B-A4B and dense e.g. 12B) and Gemma-4 Assistant (.g4as) on DGX / zako.

Binary format (little-endian, matches zako Q4IQ flat-binary conventions):
  Header (32 bytes, '<QIIQQ'):
    uint64 magic        : 0x3134504634474B5A ('ZKG4FP41') or 0x3130534134474B5A ('ZKG4AS01')
    uint32 version      : 1
    uint32 n_tensors    : number of tensor table entries
    uint64 data_offset  : 64B-aligned start of payload data (= align64(32 + n_tensors * 184))
    uint64 total_size   : 64B-aligned total file size in bytes

  Tensor Entry (184 bytes each, '<128sQQII4q'):
    char    name[128]   : ASCII NUL-padded tensor name
    uint64  offset      : absolute 64B-aligned byte offset in file
    uint64  nbytes      : exact byte length of payload
    uint32  dtype       : 0=F32, 1=F16, 2=BF16, 3=F8_E4M3, 4=U8 (NVFP4 packed), 5=I64
    uint32  ndim        : number of dimensions (1..4)
    int64   shape[4]    : C row-major shape, zero-padded
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

G4FP4_MAGIC = int.from_bytes(b"ZKG4FP41", "little")  # 0x3134504634474B5A
G4AS_MAGIC  = int.from_bytes(b"ZKG4AS01", "little")  # 0x3130534134474B5A
FORMAT_VERSION = 1

HEADER_FMT = "<QIIQQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 32
ENTRY_FMT = "<128sQQII4q"
ENTRY_SIZE = struct.calcsize(ENTRY_FMT)    # 184

DTYPE_F32     = 0
DTYPE_F16     = 1
DTYPE_BF16    = 2
DTYPE_F8_E4M3 = 3
DTYPE_U8      = 4
DTYPE_I64     = 5

SAFETENSORS_DTYPE_MAP: Dict[str, Tuple[int, int]] = {
    "F32":     (DTYPE_F32, 4),
    "F16":     (DTYPE_F16, 2),
    "BF16":    (DTYPE_BF16, 2),
    "F8_E4M3": (DTYPE_F8_E4M3, 1),
    "U8":      (DTYPE_U8, 1),
    "I64":     (DTYPE_I64, 8),
}

DTYPE_NAMES: Dict[int, str] = {
    DTYPE_F32: "F32",
    DTYPE_F16: "F16",
    DTYPE_BF16: "BF16",
    DTYPE_F8_E4M3: "F8_E4M3",
    DTYPE_U8: "U8",
    DTYPE_I64: "I64",
}

DTYPE_SIZES: Dict[int, int] = {
    DTYPE_F32: 4,
    DTYPE_F16: 2,
    DTYPE_BF16: 2,
    DTYPE_F8_E4M3: 1,
    DTYPE_U8: 1,
    DTYPE_I64: 8,
}

COPY_CHUNK_BYTES = 64 * 1024 * 1024  # 64 MiB streaming copy chunk


def align64(x: int) -> int:
    return (x + 63) & ~63


def evict_page_cache(path: str | Path, is_output: bool = False) -> None:
    """Evict Linux page cache for a file using posix_fadvise(POSIX_FADV_DONTNEED)."""
    if not hasattr(os, "posix_fadvise"):
        return
    p = Path(path)
    if p.is_dir():
        return
    flags = os.O_RDWR if is_output else os.O_RDONLY
    fd = os.open(str(p), flags)
    try:
        if is_output:
            os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def _resolve_safetensors_shards(path: str | Path) -> Tuple[List[Path], Path]:
    """Resolve a single .safetensors file, .index.json, or model dir into (shard_paths, model_dir)."""
    p = Path(path)
    if p.is_dir():
        single = p / "model.safetensors"
        index = p / "model.safetensors.index.json"
        if single.is_file():
            return [single], p
        if index.is_file():
            p = index
        else:
            shards = sorted(p.glob("*.safetensors"))
            if not shards:
                raise FileNotFoundError(f"No .safetensors files found in {p}")
            return shards, p
    if p.name.endswith(".index.json"):
        idx = json.loads(p.read_text(encoding="utf-8"))
        weight_map = idx.get("weight_map", {})
        shard_names = list(dict.fromkeys(weight_map.values()))
        if not shard_names:
            raise ValueError(f"Empty weight_map in {p}")
        return [p.parent / name for name in shard_names], p.parent
    return [p], p.parent


def load_gemma4_config(src_path: str | Path) -> dict:
    """Load text_config (or top-level config) from sibling config.json if present."""
    p = Path(src_path)
    model_dir = p if p.is_dir() else p.parent
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return {}
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    text_cfg = raw.get("text_config")
    return text_cfg if isinstance(text_cfg, dict) else raw


class SafetensorsReader:
    """Minimal zero-PyTorch streaming safetensors reader using os.pread (single or sharded, no mmap VMA pinning)."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self.shard_paths, self.model_dir = _resolve_safetensors_shards(path)
        self._fds: List[int] = []
        self._tensor_fds: Dict[str, int] = {}
        self.metadata: Dict[str, str] = {}
        self.tensors: Dict[str, Tuple[str, List[int], int, int]] = {}
        for shard in self.shard_paths:
            fd = os.open(str(shard), os.O_RDONLY)
            self._fds.append(fd)
            hdr_len_bytes = os.pread(fd, 8, 0)
            if len(hdr_len_bytes) != 8:
                raise ValueError(f"Truncated safetensors header: {shard}")
            hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
            hdr_raw = os.pread(fd, hdr_len, 8)
            if len(hdr_raw) != hdr_len:
                raise ValueError(f"Truncated safetensors JSON header: {shard}")
            hdr = json.loads(hdr_raw)
            meta = hdr.pop("__metadata__", {})
            if isinstance(meta, dict):
                self.metadata.update(meta)
            data_start = 8 + hdr_len
            for name, info in hdr.items():
                dt = info["dtype"]
                shape = [int(d) for d in info["shape"]]
                s0, s1 = info["data_offsets"]
                self.tensors[name] = (dt, shape, data_start + int(s0), int(s1) - int(s0))
                self._tensor_fds[name] = fd
        self.fd = self._fds[0]

    def read_bytes(self, name: str) -> bytes:
        _, _, abs_off, nbytes = self.tensors[name]
        return os.pread(self._tensor_fds[name], nbytes, abs_off)

    def copy_to(self, name: str, f_out) -> int:
        _, _, abs_off, nbytes = self.tensors[name]
        fd = self._tensor_fds[name]
        remaining = nbytes
        pos = abs_off
        while remaining > 0:
            step = COPY_CHUNK_BYTES if remaining > COPY_CHUNK_BYTES else remaining
            buf = os.pread(fd, step, pos)
            if len(buf) != step:
                raise IOError(f"Short read on {name}: expected {step}, got {len(buf)}")
            f_out.write(buf)
            pos += step
            remaining -= step
        return nbytes

    def advise_dontneed(self) -> None:
        if hasattr(os, "posix_fadvise"):
            for fd in self._fds:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)

    def close(self) -> None:
        self.advise_dontneed()
        for fd in self._fds:
            os.close(fd)


class FlatBinaryWriter:
    """64B-aligned flat binary writer with exact header reservation and periodic page-cache eviction."""

    def __init__(self, out_path: str | Path, magic: int, expected_tensors: int):
        self.out_path = str(out_path)
        self.magic = magic
        self.expected_tensors = expected_tensors
        self.data_offset = align64(HEADER_SIZE + expected_tensors * ENTRY_SIZE)
        self.entries: List[Tuple[str, int, int, int, List[int]]] = []
        self.f_out = open(self.out_path, "wb")
        self.f_out.write(b"\x00" * self.data_offset)
        self.cur_off = self.data_offset

    def _align_write_cursor(self) -> int:
        aligned = align64(self.cur_off)
        if aligned > self.cur_off:
            self.f_out.write(b"\x00" * (aligned - self.cur_off))
            self.cur_off = aligned
        return self.cur_off

    def add_from_reader(self, dst_name: str, reader: SafetensorsReader, src_name: str) -> None:
        dt_str, shape, _, expected_nb = reader.tensors[src_name]
        dtype_id, elem_sz = SAFETENSORS_DTYPE_MAP[dt_str]
        numel = math.prod(shape) if shape else 1
        assert numel * elem_sz == expected_nb, (
            f"Size mismatch for {src_name}: shape={shape}*{elem_sz} != {expected_nb}"
        )
        off = self._align_write_cursor()
        written = reader.copy_to(src_name, self.f_out)
        assert written == expected_nb
        self.cur_off = off + written
        self.entries.append((dst_name, off, written, dtype_id, shape))

    def add_coalesced_from_reader(
        self,
        dst_name: str,
        reader: SafetensorsReader,
        src_names: Sequence[str],
        out_shape: List[int],
    ) -> None:
        assert len(src_names) > 0
        dt0, _, _, _ = reader.tensors[src_names[0]]
        dtype_id, elem_sz = SAFETENSORS_DTYPE_MAP[dt0]
        off = self._align_write_cursor()
        total_written = 0
        for sname in src_names:
            dt_str, _, _, _ = reader.tensors[sname]
            assert dt_str == dt0, f"Dtype mismatch coalescing {dst_name}: {sname} is {dt_str} vs {dt0}"
            total_written += reader.copy_to(sname, self.f_out)
        numel = math.prod(out_shape)
        assert numel * elem_sz == total_written, (
            f"Coalesced size mismatch for {dst_name}: shape={out_shape}*{elem_sz} != {total_written}"
        )
        self.cur_off = off + total_written
        self.entries.append((dst_name, off, total_written, dtype_id, out_shape))

    def flush_and_evict(self) -> None:
        self.f_out.flush()
        fd = self.f_out.fileno()
        os.fsync(fd)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)

    def finalize(self) -> Tuple[int, int]:
        # Pad end of file to 64B alignment
        total_size = self._align_write_cursor()
        n = len(self.entries)
        assert n == self.expected_tensors, (
            f"Expected {self.expected_tensors} tensors, wrote {n}"
        )
        self.f_out.seek(0)
        self.f_out.write(
            struct.pack(HEADER_FMT, self.magic, FORMAT_VERSION, n, self.data_offset, total_size)
        )
        for name, abs_off, nbytes, dtype_id, shape in self.entries:
            nb = name.encode("ascii")
            assert len(nb) < 128, f"Tensor name too long ({len(nb)}): {name}"
            assert 1 <= len(shape) <= 4, f"Unsupported ndim for {name}: {shape}"
            nb_padded = nb + b"\x00" * (128 - len(nb))
            s4 = (list(shape) + [0, 0, 0, 0])[:4]
            self.f_out.write(
                struct.pack(ENTRY_FMT, nb_padded, abs_off, nbytes, dtype_id, len(shape), *s4)
            )
        self.flush_and_evict()
        self.f_out.close()
        return n, total_size


STRIP_MULTIMODAL_PREFIXES = (
    "model.vision_tower.",
    "model.embed_vision.",
    "model.vision_embedder.",
    "model.audio_tower.",
    "model.embed_audio.",
    "model.audio_embedder.",
)


def pack_gemma4_nvfp4(
    src_path: Path,
    out_path: Path,
    num_layers: int | None = None,
    num_experts: int | None = None,
) -> dict:
    t0 = time.perf_counter()
    reader = SafetensorsReader(src_path)
    text_cfg = load_gemma4_config(src_path)

    lm_prefix = (
        "model.language_model."
        if "model.language_model.embed_tokens.weight" in reader.tensors
        else "model."
    )

    if num_layers is None:
        cfg_layers = text_cfg.get("num_hidden_layers")
        if cfg_layers is not None:
            num_layers = int(cfg_layers)
        else:
            detected = 0
            while f"{lm_prefix}layers.{detected}.input_layernorm.weight" in reader.tensors:
                detected += 1
            num_layers = detected if detected > 0 else 30

    has_router = f"{lm_prefix}layers.0.router.proj.weight" in reader.tensors
    cfg_enable_moe = text_cfg.get("enable_moe_block")
    is_moe = (cfg_enable_moe is not False) and has_router

    if is_moe:
        if num_experts is None:
            cfg_experts = text_cfg.get("num_experts")
            if cfg_experts is not None:
                num_experts = int(cfg_experts)
            else:
                _, r_shape, _, _ = reader.tensors[f"{lm_prefix}layers.0.router.proj.weight"]
                num_experts = int(r_shape[0])
    else:
        num_experts = 0

    layer_types = text_cfg.get("layer_types")
    if isinstance(layer_types, list) and len(layer_types) == num_layers:
        global_layer_indices = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
    else:
        global_layer_indices = [
            l for l in range(num_layers)
            if f"{lm_prefix}layers.{l}.self_attn.v_proj.weight" not in reader.tensors
        ]

    # Identify multimodal (vision/audio) tensors to strip
    stripped: List[str] = [
        k for k in reader.tensors
        if k.startswith(STRIP_MULTIMODAL_PREFIXES)
    ]
    consumed: set[str] = set()

    def mark(name: str) -> str:
        assert name in reader.tensors, f"Missing expected tensor: {name}"
        assert name not in consumed, f"Duplicate tensor consumption: {name}"
        consumed.add(name)
        return name

    # Pre-count exact number of output tensors
    # Global: 2 (embed_tokens, norm)
    expected_n = 2
    for l in range(num_layers):
        p = f"{lm_prefix}layers.{l}."
        has_v = (p + "self_attn.v_proj.weight") in reader.tensors
        if is_moe:
            # 26B-A4B MoE: 8 norms/scalar + 3 router + (12 or 10 attn) + 12 shared MLP + 12 coalesced expert blobs
            expected_n += 8 + 3 + (12 if has_v else 10) + 12 + 12
        else:
            # Dense Gemma 4 (e.g. 12B NVFP4): 4 layernorms + optional layer_scalar + attn + NVFP4 MLP
            n_norms = 4 + (1 if (p + "layer_scalar") in reader.tensors else 0)
            n_attn = (
                2  # q_norm, k_norm
                + (8 if has_v else 6)  # q, k, [v], o weights + weight_scale
                + (1 if (p + "self_attn.k_scale") in reader.tensors else 0)
                + (1 if (p + "self_attn.v_scale") in reader.tensors else 0)
            )
            n_mlp = sum(
                3 + (1 if (p + f"mlp.{proj_src}.input_global_scale") in reader.tensors else 0)
                for proj_src in ("gate_proj", "up_proj", "down_proj")
            )
            expected_n += n_norms + n_attn + n_mlp

    writer = FlatBinaryWriter(out_path, G4FP4_MAGIC, expected_n)

    # Global tensors
    writer.add_from_reader("embed_tokens", reader, mark(f"{lm_prefix}embed_tokens.weight"))
    writer.add_from_reader("norm", reader, mark(f"{lm_prefix}norm.weight"))

    for l in range(num_layers):
        p = f"{lm_prefix}layers.{l}."

        if is_moe:
            # Norms + layer scalar (BF16) — 26B-A4B MoE path unchanged
            for src_suf, dst_suf in (
                ("input_layernorm.weight", "input_layernorm"),
                ("post_attention_layernorm.weight", "post_attention_layernorm"),
                ("pre_feedforward_layernorm.weight", "pre_feedforward_layernorm"),
                ("post_feedforward_layernorm.weight", "post_feedforward_layernorm"),
                ("pre_feedforward_layernorm_2.weight", "pre_feedforward_layernorm_2"),
                ("post_feedforward_layernorm_1.weight", "post_feedforward_layernorm_1"),
                ("post_feedforward_layernorm_2.weight", "post_feedforward_layernorm_2"),
                ("layer_scalar", "layer_scalar"),
            ):
                writer.add_from_reader(f"L{l}.{dst_suf}", reader, mark(p + src_suf))

            # Router (BF16)
            writer.add_from_reader(f"L{l}.router.proj", reader, mark(p + "router.proj.weight"))
            writer.add_from_reader(f"L{l}.router.scale", reader, mark(p + "router.scale"))
            writer.add_from_reader(f"L{l}.router.per_expert_scale", reader, mark(p + "router.per_expert_scale"))

            # Attention (F8_E4M3 weights + BF16 norms/weight_scale/k_scale/v_scale)
            writer.add_from_reader(f"L{l}.attn.q_norm", reader, mark(p + "self_attn.q_norm.weight"))
            writer.add_from_reader(f"L{l}.attn.k_norm", reader, mark(p + "self_attn.k_norm.weight"))
            writer.add_from_reader(f"L{l}.attn.q_proj", reader, mark(p + "self_attn.q_proj.weight"))
            writer.add_from_reader(f"L{l}.attn.q_proj.weight_scale", reader, mark(p + "self_attn.q_proj.weight_scale"))
            writer.add_from_reader(f"L{l}.attn.k_proj", reader, mark(p + "self_attn.k_proj.weight"))
            writer.add_from_reader(f"L{l}.attn.k_proj.weight_scale", reader, mark(p + "self_attn.k_proj.weight_scale"))
            if (p + "self_attn.v_proj.weight") in reader.tensors:
                writer.add_from_reader(f"L{l}.attn.v_proj", reader, mark(p + "self_attn.v_proj.weight"))
                writer.add_from_reader(f"L{l}.attn.v_proj.weight_scale", reader, mark(p + "self_attn.v_proj.weight_scale"))
            writer.add_from_reader(f"L{l}.attn.o_proj", reader, mark(p + "self_attn.o_proj.weight"))
            writer.add_from_reader(f"L{l}.attn.o_proj.weight_scale", reader, mark(p + "self_attn.o_proj.weight_scale"))
            writer.add_from_reader(f"L{l}.attn.k_scale", reader, mark(p + "self_attn.k_scale"))
            writer.add_from_reader(f"L{l}.attn.v_scale", reader, mark(p + "self_attn.v_scale"))

            # Shared MLP (NVFP4: weight_packed U8, weight_scale F8_E4M3, weight_global_scale F32, input_global_scale F32)
            for proj_src, proj_dst in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
                writer.add_from_reader(f"L{l}.mlp.{proj_dst}_packed", reader, mark(p + f"mlp.{proj_src}.weight_packed"))
                writer.add_from_reader(f"L{l}.mlp.{proj_dst}_scale",  reader, mark(p + f"mlp.{proj_src}.weight_scale"))
                writer.add_from_reader(f"L{l}.mlp.{proj_dst}_wgs",    reader, mark(p + f"mlp.{proj_src}.weight_global_scale"))
                writer.add_from_reader(f"L{l}.mlp.{proj_dst}_igs",    reader, mark(p + f"mlp.{proj_src}.input_global_scale"))

            # Coalesced experts per layer -> 12 contiguous per-layer blobs
            for proj_src, proj_dst in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
                for suf_src, suf_dst, collapse_scalar in (
                    ("weight_packed",       "packed", False),
                    ("weight_scale",        "scale",  False),
                    ("weight_global_scale", "wgs",    True),
                    ("input_global_scale",  "igs",    True),
                ):
                    src_list = [mark(p + f"experts.{e}.{proj_src}.{suf_src}") for e in range(num_experts)]
                    _, s0, _, _ = reader.tensors[src_list[0]]
                    out_shape = [num_experts] if collapse_scalar else [num_experts, *s0]
                    writer.add_coalesced_from_reader(
                        f"L{l}.exp.{proj_dst}_{suf_dst}", reader, src_list, out_shape
                    )
        else:
            # Dense Gemma 4 (e.g. 12B NVFP4): 4 standard layernorms + optional layer_scalar
            for src_suf, dst_suf in (
                ("input_layernorm.weight", "input_layernorm"),
                ("post_attention_layernorm.weight", "post_attention_layernorm"),
                ("pre_feedforward_layernorm.weight", "pre_feedforward_layernorm"),
                ("post_feedforward_layernorm.weight", "post_feedforward_layernorm"),
            ):
                writer.add_from_reader(f"L{l}.{dst_suf}", reader, mark(p + src_suf))
            if (p + "layer_scalar") in reader.tensors:
                writer.add_from_reader(f"L{l}.layer_scalar", reader, mark(p + "layer_scalar"))

            # Attention (F8_E4M3 weights + BF16 norms/weight_scale + optional k_scale/v_scale)
            writer.add_from_reader(f"L{l}.attn.q_norm", reader, mark(p + "self_attn.q_norm.weight"))
            writer.add_from_reader(f"L{l}.attn.k_norm", reader, mark(p + "self_attn.k_norm.weight"))
            writer.add_from_reader(f"L{l}.attn.q_proj", reader, mark(p + "self_attn.q_proj.weight"))
            writer.add_from_reader(f"L{l}.attn.q_proj.weight_scale", reader, mark(p + "self_attn.q_proj.weight_scale"))
            writer.add_from_reader(f"L{l}.attn.k_proj", reader, mark(p + "self_attn.k_proj.weight"))
            writer.add_from_reader(f"L{l}.attn.k_proj.weight_scale", reader, mark(p + "self_attn.k_proj.weight_scale"))
            if (p + "self_attn.v_proj.weight") in reader.tensors:
                writer.add_from_reader(f"L{l}.attn.v_proj", reader, mark(p + "self_attn.v_proj.weight"))
                writer.add_from_reader(f"L{l}.attn.v_proj.weight_scale", reader, mark(p + "self_attn.v_proj.weight_scale"))
            writer.add_from_reader(f"L{l}.attn.o_proj", reader, mark(p + "self_attn.o_proj.weight"))
            writer.add_from_reader(f"L{l}.attn.o_proj.weight_scale", reader, mark(p + "self_attn.o_proj.weight_scale"))
            if (p + "self_attn.k_scale") in reader.tensors:
                writer.add_from_reader(f"L{l}.attn.k_scale", reader, mark(p + "self_attn.k_scale"))
            if (p + "self_attn.v_scale") in reader.tensors:
                writer.add_from_reader(f"L{l}.attn.v_scale", reader, mark(p + "self_attn.v_scale"))

            # Dense MLP (NVFP4: weight_packed U8, weight_scale F8_E4M3, weight_global_scale F32, optional input_global_scale F32)
            for proj_src, proj_dst in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
                writer.add_from_reader(f"L{l}.mlp.{proj_dst}_packed", reader, mark(p + f"mlp.{proj_src}.weight_packed"))
                writer.add_from_reader(f"L{l}.mlp.{proj_dst}_scale",  reader, mark(p + f"mlp.{proj_src}.weight_scale"))
                writer.add_from_reader(f"L{l}.mlp.{proj_dst}_wgs",    reader, mark(p + f"mlp.{proj_src}.weight_global_scale"))
                if (p + f"mlp.{proj_src}.input_global_scale") in reader.tensors:
                    writer.add_from_reader(f"L{l}.mlp.{proj_dst}_igs", reader, mark(p + f"mlp.{proj_src}.input_global_scale"))

        # Keep unified RAM clean during streaming copy
        if (l + 1) % 5 == 0 or (l + 1) == num_layers:
            writer.flush_and_evict()
            reader.advise_dontneed()
            print(
                f"  [g4fp4] packed layers 0..{l} ({time.perf_counter() - t0:.1f}s, "
                f"{writer.cur_off / 1e9:.3f} GB)",
                flush=True,
            )

    # In dense mode, also strip any unconsumed metadata tensors (*.input_global_scale, *.weight_shape)
    stripped_set = set(stripped)
    if not is_moe:
        for k in reader.tensors:
            if k not in consumed and k not in stripped_set and (
                k.endswith(".input_global_scale") or k.endswith(".weight_shape")
            ):
                stripped_set.add(k)

    unaccounted = set(reader.tensors.keys()) - consumed - stripped_set
    assert not unaccounted, f"Unaccounted tensors in {src_path}: {sorted(unaccounted)[:10]}"

    n_tensors, total_size = writer.finalize()
    src_total = len(reader.tensors)
    reader.close()
    evict_page_cache(src_path, is_output=False)
    evict_page_cache(out_path, is_output=True)

    return {
        "mode": "moe" if is_moe else "dense",
        "is_moe": is_moe,
        "num_layers": num_layers,
        "num_experts": num_experts,
        "global_layer_indices": global_layer_indices,
        "lm_prefix": lm_prefix,
        "src_tensors": src_total,
        "stripped_tensors": len(stripped_set),
        "consumed_src_tensors": len(consumed),
        "out_tensors": n_tensors,
        "data_offset": writer.data_offset,
        "total_size": total_size,
        "elapsed_sec": time.perf_counter() - t0,
    }


def pack_gemma4_assistant(src_path: Path, out_path: Path, num_layers: int | None = None) -> dict:
    t0 = time.perf_counter()
    reader = SafetensorsReader(src_path)
    if num_layers is None:
        text_cfg = load_gemma4_config(src_path)
        cfg_layers = text_cfg.get("num_hidden_layers")
        num_layers = int(cfg_layers) if cfg_layers is not None else 4
    consumed: set[str] = set()

    def mark(name: str) -> str:
        assert name in reader.tensors, f"Missing expected tensor: {name}"
        assert name not in consumed, f"Duplicate tensor consumption: {name}"
        consumed.add(name)
        return name

    # 4 global + num_layers * 11 per-layer tensors
    expected_n = 4 + num_layers * 11
    writer = FlatBinaryWriter(out_path, G4AS_MAGIC, expected_n)

    # Global tensors (BF16)
    writer.add_from_reader("embed_tokens",    reader, mark("model.embed_tokens.weight"))
    writer.add_from_reader("norm",            reader, mark("model.norm.weight"))
    writer.add_from_reader("pre_projection",  reader, mark("pre_projection.weight"))
    writer.add_from_reader("post_projection", reader, mark("post_projection.weight"))

    for l in range(num_layers):
        p = f"model.layers.{l}."
        for src_suf, dst_suf in (
            ("input_layernorm.weight", "input_layernorm"),
            ("post_attention_layernorm.weight", "post_attention_layernorm"),
            ("pre_feedforward_layernorm.weight", "pre_feedforward_layernorm"),
            ("post_feedforward_layernorm.weight", "post_feedforward_layernorm"),
            ("layer_scalar", "layer_scalar"),
            ("self_attn.q_norm.weight", "attn.q_norm"),
            ("self_attn.q_proj.weight", "attn.q_proj"),
            ("self_attn.o_proj.weight", "attn.o_proj"),
            ("mlp.gate_proj.weight", "mlp.gate_proj"),
            ("mlp.up_proj.weight", "mlp.up_proj"),
            ("mlp.down_proj.weight", "mlp.down_proj"),
        ):
            writer.add_from_reader(f"L{l}.{dst_suf}", reader, mark(p + src_suf))

    unaccounted = set(reader.tensors.keys()) - consumed
    assert not unaccounted, f"Unaccounted tensors in {src_path}: {sorted(unaccounted)}"

    n_tensors, total_size = writer.finalize()
    src_total = len(reader.tensors)
    reader.close()
    evict_page_cache(src_path, is_output=False)
    evict_page_cache(out_path, is_output=True)

    return {
        "num_layers": num_layers,
        "src_tensors": src_total,
        "stripped_tensors": 0,
        "consumed_src_tensors": len(consumed),
        "out_tensors": n_tensors,
        "data_offset": writer.data_offset,
        "total_size": total_size,
        "elapsed_sec": time.perf_counter() - t0,
    }


def verify_packed_file(
    packed_path: Path,
    expected_magic: int,
    src_path: Path,
    spot_checks: Sequence[Tuple[str, str, int]],
) -> dict:
    """
    Verify header, alignment, non-overlap, dtype/shape sizes, and byte-exact spot checks
    against source safetensors. `spot_checks` is [(dst_name, src_name, dst_slice_byte_offset), ...].
    """
    actual_size = os.path.getsize(packed_path)
    fd = os.open(str(packed_path), os.O_RDONLY)
    try:
        hdr_raw = os.pread(fd, HEADER_SIZE, 0)
        magic, version, n_tensors, data_offset, total_size = struct.unpack(HEADER_FMT, hdr_raw)
        assert magic == expected_magic, f"Bad magic: {hex(magic)} != {hex(expected_magic)}"
        assert version == FORMAT_VERSION, f"Bad version: {version}"
        assert total_size == actual_size, f"Size mismatch: hdr={total_size} vs file={actual_size}"
        assert total_size % 64 == 0, f"Total size not 64B aligned: {total_size}"
        assert data_offset % 64 == 0, f"data_offset not 64B aligned: {data_offset}"
        assert data_offset == align64(HEADER_SIZE + n_tensors * ENTRY_SIZE), (
            f"Unexpected data_offset: {data_offset}"
        )

        table_raw = os.pread(fd, n_tensors * ENTRY_SIZE, HEADER_SIZE)
        entries: Dict[str, Tuple[int, int, int, List[int]]] = {}
        dtype_counts: Dict[str, int] = {}
        prev_end = data_offset
        payload_bytes = 0

        for i in range(n_tensors):
            raw_name, off, nbytes, dtype_id, ndim, s0, s1, s2, s3 = struct.unpack_from(
                ENTRY_FMT, table_raw, i * ENTRY_SIZE
            )
            name = raw_name.split(b"\x00", 1)[0].decode("ascii")
            assert name not in entries, f"Duplicate entry name: {name}"
            assert 1 <= ndim <= 4, f"Bad ndim {ndim} for {name}"
            shape = [s0, s1, s2, s3][:ndim]
            assert dtype_id in DTYPE_SIZES, f"Unknown dtype_id {dtype_id} for {name}"
            expected_nb = math.prod(shape) * DTYPE_SIZES[dtype_id]
            assert nbytes == expected_nb, f"Byte count mismatch for {name}: {nbytes} != {expected_nb}"
            assert off % 64 == 0, f"Tensor {name} not 64B aligned: {off}"
            assert off >= prev_end, f"Overlap at {name}: {off} < {prev_end}"
            assert off + nbytes <= total_size, f"Tensor {name} exceeds file size"
            prev_end = off + nbytes
            payload_bytes += nbytes
            entries[name] = (off, nbytes, dtype_id, shape)
            dname = DTYPE_NAMES[dtype_id]
            dtype_counts[dname] = dtype_counts.get(dname, 0) + 1

        # Byte-exact spot checks against source safetensors
        reader = SafetensorsReader(src_path)
        try:
            for dst_name, src_name, slice_off in spot_checks:
                off, nbytes, _, _ = entries[dst_name]
                src_bytes = reader.read_bytes(src_name)
                check_len = min(len(src_bytes), 4096)
                dst_bytes = os.pread(fd, check_len, off + slice_off)
                assert dst_bytes == src_bytes[:check_len], (
                    f"Byte mismatch on spot check {dst_name}[+{slice_off}] vs {src_name}"
                )
        finally:
            reader.close()

        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)

    evict_page_cache(src_path, is_output=False)
    evict_page_cache(packed_path, is_output=False)

    return {
        "magic": f"0x{magic:016X}",
        "magic_ascii": magic.to_bytes(8, "little").decode("ascii"),
        "version": version,
        "n_tensors": n_tensors,
        "data_offset": data_offset,
        "total_size": total_size,
        "payload_bytes": payload_bytes,
        "dtype_counts": dtype_counts,
        "spot_checks_passed": len(spot_checks),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Pack Gemma-4 NVFP4 (MoE 26B-A4B or dense e.g. 12B) + Assistant safetensors into 64B-aligned binaries."
    )
    ap.add_argument(
        "--base-dir",
        default=str(Path(__file__).resolve().parents[3]),
        help="Repository root containing models/",
    )
    ap.add_argument("--only", choices=("all", "nvfp4", "assistant"), default="all")
    ap.add_argument(
        "--nvfp4-src",
        default=None,
        help="Input NVFP4 safetensors file, .index.json, or model dir (default: models/Gemma-4-26B-A4B-IT-NVFP4/model.safetensors)",
    )
    ap.add_argument(
        "--nvfp4-out",
        default=None,
        help="Output .g4fp4 file path (default: models/Gemma-4-26B-A4B-IT-NVFP4/gemma4_26b_a4b.g4fp4)",
    )
    ap.add_argument(
        "--assistant-src",
        default=None,
        help="Input Assistant safetensors file or model dir (default: models/Gemma-4-26B-A4B-IT-Assistant/model.safetensors)",
    )
    ap.add_argument(
        "--assistant-out",
        default=None,
        help="Output .g4as file path (default: models/Gemma-4-26B-A4B-IT-Assistant/gemma4_assistant.g4as)",
    )
    args = ap.parse_args()

    base = Path(args.base_dir)
    nvfp4_src = Path(args.nvfp4_src) if args.nvfp4_src else (base / "models/Gemma-4-26B-A4B-IT-NVFP4/model.safetensors")
    nvfp4_out = Path(args.nvfp4_out) if args.nvfp4_out else (base / "models/Gemma-4-26B-A4B-IT-NVFP4/gemma4_26b_a4b.g4fp4")
    as_src    = Path(args.assistant_src) if args.assistant_src else (base / "models/Gemma-4-26B-A4B-IT-Assistant/model.safetensors")
    as_out    = Path(args.assistant_out) if args.assistant_out else (base / "models/Gemma-4-26B-A4B-IT-Assistant/gemma4_assistant.g4as")

    if args.only in ("all", "nvfp4"):
        print(f"Packing NVFP4: {nvfp4_src} -> {nvfp4_out}", flush=True)
        info = pack_gemma4_nvfp4(nvfp4_src, nvfp4_out)
        print(f"  Pack stats: {json.dumps(info)}", flush=True)
        lm_prefix = info["lm_prefix"]
        last_l = info["num_layers"] - 1
        first_global = info["global_layer_indices"][0] if info["global_layer_indices"] else min(5, last_l)
        if info["is_moe"]:
            last_e = info["num_experts"] - 1
            mid_e = info["num_experts"] // 2 - 1
            reader_chk = SafetensorsReader(nvfp4_src)
            try:
                _, _, _, gp_nb = reader_chk.tensors[f"{lm_prefix}layers.0.experts.0.gate_proj.weight_packed"]
                _, _, _, ds_nb = reader_chk.tensors[f"{lm_prefix}layers.{last_l}.experts.0.down_proj.weight_scale"]
                _, _, _, dw_nb = reader_chk.tensors[f"{lm_prefix}layers.{last_l}.experts.0.down_proj.weight_global_scale"]
            finally:
                reader_chk.close()
            spot_checks = [
                ("embed_tokens", f"{lm_prefix}embed_tokens.weight", 0),
                ("norm", f"{lm_prefix}norm.weight", 0),
                ("L0.attn.q_proj", f"{lm_prefix}layers.0.self_attn.q_proj.weight", 0),
                (f"L{first_global}.attn.k_proj", f"{lm_prefix}layers.{first_global}.self_attn.k_proj.weight", 0),
                ("L0.mlp.gate_packed", f"{lm_prefix}layers.0.mlp.gate_proj.weight_packed", 0),
                ("L0.exp.gate_packed", f"{lm_prefix}layers.0.experts.0.gate_proj.weight_packed", 0),
                ("L0.exp.gate_packed", f"{lm_prefix}layers.0.experts.{last_e}.gate_proj.weight_packed", last_e * gp_nb),
                (f"L{last_l}.exp.down_scale", f"{lm_prefix}layers.{last_l}.experts.{last_e}.down_proj.weight_scale", last_e * ds_nb),
                (f"L{last_l}.exp.down_wgs", f"{lm_prefix}layers.{last_l}.experts.{mid_e}.down_proj.weight_global_scale", mid_e * dw_nb),
            ]
        else:
            spot_checks = [
                ("embed_tokens", f"{lm_prefix}embed_tokens.weight", 0),
                ("norm", f"{lm_prefix}norm.weight", 0),
                ("L0.attn.q_proj", f"{lm_prefix}layers.0.self_attn.q_proj.weight", 0),
                (f"L{first_global}.attn.k_proj", f"{lm_prefix}layers.{first_global}.self_attn.k_proj.weight", 0),
                ("L0.mlp.gate_packed", f"{lm_prefix}layers.0.mlp.gate_proj.weight_packed", 0),
                (f"L{last_l}.mlp.down_packed", f"{lm_prefix}layers.{last_l}.mlp.down_proj.weight_packed", 0),
                (f"L{last_l}.mlp.down_scale", f"{lm_prefix}layers.{last_l}.mlp.down_proj.weight_scale", 0),
                (f"L{last_l}.mlp.down_wgs", f"{lm_prefix}layers.{last_l}.mlp.down_proj.weight_global_scale", 0),
            ]
        ver = verify_packed_file(
            nvfp4_out,
            G4FP4_MAGIC,
            nvfp4_src,
            spot_checks=spot_checks,
        )
        print(f"  Verify stats: {json.dumps(ver)}", flush=True)

    if args.only in ("all", "assistant"):
        print(f"Packing Assistant: {as_src} -> {as_out}", flush=True)
        info = pack_gemma4_assistant(as_src, as_out)
        print(f"  Pack stats: {json.dumps(info)}", flush=True)
        last_l = info["num_layers"] - 1
        ver = verify_packed_file(
            as_out,
            G4AS_MAGIC,
            as_src,
            spot_checks=[
                ("embed_tokens", "model.embed_tokens.weight", 0),
                ("pre_projection", "pre_projection.weight", 0),
                ("post_projection", "post_projection.weight", 0),
                ("L0.attn.q_proj", "model.layers.0.self_attn.q_proj.weight", 0),
                (f"L{last_l}.attn.q_proj", f"model.layers.{last_l}.self_attn.q_proj.weight", 0),
                (f"L{last_l}.mlp.down_proj", f"model.layers.{last_l}.mlp.down_proj.weight", 0),
            ],
        )
        print(f"  Verify stats: {json.dumps(ver)}", flush=True)


if __name__ == "__main__":
    main()
