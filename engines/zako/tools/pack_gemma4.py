#!/usr/bin/env python3
"""
Zero-PyTorch safetensors -> 64B-aligned flat binary packer for Gemma-4-26B-A4B-IT-NVFP4 (.g4fp4)
and Gemma-4-26B-A4B-IT-Assistant (.g4as) on DGX / zako.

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
import os
import struct
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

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
    flags = os.O_RDWR if is_output else os.O_RDONLY
    fd = os.open(str(path), flags)
    try:
        if is_output:
            os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


class SafetensorsReader:
    """Minimal zero-PyTorch streaming safetensors reader using os.pread (no mmap VMA pinning)."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self.fd = os.open(self.path, os.O_RDONLY)
        hdr_len_bytes = os.pread(self.fd, 8, 0)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors header: {self.path}")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        hdr_raw = os.pread(self.fd, hdr_len, 8)
        if len(hdr_raw) != hdr_len:
            raise ValueError(f"Truncated safetensors JSON header: {self.path}")
        hdr = json.loads(hdr_raw)
        self.metadata = hdr.pop("__metadata__", {})
        self.data_start = 8 + hdr_len
        self.tensors: Dict[str, Tuple[str, List[int], int, int]] = {}
        for name, info in hdr.items():
            dt = info["dtype"]
            shape = [int(d) for d in info["shape"]]
            s0, s1 = info["data_offsets"]
            self.tensors[name] = (dt, shape, self.data_start + int(s0), int(s1) - int(s0))

    def read_bytes(self, name: str) -> bytes:
        _, _, abs_off, nbytes = self.tensors[name]
        return os.pread(self.fd, nbytes, abs_off)

    def copy_to(self, name: str, f_out) -> int:
        _, _, abs_off, nbytes = self.tensors[name]
        remaining = nbytes
        pos = abs_off
        while remaining > 0:
            step = COPY_CHUNK_BYTES if remaining > COPY_CHUNK_BYTES else remaining
            buf = os.pread(self.fd, step, pos)
            if len(buf) != step:
                raise IOError(f"Short read on {name}: expected {step}, got {len(buf)}")
            f_out.write(buf)
            pos += step
            remaining -= step
        return nbytes

    def advise_dontneed(self) -> None:
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_DONTNEED)

    def close(self) -> None:
        self.advise_dontneed()
        os.close(self.fd)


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
        numel = int(np.prod(shape, dtype=np.int64)) if shape else 1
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
        numel = int(np.prod(out_shape, dtype=np.int64))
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


def pack_gemma4_nvfp4(src_path: Path, out_path: Path, num_layers: int = 30, num_experts: int = 128) -> dict:
    t0 = time.perf_counter()
    reader = SafetensorsReader(src_path)

    # Identify vision tensors to strip
    stripped = [
        k for k in reader.tensors
        if k.startswith("model.vision_tower.") or k.startswith("model.embed_vision.")
    ]
    consumed: set[str] = set()

    def mark(name: str) -> str:
        assert name in reader.tensors, f"Missing expected tensor: {name}"
        assert name not in consumed, f"Duplicate tensor consumption: {name}"
        consumed.add(name)
        return name

    # Pre-count exact number of output tensors
    # Global: 2 (embed_tokens, norm)
    # Per layer: 8 norms/scalar + 3 router + (12 or 10 attn) + 12 shared MLP + 12 coalesced expert blobs
    expected_n = 2
    for l in range(num_layers):
        p = f"model.language_model.layers.{l}."
        has_v = (p + "self_attn.v_proj.weight") in reader.tensors
        expected_n += 8 + 3 + (12 if has_v else 10) + 12 + 12

    writer = FlatBinaryWriter(out_path, G4FP4_MAGIC, expected_n)

    # Global tensors
    writer.add_from_reader("embed_tokens", reader, mark("model.language_model.embed_tokens.weight"))
    writer.add_from_reader("norm", reader, mark("model.language_model.norm.weight"))

    for l in range(num_layers):
        p = f"model.language_model.layers.{l}."

        # Norms + layer scalar (BF16)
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

        # Coalesced 128 experts per layer -> 12 contiguous per-layer blobs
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

        # Keep unified RAM clean during streaming copy
        if (l + 1) % 5 == 0:
            writer.flush_and_evict()
            reader.advise_dontneed()
            print(
                f"  [g4fp4] packed layers 0..{l} ({time.perf_counter() - t0:.1f}s, "
                f"{writer.cur_off / 1e9:.3f} GB)",
                flush=True,
            )

    unaccounted = set(reader.tensors.keys()) - consumed - set(stripped)
    assert not unaccounted, f"Unaccounted tensors in {src_path}: {sorted(unaccounted)[:10]}"

    n_tensors, total_size = writer.finalize()
    src_total = len(reader.tensors)
    reader.close()
    evict_page_cache(src_path, is_output=False)
    evict_page_cache(out_path, is_output=True)

    return {
        "src_tensors": src_total,
        "stripped_tensors": len(stripped),
        "consumed_src_tensors": len(consumed),
        "out_tensors": n_tensors,
        "data_offset": writer.data_offset,
        "total_size": total_size,
        "elapsed_sec": time.perf_counter() - t0,
    }


def pack_gemma4_assistant(src_path: Path, out_path: Path, num_layers: int = 4) -> dict:
    t0 = time.perf_counter()
    reader = SafetensorsReader(src_path)
    consumed: set[str] = set()

    def mark(name: str) -> str:
        assert name in reader.tensors, f"Missing expected tensor: {name}"
        assert name not in consumed, f"Duplicate tensor consumption: {name}"
        consumed.add(name)
        return name

    # 4 global + 4 * 11 per-layer = 48 tensors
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
            expected_nb = int(np.prod(shape, dtype=np.int64)) * DTYPE_SIZES[dtype_id]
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
    ap = argparse.ArgumentParser(description="Pack Gemma-4 NVFP4 + Assistant safetensors into 64B-aligned binaries.")
    ap.add_argument(
        "--base-dir",
        default=str(Path.home() / "gemini-workspace/zako"),
        help="Repository root containing models/",
    )
    ap.add_argument("--only", choices=("all", "nvfp4", "assistant"), default="all")
    args = ap.parse_args()

    base = Path(args.base_dir)
    nvfp4_src = base / "models/Gemma-4-26B-A4B-IT-NVFP4/model.safetensors"
    nvfp4_out = base / "models/Gemma-4-26B-A4B-IT-NVFP4/gemma4_26b_a4b.g4fp4"
    as_src    = base / "models/Gemma-4-26B-A4B-IT-Assistant/model.safetensors"
    as_out    = base / "models/Gemma-4-26B-A4B-IT-Assistant/gemma4_assistant.g4as"

    if args.only in ("all", "nvfp4"):
        print(f"Packing NVFP4: {nvfp4_src} -> {nvfp4_out}", flush=True)
        info = pack_gemma4_nvfp4(nvfp4_src, nvfp4_out)
        print(f"  Pack stats: {json.dumps(info)}", flush=True)
        ver = verify_packed_file(
            nvfp4_out,
            G4FP4_MAGIC,
            nvfp4_src,
            spot_checks=[
                ("embed_tokens", "model.language_model.embed_tokens.weight", 0),
                ("norm", "model.language_model.norm.weight", 0),
                ("L0.attn.q_proj", "model.language_model.layers.0.self_attn.q_proj.weight", 0),
                ("L5.attn.k_proj", "model.language_model.layers.5.self_attn.k_proj.weight", 0),
                ("L0.mlp.gate_packed", "model.language_model.layers.0.mlp.gate_proj.weight_packed", 0),
                ("L0.exp.gate_packed", "model.language_model.layers.0.experts.0.gate_proj.weight_packed", 0),
                ("L0.exp.gate_packed", "model.language_model.layers.0.experts.127.gate_proj.weight_packed", 127 * 704 * 1408),
                ("L29.exp.down_scale", "model.language_model.layers.29.experts.127.down_proj.weight_scale", 127 * 2816 * 44),
                ("L29.exp.down_wgs", "model.language_model.layers.29.experts.63.down_proj.weight_global_scale", 63 * 4),
            ],
        )
        print(f"  Verify stats: {json.dumps(ver)}", flush=True)

    if args.only in ("all", "assistant"):
        print(f"Packing Assistant: {as_src} -> {as_out}", flush=True)
        info = pack_gemma4_assistant(as_src, as_out)
        print(f"  Pack stats: {json.dumps(info)}", flush=True)
        ver = verify_packed_file(
            as_out,
            G4AS_MAGIC,
            as_src,
            spot_checks=[
                ("embed_tokens", "model.embed_tokens.weight", 0),
                ("pre_projection", "pre_projection.weight", 0),
                ("post_projection", "post_projection.weight", 0),
                ("L0.attn.q_proj", "model.layers.0.self_attn.q_proj.weight", 0),
                ("L3.attn.q_proj", "model.layers.3.self_attn.q_proj.weight", 0),
                ("L3.mlp.down_proj", "model.layers.3.mlp.down_proj.weight", 0),
            ],
        )
        print(f"  Verify stats: {json.dumps(ver)}", flush=True)


if __name__ == "__main__":
    main()
