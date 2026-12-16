"""Zero-copy-friendly binary wire codec for P/D disaggregation handoff (DGX prefill -> FTC decode).

Bit-exact Python counterpart of `engines/zako/csrc/include/pd_wire_format.hpp`.
Transfers:
  - 64-byte little-endian `PdFrameHeader` (magic "ZKPD", version=1, model_hash, seq_len,
    kv_mode, page_tokens=256, num_pages, page_stride_bytes, gdn_ckpt_bytes, FNV-1a 64 + CRC32)
  - `page_hashes`: uint64[num_pages]
  - `kv_pages`: raw `PagedKvPool` page payloads (BF16 / INT8 / INT4 / NVFP4 page strides)
  - optional `RadixGdnCheckpoint` section (64-byte header + raw `gdn_state_q8`, `gdn_state_sc`,
    `gdn_conv`, `ple_conv`, `idx_tail`)
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import struct
from typing import Dict, Optional, Sequence, Tuple, Union
import zlib

PD_WIRE_MAGIC = b"ZKPD"
PD_WIRE_VERSION = 1
DEFAULT_PAGE_TOKENS = 256
QWEN4_NUM_QSA_LAYERS = 10
QWEN4_NUM_GDN_LAYERS = 30
QWEN4_HC_DIM = 8192
QWEN4_GDN_QKV_DIM = 8192

FLAG_HAS_GDN_CKPT = 1 << 0

# Fixed 64-byte PdFrameHeader:
#   4s  magic
#   H   version
#   B   kv_mode
#   B   flags
#   Q   model_hash
#   I   seq_len
#   I   page_tokens
#   I   num_pages
#   I   page_stride_bytes
#   Q   gdn_ckpt_bytes
#   Q   payload_fnv1a64
#   I   payload_crc32
#   I   reserved
#   Q   total_payload_bytes
_FRAME_HDR_STRUCT = struct.Struct("<4sHBB Q IIII Q Q II Q")
assert _FRAME_HDR_STRUCT.size == 64

# Fixed 64-byte PdGdnSectionHeader:
#   i   pos
#   B   has_next_tok
#   3x  pad
#   q   next_tok
#   2q  ple_prev[2]
#   I   gdn_state_q8_len
#   I   gdn_state_sc_len
#   I   gdn_conv_len
#   I   ple_conv_len
#   I   idx_tail_len
#   I   reserved
#   Q   host_bytes_hint
_GDN_HDR_STRUCT = struct.Struct("<iB3x q 2q IIIII I Q")
assert _GDN_HDR_STRUCT.size == 64

_FNV1A64_OFFSET = 14695981039346656037
_FNV1A64_PRIME = 1099511628211
_U64_MASK = 0xFFFFFFFFFFFFFFFF

BytesLike = Union[bytes, bytearray, memoryview]


class PdKvMode(IntEnum):
    """Matches Qwen4IQEngine::kv_mode in engine_iq_kv_cache.cuh."""

    BF16 = 0
    INT8 = 1
    INT4 = 2
    NVFP4 = 3


class PdWireError(ValueError):
    """Raised on malformed, truncated, or corrupted P/D wire frames."""


def fnv1a64(data: BytesLike, seed: int = _FNV1A64_OFFSET) -> int:
    """Standard 64-bit FNV-1a hash matching `zako_pd::fnv1a64`."""
    h = seed & _U64_MASK
    mv = memoryview(data).cast("B")
    for b in mv:
        h = ((h ^ b) * _FNV1A64_PRIME) & _U64_MASK
    return h


def hash_model_id(model_id: str) -> int:
    """Hash a model identifier string with FNV-1a 64-bit."""
    return fnv1a64(model_id.encode("utf-8"))


def crc32_ieee(data: BytesLike) -> int:
    """IEEE 802.3 CRC32 matching `zako_pd::crc32_ieee`."""
    return zlib.crc32(data) & 0xFFFFFFFF


def qwen4_kv_data_bytes_per_page(
    mode: PdKvMode, page_tokens: int = DEFAULT_PAGE_TOKENS
) -> int:
    if mode == PdKvMode.BF16:
        return page_tokens * 2 * 256 * 2
    if mode == PdKvMode.INT8:
        return page_tokens * 2 * 256 * 1
    if mode in (PdKvMode.INT4, PdKvMode.NVFP4):
        return page_tokens * 2 * 128 * 1
    raise ValueError(f"Unsupported kv_mode: {mode}")


def qwen4_kv_scale_bytes_per_page(
    mode: PdKvMode, page_tokens: int = DEFAULT_PAGE_TOKENS
) -> int:
    if mode == PdKvMode.BF16:
        return 0
    return page_tokens * 2 * 8 * 2


def qwen4_kv_page_stride_bytes(
    mode: PdKvMode,
    page_tokens: int = DEFAULT_PAGE_TOKENS,
    num_qsa_layers: int = QWEN4_NUM_QSA_LAYERS,
) -> int:
    return num_qsa_layers * 2 * (
        qwen4_kv_data_bytes_per_page(mode, page_tokens)
        + qwen4_kv_scale_bytes_per_page(mode, page_tokens)
    )


def qwen4_gdn_checkpoint_sizes(include_idx_tail: bool = True) -> Dict[str, int]:
    """Exact byte breakdown of Qwen4-35B-A3B `RadixGdnCheckpoint`."""
    gdn_rows_l = 32 * 128
    gdn_l = gdn_rows_l * 128
    conv_l = 3 * QWEN4_GDN_QKV_DIM

    gdn_state_q8_bytes = QWEN4_NUM_GDN_LAYERS * gdn_l * 1
    gdn_state_sc_bytes = QWEN4_NUM_GDN_LAYERS * gdn_rows_l * 4
    gdn_conv_bytes = QWEN4_NUM_GDN_LAYERS * conv_l * 4
    ple_conv_bytes = 9 * QWEN4_HC_DIM * 2
    idx_tail_bytes = (QWEN4_NUM_QSA_LAYERS * 3 * 128 * 2) if include_idx_tail else 0
    raw_total = (
        gdn_state_q8_bytes
        + gdn_state_sc_bytes
        + gdn_conv_bytes
        + ple_conv_bytes
        + idx_tail_bytes
    )
    return {
        "gdn_state_q8_bytes": gdn_state_q8_bytes,
        "gdn_state_sc_bytes": gdn_state_sc_bytes,
        "gdn_recurrent_total_bytes": gdn_state_q8_bytes + gdn_state_sc_bytes,
        "gdn_conv_bytes": gdn_conv_bytes,
        "ple_conv_bytes": ple_conv_bytes,
        "idx_tail_bytes": idx_tail_bytes,
        "raw_total_bytes": raw_total,
        "wire_section_bytes": _GDN_HDR_STRUCT.size + raw_total,
    }


def estimate_qwen4_frame_bytes(
    seq_len: int,
    kv_mode: PdKvMode,
    *,
    page_tokens: int = DEFAULT_PAGE_TOKENS,
    include_gdn: bool = True,
    include_idx_tail: bool = True,
) -> int:
    """Compute exact wire frame size in bytes for a Qwen4 prompt of `seq_len` tokens."""
    num_pages = (seq_len + page_tokens - 1) // page_tokens
    stride = qwen4_kv_page_stride_bytes(kv_mode, page_tokens)
    gdn_bytes = (
        qwen4_gdn_checkpoint_sizes(include_idx_tail=include_idx_tail)["wire_section_bytes"]
        if include_gdn
        else 0
    )
    return _FRAME_HDR_STRUCT.size + (num_pages * 8) + (num_pages * stride) + gdn_bytes


def estimate_lan_transfer_ms(
    total_bytes: int,
    link_gbps: float,
    efficiency: float = 0.90,
) -> float:
    """Estimate LAN transfer time in milliseconds at `link_gbps` with TCP/framing efficiency."""
    if link_gbps <= 0 or efficiency <= 0:
        raise ValueError("link_gbps and efficiency must be > 0")
    effective_bytes_per_sec = (link_gbps * 1e9 / 8.0) * efficiency
    return (total_bytes / effective_bytes_per_sec) * 1000.0


@dataclass
class RadixGdnCheckpointWire:
    """Raw byte-backed representation of `zako_kv::RadixGdnCheckpoint`."""

    pos: int = 0
    has_next_tok: bool = False
    next_tok: int = 0
    ple_prev: Tuple[int, int] = (0, 0)
    gdn_state_q8: BytesLike = b""   # int8[N]   (1 byte/elem)
    gdn_state_sc: BytesLike = b""   # float32[N] (4 bytes/elem)
    gdn_conv: BytesLike = b""       # float32[N] (4 bytes/elem)
    ple_conv: BytesLike = b""       # uint16[N]  (2 bytes/elem)
    idx_tail: BytesLike = b""       # uint16[N]  (2 bytes/elem)
    host_bytes_hint: int = 0

    def validate_element_alignments(self) -> Tuple[int, int, int, int, int]:
        n_q8 = len(self.gdn_state_q8)
        b_sc = len(self.gdn_state_sc)
        b_cv = len(self.gdn_conv)
        b_pl = len(self.ple_conv)
        b_ix = len(self.idx_tail)
        if b_sc % 4 != 0:
            raise PdWireError("gdn_state_sc byte length must be multiple of 4")
        if b_cv % 4 != 0:
            raise PdWireError("gdn_conv byte length must be multiple of 4")
        if b_pl % 2 != 0:
            raise PdWireError("ple_conv byte length must be multiple of 2")
        if b_ix % 2 != 0:
            raise PdWireError("idx_tail byte length must be multiple of 2")
        return n_q8, b_sc // 4, b_cv // 4, b_pl // 2, b_ix // 2

    def wire_bytes_len(self) -> int:
        self.validate_element_alignments()
        return (
            _GDN_HDR_STRUCT.size
            + len(self.gdn_state_q8)
            + len(self.gdn_state_sc)
            + len(self.gdn_conv)
            + len(self.ple_conv)
            + len(self.idx_tail)
        )


@dataclass
class PdFrameHeader:
    magic: bytes
    version: int
    kv_mode: PdKvMode
    flags: int
    model_hash: int
    seq_len: int
    page_tokens: int
    num_pages: int
    page_stride_bytes: int
    gdn_ckpt_bytes: int
    payload_fnv1a64: int
    payload_crc32: int
    reserved: int
    total_payload_bytes: int


@dataclass
class PdFrameView:
    """Zero-copy decoded view over a wire buffer (slices are `memoryview`s)."""

    header: PdFrameHeader
    page_hashes: Tuple[int, ...]
    kv_pages: memoryview
    gdn_ckpt: Optional[RadixGdnCheckpointWire]


def encode_pd_frame(
    *,
    model_hash: int,
    seq_len: int,
    kv_mode: PdKvMode,
    page_hashes: Sequence[int],
    kv_pages: BytesLike,
    page_stride_bytes: int,
    page_tokens: int = DEFAULT_PAGE_TOKENS,
    gdn_ckpt: Optional[RadixGdnCheckpointWire] = None,
) -> bytearray:
    """Encode a P/D handoff frame into a contiguous `bytearray`."""
    if page_tokens <= 0:
        raise PdWireError("page_tokens must be > 0")
    num_pages = len(page_hashes)
    expected_kv_bytes = num_pages * page_stride_bytes
    kv_mv = memoryview(kv_pages).cast("B")
    if len(kv_mv) != expected_kv_bytes:
        raise PdWireError(
            f"kv_pages length {len(kv_mv)} != num_pages({num_pages}) * stride({page_stride_bytes})"
        )

    hashes_bytes = num_pages * 8
    gdn_bytes = gdn_ckpt.wire_bytes_len() if gdn_ckpt is not None else 0
    total_payload_bytes = hashes_bytes + expected_kv_bytes + gdn_bytes
    total_bytes = _FRAME_HDR_STRUCT.size + total_payload_bytes

    buf = bytearray(total_bytes)
    mv = memoryview(buf)
    off = _FRAME_HDR_STRUCT.size

    if num_pages > 0:
        struct.pack_into(f"<{num_pages}Q", buf, off, *page_hashes)
        off += hashes_bytes
    if expected_kv_bytes > 0:
        mv[off : off + expected_kv_bytes] = kv_mv
        off += expected_kv_bytes
    if gdn_ckpt is not None:
        n_q8, n_sc, n_cv, n_pl, n_ix = gdn_ckpt.validate_element_alignments()
        hint = gdn_ckpt.host_bytes_hint or (
            len(gdn_ckpt.ple_conv)
            + len(gdn_ckpt.gdn_state_q8)
            + len(gdn_ckpt.gdn_state_sc)
            + len(gdn_ckpt.gdn_conv)
            + len(gdn_ckpt.idx_tail)
        )
        _GDN_HDR_STRUCT.pack_into(
            buf,
            off,
            gdn_ckpt.pos,
            1 if gdn_ckpt.has_next_tok else 0,
            gdn_ckpt.next_tok,
            gdn_ckpt.ple_prev[0],
            gdn_ckpt.ple_prev[1],
            n_q8,
            n_sc,
            n_cv,
            n_pl,
            n_ix,
            0,
            hint,
        )
        off += _GDN_HDR_STRUCT.size
        for arr in (
            gdn_ckpt.gdn_state_q8,
            gdn_ckpt.gdn_state_sc,
            gdn_ckpt.gdn_conv,
            gdn_ckpt.ple_conv,
            gdn_ckpt.idx_tail,
        ):
            arr_mv = memoryview(arr).cast("B")
            n = len(arr_mv)
            if n:
                mv[off : off + n] = arr_mv
                off += n

    payload_mv = mv[_FRAME_HDR_STRUCT.size :]
    payload_crc = crc32_ieee(payload_mv)
    payload_fnv = fnv1a64(payload_mv)
    flags = FLAG_HAS_GDN_CKPT if gdn_ckpt is not None else 0

    _FRAME_HDR_STRUCT.pack_into(
        buf,
        0,
        PD_WIRE_MAGIC,
        PD_WIRE_VERSION,
        int(kv_mode),
        flags,
        model_hash & _U64_MASK,
        seq_len,
        page_tokens,
        num_pages,
        page_stride_bytes,
        gdn_bytes,
        payload_fnv,
        payload_crc,
        0,
        total_payload_bytes,
    )
    return buf


def decode_pd_frame(
    buf: BytesLike, *, verify_checksum: bool = True
) -> PdFrameView:
    """Zero-copy decode a P/D wire frame from any bytes-like buffer."""
    mv = memoryview(buf).cast("B")
    if len(mv) < _FRAME_HDR_STRUCT.size:
        raise PdWireError("buffer shorter than 64-byte PdFrameHeader")

    (
        magic,
        version,
        kv_mode_raw,
        flags,
        model_hash,
        seq_len,
        page_tokens,
        num_pages,
        page_stride_bytes,
        gdn_ckpt_bytes,
        payload_fnv1a64,
        payload_crc32,
        reserved,
        total_payload_bytes,
    ) = _FRAME_HDR_STRUCT.unpack_from(mv, 0)

    if magic != PD_WIRE_MAGIC:
        raise PdWireError(f"invalid magic {magic!r}, expected {PD_WIRE_MAGIC!r}")
    if version != PD_WIRE_VERSION:
        raise PdWireError(f"unsupported wire version {version}")
    try:
        kv_mode = PdKvMode(kv_mode_raw)
    except ValueError as exc:
        raise PdWireError(f"invalid kv_mode {kv_mode_raw}") from exc
    if page_tokens == 0:
        raise PdWireError("invalid page_tokens == 0")

    avail_payload = len(mv) - _FRAME_HDR_STRUCT.size
    if total_payload_bytes != avail_payload:
        raise PdWireError(
            f"total_payload_bytes {total_payload_bytes} != buffer payload {avail_payload}"
        )

    has_gdn = bool(flags & FLAG_HAS_GDN_CKPT)
    if not has_gdn and gdn_ckpt_bytes != 0:
        raise PdWireError("gdn_ckpt_bytes non-zero without FLAG_HAS_GDN_CKPT")
    if has_gdn and gdn_ckpt_bytes < _GDN_HDR_STRUCT.size:
        raise PdWireError("gdn_ckpt_bytes smaller than 64-byte PdGdnSectionHeader")

    hashes_bytes = num_pages * 8
    kv_bytes = num_pages * page_stride_bytes
    if hashes_bytes + kv_bytes + gdn_ckpt_bytes != total_payload_bytes:
        raise PdWireError("section sizes do not sum to total_payload_bytes")

    payload_mv = mv[_FRAME_HDR_STRUCT.size :]
    if verify_checksum:
        got_crc = crc32_ieee(payload_mv)
        if got_crc != payload_crc32:
            raise PdWireError(
                f"payload CRC32 mismatch: got 0x{got_crc:08x}, expected 0x{payload_crc32:08x}"
            )
        got_fnv = fnv1a64(payload_mv)
        if got_fnv != payload_fnv1a64:
            raise PdWireError(
                f"payload FNV-1a mismatch: got 0x{got_fnv:016x}, expected 0x{payload_fnv1a64:016x}"
            )

    off = _FRAME_HDR_STRUCT.size
    page_hashes = (
        struct.unpack_from(f"<{num_pages}Q", mv, off) if num_pages > 0 else ()
    )
    off += hashes_bytes
    kv_pages = mv[off : off + kv_bytes]
    off += kv_bytes

    gdn_ckpt: Optional[RadixGdnCheckpointWire] = None
    if has_gdn:
        (
            pos,
            has_next_tok,
            next_tok,
            ple_prev_0,
            ple_prev_1,
            n_q8,
            n_sc,
            n_cv,
            n_pl,
            n_ix,
            _gdn_res,
            host_bytes_hint,
        ) = _GDN_HDR_STRUCT.unpack_from(mv, off)
        off += _GDN_HDR_STRUCT.size

        b_q8 = n_q8 * 1
        b_sc = n_sc * 4
        b_cv = n_cv * 4
        b_pl = n_pl * 2
        b_ix = n_ix * 2
        if _GDN_HDR_STRUCT.size + b_q8 + b_sc + b_cv + b_pl + b_ix != gdn_ckpt_bytes:
            raise PdWireError("GDN section array lengths do not match gdn_ckpt_bytes")

        q8_mv = mv[off : off + b_q8]
        off += b_q8
        sc_mv = mv[off : off + b_sc]
        off += b_sc
        cv_mv = mv[off : off + b_cv]
        off += b_cv
        pl_mv = mv[off : off + b_pl]
        off += b_pl
        ix_mv = mv[off : off + b_ix]
        off += b_ix

        gdn_ckpt = RadixGdnCheckpointWire(
            pos=pos,
            has_next_tok=bool(has_next_tok),
            next_tok=next_tok,
            ple_prev=(ple_prev_0, ple_prev_1),
            gdn_state_q8=q8_mv,
            gdn_state_sc=sc_mv,
            gdn_conv=cv_mv,
            ple_conv=pl_mv,
            idx_tail=ix_mv,
            host_bytes_hint=host_bytes_hint,
        )

    header = PdFrameHeader(
        magic=magic,
        version=version,
        kv_mode=kv_mode,
        flags=flags,
        model_hash=model_hash,
        seq_len=seq_len,
        page_tokens=page_tokens,
        num_pages=num_pages,
        page_stride_bytes=page_stride_bytes,
        gdn_ckpt_bytes=gdn_ckpt_bytes,
        payload_fnv1a64=payload_fnv1a64,
        payload_crc32=payload_crc32,
        reserved=reserved,
        total_payload_bytes=total_payload_bytes,
    )
    return PdFrameView(
        header=header,
        page_hashes=page_hashes,
        kv_pages=kv_pages,
        gdn_ckpt=gdn_ckpt,
    )
