import json
import struct
from pathlib import Path

import numpy as np

import importlib.util

_MOD_PATH = Path(__file__).resolve().parents[1] / "engines/zako/tools/pack_qwen4_vision.py"
_SPEC = importlib.util.spec_from_file_location("pack_qwen4_vision", _MOD_PATH)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
GGML_BF16 = _MOD.GGML_BF16
GGML_F32 = _MOD.GGML_F32
Q4VS_MAGIC = _MOD.Q4VS_MAGIC
Q4VS_VERSION = _MOD.Q4VS_VERSION
pack_qwen4_vision = _MOD.pack_qwen4_vision


def _write_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(b)))
    buf.extend(b)


def _write_synthetic_gguf(path: Path) -> None:
    buf = bytearray()
    buf.extend(b"GGUF")
    # version=3, n_tensors=4, n_kv=4
    buf.extend(struct.pack("<IQQ", 3, 4, 4))

    # KV entries
    for k, v in [
        ("clip.vision.block_count", 27),
        ("clip.vision.embedding_length", 1152),
        ("clip.vision.spatial_merge_size", 2),
        ("general.alignment", 32),
    ]:
        _write_str(buf, k)
        buf.extend(struct.pack("<II", 4, v))  # u32

    w0 = np.arange(12, dtype=np.float32)
    w1 = np.ones(12, dtype=np.float32) * 2.0
    bias = np.array([0.5, -0.5], dtype=np.float32)
    mm = np.array([0x3F80, 0x4000, 0x4040, 0x4080], dtype=np.uint16)

    tensors = [
        ("v.patch_embd.weight", [2, 2, 3, 1], GGML_F32, w0.tobytes()),
        ("v.patch_embd.weight.1", [2, 2, 3, 1], GGML_F32, w1.tobytes()),
        ("v.patch_embd.bias", [2], GGML_F32, bias.tobytes()),
        ("mm.0.weight", [2, 2], GGML_BF16, mm.tobytes()),
    ]
    off = 0
    for name, dims, gtype, raw in tensors:
        _write_str(buf, name)
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", gtype, off))
        off = (off + len(raw) + 31) // 32 * 32

    pad = (32 - (len(buf) % 32)) % 32
    buf.extend(b"\x00" * pad)
    for _, _, _, raw in tensors:
        buf.extend(raw)
        tpad = (32 - (len(raw) % 32)) % 32
        buf.extend(b"\x00" * tpad)

    path.write_bytes(buf)


def test_pack_qwen4_vision_fuses_temporal_patch_and_aligns(tmp_path: Path) -> None:
    src = tmp_path / "mmproj.gguf"
    dst = tmp_path / "qwen4_vision.q4vis"
    _write_synthetic_gguf(src)

    summary = pack_qwen4_vision(src, dst)
    assert len(summary["tensors"]) == 3  # weight.1 fused into weight
    assert dst.exists()

    raw = dst.read_bytes()
    assert raw[:4] == Q4VS_MAGIC
    ver, hlen = struct.unpack("<IQ", raw[4:16])
    assert ver == Q4VS_VERSION
    header = json.loads(raw[16 : 16 + hlen])
    assert header["meta"]["still_fused_temporal_patch"] is True
    assert header["meta"]["block_count"] == 27

    data_start = ((16 + hlen) + 63) // 64 * 64
    by_name = {t["name"]: t for t in header["tensors"]}
    assert "v.patch_embd.weight.1" not in by_name
    assert set(by_name.keys()) == {"v.patch_embd.weight", "v.patch_embd.bias", "mm.0.weight"}

    for t in header["tensors"]:
        assert (data_start + t["offset"]) % 64 == 0

    pe = by_name["v.patch_embd.weight"]
    vals = np.frombuffer(
        raw[data_start + pe["offset"] : data_start + pe["offset"] + pe["nbytes"]],
        dtype=np.float32,
    )
    expected = np.arange(12, dtype=np.float32) + 2.0
    np.testing.assert_allclose(vals, expected)
