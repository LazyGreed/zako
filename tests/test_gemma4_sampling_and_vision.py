"""Unit tests for Gemma 4 default sampling preset and PIL-free bicubic resize."""

from __future__ import annotations

import io
import struct
import zlib
from unittest import mock

import numpy as np
import pytest

import pathlib
import sys

_TOOLS_DIR = str(pathlib.Path(__file__).resolve().parents[1] / "engines" / "zako" / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from model_registry import GEMMA4_DEFAULT_SAMPLING
from zako_serving import multimodal


def _make_png_bytes(width: int, height: int, rgb: bytes) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw = bytearray()
    row_bytes = width * 3
    for y in range(height):
        raw.append(0)
        raw.extend(rgb[y * row_bytes : (y + 1) * row_bytes])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 1))
        + chunk(b"IEND", b"")
    )


def test_gemma4_default_sampling_matches_hf_plus_rep_guard():
    assert GEMMA4_DEFAULT_SAMPLING["temperature"] == pytest.approx(1.0)
    assert GEMMA4_DEFAULT_SAMPLING["top_p"] == pytest.approx(0.95)
    assert GEMMA4_DEFAULT_SAMPLING["top_k"] == 64
    assert GEMMA4_DEFAULT_SAMPLING["min_p"] == pytest.approx(0.0)
    assert GEMMA4_DEFAULT_SAMPLING["repetition_penalty"] == pytest.approx(1.08)


def test_numpy_bicubic_preserves_thin_strokes_on_downscale():
    """4x downscale of 1-pixel horizontal/vertical dark strokes must not drop strokes."""
    src_w, src_h = 384, 384
    dst_w, dst_h = 96, 96
    img = np.full((src_h, src_w, 3), 255, dtype=np.uint8)
    # 1px dark horizontal lines spaced every 16px (thin diacritic proxy)
    for y in range(8, src_h, 16):
        img[y, 16 : src_w - 16, :] = 0
    rgb = img.tobytes()

    bicubic_bytes = multimodal._resize_rgb_numpy_bicubic(rgb, src_w, src_h, dst_w, dst_h)
    out = np.frombuffer(bicubic_bytes, dtype=np.uint8).reshape(dst_h, dst_w, 3)

    # Every 4th output row around y=2, 6, 10, ... must show antialiased stroke contrast (< 230)
    stroke_rows = [y // 4 for y in range(8, src_h, 16)]
    min_per_stroke = [int(out[r, 10 : dst_w - 10, 0].min()) for r in stroke_rows]
    assert max(min_per_stroke) < 230, f"thin stroke vanished: {min_per_stroke}"


def test_numpy_bicubic_close_to_pil_bicubic():
    pil_img = pytest.importorskip("PIL.Image")
    rng = np.random.default_rng(7)
    src_w, src_h = 320, 240
    dst_w, dst_h = 144, 96
    arr = rng.integers(0, 256, size=(src_h, src_w, 3), dtype=np.uint8)
    # Smooth gradient + sharp text-like bar
    arr[40:44, 20:300, :] = 0
    arr[100:120, 50:260, :] = 255

    np_out = np.frombuffer(
        multimodal._resize_rgb_numpy_bicubic(arr.tobytes(), src_w, src_h, dst_w, dst_h),
        dtype=np.uint8,
    ).reshape(dst_h, dst_w, 3)
    resample = getattr(getattr(pil_img, "Resampling", pil_img), "BICUBIC")
    pil_out = np.asarray(pil_img.fromarray(arr).resize((dst_w, dst_h), resample=resample))

    mae = float(np.mean(np.abs(np_out.astype(np.float32) - pil_out.astype(np.float32))))
    assert mae < 2.0, f"NumPy bicubic diverged from PIL BICUBIC: MAE={mae:.3f}"


def test_preprocess_gemma4_image_uses_numpy_bicubic_when_pil_absent():
    src_w, src_h = 192, 192
    arr = np.full((src_h, src_w, 3), 240, dtype=np.uint8)
    arr[96, :, :] = 10
    png = _make_png_bytes(src_w, src_h, arr.tobytes())

    with mock.patch.object(multimodal, "_PILImage", None):
        with mock.patch.object(
            multimodal,
            "_resize_rgb_numpy_bicubic",
            wraps=multimodal._resize_rgb_numpy_bicubic,
        ) as spy:
            proc = multimodal.preprocess_gemma4_image(png, max_soft_tokens=16)
            assert proc.n_soft_tokens <= 16
            assert proc.n_patches == proc.grid_h * proc.grid_w
            assert len(proc.patches_f32) == proc.n_patches * (multimodal.GEMMA4_PATCH_SIZE ** 2 * 3 * 4)
            assert spy.called
