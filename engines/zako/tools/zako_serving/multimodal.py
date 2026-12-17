"""Multimodal payload parsing, Gemma 4 image preprocessing, ZKVI POSIX SHM, and token expansion."""
from __future__ import annotations

import array
import base64
import glob
import io
import math
import os
import re
import shutil
import struct
import subprocess
import urllib.request
import uuid
import wave
import zlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as _np  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    _np = None

try:
    from PIL import Image as _PILImage  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    _PILImage = None


ZKVI_MAGIC: bytes = b"ZKVI"
ZKVI_VERSION: int = 1
ZKVI_HEADER_STRUCT = struct.Struct("<4sIIIII")  # 24 bytes
ZKVI_IMAGE_ENTRY_STRUCT = struct.Struct("<IIII")  # 16 bytes per image

GEMMA4_PATCH_SIZE: int = 16
GEMMA4_POOLING_KERNEL: int = 3
GEMMA4_MAX_SOFT_TOKENS: int = 280
GEMMA4_MAX_SUPPORTED_SOFT_TOKENS: int = 1120
GEMMA4_PATCH_DIM: int = GEMMA4_PATCH_SIZE * GEMMA4_PATCH_SIZE * 3  # 768

GEMMA4_BOI_TOKEN_ID: int = 255999
GEMMA4_IMAGE_SOFT_TOKEN_ID: int = 258880
GEMMA4_EOI_TOKEN_ID: int = 258882
IMAGE_PLACEHOLDER_STR: str = "<|image|>"

ZKAU_MAGIC: bytes = b"ZKAU"
ZKAU_VERSION: int = 1
ZKAU_HEADER_STRUCT = struct.Struct("<4sIIIII")  # 24 bytes

GEMMA4_AUDIO_SAMPLE_RATE: int = 16000
GEMMA4_AUDIO_FRAME_DIM: int = 640
GEMMA4_MAX_AUDIO_TOKENS: int = 750  # 30 s @ 25 tok/s (640 samples/tok)
GEMMA4_BOA_TOKEN_ID: int = 256000
GEMMA4_AUDIO_SOFT_TOKEN_ID: int = 258881
GEMMA4_EOA_TOKEN_ID: int = 258883
AUDIO_PLACEHOLDER_STR: str = "<|audio|>"

SHM_DIR: str = "/dev/shm"
SHM_PREFIX: str = "zako_vis_"
AUDIO_SHM_PREFIX: str = "zako_aud_"
MAX_IMAGE_BYTES: int = 20 * 1024 * 1024
MAX_IMAGES_PER_REQUEST: int = 16
REMOTE_FETCH_TIMEOUT_S: float = 10.0

_G4VIS_HEADER_STRUCT = struct.Struct("<QIIQQ")  # 32 bytes
_G4VIS_MAGIC_U64: int = int.from_bytes(b"ZKG4VIS1", "little")
_G4VIS_ENTRY_SIZE: int = 184
_G4VIS_UNIFIED_META_STRUCT = struct.Struct("<4s10Iff3I")  # 64 bytes

_DATA_URL_RE = re.compile(
    r"^data:(?P<mime>image/[a-zA-Z0-9.+-]+)(?:;[a-zA-Z0-9=.+-]+)*;base64,(?P<b64>.+)$",
    re.DOTALL,
)
_SAFE_SHM_NAME_RE = re.compile(r"^zako_vis_[A-Za-z0-9_-]{4,64}$")
_SAFE_AUDIO_SHM_NAME_RE = re.compile(r"^zako_aud_[A-Za-z0-9_-]{4,64}$")


class MultimodalError(ValueError):
    """Domain error for malformed or disallowed multimodal inputs (HTTP 400)."""

    http_status: int = 400
    err_type: str = "invalid_request_error"
    code: str = "invalid_multimodal_input"

    def __init__(
        self,
        message: str,
        *,
        http_status: int = 400,
        err_type: str = "invalid_request_error",
        code: str = "invalid_multimodal_input",
    ) -> None:
        self.http_status = int(http_status)
        self.err_type = str(err_type)
        self.code = str(code)
        super().__init__(message)


class VisionUnsupportedError(MultimodalError):
    """Raised when vision inputs target a model/engine without `--vision` support."""

    def __init__(self, message: str = "Model does not support vision inputs") -> None:
        super().__init__(
            message,
            http_status=400,
            err_type="invalid_request_error",
            code="vision_not_supported",
        )


@dataclass(frozen=True, slots=True)
class ImagePayload:
    """Decoded raw image bytes extracted from a chat message."""

    data: bytes
    mime_type: str = "image/png"
    detail: str = "auto"
    source_url: Optional[str] = None


@dataclass(frozen=True, slots=True)
class AudioPayload:
    """Decoded raw audio clip extracted from an `input_audio` block."""

    data: bytes
    audio_format: str = "wav"
    mime_type: str = "audio/wav"


@dataclass(frozen=True, slots=True)
class ProcessedImage:
    """Gemma 4 patchified image ready for ZKVI SHM serialization."""

    patches_f32: bytes  # [N_p, 768] little-endian float32
    coords_i32: bytes  # [N_p, 2] little-endian int32 (row, col)
    grid_h: int
    grid_w: int
    n_patches: int
    n_soft_tokens: int


@dataclass(frozen=True, slots=True)
class ProcessedAudio:
    """Gemma 4 unified audio frames ready for ZKAU SHM serialization."""

    frames_f32: bytes  # [T, 640] little-endian float32 PCM in [-1.0, 1.0]
    n_tokens: int
    frame_dim: int = GEMMA4_AUDIO_FRAME_DIM
    sample_rate: int = GEMMA4_AUDIO_SAMPLE_RATE
    n_samples: int = 0


@dataclass(slots=True)
class VisionShmHandle:
    """Handle to a `/dev/shm/zako_vis_<rid>` binary vision payload."""

    shm_name: str
    shm_path: str
    n_images: int
    total_patches: int
    soft_token_counts: Tuple[int, ...]
    byte_size: int
    _unlinked: bool = False

    def unlink(self) -> bool:
        """Idempotently remove the SHM file if it still exists."""
        if self._unlinked:
            return False
        self._unlinked = True
        try:
            os.unlink(self.shm_path)
            return True
        except FileNotFoundError:
            return False
        except OSError:
            return False


@dataclass(slots=True)
class AudioShmHandle:
    """Handle to a `/dev/shm/zako_aud_<rid>` binary audio payload."""

    shm_name: str
    shm_path: str
    n_clips: int
    total_tokens: int
    token_counts: Tuple[int, ...]
    byte_size: int
    _unlinked: bool = False

    def unlink(self) -> bool:
        """Idempotently remove the audio SHM file if it still exists."""
        if self._unlinked:
            return False
        self._unlinked = True
        try:
            os.unlink(self.shm_path)
            return True
        except FileNotFoundError:
            return False
        except OSError:
            return False

    def __enter__(self) -> "VisionShmHandle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.unlink()


@dataclass(slots=True)
class PreparedMultimodalPrompt:
    """Result of parsing, transcribing, preprocessing, and token-expanding a chat request."""

    messages: List[Dict[str, Any]]
    images: List[ImagePayload]
    audio_clips: List[AudioPayload]
    vis_handle: Optional[VisionShmHandle] = None
    soft_token_counts: Tuple[int, ...] = ()
    extra_vision_tokens: int = 0


def allow_remote_image_urls() -> bool:
    """Return True only when `ZAKO_ALLOW_REMOTE_IMAGE_URLS=1` is explicitly set."""
    val = (os.environ.get("ZAKO_ALLOW_REMOTE_IMAGE_URLS") or "").strip().lower()
    return val in ("1", "true", "yes", "on")


def unlink_vision_shm(shm_name: Optional[str], *, shm_dir: str = SHM_DIR) -> bool:
    """Safely unlink `/dev/shm/<shm_name>` if valid and present."""
    if not shm_name or not isinstance(shm_name, str):
        return False
    clean = shm_name.strip()
    if not _SAFE_SHM_NAME_RE.match(clean):
        return False
    path = os.path.join(shm_dir, clean)
    try:
        os.unlink(path)
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return False


def _decode_image_url(url: str, *, detail: str = "auto", allow_remote: bool = False) -> ImagePayload:
    raw_url = (url or "").strip()
    if not raw_url:
        raise MultimodalError("`image_url.url` must be a non-empty string", code="invalid_image_url")

    m = _DATA_URL_RE.match(raw_url)
    if m is not None:
        mime = m.group("mime").lower()
        b64_str = re.sub(r"\s+", "", m.group("b64"))
        try:
            data = base64.b64decode(b64_str, validate=True)
        except Exception as exc:
            raise MultimodalError(f"Invalid base64 image payload: {exc}", code="invalid_image_data") from exc
        if not data:
            raise MultimodalError("Image payload is empty", code="invalid_image_data")
        if len(data) > MAX_IMAGE_BYTES:
            raise MultimodalError(
                f"Image payload exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MiB limit",
                code="image_too_large",
            )
        return ImagePayload(data=data, mime_type=mime, detail=detail)

    lower = raw_url.lower()
    if lower.startswith("http://") or lower.startswith("https://"):
        if not allow_remote:
            raise MultimodalError(
                "External HTTP(S) image URLs are disabled for SSRF safety; pass a data:image/...;base64,... URL "
                "or set ZAKO_ALLOW_REMOTE_IMAGE_URLS=1",
                code="remote_image_url_disabled",
            )
        req = urllib.request.Request(raw_url, headers={"User-Agent": "zako-serving/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=REMOTE_FETCH_TIMEOUT_S) as resp:
                data = resp.read(MAX_IMAGE_BYTES + 1)
                ct = (resp.headers.get("Content-Type") or "image/png").split(";", 1)[0].strip().lower()
        except Exception as exc:
            raise MultimodalError(f"Failed to fetch remote image URL: {exc}", code="remote_image_fetch_failed") from exc
        if not data:
            raise MultimodalError("Remote image URL returned empty body", code="invalid_image_data")
        if len(data) > MAX_IMAGE_BYTES:
            raise MultimodalError(
                f"Remote image exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MiB limit",
                code="image_too_large",
            )
        if not ct.startswith("image/"):
            ct = "image/png"
        return ImagePayload(data=data, mime_type=ct, detail=detail, source_url=raw_url)

    raise MultimodalError(
        "Unsupported `image_url.url` scheme; expected `data:image/...;base64,...`",
        code="invalid_image_url",
    )


def _decode_input_audio(audio_obj: Any) -> AudioPayload:
    if not isinstance(audio_obj, dict):
        raise MultimodalError("`input_audio` must be an object with `data` and `format`", code="invalid_audio")
    raw_b64 = audio_obj.get("data")
    if not isinstance(raw_b64, str) or not raw_b64.strip():
        raise MultimodalError("`input_audio.data` must be a non-empty base64 string", code="invalid_audio")
    raw_fmt = str(audio_obj.get("format") or "wav").split(";", 1)[0].strip().lstrip(".").lower()
    for prefix in ("audio/", "video/", "application/"):
        if raw_fmt.startswith(prefix):
            raw_fmt = raw_fmt[len(prefix) :]
            break
    if raw_fmt.startswith("x-"):
        raw_fmt = raw_fmt[2:]
    if raw_fmt == "mpeg":
        raw_fmt = "mp3"
    elif raw_fmt in ("", "octet-stream"):
        raw_fmt = "audio"
    fmt = raw_fmt
    try:
        data = base64.b64decode(re.sub(r"\s+", "", raw_b64), validate=True)
    except Exception as exc:
        raise MultimodalError(f"Invalid base64 audio payload: {exc}", code="invalid_audio") from exc
    if not data:
        raise MultimodalError("`input_audio.data` decoded to empty bytes", code="invalid_audio")
    mime = f"audio/{fmt}" if fmt else "audio/wav"
    return AudioPayload(data=data, audio_format=fmt or "audio", mime_type=mime)


def has_multimodal_blocks(messages: Sequence[Dict[str, Any]]) -> bool:
    """Fast O(N) scan returning True if any message contains `image_url` or `input_audio` blocks."""
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") in (
                    "image_url",
                    "input_image",
                    "image",
                    "input_audio",
                ):
                    return True
    return False


def extract_multimodal_from_messages(
    messages: Sequence[Dict[str, Any]],
    *,
    allow_remote_urls: Optional[bool] = None,
    transcribe_fn: Optional[Callable[[AudioPayload], str]] = None,
    native_audio: bool = False,
) -> Tuple[List[Dict[str, Any]], List[ImagePayload], List[AudioPayload]]:
    """Parse OpenAI `messages[].content` list blocks into normalized messages, images, and audio.

    Text-only messages (`content` is `str` or `None`) are returned untouched.
    Image blocks are replaced with `<|image|>` placeholders in order.
    Audio blocks are transcribed via `transcribe_fn` (when supplied) and spliced as
    `[Audio transcript]: <text>`.
    """
    allow_remote = allow_remote_image_urls() if allow_remote_urls is None else bool(allow_remote_urls)
    out_messages: List[Dict[str, Any]] = []
    images: List[ImagePayload] = []
    audio_clips: List[AudioPayload] = []

    for raw_msg in messages:
        if not isinstance(raw_msg, dict):
            continue
        content = raw_msg.get("content")
        if not isinstance(content, list):
            out_messages.append(dict(raw_msg))
            continue

        msg_copy = dict(raw_msg)
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
                continue
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype in ("text", "input_text", "output_text") or (btype is None and "text" in block):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif btype in ("image_url", "input_image"):
                img_field = block.get("image_url")
                if isinstance(img_field, dict):
                    url = str(img_field.get("url") or "")
                    detail = str(img_field.get("detail") or block.get("detail") or "auto")
                elif isinstance(img_field, str):
                    url = img_field
                    detail = str(block.get("detail") or "auto")
                else:
                    url = str(block.get("url") or "")
                    detail = str(block.get("detail") or "auto")
                if len(images) >= MAX_IMAGES_PER_REQUEST:
                    raise MultimodalError(
                        f"Too many images in a single request (max {MAX_IMAGES_PER_REQUEST})",
                        code="too_many_images",
                    )
                images.append(_decode_image_url(url, detail=detail, allow_remote=allow_remote))
                parts.append(IMAGE_PLACEHOLDER_STR)
            elif btype == "input_audio":
                audio_obj = block.get("input_audio") if isinstance(block.get("input_audio"), dict) else block
                clip = _decode_input_audio(audio_obj)
                audio_clips.append(clip)
                if native_audio:
                    parts.append(AUDIO_PLACEHOLDER_STR)
                elif transcribe_fn is not None:
                    transcript = (transcribe_fn(clip) or "").strip()
                    parts.append(f"[Audio transcript]: {transcript}")
                else:
                    parts.append("[Audio transcript]: ")

        msg_copy["content"] = "\n".join(p for p in parts if p != "") if parts else ""
        out_messages.append(msg_copy)

    return out_messages, images, audio_clips


# ---------------------------------------------------------------------------
# Gemma 4 Image Preprocessing (patch_size=16, pooling_kernel=3, max_soft=280)
# ---------------------------------------------------------------------------


def compute_gemma4_grid(
    orig_h: int,
    orig_w: int,
    *,
    patch_size: int = GEMMA4_PATCH_SIZE,
    pooling_kernel_size: int = GEMMA4_POOLING_KERNEL,
    max_soft_tokens: int = GEMMA4_MAX_SOFT_TOKENS,
) -> Tuple[int, int, int, int, int]:
    """Compute aspect-preserving `(target_h, target_w, grid_h, grid_w, n_soft_tokens)`.

    Guarantees:
      - `target_h % (patch_size * pooling_kernel_size) == 0`
      - `target_w % (patch_size * pooling_kernel_size) == 0`
      - `grid_h = target_h // patch_size`, `grid_w = target_w // patch_size`
      - `n_soft_tokens = (grid_h // pooling_kernel_size) * (grid_w // pooling_kernel_size)`
      - `1 <= n_soft_tokens <= max_soft_tokens`
    """
    if orig_h <= 0 or orig_w <= 0:
        raise MultimodalError(f"Invalid image dimensions: {orig_w}x{orig_h}", code="invalid_image_data")
    # Match HF transformers Gemma4 / Gemma4Unified get_aspect_ratio_preserving_size:
    # always scale (upscale or downscale) to fill the max_soft_tokens patch budget.
    side_mult = patch_size * pooling_kernel_size  # 48 px per pooled soft-token cell
    max_cells = max(1, int(max_soft_tokens))
    max_patches = max_cells * (pooling_kernel_size ** 2)
    target_px = max_patches * (patch_size ** 2)
    total_px = orig_h * orig_w
    factor = math.sqrt(float(target_px) / float(total_px))
    ideal_h = factor * orig_h
    ideal_w = factor * orig_w

    target_h = int(math.floor(ideal_h / side_mult)) * side_mult
    target_w = int(math.floor(ideal_w / side_mult)) * side_mult

    max_side_len = max_cells * side_mult
    if target_h == 0 and target_w == 0:
        target_h = side_mult
        target_w = side_mult
    elif target_h == 0:
        target_h = side_mult
        target_w = max(side_mult, min(int(math.floor(orig_w / orig_h)) * side_mult, max_side_len))
    elif target_w == 0:
        target_w = side_mult
        target_h = max(side_mult, min(int(math.floor(orig_h / orig_w)) * side_mult, max_side_len))

    grid_h = target_h // patch_size
    grid_w = target_w // patch_size
    ch = grid_h // pooling_kernel_size
    cw = grid_w // pooling_kernel_size
    return target_h, target_w, grid_h, grid_w, ch * cw


def _decode_png_stdlib(data: bytes) -> Tuple[int, int, bytes]:
    """Minimal pure-stdlib PNG (8-bit RGB/RGBA/Grayscale) decoder fallback when PIL is absent."""
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise MultimodalError("Unsupported image format (install Pillow for JPEG/WebP support)", code="invalid_image_data")
    pos = 8
    width = height = 0
    bit_depth = color_type = 0
    idat_parts: List[bytes] = []
    while pos + 8 <= len(data):
        length, ctype = struct.unpack(">I4s", data[pos : pos + 8])
        chunk_data = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, comp, flt, interlace = struct.unpack(">IIBBBBB", chunk_data)
            if bit_depth != 8 or comp != 0 or flt != 0 or interlace != 0:
                raise MultimodalError("Unsupported PNG encoding in stdlib fallback", code="invalid_image_data")
        elif ctype == b"IDAT":
            idat_parts.append(chunk_data)
        elif ctype == b"IEND":
            break
    if width <= 0 or height <= 0 or not idat_parts:
        raise MultimodalError("Malformed PNG image", code="invalid_image_data")
    bpp = {0: 1, 2: 3, 6: 4}.get(color_type)
    if bpp is None:
        raise MultimodalError(f"Unsupported PNG color type {color_type} in stdlib fallback", code="invalid_image_data")
    raw = zlib.decompress(b"".join(idat_parts))
    stride = width * bpp
    recon = bytearray(height * stride)
    src_off = 0
    for y in range(height):
        ftype = raw[src_off]
        src_off += 1
        row_start = y * stride
        prev_start = (y - 1) * stride
        for x in range(stride):
            val = raw[src_off + x]
            a = recon[row_start + x - bpp] if x >= bpp else 0
            b = recon[prev_start + x] if y > 0 else 0
            c = recon[prev_start + x - bpp] if (y > 0 and x >= bpp) else 0
            if ftype == 0:
                r = val
            elif ftype == 1:
                r = (val + a) & 0xFF
            elif ftype == 2:
                r = (val + b) & 0xFF
            elif ftype == 3:
                r = (val + ((a + b) >> 1)) & 0xFF
            elif ftype == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                r = (val + pr) & 0xFF
            else:
                raise MultimodalError(f"Invalid PNG filter {ftype}", code="invalid_image_data")
            recon[row_start + x] = r
        src_off += stride
    if bpp == 3:
        return width, height, bytes(recon)
    rgb = bytearray(width * height * 3)
    if bpp == 4:
        for i in range(width * height):
            rgb[3 * i : 3 * i + 3] = recon[4 * i : 4 * i + 3]
    else:
        for i in range(width * height):
            v = recon[i]
            rgb[3 * i] = v
            rgb[3 * i + 1] = v
            rgb[3 * i + 2] = v
    return width, height, bytes(rgb)


def _bicubic_axis_weights(src_len: int, dst_len: int):
    """Build dense [dst_len, src_len] antialiased Keys bicubic (a=-0.5) weight matrix.

    Matches PIL Image.Resampling.BICUBIC / HF Gemma4ImageProcessor resample=3:
    support = 2.0 * max(1.0, src_len / dst_len) prevents downscale aliasing on thin strokes.
    """
    scale = src_len / float(dst_len)
    filterscale = max(1.0, scale)
    support = 2.0 * filterscale
    centers = (_np.arange(dst_len, dtype=_np.float64) + 0.5) * scale  # [dst_len]
    coords = _np.arange(src_len, dtype=_np.float64) + 0.5              # [src_len]
    dist = _np.abs(coords[None, :] - centers[:, None]) / filterscale   # [dst_len, src_len]
    w = _np.zeros_like(dist)
    m1 = dist < 1.0
    x1 = dist[m1]
    w[m1] = ((1.5 * x1 - 2.5) * x1) * x1 + 1.0
    m2 = (dist >= 1.0) & (dist < 2.0)
    x2 = dist[m2]
    w[m2] = ((-0.5 * x2 + 2.5) * x2 - 4.0) * x2 + 2.0
    row_sums = w.sum(axis=1, keepdims=True)
    # Guard against degenerate zero-sum rows (e.g. tiny src)
    zero_rows = (row_sums[:, 0] == 0.0)
    if _np.any(zero_rows):
        nearest = _np.clip(_np.floor(centers[zero_rows]).astype(_np.int64), 0, src_len - 1)
        w[zero_rows, nearest] = 1.0
        row_sums = w.sum(axis=1, keepdims=True)
    return (w / row_sums).astype(_np.float32)


def _resize_rgb_numpy_bicubic(rgb: bytes, src_w: int, src_h: int, dst_w: int, dst_h: int) -> bytes:
    """Separable antialiased Keys bicubic RGB resize using NumPy (PIL-free fallback)."""
    if src_w == dst_w and src_h == dst_h:
        return rgb
    arr = _np.frombuffer(rgb, dtype=_np.uint8).reshape(src_h, src_w, 3).astype(_np.float32)
    if src_w != dst_w:
        wx = _bicubic_axis_weights(src_w, dst_w)  # [dst_w, src_w]
        arr = _np.einsum("hwc,dw->hdc", arr, wx, optimize=True)
    if src_h != dst_h:
        wy = _bicubic_axis_weights(src_h, dst_h)  # [dst_h, src_h]
        arr = _np.einsum("hwc,dh->dwc", arr, wy, optimize=True)
    out = _np.clip(_np.rint(arr), 0.0, 255.0).astype(_np.uint8)
    return _np.ascontiguousarray(out).tobytes()


def _resize_rgb_stdlib(rgb: bytes, src_w: int, src_h: int, dst_w: int, dst_h: int) -> bytes:
    """Pure-stdlib bilinear RGB resize fallback when PIL is unavailable."""
    if src_w == dst_w and src_h == dst_h:
        return rgb
    out = bytearray(dst_w * dst_h * 3)
    scale_x = src_w / float(dst_w)
    scale_y = src_h / float(dst_h)
    for y in range(dst_h):
        sy = min(src_h - 1.0, max(0.0, (y + 0.5) * scale_y - 0.5))
        y0 = int(sy)
        y1 = min(src_h - 1, y0 + 1)
        fy = sy - y0
        for x in range(dst_w):
            sx = min(src_w - 1.0, max(0.0, (x + 0.5) * scale_x - 0.5))
            x0 = int(sx)
            x1 = min(src_w - 1, x0 + 1)
            fx = sx - x0
            i00 = (y0 * src_w + x0) * 3
            i01 = (y0 * src_w + x1) * 3
            i10 = (y1 * src_w + x0) * 3
            i11 = (y1 * src_w + x1) * 3
            dst_i = (y * dst_w + x) * 3
            for c in range(3):
                top = rgb[i00 + c] * (1.0 - fx) + rgb[i01 + c] * fx
                bot = rgb[i10 + c] * (1.0 - fx) + rgb[i11 + c] * fx
                out[dst_i + c] = int(round(top * (1.0 - fy) + bot * fy))
    return bytes(out)


def preprocess_gemma4_image(
    image_bytes: bytes,
    *,
    patch_size: int = GEMMA4_PATCH_SIZE,
    pooling_kernel_size: int = GEMMA4_POOLING_KERNEL,
    max_soft_tokens: int = GEMMA4_MAX_SOFT_TOKENS,
) -> ProcessedImage:
    """Preprocess an image for Gemma 4 vision encoder:
    RGB -> bicubic resize -> rescale 1/255 (no mean/std norm) -> patchify [N_p, 768] + 2D coords.
    """
    if not image_bytes:
        raise MultimodalError("Image bytes cannot be empty", code="invalid_image_data")

    if _PILImage is not None:
        try:
            with _PILImage.open(io.BytesIO(image_bytes)) as img:
                rgb_img = img.convert("RGB")
                orig_w, orig_h = rgb_img.size
                target_h, target_w, grid_h, grid_w, n_soft = compute_gemma4_grid(
                    orig_h,
                    orig_w,
                    patch_size=patch_size,
                    pooling_kernel_size=pooling_kernel_size,
                    max_soft_tokens=max_soft_tokens,
                )
                resample = getattr(getattr(_PILImage, "Resampling", _PILImage), "BICUBIC")
                if (orig_w, orig_h) != (target_w, target_h):
                    rgb_img = rgb_img.resize((target_w, target_h), resample=resample)
                rgb_bytes = rgb_img.tobytes()
        except MultimodalError:
            raise
        except Exception as exc:
            raise MultimodalError(f"Failed to decode image: {exc}", code="invalid_image_data") from exc
    else:
        orig_w, orig_h, raw_rgb = _decode_png_stdlib(image_bytes)
        target_h, target_w, grid_h, grid_w, n_soft = compute_gemma4_grid(
            orig_h,
            orig_w,
            patch_size=patch_size,
            pooling_kernel_size=pooling_kernel_size,
            max_soft_tokens=max_soft_tokens,
        )
        if _np is not None:
            rgb_bytes = _resize_rgb_numpy_bicubic(raw_rgb, orig_w, orig_h, target_w, target_h)
        else:
            rgb_bytes = _resize_rgb_stdlib(raw_rgb, orig_w, orig_h, target_w, target_h)

    n_patches = grid_h * grid_w
    patch_dim = patch_size * patch_size * 3

    if _np is not None:
        arr = _np.frombuffer(rgb_bytes, dtype=_np.uint8).reshape(target_h, target_w, 3)
        arr_f32 = arr.astype(_np.float32) * _np.float32(1.0 / 255.0)
        patches = (
            arr_f32.reshape(grid_h, patch_size, grid_w, patch_size, 3)
            .transpose(0, 2, 1, 3, 4)
            .reshape(n_patches, patch_dim)
        )
        patches_bytes = _np.ascontiguousarray(patches, dtype="<f4").tobytes()
        rows = _np.repeat(_np.arange(grid_h, dtype="<i4"), grid_w)
        cols = _np.tile(_np.arange(grid_w, dtype="<i4"), grid_h)
        coords = _np.stack([rows, cols], axis=1)
        coords_bytes = _np.ascontiguousarray(coords, dtype="<i4").tobytes()
    else:
        inv255 = 1.0 / 255.0
        patch_floats = array.array("f")
        coord_ints = array.array("i")
        row_stride = target_w * 3
        p_stride = patch_size * 3
        for r in range(grid_h):
            y0 = r * patch_size
            for c in range(grid_w):
                coord_ints.append(r)
                coord_ints.append(c)
                x0 = c * p_stride
                for py in range(patch_size):
                    off = (y0 + py) * row_stride + x0
                    for px in range(p_stride):
                        patch_floats.append(rgb_bytes[off + px] * inv255)
        if struct.pack("=I", 1) != struct.pack("<I", 1):  # pragma: no cover
            patch_floats.byteswap()
            coord_ints.byteswap()
        patches_bytes = patch_floats.tobytes()
        coords_bytes = coord_ints.tobytes()

    return ProcessedImage(
        patches_f32=patches_bytes,
        coords_i32=coords_bytes,
        grid_h=grid_h,
        grid_w=grid_w,
        n_patches=n_patches,
        n_soft_tokens=n_soft,
    )


# ---------------------------------------------------------------------------
# ZKVI POSIX Shared Memory Serialization (/dev/shm/zako_vis_<rid>)
# ---------------------------------------------------------------------------


def write_vision_shm(
    processed_images: Sequence[ProcessedImage],
    *,
    request_id: Optional[str] = None,
    shm_dir: str = SHM_DIR,
    patch_dim: int = GEMMA4_PATCH_DIM,
) -> VisionShmHandle:
    """Serialize preprocessed Gemma 4 image patches into `/dev/shm/zako_vis_<rid>`."""
    if not processed_images:
        raise MultimodalError("No images to serialize to vision SHM", code="invalid_image_data")

    rid = re.sub(r"[^A-Za-z0-9_-]", "", str(request_id or "")) or uuid.uuid4().hex[:16]
    shm_name = f"{SHM_PREFIX}{rid}"
    shm_path = os.path.join(shm_dir, shm_name)

    n_images = len(processed_images)
    total_patches = sum(img.n_patches for img in processed_images)
    soft_counts = tuple(img.n_soft_tokens for img in processed_images)

    header = ZKVI_HEADER_STRUCT.pack(
        ZKVI_MAGIC,
        ZKVI_VERSION,
        n_images,
        total_patches,
        int(patch_dim),
        0,
    )
    grid_table = b"".join(
        ZKVI_IMAGE_ENTRY_STRUCT.pack(img.grid_h, img.grid_w, img.n_patches, img.n_soft_tokens)
        for img in processed_images
    )

    fd = os.open(shm_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    total_bytes = 0
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(header)
            total_bytes += len(header)
            f.write(grid_table)
            total_bytes += len(grid_table)
            for img in processed_images:
                f.write(img.coords_i32)
                total_bytes += len(img.coords_i32)
            for img in processed_images:
                f.write(img.patches_f32)
                total_bytes += len(img.patches_f32)
    except Exception:
        try:
            os.unlink(shm_path)
        except OSError:
            pass
        raise

    return VisionShmHandle(
        shm_name=shm_name,
        shm_path=shm_path,
        n_images=n_images,
        total_patches=total_patches,
        soft_token_counts=soft_counts,
        byte_size=total_bytes,
    )


def read_vision_shm(path_or_name: str, *, shm_dir: str = SHM_DIR) -> Dict[str, Any]:
    """Read and validate a `ZKVI` binary SHM file (used by tests and diagnostics)."""
    path = path_or_name if os.path.isabs(path_or_name) else os.path.join(shm_dir, path_or_name)
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) < ZKVI_HEADER_STRUCT.size:
        raise ValueError("ZKVI payload truncated before header")
    magic, version, n_images, total_patches, patch_dim, flags = ZKVI_HEADER_STRUCT.unpack_from(raw, 0)
    if magic != ZKVI_MAGIC:
        raise ValueError(f"Invalid ZKVI magic: {magic!r}")
    if version != ZKVI_VERSION:
        raise ValueError(f"Unsupported ZKVI version: {version}")

    offset = ZKVI_HEADER_STRUCT.size
    grids: List[Dict[str, int]] = []
    for _ in range(n_images):
        gh, gw, npatches, nsoft = ZKVI_IMAGE_ENTRY_STRUCT.unpack_from(raw, offset)
        offset += ZKVI_IMAGE_ENTRY_STRUCT.size
        grids.append({
            "grid_h": gh,
            "grid_w": gw,
            "n_patches": npatches,
            "n_soft_tokens": nsoft,
        })

    coords_nbytes = total_patches * 2 * 4
    patches_nbytes = total_patches * patch_dim * 4
    expected_total = offset + coords_nbytes + patches_nbytes
    if len(raw) != expected_total:
        raise ValueError(f"ZKVI byte size mismatch: got {len(raw)}, expected {expected_total}")

    coords_raw = raw[offset : offset + coords_nbytes]
    patches_raw = raw[offset + coords_nbytes : offset + coords_nbytes + patches_nbytes]
    return {
        "magic": magic,
        "version": version,
        "n_images": n_images,
        "total_patches": total_patches,
        "patch_dim": patch_dim,
        "flags": flags,
        "grids": grids,
        "coords_i32": coords_raw,
        "patches_f32": patches_raw,
    }


# ---------------------------------------------------------------------------
# Gemma 4 Image Token Expansion & Context Budget Accounting
# ---------------------------------------------------------------------------


def expand_image_tokens(
    token_ids: Sequence[int],
    soft_token_counts: Sequence[int],
    *,
    placeholder_token_id: Optional[int] = None,
    boi_token_id: int = GEMMA4_BOI_TOKEN_ID,
    soft_token_id: int = GEMMA4_IMAGE_SOFT_TOKEN_ID,
    eoi_token_id: int = GEMMA4_EOI_TOKEN_ID,
    max_soft_tokens: int = GEMMA4_MAX_SUPPORTED_SOFT_TOKENS,
) -> List[int]:
    """Expand each `<|image|>` placeholder token into `[255999, 258880 * N_soft, 258882]`."""
    if not soft_token_counts:
        return list(token_ids)

    if placeholder_token_id is None:
        placeholder_token_id = int(soft_token_id) if int(soft_token_id) in token_ids else int(boi_token_id)

    for idx, n_soft in enumerate(soft_token_counts):
        if n_soft < 1 or n_soft > max_soft_tokens:
            raise MultimodalError(
                f"Image {idx} soft token count {n_soft} out of bounds [1, {max_soft_tokens}]",
                code="invalid_image_tokens",
            )

    expanded: List[int] = []
    img_idx = 0
    n_imgs = len(soft_token_counts)
    for tid in token_ids:
        if tid == placeholder_token_id and img_idx < n_imgs:
            n_soft = int(soft_token_counts[img_idx])
            expanded.append(int(boi_token_id))
            expanded.extend([int(soft_token_id)] * n_soft)
            expanded.append(int(eoi_token_id))
            img_idx += 1
        else:
            expanded.append(int(tid))

    # If tokenizer split `<|image|>` into subwords instead of a single placeholder token,
    # ensure all remaining images are still accounted for at the start of the sequence.
    while img_idx < n_imgs:
        n_soft = int(soft_token_counts[img_idx])
        prefix = [int(boi_token_id)] + [int(soft_token_id)] * n_soft + [int(eoi_token_id)]
        expanded = prefix + expanded
        img_idx += 1

    return expanded


def estimate_vision_token_budget(soft_token_counts: Sequence[int]) -> int:
    """Return total prompt tokens consumed by images (`N_soft + 2` per image for BOI/EOI)."""
    return sum(int(n) + 2 for n in soft_token_counts)


# ---------------------------------------------------------------------------
# Gemma 4 Unified Audio Preprocessing, ZKAU SHM & Token Expansion
# ---------------------------------------------------------------------------


def inspect_g4vis_supports_audio(path: Optional[str]) -> bool:
    """Return True iff `path` is a `.g4vis` UCFG file containing the unified audio projection."""
    if not path or not isinstance(path, str):
        return False
    try:
        with open(path, "rb") as f:
            hdr = f.read(_G4VIS_HEADER_STRUCT.size)
            if len(hdr) < _G4VIS_HEADER_STRUCT.size:
                return False
            magic, _version, n_tensors, _data_off, _res = _G4VIS_HEADER_STRUCT.unpack(hdr)
            if magic != _G4VIS_MAGIC_U64:
                return False
            meta_off = _G4VIS_HEADER_STRUCT.size + int(n_tensors) * _G4VIS_ENTRY_SIZE
            f.seek(meta_off)
            meta_raw = f.read(_G4VIS_UNIFIED_META_STRUCT.size)
            if len(meta_raw) < _G4VIS_UNIFIED_META_STRUCT.size:
                return False
            fields = _G4VIS_UNIFIED_META_STRUCT.unpack(meta_raw)
            return fields[0] == b"UCFG" and int(fields[8]) != 0
    except OSError:
        return False


def unlink_audio_shm(shm_name: str, *, shm_dir: str = SHM_DIR) -> bool:
    """Safely unlink `/dev/shm/zako_aud_<rid>` if present."""
    clean = str(shm_name or "").strip()
    if not _SAFE_AUDIO_SHM_NAME_RE.match(clean):
        return False
    path = os.path.join(shm_dir, clean)
    try:
        os.unlink(path)
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return False


MAX_AUDIO_BYTES: int = 25 * 1024 * 1024


def find_ffmpeg_bin() -> Optional[str]:
    """Resolve executable `ffmpeg` via `ZAKO_FFMPEG_BIN`, `PATH`, or standard system/conda dirs."""
    env_bin = (os.environ.get("ZAKO_FFMPEG_BIN") or "").strip()
    if env_bin:
        resolved = shutil.which(env_bin) or (env_bin if os.path.isfile(env_bin) and os.access(env_bin, os.X_OK) else None)
        if resolved:
            return resolved
    found = shutil.which("ffmpeg")
    if found:
        return found
    for static_path in ("/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/opt/homebrew/bin/ffmpeg"):
        if os.path.isfile(static_path) and os.access(static_path, os.X_OK):
            return static_path
    for pattern in ("/opt/miniforge/envs/*/bin/ffmpeg", "/opt/conda/envs/*/bin/ffmpeg"):
        for candidate in sorted(glob.glob(pattern)):
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
    return None


def _needs_seekable_audio_input(data: bytes) -> bool:
    if len(data) >= 8 and data[4:8] == b"ftyp":
        return True  # MP4 / M4A / 3GP / MOV / ALAC-in-M4A
    if len(data) >= 4 and data[:4] in (b"caff", b"FORM", b"MAC ", b"wvpk", b"\x30\x26\xb2\x75"):
        return True  # CAF, AIFF, APE, WavPack, ASF/WMA
    return False


def _run_ffmpeg_decode(
    ffmpeg_bin: str,
    audio_bytes: bytes,
    target_sr: int,
    max_duration_sec: Optional[float],
    *,
    use_shm_file: bool,
) -> bytes:
    env = dict(os.environ)
    if os.path.isdir(SHM_DIR):
        env["TMPDIR"] = SHM_DIR

    dur_args: List[str] = ["-t", f"{max_duration_sec:.3f}"] if max_duration_sec is not None else []
    if not use_shm_file:
        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "2",
            "-i",
            "pipe:0",
            "-vn",
            "-sn",
            "-dn",
            "-ac",
            "1",
            "-ar",
            str(int(target_sr)),
            *dur_args,
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "pipe:1",
        ]
        res = subprocess.run(cmd, input=audio_bytes, capture_output=True, env=env, timeout=60, check=False)
        if res.returncode != 0 or len(res.stdout) < 4:
            err = (res.stderr or b"").decode("utf-8", errors="replace").strip()
            raise RuntimeError(err or f"ffmpeg pipe decode failed (rc={res.returncode})")
        return res.stdout

    tmp_dir = SHM_DIR if os.path.isdir(SHM_DIR) else "/tmp"
    tmp_path = os.path.join(tmp_dir, f"zako_ff_{os.getpid()}_{uuid.uuid4().hex[:12]}.bin")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(audio_bytes)
        cmd = [
            ffmpeg_bin,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "2",
            "-i",
            tmp_path,
            "-vn",
            "-sn",
            "-dn",
            "-ac",
            "1",
            "-ar",
            str(int(target_sr)),
            *dur_args,
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "pipe:1",
        ]
        res = subprocess.run(cmd, capture_output=True, env=env, timeout=60, check=False)
        if res.returncode != 0 or len(res.stdout) < 4:
            err = (res.stderr or b"").decode("utf-8", errors="replace").strip()
            raise RuntimeError(err or f"ffmpeg file decode failed (rc={res.returncode})")
        return res.stdout
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _transcode_audio_ffmpeg(
    audio_bytes: bytes,
    *,
    target_sr: int,
    max_duration_sec: Optional[float] = None,
) -> bytes:
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise MultimodalError(
            f"Audio payload exceeds {MAX_AUDIO_BYTES // (1024 * 1024)} MiB limit",
            code="invalid_audio_data",
        )
    ffmpeg_bin = find_ffmpeg_bin()
    if not ffmpeg_bin:
        raise MultimodalError(
            "Non-WAV audio requires ffmpeg (install ffmpeg or set ZAKO_FFMPEG_BIN)",
            code="invalid_audio_data",
        )
    try:
        if _needs_seekable_audio_input(audio_bytes):
            return _run_ffmpeg_decode(ffmpeg_bin, audio_bytes, target_sr, max_duration_sec, use_shm_file=True)
        try:
            return _run_ffmpeg_decode(ffmpeg_bin, audio_bytes, target_sr, max_duration_sec, use_shm_file=False)
        except Exception:
            return _run_ffmpeg_decode(ffmpeg_bin, audio_bytes, target_sr, max_duration_sec, use_shm_file=True)
    except MultimodalError:
        raise
    except Exception as exc:
        raise MultimodalError(f"Audio decode failed: {exc}", code="invalid_audio_data") from exc


def _finalize_f32le_mono(
    raw_f32le: bytes,
    *,
    target_sr: int,
    frame_dim: int,
    max_tokens: int,
) -> ProcessedAudio:
    usable = (len(raw_f32le) // 4) * 4
    if usable < 4:
        raise MultimodalError("Decoded audio clip contains zero samples", code="invalid_audio_data")
    raw_f32le = raw_f32le[:usable]
    max_samples = int(max_tokens) * int(frame_dim)

    if _np is not None:
        samples = _np.frombuffer(raw_f32le, dtype="<f4").copy()
        samples = _np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
        samples = _np.clip(samples, -1.0, 1.0)
        if samples.size > max_samples:
            samples = samples[:max_samples]
        n_samples = int(samples.size)
        n_tokens = max(1, (n_samples + frame_dim - 1) // frame_dim)
        padded_len = n_tokens * frame_dim
        if padded_len > n_samples:
            padded = _np.zeros(padded_len, dtype="<f4")
            padded[:n_samples] = samples
        else:
            padded = _np.ascontiguousarray(samples, dtype="<f4")
        frames_bytes = padded.tobytes()
    else:
        count = usable // 4
        vals = list(struct.unpack(f"<{count}f", raw_f32le))
        if len(vals) > max_samples:
            vals = vals[:max_samples]
        n_samples = len(vals)
        n_tokens = max(1, (n_samples + frame_dim - 1) // frame_dim)
        padded_len = n_tokens * frame_dim
        arr = array.array("f", (0.0 if math.isnan(x) else max(-1.0, min(1.0, x)) for x in vals))
        if padded_len > n_samples:
            arr.extend([0.0] * (padded_len - n_samples))
        if struct.pack("=I", 1) != struct.pack("<I", 1):  # pragma: no cover
            arr.byteswap()
        frames_bytes = arr.tobytes()

    return ProcessedAudio(
        frames_f32=frames_bytes,
        n_tokens=n_tokens,
        frame_dim=int(frame_dim),
        sample_rate=int(target_sr),
        n_samples=n_samples,
    )


def preprocess_gemma4_audio_wav(
    wav_bytes: bytes,
    *,
    target_sr: int = GEMMA4_AUDIO_SAMPLE_RATE,
    frame_dim: int = GEMMA4_AUDIO_FRAME_DIM,
    max_tokens: int = GEMMA4_MAX_AUDIO_TOKENS,
) -> ProcessedAudio:
    """Decode PCM WAV natively or transcode any audio container/codec via `ffmpeg` to 16 kHz mono
    float32 in `[-1.0, 1.0]`, right-padded to `frame_dim`, capped `<= max_tokens`.
    """
    if not wav_bytes or not isinstance(wav_bytes, (bytes, bytearray, memoryview)):
        raise MultimodalError("Empty audio bytes", code="invalid_audio_data")
    raw_bytes = bytes(wav_bytes)

    native_wav_ok = False
    n_channels = sampwidth = framerate = n_frames = 0
    comptype = ""
    raw_pcm = b""
    if len(raw_bytes) >= 44 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                framerate = wf.getframerate()
                n_frames = wf.getnframes()
                comptype = wf.getcomptype()
                raw_pcm = wf.readframes(n_frames)
            if comptype == "NONE" and n_channels >= 1 and framerate > 0 and sampwidth in (1, 2, 3, 4) and n_frames > 0 and raw_pcm:
                native_wav_ok = True
        except (wave.Error, EOFError, struct.error):
            native_wav_ok = False

    if not native_wav_ok:
        max_dur = (float(int(max_tokens) * int(frame_dim)) / float(max(1, int(target_sr)))) + 0.5
        f32le = _transcode_audio_ffmpeg(raw_bytes, target_sr=int(target_sr), max_duration_sec=max_dur)
        return _finalize_f32le_mono(f32le, target_sr=int(target_sr), frame_dim=int(frame_dim), max_tokens=int(max_tokens))

    frame_stride = n_channels * sampwidth
    actual_frames = len(raw_pcm) // frame_stride
    if actual_frames <= 0:
        raise MultimodalError("WAV audio clip truncated before first frame", code="invalid_audio_data")
    raw_pcm = raw_pcm[: actual_frames * frame_stride]

    if _np is not None:
        if sampwidth == 1:
            samples = (_np.frombuffer(raw_pcm, dtype=_np.uint8).astype(_np.float32) - 128.0) / 128.0
        elif sampwidth == 2:
            samples = _np.frombuffer(raw_pcm, dtype="<i2").astype(_np.float32) / 32768.0
        elif sampwidth == 3:
            b = _np.frombuffer(raw_pcm, dtype=_np.uint8).reshape(-1, 3)
            v = (
                b[:, 0].astype(_np.int32)
                | (b[:, 1].astype(_np.int32) << 8)
                | (b[:, 2].astype(_np.int32) << 16)
            )
            v = _np.where(v >= 0x800000, v - 0x1000000, v)
            samples = v.astype(_np.float32) / 8388608.0
        else:
            samples = _np.frombuffer(raw_pcm, dtype="<i4").astype(_np.float32) / 2147483648.0

        if n_channels > 1:
            samples = samples.reshape(actual_frames, n_channels).mean(axis=1, dtype=_np.float32)

        if framerate != target_sr and samples.size > 1:
            out_len = max(1, int(round(samples.size * float(target_sr) / float(framerate))))
            x_old = _np.linspace(0.0, float(samples.size - 1), num=samples.size, dtype=_np.float64)
            x_new = _np.linspace(0.0, float(samples.size - 1), num=out_len, dtype=_np.float64)
            samples = _np.interp(x_new, x_old, samples.astype(_np.float64)).astype(_np.float32)

        samples = _np.clip(samples, -1.0, 1.0)
        max_samples = int(max_tokens) * int(frame_dim)
        if samples.size > max_samples:
            samples = samples[:max_samples]
        n_samples = int(samples.size)
        n_tokens = max(1, (n_samples + frame_dim - 1) // frame_dim)
        padded_len = n_tokens * frame_dim
        if padded_len > n_samples:
            padded = _np.zeros(padded_len, dtype="<f4")
            padded[:n_samples] = samples
        else:
            padded = _np.ascontiguousarray(samples, dtype="<f4")
        frames_bytes = padded.tobytes()
    else:
        mono: List[float] = []
        for fi in range(actual_frames):
            base = fi * frame_stride
            acc = 0.0
            for ch in range(n_channels):
                off = base + ch * sampwidth
                if sampwidth == 1:
                    val = (raw_pcm[off] - 128.0) / 128.0
                elif sampwidth == 2:
                    val = struct.unpack_from("<h", raw_pcm, off)[0] / 32768.0
                elif sampwidth == 3:
                    v = raw_pcm[off] | (raw_pcm[off + 1] << 8) | (raw_pcm[off + 2] << 16)
                    if v >= 0x800000:
                        v -= 0x1000000
                    val = v / 8388608.0
                else:
                    val = struct.unpack_from("<i", raw_pcm, off)[0] / 2147483648.0
                acc += val
            mono.append(acc / float(n_channels))

        if framerate != target_sr and len(mono) > 1:
            in_len = len(mono)
            out_len = max(1, int(round(in_len * float(target_sr) / float(framerate))))
            resampled: List[float] = []
            scale = float(in_len - 1) / float(max(1, out_len - 1)) if out_len > 1 else 0.0
            for i in range(out_len):
                pos = i * scale
                lo = int(pos)
                hi = min(in_len - 1, lo + 1)
                frac = pos - lo
                resampled.append(mono[lo] * (1.0 - frac) + mono[hi] * frac)
            mono = resampled

        max_samples = int(max_tokens) * int(frame_dim)
        if len(mono) > max_samples:
            mono = mono[:max_samples]
        n_samples = len(mono)
        n_tokens = max(1, (n_samples + frame_dim - 1) // frame_dim)
        padded_len = n_tokens * frame_dim
        arr = array.array("f", (max(-1.0, min(1.0, x)) for x in mono))
        if padded_len > n_samples:
            arr.extend([0.0] * (padded_len - n_samples))
        if struct.pack("=I", 1) != struct.pack("<I", 1):  # pragma: no cover
            arr.byteswap()
        frames_bytes = arr.tobytes()

    return ProcessedAudio(
        frames_f32=frames_bytes,
        n_tokens=n_tokens,
        frame_dim=int(frame_dim),
        sample_rate=int(target_sr),
        n_samples=n_samples,
    )


preprocess_gemma4_audio = preprocess_gemma4_audio_wav


def write_audio_shm(
    processed_clips: Sequence[ProcessedAudio],
    *,
    request_id: Optional[str] = None,
    shm_dir: str = SHM_DIR,
    frame_dim: int = GEMMA4_AUDIO_FRAME_DIM,
) -> AudioShmHandle:
    """Serialize preprocessed Gemma 4 unified audio frames into `/dev/shm/zako_aud_<rid>`."""
    if not processed_clips:
        raise MultimodalError("No audio clips to serialize to audio SHM", code="invalid_audio_data")

    rid = re.sub(r"[^A-Za-z0-9_-]", "", str(request_id or "")) or uuid.uuid4().hex[:16]
    shm_name = f"{AUDIO_SHM_PREFIX}{rid}"
    shm_path = os.path.join(shm_dir, shm_name)

    n_clips = len(processed_clips)
    total_tokens = sum(int(c.n_tokens) for c in processed_clips)
    token_counts = tuple(int(c.n_tokens) for c in processed_clips)

    header = ZKAU_HEADER_STRUCT.pack(
        ZKAU_MAGIC,
        ZKAU_VERSION,
        n_clips,
        total_tokens,
        int(frame_dim),
        0,
    )

    fd = os.open(shm_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    total_bytes = 0
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(header)
            total_bytes += len(header)
            for clip in processed_clips:
                f.write(clip.frames_f32)
                total_bytes += len(clip.frames_f32)
    except Exception:
        try:
            os.unlink(shm_path)
        except OSError:
            pass
        raise

    return AudioShmHandle(
        shm_name=shm_name,
        shm_path=shm_path,
        n_clips=n_clips,
        total_tokens=total_tokens,
        token_counts=token_counts,
        byte_size=total_bytes,
    )


def read_audio_shm(path_or_name: str, *, shm_dir: str = SHM_DIR) -> Dict[str, Any]:
    """Read and validate a `ZKAU` binary SHM file (used by tests and diagnostics)."""
    path = path_or_name if os.path.isabs(path_or_name) else os.path.join(shm_dir, path_or_name)
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) < ZKAU_HEADER_STRUCT.size:
        raise ValueError("ZKAU payload truncated before header")
    magic, version, num_clips, total_tokens, frame_dim, flags = ZKAU_HEADER_STRUCT.unpack_from(raw, 0)
    if magic != ZKAU_MAGIC:
        raise ValueError(f"Invalid ZKAU magic: {magic!r}")
    if version != ZKAU_VERSION:
        raise ValueError(f"Unsupported ZKAU version: {version}")
    expected_total = ZKAU_HEADER_STRUCT.size + int(total_tokens) * int(frame_dim) * 4
    if len(raw) != expected_total:
        raise ValueError(f"ZKAU byte size mismatch: got {len(raw)}, expected {expected_total}")
    return {
        "magic": magic,
        "version": version,
        "num_clips": num_clips,
        "total_tokens": total_tokens,
        "frame_dim": frame_dim,
        "flags": flags,
        "frames_f32": raw[ZKAU_HEADER_STRUCT.size :],
    }


def expand_audio_tokens(
    token_ids: Sequence[int],
    audio_token_counts: Sequence[int],
    *,
    placeholder_token_id: Optional[int] = None,
    boa_token_id: int = GEMMA4_BOA_TOKEN_ID,
    soft_token_id: int = GEMMA4_AUDIO_SOFT_TOKEN_ID,
    eoa_token_id: int = GEMMA4_EOA_TOKEN_ID,
    max_audio_tokens: int = GEMMA4_MAX_AUDIO_TOKENS,
) -> List[int]:
    """Expand each `<|audio|>` placeholder token into `[256000, 258881 * T, 258883]`."""
    if not audio_token_counts:
        return list(token_ids)

    if placeholder_token_id is None:
        placeholder_token_id = int(soft_token_id) if int(soft_token_id) in token_ids else int(boa_token_id)

    for idx, n_tok in enumerate(audio_token_counts):
        if n_tok < 1 or n_tok > max_audio_tokens:
            raise MultimodalError(
                f"Audio {idx} token count {n_tok} out of bounds [1, {max_audio_tokens}]",
                code="invalid_audio_tokens",
            )

    expanded: List[int] = []
    aud_idx = 0
    n_clips = len(audio_token_counts)
    for tid in token_ids:
        if tid == placeholder_token_id and aud_idx < n_clips:
            n_tok = int(audio_token_counts[aud_idx])
            expanded.append(int(boa_token_id))
            expanded.extend([int(soft_token_id)] * n_tok)
            expanded.append(int(eoa_token_id))
            aud_idx += 1
        else:
            expanded.append(int(tid))

    while aud_idx < n_clips:
        n_tok = int(audio_token_counts[aud_idx])
        prefix = [int(boa_token_id)] + [int(soft_token_id)] * n_tok + [int(eoa_token_id)]
        expanded = prefix + expanded
        aud_idx += 1

    return expanded
