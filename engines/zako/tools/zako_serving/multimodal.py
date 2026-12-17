"""Multimodal payload parsing, Gemma 4 image preprocessing, ZKVI POSIX SHM, and token expansion."""
from __future__ import annotations

import array
import base64
import io
import math
import os
import re
import struct
import urllib.request
import uuid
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
GEMMA4_PATCH_DIM: int = GEMMA4_PATCH_SIZE * GEMMA4_PATCH_SIZE * 3  # 768

GEMMA4_BOI_TOKEN_ID: int = 255999
GEMMA4_IMAGE_SOFT_TOKEN_ID: int = 258880
GEMMA4_EOI_TOKEN_ID: int = 258882
IMAGE_PLACEHOLDER_STR: str = "<|image|>"

SHM_DIR: str = "/dev/shm"
SHM_PREFIX: str = "zako_vis_"
MAX_IMAGE_BYTES: int = 20 * 1024 * 1024
MAX_IMAGES_PER_REQUEST: int = 16
REMOTE_FETCH_TIMEOUT_S: float = 10.0

_DATA_URL_RE = re.compile(
    r"^data:(?P<mime>image/[a-zA-Z0-9.+-]+)(?:;[a-zA-Z0-9=.+-]+)*;base64,(?P<b64>.+)$",
    re.DOTALL,
)
_SAFE_SHM_NAME_RE = re.compile(r"^zako_vis_[A-Za-z0-9_-]{4,64}$")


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
    fmt = str(audio_obj.get("format") or "wav").strip().lower()
    if fmt.startswith("audio/"):
        fmt = fmt.split("/", 1)[1]
    if fmt == "mpeg":
        fmt = "mp3"
    try:
        data = base64.b64decode(re.sub(r"\s+", "", raw_b64), validate=True)
    except Exception as exc:
        raise MultimodalError(f"Invalid base64 audio payload: {exc}", code="invalid_audio") from exc
    if not data:
        raise MultimodalError("`input_audio.data` decoded to empty bytes", code="invalid_audio")
    mime = f"audio/{fmt}" if fmt else "audio/wav"
    return AudioPayload(data=data, audio_format=fmt or "wav", mime_type=mime)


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
                if transcribe_fn is not None:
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
    unit = patch_size * pooling_kernel_size  # 48 px per pooled soft-token cell
    max_cells = max(1, int(max_soft_tokens))

    # Scale original dimensions into cell units (each cell = 48x48 px)
    raw_ch = max(1.0, orig_h / float(unit))
    raw_cw = max(1.0, orig_w / float(unit))
    if raw_ch * raw_cw > float(max_cells):
        scale = math.sqrt(float(max_cells) / (raw_ch * raw_cw))
        raw_ch *= scale
        raw_cw *= scale

    ch = max(1, int(round(raw_ch)))
    cw = max(1, int(round(raw_cw)))

    # Enforce strict upper bound ch * cw <= max_cells
    while ch * cw > max_cells:
        if ch >= cw and ch > 1:
            ch -= 1
        elif cw > 1:
            cw -= 1
        else:
            break

    grid_h = ch * pooling_kernel_size
    grid_w = cw * pooling_kernel_size
    target_h = grid_h * patch_size
    target_w = grid_w * patch_size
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
    placeholder_token_id: int = GEMMA4_BOI_TOKEN_ID,
    boi_token_id: int = GEMMA4_BOI_TOKEN_ID,
    soft_token_id: int = GEMMA4_IMAGE_SOFT_TOKEN_ID,
    eoi_token_id: int = GEMMA4_EOI_TOKEN_ID,
    max_soft_tokens: int = GEMMA4_MAX_SOFT_TOKENS,
) -> List[int]:
    """Expand each `<|image|>` placeholder token into `[255999, 258880 * N_soft, 258882]`."""
    if not soft_token_counts:
        return list(token_ids)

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
