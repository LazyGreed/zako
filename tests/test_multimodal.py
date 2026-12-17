"""End-to-end unit & integration tests for Wave E1 Vision & Audio Upload."""
from __future__ import annotations

import base64
import math
import io
import json
import os
import struct
import sys
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

_SERVING_DIR = Path(__file__).resolve().parent.parent / "engines" / "zako" / "tools"
if str(_SERVING_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVING_DIR))

from zako_serving import (
    conversation,
    gateway_routes,
    http_adapter_routes,
    multimodal,
    native,
    protocol_translation as pt,
    service,
    stt,
)
from zako_serving.http_adapter_common import AdapterRuntime


def _make_png_bytes(width: int = 48, height: int = 48, rgb: Tuple[int, int, int] = (255, 128, 0)) -> bytes:
    import zlib

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes(rgb) * width
    raw = row * height
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw))
        + _chunk(b"IEND", b"")
    )


def _make_wav_bytes(sample_rate: int = 16000, n_frames: int = 1600) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


def _build_multipart(
    fields: Dict[str, str],
    file_field: str = "file",
    filename: str = "clip.wav",
    file_bytes: bytes = b"",
    file_ct: str = "audio/wav",
    boundary: str = "----ZakoTestBoundary7MA4YWxkTrZu0gW",
) -> Tuple[str, bytes]:
    parts: List[bytes] = []
    for k, v in fields.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
            f"{v}\r\n".encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
        f"Content-Type: {file_ct}\r\n\r\n".encode("utf-8")
        + file_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return f"multipart/form-data; boundary={boundary}", b"".join(parts)


# ---------------------------------------------------------------------------
# 1. Protocol Translation (Anthropic / Responses / Gemini)
# ---------------------------------------------------------------------------


def test_anthropic_multimodal_translation_preserves_image_and_text_only():
    b64_png = base64.b64encode(_make_png_bytes(16, 16)).decode("ascii")
    req = {
        "model": "gemma4",
        "max_tokens": 64,
        "messages": [
            {"role": "user", "content": "plain text"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": b64_png},
                    },
                    {
                        "type": "image",
                        "source": {"type": "url", "url": "https://example.com/a.png"},
                    },
                ],
            },
        ],
    }
    oai = pt.anthropic_to_openai_request(req)
    assert oai["messages"][0]["content"] == "plain text"
    blocks = oai["messages"][1]["content"]
    assert isinstance(blocks, list)
    assert blocks[0] == {"type": "text", "text": "describe"}
    assert blocks[1] == {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{b64_png}"},
    }
    assert blocks[2] == {
        "type": "image_url",
        "image_url": {"url": "https://example.com/a.png"},
    }


def test_responses_multimodal_translation():
    b64_wav = base64.b64encode(_make_wav_bytes()).decode("ascii")
    req = {
        "model": "gemma4",
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "check this"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                    {"type": "input_audio", "input_audio": {"data": b64_wav, "format": "wav"}},
                ],
            },
            {"role": "user", "content": [{"type": "input_text", "text": "text only"}]},
        ],
    }
    oai = pt.responses_to_openai_request(req)
    blocks = oai["messages"][0]["content"]
    assert isinstance(blocks, list)
    assert blocks[0] == {"type": "text", "text": "check this"}
    assert blocks[1] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    assert blocks[2] == {"type": "input_audio", "input_audio": {"data": b64_wav, "format": "wav"}}
    assert oai["messages"][1]["content"] == "text only"


def test_gemini_multimodal_translation():
    b64_png = base64.b64encode(_make_png_bytes(16, 16)).decode("ascii")
    b64_wav = base64.b64encode(_make_wav_bytes()).decode("ascii")
    req = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": "what is this?"},
                    {"inlineData": {"mimeType": "image/png", "data": b64_png}},
                    {"inline_data": {"mime_type": "audio/wav", "data": b64_wav}},
                ],
            },
            {"role": "user", "parts": [{"text": "plain"}]},
        ]
    }
    oai = pt.gemini_to_openai_request(req, model="gemma4")
    blocks = oai["messages"][0]["content"]
    assert isinstance(blocks, list)
    assert blocks[0] == {"type": "text", "text": "what is this?"}
    assert blocks[1] == {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{b64_png}"},
    }
    assert blocks[2] == {
        "type": "input_audio",
        "input_audio": {"data": b64_wav, "format": "wav"},
    }
    assert oai["messages"][1]["content"] == "plain"


# ---------------------------------------------------------------------------
# 2. Gemma 4 Patchification, ZKVI SHM Round-Trip & Token Expansion
# ---------------------------------------------------------------------------


def test_gemma4_grid_and_patchification_and_shm_roundtrip():
    png_bytes = _make_png_bytes(192, 96, rgb=(255, 0, 128))
    _th, _tw, h_p, w_p, n_soft = multimodal.compute_gemma4_grid(192, 96)
    assert h_p % multimodal.GEMMA4_POOLING_KERNEL == 0
    assert w_p % multimodal.GEMMA4_POOLING_KERNEL == 0
    assert 1 <= n_soft <= multimodal.GEMMA4_MAX_SOFT_TOKENS
    assert n_soft == (h_p // 3) * (w_p // 3)

    # Large image should be bounded to <= 280 soft tokens
    _lth, _ltw, lh, lw, lsoft = multimodal.compute_gemma4_grid(2048, 1536)
    assert lh % 3 == 0 and lw % 3 == 0
    assert 1 <= lsoft <= 280

    proc = multimodal.preprocess_gemma4_image(png_bytes)
    assert proc.n_patches == proc.grid_h * proc.grid_w
    assert len(proc.patches_f32) == proc.n_patches * 768 * 4
    assert len(proc.coords_i32) == proc.n_patches * 2 * 4
    r0, g0, b0 = struct.unpack_from("<fff", proc.patches_f32, 0)
    # Rescale 1/255 with no mean/std norm: R=1.0, G=0.0, B=128/255
    assert r0 == pytest.approx(1.0, abs=1e-4)
    assert g0 == pytest.approx(0.0, abs=1e-4)
    assert b0 == pytest.approx(128.0 / 255.0, abs=1e-3)

    handle = multimodal.write_vision_shm([proc], request_id="testroundtrip")
    try:
        assert handle.shm_name.startswith("zako_vis_")
        assert os.path.exists(handle.shm_path)
        assert (os.stat(handle.shm_path).st_mode & 0o777) == 0o600

        parsed = multimodal.read_vision_shm(handle.shm_name)
        assert parsed["magic"] == b"ZKVI"
        assert parsed["version"] == 1
        assert parsed["n_images"] == 1
        assert parsed["total_patches"] == proc.n_patches
        assert parsed["patch_dim"] == 768
        assert parsed["grids"] == [{
            "grid_h": proc.grid_h,
            "grid_w": proc.grid_w,
            "n_patches": proc.n_patches,
            "n_soft_tokens": proc.n_soft_tokens,
        }]
        assert len(parsed["coords_i32"]) == proc.n_patches * 2 * 4
        assert len(parsed["patches_f32"]) == proc.n_patches * 768 * 4
        pr0, pg0, pb0 = struct.unpack_from("<fff", parsed["patches_f32"], 0)
        assert pr0 == pytest.approx(1.0, abs=1e-4)
        assert pg0 == pytest.approx(0.0, abs=1e-4)
        assert pb0 == pytest.approx(128.0 / 255.0, abs=1e-3)
    finally:
        handle.unlink()
    assert not os.path.exists(handle.shm_path)


def test_ssrf_remote_image_url_rejected_by_default(monkeypatch):
    monkeypatch.delenv("ZAKO_ALLOW_REMOTE_IMAGE_URLS", raising=False)
    msgs = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "http://169.254.169.254/latest"}}],
        }
    ]
    with pytest.raises(multimodal.MultimodalError) as exc_info:
        multimodal.extract_multimodal_from_messages(msgs)
    assert exc_info.value.http_status == 400
    assert exc_info.value.code == "remote_image_url_disabled"


def test_token_expansion_and_context_budget():
    ph = 999999
    ids = [10, ph, 20, ph, 30]
    expanded = multimodal.expand_image_tokens(ids, placeholder_token_id=ph, soft_token_counts=[4, 2])
    expected = (
        [10]
        + [255999, 258880, 258880, 258880, 258880, 258882]
        + [20]
        + [255999, 258880, 258880, 258882]
        + [30]
    )
    assert expanded == expected
    assert multimodal.estimate_vision_token_budget([4, 2]) == (4 + 2) + (2 + 2)


def test_conversation_preserves_multimodal_list_content():
    msgs = [
        {"role": "user", "content": "hello"},
        {"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]},
    ]
    out = conversation.normalize_messages_for_qwen4(msgs)
    assert out[0]["content"] == "hello"
    assert isinstance(out[1]["content"], list)
    assert out[1]["content"][1]["type"] == "image_url"


# ---------------------------------------------------------------------------
# 3. native.py wire protocol (vis_shm=) & service.py multimodal gating
# ---------------------------------------------------------------------------


def test_native_stream_tokens_omits_or_appends_vis_shm_and_unlinks():
    class _FakeStdin:
        def __init__(self) -> None:
            self.lines: List[str] = []

        def write(self, s: str) -> None:
            self.lines.append(s)

        def flush(self) -> None:
            pass

    class _FakeProc:
        def __init__(self, responses: List[str]) -> None:
            self.stdin = _FakeStdin()
            r_fd, w_fd = os.pipe()
            with os.fdopen(w_fd, "w", encoding="utf-8") as wf:
                for line in responses:
                    wf.write(line)
            self.stdout = os.fdopen(r_fd, "r", encoding="utf-8")

        def poll(self) -> None:
            return None

    # Text-only: must omit vis_shm=
    w = native.EngineWorker.__new__(native.EngineWorker)
    w.lock = __import__("threading").Lock()
    w.proc = _FakeProc(["T 42\n", "DONE 1\n"])
    w.batch_mode = False
    w.default_mode = "0"
    w.cmd = ["zako-engine", "--vision"]
    w.request_timeout_s = 0.0
    w.token_stall_timeout_s = 30.0
    w.supports_vision = True
    w._stdout_buf = bytearray()
    w._stop_ev = __import__("threading").Event()
    w._ensure_started = lambda: None
    w._read_line = lambda deadline=None: w.proc.stdout.readline()
    events = list(w.stream_tokens([1, 2, 3], 16, [2], sampling={"temperature": 0.0}))
    assert any(ev == "tokens" and val == [42] for ev, val in events)
    w.proc.stdout.close()
    assert "vis_shm=" not in w.proc.stdin.lines[0]

    # Multimodal: appends vis_shm= and unlinks unconsumed shm in finally
    proc_img = multimodal.preprocess_gemma4_image(_make_png_bytes(48, 48))
    handle = multimodal.write_vision_shm([proc_img], request_id="nativewire")
    assert os.path.exists(handle.shm_path)

    w.proc = _FakeProc(["T 7\n", "DONE 1\n"])
    events2 = list(w.stream_tokens([1, 2, 3], 16, [2], sampling={"temperature": 0.0, "vis_shm": handle.shm_name}))
    assert any(ev == "tokens" and val == [7] for ev, val in events2)
    w.proc.stdout.close()
    assert f"vis_shm={handle.shm_name}" in w.proc.stdin.lines[0]
    assert not os.path.exists(handle.shm_path)


def test_service_prepare_multimodal_rejects_text_only_and_accepts_vision():
    class _FakeTokenizer:
        eos_token_id = 1

        def convert_tokens_to_ids(self, tok: str) -> int:
            return 255999 if tok == "<|image|>" else -1

        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            out: List[int] = []
            for part in text.split("<|image|>"):
                if part:
                    out.extend([10, 11])
                out.append(255999)
            return out[:-1]

        def apply_chat_template(self, messages, **kwargs):
            text = " ".join(str(m.get("content", "")) for m in messages)
            return self.encode(text)

    class _FakeWorker:
        cmd = ["zako-engine"]
        supports_vision = False

    b64_png = base64.b64encode(_make_png_bytes(48, 48)).decode("ascii")
    img_msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
            ],
        }
    ]

    ctx_no_vis = service.ServerContext(
        model_id="text-model",
        tokenizer=_FakeTokenizer(),
        worker=_FakeWorker(),
        max_seq=4096,
        default_reasoning_effort="none",
        default_max_tokens=256,
        backend_desc="test",
        supports_vision=False,
    )
    with pytest.raises(multimodal.VisionUnsupportedError) as exc_info:
        ctx_no_vis.prepare_multimodal_chat(img_msgs, None, {})
    assert exc_info.value.http_status == 400
    assert str(exc_info.value) == "Model does not support vision inputs"

    ctx_vis = service.ServerContext(
        model_id="gemma4-vision",
        tokenizer=_FakeTokenizer(),
        worker=_FakeWorker(),
        max_seq=4096,
        default_reasoning_effort="none",
        default_max_tokens=256,
        backend_desc="test",
        supports_vision=True,
    )
    ids, _, vis_handle = ctx_vis.prepare_multimodal_chat(img_msgs, None, {})
    assert vis_handle is not None
    try:
        assert multimodal.GEMMA4_BOI_TOKEN_ID in ids
        assert 258880 in ids
        assert multimodal.GEMMA4_EOI_TOKEN_ID in ids
        assert os.path.exists(vis_handle.shm_path)
    finally:
        vis_handle.unlink()
    assert not os.path.exists(vis_handle.shm_path)


# ---------------------------------------------------------------------------
# 4. STT + /v1/audio/transcriptions HTTP Routes (http_adapter + gateway)
# ---------------------------------------------------------------------------


class _FakeHandler:
    def __init__(self, path: str, headers: Dict[str, str], body: bytes) -> None:
        self.path = path
        self.headers = headers
        self.rfile = io.BytesIO(body)
        self.wfile = io.BytesIO()
        self.status: Optional[int] = None
        self.resp_headers: Dict[str, str] = {}
        self.json_body: Optional[Dict[str, Any]] = None
        self._body_consumed = False
        self._upstream_timeout_s = 5.0
        self._effective_worker_secret = ""

    def _check_worker_secret(self) -> bool:
        return True

    def _allow_worker_route(self, path: str) -> bool:
        return True

    def _authenticate_inference(self, **kwargs):
        return None

    def _drain_request_body(self) -> None:
        pass

    def _apply_local_model_config(self, *args, **kwargs) -> None:
        pass

    def _read_json_object(self) -> Optional[Dict[str, Any]]:
        raw = self.rfile.read()
        self._body_consumed = True
        return json.loads(raw.decode("utf-8"))

    def _parse_max_tokens(self, body, rctx) -> int:
        return int(body.get("max_tokens", 64))

    def _parse_stop_strings(self, body) -> List[str]:
        return []

    def _send_cors_headers(self) -> None:
        pass

    def send_response(self, code: int) -> None:
        self.status = code

    def send_header(self, k: str, v: str) -> None:
        self.resp_headers[k] = v

    def end_headers(self) -> None:
        pass

    def _send_json(self, code: int, payload: Dict[str, Any], extra_headers=None) -> None:
        self.status = code
        self.json_body = payload

    def _send_error(self, code: int, message: str, err_type: str, err_code: str, extra_headers=None) -> None:
        self.status = code
        self.json_body = {"error": {"message": message, "type": err_type, "code": err_code}}


def test_wav_validation_and_audio_transcriptions_route(monkeypatch):
    valid_wav = _make_wav_bytes()
    meta = stt.validate_wav_bytes(valid_wav)
    assert meta["sample_rate"] == 16000
    assert meta["channels"] == 1

    with pytest.raises(stt.AudioValidationError):
        stt.validate_wav_bytes(b"not a wav file")

    # Mock STT backend -> 200 JSON and 200 text/plain
    class _MockBackend(stt.SttBackend):
        def is_available(self) -> bool:
            return True

        def transcribe(self, audio_bytes: bytes, *, filename: str = "audio.wav", audio_format: str = "wav", language: Optional[str] = None, model: Optional[str] = None) -> stt.TranscriptionResult:
            stt.validate_wav_bytes(audio_bytes)
            return stt.TranscriptionResult(text="hello from zako", language=language, backend="mock")

    rt = AdapterRuntime(
        ctx=None,
        is_pool=False,
        is_cluster_worker=True,
        access_controller=None,
        keepalive_interval_s=15.0,
        expected_worker_secret="",
        draining_flag=[False],
        node_capabilities_fn=lambda: {},
    )

    prev_stt = stt.get_default_stt_backend()
    stt.set_default_stt_backend(_MockBackend())
    ct, body = _build_multipart({"model": "whisper-1", "response_format": "json"}, file_bytes=valid_wav)
    h = _FakeHandler("/v1/audio/transcriptions", {"Content-Type": ct, "Content-Length": str(len(body))}, body)
    http_adapter_routes.handle_post(h, rt)
    assert h.status == 200
    assert h.json_body == {"text": "hello from zako"}

    ct2, body2 = _build_multipart({"model": "whisper-1", "response_format": "text"}, file_bytes=valid_wav)
    h2 = _FakeHandler("/v1/audio/transcriptions", {"Content-Type": ct2, "Content-Length": str(len(body2))}, body2)
    http_adapter_routes.handle_post(h2, rt)
    assert h2.status == 200
    assert h2.wfile.getvalue().decode("utf-8") == "hello from zako"

    # Gateway route with mock STT -> 200
    class _EmptyRouter:
        def list_nodes(self):
            return []

        def set_model_policy(self, *args, **kwargs):
            pass

    h_gw = _FakeHandler("/v1/audio/transcriptions", {"Content-Type": ct, "Content-Length": str(len(body))}, body)
    gateway_routes.dispatch_post(h_gw, _EmptyRouter(), None, "/v1/audio/transcriptions", "", proxy_fn=lambda **kw: None)
    assert h_gw.status == 200
    assert h_gw.json_body == {"text": "hello from zako"}

    # Unconfigured STT -> 501 fallback on both adapter and gateway
    class _UnavailableBackend(stt.SttBackend):
        def is_available(self) -> bool:
            return False

        def transcribe(self, audio_bytes: bytes, **kwargs):
            raise stt.SttUnavailableError("Audio transcription is not configured.")

    stt.set_default_stt_backend(_UnavailableBackend())
    h3 = _FakeHandler("/v1/audio/transcriptions", {"Content-Type": ct, "Content-Length": str(len(body))}, body)
    http_adapter_routes.handle_post(h3, rt)
    assert h3.status == 501
    assert h3.json_body["error"]["code"] == "audio_transcription_unavailable"

    h4 = _FakeHandler("/v1/audio/transcriptions", {"Content-Type": ct, "Content-Length": str(len(body))}, body)
    gateway_routes.dispatch_post(h4, _EmptyRouter(), None, "/v1/audio/transcriptions", "", proxy_fn=lambda **kw: None)
    assert h4.status == 501
    assert h4.json_body["error"]["code"] == "audio_transcription_unavailable"
    stt.set_default_stt_backend(prev_stt)


def test_chat_completions_route_rejects_image_on_text_only_model():
    class _FakeTokenizer:
        eos_token_id = 1

        def convert_tokens_to_ids(self, tok: str) -> int:
            return -1

        def apply_chat_template(self, messages, **kwargs):
            return [1, 2, 3]

    class _FakeWorker:
        cmd = ["zako-engine"]
        supports_vision = False

    ctx = service.ServerContext(
        model_id="qwen-text",
        tokenizer=_FakeTokenizer(),
        worker=_FakeWorker(),
        max_seq=4096,
        default_reasoning_effort="none",
        default_max_tokens=256,
        backend_desc="test",
        supports_vision=False,
    )
    rt = AdapterRuntime(
        ctx=ctx,
        is_pool=False,
        is_cluster_worker=True,
        access_controller=None,
        keepalive_interval_s=15.0,
        expected_worker_secret="",
        draining_flag=[False],
        node_capabilities_fn=lambda: {},
    )
    b64_png = base64.b64encode(_make_png_bytes(16, 16)).decode("ascii")
    payload = json.dumps(
        {
            "model": "qwen-text",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hi"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                    ],
                }
            ],
        }
    ).encode("utf-8")
    h = _FakeHandler(
        "/v1/chat/completions",
        {"Content-Type": "application/json", "Content-Length": str(len(payload))},
        payload,
    )
    http_adapter_routes.handle_post(h, rt)
    assert h.status == 400
    assert h.json_body["error"]["type"] == "invalid_request_error"
    assert h.json_body["error"]["message"] == "Model does not support vision inputs"


# ---------------------------------------------------------------------------
# 5. Chat UI Asset Checks
# ---------------------------------------------------------------------------


def test_chat_ui_multimodal_assets():
    web = _SERVING_DIR / "zako_serving" / "web"
    html = (web / "chat_ui.html").read_text(encoding="utf-8")
    js = (web / "chat_ui.js").read_text(encoding="utf-8")
    css = (web / "chat_ui.css").read_text(encoding="utf-8")

    for token in ('id="attachment-strip"', 'id="file-input"', 'accept="image/*,audio/*,', 'id="attach-btn"', 'id="mic-btn"'):
        assert token in html
    for token in ("encodeWav16kMono", "/v1/audio/transcriptions", "image_url", "input_audio", '"paste"', '"drop"'):
        assert token in js
    for token in (".attachment-strip", ".attachment-chip", ".composer-tool-btn", "var(--paper-alt)", "var(--rules)", "var(--ink)", "border-radius:0"):
        assert token in css


def test_input_audio_splicing_in_prepare_multimodal_chat():
    captured_messages: List[Dict[str, Any]] = []

    class _FakeTokenizer:
        eos_token_id = 1

        def convert_tokens_to_ids(self, tok: str) -> int:
            return -1

        def apply_chat_template(self, messages, **kwargs):
            captured_messages.extend(messages)
            return [1, 2, 3, 4]

    class _FakeWorker:
        cmd = ["zako-engine"]
        supports_vision = False

    class _MockStt(stt.SttBackend):
        def is_available(self) -> bool:
            return True

        def transcribe(self, audio_bytes: bytes, **kwargs) -> stt.TranscriptionResult:
            stt.validate_wav_bytes(audio_bytes)
            return stt.TranscriptionResult(text="turn on the lights", backend="mock")

    ctx = service.ServerContext(
        model_id="qwen-text",
        tokenizer=_FakeTokenizer(),
        worker=_FakeWorker(),
        max_seq=4096,
        default_reasoning_effort="none",
        default_max_tokens=256,
        backend_desc="test",
        supports_vision=False,
    )
    b64_wav = base64.b64encode(_make_wav_bytes()).decode("ascii")
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Please act on this:"},
                {"type": "input_audio", "input_audio": {"data": b64_wav, "format": "wav"}},
            ],
        }
    ]
    ids, _, vis_handle = ctx.prepare_multimodal_chat(msgs, None, {}, stt_backend=_MockStt())
    assert vis_handle is None
    assert ids == [1, 2, 3, 4]
    assert "[Audio transcript]: turn on the lights" in str(captured_messages[0]["content"])


# ---------------------------------------------------------------------------
# 6. Gemma 4 12B Unified Audio: WAV Framing, ZKAU SHM, Token Expansion & Routing
# ---------------------------------------------------------------------------


def _make_pcm_wav_bytes(
    *,
    sample_rate: int = 16000,
    n_channels: int = 1,
    n_frames: int = 1600,
    amp: float = 0.5,
) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_frames):
            val = int(max(-32768, min(32767, round(amp * 32767.0 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate)))))
            sample_b = struct.pack("<h", val)
            for _ in range(n_channels):
                frames.extend(sample_b)
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def test_gemma4_audio_wav_framing_mono_stereo_resample_and_cap():
    # 16 kHz mono, 1000 samples -> ceil(1000 / 640) = 2 tokens (1280 float32 samples, zero-padded)
    wav_1k = _make_pcm_wav_bytes(sample_rate=16000, n_channels=1, n_frames=1000, amp=0.5)
    proc = multimodal.preprocess_gemma4_audio_wav(wav_1k)
    assert proc.n_tokens == 2
    assert proc.frame_dim == 640
    assert proc.n_samples == 1000
    assert len(proc.frames_f32) == 2 * 640 * 4
    vals = struct.unpack(f"<{2 * 640}f", proc.frames_f32)
    assert max(abs(v) for v in vals) <= 1.0
    assert all(v == 0.0 for v in vals[1000:])

    # Stereo 32 kHz, 3200 frames (0.1 s) -> mono 16 kHz ~1600 frames -> ceil(1600 / 640) = 3 tokens
    wav_stereo = _make_pcm_wav_bytes(sample_rate=32000, n_channels=2, n_frames=3200, amp=0.25)
    proc_s = multimodal.preprocess_gemma4_audio_wav(wav_stereo)
    assert proc_s.n_tokens == 3
    assert proc_s.n_samples == 1600
    assert len(proc_s.frames_f32) == 3 * 640 * 4

    # 31 s @ 16 kHz -> capped at 750 tokens (30 s = 480,000 samples)
    wav_long = _make_pcm_wav_bytes(sample_rate=16000, n_channels=1, n_frames=16000 * 31, amp=0.1)
    proc_long = multimodal.preprocess_gemma4_audio_wav(wav_long)
    assert proc_long.n_tokens == 750
    assert proc_long.n_samples == 750 * 640
    assert len(proc_long.frames_f32) == 750 * 640 * 4


def test_zkau_audio_shm_roundtrip_and_unlink(tmp_path):
    clip1 = multimodal.preprocess_gemma4_audio_wav(_make_pcm_wav_bytes(n_frames=640))
    clip2 = multimodal.preprocess_gemma4_audio_wav(_make_pcm_wav_bytes(n_frames=1281))
    assert clip1.n_tokens == 1
    assert clip2.n_tokens == 3

    handle = multimodal.write_audio_shm([clip1, clip2], request_id="test_aud_rt", shm_dir=str(tmp_path))
    try:
        assert handle.shm_name == "zako_aud_test_aud_rt"
        assert handle.n_clips == 2
        assert handle.total_tokens == 4
        assert handle.token_counts == (1, 3)
        assert handle.byte_size == 24 + 4 * 640 * 4

        parsed = multimodal.read_audio_shm(handle.shm_name, shm_dir=str(tmp_path))
        assert parsed["magic"] == b"ZKAU"
        assert parsed["version"] == 1
        assert parsed["num_clips"] == 2
        assert parsed["total_tokens"] == 4
        assert parsed["frame_dim"] == 640
        assert parsed["flags"] == 0
        assert parsed["frames_f32"] == clip1.frames_f32 + clip2.frames_f32
    finally:
        handle.unlink()
    assert not os.path.exists(handle.shm_path)


def test_expand_audio_tokens_sequence():
    # Single clip T=3
    ids = [10, multimodal.GEMMA4_BOA_TOKEN_ID, 20]
    out = multimodal.expand_audio_tokens(ids, [3])
    assert out == [10, 256000, 258881, 258881, 258881, 258883, 20]

    # Multiple clips T=2, T=1
    ids2 = [1, multimodal.GEMMA4_BOA_TOKEN_ID, 2, multimodal.GEMMA4_BOA_TOKEN_ID, 3]
    out2 = multimodal.expand_audio_tokens(ids2, [2, 1])
    assert out2 == [1, 256000, 258881, 258881, 258883, 2, 256000, 258881, 258883, 3]


def test_inspect_g4vis_supports_audio_ucfg_vs_vcfg(tmp_path):
    def _write_dummy_g4vis(path, meta_bytes: bytes, n_tensors: int = 11):
        hdr = struct.pack("<QIIQQ", int.from_bytes(b"ZKG4VIS1", "little"), 1, n_tensors, 64, 0)
        table = b"\x00" * (n_tensors * 184)
        path.write_bytes(hdr + table + meta_bytes)

    ucfg_aud = struct.pack(
        "<4s10Iff3I",
        b"UCFG", 3840, 6912, 1120, 16, 3, 3840, 258880, 1, 640, 258881, 1e-6, 1e-5, 280, 0, 0,
    )
    ucfg_no_aud = struct.pack(
        "<4s10Iff3I",
        b"UCFG", 3840, 6912, 1120, 16, 3, 3840, 258880, 0, 640, 258881, 1e-6, 1e-5, 280, 0, 0,
    )
    vcfg = struct.pack(
        "<4s11Iff2I",
        b"VCFG", 1152, 4304, 27, 16, 72, 16, 3, 10240, 2816, 258880, 280, 1e-6, 100.0, 0, 0,
    )
    p_aud = tmp_path / "unified_aud.g4vis"
    p_no = tmp_path / "unified_no_aud.g4vis"
    p_sig = tmp_path / "siglip.g4vis"
    _write_dummy_g4vis(p_aud, ucfg_aud, 11)
    _write_dummy_g4vis(p_no, ucfg_no_aud, 10)
    _write_dummy_g4vis(p_sig, vcfg, 326)

    assert multimodal.inspect_g4vis_supports_audio(str(p_aud)) is True
    assert multimodal.inspect_g4vis_supports_audio(str(p_no)) is False
    assert multimodal.inspect_g4vis_supports_audio(str(p_sig)) is False
    assert multimodal.inspect_g4vis_supports_audio(str(tmp_path / "missing.g4vis")) is False


def test_native_audio_routing_vs_whisper_fallback():
    class _FakeAudioTokenizer:
        eos_token_id = 1

        def convert_tokens_to_ids(self, tok: str) -> int:
            if tok == multimodal.AUDIO_PLACEHOLDER_STR:
                return multimodal.GEMMA4_BOA_TOKEN_ID
            return -1

        def apply_chat_template(self, messages, **kwargs):
            content = str(messages[0]["content"])
            if multimodal.AUDIO_PLACEHOLDER_STR in content:
                return [10, multimodal.GEMMA4_BOA_TOKEN_ID, 20]
            return [10, 99, 20]

    class _FailIfCalledStt(stt.SttBackend):
        def is_available(self) -> bool:
            return True

        def transcribe(self, audio_bytes: bytes, **kwargs) -> stt.TranscriptionResult:
            raise AssertionError("Whisper STT must NOT be invoked when supports_audio=True")

    class _SpyStt(stt.SttBackend):
        def __init__(self) -> None:
            self.calls = 0

        def is_available(self) -> bool:
            return True

        def transcribe(self, audio_bytes: bytes, **kwargs) -> stt.TranscriptionResult:
            self.calls += 1
            return stt.TranscriptionResult(text="hello from whisper", backend="spy")

    class _FakeWorker:
        cmd = ["zako-gemma4"]
        supports_vision = True
        supports_audio = True

    b64_wav = base64.b64encode(_make_pcm_wav_bytes(n_frames=1280)).decode("ascii")  # 2 tokens
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Listen:"},
                {"type": "input_audio", "input_audio": {"data": b64_wav, "format": "wav"}},
            ],
        }
    ]

    # Case 1: supports_audio=True -> native ZKAU SHM, NO Whisper call
    ctx_native = service.ServerContext(
        model_id="gemma-4-12b-it",
        tokenizer=_FakeAudioTokenizer(),
        worker=_FakeWorker(),
        max_seq=4096,
        default_reasoning_effort="none",
        default_max_tokens=256,
        backend_desc="test",
        supports_vision=True,
        supports_audio=True,
    )
    ids, _, vis_handle, aud_handle = ctx_native.prepare_multimodal_chat(
        msgs, None, {}, stt_backend=_FailIfCalledStt(), return_audio_handle=True
    )
    try:
        assert vis_handle is None
        assert aud_handle is not None
        assert aud_handle.total_tokens == 2
        assert aud_handle.shm_name.startswith("zako_aud_")
        assert ids == [10, 256000, 258881, 258881, 258883, 20]
    finally:
        if aud_handle is not None:
            aud_handle.unlink()

    # Case 2: supports_audio=False -> Whisper STT fallback, aud_handle is None
    spy = _SpyStt()
    ctx_fallback = service.ServerContext(
        model_id="gemma-4-26b-a4b",
        tokenizer=_FakeAudioTokenizer(),
        worker=_FakeWorker(),
        max_seq=4096,
        default_reasoning_effort="none",
        default_max_tokens=256,
        backend_desc="test",
        supports_vision=True,
        supports_audio=False,
    )
    ids_fb, _, vis_fb, aud_fb = ctx_fallback.prepare_multimodal_chat(
        msgs, None, {}, stt_backend=spy, return_audio_handle=True
    )
    assert spy.calls == 1
    assert vis_fb is None
    assert aud_fb is None
    assert ids_fb == [10, 99, 20]


def test_expand_image_tokens_default_matches_soft_placeholder():
    # Tokenizer encodes `<|image|>` as GEMMA4_IMAGE_SOFT_TOKEN_ID (258880).
    ids = [2, 105, multimodal.GEMMA4_IMAGE_SOFT_TOKEN_ID, 200]
    out = multimodal.expand_image_tokens(ids, [3])
    assert out == [
        2,
        105,
        multimodal.GEMMA4_BOI_TOKEN_ID,
        multimodal.GEMMA4_IMAGE_SOFT_TOKEN_ID,
        multimodal.GEMMA4_IMAGE_SOFT_TOKEN_ID,
        multimodal.GEMMA4_IMAGE_SOFT_TOKEN_ID,
        multimodal.GEMMA4_EOI_TOKEN_ID,
        200,
    ]


def test_expand_audio_tokens_default_matches_soft_placeholder():
    # Tokenizer encodes `<|audio|>` as GEMMA4_AUDIO_SOFT_TOKEN_ID (258881).
    ids = [2, 105, multimodal.GEMMA4_AUDIO_SOFT_TOKEN_ID, 200]
    out = multimodal.expand_audio_tokens(ids, [2])
    assert out == [
        2,
        105,
        multimodal.GEMMA4_BOA_TOKEN_ID,
        multimodal.GEMMA4_AUDIO_SOFT_TOKEN_ID,
        multimodal.GEMMA4_AUDIO_SOFT_TOKEN_ID,
        multimodal.GEMMA4_EOA_TOKEN_ID,
        200,
    ]


def test_gemma4_grid_hf_parity_upscaling_and_budgets():
    # Small/medium Khmer banner (e.g. 624x336): must upscale to fill ~280 soft tokens (not 91)
    th, tw, gh, gw, n_soft = multimodal.compute_gemma4_grid(336, 624)
    assert (th, tw, gh, gw, n_soft) == (576, 1056, 36, 66, 264)

    # 192x96 (2:1): upscales to 253 soft tokens (HF get_aspect_ratio_preserving_size parity)
    th2, tw2, gh2, gw2, n_soft2 = multimodal.compute_gemma4_grid(192, 96)
    assert (th2, tw2, gh2, gw2, n_soft2) == (1104, 528, 69, 33, 253)

    # 2048x1536 (4:3): downscales to 266 soft tokens
    th3, tw3, gh3, gw3, n_soft3 = multimodal.compute_gemma4_grid(2048, 1536)
    assert (th3, tw3, gh3, gw3, n_soft3) == (912, 672, 57, 42, 266)

    # Extreme aspect ratio clamps to max_soft_tokens=280 without zero dimension
    th4, tw4, gh4, gw4, n_soft4 = multimodal.compute_gemma4_grid(10000, 10)
    assert th4 == 280 * 48 and tw4 == 48 and n_soft4 == 280

    # High-detail budgets (560 / 1120) supported in grid + token expansion
    _, _, _, _, n560 = multimodal.compute_gemma4_grid(336, 624, max_soft_tokens=560)
    _, _, _, _, n1120 = multimodal.compute_gemma4_grid(336, 624, max_soft_tokens=1120)
    assert 500 <= n560 <= 560
    assert 1000 <= n1120 <= 1120
    exp_hi = multimodal.expand_image_tokens([2, 258880, 106], [n1120])
    assert len(exp_hi) == 2 + 2 + n1120


def test_gemma4_unified_audio_exact_waveform_and_expansion():
    import io, math, wave

    # 16100 samples @ 16 kHz -> ceil(16100 / 640) = 26 frames, last 540 samples zero-padded
    n_samples = 16100
    freq_hz = 440.0
    pcm_vals = [int(round(16000.0 * math.sin(2.0 * math.pi * freq_hz * i / 16000.0))) for i in range(n_samples)]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<" + "h" * n_samples, *pcm_vals))

    proc = multimodal.preprocess_gemma4_audio_wav(buf.getvalue())
    assert proc.n_tokens == 26
    assert proc.frame_dim == 640
    assert proc.sample_rate == 16000
    assert proc.n_samples == n_samples
    assert len(proc.frames_f32) == 26 * 640 * 4

    floats = struct.unpack("<" + "f" * (26 * 640), proc.frames_f32)
    assert floats[0] == pytest.approx(pcm_vals[0] / 32768.0, abs=1e-6)
    assert floats[100] == pytest.approx(pcm_vals[100] / 32768.0, abs=1e-6)
    assert floats[n_samples - 1] == pytest.approx(pcm_vals[-1] / 32768.0, abs=1e-6)
    assert all(x == 0.0 for x in floats[n_samples:])

    # Verify exact HF Gemma4Unified audio token expansion: boa=256000, soft=258881*T, eoa=258883
    exp = multimodal.expand_audio_tokens([2, 105, 258881, 106], [proc.n_tokens])
    assert exp == [2, 105, 256000] + [258881] * 26 + [258883, 106]


def test_universal_audio_decodes_mp3_ogg_opus_m4a_flac_webm_and_cleans_shm():
    import base64
    import io
    import math
    import os
    import subprocess
    import wave

    ffmpeg = multimodal.find_ffmpeg_bin()
    if not ffmpeg:
        pytest.skip("ffmpeg not available in environment")

    # Verify _decode_input_audio accepts arbitrary extensions and MIME strings
    sample_b64 = base64.b64encode(b"ID3test-payload").decode("ascii")
    for fmt in (
        "audio/ogg; codecs=opus",
        "audio/x-m4a",
        "application/octet-stream",
        ".amr",
        ".caf",
        "flac",
        "",
    ):
        clip = multimodal._decode_input_audio({"data": sample_b64, "format": fmt})
        assert clip.data == b"ID3test-payload"

    # Empty and corrupt audio payloads must raise MultimodalError
    with pytest.raises(multimodal.MultimodalError):
        multimodal.preprocess_gemma4_audio(b"")
    with pytest.raises(multimodal.MultimodalError):
        multimodal.preprocess_gemma4_audio(b"not-valid-audio-container-bytes-0123456789")

    # Build 0.25s 440 Hz 16 kHz mono WAV reference in memory
    sr = 16000
    n_samples = sr // 4
    pcm_vals = [int(round(16000.0 * math.sin(2.0 * math.pi * 440.0 * i / sr))) for i in range(n_samples)]
    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack("<" + "h" * n_samples, *pcm_vals))
    wav_bytes = wav_buf.getvalue()

    pid = os.getpid()
    in_wav = Path(f"/dev/shm/zako_test_py_in_{pid}.wav")
    in_wav.write_bytes(wav_bytes)

    cases = [
        ("mp3", ["-c:a", "libmp3lame", "-b:a", "128k"]),
        ("ogg", ["-c:a", "libvorbis", "-q:a", "4"]),
        ("opus", ["-c:a", "libopus", "-b:a", "64k"]),
        ("m4a", ["-c:a", "aac", "-b:a", "128k"]),
        ("flac", ["-c:a", "flac"]),
        ("webm", ["-c:a", "libopus", "-b:a", "64k"]),
    ]

    try:
        # Native WAV fast path
        wav_proc = multimodal.preprocess_gemma4_audio(wav_bytes)
        assert wav_proc.sample_rate == 16000
        assert wav_proc.frame_dim == 640
        assert wav_proc.n_samples == n_samples

        for ext, enc_args in cases:
            out_path = Path(f"/dev/shm/zako_test_py_out_{pid}.{ext}")
            try:
                res = subprocess.run(
                    [
                        ffmpeg,
                        "-nostdin",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-threads",
                        "2",
                        "-i",
                        str(in_wav),
                        *enc_args,
                        str(out_path),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    env={**os.environ, "TMPDIR": "/dev/shm"},
                    check=False,
                )
                assert res.returncode == 0, f"ffmpeg encode failed for {ext}: {res.stderr.decode('utf-8', 'replace')}"
                encoded = out_path.read_bytes()
            finally:
                if out_path.exists():
                    out_path.unlink()

            proc = multimodal.preprocess_gemma4_audio(encoded)
            assert proc.sample_rate == 16000, ext
            assert proc.frame_dim == 640, ext
            assert 3200 <= proc.n_samples <= 6000, (ext, proc.n_samples)
            assert proc.n_tokens == (proc.n_samples + 639) // 640, ext
            floats = struct.unpack("<" + "f" * proc.n_samples, proc.frames_f32[: proc.n_samples * 4])
            rms = math.sqrt(sum(x * x for x in floats) / len(floats))
            assert rms > 0.05, (ext, rms)
    finally:
        if in_wav.exists():
            in_wav.unlink()

    # Ensure zero leftover /dev/shm temp files from this process
    leaked = [p.name for p in Path("/dev/shm").glob(f"zako_ff_{pid}_*")]
    assert not leaked, f"leaked /dev/shm temp files: {leaked}"
