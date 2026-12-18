"""M0g: capability-gated Gemma 4 image/audio fixture oracles.

The fixed fixtures carry known answers: ``red.png`` must answer "red" and
``seven.wav`` must answer "seven".  Modality capabilities are probed before a
fixture is sent: an unsupported modality skips without inference, while a
supported modality that answers wrongly fails.
"""
from __future__ import annotations

import base64
import json
import os
import re
import struct
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "engines" / "zako" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from zako_serving import multimodal, native  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "m0g"
RED_PNG = FIXTURES / "red.png"
SEVEN_WAV = FIXTURES / "seven.wav"

SERVER_URL_ENV = "ZAKO_GEMMA_MM_URL"
WORKER_SECRET_ENV = "ZAKO_WORKER_SECRET"


# ---------------------------------------------------------------------------
# Fixed fixture contracts (run without a model)
# ---------------------------------------------------------------------------


def test_red_fixture_preprocesses_to_red_patches():
    proc = multimodal.preprocess_gemma4_image(RED_PNG.read_bytes())
    assert proc.n_patches == proc.grid_h * proc.grid_w > 0
    red, green, blue = struct.unpack_from("<fff", proc.patches_f32, 0)
    assert red == pytest.approx(1.0, abs=1e-3)
    assert green == pytest.approx(0.0, abs=1e-3)
    assert blue == pytest.approx(0.0, abs=1e-3)


def test_seven_fixture_preprocesses_to_framed_audio():
    proc = multimodal.preprocess_gemma4_audio_wav(SEVEN_WAV.read_bytes())
    assert proc.sample_rate == 16000
    assert proc.frame_dim == multimodal.GEMMA4_AUDIO_FRAME_DIM
    assert proc.n_tokens >= 1
    samples = struct.unpack(f"<{proc.n_tokens * proc.frame_dim}f", proc.frames_f32)
    assert max(abs(v) for v in samples) > 0.01


# ---------------------------------------------------------------------------
# Capability probe (production EngineWorker flags, no inference)
# ---------------------------------------------------------------------------


def _write_g4vis(path: Path, meta: bytes, n_tensors: int) -> Path:
    header = multimodal._G4VIS_HEADER_STRUCT.pack(
        multimodal._G4VIS_MAGIC_U64, 1, n_tensors, 64, 0
    )
    path.write_bytes(header + b"\x00" * (n_tensors * multimodal._G4VIS_ENTRY_SIZE) + meta)
    return path


def _unified_meta(audio_supported: bool) -> bytes:
    return multimodal._G4VIS_UNIFIED_META_STRUCT.pack(
        b"UCFG",
        3840,
        6912,
        1120,
        16,
        3,
        3840,
        258880,
        int(audio_supported),
        640,
        258881,
        1e-6,
        1e-5,
        280,
        0,
        0,
    )


def test_engine_worker_probes_vision_and_audio_before_inference(tmp_path):
    vision_only = _write_g4vis(
        tmp_path / "vision_only.g4vis", _unified_meta(False), n_tensors=10
    )
    worker = native.EngineWorker(
        ["zako-gemma4", "--vision", str(vision_only)], auto_start=False
    )
    assert worker.supports_vision is True
    assert worker.supports_audio is False

    unified = _write_g4vis(
        tmp_path / "unified.g4vis", _unified_meta(True), n_tensors=11
    )
    worker = native.EngineWorker(
        ["zako-gemma4", "--vision", str(unified)], auto_start=False
    )
    assert worker.supports_vision is True
    assert worker.supports_audio is True

    text_only = native.EngineWorker(["zako-gemma4"], auto_start=False)
    assert text_only.supports_vision is False
    assert text_only.supports_audio is False


# ---------------------------------------------------------------------------
# Oracle tests against a running Gemma worker (explicit opt-in)
# ---------------------------------------------------------------------------


def _server_url() -> str:
    raw = os.environ.get(SERVER_URL_ENV, "").strip()
    if not raw:
        pytest.skip(f"set {SERVER_URL_ENV} to a running Gemma 4 worker for E2E")
    return raw.rstrip("/")


def _headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    secret = os.environ.get(WORKER_SECRET_ENV, "").strip()
    if secret:
        headers["Authorization"] = f"Bearer {secret}"
    return headers


def _request_json(url: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=_headers())
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        if exc.code in (401, 403):
            pytest.skip(f"Gemma worker rejected credentials ({exc.code})")
        if exc.code in (502, 503, 504):
            pytest.skip(f"Gemma worker unavailable ({exc.code})")
        pytest.fail(f"Gemma worker rejected request: {exc.code} {body}")
    except (urllib.error.URLError, TimeoutError) as exc:
        pytest.skip(f"Gemma worker unreachable: {exc}")
    raise AssertionError("unreachable")


def _gemma_model() -> dict:
    payload = _request_json(_server_url() + "/v1/models")
    models = [
        model
        for model in payload.get("data", [])
        if "gemma" in json.dumps(model).lower()
    ]
    if not models:
        pytest.skip("no Gemma model advertised by worker")
    return max(
        models,
        key=lambda model: (
            bool(model.get("supports_vision")),
            bool(model.get("supports_audio")),
        ),
    )


def _chat(model_id: str, content: list[dict]) -> str:
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 8,
        "temperature": 0.0,
    }
    response = _request_json(_server_url() + "/v1/chat/completions", payload)
    choices = response.get("choices") or []
    assert choices, f"worker returned no choices: {response}"
    return choices[0].get("message", {}).get("content") or ""


def _assert_answer(answer: str, expected: str) -> None:
    words = re.findall(r"[a-z]+", answer.lower())
    assert expected in words, f"wrong answer: expected {expected!r}, got {answer!r}"


def test_red_image_requires_red():
    model = _gemma_model()
    if not model.get("supports_vision"):
        pytest.skip("Gemma vision unsupported; fixture not sent")
    data_url = "data:image/png;base64," + base64.b64encode(RED_PNG.read_bytes()).decode()
    answer = _chat(
        model["id"],
        [
            {"type": "text", "text": "What color fills this image? Answer with one word."},
            {"type": "image_url", "image_url": {"url": data_url}},
        ],
    )
    _assert_answer(answer, "red")


def test_seven_audio_requires_seven():
    model = _gemma_model()
    if not model.get("supports_audio"):
        pytest.skip("Gemma audio unsupported; fixture not sent")
    clip = base64.b64encode(SEVEN_WAV.read_bytes()).decode()
    answer = _chat(
        model["id"],
        [
            {"type": "text", "text": "Which number is spoken? Answer with one word."},
            {"type": "input_audio", "input_audio": {"data": clip, "format": "wav"}},
        ],
    )
    _assert_answer(answer, "seven")
