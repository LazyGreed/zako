"""Speech-to-Text (STT) adapter, WAV validation, and multipart/form-data parsing."""
from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from email.parser import BytesParser
from email.policy import default as _email_default_policy
from typing import Any, Dict, Optional, Tuple


MAX_AUDIO_BYTES: int = 25 * 1024 * 1024  # 25 MiB
SHM_DIR: str = "/dev/shm"


class AudioValidationError(ValueError):
    """Raised when uploaded audio bytes fail validation (HTTP 400)."""

    http_status: int = 400
    err_type: str = "invalid_request_error"
    code: str = "invalid_audio"


class SttUnavailableError(RuntimeError):
    """Raised when no local STT backend is configured or installed (HTTP 501)."""

    http_status: int = 501
    err_type: str = "server_error"
    code: str = "audio_transcription_unavailable"


@dataclass(frozen=True, slots=True)
class TranscriptionResult:
    """Normalized STT output."""

    text: str
    language: Optional[str] = None
    duration_sec: Optional[float] = None
    backend: str = ""


def validate_wav_bytes(data: bytes) -> Dict[str, Any]:
    """Validate a standard PCM WAV buffer using Python stdlib `wave` (zero ffmpeg dependency)."""
    if not data:
        raise AudioValidationError("Audio payload is empty")
    if len(data) > MAX_AUDIO_BYTES:
        raise AudioValidationError(f"Audio payload exceeds {MAX_AUDIO_BYTES // (1024 * 1024)} MiB limit")
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise AudioValidationError("Invalid WAV header (expected RIFF/WAVE)")
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
    except Exception as exc:
        raise AudioValidationError(f"Malformed WAV audio: {exc}") from exc

    if channels not in (1, 2):
        raise AudioValidationError(f"Unsupported WAV channel count: {channels} (expected 1 or 2)")
    if sample_width not in (1, 2, 3, 4):
        raise AudioValidationError(f"Unsupported WAV sample width: {sample_width} bytes")
    if sample_rate < 8000 or sample_rate > 96000:
        raise AudioValidationError(f"Unsupported WAV sample rate: {sample_rate} Hz (expected 8000-96000)")
    if n_frames <= 0:
        raise AudioValidationError("WAV audio contains zero frames")

    return {
        "channels": channels,
        "sample_width": sample_width,
        "sample_rate": sample_rate,
        "n_frames": n_frames,
        "duration_sec": round(n_frames / float(sample_rate), 3),
    }


def parse_multipart_form_data(
    content_type: str,
    body: bytes,
) -> Tuple[Dict[str, str], Dict[str, Tuple[str, str, bytes]]]:
    """Parse an HTTP `multipart/form-data` payload via stdlib `email.parser`.

    Returns `(fields, files)` where:
      - `fields[name] = value_str`
      - `files[name] = (filename, mime_type, raw_bytes)`
    """
    ct = (content_type or "").strip()
    if "multipart/form-data" not in ct.lower() or "boundary=" not in ct.lower():
        raise AudioValidationError("Expected Content-Type: multipart/form-data with boundary")

    raw_mime = f"Content-Type: {ct}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    msg = BytesParser(policy=_email_default_policy).parsebytes(raw_mime)
    if not msg.is_multipart():
        raise AudioValidationError("Malformed multipart/form-data body")

    fields: Dict[str, str] = {}
    files: Dict[str, Tuple[str, str, bytes]] = {}
    for part in msg.iter_parts():
        disp_name = part.get_param("name", header="content-disposition")
        if not disp_name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is not None:
            part_ct = part.get_content_type() or "application/octet-stream"
            files[str(disp_name)] = (str(filename), str(part_ct), bytes(payload))
        else:
            charset = part.get_content_charset() or "utf-8"
            fields[str(disp_name)] = payload.decode(charset, errors="replace")
    return fields, files


def _audio_format_from_filename_or_ct(filename: str, content_type: str) -> str:
    ext = os.path.splitext(filename or "")[1].lstrip(".").lower()
    if ext:
        return ext
    ct = (content_type or "").split(";", 1)[0].strip().lower()
    if ct.startswith("audio/"):
        sub = ct.split("/", 1)[1]
        return "mp3" if sub == "mpeg" else sub
    return "wav"


class SttBackend:
    """Speech-to-Text adapter supporting `whisper-cli`, `faster_whisper`, or 501 fallback."""

    def __init__(
        self,
        *,
        whisper_bin: Optional[str] = None,
        whisper_model: Optional[str] = None,
        shm_dir: str = SHM_DIR,
    ) -> None:
        self._whisper_bin = whisper_bin
        self._whisper_model = whisper_model
        self._shm_dir = shm_dir
        self._fw_model: Any = None

    def _resolve_whisper_cli(self) -> Tuple[Optional[str], Optional[str]]:
        raw_bin = self._whisper_bin or os.environ.get("ZAKO_WHISPER_BIN") or ""
        bin_path = raw_bin.strip() if raw_bin.strip() else (shutil.which("whisper-cli") or shutil.which("whisper-cpp"))
        if bin_path and not (os.path.isfile(bin_path) and os.access(bin_path, os.X_OK)):
            bin_path = shutil.which(bin_path)
        raw_model = self._whisper_model or os.environ.get("ZAKO_WHISPER_MODEL") or ""
        model_path = raw_model.strip() if raw_model.strip() and os.path.isfile(raw_model.strip()) else None
        return bin_path, model_path

    @staticmethod
    def _has_faster_whisper() -> bool:
        try:
            import faster_whisper  # type: ignore[import-not-found]  # noqa: F401
            return True
        except Exception:
            return False

    def is_available(self) -> bool:
        bin_path, model_path = self._resolve_whisper_cli()
        if bin_path and model_path:
            return True
        return self._has_faster_whisper()

    def _make_shm_temp(self, suffix: str, data: bytes) -> str:
        target_dir = self._shm_dir if os.path.isdir(self._shm_dir) else None
        fd, path = tempfile.mkstemp(prefix="zako_stt_", suffix=suffix, dir=target_dir)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
        except Exception:
            try:
                os.unlink(path)
            except OSError:
                pass
            raise
        return path

    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        audio_format: str = "wav",
        language: Optional[str] = None,
        model: Optional[str] = None,
    ) -> TranscriptionResult:
        if not audio_bytes:
            raise AudioValidationError("Audio payload is empty")
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            raise AudioValidationError(f"Audio payload exceeds {MAX_AUDIO_BYTES // (1024 * 1024)} MiB limit")

        fmt = (audio_format or "wav").strip().lower().lstrip(".")
        wav_meta: Optional[Dict[str, Any]] = None
        if fmt == "wav":
            wav_meta = validate_wav_bytes(audio_bytes)

        bin_path, model_path = self._resolve_whisper_cli()
        if bin_path and model_path:
            return self._transcribe_whisper_cli(
                bin_path,
                model_path,
                audio_bytes,
                fmt=fmt,
                language=language,
                duration_sec=wav_meta["duration_sec"] if wav_meta else None,
            )

        if self._has_faster_whisper():
            return self._transcribe_faster_whisper(
                audio_bytes,
                fmt=fmt,
                language=language,
                model=model,
                duration_sec=wav_meta["duration_sec"] if wav_meta else None,
            )

        raise SttUnavailableError(
            "Audio transcription is not configured on this server. "
            "Set ZAKO_WHISPER_BIN=/path/to/whisper-cli and ZAKO_WHISPER_MODEL=/path/to/ggml-model.bin, "
            "or install faster-whisper in the server virtualenv."
        )

    def _transcribe_whisper_cli(
        self,
        bin_path: str,
        model_path: str,
        audio_bytes: bytes,
        *,
        fmt: str,
        language: Optional[str],
        duration_sec: Optional[float],
    ) -> TranscriptionResult:
        tmp_path = self._make_shm_temp(f".{fmt or 'wav'}", audio_bytes)
        env = dict(os.environ)
        env.setdefault("OMP_NUM_THREADS", "4")
        env["TMPDIR"] = self._shm_dir if os.path.isdir(self._shm_dir) else env.get("TMPDIR", "/tmp")
        cmd = [bin_path, "-m", model_path, "-f", tmp_path, "-nt", "-t", "4"]
        if language:
            cmd.extend(["-l", str(language).strip()])
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=120,
                env=env,
                check=False,
            )
            if proc.returncode != 0:
                err_tail = (proc.stderr or proc.stdout or "").strip()[-300:]
                raise RuntimeError(f"whisper-cli failed (rc={proc.returncode}): {err_tail}")
            text = " ".join(line.strip() for line in (proc.stdout or "").splitlines() if line.strip())
            return TranscriptionResult(
                text=text,
                language=language,
                duration_sec=duration_sec,
                backend="whisper-cli",
            )
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def _transcribe_faster_whisper(
        self,
        audio_bytes: bytes,
        *,
        fmt: str,
        language: Optional[str],
        model: Optional[str],
        duration_sec: Optional[float],
    ) -> TranscriptionResult:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        tmp_path = self._make_shm_temp(f".{fmt or 'wav'}", audio_bytes)
        try:
            if self._fw_model is None:
                model_name = (
                    os.environ.get("ZAKO_WHISPER_MODEL")
                    or model
                    or "base"
                )
                self._fw_model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=4)
            segments, info = self._fw_model.transcribe(tmp_path, language=language or None)
            text = " ".join(seg.text.strip() for seg in segments if getattr(seg, "text", "").strip())
            det_lang = language or getattr(info, "language", None)
            det_dur = duration_sec if duration_sec is not None else getattr(info, "duration", None)
            return TranscriptionResult(
                text=text,
                language=det_lang,
                duration_sec=det_dur,
                backend="faster_whisper",
            )
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


_DEFAULT_STT_BACKEND = SttBackend()


def get_default_stt_backend() -> SttBackend:
    return _DEFAULT_STT_BACKEND


def set_default_stt_backend(backend: SttBackend) -> None:
    global _DEFAULT_STT_BACKEND
    _DEFAULT_STT_BACKEND = backend


def transcribe_audio_request(
    content_type: str,
    body: bytes,
    *,
    backend: Optional[SttBackend] = None,
) -> Tuple[str, TranscriptionResult]:
    """Parse multipart `/v1/audio/transcriptions` request and transcribe.

    Returns `(response_format, TranscriptionResult)`.
    """
    fields, files = parse_multipart_form_data(content_type, body)
    if "file" not in files:
        raise AudioValidationError("Missing required multipart field `file`")
    filename, file_ct, audio_bytes = files["file"]
    audio_fmt = _audio_format_from_filename_or_ct(filename, file_ct)
    language = (fields.get("language") or "").strip() or None
    model = (fields.get("model") or "").strip() or None
    response_format = (fields.get("response_format") or "json").strip().lower()
    if response_format not in ("json", "text"):
        raise AudioValidationError(
            f"Unsupported `response_format`: {response_format!r} (expected 'json' or 'text')"
        )
    stt = backend or get_default_stt_backend()
    result = stt.transcribe(
        audio_bytes,
        audio_format=audio_fmt,
        language=language,
        model=model,
    )
    return response_format, result
