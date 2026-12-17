"""Model runtime lifecycle, admission control, sampling and model pool routing."""
from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import model_registry as _model_registry
import zako_serving.model_configs as _model_configs
from .configuration import (
    DEFAULT_THINKING_TOKEN_BUDGET,
    resolve_default_thinking_token_budget,
)
from .conversation import (
    STOP_TOKEN_EOS, STOP_TOKEN_IM_END, TOK_THINK_END, TOK_THINK_START,
    TOK_TOOL_CALL_END, TOK_TOOL_CALL_START, normalize_messages_for_qwen4,
)
from .native import (
    EngineWorker,
    _current_rss_mib,
    _extract_kv_mode_from_cmd,
    _extract_max_slots_from_cmd,
    _extract_weight_paths_from_cmd,
    _has_audio_in_vision_cmd,
    _has_vision_flag_in_cmd,
    evict_page_cache,
)
import importlib as _importlib

_SERVING_PKG = __package__ or 'zako_serving'
_mm = _importlib.import_module('.multimodal', _SERVING_PKG)
_stt_mod = _importlib.import_module('.stt', _SERVING_PKG)
GEMMA4_BOI_TOKEN_ID = _mm.GEMMA4_BOI_TOKEN_ID
GEMMA4_IMAGE_SOFT_TOKEN_ID = _mm.GEMMA4_IMAGE_SOFT_TOKEN_ID
GEMMA4_EOI_TOKEN_ID = _mm.GEMMA4_EOI_TOKEN_ID
IMAGE_PLACEHOLDER_STR = _mm.IMAGE_PLACEHOLDER_STR
GEMMA4_BOA_TOKEN_ID = _mm.GEMMA4_BOA_TOKEN_ID
GEMMA4_AUDIO_SOFT_TOKEN_ID = _mm.GEMMA4_AUDIO_SOFT_TOKEN_ID
GEMMA4_EOA_TOKEN_ID = _mm.GEMMA4_EOA_TOKEN_ID
AUDIO_PLACEHOLDER_STR = _mm.AUDIO_PLACEHOLDER_STR
VisionShmHandle = _mm.VisionShmHandle
AudioShmHandle = _mm.AudioShmHandle
VisionUnsupportedError = _mm.VisionUnsupportedError
expand_image_tokens = _mm.expand_image_tokens
expand_audio_tokens = _mm.expand_audio_tokens
extract_multimodal_from_messages = _mm.extract_multimodal_from_messages
has_multimodal_blocks = _mm.has_multimodal_blocks
preprocess_gemma4_image = _mm.preprocess_gemma4_image
preprocess_gemma4_audio_wav = _mm.preprocess_gemma4_audio_wav
write_vision_shm = _mm.write_vision_shm
write_audio_shm = _mm.write_audio_shm
SttBackend = _stt_mod.SttBackend
get_default_stt_backend = _stt_mod.get_default_stt_backend
from .telemetry import PrefixCacheTracker


QWEN4_THINKING_SAMPLING: Dict[str, Any] = dict(_model_registry.QWEN4_THINKING_SAMPLING)
QWEN4_NON_THINKING_SAMPLING: Dict[str, Any] = dict(_model_registry.QWEN4_NON_THINKING_SAMPLING)
GEMMA4_DEFAULT_SAMPLING: Dict[str, Any] = dict(_model_registry.GEMMA4_DEFAULT_SAMPLING)
GREEDY_SAMPLING: Dict[str, Any] = dict(_model_registry.GREEDY_SAMPLING)
EFFORT_ALIASES: Dict[str, str] = {
    "off": "off",
    "none": "off",
    "disabled": "off",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}
GEMMA4_EFFORT_THINK_BUDGETS: Dict[str, int] = {
    "off": 0,
    "low": 512,
    "medium": 2048,
    "high": 8192,
    "xhigh": 0,
}


def clamp_think_budget_headroom(budget: int, max_tokens: int) -> int:
    """Clamp effective think_budget so thinking always leaves answer headroom below max_tokens."""
    if max_tokens <= 256:
        return budget
    headroom_cap = max(1, max_tokens - max(256, max_tokens // 5))
    if budget == 0:
        return headroom_cap
    return min(budget, headroom_cap)


CONTEXT_SAFETY_MARGIN = 16


def parse_bool_flag(value: Any, default: bool = False) -> bool:
    """Strictly parse boolean flags so string 'false'/'0'/'no'/'off' never become True."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("0", "false", "no", "off", ""):
            return False
        if norm in ("1", "true", "yes", "on"):
            return True
    return bool(value)


class ServerOverloadedError(RuntimeError):
    """Raised when the bounded request queue is saturated (HTTP 429)."""


class ServiceUnavailableError(RuntimeError):
    """Raised when the server or engine is shutting down or unavailable (HTTP 503)."""


class ModelBusyError(ServiceUnavailableError):
    """Raised when host VRAM budget cannot be freed because loaded models are active or pinned (HTTP 503)."""


class ContextOverflowError(ValueError):
    """Structured OpenAI-compatible context_length_exceeded domain error (HTTP 400)."""

    http_status: int = 400
    err_type: str = "invalid_request_error"
    code: str = "context_length_exceeded"

    def __init__(
        self,
        prompt_tokens: int,
        max_context_tokens: int,
        *,
        usable_context_tokens: Optional[int] = None,
        param: str = "messages",
        message: Optional[str] = None,
    ) -> None:
        self.prompt_tokens = int(prompt_tokens)
        self.max_context_tokens = int(max_context_tokens)
        self.usable_context_tokens = (
            int(usable_context_tokens)
            if usable_context_tokens is not None
            else self.max_context_tokens
        )
        self.param = str(param or "messages")
        if message is None:
            if self.usable_context_tokens < self.max_context_tokens:
                message = (
                    f"This model's maximum context length is {self.max_context_tokens} tokens "
                    f"({self.usable_context_tokens} usable), however your messages resulted in "
                    f"{self.prompt_tokens} tokens."
                )
            else:
                message = (
                    f"This model's maximum context length is {self.max_context_tokens} tokens, "
                    f"however your messages resulted in {self.prompt_tokens} tokens."
                )
        super().__init__(message)

    def to_openai_error(self, *, param: Optional[str] = None) -> Dict[str, Any]:
        return {
            "error": {
                "message": str(self),
                "type": self.err_type,
                "param": param or self.param,
                "code": self.code,
                "prompt_tokens": self.prompt_tokens,
                "max_context_tokens": self.max_context_tokens,
            }
        }


@dataclass(frozen=True, slots=True)
class ContextBudgetResult:
    """Immutable O(1) result of evaluating a request against a model context budget."""

    prompt_tokens: int
    max_context_tokens: Optional[int]
    usable_context_tokens: Optional[int]
    available_completion_tokens: int
    effective_max_tokens: int
    fits: bool


@dataclass(frozen=True, slots=True)
class VramFitResult:
    """Immutable O(1) result of fitting a requested context length into available VRAM."""

    requested_max_seq: int
    fitted_max_seq: int
    available_vram_mib: float
    raw_max_tokens: int
    clamped: bool
    insufficient_vram: bool


class VramContextFitter:
    """O(1) arithmetic context-length fitter for tight-VRAM GPUs (--fit / fit_vram)."""

    ALIGN_TOKENS: int = 4096
    MIN_POW2_TOKENS: int = 512

    @classmethod
    def fit(
        cls,
        requested_max_seq: int,
        free_vram_mib: float,
        weights_mib: float,
        kv_bytes_per_token: float,
        headroom_mib: float = 1024.0,
    ) -> VramFitResult:
        req = int(requested_max_seq)
        avail_mib = float(free_vram_mib) - float(weights_mib) - float(headroom_mib)
        kv_bpt = float(kv_bytes_per_token)
        if req <= 0 or avail_mib <= 0.0 or kv_bpt <= 0.0:
            return VramFitResult(
                requested_max_seq=max(0, req),
                fitted_max_seq=0,
                available_vram_mib=avail_mib,
                raw_max_tokens=0,
                clamped=req > 0,
                insufficient_vram=True,
            )

        raw_tokens = int((avail_mib * 1048576.0) // kv_bpt)
        if raw_tokens >= req:
            return VramFitResult(
                requested_max_seq=req,
                fitted_max_seq=req,
                available_vram_mib=avail_mib,
                raw_max_tokens=raw_tokens,
                clamped=False,
                insufficient_vram=False,
            )

        if raw_tokens >= cls.ALIGN_TOKENS:
            fitted = (raw_tokens // cls.ALIGN_TOKENS) * cls.ALIGN_TOKENS
        elif raw_tokens >= cls.MIN_POW2_TOKENS:
            fitted = 1 << (raw_tokens.bit_length() - 1)
        else:
            return VramFitResult(
                requested_max_seq=req,
                fitted_max_seq=0,
                available_vram_mib=avail_mib,
                raw_max_tokens=raw_tokens,
                clamped=True,
                insufficient_vram=True,
            )

        return VramFitResult(
            requested_max_seq=req,
            fitted_max_seq=fitted,
            available_vram_mib=avail_mib,
            raw_max_tokens=raw_tokens,
            clamped=fitted < req,
            insufficient_vram=False,
        )


def fit_context_to_vram(
    requested_max_seq: int,
    free_vram_mib: float,
    weights_mib: float,
    kv_bytes_per_token: float,
    headroom_mib: float = 1024.0,
) -> int:
    """Return the largest safe 4096-aligned / power-of-two context length <= requested_max_seq.

    Runs in strict O(1) arithmetic time. Returns 0 if available VRAM cannot hold
    weights + headroom + minimum context.
    """
    return VramContextFitter.fit(
        requested_max_seq=requested_max_seq,
        free_vram_mib=free_vram_mib,
        weights_mib=weights_mib,
        kv_bytes_per_token=kv_bytes_per_token,
        headroom_mib=headroom_mib,
    ).fitted_max_seq


def _has_fit_flag_in_cmd(cmd: Sequence[Any]) -> bool:
    for tok in (cmd or ()):
        s = str(tok).strip()
        if s in ("--fit", "--fit-vram"):
            return True
    return False


def _extract_vram_target_mib_from_cmd(cmd: Sequence[Any]) -> float:
    tokens = [str(x) for x in (cmd or ())]
    for idx, tok in enumerate(tokens):
        if tok == "--vram-target-mib" and idx + 1 < len(tokens):
            try:
                val = float(tokens[idx + 1])
                return val if val > 0.0 else 0.0
            except (TypeError, ValueError):
                return 0.0
        if tok.startswith("--vram-target-mib="):
            try:
                val = float(tok.split("=", 1)[1])
                return val if val > 0.0 else 0.0
            except (TypeError, ValueError):
                return 0.0
    return 0.0


def parse_response_format(body: Dict[str, Any]) -> Dict[str, Any]:
    """Parse OpenAI `response_format` (`text`, `json_object`, `json_schema`).

    Returns a normalized dict:
      {
        "grammar_mode": "none" | "json_object" | "json_value",
        "schema_keys": List[str],
        "schema_prompt": Optional[str],
        "schema_name": Optional[str],
      }
    """
    rf = body.get("response_format")
    if rf is None:
        return {
            "grammar_mode": "none",
            "schema_keys": [],
            "schema_prompt": None,
            "schema_name": None,
        }
    if not isinstance(rf, dict):
        raise ValueError("`response_format` must be a JSON object")

    rf_type = str(rf.get("type") or "").strip().lower()
    if rf_type in ("", "text"):
        return {
            "grammar_mode": "none",
            "schema_keys": [],
            "schema_prompt": None,
            "schema_name": None,
        }
    if rf_type == "json_object":
        return {
            "grammar_mode": "json_object",
            "schema_keys": [],
            "schema_prompt": None,
            "schema_name": None,
        }
    if rf_type == "json_schema":
        js = rf.get("json_schema")
        if not isinstance(js, dict):
            raise ValueError("`response_format.json_schema` must be a JSON object")
        schema = js.get("schema") if isinstance(js.get("schema"), dict) else js
        if not isinstance(schema, dict) or not schema:
            raise ValueError("`response_format.json_schema.schema` must be a non-empty JSON object")
        schema_name = str(js.get("name") or "").strip() or None
        schema_type = str(schema.get("type") or "").strip().lower()
        grammar_mode = (
            "json_object"
            if (schema_type in ("", "object") or isinstance(schema.get("properties"), dict))
            else "json_value"
        )
        schema_keys: List[str] = []
        props = schema.get("properties")
        if isinstance(props, dict):
            for k in props.keys():
                if isinstance(k, str):
                    ks = k.strip()
                    if ks and not any(ch in ks for ch in (",", "=", " ", "\t", "\n", "\r")):
                        schema_keys.append(ks)
        compact_schema = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        name_prefix = f" ({schema_name})" if schema_name else ""
        schema_prompt = (
            f"Respond strictly with valid JSON matching this schema{name_prefix}: {compact_schema}"
        )
        return {
            "grammar_mode": grammar_mode,
            "schema_keys": schema_keys,
            "schema_prompt": schema_prompt,
            "schema_name": schema_name,
        }
    raise ValueError(
        f"Unsupported `response_format.type`: {rf_type!r} (expected 'text', 'json_object', or 'json_schema')"
    )

class ServerContext:
    def __init__(
        self,
        worker: EngineWorker,
        tokenizer: Any,
        model_id: str,
        default_reasoning_effort: str,
        default_max_tokens: int,
        backend_desc: str,
        default_sampling: Optional[Dict[str, Any]] = None,
        sampling_preset: str = "qwen4",
        max_queue: int = 16,
        max_seq: Optional[int] = None,
        max_slots: Optional[int] = None,
        kv_mode: Optional[str] = None,
        context_safety_margin: int = CONTEXT_SAFETY_MARGIN,
        model_aliases: Optional[List[str]] = None,
        resolved_track: Optional[str] = None,
        resolved_family: Optional[str] = None,
        resolved_weight_format: Optional[str] = None,
        idle_timeout_sec: float = 0.0,
        lazy_load: bool = False,
        pin: bool = False,
        evict_paths: Optional[List[str]] = None,
        max_memory_gib: float = 0.0,
        default_thinking_token_budget: Optional[int] = None,
        vram_target_mib: float = 0.0,
        fit_vram: bool = False,
        free_vram_mib: Optional[float] = None,
        weights_mib: Optional[float] = None,
        kv_bytes_per_token: Optional[float] = None,
        vram_headroom_mib: float = 1024.0,
        supports_vision: Optional[bool] = None,
        supports_audio: Optional[bool] = None,
    ):
        self.worker = worker
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.model_aliases: List[str] = list(model_aliases or [])
        self.resolved_track = resolved_track
        self.resolved_family = resolved_family
        self.resolved_weight_format = resolved_weight_format
        self.default_reasoning_effort = default_reasoning_effort
        self.default_max_tokens = default_max_tokens
        if default_thinking_token_budget is None:
            self.default_thinking_token_budget = resolve_default_thinking_token_budget()
        else:
            self.default_thinking_token_budget = max(0, int(default_thinking_token_budget))
        self.backend_desc = backend_desc
        self.sampling_preset = sampling_preset
        self.default_sampling: Dict[str, Any] = {
            k: v for k, v in (default_sampling or {}).items() if v is not None
        }
        self.max_queue = max(0, int(max_queue))
        cmd_slots = _extract_max_slots_from_cmd(getattr(worker, "cmd", ()))
        if getattr(worker, "batch_mode", False):
            worker_slots = getattr(worker, "execution_slots", None)
            if isinstance(worker_slots, int) and not isinstance(worker_slots, bool) and worker_slots > 0:
                resolved_slots = worker_slots
            elif cmd_slots is not None:
                resolved_slots = cmd_slots
            elif max_slots is not None and not isinstance(max_slots, bool) and int(max_slots) > 0:
                resolved_slots = int(max_slots)
            else:
                worker_inflight = getattr(worker, "max_inflight", None)
                if (
                    isinstance(worker_inflight, int)
                    and not isinstance(worker_inflight, bool)
                    and worker_inflight > 0
                ):
                    resolved_slots = worker_inflight
                else:
                    resolved_slots = 1
        else:
            resolved_slots = 1
        self.execution_slots = resolved_slots
        self.max_concurrent = resolved_slots
        cmd_kv = _extract_kv_mode_from_cmd(getattr(worker, "cmd", ()))
        raw_kv = kv_mode or getattr(worker, "kv_mode", None) or cmd_kv
        self.kv_mode: Optional[str] = str(raw_kv).strip().lower() if raw_kv else None
        self.max_seq = int(max_seq) if max_seq is not None and int(max_seq) > 0 else None
        self.max_memory_gib: float = max(
            0.0,
            float(
                max_memory_gib
                if max_memory_gib is not None and float(max_memory_gib) > 0.0
                else getattr(worker, "max_memory_gib", 0.0) or 0.0
            ),
        )
        raw_vram_mib = (
            float(vram_target_mib)
            if vram_target_mib is not None and float(vram_target_mib) > 0.0
            else _extract_vram_target_mib_from_cmd(getattr(worker, "cmd", ()))
        )
        self.vram_target_mib: float = max(0.0, raw_vram_mib)
        self.fit_vram: bool = parse_bool_flag(fit_vram, False) or _has_fit_flag_in_cmd(getattr(worker, "cmd", ()))
        self.supports_vision: bool = (
            bool(supports_vision)
            if supports_vision is not None
            else bool(
                getattr(worker, "supports_vision", False)
                or _has_vision_flag_in_cmd(getattr(worker, "cmd", ()))
            )
        )
        self.supports_audio: bool = (
            bool(supports_audio)
            if supports_audio is not None
            else bool(
                getattr(worker, "supports_audio", False)
                or _has_audio_in_vision_cmd(getattr(worker, "cmd", ()))
            )
        )
        if (
            self.fit_vram
            and self.max_seq is not None
            and free_vram_mib is not None
            and weights_mib is not None
            and kv_bytes_per_token is not None
        ):
            fitted_seq = fit_context_to_vram(
                requested_max_seq=self.max_seq,
                free_vram_mib=float(free_vram_mib),
                weights_mib=float(weights_mib),
                kv_bytes_per_token=float(kv_bytes_per_token),
                headroom_mib=float(vram_headroom_mib),
            )
            if fitted_seq > 0:
                self.max_seq = fitted_seq
        self._router_load_lock: Optional[threading.Lock] = None
        self._before_load_hook: Optional[Callable[["ServerContext"], None]] = None
        self.context_safety_margin = max(0, int(context_safety_margin))
        self.pin = parse_bool_flag(pin, False)
        self.idle_timeout_sec = max(0.0, float(idle_timeout_sec or 0.0))
        self.lazy_load = False if self.pin else parse_bool_flag(lazy_load, False)
        self.evict_paths: List[str] = (
            list(evict_paths)
            if evict_paths is not None
            else _extract_weight_paths_from_cmd(getattr(worker, "cmd", ()))
        )
        self.page_cache_evictions: int = 0

        # Lock ordering invariant: whenever both locks are needed, ALWAYS acquire
        # _lifecycle_lock before _req_lock (never _req_lock -> _lifecycle_lock).
        self._req_lock = threading.Lock()
        self._req_cond = threading.Condition(self._req_lock)
        self._active_requests = 0
        self._queued_requests = 0
        self._requests_total = 0
        self._requests_cancelled = 0
        self._shutting_down = False

        # Dynamic allocation / scale-to-zero lifecycle state
        self._lifecycle_lock = threading.Lock()
        self._lifecycle_cond = threading.Condition(self._lifecycle_lock)
        initially_ready = worker.is_ready() if hasattr(worker, "is_ready") else True
        self.engine_state: str = "loaded" if initially_ready else "unloaded"
        self._unloading: bool = False
        self._intentionally_unloaded: bool = self.lazy_load and not initially_ready
        self.last_activity_monotonic: float = time.monotonic()
        self.load_count: int = 1 if initially_ready else 0
        self.unload_count: int = 0
        self._watchdog_stop_ev = threading.Event()
        self._watchdog_wake_ev = threading.Event()
        self._watchdog_thread: Optional[threading.Thread] = None

        # Multi-session prompt prefix-cache telemetry & LRU tracker
        _pc_enabled = (os.environ.get("ZAKO_PREFIX_CACHE") or "1").strip().lower() not in ("0", "false", "no", "off")
        _pc_sessions_raw = (os.environ.get("ZAKO_PREFIX_CACHE_SESSIONS") or "8").strip()
        try:
            _pc_sessions = max(0, int(_pc_sessions_raw))
        except ValueError:
            _pc_sessions = 8
        self.prefix_cache = PrefixCacheTracker(
            max_entries=_pc_sessions,
            min_prefix_tokens=1,
            enabled=_pc_enabled,
        )

        # Resolve special token IDs dynamically from tokenizer (Qwen4 or Gemma 4)
        def tok_id(tok_str: str, fallback: int) -> int:
            v = tokenizer.convert_tokens_to_ids(tok_str)
            return int(v) if isinstance(v, int) and v >= 0 else fallback

        self._is_gemma4 = (
            resolved_family == _model_registry.FAMILY_GEMMA4
            or (tok_id("<turn|>", -1) >= 0 and tok_id("<|im_end|>", -1) < 0)
        )
        if self._is_gemma4:
            self.id_im_end = tok_id("<turn|>", 106)
            self.id_eos = tok_id("<eos>", 1)
            self.id_think_start = tok_id("<|channel>", 100)
            self.id_think_end = tok_id("<channel|>", 101)
            self.id_tc_start = tok_id("<|tool_call>", 48)
            self.id_tc_end = tok_id("<tool_call|>", 49)
        else:
            self.id_im_end = tok_id("<|im_end|>", STOP_TOKEN_IM_END)
            self.id_eos = tok_id("<|endoftext|>", STOP_TOKEN_EOS)
            self.id_think_start = tok_id("<think>", TOK_THINK_START)
            self.id_think_end = tok_id("</think>", TOK_THINK_END)
            self.id_tc_start = tok_id("<tool_call>", TOK_TOOL_CALL_START)
            self.id_tc_end = tok_id("</tool_call>", TOK_TOOL_CALL_END)
        if self._is_gemma4:
            self.stop_ids = sorted({self.id_im_end, self.id_eos})
        else:
            # Drop STOP_TOKEN_EOS (<|endoftext|>) for Qwen4 so premature EOS does not truncate responses.
            self.stop_ids = [self.id_im_end]

        if self.idle_timeout_sec > 0.0 and not self.pin:
            self._ensure_watchdog_started_locked()

    @property
    def active_requests(self) -> int:
        with self._req_lock:
            return self._active_requests

    @property
    def engine_loaded(self) -> bool:
        with self._lifecycle_lock:
            if self.engine_state != "loaded":
                return False
        return bool(self.worker.is_ready()) if hasattr(self.worker, "is_ready") else True

    @property
    def last_used_time(self) -> float:
        with self._lifecycle_lock:
            return self.last_activity_monotonic

    @last_used_time.setter
    def last_used_time(self, value: float) -> None:
        with self._lifecycle_lock:
            self.last_activity_monotonic = float(value)

    def ensure_engine_loaded(self) -> None:
        """Single-flight cold-start: spawns engine subprocess if unloaded, or waits if loading."""
        # Fast path when already loaded and not unloading (no router load lock needed).
        with self._lifecycle_cond:
            if self._shutting_down:
                raise ServiceUnavailableError("Server is shutting down")
            if self.engine_state == "loaded" and not self._unloading:
                worker_ready = self.worker.is_ready() if hasattr(self.worker, "is_ready") else True
                if worker_ready:
                    self.last_activity_monotonic = time.monotonic()
                    return

        router_lock = self._router_load_lock
        before_load = self._before_load_hook
        if router_lock is not None:
            router_lock.acquire()
        try:
            with self._lifecycle_cond:
                while self.engine_state == "loading" or self._unloading:
                    if self._shutting_down:
                        raise ServiceUnavailableError("Server is shutting down")
                    self._lifecycle_cond.wait(timeout=0.5)
                if self._shutting_down:
                    raise ServiceUnavailableError("Server is shutting down")
                worker_ready = self.worker.is_ready() if hasattr(self.worker, "is_ready") else True
                if self.engine_state == "loaded" and worker_ready:
                    self.last_activity_monotonic = time.monotonic()
                    return
                self.engine_state = "loading"
                self._intentionally_unloaded = False

            try:
                if before_load is not None:
                    before_load(self)
                self.worker.start()
            except Exception:
                with self._lifecycle_cond:
                    self.engine_state = "unloaded"
                    self._lifecycle_cond.notify_all()
                raise

            with self._lifecycle_cond:
                self.engine_state = "loaded"
                self.load_count += 1
                self.last_activity_monotonic = time.monotonic()
                self._lifecycle_cond.notify_all()
        finally:
            if router_lock is not None:
                router_lock.release()

    def unload_engine(self, reason: str = "manual", force: bool = False) -> Tuple[bool, str]:
        """Cleanly unload engine subprocess if idle. Returns (ok, status_or_reason)."""
        with self._lifecycle_cond:
            if self.pin and not force and reason != "shutdown":
                return False, f"Model '{self.model_id}' is pinned warm"
            if self.engine_state == "loading":
                return False, "Engine is currently loading"
            if self._unloading:
                return False, "Engine is currently unloading"
            with self._req_lock:
                busy = (self._active_requests > 0 or self._queued_requests > 0)
            if busy:
                return False, "Engine has active requests"
            worker_ready = self.worker.is_ready() if hasattr(self.worker, "is_ready") else False
            if self.engine_state == "unloaded" and not worker_ready:
                self._intentionally_unloaded = True
                return True, "already_unloaded"
            self._unloading = True

        evicted = 0
        try:
            print(f"[serve] Unloading engine '{self.model_id}' (reason={reason})...", flush=True)
            self.worker.stop()
            self.prefix_cache.invalidate()
            if self.evict_paths:
                evicted = evict_page_cache(self.evict_paths)
        finally:
            with self._lifecycle_cond:
                self._unloading = False
                self.engine_state = "unloaded"
                self.unload_count += 1
                self.page_cache_evictions += evicted
                self._intentionally_unloaded = True
                self._lifecycle_cond.notify_all()
        return True, "unloaded"

    def _ensure_watchdog_started_locked(self) -> None:
        """Start or wake the background idle-reaper thread (caller holds _lifecycle_lock or __init__)."""
        if self._shutting_down:
            return
        if self.idle_timeout_sec <= 0.0 or self.pin:
            self._watchdog_wake_ev.set()
            return
        if self._watchdog_thread is None or not self._watchdog_thread.is_alive():
            self._watchdog_stop_ev.clear()
            self._watchdog_wake_ev.clear()
            self._watchdog_thread = threading.Thread(
                target=self._idle_watchdog_loop,
                name=f"zako-idle-watchdog-{self.model_id}",
                daemon=True,
            )
            self._watchdog_thread.start()
        else:
            self._watchdog_wake_ev.set()

    def update_lifecycle_policy(
        self,
        *,
        pin: Optional[bool] = None,
        idle_timeout_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Dynamically update residency policy (pin / keep_hot and idle_timeout_sec) at runtime."""
        with self._lifecycle_cond:
            if pin is not None:
                self.pin = parse_bool_flag(pin, self.pin)
                if self.pin:
                    self.lazy_load = False
            if idle_timeout_sec is not None:
                self.idle_timeout_sec = max(0.0, float(idle_timeout_sec or 0.0))
            self._ensure_watchdog_started_locked()
        return self.lifecycle_snapshot()

    def _idle_watchdog_loop(self) -> None:
        while not self._watchdog_stop_ev.is_set():
            with self._lifecycle_cond:
                if self._shutting_down:
                    return
                timeout_s = self.idle_timeout_sec
                pinned = self.pin
            poll_interval = 0.5 if (pinned or timeout_s <= 0.0) else min(1.0, max(0.02, timeout_s / 4.0))
            self._watchdog_wake_ev.wait(timeout=poll_interval)
            self._watchdog_wake_ev.clear()
            if self._watchdog_stop_ev.is_set():
                return
            should_unload = False
            unload_timeout_s = 0.0
            with self._lifecycle_cond:
                if self._shutting_down:
                    return
                if not self.pin and self.idle_timeout_sec > 0.0 and self.engine_state == "loaded" and not self._unloading:
                    with self._req_lock:
                        busy = (self._active_requests > 0 or self._queued_requests > 0)
                    if not busy:
                        idle_for = time.monotonic() - self.last_activity_monotonic
                        if idle_for >= self.idle_timeout_sec:
                            self._unloading = True
                            should_unload = True
                            unload_timeout_s = self.idle_timeout_sec
            if should_unload:
                evicted = 0
                try:
                    print(
                        f"[serve] Idle timeout ({unload_timeout_s:.2f}s) reached for '{self.model_id}'; unloading engine...",
                        flush=True,
                    )
                    self.worker.stop()
                    self.prefix_cache.invalidate()
                    if self.evict_paths:
                        evicted = evict_page_cache(self.evict_paths)
                finally:
                    with self._lifecycle_cond:
                        self._unloading = False
                        self.engine_state = "unloaded"
                        self.unload_count += 1
                        self.page_cache_evictions += evicted
                        self._intentionally_unloaded = True
                        self._lifecycle_cond.notify_all()

    def acquire_slot(self, timeout_s: Optional[float] = None) -> None:
        with self._req_cond:
            if self._shutting_down:
                raise ServiceUnavailableError("Server is shutting down")
            if self._active_requests < self.max_concurrent:
                self._active_requests += 1
                self._requests_total += 1
            else:
                if self._queued_requests >= self.max_queue:
                    raise ServerOverloadedError(
                        f"Server overloaded: {self._active_requests} active, "
                        f"{self._queued_requests}/{self.max_queue} queued requests"
                    )
                self._queued_requests += 1
                try:
                    deadline = (time.monotonic() + timeout_s) if timeout_s is not None else None
                    while self._active_requests >= self.max_concurrent:
                        if self._shutting_down:
                            raise ServiceUnavailableError("Server is shutting down")
                        if deadline is not None:
                            rem = deadline - time.monotonic()
                            if rem <= 0:
                                raise ServerOverloadedError("Request timed out waiting in queue")
                            self._req_cond.wait(timeout=rem)
                        else:
                            self._req_cond.wait(timeout=0.5)
                    self._active_requests += 1
                    self._requests_total += 1
                finally:
                    self._queued_requests -= 1

        try:
            self.ensure_engine_loaded()
        except Exception:
            with self._req_cond:
                if self._active_requests > 0:
                    self._active_requests -= 1
                self._req_cond.notify()
            raise

    def release_slot(self) -> None:
        with self._lifecycle_lock:
            self.last_activity_monotonic = time.monotonic()
        with self._req_cond:
            if self._active_requests > 0:
                self._active_requests -= 1
            self._req_cond.notify()

    def begin_shutdown(self) -> None:
        self._watchdog_stop_ev.set()
        self._watchdog_wake_ev.set()
        with self._lifecycle_cond:
            self._shutting_down = True
            self._lifecycle_cond.notify_all()
        with self._req_cond:
            self._shutting_down = True
            self._req_cond.notify_all()
        wt = self._watchdog_thread
        if wt is not None and wt.is_alive() and wt is not threading.current_thread():
            wt.join(timeout=2.0)

    def record_cancelled(self) -> None:
        with self._req_lock:
            self._requests_cancelled += 1

    def queue_stats(self) -> Dict[str, int]:
        with self._req_lock:
            return {
                "active_requests": self._active_requests,
                "queued_requests": self._queued_requests,
                "requests_active": self._active_requests,
                "queue_depth": self._queued_requests,
                "requests_total": self._requests_total,
                "requests_cancelled": self._requests_cancelled,
                "execution_slots": self.execution_slots,
                "max_concurrent": self.max_concurrent,
                "max_queue": self.max_queue,
            }

    def lifecycle_snapshot(self) -> Dict[str, Any]:
        with self._lifecycle_lock:
            state = self.engine_state
            load_count = self.load_count
            unload_count = self.unload_count
            last_act = self.last_activity_monotonic
            intentionally_unloaded = self._intentionally_unloaded
        qstats = self.queue_stats()
        worker_ready = self.worker.is_ready() if hasattr(self.worker, "is_ready") else True
        effective_state = state
        if state == "loaded" and not worker_ready:
            effective_state = "unloaded"
        idle_seconds = 0.0 if qstats["active_requests"] > 0 else round(max(0.0, time.monotonic() - last_act), 3)
        return {
            "engine_state": effective_state,
            "engine_loaded": effective_state == "loaded" and bool(worker_ready),
            "pin": self.pin,
            "idle_timeout_sec": self.idle_timeout_sec,
            "lazy_load": self.lazy_load,
            "idle_seconds": idle_seconds,
            "load_count": load_count,
            "unload_count": unload_count,
            "page_cache_evictions": self.page_cache_evictions,
            "active_requests": qstats["active_requests"],
            "_worker_ready": bool(worker_ready),
            "_intentionally_unloaded": intentionally_unloaded,
            "_qstats": qstats,
        }

    def health_snapshot(self) -> Tuple[int, Dict[str, Any]]:
        lc = self.lifecycle_snapshot()
        worker_ready = lc["_worker_ready"]
        intentionally_unloaded = lc["_intentionally_unloaded"]
        qstats = lc["_qstats"]
        engine_state = lc["engine_state"]
        engine_loaded = lc["engine_loaded"]
        dynamic_mode = self.lazy_load or self.idle_timeout_sec > 0.0 or intentionally_unloaded

        if self._shutting_down:
            ready = False
            backend_status = "shutting_down"
        elif engine_state == "loading":
            ready = True
            backend_status = "loading"
        elif worker_ready:
            ready = True
            backend_status = (
                self.worker.backend_status()
                if hasattr(self.worker, "backend_status")
                else "ready"
            )
        elif dynamic_mode:
            ready = True
            backend_status = "unloaded"
        else:
            ready = False
            backend_status = (
                self.worker.backend_status()
                if hasattr(self.worker, "backend_status")
                else "stopped"
            )

        payload: Dict[str, Any] = {
            "status": "ok" if ready else "unavailable",
            "ready": ready,
            "engine_loaded": engine_loaded,
            "engine_state": engine_state,
            "pin": self.pin,
            "idle_timeout_sec": self.idle_timeout_sec,
            "lazy_load": self.lazy_load,
            "idle_seconds": lc["idle_seconds"],
            "load_count": lc["load_count"],
            "unload_count": lc["unload_count"],
            "page_cache_evictions": lc["page_cache_evictions"],
            "model": self.model_id,
            "backend": self.backend_desc,
            "backend_status": backend_status,
            "rss_mib": _current_rss_mib(),
            "engine_restarts": int(getattr(self.worker, "restarts", 0)),
            "prefix_cache": self.prefix_cache.snapshot(),
            **qstats,
            "max_seq": self.max_seq,
            "max_memory_gib": self.max_memory_gib,
            "max_output_tokens": min(32768, self.default_max_tokens),
            "default_max_tokens": self.default_max_tokens,
            "supports_vision": self.supports_vision,
            "supports_audio": self.supports_audio,
            **({"kv_mode": self.kv_mode} if self.kv_mode else {}),
        }
        radix_snap = self.radix_telemetry_snapshot()
        if radix_snap is not None:
            payload["radix_kv"] = radix_snap
        return (200 if ready else 503), payload

    def radix_telemetry_snapshot(self) -> Optional[Dict[str, Any]]:
        if hasattr(self.worker, "radix_snapshot"):
            try:
                return self.worker.radix_snapshot()
            except Exception:
                return None
        return None

    def peek_radix_telemetry_delta(self) -> Optional[Dict[str, Any]]:
        if hasattr(self.worker, "peek_radix_delta"):
            try:
                return self.worker.peek_radix_delta()
            except Exception:
                return None
        return None

    def ack_radix_telemetry_delta(self, seq: int) -> None:
        if hasattr(self.worker, "ack_radix_delta"):
            try:
                self.worker.ack_radix_delta(seq)
            except Exception:
                pass

    def record_prefix_cache(self, prompt_ids: List[int], stats: Dict[str, Any]) -> int:
        engine_cached = stats.get("cached_tokens") if isinstance(stats, dict) else None
        restarts = int(getattr(self.worker, "restarts", 0))
        return self.prefix_cache.observe(
            prompt_ids,
            engine_cached_tokens=engine_cached,
            worker_restarts=restarts,
        )

    def check_context_budget(self, prompt_len: int, max_tokens: int) -> ContextBudgetResult:
        """Evaluate prompt + completion token budget in O(1) time without mutating state."""
        if prompt_len <= 0:
            raise ValueError("Prompt encoded to zero tokens")
        if self.max_seq is None:
            return ContextBudgetResult(
                prompt_tokens=prompt_len,
                max_context_tokens=None,
                usable_context_tokens=None,
                available_completion_tokens=max_tokens,
                effective_max_tokens=max_tokens,
                fits=True,
            )
        margin = self.context_safety_margin if self.max_seq > self.context_safety_margin else 0
        prompt_limit = self.max_seq - margin
        if prompt_len >= prompt_limit:
            return ContextBudgetResult(
                prompt_tokens=prompt_len,
                max_context_tokens=self.max_seq,
                usable_context_tokens=prompt_limit,
                available_completion_tokens=0,
                effective_max_tokens=0,
                fits=False,
            )
        avail = prompt_limit - prompt_len
        eff = max_tokens if max_tokens < avail else avail
        return ContextBudgetResult(
            prompt_tokens=prompt_len,
            max_context_tokens=self.max_seq,
            usable_context_tokens=prompt_limit,
            available_completion_tokens=avail,
            effective_max_tokens=eff,
            fits=True,
        )

    def validate_prompt_bounds(
        self,
        prompt_len: int,
        max_tokens: int,
        *,
        param: str = "messages",
    ) -> int:
        budget = self.check_context_budget(prompt_len, max_tokens)
        if not budget.fits:
            raise ContextOverflowError(
                prompt_tokens=budget.prompt_tokens,
                max_context_tokens=budget.max_context_tokens or 0,
                usable_context_tokens=budget.usable_context_tokens,
                param=param,
            )
        return budget.effective_max_tokens

    @staticmethod
    def _parse_float(val: Any, name: str) -> float:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"`{name}` must be a number")
        f = float(val)
        if f != f or f in (float("inf"), float("-inf")):
            raise ValueError(f"`{name}` must be finite")
        return f

    @staticmethod
    def _parse_int(val: Any, name: str) -> int:
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"`{name}` must be an integer")
        return int(val)

    def resolve_sampling(
        self,
        body: Dict[str, Any],
        is_thinking: bool = True,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        if self.sampling_preset == "qwen4":
            base = dict(QWEN4_THINKING_SAMPLING if is_thinking else QWEN4_NON_THINKING_SAMPLING)
        elif self.sampling_preset == "gemma4":
            base = dict(GEMMA4_DEFAULT_SAMPLING)
        else:
            base = dict(GREEDY_SAMPLING)
        base.update(self.default_sampling)
        has_temp = ("temperature" in body and body["temperature"] is not None)
        temp = self._parse_float(body["temperature"], "temperature") if has_temp else float(base["temperature"])
        if temp < 0.0:
            raise ValueError("`temperature` must be >= 0")
        if self._is_gemma4:
            effort, enable_thinking, _ = self.resolve_thinking_config(body)
            if enable_thinking is False or effort == "off":
                thinking_active = False
                eff_effort = "off"
            elif enable_thinking is True:
                thinking_active = True
                eff_effort = effort if (effort is not None and effort != "off") else (
                    self.default_reasoning_effort if self.default_reasoning_effort != "off" else "high"
                )
            elif effort is not None:
                thinking_active = True
                eff_effort = effort
            else:
                eff_effort = self.default_reasoning_effort
                thinking_active = eff_effort != "off"
        else:
            thinking_active = bool(is_thinking)
            eff_effort = self.default_reasoning_effort
        raw_think_temp = body.get("think_temperature")
        if raw_think_temp is None and "think_temp" in body:
            raw_think_temp = body.get("think_temp")
        if raw_think_temp is None:
            raw_think_temp = base.get("think_temperature")
        think_temp: Optional[float] = None
        if raw_think_temp is not None:
            think_temp = self._parse_float(raw_think_temp, "think_temperature")
            if think_temp < 0.0:
                raise ValueError("`think_temperature` must be >= 0")
            if not thinking_active:
                think_temp = None
        raw_think_budget = body.get("thinking_token_budget")
        if raw_think_budget is None and "think_budget" in body:
            raw_think_budget = body.get("think_budget")
        if raw_think_budget is None:
            if self._is_gemma4:
                raw_think_budget = GEMMA4_EFFORT_THINK_BUDGETS.get(eff_effort, 8192) if thinking_active else 0
            else:
                raw_think_budget = base.get("thinking_token_budget", self.default_thinking_token_budget)
        thinking_token_budget = self._parse_int(raw_think_budget, "thinking_token_budget")
        if thinking_token_budget < 0:
            raise ValueError("`thinking_token_budget` must be >= 0")
        if not thinking_active:
            thinking_token_budget = 0
        else:
            eff_max_tokens = max_tokens
            if eff_max_tokens is None:
                raw_mt = body.get("max_tokens")
                if raw_mt is None:
                    raw_mt = body.get("max_completion_tokens")
                if isinstance(raw_mt, int) and not isinstance(raw_mt, bool):
                    eff_max_tokens = raw_mt
            if eff_max_tokens is not None and eff_max_tokens > 256:
                thinking_token_budget = clamp_think_budget_headroom(thinking_token_budget, eff_max_tokens)
        raw_seed = body.get("seed")
        seed = self._parse_int(raw_seed, "seed") if raw_seed is not None else None
        rf_cfg = parse_response_format(body)
        grammar_mode = rf_cfg["grammar_mode"]
        schema_keys = rf_cfg["schema_keys"]
        grammar_extra: Dict[str, Any] = {}
        if grammar_mode != "none":
            grammar_extra["grammar_mode"] = grammar_mode
        if schema_keys:
            grammar_extra["schema_keys"] = schema_keys

        # Explicit temperature=0 with no explicit penalties and no think_temperature preserves exact 0-DIFF greedy contract
        explicit_penalties = any(
            body.get(k) is not None for k in ("presence_penalty", "frequency_penalty", "repetition_penalty")
        )
        if has_temp and temp == 0.0 and not explicit_penalties and think_temp is None:
            return dict(
                GREEDY_SAMPLING,
                seed=seed,
                think_temperature=None,
                starts_in_think=bool(is_thinking),
                thinking_token_budget=thinking_token_budget,
                **grammar_extra,
            )
        top_p = self._parse_float(body["top_p"], "top_p") if body.get("top_p") is not None else float(base["top_p"])
        if not (0.0 < top_p <= 1.0):
            raise ValueError("`top_p` must be in (0, 1]")
        top_k = self._parse_int(body["top_k"], "top_k") if body.get("top_k") is not None else int(base["top_k"])
        if top_k < 0:
            raise ValueError("`top_k` must be >= 0")
        min_p = self._parse_float(body["min_p"], "min_p") if body.get("min_p") is not None else float(base.get("min_p", 0.0))
        if not (0.0 <= min_p <= 1.0):
            raise ValueError("`min_p` must be in [0, 1]")
        pres = self._parse_float(body["presence_penalty"], "presence_penalty") if body.get("presence_penalty") is not None else float(base["presence_penalty"])
        freq = self._parse_float(body["frequency_penalty"], "frequency_penalty") if body.get("frequency_penalty") is not None else float(base["frequency_penalty"])
        rep = self._parse_float(body["repetition_penalty"], "repetition_penalty") if body.get("repetition_penalty") is not None else float(base["repetition_penalty"])
        if rep <= 0.0:
            raise ValueError("`repetition_penalty` must be > 0")
        out: Dict[str, Any] = {
            "temperature": temp,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "think_temperature": think_temp,
            "starts_in_think": bool(is_thinking),
            "thinking_token_budget": thinking_token_budget,
            "presence_penalty": pres,
            "frequency_penalty": freq,
            "repetition_penalty": rep,
            "seed": seed,
        }
        out.update(grammar_extra)
        return out

    def resolve_thinking_config(self, body: Dict[str, Any]) -> Tuple[Optional[str], Optional[bool], Optional[bool]]:
        ctk = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
        reasoning_obj = body.get("reasoning") if isinstance(body.get("reasoning"), dict) else {}
        thinking_obj = body.get("thinking") if isinstance(body.get("thinking"), dict) else {}

        raw_effort = (
            body.get("reasoning_effort")
            or reasoning_obj.get("effort")
            or ctk.get("reasoning_effort")
        )
        effort: Optional[str] = None
        if isinstance(raw_effort, str) and raw_effort.strip():
            norm_eff = raw_effort.strip().lower()
            effort = "medium" if (self._is_gemma4 and norm_eff == "medium") else EFFORT_ALIASES.get(norm_eff)

        enable_thinking = ctk.get("enable_thinking")
        if enable_thinking is None and "enable_thinking" in body:
            enable_thinking = body.get("enable_thinking")
        if enable_thinking is None and thinking_obj:
            t_type = str(thinking_obj.get("type", "")).strip().lower()
            if t_type == "disabled":
                enable_thinking = False
            elif t_type in ("enabled", "adaptive"):
                enable_thinking = True

        preserve_thinking = ctk.get("preserve_thinking")
        if preserve_thinking is None and "preserve_thinking" in body:
            preserve_thinking = body.get("preserve_thinking")
        return effort, enable_thinking, preserve_thinking

    def encode_chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        body: Dict[str, Any],
    ) -> Tuple[List[int], bool]:
        """Encode OpenAI chat messages using Qwen4's exact Jinja template. Returns (ids, starts_in_think)."""
        rf_cfg = parse_response_format(body) if isinstance(body, dict) and body.get("response_format") is not None else None
        eff_messages = list(messages)
        if rf_cfg and rf_cfg.get("schema_prompt"):
            schema_instr = str(rf_cfg["schema_prompt"])
            if eff_messages and eff_messages[0].get("role") in ("system", "developer"):
                first = dict(eff_messages[0])
                existing_content = first.get("content")
                if isinstance(existing_content, str):
                    first["content"] = f"{existing_content}\n\n{schema_instr}" if existing_content else schema_instr
                else:
                    eff_messages.insert(0, {"role": "system", "content": schema_instr})
                    first = None
                if first is not None:
                    eff_messages[0] = first
            else:
                eff_messages.insert(0, {"role": "system", "content": schema_instr})

        norm_msgs = normalize_messages_for_qwen4(eff_messages)
        effort, enable_thinking, preserve_thinking = self.resolve_thinking_config(body)

        kwargs: Dict[str, Any] = {
            "add_generation_prompt": True,
            "tokenize": True,
        }
        if tools:
            kwargs["tools"] = tools
        if isinstance(preserve_thinking, bool):
            kwargs["preserve_thinking"] = preserve_thinking

        if self._is_gemma4:
            if enable_thinking is not None:
                kwargs["enable_thinking"] = bool(enable_thinking)
            elif effort is not None:
                kwargs["enable_thinking"] = effort != "off"
            else:
                kwargs["enable_thinking"] = self.default_reasoning_effort != "off"
            # Gemma 4 emits <|channel>thought\n...<channel|> inside generated output.
            starts_in_think = False
        elif enable_thinking is False or effort == "off":
            kwargs["enable_thinking"] = False
            starts_in_think = False
        elif effort in ("xhigh", "high", "medium", "low"):
            kwargs["reasoning_effort"] = "high" if effort == "medium" else effort
            starts_in_think = True
        elif enable_thinking is True:
            kwargs["enable_thinking"] = True
            if self.default_reasoning_effort in ("xhigh", "high", "medium", "low"):
                kwargs["reasoning_effort"] = (
                    "high" if self.default_reasoning_effort == "medium" else self.default_reasoning_effort
                )
            starts_in_think = True
        else:
            if self.default_reasoning_effort == "off":
                kwargs["enable_thinking"] = False
                starts_in_think = False
            else:
                kwargs["reasoning_effort"] = (
                    "high" if self.default_reasoning_effort == "medium" else self.default_reasoning_effort
                )
                starts_in_think = True

        encoded = self.tokenizer.apply_chat_template(norm_msgs, **kwargs)
        # Newer transformers may return BatchEncoding or dict with 'input_ids'
        if hasattr(encoded, "get") and "input_ids" in encoded:
            ids = list(encoded["input_ids"])
        elif isinstance(encoded, dict) and "input_ids" in encoded:
            ids = list(encoded["input_ids"])
        else:
            ids = list(encoded)
        return [int(x) for x in ids], starts_in_think

    def prepare_multimodal_chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        body: Dict[str, Any],
        *,
        stt_backend: Optional[SttBackend] = None,
        return_audio_handle: bool = False,
    ) -> Any:
        """Encode chat messages with optional vision/audio multimodal blocks.

        Text-only requests bypass all multimodal work and return `(ids, starts_in_think, None)`
        (or 4-tuple with `aud_handle=None` when `return_audio_handle=True`).
        When `self.supports_audio` is True, `input_audio` clips are routed natively via `ZKAU`
        SHM without invoking Whisper STT; otherwise the existing Whisper STT fallback is used.
        """
        if not has_multimodal_blocks(messages):
            ids, starts_in_think = self.encode_chat(messages, tools, body)
            if return_audio_handle:
                return ids, starts_in_think, None, None
            return ids, starts_in_think, None

        if self.supports_audio:
            norm_messages, images, audio_clips = extract_multimodal_from_messages(
                messages,
                native_audio=True,
            )
        else:
            backend = stt_backend or get_default_stt_backend()

            def _transcribe_clip(clip: Any) -> str:
                res = backend.transcribe(clip.data, audio_format=clip.audio_format)
                return res.text

            norm_messages, images, audio_clips = extract_multimodal_from_messages(
                messages,
                transcribe_fn=_transcribe_clip,
            )

        use_native_audio = bool(self.supports_audio and audio_clips)
        if not images and not use_native_audio:
            ids, starts_in_think = self.encode_chat(norm_messages, tools, body)
            if return_audio_handle:
                return ids, starts_in_think, None, None
            return ids, starts_in_think, None

        if images and not self.supports_vision:
            raise VisionUnsupportedError("Model does not support vision inputs")

        vis_handle: Optional[VisionShmHandle] = None
        aud_handle: Optional[AudioShmHandle] = None
        try:
            if images:
                processed = [preprocess_gemma4_image(img.data) for img in images]
                vis_handle = write_vision_shm(processed)
            if use_native_audio:
                processed_audio = [preprocess_gemma4_audio_wav(clip.data) for clip in audio_clips]
                aud_handle = write_audio_shm(processed_audio)

            ids, starts_in_think = self.encode_chat(norm_messages, tools, body)
            if vis_handle is not None:
                placeholder_id = GEMMA4_BOI_TOKEN_ID
                try:
                    conv_id = self.tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER_STR)
                    if isinstance(conv_id, int) and conv_id >= 0:
                        placeholder_id = conv_id
                except Exception:
                    pass
                ids = expand_image_tokens(
                    ids,
                    vis_handle.soft_token_counts,
                    placeholder_token_id=placeholder_id,
                    boi_token_id=GEMMA4_BOI_TOKEN_ID,
                    soft_token_id=GEMMA4_IMAGE_SOFT_TOKEN_ID,
                    eoi_token_id=GEMMA4_EOI_TOKEN_ID,
                )
            if aud_handle is not None:
                aud_placeholder_id = GEMMA4_BOA_TOKEN_ID
                try:
                    conv_aud_id = self.tokenizer.convert_tokens_to_ids(AUDIO_PLACEHOLDER_STR)
                    if isinstance(conv_aud_id, int) and conv_aud_id >= 0:
                        aud_placeholder_id = conv_aud_id
                except Exception:
                    pass
                ids = expand_audio_tokens(
                    ids,
                    aud_handle.token_counts,
                    placeholder_token_id=aud_placeholder_id,
                    boa_token_id=GEMMA4_BOA_TOKEN_ID,
                    soft_token_id=GEMMA4_AUDIO_SOFT_TOKEN_ID,
                    eoa_token_id=GEMMA4_EOA_TOKEN_ID,
                )
            if return_audio_handle:
                return ids, starts_in_think, vis_handle, aud_handle
            return ids, starts_in_think, vis_handle
        except Exception:
            if vis_handle is not None:
                vis_handle.unlink()
            if aud_handle is not None:
                aud_handle.unlink()
            raise


def _normalize_model_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (name or "").strip().lower()).strip("-")


class MultiModelRouter:
    """Multi-worker pool router dispatching OpenAI requests to per-model ServerContext instances."""

    def __init__(
        self,
        contexts: Sequence[ServerContext],
        default_model_id: Optional[str] = None,
        max_memory_gib: float = 0.0,
    ) -> None:
        if not contexts:
            raise ValueError("MultiModelRouter requires at least one ServerContext")
        self.contexts: "OrderedDict[str, ServerContext]" = OrderedDict()
        self._alias_map: Dict[str, ServerContext] = {}
        self._load_lock = threading.Lock()
        self.vram_evictions: int = 0
        for c in contexts:
            if c.model_id in self.contexts:
                raise ValueError(f"Duplicate model_id in pool: '{c.model_id}'")
            self.contexts[c.model_id] = c
            self._register_aliases(c)

        explicit_budget = max(0.0, float(max_memory_gib or 0.0))
        if explicit_budget > 0.0:
            self.max_memory_gib: float = explicit_budget
        else:
            self.max_memory_gib = max(
                (float(getattr(c, "max_memory_gib", 0.0) or 0.0) for c in self.contexts.values()),
                default=0.0,
            )

        for c in self.contexts.values():
            c._router_load_lock = self._load_lock
            c._before_load_hook = self._prepare_vram_for_load

        if default_model_id:
            self.default_model_id = self.resolve(default_model_id).model_id
        else:
            self.default_model_id = next(iter(self.contexts.keys()))
        self._shutting_down = False

    def _estimate_context_vram_gib(self, ctx: ServerContext) -> float:
        """Estimate VRAM footprint (GiB) for a pooled ServerContext."""
        vram_mib = float(getattr(ctx, "vram_target_mib", 0.0) or 0.0)
        if vram_mib > 0.0:
            return vram_mib / 1024.0
        ctx_budget = float(getattr(ctx, "max_memory_gib", 0.0) or 0.0)
        if ctx_budget > 0.0 and (self.max_memory_gib <= 0.0 or ctx_budget < self.max_memory_gib):
            return ctx_budget
        preset = _model_configs._preset_for_model(ctx.model_id, ctx.resolved_family)
        cfg = dict(preset)
        if ctx.max_seq and ctx.max_seq > 0:
            cfg["max_ctx"] = int(ctx.max_seq)
        if ctx.execution_slots and ctx.execution_slots > 0:
            cfg["max_slots"] = int(ctx.execution_slots)
        if ctx.kv_mode and ctx.kv_mode in _model_configs.KV_BYTES_PER_ELEM:
            cfg["kv_mode"] = ctx.kv_mode
        res = _model_configs.calculate_model_resources(cfg)
        return float(res["total_memory_gib"])

    def _prepare_vram_for_load(self, target_ctx: ServerContext) -> None:
        """Ensure host VRAM budget has room for target_ctx, evicting idle unpinned models (LRU).

        Must be called while holding `self._load_lock`.
        """
        host_budget_gib = self.max_memory_gib
        if host_budget_gib <= 0.0:
            return

        # Wait briefly if any other context is mid-unload so its VRAM isn't double-counted.
        for c in self.contexts.values():
            if c is target_ctx:
                continue
            with c._lifecycle_cond:
                while c._unloading and not c._shutting_down:
                    c._lifecycle_cond.wait(timeout=0.5)

        needed_gib = self._estimate_context_vram_gib(target_ctx)
        other_loaded: List[Tuple[ServerContext, float]] = []
        for c in self.contexts.values():
            if c is target_ctx:
                continue
            if c.engine_loaded:
                other_loaded.append((c, self._estimate_context_vram_gib(c)))

        used_gib = sum(mem for _, mem in other_loaded)
        if not other_loaded or (used_gib + needed_gib <= host_budget_gib):
            return

        evict_candidates: List[Tuple[float, ServerContext, float]] = []
        for c, mem in other_loaded:
            if c.pin or c.active_requests > 0:
                continue
            evict_candidates.append((c.last_used_time, c, mem))
        evict_candidates.sort(key=lambda item: item[0])

        remaining_loaded: Dict[str, float] = {c.model_id: mem for c, mem in other_loaded}
        for _last_used, cand, mem in evict_candidates:
            if not remaining_loaded or (used_gib + needed_gib <= host_budget_gib):
                break
            ok, status = cand.unload_engine(reason="vram_evict")
            if ok:
                used_gib = max(0.0, used_gib - mem)
                remaining_loaded.pop(cand.model_id, None)
                if status == "unloaded":
                    self.vram_evictions += 1

        if remaining_loaded and (used_gib + needed_gib > host_budget_gib):
            busy_models = [
                mid for mid in remaining_loaded
                if self.contexts[mid].active_requests > 0
            ]
            pinned_models = [
                mid for mid in remaining_loaded
                if self.contexts[mid].pin
            ]
            detail_parts: List[str] = []
            if busy_models:
                detail_parts.append(f"active={','.join(busy_models)}")
            if pinned_models:
                detail_parts.append(f"pinned={','.join(pinned_models)}")
            detail = f" ({'; '.join(detail_parts)})" if detail_parts else ""
            raise ModelBusyError(
                f"GPU VRAM budget exceeded loading '{target_ctx.model_id}' "
                f"({used_gib:.1f} + {needed_gib:.1f} > {host_budget_gib:.1f} GiB){detail}; "
                f"retry after active requests finish"
            )

    def _register_aliases(self, c: ServerContext) -> None:
        keys = [c.model_id] + list(c.model_aliases or [])
        for raw in keys:
            if not raw:
                continue
            low = raw.strip().lower()
            norm = _normalize_model_key(raw)
            if low and low not in self._alias_map:
                self._alias_map[low] = c
            if norm and norm not in self._alias_map:
                self._alias_map[norm] = c

    @property
    def default_context(self) -> ServerContext:
        return self.contexts[self.default_model_id]

    @property
    def model_id(self) -> str:
        return self.default_model_id

    def resolve(self, model_name: Optional[str] = None) -> ServerContext:
        if not model_name or not str(model_name).strip():
            return self.contexts[self.default_model_id]
        raw = str(model_name).strip()
        if raw in self.contexts:
            return self.contexts[raw]
        low = raw.lower()
        if low in self._alias_map:
            return self._alias_map[low]
        norm = _normalize_model_key(raw)
        if norm in self._alias_map:
            return self._alias_map[norm]
        avail = ", ".join(self.contexts.keys())
        raise KeyError(f"Unknown model '{raw}'. Available models: {avail}")

    def list_models(self) -> List[Dict[str, Any]]:
        now = int(time.time())
        entries: List[Dict[str, Any]] = []
        for c in self.contexts.values():
            lc = c.lifecycle_snapshot()
            is_gemma4 = "gemma" in str(getattr(c, "resolved_family", "") or c.model_id).lower()
            reasoning_efforts = ["off", "high"] if is_gemma4 else ["off", "low", "medium", "high", "xhigh"]
            entry: Dict[str, Any] = {
                "id": c.model_id,
                "object": "model",
                "created": now,
                "owned_by": "zako",
                "pin": c.pin,
                "lazy_load": c.lazy_load,
                "idle_timeout_sec": c.idle_timeout_sec,
                "engine_state": lc["engine_state"],
                "engine_loaded": lc["engine_loaded"],
                "context_window": c.max_seq,
                "max_output_tokens": min(32768, c.default_max_tokens),
                "default_max_tokens": c.default_max_tokens,
                "execution_slots": c.execution_slots,
                "max_concurrent": c.max_concurrent,
                "max_memory_gib": c.max_memory_gib,
                "available_slots": max(0, c.max_concurrent - c.active_requests),
                "max_queue": c.max_queue,
                "context_safety_margin": c.context_safety_margin,
                "metadata_source": "worker",
                "default_reasoning_effort": c.default_reasoning_effort,
                "supports_thinking": True,
                "reasoning_efforts": reasoning_efforts,
                "supports_vision": bool(getattr(c, "supports_vision", False)),
                "supports_audio": bool(getattr(c, "supports_audio", False)),
            }
            if c.kv_mode:
                entry["kv_mode"] = c.kv_mode
            if c.model_aliases:
                entry["aliases"] = list(c.model_aliases)
            if c.resolved_track:
                entry["track"] = c.resolved_track
            if c.resolved_family:
                entry["family"] = c.resolved_family
            if c.resolved_weight_format:
                entry["weight_format"] = c.resolved_weight_format
            entries.append(entry)
        return entries

    def health_snapshot(self) -> Tuple[int, Dict[str, Any]]:
        per_model: Dict[str, Dict[str, Any]] = {}
        model_slots: Dict[str, int] = {}
        all_ready = not self._shutting_down
        total_active = 0
        total_queued = 0
        total_requests = 0
        total_cancelled = 0
        total_max_queue = 0
        peak_slots = 0
        for mid, c in self.contexts.items():
            code, snap = c.health_snapshot()
            per_model[mid] = snap
            if code != 200:
                all_ready = False
            slots = int(snap.get("execution_slots", snap.get("max_concurrent", 1)) or 1)
            model_slots[mid] = slots
            if slots > peak_slots:
                peak_slots = slots
            total_max_queue += int(snap.get("max_queue", 0) or 0)
            total_active += int(snap.get("active_requests", 0))
            total_queued += int(snap.get("queued_requests", 0))
            total_requests += int(snap.get("requests_total", 0))
            total_cancelled += int(snap.get("requests_cancelled", 0))

        payload: Dict[str, Any] = {
            "status": "ok" if all_ready else "unavailable",
            "ready": all_ready,
            "mode": "multi-model",
            "model": self.default_model_id,
            "default_model": self.default_model_id,
            "models": per_model,
            "model_slots": model_slots,
            "execution_slots": peak_slots or 1,
            "max_concurrent": peak_slots or 1,
            "max_memory_gib": (
                self.max_memory_gib
                if self.max_memory_gib > 0.0
                else max(
                    (float(snap.get("max_memory_gib", 0.0) or 0.0) for snap in per_model.values()),
                    default=0.0,
                )
            ),
            "max_queue": total_max_queue,
            "active_requests": total_active,
            "queued_requests": total_queued,
            "requests_active": total_active,
            "queue_depth": total_queued,
            "requests_total": total_requests,
            "requests_cancelled": total_cancelled,
            "rss_mib": _current_rss_mib(),
        }
        radix_by_model = self.radix_telemetry_snapshot()
        if radix_by_model:
            payload["radix_kv"] = radix_by_model
        return (200 if all_ready else 503), payload

    def radix_telemetry_snapshot(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for mid, c in self.contexts.items():
            if hasattr(c, "radix_telemetry_snapshot"):
                snap = c.radix_telemetry_snapshot()
                if snap is not None:
                    out[mid] = snap
        return out

    def peek_radix_telemetry_deltas(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for mid, c in self.contexts.items():
            if hasattr(c, "peek_radix_telemetry_delta"):
                delta = c.peek_radix_telemetry_delta()
                if delta is not None:
                    out[mid] = delta
        return out

    def ack_radix_telemetry_deltas(self, seqs: Dict[str, int]) -> None:
        for mid, seq in seqs.items():
            c = self.contexts.get(mid)
            if c is not None and hasattr(c, "ack_radix_telemetry_delta"):
                c.ack_radix_telemetry_delta(seq)

    def apply_model_policy(
        self,
        model_id: str,
        *,
        pin: Optional[bool] = None,
        idle_timeout_sec: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Apply a lifecycle residency policy to a matching pooled model context."""
        try:
            ctx = self.resolve(model_id)
        except KeyError:
            return None
        return ctx.update_lifecycle_policy(pin=pin, idle_timeout_sec=idle_timeout_sec)

    def begin_shutdown(self) -> None:
        self._shutting_down = True
        for c in self.contexts.values():
            c.begin_shutdown()

    def stop_all(self, evict: bool = False) -> None:
        for c in self.contexts.values():
            c.worker.stop()
            if evict and c.evict_paths:
                evict_page_cache(c.evict_paths)
