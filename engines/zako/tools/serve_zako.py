#!/usr/bin/env python3
"""Zako OpenAI-compatible serving CLI and composition root.

The implementation lives in zako_serving. Existing CLI and Python import
paths remain stable for launchers, integrations and benchmark harnesses.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("CUDA_CACHE_DISABLE", "1")
os.environ.setdefault("ZAKO_NO_NVME_WRITES", "1")
if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
    os.environ.setdefault("TMPDIR", "/dev/shm")
    os.environ.setdefault("CUDA_CACHE_PATH", "/dev/shm/zako-cuda-cache")

DEFAULT_MODEL_ID = "qwen4-35b-a3b"

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
import model_registry as _model_registry

# Explicit compatibility exports for existing clients and benchmark scripts.
from zako_serving.conversation import (
    STOP_TOKEN_IM_END, STOP_TOKEN_EOS, TOK_TOOL_CALL_START, TOK_TOOL_CALL_END,
    TOK_THINK_START, TOK_THINK_END, normalize_messages_for_qwen4,
    coerce_param_value, _build_tool_prop_schemas, parse_qwen4_tool_call,
    _strip_single_leading_eol, _strip_single_trailing_eol,
    StreamingToolCallParser, _build_byte_decoder_trans, _BYTE_DECODER_TRANS,
    IncrementalDecoder, _StopStringFilter, LightweightQwen4Tokenizer,
    PurePythonQwen4Tokenizer, load_qwen4_tokenizer,
)
from zako_serving.native import (
    GB10_MAX_CPU_THREADS, EngineWorker, _current_rss_mib, _engine_subprocess_env,
    _extract_kv_mode_from_cmd, _extract_max_seq_from_cmd, _extract_max_slots_from_cmd,
    _extract_weight_paths_from_cmd, evict_page_cache,
)
from zako_serving.telemetry import (
    collect_system_resources,
    _parse_done_kv_extras, build_usage_payload, build_chat_metrics, PrefixCacheTracker,
)
from zako_serving.service import (
    QWEN4_THINKING_SAMPLING, QWEN4_NON_THINKING_SAMPLING, GEMMA4_DEFAULT_SAMPLING,
    GREEDY_SAMPLING, EFFORT_ALIASES, CONTEXT_SAFETY_MARGIN, ServerOverloadedError,
    ServiceUnavailableError, ServerContext, MultiModelRouter, _normalize_model_key,
)
from zako_serving.access_control import AccessController, DEFAULT_USAGE_FLUSH_INTERVAL_S
from zako_serving.model_configs import compute_budget_max_slots
from zako_serving.http_adapter import SSE_TOOL_KEEPALIVE_INTERVAL_S, ZakoHTTPServer, make_handler
from zako_serving.configuration import (
    DEFAULT_GEMMA4_MAX_CTX, DEFAULT_MAX_TOKENS, DEFAULT_QWEN4_MAX_CTX,
    DEFAULT_THINKING_TOKEN_BUDGET, resolve_default_thinking_token_budget,
    AuthConfig, resolve_auth_config, 
    detect_nvidia_gpu, detect_nvidia_compute_cap, detect_gpu_profile,
    track_for_gpu_profile, _exe, _resolve_env_dflash, _synthesize_spec_from_path,
    _normalize_gemma4_kv, _resolve_gemma4_assistant_path, _resolve_gemma4_vision_path,
    resolve_model_selection,
    build_default_engine_cmd,
)


from zako_serving.serve_cli_args import build_arg_parser, parse_cli_args, resolve_pool_entries
from zako_serving.serve_cli_pool import (
    build_pool_from_config as _build_pool_from_config_impl,
    discover_auto_pool_entries,
)
from zako_serving.serve_cli_runners import run_pool_server, run_standalone_server


def build_pool_from_config(*args: Any, **kwargs: Any) -> MultiModelRouter:
    kwargs.setdefault("load_tokenizer_fn", load_qwen4_tokenizer)
    return _build_pool_from_config_impl(*args, **kwargs)


def resolve_default_models_dir(engine_dir: Optional[Path] = None) -> Path:
    """Resolve default --models-dir, preferring <repo_root>/models over <engine_dir>/models."""
    eng = (engine_dir or Path(__file__).resolve().parent.parent).resolve()
    git_root_models = eng.parent.parent / "models"
    engine_models = eng / "models"
    if git_root_models.is_dir():
        return git_root_models
    if engine_models.is_dir():
        return engine_models
    return git_root_models



def _build_access_controller(
    auth_cfg,
    *,
    flush_interval_s: float = DEFAULT_USAGE_FLUSH_INTERVAL_S,
    flush_on_close: bool = True,
):
    return AccessController(
        db_path=auth_cfg.db_path,
        require_auth=auth_cfg.require_auth,
        bootstrap_admin_key=auth_cfg.bootstrap_admin_key,
        flush_interval_s=flush_interval_s,
        flush_on_close=flush_on_close,
    )


class _WorkerClusterClient:
    """Lightweight stdlib client for worker registration, heartbeat, drain, and deregister."""

    def __init__(
        self,
        *,
        ctx: Union[ServerContext, MultiModelRouter],
        gateway_url: Optional[str],
        name: str,
        url: str,
        tier: str = "auto",
        worker_secret: str = "",
        heartbeat_interval: float = 5.0,
        vram_cache_ttl_s: float = 5.0,
    ) -> None:
        self._ctx = ctx
        self._is_pool = isinstance(ctx, MultiModelRouter)
        self.gateway_url = (gateway_url or "").strip().rstrip("/") or None
        self.name = name
        self.url = url.rstrip("/")
        self.tier = tier
        self.worker_secret = str(worker_secret or "")
        self.heartbeat_interval = max(0.5, float(heartbeat_interval))
        self._vram_cache_ttl_s = max(0.5, float(vram_cache_ttl_s))
        self._vram_lock = threading.Lock()
        self._vram_cached: Tuple[float, float] = (0.0, 0.0)
        self._vram_cached_at: float = 0.0
        self._state_lock = threading.Lock()
        self._draining = False
        self._deregistered = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def draining(self) -> bool:
        with self._state_lock:
            return self._draining

    @staticmethod
    def _read_ram_available_mib() -> float:
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            return round(float(parts[1]) / 1024.0, 1)
        except (OSError, ValueError):
            pass
        return 0.0

    @staticmethod
    def _read_proc_meminfo_mib(path: str = "/proc/meminfo") -> Tuple[float, float]:
        total_mib = 0.0
        avail_mib = 0.0
        try:
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            total_mib = float(parts[1]) / 1024.0
                    elif line.startswith("MemAvailable:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            avail_mib = float(parts[1]) / 1024.0
                    if total_mib > 0.0 and avail_mib > 0.0:
                        break
        except (OSError, ValueError):
            pass
        return round(total_mib, 1), round(avail_mib, 1)

    def _read_vram_mib(self) -> Tuple[float, float]:
        now = time.monotonic()
        with self._vram_lock:
            if self._vram_cached_at > 0.0 and (now - self._vram_cached_at) < self._vram_cache_ttl_s:
                return self._vram_cached
        total_mib = 0.0
        free_mib = 0.0
        saw_na = False
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                for line in proc.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 2:
                        try:
                            total_mib += float(parts[0])
                            free_mib += float(parts[1])
                        except ValueError:
                            # Unified-memory GPUs (e.g. GB10) report [N/A]
                            saw_na = True
                            continue
        except (OSError, subprocess.SubprocessError):
            pass
        if total_mib <= 0.0 and saw_na:
            total_mib, free_mib = self._read_proc_meminfo_mib()
        result = (round(total_mib, 1), round(free_mib, 1))
        with self._vram_lock:
            self._vram_cached = result
            self._vram_cached_at = now
        return result

    def _live_load(self) -> Dict[str, Any]:
        if self._is_pool:
            ctxs = list(self._ctx.contexts.values())  # type: ignore[union-attr]
            models = [c.model_id for c in ctxs]
            max_ctx = max((int(getattr(c, "max_seq", 0) or 0) for c in ctxs), default=0)
            model_slots: Dict[str, int] = {}
            max_queue = 0
            active_requests = 0
            queue_depth = 0
            for c in ctxs:
                qs = c.queue_stats() if hasattr(c, "queue_stats") else {}
                slots = int(
                    qs.get(
                        "execution_slots",
                        qs.get("max_concurrent", getattr(c, "execution_slots", getattr(c, "max_concurrent", 1))),
                    )
                    or 1
                )
                model_slots[c.model_id] = slots
                max_queue += int(qs.get("max_queue", getattr(c, "max_queue", 0)) or 0)
                active_requests += int(qs.get("active_requests", 0) or 0)
                queue_depth += int(qs.get("queue_depth", 0) or 0)
            max_concurrent = max(model_slots.values(), default=1)
            max_memory_gib = max(
                (float(getattr(c, "max_memory_gib", 0.0) or 0.0) for c in ctxs),
                default=0.0,
            )
            return {
                "models": models,
                "max_ctx": max_ctx,
                "execution_slots": max_concurrent,
                "max_concurrent": max_concurrent,
                "max_memory_gib": max_memory_gib,
                "max_queue": max_queue,
                "model_slots": model_slots,
                "active_requests": active_requests,
                "queue_depth": queue_depth,
            }
        qs = self._ctx.queue_stats() if hasattr(self._ctx, "queue_stats") else {}
        model_id = getattr(self._ctx, "model_id", None)
        slots = int(
            qs.get(
                "execution_slots",
                qs.get("max_concurrent", getattr(self._ctx, "execution_slots", getattr(self._ctx, "max_concurrent", 1))),
            )
            or 1
        )
        return {
            "models": [model_id] if model_id else [],
            "max_ctx": int(getattr(self._ctx, "max_seq", 0) or 0),
            "execution_slots": slots,
            "max_concurrent": slots,
            "max_memory_gib": float(getattr(self._ctx, "max_memory_gib", 0.0) or 0.0),
            "max_queue": int(qs.get("max_queue", getattr(self._ctx, "max_queue", 0)) or 0),
            "model_slots": {model_id: slots} if model_id else {},
            "active_requests": int(qs.get("active_requests", 0) or 0),
            "queue_depth": int(qs.get("queue_depth", 0) or 0),
        }

    def capabilities(self) -> Dict[str, Any]:
        load = self._live_load()
        vram_total, vram_free = self._read_vram_mib()
        return {
            "models": load["models"],
            "max_ctx": load["max_ctx"],
            "execution_slots": load["execution_slots"],
            "max_concurrent": load["max_concurrent"],
            "max_memory_gib": load["max_memory_gib"],
            "max_queue": load["max_queue"],
            "model_slots": load["model_slots"],
            "active_requests": load["active_requests"],
            "queue_depth": load["queue_depth"],
            "vram_total_mib": vram_total,
            "vram_free_mib": vram_free,
            "ram_available_mib": self._read_ram_available_mib(),
            "draining": self.draining,
        }

    def _post(self, path: str, payload: Dict[str, Any], *, timeout_s: float = 3.0) -> Tuple[int, str]:
        if not self.gateway_url:
            return 0, ""
        url = f"{self.gateway_url}{path}"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.worker_secret:
            headers["X-Zako-Worker-Secret"] = self.worker_secret
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return int(getattr(resp, "status", 200)), resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                body = ""
            return int(exc.code), body
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            return 0, str(exc)

    def register(self) -> bool:
        if not self.gateway_url:
            return False
        caps = self.capabilities()
        radix_full, radix_seqs = self._collect_radix_full()
        payload = {
            "name": self.name,
            "url": self.url,
            "tier": self.tier,
            "max_ctx": caps["max_ctx"],
            "execution_slots": caps["execution_slots"],
            "max_concurrent": caps["max_concurrent"],
            "max_memory_gib": caps["max_memory_gib"],
            "max_queue": caps["max_queue"],
            "model_slots": caps["model_slots"],
            "models": caps["models"],
            "vram_total_mib": caps["vram_total_mib"],
            "vram_free_mib": caps["vram_free_mib"],
            "ram_available_mib": caps["ram_available_mib"],
            "system_resources": collect_system_resources(),
        }
        if radix_full:
            payload["radix_kv"] = radix_full
        status, body = self._post("/internal/cluster/register", payload)
        if 200 <= status < 300:
            self._ack_radix_deltas(radix_seqs)
            print(f"[cluster] Registered worker '{self.name}' ({self.url}) with {self.gateway_url}", flush=True)
            return True
        sys.stderr.write(f"[cluster] Register failed ({status}): {body}\n")
        return False

    def _collect_radix_full(self) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, int]]:
        out: Dict[str, Dict[str, Any]] = {}
        seqs: Dict[str, int] = {}
        if self._is_pool and hasattr(self._ctx, "radix_telemetry_snapshot"):
            snaps = self._ctx.radix_telemetry_snapshot()  # type: ignore[union-attr]
            for mid, snap in snaps.items():
                out[mid] = {
                    "page_tokens": int(snap.get("page_tokens", 256)),
                    "seq": int(snap.get("seq", 0)),
                    "clear": True,
                    "ins": list(snap.get("resident_hashes", ())),
                    "evict": [],
                }
                seqs[mid] = int(snap.get("seq", 0))
        elif hasattr(self._ctx, "radix_telemetry_snapshot"):
            snap = self._ctx.radix_telemetry_snapshot()  # type: ignore[union-attr]
            if snap is not None:
                mid = str(getattr(self._ctx, "model_id", "") or "")
                out[mid] = {
                    "page_tokens": int(snap.get("page_tokens", 256)),
                    "seq": int(snap.get("seq", 0)),
                    "clear": True,
                    "ins": list(snap.get("resident_hashes", ())),
                    "evict": [],
                }
                seqs[mid] = int(snap.get("seq", 0))
        return out, seqs

    def _peek_radix_deltas(self) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, int]]:
        out: Dict[str, Dict[str, Any]] = {}
        seqs: Dict[str, int] = {}
        if self._is_pool and hasattr(self._ctx, "peek_radix_telemetry_deltas"):
            deltas = self._ctx.peek_radix_telemetry_deltas()  # type: ignore[union-attr]
            for mid, delta in deltas.items():
                if delta.get("clear") or delta.get("ins") or delta.get("evict"):
                    out[mid] = delta
                    seqs[mid] = int(delta.get("seq", 0))
        elif hasattr(self._ctx, "peek_radix_telemetry_delta"):
            delta = self._ctx.peek_radix_telemetry_delta()  # type: ignore[union-attr]
            if delta is not None and (delta.get("clear") or delta.get("ins") or delta.get("evict")):
                mid = str(getattr(self._ctx, "model_id", "") or "")
                out[mid] = delta
                seqs[mid] = int(delta.get("seq", 0))
        return out, seqs

    def _ack_radix_deltas(self, seqs: Dict[str, int]) -> None:
        if not seqs:
            return
        if self._is_pool and hasattr(self._ctx, "ack_radix_telemetry_deltas"):
            self._ctx.ack_radix_telemetry_deltas(seqs)  # type: ignore[union-attr]
        elif hasattr(self._ctx, "ack_radix_telemetry_delta"):
            for seq in seqs.values():
                self._ctx.ack_radix_telemetry_delta(seq)  # type: ignore[union-attr]

    def _heartbeat_once(self) -> bool:
        if not self.gateway_url:
            return False
        caps = self.capabilities()
        radix_deltas, radix_seqs = self._peek_radix_deltas()
        payload = {
            "name": self.name,
            "url": self.url,
            "tier": self.tier,
            **caps,
            "system_resources": collect_system_resources(),
        }
        if radix_deltas:
            payload["radix_kv"] = radix_deltas
        status, body = self._post("/internal/cluster/heartbeat", payload)
        if status == 404:
            sys.stderr.write(f"[cluster] Heartbeat 404 from {self.gateway_url}; re-registering...\n")
            return self.register()
        if 200 <= status < 300:
            self._ack_radix_deltas(radix_seqs)
            return True
        sys.stderr.write(f"[cluster] Heartbeat failed ({status}): {body}\n")
        return False

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.wait(self.heartbeat_interval):
            if self.draining:
                break
            self._heartbeat_once()

    def start(self) -> None:
        if not self.gateway_url:
            return
        self.register()
        self._thread = threading.Thread(target=self._heartbeat_loop, name="zako-cluster-heartbeat", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def drain_and_deregister(self, drain_timeout_s: float = 5.0) -> None:
        with self._state_lock:
            self._draining = True
            if self._deregistered:
                return
            self._deregistered = True
        self._stop_event.set()
        if not self.gateway_url:
            return
        drain_payload = {"name": self.name, "url": self.url}
        self._post("/internal/cluster/drain", drain_payload, timeout_s=2.0)
        deadline = time.monotonic() + max(0.0, float(drain_timeout_s))
        while time.monotonic() < deadline:
            if self._live_load()["active_requests"] <= 0:
                break
            time.sleep(0.1)
        self._post("/internal/cluster/deregister", drain_payload, timeout_s=2.0)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    default_models_dir = resolve_default_models_dir(repo_root)
    args = parse_cli_args(default_models_dir)

    auth_cfg = resolve_auth_config(
        auth_db=args.auth_db,
        require_auth=args.require_auth,
        admin_key=args.admin_key,
    )
    access_controller = _build_access_controller(
        auth_cfg,
        flush_interval_s=args.usage_flush_interval,
        flush_on_close=args.flush_usage_on_shutdown,
    )

    models_dir = Path(args.models_dir)
    pool_entries, cfg_default_model, detected_gpu_prof_early = resolve_pool_entries(
        args,
        repo_root=repo_root,
        models_dir=models_dir,
        discover_fn=discover_auto_pool_entries,
    )

    if pool_entries:
        run_pool_server(
            args,
            pool_entries=pool_entries,
            cfg_default_model=cfg_default_model,
            detected_gpu_prof_early=detected_gpu_prof_early,
            repo_root=repo_root,
            models_dir=models_dir,
            access_controller=access_controller,
            build_pool_fn=build_pool_from_config,
            cluster_client_cls=_WorkerClusterClient,
        )
        return

    run_standalone_server(
        args,
        repo_root=repo_root,
        models_dir=models_dir,
        access_controller=access_controller,
        cluster_client_cls=_WorkerClusterClient,
        load_tokenizer_fn=load_qwen4_tokenizer,
    )


if __name__ == "__main__":
    main()
