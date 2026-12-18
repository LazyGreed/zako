"""Native process transport, resource observation and model weight eviction."""
from __future__ import annotations

import os
import queue
import select
import shlex
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import model_registry as _model_registry
from .multimodal import inspect_g4vis_supports_audio
from .telemetry import _parse_done_kv_extras


GB10_MAX_CPU_THREADS = 8

def _current_rss_mib() -> float:
    """Return live process RSS in MiB (Linux /proc/self/status with getrusage fallback)."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(int(parts[1]) / 1024.0, 2)
    except OSError:
        pass
    try:
        import resource
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB, macOS reports bytes
        divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        return round(ru / divisor, 2)
    except Exception:
        return 0.0


def _engine_subprocess_env(
    base_env: Optional[Dict[str, str]] = None,
    extra_env: Optional[Dict[str, str]] = None,
    gpu_profile: Optional[str] = None,
    max_cpu_threads: Optional[int] = None,
) -> Dict[str, str]:
    """Return subprocess env with CUDA lib64 dirs, profile defaults, and CPU thread cap."""
    env = dict(os.environ if base_env is None else base_env)
    if extra_env:
        for k, v in extra_env.items():
            if v is not None:
                env[str(k)] = str(v)

    env.setdefault("CUDA_CACHE_DISABLE", "1")
    env.setdefault("ZAKO_NO_NVME_WRITES", "1")
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    env.setdefault("ZAKO_PREFIX_CACHE", "1")
    env.setdefault("ZAKO_GEMMA4_PREFIX_CACHE", "1")
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        env.setdefault("TMPDIR", "/dev/shm")
        env.setdefault("CUDA_CACHE_PATH", "/dev/shm/zako-cuda-cache")

    existing = [x for x in env.get("LD_LIBRARY_PATH", "").split(":") if x]
    candidates = [
        "/usr/local/cuda/lib64",
        "/usr/local/cuda/targets/x86_64-linux/lib",
    ]
    cuda_root = Path("/usr/local")
    if cuda_root.is_dir():
        for d in sorted(cuda_root.glob("cuda-*/lib64"), reverse=True):
            candidates.append(str(d))
    for c in candidates:
        if c not in existing and os.path.isdir(c):
            existing.append(c)
    if existing:
        env["LD_LIBRARY_PATH"] = ":".join(existing)

    norm_prof = _model_registry.normalize_gpu_profile(gpu_profile) if gpu_profile else ""
    eff_thread_cap = max_cpu_threads
    if norm_prof == "gb10":
        if not (env.get("ZAKO_PROFILE") or "").strip():
            env["ZAKO_PROFILE"] = "gb10"
        eff_thread_cap = (
            min(eff_thread_cap, GB10_MAX_CPU_THREADS)
            if eff_thread_cap is not None
            else GB10_MAX_CPU_THREADS
        )

    if eff_thread_cap is not None and eff_thread_cap > 0:
        raw_omp = (env.get("OMP_NUM_THREADS") or "").strip()
        try:
            cur_omp = int(raw_omp) if raw_omp else 0
        except ValueError:
            cur_omp = 0
        if cur_omp <= 0 or cur_omp > eff_thread_cap:
            env["OMP_NUM_THREADS"] = str(eff_thread_cap)

    return env

def parse_kv_delta_line(parts: Sequence[str]) -> Tuple[bool, List[Tuple[bool, int]]]:
    """Parse a `KV_DELTA`, `KV_INS`, or `KV_EVICT` stdout line into (cleared, [(is_insert, hash64), ...]).

    Never raises on malformed tokens; unknown or invalid tokens are skipped safely so
    telemetry lines can never disrupt `TOK`/`DONE`/`ERR` stream parsing.
    """
    if not parts:
        return False, []
    tag = parts[0]
    cleared = False
    events: List[Tuple[bool, int]] = []
    if tag == "KV_DELTA":
        for tok in parts[1:]:
            if tok == "CLEAR":
                cleared = True
                events.clear()
                continue
            if len(tok) >= 2 and tok[0] in ("+", "-"):
                try:
                    h = int(tok[1:], 16) & 0xFFFFFFFFFFFFFFFF
                except ValueError:
                    continue
                events.append((tok[0] == "+", h))
    elif tag == "KV_INS":
        for tok in parts[1:]:
            raw = tok[1:] if tok.startswith("+") else tok
            try:
                h = int(raw, 16) & 0xFFFFFFFFFFFFFFFF
            except ValueError:
                continue
            events.append((True, h))
    elif tag == "KV_EVICT":
        for tok in parts[1:]:
            raw = tok[1:] if tok.startswith("-") else tok
            try:
                h = int(raw, 16) & 0xFFFFFFFFFFFFFFFF
            except ValueError:
                continue
            events.append((False, h))
    return cleared, events


class EngineWorker:
    """Thread-safe manager around `--serve-stdin` or concurrent `--serve-batch` CUDA engine.
    Enforces explicit lifecycle, bounded queues, request deadlines, and cancellation."""

    def __init__(
        self,
        cmd: List[str],
        default_mode: str = "hybrid",
        startup_timeout_s: float = 180.0,
        request_timeout_s: Optional[float] = None,
        token_stall_timeout_s: Optional[float] = None,
        max_queue_size: int = 4096,
        max_inflight: Optional[int] = None,
        auto_start: bool = True,
        extra_env: Optional[Dict[str, str]] = None,
        gpu_profile: Optional[str] = None,
        max_cpu_threads: Optional[int] = None,
        max_memory_gib: float = 0.0,
    ):
        self.cmd = cmd
        self.default_mode = default_mode
        self.batch_mode = "--serve-batch" in cmd
        self.supports_vision = _has_vision_flag_in_cmd(cmd)
        self.supports_audio = _has_audio_in_vision_cmd(cmd)
        self.startup_timeout_s = startup_timeout_s
        env_req = os.environ.get("ZAKO_REQUEST_TIMEOUT_S", "").strip()
        env_stall = os.environ.get("ZAKO_TOKEN_STALL_TIMEOUT_S", "").strip()
        if request_timeout_s is not None:
            self.request_timeout_s = float(request_timeout_s)
        elif env_req:
            self.request_timeout_s = float(env_req)
        else:
            self.request_timeout_s = 0.0  # 0 = no hard total cap while tokens are streaming
        if token_stall_timeout_s is not None:
            self.token_stall_timeout_s = float(token_stall_timeout_s)
        elif env_stall:
            self.token_stall_timeout_s = float(env_stall)
        else:
            self.token_stall_timeout_s = 300.0
        self.max_queue_size = max_queue_size
        cmd_slots = _extract_max_slots_from_cmd(cmd)
        if self.batch_mode:
            if max_inflight is not None:
                resolved_inflight = max(1, int(max_inflight))
                self.execution_slots = (
                    min(cmd_slots, resolved_inflight)
                    if cmd_slots is not None
                    else resolved_inflight
                )
                self.max_inflight = resolved_inflight
            elif cmd_slots is not None:
                self.execution_slots = cmd_slots
                self.max_inflight = cmd_slots
            else:
                self.execution_slots = 1
                self.max_inflight = 1
        else:
            self.execution_slots = 1
            self.max_inflight = 1 if max_inflight is None else max(1, int(max_inflight))
        self.kv_mode: Optional[str] = _extract_kv_mode_from_cmd(cmd)
        self.extra_env = dict(extra_env) if extra_env else None
        self.gpu_profile = gpu_profile
        self.max_cpu_threads = max_cpu_threads
        self.max_memory_gib: float = max(0.0, float(max_memory_gib or 0.0))
        self.proc: Optional[subprocess.Popen[str]] = None
        self.lock = threading.Lock()
        self._q_lock = threading.Lock()
        self._queues: Dict[str, "queue.Queue[Tuple[str, Any]]"] = {}
        self._stop_ev = threading.Event()
        self._reader_thread: Optional[threading.Thread] = None
        self._stdout_buf = bytearray()
        self._start_count = 0
        self.restarts = 0
        self._radix_lock = threading.Lock()
        self._radix_pages: Set[int] = set()
        self._radix_seq: int = 0
        self._radix_pending_clear: bool = False
        self._radix_pending_events: List[Tuple[bool, int]] = []
        self._radix_total_ins: int = 0
        self._radix_total_evict: int = 0
        self._radix_page_tokens: int = 256
        self._on_radix_delta: Optional[Callable[[bool, List[Tuple[bool, int]]], None]] = None
        if auto_start:
            self.start()

    def _read_line_fd(
        self,
        fd: int,
        deadline: Optional[float],
        cancel_event: Optional[threading.Event] = None,
        poll_s: float = 0.25,
    ) -> Optional[str]:
        """Read one newline-delimited line directly from fd without TextIOWrapper/select buffering deadlocks."""
        while True:
            nl = self._stdout_buf.find(b"\n")
            if nl != -1:
                raw = bytes(self._stdout_buf[: nl + 1])
                del self._stdout_buf[: nl + 1]
                return raw.decode("utf-8", errors="replace")
            if cancel_event is not None and cancel_event.is_set():
                return None
            timeout = poll_s
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("Engine read deadline exceeded")
                timeout = min(poll_s, rem)
            ready, _, _ = select.select([fd], [], [], timeout)
            if not ready:
                continue
            chunk = os.read(fd, 4096)
            if not chunk:
                if self._stdout_buf:
                    raw = bytes(self._stdout_buf)
                    self._stdout_buf.clear()
                    return raw.decode("utf-8", errors="replace")
                return ""
            self._stdout_buf.extend(chunk)

    @staticmethod
    def _readline_with_deadline(
        stream: Any,
        deadline: float,
        cancel_event: Optional[threading.Event] = None,
        poll_s: float = 0.25,
    ) -> Optional[str]:
        """Read one line without unbounded blocking; raises TimeoutError on deadline or returns None on cancel."""
        fd = stream.fileno()
        while True:
            if cancel_event is not None and cancel_event.is_set():
                return None
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("Engine read deadline exceeded")
            ready, _, _ = select.select([fd], [], [], min(poll_s, rem))
            if ready:
                return stream.readline()

    def _enqueue_bounded(self, q: "queue.Queue[Tuple[str, Any]]", item: Tuple[str, Any]) -> None:
        # Never block the shared reader thread on one slow or abandoned consumer:
        # a full queue drops its oldest event and keeps the newest.
        try:
            q.put_nowait(item)
            return
        except queue.Full:
            pass
        try:
            q.get_nowait()
        except queue.Empty:
            pass
        try:
            q.put_nowait(item)
        except queue.Full:
            pass

    def _fail_all_queues(self, reason: str) -> None:
        with self._q_lock:
            for q in self._queues.values():
                self._enqueue_bounded(q, ("err", reason))
            self._queues.clear()

    def set_radix_delta_callback(
        self, cb: Optional[Callable[[bool, List[Tuple[bool, int]]], None]]
    ) -> None:
        with self._radix_lock:
            self._on_radix_delta = cb

    def _reset_radix_state(self) -> None:
        with self._radix_lock:
            had_state = bool(self._radix_pages) or bool(self._radix_pending_events)
            self._radix_pages.clear()
            self._radix_pending_events.clear()
            if had_state:
                self._radix_pending_clear = True
                self._radix_seq += 1

    def _handle_radix_telemetry_parts(self, parts: Sequence[str]) -> None:
        try:
            cleared, events = parse_kv_delta_line(parts)
            if not cleared and not events:
                return
            with self._radix_lock:
                if cleared:
                    self._radix_pages.clear()
                    self._radix_pending_events.clear()
                    self._radix_pending_clear = True
                for is_ins, h in events:
                    if is_ins:
                        self._radix_pages.add(h)
                        self._radix_total_ins += 1
                    else:
                        self._radix_pages.discard(h)
                        self._radix_total_evict += 1
                    self._radix_pending_events.append((is_ins, h))
                self._radix_seq += 1
                cb = self._on_radix_delta
            if cb is not None:
                try:
                    cb(cleared, list(events))
                except Exception:
                    pass
        except Exception:
            pass

    def radix_snapshot(self, *, max_hashes: int = 8192) -> Dict[str, Any]:
        with self._radix_lock:
            hashes = sorted(self._radix_pages)
            truncated = len(hashes) > max_hashes
            if truncated:
                hashes = hashes[:max_hashes]
            return {
                "page_tokens": self._radix_page_tokens,
                "seq": self._radix_seq,
                "resident_count": len(self._radix_pages),
                "total_inserts": self._radix_total_ins,
                "total_evictions": self._radix_total_evict,
                "resident_hashes": [f"{h:016x}" for h in hashes],
                "truncated": truncated,
            }

    def peek_radix_delta(self) -> Dict[str, Any]:
        """Return compact pending Radix KV deltas without clearing until ack_radix_delta(seq)."""
        with self._radix_lock:
            ins_set: Set[int] = set()
            evict_set: Set[int] = set()
            for is_ins, h in self._radix_pending_events:
                if is_ins:
                    evict_set.discard(h)
                    ins_set.add(h)
                else:
                    ins_set.discard(h)
                    evict_set.add(h)
            return {
                "page_tokens": self._radix_page_tokens,
                "seq": self._radix_seq,
                "clear": self._radix_pending_clear,
                "ins": [f"{h:016x}" for h in sorted(ins_set)],
                "evict": [f"{h:016x}" for h in sorted(evict_set)],
                "resident_count": len(self._radix_pages),
            }

    def ack_radix_delta(self, seq: int) -> None:
        with self._radix_lock:
            if seq >= self._radix_seq:
                self._radix_pending_clear = False
                self._radix_pending_events.clear()

    def _batch_reader_loop(self) -> None:
        proc = self.proc
        if proc is None or proc.stdout is None:
            return
        fd = proc.stdout.fileno()
        while not self._stop_ev.is_set():
            try:
                line = self._read_line_fd(fd, deadline=None, cancel_event=self._stop_ev, poll_s=0.25)
            except (ValueError, OSError):
                break
            if line is None or line == "":
                break
            s = line.strip()
            if not s:
                continue
            parts = s.split()
            tag = parts[0]
            if tag == "TOK" and len(parts) >= 3:
                rid, tid = parts[1], int(parts[2])
                with self._q_lock:
                    q = self._queues.get(rid)
                if q is not None:
                    self._enqueue_bounded(q, ("tokens", [tid]))
            elif tag == "DONE" and len(parts) >= 2:
                rid = parts[1]
                stats: Dict[str, Any] = {
                    "completion_tokens": int(parts[2]) if len(parts) > 2 and "=" not in parts[2] else 0,
                    "prefill_tps": float(parts[3]) if len(parts) > 3 and "=" not in parts[3] else 0.0,
                    "decode_tps": float(parts[4]) if len(parts) > 4 and "=" not in parts[4] else 0.0,
                    "avg_accept": float(parts[5]) if len(parts) > 5 and "=" not in parts[5] else 1.0,
                }
                stats.update(_parse_done_kv_extras(parts, 2))
                with self._q_lock:
                    q = self._queues.pop(rid, None)
                if q is not None:
                    self._enqueue_bounded(q, ("done", stats))
            elif tag == "ERR" and len(parts) >= 2:
                rid = parts[1]
                msg = " ".join(parts[2:]) if len(parts) > 2 else "engine error"
                with self._q_lock:
                    q = self._queues.pop(rid, None)
                if q is not None:
                    self._enqueue_bounded(q, ("err", msg))
            elif tag in ("KV_DELTA", "KV_INS", "KV_EVICT"):
                self._handle_radix_telemetry_parts(parts)
        self._fail_all_queues("Engine process exited unexpectedly")

    def start(self) -> None:
        self.stop()
        self._stop_ev.clear()
        self._stdout_buf.clear()
        print(f"[serve] Starting engine: {' '.join(shlex.quote(c) for c in self.cmd)}", flush=True)
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
            env=_engine_subprocess_env(
                extra_env=self.extra_env,
                gpu_profile=self.gpu_profile,
                max_cpu_threads=self.max_cpu_threads,
            ),
        )
        assert self.proc.stdout is not None
        stdout_fd = self.proc.stdout.fileno()
        deadline = time.monotonic() + self.startup_timeout_s
        while True:
            try:
                line = self._read_line_fd(stdout_fd, deadline, self._stop_ev)
            except TimeoutError:
                self.stop()
                raise TimeoutError(f"Engine did not emit READY within {self.startup_timeout_s:.1f}s")
            if line is None:
                self.stop()
                raise RuntimeError("Engine startup cancelled")
            if line == "":
                rc = self.proc.wait()
                self.proc = None
                raise RuntimeError(f"Engine exited before READY (rc={rc})")
            s = line.strip()
            if s == "READY" or s.startswith("READY "):
                if self._start_count > 0:
                    self.restarts += 1
                self._start_count += 1
                print(f"[serve] Engine {s} (batch_mode={self.batch_mode}).", flush=True)
                if self.batch_mode:
                    self._reader_thread = threading.Thread(target=self._batch_reader_loop, daemon=True)
                    self._reader_thread.start()
                return
            if s:
                print(f"[engine] {s}", flush=True)

    def stop(self) -> None:
        self._stop_ev.set()
        self._fail_all_queues("Engine worker stopped")
        self._reset_radix_state()
        proc = self.proc
        self.proc = None
        if proc is not None:
            if proc.poll() is None:
                try:
                    if proc.stdin is not None:
                        proc.stdin.write("QUIT\n")
                        proc.stdin.flush()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                        try:
                            proc.wait(timeout=2.0)
                        except Exception:
                            pass
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
            else:
                try:
                    proc.wait(timeout=0.5)
                except Exception:
                    pass
            for s in (proc.stdin, proc.stdout):
                if s is not None:
                    try:
                        s.close()
                    except Exception:
                        pass
        rt = self._reader_thread
        self._reader_thread = None
        if rt is not None and rt.is_alive() and rt is not threading.current_thread():
            rt.join(timeout=2.0)

    def is_ready(self) -> bool:
        proc = self.proc
        return proc is not None and proc.poll() is None and not self._stop_ev.is_set()

    def backend_status(self) -> str:
        proc = self.proc
        if proc is None:
            return "stopped"
        if proc.poll() is None:
            return "ready"
        return "crashed"

    def _send_batch_cancel(self, rid: str) -> None:
        with self.lock:
            proc = self.proc
            if proc is None or proc.poll() is not None or proc.stdin is None:
                return
            try:
                proc.stdin.write(f"CANCEL {rid}\n")
                proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                pass

    def stream_tokens(
        self,
        prompt_ids: List[int],
        max_new: int,
        stop_ids: List[int],
        mode: Optional[str] = None,
        timeout_s: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
        sampling: Optional[Dict[str, Any]] = None,
        vis_shm: Optional[str] = None,
        aud_shm: Optional[str] = None,
    ) -> Iterable[Tuple[str, Any]]:
        stops_csv = ",".join(str(x) for x in stop_ids) if stop_ids else "-"
        prompt_csv = ",".join(str(x) for x in prompt_ids)
        eff_vis_shm: Optional[str] = vis_shm
        if eff_vis_shm is None and isinstance(sampling, dict):
            raw_vs = sampling.get("vis_shm")
            if isinstance(raw_vs, str) and raw_vs.strip():
                eff_vis_shm = raw_vs.strip()
        elif isinstance(eff_vis_shm, str):
            eff_vis_shm = eff_vis_shm.strip() or None
        eff_aud_shm: Optional[str] = aud_shm
        if eff_aud_shm is None and isinstance(sampling, dict):
            raw_as = sampling.get("aud_shm")
            if isinstance(raw_as, str) and raw_as.strip():
                eff_aud_shm = raw_as.strip()
        elif isinstance(eff_aud_shm, str):
            eff_aud_shm = eff_aud_shm.strip() or None
        now = time.monotonic()
        req_timeout = getattr(self, "request_timeout_s", 0.0) or 0.0
        stall_cfg = getattr(self, "token_stall_timeout_s", 300.0) or 0.0
        hard_timeout = timeout_s if timeout_s is not None else (req_timeout if req_timeout > 0 else None)
        hard_deadline = (now + hard_timeout) if hard_timeout is not None else None
        stall_window = stall_cfg if stall_cfg > 0 else None
        stall_deadline = (now + stall_window) if (timeout_s is None and stall_window is not None) else None

        def _next_deadline() -> Optional[float]:
            if hard_deadline is not None and stall_deadline is not None:
                return min(hard_deadline, stall_deadline)
            return hard_deadline if hard_deadline is not None else stall_deadline
        grammar_kv: List[str] = []
        if sampling:
            gmode = str(sampling.get("grammar_mode") or "none").strip().lower()
            if gmode in ("json_object", "json_value"):
                grammar_kv.append(f"grammar={gmode}")
            raw_skeys = sampling.get("schema_keys")
            if isinstance(raw_skeys, (list, tuple)) and raw_skeys:
                clean_keys = [
                    str(k).strip()
                    for k in raw_skeys
                    if isinstance(k, str) and k.strip() and not any(ch in k for ch in (",", "=", " ", "\t", "\n", "\r"))
                ]
                if clean_keys:
                    grammar_kv.append(f"schema_keys={','.join(clean_keys)}")

        if self.batch_mode:
            rid = uuid.uuid4().hex[:12]
            q: "queue.Queue[Tuple[str, Any]]" = queue.Queue(maxsize=self.max_queue_size)
            with self._q_lock:
                if len(self._queues) >= self.max_inflight:
                    raise RuntimeError(f"Server overloaded: {self.max_inflight} inflight requests")
                self._queues[rid] = q
            batch_kv: List[str] = list(grammar_kv)
            if sampling:
                temp = float(sampling.get("temperature", 0.0) or 0.0)
                top_p = float(sampling.get("top_p", 1.0) if sampling.get("top_p") is not None else 1.0)
                top_k = int(sampling.get("top_k", 0) or 0)
                min_p = float(sampling.get("min_p", 0.0) or 0.0)
                raw_think_temp = sampling.get("think_temperature")
                think_temp = float(raw_think_temp) if raw_think_temp is not None else None
                pres = float(sampling.get("presence_penalty", 0.0) or 0.0)
                freq = float(sampling.get("frequency_penalty", 0.0) or 0.0)
                rep = float(sampling.get("repetition_penalty", 1.0) if sampling.get("repetition_penalty") is not None else 1.0)
                seed = sampling.get("seed")
                has_nonzero_temp = temp > 0.0 or (think_temp is not None and think_temp > 0.0)
                if has_nonzero_temp:
                    batch_kv.append(f"temp={temp:g}")
                    if 0.0 < top_p < 1.0:
                        batch_kv.append(f"top_p={top_p:g}")
                    if top_k > 0:
                        batch_kv.append(f"top_k={top_k}")
                    if min_p > 0.0:
                        batch_kv.append(f"min_p={min_p:g}")
                if think_temp is not None:
                    batch_kv.append(f"think_temp={think_temp:g}")
                if pres != 0.0:
                    batch_kv.append(f"pres={pres:g}")
                if freq != 0.0:
                    batch_kv.append(f"freq={freq:g}")
                if rep != 1.0 and rep > 0.0:
                    batch_kv.append(f"rep={rep:g}")
                if seed is not None:
                    try:
                        batch_kv.append(f"seed={int(seed) & 0xFFFFFFFFFFFFFFFF}")
                    except Exception:
                        pass
                raw_tb = sampling.get("thinking_token_budget")
                if raw_tb is not None:
                    tb_val = int(raw_tb)
                    if tb_val > 0:
                        batch_kv.append(f"think_budget={tb_val}")
                    elif tb_val == 0:
                        batch_kv.append("think_budget=0")
                if bool(sampling.get("starts_in_think", False)):
                    batch_kv.append("in_think=1")
            if eff_vis_shm:
                batch_kv.append(f"vis_shm={eff_vis_shm}")
            if eff_aud_shm:
                batch_kv.append(f"aud_shm={eff_aud_shm}")
            batch_suffix = (" " + " ".join(batch_kv)) if batch_kv else ""
            req_line = f"ADD {rid} {max_new} {stops_csv} {prompt_csv}{batch_suffix}\n"
            submitted = False
            completed = False
            try:
                with self.lock:
                    if self.proc is None or self.proc.poll() is not None:
                        self.start()
                    assert self.proc is not None and self.proc.stdin is not None
                    self.proc.stdin.write(req_line)
                    self.proc.stdin.flush()
                    submitted = True
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    active_deadline = _next_deadline()
                    if active_deadline is not None:
                        rem = active_deadline - time.monotonic()
                        if rem <= 0:
                            if stall_deadline is not None and (hard_deadline is None or stall_deadline <= hard_deadline):
                                raise TimeoutError(f"Request {rid} stalled without tokens for {stall_window:.0f}s")
                            raise TimeoutError(f"Request {rid} exceeded deadline")
                        wait_s = min(0.25, rem)
                    else:
                        wait_s = 0.25
                    try:
                        ev, payload = q.get(timeout=wait_s)
                    except queue.Empty:
                        continue
                    if ev in ("tokens", "tok") and stall_window is not None and timeout_s is None:
                        stall_deadline = time.monotonic() + stall_window
                    if ev == "err":
                        completed = True
                        raise ValueError(str(payload))
                    if ev == "done":
                        completed = True
                        yield (ev, payload)
                        return
                    yield (ev, payload)
            finally:
                with self._q_lock:
                    self._queues.pop(rid, None)
                if submitted and not completed:
                    self._send_batch_cancel(rid)
                if eff_vis_shm:
                    _unlink_vis_shm_if_exists(eff_vis_shm)
                if eff_aud_shm:
                    _unlink_aud_shm_if_exists(eff_aud_shm)

        use_mode = mode or self.default_mode
        sp_suffix = ""
        if sampling:
            kv_parts: List[str] = []
            temp = float(sampling.get("temperature", 0.0) or 0.0)
            top_p = float(sampling.get("top_p", 1.0) if sampling.get("top_p") is not None else 1.0)
            top_k = int(sampling.get("top_k", 0) or 0)
            min_p = float(sampling.get("min_p", 0.0) or 0.0)
            raw_think_temp = sampling.get("think_temperature")
            think_temp = float(raw_think_temp) if raw_think_temp is not None else None
            starts_in_think = bool(sampling.get("starts_in_think", False))
            raw_think_budget = sampling.get("thinking_token_budget")
            think_budget = int(raw_think_budget) if raw_think_budget is not None else 0
            pres = float(sampling.get("presence_penalty", 0.0) or 0.0)
            freq = float(sampling.get("frequency_penalty", 0.0) or 0.0)
            rep = float(sampling.get("repetition_penalty", 1.0) if sampling.get("repetition_penalty") is not None else 1.0)
            seed = sampling.get("seed")
            cmd0 = Path(self.cmd[0]).name.lower() if self.cmd else ""
            supports_think_temp = ("qwen4_fast" not in cmd0 or "qwen4_fast_iq" in cmd0)
            supports_think_budget = ("lamq" not in cmd0) and ("qwen4_fast" not in cmd0 or "qwen4_fast_iq" in cmd0)
            has_nonzero_temp = temp > 0.0 or (
                supports_think_temp and think_temp is not None and think_temp > 0.0
            )
            if has_nonzero_temp:
                kv_parts.append(f"temp={temp:g}")
                if 0.0 < top_p < 1.0:
                    kv_parts.append(f"top_p={top_p:g}")
                if top_k > 0:
                    kv_parts.append(f"top_k={top_k}")
                if min_p > 0.0:
                    kv_parts.append(f"min_p={min_p:g}")
            if supports_think_temp and think_temp is not None:
                kv_parts.append(f"think_temp={think_temp:g}")
                if starts_in_think:
                    kv_parts.append("in_think=1")
            if supports_think_budget and think_budget > 0:
                kv_parts.append(f"think_budget={think_budget}")
            if pres != 0.0:
                kv_parts.append(f"pres={pres:g}")
            if freq != 0.0:
                kv_parts.append(f"freq={freq:g}")
            if rep != 1.0 and rep > 0.0:
                kv_parts.append(f"rep={rep:g}")
            if seed is not None:
                try:
                    kv_parts.append(f"seed={int(seed) & 0xFFFFFFFFFFFFFFFF}")
                except Exception:
                    pass
            if grammar_kv:
                kv_parts.extend(grammar_kv)
            if eff_vis_shm:
                kv_parts.append(f"vis_shm={eff_vis_shm}")
            if eff_aud_shm:
                kv_parts.append(f"aud_shm={eff_aud_shm}")
            if kv_parts:
                sp_suffix = " " + " ".join(kv_parts)
        else:
            extra_shm: List[str] = []
            if eff_vis_shm:
                extra_shm.append(f"vis_shm={eff_vis_shm}")
            if eff_aud_shm:
                extra_shm.append(f"aud_shm={eff_aud_shm}")
            if extra_shm:
                sp_suffix = " " + " ".join(extra_shm)
        req_line = f"GEN {use_mode} {max_new} {stops_csv} {prompt_csv}{sp_suffix}\n"
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self.start()
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
            try:
                self.proc.stdin.write(req_line)
                self.proc.stdin.flush()
            except BrokenPipeError:
                self.start()
                assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
                self.proc.stdin.write(req_line)
                self.proc.stdin.flush()

            stdout_fd = self.proc.stdout.fileno()
            turn_finished = False
            try:
                while True:
                    active_deadline = _next_deadline()
                    if active_deadline is None:
                        active_deadline = time.monotonic() + 86400.0
                    try:
                        line = self._read_line_fd(stdout_fd, active_deadline, cancel_event)
                    except TimeoutError:
                        turn_finished = True
                        self.stop()
                        raise TimeoutError("Single-user generation stalled or exceeded deadline; worker restarted")
                    if line is None:
                        # Cooperative CANCEL keeps warm engine + prefix KV cache intact!
                        cancelled_clean = False
                        if self.proc is not None and self.proc.poll() is None and self.proc.stdin is not None:
                            try:
                                self.proc.stdin.write("CANCEL\n")
                                self.proc.stdin.flush()
                                c_deadline = time.monotonic() + 2.0
                                while True:
                                    cline = self._read_line_fd(stdout_fd, c_deadline, None)
                                    if not cline:
                                        break
                                    cs = cline.strip()
                                    if cs.startswith("DONE ") or cs.startswith("ERR "):
                                        cancelled_clean = True
                                        break
                            except Exception:
                                cancelled_clean = False
                        turn_finished = True
                        if not cancelled_clean:
                            self.stop()
                        return
                    if line == "":
                        turn_finished = True
                        rc = self.proc.wait()
                        self.proc = None
                        raise RuntimeError(f"Engine process crashed mid-generation (rc={rc})")
                    s = line.strip()
                    if not s:
                        continue
                    if s.startswith("T "):
                        if stall_window is not None and timeout_s is None:
                            stall_deadline = time.monotonic() + stall_window
                        ids = [int(x) for x in s[2:].split(",") if x]
                        yield ("tokens", ids)
                    elif s.startswith("DONE "):
                        turn_finished = True
                        parts = s.split()
                        stats: Dict[str, Any] = {
                            "completion_tokens": int(parts[1]) if len(parts) > 1 and "=" not in parts[1] else 0,
                            "prefill_tps": float(parts[2]) if len(parts) > 2 and "=" not in parts[2] else 0.0,
                            "decode_tps": float(parts[3]) if len(parts) > 3 and "=" not in parts[3] else 0.0,
                            "avg_accept": float(parts[4]) if len(parts) > 4 and "=" not in parts[4] else 1.0,
                        }
                        stats.update(_parse_done_kv_extras(parts, 1))
                        yield ("done", stats)
                        return
                    elif s.startswith("ERR "):
                        turn_finished = True
                        raise ValueError(s[4:])
            finally:
                # If caller exited early (e.g. client disconnect / GeneratorExit), drain remaining
                # engine output up to DONE/ERR before releasing self.lock so --serve-stdin stays synced.
                if not turn_finished and self.proc is not None and self.proc.poll() is None:
                    if self.proc.stdin is not None:
                        try:
                            self.proc.stdin.write("CANCEL\n")
                            self.proc.stdin.flush()
                        except Exception:
                            pass
                    drain_cap = _next_deadline()
                    drain_deadline = min(drain_cap, time.monotonic() + 2.0) if drain_cap is not None else (time.monotonic() + 2.0)
                    if True:
                        try:
                            while True:
                                dline = self._read_line_fd(stdout_fd, drain_deadline, None)
                                if not dline:
                                    self.stop()
                                    break
                                ds = dline.strip()
                                if ds.startswith("DONE ") or ds.startswith("ERR "):
                                    break
                        except Exception:
                            self.stop()
                if eff_vis_shm:
                    _unlink_vis_shm_if_exists(eff_vis_shm)
                if eff_aud_shm:
                    _unlink_aud_shm_if_exists(eff_aud_shm)

def _extract_vision_path_from_cmd(cmd: Sequence[Any]) -> Optional[str]:
    tokens = [str(tok).strip() for tok in (cmd or ())]
    for i, s in enumerate(tokens):
        if s in ("--vision", "--mmproj", "--vision-weights"):
            if i + 1 < len(tokens) and tokens[i + 1]:
                return tokens[i + 1]
        for pref in ("--vision=", "--mmproj=", "--vision-weights="):
            if s.startswith(pref):
                val = s[len(pref):].strip()
                if val:
                    return val
    return None


def _has_vision_flag_in_cmd(cmd: Sequence[Any]) -> bool:
    for tok in (cmd or ()):
        s = str(tok).strip()
        if s in ("--vision", "--mmproj", "--vision-weights") or s.startswith(("--vision=", "--mmproj=", "--vision-weights=")):
            return True
    return False


def _has_audio_in_vision_cmd(cmd: Sequence[Any]) -> bool:
    return inspect_g4vis_supports_audio(_extract_vision_path_from_cmd(cmd))


def _unlink_vis_shm_if_exists(vis_shm: Optional[str]) -> None:
    if not vis_shm or not isinstance(vis_shm, str):
        return
    clean = vis_shm.strip()
    if not clean.startswith("zako_vis_") or "/" in clean or "\\" in clean or ".." in clean:
        return
    try:
        os.unlink(os.path.join("/dev/shm", clean))
    except FileNotFoundError:
        pass
    except OSError:
        pass


def _unlink_aud_shm_if_exists(aud_shm: Optional[str]) -> None:
    if not aud_shm or not isinstance(aud_shm, str):
        return
    clean = aud_shm.strip()
    if not clean.startswith("zako_aud_") or "/" in clean or "\\" in clean or ".." in clean:
        return
    try:
        os.unlink(os.path.join("/dev/shm", clean))
    except FileNotFoundError:
        pass
    except OSError:
        pass


def _extract_max_seq_from_cmd(cmd: Sequence[str]) -> Optional[int]:
    items = list(cmd or ())
    for i, tok in enumerate(items):
        if tok == "--max-seq" and i + 1 < len(items):
            try:
                val = int(items[i + 1])
                if val > 0:
                    return val
            except ValueError:
                pass
        elif isinstance(tok, str) and tok.startswith("--max-seq="):
            try:
                val = int(tok.split("=", 1)[1])
                if val > 0:
                    return val
            except ValueError:
                pass
    return None


def _extract_max_slots_from_cmd(cmd: Sequence[str]) -> Optional[int]:
    items = list(cmd or ())
    for i, tok in enumerate(items):
        if tok == "--max-slots" and i + 1 < len(items):
            try:
                val = int(items[i + 1])
                if val > 0:
                    return val
            except ValueError:
                pass
        elif isinstance(tok, str) and tok.startswith("--max-slots="):
            try:
                val = int(tok.split("=", 1)[1])
                if val > 0:
                    return val
            except ValueError:
                pass
    return None


def _extract_kv_mode_from_cmd(cmd: Sequence[str]) -> Optional[str]:
    items = list(cmd or ())
    for i, tok in enumerate(items):
        if tok in ("--kv", "--kv-mode") and i + 1 < len(items):
            val = str(items[i + 1]).strip().lower()
            if val:
                return val
        elif isinstance(tok, str) and (tok.startswith("--kv=") or tok.startswith("--kv-mode=")):
            val = tok.split("=", 1)[1].strip().lower()
            if val:
                return val
    return None


_WEIGHT_CMD_FLAGS = frozenset({
    "--model",
    "--model-dir",
    "--ple-gguf",
    "--dflash",
    "--assistant",
    "--vision",
    "--lamq-experts",
    "--lamq-meta",
    "--expert-profile",
})
_WEIGHT_FILE_SUFFIXES = frozenset({
    ".q4iq",
    ".gguf",
    ".q4b",
    ".g4fp4",
    ".g4as",
    ".g4vis",
    ".safetensors",
    ".bin",
})


def _extract_weight_paths_from_cmd(cmd: Sequence[str]) -> List[str]:
    """Extract weight/drafter file or directory paths referenced by an engine command."""
    paths: List[str] = []
    seen: set[str] = set()
    items = list(cmd or ())
    for idx, tok in enumerate(items):
        if tok in _WEIGHT_CMD_FLAGS and idx + 1 < len(items):
            val = items[idx + 1]
            if val and val not in seen:
                seen.add(val)
                paths.append(val)
    return paths


def evict_page_cache(paths: Iterable[Union[str, Path]]) -> int:
    """Drop OS page cache for weight files via posix_fadvise(POSIX_FADV_DONTNEED).

    Safe no-op on platforms without os.posix_fadvise or for missing/unreadable paths.
    Returns the number of files advised.
    """
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None:
        return 0

    targets: List[Path] = []
    seen: set[str] = set()

    def _add_file(p: Path) -> None:
        try:
            if not p.is_file():
                return
            key = str(p.resolve())
        except OSError:
            return
        if key not in seen:
            seen.add(key)
            targets.append(p)

    for raw in paths or ():
        if not raw:
            continue
        p = Path(raw)
        try:
            if p.is_file():
                _add_file(p)
            elif p.is_dir():
                for child in sorted(p.iterdir()):
                    if child.is_file() and child.suffix.lower() in _WEIGHT_FILE_SUFFIXES:
                        _add_file(child)
        except OSError:
            continue

    advised = 0
    for target in targets:
        fd: Optional[int] = None
        try:
            fd = os.open(str(target), os.O_RDONLY)
            fadvise(fd, 0, 0, dontneed)
            advised += 1
        except OSError:
            pass
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
    return advised
