#!/usr/bin/env python3
"""
qwen4_fast OpenAI-compatible HTTP/SSE server (OpenCode / Cursor / OpenAI SDK ready).

Wraps the persistent `--serve-stdin` native C++/CUDA engine (`./qwen4_fast` or `./qwen4_fast_iq`)
using Python's stdlib ThreadingHTTPServer + Qwen4's exact Hugging Face tokenizer & Jinja chat template.
Zero extra dependencies beyond `transformers` / `tokenizers` / `jinja2` already installed by deploy.sh.

Supports:
  - GET  /health
  - GET  /v1/models
  - POST /v1/chat/completions (streaming SSE + non-streaming JSON)
  - Qwen4 <think>...</think> -> OpenAI `reasoning_content`
  - Qwen4 <tool_call><function=...><parameter=...> -> OpenAI `tool_calls` (multi-turn safe)
"""
from __future__ import annotations

import argparse
import codecs
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import queue
import select
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


STOP_TOKEN_IM_END = 248046      # <|im_end|>
STOP_TOKEN_EOS = 248044         # <|endoftext|>
TOK_TOOL_CALL_START = 248058    # <tool_call>
TOK_TOOL_CALL_END = 248059      # </tool_call>
TOK_THINK_START = 248068        # <think>
TOK_THINK_END = 248069          # </think>

DEFAULT_MODEL_ID = "qwen4-35b-a3b"


def detect_nvidia_gpu() -> Tuple[str, int, int]:
    """Return (gpu_name, vram_mb, sm_major) via nvidia-smi, or ('', 0, 0) if unavailable."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        name = parts[0]
        vram_mb = int(float(parts[1]))
        cc_major = int(parts[2].split(".")[0])
        return name, vram_mb, cc_major
    except Exception:
        return "", 0, 0


def _exe(path: Path) -> Path:
    if os.name == "nt":
        win_p = path.with_suffix(".exe")
        if win_p.exists():
            return win_p
    return path


def build_default_engine_cmd(
    repo_root: Path,
    models_dir: Path,
    track: str,
    prec_flag: str,
    max_seq: Optional[int],
    kv_mode: Optional[str],
    expert_profile: Optional[str],
    spec_mode: str = "hybrid",
    dflash_path: Optional[str] = None,
    vram_target_mib: float = 12350.0,
    model_dir_override: Optional[str] = None,
) -> Tuple[List[str], str]:
    """Auto-detect binary, weights, KV precision, and hardware-specific backend (lamq14 / nvfp4 / iq3_xxs)."""
    gpu_name, vram_mb, cc_major = detect_nvidia_gpu()
    lamq14_bin = _exe(repo_root / "zako-lamq14")
    nvfp4_bin = _exe(repo_root / "qwen4_fast")
    iq_bin = _exe(repo_root / "zako-core") if _exe(repo_root / "zako-core").exists() else _exe(repo_root / "qwen4_fast_iq")

    lamq_dir_cands = [
        Path(model_dir_override) if model_dir_override else None,
        models_dir / "Qwen4-35B-A3B-LookAtMyQuant-14.7GB",
        repo_root.parent.parent / "models" / "Qwen4-35B-A3B-LookAtMyQuant-14.7GB",
    ]
    lamq_dir = next((p for p in lamq_dir_cands if p is not None and p.exists()), None)

    if track == "auto":
        nvfp4_weights = models_dir / "nvfp4" / "qwen4_gpu.q4b"
        iq_weights = models_dir / "iq3_xxs" / "qwen4_iq.q4iq"
        if cc_major >= 12 and lamq14_bin.exists() and lamq_dir is not None:
            track = "lamq14"
        elif cc_major >= 12 and vram_mb >= 28000 and nvfp4_bin.exists() and nvfp4_weights.exists():
            track = "nvfp4"
        elif iq_bin.exists() and iq_weights.exists():
            track = "iq3_xxs"
        elif nvfp4_bin.exists() and nvfp4_weights.exists():
            track = "nvfp4"
        else:
            track = "iq3_xxs"

    if track == "lamq14":
        if not lamq14_bin.exists():
            raise FileNotFoundError(f"Blackwell LAMQ14 binary not found: {lamq14_bin}. Run `make -C engines/zako lamq14`.")
        if lamq_dir is None:
            raise FileNotFoundError("LAMQ14 model directory not found (pass --model-dir).")
        seq = max_seq or 262144
        eff_spec = "dflash2" if spec_mode == "dflash" else spec_mode
        if eff_spec == "hybrid-copy":
            eff_spec = "hybrid"
        df = dflash_path
        if not df:
            for cand in (
                models_dir / "DFlash2" / "dflash2_q4.q4iq",
                repo_root.parent.parent / "models" / "DFlash2" / "dflash2_q4.q4iq",
            ):
                if cand.exists():
                    df = str(cand)
                    break
        cmd = [
            str(lamq14_bin),
            "--model-dir", str(lamq_dir),
            "--max-seq", str(seq),
            "--vram-target-mib", f"{vram_target_mib:g}",
            "--spec-mode", eff_spec,
            "--serve-stdin",
        ]
        if df and eff_spec in ("dflash2", "hybrid"):
            cmd.extend(["--dflash", df])
        desc = f"lamq14 (sm_120a, spec={eff_spec}, max_seq={seq}, vram_target={vram_target_mib:g}MiB, gpu={gpu_name or 'Blackwell'})"
        return cmd, desc

    if track == "nvfp4":
        binary = nvfp4_bin
        if not binary.exists():
            raise FileNotFoundError(f"Engine binary not found: {binary}. Run deploy.sh / deploy.ps1 first.")
        seq = max_seq or 262144
        kv = kv_mode or "fp8"
        cmd = [
            str(binary),
            "--model", str(models_dir / "nvfp4" / "qwen4_gpu.q4b"),
            "--dflash", str(models_dir / "nvfp4" / "dflash2.q4b"),
            "--ple-dir", str(models_dir / "nvfp4" / "ple_fp8"),
            prec_flag,
            "--max-seq", str(seq),
            "--kv", kv,
            "--serve-stdin",
        ]
        desc = f"nvfp4 ({prec_flag}, kv={kv}, max_seq={seq}, gpu={gpu_name or 'CUDA'})"
        return cmd, desc

    binary = iq_bin
    if not binary.exists():
        raise FileNotFoundError(f"Engine binary not found: {binary}. Run deploy.sh / deploy.ps1 first.")
    seq = max_seq or 65536
    if kv_mode:
        kv = kv_mode
    elif vram_mb >= 22000:
        kv = "bf16"
    else:
        kv = "int8"

    cmd = [
        str(binary),
        "--model", str(models_dir / "iq3_xxs" / "qwen4_iq.q4iq"),
        "--ple-gguf", str(models_dir / "iq3_xxs" / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf"),
        "--dflash", str(models_dir / "iq3_xxs" / "dflash2_q4.q4iq"),
        "--max-seq", str(seq),
        "--kv", kv,
        "--serve-stdin",
    ]
    prof = expert_profile
    if not prof and 0 < vram_mb < 15000:
        cand_a = repo_root / "profiles" / "expert_profile_q4ep.bin"
        cand_b = models_dir / "iq3_xxs" / "expert_profile_q4ep.bin"
        if cand_a.exists():
            prof = str(cand_a)
        elif cand_b.exists():
            prof = str(cand_b)
    if prof:
        cmd.extend(["--expert-profile", prof])
    desc = f"iq3_xxs (kv={kv}, max_seq={seq}, gpu={gpu_name or 'CUDA'})"
    return cmd, desc


def normalize_messages_for_qwen4(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize OpenAI messages so Qwen4's chat_template.jinja never trips on JSON-string tool args."""
    out: List[Dict[str, Any]] = []
    for raw in messages:
        msg = dict(raw)
        if msg.get("content") is None:
            msg["content"] = ""
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            fixed_calls = []
            for tc in msg["tool_calls"]:
                tc_copy = dict(tc)
                fn = dict(tc_copy.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    s = args.strip()
                    if not s:
                        fn["arguments"] = {}
                    else:
                        try:
                            parsed = json.loads(s)
                            fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                        except Exception:
                            fn["arguments"] = {"raw": s}
                elif args is None:
                    fn["arguments"] = {}
                tc_copy["function"] = fn
                fixed_calls.append(tc_copy)
            msg["tool_calls"] = fixed_calls
        out.append(msg)
    return out


def coerce_param_value(raw_val: str, schema: Optional[Dict[str, Any]]) -> Any:
    """Coerce XML parameter string according to the declared tool JSON schema when present."""
    val = raw_val
    ptype = (schema or {}).get("type")
    if ptype == "string":
        return val
    stripped = val.strip()
    if ptype == "boolean":
        if stripped.lower() == "true":
            return True
        if stripped.lower() == "false":
            return False
    if ptype == "integer":
        try:
            return int(stripped)
        except ValueError:
            pass
    if ptype == "number":
        try:
            return float(stripped)
        except ValueError:
            pass
    if ptype in ("array", "object") or ptype is None:
        if stripped and stripped[0] in "[{\"0123456789-tfn":
            try:
                parsed = json.loads(stripped)
                if ptype is None and isinstance(parsed, (dict, list, bool, int, float)):
                    return parsed
                if ptype == "array" and isinstance(parsed, list):
                    return parsed
                if ptype == "object" and isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
    return val


def parse_qwen4_tool_call(body: str, tools: Optional[List[Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
    """Parse a single Qwen4 <tool_call>...</tool_call> inner body into an OpenAI function call dict."""
    text = body.strip()
    if not text:
        return None

    # Build schema lookup by function name -> property schemas
    prop_schemas: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for t in (tools or []):
        fn = t.get("function") if isinstance(t, dict) and "function" in t else t
        if isinstance(fn, dict) and fn.get("name"):
            params = fn.get("parameters") or {}
            props = params.get("properties") if isinstance(params, dict) else {}
            prop_schemas[fn["name"]] = props if isinstance(props, dict) else {}

    # Primary Qwen4 format: <function=name><parameter=k>v</parameter></function>
    m_fn = re.search(r"<function=([^>\s]+)>([\s\S]*?)(?:</function>|$)", text)
    if m_fn:
        fn_name = m_fn.group(1).strip()
        fn_body = m_fn.group(2)
        fn_props = prop_schemas.get(fn_name, {})
        args: Dict[str, Any] = {}
        for pm in re.finditer(r"<parameter=([^>\s]+)>\r?\n?([\s\S]*?)\r?\n?</parameter>", fn_body):
            k = pm.group(1).strip()
            v = pm.group(2)
            args[k] = coerce_param_value(v, fn_props.get(k))
        return {
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {
                "name": fn_name,
                "arguments": json.dumps(args, ensure_ascii=False),
            },
        }

    # Fallback JSON format: {"name": "...", "arguments": {...}}
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and obj.get("name"):
            args = obj.get("arguments", {})
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            return {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {"name": str(obj["name"]), "arguments": args},
            }
    except Exception:
        pass
    return None


def _build_byte_decoder_trans() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return str.maketrans({chr(c): chr(b) for b, c in zip(bs, cs)})


_BYTE_DECODER_TRANS = _build_byte_decoder_trans()


class IncrementalDecoder:
    """Exact O(1) UTF-8-safe streaming BPE decoder (ByteLevel fast path + bounded fallback)."""

    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._pending: List[int] = []
        backend = getattr(tokenizer, "backend_tokenizer", None) or getattr(tokenizer, "_tok", None)
        self._id_to_token = getattr(backend, "id_to_token", None) if backend is not None else None
        self._byte_level = False
        if self._id_to_token is not None:
            if type(getattr(backend, "decoder", None)).__name__ == "ByteLevel":
                self._byte_level = True
            else:
                try:
                    probe = backend.encode(" ", add_special_tokens=False).ids
                    self._byte_level = len(probe) == 1 and self._id_to_token(probe[0]) == "Ġ"
                except Exception:
                    self._byte_level = False
        self._added: Dict[int, str] = {}
        if self._byte_level:
            raw_added = (
                backend.get_added_tokens_decoder()
                if hasattr(backend, "get_added_tokens_decoder")
                else getattr(tokenizer, "added_tokens_decoder", None)
            )
            if raw_added:
                self._added = {int(k): str(v.content if hasattr(v, "content") else v) for k, v in raw_added.items()}

    def reset(self) -> None:
        self._utf8.reset()
        self._pending.clear()

    def push(self, token_id: int) -> str:
        if self._byte_level:
            added_str = self._added.get(token_id)
            if added_str is not None:
                prefix = self._utf8.decode(b"", final=True)
                self._utf8.reset()
                return prefix + added_str
            tok_str = self._id_to_token(token_id)
            if not tok_str:
                return ""
            try:
                raw = tok_str.translate(_BYTE_DECODER_TRANS).encode("latin-1")
            except UnicodeEncodeError:
                prefix = self._utf8.decode(b"", final=True)
                self._utf8.reset()
                return prefix + tok_str
            return self._utf8.decode(raw, final=False)
        self._pending.append(token_id)
        text = self.tokenizer.decode(self._pending, skip_special_tokens=False)
        if not text.endswith("\ufffd") or len(self._pending) >= 4:
            self._pending.clear()
            return text
        return ""

    def flush(self) -> str:
        if self._byte_level:
            rem = self._utf8.decode(b"", final=True)
            self._utf8.reset()
            return rem
        if not self._pending:
            return ""
        text = self.tokenizer.decode(self._pending, skip_special_tokens=False)
        self._pending.clear()
        return text


class EngineWorker:
    """Thread-safe manager around `--serve-stdin` or concurrent `--serve-batch` CUDA engine.
    Enforces explicit lifecycle, bounded queues, request deadlines, and cancellation."""

    def __init__(
        self,
        cmd: List[str],
        default_mode: str = "hybrid",
        startup_timeout_s: float = 180.0,
        request_timeout_s: float = 600.0,
        max_queue_size: int = 4096,
        max_inflight: int = 64,
        auto_start: bool = True,
    ):
        self.cmd = cmd
        self.default_mode = default_mode
        self.batch_mode = "--serve-batch" in cmd
        self.startup_timeout_s = startup_timeout_s
        self.request_timeout_s = request_timeout_s
        self.max_queue_size = max_queue_size
        self.max_inflight = max_inflight
        self.proc: Optional[subprocess.Popen[str]] = None
        self.lock = threading.Lock()
        self._q_lock = threading.Lock()
        self._queues: Dict[str, "queue.Queue[Tuple[str, Any]]"] = {}
        self._stop_ev = threading.Event()
        self._reader_thread: Optional[threading.Thread] = None
        self._stdout_buf = bytearray()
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
        try:
            q.put(item, timeout=1.0)
        except queue.Full:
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
                stats = {
                    "completion_tokens": int(parts[2]) if len(parts) > 2 else 0,
                    "prefill_tps": float(parts[3]) if len(parts) > 3 else 0.0,
                    "decode_tps": float(parts[4]) if len(parts) > 4 else 0.0,
                    "avg_accept": 1.0,
                }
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
        proc = self.proc
        self.proc = None
        if proc is not None:
            if proc.poll() is None:
                try:
                    if proc.stdin is not None:
                        proc.stdin.write("QUIT\n")
                        proc.stdin.flush()
                    proc.wait(timeout=1.0)
                except Exception:
                    proc.kill()
                    try:
                        proc.wait(timeout=2)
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

    def stream_tokens(
        self,
        prompt_ids: List[int],
        max_new: int,
        stop_ids: List[int],
        mode: Optional[str] = None,
        timeout_s: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
        sampling: Optional[Dict[str, Any]] = None,
    ) -> Iterable[Tuple[str, Any]]:
        stops_csv = ",".join(str(x) for x in stop_ids) if stop_ids else "-"
        prompt_csv = ",".join(str(x) for x in prompt_ids)
        deadline = time.monotonic() + (timeout_s if timeout_s is not None else self.request_timeout_s)
        if self.batch_mode:
            rid = uuid.uuid4().hex[:12]
            q: "queue.Queue[Tuple[str, Any]]" = queue.Queue(maxsize=self.max_queue_size)
            with self._q_lock:
                if len(self._queues) >= self.max_inflight:
                    raise RuntimeError(f"Server overloaded: {self.max_inflight} inflight requests")
                self._queues[rid] = q
            req_line = f"ADD {rid} {max_new} {stops_csv} {prompt_csv}\n"
            try:
                with self.lock:
                    if self.proc is None or self.proc.poll() is not None:
                        self.start()
                    assert self.proc is not None and self.proc.stdin is not None
                    self.proc.stdin.write(req_line)
                    self.proc.stdin.flush()
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError(f"Request {rid} exceeded deadline")
                    try:
                        ev, payload = q.get(timeout=min(0.25, rem))
                    except queue.Empty:
                        continue
                    if ev == "err":
                        raise ValueError(str(payload))
                    yield (ev, payload)
                    if ev == "done":
                        return
            finally:
                with self._q_lock:
                    self._queues.pop(rid, None)

        use_mode = mode or self.default_mode
        sp_suffix = ""
        if sampling:
            kv_parts: List[str] = []
            temp = float(sampling.get("temperature", 0.0) or 0.0)
            top_p = float(sampling.get("top_p", 1.0) if sampling.get("top_p") is not None else 1.0)
            top_k = int(sampling.get("top_k", 0) or 0)
            pres = float(sampling.get("presence_penalty", 0.0) or 0.0)
            freq = float(sampling.get("frequency_penalty", 0.0) or 0.0)
            rep = float(sampling.get("repetition_penalty", 1.0) if sampling.get("repetition_penalty") is not None else 1.0)
            seed = sampling.get("seed")
            if temp > 0.0:
                kv_parts.append(f"temp={temp:g}")
                if 0.0 < top_p < 1.0:
                    kv_parts.append(f"top_p={top_p:g}")
                if top_k > 0:
                    kv_parts.append(f"top_k={top_k}")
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
            if kv_parts:
                sp_suffix = " " + " ".join(kv_parts)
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
            while True:
                try:
                    line = self._read_line_fd(stdout_fd, deadline, cancel_event)
                except TimeoutError:
                    self.stop()
                    raise TimeoutError("Single-user generation exceeded deadline; worker restarted")
                if line is None:
                    self.stop()
                    return
                if line == "":
                    rc = self.proc.wait()
                    self.proc = None
                    raise RuntimeError(f"Engine process crashed mid-generation (rc={rc})")
                s = line.strip()
                if not s:
                    continue
                if s.startswith("T "):
                    ids = [int(x) for x in s[2:].split(",") if x]
                    yield ("tokens", ids)
                elif s.startswith("DONE "):
                    parts = s.split()
                    stats = {
                        "completion_tokens": int(parts[1]) if len(parts) > 1 else 0,
                        "prefill_tps": float(parts[2]) if len(parts) > 2 else 0.0,
                        "decode_tps": float(parts[3]) if len(parts) > 3 else 0.0,
                        "avg_accept": float(parts[4]) if len(parts) > 4 else 1.0,
                    }
                    yield ("done", stats)
                    return
                elif s.startswith("ERR "):
                    raise ValueError(s[4:])


QWEN4_THINKING_SAMPLING: Dict[str, Any] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repetition_penalty": 1.0,
}
QWEN4_NON_THINKING_SAMPLING: Dict[str, Any] = {
    "temperature": 0.7,
    "top_p": 0.80,
    "top_k": 20,
    "presence_penalty": 1.5,
    "frequency_penalty": 0.0,
    "repetition_penalty": 1.0,
}
GREEDY_SAMPLING: Dict[str, Any] = {
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": 0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repetition_penalty": 1.0,
}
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
    ):
        self.worker = worker
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.default_reasoning_effort = default_reasoning_effort
        self.default_max_tokens = default_max_tokens
        self.backend_desc = backend_desc
        self.sampling_preset = sampling_preset
        self.default_sampling: Dict[str, Any] = {
            k: v for k, v in (default_sampling or {}).items() if v is not None
        }

        # Resolve special token IDs dynamically from tokenizer (with verified Qwen4 fallbacks)
        def tok_id(tok_str: str, fallback: int) -> int:
            v = tokenizer.convert_tokens_to_ids(tok_str)
            return int(v) if isinstance(v, int) and v >= 0 else fallback

        self.id_im_end = tok_id("<|im_end|>", STOP_TOKEN_IM_END)
        self.id_eos = tok_id("<|endoftext|>", STOP_TOKEN_EOS)
        self.id_think_start = tok_id("<think>", TOK_THINK_START)
        self.id_think_end = tok_id("</think>", TOK_THINK_END)
        self.id_tc_start = tok_id("<tool_call>", TOK_TOOL_CALL_START)
        self.id_tc_end = tok_id("</tool_call>", TOK_TOOL_CALL_END)
        self.stop_ids = sorted({self.id_im_end, self.id_eos})

    def resolve_sampling(self, body: Dict[str, Any], is_thinking: bool = True) -> Dict[str, Any]:
        if self.sampling_preset == "qwen4":
            base = dict(QWEN4_THINKING_SAMPLING if is_thinking else QWEN4_NON_THINKING_SAMPLING)
        else:
            base = dict(GREEDY_SAMPLING)
        base.update(self.default_sampling)
        has_temp = ("temperature" in body and body["temperature"] is not None)
        temp = float(body["temperature"]) if has_temp else float(base["temperature"])
        if temp < 0.0:
            temp = 0.0
        # Explicit temperature=0 with no explicit penalties preserves exact 0-DIFF greedy contract
        explicit_penalties = any(
            body.get(k) is not None for k in ("presence_penalty", "frequency_penalty", "repetition_penalty")
        )
        if has_temp and temp == 0.0 and not explicit_penalties:
            return dict(GREEDY_SAMPLING, seed=body.get("seed"))
        return {
            "temperature": temp,
            "top_p": float(body["top_p"]) if body.get("top_p") is not None else float(base["top_p"]),
            "top_k": int(body["top_k"]) if body.get("top_k") is not None else int(base["top_k"]),
            "presence_penalty": float(body["presence_penalty"]) if body.get("presence_penalty") is not None else float(base["presence_penalty"]),
            "frequency_penalty": float(body["frequency_penalty"]) if body.get("frequency_penalty") is not None else float(base["frequency_penalty"]),
            "repetition_penalty": float(body["repetition_penalty"]) if body.get("repetition_penalty") is not None else float(base["repetition_penalty"]),
            "seed": body.get("seed"),
        }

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
            effort = EFFORT_ALIASES.get(raw_effort.strip().lower())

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
        norm_msgs = normalize_messages_for_qwen4(messages)
        effort, enable_thinking, preserve_thinking = self.resolve_thinking_config(body)

        kwargs: Dict[str, Any] = {
            "add_generation_prompt": True,
            "tokenize": True,
        }
        if tools:
            kwargs["tools"] = tools
        if isinstance(preserve_thinking, bool):
            kwargs["preserve_thinking"] = preserve_thinking

        if enable_thinking is False or effort == "off":
            kwargs["enable_thinking"] = False
            starts_in_think = False
        elif effort in ("xhigh", "high", "low"):
            kwargs["reasoning_effort"] = effort
            starts_in_think = True
        elif enable_thinking is True:
            kwargs["enable_thinking"] = True
            starts_in_think = True
        else:
            if self.default_reasoning_effort == "off":
                kwargs["enable_thinking"] = False
                starts_in_think = False
            else:
                kwargs["reasoning_effort"] = self.default_reasoning_effort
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


class LightweightQwen4Tokenizer:
    """Zero-transformers fallback using only `tokenizers` + `jinja2`."""

    def __init__(self, tok_dir: Path):
        from tokenizers import Tokenizer
        import jinja2

        self._tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
        tpl_text = (tok_dir / "chat_template.jinja").read_text(encoding="utf-8")
        # Strip HF training-only {% generation %} markers for inference rendering
        tpl_text = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", tpl_text)
        env = jinja2.Environment(
            trim_blocks=False,
            lstrip_blocks=False,
            keep_trailing_newline=True,
        )
        env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
        env.filters["items"] = lambda d: d.items()
        def _raise(msg: str):
            raise ValueError(msg)
        env.globals["raise_exception"] = _raise
        self._tpl = env.from_string(tpl_text)

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        tid = self._tok.token_to_id(tok_str)
        return int(tid) if tid is not None else -1

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return list(self._tok.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        add_generation_prompt: bool = True,
        tokenize: bool = True,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        **_extra: Any,
    ) -> Any:
        rendered = self._tpl.render(
            messages=messages,
            tools=tools or [],
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )
        if not tokenize:
            return rendered
        return self._tok.encode(rendered, add_special_tokens=False).ids


def load_qwen4_tokenizer(tok_dir: Path) -> Any:
    # Prefer LightweightQwen4Tokenizer (~135 MiB RSS vs ~930 MiB for transformers+torch)
    # so host RAM stays strictly < 10 GiB while maximizing engine DDR5 expert residency.
    if (tok_dir / "tokenizer.json").exists():
        try:
            return LightweightQwen4Tokenizer(tok_dir)
        except Exception:
            pass
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)


def make_handler(ctx: ServerContext):
    class OpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[http] {self.address_string()} - {fmt % args}\n")

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Requested-With")

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._send_cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                ui_path = Path(__file__).resolve().parent / "chat_ui.html"
                if ui_path.exists():
                    raw = ui_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
            if path in ("/health", "/v1/health"):
                self._send_json(200, {
                    "status": "ok",
                    "model": ctx.model_id,
                    "backend": ctx.backend_desc,
                })
                return
            if path in ("/v1/models", "/models"):
                now = int(time.time())
                self._send_json(200, {
                    "object": "list",
                    "data": [
                        {
                            "id": ctx.model_id,
                            "object": "model",
                            "created": now,
                            "owned_by": "qwen4_fast",
                        },
                    ],
                })
                return
            self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            is_chat = path in ("/v1/chat/completions", "/chat/completions")
            is_text = path in ("/v1/completions", "/completions")
            if not is_chat and not is_text:
                self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})
                return

            try:
                clen = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(clen)
                body = json.loads(raw_body.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": {"message": f"Invalid JSON body: {e}", "type": "invalid_request_error"}})
                return

            model_name = body.get("model") or ctx.model_id
            stream = bool(body.get("stream", False))
            include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
            max_tokens = body.get("max_completion_tokens") or body.get("max_tokens") or ctx.default_max_tokens
            try:
                max_tokens = max(1, min(16384, int(max_tokens)))
            except Exception:
                max_tokens = ctx.default_max_tokens

            raw_stops = body.get("stop")
            stop_strings: List[str] = []
            if isinstance(raw_stops, str) and raw_stops:
                stop_strings = [raw_stops]
            elif isinstance(raw_stops, list):
                stop_strings = [s for s in raw_stops if isinstance(s, str) and s]

            created = int(time.time())

            if is_text:
                try:
                    self._req_sampling = ctx.resolve_sampling(body, is_thinking=False)
                except Exception as e:
                    self._send_json(400, {"error": {"message": f"Invalid sampling parameter: {e}", "type": "invalid_request_error"}})
                    return
                raw_prompt = body.get("prompt")
                echo = bool(body.get("echo", False))
                prompt_text = ""
                try:
                    if isinstance(raw_prompt, str):
                        prompt_text = raw_prompt
                        prompt_ids = ctx.tokenizer.encode(prompt_text, add_special_tokens=False)
                    elif isinstance(raw_prompt, list) and raw_prompt:
                        if all(isinstance(x, int) for x in raw_prompt):
                            prompt_ids = list(raw_prompt)
                            if echo:
                                prompt_text = ctx.tokenizer.decode(prompt_ids, skip_special_tokens=False)
                        elif isinstance(raw_prompt[0], str):
                            prompt_text = raw_prompt[0]
                            prompt_ids = ctx.tokenizer.encode(prompt_text, add_special_tokens=False)
                        else:
                            raise ValueError("`prompt` must be a string, list of strings, or list of token IDs")
                    else:
                        raise ValueError("`prompt` must be a non-empty string or token ID list")
                    if not prompt_ids:
                        raise ValueError("`prompt` encoded to zero tokens")
                except Exception as e:
                    self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
                    return

                req_id = f"cmpl-{uuid.uuid4().hex[:24]}"
                prompt_tok_count = len(prompt_ids)
                if stream:
                    self._handle_text_stream(
                        req_id, created, model_name, prompt_ids, prompt_tok_count,
                        max_tokens, stop_strings, include_usage, prompt_text if echo else "",
                    )
                else:
                    self._handle_text_non_stream(
                        req_id, created, model_name, prompt_ids, prompt_tok_count,
                        max_tokens, stop_strings, prompt_text if echo else "",
                    )
                return

            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": {"message": "`messages` must be a non-empty list", "type": "invalid_request_error"}})
                return

            tools = body.get("tools")

            try:
                prompt_ids, starts_in_think = ctx.encode_chat(messages, tools, body)
            except Exception as e:
                self._send_json(400, {"error": {"message": f"Chat template encoding failed: {e}", "type": "invalid_request_error"}})
                return

            try:
                self._req_sampling = ctx.resolve_sampling(body, is_thinking=starts_in_think)
            except Exception as e:
                self._send_json(400, {"error": {"message": f"Invalid sampling parameter: {e}", "type": "invalid_request_error"}})
                return

            req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            prompt_tok_count = len(prompt_ids)

            if stream:
                self._handle_stream(
                    req_id, created, model_name, prompt_ids, prompt_tok_count,
                    max_tokens, starts_in_think, tools, stop_strings, include_usage,
                )
            else:
                self._handle_non_stream(
                    req_id, created, model_name, prompt_ids, prompt_tok_count,
                    max_tokens, starts_in_think, tools, stop_strings,
                )

        def _handle_text_stream(
            self,
            req_id: str,
            created: int,
            model_name: str,
            prompt_ids: List[int],
            prompt_tok_count: int,
            max_tokens: int,
            stop_strings: List[str],
            include_usage: bool,
            echo_prefix: str,
        ) -> None:
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            client_alive = True
            if echo_prefix:
                client_alive = self._send_sse({
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "text": echo_prefix, "logprobs": None, "finish_reason": None}],
                })

            dec = IncrementalDecoder(ctx.tokenizer)
            emitted_so_far = ""
            hit_stop_string = False
            hit_eos_token = False
            stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0}

            try:
                for ev_type, payload in ctx.worker.stream_tokens(prompt_ids, max_tokens, ctx.stop_ids, sampling=getattr(self, "_req_sampling", None)):
                    if ev_type == "done":
                        stats = payload
                        break
                    if hit_stop_string:
                        continue
                    for tid in payload:
                        if tid in ctx.stop_ids:
                            hit_eos_token = True
                            continue
                        piece = dec.push(tid)
                        if not piece:
                            continue
                        if stop_strings:
                            combined = emitted_so_far + piece
                            cut_idx = -1
                            for ss in stop_strings:
                                idx = combined.find(ss)
                                if idx != -1 and (cut_idx == -1 or idx < cut_idx):
                                    cut_idx = idx
                            if cut_idx != -1:
                                piece = combined[len(emitted_so_far):cut_idx]
                                hit_stop_string = True
                        emitted_so_far += piece
                        if piece and client_alive:
                            client_alive = self._send_sse({
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "text": piece, "logprobs": None, "finish_reason": None}],
                            })
                        if hit_stop_string:
                            break
            except Exception as e:
                if client_alive:
                    self._send_sse({"error": {"message": str(e), "type": "server_error"}})
                return

            comp_tokens = stats.get("completion_tokens", 0)
            finish_reason = "stop" if (hit_eos_token or hit_stop_string or comp_tokens < max_tokens) else "length"
            if client_alive:
                final_chunk: Dict[str, Any] = {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "text": "", "logprobs": None, "finish_reason": finish_reason}],
                }
                if include_usage:
                    final_chunk["usage"] = {
                        "prompt_tokens": prompt_tok_count,
                        "completion_tokens": comp_tokens,
                        "total_tokens": prompt_tok_count + comp_tokens,
                    }
                client_alive = self._send_sse(final_chunk)
            if client_alive:
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def _handle_text_non_stream(
            self,
            req_id: str,
            created: int,
            model_name: str,
            prompt_ids: List[int],
            prompt_tok_count: int,
            max_tokens: int,
            stop_strings: List[str],
            echo_prefix: str,
        ) -> None:
            out_ids: List[int] = []
            hit_eos_token = False
            stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0}

            try:
                for ev_type, payload in ctx.worker.stream_tokens(prompt_ids, max_tokens, ctx.stop_ids, sampling=getattr(self, "_req_sampling", None)):
                    if ev_type == "done":
                        stats = payload
                        break
                    for tid in payload:
                        if tid in ctx.stop_ids:
                            hit_eos_token = True
                            continue
                        out_ids.append(tid)
            except ValueError as e:
                self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
                return
            except Exception as e:
                self._send_json(500, {"error": {"message": str(e), "type": "server_error"}})
                return

            text = ctx.tokenizer.decode(out_ids, skip_special_tokens=False) if out_ids else ""
            hit_stop_string = False
            for ss in stop_strings:
                idx = text.find(ss)
                if idx != -1:
                    text = text[:idx]
                    hit_stop_string = True

            comp_tokens = stats.get("completion_tokens", 0)
            finish_reason = "stop" if (hit_eos_token or hit_stop_string or comp_tokens < max_tokens) else "length"

            self._send_json(200, {
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "text": echo_prefix + text,
                    "logprobs": None,
                    "finish_reason": finish_reason,
                }],
                "usage": {
                    "prompt_tokens": prompt_tok_count,
                    "completion_tokens": comp_tokens,
                    "total_tokens": prompt_tok_count + comp_tokens,
                },
                "timings": {
                    "prefill_tokens_per_second": stats.get("prefill_tps", 0.0),
                    "decode_tokens_per_second": stats.get("decode_tps", 0.0),
                },
            })

        def _send_sse(self, obj: Dict[str, Any]) -> bool:
            chunk = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
            try:
                self.wfile.write(chunk)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError):
                return False

        def _handle_stream(
            self,
            req_id: str,
            created: int,
            model_name: str,
            prompt_ids: List[int],
            prompt_tok_count: int,
            max_tokens: int,
            starts_in_think: bool,
            tools: Optional[List[Dict[str, Any]]],
            stop_strings: List[str],
            include_usage: bool,
        ) -> None:
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            # Initial role chunk
            client_alive = self._send_sse({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
            })

            in_think = starts_in_think
            in_tool = False
            just_left_think = False
            think_dec = IncrementalDecoder(ctx.tokenizer)
            content_dec = IncrementalDecoder(ctx.tokenizer)
            tool_ids: List[int] = []
            tool_calls_out: List[Dict[str, Any]] = []
            emitted_content_so_far = ""
            hit_stop_string = False
            hit_eos_token = False
            stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0}

            def emit_delta(delta: Dict[str, Any]) -> None:
                nonlocal client_alive
                if not client_alive or not delta:
                    return
                client_alive = self._send_sse({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                })

            try:
                for ev_type, payload in ctx.worker.stream_tokens(prompt_ids, max_tokens, ctx.stop_ids, sampling=getattr(self, "_req_sampling", None)):
                    if ev_type == "done":
                        stats = payload
                        break
                    if hit_stop_string:
                        # Drain remaining engine tokens cleanly so pipe stays synced
                        continue
                    for tid in payload:
                        if tid in ctx.stop_ids:
                            hit_eos_token = True
                            continue
                        if in_tool:
                            if tid == ctx.id_tc_end:
                                tc_text = ctx.tokenizer.decode(tool_ids, skip_special_tokens=False)
                                tool_ids.clear()
                                in_tool = False
                                parsed = parse_qwen4_tool_call(tc_text, tools)
                                if parsed:
                                    idx = len(tool_calls_out)
                                    tool_calls_out.append(parsed)
                                    emit_delta({
                                        "tool_calls": [{
                                            "index": idx,
                                            "id": parsed["id"],
                                            "type": "function",
                                            "function": parsed["function"],
                                        }]
                                    })
                            else:
                                tool_ids.append(tid)
                            continue

                        if tid == ctx.id_think_start:
                            in_think = True
                            continue
                        if tid == ctx.id_think_end and in_think:
                            rem = think_dec.flush()
                            if rem:
                                emit_delta({"reasoning_content": rem})
                            think_dec.reset()
                            in_think = False
                            just_left_think = True
                            continue
                        if tid == ctx.id_tc_start:
                            rem = content_dec.flush()
                            if rem:
                                emit_delta({"content": rem})
                            content_dec.reset()
                            in_tool = True
                            tool_ids.clear()
                            continue

                        if in_think:
                            piece = think_dec.push(tid)
                            if piece:
                                emit_delta({"reasoning_content": piece})
                        else:
                            piece = content_dec.push(tid)
                            if just_left_think and piece:
                                piece = piece.lstrip("\n")
                                if piece:
                                    just_left_think = False
                            if piece:
                                if stop_strings:
                                    cand = emitted_content_so_far + piece
                                    cut_at = None
                                    for ss in stop_strings:
                                        pos = cand.find(ss)
                                        if pos != -1 and (cut_at is None or pos < cut_at):
                                            cut_at = pos
                                    if cut_at is not None:
                                        safe_tail = cand[len(emitted_content_so_far):cut_at]
                                        if safe_tail:
                                            emit_delta({"content": safe_tail})
                                        hit_stop_string = True
                                        break
                                emitted_content_so_far += piece
                                emit_delta({"content": piece})

                # Flush decoders & unclosed tool call if any
                if in_think:
                    rem = think_dec.flush()
                    if rem:
                        emit_delta({"reasoning_content": rem})
                elif in_tool and tool_ids:
                    tc_text = ctx.tokenizer.decode(tool_ids, skip_special_tokens=False)
                    parsed = parse_qwen4_tool_call(tc_text, tools)
                    if parsed:
                        idx = len(tool_calls_out)
                        tool_calls_out.append(parsed)
                        emit_delta({
                            "tool_calls": [{
                                "index": idx,
                                "id": parsed["id"],
                                "type": "function",
                                "function": parsed["function"],
                            }]
                        })
                elif not hit_stop_string:
                    rem = content_dec.flush()
                    if rem:
                        emit_delta({"content": rem})

                comp_tokens = stats.get("completion_tokens", 0)
                if tool_calls_out:
                    finish_reason = "tool_calls"
                elif hit_eos_token or hit_stop_string or comp_tokens < max_tokens:
                    finish_reason = "stop"
                else:
                    finish_reason = "length"

                if client_alive:
                    final_chunk: Dict[str, Any] = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    }
                    if include_usage:
                        final_chunk["usage"] = {
                            "prompt_tokens": prompt_tok_count,
                            "completion_tokens": comp_tokens,
                            "total_tokens": prompt_tok_count + comp_tokens,
                        }
                    self._send_sse(final_chunk)
                    try:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass

                sys.stderr.write(
                    f"[gen] stream prompt={prompt_tok_count} comp={comp_tokens} "
                    f"prefill={stats.get('prefill_tps', 0):.0f} tok/s decode={stats.get('decode_tps', 0):.1f} tok/s "
                    f"accept={stats.get('avg_accept', 1.0):.2f}x finish={finish_reason}\n"
                )
            except Exception as e:
                sys.stderr.write(f"[error] stream failed: {e}\n")
                if client_alive:
                    self._send_sse({"error": {"message": str(e), "type": "server_error"}})

        def _handle_non_stream(
            self,
            req_id: str,
            created: int,
            model_name: str,
            prompt_ids: List[int],
            prompt_tok_count: int,
            max_tokens: int,
            starts_in_think: bool,
            tools: Optional[List[Dict[str, Any]]],
            stop_strings: List[str],
        ) -> None:
            in_think = starts_in_think
            in_tool = False
            think_ids: List[int] = []
            content_ids: List[int] = []
            tool_blocks: List[List[int]] = []
            cur_tool: List[int] = []
            hit_eos_token = False
            stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0}

            try:
                for ev_type, payload in ctx.worker.stream_tokens(prompt_ids, max_tokens, ctx.stop_ids, sampling=getattr(self, "_req_sampling", None)):
                    if ev_type == "done":
                        stats = payload
                        break
                    for tid in payload:
                        if tid in ctx.stop_ids:
                            hit_eos_token = True
                            continue
                        if in_tool:
                            if tid == ctx.id_tc_end:
                                tool_blocks.append(list(cur_tool))
                                cur_tool.clear()
                                in_tool = False
                            else:
                                cur_tool.append(tid)
                            continue
                        if tid == ctx.id_think_start:
                            in_think = True
                            continue
                        if tid == ctx.id_think_end and in_think:
                            in_think = False
                            continue
                        if tid == ctx.id_tc_start:
                            in_tool = True
                            cur_tool.clear()
                            continue
                        if in_think:
                            think_ids.append(tid)
                        else:
                            content_ids.append(tid)
            except ValueError as e:
                self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
                return
            except Exception as e:
                self._send_json(500, {"error": {"message": str(e), "type": "server_error"}})
                return

            if cur_tool:
                tool_blocks.append(cur_tool)

            reasoning_text = ctx.tokenizer.decode(think_ids, skip_special_tokens=False).strip() if think_ids else ""
            content_text = ctx.tokenizer.decode(content_ids, skip_special_tokens=False) if content_ids else ""
            if reasoning_text:
                content_text = content_text.lstrip("\n")

            hit_stop_string = False
            for ss in stop_strings:
                idx = content_text.find(ss)
                if idx != -1:
                    content_text = content_text[:idx]
                    hit_stop_string = True

            tool_calls = []
            for blk in tool_blocks:
                parsed = parse_qwen4_tool_call(ctx.tokenizer.decode(blk, skip_special_tokens=False), tools)
                if parsed:
                    tool_calls.append(parsed)

            comp_tokens = stats.get("completion_tokens", 0)
            if tool_calls:
                finish_reason = "tool_calls"
            elif hit_eos_token or hit_stop_string or comp_tokens < max_tokens:
                finish_reason = "stop"
            else:
                finish_reason = "length"

            msg: Dict[str, Any] = {
                "role": "assistant",
                "content": content_text if (content_text or not tool_calls) else None,
            }
            if reasoning_text:
                msg["reasoning_content"] = reasoning_text
            if tool_calls:
                msg["tool_calls"] = tool_calls

            resp = {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": prompt_tok_count,
                    "completion_tokens": comp_tokens,
                    "total_tokens": prompt_tok_count + comp_tokens,
                },
                "timings": {
                    "prefill_tokens_per_second": stats.get("prefill_tps", 0.0),
                    "decode_tokens_per_second": stats.get("decode_tps", 0.0),
                    "spec_avg_accept": stats.get("avg_accept", 1.0),
                },
            }
            self._send_json(200, resp)
            sys.stderr.write(
                f"[gen] sync prompt={prompt_tok_count} comp={comp_tokens} "
                f"prefill={stats.get('prefill_tps', 0):.0f} tok/s decode={stats.get('decode_tps', 0):.1f} tok/s "
                f"accept={stats.get('avg_accept', 1.0):.2f}x finish={finish_reason}\n"
            )

    return OpenAIHandler


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="qwen4_fast OpenAI-compatible HTTP/SSE server (OpenCode ready)")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    ap.add_argument("--models-dir", default=str(repo_root / "models"), help="Directory containing downloaded weights & tokenizer-compat")
    ap.add_argument("--tokenizer", default=None, help="Override tokenizer path (default: <models-dir>/tokenizer-compat)")
    ap.add_argument("--track", choices=["auto", "lamq14", "nvfp4", "iq3_xxs"], default="auto", help="Weight/backend track")
    ap.add_argument("--fp6", action="store_true", help="Use --fp6 (Zero-Loss default on Blackwell)")
    ap.add_argument("--fp4", action="store_true", help="Use --fp4 (Max Speed on Blackwell)")
    ap.add_argument("--max-seq", type=int, default=None, help="Context window limit (e.g. 65536, 262144)")
    ap.add_argument("--engine", default=None, help="Path to ampere_q4km engine binary")
    ap.add_argument("--model", default=None, help="Path to packed .q4iq model file")
    ap.add_argument("--ple-gguf", dest="ple_gguf", default=None, help="Path to source GGUF for PLE weights")
    ap.add_argument("--dflash", default=None, help="Path to packed DFlash2 drafter .q4iq file")
    ap.add_argument("--kv", "--kv-mode", dest="kv", choices=["bf16", "fp8", "int8", "int4"], default="int8", help="KV cache precision (default: int8)")
    ap.add_argument("--expert-profile", default=None, help="Optional expert residency profile (.bin)")
    ap.add_argument("--lamq-experts", default=None, help="Path to packed native LAMQ experts (.bin)")
    ap.add_argument("--lamq-meta", default=None, help="Path to packed native LAMQ metadata (.bin)")
    ap.add_argument("--router-mode", choices=["stock", "balanced", "sweetspot", "turbo"], default="stock", help="LAMQ router mode (default: stock for max accuracy)")
    ap.add_argument("--mode", "--spec-mode", dest="mode", choices=["hybrid", "hybrid-copy", "dflash2", "lookup", "nospec"], default="hybrid", help="Speculative decode mode (default: hybrid)")
    ap.add_argument("--model-dir", default=None, help="LAMQ14 model directory override")
    ap.add_argument("--vram-target-mib", type=float, default=12350.0, help="VRAM allocator target MiB for lamq14 (default: 12350 <= 70% NVML on 16GB)")
    ap.add_argument("--max-slots", type=int, default=1, help="Concurrent slots (>1 enables --serve-batch)")
    ap.add_argument("--reasoning-effort", choices=["xhigh", "high", "low", "off"], default="high", help="Default Qwen4 reasoning effort")
    ap.add_argument("--max-tokens", type=int, default=16384, help="Default max_tokens when omitted by client")
    ap.add_argument("--sampling-preset", choices=["qwen4", "greedy"], default="qwen4", help="Mode-aware sampling preset (qwen4: thinking 1.0/0.95/20/pres=0, non-thinking 0.7/0.8/20/pres=1.5; greedy: 0-DIFF)")
    ap.add_argument("--default-temperature", type=float, default=None, help="Optional static override for default sampling temperature")
    ap.add_argument("--default-top-p", type=float, default=None, help="Optional static override for default nucleus top_p")
    ap.add_argument("--default-top-k", type=int, default=None, help="Optional static override for default top_k (0=disabled)")
    ap.add_argument("--default-presence-penalty", type=float, default=None, help="Optional static override for default OpenAI presence_penalty")
    ap.add_argument("--default-repetition-penalty", type=float, default=None, help="Optional static override for default repetition_penalty")
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Served OpenAI model ID")
    ap.add_argument("--open", action="store_true", help="Open local browser chat UI automatically")
    ap.add_argument("--engine-cmd", default=None, help="Advanced: override exact engine command (must support --serve-stdin or --serve-batch)")
    args = ap.parse_args()

    models_dir = Path(args.models_dir)
    if args.tokenizer:
        tok_dir = Path(args.tokenizer)
    else:
        tok_cands = [
            models_dir / "tokenizer-compat",
            Path(args.model_dir) if args.model_dir else None,
            models_dir / "Qwen4-35B-A3B-LookAtMyQuant-14.7GB",
            repo_root.parent.parent / "models" / "Qwen4-35B-A3B-LookAtMyQuant-14.7GB",
        ]
        tok_dir = next((p for p in tok_cands if p is not None and (p / "tokenizer.json").exists()), models_dir / "tokenizer-compat")
    if not tok_dir.exists():
        sys.exit(f"ERROR: Tokenizer directory not found: {tok_dir}. Pass --tokenizer or --model-dir.")

    print(f"[serve] Loading tokenizer from {tok_dir}...", flush=True)
    tokenizer = load_qwen4_tokenizer(tok_dir)

    if args.engine_cmd:
        cmd = shlex.split(args.engine_cmd)
        backend_desc = f"custom ({cmd[0]})"
    elif args.engine and args.model:
        cmd = [args.engine, "--model", args.model]
        if args.ple_gguf:
            cmd += ["--ple-gguf", args.ple_gguf]
        if args.dflash:
            cmd += ["--dflash", args.dflash]
        if args.expert_profile:
            cmd += ["--expert-profile", args.expert_profile]
        if args.lamq_experts:
            cmd += ["--lamq-experts", args.lamq_experts]
        if args.lamq_meta:
            cmd += ["--lamq-meta", args.lamq_meta]
        if args.lamq_experts and args.router_mode:
            cmd += ["--router-mode", args.router_mode]
        if args.max_seq:
            cmd += ["--max-seq", str(args.max_seq)]
        if args.kv:
            cmd += ["--kv", args.kv]
        if args.max_slots and args.max_slots > 1:
            cmd += ["--serve-batch", "--max-slots", str(args.max_slots)]
            backend_desc = f"zako (batch x{args.max_slots}, kv={args.kv})"
        else:
            cmd += ["--serve-stdin"]
            backend_desc = f"zako (kv={args.kv})"
    else:
        prec_flag = "--fp4" if args.fp4 else "--fp6"
        cmd, backend_desc = build_default_engine_cmd(
            repo_root=repo_root,
            models_dir=models_dir,
            track=args.track,
            prec_flag=prec_flag,
            max_seq=args.max_seq,
            kv_mode=args.kv,
            expert_profile=args.expert_profile,
            spec_mode=args.mode,
            dflash_path=args.dflash,
            vram_target_mib=args.vram_target_mib,
            model_dir_override=args.model_dir,
        )

    worker = EngineWorker(cmd, default_mode=args.mode)
    ctx = ServerContext(
        worker=worker,
        tokenizer=tokenizer,
        model_id=args.model_id,
        default_reasoning_effort=args.reasoning_effort,
        default_max_tokens=args.max_tokens,
        backend_desc=backend_desc,
        sampling_preset=args.sampling_preset,
        default_sampling={
            "temperature": args.default_temperature,
            "top_p": args.default_top_p,
            "top_k": args.default_top_k,
            "presence_penalty": args.default_presence_penalty,
            "repetition_penalty": args.default_repetition_penalty,
        },
    )

    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(ctx))
    httpd.daemon_threads = True

    def handle_sig(signum: int, _frame: Any) -> None:
        print(f"\n[serve] Shutting down (signal {signum})...", flush=True)
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    ui_url = f"http://{args.host}:{args.port}"
    base_url = f"{ui_url}/v1"
    print(
        f"\n=== zako ready ===\n"
        f"  Chat UI  : {ui_url}\n"
        f"  API / v1 : {base_url}\n"
        f"  Model ID : {args.model_id}\n"
        f"  Backend  : {backend_desc}\n"
        f"  Mode     : {args.mode} · reasoning={args.reasoning_effort}\n",
        flush=True,
    )
    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(ui_url)).start()
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        worker.stop()


if __name__ == "__main__":
    main()
