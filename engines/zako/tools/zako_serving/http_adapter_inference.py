"""Streaming and non-streaming chat and text completion execution for http_adapter."""
from __future__ import annotations

import json
import sys
import threading
import time
from typing import Any, Dict, List, Optional

from .conversation import (
    IncrementalDecoder,
    StreamingToolCallParser,
    _StopStringFilter,
    parse_qwen4_tool_call,
)
from .http_transport import ClientDisconnectMonitor
from .service import ServerContext, ServerOverloadedError, ServiceUnavailableError
from .telemetry import build_chat_metrics, build_usage_payload


def handle_text_stream(
    handler: Any,
    req_id: str,
    created: int,
    model_name: str,
    prompt_ids: List[int],
    prompt_tok_count: int,
    max_tokens: int,
    stop_strings: List[str],
    include_usage: bool,
    echo_prefix: str,
    req_sampling: Dict[str, Any],
    rctx: ServerContext,
) -> int:
    handler.send_response(200)
    handler._send_cors()
    handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.close_connection = True

    client_alive = True
    if echo_prefix:
        client_alive = handler._send_sse({
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "text": echo_prefix, "logprobs": None, "finish_reason": None}],
        })
        if not client_alive:
            rctx.record_cancelled()
            return 0

    dec = IncrementalDecoder(rctx.tokenizer)
    stop_flt = _StopStringFilter(stop_strings)
    hit_eos_token = False
    emitted_tok_count = 0
    stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0}

    cancel_ev = threading.Event()
    try:
        with ClientDisconnectMonitor(getattr(handler, "connection", None), cancel_ev):
            for ev_type, payload in rctx.worker.stream_tokens(prompt_ids, max_tokens, rctx.stop_ids, cancel_event=cancel_ev, sampling=req_sampling):
                if ev_type == "done":
                    stats = payload
                    if cancel_ev.is_set() and not stop_flt.triggered:
                        client_alive = False
                    break
                emitted_tok_count += len(payload)
                if cancel_ev.is_set() and not stop_flt.triggered:
                    client_alive = False
                if not client_alive or stop_flt.triggered:
                    cancel_ev.set()
                    break
                for tid in payload:
                    if cancel_ev.is_set() and not stop_flt.triggered:
                        client_alive = False
                    if stop_flt.triggered or not client_alive:
                        break
                    if tid in rctx.stop_ids:
                        hit_eos_token = True
                        continue
                    piece = dec.push(tid)
                    if not piece:
                        continue
                    out_piece = stop_flt.push(piece)
                    if out_piece and client_alive:
                        client_alive = handler._send_sse({
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "text": out_piece, "logprobs": None, "finish_reason": None}],
                        })
                    if stop_flt.triggered or not client_alive or cancel_ev.is_set():
                        if cancel_ev.is_set() and not stop_flt.triggered:
                            client_alive = False
                        break
                if cancel_ev.is_set() and not stop_flt.triggered:
                    client_alive = False
                if not client_alive or stop_flt.triggered:
                    cancel_ev.set()
                    break
        if cancel_ev.is_set() and not stop_flt.triggered:
            client_alive = False
    except Exception as e:
        if client_alive:
            err_code = "context_length_exceeded" if "context" in str(e).lower() or "overflow" in str(e).lower() else "server_error"
            handler._send_sse({"error": {"message": str(e), "type": "server_error", "param": None, "code": err_code}})
        return emitted_tok_count

    if client_alive and not stop_flt.triggered:
        rem = dec.flush()
        tail = (stop_flt.push(rem) if rem else "") + stop_flt.flush()
        if tail:
            client_alive = handler._send_sse({
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "text": tail, "logprobs": None, "finish_reason": None}],
            })

    comp_tokens = stats.get("completion_tokens", 0) or emitted_tok_count
    cached_tokens = rctx.record_prefix_cache(prompt_ids, stats) if (client_alive or stats) else 0
    finish_reason = "stop" if (hit_eos_token or stop_flt.triggered or comp_tokens < max_tokens) else "length"
    if client_alive:
        final_chunk: Dict[str, Any] = {
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "text": "", "logprobs": None, "finish_reason": finish_reason}],
        }
        client_alive = handler._send_sse(final_chunk)
    if client_alive and include_usage:
        client_alive = handler._send_sse({
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": model_name,
            "choices": [],
            "usage": build_usage_payload(prompt_tok_count, comp_tokens, cached_tokens),
        })
    if client_alive:
        try:
            handler.wfile.write(b"data: [DONE]\n\n")
            handler.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            client_alive = False
    if not client_alive:
        rctx.record_cancelled()
    return int(comp_tokens)

def handle_text_non_stream(
    handler: Any,
    req_id: str,
    created: int,
    model_name: str,
    prompt_ids: List[int],
    prompt_tok_count: int,
    max_tokens: int,
    stop_strings: List[str],
    echo_prefix: str,
    req_sampling: Dict[str, Any],
    rctx: ServerContext,
) -> int:
    out_ids: List[int] = []
    hit_eos_token = False
    emitted_tok_count = 0
    stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0}

    try:
        for ev_type, payload in rctx.worker.stream_tokens(prompt_ids, max_tokens, rctx.stop_ids, sampling=req_sampling):
            if ev_type == "done":
                stats = payload
                break
            emitted_tok_count += len(payload)
            for tid in payload:
                if tid in rctx.stop_ids:
                    hit_eos_token = True
                    continue
                out_ids.append(tid)
    except ValueError as e:
        err_code = "context_length_exceeded" if "context" in str(e).lower() or "overflow" in str(e).lower() else "invalid_request"
        handler._send_error(400, str(e), "invalid_request_error", err_code)
        return 0
    except Exception as e:
        handler._send_error(500, str(e), "server_error", "internal_error")
        return 0

    text = rctx.tokenizer.decode(out_ids, skip_special_tokens=False) if out_ids else ""
    hit_stop_string = False
    earliest_idx: Optional[int] = None
    for ss in stop_strings:
        idx = text.find(ss)
        if idx != -1 and (earliest_idx is None or idx < earliest_idx):
            earliest_idx = idx
    if earliest_idx is not None:
        text = text[:earliest_idx]
        hit_stop_string = True

    comp_tokens = stats.get("completion_tokens", 0) or emitted_tok_count
    cached_tokens = rctx.record_prefix_cache(prompt_ids, stats)
    finish_reason = "stop" if (hit_eos_token or hit_stop_string or comp_tokens < max_tokens) else "length"

    handler._send_json(200, {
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
        "usage": build_usage_payload(prompt_tok_count, comp_tokens, cached_tokens),
        "timings": {
            "prefill_tokens_per_second": stats.get("prefill_tps", 0.0),
            "decode_tokens_per_second": stats.get("decode_tps", 0.0),
        },
    })
    return int(comp_tokens)

def handle_stream(
    handler: Any,
    keepalive_interval_s: float,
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
    req_sampling: Dict[str, Any],
    rctx: ServerContext,
    include_zako_metrics: bool = False,
    request_started: Optional[float] = None,
) -> int:
    started = request_started if request_started is not None else time.monotonic()
    first_token_ms: Optional[float] = None
    done_reported = False
    last_metrics_write = 0.0
    try:
        handler.send_response(200)
        handler._send_cors()
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Connection", "close")
        handler.end_headers()
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
        rctx.record_cancelled()
        return 0
    handler.close_connection = True

    # Initial role chunk
    client_alive = handler._send_sse({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_name,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
        **({"zako_metrics": {
            "phase": "prefill",
            "context_window": rctx.max_seq,
            "prompt_tokens": prompt_tok_count,
            "context_used": prompt_tok_count,
            "max_output_tokens": max_tokens,
        }} if include_zako_metrics else {}),
    })
    if not client_alive:
        rctx.record_cancelled()
        return 0

    in_think = starts_in_think
    in_tool = False
    gemma_think_hdr_buf: Optional[str] = None
    just_left_think = False
    think_dec = IncrementalDecoder(rctx.tokenizer)
    content_dec = IncrementalDecoder(rctx.tokenizer)
    tool_dec = IncrementalDecoder(rctx.tokenizer)
    stop_flt = _StopStringFilter(stop_strings)
    tool_parser: Optional[StreamingToolCallParser] = None
    tool_calls_out: List[Dict[str, Any]] = []
    hit_eos_token = False
    emitted_tok_count = 0
    stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0}
    last_sse_write = time.monotonic()

    def emit_delta(delta: Dict[str, Any]) -> None:
        nonlocal client_alive, last_sse_write
        if not client_alive or not delta:
            return
        client_alive = handler._send_sse({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        })
        if client_alive:
            last_sse_write = time.monotonic()

    cancel_ev = threading.Event()
    try:
        with ClientDisconnectMonitor(getattr(handler, "connection", None), cancel_ev):
            for ev_type, payload in rctx.worker.stream_tokens(prompt_ids, max_tokens, rctx.stop_ids, cancel_event=cancel_ev, sampling=req_sampling):
                if ev_type == "done":
                    stats = payload
                    done_reported = True
                    if cancel_ev.is_set() and not stop_flt.triggered:
                        client_alive = False
                    break
                if payload and first_token_ms is None:
                    first_token_ms = (time.monotonic() - started) * 1000.0
                emitted_tok_count += len(payload)
                # Token counts are exact worker emissions; engine throughput is
                # only available on DONE. Throttle metadata to avoid SSE overhead.
                now = time.monotonic()
                if include_zako_metrics and client_alive and payload and now - last_metrics_write >= 0.75:
                    client_alive = handler._send_sse({
                        "id": req_id, "object": "chat.completion.chunk",
                        "created": created, "model": model_name, "choices": [],
                        "zako_metrics": {
                            "phase": "generating",
                            "context_window": rctx.max_seq,
                            "prompt_tokens": prompt_tok_count,
                            "output_tokens": emitted_tok_count,
                            "context_used": prompt_tok_count + emitted_tok_count,
                            "ttft_ms": round(first_token_ms, 1) if first_token_ms is not None else None,
                        },
                    })
                    last_metrics_write = now
                if cancel_ev.is_set() and not stop_flt.triggered:
                    client_alive = False
                if not client_alive or stop_flt.triggered:
                    cancel_ev.set()
                    break
                for tid in payload:
                    if cancel_ev.is_set() and not stop_flt.triggered:
                        client_alive = False
                    if not client_alive or stop_flt.triggered:
                        break
                    if tid in rctx.stop_ids:
                        hit_eos_token = True
                        continue
                    if in_tool:
                        if tid == rctx.id_tc_end:
                            rem = tool_dec.flush()
                            if rem and tool_parser is not None:
                                for d in tool_parser.feed(rem):
                                    emit_delta(d)
                            if tool_parser is not None:
                                final_deltas, parsed = tool_parser.finish()
                                for d in final_deltas:
                                    emit_delta(d)
                                if parsed:
                                    tool_calls_out.append(parsed)
                            tool_parser = None
                            tool_dec.reset()
                            in_tool = False
                        else:
                            piece = tool_dec.push(tid)
                            if piece and tool_parser is not None:
                                for d in tool_parser.feed(piece):
                                    emit_delta(d)
                            if client_alive and (time.monotonic() - last_sse_write) >= keepalive_interval_s:
                                client_alive = handler._send_sse_comment("keepalive")
                                if client_alive:
                                    last_sse_write = time.monotonic()
                        continue

                    if tid == rctx.id_think_start:
                        in_think = True
                        gemma_think_hdr_buf = "" if rctx._is_gemma4 else None
                        continue
                    if tid == rctx.id_think_end and in_think:
                        rem = think_dec.flush()
                        if gemma_think_hdr_buf is not None:
                            rem = gemma_think_hdr_buf + (rem or "")
                            gemma_think_hdr_buf = None
                            if rem.startswith("thought\r\n"):
                                rem = rem[9:]
                            elif rem.startswith("thought\n"):
                                rem = rem[8:]
                            elif rem == "thought":
                                rem = ""
                        if rem:
                            emit_delta({"reasoning_content": rem})
                        think_dec.reset()
                        in_think = False
                        just_left_think = True
                        continue
                    if tid == rctx.id_tc_start:
                        rem = content_dec.flush()
                        if rem:
                            out_rem = stop_flt.push(rem)
                            if out_rem:
                                emit_delta({"content": out_rem})
                        tail = stop_flt.flush()
                        if tail:
                            emit_delta({"content": tail})
                        content_dec.reset()
                        in_tool = True
                        tool_dec.reset()
                        tool_parser = StreamingToolCallParser(index=len(tool_calls_out), tools=tools)
                        continue

                    if in_think:
                        piece = think_dec.push(tid)
                        if piece:
                            if gemma_think_hdr_buf is not None:
                                gemma_think_hdr_buf += piece
                                if "\n" in gemma_think_hdr_buf or len(gemma_think_hdr_buf) >= 16:
                                    buf = gemma_think_hdr_buf
                                    gemma_think_hdr_buf = None
                                    if buf.startswith("thought\r\n"):
                                        buf = buf[9:]
                                    elif buf.startswith("thought\n"):
                                        buf = buf[8:]
                                    if buf:
                                        emit_delta({"reasoning_content": buf})
                            else:
                                emit_delta({"reasoning_content": piece})
                    else:
                        piece = content_dec.push(tid)
                        if just_left_think and piece:
                            piece = piece.lstrip("\n")
                            if piece:
                                just_left_think = False
                        if piece:
                            out_piece = stop_flt.push(piece)
                            if out_piece:
                                emit_delta({"content": out_piece})
                if cancel_ev.is_set() and not stop_flt.triggered:
                    client_alive = False
                if not client_alive or stop_flt.triggered:
                    cancel_ev.set()
                    break
        if cancel_ev.is_set() and not stop_flt.triggered:
            client_alive = False

        # Flush decoders & unclosed tool call if client is still connected
        if client_alive:
            if in_think:
                rem = think_dec.flush()
                if gemma_think_hdr_buf is not None:
                    rem = gemma_think_hdr_buf + (rem or "")
                    gemma_think_hdr_buf = None
                    if rem.startswith("thought\r\n"):
                        rem = rem[9:]
                    elif rem.startswith("thought\n"):
                        rem = rem[8:]
                    elif rem == "thought":
                        rem = ""
                if rem:
                    emit_delta({"reasoning_content": rem})
            elif in_tool and tool_parser is not None:
                rem = tool_dec.flush()
                if rem:
                    for d in tool_parser.feed(rem):
                        emit_delta(d)
                final_deltas, parsed = tool_parser.finish()
                for d in final_deltas:
                    emit_delta(d)
                if parsed:
                    tool_calls_out.append(parsed)
                tool_parser = None
                tool_dec.reset()
            elif not stop_flt.triggered:
                rem = content_dec.flush()
                tail = (stop_flt.push(rem) if rem else "") + stop_flt.flush()
                if tail:
                    emit_delta({"content": tail})

        comp_tokens = stats.get("completion_tokens", 0) or emitted_tok_count
        if tool_calls_out:
            finish_reason = "tool_calls"
        elif hit_eos_token or stop_flt.triggered or comp_tokens < max_tokens:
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
            client_alive = handler._send_sse(final_chunk)
        cached_tokens = rctx.record_prefix_cache(prompt_ids, stats) if (client_alive or stats) else 0
        if client_alive and (include_usage or include_zako_metrics):
            metrics = {}
            if include_zako_metrics:
                metrics = {"zako_metrics": build_chat_metrics(
                    stats, prompt_tok_count, comp_tokens, cached_tokens,
                    rctx.max_seq, max_tokens, first_token_ms,
                    (time.monotonic() - started) * 1000.0, done_reported,
                    rctx.prefix_cache.enabled,
                )}
            client_alive = handler._send_sse({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [],
                **({"usage": build_usage_payload(prompt_tok_count, comp_tokens, cached_tokens)} if include_usage else {}),
                **metrics,
            })
        if client_alive:
            try:
                handler.wfile.write(b"data: [DONE]\n\n")
                handler.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                client_alive = False
        if not client_alive:
            rctx.record_cancelled()

        sys.stderr.write(
            f"[gen] stream prompt={prompt_tok_count} comp={comp_tokens} "
            f"prefill={stats.get('prefill_tps', 0):.0f} tok/s decode={stats.get('decode_tps', 0):.1f} tok/s "
            f"accept={stats.get('avg_accept', 1.0):.2f}x finish={finish_reason} "
            f"client_alive={client_alive}\n"
        )
        return int(comp_tokens)
    except Exception as e:
        sys.stderr.write(f"[error] stream failed: {e}\n")
        if client_alive:
            err_code = "context_length_exceeded" if "context" in str(e).lower() or "overflow" in str(e).lower() else "server_error"
            handler._send_sse({"error": {"message": str(e), "type": "server_error", "param": None, "code": err_code}})
        return int(emitted_tok_count)

def handle_non_stream(
    handler: Any,
    req_id: str,
    created: int,
    model_name: str,
    prompt_ids: List[int],
    prompt_tok_count: int,
    max_tokens: int,
    starts_in_think: bool,
    tools: Optional[List[Dict[str, Any]]],
    stop_strings: List[str],
    req_sampling: Dict[str, Any],
    rctx: ServerContext,
) -> int:
    in_think = starts_in_think
    in_tool = False
    saw_think_end = False
    think_ids: List[int] = []
    content_ids: List[int] = []
    tool_blocks: List[List[int]] = []
    cur_tool: List[int] = []
    hit_eos_token = False
    emitted_tok_count = 0
    stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0}

    try:
        for ev_type, payload in rctx.worker.stream_tokens(prompt_ids, max_tokens, rctx.stop_ids, sampling=req_sampling):
            if ev_type == "done":
                stats = payload
                break
            emitted_tok_count += len(payload)
            for tid in payload:
                if tid in rctx.stop_ids:
                    hit_eos_token = True
                    continue
                if in_tool:
                    if tid == rctx.id_tc_end:
                        tool_blocks.append(list(cur_tool))
                        cur_tool.clear()
                        in_tool = False
                    else:
                        cur_tool.append(tid)
                    continue
                if tid == rctx.id_think_start:
                    in_think = True
                    continue
                if tid == rctx.id_think_end and in_think:
                    in_think = False
                    saw_think_end = True
                    continue
                if tid == rctx.id_tc_start:
                    in_tool = True
                    cur_tool.clear()
                    continue
                if in_think:
                    think_ids.append(tid)
                else:
                    content_ids.append(tid)
    except ValueError as e:
        err_code = "context_length_exceeded" if "context" in str(e).lower() or "overflow" in str(e).lower() else "invalid_request"
        handler._send_error(400, str(e), "invalid_request_error", err_code)
        return 0
    except Exception as e:
        handler._send_error(500, str(e), "server_error", "internal_error")
        return 0

    if cur_tool:
        tool_blocks.append(cur_tool)

    if think_ids:
        reasoning_raw = rctx.tokenizer.decode(think_ids, skip_special_tokens=False)
        if rctx._is_gemma4:
            if reasoning_raw.startswith("thought\r\n"):
                reasoning_raw = reasoning_raw[9:]
            elif reasoning_raw.startswith("thought\n"):
                reasoning_raw = reasoning_raw[8:]
            elif reasoning_raw == "thought":
                reasoning_raw = ""
        reasoning_text = reasoning_raw.strip()
    else:
        reasoning_text = ""
    content_text = rctx.tokenizer.decode(content_ids, skip_special_tokens=False) if content_ids else ""
    if reasoning_text or saw_think_end:
        content_text = content_text.lstrip("\n")

    hit_stop_string = False
    earliest_idx: Optional[int] = None
    for ss in stop_strings:
        idx = content_text.find(ss)
        if idx != -1 and (earliest_idx is None or idx < earliest_idx):
            earliest_idx = idx
    if earliest_idx is not None:
        content_text = content_text[:earliest_idx]
        hit_stop_string = True

    tool_calls = []
    for blk in tool_blocks:
        parsed = parse_qwen4_tool_call(rctx.tokenizer.decode(blk, skip_special_tokens=False), tools)
        if parsed:
            tool_calls.append(parsed)

    comp_tokens = stats.get("completion_tokens", 0) or emitted_tok_count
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

    cached_tokens = rctx.record_prefix_cache(prompt_ids, stats)
    resp = {
        "id": req_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        "usage": build_usage_payload(prompt_tok_count, comp_tokens, cached_tokens),
        "timings": {
            "prefill_tokens_per_second": stats.get("prefill_tps", 0.0),
            "decode_tokens_per_second": stats.get("decode_tps", 0.0),
            "spec_avg_accept": stats.get("avg_accept", 1.0),
        },
    }
    handler._send_json(200, resp)
    sys.stderr.write(
        f"[gen] sync prompt={prompt_tok_count} comp={comp_tokens} "
        f"prefill={stats.get('prefill_tps', 0):.0f} tok/s decode={stats.get('decode_tps', 0):.1f} tok/s "
        f"accept={stats.get('avg_accept', 1.0):.2f}x finish={finish_reason}\n"
    )
    return int(comp_tokens)
