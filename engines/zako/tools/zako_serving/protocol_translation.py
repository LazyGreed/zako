"""Zero-dependency multi-protocol wire translation to/from OpenAI Chat Completions.

Supports bidirectional request, response, and SSE stream translation for:
- Anthropic Messages API (/v1/messages)
- OpenAI Responses API (/v1/responses)
- Gemini GenerateContent API (/v1beta/models/<model>:generateContent & :streamGenerateContent)
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Any


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def _coerce_id(raw_id: Any, prefix: str) -> str:
    if isinstance(raw_id, str) and raw_id:
        if raw_id.startswith(f"{prefix}_"):
            return raw_id
        if raw_id.startswith("chatcmpl-"):
            return f"{prefix}_{raw_id[len('chatcmpl-'):]}"
        return f"{prefix}_{raw_id}"
    return _new_id(prefix)


def _safe_json_loads(raw: Any) -> Any:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except (json.JSONDecodeError, TypeError, ValueError):
        return {"raw": raw}


def _safe_json_dumps(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value if value is not None else {}, ensure_ascii=False)


def _audio_format_from_mime(mime_type: str) -> str:
    mt = (mime_type or "").split(";", 1)[0].strip().lower()
    if mt.startswith("audio/"):
        sub = mt.split("/", 1)[1]
        if sub == "mpeg":
            return "mp3"
        if sub == "x-wav":
            return "wav"
        return sub or "wav"
    return "wav"


def _anthropic_image_block_to_openai(block: dict[str, Any]) -> dict[str, Any] | None:
    source = block.get("source")
    if not isinstance(source, dict):
        return None
    stype = source.get("type")
    if stype == "base64":
        data = source.get("data")
        if not isinstance(data, str) or not data:
            return None
        media_type = str(source.get("media_type") or "image/png").strip() or "image/png"
        return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{data}"}}
    if stype == "url":
        url = source.get("url")
        if not isinstance(url, str) or not url:
            return None
        return {"type": "image_url", "image_url": {"url": url}}
    return None


def _responses_content_to_openai(raw_content: Any) -> str | list[dict[str, Any]]:
    if isinstance(raw_content, str):
        return raw_content
    if not isinstance(raw_content, list):
        return ""
    text_parts: list[str] = []
    blocks: list[dict[str, Any]] = []
    has_multimodal = False
    for item in raw_content:
        if isinstance(item, str):
            text_parts.append(item)
            blocks.append({"type": "text", "text": item})
            continue
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype in ("input_text", "output_text", "text") or (itype is None and "text" in item):
            text = item.get("text")
            if isinstance(text, str):
                text_parts.append(text)
                blocks.append({"type": "text", "text": text})
        elif itype in ("input_image", "image_url"):
            img_field = item.get("image_url")
            if isinstance(img_field, dict):
                url = img_field.get("url")
                detail = img_field.get("detail") or item.get("detail")
            elif isinstance(img_field, str):
                url = img_field
                detail = item.get("detail")
            else:
                url = item.get("url")
                detail = item.get("detail")
            if isinstance(url, str) and url:
                has_multimodal = True
                img_obj: dict[str, Any] = {"url": url}
                if isinstance(detail, str) and detail:
                    img_obj["detail"] = detail
                blocks.append({"type": "image_url", "image_url": img_obj})
        elif itype == "input_audio":
            audio_obj = item.get("input_audio") if isinstance(item.get("input_audio"), dict) else item
            data = audio_obj.get("data")
            if isinstance(data, str) and data:
                has_multimodal = True
                fmt = str(audio_obj.get("format") or "wav").strip().lower() or "wav"
                blocks.append({"type": "input_audio", "input_audio": {"data": data, "format": fmt}})
    if has_multimodal:
        return blocks
    return "\n".join(text_parts)


def _extract_text_blocks(content: Any, text_types: tuple[str, ...] = ("text",)) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                item_type = item.get("type")
                if item_type in text_types or (item_type is None and "text" in item):
                    text = item.get("text")
                    if isinstance(text, str):
                        parts.append(text)
        return "\n".join(parts)
    return ""


# ---------------------------------------------------------------------------
# Anthropic Messages API (/v1/messages)
# ---------------------------------------------------------------------------

_OPENAI_TO_ANTHROPIC_STOP_REASON = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "end_turn",
}


def _map_finish_reason_to_anthropic(finish_reason: Any) -> str | None:
    if finish_reason is None:
        return None
    if isinstance(finish_reason, str):
        return _OPENAI_TO_ANTHROPIC_STOP_REASON.get(finish_reason, "end_turn")
    return "end_turn"


def anthropic_to_openai_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Translate an Anthropic /v1/messages request into OpenAI /v1/chat/completions format."""
    openai_req: dict[str, Any] = {}
    if "model" in payload:
        openai_req["model"] = payload["model"]

    messages: list[dict[str, Any]] = []

    system = payload.get("system")
    if system is not None:
        sys_text = _extract_text_blocks(system, text_types=("text",))
        if sys_text:
            messages.append({"role": "system", "content": sys_text})

    for msg in payload.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "user")
        content = msg.get("content")

        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue

        if not isinstance(content, list):
            messages.append({"role": role, "content": ""})
            continue

        if role == "assistant":
            text_parts: list[str] = []
            thinking_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []

            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    text = block.get("text")
                    if isinstance(text, str):
                        text_parts.append(text)
                elif btype == "thinking":
                    thinking = block.get("thinking")
                    if isinstance(thinking, str):
                        thinking_parts.append(thinking)
                elif btype == "tool_use":
                    tool_calls.append(
                        {
                            "id": block.get("id") or _new_id("call"),
                            "type": "function",
                            "function": {
                                "name": block.get("name", ""),
                                "arguments": _safe_json_dumps(block.get("input", {})),
                            },
                        }
                    )

            out_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(text_parts) if text_parts else (None if tool_calls else ""),
            }
            if thinking_parts:
                out_msg["reasoning_content"] = "\n".join(thinking_parts)
            if tool_calls:
                out_msg["tool_calls"] = tool_calls
            messages.append(out_msg)
        else:
            # User (or other) message: split tool_result blocks into role="tool" messages
            user_text_parts: list[str] = []
            user_blocks: list[dict[str, Any]] = []
            has_multimodal = False
            tool_messages: list[dict[str, Any]] = []

            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "tool_result":
                    tool_content = block.get("content", "")
                    if isinstance(tool_content, list):
                        tool_content_str = _extract_text_blocks(tool_content, text_types=("text",))
                    elif isinstance(tool_content, str):
                        tool_content_str = tool_content
                    else:
                        tool_content_str = _safe_json_dumps(tool_content)
                    tool_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": block.get("tool_use_id", ""),
                            "content": tool_content_str,
                        }
                    )
                elif btype == "text":
                    text = block.get("text")
                    if isinstance(text, str):
                        user_text_parts.append(text)
                        user_blocks.append({"type": "text", "text": text})
                elif btype == "image":
                    converted = _anthropic_image_block_to_openai(block)
                    if converted is not None:
                        has_multimodal = True
                        user_blocks.append(converted)
                elif btype == "image_url":
                    img_field = block.get("image_url")
                    if isinstance(img_field, dict) and isinstance(img_field.get("url"), str):
                        has_multimodal = True
                        user_blocks.append({"type": "image_url", "image_url": dict(img_field)})
                elif btype == "input_audio":
                    audio_obj = block.get("input_audio") if isinstance(block.get("input_audio"), dict) else block
                    data = audio_obj.get("data")
                    if isinstance(data, str) and data:
                        has_multimodal = True
                        fmt = str(audio_obj.get("format") or "wav").strip().lower() or "wav"
                        user_blocks.append({"type": "input_audio", "input_audio": {"data": data, "format": fmt}})

            messages.extend(tool_messages)
            if has_multimodal:
                messages.append({"role": role, "content": user_blocks})
            elif user_text_parts or not tool_messages:
                messages.append({"role": role, "content": "\n".join(user_text_parts)})

    openai_req["messages"] = messages

    if payload.get("max_tokens") is not None:
        openai_req["max_tokens"] = payload["max_tokens"]
    if payload.get("temperature") is not None:
        openai_req["temperature"] = payload["temperature"]
    if payload.get("top_p") is not None:
        openai_req["top_p"] = payload["top_p"]
    if payload.get("stop_sequences"):
        openai_req["stop"] = payload["stop_sequences"]
    if "stream" in payload:
        openai_req["stream"] = bool(payload["stream"])

    tools = payload.get("tools")
    if isinstance(tools, list) and tools:
        openai_tools: list[dict[str, Any]] = []
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
                openai_tools.append(tool)
            else:
                fn_def: dict[str, Any] = {
                    "name": tool.get("name", ""),
                    "parameters": tool.get("input_schema")
                    or {"type": "object", "properties": {}},
                }
                if "description" in tool and tool["description"] is not None:
                    fn_def["description"] = tool["description"]
                openai_tools.append({"type": "function", "function": fn_def})
        if openai_tools:
            openai_req["tools"] = openai_tools

    tool_choice = payload.get("tool_choice")
    if isinstance(tool_choice, str):
        openai_req["tool_choice"] = tool_choice
    elif isinstance(tool_choice, dict):
        tc_type = tool_choice.get("type")
        if tc_type == "auto":
            openai_req["tool_choice"] = "auto"
        elif tc_type == "any":
            openai_req["tool_choice"] = "required"
        elif tc_type == "none":
            openai_req["tool_choice"] = "none"
        elif tc_type == "tool" and tool_choice.get("name"):
            openai_req["tool_choice"] = {
                "type": "function",
                "function": {"name": tool_choice["name"]},
            }

    return openai_req


def openai_to_anthropic_response(
    resp: dict[str, Any], requested_model: str | None = None
) -> dict[str, Any]:
    """Translate an OpenAI /v1/chat/completions response into Anthropic /v1/messages format."""
    choices = resp.get("choices") or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = choice.get("message") or {}

    content_blocks: list[dict[str, Any]] = []

    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        content_blocks.append({"type": "thinking", "thinking": reasoning})

    text = message.get("content")
    if isinstance(text, str) and text:
        content_blocks.append({"type": "text", "text": text})
    elif isinstance(text, list):
        extracted = _extract_text_blocks(text, text_types=("text",))
        if extracted:
            content_blocks.append({"type": "text", "text": extracted})

    for tc in message.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        content_blocks.append(
            {
                "type": "tool_use",
                "id": tc.get("id") or _new_id("toolu"),
                "name": fn.get("name", ""),
                "input": _safe_json_loads(fn.get("arguments", "{}")),
            }
        )

    usage = resp.get("usage") or {}
    input_tokens = int(usage.get("prompt_tokens") or 0)
    output_tokens = int(usage.get("completion_tokens") or 0)

    return {
        "id": _coerce_id(resp.get("id"), "msg"),
        "type": "message",
        "role": "assistant",
        "model": requested_model or resp.get("model") or "",
        "content": content_blocks,
        "stop_reason": _map_finish_reason_to_anthropic(choice.get("finish_reason")),
        "stop_sequence": None,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        },
    }


class AnthropicStreamTranslator:
    """Stateful translator from OpenAI chat SSE chunks to Anthropic Messages SSE events."""

    def __init__(
        self,
        requested_model: str | None = None,
        message_id: str | None = None,
    ) -> None:
        self._requested_model = requested_model
        self._message_id = message_id
        self._model = requested_model or ""
        self._started = False
        self._finished = False
        self._next_block_index = 0
        self._active_block_index: int | None = None
        self._active_block_type: str | None = None
        self._active_tool_index: int | None = None
        self._stop_reason: str | None = None
        self._input_tokens = 0
        self._output_tokens = 0

    def _ensure_started(
        self, events: list[tuple[str, dict[str, Any]]], chunk: dict[str, Any] | None = None
    ) -> None:
        if self._started:
            return
        self._started = True
        if not self._message_id:
            self._message_id = _coerce_id((chunk or {}).get("id"), "msg")
        if not self._model:
            self._model = self._requested_model or (chunk or {}).get("model") or ""
        events.append(
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": self._message_id,
                        "type": "message",
                        "role": "assistant",
                        "model": self._model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {
                            "input_tokens": self._input_tokens,
                            "output_tokens": 0,
                        },
                    },
                },
            )
        )

    def _close_active_block(self, events: list[tuple[str, dict[str, Any]]]) -> None:
        if self._active_block_type is None:
            return
        events.append(
            (
                "content_block_stop",
                {
                    "type": "content_block_stop",
                    "index": self._active_block_index,
                },
            )
        )
        self._active_block_type = None
        self._active_block_index = None
        self._active_tool_index = None

    def _start_block(
        self,
        events: list[tuple[str, dict[str, Any]]],
        block_type: str,
        content_block: dict[str, Any],
    ) -> int:
        self._close_active_block(events)
        idx = self._next_block_index
        self._next_block_index += 1
        self._active_block_index = idx
        self._active_block_type = block_type
        events.append(
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": content_block,
                },
            )
        )
        return idx

    def feed_chunk(self, chunk: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        """Consume one OpenAI SSE JSON chunk and return zero or more (event_name, payload) tuples."""
        if self._finished or not isinstance(chunk, dict):
            return []

        events: list[tuple[str, dict[str, Any]]] = []

        usage = chunk.get("usage")
        if isinstance(usage, dict):
            if usage.get("prompt_tokens") is not None:
                self._input_tokens = int(usage["prompt_tokens"])
            if usage.get("completion_tokens") is not None:
                self._output_tokens = int(usage["completion_tokens"])

        self._ensure_started(events, chunk)

        choices = chunk.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return events

        choice = choices[0]
        delta = choice.get("delta") or {}

        reasoning = delta.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            if self._active_block_type != "thinking":
                self._start_block(events, "thinking", {"type": "thinking", "thinking": ""})
            events.append(
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": self._active_block_index,
                        "delta": {
                            "type": "thinking_delta",
                            "thinking": reasoning,
                        },
                    },
                )
            )

        text = delta.get("content")
        if isinstance(text, str) and text:
            if self._active_block_type != "text":
                self._start_block(events, "text", {"type": "text", "text": ""})
            events.append(
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": self._active_block_index,
                        "delta": {
                            "type": "text_delta",
                            "text": text,
                        },
                    },
                )
            )

        tool_calls = delta.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc_delta in tool_calls:
                if not isinstance(tc_delta, dict):
                    continue
                tc_idx = int(tc_delta.get("index", 0))
                fn = tc_delta.get("function") or {}
                if self._active_block_type != "tool_use" or self._active_tool_index != tc_idx:
                    tc_id = tc_delta.get("id") or _new_id("toolu")
                    tc_name = fn.get("name") or ""
                    self._start_block(
                        events,
                        "tool_use",
                        {
                            "type": "tool_use",
                            "id": tc_id,
                            "name": tc_name,
                            "input": {},
                        },
                    )
                    self._active_tool_index = tc_idx
                args_part = fn.get("arguments")
                if isinstance(args_part, str) and args_part:
                    events.append(
                        (
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": self._active_block_index,
                                "delta": {
                                    "type": "input_json_delta",
                                    "partial_json": args_part,
                                },
                            },
                        )
                    )

        finish_reason = choice.get("finish_reason")
        if finish_reason is not None:
            self._stop_reason = _map_finish_reason_to_anthropic(finish_reason)

        return events

    def finish(self) -> list[tuple[str, dict[str, Any]]]:
        """Finalize the Anthropic SSE stream, closing open blocks and emitting message_delta/message_stop."""
        if self._finished:
            return []
        self._finished = True
        events: list[tuple[str, dict[str, Any]]] = []
        self._ensure_started(events)
        self._close_active_block(events)
        events.append(
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": self._stop_reason or "end_turn",
                        "stop_sequence": None,
                    },
                    "usage": {
                        "output_tokens": self._output_tokens,
                    },
                },
            )
        )
        events.append(("message_stop", {"type": "message_stop"}))
        return events


# ---------------------------------------------------------------------------
# OpenAI Responses API (/v1/responses)
# ---------------------------------------------------------------------------


def responses_to_openai_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Translate an OpenAI /v1/responses request into OpenAI /v1/chat/completions format."""
    openai_req: dict[str, Any] = {}
    if "model" in payload:
        openai_req["model"] = payload["model"]

    messages: list[dict[str, Any]] = []

    instructions = payload.get("instructions")
    if isinstance(instructions, str) and instructions:
        messages.append({"role": "system", "content": instructions})

    inp = payload.get("input")
    if isinstance(inp, str):
        messages.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        for item in inp:
            if isinstance(item, str):
                messages.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "function_call":
                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": item.get("call_id") or item.get("id") or _new_id("call"),
                                "type": "function",
                                "function": {
                                    "name": item.get("name", ""),
                                    "arguments": _safe_json_dumps(item.get("arguments", "{}")),
                                },
                            }
                        ],
                    }
                )
            elif item_type == "function_call_output":
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": item.get("call_id", ""),
                        "content": _safe_json_dumps(item.get("output", ""))
                        if not isinstance(item.get("output"), str)
                        else item["output"],
                    }
                )
            else:
                role = item.get("role", "user")
                if role == "developer":
                    role = "system"
                raw_content = item.get("content", "")
                converted_content = _responses_content_to_openai(raw_content)
                messages.append({"role": role, "content": converted_content})

    openai_req["messages"] = messages

    if payload.get("max_output_tokens") is not None:
        openai_req["max_tokens"] = payload["max_output_tokens"]
    if payload.get("temperature") is not None:
        openai_req["temperature"] = payload["temperature"]
    if payload.get("top_p") is not None:
        openai_req["top_p"] = payload["top_p"]
    if "stream" in payload:
        openai_req["stream"] = bool(payload["stream"])

    tools = payload.get("tools")
    if isinstance(tools, list) and tools:
        openai_tools: list[dict[str, Any]] = []
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
                openai_tools.append(tool)
            elif tool.get("type") == "function" or "name" in tool:
                fn_def: dict[str, Any] = {
                    "name": tool.get("name", ""),
                    "parameters": tool.get("parameters")
                    or {"type": "object", "properties": {}},
                }
                if "description" in tool and tool["description"] is not None:
                    fn_def["description"] = tool["description"]
                openai_tools.append({"type": "function", "function": fn_def})
        if openai_tools:
            openai_req["tools"] = openai_tools

    tool_choice = payload.get("tool_choice")
    if isinstance(tool_choice, str):
        openai_req["tool_choice"] = tool_choice
    elif isinstance(tool_choice, dict):
        if tool_choice.get("type") == "function" and tool_choice.get("name"):
            openai_req["tool_choice"] = {
                "type": "function",
                "function": {"name": tool_choice["name"]},
            }
        else:
            openai_req["tool_choice"] = tool_choice

    return openai_req


def openai_to_responses_response(
    resp: dict[str, Any], requested_model: str | None = None
) -> dict[str, Any]:
    """Translate an OpenAI /v1/chat/completions response into OpenAI /v1/responses format."""
    choices = resp.get("choices") or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = choice.get("message") or {}

    raw_content = message.get("content")
    text = (
        raw_content
        if isinstance(raw_content, str)
        else _extract_text_blocks(raw_content, text_types=("text", "output_text"))
    )
    tool_calls = message.get("tool_calls") or []

    output: list[dict[str, Any]] = []
    if text or not tool_calls:
        output.append(
            {
                "id": _new_id("msg"),
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": text,
                        "annotations": [],
                    }
                ],
            }
        )

    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        output.append(
            {
                "id": _new_id("fc"),
                "type": "function_call",
                "status": "completed",
                "call_id": tc.get("id") or _new_id("call"),
                "name": fn.get("name", ""),
                "arguments": _safe_json_dumps(fn.get("arguments", "{}")),
            }
        )

    usage = resp.get("usage") or {}
    input_tokens = int(usage.get("prompt_tokens") or 0)
    output_tokens = int(usage.get("completion_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or (input_tokens + output_tokens))

    return {
        "id": _coerce_id(resp.get("id"), "resp"),
        "object": "response",
        "created_at": int(resp.get("created") or time.time()),
        "status": "completed",
        "model": requested_model or resp.get("model") or "",
        "output": output,
        "output_text": text,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
        },
    }


class ResponsesStreamTranslator:
    """Stateful translator from OpenAI chat SSE chunks to OpenAI Responses SSE events."""

    def __init__(
        self,
        requested_model: str | None = None,
        response_id: str | None = None,
    ) -> None:
        self._requested_model = requested_model
        self._response_id = response_id
        self._model = requested_model or ""
        self._created_at = int(time.time())
        self._msg_item_id = _new_id("msg")
        self._started = False
        self._finished = False
        self._text_parts: list[str] = []
        self._tool_calls: dict[int, dict[str, Any]] = {}
        self._input_tokens = 0
        self._output_tokens = 0
        self._total_tokens = 0

    def _ensure_started(
        self, events: list[tuple[str, dict[str, Any]]], chunk: dict[str, Any] | None = None
    ) -> None:
        if self._started:
            return
        self._started = True
        if not self._response_id:
            self._response_id = _coerce_id((chunk or {}).get("id"), "resp")
        if not self._model:
            self._model = self._requested_model or (chunk or {}).get("model") or ""
        if chunk and chunk.get("created"):
            self._created_at = int(chunk["created"])
        events.append(
            (
                "response.created",
                {
                    "type": "response.created",
                    "response": {
                        "id": self._response_id,
                        "object": "response",
                        "created_at": self._created_at,
                        "status": "in_progress",
                        "model": self._model,
                        "output": [],
                        "output_text": "",
                    },
                },
            )
        )

    def feed_chunk(self, chunk: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        """Consume one OpenAI SSE JSON chunk and return zero or more (event_name, payload) tuples."""
        if self._finished or not isinstance(chunk, dict):
            return []

        events: list[tuple[str, dict[str, Any]]] = []

        usage = chunk.get("usage")
        if isinstance(usage, dict):
            if usage.get("prompt_tokens") is not None:
                self._input_tokens = int(usage["prompt_tokens"])
            if usage.get("completion_tokens") is not None:
                self._output_tokens = int(usage["completion_tokens"])
            if usage.get("total_tokens") is not None:
                self._total_tokens = int(usage["total_tokens"])
            else:
                self._total_tokens = self._input_tokens + self._output_tokens

        self._ensure_started(events, chunk)

        choices = chunk.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return events

        delta = choices[0].get("delta") or {}

        text = delta.get("content")
        if isinstance(text, str) and text:
            self._text_parts.append(text)
            events.append(
                (
                    "response.output_text.delta",
                    {
                        "type": "response.output_text.delta",
                        "item_id": self._msg_item_id,
                        "output_index": 0,
                        "content_index": 0,
                        "delta": text,
                    },
                )
            )

        tool_calls = delta.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc_delta in tool_calls:
                if not isinstance(tc_delta, dict):
                    continue
                idx = int(tc_delta.get("index", 0))
                entry = self._tool_calls.setdefault(
                    idx,
                    {
                        "id": _new_id("fc"),
                        "call_id": tc_delta.get("id") or _new_id("call"),
                        "name": "",
                        "arguments": [],
                    },
                )
                if tc_delta.get("id"):
                    entry["call_id"] = tc_delta["id"]
                fn = tc_delta.get("function") or {}
                if fn.get("name"):
                    entry["name"] = fn["name"]
                if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                    entry["arguments"].append(fn["arguments"])
                    events.append(
                        (
                            "response.function_call_arguments.delta",
                            {
                                "type": "response.function_call_arguments.delta",
                                "item_id": entry["id"],
                                "output_index": idx + (1 if self._text_parts else 0),
                                "delta": fn["arguments"],
                            },
                        )
                    )

        return events

    def finish(self) -> list[tuple[str, dict[str, Any]]]:
        """Finalize the Responses SSE stream with output_text.done and response.completed."""
        if self._finished:
            return []
        self._finished = True
        events: list[tuple[str, dict[str, Any]]] = []
        self._ensure_started(events)

        full_text = "".join(self._text_parts)
        output: list[dict[str, Any]] = []

        if self._text_parts or not self._tool_calls:
            events.append(
                (
                    "response.output_text.done",
                    {
                        "type": "response.output_text.done",
                        "item_id": self._msg_item_id,
                        "output_index": 0,
                        "content_index": 0,
                        "text": full_text,
                    },
                )
            )
            output.append(
                {
                    "id": self._msg_item_id,
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": full_text,
                            "annotations": [],
                        }
                    ],
                }
            )

        for idx in sorted(self._tool_calls):
            entry = self._tool_calls[idx]
            output.append(
                {
                    "id": entry["id"],
                    "type": "function_call",
                    "status": "completed",
                    "call_id": entry["call_id"],
                    "name": entry["name"],
                    "arguments": "".join(entry["arguments"]),
                }
            )

        total_tokens = self._total_tokens or (self._input_tokens + self._output_tokens)
        events.append(
            (
                "response.completed",
                {
                    "type": "response.completed",
                    "response": {
                        "id": self._response_id,
                        "object": "response",
                        "created_at": self._created_at,
                        "status": "completed",
                        "model": self._model,
                        "output": output,
                        "output_text": full_text,
                        "usage": {
                            "input_tokens": self._input_tokens,
                            "output_tokens": self._output_tokens,
                            "total_tokens": total_tokens,
                        },
                    },
                },
            )
        )
        return events


# ---------------------------------------------------------------------------
# Gemini GenerateContent API (/v1beta/models/<model>:generateContent)
# ---------------------------------------------------------------------------

_OPENAI_TO_GEMINI_FINISH_REASON = {
    "stop": "STOP",
    "length": "MAX_TOKENS",
    "content_filter": "SAFETY",
    "tool_calls": "STOP",
    "function_call": "STOP",
}


def _map_finish_reason_to_gemini(finish_reason: Any) -> str:
    if isinstance(finish_reason, str):
        return _OPENAI_TO_GEMINI_FINISH_REASON.get(finish_reason, "OTHER")
    return "FINISH_REASON_UNSPECIFIED"


def _gemini_parts_to_text(parts: Any) -> str:
    if not isinstance(parts, list):
        return ""
    texts: list[str] = []
    for part in parts:
        if isinstance(part, dict) and isinstance(part.get("text"), str):
            texts.append(part["text"])
    return "\n".join(texts)


def gemini_to_openai_request(payload: dict[str, Any], model: str) -> dict[str, Any]:
    """Translate a Gemini generateContent request into OpenAI /v1/chat/completions format."""
    openai_req: dict[str, Any] = {"model": model}
    messages: list[dict[str, Any]] = []

    sys_inst = payload.get("systemInstruction") or payload.get("system_instruction")
    if isinstance(sys_inst, dict):
        sys_text = _gemini_parts_to_text(sys_inst.get("parts"))
        if sys_text:
            messages.append({"role": "system", "content": sys_text})
    elif isinstance(sys_inst, str) and sys_inst:
        messages.append({"role": "system", "content": sys_inst})

    for content in payload.get("contents") or []:
        if not isinstance(content, dict):
            continue
        raw_role = content.get("role", "user")
        role = "assistant" if raw_role == "model" else raw_role
        parts = content.get("parts") or []

        text_parts: list[str] = []
        content_blocks: list[dict[str, Any]] = []
        has_multimodal = False
        tool_calls: list[dict[str, Any]] = []
        tool_responses: list[dict[str, Any]] = []

        for part in parts:
            if not isinstance(part, dict):
                continue
            if isinstance(part.get("text"), str):
                text_parts.append(part["text"])
                content_blocks.append({"type": "text", "text": part["text"]})
            elif isinstance(part.get("inlineData"), dict) or isinstance(part.get("inline_data"), dict):
                inline = part.get("inlineData") if isinstance(part.get("inlineData"), dict) else part.get("inline_data")
                assert isinstance(inline, dict)
                mime = str(inline.get("mimeType") or inline.get("mime_type") or "").strip().lower()
                data = inline.get("data")
                if isinstance(data, str) and data:
                    if mime.startswith("image/"):
                        has_multimodal = True
                        content_blocks.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime};base64,{data}"},
                            }
                        )
                    elif mime.startswith("audio/"):
                        has_multimodal = True
                        content_blocks.append(
                            {
                                "type": "input_audio",
                                "input_audio": {
                                    "data": data,
                                    "format": _audio_format_from_mime(mime),
                                },
                            }
                        )
            elif isinstance(part.get("functionCall"), dict):
                fc = part["functionCall"]
                tool_calls.append(
                    {
                        "id": fc.get("id") or _new_id("call"),
                        "type": "function",
                        "function": {
                            "name": fc.get("name", ""),
                            "arguments": _safe_json_dumps(fc.get("args", {})),
                        },
                    }
                )
            elif isinstance(part.get("functionResponse"), dict):
                fr = part["functionResponse"]
                tool_responses.append(
                    {
                        "role": "tool",
                        "tool_call_id": fr.get("id") or fr.get("name") or "",
                        "content": _safe_json_dumps(fr.get("response", {})),
                    }
                )

        if tool_responses:
            messages.extend(tool_responses)
            if has_multimodal:
                messages.append({"role": role, "content": content_blocks})
            elif text_parts:
                messages.append({"role": role, "content": "\n".join(text_parts)})
        elif tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": "\n".join(text_parts) if text_parts else None,
                    "tool_calls": tool_calls,
                }
            )
        elif has_multimodal:
            messages.append({"role": role, "content": content_blocks})
        else:
            messages.append({"role": role, "content": "\n".join(text_parts)})

    openai_req["messages"] = messages

    gen_cfg = payload.get("generationConfig") or payload.get("generation_config")
    if isinstance(gen_cfg, dict):
        if gen_cfg.get("temperature") is not None:
            openai_req["temperature"] = gen_cfg["temperature"]
        if gen_cfg.get("topP") is not None:
            openai_req["top_p"] = gen_cfg["topP"]
        if gen_cfg.get("maxOutputTokens") is not None:
            openai_req["max_tokens"] = gen_cfg["maxOutputTokens"]
        if gen_cfg.get("stopSequences"):
            openai_req["stop"] = gen_cfg["stopSequences"]

    tools = payload.get("tools")
    if isinstance(tools, list) and tools:
        openai_tools: list[dict[str, Any]] = []
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            for decl in tool.get("functionDeclarations") or []:
                if not isinstance(decl, dict):
                    continue
                fn_def: dict[str, Any] = {
                    "name": decl.get("name", ""),
                    "parameters": decl.get("parameters")
                    or {"type": "object", "properties": {}},
                }
                if "description" in decl and decl["description"] is not None:
                    fn_def["description"] = decl["description"]
                openai_tools.append({"type": "function", "function": fn_def})
        if openai_tools:
            openai_req["tools"] = openai_tools

    return openai_req


def openai_to_gemini_response(resp: dict[str, Any]) -> dict[str, Any]:
    """Translate an OpenAI /v1/chat/completions response into Gemini generateContent format."""
    choices = resp.get("choices") or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = choice.get("message") or {}

    parts: list[dict[str, Any]] = []
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        parts.append({"text": reasoning, "thought": True})

    text = message.get("content")
    if isinstance(text, str) and text:
        parts.append({"text": text})

    for tc in message.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        parts.append(
            {
                "functionCall": {
                    "name": fn.get("name", ""),
                    "args": _safe_json_loads(fn.get("arguments", "{}")),
                }
            }
        )

    if not parts:
        parts.append({"text": ""})

    usage = resp.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))

    return {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": parts,
                },
                "finishReason": _map_finish_reason_to_gemini(choice.get("finish_reason")),
                "index": int(choice.get("index") or 0),
            }
        ],
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": completion_tokens,
            "totalTokenCount": total_tokens,
        },
    }


def openai_chunk_to_gemini_chunk(chunk: dict[str, Any]) -> dict[str, Any] | None:
    """Convert a single OpenAI chat SSE chunk to a Gemini streamGenerateContent chunk."""
    if not isinstance(chunk, dict):
        return None

    usage = chunk.get("usage")
    usage_metadata: dict[str, int] | None = None
    if isinstance(usage, dict):
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        usage_metadata = {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": completion_tokens,
            "totalTokenCount": total_tokens,
        }

    choices = chunk.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        if usage_metadata is not None:
            return {"candidates": [], "usageMetadata": usage_metadata}
        return None

    choice = choices[0]
    delta = choice.get("delta") or {}
    finish_reason = choice.get("finish_reason")

    parts: list[dict[str, Any]] = []
    reasoning = delta.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        parts.append({"text": reasoning, "thought": True})

    text = delta.get("content")
    if isinstance(text, str) and text:
        parts.append({"text": text})

    for tc in delta.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        if fn.get("name"):
            parts.append(
                {
                    "functionCall": {
                        "name": fn["name"],
                        "args": _safe_json_loads(fn.get("arguments", "{}")),
                    }
                }
            )

    if not parts and finish_reason is None and usage_metadata is None:
        return None

    candidate: dict[str, Any] = {
        "content": {
            "role": "model",
            "parts": parts,
        },
        "index": int(choice.get("index") or 0),
    }
    if finish_reason is not None:
        candidate["finishReason"] = _map_finish_reason_to_gemini(finish_reason)

    out: dict[str, Any] = {"candidates": [candidate]}
    if usage_metadata is not None:
        out["usageMetadata"] = usage_metadata
    return out
