"""Comprehensive unit tests for multi-protocol wire translation."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engines" / "zako" / "tools"))

from zako_serving import protocol_translation as pt


# ---------------------------------------------------------------------------
# Module boundary & zero-dependency hygiene
# ---------------------------------------------------------------------------


def test_protocol_translation_is_pure_stdlib_and_respects_boundaries():
    source_path = Path(pt.__file__)
    tree = ast.parse(source_path.read_text())
    allowed_imports = {"__future__", "json", "time", "uuid", "typing"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in allowed_imports, f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Relative imports not allowed"
            root = (node.module or "").split(".")[0]
            assert root in allowed_imports, f"Disallowed import-from: {node.module}"


# ---------------------------------------------------------------------------
# Anthropic Messages API (/v1/messages)
# ---------------------------------------------------------------------------


def test_anthropic_to_openai_request_basic_and_system_formats():
    req_str_sys = pt.anthropic_to_openai_request(
        {
            "model": "claude-sonnet-4-20250514",
            "system": "You are terse.",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 256,
            "temperature": 0.2,
            "top_p": 0.9,
            "stop_sequences": ["END", "STOP"],
            "stream": True,
        }
    )
    assert req_str_sys == {
        "model": "claude-sonnet-4-20250514",
        "messages": [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "Hi"},
        ],
        "max_tokens": 256,
        "temperature": 0.2,
        "top_p": 0.9,
        "stop": ["END", "STOP"],
        "stream": True,
    }

    req_list_sys = pt.anthropic_to_openai_request(
        {
            "model": "qwen4",
            "system": [
                {"type": "text", "text": "Line 1"},
                {"type": "text", "text": "Line 2"},
            ],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Hello"}]}
            ],
        }
    )
    assert req_list_sys["messages"][0] == {"role": "system", "content": "Line 1\nLine 2"}
    assert req_list_sys["messages"][1] == {"role": "user", "content": "Hello"}


def test_anthropic_to_openai_request_tools_thinking_and_tool_results():
    payload = {
        "model": "qwen4",
        "messages": [
            {"role": "user", "content": "Check weather in Phnom Penh"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Need to call get_weather"},
                    {"type": "text", "text": "Checking now."},
                    {
                        "type": "tool_use",
                        "id": "toolu_01",
                        "name": "get_weather",
                        "input": {"city": "Phnom Penh"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_01",
                        "content": [{"type": "text", "text": "32C sunny"}],
                    },
                    {"type": "text", "text": "Also convert to F."},
                ],
            },
        ],
        "tools": [
            {
                "name": "get_weather",
                "description": "Get city weather",
                "input_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
        ],
        "tool_choice": {"type": "tool", "name": "get_weather"},
    }
    out = pt.anthropic_to_openai_request(payload)

    assert len(out["messages"]) == 4
    assistant_msg = out["messages"][1]
    assert assistant_msg["role"] == "assistant"
    assert assistant_msg["content"] == "Checking now."
    assert assistant_msg["reasoning_content"] == "Need to call get_weather"
    assert len(assistant_msg["tool_calls"]) == 1
    assert assistant_msg["tool_calls"][0]["id"] == "toolu_01"
    assert assistant_msg["tool_calls"][0]["function"]["name"] == "get_weather"
    assert json.loads(assistant_msg["tool_calls"][0]["function"]["arguments"]) == {
        "city": "Phnom Penh"
    }

    assert out["messages"][2] == {
        "role": "tool",
        "tool_call_id": "toolu_01",
        "content": "32C sunny",
    }
    assert out["messages"][3] == {"role": "user", "content": "Also convert to F."}

    assert out["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get city weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    assert out["tool_choice"] == {"type": "function", "function": {"name": "get_weather"}}


@pytest.mark.parametrize(
    ("anthropic_choice", "expected"),
    [
        ({"type": "auto"}, "auto"),
        ({"type": "any"}, "required"),
        ({"type": "none"}, "none"),
        ("auto", "auto"),
    ],
)
def test_anthropic_tool_choice_variants(anthropic_choice, expected):
    out = pt.anthropic_to_openai_request(
        {"model": "m", "messages": [], "tool_choice": anthropic_choice}
    )
    assert out["tool_choice"] == expected


@pytest.mark.parametrize(
    ("finish_reason", "expected_stop_reason"),
    [
        ("stop", "end_turn"),
        ("length", "max_tokens"),
        ("tool_calls", "tool_use"),
        (None, None),
    ],
)
def test_openai_to_anthropic_response_stop_reasons_and_blocks(
    finish_reason, expected_stop_reason
):
    openai_resp = {
        "id": "chatcmpl-abc123",
        "model": "backend-model",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "reasoning_content": "step 1",
                    "content": "final answer",
                    "tool_calls": [
                        {
                            "id": "call_99",
                            "type": "function",
                            "function": {
                                "name": "lookup",
                                "arguments": '{"q": "zako"}',
                            },
                        }
                    ],
                },
                "finish_reason": finish_reason,
            }
        ],
        "usage": {"prompt_tokens": 17, "completion_tokens": 23, "total_tokens": 40},
    }
    out = pt.openai_to_anthropic_response(openai_resp, requested_model="claude-alias")
    assert out["id"] == "msg_abc123"
    assert out["type"] == "message"
    assert out["role"] == "assistant"
    assert out["model"] == "claude-alias"
    assert out["stop_reason"] == expected_stop_reason
    assert out["usage"] == {"input_tokens": 17, "output_tokens": 23}
    assert out["content"] == [
        {"type": "thinking", "thinking": "step 1"},
        {"type": "text", "text": "final answer"},
        {"type": "tool_use", "id": "call_99", "name": "lookup", "input": {"q": "zako"}},
    ]


def test_openai_to_anthropic_response_handles_malformed_tool_json_and_empty_choices():
    resp = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_bad",
                            "type": "function",
                            "function": {"name": "broken", "arguments": "{not-json"},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ]
    }
    out = pt.openai_to_anthropic_response(resp)
    assert out["content"] == [
        {"type": "tool_use", "id": "call_bad", "name": "broken", "input": {"raw": "{not-json"}}
    ]

    empty = pt.openai_to_anthropic_response({"choices": []})
    assert empty["content"] == []
    assert empty["usage"] == {"input_tokens": 0, "output_tokens": 0}


def test_anthropic_stream_translator_thinking_text_and_tool_calls():
    tr = pt.AnthropicStreamTranslator(requested_model="claude-test")
    chunks = [
        {
            "id": "chatcmpl-stream1",
            "model": "backend",
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-stream1",
            "choices": [{"index": 0, "delta": {"reasoning_content": "Hmm"}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-stream1",
            "choices": [{"index": 0, "delta": {"reasoning_content": "..."}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-stream1",
            "choices": [{"index": 0, "delta": {"content": "Calling tool"}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-stream1",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "add", "arguments": '{"a":'},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-stream1",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": " 1}"}}
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        },
        {
            "id": "chatcmpl-stream1",
            "choices": [],
            "usage": {"prompt_tokens": 11, "completion_tokens": 19},
        },
    ]

    events: list[tuple[str, dict]] = []
    for c in chunks:
        events.extend(tr.feed_chunk(c))
    events.extend(tr.finish())
    # Idempotent finish
    assert tr.finish() == []

    event_names = [name for name, _ in events]
    assert event_names == [
        "message_start",
        "content_block_start",  # thinking idx 0
        "content_block_delta",  # thinking "Hmm"
        "content_block_delta",  # thinking "..."
        "content_block_stop",   # close idx 0
        "content_block_start",  # text idx 1
        "content_block_delta",  # text "Calling tool"
        "content_block_stop",   # close idx 1
        "content_block_start",  # tool_use idx 2
        "content_block_delta",  # input_json_delta '{"a":'
        "content_block_delta",  # input_json_delta ' 1}'
        "content_block_stop",   # close idx 2
        "message_delta",
        "message_stop",
    ]
    assert events[0][1]["message"]["id"] == "msg_stream1"
    assert events[0][1]["message"]["model"] == "claude-test"
    assert events[2][1]["delta"] == {"type": "thinking_delta", "thinking": "Hmm"}
    assert events[6][1]["delta"] == {"type": "text_delta", "text": "Calling tool"}
    assert events[8][1]["content_block"] == {
        "type": "tool_use",
        "id": "call_1",
        "name": "add",
        "input": {},
    }
    assert events[9][1]["delta"] == {"type": "input_json_delta", "partial_json": '{"a":'}
    assert events[12][1]["delta"]["stop_reason"] == "tool_use"
    assert events[12][1]["usage"] == {"output_tokens": 19}


def test_anthropic_stream_translator_empty_stream_finish():
    tr = pt.AnthropicStreamTranslator(requested_model="m")
    events = tr.finish()
    assert [n for n, _ in events] == ["message_start", "message_delta", "message_stop"]


# ---------------------------------------------------------------------------
# OpenAI Responses API (/v1/responses)
# ---------------------------------------------------------------------------


def test_responses_to_openai_request_string_and_structured_inputs():
    simple = pt.responses_to_openai_request(
        {
            "model": "gpt-4o",
            "instructions": "Be brief.",
            "input": "Hello!",
            "max_output_tokens": 128,
            "temperature": 0.5,
            "top_p": 0.95,
            "stream": False,
        }
    )
    assert simple == {
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hello!"},
        ],
        "max_tokens": 128,
        "temperature": 0.5,
        "top_p": 0.95,
        "stream": False,
    }

    structured = pt.responses_to_openai_request(
        {
            "model": "qwen4",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Run calc"}],
                },
                {
                    "type": "function_call",
                    "call_id": "call_abc",
                    "name": "calc",
                    "arguments": '{"x": 2}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_abc",
                    "output": "4",
                },
            ],
            "tools": [
                {
                    "type": "function",
                    "name": "calc",
                    "description": "Calculator",
                    "parameters": {"type": "object", "properties": {"x": {"type": "number"}}},
                }
            ],
        }
    )
    assert structured["messages"][0] == {"role": "user", "content": "Run calc"}
    assert structured["messages"][1]["role"] == "assistant"
    assert structured["messages"][1]["tool_calls"][0]["id"] == "call_abc"
    assert structured["messages"][2] == {
        "role": "tool",
        "tool_call_id": "call_abc",
        "content": "4",
    }
    assert structured["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "calc",
                "description": "Calculator",
                "parameters": {"type": "object", "properties": {"x": {"type": "number"}}},
            },
        }
    ]


def test_openai_to_responses_response_text_and_tool_calls():
    openai_resp = {
        "id": "chatcmpl-xyz",
        "created": 1700000000,
        "model": "backend",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Here you go.",
                    "tool_calls": [
                        {
                            "id": "call_77",
                            "type": "function",
                            "function": {"name": "search", "arguments": '{"q":"hi"}'},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 15, "total_tokens": 25},
    }
    out = pt.openai_to_responses_response(openai_resp, requested_model="resp-model")
    assert out["id"] == "resp_xyz"
    assert out["object"] == "response"
    assert out["status"] == "completed"
    assert out["model"] == "resp-model"
    assert out["output_text"] == "Here you go."
    assert out["usage"] == {"input_tokens": 10, "output_tokens": 15, "total_tokens": 25}
    assert len(out["output"]) == 2
    assert out["output"][0]["type"] == "message"
    assert out["output"][0]["content"][0]["text"] == "Here you go."
    assert out["output"][1]["type"] == "function_call"
    assert out["output"][1]["call_id"] == "call_77"
    assert out["output"][1]["name"] == "search"
    assert out["output"][1]["arguments"] == '{"q":"hi"}'


def test_responses_stream_translator_text_and_usage():
    tr = pt.ResponsesStreamTranslator(requested_model="qwen4")
    chunks = [
        {
            "id": "chatcmpl-r1",
            "created": 1700000100,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-r1",
            "choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-r1",
            "choices": [{"index": 0, "delta": {"content": " world"}, "finish_reason": "stop"}],
        },
        {
            "id": "chatcmpl-r1",
            "choices": [],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        },
    ]

    events: list[tuple[str, dict]] = []
    for c in chunks:
        events.extend(tr.feed_chunk(c))
    events.extend(tr.finish())
    assert tr.finish() == []

    names = [n for n, _ in events]
    assert names == [
        "response.created",
        "response.output_text.delta",
        "response.output_text.delta",
        "response.output_text.done",
        "response.completed",
    ]
    assert events[0][1]["response"]["id"] == "resp_r1"
    assert events[1][1]["delta"] == "Hello"
    assert events[2][1]["delta"] == " world"
    assert events[3][1]["text"] == "Hello world"
    completed = events[4][1]["response"]
    assert completed["status"] == "completed"
    assert completed["output_text"] == "Hello world"
    assert completed["usage"] == {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}


def test_responses_stream_translator_tool_call():
    tr = pt.ResponsesStreamTranslator(requested_model="qwen4")
    events: list[tuple[str, dict]] = []
    events.extend(
        tr.feed_chunk(
            {
                "id": "chatcmpl-rt",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_t1",
                                    "function": {"name": "ping", "arguments": '{"host":'},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            }
        )
    )
    events.extend(
        tr.feed_chunk(
            {
                "id": "chatcmpl-rt",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "function": {"arguments": '"1.1.1.1"}'}}
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            }
        )
    )
    events.extend(tr.finish())

    completed = [p for n, p in events if n == "response.completed"][0]["response"]
    assert len(completed["output"]) == 1
    assert completed["output"][0]["type"] == "function_call"
    assert completed["output"][0]["call_id"] == "call_t1"
    assert completed["output"][0]["name"] == "ping"
    assert completed["output"][0]["arguments"] == '{"host":"1.1.1.1"}'


# ---------------------------------------------------------------------------
# Gemini GenerateContent API
# ---------------------------------------------------------------------------


def test_gemini_to_openai_request_full():
    payload = {
        "systemInstruction": {"parts": [{"text": "Act as a router."}]},
        "contents": [
            {"role": "user", "parts": [{"text": "Hi"}]},
            {"role": "model", "parts": [{"text": "Hello!"}]},
            {"role": "user", "parts": [{"text": "Bye"}]},
        ],
        "generationConfig": {
            "temperature": 0.3,
            "topP": 0.85,
            "maxOutputTokens": 512,
            "stopSequences": ["###"],
        },
    }
    out = pt.gemini_to_openai_request(payload, model="gemini-2.5-pro")
    assert out == {
        "model": "gemini-2.5-pro",
        "messages": [
            {"role": "system", "content": "Act as a router."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "Bye"},
        ],
        "temperature": 0.3,
        "top_p": 0.85,
        "max_tokens": 512,
        "stop": ["###"],
    }


def test_gemini_to_openai_request_function_calling():
    payload = {
        "contents": [
            {"role": "user", "parts": [{"text": "Weather?"}]},
            {
                "role": "model",
                "parts": [{"functionCall": {"name": "get_weather", "args": {"city": "PNH"}}}],
            },
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "name": "get_weather",
                            "response": {"temp": 31},
                        }
                    }
                ],
            },
        ],
        "tools": [
            {
                "functionDeclarations": [
                    {
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                    }
                ]
            }
        ],
    }
    out = pt.gemini_to_openai_request(payload, model="gemini-test")
    assert out["messages"][1]["role"] == "assistant"
    assert out["messages"][1]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert out["messages"][2]["role"] == "tool"
    assert json.loads(out["messages"][2]["content"]) == {"temp": 31}
    assert out["tools"][0]["function"]["name"] == "get_weather"


def test_openai_to_gemini_response():
    openai_resp = {
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "reasoning_content": "thinking...",
                    "content": "Answer is 42.",
                    "tool_calls": [
                        {
                            "id": "call_g1",
                            "type": "function",
                            "function": {"name": "verify", "arguments": '{"n": 42}'},
                        }
                    ],
                },
                "finish_reason": "length",
            }
        ],
        "usage": {"prompt_tokens": 8, "completion_tokens": 12, "total_tokens": 20},
    }
    out = pt.openai_to_gemini_response(openai_resp)
    cand = out["candidates"][0]
    assert cand["content"]["role"] == "model"
    assert cand["content"]["parts"] == [
        {"text": "thinking...", "thought": True},
        {"text": "Answer is 42."},
        {"functionCall": {"name": "verify", "args": {"n": 42}}},
    ]
    assert cand["finishReason"] == "MAX_TOKENS"
    assert out["usageMetadata"] == {
        "promptTokenCount": 8,
        "candidatesTokenCount": 12,
        "totalTokenCount": 20,
    }


def test_openai_chunk_to_gemini_chunk_variants():
    # Role-only chunk without content/finish/usage -> None
    assert (
        pt.openai_chunk_to_gemini_chunk(
            {"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
        )
        is None
    )

    # Text chunk
    c1 = pt.openai_chunk_to_gemini_chunk(
        {"choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}]}
    )
    assert c1 == {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "Hello"}]}, "index": 0}]
    }

    # Finish chunk with usage
    c2 = pt.openai_chunk_to_gemini_chunk(
        {
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
        }
    )
    assert c2 == {
        "candidates": [
            {
                "content": {"role": "model", "parts": []},
                "index": 0,
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 3,
            "candidatesTokenCount": 4,
            "totalTokenCount": 7,
        },
    }

    # Usage-only trailing chunk
    c3 = pt.openai_chunk_to_gemini_chunk(
        {
            "choices": [],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
        }
    )
    assert c3 == {
        "candidates": [],
        "usageMetadata": {
            "promptTokenCount": 3,
            "candidatesTokenCount": 4,
            "totalTokenCount": 7,
        },
    }
