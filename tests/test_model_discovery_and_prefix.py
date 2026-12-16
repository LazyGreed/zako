"""Unit tests for backend drift scope (model_discovery) and cross-request prefix-cache determinism."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

TOOLS_DIR = Path(__file__).resolve().parent.parent / "engines" / "zako" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from zako_serving.conversation import (
    LightweightQwen4Tokenizer,
    PurePythonQwen4Tokenizer,
    _deterministic_tojson,
    canonicalize_tools,
    normalize_messages_for_qwen4,
)
from zako_serving.model_discovery import (
    POLICY_DRIFT_FIELDS,
    WORKER_OWNED_DRIFT_FIELDS,
    compute_model_drift,
    reconcile_model_catalog,
)
from zako_serving.native import _engine_subprocess_env


# ---------------------------------------------------------------------------
# Backend Drift Scope (model_discovery.py)
# ---------------------------------------------------------------------------


def test_worker_owned_drift_fields_are_informational_and_non_policy() -> None:
    assert WORKER_OWNED_DRIFT_FIELDS == frozenset({"max_concurrent", "kv"})
    assert POLICY_DRIFT_FIELDS == frozenset({"catalog", "availability", "max_seq", "max_output"})

    planned = {
        "enabled": True,
        "max_seq": 131072,
        "max_output": 8192,
        "max_concurrent": 4,
        "kv": "fp8",
    }
    observed = {
        "available": True,
        "max_seq": 131072,
        "max_output": 8192,
        "max_concurrent": 1,
        "kv": "q4_0",
    }

    # Default mode preserves backward-compatible `diffs`/`fields`, while tagging
    # worker-owned fields as info/worker and reporting zero policy drift.
    drift = compute_model_drift(planned, observed)
    assert drift["has_drift"] is True
    assert set(drift["fields"]) == {"max_concurrent", "kv"}
    assert drift["has_policy_drift"] is False
    assert drift["policy_status"] == "in_sync"
    assert drift["policy_count"] == 0
    assert drift["policy_fields"] == []
    assert drift["policy_diffs"] == []
    assert len(drift["worker_diffs"]) == 2
    for d in drift["worker_diffs"]:
        assert d["scope"] == "worker"
        assert d["severity"] == "info"

    # Strict policy mode excludes worker-owned fields from drift completely.
    policy_only = compute_model_drift(planned, observed, include_worker_fields=False)
    assert policy_only["has_drift"] is False
    assert policy_only["status"] == "in_sync"
    assert policy_only["fields"] == []
    assert policy_only["diffs"] == []
    assert policy_only["has_policy_drift"] is False
    assert len(policy_only["worker_diffs"]) == 2


def test_reconcile_model_catalog_separates_policy_and_worker_drift() -> None:
    planned_configs = [
        {
            "model_id": "worker-only-diff",
            "max_ctx": 65536,
            "max_tokens": 4096,
            "max_slots": 4,
            "kv_mode": "fp8",
            "enabled": True,
        },
        {
            "model_id": "policy-and-worker-diff",
            "max_ctx": 131072,
            "max_tokens": 8192,
            "max_slots": 2,
            "kv_mode": "fp8",
            "enabled": True,
        },
    ]
    observed_by_model = {
        "worker-only-diff": {
            "model_id": "worker-only-diff",
            "available": True,
            "max_seq": 65536,
            "max_output": 4096,
            "max_concurrent": 1,
            "kv": "fp16",
        },
        "policy-and-worker-diff": {
            "model_id": "policy-and-worker-diff",
            "available": True,
            "max_seq": 65536,
            "max_output": 4096,
            "max_concurrent": 1,
            "kv": "q4_0",
        },
    }

    reconciled = reconcile_model_catalog(planned_configs, observed_by_model)
    summary = reconciled["config_drift"]
    assert summary["has_drift"] is True
    assert summary["has_policy_drift"] is True
    assert set(summary["drifted_models"]) == {"worker-only-diff", "policy-and-worker-diff"}
    assert summary["policy_drifted_models"] == ["policy-and-worker-diff"]
    assert summary["policy_drifted_count"] == 1

    by_id = {m["model_id"]: m for m in reconciled["models"]}
    pw = by_id["policy-and-worker-diff"]["drift"]
    assert set(pw["policy_fields"]) == {"max_seq", "max_output"}
    assert all(d["scope"] == "policy" and d["severity"] == "warning" for d in pw["policy_diffs"])
    assert {d["field"] for d in pw["worker_diffs"]} == {"max_concurrent", "kv"}
    assert all(d["scope"] == "worker" and d["severity"] == "info" for d in pw["worker_diffs"])

    # Strict policy mode omits worker-only models from drifted_models entirely.
    strict = reconcile_model_catalog(
        planned_configs, observed_by_model, include_worker_fields=False
    )
    assert strict["config_drift"]["drifted_models"] == ["policy-and-worker-diff"]
    assert strict["config_drift"]["policy_drifted_models"] == ["policy-and-worker-diff"]
    strict_by_id = {m["model_id"]: m for m in strict["models"]}
    assert strict_by_id["worker-only-diff"]["drift"]["has_drift"] is False
    assert strict_by_id["worker-only-diff"]["drift"]["status"] == "in_sync"


# ---------------------------------------------------------------------------
# Cross-Request Prefix Cache Determinism (conversation.py & native.py)
# ---------------------------------------------------------------------------


def _write_minimal_tokenizer_dir(tmp_path: Path, template_text: str) -> Path:
    """Create a minimal ByteLevel BPE tokenizer + chat_template.jinja directory."""
    vocab: dict[str, int] = {}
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
    for idx, c in enumerate(cs):
        vocab[chr(c)] = idx

    added_tokens = [
        {
            "id": 256,
            "content": "<|im_start|>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
        {
            "id": 257,
            "content": "<|im_end|>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
        {
            "id": 258,
            "content": "<think>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
        {
            "id": 259,
            "content": "</think>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
    ]
    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": [],
        },
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "", "eos_token": "<|im_end|>"}),
        encoding="utf-8",
    )
    (tmp_path / "chat_template.jinja").write_text(template_text, encoding="utf-8")
    return tmp_path


_QWEN4_MINI_TEMPLATE = """\
{{- '<|im_start|>system\\nReasoning effort is set to ' ~ (reasoning_effort or 'off') ~ '.' -}}
{%- if tools -%}
{{- '\\n<tools>\\n' -}}
{%- for tool in tools -%}
{{- tool | tojson ~ '\\n' -}}
{%- endfor -%}
{{- '</tools>' -}}
{%- endif -%}
{{- '<|im_end|>\\n' -}}
{%- for message in messages -%}
{{- '<|im_start|>' ~ message['role'] ~ '\\n' ~ (message.get('content') or '') -}}
{%- if message.get('tool_calls') -%}
{%- for tc in message['tool_calls'] -%}
{{- '<tool_call><function=' ~ tc['function']['name'] ~ '>' -}}
{%- for k, v in tc['function']['arguments'] | items -%}
{{- '<parameter=' ~ k ~ '>' ~ (v if v is string else v | tojson) ~ '</parameter>' -}}
{%- endfor -%}
{{- '</function></tool_call>' -}}
{%- endfor -%}
{%- endif -%}
{{- '<|im_end|>\\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\\n<think>' -}}
{%- if enable_thinking is sameas false -%}
{{- '</think>' -}}
{%- endif -%}
{%- endif -%}"""

_ITEMS_ITER_TEMPLATE = """\
{%- for tool in tools -%}
{{- 'TOOL:' ~ tool['function']['name'] ~ '(' -}}
{%- for pname, pspec in tool['function']['parameters']['properties'] | items -%}
{{- pname ~ ':' ~ pspec['type'] ~ ',' -}}
{%- endfor -%}
{{- ')\\n' -}}
{%- endfor -%}
{%- for message in messages -%}
{{- message['role'] ~ ':' ~ (message.get('content') or '') ~ '\\n' -}}
{%- endfor -%}"""


def test_canonicalize_tools_and_deterministic_tojson() -> None:
    tools_a = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "required": ["path", "offset"],
                    "properties": {
                        "limit": {"description": "Max lines", "type": "integer"},
                        "path": {"type": "string", "description": "File path"},
                    },
                },
            },
        },
        {
            "function": {
                "parameters": {
                    "properties": {
                        "cmd": {"type": "string"},
                    },
                    "type": "object",
                },
                "name": "bash",
            },
            "type": "function",
        },
    ]
    tools_b = [
        {
            "function": {
                "parameters": {
                    "properties": {
                        "path": {"description": "File path", "type": "string"},
                        "limit": {"type": "integer", "description": "Max lines"},
                    },
                    "required": ["path", "offset"],
                    "type": "object",
                },
                "description": "Read a file",
                "name": "read_file",
            },
            "type": "function",
        },
        {
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cmd": {"type": "string"},
                    },
                },
            },
        },
    ]

    ca = canonicalize_tools(tools_a)
    cb = canonicalize_tools(tools_b)
    # Tool list order and required array order are preserved, dict key order is identical.
    assert [t["function"]["name"] for t in ca] == ["read_file", "bash"]
    assert ca[0]["function"]["parameters"]["required"] == ["path", "offset"]
    assert json.dumps(ca) == json.dumps(cb)
    # Caller input is not mutated.
    assert list(tools_a[0]["function"]["parameters"]["properties"].keys()) == ["limit", "path"]
    # _deterministic_tojson sorts keys by default and supports Jinja2 kwargs.
    assert _deterministic_tojson({"b": 1, "a": 2}) == '{"a": 2, "b": 1}'
    assert _deterministic_tojson({"b": 1, "a": 2}, indent=2) == '{\n  "a": 2,\n  "b": 1\n}'


@pytest.mark.parametrize("tok_cls", [LightweightQwen4Tokenizer, PurePythonQwen4Tokenizer])
def test_chat_template_deterministic_across_tool_key_permutations(
    tmp_path: Path, tok_cls: type[Any]
) -> None:
    tok_dir = _write_minimal_tokenizer_dir(tmp_path, _QWEN4_MINI_TEMPLATE)
    tok = tok_cls(tok_dir)

    tools_1 = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Query text"},
                        "top_k": {"description": "Result count", "type": "integer"},
                    },
                },
            },
        }
    ]
    tools_2 = [
        {
            "function": {
                "parameters": {
                    "properties": {
                        "top_k": {"type": "integer", "description": "Result count"},
                        "query": {"description": "Query text", "type": "string"},
                    },
                    "type": "object",
                },
                "name": "search",
            },
            "type": "function",
        }
    ]
    msgs = [
        {"role": "system", "content": "You are a coding assistant."},
        {"role": "user", "content": "Find model_discovery.py"},
    ]

    text_1 = tok.apply_chat_template(msgs, tools=tools_1, tokenize=False, reasoning_effort="high")
    text_2 = tok.apply_chat_template(msgs, tools=tools_2, tokenize=False, reasoning_effort="high")
    assert text_1 == text_2

    ids_1 = tok.apply_chat_template(msgs, tools=tools_1, tokenize=True, reasoning_effort="high")
    ids_2 = tok.apply_chat_template(msgs, tools=tools_2, tokenize=True, reasoning_effort="high")
    assert ids_1 == ids_2

    # Multi-turn agentic loop: Turn 1 prompt (minus trailing generation prompt)
    # must remain an exact token prefix of Turn 2 prompt even when tool schemas
    # have permuted dict keys and nested dict tool arguments have permuted keys.
    turn1_no_gen = tok.apply_chat_template(
        msgs, tools=tools_1, add_generation_prompt=False, tokenize=True, reasoning_effort="high"
    )
    turn2_msgs_a = normalize_messages_for_qwen4(
        msgs
        + [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "search",
                            "arguments": json.dumps({"filter": {"z": 1, "a": 2}}),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "model_discovery.py"},
        ]
    )
    turn2_msgs_b = normalize_messages_for_qwen4(
        msgs
        + [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "search",
                            "arguments": json.dumps({"filter": {"a": 2, "z": 1}}),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "model_discovery.py"},
        ]
    )
    turn2_ids_a = tok.apply_chat_template(
        turn2_msgs_a, tools=tools_1, tokenize=True, reasoning_effort="high"
    )
    turn2_ids_b = tok.apply_chat_template(
        turn2_msgs_b, tools=tools_2, tokenize=True, reasoning_effort="high"
    )
    assert turn2_ids_a == turn2_ids_b
    assert turn2_ids_a[: len(turn1_no_gen)] == turn1_no_gen


@pytest.mark.parametrize("tok_cls", [LightweightQwen4Tokenizer, PurePythonQwen4Tokenizer])
def test_items_iter_template_deterministic_across_tool_property_order(
    tmp_path: Path, tok_cls: type[Any]
) -> None:
    """Templates iterating `properties | items` (e.g. Gemma 4) also get deterministic prefixes."""
    tok_dir = _write_minimal_tokenizer_dir(tmp_path, _ITEMS_ITER_TEMPLATE)
    tok = tok_cls(tok_dir)

    tools_a = [
        {
            "type": "function",
            "function": {
                "name": "edit",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "zeta": {"type": "string"},
                        "alpha": {"type": "integer"},
                    },
                },
            },
        }
    ]
    tools_b = [
        {
            "type": "function",
            "function": {
                "name": "edit",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "alpha": {"type": "integer"},
                        "zeta": {"type": "string"},
                    },
                },
            },
        }
    ]
    msgs = [{"role": "user", "content": "hi"}]
    out_a = tok.apply_chat_template(msgs, tools=tools_a, tokenize=False)
    out_b = tok.apply_chat_template(msgs, tools=tools_b, tokenize=False)
    assert out_a == out_b
    assert "alpha:integer,zeta:string," in out_a


def test_engine_subprocess_env_enables_prefix_cache_by_default() -> None:
    env = _engine_subprocess_env(base_env={})
    assert env["ZAKO_PREFIX_CACHE"] == "1"
    assert env["ZAKO_GEMMA4_PREFIX_CACHE"] == "1"

    env_disabled = _engine_subprocess_env(
        base_env={"ZAKO_PREFIX_CACHE": "0", "ZAKO_GEMMA4_PREFIX_CACHE": "0"}
    )
    assert env_disabled["ZAKO_PREFIX_CACHE"] == "0"
    assert env_disabled["ZAKO_GEMMA4_PREFIX_CACHE"] == "0"
