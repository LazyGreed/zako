"""Conversation normalization, tokenization, streaming text and tool-call codecs."""
from __future__ import annotations

import codecs
import json
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


STOP_TOKEN_IM_END = 248046      # <|im_end|>
STOP_TOKEN_EOS = 248044         # <|endoftext|>
TOK_TOOL_CALL_START = 248058    # <tool_call>
TOK_TOOL_CALL_END = 248059      # </tool_call>
TOK_THINK_START = 248068        # <think>
TOK_THINK_END = 248069          # </think>

def normalize_messages_for_qwen4(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize OpenAI messages so chat templates never trip on JSON-string tool args.

    Preserves list `content` blocks cleanly for multimodal messages while keeping
    text-only messages byte-for-byte identical.
    """
    out: List[Dict[str, Any]] = []
    for raw in messages:
        msg = dict(raw)
        content = msg.get("content")
        if content is None:
            msg["content"] = ""
        elif isinstance(content, list):
            msg["content"] = [dict(b) if isinstance(b, dict) else b for b in content]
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


def _build_tool_prop_schemas(tools: Optional[List[Dict[str, Any]]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Build mapping of function name -> {param_name: param_schema} from OpenAI tools list."""
    prop_schemas: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for t in (tools or []):
        fn = t.get("function") if isinstance(t, dict) and "function" in t else t
        if isinstance(fn, dict) and fn.get("name"):
            params = fn.get("parameters") or {}
            props = params.get("properties") if isinstance(params, dict) else {}
            prop_schemas[fn["name"]] = props if isinstance(props, dict) else {}
    return prop_schemas


def parse_qwen4_tool_call(body: str, tools: Optional[List[Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
    """Parse a single Qwen4 <tool_call>...</tool_call> inner body into an OpenAI function call dict."""
    text = body.strip()
    if not text:
        return None

    # Build schema lookup by function name -> property schemas
    prop_schemas = _build_tool_prop_schemas(tools)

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

_TYPED_NON_STRING_JSON_TYPES = frozenset(("integer", "number", "boolean", "array", "object"))
_PARAM_CLOSE_TAG = "</parameter>"
_PARAM_CLOSE_HOLD_BACK = (len(_PARAM_CLOSE_TAG) - 1) + 2  # max partial tag (11) + optional \r\n (2) = 13
_RE_FN_OPEN = re.compile(r"<function=([^>\s]+)>")
_RE_PARAM_OPEN = re.compile(r"<parameter=([^>\s]+)>")


def _strip_single_leading_eol(s: str) -> str:
    if s.startswith("\r\n"):
        return s[2:]
    if s.startswith("\n") or s.startswith("\r"):
        return s[1:]
    return s


def _strip_single_trailing_eol(s: str) -> str:
    if s.endswith("\r\n"):
        return s[:-2]
    if s.endswith("\n") or s.endswith("\r"):
        return s[:-1]
    return s


class StreamingToolCallParser:
    """Incremental parser for a single Qwen4 <tool_call>...</tool_call> block during SSE streaming.

    Streams OpenAI ``tool_calls`` deltas incrementally for XML
    ``<function=NAME><parameter=KEY>VAL</parameter>...</function>`` tool calls:
    - Emits the opening ``{`` + function name as soon as ``<function=NAME>`` closes.
    - Streams JSON-escaped character chunks for ``string`` (or untyped) parameters
      while holding back only the 13-char tail needed to avoid splitting
      ``</parameter>`` or stripping its optional surrounding newline.
    - Buffers schema-typed non-string parameters (``integer``, ``number``,
      ``boolean``, ``array``, ``object``) until ``</parameter>``, then coerces via
      ``coerce_param_value`` and emits their JSON value immediately.
    - Falls back cleanly to ``parse_qwen4_tool_call`` on ``finish()`` if the body
      uses raw JSON (``{...}``) or an unexpected non-XML format.
    """

    _STATE_HEADER = 0
    _STATE_IN_FUNCTION = 1
    _STATE_IN_PARAM_STREAMING = 2
    _STATE_IN_PARAM_BUFFERED = 3
    _STATE_DONE_FUNCTION = 4
    _STATE_RAW_JSON = 5

    def __init__(
        self,
        index: int,
        tools: Optional[List[Dict[str, Any]]] = None,
        call_id: Optional[str] = None,
    ) -> None:
        self.index = index
        self.tools = tools
        self.call_id = call_id or f"call_{uuid.uuid4().hex[:24]}"
        self._prop_schemas = _build_tool_prop_schemas(tools)
        self._state = self._STATE_HEADER
        self._buf = ""
        self.fn_name: Optional[str] = None
        self._fn_props: Dict[str, Dict[str, Any]] = {}
        self._param_count = 0
        self._param_name = ""
        self._param_schema: Optional[Dict[str, Any]] = None
        self._param_prefix = ""
        self._param_leading_pending = False
        self._emitted_args: List[str] = []

    def _make_arg_delta(self, arg_chunk: str) -> Dict[str, Any]:
        self._emitted_args.append(arg_chunk)
        return {
            "tool_calls": [{
                "index": self.index,
                "function": {"arguments": arg_chunk},
            }]
        }

    def feed(self, text: str) -> List[Dict[str, Any]]:
        if not text:
            return []
        self._buf += text
        deltas: List[Dict[str, Any]] = []

        while True:
            if self._state == self._STATE_HEADER:
                stripped = self._buf.lstrip()
                if not stripped:
                    break
                if stripped.startswith("{"):
                    self._state = self._STATE_RAW_JSON
                    break
                if stripped.startswith("<"):
                    m = _RE_FN_OPEN.match(stripped)
                    if m:
                        self.fn_name = m.group(1).strip()
                        self._fn_props = self._prop_schemas.get(self.fn_name, {})
                        self._buf = stripped[m.end():]
                        self._state = self._STATE_IN_FUNCTION
                        self._emitted_args.append("{")
                        deltas.append({
                            "tool_calls": [{
                                "index": self.index,
                                "id": self.call_id,
                                "type": "function",
                                "function": {"name": self.fn_name, "arguments": "{"},
                            }]
                        })
                        continue
                    # Still accumulating "<function=NAME>"?
                    if "<function=".startswith(stripped) or (
                        stripped.startswith("<function=") and ">" not in stripped
                    ):
                        break
                    # Some other tag/prefix -> fall back to parse_qwen4_tool_call on finish
                    self._state = self._STATE_RAW_JSON
                    break
                # Non-XML, non-whitespace prefix -> fall back to parse_qwen4_tool_call on finish
                self._state = self._STATE_RAW_JSON
                break

            if self._state == self._STATE_IN_FUNCTION:
                m_param = _RE_PARAM_OPEN.search(self._buf)
                fn_close_pos = self._buf.find("</function>")
                if fn_close_pos != -1 and (m_param is None or fn_close_pos < m_param.start()):
                    self._buf = self._buf[fn_close_pos + len("</function>"):]
                    self._state = self._STATE_DONE_FUNCTION
                    break
                if m_param is not None:
                    self._param_name = m_param.group(1).strip()
                    self._param_schema = self._fn_props.get(self._param_name)
                    ptype = (self._param_schema or {}).get("type")
                    self._buf = self._buf[m_param.end():]
                    prefix = ("," if self._param_count > 0 else "") + json.dumps(self._param_name, ensure_ascii=False) + ":"
                    self._param_count += 1
                    if ptype in _TYPED_NON_STRING_JSON_TYPES:
                        self._param_prefix = prefix
                        self._state = self._STATE_IN_PARAM_BUFFERED
                    else:
                        self._param_leading_pending = True
                        deltas.append(self._make_arg_delta(prefix + '"'))
                        self._state = self._STATE_IN_PARAM_STREAMING
                    continue
                break

            if self._state == self._STATE_IN_PARAM_STREAMING:
                if self._param_leading_pending:
                    if not self._buf or self._buf == "\r":
                        break
                    self._buf = _strip_single_leading_eol(self._buf)
                    self._param_leading_pending = False

                close_pos = self._buf.find(_PARAM_CLOSE_TAG)
                if close_pos != -1:
                    val_tail = _strip_single_trailing_eol(self._buf[:close_pos])
                    escaped = json.dumps(val_tail, ensure_ascii=False)[1:-1] if val_tail else ""
                    deltas.append(self._make_arg_delta(escaped + '"'))
                    self._buf = self._buf[close_pos + len(_PARAM_CLOSE_TAG):]
                    self._state = self._STATE_IN_FUNCTION
                    continue

                if len(self._buf) > _PARAM_CLOSE_HOLD_BACK:
                    safe_len = len(self._buf) - _PARAM_CLOSE_HOLD_BACK
                    chunk = self._buf[:safe_len]
                    self._buf = self._buf[safe_len:]
                    escaped = json.dumps(chunk, ensure_ascii=False)[1:-1]
                    if escaped:
                        deltas.append(self._make_arg_delta(escaped))
                break

            if self._state == self._STATE_IN_PARAM_BUFFERED:
                close_pos = self._buf.find(_PARAM_CLOSE_TAG)
                if close_pos != -1:
                    raw_val = _strip_single_trailing_eol(_strip_single_leading_eol(self._buf[:close_pos]))
                    coerced = coerce_param_value(raw_val, self._param_schema)
                    val_json = json.dumps(coerced, ensure_ascii=False)
                    deltas.append(self._make_arg_delta(self._param_prefix + val_json))
                    self._buf = self._buf[close_pos + len(_PARAM_CLOSE_TAG):]
                    self._state = self._STATE_IN_FUNCTION
                    continue
                break

            # _STATE_DONE_FUNCTION or _STATE_RAW_JSON: wait for finish()
            break

        return deltas

    def finish(self) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Finalize the tool call on </tool_call> (or EOF). Returns (final_deltas, parsed_call)."""
        deltas: List[Dict[str, Any]] = []
        if self._state in (self._STATE_HEADER, self._STATE_RAW_JSON):
            parsed = parse_qwen4_tool_call(self._buf, self.tools)
            if not parsed:
                return [], None
            deltas.append({
                "tool_calls": [{
                    "index": self.index,
                    "id": parsed["id"],
                    "type": "function",
                    "function": parsed["function"],
                }]
            })
            return deltas, parsed

        if self._state == self._STATE_IN_PARAM_STREAMING:
            rem = _strip_single_leading_eol(self._buf) if self._param_leading_pending else self._buf
            rem = _strip_single_trailing_eol(rem)
            escaped = json.dumps(rem, ensure_ascii=False)[1:-1] if rem else ""
            deltas.append(self._make_arg_delta(escaped + '"}'))
            self._buf = ""
            self._state = self._STATE_DONE_FUNCTION
        elif self._state == self._STATE_IN_PARAM_BUFFERED:
            raw_val = _strip_single_trailing_eol(_strip_single_leading_eol(self._buf))
            coerced = coerce_param_value(raw_val, self._param_schema)
            val_json = json.dumps(coerced, ensure_ascii=False)
            deltas.append(self._make_arg_delta(self._param_prefix + val_json + "}"))
            self._buf = ""
            self._state = self._STATE_DONE_FUNCTION
        else:
            deltas.append(self._make_arg_delta("}"))

        parsed = {
            "id": self.call_id,
            "type": "function",
            "function": {
                "name": self.fn_name or "",
                "arguments": "".join(self._emitted_args),
            },
        }
        return deltas, parsed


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

class _StopStringFilter:
    """Per-request streaming stop-sequence filter holding back at most (max_stop_len - 1) chars."""

    def __init__(self, stop_strings: List[str]):
        self.stops = [s for s in stop_strings if s]
        self.max_hold = max((len(s) for s in self.stops), default=0) - 1
        self.buf = ""
        self.triggered = False

    def push(self, piece: str) -> str:
        if self.triggered or not piece:
            return ""
        if not self.stops:
            return piece
        self.buf += piece
        cut_at: Optional[int] = None
        for ss in self.stops:
            pos = self.buf.find(ss)
            if pos != -1 and (cut_at is None or pos < cut_at):
                cut_at = pos
        if cut_at is not None:
            out = self.buf[:cut_at]
            self.buf = ""
            self.triggered = True
            return out
        if self.max_hold <= 0:
            out = self.buf
            self.buf = ""
            return out
        if len(self.buf) > self.max_hold:
            emit_len = len(self.buf) - self.max_hold
            out = self.buf[:emit_len]
            self.buf = self.buf[emit_len:]
            return out
        return ""

    def flush(self) -> str:
        if self.triggered or not self.buf:
            self.buf = ""
            return ""
        out = self.buf
        self.buf = ""
        return out

def _canonicalize_json_value(value: Any) -> Any:
    """Recursively sort dict keys (preserving list order) for deterministic prompt rendering."""
    if isinstance(value, dict):
        return {k: _canonicalize_json_value(value[k]) for k in sorted(value.keys(), key=str)}
    if isinstance(value, (list, tuple)):
        return [_canonicalize_json_value(item) for item in value]
    return value


def canonicalize_tools(tools: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Return a copy of OpenAI tool schemas with recursively sorted dict keys.

    Preserves the caller's tool list order while removing dict-key-order drift so
    both `| tojson` (Qwen4) and `| items` (Gemma4) chat templates render identical
    token prefixes across requests and maximize cross-request KV prefix-cache hits.
    """
    if not tools:
        return []
    return [_canonicalize_json_value(t) for t in tools]


def _deterministic_tojson(
    value: Any,
    indent: Optional[int] = None,
    sort_keys: bool = True,
) -> str:
    """Deterministic Jinja2 `tojson` filter (sorted keys by default for prefix-cache stability)."""
    return json.dumps(value, ensure_ascii=False, sort_keys=sort_keys, indent=indent)


class LightweightQwen4Tokenizer:
    """Zero-transformers fallback using only `tokenizers` + `jinja2`."""

    def __init__(self, tok_dir: Path):
        from tokenizers import Tokenizer
        import jinja2

        self._tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
        self._bos_token = ""
        self._eos_token = ""
        tc_path = tok_dir / "tokenizer_config.json"
        if tc_path.is_file():
            try:
                tc = json.loads(tc_path.read_text(encoding="utf-8"))
                raw_bos = tc.get("bos_token")
                raw_eos = tc.get("eos_token")
                if isinstance(raw_bos, dict):
                    raw_bos = raw_bos.get("content")
                if isinstance(raw_eos, dict):
                    raw_eos = raw_eos.get("content")
                if isinstance(raw_bos, str):
                    self._bos_token = raw_bos
                if isinstance(raw_eos, str):
                    self._eos_token = raw_eos
            except Exception:
                pass
        tpl_text = (tok_dir / "chat_template.jinja").read_text(encoding="utf-8")
        # Strip HF training-only {% generation %} markers for inference rendering
        tpl_text = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", tpl_text)
        env = jinja2.Environment(
            trim_blocks=False,
            lstrip_blocks=False,
            keep_trailing_newline=True,
        )
        env.filters["tojson"] = _deterministic_tojson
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
        preserve_thinking: Optional[bool] = None,
        **_extra: Any,
    ) -> Any:
        tpl_vars: Dict[str, Any] = {
            "messages": messages,
            "tools": canonicalize_tools(tools),
            "add_generation_prompt": add_generation_prompt,
            "enable_thinking": enable_thinking,
            "reasoning_effort": reasoning_effort,
            "preserve_thinking": preserve_thinking,
            "bos_token": self._bos_token,
            "eos_token": self._eos_token,
        }
        tpl_vars.update(_extra)
        rendered = self._tpl.render(**tpl_vars)
        if not tokenize:
            return rendered
        return self._tok.encode(rendered, add_special_tokens=False).ids


class PurePythonQwen4Tokenizer:
    """Zero-dependency pure-Python ByteLevel BPE + Jinja2 fallback when neither `tokenizers` nor `transformers` is installed."""

    def __init__(self, tok_dir: Path):
        import jinja2

        data = json.loads((tok_dir / "tokenizer.json").read_text(encoding="utf-8"))
        self._bos_token = ""
        self._eos_token = "<|im_end|>"
        tc_path = tok_dir / "tokenizer_config.json"
        if tc_path.is_file():
            try:
                tc = json.loads(tc_path.read_text(encoding="utf-8"))
                raw_bos = tc.get("bos_token")
                raw_eos = tc.get("eos_token")
                if isinstance(raw_bos, dict):
                    raw_bos = raw_bos.get("content")
                if isinstance(raw_eos, dict):
                    raw_eos = raw_eos.get("content")
                if isinstance(raw_bos, str):
                    self._bos_token = raw_bos
                if isinstance(raw_eos, str):
                    self._eos_token = raw_eos
            except Exception:
                pass
        self.vocab: Dict[str, int] = dict(data["model"]["vocab"])
        self.added: Dict[str, int] = {}
        for at in data.get("added_tokens", []):
            self.vocab[at["content"]] = int(at["id"])
            self.added[at["content"]] = int(at["id"])
        self.id_to_tok: Dict[int, str] = {v: k for k, v in self.vocab.items()}
        self.merges: Dict[Tuple[str, str], int] = {}
        for rank, m in enumerate(data["model"]["merges"]):
            if isinstance(m, str):
                a, b = m.split(" ", 1)
            else:
                a, b = m[0], m[1]
            self.merges[(a, b)] = rank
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
        self._b2u: Dict[int, str] = {b: chr(c) for b, c in zip(bs, cs)}
        self._u2b: Dict[str, int] = {v: k for k, v in self._b2u.items()}
        self._bpe_cache: Dict[str, List[str]] = {}
        specials = sorted(self.added.keys(), key=len, reverse=True)
        self._spec_re = re.compile("(" + "|".join(re.escape(s) for s in specials) + ")") if specials else None
        self._pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+""")

        tpl_text = (tok_dir / "chat_template.jinja").read_text(encoding="utf-8")
        tpl_text = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", tpl_text)
        env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False, keep_trailing_newline=True)
        env.filters["tojson"] = _deterministic_tojson
        env.filters["items"] = lambda d: d.items()
        def _raise(msg: str):
            raise ValueError(msg)
        env.globals["raise_exception"] = _raise
        self._tpl = env.from_string(tpl_text)

    def _bpe(self, token: str) -> List[str]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = list(token)
        while len(word) > 1:
            best_pair = None
            best_rank = 10**18
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self.merges.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            new_word: List[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
        self._bpe_cache[token] = word
        return word

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        return int(self.vocab.get(tok_str, -1))

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids: List[int] = []
        parts = self._spec_re.split(text) if self._spec_re else [text]
        for part in parts:
            if not part:
                continue
            if part in self.added:
                ids.append(self.added[part])
                continue
            for m in self._pat.findall(part):
                enc = "".join(self._b2u[b] for b in m.encode("utf-8"))
                for piece in self._bpe(enc):
                    tid = self.vocab.get(piece)
                    if tid is not None:
                        ids.append(tid)
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        out_parts: List[str] = []
        byte_buf = bytearray()
        for tid in ids:
            tok = self.id_to_tok.get(int(tid))
            if tok is None:
                continue
            if tok in self.added:
                if byte_buf:
                    out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                if not skip_special_tokens:
                    out_parts.append(tok)
                continue
            for ch in tok:
                b = self._u2b.get(ch)
                if b is not None:
                    byte_buf.append(b)
                else:
                    if byte_buf:
                        out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                        byte_buf.clear()
                    out_parts.append(ch)
        if byte_buf:
            out_parts.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(out_parts)

    def apply_chat_template(
        self,
        messages: List[Dict[str, Any]],
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        tools: Optional[List[Dict[str, Any]]] = None,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        preserve_thinking: Optional[bool] = None,
        **kwargs: Any,
    ) -> Any:
        tpl_vars: Dict[str, Any] = {
            "messages": messages,
            "add_generation_prompt": add_generation_prompt,
            "tools": canonicalize_tools(tools),
            "enable_thinking": enable_thinking,
            "reasoning_effort": reasoning_effort,
            "preserve_thinking": preserve_thinking,
            "bos_token": self._bos_token,
            "eos_token": self._eos_token,
        }
        tpl_vars.update(kwargs)
        rendered = self._tpl.render(**tpl_vars)
        if not tokenize:
            return rendered
        return self.encode(rendered, add_special_tokens=False)


def load_qwen4_tokenizer(tok_dir: Path) -> Any:
    # Prefer LightweightQwen4Tokenizer (~135 MiB RSS vs ~930 MiB for transformers+torch)
    # so host RAM stays strictly < 10 GiB while maximizing engine DDR5 expert residency.
    if (tok_dir / "tokenizer.json").exists():
        try:
            return LightweightQwen4Tokenizer(tok_dir)
        except Exception:
            pass
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)
    except Exception:
        if (tok_dir / "tokenizer.json").exists():
            return PurePythonQwen4Tokenizer(tok_dir)
        raise
