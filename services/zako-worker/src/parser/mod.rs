//! Incremental streaming parser for reasoning blocks (`<think>...</think>`,
//! `<|thought|>...<|thought|>`, `<|channel>thought\n...<channel|>`) and OpenAI `tool_calls`.

use serde_json::{json, Value};

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const GEMMA_THOUGHT_TAG: &str = "<|thought|>";
const GEMMA_CHANNEL_OPEN: &str = "<|channel>thought\n";
const GEMMA_CHANNEL_OPEN_SHORT: &str = "<|channel>thought";
const GEMMA_CHANNEL_CLOSE: &str = "<channel|>";
const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";

const SPECIAL_STOP_TOKENS: &[&str] = &[
    "<|im_end|>",
    "<|endoftext|>",
    "<turn|>",
    "<end_of_turn>",
    "<eos>",
    "<|eot_id|>",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserMode {
    Normal,
    InThinkXml,
    InGemmaThought,
    InGemmaChannel,
    InToolCall,
}

/// Output emitted by a single incremental `push()` or `finish()` step.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ParsedDelta {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<Value>,
}

impl ParsedDelta {
    pub fn is_empty(&self) -> bool {
        self.reasoning.is_empty() && self.content.is_empty() && self.tool_calls.is_empty()
    }
}

/// Streaming state machine that separates reasoning, visible content, and tool calls
/// across arbitrary token chunk boundaries without leaking partial tag prefixes.
pub struct ReasoningToolParser {
    mode: ParserMode,
    buf: String,
    tool_buf: String,
    tool_call_seq: u32,
    extract_fenced_json_tools: bool,
}

impl ReasoningToolParser {
    pub fn new(starts_in_think: bool, extract_fenced_json_tools: bool) -> Self {
        Self {
            mode: if starts_in_think {
                ParserMode::InThinkXml
            } else {
                ParserMode::Normal
            },
            buf: String::new(),
            tool_buf: String::new(),
            tool_call_seq: 0,
            extract_fenced_json_tools,
        }
    }

    pub fn push(&mut self, piece: &str) -> ParsedDelta {
        let mut out = ParsedDelta::default();
        if piece.is_empty() {
            return out;
        }
        self.buf.push_str(piece);
        self.drain(false, &mut out);
        out
    }

    pub fn finish(&mut self) -> ParsedDelta {
        let mut out = ParsedDelta::default();
        self.drain(true, &mut out);
        if self.mode == ParserMode::InToolCall && !self.tool_buf.trim().is_empty() {
            let body = std::mem::take(&mut self.tool_buf);
            if let Some(tc) = self.parse_tool_call_body(&body) {
                out.tool_calls.push(tc);
            } else {
                out.content.push_str(&body);
            }
            self.mode = ParserMode::Normal;
        }
        if self.extract_fenced_json_tools && !out.content.is_empty() {
            let (cleaned, extracted) = self.extract_json_tool_calls_from_text(&out.content);
            if !extracted.is_empty() {
                out.content = cleaned;
                out.tool_calls.extend(extracted);
            }
        }
        out
    }

    /// Convenience helper for non-streaming full completion text.
    pub fn parse_complete(
        text: &str,
        starts_in_think: bool,
        extract_fenced_json_tools: bool,
    ) -> ParsedDelta {
        let mut p = Self::new(starts_in_think, extract_fenced_json_tools);
        let mut out = p.push(text);
        let tail = p.finish();
        out.reasoning.push_str(&tail.reasoning);
        out.content.push_str(&tail.content);
        out.tool_calls.extend(tail.tool_calls);

        if extract_fenced_json_tools && !out.content.is_empty() {
            let (cleaned, extracted) = p.extract_json_tool_calls_from_text(&out.content);
            if !extracted.is_empty() {
                out.content = cleaned;
                out.tool_calls.extend(extracted);
            }
        }
        out
    }

    fn drain(&mut self, flush_all: bool, out: &mut ParsedDelta) {
        loop {
            if self.buf.is_empty() {
                break;
            }
            match self.mode {
                ParserMode::Normal => {
                    // Find earliest tag among open tags and stop tokens.
                    let tags: &[&str] = &[
                        THINK_OPEN,
                        GEMMA_THOUGHT_TAG,
                        GEMMA_CHANNEL_OPEN,
                        GEMMA_CHANNEL_OPEN_SHORT,
                        TOOL_CALL_OPEN,
                        "<|im_end|>",
                        "<|endoftext|>",
                        "<turn|>",
                        "<end_of_turn>",
                        "<eos>",
                        "<|eot_id|>",
                    ];
                    if let Some((pos, tag)) = find_earliest_tag(&self.buf, tags) {
                        // Prefer the longer GEMMA_CHANNEL_OPEN if it matches at same pos
                        let matched_tag = if tag == GEMMA_CHANNEL_OPEN_SHORT
                            && self.buf[pos..].starts_with(GEMMA_CHANNEL_OPEN)
                        {
                            GEMMA_CHANNEL_OPEN
                        } else if tag == GEMMA_CHANNEL_OPEN_SHORT
                            && !flush_all
                            && self.buf[pos..].len() == GEMMA_CHANNEL_OPEN_SHORT.len()
                        {
                            // Wait one more chunk to see if '\n' follows `<|channel>thought`
                            if pos > 0 {
                                out.content.push_str(&self.buf[..pos]);
                                self.buf.drain(..pos);
                            }
                            break;
                        } else {
                            tag
                        };

                        if pos > 0 {
                            out.content.push_str(&self.buf[..pos]);
                        }
                        self.buf.drain(..pos + matched_tag.len());
                        match matched_tag {
                            THINK_OPEN => self.mode = ParserMode::InThinkXml,
                            GEMMA_THOUGHT_TAG => self.mode = ParserMode::InGemmaThought,
                            GEMMA_CHANNEL_OPEN | GEMMA_CHANNEL_OPEN_SHORT => {
                                self.mode = ParserMode::InGemmaChannel
                            }
                            TOOL_CALL_OPEN => {
                                self.tool_buf.clear();
                                self.mode = ParserMode::InToolCall;
                            }
                            _ => {
                                // Stop special token stripped silently
                            }
                        }
                        continue;
                    }

                    if flush_all {
                        out.content.push_str(&self.buf);
                        self.buf.clear();
                        break;
                    }

                    let keep = longest_partial_suffix(&self.buf, tags);
                    let emit_len = self.buf.len().saturating_sub(keep);
                    if emit_len > 0 {
                        out.content.push_str(&self.buf[..emit_len]);
                        self.buf.drain(..emit_len);
                    }
                    break;
                }
                ParserMode::InThinkXml => {
                    let close_tags = &[THINK_CLOSE, "<|im_end|>", "<turn|>", "<eos>"];
                    if let Some((pos, tag)) = find_earliest_tag(&self.buf, close_tags) {
                        if pos > 0 {
                            out.reasoning.push_str(&self.buf[..pos]);
                        }
                        self.buf.drain(..pos + tag.len());
                        self.mode = ParserMode::Normal;
                        continue;
                    }
                    if flush_all {
                        out.reasoning.push_str(&self.buf);
                        self.buf.clear();
                        break;
                    }
                    let keep = longest_partial_suffix(&self.buf, close_tags);
                    let emit_len = self.buf.len().saturating_sub(keep);
                    if emit_len > 0 {
                        out.reasoning.push_str(&self.buf[..emit_len]);
                        self.buf.drain(..emit_len);
                    }
                    break;
                }
                ParserMode::InGemmaThought => {
                    let close_tags = &[GEMMA_THOUGHT_TAG, "<turn|>", "<eos>"];
                    if let Some((pos, tag)) = find_earliest_tag(&self.buf, close_tags) {
                        if pos > 0 {
                            out.reasoning.push_str(&self.buf[..pos]);
                        }
                        self.buf.drain(..pos + tag.len());
                        self.mode = ParserMode::Normal;
                        continue;
                    }
                    if flush_all {
                        out.reasoning.push_str(&self.buf);
                        self.buf.clear();
                        break;
                    }
                    let keep = longest_partial_suffix(&self.buf, close_tags);
                    let emit_len = self.buf.len().saturating_sub(keep);
                    if emit_len > 0 {
                        out.reasoning.push_str(&self.buf[..emit_len]);
                        self.buf.drain(..emit_len);
                    }
                    break;
                }
                ParserMode::InGemmaChannel => {
                    let close_tags = &[GEMMA_CHANNEL_CLOSE, "<turn|>", "<eos>"];
                    if let Some((pos, tag)) = find_earliest_tag(&self.buf, close_tags) {
                        if pos > 0 {
                            out.reasoning.push_str(&self.buf[..pos]);
                        }
                        self.buf.drain(..pos + tag.len());
                        self.mode = ParserMode::Normal;
                        continue;
                    }
                    if flush_all {
                        out.reasoning.push_str(&self.buf);
                        self.buf.clear();
                        break;
                    }
                    let keep = longest_partial_suffix(&self.buf, close_tags);
                    let emit_len = self.buf.len().saturating_sub(keep);
                    if emit_len > 0 {
                        out.reasoning.push_str(&self.buf[..emit_len]);
                        self.buf.drain(..emit_len);
                    }
                    break;
                }
                ParserMode::InToolCall => {
                    let close_tags = &[TOOL_CALL_CLOSE];
                    if let Some((pos, tag)) = find_earliest_tag(&self.buf, close_tags) {
                        if pos > 0 {
                            self.tool_buf.push_str(&self.buf[..pos]);
                        }
                        self.buf.drain(..pos + tag.len());
                        let body = std::mem::take(&mut self.tool_buf);
                        if let Some(tc) = self.parse_tool_call_body(&body) {
                            out.tool_calls.push(tc);
                        } else {
                            out.content.push_str(TOOL_CALL_OPEN);
                            out.content.push_str(&body);
                            out.content.push_str(TOOL_CALL_CLOSE);
                        }
                        self.mode = ParserMode::Normal;
                        continue;
                    }
                    if flush_all {
                        self.tool_buf.push_str(&self.buf);
                        self.buf.clear();
                        break;
                    }
                    let keep = longest_partial_suffix(&self.buf, close_tags);
                    let emit_len = self.buf.len().saturating_sub(keep);
                    if emit_len > 0 {
                        self.tool_buf.push_str(&self.buf[..emit_len]);
                        self.buf.drain(..emit_len);
                    }
                    break;
                }
            }
        }
    }

    fn next_tool_call_value(&mut self, name: String, arguments: String) -> Value {
        let idx = self.tool_call_seq;
        self.tool_call_seq += 1;
        json!({
            "index": idx,
            "id": format!("call_{}", idx + 1),
            "type": "function",
            "function": {
                "name": name,
                "arguments": arguments,
            }
        })
    }

    /// Parse inner `<tool_call>...</tool_call>` body as either JSON (`{"name": ..., "arguments": ...}`)
    /// or Qwen4 XML (`<function=name><parameter=k>v</parameter></function>`).
    fn parse_tool_call_body(&mut self, raw: &str) -> Option<Value> {
        let body = strip_special_tokens(raw).trim().to_string();
        if body.is_empty() {
            return None;
        }
        // 1. JSON format
        if let Ok(val) = serde_json::from_str::<Value>(&body) {
            if let Some((name, args)) = extract_name_and_args(&val) {
                return Some(self.next_tool_call_value(name, args));
            }
        }
        // 2. Qwen4 XML format: <function=foo><parameter=bar>val</parameter></function>
        if let Some(start) = body.find("<function=") {
            let rest = &body[start + "<function=".len()..];
            let gt = rest.find('>')?;
            let fn_name = rest[..gt].trim().to_string();
            if fn_name.is_empty() {
                return None;
            }
            let after_fn = &rest[gt + 1..];
            let inner = after_fn
                .split("</function>")
                .next()
                .unwrap_or(after_fn);
            let mut map = serde_json::Map::new();
            let mut cursor = inner;
            while let Some(p_start) = cursor.find("<parameter=") {
                let p_rest = &cursor[p_start + "<parameter=".len()..];
                let Some(p_gt) = p_rest.find('>') else {
                    break;
                };
                let p_name = p_rest[..p_gt].trim().to_string();
                let val_start = &p_rest[p_gt + 1..];
                let (raw_val, next_cursor) = if let Some(p_end) = val_start.find("</parameter>") {
                    (&val_start[..p_end], &val_start[p_end + "</parameter>".len()..])
                } else {
                    (val_start, "")
                };
                let trimmed = raw_val.trim();
                let parsed_val = serde_json::from_str::<Value>(trimmed)
                    .unwrap_or_else(|_| Value::String(trimmed.to_string()));
                map.insert(p_name, parsed_val);
                cursor = next_cursor;
            }
            let args_json = serde_json::to_string(&Value::Object(map)).unwrap_or_else(|_| "{}".into());
            return Some(self.next_tool_call_value(fn_name, args_json));
        }
        None
    }

    /// Extract fenced ```json {"name": ..., "arguments": ...} ``` or standalone JSON tool calls.
    fn extract_json_tool_calls_from_text(&mut self, text: &str) -> (String, Vec<Value>) {
        let mut calls = Vec::new();
        let trimmed = text.trim();

        // Direct standalone JSON object or array
        if (trimmed.starts_with('{') && trimmed.ends_with('}'))
            || (trimmed.starts_with('[') && trimmed.ends_with(']'))
        {
            if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
                if let Some(arr) = val.as_array() {
                    let mut all_valid = !arr.is_empty();
                    let mut parsed = Vec::new();
                    for item in arr {
                        if let Some((n, a)) = extract_name_and_args(item) {
                            parsed.push((n, a));
                        } else {
                            all_valid = false;
                            break;
                        }
                    }
                    if all_valid {
                        for (n, a) in parsed {
                            calls.push(self.next_tool_call_value(n, a));
                        }
                        return (String::new(), calls);
                    }
                } else if let Some((n, a)) = extract_name_and_args(&val) {
                    calls.push(self.next_tool_call_value(n, a));
                    return (String::new(), calls);
                }
            }
        }

        // Fenced ```json ... ``` blocks
        let mut cleaned = String::new();
        let mut rest = text;
        while let Some(fence_start) = rest.find("```") {
            let after_ticks = &rest[fence_start + 3..];
            let Some(nl) = after_ticks.find('\n') else {
                break;
            };
            let lang = after_ticks[..nl].trim().to_ascii_lowercase();
            let body_start = &after_ticks[nl + 1..];
            let Some(fence_end) = body_start.find("```") else {
                break;
            };
            let block_body = body_start[..fence_end].trim();
            let mut matched = false;
            if lang.is_empty() || lang == "json" || lang == "tool_call" {
                if let Ok(val) = serde_json::from_str::<Value>(block_body) {
                    if let Some((n, a)) = extract_name_and_args(&val) {
                        cleaned.push_str(&rest[..fence_start]);
                        calls.push(self.next_tool_call_value(n, a));
                        rest = &body_start[fence_end + 3..];
                        matched = true;
                    }
                }
            }
            if !matched {
                let advance = fence_start + 3 + nl + 1 + fence_end + 3;
                cleaned.push_str(&rest[..advance]);
                rest = &rest[advance..];
            }
        }
        cleaned.push_str(rest);
        (cleaned.trim().to_string(), calls)
    }
}

fn extract_name_and_args(val: &Value) -> Option<(String, String)> {
    let obj = val.as_object()?;
    // Handle {"tool_calls": [...]} or {"name": ..., "arguments": ...}
    let name = obj.get("name").and_then(Value::as_str)?.trim().to_string();
    if name.is_empty() {
        return None;
    }
    let args_val = obj
        .get("arguments")
        .or_else(|| obj.get("parameters"))?;
    let args_str = match args_val {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_else(|_| "{}".into()),
    };
    Some((name, args_str))
}

fn strip_special_tokens(s: &str) -> String {
    let mut out = s.to_string();
    for tok in SPECIAL_STOP_TOKENS {
        if out.contains(tok) {
            out = out.replace(tok, "");
        }
    }
    out
}

fn find_earliest_tag<'a>(haystack: &str, tags: &[&'a str]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for &tag in tags {
        if let Some(pos) = haystack.find(tag) {
            match best {
                None => best = Some((pos, tag)),
                Some((bpos, btag)) => {
                    if pos < bpos || (pos == bpos && tag.len() > btag.len()) {
                        best = Some((pos, tag));
                    }
                }
            }
        }
    }
    best
}

/// Return the byte length of the longest suffix of `s` that is a proper prefix of any tag in `tags`.
fn longest_partial_suffix(s: &str, tags: &[&str]) -> usize {
    let mut max_keep = 0usize;
    let s_bytes = s.as_bytes();
    for &tag in tags {
        let t_bytes = tag.as_bytes();
        let max_len = s_bytes.len().min(t_bytes.len().saturating_sub(1));
        for len in (1..=max_len).rev() {
            if len <= max_keep {
                break;
            }
            let start = s_bytes.len() - len;
            if s.is_char_boundary(start) && &s_bytes[start..] == &t_bytes[..len] {
                max_keep = len;
                break;
            }
        }
    }
    max_keep
}
