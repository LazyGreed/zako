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
const GEMMA_TOOL_CALL_OPEN: &str = "<|tool_call>";
const GEMMA_TOOL_CALL_CLOSE: &str = "<tool_call|>";
const GEMMA_ALT_CALL_OPEN: &str = "<|call>";
const GEMMA_ALT_CALL_CLOSE: &str = "<call|>";
const GLIMMER_SELF_OPEN: &str = " to=self<|message|>";
const GLIMMER_SELF_OPEN_NOSPC: &str = "to=self<|message|>";
const GLIMMER_COMMENTARY_OPEN: &str = " to=commentary<|message|>";
const GLIMMER_USER_OPEN: &str = " to=user<|message|>";
const GLIMMER_USER_OPEN_NOSPC: &str = "to=user<|message|>";
const GLIMMER_START_ASSISTANT: &str = "<|start|>assistant";
const GLIMMER_EOM: &str = "<|eom|>";
const GLIMMER_EOT: &str = "<|eot|>";
const GLIMMER_END_TEXT: &str = "<|end_of_text|>";
const GLIMMER_MSG_DELIM: &str = "<|message|>";
const ATEM_FC_OPEN: &str = "<atem:function_calls>";
const ATEM_FC_CLOSE: &str = "</atem:function_calls>";

const SPECIAL_STOP_TOKENS: &[&str] = &[
    "<|im_end|>",
    "<|endoftext|>",
    "<turn|>",
    "<end_of_turn>",
    "<eos>",
    "<|eot_id|>",
    "<|tool_response>",
    "<tool_response|>",
    "<channel|>",
    "<tool_call|>",
    "<call|>",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserMode {
    Normal,
    InThinkXml,
    InGemmaThought,
    InGemmaChannel,
    InToolCall,
    InGemmaToolCall,
    InGlimmerHeader,
    InGlimmerSelf,
    InAtemToolCall,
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
    emitted_any_tool_call: bool,
    accumulated_content: String,
    seen_tool_calls: std::collections::HashSet<(String, String)>,
    tool_schemas: std::collections::HashMap<String, Value>,
    is_glimmer: bool,
    prefilled_atem: bool,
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
            emitted_any_tool_call: false,
            accumulated_content: String::new(),
            seen_tool_calls: std::collections::HashSet::new(),
            tool_schemas: std::collections::HashMap::new(),
            is_glimmer: false,
            prefilled_atem: false,
        }
    }

    /// Seed the parser directly into `InToolCall` when the prompt already ends with
    /// `<tool_call>\n` (or `<tool_call>\n<function={name}>\n` for named `tool_choice`).
    pub fn with_prefilled_tool_call(mut self, initial_body: Option<&str>) -> Self {
        if let Some(prefix) = initial_body {
            self.mode = ParserMode::InToolCall;
            self.tool_buf.clear();
            self.tool_buf.push_str(prefix);
        }
        self
    }

    /// Seed the parser directly into `InAtemToolCall` when a Glimmer prompt already ends
    /// with ` to=<target><|message|><atem:function_calls>\n` (and optional `<atem:invoke name="...">\n`).
    pub fn with_prefilled_atem_tool_call(mut self, initial_body: Option<&str>) -> Self {
        if let Some(prefix) = initial_body {
            self.mode = ParserMode::InAtemToolCall;
            self.tool_buf.clear();
            self.tool_buf.push_str(prefix);
            self.prefilled_atem = true;
        }
        self
    }

    pub fn with_glimmer_header(mut self, enabled: bool) -> Self {
        self.is_glimmer = enabled;
        if enabled && self.mode == ParserMode::Normal {
            self.mode = ParserMode::InGlimmerHeader;
        }
        self
    }

    pub fn with_tool_schemas(mut self, tools: Option<&[Value]>) -> Self {
        if let Some(list) = tools {
            for t in list {
                let func = t.get("function").unwrap_or(t);
                if let Some(name) = func.get("name").and_then(Value::as_str) {
                    if let Some(params) = func.get("parameters") {
                        self.tool_schemas.insert(name.to_string(), params.clone());
                    }
                }
            }
        }
        self
    }

    pub fn push(&mut self, piece: &str) -> ParsedDelta {
        let mut out = ParsedDelta::default();
        if piece.is_empty() {
            return out;
        }
        self.buf.push_str(piece);
        self.drain(false, &mut out);
        if !out.tool_calls.is_empty() {
            self.emitted_any_tool_call = true;
        }
        if self.extract_fenced_json_tools && !out.content.is_empty() {
            self.accumulated_content.push_str(&out.content);
        }
        out
    }

    pub fn finish(&mut self) -> ParsedDelta {
        let mut out = ParsedDelta::default();
        self.drain(true, &mut out);
        if self.mode == ParserMode::InAtemToolCall {
            let body = std::mem::take(&mut self.tool_buf);
            let complete = body.contains("</atem:invoke>") || body.contains("</atem:function_calls>");
            if complete {
                let parsed = self.parse_atem_function_calls(&body);
                if !parsed.is_empty() {
                    for (name, args) in parsed {
                        self.emit_tool_call(&mut out.tool_calls, name, args);
                    }
                } else if !body.is_empty() && !self.prefilled_atem {
                    out.content.push_str(&body);
                }
            } else if !body.is_empty() && !self.prefilled_atem {
                out.content.push_str(&body);
            }
            self.mode = ParserMode::Normal;
            self.prefilled_atem = false;
        } else if self.mode == ParserMode::InToolCall {
            // An unclosed `<tool_call>` at EOF means generation was truncated (e.g. max_tokens).
            // Only emit a tool_call if the body is already a complete JSON object or closed `</function>`;
            // otherwise flush as raw content so `finish_reason: "length"` is not masked as `"tool_calls"`.
            let body = std::mem::take(&mut self.tool_buf);
            let complete = body.contains("</function>")
                || (body.trim().starts_with('{') && serde_json::from_str::<Value>(body.trim()).is_ok());
            if complete {
                if let Some((name, args)) = self.parse_tool_call_body(&body) {
                    self.emit_tool_call(&mut out.tool_calls, name, args);
                } else {
                    out.content.push_str(&body);
                }
            } else if !body.is_empty() {
                out.content.push_str(&body);
            }
            self.mode = ParserMode::Normal;
        } else if self.mode == ParserMode::InGemmaToolCall {
            let body = std::mem::take(&mut self.tool_buf);
            if body.trim_end().ends_with('}') {
                if let Some((name, args)) = self.parse_gemma_tool_call_body(&body) {
                    self.emit_tool_call(&mut out.tool_calls, name, args);
                } else if !body.is_empty() {
                    out.content.push_str(&body);
                }
            } else if !body.is_empty() {
                out.content.push_str(&body);
            }
            self.mode = ParserMode::Normal;
        }
        if !out.tool_calls.is_empty() {
            self.emitted_any_tool_call = true;
        }
        if self.extract_fenced_json_tools && !out.content.is_empty() {
            self.accumulated_content.push_str(&out.content);
        }
        if self.extract_fenced_json_tools
            && !self.emitted_any_tool_call
            && !self.accumulated_content.is_empty()
        {
            let full = std::mem::take(&mut self.accumulated_content);
            let (cleaned, extracted) = self.extract_json_tool_calls_from_text(&full);
            if !extracted.is_empty() {
                self.emitted_any_tool_call = true;
                // Only replace `out.content` if all accumulated content came from this flush.
                if out.content.len() == full.len() {
                    out.content = cleaned;
                }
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
        if extract_fenced_json_tools && !out.tool_calls.is_empty() && !out.content.is_empty() {
            // Strip any fenced/standalone JSON tool call block that was already extracted in finish().
            let mut tmp = Self::new(false, false);
            let (cleaned, extracted) = tmp.extract_json_tool_calls_from_text(&out.content);
            if !extracted.is_empty() {
                out.content = cleaned;
            }
        }
        out
    }

    fn drain(&mut self, flush_all: bool, out: &mut ParsedDelta) {
        loop {
            if self.buf.is_empty() && !(flush_all && !self.tool_buf.is_empty()) {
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
                        GEMMA_TOOL_CALL_OPEN,
                        GEMMA_ALT_CALL_OPEN,
                        GLIMMER_SELF_OPEN,
                        GLIMMER_SELF_OPEN_NOSPC,
                        GLIMMER_COMMENTARY_OPEN,
                        GLIMMER_USER_OPEN,
                        GLIMMER_USER_OPEN_NOSPC,
                        GLIMMER_START_ASSISTANT,
                        GLIMMER_EOM,
                        GLIMMER_EOT,
                        GLIMMER_END_TEXT,
                        ATEM_FC_OPEN,
                        "<|im_end|>",
                        "<|endoftext|>",
                        "<turn|>",
                        "<end_of_turn>",
                        "<eos>",
                        "<|eot_id|>",
                        "<|tool_response>",
                        "<tool_response|>",
                        "<channel|>",
                        "<tool_call|>",
                        "<call|>",
                        "</function>",
                        "</tool_call>",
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
                            GEMMA_TOOL_CALL_OPEN | GEMMA_ALT_CALL_OPEN => {
                                self.tool_buf.clear();
                                self.mode = ParserMode::InGemmaToolCall;
                            }
                            GLIMMER_SELF_OPEN | GLIMMER_SELF_OPEN_NOSPC | GLIMMER_COMMENTARY_OPEN => {
                                self.mode = ParserMode::InGlimmerSelf;
                            }
                            GLIMMER_START_ASSISTANT => {
                                self.tool_buf.clear();
                                self.mode = ParserMode::InGlimmerHeader;
                            }
                            ATEM_FC_OPEN => {
                                self.tool_buf.clear();
                                self.mode = ParserMode::InAtemToolCall;
                            }
                            _ => {
                                // Stop special token stripped silently
                            }
                        }
                        continue;
                    }

                    if flush_all {
                        let suppress_glimmer_prefix = self.is_glimmer && {
                            let trimmed = self.buf.trim();
                            !trimmed.is_empty()
                                && ("to=self<|message|>".starts_with(trimmed)
                                    || "to=user<|message|>".starts_with(trimmed)
                                    || "to=commentary<|message|>".starts_with(trimmed))
                        };
                        if !suppress_glimmer_prefix {
                            out.content.push_str(&self.buf);
                        }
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
                    let close_tags = &[THINK_CLOSE, TOOL_CALL_OPEN, "<|im_end|>", "<turn|>", "<eos>"];
                    if let Some((pos, tag)) = find_earliest_tag(&self.buf, close_tags) {
                        if pos > 0 {
                            out.reasoning.push_str(&self.buf[..pos]);
                        }
                        self.buf.drain(..pos + tag.len());
                        if tag == TOOL_CALL_OPEN {
                            self.tool_buf.clear();
                            self.mode = ParserMode::InToolCall;
                        } else {
                            self.mode = ParserMode::Normal;
                        }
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
                ParserMode::InGlimmerHeader => {
                    let close_tags = &[GLIMMER_MSG_DELIM, GLIMMER_EOM, GLIMMER_EOT, GLIMMER_END_TEXT];
                    if let Some((pos, tag)) = find_earliest_tag(&self.buf, close_tags) {
                        self.tool_buf.push_str(&self.buf[..pos]);
                        self.buf.drain(..pos + tag.len());
                        let hdr = self.tool_buf.trim();
                        if tag == GLIMMER_MSG_DELIM && (hdr == "to=self" || hdr == "to=commentary") {
                            self.mode = ParserMode::InGlimmerSelf;
                        } else {
                            self.mode = ParserMode::Normal;
                        }
                        self.tool_buf.clear();
                        continue;
                    }
                    if flush_all {
                        let mut rem = String::new();
                        rem.push_str(&self.tool_buf);
                        rem.push_str(&self.buf);
                        let trimmed = rem.trim();
                        let is_known_header_prefix = trimmed.is_empty()
                            || "to=self".starts_with(trimmed)
                            || "to=user".starts_with(trimmed)
                            || "to=commentary".starts_with(trimmed);
                        if !is_known_header_prefix {
                            out.content.push_str(&rem);
                        }
                        self.tool_buf.clear();
                        self.buf.clear();
                        self.mode = ParserMode::Normal;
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
                ParserMode::InGlimmerSelf => {
                    let close_tags = &[GLIMMER_EOM, GLIMMER_EOT, GLIMMER_END_TEXT, GLIMMER_START_ASSISTANT];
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
                ParserMode::InAtemToolCall => {
                    let close_tags = &[ATEM_FC_CLOSE, GLIMMER_EOM, GLIMMER_EOT];
                    if let Some((pos, tag)) = find_earliest_tag(&self.buf, close_tags) {
                        if pos > 0 {
                            self.tool_buf.push_str(&self.buf[..pos]);
                        }
                        self.buf.drain(..pos + tag.len());
                        let body = std::mem::take(&mut self.tool_buf);
                        let parsed = self.parse_atem_function_calls(&body);
                        if !parsed.is_empty() {
                            for (name, args) in parsed {
                                self.emit_tool_call(&mut out.tool_calls, name, args);
                            }
                        } else if !body.is_empty() {
                            out.content.push_str(ATEM_FC_OPEN);
                            out.content.push_str(&body);
                            out.content.push_str(ATEM_FC_CLOSE);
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
                ParserMode::InToolCall => {
                    let close_tags = &[TOOL_CALL_CLOSE];
                    if let Some((pos, tag)) = find_earliest_tag(&self.buf, close_tags) {
                        if pos > 0 {
                            self.tool_buf.push_str(&self.buf[..pos]);
                        }
                        self.buf.drain(..pos + tag.len());
                        let body = std::mem::take(&mut self.tool_buf);
                        if let Some((name, args)) = self.parse_tool_call_body(&body) {
                            self.emit_tool_call(&mut out.tool_calls, name, args);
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
                ParserMode::InGemmaToolCall => {
                    let close_tags = &[
                        GEMMA_TOOL_CALL_CLOSE,
                        GEMMA_ALT_CALL_CLOSE,
                        "<|tool_response>",
                        "<turn|>",
                        "<eos>",
                    ];
                    if let Some((pos, tag)) = find_earliest_tag(&self.buf, close_tags) {
                        if pos > 0 {
                            self.tool_buf.push_str(&self.buf[..pos]);
                        }
                        self.buf.drain(..pos + tag.len());
                        let body = std::mem::take(&mut self.tool_buf);
                        if let Some((name, args)) = self.parse_gemma_tool_call_body(&body) {
                            self.emit_tool_call(&mut out.tool_calls, name, args);
                        } else {
                            out.content.push_str(&body);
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

    fn emit_tool_call(&mut self, out: &mut Vec<Value>, name: String, arguments: String) {
        let key = (name.clone(), canonicalize_tool_arguments(&arguments));
        if !self.seen_tool_calls.insert(key) {
            return;
        }
        out.push(self.next_tool_call_value(name, arguments));
    }

    /// Parse inner `<tool_call>...</tool_call>` body as either JSON (`{"name": ..., "arguments": ...}`)
    /// or Qwen4 XML (`<function=name><parameter=k>v</parameter></function>`).
    fn parse_atem_function_calls(&mut self, body: &str) -> Vec<(String, String)> {
        let mut calls = Vec::new();
        let mut rest = body;
        while let Some(inv_idx) = rest.find("<atem:invoke") {
            rest = &rest[inv_idx + "<atem:invoke".len()..];
            let Some(gt_idx) = rest.find('>') else { break };
            let attr = &rest[..gt_idx];
            let name = attr
                .find("name=\"")
                .and_then(|i| {
                    let s = &attr[i + 6..];
                    s.find('"').map(|e| s[..e].to_string())
                })
                .unwrap_or_default();
            rest = &rest[gt_idx + 1..];
            let (inner, next_rest) = if let Some(end_idx) = rest.find("</atem:invoke>") {
                (&rest[..end_idx], &rest[end_idx + "</atem:invoke>".len()..])
            } else {
                (rest, "")
            };
            let mut args = serde_json::Map::new();
            let mut p_rest = inner;
            while let Some(p_idx) = p_rest.find("<atem:parameter") {
                p_rest = &p_rest[p_idx + "<atem:parameter".len()..];
                let Some(pgt) = p_rest.find('>') else { break };
                let pattr = &p_rest[..pgt];
                let pname = pattr
                    .find("name=\"")
                    .and_then(|i| {
                        let s = &pattr[i + 6..];
                        s.find('"').map(|e| s[..e].to_string())
                    })
                    .unwrap_or_default();
                p_rest = &p_rest[pgt + 1..];
                let (pval_raw, p_next) = if let Some(pe) = p_rest.find("</atem:parameter>") {
                    (&p_rest[..pe], &p_rest[pe + "</atem:parameter>".len()..])
                } else {
                    (p_rest, "")
                };
                if !pname.is_empty() {
                    let trimmed = pval_raw.trim();
                    let val = serde_json::from_str::<Value>(trimmed)
                        .unwrap_or_else(|_| Value::String(pval_raw.to_string()));
                    args.insert(pname, val);
                }
                p_rest = p_next;
            }
            if !name.is_empty() {
                let arguments = Value::Object(args).to_string();
                calls.push((name, arguments));
            }
            rest = next_rest;
        }
        calls
    }

    fn parse_tool_call_body(&mut self, raw: &str) -> Option<(String, String)> {
        let body = strip_special_tokens(raw).trim().to_string();
        if body.is_empty() {
            return None;
        }
        // 1. JSON format
        if let Ok(val) = serde_json::from_str::<Value>(&body) {
            if let Some((name, args)) = extract_name_and_args(&val) {
                return Some((name, args));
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
            let inner = match after_fn.rfind("</function>") {
                Some(idx) => &after_fn[..idx],
                None => after_fn,
            };
            let fn_schema_props = self
                .tool_schemas
                .get(&fn_name)
                .and_then(|s| s.get("properties"))
                .and_then(Value::as_object);
            let mut map = serde_json::Map::new();
            let mut cursor = inner;
            while let Some(p_start) = cursor.find("<parameter=") {
                let p_rest = &cursor[p_start + "<parameter=".len()..];
                let Some(p_gt) = p_rest.find('>') else {
                    break;
                };
                let p_name = p_rest[..p_gt].trim().to_string();
                let val_start = &p_rest[p_gt + 1..];
                let close_tag = "</parameter>";
                let mut found_end: Option<usize> = None;
                let mut search_from = 0usize;
                while let Some(rel) = val_start[search_from..].find(close_tag) {
                    let pos = search_from + rel;
                    let after = val_start[pos + close_tag.len()..].trim_start();
                    if after.is_empty() || after.starts_with("<parameter=") {
                        found_end = Some(pos);
                        break;
                    }
                    search_from = pos + close_tag.len();
                }
                if found_end.is_none() {
                    found_end = val_start.rfind(close_tag);
                }
                let (raw_val, next_cursor) = if let Some(p_end) = found_end {
                    (&val_start[..p_end], &val_start[p_end + close_tag.len()..])
                } else {
                    (val_start, "")
                };
                let stripped = raw_val
                    .strip_prefix("\r\n")
                    .or_else(|| raw_val.strip_prefix('\n'))
                    .unwrap_or(raw_val);
                let stripped = stripped
                    .strip_suffix("\r\n")
                    .or_else(|| stripped.strip_suffix('\n'))
                    .unwrap_or(stripped);
                let schema_type = fn_schema_props
                    .and_then(|props| props.get(&p_name))
                    .and_then(|p| p.get("type"))
                    .and_then(Value::as_str);
                let parsed_val = match schema_type {
                    Some("string") => Value::String(stripped.to_string()),
                    Some("integer") | Some("number") | Some("boolean") | Some("array") | Some("object") => {
                        serde_json::from_str::<Value>(stripped.trim())
                            .unwrap_or_else(|_| Value::String(stripped.to_string()))
                    }
                    _ => {
                        let t = stripped.trim();
                        let leading_zero_num = t.len() > 1
                            && t.starts_with('0')
                            && t.as_bytes()[1].is_ascii_digit();
                        if leading_zero_num {
                            Value::String(stripped.to_string())
                        } else {
                            serde_json::from_str::<Value>(t)
                                .unwrap_or_else(|_| Value::String(stripped.to_string()))
                        }
                    }
                };
                map.insert(p_name, parsed_val);
                cursor = next_cursor;
            }
            let args_json = serde_json::to_string(&Value::Object(map)).unwrap_or_else(|_| "{}".into());
            return Some((fn_name, args_json));
        }
        None
    }

    /// Parse Gemma 4 native `call:fn_name{key:<|"|>val<|"|>,num:42}` body.
    fn parse_gemma_tool_call_body(&mut self, raw: &str) -> Option<(String, String)> {
        let s = raw.trim();
        let rest = s.strip_prefix("call:")?;
        let brace = rest.find('{')?;
        let fn_name = rest[..brace].trim().to_string();
        if fn_name.is_empty() {
            return None;
        }
        let args_raw = rest[brace..].trim();
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(args_raw) {
            let args_str = serde_json::to_string(&Value::Object(map)).unwrap_or_else(|_| "{}".into());
            return Some((fn_name, args_str));
        }
        let inner = rest[brace + 1..].strip_suffix('}')?.trim();
        let mut json_buf = String::with_capacity(inner.len() + 16);
        json_buf.push('{');
        let bytes = inner.as_bytes();
        let mut i = 0usize;
        let mut expect_key = true;
        while i < bytes.len() {
            if inner[i..].starts_with("<|\"|>") {
                i += 5;
                let end = inner[i..].find("<|\"|>").map(|p| i + p).unwrap_or(bytes.len());
                let lit = &inner[i..end];
                if let Ok(esc) = serde_json::to_string(lit) {
                    json_buf.push_str(&esc);
                }
                i = (end + 5).min(bytes.len());
                expect_key = false;
                continue;
            }
            if bytes[i] == b'"' {
                let start = i;
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                json_buf.push_str(&inner[start..i]);
                expect_key = false;
                continue;
            }
            let ch = inner[i..].chars().next().unwrap();
            if expect_key && (ch.is_ascii_alphabetic() || ch == '_') {
                let start = i;
                while i < bytes.len() {
                    let c = bytes[i] as char;
                    if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                        i += 1;
                    } else {
                        break;
                    }
                }
                let ident = &inner[start..i];
                if inner[i..].trim_start().starts_with(':') {
                    json_buf.push('"');
                    json_buf.push_str(ident);
                    json_buf.push('"');
                    expect_key = false;
                    continue;
                } else {
                    json_buf.push_str(ident);
                    continue;
                }
            }
            if ch == ',' || ch == '{' {
                expect_key = true;
            } else if ch == ':' {
                expect_key = false;
            }
            json_buf.push(ch);
            i += ch.len_utf8();
        }
        json_buf.push('}');
        let args_str = match serde_json::from_str::<Value>(&json_buf) {
            Ok(v) => serde_json::to_string(&v).unwrap_or_else(|_| "{}".into()),
            Err(_) => "{}".to_string(),
        };
        Some((fn_name, args_str))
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
                            self.emit_tool_call(&mut calls, n, a);
                        }
                        return (String::new(), calls);
                    }
                } else if let Some((n, a)) = extract_name_and_args(&val) {
                    self.emit_tool_call(&mut calls, n, a);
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
                        self.emit_tool_call(&mut calls, n, a);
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

fn canonicalize_json_value(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut sorted = serde_json::Map::with_capacity(map.len());
            for k in keys {
                sorted.insert(k.clone(), canonicalize_json_value(&map[k]));
            }
            Value::Object(sorted)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(canonicalize_json_value).collect()),
        other => other.clone(),
    }
}

fn canonicalize_tool_arguments(raw: &str) -> String {
    match serde_json::from_str::<Value>(raw) {
        Ok(val) => {
            let canon = canonicalize_json_value(&val);
            serde_json::to_string(&canon).unwrap_or_else(|_| raw.trim().to_string())
        }
        Err(_) => raw.trim().to_string(),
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

#[cfg(test)]
mod glimmer_tests {
    use super::*;

    #[test]
    fn parses_glimmer_self_user_and_parallel_atem_tool_calls() {
        let mut p = ReasoningToolParser::new(false, false);
        let stream = [
            " to=self",
            "<|message|>Need weather.",
            "<|eom|><|start|>assistant to=get_weather<|message|>",
            "<atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Phnom Penh</atem:parameter>\n",
            "</atem:invoke>\n",
            "<atem:invoke name=\"get_time\">\n",
            "<atem:parameter name=\"tz\">Asia/Phnom_Penh</atem:parameter>\n",
            "</atem:invoke>\n",
            "</atem:function_calls><|eom|>",
            "<|start|>assistant to=user<|message|>Checking now.<|eot|>",
        ];
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tcs = Vec::new();
        for chunk in stream {
            let d = p.push(chunk);
            reasoning.push_str(&d.reasoning);
            content.push_str(&d.content);
            tcs.extend(d.tool_calls);
        }
        let tail = p.finish();
        reasoning.push_str(&tail.reasoning);
        content.push_str(&tail.content);
        tcs.extend(tail.tool_calls);

        assert_eq!(reasoning, "Need weather.");
        assert_eq!(content, "Checking now.");
        assert_eq!(tcs.len(), 2);
        assert_eq!(tcs[0]["function"]["name"], "get_weather");
        assert_eq!(tcs[1]["function"]["name"], "get_time");
    }

    #[test]
    fn glimmer_header_flush_preserves_unexpected_text_and_drops_partial_channel() {
        let mut p1 = ReasoningToolParser::new(false, false);
        let mut out1 = p1.push("<|start|>assistant to=us");
        let fin1 = p1.finish();
        out1.content.push_str(&fin1.content);
        assert_eq!(out1.content, "");

        let mut p2 = ReasoningToolParser::new(false, false);
        let mut out2 = p2.push("<|start|>assistant NEEDLE-84B482FA");
        let fin2 = p2.finish();
        out2.content.push_str(&fin2.content);
        assert_eq!(out2.content, " NEEDLE-84B482FA");
    }

    #[test]
    fn glimmer_max_tokens_1_suppresses_partial_header() {
        let mut p = ReasoningToolParser::new(false, false).with_glimmer_header(true);
        let d1 = p.push(" to");
        assert!(d1.content.is_empty());
        assert!(d1.reasoning.is_empty());
        let d2 = p.finish();
        assert!(d2.content.is_empty(), "leaked header into content: {:?}", d2.content);
        assert!(d2.reasoning.is_empty());
    }

    #[test]
    fn in_think_xml_exits_implicitly_on_tool_call_open() {
        let mut p = ReasoningToolParser::new(true, true);
        let d1 = p.push("Checking workspace.<tool_call><function=list_dir></function></tool_call>");
        let d2 = p.finish();
        let reasoning = format!("{}{}", d1.reasoning, d2.reasoning);
        let content = format!("{}{}", d1.content, d2.content);
        let mut calls = d1.tool_calls;
        calls.extend(d2.tool_calls);
        assert_eq!(reasoning, "Checking workspace.");
        assert!(content.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "list_dir");
    }

    #[test]
    fn parses_gemma_alt_call_tags_and_json_args() {
        let cases = [
            ("<|call>call:get_weather{}<call|>", "get_weather", "{}"),
            (
                "<|call>call:get_exchange_rate{    \"from\": \"USD\",    \"to\": \"KHR\"    }<call|>",
                "get_exchange_rate",
                r#"{"from":"USD","to":"KHR"}"#,
            ),
            ("<|call>call:get_weather{\n\n\n}<call|>", "get_weather", "{}"),
            ("<|call>call:get_exchange_rate{}<call|>", "get_exchange_rate", "{}"),
            (
                "<|call>call:run{cmd:\"echo a,b:c {d}\"}<call|>",
                "run",
                r#"{"cmd":"echo a,b:c {d}"}"#,
            ),
        ];
        for (raw, expected_name, expected_args) in cases {
            let parsed = ReasoningToolParser::parse_complete(raw, false, true);
            assert!(parsed.content.is_empty(), "content leaked for {raw}: {:?}", parsed.content);
            assert_eq!(parsed.tool_calls.len(), 1, "expected 1 tool call for {raw}");
            assert_eq!(parsed.tool_calls[0]["function"]["name"], expected_name);
            let actual: Value =
                serde_json::from_str(parsed.tool_calls[0]["function"]["arguments"].as_str().unwrap())
                    .unwrap();
            let expected: Value = serde_json::from_str(expected_args).unwrap();
            assert_eq!(actual, expected, "args mismatch for {raw}");
        }
    }

    #[test]
    fn streams_gemma_alt_call_across_split_chunks() {
        let mut p = ReasoningToolParser::new(false, true);
        let chunks = ["<|ca", "ll>call:get_wea", "ther{city:<|\"|>Phnom", " Penh<|\"|>}<ca", "ll|>"];
        let mut content = String::new();
        let mut calls = Vec::new();
        for c in chunks {
            let d = p.push(c);
            content.push_str(&d.content);
            calls.extend(d.tool_calls);
        }
        let tail = p.finish();
        content.push_str(&tail.content);
        calls.extend(tail.tool_calls);
        assert!(content.is_empty(), "unexpected content: {content:?}");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        let args: Value = serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["city"], "Phnom Penh");
    }

    #[test]
    fn parses_prefilled_qwen_tool_call_required_and_named() {
        let mut p = ReasoningToolParser::new(false, true).with_prefilled_tool_call(Some(""));
        let mut calls = Vec::new();
        for chunk in [
            "<function=get_weather>\n<parameter=city>\nPhnom Penh\n</parameter>\n</function>\n</tool_",
            "call>",
        ] {
            calls.extend(p.push(chunk).tool_calls);
        }
        calls.extend(p.finish().tool_calls);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        let args: Value = serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["city"], "Phnom Penh");

        let mut p2 = ReasoningToolParser::new(false, true)
            .with_prefilled_tool_call(Some("<function=get_exchange_rate>\n"));
        let mut parsed = p2.push("<parameter=from>\nUSD\n</parameter>\n<parameter=to>\nKHR\n</parameter>\n</function>\n</tool_call>");
        parsed.tool_calls.extend(p2.finish().tool_calls);
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0]["function"]["name"], "get_exchange_rate");
        let args2: Value =
            serde_json::from_str(parsed.tool_calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args2["from"], "USD");
        assert_eq!(args2["to"], "KHR");
    }

    #[test]
    fn parses_prefilled_glimmer_atem_tool_call_required_and_named() {
        let mut p = ReasoningToolParser::new(false, true)
            .with_glimmer_header(true)
            .with_prefilled_atem_tool_call(Some(""));
        let mut calls = Vec::new();
        let mut content = String::new();
        let mut reasoning = String::new();
        for chunk in [
            "<atem:invoke name=\"get_wea",
            "ther\">\n<atem:parameter name=\"city\">Phnom Penh</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>",
        ] {
            let d = p.push(chunk);
            calls.extend(d.tool_calls);
            content.push_str(&d.content);
            reasoning.push_str(&d.reasoning);
        }
        let tail = p.finish();
        calls.extend(tail.tool_calls);
        content.push_str(&tail.content);
        reasoning.push_str(&tail.reasoning);
        assert!(content.is_empty(), "unexpected content: {content:?}");
        assert!(reasoning.is_empty(), "unexpected reasoning: {reasoning:?}");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        let args: Value =
            serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["city"], "Phnom Penh");

        let mut p2 = ReasoningToolParser::new(false, true)
            .with_glimmer_header(true)
            .with_prefilled_atem_tool_call(Some("<atem:invoke name=\"get_exchange_rate\">\n"));
        let mut parsed = p2.push(
            "<atem:parameter name=\"from\">USD</atem:parameter>\n<atem:parameter name=\"to\">KHR</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>",
        );
        let tail2 = p2.finish();
        parsed.tool_calls.extend(tail2.tool_calls);
        parsed.content.push_str(&tail2.content);
        assert!(parsed.content.is_empty(), "unexpected content: {:?}", parsed.content);
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0]["function"]["name"], "get_exchange_rate");
        let args2: Value = serde_json::from_str(
            parsed.tool_calls[0]["function"]["arguments"].as_str().unwrap(),
        )
        .unwrap();
        assert_eq!(args2["from"], "USD");
        assert_eq!(args2["to"], "KHR");
    }

    #[test]
    fn prefilled_glimmer_atem_truncated_does_not_leak_xml() {
        let mut p = ReasoningToolParser::new(false, true)
            .with_glimmer_header(true)
            .with_prefilled_atem_tool_call(Some("<atem:invoke name=\"get_weather\">\n"));
        let mut out = p.push("<atem:parameter name=\"city\">Phn");
        let tail = p.finish();
        out.tool_calls.extend(tail.tool_calls);
        out.content.push_str(&tail.content);
        assert!(out.tool_calls.is_empty());
        assert!(out.content.is_empty(), "leaked xml: {:?}", out.content);
    }

    #[test]
    fn dedupes_identical_gemma_tool_calls_preserving_order_and_indices() {
        let raw = concat!(
            "<|call>call:get_weather{city:<|\"|>Phnom Penh<|\"|>}<call|>",
            "<|call>call:get_exchange_rate{from:<|\"|>USD<|\"|>,to:<|\"|>KHR<|\"|>}<call|>",
            "<|call>call:get_exchange_rate{from:<|\"|>USD<|\"|>,to:<|\"|>KHR<|\"|>}<call|>",
            "<|call>call:get_exchange_rate{from:<|\"|>USD<|\"|>,to:<|\"|>KHR<|\"|>}<call|>",
            "<|call>call:get_weather{city:<|\"|>Phnom Penh<|\"|>}<call|>",
        );
        let parsed = ReasoningToolParser::parse_complete(raw, false, true);
        assert!(parsed.content.is_empty(), "duplicate leaked into content: {:?}", parsed.content);
        assert_eq!(parsed.tool_calls.len(), 2);
        assert_eq!(parsed.tool_calls[0]["index"], 0);
        assert_eq!(parsed.tool_calls[0]["id"], "call_1");
        assert_eq!(parsed.tool_calls[0]["function"]["name"], "get_weather");
        assert_eq!(parsed.tool_calls[1]["index"], 1);
        assert_eq!(parsed.tool_calls[1]["id"], "call_2");
        assert_eq!(parsed.tool_calls[1]["function"]["name"], "get_exchange_rate");
    }

    #[test]
    fn preserves_parallel_calls_with_same_name_and_different_args() {
        let raw = concat!(
            "<|call>call:get_weather{city:<|\"|>Tokyo<|\"|>}<call|>",
            "<|call>call:get_weather{city:<|\"|>London<|\"|>}<call|>",
            "<|call>call:get_weather{city:<|\"|>Tokyo<|\"|>}<call|>",
        );
        let parsed = ReasoningToolParser::parse_complete(raw, false, true);
        assert!(parsed.content.is_empty());
        assert_eq!(parsed.tool_calls.len(), 2);
        let a0: Value =
            serde_json::from_str(parsed.tool_calls[0]["function"]["arguments"].as_str().unwrap())
                .unwrap();
        let a1: Value =
            serde_json::from_str(parsed.tool_calls[1]["function"]["arguments"].as_str().unwrap())
                .unwrap();
        assert_eq!(a0["city"], "Tokyo");
        assert_eq!(a1["city"], "London");
    }

    #[test]
    fn dedupes_json_whitespace_and_key_order_equivalents_across_stream() {
        let mut p = ReasoningToolParser::new(false, true);
        let chunks = [
            r#"<tool_call>{"name":"get_exchange_rate","arguments":{"from":"USD","to":"KHR"}}</tool_call>"#,
            r#"<tool_call>{"name":"get_exchange_rate","arguments":{  "to": "KHR",  "from": "USD"  }}</tool_call>"#,
        ];
        let mut calls = Vec::new();
        let mut content = String::new();
        for c in chunks {
            let d = p.push(c);
            calls.extend(d.tool_calls);
            content.push_str(&d.content);
        }
        let tail = p.finish();
        calls.extend(tail.tool_calls);
        content.push_str(&tail.content);
        assert!(content.is_empty(), "duplicate leaked into content: {content:?}");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "get_exchange_rate");
    }

    #[test]
    fn canonicalize_tool_arguments_falls_back_to_trimmed_raw_for_invalid_json() {
        assert_eq!(
            canonicalize_tool_arguments(" { \"b\": 1, \"a\": [2, {\"y\": 3, \"x\": 4}] } "),
            r#"{"a":[2,{"x":4,"y":3}],"b":1}"#
        );
        assert_eq!(
            canonicalize_tool_arguments("  {not valid json  "),
            "{not valid json"
        );
        assert_eq!(
            canonicalize_tool_arguments("  {not valid json  "),
            canonicalize_tool_arguments("{not valid json")
        );
    }

    #[test]
    fn gemma4_strips_tool_response_and_stray_channel_tags() {
        let mut p = ReasoningToolParser::new(false, false);
        let raw = "<|tool_call>call:get_weather{city:<|\"|>Phnom Penh<|\"|>}<tool_call|><|tool_response><channel|>Sunny";
        let mut out = p.push(raw);
        let tail = p.finish();
        out.content.push_str(&tail.content);
        out.tool_calls.extend(tail.tool_calls);
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0]["function"]["name"], "get_weather");
        assert!(!out.content.contains("<|tool_response>"), "leaked tool_response: {}", out.content);
        assert!(!out.content.contains("<channel|>"), "leaked channel: {}", out.content);
        assert!(!out.content.contains("<tool_call|>"), "leaked tool_call: {}", out.content);
    }

}
