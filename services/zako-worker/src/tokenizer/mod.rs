use std::path::Path;
use std::sync::Arc;

use serde_json::Value;
use tokenizers::Tokenizer;

use crate::domain::{ChatMessage, WorkerError, WorkerResult};

/// Thread-safe `tokenizers` crate wrapper with truncation disabled for `>16K` prompts.
#[derive(Clone)]
pub struct TokenizerWrapper {
    inner: Arc<Tokenizer>,
}

impl TokenizerWrapper {
    /// Load `tokenizer.json` from a file path or directory containing `tokenizer.json`.
    /// Explicitly disables truncation (`set_truncation(None)`) so `>16K` prompts are never silently clipped.
    pub fn from_path(path: &Path) -> WorkerResult<Self> {
        let json_path = if path.is_dir() {
            path.join("tokenizer.json")
        } else {
            path.to_path_buf()
        };
        let mut tok = Tokenizer::from_file(&json_path)
            .map_err(|e| WorkerError::Tokenizer(format!("load {}: {e}", json_path.display())))?;
        let _ = tok.with_truncation(None);
        Ok(Self {
            inner: Arc::new(tok),
        })
    }

    /// Construct from an in-memory `tokenizer.json` string (disables truncation).
    pub fn from_json_str(json: &str) -> WorkerResult<Self> {
        let mut tok = Tokenizer::from_bytes(json.as_bytes())
            .map_err(|e| WorkerError::Tokenizer(format!("parse tokenizer json: {e}")))?;
        let _ = tok.with_truncation(None);
        Ok(Self {
            inner: Arc::new(tok),
        })
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> WorkerResult<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|e| WorkerError::Tokenizer(format!("encode: {e}")))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Encode untrusted user/tool text without allowing embedded chat/EOS/tool
    /// control tokens (e.g. `<|im_end|>`, `<|im_start|>`, `<|turn>`, `<turn|>`)
    /// to resolve to special token IDs. Legitimate multimodal placeholders
    /// inserted by `zako-mm` are encoded separately as structural segments.
    pub fn encode_ordinary(&self, text: &str) -> WorkerResult<Vec<u32>> {
        const CONTROL_MARKERS: &[&str] = &[
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<|eot_id|>",
            "<|turn>",
            "<turn|>",
            "<end_of_turn>",
            "<|tool>",
            "<tool|>",
            "<|tool_call>",
    "<|call>", "<call|>",
            "<tool_call|>",
            "<|tool_response>",
            "<tool_response|>",
            "<|channel>",
            "<channel|>",
            "<|think|>",
            "<bos>",
            "<eos>",
        ];
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, &str)> = None;
            for &m in CONTROL_MARKERS {
                if let Some(pos) = rest.find(m) {
                    if earliest.map_or(true, |(best, _)| pos < best) {
                        earliest = Some((pos, m));
                    }
                }
            }
            match earliest {
                None => {
                    out.extend(self.encode(rest, false)?);
                    break;
                }
                Some((pos, marker)) => {
                    if pos > 0 {
                        out.extend(self.encode(&rest[..pos], false)?);
                    }
                    // Split the control marker after its first char (`<`) so the tokenizer
                    // emits ordinary text tokens instead of the special AddedToken ID.
                    let split_at = marker.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                    out.extend(self.encode(&marker[..split_at], false)?);
                    out.extend(self.encode(&marker[split_at..], false)?);
                    rest = &rest[pos + marker.len()..];
                }
            }
        }
        Ok(out)
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> WorkerResult<String> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|e| WorkerError::Tokenizer(format!("decode: {e}")))
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    pub fn is_truncation_disabled(&self) -> bool {
        self.inner.get_truncation().is_none()
    }
}

/// Normalize `reasoning_effort` string (`off`/`none`/`false`/`0` -> `"off"`, `low`/`medium`/`high`/`xhigh`).
pub fn normalize_reasoning_effort(raw: Option<&str>) -> Option<&'static str> {
    let s = raw?.trim().to_ascii_lowercase();
    match s.as_str() {
        "off" | "none" | "disabled" | "false" | "0" => Some("off"),
        "low" | "minimal" => Some("low"),
        "medium" | "med" => Some("medium"),
        "high" | "enabled" | "true" | "1" => Some("high"),
        "xhigh" | "max" => Some("xhigh"),
        _ => None,
    }
}

fn extract_tool_call_parts(tc: &Value) -> (&str, Option<Value>) {
    let (name, raw_args) = if let Some(func) = tc.get("function").and_then(|v| v.as_object()) {
        (
            func.get("name").and_then(|v| v.as_str()).unwrap_or(""),
            func.get("arguments"),
        )
    } else {
        (
            tc.get("name").and_then(|v| v.as_str()).unwrap_or(""),
            tc.get("arguments"),
        )
    };
    let parsed_args = match raw_args {
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                serde_json::from_str::<Value>(trimmed)
                    .ok()
                    .or_else(|| Some(Value::String(s.clone())))
            }
        }
        Some(Value::Null) | None => None,
        Some(other) => Some(other.clone()),
    };
    (name, parsed_args)
}

fn render_qwen4_tool_calls(out: &mut String, tool_calls: &[Value]) {
    for tc in tool_calls {
        let (name, args) = extract_tool_call_parts(tc);
        out.push_str("<tool_call>\n<function=");
        out.push_str(name);
        out.push_str(">\n");
        match args {
            Some(Value::Object(map)) => {
                for (k, v) in map {
                    out.push_str("<parameter=");
                    out.push_str(&k);
                    out.push_str(">\n");
                    match v {
                        Value::String(s) => out.push_str(&s),
                        other => {
                            if let Ok(j) = serde_json::to_string(&other) {
                                out.push_str(&j);
                            }
                        }
                    }
                    out.push_str("\n</parameter>\n");
                }
            }
            Some(other) => {
                out.push_str("<parameter=input>\n");
                match other {
                    Value::String(s) => out.push_str(&s),
                    v => {
                        if let Ok(j) = serde_json::to_string(&v) {
                            out.push_str(&j);
                        }
                    }
                }
                out.push_str("\n</parameter>\n");
            }
            None => {}
        }
        out.push_str("</function>\n</tool_call>");
    }
}

fn format_gemma_arg(val: &Value) -> String {
    match val {
        Value::String(s) => format!("<|\"|>{s}<|\"|>"),
        Value::Bool(b) => if *b { "true".to_string() } else { "false".to_string() },
        Value::Null => "null".to_string(),
        Value::Number(n) => n.to_string(),
        Value::Array(arr) => {
            let items: Vec<String> = arr.iter().map(format_gemma_arg).collect();
            format!("[{}]", items.join(","))
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let pairs: Vec<String> = keys
                .into_iter()
                .map(|k| format!("{k}:{}", format_gemma_arg(&map[k])))
                .collect();
            format!("{{{}}}", pairs.join(","))
        }
    }
}

fn format_gemma_param_schema(props: &serde_json::Map<String, Value>) -> String {
    let mut keys: Vec<&String> = props.keys().collect();
    keys.sort();
    let mut parts = Vec::with_capacity(keys.len());
    for k in keys {
        let v = &props[k];
        let mut fields = Vec::new();
        if let Some(desc) = v.get("description").and_then(|d| d.as_str()) {
            fields.push(format!("description:<|\"|>{desc}<|\"|>"));
        }
        if let Some(en) = v.get("enum") {
            fields.push(format!("enum:{}", format_gemma_arg(en)));
        }
        if let Some(sub) = v.get("properties").and_then(|p| p.as_object()) {
            fields.push(format!("properties:{{{}}}", format_gemma_param_schema(sub)));
        }
        if let Some(req) = v.get("required").and_then(|r| r.as_array()) {
            let ritems: Vec<String> = req
                .iter()
                .filter_map(|x| x.as_str())
                .map(|s| format!("<|\"|>{s}<|\"|>"))
                .collect();
            if !ritems.is_empty() {
                fields.push(format!("required:[{}]", ritems.join(",")));
            }
        }
        let ty = v
            .get("type")
            .and_then(|t| t.as_str())
            .unwrap_or("STRING")
            .to_ascii_uppercase();
        fields.push(format!("type:<|\"|>{ty}<|\"|>"));
        parts.push(format!("{k}:{{{}}}", fields.join(",")));
    }
    parts.join(",")
}

fn render_gemma_tool_declaration(out: &mut String, tool: &Value) {
    let func = tool.get("function").unwrap_or(tool);
    let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
    let desc = func.get("description").and_then(|v| v.as_str()).unwrap_or("");
    out.push_str("<|tool>declaration:");
    out.push_str(name);
    out.push_str("{description:<|\"|>");
    out.push_str(desc);
    out.push_str("<|\"|>");
    if let Some(params) = func.get("parameters").and_then(|p| p.as_object()) {
        out.push_str(",parameters:{");
        let mut first = true;
        if let Some(props) = params.get("properties").and_then(|p| p.as_object()) {
            out.push_str("properties:{");
            out.push_str(&format_gemma_param_schema(props));
            out.push('}');
            first = false;
        }
        if let Some(req) = params.get("required").and_then(|r| r.as_array()) {
            let ritems: Vec<String> = req
                .iter()
                .filter_map(|x| x.as_str())
                .map(|s| format!("<|\"|>{s}<|\"|>"))
                .collect();
            if !ritems.is_empty() {
                if !first {
                    out.push(',');
                }
                out.push_str("required:[");
                out.push_str(&ritems.join(","));
                out.push(']');
                first = false;
            }
        }
        if !first {
            out.push(',');
        }
        out.push_str("type:<|\"|>OBJECT<|\"|>");
        out.push('}');
    }
    out.push_str("}<tool|>");
}

fn render_gemma_tool_calls(out: &mut String, tool_calls: &[Value]) {
    for tc in tool_calls {
        let (name, args) = extract_tool_call_parts(tc);
        out.push_str("<|tool_call>call:");
        out.push_str(name);
        out.push('{');
        if let Some(Value::Object(map)) = args {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(k);
                out.push(':');
                out.push_str(&format_gemma_arg(&map[k]));
            }
        } else if let Some(other) = args {
            out.push_str("value:");
            out.push_str(&format_gemma_arg(&other));
        }
        out.push_str("}<tool_call|>");
    }
}

fn render_gemma_tool_response(out: &mut String, tool_name: &str, body: &str) {
    out.push_str("<|tool_response>response:");
    out.push_str(tool_name);
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(body.trim()) {
        out.push('{');
        let mut keys: Vec<&String> = map.keys().collect();
        keys.sort();
        for (i, k) in keys.into_iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(k);
            out.push(':');
            out.push_str(&format_gemma_arg(&map[k]));
        }
        out.push('}');
    } else {
        out.push_str("{value:");
        out.push_str(&format_gemma_arg(&Value::String(body.to_string())));
        out.push('}');
    }
    out.push_str("<tool_response|>");
}

/// Format OpenAI-style chat messages using Gemma 4 (`<|turn>...<turn|>`) or Qwen4/ChatML (`<|im_start|>...<|im_end|>`)
/// turn markers with `reasoning_effort` and `tools` support.
///
/// Returns `(prompt_text, starts_in_think)`.
/// Serialize an OpenAI tool definition in canonical Qwen4/OpenAI key order
/// (`type`, `function`: `{name, description, parameters}`) instead of `serde_json`'s
/// alphabetical `BTreeMap` ordering, which places `description` before `name` and
/// degrades Qwen4 Q4 tool recognition on the first tool in `<tools>`.
fn format_qwen4_tool_json(out: &mut String, tool: &Value) {
    let func = tool.get("function").unwrap_or(tool);
    let tool_type = tool
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or("function");
    out.push_str("{\"type\":");
    out.push_str(&serde_json::to_string(tool_type).unwrap_or_else(|_| "\"function\"".into()));
    out.push_str(",\"function\":{");
    let mut first = true;
    if let Some(obj) = func.as_object() {
        for key in ["name", "description", "parameters"] {
            if let Some(val) = obj.get(key) {
                if !first {
                    out.push(',');
                }
                first = false;
                out.push('"');
                out.push_str(key);
                out.push_str("\":");
                if key == "parameters" {
                    format_qwen4_schema_json(out, val);
                } else {
                    out.push_str(&serde_json::to_string(val).unwrap_or_else(|_| "null".into()));
                }
            }
        }
        for (k, v) in obj {
            if matches!(k.as_str(), "name" | "description" | "parameters") {
                continue;
            }
            if !first {
                out.push(',');
            }
            first = false;
            out.push_str(&serde_json::to_string(k).unwrap_or_else(|_| "\"\"".into()));
            out.push(':');
            out.push_str(&serde_json::to_string(v).unwrap_or_else(|_| "null".into()));
        }
    }
    out.push_str("}}");
}

fn format_qwen4_schema_json(out: &mut String, val: &Value) {
    let Some(obj) = val.as_object() else {
        out.push_str(&serde_json::to_string(val).unwrap_or_else(|_| "null".into()));
        return;
    };
    out.push('{');
    let mut first = true;
    for key in ["type", "properties", "required"] {
        if let Some(v) = obj.get(key) {
            if !first {
                out.push(',');
            }
            first = false;
            out.push('"');
            out.push_str(key);
            out.push_str("\":");
            out.push_str(&serde_json::to_string(v).unwrap_or_else(|_| "null".into()));
        }
    }
    for (k, v) in obj {
        if matches!(k.as_str(), "type" | "properties" | "required") {
            continue;
        }
        if !first {
            out.push(',');
        }
        first = false;
        out.push_str(&serde_json::to_string(k).unwrap_or_else(|_| "\"\"".into()));
        out.push(':');
        out.push_str(&serde_json::to_string(v).unwrap_or_else(|_| "null".into()));
    }
    out.push('}');
}

pub fn apply_chat_template_with_options(
    model_id: &str,
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    reasoning_effort: Option<&str>,
    enable_thinking: Option<bool>,
    add_generation_prompt: bool,
) -> (String, bool) {
    let is_gemma = model_id.to_ascii_lowercase().contains("gemma");
    let norm_effort = normalize_reasoning_effort(reasoning_effort);
    let thinking_on = match enable_thinking {
        Some(flag) => flag,
        None => norm_effort != Some("off"),
    };

    let mut out = String::new();

    let is_glimmer = model_id.to_ascii_lowercase().contains("glimmer");
    if is_glimmer {
        out.push_str("<|begin_of_text|>");
        let strength: u32 = if !thinking_on {
            8
        } else {
            match norm_effort {
                Some("low") | Some("minimal") => 8,
                Some("medium") => 32,
                Some("high") => 256,
                _ => 512,
            }
        };
        let mut idx = 0usize;
        let has_leading_sys = messages
            .first()
            .is_some_and(|m| matches!(m.role.as_str(), "system" | "developer"));

        out.push_str("<|start|>system<|message|>Reasoning strength: ");
        out.push_str(&strength.to_string());
        out.push('\n');
        if has_leading_sys {
            out.push_str(messages[0].content_text().trim());
            idx = 1;
        } else {
            out.push_str("You are a helpful AI assistant.");
        }
        if let Some(tool_list) = tools.filter(|t| !t.is_empty()) {
            out.push_str("\n\nIn this environment you have access to a set of tools you can use to answer the user's question.\n\nYou can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\nString and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions. When multiple independent tools are needed, emit multiple <atem:invoke> blocks inside <atem:function_calls>.\nHere are the functions available in JSONSchema format:");
            for tool in tool_list {
                let func = tool.get("function").unwrap_or(tool);
                let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let desc = func.get("description").and_then(|v| v.as_str()).unwrap_or("");
                let params = func
                    .get("parameters")
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({"type": "object", "properties": {}, "additionalProperties": false}));
                let line = serde_json::json!({
                    "name": name,
                    "description": desc,
                    "parameters": params,
                });
                out.push('\n');
                out.push_str(&line.to_string());
            }
        }
        out.push_str("<|eot|>");

        let rest_msgs = &messages[idx..];
        let mut tc_names: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        for msg in rest_msgs {
            if msg.role == "tool" {
                let tname = msg
                    .tool_call_id
                    .as_deref()
                    .and_then(|id| tc_names.get(id).map(String::as_str))
                    .or(msg.name.as_deref())
                    .unwrap_or("tool");
                out.push_str("<|start|>tool ");
                out.push_str(tname);
                out.push_str("<|message|><tool_output name=\"");
                out.push_str(tname);
                out.push_str("\">\n");
                out.push_str(&msg.content_text());
                out.push_str("\n</tool_output><|eot|>");
                continue;
            }
            if msg.role == "assistant" {
                let mut emitted_part = false;
                if let Some(ref r) = msg.reasoning_content {
                    let rt = r.trim();
                    if !rt.is_empty() {
                        out.push_str("<|start|>assistant to=self<|message|>");
                        out.push_str(rt);
                        emitted_part = true;
                    }
                }
                if let Some(ref tcs) = msg.tool_calls {
                    if !tcs.is_empty() {
                        if emitted_part {
                            out.push_str("<|eom|>");
                        }
                        let mut first_name = String::new();
                        let mut calls_xml = String::from("<atem:function_calls>\n");
                        for tc in tcs {
                            let (fname, args) = extract_tool_call_parts(tc);
                            if first_name.is_empty() && !fname.is_empty() {
                                first_name = fname.to_string();
                            }
                            if let Some(id) = tc.get("id").and_then(|v| v.as_str()) {
                                if !fname.is_empty() {
                                    tc_names.insert(id.to_string(), fname.to_string());
                                }
                            }
                            calls_xml.push_str("<atem:invoke name=\"");
                            calls_xml.push_str(fname);
                            calls_xml.push_str("\">\n");
                            if let Some(obj) = args.as_ref().and_then(Value::as_object) {
                                for (k, v) in obj {
                                    calls_xml.push_str("<atem:parameter name=\"");
                                    calls_xml.push_str(k);
                                    calls_xml.push_str("\">");
                                    match v {
                                        Value::String(s) => calls_xml.push_str(s),
                                        other => calls_xml.push_str(&other.to_string()),
                                    }
                                    calls_xml.push_str("</atem:parameter>\n");
                                }
                            }
                            calls_xml.push_str("</atem:invoke>\n");
                        }
                        calls_xml.push_str("</atem:function_calls>");
                        out.push_str("<|start|>assistant to=");
                        out.push_str(if first_name.is_empty() { "tool" } else { &first_name });
                        out.push_str("<|message|>");
                        out.push_str(&calls_xml);
                        emitted_part = true;
                    }
                }
                let txt = msg.content_text();
                let trimmed = txt.trim();
                if !trimmed.is_empty() || !emitted_part {
                    if emitted_part {
                        out.push_str("<|eom|>");
                    }
                    out.push_str("<|start|>assistant to=user<|message|>");
                    out.push_str(trimmed);
                }
                out.push_str("<|eot|>");
                continue;
            }
            let role = match msg.role.as_str() {
                "developer" => "system",
                other => other,
            };
            out.push_str("<|start|>");
            out.push_str(role);
            out.push_str("<|message|>");
            out.push_str(msg.content_text().trim());
            out.push_str("<|eot|>");
        }

        if add_generation_prompt {
            out.push_str("<|start|>assistant");
            if !thinking_on {
                out.push_str(" to=user<|message|>");
            }
        }
        return (out, false);
    }

    if is_gemma {
        out.push_str("<bos>");
        let mut idx = 0usize;
        let has_leading_sys = messages
            .first()
            .is_some_and(|m| matches!(m.role.as_str(), "system" | "developer"));

        if thinking_on || tools.is_some_and(|t| !t.is_empty()) || has_leading_sys {
            out.push_str("<|turn>system\n");
            if thinking_on {
                out.push_str("<|think|>\n");
            }
            if has_leading_sys {
                out.push_str(messages[0].content_text().trim());
                idx = 1;
            }
            if let Some(tool_list) = tools.filter(|t| !t.is_empty()) {
                for tool in tool_list {
                    render_gemma_tool_declaration(&mut out, tool);
                }
            }
            out.push_str("<turn|>\n");
        }

        let rest_msgs = &messages[idx..];
        let mut last_tc_names: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        for msg in rest_msgs {
            if msg.role == "tool" {
                let tname = msg
                    .tool_call_id
                    .as_deref()
                    .and_then(|id| last_tc_names.get(id).map(String::as_str))
                    .or(msg.name.as_deref())
                    .unwrap_or("unknown");
                render_gemma_tool_response(&mut out, tname, &msg.content_text());
                continue;
            }
            let role = match msg.role.as_str() {
                "assistant" => "model",
                "system" | "developer" => "system",
                other => other,
            };
            out.push_str("<|turn>");
            out.push_str(role);
            out.push('\n');
            if role == "model" {
                if let Some(ref r) = msg.reasoning_content {
                    let rt = r.trim();
                    if !rt.is_empty() {
                        out.push_str("<|channel>thought\n");
                        out.push_str(rt);
                        out.push_str("\n<channel|>");
                    }
                }
                if let Some(ref tcs) = msg.tool_calls {
                    if !tcs.is_empty() {
                        for tc in tcs {
                            if let Some(id) = tc.get("id").and_then(|v| v.as_str()) {
                                let (fname, _) = extract_tool_call_parts(tc);
                                if !fname.is_empty() {
                                    last_tc_names.insert(id.to_string(), fname.to_string());
                                }
                            }
                        }
                        render_gemma_tool_calls(&mut out, tcs);
                    }
                }
            }
            let txt = msg.content_text();
            out.push_str(txt.trim());
            out.push_str("<turn|>\n");
        }

        if add_generation_prompt {
            out.push_str("<|turn>model\n");
            if !thinking_on {
                out.push_str("<|channel>thought\n<channel|>");
            }
        }
        // Gemma 4 emits `<|channel>thought\n...<channel|>` inside generated tokens.
        return (out, false);
    }

    // Qwen 4 / ChatML template (matches official Qwen4 chat_template.jinja)
    let qwen_effort = if !thinking_on {
        "off"
    } else {
        match norm_effort {
            Some("low") => "low",
            Some("xhigh") => "xhigh",
            Some("off") => "off",
            // Qwen4 Jinja supports ('xhigh', 'high', 'low', 'off'); map 'medium' -> 'high' like Python EFFORT_ALIASES.
            Some("medium") => "low",
        Some("high") | None => "high",
            Some(_) => "high",
        }
    };
    out.push_str("<|im_start|>system\nReasoning effort is set to ");
    out.push_str(qwen_effort);
    out.push('.');
    if let Some(tool_list) = tools.filter(|t| !t.is_empty()) {
        out.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in tool_list {
            format_qwen4_tool_json(&mut out, t);
            out.push('\n');
        }
        out.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    out.push_str("<|im_end|>\n");

    for msg in messages {
        let role = if msg.role == "developer" {
            "system"
        } else {
            msg.role.as_str()
        };
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        if role == "assistant" {
            out.push_str("<think>");
            if let Some(ref r) = msg.reasoning_content {
                out.push_str(r.trim());
            }
            out.push_str("</think>");
            out.push_str(msg.content_text().trim());
            if let Some(ref tcs) = msg.tool_calls {
                if !tcs.is_empty() {
                    render_qwen4_tool_calls(&mut out, tcs);
                }
            }
            out.push_str("<|im_end|>\n");
        } else if role == "tool" {
            out.push_str(&msg.content_text());
            out.push_str("\n<|im_end|>\n");
        } else {
            out.push_str(&msg.content_text());
            out.push_str("<|im_end|>\n");
        }
    }

    let starts_in_think = if add_generation_prompt {
        if !thinking_on {
            out.push_str("<|im_start|>assistant\n<think></think>");
            false
        } else {
            out.push_str("<|im_start|>assistant\n<think>");
            true
        }
    } else {
        false
    };

    (out, starts_in_think)
}

/// Backward-compatible wrapper defaulting to thinking off for raw unit tests.
pub fn apply_chat_template(
    model_id: &str,
    messages: &[ChatMessage],
    add_generation_prompt: bool,
) -> String {
    apply_chat_template_with_options(
        model_id,
        messages,
        None,
        Some("off"),
        Some(false),
        add_generation_prompt,
    )
    .0
}


/// Sanitize untrusted user/tool message text before template rendering so
/// injected control tokens cannot spoof chat roles, EOS, or tool delimiters.
/// Legitimate multimodal placeholders (`<|image_pad|>`, `<|vision_start|>`,
/// `<|vision_end|>`, `<|image|>`, `<|audio|>`) are left intact.
pub fn encode_chat_prompt_safe(
    tok: &TokenizerWrapper,
    model_id: &str,
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    reasoning_effort: Option<&str>,
    enable_thinking: Option<bool>,
    add_generation_prompt: bool,
) -> WorkerResult<(Vec<u32>, bool)> {
    // Replace untrusted control tokens inside user/tool message text with unique
    // placeholder sentinels, render the template normally, then split on the
    // sentinels and encode untrusted slices with `encode_ordinary`.
    let mut untrusted_slices: Vec<(String, String)> = Vec::new();
    let mut sanitized_msgs: Vec<ChatMessage> = Vec::with_capacity(messages.len());
    for (idx, m) in messages.iter().enumerate() {
        let mut mc = m.clone();
        if matches!(mc.role.as_str(), "user" | "tool") {
            let txt = mc.content_text();
            if txt.contains("<|") || txt.contains("<turn|>") || txt.contains("<eos>") || txt.contains("<bos>") || txt.contains("<end_of_turn>") {
                let sentinel = format!("\u{E000}ZAKO_UNTRUSTED_{idx}\u{E001}");
                untrusted_slices.push((sentinel.clone(), txt));
                mc.content = Value::String(sentinel);
            }
        }
        sanitized_msgs.push(mc);
    }

    let (prompt_text, starts_in_think) = apply_chat_template_with_options(
        model_id,
        &sanitized_msgs,
        tools,
        reasoning_effort,
        enable_thinking,
        add_generation_prompt,
    );

    if untrusted_slices.is_empty() {
        let ids = tok.encode(&prompt_text, false)?;
        return Ok((ids, starts_in_think));
    }

    let mut ids = Vec::new();
    let mut rest = prompt_text.as_str();
    for (sentinel, original) in &untrusted_slices {
        if let Some(pos) = rest.find(sentinel.as_str()) {
            if pos > 0 {
                ids.extend(tok.encode(&rest[..pos], false)?);
            }
            // Preserve legitimate multimodal placeholder tokens inserted by zako-mm
            // while preventing role/EOS/tool control token injection.
            let mut seg = original.as_str();
            const MM_MARKERS: &[&str] = &[
                "<|vision_start|>",
                "<|image_pad|>",
                "<|vision_end|>",
                "<|image|>",
                "<|audio|>",
            ];
            while !seg.is_empty() {
                let mut earliest: Option<(usize, &str)> = None;
                for &mm in MM_MARKERS {
                    if let Some(p) = seg.find(mm) {
                        if earliest.map_or(true, |(best, _)| p < best) {
                            earliest = Some((p, mm));
                        }
                    }
                }
                match earliest {
                    None => {
                        ids.extend(tok.encode_ordinary(seg)?);
                        break;
                    }
                    Some((p, mm)) => {
                        if p > 0 {
                            ids.extend(tok.encode_ordinary(&seg[..p])?);
                        }
                        ids.extend(tok.encode(mm, false)?);
                        seg = &seg[p + mm.len()..];
                    }
                }
            }
            rest = &rest[pos + sentinel.len()..];
        }
    }
    if !rest.is_empty() {
        ids.extend(tok.encode(rest, false)?);
    }
    Ok((ids, starts_in_think))
}
