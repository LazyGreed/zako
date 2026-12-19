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
        if let Some(Value::Object(map)) = args {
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
        out.push_str("</function>\n</tool_call>");
    }
}

fn render_gemma_tool_calls(out: &mut String, tool_calls: &[Value]) {
    for tc in tool_calls {
        let (name, args) = extract_tool_call_parts(tc);
        let obj = serde_json::json!({
            "name": name,
            "arguments": args.unwrap_or_else(|| serde_json::json!({})),
        });
        out.push_str("<tool_call>");
        if let Ok(j) = serde_json::to_string(&obj) {
            out.push_str(&j);
        }
        out.push_str("</tool_call>");
    }
}

/// Format OpenAI-style chat messages using Gemma 4 (`<|turn>...<turn|>`) or Qwen4/ChatML (`<|im_start|>...<|im_end|>`)
/// turn markers with `reasoning_effort` and `tools` support.
///
/// Returns `(prompt_text, starts_in_think)`.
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
                if has_leading_sys {
                    out.push('\n');
                }
                out.push_str("You have access to the following tools. To call a tool, respond with a <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call> block:\n");
                if let Ok(j) = serde_json::to_string(tool_list) {
                    out.push_str(&j);
                }
            }
            out.push_str("<turn|>\n");
        }

        for msg in &messages[idx..] {
            let role = match msg.role.as_str() {
                "assistant" => "model",
                "system" | "developer" => "system",
                other => other,
            };
            out.push_str("<|turn>");
            out.push_str(role);
            out.push('\n');
            out.push_str(msg.content_text().trim());
            if role == "model" {
                if let Some(ref tcs) = msg.tool_calls {
                    if !tcs.is_empty() {
                        render_gemma_tool_calls(&mut out, tcs);
                    }
                }
            }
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
            Some("medium") | Some("high") | None => "high",
            Some(_) => "high",
        }
    };
    out.push_str("<|im_start|>system\nReasoning effort is set to ");
    out.push_str(qwen_effort);
    out.push('.');
    if let Some(tool_list) = tools.filter(|t| !t.is_empty()) {
        out.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in tool_list {
            let normalized = if t.get("type").and_then(|v| v.as_str()) == Some("function")
                && t.get("function").is_some()
            {
                t.clone()
            } else if let Some(func) = t.get("function") {
                serde_json::json!({ "type": "function", "function": func })
            } else {
                serde_json::json!({ "type": "function", "function": t })
            };
            if let Ok(j) = serde_json::to_string(&normalized) {
                out.push_str(&j);
                out.push('\n');
            }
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
