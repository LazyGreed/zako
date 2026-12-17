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

    // Qwen 4 / ChatML template
    let mut has_sys = false;
    for msg in messages {
        let role = if msg.role == "developer" {
            "system"
        } else {
            msg.role.as_str()
        };
        if role == "system" {
            has_sys = true;
            out.push_str("<|im_start|>system\n");
            out.push_str(&msg.content_text());
            if let Some(tool_list) = tools.filter(|t| !t.is_empty()) {
                out.push_str("\n\n# Tools\nYou may call one or more functions by outputting <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call>.\n<tools>\n");
                for t in tool_list {
                    if let Ok(j) = serde_json::to_string(t) {
                        out.push_str(&j);
                        out.push('\n');
                    }
                }
                out.push_str("</tools>");
            }
            out.push_str("<|im_end|>\n");
        } else {
            if !has_sys {
                if let Some(tool_list) = tools.filter(|t| !t.is_empty()) {
                    has_sys = true;
                    out.push_str("<|im_start|>system\n# Tools\nYou may call one or more functions by outputting <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call>.\n<tools>\n");
                    for t in tool_list {
                        if let Ok(j) = serde_json::to_string(t) {
                            out.push_str(&j);
                            out.push('\n');
                        }
                    }
                    out.push_str("</tools><|im_end|>\n");
                }
            }
            out.push_str("<|im_start|>");
            out.push_str(role);
            out.push('\n');
            if role == "assistant" {
                if let Some(ref r) = msg.reasoning_content {
                    out.push_str("<think>");
                    out.push_str(r);
                    out.push_str("</think>");
                }
            }
            out.push_str(&msg.content_text());
            out.push_str("<|im_end|>\n");
        }
    }

    let starts_in_think = if add_generation_prompt {
        if !thinking_on {
            out.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
        } else {
            out.push_str("<|im_start|>assistant\n");
        }
        false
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
