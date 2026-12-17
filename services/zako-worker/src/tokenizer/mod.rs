use std::path::Path;
use std::sync::Arc;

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

    pub fn is_truncation_disabled(&self) -> bool {
        self.inner.get_truncation().is_none()
    }
}

/// Format OpenAI-style chat messages using Gemma 4 or Qwen/ChatML turn markers.
pub fn apply_chat_template(model_id: &str, messages: &[ChatMessage], add_generation_prompt: bool) -> String {
    let is_gemma = model_id.to_ascii_lowercase().contains("gemma");
    let mut out = String::new();

    if is_gemma {
        for msg in messages {
            let role = match msg.role.as_str() {
                "assistant" => "model",
                "system" => "user",
                other => other,
            };
            out.push_str("<start_of_turn>");
            out.push_str(role);
            out.push('\n');
            out.push_str(&msg.content_text());
            out.push_str("<end_of_turn>\n");
        }
        if add_generation_prompt {
            out.push_str("<start_of_turn>model\n");
        }
    } else {
        for msg in messages {
            out.push_str("<|im_start|>");
            out.push_str(&msg.role);
            out.push('\n');
            out.push_str(&msg.content_text());
            out.push_str("<|im_end|>\n");
        }
        if add_generation_prompt {
            out.push_str("<|im_start|>assistant\n");
        }
    }

    out
}
