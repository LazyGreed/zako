use serde::Serialize;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

#[derive(Debug)]
pub struct WorkerState {
    pub id: usize,
    pub base_url: String,
    pub in_flight: AtomicUsize,
    pub healthy: AtomicBool,
    pub consecutive_failures: AtomicUsize,
    pub total_requests: AtomicU64,
    pub total_sse_chunks: AtomicU64,
    pub total_bytes_streamed: AtomicU64,
}

impl WorkerState {
    pub fn new(id: usize, base_url: String) -> Self {
        Self {
            id,
            base_url: base_url.trim_end_matches('/').to_string(),
            in_flight: AtomicUsize::new(0),
            healthy: AtomicBool::new(true),
            consecutive_failures: AtomicUsize::new(0),
            total_requests: AtomicU64::new(0),
            total_sse_chunks: AtomicU64::new(0),
            total_bytes_streamed: AtomicU64::new(0),
        }
    }

    pub fn record_success(&self) {
        self.consecutive_failures.store(0, Ordering::Relaxed);
        self.healthy.store(true, Ordering::Relaxed);
    }

    pub fn record_failure(&self) {
        let fails = self.consecutive_failures.fetch_add(1, Ordering::Relaxed) + 1;
        if fails >= 2 {
            self.healthy.store(false, Ordering::Relaxed);
        }
    }

    pub fn snapshot(&self) -> WorkerSnapshot {
        WorkerSnapshot {
            id: self.id,
            base_url: self.base_url.clone(),
            in_flight: self.in_flight.load(Ordering::Relaxed),
            healthy: self.healthy.load(Ordering::Relaxed),
            total_requests: self.total_requests.load(Ordering::Relaxed),
            total_sse_chunks: self.total_sse_chunks.load(Ordering::Relaxed),
            total_bytes_streamed: self.total_bytes_streamed.load(Ordering::Relaxed),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkerSnapshot {
    pub id: usize,
    pub base_url: String,
    pub in_flight: usize,
    pub healthy: bool,
    pub total_requests: u64,
    pub total_sse_chunks: u64,
    pub total_bytes_streamed: u64,
}

/// RAII lease keeping `in_flight` accurate for the entire lifetime of an SSE stream.
#[derive(Debug)]
pub struct WorkerLease {
    worker: Arc<WorkerState>,
}

impl WorkerLease {
    pub fn new(worker: Arc<WorkerState>) -> Self {
        worker.in_flight.fetch_add(1, Ordering::AcqRel);
        worker.total_requests.fetch_add(1, Ordering::Relaxed);
        Self { worker }
    }

    pub fn worker(&self) -> &Arc<WorkerState> {
        &self.worker
    }

    pub fn base_url(&self) -> &str {
        &self.worker.base_url
    }

    pub fn record_chunk(&self, bytes: usize) {
        self.worker.total_sse_chunks.fetch_add(1, Ordering::Relaxed);
        self.worker
            .total_bytes_streamed
            .fetch_add(bytes as u64, Ordering::Relaxed);
    }
}

impl Drop for WorkerLease {
    fn drop(&mut self) {
        self.worker.in_flight.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Debug)]
pub struct WorkerPool {
    workers: Vec<Arc<WorkerState>>,
    rr_cursor: AtomicUsize,
}

impl WorkerPool {
    pub fn new(urls: &[String]) -> Self {
        let workers = urls
            .iter()
            .enumerate()
            .map(|(i, u)| Arc::new(WorkerState::new(i, u.clone())))
            .collect();
        Self {
            workers,
            rr_cursor: AtomicUsize::new(0),
        }
    }

    pub fn len(&self) -> usize {
        self.workers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.workers.is_empty()
    }

    /// Select least-in-flight healthy worker (excluding `skip_ids`), breaking ties via round-robin.
    /// Falls back to unhealthy workers if all non-skipped workers are currently marked unhealthy.
    pub fn acquire(&self, skip_ids: &[usize]) -> Option<WorkerLease> {
        let n = self.workers.len();
        if n == 0 {
            return None;
        }
        let start = self.rr_cursor.fetch_add(1, Ordering::Relaxed) % n;

        let pick = |require_healthy: bool| -> Option<Arc<WorkerState>> {
            let mut best: Option<(usize, Arc<WorkerState>)> = None;
            for offset in 0..n {
                let w = &self.workers[(start + offset) % n];
                if skip_ids.contains(&w.id) {
                    continue;
                }
                if require_healthy && !w.healthy.load(Ordering::Relaxed) {
                    continue;
                }
                let load = w.in_flight.load(Ordering::Acquire);
                match &best {
                    None => best = Some((load, Arc::clone(w))),
                    Some((best_load, _)) if load < *best_load => {
                        best = Some((load, Arc::clone(w)));
                    }
                    _ => {}
                }
            }
            best.map(|(_, w)| w)
        };

        let chosen = pick(true).or_else(|| pick(false))?;
        Some(WorkerLease::new(chosen))
    }

    pub fn snapshots(&self) -> Vec<WorkerSnapshot> {
        self.workers.iter().map(|w| w.snapshot()).collect()
    }
}

/// Fast, zero-tokenizer heuristic to estimate prompt token count for P/D and context routing.
pub fn estimate_prompt_tokens_from_json(body: &[u8]) -> usize {
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(body) else {
        return body.len() / 4;
    };
    estimate_prompt_tokens_from_value(&val, body.len())
}

#[inline]
fn estimate_text_tokens(s: &str) -> usize {
    let mut ascii_bytes = 0usize;
    let mut non_ascii_bytes = 0usize;
    for b in s.bytes() {
        if b.is_ascii() {
            ascii_bytes += 1;
        } else {
            non_ascii_bytes += 1;
        }
    }
    // ~4 bytes/token for ASCII, ~1.5 bytes/token for non-ASCII UTF-8 (Khmer/Thai/CJK).
    ascii_bytes / 4 + (non_ascii_bytes * 2) / 3
}

/// Same heuristic as [`estimate_prompt_tokens_from_json`] operating on an already-parsed JSON value.
pub fn estimate_prompt_tokens_from_value(val: &serde_json::Value, raw_len: usize) -> usize {
    let mut tokens = 0usize;
    if let Some(messages) = val.get("messages").and_then(|m| m.as_array()) {
        for msg in messages {
            if let Some(content) = msg.get("content") {
                if let Some(s) = content.as_str() {
                    tokens += estimate_text_tokens(s);
                } else if let Some(parts) = content.as_array() {
                    for p in parts {
                        if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                            tokens += estimate_text_tokens(t);
                        } else if matches!(
                            p.get("type").and_then(|v| v.as_str()),
                            Some("image_url" | "input_image" | "image")
                        ) {
                            // Flat per-image token reserve without counting base64 bytes.
                            tokens += 1024;
                        }
                    }
                }
            }
            if let Some(rc) = msg
                .get("reasoning_content")
                .or_else(|| msg.get("reasoning"))
                .and_then(|v| v.as_str())
            {
                tokens += estimate_text_tokens(rc);
            }
            if let Some(tc) = msg.get("tool_calls") {
                if let Ok(s) = serde_json::to_string(tc) {
                    tokens += estimate_text_tokens(&s);
                }
            }
        }
        if let Some(tools) = val.get("tools") {
            if let Ok(s) = serde_json::to_string(tools) {
                tokens += estimate_text_tokens(&s);
            }
        }
    } else if let Some(prompt) = val.get("prompt").and_then(|p| p.as_str()) {
        tokens += estimate_text_tokens(prompt);
    } else if let Some(input) = val.get("input") {
        if let Some(s) = input.as_str() {
            tokens += estimate_text_tokens(s);
        } else if let Some(arr) = input.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    tokens += estimate_text_tokens(s);
                }
            }
        } else {
            tokens = raw_len / 4;
        }
    } else if let Some(query) = val.get("query").and_then(|q| q.as_str()) {
        tokens += estimate_text_tokens(query);
        if let Some(docs) = val.get("documents").and_then(|d| d.as_array()) {
            for doc in docs {
                if let Some(s) = doc.as_str() {
                    tokens += estimate_text_tokens(s);
                } else if let Some(s) = doc.get("text").and_then(|t| t.as_str()) {
                    tokens += estimate_text_tokens(s);
                }
            }
        }
    } else {
        tokens = raw_len / 4;
    }
    tokens
}

/// Return true when an OpenAI-normalized request body contains any image content part.
pub fn request_has_vision_from_json(body: &[u8]) -> bool {
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(body) else {
        return false;
    };
    request_has_vision_from_value(&val)
}

/// Return true when a parsed OpenAI-normalized request value contains any image content part.
pub fn request_has_vision_from_value(val: &serde_json::Value) -> bool {
    let Some(messages) = val.get("messages").and_then(|m| m.as_array()) else {
        return false;
    };
    messages.iter().any(|msg| {
        msg.get("content")
            .and_then(|c| c.as_array())
            .is_some_and(|parts| {
                parts.iter().any(|p| {
                    matches!(
                        p.get("type").and_then(|v| v.as_str()),
                        Some("image_url" | "input_image" | "image")
                    )
                })
            })
    })
}

/// Fast scan returning `true` if the OpenAI-style chat body contains an audio block.
pub fn request_has_audio_from_json(body: &[u8]) -> bool {
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(body) else {
        return false;
    };
    request_has_audio_from_value(&val)
}

/// Fast scan returning `true` if a parsed OpenAI-style chat value contains an audio block.
pub fn request_has_audio_from_value(val: &serde_json::Value) -> bool {
    let Some(messages) = val.get("messages").and_then(|m| m.as_array()) else {
        return false;
    };
    messages.iter().any(|msg| {
        msg.get("content")
            .and_then(|c| c.as_array())
            .is_some_and(|parts| {
                parts.iter().any(|p| {
                    matches!(
                        p.get("type").and_then(|v| v.as_str()),
                        Some("input_audio" | "audio")
                    )
                })
            })
    })
}

pub const DEFAULT_MIN_OUTPUT_RESERVE_TOKENS: u64 = 16_384;

/// Extract requested output token budget (`max_completion_tokens` / `max_tokens` / `max_output_tokens`),
/// falling back to `DEFAULT_MIN_OUTPUT_RESERVE_TOKENS` when omitted.
pub fn estimate_output_reserve_tokens_from_json(body: &[u8]) -> u64 {
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(body) else {
        return DEFAULT_MIN_OUTPUT_RESERVE_TOKENS;
    };
    estimate_output_reserve_tokens_from_value(&val)
}

/// Extract requested output token budget from an already-parsed JSON value.
pub fn estimate_output_reserve_tokens_from_value(val: &serde_json::Value) -> u64 {
    val.get("max_completion_tokens")
        .or_else(|| val.get("max_tokens"))
        .or_else(|| val.get("max_output_tokens"))
        .and_then(|v| v.as_u64())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_MIN_OUTPUT_RESERVE_TOKENS)
}

#[cfg(test)]
mod reserve_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn output_reserve_routes_18k_prompt_past_27k_worker() {
        let no_max = serde_json::to_vec(&json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "x".repeat(72_000)}]
        }))
        .unwrap();
        let est = estimate_prompt_tokens_from_json(&no_max) as u64;
        let res = estimate_output_reserve_tokens_from_json(&no_max);
        assert!(est >= 18_000);
        assert_eq!(res, DEFAULT_MIN_OUTPUT_RESERVE_TOKENS);
        assert!(est + res > 27_376);

        let small_explicit = serde_json::to_vec(&json!({
            "model": "qwen4-35b-a3b",
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": "x".repeat(72_000)}]
        }))
        .unwrap();
        assert_eq!(estimate_output_reserve_tokens_from_json(&small_explicit), 4096);

        let completion_cap = serde_json::to_vec(&json!({
            "model": "qwen4-35b-a3b",
            "max_completion_tokens": 12288,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        assert_eq!(estimate_output_reserve_tokens_from_json(&completion_cap), 12288);
    }

    #[test]
    fn multilingual_prompt_tokens_estimated_conservatively() {
        let khmer = "សួស្តីពិភពលោក".repeat(100);
        let body = serde_json::to_vec(&json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": khmer}]
        }))
        .unwrap();
        let est = estimate_prompt_tokens_from_json(&body);
        assert!(est > khmer.len() / 2, "expected conservative estimate for Khmer, got {est} vs {} bytes", khmer.len());

        let cjk = "你好世界".repeat(100);
        let cjk_body = serde_json::to_vec(&json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": cjk}]
        }))
        .unwrap();
        let cjk_est = estimate_prompt_tokens_from_json(&cjk_body);
        assert_eq!(cjk_est, (cjk.len() * 2) / 3);
    }
}
