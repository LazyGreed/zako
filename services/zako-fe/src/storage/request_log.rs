use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::storage::AccessStore;

pub const MAX_CONTENT_BYTES: usize = 128 * 1024;
pub const MAX_PREVIEW_CHARS: usize = 220;
pub const MAX_DB_ROWS: i64 = 1000;
const MAX_MEM_RECENT: usize = 200;

static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestLogEntry {
    pub id: String,
    pub created_at: f64,
    pub finished_at: Option<f64>,
    pub status: String,
    pub http_status: Option<i64>,
    pub user_id: String,
    pub username: String,
    pub key_id: Option<String>,
    pub key_name: Option<String>,
    pub key_prefix: Option<String>,
    pub auth_method: String,
    pub endpoint: String,
    pub model: String,
    pub node: Option<String>,
    pub stream: bool,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub latency_ms: f64,
    pub request_content: String,
    pub response_content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestLogSummary {
    pub id: String,
    pub created_at: f64,
    pub finished_at: Option<f64>,
    pub status: String,
    pub http_status: Option<i64>,
    pub user_id: String,
    pub username: String,
    pub key_id: Option<String>,
    pub key_name: Option<String>,
    pub key_prefix: Option<String>,
    pub auth_method: String,
    pub endpoint: String,
    pub model: String,
    pub node: Option<String>,
    pub stream: bool,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub latency_ms: f64,
    pub request_preview: String,
    pub response_preview: String,
    pub request_bytes: usize,
    pub response_bytes: usize,
}

impl RequestLogEntry {
    pub fn to_summary(&self) -> RequestLogSummary {
        RequestLogSummary {
            id: self.id.clone(),
            created_at: self.created_at,
            finished_at: self.finished_at,
            status: self.status.clone(),
            http_status: self.http_status,
            user_id: self.user_id.clone(),
            username: self.username.clone(),
            key_id: self.key_id.clone(),
            key_name: self.key_name.clone(),
            key_prefix: self.key_prefix.clone(),
            auth_method: self.auth_method.clone(),
            endpoint: self.endpoint.clone(),
            model: self.model.clone(),
            node: self.node.clone(),
            stream: self.stream,
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            latency_ms: self.latency_ms,
            request_preview: make_preview(&self.request_content),
            response_preview: make_preview(&self.response_content),
            request_bytes: self.request_content.len(),
            response_bytes: self.response_content.len(),
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct RequestLogFilter {
    pub limit: usize,
    pub model: Option<String>,
    pub user: Option<String>,
    pub key: Option<String>,
    pub status: Option<String>,
    pub query: Option<String>,
}

pub struct RequestLogTracker {
    in_flight: Mutex<HashMap<String, RequestLogEntry>>,
    recent: Mutex<VecDeque<RequestLogEntry>>,
    store: Mutex<Option<Arc<AccessStore>>>,
}

impl Default for RequestLogTracker {
    fn default() -> Self {
        Self::new(None)
    }
}

impl RequestLogTracker {
    pub fn new(store: Option<Arc<AccessStore>>) -> Self {
        Self {
            in_flight: Mutex::new(HashMap::new()),
            recent: Mutex::new(VecDeque::with_capacity(MAX_MEM_RECENT)),
            store: Mutex::new(store),
        }
    }

    pub fn set_store(&self, store: Option<Arc<AccessStore>>) {
        let mut g = self.store.lock().unwrap_or_else(|e| e.into_inner());
        *g = store;
    }

    pub fn next_id(now_secs: f64) -> String {
        let ms = (now_secs * 1000.0) as u64;
        let seq = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
        format!("req_{ms:x}_{seq:x}")
    }

    pub fn start(&self, entry: RequestLogEntry) -> String {
        let id = entry.id.clone();
        let mut g = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        g.insert(id.clone(), entry);
        id
    }

    pub fn update_node(&self, id: &str, node: &str) {
        let mut g = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = g.get_mut(id) {
            e.node = Some(node.to_string());
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finish(
        &self,
        id: &str,
        http_status: i64,
        error: bool,
        prompt_tokens: i64,
        completion_tokens: i64,
        latency_ms: f64,
        response_content: String,
        finished_at: f64,
    ) {
        self.finish_with_status(
            id,
            if error { "error" } else { "ok" },
            http_status,
            prompt_tokens,
            completion_tokens,
            latency_ms,
            response_content,
            finished_at,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finish_with_status(
        &self,
        id: &str,
        status: &str,
        http_status: i64,
        prompt_tokens: i64,
        completion_tokens: i64,
        latency_ms: f64,
        response_content: String,
        finished_at: f64,
    ) {
        let entry_opt = {
            let mut g = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            g.remove(id)
        };
        let Some(mut entry) = entry_opt else {
            return;
        };
        entry.finished_at = Some(finished_at);
        entry.status = status.into();
        entry.http_status = Some(http_status);
        entry.prompt_tokens = prompt_tokens.max(0);
        entry.completion_tokens = completion_tokens.max(0);
        entry.latency_ms = latency_ms.max(0.0);
        entry.response_content = truncate_utf8(&response_content, MAX_CONTENT_BYTES);

        {
            let mut rec = self.recent.lock().unwrap_or_else(|e| e.into_inner());
            if rec.len() >= MAX_MEM_RECENT {
                rec.pop_back();
            }
            rec.push_front(entry.clone());
        }

        let store_opt = self.store.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(store) = store_opt {
            let clear_gen = store.request_log_clear_gen();
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn_blocking(move || {
                    let _ = store.insert_request_log_if_gen(&entry, MAX_DB_ROWS, Some(clear_gen));
                });
            } else {
                let _ = store.insert_request_log_if_gen(&entry, MAX_DB_ROWS, Some(clear_gen));
            }
        }
    }

    pub fn active_count(&self) -> usize {
        self.in_flight
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    pub fn list(&self, filter: &RequestLogFilter) -> (Vec<RequestLogSummary>, Vec<RequestLogSummary>) {
        let limit = filter.limit.clamp(1, 500);
        let mut active: Vec<RequestLogEntry> = self
            .in_flight
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned()
            .collect();
        active.sort_by(|a, b| {
            b.created_at
                .partial_cmp(&a.created_at)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let active_summaries: Vec<RequestLogSummary> = active
            .iter()
            .filter(|e| matches_filter(e, filter))
            .map(RequestLogEntry::to_summary)
            .collect();

        let store_opt = self.store.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let completed_summaries: Vec<RequestLogSummary> = if let Some(store) = store_opt {
            store.list_request_logs(filter).unwrap_or_default()
        } else {
            self.recent
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .filter(|e| matches_filter(e, filter))
                .take(limit)
                .map(RequestLogEntry::to_summary)
                .collect()
        };
        (active_summaries, completed_summaries)
    }

    pub fn get(&self, id: &str) -> Option<RequestLogEntry> {
        if let Some(e) = self
            .in_flight
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(id)
        {
            return Some(e.clone());
        }
        if let Some(e) = self
            .recent
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|e| e.id == id)
        {
            return Some(e.clone());
        }
        let store_opt = self.store.lock().unwrap_or_else(|e| e.into_inner()).clone();
        store_opt.and_then(|s| s.get_request_log(id).ok().flatten())
    }

    pub fn clear(&self) -> usize {
        let mem_cleared = {
            let mut rec = self.recent.lock().unwrap_or_else(|e| e.into_inner());
            let n = rec.len();
            rec.clear();
            n
        };
        let store_opt = self.store.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(store) = store_opt {
            store.clear_request_logs().unwrap_or(mem_cleared)
        } else {
            mem_cleared
        }
    }
}

pub fn matches_filter(e: &RequestLogEntry, f: &RequestLogFilter) -> bool {
    if let Some(ref st) = f.status {
        if !st.is_empty() && st != "all" && !e.status.eq_ignore_ascii_case(st) {
            return false;
        }
    }
    if let Some(ref m) = f.model {
        if !m.is_empty() && !e.model.to_lowercase().contains(&m.to_lowercase()) {
            return false;
        }
    }
    if let Some(ref u) = f.user {
        if !u.is_empty() {
            let ul = u.to_lowercase();
            if !e.username.to_lowercase().contains(&ul) && !e.user_id.to_lowercase().contains(&ul) {
                return false;
            }
        }
    }
    if let Some(ref k) = f.key {
        if !k.is_empty() {
            let kl = k.to_lowercase();
            let hit = e.key_name.as_deref().unwrap_or("").to_lowercase().contains(&kl)
                || e.key_prefix.as_deref().unwrap_or("").to_lowercase().contains(&kl)
                || e.key_id.as_deref().unwrap_or("").to_lowercase().contains(&kl);
            if !hit {
                return false;
            }
        }
    }
    if let Some(ref q) = f.query {
        if !q.is_empty() {
            let ql = q.to_lowercase();
            let hit = e.model.to_lowercase().contains(&ql)
                || e.username.to_lowercase().contains(&ql)
                || e.key_name.as_deref().unwrap_or("").to_lowercase().contains(&ql)
                || e.key_prefix.as_deref().unwrap_or("").to_lowercase().contains(&ql)
                || e.request_content.to_lowercase().contains(&ql)
                || e.response_content.to_lowercase().contains(&ql);
            if !hit {
                return false;
            }
        }
    }
    true
}

pub fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = s[..end].to_string();
    out.push_str("\n…[truncated]");
    out
}

pub fn push_capped(buf: &mut String, piece: &str, max_bytes: usize) {
    if piece.is_empty() || buf.len() >= max_bytes {
        return;
    }
    let rem = max_bytes - buf.len();
    if piece.len() <= rem {
        buf.push_str(piece);
    } else {
        let mut end = rem;
        while end > 0 && !piece.is_char_boundary(end) {
            end -= 1;
        }
        buf.push_str(&piece[..end]);
    }
}

pub(crate) fn make_preview(s: &str) -> String {
    let clean: String = s
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if clean.chars().count() <= MAX_PREVIEW_CHARS {
        clean
    } else {
        let mut out: String = clean.chars().take(MAX_PREVIEW_CHARS).collect();
        out.push('…');
        out
    }
}

fn format_content_value(v: &Value, out: &mut String) {
    match v {
        Value::String(s) => push_capped(out, s, MAX_CONTENT_BYTES),
        Value::Array(parts) => {
            for (i, part) in parts.iter().enumerate() {
                if i > 0 {
                    push_capped(out, "\n", MAX_CONTENT_BYTES);
                }
                if let Some(t) = part.get("text").and_then(Value::as_str) {
                    push_capped(out, t, MAX_CONTENT_BYTES);
                } else if let Some(kind) = part.get("type").and_then(Value::as_str) {
                    if kind == "image_url" || kind == "image" || kind == "input_image" {
                        push_capped(out, "[image]", MAX_CONTENT_BYTES);
                    } else if kind == "input_audio" || kind == "audio" {
                        push_capped(out, "[audio]", MAX_CONTENT_BYTES);
                    } else if let Some(c) = part.get("content").and_then(Value::as_str) {
                        push_capped(out, c, MAX_CONTENT_BYTES);
                    } else {
                        push_capped(out, &format!("[{kind}]"), MAX_CONTENT_BYTES);
                    }
                }
            }
        }
        Value::Null => {}
        other => push_capped(out, &other.to_string(), MAX_CONTENT_BYTES),
    }
}

pub fn extract_request_content(body: &Value) -> String {
    let mut out = String::new();
    if let Some(sys) = body.get("system") {
        push_capped(&mut out, "[system]\n", MAX_CONTENT_BYTES);
        format_content_value(sys, &mut out);
        push_capped(&mut out, "\n\n", MAX_CONTENT_BYTES);
    }
    if let Some(msgs) = body.get("messages").and_then(Value::as_array) {
        for (i, m) in msgs.iter().enumerate() {
            if out.len() >= MAX_CONTENT_BYTES {
                break;
            }
            if i > 0 {
                push_capped(&mut out, "\n\n", MAX_CONTENT_BYTES);
            }
            let role = m.get("role").and_then(Value::as_str).unwrap_or("message");
            push_capped(&mut out, &format!("[{role}]\n"), MAX_CONTENT_BYTES);
            if let Some(c) = m.get("content") {
                format_content_value(c, &mut out);
            }
            if let Some(tc) = m.get("tool_calls").and_then(Value::as_array) {
                if !tc.is_empty() {
                    push_capped(&mut out, &format!("\n[tool_calls: {}]", tc.len()), MAX_CONTENT_BYTES);
                }
            }
        }
        return truncate_utf8(&out, MAX_CONTENT_BYTES);
    }
    if let Some(prompt) = body.get("prompt") {
        format_content_value(prompt, &mut out);
        return truncate_utf8(&out, MAX_CONTENT_BYTES);
    }
    if let Some(input) = body.get("input") {
        format_content_value(input, &mut out);
        return truncate_utf8(&out, MAX_CONTENT_BYTES);
    }
    if let Some(contents) = body.get("contents").and_then(Value::as_array) {
        for (i, c) in contents.iter().enumerate() {
            if i > 0 {
                push_capped(&mut out, "\n\n", MAX_CONTENT_BYTES);
            }
            let role = c.get("role").and_then(Value::as_str).unwrap_or("user");
            push_capped(&mut out, &format!("[{role}]\n"), MAX_CONTENT_BYTES);
            if let Some(parts) = c.get("parts") {
                format_content_value(parts, &mut out);
            }
        }
        return truncate_utf8(&out, MAX_CONTENT_BYTES);
    }
    truncate_utf8(&body.to_string(), MAX_CONTENT_BYTES)
}

pub fn extract_response_content(body: &Value) -> String {
    if let Some(err) = body.get("error") {
        if !err.is_null() {
            let msg = err
                .get("message")
                .and_then(Value::as_str)
                .map(|s| s.to_string())
                .unwrap_or_else(|| err.to_string());
            return truncate_utf8(&format!("[error] {msg}"), MAX_CONTENT_BYTES);
        }
    }
    if let Some(choices) = body.get("choices").and_then(Value::as_array) {
        if let Some(first) = choices.first() {
            let mut content = String::new();
            let mut reasoning = String::new();
            if let Some(msg) = first.get("message") {
                if let Some(r) = msg.get("reasoning_content").or_else(|| msg.get("reasoning")).and_then(Value::as_str) {
                    push_capped(&mut reasoning, r, MAX_CONTENT_BYTES);
                }
                if let Some(c) = msg.get("content") {
                    format_content_value(c, &mut content);
                }
                if let Some(tc) = msg.get("tool_calls").and_then(Value::as_array) {
                    if !tc.is_empty() {
                        push_capped(&mut content, &format!("\n[tool_calls] {}", Value::Array(tc.clone())), MAX_CONTENT_BYTES);
                    }
                }
            } else if let Some(txt) = first.get("text").and_then(Value::as_str) {
                push_capped(&mut content, txt, MAX_CONTENT_BYTES);
            }
            return combine_response_content(&content, &reasoning);
        }
    }
    if let Some(out_text) = body.get("output_text").and_then(Value::as_str) {
        return truncate_utf8(out_text, MAX_CONTENT_BYTES);
    }
    truncate_utf8(&body.to_string(), MAX_CONTENT_BYTES)
}

#[derive(Debug, Default)]
struct StreamedToolCallSlot {
    id: String,
    kind: String,
    name: String,
    arguments: String,
}

/// Coalesces streamed OpenAI `delta.tool_calls` fragments into complete tool call
/// objects so the request log emits a single `[tool_calls] [...]` block instead of
/// one marker line per SSE chunk.
#[derive(Debug, Default)]
pub struct StreamedToolCallAcc {
    slots: Vec<StreamedToolCallSlot>,
    total_bytes: usize,
}

impl StreamedToolCallAcc {
    pub fn push_deltas(&mut self, deltas: &[Value]) {
        for item in deltas {
            if self.total_bytes >= MAX_CONTENT_BYTES {
                break;
            }
            let idx = item
                .get("index")
                .and_then(Value::as_u64)
                .map(|i| i as usize)
                .unwrap_or(0)
                .min(64);
            if self.slots.len() <= idx {
                self.slots.resize_with(idx + 1, StreamedToolCallSlot::default);
            }
            let slot = &mut self.slots[idx];
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                if !id.is_empty() {
                    self.total_bytes = self.total_bytes.saturating_sub(slot.id.len());
                    slot.id.clear();
                    let rem = MAX_CONTENT_BYTES.saturating_sub(self.total_bytes);
                    if rem > 0 {
                        push_capped(&mut slot.id, id, rem);
                        self.total_bytes += slot.id.len();
                    }
                }
            }
            if let Some(kind) = item.get("type").and_then(Value::as_str) {
                if !kind.is_empty() {
                    self.total_bytes = self.total_bytes.saturating_sub(slot.kind.len());
                    slot.kind.clear();
                    let rem = MAX_CONTENT_BYTES.saturating_sub(self.total_bytes);
                    if rem > 0 {
                        push_capped(&mut slot.kind, kind, rem);
                        self.total_bytes += slot.kind.len();
                    }
                }
            }
            if let Some(func) = item.get("function") {
                if let Some(name) = func.get("name").and_then(Value::as_str) {
                    if !name.is_empty() {
                        let rem = MAX_CONTENT_BYTES.saturating_sub(self.total_bytes);
                        if rem > 0 {
                            let before = slot.name.len();
                            push_capped(&mut slot.name, name, before + rem);
                            self.total_bytes += slot.name.len() - before;
                        }
                    }
                }
                if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                    let rem = MAX_CONTENT_BYTES.saturating_sub(self.total_bytes);
                    if rem > 0 {
                        let before = slot.arguments.len();
                        push_capped(&mut slot.arguments, args, before + rem);
                        self.total_bytes += slot.arguments.len() - before;
                    }
                }
            }
        }
    }

    pub fn flush_into(&self, content: &mut String) {
        let assembled: Vec<Value> = self
            .slots
            .iter()
            .filter(|s| !s.id.is_empty() || !s.name.is_empty() || !s.arguments.is_empty())
            .map(|s| {
                serde_json::json!({
                    "id": s.id,
                    "type": if s.kind.is_empty() { "function" } else { s.kind.as_str() },
                    "function": {
                        "name": s.name,
                        "arguments": s.arguments,
                    }
                })
            })
            .collect();
        if assembled.is_empty() {
            return;
        }
        if !content.is_empty() && !content.ends_with('\n') {
            push_capped(content, "\n", MAX_CONTENT_BYTES);
        }
        push_capped(content, "[tool_calls] ", MAX_CONTENT_BYTES);
        push_capped(
            content,
            &serde_json::to_string(&Value::Array(assembled)).unwrap_or_default(),
            MAX_CONTENT_BYTES,
        );
        push_capped(content, "\n", MAX_CONTENT_BYTES);
    }
}

pub fn append_sse_delta(
    content: &mut String,
    reasoning: &mut String,
    tool_calls: &mut StreamedToolCallAcc,
    val: &Value,
) {
    if let Some(err) = val.get("error") {
        if !err.is_null() {
            let msg = err
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("stream error");
            push_capped(content, &format!("\n[error] {msg}"), MAX_CONTENT_BYTES);
            return;
        }
    }
    if let Some(choices) = val.get("choices").and_then(Value::as_array) {
        if let Some(first) = choices.first() {
            if let Some(delta) = first.get("delta") {
                if let Some(r) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(Value::as_str)
                {
                    push_capped(reasoning, r, MAX_CONTENT_BYTES);
                }
                if let Some(c) = delta.get("content").and_then(Value::as_str) {
                    push_capped(content, c, MAX_CONTENT_BYTES);
                }
                if let Some(tc) = delta.get("tool_calls").and_then(Value::as_array) {
                    if !tc.is_empty() {
                        tool_calls.push_deltas(tc);
                    }
                }
            } else if let Some(txt) = first.get("text").and_then(Value::as_str) {
                push_capped(content, txt, MAX_CONTENT_BYTES);
            }
        }
    }
}

pub fn combine_response_content(content: &str, reasoning: &str) -> String {
    if reasoning.is_empty() {
        truncate_utf8(content, MAX_CONTENT_BYTES)
    } else if content.is_empty() {
        truncate_utf8(&format!("[reasoning]\n{reasoning}"), MAX_CONTENT_BYTES)
    } else {
        // Reserve at least half the budget for [response] so long CoT never starves the final answer.
        const OVERHEAD: usize = "[reasoning]


[response]
".len() + 32;
        let total = MAX_CONTENT_BYTES.saturating_sub(OVERHEAD);
        let resp_reserved = content.len().min(total / 2);
        let reas_cap = total.saturating_sub(resp_reserved);
        let reas_trunc = truncate_utf8(reasoning, reas_cap);
        let resp_cap = total.saturating_sub(reas_trunc.len()).max(resp_reserved);
        let resp_trunc = truncate_utf8(content, resp_cap);
        format!("[reasoning]\n{reas_trunc}\n\n[response]\n{resp_trunc}")
    }
}

pub struct RequestLogGuard {
    tracker: Arc<RequestLogTracker>,
    id: Option<String>,
    started_at: std::time::Instant,
}

impl RequestLogGuard {
    pub fn start(tracker: Arc<RequestLogTracker>, entry: RequestLogEntry) -> Self {
        let id = tracker.start(entry);
        Self {
            tracker,
            id: Some(id),
            started_at: std::time::Instant::now(),
        }
    }

    pub fn set_node(&self, node: &str) {
        if let Some(ref id) = self.id {
            self.tracker.update_node(id, node);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finish(
        mut self,
        http_status: i64,
        error: bool,
        prompt_tokens: i64,
        completion_tokens: i64,
        latency_ms: f64,
        response_content: String,
        finished_at: f64,
    ) {
        if let Some(id) = self.id.take() {
            self.tracker.finish(
                &id,
                http_status,
                error,
                prompt_tokens,
                completion_tokens,
                latency_ms,
                response_content,
                finished_at,
            );
        }
    }

    pub fn finish_error(mut self, http_status: i64, response_content: String) {
        if let Some(id) = self.id.take() {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs_f64())
                .unwrap_or(0.0);
            self.tracker.finish(
                &id,
                http_status,
                true,
                0,
                0,
                self.started_at.elapsed().as_secs_f64() * 1000.0,
                response_content,
                now,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finish_aborted(
        mut self,
        http_status: i64,
        prompt_tokens: i64,
        completion_tokens: i64,
        latency_ms: f64,
        response_content: String,
        finished_at: f64,
    ) {
        if let Some(id) = self.id.take() {
            self.tracker.finish_with_status(
                &id,
                "aborted",
                http_status,
                prompt_tokens,
                completion_tokens,
                latency_ms,
                response_content,
                finished_at,
            );
        }
    }
}

impl Drop for RequestLogGuard {
    fn drop(&mut self) {
        if let Some(id) = self.id.take() {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs_f64())
                .unwrap_or(0.0);
            self.tracker.finish(
                &id,
                500,
                true,
                0,
                0,
                self.started_at.elapsed().as_secs_f64() * 1000.0,
                "[aborted or failed]".to_string(),
                now,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::AccessStore;

    fn sample_entry(id: &str, model: &str, user: &str, status: &str, req: &str, resp: &str, ts: f64) -> RequestLogEntry {
        RequestLogEntry {
            id: id.into(),
            created_at: ts,
            finished_at: Some(ts + 0.1),
            status: status.into(),
            http_status: Some(if status == "ok" { 200 } else { 499 }),
            user_id: format!("usr_{user}"),
            username: user.into(),
            key_id: Some("key_1".into()),
            key_name: Some("dev_key%1".into()),
            key_prefix: Some("zk_live_".into()),
            auth_method: "api_key".into(),
            endpoint: "/v1/chat/completions".into(),
            model: model.into(),
            node: Some("dgx".into()),
            stream: true,
            prompt_tokens: 10,
            completion_tokens: 5,
            latency_ms: 42.0,
            request_content: req.into(),
            response_content: resp.into(),
        }
    }

    #[test]
    fn sql_pushdown_filters_like_escaping_and_byte_lengths() {
        let store = AccessStore::open_in_memory().unwrap();
        let e1 = sample_entry("r1", "qwen4-35b-a3b", "alice", "ok", "hello 100% world", "answer_one", 10.0);
        let e2 = sample_entry("r2", "gemma-4-12b-it", "bob", "aborted", "hello 1000 world", "answer two", 20.0);
        store.insert_request_log(&e1, MAX_DB_ROWS).unwrap();
        store.insert_request_log(&e2, MAX_DB_ROWS).unwrap();

        // Literal % must not match "1000"
        let rows = store.list_request_logs(&RequestLogFilter {
            limit: 50,
            query: Some("100%".into()),
            ..Default::default()
        }).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].id, "r1");
        assert_eq!(rows[0].request_bytes, e1.request_content.len());
        assert_eq!(rows[0].response_bytes, e1.response_content.len());

        // status="all" returns both
        let all = store.list_request_logs(&RequestLogFilter {
            limit: 50,
            status: Some("all".into()),
            ..Default::default()
        }).unwrap();
        assert_eq!(all.len(), 2);

        // status="aborted" returns only r2
        let ab = store.list_request_logs(&RequestLogFilter {
            limit: 50,
            status: Some("aborted".into()),
            ..Default::default()
        }).unwrap();
        assert_eq!(ab.len(), 1);
        assert_eq!(ab[0].id, "r2");
    }

    #[test]
    fn clear_gen_prevents_resurrection() {
        let store = AccessStore::open_in_memory().unwrap();
        let gen_before = store.request_log_clear_gen();
        let _ = store.clear_request_logs().unwrap();
        let stale = sample_entry("stale_1", "qwen4-35b-a3b", "alice", "ok", "q", "a", 10.0);
        let inserted = store.insert_request_log_if_gen(&stale, MAX_DB_ROWS, Some(gen_before)).unwrap();
        assert!(!inserted);
        let rows = store.list_request_logs(&RequestLogFilter { limit: 10, ..Default::default() }).unwrap();
        assert!(rows.is_empty());

        let gen_after = store.request_log_clear_gen();
        let fresh = sample_entry("fresh_1", "qwen4-35b-a3b", "alice", "ok", "q", "a", 11.0);
        let inserted2 = store.insert_request_log_if_gen(&fresh, MAX_DB_ROWS, Some(gen_after)).unwrap();
        assert!(inserted2);
    }

    #[test]
    fn combine_response_content_preserves_response_under_long_reasoning() {
        let long_reasoning = "r".repeat(40_000);
        let combined = combine_response_content("FINAL_ANSWER_42", &long_reasoning);
        assert!(combined.len() <= MAX_CONTENT_BYTES + 64);
        assert!(combined.contains("[reasoning]"));
        assert!(combined.contains("[response]\nFINAL_ANSWER_42"));
    }

    #[test]
    fn guard_finish_error_records_exact_status_and_message() {
        let store = Arc::new(AccessStore::open_in_memory().unwrap());
        let tracker = Arc::new(RequestLogTracker::new(Some(Arc::clone(&store))));
        let mut entry = sample_entry("req_test_audio_400", "muse-glimmer-1.5", "kosal", "running", "[audio]", "", 1000.0);
        entry.finished_at = None;
        entry.http_status = None;
        let g = RequestLogGuard::start(Arc::clone(&tracker), entry);
        g.finish_error(400, "[error] model 'muse-glimmer-1.5' does not support audio input".to_string());
        let row = store.get_request_log("req_test_audio_400").unwrap().expect("logged row");
        assert_eq!(row.status, "error");
        assert_eq!(row.http_status, Some(400));
        assert!(row.response_content.contains("does not support audio input"));
    }

    #[test]
    fn streamed_tool_calls_caps_id_kind_and_name_within_budget() {
        let mut acc = StreamedToolCallAcc::default();
        let huge = "x".repeat(MAX_CONTENT_BYTES * 2);
        acc.push_deltas(&[serde_json::json!({
            "index": 0,
            "id": huge,
            "type": huge,
            "function": { "name": huge, "arguments": huge }
        })]);
        assert!(acc.total_bytes <= MAX_CONTENT_BYTES);
        let slot = &acc.slots[0];
        assert!(slot.id.len() + slot.kind.len() + slot.name.len() + slot.arguments.len() <= MAX_CONTENT_BYTES);
    }

    #[test]
    fn streamed_tool_calls_coalesce_into_single_marker() {
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut acc = StreamedToolCallAcc::default();
        let chunks = [
            serde_json::json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":""}}]}}]}),
            serde_json::json!({"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":\""}}]}}]}),
            serde_json::json!({"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"Phnom Penh\"}"}}]}}]}),
        ];
        for c in &chunks {
            append_sse_delta(&mut content, &mut reasoning, &mut acc, c);
        }
        assert!(content.is_empty(), "should not emit fragmented markers mid-stream");
        acc.flush_into(&mut content);
        assert_eq!(content.matches("[tool_calls] ").count(), 1);
        assert!(content.contains("get_weather"));
        assert!(content.contains("Phnom Penh"));
    }
}
