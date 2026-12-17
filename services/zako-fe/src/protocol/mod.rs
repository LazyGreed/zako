pub mod anthropic;
pub mod audio;
pub mod gemini;
pub mod responses;

use rand::RngCore;
use serde_json::{json, Value};

#[derive(Debug, Clone, PartialEq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: Value,
}

impl SseEvent {
    pub fn named(event: impl Into<String>, data: Value) -> Self {
        Self {
            event: Some(event.into()),
            data,
        }
    }

    pub fn data_only(data: Value) -> Self {
        Self { event: None, data }
    }

    pub fn to_sse_frame(&self) -> String {
        let payload = serde_json::to_string(&self.data).unwrap_or_else(|_| "{}".to_string());
        match &self.event {
            Some(ev) => format!("event: {ev}\ndata: {payload}\n\n"),
            None => format!("data: {payload}\n\n"),
        }
    }
}

pub fn new_id(prefix: &str) -> String {
    let mut bytes = [0u8; 12];
    rand::thread_rng().fill_bytes(&mut bytes);
    format!("{prefix}_{}", hex::encode(bytes))
}

pub fn coerce_id(raw_id: Option<&Value>, prefix: &str) -> String {
    if let Some(s) = raw_id.and_then(Value::as_str).filter(|s| !s.is_empty()) {
        let with_underscore = format!("{prefix}_");
        if s.starts_with(&with_underscore) {
            return s.to_string();
        }
        if let Some(stripped) = s.strip_prefix("chatcmpl-") {
            return format!("{prefix}_{stripped}");
        }
        return format!("{prefix}_{s}");
    }
    new_id(prefix)
}

pub fn safe_json_loads(raw: Option<&Value>) -> Value {
    let Some(val) = raw else {
        return json!({});
    };
    if val.is_object() {
        return val.clone();
    }
    let Some(s) = val.as_str() else {
        return json!({});
    };
    if s.trim().is_empty() {
        return json!({});
    }
    match serde_json::from_str::<Value>(s) {
        Ok(Value::Object(map)) => Value::Object(map),
        Ok(other) => json!({ "value": other }),
        Err(_) => json!({ "raw": s }),
    }
}

pub fn safe_json_dumps(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(s)) => s.clone(),
        Some(v) if !v.is_null() => serde_json::to_string(v).unwrap_or_else(|_| "{}".to_string()),
        _ => "{}".to_string(),
    }
}

pub fn audio_format_from_mime(mime_type: &str) -> String {
    let mt = mime_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if let Some(sub) = mt.strip_prefix("audio/") {
        match sub {
            "mpeg" => "mp3".to_string(),
            "x-wav" => "wav".to_string(),
            "" => "wav".to_string(),
            other => other.to_string(),
        }
    } else {
        "wav".to_string()
    }
}

pub fn extract_text_blocks(content: &Value, text_types: &[&str]) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            let mut parts = Vec::new();
            for item in items {
                match item {
                    Value::String(s) => parts.push(s.clone()),
                    Value::Object(map) => {
                        let item_type = map.get("type").and_then(Value::as_str);
                        let matched = match item_type {
                            Some(t) => text_types.contains(&t),
                            None => map.contains_key("text"),
                        };
                        if matched {
                            if let Some(text) = map.get("text").and_then(Value::as_str) {
                                parts.push(text.to_string());
                            }
                        }
                    }
                    _ => {}
                }
            }
            parts.join("\n")
        }
        _ => String::new(),
    }
}

pub fn unix_now_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}
