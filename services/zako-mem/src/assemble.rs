use serde_json::{json, Value};

use crate::types::{RecalledItem, Zone};

/// Formats recalled items deterministically by `(trust DESC, pinned DESC, id ASC)`.
pub fn format_memory_block(items: &[RecalledItem]) -> String {
    let mut sorted: Vec<&RecalledItem> = items.iter().collect();
    sorted.sort_by(|a, b| {
        b.record
            .trust
            .cmp(&a.record.trust)
            .then_with(|| b.record.pinned.cmp(&a.record.pinned))
            .then_with(|| a.record.id.cmp(&b.record.id))
    });
    let mut out = String::from("[zako-mem]\n");
    for item in sorted {
        let label = if item.record.zone == Zone::ACommit {
            "A_commit"
        } else {
            item.record.trust.tag()
        };
        out.push_str("- [");
        out.push_str(label);
        out.push_str("] ");
        out.push_str(item.record.text.trim());
        out.push('\n');
    }
    out
}

/// Extracts the latest user message text from an OpenAI-format chat payload.
pub fn extract_latest_user_query(oai: &Value) -> Option<String> {
    let msgs = oai.get("messages")?.as_array()?;
    for msg in msgs.iter().rev() {
        if msg.get("role").and_then(Value::as_str) == Some("user") {
            if let Some(s) = msg.get("content").and_then(Value::as_str) {
                let t = s.trim();
                if !t.is_empty() {
                    return Some(t.to_owned());
                }
            } else if let Some(arr) = msg.get("content").and_then(Value::as_array) {
                let joined: Vec<&str> = arr
                    .iter()
                    .filter_map(|part| {
                        if part.get("type").and_then(Value::as_str) == Some("text") {
                            part.get("text").and_then(Value::as_str)
                        } else {
                            None
                        }
                    })
                    .collect();
                let s = joined.join("\n");
                if !s.trim().is_empty() {
                    return Some(s);
                }
            }
        }
    }
    None
}

/// KV-prefix-safe injector: never mutates `messages[0]` (static system prompt).
/// Inserts a single synthetic `[zako-mem]` system message immediately before the
/// final `user` message. Returns `true` only if `oai` was mutated.
pub fn inject_into_openai_value(oai: &mut Value, items: &[RecalledItem]) -> bool {
    if items.is_empty() {
        return false;
    }
    let Some(msgs) = oai.get_mut("messages").and_then(Value::as_array_mut) else {
        return false;
    };
    let Some(last_user_idx) = msgs
        .iter()
        .rposition(|m| m.get("role").and_then(Value::as_str) == Some("user"))
    else {
        return false;
    };
    let block = format_memory_block(items);
    msgs.insert(
        last_user_idx,
        json!({
            "role": "system",
            "content": block,
        }),
    );
    true
}
