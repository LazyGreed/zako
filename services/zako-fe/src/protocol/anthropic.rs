use serde_json::{json, Map, Value};

use super::{
    coerce_id, extract_text_blocks, new_id, safe_json_dumps, safe_json_loads, SseEvent,
};

fn map_finish_reason_to_anthropic(finish_reason: Option<&Value>) -> Value {
    let Some(fr) = finish_reason else {
        return Value::Null;
    };
    if fr.is_null() {
        return Value::Null;
    }
    let mapped = match fr.as_str() {
        Some("stop") => "end_turn",
        Some("length") => "max_tokens",
        Some("tool_calls") | Some("function_call") => "tool_use",
        Some("content_filter") => "end_turn",
        _ => "end_turn",
    };
    Value::String(mapped.to_string())
}

fn anthropic_image_block_to_openai(block: &Map<String, Value>) -> Option<Value> {
    let source = block.get("source")?.as_object()?;
    match source.get("type").and_then(Value::as_str) {
        Some("base64") => {
            let data = source.get("data").and_then(Value::as_str)?;
            if data.is_empty() {
                return None;
            }
            let media_type = source
                .get("media_type")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("image/png");
            Some(json!({
                "type": "image_url",
                "image_url": { "url": format!("data:{media_type};base64,{data}") }
            }))
        }
        Some("url") => {
            let url = source.get("url").and_then(Value::as_str)?;
            if url.is_empty() {
                return None;
            }
            Some(json!({
                "type": "image_url",
                "image_url": { "url": url }
            }))
        }
        _ => None,
    }
}

/// Strips Claude Code's per-request attribution header (`x-anthropic-billing-header: ...`)
/// from system prompts so multi-turn agentic loops preserve KV prefix caching.
pub fn strip_claude_code_attribution(text: &str) -> String {
    let mut kept = Vec::new();
    let mut changed = false;
    for line in text.lines() {
        if line
            .trim_start()
            .to_ascii_lowercase()
            .starts_with("x-anthropic-billing-header:")
        {
            changed = true;
            continue;
        }
        kept.push(line);
    }
    if !changed {
        return text.to_string();
    }
    kept.join("\n").trim().to_string()
}

/// Estimates Anthropic `/v1/messages/count_tokens` input token count without loading a tokenizer.
pub fn estimate_anthropic_input_tokens(payload: &Value) -> usize {
    let translated = anthropic_to_openai_request(payload);
    let raw_len = serde_json::to_vec(&translated).map(|v| v.len()).unwrap_or(0);
    crate::router::estimate_prompt_tokens_from_value(&translated, raw_len)
}

/// Translates an Anthropic `/v1/messages` request into OpenAI `/v1/chat/completions` format.
pub fn anthropic_to_openai_request(payload: &Value) -> Value {
    let mut openai_req = Map::new();
    if let Some(model) = payload.get("model") {
        openai_req.insert("model".into(), model.clone());
    }

    let mut messages: Vec<Value> = Vec::new();

    if let Some(system) = payload.get("system").filter(|v| !v.is_null()) {
        let sys_text = strip_claude_code_attribution(&extract_text_blocks(system, &["text"]));
        if !sys_text.is_empty() {
            messages.push(json!({ "role": "system", "content": sys_text }));
        }
    }

    if let Some(raw_msgs) = payload.get("messages").and_then(Value::as_array) {
        for msg in raw_msgs {
            let Some(msg_obj) = msg.as_object() else {
                continue;
            };
            let role = msg_obj
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("user");
            let content = msg_obj.get("content");

            if let Some(Value::String(text)) = content {
                messages.push(json!({ "role": role, "content": text }));
                continue;
            }

            let Some(Value::Array(blocks)) = content else {
                messages.push(json!({ "role": role, "content": "" }));
                continue;
            };

            if role == "assistant" {
                let mut text_parts: Vec<String> = Vec::new();
                let mut thinking_parts: Vec<String> = Vec::new();
                let mut tool_calls: Vec<Value> = Vec::new();

                for block in blocks {
                    let Some(b) = block.as_object() else {
                        continue;
                    };
                    match b.get("type").and_then(Value::as_str) {
                        Some("text") => {
                            if let Some(t) = b.get("text").and_then(Value::as_str) {
                                text_parts.push(t.to_string());
                            }
                        }
                        Some("thinking") => {
                            if let Some(th) = b.get("thinking").and_then(Value::as_str) {
                                thinking_parts.push(th.to_string());
                            }
                        }
                        Some("tool_use") => {
                            let id = b
                                .get("id")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                                .map(str::to_string)
                                .unwrap_or_else(|| new_id("call"));
                            let name = b.get("name").and_then(Value::as_str).unwrap_or("");
                            let args = safe_json_dumps(b.get("input"));
                            tool_calls.push(json!({
                                "id": id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": args
                                }
                            }));
                        }
                        _ => {}
                    }
                }

                let mut out_msg = Map::new();
                out_msg.insert("role".into(), json!("assistant"));
                let out_content = if !text_parts.is_empty() {
                    Value::String(text_parts.join("\n"))
                } else if !tool_calls.is_empty() {
                    Value::Null
                } else {
                    Value::String(String::new())
                };
                out_msg.insert("content".into(), out_content);
                if !thinking_parts.is_empty() {
                    out_msg.insert("reasoning_content".into(), json!(thinking_parts.join("\n")));
                }
                if !tool_calls.is_empty() {
                    out_msg.insert("tool_calls".into(), Value::Array(tool_calls));
                }
                messages.push(Value::Object(out_msg));
            } else {
                let mut user_text_parts: Vec<String> = Vec::new();
                let mut user_blocks: Vec<Value> = Vec::new();
                let mut has_multimodal = false;
                let mut tool_messages: Vec<Value> = Vec::new();

                for block in blocks {
                    let Some(b) = block.as_object() else {
                        continue;
                    };
                    match b.get("type").and_then(Value::as_str) {
                        Some("tool_result") => {
                            let tc = b.get("content");
                            let content_str = match tc {
                                Some(Value::Array(_)) => {
                                    extract_text_blocks(tc.unwrap(), &["text"])
                                }
                                Some(Value::String(s)) => s.clone(),
                                other => safe_json_dumps(other),
                            };
                            tool_messages.push(json!({
                                "role": "tool",
                                "tool_call_id": b.get("tool_use_id").and_then(Value::as_str).unwrap_or(""),
                                "content": content_str
                            }));
                        }
                        Some("text") => {
                            if let Some(t) = b.get("text").and_then(Value::as_str) {
                                user_text_parts.push(t.to_string());
                                user_blocks.push(json!({ "type": "text", "text": t }));
                            }
                        }
                        Some("image") => {
                            if let Some(converted) = anthropic_image_block_to_openai(b) {
                                has_multimodal = true;
                                user_blocks.push(converted);
                            }
                        }
                        Some("image_url") => {
                            if let Some(img_obj) = b.get("image_url").and_then(Value::as_object) {
                                if img_obj.get("url").and_then(Value::as_str).is_some() {
                                    has_multimodal = true;
                                    user_blocks.push(json!({
                                        "type": "image_url",
                                        "image_url": Value::Object(img_obj.clone())
                                    }));
                                }
                            }
                        }
                        Some("input_audio") => {
                            let audio_obj = b
                                .get("input_audio")
                                .and_then(Value::as_object)
                                .unwrap_or(b);
                            if let Some(data) = audio_obj
                                .get("data")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                            {
                                has_multimodal = true;
                                let fmt = audio_obj
                                    .get("format")
                                    .and_then(Value::as_str)
                                    .map(|s| s.trim().to_ascii_lowercase())
                                    .filter(|s| !s.is_empty())
                                    .unwrap_or_else(|| "wav".to_string());
                                user_blocks.push(json!({
                                    "type": "input_audio",
                                    "input_audio": { "data": data, "format": fmt }
                                }));
                            }
                        }
                        _ => {}
                    }
                }

                messages.extend(tool_messages.iter().cloned());
                if has_multimodal {
                    messages.push(json!({ "role": role, "content": user_blocks }));
                } else if !user_text_parts.is_empty() || tool_messages.is_empty() {
                    messages.push(json!({ "role": role, "content": user_text_parts.join("\n") }));
                }
            }
        }
    }

    openai_req.insert("messages".into(), Value::Array(messages));

    if let Some(v) = payload.get("max_tokens").filter(|v| !v.is_null()) {
        // Anthropic cache-warm pings send max_tokens=0; normalize to 1 so workers never 400.
        if v.as_u64() == Some(0) || v.as_i64() == Some(0) {
            openai_req.insert("max_tokens".into(), json!(1));
        } else {
            openai_req.insert("max_tokens".into(), v.clone());
        }
    }
    if let Some(v) = payload.get("temperature").filter(|v| !v.is_null()) {
        openai_req.insert("temperature".into(), v.clone());
    }
    if let Some(v) = payload.get("top_p").filter(|v| !v.is_null()) {
        openai_req.insert("top_p".into(), v.clone());
    }
    if let Some(stops) = payload
        .get("stop_sequences")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
    {
        openai_req.insert("stop".into(), Value::Array(stops.clone()));
    }
    if let Some(stream) = payload.get("stream") {
        openai_req.insert("stream".into(), json!(stream.as_bool().unwrap_or(false)));
    }

    if let Some(tools) = payload
        .get("tools")
        .and_then(Value::as_array)
        .filter(|t| !t.is_empty())
    {
        let mut openai_tools = Vec::new();
        for tool in tools {
            let Some(t) = tool.as_object() else {
                continue;
            };
            if t.get("type").and_then(Value::as_str) == Some("function")
                && t.get("function").is_some_and(Value::is_object)
            {
                openai_tools.push(tool.clone());
            } else {
                let mut fn_def = Map::new();
                fn_def.insert(
                    "name".into(),
                    json!(t.get("name").and_then(Value::as_str).unwrap_or("")),
                );
                fn_def.insert(
                    "parameters".into(),
                    t.get("input_schema")
                        .filter(|v| !v.is_null())
                        .cloned()
                        .unwrap_or_else(|| json!({ "type": "object", "properties": {} })),
                );
                if let Some(desc) = t.get("description").filter(|v| !v.is_null()) {
                    fn_def.insert("description".into(), desc.clone());
                }
                openai_tools.push(json!({ "type": "function", "function": fn_def }));
            }
        }
        if !openai_tools.is_empty() {
            openai_req.insert("tools".into(), Value::Array(openai_tools));
        }
    }

    if let Some(tc) = payload.get("tool_choice") {
        match tc {
            Value::String(s) => {
                openai_req.insert("tool_choice".into(), Value::String(s.clone()));
            }
            Value::Object(map) => match map.get("type").and_then(Value::as_str) {
                Some("auto") => {
                    openai_req.insert("tool_choice".into(), json!("auto"));
                }
                Some("any") => {
                    openai_req.insert("tool_choice".into(), json!("required"));
                }
                Some("none") => {
                    openai_req.insert("tool_choice".into(), json!("none"));
                }
                Some("tool") => {
                    if let Some(name) = map.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                        openai_req.insert(
                            "tool_choice".into(),
                            json!({ "type": "function", "function": { "name": name } }),
                        );
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }

    if let Some(thinking) = payload.get("thinking") {
        openai_req.insert("thinking".into(), thinking.clone());
    }
    if let Some(effort) = payload
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            payload
                .get("output_config")
                .and_then(|v| v.get("effort"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
        })
    {
        openai_req.insert("reasoning_effort".into(), json!(effort));
    }

    Value::Object(openai_req)
}

/// Translates an OpenAI `/v1/chat/completions` response into Anthropic `/v1/messages` format.
pub fn openai_to_anthropic_response(resp: &Value, requested_model: Option<&str>) -> Value {
    let choice = resp
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(Value::as_object);
    let message = choice
        .and_then(|c| c.get("message"))
        .and_then(Value::as_object);

    let mut content_blocks: Vec<Value> = Vec::new();

    if let Some(msg) = message {
        if let Some(reasoning) = msg
            .get("reasoning_content")
            .or_else(|| msg.get("reasoning"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            content_blocks.push(json!({ "type": "thinking", "thinking": reasoning }));
        }

        if let Some(content) = msg.get("content") {
            match content {
                Value::String(s) if !s.is_empty() => {
                    content_blocks.push(json!({ "type": "text", "text": s }));
                }
                Value::Array(_) => {
                    let extracted = extract_text_blocks(content, &["text"]);
                    if !extracted.is_empty() {
                        content_blocks.push(json!({ "type": "text", "text": extracted }));
                    }
                }
                _ => {}
            }
        }

        if let Some(tool_calls) = msg.get("tool_calls").and_then(Value::as_array) {
            for tc in tool_calls {
                let Some(tc_obj) = tc.as_object() else {
                    continue;
                };
                let fn_obj = tc_obj.get("function").and_then(Value::as_object);
                let id = tc_obj
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| new_id("toolu"));
                let name = fn_obj
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let input = safe_json_loads(fn_obj.and_then(|f| f.get("arguments")));
                content_blocks.push(json!({
                    "type": "tool_use",
                    "id": id,
                    "name": name,
                    "input": input
                }));
            }
        }
    }
    if content_blocks.is_empty() {
        content_blocks.push(json!({ "type": "text", "text": "" }));
    }

    let usage = resp.get("usage").and_then(Value::as_object);
    let input_tokens = usage
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let output_tokens = usage
        .and_then(|u| u.get("completion_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(0);

    let model = requested_model
        .or_else(|| resp.get("model").and_then(Value::as_str))
        .unwrap_or("");

    json!({
        "id": coerce_id(resp.get("id"), "msg"),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content_blocks,
        "stop_reason": map_finish_reason_to_anthropic(choice.and_then(|c| c.get("finish_reason"))),
        "stop_sequence": Value::Null,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens
        }
    })
}

/// Stateful translator from OpenAI chat SSE chunks to Anthropic Messages SSE events.
pub struct AnthropicStreamTranslator {
    requested_model: Option<String>,
    message_id: Option<String>,
    model: String,
    started: bool,
    finished: bool,
    next_block_index: usize,
    active_block_index: Option<usize>,
    active_block_type: Option<&'static str>,
    active_tool_index: Option<usize>,
    stop_reason: Option<String>,
    input_tokens: i64,
    output_tokens: i64,
}

impl AnthropicStreamTranslator {
    pub fn new(requested_model: Option<String>, message_id: Option<String>) -> Self {
        let model = requested_model.clone().unwrap_or_default();
        Self {
            requested_model,
            message_id,
            model,
            started: false,
            finished: false,
            next_block_index: 0,
            active_block_index: None,
            active_block_type: None,
            active_tool_index: None,
            stop_reason: None,
            input_tokens: 0,
            output_tokens: 0,
        }
    }

    fn ensure_started(&mut self, events: &mut Vec<SseEvent>, chunk: Option<&Value>) {
        if self.started {
            return;
        }
        self.started = true;
        if self.message_id.is_none() {
            self.message_id = Some(coerce_id(chunk.and_then(|c| c.get("id")), "msg"));
        }
        if self.model.is_empty() {
            self.model = self
                .requested_model
                .clone()
                .or_else(|| {
                    chunk
                        .and_then(|c| c.get("model"))
                        .and_then(Value::as_str)
                        .map(str::to_string)
                })
                .unwrap_or_default();
        }
        events.push(SseEvent::named(
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "id": self.message_id.as_deref().unwrap_or(""),
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": {
                        "input_tokens": self.input_tokens,
                        "output_tokens": 0
                    }
                }
            }),
        ));
    }

    fn close_active_block(&mut self, events: &mut Vec<SseEvent>) {
        if self.active_block_type.is_none() {
            return;
        }
        if let Some(idx) = self.active_block_index {
            events.push(SseEvent::named(
                "content_block_stop",
                json!({
                    "type": "content_block_stop",
                    "index": idx
                }),
            ));
        }
        self.active_block_type = None;
        self.active_block_index = None;
        self.active_tool_index = None;
    }

    fn start_block(
        &mut self,
        events: &mut Vec<SseEvent>,
        block_type: &'static str,
        content_block: Value,
    ) -> usize {
        self.close_active_block(events);
        let idx = self.next_block_index;
        self.next_block_index += 1;
        self.active_block_index = Some(idx);
        self.active_block_type = Some(block_type);
        events.push(SseEvent::named(
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": idx,
                "content_block": content_block
            }),
        ));
        idx
    }

    pub fn feed_chunk(&mut self, chunk: &Value) -> Vec<SseEvent> {
        if self.finished || !chunk.is_object() {
            return Vec::new();
        }
        if let Some(err) = chunk.get("error").filter(|v| !v.is_null()) {
            self.finished = true;
            let msg = err
                .get("message")
                .and_then(Value::as_str)
                .or_else(|| err.as_str())
                .unwrap_or("upstream error");
            let err_type = err
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("api_error");
            return vec![SseEvent::named(
                "error",
                json!({
                    "type": "error",
                    "error": {
                        "type": err_type,
                        "message": msg
                    }
                }),
            )];
        }
        let mut events = Vec::new();

        if let Some(usage) = chunk.get("usage").and_then(Value::as_object) {
            if let Some(pt) = usage.get("prompt_tokens").and_then(Value::as_i64) {
                self.input_tokens = pt;
            }
            if let Some(ct) = usage.get("completion_tokens").and_then(Value::as_i64) {
                self.output_tokens = ct;
            }
        }

        self.ensure_started(&mut events, Some(chunk));

        let Some(choice) = chunk
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
            .and_then(Value::as_object)
        else {
            return events;
        };

        let delta = choice.get("delta").and_then(Value::as_object);

        if let Some(delta) = delta {
            if let Some(reasoning) = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                if self.active_block_type != Some("thinking") {
                    self.start_block(
                        &mut events,
                        "thinking",
                        json!({ "type": "thinking", "thinking": "" }),
                    );
                }
                events.push(SseEvent::named(
                    "content_block_delta",
                    json!({
                        "type": "content_block_delta",
                        "index": self.active_block_index.unwrap_or(0),
                        "delta": {
                            "type": "thinking_delta",
                            "thinking": reasoning
                        }
                    }),
                ));
            }

            if let Some(text) = delta
                .get("content")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                if self.active_block_type != Some("text") {
                    self.start_block(&mut events, "text", json!({ "type": "text", "text": "" }));
                }
                events.push(SseEvent::named(
                    "content_block_delta",
                    json!({
                        "type": "content_block_delta",
                        "index": self.active_block_index.unwrap_or(0),
                        "delta": {
                            "type": "text_delta",
                            "text": text
                        }
                    }),
                ));
            }

            if let Some(tool_calls) = delta.get("tool_calls").and_then(Value::as_array) {
                for tc_delta in tool_calls {
                    let Some(tc_obj) = tc_delta.as_object() else {
                        continue;
                    };
                    let tc_idx = tc_obj
                        .get("index")
                        .and_then(Value::as_u64)
                        .unwrap_or(0) as usize;
                    let fn_obj = tc_obj.get("function").and_then(Value::as_object);
                    if self.active_block_type != Some("tool_use")
                        || self.active_tool_index != Some(tc_idx)
                    {
                        let tc_id = tc_obj
                            .get("id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string)
                            .unwrap_or_else(|| new_id("toolu"));
                        let tc_name = fn_obj
                            .and_then(|f| f.get("name"))
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        self.start_block(
                            &mut events,
                            "tool_use",
                            json!({
                                "type": "tool_use",
                                "id": tc_id,
                                "name": tc_name,
                                "input": {}
                            }),
                        );
                        self.active_tool_index = Some(tc_idx);
                    }
                    if let Some(args_part) = fn_obj
                        .and_then(|f| f.get("arguments"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        events.push(SseEvent::named(
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": self.active_block_index.unwrap_or(0),
                                "delta": {
                                    "type": "input_json_delta",
                                    "partial_json": args_part
                                }
                            }),
                        ));
                    }
                }
            }
        }

        if let Some(fr) = choice.get("finish_reason").filter(|v| !v.is_null()) {
            if let Some(mapped) = map_finish_reason_to_anthropic(Some(fr)).as_str() {
                self.stop_reason = Some(mapped.to_string());
            }
        }

        events
    }

    pub fn finish(&mut self) -> Vec<SseEvent> {
        if self.finished {
            return Vec::new();
        }
        self.finished = true;
        let mut events = Vec::new();
        self.ensure_started(&mut events, None);
        if self.next_block_index == 0 {
            self.start_block(&mut events, "text", json!({ "type": "text", "text": "" }));
        }
        self.close_active_block(&mut events);
        events.push(SseEvent::named(
            "message_delta",
            json!({
                "type": "message_delta",
                "delta": {
                    "stop_reason": self.stop_reason.as_deref().unwrap_or("end_turn"),
                    "stop_sequence": Value::Null
                },
                "usage": {
                    "output_tokens": self.output_tokens
                }
            }),
        ));
        events.push(SseEvent::named(
            "message_stop",
            json!({ "type": "message_stop" }),
        ));
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anthropic_request_translates_multimodal_thinking_and_tools() {
        let req = json!({
            "model": "qwen4-35b-a3b",
            "system": [{"type": "text", "text": "Be brief."}],
            "max_tokens": 256,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is in this image?"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJD"}}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Let me look."},
                        {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "cat"}}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "found"}
                    ]
                }
            ],
            "tools": [{"name": "lookup", "description": "Search", "input_schema": {"type": "object"}}],
            "tool_choice": {"type": "any"}
        });

        let out = anthropic_to_openai_request(&req);
        assert_eq!(out["model"], "qwen4-35b-a3b");
        assert_eq!(out["messages"][0]["role"], "system");
        assert_eq!(
            out["messages"][1]["content"][1]["image_url"]["url"],
            "data:image/jpeg;base64,QUJD"
        );
        assert_eq!(out["messages"][2]["reasoning_content"], "Let me look.");
        assert_eq!(out["messages"][2]["tool_calls"][0]["id"], "toolu_1");
        assert_eq!(out["messages"][3]["role"], "tool");
        assert_eq!(out["messages"][3]["tool_call_id"], "toolu_1");
        assert_eq!(out["tool_choice"], "required");
    }

    #[test]
    fn claude_code_attribution_stripped_and_zero_max_tokens_clamped() {
        let req = json!({
            "model": "qwen4-35b-a3b",
            "system": [
                {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=abc123;"},
                {"type": "text", "text": "You are a concise coding assistant."}
            ],
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 0
        });
        let out = anthropic_to_openai_request(&req);
        assert_eq!(
            out["messages"][0]["content"],
            "You are a concise coding assistant."
        );
        assert_eq!(out["max_tokens"], 1);
        assert!(estimate_anthropic_input_tokens(&req) > 0);
    }

    #[test]
    fn anthropic_response_coalesces_reasoning_field() {
        let resp = json!({
            "id": "chatcmpl-1",
            "model": "qwen4-35b-a3b",
            "choices": [{
                "message": {"role": "assistant", "reasoning": "plan", "content": "done"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}
        });
        let out = openai_to_anthropic_response(&resp, None);
        assert_eq!(out["content"][0]["type"], "thinking");
        assert_eq!(out["content"][0]["thinking"], "plan");
        assert_eq!(out["content"][1]["text"], "done");
    }

    #[test]
    fn anthropic_stream_emits_thinking_text_and_tool_use_blocks() {
        let mut tr = AnthropicStreamTranslator::new(Some("qwen4-35b-a3b".into()), None);
        let mut all = Vec::new();
        all.extend(tr.feed_chunk(&json!({
            "id": "chatcmpl-123",
            "model": "qwen4-35b-a3b",
            "choices": [{"delta": {"reasoning_content": "step 1"}}]
        })));
        all.extend(tr.feed_chunk(&json!({
            "choices": [{"delta": {"content": "Hello"}}]
        })));
        all.extend(tr.feed_chunk(&json!({
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_1",
                        "function": {"name": "calc", "arguments": "{\"x\":1}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 12, "completion_tokens": 7}
        })));
        all.extend(tr.finish());

        let names: Vec<&str> = all
            .iter()
            .filter_map(|e| e.event.as_deref())
            .collect();
        assert_eq!(
            names,
            vec![
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
        assert_eq!(all[all.len() - 2].data["delta"]["stop_reason"], "tool_use");
        assert_eq!(all[all.len() - 2].data["usage"]["output_tokens"], 7);
    }

    #[test]
    fn anthropic_request_forwards_thinking_and_effort() {
        let req = json!({
            "model": "qwen4-35b-a3b",
            "max_tokens": 2048,
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "output_config": {"effort": "low"}
        });
        let out = anthropic_to_openai_request(&req);
        assert_eq!(out["thinking"]["type"], "enabled");
        assert_eq!(out["thinking"]["budget_tokens"], 1024);
        assert_eq!(out["reasoning_effort"], "low");

        let req2 = json!({
            "model": "qwen4-35b-a3b",
            "max_tokens": 2048,
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "medium",
            "output_config": {"effort": "high"}
        });
        let out2 = anthropic_to_openai_request(&req2);
        assert_eq!(out2["reasoning_effort"], "medium");
    }

    #[test]
    fn anthropic_response_emits_empty_text_block_when_content_empty() {
        let resp = json!({
            "id": "chatcmpl-mt0",
            "model": "muse-glimmer-1.5",
            "choices": [{
                "message": {"role": "assistant", "content": ""},
                "finish_reason": "length"
            }],
            "usage": {"prompt_tokens": 8, "completion_tokens": 1}
        });
        let out = openai_to_anthropic_response(&resp, None);
        assert_eq!(out["content"], json!([{"type": "text", "text": ""}]));
        assert_eq!(out["stop_reason"], "max_tokens");
        assert_eq!(out["usage"]["output_tokens"], 1);
    }

    #[test]
    fn anthropic_stream_emits_empty_text_block_when_no_deltas() {
        let mut tr = AnthropicStreamTranslator::new(Some("muse-glimmer-1.5".into()), None);
        let mut all = Vec::new();
        all.extend(tr.feed_chunk(&json!({
            "id": "chatcmpl-mt0",
            "model": "muse-glimmer-1.5",
            "choices": [{"delta": {"content": ""}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 8, "completion_tokens": 1}
        })));
        all.extend(tr.finish());

        let names: Vec<&str> = all.iter().filter_map(|e| e.event.as_deref()).collect();
        assert_eq!(
            names,
            vec![
                "message_start",
                "content_block_start",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
        assert_eq!(all[1].data["index"], 0);
        assert_eq!(all[1].data["content_block"], json!({"type": "text", "text": ""}));
        assert_eq!(all[3].data["delta"]["stop_reason"], "max_tokens");
        assert_eq!(all[3].data["usage"]["output_tokens"], 1);
    }
}
