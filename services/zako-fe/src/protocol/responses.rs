use std::collections::BTreeMap;

use serde_json::{json, Map, Value};

use super::{
    coerce_id, extract_text_blocks, new_id, safe_json_dumps, unix_now_secs, SseEvent,
};

fn responses_content_to_openai(raw_content: &Value) -> Value {
    if let Value::String(s) = raw_content {
        return Value::String(s.clone());
    }
    let Some(items) = raw_content.as_array() else {
        return Value::String(String::new());
    };

    let mut text_parts: Vec<String> = Vec::new();
    let mut blocks: Vec<Value> = Vec::new();
    let mut has_multimodal = false;

    for item in items {
        if let Value::String(s) = item {
            text_parts.push(s.clone());
            blocks.push(json!({ "type": "text", "text": s }));
            continue;
        }
        let Some(obj) = item.as_object() else {
            continue;
        };
        let itype = obj.get("type").and_then(Value::as_str);
        match itype {
            Some("input_text") | Some("output_text") | Some("text") => {
                if let Some(t) = obj.get("text").and_then(Value::as_str) {
                    text_parts.push(t.to_string());
                    blocks.push(json!({ "type": "text", "text": t }));
                }
            }
            None if obj.contains_key("text") => {
                if let Some(t) = obj.get("text").and_then(Value::as_str) {
                    text_parts.push(t.to_string());
                    blocks.push(json!({ "type": "text", "text": t }));
                }
            }
            Some("input_image") | Some("image_url") => {
                let (url, detail) = match obj.get("image_url") {
                    Some(Value::Object(img)) => (
                        img.get("url").and_then(Value::as_str),
                        img.get("detail")
                            .or_else(|| obj.get("detail"))
                            .and_then(Value::as_str),
                    ),
                    Some(Value::String(u)) => {
                        (Some(u.as_str()), obj.get("detail").and_then(Value::as_str))
                    }
                    _ => (
                        obj.get("url").and_then(Value::as_str),
                        obj.get("detail").and_then(Value::as_str),
                    ),
                };
                if let Some(u) = url.filter(|s| !s.is_empty()) {
                    has_multimodal = true;
                    let mut img_obj = Map::new();
                    img_obj.insert("url".into(), json!(u));
                    if let Some(d) = detail.filter(|s| !s.is_empty()) {
                        img_obj.insert("detail".into(), json!(d));
                    }
                    blocks.push(json!({ "type": "image_url", "image_url": img_obj }));
                }
            }
            Some("input_audio") => {
                let audio_obj = obj
                    .get("input_audio")
                    .and_then(Value::as_object)
                    .unwrap_or(obj);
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
                    blocks.push(json!({
                        "type": "input_audio",
                        "input_audio": { "data": data, "format": fmt }
                    }));
                }
            }
            _ => {}
        }
    }

    if has_multimodal {
        Value::Array(blocks)
    } else {
        Value::String(text_parts.join("\n"))
    }
}

/// Translates an OpenAI `/v1/responses` request into OpenAI `/v1/chat/completions` format.
pub fn responses_to_openai_request(payload: &Value) -> Value {
    let mut openai_req = Map::new();
    if let Some(model) = payload.get("model") {
        openai_req.insert("model".into(), model.clone());
    }

    let mut messages: Vec<Value> = Vec::new();

    if let Some(inst) = payload
        .get("instructions")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        messages.push(json!({ "role": "system", "content": inst }));
    }

    match payload.get("input") {
        Some(Value::String(s)) => {
            messages.push(json!({ "role": "user", "content": s }));
        }
        Some(Value::Array(items)) => {
            for item in items {
                if let Value::String(s) = item {
                    messages.push(json!({ "role": "user", "content": s }));
                    continue;
                }
                let Some(obj) = item.as_object() else {
                    continue;
                };
                match obj.get("type").and_then(Value::as_str) {
                    Some("function_call") => {
                        let call_id = obj
                            .get("call_id")
                            .or_else(|| obj.get("id"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string)
                            .unwrap_or_else(|| new_id("call"));
                        messages.push(json!({
                            "role": "assistant",
                            "content": Value::Null,
                            "tool_calls": [{
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": obj.get("name").and_then(Value::as_str).unwrap_or(""),
                                    "arguments": safe_json_dumps(obj.get("arguments"))
                                }
                            }]
                        }));
                    }
                    Some("reasoning") => {
                        // Multi-turn Responses clients echo prior reasoning items; skip rather than turning into a user turn.
                        continue;
                    }
                    Some("function_call_output") => {
                        let out_str = match obj.get("output") {
                            Some(Value::String(s)) => s.clone(),
                            other => safe_json_dumps(other),
                        };
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": obj.get("call_id").and_then(Value::as_str).unwrap_or(""),
                            "content": out_str
                        }));
                    }
                    _ => {
                        let raw_role = obj.get("role").and_then(Value::as_str).unwrap_or("user");
                        let role = if raw_role == "developer" {
                            "system"
                        } else {
                            raw_role
                        };
                        let raw_content = obj.get("content").unwrap_or(&Value::Null);
                        let converted = responses_content_to_openai(raw_content);
                        messages.push(json!({ "role": role, "content": converted }));
                    }
                }
            }
        }
        _ => {}
    }

    openai_req.insert("messages".into(), Value::Array(messages));

    if let Some(v) = payload.get("max_output_tokens").filter(|v| !v.is_null()) {
        openai_req.insert("max_tokens".into(), v.clone());
    }
    if let Some(v) = payload.get("temperature").filter(|v| !v.is_null()) {
        openai_req.insert("temperature".into(), v.clone());
    }
    if let Some(v) = payload.get("top_p").filter(|v| !v.is_null()) {
        openai_req.insert("top_p".into(), v.clone());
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
            } else if t.get("type").and_then(Value::as_str) == Some("function")
                || t.contains_key("name")
            {
                let mut fn_def = Map::new();
                fn_def.insert(
                    "name".into(),
                    json!(t.get("name").and_then(Value::as_str).unwrap_or("")),
                );
                fn_def.insert(
                    "parameters".into(),
                    t.get("parameters")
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
            Value::Object(map) => {
                if map.get("type").and_then(Value::as_str) == Some("function") {
                    if let Some(name) = map.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                        openai_req.insert(
                            "tool_choice".into(),
                            json!({ "type": "function", "function": { "name": name } }),
                        );
                    } else {
                        openai_req.insert("tool_choice".into(), tc.clone());
                    }
                } else {
                    openai_req.insert("tool_choice".into(), tc.clone());
                }
            }
            _ => {}
        }
    }

    if let Some(cache_key) = payload
        .get("prompt_cache_key")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        openai_req.insert("prompt_cache_key".into(), json!(cache_key));
    }

    if let Some(effort) = payload
        .get("reasoning")
        .and_then(Value::as_object)
        .and_then(|r| r.get("effort"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        openai_req.insert("reasoning_effort".into(), json!(effort));
    }

    if let Some(fmt) = payload
        .get("text")
        .and_then(Value::as_object)
        .and_then(|t| t.get("format"))
        .and_then(Value::as_object)
    {
        match fmt.get("type").and_then(Value::as_str) {
            Some("json_object") => {
                openai_req.insert("response_format".into(), json!({ "type": "json_object" }));
            }
            Some("json_schema") => {
                if let Some(nested) = fmt.get("json_schema").and_then(Value::as_object) {
                    openai_req.insert(
                        "response_format".into(),
                        json!({ "type": "json_schema", "json_schema": nested }),
                    );
                } else {
                    let mut schema_obj = Map::new();
                    for key in ["name", "schema", "strict", "description"] {
                        if let Some(val) = fmt.get(key).filter(|v| !v.is_null()) {
                            schema_obj.insert(key.into(), val.clone());
                        }
                    }
                    if !schema_obj.is_empty() {
                        openai_req.insert(
                            "response_format".into(),
                            json!({ "type": "json_schema", "json_schema": schema_obj }),
                        );
                    }
                }
            }
            _ => {}
        }
    }

    Value::Object(openai_req)
}

/// Translates an OpenAI `/v1/chat/completions` response into OpenAI `/v1/responses` format.
pub fn openai_to_responses_response(resp: &Value, requested_model: Option<&str>) -> Value {
    let choice = resp
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(Value::as_object);
    let message = choice
        .and_then(|c| c.get("message"))
        .and_then(Value::as_object);

    let text = match message.and_then(|m| m.get("content")) {
        Some(Value::String(s)) => s.clone(),
        Some(other) => extract_text_blocks(other, &["text", "output_text"]),
        None => String::new(),
    };
    let tool_calls = message
        .and_then(|m| m.get("tool_calls"))
        .and_then(Value::as_array);

    let reasoning = message
        .and_then(|m| m.get("reasoning_content").or_else(|| m.get("reasoning")))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());

    let mut output: Vec<Value> = Vec::new();
    if let Some(r) = reasoning {
        output.push(json!({
            "id": new_id("rs"),
            "type": "reasoning",
            "status": "completed",
            "summary": [{
                "type": "summary_text",
                "text": r
            }]
        }));
    }
    let has_tools = tool_calls.is_some_and(|tc| !tc.is_empty());
    if !text.is_empty() || !has_tools {
        output.push(json!({
            "id": new_id("msg"),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": text,
                "annotations": []
            }]
        }));
    }

    if let Some(tcs) = tool_calls {
        for tc in tcs {
            let Some(tc_obj) = tc.as_object() else {
                continue;
            };
            let fn_obj = tc_obj.get("function").and_then(Value::as_object);
            let call_id = tc_obj
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| new_id("call"));
            output.push(json!({
                "id": new_id("fc"),
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": fn_obj.and_then(|f| f.get("name")).and_then(Value::as_str).unwrap_or(""),
                "arguments": safe_json_dumps(fn_obj.and_then(|f| f.get("arguments")))
            }));
        }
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
    let total_tokens = usage
        .and_then(|u| u.get("total_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(input_tokens + output_tokens);

    let created_at = resp
        .get("created")
        .and_then(Value::as_i64)
        .unwrap_or_else(unix_now_secs);

    let mut usage_obj = Map::new();
    usage_obj.insert("input_tokens".into(), json!(input_tokens));
    usage_obj.insert("output_tokens".into(), json!(output_tokens));
    usage_obj.insert("total_tokens".into(), json!(total_tokens));
    if let Some(cached) = usage
        .and_then(|u| u.get("prompt_tokens_details"))
        .and_then(Value::as_object)
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_i64)
    {
        usage_obj.insert("input_tokens_details".into(), json!({ "cached_tokens": cached }));
    }
    if let Some(r_toks) = usage
        .and_then(|u| u.get("completion_tokens_details"))
        .and_then(Value::as_object)
        .and_then(|d| d.get("reasoning_tokens"))
        .and_then(Value::as_i64)
    {
        usage_obj.insert("output_tokens_details".into(), json!({ "reasoning_tokens": r_toks }));
    }

    json!({
        "id": coerce_id(resp.get("id"), "resp"),
        "object": "response",
        "created_at": created_at,
        "status": "completed",
        "model": requested_model.or_else(|| resp.get("model").and_then(Value::as_str)).unwrap_or(""),
        "output": output,
        "output_text": text,
        "usage": Value::Object(usage_obj)
    })
}

struct PendingToolCall {
    id: String,
    call_id: String,
    name: String,
    arguments: String,
    output_index: Option<usize>,
}

/// Stateful translator from OpenAI chat SSE chunks to OpenAI Responses SSE events.
pub struct ResponsesStreamTranslator {
    requested_model: Option<String>,
    response_id: Option<String>,
    model: String,
    created_at: i64,
    reasoning_item_id: String,
    msg_item_id: String,
    started: bool,
    finished: bool,
    reasoning_parts: String,
    text_parts: String,
    next_output_index: usize,
    reasoning_output_index: Option<usize>,
    msg_output_index: Option<usize>,
    tool_calls: BTreeMap<usize, PendingToolCall>,
    input_tokens: i64,
    output_tokens: i64,
    total_tokens: i64,
    cached_tokens: Option<i64>,
    reasoning_tokens: Option<i64>,
}

impl ResponsesStreamTranslator {
    pub fn new(requested_model: Option<String>, response_id: Option<String>) -> Self {
        let model = requested_model.clone().unwrap_or_default();
        Self {
            requested_model,
            response_id,
            model,
            created_at: unix_now_secs(),
            reasoning_item_id: new_id("rs"),
            msg_item_id: new_id("msg"),
            started: false,
            finished: false,
            reasoning_parts: String::new(),
            text_parts: String::new(),
            next_output_index: 0,
            reasoning_output_index: None,
            msg_output_index: None,
            tool_calls: BTreeMap::new(),
            input_tokens: 0,
            output_tokens: 0,
            total_tokens: 0,
            cached_tokens: None,
            reasoning_tokens: None,
        }
    }

    fn ensure_started(&mut self, events: &mut Vec<SseEvent>, chunk: Option<&Value>) {
        if self.started {
            return;
        }
        self.started = true;
        if self.response_id.is_none() {
            self.response_id = Some(coerce_id(chunk.and_then(|c| c.get("id")), "resp"));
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
        if let Some(created) = chunk.and_then(|c| c.get("created")).and_then(Value::as_i64) {
            self.created_at = created;
        }
        events.push(SseEvent::named(
            "response.created",
            json!({
                "type": "response.created",
                "response": {
                    "id": self.response_id.as_deref().unwrap_or(""),
                    "object": "response",
                    "created_at": self.created_at,
                    "status": "in_progress",
                    "model": self.model,
                    "output": [],
                    "output_text": ""
                }
            }),
        ));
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
            let code = err.get("code").cloned().unwrap_or(Value::Null);
            return vec![SseEvent::named(
                "error",
                json!({
                    "type": "error",
                    "code": code,
                    "message": msg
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
            if let Some(tt) = usage.get("total_tokens").and_then(Value::as_i64) {
                self.total_tokens = tt;
            } else {
                self.total_tokens = self.input_tokens + self.output_tokens;
            }
            if let Some(cached) = usage
                .get("prompt_tokens_details")
                .and_then(Value::as_object)
                .and_then(|d| d.get("cached_tokens"))
                .and_then(Value::as_i64)
            {
                self.cached_tokens = Some(cached);
            }
            if let Some(rt) = usage
                .get("completion_tokens_details")
                .and_then(Value::as_object)
                .and_then(|d| d.get("reasoning_tokens"))
                .and_then(Value::as_i64)
            {
                self.reasoning_tokens = Some(rt);
            }
        }

        self.ensure_started(&mut events, Some(chunk));

        let Some(delta) = chunk
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
            .and_then(|c| c.get("delta"))
            .and_then(Value::as_object)
        else {
            return events;
        };

        if let Some(reasoning) = delta
            .get("reasoning_content")
            .or_else(|| delta.get("reasoning"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            let out_idx = *self.reasoning_output_index.get_or_insert_with(|| {
                let idx = self.next_output_index;
                self.next_output_index += 1;
                idx
            });
            self.reasoning_parts.push_str(reasoning);
            events.push(SseEvent::named(
                "response.reasoning_summary_text.delta",
                json!({
                    "type": "response.reasoning_summary_text.delta",
                    "item_id": self.reasoning_item_id,
                    "output_index": out_idx,
                    "summary_index": 0,
                    "delta": reasoning
                }),
            ));
        }

        if let Some(text) = delta
            .get("content")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            let msg_output_index = *self.msg_output_index.get_or_insert_with(|| {
                let idx = self.next_output_index;
                self.next_output_index += 1;
                idx
            });
            self.text_parts.push_str(text);
            events.push(SseEvent::named(
                "response.output_text.delta",
                json!({
                    "type": "response.output_text.delta",
                    "item_id": self.msg_item_id,
                    "output_index": msg_output_index,
                    "content_index": 0,
                    "delta": text
                }),
            ));
        }

        if let Some(tool_calls) = delta.get("tool_calls").and_then(Value::as_array) {
            for tc_delta in tool_calls {
                let Some(tc_obj) = tc_delta.as_object() else {
                    continue;
                };
                let idx = tc_obj.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let entry = self.tool_calls.entry(idx).or_insert_with(|| PendingToolCall {
                    id: new_id("fc"),
                    call_id: tc_obj
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .unwrap_or_else(|| new_id("call")),
                    name: String::new(),
                    arguments: String::new(),
                    output_index: None,
                });
                if let Some(cid) = tc_obj
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    entry.call_id = cid.to_string();
                }
                if let Some(fn_obj) = tc_obj.get("function").and_then(Value::as_object) {
                    if let Some(name) = fn_obj
                        .get("name")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        entry.name = name.to_string();
                    }
                    if let Some(args) = fn_obj
                        .get("arguments")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        entry.arguments.push_str(args);
                        let output_index = *entry.output_index.get_or_insert_with(|| {
                            let assigned = self.next_output_index;
                            self.next_output_index += 1;
                            assigned
                        });
                        events.push(SseEvent::named(
                            "response.function_call_arguments.delta",
                            json!({
                                "type": "response.function_call_arguments.delta",
                                "item_id": entry.id,
                                "output_index": output_index,
                                "delta": args
                            }),
                        ));
                    }
                }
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

        let mut indexed_output: Vec<(usize, Value)> = Vec::new();

        if !self.reasoning_parts.is_empty() {
            let r_idx = *self.reasoning_output_index.get_or_insert_with(|| {
                let idx = self.next_output_index;
                self.next_output_index += 1;
                idx
            });
            events.push(SseEvent::named(
                "response.reasoning_summary_text.done",
                json!({
                    "type": "response.reasoning_summary_text.done",
                    "item_id": self.reasoning_item_id,
                    "output_index": r_idx,
                    "summary_index": 0,
                    "text": self.reasoning_parts
                }),
            ));
            indexed_output.push((
                r_idx,
                json!({
                    "id": self.reasoning_item_id,
                    "type": "reasoning",
                    "status": "completed",
                    "summary": [{
                        "type": "summary_text",
                        "text": self.reasoning_parts
                    }]
                }),
            ));
        }

        if !self.text_parts.is_empty() || self.tool_calls.is_empty() {
            let m_idx = *self.msg_output_index.get_or_insert_with(|| {
                let idx = self.next_output_index;
                self.next_output_index += 1;
                idx
            });
            events.push(SseEvent::named(
                "response.output_text.done",
                json!({
                    "type": "response.output_text.done",
                    "item_id": self.msg_item_id,
                    "output_index": m_idx,
                    "content_index": 0,
                    "text": self.text_parts
                }),
            ));
            indexed_output.push((
                m_idx,
                json!({
                    "id": self.msg_item_id,
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{
                        "type": "output_text",
                        "text": self.text_parts,
                        "annotations": []
                    }]
                }),
            ));
        }

        for entry in self.tool_calls.values_mut() {
            let tc_idx = *entry.output_index.get_or_insert_with(|| {
                let idx = self.next_output_index;
                self.next_output_index += 1;
                idx
            });
            indexed_output.push((
                tc_idx,
                json!({
                    "id": entry.id,
                    "type": "function_call",
                    "status": "completed",
                    "call_id": entry.call_id,
                    "name": entry.name,
                    "arguments": entry.arguments
                }),
            ));
        }

        indexed_output.sort_by_key(|(idx, _)| *idx);
        let output: Vec<Value> = indexed_output.into_iter().map(|(_, v)| v).collect();

        let total_tokens = if self.total_tokens > 0 {
            self.total_tokens
        } else {
            self.input_tokens + self.output_tokens
        };

        let mut usage_obj = Map::new();
        usage_obj.insert("input_tokens".into(), json!(self.input_tokens));
        usage_obj.insert("output_tokens".into(), json!(self.output_tokens));
        usage_obj.insert("total_tokens".into(), json!(total_tokens));
        if let Some(c) = self.cached_tokens {
            usage_obj.insert("input_tokens_details".into(), json!({ "cached_tokens": c }));
        }
        if let Some(r) = self.reasoning_tokens {
            usage_obj.insert("output_tokens_details".into(), json!({ "reasoning_tokens": r }));
        }

        events.push(SseEvent::named(
            "response.completed",
            json!({
                "type": "response.completed",
                "response": {
                    "id": self.response_id.as_deref().unwrap_or(""),
                    "object": "response",
                    "created_at": self.created_at,
                    "status": "completed",
                    "model": self.model,
                    "output": output,
                    "output_text": self.text_parts,
                    "usage": Value::Object(usage_obj)
                }
            }),
        ));
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn responses_request_handles_input_image_audio_and_function_call() {
        let req = json!({
            "model": "gemma-4-26b-a4b-it",
            "instructions": "You are helpful.",
            "max_output_tokens": 512,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Analyze"},
                        {"type": "input_image", "image_url": "data:image/png;base64,AAA", "detail": "high"},
                        {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "WAV"}}
                    ]
                },
                {
                    "type": "function_call",
                    "call_id": "call_9",
                    "name": "get_weather",
                    "arguments": "{\"city\":\"PNH\"}"
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_9",
                    "output": {"temp_c": 32}
                }
            ]
        });

        let out = responses_to_openai_request(&req);
        assert_eq!(out["max_tokens"], 512);
        assert_eq!(out["messages"][0]["role"], "system");
        assert_eq!(out["messages"][1]["content"][1]["type"], "image_url");
        assert_eq!(out["messages"][1]["content"][1]["image_url"]["detail"], "high");
        assert_eq!(out["messages"][1]["content"][2]["type"], "input_audio");
        assert_eq!(out["messages"][1]["content"][2]["input_audio"]["format"], "wav");
        assert_eq!(out["messages"][2]["tool_calls"][0]["id"], "call_9");
        assert_eq!(out["messages"][3]["role"], "tool");
        assert_eq!(out["messages"][3]["tool_call_id"], "call_9");
    }

    #[test]
    fn responses_stream_emits_function_call_arguments_delta() {
        let mut tr = ResponsesStreamTranslator::new(Some("qwen4-35b-a3b".into()), None);
        let mut events = Vec::new();
        events.extend(tr.feed_chunk(&json!({
            "id": "chatcmpl-99",
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_abc",
                        "function": {"name": "search", "arguments": "{\"q\":"}
                    }]
                }
            }]
        })));
        events.extend(tr.feed_chunk(&json!({
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "function": {"arguments": "\"rust\"}"}
                    }]
                }
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 9}
        })));
        events.extend(tr.finish());

        let names: Vec<&str> = events.iter().filter_map(|e| e.event.as_deref()).collect();
        assert_eq!(
            names,
            vec![
                "response.created",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.delta",
                "response.completed"
            ]
        );
        let completed = &events.last().unwrap().data["response"];
        assert_eq!(completed["output"][0]["type"], "function_call");
        assert_eq!(completed["output"][0]["arguments"], "{\"q\":\"rust\"}");
        assert_eq!(completed["usage"]["total_tokens"], 14);
    }

    #[test]
    fn responses_request_forwards_cache_key_reasoning_effort_text_format_and_skips_reasoning_input() {
        let req = json!({
            "model": "qwen4-35b-a3b",
            "prompt_cache_key": "codex-sess-42",
            "reasoning": {"effort": "high"},
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "plan",
                    "strict": true,
                    "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}
                }
            },
            "input": [
                {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "prior thought"}]},
                {"role": "user", "content": "hi"}
            ]
        });
        let oai = responses_to_openai_request(&req);
        assert_eq!(oai["prompt_cache_key"], "codex-sess-42");
        assert_eq!(oai["reasoning_effort"], "high");
        assert_eq!(oai["response_format"]["type"], "json_schema");
        assert_eq!(oai["response_format"]["json_schema"]["name"], "plan");
        assert_eq!(oai["response_format"]["json_schema"]["strict"], true);
        let msgs = oai["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0]["role"], "user");
        assert_eq!(msgs[0]["content"], "hi");
    }

    #[test]
    fn responses_nonstream_and_stream_emit_reasoning_and_usage_details() {
        let resp = json!({
            "id": "chatcmpl-r1",
            "model": "qwen4-35b-a3b",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "reasoning": "step 1",
                    "content": "answer"
                }
            }],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
                "prompt_tokens_details": {"cached_tokens": 64},
                "completion_tokens_details": {"reasoning_tokens": 12}
            }
        });
        let out = openai_to_responses_response(&resp, Some("qwen4-35b-a3b"));
        assert_eq!(out["output"][0]["type"], "reasoning");
        assert_eq!(out["output"][0]["summary"][0]["text"], "step 1");
        assert_eq!(out["output"][1]["type"], "message");
        assert_eq!(out["output_text"], "answer");
        assert_eq!(out["usage"]["input_tokens_details"]["cached_tokens"], 64);
        assert_eq!(out["usage"]["output_tokens_details"]["reasoning_tokens"], 12);

        let mut tr = ResponsesStreamTranslator::new(Some("qwen4-35b-a3b".into()), None);
        let ev1 = tr.feed_chunk(&json!({
            "id": "chatcmpl-r2",
            "choices": [{"delta": {"reasoning_content": "think"}}]
        }));
        assert!(ev1.iter().any(|e| e.event.as_deref() == Some("response.reasoning_summary_text.delta")));
        let ev2 = tr.feed_chunk(&json!({
            "id": "chatcmpl-r2",
            "choices": [{"delta": {"content": "done"}}],
            "usage": {
                "prompt_tokens": 50,
                "completion_tokens": 10,
                "total_tokens": 60,
                "prompt_tokens_details": {"cached_tokens": 32},
                "completion_tokens_details": {"reasoning_tokens": 6}
            }
        }));
        assert!(ev2.iter().any(|e| e.event.as_deref() == Some("response.output_text.delta") && e.data["output_index"] == 1));
        let done = tr.finish();
        assert!(done.iter().any(|e| e.event.as_deref() == Some("response.reasoning_summary_text.done")));
        let completed = done.iter().find(|e| e.event.as_deref() == Some("response.completed")).unwrap();
        assert_eq!(completed.data["response"]["output"][0]["type"], "reasoning");
        assert_eq!(completed.data["response"]["output"][1]["type"], "message");
        assert_eq!(completed.data["response"]["usage"]["input_tokens_details"]["cached_tokens"], 32);
        assert_eq!(completed.data["response"]["usage"]["output_tokens_details"]["reasoning_tokens"], 6);
    }

    #[test]
    fn responses_stream_preserves_stable_output_index_when_text_precedes_reasoning() {
        let mut tr = ResponsesStreamTranslator::new(Some("qwen4-35b-a3b".into()), None);
        let ev1 = tr.feed_chunk(&json!({
            "id": "chatcmpl-order",
            "choices": [{"delta": {"content": "hello"}}]
        }));
        let ev2 = tr.feed_chunk(&json!({
            "id": "chatcmpl-order",
            "choices": [{"delta": {"reasoning_content": "late thought"}}]
        }));
        assert!(ev1.iter().any(|e| e.event.as_deref() == Some("response.output_text.delta") && e.data["output_index"] == 0));
        assert!(ev2.iter().any(|e| e.event.as_deref() == Some("response.reasoning_summary_text.delta") && e.data["output_index"] == 1));
        let done = tr.finish();
        assert!(done.iter().any(|e| e.event.as_deref() == Some("response.output_text.done") && e.data["output_index"] == 0));
        assert!(done.iter().any(|e| e.event.as_deref() == Some("response.reasoning_summary_text.done") && e.data["output_index"] == 1));
        let completed = done.iter().find(|e| e.event.as_deref() == Some("response.completed")).unwrap();
        assert_eq!(completed.data["response"]["output"][0]["type"], "message");
        assert_eq!(completed.data["response"]["output"][1]["type"], "reasoning");
    }
}
