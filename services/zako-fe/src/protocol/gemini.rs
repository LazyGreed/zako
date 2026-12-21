use serde_json::{json, Map, Value};

use super::{audio_format_from_mime, new_id, safe_json_dumps, safe_json_loads, SseEvent};

fn map_finish_reason_to_gemini(finish_reason: Option<&Value>) -> &'static str {
    match finish_reason.and_then(Value::as_str) {
        Some("stop") | Some("tool_calls") | Some("function_call") => "STOP",
        Some("length") => "MAX_TOKENS",
        Some("content_filter") => "SAFETY",
        Some(_) => "OTHER",
        None => "FINISH_REASON_UNSPECIFIED",
    }
}

fn gemini_parts_to_text(parts: Option<&Value>) -> String {
    let Some(arr) = parts.and_then(Value::as_array) else {
        return String::new();
    };
    let mut texts = Vec::new();
    for p in arr {
        if let Some(t) = p.get("text").and_then(Value::as_str) {
            texts.push(t.to_string());
        }
    }
    texts.join("\n")
}

/// Translates a Gemini `/v1beta/models/<model>:generateContent` request into OpenAI format.
pub fn gemini_to_openai_request(payload: &Value, model: &str) -> Value {
    let mut openai_req = Map::new();
    openai_req.insert("model".into(), json!(model));

    let mut messages: Vec<Value> = Vec::new();

    let sys_inst = payload
        .get("systemInstruction")
        .or_else(|| payload.get("system_instruction"));
    match sys_inst {
        Some(Value::Object(obj)) => {
            let sys_text = gemini_parts_to_text(obj.get("parts"));
            if !sys_text.is_empty() {
                messages.push(json!({ "role": "system", "content": sys_text }));
            }
        }
        Some(Value::String(s)) if !s.is_empty() => {
            messages.push(json!({ "role": "system", "content": s }));
        }
        _ => {}
    }

    if let Some(contents) = payload.get("contents").and_then(Value::as_array) {
        for content in contents {
            let Some(cobj) = content.as_object() else {
                continue;
            };
            let raw_role = cobj.get("role").and_then(Value::as_str).unwrap_or("user");
            let role = if raw_role == "model" {
                "assistant"
            } else {
                raw_role
            };
            let parts = cobj
                .get("parts")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[]);

            let mut text_parts: Vec<String> = Vec::new();
            let mut content_blocks: Vec<Value> = Vec::new();
            let mut has_multimodal = false;
            let mut tool_calls: Vec<Value> = Vec::new();
            let mut tool_responses: Vec<Value> = Vec::new();

            for part in parts {
                let Some(pobj) = part.as_object() else {
                    continue;
                };
                if let Some(text) = pobj.get("text").and_then(Value::as_str) {
                    text_parts.push(text.to_string());
                    content_blocks.push(json!({ "type": "text", "text": text }));
                } else if let Some(inline) = pobj
                    .get("inlineData")
                    .or_else(|| pobj.get("inline_data"))
                    .and_then(Value::as_object)
                {
                    let mime = inline
                        .get("mimeType")
                        .or_else(|| inline.get("mime_type"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
                        .to_ascii_lowercase();
                    if let Some(data) = inline
                        .get("data")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        if mime.starts_with("image/") {
                            has_multimodal = true;
                            content_blocks.push(json!({
                                "type": "image_url",
                                "image_url": { "url": format!("data:{mime};base64,{data}") }
                            }));
                        } else if mime.starts_with("audio/") {
                            has_multimodal = true;
                            content_blocks.push(json!({
                                "type": "input_audio",
                                "input_audio": {
                                    "data": data,
                                    "format": audio_format_from_mime(&mime)
                                }
                            }));
                        }
                    }
                } else if let Some(fc) = pobj.get("functionCall").and_then(Value::as_object) {
                    let id = fc
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .unwrap_or_else(|| new_id("call"));
                    tool_calls.push(json!({
                        "id": id,
                        "type": "function",
                        "function": {
                            "name": fc.get("name").and_then(Value::as_str).unwrap_or(""),
                            "arguments": safe_json_dumps(fc.get("args"))
                        }
                    }));
                } else if let Some(fr) = pobj.get("functionResponse").and_then(Value::as_object) {
                    let call_id = fr
                        .get("id")
                        .or_else(|| fr.get("name"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    tool_responses.push(json!({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": safe_json_dumps(fr.get("response"))
                    }));
                }
            }

            if !tool_responses.is_empty() {
                messages.extend(tool_responses);
                if has_multimodal {
                    messages.push(json!({ "role": role, "content": content_blocks }));
                } else if !text_parts.is_empty() {
                    messages.push(json!({ "role": role, "content": text_parts.join("\n") }));
                }
            } else if !tool_calls.is_empty() {
                let text_val = if text_parts.is_empty() {
                    Value::Null
                } else {
                    Value::String(text_parts.join("\n"))
                };
                messages.push(json!({
                    "role": "assistant",
                    "content": text_val,
                    "tool_calls": tool_calls
                }));
            } else if has_multimodal {
                messages.push(json!({ "role": role, "content": content_blocks }));
            } else {
                messages.push(json!({ "role": role, "content": text_parts.join("\n") }));
            }
        }
    }

    openai_req.insert("messages".into(), Value::Array(messages));

    if let Some(gen_cfg) = payload
        .get("generationConfig")
        .or_else(|| payload.get("generation_config"))
        .and_then(Value::as_object)
    {
        if let Some(v) = gen_cfg.get("temperature").filter(|v| !v.is_null()) {
            openai_req.insert("temperature".into(), v.clone());
        }
        if let Some(v) = gen_cfg.get("topP").filter(|v| !v.is_null()) {
            openai_req.insert("top_p".into(), v.clone());
        }
        if let Some(v) = gen_cfg.get("maxOutputTokens").filter(|v| !v.is_null()) {
            openai_req.insert("max_tokens".into(), v.clone());
        }
        if let Some(stops) = gen_cfg
            .get("stopSequences")
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty())
        {
            openai_req.insert("stop".into(), Value::Array(stops.clone()));
        }
    }

    if let Some(tools) = payload
        .get("tools")
        .and_then(Value::as_array)
        .filter(|t| !t.is_empty())
    {
        let mut openai_tools = Vec::new();
        for tool in tools {
            let Some(decls) = tool.get("functionDeclarations").and_then(Value::as_array) else {
                continue;
            };
            for decl in decls {
                let Some(d) = decl.as_object() else {
                    continue;
                };
                let mut fn_def = Map::new();
                fn_def.insert(
                    "name".into(),
                    json!(d.get("name").and_then(Value::as_str).unwrap_or("")),
                );
                fn_def.insert(
                    "parameters".into(),
                    d.get("parameters")
                        .filter(|v| !v.is_null())
                        .cloned()
                        .unwrap_or_else(|| json!({ "type": "object", "properties": {} })),
                );
                if let Some(desc) = d.get("description").filter(|v| !v.is_null()) {
                    fn_def.insert("description".into(), desc.clone());
                }
                openai_tools.push(json!({ "type": "function", "function": fn_def }));
            }
        }
        if !openai_tools.is_empty() {
            openai_req.insert("tools".into(), Value::Array(openai_tools));
        }
    }

    Value::Object(openai_req)
}

/// Translates an OpenAI `/v1/chat/completions` response into Gemini `generateContent` format.
pub fn openai_to_gemini_response(resp: &Value) -> Value {
    let choice = resp
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(Value::as_object);
    let message = choice
        .and_then(|c| c.get("message"))
        .and_then(Value::as_object);

    let mut parts: Vec<Value> = Vec::new();
    if let Some(msg) = message {
        if let Some(reasoning) = msg
            .get("reasoning_content")
            .or_else(|| msg.get("reasoning"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            parts.push(json!({ "text": reasoning, "thought": true }));
        }
        if let Some(text) = msg
            .get("content")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            parts.push(json!({ "text": text }));
        }
        if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                let Some(fn_obj) = tc.get("function").and_then(Value::as_object) else {
                    continue;
                };
                parts.push(json!({
                    "functionCall": {
                        "name": fn_obj.get("name").and_then(Value::as_str).unwrap_or(""),
                        "args": safe_json_loads(fn_obj.get("arguments"))
                    }
                }));
            }
        }
    }
    if parts.is_empty() {
        parts.push(json!({ "text": "" }));
    }

    let usage = resp.get("usage").and_then(Value::as_object);
    let prompt_tokens = usage
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let completion_tokens = usage
        .and_then(|u| u.get("completion_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let total_tokens = usage
        .and_then(|u| u.get("total_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(prompt_tokens + completion_tokens);

    json!({
        "candidates": [{
            "content": {
                "role": "model",
                "parts": parts
            },
            "finishReason": map_finish_reason_to_gemini(choice.and_then(|c| c.get("finish_reason"))),
            "index": choice.and_then(|c| c.get("index")).and_then(Value::as_i64).unwrap_or(0)
        }],
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": completion_tokens,
            "totalTokenCount": total_tokens
        }
    })
}

/// Converts one OpenAI chat SSE JSON chunk to a Gemini `streamGenerateContent` JSON chunk.
pub fn openai_chunk_to_gemini_chunk(chunk: &Value) -> Option<Value> {
    if !chunk.is_object() {
        return None;
    }

    let usage_metadata = chunk.get("usage").and_then(Value::as_object).map(|u| {
        let pt = u.get("prompt_tokens").and_then(Value::as_i64).unwrap_or(0);
        let ct = u.get("completion_tokens").and_then(Value::as_i64).unwrap_or(0);
        let tt = u
            .get("total_tokens")
            .and_then(Value::as_i64)
            .unwrap_or(pt + ct);
        json!({
            "promptTokenCount": pt,
            "candidatesTokenCount": ct,
            "totalTokenCount": tt
        })
    });

    let choice = chunk
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(Value::as_object);

    let Some(choice) = choice else {
        return usage_metadata.map(|um| json!({ "candidates": [], "usageMetadata": um }));
    };

    let delta = choice.get("delta").and_then(Value::as_object);
    let finish_reason = choice.get("finish_reason").filter(|v| !v.is_null());

    let mut parts: Vec<Value> = Vec::new();
    if let Some(delta) = delta {
        if let Some(reasoning) = delta
            .get("reasoning_content")
            .or_else(|| delta.get("reasoning"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            parts.push(json!({ "text": reasoning, "thought": true }));
        }
        if let Some(text) = delta
            .get("content")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            parts.push(json!({ "text": text }));
        }
        if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                let Some(fn_obj) = tc.get("function").and_then(Value::as_object) else {
                    continue;
                };
                if let Some(name) = fn_obj
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    parts.push(json!({
                        "functionCall": {
                            "name": name,
                            "args": safe_json_loads(fn_obj.get("arguments"))
                        }
                    }));
                }
            }
        }
    }

    if parts.is_empty() && finish_reason.is_none() && usage_metadata.is_none() {
        return None;
    }

    let mut candidate = Map::new();
    candidate.insert(
        "content".into(),
        json!({ "role": "model", "parts": parts }),
    );
    candidate.insert(
        "index".into(),
        json!(choice.get("index").and_then(Value::as_i64).unwrap_or(0)),
    );
    if let Some(fr) = finish_reason {
        candidate.insert(
            "finishReason".into(),
            json!(map_finish_reason_to_gemini(Some(fr))),
        );
    }

    let mut out = Map::new();
    out.insert("candidates".into(), Value::Array(vec![Value::Object(candidate)]));
    if let Some(um) = usage_metadata {
        out.insert("usageMetadata".into(), um);
    }
    Some(Value::Object(out))
}

/// Stateful stream translator for Gemini `:streamGenerateContent?alt=sse`.
fn map_http_code_to_gemini_status(code: i64) -> &'static str {
    match code {
        400 => "INVALID_ARGUMENT",
        401 => "UNAUTHENTICATED",
        403 => "PERMISSION_DENIED",
        404 => "NOT_FOUND",
        429 => "RESOURCE_EXHAUSTED",
        503 => "UNAVAILABLE",
        504 => "DEADLINE_EXCEEDED",
        _ => "INTERNAL",
    }
}

#[derive(Default)]
pub struct GeminiStreamTranslator {
    finished: bool,
    pending_tool_calls: std::collections::BTreeMap<usize, (String, String)>,
}

impl GeminiStreamTranslator {
    pub fn new() -> Self {
        Self::default()
    }

    fn flush_pending_tool_calls(&mut self) -> Vec<Value> {
        let pending = std::mem::take(&mut self.pending_tool_calls);
        pending
            .into_values()
            .filter(|(name, _)| !name.is_empty())
            .map(|(name, args)| {
                let args_val = if args.trim().is_empty() {
                    json!({})
                } else {
                    serde_json::from_str::<Value>(&args).unwrap_or_else(|_| json!({ "raw": args }))
                };
                json!({
                    "functionCall": {
                        "name": name,
                        "args": args_val
                    }
                })
            })
            .collect()
    }

    pub fn feed_chunk(&mut self, chunk: &Value) -> Vec<SseEvent> {
        if self.finished {
            return Vec::new();
        }
        if let Some(err) = chunk.get("error").filter(|v| !v.is_null()) {
            self.finished = true;
            let msg = err
                .get("message")
                .and_then(Value::as_str)
                .or_else(|| err.as_str())
                .unwrap_or("upstream error");
            let code = err.get("code").and_then(Value::as_i64).unwrap_or(500);
            return vec![SseEvent::data_only(json!({
                "error": {
                    "code": code,
                    "message": msg,
                    "status": map_http_code_to_gemini_status(code)
                }
            }))];
        }

        let choice = chunk
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first());
        let finish_reason = choice
            .and_then(|c| c.get("finish_reason"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());

        if let Some(tcs) = choice
            .and_then(|c| c.get("delta"))
            .and_then(|d| d.get("tool_calls"))
            .and_then(Value::as_array)
        {
            for tc in tcs {
                let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let entry = self.pending_tool_calls.entry(idx).or_default();
                if let Some(fn_obj) = tc.get("function").and_then(Value::as_object) {
                    if let Some(name) = fn_obj.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                        entry.0 = name.to_string();
                    }
                    if let Some(arg_piece) = fn_obj.get("arguments").and_then(Value::as_str) {
                        entry.1.push_str(arg_piece);
                    }
                }
            }
            let mut stripped = chunk.clone();
            if let Some(d) = stripped
                .get_mut("choices")
                .and_then(Value::as_array_mut)
                .and_then(|a| a.first_mut())
                .and_then(|c| c.get_mut("delta"))
                .and_then(Value::as_object_mut)
            {
                d.remove("tool_calls");
            }
            let mut out = openai_chunk_to_gemini_chunk(&stripped);
            if finish_reason.is_some() && !self.pending_tool_calls.is_empty() {
                let flushed = self.flush_pending_tool_calls();
                if let Some(ref mut payload) = out {
                    if let Some(parts) = payload
                        .get_mut("candidates")
                        .and_then(Value::as_array_mut)
                        .and_then(|a| a.first_mut())
                        .and_then(|c| c.get_mut("content"))
                        .and_then(|c| c.get_mut("parts"))
                        .and_then(Value::as_array_mut)
                    {
                        parts.extend(flushed);
                    }
                } else {
                    out = Some(json!({
                        "candidates": [{
                            "content": { "role": "model", "parts": flushed },
                            "index": 0,
                            "finishReason": map_finish_reason_to_gemini(finish_reason.map(|s| json!(s)).as_ref())
                        }]
                    }));
                }
            }
            return match out {
                Some(payload) => vec![SseEvent::data_only(payload)],
                None => Vec::new(),
            };
        }

        let mut out = openai_chunk_to_gemini_chunk(chunk);
        if finish_reason.is_some() && !self.pending_tool_calls.is_empty() {
            let flushed = self.flush_pending_tool_calls();
            if let Some(ref mut payload) = out {
                if let Some(parts) = payload
                    .get_mut("candidates")
                    .and_then(Value::as_array_mut)
                    .and_then(|a| a.first_mut())
                    .and_then(|c| c.get_mut("content"))
                    .and_then(|c| c.get_mut("parts"))
                    .and_then(Value::as_array_mut)
                {
                    parts.extend(flushed);
                }
            } else {
                out = Some(json!({
                    "candidates": [{
                        "content": { "role": "model", "parts": flushed },
                        "index": 0,
                        "finishReason": map_finish_reason_to_gemini(finish_reason.map(|s| json!(s)).as_ref())
                    }]
                }));
            }
        }
        match out {
            Some(payload) => vec![SseEvent::data_only(payload)],
            None => Vec::new(),
        }
    }

    pub fn finish(&mut self) -> Vec<SseEvent> {
        self.finished = true;
        if !self.pending_tool_calls.is_empty() {
            let flushed = self.flush_pending_tool_calls();
            if !flushed.is_empty() {
                return vec![SseEvent::data_only(json!({
                    "candidates": [{
                        "content": { "role": "model", "parts": flushed },
                        "index": 0,
                        "finishReason": "STOP"
                    }]
                }))];
            }
        }
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemini_request_translates_inline_image_and_audio() {
        let req = json!({
            "systemInstruction": {"parts": [{"text": "Concise."}]},
            "contents": [{
                "role": "user",
                "parts": [
                    {"text": "Describe both"},
                    {"inlineData": {"mimeType": "image/png", "data": "iVBORw=="}},
                    {"inlineData": {"mimeType": "audio/mpeg", "data": "SUQz"}}
                ]
            }],
            "generationConfig": {
                "temperature": 0.2,
                "topP": 0.9,
                "maxOutputTokens": 128,
                "stopSequences": ["END"]
            }
        });

        let out = gemini_to_openai_request(&req, "gemma-4-26b-a4b-it");
        assert_eq!(out["model"], "gemma-4-26b-a4b-it");
        assert_eq!(out["messages"][0]["role"], "system");
        assert_eq!(
            out["messages"][1]["content"][1]["image_url"]["url"],
            "data:image/png;base64,iVBORw=="
        );
        assert_eq!(out["messages"][1]["content"][2]["input_audio"]["format"], "mp3");
        assert_eq!(out["max_tokens"], 128);
        assert_eq!(out["stop"][0], "END");
    }

    #[test]
    fn gemini_stream_chunk_translates_thought_text_and_usage() {
        let mut tr = GeminiStreamTranslator::new();
        let evs = tr.feed_chunk(&json!({
            "choices": [{
                "index": 0,
                "delta": {"reasoning_content": "hmm", "content": "42"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3}
        }));
        assert_eq!(evs.len(), 1);
        let d = &evs[0].data;
        assert_eq!(d["candidates"][0]["content"]["parts"][0]["thought"], true);
        assert_eq!(d["candidates"][0]["content"]["parts"][1]["text"], "42");
        assert_eq!(d["candidates"][0]["finishReason"], "STOP");
        assert_eq!(d["usageMetadata"]["totalTokenCount"], 13);
    }
}
