use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use bytes::{Bytes, BytesMut};
use http_body_util::{BodyExt, Full};
use hyper::body::{Body, Frame};
use hyper::header::{
    AUTHORIZATION, CACHE_CONTROL, CONTENT_LENGTH, CONTENT_TYPE, HOST,
};
use hyper::{HeaderMap, Method, Request, Response, StatusCode, Uri};
use serde_json::{json, Value};

use crate::auth::policy::{glob_match, QuotaReservation};
use crate::auth::{AuthContext, AuthError, AuthRequirements, Authenticator};
use crate::cluster::{unix_now_f64, DispatchError, NodeLease};
use crate::protocol::anthropic::{
    anthropic_to_openai_request, estimate_anthropic_input_tokens, openai_to_anthropic_response,
    AnthropicStreamTranslator,
};
use crate::protocol::audio::parse_transcription_request;
use crate::protocol::gemini::{
    gemini_to_openai_request, openai_to_gemini_response, GeminiStreamTranslator,
};
use crate::protocol::responses::{
    openai_to_responses_response, responses_to_openai_request, ResponsesStreamTranslator,
};
use crate::protocol::SseEvent;
use crate::server::{is_hop_by_hop, json_response, FeMetrics, FeState, RespBody};
use crate::storage::request_log::{
    append_sse_delta, combine_response_content, extract_request_content, StreamedToolCallAcc,
    extract_response_content, RequestLogEntry, RequestLogGuard, RequestLogTracker,
};
use crate::storage::usage::UsageEvent;

const MAX_SSE_LINE_BYTES: usize = 4 * 1024 * 1024;

fn error_envelope(message: impl Into<String>, err_type: &str, param: Option<&str>, code: &str) -> String {
    json!({
        "error": {
            "message": message.into(),
            "type": err_type,
            "param": param,
            "code": code,
        }
    })
    .to_string()
}

pub async fn handle_anthropic_count_tokens(
    state: Arc<FeState>,
    orig_headers: HeaderMap,
    body_bytes: Bytes,
) -> Response<RespBody> {
    if let Some(ref auth) = state.auth {
        if let Err(err) = authenticate_request(auth, &orig_headers, AuthRequirements::default()) {
            return auth_err_response(err);
        }
    }
    let payload: Value = match serde_json::from_slice::<Value>(&body_bytes) {
        Ok(v) if v.is_object() => v,
        _ => {
            return json_response(
                StatusCode::BAD_REQUEST,
                error_envelope(
                    "invalid JSON object in request body",
                    "invalid_request_error",
                    None,
                    "invalid_json",
                ),
            );
        }
    };
    let input_tokens = estimate_anthropic_input_tokens(&payload);
    json_response(StatusCode::OK, json!({ "input_tokens": input_tokens }).to_string())
}

fn scoped_memory_id(ctx: Option<&AuthContext>, raw_id: &str) -> String {
    match ctx {
        Some(c) if !c.user_id.is_empty() => {
            use sha2::{Digest, Sha256};
            let mut hasher = Sha256::new();
            hasher.update(c.user_id.as_bytes());
            hasher.update(b"\0");
            hasher.update(raw_id.as_bytes());
            let digest = hasher.finalize();
            format!("t_{}", hex::encode(&digest[..16]))
        }
        _ => raw_id.to_owned(),
    }
}

pub async fn handle_memory_api(
    state: Arc<FeState>,
    method: Method,
    memory_id: String,
    orig_headers: HeaderMap,
    body_bytes: Bytes,
) -> Response<RespBody> {
    let auth_ctx = if let Some(ref auth) = state.auth {
        match authenticate_request(auth, &orig_headers, AuthRequirements::default()) {
            Ok(ctx) => Some(ctx),
            Err(err) => return auth_err_response(err),
        }
    } else {
        None
    };
    let Some(ref reg) = state.memory else {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            error_envelope(
                "memory store is not enabled on this gateway",
                "service_unavailable",
                None,
                "memory_disabled",
            ),
        );
    };
    if let Err(e) = zako_mem::validate_memory_id(&memory_id) {
        return json_response(
            StatusCode::BAD_REQUEST,
            error_envelope(e.to_string(), "invalid_request_error", Some("id"), "invalid_memory_id"),
        );
    }
    let storage_id = scoped_memory_id(auth_ctx.as_ref(), &memory_id);
    let reg = Arc::clone(reg);
    match method {
        Method::GET => {
            let res = tokio::task::spawn_blocking(move || {
                let lock = reg.get_or_open(&storage_id)?;
                let snap = lock.read().unwrap_or_else(|e| e.into_inner()).snapshot();
                Ok::<_, zako_mem::MemError>(snap)
            })
            .await;
            match res {
                Ok(Ok(snap)) => json_response(
                    StatusCode::OK,
                    json!({
                        "id": memory_id,
                        "rev": snap.rev,
                        "budget_bytes": snap.budget_bytes,
                        "records": snap.records,
                        "edges": snap.edges,
                    })
                    .to_string(),
                ),
                Ok(Err(e)) => json_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    error_envelope(e.to_string(), "server_error", None, "memory_error"),
                ),
                Err(e) => json_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    error_envelope(e.to_string(), "server_error", None, "memory_task_error"),
                ),
            }
        }
        Method::POST => {
            let payload: Value = match serde_json::from_slice::<Value>(&body_bytes) {
                Ok(v) if v.is_object() => v,
                _ => {
                    return json_response(
                        StatusCode::BAD_REQUEST,
                        error_envelope(
                            "invalid JSON object in request body",
                            "invalid_request_error",
                            None,
                            "invalid_json",
                        ),
                    );
                }
            };
            let key = payload.get("key").and_then(|v| v.as_str()).unwrap_or("").to_owned();
            let text = payload.get("text").and_then(|v| v.as_str()).unwrap_or("").to_owned();
            if key.trim().is_empty() || text.trim().is_empty() {
                return json_response(
                    StatusCode::BAD_REQUEST,
                    error_envelope(
                        "key and text must be non-empty",
                        "invalid_request_error",
                        Some("key"),
                        "invalid_memory_record",
                    ),
                );
            }
            let trust = match payload.get("trust").and_then(|v| v.as_str()) {
                Some("user") => zako_mem::TrustTier::User,
                Some("tool") | Some("trusted") => zako_mem::TrustTier::Tool,
                _ => zako_mem::TrustTier::Assistant,
            };
            let zone = match payload.get("zone").and_then(|v| v.as_str()) {
                Some("user_rules") => zako_mem::Zone::UserRules,
                Some("trusted_facts") => zako_mem::Zone::TrustedFacts,
                Some("a_commit") => zako_mem::Zone::ACommit,
                _ => zako_mem::Zone::AssistantScratch,
            };
            let pinned = payload.get("pinned").and_then(|v| v.as_bool()).unwrap_or(false);
            let entities: Vec<String> = payload
                .get("entities")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            let res = tokio::task::spawn_blocking(move || {
                let lock = reg.get_or_open(&storage_id)?;
                let mut store = lock.write().unwrap_or_else(|e| e.into_inner());
                let prev_rev = store.rev();
                let rec = zako_mem::MemoryRecord::new(key, text, trust, zone, pinned, entities, 0);
                let outcome = store.commit(rec)?;
                let _ = store.save_cas(prev_rev)?;
                Ok::<_, zako_mem::MemError>(outcome)
            })
            .await;
            match res {
                Ok(Ok(outcome)) => json_response(
                    StatusCode::OK,
                    json!({
                        "record_id": outcome.record_id,
                        "rev": outcome.rev,
                        "evicted_count": outcome.evicted_count,
                        "total_bytes": outcome.total_bytes,
                    })
                    .to_string(),
                ),
                Ok(Err(e)) => json_response(
                    StatusCode::BAD_REQUEST,
                    error_envelope(e.to_string(), "invalid_request_error", None, "memory_commit_error"),
                ),
                Err(e) => json_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    error_envelope(e.to_string(), "server_error", None, "memory_task_error"),
                ),
            }
        }
        Method::DELETE => {
            let record_id = serde_json::from_slice::<Value>(&body_bytes)
                .ok()
                .and_then(|v| v.get("record_id").and_then(|id| id.as_u64()));
            let Some(record_id) = record_id else {
                return json_response(
                    StatusCode::BAD_REQUEST,
                    error_envelope(
                        "record_id (u64) is required in JSON body",
                        "invalid_request_error",
                        Some("record_id"),
                        "missing_record_id",
                    ),
                );
            };
            let res = tokio::task::spawn_blocking(move || {
                let lock = reg.get_or_open(&storage_id)?;
                let mut store = lock.write().unwrap_or_else(|e| e.into_inner());
                let prev_rev = store.rev();
                let deleted = store.delete_record(record_id)?;
                if deleted {
                    let _ = store.save_cas(prev_rev)?;
                }
                Ok::<_, zako_mem::MemError>((deleted, store.rev()))
            })
            .await;
            match res {
                Ok(Ok((true, rev))) => json_response(
                    StatusCode::OK,
                    json!({ "deleted": true, "record_id": record_id, "rev": rev }).to_string(),
                ),
                Ok(Ok((false, _))) => json_response(
                    StatusCode::NOT_FOUND,
                    error_envelope("memory record not found", "invalid_request_error", Some("record_id"), "not_found"),
                ),
                Ok(Err(e)) => json_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    error_envelope(e.to_string(), "server_error", None, "memory_delete_error"),
                ),
                Err(e) => json_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    error_envelope(e.to_string(), "server_error", None, "memory_task_error"),
                ),
            }
        }
        _ => json_response(
            StatusCode::METHOD_NOT_ALLOWED,
            error_envelope("method not allowed", "invalid_request_error", None, "method_not_allowed"),
        ),
    }
}

fn dispatch_error(error: DispatchError) -> Response<RespBody> {
    let (status, message, err_type, code, retry_after) = match error {
        DispatchError::Full => (
            StatusCode::TOO_MANY_REQUESTS,
            "inference queue full",
            "rate_limit_error",
            "rate_limit_exceeded",
            Some(1u64),
        ),
        DispatchError::Timeout => (
            StatusCode::SERVICE_UNAVAILABLE,
            "inference queue timed out",
            "server_error",
            "queue_timeout",
            None,
        ),
        DispatchError::Unavailable => (
            StatusCode::SERVICE_UNAVAILABLE,
            "no eligible worker",
            "server_error",
            "service_unavailable",
            None,
        ),
    };
    let mut resp = json_response(status, error_envelope(message, err_type, None, code));
    if let Some(secs) = retry_after {
        if let Ok(hv) = hyper::header::HeaderValue::from_str(&secs.to_string()) {
            resp.headers_mut().insert("retry-after", hv);
        }
    }
    resp
}

async fn collect_with_timeout(
    body: hyper::body::Incoming,
    timeout: Duration,
) -> Result<Bytes, String> {
    match tokio::time::timeout(timeout, body.collect()).await {
        Ok(Ok(collected)) => Ok(collected.to_bytes()),
        Ok(Err(e)) => Err(format!("upstream body read failed: {e}")),
        Err(_) => Err(format!("upstream body timed out after {}s", timeout.as_secs())),
    }
}

/// Extract API key or session cookie and authenticate against `AccessStore`.
pub fn authenticate_request(
    auth: &Authenticator,
    headers: &HeaderMap,
    reqs: AuthRequirements,
) -> Result<AuthContext, AuthError> {
    if let Some(raw_key) = extract_api_key(headers) {
        return auth.authenticate_api_key(&raw_key, reqs, None);
    }
    if let Some(cookie_hdr) = headers.get("cookie").and_then(|v| v.to_str().ok()) {
        if let Some(tok) = crate::auth::session::extract_session_cookie(cookie_hdr) {
            return auth.authenticate_session(&tok, reqs, None);
        }
    }
    Err(AuthError::Unauthorized("Missing credentials".into()))
}

pub fn extract_api_key(headers: &HeaderMap) -> Option<String> {
    let auth_hdr = headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok());
    let x_api_key = headers
        .get("x-api-key")
        .or_else(|| headers.get("x-goog-api-key"))
        .and_then(|v| v.to_str().ok());
    crate::auth::session::extract_bearer_or_api_key(auth_hdr, x_api_key)
}

fn is_forwardable_header(name: &hyper::header::HeaderName) -> bool {
    !(is_hop_by_hop(name)
        || *name == HOST
        || *name == CONTENT_LENGTH
        || *name == AUTHORIZATION
        || name.as_str().eq_ignore_ascii_case("cookie")
        || name.as_str().eq_ignore_ascii_case("x-api-key")
        || name.as_str().eq_ignore_ascii_case("x-goog-api-key")
        || name.as_str().eq_ignore_ascii_case("x-zako-worker-secret")
        || name.as_str().eq_ignore_ascii_case("x-zako-memory-id"))
}

fn auth_err_response(err: AuthError) -> Response<RespBody> {
    let (status, err_type, code) = match &err {
        AuthError::Unauthorized(_) => (StatusCode::UNAUTHORIZED, "auth_error", "unauthorized"),
        AuthError::Forbidden(_) => (StatusCode::FORBIDDEN, "auth_error", "forbidden"),
        AuthError::InvalidInput(_) => (StatusCode::BAD_REQUEST, "invalid_request_error", "invalid_request"),
        _ => (StatusCode::INTERNAL_SERVER_ERROR, "server_error", "internal_error"),
    };
    json_response(status, error_envelope(err.to_string(), err_type, None, code))
}

pub fn is_model_allowed(ctx: &AuthContext, model: &str) -> bool {
    let user_ok = ctx.allowed_models.is_empty()
        || ctx
            .allowed_models
            .iter()
            .any(|p| p == "*" || glob_match(p, model));
    if !user_ok {
        return false;
    }
    if let Some(pol) = &ctx.policy {
        return pol.allows_model(model);
    }
    true
}

// Keep the original request policy check. An alias also needs permission to
// use its actual target, including if the advertisement changes during retry.
fn check_serial_model(
    ctx: Option<&AuthContext>,
    requested: &str,
    canonical: Option<&str>,
) -> Result<(), AuthError> {
    if let (Some(c), Some(id)) = (ctx, canonical) {
        if !is_model_allowed(c, requested) || !is_model_allowed(c, id) {
            return Err(AuthError::Forbidden("Model not allowed for this key".into()));
        }
    }
    Ok(())
}

/// Handle `POST /internal/cluster/heartbeat`.
pub async fn handle_cluster_heartbeat(
    state: Arc<FeState>,
    headers: &HeaderMap,
    uri: &Uri,
    body_bytes: Bytes,
) -> Response<RespBody> {
    if let Some(auth) = &state.auth {
        let provided = headers
            .get("x-zako-worker-secret")
            .and_then(|v| v.to_str().ok());
        if !auth.verify_worker_header(provided) {
            return json_response(
                StatusCode::UNAUTHORIZED,
                error_envelope("invalid worker secret", "auth_error", None, "invalid_worker_secret"),
            );
        }
    }

    let payload: Value = serde_json::from_slice(&body_bytes).unwrap_or_else(|_| json!({}));
    let query_node = uri.query().and_then(|q| {
        q.split('&')
            .filter_map(|kv| kv.split_once('='))
            .find(|(k, _)| *k == "node")
            .map(|(_, v)| v.to_string())
    });
    let node_name = payload
        .get("name")
        .or_else(|| payload.get("node"))
        .or_else(|| payload.get("node_name"))
        .and_then(Value::as_str)
        .map(ToString::to_string)
        .or(query_node)
        .unwrap_or_else(|| "default".to_string());

    let node = state
        .cluster
        .apply_heartbeat(&node_name, &payload, unix_now_f64());
    json_response(
        StatusCode::OK,
        json!({"status": "ok", "registered": true, "node": node}).to_string(),
    )
}

/// Handle `POST /internal/cluster/drain`.
pub async fn handle_cluster_drain(
    state: Arc<FeState>,
    headers: &HeaderMap,
    body_bytes: Bytes,
) -> Response<RespBody> {
    if let Some(auth) = &state.auth {
        let provided = headers
            .get("x-zako-worker-secret")
            .and_then(|v| v.to_str().ok());
        if !auth.verify_worker_header(provided) {
            return json_response(
                StatusCode::UNAUTHORIZED,
                error_envelope("invalid worker secret", "auth_error", None, "invalid_worker_secret"),
            );
        }
    }
    let payload: Value = serde_json::from_slice(&body_bytes).unwrap_or_else(|_| json!({}));
    let Some(name) = payload
        .get("name")
        .or_else(|| payload.get("node"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return json_response(
            StatusCode::BAD_REQUEST,
            error_envelope("Field 'name' is required", "invalid_request_error", Some("name"), "missing_parameter"),
        );
    };
    let draining = payload
        .get("draining")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    match state
        .cluster
        .update_node_fields(name, &json!({"draining": draining}))
    {
        Some(node) => json_response(
            StatusCode::OK,
            json!({
                "draining": node.draining,
                "active_requests": node.active_requests,
                "node": node,
            })
            .to_string(),
        ),
        None => json_response(
            StatusCode::NOT_FOUND,
            error_envelope(format!("Node '{name}' not found"), "invalid_request_error", Some("name"), "not_found"),
        ),
    }
}

/// Handle `POST /internal/cluster/deregister`.
pub async fn handle_cluster_deregister(
    state: Arc<FeState>,
    headers: &HeaderMap,
    body_bytes: Bytes,
) -> Response<RespBody> {
    if let Some(auth) = &state.auth {
        let provided = headers
            .get("x-zako-worker-secret")
            .and_then(|v| v.to_str().ok());
        if !auth.verify_worker_header(provided) {
            return json_response(
                StatusCode::UNAUTHORIZED,
                error_envelope("invalid worker secret", "auth_error", None, "invalid_worker_secret"),
            );
        }
    }
    let payload: Value = serde_json::from_slice(&body_bytes).unwrap_or_else(|_| json!({}));
    let Some(name) = payload
        .get("name")
        .or_else(|| payload.get("node"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return json_response(
            StatusCode::BAD_REQUEST,
            error_envelope("Field 'name' is required", "invalid_request_error", Some("name"), "missing_parameter"),
        );
    };
    let removed = state.cluster.delete_node(name);
    json_response(
        StatusCode::OK,
        json!({"deregistered": removed, "name": name}).to_string(),
    )
}

/// Handle `POST /internal/cluster/kv-delta` (forwarded `ZkipMessage::KvDelta`).
pub async fn handle_cluster_kv_delta(
    state: Arc<FeState>,
    headers: &HeaderMap,
    body_bytes: Bytes,
) -> Response<RespBody> {
    if let Some(auth) = &state.auth {
        let provided = headers
            .get("x-zako-worker-secret")
            .and_then(|v| v.to_str().ok());
        if !auth.verify_worker_header(provided) {
            return json_response(
                StatusCode::UNAUTHORIZED,
                error_envelope("invalid worker secret", "auth_error", None, "invalid_worker_secret"),
            );
        }
    }
    let payload: Value = serde_json::from_slice(&body_bytes).unwrap_or_else(|_| json!({}));
    let Some(name) = payload
        .get("node_id")
        .or_else(|| payload.get("name"))
        .or_else(|| payload.get("node"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return json_response(
            StatusCode::BAD_REQUEST,
            error_envelope("Field 'node_id' is required", "invalid_request_error", Some("node_id"), "missing_parameter"),
        );
    };
    let model_id = payload
        .get("model_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let clear = payload.get("clear").and_then(Value::as_bool).unwrap_or(false);
    let inserted: Vec<u64> = payload
        .get("inserted")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_u64).collect())
        .unwrap_or_default();
    let evicted: Vec<u64> = payload
        .get("evicted")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_u64).collect())
        .unwrap_or_default();
    let count = state
        .cluster
        .apply_kv_delta(name, model_id, clear, &inserted, &evicted);
    json_response(
        StatusCode::OK,
        json!({"status": "ok", "node": name, "prefix_blocks": count}).to_string(),
    )
}


/// Normalize a model metadata object so `/v1/models` always exposes complete,
/// consistent capability fields matching Python `model_discovery.public_model` + `chat_ui.js`.
fn normalize_public_model(
    id: &str,
    mut obj: serde_json::Map<String, Value>,
    ctx: Option<&crate::auth::AuthContext>,
) -> Value {
    let id_lower = id.to_ascii_lowercase();
    let family_lower = obj
        .get("family")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let is_gemma = family_lower.contains("gemma") || id_lower.contains("gemma");

    obj.insert("id".into(), Value::String(id.to_string()));
    obj.insert("object".into(), Value::String("model".into()));
    obj.entry("owned_by".to_string())
        .or_insert_with(|| Value::String("zako".into()));

    // Normalize context_window from max_seq if absent.
    if obj.get("context_window").and_then(Value::as_u64).is_none() {
        if let Some(ms) = obj.get("max_seq").and_then(Value::as_u64) {
            if ms > 0 {
                obj.insert("context_window".into(), json!(ms));
            }
        }
    }
    let ctx_win = obj.get("context_window").and_then(Value::as_u64);
    let def_out = obj
        .get("default_max_tokens")
        .or_else(|| obj.get("max_output_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(32768);
    let max_out = ctx_win.map(|c| def_out.min(c)).unwrap_or(def_out).min(32768);
    obj.entry("default_max_tokens".to_string())
        .or_insert_with(|| json!(def_out));
    obj.entry("max_output_tokens".to_string())
        .or_insert_with(|| json!(max_out));

    // Normalize kv_mode from kv if absent.
    if !obj.contains_key("kv_mode") {
        if let Some(kv) = obj.get("kv").and_then(Value::as_str) {
            obj.insert("kv_mode".into(), Value::String(kv.to_string()));
        }
    }
    if !obj.contains_key("engine_state") {
        if let Some(st) = obj.get("state").and_then(Value::as_str) {
            obj.insert("engine_state".into(), Value::String(st.to_string()));
        }
    }
    if !obj.contains_key("family") {
        obj.insert(
            "family".into(),
            Value::String(if is_gemma { "gemma4" } else { "qwen4" }.into()),
        );
    }

    // Capabilities: thinking, reasoning efforts, vision, audio.
    obj.entry("supports_thinking".to_string())
        .or_insert_with(|| Value::Bool(true));
    obj.entry("default_reasoning_effort".to_string())
        .or_insert_with(|| Value::String("high".into()));
    let needs_efforts = obj
        .get("reasoning_efforts")
        .and_then(Value::as_array)
        .map(|a| a.is_empty())
        .unwrap_or(true);
    if needs_efforts {
        let efforts = if is_gemma {
            json!(["off", "high"])
        } else {
            json!(["off", "low", "high", "xhigh"])
        };
        obj.insert("reasoning_efforts".into(), efforts);
    }
    obj.entry("supports_vision".to_string())
        .or_insert_with(|| Value::Bool(false));
    obj.entry("supports_audio".to_string())
        .or_insert_with(|| Value::Bool(false));

    // Apply tenant-scoped limits when authenticated.
    if let Some(c) = ctx {
        let model_ctx = obj.get("context_window").and_then(Value::as_i64);
        let eff_ctx = if c.eff_max_ctx > 0 {
            Some(model_ctx.map(|mc| mc.min(c.eff_max_ctx)).unwrap_or(c.eff_max_ctx))
        } else {
            model_ctx
        };
        let model_out = obj.get("max_output_tokens").and_then(Value::as_i64);
        let mut eff_out = if c.eff_max_tokens > 0 {
            Some(model_out.map(|mo| mo.min(c.eff_max_tokens)).unwrap_or(c.eff_max_tokens))
        } else {
            model_out
        };
        if let (Some(ec), Some(eo)) = (eff_ctx, eff_out) {
            eff_out = Some(ec.min(eo));
        }
        if let Some(ec) = eff_ctx {
            obj.insert("context_window".into(), json!(ec));
        }
        if let Some(eo) = eff_out {
            obj.insert("max_output_tokens".into(), json!(eo));
        }
        let conc_cap = obj
            .get("max_concurrent")
            .or_else(|| obj.get("execution_slots"))
            .and_then(Value::as_i64);
        let eff_conc = if c.eff_max_concurrent > 0 {
            Some(conc_cap.map(|mc| mc.min(c.eff_max_concurrent)).unwrap_or(c.eff_max_concurrent))
        } else {
            conc_cap
        };
        obj.insert(
            "limits".into(),
            json!({
                "max_context_tokens": eff_ctx,
                "max_output_tokens": eff_out,
                "max_requests_per_minute": c.eff_max_rpm,
                "max_concurrent_requests": eff_conc,
            }),
        );
    }

    Value::Object(obj)
}

/// Handle `GET /v1/models` using live cluster registry + `model_configs` + role/policy filtering.
pub fn handle_list_models(
    state: Arc<FeState>,
    headers: &HeaderMap,
) -> Response<RespBody> {
    let ctx = if let Some(auth) = &state.auth {
        match authenticate_request(auth, headers, AuthRequirements::default()) {
            Ok(c) => Some(c),
            Err(e) => return auth_err_response(e),
        }
    } else {
        None
    };

    let mut aggregated = state.cluster.aggregated_models();
    if let Some(store) = &state.store {
        if let Ok(cfgs) = store.list_model_configs() {
            for cfg in cfgs {
                if !cfg.enabled {
                    continue;
                }
                let entry = aggregated.entry(cfg.model_id.clone()).or_insert_with(|| {
                    json!({
                        "id": cfg.model_id,
                        "object": "model",
                        "owned_by": "zako",
                        "metadata_source": "model_config",
                    })
                });
                if let Some(obj) = entry.as_object_mut() {
                    if !obj.contains_key("context_window") && cfg.max_ctx > 0 {
                        obj.insert("context_window".into(), json!(cfg.max_ctx));
                    }
                    if !obj.contains_key("max_output_tokens") && cfg.max_tokens > 0 {
                        obj.insert("max_output_tokens".into(), json!(cfg.max_tokens));
                    }
                    if !obj.contains_key("default_max_tokens") && cfg.max_tokens > 0 {
                        obj.insert("default_max_tokens".into(), json!(cfg.max_tokens));
                    }
                    if !obj.contains_key("kv_mode") && !cfg.kv_mode.is_empty() {
                        obj.insert("kv_mode".into(), json!(cfg.kv_mode));
                    }
                    if !obj.contains_key("track") && !cfg.track.is_empty() && cfg.track != "auto" {
                        obj.insert("track".into(), json!(cfg.track));
                    }
                    if !obj.contains_key("weight_format") && !cfg.quant.is_empty() {
                        obj.insert("weight_format".into(), json!(cfg.quant));
                    }
                    if !obj.contains_key("execution_slots") && cfg.max_slots > 0 {
                        obj.insert("execution_slots".into(), json!(cfg.max_slots));
                        obj.insert("max_concurrent".into(), json!(cfg.max_slots));
                    }
                }
            }
        }
    }

    let data: Vec<Value> = aggregated
        .into_iter()
        .filter(|(m, _)| ctx.as_ref().map(|c| is_model_allowed(c, m)).unwrap_or(true))
        .map(|(id, val)| {
            let obj = val.as_object().cloned().unwrap_or_default();
            normalize_public_model(&id, obj, ctx.as_ref())
        })
        .collect();

    json_response(
        StatusCode::OK,
        json!({"object": "list", "data": data}).to_string(),
    )
}

#[derive(Clone, Copy)]
enum ProtocolKind {
    OpenAi,
    Anthropic,
    Responses,
    Gemini,
}

/// Unified handler for inference endpoints:
/// - `/v1/chat/completions`, `/v1/completions`
/// - `/v1/messages`
/// - `/v1/responses`
/// - `/v1beta/models/{model}:generateContent` | `:streamGenerateContent`
pub async fn handle_inference(
    state: Arc<FeState>,
    method: Method,
    path: &str,
    path_and_query: &str,
    headers: HeaderMap,
    body_bytes: Bytes,
) -> Response<RespBody> {
    let ctx = if let Some(auth) = &state.auth {
        match authenticate_request(auth, &headers, AuthRequirements::default()) {
            Ok(c) => Some(c),
            Err(e) => return auth_err_response(e),
        }
    } else {
        None
    };

    // Parse protocol & normalize request payload into OpenAI format for translation routes.
    // Keep the single parsed OpenAI `Value` so routing/quota inspection avoids re-parsing
    // multi-megabyte multimodal JSON bodies multiple times on the hot path.
    let (kind, requested_model, is_stream, upstream_path, mut forward_bytes, mut parsed_forward) =
        if path == "/v1/messages" {
            let Ok(payload) = serde_json::from_slice::<Value>(&body_bytes) else {
                return json_response(
                    StatusCode::BAD_REQUEST,
                    json!({"error": {"message": "invalid JSON body"}}).to_string(),
                );
            };
            let req_model = payload
                .get("model")
                .and_then(Value::as_str)
                .map(ToString::to_string);
            let stream = payload.get("stream").and_then(Value::as_bool).unwrap_or(false);
            let oai = anthropic_to_openai_request(&payload);
            let out = Bytes::from(serde_json::to_vec(&oai).unwrap_or_default());
            (
                ProtocolKind::Anthropic,
                req_model,
                stream,
                "/v1/chat/completions".to_string(),
                out,
                Some(oai),
            )
        } else if path == "/v1/responses" {
            let Ok(payload) = serde_json::from_slice::<Value>(&body_bytes) else {
                return json_response(
                    StatusCode::BAD_REQUEST,
                    json!({"error": {"message": "invalid JSON body"}}).to_string(),
                );
            };
            let req_model = payload
                .get("model")
                .and_then(Value::as_str)
                .map(ToString::to_string);
            let stream = payload.get("stream").and_then(Value::as_bool).unwrap_or(false);
            let oai = responses_to_openai_request(&payload);
            let out = Bytes::from(serde_json::to_vec(&oai).unwrap_or_default());
            (
                ProtocolKind::Responses,
                req_model,
                stream,
                "/v1/chat/completions".to_string(),
                out,
                Some(oai),
            )
        } else if let Some(rest) = path.strip_prefix("/v1beta/models/") {
            let (model_part, stream) = if let Some(m) = rest.strip_suffix(":streamGenerateContent") {
                (m, true)
            } else if let Some(m) = rest.strip_suffix(":generateContent") {
                (m, false)
            } else {
                return json_response(
                    StatusCode::NOT_FOUND,
                    json!({"error": {"message": "unsupported Gemini endpoint"}}).to_string(),
                );
            };
            let Ok(payload) = serde_json::from_slice::<Value>(&body_bytes) else {
                return json_response(
                    StatusCode::BAD_REQUEST,
                    json!({"error": {"message": "invalid JSON body"}}).to_string(),
                );
            };
            let mut oai = gemini_to_openai_request(&payload, model_part);
            if stream {
                oai["stream"] = json!(true);
            }
            let out = Bytes::from(serde_json::to_vec(&oai).unwrap_or_default());
            (
                ProtocolKind::Gemini,
                Some(model_part.to_string()),
                stream,
                "/v1/chat/completions".to_string(),
                out,
                Some(oai),
            )
        } else {
            let parsed = serde_json::from_slice::<Value>(&body_bytes).ok();
            let req_model = parsed
                .as_ref()
                .and_then(|v| v.get("model"))
                .and_then(Value::as_str)
                .map(ToString::to_string);
            let stream = parsed
                .as_ref()
                .and_then(|v| v.get("stream"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            (
                ProtocolKind::OpenAi,
                req_model,
                stream,
                path_and_query.to_string(),
                body_bytes,
                parsed,
            )
        };


    let client_wants_usage = parsed_forward
        .as_ref()
        .and_then(|v| v.get("stream_options"))
        .and_then(|o| o.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let strip_usage_chunk = matches!(kind, ProtocolKind::OpenAi) && is_stream && !client_wants_usage;
    let mut forward_bytes = forward_bytes;
    let mut parsed_forward = parsed_forward;
    if is_stream && !client_wants_usage {
        if let Some(Value::Object(ref mut obj)) = parsed_forward {
            match obj.get_mut("stream_options") {
                Some(Value::Object(so)) => {
                    so.insert("include_usage".to_string(), json!(true));
                }
                _ => {
                    obj.insert("stream_options".to_string(), json!({"include_usage": true}));
                }
            }
            if let Ok(encoded) = serde_json::to_vec(obj) {
                forward_bytes = Bytes::from(encoded);
            }
        }
    }

    // Track 3: strictly opt-in bounded gateway memory (`X-Zako-Memory-Id`).
    // Zero overhead when the header is absent.
    let mut memory_status: Option<&'static str> = None;
    if let Some(raw_mid) = headers
        .get("x-zako-memory-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if let Err(e) = zako_mem::validate_memory_id(raw_mid) {
            return json_response(
                StatusCode::BAD_REQUEST,
                error_envelope(
                    format!("invalid X-Zako-Memory-Id: {e}"),
                    "invalid_request_error",
                    Some("X-Zako-Memory-Id"),
                    "invalid_memory_id",
                ),
            );
        }
        match (&state.memory, parsed_forward.as_mut()) {
            (None, _) => {
                memory_status = Some("disabled");
            }
            (Some(reg), Some(val)) => {
                memory_status = Some("active");
                if let Some(query) = zako_mem::assemble::extract_latest_user_query(val) {
                    let reg = Arc::clone(reg);
                    let mid = scoped_memory_id(ctx.as_ref(), raw_mid);
                    let recalled = tokio::task::spawn_blocking(move || {
                        reg.recall(&mid, &query, &zako_mem::RetrievalParams::default())
                    })
                    .await
                    .ok()
                    .and_then(Result::ok);
                    if let Some(recalled) = recalled {
                        if !recalled.items.is_empty()
                            && zako_mem::assemble::inject_into_openai_value(val, &recalled.items)
                        {
                            if let Ok(bytes) = serde_json::to_vec(val) {
                                forward_bytes = Bytes::from(bytes);
                            }
                        }
                    }
                }
            }
            (Some(_), None) => {
                memory_status = Some("active");
            }
        }
    }
    let model_ref = requested_model.as_deref().unwrap_or("");
    let est_tokens = match parsed_forward.as_ref() {
        Some(v) => crate::router::estimate_prompt_tokens_from_value(v, forward_bytes.len()) as u64,
        None => (forward_bytes.len() / 4) as u64,
    };
    let mut quota: Option<QuotaReservation> = None;

    if let (Some(auth), Some(c)) = (&state.auth, &ctx) {
        if !model_ref.is_empty() && !is_model_allowed(c, model_ref) {
            return json_response(
                StatusCode::FORBIDDEN,
                json!({"error": {
                    "message": format!("model '{model_ref}' not allowed for this key"),
                    "type": "permission_error",
                    "param": "model",
                    "code": "model_not_allowed"
                }})
                .to_string(),
            );
        }
        let canonical = state.cluster.serial_model(model_ref);
        if let Err(e) = check_serial_model(Some(c), model_ref, canonical.as_deref()) {
            return auth_err_response(e);
        }
        match auth.reserve_key_policy(c, requested_model.as_deref(), est_tokens, None) {
            Ok(reservation) => quota = reservation,
            Err(decision) => {
                let status = StatusCode::from_u16(decision.status_code)
                    .unwrap_or(StatusCode::TOO_MANY_REQUESTS);
                let err_type = if status == StatusCode::TOO_MANY_REQUESTS {
                    "rate_limit_error"
                } else {
                    "policy_error"
                };
                let err_code = if status == StatusCode::TOO_MANY_REQUESTS {
                    "rate_limit_exceeded"
                } else {
                    "policy_denied"
                };
                let mut resp = json_response(
                    status,
                    json!({"error": {
                        "message": decision.message,
                        "type": err_type,
                        "param": null,
                        "code": err_code
                    }})
                    .to_string(),
                );
                if let Some(secs) = decision.retry_after_s.filter(|&s| s > 0) {
                    if let Ok(hv) = hyper::header::HeaderValue::from_str(&secs.to_string()) {
                        resp.headers_mut().insert("retry-after", hv);
                    }
                }
                return resp;
            }
        }
    }

    let group_hint = headers.get("x-zako-routing-group").and_then(|v| v.to_str().ok());
    let session_id = headers.get("x-zako-session-id").and_then(|v| v.to_str().ok()).map(str::trim).filter(|s| !s.is_empty());
    let mut exclude = Vec::new();
    let max_attempts = state.cluster.list_nodes().len().max(1);
    let mut last_err = String::new();
    let output_reserve = parsed_forward
        .as_ref()
        .map(crate::router::estimate_output_reserve_tokens_from_value)
        .unwrap_or(crate::router::DEFAULT_MIN_OUTPUT_RESERVE_TOKENS);
    let require_vision = parsed_forward
        .as_ref()
        .is_some_and(crate::router::request_has_vision_from_value);
    let require_audio = parsed_forward
        .as_ref()
        .is_some_and(crate::router::request_has_audio_from_value);
    let mut min_ctx_tokens = est_tokens.saturating_add(output_reserve);
    let mut last_ctx_err: Option<(StatusCode, Bytes)> = None;
    let mut last_mem_err: Option<(StatusCode, Bytes)> = None;

    let req_now = unix_now_f64();
    let req_content = parsed_forward
        .as_ref()
        .map(extract_request_content)
        .unwrap_or_else(|| String::from_utf8_lossy(&forward_bytes).chars().take(4096).collect());
    let mut req_guard = Some(RequestLogGuard::start(
        Arc::clone(&state.request_log),
        RequestLogEntry {
            id: RequestLogTracker::next_id(req_now),
            created_at: req_now,
            finished_at: None,
            status: "in_flight".into(),
            http_status: None,
            user_id: ctx.as_ref().map(|c| c.user_id.clone()).unwrap_or_default(),
            username: ctx.as_ref().map(|c| c.username.clone()).unwrap_or_else(|| "anonymous".into()),
            key_id: ctx.as_ref().and_then(|c| if c.key_id.is_empty() { None } else { Some(c.key_id.clone()) }),
            key_name: ctx.as_ref().and_then(|c| c.key_name.clone()),
            key_prefix: ctx.as_ref().and_then(|c| c.key_prefix.clone()),
            auth_method: ctx.as_ref().map(|c| c.auth_method.clone()).unwrap_or_else(|| "open".into()),
            endpoint: path.to_string(),
            model: model_ref.to_string(),
            node: None,
            stream: is_stream,
            prompt_tokens: 0,
            completion_tokens: 0,
            latency_ms: 0.0,
            request_content: req_content,
            response_content: String::new(),
        },
    ));

    for attempt in 0..max_attempts {
        let (node, mut lease) = match state.cluster.reserve_for_request_with_session(
            model_ref,
            group_hint,
            &exclude,
            ctx.as_ref().map(|c| (c.user_id.as_str(), c.eff_max_concurrent)),
            session_id,
            &forward_bytes,
            parsed_forward.as_ref(),
            min_ctx_tokens,
            require_vision,
            require_audio,
        ).await {
            Ok(pair) => pair,
            Err(DispatchError::Unavailable)
                if !exclude.is_empty() || !state.cluster.is_serial(model_ref) => break,
            Err(err) => {
                let resp = dispatch_error(err);
                if let Some(g) = req_guard.take() {
                    g.finish_error(resp.status().as_u16() as i64, format!("[error] dispatch failed ({})", resp.status().as_u16()));
                }
                return resp;
            }
        };
        if let Err(e) = check_serial_model(ctx.as_ref(), model_ref, lease.serial_model.as_deref()) {
            let msg = format!("[error] {e}");
            let resp = auth_err_response(e);
            if let Some(g) = req_guard.take() {
                g.finish_error(resp.status().as_u16() as i64, msg);
            }
            return resp;
        }
        exclude.push(node.name.clone());
        if let Some(ref g) = req_guard { g.set_node(&node.name); }

        let target_uri: Uri = match format!("{}{}", node.base_url, upstream_path).parse() {
            Ok(u) => u,
            Err(e) => {
                last_err = format!("invalid upstream uri: {e}");
                continue;
            }
        };

        let mut builder = Request::builder().method(method.clone()).uri(target_uri);
        for (name, val) in &headers {
            if !is_forwardable_header(name) {
                continue;
            }
            builder = builder.header(name, val.clone());
        }
        builder = builder.header(CONTENT_TYPE, "application/json");
        if let Some(wk) = &state.config.worker_secret {
            if !wk.trim().is_empty() && node.worker_origin().is_some() {
                builder = builder.header("x-zako-worker-secret", wk.as_str());
            }
        }

        let upstream_req = match builder.body(Full::new(forward_bytes.clone())) {
            Ok(r) => r,
            Err(e) => {
                last_err = e.to_string();
                continue;
            }
        };

        let upstream_header_timeout = state.config.upstream_timeout_secs.max(1);
        let upstream_timeout = Duration::from_secs(upstream_header_timeout);
        let upstream_started = Instant::now();
        let upstream_res = match tokio::time::timeout(
            upstream_timeout,
            state.client.request(upstream_req),
        )
        .await
        {
            Ok(r) => r,
            Err(_) => {
                // Pre-first-byte timeout: record failure for circuit breaker and retry next eligible peer.
                last_err = format!(
                    "upstream {} timed out waiting for response headers after {}s",
                    node.name, upstream_header_timeout
                );
                state.cluster.record_upstream_error(&node.name, last_err.clone(), unix_now_f64());
                continue;
            }
        };
        match upstream_res {
            Ok(upstream_resp) => {
                let status = upstream_resp.status();
                let resp_headers = upstream_resp.headers().clone();
                let upstream_is_sse = resp_headers
                    .get(CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok())
                    .map(|ct| ct.contains("text/event-stream"))
                    .unwrap_or(false);

                if !status.is_success() {
                    let body = collect_with_timeout(upstream_resp.into_body(), upstream_timeout)
                        .await
                        .unwrap_or_default();
                    state.metrics.observe_upstream_duration(upstream_started.elapsed());
                    if is_context_length_exceeded(status, &body) && attempt + 1 < max_attempts {
                        if let Some(node_ctx) = node.model_max_seq(model_ref) {
                            min_ctx_tokens = min_ctx_tokens.max(node_ctx.saturating_add(1));
                        }
                        last_ctx_err = Some((status, body));
                        continue;
                    }
                    if status == StatusCode::INSUFFICIENT_STORAGE {
                        let mem_body = if body.is_empty() {
                            Bytes::from(error_envelope(
                                "Insufficient worker memory to load this model",
                                "server_error",
                                None,
                                "insufficient_memory",
                            ))
                        } else {
                            body
                        };
                        last_mem_err = Some((status, mem_body));
                        if attempt + 1 < max_attempts {
                            continue;
                        }
                        break;
                    }
                    if matches!(
                        status,
                        StatusCode::INTERNAL_SERVER_ERROR
                            | StatusCode::BAD_GATEWAY
                            | StatusCode::SERVICE_UNAVAILABLE
                            | StatusCode::GATEWAY_TIMEOUT
                    ) {
                        last_err = format!("upstream {} returned {}", node.name, status.as_u16());
                        let now_err = unix_now_f64();
                        state.cluster.record_upstream_error(&node.name, last_err.clone(), now_err);
                        if attempt + 1 < max_attempts {
                            continue;
                        }
                    }
                    let err_ts = unix_now_f64();
                    if let (Some(buf), Some(c)) = (&state.usage_buffer, &ctx) {
                        buf.record(UsageEvent {
                            user_id: c.user_id.clone(),
                            key_id: if c.key_id.is_empty() { None } else { Some(c.key_id.clone()) },
                            model: model_ref.to_string(),
                            prompt_tokens: 0,
                            completion_tokens: 0,
                            error: true,
                            latency_ms: lease.elapsed_ms(),
                            timestamp: err_ts,
                        });
                    }
                    if let Some(g) = req_guard.take() {
                        let err_txt = serde_json::from_slice::<Value>(&body)
                            .map(|v| extract_response_content(&v))
                            .unwrap_or_else(|_| String::from_utf8_lossy(&body).into_owned());
                        g.finish(status.as_u16() as i64, true, 0, 0, lease.elapsed_ms(), err_txt, err_ts);
                    }
                    return Response::builder()
                        .status(status)
                        .header(CONTENT_TYPE, "application/json")
                        .body(Full::new(body).map_err(|n| match n {}).boxed())
                        .expect("valid error response");
                }

                state.cluster.record_upstream_success(&node.name);

                // Non-streaming translation or OpenAI passthrough.
                if matches!(kind, ProtocolKind::OpenAi) {
                    if upstream_is_sse || is_stream {
                        let mut out_builder = Response::builder().status(status);
                        for (n, v) in &resp_headers {
                            if !is_hop_by_hop(n)
                                && n != CACHE_CONTROL
                                && n.as_str() != "x-accel-buffering"
                            {
                                out_builder = out_builder.header(n, v);
                            }
                        }
                        out_builder = out_builder
                            .header(CACHE_CONTROL, "no-cache, no-transform")
                            .header("x-accel-buffering", "no")
                            .header("x-zako-node", node.name.as_str());
                        if let Some(st) = memory_status {
                            out_builder = out_builder.header("x-zako-memory-status", st);
                        }
                        let keepalive = (state.config.sse_keepalive_secs > 0)
                            .then(|| Duration::from_secs(state.config.sse_keepalive_secs));
                        let body = TranslatedSseBody::passthrough(
                            upstream_resp.into_body(),
                            lease,
                            state.usage_buffer.clone(),
                            ctx,
                            model_ref.to_string(),
                        )
                        .with_quota(quota.take())
                        .with_metrics(Arc::clone(&state.metrics), upstream_started)
                        .with_keepalive(keepalive)
                        .with_request_log(req_guard.take())
                        .with_strip_usage_chunk(strip_usage_chunk);
                        return out_builder.body(body.boxed()).expect("valid sse response");
                    }
                    let ttft = upstream_started.elapsed();
                    state.metrics.observe_upstream_ttft(ttft);
                    lease.observe_ttft_ms(ttft.as_secs_f64() * 1000.0);
                    let body_bytes = match collect_with_timeout(upstream_resp.into_body(), upstream_timeout).await {
                        Ok(b) => b,
                        Err(err) => {
                            state.metrics.observe_upstream_duration(upstream_started.elapsed());
                            settle_quota(quota.take(), None);
                            if let (Some(buf), Some(c)) = (&state.usage_buffer, &ctx) {
                                buf.record(UsageEvent {
                                    user_id: c.user_id.clone(),
                                    key_id: if c.key_id.is_empty() { None } else { Some(c.key_id.clone()) },
                                    model: model_ref.to_string(),
                                    prompt_tokens: 0,
                                    completion_tokens: 0,
                                    error: true,
                                    latency_ms: lease.elapsed_ms(),
                                    timestamp: unix_now_f64(),
                                });
                            }
                            return json_response(
                                StatusCode::GATEWAY_TIMEOUT,
                                error_envelope(err, "server_error", None, "upstream_timeout"),
                            );
                        }
                    };
                    state.metrics.observe_upstream_duration(upstream_started.elapsed());
                    record_usage_from_json(
                        &state.usage_buffer,
                        &ctx,
                        model_ref,
                        &body_bytes,
                        &mut lease,
                        &mut quota,
                    );
                    if let Some(g) = req_guard.take() {
                        let parsed_resp = serde_json::from_slice::<Value>(&body_bytes).ok();
                        let pt = parsed_resp.as_ref().and_then(|v| v.get("usage")).and_then(|u| u.get("prompt_tokens")).and_then(Value::as_i64).unwrap_or(0);
                        let ct = parsed_resp.as_ref().and_then(|v| v.get("usage")).and_then(|u| u.get("completion_tokens")).and_then(Value::as_i64).unwrap_or(0);
                        let is_err = !status.is_success() || parsed_resp.as_ref().is_some_and(|v| !v["error"].is_null());
                        let txt = parsed_resp.as_ref().map(extract_response_content).unwrap_or_else(|| String::from_utf8_lossy(&body_bytes).into_owned());
                        g.finish(status.as_u16() as i64, is_err, pt, ct, lease.elapsed_ms(), txt, unix_now_f64());
                    }
                    let mut b = Response::builder()
                        .status(status)
                        .header(CONTENT_TYPE, "application/json")
                        .header("x-zako-node", node.name.as_str());
                    if let Some(st) = memory_status {
                        b = b.header("x-zako-memory-status", st);
                    }
                    return b
                        .body(Full::new(body_bytes).map_err(|n| match n {}).boxed())
                        .expect("valid json response");
                }

                // Translated protocol (Anthropic / Responses / Gemini)
                if upstream_is_sse || is_stream {
                    let translator = match kind {
                        ProtocolKind::Anthropic => StreamTranslator::Anthropic(
                            AnthropicStreamTranslator::new(requested_model.clone(), None),
                        ),
                        ProtocolKind::Responses => StreamTranslator::Responses(
                            ResponsesStreamTranslator::new(requested_model.clone(), None),
                        ),
                        ProtocolKind::Gemini => {
                            StreamTranslator::Gemini(GeminiStreamTranslator::new())
                        }
                        ProtocolKind::OpenAi => unreachable!(),
                    };
                    let keepalive = (state.config.sse_keepalive_secs > 0)
                        .then(|| Duration::from_secs(state.config.sse_keepalive_secs));
                    let body = TranslatedSseBody::translated(
                        upstream_resp.into_body(),
                        translator,
                        lease,
                        state.usage_buffer.clone(),
                        ctx,
                        model_ref.to_string(),
                    )
                    .with_quota(quota.take())
                    .with_metrics(Arc::clone(&state.metrics), upstream_started)
                    .with_keepalive(keepalive)
                    .with_request_log(req_guard.take());
                    let mut b = Response::builder()
                        .status(StatusCode::OK)
                        .header(CONTENT_TYPE, "text/event-stream")
                        .header(CACHE_CONTROL, "no-cache, no-transform")
                        .header("x-accel-buffering", "no")
                        .header("x-zako-node", node.name.as_str());
                    if let Some(st) = memory_status {
                        b = b.header("x-zako-memory-status", st);
                    }
                    return b.body(body.boxed()).expect("valid translated sse response");
                }

                let ttft = upstream_started.elapsed();
                state.metrics.observe_upstream_ttft(ttft);
                lease.observe_ttft_ms(ttft.as_secs_f64() * 1000.0);
                let raw = match collect_with_timeout(upstream_resp.into_body(), upstream_timeout).await {
                    Ok(b) => b,
                    Err(err) => {
                        state.metrics.observe_upstream_duration(upstream_started.elapsed());
                        settle_quota(quota.take(), None);
                        if let (Some(buf), Some(c)) = (&state.usage_buffer, &ctx) {
                            buf.record(UsageEvent {
                                user_id: c.user_id.clone(),
                                key_id: if c.key_id.is_empty() { None } else { Some(c.key_id.clone()) },
                                model: model_ref.to_string(),
                                prompt_tokens: 0,
                                completion_tokens: 0,
                                error: true,
                                latency_ms: lease.elapsed_ms(),
                                timestamp: unix_now_f64(),
                            });
                        }
                        return json_response(
                            StatusCode::GATEWAY_TIMEOUT,
                            error_envelope(err, "server_error", None, "upstream_timeout"),
                        );
                    }
                };
                state.metrics.observe_upstream_duration(upstream_started.elapsed());
                let oai_resp: Value = serde_json::from_slice(&raw).map(|val: Value| {
                    if val.is_object() && val["error"].is_null() {
                        lease.success();
                        if let Some(u) = val.get("usage") {
                            let pt = u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0);
                            if pt > 0 {
                                lease.observe_prefix_usage(pt, extract_cached_tokens(u));
                            }
                        }
                    }
                    val
                }).unwrap_or_else(|_| json!({}));
                record_usage_from_value(
                    &state.usage_buffer,
                    &ctx,
                    model_ref,
                    &oai_resp,
                    lease.elapsed_ms(),
                    &mut quota,
                );
                if let Some(g) = req_guard.take() {
                    let pt = oai_resp.get("usage").and_then(|u| u.get("prompt_tokens")).and_then(Value::as_i64).unwrap_or(0);
                    let ct = oai_resp.get("usage").and_then(|u| u.get("completion_tokens")).and_then(Value::as_i64).unwrap_or(0);
                    let is_err = !status.is_success() || !oai_resp["error"].is_null();
                    let txt = extract_response_content(&oai_resp);
                    g.finish(status.as_u16() as i64, is_err, pt, ct, lease.elapsed_ms(), txt, unix_now_f64());
                }
                let translated = match kind {
                    ProtocolKind::Anthropic => {
                        openai_to_anthropic_response(&oai_resp, requested_model.as_deref())
                    }
                    ProtocolKind::Responses => {
                        openai_to_responses_response(&oai_resp, requested_model.as_deref())
                    }
                    ProtocolKind::Gemini => openai_to_gemini_response(&oai_resp),
                    ProtocolKind::OpenAi => oai_resp,
                };
                let mut resp = json_response(StatusCode::OK, translated.to_string());
                if let Some(st) = memory_status {
                    resp.headers_mut().insert(
                        "x-zako-memory-status",
                        hyper::header::HeaderValue::from_static(st),
                    );
                }
                return resp;
            }
            Err(e) => {
                let now_err = unix_now_f64();
                state
                    .cluster
                    .record_upstream_error(&node.name, e.to_string(), now_err);
                last_err = format!("node {} failed: {e}", node.name);
            }
        }
    }

    if let Some((status, body)) = last_ctx_err.or(last_mem_err) {
        if let (Some(buf), Some(c)) = (&state.usage_buffer, &ctx) {
            buf.record(UsageEvent {
                user_id: c.user_id.clone(),
                key_id: if c.key_id.is_empty() { None } else { Some(c.key_id.clone()) },
                model: model_ref.to_string(),
                prompt_tokens: 0,
                completion_tokens: 0,
                error: true,
                latency_ms: 0.0,
                timestamp: unix_now_f64(),
            });
        }
        return Response::builder()
            .status(status)
            .header(CONTENT_TYPE, "application/json")
            .body(Full::new(body).map_err(|n| match n {}).boxed())
            .expect("valid context error response");
    }

    if exclude.is_empty() && !model_ref.is_empty() && !state.cluster.is_serial(model_ref) {
        let nodes = state.cluster.list_nodes();
        let has_healthy_node = nodes
            .iter()
            .any(|n| n.healthy && !n.draining && !n.models.is_empty());
        let known_model = nodes
            .iter()
            .any(|n| !n.models.is_empty() && n.supports_model(model_ref))
            || state
                .cluster
                .list_routing_groups()
                .iter()
                .any(|g| g.name == model_ref);
        if has_healthy_node && !known_model {
            let msg = format!("model '{model_ref}' not found");
            if let Some(g) = req_guard.take() {
                g.finish_error(StatusCode::NOT_FOUND.as_u16() as i64, format!("[error] {msg}"));
            }
            return json_response(
                StatusCode::NOT_FOUND,
                error_envelope(
                    msg,
                    "invalid_request_error",
                    Some("model"),
                    "model_not_found",
                ),
            );
        }
        if has_healthy_node && known_model && (require_audio || require_vision) {
            let model_nodes: Vec<_> = nodes
                .iter()
                .filter(|n| {
                    n.healthy && !n.draining && !n.models.is_empty() && n.supports_model(model_ref)
                })
                .collect();
            if require_audio
                && !model_nodes.is_empty()
                && !model_nodes.iter().any(|n| n.model_supports_audio(model_ref))
            {
                let msg = format!("model '{model_ref}' does not support audio input");
                if let Some(g) = req_guard.take() {
                    g.finish_error(StatusCode::BAD_REQUEST.as_u16() as i64, format!("[error] {msg}"));
                }
                return json_response(
                    StatusCode::BAD_REQUEST,
                    error_envelope(
                        msg,
                        "invalid_request_error",
                        Some("messages"),
                        "audio_not_supported",
                    ),
                );
            }
            if require_vision
                && !model_nodes.is_empty()
                && !model_nodes.iter().any(|n| n.model_supports_vision(model_ref))
            {
                let msg = format!("model '{model_ref}' does not support vision input");
                if let Some(g) = req_guard.take() {
                    g.finish_error(StatusCode::BAD_REQUEST.as_u16() as i64, format!("[error] {msg}"));
                }
                return json_response(
                    StatusCode::BAD_REQUEST,
                    error_envelope(
                        msg,
                        "invalid_request_error",
                        Some("messages"),
                        "vision_not_supported",
                    ),
                );
            }
        }
    }

    let msg = format!("all upstream nodes failed: {last_err}");
    if let Some(g) = req_guard.take() {
        g.finish_error(StatusCode::BAD_GATEWAY.as_u16() as i64, format!("[error] {msg}"));
    }
    json_response(
        StatusCode::BAD_GATEWAY,
        error_envelope(
            msg,
            "server_error",
            None,
            "upstream_unavailable",
        ),
    )
}

fn is_context_length_exceeded(status: StatusCode, body: &[u8]) -> bool {
    status == StatusCode::BAD_REQUEST
        && std::str::from_utf8(body)
            .map(|s| s.to_ascii_lowercase().contains("context_length_exceeded"))
            .unwrap_or(false)
}

/// Handle `POST /v1/audio/transcriptions` (validates multipart/WAV then forwards upstream).
pub async fn handle_audio_transcription(
    state: Arc<FeState>,
    headers: HeaderMap,
    body_bytes: Bytes,
) -> Response<RespBody> {
    let ctx = if let Some(auth) = &state.auth {
        match authenticate_request(auth, &headers, AuthRequirements::default()) {
            Ok(c) => Some(c),
            Err(e) => return auth_err_response(e),
        }
    } else {
        None
    };

    let content_type = headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let parsed = match parse_transcription_request(content_type, &body_bytes) {
        Ok(r) => r,
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                error_envelope(e.to_string(), "invalid_request_error", None, "invalid_request"),
            );
        }
    };

    let model_ref = parsed.model.as_str();
    if let (Some(auth), Some(c)) = (&state.auth, &ctx) {
        if !model_ref.is_empty() && !is_model_allowed(c, model_ref) {
            return json_response(
                StatusCode::FORBIDDEN,
                error_envelope(
                    format!("model '{model_ref}' not allowed for this key"),
                    "auth_error",
                    Some("model"),
                    "model_not_allowed",
                ),
            );
        }
        let canonical = state.cluster.serial_model(model_ref);
        if let Err(e) = check_serial_model(Some(c), model_ref, canonical.as_deref()) {
            return auth_err_response(e);
        }
        let decision = auth.enforce_key_policy(
            c,
            if model_ref.is_empty() { None } else { Some(model_ref) },
            0,
            None,
        );
        if !decision.allowed {
            let status = StatusCode::from_u16(decision.status_code)
                .unwrap_or(StatusCode::TOO_MANY_REQUESTS);
            let (err_type, err_code) = if status == StatusCode::TOO_MANY_REQUESTS {
                ("rate_limit_error", "rate_limit_exceeded")
            } else {
                ("policy_error", "policy_denied")
            };
            let mut resp = json_response(
                status,
                error_envelope(decision.message, err_type, None, err_code),
            );
            if let Some(secs) = decision.retry_after_s.filter(|&s| s > 0) {
                if let Ok(hv) = hyper::header::HeaderValue::from_str(&secs.to_string()) {
                    resp.headers_mut().insert("retry-after", hv);
                }
            }
            return resp;
        }
    }

    let group = headers.get("x-zako-routing-group").and_then(|v| v.to_str().ok())
        .filter(|_| state.cluster.is_serial(&parsed.model));
    let (node, mut lease) = match state.cluster.reserve(
        &parsed.model,
        group,
        &[],
        ctx.as_ref().map(|c| (c.user_id.as_str(), c.eff_max_concurrent)),
        &[],
    ).await {
        Ok(pair) => pair,
        Err(DispatchError::Unavailable) if !state.cluster.is_serial(&parsed.model) => {
            return json_response(
                StatusCode::BAD_GATEWAY,
                error_envelope("no healthy audio node available", "server_error", None, "upstream_unavailable"),
            );
        }
        Err(err) => return dispatch_error(err),
    };
    if let Err(e) = check_serial_model(ctx.as_ref(), &parsed.model, lease.serial_model.as_deref()) {
        return auth_err_response(e);
    }
    let Ok(uri) = format!("{}/v1/audio/transcriptions", node.base_url).parse::<Uri>() else {
        return json_response(
            StatusCode::BAD_GATEWAY,
            error_envelope("invalid upstream audio URI", "server_error", None, "invalid_upstream"),
        );
    };
    let mut builder = Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header(CONTENT_TYPE, content_type);
    if let Some(wk) = &state.config.worker_secret {
        if !wk.trim().is_empty() && node.worker_origin().is_some() {
            builder = builder.header("x-zako-worker-secret", wk.as_str());
        }
    }
    let Ok(req) = builder.body(Full::new(body_bytes)) else {
        return json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            error_envelope("failed to build upstream audio request", "server_error", None, "internal_error"),
        );
    };
    let upstream_timeout = Duration::from_secs(state.config.upstream_timeout_secs.max(1));
    let upstream_started = Instant::now();
    match tokio::time::timeout(upstream_timeout, state.client.request(req)).await {
        Ok(Ok(resp)) => {
            let status = resp.status();
            state.metrics.observe_upstream_ttft(upstream_started.elapsed());
            let raw = match collect_with_timeout(resp.into_body(), upstream_timeout).await {
                Ok(b) => b,
                Err(err) => {
                    state.metrics.observe_upstream_duration(upstream_started.elapsed());
                    return json_response(
                        StatusCode::GATEWAY_TIMEOUT,
                        error_envelope(err, "server_error", None, "upstream_timeout"),
                    );
                }
            };
            state.metrics.observe_upstream_duration(upstream_started.elapsed());
            if status.is_success() {
                lease.success();
            }
            if let (Some(buf), Some(c)) = (&state.usage_buffer, &ctx) {
                buf.record(UsageEvent {
                    user_id: c.user_id.clone(),
                    key_id: if c.key_id.is_empty() { None } else { Some(c.key_id.clone()) },
                    model: if parsed.model.is_empty() { "whisper".into() } else { parsed.model },
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    error: !status.is_success(),
                    latency_ms: lease.elapsed_ms(),
                    timestamp: unix_now_f64(),
                });
            }
            Response::builder()
                .status(status)
                .header(CONTENT_TYPE, "application/json")
                .body(Full::new(raw).map_err(|n| match n {}).boxed())
                .expect("valid audio response")
        }
        Ok(Err(e)) => {
            state.metrics.observe_upstream_duration(upstream_started.elapsed());
            json_response(
                StatusCode::BAD_GATEWAY,
                error_envelope(e.to_string(), "server_error", None, "upstream_unavailable"),
            )
        }
        Err(_) => {
            state.metrics.observe_upstream_duration(upstream_started.elapsed());
            json_response(
                StatusCode::GATEWAY_TIMEOUT,
                error_envelope(
                    format!("upstream audio request timed out after {}s", upstream_timeout.as_secs()),
                    "server_error",
                    None,
                    "upstream_timeout",
                ),
            )
        }
    }
}

async fn forward_json_utility_endpoint(
    state: Arc<FeState>,
    headers: HeaderMap,
    body_bytes: Bytes,
    upstream_path: &str,
    default_model: &str,
) -> Response<RespBody> {
    let ctx = if let Some(auth) = &state.auth {
        match authenticate_request(auth, &headers, AuthRequirements::default()) {
            Ok(c) => Some(c),
            Err(e) => return auth_err_response(e),
        }
    } else {
        None
    };

    let parsed: Value = match serde_json::from_slice(&body_bytes) {
        Ok(v) => v,
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                error_envelope(
                    format!("invalid JSON body: {e}"),
                    "invalid_request_error",
                    None,
                    "invalid_json",
                ),
            );
        }
    };

    let model_name = parsed
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_model)
        .to_string();
    let est_tokens = crate::router::estimate_prompt_tokens_from_value(&parsed, body_bytes.len()) as u64;

    if let (Some(auth), Some(c)) = (&state.auth, &ctx) {
        if parsed.get("model").and_then(Value::as_str).is_some_and(|m| !m.trim().is_empty())
            && !is_model_allowed(c, &model_name)
        {
            return json_response(
                StatusCode::FORBIDDEN,
                error_envelope(
                    format!("model '{model_name}' not allowed for this key"),
                    "auth_error",
                    Some("model"),
                    "model_not_allowed",
                ),
            );
        }
        let decision = auth.enforce_key_policy(c, Some(&model_name), est_tokens, None);
        if !decision.allowed {
            let status = StatusCode::from_u16(decision.status_code)
                .unwrap_or(StatusCode::TOO_MANY_REQUESTS);
            let (err_type, err_code) = if status == StatusCode::TOO_MANY_REQUESTS {
                ("rate_limit_error", "rate_limit_exceeded")
            } else {
                ("policy_error", "policy_denied")
            };
            let mut resp = json_response(
                status,
                error_envelope(decision.message, err_type, None, err_code),
            );
            if let Some(secs) = decision.retry_after_s.filter(|&s| s > 0) {
                if let Ok(hv) = hyper::header::HeaderValue::from_str(&secs.to_string()) {
                    resp.headers_mut().insert("retry-after", hv);
                }
            }
            return resp;
        }
    }

    let group = headers.get("x-zako-routing-group").and_then(|v| v.to_str().ok());
    let (node, mut lease) = match state
        .cluster
        .reserve(
            "",
            group,
            &[],
            ctx.as_ref().map(|c| (c.user_id.as_str(), c.eff_max_concurrent)),
            &[],
        )
        .await
    {
        Ok(pair) => pair,
        Err(DispatchError::Unavailable) => {
            return json_response(
                StatusCode::BAD_GATEWAY,
                error_envelope(
                    format!("no healthy worker available for {upstream_path}"),
                    "server_error",
                    None,
                    "upstream_unavailable",
                ),
            );
        }
        Err(err) => return dispatch_error(err),
    };

    let Ok(uri) = format!("{}{}", node.base_url, upstream_path).parse::<Uri>() else {
        return json_response(
            StatusCode::BAD_GATEWAY,
            error_envelope("invalid upstream URI", "server_error", None, "invalid_upstream"),
        );
    };
    let mut builder = Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header(CONTENT_TYPE, "application/json");
    if let Some(wk) = &state.config.worker_secret {
        if !wk.trim().is_empty() && node.worker_origin().is_some() {
            builder = builder.header("x-zako-worker-secret", wk.as_str());
        }
    }
    let Ok(req) = builder.body(Full::new(body_bytes)) else {
        return json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            error_envelope("failed to build upstream request", "server_error", None, "internal_error"),
        );
    };
    let upstream_timeout = Duration::from_secs(state.config.upstream_timeout_secs.max(1));
    let upstream_started = Instant::now();
    match tokio::time::timeout(upstream_timeout, state.client.request(req)).await {
        Ok(Ok(resp)) => {
            let status = resp.status();
            state.metrics.observe_upstream_ttft(upstream_started.elapsed());
            let raw = match collect_with_timeout(resp.into_body(), upstream_timeout).await {
                Ok(b) => b,
                Err(err) => {
                    state.metrics.observe_upstream_duration(upstream_started.elapsed());
                    return json_response(
                        StatusCode::GATEWAY_TIMEOUT,
                        error_envelope(err, "server_error", None, "upstream_timeout"),
                    );
                }
            };
            state.metrics.observe_upstream_duration(upstream_started.elapsed());
            if status.is_success() {
                lease.success();
            }
            if let (Some(buf), Some(c)) = (&state.usage_buffer, &ctx) {
                let prompt_tokens = serde_json::from_slice::<Value>(&raw)
                    .ok()
                    .and_then(|v| {
                        v.get("usage")
                            .and_then(|u| u.get("prompt_tokens").or_else(|| u.get("total_tokens")))
                            .and_then(Value::as_u64)
                    })
                    .unwrap_or(est_tokens);
                buf.record(UsageEvent {
                    user_id: c.user_id.clone(),
                    key_id: if c.key_id.is_empty() { None } else { Some(c.key_id.clone()) },
                    model: model_name,
                    prompt_tokens: prompt_tokens as i64,
                    completion_tokens: 0,
                    error: !status.is_success(),
                    latency_ms: lease.elapsed_ms(),
                    timestamp: unix_now_f64(),
                });
            }
            Response::builder()
                .status(status)
                .header(CONTENT_TYPE, "application/json")
                .body(Full::new(raw).map_err(|n| match n {}).boxed())
                .expect("valid utility response")
        }
        Ok(Err(e)) => {
            state.metrics.observe_upstream_duration(upstream_started.elapsed());
            json_response(
                StatusCode::BAD_GATEWAY,
                error_envelope(e.to_string(), "server_error", None, "upstream_unavailable"),
            )
        }
        Err(_) => {
            state.metrics.observe_upstream_duration(upstream_started.elapsed());
            json_response(
                StatusCode::GATEWAY_TIMEOUT,
                error_envelope(
                    format!("upstream request timed out after {}s", upstream_timeout.as_secs()),
                    "server_error",
                    None,
                    "upstream_timeout",
                ),
            )
        }
    }
}

/// Handle `POST /v1/embeddings` (auth, RBAC, quota, cluster forward).
pub async fn handle_embeddings(
    state: Arc<FeState>,
    headers: HeaderMap,
    body_bytes: Bytes,
) -> Response<RespBody> {
    forward_json_utility_endpoint(state, headers, body_bytes, "/v1/embeddings", "zako-embed-lexical-v1").await
}

/// Handle `POST /v1/rerank` (auth, RBAC, quota, cluster forward).
pub async fn handle_rerank(
    state: Arc<FeState>,
    headers: HeaderMap,
    body_bytes: Bytes,
) -> Response<RespBody> {
    forward_json_utility_endpoint(state, headers, body_bytes, "/v1/rerank", "zako-rerank-bm25-v1").await
}

fn extract_cached_tokens(usage: &Value) -> u64 {
    usage
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64)
        .or_else(|| usage.get("cached_tokens").and_then(Value::as_u64))
        .or_else(|| usage.get("cache_read_input_tokens").and_then(Value::as_u64))
        .or_else(|| usage.get("prompt_cache_hit_tokens").and_then(Value::as_u64))
        .unwrap_or(0)
}

fn record_usage_from_json(
    usage_buffer: &Option<Arc<crate::storage::usage::UsageBuffer>>,
    ctx: &Option<AuthContext>,
    model: &str,
    body: &[u8],
    lease: &mut NodeLease,
    quota: &mut Option<QuotaReservation>,
) -> Option<u64> {
    if !lease.has_hint() && usage_buffer.is_none() && ctx.is_none() {
        return None;
    }
    let val: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
    if val.as_object().is_some_and(|o| !o.is_empty()) && val["error"].is_null() {
        lease.success();
        if let Some(u) = val.get("usage") {
            let pt = u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0);
            if pt > 0 {
                lease.observe_prefix_usage(pt, extract_cached_tokens(u));
            }
        }
    }
    record_usage_from_value(usage_buffer, ctx, model, &val, lease.elapsed_ms(), quota)
}

fn record_usage_from_value(
    usage_buffer: &Option<Arc<crate::storage::usage::UsageBuffer>>,
    ctx: &Option<AuthContext>,
    model: &str,
    val: &Value,
    latency_ms: f64,
    quota: &mut Option<QuotaReservation>,
) -> Option<u64> {
    let usage = val.get("usage");
    let pt = usage
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let ct = usage
        .and_then(|u| u.get("completion_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let tokens = usage.map(|_| (pt.max(0) + ct.max(0)) as u64);
    // Settle before recording: the buffer snapshot must never lead the floor.
    settle_quota(quota.take(), tokens);
    if let (Some(buf), Some(c)) = (usage_buffer, ctx) {
        buf.record(UsageEvent {
            user_id: c.user_id.clone(),
            key_id: if c.key_id.is_empty() { None } else { Some(c.key_id.clone()) },
            model: model.to_string(),
            prompt_tokens: pt,
            completion_tokens: ct,
            error: false,
            latency_ms,
            timestamp: unix_now_f64(),
        });
    }
    tokens
}

/// Settle an in-flight reservation exactly once from terminal observed usage.
/// Unknown usage releases the reservation instead of inventing an estimate.
fn settle_quota(quota: Option<QuotaReservation>, tokens: Option<u64>) {
    let Some(quota) = quota else {
        return;
    };
    match tokens {
        Some(tokens) if tokens > 0 => quota.settle(tokens, unix_now_f64()),
        _ => quota.release(),
    }
}

enum StreamTranslator {
    Anthropic(AnthropicStreamTranslator),
    Responses(ResponsesStreamTranslator),
    Gemini(GeminiStreamTranslator),
}

impl StreamTranslator {
    fn feed(&mut self, chunk: &Value) -> Vec<SseEvent> {
        match self {
            Self::Anthropic(t) => t.feed_chunk(chunk),
            Self::Responses(t) => t.feed_chunk(chunk),
            Self::Gemini(t) => t.feed_chunk(chunk),
        }
    }

    fn finish(&mut self) -> Vec<SseEvent> {
        match self {
            Self::Anthropic(t) => t.finish(),
            Self::Responses(t) => t.finish(),
            Self::Gemini(t) => t.finish(),
        }
    }
}

struct TranslatedSseBody<B> {
    inner: B,
    translator: Option<StreamTranslator>,
    line_buf: BytesMut,
    pending_out: BytesMut,
    finished: bool,
    saw_done: bool,
    saw_error: bool,
    max_line_bytes: usize,
    lease: Option<NodeLease>,
    usage_buffer: Option<Arc<crate::storage::usage::UsageBuffer>>,
    ctx: Option<AuthContext>,
    model: String,
    prompt_tokens: i64,
    completion_tokens: i64,
    cached_tokens: u64,
    quota: Option<QuotaReservation>,
    metrics: Option<(Arc<FeMetrics>, Instant)>,
    ttft_recorded: bool,
    keepalive: Option<(Duration, Pin<Box<tokio::time::Sleep>>)>,
    /// Tracks consecutive trailing newlines (`\r` ignored) across forwarded chunks.
    /// Starts at 2 (clean SSE event boundary); keep-alives are emitted only when >= 2.
    trailing_newlines: u8,
    request_log: Option<RequestLogGuard>,
    sse_content: String,
    sse_reasoning: String,
    sse_tool_calls: StreamedToolCallAcc,
    strip_usage_chunk: bool,
    pending_skip_blank: bool,
}

impl<B> TranslatedSseBody<B> {
    fn passthrough(
        inner: B,
        lease: NodeLease,
        usage_buffer: Option<Arc<crate::storage::usage::UsageBuffer>>,
        ctx: Option<AuthContext>,
        model: String,
    ) -> Self {
        Self {
            inner,
            translator: None,
            saw_done: false,
            saw_error: false,
            max_line_bytes: MAX_SSE_LINE_BYTES,
            line_buf: BytesMut::new(),
            pending_out: BytesMut::new(),
            finished: false,
            lease: Some(lease),
            usage_buffer,
            ctx,
            model,
            prompt_tokens: 0,
            completion_tokens: 0,
            cached_tokens: 0,
            quota: None,
            metrics: None,
            ttft_recorded: false,
            keepalive: None,
            trailing_newlines: 2,
            request_log: None,
            sse_content: String::new(),
            sse_reasoning: String::new(),
            sse_tool_calls: StreamedToolCallAcc::default(),
            strip_usage_chunk: false,
            pending_skip_blank: false,
        }
    }

    fn with_quota(mut self, quota: Option<QuotaReservation>) -> Self {
        self.quota = quota;
        self
    }

    fn with_metrics(mut self, metrics: Arc<FeMetrics>, started_at: Instant) -> Self {
        self.metrics = Some((metrics, started_at));
        self
    }

    fn with_request_log(mut self, guard: Option<RequestLogGuard>) -> Self {
        self.request_log = guard;
        self
    }

    fn with_strip_usage_chunk(mut self, strip: bool) -> Self {
        self.strip_usage_chunk = strip;
        self
    }

    fn with_keepalive(mut self, interval: Option<Duration>) -> Self {
        self.keepalive = interval
            .filter(|d| !d.is_zero())
            .map(|d| (d, Box::pin(tokio::time::sleep(d))));
        self
    }

    fn translated(
        inner: B,
        translator: StreamTranslator,
        lease: NodeLease,
        usage_buffer: Option<Arc<crate::storage::usage::UsageBuffer>>,
        ctx: Option<AuthContext>,
        model: String,
    ) -> Self {
        let mut body = Self::passthrough(inner, lease, usage_buffer, ctx, model);
        body.translator = Some(translator);
        body
    }

    fn flush_usage(&mut self) {
        let lease = self.lease.take();
        if let Some(ref l) = lease {
            if let Some((ref m, started)) = self.metrics {
                m.observe_upstream_duration(started.elapsed());
            }
            if !self.saw_error && self.prompt_tokens > 0 {
                l.observe_prefix_usage(self.prompt_tokens as u64, self.cached_tokens);
            }
        }
        let now = unix_now_f64();
        let tokens = (self.prompt_tokens.max(0) + self.completion_tokens.max(0)) as u64;
        // Settle before publishing usage to the buffer so a concurrent
        // authentication snapshot never counts the same tokens twice.
        if let Some(quota) = self.quota.take() {
            if tokens > 0 {
                quota.settle(tokens, now);
            } else {
                quota.release();
            }
        }
        let lat_ms = lease.as_ref().map(|l| l.elapsed_ms()).unwrap_or(0.0);
        if let (Some(buf), Some(c), Some(lease)) = (&self.usage_buffer, &self.ctx, lease) {
            buf.record(UsageEvent {
                user_id: c.user_id.clone(),
                key_id: if c.key_id.is_empty() { None } else { Some(c.key_id.clone()) },
                model: self.model.clone(),
                prompt_tokens: self.prompt_tokens,
                completion_tokens: self.completion_tokens,
                error: self.saw_error,
                latency_ms: lease.elapsed_ms(),
                timestamp: now,
            });
        }
        if let Some(g) = self.request_log.take() {
            self.sse_tool_calls.flush_into(&mut self.sse_content);
            let resp_txt = combine_response_content(&self.sse_content, &self.sse_reasoning);
            if !self.finished && !self.saw_done && !self.saw_error {
                g.finish_aborted(
                    499,
                    self.prompt_tokens,
                    self.completion_tokens,
                    lat_ms,
                    resp_txt,
                    now,
                );
            } else {
                g.finish(
                    if self.saw_error { 500 } else { 200 },
                    self.saw_error,
                    self.prompt_tokens,
                    self.completion_tokens,
                    lat_ms,
                    resp_txt,
                    now,
                );
            }
        }
    }

    fn process_sse_line(&mut self, line: &[u8]) {
        let Ok(text) = std::str::from_utf8(line) else {
            if self.strip_usage_chunk {
                self.pending_out.extend_from_slice(line);
            }
            return;
        };
        let trimmed = text.trim();
        if trimmed.is_empty() {
            if self.strip_usage_chunk {
                if self.pending_skip_blank {
                    self.pending_skip_blank = false;
                } else {
                    self.pending_out.extend_from_slice(line);
                }
            }
            return;
        }
        self.pending_skip_blank = false;
        let Some(payload_str) = trimmed.strip_prefix("data:") else {
            if self.strip_usage_chunk {
                self.pending_out.extend_from_slice(line);
            }
            return;
        };
        let payload_str = payload_str.trim();
        if payload_str == "[DONE]" {
            self.saw_done = true;
            if let Some(ref mut tr) = self.translator {
                for ev in tr.finish() {
                    self.pending_out.extend_from_slice(ev.to_sse_frame().as_bytes());
                }
            } else if self.strip_usage_chunk {
                self.pending_out.extend_from_slice(line);
            }
            return;
        }
        // In passthrough mode, skip JSON parsing unless needed for error, usage, or request logging.
        if self.translator.is_none() && self.request_log.is_none() && !self.strip_usage_chunk {
            let need_usage = self.usage_buffer.is_some()
                || self.quota.is_some()
                || self.lease.as_ref().is_some_and(NodeLease::has_hint);
            if !payload_str.contains("\"error\"") && !(need_usage && payload_str.contains("\"usage\"")) {
                return;
            }
        }
        if let Ok(mut val) = serde_json::from_str::<Value>(payload_str) {
            self.saw_error |= !val["error"].is_null();
            if self.request_log.is_some() {
                append_sse_delta(&mut self.sse_content, &mut self.sse_reasoning, &mut self.sse_tool_calls, &val);
            }
            if let Some(u) = val.get("usage") {
                if let Some(pt) = u.get("prompt_tokens").and_then(Value::as_i64) {
                    self.prompt_tokens = self.prompt_tokens.max(pt);
                }
                if let Some(ct) = u.get("completion_tokens").and_then(Value::as_i64) {
                    self.completion_tokens = self.completion_tokens.max(ct);
                }
                let cached = extract_cached_tokens(u);
                if cached > 0 {
                    self.cached_tokens = self.cached_tokens.max(cached);
                }
            }
            if let Some(ref mut tr) = self.translator {
                for ev in tr.feed(&val) {
                    self.pending_out.extend_from_slice(ev.to_sse_frame().as_bytes());
                }
            } else if self.strip_usage_chunk {
                let is_usage_only = val
                    .get("choices")
                    .and_then(Value::as_array)
                    .is_some_and(Vec::is_empty)
                    && val.get("usage").is_some_and(|u| !u.is_null());
                if is_usage_only {
                    if val.get("zako_metrics").is_some_and(|m| !m.is_null()) {
                        if let Some(obj) = val.as_object_mut() {
                            obj.remove("usage");
                        }
                        if let Ok(s) = serde_json::to_string(&val) {
                            self.pending_out.extend_from_slice(b"data: ");
                            self.pending_out.extend_from_slice(s.as_bytes());
                            self.pending_out.extend_from_slice(b"\n");
                        }
                    } else {
                        self.pending_skip_blank = true;
                    }
                } else {
                    self.pending_out.extend_from_slice(line);
                }
            }
        } else if self.strip_usage_chunk {
            self.pending_out.extend_from_slice(line);
        }
    }

    /// Returns `false` if a single SSE line exceeds `max_line_bytes`.
    fn process_sse_bytes(&mut self, data: &[u8]) -> bool {
        for seg in data.split_inclusive(|&b| b == b'\n') {
            if self.line_buf.is_empty() && seg.ends_with(b"\n") {
                if seg.len() > self.max_line_bytes {
                    return false;
                }
                self.process_sse_line(seg);
            } else {
                if self.line_buf.len().saturating_add(seg.len()) > self.max_line_bytes {
                    self.line_buf.clear();
                    return false;
                }
                self.line_buf.extend_from_slice(seg);
                if seg.ends_with(b"\n") {
                    let line = self.line_buf.split();
                    self.process_sse_line(&line);
                }
            }
        }
        true
    }
}

impl<B: Body<Data = Bytes> + Unpin> Body for TranslatedSseBody<B> {
    type Data = Bytes;
    type Error = B::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        if !self.pending_out.is_empty() {
            let out = self.pending_out.split().freeze();
            return Poll::Ready(Some(Ok(Frame::data(out))));
        }
        if self.finished {
            return Poll::Ready(None);
        }

        loop {
            match Pin::new(&mut self.inner).poll_frame(cx) {
                Poll::Ready(Some(Ok(frame))) => {
                    if let Some((interval, ref mut sleep)) = self.keepalive {
                        sleep.as_mut().reset(tokio::time::Instant::now() + interval);
                    }
                    if let Some(data) = frame.data_ref() {
                        if !data.is_empty() && !self.ttft_recorded {
                            self.ttft_recorded = true;
                            if let Some((ref m, started)) = self.metrics {
                                let ttft = started.elapsed();
                                m.observe_upstream_ttft(ttft);
                                if let Some(ref lease) = self.lease {
                                    lease.observe_ttft_ms(ttft.as_secs_f64() * 1000.0);
                                }
                            }
                        }
                        if !self.process_sse_bytes(data) {
                            self.saw_error = true;
                            self.finished = true;
                            self.flush_usage();
                            return Poll::Ready(None);
                        }
                        if self.translator.is_some() || self.strip_usage_chunk {
                            if !self.pending_out.is_empty() {
                                let out = self.pending_out.split().freeze();
                                self.trailing_newlines =
                                    crate::sse::advance_sse_boundary(self.trailing_newlines, &out);
                                return Poll::Ready(Some(Ok(Frame::data(out))));
                            }
                            continue;
                        } else {
                            self.trailing_newlines =
                                crate::sse::advance_sse_boundary(self.trailing_newlines, data);
                            return Poll::Ready(Some(Ok(frame)));
                        }
                    }
                    return Poll::Ready(Some(Ok(frame)));
                }
                Poll::Ready(Some(Err(e))) => {
                    self.saw_error = true;
                    self.finished = true;
                    self.flush_usage();
                    return Poll::Ready(Some(Err(e)));
                }
                Poll::Ready(None) => {
                    self.finished = true;
                    if !self.line_buf.is_empty() {
                        let tail = self.line_buf.split();
                        self.process_sse_line(&tail);
                    }
                    if let Some(ref mut tr) = self.translator {
                        for ev in tr.finish() {
                            self.pending_out.extend_from_slice(ev.to_sse_frame().as_bytes());
                        }
                    }
                    if self.saw_done && !self.saw_error {
                        if let Some(lease) = self.lease.as_mut() {
                            lease.success();
                        }
                    }
                    self.flush_usage();
                    if !self.pending_out.is_empty() {
                        let out = self.pending_out.split().freeze();
                        return Poll::Ready(Some(Ok(Frame::data(out))));
                    }
                    return Poll::Ready(None);
                }
                Poll::Pending => {
                    if let Some((interval, ref mut sleep)) = self.keepalive {
                        if sleep.as_mut().poll(cx).is_ready() {
                            sleep.as_mut().reset(tokio::time::Instant::now() + interval);
                            let _ = sleep.as_mut().poll(cx);
                            if self.trailing_newlines >= 2 {
                                return Poll::Ready(Some(Ok(Frame::data(Bytes::from_static(
                                    crate::sse::SSE_KEEPALIVE_FRAME,
                                )))));
                            }
                        }
                    }
                    return Poll::Pending;
                }
            }
        }
    }
}

impl<B> Drop for TranslatedSseBody<B> {
    fn drop(&mut self) {
        self.flush_usage();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::FeConfig;

    #[test]
    fn dispatch_failures_map_to_503_or_429() {
        assert_eq!(
            dispatch_error(DispatchError::Timeout).status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(
            dispatch_error(DispatchError::Unavailable).status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(
            dispatch_error(DispatchError::Full).status(),
            StatusCode::TOO_MANY_REQUESTS
        );
    }

    #[test]
    fn serial_alias_requires_both_requested_and_canonical_permissions() {
        let mut ctx: AuthContext = serde_json::from_value(json!({
            "user_id":"u", "username":"u", "role":"user", "key_id":"k",
            "eff_max_ctx":0, "eff_max_tokens":0, "eff_max_rpm":0, "eff_max_concurrent":1,
            "allowed_models":["fast"], "must_change_password":false, "auth_method":"api_key",
            "total_tokens_used":0, "policy":{"allowed_models":["fast"]}
        })).unwrap();
        assert!(check_serial_model(Some(&ctx), "fast", Some("q")).is_err());
        ctx.allowed_models.push("q".into());
        assert!(check_serial_model(Some(&ctx), "fast", Some("q")).is_err());
        ctx.policy = None;
        assert!(check_serial_model(Some(&ctx), "fast", Some("q")).is_ok());
        assert!(check_serial_model(Some(&ctx), "FAST", Some("q")).is_err());
    }

    #[tokio::test]
    async fn serial_proxy_rejects_unknown_groups_and_releases_failed_retries() {
        let mut state = FeState::new(FeConfig::default());
        state.cluster = crate::cluster::ClusterState::with_serial_models("q");
        for name in ["a", "b"] {
            // Invalid URIs exercise both attempts without opening a connection.
            state.cluster.apply_heartbeat(
                name, &json!({"url": format!("invalid url {name}"), "models": ["q"]}), 1.0,
            );
        }
        let state = Arc::new(state);
        let send = |headers| handle_inference(
            state.clone(), Method::POST, "/v1/completions", "/v1/completions", headers,
            Bytes::from_static(br#"{"model":"q","prompt":"test"}"#),
        );
        let mut headers = HeaderMap::new();
        headers.insert("x-zako-routing-group", "unknown".parse().unwrap());
        assert_eq!(send(headers).await.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(send(HeaderMap::new()).await.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(state.cluster.status().total_active_requests, 0);

        // A pre-stream transport failure retries on the next eligible peer. The
        // unsupported scheme fails in the client without opening a connection.
        let mut state = FeState::new(FeConfig::default());
        state.cluster = crate::cluster::ClusterState::with_serial_models("q");
        for name in ["retry-a", "retry-b"] {
            state.cluster.apply_heartbeat(
                name, &json!({"url": format!("ftp://{name}"), "models": ["q"]}), 1.0,
            );
        }
        // Draining targets must receive zero new requests, so this one never
        // records the transport failure its URL would produce.
        state.cluster.apply_heartbeat(
            "drained", &json!({"url": "ftp://drained", "models": ["q"]}), 1.0,
        );
        state.cluster.update_node_fields("drained", &json!({"draining": true}));
        let state = Arc::new(state);
        let resp = handle_inference(
            state.clone(), Method::POST, "/v1/completions", "/v1/completions",
            HeaderMap::new(), Bytes::from_static(br#"{"model":"q","prompt":"test"}"#),
        ).await;
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        let nodes = state.cluster.list_nodes();
        let attempted: Vec<_> = nodes.iter().filter(|n| n.last_error.is_some()).collect();
        assert_eq!(attempted.len(), 2, "both eligible peers must be retried");
        assert!(nodes.iter().find(|n| n.name == "drained").unwrap().last_error.is_none());
        assert_eq!(state.cluster.status().total_active_requests, 0);
    }

    /// Emits one SSE chunk, then fails the upstream stream.
    struct ChunkThenError {
        sent: bool,
    }

    impl Body for ChunkThenError {
        type Data = Bytes;
        type Error = std::io::Error;

        fn poll_frame(
            mut self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
        ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
            if self.sent {
                Poll::Ready(Some(Err(std::io::Error::other("upstream reset"))))
            } else {
                self.sent = true;
                Poll::Ready(Some(Ok(Frame::data(Bytes::from_static(
                    b"data: {\"id\":\"1\"}\n\n",
                )))))
            }
        }
    }

    #[tokio::test]
    async fn serial_sse_releases_on_disconnect_or_eof_and_only_remembers_success() {
        for (data, disconnect, success) in [
            ("data: [DONE]\n\n", true, false),
            ("data: {\"error\":{}}\n\ndata: [DONE]\n\n", false, false),
            ("data: [DONE]\n\n", false, true),
        ] {
            let c = crate::cluster::ClusterState::with_serial_models("q");
            for name in ["a", "b"] {
                c.apply_heartbeat(name, &json!({"url": format!("http://{name}"), "models": ["q"]}), 1.0);
            }
            let reserve = || c.reserve("q", None, &[], Some(("user", 1)), br#"{"prompt":"cache me"}"#);
            let (first, lease) = reserve().await.unwrap();
            let mut body = TranslatedSseBody::passthrough(
                Full::new(Bytes::from_static(data.as_bytes())), lease, None, None, "q".into(),
            );
            assert!(body.frame().await.is_some());
            assert_eq!(c.status().total_active_requests, 1);
            if !disconnect {
                assert!(body.frame().await.is_none());
                assert_eq!(c.status().total_active_requests, 0);
            }
            drop(body);
            assert_eq!(c.status().total_active_requests, 0);
            let (second, _lease) = reserve().await.unwrap();
            assert_eq!(first.name == second.name, success);
        }

        // Once a chunk reached the client the stream is committed: a later
        // upstream failure terminates it without replay and releases the lease.
        let c = crate::cluster::ClusterState::with_serial_models("q");
        for name in ["a", "b"] {
            c.apply_heartbeat(name, &json!({"url": format!("http://{name}"), "models": ["q"]}), 1.0);
        }
        let (_, lease) = c.reserve("q", None, &[], Some(("user", 1)), b"{}").await.unwrap();
        let mut body = TranslatedSseBody::passthrough(
            ChunkThenError { sent: false }, lease, None, None, "q".into(),
        );
        let first = body.frame().await.unwrap().unwrap();
        assert_eq!(first.into_data().unwrap(), Bytes::from_static(b"data: {\"id\":\"1\"}\n\n"));
        assert_eq!(c.status().total_active_requests, 1);
        assert!(body.frame().await.unwrap().is_err());
        assert_eq!(c.status().total_active_requests, 0);
        assert!(body.frame().await.is_none(), "committed stream must not replay");
        drop(body);
        assert_eq!(c.status().total_active_requests, 0);
    }

    #[tokio::test]
    async fn list_models_propagates_worker_capability_metadata() {
        let state = Arc::new(FeState::new(FeConfig::default()));
        state.cluster.apply_heartbeat(
            "worker-1",
            &json!({
                "url": "http://127.0.0.1:8989",
                "ready": true,
                "free_slots": 24,
                "max_slots": 24,
                "models": ["qwen4-35b-a3b", "gemma-4-26b-a4b-it"],
                "model_metadata": [
                    {
                        "id": "qwen4-35b-a3b",
                        "context_window": 131072,
                        "max_output_tokens": 32768,
                        "default_max_tokens": 32768,
                        "default_reasoning_effort": "high",
                        "supports_thinking": true,
                        "reasoning_efforts": ["off", "low", "high", "xhigh"],
                        "supports_vision": false,
                        "supports_audio": false,
                        "family": "qwen4",
                        "kv_mode": "fp4",
                        "execution_slots": 24,
                        "available_slots": 24,
                        "engine_state": "ready",
                        "engine_loaded": true
                    },
                    {
                        "id": "gemma-4-26b-a4b-it",
                        "context_window": 65536,
                        "max_output_tokens": 32768,
                        "default_max_tokens": 32768,
                        "default_reasoning_effort": "high",
                        "supports_thinking": true,
                        "reasoning_efforts": ["off", "high"],
                        "supports_vision": true,
                        "supports_audio": false,
                        "family": "gemma4-26b-a4b",
                        "weight_format": "g4fp4",
                        "kv_mode": "fp8",
                        "execution_slots": 4,
                        "available_slots": 4,
                        "engine_state": "unloaded",
                        "engine_loaded": false
                    }
                ]
            }),
            100.0,
        );

        let resp = handle_list_models(state, &HeaderMap::new());
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        let data = body["data"].as_array().unwrap();
        assert_eq!(data.len(), 2);

        let gemma = data.iter().find(|m| m["id"] == "gemma-4-26b-a4b-it").unwrap();
        assert_eq!(gemma["supports_vision"], true);
        assert_eq!(gemma["supports_audio"], false);
        assert_eq!(gemma["supports_thinking"], true);
        assert_eq!(gemma["default_reasoning_effort"], "high");
        assert_eq!(gemma["reasoning_efforts"], json!(["off", "high"]));
        assert_eq!(gemma["context_window"], 65536);

        let qwen = data.iter().find(|m| m["id"] == "qwen4-35b-a3b").unwrap();
        assert_eq!(qwen["supports_vision"], false);
        assert_eq!(qwen["supports_thinking"], true);
        assert_eq!(qwen["default_reasoning_effort"], "high");
        assert_eq!(
            qwen["reasoning_efforts"],
            json!(["off", "low", "high", "xhigh"])
        );
        assert_eq!(qwen["context_window"], 131072);
        assert_eq!(qwen["engine_loaded"], true);
    }

    #[test]
    fn forwarded_headers_strip_client_credentials() {
        let mut headers = HeaderMap::new();
        for name in [
            "authorization",
            "cookie",
            "x-api-key",
            "x-goog-api-key",
            "host",
            "content-length",
            "connection",
            "content-type",
            "x-zako-routing-group",
        ] {
            headers.insert(
                name.parse::<hyper::header::HeaderName>().unwrap(),
                "v".parse().unwrap(),
            );
        }
        let mut forwarded: Vec<&str> = headers
            .keys()
            .filter(|n| is_forwardable_header(n))
            .map(|n| n.as_str())
            .collect();
        forwarded.sort_unstable();
        assert_eq!(forwarded, vec!["content-type", "x-zako-routing-group"]);
    }

    #[tokio::test]
    async fn sse_settles_reservation_once_with_observed_usage() {
        use crate::auth::policy::{KeyPolicy, KeyPolicyEnforcer};
        use crate::storage::usage::UsageBuffer;

        let enforcer = Arc::new(KeyPolicyEnforcer::new(60.0));
        let policy = KeyPolicy {
            tpm_limit: Some(100),
            max_total_tokens: Some(20),
            ..Default::default()
        };
        let buffer = Arc::new(UsageBuffer::new());
        let ctx: AuthContext = serde_json::from_value(json!({
            "user_id":"u", "username":"u", "role":"user", "key_id":"k",
            "eff_max_ctx":0, "eff_max_tokens":0, "eff_max_rpm":0, "eff_max_concurrent":1,
            "allowed_models":["*"], "must_change_password":false, "auth_method":"api_key",
            "total_tokens_used":0, "policy":null
        }))
        .unwrap();
        let cluster = crate::cluster::ClusterState::with_serial_models("q");
        for name in ["a", "b"] {
            cluster.apply_heartbeat(
                name,
                &json!({"url": format!("http://{name}"), "models": ["q"]}),
                1.0,
            );
        }

        let quota = enforcer.reserve("k", &policy, None, 60, 0, 1.0).unwrap();
        let (_, lease) = cluster
            .reserve("q", None, &[], Some(("user", 1)), b"{}")
            .await
            .unwrap();
        let data =
            b"data: {\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5}}\n\ndata: [DONE]\n\n";
        let mut body = TranslatedSseBody::passthrough(
            Full::new(Bytes::from_static(data)),
            lease,
            Some(buffer.clone()),
            Some(ctx),
            "q".into(),
        )
        .with_quota(Some(quota));
        while body.frame().await.is_some() {}

        // The 60-token estimate was replaced by 15 observed tokens, not added.
        assert_eq!(enforcer.get_window_usage("k", 2.0).tpm_used, 15);
        assert_eq!(buffer.pending_key_tokens("k"), 15);
        // The buffer snapshot and the settled floor describe the same 15 tokens:
        // reconciling them twice would exhaust the 20-token total budget.
        let next = enforcer
            .reserve("k", &policy, None, 1, 15, 2.0)
            .unwrap();
        next.release();

        // A stream that ends without usage releases the reservation.
        let quota = enforcer.reserve("k", &policy, None, 60, 0, 2.0).unwrap();
        let (_, lease) = cluster
            .reserve("q", None, &[], Some(("user", 1)), b"{}")
            .await
            .unwrap();
        let mut body = TranslatedSseBody::passthrough(
            Full::new(Bytes::from_static(b"data: [DONE]\n\n")),
            lease,
            None,
            None,
            "q".into(),
        )
        .with_quota(Some(quota));
        while body.frame().await.is_some() {}
        assert_eq!(enforcer.get_window_usage("k", 3.0).tpm_used, 15);
    }

    #[tokio::test]
    async fn audio_transcription_enforces_model_and_key_policy() {
        use crate::auth::crypto::hash_api_key;
        use crate::storage::schema::{ApiKeyRecord, UserRecord};
        use crate::storage::AccessStore;

        let store = Arc::new(AccessStore::open_in_memory().expect("in-memory store"));
        store.set_setting("auth_enabled", "true").unwrap();
        let user = UserRecord {
            id: "usr_stt".into(),
            username: "stt_user".into(),
            role: "user".into(),
            enabled: true,
            max_ctx: Some(32_768),
            max_tokens: Some(4_096),
            max_rpm: Some(60),
            max_concurrent: Some(4),
            allowed_models: r#"["whisper-allowed"]"#.into(),
            total_requests: 0,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            created_at: 1.0,
            last_seen_at: None,
            email: None,
            password_hash: None,
            must_change_password: false,
            total_errors: 0,
            total_latency_ms: 0.0,
            max_latency_ms: 0.0,
            totp_secret: None,
            totp_enabled: false,
            totp_pending_secret: None,
            totp_last_step: -1,
        };
        store.insert_user(&user).unwrap();
        let raw_key = "sk-zako-stt-policy-test-key";
        store
            .insert_api_key(&ApiKeyRecord {
                id: "key_stt".into(),
                user_id: "usr_stt".into(),
                name: "stt".into(),
                key_hash: hash_api_key(raw_key),
                key_prefix: "sk-zako-stt".into(),
                enabled: true,
                created_at: 1.0,
                expires_at: None,
                last_used_at: None,
                total_requests: 0,
                policy_json: Some(r#"{"allowed_models":["whisper-allowed"],"rpm_limit":1}"#.into()),
                total_prompt_tokens: 0,
                total_completion_tokens: 0,
                total_errors: 0,
                total_latency_ms: 0.0,
                max_latency_ms: 0.0,
            })
            .unwrap();

        let mut fe = FeState::new(FeConfig::default());
        let secret = fe.session_secret_bytes();
        fe.auth = Some(Arc::new(crate::auth::Authenticator::new(
            Arc::clone(&store),
            secret,
            None,
            None,
        )));
        fe.store = Some(Arc::clone(&store));
        let state = Arc::new(fe);

        let build_req = |model: &str| {
            let boundary = "----zakoSttBoundary";
            let body = format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.mp3\"\r\nContent-Type: audio/mpeg\r\n\r\nFAKEAUDIO\r\n--{boundary}--\r\n"
            );
            let mut headers = HeaderMap::new();
            headers.insert(
                CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}").parse().unwrap(),
            );
            headers.insert(
                hyper::header::AUTHORIZATION,
                format!("Bearer {raw_key}").parse().unwrap(),
            );
            (headers, Bytes::from(body))
        };

        // 1. Disallowed model is rejected with 403 before cluster routing.
        let (h1, b1) = build_req("whisper-forbidden");
        let resp1 = handle_audio_transcription(Arc::clone(&state), h1, b1).await;
        assert_eq!(resp1.status(), StatusCode::FORBIDDEN);

        // 2. Allowed model passes policy on first call (reaches cluster -> 502 with no nodes),
        //    then second call is rejected by enforce_key_policy rpm_limit=1 (429).
        let (h2, b2) = build_req("whisper-allowed");
        let resp2 = handle_audio_transcription(Arc::clone(&state), h2, b2).await;
        assert_eq!(resp2.status(), StatusCode::BAD_GATEWAY);

        let (h3, b3) = build_req("whisper-allowed");
        let resp3 = handle_audio_transcription(Arc::clone(&state), h3, b3).await;
        assert_eq!(resp3.status(), StatusCode::TOO_MANY_REQUESTS);
    }

    #[test]
    fn context_length_exceeded_detector_and_tool_token_estimation() {
        assert!(is_context_length_exceeded(
            StatusCode::BAD_REQUEST,
            br#"{"error":{"message":"context_length_exceeded","code":"context_length_exceeded"}}"#
        ));
        assert!(!is_context_length_exceeded(
            StatusCode::INTERNAL_SERVER_ERROR,
            br#"{"error":{"message":"context_length_exceeded"}}"#
        ));
        assert!(!is_context_length_exceeded(
            StatusCode::BAD_REQUEST,
            br#"{"error":{"message":"invalid JSON"}}"#
        ));
        let payload = serde_json::to_vec(&json!({
            "messages": [
                {"role": "assistant", "content": "ok", "reasoning_content": "a".repeat(4000)}
            ],
            "tools": [{"type": "function", "function": {"name": "bash", "description": "b".repeat(4000)}}]
        }))
        .unwrap();
        assert!(crate::router::estimate_prompt_tokens_from_json(&payload) >= 2000);
    }

    #[tokio::test]
    async fn unknown_model_returns_404_when_cluster_is_healthy() {
        let state = FeState::new(FeConfig {
            workers: Vec::new(),
            ..FeConfig::default()
        });
        state.cluster.apply_heartbeat(
            "node-a",
            &json!({"url": "http://127.0.0.1:8989", "models": ["gemma-4-26b-a4b-it"]}),
            1.0,
        );
        let state = Arc::new(state);
        let resp = handle_inference(
            state,
            Method::POST,
            "/v1/chat/completions",
            "/v1/chat/completions",
            HeaderMap::new(),
            Bytes::from_static(br#"{"model":"nonexistent-model-xyz","messages":[{"role":"user","content":"hi"}]}"#),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let body: Value = serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["code"], "model_not_found");
        assert_eq!(body["error"]["param"], "model");
    }

    #[tokio::test]
    async fn dispatch_and_auth_errors_use_openai_envelope_with_retry_after() {
        let full = dispatch_error(DispatchError::Full);
        assert_eq!(full.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(full.headers().get("retry-after").and_then(|v| v.to_str().ok()), Some("1"));
        let b: Value = serde_json::from_slice(&full.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(b["error"]["type"], "rate_limit_error");
        assert_eq!(b["error"]["code"], "rate_limit_exceeded");
        assert!(b["error"]["param"].is_null());

        let auth = auth_err_response(AuthError::Unauthorized("bad".into()));
        let ab: Value = serde_json::from_slice(&auth.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(ab["error"]["type"], "auth_error");
        assert_eq!(ab["error"]["code"], "unauthorized");
        assert!(ab["error"]["param"].is_null());
    }

    #[tokio::test]
    async fn translated_sse_body_caps_line_buf_and_flushes_eof_tail() {
        use crate::cluster::ClusterState;

        struct VecBody(std::collections::VecDeque<Bytes>);
        impl Body for VecBody {
            type Data = Bytes;
            type Error = std::convert::Infallible;
            fn poll_frame(
                mut self: Pin<&mut Self>,
                _cx: &mut Context<'_>,
            ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
                Poll::Ready(self.0.pop_front().map(|b| Ok(Frame::data(b))))
            }
        }

        let cluster = ClusterState::new(&[], &[]);
        cluster.apply_heartbeat("n1", &json!({"url": "http://127.0.0.1:9999", "ready": true, "free_slots": 2}), unix_now_f64());
        let (_, lease) = cluster.reserve("", None, &[], None, &[]).await.unwrap();
        let buf = Arc::new(crate::storage::usage::UsageBuffer::new());
        let mut body = TranslatedSseBody::passthrough(
            VecBody(std::collections::VecDeque::from([
                Bytes::from_static(b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n"),
                // Unterminated final line carrying usage:
                Bytes::from_static(b"data: {\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":3}}"),
            ])),
            lease,
            Some(Arc::clone(&buf)),
            None,
            "m1".into(),
        );
        let collected = BodyExt::collect(&mut body).await.unwrap().to_bytes();
        assert!(collected.windows(16).any(|w| w == b"\"prompt_tokens\":"));
        assert_eq!(body.prompt_tokens, 7);
        assert_eq!(body.completion_tokens, 3);

        // Overflow line_buf cap: terminates cleanly and marks saw_error.
        let (_, lease2) = cluster.reserve("", None, &[], None, &[]).await.unwrap();
        let mut over = TranslatedSseBody::passthrough(
            VecBody(std::collections::VecDeque::from([Bytes::from(vec![b'a'; 128])])),
            lease2,
            None,
            None,
            "m1".into(),
        );
        over.max_line_bytes = 64;
        let out = BodyExt::collect(&mut over).await.unwrap().to_bytes();
        assert!(out.is_empty());
        assert!(over.saw_error);
        assert!(over.finished);
    }

    #[tokio::test]
    async fn chat_completions_returns_507_insufficient_memory_and_fails_over_when_peer_available() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        async fn spawn_mock_worker(status: u16, body: String) -> (String, tokio::task::JoinHandle<()>) {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let origin = format!("http://{}", listener.local_addr().unwrap());
            let task = tokio::spawn(async move {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 4096];
                let _ = sock.read(&mut buf).await;
                let reason = if status == 507 { "Insufficient Storage" } else { "OK" };
                let resp = format!(
                    "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
            });
            (origin, task)
        }

        let err_507 = json!({
            "error": {
                "message": "insufficient memory budget: need 42.00 GiB, budget 24.00 GiB",
                "type": "server_error",
                "code": "insufficient_memory"
            }
        })
        .to_string();

        // Case 1: single node returns 507 -> chat completions returns 507 with insufficient_memory
        let (o1, t1) = spawn_mock_worker(507, err_507.clone()).await;
        let state1 = Arc::new(FeState::new(crate::config::FeConfig::default()));
        state1.cluster.apply_heartbeat(
            "node-oom",
            &json!({"url": o1, "ready": true, "free_slots": 1, "models": ["qwen4-35b-a3b"]}),
            unix_now_f64(),
        );
        let req_body = Bytes::from(
            json!({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}]
            })
            .to_string(),
        );
        let resp1 = handle_inference(
            Arc::clone(&state1),
            Method::POST,
            "/v1/chat/completions",
            "/v1/chat/completions",
            HeaderMap::new(),
            req_body.clone(),
        )
        .await;
        t1.await.unwrap();
        assert_eq!(resp1.status(), StatusCode::INSUFFICIENT_STORAGE);
        let b1: Value = serde_json::from_slice(
            &BodyExt::collect(resp1.into_body()).await.unwrap().to_bytes(),
        )
        .unwrap();
        assert_eq!(b1["error"]["code"], "insufficient_memory");

        // Case 2: node A returns 507, node B returns 200 -> fails over to node B and returns 200
        let (oa, ta) = spawn_mock_worker(507, err_507).await;
        let ok_chat = json!({
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]
        })
        .to_string();
        let (ob, tb) = spawn_mock_worker(200, ok_chat).await;
        let state2 = Arc::new(FeState::new(crate::config::FeConfig::default()));
        state2.cluster.apply_heartbeat(
            "node-a",
            &json!({"url": oa, "ready": true, "free_slots": 1, "models": ["qwen4-35b-a3b"]}),
            unix_now_f64(),
        );
        state2.cluster.apply_heartbeat(
            "node-b",
            &json!({"url": ob, "ready": true, "free_slots": 1, "models": ["qwen4-35b-a3b"]}),
            unix_now_f64(),
        );
        let resp2 = handle_inference(
            Arc::clone(&state2),
            Method::POST,
            "/v1/chat/completions",
            "/v1/chat/completions",
            HeaderMap::new(),
            req_body,
        )
        .await;
        assert_eq!(resp2.status(), StatusCode::OK);
        let _ = ta.await;
        let _ = tb.await;
    }

    #[tokio::test]
    async fn passthrough_keepalive_waits_for_sse_event_boundary() {
        use std::collections::VecDeque;
        use std::task::{Context, Poll, Waker};

        struct ScriptedBody {
            steps: VecDeque<Option<Bytes>>,
        }

        impl Body for ScriptedBody {
            type Data = Bytes;
            type Error = std::io::Error;

            fn poll_frame(
                mut self: Pin<&mut Self>,
                _cx: &mut Context<'_>,
            ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
                match self.steps.pop_front() {
                    Some(Some(b)) => Poll::Ready(Some(Ok(Frame::data(b)))),
                    Some(None) => Poll::Pending,
                    None => Poll::Ready(None),
                }
            }
        }

        let cluster = crate::cluster::ClusterState::new(&["http://127.0.0.1:18989".into()], &[]);
        let (_node, lease) = cluster.reserve("", None, &[], None, b"").await.unwrap();
        let inner = ScriptedBody {
            steps: VecDeque::from([
                Some(Bytes::from_static(b"data: {\"delta\": ")),
                None,
                Some(Bytes::from_static(b"\"hi\"}\n")),
                None,
                Some(Bytes::from_static(b"\n")),
                None,
            ]),
        };
        let mut body = TranslatedSseBody::passthrough(inner, lease, None, None, "m".into())
            .with_keepalive(Some(Duration::from_millis(10)));
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);

        let f1 = Pin::new(&mut body).poll_frame(&mut cx);
        assert!(matches!(f1, Poll::Ready(Some(Ok(_)))));

        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(
            matches!(Pin::new(&mut body).poll_frame(&mut cx), Poll::Pending),
            "keep-alive must not splice mid-JSON frame"
        );

        let f2 = Pin::new(&mut body).poll_frame(&mut cx);
        assert!(matches!(f2, Poll::Ready(Some(Ok(_)))));

        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(
            matches!(Pin::new(&mut body).poll_frame(&mut cx), Poll::Pending),
            "keep-alive must not emit after a single newline"
        );

        let f3 = Pin::new(&mut body).poll_frame(&mut cx);
        assert!(matches!(f3, Poll::Ready(Some(Ok(_)))));

        tokio::time::sleep(Duration::from_millis(20)).await;
        match Pin::new(&mut body).poll_frame(&mut cx) {
            Poll::Ready(Some(Ok(frame))) => {
                assert_eq!(
                    frame.data_ref().map(Bytes::as_ref),
                    Some(crate::sse::SSE_KEEPALIVE_FRAME)
                );
            }
            other => panic!("expected keep-alive at event boundary, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn memory_api_isolates_tenants_by_user_id() {
        let dir = std::env::temp_dir().join(format!("zako_mem_tenant_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("access.db");
        let mem_dir = dir.join("mem");
        let store = Arc::new(crate::storage::AccessStore::open(&db_path).unwrap());

        let now = super::unix_now_f64();
        for (uid, uname) in [("u_tenant_a", "alice"), ("u_tenant_b", "bob")] {
            store
                .insert_user(&crate::storage::schema::UserRecord {
                    id: uid.into(),
                    username: uname.into(),
                    role: "user".into(),
                    enabled: true,
                    created_at: now,
                    allowed_models: "*".into(),
                    max_ctx: None,
                    max_tokens: None,
                    max_rpm: None,
                    max_concurrent: None,
                    total_requests: 0,
                    total_prompt_tokens: 0,
                    total_completion_tokens: 0,
                    last_seen_at: None,
                    email: None,
                    password_hash: None,
                    must_change_password: false,
                    total_errors: 0,
                    total_latency_ms: 0.0,
                    max_latency_ms: 0.0,
                    totp_secret: None,
                    totp_enabled: false,
                    totp_pending_secret: None,
                    totp_last_step: -1,
                })
                .unwrap();
        }
        let key_a = "zako_tenant_a_secret_key_0001";
        let key_b = "zako_tenant_b_secret_key_0002";
        for (kid, uid, raw) in [("k_a", "u_tenant_a", key_a), ("k_b", "u_tenant_b", key_b)] {
            store
                .insert_api_key(&crate::storage::schema::ApiKeyRecord {
                    id: kid.into(),
                    user_id: uid.into(),
                    key_hash: { use sha2::{Digest, Sha256}; hex::encode(Sha256::digest(raw.as_bytes())) },
                    key_prefix: format!("{}...", &raw[..12]),
                    name: kid.into(),
                    enabled: true,
                    created_at: now,
                    expires_at: None,
                    last_used_at: None,
                    total_requests: 0,
                    total_prompt_tokens: 0,
                    total_completion_tokens: 0,
                    total_errors: 0,
                    total_latency_ms: 0.0,
                    max_latency_ms: 0.0,
                    policy_json: None,
                })
                .unwrap();
        }

        let mut fe = FeState::new(crate::config::FeConfig::default());
        let secret = fe.session_secret_bytes();
        fe.auth = Some(Arc::new(crate::auth::Authenticator::new(
            Arc::clone(&store),
            secret,
            None,
            None,
        )));
        fe.store = Some(Arc::clone(&store));
        fe.memory = Some(Arc::new(zako_mem::MemoryRegistry::open(&mem_dir, 4096)));
        let state = Arc::new(fe);

        let hdrs = |k: &str| {
            let mut h = HeaderMap::new();
            h.insert("authorization", format!("Bearer {k}").parse().unwrap());
            h
        };

        // Alice commits a record under memory_id "shared_notes"
        let post_body = Bytes::from(
            json!({ "key": "secret", "text": "alice only fact", "trust": "user", "zone": "user_rules" }).to_string(),
        );
        let r_post = handle_memory_api(state.clone(), Method::POST, "shared_notes".into(), hdrs(key_a), post_body).await;
        assert_eq!(r_post.status(), StatusCode::OK);

        // Alice sees her record and public id "shared_notes"
        let r_get_a = handle_memory_api(state.clone(), Method::GET, "shared_notes".into(), hdrs(key_a), Bytes::new()).await;
        assert_eq!(r_get_a.status(), StatusCode::OK);
        let j_a: Value = serde_json::from_slice(&r_get_a.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(j_a["id"], "shared_notes");
        assert_eq!(j_a["records"].as_array().unwrap().len(), 1);

        // Bob calling the same memory_id "shared_notes" gets his own empty isolated store
        let r_get_b = handle_memory_api(state.clone(), Method::GET, "shared_notes".into(), hdrs(key_b), Bytes::new()).await;
        assert_eq!(r_get_b.status(), StatusCode::OK);
        let j_b: Value = serde_json::from_slice(&r_get_b.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(j_b["id"], "shared_notes");
        assert_eq!(j_b["records"].as_array().unwrap().len(), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

}
