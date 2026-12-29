use std::collections::HashMap;
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::extract::{DefaultBodyLimit, Multipart, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use tokio::sync::{mpsc, RwLock, Semaphore};
use tokio_stream::wrappers::ReceiverStream;
use zako_ipc::{AddRequest, DoneStats};
use zako_mm::{
    expand_audio_tokens, expand_glimmer_image_tokens, expand_image_tokens, expand_qwen4_image_tokens,
    extract_multimodal_from_messages_with_native_audio, has_multimodal_blocks,
    preprocess_gemma4_audio, preprocess_gemma4_image_with, preprocess_glimmer_image,
    preprocess_glimmer_video, preprocess_qwen4_image, validate_wav_bytes, write_audio_shm_with,
    write_vision_shm_refs, AudioShmHandle, ImageCacheKey, ImagePreprocessCache, ProcessedImage,
    SttBackend, VisionShmHandle, GEMMA4_AUDIO_FRAME_DIM, GEMMA4_PATCH_DIM, GEMMA4_PATCH_SIZE,
    GEMMA4_POOLING_KERNEL, GLIMMER_DEFAULT_MAX_SOFT_TOKENS, GLIMMER_PATCH_DIM,
    GLIMMER_VIDEO_DEFAULT_FPS, GLIMMER_VIDEO_MAX_FRAMES, GLIMMER_VIDEO_MAX_FRAME_TOKENS,
    IMAGE_PLACEHOLDER_STR, VIDEO_PLACEHOLDER_STR, ZKVI_FLAG_BF16,
};

use crate::domain::{
    verify_worker_secret, AudioTranscriptionResponse, ChatChoice, ChoiceLogprobs, TokenLogprobItem, TopLogprobItem, ChatChunkChoice,
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatDelta, ChatMessage,
    CompletionChoice, CompletionChunk, CompletionChunkChoice, CompletionRequest,
    CompletionResponse, CompletionTimings, HealthResponse, ModelPoolEntry, ModelsListResponse,
    UsageStats, WorkerError, WorkerResult, ZakoMetrics, WORKER_SECRET_HEADER,
};
use crate::engine::EngineEvent;
use crate::parser::ReasoningToolParser;
use crate::pool::ModelPool;
use crate::telemetry::{process_rss_mib, TelemetryCollector};
use crate::tokenizer::{
    normalize_reasoning_effort, TokenizerWrapper,
};

pub const MAX_HTTP_BODY_BYTES: usize = 64 * 1024 * 1024;
pub const MIN_HTTP_BODY_BYTES: usize = 1024 * 1024; // 1 MiB
pub const MAX_CONFIGURABLE_HTTP_BODY_BYTES: usize = 512 * 1024 * 1024; // 512 MiB
const MAX_CONCURRENT_MM_PREPROCESS: usize = 4;

pub fn parse_max_body_bytes(raw: &str, source: &str) -> Result<usize, String> {
    let parsed = raw
        .trim()
        .parse::<usize>()
        .map_err(|e| format!("invalid {source} '{raw}': {e}"))?;
    if parsed < MIN_HTTP_BODY_BYTES || parsed > MAX_CONFIGURABLE_HTTP_BODY_BYTES {
        return Err(format!(
            "invalid {source} '{raw}': {parsed} out of bounds ({MIN_HTTP_BODY_BYTES}..={MAX_CONFIGURABLE_HTTP_BODY_BYTES})"
        ));
    }
    Ok(parsed)
}

#[derive(Clone)]
pub struct AppState {
    pub pool: ModelPool,
    pub worker_secret: Option<String>,
    pub stt: Arc<SttBackend>,
    pub shm_dir: PathBuf,
    pub telemetry: TelemetryCollector,
    pub tokenizers: Arc<RwLock<HashMap<String, TokenizerWrapper>>>,
    pub req_counter: Arc<AtomicU64>,
    pub completed_requests: Arc<AtomicU64>,
    pub failed_requests: Arc<AtomicU64>,
    pub requests_cancelled: Arc<AtomicU64>,
    pub total_prompt_tokens: Arc<AtomicU64>,
    pub total_completion_tokens: Arc<AtomicU64>,
    pub embed_requests_total: Arc<AtomicU64>,
    pub rerank_requests_total: Arc<AtomicU64>,
    pub mm_semaphore: Arc<Semaphore>,
    pub image_cache: Arc<ImagePreprocessCache>,
    pub max_body_bytes: usize,
    pub ramp_meter: Arc<crate::domain::RampMeter>,
}

impl AppState {
    pub fn new(
        pool: ModelPool,
        worker_secret: Option<String>,
        whisper_bin: Option<PathBuf>,
        whisper_model: Option<PathBuf>,
        shm_dir: PathBuf,
    ) -> Self {
        let stt = Arc::new(SttBackend::new(whisper_bin, whisper_model, shm_dir.clone()));
        Self {
            pool,
            worker_secret,
            stt,
            shm_dir,
            telemetry: TelemetryCollector::new(),
            tokenizers: Arc::new(RwLock::new(HashMap::new())),
            req_counter: Arc::new(AtomicU64::new(1)),
            completed_requests: Arc::new(AtomicU64::new(0)),
            failed_requests: Arc::new(AtomicU64::new(0)),
            requests_cancelled: Arc::new(AtomicU64::new(0)),
            total_prompt_tokens: Arc::new(AtomicU64::new(0)),
            total_completion_tokens: Arc::new(AtomicU64::new(0)),
            embed_requests_total: Arc::new(AtomicU64::new(0)),
            rerank_requests_total: Arc::new(AtomicU64::new(0)),
            mm_semaphore: Arc::new(Semaphore::new(MAX_CONCURRENT_MM_PREPROCESS)),
            image_cache: Arc::new(ImagePreprocessCache::default()),
            max_body_bytes: MAX_HTTP_BODY_BYTES,
            ramp_meter: Arc::new(crate::domain::RampMeter::from_env()),
        }
    }

    pub fn with_telemetry(mut self, telemetry: TelemetryCollector) -> Self {
        self.telemetry = telemetry;
        self
    }

    pub fn with_max_body_bytes(mut self, max_body_bytes: usize) -> Self {
        self.max_body_bytes = max_body_bytes;
        self
    }

    pub async fn register_tokenizer(&self, model_id: impl Into<String>, tok: TokenizerWrapper) {
        self.tokenizers.write().await.insert(model_id.into(), tok);
    }

    async fn get_tokenizer(&self, model_id: &str) -> WorkerResult<TokenizerWrapper> {
        if let Some(tok) = self.tokenizers.read().await.get(model_id).cloned() {
            return Ok(tok);
        }
        let entry = self.pool.model_entry(model_id).await?;
        let path = entry.resolve_tokenizer_path().ok_or_else(|| {
            WorkerError::Tokenizer(format!(
                "no tokenizer configured or discoverable for model '{}'",
                entry.model_id
            ))
        })?;
        let path_cl = path.clone();
        let tok = tokio::task::spawn_blocking(move || TokenizerWrapper::from_path(&path_cl))
            .await
            .map_err(|e| WorkerError::Internal(format!("tokenizer load join error: {e}")))??;
        self.tokenizers
            .write()
            .await
            .insert(entry.model_id, tok.clone());
        Ok(tok)
    }

    fn next_id(&self, prefix: &str) -> String {
        let n = self.req_counter.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}-{n}")
    }
}

fn parse_response_format(rf: Option<&serde_json::Value>) -> (u8, String) {
    let Some(obj) = rf.and_then(|v| v.as_object()) else {
        return (0, String::new());
    };
    let kind = obj
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match kind.as_str() {
        "json_object" => (1, String::new()),
        "json_value" => (2, String::new()),
        "json_schema" => {
            let mut keys: Vec<String> = obj
                .get("json_schema")
                .and_then(|js| js.get("schema"))
                .and_then(|sc| sc.get("properties"))
                .and_then(|p| p.as_object())
                .map(|map| map.keys().cloned().collect())
                .unwrap_or_default();
            keys.sort();
            (1, keys.join(","))
        }
        _ => (0, String::new()),
    }
}

/// Build a concise system-prompt schema instruction for `response_format: {type: "json_schema"}`
/// so the model sees property types, enums, and required fields alongside GPU JSON-key grammar.
fn format_response_format_hint(rf: Option<&serde_json::Value>) -> Option<String> {
    let obj = rf?.as_object()?;
    let kind = obj
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match kind.as_str() {
        "json_object" => Some(
            "Respond with ONLY a single valid JSON object. Do not include markdown fences or extra commentary."
                .to_string(),
        ),
        "json_schema" => {
            let schema = obj.get("json_schema")?.get("schema")?;
            let schema_json = serde_json::to_string(schema).ok()?;
            Some(format!(
                "Respond with ONLY a single valid JSON object conforming strictly to this JSON Schema. Match every property name, required field, enum value, and JSON type exactly (for example, `number` and `integer` values must be unquoted JSON numbers, not strings; `boolean` must be true/false). Do not include markdown fences or extra commentary.\nSchema: {schema_json}"
            ))
        }
        _ => None,
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn error_response(err: WorkerError) -> Response {
    let status =
        StatusCode::from_u16(err.http_status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (status, Json(err.to_error_response())).into_response()
}

fn sse_error_payload(message: &str, error_type: &str, code: u16) -> serde_json::Value {
    let status_code = if code >= 100 { code } else { 500 };
    serde_json::json!({
        "error": {
            "message": message,
            "type": error_type,
            "param": serde_json::Value::Null,
            "code": status_code.to_string(),
        }
    })
}

/// Extract declared function names from OpenAI `tools` definitions.
fn extract_tool_names(tools: Option<&[serde_json::Value]>) -> Vec<String> {
    let Some(list) = tools else {
        return Vec::new();
    };
    let mut names = Vec::with_capacity(list.len());
    for t in list {
        if let Some(name) = t
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(serde_json::Value::as_str)
            .or_else(|| t.get("name").and_then(serde_json::Value::as_str))
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if !names.iter().any(|n| n == name) {
                names.push(name.to_string());
            }
        }
    }
    names
}

/// Resolve `(grammar_mode, schema_keys)` combining `tool_choice` grammar enforcement and `response_format`.
/// For engines that wire `gpu_grammar_mask.cuh` (Gemma 4 / LAMQ14), forced tool_choice (`"required"` or
/// named function) takes precedence over `response_format` and constrains decoding at the logit mask level.
fn format_tool_grammar_specs(
    forced_names: &[String],
    tools: Option<&[serde_json::Value]>,
) -> String {
    let mut specs = Vec::with_capacity(forced_names.len());
    for name in forced_names {
        let mut typed_params: Vec<String> = Vec::new();
        if let Some(list) = tools {
            if let Some(tool) = list.iter().find(|t| {
                t.get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(serde_json::Value::as_str)
                    .or_else(|| t.get("name").and_then(serde_json::Value::as_str))
                    .map(str::trim)
                    == Some(name.as_str())
            }) {
                let props = tool
                    .get("function")
                    .and_then(|f| f.get("parameters"))
                    .or_else(|| tool.get("parameters"))
                    .and_then(|p| p.get("properties"))
                    .and_then(serde_json::Value::as_object);
                if let Some(map) = props {
                    for (pname, pschema) in map {
                        if pname.is_empty()
                            || pname.contains([',', '|', ';', '='])
                        {
                            continue;
                        }
                        let code = match pschema.get("type").and_then(serde_json::Value::as_str) {
                            Some("string") => Some('s'),
                            Some("number" | "integer") => Some('n'),
                            Some("boolean") => Some('b'),
                            Some("array") => Some('a'),
                            Some("object") => Some('o'),
                            _ => None,
                        };
                        if let Some(c) = code {
                            typed_params.push(format!("{pname}={c}"));
                        }
                    }
                }
            }
        }
        if typed_params.is_empty() {
            specs.push(name.clone());
        } else {
            specs.push(format!("{name}|{}", typed_params.join(";")));
        }
    }
    specs.join(",")
}

fn resolve_request_grammar(
    is_gemma4: bool,
    is_lamq14: bool,
    response_format: Option<&serde_json::Value>,
    forced_tool_names: Option<&[String]>,
    tools: Option<&[serde_json::Value]>,
) -> (u8, String) {
    // Only Gemma 4 and LAMQ14 wire gpu_grammar_mask.cuh; zako-core mux IPC rejects
    // non-zero grammar_mode / schema_keys with `unsupported_batch_options`.
    if !is_gemma4 && !is_lamq14 {
        return (zako_ipc::GRAMMAR_MODE_NONE, String::new());
    }
    if let Some(names) = forced_tool_names.filter(|n| !n.is_empty()) {
        let specs = format_tool_grammar_specs(names, tools);
        if is_gemma4 {
            return (zako_ipc::GRAMMAR_MODE_TOOL_CALL_GEMMA4, specs);
        }
        if is_lamq14 {
            return (zako_ipc::GRAMMAR_MODE_TOOL_CALL_QWEN, specs);
        }
    }
    parse_response_format(response_format)
}

/// Resolve OpenAI `tool_choice` ("none" | "auto" | "required" | {"type":"function","function":{"name":...}}).
/// Returns `(effective_tools, forced_tool_hint, forced_tool_names)` where `forced_tool_names` drives
/// GPU grammar-constrained decoding on supported engines (Gemma 4 / LAMQ14) and `forced_tool_hint`
/// provides prompt steering fallback on engines without grammar masking.
fn resolve_tool_choice(
    tool_choice: Option<&serde_json::Value>,
    tools: Option<&[serde_json::Value]>,
) -> WorkerResult<(Option<Vec<serde_json::Value>>, Option<String>, Option<Vec<String>>)> {
    let mut effective_tools: Option<Vec<serde_json::Value>> = tools.map(|t| t.to_vec());
    let mut forced_tool_hint: Option<String> = None;
    let mut forced_tool_names: Option<Vec<String>> = None;

    if let Some(tc) = tool_choice {
        if let Some(s) = tc.as_str() {
            match s {
                "none" => {
                    effective_tools = None;
                    if tools.is_some_and(|t| !t.is_empty()) {
                        forced_tool_hint = Some(
                            "Tool calling is disabled for this response. Do NOT call any tool or emit tool-call syntax (such as call:...); reply directly in plain text."
                                .into(),
                        );
                    }
                }
                "auto" => {}
                "required" => {
                    if effective_tools.as_ref().is_none_or(|t| t.is_empty()) {
                        return Err(WorkerError::BadRequest(
                            "tool_choice=\"required\" requires non-empty tools".into(),
                        ));
                    }
                    let names = extract_tool_names(effective_tools.as_deref());
                    if names.is_empty() {
                        return Err(WorkerError::BadRequest(
                            "tool_choice=\"required\" requires tools with non-empty function names".into(),
                        ));
                    }
                    forced_tool_names = Some(names);
                    forced_tool_hint = Some(
                        "You MUST call one of the provided tools in this response.".into(),
                    );
                }
                other => {
                    return Err(WorkerError::BadRequest(format!(
                        "unsupported tool_choice value: {other}"
                    )));
                }
            }
        } else if let Some(obj) = tc.as_object() {
            if let Some(ty) = obj.get("type") {
                if ty.as_str() != Some("function") {
                    return Err(WorkerError::BadRequest(format!(
                        "unsupported tool_choice.type: {ty}"
                    )));
                }
            }
            let fn_name = obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(serde_json::Value::as_str)
                .or_else(|| obj.get("name").and_then(serde_json::Value::as_str))
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let Some(name) = fn_name else {
                return Err(WorkerError::BadRequest(
                    "tool_choice object requires a non-empty function.name".into(),
                ));
            };
            let filtered: Vec<serde_json::Value> = effective_tools
                .unwrap_or_default()
                .into_iter()
                .filter(|t| {
                    t.get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(serde_json::Value::as_str)
                        .or_else(|| t.get("name").and_then(serde_json::Value::as_str))
                        == Some(name)
                })
                .collect();
            if filtered.is_empty() {
                return Err(WorkerError::BadRequest(format!(
                    "tool_choice references unknown function `{name}`"
                )));
            }
            effective_tools = Some(filtered);
            forced_tool_names = Some(vec![name.to_string()]);
            forced_tool_hint = Some(format!(
                "You MUST call the `{name}` tool in this response."
            ));
        } else {
            return Err(WorkerError::BadRequest(
                "invalid tool_choice: expected string or object".into(),
            ));
        }
    }

    Ok((effective_tools, forced_tool_hint, forced_tool_names))
}

async fn auth_middleware(
    State(state): State<AppState>,
    headers: HeaderMap,
    req: Request,
    next: Next,
) -> Response {
    let provided = headers
        .get(WORKER_SECRET_HEADER)
        .and_then(|v| v.to_str().ok());
    // Standalone inference can run without a secret. Model controls cannot.
    let secret = state.worker_secret.as_deref();
    if req.uri().path().starts_with("/internal/models/") && secret.is_none_or(|s| s.trim().is_empty()) {
        return error_response(WorkerError::Unauthorized);
    }
    if !verify_worker_secret(secret, provided) {
        return error_response(WorkerError::Unauthorized);
    }
    next.run(req).await
}

#[derive(serde::Deserialize)]
struct ModelControl {
    model_id: String,
}

async fn control_model(
    State(state): State<AppState>,
    axum::extract::Path(action): axum::extract::Path<String>,
    Json(request): Json<ModelControl>,
) -> Response {
    if !matches!(action.as_str(), "warm" | "unload") {
        return StatusCode::NOT_FOUND.into_response();
    }
    let id = request.model_id;
    if !matches!(state.pool.model_entry(&id).await, Ok(entry) if entry.model_id == id) {
        return StatusCode::NOT_FOUND.into_response();
    }
    // Finish load/release or shutdown even if the HTTP client disconnects.
    let pool = state.pool.clone();
    let result = tokio::spawn(async move {
        if action == "warm" {
            let (entry, _) = pool.acquire(&id, false, false).await?;
            pool.release(&entry.model_id).await;
            Ok(())
        } else {
            pool.unload(&id).await
        }
    }).await;
    let status = match result {
        Ok(Ok(())) => StatusCode::OK,
        Ok(Err(WorkerError::ModelConflict)) => StatusCode::CONFLICT,
        Ok(Err(WorkerError::InsufficientMemory { .. })) => StatusCode::INSUFFICIENT_STORAGE,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    };
    // A warm can evict other idle engines, including when the new load fails.
    (status, Json(ModelsListResponse {
        object: "list",
        data: state.pool.list_models().await,
    })).into_response()
}


// Official OTel semantic-conventions-genai v0.1.0 explicit bucket boundaries.
const TTFT_BUCKETS_SECS: &[f64] = &[
    0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
];
const TPOT_BUCKETS_SECS: &[f64] = &[
    0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0,
];
const REQ_DURATION_BUCKETS_SECS: &[f64] = &[
    0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
];

struct AtomicHistogram<const N: usize> {
    buckets: [AtomicU64; N],
    count: AtomicU64,
    sum_micros: AtomicU64,
}

impl<const N: usize> AtomicHistogram<N> {
    const fn new() -> Self {
        Self {
            buckets: [const { AtomicU64::new(0) }; N],
            count: AtomicU64::new(0),
            sum_micros: AtomicU64::new(0),
        }
    }

    fn observe(&self, bounds: &[f64], secs: f64) {
        if !secs.is_finite() || secs < 0.0 {
            return;
        }
        for (i, &le) in bounds.iter().enumerate() {
            if secs <= le {
                self.buckets[i].fetch_add(1, Ordering::Relaxed);
            }
        }
        self.count.fetch_add(1, Ordering::Relaxed);
        self.sum_micros
            .fetch_add((secs * 1_000_000.0).round() as u64, Ordering::Relaxed);
    }

    fn render(&self, name: &str, help: &str, bounds: &[f64], out: &mut String) {
        use std::fmt::Write;
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} histogram");
        for (i, &le) in bounds.iter().enumerate() {
            let v = self.buckets[i].load(Ordering::Relaxed);
            let _ = writeln!(out, "{name}_bucket{{le=\"{le}\"}} {v}");
        }
        let cnt = self.count.load(Ordering::Relaxed);
        let sum = self.sum_micros.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        let _ = writeln!(out, "{name}_bucket{{le=\"+Inf\"}} {cnt}");
        let _ = writeln!(out, "{name}_sum {sum:.6}");
        let _ = writeln!(out, "{name}_count {cnt}");
    }
}

static WORKER_TTFT_HIST: AtomicHistogram<13> = AtomicHistogram::new();
static WORKER_TPOT_HIST: AtomicHistogram<10> = AtomicHistogram::new();
static WORKER_REQ_DURATION_HIST: AtomicHistogram<12> = AtomicHistogram::new();
static WORKER_CACHED_TOKENS_TOTAL: AtomicU64 = AtomicU64::new(0);
static WORKER_THINK_LOOP_CUTS_TOTAL: AtomicU64 = AtomicU64::new(0);

async fn live() -> Response {
    (StatusCode::OK, Json(serde_json::json!({"status": "alive"}))).into_response()
}

async fn ready(State(state): State<AppState>) -> Response {
    let snap = state.pool.health_snapshot().await;
    let code = if snap.ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        code,
        Json(serde_json::json!({
            "status": if snap.ready { "ready" } else { "not_ready" },
            "ready": snap.ready,
            "loaded_models": snap.loaded_models,
        })),
    )
        .into_response()
}

pub fn build_router(state: AppState) -> Router {
    let max_body_bytes = state.max_body_bytes;
    let v1 = Router::new()
        .route("/metrics", get(metrics))
        .route("/internal/models/{action}", post(control_model))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/audio/transcriptions", post(audio_transcriptions))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/rerank", post(rerank))
        .route_layer(middleware::from_fn_with_state(state.clone(), auth_middleware));

    Router::new()
        .route("/live", get(live))
        .route("/ready", get(ready))
        .route("/health", get(health))
        .merge(v1)
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .with_state(state)
}

async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    let snap = state.pool.health_snapshot().await;
    let system_resources = state.telemetry.snapshot();
    Json(HealthResponse {
        status: "ok",
        ready: snap.ready,
        service: "zako-worker",
        default_model: snap.default_model,
        loaded_models: snap.loaded_models,
        free_slots: snap.free_slots,
        max_slots: snap.max_slots,
        active_requests: snap.active_requests,
        queued_requests: snap.queued_requests,
        requests_cancelled: state.requests_cancelled.load(Ordering::Relaxed),
        memory_used_gib: snap.memory_used_gib,
        memory_budget_gib: snap.memory_budget_gib,
        rss_mib: process_rss_mib(),
        model_slots: snap.model_slots,
        models: snap.models,
        system_resources,
    })
}

async fn metrics(State(state): State<AppState>) -> Response {
    let snap = state.pool.health_snapshot().await;
    let completed = state.completed_requests.load(Ordering::Relaxed);
    let failed = state.failed_requests.load(Ordering::Relaxed);
    let prompt_toks = state.total_prompt_tokens.load(Ordering::Relaxed);
    let comp_toks = state.total_completion_tokens.load(Ordering::Relaxed);
    let rss_mib = process_rss_mib();

    let body = format!(
        "# HELP zako_worker_loaded_models Number of loaded ready models in pool.\n\
         # TYPE zako_worker_loaded_models gauge\n\
         zako_worker_loaded_models {}\n\
         # HELP zako_worker_active_requests Currently active in-flight requests.\n\
         # TYPE zako_worker_active_requests gauge\n\
         zako_worker_active_requests {}\n\
         # HELP zako_worker_free_slots Available generation slots across configured models.\n\
         # TYPE zako_worker_free_slots gauge\n\
         zako_worker_free_slots {}\n\
         # HELP zako_worker_rss_mib Resident set size of zako-worker process in MiB.\n\
         # TYPE zako_worker_rss_mib gauge\n\
         zako_worker_rss_mib {rss_mib:.2}\n\
         # HELP zako_worker_memory_used_gib Estimated VRAM used by loaded models (GiB).\n\
         # TYPE zako_worker_memory_used_gib gauge\n\
         zako_worker_memory_used_gib {:.4}\n\
         # HELP zako_worker_memory_budget_gib Configured VRAM budget (GiB).\n\
         # TYPE zako_worker_memory_budget_gib gauge\n\
         zako_worker_memory_budget_gib {:.4}\n\
         # HELP zako_worker_pool_evictions_total Total LRU model evictions.\n\
         # TYPE zako_worker_pool_evictions_total counter\n\
         zako_worker_pool_evictions_total {}\n\
         # HELP zako_worker_requests_completed_total Total completed generation requests.\n\
         # TYPE zako_worker_requests_completed_total counter\n\
         zako_worker_requests_completed_total {completed}\n\
         # HELP zako_worker_requests_failed_total Total failed generation requests.\n\
         # TYPE zako_worker_requests_failed_total counter\n\
         zako_worker_requests_failed_total {failed}\n\
         # HELP zako_worker_prompt_tokens_total Total prompt tokens processed.\n\
         # TYPE zako_worker_prompt_tokens_total counter\n\
         zako_worker_prompt_tokens_total {prompt_toks}\n\
         # HELP zako_worker_completion_tokens_total Total completion tokens generated.\n\
         # TYPE zako_worker_completion_tokens_total counter\n\
         zako_worker_completion_tokens_total {comp_toks}\n",
        snap.loaded_models,
        snap.active_requests,
        snap.free_slots,
        snap.memory_used_gib,
        snap.memory_budget_gib,
        snap.evictions,
    );

    let mut body = body;
    let embed_reqs = state.embed_requests_total.load(Ordering::Relaxed);
    let rerank_reqs = state.rerank_requests_total.load(Ordering::Relaxed);
    let cached_toks = WORKER_CACHED_TOKENS_TOTAL.load(Ordering::Relaxed);
    let loop_cuts = WORKER_THINK_LOOP_CUTS_TOTAL.load(Ordering::Relaxed);
    let kv_hit_ratio = if prompt_toks > 0 {
        (cached_toks as f64 / prompt_toks as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    body.push_str(&format!(
        "# HELP zako_worker_cached_tokens_total Total prompt tokens served from prefix KV cache.\n\
         # TYPE zako_worker_cached_tokens_total counter\n\
         zako_worker_cached_tokens_total {cached_toks}\n\
         # HELP zako_worker_kv_cache_hit_ratio Ratio of cached prompt tokens to total prompt tokens.\n\
         # TYPE zako_worker_kv_cache_hit_ratio gauge\n\
         zako_worker_kv_cache_hit_ratio {kv_hit_ratio:.6}\n\
         # HELP zako_worker_think_loop_cuts_total Total ThinkLoopGuard n-gram loop cuts triggered.\n\
         # TYPE zako_worker_think_loop_cuts_total counter\n\
         zako_worker_think_loop_cuts_total {loop_cuts}\n\
         # HELP zako_worker_embed_requests_total Total /v1/embeddings requests served.\n\
         # TYPE zako_worker_embed_requests_total counter\n\
         zako_worker_embed_requests_total {embed_reqs}\n\
         # HELP zako_worker_rerank_requests_total Total /v1/rerank requests served.\n\
         # TYPE zako_worker_rerank_requests_total counter\n\
         zako_worker_rerank_requests_total {rerank_reqs}\n"
    ));
    let rm = state.ramp_meter.snapshot();
    body.push_str(&format!(
        "# HELP zako_worker_rampmeter_open_sessions Active agentic sessions tracked by RampMeter.\n\
         # TYPE zako_worker_rampmeter_open_sessions gauge\n\
         zako_worker_rampmeter_open_sessions {}\n\
         # HELP zako_worker_rampmeter_sessions_deferred_total New sessions deferred by RampMeter high-water gate.\n\
         # TYPE zako_worker_rampmeter_sessions_deferred_total counter\n\
         zako_worker_rampmeter_sessions_deferred_total {}\n\
         # HELP zako_worker_rampmeter_returning_bypasses_total Returning agentic turns prioritized by RampMeter.\n\
         # TYPE zako_worker_rampmeter_returning_bypasses_total counter\n\
         zako_worker_rampmeter_returning_bypasses_total {}\n\
         # HELP zako_worker_kv_evictions_before_use_total Returning-session prefix misses indicating host/GPU KV eviction before reuse.\n\
         # TYPE zako_worker_kv_evictions_before_use_total counter\n\
         zako_worker_kv_evictions_before_use_total {}\n",
        rm.open_sessions,
        rm.sessions_deferred_total,
        rm.returning_bypasses_total,
        rm.evictions_before_use_total,
    ));
    WORKER_TTFT_HIST.render(
        "gen_ai_server_time_to_first_token_seconds",
        "Time to generate first token for successful responses (OTel GenAI v0.1.0).",
        TTFT_BUCKETS_SECS,
        &mut body,
    );
    WORKER_TPOT_HIST.render(
        "gen_ai_server_time_per_output_token_seconds",
        "Time per output token generated after the first token (OTel GenAI v0.1.0).",
        TPOT_BUCKETS_SECS,
        &mut body,
    );
    WORKER_REQ_DURATION_HIST.render(
        "gen_ai_server_request_duration_seconds",
        "End-to-end generative AI server request duration (OTel GenAI v0.1.0).",
        REQ_DURATION_BUCKETS_SECS,
        &mut body,
    );
    WORKER_TTFT_HIST.render(
        "zako_worker_ttft_seconds",
        "Time to first token in seconds (legacy alias).",
        TTFT_BUCKETS_SECS,
        &mut body,
    );
    WORKER_TPOT_HIST.render(
        "zako_worker_tpot_seconds",
        "Time per output token in seconds (legacy alias).",
        TPOT_BUCKETS_SECS,
        &mut body,
    );

    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        body,
    )
        .into_response()
}

async fn list_models(State(state): State<AppState>) -> Json<ModelsListResponse> {
    Json(ModelsListResponse {
        object: "list",
        data: state.pool.list_models().await,
    })
}

fn detect_multimodal_needs(raw_msgs: &[serde_json::Value]) -> (bool, bool) {
    let mut needs_vision = false;
    let mut needs_audio = false;
    for msg in raw_msgs {
        if let Some(parts) = msg.get("content").and_then(|c| c.as_array()) {
            for part in parts {
                if let Some(btype) = part.get("type").and_then(|v| v.as_str()) {
                    match btype {
                        "image_url" | "input_image" | "image" | "video_url" | "input_video" | "video" => needs_vision = true,
                        "input_audio" => needs_audio = true,
                        _ => {}
                    }
                }
            }
        }
    }
    (needs_vision, needs_audio)
}

#[derive(Debug, Default, Clone, Copy)]
struct MultimodalTimings {
    extract_ms: f64,
    preprocess_ms: f64,
    shm_ms: f64,
    n_images: usize,
    cache_hits: usize,
    cache_misses: usize,
}

struct PreparedMultimodal {
    messages: Vec<ChatMessage>,
    vis_handle: Option<VisionShmHandle>,
    vis_soft_counts: Vec<u32>,
    aud_handle: Option<AudioShmHandle>,
    aud_token_counts: Vec<u32>,
    timings: MultimodalTimings,
}

fn preprocess_single_image(
    data: &[u8],
    is_gemma4: bool,
    is_glimmer: bool,
) -> WorkerResult<ProcessedImage> {
    if is_gemma4 {
        Ok(preprocess_gemma4_image_with(
            data,
            GEMMA4_PATCH_SIZE,
            GEMMA4_POOLING_KERNEL,
            560,
        )?)
    } else if is_glimmer {
        Ok(preprocess_glimmer_image(data, GLIMMER_DEFAULT_MAX_SOFT_TOKENS)?)
    } else {
        Ok(preprocess_qwen4_image(data, 1024)?)
    }
}

fn prepare_multimodal(
    messages: &[ChatMessage],
    raw_msgs: &[serde_json::Value],
    shm_dir: &PathBuf,
    req_id: &str,
    native_audio: bool,
    is_gemma4: bool,
    is_glimmer: bool,
    image_cache: &ImagePreprocessCache,
) -> WorkerResult<PreparedMultimodal> {
    if !has_multimodal_blocks(raw_msgs) {
        return Ok(PreparedMultimodal {
            messages: messages.to_vec(),
            vis_handle: None,
            vis_soft_counts: Vec::new(),
            aud_handle: None,
            aud_token_counts: Vec::new(),
            timings: MultimodalTimings::default(),
        });
    }

    let t_extract = Instant::now();
    let extracted = extract_multimodal_from_messages_with_native_audio(
        raw_msgs,
        Some(false),
        native_audio,
        None,
        None,
    )?;
    let extract_ms = t_extract.elapsed().as_secs_f64() * 1000.0;

    if !extracted.videos.is_empty() && !is_glimmer {
        return Err(WorkerError::BadRequest(
            "Video input is currently supported on Muse Glimmer 1.5 models".to_string(),
        ));
    }

    // Preprocess images (via SHA-256 LRU cache + scoped parallel threads for >1 cache miss)
    // and videos up front, then weave them in exact placeholder order so `processed` aligns
    // 1-to-1 with every visual placeholder token in `cleaned_messages`.
    let t_preprocess = Instant::now();
    let n_images = extracted.images.len();
    let mut cached_slots: Vec<Option<Arc<ProcessedImage>>> = vec![None; n_images];
    let mut misses: Vec<(usize, ImageCacheKey, &[u8])> = Vec::new();
    let mut cache_hits = 0usize;

    for (idx, img) in extracted.images.iter().enumerate() {
        let key = if is_gemma4 {
            ImageCacheKey::for_gemma4(&img.data, GEMMA4_PATCH_SIZE, GEMMA4_POOLING_KERNEL, 560)
        } else if is_glimmer {
            ImageCacheKey::for_glimmer(&img.data, GLIMMER_DEFAULT_MAX_SOFT_TOKENS)
        } else {
            ImageCacheKey::for_qwen4(&img.data, 1024)
        };
        if let Some(hit) = image_cache.get(&key) {
            cached_slots[idx] = Some(hit);
            cache_hits += 1;
        } else {
            misses.push((idx, key, img.data.as_slice()));
        }
    }

    let cache_misses = misses.len();
    if cache_misses == 1 {
        let (idx, key, data) = misses[0];
        let computed = Arc::new(preprocess_single_image(data, is_gemma4, is_glimmer)?);
        image_cache.insert(key, Arc::clone(&computed));
        cached_slots[idx] = Some(computed);
    } else if cache_misses > 1 {
        let max_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8)
            .min(cache_misses);
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let out_mutex: std::sync::Mutex<Vec<(usize, ImageCacheKey, WorkerResult<ProcessedImage>)>> =
            std::sync::Mutex::new(Vec::with_capacity(cache_misses));
        let misses_ref = &misses;
        let next_ref = &next_idx;
        let out_ref = &out_mutex;
        std::thread::scope(|scope| {
            for _ in 0..max_threads {
                scope.spawn(move || loop {
                    let i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= misses_ref.len() {
                        break;
                    }
                    let (slot_idx, key, data) = misses_ref[i];
                    let res = preprocess_single_image(data, is_gemma4, is_glimmer);
                    out_ref
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push((slot_idx, key, res));
                });
            }
        });
        let results = out_mutex.into_inner().unwrap_or_else(|e| e.into_inner());
        for (slot_idx, key, res) in results {
            let computed = Arc::new(res?);
            image_cache.insert(key, Arc::clone(&computed));
            cached_slots[slot_idx] = Some(computed);
        }
    }

    let pre_images: Vec<Arc<ProcessedImage>> = cached_slots
        .into_iter()
        .map(|slot| slot.expect("every image slot populated"))
        .collect();

    let mut pre_videos = Vec::with_capacity(extracted.videos.len());
    for vid in &extracted.videos {
        pre_videos.push(preprocess_glimmer_video(
            &vid.data,
            GLIMMER_VIDEO_DEFAULT_FPS,
            GLIMMER_VIDEO_MAX_FRAMES,
            GLIMMER_VIDEO_MAX_FRAME_TOKENS,
        )?);
    }
    let preprocess_ms = t_preprocess.elapsed().as_secs_f64() * 1000.0;

    let mut img_iter = pre_images.into_iter();
    let mut vid_iter = pre_videos.into_iter();
    let mut processed: Vec<Arc<ProcessedImage>> = Vec::new();

    let cleaned_messages: Vec<ChatMessage> = extracted
        .messages
        .into_iter()
        .enumerate()
        .map(|(idx, v)| {
            let mut content = v
                .get("content")
                .cloned()
                .unwrap_or(serde_json::Value::String(String::new()));
            if let Some(s) = content.as_str() {
                if s.contains(IMAGE_PLACEHOLDER_STR) || s.contains(VIDEO_PLACEHOLDER_STR) {
                    let img_repl = if is_gemma4 {
                        IMAGE_PLACEHOLDER_STR
                    } else if is_glimmer {
                        "<|patch|>"
                    } else {
                        "<|image_pad|>"
                    };
                    let mut out = String::with_capacity(s.len() + 64);
                    let mut rest = s;
                    while !rest.is_empty() {
                        let next_img = rest.find(IMAGE_PLACEHOLDER_STR);
                        let next_vid = rest.find(VIDEO_PLACEHOLDER_STR);
                        match (next_img, next_vid) {
                            (Some(i), Some(v_pos)) if i <= v_pos => {
                                out.push_str(&rest[..i]);
                                out.push_str(img_repl);
                                if let Some(im) = img_iter.next() {
                                    processed.push(im);
                                }
                                rest = &rest[i + IMAGE_PLACEHOLDER_STR.len()..];
                            }
                            (Some(i), None) => {
                                out.push_str(&rest[..i]);
                                out.push_str(img_repl);
                                if let Some(im) = img_iter.next() {
                                    processed.push(im);
                                }
                                rest = &rest[i + IMAGE_PLACEHOLDER_STR.len()..];
                            }
                            (_, Some(v_pos)) => {
                                out.push_str(&rest[..v_pos]);
                                if let Some(pairs) = vid_iter.next() {
                                    for (pair_img, ts_sec) in pairs {
                                        out.push_str(&format!("{ts_sec:.1}s<|patch|>"));
                                        processed.push(Arc::new(pair_img));
                                    }
                                }
                                rest = &rest[v_pos + VIDEO_PLACEHOLDER_STR.len()..];
                            }
                            (None, None) => {
                                out.push_str(rest);
                                break;
                            }
                        }
                    }
                    content = serde_json::Value::String(out);
                }
            }
            if let Some(serde_json::Value::Object(mut obj)) = raw_msgs.get(idx).cloned() {
                obj.insert("content".to_string(), content.clone());
                if let Ok(msg) =
                    serde_json::from_value::<ChatMessage>(serde_json::Value::Object(obj))
                {
                    return msg;
                }
            }
            let role = v
                .get("role")
                .and_then(|r| r.as_str())
                .unwrap_or("user")
                .to_string();
            ChatMessage {
                role,
                content,
                name: None,
                tool_call_id: None,
                reasoning_content: messages.get(idx).and_then(|m| m.reasoning_content.clone()),
                tool_calls: messages.get(idx).and_then(|m| m.tool_calls.clone()),
            }
        })
        .collect();
    for im in img_iter {
        processed.push(im);
    }

    let t_shm = Instant::now();
    let (vis_handle, vis_soft_counts) = if !processed.is_empty() {
        let patch_dim = if is_glimmer {
            GLIMMER_PATCH_DIM
        } else {
            GEMMA4_PATCH_DIM as u32
        };
        let processed_refs: Vec<&ProcessedImage> = processed.iter().map(|a| a.as_ref()).collect();
        let handle = write_vision_shm_refs(
            &processed_refs,
            Some(req_id),
            shm_dir,
            patch_dim,
            ZKVI_FLAG_BF16,
        )?;
        let counts = handle.soft_token_counts.clone();
        (Some(handle), counts)
    } else {
        (None, Vec::new())
    };

    let (aud_handle, aud_token_counts) = if !extracted.audio_clips.is_empty() {
        if !native_audio {
            return Err(WorkerError::BadRequest(
                "audio input requires a model with native audio support".to_string(),
            ));
        }
        let mut processed_audio = Vec::with_capacity(extracted.audio_clips.len());
        for clip in &extracted.audio_clips {
            processed_audio.push(preprocess_gemma4_audio(&clip.data)?);
        }
        let handle = write_audio_shm_with(
            &processed_audio,
            Some(req_id),
            shm_dir,
            GEMMA4_AUDIO_FRAME_DIM as u32,
        )?;
        let counts = handle.token_counts.clone();
        eprintln!(
            "[zako-worker] audio_mm req_id={} clips={} aud_token_counts={:?}",
            req_id,
            extracted.audio_clips.len(),
            counts
        );
        (Some(handle), counts)
    } else {
        (None, Vec::new())
    };
    let shm_ms = t_shm.elapsed().as_secs_f64() * 1000.0;

    Ok(PreparedMultimodal {
        messages: cleaned_messages,
        vis_handle,
        vis_soft_counts,
        aud_handle,
        aud_token_counts,
        timings: MultimodalTimings {
            extract_ms,
            preprocess_ms,
            shm_ms,
            n_images,
            cache_hits,
            cache_misses,
        },
    })
}

/// Decode complete UTF-8 prefix from `pending`, retaining any trailing incomplete multi-byte
/// UTF-8 token sequence (up to 3 tokens) so multi-token batches (e.g. DFlash2) never emit
/// spurious `\u{FFFD}` mid-scalar.
fn flush_utf8_tokens(
    tok: &TokenizerWrapper,
    pending: &mut Vec<u32>,
    skip_special_tokens: bool,
) -> String {
    if pending.is_empty() {
        return String::new();
    }
    let decoded = tok.decode(pending, skip_special_tokens).unwrap_or_default();
    if !decoded.ends_with('\u{FFFD}') {
        pending.clear();
        return decoded;
    }
    // A valid UTF-8 scalar is at most 4 bytes, so at most 3 trailing byte tokens can be
    // incomplete. Search backwards for the longest prefix that decodes cleanly.
    let min_split = pending.len().saturating_sub(3);
    for split in (min_split..pending.len()).rev() {
        if split == 0 {
            break;
        }
        let prefix = tok
            .decode(&pending[..split], skip_special_tokens)
            .unwrap_or_default();
        if !prefix.ends_with('\u{FFFD}') {
            pending.drain(..split);
            return prefix;
        }
    }
    if pending.len() <= 3 {
        return String::new();
    }
    // Bound buffer to at most 3 trailing tokens if the model emitted genuinely invalid bytes.
    let drain_len = pending.len() - 3;
    let prefix = tok
        .decode(&pending[..drain_len], skip_special_tokens)
        .unwrap_or_default();
    pending.drain(..drain_len);
    prefix
}

fn build_token_logprob_item(
    tok: &TokenizerWrapper,
    t_str: String,
    lp: &zako_ipc::TokenLogprob,
) -> TokenLogprobItem {
    let top_logprobs = lp
        .top
        .iter()
        .map(|&(top_id, top_lp)| {
            let s = tok.decode(&[top_id], false).unwrap_or_default();
            TopLogprobItem {
                bytes: s.as_bytes().to_vec(),
                token: s,
                logprob: top_lp,
            }
        })
        .collect();
    TokenLogprobItem {
        bytes: t_str.as_bytes().to_vec(),
        token: t_str,
        logprob: lp.logprob,
        top_logprobs,
    }
}

/// Groups a UTF-8-complete token slice into minimal UTF-8-complete spans so split
/// multi-byte characters stay together while normal tokens remain 1-to-1.
fn split_utf8_token_groups(
    tok: &TokenizerWrapper,
    tokens: &[u32],
    logprobs: &[zako_ipc::TokenLogprob],
) -> Vec<(String, Vec<TokenLogprobItem>)> {
    let mut groups = Vec::with_capacity(tokens.len());
    let mut cur_ids: Vec<u32> = Vec::new();
    let mut cur_lps: Vec<&zako_ipc::TokenLogprob> = Vec::new();
    for (idx, (&tid, lp)) in tokens.iter().zip(logprobs.iter()).enumerate() {
        cur_ids.push(tid);
        cur_lps.push(lp);
        let decoded = tok.decode(&cur_ids, false).unwrap_or_default();
        let is_last = idx + 1 == tokens.len();
        if !decoded.contains('\u{FFFD}') || is_last {
            let items = if cur_ids.len() == 1 {
                vec![build_token_logprob_item(tok, decoded.clone(), cur_lps[0])]
            } else {
                cur_ids
                    .iter()
                    .zip(cur_lps.iter())
                    .map(|(&id, lp_i)| {
                        let s = tok.decode(&[id], false).unwrap_or_default();
                        build_token_logprob_item(tok, s, lp_i)
                    })
                    .collect()
            };
            groups.push((decoded, items));
            cur_ids.clear();
            cur_lps.clear();
        }
    }
    groups
}

/// Tracks visible-content `TokenLogprobItem`s in lockstep with an active `ReasoningToolParser`
/// so buffered tokens (partial `<` or split UTF-8) are preserved and bundled closing-tag tokens
/// (e.g. `</think>Hello`) never leak raw control tags into `choices[0].logprobs`.
#[derive(Default)]
struct VisibleLogprobsTracker {
    buffered: std::collections::VecDeque<(String, Vec<TokenLogprobItem>)>,
}

impl VisibleLogprobsTracker {
    fn extract_visible(&mut self, visible: &str, reasoning_prefix: &str) -> Vec<TokenLogprobItem> {
        if visible.is_empty() || self.buffered.is_empty() {
            return Vec::new();
        }
        let mut concat = String::new();
        for (g_text, _) in &self.buffered {
            concat.push_str(g_text);
        }
        let search_from = if !reasoning_prefix.is_empty() {
            concat
                .find(reasoning_prefix)
                .map(|p| p + reasoning_prefix.len())
                .unwrap_or(0)
        } else {
            0
        };
        let Some(rel_pos) = concat[search_from..].find(visible) else {
            return Vec::new();
        };
        let start = search_from + rel_pos;
        let end = start + visible.len();

        let mut out = Vec::new();
        let mut cursor = 0usize;
        let mut remaining = std::collections::VecDeque::new();
        for (g_text, g_items) in self.buffered.drain(..) {
            let g_start = cursor;
            let g_end = cursor + g_text.len();
            cursor = g_end;

            if g_end <= start {
                // Strictly before visible span (stripped reasoning/control tag).
                continue;
            }
            if g_start >= end {
                // Strictly after visible span (still buffered in parser, e.g. partial `<`).
                remaining.push_back((g_text, g_items));
                continue;
            }
            if g_start >= start && g_end <= end {
                out.extend(g_items);
                continue;
            }
            // Partial overlap (e.g. bundled `</think>Hello` or `hi<` where `<` stays buffered).
            let ov_start = start.max(g_start) - g_start;
            let ov_end = end.min(g_end) - g_start;
            if ov_start < ov_end && g_text.is_char_boundary(ov_start) && g_text.is_char_boundary(ov_end) {
                let slice = &g_text[ov_start..ov_end];
                if let Some(mut item) = g_items.last().cloned() {
                    item.token = slice.to_string();
                    item.bytes = slice.as_bytes().to_vec();
                    out.push(item);
                }
            }
            if g_end > end {
                let tail_off = end - g_start;
                if g_text.is_char_boundary(tail_off) {
                    let tail_str = g_text[tail_off..].to_string();
                    let tail_items: Vec<TokenLogprobItem> = g_items
                        .last()
                        .cloned()
                        .map(|mut item| {
                            item.token = tail_str.clone();
                            item.bytes = tail_str.as_bytes().to_vec();
                            vec![item]
                        })
                        .unwrap_or_default();
                    remaining.push_back((tail_str, tail_items));
                }
            }
        }
        self.buffered = remaining;
        out
    }

    fn push_group(
        &mut self,
        g_text: String,
        g_items: Vec<TokenLogprobItem>,
        delta: &crate::parser::ParsedDelta,
    ) -> Vec<TokenLogprobItem> {
        self.buffered.push_back((g_text, g_items));
        if !delta.content.is_empty() {
            return self.extract_visible(&delta.content, &delta.reasoning);
        }
        if !delta.reasoning.is_empty() || !delta.tool_calls.is_empty() {
            self.buffered.clear();
        } else {
            while self.buffered.len() > 64 {
                self.buffered.pop_front();
            }
        }
        Vec::new()
    }

    fn finish(&mut self, tail: &crate::parser::ParsedDelta) -> Vec<TokenLogprobItem> {
        if !tail.content.is_empty() {
            self.extract_visible(&tail.content, &tail.reasoning)
        } else {
            self.buffered.clear();
            Vec::new()
        }
    }
}

async fn collect_non_streaming_events(
    rx: &mut mpsc::Receiver<EngineEvent>,
    request_started: Instant,
) -> WorkerResult<(Vec<u32>, Vec<zako_ipc::TokenLogprob>, Option<DoneStats>, Option<f64>, u32)> {
    let mut all_tokens = Vec::new();
    let mut all_logprobs: Vec<zako_ipc::TokenLogprob> = Vec::new();
    let mut done_stats: Option<DoneStats> = None;
    let mut first_token_ms: Option<f64> = None;
    let mut done_comp = 0u32;
    let mut saw_terminal = false;

    while let Some(ev) = rx.recv().await {
        match ev {
            EngineEvent::Tokens { tokens, logprobs, .. } => {
                if !tokens.is_empty() && first_token_ms.is_none() {
                    first_token_ms = Some(request_started.elapsed().as_secs_f64() * 1000.0);
                }
                all_tokens.extend(tokens);
                if let Some(lps) = logprobs {
                    all_logprobs.extend(lps);
                }
            }
            EngineEvent::Done(stats) => {
                done_comp = stats.completion_tokens;
                done_stats = Some(stats);
                saw_terminal = true;
                break;
            }
            EngineEvent::Error { code, message } => {
                return Err(WorkerError::Engine { code, message });
            }
        }
    }

    if !saw_terminal {
        return Err(WorkerError::BadGateway(
            "engine stream terminated prematurely before completion".to_string(),
        ));
    }

    Ok((all_tokens, all_logprobs, done_stats, first_token_ms, done_comp))
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedSampling {
    pub max_new: u32,
    pub temperature: f32,
    pub think_temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: u32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
}

pub fn resolve_sampling(entry: &ModelPoolEntry, req: &ChatCompletionRequest) -> ResolvedSampling {
    resolve_sampling_for_mode(entry, req, true)
}

pub fn resolve_sampling_for_mode(
    entry: &ModelPoolEntry,
    req: &ChatCompletionRequest,
    thinking_enabled: bool,
) -> ResolvedSampling {
    let preset = entry.effective_sampling_preset();
    let (def_temp, def_top_p, def_top_k, def_min_p, def_pres, def_rep) = match (preset, thinking_enabled) {
        ("gemma4", _) => (1.0f32, 0.95f32, 64u32, 0.0f32, 0.0f32, 1.08f32),
        ("glimmer", _) => (1.0f32, 0.95f32, 64u32, 0.0f32, 0.0f32, 1.0f32),
        ("qwen4", true) => (1.0f32, 0.95f32, 20u32, 0.0f32, 0.0f32, 1.0f32),
        ("qwen4", false) => (0.7f32, 0.80f32, 20u32, 0.0f32, 1.5f32, 1.0f32),
        _ => (0.7f32, 0.95f32, 0u32, 0.0f32, 0.0f32, 1.0f32),
    };
    let temperature = req.temperature.unwrap_or(def_temp);
    let eff_def_pres = if temperature <= 0.0 { 0.0f32 } else { def_pres };
    let max_new = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or_else(|| entry.default_max_tokens())
        .max(1);
    ResolvedSampling {
        max_new,
        temperature,
        think_temperature: req.think_temperature.unwrap_or(temperature),
        top_p: req.top_p.unwrap_or(def_top_p),
        min_p: req.min_p.unwrap_or(def_min_p),
        top_k: req.top_k.unwrap_or(def_top_k),
        presence_penalty: req.presence_penalty.unwrap_or(eff_def_pres),
        frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
        repetition_penalty: req.repetition_penalty.unwrap_or(def_rep),
    }
}

/// Strip historical assistant `reasoning_content` unless `preserve_thinking`
/// is explicitly `Some(true)`. Keeping prior turns free of `<think>` traces
/// keeps the prompt strictly append-only (preserving 99% Radix KV prefix cache
/// hits), prevents +5K/turn context bloat in long agentic tool loops, and
/// breaks Qwen4 in-context self-copying of long/aborted thinking turns.
fn strip_inline_think_blocks(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + "<think>".len()..];
        if let Some(end) = after_open.find("</think>") {
            rest = &after_open[end + "</think>".len()..];
        } else {
            // Unclosed historical <think> block: drop trailing stale thought.
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out.trim().to_string()
}

pub fn prune_historical_reasoning(
    messages: &[ChatMessage],
    preserve_thinking: Option<bool>,
) -> Vec<ChatMessage> {
    if preserve_thinking == Some(true) {
        return messages.to_vec();
    }
    messages
        .iter()
        .map(|m| {
            let mut mc = m.clone();
            if mc.role == "assistant" {
                mc.reasoning_content = None;
                match &mut mc.content {
                    serde_json::Value::String(s) if s.contains("<think>") => {
                        *s = strip_inline_think_blocks(s);
                    }
                    serde_json::Value::Array(arr) => {
                        for item in arr.iter_mut() {
                            if let Some(t) = item.get_mut("text").and_then(|v| v.as_str().map(str::to_string)) {
                                if t.contains("<think>") {
                                    if let Some(obj) = item.as_object_mut() {
                                        obj.insert("text".to_string(), serde_json::Value::String(strip_inline_think_blocks(&t)));
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            mc
        })
        .collect()
}

/// Resolve effective `think_budget` token cap for Gemma 4 (512/1024/2048/unlimited)
/// and Qwen 4 (512/1024/2048/4096) reasoning-effort tiers, then clamp to leave
/// a monotonic 20% (`(max_tokens / 5).max(1)`) answer headroom when thinking is enabled.
pub fn resolve_think_budget(
    is_gemma4: bool,
    thinking_enabled: bool,
    effort: Option<&str>,
    explicit_budget: Option<u32>,
    max_tokens: u32,
) -> u32 {
    resolve_think_budget_for_model(
        is_gemma4,
        false,
        thinking_enabled,
        effort,
        explicit_budget,
        max_tokens,
    )
}

pub fn resolve_think_budget_for_model(
    is_gemma4: bool,
    is_glimmer: bool,
    thinking_enabled: bool,
    effort: Option<&str>,
    explicit_budget: Option<u32>,
    max_tokens: u32,
) -> u32 {
    if !thinking_enabled {
        return 0;
    }
    if explicit_budget == Some(0) {
        return 0;
    }
    let base = match explicit_budget {
        Some(v) => v,
        None if is_glimmer => match normalize_reasoning_effort(effort) {
            Some("low") => 2048,
            Some("medium") => 8192,
            Some("high") => 16384,
            Some("xhigh") => 0, // unlimited before headroom clamp
            None => 384,        // bounded default CoT so 15-31 tok/s stays under 30s client timeouts
            Some("off") => 0,
            Some(_) => 16384,
        },
        None if is_gemma4 => match normalize_reasoning_effort(effort) {
            Some("off") => 0,
            Some("low") => 512,
            Some("medium") => 1024,
            Some("high") | None => 2048,
            Some("xhigh") => 0, // unlimited before headroom clamp
            Some(_) => 2048,
        },
        None => match normalize_reasoning_effort(effort) {
            Some("off") => 0,
            Some("low") => 512,
            Some("medium") | None => 1024,
            Some("high") => 2048,
            Some("xhigh") => 4096,
            Some(_) => 2048,
        },
    };
    // Monotonic 20% answer headroom (at least 1 token) across all max_tokens values.
    let headroom = (max_tokens / 5).max(1);
    let max_think = max_tokens.saturating_sub(headroom);
    if base == 0 {
        max_think
    } else {
        base.min(max_think)
    }
}

fn resolve_stop_ids(tok: &TokenizerWrapper, stop: Option<&serde_json::Value>) -> Vec<u32> {
    let mut out = Vec::new();
    for default_stop in [
        "<|im_end|>",
        "<|endoftext|>",
        "<turn|>",
        "<end_of_turn>",
        "<eos>",
        "<|eot_id|>",
        "<|eot|>",
        "<|end_of_text|>",
        "<|tool_response>",
    ] {
        if let Some(id) = tok.token_to_id(default_stop) {
            if !out.contains(&id) {
                out.push(id);
            }
        }
    }
    let Some(val) = stop else {
        return out;
    };
    let strings: Vec<&str> = match val {
        serde_json::Value::String(s) => vec![s.as_str()],
        serde_json::Value::Array(arr) => arr.iter().filter_map(|v| v.as_str()).collect(),
        _ => Vec::new(),
    };
    for s in strings {
        if let Some(id) = tok.token_to_id(s) {
            if !out.contains(&id) {
                out.push(id);
            }
        }
    }
    out
}

/// Extract non-empty string stop sequences from OpenAI `stop` (`string | string[]`).
fn extract_stop_strings(stop: Option<&serde_json::Value>) -> Vec<String> {
    let Some(val) = stop else {
        return Vec::new();
    };
    let raw: Vec<&str> = match val {
        serde_json::Value::String(s) => vec![s.as_str()],
        serde_json::Value::Array(arr) => arr.iter().filter_map(|v| v.as_str()).collect(),
        _ => Vec::new(),
    };
    let mut out = Vec::new();
    for s in raw {
        if s.is_empty() {
            continue;
        }
        if !out.iter().any(|existing: &String| existing == s) {
            out.push(s.to_string());
            if out.len() >= 16 {
                break;
            }
        }
    }
    out
}

/// Truncate `text` at the earliest occurrence of any stop string.
/// Returns `(truncated_text, matched)`.
fn truncate_at_stop_strings(text: &str, stops: &[String]) -> (String, bool) {
    if stops.is_empty() || text.is_empty() {
        return (text.to_string(), false);
    }
    let mut earliest: Option<usize> = None;
    for stop in stops {
        if let Some(idx) = text.find(stop.as_str()) {
            earliest = Some(match earliest {
                Some(cur) => cur.min(idx),
                None => idx,
            });
        }
    }
    if let Some(idx) = earliest {
        (text[..idx].to_string(), true)
    } else {
        (text.to_string(), false)
    }
}

/// Streaming UTF-8-safe holdback buffer that detects multi-token string stop sequences
/// spanning chunk boundaries without leaking stop strings to the client.
struct StopStreamFilter {
    stops: Vec<String>,
    max_holdback: usize,
    buf: String,
    matched: bool,
}

impl StopStreamFilter {
    fn new(stops: Vec<String>) -> Self {
        let max_holdback = stops
            .iter()
            .map(|s| s.len())
            .max()
            .unwrap_or(0)
            .saturating_sub(1);
        Self {
            stops,
            max_holdback,
            buf: String::new(),
            matched: false,
        }
    }

    fn is_active(&self) -> bool {
        !self.stops.is_empty()
    }

    fn push(&mut self, piece: &str) -> (String, bool) {
        if self.matched {
            return (String::new(), true);
        }
        if !self.is_active() {
            return (piece.to_string(), false);
        }
        self.buf.push_str(piece);
        let mut earliest: Option<usize> = None;
        for stop in &self.stops {
            if let Some(idx) = self.buf.find(stop.as_str()) {
                earliest = Some(match earliest {
                    Some(cur) => cur.min(idx),
                    None => idx,
                });
            }
        }
        if let Some(idx) = earliest {
            self.matched = true;
            let prefix = self.buf[..idx].to_string();
            self.buf.clear();
            return (prefix, true);
        }
        if self.buf.len() <= self.max_holdback {
            return (String::new(), false);
        }
        let mut cut = self.buf.len() - self.max_holdback;
        while cut > 0 && !self.buf.is_char_boundary(cut) {
            cut -= 1;
        }
        if cut == 0 {
            return (String::new(), false);
        }
        let emit = self.buf[..cut].to_string();
        self.buf.drain(..cut);
        (emit, false)
    }

    fn finish(&mut self) -> String {
        if self.matched {
            self.buf.clear();
            return String::new();
        }
        std::mem::take(&mut self.buf)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct RequestLatencyMetrics {
    ttft_ms: Option<f64>,
    total_ms: f64,
    prefill_tok_s: Option<f64>,
    decode_tok_s: Option<f64>,
}

fn compute_request_latency(
    ttft_ms: Option<f64>,
    total_ms: f64,
    prompt_tokens: u32,
    completion_tokens: u32,
    done_stats: Option<DoneStats>,
) -> RequestLatencyMetrics {
    let clean_total = if total_ms.is_finite() && total_ms >= 0.0 {
        total_ms
    } else {
        0.0
    };
    let clean_ttft = ttft_ms.filter(|v| v.is_finite() && *v >= 0.0);
    let cached_tokens = done_stats
        .map(|s| s.cached_tokens.min(prompt_tokens))
        .unwrap_or(0);
    let uncached_prompt = prompt_tokens.saturating_sub(cached_tokens);
    let engine_prefill = done_stats
        .and_then(|s| finite_non_neg(s.prefill_tps))
        .filter(|&v| v > 0.0)
        .map(round1);
    let prefill_tok_s = engine_prefill.or_else(|| match clean_ttft {
        Some(ttft) if ttft > 0.0 && uncached_prompt > 0 => {
            let tps = uncached_prompt as f64 / (ttft / 1000.0);
            if tps.is_finite() && tps >= 0.0 {
                Some(round1(tps))
            } else {
                None
            }
        }
        _ => None,
    });
    let engine_decode = (completion_tokens > 1)
        .then(|| {
            done_stats
                .and_then(|s| finite_non_neg(s.decode_tps))
                .filter(|&v| v > 0.0)
                .map(round1)
        })
        .flatten();
    let decode_tok_s = engine_decode.or_else(|| match clean_ttft {
        Some(ttft) if completion_tokens > 1 && clean_total > ttft => {
            let decode_secs = (clean_total - ttft) / 1000.0;
            let tps = (completion_tokens - 1) as f64 / decode_secs;
            if tps.is_finite() && tps >= 0.0 {
                Some(round1(tps))
            } else {
                None
            }
        }
        _ => None,
    });
    RequestLatencyMetrics {
        ttft_ms: clean_ttft.map(round1),
        total_ms: round1(clean_total),
        prefill_tok_s,
        decode_tok_s,
    }
}

#[allow(clippy::too_many_arguments)]
fn format_request_log_line(
    endpoint: &'static str,
    model: &str,
    stream: bool,
    status: u16,
    prompt_tokens: u32,
    cached_tokens: u32,
    completion_tokens: u32,
    latency: RequestLatencyMetrics,
    spec_avg_accept: Option<f64>,
    finish_reason: &str,
) -> String {
    let fmt1 = |v: Option<f64>| v.map(|x| format!("{x:.1}")).unwrap_or_else(|| "-".to_string());
    let fmt2 = |v: Option<f64>| v.map(|x| format!("{x:.2}")).unwrap_or_else(|| "-".to_string());
    format!(
        "[zako-worker] req endpoint={endpoint} model={model} stream={stream} status={status} prompt={prompt_tokens} cached={cached_tokens} comp={completion_tokens} ttft_ms={} total_ms={:.1} prefill_tok_s={} decode_tok_s={} spec_accept={} finish={finish_reason}",
        fmt1(latency.ttft_ms),
        latency.total_ms,
        fmt1(latency.prefill_tok_s),
        fmt1(latency.decode_tok_s),
        fmt2(spec_avg_accept),
    )
}

#[allow(clippy::too_many_arguments)]

fn compute_finish_reason(
    has_tool_calls: bool,
    prompt_tokens: u32,
    completion_tokens: u32,
    max_output_tokens: u32,
    max_seq: u32,
) -> &'static str {
    if has_tool_calls {
        "tool_calls"
    } else if (max_output_tokens > 0 && completion_tokens >= max_output_tokens)
        || (max_seq > 0 && prompt_tokens.saturating_add(completion_tokens) >= max_seq)
    {
        "length"
    } else {
        "stop"
    }
}

fn log_request_completion(
    endpoint: &'static str,
    model: &str,
    stream: bool,
    status: u16,
    ttft_ms: Option<f64>,
    total_ms: f64,
    prompt_tokens: u32,
    completion_tokens: u32,
    finish_reason: &str,
    done_stats: Option<DoneStats>,
) {
    let latency = compute_request_latency(
        ttft_ms,
        total_ms,
        prompt_tokens,
        completion_tokens,
        done_stats,
    );
    if let Some(t_ms) = latency.ttft_ms {
        WORKER_TTFT_HIST.observe(TTFT_BUCKETS_SECS, t_ms / 1000.0);
        WORKER_REQ_DURATION_HIST.observe(REQ_DURATION_BUCKETS_SECS, total_ms / 1000.0);
    }
    if let Some(tps) = latency.decode_tok_s {
        if tps > 0.0 {
            WORKER_TPOT_HIST.observe(TPOT_BUCKETS_SECS, 1.0 / tps);
        }
    }
    if let Some(ds) = done_stats {
        if ds.cached_tokens > 0 {
            WORKER_CACHED_TOKENS_TOTAL.fetch_add(ds.cached_tokens as u64, Ordering::Relaxed);
        }
        if ds.think_loop_cuts > 0 {
            WORKER_THINK_LOOP_CUTS_TOTAL.fetch_add(ds.think_loop_cuts as u64, Ordering::Relaxed);
        }
    }
    let cached_tokens = done_stats
        .map(|s| s.cached_tokens.min(prompt_tokens))
        .unwrap_or(0);
    let spec_avg_accept = done_stats
        .and_then(|s| finite_non_neg(s.avg_accept))
        .filter(|&v| v > 0.0)
        .map(|v| (v * 100.0).round() / 100.0);
    eprintln!(
        "{}",
        format_request_log_line(
            endpoint,
            model,
            stream,
            status,
            prompt_tokens,
            cached_tokens,
            completion_tokens,
            latency,
            spec_avg_accept,
            finish_reason,
        )
    );
    tracing::info!(
        endpoint = endpoint,
        model = model,
        stream = stream,
        status = status,
        ttft_ms = latency.ttft_ms,
        total_ms = latency.total_ms,
        prompt_tokens = prompt_tokens,
        cached_tokens = cached_tokens,
        completion_tokens = completion_tokens,
        prefill_tok_s = latency.prefill_tok_s,
        decode_tok_s = latency.decode_tok_s,
        spec_avg_accept = spec_avg_accept,
        finish_reason = finish_reason,
        "request completed"
    );
}

async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let request_started = Instant::now();
    let req_model = req.model.clone();
    let is_stream = req.stream;
    match handle_chat_completions(state, headers, req, request_started).await {
        Ok(resp) => resp,
        Err(e) => {
            let status = e.http_status();
            let total_ms = request_started.elapsed().as_secs_f64() * 1000.0;
            log_request_completion(
                "/v1/chat/completions",
                &req_model,
                is_stream,
                status,
                None,
                total_ms,
                0,
                0,
                "error",
                None,
            );
            error_response(e)
        }
    }
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn finite_non_neg(v: f32) -> Option<f64> {
    let f = v as f64;
    if f.is_finite() && f >= 0.0 {
        Some(f)
    } else {
        None
    }
}

fn build_timings(stats: Option<DoneStats>) -> CompletionTimings {
    let s = stats.unwrap_or(DoneStats {
        completion_tokens: 0,
        cached_tokens: 0,
        prefill_tps: 0.0,
        decode_tps: 0.0,
        avg_accept: 1.0,
        prefix_hit_ns: 0,
        vram_mib: 0.0,
        think_loop_cuts: 0,
    });
    CompletionTimings {
        prefill_tokens_per_second: finite_non_neg(s.prefill_tps).unwrap_or(0.0),
        decode_tokens_per_second: finite_non_neg(s.decode_tps).unwrap_or(0.0),
        spec_avg_accept: finite_non_neg(s.avg_accept).filter(|&v| v > 0.0).unwrap_or(1.0),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_complete_metrics(
    stats: Option<DoneStats>,
    prompt_tokens: u32,
    completion_tokens: u32,
    context_window: u32,
    max_output_tokens: u32,
    ttft_ms: Option<f64>,
    elapsed_ms: f64,
    engine_done: bool,
) -> ZakoMetrics {
    let (prefill_tps, decode_tps, spec_avg_accept, vram_mib, cache_read, cache_source) =
        match stats {
            Some(s) if engine_done => {
                let cached = s.cached_tokens.min(prompt_tokens);
                (
                    finite_non_neg(s.prefill_tps),
                    finite_non_neg(s.decode_tps),
                    finite_non_neg(s.avg_accept).filter(|&v| v > 0.0),
                    finite_non_neg(s.vram_mib).filter(|&v| v > 0.0),
                    Some(cached),
                    Some("engine".to_string()),
                )
            }
            _ => (None, None, None, None, None, Some("unavailable".to_string())),
        };
    let cache_hit_rate = match (cache_read, prompt_tokens) {
        (Some(cr), pt) if pt > 0 => Some(cr as f64 / pt as f64),
        _ => None,
    };
    ZakoMetrics {
        phase: "complete".to_string(),
        prompt_tokens,
        output_tokens: Some(completion_tokens),
        context_used: prompt_tokens.saturating_add(completion_tokens),
        context_window,
        max_output_tokens: Some(max_output_tokens),
        prefill_tps,
        decode_tps,
        ttft_ms: ttft_ms.map(round1),
        elapsed_ms: Some(round1(elapsed_ms)),
        cache_read_tokens: cache_read,
        cache_hit_rate,
        cache_source,
        spec_avg_accept,
        vram_mib,
        engine_done: Some(engine_done),
    }
}

struct InferenceLease {
    pool: ModelPool,
    model: Option<String>,
    cancelled: Arc<AtomicU64>,
    track_cancel: bool,
}

impl InferenceLease {
    fn new(pool: &ModelPool, id: &str, cancelled: Arc<AtomicU64>) -> Self {
        Self { pool: pool.clone(), model: Some(id.to_owned()), cancelled, track_cancel: false }
    }

    /// Arm cancellation counting once engine execution/streaming begins so
    /// pre-inference validation or tokenization errors do not inflate `requests_cancelled`.
    fn arm_cancel_tracking(&mut self) {
        self.track_cancel = true;
    }

    async fn release(mut self) {
        // Stay armed while waiting for the pool mutex. Once acquired, release never yields.
        if let Some(id) = &self.model {
            self.pool.release(id).await;
            self.model = None;
            self.track_cancel = false;
        }
    }
}

impl Drop for InferenceLease {
    fn drop(&mut self) {
        if let Some(id) = self.model.take() {
            if self.track_cancel {
                self.cancelled.fetch_add(1, Ordering::Relaxed);
            }
            let pool = self.pool.clone();
            tokio::spawn(async move { pool.release(&id).await });
        }
    }
}

async fn handle_chat_completions(
    state: AppState,
    headers: HeaderMap,
    req: ChatCompletionRequest,
    request_started: Instant,
) -> WorkerResult<Response> {
    let raw_msgs: Vec<serde_json::Value> = req
        .messages
        .iter()
        .map(|m| {
            serde_json::to_value(m)
                .unwrap_or_else(|_| serde_json::json!({ "role": m.role, "content": m.content }))
        })
        .collect();
    let (needs_vision, needs_audio) = detect_multimodal_needs(&raw_msgs);

    let (entry, handle) = state
        .pool
        .acquire(&req.model, needs_vision, needs_audio)
        .await?;
    let canonical = entry.model_id.clone();
    let mut lease = InferenceLease::new(&state.pool, &canonical, state.requests_cancelled.clone());

    let tok = match state.get_tokenizer(&canonical).await {
        Ok(t) => t,
        Err(e) => {
            lease.release().await;
            state.failed_requests.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
    };

    let req_id_str = state.next_id("chatcmpl");
    let has_mm = has_multimodal_blocks(&raw_msgs);
    let t_mm = Instant::now();
    let mut mm = if !has_mm {
        PreparedMultimodal {
            messages: req.messages.clone(),
            vis_handle: None,
            vis_soft_counts: Vec::new(),
            aud_handle: None,
            aud_token_counts: Vec::new(),
            timings: MultimodalTimings::default(),
        }
    } else {
        let permit = match state.mm_semaphore.clone().acquire_owned().await {
            Ok(p) => p,
            Err(_) => {
                lease.release().await;
                state.failed_requests.fetch_add(1, Ordering::Relaxed);
                return Err(WorkerError::Internal(
                    "multimodal semaphore closed".to_string(),
                ));
            }
        };
        let msgs_owned = req.messages.clone();
        let raw_owned = raw_msgs.clone();
        let shm_dir = state.shm_dir.clone();
        let req_id_owned = req_id_str.clone();
        let native_audio = entry.supports_audio();
        let is_gemma4 = entry.is_gemma4();
        let is_glimmer = entry.is_glimmer();
        let image_cache = Arc::clone(&state.image_cache);
        let res = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            prepare_multimodal(
                &msgs_owned,
                &raw_owned,
                &shm_dir,
                &req_id_owned,
                native_audio,
                is_gemma4,
                is_glimmer,
                &image_cache,
            )
        })
        .await;
        match res {
            Ok(Ok(m)) => m,
            Ok(Err(e)) => {
                lease.release().await;
                state.failed_requests.fetch_add(1, Ordering::Relaxed);
                return Err(e);
            }
            Err(e) => {
                lease.release().await;
                state.failed_requests.fetch_add(1, Ordering::Relaxed);
                return Err(WorkerError::Internal(format!(
                    "multimodal preprocessing join error: {e}"
                )));
            }
        }
    };
    let mm_ms = t_mm.elapsed().as_secs_f64() * 1000.0;

    let kwargs_effort = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|v| v.get("reasoning_effort"))
        .and_then(|v| v.as_str());
    let reasoning_obj_effort = req
        .reasoning
        .as_ref()
        .and_then(|v| v.get("effort"))
        .and_then(|v| v.as_str());
    let eff_reasoning_effort = normalize_reasoning_effort(req.reasoning_effort.as_deref())
        .or_else(|| normalize_reasoning_effort(reasoning_obj_effort))
        .or_else(|| normalize_reasoning_effort(kwargs_effort))
        .or_else(|| normalize_reasoning_effort(Some(entry.effective_reasoning_effort())));
    let kwargs_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|v| v.get("enable_thinking"))
        .and_then(|v| v.as_bool());
    let thinking_obj_flag = req
        .thinking
        .as_ref()
        .and_then(|v| v.get("type"))
        .and_then(|v| v.as_str())
        .and_then(|t| match t.trim().to_ascii_lowercase().as_str() {
            "disabled" => Some(false),
            "enabled" | "adaptive" => Some(true),
            _ => None,
        });
    let eff_enable_thinking = req
        .enable_thinking
        .or(kwargs_thinking)
        .or(thinking_obj_flag);

    for (field, raw_opt) in [
        ("reasoning_effort", req.reasoning_effort.as_deref()),
        ("reasoning.effort", reasoning_obj_effort),
        ("chat_template_kwargs.reasoning_effort", kwargs_effort),
    ] {
        if let Some(raw) = raw_opt {
            if !raw.trim().is_empty() && normalize_reasoning_effort(Some(raw)).is_none() {
                lease.release().await;
                state.failed_requests.fetch_add(1, Ordering::Relaxed);
                return Err(WorkerError::BadRequest(format!(
                    "invalid `{field}`: `{raw}` (expected one of: off, low, medium, high, xhigh)"
                )));
            }
        }
    }
    for (field, max_opt) in [
        ("max_tokens", req.max_tokens),
        ("max_completion_tokens", req.max_completion_tokens),
    ] {
        if let Some(0) = max_opt {
            lease.release().await;
            state.failed_requests.fetch_add(1, Ordering::Relaxed);
            return Err(WorkerError::BadRequest(format!(
                "invalid `{field}`: must be >= 1"
            )));
        }
    }

    for (name, val, min_v, max_v, allow_zero_min) in [
        ("temperature", req.temperature, 0.0f32, 100.0f32, true),
        ("think_temperature", req.think_temperature, -1.0f32, 100.0f32, true),
        ("top_p", req.top_p, 0.0f32, 1.0f32, false),
        ("min_p", req.min_p, 0.0f32, 1.0f32, true),
        ("presence_penalty", req.presence_penalty, -10.0f32, 10.0f32, true),
        ("frequency_penalty", req.frequency_penalty, -10.0f32, 10.0f32, true),
        ("repetition_penalty", req.repetition_penalty, 0.0f32, 10.0f32, false),
    ] {
        if let Some(v) = val {
            let ok = v.is_finite()
                && v <= max_v
                && if allow_zero_min { v >= min_v } else { v > min_v };
            if !ok {
                lease.release().await;
                state.failed_requests.fetch_add(1, Ordering::Relaxed);
                return Err(WorkerError::BadRequest(format!(
                    "invalid sampling parameter `{name}`: {v}"
                )));
            }
        }
    }

    let mut prompt_messages = prune_historical_reasoning(&mm.messages, req.preserve_thinking);
    let (effective_tools, forced_tool_hint, forced_tool_names) =
        match resolve_tool_choice(req.tool_choice.as_ref(), req.tools.as_deref()) {
            Ok(res) => res,
            Err(e) => {
                lease.release().await;
                state.failed_requests.fetch_add(1, Ordering::Relaxed);
                return Err(e);
            }
        };
    if let Some(hint) = forced_tool_hint {
        if let Some(first_sys) = prompt_messages.iter_mut().find(|m| m.role == "system") {
            let cur = first_sys.content_text();
            first_sys.content = serde_json::Value::String(if cur.is_empty() { hint } else { format!("{cur}\n\n{hint}") });
        } else {
            prompt_messages.insert(0, ChatMessage {
                role: "system".to_string(),
                content: serde_json::Value::String(hint),
                name: None,
                tool_call_id: None,
                reasoning_content: None,
                tool_calls: None,
            });
        }
    }
    if let Some(schema_hint) = format_response_format_hint(req.response_format.as_ref()) {
        if let Some(first_sys) = prompt_messages.iter_mut().find(|m| m.role == "system") {
            let cur = first_sys.content_text();
            first_sys.content = serde_json::Value::String(if cur.is_empty() {
                schema_hint
            } else {
                format!("{cur}\n\n{schema_hint}")
            });
        } else {
            prompt_messages.insert(0, ChatMessage {
                role: "system".to_string(),
                content: serde_json::Value::String(schema_hint),
                name: None,
                tool_call_id: None,
                reasoning_content: None,
                tool_calls: None,
            });
        }
    }
    let tok_cl = tok.clone();
    let canonical_tok = canonical.clone();
    let prompt_messages_tok = prompt_messages.clone();
    let effective_tools_tok = effective_tools.clone();
    let eff_reasoning_effort_tok = eff_reasoning_effort.map(str::to_owned);
    let (mut prompt_ids, mut starts_in_think) = match tokio::task::spawn_blocking(move || {
        crate::tokenizer::encode_chat_prompt_safe(
            &tok_cl,
            &canonical_tok,
            &prompt_messages_tok,
            effective_tools_tok.as_deref(),
            eff_reasoning_effort_tok.as_deref(),
            eff_enable_thinking,
            true,
        )
    })
    .await
    {
        Ok(Ok(res)) => res,
        Ok(Err(e)) => {
            lease.release().await;
            state.failed_requests.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
        Err(e) => {
            lease.release().await;
            state.failed_requests.fetch_add(1, Ordering::Relaxed);
            return Err(WorkerError::Internal(format!(
                "prompt tokenization join error: {e}"
            )));
        }
    };
    let thinking_enabled = match eff_enable_thinking {
        Some(flag) => flag,
        None => eff_reasoning_effort != Some("off"),
    };
    let mut prefilled_tool_body: Option<String> = None;
    let mut prefilled_atem_body: Option<String> = None;
    if !entry.is_gemma4() && !entry.is_glimmer() && !entry.is_lamq14() {
        if let Some(names) = forced_tool_names.as_deref().filter(|n| !n.is_empty()) {
            let (prefill, seed) = if starts_in_think {
                if names.len() == 1 {
                    (
                        format!("</think><tool_call>\n<function={}>\n", names[0]),
                        format!("<function={}>\n", names[0]),
                    )
                } else {
                    ("</think><tool_call>\n".to_string(), String::new())
                }
            } else if names.len() == 1 {
                (
                    format!("<tool_call>\n<function={}>\n", names[0]),
                    format!("<function={}>\n", names[0]),
                )
            } else {
                ("<tool_call>\n".to_string(), String::new())
            };
            if let Ok(prefill_ids) = tok.encode(&prefill, false) {
                prompt_ids.extend(prefill_ids);
                starts_in_think = false;
                prefilled_tool_body = Some(seed);
            }
        }
    } else if entry.is_glimmer() {
        if let Some(names) = forced_tool_names.as_deref().filter(|n| !n.is_empty()) {
            let header_prefix = if thinking_enabled {
                ""
            } else {
                "<|eom|><|start|>assistant"
            };
            let (prefill, seed) = if names.len() == 1 {
                (
                    format!(
                        "{header_prefix} to={}<|message|><atem:function_calls>\n<atem:invoke name=\"{}\">\n",
                        names[0], names[0]
                    ),
                    format!("<atem:invoke name=\"{}\">\n", names[0]),
                )
            } else {
                (
                    format!("{header_prefix} to=tool<|message|><atem:function_calls>\n"),
                    String::new(),
                )
            };
            if let Ok(prefill_ids) = tok.encode(&prefill, false) {
                prompt_ids.extend(prefill_ids);
                prefilled_atem_body = Some(seed);
            }
        }
    }
    if !mm.vis_soft_counts.is_empty() {
        let expanded = if entry.is_gemma4() {
            expand_image_tokens(&prompt_ids, &mm.vis_soft_counts)
        } else if entry.is_glimmer() {
            expand_glimmer_image_tokens(&prompt_ids, &mm.vis_soft_counts)
        } else {
            expand_qwen4_image_tokens(&prompt_ids, &mm.vis_soft_counts)
        };
        prompt_ids = match expanded {
            Ok(ids) => ids,
            Err(e) => {
                lease.release().await;
                state.failed_requests.fetch_add(1, Ordering::Relaxed);
                return Err(e.into());
            }
        };
    }
    if !mm.aud_token_counts.is_empty() {
        prompt_ids = match expand_audio_tokens(&prompt_ids, &mm.aud_token_counts) {
            Ok(ids) => ids,
            Err(e) => {
                lease.release().await;
                state.failed_requests.fetch_add(1, Ordering::Relaxed);
                return Err(e.into());
            }
        };
    }

    let prompt_tokens = prompt_ids.len() as u32;

    let vis_shm_name = match (mm.vis_handle.as_ref(), mm.aud_handle.as_ref()) {
        (Some(v), Some(a)) => format!("{}|{}", v.shm_name, a.shm_name),
        (Some(v), None) => v.shm_name.clone(),
        (None, Some(a)) => a.shm_name.clone(),
        (None, None) => String::new(),
    };

    let sampling = resolve_sampling_for_mode(&entry, &req, thinking_enabled);
    let stop_ids = resolve_stop_ids(&tok, req.stop.as_ref());
    let stop_strings = extract_stop_strings(req.stop.as_ref());
    let has_tools = effective_tools.as_ref().is_some_and(|t| !t.is_empty());
    let thinking_budget_tokens = req
        .thinking
        .as_ref()
        .and_then(|v| v.get("budget_tokens"))
        .and_then(|v| v.as_u64())
        .map(|n| n.min(u32::MAX as u64) as u32);
    let explicit_think_budget = req
        .thinking_token_budget
        .or(req.think_budget)
        .or(thinking_budget_tokens);
    let think_budget = resolve_think_budget_for_model(
        entry.is_gemma4(),
        entry.is_glimmer(),
        thinking_enabled,
        eff_reasoning_effort,
        explicit_think_budget,
        sampling.max_new,
    );

    let (grammar_mode, schema_keys) = resolve_request_grammar(
        entry.is_gemma4(),
        entry.is_lamq14(),
        req.response_format.as_ref(),
        forced_tool_names.as_deref(),
        effective_tools.as_deref(),
    );

    let add_req = AddRequest {
        max_new: sampling.max_new,
        temperature: sampling.temperature,
        think_temperature: sampling.think_temperature,
        top_p: sampling.top_p,
        min_p: sampling.min_p,
        top_k: sampling.top_k,
        presence_penalty: sampling.presence_penalty,
        frequency_penalty: sampling.frequency_penalty,
        repetition_penalty: sampling.repetition_penalty,
        seed: req.seed,
        think_budget,
        grammar_mode,
        mode_id: 0,
        stop_ids,
        prompt_ids,
        vis_shm: vis_shm_name,
        schema_keys,
        top_logprobs: req.top_logprobs.unwrap_or(0).min(zako_ipc::MAX_TOP_LOGPROBS),
    };

    let want_logprobs = req.logprobs.unwrap_or(false);
    if let Some(n_top) = req.top_logprobs {
        if n_top > zako_ipc::MAX_TOP_LOGPROBS {
            return Err(WorkerError::BadRequest(format!(
                "top_logprobs must be between 0 and {}, got {n_top}",
                zako_ipc::MAX_TOP_LOGPROBS
            )));
        }
        if !want_logprobs {
            return Err(WorkerError::BadRequest(
                "top_logprobs requires logprobs=true".to_string(),
            ));
        }
    }

    let mut extra_flags = if starts_in_think {
        zako_ipc::FLAG_IN_THINK
    } else {
        0
    };
    if want_logprobs {
        extra_flags |= zako_ipc::FLAG_LOGPROBS;
    }
    if eff_reasoning_effort == Some("off") {
        extra_flags |= zako_ipc::FLAG_DISABLE_LORA;
    }
    let mut shm_guards: Vec<Box<dyn std::any::Any + Send + Sync>> = Vec::new();
    if let Some(v) = mm.vis_handle.take() {
        shm_guards.push(Box::new(v));
    }
    if let Some(a) = mm.aud_handle.take() {
        shm_guards.push(Box::new(a));
    }
    // RampMeter session-aware KV admission gate (arXiv:2612.38927):
    // returning agentic turns bypass; brand-new sessions yield briefly under high KV demand.
    let rm_explicit_tag: Option<String> = headers
        .get("x-session-id")
        .or_else(|| headers.get("x-conversation-id"))
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .or_else(|| req.prompt_cache_key.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(ToString::to_string))
        .or_else(|| req.session_id.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(ToString::to_string))
        .or_else(|| req.user.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(ToString::to_string));
    let rm_first_user_salt: Option<String> = req.messages.iter().find_map(|m| {
        if m.role.eq_ignore_ascii_case("user") {
            return crate::domain::RampMeter::extract_user_content_salt(&m.content);
        }
        None
    });
    let rm_session_key = crate::domain::RampMeter::session_key_with_salt(
        rm_explicit_tag.as_deref(),
        &add_req.prompt_ids,
        rm_first_user_salt.as_deref(),
    );
    let rm_kv_cap = (entry.max_slots.max(1) as u64).saturating_mul(entry.max_seq.max(1) as u64);
    let mut rm_is_returning = false;
    let mut rm_admitted = false;
    for attempt in 0..15 {
        match state.ramp_meter.evaluate_at_with_policy(
            &canonical,
            rm_session_key,
            prompt_tokens as u64,
            rm_kv_cap,
            Instant::now(),
            attempt == 0,
        ) {
            crate::domain::AdmitDecision::DeferNewSession { .. } => {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            crate::domain::AdmitDecision::AllowReturning => {
                rm_is_returning = true;
                rm_admitted = true;
                break;
            }
            crate::domain::AdmitDecision::AllowNew => {
                rm_admitted = true;
                break;
            }
        }
    }
    if !rm_admitted {
        state.ramp_meter.register_admitted(
            &canonical,
            rm_session_key,
            prompt_tokens as u64,
            Instant::now(),
        );
    }
    let t_ipc = Instant::now();
    lease.arm_cancel_tracking();
    let (_, mut rx) = match handle
        .generate_stream_with_flags_and_guards(add_req, extra_flags, shm_guards)
        .await
    {
        Ok(r) => r,
        Err(e) => {
            lease.release().await;
            state.failed_requests.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
    };
    let ipc_ms = t_ipc.elapsed().as_secs_f64() * 1000.0;
    if has_mm {
        let t = mm.timings;
        eprintln!(
            "[zako-worker] mm_profile req={} model={} images={} cache_hits={} cache_misses={} mm_ms={:.1} extract_ms={:.1} preprocess_ms={:.1} shm_ms={:.1} ipc_ms={:.1}",
            req_id_str,
            canonical,
            t.n_images,
            t.cache_hits,
            t.cache_misses,
            mm_ms,
            t.extract_ms,
            t.preprocess_ms,
            t.shm_ms,
            ipc_ms,
        );
    }
    state
        .total_prompt_tokens
        .fetch_add(prompt_tokens as u64, Ordering::Relaxed);

    let created = unix_now();
    let context_window = entry.max_seq;
    let max_output_tokens = sampling.max_new;
    if req.stream {
        let include_usage = req
            .stream_options
            .as_ref()
            .map(|o| o.include_usage)
            .unwrap_or(false);
        let include_zako_metrics = req
            .stream_options
            .as_ref()
            .map(|o| o.include_zako_metrics)
            .unwrap_or(false);
        let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        let state_cl = state.clone();
        let canonical_cl = canonical.clone();
        let req_id_cl = req_id_str.clone();
        let vis_guard = mm.vis_handle;
        let aud_guard = mm.aud_handle;
        let tools_for_parser = effective_tools.clone();
        let stop_strings_cl = stop_strings.clone();

        tokio::spawn(async move {
            let mut stop_filter = StopStreamFilter::new(stop_strings_cl);
            let _vis_guard = vis_guard;
            let _aud_guard = aud_guard;

            let prefill_metrics = if include_zako_metrics {
                Some(ZakoMetrics {
                    phase: "prefill".to_string(),
                    prompt_tokens,
                    output_tokens: None,
                    context_used: prompt_tokens,
                    context_window,
                    max_output_tokens: Some(max_output_tokens),
                    ..Default::default()
                })
            } else {
                None
            };
            let first = ChatCompletionChunk {
                id: req_id_cl.clone(),
                object: "chat.completion.chunk",
                created,
                model: canonical_cl.clone(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    logprobs: None,
                    delta: ChatDelta {
                        role: Some("assistant"),
                        content: Some(String::new()),
                        reasoning_content: None,
                        tool_calls: None,
                    },
                    finish_reason: None,
                }],
                usage: None,
                zako_metrics: prefill_metrics,
            };
            if let Ok(j) = serde_json::to_string(&first) {
                if sse_tx.send(Ok(Event::default().data(j))).await.is_err() {
                    let total_ms = request_started.elapsed().as_secs_f64() * 1000.0;
                    log_request_completion(
                        "/v1/chat/completions",
                        &canonical_cl,
                        true,
                        499,
                        None,
                        total_ms,
                        prompt_tokens,
                        0,
                        "aborted",
                        None,
                    );
                    state_cl.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                    drop(rx);
                    lease.release().await;
                    return;
                }
            }

            let mut parser = ReasoningToolParser::new(starts_in_think, has_tools)
                .with_glimmer_header(entry.is_glimmer() && thinking_enabled)
                .with_prefilled_tool_call(prefilled_tool_body.as_deref())
                .with_prefilled_atem_tool_call(prefilled_atem_body.as_deref())
                .with_tool_schemas(tools_for_parser.as_deref());
            let mut pending_toks: Vec<u32> = Vec::new();
            let mut pending_lps: Vec<zako_ipc::TokenLogprob> = Vec::new();
            let mut lp_tracker = VisibleLogprobsTracker::default();
            let mut comp_count = 0u32;
            let mut failed = false;
            let mut aborted = false;
            let mut saw_terminal = false;
            let mut saw_tool_calls = false;
            let mut first_token_ms: Option<f64> = None;
            let mut done_stats: Option<DoneStats> = None;
            let mut last_metrics_write: Option<Instant> = None;
            let mut finish_reason_log: &'static str = "aborted";
            let mut stream_status: u16 = StatusCode::OK.as_u16();

            loop {
                tokio::select! {
                    biased;
                    _ = sse_tx.closed() => {
                        aborted = true;
                        finish_reason_log = "aborted";
                        stream_status = 499;
                        drop(rx);
                        break;
                    }
                    maybe_ev = rx.recv() => {
                        let Some(ev) = maybe_ev else {
                            if !saw_terminal {
                                let err_payload = sse_error_payload(
                                    "engine stream terminated prematurely before completion",
                                    "server_error",
                                    502,
                                );
                                if let Ok(j) = serde_json::to_string(&err_payload) {
                                    let _ = sse_tx.send(Ok(Event::default().data(j))).await;
                                }
                                failed = true;
                                finish_reason_log = "error";
                                stream_status = StatusCode::BAD_GATEWAY.as_u16();
                            }
                            break;
                        };
                        match ev {
                            EngineEvent::Tokens { tokens, logprobs, .. } => {
                                if !tokens.is_empty() && first_token_ms.is_none() {
                                    first_token_ms = Some(request_started.elapsed().as_secs_f64() * 1000.0);
                                }
                                comp_count = comp_count.saturating_add(tokens.len() as u32);
                                if include_zako_metrics && !tokens.is_empty() {
                                    let now = Instant::now();
                                    let due = last_metrics_write
                                        .map(|prev| now.duration_since(prev) >= Duration::from_millis(750))
                                        .unwrap_or(true);
                                    if due {
                                        let gen_chunk = ChatCompletionChunk {
                                            id: req_id_cl.clone(),
                                            object: "chat.completion.chunk",
                                            created,
                                            model: canonical_cl.clone(),
                                            choices: Vec::new(),
                                            usage: None,
                                            zako_metrics: Some(ZakoMetrics {
                                                phase: "generating".to_string(),
                                                prompt_tokens,
                                                output_tokens: Some(comp_count),
                                                context_used: prompt_tokens.saturating_add(comp_count),
                                                context_window,
                                                ttft_ms: first_token_ms.map(round1),
                                                ..Default::default()
                                            }),
                                        };
                                        if let Ok(j) = serde_json::to_string(&gen_chunk) {
                                            if sse_tx.send(Ok(Event::default().data(j))).await.is_err() {
                                                aborted = true;
                                                finish_reason_log = "aborted";
                                                stream_status = 499;
                                                drop(rx);
                                                break;
                                            }
                                        }
                                        last_metrics_write = Some(now);
                                    }
                                }
                                pending_toks.extend_from_slice(&tokens);
                                if want_logprobs {
                                    if let Some(lps) = logprobs {
                                        pending_lps.extend(lps);
                                    }
                                }
                                let before_len = pending_toks.len();
                                let drained_toks = pending_toks.clone();
                                let decoded = flush_utf8_tokens(&tok, &mut pending_toks, false);
                                let consumed = before_len.saturating_sub(pending_toks.len());
                                let (delta, visible_chunk_lps) =
                                    if want_logprobs && consumed > 0 && pending_lps.len() >= consumed {
                                        let lps_slice: Vec<_> = pending_lps.drain(..consumed).collect();
                                        let groups = split_utf8_token_groups(
                                            &tok,
                                            &drained_toks[..consumed],
                                            &lps_slice,
                                        );
                                        let mut agg = crate::parser::ParsedDelta::default();
                                        let mut vis_lps = Vec::new();
                                        for (g_text, g_items) in groups {
                                            let sub = parser.push(&g_text);
                                            vis_lps.extend(lp_tracker.push_group(g_text, g_items, &sub));
                                            agg.reasoning.push_str(&sub.reasoning);
                                            agg.content.push_str(&sub.content);
                                            agg.tool_calls.extend(sub.tool_calls);
                                        }
                                        (agg, vis_lps)
                                    } else {
                                        if decoded.is_empty() {
                                            continue;
                                        }
                                        (parser.push(&decoded), Vec::new())
                                    };
                                if delta.is_empty() {
                                    continue;
                                }
                                if !delta.tool_calls.is_empty() {
                                    saw_tool_calls = true;
                                }
                                let (filtered_content, hit_stop) = if !delta.content.is_empty() {
                                    stop_filter.push(&delta.content)
                                } else {
                                    (String::new(), false)
                                };
                                let chunk_logprobs = if !filtered_content.is_empty() && !visible_chunk_lps.is_empty() {
                                    Some(ChoiceLogprobs { content: visible_chunk_lps })
                                } else {
                                    None
                                };
                                if !filtered_content.is_empty()
                                    || !delta.reasoning.is_empty()
                                    || !delta.tool_calls.is_empty()
                                    || chunk_logprobs.is_some()
                                {
                                    let chunk = ChatCompletionChunk {
                                        id: req_id_cl.clone(),
                                        object: "chat.completion.chunk",
                                        created,
                                        model: canonical_cl.clone(),
                                        choices: vec![ChatChunkChoice {
                                            index: 0,
                                            delta: ChatDelta {
                                                role: None,
                                                content: if filtered_content.is_empty() { None } else { Some(filtered_content) },
                                                reasoning_content: if delta.reasoning.is_empty() { None } else { Some(delta.reasoning) },
                                                tool_calls: if delta.tool_calls.is_empty() { None } else { Some(delta.tool_calls) },
                                            },
                                            logprobs: chunk_logprobs,
                                            finish_reason: None,
                                        }],
                                        usage: None,
                                        zako_metrics: None,
                                    };
                                    if let Ok(j) = serde_json::to_string(&chunk) {
                                        if sse_tx.send(Ok(Event::default().data(j))).await.is_err() {
                                            aborted = true;
                                            finish_reason_log = "aborted";
                                            stream_status = 499;
                                            drop(rx);
                                            break;
                                        }
                                    }
                                }
                                if hit_stop {
                                    saw_terminal = true;
                                    finish_reason_log = "stop";
                                    stream_status = StatusCode::OK.as_u16();
                                    drop(rx);
                                    let stop_chunk = ChatCompletionChunk {
                                        id: req_id_cl.clone(),
                                        object: "chat.completion.chunk",
                                        created,
                                        model: canonical_cl.clone(),
                                        choices: vec![ChatChunkChoice {
                                            index: 0,
                                            logprobs: None,
                                            delta: ChatDelta {
                                                role: None,
                                                content: None,
                                                reasoning_content: None,
                                                tool_calls: None,
                                            },
                                            finish_reason: Some("stop"),
                                        }],
                                        usage: None,
                                        zako_metrics: None,
                                    };
                                    if let Ok(j) = serde_json::to_string(&stop_chunk) {
                                        let _ = sse_tx.send(Ok(Event::default().data(j))).await;
                                    }
                                    if include_usage || include_zako_metrics {
                                        let elapsed_ms = request_started.elapsed().as_secs_f64() * 1000.0;
                                        let final_metrics = ChatCompletionChunk {
                                            id: req_id_cl.clone(),
                                            object: "chat.completion.chunk",
                                            created,
                                            model: canonical_cl.clone(),
                                            choices: Vec::new(),
                                            usage: if include_usage {
                                                Some(UsageStats::new(prompt_tokens, comp_count, 0))
                                            } else {
                                                None
                                            },
                                            zako_metrics: if include_zako_metrics {
                                                Some(build_complete_metrics(
                                                    None,
                                                    prompt_tokens,
                                                    comp_count,
                                                    context_window,
                                                    max_output_tokens,
                                                    first_token_ms,
                                                    elapsed_ms,
                                                    true,
                                                ))
                                            } else {
                                                None
                                            },
                                        };
                                        if let Ok(j) = serde_json::to_string(&final_metrics) {
                                            let _ = sse_tx.send(Ok(Event::default().data(j))).await;
                                        }
                                    }
                                    break;
                                }
                            }
                            EngineEvent::Done(stats) => {
                                saw_terminal = true;
                                done_stats = Some(stats);
                                comp_count = stats.completion_tokens.max(comp_count);
                                if !pending_toks.is_empty() {
                                    let (delta, vis_tail_lps) = if want_logprobs && pending_lps.len() >= pending_toks.len() {
                                        let groups = split_utf8_token_groups(&tok, &pending_toks, &pending_lps);
                                        let mut agg = crate::parser::ParsedDelta::default();
                                        let mut vis_lps = Vec::new();
                                        for (g_text, g_items) in groups {
                                            let sub = parser.push(&g_text);
                                            vis_lps.extend(lp_tracker.push_group(g_text, g_items, &sub));
                                            agg.reasoning.push_str(&sub.reasoning);
                                            agg.content.push_str(&sub.content);
                                            agg.tool_calls.extend(sub.tool_calls);
                                        }
                                        (agg, vis_lps)
                                    } else {
                                        let decoded = tok.decode(&pending_toks, false).unwrap_or_default();
                                        (parser.push(&decoded), Vec::new())
                                    };
                                    pending_toks.clear();
                                    pending_lps.clear();
                                    if !delta.is_empty() || !vis_tail_lps.is_empty() {
                                        if !delta.tool_calls.is_empty() {
                                            saw_tool_calls = true;
                                        }
                                        let (filtered_content, _) = if !delta.content.is_empty() {
                                            stop_filter.push(&delta.content)
                                        } else {
                                            (String::new(), false)
                                        };
                                        let tail_logprobs = if !filtered_content.is_empty() && !vis_tail_lps.is_empty() {
                                            Some(ChoiceLogprobs { content: vis_tail_lps })
                                        } else {
                                            None
                                        };
                                        if !filtered_content.is_empty()
                                            || !delta.reasoning.is_empty()
                                            || !delta.tool_calls.is_empty()
                                            || tail_logprobs.is_some()
                                        {
                                            let chunk = ChatCompletionChunk {
                                                id: req_id_cl.clone(),
                                                object: "chat.completion.chunk",
                                                created,
                                                model: canonical_cl.clone(),
                                                choices: vec![ChatChunkChoice {
                                                    index: 0,
                                                    delta: ChatDelta {
                                                        role: None,
                                                        content: if filtered_content.is_empty() { None } else { Some(filtered_content) },
                                                        reasoning_content: if delta.reasoning.is_empty() { None } else { Some(delta.reasoning) },
                                                        tool_calls: if delta.tool_calls.is_empty() { None } else { Some(delta.tool_calls) },
                                                    },
                                                    logprobs: tail_logprobs,
                                                    finish_reason: None,
                                                }],
                                                usage: None,
                                                zako_metrics: None,
                                            };
                                            if let Ok(j) = serde_json::to_string(&chunk) {
                                                let _ = sse_tx.send(Ok(Event::default().data(j))).await;
                                            }
                                        }
                                    }
                                }
                                let tail = parser.finish();
                                let vis_finish_lps = if want_logprobs {
                                    lp_tracker.finish(&tail)
                                } else {
                                    Vec::new()
                                };
                                let (mut tail_content, _) = if !tail.content.is_empty() {
                                    stop_filter.push(&tail.content)
                                } else {
                                    (String::new(), false)
                                };
                                let rem = stop_filter.finish();
                                tail_content.push_str(&rem);
                                let finish_logprobs = if !tail_content.is_empty() && !vis_finish_lps.is_empty() {
                                    Some(ChoiceLogprobs { content: vis_finish_lps })
                                } else {
                                    None
                                };
                                if !tail_content.is_empty()
                                    || !tail.reasoning.is_empty()
                                    || !tail.tool_calls.is_empty()
                                    || finish_logprobs.is_some()
                                {
                                    if !tail.tool_calls.is_empty() {
                                        saw_tool_calls = true;
                                    }
                                    let chunk = ChatCompletionChunk {
                                        id: req_id_cl.clone(),
                                        object: "chat.completion.chunk",
                                        created,
                                        model: canonical_cl.clone(),
                                        choices: vec![ChatChunkChoice {
                                            index: 0,
                                            logprobs: finish_logprobs,
                                            delta: ChatDelta {
                                                role: None,
                                                content: if tail_content.is_empty() { None } else { Some(tail_content) },
                                                reasoning_content: if tail.reasoning.is_empty() { None } else { Some(tail.reasoning) },
                                                tool_calls: if tail.tool_calls.is_empty() { None } else { Some(tail.tool_calls) },
                                            },
                                            finish_reason: None,
                                        }],
                                        usage: None,
                                        zako_metrics: None,
                                    };
                                    if let Ok(j) = serde_json::to_string(&chunk) {
                                        let _ = sse_tx.send(Ok(Event::default().data(j))).await;
                                    }
                                }
                                let finish_reason = if stop_filter.matched {
                                    "stop"
                                } else {
                                    compute_finish_reason(
                                        saw_tool_calls,
                                        prompt_tokens,
                                        comp_count,
                                        max_output_tokens,
                                        context_window as u32,
                                    )
                                };
                                finish_reason_log = finish_reason;
                                stream_status = StatusCode::OK.as_u16();
                                let stop = ChatCompletionChunk {
                                    id: req_id_cl.clone(),
                                    object: "chat.completion.chunk",
                                    created,
                                    model: canonical_cl.clone(),
                                    choices: vec![ChatChunkChoice {
                                        index: 0,
                                        logprobs: None,
                                        delta: ChatDelta {
                                            role: None,
                                            content: None,
                                            reasoning_content: None,
                                            tool_calls: None,
                                        },
                                        finish_reason: Some(finish_reason),
                                    }],
                                    usage: None,
                                    zako_metrics: None,
                                };
                                if let Ok(j) = serde_json::to_string(&stop) {
                                    let _ = sse_tx.send(Ok(Event::default().data(j))).await;
                                }
                                if include_usage || include_zako_metrics {
                                    let elapsed_ms = request_started.elapsed().as_secs_f64() * 1000.0;
                                    let final_metrics = ChatCompletionChunk {
                                        id: req_id_cl.clone(),
                                        object: "chat.completion.chunk",
                                        created,
                                        model: canonical_cl.clone(),
                                        choices: Vec::new(),
                                        usage: if include_usage {
                                            Some(UsageStats::new(prompt_tokens, comp_count, stats.cached_tokens))
                                        } else {
                                            None
                                        },
                                        zako_metrics: if include_zako_metrics {
                                            Some(build_complete_metrics(
                                                Some(stats),
                                                prompt_tokens,
                                                comp_count,
                                                context_window,
                                                max_output_tokens,
                                                first_token_ms,
                                                elapsed_ms,
                                                true,
                                            ))
                                        } else {
                                            None
                                        },
                                    };
                                    if let Ok(j) = serde_json::to_string(&final_metrics) {
                                        let _ = sse_tx.send(Ok(Event::default().data(j))).await;
                                    }
                                }
                                break;
                            }
                            EngineEvent::Error { code, message } => {
                                let err_payload =
                                    sse_error_payload(&message, "server_error", code);
                                if let Ok(j) = serde_json::to_string(&err_payload) {
                                    let _ = sse_tx.send(Ok(Event::default().data(j))).await;
                                }
                                saw_terminal = true;
                                failed = true;
                                finish_reason_log = "error";
                                stream_status = if code >= 100 { code } else { 500 };
                                break;
                            }
                        }
                    }
                }
            }

            if !aborted && !failed && saw_terminal {
                let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
            }
            let total_ms = request_started.elapsed().as_secs_f64() * 1000.0;
            log_request_completion(
                "/v1/chat/completions",
                &canonical_cl,
                true,
                stream_status,
                first_token_ms,
                total_ms,
                prompt_tokens,
                comp_count,
                finish_reason_log,
                done_stats,
            );
            state_cl
                .total_completion_tokens
                .fetch_add(comp_count as u64, Ordering::Relaxed);
            if aborted {
                state_cl.requests_cancelled.fetch_add(1, Ordering::Relaxed);
            } else if failed {
                state_cl.failed_requests.fetch_add(1, Ordering::Relaxed);
            } else if saw_terminal {
                state_cl.completed_requests.fetch_add(1, Ordering::Relaxed);
                if let Some(st) = done_stats {
                    state_cl.ramp_meter.record_turn_completion(
                        &canonical_cl,
                        rm_session_key,
                        (prompt_tokens as u64).saturating_add(comp_count as u64),
                        st.cached_tokens as u64,
                        rm_is_returning,
                    );
                }
            }
            lease.release().await;
        });

        let stream = ReceiverStream::new(sse_rx);
        let mut resp = Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
        resp.headers_mut().insert(
            header::HeaderName::from_static("x-accel-buffering"),
            header::HeaderValue::from_static("no"),
        );
        return Ok(resp);
    }

    let _vis_guard = mm.vis_handle;
    let _aud_guard = mm.aud_handle;
    let (all_tokens, all_logprobs, done_stats, first_token_ms, done_comp) =
        match collect_non_streaming_events(&mut rx, request_started).await {
            Ok(res) => res,
            Err(e) => {
                lease.release().await;
                state.failed_requests.fetch_add(1, Ordering::Relaxed);
                return Err(e);
            }
        };

    let mut parser = ReasoningToolParser::new(starts_in_think, has_tools)
        .with_glimmer_header(entry.is_glimmer() && thinking_enabled)
        .with_prefilled_tool_call(prefilled_tool_body.as_deref())
        .with_prefilled_atem_tool_call(prefilled_atem_body.as_deref())
        .with_tool_schemas(effective_tools.as_deref());
    let (mut parsed, nonstream_logprobs) = if want_logprobs && !all_tokens.is_empty() && all_logprobs.len() == all_tokens.len() {
        let mut lp_tracker = VisibleLogprobsTracker::default();
        let mut agg = crate::parser::ParsedDelta::default();
        let mut vis_lps = Vec::new();
        for (g_text, g_items) in split_utf8_token_groups(&tok, &all_tokens, &all_logprobs) {
            let sub = parser.push(&g_text);
            vis_lps.extend(lp_tracker.push_group(g_text, g_items, &sub));
            agg.reasoning.push_str(&sub.reasoning);
            agg.content.push_str(&sub.content);
            agg.tool_calls.extend(sub.tool_calls);
        }
        let tail = parser.finish();
        vis_lps.extend(lp_tracker.finish(&tail));
        agg.reasoning.push_str(&tail.reasoning);
        agg.content.push_str(&tail.content);
        agg.tool_calls.extend(tail.tool_calls);
        let lp_opt = (!vis_lps.is_empty()).then_some(ChoiceLogprobs { content: vis_lps });
        (agg, lp_opt)
    } else {
        let raw_text = tok.decode(&all_tokens, false).unwrap_or_default();
        let mut agg = parser.push(&raw_text);
        let tail = parser.finish();
        agg.reasoning.push_str(&tail.reasoning);
        agg.content.push_str(&tail.content);
        agg.tool_calls.extend(tail.tool_calls);
        (agg, None)
    };

    let (truncated_content, stopped_by_seq) = truncate_at_stop_strings(&parsed.content, &stop_strings);
    parsed.content = truncated_content;
    let completion_tokens = done_comp.max(all_tokens.len() as u32);
    let finish_reason = if stopped_by_seq {
        "stop".to_string()
    } else {
        compute_finish_reason(
            !parsed.tool_calls.is_empty(),
            prompt_tokens,
            completion_tokens,
            max_output_tokens,
            context_window as u32,
        )
        .to_string()
    };

    let elapsed_ms = request_started.elapsed().as_secs_f64() * 1000.0;
    let cached_tokens = done_stats.map(|s| s.cached_tokens).unwrap_or(0);
    let engine_done = done_stats.is_some();

    log_request_completion(
        "/v1/chat/completions",
        &canonical,
        false,
        StatusCode::OK.as_u16(),
        first_token_ms,
        elapsed_ms,
        prompt_tokens,
        completion_tokens,
        &finish_reason,
        done_stats,
    );

    state
        .total_completion_tokens
        .fetch_add(completion_tokens as u64, Ordering::Relaxed);
    state.completed_requests.fetch_add(1, Ordering::Relaxed);
    if engine_done {
        state.ramp_meter.record_turn_completion(
            &canonical,
            rm_session_key,
            (prompt_tokens as u64).saturating_add(completion_tokens as u64),
            cached_tokens as u64,
            rm_is_returning,
        );
    }
    lease.release().await;

    let resp = ChatCompletionResponse {
        id: req_id_str,
        object: "chat.completion",
        created,
        model: canonical,
        choices: vec![ChatChoice {
            index: 0,
            logprobs: nonstream_logprobs,
            message: ChatMessage {
                role: "assistant".to_string(),
                content: serde_json::Value::String(parsed.content),
                name: None,
                tool_call_id: None,
                reasoning_content: if parsed.reasoning.is_empty() {
                    None
                } else {
                    Some(parsed.reasoning)
                },
                tool_calls: if parsed.tool_calls.is_empty() {
                    None
                } else {
                    Some(parsed.tool_calls)
                },
            },
            finish_reason,
        }],
        usage: UsageStats::new(prompt_tokens, completion_tokens, cached_tokens),
        timings: Some(build_timings(done_stats)),
        zako_metrics: Some(build_complete_metrics(
            done_stats,
            prompt_tokens,
            completion_tokens,
            context_window,
            max_output_tokens,
            first_token_ms,
            elapsed_ms,
            engine_done,
        )),
    };
    Ok((StatusCode::OK, Json(resp)).into_response())
}

async fn completions(
    State(state): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> Response {
    let request_started = Instant::now();
    let req_model = req.model.clone();
    let is_stream = req.stream;
    match handle_completions(state, req, request_started).await {
        Ok(resp) => resp,
        Err(e) => {
            let status = e.http_status();
            let total_ms = request_started.elapsed().as_secs_f64() * 1000.0;
            log_request_completion(
                "/v1/completions",
                &req_model,
                is_stream,
                status,
                None,
                total_ms,
                0,
                0,
                "error",
                None,
            );
            error_response(e)
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn drive_completion_stream(
    mut rx: mpsc::Receiver<EngineEvent>,
    sse_tx: mpsc::Sender<Result<Event, Infallible>>,
    tok: TokenizerWrapper,
    req_id: String,
    created: u64,
    model: String,
    prompt_tokens: u32,
    max_tokens: u32,
    max_seq: u32,
    include_usage: bool,
    request_started: Instant,
    completed_requests: Arc<AtomicU64>,
    failed_requests: Arc<AtomicU64>,
    requests_cancelled: Arc<AtomicU64>,
    total_completion_tokens: Arc<AtomicU64>,
    stop_strings: Vec<String>,
) {
    let mut stop_filter = StopStreamFilter::new(stop_strings);
    let mut pending_toks: Vec<u32> = Vec::new();
    let mut comp_count = 0u32;
    let mut failed = false;
    let mut aborted = false;
    let mut saw_terminal = false;
    let mut first_token_ms: Option<f64> = None;
    let mut done_stats: Option<DoneStats> = None;
    let mut finish_reason_log: &'static str = "aborted";
    let mut stream_status: u16 = StatusCode::OK.as_u16();

    loop {
        tokio::select! {
            biased;
            _ = sse_tx.closed() => {
                aborted = true;
                finish_reason_log = "aborted";
                stream_status = 499;
                drop(rx);
                break;
            }
            maybe_ev = rx.recv() => {
                let Some(ev) = maybe_ev else {
                    if !saw_terminal {
                        let err_payload = sse_error_payload(
                            "engine stream terminated prematurely before completion",
                            "server_error",
                            502,
                        );
                        if let Ok(j) = serde_json::to_string(&err_payload) {
                            let _ = sse_tx.send(Ok(Event::default().data(j))).await;
                        }
                        failed = true;
                        finish_reason_log = "error";
                        stream_status = StatusCode::BAD_GATEWAY.as_u16();
                    }
                    break;
                };
                match ev {
                    EngineEvent::Tokens { tokens, .. } => {
                        if !tokens.is_empty() && first_token_ms.is_none() {
                            first_token_ms = Some(request_started.elapsed().as_secs_f64() * 1000.0);
                        }
                        comp_count = comp_count.saturating_add(tokens.len() as u32);
                        pending_toks.extend_from_slice(&tokens);
                        let decoded = flush_utf8_tokens(&tok, &mut pending_toks, true);
                        if decoded.is_empty() {
                            continue;
                        }
                        let (filtered, hit_stop) = stop_filter.push(&decoded);
                        if !filtered.is_empty() {
                            let chunk = CompletionChunk {
                                id: req_id.clone(),
                                object: "text_completion",
                                created,
                                model: model.clone(),
                                choices: vec![CompletionChunkChoice {
                                    index: 0,
                                    text: filtered,
                                    finish_reason: None,
                                }],
                                usage: None,
                            };
                            if let Ok(j) = serde_json::to_string(&chunk) {
                                if sse_tx.send(Ok(Event::default().data(j))).await.is_err() {
                                    aborted = true;
                                    finish_reason_log = "aborted";
                                    stream_status = 499;
                                    drop(rx);
                                    break;
                                }
                            }
                        }
                        if hit_stop {
                            saw_terminal = true;
                            finish_reason_log = "stop";
                            stream_status = StatusCode::OK.as_u16();
                            drop(rx);
                            let stop = CompletionChunk {
                                id: req_id.clone(),
                                object: "text_completion",
                                created,
                                model: model.clone(),
                                choices: vec![CompletionChunkChoice {
                                    index: 0,
                                    text: String::new(),
                                    finish_reason: Some("stop"),
                                }],
                                usage: None,
                            };
                            if let Ok(j) = serde_json::to_string(&stop) {
                                let _ = sse_tx.send(Ok(Event::default().data(j))).await;
                            }
                            if include_usage {
                                let usage_chunk = CompletionChunk {
                                    id: req_id.clone(),
                                    object: "text_completion",
                                    created,
                                    model: model.clone(),
                                    choices: Vec::new(),
                                    usage: Some(UsageStats::new(prompt_tokens, comp_count, 0)),
                                };
                                if let Ok(j) = serde_json::to_string(&usage_chunk) {
                                    let _ = sse_tx.send(Ok(Event::default().data(j))).await;
                                }
                            }
                            break;
                        }
                    }
                    EngineEvent::Done(stats) => {
                        saw_terminal = true;
                        done_stats = Some(stats);
                        comp_count = stats.completion_tokens.max(comp_count);
                        let mut tail_text = String::new();
                        if !pending_toks.is_empty() {
                            let decoded = tok.decode(&pending_toks, true).unwrap_or_default();
                            pending_toks.clear();
                            let (f, _) = stop_filter.push(&decoded);
                            tail_text.push_str(&f);
                        }
                        tail_text.push_str(&stop_filter.finish());
                        if !tail_text.is_empty() {
                            let chunk = CompletionChunk {
                                id: req_id.clone(),
                                object: "text_completion",
                                created,
                                model: model.clone(),
                                choices: vec![CompletionChunkChoice {
                                    index: 0,
                                    text: tail_text,
                                    finish_reason: None,
                                }],
                                usage: None,
                            };
                            if let Ok(j) = serde_json::to_string(&chunk) {
                                let _ = sse_tx.send(Ok(Event::default().data(j))).await;
                            }
                        }
                        let finish_reason = if stop_filter.matched {
                            "stop"
                        } else {
                            compute_finish_reason(
                                false,
                                prompt_tokens,
                                comp_count,
                                max_tokens,
                                max_seq,
                            )
                        };
                        finish_reason_log = finish_reason;
                        stream_status = StatusCode::OK.as_u16();
                        let stop = CompletionChunk {
                            id: req_id.clone(),
                            object: "text_completion",
                            created,
                            model: model.clone(),
                            choices: vec![CompletionChunkChoice {
                                index: 0,
                                text: String::new(),
                                finish_reason: Some(finish_reason),
                            }],
                            usage: None,
                        };
                        if let Ok(j) = serde_json::to_string(&stop) {
                            let _ = sse_tx.send(Ok(Event::default().data(j))).await;
                        }
                        if include_usage {
                            let usage_chunk = CompletionChunk {
                                id: req_id.clone(),
                                object: "text_completion",
                                created,
                                model: model.clone(),
                                choices: Vec::new(),
                                usage: Some(UsageStats::new(
                                    prompt_tokens,
                                    comp_count,
                                    stats.cached_tokens,
                                )),
                            };
                            if let Ok(j) = serde_json::to_string(&usage_chunk) {
                                let _ = sse_tx.send(Ok(Event::default().data(j))).await;
                            }
                        }
                        break;
                    }
                    EngineEvent::Error { code, message } => {
                        let err_payload = sse_error_payload(&message, "server_error", code);
                        if let Ok(j) = serde_json::to_string(&err_payload) {
                            let _ = sse_tx.send(Ok(Event::default().data(j))).await;
                        }
                        saw_terminal = true;
                        failed = true;
                        finish_reason_log = "error";
                        stream_status = if code >= 100 { code } else { 500 };
                        break;
                    }
                }
            }
        }
    }

    if !aborted && !failed && saw_terminal {
        let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
    }
    let total_ms = request_started.elapsed().as_secs_f64() * 1000.0;
    log_request_completion(
        "/v1/completions",
        &model,
        true,
        stream_status,
        first_token_ms,
        total_ms,
        prompt_tokens,
        comp_count,
        finish_reason_log,
        done_stats,
    );
    total_completion_tokens.fetch_add(comp_count as u64, Ordering::Relaxed);
    if aborted {
        requests_cancelled.fetch_add(1, Ordering::Relaxed);
    } else if failed {
        failed_requests.fetch_add(1, Ordering::Relaxed);
    } else if saw_terminal {
        completed_requests.fetch_add(1, Ordering::Relaxed);
    }
}

/// For Gemma 4 IT models on raw `/v1/completions`, bare `<bos><text>` is
/// out-of-distribution (causes `thought` leaks on 12B and repetition loops on
/// 26B). When the caller has not already supplied `<bos>` or `<|turn>` framing,
/// prepend the minimal model-turn + closed-thought prefix so generation starts
/// cleanly from the prompt text.
fn prepare_completion_prompt<'a>(is_gemma4: bool, prompt: &'a str) -> std::borrow::Cow<'a, str> {
    if is_gemma4 && !prompt.contains("<|turn>") && !prompt.starts_with("<bos>") {
        std::borrow::Cow::Owned(format!("<bos><|turn>model\n<|thought>\n<thought|>{prompt}"))
    } else {
        std::borrow::Cow::Borrowed(prompt)
    }
}

async fn handle_completions(
    state: AppState,
    req: CompletionRequest,
    request_started: Instant,
) -> WorkerResult<Response> {
    let (entry, handle) = state.pool.acquire(&req.model, false, false).await?;
    let canonical = entry.model_id.clone();
    let mut lease = InferenceLease::new(&state.pool, &canonical, state.requests_cancelled.clone());

    let tok = match state.get_tokenizer(&canonical).await {
        Ok(t) => t,
        Err(e) => {
            lease.release().await;
            state.failed_requests.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
    };

    let effective_prompt = prepare_completion_prompt(entry.is_gemma4(), &req.prompt);
    let mut prompt_ids = match tok.encode(effective_prompt.as_ref(), false) {
        Ok(ids) => ids,
        Err(e) => {
            lease.release().await;
            state.failed_requests.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
    };
    if entry.is_gemma4() && !effective_prompt.starts_with("<bos>") {
        let bos_id = tok.token_to_id("<bos>").unwrap_or(2);
        if prompt_ids.first().copied() != Some(bos_id) {
            prompt_ids.insert(0, bos_id);
        }
    }
    let prompt_tokens = prompt_ids.len() as u32;
    let comp_context_window = entry.max_seq as u32;
    state
        .total_prompt_tokens
        .fetch_add(prompt_tokens as u64, Ordering::Relaxed);

    let stop_ids = resolve_stop_ids(&tok, req.stop.as_ref());
    let stop_strings = extract_stop_strings(req.stop.as_ref());
    let (grammar_mode, schema_keys) = resolve_request_grammar(entry.is_gemma4(), entry.is_lamq14(), req.response_format.as_ref(), None, None);
    let add_req = AddRequest {
        max_new: req.max_tokens,
        temperature: req.temperature,
        think_temperature: req.temperature,
        top_p: req.top_p,
        min_p: req.min_p,
        top_k: req.top_k,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        repetition_penalty: req.repetition_penalty,
        seed: req.seed,
        think_budget: 0,
        grammar_mode,
        mode_id: 0,
        stop_ids,
        prompt_ids,
        vis_shm: String::new(),
        schema_keys,
        top_logprobs: 0,
    };

    lease.arm_cancel_tracking();
    let (_, mut rx) = match handle.generate_stream(add_req).await {
        Ok(r) => r,
        Err(e) => {
            lease.release().await;
            state.failed_requests.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
    };

    let req_id_str = state.next_id("cmpl");
    let created = unix_now();

    if req.stream {
        let include_usage = req
            .stream_options
            .as_ref()
            .is_some_and(|o| o.include_usage);
        let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        let state_cl = state.clone();
        let max_tokens = req.max_tokens;
        tokio::spawn(async move {
            drive_completion_stream(
                rx,
                sse_tx,
                tok,
                req_id_str,
                created,
                canonical,
                prompt_tokens,
                max_tokens,
                comp_context_window,
                include_usage,
                request_started,
                state_cl.completed_requests.clone(),
                state_cl.failed_requests.clone(),
                state_cl.requests_cancelled.clone(),
                state_cl.total_completion_tokens.clone(),
                stop_strings,
            )
            .await;
            lease.release().await;
        });
        let stream = ReceiverStream::new(sse_rx);
        let mut resp = Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
        resp.headers_mut().insert(
            header::HeaderName::from_static("x-accel-buffering"),
            header::HeaderValue::from_static("no"),
        );
        return Ok(resp);
    }

    let (all_tokens, _all_logprobs, done_stats, first_token_ms, done_comp) =
        match collect_non_streaming_events(&mut rx, request_started).await {
            Ok(res) => res,
            Err(e) => {
                lease.release().await;
                state.failed_requests.fetch_add(1, Ordering::Relaxed);
                return Err(e);
            }
        };

    let raw_text = tok.decode(&all_tokens, true).unwrap_or_default();
    let (text, stopped_by_seq) = truncate_at_stop_strings(&raw_text, &stop_strings);
    let completion_tokens = done_comp.max(all_tokens.len() as u32);
    let finish_reason = if stopped_by_seq {
        "stop".to_string()
    } else {
        compute_finish_reason(
            false,
            prompt_tokens,
            completion_tokens,
            req.max_tokens,
            comp_context_window,
        )
        .to_string()
    };
    let elapsed_ms = request_started.elapsed().as_secs_f64() * 1000.0;
    let cached_tokens = done_stats.map(|s| s.cached_tokens).unwrap_or(0);
    log_request_completion(
        "/v1/completions",
        &canonical,
        false,
        StatusCode::OK.as_u16(),
        first_token_ms,
        elapsed_ms,
        prompt_tokens,
        completion_tokens,
        &finish_reason,
        done_stats,
    );
    state
        .total_completion_tokens
        .fetch_add(completion_tokens as u64, Ordering::Relaxed);
    state.completed_requests.fetch_add(1, Ordering::Relaxed);
    lease.release().await;

    let resp = CompletionResponse {
        id: req_id_str,
        object: "text_completion",
        created,
        model: canonical,
        choices: vec![CompletionChoice {
            index: 0,
            text,
            finish_reason,
        }],
        usage: UsageStats::new(prompt_tokens, completion_tokens, cached_tokens),
    };
    Ok((StatusCode::OK, Json(resp)).into_response())
}

async fn audio_transcriptions(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Response {
    match handle_audio_transcriptions(state, &mut multipart).await {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(e) => error_response(e),
    }
}

async fn handle_audio_transcriptions(
    state: AppState,
    multipart: &mut Multipart,
) -> WorkerResult<AudioTranscriptionResponse> {
    let mut audio_bytes: Option<Vec<u8>> = None;
    let mut language: Option<String> = None;

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| WorkerError::BadRequest(format!("invalid multipart form: {e}")))?
    {
        match field.name() {
            Some("file") => {
                let data = field
                    .bytes()
                    .await
                    .map_err(|e| WorkerError::BadRequest(format!("read audio field: {e}")))?;
                audio_bytes = Some(data.to_vec());
            }
            Some("language") => {
                if let Ok(lang) = field.text().await {
                    let trimmed = lang.trim();
                    if !trimmed.is_empty() {
                        language = Some(trimmed.to_string());
                    }
                }
            }
            _ => {}
        }
    }

    let bytes = audio_bytes.ok_or_else(|| {
        WorkerError::BadRequest("missing 'file' field in multipart request".to_string())
    })?;
    let meta = validate_wav_bytes(&bytes)?;
    let res = state
        .stt
        .transcribe(&bytes, "wav", language.as_deref())
        .await?;

    Ok(AudioTranscriptionResponse {
        text: res.text,
        language: res.language,
        duration: res.duration_sec.or(Some(meta.duration_sec)),
    })
}

async fn embeddings(
    State(state): State<AppState>,
    Json(req): Json<crate::domain::EmbeddingRequest>,
) -> Response {
    let inputs = req.input.into_vec();
    if inputs.is_empty() {
        return error_response(WorkerError::BadRequest(
            "input must contain at least one text".to_string(),
        ));
    }
    let dim = req.dimensions.unwrap_or(crate::embed::DEFAULT_EMBED_DIM);
    if dim == 0 || dim > crate::embed::MAX_EMBED_DIM {
        return error_response(WorkerError::BadRequest(format!(
            "dimensions must be in 1..={}",
            crate::embed::MAX_EMBED_DIM
        )));
    }
    let enc_format = req
        .encoding_format
        .as_deref()
        .unwrap_or("float")
        .to_ascii_lowercase();
    if enc_format != "float" && enc_format != "base64" {
        return error_response(WorkerError::BadRequest(format!(
            "unsupported encoding_format '{enc_format}' (expected 'float' or 'base64')"
        )));
    }

    let model_name = req
        .model
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| "zako-embed-lexical-v1".to_string());

    let mut prompt_tokens: u32 = 0;
    let mut data = Vec::with_capacity(inputs.len());
    for (index, text) in inputs.into_iter().enumerate() {
        prompt_tokens = prompt_tokens.saturating_add(crate::embed::estimate_tokens(&text));
        let vec = crate::embed::embed_text_lexical(&text, dim);
        let embedding = if enc_format == "base64" {
            crate::domain::EmbeddingVector::Base64(crate::embed::encode_f32_base64(&vec))
        } else {
            crate::domain::EmbeddingVector::Float(vec)
        };
        data.push(crate::domain::EmbeddingData {
            object: "embedding",
            index,
            embedding,
        });
    }

    state.embed_requests_total.fetch_add(1, Ordering::Relaxed);
    state.completed_requests.fetch_add(1, Ordering::Relaxed);
    state
        .total_prompt_tokens
        .fetch_add(prompt_tokens as u64, Ordering::Relaxed);

    (StatusCode::OK, Json(crate::domain::EmbeddingResponse {
        object: "list",
        data,
        model: model_name,
        usage: crate::domain::EmbeddingUsage {
            prompt_tokens,
            total_tokens: prompt_tokens,
        },
    })).into_response()
}

async fn rerank(
    State(state): State<AppState>,
    Json(req): Json<crate::domain::RerankRequest>,
) -> Response {
    if req.query.trim().is_empty() {
        return error_response(WorkerError::BadRequest("query must be non-empty".to_string()));
    }
    if req.documents.is_empty() {
        return error_response(WorkerError::BadRequest(
            "documents must contain at least one entry".to_string(),
        ));
    }

    let docs: Vec<String> = req.documents.into_iter().map(|d| d.into_text()).collect();
    let mut total_tokens = crate::embed::estimate_tokens(&req.query);
    for d in &docs {
        total_tokens = total_tokens.saturating_add(crate::embed::estimate_tokens(d));
    }

    let scores = crate::embed::score_bm25_subword(&req.query, &docs);
    let mut indexed: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let top_n = req.top_n.unwrap_or(indexed.len()).min(indexed.len());
    let return_documents = req.return_documents.unwrap_or(true);
    let results = indexed
        .into_iter()
        .take(top_n)
        .map(|(index, relevance_score)| crate::domain::RerankResultItem {
            index,
            relevance_score,
            document: if return_documents {
                Some(crate::domain::RerankResultDocument {
                    text: docs[index].clone(),
                })
            } else {
                None
            },
        })
        .collect();

    let model_name = req
        .model
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| "zako-rerank-bm25-v1".to_string());
    let req_num = state.req_counter.fetch_add(1, Ordering::Relaxed);

    state.rerank_requests_total.fetch_add(1, Ordering::Relaxed);
    state.completed_requests.fetch_add(1, Ordering::Relaxed);
    state
        .total_prompt_tokens
        .fetch_add(total_tokens as u64, Ordering::Relaxed);

    (StatusCode::OK, Json(crate::domain::RerankResponse {
        id: format!("rerank-{req_num}"),
        model: model_name,
        results,
        usage: crate::domain::RerankUsage { total_tokens },
    })).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_bytelevel_tokenizer() -> TokenizerWrapper {
        // Minimal GPT-2 ByteLevel BPE tokenizer with ASCII tokens plus the 4 raw UTF-8 byte
        // tokens for '🚀' (U+1F680 = [0xF0, 0x9F, 0x9A, 0x80] -> ð, Ł, ļ, Ģ in ByteLevel).
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": false
            },
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": {
                    "H": 0,
                    "e": 1,
                    "l": 2,
                    "o": 3,
                    "!": 4,
                    "\u00f0": 5,
                    "\u0141": 6,
                    "\u013c": 7,
                    "\u0122": 8
                },
                "merges": []
            }
        }"#;
        TokenizerWrapper::from_json_str(json).expect("valid test bytelevel tokenizer")
    }

    #[test]
    fn flush_utf8_tokens_buffers_multitoken_dflash_frame_ending_mid_scalar() {
        let tok = test_bytelevel_tokenizer();
        let mut pending = Vec::new();

        // 6-token batch (>= 4 tokens, as emitted by DFlash2) ending with 1st byte of '🚀'.
        pending.extend_from_slice(&[0, 1, 2, 2, 3, 5]);
        let first = flush_utf8_tokens(&tok, &mut pending, false);
        assert_eq!(first, "Hello");
        assert!(!first.contains('\u{FFFD}'));
        assert_eq!(pending, vec![5]);

        // Second byte arrives alone: still incomplete, nothing emitted.
        pending.push(6);
        let second = flush_utf8_tokens(&tok, &mut pending, false);
        assert!(second.is_empty());
        assert_eq!(pending, vec![5, 6]);

        // Remaining 2 bytes plus '!' arrive: complete emoji + '!' emitted cleanly.
        pending.extend_from_slice(&[7, 8, 4]);
        let third = flush_utf8_tokens(&tok, &mut pending, false);
        assert_eq!(third, "🚀!");
        assert!(pending.is_empty());
    }

    #[tokio::test]
    async fn premature_engine_drop_non_streaming_returns_502() {
        let (tx, mut rx) = mpsc::channel(4);
        tx.send(EngineEvent::Tokens {
            tokens: vec![0, 1],
            in_think: false,
            logprobs: None,
        })
        .await
        .unwrap();
        drop(tx);

        let err = collect_non_streaming_events(&mut rx, Instant::now())
            .await
            .expect_err("premature drop must error");
        assert_eq!(err.http_status(), 502);
        assert!(matches!(err, WorkerError::BadGateway(_)));
    }

    #[tokio::test]
    async fn premature_engine_drop_streaming_emits_sse_error_without_done() {
        let tok = test_bytelevel_tokenizer();
        let (tx, rx) = mpsc::channel(4);
        let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(16);
        let completed = Arc::new(AtomicU64::new(0));
        let failed = Arc::new(AtomicU64::new(0));
        let total_comp = Arc::new(AtomicU64::new(0));

        tx.send(EngineEvent::Tokens {
            tokens: vec![0, 1],
            in_think: false,
            logprobs: None,
        })
        .await
        .unwrap();
        drop(tx);

        drive_completion_stream(
            rx,
            sse_tx,
            tok,
            "cmpl-test".to_string(),
            1,
            "test-model".to_string(),
            8,
            64,
            4096,
            false,
            Instant::now(),
            completed.clone(),
            failed.clone(),
            Arc::new(AtomicU64::new(0)),
            total_comp.clone(),
            Vec::new(),
        )
        .await;

        let resp = Sse::new(ReceiverStream::new(sse_rx)).into_response();
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .expect("read sse body");
        let body = String::from_utf8(bytes.to_vec()).expect("utf8 sse body");

        assert!(
            body.contains("\"code\":\"502\""),
            "expected string \"502\" SSE error code, got: {body}"
        );
        assert!(
            body.contains("\"param\":null"),
            "expected null param in SSE error frame, got: {body}"
        );
        assert!(
            !body.contains("[DONE]"),
            "premature drop must not emit [DONE], got: {body}"
        );
        assert_eq!(completed.load(Ordering::Relaxed), 0);
        assert_eq!(failed.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn prepare_multimodal_preserves_tool_calls_and_reasoning_content() {
        let tool_calls = vec![serde_json::json!({
            "id": "call_1",
            "type": "function",
            "function": { "name": "lookup", "arguments": "{\"q\":\"x\"}" }
        })];
        let png_1x1_data_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

        let messages = vec![
            ChatMessage {
                role: "assistant".to_string(),
                content: serde_json::Value::String(String::new()),
                name: None,
                tool_call_id: None,
                reasoning_content: Some("inspecting tool output".to_string()),
                tool_calls: Some(tool_calls.clone()),
            },
            ChatMessage {
                role: "user".to_string(),
                content: serde_json::json!([
                    { "type": "text", "text": "describe image" },
                    { "type": "image_url", "image_url": { "url": png_1x1_data_url } }
                ]),
                name: None,
                tool_call_id: None,
                reasoning_content: None,
                tool_calls: None,
            },
        ];
        let raw_msgs: Vec<serde_json::Value> = messages
            .iter()
            .map(|m| serde_json::to_value(m).expect("serialize message"))
            .collect();

        let shm_dir = std::env::temp_dir().join(format!(
            "zako-worker-mm-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&shm_dir).expect("create temp shm dir");

        let image_cache = ImagePreprocessCache::default();
        let prepared = prepare_multimodal(
            &messages,
            &raw_msgs,
            &shm_dir,
            "req-mm-1",
            false,
            true,
            false,
            &image_cache,
        )
        .expect("prepare_multimodal should succeed");
        assert_eq!(prepared.messages.len(), 2);
        assert_eq!(
            prepared.messages[0].reasoning_content.as_deref(),
            Some("inspecting tool output")
        );
        assert_eq!(prepared.messages[0].tool_calls, Some(tool_calls));
        assert!(prepared.vis_handle.is_some());
        assert_eq!(prepared.timings.cache_hits, 0);
        assert_eq!(prepared.timings.cache_misses, 1);

        // Second call with the same screenshot must hit the SHA-256 preprocess cache.
        let prepared2 = prepare_multimodal(
            &messages,
            &raw_msgs,
            &shm_dir,
            "req-mm-2",
            false,
            true,
            false,
            &image_cache,
        )
        .expect("second prepare_multimodal should hit cache");
        assert_eq!(prepared2.timings.cache_hits, 1);
        assert_eq!(prepared2.timings.cache_misses, 0);
        assert_eq!(prepared.vis_soft_counts, prepared2.vis_soft_counts);

        drop(prepared);
        drop(prepared2);
        let _ = std::fs::remove_dir_all(&shm_dir);
    }

    #[test]
    fn max_body_bytes_defaults_and_validation() {
        assert_eq!(MAX_HTTP_BODY_BYTES, 64 * 1024 * 1024);
        assert_eq!(
            parse_max_body_bytes("67108864", "ZAKO_MAX_BODY_BYTES").unwrap(),
            64 * 1024 * 1024
        );
        assert_eq!(
            parse_max_body_bytes("1048576", "--max-body-bytes").unwrap(),
            MIN_HTTP_BODY_BYTES
        );
        assert_eq!(
            parse_max_body_bytes("536870912", "--max-body-bytes").unwrap(),
            MAX_CONFIGURABLE_HTTP_BODY_BYTES
        );
        assert!(parse_max_body_bytes("0", "ZAKO_MAX_BODY_BYTES").is_err());
        assert!(parse_max_body_bytes("524288", "ZAKO_MAX_BODY_BYTES").is_err());
        assert!(parse_max_body_bytes("1073741824", "ZAKO_MAX_BODY_BYTES").is_err());
        assert!(parse_max_body_bytes("abc", "--max-body-bytes").is_err());
    }

    #[tokio::test]
    async fn router_enforces_configured_max_body_bytes_413() {
        use axum::body::Body;
        use tower::ServiceExt;

        let factory = Arc::new(crate::pool::SubprocessEngineFactory::new(
            Duration::from_secs(5),
        ));
        let pool = ModelPool::new(16.0, None, Vec::new(), factory);
        let state = AppState::new(
            pool,
            None,
            None,
            None,
            std::env::temp_dir(),
        )
        .with_max_body_bytes(64);
        let app = build_router(state);

        let oversized = vec![b'a'; 128];
        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(oversized))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[test]
    fn compute_request_latency_calculates_prefill_and_decode_tok_s_fallback() {
        let m = compute_request_latency(Some(120.34), 1120.34, 240, 51, None);
        assert_eq!(m.ttft_ms, Some(120.3));
        assert_eq!(m.total_ms, 1120.3);
        // 240 uncached prompt tokens over 0.12034s = 1994.3 tok/s
        assert_eq!(m.prefill_tok_s, Some(1994.3));
        // 50 tokens over 1.000s = 50.0 tok/s
        assert_eq!(m.decode_tok_s, Some(50.0));
    }

    #[test]
    fn compute_request_latency_prefers_engine_tps_and_respects_cached_tokens() {
        let stats = DoneStats {
            completion_tokens: 51,
            cached_tokens: 200,
            prefill_tps: 1234.56,
            decode_tps: 98.76,
            avg_accept: 3.456,
            vram_mib: 0.0,
            prefix_hit_ns: 0,
            think_loop_cuts: 0,
        };
        let m = compute_request_latency(Some(500.0), 2500.0, 240, 51, Some(stats));
        assert_eq!(m.prefill_tok_s, Some(1234.6));
        assert_eq!(m.decode_tok_s, Some(98.8));

        // When engine reports 0.0 prefill_tps, fallback subtracts cached_tokens.
        let stats_cached = DoneStats {
            completion_tokens: 51,
            cached_tokens: 200,
            prefill_tps: 0.0,
            decode_tps: 0.0,
            avg_accept: 1.0,
            vram_mib: 0.0,
            prefix_hit_ns: 0,
            think_loop_cuts: 0,
        };
        let m2 = compute_request_latency(Some(100.0), 1100.0, 240, 51, Some(stats_cached));
        // (240 - 200) / 0.100s = 400.0 tok/s
        assert_eq!(m2.prefill_tok_s, Some(400.0));
        assert_eq!(m2.decode_tok_s, Some(50.0));
    }

    #[test]
    fn compute_request_latency_omits_decode_tok_s_for_single_or_zero_tokens() {
        let single = compute_request_latency(Some(50.0), 100.0, 100, 1, None);
        assert_eq!(single.ttft_ms, Some(50.0));
        assert_eq!(single.total_ms, 100.0);
        assert_eq!(single.prefill_tok_s, Some(2000.0));
        assert_eq!(single.decode_tok_s, None);

        let zero = compute_request_latency(None, 25.46, 0, 0, None);
        assert_eq!(zero.ttft_ms, None);
        assert_eq!(zero.total_ms, 25.5);
        assert_eq!(zero.prefill_tok_s, None);
        assert_eq!(zero.decode_tok_s, None);
    }

    #[test]
    fn compute_request_latency_handles_degenerate_and_non_finite_timings() {
        // total_ms <= ttft_ms must not divide by zero or yield negative tok/s
        let zero_span = compute_request_latency(Some(100.0), 100.0, 0, 10, None);
        assert_eq!(zero_span.prefill_tok_s, None);
        assert_eq!(zero_span.decode_tok_s, None);

        let inverted = compute_request_latency(Some(150.0), 100.0, 0, 10, None);
        assert_eq!(inverted.decode_tok_s, None);

        // Non-finite or negative values are sanitized
        let nan_case = compute_request_latency(Some(f64::NAN), f64::INFINITY, 10, 10, None);
        assert_eq!(nan_case.ttft_ms, None);
        assert_eq!(nan_case.total_ms, 0.0);
        assert_eq!(nan_case.prefill_tok_s, None);
        assert_eq!(nan_case.decode_tok_s, None);

        let neg_case = compute_request_latency(Some(-5.0), -1.0, 10, 10, None);
        assert_eq!(neg_case.ttft_ms, None);
        assert_eq!(neg_case.total_ms, 0.0);
        assert_eq!(neg_case.prefill_tok_s, None);
        assert_eq!(neg_case.decode_tok_s, None);
    }

    #[test]
    fn format_request_log_line_formats_present_and_missing_fields() {
        let line = format_request_log_line(
            "/v1/chat/completions",
            "qwen4-35b-a3b",
            true,
            200,
            1000,
            800,
            120,
            RequestLatencyMetrics {
                ttft_ms: Some(150.5),
                total_ms: 1350.5,
                prefill_tok_s: Some(1328.9),
                decode_tok_s: Some(99.2),
            },
            Some(3.45),
            "stop",
        );
        assert_eq!(
            line,
            "[zako-worker] req endpoint=/v1/chat/completions model=qwen4-35b-a3b stream=true status=200 prompt=1000 cached=800 comp=120 ttft_ms=150.5 total_ms=1350.5 prefill_tok_s=1328.9 decode_tok_s=99.2 spec_accept=3.45 finish=stop"
        );

        let err_line = format_request_log_line(
            "/v1/chat/completions",
            "qwen4-35b-a3b",
            false,
            500,
            0,
            0,
            0,
            RequestLatencyMetrics {
                ttft_ms: None,
                total_ms: 12.3,
                prefill_tok_s: None,
                decode_tok_s: None,
            },
            None,
            "error",
        );
        assert_eq!(
            err_line,
            "[zako-worker] req endpoint=/v1/chat/completions model=qwen4-35b-a3b stream=false status=500 prompt=0 cached=0 comp=0 ttft_ms=- total_ms=12.3 prefill_tok_s=- decode_tok_s=- spec_accept=- finish=error"
        );
    }

    #[test]
    fn format_response_format_hint_includes_json_schema_types() {
        assert!(format_response_format_hint(None).is_none());
        let obj_hint = format_response_format_hint(Some(&serde_json::json!({"type": "json_object"})))
            .expect("json_object should emit fence-free JSON hint");
        assert!(obj_hint.contains("valid JSON object"));
        assert!(obj_hint.contains("Do not include markdown fences"));
        let rf = serde_json::json!({
            "type": "json_schema",
            "json_schema": {
                "name": "sentiment_result",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string", "enum": ["positive", "negative"]},
                        "confidence": {"type": "number"}
                    },
                    "required": ["label", "confidence"]
                }
            }
        });
        let hint = format_response_format_hint(Some(&rf)).expect("schema hint");
        assert!(hint.contains("\"confidence\""));
        assert!(hint.contains("\"number\""));
        assert!(hint.contains("unquoted JSON numbers"));
    }

    #[test]
    fn stop_string_truncation_and_stream_holdback_enforce_multi_token_stops() {
        let stops = extract_stop_strings(Some(&serde_json::json!(["STOP_NOW", "###", ""])));
        assert_eq!(stops, vec!["STOP_NOW".to_string(), "###".to_string()]);

        let (cut, matched) = truncate_at_stop_strings("ALPHA BETA STOP_NOW GAMMA DELTA", &stops);
        assert!(matched);
        assert_eq!(cut, "ALPHA BETA ");

        let (no_cut, matched2) = truncate_at_stop_strings("ALPHA BETA", &stops);
        assert!(!matched2);
        assert_eq!(no_cut, "ALPHA BETA");

        // Streaming split across chunk boundaries + multibyte UTF-8
        let mut f = StopStreamFilter::new(vec!["STOP_NOW".to_string()]);
        let mut out = String::new();
        let mut hit = false;
        for chunk in ["សួស្តី ", "ALPHA ", "STOP", "_NOW", " GAMMA"] {
            let (piece, m) = f.push(chunk);
            out.push_str(&piece);
            if m {
                hit = true;
                break;
            }
        }
        assert!(hit);
        assert_eq!(out, "សួស្តី ALPHA ");
        assert_eq!(f.finish(), "");

        // Streaming without match flushes holdback on finish()
        let mut f2 = StopStreamFilter::new(vec!["STOP_NOW".to_string()]);
        let mut out2 = String::new();
        for chunk in ["hello ", "wor", "ld!"] {
            let (piece, m) = f2.push(chunk);
            assert!(!m);
            out2.push_str(&piece);
        }
        out2.push_str(&f2.finish());
        assert_eq!(out2, "hello world!");
    }

    #[test]
    fn parse_response_format_maps_json_modes_and_schema_keys() {
        assert_eq!(parse_response_format(None), (0, String::new()));
        assert_eq!(
            parse_response_format(Some(&serde_json::json!({"type": "text"}))),
            (0, String::new())
        );
        assert_eq!(
            parse_response_format(Some(&serde_json::json!({"type": "json_object"}))),
            (1, String::new())
        );
        assert_eq!(
            parse_response_format(Some(&serde_json::json!({"type": "json_value"}))),
            (2, String::new())
        );
        assert_eq!(
            parse_response_format(Some(&serde_json::json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "score": {"type": "number"},
                            "answer": {"type": "string"}
                        }
                    }
                }
            }))),
            (1, "answer,score".to_string())
        );
    }
}

#[cfg(test)]
mod finish_reason_tests {
    use super::{compute_finish_reason, resolve_request_grammar, resolve_tool_choice, sse_error_payload};
    use crate::domain::{CompletionChunk, CompletionRequest, UsageStats, WorkerError};

    #[test]
    fn finish_reason_reports_length_on_max_seq_truncation() {
        // Exact truncation case: prompt=18270 + comp=9106 == max_seq=27376 (< max_tokens=32768)
        assert_eq!(compute_finish_reason(false, 18_270, 9_106, 32_768, 27_376), "length");
        assert_eq!(compute_finish_reason(false, 17_769, 9_607, 32_768, 27_376), "length");
        // Explicit max_tokens hit
        assert_eq!(compute_finish_reason(false, 1_000, 4_096, 4_096, 131_072), "length");
        // Normal EOS before both limits
        assert_eq!(compute_finish_reason(false, 1_000, 500, 32_768, 27_376), "stop");
        // Tool calls take precedence
        assert_eq!(compute_finish_reason(true, 18_270, 9_106, 32_768, 27_376), "tool_calls");
    }

    #[test]
    fn resolve_tool_choice_rejects_malformed_inputs_with_bad_request() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": { "name": "get_weather" }
        })];

        for bad in [
            serde_json::json!({}),
            serde_json::json!({"type": "function"}),
            serde_json::json!({"type": "function", "function": {}}),
            serde_json::json!({"type": "function", "function": {"name": "   "}}),
            serde_json::json!({"type": "other", "function": {"name": "get_weather"}}),
            serde_json::json!(42),
            serde_json::json!(true),
            serde_json::json!(["auto"]),
            serde_json::json!("unknown_mode"),
        ] {
            let err = resolve_tool_choice(Some(&bad), Some(&tools))
                .expect_err(&format!("expected 400 for {bad}"));
            assert!(
                matches!(err, WorkerError::BadRequest(_)),
                "expected BadRequest for {bad}, got {err:?}"
            );
            assert_eq!(err.http_status(), 400);
        }

        let (filtered, hint, forced_names) = resolve_tool_choice(
            Some(&serde_json::json!({"type": "function", "function": {"name": "get_weather"}})),
            Some(&tools),
        )
        .expect("valid named tool_choice");
        assert_eq!(filtered.unwrap().len(), 1);
        assert!(hint.unwrap().contains("get_weather"));
        assert_eq!(forced_names, Some(vec!["get_weather".to_string()]));

        let (_, _, req_names) = resolve_tool_choice(
            Some(&serde_json::json!("required")),
            Some(&tools),
        )
        .expect("required tool_choice");
        assert_eq!(req_names, Some(vec!["get_weather".to_string()]));
    }

    #[test]
    fn resolve_request_grammar_enforces_tool_choice_on_grammar_engines() {
        let forced = vec!["get_weather".to_string(), "get_time".to_string()];
        let (mode, keys) = resolve_request_grammar(
            true,
            false,
            Some(&serde_json::json!({"type": "json_object"})),
            Some(&forced),
            None,
        );
        assert_eq!(mode, zako_ipc::GRAMMAR_MODE_TOOL_CALL_GEMMA4);
        assert_eq!(keys, "get_weather,get_time");

        let typed_tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"}
                    }
                }
            }
        })];
        let (mode_typed, keys_typed) =
            resolve_request_grammar(true, false, None, Some(&forced[..1]), Some(&typed_tools));
        assert_eq!(mode_typed, zako_ipc::GRAMMAR_MODE_TOOL_CALL_GEMMA4);
        assert_eq!(keys_typed, "get_weather|city=s");

        let (mode_q, keys_q) = resolve_request_grammar(false, true, None, Some(&forced[..1]), None);
        assert_eq!(mode_q, zako_ipc::GRAMMAR_MODE_TOOL_CALL_QWEN);
        assert_eq!(keys_q, "get_weather");

        let (mode_fb, keys_fb) = resolve_request_grammar(false, false, None, Some(&forced), None);
        assert_eq!(mode_fb, zako_ipc::GRAMMAR_MODE_NONE);
        assert!(keys_fb.is_empty());

        let (mode_core_rf, keys_core_rf) = resolve_request_grammar(
            false,
            false,
            Some(&serde_json::json!({"type": "json_object"})),
            None,
            None,
        );
        assert_eq!(mode_core_rf, zako_ipc::GRAMMAR_MODE_NONE);
        assert!(keys_core_rf.is_empty());

        let (mode_g4_rf, _) = resolve_request_grammar(
            true,
            false,
            Some(&serde_json::json!({"type": "json_object"})),
            None,
            None,
        );
        assert_eq!(mode_g4_rf, zako_ipc::GRAMMAR_MODE_JSON_OBJECT);
    }

    #[test]
    fn sse_error_payload_uses_string_code_and_null_param() {
        let p502 = sse_error_payload("premature eof", "server_error", 502);
        assert_eq!(p502["error"]["message"], "premature eof");
        assert_eq!(p502["error"]["type"], "server_error");
        assert_eq!(p502["error"]["code"], "502");
        assert!(p502["error"]["code"].is_string());
        assert!(p502["error"]["param"].is_null());

        let p0 = sse_error_payload("internal boom", "server_error", 0);
        assert_eq!(p0["error"]["code"], "500");
        assert!(p0["error"]["param"].is_null());
    }

    #[test]
    fn completion_request_and_chunk_support_stream_options_usage() {
        let req: CompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "qwen4-35b-a3b",
            "prompt": "hi",
            "stream": true,
            "stream_options": { "include_usage": true }
        }))
        .expect("deserialize CompletionRequest with stream_options");
        assert!(req.stream_options.unwrap().include_usage);

        let chunk = CompletionChunk {
            id: "cmpl-1".into(),
            object: "text_completion",
            created: 1,
            model: "qwen4-35b-a3b".into(),
            choices: Vec::new(),
            usage: Some(UsageStats::new(10, 5, 4)),
        };
        let v = serde_json::to_value(&chunk).unwrap();
        assert_eq!(v["usage"]["prompt_tokens"], 10);
        assert_eq!(v["usage"]["completion_tokens"], 5);
        assert_eq!(v["usage"]["total_tokens"], 15);
    }

    #[tokio::test]
    async fn v1_embeddings_and_rerank_routes_work() {
        use axum::body::Body;
        use axum::http::{Request, StatusCode};
        use std::path::PathBuf;
        use std::sync::Arc;
        use tower::ServiceExt;
        use crate::{AppState, ModelPool, SubprocessEngineFactory, build_router};
        let pool = ModelPool::new(16.0, None, vec![], Arc::new(SubprocessEngineFactory::new(std::time::Duration::from_secs(5))));
        let state = AppState::new(pool, None, None, None, PathBuf::from("/tmp"));
        let app = build_router(state);

        let emb_req = Request::builder()
            .method("POST")
            .uri("/v1/embeddings")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"zako-embed","input":["hello zako","prefix kv cache"],"dimensions":128}"#,
            ))
            .unwrap();
        let emb_resp = app.clone().oneshot(emb_req).await.unwrap();
        assert_eq!(emb_resp.status(), StatusCode::OK);
        let emb_bytes = axum::body::to_bytes(emb_resp.into_body(), 1024 * 1024).await.unwrap();
        let emb_json: serde_json::Value = serde_json::from_slice(&emb_bytes).unwrap();
        assert_eq!(emb_json["object"], "list");
        assert_eq!(emb_json["data"].as_array().unwrap().len(), 2);
        assert_eq!(emb_json["data"][0]["embedding"].as_array().unwrap().len(), 128);

        let rerank_req = Request::builder()
            .method("POST")
            .uri("/v1/rerank")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"query":"prefix kv cache","documents":["banana bread","zako prefix kv cache engine","sunny weather"],"top_n":2}"#,
            ))
            .unwrap();
        let rerank_resp = app.clone().oneshot(rerank_req).await.unwrap();
        assert_eq!(rerank_resp.status(), StatusCode::OK);
        let rerank_bytes = axum::body::to_bytes(rerank_resp.into_body(), 1024 * 1024).await.unwrap();
        let rerank_json: serde_json::Value = serde_json::from_slice(&rerank_bytes).unwrap();
        assert_eq!(rerank_json["results"].as_array().unwrap().len(), 2);
        assert_eq!(rerank_json["results"][0]["index"], 1);
    }

    #[test]
    fn resolve_sampling_uses_entry_default_max_tokens_when_omitted() {
        let entry: crate::domain::config::ModelPoolEntry = serde_json::from_value(serde_json::json!({
            "model_id": "gemma-4-26b-a4b-it",
            "model_dir": "/tmp/gemma4",
            "max_seq": 65536
        }))
        .unwrap();
        let req: super::ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "gemma-4-26b-a4b-it",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let sp = super::resolve_sampling(&entry, &req);
        assert_eq!(sp.max_new, 32768);

        let req_explicit: super::ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "gemma-4-26b-a4b-it",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2048
        }))
        .unwrap();
        assert_eq!(super::resolve_sampling(&entry, &req_explicit).max_new, 2048);
    }

    #[test]
    fn test_prepare_completion_prompt_gemma4() {
        assert_eq!(
            crate::http::prepare_completion_prompt(true, "The capital of Cambodia is").as_ref(),
            "<bos><|turn>model\n<|thought>\n<thought|>The capital of Cambodia is"
        );
        // Preserve explicit Gemma 4 framing or non-Gemma4 models verbatim
        assert_eq!(
            crate::http::prepare_completion_prompt(true, "<bos>raw").as_ref(),
            "<bos>raw"
        );
        assert_eq!(
            crate::http::prepare_completion_prompt(true, "<|turn>user\nhi<turn|>").as_ref(),
            "<|turn>user\nhi<turn|>"
        );
        assert_eq!(
            crate::http::prepare_completion_prompt(false, "The capital of Cambodia is").as_ref(),
            "The capital of Cambodia is"
        );
    }

    #[test]
    fn test_visible_logprobs_tracker_reasoning_buffered_and_bundled_tags() {
        let mk = |t: &str, lp: f32| crate::http::TokenLogprobItem {
            token: t.to_string(),
            logprob: lp,
            bytes: t.as_bytes().to_vec(),
            top_logprobs: vec![],
        };

        let mut parser = crate::parser::ReasoningToolParser::new(true, false);
        let mut tracker = crate::http::VisibleLogprobsTracker::default();
        let seq = [
            ("hidden ", -0.1),
            ("thought", -0.2),
            ("</think>Hello", -0.3),
            (" ", -0.4),
            ("<", -0.5),
            ("3", -0.6),
        ];
        let mut out = Vec::new();
        for (txt, lp) in seq {
            let sub = parser.push(txt);
            out.extend(tracker.push_group(txt.to_string(), vec![mk(txt, lp)], &sub));
        }
        let tail = parser.finish();
        out.extend(tracker.finish(&tail));

        let toks: Vec<&str> = out.iter().map(|i| i.token.as_str()).collect();
        assert_eq!(toks, vec!["Hello", " ", "<", "3"]);
        assert_eq!(out[0].logprob, -0.3);
        assert_eq!(out[2].logprob, -0.5);
        assert_eq!(out[3].logprob, -0.6);
    }
}
