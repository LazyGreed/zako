use std::collections::HashMap;
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::extract::{Multipart, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use tokio::sync::{mpsc, RwLock};
use tokio_stream::wrappers::ReceiverStream;
use zako_ipc::{AddRequest, DoneStats};
use zako_mm::{
    expand_audio_tokens, expand_image_tokens, extract_multimodal_from_messages_with_native_audio,
    has_multimodal_blocks, preprocess_gemma4_audio, preprocess_gemma4_image_with,
    validate_wav_bytes, write_audio_shm_with, write_vision_shm_with, AudioShmHandle, SttBackend,
    VisionShmHandle, GEMMA4_AUDIO_FRAME_DIM, GEMMA4_PATCH_DIM, GEMMA4_PATCH_SIZE,
    GEMMA4_POOLING_KERNEL, ZKVI_FLAG_BF16,
};

use crate::domain::{
    verify_worker_secret, AudioTranscriptionResponse, ChatChoice, ChatChunkChoice,
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatDelta, ChatMessage,
    CompletionChoice, CompletionRequest, CompletionResponse, CompletionTimings, HealthResponse,
    ModelPoolEntry, ModelsListResponse, UsageStats, WorkerError, WorkerResult, ZakoMetrics,
    WORKER_SECRET_HEADER,
};
use crate::engine::EngineEvent;
use crate::parser::ReasoningToolParser;
use crate::pool::ModelPool;
use crate::telemetry::{process_rss_mib, TelemetryCollector};
use crate::tokenizer::{
    apply_chat_template_with_options, normalize_reasoning_effort, TokenizerWrapper,
};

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
    pub total_prompt_tokens: Arc<AtomicU64>,
    pub total_completion_tokens: Arc<AtomicU64>,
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
            total_prompt_tokens: Arc::new(AtomicU64::new(0)),
            total_completion_tokens: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn with_telemetry(mut self, telemetry: TelemetryCollector) -> Self {
        self.telemetry = telemetry;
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

pub fn build_router(state: AppState) -> Router {
    let v1 = Router::new()
        .route("/internal/models/{action}", post(control_model))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/audio/transcriptions", post(audio_transcriptions))
        .route_layer(middleware::from_fn_with_state(state.clone(), auth_middleware));

    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .merge(v1)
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
                        "image_url" | "image" => needs_vision = true,
                        "input_audio" => needs_audio = true,
                        _ => {}
                    }
                }
            }
        }
    }
    (needs_vision, needs_audio)
}

struct PreparedMultimodal {
    messages: Vec<ChatMessage>,
    vis_handle: Option<VisionShmHandle>,
    vis_soft_counts: Vec<u32>,
    aud_handle: Option<AudioShmHandle>,
    aud_token_counts: Vec<u32>,
}

fn prepare_multimodal(
    messages: &[ChatMessage],
    raw_msgs: &[serde_json::Value],
    shm_dir: &PathBuf,
    req_id: &str,
    native_audio: bool,
) -> WorkerResult<PreparedMultimodal> {
    if !has_multimodal_blocks(raw_msgs) {
        return Ok(PreparedMultimodal {
            messages: messages.to_vec(),
            vis_handle: None,
            vis_soft_counts: Vec::new(),
            aud_handle: None,
            aud_token_counts: Vec::new(),
        });
    }

    let extracted = extract_multimodal_from_messages_with_native_audio(
        raw_msgs,
        Some(false),
        native_audio,
        None,
        None,
    )?;

    let cleaned_messages: Vec<ChatMessage> = extracted
        .messages
        .into_iter()
        .map(|v| {
            let role = v
                .get("role")
                .and_then(|r| r.as_str())
                .unwrap_or("user")
                .to_string();
            let content = v
                .get("content")
                .cloned()
                .unwrap_or(serde_json::Value::String(String::new()));
            ChatMessage {
                role,
                content,
                reasoning_content: None,
                tool_calls: None,
            }
        })
        .collect();

    let (vis_handle, vis_soft_counts) = if !extracted.images.is_empty() {
        let mut processed = Vec::with_capacity(extracted.images.len());
        // Use 560 soft tokens (2x pixel area vs 280 default, within Gemma 4's 1120 native cap)
        // for sharper OCR on dense scripts (e.g. Khmer stacked subscripts) while keeping encode <20ms.
        for img in &extracted.images {
            processed.push(preprocess_gemma4_image_with(
                &img.data,
                GEMMA4_PATCH_SIZE,
                GEMMA4_POOLING_KERNEL,
                560,
            )?);
        }
        let handle = write_vision_shm_with(
            &processed,
            Some(req_id),
            shm_dir,
            GEMMA4_PATCH_DIM as u32,
            ZKVI_FLAG_BF16,
        )?;
        let counts = handle.soft_token_counts.clone();
        (Some(handle), counts)
    } else {
        (None, Vec::new())
    };

    let (aud_handle, aud_token_counts) = if native_audio && !extracted.audio_clips.is_empty() {
        let mut processed = Vec::with_capacity(extracted.audio_clips.len());
        for clip in &extracted.audio_clips {
            processed.push(preprocess_gemma4_audio(&clip.data)?);
        }
        let handle = write_audio_shm_with(
            &processed,
            Some(req_id),
            shm_dir,
            GEMMA4_AUDIO_FRAME_DIM as u32,
        )?;
        let counts = handle.token_counts.clone();
        (Some(handle), counts)
    } else {
        (None, Vec::new())
    };

    Ok(PreparedMultimodal {
        messages: cleaned_messages,
        vis_handle,
        vis_soft_counts,
        aud_handle,
        aud_token_counts,
    })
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
    let (def_temp, def_top_p, def_top_k, def_min_p, def_rep) = match entry.effective_sampling_preset()
    {
        "gemma4" => (1.0f32, 0.95f32, 64u32, 0.0f32, 1.08f32),
        "qwen4" => (0.6f32, 0.95f32, 20u32, 0.0f32, 1.0f32),
        _ => (0.7f32, 0.95f32, 0u32, 0.0f32, 1.0f32),
    };
    let temperature = req.temperature.unwrap_or(def_temp);
    let max_new = req
        .max_completion_tokens
        .or(req.max_tokens)
        .or(entry.max_tokens)
        .unwrap_or(4096)
        .max(1);
    ResolvedSampling {
        max_new,
        temperature,
        think_temperature: req.think_temperature.unwrap_or(temperature),
        top_p: req.top_p.unwrap_or(def_top_p),
        min_p: req.min_p.unwrap_or(def_min_p),
        top_k: req.top_k.unwrap_or(def_top_k),
        presence_penalty: req.presence_penalty.unwrap_or(0.0),
        frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
        repetition_penalty: req.repetition_penalty.unwrap_or(def_rep),
    }
}

/// Resolve effective `think_budget` token cap for Gemma 4 5-tier reasoning effort and
/// apply answer-headroom clamping when thinking is enabled and `max_tokens > 256`.
pub fn resolve_think_budget(
    is_gemma4: bool,
    thinking_enabled: bool,
    effort: Option<&str>,
    explicit_budget: Option<u32>,
    max_tokens: u32,
) -> u32 {
    if !thinking_enabled {
        return 0;
    }
    let base = match explicit_budget {
        Some(v) => v,
        None if is_gemma4 => match normalize_reasoning_effort(effort) {
            Some("off") => 0,
            Some("low") => 512,
            Some("medium") => 1024,
            Some("high") | None => 2048,
            Some("xhigh") => 0, // unlimited before headroom clamp
            Some(_) => 2048,
        },
        None => 0,
    };
    if max_tokens > 256 {
        let headroom = (max_tokens / 5).max(256);
        let max_think = max_tokens.saturating_sub(headroom);
        if base == 0 {
            max_think
        } else {
            base.min(max_think)
        }
    } else {
        base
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

async fn chat_completions(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    match handle_chat_completions(state, req).await {
        Ok(resp) => resp,
        Err(e) => error_response(e),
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
}

impl InferenceLease {
    fn new(pool: &ModelPool, id: &str) -> Self {
        Self { pool: pool.clone(), model: Some(id.to_owned()) }
    }

    async fn release(mut self) {
        // Stay armed while waiting for the pool mutex. Once acquired, release never yields.
        if let Some(id) = &self.model {
            self.pool.release(id).await;
            self.model = None;
        }
    }
}

impl Drop for InferenceLease {
    fn drop(&mut self) {
        if let Some(id) = self.model.take() {
            let pool = self.pool.clone();
            tokio::spawn(async move { pool.release(&id).await });
        }
    }
}

async fn handle_chat_completions(
    state: AppState,
    req: ChatCompletionRequest,
) -> WorkerResult<Response> {
    let request_started = Instant::now();
    let raw_msgs: Vec<serde_json::Value> = req
        .messages
        .iter()
        .map(|m| serde_json::json!({ "role": m.role, "content": m.content }))
        .collect();
    let (needs_vision, needs_audio) = detect_multimodal_needs(&raw_msgs);

    let (entry, handle) = state
        .pool
        .acquire(&req.model, needs_vision, needs_audio)
        .await?;
    let canonical = entry.model_id.clone();
    let lease = InferenceLease::new(&state.pool, &canonical);

    let tok = match state.get_tokenizer(&canonical).await {
        Ok(t) => t,
        Err(e) => {
            lease.release().await;
            state.failed_requests.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
    };

    let req_id_str = state.next_id("chatcmpl");
    let mm = match prepare_multimodal(
        &req.messages,
        &raw_msgs,
        &state.shm_dir,
        &req_id_str,
        entry.supports_audio(),
    ) {
        Ok(m) => m,
        Err(e) => {
            lease.release().await;
            state.failed_requests.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
    };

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

    let (prompt_text, starts_in_think) = apply_chat_template_with_options(
        &canonical,
        &mm.messages,
        req.tools.as_deref(),
        eff_reasoning_effort,
        eff_enable_thinking,
        true,
    );

    let mut prompt_ids = match tok.encode(&prompt_text, false) {
        Ok(ids) => ids,
        Err(e) => {
            lease.release().await;
            state.failed_requests.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
    };
    if !mm.vis_soft_counts.is_empty() {
        prompt_ids = match expand_image_tokens(&prompt_ids, &mm.vis_soft_counts) {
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
    state
        .total_prompt_tokens
        .fetch_add(prompt_tokens as u64, Ordering::Relaxed);

    let vis_shm_name = match (mm.vis_handle.as_ref(), mm.aud_handle.as_ref()) {
        (Some(v), Some(a)) => format!("{}|{}", v.shm_name, a.shm_name),
        (Some(v), None) => v.shm_name.clone(),
        (None, Some(a)) => a.shm_name.clone(),
        (None, None) => String::new(),
    };

    let sampling = resolve_sampling(&entry, &req);
    let stop_ids = resolve_stop_ids(&tok, req.stop.as_ref());
    let has_tools = req.tools.as_ref().is_some_and(|t| !t.is_empty());
    let thinking_enabled = match eff_enable_thinking {
        Some(flag) => flag,
        None => eff_reasoning_effort != Some("off"),
    };
    let explicit_think_budget = req.thinking_token_budget.or(req.think_budget);
    let think_budget = resolve_think_budget(
        entry.is_gemma4(),
        thinking_enabled,
        eff_reasoning_effort,
        explicit_think_budget,
        sampling.max_new,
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
        grammar_mode: 0,
        mode_id: 0,
        stop_ids,
        prompt_ids,
        vis_shm: vis_shm_name,
        schema_keys: String::new(),
    };

    let extra_flags = if starts_in_think {
        zako_ipc::FLAG_IN_THINK
    } else {
        0
    };
    let (_, mut rx) = match handle.generate_stream_with_flags(add_req, extra_flags).await {
        Ok(r) => r,
        Err(e) => {
            lease.release().await;
            state.failed_requests.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
    };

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

        tokio::spawn(async move {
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
                    drop(rx);
                    lease.release().await;
                    return;
                }
            }

            let mut parser = ReasoningToolParser::new(starts_in_think, has_tools);
            let mut pending_toks: Vec<u32> = Vec::new();
            let mut comp_count = 0u32;
            let mut failed = false;
            let mut aborted = false;
            let mut saw_tool_calls = false;
            let mut first_token_ms: Option<f64> = None;
            let mut last_metrics_write: Option<Instant> = None;

            loop {
                tokio::select! {
                    biased;
                    _ = sse_tx.closed() => {
                        aborted = true;
                        drop(rx);
                        break;
                    }
                    maybe_ev = rx.recv() => {
                        let Some(ev) = maybe_ev else {
                            break;
                        };
                        match ev {
                            EngineEvent::Tokens { tokens, .. } => {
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
                                                drop(rx);
                                                break;
                                            }
                                        }
                                        last_metrics_write = Some(now);
                                    }
                                }
                                pending_toks.extend_from_slice(&tokens);
                                let decoded = tok.decode(&pending_toks, false).unwrap_or_default();
                                if decoded.ends_with('\u{FFFD}') && pending_toks.len() < 4 {
                                    continue;
                                }
                                pending_toks.clear();
                                let delta = parser.push(&decoded);
                                if delta.is_empty() {
                                    continue;
                                }
                                if !delta.tool_calls.is_empty() {
                                    saw_tool_calls = true;
                                }
                                let chunk = ChatCompletionChunk {
                                    id: req_id_cl.clone(),
                                    object: "chat.completion.chunk",
                                    created,
                                    model: canonical_cl.clone(),
                                    choices: vec![ChatChunkChoice {
                                        index: 0,
                                        delta: ChatDelta {
                                            role: None,
                                            content: if delta.content.is_empty() { None } else { Some(delta.content) },
                                            reasoning_content: if delta.reasoning.is_empty() { None } else { Some(delta.reasoning) },
                                            tool_calls: if delta.tool_calls.is_empty() { None } else { Some(delta.tool_calls) },
                                        },
                                        finish_reason: None,
                                    }],
                                    usage: None,
                                    zako_metrics: None,
                                };
                                if let Ok(j) = serde_json::to_string(&chunk) {
                                    if sse_tx.send(Ok(Event::default().data(j))).await.is_err() {
                                        aborted = true;
                                        drop(rx);
                                        break;
                                    }
                                }
                            }
                            EngineEvent::Done(stats) => {
                                comp_count = stats.completion_tokens.max(comp_count);
                                if !pending_toks.is_empty() {
                                    let decoded = tok.decode(&pending_toks, false).unwrap_or_default();
                                    pending_toks.clear();
                                    let delta = parser.push(&decoded);
                                    if !delta.is_empty() {
                                        if !delta.tool_calls.is_empty() {
                                            saw_tool_calls = true;
                                        }
                                        let chunk = ChatCompletionChunk {
                                            id: req_id_cl.clone(),
                                            object: "chat.completion.chunk",
                                            created,
                                            model: canonical_cl.clone(),
                                            choices: vec![ChatChunkChoice {
                                                index: 0,
                                                delta: ChatDelta {
                                                    role: None,
                                                    content: if delta.content.is_empty() { None } else { Some(delta.content) },
                                                    reasoning_content: if delta.reasoning.is_empty() { None } else { Some(delta.reasoning) },
                                                    tool_calls: if delta.tool_calls.is_empty() { None } else { Some(delta.tool_calls) },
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
                                }
                                let tail = parser.finish();
                                if !tail.is_empty() {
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
                                            delta: ChatDelta {
                                                role: None,
                                                content: if tail.content.is_empty() { None } else { Some(tail.content) },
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
                                let finish_reason = if saw_tool_calls {
                                    "tool_calls"
                                } else if max_output_tokens > 0 && comp_count >= max_output_tokens {
                                    "length"
                                } else {
                                    "stop"
                                };
                                let stop = ChatCompletionChunk {
                                    id: req_id_cl.clone(),
                                    object: "chat.completion.chunk",
                                    created,
                                    model: canonical_cl.clone(),
                                    choices: vec![ChatChunkChoice {
                                        index: 0,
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
                                let err_payload = serde_json::json!({
                                    "error": {
                                        "message": message,
                                        "type": "server_error",
                                        "code": code,
                                    }
                                });
                                if let Ok(j) = serde_json::to_string(&err_payload) {
                                    let _ = sse_tx.send(Ok(Event::default().data(j))).await;
                                }
                                failed = true;
                                break;
                            }
                        }
                    }
                }
            }

            if !aborted && !failed {
                let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
            }
            state_cl
                .total_completion_tokens
                .fetch_add(comp_count as u64, Ordering::Relaxed);
            if failed {
                state_cl.failed_requests.fetch_add(1, Ordering::Relaxed);
            } else {
                state_cl.completed_requests.fetch_add(1, Ordering::Relaxed);
            }
            lease.release().await;
        });

        let stream = ReceiverStream::new(sse_rx);
        return Ok(Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response());
    }

    let _vis_guard = mm.vis_handle;
    let _aud_guard = mm.aud_handle;
    let mut all_tokens = Vec::new();
    let mut done_stats: Option<DoneStats> = None;
    let mut first_token_ms: Option<f64> = None;
    let mut done_comp = 0u32;

    while let Some(ev) = rx.recv().await {
        match ev {
            EngineEvent::Tokens { tokens, .. } => {
                if !tokens.is_empty() && first_token_ms.is_none() {
                    first_token_ms = Some(request_started.elapsed().as_secs_f64() * 1000.0);
                }
                all_tokens.extend(tokens);
            }
            EngineEvent::Done(stats) => {
                done_comp = stats.completion_tokens;
                done_stats = Some(stats);
                break;
            }
            EngineEvent::Error { code, message } => {
                lease.release().await;
                state.failed_requests.fetch_add(1, Ordering::Relaxed);
                return Err(WorkerError::Engine { code, message });
            }
        }
    }

    let raw_text = tok.decode(&all_tokens, false).unwrap_or_default();
    let mut parser = ReasoningToolParser::new(starts_in_think, has_tools);
    let mut parsed = parser.push(&raw_text);
    let tail = parser.finish();
    parsed.reasoning.push_str(&tail.reasoning);
    parsed.content.push_str(&tail.content);
    parsed.tool_calls.extend(tail.tool_calls);

    let completion_tokens = done_comp.max(all_tokens.len() as u32);
    let finish_reason = if !parsed.tool_calls.is_empty() {
        "tool_calls".to_string()
    } else if max_output_tokens > 0 && completion_tokens >= max_output_tokens {
        "length".to_string()
    } else {
        "stop".to_string()
    };

    let elapsed_ms = request_started.elapsed().as_secs_f64() * 1000.0;
    let cached_tokens = done_stats.map(|s| s.cached_tokens).unwrap_or(0);
    let engine_done = done_stats.is_some();

    state
        .total_completion_tokens
        .fetch_add(completion_tokens as u64, Ordering::Relaxed);
    state.completed_requests.fetch_add(1, Ordering::Relaxed);
    lease.release().await;

    let resp = ChatCompletionResponse {
        id: req_id_str,
        object: "chat.completion",
        created,
        model: canonical,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessage {
                role: "assistant".to_string(),
                content: serde_json::Value::String(parsed.content),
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
    match handle_completions(state, req).await {
        Ok(resp) => resp,
        Err(e) => error_response(e),
    }
}

async fn handle_completions(state: AppState, req: CompletionRequest) -> WorkerResult<Response> {
    let (entry, handle) = state.pool.acquire(&req.model, false, false).await?;
    let canonical = entry.model_id.clone();
    let lease = InferenceLease::new(&state.pool, &canonical);

    let tok = match state.get_tokenizer(&canonical).await {
        Ok(t) => t,
        Err(e) => {
            lease.release().await;
            state.failed_requests.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
    };

    let prompt_ids = match tok.encode(&req.prompt, false) {
        Ok(ids) => ids,
        Err(e) => {
            lease.release().await;
            state.failed_requests.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
    };
    let prompt_tokens = prompt_ids.len() as u32;
    state
        .total_prompt_tokens
        .fetch_add(prompt_tokens as u64, Ordering::Relaxed);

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
        grammar_mode: 0,
        mode_id: 0,
        stop_ids: Vec::new(),
        prompt_ids,
        vis_shm: String::new(),
        schema_keys: String::new(),
    };

    let (_, mut rx) = match handle.generate_stream(add_req).await {
        Ok(r) => r,
        Err(e) => {
            lease.release().await;
            state.failed_requests.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
    };

    let mut all_tokens = Vec::new();
    let mut cached_tokens = None;
    let mut done_comp = 0u32;

    while let Some(ev) = rx.recv().await {
        match ev {
            EngineEvent::Tokens { tokens, .. } => all_tokens.extend(tokens),
            EngineEvent::Done(stats) => {
                done_comp = stats.completion_tokens;
                cached_tokens = Some(stats.cached_tokens);
                break;
            }
            EngineEvent::Error { code, message } => {
                lease.release().await;
                state.failed_requests.fetch_add(1, Ordering::Relaxed);
                return Err(WorkerError::Engine { code, message });
            }
        }
    }

    let text = tok.decode(&all_tokens, true).unwrap_or_default();
    let completion_tokens = done_comp.max(all_tokens.len() as u32);
    state
        .total_completion_tokens
        .fetch_add(completion_tokens as u64, Ordering::Relaxed);
    state.completed_requests.fetch_add(1, Ordering::Relaxed);
    lease.release().await;

    let resp = CompletionResponse {
        id: state.next_id("cmpl"),
        object: "text_completion",
        created: unix_now(),
        model: canonical,
        choices: vec![CompletionChoice {
            index: 0,
            text,
            finish_reason: "stop".to_string(),
        }],
        usage: UsageStats::new(prompt_tokens, completion_tokens, cached_tokens.unwrap_or(0)),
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
