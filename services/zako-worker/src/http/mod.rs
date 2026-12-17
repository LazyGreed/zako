use std::collections::HashMap;
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{Multipart, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use tokio::sync::{mpsc, RwLock};
use tokio_stream::wrappers::ReceiverStream;
use zako_ipc::AddRequest;
use zako_mm::{
    expand_image_tokens, extract_multimodal_from_messages, has_multimodal_blocks,
    preprocess_gemma4_image, validate_wav_bytes, write_vision_shm_with, SttBackend, VisionShmHandle,
    GEMMA4_PATCH_DIM, ZKVI_FLAG_BF16,
};

use crate::domain::{
    verify_worker_secret, AudioTranscriptionResponse, ChatChoice, ChatChunkChoice,
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatDelta, ChatMessage,
    CompletionChoice, CompletionRequest, CompletionResponse, HealthResponse, ModelsListResponse,
    UsageStats, WorkerError, WorkerResult, WORKER_SECRET_HEADER,
};
use crate::engine::EngineEvent;
use crate::pool::ModelPool;
use crate::tokenizer::{apply_chat_template, TokenizerWrapper};

#[derive(Clone)]
pub struct AppState {
    pub pool: ModelPool,
    pub worker_secret: Option<String>,
    pub stt: Arc<SttBackend>,
    pub shm_dir: PathBuf,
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
            tokenizers: Arc::new(RwLock::new(HashMap::new())),
            req_counter: Arc::new(AtomicU64::new(1)),
            completed_requests: Arc::new(AtomicU64::new(0)),
            failed_requests: Arc::new(AtomicU64::new(0)),
            total_prompt_tokens: Arc::new(AtomicU64::new(0)),
            total_completion_tokens: Arc::new(AtomicU64::new(0)),
        }
    }

    pub async fn register_tokenizer(&self, model_id: impl Into<String>, tok: TokenizerWrapper) {
        self.tokenizers.write().await.insert(model_id.into(), tok);
    }

    async fn get_tokenizer(&self, model_id: &str) -> WorkerResult<TokenizerWrapper> {
        if let Some(tok) = self.tokenizers.read().await.get(model_id).cloned() {
            return Ok(tok);
        }
        let entry = self.pool.model_entry(model_id).await?;
        let path = entry.tokenizer.ok_or_else(|| {
            WorkerError::Tokenizer(format!("no tokenizer configured for model '{}'", entry.model_id))
        })?;
        let tok = TokenizerWrapper::from_path(&path)?;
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
    let status = StatusCode::from_u16(err.http_status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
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
    if !verify_worker_secret(state.worker_secret.as_deref(), provided) {
        return error_response(WorkerError::Unauthorized);
    }
    next.run(req).await
}

pub fn build_router(state: AppState) -> Router {
    let v1 = Router::new()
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
    let (loaded_models, memory_used_gib, memory_budget_gib, _) = state.pool.memory_stats().await;
    let models = state.pool.list_models().await;
    Json(HealthResponse {
        status: "ok",
        service: "zako-worker",
        loaded_models,
        memory_used_gib,
        memory_budget_gib,
        models,
    })
}

async fn metrics(State(state): State<AppState>) -> Response {
    let (loaded_models, memory_used_gib, memory_budget_gib, evictions) =
        state.pool.memory_stats().await;
    let completed = state.completed_requests.load(Ordering::Relaxed);
    let failed = state.failed_requests.load(Ordering::Relaxed);
    let prompt_toks = state.total_prompt_tokens.load(Ordering::Relaxed);
    let comp_toks = state.total_completion_tokens.load(Ordering::Relaxed);

    let body = format!(
        "# HELP zako_worker_loaded_models Number of loaded ready models in pool.\n\
         # TYPE zako_worker_loaded_models gauge\n\
         zako_worker_loaded_models {loaded_models}\n\
         # HELP zako_worker_memory_used_gib Estimated VRAM used by loaded models (GiB).\n\
         # TYPE zako_worker_memory_used_gib gauge\n\
         zako_worker_memory_used_gib {memory_used_gib:.4}\n\
         # HELP zako_worker_memory_budget_gib Configured VRAM budget (GiB).\n\
         # TYPE zako_worker_memory_budget_gib gauge\n\
         zako_worker_memory_budget_gib {memory_budget_gib:.4}\n\
         # HELP zako_worker_pool_evictions_total Total LRU model evictions.\n\
         # TYPE zako_worker_pool_evictions_total counter\n\
         zako_worker_pool_evictions_total {evictions}\n\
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
         zako_worker_completion_tokens_total {comp_toks}\n"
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

async fn prepare_vision_shm(
    messages: &[ChatMessage],
    shm_dir: &PathBuf,
    req_id: &str,
) -> WorkerResult<(Option<VisionShmHandle>, Vec<u32>)> {
    let raw_msgs: Vec<serde_json::Value> = messages
        .iter()
        .map(|m| serde_json::json!({ "role": m.role, "content": m.content }))
        .collect();

    if !has_multimodal_blocks(&raw_msgs) {
        return Ok((None, Vec::new()));
    }

    let extracted = extract_multimodal_from_messages(&raw_msgs, Some(false), None, None)?;
    if extracted.images.is_empty() {
        return Ok((None, Vec::new()));
    }

    let mut processed = Vec::with_capacity(extracted.images.len());
    for img in &extracted.images {
        processed.push(preprocess_gemma4_image(&img.data)?);
    }
    let handle = write_vision_shm_with(&processed, Some(req_id), shm_dir, GEMMA4_PATCH_DIM as u32, ZKVI_FLAG_BF16)?;
    let soft_counts = handle.soft_token_counts.clone();
    Ok((Some(handle), soft_counts))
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

async fn handle_chat_completions(
    state: AppState,
    req: ChatCompletionRequest,
) -> WorkerResult<Response> {
    let raw_msgs: Vec<serde_json::Value> = req
        .messages
        .iter()
        .map(|m| serde_json::json!({ "role": m.role, "content": m.content }))
        .collect();
    let needs_vision = has_multimodal_blocks(&raw_msgs);

    let (entry, handle) = state.pool.acquire(&req.model, needs_vision, false).await?;
    let canonical = entry.model_id.clone();

    let tok_res = state.get_tokenizer(&canonical).await;
    let tok = match tok_res {
        Ok(t) => t,
        Err(e) => {
            state.pool.release(&canonical).await;
            state.failed_requests.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
    };

    let req_id_str = state.next_id("chatcmpl");
    let (vis_handle, soft_counts) = match prepare_vision_shm(&req.messages, &state.shm_dir, &req_id_str).await {
        Ok(v) => v,
        Err(e) => {
            state.pool.release(&canonical).await;
            state.failed_requests.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
    };

    let prompt_text = apply_chat_template(&canonical, &req.messages, true);
    let mut prompt_ids = match tok.encode(&prompt_text, false) {
        Ok(ids) => ids,
        Err(e) => {
            state.pool.release(&canonical).await;
            state.failed_requests.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
    };
    if !soft_counts.is_empty() {
        prompt_ids = expand_image_tokens(&prompt_ids, &soft_counts)?;
    }

    let prompt_tokens = prompt_ids.len() as u32;
    state
        .total_prompt_tokens
        .fetch_add(prompt_tokens as u64, Ordering::Relaxed);

    let vis_shm_name = vis_handle
        .as_ref()
        .map(|h| h.shm_name.clone())
        .unwrap_or_default();

    let add_req = AddRequest {
        max_new: req.max_tokens,
        temperature: req.temperature,
        think_temperature: req.think_temperature.unwrap_or(req.temperature),
        top_p: req.top_p,
        min_p: req.min_p,
        top_k: req.top_k,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        repetition_penalty: req.repetition_penalty,
        seed: req.seed,
        think_budget: req.think_budget,
        grammar_mode: 0,
        mode_id: 0,
        stop_ids: Vec::new(),
        prompt_ids,
        vis_shm: vis_shm_name,
        schema_keys: String::new(),
    };

    let (_, mut rx) = match handle.generate_stream(add_req).await {
        Ok(r) => r,
        Err(e) => {
            state.pool.release(&canonical).await;
            state.failed_requests.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
    };

    let created = unix_now();
    if req.stream {
        let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        let state_cl = state.clone();
        let canonical_cl = canonical.clone();
        let req_id_cl = req_id_str.clone();

        tokio::spawn(async move {
            let _vis_guard = vis_handle;
            let first = ChatCompletionChunk {
                id: req_id_cl.clone(),
                object: "chat.completion.chunk",
                created,
                model: canonical_cl.clone(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: Some("assistant"),
                        content: None,
                    },
                    finish_reason: None,
                }],
            };
            if let Ok(j) = serde_json::to_string(&first) {
                let _ = sse_tx.send(Ok(Event::default().data(j))).await;
            }

            let mut comp_count = 0u32;
            let mut failed = false;
            while let Some(ev) = rx.recv().await {
                match ev {
                    EngineEvent::Tokens { tokens, .. } => {
                        comp_count = comp_count.saturating_add(tokens.len() as u32);
                        let text = tok.decode(&tokens, true).unwrap_or_default();
                        let chunk = ChatCompletionChunk {
                            id: req_id_cl.clone(),
                            object: "chat.completion.chunk",
                            created,
                            model: canonical_cl.clone(),
                            choices: vec![ChatChunkChoice {
                                index: 0,
                                delta: ChatDelta {
                                    role: None,
                                    content: Some(text),
                                },
                                finish_reason: None,
                            }],
                        };
                        if let Ok(j) = serde_json::to_string(&chunk) {
                            if sse_tx.send(Ok(Event::default().data(j))).await.is_err() {
                                break;
                            }
                        }
                    }
                    EngineEvent::Done(stats) => {
                        comp_count = stats.completion_tokens.max(comp_count);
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
                                },
                                finish_reason: Some("stop"),
                            }],
                        };
                        if let Ok(j) = serde_json::to_string(&stop) {
                            let _ = sse_tx.send(Ok(Event::default().data(j))).await;
                        }
                        break;
                    }
                    EngineEvent::Error { .. } => {
                        failed = true;
                        break;
                    }
                }
            }

            let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
            state_cl
                .total_completion_tokens
                .fetch_add(comp_count as u64, Ordering::Relaxed);
            if failed {
                state_cl.failed_requests.fetch_add(1, Ordering::Relaxed);
            } else {
                state_cl.completed_requests.fetch_add(1, Ordering::Relaxed);
            }
            state_cl.pool.release(&canonical_cl).await;
        });

        let stream = ReceiverStream::new(sse_rx);
        return Ok(Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response());
    }

    let _vis_guard = vis_handle;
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
                state.pool.release(&canonical).await;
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
    state.pool.release(&canonical).await;

    let resp = ChatCompletionResponse {
        id: req_id_str,
        object: "chat.completion",
        created,
        model: canonical,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessage {
                role: "assistant".to_string(),
                content: serde_json::Value::String(text),
            },
            finish_reason: "stop".to_string(),
        }],
        usage: UsageStats {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens.saturating_add(completion_tokens),
            cached_tokens,
        },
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

    let tok = match state.get_tokenizer(&canonical).await {
        Ok(t) => t,
        Err(e) => {
            state.pool.release(&canonical).await;
            state.failed_requests.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
    };

    let prompt_ids = match tok.encode(&req.prompt, false) {
        Ok(ids) => ids,
        Err(e) => {
            state.pool.release(&canonical).await;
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
            state.pool.release(&canonical).await;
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
                state.pool.release(&canonical).await;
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
    state.pool.release(&canonical).await;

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
        usage: UsageStats {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens.saturating_add(completion_tokens),
            cached_tokens,
        },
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

    let bytes = audio_bytes
        .ok_or_else(|| WorkerError::BadRequest("missing 'file' field in multipart request".to_string()))?;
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
