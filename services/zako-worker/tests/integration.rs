use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use http::{Request, StatusCode};
use http_body_util::BodyExt;
use tower::ServiceExt;
use zako_ipc::{DoneStats, ReadyInfo, ZkipFrame, ZkipMessage, ZkipServer};
use zako_worker::{
    apply_chat_template, apply_chat_template_with_options, build_heartbeat_payload, build_router,
    calculate_model_resources, compute_budget_max_slots, gemma4_hybrid_config, qwen4_preset_config,
    verify_worker_secret, AppState, ChatMessage, EngineFactory, EngineHandle, KvMode, ModelPool,
    ModelPoolEntry, ReasoningToolParser, SlotState, TelemetryCollector, TokenizerWrapper,
    WorkerConfig, WorkerError, WorkerResult, WORKER_SECRET_HEADER,
};

fn test_tokenizer_json() -> String {
    serde_json::json!({
        "version": "1.0",
        "truncation": { "max_length": 16, "strategy": "LongestFirst", "stride": 0 },
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "Whitespace" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": {
                "<unk>": 0,
                "hello": 1,
                "world": 2,
                "from": 3,
                "zako": 4,
                "rust": 5
            },
            "unk_token": "<unk>"
        }
    })
    .to_string()
}

fn spawn_mock_zkip_server(tag: &str, reply_tokens: Vec<u32>) -> (PathBuf, tokio::task::JoinHandle<()>) {
    static SEQ: AtomicUsize = AtomicUsize::new(1);
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let path = PathBuf::from(format!(
        "/dev/shm/zako_worker_test_{}_{}_{}.sock",
        std::process::id(),
        tag,
        id
    ));
    let server = ZkipServer::bind_path(&path).expect("bind mock zkip uds");
    let jh = tokio::spawn(async move {
        let mut conn = match server.accept().await {
            Ok(c) => c,
            Err(_) => return,
        };
        let ready = ZkipFrame::new(
            0,
            0,
            ZkipMessage::Ready(ReadyInfo {
                max_slots: 4,
                max_ctx: 65536,
                caps_flags: 0,
            }),
        );
        if conn.write_frame(&ready).await.is_err() {
            return;
        }
        loop {
            let frame = match conn.read_frame().await {
                Ok(f) => f,
                Err(_) => break,
            };
            match frame.message {
                ZkipMessage::Ping(payload) => {
                    let _ = conn
                        .write_frame(&ZkipFrame::new(frame.req_id, 0, ZkipMessage::Pong(payload)))
                        .await;
                }
                ZkipMessage::Add(_req) => {
                    for tok in &reply_tokens {
                        let _ = conn
                            .write_frame(&ZkipFrame::new(
                                frame.req_id,
                                0,
                                ZkipMessage::Tok(vec![*tok]),
                            ))
                            .await;
                    }
                    let done = DoneStats {
                        completion_tokens: reply_tokens.len() as u32,
                        cached_tokens: 0,
                        prefill_tps: 1000.0,
                        decode_tps: 100.0,
                        avg_accept: 1.0,
                        prefix_hit_ns: 0,
                        vram_mib: 1024.0,
                    };
                    let _ = conn
                        .write_frame(&ZkipFrame::new(frame.req_id, 0, ZkipMessage::Done(done)))
                        .await;
                }
                ZkipMessage::Park => {
                    let _ = conn
                        .write_frame(&ZkipFrame::new(frame.req_id, 0, ZkipMessage::Parked))
                        .await;
                }
                ZkipMessage::Resume => {
                    let _ = conn
                        .write_frame(&ZkipFrame::new(frame.req_id, 0, ZkipMessage::Resumed))
                        .await;
                }
                ZkipMessage::Cancel => {}
                ZkipMessage::Quit => break,
                _ => {}
            }
        }
    });
    (path, jh)
}

struct MockEngineFactory {
    reply_tokens: Vec<u32>,
    loads: AtomicUsize,
}

impl MockEngineFactory {
    fn new(reply_tokens: Vec<u32>) -> Self {
        Self {
            reply_tokens,
            loads: AtomicUsize::new(0),
        }
    }
}

impl EngineFactory for MockEngineFactory {
    fn load<'a>(
        &'a self,
        entry: &'a ModelPoolEntry,
    ) -> Pin<Box<dyn Future<Output = WorkerResult<EngineHandle>> + Send + 'a>> {
        let idx = self.loads.fetch_add(1, Ordering::Relaxed);
        let tag = format!("{}_{}", entry.model_id.replace('/', "_"), idx);
        let toks = self.reply_tokens.clone();
        Box::pin(async move {
            let (path, _jh) = spawn_mock_zkip_server(&tag, toks);
            EngineHandle::connect_uds(path, None, Duration::from_secs(3)).await
        })
    }
}

fn make_entry(
    model_id: &str,
    weights_gib: f64,
    resident: bool,
    max_slots: u32,
    supports_vision: bool,
    supports_audio: bool,
) -> ModelPoolEntry {
    ModelPoolEntry {
        model_id: model_id.to_string(),
        aliases: Vec::new(),
        track: None,
        family: None,
        weight_format: None,
        engine: None,
        model: None,
        assistant: None,
        tokenizer: None,
        vision: None,
        max_seq: 16384,
        max_slots,
        kv: KvMode::Turbo4,
        mode: Some("hybrid".to_string()),
        lazy_load: true,
        resident,
        max_tokens: Some(4096),
        max_memory_gib: None,
        idle_timeout_sec: 300,
        sampling_preset: None,
        reasoning_effort: None,
        vram_target_mib: None,
        dflash: None,
        extra_args: Vec::new(),
        supports_vision: Some(supports_vision),
        supports_audio: Some(supports_audio),
        weights_gib: Some(weights_gib),
        dflash_gib: Some(0.0),
        runtime_overhead_gib: Some(0.5),
        base_overhead_gib: None,
        num_layers: Some(8),
        num_kv_heads: Some(4),
        head_dim: Some(512),
    }
}

#[test]
fn budget_math_gemma4_hybrid_and_qwen4() {
    // Gemma 4 5:1 hybrid: num_layers=8, num_kv_heads=4, head_dim=512, base_overhead_gib=1.2
    let g_cfg = gemma4_hybrid_config(8.6, 0.0, 16384, KvMode::Turbo4);
    assert_eq!(g_cfg.num_layers, 8);
    assert_eq!(g_cfg.num_kv_heads, 4);
    assert_eq!(g_cfg.head_dim, 512);
    assert!((g_cfg.base_overhead_gib - 1.2).abs() < 1e-9);

    let g_res = calculate_model_resources(&g_cfg, Some(15.0));
    // kv_bytes_per_token = 2 * 8 * 4 * 512 * (132/256) = 16896 bytes
    assert!((g_res.kv_bytes_per_token - 16_896.0).abs() < 1e-6);
    assert_eq!(g_res.fits_host, Some(true));
    // 16K turbo4: 8.6 + 1.2 + 4*(0.2578+0.15) = 11.4312 GiB <= 15.0 -> 4 slots
    assert_eq!(compute_budget_max_slots(15.0, &g_cfg, 4), 4);
    // 128K turbo4: 8.6 + 1.2 + 2*(2.0625+0.15) = 14.225 GiB <= 15.0 -> 2 slots (3 exceeds)
    let g128 = gemma4_hybrid_config(8.6, 0.0, 131072, KvMode::Turbo4);
    assert_eq!(compute_budget_max_slots(15.0, &g128, 4), 2);

    // Qwen4 preset
    let q_cfg = qwen4_preset_config(131072, KvMode::Fp4);
    assert_eq!(q_cfg.num_layers, 40);
    assert_eq!(q_cfg.num_kv_heads, 4);
    assert_eq!(q_cfg.head_dim, 128);
    let q_res = calculate_model_resources(&q_cfg, Some(105.0));
    // kv_bytes_per_token = 2 * 40 * 4 * 128 * 0.5 = 20480 bytes
    assert!((q_res.kv_bytes_per_token - 20_480.0).abs() < 1e-6);
    assert_eq!(q_res.fits_host, Some(true));
    assert!(compute_budget_max_slots(105.0, &q_cfg, 32) >= 24);
}

#[test]
fn worker_secret_constant_time_auth() {
    assert!(verify_worker_secret(None, None));
    assert!(verify_worker_secret(Some(""), None));
    assert!(verify_worker_secret(Some("top-secret"), Some("top-secret")));
    assert!(!verify_worker_secret(Some("top-secret"), Some("wrong")));
    assert!(!verify_worker_secret(Some("top-secret"), None));
}

#[test]
fn tokenizer_disables_truncation_for_long_prompts() {
    let tok = TokenizerWrapper::from_json_str(&test_tokenizer_json()).expect("load tokenizer");
    assert!(tok.is_truncation_disabled());
    // >16K tokens must NOT be truncated even though JSON had max_length=16.
    let long_text = std::iter::repeat("hello").take(17_000).collect::<Vec<_>>().join(" ");
    let ids = tok.encode(&long_text, false).expect("encode 17k");
    assert_eq!(ids.len(), 17_000);
    assert_eq!(tok.decode(&[1, 2], true).expect("decode"), "hello world");
}

#[test]
fn chat_templates_gemma_and_qwen() {
    let msgs = vec![ChatMessage {
        role: "user".to_string(),
        content: serde_json::Value::String("hi".to_string()),
        reasoning_content: None,
        tool_calls: None,
    }];
    let g = apply_chat_template("gemma-4-26b-a4b-it", &msgs, true);
    assert!(g.contains("<|turn>user\nhi<turn|>\n<|turn>model\n"));
    let (g_hi, g_starts) = apply_chat_template_with_options(
        "gemma-4-26b-a4b-it",
        &msgs,
        None,
        Some("high"),
        None,
        true,
    );
    assert!(g_hi.contains("<|think|>"));
    assert!(!g_starts);
    let q = apply_chat_template("qwen4-35b-a3b", &msgs, true);
    assert!(q.contains("Reasoning effort is set to off."));
    assert!(q.contains("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>"));
    let (q_hi, q_starts) = apply_chat_template_with_options(
        "qwen4-35b-a3b",
        &msgs,
        None,
        Some("high"),
        None,
        true,
    );
    assert!(q_hi.contains("Reasoning effort is set to high."));
    assert!(q_hi.ends_with("<|im_start|>assistant\n<think>"));
    assert!(q_starts);
    let (q_low, q_low_starts) = apply_chat_template_with_options(
        "qwen4-35b-a3b",
        &msgs,
        None,
        Some("low"),
        None,
        true,
    );
    assert!(q_low.contains("Reasoning effort is set to low."));
    assert!(q_low_starts);
    let (q_med, q_med_starts) = apply_chat_template_with_options(
        "qwen4-35b-a3b",
        &msgs,
        None,
        Some("medium"),
        None,
        true,
    );
    assert!(q_med.contains("Reasoning effort is set to high."));
    assert!(q_med_starts);
    let (q_xhigh, q_xhigh_starts) = apply_chat_template_with_options(
        "qwen4-35b-a3b",
        &msgs,
        None,
        Some("xhigh"),
        None,
        true,
    );
    assert!(q_xhigh.contains("Reasoning effort is set to xhigh."));
    assert!(q_xhigh_starts);
    let (q_off, q_off_starts) = apply_chat_template_with_options(
        "qwen4-35b-a3b",
        &msgs,
        None,
        Some("off"),
        None,
        true,
    );
    assert!(q_off.contains("Reasoning effort is set to off."));
    assert!(q_off.ends_with("<|im_start|>assistant\n<think></think>"));
    assert!(!q_off_starts);
}

#[tokio::test]
async fn zkip_uds_roundtrip_and_park_resume() {
    let (path, _jh) = spawn_mock_zkip_server("roundtrip", vec![1, 2, 4]);
    let handle = EngineHandle::connect_uds(path, None, Duration::from_secs(3))
        .await
        .expect("connect");
    assert!(handle.is_alive());
    assert_eq!(handle.ready_info().max_slots, 4);
    assert_eq!(handle.ping(b"abc".to_vec()).await.expect("ping"), b"abc");
    handle.park().await.expect("park");
    handle.resume().await.expect("resume");
    handle.shutdown().await;
    assert!(!handle.is_alive());
}

#[tokio::test]
async fn pool_lru_eviction_respects_resident_and_capabilities() {
    let factory = Arc::new(MockEngineFactory::new(vec![1, 2]));
    // Budget 20 GiB: each model ~6.5 GiB (6.0 + 0.5 + 0.258) -> at most 2 fit comfortably?
    // Set weights so 2 fit (2 * ~7.0 = 14 <= 18) and 3 exceed (3 * ~7.0 = 21 > 18).
    let m_res = make_entry("pinned", 6.0, true, 1, false, false);
    let m_a = make_entry("model-a", 6.0, false, 1, true, false);
    let m_b = make_entry("model-b", 6.0, false, 1, false, true);

    let pool = ModelPool::new(18.0, Some("pinned".to_string()), vec![m_res, m_a, m_b], factory);

    // Load pinned + model-a
    let _ = pool.acquire("pinned", false, false).await.unwrap();
    pool.release("pinned").await;
    tokio::time::sleep(Duration::from_millis(5)).await;
    let _ = pool.acquire("model-a", true, false).await.unwrap();
    pool.release("model-a").await;
    tokio::time::sleep(Duration::from_millis(5)).await;

    // Capability enforcement
    let err = pool.acquire("model-a", false, true).await.err().unwrap();
    assert!(matches!(err, WorkerError::UnsupportedCapability(_)));

    // Loading model-b MUST evict model-a (LRU non-resident), NOT pinned (resident)
    let _ = pool.acquire("model-b", false, true).await.unwrap();
    pool.release("model-b").await;

    let models = pool.list_models().await;
    let state_of = |id: &str| models.iter().find(|m| m.id == id).unwrap().state;
    assert_eq!(state_of("pinned"), SlotState::Ready);
    assert_eq!(state_of("model-a"), SlotState::Unloaded);
    assert_eq!(state_of("model-b"), SlotState::Ready);

    let (loaded, _used, _budget, evictions) = pool.memory_stats().await;
    assert_eq!(loaded, 2);
    assert_eq!(evictions, 1);

    pool.shutdown_all().await;
}

#[tokio::test]
async fn http_health_models_auth_and_sse_streaming() {
    let factory = Arc::new(MockEngineFactory::new(vec![1, 2, 4]));
    let entry = make_entry("qwen4-35b-a3b", 2.0, true, 2, false, false);
    let pool = ModelPool::new(32.0, Some("qwen4-35b-a3b".to_string()), vec![entry], factory);
    let state = AppState::new(
        pool,
        Some("secret123".to_string()),
        None,
        None,
        PathBuf::from("/dev/shm"),
    );
    state
        .register_tokenizer(
            "qwen4-35b-a3b",
            TokenizerWrapper::from_json_str(&test_tokenizer_json()).unwrap(),
        )
        .await;
    let app = build_router(state);

    // /health is open
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // /metrics is open
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let metrics_body = resp.into_body().collect().await.unwrap().to_bytes();
    assert!(String::from_utf8_lossy(&metrics_body).contains("zako_worker_memory_budget_gib"));

    // /v1/models rejects missing secret
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

    // /v1/models accepts valid secret
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .header(WORKER_SECRET_HEADER, "secret123")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let models_body = resp.into_body().collect().await.unwrap().to_bytes();
    let models_json: serde_json::Value = serde_json::from_slice(&models_body).unwrap();
    let m0 = &models_json["data"][0];
    assert_eq!(m0["id"], "qwen4-35b-a3b");
    assert_eq!(m0["supports_thinking"], true);
    assert_eq!(m0["default_reasoning_effort"], "high");
    assert_eq!(
        m0["reasoning_efforts"],
        serde_json::json!(["off", "low", "medium", "high", "xhigh"])
    );

    // /v1/chat/completions non-stream with reasoning_effort=off -> direct content
    let payload = serde_json::json!({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "hello world"}],
        "max_tokens": 16,
        "reasoning_effort": "off",
        "stream": false
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header(WORKER_SECRET_HEADER, "secret123")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["choices"][0]["message"]["content"], "hello world zako");
    assert!(json["choices"][0]["message"]["reasoning_content"].is_null());
    assert_eq!(json["usage"]["completion_tokens"], 3);

    // /v1/chat/completions non-stream with reasoning_effort=high -> starts in <think>
    let think_payload = serde_json::json!({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "hello world"}],
        "max_tokens": 16,
        "reasoning_effort": "high",
        "stream": false
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header(WORKER_SECRET_HEADER, "secret123")
                .body(Body::from(think_payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        json["choices"][0]["message"]["reasoning_content"],
        "hello world zako"
    );
    assert_eq!(json["choices"][0]["message"]["content"], "");

    // /v1/chat/completions SSE stream
    let stream_payload = serde_json::json!({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 16,
        "reasoning_effort": "off",
        "stream": true
    });
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header(WORKER_SECRET_HEADER, "secret123")
                .body(Body::from(stream_payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let ct = resp
        .headers()
        .get("content-type")
        .unwrap()
        .to_str()
        .unwrap();
    assert!(ct.contains("text/event-stream"));
    let sse_bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let sse_text = String::from_utf8_lossy(&sse_bytes);
    assert!(sse_text.contains("\"role\":\"assistant\""));
    assert!(sse_text.contains("\"content\":\"hello\""));
    assert!(sse_text.contains("[DONE]"));
}

#[test]
fn parses_worker_config_json() {
    let raw = r#"{
        "default_model": "qwen4-35b-a3b",
        "models": [
            {
                "model_id": "qwen4-35b-a3b",
                "max_seq": 131072,
                "max_slots": 24,
                "kv": "fp4",
                "pin": true
            }
        ]
    }"#;
    let cfg: WorkerConfig = serde_json::from_str(raw).unwrap();
    assert_eq!(cfg.models.len(), 1);
    assert!(cfg.models[0].resident);
    assert_eq!(cfg.models[0].kv, KvMode::Fp4);
}

#[test]
fn reasoning_parser_splits_qwen_think_and_gemma_thought_and_channel() {
    // Qwen <think>...</think> streamed char-by-char
    let mut p = ReasoningToolParser::new(false, false);
    let mut r = String::new();
    let mut c = String::new();
    for ch in "<think>step 1 + 1 = 2</think>Answer is 2.<|im_end|>".chars() {
        let d = p.push(&ch.to_string());
        r.push_str(&d.reasoning);
        c.push_str(&d.content);
    }
    let tail = p.finish();
    r.push_str(&tail.reasoning);
    c.push_str(&tail.content);
    assert_eq!(r, "step 1 + 1 = 2");
    assert_eq!(c, "Answer is 2.");

    // Gemma 4 <|thought|>...<|thought|>
    let mut p2 = ReasoningToolParser::new(false, false);
    let mut r2 = String::new();
    let mut c2 = String::new();
    for ch in "<|thought|>checking color<|thought|>Red circle.<turn|>".chars() {
        let d = p2.push(&ch.to_string());
        r2.push_str(&d.reasoning);
        c2.push_str(&d.content);
    }
    let t2 = p2.finish();
    r2.push_str(&t2.reasoning);
    c2.push_str(&t2.content);
    assert_eq!(r2, "checking color");
    assert_eq!(c2, "Red circle.");

    // Gemma 4 <|channel>thought\n...<channel|>
    let mut p3 = ReasoningToolParser::new(false, false);
    let d3 = p3.push("<|channel>thought\nreasoning here<channel|>Final answer.");
    let t3 = p3.finish();
    assert_eq!(format!("{}{}", d3.reasoning, t3.reasoning), "reasoning here");
    assert_eq!(format!("{}{}", d3.content, t3.content), "Final answer.");
}

#[test]
fn reasoning_parser_extracts_tool_calls_json_and_xml() {
    let mut p = ReasoningToolParser::new(false, true);
    let d = p.push(
        "<think>need weather</think><tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Phnom Penh\"}}</tool_call>",
    );
    let t = p.finish();
    let mut calls = d.tool_calls;
    calls.extend(t.tool_calls);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["type"], "function");
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    let args: serde_json::Value =
        serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args["city"], "Phnom Penh");

    // Qwen4 XML tool call format
    let mut p2 = ReasoningToolParser::new(false, true);
    let d2 = p2.push(
        "<tool_call><function=add><parameter=a>3</parameter><parameter=b>4</parameter></function></tool_call>",
    );
    let mut calls2 = d2.tool_calls;
    calls2.extend(p2.finish().tool_calls);
    assert_eq!(calls2.len(), 1);
    assert_eq!(calls2[0]["function"]["name"], "add");
    let args2: serde_json::Value =
        serde_json::from_str(calls2[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args2["a"], 3);
    assert_eq!(args2["b"], 4);
}

#[test]
fn zkau_audio_shm_and_token_expansion() {
    use zako_mm::{
        expand_audio_tokens, preprocess_gemma4_audio_wav, read_audio_shm, write_audio_shm_with,
        GEMMA4_AUDIO_FRAME_DIM, GEMMA4_AUDIO_SOFT_TOKEN_ID, GEMMA4_BOA_TOKEN_ID,
        GEMMA4_EOA_TOKEN_ID,
    };

    // Synthesize 16 kHz mono 16-bit PCM WAV of 1000 samples (0.0625s -> padded to 1280 = 2 tokens)
    let sample_rate: u32 = 16_000;
    let num_samples: u32 = 1000;
    let data_bytes = num_samples * 2;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..num_samples {
        let s: i16 = if i % 2 == 0 { 1000 } else { -1000 };
        wav.extend_from_slice(&s.to_le_bytes());
    }

    let proc_audio = preprocess_gemma4_audio_wav(&wav).expect("preprocess wav");
    assert_eq!(proc_audio.n_tokens, 2);
    assert_eq!(proc_audio.frames_f32.len(), 2 * GEMMA4_AUDIO_FRAME_DIM as usize * 4);

    let shm_dir = std::env::temp_dir();
    let handle = write_audio_shm_with(
        &[proc_audio],
        Some("test_aud_unit"),
        &shm_dir,
        GEMMA4_AUDIO_FRAME_DIM as u32,
    )
    .expect("write zkau shm");
    assert_eq!(handle.n_clips, 1);
    assert_eq!(handle.token_counts, vec![2]);

    let decoded = read_audio_shm(&handle.shm_name, &shm_dir).expect("read zkau shm");
    assert_eq!(decoded.num_clips, 1);
    assert_eq!(decoded.total_tokens, 2);
    assert_eq!(decoded.frames_f32.len(), 2 * GEMMA4_AUDIO_FRAME_DIM as usize * 4);

    let expanded = expand_audio_tokens(&[10, GEMMA4_AUDIO_SOFT_TOKEN_ID, 20], &handle.token_counts)
        .expect("expand audio tokens");
    assert_eq!(
        expanded,
        vec![
            10,
            GEMMA4_BOA_TOKEN_ID,
            GEMMA4_AUDIO_SOFT_TOKEN_ID,
            GEMMA4_AUDIO_SOFT_TOKEN_ID,
            GEMMA4_EOA_TOKEN_ID,
            20
        ]
    );
}

#[tokio::test]
async fn health_schema_parity_and_cluster_heartbeat_payload() {
    let factory = Arc::new(MockEngineFactory::new(vec![1]));
    let pool = ModelPool::new(
        105.0,
        Some("qwen4-35b-a3b".to_string()),
        vec![
            make_entry("qwen4-35b-a3b", 20.0, false, 24, false, false),
            make_entry("gemma-4-26b-a4b-it", 15.0, false, 4, true, false),
        ],
        factory,
    );
    let telemetry = TelemetryCollector::new();
    let state = AppState::new(pool.clone(), None, None, None, PathBuf::from("/dev/shm"))
        .with_telemetry(telemetry.clone());
    let app = build_router(state);

    let resp = app
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["status"], "ok");
    assert_eq!(json["ready"], true);
    assert_eq!(json["default_model"], "qwen4-35b-a3b");
    assert_eq!(json["max_slots"], 28);
    assert_eq!(json["free_slots"], 28);
    assert_eq!(json["active_requests"], 0);
    assert_eq!(json["queued_requests"], 0);
    assert!(json["system_resources"]["cpu"]["cores"].as_u64().unwrap() >= 1);
    assert!(json["system_resources"]["memory"]["total_gib"].as_f64().unwrap() > 0.0);
    assert_eq!(json["model_slots"]["qwen4-35b-a3b"], 24);
    assert_eq!(json["model_slots"]["gemma-4-26b-a4b-it"], 4);

    let snap = pool.health_snapshot().await;
    let hb = build_heartbeat_payload(
        "dgx",
        "http://127.0.0.1:8989",
        "capacity",
        snap.ready,
        snap.free_slots,
        snap.max_slots,
        snap.active_requests,
        &snap.model_ids,
        &snap.model_slots,
        &telemetry.snapshot(),
    );
    assert_eq!(hb["name"], "dgx");
    assert_eq!(hb["ready"], true);
    assert_eq!(hb["free_slots"], 28);
    assert_eq!(hb["max_slots"], 28);
    assert_eq!(hb["models"].as_array().unwrap().len(), 2);
    assert!(hb["system_resources"]["cpu"]["cores"].as_u64().unwrap() >= 1);
}

#[tokio::test]
async fn idle_reaper_unloads_expired_non_resident_models() {
    let factory = Arc::new(MockEngineFactory::new(vec![1]));
    let mut entry = make_entry("idle-test-model", 10.0, false, 2, false, false);
    entry.idle_timeout_sec = 1;
    let pool = ModelPool::new(40.0, None, vec![entry], factory);

    let (_, _) = pool.acquire("idle-test-model", false, false).await.unwrap();
    pool.release("idle-test-model").await;
    assert_eq!(pool.memory_stats().await.0, 1);

    tokio::time::sleep(Duration::from_millis(1100)).await;
    let reaped = pool.reap_idle_once().await;
    assert_eq!(reaped, vec!["idle-test-model".to_string()]);
    assert_eq!(pool.memory_stats().await.0, 0);
}

#[tokio::test]
async fn zkip_cancel_propagates_immediately_on_stream_drop() {
    let sock_path = std::env::temp_dir().join(format!(
        "zako_worker_cancel_test_{}.sock",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&sock_path);
    let server = ZkipServer::bind_path(&sock_path).expect("bind cancel mock uds");
    let got_cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let got_cancel_srv = Arc::clone(&got_cancel);

    let _srv_jh = tokio::spawn(async move {
        if let Ok(mut conn) = server.accept().await {
            let _ = conn
                .write_frame(&ZkipFrame::new(
                    0,
                    0,
                    ZkipMessage::Ready(ReadyInfo {
                        max_slots: 1,
                        max_ctx: 4096,
                        caps_flags: 0,
                    }),
                ))
                .await;
            if let Ok(frame) = conn.read_frame().await {
                let rid = frame.req_id;
                let _ = conn.write_frame(&ZkipFrame::new(rid, 0, ZkipMessage::Tok(vec![1]))).await;
                // Wait for Cancel from client before sending Done.
                if let Ok(next) = tokio::time::timeout(Duration::from_secs(3), conn.read_frame()).await {
                    if let Ok(f) = next {
                        if matches!(f.message, ZkipMessage::Cancel) {
                            got_cancel_srv.store(true, Ordering::SeqCst);
                        }
                    }
                }
                let _ = conn
                    .write_frame(&ZkipFrame::new(
                        rid,
                        zako_ipc::FLAG_CANCELLED,
                        ZkipMessage::Done(DoneStats {
                            completion_tokens: 1,
                            cached_tokens: 0,
                            prefill_tps: 100.0,
                            decode_tps: 50.0,
                            avg_accept: 1.0,
                            prefix_hit_ns: 0,
                            vram_mib: 0.0,
                        }),
                    ))
                    .await;
            }
        }
    });

    let handle = EngineHandle::connect_uds(&sock_path, None, Duration::from_secs(3))
        .await
        .expect("connect cancel mock");
    let (_, mut rx) = handle
        .generate_stream(zako_ipc::AddRequest {
            max_new: 100,
            temperature: 0.7,
            think_temperature: 0.7,
            top_p: 0.95,
            min_p: 0.0,
            top_k: 0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: 0,
            think_budget: 0,
            grammar_mode: 0,
            mode_id: 0,
            stop_ids: Vec::new(),
            prompt_ids: vec![1],
            vis_shm: String::new(),
            schema_keys: String::new(),
        })
        .await
        .expect("start stream");

    // Read first token then drop receiver immediately (simulating SSE client disconnect)
    let first = rx.recv().await;
    assert!(first.is_some());
    drop(rx);

    tokio::time::sleep(Duration::from_millis(150)).await;
    assert!(got_cancel.load(Ordering::SeqCst), "expected ZKIP Cancel frame on stream drop");
    let _ = std::fs::remove_file(&sock_path);
}

#[tokio::test]
async fn streaming_and_non_streaming_emit_usage_and_zako_metrics() {
    let factory = Arc::new(MockEngineFactory::new(vec![1, 2, 4]));
    let pool = ModelPool::new(
        105.0,
        Some("qwen4-35b-a3b".to_string()),
        vec![make_entry("qwen4-35b-a3b", 20.0, false, 24, false, false)],
        factory,
    );
    let state = AppState::new(pool, None, None, None, PathBuf::from("/dev/shm"));
    let tok = TokenizerWrapper::from_json_str(&test_tokenizer_json()).expect("load tokenizer");
    state.register_tokenizer("qwen4-35b-a3b", tok).await;
    let app = build_router(state);

    // 1. Streaming with stream_options { include_usage: true, include_zako_metrics: true }
    let stream_payload = serde_json::json!({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "hello world"}],
        "max_tokens": 32,
        "reasoning_effort": "off",
        "stream": true,
        "stream_options": {"include_usage": true, "include_zako_metrics": true}
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(stream_payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let sse_bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let sse_text = String::from_utf8_lossy(&sse_bytes);

    let mut chunks: Vec<serde_json::Value> = Vec::new();
    let mut saw_done = false;
    for line in sse_text.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if data == "[DONE]" {
                saw_done = true;
            } else {
                chunks.push(serde_json::from_str(data).expect("valid sse json chunk"));
            }
        }
    }
    assert!(saw_done, "missing [DONE] sentinel");
    assert!(chunks.len() >= 3, "expected prefill + delta + stop + metrics chunks");

    // Initial role chunk carries prefill zako_metrics
    let prefill = chunks[0]["zako_metrics"].as_object().expect("prefill zako_metrics");
    assert_eq!(prefill["phase"], "prefill");
    assert_eq!(prefill["context_window"], 16384);
    assert_eq!(prefill["max_output_tokens"], 32);
    assert!(prefill["prompt_tokens"].as_u64().unwrap() > 0);

    // Final chunk before [DONE] carries OpenAI usage + complete zako_metrics
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"].as_array().unwrap().len(), 0);
    let usage = last["usage"].as_object().expect("final usage");
    let pt = usage["prompt_tokens"].as_u64().unwrap();
    let ct = usage["completion_tokens"].as_u64().unwrap();
    assert_eq!(ct, 3);
    assert_eq!(usage["total_tokens"].as_u64().unwrap(), pt + ct);
    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap(), 0);

    let zm = last["zako_metrics"].as_object().expect("complete zako_metrics");
    assert_eq!(zm["phase"], "complete");
    assert_eq!(zm["prompt_tokens"].as_u64().unwrap(), pt);
    assert_eq!(zm["output_tokens"].as_u64().unwrap(), 3);
    assert_eq!(zm["context_used"].as_u64().unwrap(), pt + 3);
    assert_eq!(zm["context_window"].as_u64().unwrap(), 16384);
    assert_eq!(zm["max_output_tokens"].as_u64().unwrap(), 32);
    assert_eq!(zm["prefill_tps"].as_f64().unwrap(), 1000.0);
    assert_eq!(zm["decode_tps"].as_f64().unwrap(), 100.0);
    assert!(zm["ttft_ms"].as_f64().unwrap() >= 0.0);
    assert!(zm["elapsed_ms"].as_f64().unwrap() >= 0.0);
    assert_eq!(zm["cache_read_tokens"].as_u64().unwrap(), 0);
    assert_eq!(zm["cache_source"], "engine");
    assert_eq!(zm["spec_avg_accept"].as_f64().unwrap(), 1.0);
    assert_eq!(zm["vram_mib"].as_f64().unwrap(), 1024.0);
    assert_eq!(zm["engine_done"], true);

    // 2. Non-streaming carries usage + prompt_tokens_details + timings + zako_metrics
    let sync_payload = serde_json::json!({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "hello world"}],
        "max_tokens": 32,
        "reasoning_effort": "off",
        "stream": false
    });
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(sync_payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["usage"]["completion_tokens"], 3);
    assert_eq!(json["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    assert_eq!(json["timings"]["prefill_tokens_per_second"], 1000.0);
    assert_eq!(json["timings"]["decode_tokens_per_second"], 100.0);
    assert_eq!(json["timings"]["spec_avg_accept"], 1.0);
    assert_eq!(json["zako_metrics"]["phase"], "complete");
    assert_eq!(json["zako_metrics"]["decode_tps"], 100.0);
    assert_eq!(json["zako_metrics"]["context_window"], 16384);
    assert_eq!(json["zako_metrics"]["vram_mib"], 1024.0);
}
