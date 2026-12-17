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
    apply_chat_template, build_router, calculate_model_resources, compute_budget_max_slots,
    gemma4_hybrid_config, qwen4_preset_config, verify_worker_secret, AppState, ChatMessage,
    EngineFactory, EngineHandle, KvMode, ModelPool, ModelPoolEntry, SlotState, TokenizerWrapper,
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
    }];
    let g = apply_chat_template("gemma-4-26b-a4b-it", &msgs, true);
    assert!(g.contains("<start_of_turn>user\nhi<end_of_turn>\n<start_of_turn>model\n"));
    let q = apply_chat_template("qwen4-35b-a3b", &msgs, true);
    assert!(q.contains("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"));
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

    // /v1/chat/completions non-stream
    let payload = serde_json::json!({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "hello world"}],
        "max_tokens": 16,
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
    assert_eq!(json["usage"]["completion_tokens"], 3);

    // /v1/chat/completions SSE stream
    let stream_payload = serde_json::json!({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 16,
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
