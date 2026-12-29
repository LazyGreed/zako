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

fn spawn_mock_zkip_server(
    tag: &str,
    reply_tokens: Vec<u32>,
    wait_for_cancel: Option<Arc<tokio::sync::Notify>>,
) -> (PathBuf, tokio::task::JoinHandle<()>) {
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
                    if let Some(started) = &wait_for_cancel {
                        started.notify_one();
                        let cancel = conn.read_frame().await.unwrap();
                        assert_eq!(cancel.req_id, frame.req_id);
                        assert!(matches!(cancel.message, ZkipMessage::Cancel));
                    }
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
                        think_loop_cuts: 0,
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

/// Mock ZKIP engine that delays the terminal ack of `Cancel` until `ack`, then serves
/// one survivor request. Returns the socket path and a notify fired when `Cancel` arrives.
fn spawn_delayed_cancel_server(
    tag: &str,
    ack: Arc<tokio::sync::Notify>,
) -> (
    PathBuf,
    Arc<tokio::sync::Notify>,
    tokio::task::JoinHandle<()>,
) {
    static SEQ: AtomicUsize = AtomicUsize::new(1);
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let path = PathBuf::from(format!(
        "/dev/shm/zako_worker_drain_{}_{}_{}.sock",
        std::process::id(),
        tag,
        id
    ));
    let server = ZkipServer::bind_path(&path).expect("bind drain mock uds");
    let cancel_seen = Arc::new(tokio::sync::Notify::new());
    let seen = cancel_seen.clone();
    let jh = tokio::spawn(async move {
        let Ok(mut conn) = server.accept().await else {
            return;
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
        let done = || DoneStats {
            completion_tokens: 1,
            cached_tokens: 0,
            prefill_tps: 1000.0,
            decode_tps: 100.0,
            avg_accept: 1.0,
            prefix_hit_ns: 0,
            vram_mib: 1024.0,
            think_loop_cuts: 0,
                    };
        let first = match conn.read_frame().await {
            Ok(frame) => frame,
            Err(_) => return,
        };
        assert!(matches!(first.message, ZkipMessage::Add(_)));
        let _ = conn
            .write_frame(&ZkipFrame::new(first.req_id, 0, ZkipMessage::Tok(vec![1])))
            .await;
        let cancel = conn.read_frame().await.unwrap();
        assert_eq!(cancel.req_id, first.req_id);
        assert!(matches!(cancel.message, ZkipMessage::Cancel));
        seen.notify_one();
        ack.notified().await;
        let _ = conn
            .write_frame(&ZkipFrame::new(
                first.req_id,
                zako_ipc::FLAG_CANCELLED,
                ZkipMessage::Done(done()),
            ))
            .await;
        let second = conn.read_frame().await.unwrap();
        assert!(matches!(second.message, ZkipMessage::Add(_)));
        assert_ne!(second.req_id, first.req_id);
        let _ = conn
            .write_frame(&ZkipFrame::new(second.req_id, 0, ZkipMessage::Tok(vec![2])))
            .await;
        let _ = conn
            .write_frame(&ZkipFrame::new(second.req_id, 0, ZkipMessage::Done(done())))
            .await;
        let _ = conn.read_frame().await;
    });
    (path, cancel_seen, jh)
}

/// Mock ZKIP engine that closes the connection on `Cancel` without a terminal ack.
fn spawn_cancel_hangup_server(
    tag: &str,
) -> (
    PathBuf,
    Arc<tokio::sync::Notify>,
    tokio::task::JoinHandle<()>,
) {
    static SEQ: AtomicUsize = AtomicUsize::new(1);
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let path = PathBuf::from(format!(
        "/dev/shm/zako_worker_hangup_{}_{}_{}.sock",
        std::process::id(),
        tag,
        id
    ));
    let server = ZkipServer::bind_path(&path).expect("bind hangup mock uds");
    let cancel_seen = Arc::new(tokio::sync::Notify::new());
    let seen = cancel_seen.clone();
    let jh = tokio::spawn(async move {
        let Ok(mut conn) = server.accept().await else {
            return;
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
        let first = match conn.read_frame().await {
            Ok(frame) => frame,
            Err(_) => return,
        };
        assert!(matches!(first.message, ZkipMessage::Add(_)));
        let _ = conn
            .write_frame(&ZkipFrame::new(first.req_id, 0, ZkipMessage::Tok(vec![1])))
            .await;
        let cancel = conn.read_frame().await.unwrap();
        assert!(matches!(cancel.message, ZkipMessage::Cancel));
        seen.notify_one();
        // Drop the connection without the terminal frame.
    });
    (path, cancel_seen, jh)
}

struct MockEngineFactory {
    reply_tokens: Vec<u32>,
    wait_for_cancel: Option<Arc<tokio::sync::Notify>>,
    loads: AtomicUsize,
}

impl MockEngineFactory {
    fn new(reply_tokens: Vec<u32>) -> Self {
        Self {
            reply_tokens,
            wait_for_cancel: None,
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
        let wait_for_cancel = self.wait_for_cancel.clone();
        Box::pin(async move {
            let (path, _jh) = spawn_mock_zkip_server(&tag, toks, wait_for_cancel);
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
        keep_l0_k: false,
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
        draft_len: None,
        lora: None,
        lora_scale: None,
        extra_args: Vec::new(),
        supports_vision: Some(supports_vision),
        supports_audio: Some(supports_audio),
        supports_embed: None,
        supports_rerank: None,
        embed_dim: None,
        supports_thinking: None,
        reasoning_efforts: None,
        weights_gib: Some(weights_gib),
        dflash_gib: Some(0.0),
        runtime_overhead_gib: Some(0.5),
        base_overhead_gib: None,
        num_layers: Some(8),
        num_kv_heads: Some(4),
        head_dim: Some(512),
        kv_pool_gib: None,
        kv_pool_utilization: None,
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
        name: None,
        tool_call_id: None,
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
    assert!(q_med.contains("Reasoning effort is set to low."));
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

#[test]
fn chat_template_qwen4_xml_tools_and_history_parity() {
    let tools = vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run shell command",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}
        }
    })];
    let asst_from_alias: ChatMessage = serde_json::from_value(serde_json::json!({
        "role": "assistant",
        "content": "Checking files.",
        "reasoning": "Need to inspect directory first.",
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "bash",
                "arguments": "{\"command\":\"ls -la\",\"timeout\":10}"
            }
        }]
    }))
    .expect("deserialize reasoning alias");
    assert_eq!(
        asst_from_alias.reasoning_content.as_deref(),
        Some("Need to inspect directory first.")
    );

    let msgs = vec![
        ChatMessage {
            role: "user".to_string(),
            content: serde_json::Value::String("list files".to_string()),
            name: None,
            tool_call_id: None,
            reasoning_content: None,
            tool_calls: None,
        },
        asst_from_alias,
        ChatMessage {
            role: "tool".to_string(),
            content: serde_json::Value::String("README.md".to_string()),
            name: None,
            tool_call_id: None,
            reasoning_content: None,
            tool_calls: None,
        },
        ChatMessage {
            role: "assistant".to_string(),
            content: serde_json::Value::String("Done.".to_string()),
            name: None,
            tool_call_id: None,
            reasoning_content: None,
            tool_calls: None,
        },
    ];

    let (prompt, starts) = apply_chat_template_with_options(
        "qwen4-35b-a3b",
        &msgs,
        Some(&tools),
        Some("high"),
        None,
        true,
    );
    assert!(starts);
    assert!(prompt.contains("If you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"));
    assert!(!prompt.contains("by outputting <tool_call>{\"name\""));
    assert!(prompt.contains("<|im_start|>assistant\n<think>Need to inspect directory first.</think>Checking files.<tool_call>\n<function=bash>\n"));
    assert!(prompt.contains("<parameter=command>\nls -la\n</parameter>\n"));
    assert!(prompt.contains("<parameter=timeout>\n10\n</parameter>\n"));
    assert!(prompt.contains("</function>\n</tool_call><|im_end|>\n"));
    assert!(prompt.contains("<|im_start|>tool\nREADME.md\n<|im_end|>\n"));
    assert!(prompt.contains("<|im_start|>assistant\n<think></think>Done.<|im_end|>\n"));

    let (gemma_prompt, _) = apply_chat_template_with_options(
        "gemma-4-26b-a4b-it",
        &msgs,
        Some(&tools),
        Some("high"),
        None,
        true,
    );
    assert!(gemma_prompt.contains("<|tool>declaration:bash"));
    assert!(gemma_prompt.contains("<|tool_call>call:bash{"));

    // Official Qwen4 chat_template.jinja emits Reasoning effort + # Tools in the first
    // <|im_start|>system block, and keeps caller system/developer messages in separate
    // <|im_start|>system blocks afterward.
    let sys_msgs = vec![
        ChatMessage {
            role: "system".into(),
            content: serde_json::json!("Be concise."),
            name: None,
            tool_call_id: None,
            reasoning_content: None,
            tool_calls: None,
        },
        ChatMessage {
            role: "user".into(),
            content: serde_json::json!("Weather?"),
            name: None,
            tool_call_id: None,
            reasoning_content: None,
            tool_calls: None,
        },
    ];
    let (sys_prompt, _) = apply_chat_template_with_options(
        "qwen4-35b-a3b",
        &sys_msgs,
        Some(&tools),
        Some("high"),
        None,
        true,
    );
    let tools_end = sys_prompt.find("</tool_call><|im_end|>\n").expect("tools end");
    let sys_pos = sys_prompt
        .find("<|im_start|>system\nBe concise.<|im_end|>\n")
        .expect("separate system block");
    assert!(sys_pos > tools_end);
    // Canonical OpenAI/Qwen4 tool key order: "type" before "function", "name" before "description"/"parameters".
    let tool_type_pos = sys_prompt.find("{\"type\":\"function\",\"function\":{\"name\":\"bash\"").expect("canonical tool json order");
    assert!(tool_type_pos < tools_end);
}

#[tokio::test]
async fn zkip_uds_roundtrip_and_park_resume() {
    let (path, _jh) = spawn_mock_zkip_server("roundtrip", vec![1, 2, 4], None);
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
async fn reload_waits_for_socket_shutdown() {
    let factory = Arc::new(MockEngineFactory::new(vec![1]));
    let entry = make_entry("reload", 2.0, false, 1, false, false);
    let pool = ModelPool::new(32.0, None, vec![entry], factory.clone());
    let (_, engine) = pool.acquire("reload", false, false).await.unwrap();
    pool.release("reload").await;

    // Poll once on the single-thread runtime so ping holds the IPC lock until
    // the mock server gets a turn. Shutdown must wait, and so must the reload.
    let mut ping = std::pin::pin!(engine.ping(vec![1]));
    let mut unload = std::pin::pin!(pool.unload("reload"));
    let mut reload = std::pin::pin!(pool.acquire("reload", false, false));
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    assert!(ping.as_mut().poll(&mut cx).is_pending());
    assert!(unload.as_mut().poll(&mut cx).is_pending());
    assert_eq!(pool.list_models().await[0].engine_state, SlotState::Evicting);
    assert!(reload.as_mut().poll(&mut cx).is_pending());
    assert_eq!(factory.loads.load(Ordering::Relaxed), 1);
    ping.await.unwrap();
    unload.await.unwrap();
    tokio::time::timeout(Duration::from_secs(3), reload).await.unwrap().unwrap();
    assert_eq!(factory.loads.load(Ordering::Relaxed), 2);
    pool.release("reload").await;
    pool.shutdown_all().await;
}

#[tokio::test]
async fn aborted_unload_keeps_reservation_until_shutdown_completes() {
    let factory = Arc::new(MockEngineFactory::new(vec![1]));
    // Each model reserves the whole budget, so only one can be loaded at a time.
    let qwen = make_entry("qwen4-35b-a3b", 6.0, false, 1, false, false);
    let gemma = make_entry("gemma4-hybrid", 6.0, false, 1, false, false);
    let budget = qwen.estimated_memory_gib(1).max(gemma.estimated_memory_gib(1));
    let pool = ModelPool::new(budget, None, vec![qwen, gemma], factory.clone());

    let (_, engine) = pool.acquire("qwen4-35b-a3b", false, false).await.unwrap();
    let socket = engine.uds_path().to_path_buf();
    pool.release("qwen4-35b-a3b").await;

    // Hold the engine IPC lock so unload blocks inside shutdown.
    let mut ping = std::pin::pin!(engine.ping(vec![1]));
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    assert!(ping.as_mut().poll(&mut cx).is_pending());

    // First poll starts the unload, then the caller is aborted.
    let mut unload = std::pin::pin!(pool.unload("qwen4-35b-a3b"));
    assert!(unload.as_mut().poll(&mut cx).is_pending());
    drop(unload);

    let state_of = |models: &[zako_worker::ModelInfo], id: &str| {
        models.iter().find(|m| m.id == id).unwrap().engine_state
    };
    assert_eq!(
        state_of(&pool.list_models().await, "qwen4-35b-a3b"),
        SlotState::Evicting,
        "aborted unload must keep the reservation while the child shuts down"
    );

    // A budget competitor must stay out until the child is actually stopped.
    assert!(matches!(
        pool.acquire("gemma4-hybrid", false, false).await,
        Err(WorkerError::InsufficientMemory { .. })
    ));
    assert_eq!(
        factory.loads.load(Ordering::Relaxed),
        1,
        "gemma entered early"
    );

    // Let shutdown proceed; the aborted caller no longer owns it.
    ping.await.unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            if state_of(&pool.list_models().await, "qwen4-35b-a3b") == SlotState::Unloaded {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("shutdown never completed after the caller was aborted");
    assert!(!socket.exists(), "child socket survived shutdown");
    let qwen_info = &pool.list_models().await[1];
    assert_eq!(qwen_info.unload_count, 1, "completion ran exactly once");

    let (_, gemma_engine) = tokio::time::timeout(
        Duration::from_secs(3),
        pool.acquire("gemma4-hybrid", false, false),
    )
    .await
    .expect("gemma never entered after shutdown")
    .unwrap();
    assert_eq!(factory.loads.load(Ordering::Relaxed), 2);
    pool.release("gemma4-hybrid").await;
    drop(gemma_engine);
    pool.shutdown_all().await;
}

struct GatedFactory {
    started: tokio::sync::Notify,
    resume: tokio::sync::Notify,
    engine: MockEngineFactory,
}
impl EngineFactory for GatedFactory {
    fn load<'a>(
        &'a self,
        entry: &'a ModelPoolEntry,
    ) -> Pin<Box<dyn Future<Output = WorkerResult<EngineHandle>> + Send + 'a>> {
        Box::pin(async move {
            if entry.model_id == "broken" {
                return Err(WorkerError::Internal("/private/engine".into()));
            }
            self.started.notify_one();
            self.resume.notified().await;
            self.engine.load(entry).await
        })
    }
}

#[tokio::test]
async fn cancelled_cold_acquire_finishes_eviction_and_load_without_a_lease() {
    let factory = Arc::new(GatedFactory {
        started: Default::default(),
        resume: Default::default(),
        engine: MockEngineFactory::new(vec![1]),
    });
    let entries = ["victim", "target"].map(|id| make_entry(id, 6.0, false, 1, false, false));
    let pool = ModelPool::new(10.0, None, entries.into(), factory.clone());
    factory.resume.notify_one();
    pool.acquire("victim", false, false).await.unwrap();
    factory.started.notified().await;
    pool.release("victim").await;

    // Drop before the background task can run on this single-thread runtime.
    {
        let mut request = std::pin::pin!(pool.acquire("target", false, false));
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(request.as_mut().poll(&mut cx).is_pending());
        let models = pool.list_models().await;
        assert_eq!(models[0].engine_state, SlotState::Loading);
        assert_eq!(models[1].engine_state, SlotState::Evicting);
    }
    tokio::time::timeout(Duration::from_secs(3), factory.started.notified()).await.unwrap();
    assert_eq!(pool.list_models().await[1].engine_state, SlotState::Unloaded);
    let mut waiter = std::pin::pin!(pool.acquire("target", false, false));
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    assert!(waiter.as_mut().poll(&mut cx).is_pending());
    factory.resume.notify_one();
    tokio::time::timeout(Duration::from_secs(3), waiter).await.unwrap().unwrap();
    assert_eq!(pool.health_snapshot().await.active_requests, 1);
    pool.release("target").await;
    assert_eq!(pool.health_snapshot().await.active_requests, 0);
    assert_eq!(factory.engine.loads.load(Ordering::Relaxed), 2);
    pool.unload("target").await.unwrap();
}

#[tokio::test]
async fn model_controls_auth_singleflight_and_unload_guards() {
    let factory = Arc::new(GatedFactory {
        started: Default::default(),
        resume: Default::default(),
        engine: MockEngineFactory::new(vec![1]),
    });
    let entries = vec![
        make_entry("org/m", 2.0, false, 2, false, false),
        make_entry("pinned", 2.0, true, 2, false, false),
        make_entry("broken", 2.0, false, 2, false, false),
    ];
    let pool = ModelPool::new(32.0, None, entries, factory.clone());
    let app = |secret| build_router(AppState::new(
        pool.clone(), secret, None, None, PathBuf::from("/dev/shm"),
    ));
    let request = |id: &str, action: &str, secret: Option<&str>| {
        let mut builder = Request::post(format!("/internal/models/{action}"))
            .header("content-type", "application/json");
        if let Some(s) = secret {
            builder = builder.header(WORKER_SECRET_HEADER, s);
        }
        builder.body(Body::from(serde_json::json!({"model_id":id}).to_string())).unwrap()
    };
    for secret in [None, Some(String::new()), Some("  ".into())] {
        let response = app(secret).oneshot(request("org/m", "warm", None)).await.unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }
    let router = app(Some("worker-key".into()));
    for secret in [None, Some("wrong")] {
        let response = router.clone().oneshot(request("org/m", "warm", secret)).await.unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }
    let send = |id: &str, action: &str| router.clone().oneshot(request(id, action, Some("worker-key")));
    assert_eq!(send("missing", "warm").await.unwrap().status(), StatusCode::NOT_FOUND);
    assert_eq!(send("pinned", "unload").await.unwrap().status(), StatusCode::CONFLICT);
    let first = tokio::spawn(send("org/m", "warm"));
    tokio::time::timeout(Duration::from_secs(3), factory.started.notified()).await.unwrap();
    assert_eq!(send("org/m", "unload").await.unwrap().status(), StatusCode::CONFLICT);
    let second = tokio::spawn(send("org/m", "warm"));
    factory.resume.notify_one();
    for task in [first, second] {
        let result = tokio::time::timeout(Duration::from_secs(5), task).await.unwrap();
        assert_eq!(result.unwrap().unwrap().status(), StatusCode::OK);
    }
    assert_eq!(factory.engine.loads.load(Ordering::Relaxed), 1);
    assert_eq!(pool.health_snapshot().await.active_requests, 0);
    let _lease = pool.acquire("org/m", false, false).await.unwrap();
    assert_eq!(send("org/m", "unload").await.unwrap().status(), StatusCode::CONFLICT);
    pool.release("org/m").await;
    let response = send("org/m", "unload").await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let model = body["data"].as_array().unwrap().iter().find(|m| m["id"] == "org/m").unwrap();
    assert_eq!(model["engine_state"], "unloaded");
    assert_eq!(model["unload_count"], 1);
    assert_eq!(pool.health_snapshot().await.loaded_models, 0);
    let response = send("broken", "warm").await.unwrap();
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    assert!(!String::from_utf8_lossy(&bytes).contains("/private"));
}

#[tokio::test]
async fn abort_before_response_releases_only_the_cancelled_request() {
    let started = Arc::new(tokio::sync::Notify::new());
    let pool = ModelPool::new(
        32.0, Some("q".into()), vec![make_entry("q", 2.0, false, 4, false, false)],
        Arc::new(MockEngineFactory {
            wait_for_cancel: Some(started.clone()),
            ..MockEngineFactory::new(vec![])
        }),
    );
    let state = AppState::new(pool.clone(), None, None, None, PathBuf::from("/dev/shm"));
    let app = build_router(state.clone());
    let send = |path: &str, payload: serde_json::Value| app.clone().oneshot(
        Request::post(path).header("content-type", "application/json")
            .body(Body::from(payload.to_string())).unwrap(),
    );
    // Configured defaults are advertised, but model is required by both request types.
    for path in ["/v1/chat/completions", "/v1/completions"] {
        assert_eq!(send(path, serde_json::json!({"messages":[], "prompt":"hello"})).await.unwrap().status(),
            StatusCode::UNPROCESSABLE_ENTITY);
    }
    let (_, engine) = pool.acquire("q", false, false).await.unwrap();
    let pool_ref = &pool;
    let wait_for_count = |expected| async move {
        tokio::time::timeout(Duration::from_secs(2), async {
            while pool_ref.health_snapshot().await.active_requests != expected {
                tokio::task::yield_now().await;
            }
        }).await.unwrap();
    };
    // Hold tokenizer lookup at the first await after pool acquisition.
    let guard = state.tokenizers.write().await;
    for (path, body) in [
        ("/v1/chat/completions", serde_json::json!({"model":"Q", "messages":[]})),
        ("/v1/chat/completions", serde_json::json!({"model":"q", "messages":[], "stream":true})),
        ("/v1/completions", serde_json::json!({"model":"q", "prompt":"hello"})),
    ] {
        let task = tokio::spawn(send(path, body));
        wait_for_count(2).await;
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        wait_for_count(1).await;
    }
    drop(guard);
    state.register_tokenizer("q", TokenizerWrapper::from_json_str(&test_tokenizer_json()).unwrap()).await;
    // Abort after Add, while the non-streaming handler is waiting for engine output.
    let task = tokio::spawn(send("/v1/chat/completions", serde_json::json!({
        "model":"q", "messages":[{"role":"user", "content":"hello"}]
    })));
    tokio::time::timeout(Duration::from_secs(2), started.notified()).await.unwrap();
    assert_eq!(pool.health_snapshot().await.active_requests, 2);
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    wait_for_count(1).await;
    tokio::time::timeout(Duration::from_secs(2), engine.ping(vec![1])).await.unwrap().unwrap();

    let response = send("/v1/chat/completions", serde_json::json!({
        "model":"q", "messages":[{"role":"user", "content":"hello"}], "stream":true
    })).await.unwrap();
    tokio::time::timeout(Duration::from_secs(2), started.notified()).await.unwrap();
    assert_eq!(pool.health_snapshot().await.active_requests, 2);
    drop(response);
    wait_for_count(1).await;
    tokio::time::timeout(Duration::from_secs(2), engine.ping(vec![2])).await.unwrap().unwrap();
    pool.release("q").await;
    assert_eq!(pool.health_snapshot().await.active_requests, 0);
    pool.unload("q").await.unwrap();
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

    // /live and /ready are open probes
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/live").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/ready").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // /metrics requires auth when worker_secret is configured
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .header(WORKER_SECRET_HEADER, "secret123")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let metrics_body = resp.into_body().collect().await.unwrap().to_bytes();
    let metrics_text = String::from_utf8_lossy(&metrics_body);
    assert!(metrics_text.contains("zako_worker_memory_budget_gib"));
    assert!(metrics_text.contains("zako_worker_ttft_seconds_bucket"));
    assert!(metrics_text.contains("zako_worker_think_loop_cuts_total"));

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
        serde_json::json!(["off", "low", "high", "xhigh"])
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

fn stream_request() -> zako_ipc::AddRequest {
    zako_ipc::AddRequest {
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
            top_logprobs: 0,
    }
}

struct ReplicaFactory {
    loads: AtomicUsize,
    fail_second: bool,
    events: tokio::sync::mpsc::UnboundedSender<(usize, u64, &'static str)>,
    drain: Arc<tokio::sync::Notify>,
}

impl EngineFactory for ReplicaFactory {
    fn load<'a>(
        &'a self,
        entry: &'a ModelPoolEntry,
    ) -> Pin<Box<dyn Future<Output = WorkerResult<EngineHandle>> + Send + 'a>> {
        Box::pin(async move {
            assert_eq!((entry.max_slots, entry.max_seq), (1, 16384));
            let index = self.loads.fetch_add(1, Ordering::Relaxed);
            if index == 1 && self.fail_second {
                return Err(WorkerError::Internal("mock launch failed".into()));
            }
            let path =
                std::env::temp_dir().join(format!("pair_{}_{index}.sock", std::process::id()));
            let server = ZkipServer::bind_path(&path).unwrap();
            let events = self.events.clone();
            let drain = self.drain.clone();
            tokio::spawn(async move {
                let mut conn = server.accept().await.unwrap();
                let ready = ReadyInfo {
                    max_slots: 1,
                    max_ctx: 16384,
                    caps_flags: 0,
                };
                conn.write_frame(&ZkipFrame::new(0, 0, ZkipMessage::Ready(ready)))
                    .await
                    .unwrap();
                while let Ok(frame) = conn.read_frame().await {
                    let id = frame.req_id;
                    match frame.message {
                        ZkipMessage::Add(req) => {
                            events.send((index, id, "add")).unwrap();
                            if req.prompt_ids == [99] {
                                break;
                            }
                        }
                        ZkipMessage::Cancel => {
                            events.send((index, id, "cancel")).unwrap();
                            drain.notified().await;
                            let err = ZkipMessage::Err {
                                code: 499,
                                message: "cancelled".into(),
                            };
                            conn.write_frame(&ZkipFrame::new(id, 0, err)).await.unwrap();
                        }
                        ZkipMessage::Quit => break,
                        _ => panic!("unexpected frame"),
                    }
                }
            });
            EngineHandle::connect_uds(path, None, Duration::from_secs(2)).await
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum QueueMode {
    Native,
    Replica,
}

enum QueueEvent {
    Add {
        child: usize,
        conn: usize,
        req: u64,
    },
    Cancel {
        child: usize,
        conn: usize,
        req: u64,
        ack: tokio::sync::oneshot::Sender<()>,
    },
    Drained {
        child: usize,
        conn: usize,
        req: u64,
    },
}

struct QueueFactory {
    mode: QueueMode,
    events: tokio::sync::mpsc::UnboundedSender<QueueEvent>,
    loads: AtomicUsize,
}

impl EngineFactory for QueueFactory {
    fn load<'a>(
        &'a self,
        _entry: &'a ModelPoolEntry,
    ) -> Pin<Box<dyn Future<Output = WorkerResult<EngineHandle>> + Send + 'a>> {
        let index = self.loads.fetch_add(1, Ordering::Relaxed);
        let mode = self.mode;
        let events = self.events.clone();
        Box::pin(async move {
            let tag = match mode {
                QueueMode::Native => "native",
                QueueMode::Replica => "replica",
            };
            let path = std::env::temp_dir().join(format!(
                "m2b_{}_{}_{}.sock",
                std::process::id(),
                tag,
                index
            ));
            let server = ZkipServer::bind_path(&path).unwrap();
            // A native pair is two dispatch connections into one process; replicas are separate.
            let connections = if mode == QueueMode::Native { 2 } else { 1 };
            tokio::spawn(async move {
                for conn_idx in 0..connections {
                    let conn = server.accept().await.unwrap();
                    let events = events.clone();
                    tokio::spawn(serve_queue_conn(conn, index, conn_idx, connections, events));
                }
            });
            EngineHandle::connect_uds(path, None, Duration::from_secs(3)).await
        })
    }
}

async fn serve_queue_conn(
    mut conn: zako_ipc::ZkipConn,
    child: usize,
    conn_idx: usize,
    connections: usize,
    events: tokio::sync::mpsc::UnboundedSender<QueueEvent>,
) {
    let paired = connections == 2;
    let ready = ReadyInfo {
        max_slots: if paired { 2 } else { 1 },
        max_ctx: 16384,
        caps_flags: if paired { 256 } else { 0 },
    };
    conn.write_frame(&ZkipFrame::new(0, 0, ZkipMessage::Ready(ready)))
        .await
        .unwrap();
    let mut active: Option<u64> = None;
    loop {
        let frame = match conn.read_frame().await {
            Ok(frame) => frame,
            Err(_) => break,
        };
        match frame.message {
            ZkipMessage::Add(_) => {
                assert!(
                    active.is_none(),
                    "overlapping Add on one dispatch connection"
                );
                active = Some(frame.req_id);
                events
                    .send(QueueEvent::Add {
                        child,
                        conn: conn_idx,
                        req: frame.req_id,
                    })
                    .unwrap();
                conn.write_frame(&ZkipFrame::new(frame.req_id, 0, ZkipMessage::Tok(vec![7])))
                    .await
                    .unwrap();
            }
            ZkipMessage::Cancel => {
                assert_eq!(
                    active.take(),
                    Some(frame.req_id),
                    "cancel for a non-active request"
                );
                let (ack, drained) = tokio::sync::oneshot::channel();
                events
                    .send(QueueEvent::Cancel {
                        child,
                        conn: conn_idx,
                        req: frame.req_id,
                        ack,
                    })
                    .unwrap();
                drained.await.unwrap();
                conn.write_frame(&ZkipFrame::new(
                    frame.req_id,
                    0,
                    ZkipMessage::Err {
                        code: 499,
                        message: "cancelled".into(),
                    },
                ))
                .await
                .unwrap();
                events
                    .send(QueueEvent::Drained {
                        child,
                        conn: conn_idx,
                        req: frame.req_id,
                    })
                    .unwrap();
            }
            ZkipMessage::Quit => break,
            other => panic!("unexpected frame: {:?}", other.opcode()),
        }
    }
}

async fn next_queue_event(
    events: &mut tokio::sync::mpsc::UnboundedReceiver<QueueEvent>,
) -> QueueEvent {
    tokio::time::timeout(Duration::from_secs(2), events.recv())
        .await
        .expect("timed out waiting for engine event")
        .expect("engine event channel closed")
}

async fn wait_add(
    events: &mut tokio::sync::mpsc::UnboundedReceiver<QueueEvent>,
    req: u64,
) -> (usize, usize) {
    loop {
        if let QueueEvent::Add {
            child,
            conn,
            req: seen,
        } = next_queue_event(events).await
        {
            assert_eq!(seen, req, "unexpected request admitted before {req}");
            return (child, conn);
        }
    }
}

async fn wait_cancel(
    events: &mut tokio::sync::mpsc::UnboundedReceiver<QueueEvent>,
    req: u64,
) -> (usize, usize, tokio::sync::oneshot::Sender<()>) {
    loop {
        if let QueueEvent::Cancel {
            child,
            conn,
            req: seen,
            ack,
        } = next_queue_event(events).await
        {
            assert_eq!(seen, req, "unexpected request cancelled before {req}");
            return (child, conn, ack);
        }
    }
}

async fn wait_drained(
    events: &mut tokio::sync::mpsc::UnboundedReceiver<QueueEvent>,
    req: u64,
) -> (usize, usize) {
    loop {
        if let QueueEvent::Drained {
            child,
            conn,
            req: seen,
        } = next_queue_event(events).await
        {
            assert_eq!(seen, req);
            return (child, conn);
        }
    }
}

async fn run_m2b_mode(mode: QueueMode) {
    match mode {
        QueueMode::Native => {
            std::env::set_var("ZAKO_QWEN4_NATIVE_BATCH", "1");
            std::env::remove_var("ZAKO_QWEN4_REPLICAS");
        }
        QueueMode::Replica => {
            std::env::remove_var("ZAKO_QWEN4_NATIVE_BATCH");
            std::env::set_var("ZAKO_QWEN4_REPLICAS", "2");
        }
    }
    let id = "qwen4-35b-a3b";
    let mut entry = make_entry(id, 10.0, true, 24, false, false);
    entry.engine = Some(PathBuf::from(format!(
        "{}/zako-core",
        std::env::temp_dir().display()
    )));
    entry.max_seq = 16384;
    entry.extra_args.clear();
    let per_slot = entry.estimated_memory_gib(1);
    let (events, mut events_rx) = tokio::sync::mpsc::unbounded_channel();
    let factory = Arc::new(QueueFactory {
        mode,
        events,
        loads: AtomicUsize::new(0),
    });
    let pool = ModelPool::new(per_slot * 3.0, None, vec![entry], factory);
    let (_, handle) = pool.acquire(id, false, false).await.unwrap();

    let (a_req, mut a_rx) = handle.generate_stream(stream_request()).await.unwrap();
    let (b_req, mut b_rx) = handle.generate_stream(stream_request()).await.unwrap();
    let a_endpoint = wait_add(&mut events_rx, a_req).await;
    let b_endpoint = wait_add(&mut events_rx, b_req).await;
    assert_ne!(
        a_endpoint, b_endpoint,
        "A and B must use different dispatch connections"
    );
    assert!(matches!(
        a_rx.recv().await,
        Some(zako_worker::EngineEvent::Tokens { .. })
    ));

    let (c_req, mut c_rx) = handle.generate_stream(stream_request()).await.unwrap();
    tokio::task::yield_now().await;
    let (d_req, d_rx) = handle.generate_stream(stream_request()).await.unwrap();
    tokio::task::yield_now().await;
    let (e_req, mut e_rx) = handle.generate_stream(stream_request()).await.unwrap();
    tokio::task::yield_now().await;
    drop(d_rx);

    drop(a_rx);
    let a_ack = wait_cancel(&mut events_rx, a_req).await;
    assert_eq!((a_ack.0, a_ack.1), a_endpoint);
    assert!(matches!(
        b_rx.recv().await,
        Some(zako_worker::EngineEvent::Tokens { .. })
    ));
    assert!(
        tokio::time::timeout(Duration::from_millis(50), events_rx.recv())
            .await
            .is_err(),
        "queued request admitted before A's matching drain"
    );
    a_ack.2.send(()).unwrap();
    assert_eq!(wait_drained(&mut events_rx, a_req).await, a_endpoint);
    assert_eq!(wait_add(&mut events_rx, c_req).await, a_endpoint);
    assert!(matches!(
        c_rx.recv().await,
        Some(zako_worker::EngineEvent::Tokens { .. })
    ));

    drop(b_rx);
    let b_ack = wait_cancel(&mut events_rx, b_req).await;
    assert_eq!((b_ack.0, b_ack.1), b_endpoint);
    assert!(
        tokio::time::timeout(Duration::from_millis(50), events_rx.recv())
            .await
            .is_err(),
        "E admitted before B's matching drain"
    );
    b_ack.2.send(()).unwrap();
    assert_eq!(wait_drained(&mut events_rx, b_req).await, b_endpoint);
    assert_eq!(wait_add(&mut events_rx, e_req).await, b_endpoint);
    assert!(matches!(
        e_rx.recv().await,
        Some(zako_worker::EngineEvent::Tokens { .. })
    ));
    assert_ne!(d_req, e_req);

    drop(c_rx);
    let c_ack = wait_cancel(&mut events_rx, c_req).await;
    assert_eq!((c_ack.0, c_ack.1), a_endpoint);
    c_ack.2.send(()).unwrap();
    wait_drained(&mut events_rx, c_req).await;
    drop(e_rx);
    let e_ack = wait_cancel(&mut events_rx, e_req).await;
    assert_eq!((e_ack.0, e_ack.1), b_endpoint);
    e_ack.2.send(()).unwrap();
    wait_drained(&mut events_rx, e_req).await;
    pool.shutdown_all().await;
}

#[tokio::test(flavor = "current_thread")]
async fn paired_slots_queue_disconnect_and_cancel() {
    if let Ok(mode) = std::env::var("TEST_M2B_MODE") {
        match mode.as_str() {
            "native" => run_m2b_mode(QueueMode::Native).await,
            "replica" => run_m2b_mode(QueueMode::Replica).await,
            other => panic!("unknown mode {other}"),
        }
        return;
    }
    for mode in ["native", "replica"] {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "paired_slots_queue_disconnect_and_cancel"])
            .env("TEST_M2B_MODE", mode)
            .status()
            .unwrap();
        assert!(status.success(), "mode {mode} failed");
    }
}

#[tokio::test]
async fn qwen_native_dispatch() {
    use std::os::unix::fs::PermissionsExt;
    use zako_worker::{EngineEvent, SubprocessEngineFactory};

    // Run the test executable as the child so the real spawn, env and timeout paths are exercised.
    if let Ok(path) = std::env::var("TEST_QWEN_SOCKET") {
        assert_eq!(std::env::var("BW_PAGED_KV").unwrap(), "0");
        assert_eq!(std::env::var("ZAKO_BATCH_FAIR_PREFILL").unwrap(), "1");
        assert_eq!(
            std::env::var("ZAKO_BATCH_INTERACTIVE_PREFILL").unwrap(),
            "1"
        );
        assert!(std::env::var_os("ZAKO_CHUNKED_PREFILL_TOKENS").is_none());
        let args = std::env::var("TEST_QWEN_ARGS").unwrap();
        for flag in [
            "--ipc-batch",
            "--max-seq 262144",
            "--max-slots 2",
            "--mode hybrid",
        ] {
            assert!(args.contains(flag), "{args}");
        }
        let server = ZkipServer::bind_path(path).unwrap();
        let mut clients = Vec::new();
        for i in 0..2 {
            let mut conn = server.accept().await.unwrap();
            if i == 1 && args.contains("stall") {
                std::future::pending::<()>().await;
            }
            let ready = ReadyInfo {
                max_slots: 2,
                max_ctx: if i == 1 && args.contains("short") {
                    65536
                } else {
                    131072
                },
                caps_flags: if args.contains(&format!("nocap{i}")) {
                    0
                } else {
                    256
                },
            };
            conn.write_frame(&ZkipFrame::new(0, 0, ZkipMessage::Ready(ready)))
                .await
                .unwrap();
            clients.push(conn);
        }
        for conn in &mut clients {
            let frame = conn.read_frame().await.unwrap();
            assert!(matches!(frame.message, ZkipMessage::Add(_)));
            conn.write_frame(&ZkipFrame::new(frame.req_id, 0, ZkipMessage::Tok(vec![1])))
                .await
                .unwrap();
        }
        return; // Simulate shared process failure with both requests in flight.
    }
    if std::env::var_os("TEST_QWEN_PARENT").is_none() {
        assert!(std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "qwen_native_dispatch"])
            .env("TEST_QWEN_PARENT", "1")
            .env("ZAKO_QWEN4_REPLICAS", "2")
            .env("ZAKO_QWEN4_NATIVE_BATCH", "1")
            .env("TEST_QWEN_BINARY", std::env::current_exe().unwrap())
            .env("ZAKO_CHUNKED_PREFILL_TOKENS", "512")
            .env("BW_PAGED_KV", "1")
            .status()
            .unwrap()
            .success());
        return;
    }
    let dir = std::env::temp_dir().join(format!("native_qwen_{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let bin = dir.join("zako-core");
    let launches = dir.join("launches");
    std::fs::write(
        &bin,
        r#"#!/bin/sh
printf '%s\n' "$$" >> "$(dirname "$0")/launches"
export TEST_QWEN_ARGS="$*" TEST_QWEN_SOCKET="$2"
exec "$TEST_QWEN_BINARY" --exact qwen_native_dispatch
"#,
    )
    .unwrap();
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o700)).unwrap();
    let id = "qwen4-35b-a3b";
    let mut entry = make_entry(id, 10.0, true, 1, false, false);
    entry.engine = Some(bin.clone());
    entry.max_seq = 131072;
    entry.mode = Some("lookup".into());
    let budget = entry.estimated_memory_gib(2);
    let factory = Arc::new(SubprocessEngineFactory::new(Duration::from_secs(1)));
    let mut other = entry.clone();
    other.supports_vision = Some(true);
    assert!(!zako_worker::build_engine_args(&bin, &other, &dir).contains(&"--ipc-batch".into()));
    other = entry.clone();
    other.max_memory_gib = Some(entry.estimated_memory_gib(1));
    let capped = ModelPool::new(budget, None, vec![other], factory.clone());
    assert!(matches!(
        capped.acquire(id, false, false).await,
        Err(WorkerError::InsufficientMemory { .. })
    ));
    assert!(!launches.exists());
    for case in ["nocap0", "nocap1", "short", "stall", "ok"] {
        entry.extra_args = vec![case.into()];
        let pool = ModelPool::new(budget, None, vec![entry.clone()], factory.clone());
        assert_eq!(
            pool.health_snapshot().await.models[0].dispatch_concurrency,
            None
        );
        let result = tokio::time::timeout(Duration::from_secs(3), pool.acquire(id, false, false))
            .await
            .unwrap();
        if case != "ok" {
            let err = result.err().expect("bad native Ready accepted").to_string();
            let expected = if case == "stall" {
                "timed out waiting"
            } else {
                "expected native batch Ready"
            };
            assert!(err.contains(expected), "{case}: {err}");
            assert_eq!(
                pool.health_snapshot().await.models[0].dispatch_concurrency,
                None
            );
            continue;
        }
        let (_, handle) = result.unwrap();
        let model = &pool.health_snapshot().await.models[0];
        assert_eq!(model.dispatch_concurrency, Some(2));
        assert_eq!(model.context_window, 131072);
        assert_eq!(model.estimated_memory_gib, budget);
        let (_, mut a) = handle.generate_stream(stream_request()).await.unwrap();
        let (_, mut b) = handle.generate_stream(stream_request()).await.unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            for rx in [&mut a, &mut b] {
                assert!(matches!(rx.recv().await, Some(EngineEvent::Tokens { .. })));
                assert!(matches!(rx.recv().await, Some(EngineEvent::Error { .. })));
            }
        })
        .await
        .unwrap();
        assert!(!handle.is_alive());
        assert_eq!(
            pool.health_snapshot().await.models[0].dispatch_concurrency,
            None
        );
        pool.shutdown_all().await;
    }
    let pids = std::fs::read_to_string(launches).unwrap();
    assert_eq!(pids.lines().count(), 5);
    for pid in pids.lines() {
        assert!(
            !std::path::Path::new(&format!("/proc/{pid}")).exists(),
            "child {pid} survived"
        );
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn qwen_replica_dispatch() {
    // Isolate the worker opt-in from every other pool constructed by the test harness.
    if std::env::var("ZAKO_QWEN4_REPLICAS").as_deref() != Ok("2") {
        assert!(std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "qwen_replica_dispatch"])
            .env("ZAKO_QWEN4_REPLICAS", "2")
            .status()
            .unwrap()
            .success());
        return;
    }
    tokio::time::timeout(Duration::from_secs(5), async {
        let id = "qwen4-35b-a3b";
        let entry = make_entry(id, 10.0, true, 24, false, false);
        let one = entry.estimated_memory_gib(1);
        let mut capped = entry.clone();
        capped.max_memory_gib = Some(one / 2.0);
        let idle = make_entry("idle", 15.0, false, 1, false, false);
        let factory = Arc::new(MockEngineFactory::new(vec![]));
        let pool = ModelPool::new(one * 2.0, None, vec![idle, capped], factory.clone());
        pool.acquire("idle", false, false).await.unwrap();
        pool.release("idle").await;
        assert!(matches!(
            pool.acquire(id, false, false).await,
            Err(WorkerError::InsufficientMemory { needed_gib, budget_gib })
                if needed_gib == one && budget_gib == one / 2.0
        ));
        assert_eq!(factory.loads.load(Ordering::Relaxed), 1);
        assert_eq!(pool.health_snapshot().await.evictions, 0);
        pool.shutdown_all().await;

        for (budget, cap, fail, attempts) in [
            (one, None, false, 1),
            (one * 2.0, Some(one), false, 1),
            (one * 2.0, None, true, 2),
            (one * 2.0, None, false, 2),
        ] {
            let mut entry = entry.clone();
            entry.max_memory_gib = cap;
            let (events, mut rx) = tokio::sync::mpsc::unbounded_channel();
            let drain = Arc::new(tokio::sync::Notify::new());
            let factory = Arc::new(ReplicaFactory {
                loads: AtomicUsize::new(0),
                fail_second: fail,
                events,
                drain: drain.clone(),
            });
            let pool = ModelPool::new(budget, None, vec![entry], factory.clone());
            assert_eq!(
                pool.health_snapshot().await.models[0].dispatch_concurrency,
                None
            );
            let (_, handle) = pool.acquire(id, false, false).await.unwrap();
            assert_eq!(factory.loads.load(Ordering::Relaxed), attempts);
            let model = &pool.health_snapshot().await.models[0];
            let pair = attempts == 2 && !fail;
            assert_eq!(model.dispatch_concurrency, pair.then_some(2));
            assert_eq!(
                model.estimated_memory_gib,
                if pair { 2.0 * one } else { one }
            );
            assert_eq!(handle.ready_info().max_ctx, 16384);
            let (a, first) = handle.generate_stream(stream_request()).await.unwrap();
            let (child, request, event) = rx.recv().await.unwrap();
            assert_eq!((child, request, event), (0, a, "add"));
            if pair {
                let (b, second) = handle.generate_stream(stream_request()).await.unwrap();
                assert_eq!(rx.recv().await.unwrap(), (1 - child, b, "add"));
                drop(handle.generate_stream(stream_request()).await.unwrap());
                let (c, third) = handle.generate_stream(stream_request()).await.unwrap();
                drop(first);
                assert_eq!(rx.recv().await.unwrap(), (child, a, "cancel"));
                assert!(tokio::time::timeout(Duration::from_millis(50), rx.recv())
                    .await
                    .is_err());
                drain.notify_one();
                assert_eq!(rx.recv().await.unwrap(), (child, c, "add"));
                drop(second);
                assert_eq!(rx.recv().await.unwrap(), (1 - child, b, "cancel"));
                drain.notify_one();
                let mut crash = stream_request();
                crash.prompt_ids = vec![99];
                let (d, mut failed) = handle.generate_stream(crash).await.unwrap();
                assert_eq!(rx.recv().await.unwrap(), (1 - child, d, "add"));
                assert!(matches!(
                    failed.recv().await,
                    Some(zako_worker::EngineEvent::Error { .. })
                ));
                assert_eq!(
                    pool.health_snapshot().await.models[0].dispatch_concurrency,
                    None
                );
                drop(third);
                assert_eq!(rx.recv().await.unwrap(), (child, c, "cancel"));
                drain.notify_one();
                let (e, survivor) = handle.generate_stream(stream_request()).await.unwrap();
                assert_eq!(rx.recv().await.unwrap(), (child, e, "add"));
                drop(survivor);
                assert_eq!(rx.recv().await.unwrap(), (child, e, "cancel"));
            } else {
                drop(first);
                assert_eq!(rx.recv().await.unwrap(), (child, a, "cancel"));
            }
            drain.notify_one();
            pool.release(id).await;
            pool.shutdown_all().await;
            assert!(!handle.is_alive());
            for index in 0..attempts {
                assert!(!std::env::temp_dir()
                    .join(format!("pair_{}_{index}.sock", std::process::id()))
                    .exists());
            }
        }
        for case in 0..5 {
            let mut excluded = entry.clone();
            match case {
                0 => excluded.track = Some("lamq14".into()),
                1 => excluded.engine = Some("zako-other".into()),
                2 => excluded.supports_vision = Some(true),
                3 => excluded.supports_audio = Some(true),
                _ => excluded.model_id = "other".into(),
            }
            let factory = Arc::new(MockEngineFactory::new(vec![]));
            let model = excluded.model_id.clone();
            let pool = ModelPool::new(128.0, None, vec![excluded], factory.clone());
            pool.acquire(&model, false, false).await.unwrap();
            assert_eq!(factory.loads.load(Ordering::Relaxed), 1);
            pool.release(&model).await;
            pool.shutdown_all().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn zkip_foreign_frames_cannot_finish_generation_or_cancel_drain() {
    use zako_worker::EngineEvent;

    let path = std::env::temp_dir().join(format!("zako_isolation_{}.sock", std::process::id()));
    let server = ZkipServer::bind_path(&path).unwrap();
    let mock = async {
        let mut conn = server.accept().await.unwrap();
        let ready = ReadyInfo {
            max_slots: 1,
            max_ctx: 4096,
            caps_flags: 0,
        };
        conn.write_frame(&ZkipFrame::new(0, 0, ZkipMessage::Ready(ready)))
            .await
            .unwrap();
        let done = ZkipMessage::Done(DoneStats {
            completion_tokens: 1,
            cached_tokens: 0,
            prefill_tps: 100.0,
            decode_tps: 50.0,
            avg_accept: 1.0,
            prefix_hit_ns: 0,
            vram_mib: 0.0,
            think_loop_cuts: 0,
                });
        let err = ZkipMessage::Err {
            code: 409,
            message: "stale".into(),
        };
        let first = conn.read_frame().await.unwrap();
        assert!(matches!(first.message, ZkipMessage::Add(_)));
        for message in [ZkipMessage::Tok(vec![99]), done.clone(), err.clone()] {
            conn.write_frame(&ZkipFrame::new(999, 0, message))
                .await
                .unwrap();
        }
        // Leave a foreign header half-read when the worker switches to draining.
        use tokio::io::AsyncWriteExt;
        let mut bytes = bytes::BytesMut::new();
        zako_ipc::encode_frame(&ZkipFrame::new(999, 0, err.clone()), &mut bytes).unwrap();
        let split = zako_ipc::ZKIP_HEADER_LEN / 2;
        conn.write_frame(&ZkipFrame::new(first.req_id, 0, ZkipMessage::Tok(vec![1])))
            .await
            .unwrap();
        let mut socket = conn.into_inner();
        socket.write_all(&bytes[..split]).await.unwrap();
        let mut conn = zako_ipc::ZkipConn::new(socket);
        let cancel = conn.read_frame().await.unwrap();
        assert_eq!(cancel.req_id, first.req_id);
        assert!(matches!(cancel.message, ZkipMessage::Cancel));
        let mut socket = conn.into_inner();
        socket.write_all(&bytes[split..]).await.unwrap();
        let mut conn = zako_ipc::ZkipConn::new(socket);
        conn.write_frame(&ZkipFrame::new(999, 0, done.clone()))
            .await
            .unwrap();
        conn.write_frame(&ZkipFrame::new(first.req_id, 0, done.clone()))
            .await
            .unwrap();
        // A premature drain leaves a terminal frame ahead of the Pong.
        let ping = conn.read_frame().await.unwrap();
        assert!(matches!(ping.message, ZkipMessage::Ping(_)));
        conn.write_frame(&ZkipFrame::new(ping.req_id, 0, ZkipMessage::Pong(vec![7])))
            .await
            .unwrap();
        let second = conn.read_frame().await.unwrap();
        assert!(matches!(second.message, ZkipMessage::Add(_)));
        assert_ne!(first.req_id, second.req_id);
        conn.write_frame(&ZkipFrame::new(first.req_id, 0, err))
            .await
            .unwrap();
        conn.write_frame(&ZkipFrame::new(second.req_id, 0, ZkipMessage::Tok(vec![2])))
            .await
            .unwrap();
        conn.write_frame(&ZkipFrame::new(second.req_id, 0, done))
            .await
            .unwrap();
    };
    let worker = async {
        let handle = EngineHandle::connect_uds(&path, None, Duration::from_secs(3))
            .await
            .unwrap();
        let (_, mut rx) = handle.generate_stream(stream_request()).await.unwrap();
        assert!(
            matches!(rx.recv().await, Some(EngineEvent::Tokens { tokens, .. }) if tokens == [1])
        );
        drop(rx);
        assert_eq!(handle.ping(vec![7]).await.unwrap(), [7]);
        let (_, mut rx) = handle.generate_stream(stream_request()).await.unwrap();
        assert!(
            matches!(rx.recv().await, Some(EngineEvent::Tokens { tokens, .. }) if tokens == [2])
        );
        assert!(matches!(rx.recv().await, Some(EngineEvent::Done(_))));
        assert!(rx.recv().await.is_none());
    };
    tokio::time::timeout(Duration::from_secs(3), async { tokio::join!(mock, worker) })
        .await
        .unwrap();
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
                            think_loop_cuts: 0,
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
        .generate_stream(stream_request())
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
async fn zkip_stream_timings_emit_ordered_spans_once() {
    use zako_worker::engine::StreamPhase;
    use zako_worker::EngineEvent;

    let (path, _jh) = spawn_mock_zkip_server("timings", vec![1, 2], None);
    let handle = EngineHandle::connect_uds(path, None, Duration::from_secs(3))
        .await
        .expect("connect timings mock");
    let (req_id, mut rx) = handle
        .generate_stream(stream_request())
        .await
        .expect("start stream");
    let mut last = None;
    while let Some(event) = rx.recv().await {
        last = Some(event);
    }
    assert!(matches!(last, Some(EngineEvent::Done(_))));

    let spans = handle
        .take_stream_timings(req_id, Duration::from_secs(2))
        .await
        .expect("timings recorded");
    let phases: Vec<StreamPhase> = spans.iter().map(|span| span.phase).collect();
    assert_eq!(
        phases,
        vec![
            StreamPhase::IdleWait,
            StreamPhase::Add,
            StreamPhase::FirstToken,
            StreamPhase::Done
        ]
    );
    let mut previous_end = Duration::ZERO;
    for span in &spans {
        assert!(span.start <= span.end, "span runs backwards: {span:?}");
        assert!(
            span.start >= previous_end,
            "spans overlap or reorder: {spans:?}"
        );
        previous_end = span.end;
    }
    assert!(
        handle
            .take_stream_timings(req_id, Duration::from_millis(50))
            .await
            .is_none(),
        "timings must be readable exactly once"
    );
}

#[tokio::test]
async fn zkip_cancel_records_no_completion_span() {
    use zako_worker::engine::StreamPhase;

    let started = Arc::new(tokio::sync::Notify::new());
    let (path, _jh) = spawn_mock_zkip_server("cancel_timings", vec![1], Some(started.clone()));
    let handle = EngineHandle::connect_uds(path, None, Duration::from_secs(3))
        .await
        .expect("connect cancel timings mock");
    let (req_id, rx) = handle
        .generate_stream(stream_request())
        .await
        .expect("start stream");
    started.notified().await;
    drop(rx);

    let spans = handle
        .take_stream_timings(req_id, Duration::from_secs(3))
        .await
        .expect("timings recorded after cancel");
    let phases: Vec<StreamPhase> = spans.iter().map(|span| span.phase).collect();
    assert_eq!(phases, vec![StreamPhase::IdleWait, StreamPhase::Add, StreamPhase::Drain]);
    assert!(
        !phases.contains(&StreamPhase::Done),
        "cancel must not report completion: {spans:?}"
    );
}

#[tokio::test]
async fn zkip_cancel_drain_holds_the_slot_until_the_terminal_ack() {
    use zako_worker::engine::StreamPhase;
    use zako_worker::EngineEvent;

    let ack = Arc::new(tokio::sync::Notify::new());
    let (path, cancel_seen, _jh) = spawn_delayed_cancel_server("ack", ack.clone());
    let handle = EngineHandle::connect_uds(path, None, Duration::from_secs(3))
        .await
        .expect("connect drain mock");

    let (cancelled_id, mut rx) = handle.generate_stream(stream_request()).await.unwrap();
    assert!(matches!(rx.recv().await, Some(EngineEvent::Tokens { tokens, .. }) if tokens == [1]));
    drop(rx);
    tokio::time::timeout(Duration::from_secs(2), cancel_seen.notified())
        .await
        .expect("cancel reached the engine");

    let (survivor_id, mut survivor) = handle.generate_stream(stream_request()).await.unwrap();
    assert_ne!(cancelled_id, survivor_id);
    assert!(
        tokio::time::timeout(Duration::from_millis(150), survivor.recv())
            .await
            .is_err(),
        "survivor reused the ZKIP slot before the cancelled request's terminal frame"
    );
    assert!(
        handle
            .take_stream_timings(cancelled_id, Duration::from_millis(50))
            .await
            .is_none(),
        "cancel timing published before the terminal frame"
    );

    ack.notify_one();
    let spans = handle
        .take_stream_timings(cancelled_id, Duration::from_secs(2))
        .await
        .expect("drain timing recorded");
    let phases: Vec<StreamPhase> = spans.iter().map(|span| span.phase).collect();
    assert_eq!(
        phases,
        vec![
            StreamPhase::IdleWait,
            StreamPhase::Add,
            StreamPhase::FirstToken,
            StreamPhase::Drain
        ]
    );
    assert!(
        matches!(survivor.recv().await, Some(EngineEvent::Tokens { tokens, .. }) if tokens == [2])
    );
    assert!(matches!(survivor.recv().await, Some(EngineEvent::Done(_))));
}

#[tokio::test]
async fn zkip_cancel_drain_failure_retires_the_engine_instead_of_reusing_it() {
    use zako_worker::engine::StreamPhase;

    let (path, cancel_seen, _jh) = spawn_cancel_hangup_server("hangup");
    let handle = EngineHandle::connect_uds(path, None, Duration::from_secs(3))
        .await
        .expect("connect hangup mock");
    let (req_id, mut rx) = handle.generate_stream(stream_request()).await.unwrap();
    assert!(rx.recv().await.is_some());
    drop(rx);
    tokio::time::timeout(Duration::from_secs(2), cancel_seen.notified())
        .await
        .expect("cancel reached the engine");

    let spans = handle
        .take_stream_timings(req_id, Duration::from_secs(2))
        .await
        .expect("drain timing recorded");
    assert!(spans.iter().any(|span| span.phase == StreamPhase::Drain));
    assert!(!handle.is_alive(), "failed drain must retire the engine");
    assert!(
        handle.generate_stream(stream_request()).await.is_err(),
        "survivor must not silently reuse an undrained connection"
    );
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


#[test]
fn gemma4_sampling_defaults_and_five_tier_think_budget_headroom() {
    let raw = r#"{
        "models": [{
            "model_id": "gemma-4-26b-a4b-it",
            "family": "gemma4-26b-a4b",
            "sampling_preset": "gemma4",
            "reasoning_effort": "high",
            "max_seq": 65536,
            "max_slots": 2
        }]
    }"#;
    let cfg: WorkerConfig = serde_json::from_str(raw).unwrap();
    let entry = &cfg.models[0];
    assert_eq!(entry.reasoning_efforts(), vec!["off", "high"]);

    let req: zako_worker::domain::types::ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "gemma-4-26b-a4b-it",
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    let sp = zako_worker::resolve_sampling(entry, &req);
    assert!((sp.temperature - 1.0).abs() < 1e-6);
    assert!((sp.top_p - 0.95).abs() < 1e-6);
    assert_eq!(sp.top_k, 64);
    assert!((sp.min_p - 0.0).abs() < 1e-6);
    assert!((sp.repetition_penalty - 1.08).abs() < 1e-6);
    assert!((sp.presence_penalty - 0.0).abs() < 1e-6);
    assert!((sp.frequency_penalty - 0.0).abs() < 1e-6);

    // 5-tier Gemma 4 mapping under large max_tokens (32768 -> headroom cap 26215)
    assert_eq!(zako_worker::resolve_think_budget(true, false, Some("off"), None, 32768), 0);
    assert_eq!(zako_worker::resolve_think_budget(true, true, Some("low"), None, 32768), 512);
    assert_eq!(zako_worker::resolve_think_budget(true, true, Some("medium"), None, 32768), 1024);
    assert_eq!(zako_worker::resolve_think_budget(true, true, Some("high"), None, 32768), 2048);
    assert_eq!(zako_worker::resolve_think_budget(true, true, Some("xhigh"), None, 32768), 26215);

    // Headroom clamp under max_tokens=4096 (4096 - max(256, 819) = 3277)
    assert_eq!(zako_worker::resolve_think_budget(true, false, Some("off"), None, 4096), 0);
    assert_eq!(zako_worker::resolve_think_budget(true, true, Some("low"), None, 4096), 512);
    assert_eq!(zako_worker::resolve_think_budget(true, true, Some("medium"), None, 4096), 1024);
    assert_eq!(zako_worker::resolve_think_budget(true, true, Some("high"), None, 4096), 2048);
    assert_eq!(zako_worker::resolve_think_budget(true, true, Some("xhigh"), None, 4096), 3277);
    assert_eq!(zako_worker::resolve_think_budget(true, true, Some("high"), Some(1000), 4096), 1000);
    assert_eq!(zako_worker::resolve_think_budget(true, true, Some("high"), Some(10000), 4096), 3277);

    // Qwen 4 tiered defaults under large max_tokens (aligned with docs/08-api-reference.md)
    assert_eq!(zako_worker::resolve_think_budget(false, false, Some("off"), None, 32768), 0);
    assert_eq!(zako_worker::resolve_think_budget(false, true, Some("low"), None, 32768), 512);
    assert_eq!(zako_worker::resolve_think_budget(false, true, Some("medium"), None, 32768), 1024);
    assert_eq!(zako_worker::resolve_think_budget(false, true, None, None, 32768), 1024);
    assert_eq!(zako_worker::resolve_think_budget(false, true, Some("high"), None, 32768), 2048);
    assert_eq!(zako_worker::resolve_think_budget(false, true, Some("xhigh"), None, 32768), 4096);
    assert_eq!(zako_worker::resolve_think_budget(false, true, Some("xhigh"), None, 65536), 4096);
    assert_eq!(zako_worker::resolve_think_budget(false, true, Some("high"), Some(1500), 32768), 1500);

    // Qwen 4 headroom clamp under max_tokens=4096 (4096 - 819 = 3277)
    assert_eq!(zako_worker::resolve_think_budget(false, true, Some("low"), None, 4096), 512);
    assert_eq!(zako_worker::resolve_think_budget(false, true, Some("medium"), None, 4096), 1024);
    assert_eq!(zako_worker::resolve_think_budget(false, true, Some("high"), None, 4096), 2048);
    assert_eq!(zako_worker::resolve_think_budget(false, true, Some("xhigh"), None, 4096), 3277);
    assert_eq!(zako_worker::resolve_think_budget(false, true, Some("high"), Some(10000), 4096), 3277);
}

struct CaptureEngineFactory {
    captured: Arc<tokio::sync::Mutex<Vec<(String, u32, zako_ipc::AddRequest)>>>,
    seq: AtomicUsize,
}

impl EngineFactory for CaptureEngineFactory {
    fn load<'a>(
        &'a self,
        entry: &'a ModelPoolEntry,
    ) -> Pin<Box<dyn Future<Output = WorkerResult<EngineHandle>> + Send + 'a>> {
        let model_id = entry.model_id.clone();
        let captured = Arc::clone(&self.captured);
        let idx = self.seq.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            let sock = std::env::temp_dir().join(format!(
                "zako_worker_cap_{}_{}.sock",
                std::process::id(),
                idx
            ));
            let _ = std::fs::remove_file(&sock);
            let server = ZkipServer::bind_path(&sock).map_err(|e| WorkerError::Engine {
                code: 500,
                message: e.to_string(),
            })?;
            tokio::spawn(async move {
                if let Ok(mut conn) = server.accept().await {
                    let _ = conn
                        .write_frame(&ZkipFrame::new(
                            0,
                            0,
                            ZkipMessage::Ready(ReadyInfo {
                                max_slots: 2,
                                max_ctx: 65536,
                                caps_flags: 0,
                            }),
                        ))
                        .await;
                    while let Ok(frame) = conn.read_frame().await {
                        if let ZkipMessage::Add(req) = frame.message {
                            captured
                                .lock()
                                .await
                                .push((model_id.clone(), frame.flags, req));
                            let rid = frame.req_id;
                            let _ = conn
                                .write_frame(&ZkipFrame::new(rid, 0, ZkipMessage::Tok(vec![2])))
                                .await;
                            let _ = conn
                                .write_frame(&ZkipFrame::new(
                                    rid,
                                    0,
                                    ZkipMessage::Done(DoneStats {
                                        completion_tokens: 1,
                                        cached_tokens: 0,
                                        prefill_tps: 100.0,
                                        decode_tps: 50.0,
                                        avg_accept: 1.0,
                                        prefix_hit_ns: 0,
                                        vram_mib: 512.0,
                                        think_loop_cuts: 0,
                                                                        }),
                                ))
                                .await;
                        }
                    }
                }
            });
            let handle = EngineHandle::connect_uds(&sock, None, Duration::from_secs(3)).await?;
            let _ = std::fs::remove_file(&sock);
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn zkip_v1_forwards_gemma4_sampling_think_budget_in_think_and_seed() {
    let captured = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let factory = Arc::new(CaptureEngineFactory {
        captured: Arc::clone(&captured),
        seq: AtomicUsize::new(0),
    });

    let mut gemma = make_entry("gemma-4-26b-a4b-it", 16.0, false, 2, false, false);
    gemma.family = Some("gemma4-26b-a4b".to_string());
    gemma.sampling_preset = Some("gemma4".to_string());
    gemma.reasoning_effort = Some("high".to_string());
    gemma.max_seq = 65536;

    let mut qwen = make_entry("qwen4-35b-a3b", 20.0, false, 2, false, false);
    qwen.sampling_preset = Some("qwen4".to_string());
    qwen.reasoning_effort = Some("high".to_string());
    qwen.max_seq = 65536;

    let pool = ModelPool::new(
        105.0,
        Some("gemma-4-26b-a4b-it".to_string()),
        vec![gemma, qwen],
        factory,
    );
    let state = AppState::new(pool, None, None, None, PathBuf::from("/dev/shm"));
    let tok1 = TokenizerWrapper::from_json_str(&test_tokenizer_json()).expect("tok1");
    let tok2 = TokenizerWrapper::from_json_str(&test_tokenizer_json()).expect("tok2");
    state.register_tokenizer("gemma-4-26b-a4b-it", tok1).await;
    state.register_tokenizer("qwen4-35b-a3b", tok2).await;
    let app = build_router(state);

    // 1. Gemma 4 request with max_tokens=4096, reasoning_effort=high, seed=123456
    let gemma_body = serde_json::json!({
        "model": "gemma-4-26b-a4b-it",
        "messages": [{"role": "user", "content": "hello world"}],
        "max_tokens": 4096,
        "reasoning_effort": "high",
        "seed": 123456,
        "stream": false
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(gemma_body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // 2. Qwen4 thinking request sets FLAG_IN_THINK and clamps think_budget under max_tokens=4096
    let qwen_body = serde_json::json!({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "hello world"}],
        "max_tokens": 4096,
        "reasoning_effort": "high",
        "stream": false
    });
    let resp2 = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(qwen_body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp2.status(), StatusCode::OK);

    let recs = captured.lock().await;
    assert_eq!(recs.len(), 2);

    let (m1, g_flags, g_req) = &recs[0];
    assert_eq!(m1, "gemma-4-26b-a4b-it");
    assert_eq!(g_flags & zako_ipc::FLAG_IN_THINK, 0);
    assert!((g_req.temperature - 1.0).abs() < 1e-6);
    assert!((g_req.top_p - 0.95).abs() < 1e-6);
    assert_eq!(g_req.top_k, 64);
    assert!((g_req.min_p - 0.0).abs() < 1e-6);
    assert!((g_req.repetition_penalty - 1.08).abs() < 1e-6);
    assert!((g_req.presence_penalty - 0.0).abs() < 1e-6);
    assert!((g_req.frequency_penalty - 0.0).abs() < 1e-6);
    assert_eq!(g_req.think_budget, 2048);
    assert_eq!(g_req.seed, 123456);

    let (m2, q_flags, q_req) = &recs[1];
    assert_eq!(m2, "qwen4-35b-a3b");
    assert_ne!(q_flags & zako_ipc::FLAG_IN_THINK, 0);
    assert_eq!(q_req.think_budget, 2048);
}

#[test]
fn lamq14_cli_args_and_logical_model_tokenizer_resolution() {
    let tmp_dir = std::env::temp_dir().join(format!(
        "zako-worker-lamq14-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let lamq_dir = tmp_dir.join("Qwen4-35B-A3B-LookAtMyQuant-14.7GB");
    std::fs::create_dir_all(&lamq_dir).unwrap();
    std::fs::write(lamq_dir.join("manifest.json"), "{}").unwrap();
    std::fs::write(lamq_dir.join("embed_packed.safetensors"), b"").unwrap();
    std::fs::write(lamq_dir.join("tokenizer.json"), "{}").unwrap();

    let raw = r#"{
        "default_model": "qwen4-35b-a3b",
        "models": [{
            "model_id": "qwen4-35b-a3b",
            "model": "qwen4-35b-a3b-lamq14",
            "track": "lamq14",
            "kv": "fp4",
            "max_seq": 131072,
            "max_slots": 1,
            "max_tokens": 32768,
            "max_memory_gib": 14,
            "vram_target_mib": 14336,
            "lazy_load": true,
            "idle_timeout_sec": 300
        }]
    }"#;
    let cfg: WorkerConfig = serde_json::from_str(raw).unwrap();
    let entry = &cfg.models[0];

    assert!(entry.is_lamq14());
    let eng = entry.resolve_engine_binary().expect("engine binary");
    assert_eq!(eng.file_name().and_then(|s| s.to_str()), Some("zako-lamq14"));

    let resolved_model = entry.resolve_model_path_in(&tmp_dir).expect("model dir");
    assert_eq!(resolved_model, lamq_dir);

    let resolved_tok = entry.resolve_tokenizer_path_in(&tmp_dir).expect("tokenizer dir");
    assert_eq!(resolved_tok, lamq_dir);

    let sock = tmp_dir.join("lamq.sock");
    let args = zako_worker::build_engine_args_in(&eng, entry, &sock, &tmp_dir);
    assert!(args.contains(&"--model-dir".to_string()));
    assert!(args.contains(&lamq_dir.to_string_lossy().to_string()));
    assert!(args.contains(&"--kv".to_string()));
    assert!(args.contains(&"fp4".to_string()));
    assert!(args.contains(&"--vram-target-mib".to_string()));
    assert!(args.contains(&"14336".to_string()));
    assert!(args.contains(&"--ipc-uds".to_string()));
    assert!(!args.contains(&"--model".to_string()));
    assert!(!args.contains(&"--mode".to_string()));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn qwen4_sampling_defaults_match_thinking_and_non_thinking_presets() {
    let raw = r#"{
        "default_model": "qwen4-35b-a3b",
        "models": [{
            "model_id": "qwen4-35b-a3b",
            "track": "gb10",
            "engine": "/bin/true",
            "model": "/tmp/qwen4.q4iq",
            "sampling_preset": "qwen4",
            "max_seq": 131072,
            "max_slots": 8
        }]
    }"#;
    let cfg: WorkerConfig = serde_json::from_str(raw).unwrap();
    let entry = &cfg.models[0];

    let req: zako_worker::domain::types::ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    let think_sp = zako_worker::resolve_sampling_for_mode(entry, &req, true);
    assert!((think_sp.temperature - 1.0).abs() < 1e-6);
    assert!((think_sp.think_temperature - 1.0).abs() < 1e-6);
    assert!((think_sp.top_p - 0.95).abs() < 1e-6);
    assert_eq!(think_sp.top_k, 20);
    assert!((think_sp.min_p - 0.0).abs() < 1e-6);
    assert!((think_sp.presence_penalty - 0.0).abs() < 1e-6);
    assert!((think_sp.repetition_penalty - 1.0).abs() < 1e-6);

    let non_think_sp = zako_worker::resolve_sampling_for_mode(entry, &req, false);
    assert!((non_think_sp.temperature - 0.7).abs() < 1e-6);
    assert!((non_think_sp.think_temperature - 0.7).abs() < 1e-6);
    assert!((non_think_sp.top_p - 0.80).abs() < 1e-6);
    assert_eq!(non_think_sp.top_k, 20);
    assert!((non_think_sp.presence_penalty - 1.5).abs() < 1e-6);
    assert!((non_think_sp.repetition_penalty - 1.0).abs() < 1e-6);

    // Explicit temperature=0 preserves 0-DIFF greedy (presence_penalty stays 0.0)
    let greedy_req: zako_worker::domain::types::ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "qwen4-35b-a3b",
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    let greedy_sp = zako_worker::resolve_sampling_for_mode(entry, &greedy_req, false);
    assert!((greedy_sp.temperature - 0.0).abs() < 1e-6);
    assert!((greedy_sp.presence_penalty - 0.0).abs() < 1e-6);
}


#[test]
fn wave2_xml_schema_indentation_gemma4_and_think_budget_regressions() {
    use zako_worker::http::resolve_think_budget;

    // 1. Explicit think_budget = Some(0) stays 0, and small max_tokens <= 256 is clamped.
    assert_eq!(resolve_think_budget(false, true, Some("high"), Some(0), 4096), 0);
    assert_eq!(resolve_think_budget(false, true, Some("high"), None, 128), 103);
    // Monotonicity across the old 256->257 cliff:
    assert!(resolve_think_budget(false, true, Some("high"), None, 256) <= resolve_think_budget(false, true, Some("high"), None, 257));

    // 2. Schema-aware XML tool parser preserves string types & code indentation & embedded tags.
    let tools = vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "write_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": { "type": "string" },
                    "id": { "type": "string" },
                    "count": { "type": "integer" }
                }
            }
        }
    })];
    let raw = "<tool_call>\n<function=write_file>\n<parameter=code>\n    def f():\n        return '</parameter>'\n</parameter>\n<parameter=id>\n007\n</parameter>\n<parameter=count>\n42\n</parameter>\n</function>\n</tool_call>";
    let mut parser = ReasoningToolParser::new(false, true).with_tool_schemas(Some(&tools));
    let mut out = parser.push(raw);
    let tail = parser.finish();
    out.tool_calls.extend(tail.tool_calls);
    assert_eq!(out.tool_calls.len(), 1);
    let args: serde_json::Value =
        serde_json::from_str(out.tool_calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args["code"], "    def f():\n        return '</parameter>'");
    assert_eq!(args["id"], "007");
    assert_eq!(args["count"], 42);

    // 3. Gemma 4 native <|tool_call>call:fn{...}<tool_call|> parsing.
    let gemma_out = ReasoningToolParser::parse_complete(
        "<|tool_call>call:list_dir{path:<|\"|>/tmp<|\"|>,limit:5}<tool_call|>",
        false,
        true,
    );
    assert_eq!(gemma_out.tool_calls.len(), 1);
    assert_eq!(gemma_out.tool_calls[0]["function"]["name"], "list_dir");
    let gargs: serde_json::Value =
        serde_json::from_str(gemma_out.tool_calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(gargs["path"], "/tmp");
    assert_eq!(gargs["limit"], 5);

    // 4. Truncated unclosed <tool_call> at EOF does not emit a fake tool_call.
    let trunc = ReasoningToolParser::parse_complete(
        "<tool_call>\n<function=write_file>\n<parameter=code>\npartial",
        false,
        true,
    );
    assert!(trunc.tool_calls.is_empty());
}


#[test]
fn prune_historical_reasoning_default_and_opt_in() {
    use zako_worker::domain::ChatMessage;
    use zako_worker::http::prune_historical_reasoning;

    let msgs = vec![
        ChatMessage {
            role: "user".into(),
            content: serde_json::json!("hi"),
            name: None,
            tool_call_id: None,
            reasoning_content: None,
            tool_calls: None,
        },
        ChatMessage {
            role: "assistant".into(),
            content: serde_json::json!("calling tool"),
            name: None,
            tool_call_id: None,
            reasoning_content: Some("long stale thinking".into()),
            tool_calls: None,
        },
    ];
    let pruned_default = prune_historical_reasoning(&msgs, None);
    assert_eq!(pruned_default[1].reasoning_content, None);
    let mut inline_msgs = msgs.clone();
    inline_msgs[1].content = serde_json::json!("<think>stale inline</think>calling tool");
    let pruned_inline = prune_historical_reasoning(&inline_msgs, None);
    assert_eq!(pruned_inline[1].content, serde_json::json!("calling tool"));
    let pruned_false = prune_historical_reasoning(&msgs, Some(false));
    assert_eq!(pruned_false[1].reasoning_content, None);
    let kept = prune_historical_reasoning(&msgs, Some(true));
    assert_eq!(kept[1].reasoning_content.as_deref(), Some("long stale thinking"));
}
