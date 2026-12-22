use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use tokio::net::TcpListener;
use tokio::signal::unix::{signal, SignalKind};
use zako_worker::{
    build_router, parse_max_body_bytes, AppState, ClusterClient, ClusterConfig, ModelPool,
    SubprocessEngineFactory, TelemetryCollector, TokenizerWrapper, WorkerConfig,
    MAX_HTTP_BODY_BYTES,
};

struct CliArgs {
    config: Option<PathBuf>,
    listen: SocketAddr,
    default_model: Option<String>,
    max_memory_gib: Option<f64>,
    gateway_url: Option<String>,
    node_name: String,
    node_tier: String,
    advertise_url: String,
    heartbeat_interval: Duration,
    worker_secret: Option<String>,
    allow_unauthenticated: bool,
    max_body_bytes: usize,
}

fn env_non_empty(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn default_hostname() -> String {
    std::fs::read_to_string("/proc/sys/kernel/hostname")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "zako-worker".to_string())
}

fn parse_args() -> Result<CliArgs, String> {
    let mut config: Option<PathBuf> = env_non_empty("ZAKO_POOL_CONFIG").map(PathBuf::from);
    let mut listen_override: Option<SocketAddr> = None;
    let mut host = env_non_empty("ZAKO_HOST").unwrap_or_else(|| "127.0.0.1".to_string());
    let mut port: u16 = env_non_empty("ZAKO_PORT")
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(8989);
    let mut default_model: Option<String> = env_non_empty("ZAKO_DEFAULT_MODEL");
    let mut max_memory_gib: Option<f64> = env_non_empty("ZAKO_MAX_MEMORY_GIB")
        .and_then(|s| s.parse::<f64>().ok());
    let mut gateway_url = env_non_empty("ZAKO_GATEWAY_URL");
    let mut node_name = env_non_empty("ZAKO_NODE_NAME").unwrap_or_else(default_hostname);
    let mut node_tier = env_non_empty("ZAKO_NODE_TIER").unwrap_or_else(|| "capacity".to_string());
    let mut advertise_url = env_non_empty("ZAKO_ADVERTISE_URL");
    let mut heartbeat_secs: f64 = env_non_empty("ZAKO_HEARTBEAT_INTERVAL")
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(5.0);
    let mut worker_secret = env_non_empty("ZAKO_WORKER_SECRET");
    let mut allow_unauthenticated = env_non_empty("ZAKO_ALLOW_UNAUTHENTICATED")
        .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
    let mut max_body_bytes = match env_non_empty("ZAKO_MAX_BODY_BYTES") {
        Some(v) => parse_max_body_bytes(&v, "ZAKO_MAX_BODY_BYTES")?,
        None => MAX_HTTP_BODY_BYTES,
    };

    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let mut idx = 0usize;
    while idx < raw_args.len() {
        let arg = raw_args[idx].as_str();
        let (flag, inline_val) = match arg.split_once('=') {
            Some((k, v)) => (k, Some(v.to_string())),
            None => (arg, None),
        };
        let next_val = |i: &mut usize, inline: Option<String>, name: &str| -> Result<String, String> {
            if let Some(v) = inline {
                return Ok(v);
            }
            *i += 1;
            raw_args
                .get(*i)
                .cloned()
                .ok_or_else(|| format!("{name} requires a value"))
        };

        match flag {
            "--config" | "--pool-config" => {
                let val = next_val(&mut idx, inline_val, flag)?;
                config = Some(PathBuf::from(val));
            }
            "--listen" => {
                let val = next_val(&mut idx, inline_val, flag)?;
                listen_override = Some(
                    val.parse()
                        .map_err(|e| format!("invalid --listen '{val}': {e}"))?,
                );
            }
            "--host" => {
                host = next_val(&mut idx, inline_val, flag)?;
            }
            "--port" => {
                let val = next_val(&mut idx, inline_val, flag)?;
                port = val
                    .parse()
                    .map_err(|e| format!("invalid --port '{val}': {e}"))?;
            }
            "--default-model" => {
                default_model = Some(next_val(&mut idx, inline_val, flag)?);
            }
            "--max-memory-gib" => {
                let val = next_val(&mut idx, inline_val, flag)?;
                max_memory_gib = Some(
                    val.parse()
                        .map_err(|e| format!("invalid --max-memory-gib '{val}': {e}"))?,
                );
            }
            "--gateway-url" => {
                let val = next_val(&mut idx, inline_val, flag)?;
                gateway_url = if val.trim().is_empty() { None } else { Some(val) };
            }
            "--node-name" => {
                node_name = next_val(&mut idx, inline_val, flag)?;
            }
            "--node-tier" => {
                node_tier = next_val(&mut idx, inline_val, flag)?;
            }
            "--advertise-url" => {
                let val = next_val(&mut idx, inline_val, flag)?;
                advertise_url = if val.trim().is_empty() { None } else { Some(val) };
            }
            "--heartbeat-interval" => {
                let val = next_val(&mut idx, inline_val, flag)?;
                heartbeat_secs = val
                    .parse()
                    .map_err(|e| format!("invalid --heartbeat-interval '{val}': {e}"))?;
            }
            "--worker-secret" => {
                let val = next_val(&mut idx, inline_val, flag)?;
                worker_secret = if val.trim().is_empty() { None } else { Some(val) };
            }
            "--allow-unauthenticated" => {
                allow_unauthenticated = true;
            }
            "--max-body-bytes" => {
                let val = next_val(&mut idx, inline_val, flag)?;
                max_body_bytes = parse_max_body_bytes(&val, "--max-body-bytes")?;
            }
            "--help" | "-h" => {
                eprintln!(
                    "Usage: zako-worker [--pool-config <path>] [--host <ip>] [--port <port>] [--listen <host:port>] \
                     [--default-model <id>] [--max-memory-gib <gib>] [--gateway-url <url>] \
                     [--node-name <name>] [--node-tier <tier>] [--advertise-url <url>] \
                     [--heartbeat-interval <sec>] [--worker-secret <secret>] [--max-body-bytes <bytes>] [--allow-unauthenticated]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        idx += 1;
    }

    let listen = match listen_override {
        Some(addr) => addr,
        None => format!("{host}:{port}")
            .parse()
            .map_err(|e| format!("invalid listen addr '{host}:{port}': {e}"))?,
    };
    let advertise_url = advertise_url.unwrap_or_else(|| format!("http://{listen}"));
    let heartbeat_interval = Duration::from_secs_f64(heartbeat_secs.max(1.0));

    Ok(CliArgs {
        config,
        listen,
        default_model,
        max_memory_gib,
        gateway_url,
        node_name,
        node_tier,
        advertise_url,
        heartbeat_interval,
        worker_secret,
        allow_unauthenticated,
        max_body_bytes,
    })
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    let terminate = async {
        if let Ok(mut sigterm) = signal(SignalKind::terminate()) {
            sigterm.recv().await;
        }
    };
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

#[tokio::main]
async fn main() {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("zako-worker: {e}");
            std::process::exit(2);
        }
    };

    let mut cfg = match &cli.config {
        Some(path) => match WorkerConfig::from_json_file(path) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("zako-worker: {e}");
                std::process::exit(1);
            }
        },
        None => WorkerConfig::default(),
    };

    if let Some(dm) = cli.default_model {
        cfg.default_model = Some(dm);
    }
    if let Some(mem) = cli.max_memory_gib {
        cfg.memory_budget_gib = mem;
    }

    let worker_secret = cli.worker_secret.or_else(|| cfg.worker_secret.clone());

    // Preload tokenizers only for eager/resident models; lazy_load models load their
    // BPE vocab on first request inside AppState::get_tokenizer to avoid holding ~400 MiB
    // of idle vocab RAM at startup.
    let tokenizer_entries: Vec<(String, PathBuf)> = cfg
        .models
        .iter()
        .filter(|m| !m.lazy_load || m.resident)
        .filter_map(|m| m.resolve_tokenizer_path().map(|p| (m.model_id.clone(), p)))
        .collect();

    let factory = Arc::new(
        SubprocessEngineFactory::new(Duration::from_secs(180)).with_shm_dir(cfg.shm_dir.clone()),
    );
    let pool = ModelPool::new(
        cfg.memory_budget_gib,
        cfg.default_model,
        cfg.models,
        factory,
    );

    let telemetry = TelemetryCollector::new();
    let state = AppState::new(
        pool.clone(),
        worker_secret.clone(),
        cfg.whisper_bin,
        cfg.whisper_model,
        cfg.shm_dir,
    )
    .with_telemetry(telemetry.clone())
    .with_max_body_bytes(cli.max_body_bytes);

    for (model_id, tok_path) in tokenizer_entries {
        match TokenizerWrapper::from_path(&tok_path) {
            Ok(tok) => {
                state.register_tokenizer(&model_id, tok).await;
                eprintln!(
                    "[zako-worker] registered tokenizer for '{model_id}' from {}",
                    tok_path.display()
                );
            }
            Err(e) => {
                eprintln!(
                    "[zako-worker] warning: failed to preload tokenizer for '{model_id}' ({}): {e}",
                    tok_path.display()
                );
            }
        }
    }

    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let _telemetry_task =
        telemetry.spawn_background(Duration::from_secs(5));

    pool.preload_eager_models().await;
    let _reaper_task = pool.spawn_idle_reaper(Duration::from_secs(15), shutdown_rx.clone());

    let cluster = ClusterClient::new(
        ClusterConfig {
            gateway_url: cli.gateway_url,
            node_name: cli.node_name,
            node_tier: cli.node_tier,
            advertise_url: cli.advertise_url,
            heartbeat_interval: cli.heartbeat_interval,
            worker_secret,
        },
        pool.clone(),
        telemetry,
    );
    if state.worker_secret.as_deref().is_none_or(|s| s.trim().is_empty()) && !cli.allow_unauthenticated {
        eprintln!("zako-worker: refusing to start without ZAKO_WORKER_SECRET / --worker-secret (pass --allow-unauthenticated or ZAKO_ALLOW_UNAUTHENTICATED=1 to opt out)");
        std::process::exit(2);
    }

    let _cluster_task = if cluster.is_enabled() {
        let (kv_tx, mut kv_rx) = tokio::sync::mpsc::channel::<(String, zako_ipc::KvDelta)>(1024);
        zako_worker::engine::install_kv_delta_sender(kv_tx);
        let kv_cluster = cluster.clone();
        tokio::spawn(async move {
            while let Some((model_id, delta)) = kv_rx.recv().await {
                let _ = kv_cluster.send_kv_delta(&model_id, &delta).await;
            }
        });
        Some(cluster.spawn_heartbeat_loop(shutdown_rx.clone()))
    } else {
        None
    };

    let app = build_router(state);
    let listener = match TcpListener::bind(cli.listen).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("zako-worker: failed to bind {}: {e}", cli.listen);
            std::process::exit(1);
        }
    };
    eprintln!("[zako-worker] listening on {}", cli.listen);
    zako_worker::systemd::notify_ready();
    let watchdog_handle = zako_worker::systemd::spawn_watchdog();

    let cluster_for_sig = cluster.clone();
    let shutdown_tx_sig = shutdown_tx.clone();
    let (drain_started_tx, drain_started_rx) = tokio::sync::oneshot::channel::<()>();
    let mut drain_started_tx = Some(drain_started_tx);
    use std::future::IntoFuture;
    let serve_fut = axum::serve(listener, app).with_graceful_shutdown(async move {
        shutdown_signal().await;
        zako_worker::systemd::notify_stopping();
        let _ = shutdown_tx_sig.send(true);
        let _ = tokio::time::timeout(Duration::from_secs(3), cluster_for_sig.send_drain()).await;
        if cluster_for_sig.is_enabled() {
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
        if let Some(tx) = drain_started_tx.take() {
            let _ = tx.send(());
        }
    }).into_future();
    tokio::pin!(serve_fut);
    let mut drain_deadline: Option<std::pin::Pin<Box<tokio::time::Sleep>>> = None;
    let mut drain_rx = Some(drain_started_rx);
    loop {
        tokio::select! {
            _ = &mut serve_fut => break,
            Ok(()) = async {
                match drain_rx.as_mut() {
                    Some(rx) => rx.await,
                    None => std::future::pending().await,
                }
            } => {
                drain_rx = None;
                drain_deadline = Some(Box::pin(tokio::time::sleep(Duration::from_secs(120))));
            }
            _ = async {
                match drain_deadline.as_mut() {
                    Some(dl) => dl.await,
                    None => std::future::pending().await,
                }
            } => {
                eprintln!("[zako-worker] graceful drain timed out after 120s; forcing shutdown");
                break;
            }
        }
    }
    if let Some(h) = watchdog_handle {
        h.abort();
    }
    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), cluster.send_deregister()).await;
    pool.shutdown_all().await;
}
