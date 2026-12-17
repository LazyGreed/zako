use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use tokio::net::TcpListener;
use tokio::signal::unix::{signal, SignalKind};
use zako_worker::{build_router, AppState, ModelPool, SubprocessEngineFactory, WorkerConfig};

struct CliArgs {
    config: Option<PathBuf>,
    listen: SocketAddr,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut config: Option<PathBuf> = None;
    let mut listen: SocketAddr = "127.0.0.1:8989"
        .parse()
        .map_err(|e| format!("invalid default listen addr: {e}"))?;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--config" => {
                let val = args.next().ok_or("--config requires a path")?;
                config = Some(PathBuf::from(val));
            }
            "--listen" => {
                let val = args.next().ok_or("--listen requires host:port")?;
                listen = val
                    .parse()
                    .map_err(|e| format!("invalid --listen '{val}': {e}"))?;
            }
            "--help" | "-h" => {
                eprintln!("Usage: zako-worker [--config <path>] [--listen <host:port>]");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    Ok(CliArgs { config, listen })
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

    let cfg = match &cli.config {
        Some(path) => match WorkerConfig::from_json_file(path) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("zako-worker: {e}");
                std::process::exit(1);
            }
        },
        None => WorkerConfig::default(),
    };

    let worker_secret = cfg
        .worker_secret
        .clone()
        .or_else(|| std::env::var("ZAKO_WORKER_SECRET").ok().filter(|s| !s.is_empty()));

    let factory = Arc::new(SubprocessEngineFactory::new(Duration::from_secs(120)));
    let pool = ModelPool::new(
        cfg.memory_budget_gib,
        cfg.default_model,
        cfg.models,
        factory,
    );
    let state = AppState::new(
        pool.clone(),
        worker_secret,
        cfg.whisper_bin,
        cfg.whisper_model,
        cfg.shm_dir,
    );
    let app = build_router(state);

    let listener = match TcpListener::bind(cli.listen).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("zako-worker: failed to bind {}: {e}", cli.listen);
            std::process::exit(1);
        }
    };

    let _ = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await;

    pool.shutdown_all().await;
}
