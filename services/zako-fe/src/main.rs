use std::sync::Arc;
use zako_fe::config::FeConfig;
use zako_fe::server::{spawn_server, FeState};

#[tokio::main]
async fn main() {
    let cfg = match FeConfig::from_env_and_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    };
    let state = Arc::new(FeState::new(cfg.clone()));
    let (addr, handle) = match spawn_server(state).await {
        Ok(x) => x,
        Err(e) => {
            eprintln!("[zako-fe] failed to bind {}: {e}", cfg.listen_addr);
            std::process::exit(1);
        }
    };
    eprintln!(
        "[zako-fe] listening on http://{addr} | workers={:?} | prefill={:?} | pd_threshold={}",
        cfg.workers, cfg.prefill_workers, cfg.pd_threshold_tokens
    );
    shutdown_signal().await;
    eprintln!("[zako-fe] shutdown signal received, stopping");
    handle.abort();
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}
