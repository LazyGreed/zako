use std::sync::Arc;
use std::time::Duration;
use zako_fe::config::FeConfig;
use std::sync::atomic::Ordering;
use zako_fe::server::{spawn_server_with_shutdown, FeState};

#[tokio::main]
async fn main() {
    let cfg = match FeConfig::from_env_and_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    };
    let state = match FeState::from_config_with_store(cfg.clone()) {
        Ok(s) => Arc::new(s),
        Err(e) => {
            eprintln!("[zako-fe] init failed: {e}");
            std::process::exit(1);
        }
    };

    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let flush_handle = if let (Some(buf), Some(store)) = (&state.usage_buffer, &state.store) {
        Some(Arc::clone(buf).spawn_periodic_flush(
            Arc::clone(store),
            Duration::from_secs(cfg.usage_flush_interval_secs.max(1)),
            shutdown_rx,
        ))
    } else {
        None
    };

    let probe_handle = if state.store.is_some() && cfg.health_probe_interval_secs > 0 {
        Some(state.cluster.spawn_health_probe_loop(
            state.client.clone(),
            Duration::from_secs(cfg.health_probe_interval_secs),
            cfg.worker_secret.clone(),
        ))
    } else {
        None
    };

    let reconcile_interval_secs: u64 = std::env::var("ZAKO_WARM_RECONCILE_INTERVAL_SECS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(60);
    let reconcile_handle = if let Some(store) = &state.store {
        if reconcile_interval_secs > 0 {
            Some(state.cluster.spawn_warm_schedule_reconciler(
                Arc::clone(store),
                state.client.clone(),
                Duration::from_secs(reconcile_interval_secs),
                cfg.worker_secret.clone(),
            ))
        } else {
            None
        }
    } else {
        None
    };

    let (addr, server_handle) = match spawn_server_with_shutdown(Arc::clone(&state), shutdown_tx.subscribe()).await {
        Ok(x) => x,
        Err(e) => {
            eprintln!("[zako-fe] failed to bind {}: {e}", cfg.listen_addr);
            std::process::exit(1);
        }
    };
    eprintln!(
        "[zako-fe] listening on http://{addr} | mode={} | workers={:?} | prefill={:?} | pd_threshold={}",
        if state.store.is_some() { "gateway" } else { "proxy" },
        cfg.workers,
        cfg.prefill_workers,
        cfg.pd_threshold_tokens
    );
    zako_fe::systemd::notify_ready();
    let watchdog_handle = zako_fe::systemd::spawn_watchdog();

    shutdown_signal().await;
    zako_fe::systemd::notify_stopping();
    if let Some(h) = watchdog_handle {
        h.abort();
    }
    eprintln!(
        "[zako-fe] shutdown signal received, pre-drain grace 2s then draining (timeout={}s)",
        cfg.drain_timeout_secs
    );
    state.draining.store(true, Ordering::SeqCst);
    tokio::time::sleep(Duration::from_secs(2)).await;
    let _ = shutdown_tx.send(true);
    let _ = server_handle.await;
    if let Some(h) = probe_handle {
        h.abort();
    }
    if let Some(h) = reconcile_handle {
        h.abort();
    }
    if let Some(h) = flush_handle {
        let _ = h.await;
    }
    if let (Some(buf), Some(store)) = (&state.usage_buffer, &state.store) {
        match buf.flush_now(store) {
            Ok(stats) => eprintln!(
                "[zako-fe] drained usage buffer: users={} keys={} models={}",
                stats.users_flushed, stats.keys_flushed, stats.models_flushed
            ),
            Err(e) => eprintln!("[zako-fe] usage buffer drain error: {e}"),
        }
    }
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
