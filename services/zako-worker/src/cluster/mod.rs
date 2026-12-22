//! Gateway cluster client: startup `/internal/cluster/register`, periodic `/internal/cluster/heartbeat`,
//! and graceful SIGTERM `/internal/cluster/drain` + `/internal/cluster/deregister`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use http::Request;
use http_body_util::{BodyExt, Full};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use serde_json::{json, Value};

use crate::domain::WORKER_SECRET_HEADER;
use crate::pool::ModelPool;
use crate::telemetry::{SystemResources, TelemetryCollector};

#[derive(Debug, Clone)]
pub struct ClusterConfig {
    pub gateway_url: Option<String>,
    pub node_name: String,
    pub node_tier: String,
    pub advertise_url: String,
    pub heartbeat_interval: Duration,
    pub worker_secret: Option<String>,
}

/// Build the JSON payload for `/internal/cluster/register` and `/internal/cluster/heartbeat`.
pub fn build_heartbeat_payload(
    node_name: &str,
    advertise_url: &str,
    node_tier: &str,
    ready: bool,
    free_slots: usize,
    max_slots: usize,
    active_requests: usize,
    models: &[String],
    model_slots: &HashMap<String, u32>,
    system_resources: &SystemResources,
) -> Value {
    json!({
        "name": node_name,
        "url": advertise_url,
        "advertise_url": advertise_url,
        "role": "decode",
        "tier": node_tier,
        "ready": ready,
        "free_slots": free_slots,
        "max_slots": max_slots,
        "active_requests": active_requests,
        "models": models,
        "model_slots": model_slots,
        "system_resources": system_resources,
    })
}

#[derive(Clone)]
pub struct ClusterClient {
    cfg: ClusterConfig,
    pool: ModelPool,
    telemetry: TelemetryCollector,
    http: Client<HttpConnector, Full<Bytes>>,
    draining: Arc<AtomicBool>,
}

impl ClusterClient {
    pub fn new(cfg: ClusterConfig, pool: ModelPool, telemetry: TelemetryCollector) -> Self {
        let mut connector = HttpConnector::new();
        connector.set_nodelay(true);
        let http = Client::builder(TokioExecutor::new()).build(connector);
        Self {
            cfg,
            pool,
            telemetry,
            http,
            draining: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.cfg
            .gateway_url
            .as_deref()
            .map(str::trim)
            .is_some_and(|u| !u.is_empty())
    }

    async fn current_payload(&self) -> Value {
        let snap = self.pool.health_snapshot().await;
        let sys = self.telemetry.snapshot();
        let is_draining = self.draining.load(Ordering::Acquire);
        let mut payload = build_heartbeat_payload(
            &self.cfg.node_name,
            &self.cfg.advertise_url,
            &self.cfg.node_tier,
            snap.ready && !is_draining,
            snap.free_slots,
            snap.max_slots,
            snap.active_requests,
            &snap.model_ids,
            &snap.model_slots,
            &sys,
        );
        if let Some(obj) = payload.as_object_mut() {
            let execution_slots: u64 = snap
                .models
                .iter()
                .map(|m| u64::from(m.execution_slots))
                .sum();
            obj.insert("execution_slots".to_string(), json!(execution_slots));
            obj.insert("model_metadata".to_string(), json!(snap.models));
            if is_draining {
                obj.insert("draining".to_string(), json!(true));
            }
        }
        payload
    }

    pub async fn send_kv_delta(&self, model_id: &str, delta: &zako_ipc::KvDelta) -> Result<(), String> {
        let payload = json!({
            "node_id": self.cfg.node_name,
            "model_id": model_id,
            "clear": delta.clear,
            "inserted": delta.inserted,
            "evicted": delta.evicted,
        });
        self.post_json("/internal/cluster/kv-delta", &payload).await
    }

    async fn post_json(&self, path: &str, payload: &Value) -> Result<(), String> {
        let Some(base) = self.cfg.gateway_url.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(());
        };
        let url = format!("{}{}", base.trim_end_matches('/'), path);
        let uri: http::Uri = url
            .parse()
            .map_err(|e| format!("invalid gateway url '{url}': {e}"))?;
        let body = serde_json::to_vec(payload)
            .map_err(|e| format!("serialize cluster payload: {e}"))?;

        let mut builder = Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json");
        if let Some(secret) = self.cfg.worker_secret.as_deref().filter(|s| !s.is_empty()) {
            builder = builder.header(WORKER_SECRET_HEADER, secret);
        }
        let req = builder
            .body(Full::new(Bytes::from(body)))
            .map_err(|e| format!("build request: {e}"))?;

        let resp = tokio::time::timeout(Duration::from_secs(5), self.http.request(req))
            .await
            .map_err(|_| format!("timeout posting {url}"))?
            .map_err(|e| format!("http error posting {url}: {e}"))?;
        let status = resp.status();
        let _ = resp.into_body().collect().await;
        if !status.is_success() {
            return Err(format!("POST {url} returned HTTP {}", status.as_u16()));
        }
        Ok(())
    }

    /// Startup registration (`POST /internal/cluster/register`).
    pub async fn register(&self) {
        if !self.is_enabled() {
            return;
        }
        let payload = self.current_payload().await;
        if let Err(e) = self.post_json("/internal/cluster/register", &payload).await {
            eprintln!("[cluster] register warning: {e}");
        }
    }

    /// Send a single heartbeat (`POST /internal/cluster/heartbeat`).
    pub async fn heartbeat(&self) {
        if !self.is_enabled() {
            return;
        }
        let payload = self.current_payload().await;
        if let Err(e) = self.post_json("/internal/cluster/heartbeat", &payload).await {
            eprintln!("[cluster] heartbeat warning: {e}");
        }
    }

    /// Spawn periodic heartbeat loop until `shutdown_rx` signals.
    pub fn spawn_heartbeat_loop(
        &self,
        mut shutdown_rx: tokio::sync::watch::Receiver<bool>,
    ) -> tokio::task::JoinHandle<()> {
        let client = self.clone();
        let interval = self.cfg.heartbeat_interval.max(Duration::from_secs(1));
        tokio::spawn(async move {
            client.register().await;
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            ticker.tick().await; // consume immediate tick
            loop {
                tokio::select! {
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    _ = ticker.tick() => {
                        client.heartbeat().await;
                    }
                }
            }
        })
    }

    /// Mark this worker draining and notify gateway via `POST /internal/cluster/drain`.
    pub async fn send_drain(&self) {
        self.draining.store(true, Ordering::Release);
        if !self.is_enabled() {
            return;
        }
        let drain_payload = json!({
            "name": self.cfg.node_name,
            "draining": true,
        });
        let _ = self.post_json("/internal/cluster/drain", &drain_payload).await;
    }

    /// Deregister this worker from the gateway via `POST /internal/cluster/deregister`.
    pub async fn send_deregister(&self) {
        if !self.is_enabled() {
            return;
        }
        let dereg_payload = json!({
            "name": self.cfg.node_name,
        });
        let _ = self
            .post_json("/internal/cluster/deregister", &dereg_payload)
            .await;
    }

    /// Graceful SIGTERM shutdown: `POST /internal/cluster/drain` then `POST /internal/cluster/deregister`.
    pub async fn drain_and_deregister(&self) {
        self.send_drain().await;
        self.send_deregister().await;
    }
}
