use bytes::Bytes;
use http_body_util::{combinators::BoxBody, BodyExt, Full, LengthLimitError, Limited};
use hyper::body::Incoming;
use hyper::header::{
    HeaderName, HeaderValue, AUTHORIZATION, CACHE_CONTROL, CONNECTION, CONTENT_LENGTH,
    CONTENT_TYPE, HOST, PROXY_AUTHENTICATE, PROXY_AUTHORIZATION, TE, TRAILER, TRANSFER_ENCODING,
    UPGRADE,
};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode, Uri};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::{TokioExecutor, TokioIo, TokioTimer};
use rand::RngCore;
use serde::Serialize;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::TcpListener;

use crate::admin::handle_admin_route_with_peer;
use crate::auth::{AuthError, Authenticator};
use crate::cluster::ClusterState;
use crate::config::FeConfig;
use crate::proxy::{
    handle_anthropic_count_tokens, handle_audio_transcription, handle_cluster_deregister, handle_cluster_kv_delta,
    handle_cluster_drain, handle_cluster_heartbeat, handle_embeddings, handle_inference,
    handle_list_models, handle_rerank,
};
use crate::router::{estimate_prompt_tokens_from_json, WorkerPool, WorkerSnapshot};
use crate::sse::SsePassThroughBody;
use crate::storage::usage::UsageBuffer;
use crate::storage::AccessStore;

pub type RespBody = BoxBody<Bytes, hyper::Error>;

const HIST_BUCKETS_SECS: &[f64] = &[
    0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0,
];

pub struct LatencyHistogram {
    buckets: [AtomicU64; 13],
    inf: AtomicU64,
    count: AtomicU64,
    sum_micros: AtomicU64,
}

impl Default for LatencyHistogram {
    fn default() -> Self {
        Self::new()
    }
}

impl LatencyHistogram {
    pub fn new() -> Self {
        Self {
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            inf: AtomicU64::new(0),
            count: AtomicU64::new(0),
            sum_micros: AtomicU64::new(0),
        }
    }

    pub fn observe(&self, d: Duration) {
        let secs = d.as_secs_f64();
        let micros = d.as_micros().min(u64::MAX as u128) as u64;
        self.count.fetch_add(1, Ordering::Relaxed);
        self.sum_micros.fetch_add(micros, Ordering::Relaxed);
        for (i, &bound) in HIST_BUCKETS_SECS.iter().enumerate() {
            if secs <= bound {
                self.buckets[i].fetch_add(1, Ordering::Relaxed);
            }
        }
        self.inf.fetch_add(1, Ordering::Relaxed);
    }

    pub fn render_prometheus(&self, out: &mut String, name: &str, help: &str) {
        out.push_str(&format!("# HELP {name} {help}\n# TYPE {name} histogram\n"));
        for (i, &bound) in HIST_BUCKETS_SECS.iter().enumerate() {
            let c = self.buckets[i].load(Ordering::Relaxed);
            out.push_str(&format!("{name}_bucket{{le=\"{bound}\"}} {c}\n"));
        }
        let inf = self.inf.load(Ordering::Relaxed);
        out.push_str(&format!("{name}_bucket{{le=\"+Inf\"}} {inf}\n"));
        let sum = self.sum_micros.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        let count = self.count.load(Ordering::Relaxed);
        out.push_str(&format!("{name}_sum {sum:.6}\n"));
        out.push_str(&format!("{name}_count {count}\n"));
    }
}

pub struct FeMetrics {
    upstream_duration: LatencyHistogram,
    upstream_ttft: LatencyHistogram,
}

impl Default for FeMetrics {
    fn default() -> Self {
        Self::new()
    }
}

impl FeMetrics {
    pub fn new() -> Self {
        Self {
            upstream_duration: LatencyHistogram::new(),
            upstream_ttft: LatencyHistogram::new(),
        }
    }

    pub fn observe_upstream_duration(&self, d: Duration) {
        self.upstream_duration.observe(d);
    }

    pub fn observe_upstream_ttft(&self, d: Duration) {
        self.upstream_ttft.observe(d);
    }

    pub fn render_prometheus(&self, out: &mut String) {
        self.upstream_duration.render_prometheus(
            out,
            "zako_fe_upstream_request_duration_seconds",
            "End-to-end upstream request duration observed by zako-fe.",
        );
        self.upstream_ttft.render_prometheus(
            out,
            "zako_fe_upstream_ttft_seconds",
            "Time to first upstream response chunk/headers observed by zako-fe.",
        );
    }
}

pub struct FeState {
    pub config: FeConfig,
    pub decode_pool: WorkerPool,
    pub prefill_pool: WorkerPool,
    pub cluster: ClusterState,
    pub store: Option<Arc<AccessStore>>,
    pub auth: Option<Arc<Authenticator>>,
    pub usage_buffer: Option<Arc<UsageBuffer>>,
    pub request_log: Arc<crate::storage::request_log::RequestLogTracker>,
    session_secret: Vec<u8>,
    pub client: Client<HttpConnector, Full<Bytes>>,
    pub draining: AtomicBool,
    pub active_connections: AtomicUsize,
    pub metrics: Arc<FeMetrics>,
    pub memory: Option<Arc<zako_mem::MemoryRegistry>>,
}

impl FeState {
    pub fn new(config: FeConfig) -> Self {
        let mut connector = HttpConnector::new();
        connector.set_nodelay(true);
        connector.set_connect_timeout(Some(config.connect_timeout));
        let client = Client::builder(TokioExecutor::new())
            .pool_max_idle_per_host(64)
            .build(connector);
        let decode_pool = WorkerPool::new(&config.workers);
        let prefill_pool = WorkerPool::new(&config.prefill_workers);
        let cluster = ClusterState::new(&config.workers, &config.prefill_workers);
        let mut session_cfg = crate::cluster::SessionConfig::from_env();
        session_cfg.ttl = Duration::from_secs(config.session_ttl_secs);
        session_cfg.max_active_sessions = config.max_active_sessions;
        session_cfg.queue_timeout = Duration::from_millis(config.session_queue_timeout_ms);
        session_cfg.hit_rate_threshold = config.prefix_hit_rate_min;
        cluster.set_session_config(session_cfg);
        let session_secret = derive_session_secret(&config);
        let memory = config
            .mem_dir
            .as_ref()
            .map(|dir| Arc::new(zako_mem::MemoryRegistry::open(dir, config.mem_default_budget_bytes)));

        Self {
            config,
            decode_pool,
            prefill_pool,
            cluster,
            store: None,
            auth: None,
            usage_buffer: None,
            request_log: Arc::new(crate::storage::request_log::RequestLogTracker::new(None)),
            session_secret,
            client,
            draining: AtomicBool::new(false),
            active_connections: AtomicUsize::new(0),
            metrics: Arc::new(FeMetrics::new()),
            memory,
        }
    }

    pub fn from_config_with_store(config: FeConfig) -> Result<Self, String> {
        let mut state = Self::new(config.clone());
        if let Some(ref db_path) = config.access_db_path {
            let store = Arc::new(
                AccessStore::open(db_path)
                    .map_err(|e| format!("failed to open access db {}: {e}", db_path.display()))?,
            );
            if let Ok(policies) = store.list_node_policies() {
                state.cluster.apply_node_policies(&policies);
            }
            if let Ok(groups) = store.list_routing_groups() {
                state.cluster.apply_routing_groups(&groups);
            }
            let usage_buffer = Arc::new(UsageBuffer::new());
            let secret = if config.session_secret.is_some() {
                state.session_secret.clone()
            } else if let Ok(Some(saved)) = store
                .get_setting("_session_secret")
                .ok()
                .flatten()
                .map(|s| Ok::<Option<String>, String>(Some(s)))
                .unwrap_or_else(|| store.get_setting("session_secret").map_err(|e| e.to_string()))
            {
                saved.into_bytes()
            } else {
                let hex: String = state.session_secret.iter().map(|b| format!("{b:02x}")).collect();
                if let Err(e) = store.set_setting("_session_secret", &hex) { eprintln!("[zako-fe] warning: failed to persist _session_secret: {e}"); }
                hex.into_bytes()
            };
            let auth = Arc::new(Authenticator::new(
                Arc::clone(&store),
                secret.clone(),
                config.worker_secret.clone(),
                Some(Arc::clone(&usage_buffer)),
            ));
            state.session_secret = secret;
            state.request_log.set_store(Some(Arc::clone(&store)));
            state.store = Some(store);
            state.auth = Some(auth);
            state.usage_buffer = Some(usage_buffer);
        }
        Ok(state)
    }

    pub fn session_secret_bytes(&self) -> Vec<u8> {
        self.session_secret.clone()
    }
}

fn derive_session_secret(cfg: &FeConfig) -> Vec<u8> {
    if let Some(s) = &cfg.session_secret {
        return s.as_bytes().to_vec();
    }
    let mut buf = vec![0u8; 32];
    rand::thread_rng().fill_bytes(&mut buf);
    buf
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    pd_threshold_tokens: usize,
    workers: Vec<WorkerSnapshot>,
    prefill_workers: Vec<WorkerSnapshot>,
}

pub fn json_response(status: StatusCode, body: String) -> Response<RespBody> {
    Response::builder()
        .status(status)
        .header(CONTENT_TYPE, "application/json")
        .body(
            Full::new(Bytes::from(body))
                .map_err(|never| match never {})
                .boxed(),
        )
        .expect("valid json response")
}

fn text_response(status: StatusCode, body: String) -> Response<RespBody> {
    Response::builder()
        .status(status)
        .header(CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")
        .body(
            Full::new(Bytes::from(body))
                .map_err(|never| match never {})
                .boxed(),
        )
        .expect("valid text response")
}

pub fn is_hop_by_hop(name: &HeaderName) -> bool {
    *name == CONNECTION
        || *name == TRANSFER_ENCODING
        || *name == PROXY_AUTHENTICATE
        || *name == PROXY_AUTHORIZATION
        || *name == TE
        || *name == TRAILER
        || *name == UPGRADE
        || name.as_str().eq_ignore_ascii_case("keep-alive")
}


fn prom_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpsAuth {
    Authorized,
    Forbidden,
    Unauthorized,
}

fn ops_auth(req: &Request<Incoming>, state: &FeState) -> OpsAuth {
    if let Some(ref auth) = state.auth {
        if let Some(ref ws) = state.config.worker_secret {
            if let Some(hdr) = req.headers().get("x-zako-worker-secret").and_then(|v| v.to_str().ok()) {
                if crate::auth::crypto::constant_time_eq_str(hdr.trim(), ws.trim()) {
                    return OpsAuth::Authorized;
                }
            }
        }
        let reqs = crate::auth::AuthRequirements {
            require_admin: true,
            ..Default::default()
        };
        return match crate::proxy::authenticate_request(auth, req.headers(), reqs) {
            Ok(_) => OpsAuth::Authorized,
            Err(AuthError::Forbidden(_)) => OpsAuth::Forbidden,
            Err(_) => OpsAuth::Unauthorized,
        };
    }
    if check_auth(req, &state.config.api_key) {
        OpsAuth::Authorized
    } else {
        OpsAuth::Unauthorized
    }
}

fn is_api_cors_path(path: &str) -> bool {
    path.starts_with("/v1/")
        || path == "/v1"
        || path.starts_with("/v1beta/")
        || path == "/models"
        || path == "/audio/transcriptions"
}

fn apply_cors_headers(resp: &mut Response<RespBody>) {
    resp.headers_mut()
        .entry("access-control-allow-origin")
        .or_insert(HeaderValue::from_static("*"));
}

fn check_auth(req: &Request<Incoming>, expected: &Option<String>) -> bool {
    let Some(secret) = expected else {
        return true;
    };
    let Some(hdr) = req.headers().get(AUTHORIZATION).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    hdr.strip_prefix("Bearer ")
        .map(|tok| crate::auth::crypto::constant_time_eq_str(tok.trim(), secret.as_str()))
        .unwrap_or(false)
}

async fn read_limited_body<B>(
    body: B,
    max_body_bytes: usize,
) -> Result<Result<Bytes, Response<RespBody>>, hyper::Error>
where
    B: hyper::body::Body<Data = Bytes>,
    B::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
{
    match Limited::new(body, max_body_bytes).collect().await {
        Ok(collected) => Ok(Ok(collected.to_bytes())),
        Err(err) => {
            if err.downcast_ref::<LengthLimitError>().is_some() {
                return Ok(Err(json_response(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "{\"error\":{\"message\":\"request body exceeds max_body_bytes\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":\"request_too_large\"}}".into(),
                )));
            }
            match err.downcast::<hyper::Error>() {
                Ok(hyper_err) => Err(*hyper_err),
                Err(_) => Ok(Err(json_response(
                    StatusCode::BAD_REQUEST,
                    "{\"error\":{\"message\":\"failed to read request body\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":\"invalid_body\"}}".into(),
                ))),
            }
        }
    }
}

async fn handle_request(
    req: Request<Incoming>,
    state: Arc<FeState>,
    peer_ip: IpAddr,
) -> Result<Response<RespBody>, hyper::Error> {
    let path = req.uri().path().to_string();
    let mut resp = handle_request_inner(req, state, peer_ip).await?;
    if is_api_cors_path(&path) {
        apply_cors_headers(&mut resp);
    }
    Ok(resp)
}

async fn handle_request_inner(
    req: Request<Incoming>,
    state: Arc<FeState>,
    peer_ip: IpAddr,
) -> Result<Response<RespBody>, hyper::Error> {
    let method = req.method().clone();
    let uri = req.uri().clone();
    let path = uri.path().to_string();
    let path_and_query = uri
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| "/".to_string());

    if method == Method::GET && path == "/live" {
        return Ok(json_response(StatusCode::OK, r#"{"status":"alive"}"#.to_string()));
    }

    if method == Method::GET && path == "/ready" {
        let draining = state.draining.load(Ordering::Acquire);
        let status = state.cluster.status();
        let ready = !draining && status.healthy_count >= 1;
        let body = serde_json::json!({
            "status": if draining { "draining" } else if ready { "ready" } else { "degraded" },
            "draining": draining,
        })
        .to_string();
        return Ok(json_response(
            if ready { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE },
            body,
        ));
    }

    if method == Method::GET && path == "/healthz" {
        let draining = state.draining.load(Ordering::Acquire);
        let auth_configured = state.auth.is_some() || state.config.api_key.is_some();
        if auth_configured && ops_auth(&req, &state) != OpsAuth::Authorized {
            let status = state.cluster.status();
            let is_ok = !draining && (status.healthy_count >= 1 || status.node_count == 0);
            let body = serde_json::json!({
                "status": if draining { "draining" } else if is_ok { "ok" } else { "degraded" },
                "draining": draining,
                "healthy_nodes": status.healthy_count,
                "total_nodes": status.node_count,
            })
            .to_string();
            return Ok(json_response(
                if is_ok { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE },
                body,
            ));
        }
        let payload = HealthResponse {
            status: if draining { "draining" } else { "ok" },
            pd_threshold_tokens: state.config.pd_threshold_tokens,
            workers: state.decode_pool.snapshots(),
            prefill_workers: state.prefill_pool.snapshots(),
        };
        let body = serde_json::to_string(&payload).unwrap_or_else(|_| "{\"status\":\"ok\"}".into());
        return Ok(json_response(
            if draining { StatusCode::SERVICE_UNAVAILABLE } else { StatusCode::OK },
            body,
        ));
    }

    if method == Method::GET && path == "/metrics" {
        let auth_configured = state.auth.is_some() || state.config.api_key.is_some();
        if auth_configured {
            match ops_auth(&req, &state) {
                OpsAuth::Authorized => {}
                OpsAuth::Forbidden => {
                    return Ok(json_response(
                        StatusCode::FORBIDDEN,
                        r#"{"error":{"message":"admin role required","type":"auth_error","param":null,"code":"forbidden"}}"#.to_string(),
                    ));
                }
                OpsAuth::Unauthorized => {
                    return Ok(json_response(
                        StatusCode::UNAUTHORIZED,
                        r#"{"error":{"message":"unauthorized","type":"auth_error","param":null,"code":"unauthorized"}}"#.to_string(),
                    ));
                }
            }
        }
        let mut out = String::new();
        let cstatus = state.cluster.status();
        out.push_str("# HELP zako_fe_cluster_healthy_nodes Number of healthy cluster nodes.\n# TYPE zako_fe_cluster_healthy_nodes gauge\n");
        out.push_str(&format!("zako_fe_cluster_healthy_nodes {}\n", cstatus.healthy_count));
        out.push_str("# HELP zako_fe_cluster_active_requests Total active in-flight requests across cluster nodes.\n# TYPE zako_fe_cluster_active_requests gauge\n");
        out.push_str(&format!("zako_fe_cluster_active_requests {}\n", cstatus.total_active_requests));
        out.push_str("# HELP zako_fe_cluster_free_slots Total free execution slots across cluster nodes.\n# TYPE zako_fe_cluster_free_slots gauge\n");
        out.push_str(&format!("zako_fe_cluster_free_slots {}\n", cstatus.total_free_slots));
        out.push_str("# HELP zako_fe_node_active_requests Active requests per cluster node.\n# TYPE zako_fe_node_active_requests gauge\n");
        out.push_str("# HELP zako_fe_node_free_slots Free slots per cluster node.\n# TYPE zako_fe_node_free_slots gauge\n");
        out.push_str("# HELP zako_fe_node_healthy Node health status (1=healthy, 0=unhealthy).\n# TYPE zako_fe_node_healthy gauge\n");
        for n in &cstatus.nodes {
            let nm = prom_escape(&n.name);
            let rl = prom_escape(&n.role);
            out.push_str(&format!("zako_fe_node_active_requests{{node=\"{nm}\",role=\"{rl}\"}} {}\n", n.active_requests));
            out.push_str(&format!("zako_fe_node_free_slots{{node=\"{nm}\",role=\"{rl}\"}} {}\n", n.free_slots));
            out.push_str(&format!("zako_fe_node_healthy{{node=\"{nm}\",role=\"{rl}\"}} {}\n", if n.healthy { 1 } else { 0 }));
        }
        let session_metrics = state.cluster.session_metrics_snapshot();
        out.push_str("# HELP zako_fe_active_sessions Active multi-turn sessions tracked per node and model.\n# TYPE zako_fe_active_sessions gauge\n");
        out.push_str("# HELP zako_fe_session_gate_paused Whether new session admission is paused due to prefix hit-rate collapse (1=paused, 0=open).\n# TYPE zako_fe_session_gate_paused gauge\n");
        out.push_str("# HELP zako_fe_prefix_hit_ratio Rolling follow-up prefix cache hit ratio per node and model.\n# TYPE zako_fe_prefix_hit_ratio gauge\n");
        for sm in &session_metrics {
            let nm = prom_escape(&sm.node);
            let ml = prom_escape(&sm.model);
            out.push_str(&format!("zako_fe_active_sessions{{node=\"{nm}\",model=\"{ml}\"}} {}\n", sm.active_sessions));
            out.push_str(&format!("zako_fe_session_gate_paused{{node=\"{nm}\",model=\"{ml}\"}} {}\n", if sm.overload_paused { 1 } else { 0 }));
            if let Some(ratio) = sm.prefix_hit_ratio {
                out.push_str(&format!("zako_fe_prefix_hit_ratio{{node=\"{nm}\",model=\"{ml}\"}} {ratio:.6}\n"));
            }
        }
        let prefix_counts = state.cluster.prefix_block_counts();
        if !prefix_counts.is_empty() {
            out.push_str("# HELP zako_fe_node_prefix_blocks Tracked KV prefix block hashes per node.\n# TYPE zako_fe_node_prefix_blocks gauge\n");
            for (node_name, count) in &prefix_counts {
                let nm = prom_escape(node_name);
                out.push_str(&format!("zako_fe_node_prefix_blocks{{node=\"{nm}\"}} {count}\n"));
            }
        }
        out.push_str("# HELP zako_fe_worker_in_flight In-flight proxy requests per worker.\n# TYPE zako_fe_worker_in_flight gauge\n");
        out.push_str("# HELP zako_fe_worker_requests_total Total proxy requests per worker.\n# TYPE zako_fe_worker_requests_total counter\n");
        out.push_str("# HELP zako_fe_sse_chunks_total Total SSE chunks streamed per worker.\n# TYPE zako_fe_sse_chunks_total counter\n");
        out.push_str("# HELP zako_fe_bytes_streamed_total Total bytes streamed per worker.\n# TYPE zako_fe_bytes_streamed_total counter\n");
        for (pool_name, snaps) in [("decode", state.decode_pool.snapshots()), ("prefill", state.prefill_pool.snapshots())] {
            for w in snaps {
                let wu = prom_escape(&w.base_url);
                out.push_str(&format!("zako_fe_worker_in_flight{{pool=\"{pool_name}\",worker=\"{wu}\"}} {}\n", w.in_flight));
                out.push_str(&format!("zako_fe_worker_requests_total{{pool=\"{pool_name}\",worker=\"{wu}\"}} {}\n", w.total_requests));
                out.push_str(&format!("zako_fe_sse_chunks_total{{pool=\"{pool_name}\",worker=\"{wu}\"}} {}\n", w.total_sse_chunks));
                out.push_str(&format!("zako_fe_bytes_streamed_total{{pool=\"{pool_name}\",worker=\"{wu}\"}} {}\n", w.total_bytes_streamed));
            }
        }
        state.metrics.render_prometheus(&mut out);
        return Ok(text_response(StatusCode::OK, out));
    }

    let is_cors_preflight = method == Method::OPTIONS;
    if is_cors_preflight && !is_api_cors_path(&path) {
        return Ok(json_response(
            StatusCode::METHOD_NOT_ALLOWED,
            r#"{"error":{"message":"method not allowed","type":"invalid_request_error","param":null,"code":"method_not_allowed"}}"#.to_string(),
        ));
    }

    // Gateway mode (`access_store` configured): handle native `/health`, web UI, auth, admin, cluster, and translated protocol APIs.
    if state.store.is_some() {
        if is_cors_preflight {
            return Ok(Response::builder()
                .status(StatusCode::NO_CONTENT)
                .header("access-control-allow-origin", "*")
                .header("access-control-allow-methods", "GET, POST, PUT, PATCH, DELETE, OPTIONS")
                .header("access-control-allow-headers", "authorization, content-type, x-api-key, x-goog-api-key, anthropic-version, x-zako-routing-group, x-zako-session-id, x-zako-memory-id")
                .header("access-control-max-age", "86400")
                .body(Full::new(Bytes::new()).map_err(|n| match n {}).boxed())
                .expect("valid cors response"));
        }
        if method == Method::GET && (path == "/health" || path == "/v1/health") {
            let draining = state.draining.load(Ordering::Acquire);
            let status = state.cluster.status();
            let healthy_nodes = status.healthy_count;
            let total_nodes = status.node_count;
            let is_ok = !draining && (healthy_nodes >= 1 || total_nodes == 0);
            let authorized = ops_auth(&req, &state) == OpsAuth::Authorized;
            let body = if authorized {
                serde_json::json!({
                    "status": if draining { "draining" } else if is_ok { "ok" } else { "degraded" },
                    "draining": draining,
                    "role": "gateway",
                    "mode": "gateway",
                    "healthy_nodes": healthy_nodes,
                    "total_nodes": total_nodes,
                    "cluster": status,
                })
                .to_string()
            } else {
                serde_json::json!({
                    "status": if draining { "draining" } else if is_ok { "ok" } else { "degraded" },
                    "draining": draining,
                    "healthy_nodes": healthy_nodes,
                    "total_nodes": total_nodes,
                })
                .to_string()
            };
            return Ok(json_response(
                if is_ok { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE },
                body,
            ));
        }

        if method == Method::GET {
            if let Some(tok) = path.strip_prefix("/v1/pi-setup/") {
                if !tok.is_empty() && !tok.contains('/') {
                    return Ok(crate::admin::handle_consume_pi_setup(tok));
                }
            }
        }

        if method == Method::GET {
            if let Some(tok) = path.strip_prefix("/v1/invite/") {
                if !tok.is_empty() && !tok.contains('/') {
                    return Ok(crate::admin::invite::handle_public_invite_get(&state, tok, &uri));
                }
            }
        }

        let orig_headers = req.headers().clone();
        // Fast path for GET/HEAD UI assets without buffering body.
        if (method == Method::GET || method == Method::HEAD)
            && crate::admin::lookup_ui_asset(&path).is_some()
        {
            if let Some(resp) = crate::admin::serve_ui_asset(&state, &path, &uri, &orig_headers) {
                return Ok(resp);
            }
        }

        let body_bytes = match read_limited_body(req.into_body(), state.config.max_body_bytes).await {
            Ok(Ok(bytes)) => bytes,
            Ok(Err(resp)) => return Ok(resp),
            Err(err) => return Err(err),
        };

        if method == Method::POST {
            if let Some(tok) = path.strip_prefix("/v1/invite/") {
                if !tok.is_empty() && !tok.contains('/') {
                    return Ok(crate::admin::invite::handle_public_invite_claim(
                        &state,
                        tok,
                        &orig_headers,
                        Some(peer_ip),
                        &body_bytes,
                    ));
                }
            }
        }

        if method == Method::POST
            && (path == "/internal/cluster/heartbeat" || path == "/internal/cluster/register")
        {
            return Ok(handle_cluster_heartbeat(state, &orig_headers, &uri, body_bytes).await);
        }
        if method == Method::POST && path == "/internal/cluster/drain" {
            return Ok(handle_cluster_drain(state, &orig_headers, body_bytes).await);
        }
        if method == Method::POST && path == "/internal/cluster/deregister" {
            return Ok(handle_cluster_deregister(state, &orig_headers, body_bytes).await);
        }
        if method == Method::POST && path == "/internal/cluster/kv-delta" {
            return Ok(handle_cluster_kv_delta(state, &orig_headers, body_bytes).await);
        }
        if method == Method::GET && (path == "/v1/models" || path == "/models") {
            return Ok(handle_list_models(state, &orig_headers));
        }

        if method == Method::POST
            && (path == "/v1/audio/transcriptions" || path == "/audio/transcriptions")
        {
            return Ok(handle_audio_transcription(state, orig_headers, body_bytes).await);
        }

        if method == Method::POST && path == "/v1/messages/count_tokens" {
            return Ok(handle_anthropic_count_tokens(state, orig_headers, body_bytes).await);
        }

        if method == Method::POST && (path == "/v1/embeddings" || path == "/embeddings") {
            return Ok(handle_embeddings(state, orig_headers, body_bytes).await);
        }

        if method == Method::POST && (path == "/v1/rerank" || path == "/rerank") {
            return Ok(handle_rerank(state, orig_headers, body_bytes).await);
        }

        if let Some(mem_id) = path.strip_prefix("/v1/memory/") {
            if !mem_id.is_empty() && !mem_id.contains('/') {
                return Ok(crate::proxy::handle_memory_api(
                    state,
                    method,
                    mem_id.to_owned(),
                    orig_headers,
                    body_bytes,
                )
                .await);
            }
        }

        if method == Method::POST
            && (matches!(
                path.as_str(),
                "/v1/chat/completions" | "/v1/completions" | "/v1/messages" | "/v1/responses" | "/v1/embeddings" | "/v1/rerank"
            ) || path.starts_with("/v1beta/models/"))
        {
            return Ok(
                handle_inference(state, method, &path, &path_and_query, orig_headers, body_bytes)
                    .await,
            );
        }

        if method == Method::POST
            && matches!(path.as_str(), "/v1/models/load" | "/admin/api/models/load")
        {
            return Ok(crate::admin::handle_v1_model_action(
                &state,
                "load",
                &path,
                &orig_headers,
                &body_bytes,
            )
            .await);
        }

        if method == Method::POST
            && matches!(path.as_str(), "/v1/models/unload" | "/admin/api/models/unload")
        {
            return Ok(crate::admin::handle_v1_model_action(
                &state,
                "unload",
                &path,
                &orig_headers,
                &body_bytes,
            )
            .await);
        }

        if method == Method::POST && path.starts_with("/admin/api/cluster/nodes/")
            && path.contains("/models/")
        {
            return Ok(crate::admin::handle_model_control(&state, &path, &orig_headers).await);
        }

        if let Some(admin_resp) = handle_admin_route_with_peer(
            state,
            &method,
            &path,
            &uri,
            &orig_headers,
            &body_bytes,
            Some(peer_ip),
        ) {
            return Ok(admin_resp);
        }

        return Ok(json_response(
            StatusCode::NOT_FOUND,
            "{\"error\":{\"message\":\"not found\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":\"not_found\"}}".into(),
        ));
    }

    // Pass-through proxy mode (no access.db configured): preserves existing `sse_proxy_test.rs` contract.
    if !is_cors_preflight && !check_auth(&req, &state.config.api_key) {
        return Ok(json_response(
            StatusCode::UNAUTHORIZED,
            "{\"error\":{\"message\":\"invalid bearer token\",\"type\":\"auth_error\",\"param\":null,\"code\":\"invalid_api_key\"}}".into(),
        ));
    }

    let is_inference = method == Method::POST
        && matches!(
            path.as_str(),
            "/v1/chat/completions" | "/v1/completions" | "/v1/messages" | "/v1/responses"
        );

    let orig_headers = req.headers().clone();
    let body_bytes = match read_limited_body(req.into_body(), state.config.max_body_bytes).await {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(resp)) => return Ok(resp),
        Err(err) => return Err(err),
    };

    let est_prompt_tokens = if is_inference {
        estimate_prompt_tokens_from_json(&body_bytes)
    } else {
        0
    };
    let use_pd_disagg = is_inference
        && est_prompt_tokens >= state.config.pd_threshold_tokens
        && !state.prefill_pool.is_empty();
    let pd_route_hdr = if use_pd_disagg {
        "prefill-disagg"
    } else {
        "local"
    };

    let mut tried: Vec<usize> = Vec::new();
    let max_attempts = state.decode_pool.len().max(1);
    let mut last_err = String::new();

    for _ in 0..max_attempts {
        let Some(lease) = state.decode_pool.acquire(&tried) else {
            break;
        };
        let worker_id = lease.worker().id;
        tried.push(worker_id);

        let target_uri: Uri = match format!("{}{}", lease.base_url(), path_and_query).parse() {
            Ok(u) => u,
            Err(e) => {
                last_err = format!("invalid upstream uri: {e}");
                continue;
            }
        };

        let mut builder = Request::builder().method(method.clone()).uri(target_uri);
        for (hdr_name, val) in &orig_headers {
            if is_hop_by_hop(hdr_name)
                || *hdr_name == HOST
                || *hdr_name == CONTENT_LENGTH
                || (state.config.api_key.is_some() && *hdr_name == AUTHORIZATION)
                || hdr_name.as_str().eq_ignore_ascii_case("x-zako-pd-route")
                || hdr_name.as_str().eq_ignore_ascii_case("x-zako-prompt-tokens-est")
                || hdr_name.as_str().eq_ignore_ascii_case("x-zako-prefill-worker")
                || hdr_name.as_str().eq_ignore_ascii_case("x-zako-memory-id")
            {
                continue;
            }
            builder = builder.header(hdr_name, val.clone());
        }
        builder = builder.header("x-zako-pd-route", pd_route_hdr);
        if is_inference {
            builder = builder.header("x-zako-prompt-tokens-est", est_prompt_tokens.to_string());
        }
        if use_pd_disagg {
            if let Some(pf) = state.prefill_pool.acquire(&[]) {
                builder = builder.header("x-zako-prefill-worker", pf.base_url());
            }
        }

        let upstream_req = match builder.body(Full::new(body_bytes.clone())) {
            Ok(r) => r,
            Err(e) => {
                last_err = format!("failed to build upstream request: {e}");
                continue;
            }
        };

        let upstream_started = Instant::now();
        let upstream_timeout = Duration::from_secs(state.config.upstream_timeout_secs.max(1));
        let upstream_res = tokio::time::timeout(upstream_timeout, state.client.request(upstream_req)).await;
        match upstream_res {
            Ok(Ok(upstream_resp)) => {
                lease.worker().record_success();
                let status = upstream_resp.status();
                let resp_headers = upstream_resp.headers().clone();
                let is_sse = resp_headers
                    .get(CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok())
                    .map(|ct| ct.contains("text/event-stream"))
                    .unwrap_or(false);

                let mut out_builder = Response::builder().status(status);
                for (name, val) in &resp_headers {
                    if is_hop_by_hop(name)
                        || (is_sse
                            && (name == CACHE_CONTROL || name.as_str() == "x-accel-buffering"))
                    {
                        continue;
                    }
                    out_builder = out_builder.header(name, val);
                }
                out_builder = out_builder
                    .header("x-zako-worker", lease.base_url())
                    .header("x-zako-pd-route", pd_route_hdr);
                if is_sse {
                    out_builder = out_builder
                        .header(CACHE_CONTROL, HeaderValue::from_static("no-cache, no-transform"))
                        .header("x-accel-buffering", HeaderValue::from_static("no"));
                } else {
                    state.metrics.observe_upstream_ttft(upstream_started.elapsed());
                }

                let keepalive = (is_sse && state.config.sse_keepalive_secs > 0)
                    .then(|| Duration::from_secs(state.config.sse_keepalive_secs));
                let passthrough = SsePassThroughBody::new(upstream_resp.into_body(), lease)
                    .with_metrics(Arc::clone(&state.metrics), upstream_started)
                    .with_keepalive(keepalive);
                return Ok(out_builder
                    .body(passthrough.boxed())
                    .expect("valid proxied response"));
            }
            Ok(Err(e)) => {
                lease.worker().record_failure();
                last_err = format!("upstream {} failed: {e}", lease.base_url());
            }
            Err(_) => {
                lease.worker().record_failure();
                last_err = format!(
                    "upstream {} timed out after {}s",
                    lease.base_url(),
                    upstream_timeout.as_secs()
                );
            }
        }
    }

    Ok(json_response(
        StatusCode::BAD_GATEWAY,
        serde_json::json!({"error": {"message": format!("all upstream workers failed: {last_err}"), "type": "server_error", "param": null, "code": "upstream_unavailable"}}).to_string(),
    ))
}

/// Bind and serve on `config.listen_addr`, returning the actual bound address and join handle.
pub async fn spawn_server(
    state: Arc<FeState>,
) -> std::io::Result<(SocketAddr, tokio::task::JoinHandle<()>)> {
    let (_tx, rx) = tokio::sync::watch::channel(false);
    spawn_server_with_shutdown(state, rx).await
}

pub async fn spawn_server_with_shutdown(
    state: Arc<FeState>,
    mut shutdown_rx: tokio::sync::watch::Receiver<bool>,
) -> std::io::Result<(SocketAddr, tokio::task::JoinHandle<()>)> {
    let listener = TcpListener::bind(state.config.listen_addr).await?;
    let local_addr = listener.local_addr()?;
    let drain_timeout = std::time::Duration::from_secs(state.config.drain_timeout_secs.max(1));

    let handle = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = async {
                    loop {
                        match shutdown_rx.changed().await {
                            Ok(()) if *shutdown_rx.borrow() => break,
                            Ok(()) => continue,
                            Err(_) => std::future::pending::<()>().await,
                        }
                    }
                } => {
                    break;
                }
                accept_res = listener.accept() => {
                    let Ok((stream, peer)) = accept_res else {
                        continue;
                    };
                    let peer_ip = peer.ip();
                    let _ = stream.set_nodelay(true);
                    let io = TokioIo::new(stream);
                    let st = Arc::clone(&state);
                    let mut conn_shutdown_rx = shutdown_rx.clone();
                    struct ActiveConnGuard(Arc<FeState>);
                    impl Drop for ActiveConnGuard {
                        fn drop(&mut self) {
                            self.0.active_connections.fetch_sub(1, Ordering::AcqRel);
                        }
                    }
                    st.active_connections.fetch_add(1, Ordering::AcqRel);
                    tokio::spawn(async move {
                        let _guard = ActiveConnGuard(Arc::clone(&st));
                        let svc = service_fn(move |req| handle_request(req, Arc::clone(&st), peer_ip));
                        let mut conn = Box::pin(
                            http1::Builder::new()
                                .keep_alive(true)
                                .timer(TokioTimer::new())
                                .header_read_timeout(Duration::from_secs(30))
                                .serve_connection(io, svc),
                        );
                        let wait_shutdown = async {
                            loop {
                                match conn_shutdown_rx.changed().await {
                                    Ok(()) if *conn_shutdown_rx.borrow() => break,
                                    Ok(()) => continue,
                                    Err(_) => std::future::pending::<()>().await,
                                }
                            }
                        };
                        tokio::select! {
                            _ = &mut conn => {}
                            _ = wait_shutdown => {
                                conn.as_mut().graceful_shutdown();
                                let _ = tokio::time::timeout(drain_timeout, conn).await;
                            }
                        }
                    });
                }
            }
        }
        let deadline = tokio::time::Instant::now() + drain_timeout;
        while state.active_connections.load(Ordering::Acquire) > 0
            && tokio::time::Instant::now() < deadline
        {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
    });

    Ok((local_addr, handle))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn read_limited_body_enforces_max_body_bytes_with_413() {
        let ok_res = read_limited_body(Full::new(Bytes::from_static(b"hello")), 16)
            .await
            .expect("no hyper error")
            .expect("within limit");
        assert_eq!(ok_res, Bytes::from_static(b"hello"));

        let err_resp = read_limited_body(Full::new(Bytes::from(vec![b'x'; 64])), 16)
            .await
            .expect("no hyper error")
            .expect_err("over limit must return 413 response");
        assert_eq!(err_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[tokio::test]
    async fn ops_rbac_redaction_histograms_and_cors_boundaries() {
        use crate::auth::crypto::{generate_raw_api_key, hash_api_key, key_prefix};
        use crate::storage::schema::{ApiKeyRecord, UserRecord};

        let store = Arc::new(AccessStore::open_in_memory().expect("in-memory store"));
        let make_user = |id: &str, name: &str, role: &str| UserRecord {
            id: id.into(),
            username: name.into(),
            role: role.into(),
            enabled: true,
            max_ctx: Some(8192),
            max_tokens: Some(1024),
            max_rpm: Some(60),
            max_concurrent: Some(4),
            allowed_models: r#"["*"]"#.into(),
            total_requests: 0,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            created_at: 100.0,
            last_seen_at: None,
            email: None,
            password_hash: None,
            must_change_password: false,
            total_errors: 0,
            total_latency_ms: 0.0,
            max_latency_ms: 0.0,
            totp_secret: None,
            totp_enabled: false,
            totp_pending_secret: None,
            totp_last_step: -1,
        };
        store.insert_user(&make_user("u_user", "alice", "user")).unwrap();
        store.insert_user(&make_user("u_admin", "bob", "admin")).unwrap();

        let make_key = |id: &str, uid: &str| {
            let raw = generate_raw_api_key();
            store
                .insert_api_key(&ApiKeyRecord {
                    id: id.into(),
                    user_id: uid.into(),
                    name: id.into(),
                    key_hash: hash_api_key(&raw),
                    key_prefix: key_prefix(&raw),
                    enabled: true,
                    created_at: 100.0,
                    expires_at: None,
                    last_used_at: None,
                    total_requests: 0,
                    policy_json: None,
                    total_prompt_tokens: 0,
                    total_completion_tokens: 0,
                    total_errors: 0,
                    total_latency_ms: 0.0,
                    max_latency_ms: 0.0,
                })
                .unwrap();
            raw
        };
        let user_key = make_key("k_user", "u_user");
        let admin_key = make_key("k_admin", "u_admin");

        let cfg = FeConfig {
            listen_addr: "127.0.0.1:0".parse().unwrap(),
            workers: vec!["http://127.0.0.1:9999".into()],
            pd_threshold_tokens: 4096,
            ..FeConfig::default()
        };
        let mut fe = FeState::new(cfg);
        fe.cluster.apply_heartbeat(
            "secret-node-1",
            &serde_json::json!({"url": "http://192.0.2.9:8989", "ready": true, "free_slots": 4}),
            crate::cluster::unix_now_f64(),
        );
        fe.metrics.observe_upstream_duration(Duration::from_millis(120));
        fe.metrics.observe_upstream_ttft(Duration::from_millis(35));
        let secret = fe.session_secret_bytes();
        fe.auth = Some(Arc::new(Authenticator::new(
            Arc::clone(&store),
            secret,
            None,
            None,
        )));
        fe.store = Some(store);
        let state = Arc::new(fe);
        let (addr, handle) = spawn_server(state).await.unwrap();
        let client: Client<HttpConnector, Full<Bytes>> =
            Client::builder(TokioExecutor::new()).build(HttpConnector::new());

        let get_with_key = |path: &str, key: Option<&str>| {
            let mut b = Request::builder()
                .method(Method::GET)
                .uri(format!("http://{addr}{path}"));
            if let Some(k) = key {
                b = b.header(AUTHORIZATION, format!("Bearer {k}"));
            }
            b.body(Full::new(Bytes::new())).unwrap()
        };

        // /metrics: unauth -> 401, regular user -> 403, admin -> 200 with histograms
        assert_eq!(client.request(get_with_key("/metrics", None)).await.unwrap().status(), StatusCode::UNAUTHORIZED);
        assert_eq!(client.request(get_with_key("/metrics", Some(&user_key))).await.unwrap().status(), StatusCode::FORBIDDEN);
        let m_resp = client.request(get_with_key("/metrics", Some(&admin_key))).await.unwrap();
        assert_eq!(m_resp.status(), StatusCode::OK);
        let m_text = String::from_utf8(m_resp.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
        assert!(m_text.contains("zako_fe_upstream_request_duration_seconds_count 1"));
        assert!(m_text.contains("zako_fe_upstream_ttft_seconds_count 1"));
        assert!(m_text.contains("secret-node-1"));

        // /healthz & /health: unauth and regular user do NOT get topology or pd_threshold_tokens
        for path in ["/healthz", "/health"] {
            for key in [None, Some(user_key.as_str())] {
                let r = client.request(get_with_key(path, key)).await.unwrap();
                let b = String::from_utf8(r.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
                assert!(!b.contains("127.0.0.1:9999"), "{path} leaked worker url: {b}");
                assert!(!b.contains("secret-node-1"), "{path} leaked node name: {b}");
                assert!(!b.contains("pd_threshold_tokens"), "{path} leaked threshold: {b}");
            }
            let r_adm = client.request(get_with_key(path, Some(&admin_key))).await.unwrap();
            let b_adm = String::from_utf8(r_adm.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
            assert!(
                b_adm.contains("secret-node-1") || b_adm.contains("127.0.0.1:9999"),
                "{path} missing topology for admin: {b_adm}"
            );
        }

        // Outer CORS: early 404 on /v1/* still gets ACAO: *; OPTIONS on /admin/*, /auth/*, /internal/* returns 405 without ACAO
        let v1_404 = client.request(get_with_key("/v1/nonexistent", None)).await.unwrap();
        assert_eq!(v1_404.status(), StatusCode::NOT_FOUND);
        assert_eq!(v1_404.headers().get("access-control-allow-origin").and_then(|v| v.to_str().ok()), Some("*"));

        for blocked in ["/admin/api/users", "/auth/login", "/internal/cluster/heartbeat"] {
            let opt_req = Request::builder()
                .method(Method::OPTIONS)
                .uri(format!("http://{addr}{blocked}"))
                .body(Full::new(Bytes::new()))
                .unwrap();
            let opt_resp = client.request(opt_req).await.unwrap();
            assert_eq!(opt_resp.status(), StatusCode::METHOD_NOT_ALLOWED, "{blocked}");
            assert!(opt_resp.headers().get("access-control-allow-origin").is_none(), "{blocked}");
        }

        handle.abort();
    }
}
