use bytes::Bytes;
use http_body_util::{combinators::BoxBody, BodyExt, Full};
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
use hyper_util::rt::{TokioExecutor, TokioIo};
use serde::Serialize;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::net::TcpListener;

use crate::config::FeConfig;
use crate::router::{estimate_prompt_tokens_from_json, WorkerPool, WorkerSnapshot};
use crate::sse::SsePassThroughBody;

pub type RespBody = BoxBody<Bytes, hyper::Error>;

pub struct FeState {
    pub config: FeConfig,
    pub decode_pool: WorkerPool,
    pub prefill_pool: WorkerPool,
    pub client: Client<HttpConnector, Full<Bytes>>,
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
        Self {
            config,
            decode_pool,
            prefill_pool,
            client,
        }
    }
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    pd_threshold_tokens: usize,
    workers: Vec<WorkerSnapshot>,
    prefill_workers: Vec<WorkerSnapshot>,
}

fn json_response(status: StatusCode, body: String) -> Response<RespBody> {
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

fn is_hop_by_hop(name: &HeaderName) -> bool {
    *name == CONNECTION
        || *name == TRANSFER_ENCODING
        || *name == PROXY_AUTHENTICATE
        || *name == PROXY_AUTHORIZATION
        || *name == TE
        || *name == TRAILER
        || *name == UPGRADE
        || name.as_str().eq_ignore_ascii_case("keep-alive")
}

fn check_auth(req: &Request<Incoming>, expected: &Option<String>) -> bool {
    let Some(secret) = expected else {
        return true;
    };
    let Some(hdr) = req.headers().get(AUTHORIZATION).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    hdr.strip_prefix("Bearer ")
        .map(|tok| tok.trim() == secret.as_str())
        .unwrap_or(false)
}

async fn handle_request(
    req: Request<Incoming>,
    state: Arc<FeState>,
) -> Result<Response<RespBody>, hyper::Error> {
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let path_and_query = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| "/".to_string());

    if method == Method::GET && path == "/healthz" {
        let payload = HealthResponse {
            status: "ok",
            pd_threshold_tokens: state.config.pd_threshold_tokens,
            workers: state.decode_pool.snapshots(),
            prefill_workers: state.prefill_pool.snapshots(),
        };
        let body = serde_json::to_string(&payload).unwrap_or_else(|_| "{\"status\":\"ok\"}".into());
        return Ok(json_response(StatusCode::OK, body));
    }

    if method == Method::GET && path == "/metrics" {
        let mut out = String::new();
        for w in state.decode_pool.snapshots() {
            out.push_str(&format!(
                "zako_fe_worker_in_flight{{worker=\"{}\"}} {}\n",
                w.base_url, w.in_flight
            ));
            out.push_str(&format!(
                "zako_fe_worker_requests_total{{worker=\"{}\"}} {}\n",
                w.base_url, w.total_requests
            ));
            out.push_str(&format!(
                "zako_fe_sse_chunks_total{{worker=\"{}\"}} {}\n",
                w.base_url, w.total_sse_chunks
            ));
            out.push_str(&format!(
                "zako_fe_bytes_streamed_total{{worker=\"{}\"}} {}\n",
                w.base_url, w.total_bytes_streamed
            ));
        }
        return Ok(text_response(StatusCode::OK, out));
    }

    let is_cors_preflight = method == Method::OPTIONS;

    if !is_cors_preflight && !check_auth(&req, &state.config.api_key) {
        return Ok(json_response(
            StatusCode::UNAUTHORIZED,
            "{\"error\":{\"message\":\"invalid bearer token\"}}".into(),
        ));
    }

    let is_inference = method == Method::POST
        && matches!(
            path.as_str(),
            "/v1/chat/completions" | "/v1/completions" | "/v1/messages" | "/v1/responses"
        );

    let orig_headers = req.headers().clone();
    let collected = req.into_body().collect().await?;
    let body_bytes = collected.to_bytes();
    if body_bytes.len() > state.config.max_body_bytes {
        return Ok(json_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            "{\"error\":{\"message\":\"request body exceeds max_body_bytes\"}}".into(),
        ));
    }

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

        match state.client.request(upstream_req).await {
            Ok(upstream_resp) => {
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
                    if is_hop_by_hop(name) {
                        continue;
                    }
                    out_builder = out_builder.header(name, val);
                }
                out_builder = out_builder
                    .header("x-zako-worker", lease.base_url())
                    .header("x-zako-pd-route", pd_route_hdr);
                if is_sse {
                    out_builder = out_builder
                        .header(CACHE_CONTROL, HeaderValue::from_static("no-cache"))
                        .header("x-accel-buffering", HeaderValue::from_static("no"));
                }

                let passthrough = SsePassThroughBody::new(upstream_resp.into_body(), lease);
                return Ok(out_builder
                    .body(passthrough.boxed())
                    .expect("valid proxied response"));
            }
            Err(e) => {
                lease.worker().record_failure();
                last_err = format!("upstream {} failed: {e}", lease.base_url());
            }
        }
    }

    Ok(json_response(
        StatusCode::BAD_GATEWAY,
        format!("{{\"error\":{{\"message\":\"all upstream workers failed: {last_err}\"}}}}"),
    ))
}

/// Bind and serve on `config.listen_addr`, returning the actual bound address and join handle.
pub async fn spawn_server(
    state: Arc<FeState>,
) -> std::io::Result<(SocketAddr, tokio::task::JoinHandle<()>)> {
    let listener = TcpListener::bind(state.config.listen_addr).await?;
    let local_addr = listener.local_addr()?;

    let handle = tokio::spawn(async move {
        loop {
            let Ok((stream, _peer)) = listener.accept().await else {
                continue;
            };
            let _ = stream.set_nodelay(true);
            let io = TokioIo::new(stream);
            let st = Arc::clone(&state);
            tokio::spawn(async move {
                let svc = service_fn(move |req| handle_request(req, Arc::clone(&st)));
                let _ = http1::Builder::new()
                    .keep_alive(true)
                    .serve_connection(io, svc)
                    .await;
            });
        }
    });

    Ok((local_addr, handle))
}
