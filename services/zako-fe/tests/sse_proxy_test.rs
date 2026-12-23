use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::{Frame, Incoming};
use hyper::header::CONTENT_TYPE;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::{TokioExecutor, TokioIo};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use zako_fe::config::FeConfig;
use zako_fe::server::{spawn_server, FeState};

struct ChannelStream {
    rx: mpsc::Receiver<Result<Frame<Bytes>, Infallible>>,
}

impl hyper::body::Body for ChannelStream {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        self.rx.poll_recv(cx)
    }
}

async fn spawn_mock_sse_worker(
    worker_tag: &'static str,
    tokens_per_req: usize,
    delay_ms: u64,
) -> (SocketAddr, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_clone = Arc::clone(&hits);

    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let io = TokioIo::new(stream);
            let hits_req = Arc::clone(&hits_clone);
            tokio::spawn(async move {
                let svc = service_fn(move |req: Request<Incoming>| {
                    let hits_inner = Arc::clone(&hits_req);
                    async move {
                        hits_inner.fetch_add(1, Ordering::Relaxed);
                        let pd_route = req
                            .headers()
                            .get("x-zako-pd-route")
                            .and_then(|v| v.to_str().ok())
                            .unwrap_or("missing")
                            .to_string();
                        let _ = req.into_body().collect().await;

                        let (tx, rx) = mpsc::channel(16);
                        tokio::spawn(async move {
                            for i in 0..tokens_per_req {
                                if delay_ms > 0 {
                                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                                }
                                let chunk = format!(
                                    "data: {{\"id\":\"cmpl-{worker_tag}\",\"pd_route\":\"{pd_route}\",\"choices\":[{{\"delta\":{{\"content\":\"tok{i}\"}}}}]}}\n\n"
                                );
                                if tx.send(Ok(Frame::data(Bytes::from(chunk)))).await.is_err() {
                                    return;
                                }
                            }
                            let _ = tx.send(Ok(Frame::data(Bytes::from("data: [DONE]\n\n")))).await;
                        });

                        let body = ChannelStream { rx };
                        Ok::<_, Infallible>(
                            Response::builder()
                                .status(StatusCode::OK)
                                .header(CONTENT_TYPE, "text/event-stream")
                                .header("x-mock-worker", worker_tag)
                                .body(body)
                                .unwrap(),
                        )
                    }
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    (addr, hits)
}

#[tokio::test]
async fn test_sse_streaming_c16_fanout_and_metrics() {
    let (w1_addr, w1_hits) = spawn_mock_sse_worker("w1", 8, 5).await;
    let (w2_addr, w2_hits) = spawn_mock_sse_worker("w2", 8, 5).await;

    let cfg = FeConfig {
        listen_addr: "127.0.0.1:0".parse().unwrap(),
        workers: vec![format!("http://{w1_addr}"), format!("http://{w2_addr}")],
        prefill_workers: vec!["http://127.0.0.1:9999".to_string()],
        pd_threshold_tokens: 100,
        ..FeConfig::default()
    };
    let state = Arc::new(FeState::new(cfg));
    let (fe_addr, fe_handle) = spawn_server(Arc::clone(&state)).await.unwrap();

    let client: Client<HttpConnector, Full<Bytes>> =
        Client::builder(TokioExecutor::new()).build(HttpConnector::new());

    // Launch 16 concurrent SSE streaming requests (c16)
    let mut handles = Vec::new();
    for i in 0..16 {
        let c = client.clone();
        let uri: hyper::Uri = format!("http://{fe_addr}/v1/chat/completions").parse().unwrap();
        handles.push(tokio::spawn(async move {
            let payload = format!(
                "{{\"model\":\"qwen4-35b-a3b\",\"stream\":true,\"messages\":[{{\"role\":\"user\",\"content\":\"hello {i}\"}}]}}"
            );
            let req = Request::builder()
                .method(Method::POST)
                .uri(uri)
                .header(CONTENT_TYPE, "application/json")
                .body(Full::new(Bytes::from(payload)))
                .unwrap();
            let resp = c.request(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            assert_eq!(
                resp.headers()
                    .get(CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok()),
                Some("text/event-stream")
            );
            assert_eq!(
                resp.headers()
                    .get("x-zako-pd-route")
                    .and_then(|v| v.to_str().ok()),
                Some("local")
            );
            let body = resp.into_body().collect().await.unwrap().to_bytes();
            let text = String::from_utf8(body.to_vec()).unwrap();
            assert!(text.contains("tok0"));
            assert!(text.contains("tok7"));
            assert!(text.ends_with("data: [DONE]\n\n"));
        }));
    }

    for h in handles {
        h.await.unwrap();
    }

    // Both workers should have received balanced load (16 total)
    let h1 = w1_hits.load(Ordering::Relaxed);
    let h2 = w2_hits.load(Ordering::Relaxed);
    assert_eq!(h1 + h2, 16);
    assert!(h1 >= 6 && h2 >= 6, "expected balanced c16 fanout, got w1={h1} w2={h2}");

    // Verify all WorkerLeases released (in_flight == 0)
    for snap in state.decode_pool.snapshots() {
        assert_eq!(snap.in_flight, 0);
        assert!(snap.total_sse_chunks > 0);
        assert!(snap.total_bytes_streamed > 0);
    }

    // Check /healthz and /metrics
    let health_resp = client
        .get(format!("http://{fe_addr}/healthz").parse().unwrap())
        .await
        .unwrap();
    assert_eq!(health_resp.status(), StatusCode::OK);
    let health_json = String::from_utf8(
        health_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(health_json.contains("\"status\":\"ok\""));

    let metrics_resp = client
        .get(format!("http://{fe_addr}/metrics").parse().unwrap())
        .await
        .unwrap();
    assert_eq!(metrics_resp.status(), StatusCode::OK);
    let metrics_txt = String::from_utf8(
        metrics_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(metrics_txt.contains("zako_fe_sse_chunks_total"));

    fe_handle.abort();
}

#[tokio::test]
async fn test_failover_and_pd_disagg_routing_header() {
    // Bind & immediately drop a listener to guarantee an unused closed port
    let dead_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let dead_addr = dead_listener.local_addr().unwrap();
    drop(dead_listener);

    let (live_addr, live_hits) = spawn_mock_sse_worker("live", 2, 0).await;

    let cfg = FeConfig {
        listen_addr: "127.0.0.1:0".parse().unwrap(),
        workers: vec![format!("http://{dead_addr}"), format!("http://{live_addr}")],
        prefill_workers: vec!["http://192.0.2.10:8001".to_string()],
        pd_threshold_tokens: 64,
        ..FeConfig::default()
    };
    let state = Arc::new(FeState::new(cfg));
    let (fe_addr, fe_handle) = spawn_server(Arc::clone(&state)).await.unwrap();

    let client: Client<HttpConnector, Full<Bytes>> =
        Client::builder(TokioExecutor::new()).build(HttpConnector::new());

    // Prompt > 64 tokens (> 256 chars) should trigger x-zako-pd-route: prefill-disagg
    let long_prompt = "a".repeat(600);
    let payload = format!(
        "{{\"model\":\"qwen4-35b-a3b\",\"stream\":true,\"messages\":[{{\"role\":\"user\",\"content\":\"{long_prompt}\"}}]}}"
    );
    let req = Request::builder()
        .method(Method::POST)
        .uri(format!("http://{fe_addr}/v1/chat/completions"))
        .header(CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from(payload)))
        .unwrap();
    let resp = client.request(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("x-zako-pd-route")
            .and_then(|v| v.to_str().ok()),
        Some("prefill-disagg")
    );
    let body = String::from_utf8(
        resp.into_body().collect().await.unwrap().to_bytes().to_vec(),
    )
    .unwrap();
    assert!(body.contains("\"pd_route\":\"prefill-disagg\""));
    assert_eq!(live_hits.load(Ordering::Relaxed), 1);

    fe_handle.abort();
}

async fn spawn_mock_echo_worker() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let io = TokioIo::new(stream);
            tokio::spawn(async move {
                let svc = service_fn(move |req: Request<Incoming>| async move {
                    let method = req.method().clone();
                    let path = req.uri().path().to_string();
                    let path_and_query = req
                        .uri()
                        .path_and_query()
                        .map(|pq| pq.as_str().to_string())
                        .unwrap_or_else(|| "/".to_string());
                    let headers = req.headers().clone();
                    let req_body = req
                        .into_body()
                        .collect()
                        .await
                        .map(|c| String::from_utf8_lossy(&c.to_bytes()).to_string())
                        .unwrap_or_default();

                    if method == Method::OPTIONS {
                        let origin = headers
                            .get("origin")
                            .and_then(|v| v.to_str().ok())
                            .unwrap_or("*");
                        let req_method = headers
                            .get("access-control-request-method")
                            .and_then(|v| v.to_str().ok())
                            .unwrap_or("POST");
                        let req_headers = headers
                            .get("access-control-request-headers")
                            .and_then(|v| v.to_str().ok())
                            .unwrap_or("content-type,authorization,x-api-key");
                        return Ok::<_, Infallible>(
                            Response::builder()
                                .status(StatusCode::NO_CONTENT)
                                .header("access-control-allow-origin", origin)
                                .header("access-control-allow-methods", req_method)
                                .header("access-control-allow-headers", req_headers)
                                .header("vary", "Origin")
                                .body(Full::new(Bytes::new()))
                                .unwrap(),
                        );
                    }

                    let get_hdr = |k: &str| -> String {
                        headers
                            .get(k)
                            .and_then(|v| v.to_str().ok())
                            .unwrap_or("")
                            .to_string()
                    };
                    let body = serde_json::json!({
                        "method": method.as_str(),
                        "path": path,
                        "path_and_query": path_and_query,
                        "body": req_body,
                        "x_api_key": get_hdr("x-api-key"),
                        "x_goog_api_key": get_hdr("x-goog-api-key"),
                        "anthropic_version": get_hdr("anthropic-version"),
                        "authorization": get_hdr("authorization"),
                        "origin": get_hdr("origin"),
                        "accept": get_hdr("accept"),
                        "x_forwarded_for": get_hdr("x-forwarded-for"),
                        "content_type": get_hdr("content-type"),
                        "x_zako_worker_secret": get_hdr("x-zako-worker-secret"),
                        "x_admin_key": get_hdr("x-admin-key"),
                    })
                    .to_string();

                    Ok::<_, Infallible>(
                        Response::builder()
                            .status(StatusCode::OK)
                            .header(CONTENT_TYPE, "application/json")
                            .header("access-control-allow-origin", "https://example.com")
                            .header("vary", "Origin")
                            .body(Full::new(Bytes::from(body)))
                            .unwrap(),
                    )
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    addr
}

#[tokio::test]
async fn test_messages_responses_health_cors_and_header_forwarding() {
    let upstream_addr = spawn_mock_echo_worker().await;
    let cfg = FeConfig {
        listen_addr: "127.0.0.1:0".parse().unwrap(),
        workers: vec![format!("http://{upstream_addr}")],
        ..FeConfig::default()
    };
    let state = Arc::new(FeState::new(cfg));
    let (fe_addr, fe_handle) = spawn_server(Arc::clone(&state)).await.unwrap();

    let client: Client<HttpConnector, Full<Bytes>> =
        Client::builder(TokioExecutor::new()).build(HttpConnector::new());

    // 1. POST /v1/messages with x-api-key + anthropic-version + x-forwarded-for + authorization
    let req = Request::builder()
        .method(Method::POST)
        .uri(format!("http://{fe_addr}/v1/messages"))
        .header(CONTENT_TYPE, "application/json")
        .header("x-api-key", "sk-ant-test-123")
        .header("anthropic-version", "2023-06-01")
        .header("x-goog-api-key", "goog-test-456")
        .header("authorization", "Bearer upstream-tok")
        .header("origin", "https://example.com")
        .header("accept", "application/json")
        .header("x-forwarded-for", "192.0.2.5")
        .body(Full::new(Bytes::from(
            r#"{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hi"}]}"#,
        )))
        .unwrap();
    let resp = client.request(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("https://example.com")
    );
    assert_eq!(
        resp.headers().get("vary").and_then(|v| v.to_str().ok()),
        Some("Origin")
    );
    let body_bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let val: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
    assert_eq!(val["path"], "/v1/messages");
    assert_eq!(val["x_api_key"], "sk-ant-test-123");
    assert_eq!(val["anthropic_version"], "2023-06-01");
    assert_eq!(val["x_goog_api_key"], "goog-test-456");
    assert_eq!(val["authorization"], "Bearer upstream-tok");
    assert_eq!(val["origin"], "https://example.com");
    assert_eq!(val["accept"], "application/json");
    assert_eq!(val["x_forwarded_for"], "192.0.2.5");
    assert_eq!(val["content_type"], "application/json");

    // 2. OPTIONS /v1/chat/completions CORS preflight pass-through
    let cors_req = Request::builder()
        .method(Method::OPTIONS)
        .uri(format!("http://{fe_addr}/v1/chat/completions"))
        .header("origin", "https://example.com")
        .header("access-control-request-method", "POST")
        .header("access-control-request-headers", "authorization,content-type")
        .body(Full::new(Bytes::new()))
        .unwrap();
    let cors_resp = client.request(cors_req).await.unwrap();
    assert_eq!(cors_resp.status(), StatusCode::NO_CONTENT);
    assert_eq!(
        cors_resp
            .headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("https://example.com")
    );
    assert_eq!(
        cors_resp
            .headers()
            .get("access-control-allow-methods")
            .and_then(|v| v.to_str().ok()),
        Some("POST")
    );
    assert_eq!(
        cors_resp
            .headers()
            .get("access-control-allow-headers")
            .and_then(|v| v.to_str().ok()),
        Some("authorization,content-type")
    );
    assert_eq!(
        cors_resp.headers().get("vary").and_then(|v| v.to_str().ok()),
        Some("Origin")
    );

    // 3. GET /v1/health
    let v1_health = client
        .get(format!("http://{fe_addr}/v1/health").parse().unwrap())
        .await
        .unwrap();
    assert_eq!(v1_health.status(), StatusCode::OK);
    let v1_health_val: serde_json::Value =
        serde_json::from_slice(&v1_health.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(v1_health_val["path"], "/v1/health");

    // 4. POST /v1/responses
    let resp_req = Request::builder()
        .method(Method::POST)
        .uri(format!("http://{fe_addr}/v1/responses"))
        .header(CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from(
            r#"{"model":"qwen4-35b-a3b","input":"hello"}"#,
        )))
        .unwrap();
    let resp_out = client.request(resp_req).await.unwrap();
    assert_eq!(resp_out.status(), StatusCode::OK);
    let resp_val: serde_json::Value =
        serde_json::from_slice(&resp_out.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(resp_val["path"], "/v1/responses");

    // 5. GET /v1/pi-setup/config
    let pi_resp = client
        .get(format!("http://{fe_addr}/v1/pi-setup/config").parse().unwrap())
        .await
        .unwrap();
    assert_eq!(pi_resp.status(), StatusCode::OK);
    let pi_val: serde_json::Value =
        serde_json::from_slice(&pi_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(pi_val["path"], "/v1/pi-setup/config");

    fe_handle.abort();
}

#[tokio::test]
async fn test_transparent_passthrough_health_and_internal_cluster() {
    let upstream_addr = spawn_mock_echo_worker().await;
    let cfg = FeConfig {
        listen_addr: "127.0.0.1:0".parse().unwrap(),
        workers: vec![format!("http://{upstream_addr}")],
        ..FeConfig::default()
    };
    let state = Arc::new(FeState::new(cfg));
    let (fe_addr, fe_handle) = spawn_server(Arc::clone(&state)).await.unwrap();

    let client: Client<HttpConnector, Full<Bytes>> =
        Client::builder(TokioExecutor::new()).build(HttpConnector::new());

    // 1. GET /health transparent pass-through
    let health_resp = client
        .get(format!("http://{fe_addr}/health").parse().unwrap())
        .await
        .unwrap();
    assert_eq!(health_resp.status(), StatusCode::OK);
    let health_val: serde_json::Value = serde_json::from_slice(
        &health_resp.into_body().collect().await.unwrap().to_bytes(),
    )
    .unwrap();
    assert_eq!(health_val["method"], "GET");
    assert_eq!(health_val["path"], "/health");

    // 2. POST /internal/cluster/heartbeat with query + X-Zako-Worker-Secret + JSON body
    let hb_body = r#"{"node":"dgx","ready":true,"free_slots":24}"#;
    let hb_req = Request::builder()
        .method(Method::POST)
        .uri(format!("http://{fe_addr}/internal/cluster/heartbeat?node=dgx"))
        .header(CONTENT_TYPE, "application/json")
        .header("x-zako-worker-secret", "zako_wk_test_secret")
        .body(Full::new(Bytes::from(hb_body)))
        .unwrap();
    let hb_resp = client.request(hb_req).await.unwrap();
    assert_eq!(hb_resp.status(), StatusCode::OK);
    let hb_val: serde_json::Value =
        serde_json::from_slice(&hb_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(hb_val["method"], "POST");
    assert_eq!(hb_val["path"], "/internal/cluster/heartbeat");
    assert_eq!(hb_val["path_and_query"], "/internal/cluster/heartbeat?node=dgx");
    assert_eq!(hb_val["x_zako_worker_secret"], "zako_wk_test_secret");
    assert_eq!(hb_val["body"], hb_body);

    // 3. GET /admin/nodes with X-Admin-Key
    let admin_req = Request::builder()
        .method(Method::GET)
        .uri(format!("http://{fe_addr}/admin/nodes"))
        .header("x-admin-key", "admin_test_key")
        .body(Full::new(Bytes::new()))
        .unwrap();
    let admin_resp = client.request(admin_req).await.unwrap();
    assert_eq!(admin_resp.status(), StatusCode::OK);
    let admin_val: serde_json::Value =
        serde_json::from_slice(&admin_resp.into_body().collect().await.unwrap().to_bytes())
            .unwrap();
    assert_eq!(admin_val["method"], "GET");
    assert_eq!(admin_val["path"], "/admin/nodes");
    assert_eq!(admin_val["x_admin_key"], "admin_test_key");

    fe_handle.abort();
}
