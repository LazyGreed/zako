pub mod invite;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use base64::engine::general_purpose::{STANDARD as BASE64_STANDARD, URL_SAFE_NO_PAD};
use base64::Engine;
use bytes::Bytes;
use rand::RngCore;
use http_body_util::{BodyExt, Full};
use hyper::header::{CACHE_CONTROL, CONTENT_TYPE, LOCATION, SET_COOKIE};
use hyper::{HeaderMap, Method, Response, StatusCode, Uri};
use rusqlite::params;
use serde_json::{json, Value};

use crate::auth::crypto::{
    generate_raw_api_key, hash_api_key, hash_password, key_prefix, verify_password,
};
use crate::auth::policy::KeyPolicy;
use crate::auth::session::{
    build_clear_session_cookie_header, build_session_cookie_header, extract_session_cookie,
    request_is_https_with_trust, sign_session_token, verify_session_token, SessionPayload, DEFAULT_SESSION_TTL_S,
};
use crate::auth::totp::{generate_totp_secret, verify_and_consume_totp};
use crate::auth::{AuthContext, AuthError, AuthRequirements};
use crate::cluster::{evaluate_warm_schedules, unix_now_f64, ClusterNode, ClusterState, ClusterStatus};
use crate::protocol::new_id;
use crate::proxy::authenticate_request;
use crate::server::{json_response, FeState, RespBody};
use crate::storage::schema::{
    ApiKeyRecord, NodePolicyRecord, RoutingGroupRecord, SessionRecord, UserRecord,
    WarmScheduleRecord,
};
use crate::storage::AccessStore;

mod catalog;

const PI_SETUP_TTL_SEC: f64 = 900.0;
const PI_SETUP_MAX_BUNDLES: usize = 256;

static PI_SETUP_BUNDLES: OnceLock<Mutex<HashMap<String, (f64, Value)>>> = OnceLock::new();

fn pi_setup_store() -> &'static Mutex<HashMap<String, (f64, Value)>> {
    PI_SETUP_BUNDLES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn build_pi_models_payload(body: &Value) -> Result<Value, String> {
    let provider = body
        .get("provider")
        .and_then(Value::as_str)
        .unwrap_or("zako")
        .trim();
    if provider.is_empty() {
        return Err("provider is required".to_string());
    }
    let base_url = body
        .get("baseUrl")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if base_url.is_empty() {
        return Err("baseUrl is required".to_string());
    }
    let api_key = body
        .get("apiKey")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if api_key.is_empty() {
        return Err("apiKey is required".to_string());
    }
    let api = body
        .get("api")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("openai-completions");
    let Some(raw_models) = body.get("models").and_then(Value::as_array) else {
        return Err("models must be a non-empty list".to_string());
    };
    if raw_models.is_empty() {
        return Err("models must be a non-empty list".to_string());
    }
    let mut models = Vec::with_capacity(raw_models.len());
    for item in raw_models {
        let Some(obj) = item.as_object() else {
            return Err("each model entry must be an object".to_string());
        };
        let mid = obj.get("id").and_then(Value::as_str).unwrap_or("").trim();
        if mid.is_empty() {
            return Err("each model entry requires an id".to_string());
        }
        let ctx = obj.get("contextWindow").and_then(Value::as_i64).unwrap_or(0);
        if ctx <= 0 {
            return Err(format!("model '{mid}' requires positive contextWindow"));
        }
        let max_tok = obj.get("maxTokens").and_then(Value::as_i64).unwrap_or(0);
        if max_tok <= 0 {
            return Err(format!("model '{mid}' requires positive maxTokens"));
        }
        let input: Vec<String> = obj
            .get("input")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
            })
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec!["text".to_string()]);
        let mut entry = serde_json::Map::new();
        entry.insert("id".into(), Value::String(mid.to_string()));
        entry.insert(
            "reasoning".into(),
            Value::Bool(obj.get("reasoning").and_then(Value::as_bool).unwrap_or(true)),
        );
        if let Some(tmap) = obj.get("thinkingLevelMap").and_then(Value::as_object) {
            if !tmap.is_empty() {
                entry.insert("thinkingLevelMap".into(), Value::Object(tmap.clone()));
            }
        }
        entry.insert("input".into(), json!(input));
        entry.insert("contextWindow".into(), json!(ctx));
        entry.insert("maxTokens".into(), json!(max_tok.min(ctx)));
        models.push(Value::Object(entry));
    }
    Ok(json!({
        "$schema": "https://pi.dev/schemas/models.schema.json",
        "providers": {
            provider: {
                "baseUrl": base_url,
                "apiKey": api_key,
                "api": api,
                "models": models,
            }
        }
    }))
}

fn build_system_resources_payload(cluster: &ClusterState) -> Value {
    let nodes: Vec<Value> = cluster
        .list_nodes()
        .into_iter()
        .map(|n| {
            json!({
                "name": n.name,
                "tier": n.tier,
                "status": n.status_str(),
                "url": n.base_url,
                "healthy": n.healthy,
                "active_requests": n.active_requests,
                "models": n.models,
                "system_resources": n.system_resources,
            })
        })
        .collect();
    json!({
        "timestamp": unix_now_f64(),
        "nodes": nodes,
    })
}

fn build_cluster_admin_payload(status: &ClusterStatus, catalog: &Value, can_control: impl Fn(&str) -> bool) -> Value {
    let held_nodes = status.nodes.iter().filter(|n| n.hold).count();
    let nodes_json: Vec<Value> = status
        .nodes
        .iter()
        .map(|node| {
            let mut value = node.to_admin_json();
            if let Some(details) = value["model_details"].as_array_mut() {
                let registered = node.worker_origin().is_some();
                for (detail, id) in details.iter_mut().zip(&node.models) {
                    detail["controls_enabled"] = Value::Bool(registered && can_control(id));
                }
            }
            value
        })
        .collect();
    json!({
        "healthy_nodes": status.healthy_count,
        "total_nodes": status.node_count,
        "eligible_nodes": status.routable_count,
        "held_nodes": held_nodes,
        "active_requests": status.total_active_requests,
        "healthy_count": status.healthy_count,
        "node_count": status.node_count,
        "routable_count": status.routable_count,
        "total_active_requests": status.total_active_requests,
        "total_free_slots": status.total_free_slots,
        "node_registration_supported": false,
        "cooldown_reset_supported": false,
        "routing_groups": status.routing_groups,
        "nodes": nodes_json,
        "models": status.models,
        "observed_models": catalog["observed_models"],
        "config_drift": catalog["config_drift"],
        "unplanned_models": catalog["unplanned_models"],
    })
}

pub fn handle_consume_pi_setup(token: &str) -> Response<RespBody> {
    let tok = token.trim();
    if tok.is_empty() {
        return not_found("Pi setup bundle not found, expired, or already used");
    }
    let now = unix_now_f64();
    let Ok(mut map) = pi_setup_store().lock() else {
        return err_500("bundle store lock poisoned");
    };
    map.retain(|_, (exp, _)| *exp > now);
    match map.remove(tok) {
        Some((exp, payload)) if exp > now => ok_json(payload),
        _ => not_found("Pi setup bundle not found, expired, or already used"),
    }
}

const CSP_HEADER: &str = "default-src 'self'; script-src 'self' https://cdn.jsdelivr.net; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com https://cdn.jsdelivr.net; img-src 'self' data:; connect-src 'self'; font-src 'self' data: https://fonts.gstatic.com https://cdn.jsdelivr.net; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'";

const LOGIN_WINDOW_SECS: f64 = 300.0;
const LOGIN_MAX_FAILURES: usize = 10;
const LOGIN_MAX_ENTRIES: usize = 10_000;
static LOGIN_FAILURES: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<String, Vec<f64>>>> = std::sync::OnceLock::new();

fn is_valid_role(role: &str) -> bool {
    matches!(role, "user" | "admin" | "super_admin")
}

fn is_internal_setting_key(key: &str) -> bool {
    key.starts_with('_') || key == "session_secret"
}

fn login_rate_limit_key(
    headers: &HeaderMap,
    ident: &str,
    trust_proxy: bool,
    peer_ip: Option<std::net::IpAddr>,
) -> String {
    let peer_str = peer_ip.map(|ip| ip.to_string());
    let ip = if trust_proxy {
        headers
            .get("x-real-ip")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                headers
                    .get("x-forwarded-for")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.split(',').rev().map(str::trim).find(|p| !p.is_empty()))
            })
            .or(peer_str.as_deref())
            .unwrap_or("direct")
    } else {
        peer_str.as_deref().unwrap_or("direct")
    };
    format!("{}|{}", ip, ident.to_ascii_lowercase())
}

fn prune_login_failures(
    map: &mut std::collections::HashMap<String, Vec<f64>>,
    now: f64,
) {
    let cutoff = now - LOGIN_WINDOW_SECS;
    map.retain(|_, ts| {
        ts.retain(|t| *t > cutoff);
        !ts.is_empty()
    });
}

fn record_login_failure_in(
    map: &mut std::collections::HashMap<String, Vec<f64>>,
    key: &str,
    now: f64,
    max_entries: usize,
) {
    prune_login_failures(map, now);
    if !map.contains_key(key) && map.len() >= max_entries {
        if let Some(evict_key) = map
            .iter()
            .min_by(|a, b| {
                let a_last = a.1.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let b_last = b.1.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                a_last.partial_cmp(&b_last).unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(k, _)| k.clone())
        {
            map.remove(&evict_key);
        }
    }
    let entry = map.entry(key.to_string()).or_default();
    if entry.len() < LOGIN_MAX_FAILURES {
        entry.push(now);
    }
}

fn check_login_rate_limit(key: &str, now: f64) -> Option<u64> {
    let map = LOGIN_FAILURES.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let Ok(mut guard) = map.lock() else { return None };
    prune_login_failures(&mut guard, now);
    if let Some(ts) = guard.get(key) {
        if ts.len() >= LOGIN_MAX_FAILURES {
            let oldest = ts.iter().copied().fold(f64::INFINITY, f64::min);
            let retry = ((oldest + LOGIN_WINDOW_SECS) - now).ceil().max(1.0) as u64;
            return Some(retry);
        }
    }
    None
}

fn record_login_failure(key: &str, now: f64) {
    let map = LOGIN_FAILURES.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    if let Ok(mut guard) = map.lock() {
        record_login_failure_in(&mut guard, key, now, LOGIN_MAX_ENTRIES);
    }
}

fn clear_login_failures(key: &str) {
    if let Some(map) = LOGIN_FAILURES.get() {
        if let Ok(mut guard) = map.lock() {
            guard.remove(key);
        }
    }
}

const ADMIN_JS_MODULES: &[&str] = &[
    "core.js",
    "workers.js",
    "models.js",
    "keys.js",
    "users.js",
    "operations.js",
    "leaderboard.js",
    "pi_setup.js",
    "overview.js",
];

pub fn lookup_ui_asset(path: &str) -> Option<(&'static str, &'static str)> {
    Some(match path {
        "/" | "/index.html" | "/chat" => ("chat_ui.html", "text/html; charset=utf-8"),
        "/chat.css" | "/chat_ui.css" => ("chat_ui.css", "text/css; charset=utf-8"),
        "/chat.js" | "/chat_ui.js" => ("chat_ui.js", "application/javascript; charset=utf-8"),
        "/favicon.svg" | "/favicon.ico" => ("favicon.svg", "image/svg+xml"),
        "/admin" | "/admin/" => ("admin_ui.html", "text/html; charset=utf-8"),
        "/admin/admin_ui.css" => ("admin_ui.css", "text/css; charset=utf-8"),
        "/admin/admin_ui.js" => ("admin_ui.js", "application/javascript; charset=utf-8"),
        "/admin/admin/core.js" => ("admin/core.js", "application/javascript; charset=utf-8"),
        "/admin/admin/workers.js" => ("admin/workers.js", "application/javascript; charset=utf-8"),
        "/admin/admin/models.js" => ("admin/models.js", "application/javascript; charset=utf-8"),
        "/admin/admin/keys.js" => ("admin/keys.js", "application/javascript; charset=utf-8"),
        "/admin/admin/users.js" => ("admin/users.js", "application/javascript; charset=utf-8"),
        "/admin/admin/operations.js" => ("admin/operations.js", "application/javascript; charset=utf-8"),
        "/admin/admin/overview.js" => ("admin/overview.js", "application/javascript; charset=utf-8"),
        "/admin/admin/leaderboard.js" => ("admin/leaderboard.js", "application/javascript; charset=utf-8"),
        "/admin/admin/requests.js" => ("admin/requests.js", "application/javascript; charset=utf-8"),
        "/admin/admin/pi_setup.js" => ("admin/pi_setup.js", "application/javascript; charset=utf-8"),
        "/account" | "/account/" => ("account_ui.html", "text/html; charset=utf-8"),
        "/account/account_ui.css" => ("account_ui.css", "text/css; charset=utf-8"),
        "/account/account_ui.js" => ("account_ui.js", "application/javascript; charset=utf-8"),
        "/console.css" => ("console.css", "text/css; charset=utf-8"),
        "/theme_init.js" => ("theme_init.js", "application/javascript; charset=utf-8"),
        "/fonts/InterKhmerLooped-Variable.ttf" => ("fonts/InterKhmerLooped-Variable.ttf", "font/ttf"),
        "/fonts/InterKhmerLooped-Italic-Variable.ttf" => ("fonts/InterKhmerLooped-Italic-Variable.ttf", "font/ttf"),
        "/docs" | "/docs/" => ("docs/index.html", "text/html; charset=utf-8"),
        "/docs/user" => ("docs/user.html", "text/html; charset=utf-8"),
        "/docs/admin" => ("docs/admin.html", "text/html; charset=utf-8"),
        "/docs/super-admin" => ("docs/super-admin.html", "text/html; charset=utf-8"),
        "/docs/operations" => ("docs/operations.html", "text/html; charset=utf-8"),
        "/docs/serving" => ("docs/serving.html", "text/html; charset=utf-8"),
        "/docs/api" => ("docs/api.html", "text/html; charset=utf-8"),
        "/docs/cli" => ("docs/cli.html", "text/html; charset=utf-8"),
        "/docs/architecture" => ("docs/architecture.html", "text/html; charset=utf-8"),
        "/docs/models" => ("docs/models.html", "text/html; charset=utf-8"),
        "/docs/benchmarks" => ("docs/benchmarks.html", "text/html; charset=utf-8"),
        "/docs/research" => ("docs/research.html", "text/html; charset=utf-8"),
        "/docs/provenance" => ("docs/provenance.html", "text/html; charset=utf-8"),
        "/docs/docs.css" => ("docs/docs.css", "text/css; charset=utf-8"),
        "/docs/docs.js" => ("docs/docs.js", "application/javascript; charset=utf-8"),
        _ => return None,
    })
}

fn role_rank(role: &str) -> i32 {
    match role {
        "user" => 0,
        "admin" => 1,
        "super_admin" => 2,
        _ => -1,
    }
}

fn required_doc_role(path: &str) -> &'static str {
    let slug = path.strip_prefix("/docs/").unwrap_or("").trim_matches('/');
    match slug {
        "operations" | "super-admin" => "super_admin",
        "serving" | "api" | "cli" | "admin" => "admin",
        _ => "user",
    }
}

fn is_chat_page(path: &str) -> bool {
    matches!(path, "/" | "/index.html" | "/chat")
}

fn is_docs_page(path: &str) -> bool {
    path == "/docs" || path == "/docs/" || (path.starts_with("/docs/") && !path.contains('.'))
}

fn percent_encode_query(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Strip `<a data-doc-role="...">...</a>` anchors above the caller's role rank.
fn filter_documentation(raw: &[u8], role: &str) -> Vec<u8> {
    let Ok(text) = std::str::from_utf8(raw) else {
        return raw.to_vec();
    };
    let caller_rank = role_rank(role);
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<a data-doc-role=\"") {
        out.push_str(&rest[..start]);
        let after_prefix = &rest[start + "<a data-doc-role=\"".len()..];
        let Some(role_end) = after_prefix.find('"') else {
            out.push_str(&rest[start..]);
            return out.into_bytes();
        };
        let doc_role = &after_prefix[..role_end];
        let Some(close_rel) = rest[start..].find("</a>") else {
            out.push_str(&rest[start..]);
            return out.into_bytes();
        };
        let end = start + close_rel + "</a>".len();
        if caller_rank >= role_rank(doc_role) {
            out.push_str(&rest[start..end]);
        }
        rest = &rest[end..];
    }
    out.push_str(rest);
    out.into_bytes()
}

pub fn resolve_web_dir(configured: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = configured {
        if p.is_dir() {
            return Some(p.to_path_buf());
        }
    }
    let candidates = [
        PathBuf::from("engines/zako/tools/zako_serving/web"),
        PathBuf::from("../../engines/zako/tools/zako_serving/web"),
    ];
    candidates.into_iter().find(|p| p.is_dir())
}

pub fn serve_ui_asset(
    state: &FeState,
    path: &str,
    uri: &Uri,
    headers: &HeaderMap,
) -> Option<Response<RespBody>> {
    let (mut name, content_type) = lookup_ui_asset(path)?;
    let role: String = if is_chat_page(path) || is_docs_page(path) {
        let Some(auth) = &state.auth else {
            return Some(json_response(
                StatusCode::SERVICE_UNAVAILABLE,
                json!({"error": {"message": "Account service is not configured"}}).to_string(),
            ));
        };
        let cookie_hdr = headers
            .get("cookie")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        let session_tok = extract_session_cookie(cookie_hdr);
        let auth_res = match session_tok {
            Some(tok) => auth.authenticate_session(&tok, AuthRequirements::default(), None),
            None => Err(AuthError::Unauthorized("missing session".into())),
        };
        let ctx = match auth_res {
            Ok(c) => c,
            Err(_) => {
                let target = if is_chat_page(path) { "/chat" } else { path };
                let loc = format!("/account?next={}", percent_encode_query(target));
                return Some(
                    Response::builder()
                        .status(StatusCode::FOUND)
                        .header(LOCATION, loc)
                        .header(CACHE_CONTROL, "no-store")
                        .body(Full::new(Bytes::new()).map_err(|n| match n {}).boxed())
                        .expect("valid redirect"),
                );
            }
        };
        if is_docs_page(path) && role_rank(&ctx.role) < role_rank(required_doc_role(path)) {
            return Some(json_response(
                StatusCode::FORBIDDEN,
                json!({"error": {"message": "This documentation requires a higher account role"}})
                    .to_string(),
            ));
        }
        ctx.role
    } else {
        "public".to_string()
    };

    if path == "/docs" || path == "/docs/" {
        name = match role.as_str() {
            "super_admin" => "docs/super-admin.html",
            "admin" => "docs/admin.html",
            _ => "docs/user.html",
        };
    }

    let Some(web_dir) = resolve_web_dir(state.config.web_dir.as_deref()) else {
        return Some(json_response(
            StatusCode::NOT_FOUND,
            json!({"error": {"message": "UI asset directory not found"}}).to_string(),
        ));
    };

    let full_path = web_dir.join(name);
    let Ok(mut raw) = std::fs::read(&full_path) else {
        return Some(json_response(
            StatusCode::NOT_FOUND,
            json!({"error": {"message": "UI asset not installed"}}).to_string(),
        ));
    };

    let is_bootstrap = uri
        .query()
        .map(|q| q.contains("bootstrap=1"))
        .unwrap_or(false);
    if path == "/admin/admin_ui.js" && !is_bootstrap {
        let mut combined = Vec::with_capacity(raw.len() + 64 * 1024);
        for mod_name in ADMIN_JS_MODULES {
            let p = web_dir.join("admin").join(mod_name);
            if let Ok(part) = std::fs::read(p) {
                combined.extend_from_slice(&part);
                combined.push(b'\n');
            }
        }
        combined.extend_from_slice(&raw);
        raw = combined;
    }

    if name.starts_with("docs/") && name.ends_with(".html") {
        raw = filter_documentation(&raw, &role);
    }

    Some(
        Response::builder()
            .status(StatusCode::OK)
            .header(CONTENT_TYPE, content_type)
            .header(CACHE_CONTROL, "no-store")
            .header("x-content-type-options", "nosniff")
            .header("referrer-policy", "no-referrer")
            .header("content-security-policy", CSP_HEADER)
            .body(Full::new(Bytes::from(raw)).map_err(|n| match n {}).boxed())
            .expect("valid asset response"),
    )
}

fn require_auth(
    state: &FeState,
    headers: &HeaderMap,
    reqs: AuthRequirements,
) -> Result<AuthContext, Response<RespBody>> {
    let Some(auth) = &state.auth else {
        return Err(json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({"error": {"message": "Access store not configured"}}).to_string(),
        ));
    };
    authenticate_request(auth, headers, reqs).map_err(|err| {
        let status = match err {
            AuthError::Unauthorized(_) => StatusCode::UNAUTHORIZED,
            AuthError::Forbidden(_) => StatusCode::FORBIDDEN,
            _ => StatusCode::BAD_REQUEST,
        };
        json_response(status, json!({"error": {"message": err.to_string()}}).to_string())
    })
}

fn log_operator_event(state: &FeState, ctx: &AuthContext, method: &str, route: &str, status: u16) {
    if let Some(store) = &state.store {
        if let Err(e) = store.with_conn(|conn| {
            conn.execute(
                "INSERT INTO operator_events (timestamp, actor_id, actor_name, method, route, status) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![unix_now_f64(), ctx.user_id, ctx.username, method, route, status as i64],
            )?;
            Ok(())
        }) {
            eprintln!(
                "[zako-fe] WARN: failed to write operator_events (actor={}, method={}, route={}, status={}): {e}",
                ctx.username, method, route, status
            );
        }
    }
}

fn log_audit_event_actor(
    state: &FeState,
    event_type: &str,
    actor_id: &str,
    actor_name: &str,
    target_type: &str,
    target_id: &str,
    details: Value,
) {
    if let Some(store) = &state.store {
        if let Err(e) = store.with_conn(|conn| {
            conn.execute(
                "INSERT INTO audit_events (timestamp, event_type, actor_id, actor_name, target_type, target_id, details) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    unix_now_f64(),
                    event_type,
                    actor_id,
                    actor_name,
                    target_type,
                    target_id,
                    details.to_string(),
                ],
            )?;
            Ok(())
        }) {
            eprintln!(
                "[zako-fe] WARN: failed to write audit_events (type={}, actor={}, target={}:{}): {e}",
                event_type, actor_name, target_type, target_id
            );
        }
    }
}

fn log_audit_event(
    state: &FeState,
    event_type: &str,
    ctx: &AuthContext,
    target_type: &str,
    target_id: &str,
    details: Value,
) {
    log_audit_event_actor(state, event_type, &ctx.user_id, &ctx.username, target_type, target_id, details);
}

fn build_me_payload(store: &AccessStore, ctx: &AuthContext) -> Value {
    let user_rec = store.get_user_by_id(&ctx.user_id).ok().flatten();
    let is_admin = matches!(ctx.role.as_str(), "admin" | "super_admin");
    let total_requests = user_rec.as_ref().map(|u| u.total_requests).unwrap_or(0);
    let total_prompt_tokens = user_rec
        .as_ref()
        .map(|u| u.total_prompt_tokens)
        .unwrap_or(0);
    let total_completion_tokens = user_rec
        .as_ref()
        .map(|u| u.total_completion_tokens)
        .unwrap_or(0);
    let total_errors = user_rec.as_ref().map(|u| u.total_errors).unwrap_or(0);
    let total_latency_ms = user_rec.as_ref().map(|u| u.total_latency_ms).unwrap_or(0.0);
    let max_latency_ms = user_rec.as_ref().map(|u| u.max_latency_ms).unwrap_or(0.0);
    let avg_latency_ms = if total_requests > 0 {
        ((total_latency_ms / total_requests as f64) * 100.0).round() / 100.0
    } else {
        0.0
    };
    let totp_enabled = user_rec.as_ref().map(|u| u.totp_enabled).unwrap_or(false);

    let by_model: Vec<Value> = store
        .list_usage_by_model()
        .unwrap_or_default()
        .into_iter()
        .filter(|m| m.user_id == ctx.user_id)
        .map(|m| {
            let avg = if m.total_requests > 0 {
                ((m.total_latency_ms / m.total_requests as f64) * 100.0).round() / 100.0
            } else {
                0.0
            };
            json!({
                "user_id": m.user_id,
                "model": m.model,
                "total_requests": m.total_requests,
                "total_prompt_tokens": m.total_prompt_tokens,
                "total_completion_tokens": m.total_completion_tokens,
                "total_errors": m.total_errors,
                "total_latency_ms": m.total_latency_ms,
                "avg_latency_ms": avg,
                "max_latency_ms": m.max_latency_ms,
                "last_used_at": m.last_used_at,
            })
        })
        .collect();

    let by_key: Vec<Value> = store
        .list_api_keys()
        .unwrap_or_default()
        .into_iter()
        .filter(|k| k.user_id == ctx.user_id)
        .map(|k| {
            let avg = if k.total_requests > 0 {
                ((k.total_latency_ms / k.total_requests as f64) * 100.0).round() / 100.0
            } else {
                0.0
            };
            json!({
                "id": k.id,
                "user_id": k.user_id,
                "name": k.name,
                "key_prefix": k.key_prefix,
                "enabled": k.enabled,
                "created_at": k.created_at,
                "expires_at": k.expires_at,
                "last_used_at": k.last_used_at,
                "total_requests": k.total_requests,
                "total_prompt_tokens": k.total_prompt_tokens,
                "total_completion_tokens": k.total_completion_tokens,
                "total_errors": k.total_errors,
                "total_latency_ms": k.total_latency_ms,
                "avg_latency_ms": avg,
                "max_latency_ms": k.max_latency_ms,
            })
        })
        .collect();

    json!({
        "user": {
            "id": ctx.user_id,
            "username": ctx.username,
            "email": ctx.email,
            "role": ctx.role,
            "is_admin": is_admin,
            "enabled": user_rec.as_ref().map(|u| u.enabled).unwrap_or(true),
            "must_change_password": ctx.must_change_password,
            "totp_enabled": totp_enabled,
            "max_ctx": user_rec.as_ref().and_then(|u| u.max_ctx),
            "max_tokens": user_rec.as_ref().and_then(|u| u.max_tokens),
            "max_rpm": user_rec.as_ref().and_then(|u| u.max_rpm),
            "max_concurrent": user_rec.as_ref().and_then(|u| u.max_concurrent),
            "allowed_models": ctx.allowed_models,
            "total_requests": total_requests,
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_errors": total_errors,
            "total_latency_ms": total_latency_ms,
            "avg_latency_ms": avg_latency_ms,
            "max_latency_ms": max_latency_ms,
            "created_at": user_rec.as_ref().map(|u| u.created_at),
            "last_seen_at": user_rec.as_ref().and_then(|u| u.last_seen_at),
        },
        "quotas": {
            "max_ctx": ctx.eff_max_ctx,
            "max_tokens": ctx.eff_max_tokens,
            "max_rpm": ctx.eff_max_rpm,
            "max_concurrent": ctx.eff_max_concurrent,
            "allowed_models": ctx.allowed_models,
        },
        "live": {
            "active_requests": 0,
            "rpm_used": 0,
        },
        "by_model": by_model,
        "by_key": by_key,
        "user_id": ctx.user_id,
        "username": ctx.username,
        "email": ctx.email,
        "role": ctx.role,
        "is_admin": is_admin,
        "eff_max_ctx": ctx.eff_max_ctx,
        "eff_max_tokens": ctx.eff_max_tokens,
        "eff_max_rpm": ctx.eff_max_rpm,
        "eff_max_concurrent": ctx.eff_max_concurrent,
        "allowed_models": ctx.allowed_models,
        "must_change_password": ctx.must_change_password,
    })
}

fn ok_json(val: Value) -> Response<RespBody> {
    json_response(StatusCode::OK, val.to_string())
}

fn bad_req(msg: impl Into<String>) -> Response<RespBody> {
    json_response(
        StatusCode::BAD_REQUEST,
        json!({"error": {"message": msg.into()}}).to_string(),
    )
}

fn not_found(msg: impl Into<String>) -> Response<RespBody> {
    json_response(
        StatusCode::NOT_FOUND,
        json!({"error": {"message": msg.into()}}).to_string(),
    )
}

fn forbidden(msg: impl Into<String>) -> Response<RespBody> {
    json_response(
        StatusCode::FORBIDDEN,
        json!({"error": {"message": msg.into()}}).to_string(),
    )
}

fn query_param<'a>(uri: &'a Uri, key: &str) -> Option<&'a str> {
    uri.query()?.split('&').find_map(|pair| {
        let (k, v) = pair.split_once('=')?;
        if k == key { Some(v) } else { None }
    })
}

fn err_500(msg: impl Into<String>) -> Response<RespBody> {
    json_response(
        StatusCode::INTERNAL_SERVER_ERROR,
        json!({"error": {"message": msg.into()}}).to_string(),
    )
}

fn parse_and_validate_key_policy(body: &Value) -> Result<Option<String>, String> {
    let Some(val) = body.get("policy") else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let raw = match val {
        Value::String(s) => {
            if s.trim().is_empty() {
                return Ok(None);
            }
            s.clone()
        }
        other => other.to_string(),
    };
    KeyPolicy::from_json_str(Some(&raw)).map_err(|e| e.to_string())?;
    Ok(Some(raw))
}

fn decode_segment(raw: &str) -> Option<String> {
    let mut bytes = raw.bytes();
    let mut out = Vec::with_capacity(raw.len());
    while let Some(b) = bytes.next() {
        out.push(if b == b'%' {
            let hi = (bytes.next()? as char).to_digit(16)?;
            let lo = (bytes.next()? as char).to_digit(16)?;
            (hi * 16 + lo) as u8
        } else {
            b
        });
    }
    let decoded = String::from_utf8(out).ok()?;
    if decoded.trim().is_empty() || decoded.chars().any(char::is_control)
        || matches!(decoded.as_str(), "." | ".." | "*")
    {
        return None;
    }
    Some(decoded)
}

fn control_error(status: StatusCode, message: &str) -> Response<RespBody> {
    json_response(status, json!({"error": {"message": message}}).to_string())
}

async fn dispatch_worker_model_action(
    state: &FeState,
    node: &ClusterNode,
    model_id: &str,
    worker_action: &str,
) -> Result<(), (StatusCode, &'static str)> {
    let Some(origin) = node.worker_origin() else {
        return Err((StatusCode::FORBIDDEN, "Worker endpoint is not registered"));
    };
    let Some(secret) = state.config.worker_secret.as_deref().filter(|s| !s.trim().is_empty()) else {
        return Err((StatusCode::SERVICE_UNAVAILABLE, "Model controls are disabled"));
    };
    // The model ID stays in JSON. No user-supplied URI, headers or credentials are forwarded.
    let Ok(request) = hyper::Request::post(format!("{origin}/internal/models/{worker_action}"))
        .header("x-zako-worker-secret", secret)
        .header(CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from(json!({"model_id": model_id}).to_string())))
    else {
        return Err((StatusCode::SERVICE_UNAVAILABLE, "Invalid worker configuration"));
    };
    let exchange = async {
        let response = state.client.request(request).await.ok()?;
        let status = response.status();
        if status == StatusCode::NOT_FOUND {
            return Some(status);
        }
        let bytes = http_body_util::Limited::new(response.into_body(), 4 * 1024 * 1024)
            .collect().await.ok()?.to_bytes();
        let body: Value = serde_json::from_slice(&bytes).ok()?;
        let models = body.get("data")?.as_array()?;
        if !models.iter().any(|m| m["id"] == model_id) {
            return None;
        }
        state.cluster.refresh_control_models(node, models);
        Some(status)
    };
    let outcome = match tokio::time::timeout(std::time::Duration::from_secs(210), exchange).await {
        Ok(Some(StatusCode::OK)) => {
            if worker_action == "unload" {
                state.cluster.suppress_warm_reconcile(&node.name, model_id);
            } else if matches!(worker_action, "warm" | "load") {
                state.cluster.clear_warm_suppression(&node.name, model_id);
            }
            Ok(())
        }
        Ok(Some(StatusCode::NOT_FOUND)) => Err((StatusCode::NOT_FOUND, "Worker model or control unavailable")),
        Ok(Some(StatusCode::CONFLICT)) => Err((StatusCode::CONFLICT, "Model is pinned or busy")),
        Ok(Some(StatusCode::INSUFFICIENT_STORAGE)) => Err((
            StatusCode::INSUFFICIENT_STORAGE,
            "Insufficient worker memory to warm this model",
        )),
        Err(_) => Err((StatusCode::GATEWAY_TIMEOUT, "Worker control timed out")),
        _ => Err((StatusCode::BAD_GATEWAY, "Worker could not complete the action")),
    };
    if let Err((status, _)) = outcome {
        if matches!(status, StatusCode::BAD_GATEWAY | StatusCode::GATEWAY_TIMEOUT | StatusCode::NOT_FOUND) {
            state.cluster.invalidate_model_state(node);
        }
    }
    outcome
}

pub async fn handle_model_control(
    state: &FeState,
    path: &str,
    headers: &HeaderMap,
) -> Response<RespBody> {
    let ctx = match require_auth(state, headers, AuthRequirements {
        require_admin: true,
        ..Default::default()
    }) {
        Ok(ctx) => ctx,
        Err(resp) => return resp,
    };
    let Some(rest) = path.strip_prefix("/admin/api/cluster/nodes/") else {
        return not_found("Unknown control route");
    };
    let parts: Vec<_> = rest.split('/').collect();
    let [name, "models", model, action @ ("warm" | "unload")] = parts.as_slice() else {
        return not_found("Unknown control route");
    };
    let (Some(name), Some(id)) = (decode_segment(name), decode_segment(model)) else {
        return bad_req("Invalid node or model identifier");
    };
    if !crate::proxy::is_model_allowed(&ctx, &id) {
        return forbidden("Model access denied");
    }
    let Some(node) = state.cluster.get_node(&name) else {
        return not_found("Unknown node");
    };
    if !node.models.contains(&id) {
        return not_found("Unknown model on this node");
    }
    let result = match dispatch_worker_model_action(state, &node, &id, action).await {
        Ok(()) => ok_json(json!({"status": "ok"})),
        Err((status, message)) => control_error(status, message),
    };
    log_operator_event(state, &ctx, "POST", path, result.status().as_u16());
    result
}

/// Admin/super_admin-only API to load or unload a model across target node(s).
/// Exposed at `POST /v1/models/load`, `POST /v1/models/unload`,
/// `POST /admin/api/models/load`, and `POST /admin/api/models/unload`.
pub async fn handle_v1_model_action(
    state: &FeState,
    action: &str,
    path: &str,
    headers: &HeaderMap,
    body_bytes: &Bytes,
) -> Response<RespBody> {
    let ctx = match require_auth(state, headers, AuthRequirements {
        require_admin: true,
        ..Default::default()
    }) {
        Ok(ctx) => ctx,
        Err(resp) => return resp,
    };
    let worker_action = match action {
        "load" | "warm" => "warm",
        "unload" => "unload",
        _ => return not_found("Unknown model action"),
    };
    let body: Value = match serde_json::from_slice(body_bytes) {
        Ok(v) => v,
        Err(_) => return bad_req("Invalid JSON body"),
    };
    let model_id = body
        .get("model")
        .or_else(|| body.get("model_id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if model_id.is_empty() {
        return bad_req("model is required");
    }
    if !crate::proxy::is_model_allowed(&ctx, model_id) {
        return forbidden("Model access denied");
    }
    let requested_node = body
        .get("node")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let targets: Vec<ClusterNode> = if let Some(node_name) = requested_node {
        let Some(node) = state.cluster.get_node(node_name) else {
            return not_found("Unknown node");
        };
        if !node.models.iter().any(|m| m == model_id) {
            return not_found("Unknown model on this node");
        }
        vec![node]
    } else {
        let matched: Vec<ClusterNode> = state
            .cluster
            .list_nodes()
            .into_iter()
            .filter(|n| n.healthy && !n.draining && n.models.iter().any(|m| m == model_id))
            .collect();
        if matched.is_empty() {
            return not_found("No healthy non-draining node serves the requested model");
        }
        matched
    };

    let mut results = Vec::with_capacity(targets.len());
    let mut first_err: Option<(StatusCode, &'static str)> = None;
    for node in &targets {
        match dispatch_worker_model_action(state, node, model_id, worker_action).await {
            Ok(()) => {
                results.push(json!({"node": node.name, "status": "ok"}));
            }
            Err((status, message)) => {
                if first_err.is_none() {
                    first_err = Some((status, message));
                }
                results.push(json!({
                    "node": node.name,
                    "status": "error",
                    "code": status.as_u16(),
                    "error": message,
                }));
            }
        }
    }

    let response = if let Some((status, message)) = first_err {
        json_response(
            status,
            json!({
                "error": {"message": message},
                "action": action,
                "model": model_id,
                "results": results,
            })
            .to_string(),
        )
    } else {
        ok_json(json!({
            "status": "ok",
            "action": action,
            "model": model_id,
            "results": results,
        }))
    };
    let node_list: Vec<&str> = targets.iter().map(|n| n.name.as_str()).collect();
    let op_route = format!("{path}?model={model_id}&nodes={}", node_list.join(","));
    log_operator_event(state, &ctx, "POST", &op_route, response.status().as_u16());
    response
}

/// Dispatch all `/auth/*`, `/api/me/*`, `/admin/*`, `/model/*` management routes.
/// Returns `None` if the path is not an admin/auth route.
pub fn handle_admin_route(
    state: Arc<FeState>,
    method: &Method,
    path: &str,
    uri: &Uri,
    headers: &HeaderMap,
    body_bytes: &Bytes,
) -> Option<Response<RespBody>> {
    handle_admin_route_with_peer(state, method, path, uri, headers, body_bytes, None)
}

pub fn handle_admin_route_with_peer(
    state: Arc<FeState>,
    method: &Method,
    path: &str,
    uri: &Uri,
    headers: &HeaderMap,
    body_bytes: &Bytes,
    peer_ip: Option<std::net::IpAddr>,
) -> Option<Response<RespBody>> {
    // Only handle UI assets if request is GET/HEAD.
    if *method == Method::GET || *method == Method::HEAD {
        if let Some(asset_resp) = serve_ui_asset(&state, path, uri, headers) {
            return Some(asset_resp);
        }
    }

    let is_mgmt_path = path.starts_with("/auth/")
        || path.starts_with("/api/me")
        || path.starts_with("/admin/api/")
        || path == "/admin/nodes"
        || path == "/model/update"
        || path == "/model/delete";
    if !is_mgmt_path {
        return None;
    }

    let store = match &state.store {
        Some(s) => s,
        None => {
            // In pass-through mode (no access.db), let `/admin/nodes` fall through to proxy.
            if path == "/admin/nodes" {
                return None;
            }
            return Some(json_response(
                StatusCode::SERVICE_UNAVAILABLE,
                json!({"error": {"message": "Access store not configured"}}).to_string(),
            ));
        }
    };

    let body: Value = serde_json::from_slice(body_bytes).unwrap_or_else(|_| json!({}));

    // ------------------------------------------------------------------
    // /auth/*
    // ------------------------------------------------------------------
    if path == "/auth/login" && *method == Method::POST {
        let ident = ["identifier", "username", "email"]
            .iter()
            .filter_map(|key| body.get(*key)?.as_str().map(str::trim))
            .find(|s| !s.is_empty())
            .unwrap_or("");
        let password = body.get("password").and_then(Value::as_str).unwrap_or("");
        if ident.is_empty() || password.is_empty() {
            return Some(bad_req("username and password required"));
        }
        let rl_key = login_rate_limit_key(headers, ident, state.config.peer_is_trusted_proxy(peer_ip), peer_ip);
        let now_rl = unix_now_f64();
        if let Some(retry_after) = check_login_rate_limit(&rl_key, now_rl) {
            return Some(
                Response::builder()
                    .status(StatusCode::TOO_MANY_REQUESTS)
                    .header(CONTENT_TYPE, "application/json")
                    .header("retry-after", retry_after.to_string())
                    .body(
                        Full::new(Bytes::from(
                            json!({"error": {
                                "message": "too many failed login attempts; try again later",
                                "type": "rate_limit_error",
                                "param": null,
                                "code": "rate_limit_exceeded"
                            }}).to_string(),
                        ))
                        .map_err(|n| match n {})
                        .boxed(),
                    )
                    .expect("valid rate limit response"),
            );
        }
        let user = match store.get_user_by_username_or_email(ident) {
            Ok(Some(u)) => u,
            Ok(None) => {
                record_login_failure(&rl_key, now_rl);
                return Some(json_response(
                    StatusCode::UNAUTHORIZED,
                    json!({"error": {"message": "invalid credentials", "type": "auth_error", "param": null, "code": "invalid_credentials"}}).to_string(),
                ));
            }
            Err(_) => return Some(err_500("Unable to look up account")),
        };
        let pw_ok = user
            .password_hash
            .as_deref()
            .map(|h| verify_password(password, h))
            .unwrap_or(false);
        if !pw_ok {
            record_login_failure(&rl_key, now_rl);
            return Some(json_response(
                StatusCode::UNAUTHORIZED,
                json!({"error": {"message": "invalid credentials", "type": "auth_error", "param": null, "code": "invalid_credentials"}}).to_string(),
            ));
        }
        if !user.enabled {
            return Some(json_response(
                StatusCode::FORBIDDEN,
                json!({"error": {"message": "account disabled", "type": "auth_error", "param": null, "code": "account_disabled"}}).to_string(),
            ));
        }
        if user.totp_enabled {
            let code = body
                .get("totp_code")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if code.is_empty() {
                return Some(json_response(
                    StatusCode::UNAUTHORIZED,
                    json!({"error": {
                        "code": "totp_required", "totp_required": true,
                        "message": "Enter a valid 6-digit authentication code."
                    }}).to_string(),
                ));
            }
            let secret = user.totp_secret.as_deref().unwrap_or("");
            let now = unix_now_f64() as i64;
            match verify_and_consume_totp(store, &user.id, secret, code, now.max(0) as u64) {
                Ok(_) => {}
                Err(AuthError::Unauthorized(_)) => {
                    record_login_failure(&rl_key, now_rl);
                    return Some(json_response(
                        StatusCode::UNAUTHORIZED,
                        json!({"error": {
                            "code": "totp_required", "totp_required": true,
                            "message": "Invalid authentication code. Please try again."
                        }}).to_string(),
                    ));
                }
                Err(_) => return Some(err_500("Unable to verify authentication code")),
            }
        }

        clear_login_failures(&rl_key);
        let sid = new_id("sess");
        let now_i = unix_now_f64() as i64;
        let exp_i = now_i + DEFAULT_SESSION_TTL_S as i64;
        if store.insert_session(&SessionRecord {
            id: sid.clone(),
            user_id: user.id.clone(),
            expires_at: exp_i,
        }).is_err() {
            return Some(err_500("Unable to create session"));
        }
        let secret = state.session_secret_bytes();
        let token = match sign_session_token(
            &secret,
            &SessionPayload {
                uid: user.id.clone(),
                role: user.role.clone(),
                sid,
                iat: now_i,
                exp: exp_i,
            },
        ) {
            Ok(t) => t,
            Err(_) => return Some(err_500("Unable to sign session")),
        };
        log_audit_event_actor(
            &state,
            "login",
            &user.id,
            &user.username,
            "user",
            &user.id,
            json!({"totp_used": user.totp_enabled}),
        );
        let cookie = build_session_cookie_header(
            &token,
            DEFAULT_SESSION_TTL_S,
            request_is_https_with_trust(headers, state.config.peer_is_trusted_proxy(peer_ip)),
        );
        return Some(
            Response::builder()
                .status(StatusCode::OK)
                .header(CONTENT_TYPE, "application/json")
                .header(SET_COOKIE, cookie)
                .body(
                    Full::new(Bytes::from(
                        json!({
                            "status": "ok",
                            "must_change_password": user.must_change_password,
                            "user": {
                                "id": user.id,
                                "username": user.username,
                                "role": user.role,
                                "must_change_password": user.must_change_password
                            }
                        })
                        .to_string(),
                    ))
                    .map_err(|n| match n {})
                    .boxed(),
                )
                .expect("valid login response"),
        );
    }

    if path == "/auth/logout" && *method == Method::POST {
        if let Some(cookie_hdr) = headers.get("cookie").and_then(|v| v.to_str().ok()) {
            if let Some(tok) = extract_session_cookie(cookie_hdr) {
                if let Some(payload) = crate::auth::session::verify_session_token(
                    &state.session_secret_bytes(),
                    &tok,
                    unix_now_f64() as i64,
                ) {
                    let _ = store.delete_session(&payload.sid, &payload.uid);
                    let username = store
                        .get_user_by_id(&payload.uid)
                        .ok()
                        .flatten()
                        .map(|u| u.username)
                        .unwrap_or_default();
                    log_audit_event_actor(&state, "logout", &payload.uid, &username, "session", &payload.sid, json!({}));
                }
            }
        }
        let clear = build_clear_session_cookie_header(request_is_https_with_trust(headers, state.config.peer_is_trusted_proxy(peer_ip)));
        return Some(
            Response::builder()
                .status(StatusCode::OK)
                .header(CONTENT_TYPE, "application/json")
                .header(SET_COOKIE, clear)
                .body(
                    Full::new(Bytes::from(r#"{"status":"ok"}"#))
                        .map_err(|n| match n {})
                        .boxed(),
                )
                .expect("valid logout response"),
        );
    }

    if path == "/auth/password" && *method == Method::POST {
        let ctx = match require_auth(
            &state,
            headers,
            AuthRequirements {
                allow_password_change_pending: true,
                ..Default::default()
            },
        ) {
            Ok(c) => c,
            Err(r) => return Some(r),
        };
        let current_pw = body
            .get("current_password")
            .and_then(Value::as_str)
            .unwrap_or("");
        if current_pw.is_empty() {
            return Some(bad_req("current_password is required"));
        }
        let Ok(Some(user)) = store.get_user_by_id(&ctx.user_id) else {
            return Some(not_found("user not found"));
        };
        let pw_ok = user
            .password_hash
            .as_deref()
            .map(|h| verify_password(current_pw, h))
            .unwrap_or(false);
        if !pw_ok {
            return Some(json_response(
                StatusCode::UNAUTHORIZED,
                json!({"error": {"message": "current password is incorrect"}}).to_string(),
            ));
        }
        let new_pw = body.get("new_password").and_then(Value::as_str).unwrap_or("");
        if new_pw.len() < 8 {
            return Some(bad_req("new_password must be at least 8 characters"));
        }
        let hashed = match hash_password(new_pw) {
            Ok(h) => h,
            Err(e) => return Some(err_500(e.to_string())),
        };
        let current_sid = headers
            .get("cookie")
            .and_then(|v| v.to_str().ok())
            .and_then(extract_session_cookie)
            .and_then(|tok| {
                verify_session_token(&state.session_secret_bytes(), &tok, unix_now_f64() as i64)
            })
            .filter(|p| p.uid == ctx.user_id)
            .map(|p| p.sid);
        if let Err(e) = store.with_conn(|conn| {
            conn.execute(
                "UPDATE users SET password_hash = ?1, must_change_password = 0 WHERE id = ?2",
                params![hashed, ctx.user_id],
            )?;
            if let Some(ref sid) = current_sid {
                conn.execute(
                    "DELETE FROM sessions WHERE user_id = ?1 AND id != ?2",
                    params![ctx.user_id, sid],
                )?;
            } else {
                conn.execute("DELETE FROM sessions WHERE user_id = ?1", params![ctx.user_id])?;
            }
            Ok(())
        }) {
            return Some(err_500(e.to_string()));
        }
        log_audit_event(&state, "password_changed", &ctx, "user", &ctx.user_id, json!({}));
        return Some(ok_json(json!({"status": "ok"})));
    }

    // ------------------------------------------------------------------
    // /api/me* (authenticated user self-service)
    // ------------------------------------------------------------------
    if path == "/api/me" && *method == Method::GET {
        let ctx = match require_auth(
            &state,
            headers,
            AuthRequirements {
                allow_password_change_pending: true,
                ..Default::default()
            },
        ) {
            Ok(c) => c,
            Err(r) => return Some(r),
        };
        return Some(ok_json(build_me_payload(store, &ctx)));
    }

    if path == "/api/me/keys" && *method == Method::GET {
        let ctx = match require_auth(&state, headers, AuthRequirements::default()) {
            Ok(c) => c,
            Err(r) => return Some(r),
        };
        let keys = store.list_api_keys().unwrap_or_default();
        let mine: Vec<_> = keys.into_iter().filter(|k| k.user_id == ctx.user_id).collect();
        return Some(ok_json(json!({"keys": mine})));
    }

    if path == "/api/me/keys" && *method == Method::POST {
        let ctx = match require_auth(&state, headers, AuthRequirements::default()) {
            Ok(c) => c,
            Err(r) => return Some(r),
        };
        let policy_json = match parse_and_validate_key_policy(&body) {
            Ok(p) => p,
            Err(msg) => return Some(bad_req(msg)),
        };
        let name = body.get("name").and_then(Value::as_str).unwrap_or("default");
        let raw_key = generate_raw_api_key();
        let rec = ApiKeyRecord {
            id: new_id("key"),
            user_id: ctx.user_id.clone(),
            name: name.to_string(),
            key_hash: hash_api_key(&raw_key),
            key_prefix: key_prefix(&raw_key),
            enabled: true,
            created_at: unix_now_f64(),
            expires_at: body.get("expires_at").and_then(Value::as_f64),
            last_used_at: None,
            total_requests: 0,
            policy_json,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            total_errors: 0,
            total_latency_ms: 0.0,
            max_latency_ms: 0.0,
        };
        if let Err(e) = store.insert_api_key(&rec) {
            return Some(err_500(e.to_string()));
        }
        log_audit_event(&state, "key_created", &ctx, "api_key", &rec.id, json!({"name": rec.name, "self": true}));
        return Some(ok_json(json!({"api_key": raw_key, "record": rec})));
    }

    if let Some(raw_key_id) = path.strip_prefix("/api/me/keys/") {
        if *method == Method::DELETE {
            let ctx = match require_auth(&state, headers, AuthRequirements::default()) {
                Ok(c) => c,
                Err(r) => return Some(r),
            };
            let Some(key_id) = decode_segment(raw_key_id) else {
                return Some(bad_req("Invalid API key identifier"));
            };
            let deleted = store
                .with_conn(|conn| {
                    let n = conn.execute(
                        "DELETE FROM api_keys WHERE id = ?1 AND user_id = ?2",
                        params![key_id, ctx.user_id],
                    )?;
                    Ok(n > 0)
                })
                .unwrap_or(false);
            return if deleted {
                log_audit_event(&state, "key_deleted", &ctx, "api_key", &key_id, json!({"self": true}));
                Some(ok_json(json!({"status": "deleted", "id": key_id})))
            } else {
                Some(not_found("api key not found"))
            };
        }
    }

    if path == "/api/me/2fa/setup" && *method == Method::POST {
        let ctx = match require_auth(&state, headers, AuthRequirements::default()) {
            Ok(c) => c,
            Err(r) => return Some(r),
        };
        let secret = match generate_totp_secret(20) {
            Ok(s) => s,
            Err(e) => return Some(err_500(e.to_string())),
        };
        let (otpauth_uri, qr_svg_data_uri) = match build_totp_qr_svg_data_uri(&ctx.username, &secret) {
            Ok(pair) => pair,
            Err(e) => return Some(err_500(e)),
        };
        let _ = store.with_conn(|conn| {
            conn.execute(
                "UPDATE users SET totp_pending_secret = ?1 WHERE id = ?2",
                params![secret, ctx.user_id],
            )?;
            Ok(())
        });
        log_audit_event(&state, "totp_setup_started", &ctx, "user", &ctx.user_id, json!({}));
        return Some(ok_json(json!({
            "secret": secret,
            "otpauth_uri": otpauth_uri,
            "qr_svg_data_uri": qr_svg_data_uri,
        })));
    }

    if path == "/api/me/2fa/enable" && *method == Method::POST {
        let ctx = match require_auth(&state, headers, AuthRequirements::default()) {
            Ok(c) => c,
            Err(r) => return Some(r),
        };
        let code = body.get("code").and_then(Value::as_str).unwrap_or("");
        let Ok(Some(user)) = store.get_user_by_id(&ctx.user_id) else {
            return Some(not_found("user not found"));
        };
        let Some(pending) = user.totp_pending_secret.as_deref() else {
            return Some(bad_req("no pending 2FA setup"));
        };
        match verify_and_consume_totp(store, &ctx.user_id, pending, code, unix_now_f64().max(0.0) as u64) {
            Ok(_) => {
                let _ = store.with_conn(|conn| {
                    conn.execute(
                        "UPDATE users SET totp_secret = totp_pending_secret, totp_pending_secret = NULL, totp_enabled = 1 WHERE id = ?1",
                        params![ctx.user_id],
                    )?;
                    Ok(())
                });
                log_audit_event(&state, "totp_enabled", &ctx, "user", &ctx.user_id, json!({}));
                return Some(ok_json(json!({"status": "enabled"})));
            }
            Err(e) => return Some(bad_req(e.to_string())),
        }
    }

    if path == "/api/me/2fa/disable" && *method == Method::POST {
        let ctx = match require_auth(&state, headers, AuthRequirements::default()) {
            Ok(c) => c,
            Err(r) => return Some(r),
        };
        if ctx.auth_method != "session" {
            return Some(forbidden("Cookie session required to disable 2FA"));
        }
        let Ok(Some(user)) = store.get_user_by_id(&ctx.user_id) else {
            return Some(not_found("user not found"));
        };
        let password = body
            .get("password")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        let code = body
            .get("code")
            .or_else(|| body.get("totp_code"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if password.is_none() && code.is_none() {
            return Some(bad_req("password or TOTP code required to disable 2FA"));
        }
        let verified = if let Some(pw) = password {
            user.password_hash
                .as_deref()
                .map(|h| verify_password(pw, h))
                .unwrap_or(false)
        } else if let Some(c) = code {
            user.totp_enabled
                && user
                    .totp_secret
                    .as_deref()
                    .map(|secret| {
                        verify_and_consume_totp(
                            store,
                            &ctx.user_id,
                            secret,
                            c,
                            unix_now_f64().max(0.0) as u64,
                        )
                        .is_ok()
                    })
                    .unwrap_or(false)
        } else {
            false
        };
        if !verified {
            return Some(json_response(
                StatusCode::UNAUTHORIZED,
                json!({"error": {"message": "invalid password or TOTP code"}}).to_string(),
            ));
        }
        let _ = store.with_conn(|conn| {
            conn.execute(
                "UPDATE users SET totp_secret = NULL, totp_pending_secret = NULL, totp_enabled = 0, totp_last_step = -1 WHERE id = ?1",
                params![ctx.user_id],
            )?;
            Ok(())
        });
        log_audit_event(&state, "totp_disabled", &ctx, "user", &ctx.user_id, json!({}));
        return Some(ok_json(json!({"status": "disabled"})));
    }

    // ------------------------------------------------------------------
    // /admin/* (require admin role)
    // ------------------------------------------------------------------
    let admin_reqs = AuthRequirements {
        require_admin: true,
        ..Default::default()
    };
    let ctx = match require_auth(&state, headers, admin_reqs) {
        Ok(c) => c,
        Err(r) => return Some(r),
    };

    let cluster_snapshot = || {
        let status = state.cluster.status();
        let catalog = store.list_model_configs().map(|configs| {
            catalog::payload(&configs, &status.nodes, state.config.health_probe_interval_secs)
        }).unwrap_or(Value::Null);
        let payload = build_cluster_admin_payload(&status, &catalog, |id| {
            state.config.worker_secret.as_deref().is_some_and(|s| !s.trim().is_empty())
                && crate::proxy::is_model_allowed(&ctx, id)
        });
        (payload, catalog)
    };
    let cluster_admin_payload = || cluster_snapshot().0;

    // Cluster summary, probe, system-resources, dashboard summary, pi-setup
    if path == "/admin/api/cluster" && *method == Method::GET {
        return Some(ok_json(cluster_admin_payload()));
    }
    if path == "/admin/api/cluster/probe" && *method == Method::POST {
        let cluster = cluster_admin_payload();
        return Some(ok_json(json!({
            "status": "ok",
            "healthy_nodes": cluster["healthy_nodes"],
            "total_nodes": cluster["total_nodes"],
            "cluster": cluster,
        })));
    }
    if path == "/admin/api/system-resources" && *method == Method::GET {
        return Some(ok_json(build_system_resources_payload(&state.cluster)));
    }
    if path == "/admin/api/summary" && *method == Method::GET {
        let settings = store.load_global_settings().unwrap_or_default();
        let users = store.list_users().unwrap_or_default();
        let keys = store.list_api_keys().unwrap_or_default();
        let by_model = store.list_usage_by_model().unwrap_or_default();
        let (cluster_payload, catalog) = cluster_snapshot();
        if catalog.is_null() {
            return Some(err_500("Unable to read model policies"));
        }
        let now = unix_now_f64();
        let enabled_users = users.iter().filter(|u| u.enabled).count();
        let active_keys = keys
            .iter()
            .filter(|k| k.enabled && k.expires_at.map(|e| e > now).unwrap_or(true))
            .count();
        let total_reqs: i64 = users.iter().map(|u| u.total_requests).sum();
        let total_lat: f64 = users.iter().map(|u| u.total_latency_ms).sum();
        let max_lat: f64 = users.iter().map(|u| u.max_latency_ms).fold(0.0, f64::max);
        let avg_lat = if total_reqs > 0 {
            ((total_lat / total_reqs as f64) * 100.0).round() / 100.0
        } else {
            0.0
        };
        return Some(ok_json(json!({
            "active_requests": state.request_log.active_count(),
            "settings": settings,
            "stats": {
                "total_users": users.len(),
                "enabled_users": enabled_users,
                "max_users": settings.max_users,
                "total_keys": keys.len(),
                "active_keys": active_keys,
                "active_requests": cluster_payload["active_requests"],
                "global_max_concurrent": settings.global_max_concurrent,
                "total_requests": total_reqs,
                "total_prompt_tokens": users.iter().map(|u| u.total_prompt_tokens).sum::<i64>(),
                "total_completion_tokens": users.iter().map(|u| u.total_completion_tokens).sum::<i64>(),
                "total_errors": users.iter().map(|u| u.total_errors).sum::<i64>(),
                "avg_latency_ms": avg_lat,
                "max_latency_ms": max_lat,
            },
            "current_user": {
                "id": ctx.user_id,
                "username": ctx.username,
                "role": ctx.role,
                "totp_enabled": users.iter().find(|u| u.id == ctx.user_id).map(|u| u.totp_enabled).unwrap_or(false),
            },
            "users": users,
            "keys": keys,
            "usage_by_model": by_model,
            "models": catalog["models"],
            "planned_models": catalog["planned_models"],
            "observed_models": catalog["observed_models"],
            "unplanned_models": catalog["unplanned_models"],
            "config_drift": catalog["config_drift"],
            "cluster": cluster_payload,
        })));
    }
    if path == "/admin/api/pi-setup/bundle" && *method == Method::POST {
        let payload = match build_pi_models_payload(&body) {
            Ok(p) => p,
            Err(msg) => return Some(bad_req(msg)),
        };
        let mut raw = [0u8; 24];
        rand::thread_rng().fill_bytes(&mut raw);
        let token = URL_SAFE_NO_PAD.encode(raw);
        let now = unix_now_f64();
        let expires_at = now + PI_SETUP_TTL_SEC;
        if let Ok(mut map) = pi_setup_store().lock() {
            map.retain(|_, (exp, _)| *exp > now);
            if map.len() >= PI_SETUP_MAX_BUNDLES {
                if let Some(oldest) = map
                    .iter()
                    .min_by(|a, b| a.1 .0.total_cmp(&b.1 .0))
                    .map(|(k, _)| k.clone())
                {
                    map.remove(&oldest);
                }
            }
            map.insert(token.clone(), (expires_at, payload));
        }
        return Some(ok_json(json!({
            "token": token,
            "path": format!("/v1/pi-setup/{token}"),
            "expires_in_sec": PI_SETUP_TTL_SEC as i64,
            "expires_at": expires_at,
        })));
    }

    // Nodes
    if (path == "/admin/nodes" || path == "/admin/api/cluster/nodes") && *method == Method::GET {
        let cluster_payload = cluster_admin_payload();
        let nodes = cluster_payload
            .get("nodes")
            .cloned()
            .unwrap_or_else(|| json!([]));
        return Some(ok_json(json!({"nodes": nodes, "cluster": cluster_payload})));
    }

    if let Some(raw_name) = path.strip_prefix("/admin/api/cluster/nodes/") {
        if raw_name.contains('/') {
            return Some(not_found("Unknown node route"));
        }
        let Some(node_name) = decode_segment(raw_name) else {
            return Some(bad_req("Invalid node identifier"));
        };
        if *method == Method::PATCH || *method == Method::PUT {
            let Some(updated) = state.cluster.update_node_fields(&node_name, &body) else {
                return Some(not_found("node not found"));
            };
            log_operator_event(&state, &ctx, method.as_str(), path, 200);
            return Some(ok_json(json!({"node": updated.to_admin_json()})));
        }
        if *method == Method::DELETE {
            let removed = state.cluster.delete_node(&node_name);
            log_operator_event(&state, &ctx, method.as_str(), path, if removed { 200 } else { 404 });
            return if removed {
                Some(ok_json(json!({"status": "deleted", "node": node_name})))
            } else {
                Some(not_found("node not found"))
            };
        }
    }

    // Users
    if path == "/admin/api/invites" || path.starts_with("/admin/api/invites/") {
        if let Some(resp) = invite::handle_admin_invites(&state, &ctx, method, path, &body) {
            return Some(resp);
        }
    }

    if path == "/admin/api/users" && *method == Method::GET {
        let users = store.list_users().unwrap_or_default();
        return Some(ok_json(json!({"users": users})));
    }
    if path == "/admin/api/users" && *method == Method::POST {
        let username = body.get("username").and_then(Value::as_str).unwrap_or("").trim();
        if username.is_empty() {
            return Some(bad_req("username required"));
        }
        let requested_role = body.get("role").and_then(Value::as_str).unwrap_or("user");
        if !is_valid_role(requested_role) {
            return Some(bad_req("invalid role; expected user, admin, or super_admin"));
        }
        if ctx.role != "super_admin" && requested_role == "super_admin" {
            return Some(forbidden("Super-admin access required."));
        }
        let effective_pw = body
            .get("password")
            .and_then(Value::as_str)
            .unwrap_or("");
        if effective_pw.trim().len() < 8 {
            return Some(bad_req("password must be at least 8 non-whitespace characters"));
        }
        let pw_hash = match hash_password(effective_pw) {
            Ok(h) => Some(h),
            Err(e) => return Some(err_500(e.to_string())),
        };
        let user = UserRecord {
            id: new_id("usr"),
            username: username.to_string(),
            role: requested_role.to_string(),
            enabled: body.get("enabled").and_then(Value::as_bool).unwrap_or(true),
            max_ctx: body.get("max_ctx").and_then(Value::as_i64),
            max_tokens: body.get("max_tokens").and_then(Value::as_i64),
            max_rpm: body.get("max_rpm").and_then(Value::as_i64),
            max_concurrent: body.get("max_concurrent").and_then(Value::as_i64),
            allowed_models: body
                .get("allowed_models")
                .map(|v| v.to_string())
                .unwrap_or_else(|| r#"["*"]"#.to_string()),
            total_requests: 0,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            created_at: unix_now_f64(),
            last_seen_at: None,
            email: body.get("email").and_then(Value::as_str).map(ToString::to_string),
            password_hash: pw_hash,
            must_change_password: body.get("must_change_password").and_then(Value::as_bool).unwrap_or(false),
            total_errors: 0,
            total_latency_ms: 0.0,
            max_latency_ms: 0.0,
            totp_secret: None,
            totp_enabled: false,
            totp_pending_secret: None,
            totp_last_step: -1,
        };
        if let Err(e) = store.insert_user(&user) {
            return Some(err_500(e.to_string()));
        }
        log_audit_event(
            &state,
            "user_created",
            &ctx,
            "user",
            &user.id,
            json!({
                "username": user.username,
                "role": user.role,
                "enabled": user.enabled,
                "must_change_password": user.must_change_password,
            }),
        );
        return Some(ok_json(json!({"user": user})));
    }
    if let Some(rest) = path.strip_prefix("/admin/api/users/") {
        if let Some(raw_uid) = rest.strip_suffix("/reset-password") {
            if *method == Method::POST {
                let Some(uid) = decode_segment(raw_uid) else {
                    return Some(bad_req("Invalid user identifier"));
                };
                if ctx.role != "super_admin" {
                    match store.get_user_by_id(&uid) {
                        Ok(Some(target)) if target.role == "super_admin" => {
                            return Some(forbidden("Super-admin access required."));
                        }
                        Ok(Some(_)) => {}
                        Ok(None) => return Some(not_found("user not found")),
                        Err(_) => return Some(err_500("Unable to look up target user")),
                    }
                }
                let new_pw = body.get("password").and_then(Value::as_str).unwrap_or("");
                if new_pw.len() < 8 {
                    return Some(bad_req("password must be at least 8 characters"));
                }
                let hashed = match hash_password(new_pw) {
                    Ok(h) => h,
                    Err(e) => return Some(err_500(e.to_string())),
                };
                let changed = match store.with_conn(|conn| {
                    let n = conn.execute(
                        "UPDATE users SET password_hash = ?1, must_change_password = 1 WHERE id = ?2",
                        params![hashed, uid],
                    )?;
                    conn.execute("DELETE FROM sessions WHERE user_id = ?1", params![uid])?;
                    Ok(n)
                }) {
                    Ok(n) => n,
                    Err(e) => return Some(err_500(e.to_string())),
                };
                if changed == 0 {
                    return Some(not_found("user not found"));
                }
                log_audit_event(&state, "password_reset", &ctx, "user", &uid, json!({}));
                return Some(ok_json(json!({"status": "ok", "id": uid})));
            }
        } else if *method == Method::PATCH {
            let Some(uid) = decode_segment(rest) else {
                return Some(bad_req("Invalid user identifier"));
            };
            let new_role = match body.get("role") {
                None | Some(Value::Null) => None,
                Some(Value::String(r)) if is_valid_role(r.as_str()) => Some(r.as_str()),
                Some(_) => {
                    return Some(bad_req("invalid role; expected user, admin, or super_admin"));
                }
            };
            let target = match store.get_user_by_id(&uid) {
                Ok(Some(t)) => t,
                Ok(None) => return Some(not_found("user not found")),
                Err(_) => return Some(err_500("Unable to look up target user")),
            };
            if ctx.role != "super_admin" {
                if new_role == Some("super_admin") || target.role == "super_admin" {
                    return Some(forbidden("Super-admin access required."));
                }
            }
            let new_enabled = body.get("enabled").and_then(Value::as_bool);
            let revoke_sessions = new_enabled == Some(false)
                || new_role.is_some_and(|r| r != target.role);
            if let Err(e) = store.with_conn(|conn| {
                if let Some(enabled) = new_enabled {
                    conn.execute("UPDATE users SET enabled = ?1 WHERE id = ?2", params![enabled as i64, uid])?;
                }
                if let Some(role) = new_role {
                    conn.execute("UPDATE users SET role = ?1 WHERE id = ?2", params![role, uid])?;
                }
                if let Some(email_val) = body.get("email") {
                    match email_val {
                        Value::Null => {
                            conn.execute("UPDATE users SET email = NULL WHERE id = ?1", params![uid])?;
                        }
                        Value::String(s) => {
                            let trimmed = s.trim();
                            if trimmed.is_empty() {
                                conn.execute("UPDATE users SET email = NULL WHERE id = ?1", params![uid])?;
                            } else {
                                conn.execute("UPDATE users SET email = ?1 WHERE id = ?2", params![trimmed, uid])?;
                            }
                        }
                        _ => {}
                    }
                }
                if let Some(am) = body.get("allowed_models") {
                    conn.execute("UPDATE users SET allowed_models = ?1 WHERE id = ?2", params![am.to_string(), uid])?;
                }
                match body.get("max_ctx") {
                    Some(Value::Null) => {
                        conn.execute("UPDATE users SET max_ctx = NULL WHERE id = ?1", params![uid])?;
                    }
                    Some(v) if v.as_i64().is_some() => {
                        conn.execute("UPDATE users SET max_ctx = ?1 WHERE id = ?2", params![v.as_i64().unwrap(), uid])?;
                    }
                    _ => {}
                }
                match body.get("max_tokens") {
                    Some(Value::Null) => {
                        conn.execute("UPDATE users SET max_tokens = NULL WHERE id = ?1", params![uid])?;
                    }
                    Some(v) if v.as_i64().is_some() => {
                        conn.execute("UPDATE users SET max_tokens = ?1 WHERE id = ?2", params![v.as_i64().unwrap(), uid])?;
                    }
                    _ => {}
                }
                match body.get("max_rpm") {
                    Some(Value::Null) => {
                        conn.execute("UPDATE users SET max_rpm = NULL WHERE id = ?1", params![uid])?;
                    }
                    Some(v) if v.as_i64().is_some() => {
                        conn.execute("UPDATE users SET max_rpm = ?1 WHERE id = ?2", params![v.as_i64().unwrap(), uid])?;
                    }
                    _ => {}
                }
                match body.get("max_concurrent") {
                    Some(Value::Null) => {
                        conn.execute("UPDATE users SET max_concurrent = NULL WHERE id = ?1", params![uid])?;
                    }
                    Some(v) if v.as_i64().is_some() => {
                        conn.execute("UPDATE users SET max_concurrent = ?1 WHERE id = ?2", params![v.as_i64().unwrap(), uid])?;
                    }
                    _ => {}
                }
                if revoke_sessions {
                    conn.execute("DELETE FROM sessions WHERE user_id = ?1", params![uid])?;
                }
                Ok(())
            }) {
                return Some(err_500(e.to_string()));
            }
            log_audit_event(&state, "user_updated", &ctx, "user", &uid, body);
            return Some(ok_json(json!({"status": "updated", "id": uid})));
        } else if *method == Method::DELETE {
            let Some(uid) = decode_segment(rest) else {
                return Some(bad_req("Invalid user identifier"));
            };
            if ctx.role != "super_admin" {
                match store.get_user_by_id(&uid) {
                    Ok(Some(target)) if target.role == "super_admin" => {
                        return Some(forbidden("Super-admin access required."));
                    }
                    Ok(Some(_)) => {}
                    Ok(None) => return Some(not_found("user not found")),
                    Err(_) => return Some(err_500("Unable to look up target user")),
                }
            }
            let deleted = match store
                .with_conn(|conn| Ok(conn.execute("DELETE FROM users WHERE id = ?1", params![uid])? > 0))
            {
                Ok(d) => d,
                Err(e) => return Some(err_500(e.to_string())),
            };
            log_audit_event(&state, "user_deleted", &ctx, "user", &uid, json!({}));
            return if deleted {
                Some(ok_json(json!({"status": "deleted", "id": uid})))
            } else {
                Some(not_found("user not found"))
            };
        }
    }

    // API Keys
    if path == "/admin/api/keys" && *method == Method::GET {
        return Some(ok_json(json!({"keys": store.list_api_keys().unwrap_or_default()})));
    }
    if path == "/admin/api/keys" && *method == Method::POST {
        let user_id = body
            .get("user_id")
            .and_then(Value::as_str)
            .unwrap_or(&ctx.user_id)
            .to_string();
        if ctx.role != "super_admin" {
            match store.get_user_by_id(&user_id) {
                Ok(Some(target)) if target.role == "super_admin" => {
                    return Some(forbidden("Super-admin access required."));
                }
                Ok(Some(_)) => {}
                Ok(None) => return Some(not_found("user not found")),
                Err(_) => return Some(err_500("Unable to look up target user")),
            }
        }
        let policy_json = match parse_and_validate_key_policy(&body) {
            Ok(p) => p,
            Err(msg) => return Some(bad_req(msg)),
        };
        let name = body.get("name").and_then(Value::as_str).unwrap_or("default");
        let raw_key = generate_raw_api_key();
        let rec = ApiKeyRecord {
            id: new_id("key"),
            user_id,
            name: name.to_string(),
            key_hash: hash_api_key(&raw_key),
            key_prefix: key_prefix(&raw_key),
            enabled: true,
            created_at: unix_now_f64(),
            expires_at: body.get("expires_at").and_then(Value::as_f64),
            last_used_at: None,
            total_requests: 0,
            policy_json,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            total_errors: 0,
            total_latency_ms: 0.0,
            max_latency_ms: 0.0,
        };
        if let Err(e) = store.insert_api_key(&rec) {
            return Some(err_500(e.to_string()));
        }
        log_audit_event(&state, "key_created", &ctx, "api_key", &rec.id, json!({"name": rec.name}));
        return Some(ok_json(json!({"api_key": raw_key, "record": rec})));
    }
    if let Some(raw_kid) = path.strip_prefix("/admin/api/keys/") {
        if *method == Method::DELETE {
            if ctx.role != "super_admin" {
                return Some(forbidden("Super-admin access required."));
            }
            let Some(kid) = decode_segment(raw_kid) else {
                return Some(bad_req("Invalid API key identifier"));
            };
            let deleted = match store
                .with_conn(|conn| Ok(conn.execute("DELETE FROM api_keys WHERE id = ?1", params![kid])? > 0))
            {
                Ok(d) => d,
                Err(e) => return Some(err_500(e.to_string())),
            };
            log_audit_event(&state, "key_deleted", &ctx, "api_key", &kid, json!({}));
            return if deleted {
                Some(ok_json(json!({"status": "deleted", "id": kid})))
            } else {
                Some(not_found("api key not found"))
            };
        }
    }

    // Settings (super_admin only; internal keys excluded by list_settings & rejected on PATCH)
    if path == "/admin/api/settings" && *method == Method::GET {
        if ctx.role != "super_admin" {
            return Some(forbidden("Super-admin access required."));
        }
        return Some(match store.list_settings() {
            Ok(settings) => ok_json(json!({"settings": settings})),
            Err(e) => err_500(e.to_string()),
        });
    }
    if path == "/admin/api/settings" && *method == Method::PATCH {
        if ctx.role != "super_admin" {
            return Some(forbidden("Super-admin access required."));
        }
        if let Some(obj) = body.as_object() {
            if let Some(bad_key) = obj.keys().find(|k| is_internal_setting_key(k)) {
                return Some(bad_req(format!("internal setting '{bad_key}' cannot be modified")));
            }
            for (k, v) in obj {
                let s = match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                if let Err(e) = store.set_setting(k, &s) {
                    return Some(err_500(e.to_string()));
                }
            }
        }
        log_operator_event(&state, &ctx, method.as_str(), path, 200);
        return Some(match store.list_settings() {
            Ok(settings) => ok_json(json!({"settings": settings})),
            Err(e) => err_500(e.to_string()),
        });
    }

    // Model configs
    if path == "/admin/api/models" && *method == Method::GET {
        return Some(match store.list_model_configs() {
            Ok(configs) => ok_json(catalog::payload(&configs, &state.cluster.list_nodes(), state.config.health_probe_interval_secs)),
            Err(_) => err_500("Unable to read model policies"),
        });
    }
    if path == "/admin/api/models" && *method == Method::POST {
        let response = catalog::save(store, body);
        log_operator_event(&state, &ctx, method.as_str(), path, response.status().as_u16());
        return Some(response);
    }
    if path == "/admin/api/models/calculate" && *method == Method::POST {
        let weights = body.get("weights_gib").and_then(Value::as_f64).unwrap_or(18.0);
        let overhead = body.get("runtime_overhead_gib").and_then(Value::as_f64).unwrap_or(1.2);
        let dflash = body.get("dflash_gib").and_then(Value::as_f64).unwrap_or(0.45);
        let layers = body.get("num_layers").and_then(Value::as_f64).unwrap_or(40.0);
        let kv_heads = body.get("num_kv_heads").and_then(Value::as_f64).unwrap_or(4.0);
        let head_dim = body.get("head_dim").and_then(Value::as_f64).unwrap_or(256.0);
        let ctx_len = body.get("max_ctx").and_then(Value::as_f64).unwrap_or(32768.0);
        let kv_bytes = match body.get("kv_mode").and_then(Value::as_str).unwrap_or("fp8") {
            "fp16" | "bf16" => 2.0,
            "fp8" | "int8" => 1.0,
            "fp4" | "nvfp4" | "int4" | "e2m1" | "turbo4" => 0.5,
            "turbo3" => 0.375,
            _ => 1.0,
        };
        let keep_l0_k = body.get("keep_l0_k").and_then(Value::as_bool).unwrap_or(false);
        let keep_l0_v = body.get("keep_l0_v").and_then(Value::as_bool).unwrap_or(false);
        let l0_factor = if keep_l0_k && kv_bytes < 2.0 {
            if keep_l0_v { 2.0 } else { 1.0 }
        } else {
            0.0
        };
        let l0_delta_bytes = l0_factor * kv_heads * head_dim * (2.0 - kv_bytes) * ctx_len;
        let kv_gib = (2.0 * layers * kv_heads * head_dim * ctx_len * kv_bytes + l0_delta_bytes)
            / (1024.0_f64.powi(3));
        return Some(ok_json(json!({
            "weights_gib": weights,
            "kv_gib": (kv_gib * 100.0).round() / 100.0,
            "dflash_gib": dflash,
            "runtime_overhead_gib": overhead,
            "total_gib": ((weights + kv_gib + dflash + overhead) * 100.0).round() / 100.0,
        })));
    }
    if path == "/model/update" && *method == Method::POST {
        let model_id = body.get("model_id").and_then(Value::as_str).unwrap_or("").trim();
        if model_id.is_empty() {
            return Some(bad_req("model_id required"));
        }
        let _ = store.with_conn(|conn| {
            conn.execute(
                "INSERT INTO model_configs (model_id, display_name, updated_at) VALUES (?1, ?2, ?3)
                 ON CONFLICT(model_id) DO UPDATE SET display_name = excluded.display_name, updated_at = excluded.updated_at",
                params![
                    model_id,
                    body.get("display_name").and_then(Value::as_str).unwrap_or(model_id),
                    unix_now_f64()
                ],
            )?;
            Ok(())
        });
        return Some(ok_json(json!({"status": "ok", "model_id": model_id})));
    }
    if path == "/model/delete" && *method == Method::POST {
        let model_id = body.get("model_id").and_then(Value::as_str).unwrap_or("").trim();
        let _ = store.with_conn(|conn| {
            conn.execute("DELETE FROM model_configs WHERE model_id = ?1", params![model_id])?;
            Ok(())
        });
        return Some(ok_json(json!({"status": "deleted", "model_id": model_id})));
    }
    if let Some(mid) = path.strip_prefix("/admin/api/models/") {
        if *method == Method::PATCH {
            let Some(id) = decode_segment(mid) else {
                return Some(bad_req("Invalid model identifier"));
            };
            let _ = store.with_conn(|conn| {
                if let Some(en) = body.get("enabled").and_then(Value::as_bool) {
                    conn.execute("UPDATE model_configs SET enabled = ?1, updated_at = ?2 WHERE model_id = ?3", params![en as i64, unix_now_f64(), id])?;
                }
                if let Some(dn) = body.get("display_name").and_then(Value::as_str) {
                    conn.execute("UPDATE model_configs SET display_name = ?1, updated_at = ?2 WHERE model_id = ?3", params![dn, unix_now_f64(), id])?;
                }
                if let Some(mc) = body.get("max_ctx").and_then(Value::as_i64) {
                    conn.execute("UPDATE model_configs SET max_ctx = ?1, updated_at = ?2 WHERE model_id = ?3", params![mc, unix_now_f64(), id])?;
                }
                Ok(())
            });
            return Some(ok_json(json!({"status": "updated", "model_id": id})));
        }
        if *method == Method::DELETE {
            let Some(id) = decode_segment(mid) else {
                return Some(bad_req("Invalid model identifier"));
            };
            let result = store.with_conn(|conn| {
                conn.execute("DELETE FROM model_configs WHERE model_id = ?1", params![id])
            });
            let response = match result {
                Ok(1) => ok_json(json!({"status":"deleted", "model_id": id})),
                Ok(_) => not_found("Unknown model policy"),
                Err(_) => err_500("Unable to delete model policy"),
            };
            log_operator_event(&state, &ctx, method.as_str(), path, response.status().as_u16());
            return Some(response);
        }
    }

    // Node policies
    if path == "/admin/api/policies" && *method == Method::GET {
        return Some(ok_json(json!({"policies": store.list_node_policies().unwrap_or_default()})));
    }
    if let Some(raw_node_name) = path.strip_prefix("/admin/api/policies/") {
        let Some(node_name) = decode_segment(raw_node_name) else {
            return Some(bad_req("Invalid node identifier"));
        };
        if *method == Method::PUT || *method == Method::PATCH {
            if ctx.role != "super_admin" {
                return Some(forbidden("Super-admin access required."));
            }
            let existing = if *method == Method::PATCH {
                store
                    .list_node_policies()
                    .unwrap_or_default()
                    .into_iter()
                    .find(|p| p.node_name == node_name)
            } else {
                None
            };
            let pol = NodePolicyRecord {
                node_name: node_name.clone(),
                hold: body
                    .get("hold")
                    .and_then(Value::as_bool)
                    .unwrap_or_else(|| existing.as_ref().map(|p| p.hold).unwrap_or(false)),
                weight: if body.get("weight").is_some() {
                    body.get("weight").and_then(Value::as_f64)
                } else {
                    existing.as_ref().and_then(|p| p.weight)
                },
                concurrency_cap: if body.get("concurrency_cap").is_some() {
                    body.get("concurrency_cap").and_then(Value::as_i64)
                } else {
                    existing.as_ref().and_then(|p| p.concurrency_cap)
                },
                max_memory_gib: if body.get("max_memory_gib").is_some() {
                    body.get("max_memory_gib").and_then(Value::as_f64)
                } else {
                    existing.as_ref().and_then(|p| p.max_memory_gib)
                },
                url: if body.get("url").is_some() {
                    body.get("url").and_then(Value::as_str).map(ToString::to_string)
                } else {
                    existing.as_ref().and_then(|p| p.url.clone())
                },
                tier: if body.get("tier").is_some() {
                    body.get("tier").and_then(Value::as_str).map(ToString::to_string)
                } else {
                    existing.as_ref().and_then(|p| p.tier.clone())
                },
                max_ctx: if body.get("max_ctx").is_some() {
                    body.get("max_ctx").and_then(Value::as_i64)
                } else {
                    existing.as_ref().and_then(|p| p.max_ctx)
                },
                max_concurrent: if body.get("max_concurrent").is_some() {
                    body.get("max_concurrent").and_then(Value::as_i64)
                } else {
                    existing.as_ref().and_then(|p| p.max_concurrent)
                },
                draining: if body.get("draining").is_some() {
                    body.get("draining").and_then(Value::as_bool).map(|b| b as i64)
                } else {
                    existing.as_ref().and_then(|p| p.draining)
                },
                updated_at: unix_now_f64(),
            };
            let _ = store.with_conn(|conn| {
                conn.execute(
                    "INSERT INTO node_policies (node_name, hold, weight, concurrency_cap, max_memory_gib, url, tier, max_ctx, max_concurrent, draining, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
                     ON CONFLICT(node_name) DO UPDATE SET hold=excluded.hold, weight=excluded.weight, concurrency_cap=excluded.concurrency_cap,
                     max_memory_gib=excluded.max_memory_gib, url=excluded.url, tier=excluded.tier, max_ctx=excluded.max_ctx,
                     max_concurrent=excluded.max_concurrent, draining=excluded.draining, updated_at=excluded.updated_at",
                    params![
                        pol.node_name, pol.hold as i64, pol.weight, pol.concurrency_cap, pol.max_memory_gib,
                        pol.url, pol.tier, pol.max_ctx, pol.max_concurrent, pol.draining, pol.updated_at
                    ],
                )?;
                Ok(())
            });
            state.cluster.upsert_policy(&pol);
            log_audit_event(&state, "policy_updated", &ctx, "node", &node_name, body);
            return Some(ok_json(json!({"policy": pol})));
        }
        if *method == Method::DELETE {
            if ctx.role != "super_admin" {
                return Some(forbidden("Super-admin access required."));
            }
            let _ = store.with_conn(|conn| {
                conn.execute("DELETE FROM node_policies WHERE node_name = ?1", params![node_name])?;
                Ok(())
            });
            state.cluster.remove_policy(&node_name);
            return Some(ok_json(json!({"status": "deleted", "node_name": node_name})));
        }
    }

    // Routing groups & decisions
    if (path == "/admin/api/routing-groups" || path == "/admin/api/routing/groups")
        && *method == Method::GET
    {
        let groups = store.list_routing_groups().unwrap_or_default();
        return Some(ok_json(json!({"groups": groups, "routing_groups": groups})));
    }
    if path == "/admin/api/routing/decisions" && *method == Method::GET {
        return Some(ok_json(json!({"decisions": [], "sticky": {}, "cooldowns": {}})));
    }
    if (path == "/admin/api/routing-groups" || path == "/admin/api/routing/groups")
        && *method == Method::POST
    {
        let name = body.get("name").and_then(Value::as_str).unwrap_or("").trim();
        if name.is_empty() {
            return Some(bad_req("name required"));
        }
        let rec = RoutingGroupRecord {
            name: name.to_string(),
            members_json: body
                .get("members")
                .map(|v| v.to_string())
                .unwrap_or_else(|| "[]".to_string()),
            strategy: body.get("strategy").and_then(Value::as_str).unwrap_or("priority").to_string(),
            description: body.get("description").and_then(Value::as_str).unwrap_or("").to_string(),
            updated_at: unix_now_f64(),
        };
        let _ = store.with_conn(|conn| {
            conn.execute(
                "INSERT INTO routing_groups (name, members_json, strategy, description, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT(name) DO UPDATE SET members_json=excluded.members_json, strategy=excluded.strategy,
                 description=excluded.description, updated_at=excluded.updated_at",
                params![rec.name, rec.members_json, rec.strategy, rec.description, rec.updated_at],
            )?;
            Ok(())
        });
        if let Ok(all) = store.list_routing_groups() {
            state.cluster.apply_routing_groups(&all);
        }
        return Some(ok_json(json!({"routing_group": rec})));
    }
    if let Some(raw_name) = path
        .strip_prefix("/admin/api/routing-groups/")
        .or_else(|| path.strip_prefix("/admin/api/routing/groups/"))
    {
        if *method == Method::DELETE {
            let Some(name) = decode_segment(raw_name) else {
                return Some(bad_req("Invalid routing group identifier"));
            };
            let _ = store.with_conn(|conn| {
                conn.execute("DELETE FROM routing_groups WHERE name = ?1", params![name])?;
                Ok(())
            });
            if let Ok(all) = store.list_routing_groups() {
                state.cluster.apply_routing_groups(&all);
            }
            return Some(ok_json(json!({"status": "deleted", "name": name})));
        }
    }

    // Warm schedules
    if (path == "/admin/api/warm-schedules" || path == "/admin/api/cluster/schedules")
        && *method == Method::GET
    {
        let scheds = store.list_warm_schedules().unwrap_or_default();
        let eval = evaluate_warm_schedules(&scheds, unix_now_f64() as i64);
        let nodes = state.cluster.list_nodes();
        let enriched: Vec<Value> = scheds
            .iter()
            .zip(eval.iter())
            .map(|(s, ev)| {
                let days: Vec<String> = serde_json::from_str(&s.days_json).unwrap_or_default();
                let phase = if !s.enabled {
                    "disabled"
                } else if ev.is_warm {
                    "warm"
                } else {
                    "cold"
                };
                let node_online = nodes
                    .iter()
                    .find(|n| n.name == s.node_name)
                    .map(|n| n.healthy && !n.draining)
                    .unwrap_or(false);
                json!({
                    "node_name": s.node_name,
                    "model_id": s.model_id,
                    "enabled": s.enabled,
                    "timezone": s.timezone,
                    "days": days,
                    "days_json": s.days_json,
                    "warm_start": s.warm_start,
                    "warm_end": s.warm_end,
                    "cold_idle_timeout_sec": s.cold_idle_timeout_sec,
                    "unload_on_cold": s.unload_on_cold,
                    "updated_at": s.updated_at,
                    "phase": phase,
                    "is_warm": ev.is_warm,
                    "local_day": ev.local_day,
                    "local_time": format!("{} {}", ev.local_day, ev.local_hhmm),
                    "node_online": node_online,
                    "last_action": state.cluster.get_warm_reconcile(&s.node_name, &s.model_id).map(|r| r.last_action),
                    "last_action_at": state.cluster.get_warm_reconcile(&s.node_name, &s.model_id).map(|r| r.last_action_at),
                    "last_error": state.cluster.get_warm_reconcile(&s.node_name, &s.model_id).and_then(|r| r.last_error),
                })
            })
            .collect();
        let targets: Vec<Value> = nodes
            .into_iter()
            .map(|n| {
                json!({
                    "node_name": n.name,
                    "healthy": n.healthy && !n.draining,
                    "models": n.models,
                })
            })
            .collect();
        return Some(ok_json(json!({
            "schedules": enriched,
            "warm_schedules": enriched,
            "evaluation": eval,
            "available_targets": targets,
        })));
    }
    let upsert_warm_schedule = |node_name: &str, model_id: &str| -> Response<RespBody> {
        let node_name = node_name.trim();
        let model_id = model_id.trim();
        if node_name.is_empty() || model_id.is_empty() {
            return bad_req("node_name and model_id required");
        }
        let rec = WarmScheduleRecord {
            node_name: node_name.to_string(),
            model_id: model_id.to_string(),
            enabled: body.get("enabled").and_then(Value::as_bool).unwrap_or(true),
            timezone: body.get("timezone").and_then(Value::as_str).unwrap_or("+07:00").to_string(),
            days_json: body
                .get("days")
                .map(|v| v.to_string())
                .unwrap_or_else(|| r#"["mon","tue","wed","thu","fri","sat","sun"]"#.to_string()),
            warm_start: body.get("warm_start").and_then(Value::as_str).unwrap_or("08:00").to_string(),
            warm_end: body.get("warm_end").and_then(Value::as_str).unwrap_or("23:00").to_string(),
            cold_idle_timeout_sec: body.get("cold_idle_timeout_sec").and_then(Value::as_i64).unwrap_or(300),
            unload_on_cold: body.get("unload_on_cold").and_then(Value::as_bool).unwrap_or(false),
            updated_at: unix_now_f64(),
        };
        let _ = store.with_conn(|conn| {
            conn.execute(
                "INSERT INTO warm_schedules (node_name, model_id, enabled, timezone, days_json, warm_start, warm_end, cold_idle_timeout_sec, unload_on_cold, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
                 ON CONFLICT(node_name, model_id) DO UPDATE SET enabled=excluded.enabled, timezone=excluded.timezone,
                 days_json=excluded.days_json, warm_start=excluded.warm_start, warm_end=excluded.warm_end,
                 cold_idle_timeout_sec=excluded.cold_idle_timeout_sec, unload_on_cold=excluded.unload_on_cold,
                 updated_at=excluded.updated_at",
                params![
                    rec.node_name, rec.model_id, rec.enabled as i64, rec.timezone, rec.days_json,
                    rec.warm_start, rec.warm_end, rec.cold_idle_timeout_sec, rec.unload_on_cold as i64, rec.updated_at
                ],
            )?;
            Ok(())
        });
        ok_json(json!({"warm_schedule": rec, "schedule": rec}))
    };

    if (path == "/admin/api/warm-schedules" || path == "/admin/api/cluster/schedules")
        && (*method == Method::POST || *method == Method::PUT)
    {
        let node_name = body.get("node_name").and_then(Value::as_str).unwrap_or("");
        let model_id = body.get("model_id").and_then(Value::as_str).unwrap_or("");
        return Some(upsert_warm_schedule(node_name, model_id));
    }
    if let Some(raw_id) = path
        .strip_prefix("/admin/api/warm-schedules/")
        .or_else(|| path.strip_prefix("/admin/api/cluster/schedules/"))
    {
        let parse_pair = || -> Result<Option<(String, String)>, Response<RespBody>> {
            if let Some((n, m)) = raw_id.split_once(':').or_else(|| raw_id.split_once('/')) {
                match (decode_segment(n), decode_segment(m)) {
                    (Some(dn), Some(dm)) => Ok(Some((dn, dm))),
                    _ => Err(bad_req("Invalid warm schedule identifier")),
                }
            } else {
                let Some(decoded) = decode_segment(raw_id) else {
                    return Err(bad_req("Invalid warm schedule identifier"));
                };
                Ok(decoded
                    .split_once(':')
                    .or_else(|| decoded.split_once('/'))
                    .map(|(n, m)| (n.to_string(), m.to_string())))
            }
        };
        if *method == Method::PUT || *method == Method::POST || *method == Method::PATCH {
            let pair = match parse_pair() {
                Ok(Some(p)) => p,
                Ok(None) => return Some(bad_req("Invalid warm schedule identifier")),
                Err(resp) => return Some(resp),
            };
            return Some(upsert_warm_schedule(&pair.0, &pair.1));
        }
        if *method == Method::DELETE {
            let pair = match parse_pair() {
                Ok(p) => p,
                Err(resp) => return Some(resp),
            };
            if let Some((node_name, model_id)) = pair {
                let _ = store.with_conn(|conn| {
                    conn.execute(
                        "DELETE FROM warm_schedules WHERE node_name = ?1 AND model_id = ?2",
                        params![node_name, model_id],
                    )?;
                    Ok(())
                });
            }
            return Some(ok_json(json!({"status": "deleted", "id": raw_id})));
        }
    }

    // Audit & Operations
    if path == "/admin/api/requests" && *method == Method::GET {
        if ctx.role != "super_admin" {
            return Some(forbidden("Super-admin access required."));
        }
        let mut filter = crate::storage::request_log::RequestLogFilter {
            limit: 100,
            ..Default::default()
        };
        if let Some(q) = uri.query() {
            for pair in q.split('&') {
                if let Some((k, v)) = pair.split_once('=') {
                    let v_spaces = v.replace('+', "%20");
                    let dec = decode_segment(&v_spaces).unwrap_or_else(|| v.replace('+', " "));
                    let trimmed = dec.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    match k {
                        "limit" => {
                            if let Ok(n) = trimmed.parse::<usize>() {
                                filter.limit = n.clamp(1, 500);
                            }
                        }
                        "model" => filter.model = Some(trimmed.to_string()),
                        "user" => filter.user = Some(trimmed.to_string()),
                        "key" => filter.key = Some(trimmed.to_string()),
                        "status" => filter.status = Some(trimmed.to_string()),
                        "q" => filter.query = Some(trimmed.to_string()),
                        _ => {}
                    }
                }
            }
        }
        let (active, items) = state.request_log.list(&filter);
        return Some(ok_json(json!({
            "active_count": state.request_log.active_count(),
            "active": active,
            "items": items,
        })));
    }
    if path == "/admin/api/requests" && *method == Method::DELETE {
        if ctx.role != "super_admin" {
            return Some(forbidden("Super-admin access required."));
        }
        let cleared = state.request_log.clear();
        return Some(ok_json(json!({ "cleared": cleared })));
    }
    if let Some(raw_id) = path.strip_prefix("/admin/api/requests/") {
        if *method == Method::GET {
            if ctx.role != "super_admin" {
                return Some(forbidden("Super-admin access required."));
            }
            let Some(id) = decode_segment(raw_id) else {
                return Some(bad_req("Invalid request id"));
            };
            return Some(match state.request_log.get(&id) {
                Some(entry) => json_response(
                    StatusCode::OK,
                    serde_json::to_string(&entry).unwrap_or_else(|_| "{}".into()),
                ),
                None => not_found("Request log entry not found"),
            });
        }
    }
    if path == "/admin/api/audit" && *method == Method::GET {
        if ctx.role != "super_admin" {
            return Some(forbidden("Super-admin access required."));
        }
        return Some(ok_json(json!({
            "audit_events": store.list_audit_events().unwrap_or_default(),
            "operator_events": store.list_operator_events().unwrap_or_default(),
        })));
    }
    if let Some(suffix) = path.strip_prefix("/admin/api/operations/") {
        let is_super_admin = ctx.role == "super_admin";
        if *method == Method::GET {
            return match suffix {
                "overview" => {
                    let cluster_payload = cluster_admin_payload();
                    let policies = store.list_node_policies().unwrap_or_default();
                    let mut node_policies_map = serde_json::Map::new();
                    for p in &policies {
                        if let Ok(v) = serde_json::to_value(p) {
                            node_policies_map.insert(p.node_name.clone(), v);
                        }
                    }
                    let nodes = cluster_payload
                        .get("nodes")
                        .cloned()
                        .unwrap_or_else(|| json!([]));
                    Some(ok_json(json!({
                        "role": ctx.role,
                        "is_super_admin": is_super_admin,
                        "cluster_supported": true,
                        "cluster": cluster_payload,
                        "nodes": nodes,
                        "policies": policies,
                        "node_policies": Value::Object(node_policies_map),
                        "routing_groups": store.list_routing_groups().unwrap_or_default(),
                        "warm_schedules": store.list_warm_schedules().unwrap_or_default(),
                        "usage_by_model": store.list_usage_by_model().unwrap_or_default(),
                    })))
                }
                "sessions" => {
                    if !is_super_admin {
                        return Some(forbidden("Super-admin access required."));
                    }
                    let now_secs = unix_now_f64() as i64;
                    let users_by_id: HashMap<String, (String, String)> = store
                        .list_users()
                        .unwrap_or_default()
                        .into_iter()
                        .map(|u| (u.id, (u.username, u.role)))
                        .collect();
                    let sessions: Vec<Value> = store
                        .list_sessions()
                        .unwrap_or_default()
                        .into_iter()
                        .filter(|s| s.expires_at > now_secs)
                        .map(|s| {
                            let (username, role) = users_by_id
                                .get(&s.user_id)
                                .cloned()
                                .unwrap_or_else(|| (s.user_id.clone(), "user".to_string()));
                            json!({
                                "id": s.id,
                                "user_id": s.user_id,
                                "username": username,
                                "role": role,
                                "expires_at": s.expires_at,
                            })
                        })
                        .collect();
                    Some(ok_json(json!({ "sessions": sessions })))
                }
                "audit" => {
                    if !is_super_admin {
                        return Some(forbidden("Super-admin access required."));
                    }
                    let limit: usize = query_param(uri, "limit")
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(100)
                        .clamp(1, 500);
                    let before: Option<i64> =
                        query_param(uri, "before").and_then(|v| v.parse::<i64>().ok());
                    let all_op_events = store.list_operator_events().unwrap_or_default();
                    let mut filtered: Vec<_> = all_op_events
                        .iter()
                        .rev()
                        .filter(|e| before.map(|b| e.id < b).unwrap_or(true))
                        .take(limit)
                        .cloned()
                        .collect();
                    let next_before = filtered.last().map(|e| e.id);
                    let events = std::mem::take(&mut filtered);
                    Some(ok_json(json!({
                        "events": events,
                        "next_before": next_before,
                        "audit_events": store.list_audit_events().unwrap_or_default(),
                        "operator_events": all_op_events,
                    })))
                }
                "export" => {
                    if !is_super_admin {
                        return Some(forbidden("Super-admin access required."));
                    }
                    Some(ok_json(json!({
                        "users": store.list_users().unwrap_or_default(),
                        "settings": store.list_settings().unwrap_or_default(),
                        "model_configs": store.list_model_configs().unwrap_or_default(),
                        "node_policies": store.list_node_policies().unwrap_or_default(),
                        "routing_groups": store.list_routing_groups().unwrap_or_default(),
                        "warm_schedules": store.list_warm_schedules().unwrap_or_default(),
                        "cluster": cluster_admin_payload(),
                    })))
                }
                _ => Some(not_found("unknown operations endpoint")),
            };
        }
        if *method == Method::POST {
            if !is_super_admin {
                return Some(forbidden("Super-admin access required."));
            }
            return match suffix {
                "sessions/revoke" => {
                    let sid = body
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim();
                    if sid.is_empty() {
                        return Some(bad_req("session id is required"));
                    }
                    let deleted = store
                        .with_conn(|conn| {
                            conn.execute("DELETE FROM sessions WHERE id = ?1", params![sid])
                        })
                        .unwrap_or(0);
                    log_operator_event(&state, &ctx, "POST", path, 200);
                    Some(ok_json(json!({
                        "status": "revoked",
                        "id": sid,
                        "revoked": deleted,
                    })))
                }
                "sessions/revoke-user" => {
                    let uid = body
                        .get("user_id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim();
                    if uid.is_empty() {
                        return Some(bad_req("user_id is required"));
                    }
                    let deleted = store
                        .with_conn(|conn| {
                            conn.execute("DELETE FROM sessions WHERE user_id = ?1", params![uid])
                        })
                        .unwrap_or(0);
                    log_operator_event(&state, &ctx, "POST", path, 200);
                    Some(ok_json(json!({
                        "status": "revoked",
                        "user_id": uid,
                        "revoked": deleted,
                    })))
                }
                "node-policy" => {
                    let node_name = body
                        .get("node")
                        .or_else(|| body.get("node_name"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim();
                    if node_name.is_empty() {
                        return Some(bad_req("node is required"));
                    }
                    let existing = store
                        .list_node_policies()
                        .unwrap_or_default()
                        .into_iter()
                        .find(|p| p.node_name == node_name);
                    let pol = NodePolicyRecord {
                        node_name: node_name.to_string(),
                        hold: body
                            .get("hold")
                            .and_then(Value::as_bool)
                            .unwrap_or_else(|| existing.as_ref().map(|p| p.hold).unwrap_or(false)),
                        weight: if body.get("weight").is_some() {
                            body.get("weight").and_then(Value::as_f64)
                        } else {
                            existing.as_ref().and_then(|p| p.weight)
                        },
                        concurrency_cap: if body.get("concurrency_cap").is_some() {
                            body.get("concurrency_cap").and_then(Value::as_i64)
                        } else {
                            existing.as_ref().and_then(|p| p.concurrency_cap)
                        },
                        max_memory_gib: if body.get("max_memory_gib").is_some() {
                            body.get("max_memory_gib").and_then(Value::as_f64)
                        } else {
                            existing.as_ref().and_then(|p| p.max_memory_gib)
                        },
                        url: if body.get("url").is_some() {
                            body.get("url").and_then(Value::as_str).map(ToString::to_string)
                        } else {
                            existing.as_ref().and_then(|p| p.url.clone())
                        },
                        tier: if body.get("tier").is_some() {
                            body.get("tier").and_then(Value::as_str).map(ToString::to_string)
                        } else {
                            existing.as_ref().and_then(|p| p.tier.clone())
                        },
                        max_ctx: if body.get("max_ctx").is_some() {
                            body.get("max_ctx").and_then(Value::as_i64)
                        } else {
                            existing.as_ref().and_then(|p| p.max_ctx)
                        },
                        max_concurrent: if body.get("max_concurrent").is_some() {
                            body.get("max_concurrent").and_then(Value::as_i64)
                        } else {
                            existing.as_ref().and_then(|p| p.max_concurrent)
                        },
                        draining: if body.get("draining").is_some() {
                            body.get("draining").and_then(Value::as_bool).map(|b| b as i64)
                        } else {
                            existing.as_ref().and_then(|p| p.draining)
                        },
                        updated_at: unix_now_f64(),
                    };
                    let _ = store.with_conn(|conn| {
                        conn.execute(
                            "INSERT INTO node_policies (node_name, hold, weight, concurrency_cap, max_memory_gib, url, tier, max_ctx, max_concurrent, draining, updated_at)
                             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
                             ON CONFLICT(node_name) DO UPDATE SET hold=excluded.hold, weight=excluded.weight, concurrency_cap=excluded.concurrency_cap,
                             max_memory_gib=excluded.max_memory_gib, url=excluded.url, tier=excluded.tier, max_ctx=excluded.max_ctx,
                             max_concurrent=excluded.max_concurrent, draining=excluded.draining, updated_at=excluded.updated_at",
                            params![
                                pol.node_name, pol.hold as i64, pol.weight, pol.concurrency_cap, pol.max_memory_gib,
                                pol.url, pol.tier, pol.max_ctx, pol.max_concurrent, pol.draining, pol.updated_at
                            ],
                        )?;
                        Ok(())
                    });
                    state.cluster.upsert_policy(&pol);
                    log_operator_event(&state, &ctx, "POST", path, 200);
                    log_audit_event(&state, "policy_updated", &ctx, "node", &pol.node_name, body);
                    Some(ok_json(json!({"policy": pol})))
                }
                _ => Some(not_found("unknown operations endpoint")),
            };
        }
    }

    // Usage flush
    if path == "/admin/api/flush" && *method == Method::POST {
        if let Some(buf) = &state.usage_buffer {
            match buf.flush_now(store) {
                Ok(stats) => {
                    return Some(ok_json(json!({
                        "status": "flushed",
                        "users_flushed": stats.users_flushed,
                        "keys_flushed": stats.keys_flushed,
                        "models_flushed": stats.models_flushed,
                    })));
                }
                Err(e) => return Some(err_500(e.to_string())),
            }
        }
        return Some(ok_json(json!({"status": "noop"})));
    }

    None
}

fn percent_encode_uri_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        let unreserved = byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~');
        if unreserved {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

fn build_totp_qr_svg_data_uri(username: &str, secret: &str) -> Result<(String, String), String> {
    let account = if username.trim().is_empty() {
        "user"
    } else {
        username.trim()
    };
    let encoded_account = percent_encode_uri_component(account);
    let otpauth_uri = format!(
        "otpauth://totp/Zako:{encoded_account}?secret={secret}&issuer=Zako&algorithm=SHA1&digits=6&period=30"
    );
    let code = qrcode::QrCode::new(otpauth_uri.as_bytes())
        .map_err(|e| format!("failed to generate TOTP QR code: {e}"))?;
    let svg = code
        .render::<qrcode::render::svg::Color>()
        .min_dimensions(220, 220)
        .quiet_zone(true)
        .dark_color(qrcode::render::svg::Color("#111111"))
        .light_color(qrcode::render::svg::Color("#ffffff"))
        .build();
    let qr_svg_data_uri = format!(
        "data:image/svg+xml;base64,{}",
        BASE64_STANDARD.encode(svg.as_bytes())
    );
    Ok((otpauth_uri, qr_svg_data_uri))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_documentation_respects_roles() {
        let html = br#"<nav><a data-doc-role="user" href="/docs/user">User</a><a data-doc-role="admin" href="/docs/admin">Admin</a><a data-doc-role="super_admin" href="/docs/ops">Ops</a></nav>"#;
        let u = String::from_utf8(filter_documentation(html, "user")).unwrap();
        assert!(u.contains("User"));
        assert!(!u.contains("Admin"));
        assert!(!u.contains("Ops"));

        let a = String::from_utf8(filter_documentation(html, "admin")).unwrap();
        assert!(a.contains("User"));
        assert!(a.contains("Admin"));
        assert!(!a.contains("Ops"));

        let s = String::from_utf8(filter_documentation(html, "super_admin")).unwrap();
        assert!(s.contains("Ops"));
    }

    #[test]
    fn ui_asset_lookup_covers_core_routes() {
        assert_eq!(lookup_ui_asset("/chat"), Some(("chat_ui.html", "text/html; charset=utf-8")));
        assert_eq!(lookup_ui_asset("/admin/admin_ui.js"), Some(("admin_ui.js", "application/javascript; charset=utf-8")));
        assert_eq!(lookup_ui_asset("/docs/operations"), Some(("docs/operations.html", "text/html; charset=utf-8")));
        assert!(lookup_ui_asset("/nonexistent").is_none());
    }

    #[test]
    fn system_resources_and_cluster_payload_report_healthy_status() {
        let cluster = ClusterState::new(&[], &[]);
        cluster.apply_heartbeat(
            "node-a",
            &json!({
                "url": "http://127.0.0.1:9001",
                "ready": true,
                "max_slots": 4,
                "free_slots": 4,
                "models": ["model-a"],
                "system_resources": {"hostname": "host-a", "timestamp": 100.0},
            }),
            100.0,
        );
        cluster.apply_heartbeat(
            "node-b",
            &json!({
                "url": "http://127.0.0.1:9002",
                "ready": false,
                "models": ["model-b"],
            }),
            100.0,
        );
        cluster.apply_heartbeat(
            "node-c",
            &json!({
                "url": "http://127.0.0.1:9003",
                "ready": true,
            }),
            100.0,
        );
        cluster.update_node_fields("node-c", &json!({"draining": true}));
        cluster.apply_heartbeat(
            "node-d",
            &json!({
                "url": "http://127.0.0.1:9004",
                "ready": true,
            }),
            100.0,
        );
        cluster.update_node_fields("node-d", &json!({"hold": true}));

        let sr = build_system_resources_payload(&cluster);
        assert!(sr.get("timestamp").and_then(Value::as_f64).is_some());
        let nodes = sr["nodes"].as_array().expect("nodes array");
        assert_eq!(nodes.len(), 4);

        let by_name = |name: &str| {
            nodes
                .iter()
                .find(|n| n["name"].as_str() == Some(name))
                .expect("node present")
        };
        assert_eq!(by_name("node-a")["status"], "healthy");
        assert_ne!(by_name("node-a")["status"], "unknown");
        assert_eq!(by_name("node-a")["url"], "http://127.0.0.1:9001");
        assert_eq!(by_name("node-a")["tier"], "auto");
        assert_eq!(by_name("node-b")["status"], "unhealthy");
        assert_eq!(by_name("node-c")["status"], "draining");
        assert_eq!(by_name("node-d")["status"], "degraded");

        let cl = build_cluster_admin_payload(&cluster.status(), &json!({}), |_| false);
        assert_eq!(cl["node_registration_supported"], false);
        assert_eq!(cl["cooldown_reset_supported"], false);
        assert_eq!(cl["healthy_nodes"], 3);
        assert_eq!(cl["total_nodes"], 4);
        assert_eq!(cl["eligible_nodes"], 1);
        assert_eq!(cl["held_nodes"], 1);
        let cl_nodes = cl["nodes"].as_array().expect("cluster nodes array");
        let cl_a = cl_nodes
            .iter()
            .find(|n| n["name"].as_str() == Some("node-a"))
            .unwrap();
        assert_eq!(cl_a["status"], "healthy");
        assert_eq!(cl_a["url"], "http://127.0.0.1:9001");
        assert_eq!(cl_a["enabled"], true);
        assert_eq!(cl_a["operator_hold"], false);
        assert_eq!(cl_a["execution_slots"], 4);
        assert_eq!(cl_a["effective_concurrency"], 4);
        let cl_d = cl_nodes
            .iter()
            .find(|n| n["name"].as_str() == Some("node-d"))
            .unwrap();
        assert_eq!(cl_d["operator_hold"], true);
        assert_eq!(cl_d["status"], "degraded");
    }

    #[tokio::test]
    async fn api_me_returns_nested_user_and_quotas_when_password_change_pending() {
        let store = Arc::new(AccessStore::open_in_memory().expect("in-memory store"));
        let now = unix_now_f64();
        let user = UserRecord {
            id: "usr_me_test".to_string(),
            username: "admin_me".to_string(),
            role: "admin".to_string(),
            enabled: true,
            max_ctx: Some(65_536),
            max_tokens: Some(8_192),
            max_rpm: Some(120),
            max_concurrent: Some(8),
            allowed_models: r#"["*"]"#.to_string(),
            total_requests: 4,
            total_prompt_tokens: 100,
            total_completion_tokens: 200,
            created_at: now,
            last_seen_at: Some(now),
            email: Some("admin@example.test".to_string()),
            password_hash: None,
            must_change_password: true,
            total_errors: 0,
            total_latency_ms: 400.0,
            max_latency_ms: 150.0,
            totp_secret: None,
            totp_enabled: true,
            totp_pending_secret: None,
            totp_last_step: -1,
        };
        store.insert_user(&user).expect("insert user");
        let exp = (now as i64) + 3600;
        store
            .insert_session(&SessionRecord {
                id: "sess_me_test".to_string(),
                user_id: user.id.clone(),
                expires_at: exp,
            })
            .expect("insert session");

        let mut fe = FeState::new(crate::config::FeConfig::default());
        let secret = fe.session_secret_bytes();
        fe.auth = Some(Arc::new(crate::auth::Authenticator::new(
            Arc::clone(&store),
            secret.clone(),
            None,
            None,
        )));
        fe.store = Some(Arc::clone(&store));
        let state = Arc::new(fe);

        let token = sign_session_token(
            &secret,
            &SessionPayload {
                uid: user.id.clone(),
                role: user.role.clone(),
                sid: "sess_me_test".to_string(),
                iat: now as i64,
                exp,
            },
        )
        .expect("sign session");
        let mut headers = HeaderMap::new();
        headers.insert(
            hyper::header::COOKIE,
            format!("{}={token}", crate::auth::session::SESSION_COOKIE_NAME)
                .parse()
                .unwrap(),
        );
        let uri: Uri = "/api/me".parse().unwrap();
        let resp = handle_admin_route(state, &Method::GET, "/api/me", &uri, &headers, &Bytes::new())
            .expect("handled /api/me");
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let body: Value = serde_json::from_slice(&bytes).expect("valid json");

        assert_eq!(body["user"]["id"], "usr_me_test");
        assert_eq!(body["user"]["username"], "admin_me");
        assert_eq!(body["user"]["role"], "admin");
        assert_eq!(body["user"]["is_admin"], true);
        assert_eq!(body["user"]["must_change_password"], true);
        assert_eq!(body["user"]["totp_enabled"], true);
        assert_eq!(body["user"]["avg_latency_ms"], 100.0);
        assert_eq!(body["quotas"]["max_ctx"], 65_536);
        assert_eq!(body["quotas"]["max_tokens"], 8_192);
        assert_eq!(body["quotas"]["max_rpm"], 120);
        assert_eq!(body["quotas"]["max_concurrent"], 8);
        assert_eq!(body["quotas"]["allowed_models"], json!(["*"]));
        assert_eq!(body["live"]["active_requests"], 0);
        assert_eq!(body["live"]["rpm_used"], 0);
        assert!(body["by_model"].is_array());
        assert!(body["by_key"].is_array());
        assert_eq!(body["user_id"], "usr_me_test");
        assert_eq!(body["is_admin"], true);
        assert_eq!(body["must_change_password"], true);
    }

    fn login_fixture() -> Arc<FeState> {
        let store = Arc::new(AccessStore::open_in_memory().expect("in-memory store"));
        let now = unix_now_f64();
        let pw_hash = hash_password("correct-horse-battery").expect("hash password");
        let user = UserRecord {
            id: "usr_https_test".to_string(),
            username: "https_user".to_string(),
            role: "user".to_string(),
            enabled: true,
            max_ctx: Some(32_768),
            max_tokens: Some(4_096),
            max_rpm: Some(60),
            max_concurrent: Some(4),
            allowed_models: r#"["*"]"#.to_string(),
            total_requests: 0,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            created_at: now,
            last_seen_at: None,
            email: Some("login@example.test".to_string()),
            password_hash: Some(pw_hash),
            must_change_password: false,
            total_errors: 0,
            total_latency_ms: 0.0,
            max_latency_ms: 0.0,
            totp_secret: None,
            totp_enabled: false,
            totp_pending_secret: None,
            totp_last_step: -1,
        };
        store.insert_user(&user).expect("insert user");

        let mut fe = FeState::new(crate::config::FeConfig::default());
        let secret = fe.session_secret_bytes();
        fe.auth = Some(Arc::new(crate::auth::Authenticator::new(
            Arc::clone(&store),
            secret,
            None,
            None,
        )));
        fe.store = Some(Arc::clone(&store));
        Arc::new(fe)
    }

    fn admin_fixture() -> (Arc<FeState>, HeaderMap) {
        let state = login_fixture();
        state.store.as_ref().unwrap().with_conn(|conn| {
            conn.execute("UPDATE users SET role='admin'", [])?;
            Ok(())
        }).unwrap();
        let login = handle_admin_route(
            state.clone(), &Method::POST, "/auth/login", &"/auth/login".parse().unwrap(), &HeaderMap::new(),
            &Bytes::from(json!({"identifier":"https_user", "password":"correct-horse-battery"}).to_string()),
        ).unwrap();
        let cookie = login.headers()[SET_COOKIE].to_str().unwrap().split(';').next().unwrap();
        let mut headers = HeaderMap::new();
        headers.insert(hyper::header::COOKIE, cookie.parse().unwrap());
        (state, headers)
    }

    #[tokio::test]
    async fn catalog_crud_and_observations() {
        let (state, headers) = admin_fixture();
        let store = state.store.as_ref().unwrap();
        let path = "/admin/api/models";
        let request = |method, path: &str, body: Value| {
            handle_admin_route(state.clone(), &method, path, &path.parse().unwrap(), &headers,
                &Bytes::from(body.to_string())).expect("model route")
        };
        let get = |path: &str| {
            let response = request(Method::GET, path, Value::Null);
            async move {
                assert_eq!(response.status(), StatusCode::OK);
                serde_json::from_slice::<Value>(&response.into_body().collect().await.unwrap().to_bytes()).unwrap()
            }
        };
        let policy = json!({
            "model_id":"org/qwen+%20", "display_name":"Qwen4", "enabled":true, "keep_hot":false,
            "max_ctx":131072, "max_tokens":32768, "idle_timeout_sec":300, "rpm_limit":20, "tpm_limit":5000
        });
        assert_eq!(handle_admin_route(state.clone(), &Method::POST, path, &path.parse().unwrap(),
            &HeaderMap::new(), &Bytes::from(policy.to_string())).unwrap().status(), StatusCode::UNAUTHORIZED);
        assert_eq!(request(Method::POST, path, policy.clone()).status(), StatusCode::OK);
        store.with_conn(|c| c.execute("UPDATE model_configs SET max_slots=9, notes='retain'", [])).unwrap();
        let mut edit = policy.clone();
        edit["enabled"] = json!(false);
        edit["keep_hot"] = json!(true);
        edit["rpm_limit"] = Value::Null;
        edit["tpm_limit"] = json!(12000);
        edit["max_ctx"] = json!(65536);
        edit["max_tokens"] = json!(8192);
        edit["idle_timeout_sec"] = json!(900);
        edit["display_name"] = json!("Updated");
        assert_eq!(request(Method::POST, path, edit.clone()).status(), StatusCode::OK);
        let saved = get(path).await;
        for (key, value) in edit.as_object().unwrap() {
            assert_eq!(&saved["models"][0][key], value, "{key}");
        }
        assert_eq!(saved["models"][0]["notes"], "retain");
        assert_eq!(saved["models"][0]["max_slots"], 9);
        for (field, invalid) in [("model_id", json!(" ")), ("max_ctx", json!(-1)),
            ("max_tokens", json!(0)), ("idle_timeout_sec", json!(86401)), ("enabled", json!(1)),
            ("keep_hot", json!("false")), ("rpm_limit", json!(-1)), ("tpm_limit", json!(0.1))] {
            let mut bad = policy.clone();
            bad[field] = invalid;
            assert_eq!(request(Method::POST, path, bad).status(), StatusCode::BAD_REQUEST, "{field}");
        }
        assert_eq!(get(path).await, saved);
        for (id, tokens) in [("gemma12", 32768), ("gemma26", 8192), ("org/qwen+%20", 32768)] {
            let mut payload = policy.clone();
            payload["model_id"] = json!(id);
            payload["max_tokens"] = json!(tokens);
            assert_eq!(request(Method::POST, path, payload).status(), StatusCode::OK);
        }
        let now = unix_now_f64();
        let qwen = json!({"id":"org/qwen+%20", "engine_loaded":false, "pin":false,
            "idle_timeout_sec":1800, "execution_slots":1, "private":"SECRET"});
        state.cluster.apply_heartbeat("one", &json!({
            "models":["gemma12", "org/qwen+%20", "org/qwen+%20", "*", "extra"],
            "model_metadata":[qwen, {"id":"gemma12", "context_window":65536, "engine_loaded":false},
                {"id":"extra", "pin":"SECRET"}, {"id":"obsolete"}]
        }), now);
        state.cluster.apply_heartbeat("two", &json!({"models":[
            {"id":"gemma26", "max_output_tokens":32768},
            {"id":"org/qwen+%20", "pin":true, "engine_loaded":true, "max_slots":99, "idle_timeout_sec":300}
        ]}), now);
        state.cluster.apply_heartbeat("down", &json!({"ready":false, "models":[qwen, "offline"]}), now);
        state.cluster.apply_heartbeat("old", &json!({"models":[qwen, "stale"]}), now - 3600.0);
        let data = get(path).await;
        assert!(!data.to_string().contains("SECRET"));
        assert_eq!(data["observed_models"].as_array().unwrap().len(), 4);
        assert_eq!(data["unplanned_models"][0]["model_id"], "extra");
        assert_eq!(data["config_drift"]["unplanned_count"], 1);
        assert_eq!(data["config_drift"]["drifted_models"], 3);
        let rows = data["models"].as_array().unwrap();
        for (row, count) in rows.iter().zip([1, 1, 2]) {
            assert_eq!(row["observed"]["worker_count"], count);
            assert!(data["observed_models"].as_array().unwrap().contains(&row["observed"]));
        }
        assert_eq!(rows[0]["observed"]["loaded_count"], 0);
        assert_eq!(rows[0]["observed"]["load_reports"], 1);
        assert_eq!(rows[1]["observed"]["load_reports"], 0);
        assert_eq!(rows[0]["drift"]["diffs"][0]["observed"], 65536);
        assert_eq!(rows[1]["drift"]["diffs"][0]["observed"], 32768);
        assert_eq!(rows[2]["observed"]["loaded_count"], 1);
        assert!(rows[2]["observed"]["execution_slots"].is_null());
        let diffs = rows[2]["drift"]["diffs"].as_array().unwrap();
        assert_eq!(diffs.len(), 2);
        assert!(diffs.iter().any(|d| d["field"] == "idle_timeout_sec" && d["planned"] == 300 && d["observed"] == json!([300,1800])));
        assert!(diffs.iter().any(|d| d["field"] == "keep_hot"));
        let summary = get("/admin/api/summary").await;
        for key in ["models", "observed_models", "unplanned_models", "config_drift"] {
            assert_eq!(data[key], summary[key]);
        }
        let cluster = get("/admin/api/cluster").await;
        assert_eq!(cluster["observed_models"], data["observed_models"]);
        assert_eq!(cluster["unplanned_models"], data["unplanned_models"]);
        state.cluster.apply_heartbeat("one", &json!({"models":[]}), now);
        state.cluster.delete_node("two");
        let empty = get(path).await;
        assert_eq!(empty["observed_models"], json!([]));
        assert_eq!(empty["models"][2]["observed"]["worker_count"], 0);
        assert_eq!(empty["config_drift"]["unserved_count"], 3);
        assert_eq!(request(Method::DELETE, "/admin/api/models/%zz", Value::Null).status(), StatusCode::BAD_REQUEST);
        let target = "/admin/api/models/org%2Fqwen%2B%2520";
        assert_eq!(request(Method::DELETE, target, Value::Null).status(), StatusCode::OK);
        assert_eq!(get(path).await["models"].as_array().unwrap().len(), 2);
        assert_eq!(request(Method::DELETE, target, Value::Null).status(), StatusCode::NOT_FOUND);
        store.with_conn(|c| c.execute("DROP TABLE model_configs", [])).unwrap();
        for response in [request(Method::POST, path, policy), request(Method::DELETE, target, Value::Null),
            request(Method::GET, path, Value::Null)] {
            assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        }
    }

    #[tokio::test]
    async fn drain_and_delete_decode_one_node_segment() {
        let (state, headers) = admin_fixture();
        let name = "node a+%20";
        let path = "/admin/api/cluster/nodes/node%20a%2B%2520";
        state.cluster.apply_heartbeat(name, &json!({"url":"http://worker.invalid"}), 1.0);
        let request = |method, path: &str, body: Value| {
            handle_admin_route(state.clone(), &method, path, &path.parse().unwrap(), &headers,
                &Bytes::from(body.to_string())).unwrap().status()
        };
        for draining in [true, false] {
            assert_eq!(request(Method::PATCH, path, json!({"draining": draining})), StatusCode::OK);
            assert_eq!(state.cluster.get_node(name).unwrap().draining, draining);
        }
        assert_eq!(request(Method::PATCH, &format!("{path}/drain"), json!({"draining": true})), StatusCode::NOT_FOUND);
        assert_eq!(request(Method::DELETE, path, json!({})), StatusCode::OK);
        assert!(state.cluster.get_node(name).is_none());
    }

    #[tokio::test]
    async fn model_controls_require_admin_and_only_send_worker_credentials() {
        use hyper::server::conn::http1;
        use hyper::service::service_fn;
        use hyper_util::rt::TokioIo;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let mut state = login_fixture();
        let path = "/admin/api/cluster/nodes/node%20a/models/org%2Fm%2B%25/warm";
        state.cluster.apply_heartbeat("node a", &json!({
            "url": origin, "models": ["org/m+%", "other"],
        }), 1.0);
        let mut headers = HeaderMap::new();
        assert_eq!(handle_model_control(&state, path, &headers).await.status(), StatusCode::UNAUTHORIZED);
        let login = handle_admin_route(
            state.clone(), &Method::POST, "/auth/login", &"/auth/login".parse().unwrap(), &headers,
            &Bytes::from(json!({"identifier":"https_user", "password":"correct-horse-battery"}).to_string()),
        ).unwrap();
        let cookie = login.headers()[SET_COOKIE].to_str().unwrap().split(';').next().unwrap();
        headers.insert(hyper::header::COOKIE, cookie.parse().unwrap());
        headers.insert("x-zako-worker-secret", "browser-value".parse().unwrap());
        assert_eq!(handle_model_control(&state, path, &headers).await.status(), StatusCode::FORBIDDEN);
        state.store.as_ref().unwrap().with_conn(|conn| {
            conn.execute("UPDATE users SET role='admin', allowed_models=?1", params![r#"["org/*"]"#])?;
            Ok(())
        }).unwrap();
        assert_eq!(handle_model_control(&state, path, &headers).await.status(), StatusCode::SERVICE_UNAVAILABLE);
        Arc::get_mut(&mut state).unwrap().config.worker_secret = Some("only-worker".into());
        for (invalid, expected) in [
            (path.replace("org%2Fm%2B%25", "other"), StatusCode::FORBIDDEN),
            (path.replace("node%20a", "missing"), StatusCode::NOT_FOUND),
            (path.replace("m%2B", "missing"), StatusCode::NOT_FOUND),
            (path.replace("%25", "%zz"), StatusCode::BAD_REQUEST),
            (path.replace("warm", "other"), StatusCode::NOT_FOUND),
        ] {
            assert_eq!(handle_model_control(&state, &invalid, &headers).await.status(), expected);
        }
        let server = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            http1::Builder::new().serve_connection(TokioIo::new(socket), service_fn(
                |request: hyper::Request<hyper::body::Incoming>| async move {
                    assert_eq!(request.method(), Method::POST);
                    assert_eq!(request.headers()["x-zako-worker-secret"], "only-worker");
                    assert!(!request.headers().contains_key("cookie"));
                    assert!(!request.headers().contains_key("authorization"));
                    let (status, engine) = match request.uri().path() {
                        "/internal/models/warm" => (200, "ready"),
                        "/internal/models/unload" => (409, "loading"),
                        _ => panic!("unexpected path"),
                    };
                    let bytes = request.into_body().collect().await.unwrap().to_bytes();
                    assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap(), json!({"model_id":"org/m+%"}));
                    let body = json!({"error":"/private/only-worker", "data":[
                        {"id":"org/m+%", "engine_state":engine}, {"id":"other", "engine_state":"unloaded"}
                    ]});
                    Ok::<_, std::convert::Infallible>(Response::builder().status(status)
                        .body(Full::new(Bytes::from(body.to_string()))).unwrap())
                },
            )).await.unwrap();
        });
        for (action, status, engine) in [("warm", 200, "ready"), ("unload", 409, "loading")] {
            let response = handle_model_control(&state, &path.replace("warm", action), &headers).await;
            assert_eq!(response.status(), status);
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            assert!(!String::from_utf8_lossy(&bytes).contains("only-worker"));
            let node = state.cluster.get_node("node a").unwrap().to_admin_json();
            assert_eq!(node["model_details"][0]["engine_state"], engine);
            assert_eq!(node["model_details"][1]["engine_state"], "unloaded");
        }
        server.abort();
        let _ = server.await;
        let response = handle_model_control(&state, path, &headers).await;
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        let node = state.cluster.get_node("node a").unwrap().to_admin_json();
        assert!(node["model_details"][0].get("engine_state").is_none());
        state.cluster.update_node_fields("node a", &json!({"url":"http://unregistered.invalid"}));
        state.cluster.record_models_probe(&state.cluster.get_node("node a").unwrap(), &[json!({"id":"org/m+%"})]);
        assert_eq!(handle_model_control(&state, path, &headers).await.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn dashboard_login_accepts_identifiers_and_challenges_for_totp() {
        let state = login_fixture();
        let login = |body: Value| {
            handle_admin_route(
                state.clone(), &Method::POST, "/auth/login", &"/auth/login".parse().unwrap(),
                &HeaderMap::new(), &Bytes::from(body.to_string()),
            ).unwrap()
        };
        let password = "correct-horse-battery";
        for (key, value) in [
            ("identifier", " https_user "), ("identifier", "LOGIN@example.test"),
            ("username", "https_user"), ("email", "login@example.test"),
        ] {
            let response = login(json!({(key): value, "password": password}));
            assert_eq!(response.status(), StatusCode::OK);
            assert!(response.headers().contains_key(SET_COOKIE));
        }
        let secret = generate_totp_secret(20).unwrap();
        state.store.as_ref().unwrap().with_conn(|conn| {
            conn.execute(
                "UPDATE users SET totp_enabled=1, totp_secret=?1, must_change_password=1",
                params![secret],
            )?;
            Ok(())
        }).unwrap();
        for (pw, challenge) in [("wrong", false), (password, true)] {
            let response = login(json!({"identifier":"https_user", "password":pw}));
            assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
            assert!(!response.headers().contains_key(SET_COOKIE));
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["error"]["code"] == "totp_required", challenge);
            assert_eq!(body["error"]["totp_required"] == true, challenge);
        }
        let code = crate::auth::totp::compute_totp_code(&secret, unix_now_f64() as u64, 30, 6).unwrap();
        let response = login(json!({"identifier":"https_user", "password":password, "totp_code":code}));
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["must_change_password"], true);
        assert_eq!(body["user"]["must_change_password"], true);
    }

    #[tokio::test]
    async fn login_and_logout_respect_x_forwarded_proto_for_secure_cookie() {
        let mut state = login_fixture();
        // Verify spoofed X-Forwarded-Proto is ignored by default (trust_proxy = false)
        assert!(!state.config.trust_proxy);
        Arc::get_mut(&mut state).unwrap().config.trust_proxy = true;
        let login_body = Bytes::from(
            json!({"username": "https_user", "password": "correct-horse-battery"}).to_string(),
        );
        let login_uri: Uri = "/auth/login".parse().unwrap();
        let logout_uri: Uri = "/auth/logout".parse().unwrap();

        // Plain HTTP: no Secure attribute
        let plain_headers = HeaderMap::new();
        let resp_plain = handle_admin_route(
            Arc::clone(&state),
            &Method::POST,
            "/auth/login",
            &login_uri,
            &plain_headers,
            &login_body,
        )
        .expect("handled plain login");
        assert_eq!(resp_plain.status(), StatusCode::OK);
        let sc_plain = resp_plain
            .headers()
            .get(SET_COOKIE)
            .and_then(|v| v.to_str().ok())
            .expect("Set-Cookie present");
        assert!(!sc_plain.contains("Secure"));
        assert!(sc_plain.contains("HttpOnly"));

        // Behind HTTPS reverse proxy: Secure attribute set on login & logout
        let mut https_headers = HeaderMap::new();
        https_headers.insert("x-forwarded-proto", "https".parse().unwrap());
        let resp_https = handle_admin_route(
            Arc::clone(&state),
            &Method::POST,
            "/auth/login",
            &login_uri,
            &https_headers,
            &login_body,
        )
        .expect("handled https login");
        assert_eq!(resp_https.status(), StatusCode::OK);
        let sc_https = resp_https
            .headers()
            .get(SET_COOKIE)
            .and_then(|v| v.to_str().ok())
            .expect("Set-Cookie present");
        assert!(sc_https.contains("; Secure"));
        assert!(sc_https.contains("HttpOnly"));
        assert!(sc_https.contains("SameSite=Strict"));

        let resp_logout_https = handle_admin_route(
            Arc::clone(&state),
            &Method::POST,
            "/auth/logout",
            &logout_uri,
            &https_headers,
            &Bytes::new(),
        )
        .expect("handled https logout");
        assert_eq!(resp_logout_https.status(), StatusCode::OK);
        let sc_logout_https = resp_logout_https
            .headers()
            .get(SET_COOKIE)
            .and_then(|v| v.to_str().ok())
            .expect("Set-Cookie present");
        assert!(sc_logout_https.contains("; Secure"));
        assert!(sc_logout_https.contains("Max-Age=0"));

        let resp_logout_plain = handle_admin_route(
            state,
            &Method::POST,
            "/auth/logout",
            &logout_uri,
            &plain_headers,
            &Bytes::new(),
        )
        .expect("handled plain logout");
        assert_eq!(resp_logout_plain.status(), StatusCode::OK);
        let sc_logout_plain = resp_logout_plain
            .headers()
            .get(SET_COOKIE)
            .and_then(|v| v.to_str().ok())
            .expect("Set-Cookie present");
        assert!(!sc_logout_plain.contains("Secure"));
        assert!(sc_logout_plain.contains("Max-Age=0"));
    }

    #[tokio::test]
    async fn operations_overview_and_privileged_endpoints_enforce_super_admin() {
        let store = Arc::new(AccessStore::open_in_memory().expect("in-memory store"));
        let now = unix_now_f64();
        let make_user = |id: &str, username: &str, role: &str| UserRecord {
            id: id.to_string(),
            username: username.to_string(),
            role: role.to_string(),
            enabled: true,
            max_ctx: Some(32_768),
            max_tokens: Some(4_096),
            max_rpm: Some(60),
            max_concurrent: Some(4),
            allowed_models: r#"["*"]"#.to_string(),
            total_requests: 0,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            created_at: now,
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
        store
            .insert_user(&make_user("usr_sa", "root_sa", "super_admin"))
            .expect("insert super_admin");
        store
            .insert_user(&make_user("usr_adm", "mod_adm", "admin"))
            .expect("insert admin");

        let mut fe = FeState::new(crate::config::FeConfig::default());
        let secret = fe.session_secret_bytes();
        fe.auth = Some(Arc::new(crate::auth::Authenticator::new(
            Arc::clone(&store),
            secret.clone(),
            None,
            None,
        )));
        fe.store = Some(Arc::clone(&store));
        let state = Arc::new(fe);

        let exp = now as i64 + 3600;
        let sa_sess = SessionRecord {
            id: "sess_sa".to_string(),
            user_id: "usr_sa".to_string(),
            expires_at: exp,
        };
        let adm_sess = SessionRecord {
            id: "sess_adm".to_string(),
            user_id: "usr_adm".to_string(),
            expires_at: exp,
        };
        store.insert_session(&sa_sess).expect("insert sa session");
        store.insert_session(&adm_sess).expect("insert adm session");

        let cookie_for = |sid: &str, uid: &str, role: &str| {
            let tok = sign_session_token(
                &secret,
                &SessionPayload {
                    uid: uid.to_string(),
                    role: role.to_string(),
                    sid: sid.to_string(),
                    iat: now as i64,
                    exp,
                },
            )
            .expect("sign session");
            let mut h = HeaderMap::new();
            h.insert(
                hyper::header::COOKIE,
                format!("{}={tok}", crate::auth::session::SESSION_COOKIE_NAME)
                    .parse()
                    .unwrap(),
            );
            h
        };
        let sa_headers = cookie_for("sess_sa", "usr_sa", "super_admin");
        let adm_headers = cookie_for("sess_adm", "usr_adm", "admin");

        // 1. /admin/api/operations/overview returns role for both super_admin and admin
        let ov_uri: Uri = "/admin/api/operations/overview".parse().unwrap();
        let sa_ov = handle_admin_route(
            Arc::clone(&state),
            &Method::GET,
            "/admin/api/operations/overview",
            &ov_uri,
            &sa_headers,
            &Bytes::new(),
        )
        .expect("handled sa overview");
        assert_eq!(sa_ov.status(), StatusCode::OK);
        let sa_ov_body: Value =
            serde_json::from_slice(&sa_ov.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(sa_ov_body["role"], "super_admin");
        assert_eq!(sa_ov_body["is_super_admin"], true);
        assert!(sa_ov_body["nodes"].is_array());
        assert!(sa_ov_body["node_policies"].is_object());

        let adm_ov = handle_admin_route(
            Arc::clone(&state),
            &Method::GET,
            "/admin/api/operations/overview",
            &ov_uri,
            &adm_headers,
            &Bytes::new(),
        )
        .expect("handled adm overview");
        assert_eq!(adm_ov.status(), StatusCode::OK);
        let adm_ov_body: Value =
            serde_json::from_slice(&adm_ov.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(adm_ov_body["role"], "admin");
        assert_eq!(adm_ov_body["is_super_admin"], false);

        // 2. Privileged GET endpoints allow super_admin and reject admin with 403
        for path in [
            "/admin/api/operations/sessions",
            "/admin/api/operations/audit?limit=10",
            "/admin/api/operations/export",
        ] {
            let uri: Uri = path.parse().unwrap();
            let route = uri.path();
            let adm_resp = handle_admin_route(
                Arc::clone(&state),
                &Method::GET,
                route,
                &uri,
                &adm_headers,
                &Bytes::new(),
            )
            .expect("handled adm privileged");
            assert_eq!(adm_resp.status(), StatusCode::FORBIDDEN, "admin blocked on {route}");

            let sa_resp = handle_admin_route(
                Arc::clone(&state),
                &Method::GET,
                route,
                &uri,
                &sa_headers,
                &Bytes::new(),
            )
            .expect("handled sa privileged");
            assert_eq!(sa_resp.status(), StatusCode::OK, "super_admin allowed on {route}");
            let body: Value =
                serde_json::from_slice(&sa_resp.into_body().collect().await.unwrap().to_bytes())
                    .unwrap();
            if route.ends_with("/sessions") {
                let sessions = body["sessions"].as_array().expect("sessions array");
                assert_eq!(sessions.len(), 2);
                assert!(sessions.iter().any(|s| s["username"] == "root_sa" && s["role"] == "super_admin"));
            } else if route.ends_with("/audit") {
                assert!(body["events"].is_array());
            }
        }

        // 3. POST /admin/api/operations/sessions/revoke enforces super_admin and deletes session
        let rev_uri: Uri = "/admin/api/operations/sessions/revoke".parse().unwrap();
        let rev_body = Bytes::from(json!({"id": "sess_adm"}).to_string());
        let adm_rev = handle_admin_route(
            Arc::clone(&state),
            &Method::POST,
            "/admin/api/operations/sessions/revoke",
            &rev_uri,
            &adm_headers,
            &rev_body,
        )
        .expect("handled adm revoke");
        assert_eq!(adm_rev.status(), StatusCode::FORBIDDEN);

        let sa_rev = handle_admin_route(
            Arc::clone(&state),
            &Method::POST,
            "/admin/api/operations/sessions/revoke",
            &rev_uri,
            &sa_headers,
            &rev_body,
        )
        .expect("handled sa revoke");
        assert_eq!(sa_rev.status(), StatusCode::OK);
        assert_eq!(store.list_sessions().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn rbac_blocks_admin_escalation_and_policy_patch_preserves_fields() {
        let store = Arc::new(AccessStore::open_in_memory().expect("in-memory store"));
        let now = unix_now_f64();
        let make_user = |id: &str, username: &str, role: &str| UserRecord {
            id: id.to_string(),
            username: username.to_string(),
            role: role.to_string(),
            enabled: true,
            max_ctx: Some(32_768),
            max_tokens: Some(4_096),
            max_rpm: Some(60),
            max_concurrent: Some(4),
            allowed_models: r#"["*"]"#.to_string(),
            total_requests: 0,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            created_at: now,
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
        store.insert_user(&make_user("usr_sa", "root_sa", "super_admin")).unwrap();
        store.insert_user(&make_user("usr_adm", "mod_adm", "admin")).unwrap();

        let mut fe = FeState::new(crate::config::FeConfig::default());
        let secret = fe.session_secret_bytes();
        fe.auth = Some(Arc::new(crate::auth::Authenticator::new(
            Arc::clone(&store),
            secret.clone(),
            None,
            None,
        )));
        fe.store = Some(Arc::clone(&store));
        let state = Arc::new(fe);

        let exp = now as i64 + 3600;
        store
            .insert_session(&SessionRecord {
                id: "sess_sa".into(),
                user_id: "usr_sa".into(),
                expires_at: exp,
            })
            .unwrap();
        store
            .insert_session(&SessionRecord {
                id: "sess_adm".into(),
                user_id: "usr_adm".into(),
                expires_at: exp,
            })
            .unwrap();

        let cookie_for = |sid: &str, uid: &str, role: &str| {
            let tok = sign_session_token(
                &secret,
                &SessionPayload {
                    uid: uid.into(),
                    role: role.into(),
                    sid: sid.into(),
                    iat: now as i64,
                    exp,
                },
            )
            .unwrap();
            let mut h = HeaderMap::new();
            h.insert(
                hyper::header::COOKIE,
                format!("{}={tok}", crate::auth::session::SESSION_COOKIE_NAME)
                    .parse()
                    .unwrap(),
            );
            h
        };
        let sa_headers = cookie_for("sess_sa", "usr_sa", "super_admin");
        let adm_headers = cookie_for("sess_adm", "usr_adm", "admin");

        let call = |method: Method, path: &str, headers: &HeaderMap, body: Value| {
            let uri: Uri = path.parse().unwrap();
            let bytes = if body.is_null() {
                Bytes::new()
            } else {
                Bytes::from(body.to_string())
            };
            handle_admin_route(Arc::clone(&state), &method, uri.path(), &uri, headers, &bytes)
                .expect("route handled")
        };

        // Regular admin is blocked (403) from policies mutations, audit, and super_admin escalation.
        assert_eq!(call(Method::PUT, "/admin/api/policies/node-a", &adm_headers, json!({"hold": true})).status(), StatusCode::FORBIDDEN);
        assert_eq!(call(Method::PATCH, "/admin/api/policies/node-a", &adm_headers, json!({"hold": true})).status(), StatusCode::FORBIDDEN);
        assert_eq!(call(Method::DELETE, "/admin/api/policies/node-a", &adm_headers, Value::Null).status(), StatusCode::FORBIDDEN);
        assert_eq!(call(Method::GET, "/admin/api/audit", &adm_headers, Value::Null).status(), StatusCode::FORBIDDEN);
        assert_eq!(
            call(Method::POST, "/admin/api/users", &adm_headers, json!({"username": "evil_sa", "role": "super_admin"})).status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            call(Method::PATCH, "/admin/api/users/usr_sa", &adm_headers, json!({"enabled": false})).status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            call(Method::PATCH, "/admin/api/users/usr_adm", &adm_headers, json!({"role": "super_admin"})).status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(call(Method::DELETE, "/admin/api/users/usr_sa", &adm_headers, Value::Null).status(), StatusCode::FORBIDDEN);
        assert_eq!(
            call(Method::POST, "/admin/api/users/usr_sa/reset-password", &adm_headers, json!({"password": "newpassword123"})).status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            call(Method::POST, "/admin/api/keys", &adm_headers, json!({"user_id": "usr_sa", "name": "escalated"})).status(),
            StatusCode::FORBIDDEN
        );

        // Super-admin succeeds on audit and policy PUT + PATCH (PATCH preserves untouched fields).
        assert_eq!(call(Method::GET, "/admin/api/audit", &sa_headers, Value::Null).status(), StatusCode::OK);
        assert_eq!(
            call(Method::PUT, "/admin/api/policies/node-a", &sa_headers, json!({"hold": false, "weight": 2.5, "tier": "primary"})).status(),
            StatusCode::OK
        );
        let patch_resp = call(Method::PATCH, "/admin/api/policies/node-a", &sa_headers, json!({"hold": true}));
        assert_eq!(patch_resp.status(), StatusCode::OK);
        let patch_body: Value = serde_json::from_slice(&patch_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(patch_body["policy"]["hold"], true);
        assert_eq!(patch_body["policy"]["weight"], 2.5);
        assert_eq!(patch_body["policy"]["tier"], "primary");
    }

    #[test]
    fn login_rate_limit_key_ignores_spoofed_headers_and_caps_map() {
        let mut h = HeaderMap::new();
        h.insert("x-real-ip", "1.2.3.4".parse().unwrap());
        h.insert("x-forwarded-for", "9.9.9.9, 8.8.8.8".parse().unwrap());
        let peer: std::net::IpAddr = "198.51.100.7".parse().unwrap();

        // When trust_proxy=false, spoofed headers are completely ignored.
        assert_eq!(
            login_rate_limit_key(&h, "Alice", false, Some(peer)),
            "198.51.100.7|alice"
        );
        // When trust_proxy=true, x-real-ip wins over x-forwarded-for.
        assert_eq!(
            login_rate_limit_key(&h, "Alice", true, Some(peer)),
            "1.2.3.4|alice"
        );
        // Without x-real-ip and trust_proxy=true, rightmost x-forwarded-for hop wins.
        h.remove("x-real-ip");
        assert_eq!(
            login_rate_limit_key(&h, "Alice", true, Some(peer)),
            "8.8.8.8|alice"
        );
        // Map cap + pruning expired entries.
        let mut map = std::collections::HashMap::new();
        record_login_failure_in(&mut map, "expired|u", 10.0, 3);
        record_login_failure_in(&mut map, "k1|u", 500.0, 3);
        record_login_failure_in(&mut map, "k2|u", 501.0, 3);
        record_login_failure_in(&mut map, "k3|u", 502.0, 3);
        assert!(!map.contains_key("expired|u"));
        assert_eq!(map.len(), 3);
        record_login_failure_in(&mut map, "k4|u", 503.0, 3);
        assert_eq!(map.len(), 3);
        assert!(!map.contains_key("k1|u"));
        assert!(map.contains_key("k4|u"));

        // Tightened CSP directives.
        assert!(CSP_HEADER.contains("object-src 'none'"));
        assert!(CSP_HEADER.contains("base-uri 'self'"));
        assert!(CSP_HEADER.contains("form-action 'self'"));
        assert!(!CSP_HEADER.contains("script-src 'self' 'unsafe-inline'"));
    }

    #[tokio::test]
    async fn settings_secrets_keys_rbac_and_disabled_login_enumeration() {
        let store = Arc::new(AccessStore::open_in_memory().unwrap());
        let now = unix_now_f64();
        let pw_hash = hash_password("correct-password").unwrap();
        let make_user = |id: &str, name: &str, role: &str, enabled: bool, pw: Option<String>| UserRecord {
            id: id.into(),
            username: name.into(),
            role: role.into(),
            enabled,
            max_ctx: Some(8192),
            max_tokens: Some(1024),
            max_rpm: Some(60),
            max_concurrent: Some(4),
            allowed_models: r#"["*"]"#.into(),
            total_requests: 0,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            created_at: now,
            last_seen_at: None,
            email: None,
            password_hash: pw,
            must_change_password: false,
            total_errors: 0,
            total_latency_ms: 0.0,
            max_latency_ms: 0.0,
            totp_secret: None,
            totp_enabled: false,
            totp_pending_secret: None,
            totp_last_step: -1,
        };
        store.insert_user(&make_user("usr_sa", "sa", "super_admin", true, None)).unwrap();
        store.insert_user(&make_user("usr_adm", "adm", "admin", true, None)).unwrap();
        store.insert_user(&make_user("usr_dis", "dis", "user", false, Some(pw_hash))).unwrap();
        store.set_setting("_session_secret", "top-secret-hex").unwrap();
        store.set_setting("session_secret", "legacy-secret").unwrap();
        store.set_setting("auth_enabled", "true").unwrap();

        let mut fe = FeState::new(crate::config::FeConfig::default());
        let secret = fe.session_secret_bytes();
        fe.auth = Some(Arc::new(crate::auth::Authenticator::new(
            Arc::clone(&store),
            secret.clone(),
            None,
            None,
        )));
        fe.store = Some(Arc::clone(&store));
        let state = Arc::new(fe);

        let exp = now as i64 + 3600;
        let cookie_for = |sid: &str, uid: &str, role: &str| {
            store.insert_session(&SessionRecord {
                id: sid.into(),
                user_id: uid.into(),
                expires_at: exp,
            }).unwrap();
            let tok = sign_session_token(
                &secret,
                &SessionPayload {
                    uid: uid.into(),
                    role: role.into(),
                    sid: sid.into(),
                    iat: now as i64,
                    exp,
                },
            ).unwrap();
            let mut h = HeaderMap::new();
            h.insert(
                hyper::header::COOKIE,
                format!("{}={tok}", crate::auth::session::SESSION_COOKIE_NAME).parse().unwrap(),
            );
            h
        };
        let sa_h = cookie_for("s_sa", "usr_sa", "super_admin");
        let adm_h = cookie_for("s_adm", "usr_adm", "admin");
        let call = |method: Method, path: &str, h: &HeaderMap, body: Value| {
            let uri: Uri = path.parse().unwrap();
            let bytes = if body.is_null() { Bytes::new() } else { Bytes::from(body.to_string()) };
            handle_admin_route(Arc::clone(&state), &method, uri.path(), &uri, h, &bytes).unwrap()
        };

        // Regular admin gets 403 on GET/PATCH /admin/api/settings and DELETE /admin/api/keys/<kid>.
        assert_eq!(call(Method::GET, "/admin/api/settings", &adm_h, Value::Null).status(), StatusCode::FORBIDDEN);
        assert_eq!(call(Method::PATCH, "/admin/api/settings", &adm_h, json!({"auth_enabled": false})).status(), StatusCode::FORBIDDEN);
        assert_eq!(call(Method::DELETE, "/admin/api/keys/key_missing", &adm_h, Value::Null).status(), StatusCode::FORBIDDEN);

        // Super-admin GET /admin/api/settings never leaks _session_secret or legacy session_secret.
        let s_resp = call(Method::GET, "/admin/api/settings", &sa_h, Value::Null);
        assert_eq!(s_resp.status(), StatusCode::OK);
        let s_body = String::from_utf8(s_resp.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
        assert!(!s_body.contains("top-secret-hex"));
        assert!(!s_body.contains("legacy-secret"));
        assert!(!s_body.contains("_session_secret"));
        assert!(s_body.contains("auth_enabled"));
        assert_eq!(call(Method::PATCH, "/admin/api/settings", &sa_h, json!({"_session_secret": "x"})).status(), StatusCode::BAD_REQUEST);

        // Invalid role rejected on POST/PATCH /admin/api/users.
        assert_eq!(call(Method::POST, "/admin/api/users", &sa_h, json!({"username": "badrole", "role": "owner"})).status(), StatusCode::BAD_REQUEST);
        assert_eq!(call(Method::PATCH, "/admin/api/users/usr_adm", &sa_h, json!({"role": "root"})).status(), StatusCode::BAD_REQUEST);

        // Role change / disable revokes existing sessions.
        let _u_h = cookie_for("s_rev", "usr_adm", "admin");
        assert!(store.has_active_session("s_rev", "usr_adm", now as i64).unwrap());
        assert_eq!(call(Method::PATCH, "/admin/api/users/usr_adm", &sa_h, json!({"role": "user"})).status(), StatusCode::OK);
        assert!(!store.has_active_session("s_rev", "usr_adm", now as i64).unwrap());

        // Case-insensitive username login (e.g. mobile auto-capitalization "Dis" -> "dis")
        assert_eq!(
            call(Method::POST, "/auth/login", &HeaderMap::new(), json!({"identifier": "Dis", "password": "correct-password"})).status(),
            StatusCode::FORBIDDEN
        );

        // Creating a user without a password or with < 8 chars is rejected with 400.
        assert_eq!(
            call(Method::POST, "/admin/api/users", &sa_h, json!({"username": "fresh_user", "role": "user"})).status(),
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(Method::POST, "/admin/api/users", &sa_h, json!({"username": "fresh_user", "role": "user", "password": "short"})).status(),
            StatusCode::BAD_REQUEST
        );
        let created = call(
            Method::POST,
            "/admin/api/users",
            &sa_h,
            json!({"username": "fresh_user", "role": "user", "password": "strong-password-1", "must_change_password": true}),
        );
        assert_eq!(created.status(), StatusCode::OK);
        let fresh_login = call(
            Method::POST,
            "/auth/login",
            &HeaderMap::new(),
            json!({"identifier": "Fresh_User", "password": "strong-password-1"}),
        );
        assert_eq!(fresh_login.status(), StatusCode::OK);
        let fresh_login_body: Value = serde_json::from_slice(
            &fresh_login.into_body().collect().await.unwrap().to_bytes(),
        ).unwrap();
        assert_eq!(fresh_login_body["must_change_password"], true);

        // Disabled user with wrong password returns 401 (not 403); correct password returns 403.
        assert_eq!(
            call(Method::POST, "/auth/login", &HeaderMap::new(), json!({"username": "dis", "password": "wrong"})).status(),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            call(Method::POST, "/auth/login", &HeaderMap::new(), json!({"username": "dis", "password": "correct-password"})).status(),
            StatusCode::FORBIDDEN
        );
    }

    #[tokio::test]
    async fn totp_failure_records_rate_limit() {
        let state = login_fixture();
        let store = state.store.as_ref().unwrap();
        store.with_conn(|conn| {
            conn.execute(
                "UPDATE users SET totp_enabled = 1, totp_secret = 'JBSWY3DPEHPK3PXP' WHERE username = 'https_user'",
                [],
            )?;
            Ok(())
        }).unwrap();
        let uri: Uri = "/auth/login".parse().unwrap();
        let body = Bytes::from(json!({"username": "https_user", "password": "correct-horse-battery", "totp_code": "000000"}).to_string());
        let peer: std::net::IpAddr = "203.0.113.55".parse().unwrap();
        let mut saw_429 = false;
        for _ in 0..(LOGIN_MAX_FAILURES + 1) {
            let resp = handle_admin_route_with_peer(
                Arc::clone(&state),
                &Method::POST,
                "/auth/login",
                &uri,
                &HeaderMap::new(),
                &body,
                Some(peer),
            )
            .unwrap();
            if resp.status() == StatusCode::TOO_MANY_REQUESTS {
                saw_429 = true;
                break;
            }
            assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        }
        assert!(saw_429, "repeated TOTP failures must trigger 429 rate limit");
    }

    #[tokio::test]
    async fn totp_step1_challenge_without_code_does_not_burn_rate_limit() {
        let state = login_fixture();
        let store = state.store.as_ref().unwrap();
        store.with_conn(|conn| {
            conn.execute(
                "UPDATE users SET totp_enabled = 1, totp_secret = 'JBSWY3DPEHPK3PXP' WHERE username = 'https_user'",
                [],
            )?;
            Ok(())
        }).unwrap();
        let uri: Uri = "/auth/login".parse().unwrap();
        let body = Bytes::from(json!({"username": "https_user", "password": "correct-horse-battery"}).to_string());
        let peer: std::net::IpAddr = "203.0.113.56".parse().unwrap();
        for _ in 0..(LOGIN_MAX_FAILURES + 2) {
            let resp = handle_admin_route_with_peer(
                Arc::clone(&state),
                &Method::POST,
                "/auth/login",
                &uri,
                &HeaderMap::new(),
                &body,
                Some(peer),
            )
            .unwrap();
            assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        }
    }

    #[tokio::test]
    async fn totp_setup_returns_otpauth_uri_and_svg_qr_data_uri() {
        let state = login_fixture();
        let uri: Uri = "/auth/login".parse().unwrap();
        let login_body = Bytes::from(
            json!({"username": "https_user", "password": "correct-horse-battery"}).to_string(),
        );
        let login_resp = handle_admin_route(
            Arc::clone(&state),
            &Method::POST,
            "/auth/login",
            &uri,
            &HeaderMap::new(),
            &login_body,
        )
        .unwrap();
        assert_eq!(login_resp.status(), StatusCode::OK);
        let set_cookie = login_resp
            .headers()
            .get(SET_COOKIE)
            .unwrap()
            .to_str()
            .unwrap()
            .split(';')
            .next()
            .unwrap()
            .to_string();

        let mut headers = HeaderMap::new();
        headers.insert("cookie", set_cookie.parse().unwrap());
        let setup_uri: Uri = "/api/me/2fa/setup".parse().unwrap();
        let setup_resp = handle_admin_route(
            Arc::clone(&state),
            &Method::POST,
            "/api/me/2fa/setup",
            &setup_uri,
            &headers,
            &Bytes::from_static(b"{}"),
        )
        .unwrap();
        assert_eq!(setup_resp.status(), StatusCode::OK);
        let body: Value = serde_json::from_slice(
            &setup_resp.into_body().collect().await.unwrap().to_bytes(),
        )
        .unwrap();
        let secret = body["secret"].as_str().unwrap();
        let otpauth = body["otpauth_uri"].as_str().unwrap();
        let qr = body["qr_svg_data_uri"].as_str().unwrap();
        assert!(!secret.is_empty());
        assert!(otpauth.starts_with("otpauth://totp/Zako:https_user?secret="));
        assert!(otpauth.contains(secret));
        let b64 = qr.strip_prefix("data:image/svg+xml;base64,").unwrap();
        let decoded = String::from_utf8(BASE64_STANDARD.decode(b64).unwrap()).unwrap();
        assert!(decoded.contains("<svg"));
        assert!(decoded.contains("</svg>"));
    }

    #[tokio::test]
    async fn v1_model_load_unload_enforces_admin_rbac_and_dispatches_to_worker() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let seen_paths = Arc::new(Mutex::new(Vec::<String>::new()));
        let seen_clone = Arc::clone(&seen_paths);
        let worker_task = tokio::spawn(async move {
            for _ in 0..2 {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 4096];
                let n = sock.read(&mut buf).await.unwrap();
                let req_text = String::from_utf8_lossy(&buf[..n]);
                let first_line = req_text.lines().next().unwrap_or("").to_string();
                seen_clone.lock().unwrap().push(first_line);
                let payload = json!({
                    "data": [{"id": "qwen4-35b-a3b", "engine_state": "ready"}]
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    payload.len(),
                    payload
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
            }
        });

        let mut state = login_fixture();
        Arc::get_mut(&mut state).unwrap().config.worker_secret = Some("secret-123".into());
        state.cluster.apply_heartbeat(
            "dgx-1",
            &json!({"url": origin, "models": ["qwen4-35b-a3b"]}),
            1.0,
        );

        // Log in as regular user and mint a real Bearer API key
        let login_resp = handle_admin_route(
            Arc::clone(&state),
            &Method::POST,
            "/auth/login",
            &"/auth/login".parse().unwrap(),
            &HeaderMap::new(),
            &Bytes::from(json!({"username": "https_user", "password": "correct-horse-battery"}).to_string()),
        )
        .unwrap();
        assert_eq!(login_resp.status(), StatusCode::OK);
        let cookie = login_resp.headers()[SET_COOKIE]
            .to_str()
            .unwrap()
            .split(';')
            .next()
            .unwrap()
            .to_string();
        let mut cookie_h = HeaderMap::new();
        cookie_h.insert(hyper::header::COOKIE, cookie.parse().unwrap());
        let key_resp = handle_admin_route(
            Arc::clone(&state),
            &Method::POST,
            "/api/me/keys",
            &"/api/me/keys".parse().unwrap(),
            &cookie_h,
            &Bytes::from(json!({"name": "ctrl-key"}).to_string()),
        )
        .unwrap();
        assert_eq!(key_resp.status(), StatusCode::OK);
        let key_json: Value = serde_json::from_slice(
            &key_resp.into_body().collect().await.unwrap().to_bytes(),
        )
        .unwrap();
        let raw_key = key_json["raw_key"].as_str().or_else(|| key_json["api_key"].as_str()).unwrap().to_string();
        let mut bearer_h = HeaderMap::new();
        bearer_h.insert("authorization", format!("Bearer {raw_key}").parse().unwrap());

        let req_body = Bytes::from(json!({"model": "qwen4-35b-a3b"}).to_string());

        // 1. Unauthenticated -> 401
        let unauth = handle_v1_model_action(
            &state,
            "load",
            "/v1/models/load",
            &HeaderMap::new(),
            &req_body,
        )
        .await;
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        // 2. Regular user -> 403
        let forbidden_resp = handle_v1_model_action(
            &state,
            "load",
            "/v1/models/load",
            &bearer_h,
            &req_body,
        )
        .await;
        assert_eq!(forbidden_resp.status(), StatusCode::FORBIDDEN);

        // 3. Promote to admin -> 200 (load -> /internal/models/warm)
        state.store.as_ref().unwrap().with_conn(|conn| {
            conn.execute("UPDATE users SET role = 'admin' WHERE username = 'https_user'", [])?;
            Ok(())
        }).unwrap();
        let load_resp = handle_v1_model_action(
            &state,
            "load",
            "/v1/models/load",
            &bearer_h,
            &req_body,
        )
        .await;
        assert_eq!(load_resp.status(), StatusCode::OK);
        let load_json: Value = serde_json::from_slice(
            &load_resp.into_body().collect().await.unwrap().to_bytes(),
        )
        .unwrap();
        assert_eq!(load_json["status"], "ok");
        assert_eq!(load_json["action"], "load");
        assert_eq!(load_json["results"][0]["node"], "dgx-1");

        // 4. Promote to super_admin -> 200 (unload -> /internal/models/unload)
        state.store.as_ref().unwrap().with_conn(|conn| {
            conn.execute("UPDATE users SET role = 'super_admin' WHERE username = 'https_user'", [])?;
            Ok(())
        }).unwrap();
        let unload_resp = handle_v1_model_action(
            &state,
            "unload",
            "/v1/models/unload",
            &bearer_h,
            &req_body,
        )
        .await;
        assert_eq!(unload_resp.status(), StatusCode::OK);

        worker_task.await.unwrap();
        let seen = seen_paths.lock().unwrap().clone();
        assert_eq!(seen.len(), 2);
        assert!(seen[0].starts_with("POST /internal/models/warm "));
        assert!(seen[1].starts_with("POST /internal/models/unload "));
    }

    #[tokio::test]
    async fn request_log_admin_endpoints_list_get_and_clear() {
        let db_path = std::env::temp_dir().join(format!("zako_req_log_test_{}.db", std::process::id()));
        let _ = std::fs::remove_file(&db_path);
        let store = Arc::new(AccessStore::open(&db_path).unwrap());
        let now = unix_now_f64();
        let exp = (now as i64) + 3600;

        for (uid, uname, role, sid) in [
            ("u_sa", "root", "super_admin", "sess_req_sa"),
            ("u_adm", "ops", "admin", "sess_req_adm"),
        ] {
            store
                .insert_user(&UserRecord {
                    id: uid.into(),
                    username: uname.into(),
                    role: role.into(),
                    enabled: true,
                    created_at: now,
                    allowed_models: "*".into(),
                    max_ctx: None,
                    max_tokens: None,
                    max_rpm: None,
                    max_concurrent: None,
                    total_requests: 0,
                    total_prompt_tokens: 0,
                    total_completion_tokens: 0,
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
                })
                .unwrap();
            store
                .insert_session(&SessionRecord {
                    id: sid.into(),
                    user_id: uid.into(),
                    expires_at: exp,
                })
                .unwrap();
        }

        let mut fe = FeState::new(crate::config::FeConfig::default());
        let secret = fe.session_secret_bytes();
        fe.auth = Some(Arc::new(crate::auth::Authenticator::new(
            Arc::clone(&store),
            secret.clone(),
            None,
            None,
        )));
        fe.store = Some(Arc::clone(&store));
        fe.request_log.set_store(Some(Arc::clone(&store)));
        let state = Arc::new(fe);

        let sa_tok = sign_session_token(
            &secret,
            &SessionPayload {
                uid: "u_sa".into(),
                role: "super_admin".into(),
                sid: "sess_req_sa".into(),
                iat: now as i64,
                exp,
            },
        )
        .unwrap();
        let adm_tok = sign_session_token(
            &secret,
            &SessionPayload {
                uid: "u_adm".into(),
                role: "admin".into(),
                sid: "sess_req_adm".into(),
                iat: now as i64,
                exp,
            },
        )
        .unwrap();

        let in_flight = crate::storage::request_log::RequestLogGuard::start(
            state.request_log.clone(),
            crate::storage::request_log::RequestLogEntry {
                id: crate::storage::request_log::RequestLogTracker::next_id(now),
                created_at: now,
                finished_at: None,
                status: "in_flight".into(),
                http_status: None,
                user_id: "u_alice".into(),
                username: "alice".into(),
                key_id: Some("k_prod".into()),
                key_name: Some("prod-agent".into()),
                key_prefix: Some("zk_live_abcd".into()),
                auth_method: "api_key".into(),
                endpoint: "/v1/chat/completions".into(),
                model: "gemma-4-26b-a4b-it".into(),
                node: None,
                stream: true,
                prompt_tokens: 0,
                completion_tokens: 0,
                latency_ms: 0.0,
                request_content: "user: hello streaming".into(),
                response_content: String::new(),
            },
        );
        in_flight.set_node("dgx");

        let done_id = crate::storage::request_log::RequestLogTracker::next_id(now);
        let done_guard = crate::storage::request_log::RequestLogGuard::start(
            state.request_log.clone(),
            crate::storage::request_log::RequestLogEntry {
                id: done_id.clone(),
                created_at: now,
                finished_at: None,
                status: "in_flight".into(),
                http_status: None,
                user_id: "u_alice".into(),
                username: "alice".into(),
                key_id: Some("k_prod".into()),
                key_name: Some("prod-agent".into()),
                key_prefix: Some("zk_live_abcd".into()),
                auth_method: "api_key".into(),
                endpoint: "/v1/chat/completions".into(),
                model: "muse-4-32b".into(),
                node: None,
                stream: false,
                prompt_tokens: 0,
                completion_tokens: 0,
                latency_ms: 0.0,
                request_content: "user: ping".into(),
                response_content: String::new(),
            },
        );
        done_guard.set_node("ftc");
        done_guard.finish(200, false, 12, 8, 42.5, "pong!".into(), now + 0.05);
        tokio::time::sleep(std::time::Duration::from_millis(80)).await;

        let call = |method: Method, uri_str: &str, tok: &str| {
            let state = state.clone();
            let uri: Uri = uri_str.parse().unwrap();
            let mut h = HeaderMap::new();
            h.insert(
                hyper::header::COOKIE,
                format!("{}={tok}", crate::auth::session::SESSION_COOKIE_NAME)
                    .parse()
                    .unwrap(),
            );
            async move {
                let resp = handle_admin_route(state, &method, uri.path(), &uri, &h, &Bytes::new())
                    .expect("route matched");
                let status = resp.status();
                let body = resp.into_body().collect().await.unwrap().to_bytes();
                let json: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                (status, json)
            }
        };

        let (st, list) = call(Method::GET, "/admin/api/requests?user=alice", &sa_tok).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(list["active_count"].as_u64(), Some(1));
        assert_eq!(list["active"].as_array().unwrap().len(), 1);
        assert_eq!(list["active"][0]["key_name"], "prod-agent");
        assert_eq!(list["active"][0]["key_prefix"], "zk_live_abcd");
        assert_eq!(list["items"].as_array().unwrap().len(), 1);
        assert_eq!(list["items"][0]["model"], "muse-4-32b");

        let (st, detail) = call(Method::GET, &format!("/admin/api/requests/{done_id}"), &sa_tok).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(detail["request_content"], "user: ping");
        assert_eq!(detail["response_content"], "pong!");
        assert_eq!(detail["key_prefix"], "zk_live_abcd");

        let (st, _) = call(Method::GET, "/admin/api/requests", &adm_tok).await;
        assert_eq!(st, StatusCode::FORBIDDEN);

        let (st, _) = call(Method::GET, &format!("/admin/api/requests/{done_id}"), &adm_tok).await;
        assert_eq!(st, StatusCode::FORBIDDEN);

        let (st, _) = call(Method::DELETE, "/admin/api/requests", &adm_tok).await;
        assert_eq!(st, StatusCode::FORBIDDEN);

        let (st, cleared) = call(Method::DELETE, "/admin/api/requests", &sa_tok).await;
        assert_eq!(st, StatusCode::OK);
        assert!(cleared["cleared"].as_u64().unwrap_or(0) >= 1);

        drop(in_flight);
        let _ = std::fs::remove_file(&db_path);
    }
}
