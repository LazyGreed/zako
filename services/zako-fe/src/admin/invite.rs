use std::net::IpAddr;
use std::sync::Arc;

use bytes::Bytes;
use hyper::header::CONTENT_TYPE;
use hyper::{HeaderMap, Method, Response, StatusCode, Uri};
use http_body_util::{BodyExt, Full};
use rand::RngCore;
use serde_json::{json, Value};

use crate::auth::crypto::{generate_raw_api_key, hash_api_key, hash_password, key_prefix};
use crate::auth::AuthContext;
use crate::server::{FeState, RespBody};
use crate::storage::schema::{ApiKeyRecord, InviteRecord, UserRecord};
use crate::storage::InviteClaimOutcome;

use super::{
    bad_req, check_login_rate_limit, decode_segment, err_500, forbidden, json_response,
    log_audit_event, login_rate_limit_key, new_id, not_found, ok_json, record_login_failure,
    unix_now_f64,
};

const INVITE_PREFIX: &str = "zinv_";

pub fn generate_invite_token() -> String {
    let mut bytes = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut bytes);
    format!("{INVITE_PREFIX}{}", hex::encode(bytes))
}

pub fn invite_status(inv: &InviteRecord, now: f64) -> &'static str {
    if inv.revoked_at.is_some() {
        "revoked"
    } else if inv.used_at.is_some() {
        "used"
    } else if inv.expires_at <= now {
        "expired"
    } else {
        "pending"
    }
}

fn serialize_invite(inv: &InviteRecord, now: f64) -> Value {
    let allowed: Value = serde_json::from_str(&inv.allowed_models)
        .unwrap_or_else(|_| json!(["*"]));
    json!({
        "id": inv.id,
        "role": inv.role,
        "email": inv.email,
        "note": inv.note,
        "allowed_models": allowed,
        "max_ctx": inv.max_ctx,
        "max_tokens": inv.max_tokens,
        "max_rpm": inv.max_rpm,
        "max_concurrent": inv.max_concurrent,
        "auto_mint_key": inv.auto_mint_key,
        "created_by": inv.created_by,
        "created_at": inv.created_at,
        "expires_at": inv.expires_at,
        "used_at": inv.used_at,
        "used_by_user_id": inv.used_by_user_id,
        "revoked_at": inv.revoked_at,
        "status": invite_status(inv, now),
    })
}

fn is_valid_username(name: &str) -> bool {
    let len = name.len();
    (3..=64).contains(&len)
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn normalize_allowed_models(val: Option<&Value>) -> String {
    match val {
        Some(Value::Array(arr)) => {
            let items: Vec<String> = arr
                .iter()
                .filter_map(|v| v.as_str().map(str::trim))
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .collect();
            if items.is_empty() {
                r#"["*"]"#.to_string()
            } else {
                serde_json::to_string(&items).unwrap_or_else(|_| r#"["*"]"#.to_string())
            }
        }
        Some(Value::String(s)) => {
            let items: Vec<String> = s
                .split(',')
                .map(str::trim)
                .filter(|x| !x.is_empty())
                .map(ToString::to_string)
                .collect();
            if items.is_empty() {
                r#"["*"]"#.to_string()
            } else {
                serde_json::to_string(&items).unwrap_or_else(|_| r#"["*"]"#.to_string())
            }
        }
        _ => r#"["*"]"#.to_string(),
    }
}

/// Handles authenticated admin routes under `/admin/api/invites*`.
pub fn handle_admin_invites(
    state: &Arc<FeState>,
    ctx: &AuthContext,
    method: &Method,
    path: &str,
    body: &Value,
) -> Option<Response<RespBody>> {
    let Some(store) = state.store.as_ref() else { return Some(err_500("Access store unavailable")); };

    if path == "/admin/api/invites" && *method == Method::GET {
        let now = unix_now_f64();
        return match store.list_invites() {
            Ok(list) => {
                let items: Vec<Value> = list.iter().map(|i| serialize_invite(i, now)).collect();
                Some(ok_json(json!({ "invites": items })))
            }
            Err(e) => Some(err_500(e.to_string())),
        };
    }

    if path == "/admin/api/invites" && *method == Method::POST {
        let role = body
            .get("role")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("user");
        if !matches!(role, "user" | "admin" | "super_admin") {
            return Some(bad_req("invalid role"));
        }
        if ctx.role != "super_admin" && role == "super_admin" {
            return Some(forbidden("Super-admin access required."));
        }
        let email = body
            .get("email")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase());
        let note = body
            .get("note")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("")
            .chars()
            .take(200)
            .collect::<String>();
        let ttl_hours = body
            .get("ttl_hours")
            .and_then(Value::as_f64)
            .unwrap_or(24.0)
            .clamp(1.0, 720.0);
        let auto_mint_key = body
            .get("auto_mint_key")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let allowed_models = normalize_allowed_models(body.get("allowed_models"));

        let now = unix_now_f64();
        let raw_token = generate_invite_token();
        let inv = InviteRecord {
            id: new_id("inv"),
            token_hash: hash_api_key(&raw_token),
            role: role.to_string(),
            email,
            note,
            allowed_models,
            max_ctx: body.get("max_ctx").and_then(Value::as_i64).filter(|&v| v > 0),
            max_tokens: body.get("max_tokens").and_then(Value::as_i64).filter(|&v| v > 0),
            max_rpm: body.get("max_rpm").and_then(Value::as_i64).filter(|&v| v > 0),
            max_concurrent: body
                .get("max_concurrent")
                .and_then(Value::as_i64)
                .filter(|&v| v > 0),
            auto_mint_key,
            created_by: ctx.username.clone(),
            created_at: now,
            expires_at: now + ttl_hours * 3600.0,
            used_at: None,
            used_by_user_id: None,
            revoked_at: None,
        };
        if let Err(e) = store.insert_invite(&inv) {
            return Some(err_500(e.to_string()));
        }
        log_audit_event(
            state,
            "invite_created",
            ctx,
            "invite",
            &inv.id,
            json!({
                "role": inv.role,
                "email": inv.email,
                "ttl_hours": ttl_hours,
                "auto_mint_key": inv.auto_mint_key,
            }),
        );
        return Some(ok_json(json!({
            "invite": serialize_invite(&inv, now),
            "token": raw_token,
            "path": format!("/v1/invite/{raw_token}"),
        })));
    }

    if let Some(raw_id) = path.strip_prefix("/admin/api/invites/") {
        if *method == Method::DELETE && !raw_id.contains('/') {
            let Some(id) = decode_segment(raw_id) else {
                return Some(bad_req("invalid invite id"));
            };
            let now = unix_now_f64();
            match store.revoke_invite(&id, now) {
                Ok(true) => {
                    log_audit_event(state, "invite_revoked", ctx, "invite", &id, json!({}));
                    return Some(ok_json(json!({ "revoked": true, "id": id })));
                }
                Ok(false) => return Some(not_found("pending invite not found")),
                Err(e) => return Some(err_500(e.to_string())),
            }
        }
    }

    None
}

/// Public `GET /v1/invite/{token}`: returns self-contained signup HTML (or JSON when `?format=json`).
pub fn handle_public_invite_get(
    state: &Arc<FeState>,
    token: &str,
    uri: &Uri,
) -> Response<RespBody> {
    let now = unix_now_f64();
    let wants_json = uri
        .query()
        .map(|q| q.split('&').any(|p| p == "format=json"))
        .unwrap_or(false);

    let Some(store) = state.store.as_ref() else { return err_500("Access store unavailable"); };
    let token_hash = hash_api_key(token);
    let inv_opt = match store.get_invite_by_token_hash(&token_hash) {
        Ok(v) => v,
        Err(_) => return err_500("Unable to look up invite"),
    };

    let meta = match inv_opt {
        Some(ref inv) => {
            let status = invite_status(inv, now);
            let allowed: Value =
                serde_json::from_str(&inv.allowed_models).unwrap_or_else(|_| json!(["*"]));
            json!({
                "valid": status == "pending",
                "status": status,
                "role": inv.role,
                "email": inv.email,
                "allowed_models": allowed,
                "expires_at": inv.expires_at,
                "auto_mint_key": inv.auto_mint_key,
                "note": inv.note,
            })
        }
        None => json!({
            "valid": false,
            "status": "invalid",
        }),
    };

    if wants_json {
        let code = if meta["valid"] == true {
            StatusCode::OK
        } else {
            StatusCode::GONE
        };
        return json_response(code, meta.to_string());
    }

    let safe_meta_json = meta
        .to_string()
        .replace('<', "\\u003c")
        .replace('>', "\\u003e")
        .replace('&', "\\u0026");
    let html = INVITE_HTML_TEMPLATE.replace("__INVITE_META_JSON__", &safe_meta_json);

    Response::builder()
        .status(if meta["valid"] == true {
            StatusCode::OK
        } else {
            StatusCode::GONE
        })
        .header(CONTENT_TYPE, "text/html; charset=utf-8")
        .header("cache-control", "no-store")
        .header("x-content-type-options", "nosniff")
        .header("referrer-policy", "no-referrer")
        .header(
            "content-security-policy",
            "default-src 'none'; style-src 'unsafe-inline'; font-src 'self' data:; script-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; form-action 'self'; frame-ancestors 'none'; base-uri 'none'",
        )
        .body(Full::new(Bytes::from(html)).map_err(|n| match n {}).boxed())
        .expect("valid invite html response")
}

/// Public `POST /v1/invite/{token}`: atomically claims invite, creates user, and optionally mints starter API key.
pub fn handle_public_invite_claim(
    state: &Arc<FeState>,
    token: &str,
    headers: &HeaderMap,
    peer_ip: Option<IpAddr>,
    body_bytes: &Bytes,
) -> Response<RespBody> {
    let now = unix_now_f64();
    let rl_key = login_rate_limit_key(headers, "invite_claim", state.config.peer_is_trusted_proxy(peer_ip), peer_ip);
    if let Some(retry_after) = check_login_rate_limit(&rl_key, now) {
        return Response::builder()
            .status(StatusCode::TOO_MANY_REQUESTS)
            .header(CONTENT_TYPE, "application/json")
            .header("retry-after", retry_after.to_string())
            .body(
                Full::new(Bytes::from(
                    json!({"error": {
                        "message": "too many attempts; try again later",
                        "type": "rate_limit_error",
                        "param": null,
                        "code": "rate_limit_exceeded"
                    }})
                    .to_string(),
                ))
                .map_err(|n| match n {})
                .boxed(),
            )
            .expect("valid rate limit response");
    }

    let body: Value = match serde_json::from_slice(body_bytes) {
        Ok(v) => v,
        Err(_) => return bad_req("invalid JSON body"),
    };

    let username = body
        .get("username")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if !is_valid_username(username) {
        return bad_req("username must be 3-64 characters (letters, numbers, ., _, -)");
    }

    let password = body.get("password").and_then(Value::as_str).unwrap_or("");
    if password.len() < 8 {
        return bad_req("password must be at least 8 characters");
    }

    let Some(store) = state.store.as_ref() else { return err_500("Access store unavailable"); };
    let token_hash = hash_api_key(token);
    let inv = match store.get_invite_by_token_hash(&token_hash) {
        Ok(Some(i)) => i,
        Ok(None) => {
            record_login_failure(&rl_key, now);
            return json_response(
                StatusCode::GONE,
                json!({"error": {"message": "invite link is invalid or expired", "type": "invalid_request_error", "param": null, "code": "invite_invalid"}}).to_string(),
            );
        }
        Err(_) => return err_500("Unable to verify invite"),
    };

    let status = invite_status(&inv, now);
    if status != "pending" {
        record_login_failure(&rl_key, now);
        return json_response(
            StatusCode::GONE,
            json!({"error": {"message": format!("invite link is {status}"), "type": "invalid_request_error", "param": null, "code": "invite_unavailable"}}).to_string(),
        );
    }

    let submitted_email = body
        .get("email")
        .and_then(Value::as_str)
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase());

    let final_email = if let Some(ref locked) = inv.email {
        if let Some(ref sub) = submitted_email {
            if !sub.eq_ignore_ascii_case(locked) {
                return bad_req("email does not match this invite");
            }
        }
        Some(locked.clone())
    } else {
        submitted_email
    };

    let pw_hash = match hash_password(password) {
        Ok(h) => h,
        Err(e) => return err_500(e.to_string()),
    };

    let user_id = new_id("usr");
    let user = UserRecord {
        id: user_id.clone(),
        username: username.to_string(),
        role: inv.role.clone(),
        enabled: true,
        max_ctx: inv.max_ctx,
        max_tokens: inv.max_tokens,
        max_rpm: inv.max_rpm,
        max_concurrent: inv.max_concurrent,
        allowed_models: inv.allowed_models.clone(),
        total_requests: 0,
        total_prompt_tokens: 0,
        total_completion_tokens: 0,
        created_at: now,
        last_seen_at: None,
        email: final_email,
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

    let (raw_api_key, starter_key_rec) = if inv.auto_mint_key {
        let raw = generate_raw_api_key();
        let rec = ApiKeyRecord {
            id: new_id("key"),
            user_id: user_id.clone(),
            name: "starter".to_string(),
            key_hash: hash_api_key(&raw),
            key_prefix: key_prefix(&raw),
            enabled: true,
            created_at: now,
            expires_at: None,
            last_used_at: None,
            total_requests: 0,
            policy_json: None,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            total_errors: 0,
            total_latency_ms: 0.0,
            max_latency_ms: 0.0,
        };
        (Some(raw), Some(rec))
    } else {
        (None, None)
    };

    match store.claim_invite_and_create_user(
        &token_hash,
        now,
        &user,
        starter_key_rec.as_ref(),
    ) {
        Ok(InviteClaimOutcome::Claimed) => {
            let actor = AuthContext {
                user_id: user.id.clone(),
                username: user.username.clone(),
                email: user.email.clone(),
                role: user.role.clone(),
                key_id: String::new(),
                key_name: None,
                key_prefix: None,
                eff_max_ctx: user.max_ctx.unwrap_or(0),
                eff_max_tokens: user.max_tokens.unwrap_or(0),
                eff_max_rpm: user.max_rpm.unwrap_or(0),
                eff_max_concurrent: user.max_concurrent.unwrap_or(0),
                allowed_models: serde_json::from_str(&user.allowed_models)
                    .unwrap_or_else(|_| vec!["*".to_string()]),
                must_change_password: false,
                auth_method: "invite".to_string(),
                policy: None,
                total_tokens_used: 0,
            };
            log_audit_event(
                state,
                "invite_claimed",
                &actor,
                "invite",
                &inv.id,
                json!({ "username": user.username, "role": user.role, "auto_mint_key": inv.auto_mint_key }),
            );
            json_response(
                StatusCode::CREATED,
                json!({
                    "user": user,
                    "api_key": raw_api_key,
                    "raw_key": raw_api_key,
                    "base_url_path": "/v1",
                })
                .to_string(),
            )
        }
        Ok(InviteClaimOutcome::UsernameTaken) => json_response(
            StatusCode::CONFLICT,
            json!({"error": {"message": "username is already taken", "type": "invalid_request_error", "param": "username", "code": "username_taken"}}).to_string(),
        ),
        Ok(InviteClaimOutcome::EmailTaken) => json_response(
            StatusCode::CONFLICT,
            json!({"error": {"message": "email is already registered", "type": "invalid_request_error", "param": "email", "code": "email_taken"}}).to_string(),
        ),
        Ok(InviteClaimOutcome::NotFoundOrUnavailable) => {
            record_login_failure(&rl_key, now);
            json_response(
                StatusCode::GONE,
                json!({"error": {"message": "invite link is no longer available", "type": "invalid_request_error", "param": null, "code": "invite_unavailable"}}).to_string(),
            )
        }
        Err(e) => err_500(e.to_string()),
    }
}

const INVITE_HTML_TEMPLATE: &str = r#"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Zako — Account Invite</title>
  <style>
    @font-face {
  font-family: "Inter Khmer Looped";
  src: url("/fonts/InterKhmerLooped-Variable.ttf") format("truetype");
  font-weight: 100 900;
  font-style: normal;
  font-display: swap;
  unicode-range: U+1780-17FF, U+19E0-19FF, U+25CC;
}
@font-face {
  font-family: "Inter Khmer Looped";
  src: url("/fonts/InterKhmerLooped-Italic-Variable.ttf") format("truetype");
  font-weight: 100 900;
  font-style: italic;
  font-display: swap;
  unicode-range: U+1780-17FF, U+19E0-19FF, U+25CC;
}
:root {
      color-scheme: light dark;
      --paper: #F7F7F2;
      --paper-alt: #EFEFE8;
      --ink: #17191B;
      --cobalt: #485BFF;
      --cobalt-deep: #3548D5;
      --graphite: #656A67;
      --rules: #DCDDD5;
      --ok: #1E7A46;
      --danger: #B8292F;
      --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      --font-mono: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --paper: #17191B;
        --paper-alt: #202326;
        --ink: #F1F1EB;
        --cobalt: #8896FF;
        --cobalt-deep: #A6B0FF;
        --graphite: #A9AEAA;
        --rules: #373C3B;
        --ok: #4ADE80;
        --danger: #F87171;
      }
    }
    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      overflow-x: clip;
      background: var(--paper);
      color: var(--ink);
      font-family: var(--font-sans);
      font-size: 14px;
      line-height: 1.5;
    }
    .wrap {
      min-height: 100dvh;
      display: grid;
      place-items: center;
      padding: 20px 14px;
    }
    .card {
      width: 100%;
      max-width: 520px;
      background: var(--paper);
      border: 1px solid var(--ink);
      border-top: 3px solid var(--cobalt);
      padding: 24px 20px;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .brand {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 10px;
      border-bottom: 1px solid var(--rules);
      padding-bottom: 12px;
    }
    .wordmark { font-size: 20px; font-weight: 700; letter-spacing: -0.03em; }
    .wordmark span { color: var(--cobalt); }
    .kicker {
      font-family: var(--font-mono);
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--graphite);
    }
    h1 { margin: 0; font-size: 24px; font-weight: 600; letter-spacing: -0.03em; }
    p { margin: 0; color: var(--graphite); }
    .meta {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .chip {
      font-family: var(--font-mono);
      font-size: 11px;
      padding: 3px 8px;
      border: 1px solid var(--rules);
      background: var(--paper-alt);
      color: var(--ink);
      max-width: 100%;
      overflow-wrap: anywhere;
    }
    form { display: flex; flex-direction: column; gap: 12px; }
    label { display: flex; flex-direction: column; gap: 5px; font-size: 12px; font-weight: 600; }
    input {
      width: 100%;
      min-width: 0;
      padding: 10px 12px;
      border: 1px solid var(--ink);
      background: var(--paper);
      color: var(--ink);
      font-family: var(--font-sans);
      font-size: 16px;
      border-radius: 0;
    }
    input[readonly] { background: var(--paper-alt); color: var(--graphite); }
    input:focus { outline: 2px solid var(--cobalt); outline-offset: 1px; }
    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-height: 42px;
      padding: 10px 16px;
      border: 1px solid var(--ink);
      background: var(--ink);
      color: var(--paper);
      font-family: var(--font-sans);
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
      border-radius: 0;
    }
    .btn:hover:not(:disabled) { background: var(--cobalt); border-color: var(--cobalt); }
    .btn:disabled { opacity: 0.6; cursor: not-allowed; }
    .btn-outline { background: var(--paper); color: var(--ink); }
    .btn-outline:hover:not(:disabled) { background: var(--paper-alt); color: var(--cobalt-deep); border-color: var(--cobalt); }
    .error {
      padding: 10px 12px;
      border: 1px solid var(--danger);
      border-left: 3px solid var(--danger);
      color: var(--danger);
      background: var(--paper-alt);
      font-size: 13px;
    }
    .reveal {
      padding: 14px;
      border: 1px solid var(--cobalt);
      border-left: 3px solid var(--cobalt);
      background: var(--paper-alt);
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .code-box {
      display: block;
      width: 100%;
      padding: 10px;
      border: 1px solid var(--rules);
      background: var(--paper);
      font-family: var(--font-mono);
      font-size: 12px;
      word-break: break-all;
      overflow-wrap: anywhere;
      user-select: all;
      -webkit-user-select: all;
      cursor: pointer;
    }
    pre {
      margin: 0;
      padding: 12px;
      border: 1px solid var(--rules);
      background: var(--paper-alt);
      font-family: var(--font-mono);
      font-size: 12px;
      overflow-x: auto;
      max-width: 100%;
      -webkit-overflow-scrolling: touch;
    }
    .row { display: flex; flex-wrap: wrap; gap: 8px; }
    .row .btn { flex: 1 1 auto; }
    [hidden] { display: none !important; }
  </style>
</head>
<body>
  <div class="wrap">
    <main class="card">
      <div class="brand">
        <span class="wordmark">zako<span>.</span></span>
        <span class="kicker">Single-use Invite</span>
      </div>

      <section id="view-invalid" hidden>
        <h1>Invite unavailable</h1>
        <p id="invalid-reason" style="margin-top:8px;">This invite link is invalid, expired, or has already been used.</p>
      </section>

      <section id="view-form" hidden>
        <h1>Create your Zako account</h1>
        <p style="margin-top:6px;">Choose your username and password. This link can only be used once.</p>
        <div id="invite-meta" class="meta" style="margin-top:12px;"></div>
        <form id="invite-form" style="margin-top:14px;" novalidate>
          <label>
            <span>Username</span>
            <input id="inp-user" type="text" autocomplete="username" autocapitalize="none" autocorrect="off" spellcheck="false" placeholder="yourname" required>
          </label>
          <label>
            <span>Email (optional)</span>
            <input id="inp-email" type="email" autocomplete="email" autocapitalize="none" autocorrect="off" spellcheck="false" placeholder="you@example.com">
          </label>
          <label>
            <span>Password (min 8 characters)</span>
            <input id="inp-pw" type="password" autocomplete="new-password" placeholder="••••••••" required>
          </label>
          <label>
            <span>Confirm password</span>
            <input id="inp-pw2" type="password" autocomplete="new-password" placeholder="••••••••" required>
          </label>
          <div id="form-err" class="error" role="alert" hidden></div>
          <button id="btn-submit" class="btn" type="submit">Create Account</button>
        </form>
      </section>

      <section id="view-done" hidden style="display:flex;flex-direction:column;gap:14px;">
        <h1>Account ready</h1>
        <p id="done-summary"></p>
        <div id="key-box" class="reveal" hidden>
          <span class="kicker">Starter API Key — Shown Once</span>
          <p>Copy and store this key securely now. It will not be shown again.</p>
          <code id="key-val" class="code-box"></code>
          <div class="row">
            <button id="btn-copy-key" class="btn" type="button">Copy API Key</button>
          </div>
        </div>
        <div>
          <span class="kicker">OpenAI / LiteLLM Quickstart</span>
          <pre id="snippet" style="margin-top:6px;"></pre>
          <div class="row" style="margin-top:8px;">
            <button id="btn-copy-url" class="btn btn-outline" type="button">Copy Base URL</button>
            <button id="btn-copy-snippet" class="btn btn-outline" type="button">Copy Snippet</button>
          </div>
        </div>
      </section>
    </main>
  </div>
  <script>
    (() => {
      const META = __INVITE_META_JSON__;
      const $ = (id) => document.getElementById(id);

      function selectNodeText(node) {
        if (!node || !window.getSelection) return;
        try {
          const r = document.createRange();
          r.selectNodeContents(node);
          const s = window.getSelection();
          if (s) { s.removeAllRanges(); s.addRange(r); }
        } catch {}
      }

      async function copyText(text) {
        const value = text == null ? "" : String(text);
        if (!value) return false;
        if (window.isSecureContext && navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
          try { await navigator.clipboard.writeText(value); return true; } catch {}
        }
        const ta = document.createElement("textarea");
        ta.value = value;
        ta.style.cssText = "position:fixed;top:0;left:0;width:2em;height:2em;padding:0;border:0;outline:0;background:transparent;opacity:0;font-size:16px;pointer-events:none;";
        document.body.appendChild(ta);
        let ok = false;
        try {
          ta.contentEditable = "true";
          ta.readOnly = false;
          ta.focus({ preventScroll: true });
          ta.select();
          ta.setSelectionRange(0, value.length);
          ok = document.execCommand("copy");
        } catch { ok = false; }
        finally { ta.remove(); }
        return ok;
      }

      function flash(btn, okText, origText) {
        btn.textContent = okText;
        clearTimeout(btn._t);
        btn._t = setTimeout(() => { btn.textContent = origText; }, 2000);
      }

      if (!META || !META.valid) {
        const status = (META && META.status) || "invalid";
        $("invalid-reason").textContent = "This invite link is " + status + ". Ask your administrator for a new invite.";
        $("view-invalid").hidden = false;
        return;
      }

      $("view-form").hidden = false;
      const metaEl = $("invite-meta");
      const chips = ["Role: " + (META.role || "user")];
      if (Array.isArray(META.allowed_models)) chips.push("Models: " + META.allowed_models.join(", "));
      if (META.auto_mint_key) chips.push("Starter API key included");
      for (const txt of chips) {
        const c = document.createElement("span");
        c.className = "chip";
        c.textContent = txt;
        metaEl.appendChild(c);
      }
      if (META.email) {
        $("inp-email").value = META.email;
        $("inp-email").readOnly = true;
      }

      $("invite-form").addEventListener("submit", async (e) => {
        e.preventDefault();
        const errEl = $("form-err");
        errEl.hidden = true;
        const username = $("inp-user").value.trim();
        const email = $("inp-email").value.trim();
        const password = $("inp-pw").value;
        const pw2 = $("inp-pw2").value;
        if (username.length < 3) {
          errEl.textContent = "Username must be at least 3 characters.";
          errEl.hidden = false;
          return;
        }
        if (password.length < 8) {
          errEl.textContent = "Password must be at least 8 characters.";
          errEl.hidden = false;
          return;
        }
        if (password !== pw2) {
          errEl.textContent = "Passwords do not match.";
          errEl.hidden = false;
          return;
        }
        const btn = $("btn-submit");
        btn.disabled = true;
        btn.textContent = "Creating…";
        try {
          const payload = { username, password };
          if (email) payload.email = email;
          const res = await fetch(window.location.pathname, {
            method: "POST",
            headers: { "Content-Type": "application/json", Accept: "application/json" },
            body: JSON.stringify(payload),
          });
          const data = await res.json().catch(() => ({}));
          if (!res.ok) {
            const msg = (data && data.error && data.error.message) || ("Request failed (" + res.status + ")");
            throw new Error(msg);
          }
          $("view-form").hidden = true;
          $("view-done").hidden = false;
          const baseUrl = window.location.origin + (data.base_url_path || "/v1");
          const apiKey = data.api_key || data.raw_key || "";
          $("done-summary").textContent = "Signed up as " + ((data.user && data.user.username) || username) + ". Base URL: " + baseUrl;
          if (apiKey) {
            $("key-val").textContent = apiKey;
            $("key-box").hidden = false;
            $("key-val").addEventListener("click", () => selectNodeText($("key-val")));
            $("btn-copy-key").addEventListener("click", async () => {
              const ok = await copyText(apiKey);
              if (ok) flash($("btn-copy-key"), "Copied!", "Copy API Key");
              else { selectNodeText($("key-val")); flash($("btn-copy-key"), "Selected — tap Copy", "Copy API Key"); }
            });
          }
          const snippet = [
            "from openai import OpenAI",
            "",
            "client = OpenAI(",
            '    base_url="' + baseUrl + '",',
            '    api_key="' + (apiKey || "YOUR_ZAKO_API_KEY") + '",',
            ")",
            "models = [m.id for m in client.models.list().data]",
            "print(models)",
          ].join("\n");
          $("snippet").textContent = snippet;
          $("btn-copy-url").addEventListener("click", async () => {
            const ok = await copyText(baseUrl);
            flash($("btn-copy-url"), ok ? "Copied URL" : "Copy failed", "Copy Base URL");
          });
          $("btn-copy-snippet").addEventListener("click", async () => {
            const ok = await copyText(snippet);
            flash($("btn-copy-snippet"), ok ? "Copied!" : "Copy failed", "Copy Snippet");
          });
        } catch (err) {
          errEl.textContent = err.message || "Unable to complete signup.";
          errEl.hidden = false;
          btn.disabled = false;
          btn.textContent = "Create Account";
        }
      });
    })();
  </script>
</body>
</html>
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admin::handle_admin_route;
    use crate::auth::{AuthRequirements, Authenticator};
    use crate::config::FeConfig;
    use crate::storage::AccessStore;

    fn test_state() -> Arc<FeState> {
        let store = Arc::new(AccessStore::open_in_memory().expect("mem db"));
        let mut fe = FeState::new(FeConfig::default());
        let secret = fe.session_secret_bytes();
        fe.auth = Some(Arc::new(Authenticator::new(
            Arc::clone(&store),
            secret,
            None,
            None,
        )));
        fe.store = Some(store);
        Arc::new(fe)
    }

    #[tokio::test]
    async fn invite_lifecycle_mint_claim_single_use_and_revoke() {
        let state = test_state();
        let now = unix_now_f64();
        let sa = UserRecord {
            id: "usr_sa".into(),
            username: "boss".into(),
            role: "super_admin".into(),
            enabled: true,
            max_ctx: None,
            max_tokens: None,
            max_rpm: None,
            max_concurrent: None,
            allowed_models: r#"["*"]"#.into(),
            total_requests: 0,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            created_at: now,
            last_seen_at: None,
            email: Some("boss@example.com".into()),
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
        state.store.as_ref().unwrap().insert_user(&sa).unwrap();
        let admin_raw_key = generate_raw_api_key();
        state
            .store
            .as_ref()
            .unwrap()
            .insert_api_key(&ApiKeyRecord {
                id: "key_sa".into(),
                user_id: "usr_sa".into(),
                name: "admin".into(),
                key_hash: hash_api_key(&admin_raw_key),
                key_prefix: key_prefix(&admin_raw_key),
                enabled: true,
                created_at: now,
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

        let mut sa_headers = HeaderMap::new();
        sa_headers.insert(
            hyper::header::AUTHORIZATION,
            format!("Bearer {admin_raw_key}").parse().unwrap(),
        );

        // 1. Mint invite locked to alice@example.com with starter key
        let uri: Uri = "/admin/api/invites".parse().unwrap();
        let mint_body = Bytes::from(
            json!({
                "role": "user",
                "email": "Alice@Example.com",
                "ttl_hours": 24,
                "allowed_models": ["qwen4-35b-a3b"],
                "max_rpm": 30,
                "auto_mint_key": true,
                "note": "LiteLLM migration"
            })
            .to_string(),
        );
        let resp = handle_admin_route(
            Arc::clone(&state),
            &Method::POST,
            "/admin/api/invites",
            &uri,
            &sa_headers,
            &mint_body,
        )
        .expect("handled");
        assert_eq!(resp.status(), StatusCode::OK);
        let minted: Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        let token = minted["token"].as_str().unwrap().to_string();
        assert!(token.starts_with("zinv_"));
        assert_eq!(minted["path"].as_str().unwrap(), format!("/v1/invite/{token}"));

        // 2. Public GET HTML + JSON metadata
        let get_uri: Uri = format!("/v1/invite/{token}?format=json").parse().unwrap();
        let meta_resp = handle_public_invite_get(&state, &token, &get_uri);
        assert_eq!(meta_resp.status(), StatusCode::OK);
        let meta: Value =
            serde_json::from_slice(&meta_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(meta["valid"], true);
        assert_eq!(meta["email"], "alice@example.com");

        // 3. Claim with mismatched email is rejected (400)
        let bad_email = Bytes::from(
            json!({"username": "alice", "email": "bob@example.com", "password": "strongpassword123"})
                .to_string(),
        );
        let r_bad = handle_public_invite_claim(&state, &token, &HeaderMap::new(), None, &bad_email);
        assert_eq!(r_bad.status(), StatusCode::BAD_REQUEST);

        // 4. Valid claim succeeds (201), creates user with must_change_password=false + working starter API key
        let ok_claim = Bytes::from(
            json!({"username": "alice", "email": "alice@example.com", "password": "strongpassword123"})
                .to_string(),
        );
        let r_ok = handle_public_invite_claim(&state, &token, &HeaderMap::new(), None, &ok_claim);
        assert_eq!(r_ok.status(), StatusCode::CREATED);
        let claimed: Value =
            serde_json::from_slice(&r_ok.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(claimed["user"]["username"], "alice");
        assert_eq!(claimed["user"]["must_change_password"], false);
        let starter_key = claimed["api_key"].as_str().unwrap();
        assert!(starter_key.starts_with("zako_"));

        // Verify starter API key authenticates immediately for /v1/*
        let auth_ctx = state
            .auth
            .as_ref()
            .unwrap()
            .authenticate_api_key(starter_key, AuthRequirements::default(), None)
            .expect("starter key must authenticate");
        assert_eq!(auth_ctx.username, "alice");
        assert_eq!(auth_ctx.eff_max_rpm, 30);

        // 5. Re-claiming the same invite is rejected (410 GONE)
        let r_dup = handle_public_invite_claim(
            &state,
            &token,
            &HeaderMap::new(),
            None,
            &Bytes::from(json!({"username": "alice2", "password": "strongpassword123"}).to_string()),
        );
        assert_eq!(r_dup.status(), StatusCode::GONE);

        // 6. Mint a second invite and revoke it -> claim returns 410 GONE
        let mint2 = handle_admin_route(
            Arc::clone(&state),
            &Method::POST,
            "/admin/api/invites",
            &uri,
            &sa_headers,
            &Bytes::from(json!({"role": "user"}).to_string()),
        )
        .expect("handled");
        let m2: Value =
            serde_json::from_slice(&mint2.into_body().collect().await.unwrap().to_bytes()).unwrap();
        let inv2_id = m2["invite"]["id"].as_str().unwrap();
        let tok2 = m2["token"].as_str().unwrap();
        let del_uri: Uri = format!("/admin/api/invites/{inv2_id}").parse().unwrap();
        let del_resp = handle_admin_route(
            Arc::clone(&state),
            &Method::DELETE,
            del_uri.path(),
            &del_uri,
            &sa_headers,
            &Bytes::new(),
        )
        .expect("handled");
        assert_eq!(del_resp.status(), StatusCode::OK);
        let r_rev = handle_public_invite_claim(
            &state,
            tok2,
            &HeaderMap::new(),
            None,
            &Bytes::from(json!({"username": "charlie", "password": "strongpassword123"}).to_string()),
        );
        assert_eq!(r_rev.status(), StatusCode::GONE);
    }
}
