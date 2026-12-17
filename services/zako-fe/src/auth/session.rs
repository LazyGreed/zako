use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::Sha256;

use super::crypto::constant_time_eq_str;
use super::AuthError;

type HmacSha256 = Hmac<Sha256>;

pub const SESSION_COOKIE_NAME: &str = "zako_session";
pub const DEFAULT_SESSION_TTL_S: u64 = 86_400 * 7;

/// Fields ordered alphabetically (`exp`, `iat`, `role`, `sid`, `uid`) to match
/// Python `json.dumps(payload, separators=(",", ":"), sort_keys=True)` byte-for-byte.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SessionPayload {
    pub exp: i64,
    pub iat: i64,
    pub role: String,
    pub sid: String,
    pub uid: String,
}

pub fn sign_session_token(secret: &[u8], payload: &SessionPayload) -> Result<String, AuthError> {
    let raw_json =
        serde_json::to_vec(payload).map_err(|e| AuthError::Crypto(format!("JSON encode: {e}")))?;
    let body = URL_SAFE_NO_PAD.encode(&raw_json);
    let mut mac = HmacSha256::new_from_slice(secret)
        .map_err(|e| AuthError::Crypto(format!("HMAC secret: {e}")))?;
    mac.update(body.as_bytes());
    let sig = URL_SAFE_NO_PAD.encode(mac.finalize().into_bytes());
    Ok(format!("{body}.{sig}"))
}

pub fn verify_session_token(
    secret: &[u8],
    token: &str,
    now_secs: i64,
) -> Option<SessionPayload> {
    let (body, sig) = token.split_once('.')?;
    if body.is_empty() || sig.is_empty() {
        return None;
    }
    let mut mac = HmacSha256::new_from_slice(secret).ok()?;
    mac.update(body.as_bytes());
    let expected_sig = URL_SAFE_NO_PAD.encode(mac.finalize().into_bytes());
    if !constant_time_eq_str(sig, &expected_sig) {
        return None;
    }
    let decoded = URL_SAFE_NO_PAD.decode(body.as_bytes()).ok()?;
    let payload: SessionPayload = serde_json::from_slice(&decoded).ok()?;
    if now_secs >= payload.exp || payload.uid.is_empty() || payload.sid.is_empty() {
        return None;
    }
    Some(payload)
}

pub fn extract_session_cookie(cookie_header: &str) -> Option<String> {
    for part in cookie_header.split(';') {
        let item = part.trim();
        if let Some((name, val)) = item.split_once('=') {
            if name.trim() == SESSION_COOKIE_NAME {
                let cleaned = val.trim();
                if !cleaned.is_empty() {
                    return Some(cleaned.to_string());
                }
            }
        }
    }
    None
}

pub fn extract_bearer_or_api_key(
    authorization: Option<&str>,
    x_api_key: Option<&str>,
) -> Option<String> {
    if let Some(auth) = authorization.map(str::trim) {
        if auth.len() > 7 && auth[..7].eq_ignore_ascii_case("bearer ") {
            let tok = auth[7..].trim();
            if !tok.is_empty() {
                return Some(tok.to_string());
            }
        }
    }
    if let Some(key) = x_api_key.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(key.to_string());
    }
    None
}

pub fn build_session_cookie_header(token: &str, max_age_s: u64, secure: bool) -> String {
    let mut parts = vec![
        format!("{SESSION_COOKIE_NAME}={token}"),
        "Path=/".to_string(),
        "HttpOnly".to_string(),
        "SameSite=Strict".to_string(),
        format!("Max-Age={max_age_s}"),
    ];
    if secure {
        parts.push("Secure".to_string());
    }
    parts.join("; ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_token_sign_verify_and_expiry() {
        let secret = b"super-secret-hmac-key";
        let payload = SessionPayload {
            uid: "user-1".into(),
            role: "admin".into(),
            sid: "sess-abc".into(),
            iat: 1_700_000_000,
            exp: 1_700_003_600,
        };
        let token = sign_session_token(secret, &payload).unwrap();
        let verified = verify_session_token(secret, &token, 1_700_001_000).unwrap();
        assert_eq!(verified, payload);

        // Expired
        assert!(verify_session_token(secret, &token, 1_700_003_600).is_none());
        // Tampered
        let tampered = format!("{token}x");
        assert!(verify_session_token(secret, &tampered, 1_700_001_000).is_none());
        // Wrong secret
        assert!(verify_session_token(b"wrong", &token, 1_700_001_000).is_none());
    }

    #[test]
    fn session_token_matches_python_wire_format_byte_for_byte() {
        let secret = b"python-rust-interop-secret";
        let payload = SessionPayload {
            uid: "u_py".into(),
            role: "super_admin".into(),
            sid: "sid_py_01".into(),
            iat: 1_700_000_000,
            exp: 1_700_086_400,
        };
        let py_cookie = "eyJleHAiOjE3MDAwODY0MDAsImlhdCI6MTcwMDAwMDAwMCwicm9sZSI6InN1cGVyX2FkbWluIiwic2lkIjoic2lkX3B5XzAxIiwidWlkIjoidV9weSJ9.ufTyz1GNkYSKjh8izdxH8qHuEubIDZaJpi8Ne2BG2dU";
        let rust_cookie = sign_session_token(secret, &payload).unwrap();
        assert_eq!(rust_cookie, py_cookie);
        let decoded = verify_session_token(secret, py_cookie, 1_700_000_500).unwrap();
        assert_eq!(decoded, payload);
    }

    #[test]
    fn cookie_and_bearer_extraction() {
        let hdr = "theme=dark; zako_session=abc.def; foo=bar";
        assert_eq!(extract_session_cookie(hdr).as_deref(), Some("abc.def"));
        assert_eq!(
            extract_bearer_or_api_key(Some("Bearer zako_1234"), None).as_deref(),
            Some("zako_1234")
        );
        assert_eq!(
            extract_bearer_or_api_key(None, Some("zako_5678")).as_deref(),
            Some("zako_5678")
        );
    }
}
