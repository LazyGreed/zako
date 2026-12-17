use data_encoding::BASE32_NOPAD;
use hmac::{Hmac, Mac};
use rand::RngCore;
use sha1::Sha1;

use crate::storage::AccessStore;

use super::crypto::constant_time_eq_str;
use super::AuthError;

type HmacSha1 = Hmac<Sha1>;

pub const DEFAULT_TOTP_PERIOD_S: u64 = 30;
pub const DEFAULT_TOTP_DIGITS: u32 = 6;
pub const DEFAULT_TOTP_WINDOW: i64 = 1;

pub fn decode_base32_secret(secret: &str) -> Result<Vec<u8>, AuthError> {
    let cleaned: String = secret
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .to_ascii_uppercase()
        .trim_end_matches('=')
        .to_string();
    if cleaned.is_empty() {
        return Err(AuthError::InvalidInput("TOTP secret must not be empty".into()));
    }
    BASE32_NOPAD
        .decode(cleaned.as_bytes())
        .map_err(|e| AuthError::InvalidInput(format!("Invalid Base32 TOTP secret: {e}")))
}

pub fn generate_totp_secret(nbytes: usize) -> Result<String, AuthError> {
    if nbytes == 0 {
        return Err(AuthError::InvalidInput("nbytes must be positive".into()));
    }
    let mut raw = vec![0u8; nbytes];
    rand::thread_rng().fill_bytes(&mut raw);
    Ok(BASE32_NOPAD.encode(&raw))
}

/// Computes RFC 6238 TOTP code (HMAC-SHA1, 6 digits, 30s period by default).
pub fn compute_totp_code(
    secret: &str,
    timestamp_secs: u64,
    period: u64,
    digits: u32,
) -> Result<String, AuthError> {
    if period == 0 {
        return Err(AuthError::InvalidInput("period must be positive".into()));
    }
    if digits == 0 || digits > 9 {
        return Err(AuthError::InvalidInput("digits must be between 1 and 9".into()));
    }
    let key = decode_base32_secret(secret)?;
    let counter = timestamp_secs / period;
    compute_hotp_code(&key, counter, digits)
}

fn compute_hotp_code(key: &[u8], counter: u64, digits: u32) -> Result<String, AuthError> {
    let mut mac =
        HmacSha1::new_from_slice(key).map_err(|e| AuthError::Crypto(format!("HMAC key error: {e}")))?;
    mac.update(&counter.to_be_bytes());
    let digest = mac.finalize().into_bytes();
    let offset = (digest[digest.len() - 1] & 0x0f) as usize;
    let binary = ((u32::from(digest[offset]) & 0x7f) << 24)
        | (u32::from(digest[offset + 1]) << 16)
        | (u32::from(digest[offset + 2]) << 8)
        | u32::from(digest[offset + 3]);
    let modulo = 10u32.pow(digits);
    let code = binary % modulo;
    Ok(format!("{code:0width$}", width = digits as usize))
}

/// Returns the matching time step within `[-window, +window]` using constant-time comparison.
pub fn matching_totp_step(
    secret: &str,
    code: &str,
    timestamp_secs: u64,
    window: i64,
) -> Option<i64> {
    let candidate = code.trim();
    if candidate.len() != DEFAULT_TOTP_DIGITS as usize
        || !candidate.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let key = decode_base32_secret(secret).ok()?;
    let current = (timestamp_secs / DEFAULT_TOTP_PERIOD_S) as i64;
    let mut matched: Option<i64> = None;
    for offset in -window..=window {
        let step = current + offset;
        if step < 0 {
            continue;
        }
        if let Ok(expected) = compute_hotp_code(&key, step as u64, DEFAULT_TOTP_DIGITS) {
            if constant_time_eq_str(candidate, &expected) {
                matched = Some(step);
            }
        }
    }
    matched
}

/// Verifies a TOTP code and atomically advances `users.totp_last_step` to block replays.
pub fn verify_and_consume_totp(
    store: &AccessStore,
    user_id: &str,
    secret: &str,
    code: &str,
    timestamp_secs: u64,
) -> Result<i64, AuthError> {
    let Some(step) = matching_totp_step(secret, code, timestamp_secs, DEFAULT_TOTP_WINDOW) else {
        return Err(AuthError::Unauthorized("Invalid TOTP 2FA code".into()));
    };
    let consumed = store.advance_totp_last_step(user_id, step)?;
    if !consumed {
        return Err(AuthError::Unauthorized("TOTP code already used".into()));
    }
    Ok(step)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::schema::UserRecord;

    /// RFC 6238 Appendix B test vector (SHA-1, ASCII "12345678901234567890" -> GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ).
    #[test]
    fn rfc6238_sha1_vectors() {
        let secret = "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ";
        assert_eq!(compute_totp_code(secret, 59, 30, 8).unwrap(), "94287082");
        assert_eq!(compute_totp_code(secret, 59, 30, 6).unwrap(), "287082");
        assert_eq!(compute_totp_code(secret, 1_111_111_109, 30, 8).unwrap(), "07081804");
        assert_eq!(compute_totp_code(secret, 1_234_567_890, 30, 8).unwrap(), "89005924");
    }

    #[test]
    fn totp_replay_guard_rejects_same_and_older_step() {
        let store = AccessStore::open_in_memory().unwrap();
        let secret = generate_totp_secret(20).unwrap();
        store
            .insert_user(&UserRecord {
                id: "u1".into(),
                username: "alice".into(),
                role: "admin".into(),
                enabled: true,
                max_ctx: None,
                max_tokens: None,
                max_rpm: None,
                max_concurrent: None,
                allowed_models: "[\"*\"]".into(),
                total_requests: 0,
                total_prompt_tokens: 0,
                total_completion_tokens: 0,
                created_at: 1_700_000_000.0,
                last_seen_at: None,
                email: None,
                password_hash: None,
                must_change_password: false,
                total_errors: 0,
                total_latency_ms: 0.0,
                max_latency_ms: 0.0,
                totp_secret: Some(secret.clone()),
                totp_enabled: true,
                totp_pending_secret: None,
                totp_last_step: -1,
            })
            .unwrap();

        let ts = 1_700_000_010u64;
        let code = compute_totp_code(&secret, ts, 30, 6).unwrap();
        let step = verify_and_consume_totp(&store, "u1", &secret, &code, ts).unwrap();
        assert_eq!(step, (ts / 30) as i64);

        // Replay in same step MUST fail.
        assert!(verify_and_consume_totp(&store, "u1", &secret, &code, ts + 5).is_err());

        // Next step succeeds.
        let next_ts = ts + 30;
        let next_code = compute_totp_code(&secret, next_ts, 30, 6).unwrap();
        let next_step = verify_and_consume_totp(&store, "u1", &secret, &next_code, next_ts).unwrap();
        assert_eq!(next_step, step + 1);
    }
}
