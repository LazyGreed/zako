use rand::RngCore;
use scrypt::{scrypt, Params};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

use super::AuthError;

/// Python `hashlib.scrypt(..., n=16384, r=8, p=1, dklen=32)` -> `log_n = 14`.
pub const SCRYPT_LOG_N: u8 = 14;
pub const SCRYPT_R: u32 = 8;
pub const SCRYPT_P: u32 = 1;
pub const SCRYPT_DKLEN: usize = 32;
pub const API_KEY_PREFIX: &str = "zako_";

pub fn constant_time_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    bool::from(a.ct_eq(b))
}

pub fn constant_time_eq_str(a: &str, b: &str) -> bool {
    constant_time_eq_bytes(a.as_bytes(), b.as_bytes())
}

pub fn hash_password(password: &str) -> Result<String, AuthError> {
    let mut salt = [0u8; 16];
    rand::thread_rng().fill_bytes(&mut salt);
    let params = Params::new(SCRYPT_LOG_N, SCRYPT_R, SCRYPT_P, SCRYPT_DKLEN)
        .map_err(|e| AuthError::Crypto(e.to_string()))?;
    let mut dk = [0u8; SCRYPT_DKLEN];
    scrypt(password.as_bytes(), &salt, &params, &mut dk)
        .map_err(|e| AuthError::Crypto(e.to_string()))?;
    Ok(format!("scrypt${}${}", hex::encode(salt), hex::encode(dk)))
}

/// Verifies `scrypt$<salt_hex>$<dk_hex>` hashes produced by Python `hashlib.scrypt` or `hash_password`.
pub fn verify_password(password: &str, stored: &str) -> bool {
    let mut parts = stored.split('$');
    let (Some(scheme), Some(salt_hex), Some(dk_hex), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    if scheme != "scrypt" || salt_hex.is_empty() || dk_hex.is_empty() {
        return false;
    }
    let Ok(salt) = hex::decode(salt_hex) else {
        return false;
    };
    let Ok(expected) = hex::decode(dk_hex) else {
        return false;
    };
    if expected.is_empty() {
        return false;
    }
    let Ok(params) = Params::new(SCRYPT_LOG_N, SCRYPT_R, SCRYPT_P, expected.len()) else {
        return false;
    };
    let mut derived = vec![0u8; expected.len()];
    if scrypt(password.as_bytes(), &salt, &params, &mut derived).is_err() {
        return false;
    }
    constant_time_eq_bytes(&derived, &expected)
}

pub fn generate_raw_api_key() -> String {
    let mut bytes = [0u8; 16];
    rand::thread_rng().fill_bytes(&mut bytes);
    format!("{}{}", API_KEY_PREFIX, hex::encode(bytes))
}

pub fn hash_api_key(raw_key: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(raw_key.as_bytes());
    hex::encode(hasher.finalize())
}

pub fn key_prefix(raw_key: &str) -> String {
    let end = raw_key
        .char_indices()
        .nth(14)
        .map(|(i, _)| i)
        .unwrap_or(raw_key.len());
    format!("{}...", &raw_key[..end])
}

/// Constant-time validator for `X-Zako-Worker-Secret` header.
pub fn verify_worker_secret(expected: &str, provided: Option<&str>) -> bool {
    if expected.is_empty() {
        return false;
    }
    let Some(cand) = provided else {
        return false;
    };
    if cand.is_empty() {
        return false;
    }
    constant_time_eq_str(expected, cand)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrypt_roundtrip_and_format() {
        let hash = hash_password("zako-secret-pw").expect("hash");
        assert!(hash.starts_with("scrypt$"));
        assert_eq!(hash.len(), 6 + 1 + 32 + 1 + 64); // 104 chars matching access.db
        assert!(verify_password("zako-secret-pw", &hash));
        assert!(!verify_password("wrong-pw", &hash));
        assert!(!verify_password("zako-secret-pw", "bcrypt$dead$beef"));
    }

    #[test]
    fn api_key_generation_and_hashing() {
        let raw = generate_raw_api_key();
        assert!(raw.starts_with("zako_"));
        assert_eq!(raw.len(), 5 + 32);
        let h = hash_api_key(&raw);
        assert_eq!(h.len(), 64);
        assert!(constant_time_eq_str(&h, &hash_api_key(&raw)));
        assert_eq!(key_prefix(&raw).len(), 17);
    }

    #[test]
    fn scrypt_verifies_python_hashlib_vector() {
        let py_hash = "scrypt$0102030405060708090a0b0c0d0e0f10$740aa539aec478bf13e8e3c7ad29bace7667db23e0853a0446c8da355426b527";
        assert!(verify_password("test-vector-pw", py_hash));
        assert!(!verify_password("test-vector-pX", py_hash));
    }

    #[test]
    fn worker_secret_constant_time_check() {
        assert!(verify_worker_secret("s3cr3t-token", Some("s3cr3t-token")));
        assert!(!verify_worker_secret("s3cr3t-token", Some("s3cr3t-tokeN")));
        assert!(!verify_worker_secret("s3cr3t-token", None));
        assert!(!verify_worker_secret("", Some("")));
    }
}
