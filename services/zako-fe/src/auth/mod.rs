pub mod crypto;
pub mod policy;
pub mod session;
pub mod totp;

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::storage::schema::{GlobalSettings, UserRecord};
use crate::storage::usage::UsageBuffer;
use crate::storage::{AccessStore, StorageError};

use self::crypto::{constant_time_eq_str, hash_api_key, verify_worker_secret};
use self::policy::{KeyPolicy, KeyPolicyEnforcer, PolicyDecision, QuotaReservation};
use self::session::verify_session_token;

#[derive(Debug, Error)]
pub enum AuthError {
    #[error("unauthorized: {0}")]
    Unauthorized(String),
    #[error("forbidden: {0}")]
    Forbidden(String),
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("crypto error: {0}")]
    Crypto(String),
    #[error("storage error: {0}")]
    Storage(#[from] StorageError),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuthContext {
    pub user_id: String,
    pub username: String,
    pub email: Option<String>,
    pub role: String,
    pub key_id: String,
    #[serde(default)]
    pub key_name: Option<String>,
    #[serde(default)]
    pub key_prefix: Option<String>,
    pub eff_max_ctx: i64,
    pub eff_max_tokens: i64,
    pub eff_max_rpm: i64,
    pub eff_max_concurrent: i64,
    pub allowed_models: Vec<String>,
    pub must_change_password: bool,
    pub auth_method: String,
    pub policy: Option<KeyPolicy>,
    pub total_tokens_used: u64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct AuthRequirements {
    pub require_admin: bool,
    pub require_super_admin: bool,
    pub allow_password_change_pending: bool,
}

pub struct Authenticator {
    store: Arc<AccessStore>,
    session_secret: Vec<u8>,
    worker_secret: Option<String>,
    usage_buffer: Option<Arc<UsageBuffer>>,
    enforcer: Arc<KeyPolicyEnforcer>,
}

impl Authenticator {
    pub fn new(
        store: Arc<AccessStore>,
        session_secret: Vec<u8>,
        worker_secret: Option<String>,
        usage_buffer: Option<Arc<UsageBuffer>>,
    ) -> Self {
        Self {
            store,
            session_secret,
            worker_secret,
            usage_buffer,
            enforcer: Arc::new(KeyPolicyEnforcer::default()),
        }
    }

    pub fn enforcer(&self) -> &Arc<KeyPolicyEnforcer> {
        &self.enforcer
    }

    pub fn verify_worker_header(&self, provided: Option<&str>) -> bool {
        let Some(expected) = self.worker_secret.as_deref() else {
            return false;
        };
        verify_worker_secret(expected, provided)
    }

    pub fn authenticate_api_key(
        &self,
        raw_key: &str,
        reqs: AuthRequirements,
        now_secs: Option<f64>,
    ) -> Result<AuthContext, AuthError> {
        let trimmed = raw_key.trim();
        if trimmed.is_empty() {
            return Err(AuthError::Unauthorized("Missing API key".into()));
        }
        let candidate_hash = hash_api_key(trimmed);
        let now = now_secs.unwrap_or_else(unix_now_f64);

        let Some(key_rec) = self.store.get_api_key_by_hash(&candidate_hash)? else {
            return Err(AuthError::Unauthorized("Invalid API key".into()));
        };
        if !constant_time_eq_str(&key_rec.key_hash, &candidate_hash) {
            return Err(AuthError::Unauthorized("Invalid API key".into()));
        }
        if !key_rec.enabled {
            return Err(AuthError::Unauthorized(
                "API key has been revoked or disabled".into(),
            ));
        }
        if let Some(exp) = key_rec.expires_at {
            if now >= exp {
                return Err(AuthError::Unauthorized("API key has expired".into()));
            }
        }

        let Some(user) = self.store.get_user_by_id(&key_rec.user_id)? else {
            return Err(AuthError::Unauthorized("API key user not found".into()));
        };
        check_user_access(
            &user,
            reqs,
            key_rec.name == "bootstrap-admin" && is_admin_role(&user.role),
        )?;

        let policy = match key_rec.policy_json.as_deref() {
            Some(raw) if !raw.trim().is_empty() => Some(
                KeyPolicy::from_json_str(Some(raw))
                    .map_err(|e| AuthError::Forbidden(format!("Malformed API key policy: {e}")))?,
            ),
            _ => None,
        };
        let mut total_tokens_used =
            (key_rec.total_prompt_tokens.max(0) + key_rec.total_completion_tokens.max(0)) as u64;
        if let Some(buf) = &self.usage_buffer {
            total_tokens_used =
                total_tokens_used.saturating_add(buf.pending_key_tokens(&key_rec.id).max(0) as u64);
        }

        let settings = self.store.load_global_settings()?;
        Ok(build_auth_context(
            &user,
            &settings,
            key_rec.id,
            Some(key_rec.name),
            Some(key_rec.key_prefix),
            "api_key",
            policy,
            total_tokens_used,
        ))
    }

    pub fn authenticate_session(
        &self,
        cookie_token: &str,
        reqs: AuthRequirements,
        now_secs: Option<i64>,
    ) -> Result<AuthContext, AuthError> {
        let now = now_secs.unwrap_or_else(|| unix_now_f64() as i64);
        let Some(payload) = verify_session_token(&self.session_secret, cookie_token, now) else {
            return Err(AuthError::Unauthorized("Invalid or expired session".into()));
        };
        let Some(user) = self.store.get_user_by_id(&payload.uid)? else {
            return Err(AuthError::Unauthorized("Session user not found".into()));
        };
        if !self.store.has_active_session(&payload.sid, &payload.uid, now)? {
            return Err(AuthError::Unauthorized(
                "Session revoked or expired".into(),
            ));
        }
        check_user_access(&user, reqs, false)?;
        let settings = self.store.load_global_settings()?;
        Ok(build_auth_context(
            &user,
            &settings,
            String::new(),
            None,
            None,
            "session",
            None,
            0,
        ))
    }

    /// Atomically admits the request and reserves estimated prompt tokens.
    /// The returned handle must be settled or released at the terminal outcome.
    pub fn reserve_key_policy(
        &self,
        ctx: &AuthContext,
        model: Option<&str>,
        estimated_tokens: u64,
        now_secs: Option<f64>,
    ) -> Result<Option<QuotaReservation>, PolicyDecision> {
        let Some(policy) = &ctx.policy else {
            return Ok(None);
        };
        let now = now_secs.unwrap_or_else(unix_now_f64);
        self.enforcer
            .reserve(
                &ctx.key_id,
                policy,
                model,
                estimated_tokens,
                ctx.total_tokens_used,
                now,
            )
            .map(Some)
    }

    pub fn enforce_key_policy(
        &self,
        ctx: &AuthContext,
        model: Option<&str>,
        estimated_tokens: u64,
        now_secs: Option<f64>,
    ) -> PolicyDecision {
        match self.reserve_key_policy(ctx, model, estimated_tokens, now_secs) {
            Ok(Some(reservation)) => {
                reservation.release();
                PolicyDecision::allow()
            }
            Ok(None) => PolicyDecision::allow(),
            Err(decision) => decision,
        }
    }
}

fn is_admin_role(role: &str) -> bool {
    matches!(role, "admin" | "super_admin")
}

fn check_user_access(
    user: &UserRecord,
    reqs: AuthRequirements,
    is_bootstrap_key: bool,
) -> Result<(), AuthError> {
    if !user.enabled {
        return Err(AuthError::Forbidden("User account is disabled".into()));
    }
    if reqs.require_super_admin && user.role != "super_admin" {
        return Err(AuthError::Forbidden("Super admin role required".into()));
    }
    if reqs.require_admin && !is_admin_role(&user.role) {
        return Err(AuthError::Forbidden("Admin role required".into()));
    }
    if user.must_change_password && !reqs.allow_password_change_pending && !is_bootstrap_key {
        return Err(AuthError::Forbidden(
            "Password change required before using this account".into(),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_auth_context(
    user: &UserRecord,
    settings: &GlobalSettings,
    key_id: String,
    key_name: Option<String>,
    key_prefix: Option<String>,
    auth_method: &str,
    policy: Option<KeyPolicy>,
    total_tokens_used: u64,
) -> AuthContext {
    let allowed_models: Vec<String> =
        serde_json::from_str(&user.allowed_models).unwrap_or_default();
    AuthContext {
        user_id: user.id.clone(),
        username: user.username.clone(),
        email: user.email.clone(),
        role: user.role.clone(),
        key_id,
        key_name,
        key_prefix,
        eff_max_ctx: user.max_ctx.unwrap_or(settings.default_max_ctx),
        eff_max_tokens: user.max_tokens.unwrap_or(settings.default_max_tokens),
        eff_max_rpm: user.max_rpm.unwrap_or(settings.default_max_rpm),
        eff_max_concurrent: user
            .max_concurrent
            .unwrap_or(settings.default_max_concurrent),
        allowed_models,
        must_change_password: user.must_change_password,
        auth_method: auth_method.to_string(),
        policy,
        total_tokens_used,
    }
}

fn unix_now_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::crypto::{generate_raw_api_key, key_prefix};
    use crate::auth::session::{sign_session_token, SessionPayload};
    use crate::storage::schema::{ApiKeyRecord, SessionRecord};

    #[test]
    fn authenticator_verifies_api_key_and_session_and_worker_secret() {
        let store = Arc::new(AccessStore::open_in_memory().unwrap());
        store
            .insert_user(&UserRecord {
                id: "u1".into(),
                username: "alice".into(),
                role: "admin".into(),
                enabled: true,
                max_ctx: Some(65_536),
                max_tokens: None,
                max_rpm: None,
                max_concurrent: None,
                allowed_models: "[\"*\"]".into(),
                total_requests: 0,
                total_prompt_tokens: 0,
                total_completion_tokens: 0,
                created_at: 1_700_000_000.0,
                last_seen_at: None,
                email: Some("alice@zako.local".into()),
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

        let raw_key = generate_raw_api_key();
        store
            .insert_api_key(&ApiKeyRecord {
                id: "k1".into(),
                user_id: "u1".into(),
                name: "dev".into(),
                key_hash: hash_api_key(&raw_key),
                key_prefix: key_prefix(&raw_key),
                enabled: true,
                created_at: 1_700_000_000.0,
                expires_at: None,
                last_used_at: None,
                total_requests: 0,
                policy_json: Some(r#"{"allowed_models":["qwen4-*"],"rpm_limit":5}"#.into()),
                total_prompt_tokens: 10,
                total_completion_tokens: 20,
                total_errors: 0,
                total_latency_ms: 0.0,
                max_latency_ms: 0.0,
            })
            .unwrap();

        let secret = b"session-hmac-secret".to_vec();
        store
            .insert_session(&SessionRecord {
                id: "sid1".into(),
                user_id: "u1".into(),
                expires_at: 2_000_000_000,
            })
            .unwrap();

        let auth = Authenticator::new(
            Arc::clone(&store),
            secret.clone(),
            Some("worker-secret-123".into()),
            None,
        );

        let ctx = auth
            .authenticate_api_key(
                &raw_key,
                AuthRequirements {
                    require_admin: true,
                    ..Default::default()
                },
                Some(1_700_000_100.0),
            )
            .unwrap();
        assert_eq!(ctx.username, "alice");
        assert_eq!(ctx.eff_max_ctx, 65_536);
        assert_eq!(ctx.total_tokens_used, 30);
        assert!(auth
            .enforce_key_policy(&ctx, Some("qwen4-35b-a3b"), 10, Some(1_700_000_100.0))
            .allowed);
        assert!(!auth
            .enforce_key_policy(&ctx, Some("gemma-4-26b"), 10, Some(1_700_000_100.0))
            .allowed);

        let tok = sign_session_token(
            &secret,
            &SessionPayload {
                uid: "u1".into(),
                role: "admin".into(),
                sid: "sid1".into(),
                iat: 1_700_000_000,
                exp: 2_000_000_000,
            },
        )
        .unwrap();
        let sctx = auth
            .authenticate_session(&tok, AuthRequirements::default(), Some(1_700_000_500))
            .unwrap();
        assert_eq!(sctx.auth_method, "session");
        assert_eq!(sctx.user_id, "u1");

        assert!(auth.verify_worker_header(Some("worker-secret-123")));
        assert!(!auth.verify_worker_header(Some("wrong")));
    }
}
