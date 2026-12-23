use std::collections::HashSet;

use rusqlite::Connection;
use serde::{Deserialize, Serialize};

pub const TABLE_NAMES: [&str; 13] = [
    "api_keys",
    "audit_events",
    "invites",
    "model_configs",
    "node_policies",
    "operator_events",
    "request_logs",
    "routing_groups",
    "sessions",
    "settings",
    "usage_by_model",
    "users",
    "warm_schedules",
];

pub const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    role TEXT NOT NULL DEFAULT 'user',
    enabled INTEGER NOT NULL DEFAULT 1,
    max_ctx INTEGER,
    max_tokens INTEGER,
    max_rpm INTEGER,
    max_concurrent INTEGER,
    allowed_models TEXT NOT NULL DEFAULT '["*"]',
    total_requests INTEGER NOT NULL DEFAULT 0,
    total_prompt_tokens INTEGER NOT NULL DEFAULT 0,
    total_completion_tokens INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    last_seen_at REAL,
    email TEXT,
    password_hash TEXT,
    must_change_password INTEGER NOT NULL DEFAULT 0,
    total_errors INTEGER NOT NULL DEFAULT 0,
    total_latency_ms REAL NOT NULL DEFAULT 0.0,
    max_latency_ms REAL NOT NULL DEFAULT 0.0,
    totp_secret TEXT,
    totp_enabled INTEGER NOT NULL DEFAULT 0,
    totp_pending_secret TEXT,
    totp_last_step INTEGER NOT NULL DEFAULT -1
);

CREATE TABLE IF NOT EXISTS api_keys (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name TEXT NOT NULL DEFAULT 'default',
    key_hash TEXT NOT NULL UNIQUE,
    key_prefix TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    expires_at REAL,
    last_used_at REAL,
    total_requests INTEGER NOT NULL DEFAULT 0,
    policy_json TEXT,
    total_prompt_tokens INTEGER NOT NULL DEFAULT 0,
    total_completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_errors INTEGER NOT NULL DEFAULT 0,
    total_latency_ms REAL NOT NULL DEFAULT 0.0,
    max_latency_ms REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS usage_by_model (
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    total_requests INTEGER NOT NULL DEFAULT 0,
    total_prompt_tokens INTEGER NOT NULL DEFAULT 0,
    total_completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_errors INTEGER NOT NULL DEFAULT 0,
    total_latency_ms REAL NOT NULL DEFAULT 0.0,
    max_latency_ms REAL NOT NULL DEFAULT 0.0,
    last_used_at REAL,
    PRIMARY KEY (user_id, model)
);

CREATE INDEX IF NOT EXISTS idx_api_keys_user_id ON api_keys(user_id);
CREATE INDEX IF NOT EXISTS idx_api_keys_key_hash ON api_keys(key_hash);
CREATE INDEX IF NOT EXISTS idx_usage_by_model_user_id ON usage_by_model(user_id);

CREATE TABLE IF NOT EXISTS model_configs (
    model_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    track TEXT NOT NULL DEFAULT 'auto',
    quant TEXT NOT NULL DEFAULT 'q4_k_xl',
    tier TEXT NOT NULL DEFAULT 'auto',
    max_ctx INTEGER NOT NULL DEFAULT 32768,
    max_tokens INTEGER NOT NULL DEFAULT 32768,
    max_slots INTEGER NOT NULL DEFAULT 1,
    kv_mode TEXT NOT NULL DEFAULT 'int8',
    weights_gib REAL NOT NULL DEFAULT 18.0,
    num_layers INTEGER NOT NULL DEFAULT 40,
    num_kv_heads INTEGER NOT NULL DEFAULT 4,
    head_dim INTEGER NOT NULL DEFAULT 256,
    dflash_gib REAL NOT NULL DEFAULT 0.45,
    runtime_overhead_gib REAL NOT NULL DEFAULT 1.2,
    rpm_limit INTEGER,
    tpm_limit INTEGER,
    enabled INTEGER NOT NULL DEFAULT 1,
    keep_hot INTEGER NOT NULL DEFAULT 0,
    idle_timeout_sec INTEGER NOT NULL DEFAULT 300,
    notes TEXT NOT NULL DEFAULT '',
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS sessions_user_idx ON sessions(user_id);
CREATE INDEX IF NOT EXISTS sessions_expiry_idx ON sessions(expires_at);

CREATE TABLE IF NOT EXISTS operator_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    actor_id TEXT NOT NULL,
    actor_name TEXT NOT NULL,
    method TEXT NOT NULL,
    route TEXT NOT NULL,
    status INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS node_policies (
    node_name TEXT PRIMARY KEY,
    hold INTEGER NOT NULL DEFAULT 0,
    weight REAL,
    concurrency_cap INTEGER,
    max_memory_gib REAL,
    url TEXT,
    tier TEXT,
    max_ctx INTEGER,
    max_concurrent INTEGER,
    draining INTEGER,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    event_type TEXT NOT NULL,
    actor_id TEXT NOT NULL DEFAULT '',
    actor_name TEXT NOT NULL DEFAULT '',
    target_type TEXT NOT NULL DEFAULT '',
    target_id TEXT NOT NULL DEFAULT '',
    details TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS audit_events_type_idx ON audit_events(event_type);

CREATE TABLE IF NOT EXISTS routing_groups (
    name TEXT PRIMARY KEY,
    members_json TEXT NOT NULL,
    strategy TEXT NOT NULL DEFAULT 'priority',
    description TEXT NOT NULL DEFAULT '',
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS request_logs (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    finished_at REAL,
    status TEXT NOT NULL DEFAULT 'ok',
    http_status INTEGER,
    user_id TEXT NOT NULL DEFAULT '',
    username TEXT NOT NULL DEFAULT '',
    key_id TEXT,
    key_name TEXT,
    key_prefix TEXT,
    auth_method TEXT NOT NULL DEFAULT '',
    endpoint TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    node TEXT,
    stream INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    request_content TEXT NOT NULL DEFAULT '',
    response_content TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_request_logs_created_at ON request_logs(created_at DESC);

CREATE TABLE IF NOT EXISTS warm_schedules (
    node_name TEXT NOT NULL,
    model_id TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    timezone TEXT NOT NULL DEFAULT '+07:00',
    days_json TEXT NOT NULL DEFAULT '["mon","tue","wed","thu","fri","sat","sun"]',
    warm_start TEXT NOT NULL DEFAULT '08:00',
    warm_end TEXT NOT NULL DEFAULT '23:00',
    cold_idle_timeout_sec INTEGER NOT NULL DEFAULT 300,
    unload_on_cold INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL,
    PRIMARY KEY (node_name, model_id)
);

CREATE TABLE IF NOT EXISTS invites (
    id TEXT PRIMARY KEY,
    token_hash TEXT NOT NULL UNIQUE,
    role TEXT NOT NULL DEFAULT 'user',
    email TEXT,
    note TEXT NOT NULL DEFAULT '',
    allowed_models TEXT NOT NULL DEFAULT '["*"]',
    max_ctx INTEGER,
    max_tokens INTEGER,
    max_rpm INTEGER,
    max_concurrent INTEGER,
    auto_mint_key INTEGER NOT NULL DEFAULT 1,
    created_by TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    used_at REAL,
    used_by_user_id TEXT,
    revoked_at REAL
);
CREATE INDEX IF NOT EXISTS idx_invites_expires ON invites(expires_at);

CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email_unique ON users(email) WHERE email IS NOT NULL;
"#;

pub fn configure_connection(conn: &Connection, is_memory: bool) -> rusqlite::Result<()> {
    conn.execute_batch(
        "PRAGMA temp_store = MEMORY;
         PRAGMA foreign_keys = ON;
         PRAGMA busy_timeout = 5000;",
    )?;
    if !is_memory {
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;",
        )?;
    }
    Ok(())
}

fn table_columns(conn: &Connection, table: &str) -> rusqlite::Result<HashSet<String>> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let rows = stmt.query_map([], |r| r.get::<_, String>(1))?;
    let mut cols = HashSet::new();
    for col in rows {
        cols.insert(col?);
    }
    Ok(cols)
}

pub fn apply_schema_and_migrations(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(SCHEMA_SQL)?;

    let np_cols = table_columns(conn, "node_policies")?;
    for (col_name, col_def) in [
        ("max_memory_gib", "REAL"),
        ("url", "TEXT"),
        ("tier", "TEXT"),
        ("max_ctx", "INTEGER"),
        ("max_concurrent", "INTEGER"),
        ("draining", "INTEGER"),
    ] {
        if !np_cols.contains(col_name) {
            conn.execute(
                &format!("ALTER TABLE node_policies ADD COLUMN {col_name} {col_def}"),
                [],
            )?;
        }
    }

    let user_cols = table_columns(conn, "users")?;
    for (col_name, col_def) in [
        ("email", "TEXT"),
        ("password_hash", "TEXT"),
        ("must_change_password", "INTEGER NOT NULL DEFAULT 0"),
        ("total_errors", "INTEGER NOT NULL DEFAULT 0"),
        ("total_latency_ms", "REAL NOT NULL DEFAULT 0.0"),
        ("max_latency_ms", "REAL NOT NULL DEFAULT 0.0"),
        ("totp_secret", "TEXT"),
        ("totp_enabled", "INTEGER NOT NULL DEFAULT 0"),
        ("totp_pending_secret", "TEXT"),
        ("totp_last_step", "INTEGER NOT NULL DEFAULT -1"),
    ] {
        if !user_cols.contains(col_name) {
            conn.execute(
                &format!("ALTER TABLE users ADD COLUMN {col_name} {col_def}"),
                [],
            )?;
        }
    }

    let key_cols = table_columns(conn, "api_keys")?;
    for (col_name, col_def) in [
        ("policy_json", "TEXT"),
        ("total_prompt_tokens", "INTEGER NOT NULL DEFAULT 0"),
        ("total_completion_tokens", "INTEGER NOT NULL DEFAULT 0"),
        ("total_errors", "INTEGER NOT NULL DEFAULT 0"),
        ("total_latency_ms", "REAL NOT NULL DEFAULT 0.0"),
        ("max_latency_ms", "REAL NOT NULL DEFAULT 0.0"),
    ] {
        if !key_cols.contains(col_name) {
            conn.execute(
                &format!("ALTER TABLE api_keys ADD COLUMN {col_name} {col_def}"),
                [],
            )?;
        }
    }

    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email_unique ON users(email) WHERE email IS NOT NULL",
        [],
    )?;

    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GlobalSettings {
    pub auth_enabled: bool,
    pub max_users: i64,
    pub default_max_ctx: i64,
    pub default_max_tokens: i64,
    pub default_max_rpm: i64,
    pub default_max_concurrent: i64,
    pub global_max_concurrent: i64,
}

impl Default for GlobalSettings {
    fn default() -> Self {
        Self {
            auth_enabled: false,
            max_users: 64,
            default_max_ctx: 131_072,
            default_max_tokens: 32_768,
            default_max_rpm: 60,
            default_max_concurrent: 4,
            global_max_concurrent: 16,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserRecord {
    pub id: String,
    pub username: String,
    pub role: String,
    pub enabled: bool,
    pub max_ctx: Option<i64>,
    pub max_tokens: Option<i64>,
    pub max_rpm: Option<i64>,
    pub max_concurrent: Option<i64>,
    pub allowed_models: String,
    pub total_requests: i64,
    pub total_prompt_tokens: i64,
    pub total_completion_tokens: i64,
    pub created_at: f64,
    pub last_seen_at: Option<f64>,
    pub email: Option<String>,
    #[serde(skip_serializing)]
    pub password_hash: Option<String>,
    pub must_change_password: bool,
    pub total_errors: i64,
    pub total_latency_ms: f64,
    pub max_latency_ms: f64,
    #[serde(skip_serializing)]
    pub totp_secret: Option<String>,
    pub totp_enabled: bool,
    #[serde(skip_serializing)]
    pub totp_pending_secret: Option<String>,
    pub totp_last_step: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiKeyRecord {
    pub id: String,
    pub user_id: String,
    pub name: String,
    #[serde(skip_serializing)]
    pub key_hash: String,
    pub key_prefix: String,
    pub enabled: bool,
    pub created_at: f64,
    pub expires_at: Option<f64>,
    pub last_used_at: Option<f64>,
    pub total_requests: i64,
    pub policy_json: Option<String>,
    pub total_prompt_tokens: i64,
    pub total_completion_tokens: i64,
    pub total_errors: i64,
    pub total_latency_ms: f64,
    pub max_latency_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionRecord {
    pub id: String,
    pub user_id: String,
    pub expires_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UsageByModelRecord {
    pub user_id: String,
    pub model: String,
    pub total_requests: i64,
    pub total_prompt_tokens: i64,
    pub total_completion_tokens: i64,
    pub total_errors: i64,
    pub total_latency_ms: f64,
    pub max_latency_ms: f64,
    pub last_used_at: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SettingRecord {
    pub key: String,
    pub value: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfigRecord {
    pub model_id: String,
    pub display_name: String,
    pub track: String,
    pub quant: String,
    pub tier: String,
    pub max_ctx: i64,
    pub max_tokens: i64,
    pub max_slots: i64,
    pub kv_mode: String,
    pub weights_gib: f64,
    pub num_layers: i64,
    pub num_kv_heads: i64,
    pub head_dim: i64,
    pub dflash_gib: f64,
    pub runtime_overhead_gib: f64,
    pub rpm_limit: Option<i64>,
    pub tpm_limit: Option<i64>,
    pub enabled: bool,
    pub keep_hot: bool,
    pub idle_timeout_sec: i64,
    pub notes: String,
    pub updated_at: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodePolicyRecord {
    pub node_name: String,
    pub hold: bool,
    pub weight: Option<f64>,
    pub concurrency_cap: Option<i64>,
    pub max_memory_gib: Option<f64>,
    pub url: Option<String>,
    pub tier: Option<String>,
    pub max_ctx: Option<i64>,
    pub max_concurrent: Option<i64>,
    pub draining: Option<i64>,
    pub updated_at: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoutingGroupRecord {
    pub name: String,
    pub members_json: String,
    pub strategy: String,
    pub description: String,
    pub updated_at: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WarmScheduleRecord {
    pub node_name: String,
    pub model_id: String,
    pub enabled: bool,
    pub timezone: String,
    pub days_json: String,
    pub warm_start: String,
    pub warm_end: String,
    pub cold_idle_timeout_sec: i64,
    pub unload_on_cold: bool,
    pub updated_at: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditEventRecord {
    pub id: i64,
    pub timestamp: f64,
    pub event_type: String,
    pub actor_id: String,
    pub actor_name: String,
    pub target_type: String,
    pub target_id: String,
    pub details: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OperatorEventRecord {
    pub id: i64,
    pub timestamp: f64,
    pub actor_id: String,
    pub actor_name: String,
    pub method: String,
    pub route: String,
    pub status: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InviteRecord {
    pub id: String,
    #[serde(skip_serializing)]
    pub token_hash: String,
    pub role: String,
    pub email: Option<String>,
    pub note: String,
    pub allowed_models: String,
    pub max_ctx: Option<i64>,
    pub max_tokens: Option<i64>,
    pub max_rpm: Option<i64>,
    pub max_concurrent: Option<i64>,
    pub auto_mint_key: bool,
    pub created_by: String,
    pub created_at: f64,
    pub expires_at: f64,
    pub used_at: Option<f64>,
    pub used_by_user_id: Option<String>,
    pub revoked_at: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sensitive_record_fields_are_omitted_from_serialization() {
        let user = UserRecord {
            id: "usr_1".into(),
            username: "alice".into(),
            role: "user".into(),
            enabled: true,
            max_ctx: None,
            max_tokens: None,
            max_rpm: None,
            max_concurrent: None,
            allowed_models: r#"["*"]"#.into(),
            total_requests: 0,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            created_at: 1.0,
            last_seen_at: None,
            email: Some("alice@example.com".into()),
            password_hash: Some("scrypt$secret".into()),
            must_change_password: false,
            total_errors: 0,
            total_latency_ms: 0.0,
            max_latency_ms: 0.0,
            totp_secret: Some("BASE32SECRET".into()),
            totp_enabled: true,
            totp_pending_secret: Some("PENDINGSECRET".into()),
            totp_last_step: -1,
        };
        let uval = serde_json::to_value(&user).expect("serialize user");
        assert!(uval.get("password_hash").is_none());
        assert!(uval.get("totp_secret").is_none());
        assert!(uval.get("totp_pending_secret").is_none());
        assert_eq!(uval["username"], "alice");

        let key = ApiKeyRecord {
            id: "key_1".into(),
            user_id: "usr_1".into(),
            name: "default".into(),
            key_hash: "deadbeefhash".into(),
            key_prefix: "sk-zako-1234".into(),
            enabled: true,
            created_at: 1.0,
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
        let kval = serde_json::to_value(&key).expect("serialize key");
        assert!(kval.get("key_hash").is_none());
        assert_eq!(kval["key_prefix"], "sk-zako-1234");
    }
}
