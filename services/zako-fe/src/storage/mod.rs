pub mod request_log;
pub mod schema;
pub mod usage;

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use rusqlite::{params, Connection, OptionalExtension, Row};
use thiserror::Error;

use self::schema::{
    apply_schema_and_migrations, configure_connection, ApiKeyRecord, AuditEventRecord,
    GlobalSettings, ModelConfigRecord, NodePolicyRecord, OperatorEventRecord, RoutingGroupRecord,
    InviteRecord, SessionRecord, SettingRecord, UsageByModelRecord, UserRecord, WarmScheduleRecord,
};

#[derive(Debug, Error)]
pub enum StorageError {
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

pub struct AccessStore {
    conn: Mutex<Connection>,
    request_log_clear_gen: AtomicU64,
}

impl AccessStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StorageError> {
        let conn = Connection::open(path)?;
        configure_connection(&conn, false)?;
        apply_schema_and_migrations(&conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
            request_log_clear_gen: AtomicU64::new(0),
        })
    }

    pub fn open_in_memory() -> Result<Self, StorageError> {
        let conn = Connection::open_in_memory()?;
        configure_connection(&conn, true)?;
        apply_schema_and_migrations(&conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
            request_log_clear_gen: AtomicU64::new(0),
        })
    }

    pub fn request_log_clear_gen(&self) -> u64 {
        self.request_log_clear_gen.load(Ordering::Acquire)
    }

    pub fn with_conn<F, T>(&self, f: F) -> Result<T, StorageError>
    where
        F: FnOnce(&Connection) -> rusqlite::Result<T>,
    {
        let guard = self.conn.lock().expect("access store mutex poisoned");
        Ok(f(&guard)?)
    }

    pub fn table_names(&self) -> Result<Vec<String>, StorageError> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT name FROM sqlite_master
                 WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
                 ORDER BY name",
            )?;
            let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
            rows.collect()
        })
    }

    pub fn list_users(&self) -> Result<Vec<UserRecord>, StorageError> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, username, role, enabled, max_ctx, max_tokens, max_rpm, max_concurrent,
                        allowed_models, total_requests, total_prompt_tokens, total_completion_tokens,
                        created_at, last_seen_at, email, password_hash, must_change_password,
                        total_errors, total_latency_ms, max_latency_ms, totp_secret, totp_enabled,
                        totp_pending_secret, totp_last_step
                 FROM users
                 ORDER BY created_at ASC, username ASC",
            )?;
            let rows = stmt.query_map([], map_user_row)?;
            rows.collect()
        })
    }

    pub fn get_user_by_id(&self, user_id: &str) -> Result<Option<UserRecord>, StorageError> {
        self.with_conn(|conn| {
            conn.query_row(
                "SELECT id, username, role, enabled, max_ctx, max_tokens, max_rpm, max_concurrent,
                        allowed_models, total_requests, total_prompt_tokens, total_completion_tokens,
                        created_at, last_seen_at, email, password_hash, must_change_password,
                        total_errors, total_latency_ms, max_latency_ms, totp_secret, totp_enabled,
                        totp_pending_secret, totp_last_step
                 FROM users WHERE id = ?1",
                params![user_id],
                map_user_row,
            )
            .optional()
        })
    }

    pub fn get_user_by_username_or_email(
        &self,
        identifier: &str,
    ) -> Result<Option<UserRecord>, StorageError> {
        self.with_conn(|conn| {
            conn.query_row(
                "SELECT id, username, role, enabled, max_ctx, max_tokens, max_rpm, max_concurrent,
                        allowed_models, total_requests, total_prompt_tokens, total_completion_tokens,
                        created_at, last_seen_at, email, password_hash, must_change_password,
                        total_errors, total_latency_ms, max_latency_ms, totp_secret, totp_enabled,
                        totp_pending_secret, totp_last_step
                 FROM users
                 WHERE LOWER(username) = LOWER(?1) OR LOWER(email) = LOWER(?1)
                 LIMIT 1",
                params![identifier],
                map_user_row,
            )
            .optional()
        })
    }

    pub fn insert_user(&self, user: &UserRecord) -> Result<(), StorageError> {
        self.with_conn(|conn| {
            conn.execute(
                "INSERT INTO users (
                    id, username, role, enabled, max_ctx, max_tokens, max_rpm, max_concurrent,
                    allowed_models, total_requests, total_prompt_tokens, total_completion_tokens,
                    created_at, last_seen_at, email, password_hash, must_change_password,
                    total_errors, total_latency_ms, max_latency_ms, totp_secret, totp_enabled,
                    totp_pending_secret, totp_last_step
                 ) VALUES (
                    ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8,
                    ?9, ?10, ?11, ?12,
                    ?13, ?14, ?15, ?16, ?17,
                    ?18, ?19, ?20, ?21, ?22,
                    ?23, ?24
                 )",
                params![
                    user.id,
                    user.username,
                    user.role,
                    i64::from(user.enabled),
                    user.max_ctx,
                    user.max_tokens,
                    user.max_rpm,
                    user.max_concurrent,
                    user.allowed_models,
                    user.total_requests,
                    user.total_prompt_tokens,
                    user.total_completion_tokens,
                    user.created_at,
                    user.last_seen_at,
                    user.email,
                    user.password_hash,
                    i64::from(user.must_change_password),
                    user.total_errors,
                    user.total_latency_ms,
                    user.max_latency_ms,
                    user.totp_secret,
                    i64::from(user.totp_enabled),
                    user.totp_pending_secret,
                    user.totp_last_step,
                ],
            )?;
            Ok(())
        })
    }

    /// Atomic TOTP replay guard matching Python `UPDATE users SET totp_last_step = ? WHERE id = ? AND totp_last_step < ?`.
    pub fn advance_totp_last_step(&self, user_id: &str, step: i64) -> Result<bool, StorageError> {
        self.with_conn(|conn| {
            let changed = conn.execute(
                "UPDATE users SET totp_last_step = ?1 WHERE id = ?2 AND totp_last_step < ?1",
                params![step, user_id],
            )?;
            Ok(changed > 0)
        })
    }

    pub fn list_api_keys(&self) -> Result<Vec<ApiKeyRecord>, StorageError> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, user_id, name, key_hash, key_prefix, enabled, created_at, expires_at,
                        last_used_at, total_requests, policy_json, total_prompt_tokens,
                        total_completion_tokens, total_errors, total_latency_ms, max_latency_ms
                 FROM api_keys
                 ORDER BY created_at ASC",
            )?;
            let rows = stmt.query_map([], map_api_key_row)?;
            rows.collect()
        })
    }

    pub fn get_api_key_by_hash(&self, key_hash: &str) -> Result<Option<ApiKeyRecord>, StorageError> {
        self.with_conn(|conn| {
            conn.query_row(
                "SELECT id, user_id, name, key_hash, key_prefix, enabled, created_at, expires_at,
                        last_used_at, total_requests, policy_json, total_prompt_tokens,
                        total_completion_tokens, total_errors, total_latency_ms, max_latency_ms
                 FROM api_keys WHERE key_hash = ?1",
                params![key_hash],
                map_api_key_row,
            )
            .optional()
        })
    }

    pub fn insert_api_key(&self, key: &ApiKeyRecord) -> Result<(), StorageError> {
        self.with_conn(|conn| {
            conn.execute(
                "INSERT INTO api_keys (
                    id, user_id, name, key_hash, key_prefix, enabled, created_at, expires_at,
                    last_used_at, total_requests, policy_json, total_prompt_tokens,
                    total_completion_tokens, total_errors, total_latency_ms, max_latency_ms
                 ) VALUES (
                    ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8,
                    ?9, ?10, ?11, ?12,
                    ?13, ?14, ?15, ?16
                 )",
                params![
                    key.id,
                    key.user_id,
                    key.name,
                    key.key_hash,
                    key.key_prefix,
                    i64::from(key.enabled),
                    key.created_at,
                    key.expires_at,
                    key.last_used_at,
                    key.total_requests,
                    key.policy_json,
                    key.total_prompt_tokens,
                    key.total_completion_tokens,
                    key.total_errors,
                    key.total_latency_ms,
                    key.max_latency_ms,
                ],
            )?;
            Ok(())
        })
    }

    pub fn list_sessions(&self) -> Result<Vec<SessionRecord>, StorageError> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, user_id, expires_at FROM sessions ORDER BY expires_at DESC",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok(SessionRecord {
                    id: r.get(0)?,
                    user_id: r.get(1)?,
                    expires_at: r.get(2)?,
                })
            })?;
            rows.collect()
        })
    }

    pub fn has_active_session(
        &self,
        session_id: &str,
        user_id: &str,
        now_secs: i64,
    ) -> Result<bool, StorageError> {
        self.with_conn(|conn| {
            let found: Option<i64> = conn
                .query_row(
                    "SELECT 1 FROM sessions WHERE id = ?1 AND user_id = ?2 AND expires_at > ?3",
                    params![session_id, user_id, now_secs],
                    |r| r.get(0),
                )
                .optional()?;
            Ok(found.is_some())
        })
    }

    pub fn insert_session(&self, session: &SessionRecord) -> Result<(), StorageError> {
        self.with_conn(|conn| {
            conn.execute(
                "INSERT INTO sessions (id, user_id, expires_at) VALUES (?1, ?2, ?3)",
                params![session.id, session.user_id, session.expires_at],
            )?;
            Ok(())
        })
    }

    pub fn delete_session(&self, session_id: &str, user_id: &str) -> Result<bool, StorageError> {
        self.with_conn(|conn| {
            let changed = conn.execute(
                "DELETE FROM sessions WHERE id = ?1 AND user_id = ?2",
                params![session_id, user_id],
            )?;
            Ok(changed > 0)
        })
    }

    pub fn list_settings(&self) -> Result<Vec<SettingRecord>, StorageError> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT key, value FROM settings WHERE key NOT LIKE '\\_%' ESCAPE '\\' AND key != 'session_secret' ORDER BY key ASC",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok(SettingRecord {
                    key: r.get(0)?,
                    value: r.get(1)?,
                })
            })?;
            rows.collect()
        })
    }

    pub fn get_setting(&self, key: &str) -> Result<Option<String>, StorageError> {
        self.with_conn(|conn| {
            conn.query_row(
                "SELECT value FROM settings WHERE key = ?1",
                params![key],
                |r| r.get(0),
            )
            .optional()
        })
    }

    pub fn set_setting(&self, key: &str, value: &str) -> Result<(), StorageError> {
        self.with_conn(|conn| {
            conn.execute(
                "INSERT INTO settings (key, value) VALUES (?1, ?2)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![key, value],
            )?;
            Ok(())
        })
    }

    pub fn load_global_settings(&self) -> Result<GlobalSettings, StorageError> {
        let mut settings = GlobalSettings::default();
        for rec in self.list_settings()? {
            match rec.key.as_str() {
                "auth_enabled" => {
                    if let Ok(v) = serde_json::from_str::<bool>(&rec.value) {
                        settings.auth_enabled = v;
                    }
                }
                "max_users" => {
                    if let Ok(v) = serde_json::from_str::<i64>(&rec.value) {
                        settings.max_users = v;
                    }
                }
                "default_max_ctx" => {
                    if let Ok(v) = serde_json::from_str::<i64>(&rec.value) {
                        settings.default_max_ctx = v;
                    }
                }
                "default_max_tokens" => {
                    if let Ok(v) = serde_json::from_str::<i64>(&rec.value) {
                        settings.default_max_tokens = v;
                    }
                }
                "default_max_rpm" => {
                    if let Ok(v) = serde_json::from_str::<i64>(&rec.value) {
                        settings.default_max_rpm = v;
                    }
                }
                "default_max_concurrent" => {
                    if let Ok(v) = serde_json::from_str::<i64>(&rec.value) {
                        settings.default_max_concurrent = v;
                    }
                }
                "global_max_concurrent" => {
                    if let Ok(v) = serde_json::from_str::<i64>(&rec.value) {
                        settings.global_max_concurrent = v;
                    }
                }
                _ => {}
            }
        }
        Ok(settings)
    }

    pub fn list_model_configs(&self) -> Result<Vec<ModelConfigRecord>, StorageError> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT model_id, display_name, track, quant, tier, max_ctx, max_tokens, max_slots,
                        kv_mode, weights_gib, num_layers, num_kv_heads, head_dim, dflash_gib,
                        runtime_overhead_gib, rpm_limit, tpm_limit, enabled, keep_hot,
                        idle_timeout_sec, notes, updated_at
                 FROM model_configs
                 ORDER BY model_id ASC",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok(ModelConfigRecord {
                    model_id: r.get(0)?,
                    display_name: r.get(1)?,
                    track: r.get(2)?,
                    quant: r.get(3)?,
                    tier: r.get(4)?,
                    max_ctx: r.get(5)?,
                    max_tokens: r.get(6)?,
                    max_slots: r.get(7)?,
                    kv_mode: r.get(8)?,
                    weights_gib: r.get(9)?,
                    num_layers: r.get(10)?,
                    num_kv_heads: r.get(11)?,
                    head_dim: r.get(12)?,
                    dflash_gib: r.get(13)?,
                    runtime_overhead_gib: r.get(14)?,
                    rpm_limit: r.get(15)?,
                    tpm_limit: r.get(16)?,
                    enabled: r.get::<_, i64>(17)? != 0,
                    keep_hot: r.get::<_, i64>(18)? != 0,
                    idle_timeout_sec: r.get(19)?,
                    notes: r.get(20)?,
                    updated_at: r.get(21)?,
                })
            })?;
            rows.collect()
        })
    }

    pub fn list_usage_by_model(&self) -> Result<Vec<UsageByModelRecord>, StorageError> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT user_id, model, total_requests, total_prompt_tokens,
                        total_completion_tokens, total_errors, total_latency_ms,
                        max_latency_ms, last_used_at
                 FROM usage_by_model
                 ORDER BY user_id ASC, model ASC",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok(UsageByModelRecord {
                    user_id: r.get(0)?,
                    model: r.get(1)?,
                    total_requests: r.get(2)?,
                    total_prompt_tokens: r.get(3)?,
                    total_completion_tokens: r.get(4)?,
                    total_errors: r.get(5)?,
                    total_latency_ms: r.get(6)?,
                    max_latency_ms: r.get(7)?,
                    last_used_at: r.get(8)?,
                })
            })?;
            rows.collect()
        })
    }

    pub fn list_node_policies(&self) -> Result<Vec<NodePolicyRecord>, StorageError> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT node_name, hold, weight, concurrency_cap, max_memory_gib, url, tier,
                        max_ctx, max_concurrent, draining, updated_at
                 FROM node_policies
                 ORDER BY node_name ASC",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok(NodePolicyRecord {
                    node_name: r.get(0)?,
                    hold: r.get::<_, i64>(1)? != 0,
                    weight: r.get(2)?,
                    concurrency_cap: r.get(3)?,
                    max_memory_gib: r.get(4)?,
                    url: r.get(5)?,
                    tier: r.get(6)?,
                    max_ctx: r.get(7)?,
                    max_concurrent: r.get(8)?,
                    draining: r.get(9)?,
                    updated_at: r.get(10)?,
                })
            })?;
            rows.collect()
        })
    }

    pub fn list_routing_groups(&self) -> Result<Vec<RoutingGroupRecord>, StorageError> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT name, members_json, strategy, description, updated_at
                 FROM routing_groups
                 ORDER BY name ASC",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok(RoutingGroupRecord {
                    name: r.get(0)?,
                    members_json: r.get(1)?,
                    strategy: r.get(2)?,
                    description: r.get(3)?,
                    updated_at: r.get(4)?,
                })
            })?;
            rows.collect()
        })
    }

    pub fn list_warm_schedules(&self) -> Result<Vec<WarmScheduleRecord>, StorageError> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT node_name, model_id, enabled, timezone, days_json, warm_start, warm_end,
                        cold_idle_timeout_sec, unload_on_cold, updated_at
                 FROM warm_schedules
                 ORDER BY node_name ASC, model_id ASC",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok(WarmScheduleRecord {
                    node_name: r.get(0)?,
                    model_id: r.get(1)?,
                    enabled: r.get::<_, i64>(2)? != 0,
                    timezone: r.get(3)?,
                    days_json: r.get(4)?,
                    warm_start: r.get(5)?,
                    warm_end: r.get(6)?,
                    cold_idle_timeout_sec: r.get(7)?,
                    unload_on_cold: r.get::<_, i64>(8)? != 0,
                    updated_at: r.get(9)?,
                })
            })?;
            rows.collect()
        })
    }


    pub fn insert_request_log(
        &self,
        entry: &request_log::RequestLogEntry,
        max_rows: i64,
    ) -> Result<(), StorageError> {
        self.insert_request_log_if_gen(entry, max_rows, None).map(|_| ())
    }

    /// Insert a request log row unless `clear_request_logs` incremented `request_log_clear_gen`
    /// since `expected_gen` was captured (checked inside the SQLite mutex to prevent resurrection).
    pub fn insert_request_log_if_gen(
        &self,
        entry: &request_log::RequestLogEntry,
        max_rows: i64,
        expected_gen: Option<u64>,
    ) -> Result<bool, StorageError> {
        self.with_conn(|conn| {
            if let Some(expected) = expected_gen {
                if self.request_log_clear_gen.load(Ordering::Acquire) != expected {
                    return Ok(false);
                }
            }
            conn.execute(
                "INSERT OR REPLACE INTO request_logs (
                    id, created_at, finished_at, status, http_status,
                    user_id, username, key_id, key_name, key_prefix,
                    auth_method, endpoint, model, node, stream,
                    prompt_tokens, completion_tokens, latency_ms,
                    request_content, response_content
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20)",
                rusqlite::params![
                    entry.id,
                    entry.created_at,
                    entry.finished_at,
                    entry.status,
                    entry.http_status,
                    entry.user_id,
                    entry.username,
                    entry.key_id,
                    entry.key_name,
                    entry.key_prefix,
                    entry.auth_method,
                    entry.endpoint,
                    entry.model,
                    entry.node,
                    if entry.stream { 1i64 } else { 0i64 },
                    entry.prompt_tokens,
                    entry.completion_tokens,
                    entry.latency_ms,
                    entry.request_content,
                    entry.response_content,
                ],
            )?;
            if max_rows > 0 {
                conn.execute(
                    "DELETE FROM request_logs WHERE id NOT IN (
                        SELECT id FROM request_logs ORDER BY created_at DESC LIMIT ?1
                     )",
                    rusqlite::params![max_rows],
                )?;
            }
            Ok(true)
        })
    }

    pub fn list_request_logs(
        &self,
        filter: &request_log::RequestLogFilter,
    ) -> Result<Vec<request_log::RequestLogSummary>, StorageError> {
        fn like_pattern(raw: &str) -> String {
            let mut out = String::with_capacity(raw.len() + 2);
            out.push('%');
            for ch in raw.chars() {
                if matches!(ch, '\\' | '%' | '_') {
                    out.push('\\');
                }
                out.push(ch);
            }
            out.push('%');
            out
        }

        let limit = filter.limit.clamp(1, 500) as i64;
        let mut clauses: Vec<String> = Vec::new();
        let mut bind_vals: Vec<rusqlite::types::Value> = Vec::new();
        let push_val = |vals: &mut Vec<rusqlite::types::Value>, v: String| -> usize {
            vals.push(rusqlite::types::Value::Text(v));
            vals.len()
        };

        if let Some(ref s) = filter.status {
            let trimmed = s.trim();
            if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("all") {
                let p = push_val(&mut bind_vals, trimmed.to_lowercase());
                clauses.push(format!("LOWER(status) = ?{p}"));
            }
        }
        if let Some(ref m) = filter.model {
            let trimmed = m.trim();
            if !trimmed.is_empty() {
                let p = push_val(&mut bind_vals, like_pattern(&trimmed.to_lowercase()));
                clauses.push(format!("LOWER(model) LIKE ?{p} ESCAPE '\\'"));
            }
        }
        if let Some(ref u) = filter.user {
            let trimmed = u.trim();
            if !trimmed.is_empty() {
                let p = push_val(&mut bind_vals, like_pattern(&trimmed.to_lowercase()));
                clauses.push(format!(
                    "(LOWER(username) LIKE ?{p} ESCAPE '\\' OR LOWER(user_id) LIKE ?{p} ESCAPE '\\')"
                ));
            }
        }
        if let Some(ref k) = filter.key {
            let trimmed = k.trim();
            if !trimmed.is_empty() {
                let p = push_val(&mut bind_vals, like_pattern(&trimmed.to_lowercase()));
                clauses.push(format!(
                    "(LOWER(COALESCE(key_name, '')) LIKE ?{p} ESCAPE '\\' OR LOWER(COALESCE(key_prefix, '')) LIKE ?{p} ESCAPE '\\' OR LOWER(COALESCE(key_id, '')) LIKE ?{p} ESCAPE '\\')"
                ));
            }
        }
        if let Some(ref q) = filter.query {
            let trimmed = q.trim();
            if !trimmed.is_empty() {
                let p = push_val(&mut bind_vals, like_pattern(&trimmed.to_lowercase()));
                clauses.push(format!(
                    "(LOWER(id) LIKE ?{p} ESCAPE '\\' OR LOWER(model) LIKE ?{p} ESCAPE '\\' OR LOWER(username) LIKE ?{p} ESCAPE '\\' OR LOWER(endpoint) LIKE ?{p} ESCAPE '\\' OR LOWER(COALESCE(node, '')) LIKE ?{p} ESCAPE '\\' OR LOWER(request_content) LIKE ?{p} ESCAPE '\\' OR LOWER(response_content) LIKE ?{p} ESCAPE '\\')"
                ));
            }
        }

        let where_sql = if clauses.is_empty() {
            String::new()
        } else {
            format!("WHERE {}", clauses.join(" AND "))
        };
        bind_vals.push(rusqlite::types::Value::Integer(limit));
        let lim_idx = bind_vals.len();

        let sql = format!(
            "SELECT id, created_at, finished_at, status, http_status,
                    user_id, username, key_id, key_name, key_prefix,
                    auth_method, endpoint, model, node, stream,
                    prompt_tokens, completion_tokens, latency_ms,
                    SUBSTR(request_content, 1, 1024), SUBSTR(response_content, 1, 1024),
                    LENGTH(CAST(request_content AS BLOB)), LENGTH(CAST(response_content AS BLOB))
             FROM request_logs
             {where_sql}
             ORDER BY created_at DESC
             LIMIT ?{lim_idx}"
        );

        self.with_conn(|conn| {
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map(rusqlite::params_from_iter(bind_vals.iter()), |r| {
                let req_head: String = r.get(18)?;
                let resp_head: String = r.get(19)?;
                let req_bytes: i64 = r.get(20)?;
                let resp_bytes: i64 = r.get(21)?;
                Ok(request_log::RequestLogSummary {
                    id: r.get(0)?,
                    created_at: r.get(1)?,
                    finished_at: r.get(2)?,
                    status: r.get(3)?,
                    http_status: r.get(4)?,
                    user_id: r.get(5)?,
                    username: r.get(6)?,
                    key_id: r.get(7)?,
                    key_name: r.get(8)?,
                    key_prefix: r.get(9)?,
                    auth_method: r.get(10)?,
                    endpoint: r.get(11)?,
                    model: r.get(12)?,
                    node: r.get(13)?,
                    stream: r.get::<_, i64>(14)? != 0,
                    prompt_tokens: r.get(15)?,
                    completion_tokens: r.get(16)?,
                    latency_ms: r.get(17)?,
                    request_preview: request_log::make_preview(&req_head),
                    response_preview: request_log::make_preview(&resp_head),
                    request_bytes: req_bytes.max(0) as usize,
                    response_bytes: resp_bytes.max(0) as usize,
                })
            })?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            Ok(out)
        })
    }

    pub fn get_request_log(
        &self,
        id: &str,
    ) -> Result<Option<request_log::RequestLogEntry>, StorageError> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, created_at, finished_at, status, http_status,
                        user_id, username, key_id, key_name, key_prefix,
                        auth_method, endpoint, model, node, stream,
                        prompt_tokens, completion_tokens, latency_ms,
                        request_content, response_content
                 FROM request_logs
                 WHERE id = ?1",
            )?;
            let mut rows = stmt.query_map(rusqlite::params![id], |r| {
                Ok(request_log::RequestLogEntry {
                    id: r.get(0)?,
                    created_at: r.get(1)?,
                    finished_at: r.get(2)?,
                    status: r.get(3)?,
                    http_status: r.get(4)?,
                    user_id: r.get(5)?,
                    username: r.get(6)?,
                    key_id: r.get(7)?,
                    key_name: r.get(8)?,
                    key_prefix: r.get(9)?,
                    auth_method: r.get(10)?,
                    endpoint: r.get(11)?,
                    model: r.get(12)?,
                    node: r.get(13)?,
                    stream: r.get::<_, i64>(14)? != 0,
                    prompt_tokens: r.get(15)?,
                    completion_tokens: r.get(16)?,
                    latency_ms: r.get(17)?,
                    request_content: r.get(18)?,
                    response_content: r.get(19)?,
                })
            })?;
            match rows.next() {
                Some(r) => Ok(Some(r?)),
                None => Ok(None),
            }
        })
    }

    pub fn clear_request_logs(&self) -> Result<usize, StorageError> {
        self.with_conn(|conn| {
            self.request_log_clear_gen.fetch_add(1, Ordering::SeqCst);
            let n = conn.execute("DELETE FROM request_logs", [])?;
            Ok(n)
        })
    }

    pub fn list_audit_events(&self) -> Result<Vec<AuditEventRecord>, StorageError> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, timestamp, event_type, actor_id, actor_name, target_type, target_id, details
                 FROM audit_events
                 ORDER BY id ASC",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok(AuditEventRecord {
                    id: r.get(0)?,
                    timestamp: r.get(1)?,
                    event_type: r.get(2)?,
                    actor_id: r.get(3)?,
                    actor_name: r.get(4)?,
                    target_type: r.get(5)?,
                    target_id: r.get(6)?,
                    details: r.get(7)?,
                })
            })?;
            rows.collect()
        })
    }

    pub fn list_operator_events(&self) -> Result<Vec<OperatorEventRecord>, StorageError> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, timestamp, actor_id, actor_name, method, route, status
                 FROM operator_events
                 ORDER BY id ASC",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok(OperatorEventRecord {
                    id: r.get(0)?,
                    timestamp: r.get(1)?,
                    actor_id: r.get(2)?,
                    actor_name: r.get(3)?,
                    method: r.get(4)?,
                    route: r.get(5)?,
                    status: r.get(6)?,
                })
            })?;
            rows.collect()
        })
    }
}

fn map_user_row(r: &Row<'_>) -> rusqlite::Result<UserRecord> {
    Ok(UserRecord {
        id: r.get(0)?,
        username: r.get(1)?,
        role: r.get(2)?,
        enabled: r.get::<_, i64>(3)? != 0,
        max_ctx: r.get(4)?,
        max_tokens: r.get(5)?,
        max_rpm: r.get(6)?,
        max_concurrent: r.get(7)?,
        allowed_models: r.get(8)?,
        total_requests: r.get(9)?,
        total_prompt_tokens: r.get(10)?,
        total_completion_tokens: r.get(11)?,
        created_at: r.get(12)?,
        last_seen_at: r.get(13)?,
        email: r.get(14)?,
        password_hash: r.get(15)?,
        must_change_password: r.get::<_, i64>(16)? != 0,
        total_errors: r.get(17)?,
        total_latency_ms: r.get(18)?,
        max_latency_ms: r.get(19)?,
        totp_secret: r.get(20)?,
        totp_enabled: r.get::<_, i64>(21)? != 0,
        totp_pending_secret: r.get(22)?,
        totp_last_step: r.get(23)?,
    })
}

fn map_api_key_row(r: &Row<'_>) -> rusqlite::Result<ApiKeyRecord> {
    Ok(ApiKeyRecord {
        id: r.get(0)?,
        user_id: r.get(1)?,
        name: r.get(2)?,
        key_hash: r.get(3)?,
        key_prefix: r.get(4)?,
        enabled: r.get::<_, i64>(5)? != 0,
        created_at: r.get(6)?,
        expires_at: r.get(7)?,
        last_used_at: r.get(8)?,
        total_requests: r.get(9)?,
        policy_json: r.get(10)?,
        total_prompt_tokens: r.get(11)?,
        total_completion_tokens: r.get(12)?,
        total_errors: r.get(13)?,
        total_latency_ms: r.get(14)?,
        max_latency_ms: r.get(15)?,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InviteClaimOutcome {
    Claimed,
    NotFoundOrUnavailable,
    UsernameTaken,
    EmailTaken,
}

impl AccessStore {
    pub fn insert_invite(&self, inv: &InviteRecord) -> Result<(), StorageError> {
        self.with_conn(|conn| {
            conn.execute(
                "INSERT INTO invites (
                    id, token_hash, role, email, note, allowed_models,
                    max_ctx, max_tokens, max_rpm, max_concurrent,
                    auto_mint_key, created_by, created_at, expires_at,
                    used_at, used_by_user_id, revoked_at
                 ) VALUES (
                    ?1, ?2, ?3, ?4, ?5, ?6,
                    ?7, ?8, ?9, ?10,
                    ?11, ?12, ?13, ?14,
                    ?15, ?16, ?17
                 )",
                params![
                    inv.id,
                    inv.token_hash,
                    inv.role,
                    inv.email,
                    inv.note,
                    inv.allowed_models,
                    inv.max_ctx,
                    inv.max_tokens,
                    inv.max_rpm,
                    inv.max_concurrent,
                    i64::from(inv.auto_mint_key),
                    inv.created_by,
                    inv.created_at,
                    inv.expires_at,
                    inv.used_at,
                    inv.used_by_user_id,
                    inv.revoked_at,
                ],
            )?;
            Ok(())
        })
    }

    pub fn list_invites(&self) -> Result<Vec<InviteRecord>, StorageError> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, token_hash, role, email, note, allowed_models,
                        max_ctx, max_tokens, max_rpm, max_concurrent,
                        auto_mint_key, created_by, created_at, expires_at,
                        used_at, used_by_user_id, revoked_at
                 FROM invites
                 ORDER BY created_at DESC",
            )?;
            let rows = stmt.query_map([], map_invite_row)?;
            rows.collect()
        })
    }

    pub fn get_invite_by_token_hash(
        &self,
        token_hash: &str,
    ) -> Result<Option<InviteRecord>, StorageError> {
        self.with_conn(|conn| {
            conn.query_row(
                "SELECT id, token_hash, role, email, note, allowed_models,
                        max_ctx, max_tokens, max_rpm, max_concurrent,
                        auto_mint_key, created_by, created_at, expires_at,
                        used_at, used_by_user_id, revoked_at
                 FROM invites
                 WHERE token_hash = ?1
                 LIMIT 1",
                params![token_hash],
                map_invite_row,
            )
            .optional()
        })
    }

    pub fn revoke_invite(&self, id: &str, now: f64) -> Result<bool, StorageError> {
        self.with_conn(|conn| {
            let changed = conn.execute(
                "UPDATE invites
                 SET revoked_at = ?1
                 WHERE id = ?2 AND used_at IS NULL AND revoked_at IS NULL",
                params![now, id],
            )?;
            Ok(changed > 0)
        })
    }

    /// Atomically claims a valid single-use invite, creates the user, and optionally inserts a starter API key.
    pub fn claim_invite_and_create_user(
        &self,
        token_hash: &str,
        now: f64,
        user: &UserRecord,
        starter_key: Option<&ApiKeyRecord>,
    ) -> Result<InviteClaimOutcome, StorageError> {
        self.with_conn(|conn| {
            let tx = conn.unchecked_transaction()?;

            let username_exists: i64 = tx.query_row(
                "SELECT COUNT(*) FROM users WHERE LOWER(username) = LOWER(?1)",
                params![user.username],
                |r| r.get(0),
            )?;
            if username_exists > 0 {
                return Ok(InviteClaimOutcome::UsernameTaken);
            }

            if let Some(ref email) = user.email {
                let email_exists: i64 = tx.query_row(
                    "SELECT COUNT(*) FROM users WHERE email IS NOT NULL AND LOWER(email) = LOWER(?1)",
                    params![email],
                    |r| r.get(0),
                )?;
                if email_exists > 0 {
                    return Ok(InviteClaimOutcome::EmailTaken);
                }
            }

            let claimed = tx.execute(
                "UPDATE invites
                 SET used_at = ?1, used_by_user_id = ?2
                 WHERE token_hash = ?3
                   AND used_at IS NULL
                   AND revoked_at IS NULL
                   AND expires_at > ?1",
                params![now, user.id, token_hash],
            )?;
            if claimed == 0 {
                return Ok(InviteClaimOutcome::NotFoundOrUnavailable);
            }

            tx.execute(
                "INSERT INTO users (
                    id, username, role, enabled, max_ctx, max_tokens, max_rpm, max_concurrent,
                    allowed_models, total_requests, total_prompt_tokens, total_completion_tokens,
                    created_at, last_seen_at, email, password_hash, must_change_password,
                    total_errors, total_latency_ms, max_latency_ms, totp_secret, totp_enabled,
                    totp_pending_secret, totp_last_step
                 ) VALUES (
                    ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8,
                    ?9, ?10, ?11, ?12,
                    ?13, ?14, ?15, ?16, ?17,
                    ?18, ?19, ?20, ?21, ?22,
                    ?23, ?24
                 )",
                params![
                    user.id,
                    user.username,
                    user.role,
                    i64::from(user.enabled),
                    user.max_ctx,
                    user.max_tokens,
                    user.max_rpm,
                    user.max_concurrent,
                    user.allowed_models,
                    user.total_requests,
                    user.total_prompt_tokens,
                    user.total_completion_tokens,
                    user.created_at,
                    user.last_seen_at,
                    user.email,
                    user.password_hash,
                    i64::from(user.must_change_password),
                    user.total_errors,
                    user.total_latency_ms,
                    user.max_latency_ms,
                    user.totp_secret,
                    i64::from(user.totp_enabled),
                    user.totp_pending_secret,
                    user.totp_last_step,
                ],
            )?;

            if let Some(k) = starter_key {
                tx.execute(
                    "INSERT INTO api_keys (
                        id, user_id, name, key_hash, key_prefix, enabled,
                        created_at, expires_at, last_used_at, total_requests,
                        policy_json, total_prompt_tokens, total_completion_tokens,
                        total_errors, total_latency_ms, max_latency_ms
                     ) VALUES (
                        ?1, ?2, ?3, ?4, ?5, ?6,
                        ?7, ?8, ?9, ?10,
                        ?11, ?12, ?13,
                        ?14, ?15, ?16
                     )",
                    params![
                        k.id,
                        k.user_id,
                        k.name,
                        k.key_hash,
                        k.key_prefix,
                        i64::from(k.enabled),
                        k.created_at,
                        k.expires_at,
                        k.last_used_at,
                        k.total_requests,
                        k.policy_json,
                        k.total_prompt_tokens,
                        k.total_completion_tokens,
                        k.total_errors,
                        k.total_latency_ms,
                        k.max_latency_ms,
                    ],
                )?;
            }

            tx.commit()?;
            Ok(InviteClaimOutcome::Claimed)
        })
    }
}

fn map_invite_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<InviteRecord> {
    Ok(InviteRecord {
        id: r.get(0)?,
        token_hash: r.get(1)?,
        role: r.get(2)?,
        email: r.get(3)?,
        note: r.get(4)?,
        allowed_models: r.get(5)?,
        max_ctx: r.get(6)?,
        max_tokens: r.get(7)?,
        max_rpm: r.get(8)?,
        max_concurrent: r.get(9)?,
        auto_mint_key: r.get::<_, i64>(10)? != 0,
        created_by: r.get(11)?,
        created_at: r.get(12)?,
        expires_at: r.get(13)?,
        used_at: r.get(14)?,
        used_by_user_id: r.get(15)?,
        revoked_at: r.get(16)?,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use tokio::sync::watch;

    use super::schema::{ApiKeyRecord, UserRecord, TABLE_NAMES};
    use super::usage::{UsageBuffer, UsageEvent};
    use super::AccessStore;

    fn sample_user(id: &str, username: &str) -> UserRecord {
        UserRecord {
            id: id.to_string(),
            username: username.to_string(),
            role: "user".to_string(),
            enabled: true,
            max_ctx: None,
            max_tokens: None,
            max_rpm: None,
            max_concurrent: None,
            allowed_models: "[\"*\"]".to_string(),
            total_requests: 0,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            created_at: 1_700_000_000.0,
            last_seen_at: None,
            email: Some(format!("{username}@example.com")),
            password_hash: None,
            must_change_password: false,
            total_errors: 0,
            total_latency_ms: 0.0,
            max_latency_ms: 0.0,
            totp_secret: None,
            totp_enabled: false,
            totp_pending_secret: None,
            totp_last_step: -1,
        }
    }

    fn sample_key(id: &str, user_id: &str, hash: &str) -> ApiKeyRecord {
        ApiKeyRecord {
            id: id.to_string(),
            user_id: user_id.to_string(),
            name: "default".to_string(),
            key_hash: hash.to_string(),
            key_prefix: "zako_123456789...".to_string(),
            enabled: true,
            created_at: 1_700_000_000.0,
            expires_at: None,
            last_used_at: None,
            total_requests: 0,
            policy_json: None,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            total_errors: 0,
            total_latency_ms: 0.0,
            max_latency_ms: 0.0,
        }
    }

    #[test]
    fn schema_creates_all_11_tables_and_pragmas() {
        let path = format!("/dev/shm/zako_fe_schema_test_{}.db", std::process::id());
        let _ = std::fs::remove_file(&path);
        let store = AccessStore::open(&path).expect("open file db");
        let tables = store.table_names().expect("list tables");
        let expected: Vec<String> = TABLE_NAMES.iter().map(|s| s.to_string()).collect();
        assert_eq!(tables, expected);

        let (jm, sync_mode, busy, fk, temp_store): (String, i64, i64, i64, i64) = store
            .with_conn(|conn| {
                let jm: String = conn.query_row("PRAGMA journal_mode", [], |r| r.get(0))?;
                let sync_mode: i64 = conn.query_row("PRAGMA synchronous", [], |r| r.get(0))?;
                let busy: i64 = conn.query_row("PRAGMA busy_timeout", [], |r| r.get(0))?;
                let fk: i64 = conn.query_row("PRAGMA foreign_keys", [], |r| r.get(0))?;
                let temp_store: i64 = conn.query_row("PRAGMA temp_store", [], |r| r.get(0))?;
                Ok((jm, sync_mode, busy, fk, temp_store))
            })
            .expect("query pragmas");

        assert_eq!(jm.to_lowercase(), "wal");
        assert_eq!(sync_mode, 1); // NORMAL
        assert_eq!(busy, 5000);
        assert_eq!(fk, 1);
        assert_eq!(temp_store, 2); // MEMORY

        drop(store);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(format!("{path}-wal"));
        let _ = std::fs::remove_file(format!("{path}-shm"));
    }

    #[test]
    fn usage_buffer_accumulates_and_flushes_atomically() {
        let store = AccessStore::open_in_memory().expect("open mem db");
        store.insert_user(&sample_user("u1", "alice")).unwrap();
        store.insert_api_key(&sample_key("k1", "u1", "deadbeef")).unwrap();

        let buf = UsageBuffer::new();
        buf.record(UsageEvent {
            user_id: "u1".into(),
            key_id: Some("k1".into()),
            model: "qwen4-35b-a3b".into(),
            prompt_tokens: 100,
            completion_tokens: 50,
            error: false,
            latency_ms: 120.5,
            timestamp: 1_700_000_100.0,
        });
        buf.record(UsageEvent {
            user_id: "u1".into(),
            key_id: Some("k1".into()),
            model: "qwen4-35b-a3b".into(),
            prompt_tokens: 20,
            completion_tokens: 10,
            error: true,
            latency_ms: 250.0,
            timestamp: 1_700_000_200.0,
        });
        assert_eq!(buf.pending_key_tokens("k1"), 180);

        let stats = buf.flush_now(&store).expect("flush");
        assert_eq!(stats.users_flushed, 1);
        assert_eq!(stats.keys_flushed, 1);
        assert_eq!(stats.models_flushed, 1);
        assert!(buf.is_empty());

        let u = store.get_user_by_id("u1").unwrap().unwrap();
        assert_eq!(u.total_requests, 2);
        assert_eq!(u.total_prompt_tokens, 120);
        assert_eq!(u.total_completion_tokens, 60);
        assert_eq!(u.total_errors, 1);
        assert!((u.total_latency_ms - 370.5).abs() < 1e-6);
        assert!((u.max_latency_ms - 250.0).abs() < 1e-6);
        assert_eq!(u.last_seen_at, Some(1_700_000_200.0));

        let k = store.get_api_key_by_hash("deadbeef").unwrap().unwrap();
        assert_eq!(k.total_requests, 2);
        assert_eq!(k.total_prompt_tokens, 120);
        assert_eq!(k.total_completion_tokens, 60);
        assert_eq!(k.total_errors, 1);

        let models = store.list_usage_by_model().unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].model, "qwen4-35b-a3b");
        assert_eq!(models[0].total_requests, 2);
        assert_eq!(models[0].total_prompt_tokens, 120);
        assert_eq!(models[0].total_completion_tokens, 60);
    }

    #[tokio::test]
    async fn usage_buffer_flushes_on_shutdown_signal() {
        let store = Arc::new(AccessStore::open_in_memory().unwrap());
        store.insert_user(&sample_user("u2", "bob")).unwrap();
        let buf = Arc::new(UsageBuffer::new());
        let (tx, rx) = watch::channel(false);
        let handle = Arc::clone(&buf).spawn_periodic_flush(
            Arc::clone(&store),
            Duration::from_secs(60),
            rx,
        );

        buf.record(UsageEvent {
            user_id: "u2".into(),
            key_id: None,
            model: "gemma-4-26b-a4b-it".into(),
            prompt_tokens: 42,
            completion_tokens: 8,
            error: false,
            latency_ms: 55.0,
            timestamp: 1_700_000_300.0,
        });
        tx.send(true).unwrap();
        handle.await.unwrap();

        let u = store.get_user_by_id("u2").unwrap().unwrap();
        assert_eq!(u.total_requests, 1);
        assert_eq!(u.total_prompt_tokens, 42);
        assert_eq!(u.total_completion_tokens, 8);
    }

    #[test]
    fn live_access_db_abi_parity_if_present() {
        let test_db = std::path::Path::new("/dev/shm/access_test.db");
        if !test_db.exists() {
            return;
        }
        let store = AccessStore::open(test_db).expect("open /dev/shm/access_test.db");
        let tables = store.table_names().expect("list tables");
        for expected in TABLE_NAMES {
            assert!(
                tables.iter().any(|t| t == expected),
                "missing table {expected}"
            );
        }
        let users = store.list_users().expect("read users");
        let keys = store.list_api_keys().expect("read api_keys");
        let sessions = store.list_sessions().expect("read sessions");
        let settings = store.list_settings().expect("read settings");
        let models = store.list_model_configs().expect("read model_configs");
        let usage = store.list_usage_by_model().expect("read usage_by_model");
        let nodes = store.list_node_policies().expect("read node_policies");
        let groups = store.list_routing_groups().expect("read routing_groups");
        let schedules = store.list_warm_schedules().expect("read warm_schedules");
        let audits = store.list_audit_events().expect("read audit_events");
        let ops = store.list_operator_events().expect("read operator_events");

        println!(
            "ABI_PARITY tables={} users={} api_keys={} sessions={} settings={} model_configs={} usage_by_model={} node_policies={} routing_groups={} warm_schedules={} audit_events={} operator_events={}",
            tables.len(),
            users.len(),
            keys.len(),
            sessions.len(),
            settings.len(),
            models.len(),
            usage.len(),
            nodes.len(),
            groups.len(),
            schedules.len(),
            audits.len(),
            ops.len()
        );

        assert!(!users.is_empty(), "expected live users");
        assert!(!keys.is_empty(), "expected live api_keys");
        assert!(!settings.is_empty(), "expected live settings");
        assert!(!models.is_empty(), "expected live model_configs");
    }
}
