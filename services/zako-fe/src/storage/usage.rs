use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rusqlite::params;
use tokio::sync::watch;
use tokio::task::JoinHandle;

use super::{AccessStore, StorageError};

#[derive(Debug, Clone, Default)]
pub struct UsageDelta {
    pub total_requests: i64,
    pub total_prompt_tokens: i64,
    pub total_completion_tokens: i64,
    pub total_errors: i64,
    pub total_latency_ms: f64,
    pub max_latency_ms: f64,
    pub last_ts: Option<f64>,
}

impl UsageDelta {
    pub fn add(
        &mut self,
        prompt_tokens: i64,
        completion_tokens: i64,
        error: bool,
        latency_ms: f64,
        ts: f64,
    ) {
        self.total_requests += 1;
        self.total_prompt_tokens += prompt_tokens.max(0);
        self.total_completion_tokens += completion_tokens.max(0);
        if error {
            self.total_errors += 1;
        }
        let lat = latency_ms.max(0.0);
        self.total_latency_ms += lat;
        if lat > self.max_latency_ms {
            self.max_latency_ms = lat;
        }
        self.last_ts = Some(match self.last_ts {
            Some(prev) if prev > ts => prev,
            _ => ts,
        });
    }

    pub fn merge_from(&mut self, other: &UsageDelta) {
        self.total_requests += other.total_requests;
        self.total_prompt_tokens += other.total_prompt_tokens;
        self.total_completion_tokens += other.total_completion_tokens;
        self.total_errors += other.total_errors;
        self.total_latency_ms += other.total_latency_ms;
        if other.max_latency_ms > self.max_latency_ms {
            self.max_latency_ms = other.max_latency_ms;
        }
        if let Some(ts) = other.last_ts {
            self.last_ts = Some(match self.last_ts {
                Some(prev) if prev > ts => prev,
                _ => ts,
            });
        }
    }
}

#[derive(Debug, Clone)]
pub struct UsageEvent {
    pub user_id: String,
    pub key_id: Option<String>,
    pub model: String,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub error: bool,
    pub latency_ms: f64,
    pub timestamp: f64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FlushStats {
    pub users_flushed: usize,
    pub keys_flushed: usize,
    pub models_flushed: usize,
}

#[derive(Default)]
struct UsageMaps {
    users: HashMap<String, UsageDelta>,
    keys: HashMap<String, UsageDelta>,
    models: HashMap<(String, String), UsageDelta>,
}

impl UsageMaps {
    fn is_empty(&self) -> bool {
        self.users.is_empty() && self.keys.is_empty() && self.models.is_empty()
    }
}

#[derive(Default)]
pub struct UsageBuffer {
    inner: Mutex<UsageMaps>,
}

impl UsageBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&self, event: UsageEvent) {
        let mut guard = self.inner.lock().expect("usage buffer mutex poisoned");
        if !event.user_id.is_empty() {
            guard
                .users
                .entry(event.user_id.clone())
                .or_default()
                .add(
                    event.prompt_tokens,
                    event.completion_tokens,
                    event.error,
                    event.latency_ms,
                    event.timestamp,
                );
            if !event.model.is_empty() {
                guard
                    .models
                    .entry((event.user_id.clone(), event.model.clone()))
                    .or_default()
                    .add(
                        event.prompt_tokens,
                        event.completion_tokens,
                        event.error,
                        event.latency_ms,
                        event.timestamp,
                    );
            }
        }
        if let Some(key_id) = event.key_id.filter(|k| !k.is_empty()) {
            guard.keys.entry(key_id).or_default().add(
                event.prompt_tokens,
                event.completion_tokens,
                event.error,
                event.latency_ms,
                event.timestamp,
            );
        }
    }

    pub fn pending_key_tokens(&self, key_id: &str) -> i64 {
        let guard = self.inner.lock().expect("usage buffer mutex poisoned");
        guard
            .keys
            .get(key_id)
            .map(|d| d.total_prompt_tokens + d.total_completion_tokens)
            .unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.inner
            .lock()
            .expect("usage buffer mutex poisoned")
            .is_empty()
    }

    /// Atomically drains pending deltas and flushes them in a single SQLite transaction.
    /// Safe to invoke on SIGTERM shutdown; restores unflushed deltas on DB error.
    pub fn flush_now(&self, store: &AccessStore) -> Result<FlushStats, StorageError> {
        let snapshot = {
            let mut guard = self.inner.lock().expect("usage buffer mutex poisoned");
            if guard.is_empty() {
                return Ok(FlushStats::default());
            }
            std::mem::take(&mut *guard)
        };

        let stats = FlushStats {
            users_flushed: snapshot.users.len(),
            keys_flushed: snapshot.keys.len(),
            models_flushed: snapshot.models.len(),
        };

        let res = store.with_conn(|conn| {
            let tx = conn.unchecked_transaction()?;
            {
                let mut user_stmt = tx.prepare_cached(
                    "UPDATE users
                     SET total_requests = total_requests + ?1,
                         total_prompt_tokens = total_prompt_tokens + ?2,
                         total_completion_tokens = total_completion_tokens + ?3,
                         total_errors = total_errors + ?4,
                         total_latency_ms = total_latency_ms + ?5,
                         max_latency_ms = MAX(max_latency_ms, ?6),
                         last_seen_at = CASE
                             WHEN ?7 IS NULL THEN last_seen_at
                             WHEN last_seen_at IS NULL THEN ?7
                             WHEN ?7 > last_seen_at THEN ?7
                             ELSE last_seen_at
                         END
                     WHERE id = ?8",
                )?;
                for (user_id, delta) in &snapshot.users {
                    user_stmt.execute(params![
                        delta.total_requests,
                        delta.total_prompt_tokens,
                        delta.total_completion_tokens,
                        delta.total_errors,
                        delta.total_latency_ms,
                        delta.max_latency_ms,
                        delta.last_ts,
                        user_id,
                    ])?;
                }

                let mut key_stmt = tx.prepare_cached(
                    "UPDATE api_keys
                     SET total_requests = total_requests + ?1,
                         total_prompt_tokens = total_prompt_tokens + ?2,
                         total_completion_tokens = total_completion_tokens + ?3,
                         total_errors = total_errors + ?4,
                         total_latency_ms = total_latency_ms + ?5,
                         max_latency_ms = MAX(max_latency_ms, ?6),
                         last_used_at = CASE
                             WHEN ?7 IS NULL THEN last_used_at
                             WHEN last_used_at IS NULL THEN ?7
                             WHEN ?7 > last_used_at THEN ?7
                             ELSE last_used_at
                         END
                     WHERE id = ?8",
                )?;
                for (key_id, delta) in &snapshot.keys {
                    key_stmt.execute(params![
                        delta.total_requests,
                        delta.total_prompt_tokens,
                        delta.total_completion_tokens,
                        delta.total_errors,
                        delta.total_latency_ms,
                        delta.max_latency_ms,
                        delta.last_ts,
                        key_id,
                    ])?;
                }

                let mut model_stmt = tx.prepare_cached(
                    "INSERT INTO usage_by_model (
                         user_id, model, total_requests, total_prompt_tokens,
                         total_completion_tokens, total_errors, total_latency_ms,
                         max_latency_ms, last_used_at
                     )
                     SELECT ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9
                     WHERE EXISTS (SELECT 1 FROM users WHERE id = ?1)
                     ON CONFLICT(user_id, model) DO UPDATE SET
                         total_requests = total_requests + excluded.total_requests,
                         total_prompt_tokens = total_prompt_tokens + excluded.total_prompt_tokens,
                         total_completion_tokens = total_completion_tokens + excluded.total_completion_tokens,
                         total_errors = total_errors + excluded.total_errors,
                         total_latency_ms = total_latency_ms + excluded.total_latency_ms,
                         max_latency_ms = MAX(max_latency_ms, excluded.max_latency_ms),
                         last_used_at = CASE
                             WHEN excluded.last_used_at IS NULL THEN last_used_at
                             WHEN last_used_at IS NULL THEN excluded.last_used_at
                             WHEN excluded.last_used_at > last_used_at THEN excluded.last_used_at
                             ELSE last_used_at
                         END",
                )?;
                for ((user_id, model), delta) in &snapshot.models {
                    model_stmt.execute(params![
                        user_id,
                        model,
                        delta.total_requests,
                        delta.total_prompt_tokens,
                        delta.total_completion_tokens,
                        delta.total_errors,
                        delta.total_latency_ms,
                        delta.max_latency_ms,
                        delta.last_ts,
                    ])?;
                }
            }
            tx.commit()?;
            Ok(())
        });

        if let Err(err) = res {
            let mut guard = self.inner.lock().expect("usage buffer mutex poisoned");
            for (k, v) in snapshot.users {
                guard.users.entry(k).or_default().merge_from(&v);
            }
            for (k, v) in snapshot.keys {
                guard.keys.entry(k).or_default().merge_from(&v);
            }
            for (k, v) in snapshot.models {
                guard.models.entry(k).or_default().merge_from(&v);
            }
            return Err(err);
        }

        Ok(stats)
    }

    pub fn spawn_periodic_flush(
        self: Arc<Self>,
        store: Arc<AccessStore>,
        interval: Duration,
        mut shutdown_rx: watch::Receiver<bool>,
    ) -> JoinHandle<()> {
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            // Skip immediate first tick.
            ticker.tick().await;
            loop {
                tokio::select! {
                    _ = ticker.tick() => {
                        let buf = Arc::clone(&self);
                        let st = Arc::clone(&store);
                        let _ = tokio::task::spawn_blocking(move || buf.flush_now(&st)).await;
                    }
                    changed = shutdown_rx.changed() => {
                        if changed.is_err() || *shutdown_rx.borrow() {
                            let buf = Arc::clone(&self);
                            let st = Arc::clone(&store);
                            let _ = tokio::task::spawn_blocking(move || buf.flush_now(&st)).await;
                            break;
                        }
                    }
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::schema::UserRecord;

    fn make_user(id: &str, username: &str) -> UserRecord {
        UserRecord {
            id: id.into(),
            username: username.into(),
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
        }
    }

    #[test]
    fn flush_now_skips_deleted_user_without_poisoning_batch() {
        let store = AccessStore::open_in_memory().expect("in-memory store");
        store.insert_user(&make_user("usr_keep", "keep")).unwrap();
        store.insert_user(&make_user("usr_gone", "gone")).unwrap();

        let buf = UsageBuffer::new();
        buf.record(UsageEvent {
            user_id: "usr_keep".into(),
            key_id: None,
            model: "qwen".into(),
            prompt_tokens: 10,
            completion_tokens: 20,
            error: false,
            latency_ms: 50.0,
            timestamp: 100.0,
        });
        buf.record(UsageEvent {
            user_id: "usr_gone".into(),
            key_id: None,
            model: "qwen".into(),
            prompt_tokens: 5,
            completion_tokens: 5,
            error: false,
            latency_ms: 10.0,
            timestamp: 101.0,
        });

        // Simulate user deletion before the 5s usage flush runs.
        store
            .with_conn(|conn| conn.execute("DELETE FROM users WHERE id = ?1", params!["usr_gone"]))
            .unwrap();

        let stats = buf.flush_now(&store).expect("flush must not fail on deleted user FK");
        assert_eq!(stats.users_flushed, 2);
        assert!(buf.is_empty());

        let kept_reqs: i64 = store
            .with_conn(|conn| {
                conn.query_row(
                    "SELECT total_requests FROM usage_by_model WHERE user_id = ?1 AND model = ?2",
                    params!["usr_keep", "qwen"],
                    |r| r.get(0),
                )
            })
            .expect("surviving user usage_by_model row present");
        assert_eq!(kept_reqs, 1);

        let gone_rows: i64 = store
            .with_conn(|conn| {
                conn.query_row(
                    "SELECT COUNT(*) FROM usage_by_model WHERE user_id = ?1",
                    params!["usr_gone"],
                    |r| r.get(0),
                )
            })
            .unwrap();
        assert_eq!(gone_rows, 0);
    }
}
