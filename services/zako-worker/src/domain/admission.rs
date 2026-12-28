//! RampMeter session-aware KV admission control (arXiv:2612.38927)
//! and KV Page Lifecycle Ledger counters (arXiv:2612.39579).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, PartialEq)]
pub enum AdmitDecision {
    /// RampMeter disabled or capacity available for a new session.
    AllowNew,
    /// Returning turn of an open agentic session; bypasses new-session deferral
    /// to protect its warm prefix KV cache from eviction-recompute collapse.
    AllowReturning,
    /// Open-session KV demand exceeds high-water mark; defer brand-new session briefly.
    DeferNewSession {
        open_sessions: usize,
        demand_ratio: f64,
    },
}

#[derive(Debug, Clone)]
struct SessionEntry {
    est_kv_tokens: u64,
    last_seen: Instant,
}

#[derive(Debug, Default)]
pub struct RampMeterSnapshot {
    pub enabled: bool,
    pub high_water: f64,
    pub open_sessions: usize,
    pub sessions_deferred_total: u64,
    pub returning_bypasses_total: u64,
    pub prefix_hits_total: u64,
    pub prefix_misses_total: u64,
    pub evictions_before_use_total: u64,
}

/// Session-aware KV admission controller + KV Page Lifecycle Ledger.
pub struct RampMeter {
    enabled: bool,
    high_water: f64,
    session_ttl: Duration,
    sessions: Mutex<HashMap<String, HashMap<u64, SessionEntry>>>,
    sessions_deferred_total: AtomicU64,
    returning_bypasses_total: AtomicU64,
    prefix_hits_total: AtomicU64,
    prefix_misses_total: AtomicU64,
    evictions_before_use_total: AtomicU64,
}

impl RampMeter {
    pub fn new(enabled: bool, high_water: f64, session_ttl: Duration) -> Self {
        Self {
            enabled,
            high_water: high_water.clamp(0.50, 0.99),
            session_ttl,
            sessions: Mutex::new(HashMap::new()),
            sessions_deferred_total: AtomicU64::new(0),
            returning_bypasses_total: AtomicU64::new(0),
            prefix_hits_total: AtomicU64::new(0),
            prefix_misses_total: AtomicU64::new(0),
            evictions_before_use_total: AtomicU64::new(0),
        }
    }

    pub fn from_env() -> Self {
        let enabled = std::env::var("ZAKO_RAMPMETER_ENABLE")
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
            .unwrap_or(true);
        let high_water = std::env::var("ZAKO_RAMPMETER_HIGH_WATER")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or(0.85);
        let ttl_sec = std::env::var("ZAKO_RAMPMETER_SESSION_TTL_SEC")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(120)
            .clamp(10, 3600);
        Self::new(enabled, high_water, Duration::from_secs(ttl_sec))
    }

    /// Derive a stable 64-bit session fingerprint from an explicit user/session tag
    /// or the leading prompt prefix (up to 512 tokens) + optional first-turn salt.
    pub fn session_key(explicit_tag: Option<&str>, prompt_ids: &[u32]) -> u64 {
        Self::session_key_with_salt(explicit_tag, prompt_ids, None)
    }

    /// Derive a stable 64-bit session fingerprint using an explicit tag if present,
    /// otherwise hashing the leading prompt prefix (up to 512 tokens) plus an optional
    /// per-conversation salt (e.g. first user message) so unrelated sessions sharing a
    /// long system prompt do not collide while multi-turn continuations stay stable.
    pub fn session_key_with_salt(
        explicit_tag: Option<&str>,
        prompt_ids: &[u32],
        fallback_salt: Option<&str>,
    ) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        const FNV_PRIME: u64 = 0x100000001b3;
        if let Some(tag) = explicit_tag.map(str::trim).filter(|s| !s.is_empty()) {
            for &b in tag.as_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(FNV_PRIME);
            }
            return h;
        }
        let prefix_len = prompt_ids.len().min(512);
        for &tok in &prompt_ids[..prefix_len] {
            h ^= tok as u64;
            h = h.wrapping_mul(FNV_PRIME);
        }
        if let Some(salt) = fallback_salt.map(str::trim).filter(|s| !s.is_empty()) {
            h ^= 0xff;
            h = h.wrapping_mul(FNV_PRIME);
            for &b in salt.as_bytes().iter().take(512) {
                h ^= b as u64;
                h = h.wrapping_mul(FNV_PRIME);
            }
        }
        h
    }

    /// Evaluate admission for a request at `now` (counting a deferral if deferred).
    pub fn evaluate_at(
        &self,
        model_id: &str,
        session_key: u64,
        prompt_tokens: u64,
        kv_capacity_tokens: u64,
        now: Instant,
    ) -> AdmitDecision {
        self.evaluate_at_with_policy(
            model_id,
            session_key,
            prompt_tokens,
            kv_capacity_tokens,
            now,
            true,
        )
    }

    /// Evaluate admission for a request at `now`, incrementing `sessions_deferred_total`
    /// only when `count_deferral` is true (e.g. first poll of a retry loop).
    pub fn evaluate_at_with_policy(
        &self,
        model_id: &str,
        session_key: u64,
        prompt_tokens: u64,
        kv_capacity_tokens: u64,
        now: Instant,
        count_deferral: bool,
    ) -> AdmitDecision {
        if !self.enabled || kv_capacity_tokens == 0 {
            return AdmitDecision::AllowNew;
        }
        let mut map = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        let model_sessions = map.entry(model_id.to_string()).or_default();
        model_sessions.retain(|_, s| now.saturating_duration_since(s.last_seen) <= self.session_ttl);

        let open_demand: u64 = model_sessions.values().map(|s| s.est_kv_tokens).sum();

        if let Some(existing) = model_sessions.get_mut(&session_key) {
            let projected_if_new = open_demand.saturating_add(prompt_tokens);
            let demand_ratio = projected_if_new as f64 / kv_capacity_tokens as f64;
            existing.est_kv_tokens = existing.est_kv_tokens.max(prompt_tokens);
            existing.last_seen = now;
            if demand_ratio > self.high_water {
                self.returning_bypasses_total.fetch_add(1, Ordering::Relaxed);
            }
            return AdmitDecision::AllowReturning;
        }

        let projected = open_demand.saturating_add(prompt_tokens);
        let demand_ratio = projected as f64 / kv_capacity_tokens as f64;

        if !model_sessions.is_empty() && demand_ratio > self.high_water {
            if count_deferral {
                self.sessions_deferred_total.fetch_add(1, Ordering::Relaxed);
            }
            return AdmitDecision::DeferNewSession {
                open_sessions: model_sessions.len(),
                demand_ratio,
            };
        }

        model_sessions.insert(
            session_key,
            SessionEntry {
                est_kv_tokens: prompt_tokens,
                last_seen: now,
            },
        );
        AdmitDecision::AllowNew
    }

    /// Force-register a session that was admitted after exhausting the deferral retry cap
    /// so it is counted in `open_demand` and recognized as returning on subsequent turns.
    pub fn register_admitted(
        &self,
        model_id: &str,
        session_key: u64,
        prompt_tokens: u64,
        now: Instant,
    ) {
        if !self.enabled {
            return;
        }
        let mut map = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        let model_sessions = map.entry(model_id.to_string()).or_default();
        model_sessions.retain(|_, s| now.saturating_duration_since(s.last_seen) <= self.session_ttl);
        model_sessions
            .entry(session_key)
            .and_modify(|e| {
                e.est_kv_tokens = e.est_kv_tokens.max(prompt_tokens);
                e.last_seen = now;
            })
            .or_insert(SessionEntry {
                est_kv_tokens: prompt_tokens,
                last_seen: now,
            });
    }

    /// Record a completed turn's final token count and prefix cache outcome
    /// (updating the KV Page Lifecycle Ledger).
    pub fn record_turn_completion(
        &self,
        model_id: &str,
        session_key: u64,
        total_tokens: u64,
        cached_tokens: u64,
        expected_returning: bool,
    ) {
        if cached_tokens > 0 {
            self.prefix_hits_total.fetch_add(1, Ordering::Relaxed);
        } else {
            self.prefix_misses_total.fetch_add(1, Ordering::Relaxed);
            if expected_returning {
                // Returning session suffered a full prefix miss -> prefix was evicted before reuse.
                self.evictions_before_use_total.fetch_add(1, Ordering::Relaxed);
            }
        }
        if !self.enabled {
            return;
        }
        let mut map = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        let model_sessions = map.entry(model_id.to_string()).or_default();
        model_sessions.insert(
            session_key,
            SessionEntry {
                est_kv_tokens: total_tokens,
                last_seen: Instant::now(),
            },
        );
    }

    pub fn snapshot(&self) -> RampMeterSnapshot {
        let now = Instant::now();
        let open_sessions = {
            let mut map = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
            let mut count = 0usize;
            for model_sessions in map.values_mut() {
                model_sessions.retain(|_, s| now.saturating_duration_since(s.last_seen) <= self.session_ttl);
                count += model_sessions.len();
            }
            count
        };
        RampMeterSnapshot {
            enabled: self.enabled,
            high_water: self.high_water,
            open_sessions,
            sessions_deferred_total: self.sessions_deferred_total.load(Ordering::Relaxed),
            returning_bypasses_total: self.returning_bypasses_total.load(Ordering::Relaxed),
            prefix_hits_total: self.prefix_hits_total.load(Ordering::Relaxed),
            prefix_misses_total: self.prefix_misses_total.load(Ordering::Relaxed),
            evictions_before_use_total: self.evictions_before_use_total.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn returning_session_bypasses_high_water_deferral() {
        let rm = RampMeter::new(true, 0.85, Duration::from_secs(60));
        let t0 = Instant::now();
        let cap = 10_000;

        // Admit two sessions totaling 8,000 tokens (80% <= 85%)
        assert_eq!(rm.evaluate_at("m1", 1, 4_000, cap, t0), AdmitDecision::AllowNew);
        assert_eq!(rm.evaluate_at("m1", 2, 4_000, cap, t0), AdmitDecision::AllowNew);

        // Brand-new session #3 asking for 1,000 tokens -> projected 90% > 85% -> Deferred
        match rm.evaluate_at("m1", 3, 1_000, cap, t0) {
            AdmitDecision::DeferNewSession { open_sessions, demand_ratio } => {
                assert_eq!(open_sessions, 2);
                assert!(demand_ratio > 0.85);
            }
            other => panic!("expected DeferNewSession, got {other:?}"),
        }

        // Returning turn of session #1 MUST bypass deferral
        assert_eq!(
            rm.evaluate_at("m1", 1, 4_500, cap, t0 + Duration::from_secs(5)),
            AdmitDecision::AllowReturning
        );
        let snap = rm.snapshot();
        assert_eq!(snap.sessions_deferred_total, 1);
        assert_eq!(snap.returning_bypasses_total, 1);
    }

    #[test]
    fn expired_sessions_free_capacity_for_new_sessions() {
        let rm = RampMeter::new(true, 0.85, Duration::from_secs(30));
        let t0 = Instant::now();
        assert_eq!(rm.evaluate_at("m1", 1, 9_000, 10_000, t0), AdmitDecision::AllowNew);
        // After TTL, session #1 expires and session #2 is admitted cleanly
        assert_eq!(
            rm.evaluate_at("m1", 2, 5_000, 10_000, t0 + Duration::from_secs(31)),
            AdmitDecision::AllowNew
        );
    }

    #[test]
    fn kv_page_ledger_tracks_evictions_before_use() {
        let rm = RampMeter::new(true, 0.85, Duration::from_secs(60));
        rm.record_turn_completion("m1", 1, 4096, 2048, true);
        rm.record_turn_completion("m1", 2, 4096, 0, true); // returning turn had 0 cached -> evicted before reuse
        rm.record_turn_completion("m1", 3, 1024, 0, false); // new session -> normal cold miss
        let snap = rm.snapshot();
        assert_eq!(snap.prefix_hits_total, 1);
        assert_eq!(snap.prefix_misses_total, 2);
        assert_eq!(snap.evictions_before_use_total, 1);
    }

    #[test]
    fn returning_bypass_metric_only_counts_above_high_water() {
        let rm = RampMeter::new(true, 0.85, Duration::from_secs(60));
        let t0 = Instant::now();
        assert_eq!(rm.evaluate_at("m", 1, 1000, 10_000, t0), AdmitDecision::AllowNew);
        // Below high_water (2000 / 10000 = 0.20 <= 0.85): returning allowed, bypass counter stays 0
        assert_eq!(rm.evaluate_at("m", 1, 2000, 10_000, t0), AdmitDecision::AllowReturning);
        assert_eq!(rm.snapshot().returning_bypasses_total, 0);
        // Above high_water (9000 / 10000 = 0.90 > 0.85): returning bypass increments once
        assert_eq!(rm.evaluate_at("m", 1, 9000, 10_000, t0), AdmitDecision::AllowReturning);
        assert_eq!(rm.snapshot().returning_bypasses_total, 1);
    }

    #[test]
    fn deferral_poll_counts_once_and_register_admitted_tracks_session() {
        let rm = RampMeter::new(true, 0.85, Duration::from_secs(60));
        let t0 = Instant::now();
        assert_eq!(rm.evaluate_at("m", 1, 8000, 10_000, t0), AdmitDecision::AllowNew);
        for attempt in 0..15 {
            let dec = rm.evaluate_at_with_policy("m", 2, 2000, 10_000, t0, attempt == 0);
            assert!(matches!(dec, AdmitDecision::DeferNewSession { .. }));
        }
        assert_eq!(rm.snapshot().sessions_deferred_total, 1);
        rm.register_admitted("m", 2, 2000, t0);
        assert_eq!(rm.snapshot().open_sessions, 2);
        assert_eq!(rm.evaluate_at("m", 2, 2500, 10_000, t0), AdmitDecision::AllowReturning);
    }

    #[test]
    fn session_key_with_salt_avoids_long_system_prompt_collision() {
        let shared_sys: Vec<u32> = (1..=200).collect();
        let mut p1 = shared_sys.clone();
        p1.extend_from_slice(&[9001, 9002]);
        let mut p2 = shared_sys.clone();
        p2.extend_from_slice(&[9003, 9004]);
        let k1 = RampMeter::session_key_with_salt(None, &p1, Some("first user question A"));
        let k2 = RampMeter::session_key_with_salt(None, &p2, Some("first user question B"));
        assert_ne!(k1, k2);
        // Same explicit tag overrides prompt differences across turns
        let e1 = RampMeter::session_key_with_salt(Some("sess-42"), &p1, Some("A"));
        let e2 = RampMeter::session_key_with_salt(Some("sess-42"), &p2, Some("B"));
        assert_eq!(e1, e2);
    }
}
