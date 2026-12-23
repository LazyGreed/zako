use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use super::ClusterNode;

pub const DEFAULT_SESSION_IDLE_EVICT_MIN_AGE_SECS: u64 = 5;
pub const DEFAULT_SESSION_TTL_SECS: u64 = 300;
pub const DEFAULT_SESSION_QUEUE_TIMEOUT_MS: u64 = 30_000;
pub const DEFAULT_PREFIX_HIT_RATE_MIN: f64 = 0.30;
pub const DEFAULT_PREFIX_HIT_MIN_SAMPLES: usize = 4;
pub const DEFAULT_PREFIX_HIT_WINDOW_SIZE: usize = 20;
pub const DEFAULT_PREFIX_HIT_WINDOW_TTL_SECS: u64 = 60;
const HIGH_KV_PRESSURE_THRESHOLD: f64 = 0.85;

#[derive(Debug, Clone)]
pub struct SessionConfig {
    pub ttl: Duration,
    /// `0` auto-derives `node.model_max_slots(model).max(1)` for keyed sessions.
    pub max_active_sessions: usize,
    pub queue_timeout: Duration,
    pub hit_rate_threshold: f64,
    pub hit_rate_min_samples: usize,
    pub hit_rate_window_size: usize,
    pub hit_rate_window_ttl: Duration,
    pub idle_evict_min_age: Duration,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            ttl: Duration::from_secs(DEFAULT_SESSION_TTL_SECS),
            max_active_sessions: 0,
            queue_timeout: Duration::from_millis(DEFAULT_SESSION_QUEUE_TIMEOUT_MS),
            hit_rate_threshold: DEFAULT_PREFIX_HIT_RATE_MIN,
            hit_rate_min_samples: DEFAULT_PREFIX_HIT_MIN_SAMPLES,
            hit_rate_window_size: DEFAULT_PREFIX_HIT_WINDOW_SIZE,
            hit_rate_window_ttl: Duration::from_secs(DEFAULT_PREFIX_HIT_WINDOW_TTL_SECS),
            idle_evict_min_age: Duration::from_secs(DEFAULT_SESSION_IDLE_EVICT_MIN_AGE_SECS),
        }
    }
}

impl SessionConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(raw) = std::env::var("ZAKO_FE_SESSION_TTL_SECS") {
            if let Ok(secs) = raw.trim().parse::<u64>() {
                if secs > 0 {
                    cfg.ttl = Duration::from_secs(secs);
                }
            }
        }
        if let Ok(raw) = std::env::var("ZAKO_FE_MAX_ACTIVE_SESSIONS") {
            if let Ok(cap) = raw.trim().parse::<usize>() {
                cfg.max_active_sessions = cap;
            }
        }
        if let Ok(raw) = std::env::var("ZAKO_FE_SESSION_QUEUE_TIMEOUT_MS") {
            if let Ok(ms) = raw.trim().parse::<u64>() {
                cfg.queue_timeout = Duration::from_millis(ms);
            }
        }
        if let Ok(raw) = std::env::var("ZAKO_FE_PREFIX_HIT_RATE_MIN") {
            if let Ok(v) = raw.trim().parse::<f64>() {
                if v.is_finite() && (0.0..=1.0).contains(&v) {
                    cfg.hit_rate_threshold = v;
                }
            }
        }
        if let Ok(raw) = std::env::var("ZAKO_FE_PREFIX_HIT_MIN_SAMPLES") {
            if let Ok(n) = raw.trim().parse::<usize>() {
                if n > 0 {
                    cfg.hit_rate_min_samples = n;
                }
            }
        }
        if let Ok(raw) = std::env::var("ZAKO_FE_SESSION_IDLE_EVICT_MIN_AGE_SECS") {
            if let Ok(secs) = raw.trim().parse::<u64>() {
                cfg.idle_evict_min_age = Duration::from_secs(secs);
            }
        }
        cfg
    }

    pub fn effective_cap(&self, node: &ClusterNode, model: &str) -> usize {
        if self.max_active_sessions > 0 {
            self.max_active_sessions
        } else {
            node.model_max_slots(model).max(1)
        }
    }
}

#[derive(Debug, Clone)]
struct SessionEntry {
    last_seen: Instant,
    in_flight: usize,
    ever_succeeded: bool,
}

#[derive(Debug, Clone, Copy)]
struct PrefixHitSample {
    observed_at: Instant,
    prompt_tokens: u64,
    cached_tokens: u64,
}

#[derive(Debug, Default)]
struct PoolSessionState {
    sessions: HashMap<u64, SessionEntry>,
    hit_samples: VecDeque<PrefixHitSample>,
    overload_paused: bool,
}

impl PoolSessionState {
    fn prune_sessions(&mut self, now: Instant, ttl: Duration) {
        self.sessions.retain(|_, entry| {
            entry.in_flight > 0 || now.saturating_duration_since(entry.last_seen) < ttl
        });
    }

    fn evict_oldest_idle(&mut self, now: Instant, min_age: Duration) -> bool {
        let eligible_oldest = self
            .sessions
            .iter()
            .filter(|(_, entry)| {
                entry.in_flight == 0 && now.saturating_duration_since(entry.last_seen) >= min_age
            })
            .min_by_key(|(_, entry)| entry.last_seen)
            .map(|(hash, _)| *hash);
        let target = eligible_oldest.or_else(|| {
            self.sessions
                .iter()
                .filter(|(_, entry)| entry.in_flight == 0)
                .min_by_key(|(_, entry)| entry.last_seen)
                .map(|(hash, _)| *hash)
        });
        if let Some(hash) = target {
            self.sessions.remove(&hash);
            return true;
        }
        false
    }

    fn prune_samples(&mut self, now: Instant, cfg: &SessionConfig) {
        while let Some(front) = self.hit_samples.front() {
            if now.saturating_duration_since(front.observed_at) >= cfg.hit_rate_window_ttl {
                self.hit_samples.pop_front();
            } else {
                break;
            }
        }
        while self.hit_samples.len() > cfg.hit_rate_window_size.max(1) {
            self.hit_samples.pop_front();
        }
    }

    fn rolling_hit_ratio(&self, cfg: &SessionConfig) -> Option<f64> {
        if self.hit_samples.len() < cfg.hit_rate_min_samples.max(1) {
            return None;
        }
        let mut total_prompt: u64 = 0;
        let mut total_cached: u64 = 0;
        for s in &self.hit_samples {
            total_prompt = total_prompt.saturating_add(s.prompt_tokens);
            total_cached = total_cached.saturating_add(s.cached_tokens.min(s.prompt_tokens));
        }
        if total_prompt == 0 {
            return None;
        }
        Some((total_cached as f64) / (total_prompt as f64))
    }

    fn evaluate_gate(&mut self, now: Instant, kv_pressure: f64, cfg: &SessionConfig) -> bool {
        self.prune_sessions(now, cfg.ttl);
        self.prune_samples(now, cfg);
        let active = self.sessions.len();
        let ratio = self.rolling_hit_ratio(cfg);
        let high_kv = kv_pressure >= HIGH_KV_PRESSURE_THRESHOLD;
        let collapsed = ratio.is_some_and(|r| r < cfg.hit_rate_threshold);
        let was_paused = self.overload_paused;

        if collapsed && (active > 1 || high_kv) {
            self.overload_paused = true;
        } else if self.overload_paused && (!collapsed || (active <= 1 && !high_kv)) {
            self.overload_paused = false;
        }

        was_paused && !self.overload_paused
    }
}

#[derive(Debug, Clone)]
pub struct SessionPoolMetrics {
    pub node: String,
    pub model: String,
    pub active_sessions: usize,
    pub overload_paused: bool,
    pub prefix_hit_ratio: Option<f64>,
}

#[derive(Debug, Default)]
pub(super) struct SessionTracker {
    pub(super) config: SessionConfig,
    pools: HashMap<(String, String), PoolSessionState>,
    pub(super) waiters: usize,
}

impl SessionTracker {
    pub(super) fn from_env() -> Self {
        Self {
            config: SessionConfig::from_env(),
            pools: HashMap::new(),
            waiters: 0,
        }
    }

    pub(super) fn has_waiters(&self) -> bool {
        self.waiters > 0
    }

    pub(super) fn find_warm_node(
        &mut self,
        model_key: &str,
        prefix_hash: u64,
        now: Instant,
    ) -> Option<String> {
        let ttl = self.config.ttl;
        let mut best: Option<(String, Instant)> = None;
        for ((node_name, pool_model), pool) in &mut self.pools {
            if !pool_model.eq_ignore_ascii_case(model_key) {
                continue;
            }
            pool.prune_sessions(now, ttl);
            if let Some(entry) = pool.sessions.get(&prefix_hash) {
                let fresh = entry.in_flight > 0
                    || (entry.ever_succeeded
                        && now.saturating_duration_since(entry.last_seen) < ttl);
                if fresh {
                    match &best {
                        Some((_, prev_seen)) if entry.last_seen <= *prev_seen => {}
                        _ => best = Some((node_name.clone(), entry.last_seen)),
                    }
                }
            }
        }
        best.map(|(name, _)| name)
    }

    pub(super) fn remove_session(&mut self, node_name: &str, model_key: &str, prefix_hash: u64) {
        if let Some(pool) = self
            .pools
            .get_mut(&(node_name.to_owned(), model_key.to_owned()))
        {
            pool.sessions.remove(&prefix_hash);
        }
    }

    pub(super) fn can_admit_new_session(
        &mut self,
        node: &ClusterNode,
        model_key: &str,
        model: &str,
        now: Instant,
    ) -> bool {
        let cfg = self.config.clone();
        let cap = cfg.effective_cap(node, model);
        let key = (node.name.clone(), model_key.to_owned());
        let Some(pool) = self.pools.get_mut(&key) else {
            return cap > 0;
        };
        pool.evaluate_gate(now, node.kv_pressure(), &cfg);
        !pool.overload_paused
            && cap > 0
            && (pool.sessions.len() < cap
                || pool.sessions.values().any(|entry| entry.in_flight == 0))
    }

    /// Registers or refreshes a session on `(node_name, model_key)`.
    /// Returns `true` if this session was already warm (a follow-up turn).
    pub(super) fn acquire_session(
        &mut self,
        node: &ClusterNode,
        model_key: &str,
        model: &str,
        prefix_hash: u64,
        now: Instant,
    ) -> bool {
        let ttl = self.config.ttl;
        let cap = self.config.effective_cap(node, model);
        let pool = self
            .pools
            .entry((node.name.clone(), model_key.to_owned()))
            .or_default();
        pool.prune_sessions(now, ttl);
        if let Some(entry) = pool.sessions.get_mut(&prefix_hash) {
            let was_warm = entry.ever_succeeded;
            entry.in_flight = entry.in_flight.saturating_add(1);
            entry.last_seen = now;
            was_warm
        } else {
            if cap > 0 {
                while pool.sessions.len() >= cap {
                    if !pool.evict_oldest_idle(now, self.config.idle_evict_min_age) {
                        break;
                    }
                }
            }
            pool.sessions.insert(
                prefix_hash,
                SessionEntry {
                    last_seen: now,
                    in_flight: 1,
                    ever_succeeded: false,
                },
            );
            false
        }
    }

    pub(super) fn mark_session_success(
        &mut self,
        node_name: &str,
        model_key: &str,
        prefix_hash: u64,
        now: Instant,
    ) {
        let pool = self
            .pools
            .entry((node_name.to_owned(), model_key.to_owned()))
            .or_default();
        if let Some(entry) = pool.sessions.get_mut(&prefix_hash) {
            entry.ever_succeeded = true;
            entry.last_seen = now;
        } else {
            pool.sessions.insert(
                prefix_hash,
                SessionEntry {
                    last_seen: now,
                    in_flight: 0,
                    ever_succeeded: true,
                },
            );
        }
    }

    /// Releases an in-flight lease for `(node_name, model_key, prefix_hash)`.
    /// Returns `true` if the overload gate released or a failed new session was removed.
    pub(super) fn release_session(
        &mut self,
        node_name: &str,
        model_key: &str,
        prefix_hash: u64,
        kv_pressure: f64,
        now: Instant,
    ) -> bool {
        let cfg = self.config.clone();
        let key = (node_name.to_owned(), model_key.to_owned());
        let Some(pool) = self.pools.get_mut(&key) else {
            return false;
        };
        let mut removed = false;
        if let Some(entry) = pool.sessions.get_mut(&prefix_hash) {
            entry.in_flight = entry.in_flight.saturating_sub(1);
            entry.last_seen = now;
            if entry.in_flight == 0 && !entry.ever_succeeded {
                pool.sessions.remove(&prefix_hash);
                removed = true;
            }
        }
        let released_gate = pool.evaluate_gate(now, kv_pressure, &cfg);
        removed || released_gate
    }

    /// Records a follow-up `(prompt_tokens, cached_tokens)` observation and updates the overload gate.
    /// Returns `true` if the overload gate transitioned from paused to unpaused.
    pub(super) fn record_hit_sample(
        &mut self,
        node_name: &str,
        model_key: &str,
        prompt_tokens: u64,
        cached_tokens: u64,
        kv_pressure: f64,
        now: Instant,
    ) -> bool {
        if prompt_tokens == 0 {
            return false;
        }
        let cfg = self.config.clone();
        let pool = self
            .pools
            .entry((node_name.to_owned(), model_key.to_owned()))
            .or_default();
        pool.hit_samples.push_back(PrefixHitSample {
            observed_at: now,
            prompt_tokens,
            cached_tokens: cached_tokens.min(prompt_tokens),
        });
        pool.evaluate_gate(now, kv_pressure, &cfg)
    }

    pub(super) fn metrics_snapshot(
        &mut self,
        kv_by_node: &HashMap<String, f64>,
        now: Instant,
    ) -> Vec<SessionPoolMetrics> {
        let cfg = self.config.clone();
        let mut out = Vec::new();
        for ((node, model), pool) in &mut self.pools {
            let kv = kv_by_node.get(node).copied().unwrap_or(0.0);
            pool.evaluate_gate(now, kv, &cfg);
            out.push(SessionPoolMetrics {
                node: node.clone(),
                model: model.clone(),
                active_sessions: pool.sessions.len(),
                overload_paused: pool.overload_paused,
                prefix_hit_ratio: pool.rolling_hit_ratio(&cfg),
            });
        }
        out.sort_by(|a, b| a.node.cmp(&b.node).then_with(|| a.model.cmp(&b.model)));
        out
    }

    #[cfg(test)]
    pub(super) fn clear_idle_sessions(&mut self, node_name: &str, model_key: &str, kv_pressure: f64, now: Instant) {
        let cfg = self.config.clone();
        if let Some(pool) = self
            .pools
            .get_mut(&(node_name.to_owned(), model_key.to_owned()))
        {
            pool.sessions.retain(|_, e| e.in_flight > 0);
            pool.evaluate_gate(now, kv_pressure, &cfg);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_warm_node_is_scoped_by_model_key() {
        let mut tracker = SessionTracker::default();
        let now = Instant::now();
        let hash = 0xDEAD_BEEF_u64;

        tracker.mark_session_success("node-a", "qwen4-35b-a3b", hash, now);
        assert_eq!(
            tracker.find_warm_node("qwen4-35b-a3b", hash, now).as_deref(),
            Some("node-a")
        );
        assert_eq!(tracker.find_warm_node("gemma-4-26b-a4b-it", hash, now), None);
        assert_eq!(
            tracker.find_warm_node("QWEN4-35B-A3B", hash, now).as_deref(),
            Some("node-a")
        );
    }
}
