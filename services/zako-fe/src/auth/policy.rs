use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use super::AuthError;

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct KeyPolicy {
    pub allowed_models: Option<Vec<String>>,
    pub rpm_limit: Option<u64>,
    pub tpm_limit: Option<u64>,
    pub max_total_tokens: Option<u64>,
    pub expires_at: Option<f64>,
}

impl KeyPolicy {
    pub fn from_json_str(raw: Option<&str>) -> Result<Self, AuthError> {
        let Some(text) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(Self::default());
        };
        let mut policy: Self = serde_json::from_str(text)
            .map_err(|e| AuthError::InvalidInput(format!("Invalid key policy JSON: {e}")))?;
        policy.validate()?;
        Ok(policy)
    }

    pub fn validate(&mut self) -> Result<(), AuthError> {
        if let Some(models) = &mut self.allowed_models {
            for m in models.iter_mut() {
                let trimmed = m.trim().to_string();
                if trimmed.is_empty() {
                    return Err(AuthError::InvalidInput(
                        "Each entry in allowed_models must be a non-empty string".into(),
                    ));
                }
                *m = trimmed;
            }
        }
        if matches!(self.rpm_limit, Some(0)) {
            return Err(AuthError::InvalidInput(
                "rpm_limit must be a positive integer or None".into(),
            ));
        }
        if matches!(self.tpm_limit, Some(0)) {
            return Err(AuthError::InvalidInput(
                "tpm_limit must be a positive integer or None".into(),
            ));
        }
        if matches!(self.max_total_tokens, Some(0)) {
            return Err(AuthError::InvalidInput(
                "max_total_tokens must be a positive integer or None".into(),
            ));
        }
        if let Some(exp) = self.expires_at {
            if !exp.is_finite() || exp < 0.0 {
                return Err(AuthError::InvalidInput(
                    "expires_at must be a non-negative finite Unix timestamp".into(),
                ));
            }
        }
        Ok(())
    }

    pub fn allows_model(&self, model: &str) -> bool {
        let Some(patterns) = &self.allowed_models else {
            return true;
        };
        patterns
            .iter()
            .any(|p| p == "*" || p == model || glob_match(p, model))
    }

    pub fn is_expired(&self, now: f64) -> bool {
        self.expires_at.is_some_and(|exp| now >= exp)
    }
}

/// Case-sensitive glob matcher compatible with Python `fnmatch.fnmatchcase` (`*`, `?`, `[...]`).
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    glob_match_slice(&p, &t)
}

fn glob_match_slice(p: &[char], t: &[char]) -> bool {
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti: usize = 0;

    while ti < t.len() {
        if pi < p.len() {
            match p[pi] {
                '*' => {
                    star_pi = Some(pi);
                    star_ti = ti;
                    pi += 1;
                    continue;
                }
                '?' => {
                    pi += 1;
                    ti += 1;
                    continue;
                }
                '[' => {
                    if let Some((matched, next_pi)) = match_char_class(&p[pi..], t[ti]) {
                        if matched {
                            pi += next_pi;
                            ti += 1;
                            continue;
                        }
                    } else if p[pi] == t[ti] {
                        pi += 1;
                        ti += 1;
                        continue;
                    }
                }
                c if c == t[ti] => {
                    pi += 1;
                    ti += 1;
                    continue;
                }
                _ => {}
            }
        }
        if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }

    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn match_char_class(p: &[char], ch: char) -> Option<(bool, usize)> {
    // p[0] == '['
    let mut idx = 1;
    if idx >= p.len() {
        return None;
    }
    let negate = p[idx] == '!' || p[idx] == '^';
    if negate {
        idx += 1;
    }
    let start = idx;
    let mut matched = false;
    while idx < p.len() {
        if p[idx] == ']' && idx > start {
            return Some((if negate { !matched } else { matched }, idx + 1));
        }
        if idx + 2 < p.len() && p[idx + 1] == '-' && p[idx + 2] != ']' {
            if ch >= p[idx] && ch <= p[idx + 2] {
                matched = true;
            }
            idx += 3;
        } else {
            if ch == p[idx] {
                matched = true;
            }
            idx += 1;
        }
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyDecision {
    pub allowed: bool,
    pub status_code: u16,
    pub error_code: &'static str,
    pub message: String,
    pub retry_after_s: Option<u64>,
}

impl PolicyDecision {
    pub fn allow() -> Self {
        Self {
            allowed: true,
            status_code: 200,
            error_code: "",
            message: String::new(),
            retry_after_s: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowUsage {
    pub rpm_used: u64,
    pub tpm_used: u64,
}

#[derive(Default)]
struct KeyWindowState {
    rpm: VecDeque<f64>,
    tpm: VecDeque<(f64, u64)>,
    /// Estimated tokens held by requests that have been admitted but not settled.
    inflight: Vec<(u64, u64)>,
    /// Monotonic lower bound of the key's settled total tokens in this process.
    /// Authentication snapshots can lag settlement; the floor never regresses.
    settled_total: u64,
    next_reservation: u64,
}

/// In-flight quota reservation for one admitted request.
///
/// Settlement or release happens at most once: `settle`/`release` consume the
/// value and `Drop` releases anything still unsettled. A reservation is never
/// duplicated across retries; the same handle travels with the request until a
/// terminal outcome.
pub struct QuotaReservation {
    enforcer: Arc<KeyPolicyEnforcer>,
    key_id: String,
    id: u64,
    done: bool,
}

impl std::fmt::Debug for QuotaReservation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QuotaReservation")
            .field("key_id", &self.key_id)
            .field("id", &self.id)
            .field("done", &self.done)
            .finish()
    }
}

impl Drop for QuotaReservation {
    fn drop(&mut self) {
        if !self.done {
            self.enforcer.release(&self.key_id, self.id);
            self.done = true;
        }
    }
}

impl QuotaReservation {
    /// Replace the estimate with the terminal observed usage exactly once.
    pub fn settle(mut self, tokens: u64, now: f64) {
        if tokens > 0 {
            self.enforcer.settle(&self.key_id, self.id, tokens, now);
        } else {
            self.enforcer.release(&self.key_id, self.id);
        }
        self.done = true;
    }

    /// Drop the reservation without recording usage (unknown output).
    pub fn release(mut self) {
        self.enforcer.release(&self.key_id, self.id);
        self.done = true;
    }
}

/// In-process key policy state.
///
/// Reservations and window counters live in this process only. Multiple
/// frontend processes do not share quota state: limits are enforced per
/// process, and committed usage is reconciled only through the usage buffer
/// flush. That is the intended single-process design limit.
pub struct KeyPolicyEnforcer {
    window_seconds: f64,
    state: Mutex<HashMap<String, KeyWindowState>>,
}

impl Default for KeyPolicyEnforcer {
    fn default() -> Self {
        Self::new(60.0)
    }
}

impl KeyPolicyEnforcer {
    pub fn new(window_seconds: f64) -> Self {
        assert!(
            window_seconds.is_finite() && window_seconds > 0.0,
            "window_seconds must be positive"
        );
        Self {
            window_seconds,
            state: Mutex::new(HashMap::new()),
        }
    }

    pub fn check_request(
        &self,
        key_id: &str,
        policy: &KeyPolicy,
        model: Option<&str>,
        estimated_tokens: u64,
        total_tokens_used: u64,
        now: f64,
    ) -> PolicyDecision {
        match self.admit(
            key_id,
            policy,
            model,
            estimated_tokens,
            total_tokens_used,
            now,
        ) {
            Ok(id) => {
                self.release(key_id, id);
                PolicyDecision::allow()
            }
            Err(decision) => decision,
        }
    }

    /// Atomically checks the policy and reserves estimated prompt tokens.
    /// RPM is counted exactly once here, before any upstream retry.
    pub fn reserve(
        self: &Arc<Self>,
        key_id: &str,
        policy: &KeyPolicy,
        model: Option<&str>,
        estimated_tokens: u64,
        total_tokens_used: u64,
        now: f64,
    ) -> Result<QuotaReservation, PolicyDecision> {
        let id = self.admit(
            key_id,
            policy,
            model,
            estimated_tokens,
            total_tokens_used,
            now,
        )?;
        Ok(QuotaReservation {
            enforcer: Arc::clone(self),
            key_id: key_id.to_string(),
            id,
            done: false,
        })
    }

    fn admit(
        &self,
        key_id: &str,
        policy: &KeyPolicy,
        model: Option<&str>,
        estimated_tokens: u64,
        total_tokens_used: u64,
        now: f64,
    ) -> Result<u64, PolicyDecision> {
        if policy.is_expired(now) {
            return Err(PolicyDecision {
                allowed: false,
                status_code: 401,
                error_code: "key_expired",
                message: "API key has expired.".into(),
                retry_after_s: None,
            });
        }

        if let Some(m) = model {
            if !policy.allows_model(m) {
                return Err(PolicyDecision {
                    allowed: false,
                    status_code: 403,
                    error_code: "model_not_allowed",
                    message: format!("Model '{m}' is not allowed for this API key."),
                    retry_after_s: None,
                });
            }
        }

        let mut map = self.state.lock().expect("policy enforcer mutex poisoned");
        let cutoff = now - self.window_seconds;
        let entry = map.entry(key_id.to_string()).or_default();
        prune_entry(entry, cutoff);

        let inflight: u64 = entry.inflight.iter().map(|(_, tokens)| *tokens).sum();
        // Reconcile the (possibly stale) authentication snapshot with locally
        // settled usage. Never add them: the snapshot may already include the
        // same settled tokens once the usage buffer or DB was updated.
        entry.settled_total = entry.settled_total.max(total_tokens_used);
        let pending_total = entry.settled_total.saturating_add(inflight);

        if let Some(max_total) = policy.max_total_tokens {
            if pending_total >= max_total {
                return Err(PolicyDecision {
                    allowed: false,
                    status_code: 429,
                    error_code: "token_budget_exceeded",
                    message: format!(
                        "Cumulative token budget exceeded ({pending_total}/{max_total} tokens)."
                    ),
                    retry_after_s: None,
                });
            }
        }

        if let Some(rpm_limit) = policy.rpm_limit {
            if entry.rpm.len() as u64 >= rpm_limit {
                let oldest = entry.rpm.front().copied().unwrap_or(now);
                let retry_after = ceil_positive_seconds((oldest + self.window_seconds) - now);
                return Err(PolicyDecision {
                    allowed: false,
                    status_code: 429,
                    error_code: "rate_limit_rpm",
                    message: format!(
                        "RPM rate limit exceeded ({}/{rpm_limit} requests/min).",
                        entry.rpm.len()
                    ),
                    retry_after_s: Some(retry_after),
                });
            }
        }

        if let Some(tpm_limit) = policy.tpm_limit {
            let current_tpm: u64 = entry.tpm.iter().map(|(_, tok)| *tok).sum();
            let pending_tpm = current_tpm.saturating_add(inflight);
            let exceeded = (estimated_tokens > 0
                && pending_tpm.saturating_add(estimated_tokens) > tpm_limit)
                || pending_tpm >= tpm_limit;
            if exceeded {
                let retry_after = self.compute_tpm_retry_after(
                    &entry.tpm,
                    current_tpm,
                    estimated_tokens.saturating_add(inflight),
                    tpm_limit,
                    now,
                );
                return Err(PolicyDecision {
                    allowed: false,
                    status_code: 429,
                    error_code: "rate_limit_tpm",
                    message: format!(
                        "TPM rate limit exceeded ({pending_tpm}/{tpm_limit} tokens/min)."
                    ),
                    retry_after_s: Some(retry_after),
                });
            }
        }

        let id = entry.next_reservation;
        entry.next_reservation += 1;
        entry.inflight.push((id, estimated_tokens));
        entry.rpm.push_back(now);
        Ok(id)
    }

    fn release(&self, key_id: &str, id: u64) {
        let mut map = self.state.lock().expect("policy enforcer mutex poisoned");
        if let Some(entry) = map.get_mut(key_id) {
            entry.inflight.retain(|(reservation, _)| *reservation != id);
        }
    }

    fn settle(&self, key_id: &str, id: u64, tokens: u64, now: f64) {
        let mut map = self.state.lock().expect("policy enforcer mutex poisoned");
        let cutoff = now - self.window_seconds;
        let entry = map.entry(key_id.to_string()).or_default();
        prune_entry(entry, cutoff);
        entry.inflight.retain(|(reservation, _)| *reservation != id);
        if tokens > 0 {
            entry.settled_total = entry.settled_total.saturating_add(tokens);
            entry.tpm.push_back((now, tokens));
        }
    }

    pub fn record_tokens(&self, key_id: &str, tokens: u64, now: f64) {
        if tokens == 0 {
            return;
        }
        let mut map = self.state.lock().expect("policy enforcer mutex poisoned");
        let cutoff = now - self.window_seconds;
        let entry = map.entry(key_id.to_string()).or_default();
        prune_entry(entry, cutoff);
        entry.tpm.push_back((now, tokens));
    }

    pub fn get_window_usage(&self, key_id: &str, now: f64) -> WindowUsage {
        let mut map = self.state.lock().expect("policy enforcer mutex poisoned");
        let cutoff = now - self.window_seconds;
        let Some(entry) = map.get_mut(key_id) else {
            return WindowUsage {
                rpm_used: 0,
                tpm_used: 0,
            };
        };
        prune_entry(entry, cutoff);
        let usage = WindowUsage {
            rpm_used: entry.rpm.len() as u64,
            tpm_used: entry.tpm.iter().map(|(_, t)| *t).sum(),
        };
        if entry.rpm.is_empty()
            && entry.tpm.is_empty()
            && entry.inflight.is_empty()
            && entry.settled_total == 0
        {
            map.remove(key_id);
        }
        usage
    }

    pub fn reset(&self, key_id: Option<&str>) {
        let mut map = self.state.lock().expect("policy enforcer mutex poisoned");
        match key_id {
            Some(k) => {
                map.remove(k);
            }
            None => map.clear(),
        }
    }

    fn compute_tpm_retry_after(
        &self,
        tpm_dq: &VecDeque<(f64, u64)>,
        current_tpm: u64,
        estimated_tokens: u64,
        tpm_limit: u64,
        now: f64,
    ) -> u64 {
        let Some(&(last_ts, _)) = tpm_dq.back() else {
            return ceil_positive_seconds(self.window_seconds);
        };
        let mut remaining = current_tpm;
        let mut target_ts = last_ts;
        for &(entry_ts, entry_tokens) in tpm_dq {
            remaining = remaining.saturating_sub(entry_tokens);
            target_ts = entry_ts;
            if estimated_tokens > 0 {
                if remaining.saturating_add(estimated_tokens) <= tpm_limit {
                    break;
                }
            } else if remaining < tpm_limit {
                break;
            }
        }
        ceil_positive_seconds((target_ts + self.window_seconds) - now)
    }
}

fn prune_entry(entry: &mut KeyWindowState, cutoff: f64) {
    while entry.rpm.front().is_some_and(|&ts| ts <= cutoff) {
        entry.rpm.pop_front();
    }
    while entry.tpm.front().is_some_and(|&(ts, _)| ts <= cutoff) {
        entry.tpm.pop_front();
    }
}

fn ceil_positive_seconds(remaining: f64) -> u64 {
    if remaining <= 0.0 {
        return 1;
    }
    remaining.ceil() as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glob_matching_supports_wildcards_and_classes() {
        assert!(glob_match("qwen4-*", "qwen4-35b-a3b"));
        assert!(!glob_match("qwen4-*", "gemma-4-26b-a4b-it"));
        assert!(glob_match("gemma-4-??b-*", "gemma-4-26b-a4b-it"));
        assert!(glob_match("model-[ab]", "model-b"));
        assert!(!glob_match("model-[!ab]", "model-b"));
    }

    #[test]
    fn stale_snapshot_after_settlement_cannot_overspend_total_budget() {
        let enforcer = Arc::new(KeyPolicyEnforcer::new(60.0));
        let policy = KeyPolicy {
            max_total_tokens: Some(100),
            ..Default::default()
        };

        // A authenticates with total 0, reserves, then settles 100 observed tokens.
        let first = enforcer.reserve("k", &policy, None, 10, 0, 1.0).unwrap();
        first.settle(100, 1.1);

        // B authenticated before A settled, so it still carries the stale snapshot 0.
        // Without a settled floor it would be admitted and overspend the budget.
        let d = enforcer.reserve("k", &policy, None, 5, 0, 1.2).unwrap_err();
        assert_eq!(d.error_code, "token_budget_exceeded");
    }

    #[test]
    fn snapshot_reconciles_once_without_double_counting_settlement() {
        let enforcer = Arc::new(KeyPolicyEnforcer::new(60.0));
        let policy = KeyPolicy {
            max_total_tokens: Some(100),
            ..Default::default()
        };

        // Snapshot 60 already includes 20 tokens settled earlier in this process
        // (they reached the usage buffer), so the floor must stay at 80, not 100.
        let first = enforcer.reserve("k", &policy, None, 10, 60, 1.0).unwrap();
        first.settle(20, 1.1);
        let second = enforcer.reserve("k", &policy, None, 10, 80, 1.2).unwrap();
        second.release();
        // Double counting the settlement would leave only 0 headroom and reject this.
        let third = enforcer.reserve("k", &policy, None, 10, 80, 1.3).unwrap();
        third.release();
    }

    #[test]
    fn reservation_settles_once_across_retries_and_releases_on_exhaustion() {
        let enforcer = Arc::new(KeyPolicyEnforcer::new(60.0));
        let policy = KeyPolicy {
            max_total_tokens: Some(100),
            tpm_limit: Some(100),
            ..Default::default()
        };

        // One reservation travels across retries; settlement happens once.
        let held = enforcer.reserve("k", &policy, None, 30, 0, 1.0).unwrap();
        held.settle(25, 1.1);
        assert_eq!(enforcer.get_window_usage("k", 1.1).tpm_used, 25);

        // Exhaustion drops the unsettled reservation: nothing is recorded.
        let exhausted = enforcer.reserve("k", &policy, None, 75, 25, 1.2).unwrap();
        drop(exhausted);
        assert_eq!(enforcer.get_window_usage("k", 1.2).tpm_used, 25);
    }

    #[test]
    fn enforcer_checks_expiry_model_budget_rpm_tpm_and_retry_after() {
        let enforcer = KeyPolicyEnforcer::new(60.0);
        let policy = KeyPolicy {
            allowed_models: Some(vec!["qwen4-*".into()]),
            rpm_limit: Some(2),
            tpm_limit: Some(100),
            max_total_tokens: Some(500),
            expires_at: Some(2_000.0),
        };

        // Expired
        let d = enforcer.check_request("k1", &policy, Some("qwen4-35b-a3b"), 0, 0, 2_000.0);
        assert!(!d.allowed);
        assert_eq!(d.status_code, 401);
        assert_eq!(d.error_code, "key_expired");

        // Model disallowed
        let d = enforcer.check_request("k1", &policy, Some("gemma-4-26b"), 0, 0, 1_000.0);
        assert!(!d.allowed);
        assert_eq!(d.status_code, 403);
        assert_eq!(d.error_code, "model_not_allowed");

        // Budget exceeded
        let d = enforcer.check_request("k1", &policy, Some("qwen4-35b-a3b"), 0, 500, 1_000.0);
        assert!(!d.allowed);
        assert_eq!(d.status_code, 429);
        assert_eq!(d.error_code, "token_budget_exceeded");

        // RPM window (fresh key: the rejected 500-token snapshot above must not
        // leak into this scenario through the monotonic settled floor).
        assert!(enforcer.check_request("krpm", &policy, Some("qwen4-35b-a3b"), 10, 0, 1_000.0).allowed);
        enforcer.record_tokens("krpm", 60, 1_000.0);
        assert!(enforcer.check_request("krpm", &policy, Some("qwen4-35b-a3b"), 10, 60, 1_010.0).allowed);
        let d = enforcer.check_request("krpm", &policy, Some("qwen4-35b-a3b"), 10, 60, 1_020.0);
        assert!(!d.allowed);
        assert_eq!(d.error_code, "rate_limit_rpm");
        assert_eq!(d.retry_after_s, Some(40));

        // TPM window after RPM resets on another key
        enforcer.record_tokens("k2", 80, 1_000.0);
        let d = enforcer.check_request("k2", &policy, Some("qwen4-35b-a3b"), 30, 80, 1_015.0);
        assert!(!d.allowed);
        assert_eq!(d.error_code, "rate_limit_tpm");
        assert_eq!(d.retry_after_s, Some(45));
    }

    #[test]
    fn reservations_are_atomic_and_settle_once() {
        let enforcer = Arc::new(KeyPolicyEnforcer::new(60.0));
        let policy = KeyPolicy {
            tpm_limit: Some(100),
            max_total_tokens: Some(1_000),
            ..Default::default()
        };

        let first = enforcer
            .reserve("k", &policy, None, 60, 0, 1_000.0)
            .unwrap();
        // The in-flight estimate blocks a second request before any usage lands.
        let d = enforcer
            .reserve("k", &policy, None, 50, 0, 1_000.0)
            .unwrap_err();
        assert_eq!(d.error_code, "rate_limit_tpm");

        // Dropping an unsettled reservation releases it.
        drop(first);
        let second = enforcer
            .reserve("k", &policy, None, 50, 0, 1_000.0)
            .unwrap();
        // Settlement replaces the estimate with the observed usage exactly once.
        second.settle(20, 1_001.0);
        assert_eq!(enforcer.get_window_usage("k", 1_001.0).tpm_used, 20);

        // The old estimate is gone: 20 committed + 80 fits, 20 + 81 does not.
        let third = enforcer
            .reserve("k", &policy, None, 80, 0, 1_001.0)
            .unwrap();
        third.release();
        let d = enforcer
            .reserve("k", &policy, None, 81, 0, 1_001.0)
            .unwrap_err();
        assert_eq!(d.error_code, "rate_limit_tpm");
    }

    #[test]
    fn reservations_count_against_total_budget_and_rpm_once() {
        let enforcer = Arc::new(KeyPolicyEnforcer::new(60.0));
        let policy = KeyPolicy {
            rpm_limit: Some(1),
            max_total_tokens: Some(100),
            ..Default::default()
        };

        let held = enforcer
            .reserve("k", &policy, None, 10, 90, 1_000.0)
            .unwrap();
        // 90 committed + 10 in flight exhausts the budget.
        let d = enforcer
            .reserve("k", &policy, None, 1, 90, 1_000.0)
            .unwrap_err();
        assert_eq!(d.error_code, "token_budget_exceeded");
        // RPM was charged once for the admitted request, not per retry attempt.
        held.release();
        let d = enforcer
            .reserve("k", &policy, None, 1, 0, 1_000.0)
            .unwrap_err();
        assert_eq!(d.error_code, "rate_limit_rpm");
    }
}
