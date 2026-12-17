use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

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
}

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
        if policy.is_expired(now) {
            return PolicyDecision {
                allowed: false,
                status_code: 401,
                error_code: "key_expired",
                message: "API key has expired.".into(),
                retry_after_s: None,
            };
        }

        if let Some(m) = model {
            if !policy.allows_model(m) {
                return PolicyDecision {
                    allowed: false,
                    status_code: 403,
                    error_code: "model_not_allowed",
                    message: format!("Model '{m}' is not allowed for this API key."),
                    retry_after_s: None,
                };
            }
        }

        if let Some(max_total) = policy.max_total_tokens {
            if total_tokens_used >= max_total {
                return PolicyDecision {
                    allowed: false,
                    status_code: 429,
                    error_code: "token_budget_exceeded",
                    message: format!(
                        "Cumulative token budget exceeded ({total_tokens_used}/{max_total} tokens)."
                    ),
                    retry_after_s: None,
                };
            }
        }

        let mut map = self.state.lock().expect("policy enforcer mutex poisoned");
        let cutoff = now - self.window_seconds;
        let entry = map.entry(key_id.to_string()).or_default();
        prune_entry(entry, cutoff);

        if let Some(rpm_limit) = policy.rpm_limit {
            if entry.rpm.len() as u64 >= rpm_limit {
                let oldest = entry.rpm.front().copied().unwrap_or(now);
                let retry_after = ceil_positive_seconds((oldest + self.window_seconds) - now);
                return PolicyDecision {
                    allowed: false,
                    status_code: 429,
                    error_code: "rate_limit_rpm",
                    message: format!(
                        "RPM rate limit exceeded ({}/{rpm_limit} requests/min).",
                        entry.rpm.len()
                    ),
                    retry_after_s: Some(retry_after),
                };
            }
        }

        if let Some(tpm_limit) = policy.tpm_limit {
            let current_tpm: u64 = entry.tpm.iter().map(|(_, tok)| *tok).sum();
            let exceeded = (estimated_tokens > 0 && current_tpm.saturating_add(estimated_tokens) > tpm_limit)
                || current_tpm >= tpm_limit;
            if exceeded {
                let retry_after = self.compute_tpm_retry_after(
                    &entry.tpm,
                    current_tpm,
                    estimated_tokens,
                    tpm_limit,
                    now,
                );
                return PolicyDecision {
                    allowed: false,
                    status_code: 429,
                    error_code: "rate_limit_tpm",
                    message: format!(
                        "TPM rate limit exceeded ({current_tpm}/{tpm_limit} tokens/min)."
                    ),
                    retry_after_s: Some(retry_after),
                };
            }
        }

        entry.rpm.push_back(now);
        PolicyDecision::allow()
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
        if entry.rpm.is_empty() && entry.tpm.is_empty() {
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

        // RPM window
        assert!(enforcer.check_request("k1", &policy, Some("qwen4-35b-a3b"), 10, 0, 1_000.0).allowed);
        enforcer.record_tokens("k1", 60, 1_000.0);
        assert!(enforcer.check_request("k1", &policy, Some("qwen4-35b-a3b"), 10, 60, 1_010.0).allowed);
        let d = enforcer.check_request("k1", &policy, Some("qwen4-35b-a3b"), 10, 60, 1_020.0);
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
}
