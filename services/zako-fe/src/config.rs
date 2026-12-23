use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

pub const DEFAULT_MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
pub const MIN_MAX_BODY_BYTES: usize = 1024 * 1024; // 1 MiB
pub const MAX_MAX_BODY_BYTES: usize = 512 * 1024 * 1024; // 512 MiB

pub fn parse_max_body_bytes(raw: &str, source: &str) -> Result<usize, String> {
    let parsed = raw
        .trim()
        .parse::<usize>()
        .map_err(|e| format!("invalid {source}: {e}"))?;
    if parsed < MIN_MAX_BODY_BYTES || parsed > MAX_MAX_BODY_BYTES {
        return Err(format!(
            "invalid {source}: {parsed} out of bounds ({MIN_MAX_BODY_BYTES}..={MAX_MAX_BODY_BYTES})"
        ));
    }
    Ok(parsed)
}

#[derive(Debug, Clone)]
pub struct FeConfig {
    pub listen_addr: SocketAddr,
    pub workers: Vec<String>,
    pub prefill_workers: Vec<String>,
    pub pd_threshold_tokens: usize,
    pub max_body_bytes: usize,
    pub connect_timeout: Duration,
    pub api_key: Option<String>,
    pub access_db_path: Option<PathBuf>,
    pub session_secret: Option<String>,
    pub worker_secret: Option<String>,
    pub web_dir: Option<PathBuf>,
    pub health_probe_interval_secs: u64,
    pub usage_flush_interval_secs: u64,
    pub trust_proxy: bool,
    pub trusted_proxies: Vec<String>,
    pub drain_timeout_secs: u64,
    pub upstream_timeout_secs: u64,
    pub sse_keepalive_secs: u64,
    pub session_ttl_secs: u64,
    pub max_active_sessions: usize,
    pub session_queue_timeout_ms: u64,
    pub prefix_hit_rate_min: f64,
    pub mem_dir: Option<PathBuf>,
    pub mem_default_budget_bytes: usize,
}

impl Default for FeConfig {
    fn default() -> Self {
        Self {
            listen_addr: "127.0.0.1:8080".parse().expect("valid default addr"),
            workers: vec!["http://127.0.0.1:8001".to_string()],
            prefill_workers: Vec::new(),
            pd_threshold_tokens: 8192,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            connect_timeout: Duration::from_secs(5),
            api_key: None,
            access_db_path: None,
            session_secret: None,
            worker_secret: None,
            web_dir: None,
            health_probe_interval_secs: 15,
            usage_flush_interval_secs: 5,
            trust_proxy: false,
            trusted_proxies: Vec::new(),
            drain_timeout_secs: 120,
            upstream_timeout_secs: 120,
            sse_keepalive_secs: 15,
            session_ttl_secs: crate::cluster::session::DEFAULT_SESSION_TTL_SECS,
            max_active_sessions: 0,
            session_queue_timeout_ms: crate::cluster::session::DEFAULT_SESSION_QUEUE_TIMEOUT_MS,
            prefix_hit_rate_min: crate::cluster::session::DEFAULT_PREFIX_HIT_RATE_MIN,
            mem_dir: None,
            mem_default_budget_bytes: 131_072,
        }
    }
}

impl FeConfig {
    pub fn from_env_and_args() -> Result<Self, String> {
        let mut cfg = Self::default();

        if let Ok(v) = std::env::var("ZAKO_FE_LISTEN") {
            cfg.listen_addr = v.parse().map_err(|e| format!("invalid ZAKO_FE_LISTEN: {e}"))?;
        }
        if let Ok(v) = std::env::var("ZAKO_FE_WORKERS") {
            cfg.workers = parse_csv_urls(&v);
        }
        if let Ok(v) = std::env::var("ZAKO_FE_PREFILL_WORKERS") {
            cfg.prefill_workers = parse_csv_urls(&v);
        }
        if let Ok(v) = std::env::var("ZAKO_FE_UPSTREAM_TIMEOUT_SECS") {
            let parsed = v
                .trim()
                .parse::<u64>()
                .map_err(|e| format!("invalid ZAKO_FE_UPSTREAM_TIMEOUT_SECS: {e}"))?;
            if parsed == 0 {
                return Err("invalid ZAKO_FE_UPSTREAM_TIMEOUT_SECS: must be > 0".to_string());
            }
            cfg.upstream_timeout_secs = parsed;
        }
        if let Ok(v) = std::env::var("ZAKO_FE_SSE_KEEPALIVE_SECS") {
            cfg.sse_keepalive_secs = v
                .trim()
                .parse::<u64>()
                .map_err(|e| format!("invalid ZAKO_FE_SSE_KEEPALIVE_SECS: {e}"))?;
        }
        if let Ok(v) = std::env::var("ZAKO_FE_USAGE_FLUSH_INTERVAL_SECS") {
            let parsed = v
                .trim()
                .parse::<u64>()
                .map_err(|e| format!("invalid ZAKO_FE_USAGE_FLUSH_INTERVAL_SECS: {e}"))?;
            if parsed == 0 {
                return Err("invalid ZAKO_FE_USAGE_FLUSH_INTERVAL_SECS: must be > 0".to_string());
            }
            cfg.usage_flush_interval_secs = parsed;
        }
        if let Ok(v) = std::env::var("ZAKO_FE_PD_THRESHOLD_TOKENS") {
            cfg.pd_threshold_tokens = v
                .parse()
                .map_err(|e| format!("invalid ZAKO_FE_PD_THRESHOLD_TOKENS: {e}"))?;
        }
        if let Ok(v) = std::env::var("ZAKO_FE_MAX_BODY_BYTES") {
            cfg.max_body_bytes = parse_max_body_bytes(&v, "ZAKO_FE_MAX_BODY_BYTES")?;
        }
        if let Ok(v) = std::env::var("ZAKO_FE_API_KEY") {
            if !v.trim().is_empty() {
                cfg.api_key = Some(v.trim().to_string());
            }
        }
        if let Ok(v) = std::env::var("ZAKO_ACCESS_DB") {
            if !v.trim().is_empty() {
                cfg.access_db_path = Some(PathBuf::from(v.trim()));
            }
        }
        if let Ok(v) = std::env::var("ZAKO_SESSION_SECRET") {
            if !v.trim().is_empty() {
                cfg.session_secret = Some(v.trim().to_string());
            }
        }
        if let Ok(v) = std::env::var("ZAKO_WORKER_SECRET") {
            if !v.trim().is_empty() {
                cfg.worker_secret = Some(v.trim().to_string());
            }
        }
        if let Ok(v) = std::env::var("ZAKO_WEB_DIR") {
            if !v.trim().is_empty() {
                cfg.web_dir = Some(PathBuf::from(v.trim()));
            }
        }
        if let Ok(v) = std::env::var("ZAKO_MEM_DIR") {
            if !v.trim().is_empty() {
                cfg.mem_dir = Some(PathBuf::from(v.trim()));
            }
        }
        if let Ok(v) = std::env::var("ZAKO_MEM_BUDGET_BYTES") {
            cfg.mem_default_budget_bytes = v
                .trim()
                .parse()
                .map_err(|e| format!("invalid ZAKO_MEM_BUDGET_BYTES: {e}"))?;
        }
        if let Ok(v) = std::env::var("ZAKO_PROBE_INTERVAL_SECS") {
            cfg.health_probe_interval_secs = v
                .parse()
                .map_err(|e| format!("invalid ZAKO_PROBE_INTERVAL_SECS: {e}"))?;
        }
        if let Ok(v) = std::env::var("ZAKO_FE_TRUST_PROXY")
            .or_else(|_| std::env::var("ZAKO_TRUST_PROXY"))
        {
            let norm = v.trim().to_ascii_lowercase();
            cfg.trust_proxy = matches!(norm.as_str(), "1" | "true" | "yes" | "on");
        }
        if let Ok(v) = std::env::var("ZAKO_FE_TRUSTED_PROXIES")
            .or_else(|_| std::env::var("ZAKO_TRUSTED_PROXIES"))
        {
            cfg.trusted_proxies = v
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
        }
        if let Ok(v) = std::env::var("ZAKO_FE_DRAIN_TIMEOUT_SECS")
            .or_else(|_| std::env::var("ZAKO_DRAIN_TIMEOUT_SECS"))
        {
            cfg.drain_timeout_secs = v
                .trim()
                .parse()
                .map_err(|e| format!("invalid ZAKO_FE_DRAIN_TIMEOUT_SECS: {e}"))?;
        }
        if let Ok(v) = std::env::var("ZAKO_FE_SESSION_TTL_SECS") {
            let parsed = v
                .trim()
                .parse::<u64>()
                .map_err(|e| format!("invalid ZAKO_FE_SESSION_TTL_SECS: {e}"))?;
            if parsed == 0 {
                return Err("invalid ZAKO_FE_SESSION_TTL_SECS: must be > 0".to_string());
            }
            cfg.session_ttl_secs = parsed;
        }
        if let Ok(v) = std::env::var("ZAKO_FE_MAX_ACTIVE_SESSIONS") {
            cfg.max_active_sessions = v
                .trim()
                .parse()
                .map_err(|e| format!("invalid ZAKO_FE_MAX_ACTIVE_SESSIONS: {e}"))?;
        }
        if let Ok(v) = std::env::var("ZAKO_FE_SESSION_QUEUE_TIMEOUT_MS") {
            cfg.session_queue_timeout_ms = v
                .trim()
                .parse()
                .map_err(|e| format!("invalid ZAKO_FE_SESSION_QUEUE_TIMEOUT_MS: {e}"))?;
        }
        if let Ok(v) = std::env::var("ZAKO_FE_PREFIX_HIT_RATE_MIN") {
            let parsed = v
                .trim()
                .parse::<f64>()
                .map_err(|e| format!("invalid ZAKO_FE_PREFIX_HIT_RATE_MIN: {e}"))?;
            if !parsed.is_finite() || !(0.0..=1.0).contains(&parsed) {
                return Err(
                    "invalid ZAKO_FE_PREFIX_HIT_RATE_MIN: must be between 0.0 and 1.0".to_string(),
                );
            }
            cfg.prefix_hit_rate_min = parsed;
        }

        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--trust-proxy" => {
                    cfg.trust_proxy = true;
                }
                "--drain-timeout-secs" | "--drain-timeout" => {
                    let val = args.next().ok_or("--drain-timeout-secs requires a value")?;
                    cfg.drain_timeout_secs = val
                        .parse()
                        .map_err(|e| format!("invalid --drain-timeout-secs: {e}"))?;
                }
                "--listen" => {
                    let val = args.next().ok_or("--listen requires a value")?;
                    cfg.listen_addr = val.parse().map_err(|e| format!("invalid --listen: {e}"))?;
                }
                "--workers" => {
                    let val = args.next().ok_or("--workers requires a value")?;
                    cfg.workers = parse_csv_urls(&val);
                }
                "--prefill-workers" => {
                    let val = args.next().ok_or("--prefill-workers requires a value")?;
                    cfg.prefill_workers = parse_csv_urls(&val);
                }
                "--pd-threshold-tokens" => {
                    let val = args.next().ok_or("--pd-threshold-tokens requires a value")?;
                    cfg.pd_threshold_tokens = val
                        .parse()
                        .map_err(|e| format!("invalid --pd-threshold-tokens: {e}"))?;
                }
                "--max-body-bytes" => {
                    let val = args.next().ok_or("--max-body-bytes requires a value")?;
                    cfg.max_body_bytes = parse_max_body_bytes(&val, "--max-body-bytes")?;
                }
                "--api-key" => {
                    let val = args.next().ok_or("--api-key requires a value")?;
                    cfg.api_key = Some(val);
                }
                "--access-db" => {
                    let val = args.next().ok_or("--access-db requires a value")?;
                    cfg.access_db_path = Some(PathBuf::from(val));
                }
                "--session-secret" => {
                    let val = args.next().ok_or("--session-secret requires a value")?;
                    cfg.session_secret = Some(val);
                }
                "--worker-secret" => {
                    let val = args.next().ok_or("--worker-secret requires a value")?;
                    cfg.worker_secret = Some(val);
                }
                "--web-dir" => {
                    let val = args.next().ok_or("--web-dir requires a value")?;
                    cfg.web_dir = Some(PathBuf::from(val));
                }
                "--probe-interval-secs" => {
                    let val = args.next().ok_or("--probe-interval-secs requires a value")?;
                    cfg.health_probe_interval_secs = val
                        .parse()
                        .map_err(|e| format!("invalid --probe-interval-secs: {e}"))?;
                }
                "--usage-flush-interval-secs" => {
                    let val = args
                        .next()
                        .ok_or("--usage-flush-interval-secs requires a value")?;
                    let parsed = val
                        .parse::<u64>()
                        .map_err(|e| format!("invalid --usage-flush-interval-secs: {e}"))?;
                    if parsed == 0 {
                        return Err("invalid --usage-flush-interval-secs: must be > 0".to_string());
                    }
                    cfg.usage_flush_interval_secs = parsed;
                }
                "--upstream-timeout-secs" => {
                    let val = args.next().ok_or("--upstream-timeout-secs requires a value")?;
                    let parsed = val
                        .parse::<u64>()
                        .map_err(|e| format!("invalid --upstream-timeout-secs: {e}"))?;
                    if parsed == 0 {
                        return Err("invalid --upstream-timeout-secs: must be > 0".to_string());
                    }
                    cfg.upstream_timeout_secs = parsed;
                }
                "--session-ttl-secs" => {
                    let val = args.next().ok_or("--session-ttl-secs requires a value")?;
                    let parsed = val
                        .parse::<u64>()
                        .map_err(|e| format!("invalid --session-ttl-secs: {e}"))?;
                    if parsed == 0 {
                        return Err("invalid --session-ttl-secs: must be > 0".to_string());
                    }
                    cfg.session_ttl_secs = parsed;
                }
                "--max-active-sessions" => {
                    let val = args.next().ok_or("--max-active-sessions requires a value")?;
                    cfg.max_active_sessions = val
                        .parse()
                        .map_err(|e| format!("invalid --max-active-sessions: {e}"))?;
                }
                "--session-queue-timeout-ms" => {
                    let val = args
                        .next()
                        .ok_or("--session-queue-timeout-ms requires a value")?;
                    cfg.session_queue_timeout_ms = val
                        .parse()
                        .map_err(|e| format!("invalid --session-queue-timeout-ms: {e}"))?;
                }
                "--prefix-hit-rate-min" => {
                    let val = args.next().ok_or("--prefix-hit-rate-min requires a value")?;
                    let parsed = val
                        .parse::<f64>()
                        .map_err(|e| format!("invalid --prefix-hit-rate-min: {e}"))?;
                    if !parsed.is_finite() || !(0.0..=1.0).contains(&parsed) {
                        return Err(
                            "invalid --prefix-hit-rate-min: must be between 0.0 and 1.0".to_string(),
                        );
                    }
                    cfg.prefix_hit_rate_min = parsed;
                }
                "--mem-dir" => {
                    let val = args.next().ok_or("--mem-dir requires a value")?;
                    if !val.trim().is_empty() {
                        cfg.mem_dir = Some(PathBuf::from(val.trim()));
                    }
                }
                "--mem-budget-bytes" => {
                    let val = args.next().ok_or("--mem-budget-bytes requires a value")?;
                    cfg.mem_default_budget_bytes = val
                        .parse()
                        .map_err(|e| format!("invalid --mem-budget-bytes: {e}"))?;
                }
                "--help" | "-h" => {
                    return Err(
                        "Usage: zako-fe [--listen HOST:PORT] [--workers URL1,URL2] [--prefill-workers URL1,...] [--pd-threshold-tokens 8192] [--max-body-bytes 67108864] [--api-key KEY] [--access-db PATH] [--session-secret SEC] [--worker-secret SEC] [--web-dir DIR] [--probe-interval-secs 15] [--usage-flush-interval-secs 5] [--upstream-timeout-secs 120] [--drain-timeout-secs 120] [--trust-proxy]"
                            .to_string(),
                    );
                }
                other => return Err(format!("unknown argument: {other}")),
            }
        }

        if cfg.workers.is_empty() && cfg.access_db_path.is_none() {
            return Err("at least one worker URL or --access-db must be configured".to_string());
        }
        Ok(cfg)
    }
}

impl FeConfig {
    pub fn peer_is_trusted_proxy(&self, peer_ip: Option<std::net::IpAddr>) -> bool {
        if !self.trust_proxy {
            return false;
        }
        let Some(ip) = peer_ip else {
            return self.trusted_proxies.is_empty();
        };
        if self.trusted_proxies.is_empty() {
            return ip.is_loopback();
        }
        self.trusted_proxies
            .iter()
            .any(|entry| ip_matches_cidr(ip, entry))
    }
}

fn ip_matches_cidr(ip: std::net::IpAddr, entry: &str) -> bool {
    if let Ok(exact) = entry.parse::<std::net::IpAddr>() {
        return ip == exact;
    }
    let Some((net_str, prefix_str)) = entry.split_once('/') else {
        return false;
    };
    let (Ok(net), Ok(prefix)) = (
        net_str.parse::<std::net::IpAddr>(),
        prefix_str.parse::<u8>(),
    ) else {
        return false;
    };
    match (ip, net) {
        (std::net::IpAddr::V4(a), std::net::IpAddr::V4(b)) if prefix <= 32 => {
            let mask = if prefix == 0 { 0 } else { u32::MAX << (32 - prefix) };
            (u32::from(a) & mask) == (u32::from(b) & mask)
        }
        (std::net::IpAddr::V6(a), std::net::IpAddr::V6(b)) if prefix <= 128 => {
            let mask = if prefix == 0 { 0 } else { u128::MAX << (128 - prefix) };
            (u128::from(a) & mask) == (u128::from(b) & mask)
        }
        _ => false,
    }
}

fn parse_csv_urls(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_max_body_bytes_is_64_mib() {
        assert_eq!(FeConfig::default().max_body_bytes, 64 * 1024 * 1024);
    }

    #[test]
    fn parse_max_body_bytes_enforces_bounds() {
        assert_eq!(
            parse_max_body_bytes("67108864", "ZAKO_FE_MAX_BODY_BYTES").unwrap(),
            64 * 1024 * 1024
        );
        assert_eq!(
            parse_max_body_bytes(" 1048576 ", "--max-body-bytes").unwrap(),
            MIN_MAX_BODY_BYTES
        );
        assert_eq!(
            parse_max_body_bytes("536870912", "--max-body-bytes").unwrap(),
            MAX_MAX_BODY_BYTES
        );
        assert!(parse_max_body_bytes("0", "ZAKO_FE_MAX_BODY_BYTES").is_err());
        assert!(parse_max_body_bytes("65536", "ZAKO_FE_MAX_BODY_BYTES").is_err());
        assert!(parse_max_body_bytes("1073741824", "ZAKO_FE_MAX_BODY_BYTES").is_err());
        assert!(parse_max_body_bytes("not-a-number", "--max-body-bytes").is_err());
    }
}
