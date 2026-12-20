use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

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
    pub drain_timeout_secs: u64,
    pub upstream_timeout_secs: u64,
}

impl Default for FeConfig {
    fn default() -> Self {
        Self {
            listen_addr: "127.0.0.1:8080".parse().expect("valid default addr"),
            workers: vec!["http://127.0.0.1:8001".to_string()],
            prefill_workers: Vec::new(),
            pd_threshold_tokens: 8192,
            max_body_bytes: 16 * 1024 * 1024,
            connect_timeout: Duration::from_secs(5),
            api_key: None,
            access_db_path: None,
            session_secret: None,
            worker_secret: None,
            web_dir: None,
            health_probe_interval_secs: 15,
            usage_flush_interval_secs: 5,
            trust_proxy: false,
            drain_timeout_secs: 120,
            upstream_timeout_secs: 120,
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
        if let Ok(v) = std::env::var("ZAKO_FE_DRAIN_TIMEOUT_SECS")
            .or_else(|_| std::env::var("ZAKO_DRAIN_TIMEOUT_SECS"))
        {
            cfg.drain_timeout_secs = v
                .trim()
                .parse()
                .map_err(|e| format!("invalid ZAKO_FE_DRAIN_TIMEOUT_SECS: {e}"))?;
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
                "--help" | "-h" => {
                    return Err(
                        "Usage: zako-fe [--listen HOST:PORT] [--workers URL1,URL2] [--prefill-workers URL1,...] [--pd-threshold-tokens 8192] [--api-key KEY] [--access-db PATH] [--session-secret SEC] [--worker-secret SEC] [--web-dir DIR] [--probe-interval-secs 15] [--usage-flush-interval-secs 5] [--upstream-timeout-secs 120] [--drain-timeout-secs 120] [--trust-proxy]"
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

fn parse_csv_urls(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .collect()
}
