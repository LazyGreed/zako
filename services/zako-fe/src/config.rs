use std::net::SocketAddr;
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

        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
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
                "--help" | "-h" => {
                    return Err(
                        "Usage: zako-fe [--listen HOST:PORT] [--workers URL1,URL2] [--prefill-workers URL1,...] [--pd-threshold-tokens 8192] [--api-key KEY]"
                            .to_string(),
                    );
                }
                other => return Err(format!("unknown argument: {other}")),
            }
        }

        if cfg.workers.is_empty() {
            return Err("at least one worker URL must be configured".to_string());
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
