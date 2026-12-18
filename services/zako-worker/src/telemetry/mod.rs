//! Host & GPU telemetry collector (`/proc` + `nvidia-smi`) matching Python `telemetry.py` schema.

use std::path::Path;
use std::process::Stdio;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tokio::process::Command;

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpuResources {
    pub percent: f64,
    pub cores: usize,
    pub load_1m: f64,
    pub load_5m: f64,
    pub load_15m: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryResources {
    pub used_gib: f64,
    pub total_gib: f64,
    pub available_gib: f64,
    pub percent: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiskResources {
    pub path: String,
    pub used_gib: f64,
    pub total_gib: f64,
    pub free_gib: f64,
    pub percent: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuResources {
    pub index: u32,
    pub name: String,
    pub utilization_pct: Option<f64>,
    pub memory_used_mib: Option<f64>,
    pub memory_total_mib: Option<f64>,
    pub memory_pct: Option<f64>,
    pub temperature_c: Option<f64>,
    pub power_w: Option<f64>,
    pub power_limit_w: Option<f64>,
    pub unified_memory: bool,
    pub sample_age_s: f64,
    pub sample_stale: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemResources {
    pub hostname: String,
    pub timestamp: f64,
    pub uptime_s: f64,
    pub cpu: CpuResources,
    pub memory: MemoryResources,
    pub disk: DiskResources,
    pub gpus: Vec<GpuResources>,
}

#[derive(Clone)]
pub struct TelemetryCollector {
    cached: Arc<RwLock<SystemResources>>,
}

impl TelemetryCollector {
    pub fn new() -> Self {
        let initial = collect_proc_snapshot(Vec::new(), default_disk_resources(), 0.0);
        Self {
            cached: Arc::new(RwLock::new(initial)),
        }
    }

    /// Return the most recent cached `SystemResources` snapshot (non-blocking, sub-millisecond).
    pub fn snapshot(&self) -> SystemResources {
        let mut snap = self
            .cached
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| collect_proc_snapshot(Vec::new(), default_disk_resources(), 0.0));
        snap.timestamp = unix_now_f64();
        snap
    }

    /// Perform one synchronous/async refresh immediately and update cache.
    pub async fn refresh_once(&self) {
        let gpus = query_nvidia_smi().await;
        let disk = query_root_disk().await;
        let cpu_pct = read_cpu_percent_quick().await;
        let snap = collect_proc_snapshot(gpus, disk, cpu_pct);
        if let Ok(mut guard) = self.cached.write() {
            *guard = snap;
        }
    }

    /// Spawn a background polling task refreshing `/proc`, `df`, and `nvidia-smi`.
    pub fn spawn_background(&self, interval: Duration) -> tokio::task::JoinHandle<()> {
        let collector = self.clone();
        tokio::spawn(async move {
            let mut prev_cpu = read_proc_stat_totals();
            let mut last_gpu_at: Option<Instant> = None;
            let mut last_gpus: Vec<GpuResources> = Vec::new();
            let mut last_disk: DiskResources = default_disk_resources();
            let mut ticker = tokio::time::interval(interval.max(Duration::from_secs(2)));
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

            loop {
                ticker.tick().await;
                let cur_cpu = read_proc_stat_totals();
                let cpu_pct = compute_cpu_pct(prev_cpu, cur_cpu);
                prev_cpu = cur_cpu;

                let queried = query_nvidia_smi().await;
                if !queried.is_empty() {
                    last_gpus = queried;
                    last_gpu_at = Some(Instant::now());
                } else if let Some(prev) = last_gpu_at {
                    let age = prev.elapsed().as_secs_f64();
                    for g in &mut last_gpus {
                        g.sample_age_s = round2(age);
                        g.sample_stale = age > 15.0;
                    }
                }

                let disk = query_root_disk().await;
                if disk.total_gib > 0.0 {
                    last_disk = disk;
                }

                let snap = collect_proc_snapshot(last_gpus.clone(), last_disk.clone(), cpu_pct);
                if let Ok(mut guard) = collector.cached.write() {
                    *guard = snap;
                }
            }
        })
    }
}

impl Default for TelemetryCollector {
    fn default() -> Self {
        Self::new()
    }
}

/// Read current process RSS in MiB from `/proc/self/status` (`VmRSS:`).
pub fn process_rss_mib() -> f64 {
    let Ok(raw) = std::fs::read_to_string("/proc/self/status") else {
        return 0.0;
    };
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: f64 = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.0);
            return round2(kb / 1024.0);
        }
    }
    0.0
}

fn unix_now_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[inline]
fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[inline]
fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn default_disk_resources() -> DiskResources {
    DiskResources {
        path: "/".to_string(),
        used_gib: 0.0,
        total_gib: 0.0,
        free_gib: 0.0,
        percent: 0.0,
    }
}

fn read_hostname() -> String {
    for p in ["/proc/sys/kernel/hostname", "/etc/hostname"] {
        if let Ok(s) = std::fs::read_to_string(p) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    "unknown".to_string()
}

fn read_uptime_s() -> f64 {
    std::fs::read_to_string("/proc/uptime")
        .ok()
        .and_then(|s| s.split_whitespace().next().and_then(|v| v.parse::<f64>().ok()))
        .map(round1)
        .unwrap_or(0.0)
}

fn read_loadavg() -> (f64, f64, f64) {
    let Ok(raw) = std::fs::read_to_string("/proc/loadavg") else {
        return (0.0, 0.0, 0.0);
    };
    let mut parts = raw.split_whitespace();
    let l1 = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let l5 = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let l15 = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    (round2(l1), round2(l5), round2(l15))
}

fn read_meminfo() -> MemoryResources {
    let Ok(raw) = std::fs::read_to_string("/proc/meminfo") else {
        return MemoryResources {
            used_gib: 0.0,
            total_gib: 0.0,
            available_gib: 0.0,
            percent: 0.0,
        };
    };
    let mut total_kb = 0.0f64;
    let mut avail_kb = 0.0f64;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.0);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.0);
        }
    }
    let used_kb = (total_kb - avail_kb).max(0.0);
    let total_gib = round2(total_kb / (1024.0 * 1024.0));
    let available_gib = round2(avail_kb / (1024.0 * 1024.0));
    let used_gib = round2(used_kb / (1024.0 * 1024.0));
    let percent = if total_kb > 0.0 {
        round1((used_kb / total_kb) * 100.0)
    } else {
        0.0
    };
    MemoryResources {
        used_gib,
        total_gib,
        available_gib,
        percent,
    }
}

fn read_proc_stat_totals() -> Option<(u64, u64)> {
    let raw = std::fs::read_to_string("/proc/stat").ok()?;
    let line = raw.lines().find(|l| l.starts_with("cpu "))?;
    let vals: Vec<u64> = line
        .split_whitespace()
        .skip(1)
        .filter_map(|v| v.parse().ok())
        .collect();
    if vals.len() < 4 {
        return None;
    }
    let idle = vals[3].saturating_add(vals.get(4).copied().unwrap_or(0));
    let total: u64 = vals.iter().sum();
    Some((idle, total))
}

fn compute_cpu_pct(prev: Option<(u64, u64)>, cur: Option<(u64, u64)>) -> f64 {
    let (Some((p_idle, p_tot)), Some((c_idle, c_tot))) = (prev, cur) else {
        return 0.0;
    };
    let d_tot = c_tot.saturating_sub(p_tot);
    let d_idle = c_idle.saturating_sub(p_idle);
    if d_tot == 0 {
        return 0.0;
    }
    let busy = d_tot.saturating_sub(d_idle) as f64;
    round1((busy / (d_tot as f64)) * 100.0)
}

async fn read_cpu_percent_quick() -> f64 {
    let p = read_proc_stat_totals();
    tokio::time::sleep(Duration::from_millis(50)).await;
    let c = read_proc_stat_totals();
    compute_cpu_pct(p, c)
}

fn collect_proc_snapshot(
    gpus: Vec<GpuResources>,
    disk: DiskResources,
    cpu_pct: f64,
) -> SystemResources {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let (load_1m, load_5m, load_15m) = read_loadavg();
    SystemResources {
        hostname: read_hostname(),
        timestamp: unix_now_f64(),
        uptime_s: read_uptime_s(),
        cpu: CpuResources {
            percent: cpu_pct,
            cores,
            load_1m,
            load_5m,
            load_15m,
        },
        memory: read_meminfo(),
        disk,
        gpus,
    }
}

async fn query_root_disk() -> DiskResources {
    let out = tokio::time::timeout(
        Duration::from_secs(2),
        Command::new("df")
            .args(["-B1", "/"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .output(),
    )
    .await;
    let Ok(Ok(output)) = out else {
        return default_disk_resources();
    };
    if !output.status.success() {
        return default_disk_resources();
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let Some(line) = text.lines().nth(1) else {
        return default_disk_resources();
    };
    let cols: Vec<&str> = line.split_whitespace().collect();
    if cols.len() < 5 {
        return default_disk_resources();
    }
    let total: f64 = cols[1].parse().unwrap_or(0.0);
    let used: f64 = cols[2].parse().unwrap_or(0.0);
    let free: f64 = cols[3].parse().unwrap_or(0.0);
    let pct = if total > 0.0 {
        round1((used / total) * 100.0)
    } else {
        0.0
    };
    DiskResources {
        path: "/".to_string(),
        used_gib: round2(used / GIB),
        total_gib: round2(total / GIB),
        free_gib: round2(free / GIB),
        percent: pct,
    }
}

fn find_nvidia_smi() -> &'static str {
    if Path::new("/usr/lib/wsl/lib/nvidia-smi").exists() {
        "/usr/lib/wsl/lib/nvidia-smi"
    } else {
        "nvidia-smi"
    }
}

fn parse_opt_f64(s: &str) -> Option<f64> {
    let t = s.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("[N/A]") || t.eq_ignore_ascii_case("N/A") {
        return None;
    }
    t.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Parse `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` output.
pub fn parse_nvidia_smi_csv(csv: &str) -> Vec<GpuResources> {
    let mut gpus = Vec::new();
    for line in csv.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if cols.len() < 8 {
            continue;
        }
        let index: u32 = cols[0].parse().unwrap_or(gpus.len() as u32);
        let name = cols[1].to_string();
        let utilization_pct = parse_opt_f64(cols[2]);
        let memory_used_mib = parse_opt_f64(cols[3]);
        let memory_total_mib = parse_opt_f64(cols[4]);
        let temperature_c = parse_opt_f64(cols[5]);
        let power_w = parse_opt_f64(cols[6]);
        let power_limit_w = parse_opt_f64(cols[7]);

        let unified_memory = memory_total_mib.is_none() || name.to_ascii_uppercase().contains("GB10");
        let memory_pct = match (memory_used_mib, memory_total_mib) {
            (Some(u), Some(t)) if t > 0.0 => Some(round1((u / t) * 100.0)),
            _ => None,
        };

        gpus.push(GpuResources {
            index,
            name,
            utilization_pct,
            memory_used_mib,
            memory_total_mib,
            memory_pct,
            temperature_c,
            power_w,
            power_limit_w,
            unified_memory,
            sample_age_s: 0.0,
            sample_stale: false,
        });
    }
    gpus
}

async fn query_nvidia_smi() -> Vec<GpuResources> {
    let bin = find_nvidia_smi();
    let out = tokio::time::timeout(
        Duration::from_secs(3),
        Command::new(bin)
            .args([
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .output(),
    )
    .await;
    let Ok(Ok(output)) = out else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    let csv = String::from_utf8_lossy(&output.stdout);
    parse_nvidia_smi_csv(&csv)
}
