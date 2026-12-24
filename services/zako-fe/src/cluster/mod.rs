use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use http_body_util::{BodyExt, Full, Limited};
use hyper::Request;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::storage::schema::{NodePolicyRecord, RoutingGroupRecord, WarmScheduleRecord};

mod serial;
pub mod session;
pub(crate) use serial::{DispatchError, NodeLease};
pub use session::{SessionConfig, SessionPoolMetrics};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterNode {
    pub name: String,
    pub base_url: String,
    // Only startup configuration and authenticated worker heartbeats establish trust.
    #[serde(skip)]
    registered_url: String,
    // Cloned snapshots share a generation until the next observation or endpoint change.
    #[serde(skip)]
    observation: Arc<()>,
    pub role: String,
    pub tier: String,
    pub weight: f64,
    pub hold: bool,
    pub draining: bool,
    pub healthy: bool,
    pub ready: bool,
    pub free_slots: usize,
    pub max_slots: usize,
    pub active_requests: usize,
    #[serde(skip)]
    gateway_active: usize,
    pub max_ctx: Option<i64>,
    pub max_concurrent: Option<i64>,
    pub max_memory_gib: Option<f64>,
    pub models: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub model_metadata: BTreeMap<String, Value>,
    pub last_heartbeat: Option<f64>,
    pub last_probe_at: Option<f64>,
    pub last_error: Option<String>,
    pub consecutive_failures: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub circuit_open_until: Option<f64>,
    pub system_resources: Option<Value>,
}

impl ClusterNode {
    pub fn from_url(name: String, base_url: String, role: &str) -> Self {
        Self {
            name,
            base_url: base_url.trim_end_matches('/').to_string(),
            registered_url: base_url.trim_end_matches('/').to_string(),
            observation: Arc::new(()),
            role: role.to_string(),
            tier: "auto".to_string(),
            weight: 1.0,
            hold: false,
            draining: false,
            healthy: true,
            ready: true,
            free_slots: 1,
            max_slots: 1,
            active_requests: 0,
            gateway_active: 0,
            max_ctx: None,
            max_concurrent: None,
            max_memory_gib: None,
            models: Vec::new(),
            model_metadata: BTreeMap::new(),
            last_heartbeat: None,
            last_probe_at: None,
            last_error: None,
            consecutive_failures: 0,
            circuit_open_until: None,
            system_resources: None,
        }
    }

    pub fn is_circuit_open(&self, now_secs: f64) -> bool {
        self.circuit_open_until.is_some_and(|until| now_secs < until)
    }

    fn acquire(&mut self) {
        self.gateway_active += 1;
        self.active_requests = self.active_requests.saturating_add(1);
    }

    fn release(&mut self) {
        self.gateway_active = self.gateway_active.saturating_sub(1);
        self.active_requests = self.active_requests.saturating_sub(1).max(self.gateway_active);
    }

    pub(super) fn release_model_slot(&mut self, model_key: &str) {
        let Some(canonical) = self
            .model_metadata
            .keys()
            .find(|k| k.eq_ignore_ascii_case(model_key))
            .cloned()
        else {
            return;
        };
        let max_slots = self.model_max_slots(&canonical);
        let Some(meta) = self
            .model_metadata
            .get_mut(&canonical)
            .and_then(Value::as_object_mut)
        else {
            return;
        };
        if let Some(active) = meta.get("active_requests").and_then(Value::as_u64) {
            meta.insert(
                "active_requests".into(),
                Value::from(active.saturating_sub(1)),
            );
        }
        if let Some(avail) = meta.get("available_slots").and_then(Value::as_u64) {
            let next = (avail as usize).saturating_add(1).min(max_slots);
            meta.insert("available_slots".into(), Value::from(next as u64));
        }
    }

    pub(super) fn allows_dispatch(&self, leases: usize) -> bool {
        // A heartbeat can lag a gateway lease, or already include it.
        let active = self.active_requests.max(self.gateway_active).max(leases);
        !self.hold
            && !self.draining
            && self.max_concurrent.is_none_or(|cap| cap <= 0 || active < cap as usize)
    }

    pub fn is_routable(&self) -> bool {
        self.routable_with_leases(0)
    }

    fn routable_with_leases(&self, leases: usize) -> bool {
        self.healthy && self.ready && self.allows_dispatch(leases)
    }

    pub fn supports_model(&self, model: &str) -> bool {
        if model.is_empty() || self.models.is_empty() {
            return true;
        }
        self.models.iter().any(|m| m == model)
    }

    pub fn load_score(&self) -> f64 {
        let w = self.weight.max(0.01);
        (self.active_requests as f64) / w
    }

    pub(super) fn canonical_model_id<'a>(&'a self, requested: &'a str) -> Option<&'a str> {
        let requested = requested.trim();
        if requested.is_empty() {
            return None;
        }
        if self.model_metadata.contains_key(requested) {
            return Some(requested);
        }
        self.models
            .iter()
            .find(|id| self.advertises(id, requested))
            .map(String::as_str)
            .or_else(|| {
                self.model_metadata
                    .keys()
                    .find(|id| self.advertises(id, requested))
                    .map(String::as_str)
            })
            .or(Some(requested))
    }

    pub(super) fn normalized_model_key(&self, requested: &str) -> Option<String> {
        self.canonical_model_id(requested)
            .map(str::to_ascii_lowercase)
    }

    pub fn model_supports_vision(&self, model: &str) -> bool {
        self.canonical_model_id(model)
            .and_then(|id| self.model_metadata.get(id))
            .and_then(|meta| meta.get("supports_vision"))
            .and_then(Value::as_bool)
            .unwrap_or(false)
    }

    pub fn model_supports_audio(&self, model: &str) -> bool {
        self.canonical_model_id(model)
            .and_then(|id| self.model_metadata.get(id))
            .and_then(|meta| meta.get("supports_audio"))
            .and_then(Value::as_bool)
            .unwrap_or(false)
    }

    pub fn model_max_seq(&self, model: &str) -> Option<u64> {
        self.canonical_model_id(model)
            .and_then(|id| self.model_metadata.get(id))
            .and_then(|meta| {
                meta.get("context_window")
                    .or_else(|| meta.get("max_seq"))
                    .and_then(Value::as_u64)
                    .filter(|&v| v > 0)
            })
    }

    pub fn model_max_slots(&self, model: &str) -> usize {
        let model_slots = self
            .canonical_model_id(model)
            .and_then(|id| self.model_metadata.get(id))
            .and_then(|meta| {
                meta.get("execution_slots")
                    .or_else(|| meta.get("max_slots"))
                    .or_else(|| meta.get("max_concurrent"))
                    .and_then(Value::as_u64)
                    .filter(|&v| v > 0)
                    .map(|v| v as usize)
            });
        match model_slots {
            Some(slots) => self
                .max_concurrent
                .filter(|&c| c > 0)
                .map_or(slots, |c| slots.min(c as usize)),
            None => self.effective_concurrency(),
        }
    }

    fn model_reported_in_flight(&self, model: &str, model_max_slots: usize) -> usize {
        let Some(meta) = self
            .canonical_model_id(model)
            .and_then(|id| self.model_metadata.get(id))
        else {
            return 0;
        };
        let from_active = meta
            .get("active_requests")
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        let from_avail = meta
            .get("available_slots")
            .and_then(Value::as_u64)
            .map(|avail| model_max_slots.saturating_sub(avail as usize));
        match (from_active, from_avail) {
            (Some(a), Some(b)) => a.max(b),
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => 0,
        }
    }

    fn model_in_flight(&self, model: &str, gw_model_in_flight: usize, total_leases: usize) -> usize {
        let Some(canonical) = self.canonical_model_id(model) else {
            return self
                .active_requests
                .max(self.gateway_active)
                .max(total_leases);
        };
        let max_slots = self.model_max_slots(canonical);
        if self.model_metadata.contains_key(canonical) {
            gw_model_in_flight.max(self.model_reported_in_flight(canonical, max_slots))
        } else {
            gw_model_in_flight
                .max(self.active_requests)
                .max(self.gateway_active)
                .max(total_leases)
        }
    }

    pub(super) fn model_free_slots(&self, model: &str, gw_model_in_flight: usize, total_leases: usize) -> usize {
        let max_slots = self.model_max_slots(model);
        let in_flight = self.model_in_flight(model, gw_model_in_flight, total_leases);
        max_slots.saturating_sub(in_flight)
    }

    /// Estimate normalized VRAM / KV-cache pressure in `[0.0, 1.0]` from telemetry.
    pub fn kv_pressure(&self) -> f64 {
        let Some(sr) = self.system_resources.as_ref() else {
            return 0.0;
        };
        if let Some(gpus) = sr.get("gpus").and_then(Value::as_array) {
            let max_pct = gpus
                .iter()
                .filter_map(|g| g.get("memory_pct").and_then(Value::as_f64))
                .fold(0.0_f64, f64::max);
            if max_pct > 0.0 {
                return (max_pct / 100.0).clamp(0.0, 1.0);
            }
        }
        0.0
    }

    pub(super) fn is_model_loaded(&self, model: &str) -> Option<bool> {
        let meta = self.model_metadata.get(model).or_else(|| {
            self.model_metadata
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(model))
                .map(|(_, v)| v)
        })?;
        if let Some(loaded) = meta.get("engine_loaded").and_then(Value::as_bool) {
            return Some(loaded);
        }
        meta.get("engine_state")
            .and_then(Value::as_str)
            .map(|st| matches!(st, "ready" | "loaded" | "warm"))
    }

    pub(super) fn model_load_score(&self, model: &str, gw_model_in_flight: usize, total_leases: usize) -> f64 {
        let max_slots = self.model_max_slots(model).max(1) as f64;
        let in_flight = self.model_in_flight(model, gw_model_in_flight, total_leases) as f64;
        let w = self.weight.max(0.01);
        let slot_util = in_flight / (max_slots * w);
        // Convex queue pressure: linear at low C (C=1-2), ramps steeply above 50% util (C=4-8).
        let load_cost = slot_util + 0.50 * (slot_util - 0.5).max(0.0).powi(2);
        let kv = self.kv_pressure();
        // Shed traffic gently as KV/VRAM climbs; add steeper penalty above 85% pressure.
        let kv_penalty = 0.25 * kv + if kv >= 0.85 { 0.50 } else { 0.0 };
        // Prefer already-warm workers over unloaded/cold workers when both are eligible.
        let cold_penalty = if self.is_model_loaded(model) == Some(false) {
            10.0
        } else {
            0.0
        };
        load_cost + kv_penalty + cold_penalty
    }

    pub fn status_str(&self) -> &'static str {
        if self.draining {
            "draining"
        } else if self.hold {
            "degraded"
        } else if self.healthy {
            "healthy"
        } else {
            "unhealthy"
        }
    }

    pub fn effective_concurrency(&self) -> usize {
        self.max_concurrent
            .filter(|&c| c > 0)
            .map(|c| c as usize)
            .unwrap_or_else(|| self.max_slots.max(1))
    }

    pub fn worker_origin(&self) -> Option<&str> {
        if self.registered_url != self.base_url {
            return None;
        }
        let uri = self.base_url.parse::<hyper::Uri>().ok()?;
        if uri.scheme_str() != Some("http") || uri.authority()?.as_str().contains('@')
            || uri.query().is_some() || uri.path() != "/"
        {
            return None;
        }
        Some(&self.base_url)
    }

    fn set_url(&mut self, url: &str) {
        let url = url.trim_end_matches('/');
        if self.base_url != url {
            self.observation = Arc::new(());
            self.models.clear();
            self.model_metadata.clear();
            self.active_requests = 0;
            self.gateway_active = 0;
            self.base_url = url.to_owned();
        }
    }

    fn update_models(&mut self, payload: &Value) {
        // Thin observations cannot vouch for a previously healthy pair.
        for meta in self
            .model_metadata
            .values_mut()
            .filter_map(Value::as_object_mut)
        {
            meta.remove("dispatch_concurrency");
        }
        self.replace_models(
            payload.get("models").and_then(Value::as_array).map(Vec::as_slice),
            payload.get("model_metadata").and_then(Value::as_array).map(Vec::as_slice),
        );
    }

    fn replace_models(&mut self, models: Option<&[Value]>, metadata: Option<&[Value]>) {
        if models.is_none() && metadata.is_none() {
            return;
        }
        self.model_metadata.clear();
        if let Some(models) = models {
            self.models = models.iter().filter_map(|item| {
                item.as_str().or_else(|| item.get("id")?.as_str())
                    .filter(|id| !id.is_empty()).map(str::to_owned)
            }).collect();
        }
        let current: HashSet<_> = self.models.iter().map(String::as_str).collect();
        for item in models.into_iter().chain(metadata).flatten() {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                if current.contains(id) {
                    self.model_metadata.insert(id.to_owned(), item.clone());
                }
            }
        }
    }

    fn admin_model_detail(&self, id: &str) -> Value {
        let mut detail = serde_json::json!({"id": id});
        let Some(meta) = self.model_metadata.get(id) else {
            return detail;
        };
        if let Some(state) = meta.get("engine_state").or_else(|| meta.get("state"))
            .and_then(Value::as_str).map(str::to_ascii_lowercase)
        {
            if matches!(state.as_str(), "ready" | "loaded" | "warm" | "unloaded" | "cold"
                | "loading" | "parked" | "evicting" | "unloading" | "failed" | "error") {
                detail["engine_state"] = Value::String(state);
            }
        }
        if let Some(kv) = meta.get("kv_mode").or_else(|| meta.get("kv")).and_then(Value::as_str) {
            if matches!(kv, "bf16" | "fp16" | "fp8" | "int8" | "int4" | "fp4" | "nvfp4"
                | "e2m1" | "turbo4" | "turbo3") {
                detail["kv_mode"] = Value::String(kv.to_owned());
            }
        }
        for key in ["engine_loaded", "pin", "resident", "lazy_load", "supports_vision", "supports_audio"] {
            if meta[key].is_boolean() {
                detail[key] = meta[key].clone();
            }
        }
        for key in ["execution_slots", "available_slots", "active_requests", "load_count", "unload_count"] {
            if meta[key].is_u64() {
                detail[key] = meta[key].clone();
            }
        }
        detail
    }

    pub fn to_admin_json(&self) -> Value {
        let exec_slots = self.max_slots.max(1);
        serde_json::json!({
            "name": self.name,
            "url": self.base_url,
            "base_url": self.base_url,
            "role": self.role,
            "tier": self.tier,
            "status": self.status_str(),
            "enabled": true,
            "weight": self.weight,
            "effective_weight": self.weight,
            "hold": self.hold,
            "operator_hold": self.hold,
            "draining": self.draining,
            "healthy": self.healthy,
            "ready": self.ready,
            "free_slots": self.free_slots,
            "max_slots": self.max_slots,
            "execution_slots": exec_slots,
            "effective_concurrency": self.effective_concurrency(),
            "active_requests": self.active_requests,
            "max_ctx": self.max_ctx,
            "max_concurrent": self.max_concurrent,
            "max_memory_gib": self.max_memory_gib,
            "models": self.models,
            "model_details": self.models.iter().map(|id| self.admin_model_detail(id)).collect::<Vec<_>>(),
            "last_heartbeat": self.last_heartbeat,
            "last_heartbeat_at": self.last_heartbeat,
            "last_probe_at": self.last_probe_at,
            "last_error": self.last_error.as_ref().map(|_| "Worker probe failed"),
            "consecutive_failures": self.consecutive_failures,
            "system_resources": self.system_resources,
        })
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct RoutingGroupState {
    pub name: String,
    pub members: Vec<String>,
    pub strategy: String,
    pub description: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct WarmScheduleDecision {
    pub node_name: String,
    pub model_id: String,
    pub enabled: bool,
    pub is_warm: bool,
    pub cold_idle_timeout_sec: i64,
    pub unload_on_cold: bool,
    pub local_day: String,
    pub local_hhmm: String,
}

pub const MAX_PREFIX_BLOCKS_PER_NODE: usize = 16_384;

#[derive(Debug, Default)]
struct NodePrefixBlocks {
    order: std::collections::VecDeque<(String, u64)>,
    set: HashSet<(String, u64)>,
}

impl NodePrefixBlocks {
    fn apply_delta(&mut self, model: &str, clear: bool, inserted: &[u64], evicted: &[u64], cap: usize) {
        if clear {
            if model.is_empty() {
                self.order.clear();
                self.set.clear();
            } else {
                self.set.retain(|(m, _)| m != model);
                self.order.retain(|(m, _)| m != model);
            }
        }
        for &h in evicted {
            let key = (model.to_owned(), h);
            self.set.remove(&key);
        }
        for &h in inserted {
            let key = (model.to_owned(), h);
            if self.set.insert(key.clone()) {
                self.order.push_back(key);
                while self.set.len() > cap {
                    let Some(old) = self.order.pop_front() else {
                        break;
                    };
                    self.set.remove(&old);
                }
            }
        }
        if self.order.len() > cap.saturating_mul(2).max(64) {
            self.order.retain(|k| self.set.contains(k));
        }
    }

    fn len(&self) -> usize {
        self.set.len()
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ClusterStatus {
    pub node_count: usize,
    pub healthy_count: usize,
    pub routable_count: usize,
    pub total_active_requests: usize,
    pub total_free_slots: usize,
    pub total_prefix_blocks: usize,
    pub models: Vec<String>,
    pub routing_groups: Vec<RoutingGroupState>,
    pub nodes: Vec<ClusterNode>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WarmReconcileRecord {
    pub last_action: String,
    pub last_action_at: f64,
    pub last_error: Option<String>,
}

#[derive(Debug, Default)]
struct ClusterInner {
    nodes: BTreeMap<String, ClusterNode>,
    policies: HashMap<String, NodePolicyRecord>,
    serial: serial::Dispatcher,
    sessions: session::SessionTracker,
    routing_groups: BTreeMap<String, RoutingGroupState>,
    warm_reconcile: HashMap<(String, String), WarmReconcileRecord>,
    warm_suppressed: HashSet<(String, String)>,
    prefix_blocks: BTreeMap<String, NodePrefixBlocks>,
    ewma_ttft_ms: HashMap<(String, String), f64>,
}

impl ClusterInner {
    fn accept_observation(&mut self, target: &ClusterNode) -> Option<&mut ClusterNode> {
        let node = self.nodes.get_mut(&target.name)?;
        if node.base_url != target.base_url || !Arc::ptr_eq(&node.observation, &target.observation) {
            return None;
        }
        node.observation = Arc::new(());
        Some(node)
    }
}

#[derive(Debug, Clone)]
pub struct ClusterState {
    inner: Arc<RwLock<ClusterInner>>,
    rr_cursor: Arc<AtomicUsize>,
    serial_models: Arc<HashSet<String>>,
    serial_wait: Duration,
    changed: Arc<tokio::sync::Notify>,
}

impl ClusterState {
    pub fn new(decode_urls: &[String], prefill_urls: &[String]) -> Self {
        let mut nodes = BTreeMap::new();
        for (i, u) in decode_urls.iter().enumerate() {
            let name = format!("worker-{i}");
            nodes.insert(name.clone(), ClusterNode::from_url(name, u.clone(), "decode"));
        }
        for (i, u) in prefill_urls.iter().enumerate() {
            let name = format!("prefill-{i}");
            nodes.insert(name.clone(), ClusterNode::from_url(name, u.clone(), "prefill"));
        }
        Self {
            inner: Arc::new(RwLock::new(ClusterInner {
                nodes,
                policies: HashMap::new(),
                serial: serial::Dispatcher::with_shadow(serial::parse_shadow(
                    &std::env::var("ZAKO_SERIAL_SHADOW_ESTIMATES").unwrap_or_default(),
                )),
                sessions: session::SessionTracker::from_env(),
                routing_groups: BTreeMap::new(),
                warm_reconcile: HashMap::new(),
                warm_suppressed: HashSet::new(),
                prefix_blocks: BTreeMap::new(),
                ewma_ttft_ms: HashMap::new(),
            })),
            rr_cursor: Arc::new(AtomicUsize::new(0)),
            serial_models: Arc::new(serial::parse_models(
                &std::env::var("ZAKO_SERIAL_MODELS").unwrap_or_default(),
            )),
            serial_wait: serial::parse_wait(
                &std::env::var("ZAKO_SERIAL_WAIT_SECS").unwrap_or_default(),
            ),
            changed: Arc::new(tokio::sync::Notify::new()),
        }
    }

    pub fn set_session_config(&self, config: SessionConfig) {
        if let Ok(mut inner) = self.update() {
            inner.sessions.config = config;
        }
    }

    /// Update per-(node, model) EWMA TTFT (ms) for Handoff-inspired latency-cost routing.
    /// Ignores cold loads and >10s outliers so a single model load never poisons warm routing.
    pub fn record_node_ttft(&self, node_name: &str, model: &str, ttft_ms: f64) {
        if !ttft_ms.is_finite() || ttft_ms <= 0.0 || ttft_ms > 10_000.0 {
            return;
        }
        let Ok(mut inner) = self.inner.write() else {
            return;
        };
        if let Some(node) = inner.nodes.get(node_name) {
            if node.is_model_loaded(model) == Some(false) {
                return;
            }
        }
        let model_key = inner
            .nodes
            .get(node_name)
            .and_then(|n| n.normalized_model_key(model))
            .unwrap_or_else(|| model.to_string());
        let key = (node_name.to_string(), model_key);
        let entry = inner.ewma_ttft_ms.entry(key).or_insert(ttft_ms);
        *entry = 0.25 * ttft_ms + 0.75 * *entry;
    }

    pub fn record_prefix_cache_usage(
        &self,
        node_name: &str,
        model: &str,
        prompt_tokens: u64,
        cached_tokens: u64,
    ) {
        if prompt_tokens == 0 {
            return;
        }
        let Ok(mut inner) = self.inner.write() else {
            return;
        };
        let (model_key, kv_pressure) = inner
            .nodes
            .get(node_name)
            .map(|n| {
                (
                    n.normalized_model_key(model)
                        .unwrap_or_else(|| model.trim().to_ascii_lowercase()),
                    n.kv_pressure(),
                )
            })
            .unwrap_or_else(|| (model.trim().to_ascii_lowercase(), 0.0));
        let unpaused = inner.sessions.record_hit_sample(
            node_name,
            &model_key,
            prompt_tokens,
            cached_tokens,
            kv_pressure,
            std::time::Instant::now(),
        );
        if unpaused && inner.sessions.has_waiters() {
            self.changed.notify_waiters();
        }
    }

    pub fn session_metrics_snapshot(&self) -> Vec<SessionPoolMetrics> {
        let Ok(mut inner) = self.inner.write() else {
            return Vec::new();
        };
        let kv_by_node: HashMap<String, f64> = inner
            .nodes
            .iter()
            .map(|(name, node)| (name.clone(), node.kv_pressure()))
            .collect();
        inner
            .sessions
            .metrics_snapshot(&kv_by_node, std::time::Instant::now())
    }

    pub fn apply_node_policies(&self, policies: &[NodePolicyRecord]) {
        let Ok(mut inner) = self.update() else {
            return;
        };
        inner.policies.clear();
        for pol in policies {
            inner.policies.insert(pol.node_name.clone(), pol.clone());
            let entry = inner.nodes.entry(pol.node_name.clone()).or_insert_with(|| {
                ClusterNode::from_url(
                    pol.node_name.clone(),
                    String::new(),
                    "decode",
                )
            });
            apply_policy_to_node(entry, pol);
        }
    }

    pub fn upsert_policy(&self, pol: &NodePolicyRecord) {
        let Ok(mut inner) = self.update() else {
            return;
        };
        inner.policies.insert(pol.node_name.clone(), pol.clone());
        if let Some(node) = inner.nodes.get_mut(&pol.node_name) {
            apply_policy_to_node(node, pol);
        } else if let Some(url) = &pol.url {
            if !url.is_empty() {
                let mut node = ClusterNode::from_url(pol.node_name.clone(), String::new(), "decode");
                apply_policy_to_node(&mut node, pol);
                inner.nodes.insert(pol.node_name.clone(), node);
            }
        }
    }

    pub fn remove_policy(&self, node_name: &str) {
        let Ok(mut inner) = self.update() else {
            return;
        };
        inner.policies.remove(node_name);
        if let Some(node) = inner.nodes.get_mut(node_name) {
            node.hold = false;
            node.draining = false;
            node.weight = 1.0;
            node.max_concurrent = None;
            node.max_memory_gib = None;
            node.max_ctx = None;
        }
    }

    pub fn apply_routing_groups(&self, groups: &[RoutingGroupRecord]) {
        let Ok(mut inner) = self.update() else {
            return;
        };
        inner.routing_groups.clear();
        for g in groups {
            let members: Vec<String> = serde_json::from_str(&g.members_json).unwrap_or_default();
            inner.routing_groups.insert(
                g.name.clone(),
                RoutingGroupState {
                    name: g.name.clone(),
                    members,
                    strategy: g.strategy.clone(),
                    description: g.description.clone(),
                },
            );
        }
    }

    pub fn apply_heartbeat(&self, node_name: &str, payload: &Value, now_secs: f64) -> ClusterNode {
        let Ok(mut inner) = self.update() else {
            return ClusterNode::from_url(node_name.to_string(), String::new(), "decode");
        };
        if let Some(node) = inner.nodes.get(node_name) {
            if node.last_heartbeat.is_some_and(|last| last > now_secs) {
                return node.clone();
            }
        }
        let url_from_payload = payload
            .get("url")
            .or_else(|| payload.get("base_url"))
            .or_else(|| payload.get("advertise_url"))
            .and_then(Value::as_str)
            .map(|s| s.trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty());

        // Deduplicate bootstrap synthetic entries (`worker-*` / `prefill-*`) when a real node registers with the same URL.
        if let Some(ref u) = url_from_payload {
            let dup_keys: Vec<String> = inner
                .nodes
                .iter()
                .filter(|(k, v)| {
                    k.as_str() != node_name
                        && v.base_url == *u
                        && (k.starts_with("worker-") || k.starts_with("prefill-"))
                })
                .map(|(k, _)| k.clone())
                .collect();
            for k in dup_keys {
                inner.nodes.remove(&k);
            }
        }

        let ClusterInner { nodes, serial, policies, .. } = &mut *inner;
        let node = nodes.entry(node_name.to_string()).or_insert_with(|| {
            ClusterNode::from_url(
                node_name.to_string(),
                url_from_payload.clone().unwrap_or_default(),
                payload
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("decode"),
            )
        });

        node.observation = Arc::new(());
        if let Some(u) = url_from_payload {
            node.set_url(&u);
            node.registered_url = u;
        }
        // Reconcile observations and leases against the final routing endpoint.
        if let Some(policy) = policies.get(node_name) {
            apply_policy_to_node(node, policy);
        }
        if let Some(r) = payload.get("role").and_then(Value::as_str) {
            node.role = r.to_string();
        }
        if let Some(ready) = payload.get("ready").and_then(Value::as_bool) {
            node.ready = ready;
            node.healthy = ready;
        } else {
            node.healthy = true;
            node.ready = true;
        }
        if let Some(slots) = payload.get("free_slots").and_then(Value::as_u64) {
            node.free_slots = slots as usize;
        }
        // Execution capacity wins over the legacy max_slots/max_concurrent aliases so a
        // one-slot report with two dispatch connections is not inflated to two slots.
        if let Some(ms) = payload
            .get("execution_slots")
            .or_else(|| payload.get("max_slots"))
            .or_else(|| payload.get("max_concurrent"))
            .and_then(Value::as_u64)
        {
            if ms > 0 {
                node.max_slots = ms as usize;
            }
        }
        if let Some(active) = payload.get("active_requests").and_then(Value::as_u64) {
            node.active_requests = active as usize;
        }
        node.gateway_active = node.gateway_active.max(serial.count(&node.base_url));
        if !self.serial_models.is_empty() {
            node.active_requests = node.active_requests.max(node.gateway_active);
        }
        node.update_models(payload);
        if let Some(res) = payload.get("system_resources") {
            node.system_resources = Some(res.clone());
        }
        node.last_heartbeat = Some(now_secs);
        node.last_error = None;
        node.consecutive_failures = 0;
        node.circuit_open_until = None;

        node.clone()
    }

    pub fn update_node_fields(&self, node_name: &str, patch: &Value) -> Option<ClusterNode> {
        let mut inner = self.update().ok()?;
        let ClusterInner { nodes, policies, .. } = &mut *inner;
        let node = nodes.get_mut(node_name)?;
        if let Some(u) = patch.get("url").or_else(|| patch.get("base_url")).and_then(Value::as_str) {
            node.set_url(u);
        }
        if let Some(h) = patch.get("hold").and_then(Value::as_bool) {
            node.hold = h;
        }
        if let Some(d) = patch.get("draining").and_then(Value::as_bool) {
            node.draining = d;
            // Heartbeats reapply explicit drain settings from the in-memory policy.
            if let Some(value) = policies.get_mut(node_name).and_then(|p| p.draining.as_mut()) {
                *value = i64::from(d);
            }
        }
        if let Some(w) = patch.get("weight").and_then(Value::as_f64) {
            node.weight = w;
        }
        if let Some(t) = patch.get("tier").and_then(Value::as_str) {
            node.tier = t.to_string();
        }
        if let Some(mc) = patch.get("max_concurrent").and_then(Value::as_i64) {
            node.max_concurrent = Some(mc);
        }
        if let Some(ctx) = patch.get("max_ctx").and_then(Value::as_i64) {
            node.max_ctx = Some(ctx);
        }
        if let Some(mem) = patch.get("max_memory_gib").and_then(Value::as_f64) {
            node.max_memory_gib = Some(mem);
        }
        if let Some(r) = patch.get("role").and_then(Value::as_str) {
            node.role = r.to_string();
        }
        Some(node.clone())
    }

    pub fn delete_node(&self, node_name: &str) -> bool {
        let Ok(mut inner) = self.update() else {
            return false;
        };
        inner.nodes.remove(node_name).is_some()
    }

    pub fn get_node(&self, node_name: &str) -> Option<ClusterNode> {
        self.inner.read().ok()?.nodes.get(node_name).cloned()
    }

    pub fn list_nodes(&self) -> Vec<ClusterNode> {
        self.inner
            .read()
            .map(|inner| inner.nodes.values().cloned().collect())
            .unwrap_or_default()
    }

    pub fn list_routing_groups(&self) -> Vec<RoutingGroupState> {
        self.inner
            .read()
            .map(|inner| inner.routing_groups.values().cloned().collect())
            .unwrap_or_default()
    }

    pub fn known_models(&self) -> Vec<String> {
        let Ok(inner) = self.inner.read() else {
            return Vec::new();
        };
        let mut set = HashSet::new();
        for node in inner.nodes.values() {
            for m in &node.models {
                set.insert(m.clone());
            }
        }
        let mut out: Vec<String> = set.into_iter().collect();
        out.sort();
        out
    }

    pub fn status(&self) -> ClusterStatus {
        let nodes = self.list_nodes();
        let routing_groups = self.list_routing_groups();
        let models = self.known_models();
        let healthy_count = nodes.iter().filter(|n| n.healthy).count();
        let routable_count = nodes.iter().filter(|n| n.is_routable()).count();
        let total_active_requests = nodes.iter().map(|n| n.active_requests).sum();
        let total_free_slots = nodes.iter().map(|n| n.free_slots).sum();
        let total_prefix_blocks = self.prefix_block_counts().values().sum();
        ClusterStatus {
            node_count: nodes.len(),
            healthy_count,
            routable_count,
            total_active_requests,
            total_free_slots,
            total_prefix_blocks,
            models,
            routing_groups,
            nodes,
        }
    }

    pub fn apply_kv_delta(
        &self,
        node_name: &str,
        model_id: &str,
        clear: bool,
        inserted: &[u64],
        evicted: &[u64],
    ) -> usize {
        let mut inner = self.inner.write().unwrap();
        let entry = inner.prefix_blocks.entry(node_name.to_owned()).or_default();
        entry.apply_delta(model_id, clear, inserted, evicted, MAX_PREFIX_BLOCKS_PER_NODE);
        entry.len()
    }

    pub fn prefix_block_counts(&self) -> BTreeMap<String, usize> {
        let inner = self.inner.read().unwrap();
        inner
            .prefix_blocks
            .iter()
            .map(|(k, v)| (k.clone(), v.len()))
            .collect()
    }

    fn record_probe_ok(&self, target: &ClusterNode, body: Option<&Value>, now_secs: f64) -> Option<ClusterNode> {
        let mut inner = self.update().ok()?;
        let node = inner.accept_observation(target)?;
        node.healthy = true;
        node.consecutive_failures = 0;
        node.last_probe_at = Some(now_secs);
        node.last_error = None;
        if let Some(val) = body {
            if let Some(r) = val.get("ready").and_then(Value::as_bool) {
                node.ready = r;
            } else {
                node.ready = true;
            }
            if let Some(fs) = val.get("free_slots").and_then(Value::as_u64) {
                node.free_slots = fs as usize;
            }
            if let Some(ms) = val
                .get("execution_slots")
                .or_else(|| val.get("max_slots"))
                .or_else(|| val.get("max_concurrent"))
                .and_then(Value::as_u64)
            {
                if ms > 0 {
                    node.max_slots = ms as usize;
                }
            }
            if !self.serial_models.is_empty() {
                if let Some(active) = val.get("active_requests").and_then(Value::as_u64) {
                    node.active_requests = (active as usize).max(node.gateway_active);
                }
            }
        }
        node.update_models(body.unwrap_or(&Value::Null));
        Some(node.clone())
    }

    /// Record rich model objects fetched from `GET <worker>/v1/models`.
    pub fn record_models_probe(&self, target: &ClusterNode, data: &[Value]) {
        let Ok(mut inner) = self.update() else { return };
        let Some(node) = inner.accept_observation(target) else { return };
        node.replace_models(Some(data), None);
    }

    pub fn refresh_control_models(&self, target: &ClusterNode, models: &[Value]) {
        let Ok(mut inner) = self.update() else { return };
        let Some(node) = inner.accept_observation(target) else { return };
        node.replace_models(None, Some(models));
    }

    pub fn invalidate_model_state(&self, target: &ClusterNode) {
        let Ok(mut inner) = self.update() else { return };
        let Some(node) = inner.accept_observation(target) else { return };
        for meta in node.model_metadata.values_mut().filter_map(Value::as_object_mut) {
            for key in ["engine_state", "state", "engine_loaded", "active_requests", "available_slots", "dispatch_concurrency"] {
                meta.remove(key);
            }
        }
    }

    /// Aggregate and reconcile per-model capability metadata across cluster nodes.
    pub fn aggregated_models(&self) -> BTreeMap<String, Value> {
        let Ok(inner) = self.inner.read() else {
            return BTreeMap::new();
        };
        let mut per_model: BTreeMap<String, Vec<(Value, &ClusterNode)>> = BTreeMap::new();
        let active_nodes: Vec<&ClusterNode> = inner
            .nodes
            .values()
            .filter(|n| n.healthy && !n.draining && !n.hold)
            .collect();
        let source_nodes: Vec<&ClusterNode> = if !active_nodes.is_empty() {
            active_nodes
        } else {
            inner.nodes.values().collect()
        };

        for node in source_nodes {
            let mut seen = HashSet::new();
            for (mid, meta) in &node.model_metadata {
                if mid.is_empty() || mid == "*" {
                    continue;
                }
                if !node.models.is_empty() && !node.models.iter().any(|m| m == mid) {
                    continue;
                }
                seen.insert(mid.clone());
                per_model
                    .entry(mid.clone())
                    .or_default()
                    .push((meta.clone(), node));
            }
            for mid in &node.models {
                if mid.is_empty() || mid == "*" || seen.contains(mid) {
                    continue;
                }
                per_model.entry(mid.clone()).or_default().push((
                    serde_json::json!({
                        "id": mid,
                        "metadata_source": "node_advertisement",
                    }),
                    node,
                ));
            }
        }

        let mut merged = BTreeMap::new();
        for (mid, entries) in per_model {
            let worker_count = entries.len();
            // Pick richest entry: prefer highest context_window, then worker metadata, then max_output_tokens.
            let best_idx = entries
                .iter()
                .enumerate()
                .max_by_key(|(_, (v, _))| {
                    let ctx = v
                        .get("context_window")
                        .or_else(|| v.get("max_seq"))
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    let has_eff = u64::from(v.get("reasoning_efforts").is_some());
                    let has_def = u64::from(v.get("default_reasoning_effort").is_some());
                    let out = v
                        .get("max_output_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    (ctx, has_eff, has_def, out)
                })
                .map(|(i, _)| i)
                .unwrap_or(0);

            let mut obj = entries[best_idx]
                .0
                .as_object()
                .cloned()
                .unwrap_or_default();

            // Merge capability flags and slots across all workers serving this model.
            let mut supports_vision = false;
            let mut supports_audio = false;
            let mut supports_thinking = false;
            let mut saw_thinking_flag = false;
            let mut total_slots: u64 = 0;
            let mut avail_slots: u64 = 0;
            let mut any_loaded = false;

            for (v, node) in &entries {
                if v.get("supports_vision").and_then(Value::as_bool) == Some(true) {
                    supports_vision = true;
                }
                if v.get("supports_audio").and_then(Value::as_bool) == Some(true) {
                    supports_audio = true;
                }
                if let Some(st) = v.get("supports_thinking").and_then(Value::as_bool) {
                    saw_thinking_flag = true;
                    if st {
                        supports_thinking = true;
                    }
                }
                if v.get("engine_loaded").and_then(Value::as_bool) == Some(true) {
                    any_loaded = true;
                }
                let slots = v
                    .get("execution_slots")
                    .or_else(|| v.get("max_concurrent"))
                    .or_else(|| v.get("max_slots"))
                    .and_then(Value::as_u64)
                    .unwrap_or(node.effective_concurrency() as u64);
                let avail = v
                    .get("available_slots")
                    .and_then(Value::as_u64)
                    .unwrap_or_else(|| slots.saturating_sub(node.active_requests as u64));
                total_slots = total_slots.saturating_add(slots);
                avail_slots = avail_slots.saturating_add(avail);

                // Backfill missing fields from secondary workers if primary lacked them.
                for key in [
                    "default_reasoning_effort",
                    "reasoning_efforts",
                    "family",
                    "track",
                    "weight_format",
                    "kv_mode",
                    "aliases",
                ] {
                    if !obj.contains_key(key) {
                        if let Some(val) = v.get(key) {
                            obj.insert(key.to_string(), val.clone());
                        }
                    }
                }
            }

            if !saw_thinking_flag {
                supports_thinking = true;
            }

            obj.insert("id".into(), Value::String(mid.clone()));
            obj.insert("object".into(), Value::String("model".into()));
            obj.entry("owned_by".to_string())
                .or_insert_with(|| Value::String("zako".into()));
            obj.insert("supports_vision".into(), Value::Bool(supports_vision));
            obj.insert("supports_audio".into(), Value::Bool(supports_audio));
            obj.insert("supports_thinking".into(), Value::Bool(supports_thinking));
            obj.insert("worker_count".into(), serde_json::json!(worker_count));
            obj.insert("routing_eligible".into(), Value::Bool(true));
            if total_slots > 0 {
                obj.insert("execution_slots".into(), serde_json::json!(total_slots));
                obj.insert("max_concurrent".into(), serde_json::json!(total_slots));
                obj.insert(
                    "available_slots".into(),
                    serde_json::json!(avail_slots.min(total_slots)),
                );
            }
            if any_loaded {
                obj.insert("engine_loaded".into(), Value::Bool(true));
                obj.insert("engine_state".into(), Value::String("ready".into()));
            }
            merged.insert(mid, Value::Object(obj));
        }
        merged
    }

    /// Records a background health-probe failure for `target` (guarded by observation
    /// generation). Marks the node unhealthy after 2 consecutive probe failures.
    pub fn record_probe_err(&self, target: &ClusterNode, err: String, now_secs: f64) {
        let Ok(mut inner) = self.update() else { return };
        let Some(node) = inner.accept_observation(target) else { return };
        node.consecutive_failures += 1;
        node.last_probe_at = Some(now_secs);
        node.last_error = Some(err);
        if node.consecutive_failures >= 2 {
            node.healthy = false;
        }
    }

    /// Records a request-path upstream error (header timeout, 5xx, or transport error)
    /// for `node_name`. After 3 consecutive failures, trips the circuit breaker open
    /// for 30s without marking background probe health down.
    pub fn record_upstream_error(&self, node_name: &str, err: String, now_secs: f64) {
        const CIRCUIT_FAILURE_THRESHOLD: usize = 3;
        const CIRCUIT_COOLDOWN_SECS: f64 = 30.0;
        let Ok(mut inner) = self.update() else { return };
        let Some(node) = inner.nodes.get_mut(node_name) else { return };
        node.consecutive_failures = node.consecutive_failures.saturating_add(1);
        node.last_error = Some(err);
        if node.consecutive_failures >= CIRCUIT_FAILURE_THRESHOLD {
            node.circuit_open_until = Some(now_secs + CIRCUIT_COOLDOWN_SECS);
        }
    }

    /// Resets a node's upstream failure streak and closes its circuit breaker on a 2xx response.
    pub fn record_upstream_success(&self, node_name: &str) {
        let Ok(mut inner) = self.update() else { return };
        let Some(node) = inner.nodes.get_mut(node_name) else { return };
        if node.consecutive_failures > 0 || node.circuit_open_until.is_some() {
            node.consecutive_failures = 0;
            node.circuit_open_until = None;
            node.last_error = None;
        }
    }

    pub fn inc_active(&self, node_name: &str) {
        if let Ok(mut inner) = self.update() {
            if let Some(n) = inner.nodes.get_mut(node_name) {
                if self.serial_models.is_empty() {
                    n.active_requests = n.active_requests.saturating_add(1);
                } else {
                    n.acquire();
                }
            }
        }
    }

    pub fn dec_active(&self, node_name: &str) {
        if let Ok(mut inner) = self.update() {
            if let Some(n) = inner.nodes.get_mut(node_name) {
                if self.serial_models.is_empty() {
                    n.active_requests = n.active_requests.saturating_sub(1);
                } else {
                    n.release();
                }
            }
        }
    }

    /// Select best node for `model`, optionally constrained by a `routing_groups` entry.
    pub fn select_node(
        &self,
        model: Option<&str>,
        group_hint: Option<&str>,
        exclude: &[String],
    ) -> Option<ClusterNode> {
        self.select_node_for_context(model, group_hint, exclude, 0)
    }

    /// Select best node for `model` whose advertised `max_seq`/`context_window` fits `min_context_tokens`.
    pub fn select_node_for_context(
        &self,
        model: Option<&str>,
        group_hint: Option<&str>,
        exclude: &[String],
        min_context_tokens: u64,
    ) -> Option<ClusterNode> {
        self.select_node_for_request(model, group_hint, exclude, min_context_tokens, false)
    }

    pub fn select_node_for_request(
        &self,
        model: Option<&str>,
        group_hint: Option<&str>,
        exclude: &[String],
        min_context_tokens: u64,
        require_vision: bool,
    ) -> Option<ClusterNode> {
        let inner = self.inner.read().ok()?;
        self.select_snapshot(
            &inner,
            model,
            group_hint,
            exclude,
            false,
            min_context_tokens,
            require_vision,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn select_node_with_affinity(
        &self,
        model: Option<&str>,
        group_hint: Option<&str>,
        exclude: &[String],
        min_context_tokens: u64,
        require_vision: bool,
        require_audio: bool,
        affinity_hash: Option<u64>,
    ) -> Option<ClusterNode> {
        let inner = self.inner.read().ok()?;
        self.select_snapshot_with_affinity(
            &inner,
            model,
            group_hint,
            exclude,
            false,
            min_context_tokens,
            require_vision,
            require_audio,
            affinity_hash,
        )
    }

    /// Retain nodes with free slots only within the best warmth tier so a saturated/stale
    /// warm node is never evicted solely in favor of a cold (`is_model_loaded == Some(false)`) node.
    fn retain_free_slots_within_warmth<'a>(
        pool: &mut Vec<&'a ClusterNode>,
        model: &str,
        free_slots: impl Fn(&ClusterNode) -> usize,
    ) {
        if pool.len() <= 1 {
            return;
        }
        let warm_has_free = pool
            .iter()
            .any(|n| n.is_model_loaded(model) != Some(false) && free_slots(n) > 0);
        if warm_has_free {
            pool.retain(|n| n.is_model_loaded(model) != Some(false) && free_slots(n) > 0);
            return;
        }
        if pool.iter().all(|n| n.is_model_loaded(model) == Some(false))
            && pool.iter().any(|n| free_slots(n) > 0)
        {
            pool.retain(|n| free_slots(n) > 0);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn select_snapshot(
        &self,
        inner: &ClusterInner,
        model: Option<&str>,
        group_hint: Option<&str>,
        exclude: &[String],
        ordinary_only: bool,
        min_context_tokens: u64,
        require_vision: bool,
        require_audio: bool,
    ) -> Option<ClusterNode> {
        self.select_snapshot_with_affinity(
            inner,
            model,
            group_hint,
            exclude,
            ordinary_only,
            min_context_tokens,
            require_vision,
            require_audio,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn select_snapshot_with_affinity(
        &self,
        inner: &ClusterInner,
        model: Option<&str>,
        group_hint: Option<&str>,
        exclude: &[String],
        ordinary_only: bool,
        min_context_tokens: u64,
        require_vision: bool,
        require_audio: bool,
        affinity_hash: Option<u64>,
    ) -> Option<ClusterNode> {
        let requested = model.unwrap_or("").trim();
        let canonical = self.serial_id(inner, requested);
        let serial = canonical.is_some();
        if serial && ordinary_only {
            // An alias appeared between classification and selection. Fail closed.
            return None;
        }
        let model_str = canonical.as_deref().unwrap_or(requested);
        // Thin observations can omit aliases. Do not forward an unknown name to
        // an unprobed or serial-capable node through the ordinary fallback.
        let ordinary_target = |node: &ClusterNode| {
            if inner.serial.holds_qwen(&node.base_url) {
                return false;
            }
            if requested.is_empty() || self.serial_models.is_empty() {
                return true;
            }
            !node.models.is_empty()
                && (!node.models.iter().any(|id| self.configured_serial(id))
                    || node.models.iter().any(|id| node.advertises(id, requested)))
        };

        let (ordered_names, strategy): (Vec<String>, String) = if let Some(gname) = group_hint {
            if let Some(g) = inner.routing_groups.get(gname) {
                (g.members.clone(), g.strategy.clone())
            } else if serial {
                return None;
            } else {
                (inner.nodes.keys().cloned().collect(), "least_loaded".into())
            }
        } else if let Some(g) = inner.routing_groups.get(model_str) {
            (g.members.clone(), g.strategy.clone())
        } else {
            (inner.nodes.keys().cloned().collect(), "least_loaded".into())
        };

        let now_cb = unix_now_f64();
        let mut candidates: Vec<&ClusterNode> = ordered_names
            .iter()
            .filter_map(|name| inner.nodes.get(name))
            .filter(|n| !n.base_url.is_empty() && n.role != "prefill" && !n.is_circuit_open(now_cb))
            .filter(|n| !exclude.iter().any(|e| e == &n.name))
            .filter(|n| n.routable_with_leases(inner.serial.count(&n.base_url)))
            .filter(|n| model_str.is_empty() || n.supports_model(model_str))
            .filter(|n| !require_vision || model_str.is_empty() || n.model_supports_vision(model_str))
            .filter(|n| !require_audio || model_str.is_empty() || n.model_supports_audio(model_str))
            .filter(|n| if serial {
                !n.models.is_empty() && inner.serial.available(n, model_str) && n.advertises(model_str, requested)
            } else {
                ordinary_target(n)
            })
            .collect();

        let filter_by_context = |pool: &mut Vec<&ClusterNode>| {
            if min_context_tokens == 0 || pool.len() <= 1 || model_str.is_empty() {
                return;
            }
            let fits = |n: &&ClusterNode| {
                n.model_max_seq(model_str)
                    .map_or(true, |ctx| min_context_tokens < ctx)
            };
            if pool.iter().any(fits) {
                pool.retain(fits);
            } else if let Some(max_ctx) = pool.iter().filter_map(|n| n.model_max_seq(model_str)).max() {
                pool.retain(|n| n.model_max_seq(model_str).map_or(true, |ctx| ctx >= max_ctx));
            }
        };
        filter_by_context(&mut candidates);

        let gw_in_flight = |n: &ClusterNode| -> usize {
            n.normalized_model_key(model_str)
                .map_or(0, |key| inner.serial.model_in_flight(&n.base_url, &key))
        };
        let total_leases = |n: &ClusterNode| -> usize { inner.serial.count(&n.base_url) };
        let free_slots =
            |n: &ClusterNode| -> usize { n.model_free_slots(model_str, gw_in_flight(n), total_leases(n)) };
        let util_score =
            |n: &ClusterNode| -> f64 { n.model_load_score(model_str, gw_in_flight(n), total_leases(n)) };

        if candidates.is_empty() {
            if serial {
                return None;
            }
            // Fallback can relax routing-group preferences, but must never bypass health, readiness, or model support.
            let mut fallback: Vec<&ClusterNode> = inner
                .nodes
                .values()
                .filter(|n| (n.healthy || n.consecutive_failures < 2) && !n.is_circuit_open(now_cb) && !n.base_url.is_empty() && n.role != "prefill")
                .filter(|n| n.allows_dispatch(inner.serial.count(&n.base_url)))
                .filter(|n| !exclude.iter().any(|e| e == &n.name))
                .filter(|n| model_str.is_empty() || n.supports_model(model_str))
                .filter(|n| !require_vision || model_str.is_empty() || n.model_supports_vision(model_str))
                .filter(|n| !require_audio || model_str.is_empty() || n.model_supports_audio(model_str))
                .filter(|n| ordinary_target(n))
                .collect();
            filter_by_context(&mut fallback);
            Self::retain_free_slots_within_warmth(&mut fallback, model_str, free_slots);
            return fallback
                .into_iter()
                .min_by(|a, b| {
                    util_score(a)
                        .total_cmp(&util_score(b))
                        .then_with(|| free_slots(b).cmp(&free_slots(a)))
                })
                .cloned();
        }

        if serial && strategy != "priority" && candidates.iter().any(|n| n.active_requests == 0) {
            candidates.retain(|n| n.active_requests == 0);
        }
        if !serial {
            Self::retain_free_slots_within_warmth(&mut candidates, model_str, free_slots);
        }
        match strategy.as_str() {
            "priority" => candidates.first().cloned().cloned(),
            "round_robin" => {
                let idx = self.rr_cursor.fetch_add(1, Ordering::Relaxed) % candidates.len();
                Some(candidates[idx].clone())
            }
            _ => {
                let start = match affinity_hash {
                    Some(h) => (h as usize) % candidates.len(),
                    None => self.rr_cursor.fetch_add(1, Ordering::Relaxed) % candidates.len(),
                };
                let lookup_ttft = |n: &ClusterNode| -> Option<f64> {
                    if model_str.is_empty() {
                        return None;
                    }
                    let mk = n
                        .normalized_model_key(model_str)
                        .unwrap_or_else(|| model_str.to_string());
                    inner.ewma_ttft_ms.get(&(n.name.clone(), mk)).copied()
                };
                let min_ttft = candidates
                    .iter()
                    .filter_map(|n| lookup_ttft(n))
                    .filter(|t| *t > 1.0)
                    .fold(f64::INFINITY, f64::min);
                let mut best: Option<(&ClusterNode, f64, usize)> = None;
                for offset in 0..candidates.len() {
                    let cand = candidates[(start + offset) % candidates.len()];
                    let mut score = util_score(cand);
                    if min_ttft.is_finite() {
                        if let Some(t) = lookup_ttft(cand) {
                            score += 0.35 * ((t / min_ttft) - 1.0).clamp(0.0, 1.0);
                        }
                    }
                    if affinity_hash.is_some() && offset == 0 && util_score(cand) < 0.75 && cand.kv_pressure() < 0.85 {
                        score -= 0.25;
                    }
                    let free = free_slots(cand);
                    match best {
                        None => best = Some((cand, score, free)),
                        Some((_, b_score, b_free))
                            if score < b_score || (score == b_score && free > b_free) =>
                        {
                            best = Some((cand, score, free));
                        }
                        _ => {}
                    }
                }
                best.map(|(n, _, _)| n.clone())
            }
        }
    }

    pub fn spawn_health_probe_loop(
        &self,
        client: Client<HttpConnector, Full<Bytes>>,
        interval: Duration,
        worker_secret: Option<String>,
    ) -> tokio::task::JoinHandle<()> {
        let cluster = self.clone();
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                ticker.tick().await;
                let nodes = cluster.list_nodes();
                let now = unix_now_f64();
                for node in nodes {
                    if node.base_url.is_empty() {
                        continue;
                    }
                    let url = format!("{}/health", node.base_url);
                    let Ok(uri) = url.parse::<hyper::Uri>() else {
                        continue;
                    };
                    let Ok(req) = Request::builder()
                        .method("GET")
                        .uri(uri)
                        .body(Full::new(Bytes::new()))
                    else {
                        continue;
                    };
                    let res = tokio::time::timeout(
                        Duration::from_secs(3),
                        client.request(req),
                    )
                    .await;
                    match res {
                        Ok(Ok(resp)) if resp.status().is_success() => {
                            const HEALTH_PROBE_MAX_BODY_BYTES: usize = 2 * 1024 * 1024;
                            let body = tokio::time::timeout(
                                Duration::from_secs(3),
                                Limited::new(resp.into_body(), HEALTH_PROBE_MAX_BODY_BYTES).collect(),
                            )
                            .await
                            .ok()
                            .and_then(|r| r.ok())
                            .map(|b| b.to_bytes());
                            let parsed = body
                                .as_deref()
                                .and_then(|b| serde_json::from_slice::<Value>(b).ok());
                            let Some(node) = cluster.record_probe_ok(&node, parsed.as_ref(), now) else {
                                continue;
                            };

                            // Also probe GET /v1/models so Python workers (whose /health omits
                            // rich model metadata) populate full capability metadata in ClusterNode.
                            let models_url = format!("{}/v1/models", node.base_url);
                            if let Ok(muri) = models_url.parse::<hyper::Uri>() {
                                let mut mb = Request::builder().method("GET").uri(muri);
                                if let Some(ref sec) = worker_secret {
                                    if !sec.trim().is_empty() && node.worker_origin().is_some() {
                                        mb = mb.header("x-zako-worker-secret", sec.as_str());
                                    }
                                }
                                if let Ok(mreq) = mb.body(Full::new(Bytes::new())) {
                                    if let Ok(Ok(mresp)) = tokio::time::timeout(
                                        Duration::from_secs(3),
                                        client.request(mreq),
                                    )
                                    .await
                                    {
                                        if mresp.status().is_success() {
                                            if let Ok(Ok(mbytes)) = tokio::time::timeout(
                                                Duration::from_secs(3),
                                                Limited::new(mresp.into_body(), HEALTH_PROBE_MAX_BODY_BYTES).collect(),
                                            )
                                            .await
                                            {
                                                if let Ok(mval) = serde_json::from_slice::<Value>(
                                                    &mbytes.to_bytes(),
                                                ) {
                                                    if let Some(arr) =
                                                        mval.get("data").and_then(Value::as_array)
                                                    {
                                                        cluster.record_models_probe(&node, arr);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        Ok(Ok(resp)) => {
                            cluster.record_probe_err(
                                &node,
                                format!("HTTP {}", resp.status().as_u16()),
                                now,
                            );
                        }
                        Ok(Err(e)) => {
                            cluster.record_probe_err(&node, e.to_string(), now);
                        }
                        Err(_) => {
                            cluster.record_probe_err(&node, "probe timeout".into(), now);
                        }
                    }
                }
            }
        })
    }
}

fn apply_policy_to_node(node: &mut ClusterNode, pol: &NodePolicyRecord) {
    node.hold = pol.hold;
    if let Some(d) = pol.draining {
        node.draining = d != 0;
    }
    if let Some(w) = pol.weight {
        node.weight = w;
    }
    if let Some(ref t) = pol.tier {
        node.tier = t.clone();
    }
    if let Some(ref u) = pol.url {
        if !u.trim().is_empty() {
            node.set_url(u);
        }
    }
    node.max_ctx = pol.max_ctx;
    node.max_concurrent = pol.max_concurrent.or(pol.concurrency_cap);
    node.max_memory_gib = pol.max_memory_gib;
}

/// Evaluate `warm_schedules` rows at `now_unix_secs` (pure UTC + offset civil math, zero extra crates).
pub fn evaluate_warm_schedules(
    schedules: &[WarmScheduleRecord],
    now_unix_secs: i64,
) -> Vec<WarmScheduleDecision> {
    schedules
        .iter()
        .map(|s| {
            let offset_secs = parse_tz_offset_secs(&s.timezone);
            let local_secs = now_unix_secs + offset_secs;
            let days_since_epoch = local_secs.div_euclid(86_400);
            let secs_of_day = local_secs.rem_euclid(86_400);
            let hour = secs_of_day / 3600;
            let min = (secs_of_day % 3600) / 60;
            let local_hhmm = format!("{hour:02}:{min:02}");
            // 1970-01-01 was Thursday (index 3 when mon=0).
            let dow_idx = (days_since_epoch + 3).rem_euclid(7) as usize;
            const DAYS: [&str; 7] = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"];
            let local_day = DAYS[dow_idx].to_string();

            let allowed_days: Vec<String> = serde_json::from_str(&s.days_json)
                .unwrap_or_else(|_| DAYS.iter().map(|d| d.to_string()).collect());
            let day_match = allowed_days
                .iter()
                .any(|d| d.trim().eq_ignore_ascii_case(&local_day));
            let in_window = is_hhmm_in_window(&local_hhmm, &s.warm_start, &s.warm_end);
            let is_warm = s.enabled && day_match && in_window;

            WarmScheduleDecision {
                node_name: s.node_name.clone(),
                model_id: s.model_id.clone(),
                enabled: s.enabled,
                is_warm,
                cold_idle_timeout_sec: s.cold_idle_timeout_sec,
                unload_on_cold: s.unload_on_cold,
                local_day,
                local_hhmm,
            }
        })
        .collect()
}

fn parse_tz_offset_secs(tz: &str) -> i64 {
    let t = tz.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("utc") || t.eq_ignore_ascii_case("z") {
        return 0;
    }
    let (sign, rest) = if let Some(r) = t.strip_prefix('+') {
        (1i64, r)
    } else if let Some(r) = t.strip_prefix('-') {
        (-1i64, r)
    } else {
        (1i64, t)
    };
    let mut parts = rest.split(':');
    let h: i64 = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
    let m: i64 = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
    sign * (h * 3600 + m * 60)
}

fn hhmm_to_mins(s: &str) -> Option<i32> {
    let mut parts = s.trim().split(':');
    let h: i32 = parts.next()?.parse().ok()?;
    let m: i32 = parts.next()?.parse().ok()?;
    if !(0..=23).contains(&h) || !(0..=59).contains(&m) {
        return None;
    }
    Some(h * 60 + m)
}

fn is_hhmm_in_window(now: &str, start: &str, end: &str) -> bool {
    let (Some(n), Some(s), Some(e)) = (hhmm_to_mins(now), hhmm_to_mins(start), hhmm_to_mins(end))
    else {
        return false;
    };
    if s == e {
        return true;
    }
    if s < e {
        n >= s && n < e
    } else {
        n >= s || n < e
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarmReconcileAction {
    Warm,
    Unload,
}

impl WarmReconcileAction {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Warm => "warm",
            Self::Unload => "unload",
        }
    }
}

/// Pure decision function for one `(node, model)` warm schedule row given its latest metadata.
pub fn decide_warm_reconcile_action(
    dec: &WarmScheduleDecision,
    model_meta: Option<&Value>,
) -> Option<WarmReconcileAction> {
    if !dec.enabled {
        return None;
    }
    let meta = model_meta?;
    let state_str = meta
        .get("state")
        .or_else(|| meta.get("engine_state"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let is_transitioning = matches!(state_str, "loading" | "warming" | "unloading");
    let active = meta
        .get("active_requests")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if is_transitioning || active > 0 {
        return None;
    }
    let is_loaded = meta
        .get("engine_loaded")
        .and_then(Value::as_bool)
        .unwrap_or_else(|| matches!(state_str, "ready" | "loaded"));
    let is_pinned = meta.get("pin").and_then(Value::as_bool).unwrap_or(false);

    if dec.is_warm {
        if !is_loaded {
            Some(WarmReconcileAction::Warm)
        } else {
            None
        }
    } else if is_loaded && !is_pinned {
        if dec.unload_on_cold {
            Some(WarmReconcileAction::Unload)
        } else if dec.cold_idle_timeout_sec > 0 {
            let idle_secs = meta
                .get("idle_seconds")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            if idle_secs >= dec.cold_idle_timeout_sec as f64 {
                Some(WarmReconcileAction::Unload)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    }
}

/// Returns true if any model on `node` is currently transitioning (`loading`, `warming`, or `unloading`).
pub fn node_has_transitioning_model(node: &ClusterNode) -> bool {
    node.model_metadata.values().any(|meta| {
        let state_str = meta
            .get("state")
            .or_else(|| meta.get("engine_state"))
            .and_then(Value::as_str)
            .unwrap_or("");
        matches!(state_str, "loading" | "warming" | "unloading")
    })
}

/// Returns true if `node` appears to have enough remaining memory budget to warm `model_id`.
/// Fails open (returns true) when budget/estimate metadata is absent.
pub fn node_has_memory_for_warm(node: &ClusterNode, model_id: &str) -> bool {
    let Some(budget) = node.max_memory_gib.filter(|&b| b > 0.0) else {
        return true;
    };
    let target_est = node
        .model_metadata
        .get(model_id)
        .and_then(|m| m.get("estimated_memory_gib"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    if target_est <= 0.0 {
        return true;
    }
    let committed: f64 = node
        .model_metadata
        .iter()
        .filter(|(id, _)| id.as_str() != model_id)
        .filter_map(|(_, meta)| {
            let state_str = meta
                .get("state")
                .or_else(|| meta.get("engine_state"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let loaded = meta
                .get("engine_loaded")
                .and_then(Value::as_bool)
                .unwrap_or_else(|| matches!(state_str, "ready" | "loaded" | "loading" | "warming"));
            if loaded {
                meta.get("estimated_memory_gib").and_then(Value::as_f64)
            } else {
                None
            }
        })
        .sum();
    (budget - committed) >= target_est
}

impl ClusterState {
    /// Suppresses scheduled auto-warm for `(node_name, model_id)` after an explicit operator unload.
    /// Cleared automatically when the operator manually warms the model or when the schedule exits its warm window.
    pub fn suppress_warm_reconcile(&self, node_name: &str, model_id: &str) {
        let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
        inner
            .warm_suppressed
            .insert((node_name.to_string(), model_id.to_string()));
    }

    pub fn clear_warm_suppression(&self, node_name: &str, model_id: &str) {
        let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
        inner
            .warm_suppressed
            .remove(&(node_name.to_string(), model_id.to_string()));
    }

    pub fn is_warm_suppressed(&self, node_name: &str, model_id: &str) -> bool {
        let inner = self.inner.read().unwrap_or_else(|e| e.into_inner());
        inner
            .warm_suppressed
            .contains(&(node_name.to_string(), model_id.to_string()))
    }

    pub fn record_warm_reconcile(
        &self,
        node_name: &str,
        model_id: &str,
        action: &str,
        at: f64,
        error: Option<String>,
    ) {
        let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
        inner.warm_reconcile.insert(
            (node_name.to_string(), model_id.to_string()),
            WarmReconcileRecord {
                last_action: action.to_string(),
                last_action_at: at,
                last_error: error,
            },
        );
    }

    pub fn get_warm_reconcile(
        &self,
        node_name: &str,
        model_id: &str,
    ) -> Option<WarmReconcileRecord> {
        let inner = self.inner.read().unwrap_or_else(|e| e.into_inner());
        inner
            .warm_reconcile
            .get(&(node_name.to_string(), model_id.to_string()))
            .cloned()
    }

    /// Periodically reconciles `warm_schedules` in `AccessStore` against live worker models.
    pub fn spawn_warm_schedule_reconciler(
        &self,
        store: Arc<crate::storage::AccessStore>,
        client: Client<HttpConnector, Full<Bytes>>,
        interval: Duration,
        worker_secret: Option<String>,
    ) -> tokio::task::JoinHandle<()> {
        let cluster = self.clone();
        tokio::spawn(async move {
            let Some(secret) = worker_secret.filter(|s| !s.trim().is_empty()) else {
                return;
            };
            let mut ticker = tokio::time::interval(interval.max(Duration::from_secs(10)));
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            // Skip immediate tick so initial health probes populate node model_metadata first.
            ticker.tick().await;
            let mut cooldowns: std::collections::HashMap<(String, String), f64> =
                std::collections::HashMap::new();
            const COOLDOWN_SECS: f64 = 120.0;

            loop {
                ticker.tick().await;
                let Ok(schedules) = store.list_warm_schedules() else {
                    continue;
                };
                if schedules.is_empty() {
                    continue;
                }
                let now = unix_now_f64();
                let decisions = evaluate_warm_schedules(&schedules, now as i64);
                for dec in decisions {
                    let key = (dec.node_name.clone(), dec.model_id.clone());
                    if let Some(&last_ts) = cooldowns.get(&key) {
                        if now - last_ts < COOLDOWN_SECS {
                            continue;
                        }
                    }
                    let Some(node) = cluster.get_node(&dec.node_name) else {
                        continue;
                    };
                    if !node.healthy || node.draining {
                        continue;
                    }
                    if !dec.is_warm {
                        cluster.clear_warm_suppression(&dec.node_name, &dec.model_id);
                    }
                    let Some(action) = decide_warm_reconcile_action(
                        &dec,
                        node.model_metadata.get(&dec.model_id),
                    ) else {
                        continue;
                    };
                    if action == WarmReconcileAction::Warm {
                        if cluster.is_warm_suppressed(&dec.node_name, &dec.model_id) {
                            continue;
                        }
                        if node_has_transitioning_model(&node) {
                            continue;
                        }
                        if !node_has_memory_for_warm(&node, &dec.model_id) {
                            continue;
                        }
                    }
                    let Some(origin) = node.worker_origin() else {
                        continue;
                    };
                    cooldowns.insert(key, now);
                    let action_str = action.as_str();
                    let Ok(req) = hyper::Request::post(format!(
                        "{origin}/internal/models/{action_str}"
                    ))
                    .header("x-zako-worker-secret", secret.as_str())
                    .header(hyper::header::CONTENT_TYPE, "application/json")
                    .body(Full::new(Bytes::from(
                        serde_json::json!({ "model_id": dec.model_id }).to_string(),
                    ))) else {
                        continue;
                    };
                    let timeout_dur = match action {
                        WarmReconcileAction::Warm => Duration::from_secs(210),
                        WarmReconcileAction::Unload => Duration::from_secs(30),
                    };
                    match tokio::time::timeout(timeout_dur, client.request(req)).await {
                        Ok(Ok(resp)) => {
                            let status = resp.status();
                            let err_msg = if status.is_success() {
                                if let Ok(Ok(col)) = tokio::time::timeout(
                                    Duration::from_secs(5),
                                    Limited::new(resp.into_body(), 4 * 1024 * 1024).collect(),
                                )
                                .await
                                {
                                    if let Ok(body) =
                                        serde_json::from_slice::<Value>(&col.to_bytes())
                                    {
                                        if let Some(models) =
                                            body.get("data").and_then(Value::as_array)
                                        {
                                            cluster.refresh_control_models(&node, models);
                                        }
                                    }
                                }
                                None
                            } else {
                                Some(format!("HTTP {}", status.as_u16()))
                            };
                            cluster.record_warm_reconcile(
                                &dec.node_name,
                                &dec.model_id,
                                action_str,
                                unix_now_f64(),
                                err_msg,
                            );
                            eprintln!(
                                "[zako-fe] warm-reconciler: {} {}/{} -> {}",
                                action_str, dec.node_name, dec.model_id, status.as_u16()
                            );
                        }
                        Ok(Err(e)) => {
                            cluster.record_warm_reconcile(
                                &dec.node_name,
                                &dec.model_id,
                                action_str,
                                unix_now_f64(),
                                Some(e.to_string()),
                            );
                            eprintln!(
                                "[zako-fe] warm-reconciler: {} {}/{} error: {e}",
                                action_str, dec.node_name, dec.model_id
                            );
                        }
                        Err(_) => {
                            cluster.record_warm_reconcile(
                                &dec.node_name,
                                &dec.model_id,
                                action_str,
                                unix_now_f64(),
                                Some("timed out".to_string()),
                            );
                            eprintln!(
                                "[zako-fe] warm-reconciler: {} {}/{} timed out",
                                action_str, dec.node_name, dec.model_id
                            );
                        }
                    }
                }
            }
        })
    }
}

pub fn unix_now_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn admin_model_details_are_per_node_current_and_allowlisted() {
        let cluster = ClusterState::new(&[], &[]);
        cluster.apply_heartbeat("a", &json!({
            "models": ["m", "other"],
            "model_metadata": [
                {"id": "other", "engine_state": "unloaded", "engine_loaded": false, "lazy_load": true},
                {"id": "m", "engine_state": "ready", "engine_loaded": true, "pin": true,
                 "execution_slots": 2, "available_slots": 1, "active_requests": 1, "kv_mode": "fp8",
                 "error": "private", "path": "/private", "token": "private"},
                {"id": "gone", "engine_state": "ready"}
            ]
        }), 1.0);
        let admin = |name: &str| cluster.get_node(name).unwrap().to_admin_json();
        let a = admin("a");
        assert_eq!(a["models"], json!(["m", "other"]));
        assert_eq!(a["model_details"][0]["engine_state"], "ready");
        assert_eq!(a["model_details"][0]["pin"], true);
        assert_eq!(a["model_details"][0]["available_slots"], 1);
        assert_eq!(a["model_details"][1]["engine_loaded"], false);
        assert!(!a.to_string().contains("private"));
        assert!(!a.to_string().contains("gone"));
        cluster.apply_heartbeat("b", &json!({"models": ["m"]}), 2.0);
        cluster.record_probe_ok(&cluster.get_node("b").unwrap(), Some(&json!({"models": [
            {"id":"m", "engine_state":"loading", "engine_loaded": false}
        ]})), 3.0);
        assert_eq!(admin("b")["model_details"][0]["engine_state"], "loading");
        assert_eq!(admin("a"), a);
        cluster.apply_heartbeat("a", &json!({"models": ["m"]}), 4.0);
        assert_eq!(admin("a")["model_details"], json!([{"id":"m"}]));
        cluster.record_models_probe(&cluster.get_node("a").unwrap(), &[json!({"id":"m", "engine_state":"/private",
            "kv_mode":"/private", "pin": {"secret": "private"}, "execution_slots": "private"})]);
        assert_eq!(admin("a")["model_details"], json!([{"id":"m"}]));
        cluster.record_models_probe(&cluster.get_node("a").unwrap(), &[]);
        assert_eq!(admin("a")["model_details"], json!([]));
        assert!(cluster.get_node("a").unwrap().model_metadata.is_empty());
    }

    #[test]
    fn execution_slots_stay_distinct_from_dispatch_and_legacy_clears_dispatch() {
        let cluster = ClusterState::new(&[], &[]);
        cluster.apply_heartbeat(
            "worker",
            &json!({
                "url": "http://worker.invalid",
                "max_slots": 2,
                "execution_slots": 1,
                "free_slots": 2,
                "models": [{"id": "m", "execution_slots": 1, "dispatch_concurrency": 2}]
            }),
            1.0,
        );
        let node = cluster.get_node("worker").unwrap();
        assert_eq!(node.max_slots, 1);
        assert_eq!(node.model_metadata["m"]["dispatch_concurrency"], 2);
        assert_eq!(node.to_admin_json()["execution_slots"], 1);

        // A legacy update carries no dispatch metadata: keep capacity, drop stale dispatch.
        let legacy = cluster.apply_heartbeat("worker", &json!({"models": ["m"]}), 2.0);
        assert_eq!(legacy.max_slots, 1);
        assert_eq!(legacy.free_slots, 2);
        assert_eq!(legacy.models, vec!["m".to_string()]);
        assert!(legacy
            .model_metadata
            .values()
            .all(|meta| meta.get("dispatch_concurrency").is_none()));
    }

    #[test]
    fn reversed_observations_cannot_replace_newer_worker_state() {
        let cluster = ClusterState::new(&[], &[]);
        let snapshot = || cluster.get_node("node").unwrap();
        let payload = json!({"url":"http://worker-a", "models":[{"id":"m", "engine_state":"ready"}]});
        let older = cluster.apply_heartbeat("node", &payload, 1.0);
        let latest = cluster.apply_heartbeat("node", &payload, 2.0);
        let stale = [json!({"id":"m", "engine_state":"failed"})];
        cluster.refresh_control_models(&older, &stale);
        cluster.invalidate_model_state(&older);
        cluster.record_models_probe(&older, &stale);
        cluster.record_probe_err(&older, "late error".into(), 3.0);
        assert!(cluster.record_probe_ok(&older, Some(&json!({"models":[]})), 3.0).is_none());
        assert_eq!(snapshot().to_admin_json(), latest.to_admin_json());

        let health = cluster.record_probe_ok(&latest, Some(&payload), 4.0).unwrap();
        cluster.record_models_probe(&health, &[json!({"id":"m", "engine_state":"loading"})]);
        cluster.refresh_control_models(&health, &stale);
        cluster.record_probe_err(&health, "late error".into(), 5.0);
        assert_eq!(snapshot().model_metadata["m"]["engine_state"], "loading");
        assert!(snapshot().last_error.is_none());
        let control = snapshot();
        cluster.refresh_control_models(&control, &[json!({"id":"m", "engine_state":"unloaded"})]);
        cluster.record_models_probe(&control, &stale);
        assert_eq!(snapshot().model_metadata["m"]["engine_state"], "unloaded");

        let previous = snapshot();
        cluster.update_node_fields("node", &json!({"url":"http://worker-b"}));
        cluster.record_models_probe(&previous, &stale);
        cluster.record_probe_err(&previous, "late error".into(), 6.0);
        assert!(snapshot().models.is_empty());
        assert!(snapshot().last_error.is_none());
    }

    #[tokio::test]
    async fn policy_url_keeps_endpoint_leases_across_heartbeats_and_aliases() {
        let mut policy = NodePolicyRecord {
            node_name: "worker".into(),
            hold: false,
            weight: None,
            concurrency_cap: None,
            max_memory_gib: None,
            url: Some("http://b".into()),
            tier: None,
            max_ctx: None,
            max_concurrent: Some(1),
            draining: None,
            updated_at: 1.0,
        };
        let cluster = ClusterState::with_serial_models("");
        cluster.upsert_policy(&policy);
        let report = json!({"url":"http://a", "active_requests":0, "models":["ordinary"]});
        cluster.apply_heartbeat("worker", &report, 1.0);
        let reserve = || cluster.reserve("ordinary", None, &[], None, &[]);
        let first = reserve().await.unwrap();
        assert_eq!(first.0.base_url, "http://b");
        let node = cluster.apply_heartbeat("worker", &report, 2.0);
        assert_eq!(node.gateway_active, 1);
        assert!(node.worker_origin().is_none());
        assert!(matches!(reserve().await, Err(serial::DispatchError::Unavailable)));
        policy.node_name = "alias".into();
        cluster.upsert_policy(&policy);
        assert!(matches!(reserve().await, Err(serial::DispatchError::Unavailable)));
        drop(first);
        drop(reserve().await.unwrap());

        let model = "qwen4-35b-a3b";
        let cluster = ClusterState::with_serial_models(model);
        policy.max_concurrent = Some(2);
        cluster.upsert_policy(&policy);
        let report = json!({"url":"http://a", "active_requests":0, "free_slots":2,
                            "models":[{"id":model, "dispatch_concurrency":2}]});
        let heartbeat = |now| cluster.apply_heartbeat("alias", &report, now);
        heartbeat(1.0);
        let reserve = || cluster.reserve(model, None, &[], None, &[]);
        let first = reserve().await.unwrap();
        assert_eq!(heartbeat(2.0).active_requests, 1);
        assert!(cluster.select_node(Some(model), None, &[]).is_some());
        let second = reserve().await.unwrap();
        assert_eq!(heartbeat(3.0).active_requests, 2);
        assert!(cluster.select_node(Some(model), None, &[]).is_none());
        drop((first, second));
        assert_eq!(cluster.status().total_active_requests, 0);
    }

    #[tokio::test]
    async fn ordinary_fallback_respects_positive_concurrency_cap() {
        let cluster = ClusterState::with_serial_models("");
        cluster.apply_heartbeat("a", &json!({
            "url": "http://worker.invalid", "ready": false, "models": []
        }), 1.0);
        cluster.update_node_fields("a", &json!({"max_concurrent": 1})).unwrap();
        let reserve = || cluster.reserve("ordinary", None, &[], None, &[]);
        let first = reserve().await.unwrap();
        assert!(matches!(reserve().await, Err(serial::DispatchError::Unavailable)));
        cluster.apply_heartbeat("a", &json!({"active_requests": 0}), 2.0);
        assert_eq!(cluster.status().total_active_requests, 0);
        assert!(!cluster.get_node("a").unwrap().is_routable());
        assert!(matches!(reserve().await, Err(serial::DispatchError::Unavailable)));
        drop(first);
        let next = reserve().await.unwrap();
        cluster.update_node_fields("a", &json!({"max_concurrent": 0})).unwrap();
        drop(reserve().await.unwrap());
        drop(next);
        assert_eq!(cluster.status().total_active_requests, 0);
    }

    #[test]
    fn fallback_skips_draining_nodes_until_undrained() {
        let cluster = ClusterState::new(&["http://worker.invalid".into()], &[]);
        cluster.update_node_fields("worker-0", &json!({"draining": true})).unwrap();
        assert!(cluster.select_node(None, None, &[]).is_none());
        cluster.update_node_fields("worker-0", &json!({"draining": false})).unwrap();
        assert_eq!(cluster.select_node(None, None, &[]).unwrap().name, "worker-0");
    }

    #[test]
    fn runtime_drain_survives_heartbeat_until_policy_update() {
        let cluster = ClusterState::new(&["http://worker.invalid".into()], &[]);
        let mut policy = NodePolicyRecord {
            node_name: "worker-0".into(),
            hold: false,
            weight: None,
            concurrency_cap: None,
            max_memory_gib: None,
            url: None,
            tier: None,
            max_ctx: None,
            max_concurrent: None,
            draining: Some(0),
            updated_at: 1.0,
        };
        cluster.upsert_policy(&policy);
        let heartbeat = |now| {
            cluster.apply_heartbeat("worker-0", &json!({"ready": true, "free_slots": 1}), now)
        };
        for (now, draining) in [(2.0, true), (3.0, false)] {
            cluster.update_node_fields("worker-0", &json!({"draining": draining})).unwrap();
            assert_eq!(heartbeat(now).draining, draining);
            assert_eq!(cluster.select_node(None, None, &[]).is_none(), draining);
        }
        policy.draining = Some(1);
        policy.updated_at = 4.0;
        cluster.upsert_policy(&policy);
        assert!(heartbeat(5.0).draining);
        assert!(cluster.select_node(None, None, &[]).is_none());
    }

    #[test]
    fn heartbeat_and_policy_routing() {
        let cluster = ClusterState::new(
            &["http://127.0.0.1:9001".into(), "http://127.0.0.1:9002".into()],
            &[],
        );
        cluster.apply_heartbeat(
            "worker-0",
            &json!({"ready": true, "free_slots": 8, "models": ["qwen4-35b-a3b"]}),
            100.0,
        );
        cluster.apply_heartbeat(
            "worker-1",
            &json!({"ready": true, "free_slots": 4, "models": ["qwen4-35b-a3b", "gemma-4-26b-a4b-it"]}),
            100.0,
        );

        let n = cluster.select_node(Some("gemma-4-26b-a4b-it"), None, &[]).unwrap();
        assert_eq!(n.name, "worker-1");

        // Drain worker-0 -> routes qwen4 to worker-1
        cluster.upsert_policy(&NodePolicyRecord {
            node_name: "worker-0".into(),
            hold: false,
            weight: Some(1.0),
            concurrency_cap: None,
            max_memory_gib: None,
            url: None,
            tier: None,
            max_ctx: None,
            max_concurrent: None,
            draining: Some(1),
            updated_at: 101.0,
        });
        let q = cluster.select_node(Some("qwen4-35b-a3b"), None, &[]).unwrap();
        assert_eq!(q.name, "worker-1");
    }

    #[test]
    fn warm_reconcile_record_tracks_success_and_error() {
        let cluster = ClusterState::new(&[], &[]);
        assert!(cluster.get_warm_reconcile("dgx", "gemma-4-26b-a4b-it").is_none());
        cluster.record_warm_reconcile("dgx", "gemma-4-26b-a4b-it", "warm", 100.0, None);
        let r1 = cluster.get_warm_reconcile("dgx", "gemma-4-26b-a4b-it").unwrap();
        assert_eq!(r1.last_action, "warm");
        assert_eq!(r1.last_action_at, 100.0);
        assert_eq!(r1.last_error, None);
        cluster.record_warm_reconcile("dgx", "gemma-4-26b-a4b-it", "unload", 250.5, Some("HTTP 409".into()));
        let r2 = cluster.get_warm_reconcile("dgx", "gemma-4-26b-a4b-it").unwrap();
        assert_eq!(r2.last_action, "unload");
        assert_eq!(r2.last_action_at, 250.5);
        assert_eq!(r2.last_error.as_deref(), Some("HTTP 409"));
    }

    #[test]
    fn warm_reconcile_decision_matrix() {
        let warm_dec = WarmScheduleDecision {
            node_name: "dgx".into(),
            model_id: "gemma-4-26b-a4b-it".into(),
            enabled: true,
            is_warm: true,
            cold_idle_timeout_sec: 300,
            unload_on_cold: true,
            local_day: "mon".into(),
            local_hhmm: "09:00".into(),
        };
        let cold_dec = WarmScheduleDecision {
            is_warm: false,
            ..warm_dec.clone()
        };
        let unloaded = serde_json::json!({"state": "unloaded", "engine_loaded": false, "active_requests": 0, "pin": false, "idle_seconds": 0.0});
        let ready_fresh = serde_json::json!({"state": "ready", "engine_loaded": true, "active_requests": 0, "pin": false, "idle_seconds": 120.0});
        let ready_stale = serde_json::json!({"state": "ready", "engine_loaded": true, "active_requests": 0, "pin": false, "idle_seconds": 305.0});
        let loading = serde_json::json!({"state": "loading", "engine_loaded": false, "active_requests": 0, "pin": false});
        let busy = serde_json::json!({"state": "ready", "engine_loaded": true, "active_requests": 2, "pin": false, "idle_seconds": 999.0});
        let pinned = serde_json::json!({"state": "ready", "engine_loaded": true, "active_requests": 0, "pin": true, "idle_seconds": 999.0});

        assert_eq!(decide_warm_reconcile_action(&warm_dec, Some(&unloaded)), Some(WarmReconcileAction::Warm));
        assert_eq!(decide_warm_reconcile_action(&warm_dec, Some(&ready_fresh)), None);
        assert_eq!(decide_warm_reconcile_action(&warm_dec, Some(&loading)), None);
        // Immediate unload on cold
        assert_eq!(decide_warm_reconcile_action(&cold_dec, Some(&ready_fresh)), Some(WarmReconcileAction::Unload));
        assert_eq!(decide_warm_reconcile_action(&cold_dec, Some(&busy)), None);
        assert_eq!(decide_warm_reconcile_action(&cold_dec, Some(&pinned)), None);
        // Disabled schedule must never warm or unload
        let disabled = WarmScheduleDecision { enabled: false, ..cold_dec.clone() };
        assert_eq!(decide_warm_reconcile_action(&disabled, Some(&ready_stale)), None);
        // Cold with unload_on_cold=false honors cold_idle_timeout_sec
        let cold_timeout = WarmScheduleDecision { unload_on_cold: false, cold_idle_timeout_sec: 300, ..cold_dec.clone() };
        assert_eq!(decide_warm_reconcile_action(&cold_timeout, Some(&ready_fresh)), None);
        assert_eq!(decide_warm_reconcile_action(&cold_timeout, Some(&ready_stale)), Some(WarmReconcileAction::Unload));
        // Cold with unload_on_cold=false and timeout=0 stays loaded
        let cold_never = WarmScheduleDecision { unload_on_cold: false, cold_idle_timeout_sec: 0, ..cold_dec };
        assert_eq!(decide_warm_reconcile_action(&cold_never, Some(&ready_stale)), None);
        assert_eq!(decide_warm_reconcile_action(&warm_dec, None), None);
    }

    #[test]
    fn warm_schedule_evaluation_utc_plus_7() {
        let sched = WarmScheduleRecord {
            node_name: "worker-a".into(),
            model_id: "qwen4-35b-a3b".into(),
            enabled: true,
            timezone: "+07:00".into(),
            days_json: r#"["thu"]"#.into(),
            warm_start: "08:00".into(),
            warm_end: "20:00".into(),
            cold_idle_timeout_sec: 300,
            unload_on_cold: false,
            updated_at: 0.0,
        };
        // 1970-01-01 03:00 UTC == 1970-01-01 10:00 +07:00 (Thursday)
        let warm = evaluate_warm_schedules(&[sched.clone()], 3 * 3600);
        assert!(warm[0].is_warm);
        assert_eq!(warm[0].local_day, "thu");
        assert_eq!(warm[0].local_hhmm, "10:00");

        // 1970-01-01 15:00 UTC == 22:00 +07:00 -> cold
        let cold = evaluate_warm_schedules(&[sched], 15 * 3600);
        assert!(!cold[0].is_warm);
        assert_eq!(cold[0].local_hhmm, "22:00");
    }

    #[tokio::test]
    async fn per_model_capacity_prevents_small_node_oversubscription_on_burst_and_reclaims_on_release() {
        let model = "qwen4-35b-a3b";
        let cluster = ClusterState::with_serial_models("");
        let big_hb = json!({
            "url": "http://node-big.local:9001",
            "ready": true,
            "max_slots": 28,
            "free_slots": 28,
            "active_requests": 0,
            "models": [model, "embed"],
            "model_metadata": [
                {"id": model, "execution_slots": 24, "available_slots": 24, "active_requests": 0},
                {"id": "embed", "execution_slots": 4, "available_slots": 4, "active_requests": 0}
            ]
        });
        let small_hb = json!({
            "url": "http://node-small.local:9001",
            "ready": true,
            "max_slots": 3,
            "free_slots": 3,
            "active_requests": 0,
            "models": [model, "embed"],
            "model_metadata": [
                {"id": model, "execution_slots": 1, "available_slots": 1, "active_requests": 0},
                {"id": "embed", "execution_slots": 2, "available_slots": 2, "active_requests": 0}
            ]
        });
        cluster.apply_heartbeat("node-big", &big_hb, 1.0);
        cluster.apply_heartbeat("node-small", &small_hb, 1.0);

        // 4 simultaneous qwen4 reservations must never over-subscribe node-small (max_slots=1).
        let mut leases = Vec::new();
        for i in 0..4 {
            let (node, lease) = cluster
                .reserve(model, None, &[], None, &[])
                .await
                .unwrap();
            // Even a stale heartbeat claiming 0 active / 1 available must not clear gateway reservations.
            if i == 1 {
                cluster.apply_heartbeat("node-small", &small_hb, 2.0);
            }
            leases.push((node.name, lease));
        }

        let small_count = leases.iter().filter(|(n, _)| n == "node-small").count();
        let big_count = leases.iter().filter(|(n, _)| n == "node-big").count();
        assert!(small_count <= 1, "node-small over-subscribed: {small_count}");
        assert!(big_count >= 3, "node-big under-utilized: {big_count}");
        assert_eq!(small_count + big_count, 4);

        // With node-small saturated for qwen4 (1/1) and node-big at 3/24, next qwen4 must still route to node-big.
        let (fifth_node, fifth_lease) = cluster
            .reserve(model, None, &[], None, &[])
            .await
            .unwrap();
        assert_eq!(fifth_node.name, "node-big");

        // Release node-small's qwen4 lease -> node-small becomes eligible again (0/1 < 4/24).
        let small_pos = leases.iter().position(|(n, _)| n == "node-small").unwrap();
        leases.remove(small_pos);
        let (reclaimed_node, reclaimed_lease) = cluster
            .reserve(model, None, &[], None, &[])
            .await
            .unwrap();
        assert_eq!(reclaimed_node.name, "node-small");

        drop(reclaimed_lease);
        drop(fifth_lease);
        drop(leases);
        assert_eq!(cluster.status().total_active_requests, 0);
        assert_eq!(
            cluster
                .inner
                .read()
                .unwrap()
                .serial
                .model_in_flight("http://node-small.local:9001", model),
            0
        );
        assert_eq!(
            cluster
                .inner
                .read()
                .unwrap()
                .serial
                .model_in_flight("http://node-big.local:9001", model),
            0
        );
    }

    #[tokio::test]
    async fn per_model_in_flight_is_isolated_across_models_on_same_node() {
        let cluster = ClusterState::with_serial_models("");
        cluster.apply_heartbeat(
            "node-small",
            &json!({
                "url": "http://node-small.local:9001",
                "ready": true,
                "max_slots": 3,
                "free_slots": 3,
                "active_requests": 0,
                "models": ["qwen4-35b-a3b", "embed"],
                "model_metadata": [
                    {"id": "qwen4-35b-a3b", "max_slots": 1},
                    {"id": "embed", "max_slots": 2}
                ]
            }),
            1.0,
        );
        cluster.apply_heartbeat(
            "node-big",
            &json!({
                "url": "http://node-big.local:9001",
                "ready": true,
                "max_slots": 28,
                "free_slots": 28,
                "active_requests": 0,
                "models": ["qwen4-35b-a3b", "embed"],
                "model_metadata": [
                    {"id": "qwen4-35b-a3b", "max_slots": 24},
                    {"id": "embed", "max_slots": 4}
                ]
            }),
            1.0,
        );

        // Hold 1 embed lease on node-big and 1 qwen4 lease on node-big; node-small still has 1 free qwen4 slot
        // even if node-small is busy with embed.
        let (_n1, l1) = cluster.reserve("embed", None, &[], None, &[]).await.unwrap();
        let (_n2, l2) = cluster.reserve("embed", None, &[], None, &[]).await.unwrap();
        let (q1, ql1) = cluster
            .reserve("qwen4-35b-a3b", None, &[], None, &[])
            .await
            .unwrap();
        let (q2, ql2) = cluster
            .reserve("qwen4-35b-a3b", None, &[], None, &[])
            .await
            .unwrap();
        assert_eq!(q1.name, "node-big");
        assert_eq!(q2.name, "node-small");
        // Now node-small qwen4 is 1/1; 3rd qwen4 must go to node-big.
        let (q3, ql3) = cluster
            .reserve("qwen4-35b-a3b", None, &[], None, &[])
            .await
            .unwrap();
        assert_eq!(q3.name, "node-big");
        drop((l1, l2, ql1, ql2, ql3));
    }

    #[test]
    fn select_node_for_context_prefers_larger_max_seq_node() {
        let model = "qwen4-35b-a3b";
        let cluster = ClusterState::with_serial_models("");
        cluster.apply_heartbeat(
            "node-small",
            &json!({
                "url": "http://node-small.local:8989",
                "ready": true,
                "max_slots": 8,
                "free_slots": 8,
                "models": [model],
                "model_metadata": [{"id": model, "max_slots": 8, "max_seq": 27376, "context_window": 27376}]
            }),
            1.0,
        );
        cluster.apply_heartbeat(
            "node-big",
            &json!({
                "url": "http://node-big.local:8989",
                "ready": true,
                "max_slots": 32,
                "free_slots": 32,
                "models": [model],
                "model_metadata": [{"id": model, "max_slots": 32, "max_seq": 131072, "context_window": 131072}]
            }),
            1.0,
        );

        // Prompt > 27,376 tokens must never select node-small.
        for _ in 0..8 {
            let picked = cluster
                .select_node_for_context(Some(model), None, &[], 35_000)
                .unwrap();
            assert_eq!(picked.name, "node-big");
        }
        // Prompt exceeding all nodes still routes to the largest-context node.
        let overflow = cluster
            .select_node_for_context(Some(model), None, &[], 200_000)
            .unwrap();
        assert_eq!(overflow.name, "node-big");
    }

    #[test]
    fn select_node_for_request_filters_vision_capable_nodes() {
        let model = "qwen4-35b-a3b";
        let cluster = ClusterState::new(&[], &[]);
        {
            let mut inner = cluster.inner.write().unwrap();
            let mut ftc = ClusterNode::from_url("node-a".into(), "http://192.0.2.11:8989".into(), "worker");
            ftc.ready = true;
            ftc.healthy = true;
            ftc.models = vec![model.into()];
            ftc.model_metadata.insert(
                model.into(),
                serde_json::json!({"max_seq": 27376, "supports_vision": false}),
            );
            let mut dgx = ClusterNode::from_url("node-b".into(), "http://192.0.2.12:8989".into(), "worker");
            dgx.ready = true;
            dgx.healthy = true;
            dgx.models = vec![model.into()];
            dgx.model_metadata.insert(
                model.into(),
                serde_json::json!({"max_seq": 262144, "supports_vision": true}),
            );
            inner.nodes.insert("node-a".into(), ftc);
            inner.nodes.insert("node-b".into(), dgx);
        }
        let chosen = cluster
            .select_node_for_request(Some(model), None, &[], 0, true)
            .expect("vision-capable node must be selected");
        assert_eq!(chosen.name, "node-b");

        // Excluding node-b must return None rather than routing vision to text-only node-a
        let none = cluster.select_node_for_request(
            Some(model),
            None,
            &["node-b".to_string()],
            0,
            true,
        );
        assert!(none.is_none());
    }

    #[tokio::test]
    async fn warm_followup_stays_sticky_to_busy_warm_node_instead_of_escaping_to_cold_node() {
        let model = "qwen4-35b-a3b";
        let cluster = ClusterState::with_serial_models("");
        cluster.set_session_config(SessionConfig {
            ttl: Duration::from_secs(300),
            max_active_sessions: 4,
            queue_timeout: Duration::from_millis(60),
            ..SessionConfig::default()
        });
        for name in ["node-a", "node-b"] {
            cluster.apply_heartbeat(
                name,
                &json!({
                    "url": format!("http://{name}.local:9001"),
                    "ready": true,
                    "max_slots": 1,
                    "free_slots": 1,
                    "active_requests": 0,
                    "models": [model],
                    "model_metadata": [{"id": model, "execution_slots": 1, "available_slots": 1, "active_requests": 0}]
                }),
                1.0,
            );
        }

        let prompt_u1 = br#"{"messages":[{"role":"user","content":"session-u1-prefix"}]}"#;
        let prompt_u1_turn2 = br#"{"messages":[{"role":"user","content":"session-u1-prefix"},{"role":"assistant","content":"ok"},{"role":"user","content":"next"}]}"#;
        let prompt_u2 = br#"{"messages":[{"role":"user","content":"session-u2-prefix"}]}"#;

        // Turn 1 for u1 lands on one node and warms it.
        let (warm_node, mut l1) = cluster
            .reserve(model, None, &[], Some(("u1", 0)), prompt_u1)
            .await
            .unwrap();
        l1.success();
        drop(l1);

        // Occupy the warm node's only slot with u1 (or an anonymous request) while the other node stays cold & idle.
        let (busy_node, busy_lease) = cluster
            .reserve(model, None, &[], Some(("u1", 0)), prompt_u1)
            .await
            .unwrap();
        assert_eq!(busy_node.name, warm_node.name);

        // Another warm follow-up for u1 MUST NOT escape to the cold idle node while warm_node is healthy & busy.
        let err = cluster
            .reserve(model, None, &[], Some(("u1", 0)), prompt_u1_turn2)
            .await
            .err()
            .expect("warm follow-up must shed with Full instead of escaping to cold node");
        assert_eq!(err, DispatchError::Full);

        // Cold new session u2 still load-balances normally onto the idle cold node!
        let (cold_node, cold_lease) = cluster
            .reserve(model, None, &[], Some(("u2", 0)), prompt_u2)
            .await
            .unwrap();
        assert_ne!(cold_node.name, warm_node.name);

        // If the busy slot on warm_node frees within queue_timeout, u1's queued follow-up wakes and lands on warm_node.
        let c_clone = cluster.clone();
        let waiter = tokio::spawn(async move {
            c_clone
                .reserve(model, None, &[], Some(("u1", 0)), prompt_u1_turn2)
                .await
        });
        tokio::time::sleep(Duration::from_millis(15)).await;
        drop(busy_lease);
        let (woken_node, woken_lease) = waiter.await.unwrap().unwrap();
        assert_eq!(woken_node.name, warm_node.name);
        drop((woken_lease, cold_lease));
    }

    #[tokio::test]
    async fn warm_followup_fails_over_when_warm_node_is_unhealthy_or_draining() {
        let model = "qwen4-35b-a3b";
        let cluster = ClusterState::with_serial_models("");
        cluster.set_session_config(SessionConfig {
            ttl: Duration::from_secs(300),
            max_active_sessions: 4,
            queue_timeout: Duration::from_millis(30),
            ..SessionConfig::default()
        });
        for name in ["node-a", "node-b"] {
            cluster.apply_heartbeat(
                name,
                &json!({
                    "url": format!("http://{name}.local:9001"),
                    "ready": true,
                    "max_slots": 2,
                    "free_slots": 2,
                    "active_requests": 0,
                    "models": [model],
                    "model_metadata": [{"id": model, "execution_slots": 2, "available_slots": 2, "active_requests": 0}]
                }),
                1.0,
            );
        }

        let prompt = br#"{"messages":[{"role":"user","content":"failover-session"}]}"#;
        let (first, mut l1) = cluster
            .reserve(model, None, &[], Some(("u1", 0)), prompt)
            .await
            .unwrap();
        l1.success();
        drop(l1);

        // Drain the warm node -> warm follow-up must fail over to the healthy peer.
        cluster
            .update_node_fields(&first.name, &json!({"draining": true}))
            .unwrap();
        let (second, mut l2) = cluster
            .reserve(model, None, &[], Some(("u1", 0)), prompt)
            .await
            .unwrap();
        assert_ne!(second.name, first.name);
        l2.success();
        drop(l2);

        // Undrain first, mark second unhealthy -> follow-up fails over back to first.
        cluster
            .update_node_fields(&first.name, &json!({"draining": false}))
            .unwrap();
        cluster.apply_heartbeat(&second.name, &json!({"ready": false}), 2.0);
        let (third, l3) = cluster
            .reserve(model, None, &[], Some(("u1", 0)), prompt)
            .await
            .unwrap();
        assert_eq!(third.name, first.name);
        drop(l3);
    }

    #[tokio::test]
    async fn session_cap_evicts_oldest_idle_session_while_protecting_in_flight_sessions() {
        let model = "qwen4-35b-a3b";
        let cluster = ClusterState::with_serial_models("");
        cluster.set_session_config(SessionConfig {
            ttl: Duration::from_secs(300),
            max_active_sessions: 2,
            queue_timeout: Duration::from_millis(25),
            ..SessionConfig::default()
        });
        cluster.apply_heartbeat(
            "node-a",
            &json!({
                "url": "http://node-a.local:9001",
                "ready": true,
                "max_slots": 8,
                "free_slots": 8,
                "active_requests": 0,
                "models": [model],
                "model_metadata": [{"id": model, "execution_slots": 8, "available_slots": 8, "active_requests": 0}]
            }),
            1.0,
        );

        let p1 = br#"{"messages":[{"role":"user","content":"session-1"}]}"#;
        let p2 = br#"{"messages":[{"role":"user","content":"session-2"}]}"#;
        let p3 = br#"{"messages":[{"role":"user","content":"session-3"}]}"#;

        // Admit 2 distinct sessions (reaching cap n* = 2); drop their leases so both are idle.
        let (n1, mut l1) = cluster.reserve(model, None, &[], Some(("u1", 0)), p1).await.unwrap();
        assert_eq!(n1.name, "node-a");
        l1.success();
        drop(l1);

        let (n2, mut l2) = cluster.reserve(model, None, &[], Some(("u2", 0)), p2).await.unwrap();
        assert_eq!(n2.name, "node-a");
        l2.success();
        drop(l2);

        // With execution slots free and both sessions idle (in_flight == 0), a 3rd new session
        // evicts the oldest idle session (u1) and is admitted instead of failing with Full.
        let (n3, mut l3) = cluster
            .reserve(model, None, &[], Some(("u3", 0)), p3)
            .await
            .expect("new session should evict oldest idle session when slots are free");
        assert_eq!(n3.name, "node-a");
        l3.success();
        drop(l3);

        let snap = cluster.session_metrics_snapshot();
        assert_eq!(snap.len(), 1);
        assert_eq!(snap[0].active_sessions, 2);
        assert!(!snap[0].overload_paused);

        // Hold both remaining warm sessions (u2 and u3) actively in_flight > 0.
        let (n2_turn2, mut l2_turn2) = cluster
            .reserve(model, None, &[], Some(("u2", 0)), p2)
            .await
            .unwrap();
        assert_eq!(n2_turn2.name, "node-a");
        let (n3_turn2, mut l3_turn2) = cluster
            .reserve(model, None, &[], Some(("u3", 0)), p3)
            .await
            .unwrap();
        assert_eq!(n3_turn2.name, "node-a");

        // When all cap sessions are actively in_flight > 0, a new session is still rejected with Full.
        let err = cluster
            .reserve(model, None, &[], Some(("u1", 0)), p1)
            .await
            .err()
            .expect("new session must be rejected when all cap sessions are in_flight");
        assert_eq!(err, DispatchError::Full);

        l2_turn2.success();
        l3_turn2.success();
        drop((l2_turn2, l3_turn2));
    }

    #[tokio::test]
    async fn hit_rate_collapse_guard_pauses_new_sessions_and_auto_releases_on_recovery_or_drain() {
        let model = "qwen4-35b-a3b";
        let cluster = ClusterState::with_serial_models("");
        cluster.set_session_config(SessionConfig {
            ttl: Duration::from_secs(300),
            max_active_sessions: 8,
            queue_timeout: Duration::from_millis(20),
            hit_rate_threshold: 0.30,
            hit_rate_min_samples: 4,
            hit_rate_window_size: 8,
            hit_rate_window_ttl: Duration::from_secs(60),
            idle_evict_min_age: Duration::from_secs(0),
        });
        cluster.apply_heartbeat(
            "node-a",
            &json!({
                "url": "http://node-a.local:9001",
                "ready": true,
                "max_slots": 8,
                "free_slots": 8,
                "active_requests": 0,
                "models": [model],
                "model_metadata": [{"id": model, "execution_slots": 8, "available_slots": 8, "active_requests": 0}]
            }),
            1.0,
        );

        let p1 = br#"{"messages":[{"role":"user","content":"s1"}]}"#;
        let p2 = br#"{"messages":[{"role":"user","content":"s2"}]}"#;
        let p3 = br#"{"messages":[{"role":"user","content":"s3"}]}"#;
        let p4 = br#"{"messages":[{"role":"user","content":"s4"}]}"#;

        // Warm 2 active sessions (active_sessions = 2 < cap 8).
        for (u, p) in [("u1", p1.as_slice()), ("u2", p2.as_slice())] {
            let (_n, mut l) = cluster.reserve(model, None, &[], Some((u, 0)), p).await.unwrap();
            l.success();
            drop(l);
        }

        // Feed 4 follow-up turns with collapsed prefix cache hit ratio (10% < 30%).
        for _ in 0..4 {
            cluster.record_prefix_cache_usage("node-a", model, 1000, 100);
        }

        let snap = cluster.session_metrics_snapshot();
        assert!(snap[0].overload_paused, "overload pause gate must engage on hit-rate collapse");
        assert!(snap[0].prefix_hit_ratio.unwrap() < 0.30);

        // Brand-new session u3 is paused/shed even though active_sessions (2) < cap (8).
        assert_eq!(
            cluster.reserve(model, None, &[], Some(("u3", 0)), p3).await.err(),
            Some(DispatchError::Full)
        );

        // Already-active warm session u1 is STILL admitted so it can finish and free KV!
        let (warm, mut warm_lease) = cluster
            .reserve(model, None, &[], Some(("u1", 0)), p1)
            .await
            .unwrap();
        assert_eq!(warm.name, "node-a");
        warm_lease.success();
        // Record high cache hits via the follow-up lease to recover rolling hit ratio >= 0.30.
        for _ in 0..6 {
            warm_lease.observe_prefix_usage(1000, 950);
        }
        drop(warm_lease);

        let recovered = cluster.session_metrics_snapshot();
        assert!(!recovered[0].overload_paused, "gate must auto-release when hit ratio recovers");
        assert!(recovered[0].prefix_hit_ratio.unwrap() >= 0.30);

        // New session u3 is admitted again!
        let (_n3, mut l3) = cluster.reserve(model, None, &[], Some(("u3", 0)), p3).await.unwrap();
        l3.success();
        drop(l3);

        // Re-trigger collapse, then verify auto-release when active sessions drain.
        for _ in 0..8 {
            cluster.record_prefix_cache_usage("node-a", model, 1000, 50);
        }
        assert!(cluster.session_metrics_snapshot()[0].overload_paused);
        assert_eq!(
            cluster.reserve(model, None, &[], Some(("u4", 0)), p4).await.err(),
            Some(DispatchError::Full)
        );
        // Simulate idle sessions draining/expiring.
        cluster.inner.write().unwrap().sessions.clear_idle_sessions(
            "node-a",
            model,
            0.0,
            std::time::Instant::now(),
        );
        assert!(!cluster.session_metrics_snapshot()[0].overload_paused);
        let (_n4, l4) = cluster.reserve(model, None, &[], Some(("u4", 0)), p4).await.unwrap();
        drop(l4);
    }


    #[test]
    fn warm_reconcile_suppression_and_node_guards() {
        let cluster = ClusterState::new(&[], &[]);
        assert!(!cluster.is_warm_suppressed("dgx", "gemma-4-26b-a4b-it"));
        cluster.suppress_warm_reconcile("dgx", "gemma-4-26b-a4b-it");
        assert!(cluster.is_warm_suppressed("dgx", "gemma-4-26b-a4b-it"));
        cluster.clear_warm_suppression("dgx", "gemma-4-26b-a4b-it");
        assert!(!cluster.is_warm_suppressed("dgx", "gemma-4-26b-a4b-it"));

        let mut node = ClusterNode::from_url("dgx".into(), "http://127.0.0.1:8989".into(), "decode");
        node.max_memory_gib = Some(105.0);
        node.model_metadata.insert(
            "gemma-4-26b-a4b-it".into(),
            json!({"state": "unloaded", "engine_loaded": false, "estimated_memory_gib": 49.7}),
        );
        node.model_metadata.insert(
            "muse-glimmer-1.5".into(),
            json!({"state": "loading", "engine_loaded": false, "estimated_memory_gib": 47.45}),
        );
        assert!(node_has_transitioning_model(&node));
        assert!(node_has_memory_for_warm(&node, "gemma-4-26b-a4b-it"));

        node.model_metadata.insert(
            "qwen4-35b-a3b".into(),
            json!({"state": "ready", "engine_loaded": true, "estimated_memory_gib": 97.7}),
        );
        node.model_metadata.insert(
            "muse-glimmer-1.5".into(),
            json!({"state": "unloaded", "engine_loaded": false, "estimated_memory_gib": 47.45}),
        );
        assert!(!node_has_transitioning_model(&node));
        assert!(!node_has_memory_for_warm(&node, "gemma-4-26b-a4b-it"));
    }

    #[test]
    fn circuit_breaker_opens_blocks_and_recovers() {
        let cluster = ClusterState::new(&["http://127.0.0.1:18989".into()], &[]);
        cluster.record_upstream_error("worker-0", "502".into(), 1000.0);
        cluster.record_upstream_error("worker-0", "502".into(), 1001.0);
        assert!(!cluster.get_node("worker-0").unwrap().is_circuit_open(1001.5));

        cluster.record_upstream_error("worker-0", "502".into(), 1002.0);
        let n = cluster.get_node("worker-0").unwrap();
        assert!(n.is_circuit_open(1010.0));
        assert!(!n.is_circuit_open(1035.0));

        cluster.record_upstream_success("worker-0");
        let n2 = cluster.get_node("worker-0").unwrap();
        assert_eq!(n2.consecutive_failures, 0);
        assert!(!n2.is_circuit_open(1010.0));
    }

    #[test]
    fn fallback_selection_matches_primary_at_two_upstream_5xx_failures() {
        let cluster = ClusterState::new(&["http://127.0.0.1:18989".into()], &[]);
        cluster.inner.write().unwrap().routing_groups.insert(
            "grp".into(),
            RoutingGroupState {
                name: "grp".into(),
                members: vec!["missing".into()],
                strategy: "priority".into(),
                description: String::new(),
            },
        );

        let now = unix_now_f64();
        cluster.record_upstream_error("worker-0", "502".into(), now);
        cluster.record_upstream_error("worker-0", "502".into(), now + 0.1);
        let n = cluster.get_node("worker-0").unwrap();
        assert_eq!(n.consecutive_failures, 2);
        assert!(n.healthy);
        assert!(!n.is_circuit_open(now + 0.2));

        assert_eq!(
            cluster.select_node(None, None, &[]).map(|n| n.name),
            Some("worker-0".into())
        );
        assert_eq!(
            cluster.select_node(None, Some("grp"), &[]).map(|n| n.name),
            Some("worker-0".into())
        );

        cluster.record_upstream_error("worker-0", "502".into(), now + 0.2);
        assert!(cluster.select_node(None, None, &[]).is_none());
        assert!(cluster.select_node(None, Some("grp"), &[]).is_none());
    }

    #[test]
    fn select_node_keeps_warm_node_over_cold_when_warm_has_stale_zero_free_slots() {
        let cluster = ClusterState::new(&["http://dgx:8989".into(), "http://ftc:8989".into()], &[]);
        let model = "qwen4-35b-a3b";
        let mut dgx_meta = BTreeMap::new();
        dgx_meta.insert(
            model.to_string(),
            serde_json::json!({
                "id": model,
                "engine_loaded": true,
                "execution_slots": 8,
                "available_slots": 0,
                "active_requests": 8
            }),
        );
        let mut ftc_meta = BTreeMap::new();
        ftc_meta.insert(
            model.to_string(),
            serde_json::json!({
                "id": model,
                "engine_loaded": false,
                "execution_slots": 8,
                "available_slots": 8,
                "active_requests": 0
            }),
        );
        {
            let mut inner = cluster.inner.write().unwrap();
            let dgx = inner.nodes.get_mut("worker-0").unwrap();
            dgx.healthy = true;
            dgx.models = vec![model.into()];
            dgx.model_metadata = dgx_meta;
            let ftc = inner.nodes.get_mut("worker-1").unwrap();
            ftc.healthy = true;
            ftc.models = vec![model.into()];
            ftc.model_metadata = ftc_meta;
        }
        assert_eq!(
            cluster.select_node(Some(model), None, &[]).map(|n| n.name),
            Some("worker-0".into())
        );
    }

    #[test]
    fn select_node_sheds_from_full_warm_node_to_free_warm_node() {
        let cluster = ClusterState::new(&["http://dgx-a:8989".into(), "http://dgx-b:8989".into()], &[]);
        let model = "qwen4-35b-a3b";
        {
            let mut inner = cluster.inner.write().unwrap();
            let a = inner.nodes.get_mut("worker-0").unwrap();
            a.healthy = true;
            a.models = vec![model.into()];
            a.model_metadata.insert(
                model.into(),
                serde_json::json!({
                    "id": model,
                    "engine_loaded": true,
                    "execution_slots": 8,
                    "available_slots": 0,
                    "active_requests": 8
                }),
            );
            let b = inner.nodes.get_mut("worker-1").unwrap();
            b.healthy = true;
            b.models = vec![model.into()];
            b.model_metadata.insert(
                model.into(),
                serde_json::json!({
                    "id": model,
                    "engine_loaded": true,
                    "execution_slots": 8,
                    "available_slots": 8,
                    "active_requests": 0
                }),
            );
        }
        assert_eq!(
            cluster.select_node(Some(model), None, &[]).map(|n| n.name),
            Some("worker-1".into())
        );
    }

    #[tokio::test]
    async fn lease_drop_decays_model_metadata_active_requests_and_available_slots() {
        let cluster = ClusterState::new(&["http://dgx:8989".into()], &[]);
        let model = "qwen4-35b-a3b";
        {
            let mut inner = cluster.inner.write().unwrap();
            let dgx = inner.nodes.get_mut("worker-0").unwrap();
            dgx.healthy = true;
            dgx.models = vec![model.into()];
            dgx.model_metadata.insert(
                model.into(),
                serde_json::json!({
                    "id": model,
                    "engine_loaded": true,
                    "execution_slots": 8,
                    "available_slots": 8,
                    "active_requests": 0
                }),
            );
        }
        let (_node, lease) = cluster
            .reserve(model, None, &[], None, b"{}")
            .await
            .expect("reserve");
        {
            let mut inner = cluster.inner.write().unwrap();
            let dgx = inner.nodes.get_mut("worker-0").unwrap();
            dgx.model_metadata.insert(
                model.into(),
                serde_json::json!({
                    "id": model,
                    "engine_loaded": true,
                    "execution_slots": 8,
                    "available_slots": 7,
                    "active_requests": 1
                }),
            );
        }
        drop(lease);
        let dgx = cluster.get_node("worker-0").unwrap();
        let meta = dgx.model_metadata.get(model).unwrap();
        assert_eq!(meta["active_requests"].as_u64(), Some(0));
        assert_eq!(meta["available_slots"].as_u64(), Some(8));
        assert_eq!(dgx.model_free_slots(model, 0, 0), 8);
    }
}
