use super::{ClusterInner, ClusterNode, ClusterState, RoutingGroupState};
use serde_json::Value;
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{BuildHasher, Hash, Hasher, RandomState};
use std::sync::{atomic::Ordering, Arc, LockResult, Mutex, OnceLock, RwLockWriteGuard};
use std::time::{Duration, Instant};

const QWEN4: &str = "qwen4-35b-a3b";
const MAX_PENDING: usize = 64;
const FIFO_AFTER: u64 = 16;
const MAX_HINTS: usize = 256;
const HINT_TTL: Duration = Duration::from_secs(300);
const MAX_SHADOW_TRACE: usize = 32;
// Shadow scoring only ranks available peers. It never changes the live pick.
const DEFAULT_SERVICE_MS: f64 = 1_000.0;
const SERVICE_EWMA_ALPHA: f64 = 0.3;
const BATCH_STEP_COST: f64 = 0.05;
const WARM_SERVICE_FACTOR: f64 = 0.6;

pub(super) fn parse_wait(raw: &str) -> Duration {
    let secs = raw
        .trim()
        .parse::<u64>()
        .ok()
        .filter(|v| (1..=3600).contains(v));
    Duration::from_secs(secs.unwrap_or(120))
}

pub(super) fn parse_shadow(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

pub(super) fn parse_models(value: &str) -> HashSet<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

// Explicit `X-Zako-Session-Id` header affinity hash (takes precedence over prompt_cache_key & leading bytes).
pub(crate) fn session_hash(user: &str, model: &str, session_id: &str) -> Option<u64> {
    let sid = session_id.trim();
    if sid.is_empty() {
        return None;
    }
    static KEY: OnceLock<RandomState> = OnceLock::new();
    let mut hash = KEY.get_or_init(RandomState::new).build_hasher();
    ("x-zako-session-id", user, model, sid).hash(&mut hash);
    Some(hash.finish())
}

pub(crate) fn affinity_key(
    user: &str,
    model: &str,
    session_id: Option<&str>,
    body: &[u8],
    parsed: Option<&Value>,
) -> Option<u64> {
    if let Some(sid) = session_id {
        if let Some(h) = session_hash(user, model, sid) {
            return Some(h);
        }
    }
    match parsed {
        Some(val) => prefix_from_value(user, model, val),
        None => prefix(user, model, body),
    }
}

// Hash only a stable leading portion of the normalized request. No anonymous affinity.
fn prefix(user: &str, model: &str, body: &[u8]) -> Option<u64> {
    if user.is_empty() || body.is_empty() {
        return None;
    }
    let payload: Value = serde_json::from_slice(body).ok()?;
    prefix_from_value(user, model, &payload)
}

pub(crate) fn prefix_from_value(user: &str, model: &str, payload: &Value) -> Option<u64> {
    if user.is_empty() {
        return None;
    }
    static KEY: OnceLock<RandomState> = OnceLock::new();
    let mut hash = KEY.get_or_init(RandomState::new).build_hasher();
    (user, model).hash(&mut hash);
    if let Some(cache_key) = payload
        .get("prompt_cache_key")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        ("prompt_cache_key", cache_key).hash(&mut hash);
        return Some(hash.finish());
    }
    let mut remaining = 512;
    if let Some(prompt) = payload["prompt"].as_str() {
        if prompt.is_empty() {
            return None;
        }
        hash.write(&prompt.as_bytes()[..prompt.len().min(remaining)]);
    } else {
        for message in payload["messages"].as_array()? {
            let role = message["role"].as_str()?;
            let text = message["content"].as_str()?;
            role.hash(&mut hash);
            let n = text.len().min(remaining);
            text.as_bytes()[..n].hash(&mut hash);
            remaining -= n;
            if remaining == 0 || role == "user" {
                break;
            }
        }
        if remaining == 512 {
            return None;
        }
    }
    Some(hash.finish())
}

#[derive(Debug)]
struct Waiter {
    user: String,
    limit: i64,
    model: String,
    requested: String,
    group: Option<String>,
    exclude: Vec<String>,
    arrival: u64,
    min_context_tokens: u64,
    require_vision: bool,
    require_audio: bool,
}

// Locally observed service time per endpoint. No prompt or user data is retained.
#[derive(Debug, Clone, Copy, Default)]
struct ServiceSample {
    mean_ms: f64,
    samples: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct ShadowScore {
    pub(super) node: String,
    pub(super) predicted_finish_ms: f64,
    pub(super) warm: bool,
}

// Bounded decision trace: node names and estimates only. Prompt text, affinity
// keys and user identities are never retained.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ShadowTrace {
    pub(super) actual: String,
    pub(super) fastest: Option<String>,
    pub(super) actual_ms: f64,
    pub(super) fastest_ms: Option<f64>,
    pub(super) tied: bool,
    pub(super) eligible: usize,
}

#[derive(Debug, Default)]
pub(super) struct Dispatcher {
    // Endpoint identity survives a bootstrap node being renamed by its first heartbeat.
    active: HashMap<String, Vec<Arc<Waiter>>>,
    ordinary: HashMap<String, usize>,
    ordinary_models: HashMap<String, HashMap<String, usize>>,
    pending: Vec<Arc<Waiter>>,
    served: VecDeque<String>,
    turn: u64,
    hints: VecDeque<(u64, String, Instant)>,
    shadow: bool,
    observed: HashMap<String, ServiceSample>,
    shadow_last: Mutex<Option<Vec<ShadowScore>>>,
    shadow_trace: Mutex<VecDeque<ShadowTrace>>,
}

impl Dispatcher {
    pub(super) fn with_shadow(shadow: bool) -> Self {
        Self {
            shadow,
            ..Self::default()
        }
    }

    fn observe(&mut self, url: &str, elapsed_ms: f64) {
        if !elapsed_ms.is_finite() || elapsed_ms <= 0.0 {
            return;
        }
        let sample = self.observed.entry(url.to_owned()).or_default();
        sample.mean_ms = if sample.samples == 0 {
            elapsed_ms
        } else {
            sample.mean_ms + SERVICE_EWMA_ALPHA * (elapsed_ms - sample.mean_ms)
        };
        sample.samples = sample.samples.saturating_add(1);
    }

    // Expected milliseconds until this request finishes on `node`, from the
    // observed queue, load penalty, batch cost and prefix warmth.
    fn predict_finish_ms(&self, node: &ClusterNode, leases: usize, warm: bool) -> f64 {
        let service_ms = self
            .observed
            .get(&node.base_url)
            .filter(|s| s.samples > 0)
            .map_or(DEFAULT_SERVICE_MS, |s| s.mean_ms.max(1.0));
        let concurrency = node.effective_concurrency().max(1) as f64;
        let queue = node.active_requests.max(leases) as f64;
        let step_ms = service_ms * (1.0 + queue * BATCH_STEP_COST);
        let own = if warm { WARM_SERVICE_FACTOR } else { 1.0 };
        ((queue + own) / concurrency) * step_ms * (1.0 + node.load_score())
    }

    pub(super) fn count(&self, url: &str) -> usize {
        self.active.get(url).map_or(0, Vec::len) + self.ordinary.get(url).copied().unwrap_or(0)
    }

    pub(super) fn model_in_flight(&self, url: &str, model_key: &str) -> usize {
        let serial = self.active.get(url).map_or(0, |leases| {
            leases
                .iter()
                .filter(|w| w.model.eq_ignore_ascii_case(model_key))
                .count()
        });
        let ordinary = self
            .ordinary_models
            .get(url)
            .and_then(|models| models.get(model_key))
            .copied()
            .unwrap_or(0);
        serial + ordinary
    }

    pub(super) fn holds_qwen(&self, url: &str) -> bool {
        self.active
            .get(url)
            .is_some_and(|leases| leases.iter().any(|w| w.model == QWEN4))
    }

    pub(super) fn available(&self, node: &ClusterNode, model: &str) -> bool {
        if node.free_slots == 0 || self.ordinary.contains_key(&node.base_url) {
            return false;
        }
        let Some(leases) = self.active.get(&node.base_url) else {
            return node.active_requests == 0;
        };
        model == QWEN4
            && leases.len() == 1
            && leases[0].model == model
            && node.active_requests == 1
            && node.gateway_active == 1
            && node.model_metadata.get(model).is_some_and(|meta| {
                meta["dispatch_concurrency"]
                    .as_u64()
                    .is_some_and(|n| n >= 2)
                    && meta["engine_loaded"] != false
                    && meta["ready"] != false
                    && !meta["track"]
                        .as_str()
                        .is_some_and(|t| t.eq_ignore_ascii_case("lamq14"))
                    && meta["supports_audio"] != true
                    && meta["supports_vision"] != true
            })
    }
}

impl ClusterNode {
    pub(super) fn advertises(&self, id: &str, requested: &str) -> bool {
        id.eq_ignore_ascii_case(requested)
            || self
                .model_metadata
                .get(id)
                .and_then(|meta| meta["aliases"].as_array())
                .is_some_and(|aliases| {
                    aliases
                        .iter()
                        .filter_map(Value::as_str)
                        .any(|a| a.eq_ignore_ascii_case(requested))
                })
    }
}

impl ClusterInner {
    fn group(&self, w: &Waiter) -> Option<&RoutingGroupState> {
        self.routing_groups
            .get(w.group.as_deref().unwrap_or(&w.model))
    }

    fn candidates<'a>(&'a self, w: &'a Waiter) -> impl Iterator<Item = &'a ClusterNode> {
        let group = self.group(w);
        self.nodes.values().filter(move |n| {
            !n.base_url.is_empty()
                && n.role != "prefill"
                && !n.hold
                && !n.draining
                && n.ready
                && n.healthy
                && n.models.contains(&w.model)
                && n.advertises(&w.model, &w.requested)
                && (!w.require_vision || n.model_supports_vision(&w.model))
                && (!w.require_audio || n.model_supports_audio(&w.model))
                && !w.exclude.contains(&n.name)
                && group.map_or(w.group.is_none(), |g| g.members.contains(&n.name))
        })
    }

    fn available<'a>(&'a self, w: &'a Waiter) -> impl Iterator<Item = &'a ClusterNode> {
        self.candidates(w)
            .filter(|n| self.serial.available(n, &w.model))
            .filter(|n| n.routable_with_leases(self.serial.count(&n.base_url)))
    }

    fn next(&self) -> Option<&Arc<Waiter>> {
        let d = &self.serial;
        d.pending
            .iter()
            .filter_map(|w| {
                let running = d
                    .active
                    .values()
                    .flatten()
                    .filter(|lease| lease.user == w.user)
                    .count();
                if (w.limit > 0 && running >= w.limit as usize)
                    || self.available(w).next().is_none()
                {
                    return None;
                }
                // Reserve periodic FIFO turns without letting an aged burst monopolize the pool.
                let rank = if d.turn.is_multiple_of(FIFO_AFTER)
                    && d.turn.saturating_sub(w.arrival) >= FIFO_AFTER
                {
                    (false, 0, 0)
                } else {
                    let recent = d
                        .served
                        .iter()
                        .position(|u| *u == w.user)
                        .map_or(0, |i| i + 1);
                    (true, running, recent)
                };
                Some((rank, w))
            })
            .min_by_key(|(rank, _)| *rank)
            .map(|(_, w)| w)
    }

    // Record, never route: the estimate is only kept for inspection while the
    // opt-in shadow flag is set. Priority order is left exactly as configured.
    fn record_shadow(
        &self,
        w: &Waiter,
        hint: Option<u64>,
        nodes: &[&ClusterNode],
        actual: &ClusterNode,
    ) {
        if !self.serial.shadow {
            *self.serial.shadow_last.lock().unwrap() = None;
            return;
        }
        let group = self.group(w);
        let hints_apply =
            !group.is_some_and(|g| matches!(g.strategy.as_str(), "priority" | "round_robin"));
        let warm_url = if hints_apply {
            hint.and_then(|key| {
                self.serial
                    .hints
                    .iter()
                    .rev()
                    .find(|(k, _, at)| *k == key && at.elapsed() < HINT_TTL)
                    .map(|(_, url, _)| url.as_str())
            })
        } else {
            None
        };
        let scores: Vec<ShadowScore> = nodes
            .iter()
            .map(|n| {
                let warm = warm_url == Some(n.base_url.as_str());
                ShadowScore {
                    node: n.name.clone(),
                    predicted_finish_ms: self.serial.predict_finish_ms(
                        n,
                        self.serial.count(&n.base_url),
                        warm,
                    ),
                    warm,
                }
            })
            .collect();
        // Priority tiers stay authoritative: compare only inside the tier the
        // live choice came from. Otherwise every eligible peer competes.
        let tier = group
            .filter(|g| g.strategy == "priority")
            .and_then(|g| g.members.iter().position(|name| name == &actual.name));
        let in_tier = |name: &str| match tier {
            Some(t) => group.is_some_and(|g| g.members.iter().position(|n| n == name) == Some(t)),
            None => true,
        };
        // min_by keeps the first of equal minima, so ties follow live order.
        let fastest = scores
            .iter()
            .filter(|s| in_tier(&s.node))
            .min_by(|x, y| x.predicted_finish_ms.total_cmp(&y.predicted_finish_ms));
        let fastest_ms = fastest.map(|s| s.predicted_finish_ms);
        let entry = ShadowTrace {
            actual: actual.name.clone(),
            fastest: fastest.map(|s| s.node.clone()),
            actual_ms: scores
                .iter()
                .find(|s| s.node == actual.name)
                .map_or(f64::INFINITY, |s| s.predicted_finish_ms),
            fastest_ms,
            tied: fastest_ms.is_some_and(|min| {
                scores
                    .iter()
                    .filter(|s| in_tier(&s.node) && s.predicted_finish_ms == min)
                    .count()
                    > 1
            }),
            eligible: scores.iter().filter(|s| in_tier(&s.node)).count(),
        };
        {
            let mut trace = self.serial.shadow_trace.lock().unwrap();
            if trace.len() == MAX_SHADOW_TRACE {
                trace.pop_front();
            }
            trace.push_back(entry);
        }
        *self.serial.shadow_last.lock().unwrap() = Some(scores);
    }

    fn choose(&self, w: &Waiter, hint: Option<u64>, cluster: &ClusterState) -> ClusterNode {
        let mut nodes: Vec<_> = self.available(w).collect();
        if w.min_context_tokens > 0 && nodes.len() > 1 {
            let fits = |n: &&ClusterNode| {
                n.model_max_seq(&w.model)
                    .map_or(true, |ctx| w.min_context_tokens < ctx)
            };
            if nodes.iter().any(fits) {
                nodes.retain(fits);
            } else if let Some(max_ctx) = nodes.iter().filter_map(|n| n.model_max_seq(&w.model)).max() {
                nodes.retain(|n| n.model_max_seq(&w.model).map_or(true, |ctx| ctx >= max_ctx));
            }
        }
        let group = self.group(w);
        if let Some(g) = group {
            nodes.sort_by_key(|n| g.members.iter().position(|name| name == &n.name));
        }
        let actual = if group.is_some_and(|g| g.strategy == "priority") {
            nodes[0].clone()
        } else {
            let cursor = cluster.rr_cursor.fetch_add(1, Ordering::Relaxed);
            let hinted = if group.is_some_and(|g| g.strategy == "round_robin") {
                None
            } else {
                hint.and_then(|key| {
                    self.serial
                        .hints
                        .iter()
                        .rev()
                        .find(|(k, _, at)| *k == key && at.elapsed() < HINT_TTL)
                        .and_then(|(_, url, _)| nodes.iter().find(|n| n.base_url == *url))
                        .copied()
                })
            };
            if let Some(warm) = hinted {
                warm.clone()
            } else {
                let mut pool_nodes = nodes.clone();
                if pool_nodes
                    .iter()
                    .any(|n| n.is_model_loaded(&w.model) == Some(true))
                {
                    pool_nodes.retain(|n| n.is_model_loaded(&w.model) == Some(true));
                }
                if pool_nodes.iter().any(|n| n.active_requests == 0) {
                    pool_nodes.retain(|n| n.active_requests == 0);
                }
                pool_nodes[cursor % pool_nodes.len()].clone()
            }
        };
        self.record_shadow(w, hint, &nodes, &actual);
        actual
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum DispatchError {
    Unavailable,
    Full,
    Timeout,
}

struct Ticket<'a> {
    cluster: &'a ClusterState,
    waiter: Arc<Waiter>,
    queued: bool,
}

impl Drop for Ticket<'_> {
    fn drop(&mut self) {
        if self.queued {
            if let Ok(mut inner) = self.cluster.update() {
                inner
                    .serial
                    .pending
                    .retain(|w| !Arc::ptr_eq(w, &self.waiter));
            }
        }
    }
}

impl ClusterState {
    // Notify while holding the write lock. Rechecking waiters must observe the mutation.
    pub(super) fn update(&self) -> LockResult<RwLockWriteGuard<'_, ClusterInner>> {
        let inner = self.inner.write()?;
        if !inner.serial.pending.is_empty() || inner.sessions.has_waiters() {
            self.changed.notify_waiters();
        }
        Ok(inner)
    }

    pub(super) fn configured_serial(&self, id: &str) -> bool {
        self.serial_models.contains(&id.to_ascii_lowercase())
    }

    // Resolve before filtering for health, group or retries. A busy or drained
    // worker's alias must never turn into an ordinary fallback request.
    pub(super) fn serial_id(&self, inner: &ClusterInner, model: &str) -> Option<String> {
        if self.serial_models.is_empty() || model.is_empty() {
            return None;
        }
        for node in inner.nodes.values() {
            for id in &node.models {
                if self.configured_serial(id) && node.advertises(id, model) {
                    return Some(id.clone());
                }
            }
        }
        self.configured_serial(model)
            .then(|| model.to_ascii_lowercase())
    }

    pub(crate) fn serial_model(&self, model: &str) -> Option<String> {
        let inner = self.inner.read().ok()?;
        self.serial_id(&inner, model.trim())
    }

    pub(crate) fn is_serial(&self, model: &str) -> bool {
        self.serial_model(model).is_some()
    }

    pub(crate) async fn reserve(
        &self,
        model: &str,
        group: Option<&str>,
        exclude: &[String],
        identity: Option<(&str, i64)>,
        body: &[u8],
    ) -> Result<(ClusterNode, NodeLease), DispatchError> {
        self.reserve_for_context(model, group, exclude, identity, body, 0)
            .await
    }

    pub(crate) async fn reserve_for_context(
        &self,
        model: &str,
        group: Option<&str>,
        exclude: &[String],
        identity: Option<(&str, i64)>,
        body: &[u8],
        min_context_tokens: u64,
    ) -> Result<(ClusterNode, NodeLease), DispatchError> {
        self.reserve_for_request(model, group, exclude, identity, body, min_context_tokens, false)
            .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn reserve_for_request(
        &self,
        model: &str,
        group: Option<&str>,
        exclude: &[String],
        identity: Option<(&str, i64)>,
        body: &[u8],
        min_context_tokens: u64,
        require_vision: bool,
    ) -> Result<(ClusterNode, NodeLease), DispatchError> {
        self.reserve_for_request_with_capabilities(
            model,
            group,
            exclude,
            identity,
            body,
            min_context_tokens,
            require_vision,
            false,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn reserve_for_request_with_capabilities(
        &self,
        model: &str,
        group: Option<&str>,
        exclude: &[String],
        identity: Option<(&str, i64)>,
        body: &[u8],
        min_context_tokens: u64,
        require_vision: bool,
        require_audio: bool,
    ) -> Result<(ClusterNode, NodeLease), DispatchError> {
        self.reserve_for_request_with_capabilities_parsed(
            model,
            group,
            exclude,
            identity,
            body,
            None,
            min_context_tokens,
            require_vision,
            require_audio,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn reserve_for_request_with_capabilities_parsed(
        &self,
        model: &str,
        group: Option<&str>,
        exclude: &[String],
        identity: Option<(&str, i64)>,
        body: &[u8],
        parsed_body: Option<&Value>,
        min_context_tokens: u64,
        require_vision: bool,
        require_audio: bool,
    ) -> Result<(ClusterNode, NodeLease), DispatchError> {
        self.reserve_for_request_with_session(
            model,
            group,
            exclude,
            identity,
            None,
            body,
            parsed_body,
            min_context_tokens,
            require_vision,
            require_audio,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn reserve_for_request_with_session(
        &self,
        model: &str,
        group: Option<&str>,
        exclude: &[String],
        identity: Option<(&str, i64)>,
        session_id: Option<&str>,
        body: &[u8],
        parsed_body: Option<&Value>,
        min_context_tokens: u64,
        require_vision: bool,
        require_audio: bool,
    ) -> Result<(ClusterNode, NodeLease), DispatchError> {
        let model = model.trim();
        let Some(canonical) = self.serial_model(model) else {
            let (user, _limit) = identity.unwrap_or_default();
            let model_key_hint = model.to_ascii_lowercase();
            let prefix_hash = affinity_key(user, &model_key_hint, session_id, body, parsed_body);
            if let Some(hash) = prefix_hash {
                return self
                    .reserve_ordinary_session(
                        model,
                        group,
                        exclude,
                        hash,
                        min_context_tokens,
                        require_vision,
                        require_audio,
                    )
                    .await;
            }
            let mut inner = self.update().map_err(|_| DispatchError::Unavailable)?;
            let node = self
                .select_snapshot(
                    &inner,
                    Some(model),
                    group,
                    exclude,
                    true,
                    min_context_tokens,
                    require_vision,
                    require_audio,
                )
                .ok_or(DispatchError::Unavailable)?;
            let model_key = node.normalized_model_key(model);
            *inner
                .serial
                .ordinary
                .entry(node.base_url.clone())
                .or_default() += 1;
            if let Some(ref key) = model_key {
                *inner
                    .serial
                    .ordinary_models
                    .entry(node.base_url.clone())
                    .or_default()
                    .entry(key.clone())
                    .or_default() += 1;
            }
            inner.nodes.get_mut(&node.name).unwrap().acquire();
            let lease = NodeLease {
                cluster: self.clone(),
                node_name: node.name.clone(),
                url: node.base_url.clone(),
                reservation: None,
                serial_model: None,
                ordinary_model: model_key,
                hint: None,
                session_hash: None,
                session_model: None,
                is_follow_up: false,
                started_at: Instant::now(),
            };
            return Ok((node, lease));
        };
        let (user, limit) = identity.unwrap_or_default();
        let waiter = Waiter {
            user: user.into(),
            limit,
            model: canonical.clone(),
            requested: model.into(),
            group: group.map(str::to_owned),
            exclude: exclude.to_vec(),
            arrival: 0,
            min_context_tokens,
            require_vision,
            require_audio,
        };
        let hint = affinity_key(user, &canonical, session_id, body, parsed_body);
        self.reserve_serial(waiter, hint)
            .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn reserve_ordinary_session(
        &self,
        model: &str,
        group: Option<&str>,
        exclude: &[String],
        prefix_hash: u64,
        min_context_tokens: u64,
        require_vision: bool,
        require_audio: bool,
    ) -> Result<(ClusterNode, NodeLease), DispatchError> {
        struct SessionWaitGuard<'a> {
            cluster: &'a ClusterState,
            active: bool,
        }
        impl Drop for SessionWaitGuard<'_> {
            fn drop(&mut self) {
                if self.active {
                    if let Ok(mut inner) = self.cluster.inner.write() {
                        inner.sessions.waiters = inner.sessions.waiters.saturating_sub(1);
                    }
                }
            }
        }

        let queue_timeout = self
            .inner
            .read()
            .map(|i| i.sessions.config.queue_timeout)
            .unwrap_or_else(|_| Duration::from_millis(super::session::DEFAULT_SESSION_QUEUE_TIMEOUT_MS));
        let deadline = tokio::time::Instant::now() + queue_timeout;
        let mut wait_guard = SessionWaitGuard {
            cluster: self,
            active: false,
        };

        loop {
            let changed = self.changed.notified();
            {
                let mut inner = self.inner.write().map_err(|_| DispatchError::Unavailable)?;
                if self.serial_id(&inner, model).is_some() {
                    return Err(DispatchError::Unavailable);
                }
                let now = Instant::now();

                let (ordered_names, strategy): (Vec<String>, String) = if let Some(gname) = group {
                    if let Some(g) = inner.routing_groups.get(gname) {
                        (g.members.clone(), g.strategy.clone())
                    } else {
                        (inner.nodes.keys().cloned().collect(), "least_loaded".into())
                    }
                } else if let Some(g) = inner.routing_groups.get(model) {
                    (g.members.clone(), g.strategy.clone())
                } else {
                    (inner.nodes.keys().cloned().collect(), "least_loaded".into())
                };

                let ordinary_target = |inner: &ClusterInner, node: &ClusterNode| {
                    if inner.serial.holds_qwen(&node.base_url) {
                        return false;
                    }
                    if model.is_empty() || self.serial_models.is_empty() {
                        return true;
                    }
                    !node.models.is_empty()
                        && (!node.models.iter().any(|id| self.configured_serial(id))
                            || node.models.iter().any(|id| node.advertises(id, model)))
                };

                let now_cb = crate::cluster::unix_now_f64();
                let mut eligible: Vec<String> = ordered_names
                    .iter()
                    .filter_map(|name| inner.nodes.get(name))
                    .filter(|n| !n.base_url.is_empty() && n.role != "prefill")
                    .filter(|n| !exclude.iter().any(|e| e == &n.name))
                    .filter(|n| {
                        n.healthy
                            && n.ready
                            && !n.hold
                            && !n.draining
                            && !n.is_circuit_open(now_cb)
                    })
                    .filter(|n| model.is_empty() || n.supports_model(model))
                    .filter(|n| !require_vision || model.is_empty() || n.model_supports_vision(model))
                    .filter(|n| !require_audio || model.is_empty() || n.model_supports_audio(model))
                    .filter(|n| ordinary_target(&inner, n))
                    .map(|n| n.name.clone())
                    .collect();

                if eligible.is_empty() {
                    eligible = inner
                        .nodes
                        .values()
                        .filter(|n| {
                            (n.healthy || n.consecutive_failures < 2)
                                && !n.is_circuit_open(now_cb)
                                && !n.base_url.is_empty()
                                && n.role != "prefill"
                                && !n.hold
                                && !n.draining
                        })
                        .filter(|n| !exclude.iter().any(|e| e == &n.name))
                        .filter(|n| model.is_empty() || n.supports_model(model))
                        .filter(|n| !require_vision || model.is_empty() || n.model_supports_vision(model))
                        .filter(|n| !require_audio || model.is_empty() || n.model_supports_audio(model))
                        .filter(|n| ordinary_target(&inner, n))
                        .map(|n| n.name.clone())
                        .collect();
                }

                if min_context_tokens > 0 && eligible.len() > 1 && !model.is_empty() {
                    let any_fits = eligible.iter().any(|name| {
                        inner
                            .nodes
                            .get(name)
                            .and_then(|n| n.model_max_seq(model))
                            .map_or(true, |ctx| min_context_tokens < ctx)
                    });
                    if any_fits {
                        eligible.retain(|name| {
                            inner
                                .nodes
                                .get(name)
                                .and_then(|n| n.model_max_seq(model))
                                .map_or(true, |ctx| min_context_tokens < ctx)
                        });
                    } else if let Some(max_ctx) = eligible
                        .iter()
                        .filter_map(|name| inner.nodes.get(name)?.model_max_seq(model))
                        .max()
                    {
                        eligible.retain(|name| {
                            inner
                                .nodes
                                .get(name)
                                .and_then(|n| n.model_max_seq(model))
                                .map_or(true, |ctx| ctx >= max_ctx)
                        });
                    }
                }

                if eligible.is_empty() {
                    return Err(DispatchError::Unavailable);
                }

                let node_has_slot = |inner: &ClusterInner, n: &ClusterNode| -> bool {
                    let total_leases = inner.serial.count(&n.base_url);
                    let gw_in_flight = n
                        .normalized_model_key(model)
                        .map_or(0, |key| inner.serial.model_in_flight(&n.base_url, &key));
                    n.allows_dispatch(total_leases)
                        && n.model_free_slots(model, gw_in_flight, total_leases) > 0
                };

                // 1. Strict sticky routing for warm follow-up turns: never escape to a cold node
                // while the warm node is healthy, non-draining, non-excluded, and capable.
                let lookup_model_key = eligible
                    .iter()
                    .filter_map(|name| inner.nodes.get(name)?.normalized_model_key(model))
                    .next()
                    .unwrap_or_else(|| model.to_ascii_lowercase());
                if let Some(warm_name) =
                    inner
                        .sessions
                        .find_warm_node(&lookup_model_key, prefix_hash, now)
                {
                    if eligible.iter().any(|e| e == &warm_name) {
                        let warm_node = inner.nodes.get(&warm_name).unwrap().clone();
                        if node_has_slot(&inner, &warm_node) {
                            let model_key = warm_node
                                .normalized_model_key(model)
                                .unwrap_or_else(|| model.to_ascii_lowercase());
                            let is_follow_up = inner.sessions.acquire_session(
                                &warm_node,
                                &model_key,
                                model,
                                prefix_hash,
                                now,
                            );
                            return Ok(self.commit_ordinary_lease(
                                &mut inner,
                                warm_node,
                                model,
                                Some((prefix_hash, model_key, is_follow_up)),
                            ));
                        }
                        if tokio::time::Instant::now() >= deadline {
                            return Err(DispatchError::Full);
                        }
                        if !wait_guard.active {
                            inner.sessions.waiters += 1;
                            wait_guard.active = true;
                        }
                    } else {
                        // Warm node is unhealthy, draining, held, excluded, or lacks context/capability:
                        // drop its stale pin and fail over to another eligible node below.
                        let stale_model_key = inner
                            .nodes
                            .get(&warm_name)
                            .and_then(|n| n.normalized_model_key(model))
                            .unwrap_or_else(|| model.to_ascii_lowercase());
                        inner
                            .sessions
                            .remove_session(&warm_name, &stale_model_key, prefix_hash);
                        // Fall through to cold selection on remaining eligible nodes.
                        let admitting = self.filter_admitting_nodes(&mut inner, &eligible, model, now);
                        if let Some(chosen) = self.pick_ordinary_node(&inner, &admitting, &strategy, model, Some(prefix_hash)) {
                            let model_key = chosen
                                .normalized_model_key(model)
                                .unwrap_or_else(|| model.to_ascii_lowercase());
                            let is_follow_up = inner.sessions.acquire_session(
                                &chosen,
                                &model_key,
                                model,
                                prefix_hash,
                                now,
                            );
                            return Ok(self.commit_ordinary_lease(
                                &mut inner,
                                chosen,
                                model,
                                Some((prefix_hash, model_key, is_follow_up)),
                            ));
                        }
                        if tokio::time::Instant::now() >= deadline {
                            return Err(DispatchError::Full);
                        }
                        if !wait_guard.active {
                            inner.sessions.waiters += 1;
                            wait_guard.active = true;
                        }
                    }
                } else {
                    // 2. Brand-new session: respect per-(node, model) session cap and overload pause gate.
                    let admitting = self.filter_admitting_nodes(&mut inner, &eligible, model, now);
                    if let Some(chosen) = self.pick_ordinary_node(&inner, &admitting, &strategy, model, Some(prefix_hash)) {
                        let model_key = chosen
                            .normalized_model_key(model)
                            .unwrap_or_else(|| model.to_ascii_lowercase());
                        let is_follow_up = inner.sessions.acquire_session(
                            &chosen,
                            &model_key,
                            model,
                            prefix_hash,
                            now,
                        );
                        return Ok(self.commit_ordinary_lease(
                            &mut inner,
                            chosen,
                            model,
                            Some((prefix_hash, model_key, is_follow_up)),
                        ));
                    }
                    if tokio::time::Instant::now() >= deadline {
                        return Err(DispatchError::Full);
                    }
                    if !wait_guard.active {
                        inner.sessions.waiters += 1;
                        wait_guard.active = true;
                    }
                }
            }

            if tokio::time::timeout_at(deadline, changed).await.is_err() {
                return Err(DispatchError::Full);
            }
        }
    }

    fn filter_admitting_nodes(
        &self,
        inner: &mut ClusterInner,
        eligible: &[String],
        model: &str,
        now: Instant,
    ) -> Vec<String> {
        let mut admitting = Vec::new();
        for name in eligible {
            let Some(node) = inner.nodes.get(name).cloned() else {
                continue;
            };
            let total_leases = inner.serial.count(&node.base_url);
            let gw_in_flight = node
                .normalized_model_key(model)
                .map_or(0, |key| inner.serial.model_in_flight(&node.base_url, &key));
            if !node.allows_dispatch(total_leases)
                || node.model_free_slots(model, gw_in_flight, total_leases) == 0
            {
                continue;
            }
            let session_model_key = node
                .normalized_model_key(model)
                .unwrap_or_else(|| model.to_ascii_lowercase());
            if inner
                .sessions
                .can_admit_new_session(&node, &session_model_key, model, now)
            {
                admitting.push(name.clone());
            }
        }
        admitting
    }

    fn pick_ordinary_node(
        &self,
        inner: &ClusterInner,
        admitting: &[String],
        strategy: &str,
        model: &str,
        affinity_hash: Option<u64>,
    ) -> Option<ClusterNode> {
        if admitting.is_empty() {
            return None;
        }
        let candidates: Vec<&ClusterNode> = admitting
            .iter()
            .filter_map(|name| inner.nodes.get(name))
            .collect();
        if candidates.is_empty() {
            return None;
        }
        match strategy {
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
                let mut best: Option<(&ClusterNode, f64, usize)> = None;
                for offset in 0..candidates.len() {
                    let cand = candidates[(start + offset) % candidates.len()];
                    let total_leases = inner.serial.count(&cand.base_url);
                    let gw_in_flight = cand
                        .normalized_model_key(model)
                        .map_or(0, |key| inner.serial.model_in_flight(&cand.base_url, &key));
                    let score = cand.model_load_score(model, gw_in_flight, total_leases);
                    let free = cand.model_free_slots(model, gw_in_flight, total_leases);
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

    fn commit_ordinary_lease(
        &self,
        inner: &mut ClusterInner,
        node: ClusterNode,
        model: &str,
        session: Option<(u64, String, bool)>,
    ) -> (ClusterNode, NodeLease) {
        let model_key = node.normalized_model_key(model);
        *inner
            .serial
            .ordinary
            .entry(node.base_url.clone())
            .or_default() += 1;
        if let Some(ref key) = model_key {
            *inner
                .serial
                .ordinary_models
                .entry(node.base_url.clone())
                .or_default()
                .entry(key.clone())
                .or_default() += 1;
        }
        inner.nodes.get_mut(&node.name).unwrap().acquire();
        let (session_hash, session_model, is_follow_up) = match session {
            Some((h, m, fu)) => (Some(h), Some(m), fu),
            None => (None, None, false),
        };
        let lease = NodeLease {
            cluster: self.clone(),
            node_name: node.name.clone(),
            url: node.base_url.clone(),
            reservation: None,
            serial_model: None,
            ordinary_model: model_key,
            hint: None,
            session_hash,
            session_model,
            is_follow_up,
            started_at: Instant::now(),
        };
        (node, lease)
    }

    async fn reserve_serial(
        &self,
        waiter: Waiter,
        hint: Option<u64>,
    ) -> Result<(ClusterNode, NodeLease), DispatchError> {
        let mut ticket = Ticket {
            cluster: self,
            waiter: Arc::new(waiter),
            queued: false,
        };
        let deadline = tokio::time::Instant::now() + self.serial_wait;
        loop {
            if tokio::time::Instant::now() >= deadline {
                return Err(DispatchError::Timeout);
            }
            // notify_waiters also covers a Notified created but not yet polled.
            let changed = self.changed.notified();
            {
                let mut inner = self.inner.write().map_err(|_| DispatchError::Unavailable)?;
                // The lock wait can outlast the deadline: recheck while holding the
                // write guard so an expired waiter never takes a lease.
                if tokio::time::Instant::now() >= deadline {
                    if ticket.queued {
                        inner
                            .serial
                            .pending
                            .retain(|w| !Arc::ptr_eq(w, &ticket.waiter));
                        ticket.queued = false;
                    }
                    return Err(DispatchError::Timeout);
                }
                if !ticket.queued {
                    if inner.candidates(&ticket.waiter).next().is_none() {
                        return Err(DispatchError::Unavailable);
                    }
                    if inner.serial.pending.len() >= MAX_PENDING {
                        return Err(DispatchError::Full);
                    }
                    Arc::get_mut(&mut ticket.waiter).unwrap().arrival = inner.serial.turn;
                    inner.serial.pending.push(ticket.waiter.clone());
                    ticket.queued = true;
                }
                if inner.next().is_some_and(|w| Arc::ptr_eq(w, &ticket.waiter)) {
                    let node = inner.choose(&ticket.waiter, hint, self);
                    let d = &mut inner.serial;
                    d.pending.retain(|w| !Arc::ptr_eq(w, &ticket.waiter));
                    ticket.queued = false;
                    let user = ticket.waiter.user.as_str();
                    d.turn += 1;
                    d.served.retain(|u| u != user);
                    if d.served.len() == MAX_PENDING {
                        d.served.pop_front();
                    }
                    d.served.push_back(user.to_owned());
                    d.active
                        .entry(node.base_url.clone())
                        .or_default()
                        .push(ticket.waiter.clone());
                    inner.nodes.get_mut(&node.name).unwrap().acquire();
                    let lease = NodeLease {
                        cluster: self.clone(),
                        node_name: node.name.clone(),
                        url: node.base_url.clone(),
                        reservation: Some(ticket.waiter.clone()),
                        serial_model: Some(ticket.waiter.model.clone()),
                        ordinary_model: None,
                        hint,
                        session_hash: None,
                        session_model: None,
                        is_follow_up: false,
                        started_at: Instant::now(),
                    };
                    self.changed.notify_waiters();
                    return Ok((node, lease));
                }
                // Full queues may still admit immediately serviceable work for an idle group.
                if inner.serial.pending.len() > MAX_PENDING {
                    inner
                        .serial
                        .pending
                        .retain(|w| !Arc::ptr_eq(w, &ticket.waiter));
                    ticket.queued = false;
                    return Err(DispatchError::Full);
                }
            }
            tokio::time::timeout_at(deadline, changed)
                .await
                .map_err(|_| DispatchError::Timeout)?;
        }
    }
}

#[cfg(test)]
impl ClusterState {
    pub(crate) fn with_serial_models(models: &str) -> Self {
        let mut cluster = Self::new(&[], &[]);
        cluster.serial_models = Arc::new(parse_models(models));
        // Keep ambient opt-in out of tests; each test enables the shadow explicitly.
        cluster.inner.write().unwrap().serial.shadow = false;
        cluster
    }
}

pub(crate) struct NodeLease {
    cluster: ClusterState,
    node_name: String,
    url: String,
    reservation: Option<Arc<Waiter>>,
    pub(crate) serial_model: Option<String>,
    ordinary_model: Option<String>,
    hint: Option<u64>,
    session_hash: Option<u64>,
    session_model: Option<String>,
    is_follow_up: bool,
    started_at: Instant,
}

impl NodeLease {
    pub(crate) fn elapsed_ms(&self) -> f64 {
        self.started_at.elapsed().as_secs_f64() * 1000.0
    }

    pub(crate) fn has_hint(&self) -> bool {
        self.hint.is_some() || self.session_hash.is_some()
    }

    pub(crate) fn success(&mut self) {
        if let Some(key) = self.hint.take() {
            if let Ok(mut inner) = self.cluster.inner.write() {
                let hints = &mut inner.serial.hints;
                if hints.len() == MAX_HINTS {
                    hints.pop_front();
                }
                hints.push_back((key, self.url.clone(), Instant::now()));
            }
        }
        if let (Some(hash), Some(ref model_key)) = (self.session_hash, &self.session_model) {
            if let Ok(mut inner) = self.cluster.inner.write() {
                inner.sessions.mark_session_success(
                    &self.node_name,
                    model_key,
                    hash,
                    Instant::now(),
                );
            }
        }
    }

    pub(crate) fn observe_prefix_usage(&self, prompt_tokens: u64, cached_tokens: u64) {
        if !self.is_follow_up || prompt_tokens == 0 {
            return;
        }
        if let Some(ref model_key) = self.session_model {
            self.cluster.record_prefix_cache_usage(
                &self.node_name,
                model_key,
                prompt_tokens,
                cached_tokens,
            );
        }
    }

    pub(crate) fn observe_ttft_ms(&self, ttft_ms: f64) {
        if let Some(ref model_key) = self.session_model {
            self.cluster.record_node_ttft(&self.node_name, model_key, ttft_ms);
        } else if let Some(ref m) = self.serial_model {
            self.cluster.record_node_ttft(&self.node_name, m, ttft_ms);
        }
    }
}

impl Drop for NodeLease {
    fn drop(&mut self) {
        if let Ok(mut inner) = self.cluster.update() {
            if inner.serial.shadow {
                inner.serial.observe(&self.url, self.elapsed_ms());
            }
            if let Some(lease) = &self.reservation {
                if let Some(leases) = inner.serial.active.get_mut(&self.url) {
                    leases.retain(|other| !Arc::ptr_eq(other, lease));
                    if leases.is_empty() {
                        inner.serial.active.remove(&self.url);
                    }
                }
            } else {
                if let Some(count) = inner.serial.ordinary.get_mut(&self.url) {
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        inner.serial.ordinary.remove(&self.url);
                    }
                }
                if let Some(ref model_key) = self.ordinary_model {
                    if let Some(models) = inner.serial.ordinary_models.get_mut(&self.url) {
                        if let Some(count) = models.get_mut(model_key) {
                            *count = count.saturating_sub(1);
                            if *count == 0 {
                                models.remove(model_key);
                            }
                        }
                        if models.is_empty() {
                            inner.serial.ordinary_models.remove(&self.url);
                        }
                    }
                }
            }
            let model_key = self
                .ordinary_model
                .as_deref()
                .or(self.serial_model.as_deref());
            if let Some(node) = inner.nodes.get_mut(&self.node_name).filter(|n| n.gateway_active != 0) {
                node.release();
                if let Some(key) = model_key {
                    node.release_model_slot(key);
                }
            } else if let Some(node) = inner
                .nodes
                .values_mut()
                .find(|n| n.base_url == self.url && n.gateway_active != 0)
            {
                node.release();
                if let Some(key) = model_key {
                    node.release_model_slot(key);
                }
            }
            if let (Some(hash), Some(ref model_key)) = (self.session_hash, &self.session_model) {
                let kv_pressure = inner
                    .nodes
                    .get(&self.node_name)
                    .map_or(0.0, ClusterNode::kv_pressure);
                inner.sessions.release_session(
                    &self.node_name,
                    model_key,
                    hash,
                    kv_pressure,
                    Instant::now(),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::schema::RoutingGroupRecord;
    use serde_json::json;
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Waker};
    use tokio::time::timeout;

    const PROMPT: &[u8] = br#"{"messages":[{"role":"user","content":"remember this"}]}"#;

    fn pool(size: usize) -> ClusterState {
        let c = ClusterState::with_serial_models(" q, ,q2 ");
        for name in ["a", "b"].into_iter().take(size) {
            c.apply_heartbeat(
                name,
                &json!({
                    "url": format!("http://{name}"), "models": ["q", "q2", "other"],
                    "max_slots":24, "free_slots":24, "active_requests":0,
                }),
                1.0,
            );
        }
        c
    }

    async fn request(c: &ClusterState, user: &str, limit: i64) -> (ClusterNode, NodeLease) {
        timeout(
            Duration::from_secs(2),
            c.reserve("q", None, &[], Some((user, limit)), PROMPT),
        )
        .await
        .expect("dispatch stalled")
        .unwrap()
    }

    fn pending<F: Future>(mut f: Pin<&mut F>) {
        assert!(f
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_pending());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn contention_never_overbooks_or_loses_wakeups() {
        let c = pool(2);
        let busy = Arc::new(std::sync::Mutex::new(HashSet::new()));
        let mut tasks = tokio::task::JoinSet::new();
        for i in 0..32 {
            let (c, busy) = (c.clone(), busy.clone());
            tasks.spawn(async move {
                let (node, _lease) = request(&c, &format!("user-{}", i % 4), 0).await;
                assert!(busy.lock().unwrap().insert(node.name.clone()));
                tokio::task::yield_now().await;
                c.apply_heartbeat(&node.name, &json!({"active_requests":0}), 2.0);
                assert_eq!(c.get_node(&node.name).unwrap().active_requests, 1);
                assert!(busy.lock().unwrap().remove(&node.name));
            });
        }
        while let Some(result) = tasks.join_next().await {
            result.unwrap();
        }
        assert_eq!(c.status().total_active_requests, 0);
        assert!(c.inner.read().unwrap().serial.pending.is_empty());
    }

    #[tokio::test]
    async fn fair_turns_even_on_one_worker_and_fifo_within_user() {
        let c = pool(1);
        let first = request(&c, "a", 0).await;
        let mut a1 = Box::pin(request(&c, "a", 0));
        let mut a2 = Box::pin(request(&c, "a", 0));
        let mut b = Box::pin(request(&c, "b", 0));
        pending(a1.as_mut());
        pending(a2.as_mut());
        pending(b.as_mut());
        drop(first);
        pending(a1.as_mut());
        drop(b.await);
        pending(a2.as_mut());
        drop(a1.await);
        drop(a2.await);
    }

    #[tokio::test]
    async fn sustained_new_users_cannot_starve_an_older_request() {
        let c = pool(1);
        let mut current = request(&c, "a", 0).await;
        let mut older = Box::pin(request(&c, "a", 0));
        pending(older.as_mut());
        for i in 1..FIFO_AFTER * 2 {
            let user = format!("new-{i}");
            let mut other = Box::pin(request(&c, &user, 0));
            pending(other.as_mut());
            drop(current);
            current = other.await;
        }
        let mut last = Box::pin(request(&c, "latest", 0));
        pending(last.as_mut());
        drop(current);
        pending(last.as_mut());
        drop(older.await);
        drop(last.await);
    }

    #[tokio::test]
    async fn caps_skip_blocked_users_and_release_on_cancellation() {
        let c = pool(2);
        let first = request(&c, "a", 1).await;
        let mut blocked = Box::pin(c.reserve("q2", None, &[], Some(("a", 1)), PROMPT));
        pending(blocked.as_mut());
        let other = request(&c, "b", 1).await;
        assert_ne!(first.0.name, other.0.name);
        let mut next = Box::pin(request(&c, "c", 1));
        pending(next.as_mut());
        drop(blocked);
        drop(first);
        drop(next.await);
        drop(other);
        assert!(c.inner.read().unwrap().serial.pending.is_empty());
        assert_eq!(c.status().total_active_requests, 0);
    }

    #[test]
    fn wait_seconds_accepts_long_generations_and_rejects_invalid_bounds() {
        for raw in ["", "-1", "0", "3601", "nan"] {
            assert_eq!(parse_wait(raw), Duration::from_secs(120));
        }
        for raw in [1, 1200, 3600] {
            assert_eq!(parse_wait(&format!(" {raw} ")), Duration::from_secs(raw));
        }
    }

    #[tokio::test]
    async fn timely_waiter_acquires_exactly_once() {
        let c = pool(1);
        let first = request(&c, "a", 0).await;
        let mut waiter = Box::pin(request(&c, "b", 0));
        pending(waiter.as_mut());
        assert_eq!(c.inner.read().unwrap().serial.pending.len(), 1);
        drop(first);
        let (_node, lease) = waiter.await;
        assert_eq!(c.status().total_active_requests, 1);
        assert!(c.inner.read().unwrap().serial.pending.is_empty());
        drop(lease);
        assert_eq!(c.status().total_active_requests, 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn expired_waiter_is_rechecked_under_the_lock_and_removed() {
        let mut c = pool(1);
        let held = request(&c, "a", 0).await;
        c.serial_wait = Duration::from_millis(30);
        let mut waiter = Box::pin(c.reserve("q", None, &[], Some(("b", 0)), PROMPT));
        pending(waiter.as_mut());
        // Block the waiter on the write guard past its deadline. It must not
        // take the lease that frees up while the guard is held.
        let guard = c.inner.write().unwrap();
        c.changed.notify_waiters();
        std::thread::sleep(Duration::from_millis(80));
        drop(guard);
        assert!(matches!(waiter.await, Err(DispatchError::Timeout)));
        assert!(c.inner.read().unwrap().serial.pending.is_empty());
        assert_eq!(c.status().total_active_requests, 1);
        drop(held);
        assert_eq!(c.status().total_active_requests, 0);
    }

    #[tokio::test]
    async fn timeout_and_full_queue_do_not_leak() {
        let mut c = pool(1);
        let first = request(&c, "a", 0).await;
        c.serial_wait = Duration::from_millis(5);
        assert!(matches!(
            c.reserve("q", None, &[], Some(("b", 0)), &[]).await,
            Err(DispatchError::Timeout)
        ));
        c.serial_wait = parse_wait("1200");
        let mut queue = Vec::new();
        for _ in 0..MAX_PENDING {
            let mut f = Box::pin(request(&c, "b", 0));
            pending(f.as_mut());
            queue.push(f);
        }
        assert!(matches!(
            c.reserve("q", None, &[], None, &[]).await,
            Err(DispatchError::Full)
        ));
        // The rejected request is removed; queued waiters keep their places.
        assert_eq!(c.inner.read().unwrap().serial.pending.len(), MAX_PENDING);
        drop(queue);
        drop(first);
        assert!(c.inner.read().unwrap().serial.pending.is_empty());
        drop(request(&c, "b", 0).await);
    }

    #[tokio::test]
    async fn busy_report_and_bootstrap_rename_preserve_reservation() {
        let c = pool(0);
        c.apply_heartbeat("worker-0", &json!({"url":"http://a", "models":["q"]}), 1.0);
        let first = request(&c, "a", 0).await;
        c.apply_heartbeat(
            "real",
            &json!({"url":"http://a", "models":["q"], "active_requests":0}),
            2.0,
        );
        let mut second = Box::pin(request(&c, "b", 0));
        pending(second.as_mut());
        c.apply_heartbeat("real", &json!({"active_requests":1,"free_slots":0}), 3.0);
        drop(first);
        assert_eq!(c.get_node("real").unwrap().free_slots, 0);
        assert!(c.inner.read().unwrap().serial.active.is_empty());
        pending(second.as_mut());
        c.apply_heartbeat("real", &json!({"active_requests":0,"free_slots":1}), 3.5);
        drop(second.await);
        assert_eq!(c.status().total_active_requests, 0);
        c.apply_heartbeat("real", &json!({"active_requests":1,"free_slots":23}), 4.0);
        let mut third = Box::pin(request(&c, "c", 0));
        pending(third.as_mut());
        c.apply_heartbeat("real", &json!({"active_requests":0,"free_slots":24}), 5.0);
        drop(third.await);
    }

    #[tokio::test]
    async fn qwen_pair_requires_current_capability_and_releases_each_lease() {
        let c = ClusterState::with_serial_models("qwen4-35b-a3b,other");
        let mut report = json!({
            "url":"http://a", "models":[QWEN4,"other","ordinary"], "free_slots":24,
            "active_requests":0, "model_metadata":[{"id":QWEN4,"execution_slots":24}]
        });
        c.apply_heartbeat("worker-0", &report, 1.0);
        let first = c
            .reserve(QWEN4, None, &[], Some(("a", 1)), PROMPT)
            .await
            .unwrap();
        assert!(c.select_node(Some(QWEN4), None, &[]).is_none());
        report["model_metadata"][0]["dispatch_concurrency"] = json!(24);
        report["model_metadata"][0]["track"] = json!("lamq14");
        c.apply_heartbeat("worker-0", &report, 1.5);
        assert!(c.select_node(Some(QWEN4), None, &[]).is_none());
        report["model_metadata"][0]["track"] = json!("core");
        c.apply_heartbeat("worker-0", &report, 2.0);
        let mut capped = Box::pin(c.reserve(QWEN4, None, &[], Some(("a", 1)), PROMPT));
        pending(capped.as_mut());
        c.update_node_fields("worker-0", &json!({"max_concurrent":1}));
        assert!(c.select_node(Some(QWEN4), None, &[]).is_none());
        c.update_node_fields("worker-0", &json!({"max_concurrent":2}));
        assert!(c.select_node(Some("ordinary"), None, &[]).is_none());
        assert!(c.select_node(Some("other"), None, &[]).is_none());
        let second = c
            .reserve(QWEN4, None, &[], Some(("b", 1)), PROMPT)
            .await
            .unwrap();
        c.apply_heartbeat("real", &report, 3.0);
        assert_eq!(c.status().total_active_requests, 2);
        let mut third = Box::pin(c.reserve(QWEN4, None, &[], Some(("c", 1)), PROMPT));
        pending(third.as_mut());
        drop(second);
        assert_eq!(c.status().total_active_requests, 1);
        pending(capped.as_mut());
        c.apply_heartbeat("real", &json!({"active_requests":0}), 4.0);
        c.apply_heartbeat("real", &report, 3.5);
        pending(third.as_mut());
        c.apply_heartbeat("real", &report, 5.0);
        let third = third.await.unwrap();
        drop(first);
        drop(capped.await.unwrap());
        assert_eq!(c.status().total_active_requests, 1);
        drop(third);
        assert_eq!(c.status().total_active_requests, 0);
        assert!(c.inner.read().unwrap().serial.active.is_empty());
    }

    #[tokio::test]
    async fn qwen_prefers_idle_and_blocks_behind_ordinary_work() {
        let c = ClusterState::with_serial_models(QWEN4);
        let report = json!({"url":"http://a", "models":[
            {"id":QWEN4,"dispatch_concurrency":2}, "ordinary"
        ]});
        c.apply_heartbeat("worker-0", &report, 1.0);
        let ordinary = c.reserve("ordinary", None, &[], None, &[]).await.unwrap();
        c.apply_heartbeat("a", &report, 1.5);
        assert_eq!(c.status().total_active_requests, 1);
        assert!(c.select_node(Some(QWEN4), None, &[]).is_none());
        drop(ordinary);
        let first = c.reserve(QWEN4, None, &[], None, &[]).await.unwrap();
        c.apply_heartbeat("b", &json!({"url":"http://b", "models":[QWEN4]}), 2.0);
        let second = c.reserve(QWEN4, None, &[], None, &[]).await.unwrap();
        assert_eq!(second.0.name, "b");
        drop((first, second));
    }

    #[tokio::test]
    async fn aliases_and_case_variants_contend_with_canonical_requests() {
        let c = ClusterState::with_serial_models("Q");
        c.apply_heartbeat(
            "a",
            &json!({
                "url":"http://a", "models":["q", "other"], "free_slots":24,
                "model_metadata":[{"id":"q", "aliases":["fast"]}]
            }),
            1.0,
        );
        let first = request(&c, "a", 0).await;
        let mut tasks = tokio::task::JoinSet::new();
        for name in ["Q", "Fast", "fast", "q"] {
            assert!(c.select_node(Some(name), None, &[]).is_none());
            let c = c.clone();
            tasks.spawn(async move {
                let (_node, _lease) = c
                    .reserve(name, None, &[], Some(("b", 0)), PROMPT)
                    .await
                    .unwrap();
                assert_eq!(c.status().total_active_requests, 1);
            });
        }
        timeout(Duration::from_secs(2), async {
            while c.inner.read().unwrap().serial.pending.len() != 4 {
                tokio::task::yield_now().await;
            }
            drop(first);
            while let Some(result) = tasks.join_next().await {
                result.unwrap();
            }
        })
        .await
        .unwrap();
        assert_eq!(c.status().total_active_requests, 0);
        assert!(c.inner.read().unwrap().serial.pending.is_empty());
        c.update_node_fields("a", &json!({"hold":true}));
        c.apply_heartbeat("b", &json!({"url":"http://b", "models":["other"]}), 2.0);
        assert!(matches!(
            c.reserve("FAST", None, &[], None, &[]).await,
            Err(DispatchError::Unavailable)
        ));
        assert_eq!(
            c.reserve("other", None, &[], None, &[])
                .await
                .unwrap()
                .0
                .name,
            "b"
        );
    }

    #[tokio::test]
    async fn thin_observations_do_not_permit_unadvertised_fallback_to_serial_worker() {
        let c = pool(1);
        assert!(matches!(
            c.reserve("unadvertised", None, &[], None, &[]).await,
            Err(DispatchError::Unavailable)
        ));
        let first = c.reserve("other", None, &[], None, &[]).await.unwrap();
        let second = c.reserve("other", None, &[], None, &[]).await.unwrap();
        assert_eq!(c.status().total_active_requests, 2);
        drop((first, second));
        assert_eq!(c.status().total_active_requests, 0);
    }

    #[tokio::test]
    async fn mixed_model_heartbeats_do_not_clear_or_leak_leases() {
        let c = pool(1);
        let serial = request(&c, "a", 0).await;
        let normal = c.reserve("other", None, &[], None, &[]).await.unwrap();
        c.apply_heartbeat("a", &json!({"active_requests":0}), 2.0);
        assert_eq!(c.status().total_active_requests, 2);
        drop(serial);
        assert_eq!(c.status().total_active_requests, 1);
        let mut next = Box::pin(request(&c, "a", 0));
        pending(next.as_mut());
        drop(normal);
        drop(next.await);
        assert_eq!(c.status().total_active_requests, 0);
    }

    #[tokio::test]
    async fn affinity_is_private_success_only_and_never_waits_for_busy_worker() {
        let c = pool(2);
        let (first, mut lease) = request(&c, "a", 0).await;
        lease.success();
        drop(lease);
        let (warm, busy) = request(&c, "a", 0).await;
        assert_eq!(first.name, warm.name);
        assert_ne!(request(&c, "a", 0).await.0.name, warm.name);
        drop(busy);
        assert_ne!(request(&c, "b", 0).await.0.name, warm.name);
        assert_eq!(c.inner.read().unwrap().serial.hints.len(), 1);
        let extended = br#"{"messages":[{"role":"user","content":"remember this"},{"role":"assistant","content":"ok"}]}"#;
        assert_eq!(prefix("a", "q", PROMPT), prefix("a", "q", extended));
        assert_ne!(prefix("a", "q", PROMPT), prefix("a", "q2", PROMPT));
        assert_eq!(prefix("", "q", PROMPT), None);
    }

    #[tokio::test]
    async fn evicted_prefix_uses_eligible_cursor() {
        let c = pool(2);
        let mut oldest = String::new();
        for i in 0..=MAX_HINTS {
            let (node, mut lease) = request(&c, &format!("user-{i}"), 0).await;
            if i == 0 {
                oldest = node.base_url.clone();
            }
            lease.success();
            drop(lease);
        }
        let evicted = prefix("user-0", "q", PROMPT).unwrap();
        {
            let inner = c.inner.read().unwrap();
            assert_eq!(inner.serial.hints.len(), MAX_HINTS);
            assert_eq!(
                inner.serial.hints.front().map(|(k, _, _)| *k),
                prefix("user-1", "q", PROMPT)
            );
            assert!(!inner.serial.hints.iter().any(|(k, _, _)| *k == evicted));
        }
        // Force the round-robin cursor onto the worker opposite the evicted hint.
        let (index, expected) = {
            let inner = c.inner.read().unwrap();
            let order: Vec<String> = inner.nodes.values().map(|n| n.base_url.clone()).collect();
            let index = order.iter().position(|url| *url != oldest).unwrap();
            (index, order[index].clone())
        };
        c.rr_cursor.store(index, Ordering::Relaxed);
        let (node, lease) = request(&c, "user-0", 0).await;
        assert_eq!(node.base_url, expected);
        assert_ne!(node.base_url, oldest);
        assert!(c.inner.read().unwrap().serial.pending.is_empty());
        drop(lease);
    }

    #[tokio::test]
    async fn routing_groups_retries_and_operator_controls_are_strict() {
        let c = pool(2);
        let group = |strategy: &str, members: &str| {
            c.apply_routing_groups(&[RoutingGroupRecord {
                name: "q".into(),
                members_json: members.into(),
                strategy: strategy.into(),
                description: String::new(),
                updated_at: 1.0,
            }])
        };
        let (_, mut lease) = request(&c, "a", 0).await;
        lease.success();
        drop(lease);
        group("priority", r#"["b","a"]"#);
        assert_eq!(request(&c, "a", 0).await.0.name, "b");
        assert_eq!(
            c.reserve("q", None, &["b".into()], None, &[])
                .await
                .unwrap()
                .0
                .name,
            "a"
        );
        group("round_robin", r#"["a","b"]"#);
        let first = request(&c, "a", 0).await.0.name;
        assert_ne!(request(&c, "a", 0).await.0.name, first);
        group("least_loaded", r#"["a"]"#);
        assert!(matches!(
            c.reserve("q", Some("unknown"), &[], None, &[]).await,
            Err(DispatchError::Unavailable)
        ));
        for patch in [json!({"hold":true}), json!({"hold":false,"draining":true})] {
            c.update_node_fields("a", &patch);
            assert!(matches!(
                c.reserve("q", None, &[], None, &[]).await,
                Err(DispatchError::Unavailable)
            ));
        }
        c.update_node_fields("a", &json!({"draining":false}));
        for report in [json!({"ready":false}), json!({"models":["other"]})] {
            c.apply_heartbeat("a", &report, 2.0);
            assert!(matches!(
                c.reserve("q", None, &[], None, &[]).await,
                Err(DispatchError::Unavailable)
            ));
        }
        assert!(c.select_node(Some("q"), None, &[]).is_none());
        assert!(c.select_node(Some("other"), None, &[]).is_some());
        assert!(parse_models(" , ").is_empty());
    }

    fn enable_shadow(c: &ClusterState) {
        c.inner.write().unwrap().serial.shadow = true;
    }

    fn shadow_scores(c: &ClusterState) -> Option<Vec<ShadowScore>> {
        let inner = c.inner.read().unwrap();
        let scores = inner.serial.shadow_last.lock().unwrap().clone();
        scores
    }

    fn shadow_trace(c: &ClusterState) -> Vec<ShadowTrace> {
        c.inner
            .read()
            .unwrap()
            .serial
            .shadow_trace
            .lock()
            .unwrap()
            .iter()
            .cloned()
            .collect()
    }

    #[test]
    fn shadow_opt_in_parsing_is_strict() {
        for raw in ["1", "true", "YES", " on "] {
            assert!(parse_shadow(raw));
        }
        for raw in ["", "0", "false", "off", "2"] {
            assert!(!parse_shadow(raw));
        }
    }

    #[test]
    fn observed_service_samples_feed_the_shadow_estimate() {
        let node = ClusterNode::from_url("a".into(), "http://a".into(), "decode");
        let mut d = Dispatcher::default();
        let cold = d.predict_finish_ms(&node, 0, false);
        assert_eq!(cold, DEFAULT_SERVICE_MS);
        d.observe("http://a", 100.0);
        d.observe("http://a", 300.0);
        let observed = d.predict_finish_ms(&node, 0, false);
        assert!(observed < cold && observed > 100.0);
        assert!(d.predict_finish_ms(&node, 0, true) < observed);
        assert_eq!(d.observed["http://a"].samples, 2);
    }

    #[tokio::test]
    async fn shadow_prefers_a_warm_available_peer() {
        let c = pool(2);
        enable_shadow(&c);
        let key = prefix("a", "q", PROMPT).unwrap();
        c.inner
            .write()
            .unwrap()
            .serial
            .hints
            .push_back((key, "http://a".into(), Instant::now()));
        let (_node, lease) = request(&c, "a", 0).await;
        let scores = shadow_scores(&c).unwrap();
        assert_eq!(scores.len(), 2);
        let warm = scores.iter().find(|s| s.node == "a").unwrap();
        let cold = scores.iter().find(|s| s.node == "b").unwrap();
        assert!(warm.warm && !cold.warm);
        assert!(warm.predicted_finish_ms < cold.predicted_finish_ms);
        assert_eq!(c.status().total_active_requests, 1);
        drop(lease);
    }

    #[tokio::test]
    async fn shadow_rejects_stale_hints_and_held_nodes() {
        let c = pool(2);
        enable_shadow(&c);
        let key = prefix("a", "q", PROMPT).unwrap();
        c.inner.write().unwrap().serial.hints.push_back((
            key,
            "http://a".into(),
            Instant::now() - HINT_TTL - Duration::from_secs(1),
        ));
        let (_node, lease) = request(&c, "a", 0).await;
        assert!(shadow_scores(&c).unwrap().iter().all(|s| !s.warm));
        drop(lease);

        c.update_node_fields("a", &json!({"hold": true}));
        c.inner
            .write()
            .unwrap()
            .serial
            .hints
            .push_back((key, "http://a".into(), Instant::now()));
        let (_node, lease) = request(&c, "a", 0).await;
        let scores = shadow_scores(&c).unwrap();
        assert_eq!(scores.len(), 1);
        assert_eq!(scores[0].node, "b");
        assert!(!scores[0].warm);
        drop(lease);
    }

    #[tokio::test]
    async fn shadow_never_changes_live_order_or_leases_and_keeps_priority() {
        let c = pool(2);
        let mut before = Vec::new();
        for _ in 0..2 {
            let (node, lease) = request(&c, "a", 0).await;
            before.push(node.name);
            drop(lease);
        }
        enable_shadow(&c);
        let mut after = Vec::new();
        for _ in 0..2 {
            let (node, lease) = request(&c, "a", 0).await;
            after.push(node.name);
            assert_eq!(c.status().total_active_requests, 1);
            drop(lease);
            assert_eq!(c.status().total_active_requests, 0);
        }
        assert_eq!(before, after);

        c.apply_routing_groups(&[RoutingGroupRecord {
            name: "q".into(),
            members_json: r#"["b","a"]"#.into(),
            strategy: "priority".into(),
            description: String::new(),
            updated_at: 1.0,
        }]);
        let (node, lease) = request(&c, "a", 0).await;
        assert_eq!(node.name, "b");
        assert_eq!(shadow_scores(&c).unwrap()[0].node, "b");
        drop(lease);
    }

    #[tokio::test]
    async fn shadow_trace_is_bounded_and_carries_no_private_inputs() {
        let c = pool(1);
        enable_shadow(&c);
        for _ in 0..MAX_SHADOW_TRACE + 2 {
            drop(request(&c, "private-user", 0).await);
        }
        let trace = shadow_trace(&c);
        assert_eq!(trace.len(), MAX_SHADOW_TRACE);
        assert!(trace
            .iter()
            .all(|t| t.eligible == 1 && t.actual == "a" && t.fastest.as_deref() == Some("a")));
        let debug = format!("{trace:?}");
        assert!(!debug.contains("private-user"));
        assert!(!debug.contains("remember this"));
    }

    #[tokio::test]
    async fn shadow_trace_breaks_ties_by_live_order_without_rerouting() {
        let c = pool(2);
        enable_shadow(&c);
        let (_node, lease) = request(&c, "a", 0).await;
        let order: Vec<String> = shadow_scores(&c)
            .unwrap()
            .iter()
            .map(|s| s.node.clone())
            .collect();
        drop(lease);
        c.inner.write().unwrap().serial.observed.clear();
        let (_node, lease) = request(&c, "a", 0).await;
        let scores = shadow_scores(&c).unwrap();
        let trace = shadow_trace(&c);
        let last = trace.last().unwrap();
        assert_eq!(last.fastest.as_deref(), Some(scores[0].node.as_str()));
        assert!(last.tied);
        assert_eq!(last.actual, order[1]);
        assert_eq!(last.actual_ms, scores[1].predicted_finish_ms);
        assert_ne!(Some(last.actual.as_str()), last.fastest.as_deref());
        drop(lease);
    }

    #[tokio::test]
    async fn shadow_trace_ignores_stale_hints_and_held_peers() {
        let c = pool(2);
        enable_shadow(&c);
        let (_node, lease) = request(&c, "a", 0).await;
        let order: Vec<String> = shadow_scores(&c)
            .unwrap()
            .iter()
            .map(|s| s.node.clone())
            .collect();
        drop(lease);
        let key = prefix("a", "q", PROMPT).unwrap();
        {
            let mut inner = c.inner.write().unwrap();
            inner.serial.observed.clear();
            inner.serial.hints.push_back((
                key,
                format!("http://{}", order[1]),
                Instant::now() - HINT_TTL - Duration::from_secs(1),
            ));
        }
        let (_node, lease) = request(&c, "a", 0).await;
        let scores = shadow_scores(&c).unwrap();
        assert!(scores.iter().all(|s| !s.warm));
        assert_eq!(
            shadow_trace(&c).last().unwrap().fastest.as_deref(),
            Some(scores[0].node.as_str())
        );
        drop(lease);

        c.update_node_fields(&order[1], &json!({"hold": true}));
        c.inner.write().unwrap().serial.observed.clear();
        let (_node, lease) = request(&c, "a", 0).await;
        let scores = shadow_scores(&c).unwrap();
        assert_eq!(scores.len(), 1);
        assert_eq!(scores[0].node, order[0]);
        let mut trace = shadow_trace(&c);
        let last = trace.pop().unwrap();
        assert_eq!(last.eligible, 1);
        assert_eq!(last.fastest.as_deref(), Some(order[0].as_str()));
        drop(lease);
    }

    #[tokio::test]
    async fn shadow_trace_stays_in_the_priority_tier_and_live_order() {
        let c = pool(2);
        enable_shadow(&c);
        c.apply_routing_groups(&[RoutingGroupRecord {
            name: "q".into(),
            members_json: r#"["b","a"]"#.into(),
            strategy: "priority".into(),
            description: String::new(),
            updated_at: 1.0,
        }]);
        c.inner.write().unwrap().serial.observed.insert(
            "http://a".into(),
            ServiceSample {
                mean_ms: 1.0,
                samples: 1,
            },
        );
        let (node, lease) = request(&c, "a", 0).await;
        assert_eq!(node.name, "b");
        let scores = shadow_scores(&c).unwrap();
        assert_eq!(
            scores.iter().map(|s| s.node.as_str()).collect::<Vec<_>>(),
            vec!["b", "a"]
        );
        assert!(scores[1].predicted_finish_ms < scores[0].predicted_finish_ms);
        let trace = shadow_trace(&c);
        let last = trace.last().unwrap();
        assert_eq!(last.eligible, 1);
        assert_eq!(last.actual, "b");
        assert_eq!(last.fastest.as_deref(), Some("b"));
        drop(lease);
    }

    #[tokio::test]
    async fn shadow_is_off_by_default() {
        let c = pool(1);
        let (_node, lease) = request(&c, "a", 0).await;
        assert!(shadow_scores(&c).is_none());
        assert!(shadow_trace(&c).is_empty());
        drop(lease);
    }

    #[tokio::test]
    async fn warm_prefix_hint_beats_cold_idle_peer_when_slots_free() {
        let c = ClusterState::with_serial_models(QWEN4);
        c.apply_heartbeat(
            "a",
            &json!({"url":"http://a", "models":[{"id":QWEN4,"dispatch_concurrency":2}]}),
            1.0,
        );
        c.apply_heartbeat(
            "b",
            &json!({"url":"http://b", "models":[{"id":QWEN4,"dispatch_concurrency":2}]}),
            1.0,
        );
        // Seed warm prefix hint on node "a" and hold 1 active lease on "a" (still has 1 free slot).
        let key = prefix("u1", QWEN4, PROMPT).unwrap();
        c.inner
            .write()
            .unwrap()
            .serial
            .hints
            .push_back((key, "http://a".into(), Instant::now()));
        let (first, l1) = c.reserve(QWEN4, None, &[], Some(("u1", 0)), PROMPT).await.unwrap();
        assert_eq!(first.name, "a");
        // Node "a" has active_requests=1 (free_slots=1), node "b" is idle (active_requests=0).
        // Second request with same warm prefix must still route to KV-holding peer "a".
        let (second, l2) = c.reserve(QWEN4, None, &[], Some(("u1", 0)), PROMPT).await.unwrap();
        assert_eq!(second.name, "a");
        drop((l1, l2));
    }

    #[test]
    fn prompt_cache_key_determines_prefix_hash() {
        let a = serde_json::json!({
            "model": "qwen4",
            "prompt_cache_key": "sess-alpha",
            "messages": [{"role": "user", "content": "first message"}]
        });
        let b = serde_json::json!({
            "model": "qwen4",
            "prompt_cache_key": "sess-alpha",
            "messages": [{"role": "user", "content": "completely different message"}]
        });
        let c = serde_json::json!({
            "model": "qwen4",
            "prompt_cache_key": "sess-beta",
            "messages": [{"role": "user", "content": "first message"}]
        });
        let ha = prefix_from_value("u1", "qwen4", &a);
        let hb = prefix_from_value("u1", "qwen4", &b);
        let hc = prefix_from_value("u1", "qwen4", &c);
        assert!(ha.is_some());
        assert_eq!(ha, hb);
        assert_ne!(ha, hc);
    }

    #[test]
    fn session_id_affinity_takes_precedence_and_is_deterministic() {
        let body = serde_json::json!({
            "prompt_cache_key": "cache-key-1",
            "messages": [{"role": "user", "content": "hello world"}]
        });
        let h_sid1 = affinity_key("u1", "gemma-4", Some("sess-abc"), &[], Some(&body)).unwrap();
        let h_sid2 = affinity_key("u1", "gemma-4", Some("sess-abc"), &[], Some(&body)).unwrap();
        let h_body = affinity_key("u1", "gemma-4", None, &[], Some(&body)).unwrap();
        assert_eq!(h_sid1, h_sid2);
        assert_ne!(h_sid1, h_body);
        // Works even for anonymous user when explicit session header is supplied
        assert!(affinity_key("", "gemma-4", Some("sess-anon"), &[], Some(&body)).is_some());
    }
}
