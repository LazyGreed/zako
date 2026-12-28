use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::{watch, Mutex, Notify};

use crate::domain::{
    ModelCapabilities, ModelInfo, ModelPoolEntry, SlotState, WorkerError, WorkerResult,
};
use crate::engine::EngineHandle;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Factory trait allowing the pool to load real subprocess engines or mock UDS engines in tests.
pub trait EngineFactory: Send + Sync {
    fn load<'a>(&'a self, entry: &'a ModelPoolEntry) -> BoxFuture<'a, WorkerResult<EngineHandle>>;
}

/// Default production factory spawning engine subprocesses with `--ipc-uds <path>`.
#[derive(Clone)]
pub struct SubprocessEngineFactory {
    ready_timeout: Duration,
    shm_dir: std::path::PathBuf,
}

impl Default for SubprocessEngineFactory {
    fn default() -> Self {
        Self {
            ready_timeout: Duration::ZERO,
            shm_dir: std::path::PathBuf::from("/dev/shm"),
        }
    }
}

impl SubprocessEngineFactory {
    pub fn new(ready_timeout: Duration) -> Self {
        Self {
            ready_timeout,
            shm_dir: std::path::PathBuf::from("/dev/shm"),
        }
    }

    pub fn with_shm_dir(mut self, shm_dir: std::path::PathBuf) -> Self {
        if !shm_dir.as_os_str().is_empty() {
            self.shm_dir = shm_dir;
        }
        self
    }
}

impl EngineFactory for SubprocessEngineFactory {
    fn load<'a>(&'a self, entry: &'a ModelPoolEntry) -> BoxFuture<'a, WorkerResult<EngineHandle>> {
        let timeout = if self.ready_timeout.is_zero() {
            Duration::from_secs(180)
        } else {
            self.ready_timeout
        };
        let shm_dir = self.shm_dir.clone();
        Box::pin(async move {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT_SOCKET: AtomicU64 = AtomicU64::new(0);
            let uds_path = shm_dir.join(format!(
                "zako_ipc_{}_{}_{}.sock",
                std::process::id(),
                NEXT_SOCKET.fetch_add(1, Ordering::Relaxed),
                entry.model_id.replace('/', "_")
            ));
            EngineHandle::spawn_subprocess(entry, uds_path, timeout).await
        })
    }
}

/// Aggregated pool snapshot used by `/health` and cluster heartbeats.
#[derive(Debug, Clone)]
pub struct PoolHealthSnapshot {
    pub ready: bool,
    pub default_model: Option<String>,
    pub loaded_models: usize,
    pub free_slots: usize,
    pub max_slots: usize,
    pub active_requests: usize,
    pub queued_requests: usize,
    pub memory_used_gib: f64,
    pub memory_budget_gib: f64,
    pub evictions: u64,
    pub model_ids: Vec<String>,
    pub model_slots: HashMap<String, u32>,
    pub models: Vec<ModelInfo>,
}

fn replica_candidate(entry: &ModelPoolEntry) -> bool {
    entry.model_id == "qwen4-35b-a3b"
        && !entry.is_lamq14()
        && !entry.supports_audio()
        && !entry.supports_vision()
        && entry.vision.is_none()
        && entry
            .resolve_engine_binary()
            .as_deref()
            .and_then(|p| p.file_name())
            == Some(std::ffi::OsStr::new("zako-core"))
        && !entry.extra_args.iter().any(|arg| {
            matches!(
                arg.split('=').next(),
                Some(
                    "--max-slots" | "--ipc-uds" | "--max-seq" | "--vision" | "--ipc-batch"
                        | "--serve-batch" | "--serve-stdin"
                )
            )
        })
}

pub(crate) fn native_batch(entry: &ModelPoolEntry) -> bool {
    std::env::var("ZAKO_QWEN4_NATIVE_BATCH").as_deref() == Ok("1") && replica_candidate(entry)
}

struct PoolSlot {
    native: bool,
    replicate: bool,
    entry: ModelPoolEntry,
    effective_max_slots: u32,
    estimated_memory_gib: f64,
    capabilities: ModelCapabilities,
    state: SlotState,
    engine: Option<EngineHandle>,
    last_used: Instant,
    active_requests: u64,
    load_count: u64,
    unload_count: u64,
    load_notify: Arc<Notify>,
    load_result_rx: Option<watch::Receiver<Option<Result<(), String>>>>,
}

impl PoolSlot {
    fn is_loaded(&self) -> bool {
        self.state == SlotState::Ready && self.engine.as_ref().is_some_and(EngineHandle::is_alive)
    }

    fn reserves_memory(&self) -> bool {
        matches!(self.state, SlotState::Ready | SlotState::Loading | SlotState::Parked | SlotState::Evicting)
    }

    fn begin_eviction(&mut self) -> Option<EngineHandle> {
        let engine = self.engine.take()?;
        self.state = SlotState::Evicting;
        Some(engine)
    }

    fn to_model_info(&self) -> ModelInfo {
        let loaded = self.is_loaded();
        let idle_seconds = if loaded && self.active_requests == 0 {
            (self.last_used.elapsed().as_secs_f64() * 10.0).round() / 10.0
        } else {
            0.0
        };
        let default_max_tokens = self.entry.default_max_tokens();
        let max_output_tokens = default_max_tokens.min(32768);
        let paired = (self.replicate || self.native)
            && loaded
            && self.engine.as_ref().is_some_and(EngineHandle::has_live_pair);
        let slots = if self.replicate || self.native {
            1 + u32::from(paired)
        } else {
            self.effective_max_slots
        };
        let available_slots = slots
            .saturating_sub(self.active_requests as u32);
        // A live pair shares one batch scheduler across two dispatch connections.
        let execution_slots = if paired { 1 } else { slots };
        let kv_str = self.entry.kv.as_str().to_string();
        ModelInfo {
            id: self.entry.model_id.clone(),
            object: "model",
            owned_by: "zako",
            state: self.state,
            engine_state: self.state,
            ready: loaded || self.entry.lazy_load,
            engine_loaded: loaded,
            resident: self.entry.resident,
            pin: self.entry.resident,
            lazy_load: self.entry.lazy_load,
            idle_timeout_sec: self.entry.idle_timeout_sec,
            idle_seconds,
            load_count: self.load_count,
            unload_count: self.unload_count,
            active_requests: self.active_requests,
            max_seq: self.entry.max_seq,
            context_window: self.entry.max_seq,
            max_output_tokens,
            default_max_tokens,
            max_slots: slots,
            execution_slots,
            dispatch_concurrency: paired.then_some(2),
            max_concurrent: slots,
            available_slots,
            estimated_memory_gib: self.estimated_memory_gib,
            max_memory_gib: self.entry.max_memory_gib,
            supports_vision: self.capabilities.supports_vision,
            supports_audio: self.capabilities.supports_audio,
            supports_thinking: self.entry.supports_thinking(),
            default_reasoning_effort: self.entry.effective_reasoning_effort().to_string(),
            reasoning_efforts: self.entry.reasoning_efforts(),
            kv: kv_str.clone(),
            kv_mode: kv_str,
            keep_l0_k: self.entry.keep_l0_k && !matches!(self.entry.kv, crate::domain::config::KvMode::Bf16 | crate::domain::config::KvMode::Fp16),
            family: Some(self.entry.effective_family()),
            track: self.entry.track.clone(),
            weight_format: self.entry.weight_format.clone(),
            aliases: self.entry.aliases.clone(),
            metadata_source: "worker",
        }
    }
}

struct PoolInner {
    memory_budget_gib: f64,
    default_model: Option<String>,
    slots: HashMap<String, PoolSlot>,
    aliases: HashMap<String, String>,
    factory: Arc<dyn EngineFactory>,
    evictions: u64,
    queued_requests: usize,
}

impl PoolInner {
    fn resolve_id(&self, requested: &str) -> Option<String> {
        if self.slots.contains_key(requested) {
            return Some(requested.to_string());
        }
        if let Some(canonical) = self.aliases.get(requested) {
            return Some(canonical.clone());
        }
        let low = requested.to_ascii_lowercase();
        for (id, slot) in &self.slots {
            if id.to_ascii_lowercase() == low {
                return Some(id.clone());
            }
            if slot.entry.aliases.iter().any(|a| a.to_ascii_lowercase() == low) {
                return Some(id.clone());
            }
        }
        None
    }

    fn loaded_memory_gib(&self) -> f64 {
        let sum: f64 = self
            .slots
            .values()
            .filter(|s| s.reserves_memory())
            .map(|s| s.estimated_memory_gib)
            .sum();
        if sum <= 0.0 { 0.0 } else { sum }
    }

    fn loaded_count(&self) -> usize {
        self.slots
            .values()
            .filter(|s| s.is_loaded())
            .count()
    }

    /// Select LRU non-resident, idle loaded slots to evict until `needed_gib` fits within budget.
    fn pick_lru_evictions(&self, target_id: &str, needed_gib: f64) -> WorkerResult<Vec<String>> {
        let mut used: f64 = self
            .slots
            .iter()
            .filter(|(id, s)| id.as_str() != target_id && s.reserves_memory())
            .map(|(_, s)| s.estimated_memory_gib)
            .sum();
        if used <= 0.0 {
            used = 0.0;
        }
        if used + needed_gib <= self.memory_budget_gib {
            return Ok(Vec::new());
        }

        let mut candidates: Vec<(String, Instant, f64)> = self
            .slots
            .iter()
            .filter(|(id, slot)| {
                id.as_str() != target_id
                    && !slot.entry.resident
                    && slot.active_requests == 0
                    && matches!(slot.state, SlotState::Ready | SlotState::Parked)
            })
            .map(|(id, slot)| (id.clone(), slot.last_used, slot.estimated_memory_gib))
            .collect();

        // Oldest `last_used` first (LRU).
        candidates.sort_by_key(|(_, ts, _)| *ts);

        let mut to_evict = Vec::new();
        for (id, _, mem) in candidates {
            if used + needed_gib <= self.memory_budget_gib {
                break;
            }
            used -= mem;
            to_evict.push(id);
        }

        if used + needed_gib > self.memory_budget_gib {
            return Err(WorkerError::InsufficientMemory {
                needed_gib: used + needed_gib,
                budget_gib: self.memory_budget_gib,
            });
        }
        Ok(to_evict)
    }
}

/// Multi-model LRU VRAM eviction pool with idle-timeout reaping.
#[derive(Clone)]
pub struct ModelPool {
    inner: Arc<Mutex<PoolInner>>,
    /// Serializes engine subprocess spawns & GPU weight streaming per worker so two
    /// concurrent cold loads never thrash the GPU/UMA bus or blow past VRAM headroom.
    load_gate: Arc<Mutex<()>>,
}

impl ModelPool {
    pub fn new(
        memory_budget_gib: f64,
        default_model: Option<String>,
        entries: Vec<ModelPoolEntry>,
        factory: Arc<dyn EngineFactory>,
    ) -> Self {
        let mut slots = HashMap::new();
        let mut aliases = HashMap::new();
        let now = Instant::now();

        let opted_in = std::env::var("ZAKO_QWEN4_REPLICAS").as_deref() == Ok("2");
        for entry in entries {
            let native = native_batch(&entry);
            let replicate = !native && opted_in && replica_candidate(&entry);
            let effective_max_slots = if native {
                2
            } else if replicate {
                1
            } else {
                entry.effective_max_slots(memory_budget_gib)
            };
            let estimated_memory_gib = entry.estimated_memory_gib(effective_max_slots);
            let capabilities = ModelCapabilities {
                supports_vision: entry.supports_vision(),
                supports_audio: entry.supports_audio(),
                supports_embed: entry.supports_embed(),
                supports_rerank: entry.supports_rerank(),
            };
            for a in &entry.aliases {
                aliases.insert(a.clone(), entry.model_id.clone());
            }
            slots.insert(
                entry.model_id.clone(),
                PoolSlot {
                    native,
                    replicate,
                    entry,
                    effective_max_slots,
                    estimated_memory_gib,
                    capabilities,
                    state: SlotState::Unloaded,
                    engine: None,
                    last_used: now,
                    active_requests: 0,
                    load_count: 0,
                    unload_count: 0,
                    load_notify: Arc::new(Notify::new()),
                    load_result_rx: None,
                },
            );
        }

        Self {
            load_gate: Arc::new(Mutex::new(())),
            inner: Arc::new(Mutex::new(PoolInner {
                memory_budget_gib,
                default_model,
                slots,
                aliases,
                factory,
                evictions: 0,
                queued_requests: 0,
            })),
        }
    }

    pub async fn list_models(&self) -> Vec<ModelInfo> {
        let guard = self.inner.lock().await;
        let mut out: Vec<ModelInfo> = guard.slots.values().map(PoolSlot::to_model_info).collect();
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }

    pub async fn memory_stats(&self) -> (usize, f64, f64, u64) {
        let guard = self.inner.lock().await;
        let used_gib = (guard.loaded_memory_gib() * 10_000.0).round() / 10_000.0;
        let used_gib = if used_gib <= 0.0 { 0.0 } else { used_gib };
        (
            guard.loaded_count(),
            used_gib,
            guard.memory_budget_gib,
            guard.evictions,
        )
    }

    pub async fn health_snapshot(&self) -> PoolHealthSnapshot {
        let guard = self.inner.lock().await;
        let mut models: Vec<ModelInfo> = guard.slots.values().map(PoolSlot::to_model_info).collect();
        models.sort_by(|a, b| a.id.cmp(&b.id));

        let loaded_models = guard.loaded_count();
        let used_gib = (guard.loaded_memory_gib() * 10_000.0).round() / 10_000.0;
        let memory_used_gib = if used_gib <= 0.0 { 0.0 } else { used_gib };

        let mut max_slots_total: usize = 0;
        let mut active_total: usize = 0;
        let mut model_ids = Vec::with_capacity(models.len());
        let mut model_slots = HashMap::with_capacity(models.len());

        for m in &models {
            model_ids.push(m.id.clone());
            model_slots.insert(m.id.clone(), m.max_slots);
            max_slots_total = max_slots_total.saturating_add(m.max_slots as usize);
            active_total = active_total.saturating_add(m.active_requests as usize);
        }

        // Worker is ready if at least one model is configured (lazy_load models load on demand)
        // and either a model is loaded or lazy_load is enabled on at least one model.
        let ready = !models.is_empty() && (loaded_models > 0 || models.iter().any(|m| m.lazy_load));
        let free_slots = max_slots_total.saturating_sub(active_total);

        PoolHealthSnapshot {
            ready,
            default_model: guard.default_model.clone(),
            loaded_models,
            free_slots,
            max_slots: max_slots_total,
            active_requests: active_total,
            queued_requests: guard.queued_requests,
            memory_used_gib,
            memory_budget_gib: guard.memory_budget_gib,
            evictions: guard.evictions,
            model_ids,
            model_slots,
            models,
        }
    }

    pub async fn default_model_id(&self) -> Option<String> {
        self.inner.lock().await.default_model.clone()
    }

    pub async fn model_entry(&self, model_id: &str) -> WorkerResult<ModelPoolEntry> {
        let guard = self.inner.lock().await;
        let canonical = guard
            .resolve_id(model_id)
            .ok_or_else(|| WorkerError::ModelNotFound(model_id.to_string()))?;
        Ok(guard.slots[&canonical].entry.clone())
    }

    /// Eagerly load any configured models with `lazy_load == false` or `resident == true`.
    pub async fn preload_eager_models(&self) {
        let eager_ids: Vec<String> = {
            let guard = self.inner.lock().await;
            guard
                .slots
                .values()
                .filter(|s| !s.entry.lazy_load || s.entry.resident)
                .map(|s| s.entry.model_id.clone())
                .collect()
        };
        for id in eager_ids {
            match self.acquire(&id, false, false).await {
                Ok(_) => self.release(&id).await,
                Err(e) => eprintln!("[pool] eager load failed for '{id}': {e}"),
            }
        }
    }

    // Keep memory reserved until all child processes and sockets are gone.
    //
    // The completion runs in its own task: if the caller is aborted (dropped
    // future) the child shutdown still finishes and the slot still leaves
    // `Evicting`, so the reservation is never leaked and waiters wake.
    async fn finish_evictions(&self, handles: Vec<(String, EngineHandle)>) {
        if handles.is_empty() {
            return;
        }
        let pool = self.clone();
        let completion = tokio::spawn(async move { pool.complete_evictions(handles).await });
        let _ = completion.await;
    }

    // Already owned by a detached task; callers await it only for ordering.
    // Stop all handles concurrently so draining N engines takes max(stop_time).
    async fn complete_evictions(&self, handles: Vec<(String, EngineHandle)>) {
        let mut join_set = tokio::task::JoinSet::new();
        for (id, handle) in handles {
            let pool = self.clone();
            join_set.spawn(async move {
                handle.shutdown().await;
                let mut guard = pool.inner.lock().await;
                if let Some(slot) = guard.slots.get_mut(&id) {
                    slot.state = SlotState::Unloaded;
                    slot.unload_count = slot.unload_count.saturating_add(1);
                    slot.load_notify.notify_waiters();
                }
            });
        }
        while join_set.join_next().await.is_some() {}
    }

    pub async fn unload(&self, model_id: &str) -> WorkerResult<()> {
        let (id, handle) = {
            let mut guard = self.inner.lock().await;
            let id = guard.resolve_id(model_id)
                .ok_or_else(|| WorkerError::ModelNotFound(model_id.to_owned()))?;
            let slot = guard.slots.get_mut(&id).unwrap();
            if slot.entry.resident || slot.active_requests > 0
                || matches!(slot.state, SlotState::Loading | SlotState::Evicting)
            {
                return Err(WorkerError::ModelConflict);
            }
            let Some(handle) = slot.begin_eviction() else {
                return Ok(());
            };
            (id, handle)
        };
        self.finish_evictions(vec![(id, handle)]).await;
        Ok(())
    }

    /// Reap idle non-resident models whose idle timeout has elapsed.
    pub async fn reap_idle_once(&self) -> Vec<String> {
        let mut handles = Vec::new();
        {
            let mut guard = self.inner.lock().await;
            for (id, slot) in guard.slots.iter_mut() {
                if !slot.entry.resident && slot.entry.idle_timeout_sec > 0
                    && slot.active_requests == 0
                    && matches!(slot.state, SlotState::Ready | SlotState::Parked)
                    && slot.last_used.elapsed() >= Duration::from_secs(slot.entry.idle_timeout_sec)
                {
                    if let Some(handle) = slot.begin_eviction() {
                        handles.push((id.clone(), handle));
                    }
                }
            }
        }
        let ids = handles.iter().map(|(id, _)| id.clone()).collect();
        self.finish_evictions(handles).await;
        ids
    }

    /// Spawn a background task that periodically unloads idle non-resident models.
    pub fn spawn_idle_reaper(
        &self,
        check_interval: Duration,
        mut shutdown_rx: tokio::sync::watch::Receiver<bool>,
    ) -> tokio::task::JoinHandle<()> {
        let pool = self.clone();
        let interval = check_interval.max(Duration::from_secs(1));
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            ticker.tick().await;
            loop {
                tokio::select! {
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    _ = ticker.tick() => {
                        let reaped = pool.reap_idle_once().await;
                        for id in reaped {
                            eprintln!("[pool] idle-unloaded model '{id}'");
                        }
                    }
                }
            }
        })
    }

    /// Acquire a loaded `EngineHandle`, evicting LRU non-resident models if needed to stay within `memory_budget_gib`.
    pub async fn acquire(
        &self,
        model_id: &str,
        require_vision: bool,
        require_audio: bool,
    ) -> WorkerResult<(ModelPoolEntry, EngineHandle)> {
        loop {
            let pending = {
                let mut guard = self.inner.lock().await;
                let canonical = guard
                    .resolve_id(model_id)
                    .ok_or_else(|| WorkerError::ModelNotFound(model_id.to_string()))?;

                let (caps, needed_gib, state, is_alive, entry, effective_slots, load_notify, load_result_rx) = {
                    let slot = guard.slots.get(&canonical).unwrap();
                    (
                        slot.capabilities,
                        slot.estimated_memory_gib,
                        slot.state,
                        slot.engine.as_ref().is_some_and(EngineHandle::is_alive),
                        slot.entry.clone(),
                        slot.effective_max_slots,
                        Arc::clone(&slot.load_notify),
                        slot.load_result_rx.clone(),
                    )
                };

                if require_vision && !caps.supports_vision {
                    return Err(WorkerError::UnsupportedCapability(format!(
                        "model '{canonical}' does not support vision"
                    )));
                }
                if require_audio && !caps.supports_audio {
                    return Err(WorkerError::UnsupportedCapability(format!(
                        "model '{canonical}' does not support audio"
                    )));
                }

                if state == SlotState::Ready && is_alive {
                    let slot = guard.slots.get_mut(&canonical).unwrap();
                    slot.last_used = Instant::now();
                    slot.active_requests += 1;
                    let handle = slot.engine.clone().unwrap();
                    return Ok((entry, handle));
                }

                if state == SlotState::Loading {
                    // Singleflight: await the broadcast outcome of the in-flight load so
                    // concurrent waiters receive errors immediately instead of retrying back-to-back.
                    if let Some(mut rx) = load_result_rx {
                        guard.queued_requests += 1;
                        drop(guard);
                        let outcome = loop {
                            if let Some(res) = rx.borrow().clone() {
                                break Some(res);
                            }
                            if rx.changed().await.is_err() {
                                break None;
                            }
                        };
                        {
                            let mut g = self.inner.lock().await;
                            g.queued_requests = g.queued_requests.saturating_sub(1);
                        }
                        match outcome {
                            Some(Ok(())) => continue,
                            Some(Err(msg)) => return Err(WorkerError::Internal(msg)),
                            None => return Err(WorkerError::Internal("engine load task failed".into())),
                        }
                    }
                    let wait = load_notify.notified_owned();
                    drop(guard);
                    wait.await;
                    continue;
                } else if state == SlotState::Evicting {
                    // Wait for eviction to complete before starting a fresh load.
                    let wait = load_notify.notified_owned();
                    drop(guard);
                    wait.await;
                    continue;
                } else {
                    let native = guard.slots[&canonical].native;
                    let replicate = guard.slots[&canonical].replicate;
                    let single = if replicate {
                        entry.estimated_memory_gib(1)
                    } else {
                        needed_gib
                    };
                    if let Some(cap) = entry
                        .max_memory_gib
                        .filter(|&cap| (replicate || native) && single > cap)
                    {
                        return Err(WorkerError::InsufficientMemory {
                            needed_gib: single,
                            budget_gib: cap,
                        });
                    }
                    let pair = single * 2.0;
                    let pair_evictions =
                        if replicate && entry.max_memory_gib.is_none_or(|cap| pair <= cap) {
                            guard.pick_lru_evictions(&canonical, pair).ok()
                        } else {
                            None
                        };
                    let launch_pair = pair_evictions.is_some();
                    let evict_ids = match pair_evictions {
                        Some(ids) => ids,
                        None => guard.pick_lru_evictions(&canonical, single)?,
                    };
                    let mut evict_handles = Vec::with_capacity(evict_ids.len());
                    for eid in evict_ids {
                        if let Some(eslot) = guard.slots.get_mut(&eid) {
                            if let Some(h) = eslot.begin_eviction() {
                                evict_handles.push((eid, h));
                            }
                            guard.evictions += 1;
                        }
                    }

                    let (load_tx, load_rx) = watch::channel::<Option<Result<(), String>>>(None);
                    let slot = guard.slots.get_mut(&canonical).unwrap();
                    let dead = slot.engine.take();
                    slot.estimated_memory_gib = if launch_pair { pair } else { single };
                    slot.state = SlotState::Loading;
                    slot.load_result_rx = Some(load_rx);
                    let factory = Arc::clone(&guard.factory);
                    let mut load_entry = entry;
                    load_entry.max_slots = effective_slots;
                    // The load owns the transition, never a request lease. If the initiating
                    // caller disconnects, shutdown and load still finish and wake all waiters.
                    let pool = self.clone();
                    tokio::spawn(async move {
                        let _load_guard = pool.load_gate.lock().await;
                        pool.complete_evictions(evict_handles).await;
                        if let Some(dead) = dead {
                            dead.shutdown().await;
                        }
                        let mut result = factory.load(&load_entry).await;
                        if native {
                            if let Ok(first) = &mut result {
                                if let Err(err) = first.connect_batch_peer(load_entry.max_seq).await {
                                    first.shutdown().await;
                                    result = Err(err);
                                }
                            }
                        }
                        let mut reserved = single;
                        if let Ok(first) = &mut result {
                            if launch_pair {
                                match factory.load(&load_entry).await {
                                    Ok(second) => {
                                        first.pair(second);
                                        reserved = pair;
                                    }
                                    Err(err) => {
                                        tracing::warn!(%err, "second Qwen4 process failed, using one")
                                    }
                                }
                            }
                        }
                        let mut guard = pool.inner.lock().await;
                        let slot = guard.slots.get_mut(&canonical).unwrap();
                        slot.estimated_memory_gib = reserved;
                        slot.load_result_rx = None;
                        let (broadcast, status) = match result {
                            Ok(handle) => {
                                slot.engine = Some(handle);
                                slot.state = SlotState::Ready;
                                slot.last_used = Instant::now();
                                slot.load_count = slot.load_count.saturating_add(1);
                                (Ok(()), Ok(()))
                            }
                            Err(err) => {
                                slot.engine = None;
                                slot.state = SlotState::Failed;
                                let msg = err.to_string();
                                (Err(msg), Err(err))
                            }
                        };
                        let _ = load_tx.send(Some(broadcast));
                        slot.load_notify.notify_waiters();
                        status
                    })
                }
            };
            pending.await.map_err(|_| WorkerError::Internal("engine load task failed".into()))??;
            // Only a still-live caller can take a lease in the Ready branch above.
        }
    }

    pub async fn release(&self, model_id: &str) {
        let mut guard = self.inner.lock().await;
        if let Some(canonical) = guard.resolve_id(model_id) {
            if let Some(slot) = guard.slots.get_mut(&canonical) {
                slot.active_requests = slot.active_requests.saturating_sub(1);
                slot.last_used = Instant::now();
            }
        }
    }

    /// Shutdown all loaded engine subprocesses cleanly.
    pub async fn shutdown_all(&self) {
        let handles = {
            let mut guard = self.inner.lock().await;
            guard.slots.iter_mut().filter_map(|(id, slot)| {
                slot.begin_eviction().map(|h| (id.clone(), h))
            }).collect()
        };
        self.finish_evictions(handles).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex as StdMutex;

    use tokio::sync::watch;
    use zako_ipc::{AddRequest, DoneStats, ReadyInfo, ZkipFrame, ZkipMessage, ZkipServer};

    use crate::engine::EngineEvent;

    fn entry(id: &str) -> ModelPoolEntry {
        serde_json::from_value(serde_json::json!({
            "model_id": id,
            "max_seq": 4096,
            "max_slots": 4,
            "lazy_load": false,
            "weights_gib": 1.0,
            "num_layers": 8,
            "num_kv_heads": 4,
            "head_dim": 512,
        }))
        .unwrap()
    }

    fn request() -> AddRequest {
        AddRequest {
            max_new: 8,
            temperature: 0.0,
            think_temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: 0,
            think_budget: 0,
            grammar_mode: 0,
            mode_id: 0,
            stop_ids: Vec::new(),
            prompt_ids: vec![1],
            vis_shm: String::new(),
            schema_keys: String::new(),
            top_logprobs: 0,
        }
    }

    fn done_stats() -> DoneStats {
        DoneStats {
            completion_tokens: 1,
            cached_tokens: 0,
            prefill_tps: 1000.0,
            decode_tps: 100.0,
            avg_accept: 1.0,
            prefix_hit_ns: 0,
            vram_mib: 1024.0,
            think_loop_cuts: 0,
        }
    }

    async fn until_killed(mut rx: watch::Receiver<bool>) {
        loop {
            if *rx.borrow_and_update() {
                return;
            }
            if rx.changed().await.is_err() {
                // The test still owns the server through other clones; wait forever.
                std::future::pending::<()>().await;
            }
        }
    }

    /// Minimal ZKIP engine. Add replies with one token, then either Done or a hold
    /// until `kill()` drops the connection, simulating a process exit.
    struct MockEngine {
        path: PathBuf,
        kill_tx: watch::Sender<bool>,
    }

    impl MockEngine {
        fn kill(&self) {
            let _ = self.kill_tx.send(true);
        }
    }

    fn spawn_mock(tag: &str, hold: bool) -> (MockEngine, Arc<AtomicUsize>) {
        static SEQ: AtomicUsize = AtomicUsize::new(1);
        let path = PathBuf::from(format!(
            "/dev/shm/zako_pool_test_{}_{}_{}.sock",
            std::process::id(),
            tag,
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let server = ZkipServer::bind_path(&path).expect("bind mock zkip uds");
        let (kill_tx, kill_rx) = watch::channel(false);
        let connections = Arc::new(AtomicUsize::new(0));
        let accepted = connections.clone();
        tokio::spawn(async move {
            loop {
                let conn = tokio::select! {
                    _ = until_killed(kill_rx.clone()) => break,
                    accepted = server.accept() => match accepted {
                        Ok(conn) => conn,
                        Err(_) => break,
                    },
                };
                accepted.fetch_add(1, Ordering::Relaxed);
                let kill_rx = kill_rx.clone();
                tokio::spawn(async move {
                    let mut conn = conn;
                    let ready = ZkipFrame::new(
                        0,
                        0,
                        ZkipMessage::Ready(ReadyInfo { max_slots: 4, max_ctx: 4096, caps_flags: 0 }),
                    );
                    if conn.write_frame(&ready).await.is_err() {
                        return;
                    }
                    loop {
                        let frame = tokio::select! {
                            _ = until_killed(kill_rx.clone()) => return,
                            frame = conn.read_frame() => match frame {
                                Ok(frame) => frame,
                                Err(_) => return,
                            },
                        };
                        match frame.message {
                            ZkipMessage::Add(_) => {
                                let tok = ZkipFrame::new(frame.req_id, 0, ZkipMessage::Tok(vec![7]));
                                if conn.write_frame(&tok).await.is_err() {
                                    return;
                                }
                                if hold {
                                    until_killed(kill_rx.clone()).await;
                                    return;
                                }
                                let done = ZkipFrame::new(frame.req_id, 0, ZkipMessage::Done(done_stats()));
                                let _ = conn.write_frame(&done).await;
                            }
                            ZkipMessage::Ping(payload) => {
                                let pong = ZkipFrame::new(frame.req_id, 0, ZkipMessage::Pong(payload));
                                let _ = conn.write_frame(&pong).await;
                            }
                            ZkipMessage::Cancel => {
                                let err = ZkipMessage::Err { code: 499, message: "cancelled".into() };
                                let _ = conn.write_frame(&ZkipFrame::new(frame.req_id, 0, err)).await;
                            }
                            ZkipMessage::Quit => return,
                            _ => {}
                        }
                    }
                });
            }
        });
        (MockEngine { path, kill_tx }, connections)
    }

    async fn wait_for_connections(connections: &AtomicUsize, expected: usize) {
        tokio::time::timeout(Duration::from_secs(2), async {
            while connections.load(Ordering::Relaxed) < expected {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("mock engine connections");
    }

    async fn next_event(rx: &mut tokio::sync::mpsc::Receiver<EngineEvent>) -> EngineEvent {
        tokio::time::timeout(Duration::from_secs(2), rx.recv())
            .await
            .expect("engine event")
            .expect("engine stream closed")
    }

    /// Fails the first load, then serves fresh mock engines.
    struct FlakyFactory {
        loads: AtomicUsize,
    }

    impl EngineFactory for FlakyFactory {
        fn load<'a>(&'a self, entry: &'a ModelPoolEntry) -> BoxFuture<'a, WorkerResult<EngineHandle>> {
            let index = self.loads.fetch_add(1, Ordering::Relaxed);
            Box::pin(async move {
                if index == 0 {
                    return Err(WorkerError::Internal("injected startup failure".into()));
                }
                let (mock, _) = spawn_mock(&entry.model_id, false);
                EngineHandle::connect_uds(mock.path.clone(), None, Duration::from_secs(2)).await
            })
        }
    }

    #[tokio::test]
    async fn startup_failure_marks_slot_failed_then_reloads() {
        let factory = Arc::new(FlakyFactory { loads: AtomicUsize::new(0) });
        let pool = ModelPool::new(64.0, None, vec![entry("flaky")], factory.clone());

        assert!(matches!(
            pool.acquire("flaky", false, false).await,
            Err(WorkerError::Internal(message)) if message.contains("startup failure")
        ));
        let snapshot = pool.health_snapshot().await;
        assert_eq!(snapshot.models[0].state, SlotState::Failed);
        assert_eq!(snapshot.active_requests, 0);
        assert_eq!(pool.memory_stats().await.0, 0, "failed load must not reserve memory");

        let (_, handle) = pool.acquire("flaky", false, false).await.unwrap();
        assert_eq!(factory.loads.load(Ordering::Relaxed), 2);
        let (_, mut stream) = handle.generate_stream(request()).await.unwrap();
        assert!(matches!(next_event(&mut stream).await, EngineEvent::Tokens { .. }));
        assert!(matches!(next_event(&mut stream).await, EngineEvent::Done(_)));
        pool.release("flaky").await;
        assert_eq!(pool.health_snapshot().await.active_requests, 0);
    }

    /// Hands out one prebuilt handle, so a paired handle can be installed in a slot.
    struct OnceFactory {
        handle: StdMutex<Option<EngineHandle>>,
    }

    impl EngineFactory for OnceFactory {
        fn load<'a>(&'a self, _entry: &'a ModelPoolEntry) -> BoxFuture<'a, WorkerResult<EngineHandle>> {
            Box::pin(async move {
                self.handle
                    .lock()
                    .unwrap()
                    .take()
                    .ok_or_else(|| WorkerError::Internal("already loaded".into()))
            })
        }
    }

    #[tokio::test]
    async fn shared_process_exit_fails_both_streams_and_releases_each_lease_once() {
        let (mock, connections) = spawn_mock("shared", true);
        let mut primary = EngineHandle::connect_uds(mock.path.clone(), None, Duration::from_secs(2))
            .await
            .unwrap();
        let replica = EngineHandle::connect_uds(mock.path.clone(), None, Duration::from_secs(2))
            .await
            .unwrap();
        primary.pair(replica);
        wait_for_connections(&connections, 2).await;

        let factory = Arc::new(OnceFactory { handle: StdMutex::new(Some(primary)) });
        let pool = ModelPool::new(64.0, None, vec![entry("shared")], factory);
        let (_, first) = pool.acquire("shared", false, false).await.unwrap();
        let (_, second) = pool.acquire("shared", false, false).await.unwrap();
        assert_eq!(pool.health_snapshot().await.active_requests, 2);

        let (_, mut a) = first.generate_stream(request()).await.unwrap();
        let (_, mut b) = second.generate_stream(request()).await.unwrap();
        assert!(matches!(next_event(&mut a).await, EngineEvent::Tokens { .. }));
        assert!(matches!(next_event(&mut b).await, EngineEvent::Tokens { .. }));

        mock.kill();
        assert!(matches!(next_event(&mut a).await, EngineEvent::Error { .. }));
        assert!(matches!(next_event(&mut b).await, EngineEvent::Error { .. }));
        assert!(!first.is_alive(), "shared process exit must fail both streams");

        pool.release("shared").await;
        assert_eq!(pool.health_snapshot().await.active_requests, 1);
        pool.release("shared").await;
        assert_eq!(pool.health_snapshot().await.active_requests, 0, "each lease released once");
    }

    /// Spawns a mock engine per load and records them for per-model failure injection.
    struct MockFactory {
        hold_models: Vec<String>,
        mocks: StdMutex<Vec<(String, MockEngine)>>,
    }

    impl EngineFactory for MockFactory {
        fn load<'a>(&'a self, entry: &'a ModelPoolEntry) -> BoxFuture<'a, WorkerResult<EngineHandle>> {
            let hold = self.hold_models.iter().any(|id| id == &entry.model_id);
            let (mock, _) = spawn_mock(&entry.model_id, hold);
            let path = mock.path.clone();
            self.mocks.lock().unwrap().push((entry.model_id.clone(), mock));
            Box::pin(async move {
                EngineHandle::connect_uds(path, None, Duration::from_secs(2)).await
            })
        }
    }

    impl MockFactory {
        fn kill(&self, model_id: &str) {
            let mocks = self.mocks.lock().unwrap();
            let (_, mock) = mocks
                .iter()
                .rev()
                .find(|(id, _)| id == model_id)
                .expect("mock for model");
            mock.kill();
        }
    }

    /// Holds every load open until the gate opens, so callers can be cancelled mid-load.
    struct GatedFactory {
        loads: AtomicUsize,
        gate: watch::Receiver<bool>,
        mocks: StdMutex<Vec<MockEngine>>,
    }

    impl EngineFactory for GatedFactory {
        fn load<'a>(&'a self, entry: &'a ModelPoolEntry) -> BoxFuture<'a, WorkerResult<EngineHandle>> {
            self.loads.fetch_add(1, Ordering::Relaxed);
            let (mock, _) = spawn_mock(&entry.model_id, false);
            let path = mock.path.clone();
            self.mocks.lock().unwrap().push(mock);
            let mut gate = self.gate.clone();
            Box::pin(async move {
                while !*gate.borrow_and_update() {
                    gate.changed()
                        .await
                        .map_err(|_| WorkerError::Internal("load gate closed".into()))?;
                }
                EngineHandle::connect_uds(path, None, Duration::from_secs(2)).await
            })
        }
    }

    #[tokio::test]
    async fn cancelled_waiters_leave_one_bounded_reservation_and_reusable_engine() {
        let (gate_tx, gate_rx) = watch::channel(false);
        let factory = Arc::new(GatedFactory {
            loads: AtomicUsize::new(0),
            gate: gate_rx,
            mocks: StdMutex::new(Vec::new()),
        });
        let pool = ModelPool::new(64.0, None, vec![entry("gated")], factory.clone());

        let callers: Vec<_> = (0..4)
            .map(|_| {
                let pool = pool.clone();
                tokio::spawn(async move { pool.acquire("gated", false, false).await })
            })
            .collect();

        tokio::time::timeout(Duration::from_secs(2), async {
            while factory.loads.load(Ordering::Relaxed) == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("shared load started");
        tokio::time::sleep(Duration::from_millis(25)).await;

        let loading = pool.health_snapshot().await;
        assert_eq!(loading.models[0].state, SlotState::Loading);
        assert_eq!(loading.active_requests, 0, "waiters hold no lease while loading");
        let reserved = loading.models[0].estimated_memory_gib;
        assert!(reserved > 0.0);
        let used = pool.memory_stats().await.1;
        assert!((used - reserved).abs() < 1e-3, "one reservation while loading: {used}");

        for caller in &callers {
            caller.abort();
        }
        for caller in callers {
            assert!(caller.await.is_err_and(|err| err.is_cancelled()));
        }

        // The detached load owns the transition: opening the gate must still finish it.
        gate_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if pool.health_snapshot().await.models[0].state == SlotState::Ready {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("load completes after all callers were dropped");

        let ready = pool.health_snapshot().await;
        assert_eq!(ready.models[0].load_count, 1);
        assert_eq!(ready.active_requests, 0, "cancelled waiters mint no lease");
        assert_eq!(factory.loads.load(Ordering::Relaxed), 1, "no duplicate load");
        let used = pool.memory_stats().await.1;
        assert!((used - reserved).abs() < 1e-3, "reservation stays bounded: {used}");

        // The engine loaded for nobody is reused instead of loaded again.
        let (_, handle) = pool.acquire("gated", false, false).await.unwrap();
        assert_eq!(factory.loads.load(Ordering::Relaxed), 1, "cached engine reused");
        let (_, mut stream) = handle.generate_stream(request()).await.unwrap();
        assert!(matches!(next_event(&mut stream).await, EngineEvent::Tokens { .. }));
        assert!(matches!(next_event(&mut stream).await, EngineEvent::Done(_)));
        pool.release("gated").await;
        let after = pool.health_snapshot().await;
        assert_eq!(after.active_requests, 0);
        assert_eq!(after.models[0].load_count, 1);
    }

    #[tokio::test]
    async fn independent_replica_loss_leaves_sibling_finishing() {
        let factory = Arc::new(MockFactory {
            hold_models: vec!["lossy".to_string()],
            mocks: StdMutex::new(Vec::new()),
        });
        let pool = ModelPool::new(
            64.0,
            None,
            vec![entry("lossy"), entry("sibling")],
            factory.clone(),
        );

        let (_, lossy) = pool.acquire("lossy", false, false).await.unwrap();
        let (_, sibling) = pool.acquire("sibling", false, false).await.unwrap();
        let (_, mut lossy_stream) = lossy.generate_stream(request()).await.unwrap();
        let (_, mut sibling_stream) = sibling.generate_stream(request()).await.unwrap();
        assert!(matches!(next_event(&mut lossy_stream).await, EngineEvent::Tokens { .. }));
        assert!(matches!(next_event(&mut sibling_stream).await, EngineEvent::Tokens { .. }));

        factory.kill("lossy");
        assert!(matches!(next_event(&mut lossy_stream).await, EngineEvent::Error { .. }));
        assert!(matches!(next_event(&mut sibling_stream).await, EngineEvent::Done(_)));

        pool.release("lossy").await;
        pool.release("sibling").await;
        assert_eq!(pool.health_snapshot().await.active_requests, 0);

        // A dead engine is never dispatched again: acquire reloads a fresh process.
        let (_, reloaded) = pool.acquire("lossy", false, false).await.unwrap();
        assert!(reloaded.is_alive());
        let (_, mut stream) = reloaded.generate_stream(request()).await.unwrap();
        assert!(matches!(next_event(&mut stream).await, EngineEvent::Tokens { .. }));
        pool.release("lossy").await;
    }
}
