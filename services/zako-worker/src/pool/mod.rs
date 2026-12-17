use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::Mutex;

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
#[derive(Clone, Default)]
pub struct SubprocessEngineFactory {
    ready_timeout: Duration,
}

impl SubprocessEngineFactory {
    pub fn new(ready_timeout: Duration) -> Self {
        Self { ready_timeout }
    }
}

impl EngineFactory for SubprocessEngineFactory {
    fn load<'a>(&'a self, entry: &'a ModelPoolEntry) -> BoxFuture<'a, WorkerResult<EngineHandle>> {
        let timeout = if self.ready_timeout.is_zero() {
            Duration::from_secs(120)
        } else {
            self.ready_timeout
        };
        Box::pin(async move {
            let uds_path = format!(
                "/dev/shm/zako_ipc_{}_{}.sock",
                std::process::id(),
                entry.model_id.replace('/', "_")
            );
            EngineHandle::spawn_subprocess(entry, uds_path, timeout).await
        })
    }
}

struct PoolSlot {
    entry: ModelPoolEntry,
    effective_max_slots: u32,
    estimated_memory_gib: f64,
    capabilities: ModelCapabilities,
    state: SlotState,
    engine: Option<EngineHandle>,
    last_used: Instant,
    active_requests: u64,
}

impl PoolSlot {
    fn to_model_info(&self) -> ModelInfo {
        ModelInfo {
            id: self.entry.model_id.clone(),
            object: "model",
            owned_by: "zako",
            state: self.state,
            resident: self.entry.resident,
            max_seq: self.entry.max_seq,
            max_slots: self.effective_max_slots,
            estimated_memory_gib: self.estimated_memory_gib,
            supports_vision: self.capabilities.supports_vision,
            supports_audio: self.capabilities.supports_audio,
            kv: self.entry.kv.as_str().to_string(),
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
            .filter(|s| matches!(s.state, SlotState::Ready | SlotState::Loading | SlotState::Parked))
            .map(|s| s.estimated_memory_gib)
            .sum();
        if sum <= 0.0 { 0.0 } else { sum }
    }

    fn loaded_count(&self) -> usize {
        self.slots
            .values()
            .filter(|s| matches!(s.state, SlotState::Ready))
            .count()
    }

    /// Select LRU non-resident, idle loaded slots to evict until `needed_gib` fits within budget.
    fn pick_lru_evictions(&self, target_id: &str, needed_gib: f64) -> WorkerResult<Vec<String>> {
        let mut used = self.loaded_memory_gib();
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

/// Multi-model LRU VRAM eviction pool.
#[derive(Clone)]
pub struct ModelPool {
    inner: Arc<Mutex<PoolInner>>,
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

        for entry in entries {
            let effective_max_slots = entry.effective_max_slots(memory_budget_gib);
            let estimated_memory_gib = entry.estimated_memory_gib(effective_max_slots);
            let capabilities = ModelCapabilities {
                supports_vision: entry.supports_vision(),
                supports_audio: entry.supports_audio(),
            };
            for a in &entry.aliases {
                aliases.insert(a.clone(), entry.model_id.clone());
            }
            slots.insert(
                entry.model_id.clone(),
                PoolSlot {
                    entry,
                    effective_max_slots,
                    estimated_memory_gib,
                    capabilities,
                    state: SlotState::Unloaded,
                    engine: None,
                    last_used: now,
                    active_requests: 0,
                },
            );
        }

        Self {
            inner: Arc::new(Mutex::new(PoolInner {
                memory_budget_gib,
                default_model,
                slots,
                aliases,
                factory,
                evictions: 0,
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

    /// Acquire a loaded `EngineHandle`, evicting LRU non-resident models if needed to stay within `memory_budget_gib`.
    pub async fn acquire(
        &self,
        model_id: &str,
        require_vision: bool,
        require_audio: bool,
    ) -> WorkerResult<(ModelPoolEntry, EngineHandle)> {
        let (canonical, entry, already_loaded, to_evict_handles, factory) = {
            let mut guard = self.inner.lock().await;
            let canonical = guard
                .resolve_id(model_id)
                .ok_or_else(|| WorkerError::ModelNotFound(model_id.to_string()))?;

            let (caps, needed_gib, is_ready, entry) = {
                let slot = guard.slots.get(&canonical).unwrap();
                (
                    slot.capabilities,
                    slot.estimated_memory_gib,
                    slot.state == SlotState::Ready && slot.engine.as_ref().is_some_and(EngineHandle::is_alive),
                    slot.entry.clone(),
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

            if is_ready {
                let slot = guard.slots.get_mut(&canonical).unwrap();
                slot.last_used = Instant::now();
                slot.active_requests += 1;
                let handle = slot.engine.clone().unwrap();
                return Ok((entry, handle));
            }

            let evict_ids = guard.pick_lru_evictions(&canonical, needed_gib)?;
            let mut evict_handles = Vec::with_capacity(evict_ids.len());
            for eid in evict_ids {
                if let Some(eslot) = guard.slots.get_mut(&eid) {
                    eslot.state = SlotState::Unloaded;
                    if let Some(h) = eslot.engine.take() {
                        evict_handles.push(h);
                    }
                    guard.evictions += 1;
                }
            }

            let slot = guard.slots.get_mut(&canonical).unwrap();
            slot.state = SlotState::Loading;
            let factory = Arc::clone(&guard.factory);
            (canonical, entry, false, evict_handles, factory)
        };

        let _ = already_loaded;
        for handle in to_evict_handles {
            handle.shutdown().await;
        }

        match factory.load(&entry).await {
            Ok(handle) => {
                let mut guard = self.inner.lock().await;
                if let Some(slot) = guard.slots.get_mut(&canonical) {
                    slot.engine = Some(handle.clone());
                    slot.state = SlotState::Ready;
                    slot.last_used = Instant::now();
                    slot.active_requests += 1;
                }
                Ok((entry, handle))
            }
            Err(e) => {
                let mut guard = self.inner.lock().await;
                if let Some(slot) = guard.slots.get_mut(&canonical) {
                    slot.state = SlotState::Failed;
                    slot.engine = None;
                }
                Err(e)
            }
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
        let handles: Vec<EngineHandle> = {
            let mut guard = self.inner.lock().await;
            let mut out = Vec::new();
            for slot in guard.slots.values_mut() {
                slot.state = SlotState::Unloaded;
                if let Some(h) = slot.engine.take() {
                    out.push(h);
                }
            }
            out
        };
        for h in handles {
            h.shutdown().await;
        }
    }
}
