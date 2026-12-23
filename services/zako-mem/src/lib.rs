pub mod assemble;
pub mod error;
pub mod retrieval;
pub mod store;
pub mod types;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

pub use error::MemError;
pub use retrieval::retrieve;
pub use store::{MemoryStore, StoreSnapshot};
pub use types::{
    BudgetPreset, CommitOutcome, GraphEdge, MemoryRecord, RecalledItem, RetrievalParams,
    RetrievalResult, TrustTier, Zone, validate_memory_id,
};

/// Thread-safe registry of bounded per-namespace `MemoryStore`s backed by `<dir>/<id>.zmem`.
pub struct MemoryRegistry {
    dir: PathBuf,
    default_budget_bytes: usize,
    stores: RwLock<HashMap<String, Arc<RwLock<MemoryStore>>>>,
}

impl MemoryRegistry {
    pub fn open(dir: impl AsRef<Path>, default_budget_bytes: usize) -> Self {
        Self {
            dir: dir.as_ref().to_path_buf(),
            default_budget_bytes: default_budget_bytes.max(1024),
            stores: RwLock::new(HashMap::new()),
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn get_or_open(&self, id: &str) -> Result<Arc<RwLock<MemoryStore>>, MemError> {
        validate_memory_id(id)?;
        if let Some(existing) = self.stores.read().unwrap().get(id).cloned() {
            return Ok(existing);
        }
        let mut map = self.stores.write().unwrap();
        if let Some(existing) = map.get(id).cloned() {
            return Ok(existing);
        }
        let path = self.dir.join(format!("{id}.zmem"));
        let store = MemoryStore::open_or_create(path, id, self.default_budget_bytes)?;
        let arc = Arc::new(RwLock::new(store));
        map.insert(id.to_owned(), Arc::clone(&arc));
        Ok(arc)
    }

    /// Lock-free snapshot retrieval for a given memory namespace.
    pub fn recall(
        &self,
        id: &str,
        query: &str,
        params: &RetrievalParams,
    ) -> Result<RetrievalResult, MemError> {
        let store_lock = self.get_or_open(id)?;
        let snap = store_lock.read().unwrap().snapshot();
        Ok(retrieve(&snap, query, params))
    }
}
