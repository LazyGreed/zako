use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

static CAS_TMP_NONCE: AtomicU64 = AtomicU64::new(0);

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::MemError;
use crate::retrieval::compute_loo_leverage_per_byte;
use crate::types::{CommitOutcome, GraphEdge, MemoryRecord, TrustTier, Zone, validate_memory_id};

const ZMEM_MAGIC: &[u8; 4] = b"ZMEM";
const ZMEM_VERSION: u16 = 1;
const ZMEM_HEADER_LEN: usize = 4 + 2 + 2 + 4 + 32 + 8;

/// Immutable point-in-time view for lock-free retrieval.
#[derive(Debug, Clone)]
pub struct StoreSnapshot {
    pub id: String,
    pub rev: u64,
    pub budget_bytes: usize,
    pub records: Vec<MemoryRecord>,
    pub edges: Vec<GraphEdge>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedPayload {
    id: String,
    rev: u64,
    next_id: u64,
    budget_bytes: usize,
    records: Vec<MemoryRecord>,
    edges: Vec<GraphEdge>,
}

#[derive(Debug, Clone)]
pub struct MemoryStore {
    id: String,
    path: Option<PathBuf>,
    rev: u64,
    next_id: u64,
    budget_bytes: usize,
    records: Vec<MemoryRecord>,
    edges: Vec<GraphEdge>,
    key_index: HashMap<String, usize>,
    cached_snapshot: Arc<StoreSnapshot>,
}

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

impl MemoryStore {
    pub fn new(id: impl Into<String>, budget_bytes: usize) -> Result<Self, MemError> {
        let id = id.into();
        validate_memory_id(&id)?;
        let budget = budget_bytes.max(1024);
        let snap = Arc::new(StoreSnapshot {
            id: id.clone(),
            rev: 0,
            budget_bytes: budget,
            records: Vec::new(),
            edges: Vec::new(),
        });
        Ok(Self {
            id,
            path: None,
            rev: 0,
            next_id: 1,
            budget_bytes: budget,
            records: Vec::new(),
            edges: Vec::new(),
            key_index: HashMap::new(),
            cached_snapshot: snap,
        })
    }

    pub fn open_or_create(
        path: PathBuf,
        id: impl Into<String>,
        budget_bytes: usize,
    ) -> Result<Self, MemError> {
        let id = id.into();
        validate_memory_id(&id)?;
        if path.exists() {
            let mut store = Self::load(&path)?;
            store.path = Some(path);
            return Ok(store);
        }
        let mut store = Self::new(id, budget_bytes)?;
        store.path = Some(path);
        Ok(store)
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn rev(&self) -> u64 {
        self.rev
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn records(&self) -> &[MemoryRecord] {
        &self.records
    }

    pub fn snapshot(&self) -> Arc<StoreSnapshot> {
        Arc::clone(&self.cached_snapshot)
    }

    pub fn total_bytes_used(&self) -> usize {
        let rec_bytes: usize = self.records.iter().map(MemoryRecord::accounted_bytes).sum();
        let edge_bytes = self.edges.len() * 24;
        rec_bytes + edge_bytes
    }

    pub fn zone_bytes(&self, zone: Zone) -> usize {
        match zone {
            Zone::GraphIndex => self.edges.len() * 24,
            _ => self
                .records
                .iter()
                .filter(|r| r.zone == zone)
                .map(MemoryRecord::accounted_bytes)
                .sum(),
        }
    }

    /// Verifies all 5 structural invariants on the store state.
    pub fn verify_invariants(&self) -> Result<(), MemError> {
        // Invariant 1: Strict hard byte budget.
        let used = self.total_bytes_used();
        if used > self.budget_bytes {
            return Err(MemError::InvariantViolation(format!(
                "total_bytes_used ({used}) exceeds budget_bytes ({})",
                self.budget_bytes
            )));
        }

        // Invariant 2: Unique record IDs and keys; key_index matches records.
        let mut seen_ids = HashSet::with_capacity(self.records.len());
        let mut seen_keys = HashSet::with_capacity(self.records.len());
        if self.key_index.len() != self.records.len() {
            return Err(MemError::InvariantViolation("key_index length mismatch".into()));
        }
        for (idx, r) in self.records.iter().enumerate() {
            if r.id == 0 || !seen_ids.insert(r.id) {
                return Err(MemError::InvariantViolation(format!("duplicate/zero id {}", r.id)));
            }
            if r.key.is_empty() || !seen_keys.insert(r.key.as_str()) {
                return Err(MemError::InvariantViolation(format!("duplicate/empty key {}", r.key)));
            }
            if self.key_index.get(&r.key).copied() != Some(idx) {
                return Err(MemError::InvariantViolation(format!("stale key_index for {}", r.key)));
            }
            // Invariant 3: Zone-trust alignment.
            if r.zone == Zone::UserRules && r.trust != TrustTier::User {
                return Err(MemError::InvariantViolation("non-User record in UserRules zone".into()));
            }
            // Invariant 4: ACommit records must be pinned.
            if r.zone == Zone::ACommit && !r.pinned {
                return Err(MemError::InvariantViolation("unpinned record in ACommit zone".into()));
            }
        }

        // Invariant 5: Referential integrity of all GraphIndex edges.
        for e in &self.edges {
            if !seen_ids.contains(&e.src) || !seen_ids.contains(&e.dst) {
                return Err(MemError::InvariantViolation(format!(
                    "dangling edge ({} -> {})",
                    e.src, e.dst
                )));
            }
        }
        Ok(())
    }

    pub fn commit_decision(
        &mut self,
        key: impl Into<String>,
        text: impl Into<String>,
        entities: Vec<String>,
    ) -> Result<CommitOutcome, MemError> {
        let rec = MemoryRecord::new(
            key,
            text,
            TrustTier::Assistant,
            Zone::ACommit,
            true,
            entities,
            unix_now_ms(),
        );
        self.commit(rec)
    }

    /// Commits a record enforcing `U > T > A` trust ring, banded LOO leverage eviction,
    /// graph edge updates, and all 5 structural invariants.
    pub fn commit(&mut self, mut record: MemoryRecord) -> Result<CommitOutcome, MemError> {
        if record.key.trim().is_empty() {
            return Err(MemError::InvariantViolation("record key cannot be empty".into()));
        }
        if record.zone == Zone::ACommit {
            record.pinned = true;
        }
        if record.trust == TrustTier::User && record.zone != Zone::UserRules {
            record.zone = Zone::UserRules;
        }

        // Enforce strict U > T > A trust ring on existing keys.
        let replacing_idx = self.key_index.get(&record.key).copied();
        if let Some(idx) = replacing_idx {
            let existing = &self.records[idx];
            if record.trust < existing.trust {
                return Err(MemError::TrustViolation {
                    key: record.key,
                    incoming: record.trust,
                    existing: existing.trust,
                });
            }
            // Preserve A_commit pin if an Assistant update touches an already-pinned decision.
            if existing.zone == Zone::ACommit && record.trust == TrustTier::Assistant {
                record.zone = Zone::ACommit;
                record.pinned = true;
            }
        }

        let now = if record.updated_at_ms == 0 {
            unix_now_ms()
        } else {
            record.updated_at_ms
        };
        record.updated_at_ms = now;
        if record.created_at_ms == 0 {
            record.created_at_ms = now;
        }

        let incoming_bytes = record.accounted_bytes();
        let existing_bytes = replacing_idx
            .map(|i| self.records[i].accounted_bytes())
            .unwrap_or(0);
        if incoming_bytes > self.budget_bytes {
            return Err(MemError::BudgetExhausted {
                needed: incoming_bytes,
                budget: self.budget_bytes,
            });
        }

        // Evict strictly by band if needed:
        // Band 0: AssistantScratch (unpinned) -> Band 1: TrustedFacts (unpinned) -> Band 2: ACommit (pinned).
        // UserRules are NEVER auto-evicted.
        let mut evicted_count = 0usize;
        let protected_key = record.key.clone();
        while self.total_bytes_used().saturating_sub(existing_bytes) + incoming_bytes
            > self.budget_bytes
        {
            let victim_id = self.pick_eviction_victim(&protected_key);
            let Some(vid) = victim_id else {
                return Err(MemError::BudgetExhausted {
                    needed: self.total_bytes_used().saturating_sub(existing_bytes) + incoming_bytes,
                    budget: self.budget_bytes,
                });
            };
            self.remove_by_id(vid);
            evicted_count += 1;
        }

        // Re-lookup after possible evictions.
        let record_id = if let Some(idx) = self.key_index.get(&record.key).copied() {
            let id = self.records[idx].id;
            record.id = id;
            record.created_at_ms = self.records[idx].created_at_ms;
            self.records[idx] = record;
            id
        } else {
            let id = self.next_id;
            self.next_id += 1;
            record.id = id;
            let idx = self.records.len();
            self.key_index.insert(record.key.clone(), idx);
            self.records.push(record);
            id
        };

        // Rebuild incident entity edges for this record (bounded by budget headroom).
        self.rebuild_edges_for(record_id);
        self.rev += 1;
        self.verify_invariants()?;
        self.refresh_snapshot();

        Ok(CommitOutcome {
            record_id,
            rev: self.rev,
            evicted_count,
            total_bytes: self.total_bytes_used(),
        })
    }

    fn pick_eviction_victim(&self, protected_key: &str) -> Option<u64> {
        let bands: [fn(&MemoryRecord) -> bool; 3] = [
            |r| r.zone == Zone::AssistantScratch && !r.pinned && r.trust != TrustTier::User,
            |r| r.zone == Zone::TrustedFacts && !r.pinned && r.trust != TrustTier::User,
            |r| r.zone == Zone::ACommit && r.trust != TrustTier::User,
        ];
        for pred in bands {
            let cands: Vec<&MemoryRecord> = self
                .records
                .iter()
                .filter(|r| r.key != protected_key && pred(r))
                .collect();
            if cands.is_empty() {
                continue;
            }
            let scored = compute_loo_leverage_per_byte(&cands, 1e-4);
            if let Some((victim_id, _)) = scored.into_iter().min_by(|a, b| {
                a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0))
            }) {
                return Some(victim_id);
            }
        }
        None
    }

    pub fn delete_record(&mut self, id: u64) -> Result<bool, MemError> {
        if !self.records.iter().any(|r| r.id == id) {
            return Ok(false);
        }
        self.remove_by_id(id);
        self.rev += 1;
        self.verify_invariants()?;
        self.refresh_snapshot();
        Ok(true)
    }

    fn remove_by_id(&mut self, id: u64) {
        if let Some(pos) = self.records.iter().position(|r| r.id == id) {
            self.records.swap_remove(pos);
            self.edges.retain(|e| e.src != id && e.dst != id);
            self.rebuild_key_index();
        }
    }

    fn rebuild_key_index(&mut self) {
        self.key_index.clear();
        for (i, r) in self.records.iter().enumerate() {
            self.key_index.insert(r.key.clone(), i);
        }
    }

    fn rebuild_edges_for(&mut self, record_id: u64) {
        self.edges.retain(|e| e.src != record_id && e.dst != record_id);
        let Some(rec) = self.records.iter().find(|r| r.id == record_id) else {
            return;
        };
        if rec.entities.is_empty() {
            return;
        }
        let ents: HashSet<String> = rec.entities.iter().map(|e| e.to_ascii_lowercase()).collect();
        let mut new_edges = Vec::new();
        for other in &self.records {
            if other.id == record_id || other.entities.is_empty() {
                continue;
            }
            let shared = other
                .entities
                .iter()
                .filter(|e| ents.contains(&e.to_ascii_lowercase()))
                .count();
            if shared > 0 {
                new_edges.push(GraphEdge {
                    src: record_id,
                    dst: other.id,
                    weight: (shared as f32).min(4.0),
                });
            }
        }
        for e in new_edges {
            if self.total_bytes_used() + 24 <= self.budget_bytes {
                self.edges.push(e);
            } else {
                break;
            }
        }
    }

    fn refresh_snapshot(&mut self) {
        self.cached_snapshot = Arc::new(StoreSnapshot {
            id: self.id.clone(),
            rev: self.rev,
            budget_bytes: self.budget_bytes,
            records: self.records.clone(),
            edges: self.edges.clone(),
        });
    }

    fn read_disk_rev(path: &Path) -> Result<u64, MemError> {
        if !path.exists() {
            return Ok(0);
        }
        let mut f = File::open(path)?;
        let mut hdr = [0u8; ZMEM_HEADER_LEN];
        f.read_exact(&mut hdr)
            .map_err(|e| MemError::CorruptSnapshot(format!("short header: {e}")))?;
        if &hdr[0..4] != ZMEM_MAGIC {
            return Err(MemError::CorruptSnapshot("bad ZMEM magic".into()));
        }
        let mut rev_bytes = [0u8; 8];
        rev_bytes.copy_from_slice(&hdr[44..52]);
        Ok(u64::from_le_bytes(rev_bytes))
    }

    /// Atomic temp-file + fsync + CAS revision check + rename persistence.
    pub fn save_cas_to(&self, path: &Path, expected_disk_rev: u64) -> Result<u64, MemError> {
        self.verify_invariants()?;
        let actual_rev = Self::read_disk_rev(path)?;
        if actual_rev != expected_disk_rev {
            return Err(MemError::CasConflict {
                expected: expected_disk_rev,
                actual: actual_rev,
            });
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let payload = PersistedPayload {
            id: self.id.clone(),
            rev: self.rev,
            next_id: self.next_id,
            budget_bytes: self.budget_bytes,
            records: self.records.clone(),
            edges: self.edges.clone(),
        };
        let body = serde_json::to_vec(&payload)?;
        let digest = Sha256::digest(&body);

        let mut hdr = Vec::with_capacity(ZMEM_HEADER_LEN + body.len());
        hdr.extend_from_slice(ZMEM_MAGIC);
        hdr.extend_from_slice(&ZMEM_VERSION.to_le_bytes());
        hdr.extend_from_slice(&0u16.to_le_bytes());
        hdr.extend_from_slice(&(body.len() as u32).to_le_bytes());
        hdr.extend_from_slice(&digest);
        hdr.extend_from_slice(&self.rev.to_le_bytes());
        hdr.extend_from_slice(&body);

        let nonce = CAS_TMP_NONCE.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_extension(format!(
            "zmem.{}.{}.{}.tmp",
            std::process::id(),
            self.rev,
            nonce
        ));
        {
            let mut f = File::create(&tmp)?;
            if let Err(e) = f.write_all(&hdr).and_then(|_| f.sync_all()) {
                let _ = fs::remove_file(&tmp);
                return Err(e.into());
            }
        }
        // Re-check disk rev right before atomic rename.
        let actual_rev2 = Self::read_disk_rev(path)?;
        if actual_rev2 != expected_disk_rev {
            let _ = fs::remove_file(&tmp);
            return Err(MemError::CasConflict {
                expected: expected_disk_rev,
                actual: actual_rev2,
            });
        }
        fs::rename(&tmp, path)?;
        Ok(self.rev)
    }

    pub fn save_cas(&self, expected_disk_rev: u64) -> Result<u64, MemError> {
        let path = self
            .path
            .as_deref()
            .ok_or_else(|| MemError::InvariantViolation("store has no backing path".into()))?;
        self.save_cas_to(path, expected_disk_rev)
    }

    pub fn load(path: &Path) -> Result<Self, MemError> {
        let data = fs::read(path)?;
        if data.len() < ZMEM_HEADER_LEN {
            return Err(MemError::CorruptSnapshot("file shorter than ZMEM header".into()));
        }
        if &data[0..4] != ZMEM_MAGIC {
            return Err(MemError::CorruptSnapshot("invalid ZMEM magic".into()));
        }
        let ver = u16::from_le_bytes([data[4], data[5]]);
        if ver != ZMEM_VERSION {
            return Err(MemError::CorruptSnapshot(format!("unsupported ZMEM version {ver}")));
        }
        let payload_len = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
        if data.len() != ZMEM_HEADER_LEN + payload_len {
            return Err(MemError::CorruptSnapshot("payload length mismatch".into()));
        }
        let expected_hash = &data[12..44];
        let body = &data[ZMEM_HEADER_LEN..];
        let actual_hash = Sha256::digest(body);
        if actual_hash.as_slice() != expected_hash {
            return Err(MemError::CorruptSnapshot("SHA-256 checksum mismatch".into()));
        }
        let p: PersistedPayload = serde_json::from_slice(body)?;
        validate_memory_id(&p.id)?;
        let mut store = Self {
            id: p.id,
            path: Some(path.to_path_buf()),
            rev: p.rev,
            next_id: p.next_id,
            budget_bytes: p.budget_bytes,
            records: p.records,
            edges: p.edges,
            key_index: HashMap::new(),
            cached_snapshot: Arc::new(StoreSnapshot {
                id: String::new(),
                rev: 0,
                budget_bytes: 0,
                records: Vec::new(),
                edges: Vec::new(),
            }),
        };
        store.rebuild_key_index();
        store.verify_invariants()?;
        store.refresh_snapshot();
        Ok(store)
    }
}
