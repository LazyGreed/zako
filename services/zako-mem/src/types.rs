use serde::{Deserialize, Serialize};

/// Trust ring hierarchy: User (U=3) > Tool (T=2) > Assistant (A=1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum TrustTier {
    Assistant = 1,
    Tool = 2,
    User = 3,
}

impl TrustTier {
    pub fn tag(self) -> &'static str {
        match self {
            TrustTier::User => "U",
            TrustTier::Tool => "T",
            TrustTier::Assistant => "A",
        }
    }
}

/// Five logical zones inside a bounded memory store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Zone {
    UserRules,
    ACommit,
    TrustedFacts,
    AssistantScratch,
    GraphIndex,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetPreset {
    Compact, // 32 KiB
    Default, // 128 KiB
    Large,   // 512 KiB
    XLarge,  // 1 MiB
    Max,     // 4 MiB
}

impl BudgetPreset {
    pub fn bytes(self) -> usize {
        match self {
            BudgetPreset::Compact => 32 * 1024,
            BudgetPreset::Default => 128 * 1024,
            BudgetPreset::Large => 512 * 1024,
            BudgetPreset::XLarge => 1024 * 1024,
            BudgetPreset::Max => 4 * 1024 * 1024,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryRecord {
    pub id: u64,
    pub key: String,
    pub text: String,
    pub trust: TrustTier,
    pub zone: Zone,
    pub pinned: bool,
    pub entities: Vec<String>,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
}

impl MemoryRecord {
    pub fn new(
        key: impl Into<String>,
        text: impl Into<String>,
        trust: TrustTier,
        zone: Zone,
        pinned: bool,
        entities: Vec<String>,
        now_ms: u64,
    ) -> Self {
        Self {
            id: 0,
            key: key.into(),
            text: text.into(),
            trust,
            zone,
            pinned,
            entities,
            created_at_ms: now_ms,
            updated_at_ms: now_ms,
        }
    }

    /// Accounted byte footprint of a single record (payload + fixed metadata overhead).
    pub fn accounted_bytes(&self) -> usize {
        let ent_bytes: usize = self.entities.iter().map(|e| e.len() + 8).sum();
        64 + self.key.len() + self.text.len() + ent_bytes
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphEdge {
    pub src: u64,
    pub dst: u64,
    pub weight: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommitOutcome {
    pub record_id: u64,
    pub rev: u64,
    pub evicted_count: usize,
    pub total_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct RetrievalParams {
    pub top_k: usize,
    pub top_m_candidates: usize,
    pub max_inject_bytes: usize,
    pub tau_gate: f64,
    pub diffusion_damping: f64,
    pub ridge_eps: f64,
}

impl Default for RetrievalParams {
    fn default() -> Self {
        Self {
            top_k: 6,
            top_m_candidates: 32,
            max_inject_bytes: 2048,
            tau_gate: 0.15,
            diffusion_damping: 0.35,
            ridge_eps: 1e-4,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RecalledItem {
    pub record: MemoryRecord,
    pub score: f64,
}

#[derive(Debug, Clone)]
pub struct RetrievalResult {
    pub items: Vec<RecalledItem>,
    pub gated: bool,
    pub max_score: f64,
}

pub fn validate_memory_id(id: &str) -> Result<(), crate::error::MemError> {
    if id.is_empty()
        || id.len() > 64
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(crate::error::MemError::InvalidMemoryId(id.to_owned()));
    }
    Ok(())
}
