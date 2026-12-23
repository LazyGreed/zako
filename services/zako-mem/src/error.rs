use thiserror::Error;

#[derive(Debug, Error)]
pub enum MemError {
    #[error("trust violation on key '{key}': incoming tier {incoming:?} cannot overwrite {existing:?}")]
    TrustViolation {
        key: String,
        incoming: crate::types::TrustTier,
        existing: crate::types::TrustTier,
    },
    #[error("budget exhausted: need {needed} bytes, budget is {budget} bytes (protected records cannot be evicted)")]
    BudgetExhausted { needed: usize, budget: usize },
    #[error("invariant violation: {0}")]
    InvariantViolation(String),
    #[error("invalid memory id '{0}': must match [a-zA-Z0-9_-]{{1,64}}")]
    InvalidMemoryId(String),
    #[error("cas conflict on snapshot: expected rev {expected}, found {actual}")]
    CasConflict { expected: u64, actual: u64 },
    #[error("corrupt snapshot: {0}")]
    CorruptSnapshot(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),
}
