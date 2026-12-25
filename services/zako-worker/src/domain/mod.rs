pub mod admission;
pub mod config;
pub mod gpu_profile;
pub mod types;

pub use config::{
    calculate_model_resources, compute_budget_max_slots, gemma4_hybrid_config, qwen4_preset_config,
    KvMode, ModelPoolEntry, ModelResourceConfig, ModelResources, WorkerConfig,
    GEMMA4_HYBRID_BASE_OVERHEAD_GIB, GEMMA4_HYBRID_HEAD_DIM, GEMMA4_HYBRID_NUM_KV_HEADS,
    GEMMA4_HYBRID_NUM_LAYERS,
};
pub use gpu_profile::{
    parse_compute_capability, select_gpu_profile, GpuProfile, GpuProfilePreserved,
    GpuProfileSelection, GB10_COMPUTE_CAPABILITY, RTX_3050_COMPUTE_CAPABILITY,
    RTX_5070_TI_COMPUTE_CAPABILITY,
};
pub use types::{
    verify_worker_secret, AudioTranscriptionResponse, ChatChoice, ChoiceLogprobs, TokenLogprobItem, TopLogprobItem, ChatChunkChoice,
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatDelta, ChatMessage,
    CompletionChoice, CompletionChunk, CompletionChunkChoice, CompletionRequest,
    CompletionResponse, CompletionTimings, ErrorBody,
    EmbeddingData, EmbeddingInput, EmbeddingRequest, EmbeddingResponse, EmbeddingUsage,
    EmbeddingVector, ErrorResponse, HealthResponse, ModelCapabilities, ModelInfo,
    ModelsListResponse, RerankDocument, RerankRequest, RerankResponse, RerankResultDocument,
    RerankResultItem, RerankUsage,
    PromptTokensDetails, SlotState, StreamOptions, UsageStats, WorkerError, WorkerResult,
    ZakoMetrics, WORKER_SECRET_HEADER,
};

pub use admission::{AdmitDecision, RampMeter, RampMeterSnapshot};
