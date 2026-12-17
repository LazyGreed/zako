//! Pure-Rust multimodal preprocessor for Zako (Phase R4).
//!
//! Provides byte-exact `ZKVI` `/dev/shm/zako_vis_*` parity with `multimodal.py`,
//! Gemma 4 aspect-preserving grid + SIMD Catmull-Rom resize + single-pass `O(P)` patchify,
//! OpenAI multimodal content block parsing with SSRF protection, Gemma 4 token expansion,
//! and zero-dependency RIFF/WAVE PCM validation + async `whisper-cli` STT.

pub mod error;
pub mod payload;
pub mod shm;
pub mod stt;
pub mod tokens;
pub mod vision;

pub use error::{MmError, Result};
pub use payload::{
    allow_remote_image_urls, decode_image_url, decode_input_audio,
    extract_multimodal_from_messages, has_multimodal_blocks, AudioPayload, ExtractedMultimodal,
    ImagePayload, MAX_IMAGES_PER_REQUEST, MAX_IMAGE_BYTES,
};
pub use shm::{
    is_safe_shm_name, parse_zkvi_bytes, read_vision_shm, serialize_zkvi_bytes, unlink_vision_shm,
    write_vision_shm, write_vision_shm_with, ParsedVisionShm, VisionShmHandle, ZkviGridEntry,
    SHM_DIR, SHM_PREFIX, ZKVI_FLAG_BF16, ZKVI_FLAG_FP32, ZKVI_HEADER_SIZE, ZKVI_IMAGE_ENTRY_SIZE,
    ZKVI_MAGIC, ZKVI_VERSION,
};
pub use stt::{
    validate_wav_bytes, SttBackend, TranscriptionResult, WavMeta, MAX_AUDIO_BYTES,
    WHISPER_TIMEOUT_SECS,
};
pub use tokens::{
    estimate_vision_token_budget, expand_image_tokens, expand_image_tokens_with,
    GEMMA4_BOI_TOKEN_ID, GEMMA4_EOI_TOKEN_ID, GEMMA4_IMAGE_SOFT_TOKEN_ID, IMAGE_PLACEHOLDER_STR,
};
pub use vision::{
    compute_gemma4_grid, compute_gemma4_grid_with, f32_to_bf16_rne, patchify_rgb8,
    preprocess_gemma4_image, preprocess_gemma4_image_with, Gemma4Grid, ProcessedImage,
    VisionProfileNs, GEMMA4_MAX_SOFT_TOKENS, GEMMA4_PATCH_DIM, GEMMA4_PATCH_SIZE,
    GEMMA4_POOLING_KERNEL, U8_TO_F32_LUT,
};
