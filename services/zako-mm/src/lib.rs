//! Pure-Rust multimodal preprocessor for Zako (Phase R4).
//!
//! Provides byte-exact `ZKVI` `/dev/shm/zako_vis_*` parity with `multimodal.py`,
//! Gemma 4 aspect-preserving grid + SIMD Catmull-Rom resize + single-pass `O(P)` patchify,
//! OpenAI multimodal content block parsing with SSRF protection, Gemma 4 token expansion,
//! and zero-dependency RIFF/WAVE PCM validation + async `whisper-cli` STT.

pub mod audio;
pub mod cache;
pub mod error;
pub mod payload;
pub mod shm;
pub mod stt;
pub mod tokens;
pub mod vision;

pub use cache::{
    processed_image_bytes, ImageCacheKey, ImageCacheStats, ImagePreprocessCache, VisionModelKind,
    DEFAULT_IMAGE_CACHE_MAX_BYTES, DEFAULT_IMAGE_CACHE_MAX_ENTRIES,
};

pub use audio::{
    expand_audio_tokens, expand_audio_tokens_with, find_ffmpeg_bin, inspect_g4vis_supports_audio,
    is_safe_audio_shm_name, parse_zkau_bytes, preprocess_gemma4_audio,
    preprocess_gemma4_audio_wav, preprocess_gemma4_audio_wav_with, preprocess_gemma4_audio_with,
    read_audio_shm, serialize_zkau_bytes, transcode_audio_to_f32le_mono, unlink_audio_shm,
    write_audio_shm, write_audio_shm_with, AudioShmHandle, ParsedAudioShm, ProcessedAudio,
    AUDIO_PLACEHOLDER_STR, AUDIO_SHM_PREFIX, GEMMA4_AUDIO_FRAME_DIM, GEMMA4_AUDIO_SAMPLE_RATE,
    GEMMA4_AUDIO_SOFT_TOKEN_ID, GEMMA4_BOA_TOKEN_ID, GEMMA4_EOA_TOKEN_ID, GEMMA4_MAX_AUDIO_TOKENS,
    ZKAU_HEADER_SIZE, ZKAU_MAGIC, ZKAU_VERSION,
};
pub use error::{MmError, Result};
pub use payload::{
    allow_remote_image_urls, decode_image_url, decode_input_audio,
    extract_multimodal_from_messages, extract_multimodal_from_messages_with_native_audio,
    decode_video_url, has_multimodal_blocks, AudioPayload, ExtractedMultimodal, ImagePayload,
    VideoPayload, MAX_IMAGES_PER_REQUEST, MAX_IMAGE_BYTES, MAX_VIDEOS_PER_REQUEST,
    MAX_VIDEO_BYTES, VIDEO_PLACEHOLDER_STR,
};
pub use shm::{
    is_safe_shm_name, parse_zkvi_bytes, read_vision_shm, serialize_zkvi_bytes,
    serialize_zkvi_bytes_refs, unlink_vision_shm, write_vision_shm, write_vision_shm_refs,
    write_vision_shm_with, ParsedVisionShm, VisionShmHandle, ZkviGridEntry, SHM_DIR, SHM_PREFIX,
    ZKVI_FLAG_BF16, ZKVI_FLAG_FP32, ZKVI_HEADER_SIZE, ZKVI_IMAGE_ENTRY_SIZE, ZKVI_MAGIC,
    ZKVI_VERSION,
};
pub use stt::{
    validate_wav_bytes, SttBackend, TranscriptionResult, WavMeta, MAX_AUDIO_BYTES,
    WHISPER_TIMEOUT_SECS,
};
pub use tokens::{
    estimate_vision_token_budget, expand_image_tokens, expand_glimmer_image_tokens, expand_qwen4_image_tokens, GLIMMER_BOI_TOKEN_ID, GLIMMER_EOI_TOKEN_ID, GLIMMER_IMAGE_TOKEN_ID, GLIMMER_MAX_SUPPORTED_SOFT_TOKENS, GLIMMER_PLACEHOLDER_TOKEN_ID, QWEN4_BOI_TOKEN_ID, QWEN4_EOI_TOKEN_ID, QWEN4_IMAGE_TOKEN_ID, QWEN4_MAX_SUPPORTED_SOFT_TOKENS, expand_image_tokens_with,
    GEMMA4_BOI_TOKEN_ID, GEMMA4_EOI_TOKEN_ID, GEMMA4_IMAGE_SOFT_TOKEN_ID, IMAGE_PLACEHOLDER_STR,
};
pub use vision::{
    compute_gemma4_grid, compute_gemma4_grid_with, f32_to_bf16_rne, patchify_rgb8,
    preprocess_gemma4_image, compute_glimmer_grid, compute_glimmer_video_grid, compute_qwen4_grid,
    preprocess_glimmer_image, preprocess_glimmer_video, preprocess_glimmer_video_frame_pair,
    GLIMMER_VIDEO_DEFAULT_FPS, GLIMMER_VIDEO_MAX_FRAMES, GLIMMER_VIDEO_MAX_FRAME_TOKENS, preprocess_qwen4_image, GLIMMER_DEFAULT_MAX_SOFT_TOKENS, GLIMMER_MAX_SOFT_TOKENS, GLIMMER_PATCH_DIM, GLIMMER_PATCH_SIZE, GLIMMER_SPATIAL_MERGE, GLIMMER_TEMPORAL_PATCH, QWEN4_DEFAULT_MAX_SOFT_TOKENS, QWEN4_MAX_SOFT_TOKENS, preprocess_gemma4_image_with, Gemma4Grid, ProcessedImage,
    VisionProfileNs, GEMMA4_MAX_SOFT_TOKENS, GEMMA4_MAX_SUPPORTED_SOFT_TOKENS, GEMMA4_PATCH_DIM,
    GEMMA4_PATCH_SIZE, GEMMA4_POOLING_KERNEL, U8_TO_F32_LUT,
};
