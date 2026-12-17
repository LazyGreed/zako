//! Domain error types for `zako-mm` matching HTTP status and OpenAI-style error codes.

use thiserror::Error;

/// Unified result alias for `zako-mm`.
pub type Result<T> = std::result::Result<T, MmError>;

/// Domain errors raised during multimodal payload parsing, vision preprocessing,
/// ZKVI SHM serialization, token expansion, and audio/STT handling.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MmError {
    /// Malformed or disallowed multimodal input (HTTP 400).
    #[error("{message}")]
    Multimodal {
        message: String,
        http_status: u16,
        err_type: &'static str,
        code: &'static str,
    },

    /// Vision inputs targeting a model/engine without `--vision` support (HTTP 400).
    #[error("{message}")]
    VisionUnsupported { message: String },

    /// Uploaded audio bytes failed validation (HTTP 400).
    #[error("{message}")]
    AudioValidation { message: String },

    /// No local STT backend is configured or installed (HTTP 501).
    #[error("{message}")]
    SttUnavailable { message: String },

    /// Subprocess or runtime STT execution failure (HTTP 500).
    #[error("{message}")]
    SttExecution { message: String },

    /// Shared memory I/O or wire format error (HTTP 500 / 400).
    #[error("{message}")]
    ShmIo { message: String },
}

impl MmError {
    #[inline]
    pub fn http_status(&self) -> u16 {
        match self {
            Self::Multimodal { http_status, .. } => *http_status,
            Self::VisionUnsupported { .. } | Self::AudioValidation { .. } => 400,
            Self::SttUnavailable { .. } => 501,
            Self::SttExecution { .. } | Self::ShmIo { .. } => 500,
        }
    }

    #[inline]
    pub fn err_type(&self) -> &'static str {
        match self {
            Self::Multimodal { err_type, .. } => err_type,
            Self::VisionUnsupported { .. } | Self::AudioValidation { .. } => "invalid_request_error",
            Self::SttUnavailable { .. } | Self::SttExecution { .. } | Self::ShmIo { .. } => {
                "server_error"
            }
        }
    }

    #[inline]
    pub fn code(&self) -> &'static str {
        match self {
            Self::Multimodal { code, .. } => code,
            Self::VisionUnsupported { .. } => "vision_not_supported",
            Self::AudioValidation { .. } => "invalid_audio",
            Self::SttUnavailable { .. } => "audio_transcription_unavailable",
            Self::SttExecution { .. } => "stt_execution_failed",
            Self::ShmIo { .. } => "shm_io_error",
        }
    }

    pub fn invalid_image_url(message: impl Into<String>) -> Self {
        Self::Multimodal {
            message: message.into(),
            http_status: 400,
            err_type: "invalid_request_error",
            code: "invalid_image_url",
        }
    }

    pub fn invalid_image_data(message: impl Into<String>) -> Self {
        Self::Multimodal {
            message: message.into(),
            http_status: 400,
            err_type: "invalid_request_error",
            code: "invalid_image_data",
        }
    }

    pub fn image_too_large(message: impl Into<String>) -> Self {
        Self::Multimodal {
            message: message.into(),
            http_status: 400,
            err_type: "invalid_request_error",
            code: "image_too_large",
        }
    }

    pub fn remote_image_url_disabled() -> Self {
        Self::Multimodal {
            message: "External HTTP(S) image URLs are disabled for SSRF safety; pass a data:image/...;base64,... URL or set ZAKO_ALLOW_REMOTE_IMAGE_URLS=1".to_string(),
            http_status: 400,
            err_type: "invalid_request_error",
            code: "remote_image_url_disabled",
        }
    }

    pub fn remote_image_fetch_failed(message: impl Into<String>) -> Self {
        Self::Multimodal {
            message: message.into(),
            http_status: 400,
            err_type: "invalid_request_error",
            code: "remote_image_fetch_failed",
        }
    }

    pub fn too_many_images(max_images: usize) -> Self {
        Self::Multimodal {
            message: format!("Too many images in a single request (max {max_images})"),
            http_status: 400,
            err_type: "invalid_request_error",
            code: "too_many_images",
        }
    }

    pub fn invalid_image_tokens(message: impl Into<String>) -> Self {
        Self::Multimodal {
            message: message.into(),
            http_status: 400,
            err_type: "invalid_request_error",
            code: "invalid_image_tokens",
        }
    }

    pub fn invalid_audio(message: impl Into<String>) -> Self {
        Self::AudioValidation {
            message: message.into(),
        }
    }

    pub fn vision_unsupported() -> Self {
        Self::VisionUnsupported {
            message: "Model does not support vision inputs".to_string(),
        }
    }

    pub fn stt_unavailable(message: impl Into<String>) -> Self {
        Self::SttUnavailable {
            message: message.into(),
        }
    }

    pub fn stt_execution(message: impl Into<String>) -> Self {
        Self::SttExecution {
            message: message.into(),
        }
    }

    pub fn shm_io(message: impl Into<String>) -> Self {
        Self::ShmIo {
            message: message.into(),
        }
    }
}
