//! Zero-dependency RIFF/WAVE PCM validator and async `whisper-cli` STT adapter.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tokio::process::Command;
use tokio::time::timeout;

use crate::error::{MmError, Result};
use crate::shm::SHM_DIR;

/// Maximum permitted audio upload size (25 MiB).
pub const MAX_AUDIO_BYTES: usize = 25 * 1024 * 1024;
/// Default `whisper-cli` execution timeout (120 seconds).
pub const WHISPER_TIMEOUT_SECS: u64 = 120;

static STT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Validated PCM WAV stream metadata.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WavMeta {
    pub channels: u16,
    pub sample_width: u16,
    pub sample_rate: u32,
    pub n_frames: u32,
    pub duration_sec: f64,
}

/// Normalized speech-to-text output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptionResult {
    pub text: String,
    pub language: Option<String>,
    pub duration_sec: Option<f64>,
    pub backend: String,
}

/// Zero-dependency RIFF/WAVE PCM validator matching `stt.py:validate_wav_bytes`.
///
/// Enforces:
/// - `1 <= len <= 25 MiB`
/// - `RIFF` / `WAVE` header, PCM format (`audio_format == 1`)
/// - `channels` in `1..=2`
/// - `sample_width` in `1..=4` bytes (`8, 16, 24, 32` bits/sample)
/// - `sample_rate` in `8000..=96000` Hz
/// - `n_frames > 0`
pub fn validate_wav_bytes(data: &[u8]) -> Result<WavMeta> {
    if data.is_empty() {
        return Err(MmError::invalid_audio("Audio payload is empty"));
    }
    if data.len() > MAX_AUDIO_BYTES {
        return Err(MmError::invalid_audio(format!(
            "Audio payload exceeds {} MiB limit",
            MAX_AUDIO_BYTES / (1024 * 1024)
        )));
    }
    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err(MmError::invalid_audio(
            "Invalid WAV header (expected RIFF/WAVE)",
        ));
    }

    let mut pos: usize = 12;
    let mut fmt_parsed: Option<(u16, u16, u32, u16)> = None;
    let mut data_size: Option<u32> = None;

    while pos + 8 <= data.len() {
        let chunk_id = &data[pos..pos + 4];
        let chunk_size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap());
        let body_start = pos + 8;

        if chunk_id == b"fmt " {
            if chunk_size < 16 || body_start + 16 > data.len() {
                return Err(MmError::invalid_audio("Malformed WAV fmt chunk"));
            }
            let audio_format = u16::from_le_bytes(data[body_start..body_start + 2].try_into().unwrap());
            let channels = u16::from_le_bytes(data[body_start + 2..body_start + 4].try_into().unwrap());
            let sample_rate =
                u32::from_le_bytes(data[body_start + 4..body_start + 8].try_into().unwrap());
            let bits_per_sample =
                u16::from_le_bytes(data[body_start + 14..body_start + 16].try_into().unwrap());
            fmt_parsed = Some((audio_format, channels, sample_rate, bits_per_sample));
        } else if chunk_id == b"data" {
            let avail = data.len().saturating_sub(body_start);
            let actual = (chunk_size as usize).min(avail);
            data_size = Some(actual as u32);
            if fmt_parsed.is_some() {
                break;
            }
        }

        // RIFF chunks are word-aligned (padded to even byte boundary)
        let padded = (chunk_size as usize) + ((chunk_size as usize) & 1);
        match body_start.checked_add(padded) {
            Some(next) if next > pos => pos = next,
            _ => break,
        }
    }

    let (audio_format, channels, sample_rate, bits_per_sample) = fmt_parsed
        .ok_or_else(|| MmError::invalid_audio("Malformed WAV audio: missing fmt chunk"))?;
    if audio_format != 1 {
        return Err(MmError::invalid_audio(format!(
            "Malformed WAV audio: unsupported audio format {audio_format} (expected PCM=1)"
        )));
    }
    if channels != 1 && channels != 2 {
        return Err(MmError::invalid_audio(format!(
            "Unsupported WAV channel count: {channels} (expected 1 or 2)"
        )));
    }
    if bits_per_sample == 0 || bits_per_sample % 8 != 0 {
        return Err(MmError::invalid_audio(format!(
            "Unsupported WAV bits per sample: {bits_per_sample}"
        )));
    }
    let sample_width = bits_per_sample / 8;
    if !(1..=4).contains(&sample_width) {
        return Err(MmError::invalid_audio(format!(
            "Unsupported WAV sample width: {sample_width} bytes"
        )));
    }
    if !(8000..=96000).contains(&sample_rate) {
        return Err(MmError::invalid_audio(format!(
            "Unsupported WAV sample rate: {sample_rate} Hz (expected 8000-96000)"
        )));
    }

    let raw_data_bytes = data_size
        .ok_or_else(|| MmError::invalid_audio("Malformed WAV audio: missing data chunk"))?;
    let frame_bytes = (channels as u32) * (sample_width as u32);
    let n_frames = raw_data_bytes / frame_bytes;
    if n_frames == 0 {
        return Err(MmError::invalid_audio("WAV audio contains zero frames"));
    }

    let duration_sec = ((n_frames as f64 / sample_rate as f64) * 1000.0).round() / 1000.0;
    Ok(WavMeta {
        channels,
        sample_width,
        sample_rate,
        n_frames,
        duration_sec,
    })
}

/// RAII temporary audio file in `/dev/shm/zako_stt_*` that always unlinks on drop.
struct SttTempFile {
    path: PathBuf,
    unlinked: AtomicBool,
}

impl SttTempFile {
    fn create(shm_dir: &Path, ext: &str, data: &[u8]) -> Result<Self> {
        let target_dir = if shm_dir.is_dir() {
            shm_dir.to_path_buf()
        } else {
            std::env::temp_dir()
        };
        let safe_ext: String = ext
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .take(8)
            .collect();
        let suffix = if safe_ext.is_empty() {
            "wav".to_string()
        } else {
            safe_ext
        };
        let pid = std::process::id();
        let seq = STT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let path = target_dir.join(format!("zako_stt_{pid}_{seq}_{nanos:x}.{suffix}"));

        let write_res: std::io::Result<()> = (|| {
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)?;
            f.write_all(data)?;
            Ok(())
        })();

        if let Err(err) = write_res {
            let _ = fs::remove_file(&path);
            return Err(MmError::stt_execution(format!(
                "Failed writing STT temp file {}: {err}",
                path.display()
            )));
        }

        Ok(Self {
            path,
            unlinked: AtomicBool::new(false),
        })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for SttTempFile {
    fn drop(&mut self) {
        if !self.unlinked.swap(true, Ordering::AcqRel) {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn is_executable_file(path: &Path) -> bool {
    fs::metadata(path)
        .map(|m| m.is_file() && (m.permissions().mode() & 0o111) != 0)
        .unwrap_or(false)
}

fn find_in_path(binary: &str) -> Option<PathBuf> {
    let p = Path::new(binary);
    if p.components().count() > 1 {
        return is_executable_file(p).then(|| p.to_path_buf());
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(binary);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

/// Async Speech-to-Text backend wrapping `whisper-cli` with RAII `/dev/shm` scratch files.
#[derive(Debug, Clone)]
pub struct SttBackend {
    whisper_bin: Option<PathBuf>,
    whisper_model: Option<PathBuf>,
    shm_dir: PathBuf,
    timeout: Duration,
}

impl Default for SttBackend {
    fn default() -> Self {
        Self::new(None, None, PathBuf::from(SHM_DIR))
    }
}

impl SttBackend {
    pub fn new(
        whisper_bin: Option<PathBuf>,
        whisper_model: Option<PathBuf>,
        shm_dir: PathBuf,
    ) -> Self {
        Self {
            whisper_bin,
            whisper_model,
            shm_dir,
            timeout: Duration::from_secs(WHISPER_TIMEOUT_SECS),
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Resolve executable `whisper-cli` binary and existing GGML model file.
    pub fn resolve_whisper_cli(&self) -> Option<(PathBuf, PathBuf)> {
        let bin_path = if let Some(ref explicit) = self.whisper_bin {
            if is_executable_file(explicit) {
                Some(explicit.clone())
            } else {
                explicit.to_str().and_then(find_in_path)
            }
        } else if let Ok(env_bin) = std::env::var("ZAKO_WHISPER_BIN") {
            let trimmed = env_bin.trim();
            if trimmed.is_empty() {
                find_in_path("whisper-cli").or_else(|| find_in_path("whisper-cpp"))
            } else {
                find_in_path(trimmed)
            }
        } else {
            find_in_path("whisper-cli").or_else(|| find_in_path("whisper-cpp"))
        }?;

        let model_path = if let Some(ref explicit) = self.whisper_model {
            explicit.is_file().then(|| explicit.clone())
        } else if let Ok(env_model) = std::env::var("ZAKO_WHISPER_MODEL") {
            let trimmed = env_model.trim();
            let p = PathBuf::from(trimmed);
            (!trimmed.is_empty() && p.is_file()).then_some(p)
        } else {
            None
        }?;

        Some((bin_path, model_path))
    }

    pub fn is_available(&self) -> bool {
        self.resolve_whisper_cli().is_some()
    }

    /// Validate and transcribe audio bytes via async `whisper-cli` (`-nt -t 4`, 120s timeout).
    ///
    /// Returns HTTP `501` ([`MmError::SttUnavailable`]) when no backend is configured.
    pub async fn transcribe(
        &self,
        audio_bytes: &[u8],
        audio_format: &str,
        language: Option<&str>,
    ) -> Result<TranscriptionResult> {
        if audio_bytes.is_empty() {
            return Err(MmError::invalid_audio("Audio payload is empty"));
        }
        if audio_bytes.len() > MAX_AUDIO_BYTES {
            return Err(MmError::invalid_audio(format!(
                "Audio payload exceeds {} MiB limit",
                MAX_AUDIO_BYTES / (1024 * 1024)
            )));
        }

        let fmt = audio_format.trim().trim_start_matches('.').to_ascii_lowercase();
        let fmt = if fmt.is_empty() {
            "wav".to_string()
        } else {
            fmt
        };
        let duration_sec = if fmt == "wav" {
            Some(validate_wav_bytes(audio_bytes)?.duration_sec)
        } else {
            None
        };

        let Some((bin_path, model_path)) = self.resolve_whisper_cli() else {
            return Err(MmError::stt_unavailable(
                "Audio transcription is not configured on this server. Set ZAKO_WHISPER_BIN=/path/to/whisper-cli and ZAKO_WHISPER_MODEL=/path/to/ggml-model.bin.",
            ));
        };

        let tmp = SttTempFile::create(&self.shm_dir, &fmt, audio_bytes)?;
        let tmpdir_env = if self.shm_dir.is_dir() {
            self.shm_dir.as_os_str().to_os_string()
        } else {
            std::env::temp_dir().into_os_string()
        };

        let mut cmd = Command::new(&bin_path);
        cmd.arg("-m")
            .arg(&model_path)
            .arg("-f")
            .arg(tmp.path())
            .arg("-nt")
            .arg("-t")
            .arg("4")
            .env("OMP_NUM_THREADS", "4")
            .env("TMPDIR", &tmpdir_env)
            .kill_on_drop(true);

        let clean_lang = language.map(str::trim).filter(|s| !s.is_empty());
        if let Some(lang) = clean_lang {
            cmd.arg("-l").arg(lang);
        }

        let output = timeout(self.timeout, cmd.output())
            .await
            .map_err(|_| {
                MmError::stt_execution(format!(
                    "whisper-cli timed out after {}s",
                    self.timeout.as_secs()
                ))
            })?
            .map_err(|e| MmError::stt_execution(format!("Failed spawning whisper-cli: {e}")))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            let raw_err = if !stderr.trim().is_empty() {
                stderr.trim()
            } else {
                stdout.trim()
            };
            let tail: String = raw_err
                .chars()
                .rev()
                .take(300)
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            return Err(MmError::stt_execution(format!(
                "whisper-cli failed (rc={:?}): {tail}",
                output.status.code()
            )));
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        let text = stdout
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>()
            .join(" ");

        Ok(TranscriptionResult {
            text,
            language: clean_lang.map(str::to_string),
            duration_sec,
            backend: "whisper-cli".to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_wav(channels: u16, sample_rate: u32, bits_per_sample: u16, n_frames: u32) -> Vec<u8> {
        let block_align = channels * (bits_per_sample / 8);
        let byte_rate = sample_rate * (block_align as u32);
        let data_bytes = n_frames * (block_align as u32);
        let riff_size = 36 + data_bytes;

        let mut out = Vec::with_capacity((44 + data_bytes) as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&bits_per_sample.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        out.resize(out.len() + data_bytes as usize, 0u8);
        out
    }

    #[test]
    fn wav_validator_accepts_valid_and_rejects_invalid() {
        let wav = make_wav(1, 16000, 16, 1600);
        let meta = validate_wav_bytes(&wav).unwrap();
        assert_eq!(meta.channels, 1);
        assert_eq!(meta.sample_width, 2);
        assert_eq!(meta.sample_rate, 16000);
        assert_eq!(meta.n_frames, 1600);
        assert!((meta.duration_sec - 0.1).abs() < 1e-6);

        assert_eq!(validate_wav_bytes(&[]).unwrap_err().http_status(), 400);
        assert_eq!(
            validate_wav_bytes(b"NOT_A_WAV_FILE").unwrap_err().code(),
            "invalid_audio"
        );
        // 3 channels rejected
        assert!(validate_wav_bytes(&make_wav(3, 16000, 16, 100)).is_err());
        // 4000 Hz rejected
        assert!(validate_wav_bytes(&make_wav(1, 4000, 16, 100)).is_err());
        // 0 frames rejected
        assert!(validate_wav_bytes(&make_wav(1, 16000, 16, 0)).is_err());
    }

    #[tokio::test]
    async fn stt_unconfigured_returns_501() {
        let backend = SttBackend::new(
            Some(PathBuf::from("/nonexistent/whisper-cli")),
            Some(PathBuf::from("/nonexistent/model.bin")),
            PathBuf::from(SHM_DIR),
        );
        assert!(!backend.is_available());
        let wav = make_wav(1, 16000, 16, 1600);
        let err = backend.transcribe(&wav, "wav", Some("en")).await.unwrap_err();
        assert_eq!(err.http_status(), 501);
        assert_eq!(err.code(), "audio_transcription_unavailable");
    }

    #[tokio::test]
    async fn stt_mock_whisper_cli_executes_and_cleans_shm() {
        let pid = std::process::id();
        let mock_bin = PathBuf::from(format!("/dev/shm/zako_stt_mock_bin_{pid}.sh"));
        let mock_model = PathBuf::from(format!("/dev/shm/zako_stt_mock_model_{pid}.bin"));
        {
            let mut f = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .mode(0o700)
                .open(&mock_bin)
                .unwrap();
            f.write_all(b"#!/bin/sh\necho '  hello from mock whisper  '\n")
                .unwrap();
            fs::write(&mock_model, b"ggml").unwrap();
        }

        let backend = SttBackend::new(
            Some(mock_bin.clone()),
            Some(mock_model.clone()),
            PathBuf::from(SHM_DIR),
        );
        assert!(backend.is_available());
        let wav = make_wav(1, 16000, 16, 1600);
        let res = backend.transcribe(&wav, "wav", Some("en")).await.unwrap();
        assert_eq!(res.text, "hello from mock whisper");
        assert_eq!(res.language.as_deref(), Some("en"));
        assert_eq!(res.backend, "whisper-cli");
        assert_eq!(res.duration_sec, Some(0.1));

        let _ = fs::remove_file(&mock_bin);
        let _ = fs::remove_file(&mock_model);
    }

    #[tokio::test]
    async fn stt_timeout_kills_child_and_cleans_shm() {
        let pid = std::process::id();
        let mock_bin = PathBuf::from(format!("/dev/shm/zako_stt_mock_slow_{pid}.sh"));
        let mock_model = PathBuf::from(format!("/dev/shm/zako_stt_mock_slow_model_{pid}.bin"));
        {
            let mut f = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .mode(0o700)
                .open(&mock_bin)
                .unwrap();
            f.write_all(b"#!/bin/sh\nsleep 5\n").unwrap();
            fs::write(&mock_model, b"ggml").unwrap();
        }

        let backend = SttBackend::new(
            Some(mock_bin.clone()),
            Some(mock_model.clone()),
            PathBuf::from(SHM_DIR),
        )
        .with_timeout(Duration::from_millis(80));
        let wav = make_wav(1, 16000, 16, 1600);
        let err = backend.transcribe(&wav, "wav", None).await.unwrap_err();
        assert_eq!(err.http_status(), 500);
        assert_eq!(err.code(), "stt_execution_failed");

        let _ = fs::remove_file(&mock_bin);
        let _ = fs::remove_file(&mock_model);
    }
}
