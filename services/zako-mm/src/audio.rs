//! Gemma 4 unified audio WAV decoding, ZKAU SHM serialization, and token expansion.
//!
//! Matches `engines/zako/tools/zako_serving/multimodal.py`:
//! - Decode RIFF/WAVE PCM (8/16/24/32-bit, mono or multi-channel downmix) to 16 kHz mono f32 in `[-1.0, 1.0]`.
//! - Right-pad with zeros to a multiple of `640` samples (`40 ms/tok`, max `750` tokens = `480_000` samples).
//! - Write binary `ZKAU` v1 SHM file (`/dev/shm/zako_aud_<rid>`, `0o600`, RAII unlink on drop).
//! - Expand `<|audio|>` placeholder tokens into `[256000, 258881 * T, 258883]`.

use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::error::{MmError, Result};
use crate::shm::SHM_DIR;
use crate::stt::MAX_AUDIO_BYTES;

/// 4-byte binary magic header for Zako Audio SHM payloads.
pub const ZKAU_MAGIC: [u8; 4] = *b"ZKAU";
/// Current ZKAU wire format version.
pub const ZKAU_VERSION: u32 = 1;
/// Fixed ZKAU header size in bytes (`magic + version + num_clips + total_tokens + frame_dim + flags`).
pub const ZKAU_HEADER_SIZE: usize = 24;
/// Required prefix for audio SHM filenames.
pub const AUDIO_SHM_PREFIX: &str = "zako_aud_";

/// Gemma 4 unified audio target sample rate (16 kHz).
pub const GEMMA4_AUDIO_SAMPLE_RATE: u32 = 16_000;
/// Gemma 4 audio frame dimension (`40 ms @ 16 kHz = 640 samples/tok`).
pub const GEMMA4_AUDIO_FRAME_DIM: u32 = 640;
/// Maximum Gemma 4 audio soft tokens per clip (`30 s @ 25 tok/s = 750`).
pub const GEMMA4_MAX_AUDIO_TOKENS: u32 = 750;

/// Beginning-of-audio token ID for Gemma 4.
pub const GEMMA4_BOA_TOKEN_ID: u32 = 256_000;
/// Audio soft-token placeholder ID for Gemma 4.
pub const GEMMA4_AUDIO_SOFT_TOKEN_ID: u32 = 258_881;
/// End-of-audio token ID for Gemma 4.
pub const GEMMA4_EOA_TOKEN_ID: u32 = 258_883;
/// Canonical text placeholder spliced into normalized OpenAI message content for native audio.
pub const AUDIO_PLACEHOLDER_STR: &str = "<|audio|>";

static AUDIO_SHM_SEQ: AtomicU64 = AtomicU64::new(1);
static FFMPEG_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Wall-clock timeout for `ffmpeg` audio transcoding subprocesses.
const FFMPEG_TIMEOUT: Duration = Duration::from_secs(30);
/// Maximum decoded f32le PCM bytes accepted from `ffmpeg` stdout (64 MiB).
const MAX_FFMPEG_STDOUT_BYTES: usize = 64 * 1024 * 1024;
/// Maximum stderr bytes captured from `ffmpeg` for error diagnostics.
const MAX_FFMPEG_STDERR_BYTES: u64 = 64 * 1024;

/// Preprocessed Gemma 4 unified audio frames ready for ZKAU SHM serialization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessedAudio {
    pub frames_f32: Vec<u8>,
    pub n_tokens: u32,
    pub frame_dim: u32,
    pub sample_rate: u32,
    pub n_samples: u32,
}

/// Parsed ZKAU payload returned by [`read_audio_shm`] / [`parse_zkau_bytes`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedAudioShm {
    pub magic: [u8; 4],
    pub version: u32,
    pub num_clips: u32,
    pub total_tokens: u32,
    pub frame_dim: u32,
    pub flags: u32,
    pub frames_f32: Vec<u8>,
}

/// RAII handle to a `/dev/shm/zako_aud_<rid>` binary audio payload.
#[derive(Debug)]
pub struct AudioShmHandle {
    pub shm_name: String,
    pub shm_path: PathBuf,
    pub n_clips: u32,
    pub total_tokens: u32,
    pub token_counts: Vec<u32>,
    pub byte_size: usize,
    unlinked: AtomicBool,
}

impl AudioShmHandle {
    pub fn unlink(&self) -> bool {
        if self.unlinked.swap(true, Ordering::AcqRel) {
            return false;
        }
        fs::remove_file(&self.shm_path).is_ok()
    }
}

impl Drop for AudioShmHandle {
    fn drop(&mut self) {
        let _ = self.unlink();
    }
}

/// Validate `^zako_aud_[A-Za-z0-9_-]{4,64}$`.
pub fn is_safe_audio_shm_name(name: &str) -> bool {
    let Some(suffix) = name.strip_prefix(AUDIO_SHM_PREFIX) else {
        return false;
    };
    let len = suffix.len();
    (4..=64).contains(&len)
        && suffix
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Safely unlink `<shm_dir>/<shm_name>` if valid and present.
pub fn unlink_audio_shm(shm_name: &str, shm_dir: impl AsRef<Path>) -> bool {
    let clean = shm_name.trim();
    if !is_safe_audio_shm_name(clean) {
        return false;
    }
    fs::remove_file(shm_dir.as_ref().join(clean)).is_ok()
}

fn sanitize_or_generate_audio_rid(request_id: Option<&str>) -> String {
    if let Some(raw) = request_id {
        let cleaned: String = raw
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
            .take(64)
            .collect();
        if cleaned.len() >= 4 {
            return cleaned;
        }
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let pid = std::process::id() as u64;
    let seq = AUDIO_SHM_SEQ.fetch_add(1, Ordering::Relaxed);
    format!(
        "{:08x}{:04x}{:04x}",
        (nanos ^ (pid << 16)) as u32,
        (pid & 0xFFFF) as u16,
        (seq & 0xFFFF) as u16
    )
}

/// Inspect a `.g4vis` file header to detect whether it contains a `UCFG` unified audio projection.
pub fn inspect_g4vis_supports_audio(path: &Path) -> bool {
    use std::io::{Read, Seek, SeekFrom};

    // G4VIS header: <QIIQQ (32 bytes): magic(u64="ZKG4VIS1"), version(u32), n_tensors(u32), data_off(u64), res(u64)
    const G4VIS_MAGIC_U64: u64 = u64::from_le_bytes(*b"ZKG4VIS1");
    const G4VIS_HEADER_SIZE: u64 = 32;
    const G4VIS_ENTRY_SIZE: u64 = 184;
    const UCFG_META_SIZE: usize = 64;

    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    let mut hdr = [0u8; G4VIS_HEADER_SIZE as usize];
    if f.read_exact(&mut hdr).is_err() {
        return false;
    }
    let magic = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
    if magic != G4VIS_MAGIC_U64 {
        return false;
    }
    let n_tensors = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as u64;
    let Some(meta_off) = n_tensors
        .checked_mul(G4VIS_ENTRY_SIZE)
        .and_then(|v| v.checked_add(G4VIS_HEADER_SIZE))
    else {
        return false;
    };
    if f.seek(SeekFrom::Start(meta_off)).is_err() {
        return false;
    }
    let mut meta = [0u8; UCFG_META_SIZE];
    if f.read_exact(&mut meta).is_err() {
        return false;
    }
    if &meta[0..4] != b"UCFG" {
        return false;
    }
    // Field 8 (offset 4 + 7*4 = 32..36) is unified audio flag
    let audio_flag = u32::from_le_bytes(meta[32..36].try_into().unwrap());
    audio_flag != 0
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

/// Resolve an executable `ffmpeg` binary via `ZAKO_FFMPEG_BIN`, `PATH`, or standard system/conda dirs.
pub fn find_ffmpeg_bin() -> Option<PathBuf> {
    if let Ok(env_bin) = std::env::var("ZAKO_FFMPEG_BIN") {
        let trimmed = env_bin.trim();
        if !trimmed.is_empty() {
            if let Some(found) = find_in_path(trimmed) {
                return Some(found);
            }
        }
    }
    if let Some(found) = find_in_path("ffmpeg") {
        return Some(found);
    }
    if let Ok(home) = std::env::var("HOME") {
        let local_ff = PathBuf::from(home).join(".local/bin/ffmpeg");
        if is_executable_file(&local_ff) {
            return Some(local_ff);
        }
    }
    for static_path in [
        "/usr/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "/opt/homebrew/bin/ffmpeg",
    ] {
        let p = Path::new(static_path);
        if is_executable_file(p) {
            return Some(p.to_path_buf());
        }
    }
    for envs_root in ["/opt/miniforge/envs", "/opt/conda/envs"] {
        let root = Path::new(envs_root);
        let Ok(entries) = fs::read_dir(root) else {
            continue;
        };
        let mut candidates: Vec<PathBuf> = entries
            .filter_map(|e| e.ok())
            .map(|e| e.path().join("bin").join("ffmpeg"))
            .filter(|p| is_executable_file(p))
            .collect();
        candidates.sort();
        if let Some(first) = candidates.into_iter().next() {
            return Some(first);
        }
    }
    None
}

/// RAII temporary input file in `/dev/shm` for seek-requiring audio containers (`m4a`/`mp4`/etc.).
struct FfmpegTempFile {
    path: PathBuf,
    unlinked: AtomicBool,
}

impl FfmpegTempFile {
    fn create(data: &[u8]) -> Result<Self> {
        let shm = Path::new(SHM_DIR);
        let dir = if shm.is_dir() {
            shm.to_path_buf()
        } else {
            std::env::temp_dir()
        };
        let pid = std::process::id();
        let seq = FFMPEG_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let path = dir.join(format!("zako_ff_{pid}_{seq}_{nanos:x}.bin"));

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
            return Err(MmError::invalid_audio(format!(
                "Failed writing audio temp file {}: {err}",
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

impl Drop for FfmpegTempFile {
    fn drop(&mut self) {
        if !self.unlinked.swap(true, Ordering::AcqRel) {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn needs_seekable_input(data: &[u8]) -> bool {
    if data.len() >= 8 && &data[4..8] == b"ftyp" {
        return true; // MP4 / M4A / 3GP / MOV / ALAC-in-M4A
    }
    if data.len() >= 4
        && matches!(
            &data[0..4],
            b"caff" | b"FORM" | b"MAC " | b"wvpk" | b"\x30\x26\xb2\x75"
        )
    {
        return true; // CAF, AIFF, APE, WavPack, ASF/WMA
    }
    false
}

fn run_ffmpeg_child(
    mut cmd: Command,
    stdin_bytes: Option<&[u8]>,
    timeout: Duration,
    max_stdout_bytes: usize,
    mode_label: &str,
) -> std::result::Result<Vec<u8>, String> {
    if stdin_bytes.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed spawning ffmpeg: {e}"))?;

    let mut stdin = child.stdin.take();
    let mut stdout = child.stdout.take();
    let mut stderr = child.stderr.take();

    let child = Arc::new(Mutex::new(child));
    let done = Arc::new((Mutex::new(false), Condvar::new()));
    let timed_out = Arc::new(AtomicBool::new(false));
    let overflowed = Arc::new(AtomicBool::new(false));

    let (out_res, err_res, wait_res) = std::thread::scope(|s| {
        let child_wd = Arc::clone(&child);
        let done_wd = Arc::clone(&done);
        let timed_out_wd = Arc::clone(&timed_out);
        let watchdog = s.spawn(move || {
            let (lock, cvar) = &*done_wd;
            let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            let (guard, _) = cvar
                .wait_timeout_while(guard, timeout, |finished| !*finished)
                .unwrap_or_else(|e| e.into_inner());
            if !*guard {
                timed_out_wd.store(true, Ordering::SeqCst);
                if let Ok(mut c) = child_wd.lock() {
                    let _ = c.kill();
                }
            }
        });

        let writer = s.spawn(move || {
            if let (Some(bytes), Some(mut si)) = (stdin_bytes, stdin.take()) {
                let _ = si.write_all(bytes);
                drop(si);
            }
        });

        let err_reader = s.spawn(move || {
            let mut buf = Vec::new();
            if let Some(se) = stderr.take() {
                let _ = se.take(MAX_FFMPEG_STDERR_BYTES).read_to_end(&mut buf);
            }
            buf
        });

        let mut out_buf = Vec::new();
        if let Some(mut so) = stdout.take() {
            let mut chunk = [0u8; 8192];
            loop {
                match so.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        if out_buf.len().saturating_add(n) > max_stdout_bytes {
                            overflowed.store(true, Ordering::SeqCst);
                            drop(so);
                            if let Ok(mut c) = child.lock() {
                                let _ = c.kill();
                            }
                            break;
                        }
                        out_buf.extend_from_slice(&chunk[..n]);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        }

        let wait_res = child
            .lock()
            .map_err(|_| std::io::Error::other("ffmpeg child mutex poisoned"))
            .and_then(|mut c| c.wait());

        {
            let (lock, cvar) = &*done;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            *guard = true;
            cvar.notify_all();
        }

        let _ = writer.join();
        let err_buf = err_reader.join().unwrap_or_default();
        let _ = watchdog.join();
        (out_buf, err_buf, wait_res)
    });

    if timed_out.load(Ordering::SeqCst) {
        return Err(format!(
            "ffmpeg {mode_label} timed out after {}s",
            timeout.as_secs()
        ));
    }
    if overflowed.load(Ordering::SeqCst) {
        return Err(format!(
            "ffmpeg {mode_label} stdout exceeded {max_stdout_bytes} byte limit"
        ));
    }

    let status = wait_res.map_err(|e| format!("Failed waiting on ffmpeg: {e}"))?;
    if !status.success() || out_res.len() < 4 {
        let err_msg = String::from_utf8_lossy(&err_res).trim().to_string();
        return Err(if err_msg.is_empty() {
            format!("ffmpeg {mode_label} decode failed (rc={:?})", status.code())
        } else {
            err_msg
        });
    }
    Ok(out_res)
}

fn run_ffmpeg_pipe(
    ffmpeg: &Path,
    audio_bytes: &[u8],
    target_sr: u32,
    max_duration_sec: Option<f64>,
) -> std::result::Result<Vec<u8>, String> {
    let mut cmd = Command::new(ffmpeg);
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "2",
        "-i",
        "pipe:0",
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
    ])
    .arg(target_sr.to_string());
    if let Some(dur) = max_duration_sec {
        cmd.arg("-t").arg(format!("{dur:.3}"));
    }
    cmd.args(["-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"])
        .env("TMPDIR", SHM_DIR);

    run_ffmpeg_child(
        cmd,
        Some(audio_bytes),
        FFMPEG_TIMEOUT,
        MAX_FFMPEG_STDOUT_BYTES,
        "pipe",
    )
}

fn run_ffmpeg_shm_file(
    ffmpeg: &Path,
    audio_bytes: &[u8],
    target_sr: u32,
    max_duration_sec: Option<f64>,
) -> std::result::Result<Vec<u8>, String> {
    let tmp = FfmpegTempFile::create(audio_bytes).map_err(|e| e.to_string())?;
    let mut cmd = Command::new(ffmpeg);
    cmd.args([
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "2",
        "-i",
    ])
    .arg(tmp.path())
    .args(["-vn", "-sn", "-dn", "-ac", "1", "-ar"])
    .arg(target_sr.to_string());
    if let Some(dur) = max_duration_sec {
        cmd.arg("-t").arg(format!("{dur:.3}"));
    }
    cmd.args(["-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"])
        .env("TMPDIR", SHM_DIR);

    let res = run_ffmpeg_child(
        cmd,
        None,
        FFMPEG_TIMEOUT,
        MAX_FFMPEG_STDOUT_BYTES,
        "file",
    );
    // Explicitly drop tmp immediately after ffmpeg finishes
    drop(tmp);
    res
}

/// Transcode arbitrary audio container/codec bytes to mono f32 samples at `target_sr` via `ffmpeg`.
///
/// Uses in-memory `pipe:0` for streamable formats and an RAII `/dev/shm` temp file for
/// seek-requiring containers (`m4a`, `mp4`, `3gp`, `caf`, `aiff`, `wma`, etc.) or on pipe fallback.
pub fn transcode_audio_to_f32le_mono(
    audio_bytes: &[u8],
    target_sr: u32,
    max_duration_sec: Option<f64>,
) -> Result<Vec<f32>> {
    if audio_bytes.is_empty() {
        return Err(MmError::invalid_audio("Audio payload is empty"));
    }
    if audio_bytes.len() > MAX_AUDIO_BYTES {
        return Err(MmError::invalid_audio(format!(
            "Audio payload exceeds {} MiB limit",
            MAX_AUDIO_BYTES / (1024 * 1024)
        )));
    }
    let ffmpeg = find_ffmpeg_bin().ok_or_else(|| {
        MmError::invalid_audio(
            "Non-WAV audio requires ffmpeg (install ffmpeg or set ZAKO_FFMPEG_BIN)",
        )
    })?;

    let raw_f32le = if needs_seekable_input(audio_bytes) {
        run_ffmpeg_shm_file(&ffmpeg, audio_bytes, target_sr, max_duration_sec)
    } else {
        match run_ffmpeg_pipe(&ffmpeg, audio_bytes, target_sr, max_duration_sec) {
            Ok(bytes) => Ok(bytes),
            Err(err) if err.contains("timed out") || err.contains("exceeded") => Err(err),
            Err(_) => run_ffmpeg_shm_file(&ffmpeg, audio_bytes, target_sr, max_duration_sec),
        }
    }
    .map_err(|msg| MmError::invalid_audio(format!("Audio decode failed: {msg}")))?;

    let n_samples = raw_f32le.len() / 4;
    if n_samples == 0 {
        return Err(MmError::invalid_audio(
            "Decoded audio clip contains zero samples",
        ));
    }
    let mut mono = Vec::with_capacity(n_samples);
    for chunk in raw_f32le.chunks_exact(4) {
        mono.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(mono)
}

fn decode_native_wav_mono(wav_bytes: &[u8], target_sr: u32) -> Result<Vec<f32>> {
    if wav_bytes.len() < 44 {
        return Err(MmError::invalid_audio("WAV audio payload is too short"));
    }
    if &wav_bytes[0..4] != b"RIFF" || &wav_bytes[8..12] != b"WAVE" {
        return Err(MmError::invalid_audio("Invalid RIFF/WAVE header"));
    }

    let mut offset = 12usize;
    let mut audio_format: Option<u16> = None;
    let mut n_channels: Option<u16> = None;
    let mut sample_rate: Option<u32> = None;
    let mut bits_per_sample: Option<u16> = None;
    let mut pcm_data: Option<&[u8]> = None;

    while offset + 8 <= wav_bytes.len() {
        let chunk_id = &wav_bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes(
            wav_bytes[offset + 4..offset + 8].try_into().unwrap(),
        ) as usize;
        let data_start = offset + 8;
        let data_end = data_start.saturating_add(chunk_size).min(wav_bytes.len());

        if chunk_id == b"fmt " {
            if data_end - data_start < 16 {
                return Err(MmError::invalid_audio("Truncated WAV fmt chunk"));
            }
            let fmt = &wav_bytes[data_start..data_end];
            audio_format = Some(u16::from_le_bytes([fmt[0], fmt[1]]));
            n_channels = Some(u16::from_le_bytes([fmt[2], fmt[3]]));
            sample_rate = Some(u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]));
            bits_per_sample = Some(u16::from_le_bytes([fmt[14], fmt[15]]));
        } else if chunk_id == b"data" {
            pcm_data = Some(&wav_bytes[data_start..data_end]);
            if audio_format.is_some() {
                break;
            }
        }

        // RIFF chunks are word-aligned (padded to even byte boundary)
        let padded_size = chunk_size + (chunk_size & 1);
        offset = data_start.saturating_add(padded_size);
    }

    let audio_format = audio_format
        .ok_or_else(|| MmError::invalid_audio("WAV file missing fmt chunk"))?;
    let n_channels = n_channels
        .ok_or_else(|| MmError::invalid_audio("WAV file missing channel count"))? as usize;
    let sample_rate = sample_rate
        .ok_or_else(|| MmError::invalid_audio("WAV file missing sample rate"))?;
    let bits_per_sample = bits_per_sample
        .ok_or_else(|| MmError::invalid_audio("WAV file missing bits per sample"))?;
    let raw_pcm = pcm_data.ok_or_else(|| MmError::invalid_audio("WAV file missing data chunk"))?;

    // Support uncompressed PCM (1) and IEEE float (3) natively
    if audio_format != 1 && audio_format != 3 {
        return Err(MmError::invalid_audio(format!(
            "Unsupported WAV format code: {audio_format} (expected 1=PCM or 3=IEEE float)"
        )));
    }
    let sampwidth = (bits_per_sample / 8) as usize;
    if n_channels < 1
        || sample_rate == 0
        || (audio_format == 1 && !matches!(sampwidth, 1 | 2 | 3 | 4))
        || (audio_format == 3 && sampwidth != 4)
    {
        return Err(MmError::invalid_audio(format!(
            "Unsupported WAV format (fmt={audio_format}, ch={n_channels}, sr={sample_rate}, bits={bits_per_sample})"
        )));
    }

    let frame_stride = n_channels * sampwidth;
    let actual_frames = raw_pcm.len() / frame_stride;
    if actual_frames == 0 {
        return Err(MmError::invalid_audio("WAV audio clip contains zero samples"));
    }

    let mut mono = Vec::with_capacity(actual_frames);
    let inv_ch = 1.0f32 / (n_channels as f32);
    for fi in 0..actual_frames {
        let base = fi * frame_stride;
        let mut acc = 0.0f32;
        for ch in 0..n_channels {
            let off = base + ch * sampwidth;
            let val = if audio_format == 3 {
                f32::from_le_bytes(raw_pcm[off..off + 4].try_into().unwrap())
            } else {
                match sampwidth {
                    1 => (raw_pcm[off] as f32 - 128.0) / 128.0,
                    2 => i16::from_le_bytes([raw_pcm[off], raw_pcm[off + 1]]) as f32 / 32768.0,
                    3 => {
                        let mut v = (raw_pcm[off] as i32)
                            | ((raw_pcm[off + 1] as i32) << 8)
                            | ((raw_pcm[off + 2] as i32) << 16);
                        if v >= 0x800000 {
                            v -= 0x1000000;
                        }
                        v as f32 / 8_388_608.0
                    }
                    4 => {
                        i32::from_le_bytes(raw_pcm[off..off + 4].try_into().unwrap()) as f32
                            / 2_147_483_648.0
                    }
                    _ => unreachable!(),
                }
            };
            acc += val;
        }
        mono.push(acc * inv_ch);
    }

    // Band-limited windowed-sinc resample to target_sr if needed (prevents high-frequency
    // aliasing such as 8-11 kHz fricatives folding into the 16 kHz speech band).
    if sample_rate != target_sr && mono.len() > 1 {
        mono = resample_mono_sinc(&mono, sample_rate, target_sr);
    }

    Ok(mono)
}

/// Zeroth-order modified Bessel function of the first kind I0(x) for Kaiser windowing.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let y = (x * x) * 0.25;
    for k in 1..=24 {
        let kf = k as f64;
        term *= y / (kf * kf);
        sum += term;
        if term < 1e-15 * sum {
            break;
        }
    }
    sum
}

/// Band-limited Kaiser-windowed sinc resampler for mono PCM f32 audio (beta=9, ~90 dB stopband).
/// Applies a low-pass cutoff at `0.96 * min(1.0, dst_sr / src_sr)` to prevent aliasing when downsampling.
fn resample_mono_sinc(samples: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if src_sr == dst_sr || samples.len() <= 1 || src_sr == 0 || dst_sr == 0 {
        return samples.to_vec();
    }
    let in_len = samples.len();
    let ratio = (dst_sr as f64) / (src_sr as f64);
    let out_len = ((in_len as f64) * ratio).round().max(1.0) as usize;
    let step = (src_sr as f64) / (dst_sr as f64);
    const CUTOFF_SCALE: f64 = 0.96;
    const HALF_WIDTH: f64 = 24.0;
    const KAISER_BETA: f64 = 9.0;
    let cutoff = ratio.min(1.0) * CUTOFF_SCALE;
    let radius_f = (HALF_WIDTH / cutoff).ceil();
    let inv_i0 = 1.0 / bessel_i0(KAISER_BETA);

    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let center = (i as f64) * step;
        let lo = ((center - radius_f).floor() as isize).max(0);
        let hi = ((center + radius_f).ceil() as isize).min((in_len as isize) - 1);
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for j in lo..=hi {
            let d = center - (j as f64);
            let u = d / radius_f;
            if u.abs() >= 1.0 {
                continue;
            }
            let x = d * cutoff;
            let sinc = if x.abs() < 1e-12 {
                1.0
            } else {
                let px = std::f64::consts::PI * x;
                px.sin() / px
            };
            let win = bessel_i0(KAISER_BETA * (1.0 - u * u).sqrt()) * inv_i0;
            let k = sinc * win;
            acc += (samples[j as usize] as f64) * k;
            wsum += k;
        }
        let val = if wsum.abs() > 1e-12 {
            (acc / wsum) as f32
        } else {
            0.0
        };
        out.push(val);
    }
    out
}

fn finalize_mono_f32(
    mut mono: Vec<f32>,
    target_sr: u32,
    frame_dim: u32,
    max_tokens: u32,
) -> Result<ProcessedAudio> {
    if mono.is_empty() {
        return Err(MmError::invalid_audio("Audio clip contains zero samples"));
    }
    let max_samples = (max_tokens as usize) * (frame_dim as usize);
    if mono.len() > max_samples {
        mono.truncate(max_samples);
    }

    let n_samples = mono.len();
    let fd = frame_dim as usize;
    let n_tokens = ((n_samples + fd - 1) / fd).max(1);
    let padded_len = n_tokens * fd;

    let mut frames_f32 = Vec::with_capacity(padded_len * 4);
    for &s in &mono {
        let clamped = if s.is_nan() { 0.0 } else { s.clamp(-1.0, 1.0) };
        frames_f32.extend_from_slice(&clamped.to_le_bytes());
    }
    if padded_len > n_samples {
        frames_f32.resize(padded_len * 4, 0u8);
    }

    Ok(ProcessedAudio {
        frames_f32,
        n_tokens: n_tokens as u32,
        frame_dim,
        sample_rate: target_sr,
        n_samples: n_samples as u32,
    })
}

/// Decode any audio container/codec (native fast path for PCM/float WAV, `ffmpeg` fallback for
/// MP3/M4A/AAC/OGG/Opus/FLAC/WebM/MP4/AMR/AIFF/WMA/3GP/CAF/etc.) to 16 kHz mono float32 in
/// `[-1.0, 1.0]`, right-padded to a multiple of `frame_dim` (`640`), capped at `max_tokens` (`750`).
pub fn preprocess_gemma4_audio(audio_bytes: &[u8]) -> Result<ProcessedAudio> {
    preprocess_gemma4_audio_wav(audio_bytes)
}

/// Parameterized universal audio preprocessor (alias for [`preprocess_gemma4_audio_wav_with`]).
pub fn preprocess_gemma4_audio_with(
    audio_bytes: &[u8],
    target_sr: u32,
    frame_dim: u32,
    max_tokens: u32,
) -> Result<ProcessedAudio> {
    preprocess_gemma4_audio_wav_with(audio_bytes, target_sr, frame_dim, max_tokens)
}

/// Decode RIFF/WAVE PCM natively or transcode any other audio format via `ffmpeg` to 16 kHz mono
/// float32 in `[-1.0, 1.0]`, right-padded to a multiple of `frame_dim` (`640`), capped at `max_tokens` (`750`).
pub fn preprocess_gemma4_audio_wav(wav_bytes: &[u8]) -> Result<ProcessedAudio> {
    preprocess_gemma4_audio_wav_with(
        wav_bytes,
        GEMMA4_AUDIO_SAMPLE_RATE,
        GEMMA4_AUDIO_FRAME_DIM,
        GEMMA4_MAX_AUDIO_TOKENS,
    )
}

pub fn preprocess_gemma4_audio_wav_with(
    wav_bytes: &[u8],
    target_sr: u32,
    frame_dim: u32,
    max_tokens: u32,
) -> Result<ProcessedAudio> {
    if wav_bytes.is_empty() {
        return Err(MmError::invalid_audio("Audio payload is empty"));
    }
    if target_sr == 0 || frame_dim == 0 || max_tokens == 0 {
        return Err(MmError::invalid_audio("Invalid audio target parameters"));
    }

    // Fast zero-subprocess path for standard uncompressed PCM / IEEE float RIFF WAV
    if wav_bytes.len() >= 44 && &wav_bytes[0..4] == b"RIFF" && &wav_bytes[8..12] == b"WAVE" {
        if let Ok(mono) = decode_native_wav_mono(wav_bytes, target_sr) {
            return finalize_mono_f32(mono, target_sr, frame_dim, max_tokens);
        }
    }

    // Universal fallback via ffmpeg for any other format/container/codec (or compressed WAV)
    let max_samples = (max_tokens as f64) * (frame_dim as f64);
    let max_dur = (max_samples / (target_sr as f64)) + 0.5;
    let mono = transcode_audio_to_f32le_mono(wav_bytes, target_sr, Some(max_dur))?;
    finalize_mono_f32(mono, target_sr, frame_dim, max_tokens)
}

/// Serialize preprocessed audio clips into an exact `ZKAU` v1 byte buffer.
pub fn serialize_zkau_bytes(
    processed_clips: &[ProcessedAudio],
    frame_dim: u32,
) -> Result<Vec<u8>> {
    if processed_clips.is_empty() {
        return Err(MmError::invalid_audio(
            "No audio clips to serialize to audio SHM",
        ));
    }
    let num_clips = u32::try_from(processed_clips.len())
        .map_err(|_| MmError::invalid_audio("Audio clip count overflow"))?;
    let mut total_tokens: u32 = 0;
    let mut payload_bytes: usize = 0;
    for clip in processed_clips {
        if clip.frame_dim != frame_dim {
            return Err(MmError::invalid_audio(format!(
                "Audio clip frame_dim {} does not match header frame_dim {frame_dim}",
                clip.frame_dim
            )));
        }
        total_tokens = total_tokens
            .checked_add(clip.n_tokens)
            .ok_or_else(|| MmError::invalid_audio("Audio token count overflow"))?;
        payload_bytes += clip.frames_f32.len();
    }

    let mut buf = Vec::with_capacity(ZKAU_HEADER_SIZE + payload_bytes);
    buf.extend_from_slice(&ZKAU_MAGIC);
    buf.extend_from_slice(&ZKAU_VERSION.to_le_bytes());
    buf.extend_from_slice(&num_clips.to_le_bytes());
    buf.extend_from_slice(&total_tokens.to_le_bytes());
    buf.extend_from_slice(&frame_dim.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // flags = 0
    for clip in processed_clips {
        buf.extend_from_slice(&clip.frames_f32);
    }
    Ok(buf)
}

/// Write preprocessed audio clips as `ZKAU` v1 SHM to `/dev/shm/zako_aud_<rid>`.
pub fn write_audio_shm(
    processed_clips: &[ProcessedAudio],
    request_id: Option<&str>,
) -> Result<AudioShmHandle> {
    write_audio_shm_with(
        processed_clips,
        request_id,
        Path::new(SHM_DIR),
        GEMMA4_AUDIO_FRAME_DIM,
    )
}

/// Write preprocessed audio clips as `ZKAU` v1 SHM to `shm_dir` with `0o600` permissions.
pub fn write_audio_shm_with(
    processed_clips: &[ProcessedAudio],
    request_id: Option<&str>,
    shm_dir: &Path,
    frame_dim: u32,
) -> Result<AudioShmHandle> {
    let payload = serialize_zkau_bytes(processed_clips, frame_dim)?;
    let rid = sanitize_or_generate_audio_rid(request_id);
    let shm_name = format!("{AUDIO_SHM_PREFIX}{rid}");
    let shm_path = shm_dir.join(&shm_name);

    let write_res: std::io::Result<()> = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&shm_path)?;
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
        file.write_all(&payload)?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&shm_path);
        return Err(MmError::shm_io(format!(
            "Failed writing audio SHM {}: {err}",
            shm_path.display()
        )));
    }

    let n_clips = processed_clips.len() as u32;
    let total_tokens: u32 = processed_clips.iter().map(|c| c.n_tokens).sum();
    let token_counts: Vec<u32> = processed_clips.iter().map(|c| c.n_tokens).collect();

    Ok(AudioShmHandle {
        shm_name,
        shm_path,
        n_clips,
        total_tokens,
        token_counts,
        byte_size: payload.len(),
        unlinked: AtomicBool::new(false),
    })
}

/// Read and validate a `ZKAU` binary SHM file.
pub fn read_audio_shm(path_or_name: &str, shm_dir: impl AsRef<Path>) -> Result<ParsedAudioShm> {
    let p = Path::new(path_or_name);
    let full_path = if p.is_absolute() {
        p.to_path_buf()
    } else {
        shm_dir.as_ref().join(path_or_name)
    };
    let raw = fs::read(&full_path).map_err(|e| {
        MmError::shm_io(format!(
            "Failed reading audio SHM {}: {e}",
            full_path.display()
        ))
    })?;
    parse_zkau_bytes(&raw)
}

/// Parse and validate raw `ZKAU` bytes.
pub fn parse_zkau_bytes(raw: &[u8]) -> Result<ParsedAudioShm> {
    if raw.len() < ZKAU_HEADER_SIZE {
        return Err(MmError::shm_io("ZKAU payload truncated before header"));
    }
    let magic: [u8; 4] = raw[0..4].try_into().unwrap();
    if magic != ZKAU_MAGIC {
        return Err(MmError::shm_io(format!("Invalid ZKAU magic: {magic:?}")));
    }
    let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
    if version != ZKAU_VERSION {
        return Err(MmError::shm_io(format!(
            "Unsupported ZKAU version: {version}"
        )));
    }
    let num_clips = u32::from_le_bytes(raw[8..12].try_into().unwrap());
    let total_tokens = u32::from_le_bytes(raw[12..16].try_into().unwrap());
    let frame_dim = u32::from_le_bytes(raw[16..20].try_into().unwrap());
    let flags = u32::from_le_bytes(raw[20..24].try_into().unwrap());

    let expected_total = ZKAU_HEADER_SIZE
        + (total_tokens as usize) * (frame_dim as usize) * 4;
    if raw.len() != expected_total {
        return Err(MmError::shm_io(format!(
            "ZKAU byte size mismatch: got {}, expected {expected_total}",
            raw.len()
        )));
    }

    Ok(ParsedAudioShm {
        magic,
        version,
        num_clips,
        total_tokens,
        frame_dim,
        flags,
        frames_f32: raw[ZKAU_HEADER_SIZE..].to_vec(),
    })
}

/// Expand each `<|audio|>` placeholder token into `[256000, 258881 * T, 258883]`.
pub fn expand_audio_tokens(token_ids: &[u32], audio_token_counts: &[u32]) -> Result<Vec<u32>> {
    if audio_token_counts.is_empty() {
        return Ok(token_ids.to_vec());
    }
    let placeholder_id = if token_ids.contains(&GEMMA4_AUDIO_SOFT_TOKEN_ID) {
        GEMMA4_AUDIO_SOFT_TOKEN_ID
    } else {
        GEMMA4_BOA_TOKEN_ID
    };
    expand_audio_tokens_with(
        token_ids,
        audio_token_counts,
        placeholder_id,
        GEMMA4_BOA_TOKEN_ID,
        GEMMA4_AUDIO_SOFT_TOKEN_ID,
        GEMMA4_EOA_TOKEN_ID,
        GEMMA4_MAX_AUDIO_TOKENS,
    )
}

pub fn expand_audio_tokens_with(
    token_ids: &[u32],
    audio_token_counts: &[u32],
    placeholder_token_id: u32,
    boa_token_id: u32,
    soft_token_id: u32,
    eoa_token_id: u32,
    max_audio_tokens: u32,
) -> Result<Vec<u32>> {
    if audio_token_counts.is_empty() {
        return Ok(token_ids.to_vec());
    }
    let mut total_audio_tokens: usize = 0;
    for (idx, &n_tok) in audio_token_counts.iter().enumerate() {
        if n_tok < 1 || n_tok > max_audio_tokens {
            return Err(MmError::invalid_audio(format!(
                "Audio {idx} token count {n_tok} out of bounds [1, {max_audio_tokens}]"
            )));
        }
        total_audio_tokens += (n_tok as usize) + 2;
    }

    let mut expanded = Vec::with_capacity(token_ids.len() + total_audio_tokens);
    let mut aud_idx = 0usize;
    let n_clips = audio_token_counts.len();

    for &tid in token_ids {
        if tid == placeholder_token_id && aud_idx < n_clips {
            let n_tok = audio_token_counts[aud_idx] as usize;
            expanded.push(boa_token_id);
            expanded.resize(expanded.len() + n_tok, soft_token_id);
            expanded.push(eoa_token_id);
            aud_idx += 1;
        } else {
            expanded.push(tid);
        }
    }

    if aud_idx < n_clips {
        let mut final_buf = Vec::with_capacity(expanded.len() + total_audio_tokens);
        for &n_tok in audio_token_counts[aud_idx..].iter().rev() {
            final_buf.push(boa_token_id);
            final_buf.resize(final_buf.len() + (n_tok as usize), soft_token_id);
            final_buf.push(eoa_token_id);
        }
        final_buf.extend_from_slice(&expanded);
        return Ok(final_buf);
    }

    Ok(expanded)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pcm16_wav(sample_rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
        let data_bytes = (samples.len() * 2) as u32;
        let byte_rate = sample_rate * (channels as u32) * 2;
        let block_align = channels * 2;
        let riff_size = 36 + data_bytes;
        let mut buf = Vec::with_capacity((44 + data_bytes) as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&riff_size.to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&channels.to_le_bytes());
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        buf.extend_from_slice(&byte_rate.to_le_bytes());
        buf.extend_from_slice(&block_align.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        buf
    }

    #[test]
    fn wav_decode_pad_zkau_roundtrip_and_raii_drop() {
        // 1000 samples @ 16 kHz -> pads to 2 * 640 = 1280 samples (2 tokens)
        let samples: Vec<i16> = (0..1000).map(|i| ((i % 100) as i16) * 100).collect();
        let wav = make_pcm16_wav(16_000, 1, &samples);
        let proc_aud = preprocess_gemma4_audio_wav(&wav).unwrap();
        assert_eq!(proc_aud.n_samples, 1000);
        assert_eq!(proc_aud.n_tokens, 2);
        assert_eq!(proc_aud.frames_f32.len(), 2 * 640 * 4);

        let path_clone;
        {
            let handle = write_audio_shm(&[proc_aud.clone()], Some("unit_aud_1")).unwrap();
            path_clone = handle.shm_path.clone();
            assert!(handle.shm_name.starts_with(AUDIO_SHM_PREFIX));
            assert!(handle.shm_path.exists());
            let parsed = read_audio_shm(&handle.shm_name, SHM_DIR).unwrap();
            assert_eq!(parsed.magic, ZKAU_MAGIC);
            assert_eq!(parsed.version, 1);
            assert_eq!(parsed.num_clips, 1);
            assert_eq!(parsed.total_tokens, 2);
            assert_eq!(parsed.frame_dim, 640);
            assert_eq!(parsed.frames_f32.len(), 2 * 640 * 4);
        }
        assert!(!path_clone.exists());
    }

    #[test]
    fn expand_audio_tokens_replaces_soft_placeholder() {
        let ids = [10, GEMMA4_AUDIO_SOFT_TOKEN_ID, 20];
        let exp = expand_audio_tokens(&ids, &[3]).unwrap();
        assert_eq!(exp, vec![10, 256_000, 258_881, 258_881, 258_881, 258_883, 20]);
    }

    #[test]
    fn rejects_empty_and_corrupt_audio_payloads() {
        assert!(preprocess_gemma4_audio(b"").is_err());
        assert!(preprocess_gemma4_audio(b"not valid audio bytes at all").is_err());
    }

    #[test]
    fn universal_audio_decodes_mp3_ogg_opus_m4a_flac_webm_and_cleans_shm() {
        let Some(ffmpeg) = find_ffmpeg_bin() else {
            // Skip cleanly on hosts without ffmpeg installed
            return;
        };
        // Generate 0.25s 440 Hz sine wave @ 16 kHz PCM16 WAV (4000 samples)
        let n = 4000usize;
        let samples: Vec<i16> = (0..n)
            .map(|i| {
                let t = (i as f64) / 16_000.0;
                (16_000.0 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()).round() as i16
            })
            .collect();
        let src_wav = make_pcm16_wav(16_000, 1, &samples);

        // Native WAV baseline
        let wav_proc = preprocess_gemma4_audio(&src_wav).unwrap();
        assert_eq!(wav_proc.n_samples, 4000);
        assert_eq!(wav_proc.n_tokens, 7);

        let pid = std::process::id();
        let tmp_wav = Path::new(SHM_DIR).join(format!("zako_test_src_{pid}.wav"));
        fs::write(&tmp_wav, &src_wav).unwrap();

        let formats: &[(&str, &[&str])] = &[
            ("mp3", &["-c:a", "libmp3lame", "-b:a", "64k"]),
            ("ogg", &["-c:a", "libvorbis", "-q:a", "3"]),
            ("opus", &["-c:a", "libopus", "-b:a", "32k", "-f", "ogg"]),
            ("m4a", &["-c:a", "aac", "-b:a", "64k"]),
            ("flac", &["-c:a", "flac"]),
            ("webm", &["-c:a", "libopus", "-b:a", "32k", "-f", "webm"]),
        ];

        for (ext, args) in formats {
            let out_path = Path::new(SHM_DIR).join(format!("zako_test_enc_{pid}.{ext}"));
            let status = Command::new(&ffmpeg)
                .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i"])
                .arg(&tmp_wav)
                .args(*args)
                .arg(&out_path)
                .env("TMPDIR", SHM_DIR)
                .status()
                .unwrap();
            assert!(status.success(), "ffmpeg failed encoding .{ext}");
            let encoded = fs::read(&out_path).unwrap();
            let _ = fs::remove_file(&out_path);
            assert!(!encoded.is_empty(), "empty encoded .{ext}");

            let proc_aud = preprocess_gemma4_audio(&encoded)
                .unwrap_or_else(|e| panic!("failed decoding .{ext}: {e}"));
            assert_eq!(proc_aud.sample_rate, 16_000, ".{ext} sample_rate");
            assert_eq!(proc_aud.frame_dim, 640, ".{ext} frame_dim");
            assert!(
                (3200..=5200).contains(&proc_aud.n_samples),
                ".{ext} unexpected sample count {}",
                proc_aud.n_samples
            );
            assert_eq!(
                proc_aud.frames_f32.len(),
                (proc_aud.n_tokens as usize) * 640 * 4,
                ".{ext} frame buffer length"
            );

            // Verify non-silent decoded signal
            let sum_sq: f64 = proc_aud
                .frames_f32
                .chunks_exact(4)
                .take(proc_aud.n_samples as usize)
                .map(|b| {
                    let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64;
                    v * v
                })
                .sum();
            let rms = (sum_sq / (proc_aud.n_samples as f64)).sqrt();
            assert!(rms > 0.05, ".{ext} decoded audio appears silent (rms={rms})");
        }

        let _ = fs::remove_file(&tmp_wav);

        // Verify zero leaked zako_ff_<pid>_* temp files in /dev/shm
        let prefix = format!("zako_ff_{pid}_");
        if let Ok(entries) = fs::read_dir(SHM_DIR) {
            for entry in entries.flatten() {
                if let Some(name) = entry.file_name().to_str() {
                    assert!(
                        !name.starts_with(&prefix),
                        "leaked ffmpeg temp file in /dev/shm: {name}"
                    );
                }
            }
        }
    }

    #[test]
    fn inspect_g4vis_supports_audio_reads_zkg4vis1_ucfg_header() {
        let path = std::env::temp_dir().join(format!("zako_g4vis_test_{}.g4vis", std::process::id()));
        let mut buf = vec![0u8; 32 + 2 * 184 + 64];
        buf[0..8].copy_from_slice(b"ZKG4VIS1");
        buf[8..12].copy_from_slice(&1u32.to_le_bytes());
        buf[12..16].copy_from_slice(&2u32.to_le_bytes());
        let meta_off = 32 + 2 * 184;
        buf[meta_off..meta_off + 4].copy_from_slice(b"UCFG");
        buf[meta_off + 32..meta_off + 36].copy_from_slice(&1u32.to_le_bytes());
        fs::write(&path, &buf).unwrap();
        assert!(inspect_g4vis_supports_audio(&path));

        // Audio flag = 0 -> false
        buf[meta_off + 32..meta_off + 36].copy_from_slice(&0u32.to_le_bytes());
        fs::write(&path, &buf).unwrap();
        assert!(!inspect_g4vis_supports_audio(&path));

        // VCFG (SigLIP vision-only) -> false
        buf[meta_off..meta_off + 4].copy_from_slice(b"VCFG");
        buf[meta_off + 32..meta_off + 36].copy_from_slice(&1u32.to_le_bytes());
        fs::write(&path, &buf).unwrap();
        assert!(!inspect_g4vis_supports_audio(&path));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn run_ffmpeg_child_kills_on_timeout_and_stdout_overflow() {
        let mut sleep_cmd = Command::new("/bin/sh");
        sleep_cmd.args(["-c", "exec sleep 5"]);
        let started = std::time::Instant::now();
        let err = run_ffmpeg_child(
            sleep_cmd,
            None,
            Duration::from_millis(80),
            MAX_FFMPEG_STDOUT_BYTES,
            "test-timeout",
        )
        .unwrap_err();
        assert!(err.contains("timed out"), "unexpected error: {err}");
        assert!(started.elapsed() < Duration::from_secs(2));

        let mut flood_cmd = Command::new("/bin/sh");
        flood_cmd.args(["-c", "dd if=/dev/zero bs=4096 count=16 2>/dev/null"]);
        let err2 = run_ffmpeg_child(
            flood_cmd,
            None,
            Duration::from_secs(5),
            4096,
            "test-cap",
        )
        .unwrap_err();
        assert!(err2.contains("exceeded"), "unexpected error: {err2}");
    }

    #[test]
    fn sinc_resampler_attenuates_above_nyquist_aliasing() {
        // 9.5 kHz sine at 22050 Hz is above 16 kHz Nyquist (8 kHz) and must be suppressed.
        let src_sr = 22_050u32;
        let dst_sr = 16_000u32;
        let n = 2205usize;
        let samples: Vec<f32> = (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * 9500.0 * (i as f32) / (src_sr as f32)).sin())
            .collect();
        let out = resample_mono_sinc(&samples, src_sr, dst_sr);
        assert_eq!(out.len(), ((n as f64) * (dst_sr as f64) / (src_sr as f64)).round() as usize);
        // Trim filter edge transients and measure passband leakage RMS
        let inner = &out[64..out.len() - 64];
        let rms = (inner.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()
            / (inner.len() as f64))
            .sqrt();
        assert!(rms < 0.002, "expected >54 dB stopband attenuation, got rms={rms}");
    }

    #[test]
    fn sinc_resampler_preserves_inband_signal_and_dc() {
        let src_sr = 22_050u32;
        let dst_sr = 16_000u32;
        let n = 2205usize;
        let dc_in = vec![0.42f32; n];
        let dc_out = resample_mono_sinc(&dc_in, src_sr, dst_sr);
        for &v in &dc_out[32..dc_out.len() - 32] {
            assert!((v - 0.42).abs() < 1e-4, "DC drift: {v}");
        }
        let sine_in: Vec<f32> = (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * 1000.0 * (i as f32) / (src_sr as f32)).sin())
            .collect();
        let sine_out = resample_mono_sinc(&sine_in, src_sr, dst_sr);
        let inner = &sine_out[64..sine_out.len() - 64];
        let rms = (inner.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()
            / (inner.len() as f64))
            .sqrt();
        let expected_rms = std::f64::consts::FRAC_1_SQRT_2;
        assert!(
            (rms - expected_rms).abs() < 0.015,
            "in-band 1 kHz RMS mismatch: got {rms}, expected {expected_rms}"
        );
    }
}
