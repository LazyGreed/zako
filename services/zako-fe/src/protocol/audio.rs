use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const MAX_AUDIO_BYTES: usize = 25 * 1024 * 1024; // 25 MiB

#[derive(Debug, Error, PartialEq, Eq)]
pub enum AudioError {
    #[error("invalid multipart/form-data: {0}")]
    InvalidMultipart(String),
    #[error("missing audio file field: {0}")]
    MissingFile(String),
    #[error("invalid WAV audio: {0}")]
    InvalidWav(String),
    #[error("audio payload exceeds 25 MiB limit")]
    PayloadTooLarge,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WavMetadata {
    pub channels: u16,
    pub sample_width: u16,
    pub sample_rate: u32,
    pub n_frames: u32,
    pub duration_sec: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultipartFile {
    pub filename: String,
    pub content_type: String,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MultipartFormData {
    pub fields: HashMap<String, String>,
    pub files: HashMap<String, MultipartFile>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AudioTranscriptionRequest {
    pub file: MultipartFile,
    pub model: String,
    pub language: Option<String>,
    pub prompt: Option<String>,
    pub response_format: String,
    pub temperature: Option<f64>,
    pub audio_format: String,
    pub wav_metadata: Option<WavMetadata>,
}

/// Validates a standard PCM WAV buffer without external dependencies (parity with `stt.py`).
pub fn validate_wav_bytes(data: &[u8]) -> Result<WavMetadata, AudioError> {
    if data.is_empty() {
        return Err(AudioError::InvalidWav("Audio payload is empty".into()));
    }
    if data.len() > MAX_AUDIO_BYTES {
        return Err(AudioError::PayloadTooLarge);
    }
    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err(AudioError::InvalidWav(
            "Invalid WAV header (expected RIFF/WAVE)".into(),
        ));
    }

    let mut pos = 12usize;
    let mut fmt_info: Option<(u16, u16, u32, u16)> = None; // (audio_fmt, channels, sample_rate, bits_per_sample)
    let mut data_size: Option<u32> = None;

    while pos + 8 <= data.len() {
        let chunk_id = &data[pos..pos + 4];
        let chunk_len =
            u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
                as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start.saturating_add(chunk_len);
        if payload_end > data.len() {
            return Err(AudioError::InvalidWav("Truncated WAV chunk".into()));
        }
        if chunk_id == b"fmt " {
            if chunk_len < 16 {
                return Err(AudioError::InvalidWav("Malformed WAV fmt chunk".into()));
            }
            let audio_fmt = u16::from_le_bytes([data[payload_start], data[payload_start + 1]]);
            let channels = u16::from_le_bytes([data[payload_start + 2], data[payload_start + 3]]);
            let sample_rate = u32::from_le_bytes([
                data[payload_start + 4],
                data[payload_start + 5],
                data[payload_start + 6],
                data[payload_start + 7],
            ]);
            let bits_per_sample =
                u16::from_le_bytes([data[payload_start + 14], data[payload_start + 15]]);
            fmt_info = Some((audio_fmt, channels, sample_rate, bits_per_sample));
        } else if chunk_id == b"data" {
            data_size = Some(chunk_len as u32);
        }
        // Chunks are word-aligned (padded to even byte boundary).
        pos = payload_end + (chunk_len % 2);
    }

    let Some((audio_fmt, channels, sample_rate, bits_per_sample)) = fmt_info else {
        return Err(AudioError::InvalidWav("Missing WAV fmt chunk".into()));
    };
    if audio_fmt != 1 {
        return Err(AudioError::InvalidWav(format!(
            "Unsupported WAV format tag: {audio_fmt} (expected PCM = 1)"
        )));
    }
    let Some(data_bytes) = data_size else {
        return Err(AudioError::InvalidWav("Missing WAV data chunk".into()));
    };
    if channels != 1 && channels != 2 {
        return Err(AudioError::InvalidWav(format!(
            "Unsupported WAV channel count: {channels} (expected 1 or 2)"
        )));
    }
    if bits_per_sample == 0 || bits_per_sample % 8 != 0 {
        return Err(AudioError::InvalidWav(format!(
            "Unsupported WAV bit depth: {bits_per_sample}"
        )));
    }
    let sample_width = bits_per_sample / 8;
    if !(1..=4).contains(&sample_width) {
        return Err(AudioError::InvalidWav(format!(
            "Unsupported WAV sample width: {sample_width} bytes"
        )));
    }
    if !(8_000..=96_000).contains(&sample_rate) {
        return Err(AudioError::InvalidWav(format!(
            "Unsupported WAV sample rate: {sample_rate} Hz (expected 8000-96000)"
        )));
    }
    let frame_size = u32::from(channels) * u32::from(sample_width);
    let n_frames = data_bytes / frame_size;
    if n_frames == 0 {
        return Err(AudioError::InvalidWav(
            "WAV audio contains zero frames".into(),
        ));
    }

    let duration_sec = ((f64::from(n_frames) / f64::from(sample_rate)) * 1000.0).round() / 1000.0;
    Ok(WavMetadata {
        channels,
        sample_width,
        sample_rate,
        n_frames,
        duration_sec,
    })
}

pub fn audio_format_from_filename_or_ct(filename: &str, content_type: &str) -> String {
    if let Some((_, ext)) = filename.rsplit_once('.') {
        let cleaned = ext.trim().to_ascii_lowercase();
        if !cleaned.is_empty() {
            return cleaned;
        }
    }
    let ct = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if let Some(sub) = ct.strip_prefix("audio/") {
        return match sub {
            "mpeg" => "mp3".to_string(),
            "x-wav" => "wav".to_string(),
            "" => "wav".to_string(),
            other => other.to_string(),
        };
    }
    "wav".to_string()
}

fn extract_boundary(content_type: &str) -> Result<String, AudioError> {
    let lower = content_type.to_ascii_lowercase();
    if !lower.contains("multipart/form-data") {
        return Err(AudioError::InvalidMultipart(
            "Expected Content-Type: multipart/form-data with boundary".into(),
        ));
    }
    for param in content_type.split(';').skip(1) {
        let trimmed = param.trim();
        if let Some((k, v)) = trimmed.split_once('=') {
            if k.trim().eq_ignore_ascii_case("boundary") {
                let val = v.trim().trim_matches('"').trim_matches('\'');
                if !val.is_empty() {
                    return Ok(val.to_string());
                }
            }
        }
    }
    Err(AudioError::InvalidMultipart(
        "Missing multipart boundary parameter".into(),
    ))
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn parse_disposition_params(header_val: &str) -> (Option<String>, Option<String>) {
    let mut name = None;
    let mut filename = None;
    for part in header_val.split(';').skip(1) {
        let trimmed = part.trim();
        if let Some((k, v)) = trimmed.split_once('=') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().trim_matches('"').to_string();
            if key == "name" {
                name = Some(val);
            } else if key == "filename" {
                filename = Some(val);
            }
        }
    }
    (name, filename)
}

/// Parses an HTTP `multipart/form-data` payload into text fields and binary files.
pub fn parse_multipart_form_data(
    content_type: &str,
    body: &[u8],
) -> Result<MultipartFormData, AudioError> {
    let boundary = extract_boundary(content_type)?;
    let delim = format!("--{boundary}");
    let delim_bytes = delim.as_bytes();

    let Some(first_idx) = find_subslice(body, delim_bytes) else {
        return Err(AudioError::InvalidMultipart(
            "Multipart boundary not found in body".into(),
        ));
    };

    let mut form = MultipartFormData::default();
    let mut cursor = first_idx + delim_bytes.len();

    loop {
        if cursor >= body.len() {
            break;
        }
        // Closing boundary "--"
        if body[cursor..].starts_with(b"--") {
            break;
        }
        // Strip leading CRLF or LF after boundary
        if body[cursor..].starts_with(b"\r\n") {
            cursor += 2;
        } else if body[cursor..].starts_with(b"\n") {
            cursor += 1;
        } else {
            return Err(AudioError::InvalidMultipart(
                "Malformed multipart boundary delimiter".into(),
            ));
        }

        let Some(next_rel) = find_subslice(&body[cursor..], delim_bytes) else {
            return Err(AudioError::InvalidMultipart(
                "Unterminated multipart section".into(),
            ));
        };
        let mut part_bytes = &body[cursor..cursor + next_rel];
        // Strip trailing CRLF or LF before next boundary
        if part_bytes.ends_with(b"\r\n") {
            part_bytes = &part_bytes[..part_bytes.len() - 2];
        } else if part_bytes.ends_with(b"\n") {
            part_bytes = &part_bytes[..part_bytes.len() - 1];
        }
        cursor += next_rel + delim_bytes.len();

        // Split headers and payload
        let (header_bytes, payload) = if let Some(idx) = find_subslice(part_bytes, b"\r\n\r\n") {
            (&part_bytes[..idx], &part_bytes[idx + 4..])
        } else if let Some(idx) = find_subslice(part_bytes, b"\n\n") {
            (&part_bytes[..idx], &part_bytes[idx + 2..])
        } else {
            continue;
        };

        let header_str = String::from_utf8_lossy(header_bytes);
        let mut disp_name: Option<String> = None;
        let mut filename: Option<String> = None;
        let mut part_ct = "application/octet-stream".to_string();

        for line in header_str.lines() {
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim();
                if key == "content-disposition" {
                    let (n, f) = parse_disposition_params(val);
                    disp_name = n;
                    filename = f;
                } else if key == "content-type" && !val.is_empty() {
                    part_ct = val.to_string();
                }
            }
        }

        let Some(field_name) = disp_name.filter(|s| !s.is_empty()) else {
            continue;
        };

        if let Some(fname) = filename {
            form.files.insert(
                field_name,
                MultipartFile {
                    filename: fname,
                    content_type: part_ct,
                    data: payload.to_vec(),
                },
            );
        } else {
            form.fields
                .insert(field_name, String::from_utf8_lossy(payload).to_string());
        }
    }

    Ok(form)
}

/// Parses an OpenAI `/v1/audio/transcriptions` multipart request and validates WAV uploads.
pub fn parse_transcription_request(
    content_type: &str,
    body: &[u8],
) -> Result<AudioTranscriptionRequest, AudioError> {
    let mut form = parse_multipart_form_data(content_type, body)?;
    let Some(file) = form.files.remove("file") else {
        return Err(AudioError::MissingFile("file".into()));
    };
    if file.data.is_empty() {
        return Err(AudioError::InvalidWav("Audio payload is empty".into()));
    }
    if file.data.len() > MAX_AUDIO_BYTES {
        return Err(AudioError::PayloadTooLarge);
    }

    let audio_format = audio_format_from_filename_or_ct(&file.filename, &file.content_type);
    let wav_metadata = if audio_format == "wav" {
        Some(validate_wav_bytes(&file.data)?)
    } else {
        None
    };

    let model = form
        .fields
        .remove("model")
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "whisper-1".to_string());
    let language = form
        .fields
        .remove("language")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let prompt = form
        .fields
        .remove("prompt")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let response_format = form
        .fields
        .remove("response_format")
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "json".to_string());
    let temperature = form
        .fields
        .remove("temperature")
        .and_then(|s| s.trim().parse::<f64>().ok());

    Ok(AudioTranscriptionRequest {
        file,
        model,
        language,
        prompt,
        response_format,
        temperature,
        audio_format,
        wav_metadata,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pcm_wav(sample_rate: u32, channels: u16, bits: u16, n_frames: u32) -> Vec<u8> {
        let bytes_per_sample = bits / 8;
        let data_len = n_frames * u32::from(channels) * u32::from(bytes_per_sample);
        let riff_len = 36 + data_len;
        let byte_rate = sample_rate * u32::from(channels) * u32::from(bytes_per_sample);
        let block_align = channels * bytes_per_sample;

        let mut buf = Vec::with_capacity((44 + data_len) as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&riff_len.to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&channels.to_le_bytes());
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        buf.extend_from_slice(&byte_rate.to_le_bytes());
        buf.extend_from_slice(&block_align.to_le_bytes());
        buf.extend_from_slice(&bits.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_len.to_le_bytes());
        buf.resize((44 + data_len) as usize, 0);
        buf
    }

    #[test]
    fn validates_pcm_wav_and_rejects_bad_headers() {
        let wav = make_pcm_wav(16_000, 1, 16, 8_000);
        let meta = validate_wav_bytes(&wav).unwrap();
        assert_eq!(meta.channels, 1);
        assert_eq!(meta.sample_width, 2);
        assert_eq!(meta.sample_rate, 16_000);
        assert_eq!(meta.n_frames, 8_000);
        assert!((meta.duration_sec - 0.5).abs() < 1e-6);

        assert!(matches!(
            validate_wav_bytes(b"NOT_A_WAV_FILE"),
            Err(AudioError::InvalidWav(_))
        ));
    }

    #[test]
    fn parses_multipart_audio_transcription_request() {
        let wav = make_pcm_wav(16_000, 1, 16, 16_000);
        let boundary = "----ZakoBoundary7MA4YWxkTrZu0gW";
        let ct = format!("multipart/form-data; boundary={boundary}");

        let mut body = Vec::new();
        body.extend_from_slice(
            format!(
                "--{boundary}\r\n\
                 Content-Disposition: form-data; name=\"model\"\r\n\r\n\
                 whisper-large-v3\r\n\
                 --{boundary}\r\n\
                 Content-Disposition: form-data; name=\"language\"\r\n\r\n\
                 en\r\n\
                 --{boundary}\r\n\
                 Content-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n\
                 Content-Type: audio/wav\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(&wav);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

        let parsed = parse_transcription_request(&ct, &body).unwrap();
        assert_eq!(parsed.model, "whisper-large-v3");
        assert_eq!(parsed.language.as_deref(), Some("en"));
        assert_eq!(parsed.audio_format, "wav");
        assert_eq!(parsed.file.filename, "clip.wav");
        assert_eq!(parsed.file.data.len(), wav.len());
        assert_eq!(parsed.wav_metadata.unwrap().n_frames, 16_000);
    }
}
