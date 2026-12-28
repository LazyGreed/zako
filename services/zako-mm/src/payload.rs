//! OpenAI multimodal content block parser, base64/data-URL decoder, and SSRF guard.

use base64::engine::general_purpose::{
    STANDARD as BASE64_STANDARD, STANDARD_NO_PAD as BASE64_STANDARD_NO_PAD,
    URL_SAFE as BASE64_URL_SAFE,
};
use base64::Engine;
use serde_json::{Map, Value};

use crate::audio::AUDIO_PLACEHOLDER_STR;
use crate::error::{MmError, Result};
use crate::stt::MAX_AUDIO_BYTES;
use crate::tokens::IMAGE_PLACEHOLDER_STR;

/// Maximum decoded image byte size (20 MiB).
pub const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;
/// Maximum images permitted in a single chat request.
pub const MAX_IMAGES_PER_REQUEST: usize = 16;
/// Maximum decoded video byte size (100 MiB).
pub const MAX_VIDEO_BYTES: usize = 100 * 1024 * 1024;
/// Maximum videos permitted in a single chat request.
pub const MAX_VIDEOS_PER_REQUEST: usize = 4;
/// Placeholder string inserted for each video block before model-specific expansion.
pub const VIDEO_PLACEHOLDER_STR: &str = "<|video|>";

/// Decoded raw video bytes extracted from a chat message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoPayload {
    pub data: Vec<u8>,
    pub mime_type: String,
}

/// Decoded raw image bytes extracted from a chat message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImagePayload {
    pub data: Vec<u8>,
    pub mime_type: String,
    pub detail: String,
    pub source_url: Option<String>,
}

/// Decoded raw audio clip extracted from an `input_audio` block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioPayload {
    pub data: Vec<u8>,
    pub audio_format: String,
    pub mime_type: String,
}

/// Result of parsing OpenAI chat messages into normalized messages, images, and audio clips.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedMultimodal {
    pub messages: Vec<Value>,
    pub images: Vec<ImagePayload>,
    pub videos: Vec<VideoPayload>,
    pub audio_clips: Vec<AudioPayload>,
}

/// Return `true` only when `ZAKO_ALLOW_REMOTE_IMAGE_URLS` is explicitly enabled (`1/true/yes/on`).
pub fn allow_remote_image_urls() -> bool {
    match std::env::var("ZAKO_ALLOW_REMOTE_IMAGE_URLS") {
        Ok(val) => matches!(
            val.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => false,
    }
}

/// Fast O(N) scan returning `true` if any message contains an image or audio content block.
pub fn has_multimodal_blocks(messages: &[Value]) -> bool {
    for msg in messages {
        let Some(content) = msg.get("content").and_then(Value::as_array) else {
            continue;
        };
        for block in content {
            if let Some(btype) = block.get("type").and_then(Value::as_str) {
                if matches!(btype, "image_url" | "input_image" | "image" | "video_url" | "input_video" | "video" | "input_audio") {
                    return true;
                }
            }
        }
    }
    false
}

fn strip_ascii_whitespace(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if !b.is_ascii_whitespace() {
            out.push(b as char);
        }
    }
    out
}


fn decode_base64_payload(cleaned: &str) -> std::result::Result<Vec<u8>, base64::DecodeError> {
    let bytes = cleaned.as_bytes();
    BASE64_STANDARD
        .decode(bytes)
        .or_else(|e| {
            BASE64_STANDARD_NO_PAD
                .decode(bytes)
                .or_else(|_| BASE64_URL_SAFE.decode(bytes))
                .map_err(|_| e)
        })
}

/// Parse `data:image/<subtype>[;param]*;base64,<payload>` without regex overhead.
fn parse_image_data_url(raw_url: &str) -> Option<(String, &str)> {
    let rest = raw_url.strip_prefix("data:")?;
    let (meta, b64) = rest.split_once(',')?;
    if b64.is_empty() {
        return None;
    }
    let mut segments = meta.split(';');
    let mime = segments.next()?.trim();
    let subtype = mime.strip_prefix("image/")?;
    if subtype.is_empty()
        || !subtype
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'+' | b'-'))
    {
        return None;
    }
    let mut saw_base64 = false;
    let mut last_was_base64 = false;
    for seg in segments {
        if seg.eq_ignore_ascii_case("base64") {
            saw_base64 = true;
            last_was_base64 = true;
        } else {
            if seg.is_empty()
                || !seg
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'=' | b'.' | b'+' | b'-'))
            {
                return None;
            }
            last_was_base64 = false;
        }
    }
    if !saw_base64 || !last_was_base64 {
        return None;
    }
    Some((mime.to_ascii_lowercase(), b64))
}

/// Decode an `image_url.url` value (`data:image/...;base64,...` or guarded `http(s)://`).
pub fn decode_image_url(
    url: &str,
    detail: &str,
    allow_remote: bool,
    remote_fetcher: Option<&dyn Fn(&str) -> Result<(Vec<u8>, String)>>,
) -> Result<ImagePayload> {
    let raw_url = url.trim();
    if raw_url.is_empty() {
        return Err(MmError::invalid_image_url(
            "`image_url.url` must be a non-empty string",
        ));
    }

    if let Some((mime, b64_raw)) = parse_image_data_url(raw_url) {
        let max_b64_len = ((MAX_IMAGE_BYTES + 2) / 3) * 4 + 4;
        // Fast O(N) non-whitespace byte count before allocating or decoding.
        let non_ws_len = b64_raw.bytes().filter(|b| !b.is_ascii_whitespace()).count();
        if non_ws_len > max_b64_len {
            return Err(MmError::image_too_large(format!(
                "Image payload exceeds {} MiB limit",
                MAX_IMAGE_BYTES / (1024 * 1024)
            )));
        }
        let cleaned = strip_ascii_whitespace(b64_raw);
        let data = decode_base64_payload(&cleaned)
            .map_err(|e| MmError::invalid_image_data(format!("Invalid base64 image payload: {e}")))?;
        if data.is_empty() {
            return Err(MmError::invalid_image_data("Image payload is empty"));
        }
        if data.len() > MAX_IMAGE_BYTES {
            return Err(MmError::image_too_large(format!(
                "Image payload exceeds {} MiB limit",
                MAX_IMAGE_BYTES / (1024 * 1024)
            )));
        }
        return Ok(ImagePayload {
            data,
            mime_type: mime,
            detail: detail.to_string(),
            source_url: None,
        });
    }

    let lower = raw_url.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        if !allow_remote {
            return Err(MmError::remote_image_url_disabled());
        }
        let fetcher = remote_fetcher.ok_or_else(|| {
            MmError::remote_image_fetch_failed("Remote image fetcher is not configured")
        })?;
        let (data, raw_ct) = fetcher(raw_url)?;
        if data.is_empty() {
            return Err(MmError::invalid_image_data(
                "Remote image URL returned empty body",
            ));
        }
        if data.len() > MAX_IMAGE_BYTES {
            return Err(MmError::image_too_large(format!(
                "Remote image exceeds {} MiB limit",
                MAX_IMAGE_BYTES / (1024 * 1024)
            )));
        }
        let ct_clean = raw_ct
            .split(';')
            .next()
            .unwrap_or("image/png")
            .trim()
            .to_ascii_lowercase();
        let mime_type = if ct_clean.starts_with("image/") {
            ct_clean
        } else {
            "image/png".to_string()
        };
        return Ok(ImagePayload {
            data,
            mime_type,
            detail: detail.to_string(),
            source_url: Some(raw_url.to_string()),
        });
    }

    Err(MmError::invalid_image_url(
        "Unsupported `image_url.url` scheme; expected `data:image/...;base64,...`",
    ))
}

/// Decode an OpenAI `input_audio` JSON object (`{ "data": "<b64>", "format": "wav" }`).
pub fn decode_input_audio(audio_obj: &Value) -> Result<AudioPayload> {
    let Some(obj) = audio_obj.as_object() else {
        return Err(MmError::invalid_audio(
            "`input_audio` must be an object with `data` and `format`",
        ));
    };
    let raw_b64 = obj
        .get("data")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            MmError::invalid_audio("`input_audio.data` must be a non-empty base64 string")
        })?;

    let mut fmt = obj
        .get("format")
        .and_then(Value::as_str)
        .unwrap_or("wav")
        .split(';')
        .next()
        .unwrap_or("wav")
        .trim()
        .trim_start_matches('.')
        .to_ascii_lowercase();
    if let Some(sub) = fmt.strip_prefix("audio/").or_else(|| fmt.strip_prefix("video/")) {
        fmt = sub.to_string();
    } else if let Some(sub) = fmt.strip_prefix("application/") {
        fmt = sub.to_string();
    }
    if let Some(sub) = fmt.strip_prefix("x-") {
        fmt = sub.to_string();
    }
    if fmt == "mpeg" {
        fmt = "mp3".to_string();
    } else if fmt == "octet-stream" || fmt.is_empty() {
        fmt = "audio".to_string();
    }

    let cleaned = strip_ascii_whitespace(raw_b64);
    let max_encoded_len = MAX_AUDIO_BYTES * 4 / 3 + 4;
    if cleaned.len() > max_encoded_len {
        return Err(MmError::invalid_audio(format!(
            "`input_audio.data` exceeds {} MiB limit",
            MAX_AUDIO_BYTES / (1024 * 1024)
        )));
    }
    let data = decode_base64_payload(&cleaned)
        .map_err(|e| MmError::invalid_audio(format!("Invalid base64 audio payload: {e}")))?;
    if data.is_empty() {
        return Err(MmError::invalid_audio(
            "`input_audio.data` decoded to empty bytes",
        ));
    }
    if data.len() > MAX_AUDIO_BYTES {
        return Err(MmError::invalid_audio(format!(
            "`input_audio.data` exceeds {} MiB limit",
            MAX_AUDIO_BYTES / (1024 * 1024)
        )));
    }
    let mime_type = format!("audio/{fmt}");
    Ok(AudioPayload {
        data,
        audio_format: fmt,
        mime_type,
    })
}

/// Parse OpenAI `messages[].content` list blocks into normalized messages, images, and audio.
///
/// - Text-only messages (`content` is string or null) are cloned untouched.
/// - Image blocks are replaced with `<|image|>` placeholders in order.
/// - Audio blocks are optionally transcribed via `transcribe_fn` and spliced as
///   `[Audio transcript]: <text>`.

/// Decode a `video_url` (`data:video/...;base64,...` or remote URL if allowed) into raw video bytes.
pub fn decode_video_url(
    url: &str,
    allow_remote_urls: bool,
    remote_fetcher: Option<&dyn Fn(&str) -> Result<(Vec<u8>, String)>>,
) -> Result<VideoPayload> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err(MmError::invalid_image_data("Empty video_url"));
    }
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((header, b64_part)) = rest.split_once(',') else {
            return Err(MmError::invalid_image_data("Malformed video data URL"));
        };
        let mime = header
            .split(';')
            .next()
            .unwrap_or("video/mp4")
            .trim()
            .to_ascii_lowercase();
        let cleaned = strip_ascii_whitespace(b64_part);
        let data = decode_base64_payload(&cleaned)
            .map_err(|e| MmError::invalid_image_data(format!("Invalid video base64: {e}")))?;
        if data.is_empty() {
            return Err(MmError::invalid_image_data("Empty video payload"));
        }
        if data.len() > MAX_VIDEO_BYTES {
            return Err(MmError::invalid_image_data(format!(
                "Video exceeds maximum size ({} bytes > {} bytes)",
                data.len(),
                MAX_VIDEO_BYTES
            )));
        }
        return Ok(VideoPayload { data, mime_type: mime });
    }
    if !allow_remote_urls {
        return Err(MmError::remote_image_url_disabled());
    }
    let Some(fetcher) = remote_fetcher else {
        return Err(MmError::remote_image_url_disabled());
    };
    let (data, mime) = fetcher(trimmed)?;
    if data.len() > MAX_VIDEO_BYTES {
        return Err(MmError::invalid_image_data(format!(
            "Remote video exceeds maximum size ({} bytes > {} bytes)",
            data.len(),
            MAX_VIDEO_BYTES
        )));
    }
    Ok(VideoPayload { data, mime_type: mime })
}

pub fn extract_multimodal_from_messages(
    messages: &[Value],
    allow_remote_urls: Option<bool>,
    transcribe_fn: Option<&dyn Fn(&AudioPayload) -> Result<String>>,
    remote_fetcher: Option<&dyn Fn(&str) -> Result<(Vec<u8>, String)>>,
) -> Result<ExtractedMultimodal> {
    extract_multimodal_from_messages_with_native_audio(
        messages,
        allow_remote_urls,
        false,
        transcribe_fn,
        remote_fetcher,
    )
}

pub fn extract_multimodal_from_messages_with_native_audio(
    messages: &[Value],
    allow_remote_urls: Option<bool>,
    native_audio: bool,
    transcribe_fn: Option<&dyn Fn(&AudioPayload) -> Result<String>>,
    remote_fetcher: Option<&dyn Fn(&str) -> Result<(Vec<u8>, String)>>,
) -> Result<ExtractedMultimodal> {
    let allow_remote = allow_remote_urls.unwrap_or_else(allow_remote_image_urls);
    let mut out_messages = Vec::with_capacity(messages.len());
    let mut images = Vec::new();
    let mut videos = Vec::new();
    let mut audio_clips = Vec::new();

    for raw_msg in messages {
        let Some(msg_obj) = raw_msg.as_object() else {
            continue;
        };
        let Some(content_arr) = msg_obj.get("content").and_then(Value::as_array) else {
            out_messages.push(raw_msg.clone());
            continue;
        };

        let mut msg_copy: Map<String, Value> = msg_obj.clone();
        let mut parts: Vec<String> = Vec::with_capacity(content_arr.len());

        for block in content_arr {
            if let Some(s) = block.as_str() {
                parts.push(s.to_string());
                continue;
            }
            let Some(block_obj) = block.as_object() else {
                continue;
            };
            let btype = block_obj.get("type").and_then(Value::as_str);

            if matches!(btype, Some("text" | "input_text" | "output_text"))
                || (btype.is_none() && block_obj.contains_key("text"))
            {
                if let Some(text) = block_obj.get("text").and_then(Value::as_str) {
                    parts.push(text.to_string());
                }
            } else if matches!(btype, Some("image_url" | "input_image" | "image")) {
                let block_detail = block_obj.get("detail").and_then(Value::as_str);
                let (url, detail) = match block_obj.get("image_url") {
                    Some(Value::Object(img_obj)) => {
                        let u = img_obj
                            .get("url")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let d = img_obj
                            .get("detail")
                            .and_then(Value::as_str)
                            .or(block_detail)
                            .unwrap_or("auto");
                        (u, d)
                    }
                    Some(Value::String(s)) => (s.as_str(), block_detail.unwrap_or("auto")),
                    _ => (
                        block_obj.get("url").and_then(Value::as_str).unwrap_or(""),
                        block_detail.unwrap_or("auto"),
                    ),
                };
                if images.len() >= MAX_IMAGES_PER_REQUEST {
                    return Err(MmError::too_many_images(MAX_IMAGES_PER_REQUEST));
                }
                let payload = decode_image_url(url, detail, allow_remote, remote_fetcher)?;
                images.push(payload);
                parts.push(IMAGE_PLACEHOLDER_STR.to_string());
            } else if matches!(btype, Some("video_url" | "input_video" | "video")) {
                let url = match block_obj.get("video_url") {
                    Some(Value::Object(vid_obj)) => vid_obj
                        .get("url")
                        .and_then(Value::as_str)
                        .unwrap_or(""),
                    Some(Value::String(s)) => s.as_str(),
                    _ => block_obj.get("url").and_then(Value::as_str).unwrap_or(""),
                };
                if videos.len() >= MAX_VIDEOS_PER_REQUEST {
                    return Err(MmError::invalid_image_data(format!(
                        "Too many videos in request (max {MAX_VIDEOS_PER_REQUEST})"
                    )));
                }
                let payload = decode_video_url(url, allow_remote, remote_fetcher)?;
                videos.push(payload);
                parts.push(VIDEO_PLACEHOLDER_STR.to_string());
            } else if btype == Some("input_audio") {
                let audio_val = match block_obj.get("input_audio") {
                    Some(v) if v.is_object() => v,
                    _ => block,
                };
                let clip = decode_input_audio(audio_val)?;
                if native_audio {
                    audio_clips.push(clip);
                    parts.push(AUDIO_PLACEHOLDER_STR.to_string());
                } else {
                    let transcript = if let Some(tfn) = transcribe_fn {
                        tfn(&clip)?.trim().to_string()
                    } else {
                        String::new()
                    };
                    audio_clips.push(clip);
                    parts.push(format!("[Audio transcript]: {transcript}"));
                }
            }
        }

        let joined = parts
            .into_iter()
            .filter(|p| !p.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        msg_copy.insert("content".to_string(), Value::String(joined));
        out_messages.push(Value::Object(msg_copy));
    }

    Ok(ExtractedMultimodal {
        messages: out_messages,
        images,
        videos,
        audio_clips,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn ssrf_rejects_http_and_https_by_default() {
        let msgs = vec![json!({
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "http://169.254.169.254/latest"}}]
        })];
        let err = extract_multimodal_from_messages(&msgs, Some(false), None, None).unwrap_err();
        assert_eq!(err.http_status(), 400);
        assert_eq!(err.code(), "remote_image_url_disabled");

        let msgs_https = vec![json!({
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]
        })];
        let err2 =
            extract_multimodal_from_messages(&msgs_https, Some(false), None, None).unwrap_err();
        assert_eq!(err2.code(), "remote_image_url_disabled");
    }

    #[test]
    fn extracts_text_data_url_and_audio_blocks() {
        let png_b64 = BASE64_STANDARD.encode([0x89, b'P', b'N', b'G']);
        let wav_b64 = BASE64_STANDARD.encode(b"RIFFdata");
        let msgs = vec![
            json!({"role": "system", "content": "be concise"}),
            json!({
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{png_b64}"), "detail": "high"}},
                    {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "audio/wav"}}
                ]
            }),
        ];
        assert!(has_multimodal_blocks(&msgs));
        let transcribe = |_clip: &AudioPayload| Ok("hello world".to_string());
        let res =
            extract_multimodal_from_messages(&msgs, Some(false), Some(&transcribe), None).unwrap();
        assert_eq!(res.messages.len(), 2);
        assert_eq!(res.messages[0]["content"], "be concise");
        assert_eq!(
            res.messages[1]["content"],
            "describe\n<|image|>\n[Audio transcript]: hello world"
        );
        assert_eq!(res.images.len(), 1);
        assert_eq!(res.images[0].mime_type, "image/png");
        assert_eq!(res.images[0].detail, "high");
        assert_eq!(res.audio_clips.len(), 1);
        assert_eq!(res.audio_clips[0].audio_format, "wav");
    }

    #[test]
    fn rejects_unsupported_scheme_and_too_many_images() {
        let err = decode_image_url("file:///etc/passwd", "auto", true, None).unwrap_err();
        assert_eq!(err.code(), "invalid_image_url");

        let b64 = BASE64_STANDARD.encode([1u8, 2, 3]);
        let blocks: Vec<Value> = (0..=MAX_IMAGES_PER_REQUEST)
            .map(|_| json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{b64}")}}))
            .collect();
        let msgs = vec![json!({"role": "user", "content": blocks})];
        let err2 = extract_multimodal_from_messages(&msgs, Some(false), None, None).unwrap_err();
        assert_eq!(err2.code(), "too_many_images");
    }

    #[test]
    fn rejects_oversized_base64_audio_before_decode() {
        // Invalid base64 characters ('!') beyond the encoded size cap must fail on length
        // before attempting base64 decoding.
        let oversized = "!".repeat(MAX_AUDIO_BYTES * 4 / 3 + 5);
        let msgs = vec![json!({
            "role": "user",
            "content": [{"type": "input_audio", "input_audio": {"data": oversized, "format": "wav"}}]
        })];
        let err = extract_multimodal_from_messages(&msgs, Some(false), None, None).unwrap_err();
        assert_eq!(err.http_status(), 400);
        assert_eq!(err.code(), "invalid_audio");
        assert!(
            err.to_string().contains("exceeds"),
            "expected pre-decode size rejection, got: {err}"
        );
    }

    #[test]
    fn decode_image_url_accepts_urlsafe_and_unpadded_but_rejects_garbage() {
        // Bytes containing 0xfb, 0xff, 0xfe -> standard "+/+/", url-safe "-_-_"
        let raw = vec![0x89u8, 0x50, 0x4e, 0x47, 0xfb, 0xff, 0xfe, 0x00, 0x01];
        let url_safe = BASE64_URL_SAFE.encode(&raw);
        assert!(url_safe.contains('-') || url_safe.contains('_'));
        let url = format!("data:image/png;base64,{url_safe}");
        let p = decode_image_url(&url, "auto", false, None).expect("padded url-safe base64");
        assert_eq!(p.data, raw);

        let unpadded = BASE64_STANDARD_NO_PAD.encode(&raw[..7]);
        let url2 = format!("data:image/png;base64,{unpadded}");
        let p2 = decode_image_url(&url2, "auto", false, None).expect("unpadded standard base64");
        assert_eq!(p2.data, &raw[..7]);

        let bad = decode_image_url("data:image/png;base64,not_base64", "auto", false, None);
        assert!(bad.is_err(), "unpadded garbage with underscore must still fail");
    }
}
