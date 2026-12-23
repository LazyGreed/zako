use bytes::{BufMut, BytesMut};

use crate::frame::{
    FLAG_LOGPROBS, MAX_TOP_LOGPROBS,
    AddHeader, Opcode, ZkipError, ZkipHeader, ADD_HEADER_LEN, DONE_PAYLOAD_LEN, DONE_PAYLOAD_LEN_EXT,
    KV_DELTA_HEADER_LEN, READY_PAYLOAD_LEN, ZKIP_HEADER_LEN, ZKIP_MAX_PAYLOAD,
};

#[derive(Debug, Clone, PartialEq)]
pub struct AddRequest {
    pub max_new: u32,
    pub temperature: f32,
    pub think_temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: u32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
    pub think_budget: u32,
    pub grammar_mode: u8,
    pub mode_id: u8,
    pub stop_ids: Vec<u32>,
    pub prompt_ids: Vec<u32>,
    pub vis_shm: String,
    pub schema_keys: String,
    pub top_logprobs: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadyInfo {
    pub max_slots: u32,
    pub max_ctx: u32,
    pub caps_flags: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DoneStats {
    pub completion_tokens: u32,
    pub cached_tokens: u32,
    pub prefill_tps: f32,
    pub decode_tps: f32,
    pub avg_accept: f32,
    pub prefix_hit_ns: u64,
    pub vram_mib: f32,
    pub think_loop_cuts: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvDelta {
    pub clear: bool,
    pub inserted: Vec<u64>,
    pub evicted: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprob {
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ZkipMessage {
    // Worker -> Engine
    Add(AddRequest),
    Cancel,
    Ping(Vec<u8>),
    Quit,
    Park,
    Resume,
    Embed { model_mode: u8, dim: u32, texts: Vec<String> },
    // Engine -> Worker
    Ready(ReadyInfo),
    Tok(Vec<u32>),
    TokLogprobs { tokens: Vec<u32>, logprobs: Vec<TokenLogprob> },
    Done(DoneStats),
    Err { code: u16, message: String },
    Pong(Vec<u8>),
    KvDelta(KvDelta),
    Parked,
    Resumed,
    EmbedResp { vectors: Vec<Vec<f32>>, prompt_tokens: u32 },
}

impl ZkipMessage {
    #[inline]
    pub const fn opcode(&self) -> Opcode {
        match self {
            Self::Add(_) => Opcode::Add,
            Self::Cancel => Opcode::Cancel,
            Self::Ping(_) => Opcode::Ping,
            Self::Quit => Opcode::Quit,
            Self::Park => Opcode::Park,
            Self::Resume => Opcode::Resume,
            Self::Embed { .. } => Opcode::Embed,
            Self::Ready(_) => Opcode::Ready,
            Self::Tok(_) | Self::TokLogprobs { .. } => Opcode::Tok,
            Self::Done(_) => Opcode::Done,
            Self::Err { .. } => Opcode::Err,
            Self::Pong(_) => Opcode::Pong,
            Self::KvDelta(_) => Opcode::KvDelta,
            Self::Parked => Opcode::Parked,
            Self::Resumed => Opcode::Resumed,
            Self::EmbedResp { .. } => Opcode::EmbedResp,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ZkipFrame {
    pub req_id: u64,
    pub flags: u32,
    pub message: ZkipMessage,
}

impl ZkipFrame {
    #[inline]
    pub const fn new(req_id: u64, flags: u32, message: ZkipMessage) -> Self {
        Self {
            req_id,
            flags,
            message,
        }
    }
}

/// Zero-copy borrowed view over an encoded payload (avoids heap allocations on hot path).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ZkipPayloadRef<'a> {
    Add {
        header: AddHeader,
        stops_le: &'a [u8],
        prompt_le: &'a [u8],
        vis_shm: &'a str,
        schema_keys: &'a str,
    },
    Cancel,
    Ping(&'a [u8]),
    Quit,
    Park,
    Resume,
    Ready(ReadyInfo),
    Tok {
        count: u16,
        tokens_le: &'a [u8],
    },
    TokLogprobs {
        count: u16,
        tokens_le: &'a [u8],
        logprobs_le: &'a [u8],
    },
    Done(DoneStats),
    Err {
        code: u16,
        message: &'a str,
    },
    Pong(&'a [u8]),
    KvDelta {
        clear: bool,
        n_ins: u32,
        n_evict: u32,
        hashes_le: &'a [u8],
    },
    Parked,
    Resumed,
    Embed {
        model_mode: u8,
        dim: u32,
        count: u32,
        texts_raw: &'a [u8],
    },
    EmbedResp {
        dim: u32,
        count: u32,
        prompt_tokens: u32,
        vectors_le: &'a [u8],
    },
}

#[inline]
fn write_u32_slice_le(dst: &mut BytesMut, src: &[u32]) {
    dst.reserve(src.len() * 4);
    for &v in src {
        dst.put_u32_le(v);
    }
}

#[inline]
fn write_u64_slice_le(dst: &mut BytesMut, src: &[u64]) {
    dst.reserve(src.len() * 8);
    for &v in src {
        dst.put_u64_le(v);
    }
}

#[inline]
fn read_u32_vec_le(src: &[u8], count: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(count);
    for chunk in src.chunks_exact(4) {
        out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    out
}

#[inline]
fn read_u64_vec_le(src: &[u8], count: usize) -> Vec<u64> {
    let mut out = Vec::with_capacity(count);
    for chunk in src.chunks_exact(8) {
        out.push(u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]));
    }
    out
}

/// Encode only the message payload into `dst` (cleared before writing) and return the 24-byte header.
/// Designed for `writev` (`IoSlice` header + payload) without copying the payload twice.
pub fn encode_payload(
    req_id: u64,
    flags: u32,
    msg: &ZkipMessage,
    dst: &mut BytesMut,
) -> Result<ZkipHeader, ZkipError> {
    dst.clear();
    match msg {
        ZkipMessage::Add(req) => {
            let n_stops = u16::try_from(req.stop_ids.len()).map_err(|_| ZkipError::LengthOverflow)?;
            let n_prompt = u32::try_from(req.prompt_ids.len()).map_err(|_| ZkipError::LengthOverflow)?;
            let vis_shm_len = u16::try_from(req.vis_shm.len()).map_err(|_| ZkipError::LengthOverflow)?;
            let schema_keys_len =
                u16::try_from(req.schema_keys.len()).map_err(|_| ZkipError::LengthOverflow)?;

            let total_len = ADD_HEADER_LEN
                .checked_add(req.stop_ids.len().checked_mul(4).ok_or(ZkipError::LengthOverflow)?)
                .and_then(|n| n.checked_add(req.prompt_ids.len().checked_mul(4)?))
                .and_then(|n| n.checked_add(req.vis_shm.len()))
                .and_then(|n| n.checked_add(req.schema_keys.len()))
                .ok_or(ZkipError::LengthOverflow)?;

            if total_len > ZKIP_MAX_PAYLOAD as usize {
                return Err(ZkipError::PayloadTooLarge(
                    u32::try_from(total_len).unwrap_or(u32::MAX),
                ));
            }

            let hdr = AddHeader {
                max_new: req.max_new,
                temperature: req.temperature,
                think_temperature: req.think_temperature,
                top_p: req.top_p,
                min_p: req.min_p,
                top_k: req.top_k,
                presence_penalty: req.presence_penalty,
                frequency_penalty: req.frequency_penalty,
                repetition_penalty: req.repetition_penalty,
                top_logprobs: req.top_logprobs.min(MAX_TOP_LOGPROBS),
            _pad0: [0u8; 3],
                seed: req.seed,
                think_budget: req.think_budget,
                n_stops,
                grammar_mode: req.grammar_mode,
                mode_id: req.mode_id,
                n_prompt,
                vis_shm_len,
                schema_keys_len,
            };

            dst.reserve(total_len);
            dst.extend_from_slice(&hdr.to_bytes());
            write_u32_slice_le(dst, &req.stop_ids);
            write_u32_slice_le(dst, &req.prompt_ids);
            dst.extend_from_slice(req.vis_shm.as_bytes());
            dst.extend_from_slice(req.schema_keys.as_bytes());
        }
        ZkipMessage::Cancel | ZkipMessage::Quit | ZkipMessage::Park | ZkipMessage::Resume | ZkipMessage::Parked | ZkipMessage::Resumed => {}
        ZkipMessage::Embed { model_mode, dim, texts } => {
            let count = u32::try_from(texts.len()).map_err(|_| ZkipError::LengthOverflow)?;
            let mut body_len: usize = 9;
            for t in texts {
                body_len = body_len
                    .checked_add(4)
                    .and_then(|n| n.checked_add(t.len()))
                    .ok_or(ZkipError::LengthOverflow)?;
            }
            if body_len > ZKIP_MAX_PAYLOAD as usize {
                return Err(ZkipError::PayloadTooLarge(
                    u32::try_from(body_len).unwrap_or(u32::MAX),
                ));
            }
            dst.reserve(body_len);
            dst.put_u8(*model_mode);
            dst.put_u32_le(*dim);
            dst.put_u32_le(count);
            for t in texts {
                let tlen = u32::try_from(t.len()).map_err(|_| ZkipError::LengthOverflow)?;
                dst.put_u32_le(tlen);
                dst.extend_from_slice(t.as_bytes());
            }
        }
        ZkipMessage::EmbedResp { vectors, prompt_tokens } => {
            let count = u32::try_from(vectors.len()).map_err(|_| ZkipError::LengthOverflow)?;
            let dim = vectors.first().map(|v| v.len()).unwrap_or(0);
            let dim_u32 = u32::try_from(dim).map_err(|_| ZkipError::LengthOverflow)?;
            for v in vectors {
                if v.len() != dim {
                    return Err(ZkipError::LengthOverflow);
                }
            }
            let floats = vectors
                .len()
                .checked_mul(dim)
                .ok_or(ZkipError::LengthOverflow)?;
            let body_len = 12usize
                .checked_add(floats.checked_mul(4).ok_or(ZkipError::LengthOverflow)?)
                .ok_or(ZkipError::LengthOverflow)?;
            if body_len > ZKIP_MAX_PAYLOAD as usize {
                return Err(ZkipError::PayloadTooLarge(
                    u32::try_from(body_len).unwrap_or(u32::MAX),
                ));
            }
            dst.reserve(body_len);
            dst.put_u32_le(dim_u32);
            dst.put_u32_le(count);
            dst.put_u32_le(*prompt_tokens);
            for v in vectors {
                for &f in v {
                    dst.put_u32_le(f.to_bits());
                }
            }
        }
        ZkipMessage::Ping(data) | ZkipMessage::Pong(data) => {
            if data.len() > ZKIP_MAX_PAYLOAD as usize {
                return Err(ZkipError::PayloadTooLarge(
                    u32::try_from(data.len()).unwrap_or(u32::MAX),
                ));
            }
            dst.extend_from_slice(data);
        }
        ZkipMessage::Ready(info) => {
            dst.reserve(READY_PAYLOAD_LEN);
            dst.put_u32_le(info.max_slots);
            dst.put_u32_le(info.max_ctx);
            dst.put_u32_le(info.caps_flags);
        }
        ZkipMessage::Tok(tokens) => {
            let count = u16::try_from(tokens.len()).map_err(|_| ZkipError::LengthOverflow)?;
            let total_len = 4 + tokens.len() * 4;
            if total_len > ZKIP_MAX_PAYLOAD as usize {
                return Err(ZkipError::PayloadTooLarge(total_len as u32));
            }
            dst.reserve(total_len);
            dst.put_u16_le(count);
            dst.put_u16_le(0);
            write_u32_slice_le(dst, tokens);
        }
        ZkipMessage::TokLogprobs { tokens, logprobs } => {
            if tokens.len() != logprobs.len() {
                return Err(ZkipError::LengthOverflow);
            }
            let count = u16::try_from(tokens.len()).map_err(|_| ZkipError::LengthOverflow)?;
            let mut total_len = 4usize + tokens.len() * 4;
            for lp in logprobs {
                let nt = lp.top.len().min(MAX_TOP_LOGPROBS as usize);
                total_len = total_len.checked_add(5 + nt * 8).ok_or(ZkipError::LengthOverflow)?;
            }
            if total_len > ZKIP_MAX_PAYLOAD as usize {
                return Err(ZkipError::PayloadTooLarge(total_len as u32));
            }
            dst.reserve(total_len);
            dst.put_u16_le(count);
            dst.put_u16_le(0);
            write_u32_slice_le(dst, tokens);
            for lp in logprobs {
                let nt = lp.top.len().min(MAX_TOP_LOGPROBS as usize);
                dst.put_f32_le(lp.logprob);
                dst.put_u8(nt as u8);
                for &(tid, tlp) in &lp.top[..nt] {
                    dst.put_u32_le(tid);
                    dst.put_f32_le(tlp);
                }
            }
        }
        ZkipMessage::Done(stats) => {
            let ext = stats.think_loop_cuts > 0;
            dst.reserve(if ext { DONE_PAYLOAD_LEN_EXT } else { DONE_PAYLOAD_LEN });
            dst.put_u32_le(stats.completion_tokens);
            dst.put_u32_le(stats.cached_tokens);
            dst.put_u32_le(stats.prefill_tps.to_bits());
            dst.put_u32_le(stats.decode_tps.to_bits());
            dst.put_u32_le(stats.avg_accept.to_bits());
            dst.put_u64_le(stats.prefix_hit_ns);
            dst.put_u32_le(stats.vram_mib.to_bits());
            if ext {
                dst.put_u32_le(stats.think_loop_cuts);
            }
        }
        ZkipMessage::Err { code, message } => {
            let total_len = 2usize
                .checked_add(message.len())
                .ok_or(ZkipError::LengthOverflow)?;
            if total_len > ZKIP_MAX_PAYLOAD as usize {
                return Err(ZkipError::PayloadTooLarge(
                    u32::try_from(total_len).unwrap_or(u32::MAX),
                ));
            }
            dst.reserve(total_len);
            dst.put_u16_le(*code);
            dst.extend_from_slice(message.as_bytes());
        }
        ZkipMessage::KvDelta(delta) => {
            let n_ins = u32::try_from(delta.inserted.len()).map_err(|_| ZkipError::LengthOverflow)?;
            let n_evict = u32::try_from(delta.evicted.len()).map_err(|_| ZkipError::LengthOverflow)?;
            let total_hashes = delta
                .inserted
                .len()
                .checked_add(delta.evicted.len())
                .ok_or(ZkipError::LengthOverflow)?;
            let total_len = KV_DELTA_HEADER_LEN
                .checked_add(total_hashes.checked_mul(8).ok_or(ZkipError::LengthOverflow)?)
                .ok_or(ZkipError::LengthOverflow)?;
            if total_len > ZKIP_MAX_PAYLOAD as usize {
                return Err(ZkipError::PayloadTooLarge(
                    u32::try_from(total_len).unwrap_or(u32::MAX),
                ));
            }
            dst.reserve(total_len);
            dst.put_u8(u8::from(delta.clear));
            dst.extend_from_slice(&[0u8; 3]);
            dst.put_u32_le(n_ins);
            dst.put_u32_le(n_evict);
            write_u64_slice_le(dst, &delta.inserted);
            write_u64_slice_le(dst, &delta.evicted);
        }
    }

    let payload_len = u32::try_from(dst.len()).map_err(|_| ZkipError::LengthOverflow)?;
    if payload_len > ZKIP_MAX_PAYLOAD {
        return Err(ZkipError::PayloadTooLarge(payload_len));
    }
    Ok(ZkipHeader::new(msg.opcode(), req_id, payload_len, flags))
}

/// Encode full 24-byte header + payload into a single contiguous `BytesMut`.
pub fn encode_frame(frame: &ZkipFrame, dst: &mut BytesMut) -> Result<(), ZkipError> {
    dst.clear();
    dst.resize(ZKIP_HEADER_LEN, 0);
    let mut payload_buf = dst.split_off(ZKIP_HEADER_LEN);
    let flags = if matches!(frame.message, ZkipMessage::TokLogprobs { .. }) {
        frame.flags | FLAG_LOGPROBS
    } else {
        frame.flags
    };
    let hdr = encode_payload(frame.req_id, flags, &frame.message, &mut payload_buf)?;
    dst[..ZKIP_HEADER_LEN].copy_from_slice(&hdr.to_bytes());
    dst.unsplit(payload_buf);
    Ok(())
}

/// Zero-copy decode of payload bytes given an already-validated header.
pub fn decode_payload_ref<'a>(
    header: &ZkipHeader,
    payload: &'a [u8],
) -> Result<ZkipPayloadRef<'a>, ZkipError> {
    let expected = header.payload_len as usize;
    if payload.len() < expected {
        return Err(ZkipError::TruncatedPayload {
            expected,
            actual: payload.len(),
        });
    }
    if payload.len() > expected {
        return Err(ZkipError::TrailingBytes {
            expected,
            actual: payload.len(),
        });
    }
    let op = header.opcode()?;
    match op {
        Opcode::Add => {
            if payload.len() < ADD_HEADER_LEN {
                return Err(ZkipError::TruncatedPayload {
                    expected: ADD_HEADER_LEN,
                    actual: payload.len(),
                });
            }
            let hdr_arr: &[u8; ADD_HEADER_LEN] = payload[..ADD_HEADER_LEN].try_into().unwrap();
            let add_hdr = AddHeader::from_bytes(hdr_arr);
            let stops_bytes = (add_hdr.n_stops as usize)
                .checked_mul(4)
                .ok_or(ZkipError::LengthOverflow)?;
            let prompt_bytes = (add_hdr.n_prompt as usize)
                .checked_mul(4)
                .ok_or(ZkipError::LengthOverflow)?;
            let vis_bytes = add_hdr.vis_shm_len as usize;
            let schema_bytes = add_hdr.schema_keys_len as usize;

            let total = ADD_HEADER_LEN
                .checked_add(stops_bytes)
                .and_then(|n| n.checked_add(prompt_bytes))
                .and_then(|n| n.checked_add(vis_bytes))
                .and_then(|n| n.checked_add(schema_bytes))
                .ok_or(ZkipError::LengthOverflow)?;
            if payload.len() < total {
                return Err(ZkipError::TruncatedPayload {
                    expected: total,
                    actual: payload.len(),
                });
            }
            if payload.len() > total {
                return Err(ZkipError::TrailingBytes {
                    expected: total,
                    actual: payload.len(),
                });
            }
            let mut off = ADD_HEADER_LEN;
            let stops_le = &payload[off..off + stops_bytes];
            off += stops_bytes;
            let prompt_le = &payload[off..off + prompt_bytes];
            off += prompt_bytes;
            let vis_shm = std::str::from_utf8(&payload[off..off + vis_bytes])?;
            off += vis_bytes;
            let schema_keys = std::str::from_utf8(&payload[off..off + schema_bytes])?;
            Ok(ZkipPayloadRef::Add {
                header: add_hdr,
                stops_le,
                prompt_le,
                vis_shm,
                schema_keys,
            })
        }
        Opcode::Cancel | Opcode::Quit | Opcode::Park | Opcode::Resume | Opcode::Parked | Opcode::Resumed => {
            if !payload.is_empty() {
                return Err(ZkipError::TrailingBytes {
                    expected: 0,
                    actual: payload.len(),
                });
            }
            Ok(match op {
                Opcode::Cancel => ZkipPayloadRef::Cancel,
                Opcode::Quit => ZkipPayloadRef::Quit,
                Opcode::Park => ZkipPayloadRef::Park,
                Opcode::Resume => ZkipPayloadRef::Resume,
                Opcode::Parked => ZkipPayloadRef::Parked,
                Opcode::Resumed => ZkipPayloadRef::Resumed,
                _ => unreachable!(),
            })
        }
        Opcode::Embed => {
            if payload.len() < 9 {
                return Err(ZkipError::TruncatedPayload {
                    expected: 9,
                    actual: payload.len(),
                });
            }
            let model_mode = payload[0];
            let dim = u32::from_le_bytes(payload[1..5].try_into().unwrap());
            let count = u32::from_le_bytes(payload[5..9].try_into().unwrap());
            Ok(ZkipPayloadRef::Embed {
                model_mode,
                dim,
                count,
                texts_raw: &payload[9..],
            })
        }
        Opcode::EmbedResp => {
            if payload.len() < 12 {
                return Err(ZkipError::TruncatedPayload {
                    expected: 12,
                    actual: payload.len(),
                });
            }
            let dim = u32::from_le_bytes(payload[0..4].try_into().unwrap());
            let count = u32::from_le_bytes(payload[4..8].try_into().unwrap());
            let prompt_tokens = u32::from_le_bytes(payload[8..12].try_into().unwrap());
            let expected = 12usize
                .checked_add(
                    (dim as usize)
                        .checked_mul(count as usize)
                        .and_then(|n| n.checked_mul(4))
                        .ok_or(ZkipError::LengthOverflow)?,
                )
                .ok_or(ZkipError::LengthOverflow)?;
            if payload.len() < expected {
                return Err(ZkipError::TruncatedPayload {
                    expected,
                    actual: payload.len(),
                });
            }
            if payload.len() > expected {
                return Err(ZkipError::TrailingBytes {
                    expected,
                    actual: payload.len(),
                });
            }
            Ok(ZkipPayloadRef::EmbedResp {
                dim,
                count,
                prompt_tokens,
                vectors_le: &payload[12..],
            })
        }
        Opcode::Ping => Ok(ZkipPayloadRef::Ping(payload)),
        Opcode::Pong => Ok(ZkipPayloadRef::Pong(payload)),
        Opcode::Ready => {
            if payload.len() != READY_PAYLOAD_LEN {
                return Err(if payload.len() < READY_PAYLOAD_LEN {
                    ZkipError::TruncatedPayload {
                        expected: READY_PAYLOAD_LEN,
                        actual: payload.len(),
                    }
                } else {
                    ZkipError::TrailingBytes {
                        expected: READY_PAYLOAD_LEN,
                        actual: payload.len(),
                    }
                });
            }
            let max_slots = u32::from_le_bytes(payload[0..4].try_into().unwrap());
            let max_ctx = u32::from_le_bytes(payload[4..8].try_into().unwrap());
            let caps_flags = u32::from_le_bytes(payload[8..12].try_into().unwrap());
            Ok(ZkipPayloadRef::Ready(ReadyInfo {
                max_slots,
                max_ctx,
                caps_flags,
            }))
        }
        Opcode::Tok => {
            if payload.len() < 4 {
                return Err(ZkipError::TruncatedPayload {
                    expected: 4,
                    actual: payload.len(),
                });
            }
            let count = u16::from_le_bytes([payload[0], payload[1]]);
            let tok_end = 4 + (count as usize) * 4;
            if payload.len() < tok_end {
                return Err(ZkipError::TruncatedPayload {
                    expected: tok_end,
                    actual: payload.len(),
                });
            }
            if (header.flags & FLAG_LOGPROBS) != 0 {
                Ok(ZkipPayloadRef::TokLogprobs {
                    count,
                    tokens_le: &payload[4..tok_end],
                    logprobs_le: &payload[tok_end..],
                })
            } else {
                if payload.len() > tok_end {
                    return Err(ZkipError::TrailingBytes {
                        expected: tok_end,
                        actual: payload.len(),
                    });
                }
                Ok(ZkipPayloadRef::Tok {
                    count,
                    tokens_le: &payload[4..tok_end],
                })
            }
        }
        Opcode::Done => {
            if payload.len() != DONE_PAYLOAD_LEN && payload.len() != DONE_PAYLOAD_LEN_EXT {
                return Err(if payload.len() < DONE_PAYLOAD_LEN {
                    ZkipError::TruncatedPayload {
                        expected: DONE_PAYLOAD_LEN,
                        actual: payload.len(),
                    }
                } else {
                    ZkipError::TrailingBytes {
                        expected: DONE_PAYLOAD_LEN,
                        actual: payload.len(),
                    }
                });
            }
            let u32_at = |o: usize| u32::from_le_bytes(payload[o..o + 4].try_into().unwrap());
            let f32_at = |o: usize| f32::from_bits(u32_at(o));
            let prefix_hit_ns = u64::from_le_bytes(payload[20..28].try_into().unwrap());
            let think_loop_cuts = if payload.len() == DONE_PAYLOAD_LEN_EXT {
                u32_at(32)
            } else {
                0
            };
            Ok(ZkipPayloadRef::Done(DoneStats {
                completion_tokens: u32_at(0),
                cached_tokens: u32_at(4),
                prefill_tps: f32_at(8),
                decode_tps: f32_at(12),
                avg_accept: f32_at(16),
                prefix_hit_ns,
                vram_mib: f32_at(28),
                think_loop_cuts,
            }))
        }
        Opcode::Err => {
            if payload.len() < 2 {
                return Err(ZkipError::TruncatedPayload {
                    expected: 2,
                    actual: payload.len(),
                });
            }
            let code = u16::from_le_bytes([payload[0], payload[1]]);
            let message = std::str::from_utf8(&payload[2..])?;
            Ok(ZkipPayloadRef::Err { code, message })
        }
        Opcode::KvDelta => {
            if payload.len() < KV_DELTA_HEADER_LEN {
                return Err(ZkipError::TruncatedPayload {
                    expected: KV_DELTA_HEADER_LEN,
                    actual: payload.len(),
                });
            }
            let clear = payload[0] != 0;
            let n_ins = u32::from_le_bytes(payload[4..8].try_into().unwrap());
            let n_evict = u32::from_le_bytes(payload[8..12].try_into().unwrap());
            let total_hashes = (n_ins as usize)
                .checked_add(n_evict as usize)
                .ok_or(ZkipError::LengthOverflow)?;
            let total = KV_DELTA_HEADER_LEN
                .checked_add(total_hashes.checked_mul(8).ok_or(ZkipError::LengthOverflow)?)
                .ok_or(ZkipError::LengthOverflow)?;
            if payload.len() < total {
                return Err(ZkipError::TruncatedPayload {
                    expected: total,
                    actual: payload.len(),
                });
            }
            if payload.len() > total {
                return Err(ZkipError::TrailingBytes {
                    expected: total,
                    actual: payload.len(),
                });
            }
            Ok(ZkipPayloadRef::KvDelta {
                clear,
                n_ins,
                n_evict,
                hashes_le: &payload[KV_DELTA_HEADER_LEN..total],
            })
        }
    }
}

/// Decode an owned `ZkipFrame` from a validated header and payload slice.
pub fn decode_frame(header: &ZkipHeader, payload: &[u8]) -> Result<ZkipFrame, ZkipError> {
    let view = decode_payload_ref(header, payload)?;
    let message = match view {
        ZkipPayloadRef::Add {
            header: h,
            stops_le,
            prompt_le,
            vis_shm,
            schema_keys,
        } => ZkipMessage::Add(AddRequest {
            max_new: h.max_new,
            temperature: h.temperature,
            think_temperature: h.think_temperature,
            top_p: h.top_p,
            min_p: h.min_p,
            top_k: h.top_k,
            presence_penalty: h.presence_penalty,
            frequency_penalty: h.frequency_penalty,
            repetition_penalty: h.repetition_penalty,
            seed: h.seed,
            think_budget: h.think_budget,
            grammar_mode: h.grammar_mode,
            mode_id: h.mode_id,
            stop_ids: read_u32_vec_le(stops_le, h.n_stops as usize),
            prompt_ids: read_u32_vec_le(prompt_le, h.n_prompt as usize),
            vis_shm: vis_shm.to_owned(),
            schema_keys: schema_keys.to_owned(),
            top_logprobs: h.top_logprobs(),
        }),
        ZkipPayloadRef::Cancel => ZkipMessage::Cancel,
        ZkipPayloadRef::Ping(b) => ZkipMessage::Ping(b.to_vec()),
        ZkipPayloadRef::Quit => ZkipMessage::Quit,
        ZkipPayloadRef::Park => ZkipMessage::Park,
        ZkipPayloadRef::Resume => ZkipMessage::Resume,
        ZkipPayloadRef::Ready(info) => ZkipMessage::Ready(info),
        ZkipPayloadRef::Tok { count, tokens_le } => {
            ZkipMessage::Tok(read_u32_vec_le(tokens_le, count as usize))
        }
        ZkipPayloadRef::TokLogprobs {
            count,
            tokens_le,
            logprobs_le,
        } => {
            let tokens = read_u32_vec_le(tokens_le, count as usize);
            let mut logprobs = Vec::with_capacity(count as usize);
            let mut off = 0usize;
            for _ in 0..count {
                if off + 5 > logprobs_le.len() {
                    return Err(ZkipError::TruncatedPayload {
                        expected: off + 5,
                        actual: logprobs_le.len(),
                    });
                }
                let logprob = f32::from_le_bytes(logprobs_le[off..off + 4].try_into().unwrap());
                let n_top = logprobs_le[off + 4] as usize;
                off += 5;
                let need = n_top * 8;
                if off + need > logprobs_le.len() {
                    return Err(ZkipError::TruncatedPayload {
                        expected: off + need,
                        actual: logprobs_le.len(),
                    });
                }
                let mut top = Vec::with_capacity(n_top);
                for _ in 0..n_top {
                    let tid = u32::from_le_bytes(logprobs_le[off..off + 4].try_into().unwrap());
                    let tlp = f32::from_le_bytes(logprobs_le[off + 4..off + 8].try_into().unwrap());
                    off += 8;
                    top.push((tid, tlp));
                }
                logprobs.push(TokenLogprob { logprob, top });
            }
            if off != logprobs_le.len() {
                return Err(ZkipError::TrailingBytes {
                    expected: off,
                    actual: logprobs_le.len(),
                });
            }
            ZkipMessage::TokLogprobs { tokens, logprobs }
        }
        ZkipPayloadRef::Done(stats) => ZkipMessage::Done(stats),
        ZkipPayloadRef::Err { code, message } => ZkipMessage::Err {
            code,
            message: message.to_owned(),
        },
        ZkipPayloadRef::Pong(b) => ZkipMessage::Pong(b.to_vec()),
        ZkipPayloadRef::KvDelta {
            clear,
            n_ins,
            n_evict,
            hashes_le,
        } => {
            let ins_bytes = (n_ins as usize) * 8;
            ZkipMessage::KvDelta(KvDelta {
                clear,
                inserted: read_u64_vec_le(&hashes_le[..ins_bytes], n_ins as usize),
                evicted: read_u64_vec_le(&hashes_le[ins_bytes..], n_evict as usize),
            })
        }
        ZkipPayloadRef::Parked => ZkipMessage::Parked,
        ZkipPayloadRef::Resumed => ZkipMessage::Resumed,
        ZkipPayloadRef::Embed {
            model_mode,
            dim,
            count,
            texts_raw,
        } => {
            let mut texts = Vec::with_capacity(count as usize);
            let mut off = 0usize;
            for _ in 0..count {
                if off + 4 > texts_raw.len() {
                    return Err(ZkipError::TruncatedPayload {
                        expected: off + 4,
                        actual: texts_raw.len(),
                    });
                }
                let tlen =
                    u32::from_le_bytes(texts_raw[off..off + 4].try_into().unwrap()) as usize;
                off += 4;
                if off + tlen > texts_raw.len() {
                    return Err(ZkipError::TruncatedPayload {
                        expected: off + tlen,
                        actual: texts_raw.len(),
                    });
                }
                let s = std::str::from_utf8(&texts_raw[off..off + tlen])?;
                texts.push(s.to_string());
                off += tlen;
            }
            if off != texts_raw.len() {
                return Err(ZkipError::TrailingBytes {
                    expected: off,
                    actual: texts_raw.len(),
                });
            }
            ZkipMessage::Embed {
                model_mode,
                dim,
                texts,
            }
        }
        ZkipPayloadRef::EmbedResp {
            dim,
            count,
            prompt_tokens,
            vectors_le,
        } => {
            let mut vectors = Vec::with_capacity(count as usize);
            let mut off = 0usize;
            for _ in 0..count {
                let mut v = Vec::with_capacity(dim as usize);
                for _ in 0..dim {
                    let bits = u32::from_le_bytes(vectors_le[off..off + 4].try_into().unwrap());
                    v.push(f32::from_bits(bits));
                    off += 4;
                }
                vectors.push(v);
            }
            ZkipMessage::EmbedResp {
                vectors,
                prompt_tokens,
            }
        }
    };
    Ok(ZkipFrame {
        req_id: header.req_id,
        flags: header.flags,
        message,
    })

}

#[cfg(test)]
mod logprob_tests {
    use super::*;

    #[test]
    fn tok_logprobs_roundtrip_and_zero_overhead_legacy() {
        let mut buf = BytesMut::new();
        // Legacy Tok: FLAG_LOGPROBS unset, exact 4 + count * 4 bytes
        let leg = ZkipFrame::new(7, 0, ZkipMessage::Tok(vec![10, 20, 30]));
        encode_frame(&leg, &mut buf).unwrap();
        assert_eq!(buf.len(), ZKIP_HEADER_LEN + 4 + 3 * 4);
        let hdr = ZkipHeader::from_bytes(buf[..ZKIP_HEADER_LEN].try_into().unwrap()).unwrap();
        assert_eq!(hdr.flags & FLAG_LOGPROBS, 0);
        let dec = decode_frame(&hdr, &buf[ZKIP_HEADER_LEN..]).unwrap();
        assert_eq!(dec.message, ZkipMessage::Tok(vec![10, 20, 30]));

        // TokLogprobs: FLAG_LOGPROBS auto-set on encode, exact round-trip
        let lp_msg = ZkipMessage::TokLogprobs {
            tokens: vec![42, 99],
            logprobs: vec![
                TokenLogprob { logprob: -0.125, top: vec![(42, -0.125), (7, -2.5)] },
                TokenLogprob { logprob: -0.5, top: vec![(99, -0.5)] },
            ],
        };
        let frame = ZkipFrame::new(8, 0, lp_msg.clone());
        encode_frame(&frame, &mut buf).unwrap();
        let hdr2 = ZkipHeader::from_bytes(buf[..ZKIP_HEADER_LEN].try_into().unwrap()).unwrap();
        assert_ne!(hdr2.flags & FLAG_LOGPROBS, 0);
        let dec2 = decode_frame(&hdr2, &buf[ZKIP_HEADER_LEN..]).unwrap();
        assert_eq!(dec2.message, lp_msg);
    }

    #[test]
    fn embed_and_embed_resp_roundtrip() {
        let mut buf = BytesMut::new();
        let req = ZkipFrame::new(
            42,
            0,
            ZkipMessage::Embed {
                model_mode: 1,
                dim: 384,
                texts: vec!["hello world".into(), "zako embed".into()],
            },
        );
        encode_frame(&req, &mut buf).unwrap();
        let hdr = ZkipHeader::from_bytes(buf[..ZKIP_HEADER_LEN].try_into().unwrap()).unwrap();
        assert_eq!(hdr.opcode().unwrap(), Opcode::Embed);
        let dec = decode_frame(&hdr, &buf[ZKIP_HEADER_LEN..]).unwrap();
        assert_eq!(dec, req);

        buf.clear();
        let resp = ZkipFrame::new(
            42,
            0,
            ZkipMessage::EmbedResp {
                vectors: vec![vec![0.5, -0.5, 0.75], vec![0.1, 0.2, 0.3]],
                prompt_tokens: 7,
            },
        );
        encode_frame(&resp, &mut buf).unwrap();
        let hdr2 = ZkipHeader::from_bytes(buf[..ZKIP_HEADER_LEN].try_into().unwrap()).unwrap();
        assert_eq!(hdr2.opcode().unwrap(), Opcode::EmbedResp);
        let dec2 = decode_frame(&hdr2, &buf[ZKIP_HEADER_LEN..]).unwrap();
        assert_eq!(dec2, resp);
    }
}
