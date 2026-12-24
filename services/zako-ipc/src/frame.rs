use std::fmt;
use std::io;

pub const ZKIP_MAGIC: [u8; 4] = *b"ZKIP";
pub const ZKIP_MAGIC_LE: u32 = 0x5049_4B5A;
pub const ZKIP_VERSION: u16 = 1;
pub const ZKIP_HEADER_LEN: usize = 24;
pub const ZKIP_MAX_PAYLOAD: u32 = 16 * 1024 * 1024;

pub const ADD_HEADER_LEN: usize = 64;
pub const READY_PAYLOAD_LEN: usize = 12;
pub const DONE_PAYLOAD_LEN: usize = 32;
pub const DONE_PAYLOAD_LEN_EXT: usize = 36;
pub const KV_DELTA_HEADER_LEN: usize = 12;

pub const FLAG_CANCELLED: u32 = 1 << 0;
pub const FLAG_HAS_VIS_SHM: u32 = 1 << 1;
pub const FLAG_HAS_GRAMMAR: u32 = 1 << 2;

pub const GRAMMAR_MODE_NONE: u8 = 0;
pub const GRAMMAR_MODE_JSON_OBJECT: u8 = 1;
pub const GRAMMAR_MODE_JSON_VALUE: u8 = 2;
pub const GRAMMAR_MODE_TOOL_CALL_GEMMA4: u8 = 3;
pub const GRAMMAR_MODE_TOOL_CALL_QWEN: u8 = 4;
pub const FLAG_IN_THINK: u32 = 1 << 3;
pub const FLAG_LOGPROBS: u32 = 1 << 4;
pub const FLAG_DISABLE_LORA: u32 = 1 << 5;
pub const MAX_TOP_LOGPROBS: u8 = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum Opcode {
    // Worker -> Engine
    Add = 0x01,
    Cancel = 0x02,
    Ping = 0x03,
    Quit = 0x04,
    Park = 0x05,
    Resume = 0x06,
    Embed = 0x07,
    // Engine -> Worker
    Ready = 0x81,
    Tok = 0x82,
    Done = 0x83,
    Err = 0x84,
    Pong = 0x85,
    KvDelta = 0x86,
    Parked = 0x87,
    Resumed = 0x88,
    EmbedResp = 0x89,
}

impl TryFrom<u16> for Opcode {
    type Error = ZkipError;

    #[inline]
    fn try_from(v: u16) -> Result<Self, Self::Error> {
        match v {
            0x01 => Ok(Self::Add),
            0x02 => Ok(Self::Cancel),
            0x03 => Ok(Self::Ping),
            0x04 => Ok(Self::Quit),
            0x05 => Ok(Self::Park),
            0x06 => Ok(Self::Resume),
            0x07 => Ok(Self::Embed),
            0x81 => Ok(Self::Ready),
            0x82 => Ok(Self::Tok),
            0x83 => Ok(Self::Done),
            0x84 => Ok(Self::Err),
            0x85 => Ok(Self::Pong),
            0x86 => Ok(Self::KvDelta),
            0x87 => Ok(Self::Parked),
            0x88 => Ok(Self::Resumed),
            0x89 => Ok(Self::EmbedResp),
            other => Err(ZkipError::UnknownOpcode(other)),
        }
    }
}

#[derive(Debug)]
pub enum ZkipError {
    Io(io::Error),
    InvalidMagic([u8; 4]),
    UnsupportedVersion(u16),
    UnknownOpcode(u16),
    PayloadTooLarge(u32),
    TruncatedPayload { expected: usize, actual: usize },
    TrailingBytes { expected: usize, actual: usize },
    InvalidUtf8(std::str::Utf8Error),
    LengthOverflow,
}

impl fmt::Display for ZkipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "io error: {e}"),
            Self::InvalidMagic(m) => write!(f, "invalid magic: {m:?}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported version: {v}"),
            Self::UnknownOpcode(op) => write!(f, "unknown opcode: 0x{op:04x}"),
            Self::PayloadTooLarge(len) => {
                write!(f, "payload length {len} exceeds cap {ZKIP_MAX_PAYLOAD}")
            }
            Self::TruncatedPayload { expected, actual } => {
                write!(f, "truncated payload: expected {expected}, got {actual}")
            }
            Self::TrailingBytes { expected, actual } => {
                write!(f, "trailing bytes: expected {expected}, got {actual}")
            }
            Self::InvalidUtf8(e) => write!(f, "invalid utf-8: {e}"),
            Self::LengthOverflow => write!(f, "payload length overflow"),
        }
    }
}

impl std::error::Error for ZkipError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::InvalidUtf8(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for ZkipError {
    #[inline]
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<std::str::Utf8Error> for ZkipError {
    #[inline]
    fn from(e: std::str::Utf8Error) -> Self {
        Self::InvalidUtf8(e)
    }
}

/// 24-byte LE fixed frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct ZkipHeader {
    pub magic: [u8; 4],
    pub version: u16,
    pub msg_type: u16,
    pub req_id: u64,
    pub payload_len: u32,
    pub flags: u32,
}

const _: () = assert!(std::mem::size_of::<ZkipHeader>() == ZKIP_HEADER_LEN);

impl ZkipHeader {
    #[inline]
    pub const fn new(opcode: Opcode, req_id: u64, payload_len: u32, flags: u32) -> Self {
        Self {
            magic: ZKIP_MAGIC,
            version: ZKIP_VERSION,
            msg_type: opcode as u16,
            req_id,
            payload_len,
            flags,
        }
    }

    #[inline]
    pub fn to_bytes(&self) -> [u8; ZKIP_HEADER_LEN] {
        let mut out = [0u8; ZKIP_HEADER_LEN];
        out[0..4].copy_from_slice(&self.magic);
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6..8].copy_from_slice(&self.msg_type.to_le_bytes());
        out[8..16].copy_from_slice(&self.req_id.to_le_bytes());
        out[16..20].copy_from_slice(&self.payload_len.to_le_bytes());
        out[20..24].copy_from_slice(&self.flags.to_le_bytes());
        out
    }

    #[inline]
    pub fn from_bytes(buf: &[u8; ZKIP_HEADER_LEN]) -> Result<Self, ZkipError> {
        let magic = [buf[0], buf[1], buf[2], buf[3]];
        if magic != ZKIP_MAGIC {
            return Err(ZkipError::InvalidMagic(magic));
        }
        let version = u16::from_le_bytes([buf[4], buf[5]]);
        if version != ZKIP_VERSION {
            return Err(ZkipError::UnsupportedVersion(version));
        }
        let msg_type = u16::from_le_bytes([buf[6], buf[7]]);
        let _ = Opcode::try_from(msg_type)?;
        let req_id = u64::from_le_bytes([
            buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15],
        ]);
        let payload_len = u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]);
        if payload_len > ZKIP_MAX_PAYLOAD {
            return Err(ZkipError::PayloadTooLarge(payload_len));
        }
        let flags = u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]);
        Ok(Self {
            magic,
            version,
            msg_type,
            req_id,
            payload_len,
            flags,
        })
    }

    #[inline]
    pub fn opcode(&self) -> Result<Opcode, ZkipError> {
        Opcode::try_from(self.msg_type)
    }
}

/// 64-byte LE fixed ADD payload header.
/// `top_logprobs` (byte 36) + `_pad0: [u8; 3]` (bytes 37..40) align `seed: u64`
/// on an 8-byte boundary with zero implicit compiler padding across Rust and C++.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct AddHeader {
    pub max_new: u32,
    pub temperature: f32,
    pub think_temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: u32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub top_logprobs: u8,
    pub _pad0: [u8; 3],
    pub seed: u64,
    pub think_budget: u32,
    pub n_stops: u16,
    pub grammar_mode: u8,
    pub mode_id: u8,
    pub n_prompt: u32,
    pub vis_shm_len: u16,
    pub schema_keys_len: u16,
}

const _: () = assert!(std::mem::size_of::<AddHeader>() == ADD_HEADER_LEN);

impl AddHeader {
    #[inline]
    pub const fn top_logprobs(&self) -> u8 {
        if self.top_logprobs > MAX_TOP_LOGPROBS { MAX_TOP_LOGPROBS } else { self.top_logprobs }
    }

    #[inline]
    pub fn set_top_logprobs(&mut self, n: u8) {
        self.top_logprobs = n.min(MAX_TOP_LOGPROBS);
    }
    #[inline]
    pub fn to_bytes(&self) -> [u8; ADD_HEADER_LEN] {
        let mut out = [0u8; ADD_HEADER_LEN];
        out[0..4].copy_from_slice(&self.max_new.to_le_bytes());
        out[4..8].copy_from_slice(&self.temperature.to_bits().to_le_bytes());
        out[8..12].copy_from_slice(&self.think_temperature.to_bits().to_le_bytes());
        out[12..16].copy_from_slice(&self.top_p.to_bits().to_le_bytes());
        out[16..20].copy_from_slice(&self.min_p.to_bits().to_le_bytes());
        out[20..24].copy_from_slice(&self.top_k.to_le_bytes());
        out[24..28].copy_from_slice(&self.presence_penalty.to_bits().to_le_bytes());
        out[28..32].copy_from_slice(&self.frequency_penalty.to_bits().to_le_bytes());
        out[32..36].copy_from_slice(&self.repetition_penalty.to_bits().to_le_bytes());
        out[36] = self.top_logprobs;
        out[37..40].copy_from_slice(&self._pad0);
        out[40..48].copy_from_slice(&self.seed.to_le_bytes());
        out[48..52].copy_from_slice(&self.think_budget.to_le_bytes());
        out[52..54].copy_from_slice(&self.n_stops.to_le_bytes());
        out[54] = self.grammar_mode;
        out[55] = self.mode_id;
        out[56..60].copy_from_slice(&self.n_prompt.to_le_bytes());
        out[60..62].copy_from_slice(&self.vis_shm_len.to_le_bytes());
        out[62..64].copy_from_slice(&self.schema_keys_len.to_le_bytes());
        out
    }

    #[inline]
    pub fn from_bytes(b: &[u8; ADD_HEADER_LEN]) -> Self {
        let u32_at = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        let f32_at = |o: usize| f32::from_bits(u32_at(o));
        let u16_at = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
        let seed = u64::from_le_bytes([
            b[40], b[41], b[42], b[43], b[44], b[45], b[46], b[47],
        ]);
        Self {
            max_new: u32_at(0),
            temperature: f32_at(4),
            think_temperature: f32_at(8),
            top_p: f32_at(12),
            min_p: f32_at(16),
            top_k: u32_at(20),
            presence_penalty: f32_at(24),
            frequency_penalty: f32_at(28),
            repetition_penalty: f32_at(32),
            top_logprobs: b[36],
            _pad0: [b[37], b[38], b[39]],
            seed,
            think_budget: u32_at(48),
            n_stops: u16_at(52),
            grammar_mode: b[54],
            mode_id: b[55],
            n_prompt: u32_at(56),
            vis_shm_len: u16_at(60),
            schema_keys_len: u16_at(62),
        }
    }
}
