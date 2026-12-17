use crate::format::{fadvise_dontneed, madvise_dontneed};
use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::Path;

#[allow(dead_code)]
pub const GGML_F32: u32 = 0;
#[allow(dead_code)]
pub const GGML_F16: u32 = 1;
pub const GGML_Q4_0: u32 = 2;
pub const GGML_Q8_0: u32 = 8;
#[allow(dead_code)]
pub const GGML_Q4_K: u32 = 12;
#[allow(dead_code)]
pub const GGML_Q5_K: u32 = 13;
#[allow(dead_code)]
pub const GGML_Q6_K: u32 = 14;
#[allow(dead_code)]
pub const GGML_IQ2_XXS: u32 = 16;
#[allow(dead_code)]
pub const GGML_IQ2_XS: u32 = 17;
#[allow(dead_code)]
pub const GGML_IQ3_XXS: u32 = 18;
#[allow(dead_code)]
pub const GGML_IQ1_S: u32 = 19;
#[allow(dead_code)]
pub const GGML_IQ4_NL: u32 = 20;
#[allow(dead_code)]
pub const GGML_IQ3_S: u32 = 21;
#[allow(dead_code)]
pub const GGML_IQ2_S: u32 = 22;
#[allow(dead_code)]
pub const GGML_IQ4_XS: u32 = 23;
pub const GGML_I64: u32 = 27;
#[allow(dead_code)]
pub const GGML_IQ1_M: u32 = 29;
pub const GGML_BF16: u32 = 30;

#[derive(Debug, Clone, Copy)]
pub struct GgmlTypeInfo {
    pub name: &'static str,
    pub block_size: usize,
    pub type_size: usize,
}

pub fn ggml_type_info(ggml_type: u32) -> Option<GgmlTypeInfo> {
    let (name, block_size, type_size) = match ggml_type {
        0 => ("F32", 1, 4),
        1 => ("F16", 1, 2),
        2 => ("Q4_0", 32, 18),
        3 => ("Q4_1", 32, 20),
        6 => ("Q5_0", 32, 22),
        7 => ("Q5_1", 32, 24),
        8 => ("Q8_0", 32, 34),
        9 => ("Q8_1", 32, 36),
        10 => ("Q2_K", 256, 84),
        11 => ("Q3_K", 256, 110),
        12 => ("Q4_K", 256, 144),
        13 => ("Q5_K", 256, 176),
        14 => ("Q6_K", 256, 210),
        15 => ("Q8_K", 256, 292),
        16 => ("IQ2_XXS", 256, 66),
        17 => ("IQ2_XS", 256, 74),
        18 => ("IQ3_XXS", 256, 98),
        19 => ("IQ1_S", 256, 50),
        20 => ("IQ4_NL", 32, 18),
        21 => ("IQ3_S", 256, 110),
        22 => ("IQ2_S", 256, 82),
        23 => ("IQ4_XS", 256, 136),
        24 => ("I8", 1, 1),
        25 => ("I16", 1, 2),
        26 => ("I32", 1, 4),
        27 => ("I64", 1, 8),
        28 => ("F64", 1, 8),
        29 => ("IQ1_M", 256, 56),
        30 => ("BF16", 1, 2),
        _ => return None,
    };
    Some(GgmlTypeInfo {
        name,
        block_size,
        type_size,
    })
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(Vec<GgufValue>),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            GgufValue::U8(v) => Some(v as u64),
            GgufValue::U16(v) => Some(v as u64),
            GgufValue::U32(v) => Some(v as u64),
            GgufValue::U64(v) => Some(v),
            GgufValue::I8(v) if v >= 0 => Some(v as u64),
            GgufValue::I16(v) if v >= 0 => Some(v as u64),
            GgufValue::I32(v) if v >= 0 => Some(v as u64),
            GgufValue::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            GgufValue::U8(v) => Some(v as i64),
            GgufValue::I8(v) => Some(v as i64),
            GgufValue::U16(v) => Some(v as i64),
            GgufValue::I16(v) => Some(v as i64),
            GgufValue::U32(v) => Some(v as i64),
            GgufValue::I32(v) => Some(v as i64),
            GgufValue::U64(v) => i64::try_from(v).ok(),
            GgufValue::I64(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_i64_vec(&self) -> Option<Vec<i64>> {
        match self {
            GgufValue::Array(items) => items.iter().map(|v| v.as_i64()).collect(),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub abs_offset: usize,
    pub nbytes: usize,
}

impl GgufTensorInfo {
    /// Reverse GGUF (ne0, ne1, ...) -> C row-major [..., ne1, ne0]
    pub fn c_shape(&self) -> Vec<i64> {
        self.dims.iter().rev().map(|&d| d as i64).collect()
    }
}

pub struct GgufReader {
    file: File,
    mmap: Mmap,
    pub version: u32,
    pub data_start: usize,
    pub kv: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
}

impl GgufReader {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open GGUF {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file).with_context(|| format!("mmap GGUF {}", path.display()))? };
        let mut reader = Self {
            file,
            mmap,
            version: 0,
            data_start: 0,
            kv: HashMap::new(),
            tensors: HashMap::new(),
        };
        reader.parse()?;
        Ok(reader)
    }

    fn parse(&mut self) -> Result<()> {
        let data = &self.mmap[..];
        if data.len() < 24 || &data[0..4] != b"GGUF" {
            bail!("Not a valid GGUF file");
        }
        self.version = read_u32(data, 4)?;
        let n_tensors = read_u64(data, 8)? as usize;
        let n_kv = read_u64(data, 16)? as usize;
        let mut off = 24usize;

        for _ in 0..n_kv {
            let (k, next_off) = read_str(data, off)?;
            off = next_off;
            let vt = read_u32(data, off)?;
            off += 4;
            let keep = !k.starts_with("tokenizer.");
            let (val, next_off) = read_val(data, off, vt, keep)?;
            off = next_off;
            if let Some(v) = val {
                self.kv.insert(k, v);
            }
        }

        let align = self
            .kv
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32) as usize;
        if align == 0 || (align & (align - 1)) != 0 {
            bail!("Invalid GGUF alignment: {align}");
        }

        let mut raw_tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let (name, next_off) = read_str(data, off)?;
            off = next_off;
            let nd = read_u32(data, off)? as usize;
            off += 4;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(read_u64(data, off)?);
                off += 8;
            }
            let ggml_type = read_u32(data, off)?;
            off += 4;
            let rel_off = read_u64(data, off)? as usize;
            off += 8;
            raw_tensors.push((name, dims, ggml_type, rel_off));
        }

        self.data_start = (off + align - 1) & !(align - 1);

        for (name, dims, ggml_type, rel_off) in raw_tensors {
            let info = ggml_type_info(ggml_type)
                .ok_or_else(|| anyhow!("Unsupported GGML type {ggml_type} for {name}"))?;
            let numel: u128 = dims.iter().fold(1u128, |acc, &d| acc * (d as u128));
            let nbytes = ((numel / (info.block_size as u128)) * (info.type_size as u128)) as usize;
            let abs_offset = self
                .data_start
                .checked_add(rel_off)
                .ok_or_else(|| anyhow!("Offset overflow for {name}"))?;
            if abs_offset + nbytes > data.len() {
                bail!(
                    "Tensor {name} out of bounds: {abs_offset} + {nbytes} > {}",
                    data.len()
                );
            }
            self.tensors.insert(
                name,
                GgufTensorInfo {
                    dims,
                    ggml_type,
                    abs_offset,
                    nbytes,
                },
            );
        }

        Ok(())
    }

    pub fn tensor(&self, name: &str) -> Result<&GgufTensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow!("Missing GGUF tensor: {name}"))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let t = self.tensor(name)?;
        Ok(&self.mmap[t.abs_offset..t.abs_offset + t.nbytes])
    }

    pub fn kv_i64_vec(&self, key: &str) -> Result<Vec<i64>> {
        self.kv
            .get(key)
            .and_then(|v| v.as_i64_vec())
            .ok_or_else(|| anyhow!("Missing or non-int64-array GGUF KV: {key}"))
    }

    pub fn advise_dontneed(&self) {
        madvise_dontneed(self.mmap.as_ptr(), self.mmap.len());
        fadvise_dontneed(self.file.as_raw_fd());
    }
}

impl Drop for GgufReader {
    fn drop(&mut self) {
        self.advise_dontneed();
    }
}

fn read_u32(data: &[u8], off: usize) -> Result<u32> {
    let slice = data
        .get(off..off + 4)
        .ok_or_else(|| anyhow!("Unexpected EOF reading u32 at {off}"))?;
    Ok(u32::from_le_bytes(slice.try_into().unwrap()))
}

fn read_u64(data: &[u8], off: usize) -> Result<u64> {
    let slice = data
        .get(off..off + 8)
        .ok_or_else(|| anyhow!("Unexpected EOF reading u64 at {off}"))?;
    Ok(u64::from_le_bytes(slice.try_into().unwrap()))
}

fn read_str(data: &[u8], off: usize) -> Result<(String, usize)> {
    let len = read_u64(data, off)? as usize;
    let start = off + 8;
    let end = start
        .checked_add(len)
        .ok_or_else(|| anyhow!("String length overflow at {off}"))?;
    let bytes = data
        .get(start..end)
        .ok_or_else(|| anyhow!("Unexpected EOF reading string at {off}"))?;
    Ok((String::from_utf8_lossy(bytes).into_owned(), end))
}

fn scalar_size(vt: u32) -> Option<usize> {
    match vt {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

fn read_val(data: &[u8], off: usize, vt: u32, store: bool) -> Result<(Option<GgufValue>, usize)> {
    match vt {
        0 => {
            let b = *data.get(off).ok_or_else(|| anyhow!("EOF at {off}"))?;
            Ok((store.then_some(GgufValue::U8(b)), off + 1))
        }
        1 => {
            let b = *data.get(off).ok_or_else(|| anyhow!("EOF at {off}"))? as i8;
            Ok((store.then_some(GgufValue::I8(b)), off + 1))
        }
        2 => {
            let s = data.get(off..off + 2).ok_or_else(|| anyhow!("EOF at {off}"))?;
            Ok((store.then_some(GgufValue::U16(u16::from_le_bytes(s.try_into().unwrap()))), off + 2))
        }
        3 => {
            let s = data.get(off..off + 2).ok_or_else(|| anyhow!("EOF at {off}"))?;
            Ok((store.then_some(GgufValue::I16(i16::from_le_bytes(s.try_into().unwrap()))), off + 2))
        }
        4 => {
            let v = read_u32(data, off)?;
            Ok((store.then_some(GgufValue::U32(v)), off + 4))
        }
        5 => {
            let s = data.get(off..off + 4).ok_or_else(|| anyhow!("EOF at {off}"))?;
            Ok((store.then_some(GgufValue::I32(i32::from_le_bytes(s.try_into().unwrap()))), off + 4))
        }
        6 => {
            let s = data.get(off..off + 4).ok_or_else(|| anyhow!("EOF at {off}"))?;
            Ok((store.then_some(GgufValue::F32(f32::from_le_bytes(s.try_into().unwrap()))), off + 4))
        }
        7 => {
            let b = *data.get(off).ok_or_else(|| anyhow!("EOF at {off}"))?;
            Ok((store.then_some(GgufValue::Bool(b != 0)), off + 1))
        }
        8 => {
            let len = read_u64(data, off)? as usize;
            let start = off + 8;
            let end = start.checked_add(len).ok_or_else(|| anyhow!("String overflow"))?;
            if end > data.len() {
                bail!("Unexpected EOF reading string at {off}");
            }
            if store {
                let s = String::from_utf8_lossy(&data[start..end]).into_owned();
                Ok((Some(GgufValue::String(s)), end))
            } else {
                Ok((None, end))
            }
        }
        10 => {
            let v = read_u64(data, off)?;
            Ok((store.then_some(GgufValue::U64(v)), off + 8))
        }
        11 => {
            let s = data.get(off..off + 8).ok_or_else(|| anyhow!("EOF at {off}"))?;
            Ok((store.then_some(GgufValue::I64(i64::from_le_bytes(s.try_into().unwrap()))), off + 8))
        }
        12 => {
            let s = data.get(off..off + 8).ok_or_else(|| anyhow!("EOF at {off}"))?;
            Ok((store.then_some(GgufValue::F64(f64::from_le_bytes(s.try_into().unwrap()))), off + 8))
        }
        9 => {
            let et = read_u32(data, off)?;
            let n = read_u64(data, off + 4)? as usize;
            let mut cur = off + 12;
            if !store {
                if let Some(sz) = scalar_size(et) {
                    let skip = sz.checked_mul(n).ok_or_else(|| anyhow!("Array skip overflow"))?;
                    let end = cur.checked_add(skip).ok_or_else(|| anyhow!("Array EOF overflow"))?;
                    if end > data.len() {
                        bail!("Unexpected EOF skipping array at {off}");
                    }
                    return Ok((None, end));
                }
            }
            let mut vals = if store { Vec::with_capacity(n) } else { Vec::new() };
            for _ in 0..n {
                let (v, next_off) = read_val(data, cur, et, store)?;
                cur = next_off;
                if let Some(item) = v {
                    vals.push(item);
                }
            }
            Ok((store.then_some(GgufValue::Array(vals)), cur))
        }
        _ => bail!("Unknown GGUF value type {vt}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn test_gguf_v3_parse_and_skip_tokenizer() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&1u64.to_le_bytes()); // n_tensors
        buf.extend_from_slice(&2u64.to_le_bytes()); // n_kv

        // KV 1: tokenizer.ggml.tokens (skipped)
        write_gguf_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes()); // Array
        buf.extend_from_slice(&8u32.to_le_bytes()); // String
        buf.extend_from_slice(&2u64.to_le_bytes());
        write_gguf_str(&mut buf, "hi");
        write_gguf_str(&mut buf, "lo");

        // KV 2: qwen4exp.ple.layer_multipliers (kept)
        write_gguf_str(&mut buf, "qwen4exp.ple.layer_multipliers");
        buf.extend_from_slice(&9u32.to_le_bytes()); // Array
        buf.extend_from_slice(&5u32.to_le_bytes()); // I32
        buf.extend_from_slice(&3u64.to_le_bytes());
        for v in [1i32, 2, 3] {
            buf.extend_from_slice(&v.to_le_bytes());
        }

        // Tensor 0: dims (ne0=4, ne1=2) -> C shape [2, 4], F32
        write_gguf_str(&mut buf, "w.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&GGML_F32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        // Align to 32
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        let payload: Vec<f32> = (0..8).map(|i| i as f32).collect();
        for f in &payload {
            buf.extend_from_slice(&f.to_le_bytes());
        }

        let tmp = std::env::temp_dir().join("zako_pack_test.gguf");
        {
            let mut f = File::create(&tmp).unwrap();
            f.write_all(&buf).unwrap();
        }
        let r = GgufReader::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(r.version, 3);
        assert!(!r.kv.contains_key("tokenizer.ggml.tokens"));
        assert_eq!(r.kv_i64_vec("qwen4exp.ple.layer_multipliers").unwrap(), vec![1, 2, 3]);
        let t = r.tensor("w.weight").unwrap();
        assert_eq!(t.dims, vec![4, 2]);
        assert_eq!(t.c_shape(), vec![2, 4]);
        assert_eq!(t.nbytes, 32);
        let raw = r.tensor_bytes("w.weight").unwrap();
        assert_eq!(f32::from_le_bytes(raw[4..8].try_into().unwrap()), 1.0);
    }
}
