use anyhow::{anyhow, bail, Context, Result};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::os::unix::io::{AsRawFd, RawFd};
use std::path::Path;

pub const G4FP4_MAGIC: u64 = u64::from_le_bytes(*b"ZKG4FP41");
pub const G4AS_MAGIC: u64 = u64::from_le_bytes(*b"ZKG4AS01");
pub const G4VIS_MAGIC: u64 = u64::from_le_bytes(*b"ZKG4VIS1");
pub const GLFP4_MAGIC: u64 = u64::from_le_bytes(*b"ZKGLFP41");
pub const GLAS_MAGIC: u64 = u64::from_le_bytes(*b"ZKGLAS01");
pub const GLVIS_MAGIC: u64 = u64::from_le_bytes(*b"ZKGLVIS1");
pub const Q4IQ_MAGIC: u64 = u64::from_le_bytes(*b"NCNQ4IQ1");

pub const FORMAT_VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 32;
pub const ENTRY_SIZE: usize = 184;
pub const VIS_META_SIZE: usize = 64;
pub const VIS_META_MAGIC: [u8; 4] = *b"VCFG";
pub const Q4IQ_HEADER_RESERVE: usize = 512 * 1024; // 524288

pub const DTYPE_F32: u32 = 0;
pub const DTYPE_F16: u32 = 1;
pub const DTYPE_BF16: u32 = 2;
pub const DTYPE_F8_E4M3: u32 = 3;
pub const DTYPE_U8: u32 = 4;
pub const DTYPE_I64: u32 = 5;

const WRITE_BUF_CAP: usize = 8 * 1024 * 1024;

#[inline]
pub const fn align64(x: usize) -> usize {
    (x + 63) & !63
}

#[inline]
pub const fn align64_u64(x: u64) -> u64 {
    (x + 63) & !63
}

pub fn dtype_name(dtype_id: u32) -> Option<&'static str> {
    match dtype_id {
        DTYPE_F32 => Some("F32"),
        DTYPE_F16 => Some("F16"),
        DTYPE_BF16 => Some("BF16"),
        DTYPE_F8_E4M3 => Some("F8_E4M3"),
        DTYPE_U8 => Some("U8"),
        DTYPE_I64 => Some("I64"),
        _ => None,
    }
}

pub fn dtype_elem_size(dtype_id: u32) -> Option<usize> {
    match dtype_id {
        DTYPE_F32 => Some(4),
        DTYPE_F16 => Some(2),
        DTYPE_BF16 => Some(2),
        DTYPE_F8_E4M3 => Some(1),
        DTYPE_U8 => Some(1),
        DTYPE_I64 => Some(8),
        _ => None,
    }
}

pub fn fadvise_dontneed(fd: RawFd) {
    #[cfg(target_os = "linux")]
    unsafe {
        let _ = libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = fd;
}

pub fn madvise_dontneed(ptr: *const u8, len: usize) {
    #[cfg(target_os = "linux")]
    if len > 0 && !ptr.is_null() {
        unsafe {
            let page = libc::sysconf(libc::_SC_PAGESIZE) as usize;
            if page > 0 {
                let start = (ptr as usize) & !(page - 1);
                let end = ((ptr as usize) + len + page - 1) & !(page - 1);
                let aligned_len = end.saturating_sub(start);
                if aligned_len > 0 {
                    let _ = libc::madvise(start as *mut libc::c_void, aligned_len, libc::MADV_DONTNEED);
                }
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptr, len);
    }
}

pub fn evict_page_cache(path: &Path, is_output: bool) {
    if path.is_dir() {
        return;
    }
    let file_res = if is_output {
        OpenOptions::new().read(true).write(true).open(path)
    } else {
        File::open(path)
    };
    if let Ok(f) = file_res {
        if is_output {
            let _ = f.sync_all();
        }
        fadvise_dontneed(f.as_raw_fd());
    }
}

#[derive(Debug, Clone)]
pub struct TensorEntry {
    pub name: String,
    pub offset: u64,
    pub nbytes: u64,
    pub dtype: u32,
    pub shape: Vec<i64>,
}

#[derive(Debug, Clone, Copy)]
pub struct VisionMeta {
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_layers: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub patch_size: u32,
    pub pooling_kernel_size: u32,
    pub position_embedding_size: u32,
    pub proj_out_dim: u32,
    pub standardize: u32,
    pub image_token_id: u32,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub default_output_length: u32,
}

impl VisionMeta {
    pub fn to_bytes(&self) -> [u8; VIS_META_SIZE] {
        let mut buf = [0u8; VIS_META_SIZE];
        buf[0..4].copy_from_slice(&VIS_META_MAGIC);
        buf[4..8].copy_from_slice(&self.hidden_size.to_le_bytes());
        buf[8..12].copy_from_slice(&self.intermediate_size.to_le_bytes());
        buf[12..16].copy_from_slice(&self.num_layers.to_le_bytes());
        buf[16..20].copy_from_slice(&self.num_heads.to_le_bytes());
        buf[20..24].copy_from_slice(&self.head_dim.to_le_bytes());
        buf[24..28].copy_from_slice(&self.patch_size.to_le_bytes());
        buf[28..32].copy_from_slice(&self.pooling_kernel_size.to_le_bytes());
        buf[32..36].copy_from_slice(&self.position_embedding_size.to_le_bytes());
        buf[36..40].copy_from_slice(&self.proj_out_dim.to_le_bytes());
        buf[40..44].copy_from_slice(&self.standardize.to_le_bytes());
        buf[44..48].copy_from_slice(&self.image_token_id.to_le_bytes());
        buf[48..52].copy_from_slice(&self.rope_theta.to_le_bytes());
        buf[52..56].copy_from_slice(&self.rms_norm_eps.to_le_bytes());
        buf[56..60].copy_from_slice(&self.default_output_length.to_le_bytes());
        buf[60..64].copy_from_slice(&0u32.to_le_bytes());
        buf
    }
}

pub struct FlatBinaryWriter {
    magic: u64,
    expected_tensors: Option<usize>,
    extra_meta: Vec<u8>,
    data_offset: u64,
    pad_eof: bool,
    cur_off: u64,
    entries: Vec<TensorEntry>,
    out: BufWriter<File>,
}

impl FlatBinaryWriter {
    pub fn new_gemma4(
        out_path: &Path,
        magic: u64,
        expected_tensors: usize,
        extra_meta: Vec<u8>,
    ) -> Result<Self> {
        let data_offset = align64(HEADER_SIZE + expected_tensors * ENTRY_SIZE + extra_meta.len()) as u64;
        Self::new_inner(out_path, magic, Some(expected_tensors), extra_meta, data_offset, true)
    }

    pub fn new_q4iq(out_path: &Path) -> Result<Self> {
        Self::new_inner(
            out_path,
            Q4IQ_MAGIC,
            None,
            Vec::new(),
            Q4IQ_HEADER_RESERVE as u64,
            false,
        )
    }

    fn new_inner(
        out_path: &Path,
        magic: u64,
        expected_tensors: Option<usize>,
        extra_meta: Vec<u8>,
        data_offset: u64,
        pad_eof: bool,
    ) -> Result<Self> {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("create parent dir {}", parent.display()))?;
            }
        }
        let file = File::create(out_path)
            .with_context(|| format!("create output file {}", out_path.display()))?;
        let mut out = BufWriter::with_capacity(WRITE_BUF_CAP, file);
        write_zeros(&mut out, data_offset as usize)?;
        Ok(Self {
            magic,
            expected_tensors,
            extra_meta,
            data_offset,
            pad_eof,
            cur_off: data_offset,
            entries: Vec::with_capacity(expected_tensors.unwrap_or(1024)),
            out,
        })
    }

    pub fn cur_off(&self) -> u64 {
        self.cur_off
    }

    fn align_write_cursor(&mut self) -> Result<u64> {
        let aligned = align64_u64(self.cur_off);
        if aligned > self.cur_off {
            let pad = (aligned - self.cur_off) as usize;
            write_zeros(&mut self.out, pad)?;
            self.cur_off = aligned;
        }
        Ok(self.cur_off)
    }

    pub fn add_bytes(&mut self, name: &str, data: &[u8], dtype: u32, shape: Vec<i64>) -> Result<()> {
        self.add_chunks(name, &[data], dtype, shape)
    }

    pub fn add_chunks(
        &mut self,
        name: &str,
        chunks: &[&[u8]],
        dtype: u32,
        shape: Vec<i64>,
    ) -> Result<()> {
        let off = self.align_write_cursor()?;
        let mut written: u64 = 0;
        for ch in chunks {
            if !ch.is_empty() {
                self.out.write_all(ch)?;
                written += ch.len() as u64;
            }
        }
        self.cur_off = off + written;
        self.entries.push(TensorEntry {
            name: name.to_string(),
            offset: off,
            nbytes: written,
            dtype,
            shape,
        });
        Ok(())
    }

    pub fn add_streaming<F>(
        &mut self,
        name: &str,
        dtype: u32,
        shape: Vec<i64>,
        write_fn: F,
    ) -> Result<u64>
    where
        F: FnOnce(&mut dyn Write) -> Result<u64>,
    {
        let off = self.align_write_cursor()?;
        let written = write_fn(&mut self.out)?;
        self.cur_off = off + written;
        self.entries.push(TensorEntry {
            name: name.to_string(),
            offset: off,
            nbytes: written,
            dtype,
            shape,
        });
        Ok(written)
    }

    pub fn flush_and_evict(&mut self) -> Result<()> {
        self.out.flush()?;
        let file = self.out.get_ref();
        file.sync_all()?;
        fadvise_dontneed(file.as_raw_fd());
        Ok(())
    }

    pub fn finalize(mut self) -> Result<(usize, u64)> {
        let total_size = if self.pad_eof {
            self.align_write_cursor()?
        } else {
            self.cur_off
        };
        let n = self.entries.len();
        if let Some(exp) = self.expected_tensors {
            if n != exp {
                bail!("Expected {exp} tensors, wrote {n}");
            }
        }
        let hdr_needed = HEADER_SIZE + n * ENTRY_SIZE + self.extra_meta.len();
        if hdr_needed as u64 > self.data_offset {
            bail!(
                "Header overflow: needed {hdr_needed} bytes, data_offset is {}",
                self.data_offset
            );
        }

        self.out.flush()?;
        self.out.seek(SeekFrom::Start(0))?;

        let mut hdr = [0u8; HEADER_SIZE];
        hdr[0..8].copy_from_slice(&self.magic.to_le_bytes());
        hdr[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&(n as u32).to_le_bytes());
        hdr[16..24].copy_from_slice(&self.data_offset.to_le_bytes());
        hdr[24..32].copy_from_slice(&total_size.to_le_bytes());
        self.out.write_all(&hdr)?;

        let mut entry_buf = [0u8; ENTRY_SIZE];
        for e in &self.entries {
            let nb = e.name.as_bytes();
            if nb.len() >= 128 || !e.name.is_ascii() {
                bail!("Tensor name invalid or too long ({}): {}", nb.len(), e.name);
            }
            if e.shape.is_empty() || e.shape.len() > 4 {
                bail!("Unsupported ndim for {}: {:?}", e.name, e.shape);
            }
            entry_buf.fill(0);
            entry_buf[..nb.len()].copy_from_slice(nb);
            entry_buf[128..136].copy_from_slice(&e.offset.to_le_bytes());
            entry_buf[136..144].copy_from_slice(&e.nbytes.to_le_bytes());
            entry_buf[144..148].copy_from_slice(&e.dtype.to_le_bytes());
            entry_buf[148..152].copy_from_slice(&(e.shape.len() as u32).to_le_bytes());
            for (i, &dim) in e.shape.iter().take(4).enumerate() {
                let pos = 152 + i * 8;
                entry_buf[pos..pos + 8].copy_from_slice(&dim.to_le_bytes());
            }
            self.out.write_all(&entry_buf)?;
        }

        if !self.extra_meta.is_empty() {
            self.out.write_all(&self.extra_meta)?;
        }

        self.flush_and_evict()?;
        Ok((n, total_size))
    }
}

fn write_zeros<W: Write>(w: &mut W, mut count: usize) -> Result<()> {
    const ZEROS: [u8; 4096] = [0u8; 4096];
    while count > 0 {
        let step = count.min(ZEROS.len());
        w.write_all(&ZEROS[..step])?;
        count -= step;
    }
    Ok(())
}

pub fn parse_header(bytes: &[u8]) -> Result<(u64, u32, u32, u64, u64)> {
    if bytes.len() < HEADER_SIZE {
        return Err(anyhow!("Truncated header ({} bytes)", bytes.len()));
    }
    let magic = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let n_tensors = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let data_offset = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    let total_size = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
    Ok((magic, version, n_tensors, data_offset, total_size))
}

pub fn parse_entry(bytes: &[u8]) -> Result<TensorEntry> {
    if bytes.len() < ENTRY_SIZE {
        return Err(anyhow!("Truncated entry ({} bytes)", bytes.len()));
    }
    let raw_name = &bytes[0..128];
    let nul_pos = raw_name.iter().position(|&b| b == 0).unwrap_or(128);
    let name = std::str::from_utf8(&raw_name[..nul_pos])
        .context("non-UTF8 tensor name")?
        .to_string();
    let offset = u64::from_le_bytes(bytes[128..136].try_into().unwrap());
    let nbytes = u64::from_le_bytes(bytes[136..144].try_into().unwrap());
    let dtype = u32::from_le_bytes(bytes[144..148].try_into().unwrap());
    let ndim = u32::from_le_bytes(bytes[148..152].try_into().unwrap());
    if ndim == 0 || ndim > 4 {
        bail!("Invalid ndim {ndim} for {name}");
    }
    let mut shape = Vec::with_capacity(ndim as usize);
    for i in 0..ndim as usize {
        let pos = 152 + i * 8;
        shape.push(i64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap()));
    }
    Ok(TensorEntry {
        name,
        offset,
        nbytes,
        dtype,
        shape,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn test_align64() {
        assert_eq!(align64(0), 0);
        assert_eq!(align64(1), 64);
        assert_eq!(align64(64), 64);
        assert_eq!(align64(65), 128);
    }

    #[test]
    fn test_g4vis_header_and_vcfg() {
        let tmp = std::env::temp_dir().join("zako_pack_test_g4vis.bin");
        let meta = VisionMeta {
            hidden_size: 1152,
            intermediate_size: 4304,
            num_layers: 27,
            num_heads: 16,
            head_dim: 72,
            patch_size: 16,
            pooling_kernel_size: 3,
            position_embedding_size: 10240,
            proj_out_dim: 2816,
            standardize: 1,
            image_token_id: 258880,
            rope_theta: 100.0,
            rms_norm_eps: 1e-6,
            default_output_length: 280,
        };
        let meta_bytes = meta.to_bytes();
        assert_eq!(meta_bytes.len(), 64);
        assert_eq!(&meta_bytes[0..4], b"VCFG");

        let mut w = FlatBinaryWriter::new_gemma4(&tmp, G4VIS_MAGIC, 2, meta_bytes.to_vec()).unwrap();
        w.add_bytes("a", &[1u8; 10], DTYPE_U8, vec![10]).unwrap();
        w.add_bytes("b", &[2u8; 4], DTYPE_F32, vec![1]).unwrap();
        let (n, total) = w.finalize().unwrap();
        assert_eq!(n, 2);
        assert_eq!(total % 64, 0);

        let raw = fs::read(&tmp).unwrap();
        let _ = fs::remove_file(&tmp);
        assert_eq!(raw.len() as u64, total);
        let (magic, ver, nt, data_off, tot) = parse_header(&raw).unwrap();
        assert_eq!(magic, G4VIS_MAGIC);
        assert_eq!(ver, 1);
        assert_eq!(nt, 2);
        assert_eq!(data_off, align64(32 + 2 * 184 + 64) as u64);
        assert_eq!(tot, total);
        assert_eq!(&raw[32 + 2 * 184..32 + 2 * 184 + 64], &meta_bytes);
        let e0 = parse_entry(&raw[32..32 + 184]).unwrap();
        let e1 = parse_entry(&raw[32 + 184..32 + 368]).unwrap();
        assert_eq!(e0.name, "a");
        assert_eq!(e0.offset, data_off);
        assert_eq!(e0.nbytes, 10);
        assert_eq!(e1.name, "b");
        assert_eq!(e1.offset, data_off + 64);
        assert_eq!(e1.nbytes, 4);
    }

    #[test]
    fn test_q4iq_unpadded_eof_and_fixed_offset() {
        let tmp = std::env::temp_dir().join("zako_pack_test_q4iq.bin");
        let mut w = FlatBinaryWriter::new_q4iq(&tmp).unwrap();
        w.add_bytes("t0", &[7u8; 13], 0, vec![13]).unwrap();
        let (n, total) = w.finalize().unwrap();
        assert_eq!(n, 1);
        assert_eq!(total, Q4IQ_HEADER_RESERVE as u64 + 13);

        let raw = fs::read(&tmp).unwrap();
        let _ = fs::remove_file(&tmp);
        let (magic, ver, nt, data_off, tot) = parse_header(&raw).unwrap();
        assert_eq!(magic, Q4IQ_MAGIC);
        assert_eq!(ver, 1);
        assert_eq!(nt, 1);
        assert_eq!(data_off, 524288);
        assert_eq!(tot, 524288 + 13);
        assert_eq!(raw.len(), 524288 + 13);
    }
}
