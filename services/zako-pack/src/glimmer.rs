use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::format::{
    evict_page_cache, parse_entry, parse_header, FlatBinaryWriter, DTYPE_BF16, DTYPE_F16,
    DTYPE_F32, DTYPE_F8_E4M3, DTYPE_I64, DTYPE_U8, ENTRY_SIZE, GLAS_MAGIC, GLVIS_MAGIC, GLFP4_MAGIC,
    HEADER_SIZE,
};

struct ShardEntry {
    dtype: u32,
    shape: Vec<i64>,
    data_start: usize,
    data_end: usize,
    shard_idx: usize,
}

fn st_dtype_to_id(dtype: &str) -> Result<u32> {
    match dtype {
        "F32" => Ok(DTYPE_F32),
        "F16" => Ok(DTYPE_F16),
        "BF16" => Ok(DTYPE_BF16),
        "F8_E4M3" => Ok(DTYPE_F8_E4M3),
        "U8" => Ok(DTYPE_U8),
        "I64" => Ok(DTYPE_I64),
        other => bail!("unsupported safetensors dtype: {other}"),
    }
}

fn parse_safetensors_header(path: &Path) -> Result<(usize, BTreeMap<String, (u32, Vec<i64>, usize, usize)>)> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mmap = unsafe { Mmap::map(&f) }.with_context(|| format!("mmap {}", path.display()))?;
    if mmap.len() < 8 {
        bail!("truncated safetensors header in {}", path.display());
    }
    let hlen = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
    let body_start = 8usize
        .checked_add(hlen)
        .ok_or_else(|| anyhow!("header length overflow in {}", path.display()))?;
    if body_start > mmap.len() {
        bail!("header extends past EOF in {}", path.display());
    }
    let json_val: Value = serde_json::from_slice(&mmap[8..body_start])
        .with_context(|| format!("parse JSON header in {}", path.display()))?;
    let obj = json_val
        .as_object()
        .ok_or_else(|| anyhow!("safetensors header is not an object in {}", path.display()))?;

    let mut out = BTreeMap::new();
    for (name, meta) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype_str = meta
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("missing dtype for {name}"))?;
        let dtype = st_dtype_to_id(dtype_str)?;
        let shape: Vec<i64> = meta
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("missing shape for {name}"))?
            .iter()
            .map(|v| v.as_i64().ok_or_else(|| anyhow!("non-int dim in {name}")))
            .collect::<Result<Vec<_>>>()?;
        let offsets = meta
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("missing data_offsets for {name}"))?;
        if offsets.len() != 2 {
            bail!("bad data_offsets len for {name}");
        }
        let rel_start = offsets[0]
            .as_u64()
            .ok_or_else(|| anyhow!("bad start offset for {name}"))? as usize;
        let rel_end = offsets[1]
            .as_u64()
            .ok_or_else(|| anyhow!("bad end offset for {name}"))? as usize;
        let abs_start = body_start
            .checked_add(rel_start)
            .ok_or_else(|| anyhow!("data start overflow for {name}"))?;
        let abs_end = body_start
            .checked_add(rel_end)
            .ok_or_else(|| anyhow!("data end overflow for {name}"))?;
        if abs_end > mmap.len() || abs_end < abs_start {
            bail!("out-of-bounds offsets for {name} in {}", path.display());
        }
        out.insert(name.clone(), (dtype, shape, abs_start, abs_end));
    }
    Ok((body_start, out))
}

fn collect_shards(src_dir: &Path) -> Result<Vec<PathBuf>> {
    let mut shards = Vec::new();
    for entry in fs::read_dir(src_dir).with_context(|| format!("readdir {}", src_dir.display()))? {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            shards.push(path);
        }
    }
    shards.sort();
    if shards.is_empty() {
        bail!("no .safetensors files found in {}", src_dir.display());
    }
    Ok(shards)
}

fn normalize_scalar_shape(shape: &[i64]) -> Vec<i64> {
    if shape.is_empty() {
        vec![1]
    } else {
        shape.to_vec()
    }
}

fn pack_glimmer_filtered<F>(
    src_dir: &Path,
    out_path: &Path,
    magic: u64,
    label: &str,
    keep: F,
) -> Result<()>
where
    F: Fn(&str) -> bool,
{
    let t0 = Instant::now();
    let shards = collect_shards(src_dir)?;
    let mut index: BTreeMap<String, ShardEntry> = BTreeMap::new();

    for (shard_idx, shard_path) in shards.iter().enumerate() {
        let (_hdr_end, tensors) = parse_safetensors_header(shard_path)?;
        for (name, (dtype, shape, data_start, data_end)) in tensors {
            if !keep(&name) {
                continue;
            }
            if index.contains_key(&name) {
                bail!("duplicate tensor {name} across shards");
            }
            index.insert(
                name,
                ShardEntry {
                    dtype,
                    shape: normalize_scalar_shape(&shape),
                    data_start,
                    data_end,
                    shard_idx,
                },
            );
        }
    }

    if index.is_empty() {
        bail!("no matching tensors found for {label} in {}", src_dir.display());
    }

    let num_tensors = index.len();
    eprintln!(
        "[zako-pack] {label}: packing {num_tensors} tensors from {} shard(s) -> {}",
        shards.len(),
        out_path.display()
    );

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = out_path.with_extension(format!(
        "{}.tmp",
        out_path.extension().and_then(|e| e.to_str()).unwrap_or("bin")
    ));
    let mut writer = FlatBinaryWriter::new_gemma4(&tmp_path, magic, num_tensors, Vec::new())?;

    // Group writes by shard so each shard is mmapped & evicted once.
    for (shard_idx, shard_path) in shards.iter().enumerate() {
        let shard_items: Vec<(&String, &ShardEntry)> = index
            .iter()
            .filter(|(_, e)| e.shard_idx == shard_idx)
            .collect();
        if shard_items.is_empty() {
            continue;
        }
        let f = File::open(shard_path)?;
        let mmap = unsafe { Mmap::map(&f) }?;
        for (name, entry) in shard_items {
            let slice = &mmap[entry.data_start..entry.data_end];
            writer.add_bytes(name, slice, entry.dtype, entry.shape.clone())?;
        }
        drop(mmap);
        evict_page_cache(shard_path, false);
    }

    let (written_count, total_bytes) = writer.finalize()?;
    if written_count != num_tensors {
        bail!("written tensor count mismatch: {written_count} != {num_tensors}");
    }
    fs::rename(&tmp_path, out_path)?;
    evict_page_cache(out_path, true);

    eprintln!(
        "[zako-pack] {label}: wrote {written_count} tensors ({:.2} GiB) in {:.2}s",
        total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Pack Muse Glimmer 1.5 text backbone (`model.language_model.*` + `lm_head.*`) -> `.glfp4`.
pub fn pack_glimmer_nvfp4(src_dir: &Path, out_path: &Path) -> Result<()> {
    pack_glimmer_filtered(src_dir, out_path, GLFP4_MAGIC, "glimmer-nvfp4", |name| {
        name.starts_with("model.language_model.") || name.starts_with("lm_head.")
    })
}

/// Pack Muse Glimmer 1.5 DFlash-2 assistant drafter -> `.glas`.
pub fn pack_glimmer_assistant(src_dir: &Path, out_path: &Path) -> Result<()> {
    pack_glimmer_filtered(src_dir, out_path, GLAS_MAGIC, "glimmer-assistant", |_| true)
}

/// Quick structural check for `.glfp4` / `.glas` packed files.
pub fn verify_glimmer_file(packed_path: &Path) -> Result<()> {
    let f = File::open(packed_path)?;
    let mmap = unsafe { Mmap::map(&f) }?;
    let (magic, version, count, data_offset, total_size) = parse_header(&mmap)?;
    if magic != GLFP4_MAGIC && magic != GLAS_MAGIC && magic != GLVIS_MAGIC {
        bail!("unexpected magic: 0x{magic:016x}");
    }
    if total_size as usize != mmap.len() {
        bail!("size mismatch: header={total_size} actual={}", mmap.len());
    }
    if data_offset % 64 != 0 || total_size % 64 != 0 {
        bail!("alignment error: data_offset={data_offset} total_size={total_size}");
    }
    let table_start = HEADER_SIZE;
    let table_end = table_start + (count as usize) * ENTRY_SIZE;
    if table_end > data_offset as usize || table_end > mmap.len() {
        bail!("corrupt entry table bounds in {}", packed_path.display());
    }
    for i in 0..(count as usize) {
        let entry_bytes = &mmap[table_start + i * ENTRY_SIZE..table_start + (i + 1) * ENTRY_SIZE];
        let e = parse_entry(entry_bytes)?;
        if e.offset < data_offset || e.offset % 64 != 0 {
            bail!("tensor {} invalid offset {}", e.name, e.offset);
        }
        let end = (e.offset as usize).saturating_add(e.nbytes as usize);
        if end > mmap.len() {
            bail!("tensor {} extends past EOF", e.name);
        }
    }
    eprintln!(
        "[zako-pack] verified {}: version={version} tensors={count} data_offset={data_offset} size={:.2} GiB",
        packed_path.display(),
        mmap.len() as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    Ok(())
}

#[inline]
fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let mant = (b & 0x07) as u32;
    if exp == 15 && mant == 7 {
        return 0.0;
    }
    if exp == 0 {
        sign * (mant as f32 / 8.0) * 2.0f32.powi(-6)
    } else {
        sign * (1.0 + mant as f32 / 8.0) * 2.0f32.powi(exp - 7)
    }
}

#[inline]
fn e2m1_to_f32(n: u8) -> f32 {
    const LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    LUT[(n & 0x0F) as usize]
}

#[inline]
fn f32_to_bf16_u16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Pack Muse Glimmer 1.5 vision stack (`model.vision_*`) -> `.glvis` (all weights dequantized to BF16).
pub fn pack_glimmer_vision(src_dir: &Path, out_path: &Path) -> Result<()> {
    let t0 = Instant::now();
    let shards = collect_shards(src_dir)?;
    let mut index: BTreeMap<String, ShardEntry> = BTreeMap::new();
    let mut mmaps: Vec<Mmap> = Vec::with_capacity(shards.len());

    for (shard_idx, shard_path) in shards.iter().enumerate() {
        let (_body, map) = parse_safetensors_header(shard_path)?;
        for (name, (dtype, shape, data_start, data_end)) in map {
            if name.starts_with("model.vision") {
                index.insert(
                    name,
                    ShardEntry {
                        dtype,
                        shape,
                        data_start,
                        data_end,
                        shard_idx,
                    },
                );
            }
        }
        let f = File::open(shard_path)?;
        mmaps.push(unsafe { Mmap::map(&f) }?);
    }

    let out_names: Vec<String> = index
        .keys()
        .filter(|k| {
            !k.ends_with(".weight_scale_inv")
                && !k.ends_with(".weight_scale")
                && !k.ends_with(".weight_scale_2")
        })
        .cloned()
        .collect();

    if out_names.is_empty() {
        bail!("no model.vision* tensors found in {}", src_dir.display());
    }

    let tmp_path = out_path.with_extension("glvis.tmp");
    let mut writer = FlatBinaryWriter::new_gemma4(&tmp_path, GLVIS_MAGIC, out_names.len(), Vec::new())?;

    for name in &out_names {
        let entry = &index[name];
        let raw = &mmaps[entry.shard_idx][entry.data_start..entry.data_end];
        match entry.dtype {
            DTYPE_BF16 => {
                writer.add_bytes(name, raw, DTYPE_BF16, normalize_scalar_shape(&entry.shape))?;
            }
            DTYPE_F8_E4M3 => {
                let sname = format!("{name}_scale_inv");
                let se = index
                    .get(&sname)
                    .ok_or_else(|| anyhow!("missing MXFP8 scale {sname}"))?;
                let sraw = &mmaps[se.shard_idx][se.data_start..se.data_end];
                let rows = entry.shape[0] as usize;
                let cols = entry.shape[1] as usize;
                let nblocks = cols / 32;
                let mut out_bytes = vec![0u8; rows * cols * 2];
                for r in 0..rows {
                    let wrow = &raw[r * cols..(r + 1) * cols];
                    let srow = &sraw[r * nblocks..(r + 1) * nblocks];
                    let orow = &mut out_bytes[r * cols * 2..(r + 1) * cols * 2];
                    for b in 0..nblocks {
                        let se_u8 = srow[b];
                        let sc = if se_u8 == 0 {
                            0.0f32
                        } else {
                            f32::from_bits((se_u8 as u32) << 23)
                        };
                        let base = b * 32;
                        for j in 0..32 {
                            let v = fp8_e4m3_to_f32(wrow[base + j]) * sc;
                            let u = f32_to_bf16_u16(v).to_le_bytes();
                            orow[(base + j) * 2] = u[0];
                            orow[(base + j) * 2 + 1] = u[1];
                        }
                    }
                }
                writer.add_bytes(name, &out_bytes, DTYPE_BF16, vec![rows as i64, cols as i64])?;
            }
            DTYPE_U8 => {
                let sname = format!("{name}_scale");
                let s2name = format!("{name}_scale_2");
                let se = index
                    .get(&sname)
                    .ok_or_else(|| anyhow!("missing NVFP4 scale {sname}"))?;
                let s2e = index
                    .get(&s2name)
                    .ok_or_else(|| anyhow!("missing NVFP4 scale2 {s2name}"))?;
                let sraw = &mmaps[se.shard_idx][se.data_start..se.data_end];
                let s2raw = &mmaps[s2e.shard_idx][s2e.data_start..s2e.data_end];
                let s2 = f32::from_le_bytes([s2raw[0], s2raw[1], s2raw[2], s2raw[3]]);
                let rows = entry.shape[0] as usize;
                let half_cols = entry.shape[1] as usize;
                let cols = half_cols * 2;
                let nblocks = cols / 16;
                let mut out_bytes = vec![0u8; rows * cols * 2];
                for r in 0..rows {
                    let wrow = &raw[r * half_cols..(r + 1) * half_cols];
                    let srow = &sraw[r * nblocks..(r + 1) * nblocks];
                    let orow = &mut out_bytes[r * cols * 2..(r + 1) * cols * 2];
                    for b in 0..nblocks {
                        let sc = fp8_e4m3_to_f32(srow[b]) * s2;
                        let base_byte = b * 8;
                        let base_col = b * 16;
                        for j in 0..8 {
                            let byte = wrow[base_byte + j];
                            let v0 = e2m1_to_f32(byte & 0x0F) * sc;
                            let v1 = e2m1_to_f32(byte >> 4) * sc;
                            let u0 = f32_to_bf16_u16(v0).to_le_bytes();
                            let u1 = f32_to_bf16_u16(v1).to_le_bytes();
                            let c0 = base_col + j * 2;
                            orow[c0 * 2] = u0[0];
                            orow[c0 * 2 + 1] = u0[1];
                            orow[(c0 + 1) * 2] = u1[0];
                            orow[(c0 + 1) * 2 + 1] = u1[1];
                        }
                    }
                }
                writer.add_bytes(name, &out_bytes, DTYPE_BF16, vec![rows as i64, cols as i64])?;
            }
            other => bail!("unsupported vision tensor dtype {other} for {name}"),
        }
    }

    let (written_count, total_bytes) = writer.finalize()?;
    fs::rename(&tmp_path, out_path)?;
    evict_page_cache(out_path, true);
    eprintln!(
        "[zako-pack] glimmer-vision: wrote {written_count} BF16 tensors ({:.2} GiB) in {:.2}s",
        total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
