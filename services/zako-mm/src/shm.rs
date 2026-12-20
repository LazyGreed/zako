//! ZKVI POSIX shared memory (`/dev/shm/zako_vis_<rid>`) serializer, reader, and RAII handle.

use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::{MmError, Result};
use crate::vision::{f32_to_bf16_rne, ProcessedImage, GEMMA4_PATCH_DIM};

/// 4-byte binary magic header for Zako Vision SHM payloads.
pub const ZKVI_MAGIC: [u8; 4] = *b"ZKVI";
/// Current ZKVI wire format version.
pub const ZKVI_VERSION: u32 = 1;
/// Patch payload flag: little-endian IEEE-754 FP32 (`4 * P * 768` bytes).
pub const ZKVI_FLAG_FP32: u32 = 0;
/// Patch payload flag: little-endian BF16 (`2 * P * 768` bytes).
pub const ZKVI_FLAG_BF16: u32 = 1;
/// Fixed header size in bytes (`magic + version + num_images + total_patches + patch_dim + flags`).
pub const ZKVI_HEADER_SIZE: usize = 24;
/// Per-image grid descriptor size in bytes (`grid_h + grid_w + n_patches + n_soft_tokens`).
pub const ZKVI_IMAGE_ENTRY_SIZE: usize = 16;

/// Default POSIX shared-memory directory.
pub const SHM_DIR: &str = "/dev/shm";
/// Required prefix for vision SHM filenames.
pub const SHM_PREFIX: &str = "zako_vis_";

static SHM_SEQ: AtomicU64 = AtomicU64::new(1);

/// Grid metadata entry parsed from a ZKVI file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZkviGridEntry {
    pub grid_h: u32,
    pub grid_w: u32,
    pub n_patches: u32,
    pub n_soft_tokens: u32,
}

/// Parsed ZKVI payload returned by [`read_vision_shm`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedVisionShm {
    pub magic: [u8; 4],
    pub version: u32,
    pub n_images: u32,
    pub total_patches: u32,
    pub patch_dim: u32,
    pub flags: u32,
    pub grids: Vec<ZkviGridEntry>,
    pub coords_i32_bytes: Vec<u8>,
    pub patches_bytes: Vec<u8>,
}

/// RAII handle to a `/dev/shm/zako_vis_<rid>` binary vision payload.
///
/// Unlinks the backing file idempotently on [`Drop`] (or explicit [`VisionShmHandle::unlink`]).
#[derive(Debug)]
pub struct VisionShmHandle {
    pub shm_name: String,
    pub shm_path: PathBuf,
    pub n_images: u32,
    pub total_patches: u32,
    pub soft_token_counts: Vec<u32>,
    pub byte_size: usize,
    pub flags: u32,
    unlinked: AtomicBool,
}

impl VisionShmHandle {
    /// Idempotently remove the SHM file if it still exists.
    pub fn unlink(&self) -> bool {
        if self.unlinked.swap(true, Ordering::AcqRel) {
            return false;
        }
        fs::remove_file(&self.shm_path).is_ok()
    }
}

impl Drop for VisionShmHandle {
    fn drop(&mut self) {
        let _ = self.unlink();
    }
}

/// Validate `^zako_vis_[A-Za-z0-9_-]{4,64}$`.
pub fn is_safe_shm_name(name: &str) -> bool {
    let Some(suffix) = name.strip_prefix(SHM_PREFIX) else {
        return false;
    };
    let len = suffix.len();
    (4..=64).contains(&len)
        && suffix
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Safely unlink `<shm_dir>/<shm_name>` if valid and present.
pub fn unlink_vision_shm(shm_name: &str, shm_dir: impl AsRef<Path>) -> bool {
    let clean = shm_name.trim();
    if !is_safe_shm_name(clean) {
        return false;
    }
    fs::remove_file(shm_dir.as_ref().join(clean)).is_ok()
}

fn sanitize_or_generate_rid(request_id: Option<&str>) -> String {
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
    let seq = SHM_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{:08x}{:04x}{:04x}", (nanos ^ (pid << 16)) as u32, (pid & 0xFFFF) as u16, (seq & 0xFFFF) as u16)
}

/// Serialize preprocessed Gemma 4 images into an exact `ZKVI` byte buffer.
///
/// Layout:
/// - 24B header (`<4sIIIII`: magic, version, n_images, total_patches, patch_dim, flags)
/// - `16 * n_images` B grid table (`<IIII`: grid_h, grid_w, n_patches, n_soft_tokens)
/// - `8 * total_patches` B coords (`<ii`: row, col)
/// - `4 * total_patches * patch_dim` B FP32 patches (`flags=0`) OR
///   `2 * total_patches * patch_dim` B BF16 patches (`flags=1`)
pub fn serialize_zkvi_bytes(
    processed_images: &[ProcessedImage],
    patch_dim: u32,
    flags: u32,
) -> Result<Vec<u8>> {
    let refs: Vec<&ProcessedImage> = processed_images.iter().collect();
    serialize_zkvi_bytes_refs(&refs, patch_dim, flags)
}

/// Zero-copy variant of [`serialize_zkvi_bytes`] accepting `&[&ProcessedImage]`
/// (e.g., `Arc<ProcessedImage>` cache hits without cloning patch buffers).
pub fn serialize_zkvi_bytes_refs(
    processed_images: &[&ProcessedImage],
    patch_dim: u32,
    flags: u32,
) -> Result<Vec<u8>> {
    if processed_images.is_empty() {
        return Err(MmError::invalid_image_data(
            "No images to serialize to vision SHM",
        ));
    }
    if flags != ZKVI_FLAG_FP32 && flags != ZKVI_FLAG_BF16 {
        return Err(MmError::invalid_image_data(format!(
            "Unsupported ZKVI flags: {flags} (expected 0=FP32 or 1=BF16)"
        )));
    }

    let n_images = u32::try_from(processed_images.len())
        .map_err(|_| MmError::invalid_image_data("Image count overflow"))?;
    let mut total_patches: u32 = 0;
    for img in processed_images {
        if img.patch_dim != patch_dim {
            return Err(MmError::invalid_image_data(format!(
                "Image patch_dim {} does not match header patch_dim {patch_dim}",
                img.patch_dim
            )));
        }
        total_patches = total_patches
            .checked_add(img.n_patches)
            .ok_or_else(|| MmError::invalid_image_data("Total patch count overflow"))?;
    }

    let is_bf16 = (flags & ZKVI_FLAG_BF16) != 0;
    let elem_bytes: usize = if is_bf16 { 2 } else { 4 };
    let total_size = ZKVI_HEADER_SIZE
        + (n_images as usize) * ZKVI_IMAGE_ENTRY_SIZE
        + (total_patches as usize) * 8
        + (total_patches as usize) * (patch_dim as usize) * elem_bytes;

    let mut buf = Vec::with_capacity(total_size);

    // 24-byte header
    buf.extend_from_slice(&ZKVI_MAGIC);
    buf.extend_from_slice(&ZKVI_VERSION.to_le_bytes());
    buf.extend_from_slice(&n_images.to_le_bytes());
    buf.extend_from_slice(&total_patches.to_le_bytes());
    buf.extend_from_slice(&patch_dim.to_le_bytes());
    buf.extend_from_slice(&flags.to_le_bytes());

    // 16B/image grid table
    for img in processed_images {
        buf.extend_from_slice(&img.grid_h.to_le_bytes());
        buf.extend_from_slice(&img.grid_w.to_le_bytes());
        buf.extend_from_slice(&img.n_patches.to_le_bytes());
        buf.extend_from_slice(&img.n_soft_tokens.to_le_bytes());
    }

    // 8*P coords
    for img in processed_images {
        for &[row, col] in &img.coords_i32 {
            buf.extend_from_slice(&row.to_le_bytes());
            buf.extend_from_slice(&col.to_le_bytes());
        }
    }

    // Patches (FP32 or BF16)
    if is_bf16 {
        for img in processed_images {
            for &v in &img.patches_f32 {
                buf.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
            }
        }
    } else {
        for img in processed_images {
            for &v in &img.patches_f32 {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
    }

    debug_assert_eq!(buf.len(), total_size);
    Ok(buf)
}

/// Write preprocessed images as FP32 ZKVI payload to `/dev/shm/zako_vis_<rid>` (`0o600`).
pub fn write_vision_shm(
    processed_images: &[ProcessedImage],
    request_id: Option<&str>,
) -> Result<VisionShmHandle> {
    write_vision_shm_with(
        processed_images,
        request_id,
        Path::new(SHM_DIR),
        GEMMA4_PATCH_DIM,
        ZKVI_FLAG_FP32,
    )
}

/// Write preprocessed images as FP32 (`flags=0`) or BF16 (`flags=1`) ZKVI payload to `shm_dir`.
pub fn write_vision_shm_with(
    processed_images: &[ProcessedImage],
    request_id: Option<&str>,
    shm_dir: &Path,
    patch_dim: u32,
    flags: u32,
) -> Result<VisionShmHandle> {
    let refs: Vec<&ProcessedImage> = processed_images.iter().collect();
    write_vision_shm_refs(&refs, request_id, shm_dir, patch_dim, flags)
}

/// Zero-copy variant of [`write_vision_shm_with`] accepting `&[&ProcessedImage]`.
pub fn write_vision_shm_refs(
    processed_images: &[&ProcessedImage],
    request_id: Option<&str>,
    shm_dir: &Path,
    patch_dim: u32,
    flags: u32,
) -> Result<VisionShmHandle> {
    let payload = serialize_zkvi_bytes_refs(processed_images, patch_dim, flags)?;

    let rid = sanitize_or_generate_rid(request_id);
    let shm_name = format!("{SHM_PREFIX}{rid}");
    let shm_path = shm_dir.join(&shm_name);

    let write_res: std::io::Result<()> = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&shm_path)?;
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
        file.write_all(&payload)?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&shm_path);
        return Err(MmError::shm_io(format!(
            "Failed writing vision SHM {}: {err}",
            shm_path.display()
        )));
    }

    let n_images = processed_images.len() as u32;
    let total_patches: u32 = processed_images.iter().map(|i| i.n_patches).sum();
    let soft_token_counts: Vec<u32> = processed_images.iter().map(|i| i.n_soft_tokens).collect();

    Ok(VisionShmHandle {
        shm_name,
        shm_path,
        n_images,
        total_patches,
        soft_token_counts,
        byte_size: payload.len(),
        flags,
        unlinked: AtomicBool::new(false),
    })
}

/// Read and validate a `ZKVI` binary SHM file (supports both `flags=0` FP32 and `flags=1` BF16).
pub fn read_vision_shm(path_or_name: &str, shm_dir: impl AsRef<Path>) -> Result<ParsedVisionShm> {
    let shm_root = shm_dir.as_ref();
    let p = Path::new(path_or_name.trim());
    let full_path = if p.is_absolute() {
        let parent_ok = p.parent().is_some_and(|par| par == shm_root);
        let name_ok = p
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(is_safe_shm_name);
        if !parent_ok || !name_ok {
            return Err(MmError::shm_io(format!(
                "Unsafe absolute vision SHM path rejected: {}",
                p.display()
            )));
        }
        p.to_path_buf()
    } else {
        let clean = path_or_name.trim();
        if !is_safe_shm_name(clean) {
            return Err(MmError::shm_io(format!(
                "Unsafe vision SHM name rejected: {clean}"
            )));
        }
        shm_root.join(clean)
    };
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&full_path)
        .map_err(|e| {
            MmError::shm_io(format!("Failed opening vision SHM {}: {e}", full_path.display()))
        })?;
    let mut raw = Vec::new();
    file.read_to_end(&mut raw).map_err(|e| {
        MmError::shm_io(format!("Failed reading vision SHM {}: {e}", full_path.display()))
    })?;
    parse_zkvi_bytes(&raw)
}

/// Parse and validate raw `ZKVI` bytes.
pub fn parse_zkvi_bytes(raw: &[u8]) -> Result<ParsedVisionShm> {
    if raw.len() < ZKVI_HEADER_SIZE {
        return Err(MmError::shm_io("ZKVI payload truncated before header"));
    }
    let magic: [u8; 4] = raw[0..4].try_into().unwrap();
    if magic != ZKVI_MAGIC {
        return Err(MmError::shm_io(format!("Invalid ZKVI magic: {magic:?}")));
    }
    let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
    if version != ZKVI_VERSION {
        return Err(MmError::shm_io(format!(
            "Unsupported ZKVI version: {version}"
        )));
    }
    let n_images = u32::from_le_bytes(raw[8..12].try_into().unwrap());
    let total_patches = u32::from_le_bytes(raw[12..16].try_into().unwrap());
    let patch_dim = u32::from_le_bytes(raw[16..20].try_into().unwrap());
    let flags = u32::from_le_bytes(raw[20..24].try_into().unwrap());
    if flags & !ZKVI_FLAG_BF16 != 0 {
        return Err(MmError::shm_io(format!(
            "Unsupported ZKVI flags: 0x{flags:x}"
        )));
    }

    let mut offset = ZKVI_HEADER_SIZE;
    let grids_end = offset
        .checked_add((n_images as usize) * ZKVI_IMAGE_ENTRY_SIZE)
        .ok_or_else(|| MmError::shm_io("ZKVI grid table overflow"))?;
    if grids_end > raw.len() {
        return Err(MmError::shm_io("ZKVI payload truncated in grid table"));
    }

    let mut grids = Vec::with_capacity(n_images as usize);
    for _ in 0..n_images {
        let grid_h = u32::from_le_bytes(raw[offset..offset + 4].try_into().unwrap());
        let grid_w = u32::from_le_bytes(raw[offset + 4..offset + 8].try_into().unwrap());
        let n_patches = u32::from_le_bytes(raw[offset + 8..offset + 12].try_into().unwrap());
        let n_soft_tokens = u32::from_le_bytes(raw[offset + 12..offset + 16].try_into().unwrap());
        offset += ZKVI_IMAGE_ENTRY_SIZE;
        grids.push(ZkviGridEntry {
            grid_h,
            grid_w,
            n_patches,
            n_soft_tokens,
        });
    }

    let is_bf16 = (flags & ZKVI_FLAG_BF16) != 0;
    let elem_bytes: usize = if is_bf16 { 2 } else { 4 };
    let coords_nbytes = (total_patches as usize)
        .checked_mul(8)
        .ok_or_else(|| MmError::shm_io("ZKVI coords byte size overflow"))?;
    let patches_nbytes = (total_patches as usize)
        .checked_mul(patch_dim as usize)
        .and_then(|v| v.checked_mul(elem_bytes))
        .ok_or_else(|| MmError::shm_io("ZKVI patches byte size overflow"))?;
    let expected_total = offset
        .checked_add(coords_nbytes)
        .and_then(|v| v.checked_add(patches_nbytes))
        .ok_or_else(|| MmError::shm_io("ZKVI total byte size overflow"))?;
    if raw.len() != expected_total {
        return Err(MmError::shm_io(format!(
            "ZKVI byte size mismatch: got {}, expected {expected_total}",
            raw.len()
        )));
    }

    let coords_i32_bytes = raw[offset..offset + coords_nbytes].to_vec();
    let patches_bytes = raw[offset + coords_nbytes..expected_total].to_vec();

    Ok(ParsedVisionShm {
        magic,
        version,
        n_images,
        total_patches,
        patch_dim,
        flags,
        grids,
        coords_i32_bytes,
        patches_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::preprocess_gemma4_image;
    use image::{ImageFormat, Rgb, RgbImage};
    use std::io::Cursor;

    fn make_png(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
        let img = RgbImage::from_pixel(w, h, Rgb(rgb));
        let mut buf = Cursor::new(Vec::new());
        img.write_to(&mut buf, ImageFormat::Png).unwrap();
        buf.into_inner()
    }

    #[test]
    fn shm_roundtrip_fp32_permissions_and_raii_drop() {
        let proc_img = preprocess_gemma4_image(&make_png(96, 48, [255, 0, 128])).unwrap();
        let path_clone;
        {
            let handle = write_vision_shm(&[proc_img.clone()], Some("rust_unit_fp32")).unwrap();
            path_clone = handle.shm_path.clone();
            assert!(handle.shm_name.starts_with(SHM_PREFIX));
            assert!(handle.shm_path.exists());
            let mode = fs::metadata(&handle.shm_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);

            let parsed = read_vision_shm(&handle.shm_name, SHM_DIR).unwrap();
            assert_eq!(parsed.magic, ZKVI_MAGIC);
            assert_eq!(parsed.version, 1);
            assert_eq!(parsed.n_images, 1);
            assert_eq!(parsed.total_patches, proc_img.n_patches);
            assert_eq!(parsed.patch_dim, 768);
            assert_eq!(parsed.flags, ZKVI_FLAG_FP32);
            assert_eq!(parsed.coords_i32_bytes.len(), proc_img.n_patches as usize * 8);
            assert_eq!(
                parsed.patches_bytes.len(),
                proc_img.n_patches as usize * 768 * 4
            );
            // Idempotent unlink
            assert!(handle.unlink());
            assert!(!handle.unlink());
        }
        assert!(!path_clone.exists());
    }

    #[test]
    fn shm_roundtrip_bf16_flags_1() {
        let proc_img = preprocess_gemma4_image(&make_png(48, 48, [255, 0, 0])).unwrap();
        let handle = write_vision_shm_with(
            &[proc_img.clone()],
            Some("rust_unit_bf16"),
            Path::new(SHM_DIR),
            GEMMA4_PATCH_DIM,
            ZKVI_FLAG_BF16,
        )
        .unwrap();
        let parsed = read_vision_shm(&handle.shm_name, SHM_DIR).unwrap();
        assert_eq!(parsed.flags, ZKVI_FLAG_BF16);
        assert_eq!(
            parsed.patches_bytes.len(),
            proc_img.n_patches as usize * 768 * 2
        );
        // R=1.0 -> 0x3F80, G=0.0 -> 0x0000
        let r0 = u16::from_le_bytes([parsed.patches_bytes[0], parsed.patches_bytes[1]]);
        let g0 = u16::from_le_bytes([parsed.patches_bytes[2], parsed.patches_bytes[3]]);
        assert_eq!(r0, 0x3F80);
        assert_eq!(g0, 0x0000);
        drop(handle);
        assert!(!Path::new("/dev/shm/zako_vis_rust_unit_bf16").exists());
    }

    #[test]
    fn safe_shm_name_rejects_traversal() {
        assert!(is_safe_shm_name("zako_vis_abcd1234"));
        assert!(!is_safe_shm_name("zako_vis_../etc/passwd"));
        assert!(!is_safe_shm_name("other_abcd1234"));
        assert!(!is_safe_shm_name("zako_vis_ab"));
    }

    #[test]
    fn shm_roundtrip_multi_image() {
        let p1 = preprocess_gemma4_image(&make_png(48, 48, [10, 20, 30])).unwrap();
        let p2 = preprocess_gemma4_image(&make_png(96, 48, [200, 100, 50])).unwrap();
        let handle = write_vision_shm(&[p1.clone(), p2.clone()], Some("rust_unit_multi")).unwrap();
        let parsed = read_vision_shm(&handle.shm_name, SHM_DIR).unwrap();
        assert_eq!(parsed.n_images, 2);
        assert_eq!(parsed.total_patches, p1.n_patches + p2.n_patches);
        assert_eq!(parsed.grids.len(), 2);
        assert_eq!(parsed.grids[0].n_soft_tokens, 256);
        assert_eq!(parsed.grids[1].n_soft_tokens, 253);
        drop(handle);
        assert!(!Path::new("/dev/shm/zako_vis_rust_unit_multi").exists());
    }
}
