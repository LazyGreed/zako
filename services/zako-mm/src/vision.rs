//! Gemma 4 vision preprocessing: grid geometry, SIMD Catmull-Rom resize, and single-pass O(P) patchify.

use std::time::Instant;

use fast_image_resize::images::Image;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use serde::{Deserialize, Serialize};

use crate::error::{MmError, Result};

/// Gemma 4 SigLIP patch edge size in pixels.
pub const GEMMA4_PATCH_SIZE: u32 = 16;
/// Spatial pooling kernel size (3x3 patches -> 1 soft token).
pub const GEMMA4_POOLING_KERNEL: u32 = 3;
/// Default upper bound on soft tokens per image.
pub const GEMMA4_MAX_SOFT_TOKENS: u32 = 280;
/// Flattened patch dimension (`16 * 16 * 3 = 768`).
pub const GEMMA4_PATCH_DIM: u32 = GEMMA4_PATCH_SIZE * GEMMA4_PATCH_SIZE * 3;

/// Compile-time 256-entry LUT matching `arr.astype(np.float32) * np.float32(1.0 / 255.0)` bit-for-bit.
pub const U8_TO_F32_LUT: [f32; 256] = {
    let mut lut = [0.0f32; 256];
    let inv = 1.0f32 / 255.0f32;
    let mut i = 0usize;
    while i < 256 {
        lut[i] = (i as f32) * inv;
        i += 1;
    }
    lut
};

/// Aspect-preserving Gemma 4 target grid dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gemma4Grid {
    pub target_h: u32,
    pub target_w: u32,
    pub grid_h: u32,
    pub grid_w: u32,
    pub n_soft_tokens: u32,
}

impl Gemma4Grid {
    #[inline]
    pub const fn n_patches(&self) -> u32 {
        self.grid_h * self.grid_w
    }
}

/// Nanosecond-resolution stage timings for `preprocess_gemma4_image`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionProfileNs {
    pub decode_ns: u64,
    pub resize_ns: u64,
    pub patchify_ns: u64,
    pub total_ns: u64,
}

/// Preprocessed Gemma 4 image ready for ZKVI SHM serialization.
#[derive(Debug, Clone, PartialEq)]
pub struct ProcessedImage {
    /// Flattened `[N_p, patch_dim]` FP32 patch values in `[0.0, 1.0]`.
    pub patches_f32: Vec<f32>,
    /// Row-major `(row, col)` patch coordinates `[N_p, 2]`.
    pub coords_i32: Vec<[i32; 2]>,
    pub grid_h: u32,
    pub grid_w: u32,
    pub n_patches: u32,
    pub n_soft_tokens: u32,
    pub patch_dim: u32,
    pub profile_ns: VisionProfileNs,
}

/// Round-to-nearest-even FP32 -> BF16 conversion matching `zako_gemma4_vision.cuh:f32_to_bf16_rne`.
#[inline]
pub fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7F80_0000) == 0x7F80_0000 && (bits & 0x007F_FFFF) != 0 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Compute aspect-preserving Gemma 4 grid using `f64::round_ties_even()` matching `multimodal.py:358-404`.
pub fn compute_gemma4_grid(orig_h: u32, orig_w: u32, max_soft_tokens: u32) -> Result<Gemma4Grid> {
    compute_gemma4_grid_with(
        orig_h,
        orig_w,
        GEMMA4_PATCH_SIZE,
        GEMMA4_POOLING_KERNEL,
        max_soft_tokens,
    )
}

/// Parameterized variant of [`compute_gemma4_grid`].
pub fn compute_gemma4_grid_with(
    orig_h: u32,
    orig_w: u32,
    patch_size: u32,
    pooling_kernel_size: u32,
    max_soft_tokens: u32,
) -> Result<Gemma4Grid> {
    if orig_h == 0 || orig_w == 0 {
        return Err(MmError::invalid_image_data(format!(
            "Invalid image dimensions: {orig_w}x{orig_h}"
        )));
    }
    if patch_size == 0 || pooling_kernel_size == 0 {
        return Err(MmError::invalid_image_data(
            "patch_size and pooling_kernel_size must be positive",
        ));
    }

    let unit = patch_size.saturating_mul(pooling_kernel_size);
    let max_cells = max_soft_tokens.max(1);

    let mut raw_ch = (orig_h as f64 / unit as f64).max(1.0);
    let mut raw_cw = (orig_w as f64 / unit as f64).max(1.0);
    if raw_ch * raw_cw > max_cells as f64 {
        let scale = (max_cells as f64 / (raw_ch * raw_cw)).sqrt();
        raw_ch *= scale;
        raw_cw *= scale;
    }

    let mut ch = (raw_ch.round_ties_even() as u32).max(1);
    let mut cw = (raw_cw.round_ties_even() as u32).max(1);

    while ch.saturating_mul(cw) > max_cells {
        if ch >= cw && ch > 1 {
            ch -= 1;
        } else if cw > 1 {
            cw -= 1;
        } else {
            break;
        }
    }

    let grid_h = ch * pooling_kernel_size;
    let grid_w = cw * pooling_kernel_size;
    let target_h = grid_h * patch_size;
    let target_w = grid_w * patch_size;

    Ok(Gemma4Grid {
        target_h,
        target_w,
        grid_h,
        grid_w,
        n_soft_tokens: ch * cw,
    })
}

/// Single-pass O(P) patchify of contiguous RGB8 buffer into `[N_p, patch_dim]` FP32 and `[N_p, 2]` coords.
pub fn patchify_rgb8(
    rgb: &[u8],
    grid: Gemma4Grid,
    patch_size: u32,
) -> Result<(Vec<f32>, Vec<[i32; 2]>)> {
    let target_h = grid.target_h as usize;
    let target_w = grid.target_w as usize;
    let expected_len = target_h
        .checked_mul(target_w)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| MmError::invalid_image_data("RGB buffer size overflow"))?;
    if rgb.len() != expected_len {
        return Err(MmError::invalid_image_data(format!(
            "RGB buffer length mismatch: got {}, expected {expected_len}",
            rgb.len()
        )));
    }

    let ps = patch_size as usize;
    let grid_h = grid.grid_h as usize;
    let grid_w = grid.grid_w as usize;
    let n_patches = grid_h * grid_w;
    let patch_dim = ps * ps * 3;
    let row_stride = target_w * 3;
    let p_stride = ps * 3;

    let mut patches_f32 = vec![0.0f32; n_patches * patch_dim];
    let mut coords_i32 = Vec::with_capacity(n_patches);

    let mut dst_off = 0usize;
    for r in 0..grid_h {
        let y0 = r * ps;
        for c in 0..grid_w {
            coords_i32.push([r as i32, c as i32]);
            let x0 = c * p_stride;
            for py in 0..ps {
                let src_start = (y0 + py) * row_stride + x0;
                let src_row = &rgb[src_start..src_start + p_stride];
                let dst_slice = &mut patches_f32[dst_off..dst_off + p_stride];
                for (dst_val, &px) in dst_slice.iter_mut().zip(src_row.iter()) {
                    *dst_val = U8_TO_F32_LUT[px as usize];
                }
                dst_off += p_stride;
            }
        }
    }

    Ok((patches_f32, coords_i32))
}

/// Preprocess raw image bytes (PNG/JPEG/WebP/GIF) for Gemma 4 vision encoder using defaults.
pub fn preprocess_gemma4_image(image_bytes: &[u8]) -> Result<ProcessedImage> {
    preprocess_gemma4_image_with(
        image_bytes,
        GEMMA4_PATCH_SIZE,
        GEMMA4_POOLING_KERNEL,
        GEMMA4_MAX_SOFT_TOKENS,
    )
}

/// Preprocess raw image bytes with custom patch/pooling/soft-token parameters.
pub fn preprocess_gemma4_image_with(
    image_bytes: &[u8],
    patch_size: u32,
    pooling_kernel_size: u32,
    max_soft_tokens: u32,
) -> Result<ProcessedImage> {
    if image_bytes.is_empty() {
        return Err(MmError::invalid_image_data("Image bytes cannot be empty"));
    }

    let t_total = Instant::now();

    let t_dec = Instant::now();
    let decoded = image::load_from_memory(image_bytes)
        .map_err(|e| MmError::invalid_image_data(format!("Failed to decode image: {e}")))?;
    let rgb_img = decoded.to_rgb8();
    let (orig_w, orig_h) = rgb_img.dimensions();
    let decode_ns = t_dec.elapsed().as_nanos() as u64;

    let grid = compute_gemma4_grid_with(
        orig_h,
        orig_w,
        patch_size,
        pooling_kernel_size,
        max_soft_tokens,
    )?;

    let t_res = Instant::now();
    let rgb_bytes = if orig_w != grid.target_w || orig_h != grid.target_h {
        let src_image = Image::from_vec_u8(orig_w, orig_h, rgb_img.into_raw(), PixelType::U8x3)
            .map_err(|e| MmError::invalid_image_data(format!("Resize source error: {e}")))?;
        let mut dst_image = Image::new(grid.target_w, grid.target_h, PixelType::U8x3);
        let mut resizer = Resizer::new();
        let options = ResizeOptions::new()
            .resize_alg(ResizeAlg::Convolution(FilterType::CatmullRom));
        resizer
            .resize(&src_image, &mut dst_image, Some(&options))
            .map_err(|e| MmError::invalid_image_data(format!("Catmull-Rom resize failed: {e}")))?;
        dst_image.into_vec()
    } else {
        rgb_img.into_raw()
    };
    let resize_ns = t_res.elapsed().as_nanos() as u64;

    let t_pat = Instant::now();
    let (patches_f32, coords_i32) = patchify_rgb8(&rgb_bytes, grid, patch_size)?;
    let patchify_ns = t_pat.elapsed().as_nanos() as u64;

    let total_ns = t_total.elapsed().as_nanos() as u64;
    let n_patches = grid.n_patches();
    let patch_dim = patch_size * patch_size * 3;

    Ok(ProcessedImage {
        patches_f32,
        coords_i32,
        grid_h: grid.grid_h,
        grid_w: grid.grid_w,
        n_patches,
        n_soft_tokens: grid.n_soft_tokens,
        patch_dim,
        profile_ns: VisionProfileNs {
            decode_ns,
            resize_ns,
            patchify_ns,
            total_ns,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageFormat, Rgb, RgbImage};
    use std::io::Cursor;

    fn make_solid_png(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
        let img = RgbImage::from_pixel(w, h, Rgb(rgb));
        let mut buf = Cursor::new(Vec::new());
        img.write_to(&mut buf, ImageFormat::Png).unwrap();
        buf.into_inner()
    }

    #[test]
    fn grid_ties_to_even_and_bounds() {
        // 384x384 -> 8x8 cells -> 24x24 grid -> 64 soft tokens
        let g = compute_gemma4_grid(384, 384, 280).unwrap();
        assert_eq!(
            g,
            Gemma4Grid {
                target_h: 384,
                target_w: 384,
                grid_h: 24,
                grid_w: 24,
                n_soft_tokens: 64,
            }
        );

        // 192x96 -> 4x2 cells -> 12x6 grid -> 8 soft tokens
        let g2 = compute_gemma4_grid(192, 96, 280).unwrap();
        assert_eq!(g2.grid_h % 3, 0);
        assert_eq!(g2.grid_w % 3, 0);
        assert_eq!(g2.n_soft_tokens, 8);

        // Halfway ties-to-even: 72px / 48 = 1.5 -> rounds to 2; 120px / 48 = 2.5 -> rounds to 2
        let g_tie = compute_gemma4_grid(72, 120, 280).unwrap();
        assert_eq!(g_tie.target_h, 96);
        assert_eq!(g_tie.target_w, 96);
        assert_eq!(g_tie.n_soft_tokens, 4);

        // Large image bounded to <= 280 soft tokens
        let g_big = compute_gemma4_grid(2048, 1536, 280).unwrap();
        assert_eq!(g_big.grid_h % 3, 0);
        assert_eq!(g_big.grid_w % 3, 0);
        assert!((1..=280).contains(&g_big.n_soft_tokens));
    }

    #[test]
    fn preprocess_exact_no_resize_and_resized() {
        let png = make_solid_png(384, 384, [255, 0, 128]);
        let proc_img = preprocess_gemma4_image(&png).unwrap();
        assert_eq!(proc_img.grid_h, 24);
        assert_eq!(proc_img.grid_w, 24);
        assert_eq!(proc_img.n_patches, 576);
        assert_eq!(proc_img.n_soft_tokens, 64);
        assert_eq!(proc_img.patches_f32.len(), 576 * 768);
        assert_eq!(proc_img.coords_i32.len(), 576);
        assert_eq!(proc_img.coords_i32[0], [0, 0]);
        assert_eq!(proc_img.coords_i32[575], [23, 23]);
        assert_eq!(proc_img.patches_f32[0], 1.0f32);
        assert_eq!(proc_img.patches_f32[1], 0.0f32);
        assert_eq!(proc_img.patches_f32[2], 128.0f32 * (1.0f32 / 255.0f32));

        // Non-multiple-of-48 triggers Catmull-Rom resize
        let png2 = make_solid_png(100, 75, [64, 192, 32]);
        let proc2 = preprocess_gemma4_image(&png2).unwrap();
        assert_eq!(proc2.grid_h, 6);
        assert_eq!(proc2.grid_w, 6);
        assert_eq!(proc2.n_patches, 36);
        assert!((proc2.patches_f32[0] - (64.0 / 255.0)).abs() < 1e-3);
    }

    #[test]
    fn bf16_rne_matches_ieee_and_nan() {
        assert_eq!(f32_to_bf16_rne(1.0f32), 0x3F80);
        assert_eq!(f32_to_bf16_rne(0.0f32), 0x0000);
        assert_eq!(f32_to_bf16_rne(-2.0f32), 0xC000);
        let qnan = f32_to_bf16_rne(f32::NAN);
        assert_eq!(qnan & 0x7FC0, 0x7FC0);
    }

    #[test]
    fn decodes_jpeg_webp_and_gif_formats() {
        let img = RgbImage::from_pixel(48, 48, Rgb([100, 150, 200]));
        for fmt in [ImageFormat::Jpeg, ImageFormat::WebP, ImageFormat::Gif] {
            let mut buf = Cursor::new(Vec::new());
            img.write_to(&mut buf, fmt).unwrap();
            let proc_img = preprocess_gemma4_image(&buf.into_inner()).unwrap();
            assert_eq!(proc_img.grid_h, 3);
            assert_eq!(proc_img.grid_w, 3);
            assert_eq!(proc_img.n_patches, 9);
            assert_eq!(proc_img.n_soft_tokens, 1);
        }
    }
}
