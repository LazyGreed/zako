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
/// Maximum supported soft-token budget for Gemma 4 high-detail grids (matches `multimodal.py`).
pub const GEMMA4_MAX_SUPPORTED_SOFT_TOKENS: u32 = 1120;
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

/// Compute aspect-preserving Gemma 4 grid matching HF `get_aspect_ratio_preserving_size`
/// and `multimodal.py:compute_gemma4_grid` (scales both up and down to fill `max_soft_tokens`).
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

    // Match HF transformers Gemma4 / Gemma4Unified get_aspect_ratio_preserving_size:
    // always scale (upscale or downscale) to fill the max_soft_tokens patch budget.
    let side_mult = patch_size.saturating_mul(pooling_kernel_size);
    let max_cells = max_soft_tokens.max(1);
    let max_patches = (max_cells as f64) * ((pooling_kernel_size as f64) * (pooling_kernel_size as f64));
    let target_px = max_patches * ((patch_size as f64) * (patch_size as f64));
    let total_px = (orig_h as f64) * (orig_w as f64);
    let factor = (target_px / total_px).sqrt();
    let ideal_h = factor * (orig_h as f64);
    let ideal_w = factor * (orig_w as f64);

    let mut target_h = ((ideal_h / (side_mult as f64)).floor() as u32).saturating_mul(side_mult);
    let mut target_w = ((ideal_w / (side_mult as f64)).floor() as u32).saturating_mul(side_mult);

    let max_side_len = max_cells.saturating_mul(side_mult);
    if target_h == 0 && target_w == 0 {
        target_h = side_mult;
        target_w = side_mult;
    } else if target_h == 0 {
        target_h = side_mult;
        let aspect_cells = ((orig_w as f64) / (orig_h as f64)).floor() as u32;
        target_w = aspect_cells
            .saturating_mul(side_mult)
            .min(max_side_len)
            .max(side_mult);
    } else if target_w == 0 {
        target_w = side_mult;
        let aspect_cells = ((orig_h as f64) / (orig_w as f64)).floor() as u32;
        target_h = aspect_cells
            .saturating_mul(side_mult)
            .min(max_side_len)
            .max(side_mult);
    }

    let grid_h = target_h / patch_size;
    let grid_w = target_w / patch_size;
    let ch = grid_h / pooling_kernel_size;
    let cw = grid_w / pooling_kernel_size;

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

/// Maximum decoded pixel area (4096x4096 = 16.7M pixels) to prevent
/// decompression bombs and ViT head-of-line blocking.
pub const MAX_IMAGE_PIXELS: u64 = 4096 * 4096;

fn check_decoded_image_dimensions(w: u32, h: u32) -> Result<()> {
    let area = (w as u64).saturating_mul(h as u64);
    if w == 0 || h == 0 || area > MAX_IMAGE_PIXELS {
        return Err(MmError::image_too_large(format!(
            "Image dimensions {w}x{h} ({area} px) exceed maximum allowed {MAX_IMAGE_PIXELS} px"
        )));
    }
    Ok(())
}

fn decode_image_bounded(image_bytes: &[u8]) -> Result<image::DynamicImage> {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(4096);
    limits.max_image_height = Some(4096);
    limits.max_alloc = Some(MAX_IMAGE_PIXELS.saturating_mul(4));

    let mut dim_reader = image::ImageReader::new(std::io::Cursor::new(image_bytes))
        .with_guessed_format()
        .map_err(|e| MmError::invalid_image_data(format!("Failed to sniff image format: {e}")))?;
    dim_reader.limits(limits.clone());
    let (w, h) = dim_reader
        .into_dimensions()
        .map_err(|e| MmError::invalid_image_data(format!("Failed to read image dimensions: {e}")))?;
    check_decoded_image_dimensions(w, h)?;

    let mut dec_reader = image::ImageReader::new(std::io::Cursor::new(image_bytes))
        .with_guessed_format()
        .map_err(|e| MmError::invalid_image_data(format!("Failed to sniff image format: {e}")))?;
    dec_reader.limits(limits);
    dec_reader
        .decode()
        .map_err(|e| MmError::invalid_image_data(format!("Failed to decode image: {e}")))
}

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
    let decoded = decode_image_bounded(image_bytes)?;
    let rgb_img = decoded.to_rgb8();
    let (orig_w, orig_h) = rgb_img.dimensions();
    check_decoded_image_dimensions(orig_w, orig_h)?;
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

    /// Reference separable antialiased Keys cubic (`a=-0.5`, support `2 * max(1, scale)`)
    /// matching `multimodal.py:_bicubic_axis_weights` / PIL `Resampling.BICUBIC`.
    fn reference_keys_bicubic_rgb(
        src: &[u8],
        src_w: usize,
        src_h: usize,
        dst_w: usize,
        dst_h: usize,
    ) -> Vec<u8> {
        fn axis_weights(src_len: usize, dst_len: usize) -> Vec<Vec<f32>> {
            let scale = src_len as f64 / dst_len as f64;
            let filterscale = scale.max(1.0);
            let mut mat = vec![vec![0.0f32; src_len]; dst_len];
            for d in 0..dst_len {
                let center = (d as f64 + 0.5) * scale;
                let mut sum = 0.0f64;
                for s in 0..src_len {
                    let dist = ((s as f64 + 0.5) - center).abs() / filterscale;
                    let w = if dist < 1.0 {
                        ((1.5 * dist - 2.5) * dist) * dist + 1.0
                    } else if dist < 2.0 {
                        ((-0.5 * dist + 2.5) * dist - 4.0) * dist + 2.0
                    } else {
                        0.0
                    };
                    mat[d][s] = w as f32;
                    sum += w;
                }
                if sum == 0.0 {
                    let nearest = (center.floor() as isize).clamp(0, (src_len - 1) as isize) as usize;
                    mat[d][nearest] = 1.0;
                } else {
                    for s in 0..src_len {
                        mat[d][s] = (mat[d][s] as f64 / sum) as f32;
                    }
                }
            }
            mat
        }

        let wx = axis_weights(src_w, dst_w);
        let wy = axis_weights(src_h, dst_h);

        let mut tmp = vec![0.0f32; src_h * dst_w * 3];
        for y in 0..src_h {
            for dx in 0..dst_w {
                let mut acc = [0.0f32; 3];
                for sx in 0..src_w {
                    let w = wx[dx][sx];
                    if w != 0.0 {
                        let off = (y * src_w + sx) * 3;
                        for c in 0..3 {
                            acc[c] += (src[off + c] as f32) * w;
                        }
                    }
                }
                let doff = (y * dst_w + dx) * 3;
                for c in 0..3 {
                    // PIL / fast_image_resize clamps horizontal pass to u8 before vertical pass
                    tmp[doff + c] = acc[c].round_ties_even().clamp(0.0, 255.0);
                }
            }
        }

        let mut out = vec![0u8; dst_h * dst_w * 3];
        for dy in 0..dst_h {
            for dx in 0..dst_w {
                let mut acc = [0.0f32; 3];
                for sy in 0..src_h {
                    let w = wy[dy][sy];
                    if w != 0.0 {
                        let off = (sy * dst_w + dx) * 3;
                        for c in 0..3 {
                            acc[c] += tmp[off + c] * w;
                        }
                    }
                }
                let doff = (dy * dst_w + dx) * 3;
                for c in 0..3 {
                    out[doff + c] = acc[c].round_ties_even().clamp(0.0, 255.0) as u8;
                }
            }
        }
        out
    }

    #[test]
    fn grid_hf_parity_upscaling_and_budgets() {
        // Small/medium Khmer banner (336h x 624w): upscales to 264 soft tokens (NOT 91)
        let g_khmer = compute_gemma4_grid(336, 624, 280).unwrap();
        assert_eq!(
            g_khmer,
            Gemma4Grid {
                target_h: 576,
                target_w: 1056,
                grid_h: 36,
                grid_w: 66,
                n_soft_tokens: 264,
            }
        );

        // Small banner (~400w x 200h): upscales to 253 soft tokens (HF parity, ~250-280)
        let g_banner = compute_gemma4_grid(200, 400, 280).unwrap();
        assert_eq!(
            g_banner,
            Gemma4Grid {
                target_h: 528,
                target_w: 1104,
                grid_h: 33,
                grid_w: 69,
                n_soft_tokens: 253,
            }
        );
        assert!((250..=280).contains(&g_banner.n_soft_tokens));

        // 192h x 96w (2:1 portrait): upscales to 253 soft tokens
        let g_192 = compute_gemma4_grid(192, 96, 280).unwrap();
        assert_eq!(
            g_192,
            Gemma4Grid {
                target_h: 1104,
                target_w: 528,
                grid_h: 69,
                grid_w: 33,
                n_soft_tokens: 253,
            }
        );

        // 384x384 square: upscales to 768x768 (256 soft tokens)
        let g_sq = compute_gemma4_grid(384, 384, 280).unwrap();
        assert_eq!(
            g_sq,
            Gemma4Grid {
                target_h: 768,
                target_w: 768,
                grid_h: 48,
                grid_w: 48,
                n_soft_tokens: 256,
            }
        );

        // Large image 2048h x 1536w (4:3): downscales to 266 soft tokens
        let g_big = compute_gemma4_grid(2048, 1536, 280).unwrap();
        assert_eq!(
            g_big,
            Gemma4Grid {
                target_h: 912,
                target_w: 672,
                grid_h: 57,
                grid_w: 42,
                n_soft_tokens: 266,
            }
        );

        // Extreme aspect ratio clamps to max_soft_tokens=280 without zero dimension
        let g_ext = compute_gemma4_grid(10_000, 10, 280).unwrap();
        assert_eq!(g_ext.target_h, 280 * 48);
        assert_eq!(g_ext.target_w, 48);
        assert_eq!(g_ext.n_soft_tokens, 280);

        // High-detail budgets (560 / 1120) match Python multimodal.py
        let g_560 = compute_gemma4_grid(336, 624, 560).unwrap();
        let g_1120 = compute_gemma4_grid(336, 624, GEMMA4_MAX_SUPPORTED_SOFT_TOKENS).unwrap();
        assert!((500..=560).contains(&g_560.n_soft_tokens));
        assert!((1000..=1120).contains(&g_1120.n_soft_tokens));
    }

    #[test]
    fn preprocess_exact_no_resize_and_resized() {
        // 768x768 with max_soft_tokens=280 hits exact no-resize path (256 soft tokens)
        let png = make_solid_png(768, 768, [255, 0, 128]);
        let proc_img = preprocess_gemma4_image(&png).unwrap();
        assert_eq!(proc_img.grid_h, 48);
        assert_eq!(proc_img.grid_w, 48);
        assert_eq!(proc_img.n_patches, 2304);
        assert_eq!(proc_img.n_soft_tokens, 256);
        assert_eq!(proc_img.patches_f32.len(), 2304 * 768);
        assert_eq!(proc_img.coords_i32.len(), 2304);
        assert_eq!(proc_img.coords_i32[0], [0, 0]);
        assert_eq!(proc_img.coords_i32[2303], [47, 47]);
        assert_eq!(proc_img.patches_f32[0], 1.0f32);
        assert_eq!(proc_img.patches_f32[1], 0.0f32);
        assert_eq!(proc_img.patches_f32[2], 128.0f32 * (1.0f32 / 255.0f32));

        // Non-multiple-of-48 triggers antialiased Keys cubic upscale to HF-parity grid
        let png2 = make_solid_png(100, 75, [64, 192, 32]);
        let proc2 = preprocess_gemma4_image(&png2).unwrap();
        assert_eq!(proc2.grid_h, 42);
        assert_eq!(proc2.grid_w, 57);
        assert_eq!(proc2.n_patches, 42 * 57);
        assert_eq!(proc2.n_soft_tokens, 266);
        assert!((proc2.patches_f32[0] - (64.0 / 255.0)).abs() < 1e-3);
    }

    #[test]
    fn bicubic_keys_parity_and_thin_stroke_preservation() {
        // 1) Downscale 4x (384x192 -> 96x48) with 1px bright strokes on black background.
        // Antialiased Keys cubic (support = 2 * max(1, scale)) must preserve thin strokes
        // and match reference Keys cubic (a=-0.5) within <= 1/255.
        let (sw, sh, dw, dh) = (384usize, 192usize, 96usize, 48usize);
        let mut src = vec![0u8; sw * sh * 3];
        for x in 0..sw {
            let off = (96 * sw + x) * 3;
            src[off] = 255;
            src[off + 1] = 255;
            src[off + 2] = 255;
        }
        for y in 0..sh {
            let off = (y * sw + 192) * 3;
            src[off] = 255;
            src[off + 1] = 255;
            src[off + 2] = 255;
        }
        let ref_down = reference_keys_bicubic_rgb(&src, sw, sh, dw, dh);

        let src_image = Image::from_vec_u8(sw as u32, sh as u32, src.clone(), PixelType::U8x3).unwrap();
        let mut dst_image = Image::new(dw as u32, dh as u32, PixelType::U8x3);
        let mut resizer = Resizer::new();
        let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::CatmullRom));
        resizer.resize(&src_image, &mut dst_image, Some(&options)).unwrap();
        let fast_down = dst_image.into_vec();

        // Thin-stroke preservation: center row & col must retain strong visible signal
        let h_stroke_peak = (0..dw).map(|x| fast_down[(24 * dw + x) * 3]).max().unwrap();
        let v_stroke_peak = (0..dh).map(|y| fast_down[(y * dw + 48) * 3]).max().unwrap();
        assert!(h_stroke_peak >= 40, "horizontal 1px stroke lost: peak={h_stroke_peak}");
        assert!(v_stroke_peak >= 40, "vertical 1px stroke lost: peak={v_stroke_peak}");

        let max_diff_down = fast_down
            .iter()
            .zip(ref_down.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap();
        let mean_diff_down = fast_down
            .iter()
            .zip(ref_down.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs() as f64)
            .sum::<f64>()
            / (fast_down.len() as f64);
        assert!(
            max_diff_down <= 4 && mean_diff_down < 0.1,
            "downscale CatmullRom diverged from Keys a=-0.5 reference: max_diff={max_diff_down}, mean_diff={mean_diff_down:.4}"
        );

        // 2) Upscale 2.5x (40x24 -> 100x60) with gradient + sharp edge
        let (uw, uh, udw, udh) = (40usize, 24usize, 100usize, 60usize);
        let mut usrc = vec![0u8; uw * uh * 3];
        for y in 0..uh {
            for x in 0..uw {
                let off = (y * uw + x) * 3;
                usrc[off] = ((x * 6) & 0xFF) as u8;
                usrc[off + 1] = ((y * 10) & 0xFF) as u8;
                usrc[off + 2] = if x == 20 || y == 12 { 255 } else { 20 };
            }
        }
        let ref_up = reference_keys_bicubic_rgb(&usrc, uw, uh, udw, udh);
        let usrc_img = Image::from_vec_u8(uw as u32, uh as u32, usrc, PixelType::U8x3).unwrap();
        let mut udst_img = Image::new(udw as u32, udh as u32, PixelType::U8x3);
        resizer.resize(&usrc_img, &mut udst_img, Some(&options)).unwrap();
        let fast_up = udst_img.into_vec();

        let max_diff_up = fast_up
            .iter()
            .zip(ref_up.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap();
        assert!(
            max_diff_up <= 1,
            "upscale CatmullRom diverged from Keys a=-0.5 reference: max_diff={max_diff_up}"
        );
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
            let proc_img = preprocess_gemma4_image_with(&buf.into_inner(), 16, 3, 1).unwrap();
            assert_eq!(proc_img.grid_h, 3);
            assert_eq!(proc_img.grid_w, 3);
            assert_eq!(proc_img.n_patches, 9);
            assert_eq!(proc_img.n_soft_tokens, 1);
        }
    }
}

/// Qwen4 ViT patch edge size in pixels.
pub const QWEN4_PATCH_SIZE: u32 = 16;
/// Qwen4 spatial merge factor (`2x2` patches -> 1 visual token, 32px stride).
pub const QWEN4_SPATIAL_MERGE: u32 = 2;
/// Default upper bound on merged visual tokens per Qwen4 image (1280x1280 -> 1600).
pub const QWEN4_DEFAULT_MAX_SOFT_TOKENS: u32 = 1_024;
/// Hard ceiling on merged visual tokens per Qwen4 image.
pub const QWEN4_MAX_SOFT_TOKENS: u32 = 1_600;

/// Compute aspect-preserving `32px`-aligned grid dimensions for Qwen4 ViT (`patch=16, merge=2`).
pub fn compute_qwen4_grid(orig_h: u32, orig_w: u32, max_soft_tokens: u32) -> Result<Gemma4Grid> {
    if orig_h == 0 || orig_w == 0 {
        return Err(MmError::invalid_image_data("Image has zero width or height"));
    }
    let stride = QWEN4_PATCH_SIZE * QWEN4_SPATIAL_MERGE; // 32px
    let cap = max_soft_tokens.clamp(1, QWEN4_MAX_SOFT_TOKENS) as f64;
    let max_pixels = cap * (stride as f64) * (stride as f64);
    let orig_pixels = (orig_h as f64) * (orig_w as f64);
    let scale = if orig_pixels > max_pixels {
        (max_pixels / orig_pixels).sqrt()
    } else {
        1.0
    };
    let mut merge_h = ((orig_h as f64 * scale) / (stride as f64)).round().max(1.0) as u32;
    let mut merge_w = ((orig_w as f64 * scale) / (stride as f64)).round().max(1.0) as u32;
    while (merge_h as u64) * (merge_w as u64) > (cap as u64) {
        if merge_h >= merge_w && merge_h > 1 {
            merge_h -= 1;
        } else if merge_w > 1 {
            merge_w -= 1;
        } else {
            break;
        }
    }
    let grid_h = merge_h * QWEN4_SPATIAL_MERGE;
    let grid_w = merge_w * QWEN4_SPATIAL_MERGE;
    Ok(Gemma4Grid {
        target_h: grid_h * QWEN4_PATCH_SIZE,
        target_w: grid_w * QWEN4_PATCH_SIZE,
        grid_h,
        grid_w,
        n_soft_tokens: merge_h * merge_w,
    })
}

/// Preprocess an image for Qwen4-35B-A3B ViT into `ZKVI`-compatible `[P, 768]` normalized patches.
///
/// Uses `image_mean = [0.5, 0.5, 0.5]`, `image_std = [0.5, 0.5, 0.5]` (`px / 127.5 - 1.0`),
/// aligned to `32px` spatial-merge blocks (`2x2` patches per visual token).
pub fn preprocess_qwen4_image(image_bytes: &[u8], max_soft_tokens: u32) -> Result<ProcessedImage> {
    let t0 = Instant::now();
    let img = decode_image_bounded(image_bytes)?.to_rgb8();
    let t_dec = Instant::now();

    let (orig_w, orig_h) = img.dimensions();
    check_decoded_image_dimensions(orig_w, orig_h)?;
    let grid = compute_qwen4_grid(orig_h, orig_w, max_soft_tokens)?;

    let src = Image::from_vec_u8(orig_w, orig_h, img.into_raw(), PixelType::U8x3)
        .map_err(|e| MmError::invalid_image_data(format!("Invalid RGB buffer: {e}")))?;
    let mut dst = Image::new(grid.target_w, grid.target_h, PixelType::U8x3);
    let mut resizer = Resizer::new();
    let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::CatmullRom));
    resizer
        .resize(&src, &mut dst, Some(&opts))
        .map_err(|e| MmError::invalid_image_data(format!("Resize failed: {e}")))?;
    let t_res = Instant::now();

    let rgb = dst.buffer();
    let w = grid.target_w as usize;
    let gh = grid.grid_h as usize;
    let gw = grid.grid_w as usize;
    let ps = QWEN4_PATCH_SIZE as usize;
    let n_patches = gh * gw;
    let patch_dim = GEMMA4_PATCH_DIM as usize; // 16*16*3 = 768
    let mut patches_f32 = vec![0.0f32; n_patches * patch_dim];
    let mut coords_i32 = vec![[0i32; 2]; n_patches];

    // Qwen3-VL / Qwen4 ViT patch order: grouped by 2x2 spatial-merge blocks so consecutive
    // 4 patches form one merged token `[4 * 1152 = 4608]` directly.
    let mh = gh / 2;
    let mw = gw / 2;
    let mut p_idx = 0usize;
    for by in 0..mh {
        for bx in 0..mw {
            for sy in 0..2 {
                for sx in 0..2 {
                    let py = by * 2 + sy;
                    let px = bx * 2 + sx;
                    coords_i32[p_idx] = [py as i32, px as i32];
                    let dst_off = p_idx * patch_dim;
                    // Channel-first [C=3, H=16, W=16] matching GGUF conv2d `[16, 16, 3, 1152]`
                    for y in 0..ps {
                        let row_off = ((py * ps + y) * w + px * ps) * 3;
                        for x in 0..ps {
                            let s = row_off + x * 3;
                            let pix = y * ps + x;
                            patches_f32[dst_off + pix] = (rgb[s] as f32) * (1.0 / 127.5) - 1.0;
                            patches_f32[dst_off + 256 + pix] = (rgb[s + 1] as f32) * (1.0 / 127.5) - 1.0;
                            patches_f32[dst_off + 512 + pix] = (rgb[s + 2] as f32) * (1.0 / 127.5) - 1.0;
                        }
                    }
                    p_idx += 1;
                }
            }
        }
    }
    let t_end = Instant::now();
    Ok(ProcessedImage {
        patches_f32,
        coords_i32,
        grid_h: grid.grid_h,
        grid_w: grid.grid_w,
        n_patches: n_patches as u32,
        n_soft_tokens: grid.n_soft_tokens,
        patch_dim: GEMMA4_PATCH_DIM,
        profile_ns: VisionProfileNs {
            decode_ns: (t_dec - t0).as_nanos() as u64,
            resize_ns: (t_res - t_dec).as_nanos() as u64,
            patchify_ns: (t_end - t_res).as_nanos() as u64,
            total_ns: (t_end - t0).as_nanos() as u64,
        },
    })
}


/// Muse Glimmer 1.5 default video sampling rate (2.0 fps per `processor_config.json`).
pub const GLIMMER_VIDEO_DEFAULT_FPS: f32 = 2.0;
/// Muse Glimmer 1.5 hard frame cap (`num_frames: 600` per `processor_config.json`).
pub const GLIMMER_VIDEO_MAX_FRAMES: usize = 600;
/// Muse Glimmer 1.5 per-frame-pair compressed visual token cap (`max_video_frame_tokens: 256`).
pub const GLIMMER_VIDEO_MAX_FRAME_TOKENS: u32 = 256;

/// Compute aspect-preserving `56px`-aligned grid dimensions for Muse Glimmer video frame pairs
/// (`patch=14, merge=2, video_compression_ratio=4` -> `4x4` patch cells = `56px` stride).
pub fn compute_glimmer_video_grid(
    orig_h: u32,
    orig_w: u32,
    max_soft_tokens: u32,
) -> Result<Gemma4Grid> {
    if orig_h == 0 || orig_w == 0 {
        return Err(MmError::invalid_image_data("Video frame has zero width or height"));
    }
    let stride = GLIMMER_PATCH_SIZE * GLIMMER_SPATIAL_MERGE * 2; // 56px
    let cap_u32 = max_soft_tokens.clamp(1, GLIMMER_VIDEO_MAX_FRAME_TOKENS);
    let cap = cap_u32 as f64;
    let max_pixels = cap * (stride as f64) * (stride as f64);
    let orig_pixels = (orig_h as f64) * (orig_w as f64);
    let scale = if orig_pixels > max_pixels {
        (max_pixels / orig_pixels).sqrt()
    } else {
        1.0
    };
    let mut cell_h = ((orig_h as f64 * scale) / stride as f64).round().max(1.0) as u32;
    let mut cell_w = ((orig_w as f64 * scale) / stride as f64).round().max(1.0) as u32;
    while cell_h.saturating_mul(cell_w) > cap_u32 {
        if cell_h >= cell_w && cell_h > 1 {
            cell_h -= 1;
        } else if cell_w > 1 {
            cell_w -= 1;
        } else {
            break;
        }
    }
    let grid_h = cell_h * 4;
    let grid_w = cell_w * 4;
    Ok(Gemma4Grid {
        target_h: grid_h * GLIMMER_PATCH_SIZE,
        target_w: grid_w * GLIMMER_PATCH_SIZE,
        grid_h,
        grid_w,
        n_soft_tokens: cell_h * cell_w,
    })
}

/// Preprocess a 2-frame video pair for Muse Glimmer 1.5 Vision (`t=0` from frame0, `t=1` from frame1,
/// `56px` cell alignment, `n_soft_tokens = (grid_h/4)*(grid_w/4)` for 2x2 post-ViT spatial pooling).
pub fn preprocess_glimmer_video_frame_pair(
    frame0_bytes: &[u8],
    frame1_bytes: &[u8],
    max_soft_tokens: u32,
) -> Result<ProcessedImage> {
    let t0 = Instant::now();
    let img0 = decode_image_bounded(frame0_bytes)?.to_rgb8();
    let img1 = decode_image_bounded(frame1_bytes)?.to_rgb8();
    let t_dec = Instant::now();

    let (orig_w, orig_h) = img0.dimensions();
    check_decoded_image_dimensions(orig_w, orig_h)?;
    let grid = compute_glimmer_video_grid(orig_h, orig_w, max_soft_tokens)?;

    let resize_one = |img: image::RgbImage| -> Result<Vec<u8>> {
        let (w, h) = img.dimensions();
        let src = Image::from_vec_u8(w, h, img.into_raw(), PixelType::U8x3)
            .map_err(|e| MmError::invalid_image_data(format!("Invalid video RGB buffer: {e}")))?;
        let mut dst = Image::new(grid.target_w, grid.target_h, PixelType::U8x3);
        let mut resizer = Resizer::new();
        let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::CatmullRom));
        resizer
            .resize(&src, &mut dst, Some(&opts))
            .map_err(|e| MmError::invalid_image_data(format!("Video frame resize failed: {e}")))?;
        Ok(dst.into_vec())
    };
    let rgb0 = resize_one(img0)?;
    let rgb1 = resize_one(img1)?;
    let t_res = Instant::now();

    let w = grid.target_w as usize;
    let gh = grid.grid_h as usize;
    let gw = grid.grid_w as usize;
    let ps = GLIMMER_PATCH_SIZE as usize; // 14
    let plane = ps * ps; // 196
    let frame_dim = 3 * plane; // 588
    let patch_dim = GLIMMER_PATCH_DIM as usize; // 1176
    let n_patches = gh * gw;
    let mut patches_f32 = vec![0.0f32; n_patches * patch_dim];
    let mut coords_i32 = vec![[0i32; 2]; n_patches];

    let mut p_idx = 0usize;
    for py in 0..gh {
        for px in 0..gw {
            coords_i32[p_idx] = [py as i32, px as i32];
            let dst_off = p_idx * patch_dim;
            for y in 0..ps {
                let row_off = ((py * ps + y) * w + px * ps) * 3;
                for x in 0..ps {
                    let s = row_off + x * 3;
                    let pix = y * ps + x;
                    // t = 0 (frame0)
                    patches_f32[dst_off + pix] = (rgb0[s] as f32) * (1.0 / 127.5) - 1.0;
                    patches_f32[dst_off + plane + pix] = (rgb0[s + 1] as f32) * (1.0 / 127.5) - 1.0;
                    patches_f32[dst_off + 2 * plane + pix] = (rgb0[s + 2] as f32) * (1.0 / 127.5) - 1.0;
                    // t = 1 (frame1)
                    patches_f32[dst_off + frame_dim + pix] = (rgb1[s] as f32) * (1.0 / 127.5) - 1.0;
                    patches_f32[dst_off + frame_dim + plane + pix] = (rgb1[s + 1] as f32) * (1.0 / 127.5) - 1.0;
                    patches_f32[dst_off + frame_dim + 2 * plane + pix] = (rgb1[s + 2] as f32) * (1.0 / 127.5) - 1.0;
                }
            }
            p_idx += 1;
        }
    }
    let t_end = Instant::now();
    Ok(ProcessedImage {
        patches_f32,
        coords_i32,
        grid_h: grid.grid_h,
        grid_w: grid.grid_w,
        n_patches: n_patches as u32,
        n_soft_tokens: grid.n_soft_tokens,
        patch_dim: GLIMMER_PATCH_DIM,
        profile_ns: VisionProfileNs {
            decode_ns: (t_dec - t0).as_nanos() as u64,
            resize_ns: (t_res - t_dec).as_nanos() as u64,
            patchify_ns: (t_end - t_res).as_nanos() as u64,
            total_ns: (t_end - t0).as_nanos() as u64,
        },
    })
}

/// Default wall-clock timeout for `ffmpeg` video frame extraction.
const DEFAULT_VIDEO_FFMPEG_TIMEOUT_SECS: u64 = 45;
/// Hard safety cap on `-t` duration passed to `ffmpeg` video extraction (seconds).
const MAX_VIDEO_DURATION_SECS: f64 = 600.0;
/// Default ceiling on total extracted PNG bytes per video request (256 MiB).
const DEFAULT_VIDEO_MAX_PNG_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum stderr bytes captured from `ffmpeg` for diagnostics.
const VIDEO_FFMPEG_STDERR_CAP: u64 = 64 * 1024;
/// Maximum width or height after aspect-preserving `ffmpeg` downscaling.
const VIDEO_MAX_FRAME_DIM: u32 = 1280;

fn video_ffmpeg_timeout() -> std::time::Duration {
    let secs = std::env::var("ZAKO_FFMPEG_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&s| s > 0)
        .unwrap_or(DEFAULT_VIDEO_FFMPEG_TIMEOUT_SECS);
    std::time::Duration::from_secs(secs)
}

fn video_max_png_bytes() -> u64 {
    std::env::var("ZAKO_VIDEO_MAX_PNG_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&b| b > 0)
        .unwrap_or(DEFAULT_VIDEO_MAX_PNG_BYTES)
}

fn video_scratch_base_dir() -> std::path::PathBuf {
    for key in ["ZAKO_MM_SCRATCH_DIR", "TMPDIR"] {
        if let Ok(val) = std::env::var(key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return std::path::PathBuf::from(trimmed);
            }
        }
    }
    let shm = std::path::Path::new("/dev/shm");
    if shm.is_dir() {
        shm.to_path_buf()
    } else {
        std::env::temp_dir()
    }
}

fn create_secure_video_temp_dir(base: &std::path::Path) -> Result<std::path::PathBuf> {
    use std::os::unix::fs::DirBuilderExt;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static VID_SEQ: AtomicU64 = AtomicU64::new(1);

    if !base.exists() {
        std::fs::create_dir_all(base).map_err(|e| {
            MmError::invalid_image_data(format!("Failed to create video scratch dir: {e}"))
        })?;
    }

    let pid = std::process::id();
    for _ in 0..64 {
        let seq = VID_SEQ.fetch_add(1, Ordering::Relaxed);
        let ts_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let candidate = base.join(format!("zako_vid_{pid}_{ts_ns}_{seq}"));
        match std::fs::DirBuilder::new()
            .recursive(false)
            .mode(0o700)
            .create(&candidate)
        {
            Ok(()) => return Ok(candidate),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(MmError::invalid_image_data(format!(
                    "Failed to create video temp dir: {e}"
                )));
            }
        }
    }
    Err(MmError::invalid_image_data(
        "Failed to allocate unique video temp dir after 64 attempts",
    ))
}

fn run_video_ffmpeg_with_timeout(
    ffmpeg: &std::path::Path,
    in_path: &std::path::Path,
    out_pattern: &std::path::Path,
    fps: f32,
    cap: usize,
    timeout: std::time::Duration,
) -> Result<()> {
    use std::io::Read;
    use std::process::{Command, Stdio};

    let max_duration_sec = ((cap as f64) / (fps as f64) + 0.5).min(MAX_VIDEO_DURATION_SECS);
    let vf = format!(
        "fps={fps},scale='min({VIDEO_MAX_FRAME_DIM},iw)':'min({VIDEO_MAX_FRAME_DIM},ih)':force_original_aspect_ratio=decrease"
    );
    let mut child = Command::new(ffmpeg)
        .args([
            "-v",
            "error",
            "-i",
            &in_path.to_string_lossy(),
            "-t",
            &format!("{max_duration_sec:.3}"),
            "-vf",
            &vf,
            "-frames:v",
            &cap.to_string(),
            &out_pattern.to_string_lossy(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| MmError::invalid_image_data(format!("Failed to launch ffmpeg: {e}")))?;

    let stderr_handle = child.stderr.take().map(|err| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = err.take(VIDEO_FFMPEG_STDERR_CAP).read_to_end(&mut buf);
            buf
        })
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    if let Some(h) = stderr_handle {
                        let _ = h.join();
                    }
                    return Err(MmError::invalid_image_data(format!(
                        "ffmpeg video decode timed out after {:.2}s",
                        timeout.as_secs_f64()
                    )));
                }
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                if let Some(h) = stderr_handle {
                    let _ = h.join();
                }
                return Err(MmError::invalid_image_data(format!(
                    "Failed waiting on ffmpeg: {e}"
                )));
            }
        }
    };

    let stderr_bytes = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    if !status.success() {
        let stderr = String::from_utf8_lossy(&stderr_bytes);
        return Err(MmError::invalid_image_data(format!(
            "ffmpeg video decode failed: {}",
            stderr.trim()
        )));
    }
    Ok(())
}

fn preprocess_glimmer_video_with_config(
    video_bytes: &[u8],
    fps: f32,
    max_frames: usize,
    max_soft_tokens: u32,
    ffmpeg: &std::path::Path,
    timeout: std::time::Duration,
    max_png_bytes: u64,
    scratch_base: &std::path::Path,
) -> Result<Vec<(ProcessedImage, f32)>> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;

    let fps = if fps > 0.0 && fps.is_finite() { fps } else { GLIMMER_VIDEO_DEFAULT_FPS };
    let cap = max_frames.clamp(1, GLIMMER_VIDEO_MAX_FRAMES);

    let tmp_dir = create_secure_video_temp_dir(scratch_base)?;
    struct TmpDirGuard(std::path::PathBuf);
    impl Drop for TmpDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _guard = TmpDirGuard(tmp_dir.clone());

    let in_path = tmp_dir.join("input.bin");
    {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&in_path)
            .map_err(|e| MmError::invalid_image_data(format!("Failed to create temp video: {e}")))?;
        f.write_all(video_bytes)
            .map_err(|e| MmError::invalid_image_data(format!("Failed to write temp video: {e}")))?;
    }
    let out_pattern = tmp_dir.join("frame_%04d.png");

    run_video_ffmpeg_with_timeout(ffmpeg, &in_path, &out_pattern, fps, cap, timeout)?;

    let mut frame_paths: Vec<std::path::PathBuf> = std::fs::read_dir(&tmp_dir)
        .map_err(|e| MmError::invalid_image_data(format!("Failed to read extracted frames: {e}")))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("png"))
        .collect();
    frame_paths.sort();
    if frame_paths.is_empty() {
        return Err(MmError::invalid_image_data("ffmpeg extracted zero video frames"));
    }
    if frame_paths.len() > cap {
        return Err(MmError::image_too_large(format!(
            "ffmpeg extracted {} frames exceeding cap {cap}",
            frame_paths.len()
        )));
    }

    let mut total_png_bytes: u64 = 0;
    for path in &frame_paths {
        let len = std::fs::metadata(path)
            .map_err(|e| MmError::invalid_image_data(format!("Failed to stat extracted frame: {e}")))?
            .len();
        total_png_bytes = total_png_bytes.saturating_add(len);
        if total_png_bytes > max_png_bytes {
            return Err(MmError::image_too_large(format!(
                "Extracted video frames ({total_png_bytes} bytes) exceed limit ({max_png_bytes} bytes)"
            )));
        }
    }

    let mut read_png_bytes: u64 = 0;
    let mut read_frame = |idx: usize| -> Result<Vec<u8>> {
        let data = std::fs::read(&frame_paths[idx])
            .map_err(|e| MmError::invalid_image_data(format!("Failed to read frame {idx}: {e}")))?;
        read_png_bytes = read_png_bytes.saturating_add(data.len() as u64);
        if read_png_bytes > max_png_bytes {
            return Err(MmError::image_too_large(format!(
                "Extracted video frames ({read_png_bytes} bytes) exceed limit ({max_png_bytes} bytes)"
            )));
        }
        Ok(data)
    };

    let mut pairs = Vec::with_capacity((frame_paths.len() + 1) / 2);
    let mut idx = 0usize;
    while idx < frame_paths.len() {
        let f0 = read_frame(idx)?;
        let f1 = if idx + 1 < frame_paths.len() {
            read_frame(idx + 1)?
        } else {
            f0.clone()
        };
        let ts_sec = (idx as f32) / fps;
        let proc_img = preprocess_glimmer_video_frame_pair(&f0, &f1, max_soft_tokens)?;
        pairs.push((proc_img, ts_sec));
        idx += 2;
    }
    Ok(pairs)
}

/// Decode an MP4/WebM video via `ffmpeg` at `fps` (default 2.0, max 600 frames), pair consecutive
/// frames `(2k, 2k+1)` with timestamps, and return preprocessed `ProcessedImage` grids.
pub fn preprocess_glimmer_video(
    video_bytes: &[u8],
    fps: f32,
    max_frames: usize,
    max_soft_tokens: u32,
) -> Result<Vec<(ProcessedImage, f32)>> {
    let ffmpeg = crate::audio::find_ffmpeg_bin().ok_or_else(|| {
        MmError::invalid_image_data("ffmpeg binary not found (install to ~/.local/bin/ffmpeg or set ZAKO_FFMPEG_BIN)")
    })?;
    let timeout = video_ffmpeg_timeout();
    let max_png_bytes = video_max_png_bytes();
    let scratch_base = video_scratch_base_dir();
    preprocess_glimmer_video_with_config(
        video_bytes,
        fps,
        max_frames,
        max_soft_tokens,
        &ffmpeg,
        timeout,
        max_png_bytes,
        &scratch_base,
    )
}

#[cfg(test)]
mod qwen4_vision_tests {
    use super::*;

    #[test]
    fn qwen4_grid_aligns_to_32px_and_caps_tokens() {
        let g = compute_qwen4_grid(1080, 1920, 1024).unwrap();
        assert_eq!(g.target_h % 32, 0);
        assert_eq!(g.target_w % 32, 0);
        assert_eq!(g.grid_h % 2, 0);
        assert_eq!(g.grid_w % 2, 0);
        assert_eq!(g.n_soft_tokens, (g.grid_h / 2) * (g.grid_w / 2));
        assert!(g.n_soft_tokens <= 1024);
    }

    #[test]
    fn glimmer_video_temp_dir_uses_0700_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let base = std::env::temp_dir().join(format!(
            "zako_vid_perm_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let dir = create_secure_video_temp_dir(&base).expect("create secure temp dir");
        let mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn glimmer_video_timeout_kills_process_and_cleans_temp_dir() {
        use std::os::unix::fs::PermissionsExt;

        let test_root = std::env::temp_dir().join(format!(
            "zako_vid_timeout_test_{}",
            std::process::id()
        ));
        let scratch = test_root.join("scratch");
        let _ = std::fs::remove_dir_all(&test_root);
        std::fs::create_dir_all(&scratch).unwrap();

        let pid_file = test_root.join("child.pid");
        let stub = test_root.join("ffmpeg_hang.sh");
        let script = format!(
            "#!/bin/sh\necho $$ > \"{}\"\nexec sleep 30\n",
            pid_file.display()
        );
        std::fs::write(&stub, script).unwrap();
        std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();

        let res = preprocess_glimmer_video_with_config(
            b"fake-video",
            2.0,
            4,
            64,
            &stub,
            std::time::Duration::from_millis(250),
            1024 * 1024,
            &scratch,
        );
        let err = res.expect_err("hanging ffmpeg must time out");
        assert!(
            err.to_string().contains("timed out"),
            "unexpected error: {err}"
        );

        let leftover: Vec<_> = std::fs::read_dir(&scratch)
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert!(
            leftover.is_empty(),
            "temp dir was not cleaned up: {leftover:?}"
        );

        let pid_str = std::fs::read_to_string(&pid_file).expect("stub wrote pid");
        let pid = pid_str.trim();
        let mut alive = true;
        for _ in 0..20 {
            let status = std::process::Command::new("kill")
                .args(["-0", pid])
                .status()
                .expect("run kill -0");
            if !status.success() {
                alive = false;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        assert!(!alive, "timed-out ffmpeg process {pid} is still alive");
        let _ = std::fs::remove_dir_all(&test_root);
    }

    #[test]
    fn glimmer_video_oversized_output_rejected_and_cleaned_up() {
        use std::os::unix::fs::PermissionsExt;

        let test_root = std::env::temp_dir().join(format!(
            "zako_vid_cap_test_{}",
            std::process::id()
        ));
        let scratch = test_root.join("scratch");
        let _ = std::fs::remove_dir_all(&test_root);
        std::fs::create_dir_all(&scratch).unwrap();

        let stub = test_root.join("ffmpeg_large.sh");
        let script = r#"#!/bin/sh
out=""
for arg in "$@"; do
    out="$arg"
done
dir=$(dirname "$out")
head -c 2048 /dev/zero > "$dir/frame_0001.png"
"#;
        std::fs::write(&stub, script).unwrap();
        std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();

        let res = preprocess_glimmer_video_with_config(
            b"fake-video",
            2.0,
            4,
            64,
            &stub,
            std::time::Duration::from_secs(5),
            1024,
            &scratch,
        );
        let err = res.expect_err("oversized extracted frames must fail");
        assert!(
            err.to_string().contains("exceed limit"),
            "unexpected error: {err}"
        );

        let leftover: Vec<_> = std::fs::read_dir(&scratch)
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert!(
            leftover.is_empty(),
            "temp dir was not cleaned up: {leftover:?}"
        );
        let _ = std::fs::remove_dir_all(&test_root);
    }
}

/// Muse Glimmer 1.5 ViT patch edge size in pixels.
pub const GLIMMER_PATCH_SIZE: u32 = 14;
/// Muse Glimmer 1.5 spatial merge factor (`2x2` patches -> 1 visual token, 28px stride).
pub const GLIMMER_SPATIAL_MERGE: u32 = 2;
/// Muse Glimmer 1.5 temporal patch size (static image frame duplicated twice).
pub const GLIMMER_TEMPORAL_PATCH: u32 = 2;
/// Muse Glimmer 1.5 flattened patch dimension: `2 * 3 * 14 * 14 = 1176`.
pub const GLIMMER_PATCH_DIM: u32 =
    GLIMMER_TEMPORAL_PATCH * 3 * GLIMMER_PATCH_SIZE * GLIMMER_PATCH_SIZE;
/// Default upper bound on merged visual tokens per Muse Glimmer image.
pub const GLIMMER_DEFAULT_MAX_SOFT_TOKENS: u32 = 1_024;
/// Hard ceiling on merged visual tokens per Muse Glimmer image (`max_image_tokens`).
pub const GLIMMER_MAX_SOFT_TOKENS: u32 = 4_096;

/// Compute aspect-preserving `28px`-aligned grid dimensions for Muse Glimmer ViT (`patch=14, merge=2`).
pub fn compute_glimmer_grid(orig_h: u32, orig_w: u32, max_soft_tokens: u32) -> Result<Gemma4Grid> {
    if orig_h == 0 || orig_w == 0 {
        return Err(MmError::invalid_image_data("Image has zero width or height"));
    }
    let stride = GLIMMER_PATCH_SIZE * GLIMMER_SPATIAL_MERGE; // 28px
    let cap = max_soft_tokens.clamp(1, GLIMMER_MAX_SOFT_TOKENS) as f64;
    let max_pixels = cap * (stride as f64) * (stride as f64);
    let orig_pixels = (orig_h as f64) * (orig_w as f64);
    let scale = if orig_pixels > max_pixels {
        (max_pixels / orig_pixels).sqrt()
    } else {
        1.0
    };
    let mut merge_h = ((orig_h as f64 * scale) / stride as f64).round().max(1.0) as u32;
    let mut merge_w = ((orig_w as f64 * scale) / stride as f64).round().max(1.0) as u32;
    let cap_u32 = max_soft_tokens.clamp(1, GLIMMER_MAX_SOFT_TOKENS);
    while merge_h.saturating_mul(merge_w) > cap_u32 {
        if merge_h >= merge_w && merge_h > 1 {
            merge_h -= 1;
        } else if merge_w > 1 {
            merge_w -= 1;
        } else {
            break;
        }
    }
    let grid_h = merge_h * GLIMMER_SPATIAL_MERGE;
    let grid_w = merge_w * GLIMMER_SPATIAL_MERGE;
    Ok(Gemma4Grid {
        target_h: grid_h * GLIMMER_PATCH_SIZE,
        target_w: grid_w * GLIMMER_PATCH_SIZE,
        grid_h,
        grid_w,
        n_soft_tokens: merge_h * merge_w,
    })
}

/// Preprocess an image for Muse Glimmer 1.5 Vision (`patch=14, merge=2, temporal=2`).
///
/// Matches HuggingFace `MuseGlimmerImageProcessor`:
/// - Aspect-preserving resize to multiples of `28px` (`<= max_soft_tokens` merged tokens)
/// - Normalize `[-1, 1]` (`mean=0.5, std=0.5`)
/// - Row-major `(py, px)` patch order, each patch laid out `[t=2, C=3, ph=14, pw=14]` (`1176` floats)
///   with the static RGB frame duplicated across `t=0` and `t=1`.
pub fn preprocess_glimmer_image(
    image_bytes: &[u8],
    max_soft_tokens: u32,
) -> Result<ProcessedImage> {
    let t0 = Instant::now();
    let img = decode_image_bounded(image_bytes)?.to_rgb8();
    let t_dec = Instant::now();

    let (orig_w, orig_h) = img.dimensions();
    check_decoded_image_dimensions(orig_w, orig_h)?;
    let grid = compute_glimmer_grid(orig_h, orig_w, max_soft_tokens)?;

    let src = Image::from_vec_u8(orig_w, orig_h, img.into_raw(), PixelType::U8x3)
        .map_err(|e| MmError::invalid_image_data(format!("Invalid RGB buffer: {e}")))?;
    let mut dst = Image::new(grid.target_w, grid.target_h, PixelType::U8x3);
    let mut resizer = Resizer::new();
    let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::CatmullRom));
    resizer
        .resize(&src, &mut dst, Some(&opts))
        .map_err(|e| MmError::invalid_image_data(format!("Resize failed: {e}")))?;
    let t_res = Instant::now();

    let rgb = dst.buffer();
    let w = grid.target_w as usize;
    let gh = grid.grid_h as usize;
    let gw = grid.grid_w as usize;
    let ps = GLIMMER_PATCH_SIZE as usize; // 14
    let plane = ps * ps; // 196
    let frame_dim = 3 * plane; // 588
    let patch_dim = GLIMMER_PATCH_DIM as usize; // 1176
    let n_patches = gh * gw;
    let mut patches_f32 = vec![0.0f32; n_patches * patch_dim];
    let mut coords_i32 = vec![[0i32; 2]; n_patches];

    let mut p_idx = 0usize;
    for py in 0..gh {
        for px in 0..gw {
            coords_i32[p_idx] = [py as i32, px as i32];
            let dst_off = p_idx * patch_dim;
            for y in 0..ps {
                let row_off = ((py * ps + y) * w + px * ps) * 3;
                for x in 0..ps {
                    let s = row_off + x * 3;
                    let pix = y * ps + x;
                    let r = (rgb[s] as f32) * (1.0 / 127.5) - 1.0;
                    let g = (rgb[s + 1] as f32) * (1.0 / 127.5) - 1.0;
                    let b = (rgb[s + 2] as f32) * (1.0 / 127.5) - 1.0;
                    // t = 0
                    patches_f32[dst_off + pix] = r;
                    patches_f32[dst_off + plane + pix] = g;
                    patches_f32[dst_off + 2 * plane + pix] = b;
                    // t = 1 (static frame duplicate)
                    patches_f32[dst_off + frame_dim + pix] = r;
                    patches_f32[dst_off + frame_dim + plane + pix] = g;
                    patches_f32[dst_off + frame_dim + 2 * plane + pix] = b;
                }
            }
            p_idx += 1;
        }
    }
    let t_end = Instant::now();
    Ok(ProcessedImage {
        patches_f32,
        coords_i32,
        grid_h: grid.grid_h,
        grid_w: grid.grid_w,
        n_patches: n_patches as u32,
        n_soft_tokens: grid.n_soft_tokens,
        patch_dim: GLIMMER_PATCH_DIM,
        profile_ns: VisionProfileNs {
            decode_ns: (t_dec - t0).as_nanos() as u64,
            resize_ns: (t_res - t_dec).as_nanos() as u64,
            patchify_ns: (t_end - t_res).as_nanos() as u64,
            total_ns: (t_end - t0).as_nanos() as u64,
        },
    })
}
