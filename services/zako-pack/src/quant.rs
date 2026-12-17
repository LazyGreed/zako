use anyhow::{bail, Result};
use half::{bf16, f16};
use rayon::prelude::*;

/// Rayon-parallel F32 [N, K] -> GGML block_q4_0 (18 bytes per 32 elements).
/// Matches `pack_q4km.py::quantize_q4_0_np` / llama.cpp `quantize_row_q4_0` byte-exact.
pub fn quantize_q4_0(mat_f32: &[f32], n_rows: usize, k_cols: usize) -> Result<Vec<u8>> {
    if k_cols % 32 != 0 {
        bail!("quantize_q4_0 requires k_cols % 32 == 0, got {k_cols}");
    }
    if mat_f32.len() != n_rows * k_cols {
        bail!(
            "quantize_q4_0 length mismatch: {} != {} * {}",
            mat_f32.len(),
            n_rows,
            k_cols
        );
    }
    let blocks_per_row = k_cols / 32;
    let row_bytes = blocks_per_row * 18;
    let mut out = vec![0u8; n_rows * row_bytes];

    out.par_chunks_mut(row_bytes)
        .zip(mat_f32.par_chunks(k_cols))
        .for_each(|(out_row, in_row)| {
            for b in 0..blocks_per_row {
                let x = &in_row[b * 32..(b + 1) * 32];
                let mut best_abs = -1.0_f32;
                let mut max_val = 0.0_f32;
                for &v in x {
                    let av = v.abs();
                    if av > best_abs {
                        best_abs = av;
                        max_val = v;
                    }
                }
                let d = max_val / -8.0_f32;
                let inv_d = if d != 0.0_f32 { 1.0_f32 / d } else { 0.0_f32 };
                let d_bytes = f16::from_f32(d).to_le_bytes();

                let dst = &mut out_row[b * 18..(b + 1) * 18];
                dst[0] = d_bytes[0];
                dst[1] = d_bytes[1];
                for j in 0..16 {
                    let q0 = (x[j] * inv_d + 8.5_f32).trunc().clamp(0.0_f32, 15.0_f32) as u8;
                    let q1 = (x[j + 16] * inv_d + 8.5_f32).trunc().clamp(0.0_f32, 15.0_f32) as u8;
                    dst[2 + j] = q0 | (q1 << 4);
                }
            }
        });

    Ok(out)
}

/// Rayon-parallel F32 [N, K] -> GGML block_q8_0 (34 bytes per 32 elements).
/// Matches `pack_q4km.py::quantize_q8_0_np` byte-exact (IEEE round-to-nearest-even).
pub fn quantize_q8_0(mat_f32: &[f32], n_rows: usize, k_cols: usize) -> Result<Vec<u8>> {
    if k_cols % 32 != 0 {
        bail!("quantize_q8_0 requires k_cols % 32 == 0, got {k_cols}");
    }
    if mat_f32.len() != n_rows * k_cols {
        bail!(
            "quantize_q8_0 length mismatch: {} != {} * {}",
            mat_f32.len(),
            n_rows,
            k_cols
        );
    }
    let blocks_per_row = k_cols / 32;
    let row_bytes = blocks_per_row * 34;
    let mut out = vec![0u8; n_rows * row_bytes];

    out.par_chunks_mut(row_bytes)
        .zip(mat_f32.par_chunks(k_cols))
        .for_each(|(out_row, in_row)| {
            for b in 0..blocks_per_row {
                let x = &in_row[b * 32..(b + 1) * 32];
                let mut amax = 0.0_f32;
                for &v in x {
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
                let d = amax / 127.0_f32;
                let inv_d = if d != 0.0_f32 { 1.0_f32 / d } else { 0.0_f32 };
                let d_bytes = f16::from_f32(d).to_le_bytes();

                let dst = &mut out_row[b * 34..(b + 1) * 34];
                dst[0] = d_bytes[0];
                dst[1] = d_bytes[1];
                for j in 0..32 {
                    let q = (x[j] * inv_d)
                        .round_ties_even()
                        .clamp(-127.0_f32, 127.0_f32) as i8;
                    dst[2 + j] = q as u8;
                }
            }
        });

    Ok(out)
}

/// Rayon-parallel GGML Q4_0 blocks (18 bytes / 32 elems) -> BF16 raw bytes.
/// Matches `pack_q4km.py::dequant_q4_0_to_bf16_bytes` byte-exact.
pub fn dequant_q4_0_to_bf16(raw: &[u8], n_elems: usize) -> Result<Vec<u8>> {
    if raw.len() % 18 != 0 {
        bail!("dequant_q4_0_to_bf16 input length {} not divisible by 18", raw.len());
    }
    let n_blocks = raw.len() / 18;
    let full_elems = n_blocks * 32;
    if n_elems > full_elems {
        bail!("dequant_q4_0_to_bf16 requested {n_elems} elems, only {full_elems} available");
    }
    let mut full = vec![0u8; full_elems * 2];

    full.par_chunks_mut(64)
        .zip(raw.par_chunks(18))
        .for_each(|(dst, blk)| {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            for j in 0..16 {
                let b = blk[2 + j];
                let lo = ((b & 0x0F) as i32 - 8) as f32 * d;
                let hi = ((b >> 4) as i32 - 8) as f32 * d;
                let lo_b = bf16::from_f32(lo).to_le_bytes();
                let hi_b = bf16::from_f32(hi).to_le_bytes();
                dst[j * 2] = lo_b[0];
                dst[j * 2 + 1] = lo_b[1];
                dst[(j + 16) * 2] = hi_b[0];
                dst[(j + 16) * 2 + 1] = hi_b[1];
            }
        });

    full.truncate(n_elems * 2);
    Ok(full)
}

pub fn f32_bytes_to_bf16_bytes(raw: &[u8]) -> Result<Vec<u8>> {
    if raw.len() % 4 != 0 {
        bail!("f32_bytes_to_bf16_bytes length {} not divisible by 4", raw.len());
    }
    let n = raw.len() / 4;
    let mut out = vec![0u8; n * 2];
    out.par_chunks_mut(2)
        .zip(raw.par_chunks(4))
        .for_each(|(dst, src)| {
            let v = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
            let b = bf16::from_f32(v).to_le_bytes();
            dst[0] = b[0];
            dst[1] = b[1];
        });
    Ok(out)
}

pub fn f16_bytes_to_bf16_bytes(raw: &[u8]) -> Result<Vec<u8>> {
    if raw.len() % 2 != 0 {
        bail!("f16_bytes_to_bf16_bytes length {} not divisible by 2", raw.len());
    }
    let n = raw.len() / 2;
    let mut out = vec![0u8; n * 2];
    out.par_chunks_mut(2)
        .zip(raw.par_chunks(2))
        .for_each(|(dst, src)| {
            let v = f16::from_le_bytes([src[0], src[1]]).to_f32();
            let b = bf16::from_f32(v).to_le_bytes();
            dst[0] = b[0];
            dst[1] = b[1];
        });
    Ok(out)
}

pub fn bf16_bytes_to_f32(raw: &[u8]) -> Result<Vec<f32>> {
    if raw.len() % 2 != 0 {
        bail!("bf16_bytes_to_f32 length {} not divisible by 2", raw.len());
    }
    let n = raw.len() / 2;
    let mut out = vec![0.0_f32; n];
    out.par_iter_mut()
        .zip(raw.par_chunks(2))
        .for_each(|(dst, src)| {
            *dst = bf16::from_le_bytes([src[0], src[1]]).to_f32();
        });
    Ok(out)
}

pub fn f16_bytes_to_f32(raw: &[u8]) -> Result<Vec<f32>> {
    if raw.len() % 2 != 0 {
        bail!("f16_bytes_to_f32 length {} not divisible by 2", raw.len());
    }
    let n = raw.len() / 2;
    let mut out = vec![0.0_f32; n];
    out.par_iter_mut()
        .zip(raw.par_chunks(2))
        .for_each(|(dst, src)| {
            *dst = f16::from_le_bytes([src[0], src[1]]).to_f32();
        });
    Ok(out)
}

pub fn f32_bytes_to_f32(raw: &[u8]) -> Result<Vec<f32>> {
    if raw.len() % 4 != 0 {
        bail!("f32_bytes_to_f32 length {} not divisible by 4", raw.len());
    }
    let n = raw.len() / 4;
    let mut out = vec![0.0_f32; n];
    out.par_iter_mut()
        .zip(raw.par_chunks(4))
        .for_each(|(dst, src)| {
            *dst = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
        });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_q4_0_roundtrip_and_zeros() {
        let zeros = vec![0.0_f32; 64];
        let qz = quantize_q4_0(&zeros, 2, 32).unwrap();
        assert_eq!(qz.len(), 36);
        // 0.0 / -8.0 = -0.0 (IEEE 754 f16 0x8000 -> [0x00, 0x80]), matching NumPy
        assert_eq!(&qz[0..2], &[0u8, 0x80u8]);
        // 0 * 0 + 8.5 -> trunc -> 8; low=8, high=8 -> 0x88
        assert!(qz[2..18].iter().all(|&b| b == 0x88));

        let mut data = vec![0.0_f32; 32];
        for i in 0..32 {
            data[i] = (i as f32 - 16.0) * 0.25;
        }
        let q = quantize_q4_0(&data, 1, 32).unwrap();
        assert_eq!(q.len(), 18);
        let bf = dequant_q4_0_to_bf16(&q, 32).unwrap();
        assert_eq!(bf.len(), 64);
        let restored = bf16_bytes_to_f32(&bf).unwrap();
        for (a, b) in data.iter().zip(restored.iter()) {
            assert!((a - b).abs() < 0.6, "mismatch {a} vs {b}");
        }
    }

    #[test]
    fn test_q8_0_ties_even_and_scale() {
        let mut data = vec![0.0_f32; 32];
        data[0] = 127.0;
        data[1] = 2.5; // ties-to-even -> 2
        data[2] = 3.5; // ties-to-even -> 4
        data[3] = -127.0;
        let q = quantize_q8_0(&data, 1, 32).unwrap();
        assert_eq!(q.len(), 34);
        let d = f16::from_le_bytes([q[0], q[1]]).to_f32();
        assert!((d - 1.0).abs() < 1e-3);
        assert_eq!(q[2] as i8, 127);
        assert_eq!(q[3] as i8, 2);
        assert_eq!(q[4] as i8, 4);
        assert_eq!(q[5] as i8, -127);
    }
}
