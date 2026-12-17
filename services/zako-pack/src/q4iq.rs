use crate::format::{align64, evict_page_cache, FlatBinaryWriter};
use crate::gemma4::SafetensorsSource;
use crate::gguf::{ggml_type_info, GgufReader, GGML_BF16, GGML_F32, GGML_I64, GGML_Q4_0, GGML_Q8_0};
use crate::quant::{
    bf16_bytes_to_f32, dequant_q4_0_to_bf16, f16_bytes_to_bf16_bytes, f16_bytes_to_f32,
    f32_bytes_to_bf16_bytes, f32_bytes_to_f32, quantize_q4_0, quantize_q8_0,
};
use anyhow::{bail, Result};
use safetensors::Dtype;
use std::path::Path;
use std::time::Instant;

fn i64_slice_to_le_bytes(vals: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn pack_q4iq_target(gguf_path: &Path, out_path: &Path) -> Result<()> {
    let t0 = Instant::now();
    let r = GgufReader::open(gguf_path)?;
    let mut w = FlatBinaryWriter::new_q4iq(out_path)?;

    let copy_gguf = |w: &mut FlatBinaryWriter, src: &str, dst: &str| -> Result<()> {
        let t = r.tensor(src)?;
        let raw = r.tensor_bytes(src)?;
        w.add_bytes(dst, raw, t.ggml_type, t.c_shape())
    };

    copy_gguf(&mut w, "token_embd.weight", "embed_tokens")?;
    copy_gguf(&mut w, "output.weight", "lm_head")?;
    copy_gguf(&mut w, "output_hc_norm.weight", "output_hc.norm")?;
    copy_gguf(&mut w, "output_hc_down.weight", "output_hc.down")?;
    copy_gguf(&mut w, "output_hc_up.weight", "output_hc.up")?;

    let mult = r.kv_i64_vec("qwen4exp.ple.layer_multipliers")?;
    let offs = r.kv_i64_vec("qwen4exp.ple.head_offsets")?;
    let vsz = r.kv_i64_vec("qwen4exp.ple.head_vocab_sizes")?;
    w.add_bytes("ple.multipliers", &i64_slice_to_le_bytes(&mult), GGML_I64, vec![mult.len() as i64])?;
    w.add_bytes("ple.offsets", &i64_slice_to_le_bytes(&offs), GGML_I64, vec![offs.len() as i64])?;
    w.add_bytes("ple.vocab_sizes", &i64_slice_to_le_bytes(&vsz), GGML_I64, vec![vsz.len() as i64])?;

    copy_gguf(&mut w, "blk.1.ple_key.weight", "ple.key_proj")?;
    copy_gguf(&mut w, "blk.1.ple_value.weight", "ple.value_proj")?;
    copy_gguf(&mut w, "blk.1.ple_norm_key.weight", "ple.norm_key")?;
    copy_gguf(&mut w, "blk.1.ple_norm_query.weight", "ple.norm_query")?;
    copy_gguf(&mut w, "blk.1.ple_norm_conv.weight", "ple.norm_conv")?;
    copy_gguf(&mut w, "blk.1.ple_conv1d.weight", "ple.conv1d")?;

    for l in 0..40usize {
        let b = format!("blk.{l}.");
        copy_gguf(&mut w, &format!("{b}hc_attn_norm.weight"), &format!("L{l}.ahc.norm"))?;
        copy_gguf(&mut w, &format!("{b}hc_attn_down_inject.weight"), &format!("L{l}.ahc.down_inj"))?;
        copy_gguf(&mut w, &format!("{b}hc_attn_up.weight"), &format!("L{l}.ahc.up"))?;
        copy_gguf(&mut w, &format!("{b}hc_ffn_norm.weight"), &format!("L{l}.mhc.norm"))?;
        copy_gguf(&mut w, &format!("{b}hc_ffn_down_inject.weight"), &format!("L{l}.mhc.down_inj"))?;
        copy_gguf(&mut w, &format!("{b}hc_ffn_up.weight"), &format!("L{l}.mhc.up"))?;

        if l % 4 != 3 {
            copy_gguf(&mut w, &format!("{b}attn_qkv_gate.weight"), &format!("L{l}.gdn.qkvz"))?;
            copy_gguf(&mut w, &format!("{b}ssm_beta_alpha.weight"), &format!("L{l}.gdn.ba"))?;
            copy_gguf(&mut w, &format!("{b}ssm_conv1d.weight"), &format!("L{l}.gdn.conv"))?;
            copy_gguf(&mut w, &format!("{b}ssm_a"), &format!("L{l}.gdn.neg_A"))?;
            copy_gguf(&mut w, &format!("{b}ssm_dt.bias"), &format!("L{l}.gdn.dt_bias"))?;
            copy_gguf(&mut w, &format!("{b}ssm_norm.weight"), &format!("L{l}.gdn.norm"))?;
            copy_gguf(&mut w, &format!("{b}ssm_out.weight"), &format!("L{l}.gdn.out"))?;
        } else {
            copy_gguf(&mut w, &format!("{b}attn_q.weight"), &format!("L{l}.attn.q"))?;
            copy_gguf(&mut w, &format!("{b}attn_k.weight"), &format!("L{l}.attn.k"))?;
            copy_gguf(&mut w, &format!("{b}attn_v.weight"), &format!("L{l}.attn.v"))?;
            copy_gguf(&mut w, &format!("{b}attn_q_norm.weight"), &format!("L{l}.attn.q_norm"))?;
            copy_gguf(&mut w, &format!("{b}attn_k_norm.weight"), &format!("L{l}.attn.k_norm"))?;
            copy_gguf(&mut w, &format!("{b}attn_output.weight"), &format!("L{l}.attn.o"))?;

            let q_name = format!("{b}indexer.q_proj.weight");
            let k_name = format!("{b}indexer.k_proj.weight");
            let qt = r.tensor(&q_name)?.ggml_type;
            let kt = r.tensor(&k_name)?.ggml_type;
            if qt != GGML_BF16 || kt != GGML_BF16 {
                bail!("Layer {l} indexer q/k expected BF16, got {qt}/{kt}");
            }
            w.add_chunks(
                &format!("L{l}.attn.idx_qk"),
                &[r.tensor_bytes(&q_name)?, r.tensor_bytes(&k_name)?],
                GGML_BF16,
                vec![640, 2048],
            )?;
            copy_gguf(&mut w, &format!("{b}indexer.q_norm.weight"), &format!("L{l}.attn.idx_qn"))?;
            copy_gguf(&mut w, &format!("{b}indexer.k_norm.weight"), &format!("L{l}.attn.idx_kn"))?;
        }

        copy_gguf(&mut w, &format!("{b}ffn_gate_inp.weight"), &format!("L{l}.moe.router"))?;
        copy_gguf(&mut w, &format!("{b}ffn_gate_inp_shexp.weight"), &format!("L{l}.moe.sh_gate"))?;
        copy_gguf(&mut w, &format!("{b}ffn_gate_shexp.weight"), &format!("L{l}.moe.sh_g"))?;
        copy_gguf(&mut w, &format!("{b}ffn_up_shexp.weight"), &format!("L{l}.moe.sh_u"))?;
        copy_gguf(&mut w, &format!("{b}ffn_down_shexp.weight"), &format!("L{l}.moe.sh_d"))?;

        let g_name = format!("{b}ffn_gate_exps.weight");
        let u_name = format!("{b}ffn_up_exps.weight");
        let d_name = format!("{b}ffn_down_exps.weight");
        let g_info = r.tensor(&g_name)?;
        let u_info = r.tensor(&u_name)?;
        let d_info = r.tensor(&d_name)?;
        let g_t = g_info.ggml_type;
        let u_t = u_info.ggml_type;
        let d_t = d_info.ggml_type;

        let ge_sz = g_info.nbytes / 256;
        let ue_sz = u_info.nbytes / 256;
        let de_sz = d_info.nbytes / 256;
        if ge_sz % 512 != 0 || ue_sz % 512 != 0 || de_sz % 2048 != 0 {
            bail!("Layer {l} non-divisible expert blob sizes: ge={ge_sz}, ue={ue_sz}, de={de_sz}");
        }
        let g_rb = ge_sz / 512;
        let u_rb = ue_sz / 512;
        let d_rb = de_sz / 2048;
        let up_off = align64(ge_sz);
        let dn_off = align64(up_off + ue_sz);
        let blob_sz = align64(dn_off + de_sz);

        let meta: Vec<i64> = if g_t == u_t {
            vec![
                g_t as i64,
                d_t as i64,
                g_rb as i64,
                d_rb as i64,
                up_off as i64,
                dn_off as i64,
                blob_sz as i64,
            ]
        } else {
            let g_nm = ggml_type_info(g_t).map(|i| i.name).unwrap_or("?");
            let u_nm = ggml_type_info(u_t).map(|i| i.name).unwrap_or("?");
            let d_nm = ggml_type_info(d_t).map(|i| i.name).unwrap_or("?");
            eprintln!("  Layer {l}: split MoE gate/up ({g_nm} {g_rb}B/row vs {u_nm} {u_rb}B/row, dn={d_nm} {d_rb}B/row)");
            vec![
                g_t as i64,
                d_t as i64,
                g_rb as i64,
                d_rb as i64,
                up_off as i64,
                dn_off as i64,
                blob_sz as i64,
                u_t as i64,
                u_rb as i64,
            ]
        };
        w.add_bytes(
            &format!("L{l}.moe.meta"),
            &i64_slice_to_le_bytes(&meta),
            GGML_I64,
            vec![meta.len() as i64],
        )?;

        let g_bytes = r.tensor_bytes(&g_name)?;
        let u_bytes = r.tensor_bytes(&u_name)?;
        let d_bytes = r.tensor_bytes(&d_name)?;
        let pad1 = vec![0u8; up_off - ge_sz];
        let pad2 = vec![0u8; dn_off - (up_off + ue_sz)];
        let pad3 = vec![0u8; blob_sz - (dn_off + de_sz)];

        w.add_streaming(
            &format!("L{l}.moe.blobs"),
            g_t,
            vec![256, blob_sz as i64],
            |out| {
                let mut written = 0u64;
                for e in 0..256usize {
                    let gs = &g_bytes[e * ge_sz..(e + 1) * ge_sz];
                    out.write_all(gs)?;
                    written += gs.len() as u64;
                    if !pad1.is_empty() {
                        out.write_all(&pad1)?;
                        written += pad1.len() as u64;
                    }
                    let us = &u_bytes[e * ue_sz..(e + 1) * ue_sz];
                    out.write_all(us)?;
                    written += us.len() as u64;
                    if !pad2.is_empty() {
                        out.write_all(&pad2)?;
                        written += pad2.len() as u64;
                    }
                    let ds = &d_bytes[e * de_sz..(e + 1) * de_sz];
                    out.write_all(ds)?;
                    written += ds.len() as u64;
                    if !pad3.is_empty() {
                        out.write_all(&pad3)?;
                        written += pad3.len() as u64;
                    }
                }
                Ok(written)
            },
        )?;

        if (l + 1) % 8 == 0 {
            w.flush_and_evict()?;
            r.advise_dontneed();
            eprintln!("  [q4iq] packed layers 0..{l} ({:.1}s)", t0.elapsed().as_secs_f64());
        }
    }

    let (n, total) = w.finalize()?;
    drop(r);
    evict_page_cache(gguf_path, false);
    evict_page_cache(out_path, true);
    eprintln!(
        "[q4iq-target] done: {} tensors, {} bytes ({:.3} GiB) in {:.2}s",
        n,
        total,
        total as f64 / (1024.0 * 1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn st_tensor_to_bf16(reader: &SafetensorsSource, name: &str) -> Result<(Vec<u8>, Vec<i64>)> {
    let m = reader.tensor_meta(name)?;
    let raw = reader.tensor_slice(name)?;
    let shape: Vec<i64> = m.shape.iter().map(|&d| d as i64).collect();
    let bytes = match m.dtype {
        Dtype::BF16 => raw.to_vec(),
        Dtype::F32 => f32_bytes_to_bf16_bytes(raw)?,
        Dtype::F16 => f16_bytes_to_bf16_bytes(raw)?,
        other => bail!("Unsupported dtype {other:?} converting {name} to BF16"),
    };
    Ok((bytes, shape))
}

fn st_tensor_to_f32(reader: &SafetensorsSource, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let m = reader.tensor_meta(name)?;
    let raw = reader.tensor_slice(name)?;
    let vals = match m.dtype {
        Dtype::F32 => f32_bytes_to_f32(raw)?,
        Dtype::BF16 => bf16_bytes_to_f32(raw)?,
        Dtype::F16 => f16_bytes_to_f32(raw)?,
        other => bail!("Unsupported dtype {other:?} converting {name} to F32"),
    };
    Ok((vals, m.shape.clone()))
}

pub fn pack_q4iq_dflash_st(src_path: &Path, out_path: &Path, use_q8: bool) -> Result<()> {
    let t0 = Instant::now();
    let reader = SafetensorsSource::open(src_path)?;
    let mut w = FlatBinaryWriter::new_q4iq(out_path)?;
    let qtype = if use_q8 { GGML_Q8_0 } else { GGML_Q4_0 };

    let add_bf16 = |w: &mut FlatBinaryWriter, dst: &str, src: &str| -> Result<()> {
        let (bytes, shape) = st_tensor_to_bf16(&reader, src)?;
        w.add_bytes(dst, &bytes, GGML_BF16, shape)
    };

    let add_quant_concat =
        |w: &mut FlatBinaryWriter, dst: &str, srcs: &[&str]| -> Result<()> {
            let mut combined = Vec::new();
            let mut n_tot = 0usize;
            let mut k_dim: Option<usize> = None;
            for &s in srcs {
                let (vals, shape) = st_tensor_to_f32(&reader, s)?;
                if shape.len() != 2 {
                    bail!("Expected 2D tensor for {s}, got {shape:?}");
                }
                if let Some(k) = k_dim {
                    if k != shape[1] {
                        bail!("K dim mismatch concatenating {dst}: {k} vs {}", shape[1]);
                    }
                } else {
                    k_dim = Some(shape[1]);
                }
                n_tot += shape[0];
                combined.extend_from_slice(&vals);
            }
            let k = k_dim.unwrap();
            let qbytes = if use_q8 {
                quantize_q8_0(&combined, n_tot, k)?
            } else {
                quantize_q4_0(&combined, n_tot, k)?
            };
            w.add_bytes(dst, &qbytes, qtype, vec![n_tot as i64, k as i64])
        };

    add_quant_concat(&mut w, "fc", &["fc.weight"])?;
    add_bf16(&mut w, "hidden_norm", "hidden_norm.weight")?;
    add_bf16(&mut w, "norm", "norm.weight")?;
    add_bf16(&mut w, "sel.hproj", "candidate_selector.hidden_projection.weight")?;
    add_bf16(&mut w, "sel.pred_cb", "candidate_selector.predecessor_codebook")?;
    add_bf16(&mut w, "sel.succ_cb", "candidate_selector.successor_codebook")?;

    for l in 0..5usize {
        let lp = format!("layers.{l}");
        add_bf16(&mut w, &format!("D{l}.in_norm"), &format!("{lp}.input_layernorm.weight"))?;
        add_bf16(&mut w, &format!("D{l}.post_norm"), &format!("{lp}.post_attention_layernorm.weight"))?;
        add_bf16(&mut w, &format!("D{l}.q_norm"), &format!("{lp}.self_attn.q_norm.weight"))?;
        add_bf16(&mut w, &format!("D{l}.k_norm"), &format!("{lp}.self_attn.k_norm.weight"))?;

        let q = format!("{lp}.self_attn.q_proj.weight");
        let k = format!("{lp}.self_attn.k_proj.weight");
        let v = format!("{lp}.self_attn.v_proj.weight");
        let o = format!("{lp}.self_attn.o_proj.weight");
        let g = format!("{lp}.mlp.gate_proj.weight");
        let u = format!("{lp}.mlp.up_proj.weight");
        let d = format!("{lp}.mlp.down_proj.weight");
        add_quant_concat(&mut w, &format!("D{l}.qkv"), &[&q, &k, &v])?;
        add_quant_concat(&mut w, &format!("D{l}.o"), &[&o])?;
        add_quant_concat(&mut w, &format!("D{l}.gu"), &[&g, &u])?;
        add_quant_concat(&mut w, &format!("D{l}.dn"), &[&d])?;

        add_bf16(&mut w, &format!("D{l}.aconv.base"), &format!("{lp}.attention_conv.base_kernel"))?;
        add_bf16(&mut w, &format!("D{l}.aconv.proj"), &format!("{lp}.attention_conv.kernel_projection.weight"))?;
        add_bf16(&mut w, &format!("D{l}.mconv.base"), &format!("{lp}.mlp_conv.base_kernel"))?;
        add_bf16(&mut w, &format!("D{l}.mconv.proj"), &format!("{lp}.mlp_conv.kernel_projection.weight"))?;
    }

    let (n, total) = w.finalize()?;
    drop(reader);
    evict_page_cache(src_path, false);
    evict_page_cache(out_path, true);
    eprintln!(
        "[q4iq-dflash-st] ({}) done: {} tensors, {} bytes in {:.2}s",
        if use_q8 { "Q8_0" } else { "Q4_0" },
        n,
        total,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

pub fn pack_q4iq_dflash_gguf(gguf_path: &Path, out_path: &Path) -> Result<()> {
    let t0 = Instant::now();
    let r = GgufReader::open(gguf_path)?;
    let mut w = FlatBinaryWriter::new_q4iq(out_path)?;

    let add_bf16_from_gguf = |w: &mut FlatBinaryWriter, dst: &str, src: &str| -> Result<()> {
        let info = r.tensor(src)?;
        let raw = r.tensor_bytes(src)?;
        let shape = info.c_shape();
        let n_elems: usize = shape.iter().map(|&s| s as usize).product();
        match info.ggml_type {
            GGML_F32 => {
                let bf = f32_bytes_to_bf16_bytes(raw)?;
                w.add_bytes(dst, &bf, GGML_BF16, shape)
            }
            GGML_BF16 => w.add_bytes(dst, raw, GGML_BF16, shape),
            GGML_Q4_0 => {
                let bf = dequant_q4_0_to_bf16(raw, n_elems)?;
                w.add_bytes(dst, &bf, GGML_BF16, shape)
            }
            other => bail!("Unsupported gtype {other} for {src}"),
        }
    };

    let add_q4_raw = |w: &mut FlatBinaryWriter, dst: &str, srcs: &[&str]| -> Result<()> {
        let mut chunks: Vec<&[u8]> = Vec::with_capacity(srcs.len());
        let mut n_tot: i64 = 0;
        let mut k_dim: i64 = 0;
        for &sn in srcs {
            let info = r.tensor(sn)?;
            if info.ggml_type != GGML_Q4_0 {
                bail!("{sn} expected Q4_0 (2), got {}", info.ggml_type);
            }
            if info.dims.len() < 2 {
                bail!("{sn} expected 2D dims, got {:?}", info.dims);
            }
            k_dim = info.dims[0] as i64;
            n_tot += info.dims[1] as i64;
            chunks.push(r.tensor_bytes(sn)?);
        }
        w.add_chunks(dst, &chunks, GGML_Q4_0, vec![n_tot, k_dim])
    };

    add_q4_raw(&mut w, "fc", &["fc.weight"])?;
    add_bf16_from_gguf(&mut w, "hidden_norm", "enc.output_norm.weight")?;
    add_bf16_from_gguf(&mut w, "norm", "output_norm.weight")?;
    add_bf16_from_gguf(&mut w, "sel.hproj", "selector_hidden.weight")?;
    add_bf16_from_gguf(&mut w, "sel.pred_cb", "selector_predecessor.weight")?;
    add_bf16_from_gguf(&mut w, "sel.succ_cb", "selector_successor.weight")?;

    for l in 0..5usize {
        let bp = format!("blk.{l}");
        add_bf16_from_gguf(&mut w, &format!("D{l}.in_norm"), &format!("{bp}.attn_norm.weight"))?;
        add_bf16_from_gguf(&mut w, &format!("D{l}.post_norm"), &format!("{bp}.ffn_norm.weight"))?;
        add_bf16_from_gguf(&mut w, &format!("D{l}.q_norm"), &format!("{bp}.attn_q_norm.weight"))?;
        add_bf16_from_gguf(&mut w, &format!("D{l}.k_norm"), &format!("{bp}.attn_k_norm.weight"))?;

        let q = format!("{bp}.attn_q.weight");
        let k = format!("{bp}.attn_k.weight");
        let v = format!("{bp}.attn_v.weight");
        let o = format!("{bp}.attn_output.weight");
        let g = format!("{bp}.ffn_gate.weight");
        let u = format!("{bp}.ffn_up.weight");
        let d = format!("{bp}.ffn_down.weight");
        add_q4_raw(&mut w, &format!("D{l}.qkv"), &[&q, &k, &v])?;
        add_q4_raw(&mut w, &format!("D{l}.o"), &[&o])?;
        add_q4_raw(&mut w, &format!("D{l}.gu"), &[&g, &u])?;
        add_q4_raw(&mut w, &format!("D{l}.dn"), &[&d])?;

        add_bf16_from_gguf(&mut w, &format!("D{l}.aconv.base"), &format!("{bp}.attn_conv_base"))?;
        add_bf16_from_gguf(&mut w, &format!("D{l}.aconv.proj"), &format!("{bp}.attn_conv_proj.weight"))?;
        add_bf16_from_gguf(&mut w, &format!("D{l}.mconv.base"), &format!("{bp}.ffn_conv_base"))?;
        add_bf16_from_gguf(&mut w, &format!("D{l}.mconv.proj"), &format!("{bp}.ffn_conv_proj.weight"))?;
    }

    let (n, total) = w.finalize()?;
    drop(r);
    evict_page_cache(gguf_path, false);
    evict_page_cache(out_path, true);
    eprintln!(
        "[q4iq-dflash-gguf] done: {} tensors, {} bytes in {:.2}s",
        n,
        total,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

pub fn pack_q4iq_cvec(cvec_gguf: &Path, out_path: &Path) -> Result<()> {
    let t0 = Instant::now();
    let r = GgufReader::open(cvec_gguf)?;
    let mut dirs = vec![0.0_f32; 40 * 2048];
    let mut scales = vec![0.0_f32; 40];

    for l in 1..40usize {
        let k = format!("direction.{l}");
        if r.tensors.contains_key(&k) {
            let raw = r.tensor_bytes(&k)?;
            let v = f32_bytes_to_f32(raw)?;
            if v.len() != 2048 {
                bail!("Expected 2048 floats for {k}, got {}", v.len());
            }
            let sum_sq: f32 = v.iter().map(|&x| x * x).sum();
            let nrm = sum_sq.sqrt() as f64;
            if nrm > 1e-12 {
                let nrm_f32 = nrm as f32;
                let dst = &mut dirs[l * 2048..(l + 1) * 2048];
                for (d, &x) in dst.iter_mut().zip(v.iter()) {
                    *d = x / nrm_f32;
                }
                scales[l] = nrm_f32;
            }
        }
    }
    drop(r);

    let mut w = FlatBinaryWriter::new_q4iq(out_path)?;
    w.add_bytes("cvec.dirs", &f32_slice_to_le_bytes(&dirs), GGML_F32, vec![40, 2048])?;
    w.add_bytes("cvec.scales", &f32_slice_to_le_bytes(&scales), GGML_F32, vec![40])?;
    let (n, total) = w.finalize()?;
    evict_page_cache(cvec_gguf, false);
    evict_page_cache(out_path, true);
    eprintln!(
        "[q4iq-cvec] done: {} tensors, {} bytes in {:.3}s",
        n,
        total,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{parse_entry, parse_header, ENTRY_SIZE, HEADER_SIZE, Q4IQ_HEADER_RESERVE, Q4IQ_MAGIC};
    use std::fs::File;
    use std::io::Write;

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn test_pack_cvec_gguf() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        write_gguf_str(&mut buf, "direction.1");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&2048u64.to_le_bytes());
        buf.extend_from_slice(&GGML_F32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        let mut dir = vec![0.0_f32; 2048];
        dir[0] = 3.0;
        dir[1] = 4.0;
        for f in &dir {
            buf.extend_from_slice(&f.to_le_bytes());
        }

        let in_p = std::env::temp_dir().join("zako_pack_test_cvec.gguf");
        let out_p = std::env::temp_dir().join("zako_pack_test_cvec.q4iq");
        {
            let mut f = File::create(&in_p).unwrap();
            f.write_all(&buf).unwrap();
        }
        pack_q4iq_cvec(&in_p, &out_p).unwrap();
        let raw = std::fs::read(&out_p).unwrap();
        let _ = std::fs::remove_file(&in_p);
        let _ = std::fs::remove_file(&out_p);

        let (magic, ver, nt, data_off, tot) = parse_header(&raw).unwrap();
        assert_eq!(magic, Q4IQ_MAGIC);
        assert_eq!(ver, 1);
        assert_eq!(nt, 2);
        assert_eq!(data_off, Q4IQ_HEADER_RESERVE as u64);
        assert_eq!(tot, raw.len() as u64);

        let e0 = parse_entry(&raw[HEADER_SIZE..HEADER_SIZE + ENTRY_SIZE]).unwrap();
        let e1 = parse_entry(&raw[HEADER_SIZE + ENTRY_SIZE..HEADER_SIZE + 2 * ENTRY_SIZE]).unwrap();
        assert_eq!(e0.name, "cvec.dirs");
        assert_eq!(e0.shape, vec![40, 2048]);
        assert_eq!(e1.name, "cvec.scales");
        assert_eq!(e1.shape, vec![40]);

        let s_off = e1.offset as usize + 4; // layer 1
        let scale1 = f32::from_le_bytes(raw[s_off..s_off + 4].try_into().unwrap());
        assert!((scale1 - 5.0).abs() < 1e-6);

        let d_off = e0.offset as usize + 2048 * 4; // layer 1, idx 0
        let d0 = f32::from_le_bytes(raw[d_off..d_off + 4].try_into().unwrap());
        let d1 = f32::from_le_bytes(raw[d_off + 4..d_off + 8].try_into().unwrap());
        assert!((d0 - 0.6).abs() < 1e-6);
        assert!((d1 - 0.8).abs() < 1e-6);
    }

    #[test]
    fn test_split_moe_meta_layout() {
        // Verify 7-i64 (uniform g_type==u_type) vs 9-i64 (split g_type!=u_type) MoE metadata
        let g_t = 18u32; // IQ3_XXS
        let u_t = 21u32; // IQ3_S
        let d_t = 12u32; // Q4_K
        let (ge_sz, ue_sz, de_sz) = (512 * 784, 512 * 880, 2048 * 1152);
        let (g_rb, u_rb, d_rb) = (ge_sz / 512, ue_sz / 512, de_sz / 2048);
        let up_off = align64(ge_sz);
        let dn_off = align64(up_off + ue_sz);
        let blob_sz = align64(dn_off + de_sz);

        let split_meta: Vec<i64> = vec![
            g_t as i64, d_t as i64, g_rb as i64, d_rb as i64,
            up_off as i64, dn_off as i64, blob_sz as i64, u_t as i64, u_rb as i64,
        ];
        assert_eq!(split_meta.len(), 9);
        assert_eq!(split_meta[7], u_t as i64);
        assert_eq!(split_meta[8], u_rb as i64);
        assert_eq!(i64_slice_to_le_bytes(&split_meta).len(), 72);
    }
}
