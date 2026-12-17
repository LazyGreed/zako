use crate::format::{
    align64, dtype_elem_size, dtype_name, evict_page_cache, fadvise_dontneed, madvise_dontneed,
    parse_entry, parse_header, FlatBinaryWriter, VisionMeta, DTYPE_BF16, DTYPE_F16, DTYPE_F32,
    DTYPE_F8_E4M3, DTYPE_I64, DTYPE_U8, ENTRY_SIZE, FORMAT_VERSION, G4AS_MAGIC, G4FP4_MAGIC,
    G4VIS_MAGIC, HEADER_SIZE, Q4IQ_HEADER_RESERVE, Q4IQ_MAGIC, VIS_META_SIZE,
};
use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::Instant;

const COPY_CHUNK_BYTES: usize = 64 * 1024 * 1024;

const STRIP_MULTIMODAL_PREFIXES: &[&str] = &[
    "model.vision_tower.",
    "model.embed_vision.",
    "model.vision_embedder.",
    "model.audio_tower.",
    "model.embed_audio.",
    "model.audio_embedder.",
];

pub fn safetensors_dtype_to_g4(dt: Dtype) -> Result<(u32, usize)> {
    match dt {
        Dtype::F32 => Ok((DTYPE_F32, 4)),
        Dtype::F16 => Ok((DTYPE_F16, 2)),
        Dtype::BF16 => Ok((DTYPE_BF16, 2)),
        Dtype::F8_E4M3 => Ok((DTYPE_F8_E4M3, 1)),
        Dtype::U8 => Ok((DTYPE_U8, 1)),
        Dtype::I64 => Ok((DTYPE_I64, 8)),
        other => bail!("Unsupported safetensors dtype for Gemma-4: {other:?}"),
    }
}

pub struct SafetensorsTensorMeta {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub shard_idx: usize,
    pub abs_offset: usize,
    pub nbytes: usize,
}

pub struct SafetensorsSource {
    pub model_dir: PathBuf,
    files: Vec<File>,
    mmaps: Vec<Mmap>,
    pub tensors: HashMap<String, SafetensorsTensorMeta>,
}

pub fn resolve_safetensors_shards(path: &Path) -> Result<(Vec<PathBuf>, PathBuf)> {
    let mut p = path.to_path_buf();
    if p.is_dir() {
        let single = p.join("model.safetensors");
        let index = p.join("model.safetensors.index.json");
        if single.is_file() {
            return Ok((vec![single], p));
        }
        if index.is_file() {
            p = index;
        } else {
            let mut shards: Vec<PathBuf> = std::fs::read_dir(&p)
                .with_context(|| format!("read dir {}", p.display()))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|path| path.extension().and_then(|s| s.to_str()) == Some("safetensors"))
                .collect();
            shards.sort();
            if shards.is_empty() {
                bail!("No .safetensors files found in {}", p.display());
            }
            return Ok((shards, p));
        }
    }
    if p.file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.ends_with(".index.json"))
        .unwrap_or(false)
    {
        let text = std::fs::read_to_string(&p)
            .with_context(|| format!("read index {}", p.display()))?;
        let val: Value = serde_json::from_str(&text)
            .with_context(|| format!("parse index {}", p.display()))?;
        let wm = val
            .get("weight_map")
            .and_then(|v| v.as_object())
            .ok_or_else(|| anyhow!("Missing weight_map in {}", p.display()))?;
        let mut seen = HashSet::new();
        let mut shard_names = Vec::new();
        for v in wm.values() {
            if let Some(s) = v.as_str() {
                if seen.insert(s.to_string()) {
                    shard_names.push(s.to_string());
                }
            }
        }
        if shard_names.is_empty() {
            bail!("Empty weight_map in {}", p.display());
        }
        let parent = p.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
        let paths = shard_names.into_iter().map(|n| parent.join(n)).collect();
        return Ok((paths, parent));
    }
    let parent = p.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
    Ok((vec![p], parent))
}

impl SafetensorsSource {
    pub fn open(path: &Path) -> Result<Self> {
        let (shard_paths, model_dir) = resolve_safetensors_shards(path)?;
        let mut files = Vec::with_capacity(shard_paths.len());
        let mut mmaps = Vec::with_capacity(shard_paths.len());
        let mut tensors = HashMap::new();

        for (shard_idx, shard) in shard_paths.iter().enumerate() {
            let file = File::open(shard)
                .with_context(|| format!("open safetensors shard {}", shard.display()))?;
            let mmap = unsafe {
                Mmap::map(&file)
                    .with_context(|| format!("mmap safetensors shard {}", shard.display()))?
            };
            let (hdr_len, meta) = SafeTensors::read_metadata(&mmap[..])
                .map_err(|e| anyhow!("parse safetensors header {}: {e}", shard.display()))?;
            let data_start = 8 + hdr_len;
            for (name, info) in meta.tensors() {
                let (s0, s1) = info.data_offsets;
                let abs_offset = data_start + s0;
                let nbytes = s1 - s0;
                if abs_offset + nbytes > mmap.len() {
                    bail!("Tensor {name} out of bounds in {}", shard.display());
                }
                tensors.insert(
                    name,
                    SafetensorsTensorMeta {
                        dtype: info.dtype,
                        shape: info.shape.clone(),
                        shard_idx,
                        abs_offset,
                        nbytes,
                    },
                );
            }
            files.push(file);
            mmaps.push(mmap);
        }

        Ok(Self {
            model_dir,
            files,
            mmaps,
            tensors,
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor_meta(&self, name: &str) -> Result<&SafetensorsTensorMeta> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow!("Missing expected tensor: {name}"))
    }

    pub fn tensor_slice(&self, name: &str) -> Result<&[u8]> {
        let m = self.tensor_meta(name)?;
        Ok(&self.mmaps[m.shard_idx][m.abs_offset..m.abs_offset + m.nbytes])
    }

    pub fn copy_to(&self, name: &str, out: &mut dyn Write) -> Result<u64> {
        let slice = self.tensor_slice(name)?;
        let mut pos = 0usize;
        while pos < slice.len() {
            let end = (pos + COPY_CHUNK_BYTES).min(slice.len());
            out.write_all(&slice[pos..end])?;
            pos = end;
        }
        Ok(slice.len() as u64)
    }

    pub fn advise_dontneed(&self) {
        for (mmap, file) in self.mmaps.iter().zip(self.files.iter()) {
            madvise_dontneed(mmap.as_ptr(), mmap.len());
            fadvise_dontneed(file.as_raw_fd());
        }
    }
}

impl Drop for SafetensorsSource {
    fn drop(&mut self) {
        self.advise_dontneed();
    }
}

fn load_config_json(model_dir: &Path) -> Value {
    let cfg_path = model_dir.join("config.json");
    if !cfg_path.is_file() {
        return Value::Object(Default::default());
    }
    std::fs::read_to_string(&cfg_path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| Value::Object(Default::default()))
}

fn load_text_config(model_dir: &Path) -> Value {
    let raw = load_config_json(model_dir);
    if let Some(tc) = raw.get("text_config").filter(|v| v.is_object()) {
        tc.clone()
    } else {
        raw
    }
}

fn load_vision_meta(model_dir: &Path) -> VisionMeta {
    let raw = load_config_json(model_dir);
    let vcfg = raw.get("vision_config").filter(|v| v.is_object());
    let tcfg = raw.get("text_config").filter(|v| v.is_object());
    let rope_params = vcfg
        .and_then(|v| v.get("rope_parameters"))
        .filter(|v| v.is_object());

    let get_u32 = |obj: Option<&Value>, key: &str, default: u32| -> u32 {
        obj.and_then(|o| o.get(key))
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or(default)
    };

    let standardize = vcfg
        .and_then(|v| v.get("standardize"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let rope_theta = rope_params
        .and_then(|rp| rp.get("rope_theta"))
        .and_then(|v| v.as_f64())
        .or_else(|| vcfg.and_then(|v| v.get("rope_theta")).and_then(|v| v.as_f64()))
        .unwrap_or(100.0) as f32;

    let rms_norm_eps = vcfg
        .and_then(|v| v.get("rms_norm_eps"))
        .and_then(|v| v.as_f64())
        .unwrap_or(1e-6) as f32;

    let default_output_length = vcfg
        .and_then(|v| v.get("default_output_length"))
        .and_then(|v| v.as_u64())
        .or_else(|| raw.get("vision_soft_tokens_per_image").and_then(|v| v.as_u64()))
        .unwrap_or(280) as u32;

    VisionMeta {
        hidden_size: get_u32(vcfg, "hidden_size", 1152),
        intermediate_size: get_u32(vcfg, "intermediate_size", 4304),
        num_layers: get_u32(vcfg, "num_hidden_layers", 27),
        num_heads: get_u32(vcfg, "num_attention_heads", 16),
        head_dim: get_u32(vcfg, "head_dim", 72),
        patch_size: get_u32(vcfg, "patch_size", 16),
        pooling_kernel_size: get_u32(vcfg, "pooling_kernel_size", 3),
        position_embedding_size: get_u32(vcfg, "position_embedding_size", 10240),
        proj_out_dim: get_u32(tcfg, "hidden_size", 2816),
        standardize: if standardize { 1 } else { 0 },
        image_token_id: raw
            .get("image_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(258880) as u32,
        rope_theta,
        rms_norm_eps,
        default_output_length,
    }
}

fn add_from_reader(
    writer: &mut FlatBinaryWriter,
    dst_name: &str,
    reader: &SafetensorsSource,
    src_name: &str,
) -> Result<()> {
    let meta = reader.tensor_meta(src_name)?;
    let (dtype_id, elem_sz) = safetensors_dtype_to_g4(meta.dtype)?;
    let numel: usize = if meta.shape.is_empty() {
        1
    } else {
        meta.shape.iter().product()
    };
    if numel * elem_sz != meta.nbytes {
        bail!(
            "Size mismatch for {src_name}: shape={:?}*{elem_sz} != {}",
            meta.shape,
            meta.nbytes
        );
    }
    let shape: Vec<i64> = meta.shape.iter().map(|&d| d as i64).collect();
    let expected = meta.nbytes as u64;
    let written = writer.add_streaming(dst_name, dtype_id, shape, |out| {
        reader.copy_to(src_name, out)
    })?;
    if written != expected {
        bail!("Short write for {dst_name}: expected {expected}, wrote {written}");
    }
    Ok(())
}

fn add_coalesced_from_reader(
    writer: &mut FlatBinaryWriter,
    dst_name: &str,
    reader: &SafetensorsSource,
    src_names: &[String],
    out_shape: Vec<i64>,
) -> Result<()> {
    if src_names.is_empty() {
        bail!("Empty src_names for coalesced tensor {dst_name}");
    }
    let dt0 = reader.tensor_meta(&src_names[0])?.dtype;
    let (dtype_id, elem_sz) = safetensors_dtype_to_g4(dt0)?;
    for s in src_names {
        let dt = reader.tensor_meta(s)?.dtype;
        if dt != dt0 {
            bail!("Dtype mismatch coalescing {dst_name}: {s} is {dt:?} vs {dt0:?}");
        }
    }
    let numel: usize = out_shape.iter().map(|&d| d as usize).product();
    let expected = (numel * elem_sz) as u64;
    let written = writer.add_streaming(dst_name, dtype_id, out_shape.clone(), |out| {
        let mut tot = 0u64;
        for s in src_names {
            tot += reader.copy_to(s, out)?;
        }
        Ok(tot)
    })?;
    if written != expected {
        bail!(
            "Coalesced size mismatch for {dst_name}: shape={out_shape:?}*{elem_sz} != {written}"
        );
    }
    Ok(())
}

fn mark_tensor(
    reader: &SafetensorsSource,
    consumed: &mut HashSet<String>,
    name: String,
) -> Result<String> {
    if !reader.contains(&name) {
        bail!("Missing expected tensor: {name}");
    }
    if !consumed.insert(name.clone()) {
        bail!("Duplicate tensor consumption: {name}");
    }
    Ok(name)
}

pub fn pack_gemma4_nvfp4(
    src_path: &Path,
    out_path: &Path,
    num_layers_opt: Option<usize>,
    num_experts_opt: Option<usize>,
) -> Result<()> {
    let t0 = Instant::now();
    let reader = SafetensorsSource::open(src_path)?;
    let text_cfg = load_text_config(&reader.model_dir);

    let lm_prefix = if reader.contains("model.language_model.embed_tokens.weight") {
        "model.language_model."
    } else {
        "model."
    };

    let num_layers = if let Some(n) = num_layers_opt {
        n
    } else if let Some(n) = text_cfg.get("num_hidden_layers").and_then(|v| v.as_u64()) {
        n as usize
    } else {
        let mut detected = 0usize;
        while reader.contains(&format!("{lm_prefix}layers.{detected}.input_layernorm.weight")) {
            detected += 1;
        }
        if detected > 0 { detected } else { 30 }
    };

    let has_router = reader.contains(&format!("{lm_prefix}layers.0.router.proj.weight"));
    let cfg_enable_moe = text_cfg.get("enable_moe_block").and_then(|v| v.as_bool());
    let is_moe = cfg_enable_moe != Some(false) && has_router;

    let num_experts = if is_moe {
        if let Some(e) = num_experts_opt {
            e
        } else if let Some(e) = text_cfg.get("num_experts").and_then(|v| v.as_u64()) {
            e as usize
        } else {
            reader
                .tensor_meta(&format!("{lm_prefix}layers.0.router.proj.weight"))?
                .shape[0]
        }
    } else {
        0
    };

    let mut stripped_set: HashSet<String> = reader
        .tensors
        .keys()
        .filter(|k| STRIP_MULTIMODAL_PREFIXES.iter().any(|p| k.starts_with(p)))
        .cloned()
        .collect();
    let mut consumed: HashSet<String> = HashSet::new();

    // Pre-count exact number of output tensors
    let mut expected_n = 2usize;
    for l in 0..num_layers {
        let p = format!("{lm_prefix}layers.{l}.");
        let has_v = reader.contains(&format!("{p}self_attn.v_proj.weight"));
        if is_moe {
            expected_n += 8 + 3 + (if has_v { 12 } else { 10 }) + 12 + 12;
        } else {
            let n_norms = 4 + usize::from(reader.contains(&format!("{p}layer_scalar")));
            let n_attn = 2
                + (if has_v { 8 } else { 6 })
                + usize::from(reader.contains(&format!("{p}self_attn.k_scale")))
                + usize::from(reader.contains(&format!("{p}self_attn.v_scale")));
            let mut n_mlp = 0usize;
            for proj_src in ["gate_proj", "up_proj", "down_proj"] {
                n_mlp += 3
                    + usize::from(
                        reader.contains(&format!("{p}mlp.{proj_src}.input_global_scale")),
                    );
            }
            expected_n += n_norms + n_attn + n_mlp;
        }
    }

    let mut writer = FlatBinaryWriter::new_gemma4(out_path, G4FP4_MAGIC, expected_n, Vec::new())?;

    let emb = mark_tensor(&reader, &mut consumed, format!("{lm_prefix}embed_tokens.weight"))?;
    add_from_reader(&mut writer, "embed_tokens", &reader, &emb)?;
    let norm = mark_tensor(&reader, &mut consumed, format!("{lm_prefix}norm.weight"))?;
    add_from_reader(&mut writer, "norm", &reader, &norm)?;

    for l in 0..num_layers {
        let p = format!("{lm_prefix}layers.{l}.");
        if is_moe {
            for (src_suf, dst_suf) in [
                ("input_layernorm.weight", "input_layernorm"),
                ("post_attention_layernorm.weight", "post_attention_layernorm"),
                ("pre_feedforward_layernorm.weight", "pre_feedforward_layernorm"),
                ("post_feedforward_layernorm.weight", "post_feedforward_layernorm"),
                ("pre_feedforward_layernorm_2.weight", "pre_feedforward_layernorm_2"),
                ("post_feedforward_layernorm_1.weight", "post_feedforward_layernorm_1"),
                ("post_feedforward_layernorm_2.weight", "post_feedforward_layernorm_2"),
                ("layer_scalar", "layer_scalar"),
            ] {
                let s = mark_tensor(&reader, &mut consumed, format!("{p}{src_suf}"))?;
                add_from_reader(&mut writer, &format!("L{l}.{dst_suf}"), &reader, &s)?;
            }

            for (src_suf, dst_suf) in [
                ("router.proj.weight", "router.proj"),
                ("router.scale", "router.scale"),
                ("router.per_expert_scale", "router.per_expert_scale"),
            ] {
                let s = mark_tensor(&reader, &mut consumed, format!("{p}{src_suf}"))?;
                add_from_reader(&mut writer, &format!("L{l}.{dst_suf}"), &reader, &s)?;
            }

            for (src_suf, dst_suf) in [
                ("self_attn.q_norm.weight", "attn.q_norm"),
                ("self_attn.k_norm.weight", "attn.k_norm"),
                ("self_attn.q_proj.weight", "attn.q_proj"),
                ("self_attn.q_proj.weight_scale", "attn.q_proj.weight_scale"),
                ("self_attn.k_proj.weight", "attn.k_proj"),
                ("self_attn.k_proj.weight_scale", "attn.k_proj.weight_scale"),
            ] {
                let s = mark_tensor(&reader, &mut consumed, format!("{p}{src_suf}"))?;
                add_from_reader(&mut writer, &format!("L{l}.{dst_suf}"), &reader, &s)?;
            }
            if reader.contains(&format!("{p}self_attn.v_proj.weight")) {
                let sv = mark_tensor(&reader, &mut consumed, format!("{p}self_attn.v_proj.weight"))?;
                add_from_reader(&mut writer, &format!("L{l}.attn.v_proj"), &reader, &sv)?;
                let svs = mark_tensor(
                    &reader,
                    &mut consumed,
                    format!("{p}self_attn.v_proj.weight_scale"),
                )?;
                add_from_reader(
                    &mut writer,
                    &format!("L{l}.attn.v_proj.weight_scale"),
                    &reader,
                    &svs,
                )?;
            }
            for (src_suf, dst_suf) in [
                ("self_attn.o_proj.weight", "attn.o_proj"),
                ("self_attn.o_proj.weight_scale", "attn.o_proj.weight_scale"),
                ("self_attn.k_scale", "attn.k_scale"),
                ("self_attn.v_scale", "attn.v_scale"),
            ] {
                let s = mark_tensor(&reader, &mut consumed, format!("{p}{src_suf}"))?;
                add_from_reader(&mut writer, &format!("L{l}.{dst_suf}"), &reader, &s)?;
            }

            for (proj_src, proj_dst) in [
                ("gate_proj", "gate"),
                ("up_proj", "up"),
                ("down_proj", "down"),
            ] {
                for (suf_src, suf_dst) in [
                    ("weight_packed", "packed"),
                    ("weight_scale", "scale"),
                    ("weight_global_scale", "wgs"),
                    ("input_global_scale", "igs"),
                ] {
                    let s = mark_tensor(
                        &reader,
                        &mut consumed,
                        format!("{p}mlp.{proj_src}.{suf_src}"),
                    )?;
                    add_from_reader(
                        &mut writer,
                        &format!("L{l}.mlp.{proj_dst}_{suf_dst}"),
                        &reader,
                        &s,
                    )?;
                }
            }

            for (proj_src, proj_dst) in [
                ("gate_proj", "gate"),
                ("up_proj", "up"),
                ("down_proj", "down"),
            ] {
                for (suf_src, suf_dst, collapse_scalar) in [
                    ("weight_packed", "packed", false),
                    ("weight_scale", "scale", false),
                    ("weight_global_scale", "wgs", true),
                    ("input_global_scale", "igs", true),
                ] {
                    let mut src_list = Vec::with_capacity(num_experts);
                    for e in 0..num_experts {
                        src_list.push(mark_tensor(
                            &reader,
                            &mut consumed,
                            format!("{p}experts.{e}.{proj_src}.{suf_src}"),
                        )?);
                    }
                    let s0 = &reader.tensor_meta(&src_list[0])?.shape;
                    let out_shape = if collapse_scalar {
                        vec![num_experts as i64]
                    } else {
                        let mut sh = Vec::with_capacity(1 + s0.len());
                        sh.push(num_experts as i64);
                        sh.extend(s0.iter().map(|&d| d as i64));
                        sh
                    };
                    add_coalesced_from_reader(
                        &mut writer,
                        &format!("L{l}.exp.{proj_dst}_{suf_dst}"),
                        &reader,
                        &src_list,
                        out_shape,
                    )?;
                }
            }
        } else {
            for (src_suf, dst_suf) in [
                ("input_layernorm.weight", "input_layernorm"),
                ("post_attention_layernorm.weight", "post_attention_layernorm"),
                ("pre_feedforward_layernorm.weight", "pre_feedforward_layernorm"),
                ("post_feedforward_layernorm.weight", "post_feedforward_layernorm"),
            ] {
                let s = mark_tensor(&reader, &mut consumed, format!("{p}{src_suf}"))?;
                add_from_reader(&mut writer, &format!("L{l}.{dst_suf}"), &reader, &s)?;
            }
            if reader.contains(&format!("{p}layer_scalar")) {
                let s = mark_tensor(&reader, &mut consumed, format!("{p}layer_scalar"))?;
                add_from_reader(&mut writer, &format!("L{l}.layer_scalar"), &reader, &s)?;
            }

            for (src_suf, dst_suf) in [
                ("self_attn.q_norm.weight", "attn.q_norm"),
                ("self_attn.k_norm.weight", "attn.k_norm"),
                ("self_attn.q_proj.weight", "attn.q_proj"),
                ("self_attn.q_proj.weight_scale", "attn.q_proj.weight_scale"),
                ("self_attn.k_proj.weight", "attn.k_proj"),
                ("self_attn.k_proj.weight_scale", "attn.k_proj.weight_scale"),
            ] {
                let s = mark_tensor(&reader, &mut consumed, format!("{p}{src_suf}"))?;
                add_from_reader(&mut writer, &format!("L{l}.{dst_suf}"), &reader, &s)?;
            }
            if reader.contains(&format!("{p}self_attn.v_proj.weight")) {
                let sv = mark_tensor(&reader, &mut consumed, format!("{p}self_attn.v_proj.weight"))?;
                add_from_reader(&mut writer, &format!("L{l}.attn.v_proj"), &reader, &sv)?;
                let svs = mark_tensor(
                    &reader,
                    &mut consumed,
                    format!("{p}self_attn.v_proj.weight_scale"),
                )?;
                add_from_reader(
                    &mut writer,
                    &format!("L{l}.attn.v_proj.weight_scale"),
                    &reader,
                    &svs,
                )?;
            }
            for (src_suf, dst_suf) in [
                ("self_attn.o_proj.weight", "attn.o_proj"),
                ("self_attn.o_proj.weight_scale", "attn.o_proj.weight_scale"),
            ] {
                let s = mark_tensor(&reader, &mut consumed, format!("{p}{src_suf}"))?;
                add_from_reader(&mut writer, &format!("L{l}.{dst_suf}"), &reader, &s)?;
            }
            if reader.contains(&format!("{p}self_attn.k_scale")) {
                let s = mark_tensor(&reader, &mut consumed, format!("{p}self_attn.k_scale"))?;
                add_from_reader(&mut writer, &format!("L{l}.attn.k_scale"), &reader, &s)?;
            }
            if reader.contains(&format!("{p}self_attn.v_scale")) {
                let s = mark_tensor(&reader, &mut consumed, format!("{p}self_attn.v_scale"))?;
                add_from_reader(&mut writer, &format!("L{l}.attn.v_scale"), &reader, &s)?;
            }

            for (proj_src, proj_dst) in [
                ("gate_proj", "gate"),
                ("up_proj", "up"),
                ("down_proj", "down"),
            ] {
                for (suf_src, suf_dst) in [
                    ("weight_packed", "packed"),
                    ("weight_scale", "scale"),
                    ("weight_global_scale", "wgs"),
                ] {
                    let s = mark_tensor(
                        &reader,
                        &mut consumed,
                        format!("{p}mlp.{proj_src}.{suf_src}"),
                    )?;
                    add_from_reader(
                        &mut writer,
                        &format!("L{l}.mlp.{proj_dst}_{suf_dst}"),
                        &reader,
                        &s,
                    )?;
                }
                let igs_key = format!("{p}mlp.{proj_src}.input_global_scale");
                if reader.contains(&igs_key) {
                    let s = mark_tensor(&reader, &mut consumed, igs_key)?;
                    add_from_reader(&mut writer, &format!("L{l}.mlp.{proj_dst}_igs"), &reader, &s)?;
                }
            }
        }

        if (l + 1) % 5 == 0 || (l + 1) == num_layers {
            writer.flush_and_evict()?;
            reader.advise_dontneed();
            eprintln!(
                "  [g4fp4] packed layers 0..{l} ({:.1}s, {:.3} GB)",
                t0.elapsed().as_secs_f64(),
                writer.cur_off() as f64 / 1e9
            );
        }
    }

    if !is_moe {
        for k in reader.tensors.keys() {
            if !consumed.contains(k)
                && !stripped_set.contains(k)
                && (k.ends_with(".input_global_scale") || k.ends_with(".weight_shape"))
            {
                stripped_set.insert(k.clone());
            }
        }
    }

    let mut unaccounted: Vec<&String> = reader
        .tensors
        .keys()
        .filter(|k| !consumed.contains(*k) && !stripped_set.contains(*k))
        .collect();
    if !unaccounted.is_empty() {
        unaccounted.sort();
        bail!(
            "Unaccounted tensors in {}: {:?}",
            src_path.display(),
            &unaccounted[..unaccounted.len().min(10)]
        );
    }

    let (n_tensors, total_size) = writer.finalize()?;
    drop(reader);
    evict_page_cache(src_path, false);
    evict_page_cache(out_path, true);
    eprintln!(
        "[g4fp4] done: {} tensors, {} bytes ({:.3} GiB) in {:.3}s",
        n_tensors,
        total_size,
        total_size as f64 / (1024.0 * 1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

pub fn pack_gemma4_assistant(
    src_path: &Path,
    out_path: &Path,
    num_layers_opt: Option<usize>,
) -> Result<()> {
    let t0 = Instant::now();
    let reader = SafetensorsSource::open(src_path)?;
    let num_layers = if let Some(n) = num_layers_opt {
        n
    } else {
        let text_cfg = load_text_config(&reader.model_dir);
        text_cfg
            .get("num_hidden_layers")
            .and_then(|v| v.as_u64())
            .unwrap_or(4) as usize
    };
    let mut consumed = HashSet::new();
    let expected_n = 4 + num_layers * 11;
    let mut writer = FlatBinaryWriter::new_gemma4(out_path, G4AS_MAGIC, expected_n, Vec::new())?;

    for (dst, src) in [
        ("embed_tokens", "model.embed_tokens.weight"),
        ("norm", "model.norm.weight"),
        ("pre_projection", "pre_projection.weight"),
        ("post_projection", "post_projection.weight"),
    ] {
        let s = mark_tensor(&reader, &mut consumed, src.to_string())?;
        add_from_reader(&mut writer, dst, &reader, &s)?;
    }

    for l in 0..num_layers {
        let p = format!("model.layers.{l}.");
        for (src_suf, dst_suf) in [
            ("input_layernorm.weight", "input_layernorm"),
            ("post_attention_layernorm.weight", "post_attention_layernorm"),
            ("pre_feedforward_layernorm.weight", "pre_feedforward_layernorm"),
            ("post_feedforward_layernorm.weight", "post_feedforward_layernorm"),
            ("layer_scalar", "layer_scalar"),
            ("self_attn.q_norm.weight", "attn.q_norm"),
            ("self_attn.q_proj.weight", "attn.q_proj"),
            ("self_attn.o_proj.weight", "attn.o_proj"),
            ("mlp.gate_proj.weight", "mlp.gate_proj"),
            ("mlp.up_proj.weight", "mlp.up_proj"),
            ("mlp.down_proj.weight", "mlp.down_proj"),
        ] {
            let s = mark_tensor(&reader, &mut consumed, format!("{p}{src_suf}"))?;
            add_from_reader(&mut writer, &format!("L{l}.{dst_suf}"), &reader, &s)?;
        }
    }

    let mut unaccounted: Vec<&String> = reader
        .tensors
        .keys()
        .filter(|k| !consumed.contains(*k))
        .collect();
    if !unaccounted.is_empty() {
        unaccounted.sort();
        bail!(
            "Unaccounted tensors in {}: {:?}",
            src_path.display(),
            unaccounted
        );
    }

    let (n_tensors, total_size) = writer.finalize()?;
    drop(reader);
    evict_page_cache(src_path, false);
    evict_page_cache(out_path, true);
    eprintln!(
        "[g4as] done: {} tensors, {} bytes in {:.3}s",
        n_tensors,
        total_size,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

pub fn pack_gemma4_vision(src_path: &Path, out_path: &Path) -> Result<()> {
    let t0 = Instant::now();
    let reader = SafetensorsSource::open(src_path)?;
    let vmeta = load_vision_meta(&reader.model_dir);
    let num_layers = vmeta.num_layers as usize;
    let mut consumed = HashSet::new();

    let mark_bf16 = |consumed: &mut HashSet<String>, name: String| -> Result<String> {
        let m = reader.tensor_meta(&name)?;
        if m.dtype != Dtype::BF16 {
            bail!("Expected BF16 for vision tensor {name}, got {:?}", m.dtype);
        }
        if !consumed.insert(name.clone()) {
            bail!("Duplicate vision tensor consumption: {name}");
        }
        Ok(name)
    };

    let mark_linear = |consumed: &mut HashSet<String>, prefix: &str, proj: &str| -> Result<String> {
        let cand_wrapped = format!("{prefix}{proj}.linear.weight");
        if reader.contains(&cand_wrapped) {
            mark_bf16(consumed, cand_wrapped)
        } else {
            mark_bf16(consumed, format!("{prefix}{proj}.weight"))
        }
    };

    let has_std = reader.contains("model.vision_tower.std_bias")
        && reader.contains("model.vision_tower.std_scale");
    let expected_n = (if has_std { 5 } else { 3 }) + num_layers * 13;
    let meta_bytes = vmeta.to_bytes().to_vec();

    let mut writer = FlatBinaryWriter::new_gemma4(out_path, G4VIS_MAGIC, expected_n, meta_bytes)?;

    let s0 = mark_bf16(
        &mut consumed,
        "model.vision_tower.patch_embedder.input_proj.weight".to_string(),
    )?;
    add_from_reader(&mut writer, "patch_embedder.input_proj", &reader, &s0)?;
    let s1 = mark_bf16(
        &mut consumed,
        "model.vision_tower.patch_embedder.position_embedding_table".to_string(),
    )?;
    add_from_reader(
        &mut writer,
        "patch_embedder.position_embedding_table",
        &reader,
        &s1,
    )?;
    if has_std {
        let sb = mark_bf16(&mut consumed, "model.vision_tower.std_bias".to_string())?;
        add_from_reader(&mut writer, "std_bias", &reader, &sb)?;
        let ss = mark_bf16(&mut consumed, "model.vision_tower.std_scale".to_string())?;
        add_from_reader(&mut writer, "std_scale", &reader, &ss)?;
    }
    let s_proj = mark_bf16(
        &mut consumed,
        "model.embed_vision.embedding_projection.weight".to_string(),
    )?;
    add_from_reader(
        &mut writer,
        "embed_vision.embedding_projection",
        &reader,
        &s_proj,
    )?;

    for l in 0..num_layers {
        let p = format!("model.vision_tower.encoder.layers.{l}.");
        for (src_suf, dst_suf) in [
            ("input_layernorm.weight", "input_layernorm"),
            ("post_attention_layernorm.weight", "post_attention_layernorm"),
            ("pre_feedforward_layernorm.weight", "pre_feedforward_layernorm"),
            ("post_feedforward_layernorm.weight", "post_feedforward_layernorm"),
            ("self_attn.q_norm.weight", "attn.q_norm"),
            ("self_attn.k_norm.weight", "attn.k_norm"),
        ] {
            let s = mark_bf16(&mut consumed, format!("{p}{src_suf}"))?;
            add_from_reader(&mut writer, &format!("L{l}.{dst_suf}"), &reader, &s)?;
        }
        let sa_pref = format!("{p}self_attn.");
        for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            let s = mark_linear(&mut consumed, &sa_pref, proj)?;
            add_from_reader(&mut writer, &format!("L{l}.attn.{proj}"), &reader, &s)?;
        }
        let mlp_pref = format!("{p}mlp.");
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let s = mark_linear(&mut consumed, &mlp_pref, proj)?;
            add_from_reader(&mut writer, &format!("L{l}.mlp.{proj}"), &reader, &s)?;
        }

        if (l + 1) % 9 == 0 || (l + 1) == num_layers {
            writer.flush_and_evict()?;
            reader.advise_dontneed();
            eprintln!(
                "  [g4vis] packed vision layers 0..{l} ({:.1}s, {:.1} MB)",
                t0.elapsed().as_secs_f64(),
                writer.cur_off() as f64 / 1e6
            );
        }
    }

    let mut unaccounted: Vec<&String> = reader
        .tensors
        .keys()
        .filter(|k| {
            (k.starts_with("model.vision_tower.")
                || k.starts_with("model.embed_vision.")
                || k.starts_with("model.vision_embedder."))
                && !consumed.contains(*k)
        })
        .collect();
    if !unaccounted.is_empty() {
        unaccounted.sort();
        bail!(
            "Unaccounted vision tensors in {}: {:?}",
            src_path.display(),
            &unaccounted[..unaccounted.len().min(10)]
        );
    }

    let (n_tensors, total_size) = writer.finalize()?;
    drop(reader);
    evict_page_cache(src_path, false);
    evict_page_cache(out_path, true);
    eprintln!(
        "[g4vis] done: {} tensors, {} bytes in {:.3}s ({:.1} ms)",
        n_tensors,
        total_size,
        t0.elapsed().as_secs_f64(),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    Ok(())
}

pub fn verify_packed_file(packed_path: &Path, src_path: Option<&Path>) -> Result<()> {
    let file = File::open(packed_path)
        .with_context(|| format!("open packed file {}", packed_path.display()))?;
    let actual_size = file.metadata()?.len();
    let mut hdr_raw = [0u8; HEADER_SIZE];
    file.read_exact_at(&mut hdr_raw, 0)?;
    let (magic, version, n_tensors, data_offset, total_size) = parse_header(&hdr_raw)?;

    let is_q4iq = magic == Q4IQ_MAGIC;
    if magic != G4FP4_MAGIC && magic != G4AS_MAGIC && magic != G4VIS_MAGIC && !is_q4iq {
        bail!("Unknown magic: 0x{magic:016X}");
    }
    if version != FORMAT_VERSION {
        bail!("Bad version: {version}");
    }
    if total_size != actual_size {
        bail!("Size mismatch: hdr={total_size} vs file={actual_size}");
    }
    if data_offset % 64 != 0 {
        bail!("data_offset not 64B aligned: {data_offset}");
    }
    if !is_q4iq {
        if total_size % 64 != 0 {
            bail!("Total size not 64B aligned: {total_size}");
        }
        let extra = if magic == G4VIS_MAGIC { VIS_META_SIZE } else { 0 };
        let expected_off = align64(HEADER_SIZE + (n_tensors as usize) * ENTRY_SIZE + extra) as u64;
        if data_offset != expected_off {
            bail!("Unexpected data_offset: {data_offset} != {expected_off}");
        }
    } else if data_offset != Q4IQ_HEADER_RESERVE as u64 {
        bail!("Unexpected Q4IQ data_offset: {data_offset} != {Q4IQ_HEADER_RESERVE}");
    }

    let table_len = (n_tensors as usize) * ENTRY_SIZE;
    let mut table_raw = vec![0u8; table_len];
    file.read_exact_at(&mut table_raw, HEADER_SIZE as u64)?;

    let mut entries = HashMap::with_capacity(n_tensors as usize);
    let mut dtype_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut prev_end = data_offset;
    let mut payload_bytes: u64 = 0;

    for i in 0..n_tensors as usize {
        let e = parse_entry(&table_raw[i * ENTRY_SIZE..(i + 1) * ENTRY_SIZE])?;
        if entries.contains_key(&e.name) {
            bail!("Duplicate entry name: {}", e.name);
        }
        if e.offset % 64 != 0 {
            bail!("Tensor {} not 64B aligned: {}", e.name, e.offset);
        }
        if e.offset < prev_end {
            bail!("Overlap at {}: {} < {}", e.name, e.offset, prev_end);
        }
        if e.offset + e.nbytes > total_size {
            bail!("Tensor {} exceeds file size", e.name);
        }
        if !is_q4iq {
            let elem_sz = dtype_elem_size(e.dtype)
                .ok_or_else(|| anyhow!("Unknown dtype_id {} for {}", e.dtype, e.name))?;
            let numel: u64 = e.shape.iter().map(|&d| d as u64).product();
            let expected_nb = numel * (elem_sz as u64);
            if e.nbytes != expected_nb {
                bail!(
                    "Byte count mismatch for {}: {} != {}",
                    e.name,
                    e.nbytes,
                    expected_nb
                );
            }
            let dname = dtype_name(e.dtype).unwrap().to_string();
            *dtype_counts.entry(dname).or_insert(0) += 1;
        } else {
            let dname = crate::gguf::ggml_type_info(e.dtype)
                .map(|i| i.name.to_string())
                .unwrap_or_else(|| format!("GGML_{}", e.dtype));
            *dtype_counts.entry(dname).or_insert(0) += 1;
        }
        prev_end = e.offset + e.nbytes;
        payload_bytes += e.nbytes;
        entries.insert(e.name.clone(), e);
    }

    let mut spot_passed = 0usize;
    if let Some(src) = src_path {
        if !is_q4iq {
            let reader = SafetensorsSource::open(src)?;
            let candidates: &[(&str, &str)] = if magic == G4VIS_MAGIC {
                &[
                    (
                        "patch_embedder.input_proj",
                        "model.vision_tower.patch_embedder.input_proj.weight",
                    ),
                    (
                        "patch_embedder.position_embedding_table",
                        "model.vision_tower.patch_embedder.position_embedding_table",
                    ),
                    (
                        "embed_vision.embedding_projection",
                        "model.embed_vision.embedding_projection.weight",
                    ),
                ]
            } else if magic == G4AS_MAGIC {
                &[
                    ("embed_tokens", "model.embed_tokens.weight"),
                    ("pre_projection", "pre_projection.weight"),
                    ("post_projection", "post_projection.weight"),
                ]
            } else {
                &[
                    ("embed_tokens", "model.language_model.embed_tokens.weight"),
                    ("embed_tokens", "model.embed_tokens.weight"),
                    ("norm", "model.language_model.norm.weight"),
                    ("norm", "model.norm.weight"),
                ]
            };
            for &(dst_name, src_name) in candidates {
                if let (Some(entry), true) = (entries.get(dst_name), reader.contains(src_name)) {
                    let src_bytes = reader.tensor_slice(src_name)?;
                    let check_len = src_bytes.len().min(4096);
                    let mut dst_buf = vec![0u8; check_len];
                    file.read_exact_at(&mut dst_buf, entry.offset)?;
                    if dst_buf != src_bytes[..check_len] {
                        bail!("Byte mismatch on spot check {dst_name} vs {src_name}");
                    }
                    spot_passed += 1;
                }
            }
        }
    }

    fadvise_dontneed(file.as_raw_fd());
    let magic_ascii = String::from_utf8_lossy(&magic.to_le_bytes()).into_owned();
    println!(
        "OK magic={magic_ascii} version={version} n_tensors={n_tensors} data_offset={data_offset} total_size={total_size} payload_bytes={payload_bytes} spot_checks={spot_passed} dtypes={dtype_counts:?}"
    );
    Ok(())
}
