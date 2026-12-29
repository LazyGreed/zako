use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use super::gpu_profile::{select_gpu_profile, GpuProfile, GpuProfileSelection};

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Gemma 4 5:1 hybrid attention geometry (only 8 of 48 layers scale KV with `max_seq`).
pub const GEMMA4_HYBRID_NUM_LAYERS: u32 = 8;
pub const GEMMA4_HYBRID_NUM_KV_HEADS: u32 = 4;
pub const GEMMA4_HYBRID_HEAD_DIM: u32 = 512;
pub const GEMMA4_HYBRID_BASE_OVERHEAD_GIB: f64 = 1.2;

/// KV cache quantization formats matching `engines/zako/tools/zako_serving/model_configs.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum KvMode {
    Bf16,
    Fp16,
    #[default]
    Fp8,
    Int8,
    Int4,
    Fp4,
    Nvfp4,
    E2m1,
    Turbo4,
    Turbo3,
}

impl KvMode {
    pub fn bytes_per_element(self) -> f64 {
        match self {
            Self::Bf16 | Self::Fp16 => 2.0,
            Self::Fp8 | Self::Int8 => 1.0,
            Self::Int4 | Self::Fp4 | Self::E2m1 => 0.5,
            // NVFP4 (4-bit code + 1 FP8 scale byte per 16 elements): 9/16 = 0.5625 B/elem.
            Self::Nvfp4 => 9.0 / 16.0,
            Self::Turbo4 => 132.0 / 256.0,
            Self::Turbo3 => 100.0 / 256.0,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp16 => "fp16",
            Self::Fp8 => "fp8",
            Self::Int8 => "int8",
            Self::Int4 => "int4",
            Self::Fp4 => "fp4",
            Self::Nvfp4 => "nvfp4",
            Self::E2m1 => "e2m1",
            Self::Turbo4 => "turbo4",
            Self::Turbo3 => "turbo3",
        }
    }
}

/// Top-level worker pool configuration loaded from JSON (`--config`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerConfig {
    #[serde(default)]
    pub default_model: Option<String>,
    #[serde(default = "default_memory_budget_gib")]
    pub memory_budget_gib: f64,
    #[serde(default)]
    pub worker_secret: Option<String>,
    #[serde(default)]
    pub whisper_bin: Option<PathBuf>,
    #[serde(default)]
    pub whisper_model: Option<PathBuf>,
    #[serde(default = "default_shm_dir")]
    pub shm_dir: PathBuf,
    #[serde(default)]
    pub models: Vec<ModelPoolEntry>,
    /// Explicit hardware profile override. When unset, detection may fill it.
    #[serde(default)]
    pub gpu_profile: Option<GpuProfile>,
}

fn default_memory_budget_gib() -> f64 {
    105.0
}

fn default_shm_dir() -> PathBuf {
    PathBuf::from("/dev/shm")
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self {
            default_model: None,
            memory_budget_gib: default_memory_budget_gib(),
            worker_secret: None,
            whisper_bin: None,
            whisper_model: None,
            shm_dir: default_shm_dir(),
            models: Vec::new(),
            gpu_profile: None,
        }
    }
}

impl WorkerConfig {
    pub fn from_json_file(path: &std::path::Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read config {}: {e}", path.display()))?;
        serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse config {}: {e}", path.display()))
    }

    /// Resolve the hardware profile without mutating configuration. An explicit
    /// `gpu_profile` wins; missing or conflicting signals preserve it.
    pub fn resolve_gpu_profile(
        &self,
        identity: Option<&str>,
        capability: Option<(u32, u32)>,
        track: Option<&str>,
    ) -> GpuProfileSelection {
        select_gpu_profile(identity, capability, track, self.gpu_profile)
    }

    /// Fill `gpu_profile` only from agreeing hardware signals. Explicit overrides
    /// and missing or conflicting signals leave the configuration untouched.
    pub fn apply_detected_gpu_profile(
        &mut self,
        identity: Option<&str>,
        capability: Option<(u32, u32)>,
        track: Option<&str>,
    ) -> GpuProfileSelection {
        let selection = self.resolve_gpu_profile(identity, capability, track);
        if let GpuProfileSelection::Selected(profile) = selection {
            self.gpu_profile = Some(profile);
        }
        selection
    }
}

/// Per-model entry matching `worker-pool.json` plus explicit R2 fields.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelPoolEntry {
    pub model_id: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub track: Option<String>,
    #[serde(default)]
    pub family: Option<String>,
    #[serde(default)]
    pub weight_format: Option<String>,
    #[serde(default)]
    pub engine: Option<PathBuf>,
    #[serde(default)]
    pub model: Option<PathBuf>,
    #[serde(default)]
    pub assistant: Option<PathBuf>,
    #[serde(default)]
    pub tokenizer: Option<PathBuf>,
    #[serde(default)]
    pub vision: Option<PathBuf>,
    #[serde(default = "default_max_seq")]
    pub max_seq: u32,
    #[serde(default = "default_max_slots")]
    pub max_slots: u32,
    #[serde(default)]
    pub kv: KvMode,
    /// KeepL0 (arXiv:2612.38796): keep Layer 0 post-RoPE keys in BF16 while other tensors stay quantized.
    #[serde(default)]
    pub keep_l0_k: bool,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default = "default_lazy_load")]
    pub lazy_load: bool,
    #[serde(default, alias = "pin", alias = "keep_hot")]
    pub resident: bool,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub max_memory_gib: Option<f64>,
    #[serde(default = "default_idle_timeout_sec")]
    pub idle_timeout_sec: u64,
    #[serde(default)]
    pub sampling_preset: Option<String>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub vram_target_mib: Option<f64>,
    #[serde(default)]
    pub dflash: Option<PathBuf>,
    /// Optional explicit speculative verify/draft width (`--df-verify-t` for zako-core/zako-lamq14, `--gamma` for zako-gemma4).
    #[serde(default)]
    pub draft_len: Option<u32>,
    #[serde(default)]
    pub lora: Option<PathBuf>,
    #[serde(default)]
    pub lora_scale: Option<f32>,
    #[serde(default)]
    pub extra_args: Vec<String>,
    #[serde(default)]
    pub supports_vision: Option<bool>,
    #[serde(default)]
    pub supports_audio: Option<bool>,
    #[serde(default)]
    pub supports_embed: Option<bool>,
    #[serde(default)]
    pub supports_rerank: Option<bool>,
    #[serde(default)]
    pub embed_dim: Option<u32>,
    #[serde(default)]
    pub supports_thinking: Option<bool>,
    #[serde(default)]
    pub reasoning_efforts: Option<Vec<String>>,
    #[serde(default)]
    pub weights_gib: Option<f64>,
    #[serde(default)]
    pub dflash_gib: Option<f64>,
    #[serde(default)]
    pub runtime_overhead_gib: Option<f64>,
    #[serde(default)]
    pub base_overhead_gib: Option<f64>,
    #[serde(default)]
    pub num_layers: Option<u32>,
    #[serde(default)]
    pub num_kv_heads: Option<u32>,
    #[serde(default)]
    pub head_dim: Option<u32>,
    /// Optional explicit paged/shared KV pool budget in GiB (overrides static max_slots * max_ctx estimate).
    #[serde(default)]
    pub kv_pool_gib: Option<f64>,
    /// Optional fractional KV pool utilization override in (0.0, 1.0] (defaults to 1.0 static).
    #[serde(default)]
    pub kv_pool_utilization: Option<f64>,
}

fn default_max_seq() -> u32 {
    32768
}
fn default_max_slots() -> u32 {
    1
}
fn default_lazy_load() -> bool {
    true
}
fn default_idle_timeout_sec() -> u64 {
    300
}

impl ModelPoolEntry {
    pub fn supports_vision(&self) -> bool {
        self.supports_vision
            .unwrap_or_else(|| self.vision.is_some())
    }

    pub fn supports_audio(&self) -> bool {
        if let Some(flag) = self.supports_audio {
            return flag;
        }
        self.vision
            .as_deref()
            .is_some_and(zako_mm::inspect_g4vis_supports_audio)
    }

    pub fn supports_embed(&self) -> bool {
        if let Some(flag) = self.supports_embed {
            return flag;
        }
        matches!(
            self.track.as_deref().map(|s| s.to_ascii_lowercase()).as_deref(),
            Some("embed")
        )
    }

    pub fn supports_rerank(&self) -> bool {
        if let Some(flag) = self.supports_rerank {
            return flag;
        }
        matches!(
            self.track.as_deref().map(|s| s.to_ascii_lowercase()).as_deref(),
            Some("rerank")
        )
    }

    /// Return true when this entry targets `zako-lamq14` (via track, engine binary, or logical model name).
    pub fn is_lamq14(&self) -> bool {
        let track = self.track.as_deref().unwrap_or("").to_ascii_lowercase();
        if track == "lamq14" {
            return true;
        }
        if let Some(ref eng) = self.engine {
            if eng
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|s| s.to_ascii_lowercase().contains("lamq14"))
            {
                return true;
            }
        }
        self.model
            .as_ref()
            .and_then(|p| p.to_str())
            .is_some_and(|s| s.to_ascii_lowercase().contains("lamq14"))
    }

    /// Resolve engine binary path: explicit `entry.engine` first, else infer from `track`/`model`.
    pub fn resolve_engine_binary(&self) -> Option<PathBuf> {
        if let Some(ref p) = self.engine {
            return Some(p.clone());
        }
        let track = self.track.as_deref().unwrap_or("").to_ascii_lowercase();
        let bin_name = if track == "embed" || track == "rerank" {
            "zako-embed"
        } else if track == "glimmer" || self.is_glimmer() {
            "zako-glimmer"
        } else if track == "gemma4" || self.is_gemma4() {
            "zako-gemma4"
        } else if self.is_lamq14() {
            "zako-lamq14"
        } else {
            // gb10 / core / auto with .q4iq or .gguf -> zako-core
            "zako-core"
        };
        let rel = PathBuf::from("engines/zako").join(bin_name);
        if rel.exists() {
            return Some(rel);
        }
        if let Ok(cwd) = std::env::current_dir() {
            let cand = cwd.join("engines/zako").join(bin_name);
            if cand.exists() {
                return Some(cand);
            }
        }
        Some(rel)
    }

    /// Resolve `entry.model` to a concrete filesystem path using `models_dir` when `entry.model`
    /// is a logical model name (e.g. `qwen4-35b-a3b-lamq14`) rather than an existing path.
    pub fn resolve_model_path_in(&self, models_dir: &std::path::Path) -> Option<PathBuf> {
        if let Some(ref p) = self.model {
            if p.exists() {
                return Some(p.clone());
            }
            let raw = p.to_string_lossy();
            let looks_like_path = raw.contains('/') || raw.contains('\\');
            if !looks_like_path {
                if self.is_lamq14() {
                    if let Some(dir) = find_lamq14_dir(models_dir) {
                        return Some(dir);
                    }
                } else if self.is_glimmer() {
                    if let Some(found) = find_glimmer_model_path(models_dir) {
                        return Some(found);
                    }
                } else if self.is_gemma4() {
                    if let Some(found) = find_gemma4_model_path(models_dir, self.is_gemma4_hybrid())
                    {
                        return Some(found);
                    }
                }
            }
            return Some(p.clone());
        }
        if self.is_lamq14() {
            return find_lamq14_dir(models_dir);
        }
        None
    }

    pub fn resolve_model_path(&self) -> Option<PathBuf> {
        let models_dir = default_models_dir();
        self.resolve_model_path_in(&models_dir)
    }

    /// Resolve tokenizer directory/file: explicit `entry.tokenizer` first, else alongside the
    /// resolved model path, else family-matched directory inside `models_dir`.
    pub fn resolve_tokenizer_path_in(&self, models_dir: &std::path::Path) -> Option<PathBuf> {
        if let Some(ref p) = self.tokenizer {
            return Some(p.clone());
        }
        if let Some(mp) = self.resolve_model_path_in(models_dir) {
            let base = if mp.is_dir() {
                Some(mp.as_path())
            } else {
                mp.parent()
            };
            if let Some(dir) = base {
                if has_tokenizer_json(dir) {
                    return Some(dir.to_path_buf());
                }
                let sub = dir.join("tokenizer");
                if has_tokenizer_json(&sub) {
                    return Some(sub);
                }
            }
        }
        find_family_tokenizer_dir(models_dir, self.is_gemma4(), self.is_glimmer())
    }

    pub fn resolve_tokenizer_path(&self) -> Option<PathBuf> {
        let models_dir = default_models_dir();
        self.resolve_tokenizer_path_in(&models_dir)
    }

    pub fn effective_sampling_preset(&self) -> &str {
        if let Some(ref p) = self.sampling_preset {
            let trimmed = p.trim();
            if !trimmed.is_empty() {
                return trimmed;
            }
        }
        if self.is_glimmer() {
            "glimmer"
        } else if self.is_gemma4() {
            "gemma4"
        } else {
            "qwen4"
        }
    }

    pub fn effective_reasoning_effort(&self) -> &str {
        if !self.supports_thinking() {
            return "off";
        }
        self.reasoning_effort
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(if self.is_glimmer() { "xhigh" } else { "high" })
    }

    pub fn supports_thinking(&self) -> bool {
        if let Some(flag) = self.supports_thinking {
            return flag;
        }
        if let Some(ref efforts) = self.reasoning_efforts {
            return efforts.iter().any(|e| !e.eq_ignore_ascii_case("off"));
        }
        true
    }

    pub fn reasoning_efforts(&self) -> Vec<String> {
        if !self.supports_thinking() {
            return Vec::new();
        }
        if let Some(ref efforts) = self.reasoning_efforts {
            if !efforts.is_empty() {
                return efforts.clone();
            }
        }
        if self.is_glimmer() {
            // Muse Glimmer 1.5 chat_template.jinja supports low/medium/high/xhigh (default xhigh; reasoning always on).
            vec![
                "low".to_string(),
                "medium".to_string(),
                "high".to_string(),
                "xhigh".to_string(),
            ]
        } else if self.is_gemma4() {
            // Gemma 4 chat template supports binary thinking (<|think|> on/off).
            vec!["off".to_string(), "high".to_string()]
        } else {
            // Qwen 4 chat_template.jinja natively supports off/low/high/xhigh.
            vec![
                "off".to_string(),
                "low".to_string(),
                "high".to_string(),
                "xhigh".to_string(),
            ]
        }
    }

    pub fn default_max_tokens(&self) -> u32 {
        self.max_tokens.unwrap_or(32768).min(self.max_seq.max(1))
    }

    pub fn effective_family(&self) -> String {
        self.family
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| {
                if self.is_glimmer() {
                    "muse-glimmer-1.5".to_string()
                } else if self.is_gemma4() {
                    "gemma4".to_string()
                } else {
                    "qwen4".to_string()
                }
            })
    }

    /// Build the resource calculation config matching Python `model_configs.py`
    /// and `serve_cli_pool.py` (including Gemma 4 5:1 hybrid geometry).
    pub fn resource_config(&self, slots_override: Option<u32>) -> ModelResourceConfig {
        let mut cfg = if self.is_gemma4_hybrid() {
            gemma4_hybrid_config(
                self.weights_gib.unwrap_or(8.6),
                self.dflash_gib
                    .unwrap_or(if self.assistant.is_some() { 0.8 } else { 0.0 }),
                self.max_seq,
                self.kv,
            )
        } else if self.is_glimmer() {
            // 39 BF16 SWA-2048 layers (2 KV tensors * 2048 * 2 heads * 128 dim * 2 B = 2 MiB/layer/slot).
            let swa_bf16_per_slot_gib = (39.0 * 2.0 * 2048.0 * 2.0 * 128.0 * 2.0) / GIB;
            ModelResourceConfig {
                weights_gib: self.weights_gib.unwrap_or(if self.vision.is_some() { 18.2 } else { 14.6 }),
                num_layers: 13,
                num_kv_heads: 2,
                head_dim: 128,
                max_ctx: self.max_seq,
                max_slots: self.max_slots.max(1),
                kv_mode: self.kv,
                dflash_gib: self.dflash_gib.unwrap_or(if self.assistant.is_some() { 1.75 } else { 0.0 }),
                runtime_overhead_gib: self.runtime_overhead_gib.or(Some(1.5)),
                base_overhead_gib: self.base_overhead_gib.unwrap_or(0.5),
                kv_fixed_per_slot_gib: swa_bf16_per_slot_gib,
                kv_pool_gib: self.kv_pool_gib,
                kv_pool_utilization: self.kv_pool_utilization,
                keep_l0_k: self.keep_l0_k && self.kv == KvMode::Fp8,
                keep_l0_v: self.keep_l0_k && self.kv == KvMode::Fp8,
            }
        } else if self.is_gemma4() {
            // Gemma 4 26B-A4B 5:1 hybrid: 5 global layers (2 KV heads, dim 512) scale with max_seq;
            // 25 SWA layers (8 KV heads, dim 256) are capped at 1536 tokens/slot (0.1465 GiB/slot at FP8).
            let swa_per_slot_gib =
                (25.0 * 2.0 * 1536.0 * 8.0 * 256.0 * self.kv.bytes_per_element()) / GIB;
            ModelResourceConfig {
                weights_gib: self.weights_gib.unwrap_or(15.2),
                num_layers: 5,
                num_kv_heads: 2,
                head_dim: 512,
                max_ctx: self.max_seq,
                max_slots: self.max_slots.max(1),
                kv_mode: self.kv,
                dflash_gib: self.dflash_gib.unwrap_or(0.8),
                runtime_overhead_gib: self.runtime_overhead_gib.or(Some(1.7)),
                base_overhead_gib: self.base_overhead_gib.unwrap_or(0.5),
                kv_fixed_per_slot_gib: swa_per_slot_gib,
                kv_pool_gib: self.kv_pool_gib,
                kv_pool_utilization: self.kv_pool_utilization,
                keep_l0_k: self.keep_l0_k,
                keep_l0_v: self.keep_l0_k,
            }
        } else {
            qwen4_preset_config(self.max_seq, self.kv)
        };

        if let Some(w) = self.weights_gib {
            cfg.weights_gib = w;
        }
        if let Some(l) = self.num_layers {
            cfg.num_layers = l;
        }
        if let Some(h) = self.num_kv_heads {
            cfg.num_kv_heads = h;
        }
        if let Some(d) = self.head_dim {
            cfg.head_dim = d;
        }
        if let Some(df) = self.dflash_gib {
            cfg.dflash_gib = df;
        }
        if let Some(ov) = self.runtime_overhead_gib {
            cfg.runtime_overhead_gib = Some(ov);
        }
        if let Some(bov) = self.base_overhead_gib {
            cfg.base_overhead_gib = bov;
        }
        if let Some(s) = slots_override {
            cfg.max_slots = s.max(1);
        } else {
            cfg.max_slots = self.max_slots.max(1);
        }
        if !self.is_glimmer() && !self.is_gemma4() {
            cfg.keep_l0_k = self.keep_l0_k;
            cfg.keep_l0_v = false;
        }
        cfg
    }

    pub fn is_glimmer(&self) -> bool {
        let id = self.model_id.to_ascii_lowercase();
        let fam = self.family.as_deref().unwrap_or("").to_ascii_lowercase();
        let trk = self.track.as_deref().unwrap_or("").to_ascii_lowercase();
        id.contains("glimmer") || fam.contains("glimmer") || trk == "glimmer"
    }

    pub fn is_gemma4(&self) -> bool {
        let id = self.model_id.to_ascii_lowercase();
        let fam = self.family.as_deref().unwrap_or("").to_ascii_lowercase();
        id.contains("gemma") || fam.contains("gemma")
    }

    pub fn is_gemma4_hybrid(&self) -> bool {
        let id = self.model_id.to_ascii_lowercase();
        let fam = self.family.as_deref().unwrap_or("").to_ascii_lowercase();
        let is_gemma = id.contains("gemma") || fam.contains("gemma");
        let is_12b = id.contains("12b") || fam.contains("12b");
        let is_large =
            id.contains("26b") || id.contains("27b") || id.contains("31b") || id.contains("35b");
        is_gemma && is_12b && !is_large
    }

    pub fn effective_max_slots(&self, global_budget_gib: f64) -> u32 {
        let budget = self
            .max_memory_gib
            .map_or(global_budget_gib, |m| m.min(global_budget_gib));
        let cfg = self.resource_config(None);
        compute_budget_max_slots(budget, &cfg, self.max_slots.max(1))
    }

    pub fn estimated_memory_gib(&self, slots: u32) -> f64 {
        let cfg = self.resource_config(Some(slots));
        let est = calculate_model_resources(&cfg, None).total_memory_gib;
        if self.is_lamq14() {
            if let Some(cap) = self.max_memory_gib {
                return est.min(cap);
            }
            if let Some(vram_mib) = self.vram_target_mib {
                return est.min(vram_mib as f64 / 1024.0);
            }
            return est.min(14.0);
        }
        est
    }
}

/// Resource config used for KV cache and VRAM budget math.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelResourceConfig {
    pub weights_gib: f64,
    pub num_layers: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub max_ctx: u32,
    pub max_slots: u32,
    pub kv_mode: KvMode,
    pub dflash_gib: f64,
    pub runtime_overhead_gib: Option<f64>,
    pub base_overhead_gib: f64,
    /// Fixed per-slot KV cache in GiB (e.g., BF16 sliding-window layers independent of `max_ctx`).
    pub kv_fixed_per_slot_gib: f64,
    /// Optional explicit paged/shared KV pool budget in GiB.
    pub kv_pool_gib: Option<f64>,
    /// Optional fractional KV pool utilization in (0.0, 1.0].
    pub kv_pool_utilization: Option<f64>,
    /// KeepL0 (arXiv:2612.38796): widen Layer 0 Keys to BF16.
    pub keep_l0_k: bool,
    /// Widen Layer 0 Values to BF16 as well (zako-gemma4 and zako-glimmer FP8 keep both K and V).
    pub keep_l0_v: bool,
}

/// Output of `calculate_model_resources` matching Python `model_configs.py`.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelResources {
    pub weights_gib: f64,
    pub kv_bytes_per_token: f64,
    pub kv_per_slot_gib: f64,
    pub kv_total_gib: f64,
    pub dflash_gib: f64,
    pub runtime_overhead_gib: f64,
    pub total_memory_gib: f64,
    pub host_vram_gib: Option<f64>,
    pub headroom_gib: Option<f64>,
    pub fits_host: Option<bool>,
}

/// Gemma 4 5:1 hybrid sliding/global preset:
/// `num_layers=8, num_kv_heads=4, head_dim=512, base_overhead_gib=1.2`.
pub fn gemma4_hybrid_config(
    weights_gib: f64,
    dflash_gib: f64,
    max_ctx: u32,
    kv_mode: KvMode,
) -> ModelResourceConfig {
    ModelResourceConfig {
        weights_gib,
        num_layers: GEMMA4_HYBRID_NUM_LAYERS,
        num_kv_heads: GEMMA4_HYBRID_NUM_KV_HEADS,
        head_dim: GEMMA4_HYBRID_HEAD_DIM,
        max_ctx,
        max_slots: 1,
        kv_mode,
        dflash_gib,
        runtime_overhead_gib: None,
        base_overhead_gib: GEMMA4_HYBRID_BASE_OVERHEAD_GIB,
        kv_fixed_per_slot_gib: 0.0,
        kv_pool_gib: None,
        kv_pool_utilization: None,
        keep_l0_k: false,
        keep_l0_v: false,
    }
}

/// Qwen4-35B-A3B preset matching `DEFAULT_MODEL_PRESETS[0]` in `model_configs.py`.
pub fn qwen4_preset_config(max_ctx: u32, kv_mode: KvMode) -> ModelResourceConfig {
    ModelResourceConfig {
        weights_gib: 20.4,
        num_layers: 40,
        num_kv_heads: 4,
        head_dim: 128,
        max_ctx,
        max_slots: 1,
        kv_mode,
        dflash_gib: 1.2,
        runtime_overhead_gib: Some(1.1),
        base_overhead_gib: 0.5,
        kv_fixed_per_slot_gib: 0.0,
        kv_pool_gib: None,
        kv_pool_utilization: None,
        keep_l0_k: false,
        keep_l0_v: false,
    }
}

#[inline]
fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

pub fn calculate_model_resources(
    cfg: &ModelResourceConfig,
    host_vram_gib: Option<f64>,
) -> ModelResources {
    let bytes_per_elem = cfg.kv_mode.bytes_per_element();
    // 2 tensors per layer per token (Key + Value); KeepL0 widens only Layer 0 Keys to BF16 (2 B/elem).
    let base_kv_bytes_per_token = 2.0
        * (cfg.num_layers as f64)
        * (cfg.num_kv_heads as f64)
        * (cfg.head_dim as f64)
        * bytes_per_elem;
    let l0_bf16_tensors = (cfg.keep_l0_k as u8 + cfg.keep_l0_v as u8) as f64;
    let l0_delta = if l0_bf16_tensors > 0.0 && cfg.num_layers > 0 && bytes_per_elem < 2.0 {
        l0_bf16_tensors * (cfg.num_kv_heads as f64) * (cfg.head_dim as f64) * (2.0 - bytes_per_elem)
    } else {
        0.0
    };
    let kv_bytes_per_token = base_kv_bytes_per_token + l0_delta;
    let kv_per_slot_gib =
        (kv_bytes_per_token * (cfg.max_ctx as f64)) / GIB + cfg.kv_fixed_per_slot_gib;
    let kv_total_gib = match cfg.kv_pool_gib {
        Some(pool_gib) if pool_gib.is_finite() && pool_gib >= 0.0 => pool_gib,
        _ => {
            let util = match cfg.kv_pool_utilization {
                Some(u) if u.is_finite() && u > 0.0 => u.clamp(0.05, 1.0),
                _ => 1.0,
            };
            kv_per_slot_gib * (cfg.max_slots as f64) * util
        }
    };
    let runtime_overhead_gib = cfg
        .runtime_overhead_gib
        .unwrap_or(cfg.base_overhead_gib + 0.15 * (cfg.max_slots as f64));
    let total_memory_gib = cfg.weights_gib + kv_total_gib + cfg.dflash_gib + runtime_overhead_gib;

    let (host_vram_gib, headroom_gib, fits_host) = match host_vram_gib {
        Some(h) if h > 0.0 => (
            Some(round4(h)),
            Some(round4(h - total_memory_gib)),
            Some(total_memory_gib <= h),
        ),
        _ => (None, None, None),
    };

    ModelResources {
        weights_gib: round4(cfg.weights_gib),
        kv_bytes_per_token,
        kv_per_slot_gib: round4(kv_per_slot_gib),
        kv_total_gib: round4(kv_total_gib),
        dflash_gib: round4(cfg.dflash_gib),
        runtime_overhead_gib: round4(runtime_overhead_gib),
        total_memory_gib: round4(total_memory_gib),
        host_vram_gib,
        headroom_gib,
        fits_host,
    }
}

/// Compute maximum safe concurrent slots fitting within `max_memory_gib` (minimum 1).
pub fn compute_budget_max_slots(
    max_memory_gib: f64,
    cfg: &ModelResourceConfig,
    max_slots_cap: u32,
) -> u32 {
    if max_memory_gib <= 0.0 {
        return 1;
    }
    let cap = max_slots_cap.max(1);
    let mut best = 1;
    for slots in 1..=cap {
        let mut probe = cfg.clone();
        probe.max_slots = slots;
        let res = calculate_model_resources(&probe, Some(max_memory_gib));
        if res.total_memory_gib <= max_memory_gib {
            best = slots;
        } else {
            break;
        }
    }
    best.max(1)
}

fn default_models_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("ZAKO_MODELS_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    let rel = PathBuf::from("models");
    if rel.is_dir() {
        return rel;
    }
    if let Ok(cwd) = std::env::current_dir() {
        let cand = cwd.join("models");
        if cand.is_dir() {
            return cand;
        }
    }
    rel
}

fn has_tokenizer_json(dir: &std::path::Path) -> bool {
    dir.is_dir() && dir.join("tokenizer.json").is_file()
}

fn is_lamq14_dir(dir: &std::path::Path) -> bool {
    dir.is_dir()
        && dir.join("manifest.json").is_file()
        && dir.join("embed_packed.safetensors").is_file()
}

fn sorted_dir_entries(dir: &std::path::Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    entries
}

fn find_lamq14_dir(models_dir: &std::path::Path) -> Option<PathBuf> {
    for name in [
        "Qwen4-35B-A3B-LookAtMyQuant-14.7GB",
        "LookAtMyQuant-5.3-13.5GB",
        "qwen4-35b-a3b-lamq14",
    ] {
        let cand = models_dir.join(name);
        if is_lamq14_dir(&cand) {
            return Some(cand);
        }
    }
    for cand in sorted_dir_entries(models_dir) {
        if is_lamq14_dir(&cand) {
            return Some(cand);
        }
    }
    None
}

fn find_gemma4_model_path(models_dir: &std::path::Path, is_hybrid: bool) -> Option<PathBuf> {
    let preferred = if is_hybrid {
        ["gemma4_12b_it.g4fp4", "gemma4_12b.g4fp4"]
    } else {
        ["gemma4_26b_a4b_it.g4fp4", "gemma4_26b.g4fp4"]
    };
    for name in preferred {
        let cand = models_dir.join(name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    for cand in sorted_dir_entries(models_dir) {
        if cand.extension().and_then(|s| s.to_str()) == Some("g4fp4") {
            let fname = cand
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if is_hybrid == fname.contains("12b") {
                return Some(cand);
            }
        }
    }
    None
}

fn find_glimmer_model_path(models_dir: &std::path::Path) -> Option<PathBuf> {
    let names = ["muse_glimmer_1_5_30b.glfp4"];
    for name in names {
        let direct = models_dir.join(name);
        if direct.is_file() {
            return Some(direct);
        }
    }
    for entry in sorted_dir_entries(models_dir) {
        if !entry.is_dir() {
            continue;
        }
        for name in names {
            let cand = entry.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

fn find_family_tokenizer_dir(models_dir: &std::path::Path, is_gemma4: bool, is_glimmer: bool) -> Option<PathBuf> {
    for cand in sorted_dir_entries(models_dir) {
        if !has_tokenizer_json(&cand) {
            continue;
        }
        let name = cand
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if is_glimmer && name.contains("glimmer") {
            return Some(cand);
        }
        if is_gemma4 && name.contains("gemma") {
            return Some(cand);
        }
        if !is_gemma4 && !is_glimmer && (name.contains("qwen") || name.contains("lookatmyquant")) {
            return Some(cand);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::gpu_profile::GpuProfilePreserved;

    #[test]
    fn detected_profile_fills_unset_config() {
        let mut cfg = WorkerConfig::default();
        let selection =
            cfg.apply_detected_gpu_profile(Some("NVIDIA GB10"), Some((12, 1)), Some("core"));
        assert_eq!(selection, GpuProfileSelection::Selected(GpuProfile::Gb10));
        assert_eq!(cfg.gpu_profile, Some(GpuProfile::Gb10));
    }

    #[test]
    fn explicit_override_is_preserved() {
        let mut cfg = WorkerConfig {
            gpu_profile: Some(GpuProfile::Sm120a),
            ..WorkerConfig::default()
        };
        let selection = cfg.apply_detected_gpu_profile(Some("NVIDIA GB10"), Some((12, 1)), None);
        assert_eq!(
            selection,
            GpuProfileSelection::Overridden(GpuProfile::Sm120a)
        );
        assert_eq!(cfg.gpu_profile, Some(GpuProfile::Sm120a));
    }

    #[test]
    fn missing_or_conflicting_signals_preserve_config() {
        let mut cfg = WorkerConfig::default();
        let missing = cfg.apply_detected_gpu_profile(Some("NVIDIA GB10"), None, None);
        assert!(matches!(missing, GpuProfileSelection::Preserved(_)));
        assert_eq!(cfg.gpu_profile, None);

        let conflict = cfg.apply_detected_gpu_profile(Some("NVIDIA GB10"), Some((12, 0)), None);
        assert_eq!(
            conflict,
            GpuProfileSelection::Preserved(GpuProfilePreserved::ConflictingSignals)
        );
        assert_eq!(cfg.gpu_profile, None);
    }

    #[test]
    fn gpu_profile_round_trips_through_json() {
        let cfg: WorkerConfig =
            serde_json::from_str(r#"{"gpu_profile":"gb10"}"#).expect("parse config");
        assert_eq!(cfg.gpu_profile, Some(GpuProfile::Gb10));
        let back = serde_json::to_string(&cfg).expect("serialize config");
        assert!(back.contains("\"gpu_profile\":\"gb10\""));

        let unset: WorkerConfig = serde_json::from_str("{}").expect("parse config");
        assert_eq!(unset.gpu_profile, None);
    }

    #[test]
    fn effective_max_slots_clamps_model_budget_to_global_budget() {
        let entry: ModelPoolEntry = serde_json::from_str(
            r#"{
                "model_id": "muse-glimmer-1.5-30b",
                "track": "glimmer",
                "max_seq": 524288,
                "max_slots": 16,
                "kv": "nvfp4",
                "max_memory_gib": 120.0
            }"#,
        )
        .expect("parse glimmer entry");
        let slots = entry.effective_max_slots(32.0);
        assert!(slots < 16);
        assert!(entry.estimated_memory_gib(slots) <= 32.0 || slots == 1);
    }

    #[test]
    fn qwen4_explicit_kv_pool_gib_overrides_static_worst_case() {
        let mut cfg = qwen4_preset_config(131_072, KvMode::Fp4);
        cfg.max_slots = 15;
        let static_res = calculate_model_resources(&cfg, Some(64.0));
        assert!((static_res.total_memory_gib - 60.2).abs() < 0.15);

        cfg.kv_pool_gib = Some(10.0);
        let pooled_res = calculate_model_resources(&cfg, Some(64.0));
        assert!((pooled_res.kv_total_gib - 10.0).abs() < 1e-4);
        assert!(pooled_res.total_memory_gib < 35.0);
        assert_eq!(pooled_res.fits_host, Some(true));

        cfg.kv_pool_gib = Some(f64::NAN);
        cfg.kv_pool_utilization = Some(0.5);
        let util_res = calculate_model_resources(&cfg, Some(64.0));
        assert!((util_res.kv_total_gib - static_res.kv_total_gib * 0.5).abs() < 1e-3);
    }

    #[test]
    fn glimmer_nvfp4_kv_matches_actual_cuda_allocation_at_16x512k() {
        let entry: ModelPoolEntry = serde_json::from_str(
            r#"{
                "model_id": "muse-glimmer-1.5-30b",
                "track": "glimmer",
                "max_seq": 524288,
                "max_slots": 16,
                "kv": "nvfp4"
            }"#,
        )
        .expect("parse glimmer entry");
        let cfg = entry.resource_config(Some(16));
        let res = calculate_model_resources(&cfg, None);
        assert!((res.kv_total_gib - 30.4688).abs() < 1e-4);
    }

    #[test]
    fn gemma4_26b_a4b_resource_fallback_matches_hybrid_geometry() {
        let entry: ModelPoolEntry = serde_json::from_str(
            r#"{
                "model_id": "gemma-4-26b-a4b-it",
                "family": "gemma4-26b-a4b",
                "max_seq": 65536,
                "max_slots": 12,
                "kv": "fp8"
            }"#,
        )
        .expect("parse gemma4 26b entry");
        let cfg = entry.resource_config(Some(12));
        assert_eq!(cfg.num_layers, 5);
        assert_eq!(cfg.num_kv_heads, 2);
        assert_eq!(cfg.head_dim, 512);
        assert!((cfg.kv_fixed_per_slot_gib - 0.146484375).abs() < 1e-6);

        let res = calculate_model_resources(&cfg, None);
        assert!((res.kv_bytes_per_token - 10_240.0).abs() < 1e-6);
        assert!((res.kv_per_slot_gib - 0.7715).abs() < 1e-4);
        assert!((res.kv_total_gib - 9.2578).abs() < 1e-4);
        assert!((res.total_memory_gib - 26.9578).abs() < 1e-4);

        let bf16_entry: ModelPoolEntry = serde_json::from_str(
            r#"{
                "model_id": "gemma-4-26b-a4b-it",
                "max_seq": 65536,
                "max_slots": 1,
                "kv": "bf16"
            }"#,
        )
        .expect("parse gemma4 26b bf16 entry");
        let bf16_cfg = bf16_entry.resource_config(Some(1));
        assert!((bf16_cfg.kv_fixed_per_slot_gib - 0.29296875).abs() < 1e-6);
    }

    #[test]
    fn keepl0_resource_delta_matches_arxiv_2612_38796() {
        let mut base = qwen4_preset_config(32768, KvMode::Fp8);
        base.num_layers = 28;
        base.num_kv_heads = 4;
        base.head_dim = 128;
        let res_fp8 = calculate_model_resources(&base, None);
        assert_eq!(res_fp8.kv_bytes_per_token, 28_672.0);

        let mut l0 = base.clone();
        l0.keep_l0_k = true;
        let res_l0 = calculate_model_resources(&l0, None);
        // Eq. (8): +H_KV * d * (2 - 1) = +512 B/tok over FP8 (29,184 B/tok)
        assert_eq!(res_l0.kv_bytes_per_token, 29_184.0);

        // No-op for BF16
        let mut bf16 = base.clone();
        bf16.kv_mode = KvMode::Bf16;
        bf16.keep_l0_k = true;
        assert_eq!(
            calculate_model_resources(&bf16, None).kv_bytes_per_token,
            57_344.0
        );
    }

    #[test]
    fn keep_l0_k_and_v_doubles_layer0_bf16_delta() {
        let mut base = qwen4_preset_config(32768, KvMode::Fp8);
        base.keep_l0_k = false;
        base.keep_l0_v = false;
        let res_base = calculate_model_resources(&base, None);

        let mut k_only = base.clone();
        k_only.keep_l0_k = true;
        let res_k = calculate_model_resources(&k_only, None);

        let mut k_and_v = k_only.clone();
        k_and_v.keep_l0_v = true;
        let res_kv = calculate_model_resources(&k_and_v, None);

        let single_delta = (base.num_kv_heads as f64) * (base.head_dim as f64) * 1.0;
        assert!((res_k.kv_bytes_per_token - res_base.kv_bytes_per_token - single_delta).abs() < 1e-6);
        assert!((res_kv.kv_bytes_per_token - res_base.kv_bytes_per_token - 2.0 * single_delta).abs() < 1e-6);
    }
}
