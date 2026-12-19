mod format;
mod gemma4;
mod glimmer;
mod gguf;
mod q4iq;
mod quant;

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "zako-pack", version, about = "Pure-Rust offline weight packer for Zako")]
struct Cli {
    /// Max Rayon worker threads (capped at <= available_parallelism() / 2, default <= 8)
    #[arg(long, global = true)]
    threads: Option<usize>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Pack Gemma-4 NVFP4 (MoE or dense) safetensors -> .g4fp4
    Gemma4Nvfp4 {
        #[arg(long)]
        src: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        num_layers: Option<usize>,
        #[arg(long)]
        num_experts: Option<usize>,
    },
    /// Pack Gemma-4 Assistant safetensors -> .g4as
    Gemma4Assistant {
        #[arg(long)]
        src: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        num_layers: Option<usize>,
    },
    /// Pack Muse Glimmer 1.5 NVFP4 text safetensors -> .glfp4
    GlimmerNvfp4 {
        #[arg(long)]
        src: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Pack Muse Glimmer 1.5 DFlash-2 assistant safetensors -> .glas
    GlimmerAssistant {
        #[arg(long)]
        src: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Pack Muse Glimmer 1.5 vision encoder/adapter/projection -> .glvis (BF16)
    GlimmerVision {
        #[arg(long)]
        src: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Pack Gemma-4 Vision tower + projector safetensors -> .g4vis
    Gemma4Vision {
        #[arg(long)]
        src: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Verify a packed .g4fp4/.g4as/.g4vis/.q4iq file
    Verify {
        #[arg(long)]
        packed: PathBuf,
        #[arg(long)]
        src: Option<PathBuf>,
    },
    /// Pack Qwen4-35B-A3B target GGUF -> .q4iq
    Q4iqTarget {
        #[arg(long)]
        gguf: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Pack DFlash2 safetensors -> .q4iq (Q4_0 or Q8_0)
    Q4iqDflashSt {
        #[arg(long)]
        src: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = false)]
        q8: bool,
    },
    /// Pack DFlash2 Q4_0 GGUF -> .q4iq
    Q4iqDflashGguf {
        #[arg(long)]
        gguf: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Pack refusal control vector GGUF -> .q4iq
    Q4iqCvec {
        #[arg(long)]
        gguf: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
}

fn bounded_threads(requested: Option<usize>) -> usize {
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    let half = (avail / 2).max(1);
    match requested {
        Some(n) => n.clamp(1, half),
        None => half.min(8),
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let threads = bounded_threads(cli.threads);
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;

    match cli.command {
        Commands::Gemma4Nvfp4 {
            src,
            out,
            num_layers,
            num_experts,
        } => gemma4::pack_gemma4_nvfp4(&src, &out, num_layers, num_experts),
        Commands::Gemma4Assistant {
            src,
            out,
            num_layers,
        } => gemma4::pack_gemma4_assistant(&src, &out, num_layers),
        Commands::GlimmerNvfp4 { src, out } => glimmer::pack_glimmer_nvfp4(&src, &out),
        Commands::GlimmerAssistant { src, out } => glimmer::pack_glimmer_assistant(&src, &out),
        Commands::GlimmerVision { src, out } => glimmer::pack_glimmer_vision(&src, &out),
        Commands::Gemma4Vision { src, out } => gemma4::pack_gemma4_vision(&src, &out),
        Commands::Verify { packed, src } => {
            let ext = packed.extension().and_then(|e| e.to_str()).unwrap_or("");
            if matches!(ext, "glfp4" | "glas" | "glvis") {
                glimmer::verify_glimmer_file(&packed)
            } else {
                gemma4::verify_packed_file(&packed, src.as_deref())
            }
        }
        Commands::Q4iqTarget { gguf, out } => q4iq::pack_q4iq_target(&gguf, &out),
        Commands::Q4iqDflashSt { src, out, q8 } => q4iq::pack_q4iq_dflash_st(&src, &out, q8),
        Commands::Q4iqDflashGguf { gguf, out } => q4iq::pack_q4iq_dflash_gguf(&gguf, &out),
        Commands::Q4iqCvec { gguf, out } => q4iq::pack_q4iq_cvec(&gguf, &out),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bounded_threads_cap() {
        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2);
        let half = (avail / 2).max(1);
        assert!(bounded_threads(None) <= half.min(8));
        assert!(bounded_threads(None) >= 1);
        assert_eq!(bounded_threads(Some(999)), half);
        assert_eq!(bounded_threads(Some(0)), 1);
    }
}
