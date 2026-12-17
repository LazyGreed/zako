#!/usr/bin/env bash
# Shared environment defaults for Qwen4-35B-A3B-Cyber-Q4_K_M on RTX 5070 Ti (Blackwell sm_120a)
export QWEN4_ROOT="${QWEN4_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export MODELS="${MODELS:-$QWEN4_ROOT/models}"
export CYBER_GGUF="$MODELS/Qwen4-35B-A3B-Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"
export CYBER_Q4IQ="$MODELS/Qwen4-35B-A3B-Cyber-Q4_K_M/cyber_q4km.q4iq"
export DFLASH2_Q4IQ="$MODELS/DFlash2/dflash2_q4.q4iq"
export TOKENIZER_DIR="$MODELS/DFlash2/tokenizer-compat"
export BW_ENGINE="$QWEN4_ROOT/engines/zako/zako"
export BW_SERVE="$QWEN4_ROOT/services/target/release/zako-worker"
export BW_PROFILE="$QWEN4_ROOT/engines/zako/profiles/expert_profile_q4ep.bin"
export LLAMA_SERVER="$QWEN4_ROOT/engines/baselines/llama-server-sm120/llama-server"
export FROZEN_CTX=131072
export FROZEN_MAX_GEN=32768
# Strict operational caps: <=12 CPU cores, <=70% peak VRAM (11,412 MiB of 16,303 MiB)
export BW_CPU_THREADS="${BW_CPU_THREADS:-12}"
export BW_VRAM_CAP_MB="${BW_VRAM_CAP_MB:-10850}"
export BW_RAM_CAP_MB="${BW_RAM_CAP_MB:-15360}"
export BW_GPU_COLD_PCT="${BW_GPU_COLD_PCT:-0}"
export PATH="/usr/lib/wsl/lib:/usr/local/cuda/bin:${PATH}"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export PY_BIN="${QWEN4_PY:-$QWEN4_ROOT/.venv/bin/python}"
# Run uv sync --locked before invoking the project Python environment.
