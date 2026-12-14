#!/usr/bin/env bash
# Unified launcher for zako (multi-arch sm_86 Ampere + sm_120a Blackwell)
# Usage:
#   TRACK=lamq13 ./scripts/launch.sh          # LookAtMyQuant-5.3-13.5GB (rtr3/rtr4, sm_86 & sm_120a)
#   TRACK=cyber  ./scripts/launch.sh          # Cyber Q4_K_M + DFlash2 (sm_86 & sm_120a)
#   TRACK=lamq14 ./scripts/launch.sh          # LookAtMyQuant-14.7GB 262K (sm_120a Blackwell)
#   TRACK=gb10   ./scripts/launch.sh          # DGX Spark GB10 Swift-Qwen4-35B-A3B Q4_K_XL 262K (sm_121a)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRACK="${TRACK:-lamq13}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
KV_MODE="${KV_MODE:-int8}"
MAX_SEQ="${MAX_SEQ:-131072}"
MODE="${MODE:-hybrid}"
ROUTER_MODE="${ROUTER_MODE:-stock}"
SAMPLING_PRESET="${SAMPLING_PRESET:-qwen4}"
REASONING_EFFORT="${REASONING_EFFORT:-high}"
MODEL_CACHE="${MODEL_CACHE:-$HOME/.cache/qwen4/models}"

# Auto-detect GPU profile if ZAKO_PROFILE is not set
if [[ -z "${ZAKO_PROFILE:-}" ]]; then
  VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d '[:space:]' || echo 6144)"
  if [[ "${VRAM_MB:-0}" -ge 12288 ]]; then
    export ZAKO_PROFILE="rtx5070ti"
  else
    export ZAKO_PROFILE="rtx3050"
  fi
fi

if [[ "$TRACK" == "gb10" ]]; then
  export ZAKO_PROFILE="${ZAKO_PROFILE:-gb10}"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
  GB10_MODEL_DIR="${GB10_MODEL_DIR:-$ROOT/models/Swift-Qwen4-35B-A3B-Q4_K_XL}"
  GB10_Q4IQ="${GB10_Q4IQ:-$GB10_MODEL_DIR/swift_q4kxl.q4iq}"
  GB10_PLE="${GB10_PLE:-$GB10_MODEL_DIR/Swift-Qwen4-35B-A3B-Q4_K_XL-00002-of-00002.gguf}"
  GB10_DFLASH="${GB10_DFLASH:-$ROOT/models/DFlash2/dflash2_q4.q4iq}"
  exec python3 "$ROOT/engines/zako/tools/serve_zako.py" \
    --engine-bin "$ROOT/engines/zako/zako-core" \
    --model "$GB10_Q4IQ" \
    --ple-gguf "$GB10_PLE" \
    --tokenizer "$GB10_MODEL_DIR" \
    --dflash "$GB10_DFLASH" \
    --host "$HOST" --port "$PORT" \
    --kv "$KV_MODE" \
    --max-seq "${MAX_SEQ_GB10:-262144}" \
    --mode "$MODE" \
    --sampling-preset "$SAMPLING_PRESET" \
    --reasoning-effort "${REASONING_EFFORT_GB10:-xhigh}" \
    "$@"
fi

if [[ "$TRACK" == "lamq14" ]]; then
  LAMQ14_DIR="${LAMQ14_DIR:-$MODEL_CACHE/Qwen4-35B-A3B-LookAtMyQuant-14.7GB}"
  exec python3 "$ROOT/engines/zako/tools/serve_lamq14.py" \
    --model "$LAMQ14_DIR" \
    --host "$HOST" --port "$PORT" \
    --max-seq "${MAX_SEQ_LAMQ14:-262144}" \
    --sampling-preset "$SAMPLING_PRESET" \
    --reasoning-effort "$REASONING_EFFORT" \
    "$@"
fi

CYBER_Q4IQ="${CYBER_Q4IQ:-$MODEL_CACHE/qwen4_cyber_q4km.q4iq}"
CYBER_GGUF="${CYBER_GGUF:-$MODEL_CACHE/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf}"
DFLASH_DIR="${DFLASH_DIR:-$MODEL_CACHE/dflash2_qwen4}"
TOKENIZER_DIR="${TOKENIZER_DIR:-$MODEL_CACHE/tokenizer}"

ARGS=(
  --engine-bin "$ROOT/engines/zako/zako"
  --model "$CYBER_Q4IQ"
  --ple-gguf "$CYBER_GGUF"
  --tokenizer "$TOKENIZER_DIR"
  --dflash "$DFLASH_DIR"
  --host "$HOST" --port "$PORT"
  --kv "$KV_MODE"
  --max-seq "$MAX_SEQ"
  --mode "$MODE"
  --sampling-preset "$SAMPLING_PRESET"
  --reasoning-effort "$REASONING_EFFORT"
)

if [[ "$TRACK" == "lamq13" ]]; then
  LAMQ_EXPERTS="${LAMQ_EXPERTS:-$MODEL_CACHE/lamq_experts.bin}"
  LAMQ_META="${LAMQ_META:-$MODEL_CACHE/lamq_meta.bin}"
  ARGS+=(
    --lamq-experts "$LAMQ_EXPERTS"
    --lamq-meta "$LAMQ_META"
    --router-mode "$ROUTER_MODE"
  )
else
  ARGS+=(--expert-profile "$ROOT/engines/zako/profiles/cyber_q4km_q4ep.bin")
fi

exec python3 "$ROOT/engines/zako/tools/serve_zako.py" "${ARGS[@]}" "$@"
