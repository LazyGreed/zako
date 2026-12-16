#!/usr/bin/env bash
# Unified launcher for zako (multi-arch sm_86 Ampere + sm_120a Blackwell)
# Usage:
#   TRACK=lamq13 ./scripts/launch.sh          # LookAtMyQuant-5.3-13.5GB (rtr3/rtr4, sm_86 & sm_120a)
#   TRACK=cyber  ./scripts/launch.sh          # Cyber Q4_K_M + DFlash2 (sm_86 & sm_120a)
#   TRACK=lamq14 ./scripts/launch.sh          # LookAtMyQuant-14.7GB 128K default (sm_120a Blackwell)
#   TRACK=gb10     ./scripts/launch.sh        # DGX Spark GB10 Swift-Qwen4-35B-A3B Q4_K_XL 128K default (sm_121a)
#   TRACK=dgx-dual ./scripts/launch.sh        # DGX Spark GB10 dual-model router (Gemma 4 pinned + Qwen4 lazy)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
command -v uv >/dev/null 2>&1 || { echo "uv is required: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
UV_PY=(uv run --project "$ROOT" --locked --no-dev python)
TRACK="${TRACK:-lamq13}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8989}"
KV_MODE="${KV_MODE:-int8}"
MAX_SEQ="${MAX_SEQ:-131072}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
MODE="${MODE:-hybrid}"
ROUTER_MODE="${ROUTER_MODE:-stock}"
SAMPLING_PRESET="${SAMPLING_PRESET:-qwen4}"
REASONING_EFFORT="${REASONING_EFFORT:-high}"
MODEL_CACHE="${MODEL_CACHE:-$HOME/.cache/qwen4/models}"

# Auto-detect GPU profile if ZAKO_PROFILE is not set
if [[ -z "${ZAKO_PROFILE:-}" ]]; then
  if [[ "$TRACK" == "gb10" || "$TRACK" == "dgx-dual" ]]; then
    export ZAKO_PROFILE="gb10"
  else
    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 || true)"
    VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d '[:space:]' || echo 6144)"
    if [[ "$GPU_NAME" == *"GB10"* || "$GPU_NAME" == *"Grace"* ]]; then
      export ZAKO_PROFILE="gb10"
    elif [[ "$VRAM_MB" =~ ^[0-9]+$ ]] && [[ "$VRAM_MB" -ge 12288 ]]; then
      export ZAKO_PROFILE="rtx5070ti"
    else
      export ZAKO_PROFILE="rtx3050"
    fi
  fi
fi

if [[ "$TRACK" == "dgx-dual" ]]; then
  export ZAKO_PROFILE="${ZAKO_PROFILE:-gb10}"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

  # Model 1: Gemma 4 26B-A4B-IT (pinned warm by default for low-latency RAG)
  GEMMA4_MODEL_DIR="${GEMMA4_MODEL_DIR:-$ROOT/models/Gemma-4-26B-A4B-IT-NVFP4}"
  if [[ -z "${GEMMA4_MODEL:-}" ]]; then
    GEMMA4_PACKED="$(find "$GEMMA4_MODEL_DIR" -maxdepth 1 -type f -name '*.g4fp4' 2>/dev/null | head -n1 || true)"
    if [[ -n "$GEMMA4_PACKED" ]]; then
      GEMMA4_MODEL="$GEMMA4_PACKED"
    else
      GEMMA4_MODEL="$GEMMA4_MODEL_DIR/model.safetensors"
    fi
  fi
  GEMMA4_ASSISTANT_DIR="$ROOT/models/Gemma-4-26B-A4B-IT-Assistant"
  GEMMA4_DFLASH="${GEMMA4_DFLASH:-$GEMMA4_ASSISTANT_DIR/gemma4_assistant.g4as}"
  GEMMA4_BIN="${GEMMA4_BIN:-$ROOT/engines/zako/zako-gemma4}"
  GEMMA4_MODEL_ID="${GEMMA4_MODEL_ID:-gemma-4-26b-a4b-it}"
  GEMMA4_PIN="${GEMMA4_PIN:-1}"
  GEMMA4_LAZY_LOAD="${GEMMA4_LAZY_LOAD:-0}"
  GEMMA4_IDLE_TIMEOUT="${GEMMA4_IDLE_TIMEOUT:-0}"
  GEMMA4_MAX_SEQ="${GEMMA4_MAX_SEQ:-65536}"
  GEMMA4_MAX_TOKENS="${GEMMA4_MAX_TOKENS:-8192}"
  GEMMA4_KV="${GEMMA4_KV:-fp8}"
  GEMMA4_REASONING_EFFORT="${GEMMA4_REASONING_EFFORT:-off}"

  # Model 2: Swift-Qwen4-35B-A3B Q4_K_XL (lazy-loaded with idle timeout by default)
  GB10_MODEL_DIR="${GB10_MODEL_DIR:-$ROOT/models/Swift-Qwen4-35B-A3B-Q4_K_XL}"
  GB10_Q4IQ="${GB10_Q4IQ:-$GB10_MODEL_DIR/swift_q4kxl.q4iq}"
  GB10_PLE="${GB10_PLE:-$GB10_MODEL_DIR/Swift-Qwen4-35B-A3B-Q4_K_XL-00002-of-00002.gguf}"
  GB10_DFLASH="${GB10_DFLASH:-$ROOT/models/DFlash2/dflash2_q4.q4iq}"
  QWEN4_BIN="${QWEN4_BIN:-$ROOT/engines/zako/zako-core}"
  QWEN4_MODEL_ID="${QWEN4_MODEL_ID:-swift-qwen4-35b-a3b-q4_k_xl}"
  QWEN4_PIN="${QWEN4_PIN:-0}"
  QWEN4_LAZY_LOAD="${QWEN4_LAZY_LOAD:-1}"
  QWEN4_IDLE_TIMEOUT="${QWEN4_IDLE_TIMEOUT:-300}"
  MAX_SEQ_GB10="${MAX_SEQ_GB10:-131072}"
  MAX_TOKENS_GB10="${MAX_TOKENS_GB10:-32768}"
  REASONING_EFFORT_GB10="${REASONING_EFFORT_GB10:-xhigh}"

  DGX_DUAL_DEFAULT_MODEL="${DGX_DUAL_DEFAULT_MODEL:-$GEMMA4_MODEL_ID}"

  POOL_JSON="$(
    GEMMA4_MODEL_DIR="$GEMMA4_MODEL_DIR" \
    GEMMA4_MODEL="$GEMMA4_MODEL" \
    GEMMA4_DFLASH="$GEMMA4_DFLASH" \
    GEMMA4_BIN="$GEMMA4_BIN" \
    GEMMA4_MODEL_ID="$GEMMA4_MODEL_ID" \
    GEMMA4_PIN="$GEMMA4_PIN" \
    GEMMA4_LAZY_LOAD="$GEMMA4_LAZY_LOAD" \
    GEMMA4_IDLE_TIMEOUT="$GEMMA4_IDLE_TIMEOUT" \
    GEMMA4_MAX_SEQ="$GEMMA4_MAX_SEQ" \
    GEMMA4_MAX_TOKENS="$GEMMA4_MAX_TOKENS" \
    GEMMA4_KV="$GEMMA4_KV" \
    GEMMA4_REASONING_EFFORT="$GEMMA4_REASONING_EFFORT" \
    GB10_MODEL_DIR="$GB10_MODEL_DIR" \
    GB10_Q4IQ="$GB10_Q4IQ" \
    GB10_PLE="$GB10_PLE" \
    GB10_DFLASH="$GB10_DFLASH" \
    QWEN4_BIN="$QWEN4_BIN" \
    QWEN4_MODEL_ID="$QWEN4_MODEL_ID" \
    QWEN4_PIN="$QWEN4_PIN" \
    QWEN4_LAZY_LOAD="$QWEN4_LAZY_LOAD" \
    QWEN4_IDLE_TIMEOUT="$QWEN4_IDLE_TIMEOUT" \
    MAX_SEQ_GB10="$MAX_SEQ_GB10" \
    MAX_TOKENS_GB10="$MAX_TOKENS_GB10" \
    KV_MODE="$KV_MODE" \
    MODE="$MODE" \
    SAMPLING_PRESET="$SAMPLING_PRESET" \
    REASONING_EFFORT_GB10="$REASONING_EFFORT_GB10" \
    "${UV_PY[@]}" -c '
import json, os
def _b(k): return os.environ.get(k, "0").strip().lower() in ("1", "true", "yes", "on")
gemma_dflash = os.environ["GEMMA4_DFLASH"]
qwen_dflash = os.environ["GB10_DFLASH"]
pool = [
    {
        "model_id": os.environ["GEMMA4_MODEL_ID"],
        "aliases": ["Gemma-4-26B-A4B-IT", "gemma4-26b-a4b-it-nvfp4", "gemma4"],
        "engine": os.environ["GEMMA4_BIN"],
        "model": os.environ["GEMMA4_MODEL"],
        "dflash": gemma_dflash if os.path.exists(gemma_dflash) else None,
        "tokenizer": os.environ["GEMMA4_MODEL_DIR"],
        "track": "gemma4",
        "family": "gemma4-26b-a4b",
        "weight_format": "g4fp4" if os.environ["GEMMA4_MODEL"].endswith(".g4fp4") else "gemma4_nvfp4",
        "kv": os.environ["GEMMA4_KV"],
        "max_seq": int(os.environ["GEMMA4_MAX_SEQ"]),
        "max_tokens": int(os.environ["GEMMA4_MAX_TOKENS"]),
        "mode": os.environ["MODE"],
        "sampling_preset": "gemma4",
        "reasoning_effort": os.environ["GEMMA4_REASONING_EFFORT"],
        "pin": _b("GEMMA4_PIN"),
        "lazy_load": _b("GEMMA4_LAZY_LOAD"),
        "idle_timeout_sec": float(os.environ["GEMMA4_IDLE_TIMEOUT"]),
    },
    {
        "model_id": os.environ["QWEN4_MODEL_ID"],
        "aliases": ["Swift-Qwen4-35B-A3B-Q4_K_XL", "swift-qwen4-35b-a3b-q4iq", "qwen4-35b-a3b", "qwen4"],
        "engine": os.environ["QWEN4_BIN"],
        "model": os.environ["GB10_Q4IQ"],
        "ple_gguf": os.environ["GB10_PLE"],
        "dflash": qwen_dflash if os.path.exists(qwen_dflash) else None,
        "tokenizer": os.environ["GB10_MODEL_DIR"],
        "track": "core",
        "family": "swift-qwen4-35b-a3b",
        "weight_format": "q4iq_core",
        "kv": os.environ["KV_MODE"],
        "max_seq": int(os.environ["MAX_SEQ_GB10"]),
        "max_tokens": int(os.environ["MAX_TOKENS_GB10"]),
        "mode": os.environ["MODE"],
        "sampling_preset": os.environ["SAMPLING_PRESET"],
        "reasoning_effort": os.environ["REASONING_EFFORT_GB10"],
        "pin": _b("QWEN4_PIN"),
        "lazy_load": _b("QWEN4_LAZY_LOAD"),
        "idle_timeout_sec": float(os.environ["QWEN4_IDLE_TIMEOUT"]),
    },
]
print(json.dumps(pool))
'
  )"

  exec "${UV_PY[@]}" "$ROOT/engines/zako/tools/serve_zako.py" \
    --pool-config "$POOL_JSON" \
    --default-model "$DGX_DUAL_DEFAULT_MODEL" \
    --host "$HOST" --port "$PORT" \
    "$@"
fi

if [[ "$TRACK" == "gb10" ]]; then
  export ZAKO_PROFILE="${ZAKO_PROFILE:-gb10}"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
  GB10_MODEL_DIR="${GB10_MODEL_DIR:-$ROOT/models/Swift-Qwen4-35B-A3B-Q4_K_XL}"
  GB10_Q4IQ="${GB10_Q4IQ:-$GB10_MODEL_DIR/swift_q4kxl.q4iq}"
  GB10_PLE="${GB10_PLE:-$GB10_MODEL_DIR/Swift-Qwen4-35B-A3B-Q4_K_XL-00002-of-00002.gguf}"
  GB10_DFLASH="${GB10_DFLASH:-$ROOT/models/DFlash2/dflash2_q4.q4iq}"
  exec "${UV_PY[@]}" "$ROOT/engines/zako/tools/serve_zako.py" \
    --engine-bin "$ROOT/engines/zako/zako-core" \
    --model "$GB10_Q4IQ" \
    --ple-gguf "$GB10_PLE" \
    --tokenizer "$GB10_MODEL_DIR" \
    --dflash "$GB10_DFLASH" \
    --host "$HOST" --port "$PORT" \
    --kv "$KV_MODE" \
    --max-seq "${MAX_SEQ_GB10:-131072}" \
    --max-tokens "${MAX_TOKENS_GB10:-32768}" \
    --mode "$MODE" \
    --sampling-preset "$SAMPLING_PRESET" \
    --reasoning-effort "${REASONING_EFFORT_GB10:-xhigh}" \
    "$@"
fi

if [[ "$TRACK" == "lamq14" ]]; then
  LAMQ14_DIR="${LAMQ14_DIR:-$MODEL_CACHE/Qwen4-35B-A3B-LookAtMyQuant-14.7GB}"
  exec "${UV_PY[@]}" "$ROOT/engines/zako/tools/serve_lamq14.py" \
    --model "$LAMQ14_DIR" \
    --host "$HOST" --port "$PORT" \
    --max-seq "${MAX_SEQ_LAMQ14:-131072}" \
    --max-tokens "${MAX_TOKENS_LAMQ14:-$MAX_TOKENS}" \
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
  --max-tokens "$MAX_TOKENS"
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

exec "${UV_PY[@]}" "$ROOT/engines/zako/tools/serve_zako.py" "${ARGS[@]}" "$@"
