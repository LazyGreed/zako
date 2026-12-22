#pragma once
// High-throughput Ampere (sm_86 RTX 3090) + Ada (sm_89 RTX 4070/4090) + Blackwell (sm_120)
// CUDA kernels for Qwen4-35B-A3B GSQ-RCO / GGUF inference.
// Umbrella header — includes modular domain headers in exact dependency order.

#include "kernels_iq_sm86_dense.cuh"
#include "kernels_iq_sm86_moe_ops.cuh"
#include "kernels_iq_sm86_attn.cuh"
#include "kernels_iq_sm86_gdn_lmhead.cuh"
#include "kernels_iq_gdn_batch_commit.cuh"
#include "kernels_iq_sm86_dflash_batch.cuh"
#include "kernels_iq_w4.cuh"
#define ZAKO_NVFP4_MOE_WORKLIST 1
#include "kernels_iq_nvfp4_moe.cuh"
