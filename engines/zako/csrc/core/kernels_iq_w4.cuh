#pragma once
// Wave 4 High-Throughput Ampere (sm_86 RTX 3090) + Ada (sm_89) + Blackwell (sm_120) Kernels.
// Umbrella header — includes modular domain headers in exact dependency order.

#include "kernels_iq_w4_s8tc.cuh"
#include "kernels_iq_w4_moe.cuh"
#include "kernels_iq_w4_attn.cuh"
#include "kernels_iq_w4_super.cuh"
#include "kernels_iq_w4_gdn_wy.cuh"
