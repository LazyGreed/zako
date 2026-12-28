#pragma once
// Wave 4/5/11 Union-KV Staging, GQA-8 FP16-TC Attention & GDN Conv Replay (split from kernels_iq_w4.cuh)

namespace q4iq {

// ============================================================================
#ifndef ZAKO_E2M1_KV_HELPERS
#define ZAKO_E2M1_KV_HELPERS
__device__ __forceinline__ uint8_t f32_to_e2m1(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    uint8_t mag = (ax < 0.25f) ? 0u :
                  (ax < 0.75f) ? 1u :
                  (ax < 1.25f) ? 2u :
                  (ax < 1.75f) ? 3u :
                  (ax < 2.50f) ? 4u :
                  (ax < 3.50f) ? 5u :
                  (ax < 5.00f) ? 6u : 7u;
    return sign | mag;
}
__device__ __forceinline__ float e2m1_to_f32(uint8_t n) {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[n & 0xFu];
}
#endif
// 5. GQA-8 FP16-TC Attention (BF16 / INT8 / INT4 / FP4 E2M1 KV -> 3.23x faster prefill QSA!)
// ============================================================================

// ============================================================================
// Wave 5 (sm_86 256K): Zero-Extra-VRAM Union-KV Staging for UVA INT4 KV Cache
// Deduplicates top-512 groups across tiles of Q tokens (B=2..8 verify & B=2048
// prefill) and stages them coalesced into VRAM (d_phase_arena tail), turning
// 24 GB/chunk scattered PCIe reads into ~0.6 GB coalesced reads (0-DIFF!).
// ============================================================================
__global__ void __launch_bounds__(256) k_qsa_stage_contig_kv_int4_iq(
    const uint8_t* __restrict__ src_k, const uint8_t* __restrict__ src_v,
    const half* __restrict__ src_ks, const half* __restrict__ src_vs,
    uint8_t* __restrict__ dst_k, uint8_t* __restrict__ dst_v,
    half* __restrict__ dst_ks, half* __restrict__ dst_vs,
    const int* __restrict__ d_base_pos, int base_pos_imm, int B, int max_tok
) {
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    int n_tok = min(base_pos + B, max_tok);
    int n_grp = (n_tok + 3) >> 2;
    int tid = threadIdx.x;
    for (int g = blockIdx.x; g < n_grp; g += gridDim.x) {
        int rem_tok = min(4, n_tok - (g << 2));
        int n_u4_kv = rem_tok * 16;
        int n_u4_sc = rem_tok * 2;
        size_t kv_u4_off = (size_t)g * 64;
        size_t sc_u4_off = (size_t)g * 8;
        if (tid < n_u4_kv) {
            reinterpret_cast<uint4*>(dst_k)[kv_u4_off + tid] = reinterpret_cast<const uint4*>(src_k)[kv_u4_off + tid];
        } else if (tid >= 64 && tid < 64 + n_u4_kv) {
            int i = tid - 64;
            reinterpret_cast<uint4*>(dst_v)[kv_u4_off + i] = reinterpret_cast<const uint4*>(src_v)[kv_u4_off + i];
        } else if (tid >= 128 && tid < 128 + n_u4_sc) {
            int i = tid - 128;
            reinterpret_cast<uint4*>(dst_ks)[sc_u4_off + i] = reinterpret_cast<const uint4*>(src_ks)[sc_u4_off + i];
        } else if (tid >= 136 && tid < 136 + n_u4_sc) {
            int i = tid - 136;
            reinterpret_cast<uint4*>(dst_vs)[sc_u4_off + i] = reinterpret_cast<const uint4*>(src_vs)[sc_u4_off + i];
        }
    }
}

__global__ void __launch_bounds__(256) k_qsa_union_mark_iq(
    const int* __restrict__ topk, int* __restrict__ gmap,
    int* __restrict__ glist, int* __restrict__ d_num_u,
    const int* __restrict__ d_base_pos, int base_pos_imm, int max_groups
) {
    int q = blockIdx.x;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    int valid_len = base_pos + q + 1;
    int n_grp = min(valid_len >> 2, 512);
    const int* row = topk + (size_t)q * 512;
    for (int j = threadIdx.x; j < n_grp; j += blockDim.x) {
        int g = row[j];
        if (g >= 0 && g < max_groups && gmap[g] == -1) {
            if (atomicCAS(&gmap[g], -1, -2) == -1) {
                int u = atomicAdd(d_num_u, 1);
                glist[u] = g;
                gmap[g] = u;
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_qsa_union_remap_iq(
    const int* __restrict__ topk, const int* __restrict__ gmap,
    int* __restrict__ dst_topk,
    const int* __restrict__ d_base_pos, int base_pos_imm, int max_groups
) {
    int q = blockIdx.x;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    int valid_len = base_pos + q + 1;
    int n_grp = min(valid_len >> 2, 512);
    const int* srow = topk + (size_t)q * 512;
    int* drow = dst_topk + (size_t)q * 512;
    for (int j = threadIdx.x; j < 512; j += blockDim.x) {
        int g = (j < n_grp) ? srow[j] : -1;
        drow[j] = (g >= 0 && g < max_groups) ? gmap[g] : -1;
    }
}

__global__ void __launch_bounds__(256) k_qsa_gather_kv_int4_iq(
    const uint8_t* __restrict__ src_k, const uint8_t* __restrict__ src_v,
    const half* __restrict__ src_ks, const half* __restrict__ src_vs,
    uint8_t* __restrict__ dst_k, uint8_t* __restrict__ dst_v,
    half* __restrict__ dst_ks, half* __restrict__ dst_vs,
    const int* __restrict__ glist, const int* __restrict__ d_num_u
) {
    int U = *d_num_u;
    int tid = threadIdx.x;
    for (int u = blockIdx.x; u < U; u += gridDim.x) {
        int g = glist[u];
        size_t s_kv = (size_t)g * 64, d_kv = (size_t)u * 64;
        size_t s_sc = (size_t)g * 8,  d_sc = (size_t)u * 8;
        if (tid < 64) {
            reinterpret_cast<uint4*>(dst_k)[d_kv + tid] = reinterpret_cast<const uint4*>(src_k)[s_kv + tid];
        } else if (tid < 128) {
            int i = tid - 64;
            reinterpret_cast<uint4*>(dst_v)[d_kv + i] = reinterpret_cast<const uint4*>(src_v)[s_kv + i];
        } else if (tid < 136) {
            int i = tid - 128;
            reinterpret_cast<uint4*>(dst_ks)[d_sc + i] = reinterpret_cast<const uint4*>(src_ks)[s_sc + i];
        } else if (tid < 144) {
            int i = tid - 136;
            reinterpret_cast<uint4*>(dst_vs)[d_sc + i] = reinterpret_cast<const uint4*>(src_vs)[s_sc + i];
        }
    }
}

__global__ void __launch_bounds__(256) k_qsa_union_clear_iq(
    int* __restrict__ gmap, const int* __restrict__ glist, int* __restrict__ d_num_u
) {
    int U = *d_num_u;
    for (int u = threadIdx.x; u < U; u += blockDim.x) {
        gmap[glist[u]] = -1;
    }
    __syncthreads();
    if (threadIdx.x == 0) *d_num_u = 0;
}

template<int K_MODE, int V_MODE = K_MODE>
__global__ void __launch_bounds__(128) k_qsa_gqa8_f16tc_iq(
    const __nv_bfloat16* __restrict__ Q,
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    const half* __restrict__ K_scales,
    const half* __restrict__ V_scales,
    const int* __restrict__ topk_grp,
    float* __restrict__ part_O,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ d_base_pos, int base_pos_imm, int n_splits,
    const int* __restrict__ slot_page_table = nullptr,
    const void* __restrict__ K_tail = nullptr,
    const void* __restrict__ V_tail = nullptr,
    const half* __restrict__ Ks_tail = nullptr,
    const half* __restrict__ Vs_tail = nullptr,
    const uint8_t* __restrict__ d_tree_anc_mask = nullptr,
    int tree_base_pos = 0,
    int tree_vt = 0,
    const void* const* __restrict__ k_page_ptrs = nullptr,
    const void* const* __restrict__ v_page_ptrs = nullptr,
    const half* const* __restrict__ ks_page_ptrs = nullptr,
    const half* const* __restrict__ vs_page_ptrs = nullptr
) {
    int b  = blockIdx.x;
    int kh = blockIdx.y;
    int sp = blockIdx.z;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int gth = lane & 3;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    int t_base   = (tree_base_pos >= 0) ? tree_base_pos : base_pos;

    int valid_len   = base_pos + b + 1;
    if (d_tree_anc_mask != nullptr && tree_vt > 0 && valid_len < t_base + tree_vt) {
        valid_len = t_base + tree_vt;
    }
    int tail_start  = valid_len & ~3;
    int tail_len    = valid_len - tail_start;
    int n_grp_items = (topk_grp != nullptr) ? min(valid_len >> 2, 512) : 0;
    int n_items     = (topk_grp != nullptr) ? (n_grp_items * 4 + tail_len) : valid_len;
    int chunk = (n_items + n_splits - 1) / n_splits;
    int i0 = sp * chunk, i1 = min(n_items, i0 + chunk);

    __shared__ half  sQ[8][264];
    __shared__ half  sK[16][264];
    __shared__ half  sV[16][264];
    __shared__ float sS_part[4][16][8];
    __shared__ half  sP[8][24];
    __shared__ float s_alpha[8];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ int   s_pos[16];
    __shared__ uint8_t s_tail[16];

    for (int idx = tid; idx < 8 * 32; idx += 128) {
        int qh_l = idx >> 5, c = (idx & 31) * 8;
        uint4 qv = *reinterpret_cast<const uint4*>(Q + ((size_t)b * 16 + kh * 8 + qh_l) * 256 + c);
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
        half2 h[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(q2[j]);
            h[j] = __floats2half2_rn(f.x * 0.0625f, f.y * 0.0625f);
        }
        *reinterpret_cast<uint4*>(&sQ[qh_l][c]) = *reinterpret_cast<const uint4*>(h);
    }
    if (tid < 8) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    __syncthreads();

    float acc_o[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
    int d_base = wid * 64;
    const int* grp_ptr = (topk_grp != nullptr) ? (topk_grp + (size_t)b * 512) : nullptr;

    for (int ii = i0; ii < i1; ii += 16) {
        if (tid < 16) {
            int idx = ii + tid, pos = -1;
            uint8_t is_tl = 0;
            if (idx < i1) {
                if (grp_ptr != nullptr) {
                    if (idx < n_grp_items * 4) { int g = grp_ptr[idx >> 2]; if (g >= 0) pos = (g << 2) + (idx & 3); }
                    else { pos = tail_start + (idx - n_grp_items * 4); is_tl = (K_tail != nullptr) ? 1 : 0; }
                } else pos = idx;
            }
            bool ok_p = (K_tail != nullptr && !is_tl) ? (pos >= 0) : (pos >= 0 && pos < valid_len);
            if (ok_p && d_tree_anc_mask != nullptr) {
                uint8_t mask = d_tree_anc_mask[b];
                ok_p = (pos < t_base) ||
                       (pos < t_base + tree_vt && (((mask >> (pos - t_base)) & 1u) != 0u));
            }
            int phys_pos = ok_p
                ? ((slot_page_table != nullptr) ? ((slot_page_table[pos >> 8] << 8) | (pos & 255)) : pos)
                : -1;
            s_pos[tid] = phys_pos;
            s_tail[tid] = is_tl;
        }
        __syncthreads();

        for (int idx = tid; idx < 16 * 32; idx += 128) {
            int kt = idx >> 5, c = (idx & 31) * 8;
            int pos = s_pos[kt];
            if (pos >= 0) {
                const bool tl = (K_tail != nullptr && s_tail[kt] != 0);
                const bool use_pp = (!tl && k_page_ptrs != nullptr && slot_page_table != nullptr);
                const int phys_pg = use_pp ? (pos >> 8) : 0;
                const int tok_p   = use_pp ? (pos & 255) : pos;
                const void* K_src  = use_pp ? k_page_ptrs[phys_pg] : K_cache;
                const void* V_src  = use_pp ? v_page_ptrs[phys_pg] : V_cache;
                const half* Ks_src = (use_pp && ks_page_ptrs != nullptr) ? ks_page_ptrs[phys_pg] : K_scales;
                const half* Vs_src = (use_pp && vs_page_ptrs != nullptr) ? vs_page_ptrs[phys_pg] : V_scales;
                size_t kv_base = (size_t)tok_p * 2 + kh;
                half2 hk[4], hv[4];
                if constexpr (K_MODE == 0) {
                    uint4 ku = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(K_src) + kv_base * 256 + c);
                    const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 fk = __bfloat1622float2(kp[j]);
                        hk[j] = __floats2half2_rn(fk.x, fk.y);
                    }
                } else if constexpr (K_MODE == 1) {
                    int blk32 = c >> 5;
                    float ksc = __half2float(Ks_src[kv_base * 8 + blk32]);
                    uint2 ku = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(K_src) + kv_base * 256 + c);
                    const int8_t* kp = reinterpret_cast<const int8_t*>(&ku);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        hk[j] = __floats2half2_rn((float)kp[2*j] * ksc, (float)kp[2*j+1] * ksc);
                    }
                } else {
                    int blk32 = c >> 5;
                    const half* Ksc_p = tl ? Ks_tail : Ks_src;
                    const uint8_t* Kc_p = reinterpret_cast<const uint8_t*>(tl ? K_tail : K_src);
                    float ksc = __half2float(Ksc_p[kv_base * 8 + blk32]);
                    uint32_t kw = *reinterpret_cast<const uint32_t*>(Kc_p + kv_base * 128 + (c >> 1));
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint8_t kb = (uint8_t)((kw >> (j * 8)) & 0xFFu);
                        if constexpr (K_MODE == 3) {
                            hk[j] = __floats2half2_rn(e2m1_to_f32(kb & 0xFu) * ksc, e2m1_to_f32(kb >> 4) * ksc);
                        } else {
                            hk[j] = __floats2half2_rn((float)((int)(kb & 0xF) - 8) * ksc, (float)((int)(kb >> 4) - 8) * ksc);
                        }
                    }
                }
                if constexpr (V_MODE == 0) {
                    uint4 vu = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(V_src) + kv_base * 256 + c);
                    const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 fv = __bfloat1622float2(vp[j]);
                        hv[j] = __floats2half2_rn(fv.x, fv.y);
                    }
                } else if constexpr (V_MODE == 1) {
                    int blk32 = c >> 5;
                    float vsc = __half2float(Vs_src[kv_base * 8 + blk32]);
                    uint2 vu = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(V_src) + kv_base * 256 + c);
                    const int8_t* vp = reinterpret_cast<const int8_t*>(&vu);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        hv[j] = __floats2half2_rn((float)vp[2*j] * vsc, (float)vp[2*j+1] * vsc);
                    }
                } else {
                    int blk32 = c >> 5;
                    const half* Vsc_p = tl ? Vs_tail : Vs_src;
                    const uint8_t* Vc_p = reinterpret_cast<const uint8_t*>(tl ? V_tail : V_src);
                    float vsc = __half2float(Vsc_p[kv_base * 8 + blk32]);
                    uint32_t vw = *reinterpret_cast<const uint32_t*>(Vc_p + kv_base * 128 + (c >> 1));
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint8_t vb = (uint8_t)((vw >> (j * 8)) & 0xFFu);
                        if constexpr (V_MODE == 3) {
                            hv[j] = __floats2half2_rn(e2m1_to_f32(vb & 0xFu) * vsc, e2m1_to_f32(vb >> 4) * vsc);
                        } else {
                            hv[j] = __floats2half2_rn((float)((int)(vb & 0xF) - 8) * vsc, (float)((int)(vb >> 4) - 8) * vsc);
                        }
                    }
                }
                *reinterpret_cast<uint4*>(&sK[kt][c]) = *reinterpret_cast<const uint4*>(hk);
                *reinterpret_cast<uint4*>(&sV[kt][c]) = *reinterpret_cast<const uint4*>(hv);
            } else {
                *reinterpret_cast<uint4*>(&sK[kt][c]) = make_uint4(0,0,0,0);
                *reinterpret_cast<uint4*>(&sV[kt][c]) = make_uint4(0,0,0,0);
            }
        }
        __syncthreads();

        float sc[4] = {0,0,0,0};
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            int c0 = d_base + kk + gth * 2, c1 = c0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sK[gid    ][c0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sK[gid + 8][c0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sK[gid    ][c1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sK[gid + 8][c1]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sQ[gid][c0]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sQ[gid][c1]);
            mma_m16n8k16_f16(sc[0], sc[1], sc[2], sc[3], a0, a1, a2, a3, b0, b1);
        }
        sS_part[wid][gid    ][2*gth+0] = sc[0]; sS_part[wid][gid    ][2*gth+1] = sc[1];
        sS_part[wid][gid + 8][2*gth+0] = sc[2]; sS_part[wid][gid + 8][2*gth+1] = sc[3];
        __syncthreads();
        if (tid < 8) {
            int qh_l = tid;
            float sv[16];
            float m_old = s_m[qh_l], m_new = m_old;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float tot = (sS_part[0][k][qh_l] + sS_part[1][k][qh_l]) + (sS_part[2][k][qh_l] + sS_part[3][k][qh_l]);
                sv[k] = (s_pos[k] >= 0) ? tot : -1e30f;
                m_new = fmaxf(m_new, sv[k]);
            }
            float alpha = (s_l[qh_l] > 0.0f) ? __expf(m_old - m_new) : 0.0f;
            float l_add = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float p = (s_pos[k] >= 0) ? __expf(sv[k] - m_new) : 0.0f;
                sP[qh_l][k] = __float2half(p);
                l_add += p;
            }
            s_alpha[qh_l] = alpha;
            s_m[qh_l] = m_new;
            s_l[qh_l] = fmaf(s_l[qh_l], alpha, l_add);
        }
        __syncthreads();

        float al0 = s_alpha[2*gth + 0], al1 = s_alpha[2*gth + 1];
        uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sP[gid][gth * 2]);
        uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&sP[gid][gth * 2 + 8]);
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            acc_o[im][0] *= al0; acc_o[im][1] *= al1;
            acc_o[im][2] *= al0; acc_o[im][3] *= al1;
            int d0 = d_base + im * 16 + gid, d1 = d0 + 8;
            int k0 = gth * 2, k1 = k0 + 8;
            half2 hv0 = __halves2half2(sV[k0][d0], sV[k0+1][d0]);
            half2 hv1 = __halves2half2(sV[k0][d1], sV[k0+1][d1]);
            half2 hv2 = __halves2half2(sV[k1][d0], sV[k1+1][d0]);
            half2 hv3 = __halves2half2(sV[k1][d1], sV[k1+1][d1]);
            uint32_t va0 = *reinterpret_cast<const uint32_t*>(&hv0);
            uint32_t va1 = *reinterpret_cast<const uint32_t*>(&hv1);
            uint32_t va2 = *reinterpret_cast<const uint32_t*>(&hv2);
            uint32_t va3 = *reinterpret_cast<const uint32_t*>(&hv3);
            mma_m16n8k16_f16(acc_o[im][0], acc_o[im][1], acc_o[im][2], acc_o[im][3], va0, va1, va2, va3, pb0, pb1);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        int d0 = d_base + im * 16 + gid, d1 = d0 + 8;
        int q0 = kh * 8 + 2 * gth + 0, q1 = q0 + 1;
        part_O[(((size_t)b * 16 + q0) * n_splits + sp) * 256 + d0] = acc_o[im][0];
        part_O[(((size_t)b * 16 + q1) * n_splits + sp) * 256 + d0] = acc_o[im][1];
        part_O[(((size_t)b * 16 + q0) * n_splits + sp) * 256 + d1] = acc_o[im][2];
        part_O[(((size_t)b * 16 + q1) * n_splits + sp) * 256 + d1] = acc_o[im][3];
    }
    if (tid < 8) {
        size_t oi = ((size_t)b * 16 + kh * 8 + tid) * n_splits + sp;
        part_m[oi] = s_m[tid];
        part_l[oi] = s_l[tid];
    }
}

// GB10 sm_121a: Multi-query-token (QT=4) cooperative-tile FP16-TC GQA8 dense causal prefill attention.
// Shares sK/sV loads & INT8->FP16 dequant across QT consecutive query tokens (4x less KV DRAM traffic!).
template<int K_MODE, int QT, int V_MODE = K_MODE>
__global__ void __launch_bounds__(128) k_qsa_gqa8_f16tc_qt_iq(
    const __nv_bfloat16* __restrict__ Q,
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    const half* __restrict__ K_scales,
    const half* __restrict__ V_scales,
    float* __restrict__ part_O,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ d_base_pos, int base_pos_imm, int B,
    const int* __restrict__ slot_page_table = nullptr,
    const void* const* __restrict__ k_page_ptrs = nullptr,
    const void* const* __restrict__ v_page_ptrs = nullptr,
    const half* const* __restrict__ ks_page_ptrs = nullptr,
    const half* const* __restrict__ vs_page_ptrs = nullptr
) {
    int b0 = blockIdx.x * QT;
    int kh = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int gth = lane & 3;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;

    int q_cnt = min(QT, B - b0);
    if (q_cnt <= 0) return;
    int max_valid = base_pos + b0 + q_cnt;

    __shared__ half  sQ[QT][8][264];
    __shared__ half  sK[16][264];
    __shared__ half  sV[16][264];
    __shared__ float sS_part[QT][4][16][8];
    __shared__ half  sP[QT][8][24];
    __shared__ float s_alpha[QT][8];
    __shared__ float s_m[QT][8];
    __shared__ float s_l[QT][8];
    __shared__ int   s_pos[16];

    for (int q = 0; q < q_cnt; ++q) {
        int b = b0 + q;
        for (int idx = tid; idx < 8 * 32; idx += 128) {
            int qh_l = idx >> 5, c = (idx & 31) * 8;
            uint4 qv = *reinterpret_cast<const uint4*>(Q + ((size_t)b * 16 + kh * 8 + qh_l) * 256 + c);
            const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
            half2 h[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(q2[j]);
                h[j] = __floats2half2_rn(f.x * 0.0625f, f.y * 0.0625f);
            }
            *reinterpret_cast<uint4*>(&sQ[q][qh_l][c]) = *reinterpret_cast<const uint4*>(h);
        }
    }
    if (tid < QT * 8) {
        int q = tid >> 3, qh_l = tid & 7;
        s_m[q][qh_l] = -1e30f;
        s_l[q][qh_l] = 0.0f;
    }
    __syncthreads();

    float acc_o[QT][4][4];
    #pragma unroll
    for (int q = 0; q < QT; ++q)
        #pragma unroll
        for (int im = 0; im < 4; ++im)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc_o[q][im][r] = 0.0f;

    int d_base = wid * 64;

    const bool use_pp = (k_page_ptrs != nullptr && slot_page_table != nullptr);
    for (int ii = 0; ii < max_valid; ii += 16) {
        const int tile_phys_pg = use_pp ? slot_page_table[ii >> 8] : 0;
        const void* K_src  = use_pp ? k_page_ptrs[tile_phys_pg] : K_cache;
        const void* V_src  = use_pp ? v_page_ptrs[tile_phys_pg] : V_cache;
        const half* Ks_src = (use_pp && ks_page_ptrs != nullptr) ? ks_page_ptrs[tile_phys_pg] : K_scales;
        const half* Vs_src = (use_pp && vs_page_ptrs != nullptr) ? vs_page_ptrs[tile_phys_pg] : V_scales;
        if (tid < 16) {
            int pos = ii + tid;
            int phys_pos = (pos < max_valid)
                ? (use_pp ? (pos & 255) : ((slot_page_table != nullptr) ? ((slot_page_table[pos >> 8] << 8) | (pos & 255)) : pos))
                : -1;
            s_pos[tid] = phys_pos;
        }
        __syncthreads();

        for (int idx = tid; idx < 16 * 32; idx += 128) {
            int kt = idx >> 5, c = (idx & 31) * 8;
            int pos = s_pos[kt];
            if (pos >= 0) {
                size_t kv_base = (size_t)pos * 2 + kh;
                half2 hk[4], hv[4];
                if constexpr (K_MODE == 0) {
                    uint4 ku = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(K_src) + kv_base * 256 + c);
                    const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 fk = __bfloat1622float2(kp[j]);
                        hk[j] = __floats2half2_rn(fk.x, fk.y);
                    }
                } else if constexpr (K_MODE == 1) {
                    int blk32 = c >> 5;
                    float ksc = __half2float(Ks_src[kv_base * 8 + blk32]);
                    uint2 ku = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(K_src) + kv_base * 256 + c);
                    const int8_t* kp = reinterpret_cast<const int8_t*>(&ku);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        hk[j] = __floats2half2_rn((float)kp[2*j] * ksc, (float)kp[2*j+1] * ksc);
                    }
                } else {
                    int blk32 = c >> 5;
                    float ksc = __half2float(Ks_src[kv_base * 8 + blk32]);
                    uint32_t kw = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(K_src) + kv_base * 128 + (c >> 1));
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint8_t kb = (uint8_t)((kw >> (j * 8)) & 0xFFu);
                        if constexpr (K_MODE == 3) {
                            hk[j] = __floats2half2_rn(e2m1_to_f32(kb & 0xFu) * ksc, e2m1_to_f32(kb >> 4) * ksc);
                        } else {
                            hk[j] = __floats2half2_rn((float)((int)(kb & 0xF) - 8) * ksc, (float)((int)(kb >> 4) - 8) * ksc);
                        }
                    }
                }
                if constexpr (V_MODE == 0) {
                    uint4 vu = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(V_src) + kv_base * 256 + c);
                    const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 fv = __bfloat1622float2(vp[j]);
                        hv[j] = __floats2half2_rn(fv.x, fv.y);
                    }
                } else if constexpr (V_MODE == 1) {
                    int blk32 = c >> 5;
                    float vsc = __half2float(Vs_src[kv_base * 8 + blk32]);
                    uint2 vu = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(V_src) + kv_base * 256 + c);
                    const int8_t* vp = reinterpret_cast<const int8_t*>(&vu);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        hv[j] = __floats2half2_rn((float)vp[2*j] * vsc, (float)vp[2*j+1] * vsc);
                    }
                } else {
                    int blk32 = c >> 5;
                    float vsc = __half2float(Vs_src[kv_base * 8 + blk32]);
                    uint32_t vw = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(V_src) + kv_base * 128 + (c >> 1));
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint8_t vb = (uint8_t)((vw >> (j * 8)) & 0xFFu);
                        if constexpr (V_MODE == 3) {
                            hv[j] = __floats2half2_rn(e2m1_to_f32(vb & 0xFu) * vsc, e2m1_to_f32(vb >> 4) * vsc);
                        } else {
                            hv[j] = __floats2half2_rn((float)((int)(vb & 0xF) - 8) * vsc, (float)((int)(vb >> 4) - 8) * vsc);
                        }
                    }
                }
                *reinterpret_cast<uint4*>(&sK[kt][c]) = *reinterpret_cast<const uint4*>(hk);
                *reinterpret_cast<uint4*>(&sV[kt][c]) = *reinterpret_cast<const uint4*>(hv);
            } else {
                *reinterpret_cast<uint4*>(&sK[kt][c]) = make_uint4(0,0,0,0);
                *reinterpret_cast<uint4*>(&sV[kt][c]) = make_uint4(0,0,0,0);
            }
        }
        __syncthreads();

        // Q * K^T for all QT query tokens reusing sK in SMEM
        float sc[QT][4];
        #pragma unroll
        for (int q = 0; q < QT; ++q) {
            sc[q][0] = sc[q][1] = sc[q][2] = sc[q][3] = 0.0f;
        }
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            int c0 = d_base + kk + gth * 2, c1 = c0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sK[gid    ][c0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sK[gid + 8][c0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sK[gid    ][c1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sK[gid + 8][c1]);
            #pragma unroll
            for (int q = 0; q < QT; ++q) {
                if (q < q_cnt) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sQ[q][gid][c0]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sQ[q][gid][c1]);
                    mma_m16n8k16_f16(sc[q][0], sc[q][1], sc[q][2], sc[q][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        #pragma unroll
        for (int q = 0; q < QT; ++q) {
            if (q < q_cnt) {
                sS_part[q][wid][gid    ][2*gth+0] = sc[q][0]; sS_part[q][wid][gid    ][2*gth+1] = sc[q][1];
                sS_part[q][wid][gid + 8][2*gth+0] = sc[q][2]; sS_part[q][wid][gid + 8][2*gth+1] = sc[q][3];
            }
        }
        __syncthreads();

        // Online softmax for all QT*8 heads in parallel (1 warp for QT=4!)
        if (tid < q_cnt * 8) {
            int q = tid >> 3, qh_l = tid & 7;
            int valid_q = base_pos + b0 + q + 1;
            float sv[16];
            float m_old = s_m[q][qh_l], m_new = m_old;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float tot = (sS_part[q][0][k][qh_l] + sS_part[q][1][k][qh_l]) +
                            (sS_part[q][2][k][qh_l] + sS_part[q][3][k][qh_l]);
                bool ok = ((ii + k) < valid_q);
                sv[k] = ok ? tot : -1e30f;
                m_new = fmaxf(m_new, sv[k]);
            }
            float alpha = (s_l[q][qh_l] > 0.0f) ? __expf(m_old - m_new) : 0.0f;
            float l_add = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                bool ok = ((ii + k) < valid_q);
                float p = ok ? __expf(sv[k] - m_new) : 0.0f;
                sP[q][qh_l][k] = __float2half(p);
                l_add += p;
            }
            s_alpha[q][qh_l] = alpha;
            s_m[q][qh_l] = m_new;
            s_l[q][qh_l] = fmaf(s_l[q][qh_l], alpha, l_add);
        }
        __syncthreads();

        // P * V for all QT query tokens reusing sV in SMEM
        #pragma unroll
        for (int q = 0; q < QT; ++q) {
            if (q < q_cnt) {
                float al0 = s_alpha[q][2*gth + 0], al1 = s_alpha[q][2*gth + 1];
                #pragma unroll
                for (int im = 0; im < 4; ++im) {
                    acc_o[q][im][0] *= al0; acc_o[q][im][1] *= al1;
                    acc_o[q][im][2] *= al0; acc_o[q][im][3] *= al1;
                }
            }
        }
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            int d0 = d_base + im * 16 + gid, d1 = d0 + 8;
            int k0 = gth * 2, k1 = k0 + 8;
            half2 hv0 = __halves2half2(sV[k0][d0], sV[k0+1][d0]);
            half2 hv1 = __halves2half2(sV[k0][d1], sV[k0+1][d1]);
            half2 hv2 = __halves2half2(sV[k1][d0], sV[k1+1][d0]);
            half2 hv3 = __halves2half2(sV[k1][d1], sV[k1+1][d1]);
            uint32_t va0 = *reinterpret_cast<const uint32_t*>(&hv0);
            uint32_t va1 = *reinterpret_cast<const uint32_t*>(&hv1);
            uint32_t va2 = *reinterpret_cast<const uint32_t*>(&hv2);
            uint32_t va3 = *reinterpret_cast<const uint32_t*>(&hv3);
            #pragma unroll
            for (int q = 0; q < QT; ++q) {
                if (q < q_cnt) {
                    uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sP[q][gid][gth * 2]);
                    uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&sP[q][gid][gth * 2 + 8]);
                    mma_m16n8k16_f16(acc_o[q][im][0], acc_o[q][im][1], acc_o[q][im][2], acc_o[q][im][3], va0, va1, va2, va3, pb0, pb1);
                }
            }
        }
        __syncthreads();
    }

    for (int q = 0; q < q_cnt; ++q) {
        int b = b0 + q;
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            int d0 = d_base + im * 16 + gid, d1 = d0 + 8;
            int q0 = kh * 8 + 2 * gth + 0, q1 = q0 + 1;
            part_O[((size_t)b * 16 + q0) * 256 + d0] = acc_o[q][im][0];
            part_O[((size_t)b * 16 + q1) * 256 + d0] = acc_o[q][im][1];
            part_O[((size_t)b * 16 + q0) * 256 + d1] = acc_o[q][im][2];
            part_O[((size_t)b * 16 + q1) * 256 + d1] = acc_o[q][im][3];
        }
    }
    if (tid < q_cnt * 8) {
        int q = tid >> 3, qh_l = tid & 7;
        size_t oi = (size_t)(b0 + q) * 16 + kh * 8 + qh_l;
        part_m[oi] = s_m[q][qh_l];
        part_l[oi] = s_l[q][qh_l];
    }
}

// ============================================================================
// 6b. Wave 11: Replay post-conv qkv from BF16 preconv_save into d_gdn_qkvz AND commit conv_state in-place!
// Eliminates d_gdn_qkvz_save[30] completely (-180 MiB VRAM at T=256 -> +155 resident VRAM experts!)
__global__ void __launch_bounds__(128) k_gdn_conv1d_silu_replay_iq(
    const __nv_bfloat16* __restrict__ preconv_save, // [max_T, 8192] BF16
    __nv_bfloat16* __restrict__ qkvz_out,           // [B, 12288] BF16 (writes cols 0..8191)
    const float* __restrict__ conv_w,               // [8192, 4] F32
    float* __restrict__ conv_state,                 // [3, 8192] F32 (updated in-place!)
    int B
) {
    int c = blockIdx.x * 128 + threadIdx.x;
    if (c >= GDN_QKV_DIM) return;
    float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1], w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    float h0 = conv_state[0 * GDN_QKV_DIM + c];
    float h1 = conv_state[1 * GDN_QKV_DIM + c];
    float h2 = conv_state[2 * GDN_QKV_DIM + c];
    for (int b = 0; b < B; ++b) {
        float x = __bfloat162float(preconv_save[(size_t)b * GDN_QKV_DIM + c]);
        float y = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3)));
        qkvz_out[(size_t)b * 12288 + c] = __float2bfloat16(silu_f32(y));
        h0 = h1; h1 = h2; h2 = x;
    }
    conv_state[0 * GDN_QKV_DIM + c] = h0;
    conv_state[1 * GDN_QKV_DIM + c] = h1;
    conv_state[2 * GDN_QKV_DIM + c] = h2;
}

// 6. Zero-Stack Arbitrary-Length GDN Conv1D Commit (acc_len = 1..64!)
// ============================================================================
__global__ void __launch_bounds__(256) k_gdn_conv_commit_all30_any_iq(
    float* const* __restrict__ conv_states,           // [30] -> [max_slots, 3, 8192]
    __nv_bfloat16* const* __restrict__ preconv_saves, // [30] -> [max_T, 8192] BF16 (bit-exact!)
    int acc_len,
    int slot_lane = 0,
    const int32_t* __restrict__ d_acc_nodes = nullptr
) {
    int c  = blockIdx.x * 256 + threadIdx.x;
    int gi = blockIdx.y;
    if (c >= GDN_QKV_DIM) return;
    float* cs = conv_states[gi] + (size_t)slot_lane * (3ULL * GDN_QKV_DIM);
    const __nv_bfloat16* ps = preconv_saves[gi];
    float o0 = cs[0 * GDN_QKV_DIM + c];
    float o1 = cs[1 * GDN_QKV_DIM + c];
    float o2 = cs[2 * GDN_QKV_DIM + c];
    auto get_val = [&](int idx) -> float {
        if (idx == 0) return o0;
        if (idx == 1) return o1;
        if (idx == 2) return o2;
        int step = idx - 3;
        int node = (d_acc_nodes != nullptr) ? d_acc_nodes[step] : step;
        return __bfloat162float(ps[(size_t)node * GDN_QKV_DIM + c]);
    };
    cs[0 * GDN_QKV_DIM + c] = get_val(acc_len + 0);
    cs[1 * GDN_QKV_DIM + c] = get_val(acc_len + 1);
    cs[2 * GDN_QKV_DIM + c] = get_val(acc_len + 2);
}

// High-occupancy 64-block GDN Conv1D (128 threads/block -> 64 blocks on 82 SMs!)
__global__ void __launch_bounds__(128) k_gdn_conv1d_silu_fast_iq(
    __nv_bfloat16* __restrict__ qkvz,       // [B, 12288]
    const float* __restrict__ conv_w,       // [8192, 4] F32
    float* __restrict__ conv_state,         // [3, 8192] F32
    __nv_bfloat16* __restrict__ preconv_save, // optional [B, 8192] BF16 (bit-exact!)
    int B, int commit_n,
    const int8_t* __restrict__ d_tree_parent = nullptr,
    const uint8_t* __restrict__ d_tree_depth = nullptr
) {
    int c = blockIdx.x * 128 + threadIdx.x;
    if (c >= GDN_QKV_DIM) return;
    float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1], w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    float h0 = conv_state[0 * GDN_QKV_DIM + c];
    float h1 = conv_state[1 * GDN_QKV_DIM + c];
    float h2 = conv_state[2 * GDN_QKV_DIM + c];
    float s0 = h0, s1 = h1, s2 = h2;

    if (d_tree_parent != nullptr && B <= 8) {
        float cs[3] = {h0, h1, h2};
        float x_hist[8];
        for (int b = 0; b < B; ++b) {
            __nv_bfloat16 xb = qkvz[(size_t)b * 12288 + c];
            float x = __bfloat162float(xb);
            x_hist[b] = x;
            if (preconv_save != nullptr) preconv_save[(size_t)b * GDN_QKV_DIM + c] = xb;

            int p1 = (int)d_tree_parent[b];
            int p2 = (p1 >= 0) ? (int)d_tree_parent[p1] : -1;
            int p3 = (p2 >= 0) ? (int)d_tree_parent[p2] : -1;
            int dep = (d_tree_depth != nullptr) ? (int)d_tree_depth[b]
                                                : ((p1 < 0) ? 0 : ((p2 < 0) ? 1 : ((p3 < 0) ? 2 : 3)));
            float t_m1 = (p1 >= 0) ? x_hist[p1] : cs[2];
            float t_m2 = (p2 >= 0) ? x_hist[p2] : cs[min(2, 1 + dep)];
            float t_m3 = (p3 >= 0) ? x_hist[p3] : cs[min(2, dep)];

            float y = fmaf(t_m3, w0, fmaf(t_m2, w1, fmaf(t_m1, w2, x * w3)));
            qkvz[(size_t)b * 12288 + c] = __float2bfloat16(silu_f32(y));
            if (b + 1 == commit_n) { s0 = t_m2; s1 = t_m1; s2 = x; }
        }
    } else {
        for (int b = 0; b < B; ++b) {
            __nv_bfloat16 xb = qkvz[(size_t)b * 12288 + c];
            float x = __bfloat162float(xb);
            if (preconv_save != nullptr) preconv_save[(size_t)b * GDN_QKV_DIM + c] = xb;
            float y = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3)));
            qkvz[(size_t)b * 12288 + c] = __float2bfloat16(silu_f32(y));
            h0 = h1; h1 = h2; h2 = x;
            if (b + 1 == commit_n) { s0 = h0; s1 = h1; s2 = h2; }
        }
    }
    if (commit_n > 0) {
        conv_state[0 * GDN_QKV_DIM + c] = s0;
        conv_state[1 * GDN_QKV_DIM + c] = s1;
        conv_state[2 * GDN_QKV_DIM + c] = s2;
    }
}


} // namespace q4iq
