#pragma once
// Iso-Budget Skinny Tree (N = 6..8) Builder & Lossless T>=0 Speculative Tree Verifier for DFlash2
// Single warp-per-slot CUDA kernels with zero host round-trips, matching DFlash2's top-16 candidate
// format (top16_v, top16_i), anchor layout, and target top-K sampling (temp, top_k, top_p, min_p).

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

namespace q4iq {

static constexpr int DF_TREE_MAX_N     = 8;
static constexpr int DF_TREE_MAX_DEPTH = 7;   // DFlash2 predicts 7 draft steps: s = 0..6 -> depth 1..7
static constexpr int DF_TREE_CAND_K    = 16;  // Matches DFlash2 top-16 LM-head output
static constexpr int DF_TREE_HPROJ_DIM = 256; // Matches DFlash2 CandidateSelector pred_cb/succ_cb/h_proj dim
static constexpr int DF_TREE_MAX_TOPK  = 64;  // Supports zako GPU top-32 (lm_top32) and up to top-64

// Per-slot iso-budget skinny tree plan (fixed MAX_TREE_N = 8 nodes, topological order).
// Node 0 is always the anchor root (parent_idx[0] = -1, depth[0] = 0, ancestor_mask[0] = 0x01).
// Every child node u (1 <= u < n_nodes) satisfies:
//   0 <= parent_idx[u] < u
//   depth[u] == depth[parent_idx[u]] + 1  (in [1..7])
//   ancestor_mask[u] == ancestor_mask[parent_idx[u]] | (1u << u)
struct alignas(16) DFlashTreePlan {
    static constexpr int MAX_TREE_N = DF_TREE_MAX_N;
    int64_t token_id[MAX_TREE_N];       // [0] = anchor, [1..n_nodes-1] = draft tokens
    int8_t  parent_idx[MAX_TREE_N];     // [0] = -1, [i] in [0..i-1]
    uint8_t depth[MAX_TREE_N];          // [0] = 0, [i] in [1..7]
    uint8_t ancestor_mask[MAX_TREE_N];  // 8-bit causal tree attention mask (bit j set iff j==i or j ancestor of i)
    int32_t n_nodes;                    // actual node count N in [1..MAX_TREE_N]
    float   node_score[MAX_TREE_N];     // cumulative log-prob score along root->node path (root = 0.0f)
};

// Per-slot target verification sampling parameters (matches zako SamplingParams semantics).
struct DFlashTreeVerifyParams {
    float   temp  = 0.0f;  // <= 0.0f => deterministic greedy (T=0); > 0.0f => lossless T>0
    int32_t top_k = 0;     // <= 0 => use all target top-K candidates
    float   top_p = 1.0f;  // (0, 1) => nucleus truncation
    float   min_p = 0.0f;  // (0, 1) => min_p truncation relative to top-1 prob
};

namespace detail {

__device__ __forceinline__ float df_tree_warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint64_t df_tree_splitmix64_next(uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Exact 53-bit uniform double in [0, 1)
__device__ __forceinline__ double df_tree_rand_u01(uint64_t& state) {
    uint64_t z = df_tree_splitmix64_next(state);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

// 1-warp evaluation of DFlash2's exact pair score S_s(pid, c) for all 16 candidates at step s:
//   S_s(pid, c) = unary_logits[s, c] + <pred_cb[pid] * h_proj[s], succ_cb[cand_ids[s, c]]>
// Each lane owns 8 contiguous dims of the 256-dim codebook vector via 128-bit uint4 loads.
// Writes all 16 scores into raw_sc[0..15] on lane 0.
__device__ __forceinline__ void df_tree_score_step_warp(
    int64_t pid,
    int s,
    const int64_t* __restrict__ cand_ids,      // [7, 16]
    const float* __restrict__ unary_logits,    // [7, 16]
    const __nv_bfloat16* __restrict__ h_proj,  // [7, 256] (nullable -> unary-only)
    const __nv_bfloat16* __restrict__ pred_cb, // [vocab, 256] (nullable -> unary-only)
    const __nv_bfloat16* __restrict__ succ_cb, // [vocab, 256] (nullable -> unary-only)
    int lane,
    float raw_sc[DF_TREE_CAND_K]
) {
    const bool use_pair = (h_proj != nullptr && pred_cb != nullptr && succ_cb != nullptr && pid >= 0);
    if (!use_pair) {
        if (lane == 0) {
            #pragma unroll
            for (int c = 0; c < DF_TREE_CAND_K; ++c) {
                raw_sc[c] = unary_logits[s * DF_TREE_CAND_K + c];
            }
        }
        return;
    }

    // Load pred_cb[pid, lane*8..lane*8+7] * h_proj[s, lane*8..lane*8+7] into registers (8 floats/lane)
    uint4 pv = reinterpret_cast<const uint4*>(pred_cb + (size_t)pid * DF_TREE_HPROJ_DIM)[lane];
    uint4 hv = reinterpret_cast<const uint4*>(h_proj + (size_t)s * DF_TREE_HPROJ_DIM)[lane];
    const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&pv);
    const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hv);

    float ph[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fp = __bfloat1622float2(pp[j]);
        float2 fh = __bfloat1622float2(hp[j]);
        ph[2 * j + 0] = fp.x * fh.x;
        ph[2 * j + 1] = fp.y * fh.y;
    }

    #pragma unroll
    for (int c = 0; c < DF_TREE_CAND_K; ++c) {
        int64_t cid = cand_ids[s * DF_TREE_CAND_K + c];
        uint4 kv = reinterpret_cast<const uint4*>(succ_cb + (size_t)cid * DF_TREE_HPROJ_DIM)[lane];
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
        float2 k0 = __bfloat1622float2(kp[0]);
        float2 k1 = __bfloat1622float2(kp[1]);
        float2 k2 = __bfloat1622float2(kp[2]);
        float2 k3 = __bfloat1622float2(kp[3]);
        float dot = fmaf(ph[0], k0.x, fmaf(ph[1], k0.y, fmaf(ph[2], k1.x, fmaf(ph[3], k1.y,
                    fmaf(ph[4], k2.x, fmaf(ph[5], k2.y, fmaf(ph[6], k3.x, ph[7] * k3.y)))))));
        dot = df_tree_warp_reduce_sum(dot);
        if (lane == 0) {
            raw_sc[c] = unary_logits[s * DF_TREE_CAND_K + c] + dot;
        }
    }
}

struct FrontierItem {
    int64_t tok;
    float   cum_score;
    int8_t  parent;
    uint8_t depth;
    uint8_t active;
};

// Lane-0 helper: convert raw_sc[16] to normalized log-probabilities at tree_temp and push top k_keep
// distinct candidates into the best-first frontier.
__device__ __forceinline__ void df_tree_push_children_lane0(
    int parent_node,
    uint8_t child_depth,
    float parent_score,
    const int64_t* __restrict__ step_cand_ids, // [16]
    const float raw_sc[DF_TREE_CAND_K],
    float inv_tree_temp,
    int k_keep,
    FrontierItem frontier[32],
    int& frontier_len
) {
    float max_sc = raw_sc[0];
    #pragma unroll
    for (int c = 1; c < DF_TREE_CAND_K; ++c) {
        if (raw_sc[c] > max_sc) max_sc = raw_sc[c];
    }
    float sum_exp = 0.0f;
    float scaled[DF_TREE_CAND_K];
    #pragma unroll
    for (int c = 0; c < DF_TREE_CAND_K; ++c) {
        float sv = (raw_sc[c] - max_sc) * inv_tree_temp;
        scaled[c] = sv;
        sum_exp += __expf(sv);
    }
    float log_z = __logf(fmaxf(sum_exp, 1e-30f));

    // Pick top k_keep distinct token IDs (k_keep <= 4)
    int64_t picked_toks[4];
    int n_picked = 0;
    for (int pick = 0; pick < k_keep && frontier_len < 32; ++pick) {
        int best_c = -1;
        float best_val = -1e30f;
        for (int c = 0; c < DF_TREE_CAND_K; ++c) {
            int64_t tid = step_cand_ids[c];
            bool dup = false;
            for (int p = 0; p < n_picked; ++p) {
                if (picked_toks[p] == tid) { dup = true; break; }
            }
            if (dup) continue;
            if (scaled[c] > best_val) {
                best_val = scaled[c];
                best_c = c;
            }
        }
        if (best_c < 0) break;
        int64_t tok = step_cand_ids[best_c];
        picked_toks[n_picked++] = tok;
        float log_q = scaled[best_c] - log_z; // <= 0.0f
        frontier[frontier_len++] = FrontierItem{
            tok,
            parent_score + log_q,
            static_cast<int8_t>(parent_node),
            child_depth,
            1u
        };
    }
}

} // namespace detail

// ============================================================================
// 1. Batched 1-Warp-Per-Slot Iso-Budget Skinny Tree Builder (N = 6..8)
// ============================================================================
// Launch: 1 warp per slot, e.g. <<<B_slots, 32>>> or <<<(B_slots + W - 1) / W, W * 32>>>
// Builds an iso-budget N-node skinny tree per slot in 1 single CUDA launch with zero host sync:
//   - Always rooted at anchor node 0 (parent=-1, depth=0, ancestor_mask=0x01).
//   - Best-first expansion over exact DFlash2 factored log-probabilities
//       log q_s(b | a) = log_softmax_b(S_s(a, b) / tree_temp)
//     where S_s(a, b) = unary_logits[s, b] + <pred_cb[a] * h_proj[s], succ_cb[b]>.
//   - Automatically adapts tree shape to entropy: collapses to a deep chain when top-1 dominates,
//     and allocates depth-1 top-2/3 branches + depth-2 continuations under higher T=0.6 entropy.
__global__ void k_df_build_skinny_tree_batch_iq(
    const int64_t* __restrict__ anchor_toks,      // [B_slots]
    const int64_t* __restrict__ cand_ids_all,     // [B_slots * 7, 16] (d_top16_i)
    const float* __restrict__ unary_logits_all,   // [B_slots * 7, 16] (d_top16_v)
    const __nv_bfloat16* __restrict__ h_proj_all, // [B_slots * 7, 256] (nullable -> unary-only)
    const __nv_bfloat16* __restrict__ pred_cb,    // [vocab, 256] UVA/device (nullable)
    const __nv_bfloat16* __restrict__ succ_cb,    // [vocab, 256] UVA/device (nullable)
    DFlashTreePlan* __restrict__ out_plans,       // [B_slots]
    int64_t* __restrict__ out_flat_tokens,        // optional [B_slots, out_stride] (nullable; can target d_tok_ids)
    int B_slots,
    int target_n = DF_TREE_MAX_N,                 // iso-budget N in [1..8] (typically 6..8)
    float tree_temp = 0.6f,                       // temperature for log-prob frontier scoring (<=0 -> 1.0f)
    int max_branch_root = 3,                      // max depth-1 branches considered from anchor (clamped 1..4)
    int max_branch_inner = 2,                     // max branches considered from depth >= 1 (clamped 1..3)
    int out_stride = DF_TREE_MAX_N,               // stride for out_flat_* when non-null
    int32_t* __restrict__ out_flat_toks = nullptr,     // optional [B_slots, out_stride] int32 token IDs
    int8_t* __restrict__ out_flat_parent = nullptr,    // optional [B_slots, out_stride] parent indices
    uint8_t* __restrict__ out_flat_depth = nullptr,    // optional [B_slots, out_stride] depths
    uint8_t* __restrict__ out_flat_anc_mask = nullptr, // optional [B_slots, out_stride] 8-bit ancestor masks
    int32_t* __restrict__ out_flat_rope_pos = nullptr, // optional [B_slots, out_stride] d_slot_base_pos[b] + depth[k]
    int32_t* __restrict__ out_flat_kv_pos = nullptr,   // optional [B_slots, out_stride] d_slot_base_pos[b] + k
    const int32_t* __restrict__ d_slot_base_pos = nullptr // optional [B_slots] base sequence position per slot
) {
    const int warps_per_block = blockDim.x >> 5;
    const int slot = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (slot >= B_slots) return;

    const int N = (target_n < 1) ? 1 : ((target_n > DF_TREE_MAX_N) ? DF_TREE_MAX_N : target_n);
    const int k_root  = (max_branch_root < 1) ? 1 : ((max_branch_root > 4) ? 4 : max_branch_root);
    const int k_inner = (max_branch_inner < 1) ? 1 : ((max_branch_inner > 3) ? 3 : max_branch_inner);
    const float inv_tree_temp = 1.0f / ((tree_temp > 1e-4f) ? tree_temp : 1.0f);

    const int64_t* cand_ids    = cand_ids_all + (size_t)slot * DF_TREE_MAX_DEPTH * DF_TREE_CAND_K;
    const float*   unary_logits = unary_logits_all + (size_t)slot * DF_TREE_MAX_DEPTH * DF_TREE_CAND_K;
    const __nv_bfloat16* h_proj = h_proj_all
        ? (h_proj_all + (size_t)slot * DF_TREE_MAX_DEPTH * DF_TREE_HPROJ_DIM)
        : nullptr;

    DFlashTreePlan plan;
    detail::FrontierItem frontier[32];
    int frontier_len = 0;

    int64_t root_tok = anchor_toks[slot];
    if (lane == 0) {
        plan.n_nodes = 1;
        plan.token_id[0]      = root_tok;
        plan.parent_idx[0]    = -1;
        plan.depth[0]         = 0u;
        plan.ancestor_mask[0] = 0x01u;
        plan.node_score[0]    = 0.0f;
        #pragma unroll
        for (int i = 1; i < DF_TREE_MAX_N; ++i) {
            plan.token_id[i]      = 0;
            plan.parent_idx[i]    = -1;
            plan.depth[i]         = 0u;
            plan.ancestor_mask[i] = 0u;
            plan.node_score[i]    = -1e30f;
        }
    }

    if (N > 1) {
        // Step 0: Expand root (anchor) into depth-1 candidates at s = 0
        float raw_sc[DF_TREE_CAND_K];
        detail::df_tree_score_step_warp(root_tok, 0, cand_ids, unary_logits, h_proj, pred_cb, succ_cb, lane, raw_sc);
        if (lane == 0) {
            detail::df_tree_push_children_lane0(
                0, 1u, 0.0f, cand_ids, raw_sc, inv_tree_temp, k_root, frontier, frontier_len);
        }

        // Best-first expansion until plan.n_nodes == N or frontier exhausted
        for (int iter = 1; iter < N; ++iter) {
            int expand_flag = 0;
            int expand_node = 0;
            int expand_depth = 0;
            int64_t expand_tok = 0;

            if (lane == 0) {
                int best_f = -1;
                float best_sc = -1e30f;
                for (int f = 0; f < frontier_len; ++f) {
                    if (!frontier[f].active) continue;
                    const float sc = frontier[f].cum_score;
                    if (best_f < 0 || sc > best_sc ||
                        (sc == best_sc && frontier[f].depth < frontier[best_f].depth)) {
                        best_sc = sc;
                        best_f = f;
                    }
                }
                if (best_f >= 0) {
                    frontier[best_f].active = 0u;
                    const int u = plan.n_nodes++;
                    const int8_t p = frontier[best_f].parent;
                    const uint8_t d = frontier[best_f].depth;
                    plan.token_id[u]      = frontier[best_f].tok;
                    plan.parent_idx[u]    = p;
                    plan.depth[u]         = d;
                    plan.ancestor_mask[u] = static_cast<uint8_t>(plan.ancestor_mask[p] | (1u << u));
                    plan.node_score[u]    = frontier[best_f].cum_score;

                    if (plan.n_nodes < N && d < DF_TREE_MAX_DEPTH) {
                        expand_flag  = 1;
                        expand_node  = u;
                        expand_depth = static_cast<int>(d);
                        expand_tok   = frontier[best_f].tok;
                    }
                }
            }

            // Broadcast expansion decision from lane 0 to entire warp
            expand_flag  = __shfl_sync(0xFFFFFFFFu, expand_flag, 0);
            expand_depth = __shfl_sync(0xFFFFFFFFu, expand_depth, 0);
            uint32_t tok_lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(expand_tok), 0);
            uint32_t tok_hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(static_cast<uint64_t>(expand_tok) >> 32), 0);
            expand_tok = static_cast<int64_t>((static_cast<uint64_t>(tok_hi) << 32) | static_cast<uint64_t>(tok_lo));

            if (expand_flag) {
                // Step s = expand_depth predicts children at depth = expand_depth + 1
                detail::df_tree_score_step_warp(
                    expand_tok, expand_depth, cand_ids, unary_logits, h_proj, pred_cb, succ_cb, lane, raw_sc);
                if (lane == 0) {
                    detail::df_tree_push_children_lane0(
                        expand_node,
                        static_cast<uint8_t>(expand_depth + 1),
                        plan.node_score[expand_node],
                        cand_ids + expand_depth * DF_TREE_CAND_K,
                        raw_sc,
                        inv_tree_temp,
                        k_inner,
                        frontier,
                        frontier_len);
                }
            }
        }
    }

    if (lane == 0) {
        // Guarantee plan.n_nodes == N even if frontier exhausted early (e.g., degenerate/NaN logits):
        // pad unused nodes safely as valid depth-1 children of root using in-vocab candidate tokens.
        while (plan.n_nodes < N) {
            const int u = plan.n_nodes++;
            int64_t pad_tok = root_tok;
            for (int c = 0; c < DF_TREE_CAND_K; ++c) {
                int64_t cand = cand_ids[c];
                bool used = false;
                for (int v = 1; v < u; ++v) {
                    if (plan.parent_idx[v] == 0 && plan.token_id[v] == cand) { used = true; break; }
                }
                if (!used) { pad_tok = cand; break; }
            }
            plan.token_id[u]      = pad_tok;
            plan.parent_idx[u]    = 0;
            plan.depth[u]         = 1u;
            plan.ancestor_mask[u] = static_cast<uint8_t>(plan.ancestor_mask[0] | (1u << u));
            plan.node_score[u]    = -1e30f;
        }

        if (out_plans != nullptr) {
            out_plans[slot] = plan;
        }
        const int lim = (plan.n_nodes < out_stride) ? plan.n_nodes : out_stride;
        const size_t flat_off = (size_t)slot * out_stride;
        if (out_flat_tokens != nullptr) {
            int64_t* dst = out_flat_tokens + flat_off;
            for (int i = 0; i < lim; ++i) dst[i] = plan.token_id[i];
        }
        if (out_flat_toks != nullptr) {
            int32_t* dst = out_flat_toks + flat_off;
            for (int i = 0; i < lim; ++i) dst[i] = static_cast<int32_t>(plan.token_id[i]);
        }
        if (out_flat_parent != nullptr) {
            int8_t* dst = out_flat_parent + flat_off;
            for (int i = 0; i < lim; ++i) dst[i] = plan.parent_idx[i];
        }
        if (out_flat_depth != nullptr) {
            uint8_t* dst = out_flat_depth + flat_off;
            for (int i = 0; i < lim; ++i) dst[i] = plan.depth[i];
        }
        if (out_flat_anc_mask != nullptr) {
            uint8_t* dst = out_flat_anc_mask + flat_off;
            for (int i = 0; i < lim; ++i) dst[i] = plan.ancestor_mask[i];
        }
        if (d_slot_base_pos != nullptr) {
            const int32_t base_pos = d_slot_base_pos[slot];
            if (out_flat_rope_pos != nullptr) {
                int32_t* dst = out_flat_rope_pos + flat_off;
                for (int i = 0; i < lim; ++i) dst[i] = base_pos + static_cast<int32_t>(plan.depth[i]);
            }
            if (out_flat_kv_pos != nullptr) {
                int32_t* dst = out_flat_kv_pos + flat_off;
                for (int i = 0; i < lim; ++i) dst[i] = base_pos + i;
            }
        }
    }
}

// ============================================================================
// 2. Batched Lossless Speculative Tree Verification Kernel (T = 0 and T > 0)
// ============================================================================
// Launch: 1 warp per slot, e.g. <<<B_slots, 32>>> or <<<(B_slots + W - 1) / W, W * 32>>>
// Exact target-distribution-preserving verification over DFlashTreePlan:
//   - T <= 0 (greedy): accepts child matching target argmax; emits argmax at first divergence/leaf.
//   - T > 0  (lossless): builds exact filtered target distribution p(x | cur) using (temp, top_k,
//     min_p, top_p). For deterministic tree children C(cur) = {t_1..t_m} (distinct tokens),
//     accepts child t_j with exact probability p(t_j), and on rejection (prob 1 - sum_j p(t_j))
//     samples the correction token from the exact residual p(x) * 1[x not in C(cur)] / (1 - sum_j p(t_j)).
//     Proof of losslessness: P(emit t_j) = p(t_j), and P(emit x not in C) = (1 - P_C) * p(x)/(1 - P_C) = p(x).
// Outputs per slot:
//   - out_accepted_nodes[slot, 0..n_acc-1]: tree node indices along accepted path (always starts with 0)
//   - out_accepted_tokens[slot, 0..n_acc-1]: emitted tokens (accepted_tokens[k] == plan.token_id[accepted_nodes[k+1]]
//     for k < n_acc-1, and accepted_tokens[n_acc-1] is the final bonus/correction token from accepted_nodes[n_acc-1])
//   - out_n_acc[slot]: number of emitted tokens in [1..plan.n_nodes]
//   - rng_states[slot]: updated in-place via SplitMix64 (only advanced when temp > 0)
__global__ void k_df_tree_verify_lossless_batch_iq(
    const DFlashTreePlan* __restrict__ plans,         // [B_slots]
    const float* __restrict__ target_topk_v,          // [B_slots, tree_stride, topk_k] (matches lm_top32_v)
    const int32_t* __restrict__ target_topk_i,        // [B_slots, tree_stride, topk_k] (matches lm_top32_i)
    const DFlashTreeVerifyParams* __restrict__ slot_params, // optional [B_slots] (nullable -> uses default_params)
    DFlashTreeVerifyParams default_params,
    uint64_t* __restrict__ rng_states,                // [B_slots] in/out SplitMix64 RNG state (nullable if T=0)
    int32_t* __restrict__ out_accepted_nodes,         // [B_slots, out_stride]
    int64_t* __restrict__ out_accepted_tokens,        // [B_slots, out_stride]
    int32_t* __restrict__ out_n_acc,                  // [B_slots]
    int B_slots,
    int tree_stride = DF_TREE_MAX_N,                  // node stride in target_topk_* / d_target_argmax (e.g. vt = 6..8)
    int topk_k = 32,                                  // candidate count per node (1..64, e.g. 32)
    int out_stride = DF_TREE_MAX_N,                   // stride in out_accepted_* (>= DF_TREE_MAX_N)
    const int32_t* __restrict__ d_target_argmax = nullptr, // optional [B_slots, tree_stride] T=0 argmax fast-path
    int32_t* __restrict__ out_next_anchor = nullptr        // optional [B_slots] final bonus/correction token
) {
    const int warps_per_block = blockDim.x >> 5;
    const int slot = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (slot >= B_slots) return;
    if (lane != 0) return;

    const DFlashTreePlan plan = plans[slot];
    const DFlashTreeVerifyParams sp = (slot_params != nullptr) ? slot_params[slot] : default_params;
    const int n_nodes = (plan.n_nodes < 1) ? 1 : ((plan.n_nodes > DF_TREE_MAX_N) ? DF_TREE_MAX_N : plan.n_nodes);
    const int k_in = (topk_k < 1) ? 1 : ((topk_k > DF_TREE_MAX_TOPK) ? DF_TREE_MAX_TOPK : topk_k);

    int32_t* dst_nodes = out_accepted_nodes + (size_t)slot * out_stride;
    int64_t* dst_toks  = out_accepted_tokens + (size_t)slot * out_stride;
    uint64_t rng = (rng_states != nullptr)
        ? rng_states[slot]
        : (0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(slot) * 0xBF58476D1CE4E5B9ULL));

    int cur = 0;
    int n_acc = 0;

    // Fast-path: T <= 0 with direct target argmax buffer (zero top-K LM-head required)
    if (sp.temp <= 0.0f && d_target_argmax != nullptr) {
        const int32_t* slot_argmax = d_target_argmax + (size_t)slot * tree_stride;
        for (int step = 0; step < n_nodes; ++step) {
            dst_nodes[step] = cur;
            const int64_t tok = static_cast<int64_t>(slot_argmax[cur]);
            dst_toks[step] = tok;
            n_acc = step + 1;

            int matched_child = -1;
            for (int j = cur + 1; j < n_nodes; ++j) {
                if (plan.parent_idx[j] == cur && plan.token_id[j] == tok) {
                    matched_child = j;
                    break;
                }
            }
            if (matched_child >= 0) {
                cur = matched_child;
                continue;
            }
            break;
        }
    } else {
    for (int step = 0; step < n_nodes; ++step) {
        dst_nodes[step] = cur;

        // Collect all children of cur in the topologically-ordered tree
        int child_nodes[DF_TREE_MAX_N];
        int64_t child_toks[DF_TREE_MAX_N];
        int n_children = 0;
        for (int j = cur + 1; j < n_nodes; ++j) {
            if (plan.parent_idx[j] == cur) {
                child_nodes[n_children] = j;
                child_toks[n_children]  = plan.token_id[j];
                ++n_children;
            }
        }

        const size_t base = ((size_t)slot * tree_stride + cur) * topk_k;
        const float* tv_src   = target_topk_v + base;
        const int32_t* ti_src = target_topk_i + base;

        // Copy & ensure descending order (O(K) fast-path when already sorted by GPU top-K)
        float   cv[DF_TREE_MAX_TOPK];
        int32_t ci[DF_TREE_MAX_TOPK];
        bool sorted = true;
        for (int i = 0; i < k_in; ++i) {
            cv[i] = tv_src[i];
            ci[i] = ti_src[i];
            if (i > 0 && (cv[i] > cv[i - 1] || (cv[i] == cv[i - 1] && ci[i] < ci[i - 1]))) {
                sorted = false;
            }
        }
        if (!sorted) {
            for (int i = 1; i < k_in; ++i) {
                float v = cv[i];
                int32_t id = ci[i];
                int j = i - 1;
                while (j >= 0 && (cv[j] < v || (cv[j] == v && ci[j] > id))) {
                    cv[j + 1] = cv[j];
                    ci[j + 1] = ci[j];
                    --j;
                }
                cv[j + 1] = v;
                ci[j + 1] = id;
            }
        }

        // Case 1: Greedy verification (T <= 0)
        if (sp.temp <= 0.0f) {
            const int64_t tok = static_cast<int64_t>(ci[0]);
            dst_toks[step] = tok;
            n_acc = step + 1;
            int matched_child = -1;
            for (int c = 0; c < n_children; ++c) {
                if (child_toks[c] == tok) {
                    matched_child = child_nodes[c];
                    break;
                }
            }
            if (matched_child >= 0) {
                cur = matched_child;
                continue;
            }
            break;
        }

        // Case 2: Lossless T > 0 target-distribution verification
        int n = k_in;
        if (sp.top_k > 0 && sp.top_k < n) n = sp.top_k;

        const double inv_t = 1.0 / static_cast<double>(sp.temp);
        const double max_v = static_cast<double>(cv[0]);
        double probs[DF_TREE_MAX_TOPK];
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            double p = exp((static_cast<double>(cv[i]) - max_v) * inv_t);
            probs[i] = p;
            sum += p;
        }
        if (sum <= 0.0) {
            probs[0] = 1.0;
            n = 1;
        } else {
            const double inv_s = 1.0 / sum;
            for (int i = 0; i < n; ++i) probs[i] *= inv_s;
        }

        // min_p truncation + renormalize (matches engine_iq_sampling.cuh)
        if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
            const double thresh = static_cast<double>(sp.min_p) * probs[0];
            int keep = 1;
            while (keep < n && probs[keep] >= thresh) ++keep;
            if (keep < n) {
                n = keep;
                double ns = 0.0;
                for (int i = 0; i < n; ++i) ns += probs[i];
                if (ns > 0.0) {
                    const double inv_ns = 1.0 / ns;
                    for (int i = 0; i < n; ++i) probs[i] *= inv_ns;
                }
            }
        }

        // top_p nucleus truncation + renormalize (matches engine_iq_sampling.cuh)
        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            double cum = 0.0;
            int cut = n;
            for (int i = 0; i < n; ++i) {
                cum += probs[i];
                if (cum >= static_cast<double>(sp.top_p)) {
                    cut = i + 1;
                    break;
                }
            }
            if (cut < 1) cut = 1;
            n = cut;
            double ns = 0.0;
            for (int i = 0; i < n; ++i) ns += probs[i];
            if (ns > 0.0) {
                const double inv_ns = 1.0 / ns;
                for (int i = 0; i < n; ++i) probs[i] *= inv_ns;
            }
        }

        // Aggregate exact target probability mass on the distinct tree children of cur
        double child_p[DF_TREE_MAX_N];
        double p_accept_total = 0.0;
        for (int c = 0; c < n_children; ++c) {
            double pc = 0.0;
            for (int i = 0; i < n; ++i) {
                if (static_cast<int64_t>(ci[i]) == child_toks[c]) {
                    pc = probs[i];
                    break;
                }
            }
            child_p[c] = pc;
            p_accept_total += pc;
        }

        const double u_acc = detail::df_tree_rand_u01(rng);
        if (n_children > 0 && p_accept_total > 0.0 &&
            (p_accept_total >= 1.0 - 1e-12 || u_acc < p_accept_total)) {
            // Accept one child with exact probability p(t_c)
            const double target_u = (p_accept_total >= 1.0 - 1e-12) ? (u_acc * p_accept_total) : u_acc;
            double acc = 0.0;
            int chosen_c = -1;
            for (int c = 0; c < n_children; ++c) {
                if (child_p[c] <= 0.0) continue;
                chosen_c = c;
                acc += child_p[c];
                if (target_u < acc) break;
            }
            if (chosen_c < 0) chosen_c = 0;
            dst_toks[step] = child_toks[chosen_c];
            n_acc = step + 1;
            cur = child_nodes[chosen_c];
            continue;
        }

        // Divergence or leaf: zero out rejected children and sample from exact residual distribution
        double rem_sum = 0.0;
        for (int i = 0; i < n; ++i) {
            bool is_child = false;
            const int64_t cid = static_cast<int64_t>(ci[i]);
            for (int c = 0; c < n_children; ++c) {
                if (child_toks[c] == cid) { is_child = true; break; }
            }
            if (is_child) probs[i] = 0.0;
            rem_sum += probs[i];
        }

        int64_t bonus_tok = static_cast<int64_t>(ci[0]);
        if (rem_sum > 1e-12) {
            const double u_res = detail::df_tree_rand_u01(rng) * rem_sum;
            double acc = 0.0;
            for (int i = 0; i < n; ++i) {
                if (probs[i] <= 0.0) continue;
                bonus_tok = static_cast<int64_t>(ci[i]);
                acc += probs[i];
                if (u_res < acc) break;
            }
        } else if (n_children > 0) {
            // Degenerate numerical guard: all mass was on children
            int best_c = 0;
            for (int c = 1; c < n_children; ++c) {
                if (child_p[c] > child_p[best_c]) best_c = c;
            }
            bonus_tok = child_toks[best_c];
        }

        dst_toks[step] = bonus_tok;
        n_acc = step + 1;
        break;
    }
    } // end else (top-K path)

    out_n_acc[slot] = n_acc;
    if (out_next_anchor != nullptr) {
        out_next_anchor[slot] = static_cast<int32_t>(dst_toks[n_acc - 1]);
    }
    if (rng_states != nullptr) {
        rng_states[slot] = rng;
    }
}

} // namespace q4iq
