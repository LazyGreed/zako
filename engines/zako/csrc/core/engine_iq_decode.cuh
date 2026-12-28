#pragma once
// No-spec and speculative (DFlash2/hybrid) generation loops and rollback verification.

#include "../include/verify_override.hpp"

inline std::vector<int64_t> Qwen4IQEngine::generate_nospec(
    const std::vector<int64_t>& prompt_ids, int max_new,
    const std::vector<int64_t>& stop_ids, double& pf_sec, double& dec_sec,
    bool stream_tokens,
    const SamplingParams& sp,
    const std::function<bool()>& check_cancel,
    const TokenCallback& emit_tokens
) {
    const bool use_sample = !sp.is_greedy();
    const bool use_gpu_top32 = can_use_gpu_top32(use_sample, w_lm_head.is_s8tc, sp);
    bool in_think = sp.detect_in_think_from_prompt(prompt_ids);
    int think_tokens_generated = 0;
    std::mt19937_64 rng(sp.seed ? sp.seed : std::random_device{}());
    std::unordered_map<int64_t, int> gen_counts;
    std::unordered_set<int64_t> recent_set;
    std::vector<float> h_full_logits;
    if (use_sample) {
        if (!use_gpu_top32) h_full_logits.resize(VOCAB_SIZE);
        if (sp.repetition_penalty != 1.0f) {
            size_t start = (prompt_ids.size() > 256) ? (prompt_ids.size() - 256) : 0;
            for (size_t i = start; i < prompt_ids.size(); ++i) recent_set.insert(prompt_ids[i]);
        }
    }
    double t0 = now_sec();
    int64_t tok = prefill(prompt_ids);
    if (use_gpu_top32) {
        run_lmhead_topk32_from_q8(1);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        tok = sample_from_topk(h_io->lm_top32_v, h_io->lm_top32_i, 32, gen_counts, recent_set, sp, rng, -1, in_think).first;
    } else if (use_sample) {
        compute_full_lm_logits(1, h_full_logits.data());
        tok = sample_from_full_logits(h_full_logits.data(), VOCAB_SIZE, gen_counts, recent_set, sp, rng, -1, in_think).first;
    }
    sp.apply_think_budget(in_think, think_tokens_generated, tok);
    if (use_dynamic_residency && vram_experts < total_experts) {
        adapt_hot_experts_ewma(12, 0.25f, 1.10f, 1);
    }
    pf_sec = now_sec() - t0;

    std::vector<int64_t> out;
    out.reserve(max_new);
    auto is_stop = [&](int64_t t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
    out.push_back(tok);
    if (use_sample) { gen_counts[tok]++; recent_set.insert(tok); }
    if (stream_tokens) { printf("T %lld\n", (long long)tok); fflush(stdout); }
    if (emit_tokens) emit_tokens(&out.back(), 1);
    if (is_stop(tok) || max_new <= 1) { dec_sec = 1e-9; return out; }

    int64_t host_ple_prev[2] = {
        (prompt_ids.size() >= 2) ? prompt_ids[prompt_ids.size() - 2] : PLE_EOS_ID,
        (!prompt_ids.empty())    ? prompt_ids.back()                 : PLE_EOS_ID
    };
    double td0 = now_sec();
    while ((int)out.size() < max_new && cur_pos + 1 < max_seq) {
        if (check_cancel && check_cancel()) break;
        int64_t cur_tok = tok;
        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, &cur_tok, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
        cudaGraphExec_t g = (cur_pos + 1 > 2051) ? graph_t1_sparse : graph_t1_dense;
        if (ple_on_demand && profile_layers == 0 && cur_kv_base == 0 && graph_t1_ple_l0 && graph_t1_ple_tail_dense) {
            h_ple_tok_tmp[0]  = cur_tok;
            h_ple_prev_tmp[0] = host_ple_prev[0];
            h_ple_prev_tmp[1] = host_ple_prev[1];
            CUDA_CHECK(cudaGraphLaunch(graph_t1_ple_l0, stream));
            cpu_ple_compute_host(1, false);
            cpu_ple_commit_h2d(1);
            cudaGraphExec_t gt = (use_gpu_top32 && graph_t1_ple_tail_topk32_dense)
                ? ((cur_pos >= 2051) ? graph_t1_ple_tail_topk32_sparse : graph_t1_ple_tail_topk32_dense)
                : ((cur_pos >= 2051) ? graph_t1_ple_tail_sparse        : graph_t1_ple_tail_dense);
            CUDA_CHECK(cudaGraphLaunch(gt, stream));
        } else if (use_gpu_top32 || ple_on_demand || (use_cpu_cold_moe && vram_experts < total_experts)) {
            forward_target_body(1, false, (cur_pos >= 2051), d_pos, 0, true, false, nullptr, nullptr, nullptr, 0, NUM_LAYERS, use_gpu_top32);
        } else {
            CUDA_CHECK(cudaGraphLaunch(g, stream));
        }
        if (use_gpu_top32) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            tok = sample_from_topk(h_io->lm_top32_v, h_io->lm_top32_i, 32, gen_counts, recent_set, sp, rng, -1, in_think).first;
        } else if (use_sample) {
            compute_full_lm_logits(1, h_full_logits.data());
            tok = sample_from_full_logits(h_full_logits.data(), VOCAB_SIZE, gen_counts, recent_set, sp, rng, -1, in_think).first;
        } else {
            CUDA_CHECK(cudaMemcpyAsync(&tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        sp.apply_think_budget(in_think, think_tokens_generated, tok);
        if (use_sample) {
            gen_counts[tok]++;
            recent_set.insert(tok);
        }
        host_ple_prev[0] = host_ple_prev[1];
        host_ple_prev[1] = cur_tok;
        cur_pos += 1;
        out.push_back(tok);
        if (stream_tokens) { printf("T %lld\n", (long long)tok); fflush(stdout); }
        if (emit_tokens) emit_tokens(&out.back(), 1);
        if (is_stop(tok)) break;
        // Wave 12: Zero mid-decode stalls (residency swaps run post-prefill & between turns only)
    }
    dec_sec = now_sec() - td0;
    return out;
}

// Commit exactly n_acc (1..128) verified tokens (read-only verify -> exact in-place GDN/PLE/QSA/DFlash2 commit!)
inline void Qwen4IQEngine::commit_verify_state_body(int n_acc, const int* pos_ptr, int base_pos_imm, const int32_t* d_acc_nodes, int tree_vt) {
    if (n_acc >= 32 && d_wy_W != nullptr && d_acc_nodes == nullptr) {
        int n_ch = (n_acc + 63) / 64, C_pad = n_ch * 64;
        for (int gi = 0; gi < 30; ++gi) {
            int l = gi + gi / 3;
            k_gdn_conv1d_silu_replay_iq<<<GDN_QKV_DIM / 128, 128, 0, stream>>>(
                d_gdn_preconv[gi], d_gdn_qkvz, layers[l].gdn_conv, d_gdn_conv_state[gi], n_acc);
            k_pf_gdn_wy_prep_iq<<<dim3(32, n_ch), 128, 0, stream>>>(
                d_gdn_qkvz, d_gdn_ba_save[gi], layers[l].gdn_neg_A, layers[l].gdn_dt_bias,
                d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast, n_acc, C_pad, n_ch);
            k_pf_gdn_wy_state_and_out_iq<<<dim3(32, 4), 256, 0, stream>>>(
                d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast,
                d_gdn_state[gi], d_gdn_state[gi], nullptr, n_acc, C_pad, n_ch);
        }
    } else if (use_fused_gdn_commit && d_gdn_commit_desc != nullptr) {
        // HybridSpec factor-only 2-launch GDN commit (60 -> 2 launches, 0 scratch roundtrip, bit-exact!)
        k_gdn_commit_all30_fused_iq<<<dim3(32, 16, 30), 128, 0, stream>>>(
            d_gdn_commit_desc, n_acc, cur_bound_lane, d_acc_nodes);
        k_gdn_conv_commit_all30_any_iq<<<dim3(GDN_QKV_DIM / 256, 30), 256, 0, stream>>>(
            d_gdn_conv_ptrs, d_gdn_preconv_ptrs, n_acc, cur_bound_lane, d_acc_nodes);
    } else {
        for (int gi = 0; gi < 30; ++gi) {
            int l = gi + gi / 3; // map 0..29 -> non-QSA layer index!
            k_gdn_conv1d_silu_replay_iq<<<GDN_QKV_DIM / 128, 128, 0, stream>>>(
                d_gdn_preconv[gi], d_gdn_qkvz, layers[l].gdn_conv, d_gdn_conv_state[gi], n_acc);
            k_gdn_recurrence_iq<<<dim3(32, 16), 128, 0, stream>>>(
                d_gdn_qkvz, d_gdn_ba_save[gi], layers[l].gdn_neg_A, layers[l].gdn_dt_bias,
                d_gdn_state[gi], d_gdn_state[gi], nullptr, nullptr, n_acc, nullptr, d_acc_nodes);
        }
    }
    k_ple_dilated_conv_add_iq<<<32, 256, 0, stream>>>(nullptr, nullptr, d_ple_gvn, w_ple_conv, d_ple_conv_state, n_acc, n_acc, nullptr, nullptr, d_acc_nodes);
    k_ple_prev_commit_iq<<<1, 32, 0, stream>>>(d_ple_prev, d_tok_ids, n_acc, d_acc_nodes);
    for (int qi = 0; qi < NUM_QSA_LAYERS; ++qi) {
        k_qsa_idx_tail_commit<<<1, 128, 0, stream>>>(d_idx_tail[qi], d_idx_raw_save[qi], 128, 0, pos_ptr, base_pos_imm, n_acc, d_acc_nodes);
    }
    if (d_acc_nodes != nullptr && tree_vt > 0 && n_acc > 1 && dflash_tree_bufs_ready) {
        const int* base_p_ptr = (pos_ptr != nullptr) ? pos_ptr : d_tree_slot_base_pos;
        const bool paged_on = (d_kv_page_table != nullptr && cur_paged_slot >= 0);
        const int* kv_pt_arg = paged_on ? (d_kv_page_table + (size_t)cur_paged_slot * kv_num_pages) : nullptr;
        k_qsa_kv_tree_compact_batch_iq<<<dim3(1, NUM_QSA_LAYERS), 128, 0, stream>>>(
            d_qsa_k_caches, d_qsa_v_caches, d_qsa_k_scales, d_qsa_v_scales,
            base_p_ptr, d_acc_nodes, d_tree_n_acc, tree_vt, kv_mode,
            kv_pt_arg, paged_on ? kv_num_pages : 0, /*d_batch_slots=*/nullptr,
            paged_on ? nullptr : d_tree_slot_kv_base,
            paged_on ? d_qsa_k_page_ptrs_all : nullptr,
            paged_on ? d_qsa_v_page_ptrs_all : nullptr,
            paged_on ? d_qsa_ks_page_ptrs_all : nullptr,
            paged_on ? d_qsa_vs_page_ptrs_all : nullptr,
            keep_l0_k);
    }
    if (has_dflash) dflash2_commit_ctx(n_acc, pos_ptr, base_pos_imm, 0, d_acc_nodes);
}

inline std::vector<int64_t> Qwen4IQEngine::generate_spec(
    const std::vector<int64_t>& prompt_ids, int max_new,
    const std::vector<int64_t>& stop_ids, bool use_prompt_lookup,
    double& pf_sec, double& dec_sec, double& avg_accept,
    bool stream_tokens, bool strict_hybrid_copy,
    const SamplingParams& sp,
    bool allow_dflash,
    const std::function<bool()>& check_cancel,
    const TokenCallback& emit_tokens
) {
    const bool use_sample = !sp.is_greedy();
    const bool use_gpu_top32 = can_use_gpu_top32(use_sample, w_lm_head.is_s8tc, sp);
    bool in_think = sp.detect_in_think_from_prompt(prompt_ids);
    int think_tokens_generated = 0;
    std::mt19937_64 rng(sp.seed ? sp.seed : std::random_device{}());
    std::unordered_map<int64_t, int> gen_counts;
    std::unordered_set<int64_t> recent_set;
    std::vector<float> h_full_logits;
    std::vector<int64_t> h_df_blk;
    if (use_sample) {
        if (!use_gpu_top32) h_full_logits.resize((size_t)max_verify_T * VOCAB_SIZE);
        h_df_blk.resize((size_t)max_verify_T);
        if (sp.repetition_penalty != 1.0f) {
            size_t start = (prompt_ids.size() > 256) ? (prompt_ids.size() - 256) : 0;
            for (size_t i = start; i < prompt_ids.size(); ++i) recent_set.insert(prompt_ids[i]);
        }
    }
    double t0 = now_sec();
    int64_t anchor = prefill(prompt_ids);
    if (use_gpu_top32) {
        run_lmhead_topk32_from_q8(1);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        anchor = sample_from_topk(h_io->lm_top32_v, h_io->lm_top32_i, 32, gen_counts, recent_set, sp, rng, -1, in_think).first;
    } else if (use_sample) {
        compute_full_lm_logits(1, h_full_logits.data());
        anchor = sample_from_full_logits(h_full_logits.data(), VOCAB_SIZE, gen_counts, recent_set, sp, rng, -1, in_think).first;
    }
    sp.apply_think_budget(in_think, think_tokens_generated, anchor);
    if (use_dynamic_residency && vram_experts < total_experts) {
        adapt_hot_experts_ewma(12, 0.25f, 1.10f, 1);
    }
    pf_sec = now_sec() - t0;

    std::vector<int64_t> hist = prompt_ids;
    std::vector<int64_t> out;
    out.reserve(max_new);
    auto is_stop = [&](int64_t t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
    out.push_back(anchor);
    hist.push_back(anchor);
    if (use_sample) { gen_counts[anchor]++; recent_set.insert(anchor); }
    if (stream_tokens) { printf("T %lld\n", (long long)anchor); fflush(stdout); }
    if (emit_tokens) emit_tokens(&out.back(), 1);
    if (is_stop(anchor) || max_new <= 1) { dec_sec = 1e-9; avg_accept = 1.0; return out; }

    // Wave 4.5: 4-gram Multi-Slot Context Match + AIMD Adaptive Window (8 -> 16 -> 32 -> 64)!
    // Zero regression on Prose/Code/JSON (starts at T=8, no 3-gram false triggers); 1,100-1,600+ tok/s on Code Edits!
    struct PosRing { int p[4] = {-1, -1, -1, -1}; int n = 0; };
    std::unordered_map<uint64_t, PosRing> ngram4_pos;
    auto hash4 = [](int64_t a, int64_t b, int64_t c, int64_t d) -> uint64_t {
        uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ULL;
        h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ULL;
        h ^= (uint64_t)c * 0x94D049BB133111EBULL;
        h ^= (uint64_t)d * 0x517CC1B727220A95ULL;
        return h;
    };
    auto insert4 = [&](int idx) {
        if (idx < 3) return;
        auto& ring = ngram4_pos[hash4(hist[idx-3], hist[idx-2], hist[idx-1], hist[idx])];
        ring.p[ring.n & 3] = idx;
        ring.n++;
    };
    const char* env_vn = getenv("BW_VERBATIM_NGRAM");
    const bool use_verbatim_ngram = (!use_prompt_lookup && !strict_hybrid_copy && (env_vn && atoi(env_vn) == 1));
    const bool track_ngram = (use_prompt_lookup || use_verbatim_ngram) && !strict_hybrid_copy;
    if (track_ngram) {
        for (int i = 3; i < (int)hist.size() - 1; ++i) insert4(i);
    }

    int64_t host_ple_prev[2] = {
        (prompt_ids.size() >= 2) ? prompt_ids[prompt_ids.size() - 2] : PLE_EOS_ID,
        (!prompt_ids.empty())    ? prompt_ids.back()                 : PLE_EOS_ID
    };
    double td0 = now_sec();
    int steps = 0, total_acc = 0;
    int pl_win = 8; // AIMD adaptive lookup window (8 -> 16 -> 32 -> 64 -> 128 on full accept!)
    int pl_full_streak = 0; // Wave 14B: require 2 consecutive full accepts on cold_adaptive before B=16
    int ngram_cooldown = 0;
    const bool cold_adaptive = ((use_cpu_cold_moe || use_lamq) && vram_experts < total_experts && use_adaptive_spec);
    static constexpr int T_GRID[3] = {4, 6, 8}; // Wave 101: 100% graph-covered adaptive verify grid!
    // Wave 72: Drop B=3 (sub-optimal due to fixed cold-MoE base latency), start at B=8!
    // E[A_T(p)] = (1 - p^T) / (1 - p), L(T) = lat_base + lat_slope * (T - 1)
    float p_ema = 0.76f;
    float lat_base = 88.0f;
    float lat_slope = 1.2f;
    int cur_df_T = cold_adaptive ? 8 : df_verify_T;
    // Explicit CLI/env verify-T wins over every adaptive path (hybridspec, cold, zero-draft).
    const std::optional<int> verify_T_override =
        zako::explicit_verify_T(df_verify_T_explicit, df_verify_T);
    bw_contract::ConfidenceVerifyPolicy conf_policy;
    conf_policy.init_for_profile(hw_profile, use_lamq);
    bw_contract::AdaptiveSpecCostModel cost_model;
    cost_model.init_for_profile(hw_profile, use_lamq, use_sample);
    int64_t* draft_blk  = h_io->draft_blk;
    int64_t* verify_ids = h_io->verify_ids;
    uint64_t rf_steps[129]{}, rf_acc[129]{}, rf_uniq[129]{}, rf_bytes[129]{}, rf_cassign[129]{}, rf_tassign[129]{};
    double   rf_ms[129]{};

    while ((int)out.size() < max_new && cur_pos + 8 < max_seq) {
        if (check_cancel && check_cancel()) break;
        double step_t0 = (cold_adaptive || profile_roofline || use_hybridspec_adaptive) ? now_sec() : 0.0;
        int used_B = 0;
        int T = 8;
        bool got_lookup = false;
        int lookup_ctx = 0;
        int lookup_avail = 0;
        bool lookup_periodic = false;
        if (strict_hybrid_copy && hist.size() >= 12) {
            const int64_t N = (int64_t)hist.size();
            const int64_t k0 = hist[N - 5], k1 = hist[N - 4], k2 = hist[N - 3],
                          k3 = hist[N - 2], k4 = hist[N - 1];
            const int64_t search_beg = std::max<int64_t>(0, N - 16384);
            const int64_t search_end = N - 6;
            int64_t match_pos = -1;
            for (int64_t j = search_end - 5; j >= search_beg; --j) {
                if (hist[j + 4] == k4 && hist[j + 3] == k3 && hist[j + 2] == k2 &&
                    hist[j + 1] == k1 && hist[j] == k0) {
                    match_pos = j + 5;
                    break;
                }
            }
            if (match_pos >= 0 && match_pos + 4 <= N) {
                const int64_t avail = N - match_pos;
                T = 8;
                draft_blk[0] = anchor;
                for (int k = 1; k < 8; ++k) {
                    draft_blk[k] = (k <= avail) ? hist[match_pos + k - 1]
                                                : hist[match_pos + avail - 1];
                }
                got_lookup = true;
            }
        } else if (track_ngram && hist.size() >= 6 && ngram_cooldown == 0) {
            size_t hs = hist.size();
            int mpos = -1, best_ctx = -1, best_avail = 0;
            auto it4 = ngram4_pos.find(hash4(hist[hs-4], hist[hs-3], hist[hs-2], hist[hs-1]));
            if (it4 != ngram4_pos.end()) {
                const auto& ring = it4->second;
                int cnt = std::min(4, ring.n);
                for (int r = 0; r < cnt; ++r) {
                    int cand = ring.p[(ring.n - 1 - r) & 3]; // most recent first
                    if (cand < 3 || cand >= (int)hs - 1) continue;
                    if (hist[cand-3] != hist[hs-4] || hist[cand-2] != hist[hs-3] ||
                        hist[cand-1] != hist[hs-2] || hist[cand]   != hist[hs-1]) continue;
                    int avail = (int)hs - 1 - cand;
                    if (avail < 1) continue;
                    int ctx = 4;
                    while (ctx < 16 && cand - ctx >= 0 && (int)hs - 1 - ctx >= 0 &&
                           hist[cand - ctx] == hist[hs - 1 - ctx]) ctx++;
                    if (avail < 4 && ctx < 4) continue;
                    if (ctx > best_ctx || (ctx == best_ctx && avail > best_avail && best_avail < pl_win)) {
                        best_ctx = ctx; best_avail = avail; mpos = cand;
                    }
                }
            }
            int avail = (mpos >= 0) ? ((int)hs - 1 - mpos) : 0;
            const bool is_periodic = (mpos >= 0 && avail >= 1 && avail <= best_ctx && avail <= 64 && (best_ctx >= 6 || (avail <= 4 && best_ctx >= 4)));
            const int cold_cap_T = (!use_lamq && use_cpu_cold_moe && vram_experts < total_experts) ? 16 : max_verify_T;
            const int eff_max_T  = std::min(max_verify_T, cold_cap_T);
            int rem_new = max_new - (int)out.size();
            if (use_verbatim_ngram) {
                // Wave 68 + LAMQ Wave 7: High-confidence verbatim/periodic block match -> T=128/64/32/16!
                if (use_lamq && eff_max_T >= 256 && (best_ctx >= 6 || is_periodic) && (avail >= 128 || is_periodic) && rem_new >= 128 && cur_pos + 256 < max_seq) {
                    T = 256;
                    draft_blk[0] = anchor;
                    for (int k = 1; k < T; ++k) {
                        draft_blk[k] = (k <= avail) ? hist[mpos + k] : draft_blk[k - avail];
                    }
                    got_lookup = true;
                } else if (use_lamq && (best_ctx >= 6 || is_periodic) && (avail >= 64 || is_periodic) && rem_new >= 64 && cur_pos + 128 < max_seq) {
                    T = std::min(128, eff_max_T);
                    draft_blk[0] = anchor;
                    for (int k = 1; k < T; ++k) {
                        draft_blk[k] = (k <= avail) ? hist[mpos + k] : draft_blk[k - avail];
                    }
                    got_lookup = true;
                } else if (use_lamq && (best_ctx >= 6 || is_periodic) && (avail >= 32 || is_periodic) && rem_new >= 32 && cur_pos + 64 < max_seq) {
                    T = std::min(64, eff_max_T);
                    draft_blk[0] = anchor;
                    for (int k = 1; k < T; ++k) {
                        draft_blk[k] = (k <= avail) ? hist[mpos + k] : draft_blk[k - avail];
                    }
                    got_lookup = true;
                } else if (use_lamq && best_ctx >= 6 && (avail >= 16 || is_periodic) && rem_new >= 16 && cur_pos + 32 < max_seq) {
                    T = std::min(32, eff_max_T);
                    draft_blk[0] = anchor;
                    for (int k = 1; k < T; ++k) {
                        draft_blk[k] = (k <= avail) ? hist[mpos + k] : draft_blk[k - avail];
                    }
                    got_lookup = true;
                } else if (best_ctx >= 6 && (avail >= 12 || is_periodic) && rem_new >= 12 && cur_pos + 16 < max_seq) {
                    T = std::min((cold_adaptive && !is_periodic) ? 8 : 16, eff_max_T);
                    draft_blk[0] = anchor;
                    for (int k = 1; k < T; ++k) {
                        draft_blk[k] = (k <= avail) ? hist[mpos + k] : draft_blk[k - avail];
                    }
                    got_lookup = true;
                }
            } else if ((!allow_dflash && (avail >= 4 || is_periodic)) || (allow_dflash && ((best_ctx >= 6 && avail >= 4) || is_periodic))) {
                // Wave 14B: On cold-MoE (6GB PCIe-x8), probe unproven matches at T=8 first (~105ms vs ~195ms for B=16)
                // and let AIMD (pl_win *= 2 on full 8/8 accept) or proven periodic matches escalate to T=16.
                if (!cold_adaptive) {
                    if ((best_ctx >= 8 || is_periodic) && (avail >= 128 || is_periodic)) pl_win = std::max(pl_win, std::min(256, eff_max_T));
                    else if ((best_ctx >= 8 || is_periodic) && (avail >= 64 || is_periodic)) pl_win = std::max(pl_win, std::min(128, eff_max_T));
                    else if ((best_ctx >= 8 || is_periodic) && (avail >= 32 || is_periodic)) pl_win = std::max(pl_win, std::min(64, eff_max_T));
                } else if (is_periodic && best_ctx >= 8) {
                    pl_win = std::max(pl_win, std::min(16, eff_max_T));
                }
                int cap_win = std::min(pl_win, eff_max_T);
                if      (cap_win >= 256 && (avail >= 128 || is_periodic) && rem_new >= 128 && cur_pos + 256 < max_seq) T = 256;
                else if (cap_win >= 128 && (avail >= 64 || is_periodic) && rem_new >= 64 && cur_pos + 128 < max_seq) T = 128;
                else if (cap_win >= 64  && (avail >= 32 || is_periodic) && rem_new >= 32 && cur_pos + 64  < max_seq) T = 64;
                else if (cap_win >= 32  && (avail >= 16 || is_periodic) && rem_new >= 16 && cur_pos + 32  < max_seq) T = 32;
                else if (cap_win >= 16  && (avail >= 12 || is_periodic) && rem_new >= 12 && cur_pos + 16  < max_seq) T = 16;
                else if (!cold_adaptive && avail < 7 && !is_periodic && graph_tv_ple_l0[0]) T = 4;
                else T = 8;
                draft_blk[0] = anchor;
                for (int k = 1; k < T; ++k) {
                    draft_blk[k] = (k <= avail) ? hist[mpos + k] : draft_blk[k - avail];
                }
                got_lookup = true;
                lookup_ctx = best_ctx;
                lookup_avail = avail;
                lookup_periodic = is_periodic;
            }
        }

        const int rem_step = max_new - (int)out.size();
        const bool structured_out = (!out.empty() &&
            (out[0] == 90 || out[0] == 58 || out[0] == 4754 || out[0] == 4913 || out[0] == 517 || out[0] == 73594));
        if (got_lookup && cold_adaptive && !strict_hybrid_copy) {
            int chk_ctx = (lookup_ctx > 0) ? lookup_ctx : 4;
            int chk_avail = (lookup_avail > 0) ? lookup_avail : T;
            if (!cost_model.allow_lookup(rem_step, (int)out.size(), chk_ctx, chk_avail, lookup_periodic, structured_out)) {
                got_lookup = false;
            }
        }
        bw_contract::SpecDecision step_dec = cost_model.select_step(
            rem_step, (has_dflash && allow_dflash), cold_adaptive, got_lookup, T,
            (lookup_avail > 0 ? lookup_avail : T));
        bool force_ar_step = false;
        if (cold_adaptive) {
            if (step_dec.action == bw_contract::SpecAction::NOSPEC_AR) {
                got_lookup = false;
                force_ar_step = true;
            } else if (step_dec.action == bw_contract::SpecAction::DFLASH2) {
                got_lookup = false;
                cur_df_T = step_dec.verify_width;
            }
        }
        bool sparse = (cur_pos + T > 2051);
        int n_acc = 1;
        int used_vt = 0;
        bool already_committed = false;
        if (got_lookup) {
            used_B = T;
            h_io->in.pos = cur_pos;
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &h_io->in.pos, sizeof(int), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, draft_blk, (size_t)T * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            int tv_idx = (T == 4) ? 0 : ((T == 6) ? 1 : ((T == 8) ? 2 : ((T == 16) ? 3 : ((T == 32) ? 4 : -1))));
            if (ple_on_demand && profile_layers == 0 && cur_kv_base == 0 && tv_idx >= 0 &&
                graph_tv_ple_l0[tv_idx] && graph_tv_ple_tail_dense[tv_idx]) {
                for (int k = 0; k < T; ++k) h_ple_tok_tmp[k] = draft_blk[k];
                h_ple_prev_tmp[0] = host_ple_prev[0];
                h_ple_prev_tmp[1] = host_ple_prev[1];
                CUDA_CHECK(cudaGraphLaunch(graph_tv_ple_l0[tv_idx], stream));
                cpu_ple_compute_host(T, false);
                cpu_ple_commit_h2d(T);
                cudaGraphExec_t gt = (use_gpu_top32 && graph_tv_ple_tail_topk32_dense[tv_idx])
                    ? (sparse ? graph_tv_ple_tail_topk32_sparse[tv_idx] : graph_tv_ple_tail_topk32_dense[tv_idx])
                    : (sparse ? graph_tv_ple_tail_sparse[tv_idx]        : graph_tv_ple_tail_dense[tv_idx]);
                CUDA_CHECK(cudaGraphLaunch(gt, stream));
            } else if (use_gpu_top32 || ple_on_demand || (use_cpu_cold_moe && vram_experts < total_experts)) {
                forward_target_body(T, true, sparse, d_pos, 0, true, false, nullptr, nullptr, nullptr, 0, NUM_LAYERS, use_gpu_top32);
            } else {
                cudaGraphExec_t g = nullptr;
                if      (T > 128)  g = nullptr;
                else if (T == 128) g = sparse ? graph_t128_sparse : graph_t128_dense;
                else if (T == 64)  g = sparse ? graph_t64_sparse  : graph_t64_dense;
                else if (T == 32)  g = sparse ? graph_t32_sparse  : graph_t32_dense;
                else if (T == 16)  g = sparse ? graph_t16_sparse  : graph_t16_dense;
                else               g = sparse ? graph_t8_sparse   : graph_t8_dense;
                if (g) {
                    CUDA_CHECK(cudaGraphLaunch(g, stream));
                } else {
                    forward_target_body(T, true, sparse, d_pos, 0, true, false, nullptr, nullptr, nullptr, 0, NUM_LAYERS, false);
                }
            }
            if (use_gpu_top32) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                n_acc = 0;
                bool step_in_think = in_think;
                for (int k = 0; k < T; ++k) {
                    int64_t next_draft = (k + 1 < T) ? draft_blk[k + 1] : -1;
                    auto [tok, accepted] = sample_from_topk(
                        h_io->lm_top32_v + (size_t)k * 32, h_io->lm_top32_i + (size_t)k * 32, 32,
                        gen_counts, recent_set, sp, rng, next_draft, step_in_think);
                    verify_ids[k] = tok;
                    gen_counts[tok]++;
                    recent_set.insert(tok);
                    sp.update_think_state(step_in_think, tok);
                    n_acc = k + 1;
                    if (!accepted) break;
                }
            } else if (use_sample) {
                compute_full_lm_logits(T, h_full_logits.data());
                n_acc = 0;
                bool step_in_think = in_think;
                for (int k = 0; k < T; ++k) {
                    int64_t next_draft = (k + 1 < T) ? draft_blk[k + 1] : -1;
                    auto [tok, accepted] = sample_from_full_logits(
                        h_full_logits.data() + (size_t)k * VOCAB_SIZE,
                        VOCAB_SIZE, gen_counts, recent_set, sp, rng, next_draft, step_in_think);
                    verify_ids[k] = tok;
                    gen_counts[tok]++;
                    recent_set.insert(tok);
                    sp.update_think_state(step_in_think, tok);
                    n_acc = k + 1;
                    if (!accepted) break;
                }
            } else {
                CUDA_CHECK(cudaMemcpyAsync(verify_ids, d_out_ids, (size_t)T * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                for (int k = 0; k < T - 1; ++k) {
                    if (verify_ids[k] == draft_blk[k + 1]) n_acc++;
                    else break;
                }
            }
        } else if (has_dflash && allow_dflash && !force_ar_step &&
                   !(use_hybridspec_adaptive && !cold_adaptive &&
                     zako::adaptive_zero_draft(verify_T_override, adaptive_spec_ctrl.recommended_draft_k(1)))) {
            T = 8;
            h_io->in.pos = cur_pos;
            h_io->in.df_ctx_len = df_ctx_len;
            h_io->in.anchor = anchor;
            CUDA_CHECK(cudaMemcpyAsync(d_step_in, &h_io->in, sizeof(StepIn), cudaMemcpyHostToDevice, stream));
            int vt = cold_adaptive
                ? (verify_T_override ? *verify_T_override : cur_df_T)
                : (use_hybridspec_adaptive
                    ? zako::adaptive_verify_T(verify_T_override, adaptive_spec_ctrl.recommended_verify_T(1), max_verify_T)
                    : (use_lamq && !verify_T_override ? 8 : df_verify_T));
            const float draft_temp = sp.effective_temperature(in_think);
            const bool df_stochastic = use_sample && (draft_temp > 0.0f);
            if (use_sample || ple_on_demand || (use_cpu_cold_moe && vram_experts < total_experts) || (vt != df_verify_graph_T)) {
                if (embed_on_demand) cpu_df_embed_anchor_to_device(anchor);
                CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream));
                if (df_stochastic) {
                    uint64_t step_seed = rng();
                    k_df_selector_sample_iq<<<1, 512, 0, stream>>>(
                        d_df_anchor, d_df_top16_i, d_df_top16_v, d_df_hproj,
                        d_df_pred_cb, d_df_succ_cb,
                        draft_temp, sp.top_k, sp.top_p, sp.min_p, step_seed,
                        d_df_block, d_df_probs, d_df_q_ids, d_df_q_probs);
                }
                if (ple_on_demand) {
                    int max_copy_vt = (cold_adaptive && use_conf_spec) ? 8 : vt;
                    CUDA_CHECK(cudaMemcpyAsync(draft_blk, d_df_block, (size_t)max_copy_vt * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    if (cold_adaptive && use_conf_spec && !verify_T_override) {
                        vt = conf_policy.select_verify_width(h_io->df_probs);
                    }
                } else if (cold_adaptive && use_conf_spec && !verify_T_override) {
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    vt = conf_policy.select_verify_width(h_io->df_probs);
                }
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, vt * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
                int tv_idx = (vt == 4) ? 0 : ((vt == 6) ? 1 : ((vt == 8) ? 2 : ((vt == 16) ? 3 : ((vt == 32) ? 4 : -1))));
                if (ple_on_demand && profile_layers == 0 && cur_kv_base == 0 &&
                    !(use_cpu_cold_moe && vram_experts < total_experts && !hw_profile.unified_memory) &&
                    tv_idx >= 0 && graph_tv_ple_l0[tv_idx] && graph_tv_ple_tail_dense[tv_idx]) {
                    for (int k = 0; k < vt; ++k) h_ple_tok_tmp[k] = draft_blk[k];
                    h_ple_prev_tmp[0] = host_ple_prev[0];
                    h_ple_prev_tmp[1] = host_ple_prev[1];
                    CUDA_CHECK(cudaGraphLaunch(graph_tv_ple_l0[tv_idx], stream));
                    cpu_ple_compute_host(vt, false);
                    cpu_ple_commit_h2d(vt);
                    cudaGraphExec_t gt = (use_gpu_top32 && graph_tv_ple_tail_topk32_dense[tv_idx])
                        ? (sparse ? graph_tv_ple_tail_topk32_sparse[tv_idx] : graph_tv_ple_tail_topk32_dense[tv_idx])
                        : (sparse ? graph_tv_ple_tail_sparse[tv_idx]        : graph_tv_ple_tail_dense[tv_idx]);
                    CUDA_CHECK(cudaGraphLaunch(gt, stream));
                } else {
                    forward_target_body(vt, true, sparse, d_pos, 0, true, false, nullptr, nullptr, nullptr, 0, NUM_LAYERS, use_gpu_top32);
                }
                if (!use_sample) {
                    k_df_pack_step_res<<<1, 32, 0, stream>>>(d_out_ids, d_df_block, d_step_out, vt);
                }
            } else {
                CUDA_CHECK(cudaGraphLaunch(sparse ? graph_df_verify_sparse : graph_df_verify_dense, stream));
            }
            if (use_gpu_top32) {
                CUDA_CHECK(cudaMemcpyAsync(h_df_blk.data(), d_df_block, (size_t)vt * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                used_B = vt;
                used_vt = vt;
                n_acc = 0;
                bool step_in_think = in_think;
                for (int k = 0; k < vt; ++k) {
                    int64_t next_draft = (k + 1 < vt) ? h_df_blk[k + 1] : -1;
                    const bool has_q = df_stochastic && (next_draft >= 0) && (k < 7);
                    auto [tok, accepted] = sample_from_topk(
                        h_io->lm_top32_v + (size_t)k * 32, h_io->lm_top32_i + (size_t)k * 32, 32,
                        gen_counts, recent_set, sp, rng, next_draft, step_in_think,
                        has_q ? (h_io->df_q_ids + k * 16) : nullptr,
                        has_q ? (h_io->df_q_probs + k * 16) : nullptr,
                        has_q ? 16 : 0);
                    verify_ids[k] = tok;
                    gen_counts[tok]++;
                    recent_set.insert(tok);
                    sp.update_think_state(step_in_think, tok);
                    n_acc = k + 1;
                    if (!accepted) break;
                }
            } else if (use_sample) {
                CUDA_CHECK(cudaMemcpyAsync(h_df_blk.data(), d_df_block,  (size_t)vt * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                compute_full_lm_logits(vt, h_full_logits.data());
                used_B = vt;
                used_vt = vt;
                n_acc = 0;
                bool step_in_think = in_think;
                for (int k = 0; k < vt; ++k) {
                    int64_t next_draft = (k + 1 < vt) ? h_df_blk[k + 1] : -1;
                    const bool has_q = df_stochastic && (next_draft >= 0) && (k < 7);
                    auto [tok, accepted] = sample_from_full_logits(
                        h_full_logits.data() + (size_t)k * VOCAB_SIZE,
                        VOCAB_SIZE, gen_counts, recent_set, sp, rng, next_draft, step_in_think,
                        has_q ? (h_io->df_q_ids + k * 16) : nullptr,
                        has_q ? (h_io->df_q_probs + k * 16) : nullptr,
                        has_q ? 16 : 0);
                    verify_ids[k] = tok;
                    gen_counts[tok]++;
                    recent_set.insert(tok);
                    sp.update_think_state(step_in_think, tok);
                    n_acc = k + 1;
                    if (!accepted) break;
                }
            } else {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                used_B = vt;
                used_vt = vt;
                n_acc = h_io->out.n_acc;
                for (int k = 0; k < n_acc; ++k) verify_ids[k] = h_io->out.verify_ids[k];
            }
        } else {
            T = 1;
            used_B = 1;
            used_vt = 1;
            draft_blk[0] = anchor;
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, draft_blk, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
            if (ple_on_demand && profile_layers == 0 && cur_kv_base == 0 && graph_t1_ple_l0 && graph_t1_ple_tail_dense) {
                h_ple_tok_tmp[0]  = anchor;
                h_ple_prev_tmp[0] = host_ple_prev[0];
                h_ple_prev_tmp[1] = host_ple_prev[1];
                CUDA_CHECK(cudaGraphLaunch(graph_t1_ple_l0, stream));
                cpu_ple_compute_host(1, false);
                cpu_ple_commit_h2d(1);
                cudaGraphExec_t gt = (use_gpu_top32 && graph_t1_ple_tail_topk32_dense)
                    ? ((cur_pos >= 2051) ? graph_t1_ple_tail_topk32_sparse : graph_t1_ple_tail_topk32_dense)
                    : ((cur_pos >= 2051) ? graph_t1_ple_tail_sparse        : graph_t1_ple_tail_dense);
                CUDA_CHECK(cudaGraphLaunch(gt, stream));
                already_committed = true;
            } else {
                forward_target_body(1, true, sparse, d_pos, 0, true, false, nullptr, nullptr, nullptr, 0, NUM_LAYERS, use_gpu_top32);
            }
            if (use_gpu_top32) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                auto [tok, _acc] = sample_from_topk(
                    h_io->lm_top32_v, h_io->lm_top32_i, 32, gen_counts, recent_set, sp, rng, -1, in_think);
                verify_ids[0] = tok;
                gen_counts[tok]++;
                recent_set.insert(tok);
            } else if (use_sample) {
                compute_full_lm_logits(1, h_full_logits.data());
                auto [tok, _acc] = sample_from_full_logits(
                    h_full_logits.data(), VOCAB_SIZE, gen_counts, recent_set, sp, rng, -1, in_think);
                verify_ids[0] = tok;
                gen_counts[tok]++;
                recent_set.insert(tok);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(verify_ids, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            n_acc = 1;
        }
        if (got_lookup) {
            if (use_verbatim_ngram) {
                if (n_acc < 8) ngram_cooldown = 4;
            } else {
                if (n_acc == T) {
                    pl_full_streak++;
                    if (!cold_adaptive || pl_full_streak >= 2) {
                        pl_win = std::min(max_verify_T, pl_win * 2);
                    }
                } else {
                    pl_full_streak = 0;
                    if (n_acc * 2 < T) pl_win = std::max(8, pl_win / 2);
                }
            }
        } else {
            pl_win = 8;
            pl_full_streak = 0;
            if (ngram_cooldown > 0) ngram_cooldown--;
        }
        // P0: Never over-commit GPU state (GDN/PLE/KV/cur_pos) past max_new, stop_ids, or thinking_token_budget
        int rem_after = max_new - (int)out.size();
        int eff_acc = std::min(n_acc, std::max(1, rem_after));
        for (int k = 0; k < eff_acc; ++k) {
            if (sp.apply_think_budget(in_think, think_tokens_generated, verify_ids[k])) {
                eff_acc = k + 1;
                break;
            }
            if (is_stop(verify_ids[k])) { eff_acc = k + 1; break; }
        }
        n_acc = eff_acc;
        spec_guard.reset(cur_pos);
        spec_guard.begin_verify(cur_pos, used_B);
        if (!already_committed) {
            if (n_acc <= 8) {
                CUDA_CHECK(cudaGraphLaunch(graph_commit[n_acc - 1], stream));
            } else {
                commit_verify_state_body(n_acc, d_pos, 0);
            }
        }
        if (n_acc >= 2) {
            host_ple_prev[0] = draft_blk[n_acc - 2];
            host_ple_prev[1] = draft_blk[n_acc - 1];
        } else {
            host_ple_prev[0] = host_ple_prev[1];
            host_ple_prev[1] = draft_blk[0];
        }
        spec_guard.commit_verify(n_acc);
        cur_pos = spec_guard.committed_pos;
        if (has_dflash) df_ctx_len = cur_pos;
        steps++;
        total_acc += n_acc;
        if (profile_roofline && used_B >= 1 && used_B <= 128) {
            double sms = (now_sec() - step_t0) * 1e3;
            rf_steps[used_B]++;
            rf_ms[used_B]      += sms;
            rf_acc[used_B]     += (uint64_t)n_acc;
            rf_uniq[used_B]    += step_uniq_cold;
            rf_bytes[used_B]   += step_cold_bytes;
            rf_cassign[used_B] += step_cold_assign;
            rf_tassign[used_B] += step_tot_assign;
        }
        // Wave 12: Zero mid-decode residency stalls (EWMA swaps run post-prefill & between turns only)
        if (use_hybridspec_adaptive && !cold_adaptive && !got_lookup) {
            double obs_ms = (step_t0 > 0.0) ? ((now_sec() - step_t0) * 1e3) : 0.0;
            if (used_vt > 1) {
                adaptive_spec_ctrl.observe(1, used_vt - 1, n_acc, obs_ms);
            } else {
                adaptive_spec_ctrl.observe_ar(1, obs_ms);
            }
            int next_k = adaptive_spec_ctrl.recommended_draft_k(1);
            if (next_k > 0) {
                df_verify_T = zako::adaptive_verify_T(verify_T_override, next_k + 1, max_verify_T);
            }
        }
        if (cold_adaptive && step_t0 > 0.0) {
            float obs_ms = (float)((now_sec() - step_t0) * 1e3);
            if (got_lookup) {
                cost_model.observe_lookup(used_B, n_acc, obs_ms);
            } else if (used_B == 1) {
                cost_model.observe_ar(obs_ms);
            } else if (used_vt > 1) {
                float miss_r = (step_tot_assign > 0)
                    ? ((float)step_cold_assign / (float)step_tot_assign)
                    : -1.0f;
                cost_model.observe_dflash(used_vt, n_acc, obs_ms, miss_r);
            }
        }
        if (cold_adaptive && !got_lookup && used_vt > 1) {
            float step_ms = (float)((now_sec() - step_t0) * 1e3);
            if (use_conf_spec) {
                conf_policy.observe_step(used_vt, n_acc, step_ms, h_io->df_probs);
            }
            if (step_ms < 5.0f) step_ms = 5.0f;
            if (step_ms > 200.0f) step_ms = 200.0f;
            int tested = std::min(n_acc, used_vt - 1);
            if (tested > 0) {
                float obs_p = (float)(n_acc - 1) / (float)tested;
                float alpha_p = (n_acc == used_vt) ? 0.30f : 0.22f;
                p_ema = (1.0f - alpha_p) * p_ema + alpha_p * obs_p;
                if (p_ema < 0.10f) p_ema = 0.10f;
                if (p_ema > 0.985f) p_ema = 0.985f;
            }
            float x = (float)(used_vt - 1);
            float pred_ms = lat_base + lat_slope * x;
            float err_ms = step_ms - pred_ms;
            lat_base  += 0.14f * err_ms;
            lat_slope += 0.035f * err_ms * (x - 4.0f) / 4.0f;
            if (lat_base < 20.0f) lat_base = 20.0f;
            if (lat_base > 140.0f) lat_base = 140.0f;
            if (lat_slope < 0.5f) lat_slope = 0.5f;
            if (lat_slope > 8.0f) lat_slope = 8.0f;
            if (n_acc == used_vt) {
                cur_df_T = 8;
            } else {
                int best_T = 6;
                float best_tps = -1.0f;
                for (int i = 0; i < 3; ++i) {
                    int cand_T = T_GRID[i];
                    if (cand_T > 8) continue;
                    float ea = (1.0f - powf(p_ema, (float)cand_T)) / (1.0f - p_ema);
                    float el = lat_base + lat_slope * (float)(cand_T - 1);
                    float tps = ea / std::max(5.0f, el);
                    if (tps > best_tps) { best_tps = tps; best_T = cand_T; }
                }
                cur_df_T = best_T;
            }
        }

        bool stopped = false;
        size_t prev_sz = out.size();
        for (int k = 0; k < n_acc && (int)out.size() < max_new; ++k) {
            int64_t tok = verify_ids[k];
            out.push_back(tok);
            hist.push_back(tok);
            if (track_ngram && hist.size() >= 5) insert4((int)hist.size() - 2);
            if (is_stop(tok)) { stopped = true; break; }
        }
        if (stream_tokens && out.size() > prev_sz) {
            printf("T ");
            for (size_t k = prev_sz; k < out.size(); ++k)
                printf("%s%lld", (k > prev_sz) ? "," : "", (long long)out[k]);
            printf("\n");
            fflush(stdout);
        }
        if (emit_tokens && out.size() > prev_sz) emit_tokens(out.data() + prev_sz, out.size() - prev_sz);
        if (stopped) break;
        anchor = verify_ids[n_acc - 1];
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    dec_sec = now_sec() - td0;
    avg_accept = (steps > 0) ? ((double)total_acc / steps) : 1.0;
    if (profile_roofline) {
        uint64_t tot_bytes = 0, tot_acc_rf = 0, tot_uniq = 0, tot_st = 0;
        for (int b = 1; b <= 128; ++b) {
            if (!rf_steps[b]) continue;
            tot_bytes += rf_bytes[b]; tot_acc_rf += rf_acc[b]; tot_uniq += rf_uniq[b]; tot_st += rf_steps[b];
            double ms_s = rf_ms[b] / rf_steps[b];
            double acc_s = (double)rf_acc[b] / rf_steps[b];
            double mb_s = (double)rf_bytes[b] / rf_steps[b] / (1024.0 * 1024.0);
            double mb_tok = (double)rf_bytes[b] / std::max<double>(1.0, (double)rf_acc[b]) / (1024.0 * 1024.0);
            double cas_pct = 100.0 * (double)rf_cassign[b] / std::max<double>(1.0, (double)rf_tassign[b]);
            fprintf(stderr, "[ROOFLINE B=%d steps=%llu] ms/step=%.2f acc=%.2f TPS=%.1f | uniq_exp=%.1f cold_assign=%.1f%% cold_MB/step=%.1f cold_MB/tok=%.1f\n",
                    b, (unsigned long long)rf_steps[b], ms_s, acc_s, 1000.0 * acc_s / std::max(0.1, ms_s),
                    (double)rf_uniq[b] / rf_steps[b], cas_pct, mb_s, mb_tok);
        }
        if (tot_st > 0) {
            fprintf(stderr, "[ROOFLINE TOTAL steps=%llu] cold_MB/step=%.1f cold_MB/tok=%.1f uniq_exp/step=%.1f\n",
                    (unsigned long long)tot_st, (double)tot_bytes / tot_st / (1024.0*1024.0),
                    (double)tot_bytes / std::max<double>(1.0, (double)tot_acc_rf) / (1024.0*1024.0),
                    (double)tot_uniq / tot_st);
        }
        fflush(stderr);
    }
    return out;
}

inline bool Qwen4IQEngine::verify_state_rollback_integrity(const std::vector<int64_t>& prompt_ids, int gen_tokens) {
    struct StateSnap {
        int pos = 0;
        std::vector<int64_t> ple_prev;
        std::vector<uint16_t> ple_conv;
        std::vector<float> gdn_state;
        std::vector<float> gdn_conv;
        std::vector<uint16_t> idx_tail;
        std::vector<uint8_t> k_cache;
        std::vector<uint8_t> v_cache;
        std::vector<uint16_t> k_scales;
        std::vector<uint16_t> v_scales;
    };
    auto capture = [&]() {
        StateSnap s;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        s.pos = cur_pos;
        s.ple_prev.resize(2);
        CUDA_CHECK(cudaMemcpy(s.ple_prev.data(), d_ple_prev, 2 * sizeof(int64_t), cudaMemcpyDeviceToHost));
        s.ple_conv.resize(9 * HC_DIM);
        CUDA_CHECK(cudaMemcpy(s.ple_conv.data(), d_ple_conv_state, 9 * HC_DIM * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        constexpr size_t gdn_elems = 32ULL * 128ULL * 128ULL;
        constexpr size_t conv_elems = 3ULL * GDN_QKV_DIM;
        s.gdn_state.resize(30 * gdn_elems);
        s.gdn_conv.resize(30 * conv_elems);
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemcpy(s.gdn_state.data() + (size_t)i * gdn_elems, d_gdn_state[i], gdn_elems * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(s.gdn_conv.data() + (size_t)i * conv_elems, d_gdn_conv_state[i], conv_elems * sizeof(float), cudaMemcpyDeviceToHost));
        }
        s.idx_tail.resize(NUM_QSA_LAYERS * 3 * 128);
        size_t kv_row_bytes = (kv_mode == 0) ? (2 * 256 * sizeof(uint16_t))
                            : (kv_mode == 1) ? (2 * 256 * sizeof(int8_t))
                            : (kv_mode == 4) ? (2 * 132)
                            : (kv_mode == 5) ? (2 * 100)
                                             : (2 * 128 * sizeof(uint8_t));
        size_t kv_bytes_per_layer = (size_t)s.pos * kv_row_bytes;
        s.k_cache.resize(NUM_QSA_LAYERS * kv_bytes_per_layer);
        s.v_cache.resize(NUM_QSA_LAYERS * kv_bytes_per_layer);
        size_t sc_elems_per_layer = (kv_mode >= 1 && kv_mode <= 3) ? ((size_t)s.pos * 2 * 8) : 0;
        if (sc_elems_per_layer > 0) {
            s.k_scales.resize(NUM_QSA_LAYERS * sc_elems_per_layer);
            s.v_scales.resize(NUM_QSA_LAYERS * sc_elems_per_layer);
        }
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            CUDA_CHECK(cudaMemcpy(s.idx_tail.data() + (size_t)q * 3 * 128, d_idx_tail[q], 3 * 128 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(s.k_cache.data() + (size_t)q * kv_bytes_per_layer, d_k_cache[q], kv_bytes_per_layer, cudaMemcpyDefault));
            CUDA_CHECK(cudaMemcpy(s.v_cache.data() + (size_t)q * kv_bytes_per_layer, d_v_cache[q], kv_bytes_per_layer, cudaMemcpyDefault));
            if (sc_elems_per_layer > 0) {
                CUDA_CHECK(cudaMemcpy(s.k_scales.data() + (size_t)q * sc_elems_per_layer, d_k_scales[q], sc_elems_per_layer * sizeof(uint16_t), cudaMemcpyDefault));
                CUDA_CHECK(cudaMemcpy(s.v_scales.data() + (size_t)q * sc_elems_per_layer, d_v_scales[q], sc_elems_per_layer * sizeof(uint16_t), cudaMemcpyDefault));
            }
        }
        return s;
    };

    double pf1 = 0, dec1 = 0, pf2 = 0, dec2 = 0, avg_acc = 1.0;
    auto ns_out = generate_nospec(prompt_ids, gen_tokens, {}, pf1, dec1);
    auto snap_ns = capture();
    auto sp_out = generate_spec(prompt_ids, gen_tokens, {}, true, pf2, dec2, avg_acc, false, false);
    auto snap_sp = capture();

    bool tok_ok = (ns_out == sp_out);
    bool pos_ok = (snap_ns.pos == snap_sp.pos);
    size_t ple_prev_diff = 0;
    for (size_t i = 0; i < snap_ns.ple_prev.size(); ++i)
        if (snap_ns.ple_prev[i] != snap_sp.ple_prev[i]) ple_prev_diff++;

    float ple_conv_max = 0.0f;
    for (size_t i = 0; i < snap_ns.ple_conv.size(); ++i) {
        __nv_bfloat16 a, b;
        memcpy(&a, &snap_ns.ple_conv[i], 2); memcpy(&b, &snap_sp.ple_conv[i], 2);
        ple_conv_max = std::max(ple_conv_max, std::fabs(__bfloat162float(a) - __bfloat162float(b)));
    }
    constexpr size_t gdn_l0_elems = 32ULL * 128ULL * 128ULL;
    constexpr size_t conv_l0_elems = 3ULL * GDN_QKV_DIM;
    double gdn_l0_max = 0.0, conv_l0_max = 0.0;
    double gdn_err2 = 0.0, gdn_ref2 = 0.0;
    for (size_t i = 0; i < snap_ns.gdn_state.size(); ++i) {
        double d = (double)snap_ns.gdn_state[i] - (double)snap_sp.gdn_state[i];
        if (i < gdn_l0_elems) gdn_l0_max = std::max(gdn_l0_max, std::fabs(d));
        gdn_err2 += d * d;
        gdn_ref2 += (double)snap_ns.gdn_state[i] * (double)snap_ns.gdn_state[i];
    }
    double gdn_rel_l2 = std::sqrt(gdn_err2 / std::max(1e-12, gdn_ref2));

    double conv_err2 = 0.0, conv_ref2 = 0.0;
    for (size_t i = 0; i < snap_ns.gdn_conv.size(); ++i) {
        double d = (double)snap_ns.gdn_conv[i] - (double)snap_sp.gdn_conv[i];
        if (i < conv_l0_elems) conv_l0_max = std::max(conv_l0_max, std::fabs(d));
        conv_err2 += d * d;
        conv_ref2 += (double)snap_ns.gdn_conv[i] * (double)snap_ns.gdn_conv[i];
    }
    double conv_rel_l2 = std::sqrt(conv_err2 / std::max(1e-12, conv_ref2));

    double idx_err2 = 0.0, idx_ref2 = 0.0;
    for (size_t i = 0; i < snap_ns.idx_tail.size(); ++i) {
        __nv_bfloat16 a, b;
        memcpy(&a, &snap_ns.idx_tail[i], 2); memcpy(&b, &snap_sp.idx_tail[i], 2);
        double fa = __bfloat162float(a), fb = __bfloat162float(b);
        idx_err2 += (fa - fb) * (fa - fb);
        idx_ref2 += fa * fa;
    }
    double idx_rel_l2 = std::sqrt(idx_err2 / std::max(1e-12, idx_ref2));

    // Verify post-rollback continuation: step 8 more tokens greedily from rolled-back GPU state
    // vs a fresh NOSPEC run of (gen_tokens + 8). Any corrupt GDN/PLE/KV state immediately diverges!
    std::vector<int64_t> cont_sp;
    int64_t cont_tok = sp_out.back();
    for (int c = 0; c < 8 && cur_pos + 1 < max_seq; ++c) {
        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, &cont_tok, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
        forward_target_body(1, false, (cur_pos >= 2051), d_pos, 0, true);
        CUDA_CHECK(cudaMemcpyAsync(&cont_tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cur_pos += 1;
        cont_sp.push_back(cont_tok);
    }
    double pf3 = 0, dec3 = 0;
    auto ns_ext = generate_nospec(prompt_ids, gen_tokens + 8, {}, pf3, dec3);
    int cont_match = 0;
    for (int c = 0; c < (int)cont_sp.size() && (size_t)(gen_tokens + c) < ns_ext.size(); ++c) {
        if (cont_sp[c] == ns_ext[gen_tokens + c]) cont_match++;
    }
    bool cont_ok = (cont_match == (int)cont_sp.size() && cont_sp.size() == 8);
    bool ok = tok_ok && pos_ok && cont_ok && ple_prev_diff == 0 && ple_conv_max <= 0.1f
           && gdn_l0_max <= 1e-3 && conv_l0_max <= 1e-2
           && gdn_rel_l2 <= 5e-2 && conv_rel_l2 <= 5e-2 && idx_rel_l2 <= 5e-2;
    printf("[VERIFY-ROLLBACK] %s | tokens=%s (%zu/%zu) | pos=%d/%d | avg_accept=%.3f | cont=%d/8 | "
           "ple_prev_diff=%zu | ple_conv_max=%.6g | l0_max=(gdn:%.4g,conv:%.4g) | "
           "rel_l2=(gdn:%.4g,conv:%.4g,idx:%.4g)\n",
           ok ? "PASS" : "FAIL", tok_ok ? "0-DIFF" : "DIFF",
           sp_out.size(), ns_out.size(), snap_sp.pos, snap_ns.pos, avg_acc, cont_match,
           ple_prev_diff, ple_conv_max, gdn_l0_max, conv_l0_max,
           gdn_rel_l2, conv_rel_l2, idx_rel_l2);
    fflush(stdout);
    return ok;
}

