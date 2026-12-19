#pragma once
// Prompt prefill, full-vocab logits, and top-k/full-vocab sampling.

// ========================================================================
// High-Level Prefill & Generation Loops (nospec, dflash2, hybrid!)
// ========================================================================
inline int64_t Qwen4IQEngine::prefill(const std::vector<int64_t>& ids) {
    last_cached_tokens = 0;
    if (const char* epc = std::getenv("ZAKO_PREFIX_CACHE")) use_prefix_cache = (atoi(epc) != 0);
    int N = (int)ids.size();
    int start_p = 0;
    constexpr auto layout = PrefixLayout::SerialContiguous;
    const bool cacheable = (d_active_vis_emb == nullptr) && use_prefix_cache && !df_trace_fp && N >= 64 && serial_prefix_ready();
    const int matched_idx = cacheable ? find_best_prefix_cache(ids, layout) : -1;
    if (matched_idx >= 0 && restore_prefix_cache_slot(layout, 0, matched_idx, has_dflash)) {
        const auto& entry = prefix_cache_pool[matched_idx];
        start_p = entry.pos;
        last_cached_tokens = std::min(start_p, N);
        prefix_cache_hits++;
        if (start_p == N) {
            populate_stage_decode_cache();
            return entry.next_tok;
        }
    } else {
        reset_state();
        prefix_cache_misses++;
    }
    const int ckpt_iv = cacheable ? gdn_checkpoint_interval() : 0;
    // Keep the existing prefill boundaries, but copy at most one strict prefix plus the final state.
    int checkpoint = ckpt_iv > 0 ? ((N - 1) / ckpt_iv) * ckpt_iv : 0;
    if (checkpoint <= start_p || prefix_cache_max_slots() < 2 ||
        prefix_snapshot_bytes(checkpoint, checkpoint, true, layout) +
        prefix_snapshot_bytes(N, N, true, layout) > prefix_cache_max_bytes()) {
        checkpoint = 0;
    }
    const int df_win_start = std::max(0, N - DF_SLIDING_WIN);
    const int checkpoint_win_start = std::max(0, checkpoint - DF_SLIDING_WIN);
    std::vector<uint16_t> df_taps_host, df_final_h_host;
    if (df_trace_fp && has_dflash) {
        df_taps_host.resize((size_t)N * 10240);
        df_final_h_host.resize((size_t)N * HIDDEN_SIZE);
    }
    bool do_pf_pipe = (use_prefill_ple_pipe && (embed_on_demand || ple_on_demand) && pf_chunk <= 32768 && N > 0);
    __nv_bfloat16* emb_bufs[2] = {h_embed_hyper_tmp, h_embed_hyper_pf_alt};
    __nv_bfloat16* ple_bufs[2] = {h_ple_emb_tmp, h_ple_emb_pf_alt};
    bool ev_recorded[2] = {false, false};
    std::future<void> next_pf_fut;
    auto compute_chunk_host = [&](int p_off, int B_len, int slot) {
        if (ev_recorded[slot]) {
            CUDA_CHECK(cudaEventSynchronize(ev_pf_h2d_done[slot]));
        }
        if (embed_on_demand) {
            cpu_embed_prefetch_range(ids.data() + p_off, B_len, emb_bufs[slot]);
        }
        if (ple_on_demand) {
            int64_t prev0 = (p_off >= 2) ? ids[p_off - 2] : PLE_EOS_ID;
            int64_t prev1 = (p_off >= 1) ? ids[p_off - 1] : PLE_EOS_ID;
            cpu_ple_compute_range(ids.data() + p_off, B_len, prev0, prev1, ple_bufs[slot]);
        }
    };
    auto chunk_len_at = [&](int pos) {
        int b = std::min(pf_chunk, N - pos);
        if (ckpt_iv > 0) {
            int next_ckpt = ((pos / ckpt_iv) + 1) * ckpt_iv;
            if (pos + b > next_ckpt && next_ckpt < N) b = next_ckpt - pos;
        }
        return b;
    };
    if (do_pf_pipe && start_p < N) {
        compute_chunk_host(start_p, chunk_len_at(start_p), 0);
    }
    int chunk_idx = 0;
    for (int p = start_p; p < N; ++chunk_idx) {
        int B = chunk_len_at(p);
        bool is_last = (p + B == N);
        cur_vis_map = d_active_vis_map ? (d_active_vis_map + p) : nullptr;
        cur_mrope_pos = d_active_mrope_pos ? (d_active_mrope_pos + p) : nullptr;
        bool sparse  = (p + B > 2051);
        int cur_slot = chunk_idx & 1;
        if (do_pf_pipe && chunk_idx > 0 && next_pf_fut.valid()) {
            next_pf_fut.get();
        }
        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, ids.data() + p, B * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        if (do_pf_pipe && !is_last) {
            // Launch chunk c+1 embed+PLE on CPU while GPU executes chunk c!
            int next_p = p + B;
            int next_B = chunk_len_at(next_p);
            int next_slot = cur_slot ^ 1;
            next_pf_fut = std::async(std::launch::async, [&, next_p, next_B, next_slot]() {
                compute_chunk_host(next_p, next_B, next_slot);
            });
        }
        forward_target_body(
            B, false, sparse, nullptr, p, is_last, false,
            (do_pf_pipe && embed_on_demand) ? emb_bufs[cur_slot] : nullptr,
            (do_pf_pipe && ple_on_demand)   ? ple_bufs[cur_slot] : nullptr,
            do_pf_pipe ? ev_pf_h2d_done[cur_slot] : nullptr
        );
        if (do_pf_pipe) ev_recorded[cur_slot] = true;
        if (df_trace_fp && has_dflash) {
            compute_output_hc_hidden(d_normed, B, nullptr);
            CUDA_CHECK(cudaMemcpyAsync(df_taps_host.data() + (size_t)p * 10240, d_df_taps,
                                       (size_t)B * 10240 * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(df_final_h_host.data() + (size_t)p * HIDDEN_SIZE, d_mixed,
                                       (size_t)B * HIDDEN_SIZE * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        // Fill only the checkpoint's earlier rows separately. Keep the final window's
        // commit sizes unchanged because DFlash selects its projection path by row count.
        if (has_dflash && p < checkpoint && p < df_win_start) {
            const int begin = std::max(p, checkpoint_win_start);
            const int end = std::min(p + B, df_win_start);
            if (begin < end) {
                dflash2_commit_ctx(end - begin, nullptr, begin, begin - p);
                df_ctx_len = std::max(df_ctx_len, end);
            }
        }
        if (has_dflash && p + B > df_win_start) {
            int skip = std::max(0, df_win_start - p);
            if (skip == 0) {
                dflash2_commit_ctx(B, nullptr, p);
            } else {
                int rem = B - skip;
                dflash2_commit_ctx(rem, nullptr, p + skip, skip);
            }
            df_ctx_len = p + B;
        }
        cur_pos = p + B;
        if (cur_pos == checkpoint) {
            std::vector<int64_t> prefix_slice(ids.begin(), ids.begin() + cur_pos);
            save_prefix_cache_slot(layout, 0, prefix_slice, 0, false, has_dflash, -1, N);
        }
        p += B;
    }
    if (cacheable && use_gdn_state_bf16) {
        // A suffix advances FP32 past the restored BF16 mirror.
        slot_gdn_fp32_dirty[0] = true;
        ensure_slot_gdn_bf16(0);
    }
    int64_t next_tok = 0;
    CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (df_trace_fp && has_dflash && N > 0) {
        uint32_t hdr[2] = {0x54524332u, (uint32_t)N};
        std::vector<int32_t> t32(N);
        for (int i = 0; i < N; ++i) t32[i] = (int32_t)ids[i];
        fwrite(hdr, sizeof(uint32_t), 2, df_trace_fp);
        fwrite(t32.data(), sizeof(int32_t), N, df_trace_fp);
        fwrite(df_taps_host.data(), sizeof(uint16_t), (size_t)N * 10240, df_trace_fp);
        fwrite(df_final_h_host.data(), sizeof(uint16_t), (size_t)N * HIDDEN_SIZE, df_trace_fp);
        fflush(df_trace_fp);
    }
    if (cacheable) {
        save_prefix_cache_slot(layout, 0, ids, next_tok, true, has_dflash, -1, N);
    }
    populate_stage_decode_cache();
    cur_vis_map = nullptr;
    cur_mrope_pos = nullptr;
    return next_tok;
}

// P0: Compute exact full-vocab [lm_B, VOCAB_SIZE] FP32 logits reusing d_phase_arena (0 extra VRAM).
inline void Qwen4IQEngine::compute_full_lm_logits(int lm_B, float* h_logits_out) {
    size_t row_bytes = (size_t)VOCAB_SIZE * sizeof(float);
    int chunk_max = std::max(1, (int)(phase_arena_bytes / row_bytes));
    float* d_logits = reinterpret_cast<float*>(d_phase_arena);
    for (int off = 0; off < lm_B; off += chunk_max) {
        int cur = std::min(chunk_max, lm_B - off);
        matmul_iq(w_lm_head,
                  d_mixed + (size_t)off * HIDDEN_SIZE,
                  d_q8_2048 + (size_t)off * (HIDDEN_SIZE / 32),
                  d_logits, cur, true, false, true);
        CUDA_CHECK(cudaMemcpyAsync(h_logits_out + (size_t)off * VOCAB_SIZE,
                                   d_logits, (size_t)cur * row_bytes,
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

// P0: Exact full-vocab distribution-preserving sampler & Leviathan et al. (2023) speculative rejection sampler.
// Supports both stochastic drafters q(x) (accept w.p. min(1, p(x)/q(x)), residual (p - q)_+ / Z)
// and deterministic drafters (Dirac delta q(d)=1, e.g. prompt lookup).
inline std::pair<int64_t, bool> Qwen4IQEngine::sample_from_full_logits(
    float* logits,
    int vocab_size,
    const std::unordered_map<int64_t, int>& gen_counts,
    const std::unordered_set<int64_t>& recent_set,
    const SamplingParams& sp,
    std::mt19937_64& rng,
    int64_t draft_tok,
    bool in_think,
    const int64_t* draft_q_ids,
    const float* draft_q_probs,
    int draft_q_n
) {
    const bool has_pres = (sp.presence_penalty != 0.0f);
    const bool has_freq = (sp.frequency_penalty != 0.0f);
    const bool has_rep  = (sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f);
    if (has_pres || has_freq || has_rep) {
        for (const auto& kv : gen_counts) {
            int64_t id = kv.first;
            int cnt = kv.second;
            if (id < 0 || id >= vocab_size || cnt <= 0) continue;
            float v = logits[id];
            if (has_pres) v -= sp.presence_penalty;
            if (has_freq) v -= sp.frequency_penalty * (float)cnt;
            if (has_rep)  v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
            logits[id] = v;
        }
        if (has_rep) {
            for (int64_t id : recent_set) {
                if (id < 0 || id >= vocab_size) continue;
                if (gen_counts.find(id) != gen_counts.end()) continue;
                float v = logits[id];
                logits[id] = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
            }
        }
    }
    const float eff_temp = sp.effective_temperature(in_think);
    if (eff_temp <= 0.0f) {
        int best_id = 0;
        float best_v = -INFINITY;
        for (int i = 0; i < vocab_size; ++i) {
            const float v = logits[i];
            if (std::isfinite(v) && v > best_v) { best_v = v; best_id = i; }
        }
        return {(int64_t)best_id, (draft_tok >= 0 && (int64_t)best_id == draft_tok)};
    }

    struct Cand { int id; float v; };
    std::vector<Cand> cands;
    const double inv_t = 1.0 / (double)eff_temp;
    if (sp.top_k > 0 && sp.top_k < vocab_size) {
        const int K = sp.top_k;
        auto worse = [](const Cand& a, const Cand& b) {
            return (a.v != b.v) ? (a.v > b.v) : (a.id < b.id);
        };
        cands.reserve(K + 1);
        for (int i = 0; i < K; ++i) {
            const float v = std::isfinite(logits[i]) ? logits[i] : -INFINITY;
            cands.push_back({i, v});
        }
        std::make_heap(cands.begin(), cands.end(), worse);
        for (int i = K; i < vocab_size; ++i) {
            const float v = logits[i];
            if (std::isfinite(v) && v > cands.front().v) {
                std::pop_heap(cands.begin(), cands.end(), worse);
                cands.back() = {i, v};
                std::push_heap(cands.begin(), cands.end(), worse);
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return (a.v != b.v) ? (a.v > b.v) : (a.id < b.id);
        });
    } else {
        float max_v = -INFINITY;
        for (int i = 0; i < vocab_size; ++i) {
            const float v = logits[i];
            if (std::isfinite(v) && v > max_v) max_v = v;
        }
        if (!std::isfinite(max_v)) {
            cands.push_back({0, 0.0f});
        } else {
            const float thresh = max_v - (float)(28.0 * (double)eff_temp);
            cands.reserve(256);
            for (int i = 0; i < vocab_size; ++i) {
                const float v = logits[i];
                if (std::isfinite(v) && v >= thresh) cands.push_back({i, v});
            }
            if (cands.empty()) cands.push_back({0, 0.0f});
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return (a.v != b.v) ? (a.v > b.v) : (a.id < b.id);
        });
    }

    size_t n = cands.size();
    const double max_v = (double)cands[0].v;
    std::vector<double> probs(n);
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double p = std::exp(((double)cands[i].v - max_v) * inv_t);
        probs[i] = p;
        sum += p;
    }
    if (!std::isfinite(sum) || sum <= 0.0) return {(int64_t)cands[0].id, (draft_tok >= 0 && (int64_t)cands[0].id == draft_tok)};
    for (size_t i = 0; i < n; ++i) probs[i] /= sum;

    if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
        const double min_p_thresh = (double)sp.min_p * probs[0];
        size_t keep = 1;
        while (keep < n && probs[keep] >= min_p_thresh) ++keep;
        if (keep < n) {
            n = keep;
            double new_sum = 0.0;
            for (size_t i = 0; i < n; ++i) new_sum += probs[i];
            if (new_sum > 0.0) {
                for (size_t i = 0; i < n; ++i) probs[i] /= new_sum;
            }
        }
    }

    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        size_t cut = n;
        for (size_t i = 0; i < n; ++i) {
            cum += probs[i];
            if (cum >= (double)sp.top_p) { cut = i + 1; break; }
        }
        if (cut < 1) cut = 1;
        n = cut;
        double new_sum = 0.0;
        for (size_t i = 0; i < n; ++i) new_sum += probs[i];
        if (new_sum > 0.0) {
            for (size_t i = 0; i < n; ++i) probs[i] /= new_sum;
        }
    }

    std::uniform_real_distribution<double> udist(0.0, 1.0);
    if (draft_tok >= 0) {
        int draft_idx = -1;
        double p_d = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if ((int64_t)cands[i].id == draft_tok) {
                draft_idx = (int)i;
                p_d = probs[i];
                break;
            }
        }
        if (draft_q_ids != nullptr && draft_q_probs != nullptr && draft_q_n > 0) {
            // General Leviathan et al. (2023) rejection sampling: accept w.p. min(1, p(x)/q(x)),
            // on reject sample from exact normalized residual (p - q)_+ / Z.
            double q_d = 0.0;
            for (int j = 0; j < draft_q_n; ++j) {
                if (draft_q_ids[j] == draft_tok) {
                    q_d = (double)draft_q_probs[j];
                    break;
                }
            }
            double accept_p = (q_d > 1e-12) ? std::min(1.0, p_d / q_d) : 0.0;
            if (accept_p >= 1.0 - 1e-12 || udist(rng) < accept_p) {
                return {draft_tok, true};
            }
            double rem_sum = 0.0;
            for (size_t i = 0; i < n; ++i) {
                double q_i = 0.0;
                int64_t cid = (int64_t)cands[i].id;
                for (int j = 0; j < draft_q_n; ++j) {
                    if (draft_q_ids[j] == cid) {
                        q_i = (double)draft_q_probs[j];
                        break;
                    }
                }
                double diff = probs[i] - q_i;
                probs[i] = (diff > 0.0) ? diff : 0.0;
                rem_sum += probs[i];
            }
            if (rem_sum <= 1e-12) return {draft_tok, true};
            for (size_t i = 0; i < n; ++i) probs[i] /= rem_sum;
        } else {
            // Deterministic drafter (Dirac delta q(d)=1): accept w.p. p(d), residual p(x)/(1-p(d)) for x != d.
            if (p_d >= 1.0 - 1e-12 || udist(rng) < p_d) {
                return {draft_tok, true};
            }
            if (draft_idx >= 0) {
                probs[draft_idx] = 0.0;
                double rem_sum = 0.0;
                for (size_t i = 0; i < n; ++i) rem_sum += probs[i];
                if (rem_sum <= 1e-12) return {draft_tok, true};
                for (size_t i = 0; i < n; ++i) probs[i] /= rem_sum;
            }
        }
    }
    double u = udist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        acc += probs[i];
        if (u <= acc) return {(int64_t)cands[i].id, false};
    }
    return {(int64_t)cands[n - 1].id, false};
}

// Fused GPU Top-32 distribution-preserving sampler & Leviathan et al. (2023) speculative rejection sampler.
// Operates directly on the 32 GPU-extracted candidates (1 KB pinned D2H instead of 8 MB + 2M-float CPU scan).
inline std::pair<int64_t, bool> Qwen4IQEngine::sample_from_topk(
    const float* top_vals,
    const int32_t* top_ids,
    int k_in,
    const std::unordered_map<int64_t, int>& gen_counts,
    const std::unordered_set<int64_t>& recent_set,
    const SamplingParams& sp,
    std::mt19937_64& rng,
    int64_t draft_tok,
    bool in_think,
    const int64_t* draft_q_ids,
    const float* draft_q_probs,
    int draft_q_n
) {
    const bool has_pres = (sp.presence_penalty != 0.0f);
    const bool has_freq = (sp.frequency_penalty != 0.0f);
    const bool has_rep  = (sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f);
    struct Cand { int id; float v; };
    Cand cands[32];
    int n_in = (k_in > 32) ? 32 : k_in;
    for (int i = 0; i < n_in; ++i) {
        int id = top_ids[i];
        float v = top_vals[i];
        if (has_pres || has_freq || has_rep) {
            auto it = gen_counts.find((int64_t)id);
            if (it != gen_counts.end() && it->second > 0) {
                if (has_pres) v -= sp.presence_penalty;
                if (has_freq) v -= sp.frequency_penalty * (float)it->second;
                if (has_rep)  v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
            } else if (has_rep && recent_set.find((int64_t)id) != recent_set.end()) {
                v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
            }
        }
        cands[i] = {id, v};
    }
    if (has_pres || has_freq || has_rep) {
        std::sort(cands, cands + n_in, [](const Cand& a, const Cand& b) {
            return (a.v != b.v) ? (a.v > b.v) : (a.id < b.id);
        });
    }
    const float eff_temp = sp.effective_temperature(in_think);
    if (eff_temp <= 0.0f) {
        return {(int64_t)cands[0].id, (draft_tok >= 0 && (int64_t)cands[0].id == draft_tok)};
    }
    int n = n_in;
    if (sp.top_k > 0 && sp.top_k < n) n = sp.top_k;

    const double inv_t = 1.0 / (double)eff_temp;
    const double max_v = (double)cands[0].v;
    double probs[32];
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double p = std::exp(((double)cands[i].v - max_v) * inv_t);
        probs[i] = p;
        sum += p;
    }
    if (!std::isfinite(sum) || sum <= 0.0) return {(int64_t)cands[0].id, (draft_tok >= 0 && (int64_t)cands[0].id == draft_tok)};
    for (int i = 0; i < n; ++i) probs[i] /= sum;

    if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
        const double min_p_thresh = (double)sp.min_p * probs[0];
        int keep = 1;
        while (keep < n && probs[keep] >= min_p_thresh) ++keep;
        if (keep < n) {
            n = keep;
            double new_sum = 0.0;
            for (int i = 0; i < n; ++i) new_sum += probs[i];
            if (new_sum > 0.0) {
                for (int i = 0; i < n; ++i) probs[i] /= new_sum;
            }
        }
    }
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        int cut = n;
        for (int i = 0; i < n; ++i) {
            cum += probs[i];
            if (cum >= (double)sp.top_p) { cut = i + 1; break; }
        }
        if (cut < 1) cut = 1;
        n = cut;
        double new_sum = 0.0;
        for (int i = 0; i < n; ++i) new_sum += probs[i];
        if (new_sum > 0.0) {
            for (int i = 0; i < n; ++i) probs[i] /= new_sum;
        }
    }

    std::uniform_real_distribution<double> udist(0.0, 1.0);
    if (draft_tok >= 0) {
        int draft_idx = -1;
        double p_d = 0.0;
        for (int i = 0; i < n; ++i) {
            if ((int64_t)cands[i].id == draft_tok) {
                draft_idx = i;
                p_d = probs[i];
                break;
            }
        }
        if (draft_q_ids != nullptr && draft_q_probs != nullptr && draft_q_n > 0) {
            double q_d = 0.0;
            for (int j = 0; j < draft_q_n; ++j) {
                if (draft_q_ids[j] == draft_tok) { q_d = (double)draft_q_probs[j]; break; }
            }
            double accept_p = (q_d > 1e-12) ? std::min(1.0, p_d / q_d) : 0.0;
            if (accept_p >= 1.0 - 1e-12 || udist(rng) < accept_p) {
                return {draft_tok, true};
            }
            double rem_sum = 0.0;
            for (int i = 0; i < n; ++i) {
                double q_i = 0.0;
                int64_t cid = (int64_t)cands[i].id;
                for (int j = 0; j < draft_q_n; ++j) {
                    if (draft_q_ids[j] == cid) { q_i = (double)draft_q_probs[j]; break; }
                }
                double diff = probs[i] - q_i;
                probs[i] = (diff > 0.0) ? diff : 0.0;
                rem_sum += probs[i];
            }
            if (rem_sum <= 1e-12) return {draft_tok, true};
            for (int i = 0; i < n; ++i) probs[i] /= rem_sum;
        } else {
            if (p_d >= 1.0 - 1e-12 || udist(rng) < p_d) {
                return {draft_tok, true};
            }
            if (draft_idx >= 0) {
                probs[draft_idx] = 0.0;
                double rem_sum = 0.0;
                for (int i = 0; i < n; ++i) rem_sum += probs[i];
                if (rem_sum <= 1e-12) return {draft_tok, true};
                for (int i = 0; i < n; ++i) probs[i] /= rem_sum;
            }
        }
    }
    double u = udist(rng);
    double acc = 0.0;
    for (int i = 0; i < n; ++i) {
        acc += probs[i];
        if (u <= acc) return {(int64_t)cands[i].id, false};
    }
    return {(int64_t)cands[n - 1].id, false};
}

inline bool Qwen4IQEngine::can_use_gpu_top32(bool use_sample, bool lm_is_s8tc, const SamplingParams& sp) {
    if (!use_sample || !lm_is_s8tc) return false;
    if (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f || sp.repetition_penalty != 1.0f) return false;
    if (sp.top_k > 0 && sp.top_k <= 32) return true;
    if (sp.top_k == 0 && sp.top_p > 0.0f && sp.top_p <= 0.98f) return true;
    return false;
}

