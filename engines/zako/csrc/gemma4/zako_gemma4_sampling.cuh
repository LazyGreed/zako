#pragma once
#include "../include/zako_ipc_uds.hpp"

#include "zako_gemma4_types.cuh"

namespace gemma4 {

inline bool Gemma4Engine::check_stdin_cancel(bool stream_protocol) {
    if (!stream_protocol) return false;
    struct pollfd pfd{};
    pfd.fd = STDIN_FILENO;
    pfd.events = POLLIN;
    if (poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN)) {
        std::string cmd;
        if (std::getline(std::cin, cmd)) {
            while (!cmd.empty() && (cmd.back() == '\r' || cmd.back() == '\n' || cmd.back() == ' ')) {
                cmd.pop_back();
            }
            if (cmd == "CANCEL") return true;
        }
    }
    return false;
}

inline void Gemma4Engine::apply_penalties(
    float* row,
    int vocab_size,
    const SamplingParams& sp,
    const std::unordered_map<int32_t, int>& counts)
{
    if (kGemma4SuppressTok0 >= 0 && kGemma4SuppressTok0 < vocab_size) {
        row[kGemma4SuppressTok0] = kNegInfLogit;
    }
    if (kGemma4SuppressTok1 >= 0 && kGemma4SuppressTok1 < vocab_size) {
        row[kGemma4SuppressTok1] = kNegInfLogit;
    }
    if (!sp.has_penalties() || counts.empty()) return;
    for (const auto& kv : counts) {
        int32_t tid = kv.first;
        int c = kv.second;
        if (tid < 0 || tid >= vocab_size || c <= 0) continue;
        float l = row[tid];
        if (sp.rep != 1.0f && sp.rep > 0.0f) {
            l = (l > 0.0f) ? (l / sp.rep) : (l * sp.rep);
        }
        if (sp.pres != 0.0f) l -= sp.pres;
        if (sp.freq != 0.0f) l -= sp.freq * static_cast<float>(c);
        row[tid] = l;
    }
}

inline void Gemma4Engine::build_filtered_dist(
    float* row,
    int vocab_size,
    const SamplingParams& sp,
    const std::unordered_map<int32_t, int>& counts,
    std::vector<ProbCand>& out)
{
    out.clear();
    apply_penalties(row, vocab_size, sp, counts);

    if (sp.temp <= 1e-6f) {
        int32_t best_id = 0;
        float best_l = -1e30f;
        for (int i = 0; i < vocab_size; ++i) {
            if (row[i] > best_l) {
                best_l = row[i];
                best_id = i;
            }
        }
        out.push_back({best_id, 1.0f});
        return;
    }

    const int eff_k = (sp.top_k > 0 && sp.top_k < vocab_size) ? sp.top_k : 0;
    if (eff_k > 0) {
        // Fast O(V) min-heap of size eff_k (tie-break by smaller id to match GPU topk_better)
        out.reserve(eff_k);
        auto better = [](const ProbCand& a, const ProbCand& b) {
            return (a.val > b.val) || (a.val == b.val && a.id < b.id);
        };
        for (int i = 0; i < eff_k; ++i) {
            out.push_back({i, row[i]});
        }
        std::make_heap(out.begin(), out.end(), better);
        for (int i = eff_k; i < vocab_size; ++i) {
            ProbCand cand{i, row[i]};
            if (better(cand, out.front())) {
                std::pop_heap(out.begin(), out.end(), better);
                out.back() = cand;
                std::push_heap(out.begin(), out.end(), better);
            }
        }
        std::sort(out.begin(), out.end(), better);
    } else {
        float max_l = -1e30f;
        for (int i = 0; i < vocab_size; ++i) {
            if (row[i] > max_l) max_l = row[i];
        }
        // Keep all logits within 20*T of max (exp(-20) ~ 2e-9)
        float cutoff = max_l - 20.0f * sp.temp;
        out.reserve(512);
        for (int i = 0; i < vocab_size; ++i) {
            if (row[i] >= cutoff) out.push_back({i, row[i]});
        }
        if (out.empty()) out.push_back({0, row[0]});
        std::sort(out.begin(), out.end(),
                  [](const ProbCand& a, const ProbCand& b) { return a.val > b.val; });
    }

    const float max_l = out[0].val;
    const float inv_t = 1.0f / sp.temp;
    double sum = 0.0;
    for (auto& c : out) {
        c.val = std::exp((c.val - max_l) * inv_t);
        sum += static_cast<double>(c.val);
    }
    if (sum <= 0.0) {
        out.resize(1);
        out[0].val = 1.0f;
        return;
    }
    const float inv_sum = static_cast<float>(1.0 / sum);
    for (auto& c : out) c.val *= inv_sum;

    // min_p filter (relative to top probability)
    if (sp.min_p > 0.0f && sp.min_p < 1.0f && out.size() > 1) {
        float p_cut = sp.min_p * out[0].val;
        size_t keep = 1;
        while (keep < out.size() && out[keep].val >= p_cut) keep++;
        out.resize(keep);
    }

    // top_p (nucleus) filter
    if (sp.top_p > 0.0f && sp.top_p < 1.0f && out.size() > 1) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < out.size(); ++i) {
            cum += static_cast<double>(out[i].val);
            keep = i + 1;
            if (cum >= static_cast<double>(sp.top_p)) break;
        }
        out.resize(std::max<size_t>(1, keep));
    }

    // Renormalize surviving distribution
    double fsum = 0.0;
    for (const auto& c : out) fsum += static_cast<double>(c.val);
    if (fsum > 0.0) {
        float inv_f = static_cast<float>(1.0 / fsum);
        for (auto& c : out) c.val *= inv_f;
    } else {
        out.resize(1);
        out[0].val = 1.0f;
    }
}

inline int32_t Gemma4Engine::sample_from_dist(const std::vector<ProbCand>& dist, uint64_t& rng_state) {
    if (dist.size() <= 1) return dist.empty() ? 0 : dist[0].id;
    double target = next_rand01(rng_state);
    double cdf = 0.0;
    for (const auto& c : dist) {
        cdf += static_cast<double>(c.val);
        if (cdf >= target) return c.id;
    }
    return dist.back().id;
}

inline bool Gemma4Engine::can_use_gpu_topk(const SamplingParams& sp) const {
    return apx_gpu_topk
        && sp.temp > 1e-6f
        && sp.top_k > 0
        && sp.top_k <= kTopKMax
        && sp.top_k < cfg.vocab_size;
}

inline void Gemma4Engine::build_dist_from_sorted_topk(
    const float* vals,
    const int32_t* idxs,
    int K,
    const SamplingParams& sp,
    std::vector<ProbCand>& out)
{
    out.clear();
    out.reserve(K);
    for (int i = 0; i < K; ++i) {
        out.push_back({idxs[i], vals[i]});
    }
    if (out.empty()) return;

    const float max_l = out[0].val;
    const float inv_t = 1.0f / sp.temp;
    double sum = 0.0;
    for (auto& c : out) {
        c.val = std::exp((c.val - max_l) * inv_t);
        sum += static_cast<double>(c.val);
    }
    if (sum <= 0.0) {
        out.resize(1);
        out[0].val = 1.0f;
        return;
    }
    const float inv_sum = static_cast<float>(1.0 / sum);
    for (auto& c : out) c.val *= inv_sum;

    if (sp.min_p > 0.0f && sp.min_p < 1.0f && out.size() > 1) {
        float p_cut = sp.min_p * out[0].val;
        size_t keep = 1;
        while (keep < out.size() && out[keep].val >= p_cut) keep++;
        out.resize(keep);
    }

    if (sp.top_p > 0.0f && sp.top_p < 1.0f && out.size() > 1) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < out.size(); ++i) {
            cum += static_cast<double>(out[i].val);
            keep = i + 1;
            if (cum >= static_cast<double>(sp.top_p)) break;
        }
        out.resize(std::max<size_t>(1, keep));
    }

    double fsum = 0.0;
    for (const auto& c : out) fsum += static_cast<double>(c.val);
    if (fsum > 0.0) {
        float inv_f = static_cast<float>(1.0 / fsum);
        for (auto& c : out) c.val *= inv_f;
    } else {
        out.resize(1);
        out[0].val = 1.0f;
    }
}

inline void Gemma4Engine::apply_gpu_penalties_and_suppress(
    float* d_logits_ptr,
    int B,
    const SamplingParams& sp,
    const std::unordered_map<int32_t, int>& counts,
    const int32_t* h_draft_ids)
{
    if (B <= 0 || d_logits_ptr == nullptr) return;
    int n_pen = 0;
    const bool apply_pen = sp.has_penalties();
    if (apply_pen && !counts.empty() && pen_cap > 0) {
        int32_t* dst_ids  = h_pen_ids_pinned;
        int32_t* dst_cnts = h_pen_cnts_pinned;
        if (dst_ids && dst_cnts) {
            for (const auto& kv : counts) {
                if (kv.second <= 0 || kv.first < 0 || kv.first >= cfg.vocab_size) continue;
                if (n_pen >= pen_cap) break;
                dst_ids[n_pen]  = kv.first;
                dst_cnts[n_pen] = kv.second;
                ++n_pen;
            }
            if (n_pen > 0) {
                CUDA_CHECK(cudaMemcpyAsync(
                    d_pen_ids, dst_ids,
                    static_cast<size_t>(n_pen) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(
                    d_pen_cnts, dst_cnts,
                    static_cast<size_t>(n_pen) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream));
            }
        }
    }
    const int32_t* draft_dev = nullptr;
    if (apply_pen && h_draft_ids != nullptr && B > 1 && d_draft_ids != nullptr) {
        const int d_len = std::min(B - 1, logits_batch_cap);
        const int32_t* src_draft = h_draft_ids;
        if (h_draft_ids_pinned) {
            std::memcpy(h_draft_ids_pinned, h_draft_ids, static_cast<size_t>(d_len) * sizeof(int32_t));
            src_draft = h_draft_ids_pinned;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            d_draft_ids, src_draft,
            static_cast<size_t>(d_len) * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream));
        draft_dev = d_draft_ids;
    }
    const int grid_x = std::max(1, (n_pen + 255) / 256);
    dim3 g(static_cast<unsigned>(grid_x), static_cast<unsigned>(B));
    apply_penalties_and_suppress_kernel<<<g, 256, 0, stream>>>(
        d_logits_ptr,
        (n_pen > 0) ? d_pen_ids : nullptr,
        (n_pen > 0) ? d_pen_cnts : nullptr,
        n_pen,
        draft_dev,
        cfg.vocab_size,
        apply_pen ? sp.rep : 1.0f,
        apply_pen ? sp.pres : 0.0f,
        apply_pen ? sp.freq : 0.0f,
        kGemma4SuppressTok0,
        kGemma4SuppressTok1);
}

inline void Gemma4Engine::run_gpu_topk_batch(int B, int K) {
    dim3 g1(kTopKBlocks, B);
    topk64_stage1_kernel<<<g1, 256, 0, stream>>>(
        d_logits, d_topk_stage1_vals, d_topk_stage1_idxs, cfg.vocab_size, K);
    topk64_stage2_kernel<<<B, 256, 0, stream>>>(
        d_topk_stage1_vals, d_topk_stage1_idxs, d_topk_out_vals, d_topk_out_idxs, K);
    const size_t total = static_cast<size_t>(B) * K;
    if (h_topk_vals.size() < total) {
        h_topk_vals.resize(total);
        h_topk_idxs.resize(total);
    }
    CUDA_CHECK(cudaMemcpyAsync(
        h_topk_vals.data(), d_topk_out_vals, total * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(
        h_topk_idxs.data(), d_topk_out_idxs, total * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

inline int32_t Gemma4Engine::sample_token(
    const SamplingParams& sp,
    uint64_t& rng_state,
    const std::unordered_map<int32_t, int>& counts,
    std::vector<ProbCand>& scratch_dist)
{
    if (sp.is_greedy()) {
        apply_gpu_penalties_and_suppress(d_logits, 1, sp, counts, nullptr);
        argmax_block_kernel<<<256, 256, 0, stream>>>(d_logits, d_argmax_vals, d_argmax_idxs, cfg.vocab_size);
        argmax_final_kernel<<<1, 256, 0, stream>>>(d_argmax_vals, d_argmax_idxs, d_argmax_out, 256);
        int32_t tok = 0;
        CUDA_CHECK(cudaMemcpyAsync(&tok, d_argmax_out, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return tok;
    }

    if (can_use_gpu_topk(sp)) {
        apply_gpu_penalties_and_suppress(d_logits, 1, sp, counts, nullptr);
        run_gpu_topk_batch(1, sp.top_k);
        build_dist_from_sorted_topk(h_topk_vals.data(), h_topk_idxs.data(), sp.top_k, sp, scratch_dist);
        return sample_from_dist(scratch_dist, rng_state);
    }

    if (static_cast<int>(h_logits.size()) < cfg.vocab_size) {
        h_logits.resize(cfg.vocab_size);
    }
    CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), d_logits, cfg.vocab_size * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    build_filtered_dist(h_logits.data(), cfg.vocab_size, sp, counts, scratch_dist);
    return sample_from_dist(scratch_dist, rng_state);
}

inline int32_t Gemma4Engine::sample_token_with_grammar(
    const SamplingParams& sp,
    uint64_t& rng_state,
    const std::unordered_map<int32_t, int>& counts,
    std::vector<ProbCand>& scratch_dist,
    zako_grammar::JsonGrammarMask* grammar,
    int mask_slot)
{
    if (grammar == nullptr || grammar->mode() == zako_grammar::GrammarMode::NONE) {
        return sample_token(sp, rng_state, counts, scratch_dist);
    }
    int allowed = grammar->build_bitmask(grammar_mask_buf.host_ptr(mask_slot));
    if (allowed <= 0) {
        return cfg.eos_token_id;
    }
    CUDA_CHECK(grammar_mask_buf.upload_async(mask_slot, stream));

    const int K = (sp.temp <= 1e-6f && !sp.has_penalties())
        ? 1
        : ((sp.top_k > 0 && sp.top_k <= zako_grammar::kConstrainedTopKMax)
            ? sp.top_k : zako_grammar::kConstrainedTopKMax);

    CUDA_CHECK(zako_grammar::launch_topk64_constrained(
        d_logits,
        grammar_mask_buf.device_ptr(mask_slot),
        d_topk_stage1_vals,
        d_topk_stage1_idxs,
        d_topk_out_vals,
        d_topk_out_idxs,
        cfg.vocab_size,
        K,
        1,
        stream));

    if (static_cast<int>(h_topk_vals.size()) < K) {
        h_topk_vals.resize(static_cast<size_t>(K));
        h_topk_idxs.resize(static_cast<size_t>(K));
    }
    CUDA_CHECK(cudaMemcpyAsync(
        h_topk_vals.data(), d_topk_out_vals, static_cast<size_t>(K) * sizeof(float),
        cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(
        h_topk_idxs.data(), d_topk_out_idxs, static_cast<size_t>(K) * sizeof(int32_t),
        cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    int valid_k = 0;
    for (int i = 0; i < K; ++i) {
        if (h_topk_idxs[i] >= 0 && std::isfinite(h_topk_vals[i])) {
            h_topk_vals[valid_k] = h_topk_vals[i];
            h_topk_idxs[valid_k] = h_topk_idxs[i];
            ++valid_k;
        }
    }
    if (valid_k == 0) {
        return cfg.eos_token_id;
    }
    if (sp.temp <= 1e-6f && !sp.has_penalties()) {
        return h_topk_idxs[0];
    }
    if (sp.has_penalties() && !counts.empty()) {
        std::vector<ProbCand> cands;
        cands.reserve(static_cast<size_t>(valid_k));
        for (int i = 0; i < valid_k; ++i) {
            int32_t tid = h_topk_idxs[i];
            float l = h_topk_vals[i];
            auto it = counts.find(tid);
            if (it != counts.end() && it->second > 0) {
                if (sp.rep != 1.0f && sp.rep > 0.0f) {
                    l = (l > 0.0f) ? (l / sp.rep) : (l * sp.rep);
                }
                if (sp.pres != 0.0f) l -= sp.pres;
                if (sp.freq != 0.0f) l -= sp.freq * static_cast<float>(it->second);
            }
            cands.push_back({tid, l});
        }
        std::sort(cands.begin(), cands.end(), [](const ProbCand& a, const ProbCand& b) {
            return (a.val > b.val) || (a.val == b.val && a.id < b.id);
        });
        for (int i = 0; i < valid_k; ++i) {
            h_topk_idxs[i] = cands[static_cast<size_t>(i)].id;
            h_topk_vals[i] = cands[static_cast<size_t>(i)].val;
        }
        if (sp.temp <= 1e-6f) {
            return h_topk_idxs[0];
        }
    }
    build_dist_from_sorted_topk(h_topk_vals.data(), h_topk_idxs.data(), valid_k, sp, scratch_dist);
    return sample_from_dist(scratch_dist, rng_state);
}

inline double Gemma4Engine::next_rand01(uint64_t& rng_state) {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return static_cast<double>((rng_state * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
}

inline Gemma4Engine::GenStats Gemma4Engine::generate(
    const std::vector<int32_t>& prompt_ids,
    int max_new,
    const std::unordered_set<int32_t>& stops,
    const SamplingParams& sp,
    bool stream_protocol,
    const std::string& mode,
    int gamma,
    const VisionPrefillPlan& plan)
{
    GenStats st{};
    if (prompt_ids.empty() || max_new <= 0) return st;

    auto* cache = prefix_cache.begin_request(active_vis_emb || active_aud_emb);
    int n_prompt = static_cast<int>(prompt_ids.size());
    if (n_prompt >= max_seq) n_prompt = max_seq - 1;

    int reuse_len = cache ? cache->compute_reuse_len(prompt_ids, n_prompt) : 0;
    if (reuse_len == 0) {
        release_global_kv_pages(0);
    }
    st.cached_tokens = reuse_len;
    int pos = reuse_len;
    auto t_pf0 = std::chrono::steady_clock::now();

    while (pos < n_prompt) {
        if (check_stdin_cancel(stream_protocol)) {
            st.cancelled = true;
            prefix_cache.reset();
            release_global_kv_pages(0);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return st;
        }
        const int step = plan.step(pos, n_prompt, chunk_cap);
        bool is_last = (pos + step == n_prompt);
        if (!prepare_global_write_range(0, pos, step)) {
            std::fprintf(stderr, "[zako-gemma4] OOM allocating global KV pages (pos=%d step=%d)\n", pos, step);
            prefix_cache.reset();
            release_global_kv_pages(0);
            return st;
        }
        forward_chunk(prompt_ids.data() + pos, step, pos, is_last, false);
        pos += step;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (cache) {
        cache->commit_prefill(prompt_ids.data(), reuse_len, n_prompt);
        dedup_or_register_cow_prefix_pages(0, prompt_ids.data(), n_prompt);
    }
    auto t_pf1 = std::chrono::steady_clock::now();
    double pf_sec = std::chrono::duration<double>(t_pf1 - t_pf0).count();
    st.pf_tps = (pf_sec > 1e-9) ? (static_cast<double>(n_prompt) / pf_sec) : 0.0;

    uint64_t rng = sp.seed ? sp.seed : 42ULL;
    std::unordered_map<int32_t, int> token_counts;
    std::vector<ProbCand> scratch_dist;
    auto t_dec0 = std::chrono::steady_clock::now();

    auto emit_tok = [&](int32_t tok, bool is_last_tok) {
        if (stream_protocol) {
            std::printf("T %d\n", tok);
            std::fflush(stdout);
        } else {
            std::printf("%d%s", tok, is_last_tok ? "\n" : ",");
        }
    };

    zako_grammar::JsonGrammarMask* active_grammar = nullptr;
    if (sp.has_grammar()) {
        if (ensure_vocab_loaded()) {
            single_grammar.reset(sp.grammar_mode, sp.schema_keys);
            active_grammar = &single_grammar;
        } else {
            std::fprintf(stderr, "[zako-gemma4] Warning: grammar requested but tokenizer vocab unavailable; running unconstrained\n");
        }
    }

    const bool use_spec = has_assistant && (active_grammar == nullptr) &&
                          (mode != "nospec" && mode != "NOSPEC") && (gamma > 0);

    int32_t next_tok = sample_token_with_grammar(sp, rng, token_counts, scratch_dist, active_grammar, 0);
    if (!use_spec) {
        for (int step = 0; step < max_new && pos < max_seq; ++step) {
            emit_tok(next_tok, (step + 1 >= max_new));
            token_counts[next_tok]++;
            st.generated++;

            if (active_grammar != nullptr) {
                active_grammar->advance(next_tok);
                if (active_grammar->is_done()) break;
            }
            if (stops.find(next_tok) != stops.end()) break;
            if (step + 1 >= max_new || pos + 1 >= max_seq) break;
            if (check_stdin_cancel(stream_protocol)) {
                st.cancelled = true;
                break;
            }

            if (!prepare_global_write_range(0, pos, 1)) {
                std::fprintf(stderr, "[zako-gemma4] OOM allocating global KV page at pos=%d\n", pos);
                break;
            }
            forward_decode_b1(next_tok, pos);
            if (cache) cache->append_token(next_tok);
            pos += 1;
            next_tok = sample_token_with_grammar(sp, rng, token_counts, scratch_dist, active_grammar, 0);
        }
        st.acc = 1.0;
    } else {
        const int max_g = std::min(gamma, logits_batch_cap - 1);
        const Gemma4SharedKVView sliding_kv = make_shared_kv_view(assistant.cfg.backbone_sliding_kv_layer);
        const Gemma4SharedKVView global_kv  = make_shared_kv_view(assistant.cfg.backbone_global_kv_layer);
        const float* h_backbone_ptr = d_h_norm;

        long total_drafted  = 0;
        long total_accepted = 0;
        long spec_rounds    = 0;
        double ema_acc      = 0.60;
        int  skip_rounds    = 0;

        std::vector<int32_t> verify_ids(1 + max_g);
        std::vector<int32_t> target_preds(1 + max_g);

        while (st.generated < max_new && pos < max_seq) {
            emit_tok(next_tok, (st.generated + 1 >= max_new));
            token_counts[next_tok]++;
            st.generated++;

            if (stops.find(next_tok) != stops.end()) break;
            if (st.generated >= max_new || pos + 1 >= max_seq) break;
            if (check_stdin_cancel(stream_protocol)) {
                st.cancelled = true;
                break;
            }

            int target_g = (spec_rounds >= 3 && ema_acc < 0.52) ? std::min(2, max_g) : max_g;
            int cur_gamma = std::min(target_g, std::min(max_new - st.generated, max_seq - pos - 1));
            if (skip_rounds > 0 || cur_gamma <= 0) {
                if (skip_rounds > 0) skip_rounds--;
                if (!prepare_global_write_range(0, pos, 1)) {
                    std::fprintf(stderr, "[zako-gemma4] OOM allocating global KV page at pos=%d\n", pos);
                    break;
                }
                forward_decode_b1(next_tok, pos);
                if (cache) cache->append_token(next_tok);
                pos += 1;
                next_tok = sample_token(sp, rng, token_counts, scratch_dist);
                h_backbone_ptr = d_h_norm;
                continue;
            }

            std::vector<int32_t> drafted = assistant.draft_tokens(
                next_tok, h_backbone_ptr, d_embed_tokens,
                sliding_kv, global_kv, pos, cur_gamma, stream);
            int d_len = static_cast<int>(drafted.size());
            total_drafted += d_len;
            spec_rounds++;

            verify_ids[0] = next_tok;
            for (int k = 0; k < d_len; ++k) {
                verify_ids[1 + k] = drafted[k];
            }
            int B = 1 + d_len;
            if (!prepare_global_write_range(0, pos, B)) {
                std::fprintf(stderr, "[zako-gemma4] OOM allocating global KV pages at pos=%d B=%d\n", pos, B);
                break;
            }
            forward_verify_batch(verify_ids.data(), B, pos);

            int n_acc = 0;
            bool hit_stop = false;
            if (sp.is_greedy()) {
                apply_gpu_penalties_and_suppress(d_logits, B, sp, token_counts, nullptr);
                argmax_batch(B, target_preds.data());
                for (int k = 0; k < d_len; ++k) {
                    if (drafted[k] == target_preds[k]) {
                        n_acc++;
                        emit_tok(drafted[k], (st.generated + 1 >= max_new));
                        token_counts[drafted[k]]++;
                        st.generated++;
                        if (stops.find(drafted[k]) != stops.end() || st.generated >= max_new) {
                            hit_stop = true;
                            break;
                        }
                    } else {
                        break;
                    }
                }
                next_tok = target_preds[n_acc];
            } else {
                // Lossless speculative rejection sampling over filtered (top_k/top_p/min_p/penalty) target dist
                const bool use_gpu_topk = can_use_gpu_topk(sp);
                if (use_gpu_topk) {
                    apply_gpu_penalties_and_suppress(d_logits, B, sp, token_counts, drafted.data());
                    run_gpu_topk_batch(B, sp.top_k);
                } else {
                    if (static_cast<int>(h_logits.size()) < B * cfg.vocab_size) {
                        h_logits.resize(static_cast<size_t>(B) * cfg.vocab_size);
                    }
                    CUDA_CHECK(cudaMemcpyAsync(
                        h_logits.data(), d_logits,
                        static_cast<size_t>(B) * cfg.vocab_size * sizeof(float),
                        cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                }

                int32_t bonus_or_resamp = 0;
                for (int k = 0; k <= d_len; ++k) {
                    if (use_gpu_topk) {
                        const int64_t off = static_cast<int64_t>(k) * sp.top_k;
                        build_dist_from_sorted_topk(
                            h_topk_vals.data() + off, h_topk_idxs.data() + off,
                            sp.top_k, sp, scratch_dist);
                    } else {
                        float* row = h_logits.data() + static_cast<int64_t>(k) * cfg.vocab_size;
                        build_filtered_dist(row, cfg.vocab_size, sp, token_counts, scratch_dist);
                    }
                    if (k == d_len) {
                        bonus_or_resamp = sample_from_dist(scratch_dist, rng);
                        break;
                    }
                    int32_t d_tok = drafted[k];
                    double p_d = 0.0;
                    int d_idx = -1;
                    for (int ci = 0; ci < static_cast<int>(scratch_dist.size()); ++ci) {
                        if (scratch_dist[ci].id == d_tok) {
                            p_d = static_cast<double>(scratch_dist[ci].val);
                            d_idx = ci;
                            break;
                        }
                    }
                    if (p_d > 0.0 && next_rand01(rng) < p_d) {
                        n_acc++;
                        emit_tok(d_tok, (st.generated + 1 >= max_new));
                        token_counts[d_tok]++;
                        st.generated++;
                        if (stops.find(d_tok) != stops.end() || st.generated >= max_new) {
                            hit_stop = true;
                            break;
                        }
                    } else {
                        // Reject: sample from normalized (p_target - one_hot(d_tok))_+
                        double rem_sum = 1.0 - p_d;
                        if (d_idx >= 0) scratch_dist[d_idx].val = 0.0f;
                        if (rem_sum <= 1e-9) {
                            bonus_or_resamp = d_tok;
                        } else {
                            double target = next_rand01(rng) * rem_sum;
                            double cdf = 0.0;
                            bonus_or_resamp = scratch_dist.back().id;
                            for (const auto& c : scratch_dist) {
                                cdf += static_cast<double>(c.val);
                                if (cdf >= target) { bonus_or_resamp = c.id; break; }
                            }
                        }
                        break;
                    }
                }
                next_tok = bonus_or_resamp;
            }

            total_accepted += n_acc;
            if (d_len > 0) {
                double r_acc = static_cast<double>(n_acc) / static_cast<double>(d_len);
                ema_acc = 0.65 * ema_acc + 0.35 * r_acc;
                if (spec_rounds >= 3 && ema_acc < 0.44) {
                    skip_rounds = 6;
                }
            }
            if (cache) cache->append_verified(verify_ids.data(), 1 + n_acc, B);
            pos += 1 + n_acc;

            if (hit_stop || pos >= max_seq) break;

            h_backbone_ptr = d_h_norm + static_cast<int64_t>(n_acc) * cfg.hidden_size;
        }

        st.acc        = (total_drafted > 0) ? (static_cast<double>(total_accepted) / static_cast<double>(total_drafted)) : 1.0;
        st.avg_accept = (spec_rounds > 0)   ? (static_cast<double>(total_accepted) / static_cast<double>(spec_rounds))   : 0.0;
    }

    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_sec = std::chrono::duration<double>(t_dec1 - t_dec0).count();
    st.dec_tps = (dec_sec > 1e-9 && st.generated > 0)
        ? (static_cast<double>(st.generated) / dec_sec)
        : 0.0;
    return st;
}

// ============================================================================
// Wave 2C: Batched Sampling over B Logit Rows (1 cudaStreamSynchronize / step)
// ============================================================================

struct BatchSampleSlotRef {
    const Gemma4Engine::SamplingParams*     sp           = nullptr;
    uint64_t*                               rng          = nullptr;
    const std::unordered_map<int32_t, int>* counts       = nullptr;
    std::vector<Gemma4Engine::ProbCand>*    scratch_dist = nullptr;
    zako_grammar::JsonGrammarMask*          grammar      = nullptr;
    int                                     mask_slot    = 0;
};

inline void sample_batch_slots(
    Gemma4Engine& eng,
    int B,
    float* d_logits_B,
    const BatchSampleSlotRef* slot_refs,
    int32_t* h_out_tokens)
{
    if (B <= 0) return;

    auto& ind = detail::batch_indirection(&eng);
    ind.ensure_sampling_buffers(eng, B);

    float*   d_am_vals   = ind.argmax_vals_ptr(eng, B);
    int32_t* d_am_idxs   = ind.argmax_idxs_ptr(eng, B);
    int32_t* d_am_out    = ind.argmax_out_ptr(eng, B);
    float*   d_tk_s1_v   = ind.topk_s1_vals_ptr(eng, B);
    int32_t* d_tk_s1_i   = ind.topk_s1_idxs_ptr(eng, B);
    float*   d_tk_out_v  = ind.topk_out_vals_ptr(eng, B);
    int32_t* d_tk_out_i  = ind.topk_out_idxs_ptr(eng, B);

    bool all_greedy = true;
    for (int b = 0; b < B; ++b) {
        const auto& ref = slot_refs[b];
        const bool has_g = (ref.grammar != nullptr && ref.grammar->mode() != zako_grammar::GrammarMode::NONE);
        if (has_g || !ref.sp->is_greedy() || ref.sp->has_penalties()) {
            all_greedy = false;
            break;
        }
    }

    // Fast path: all B slots greedy & unconstrained -> suppress + 2 kernel launches + 1 sync total
    if (all_greedy) {
        static const std::unordered_map<int32_t, int> kEmptyCounts;
        eng.apply_gpu_penalties_and_suppress(d_logits_B, B, *slot_refs[0].sp, kEmptyCounts, nullptr);
        dim3 g_blk(256, B);
        argmax_block_batch_kernel<<<g_blk, 256, 0, eng.stream>>>(
            d_logits_B, d_am_vals, d_am_idxs, B, eng.cfg.vocab_size);
        argmax_final_batch_kernel<<<B, 256, 0, eng.stream>>>(
            d_am_vals, d_am_idxs, d_am_out, B, 256);
        CUDA_CHECK(cudaMemcpyAsync(
            h_out_tokens, d_am_out, static_cast<size_t>(B) * sizeof(int32_t),
            cudaMemcpyDeviceToHost, eng.stream));
        CUDA_CHECK(cudaStreamSynchronize(eng.stream));
        return;
    }

    // General path: enqueue all non-grammar slots on GPU, perform 1 sync, finish CPU sampling.
    // Grammar-constrained slots fall back cleanly to sample_token_with_grammar.
    enum class SlotSampleMode : uint8_t { GREEDY, GPU_TOPK, FULL_LOGITS, GRAMMAR };
    std::vector<SlotSampleMode> modes(static_cast<size_t>(B), SlotSampleMode::GREEDY);
    std::vector<int> full_row_idx(static_cast<size_t>(B), -1);

    bool any_greedy   = false;
    bool any_gpu_topk = false;
    int  full_count   = 0;

    for (int b = 0; b < B; ++b) {
        const auto& ref = slot_refs[b];
        const bool has_g = (ref.grammar != nullptr && ref.grammar->mode() != zako_grammar::GrammarMode::NONE);
        if (has_g) {
            modes[static_cast<size_t>(b)] = SlotSampleMode::GRAMMAR;
        } else if (ref.sp->is_greedy()) {
            modes[static_cast<size_t>(b)] = SlotSampleMode::GREEDY;
            any_greedy = true;
        } else if (eng.can_use_gpu_topk(*ref.sp)) {
            modes[static_cast<size_t>(b)] = SlotSampleMode::GPU_TOPK;
            any_gpu_topk = true;
        } else {
            modes[static_cast<size_t>(b)] = SlotSampleMode::FULL_LOGITS;
            full_row_idx[static_cast<size_t>(b)] = full_count++;
        }
    }

    if (full_count > 0) {
        const size_t need = static_cast<size_t>(full_count) * static_cast<size_t>(eng.cfg.vocab_size);
        if (eng.h_logits.size() < need) {
            eng.h_logits.resize(need);
        }
    }

    const size_t tk_stride = static_cast<size_t>(kTopKMax);
    if (B > eng.h_sample_pin_cap) {
        if (eng.h_am_pinned) cudaFreeHost(eng.h_am_pinned);
        if (eng.h_topk_vals_pinned) cudaFreeHost(eng.h_topk_vals_pinned);
        if (eng.h_topk_idxs_pinned) cudaFreeHost(eng.h_topk_idxs_pinned);
        const int new_cap = std::max(B, 32);
        CUDA_CHECK(cudaHostAlloc(&eng.h_am_pinned, static_cast<size_t>(new_cap) * sizeof(int32_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&eng.h_topk_vals_pinned, static_cast<size_t>(new_cap) * tk_stride * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&eng.h_topk_idxs_pinned, static_cast<size_t>(new_cap) * tk_stride * sizeof(int32_t), cudaHostAllocDefault));
        eng.h_sample_pin_cap = new_cap;
    }
    int32_t* h_am = eng.h_am_pinned;

    // Phase A: enqueue all GPU work for non-grammar slots without syncing
    for (int b = 0; b < B; ++b) {
        float* d_row = d_logits_B + static_cast<int64_t>(b) * eng.cfg.vocab_size;
        switch (modes[static_cast<size_t>(b)]) {
            case SlotSampleMode::GREEDY: {
                eng.apply_gpu_penalties_and_suppress(
                    d_row, 1, *slot_refs[b].sp, *slot_refs[b].counts, nullptr);
                argmax_block_kernel<<<256, 256, 0, eng.stream>>>(
                    d_row,
                    d_am_vals + static_cast<int64_t>(b) * 256,
                    d_am_idxs + static_cast<int64_t>(b) * 256,
                    eng.cfg.vocab_size);
                argmax_final_kernel<<<1, 256, 0, eng.stream>>>(
                    d_am_vals + static_cast<int64_t>(b) * 256,
                    d_am_idxs + static_cast<int64_t>(b) * 256,
                    d_am_out + b,
                    256);
                break;
            }
            case SlotSampleMode::GPU_TOPK: {
                eng.apply_gpu_penalties_and_suppress(
                    d_row, 1, *slot_refs[b].sp, *slot_refs[b].counts, nullptr);
                const int K = slot_refs[b].sp->top_k;
                const int64_t s1_off  = static_cast<int64_t>(b) * kTopKBlocks * kTopKMax;
                const int64_t out_off = static_cast<int64_t>(b) * kTopKMax;
                dim3 g1(kTopKBlocks, 1);
                topk64_stage1_kernel<<<g1, 256, 0, eng.stream>>>(
                    d_row, d_tk_s1_v + s1_off, d_tk_s1_i + s1_off, eng.cfg.vocab_size, K);
                topk64_stage2_kernel<<<1, 256, 0, eng.stream>>>(
                    d_tk_s1_v + s1_off, d_tk_s1_i + s1_off,
                    d_tk_out_v + out_off, d_tk_out_i + out_off, K);
                break;
            }
            case SlotSampleMode::FULL_LOGITS: {
                const int r = full_row_idx[static_cast<size_t>(b)];
                CUDA_CHECK(cudaMemcpyAsync(
                    eng.h_logits.data() + static_cast<int64_t>(r) * eng.cfg.vocab_size,
                    d_row,
                    static_cast<size_t>(eng.cfg.vocab_size) * sizeof(float),
                    cudaMemcpyDeviceToHost, eng.stream));
                break;
            }
            case SlotSampleMode::GRAMMAR:
                break;
        }
    }

    if (any_greedy) {
        CUDA_CHECK(cudaMemcpyAsync(
            h_am, d_am_out, static_cast<size_t>(B) * sizeof(int32_t),
            cudaMemcpyDeviceToHost, eng.stream));
    }
    if (any_gpu_topk) {
        const size_t tk_total = static_cast<size_t>(B) * tk_stride;
        CUDA_CHECK(cudaMemcpyAsync(
            eng.h_topk_vals_pinned, d_tk_out_v, tk_total * sizeof(float),
            cudaMemcpyDeviceToHost, eng.stream));
        CUDA_CHECK(cudaMemcpyAsync(
            eng.h_topk_idxs_pinned, d_tk_out_i, tk_total * sizeof(int32_t),
            cudaMemcpyDeviceToHost, eng.stream));
    }

    // Single host-device sync for all non-grammar slots in this decode step
    if (any_greedy || any_gpu_topk || full_count > 0) {
        CUDA_CHECK(cudaStreamSynchronize(eng.stream));
    }

    // Phase B: CPU filtering & sampling for non-grammar slots
    for (int b = 0; b < B; ++b) {
        const auto& ref = slot_refs[b];
        switch (modes[static_cast<size_t>(b)]) {
            case SlotSampleMode::GREEDY:
                h_out_tokens[b] = h_am[static_cast<size_t>(b)];
                break;
            case SlotSampleMode::GPU_TOPK: {
                const int64_t out_off = static_cast<int64_t>(b) * kTopKMax;
                eng.build_dist_from_sorted_topk(
                    eng.h_topk_vals.data() + out_off,
                    eng.h_topk_idxs.data() + out_off,
                    ref.sp->top_k, *ref.sp, *ref.scratch_dist);
                h_out_tokens[b] = eng.sample_from_dist(*ref.scratch_dist, *ref.rng);
                break;
            }
            case SlotSampleMode::FULL_LOGITS: {
                const int r = full_row_idx[static_cast<size_t>(b)];
                float* row = eng.h_logits.data() + static_cast<int64_t>(r) * eng.cfg.vocab_size;
                eng.build_filtered_dist(row, eng.cfg.vocab_size, *ref.sp, *ref.counts, *ref.scratch_dist);
                h_out_tokens[b] = eng.sample_from_dist(*ref.scratch_dist, *ref.rng);
                break;
            }
            case SlotSampleMode::GRAMMAR:
                break;
        }
    }

    // Phase C: Per-slot fallback for active grammar-constrained slots only
    for (int b = 0; b < B; ++b) {
        if (modes[static_cast<size_t>(b)] != SlotSampleMode::GRAMMAR) continue;
        const auto& ref = slot_refs[b];
        const float* d_row = d_logits_B + static_cast<int64_t>(b) * eng.cfg.vocab_size;
        if (d_row != eng.d_logits) {
            CUDA_CHECK(cudaMemcpyAsync(
                eng.d_logits, d_row,
                static_cast<size_t>(eng.cfg.vocab_size) * sizeof(float),
                cudaMemcpyDeviceToDevice, eng.stream));
        }
        h_out_tokens[b] = eng.sample_token_with_grammar(
            *ref.sp, *ref.rng, *ref.counts, *ref.scratch_dist, ref.grammar, ref.mask_slot);
    }
}

inline void compute_logits_logprobs(
    Gemma4Engine& eng,
    const float* d_logits_row,
    int32_t chosen,
    uint8_t n_top,
    zako_ipc::ZkipUdsClient::TokLogprobEntry& out
) {
    out.logprob = 0.0f;
    out.n_top = 0;
    const int V = eng.cfg.vocab_size;
    if (!d_logits_row || chosen < 0 || chosen >= V) return;
    if (static_cast<int>(eng.h_logits.size()) < V) {
        eng.h_logits.resize(static_cast<size_t>(V));
    }
    CUDA_CHECK(cudaMemcpyAsync(
        eng.h_logits.data(), d_logits_row,
        static_cast<size_t>(V) * sizeof(float),
        cudaMemcpyDeviceToHost, eng.stream));
    CUDA_CHECK(cudaStreamSynchronize(eng.stream));
    const float* h = eng.h_logits.data();
    float max_v = h[0];
    for (int i = 1; i < V; ++i) {
        if (h[i] > max_v) max_v = h[i];
    }
    double sum_exp = 0.0;
    for (int i = 0; i < V; ++i) {
        sum_exp += std::exp(static_cast<double>(h[i]) - static_cast<double>(max_v));
    }
    const double lse = static_cast<double>(max_v) + std::log(std::max(1e-30, sum_exp));
    out.logprob = static_cast<float>(static_cast<double>(h[chosen]) - lse);
    const uint8_t k = n_top > zako_ipc::MAX_TOP_LOGPROBS ? zako_ipc::MAX_TOP_LOGPROBS : n_top;
    out.n_top = k;
    if (k > 0) {
        float top_v[zako_ipc::MAX_TOP_LOGPROBS];
        uint32_t top_i[zako_ipc::MAX_TOP_LOGPROBS];
        for (uint8_t j = 0; j < k; ++j) { top_v[j] = -1e30f; top_i[j] = 0u; }
        for (int i = 0; i < V; ++i) {
            float v = h[i];
            if (v > top_v[k - 1]) {
                int pos = static_cast<int>(k) - 1;
                while (pos > 0 && v > top_v[pos - 1]) {
                    top_v[pos] = top_v[pos - 1];
                    top_i[pos] = top_i[pos - 1];
                    --pos;
                }
                top_v[pos] = v;
                top_i[pos] = static_cast<uint32_t>(i);
            }
        }
        for (uint8_t j = 0; j < k; ++j) {
            out.top_ids[j] = top_i[j];
            out.top_lps[j] = static_cast<float>(static_cast<double>(top_v[j]) - lse);
        }
    }
}

} // namespace gemma4
