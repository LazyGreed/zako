#pragma once
// BlackwellLAMQEngine member module: DFlash2 & n-gram speculative decoding, spec CUDA graphs, and rollback self-test.

    void commit_verify_body(int n_acc, const int* d_base_pos) {
        if (dflash.enabled) {
            // Wave 15A: Overlap DFlash2 ctx commit on stream2 behind PLE + 30 GDN commit kernels on stream!
            CUDA_CHECK(cudaEventRecord(ev1, stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream2, ev1, 0));
            dflash.commit_ctx(n_acc, d_base_pos, 0, stream2, 0);
            CUDA_CHECK(cudaEventRecord(ev2, stream2));
        }
        qwen4_ple_conv_commit_sm120_kernel<<<(CH + 255) / 256, 256, 0, stream>>>(
            cache.ple_conv, d_ver_ple_gv_norm, n_acc, CH);
        for (int li = 0; li < 40; ++li) {
            if (layers[li].is_full_attn) continue;
            int gi = gdn_idx_of[li];
            const LayerGPU& L = layers[li];
            qwen4_gdn_conv1d_commit_sm120_kernel<<<(CH + 255) / 256, 256, 0, stream>>>(
                cache.gdn_conv[li], d_ver_gdn_qkv[gi], n_acc, CH);
            qwen4_gdn_recurrence_reg_commit_sm120_kernel<<<dim3(4, 32), 128, 0, stream>>>(
                d_ver_gdn_conv[gi],
                d_ver_gdn_ab[gi] + (size_t)MAX_VERIFY_T * 32,
                d_ver_gdn_ab[gi],
                L.d_A_exp_neg, L.d_dt_bias, cache.gdn_rec[li], n_acc);
        }
        if (dflash.enabled) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, ev2, 0));
        }
    }

    void capture_spec_graphs() {
        if (spec_graphs_ready) return;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto cap = [&](auto fn) -> cudaGraphExec_t {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ex = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            fn();
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            CUDA_CHECK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            return ex;
        };

        // 0. Verify T=4 graph
        graph_ver_t4 = cap([&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)4 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)4 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)4 * 4, cudaMemcpyHostToDevice, stream));
            run_body(4, 0, d_pos_t1, true, true);
            CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, (size_t)4 * 4, cudaMemcpyDeviceToHost, stream));
        });

        // 1. Verify T=8 graph
        graph_ver_t8 = cap([&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)8 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)8 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)8 * 4, cudaMemcpyHostToDevice, stream));
            run_body(8, 0, d_pos_t1, true, true);
            CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, (size_t)8 * 4, cudaMemcpyDeviceToHost, stream));
        });

        // 1b. Verify T=12 graph (Wave 15A: 2-hop chained DFlash2 & fused suffix+DFlash2!)
        graph_ver_t12 = cap([&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)12 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)12 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)12 * 4, cudaMemcpyHostToDevice, stream));
            run_body(12, 0, d_pos_t1, true, true);
            CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, (size_t)12 * 4, cudaMemcpyDeviceToHost, stream));
        });

        // 2. Verify T=16 graph
        graph_ver_t16 = cap([&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)16 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)16 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)16 * 4, cudaMemcpyHostToDevice, stream));
            run_body(16, 0, d_pos_t1, true, true);
            CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, (size_t)16 * 4, cudaMemcpyDeviceToHost, stream));
        });

        // 2b-2d. Skip capturing unused T=32/64/128 verify graphs when MAX_VERIFY_T <= 16 (saves ~70 MiB VRAM!)
        if constexpr (MAX_VERIFY_T >= 32) {
            graph_ver_t32 = cap([&]() {
                CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)32 * H * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)32 * H * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)32 * 4, cudaMemcpyHostToDevice, stream));
                run_body(32, 0, d_pos_t1, true, true);
                CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, (size_t)32 * 4, cudaMemcpyDeviceToHost, stream));
            });
        }
        if constexpr (MAX_VERIFY_T >= 64) {
            graph_ver_t64 = cap([&]() {
                CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)64 * H * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)64 * H * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)64 * 4, cudaMemcpyHostToDevice, stream));
                run_body(64, 0, d_pos_t1, true, true);
                CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, (size_t)64 * 4, cudaMemcpyDeviceToHost, stream));
            });
        }
        if constexpr (MAX_VERIFY_T >= 128) {
            graph_ver_t128 = cap([&]() {
                CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)128 * H * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)128 * H * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)128 * 4, cudaMemcpyHostToDevice, stream));
                run_body(128, 0, d_pos_t1, true, true);
                CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, (size_t)128 * 4, cudaMemcpyDeviceToHost, stream));
            });
        }

        // 3. DFlash2 Greedy Draft graphs (Wave 15A: fused L2-hot tile Top-16, zero d_logits traffic, pos_offset support!)
        if (dflash.enabled) {
            auto cap_df_greedy = [&](int n_draft) -> cudaGraphExec_t {
                return cap([&]() {
                    CUDA_CHECK(cudaMemcpyAsync(dflash.d_anchor_emb, dflash.h_anchor_emb_pin, H * 2, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(dflash.d_anchor_tok, dflash.h_anchor_tok_pin, 8, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(dflash.d_ctx_len, dflash.h_ctx_len_pin, 4, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(dflash.d_pos_off, dflash.h_pos_off_pin, 4, cudaMemcpyHostToDevice, stream));
                    dflash.run_transformer(dflash.d_ctx_len, 0, stream, dflash.d_pos_off, 0, n_draft + 1);
                    static int df_lm_tc = std::getenv("ZAKO_TC_LM") ? (std::atoi(std::getenv("ZAKO_TC_LM")) <= 7) : 1;
                    if (df_lm_tc) {
                        run_lm_head_topk16_tc(dflash.d_xn + H, dflash.d_top16_v, dflash.d_top16_i, n_draft);
                        dflash.finish_draft_from_top16(n_draft, stream);
                    } else {
                        run_lm_head_batched(dflash.d_xn + H, d_logits, n_draft);
                        dflash.finish_draft(d_logits, VOCAB, stream, n_draft);
                    }
                    CUDA_CHECK(cudaMemcpyAsync(dflash.h_out_block_pin, dflash.d_out_block, 8 * 8, cudaMemcpyDeviceToHost, stream));
                });
            };
            graph_df_draft    = cap_df_greedy(7);
            graph_df_draft_n4 = cap_df_greedy(4);
            graph_df_draft_t4 = cap_df_greedy(3);
        }

        // 4. Commit graphs for n_acc = 1..16
        for (int n_acc = 1; n_acc <= MAX_COMMIT_GRAPH; ++n_acc) {
            graph_commit[n_acc - 1] = cap([&]() {
                CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, 4, cudaMemcpyHostToDevice, stream));
                commit_verify_body(n_acc, d_pos_t1);
            });
        }
        if constexpr (MAX_VERIFY_T >= 32) {
            graph_commit_32 = cap([&]() {
                CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, 4, cudaMemcpyHostToDevice, stream));
                commit_verify_body(32, d_pos_t1);
            });
        }
        if constexpr (MAX_VERIFY_T >= 64) {
            graph_commit_64 = cap([&]() {
                CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, 4, cudaMemcpyHostToDevice, stream));
                commit_verify_body(64, d_pos_t1);
            });
        }
        if constexpr (MAX_VERIFY_T >= 128) {
            graph_commit_128 = cap([&]() {
                CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, 4, cudaMemcpyHostToDevice, stream));
                commit_verify_body(128, d_pos_t1);
            });
        }
        spec_graphs_ready = true;
        fprintf(stderr, "[zako-lamq] Captured CUDA Graphs: T=8 verify, T=16 verify%s, commit[1..%d]\n",
                dflash.enabled ? ", DFlash2 draft" : "", MAX_COMMIT_GRAPH);
    }

    void capture_spec_sample_graphs() {
        if (spec_sample_graphs_ready) return;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto cap = [&](auto fn) -> cudaGraphExec_t {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ex = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            fn();
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            CUDA_CHECK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            return ex;
        };
        graph_ver_t4_logits = cap([&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)4 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)4 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)4 * 4, cudaMemcpyHostToDevice, stream));
            run_body(4, 0, d_pos_t1, true, true, false, /*need_logits=*/1);
        });
        graph_ver_t8_logits = cap([&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)8 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)8 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)8 * 4, cudaMemcpyHostToDevice, stream));
            run_body(8, 0, d_pos_t1, true, true, false, /*need_logits=*/1);
        });
        graph_ver_t4_topk32 = cap([&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)4 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)4 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)4 * 4, cudaMemcpyHostToDevice, stream));
            run_body(4, 0, d_pos_t1, true, true, false, /*need_logits=*/2);
            CUDA_CHECK(cudaMemcpyAsync(h_scand_v_pin, d_scand_v, (size_t)4 * 32 * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_scand_i_pin, d_scand_i, (size_t)4 * 32 * sizeof(int), cudaMemcpyDeviceToHost, stream));
        });
        graph_ver_t8_topk32 = cap([&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)8 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)8 * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)8 * 4, cudaMemcpyHostToDevice, stream));
            run_body(8, 0, d_pos_t1, true, true, false, /*need_logits=*/2);
            CUDA_CHECK(cudaMemcpyAsync(h_scand_v_pin, d_scand_v, (size_t)8 * 32 * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_scand_i_pin, d_scand_i, (size_t)8 * 32 * sizeof(int), cudaMemcpyDeviceToHost, stream));
        });
        spec_sample_graphs_ready = true;
        fprintf(stderr, "[zako-lamq] Captured Sampled CUDA Graphs: T=4/8 Top-32 & logits verify (DFlash2 reuses fused Top-16 graph)\n");
    }

    // O(1) Generation-Stamped 4-Gram Hash Index (eliminates O(N) linear scan at 256K ctx + 32K output!)
    struct NgramIndex {
        static constexpr int BUCKETS = 1 << 18; // 262,144 buckets (~2 MiB, O(1) generation reset)
        static constexpr int MASK = BUCKETS - 1;
        std::vector<int32_t> head_pos;
        std::vector<uint32_t> head_gen;
        std::vector<int32_t> prev;
        uint32_t gen = 1;

        NgramIndex() : head_pos(BUCKETS, -1), head_gen(BUCKETS, 0) {}

        static inline uint32_t hash4(int64_t g0, int64_t g1, int64_t g2, int64_t g3) {
            uint64_t h = (uint64_t)g0 * 0x9e3779b97f4a7c15ULL;
            h ^= (uint64_t)g1 * 0xbf58476d1ce4e5b9ULL;
            h = (h ^ (h >> 30)) * 0x94d049bb133111ebULL;
            h ^= (uint64_t)g2 * 0x9e3779b97f4a7c15ULL;
            h = (h ^ (h >> 27)) * 0xbf58476d1ce4e5b9ULL;
            h ^= (uint64_t)g3;
            h ^= h >> 31;
            return (uint32_t)(h & MASK);
        }

        void reset_from(const std::vector<int64_t>& hist) {
            if (++gen == 0) {
                std::fill(head_gen.begin(), head_gen.end(), 0u);
                gen = 1;
            }
            prev.clear();
            prev.reserve(hist.size() + 4096);
            int n = (int)hist.size();
            for (int i = 0; i < n; ++i) {
                if (i >= 3) {
                    uint32_t b = hash4(hist[i - 3], hist[i - 2], hist[i - 1], hist[i]);
                    int32_t old = (head_gen[b] == gen) ? head_pos[b] : -1;
                    prev.push_back(old);
                    head_gen[b] = gen;
                    head_pos[b] = i;
                } else {
                    prev.push_back(-1);
                }
            }
        }

        inline void push(const std::vector<int64_t>& hist) {
            int i = (int)hist.size() - 1;
            if (i >= 3) {
                uint32_t b = hash4(hist[i - 3], hist[i - 2], hist[i - 1], hist[i]);
                int32_t old = (head_gen[b] == gen) ? head_pos[b] : -1;
                prev.push_back(old);
                head_gen[b] = gen;
                head_pos[b] = i;
            } else {
                prev.push_back(-1);
            }
        }
    } ngram_idx;

    // O(1) 4-gram Prompt Lookup with periodic/verbatim wrap (returns total block size 8..128, or 0 if no hit)
    static int lookup_ngram_draft(const std::vector<int64_t>& hist, const NgramIndex& idx, int64_t cur_tok, int64_t* out_draft, int max_T, int streak, int rem_new,
                                  int* out_ctx = nullptr, int* out_avail = nullptr, bool* out_periodic = nullptr) {
        int n = (int)hist.size();
        if (n < 8) return 0;
        int best_ctx = 0;
        int best_i = -1;
        int64_t g3 = hist[n - 1], g2 = hist[n - 2], g1 = hist[n - 3], g0 = hist[n - 4];
        uint32_t b = NgramIndex::hash4(g0, g1, g2, g3);
        int i = (idx.head_gen[b] == idx.gen) ? idx.head_pos[b] : -1;
        if (i == n - 1) i = idx.prev[i];
        int hops = 0;
        while (i >= 3 && hops < 64) {
            if (hist[i] == g3 && hist[i - 1] == g2 && hist[i - 2] == g1 && hist[i - 3] == g0) {
                int ctx = 4;
                int max_c = std::min(32, i + 1);
                while (ctx < max_c && hist[i - ctx] == hist[n - 1 - ctx]) ++ctx;
                if (ctx > best_ctx) {
                    best_ctx = ctx;
                    best_i = i;
                    if (best_ctx >= 24) break;
                }
            }
            i = idx.prev[i];
            ++hops;
        }
        if (best_i < 0) return 0;
        int avail = (n - 1) - best_i;
        if (avail <= 0) return 0;
        bool is_periodic = (best_ctx >= 6 && best_i + avail == n - 1);
        int target_T = 8;
        if (max_T >= 128 && best_ctx >= 6 && (avail >= 64 || is_periodic || streak >= 1) && rem_new >= 64) target_T = 128;
        else if (max_T >= 64 && best_ctx >= 6 && (avail >= 32 || is_periodic || streak >= 1) && rem_new >= 32) target_T = 64;
        else if (max_T >= 32 && best_ctx >= 5 && (avail >= 16 || is_periodic || streak >= 1) && rem_new >= 16) target_T = 32;
        else if (max_T >= 16 && (avail >= 11 || is_periodic || (avail >= 8 && streak >= 1)) && rem_new >= 10) target_T = 16;
        else if (max_T >= 12 && avail >= 8 && rem_new >= 8) target_T = 12;
        out_draft[0] = cur_tok;
        for (int k = 1; k < target_T; ++k) {
            out_draft[k] = (k <= avail) ? hist[best_i + k] : out_draft[k - avail];
        }
        if (out_ctx) *out_ctx = best_ctx;
        if (out_avail) *out_avail = avail;
        if (out_periodic) *out_periodic = is_periodic;
        return target_T;
    }

    struct SpecStats {
        int steps = 0;
        int total_emitted = 0;
        int lookup_hits = 0;
        int dflash_steps = 0;
        int ar_steps = 0;
        double draft_ms = 0.0;
        double emb_ms = 0.0;
        double verify_ms = 0.0;
        double commit_ms = 0.0;
        double ar_ms = 0.0;
        double adapt_ms = 0.0;
    };

    void run_spec_decode(
        const std::vector<int64_t>& prompt_ids,
        int first_tok, int n_gen,
        const std::string& spec_mode,
        const SamplingParams& sp,
        std::unordered_map<int, int>& token_counts,
        std::mt19937_64& rng,
        const std::vector<int>& stop_ids,
        std::vector<int>& out,
        SpecStats& st,
        std::function<void(const int*, int)> on_tokens = nullptr,
        bool force_structured = false,
        std::function<bool()> cancel_cb = nullptr
    ) {
        if (!spec_graphs_ready) capture_spec_graphs();
        if (!graph_ready) capture_decode_graph();
        if (!sp.is_greedy_unpenalized() && !spec_sample_graphs_ready) capture_spec_sample_graphs();
        auto is_stop = [&](int t) {
            if (!stop_ids.empty()) {
                for (int sid : stop_ids) if (t == sid) return true;
                return false;
            }
            return sp.stop_on_eos && (t == 248046 || t == 248044 || t == 151645 || t == 151643);
        };

        std::vector<int64_t> hist = prompt_ids;
        hist.push_back(first_tok);
        if (spec_mode == "hybrid" || spec_mode == "lookup") ngram_idx.reset_from(hist);
        int cur_tok = first_tok;
        bool use_lookup = (spec_mode == "hybrid" || spec_mode == "lookup");
        bool use_dflash = (spec_mode == "hybrid" || spec_mode == "dflash2") && dflash.enabled;
        bool need_sample = !sp.is_greedy_unpenalized();
        bool in_think = sp.detect_in_think_from_prompt(prompt_ids);
        int think_tokens_generated = 0;
        {
            int64_t ftok64 = first_tok;
            sp.apply_think_budget(in_think, think_tokens_generated, ftok64);
        }
        const float filter_temp = (sp.think_temperature >= 0.0f)
            ? std::max(sp.temperature, sp.think_temperature)
            : sp.temperature;
        int64_t draft[MAX_VERIFY_T];
        int lookup_streak = 0;
        int ar_probe_fail_streak = 0;
        int prev_df_acc = 0;
        bool commit_pending = false;
        bool spec_adapted = false;
        static int env_chain_t = std::getenv("ZAKO_CHAIN_T") ? std::atoi(std::getenv("ZAKO_CHAIN_T")) : 8; // 8=default(1-hop+T16 lookup), 12=max12, 16=max16
        static int env_fuse_ngram = std::getenv("ZAKO_FUSE_NGRAM") ? std::atoi(std::getenv("ZAKO_FUSE_NGRAM")) : 1;
        bw_contract::AdaptiveSpecCostModel cost_model;
        if (!need_sample && env_chain_t != 8) {
            const int cw4[4] = {4, 8, 12, 16};
            const int cw3[3] = {4, 8, 12};
            if (env_chain_t == 12) {
                cost_model.init_for_profile(bw_contract::HardwareProfile::rtx5070ti_16gb(), /*is_lamq=*/true, /*sampled=*/false, cw3, 3);
            } else {
                cost_model.init_for_profile(bw_contract::HardwareProfile::rtx5070ti_16gb(), /*is_lamq=*/true, /*sampled=*/false, cw4, 4);
            }
        } else {
            cost_model.init_for_profile(bw_contract::HardwareProfile::rtx5070ti_16gb(), /*is_lamq=*/true, /*sampled=*/need_sample);
        }
        {
            int si = need_sample ? 1 : 0;
            double vram_frac = (double)total_experts_vram / std::max(1, total_experts_vram + total_experts_uva);
            float uva_excess = (float)std::max(0.0, 0.95 - vram_frac);
            // Context-length adjustment for FA/KV scan latency (including >16K UVA KV spill).
            float ctx_ar_add = std::min(7.0f, (float)std::max(0, cache.seen_tokens - 2048) * 0.00011f);
            float kv_uva_add = (cache.seen_tokens > cache.kv_vram_cap)
                ? std::min(8.0f, (float)(cache.seen_tokens - cache.kv_vram_cap) * 0.00018f) : 0.0f;
            if (hw_lat_init[si]) {
                cost_model.ar_ms = hw_ar_ms[si] + ctx_ar_add + 0.5f * kv_uva_add;
                cost_model.df_ms[1] = hw_df8_ms[si] + ctx_ar_add + kv_uva_add;
                cost_model.df_ms[0] = std::max(hw_df4_ms[si] + ctx_ar_add + 0.7f * kv_uva_add, cost_model.df_ms[1] * 0.82f);
                if (cost_model.num_widths >= 3) {
                    cost_model.df_ms[2] = (hw_df12_ms[si] > 1.0f ? hw_df12_ms[si] : hw_df8_ms[si] * 1.24f) + ctx_ar_add + 1.2f * kv_uva_add;
                }
                if (cost_model.num_widths >= 4) {
                    cost_model.df_ms[3] = (hw_df16_ms[si] > 1.0f ? hw_df16_ms[si] : hw_df8_ms[si] * 1.42f) + ctx_ar_add + 1.4f * kv_uva_add;
                }
                cost_model.lookup_ms_base = hw_lkp_base_ms[si] + ctx_ar_add + kv_uva_add;
            } else if (need_sample) {
                // Sampled decode uses CUDA-Graph AR (~12-13ms); do not inflate ar_ms prior or low-accept spec will never cut off.
                cost_model.ar_ms = 12.5f + ctx_ar_add + 0.5f * kv_uva_add;
                cost_model.df_ms[1] = cost_model.df_ms[1] * 0.88f + ctx_ar_add + kv_uva_add;
                cost_model.df_ms[0] = std::max(cost_model.df_ms[0] * 0.88f + ctx_ar_add + 0.7f * kv_uva_add, cost_model.df_ms[1] * 0.84f);
            } else if (uva_excess > 0.05f) {
                cost_model.ar_ms = cost_model.ar_ms * (1.0f + 0.70f * uva_excess) + ctx_ar_add;
                cost_model.df_ms[1] = cost_model.df_ms[1] * 0.88f * (1.0f + 1.10f * uva_excess) + ctx_ar_add;
                cost_model.df_ms[0] = std::max(cost_model.df_ms[0] * 0.88f * (1.0f + 1.50f * uva_excess) + ctx_ar_add, cost_model.df_ms[1] * 0.82f);
                if (cost_model.num_widths >= 3) cost_model.df_ms[2] = cost_model.df_ms[1] * 1.24f;
                if (cost_model.num_widths >= 4) cost_model.df_ms[3] = cost_model.df_ms[1] * 1.42f;
            } else {
                cost_model.df_ms[1] = cost_model.df_ms[1] * 0.88f + ctx_ar_add;
                cost_model.df_ms[0] = std::max(cost_model.df_ms[0] * 0.88f + ctx_ar_add, cost_model.df_ms[1] * 0.82f);
                if (cost_model.num_widths >= 3) cost_model.df_ms[2] = cost_model.df_ms[1] * 1.24f;
                if (cost_model.num_widths >= 4) cost_model.df_ms[3] = cost_model.df_ms[1] * 1.42f;
            }
            if (need_sample) {
                // Wave 17: calibrated for fused Top-32 verify graph (~24-25ms) so sampled DFlash2 does not prematurely abort to AR.
                cost_model.ar_hysteresis = 0.96f;
                cost_model.ar_probe_interval = 6;
            } else {
                // Wave 14A: calibrated for faster T=8 verify + emb/PLE overlap so greedy does not prematurely abort to AR.
                cost_model.ar_hysteresis = 0.98f;
                cost_model.ar_probe_interval = 6;
            }
            float est_miss = (last_post_swap_miss_rate >= 0.0f)
                ? std::max(0.02f, std::min(0.95f, last_post_swap_miss_rate))
                : std::max(0.08f, (float)(1.0 - vram_frac) * 0.50f);
            cost_model.expert_miss_rate_ema = est_miss;
            cost_model.base_miss_rate = est_miss;
        }

        std::vector<CandProb> draft_dists[8];
        std::vector<CandProb> p_dist;
        std::vector<CandProb> resid;
        p_dist.reserve(256);
        resid.reserve(256);

        if (need_sample && (int)out.size() < n_gen && cache.seen_tokens < cache.max_seq && !is_stop(cur_tok) && (n_gen - (int)out.size()) >= 8) {
            auto tar0 = std::chrono::steady_clock::now();
            int nt = decode_step(cur_tok, sp, token_counts, rng, graph_ready, in_think);
            if (nt >= 0) {
                { int64_t nt64 = nt; sp.apply_think_budget(in_think, think_tokens_generated, nt64); nt = (int)nt64; }
                if (dflash.enabled) {
                    dflash.commit_ctx(1, d_pos_t1, 0, stream, 0);
                    dflash.ctx_len = cache.seen_tokens;
                    if (dump_dflash_fp) { int64_t ct = cur_tok; dump_dflash_tokens(&ct, 1, 0); }
                }
                double ar_step_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - tar0).count() * 1000.0;
                cost_model.ar_ms = std::max(1.0f, std::min(500.0f, (float)ar_step_ms));
                cost_model.ar_steps_total = 1;
                out.push_back(nt);
                hist.push_back(nt); if (use_lookup) ngram_idx.push(hist);
                token_counts[nt]++;
                if (on_tokens) on_tokens(&nt, 1);
                cur_tok = nt;
                st.steps++;
                st.total_emitted++;
                st.ar_steps++;
                st.ar_ms += ar_step_ms;
            }
        }

        while ((int)out.size() < n_gen && cache.seen_tokens < cache.max_seq) {
            if (is_stop(cur_tok)) break;
            if (cancel_cb && cancel_cb()) break;

            int rem_ctx = cache.max_seq - cache.seen_tokens;
            int max_T_allowed = std::min(need_sample ? 8 : MAX_VERIFY_T, rem_ctx);
            if (max_T_allowed < 4) {
                if (commit_pending) { CUDA_CHECK(cudaStreamSynchronize(stream)); commit_pending = false; }
                int nt = decode_step(cur_tok, sp, token_counts, rng, graph_ready, in_think);
                if (nt < 0) break;
                { int64_t nt64 = nt; sp.apply_think_budget(in_think, think_tokens_generated, nt64); nt = (int)nt64; }
                out.push_back(nt);
                hist.push_back(nt); if (use_lookup) ngram_idx.push(hist);
                token_counts[nt]++;
                if (on_tokens) on_tokens(&nt, 1);
                cur_tok = nt;
                st.steps++;
                st.total_emitted++;
                continue;
            }

            // 1. Draft block (cost-model-gated lookup / DFlash2 / NOSPEC_AR)
            auto td0 = std::chrono::steady_clock::now();
            const int rem_new = n_gen - (int)out.size();
            const bool structured_out = force_structured || (!out.empty() &&
                (out[0] == 90 || out[0] == 58 || out[0] == 4913 || out[0] == 517 || out[0] == 73594 || out[0] == 4754));
            int T = 0;
            bool used_lookup = false;
            bool draft_has_q = false;
            int emb_done_cnt = 0;
            int64_t ple_p1_ov = 0, ple_p2_ov = 0;
            int lookup_ctx = 0, lookup_avail = 0;
            bool lookup_periodic = false;
            int partial_ngram_L = 0;
            if (use_lookup) {
                T = lookup_ngram_draft(hist, ngram_idx, cur_tok, draft, max_T_allowed, lookup_streak, rem_new,
                                       &lookup_ctx, &lookup_avail, &lookup_periodic);
                if (T > max_T_allowed) T = 0;
                if (T > 0) {
                    // Wave 15A: Pure suffix/n-gram when full match (avail >= 7) or periodic; partial (2..6) fuses with DFlash2!
                    bool is_partial_for_fuse = (!need_sample && env_fuse_ngram && use_dflash &&
                                                !lookup_periodic && lookup_avail >= 2 && lookup_avail <= 6 &&
                                                lookup_ctx >= 4 && max_T_allowed >= 8);
                    if (is_partial_for_fuse) {
                        partial_ngram_L = lookup_avail;
                        T = 0;
                        used_lookup = false;
                    } else if (cost_model.allow_lookup(rem_new, (int)out.size(), lookup_ctx, lookup_avail, lookup_periodic, structured_out)) {
                        used_lookup = true;
                    } else {
                        T = 0;
                        used_lookup = false;
                    }
                }
            }
            bw_contract::SpecDecision step_dec = cost_model.select_step(
                rem_new,
                use_dflash && (max_T_allowed >= 4),
                /*allow_ar_fallback=*/true,
                used_lookup,
                T,
                (lookup_avail > 0) ? lookup_avail : T);

            if (step_dec.action == bw_contract::SpecAction::NOSPEC_AR) {
                if (commit_pending) { CUDA_CHECK(cudaStreamSynchronize(stream)); commit_pending = false; }
                T = 0;
                used_lookup = false;
                auto tar0 = std::chrono::steady_clock::now();
                int nt = decode_step(cur_tok, sp, token_counts, rng, graph_ready, in_think);
                if (nt < 0) break;
                { int64_t nt64 = nt; sp.apply_think_budget(in_think, think_tokens_generated, nt64); nt = (int)nt64; }
                if (dflash.enabled) {
                    dflash.commit_ctx(1, d_pos_t1, 0, stream, 0);
                    dflash.ctx_len = cache.seen_tokens;
                    if (dump_dflash_fp) { int64_t ct = cur_tok; dump_dflash_tokens(&ct, 1, 0); }
                }
                double ar_step_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - tar0).count() * 1000.0;
                cost_model.observe_ar((float)ar_step_ms);
                lookup_streak = 0;
                prev_df_acc = 0;
                out.push_back(nt);
                hist.push_back(nt); if (use_lookup) ngram_idx.push(hist);
                token_counts[nt]++;
                if (on_tokens) on_tokens(&nt, 1);
                cur_tok = nt;
                st.steps++;
                st.total_emitted++;
                st.ar_steps++;
                st.ar_ms += ar_step_ms;
                continue;
            } else if (step_dec.action == bw_contract::SpecAction::DFLASH2 && use_dflash && max_T_allowed >= 4) {
                T = 0;
                used_lookup = false;
                static int env_df_t = std::getenv("ZAKO_DF_T") ? std::atoi(std::getenv("ZAKO_DF_T")) : 0;
                if (!need_sample && partial_ngram_L >= 2 && env_df_t == 0) {
                    // Wave 15A (Lever 4A): Fused Suffix/N-gram (L tokens) + DFlash2 extension in ONE verify pass!
                    int L = partial_ngram_L;
                    int want_T = (env_chain_t >= 12 && max_T_allowed >= 12 && L >= 4 && rem_new >= 10) ? 12 : 8;
                    int need_df = want_T - 1 - L; // 1..7 tokens needed from DFlash2
                    int64_t anchor_ext = draft[L];
                    embed_cpu.lookup_bf16(&anchor_ext, 1, dflash.h_anchor_emb_pin);
                    *dflash.h_anchor_tok_pin = anchor_ext;
                    *dflash.h_ctx_len_pin = cache.seen_tokens;
                    *dflash.h_pos_off_pin = L;
                    cudaGraphExec_t dg = (need_df <= 3) ? graph_df_draft_t4 : ((need_df <= 4) ? graph_df_draft_n4 : graph_df_draft);
                    CUDA_CHECK(cudaGraphLaunch(dg, stream));
                    // Overlap CPU embed + PLE lookup for draft[0..L] while GPU runs DFlash2 extension!
                    ple_cpu.get_ctx(ple_p1_ov, ple_p2_ov);
                    ple_cpu.lookup_bf16_overlapped(draft, L + 1, h_ple_emb_pin, [&]() {
                        embed_cpu.lookup_bf16(draft, L + 1, h_x_emb_pin);
                    });
                    emb_done_cnt = L + 1;
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    commit_pending = false;
                    for (int k = 1; k <= need_df; ++k) draft[L + k] = dflash.h_out_block_pin[k];
                    T = want_T;
                    st.dflash_steps++;
                } else {
                    int want_T = 8;
                    if (env_df_t == 4 || env_df_t == 8 || env_df_t == 12 || env_df_t == 16) {
                        want_T = env_df_t;
                    } else if (need_sample) {
                        want_T = (step_dec.verify_width >= 8 && max_T_allowed >= 8) ? 8 : 4;
                    } else {
                        want_T = step_dec.verify_width;
                        // Confidence-gate 2-hop chained DFlash2 (T=12 or T=16): require high streak or high acceptance EMA!
                        if (want_T >= 12) {
                            bool conf_ok = (prev_df_acc >= 6) || (cost_model.p_accept_ema >= 0.85f);
                            if (!conf_ok || rem_new < 10 || env_chain_t == 8) want_T = 8;
                            else if (want_T >= 16 && (max_T_allowed < 16 || rem_new < 14 || env_chain_t == 12)) want_T = 12;
                        }
                    }
                    if (want_T > max_T_allowed) want_T = (max_T_allowed >= 8) ? 8 : 4;

                    int64_t anchor = cur_tok;
                    embed_cpu.lookup_bf16(&anchor, 1, h_x_emb_pin);
                    std::memcpy(dflash.h_anchor_emb_pin, h_x_emb_pin, (size_t)H * 2);
                    *dflash.h_anchor_tok_pin = anchor;
                    *dflash.h_ctx_len_pin = cache.seen_tokens;
                    *dflash.h_pos_off_pin = 0;

                    if (need_sample) {
                        int n_draft = want_T - 1;
                        static int df_lm_tc_s = std::getenv("ZAKO_TC_LM") ? (std::atoi(std::getenv("ZAKO_TC_LM")) <= 7) : 1;
                        const bool use_top16_draft = (df_lm_tc_s && !sp.has_penalties() && filter_temp > 1e-6f && (want_T == 4 || want_T == 8));
                        if (use_top16_draft) {
                            // Leviathan rejection sampling is exact for ANY proposal q(x): reuse 4.1ms fused L2-hot Top-16 DFlash2 graph!
                            CUDA_CHECK(cudaGraphLaunch((want_T == 4) ? graph_df_draft_t4 : graph_df_draft, stream));
                            CUDA_CHECK(cudaMemcpyAsync(h_scand_v_pin, dflash.d_top16_v, (size_t)n_draft * 16 * sizeof(float), cudaMemcpyDeviceToHost, stream));
                            CUDA_CHECK(cudaMemcpyAsync(h_scand_i_pin, dflash.d_top16_i, (size_t)n_draft * 16 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                        } else {
                            CUDA_CHECK(cudaMemcpyAsync(dflash.d_anchor_emb, dflash.h_anchor_emb_pin, H * 2, cudaMemcpyHostToDevice, stream));
                            CUDA_CHECK(cudaMemcpyAsync(dflash.d_anchor_tok, dflash.h_anchor_tok_pin, 8, cudaMemcpyHostToDevice, stream));
                            CUDA_CHECK(cudaMemcpyAsync(dflash.d_ctx_len, dflash.h_ctx_len_pin, 4, cudaMemcpyHostToDevice, stream));
                            CUDA_CHECK(cudaMemcpyAsync(dflash.d_pos_off, dflash.h_pos_off_pin, 4, cudaMemcpyHostToDevice, stream));
                            dflash.run_transformer(dflash.d_ctx_len, 0, stream, dflash.d_pos_off, 0);
                            run_lm_head_scatter_tc(dflash.d_xn + H, d_logits, nullptr, n_draft);
                            CUDA_CHECK(cudaMemcpyAsync(h_logits_spec_pin, d_logits, (size_t)n_draft * VOCAB * sizeof(float), cudaMemcpyDeviceToHost, stream));
                        }
                        ple_cpu.get_ctx(ple_p1_ov, ple_p2_ov);
                        ple_cpu.lookup_bf16(&anchor, 1, h_ple_emb_pin);
                        emb_done_cnt = 1;
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        commit_pending = false;
                        draft[0] = cur_tok;
                        if (use_top16_draft) {
                            const int64_t* top16_i64 = reinterpret_cast<const int64_t*>(h_scand_i_pin);
                            int top16_i32[16];
                            bool draft_in_think = in_think;
                            for (int k = 0; k < n_draft; ++k) {
                                int cnt = 0;
                                float top16_v[16];
                                for (int j = 0; j < 16; ++j) {
                                    int64_t tid = top16_i64[k * 16 + j];
                                    if (tid >= 0 && tid < VOCAB) {
                                        top16_v[cnt] = h_scand_v_pin[k * 16 + j];
                                        top16_i32[cnt] = (int)tid;
                                        cnt++;
                                    }
                                }
                                if (cnt > 0) {
                                    build_target_dist_from_cands(top16_v, top16_i32, cnt, sp, draft_dists[k], draft_in_think);
                                    draft[k + 1] = sample_from_dist(draft_dists[k], rng);
                                } else {
                                    draft[k + 1] = dflash.h_out_block_pin[k + 1];
                                    draft_dists[k].assign(1, {(int)draft[k + 1], 1.0});
                                }
                                sp.update_think_state(draft_in_think, draft[k + 1]);
                            }
                        } else {
                            auto draft_counts = token_counts;
                            bool draft_in_think = in_think;
                            for (int k = 0; k < n_draft; ++k) {
                                build_target_dist(h_logits_spec_pin + (size_t)k * VOCAB, sp, draft_counts, draft_dists[k], draft_in_think);
                                int dk = sample_from_dist(draft_dists[k], rng);
                                draft[k + 1] = dk;
                                draft_counts[dk]++;
                                sp.update_think_state(draft_in_think, dk);
                            }
                        }
                        draft_has_q = true;
                        T = want_T;
                    } else if (want_T <= 8) {
                        CUDA_CHECK(cudaGraphLaunch((want_T == 4) ? graph_df_draft_t4 : graph_df_draft, stream));
                        ple_cpu.get_ctx(ple_p1_ov, ple_p2_ov);
                        ple_cpu.lookup_bf16(&anchor, 1, h_ple_emb_pin);
                        emb_done_cnt = 1;
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        commit_pending = false;
                        for (int k = 0; k < want_T; ++k) draft[k] = dflash.h_out_block_pin[k];
                        T = want_T;
                    } else {
                        // Wave 15A (Lever 4B): 2-Hop Chained DFlash2 (T=12 or T=16) with CPU embed/PLE overlap during Hop 2!
                        CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream));
                        ple_cpu.get_ctx(ple_p1_ov, ple_p2_ov);
                        ple_cpu.lookup_bf16(&anchor, 1, h_ple_emb_pin);
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        commit_pending = false;
                        for (int k = 0; k < 8; ++k) draft[k] = dflash.h_out_block_pin[k];

                        // Hop 2 anchored at draft[7] with exact RoPE pos_offset = 7
                        int64_t anchor2 = draft[7];
                        embed_cpu.lookup_bf16(&anchor2, 1, dflash.h_anchor_emb_pin);
                        *dflash.h_anchor_tok_pin = anchor2;
                        *dflash.h_ctx_len_pin = cache.seen_tokens;
                        *dflash.h_pos_off_pin = 7;
                        CUDA_CHECK(cudaGraphLaunch((want_T == 12) ? graph_df_draft_n4 : graph_df_draft, stream));
                        // Overlap CPU embed + PLE lookup for draft[1..7] while GPU executes Hop 2!
                        ple_cpu.lookup_bf16_overlapped(draft + 1, 7, h_ple_emb_pin + H, [&]() {
                            embed_cpu.lookup_bf16(draft + 1, 7, h_x_emb_pin + H);
                        });
                        emb_done_cnt = 8;
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        if (want_T == 12) {
                            for (int k = 1; k <= 4; ++k) draft[7 + k] = dflash.h_out_block_pin[k];
                        } else {
                            for (int k = 1; k <= 7; ++k) draft[7 + k] = dflash.h_out_block_pin[k];
                            draft[15] = draft[14];
                        }
                        T = want_T;
                    }
                    st.dflash_steps++;
                }
            } else if (used_lookup && T > 0) {
                st.lookup_hits++;
            } else {
                if (commit_pending) { CUDA_CHECK(cudaStreamSynchronize(stream)); commit_pending = false; }
                T = 0;
                used_lookup = false;
                auto tar0 = std::chrono::steady_clock::now();
                int nt = decode_step(cur_tok, sp, token_counts, rng, graph_ready, in_think);
                if (nt < 0) break;
                { int64_t nt64 = nt; sp.apply_think_budget(in_think, think_tokens_generated, nt64); nt = (int)nt64; }
                if (dflash.enabled) {
                    dflash.commit_ctx(1, d_pos_t1, 0, stream, 0);
                    dflash.ctx_len = cache.seen_tokens;
                    if (dump_dflash_fp) { int64_t ct = cur_tok; dump_dflash_tokens(&ct, 1, 0); }
                }
                double ar_step_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - tar0).count() * 1000.0;
                cost_model.observe_ar((float)ar_step_ms);
                lookup_streak = 0;
                prev_df_acc = 0;
                out.push_back(nt);
                hist.push_back(nt); if (use_lookup) ngram_idx.push(hist);
                token_counts[nt]++;
                if (on_tokens) on_tokens(&nt, 1);
                cur_tok = nt;
                st.steps++;
                st.total_emitted++;
                st.ar_steps++;
                st.ar_ms += ar_step_ms;
                continue;
            }
            auto td1 = std::chrono::steady_clock::now();
            double step_draft_ms = std::chrono::duration<double>(td1 - td0).count() * 1000.0;
            st.draft_ms += step_draft_ms;

            // 2. Embed + PLE lookup for remaining draft tokens (save PLE ctx for exact rollback!)
            auto te0 = std::chrono::steady_clock::now();
            int64_t ple_p1 = 0, ple_p2 = 0;
            if (emb_done_cnt > 0) {
                ple_p1 = ple_p1_ov;
                ple_p2 = ple_p2_ov;
                if (T > emb_done_cnt) {
                    int rem_e = T - emb_done_cnt;
                    ple_cpu.lookup_bf16_overlapped(draft + emb_done_cnt, rem_e, h_ple_emb_pin + (size_t)emb_done_cnt * H, [&]() {
                        embed_cpu.lookup_bf16(draft + emb_done_cnt, rem_e, h_x_emb_pin + (size_t)emb_done_cnt * H);
                    });
                }
            } else {
                ple_cpu.get_ctx(ple_p1, ple_p2);
                ple_cpu.lookup_bf16_overlapped(draft, T, h_ple_emb_pin, [&]() {
                    embed_cpu.lookup_bf16(draft, T, h_x_emb_pin);
                });
            }
            if (commit_pending) { CUDA_CHECK(cudaStreamSynchronize(stream)); commit_pending = false; }
            for (int t = 0; t < T; ++t) h_pos_pin[t] = cache.seen_tokens + t;
            auto te1 = std::chrono::steady_clock::now();
            double step_emb_ms = std::chrono::duration<double>(te1 - te0).count() * 1000.0;
            st.emb_ms += step_emb_ms;

            // 3. CUDA-Graphed Batched Verify (greedy skips d_logits scatter; sampled uses need_logits=true)
            auto tv0 = std::chrono::steady_clock::now();
            static bool prof_ver_env = (std::getenv("ZAKO_PROF_VER") != nullptr);
            const bool gpu_topk32_ver = (apx_gpu_topk && need_sample && !sp.has_penalties() && sp.top_k > 0 && sp.top_k <= 32 &&
                                         spec_sample_graphs_ready && (T == 4 || T == 8));
            const bool gpu_topk64_ver = (!gpu_topk32_ver && need_sample && can_use_gpu_topk64(sp, filter_temp));
            if (need_sample) {
                if (gpu_topk32_ver) {
                    CUDA_CHECK(cudaGraphLaunch((T == 4) ? graph_ver_t4_topk32 : graph_ver_t8_topk32, stream));
                } else {
                    if (spec_sample_graphs_ready && (T == 4 || T == 8)) {
                        CUDA_CHECK(cudaGraphLaunch((T == 4) ? graph_ver_t4_logits : graph_ver_t8_logits, stream));
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)T * H * 2, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)T * H * 2, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)T * 4, cudaMemcpyHostToDevice, stream));
                        run_body(T, 0, d_pos_t1, true, true, false, /*need_logits=*/1);
                    }
                    const bool gpu_fast_ver = (apx_gpu_topk && !gpu_topk64_ver && !sp.has_penalties() && filter_temp > 1e-6f);
                    if (gpu_topk64_ver) {
                        run_gpu_topk64_batch(T, sp.top_k);
                    } else if (gpu_fast_ver) {
                        launch_filter_logits_gpu(T, filter_temp);
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(h_logits_spec_pin, d_logits, (size_t)T * VOCAB * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    }
                }
            } else if (prof_ver_env && (T == 4 || T == 8 || T == 12 || T == 16 || T == 64 || T == 128)) {
                CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)T * H * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)T * H * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, (size_t)T * 4, cudaMemcpyHostToDevice, stream));
                run_body(T, 0, d_pos_t1, true, true, true, /*need_logits=*/0);
                CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, (size_t)T * 4, cudaMemcpyDeviceToHost, stream));
            } else {
                cudaGraphExec_t vg = (T == 128) ? graph_ver_t128 : (T == 64) ? graph_ver_t64 : (T == 32) ? graph_ver_t32 : (T == 16) ? graph_ver_t16 : (T == 12) ? graph_ver_t12 : (T == 4) ? graph_ver_t4 : graph_ver_t8;
                CUDA_CHECK(cudaGraphLaunch(vg, stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            auto tv1 = std::chrono::steady_clock::now();
            double step_ver_ms = std::chrono::duration<double>(tv1 - tv0).count() * 1000.0;
            st.verify_ms += step_ver_ms;

            // 4. Acceptance (Exact Lossless Greedy OR Exact Leviathan Distribution-Preserving Rejection Sampling!)
            const bool step_in_think = in_think;
            int n_acc = 1;
            int next_tok = 0;
            if (!need_sample) {
                next_tok = h_out_tok_pin[0];
                while (n_acc < T && next_tok == (int)draft[n_acc]) {
                    next_tok = h_out_tok_pin[n_acc];
                    n_acc++;
                }
            } else {
                const bool gpu_fast_ver = (apx_gpu_topk && !gpu_topk32_ver && !gpu_topk64_ver && !sp.has_penalties() && filter_temp > 1e-6f);
                bool rejected = false;
                for (int t = 0; t < T - 1; ++t) {
                    if (gpu_topk32_ver) build_target_dist_from_cands(h_scand_v_pin + (size_t)t * 32, h_scand_i_pin + (size_t)t * 32, 32, sp, p_dist, in_think);
                    else if (gpu_topk64_ver) build_dist_from_sorted_topk(h_scand_v_pin + (size_t)t * sp.top_k, h_scand_i_pin + (size_t)t * sp.top_k, sp.top_k, sp, p_dist, in_think);
                    else if (gpu_fast_ver) build_dist_from_gpu_row(t, sp, token_counts, p_dist, in_think);
                    else build_target_dist(h_logits_spec_pin + (size_t)t * VOCAB, sp, token_counts, p_dist, in_think);
                    int x = (int)draft[t + 1];
                    double px = lookup_prob(p_dist, x);
                    double qx = draft_has_q ? lookup_prob(draft_dists[t], x) : 1.0;
                    double alpha = (qx > 0.0) ? std::min(1.0, px / qx) : 0.0;
                    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                    if (u < alpha) {
                        token_counts[x]++;
                        sp.update_think_state(in_think, x);
                        n_acc++;
                    } else {
                        resid.clear();
                        double rsum = 0.0;
                        for (const auto& cp : p_dist) {
                            double qy = draft_has_q ? lookup_prob(draft_dists[t], cp.id) : ((cp.id == x) ? 1.0 : 0.0);
                            double diff = cp.p - qy;
                            if (diff > 0.0) {
                                resid.push_back({cp.id, diff});
                                rsum += diff;
                            }
                        }
                        if (rsum > 1e-12) {
                            for (auto& rc : resid) rc.p /= rsum;
                            next_tok = sample_from_dist(resid, rng);
                        } else {
                            next_tok = x;
                        }
                        token_counts[next_tok]++;
                        sp.update_think_state(in_think, next_tok);
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    if (gpu_topk32_ver) build_target_dist_from_cands(h_scand_v_pin + (size_t)(T - 1) * 32, h_scand_i_pin + (size_t)(T - 1) * 32, 32, sp, p_dist, in_think);
                    else if (gpu_topk64_ver) build_dist_from_sorted_topk(h_scand_v_pin + (size_t)(T - 1) * sp.top_k, h_scand_i_pin + (size_t)(T - 1) * sp.top_k, sp.top_k, sp, p_dist, in_think);
                    else if (gpu_fast_ver) build_dist_from_gpu_row(T - 1, sp, token_counts, p_dist, in_think);
                    else build_target_dist(h_logits_spec_pin + (size_t)(T - 1) * VOCAB, sp, token_counts, p_dist, in_think);
                    next_tok = sample_from_dist(p_dist, rng);
                    token_counts[next_tok]++;
                    sp.update_think_state(in_think, next_tok);
                }
            }

            // 4b. Enforce thinking_token_budget before committing GPU state (never over-commit past forced </think>)
            {
                in_think = step_in_think;
                bool budget_forced = false;
                for (int k = 1; k < n_acc; ++k) {
                    int64_t tk64 = draft[k];
                    if (sp.apply_think_budget(in_think, think_tokens_generated, tk64)) {
                        if (need_sample) {
                            for (int j = k; j < n_acc; ++j) token_counts[(int)draft[j]]--;
                            token_counts[next_tok]--;
                            token_counts[(int)tk64]++;
                        }
                        next_tok = (int)tk64;
                        n_acc = k;
                        budget_forced = true;
                        break;
                    }
                }
                if (!budget_forced) {
                    int64_t nt64 = next_tok;
                    if (sp.apply_think_budget(in_think, think_tokens_generated, nt64)) {
                        if (need_sample) {
                            token_counts[next_tok]--;
                            token_counts[(int)nt64]++;
                        }
                        next_tok = (int)nt64;
                    }
                }
            }

            // 5. Exact State Commit (PLE CPU ctx + GPU PLE/GDN/DFlash2 commit graph)
            auto tc0 = std::chrono::steady_clock::now();
            ple_cpu.set_ctx(ple_p1, ple_p2);
            ple_cpu.advance_ctx(draft, n_acc);
            *h_pos_pin = cache.seen_tokens;
            if (n_acc <= MAX_COMMIT_GRAPH) {
                CUDA_CHECK(cudaGraphLaunch(graph_commit[n_acc - 1], stream));
            } else if (n_acc == 32) {
                CUDA_CHECK(cudaGraphLaunch(graph_commit_32, stream));
            } else if (n_acc == 64) {
                CUDA_CHECK(cudaGraphLaunch(graph_commit_64, stream));
            } else if (n_acc == 128) {
                CUDA_CHECK(cudaGraphLaunch(graph_commit_128, stream));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, 4, cudaMemcpyHostToDevice, stream));
                commit_verify_body(n_acc, d_pos_t1);
            }
            if (dump_dflash_fp) { CUDA_CHECK(cudaStreamSynchronize(stream)); dump_dflash_tokens(draft, n_acc, 0); }
            else { commit_pending = true; }
            if (used_lookup && n_acc >= T) lookup_streak++;
            else lookup_streak = 0;
            cache.seen_tokens += n_acc;
            if (dflash.enabled) dflash.ctx_len = cache.seen_tokens;
            auto tc1 = std::chrono::steady_clock::now();
            double step_com_ms = std::chrono::duration<double>(tc1 - tc0).count() * 1000.0;
            st.commit_ms += step_com_ms;

            double step_ms = std::chrono::duration<double>(tc1 - td0).count() * 1000.0;
            if (!disable_adapt && !spec_adapted && !preserve_exp_counts && n_gen >= 64 &&
                (st.total_emitted >= 24 || st.steps == 6)) {
                auto ta0 = std::chrono::steady_clock::now();
                int sw = adapt_hot_experts(4, 2);
                auto ta1 = std::chrono::steady_clock::now();
                st.adapt_ms += std::chrono::duration<double>(ta1 - ta0).count() * 1000.0;
                spec_adapted = true;
                if (sw > 0) {
                    fprintf(stderr, "[ADAPT spec s=%d emitted=%d] swapped=%d in %.1f ms\n",
                            st.steps, st.total_emitted, sw, st.adapt_ms);
                }
            }
            float live_miss = -1.0f;
            if (((st.steps & 7) == 7) && !preserve_exp_counts) {
                live_miss = sample_live_moe_miss_rate(n_acc, T, true);
            } else if (last_live_miss_rate >= 0.0f) {
                live_miss = last_live_miss_rate;
            }
            if (used_lookup) {
                cost_model.observe_lookup(T, n_acc, (float)step_ms);
                prev_df_acc = std::max(prev_df_acc, n_acc);
            } else {
                cost_model.observe_dflash(T, n_acc, (float)step_ms, live_miss);
                prev_df_acc = n_acc;
            }

            // 6. Emit accepted draft[1..n_acc-1] + bonus/corrected next_tok
            st.steps++;
            int emit_buf[MAX_VERIFY_T + 1];
            int n_emit = 0;
            bool stopped = false;
            for (int k = 1; k < n_acc && (int)out.size() < n_gen; ++k) {
                int tk = (int)draft[k];
                out.push_back(tk);
                hist.push_back(tk); if (use_lookup) ngram_idx.push(hist);
                emit_buf[n_emit++] = tk;
                st.total_emitted++;
                if (is_stop(tk)) { cur_tok = tk; stopped = true; break; }
            }
            if (!stopped && (int)out.size() < n_gen && !is_stop(cur_tok)) {
                out.push_back(next_tok);
                hist.push_back(next_tok); if (use_lookup) ngram_idx.push(hist);
                emit_buf[n_emit++] = next_tok;
                st.total_emitted++;
                cur_tok = next_tok;
            }
            if (on_tokens && n_emit > 0) on_tokens(emit_buf, n_emit);

            if (!used_lookup) {
                float ar_tps = 1000.0f / std::max(1.0f, cost_model.ar_ms);
                float best_df_tps = 0.0f;
                for (int wi = 0; wi < cost_model.num_widths; ++wi) {
                    best_df_tps = std::max(best_df_tps, cost_model.predict_dflash_tps(wi));
                }
                if (best_df_tps < ar_tps * cost_model.ar_hysteresis) {
                    ar_probe_fail_streak++;
                    cost_model.ar_probe_interval = std::min(64, 16 << std::min(2, ar_probe_fail_streak));
                } else {
                    ar_probe_fail_streak = 0;
                    cost_model.ar_probe_interval = 16;
                }
            }
        }
        if (commit_pending) { CUDA_CHECK(cudaStreamSynchronize(stream)); commit_pending = false; }
        if (dump_dflash_fp) dump_dflash_seq_end(cur_tok);
        if (prompt_ids.size() <= 4096) {
            int si = need_sample ? 1 : 0;
            if (!hw_lat_init[si]) {
                hw_ar_ms[si] = cost_model.ar_ms;
                hw_df4_ms[si] = cost_model.df_ms[0];
                hw_df8_ms[si] = cost_model.df_ms[1];
                if (cost_model.num_widths >= 3) hw_df12_ms[si] = cost_model.df_ms[2];
                if (cost_model.num_widths >= 4) hw_df16_ms[si] = cost_model.df_ms[3];
                hw_lkp_base_ms[si] = cost_model.lookup_ms_base;
                hw_lat_init[si] = true;
            } else {
                if (cost_model.ar_steps_total > 0) hw_ar_ms[si] = 0.65f * hw_ar_ms[si] + 0.35f * cost_model.ar_ms;
                if (cost_model.df_width_obs[0] > 0) hw_df4_ms[si] = 0.65f * hw_df4_ms[si] + 0.35f * cost_model.df_ms[0];
                if (cost_model.df_width_obs[1] > 0) hw_df8_ms[si] = 0.65f * hw_df8_ms[si] + 0.35f * cost_model.df_ms[1];
                if (cost_model.num_widths >= 3 && cost_model.df_width_obs[2] > 0) hw_df12_ms[si] = 0.65f * hw_df12_ms[si] + 0.35f * cost_model.df_ms[2];
                if (cost_model.num_widths >= 4 && cost_model.df_width_obs[3] > 0) hw_df16_ms[si] = 0.65f * hw_df16_ms[si] + 0.35f * cost_model.df_ms[3];
                if (cost_model.lookup_steps_total > 0) hw_lkp_base_ms[si] = 0.65f * hw_lkp_base_ms[si] + 0.35f * cost_model.lookup_ms_base;
            }
        }
    }

    // P0.6: Verify actual GDN, PLE, and KV/QSA GPU state integrity after speculative rejection
    bool self_test_rollback(const std::vector<int64_t>& prompt_ids) {
        if (!spec_graphs_ready) capture_spec_graphs();
        SamplingParams gsp;
        std::unordered_map<int, int> dummy_cnt;
        std::mt19937_64 dummy_rng(42);

        // 1. Reference T=1 token sequence (18 steps)
        constexpr int N_REF = 18;
        int tok0 = prefill(prompt_ids, gsp, dummy_cnt, dummy_rng);
        if (tok0 < 0) return false;
        std::vector<int64_t> ref_seq;
        ref_seq.push_back(tok0);
        int cur = tok0;
        for (int i = 0; i < N_REF; ++i) {
            cur = decode_step(cur, gsp, dummy_cnt, dummy_rng, false);
            ref_seq.push_back(cur);
        }
        int ref_seen = cache.seen_tokens;
        int ref_groups = ref_seen / 4;

        auto run_spec_plan = [&](bool corrupt_tails, std::vector<int>& ver_toks) -> bool {
            int t0 = prefill(prompt_ids, gsp, dummy_cnt, dummy_rng);
            if (t0 != tok0) return false;
            const int acc_plan[] = {1, 2, 3, 5, 7}; // sum=18, crosses multiple 4-tok QSA group boundaries
            int offset = 0;
            ver_toks.clear();
            for (int n_acc : acc_plan) {
                int64_t draft[8];
                for (int k = 0; k < n_acc; ++k) draft[k] = ref_seq[offset + k];
                for (int k = n_acc; k < 8; ++k) {
                    draft[k] = corrupt_tails
                        ? ((ref_seq[std::min((int)ref_seq.size() - 1, offset + k)] + 137 + k) % 100000)
                        : ref_seq[std::min((int)ref_seq.size() - 1, offset + k)];
                }
                int64_t ple_p1 = 0, ple_p2 = 0;
                ple_cpu.get_ctx(ple_p1, ple_p2);
                embed_cpu.lookup_bf16(draft, 8, h_x_emb_pin);
                ple_cpu.lookup_bf16(draft, 8, h_ple_emb_pin);
                for (int t = 0; t < 8; ++t) h_pos_pin[t] = cache.seen_tokens + t;
                CUDA_CHECK(cudaGraphLaunch(graph_ver_t8, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                for (int k = 0; k < n_acc; ++k) ver_toks.push_back(h_out_tok_pin[k]);

                ple_cpu.set_ctx(ple_p1, ple_p2);
                ple_cpu.advance_ctx(draft, n_acc);
                *h_pos_pin = cache.seen_tokens;
                CUDA_CHECK(cudaGraphLaunch(graph_commit[n_acc - 1], stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                cache.seen_tokens += n_acc;
                offset += n_acc;
            }
            return true;
        };

        // 2. Clean speculative run (uncorrupted tails) -> snapshot EVERY GPU state tensor!
        std::vector<int> clean_toks, rej_toks;
        if (!run_spec_plan(false, clean_toks)) return false;
        int clean_seen = cache.seen_tokens;
        int64_t clean_ple_p1 = 0, clean_ple_p2 = 0;
        ple_cpu.get_ctx(clean_ple_p1, clean_ple_p2);

        std::vector<uint16_t> ref_ple_conv(9 * CH);
        CUDA_CHECK(cudaMemcpy(ref_ple_conv.data(), cache.ple_conv, 9 * CH * 2, cudaMemcpyDeviceToHost));
        std::vector<std::vector<uint16_t>> ref_gdn_conv(40);
        std::vector<std::vector<float>> ref_gdn_rec(40);
        for (int li = 0; li < 40; ++li) {
            if (layers[li].is_full_attn) continue;
            ref_gdn_conv[li].resize(3 * CH);
            ref_gdn_rec[li].resize(32 * 128 * 128);
            CUDA_CHECK(cudaMemcpy(ref_gdn_conv[li].data(), cache.gdn_conv[li], 3 * CH * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ref_gdn_rec[li].data(), cache.gdn_rec[li], 32 * 128 * 128 * 4, cudaMemcpyDeviceToHost));
        }
        std::vector<std::vector<int8_t>> ref_kq8(10), ref_vq8(10);
        std::vector<std::vector<uint16_t>> ref_ksc(10), ref_vsc(10), ref_qcmp(10);
        for (int fi = 0; fi < 10; ++fi) {
            const size_t k_bpt = cache.kv_bpt_k(fi);
            const size_t v_bpt = cache.kv_bpt_v();
            ref_kq8[fi].resize((size_t)2 * ref_seen * k_bpt);
            ref_vq8[fi].resize((size_t)2 * ref_seen * v_bpt);
            ref_ksc[fi].resize((size_t)2 * ref_seen * 8);
            ref_vsc[fi].resize((size_t)2 * ref_seen * 8);
            ref_qcmp[fi].resize((size_t)ref_groups * 128);
            for (int h = 0; h < 2; ++h) {
                CUDA_CHECK(cudaMemcpy(ref_kq8[fi].data() + (size_t)h * ref_seen * k_bpt,
                                      cache.k_q8[fi] + (size_t)h * cache.kv_vram_cap * k_bpt, (size_t)ref_seen * k_bpt, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(ref_vq8[fi].data() + (size_t)h * ref_seen * v_bpt,
                                      cache.v_q8[fi] + (size_t)h * cache.kv_vram_cap * v_bpt, (size_t)ref_seen * v_bpt, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(ref_ksc[fi].data() + (size_t)h * ref_seen * 8,
                                      cache.k_sc[fi] + (size_t)h * cache.kv_vram_cap * 8, (size_t)ref_seen * 8 * 2, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(ref_vsc[fi].data() + (size_t)h * ref_seen * 8,
                                      cache.v_sc[fi] + (size_t)h * cache.kv_vram_cap * 8, (size_t)ref_seen * 8 * 2, cudaMemcpyDeviceToHost));
            }
            CUDA_CHECK(cudaMemcpy(ref_qcmp[fi].data(), cache.qsa_k_cmp[fi], (size_t)ref_groups * 128 * 2, cudaMemcpyDeviceToHost));
        }

        // 3. Corrupted-tail speculative run (forced rejections at n_acc={1,2,3,5,7}) -> MUST match BIT-FOR-BIT!
        if (!run_spec_plan(true, rej_toks)) return false;
        int rej_seen = cache.seen_tokens;
        int64_t rej_ple_p1 = 0, rej_ple_p2 = 0;
        ple_cpu.get_ctx(rej_ple_p1, rej_ple_p2);

        size_t ple_conv_diffs = 0, gdn_conv_diffs = 0, gdn_rec_diffs = 0, kv_diffs = 0, qsa_diffs = 0;
        std::vector<uint16_t> cur_ple_conv(9 * CH);
        CUDA_CHECK(cudaMemcpy(cur_ple_conv.data(), cache.ple_conv, 9 * CH * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < cur_ple_conv.size(); ++i) if (cur_ple_conv[i] != ref_ple_conv[i]) ple_conv_diffs++;

        for (int li = 0; li < 40; ++li) {
            if (layers[li].is_full_attn) continue;
            std::vector<uint16_t> gc(3 * CH);
            std::vector<float> gr(32 * 128 * 128);
            CUDA_CHECK(cudaMemcpy(gc.data(), cache.gdn_conv[li], 3 * CH * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(gr.data(), cache.gdn_rec[li], 32 * 128 * 128 * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < gc.size(); ++i) if (gc[i] != ref_gdn_conv[li][i]) gdn_conv_diffs++;
            for (size_t i = 0; i < gr.size(); ++i) if (gr[i] != ref_gdn_rec[li][i]) gdn_rec_diffs++;
        }
        for (int fi = 0; fi < 10; ++fi) {
            const size_t k_bpt = cache.kv_bpt_k(fi);
            const size_t v_bpt = cache.kv_bpt_v();
            std::vector<int8_t> kq((size_t)2 * ref_seen * k_bpt), vq((size_t)2 * ref_seen * v_bpt);
            std::vector<uint16_t> ks((size_t)2 * ref_seen * 8), vs((size_t)2 * ref_seen * 8), qc((size_t)ref_groups * 128);
            for (int h = 0; h < 2; ++h) {
                CUDA_CHECK(cudaMemcpy(kq.data() + (size_t)h * ref_seen * k_bpt,
                                      cache.k_q8[fi] + (size_t)h * cache.kv_vram_cap * k_bpt, (size_t)ref_seen * k_bpt, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(vq.data() + (size_t)h * ref_seen * v_bpt,
                                      cache.v_q8[fi] + (size_t)h * cache.kv_vram_cap * v_bpt, (size_t)ref_seen * v_bpt, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(ks.data() + (size_t)h * ref_seen * 8,
                                      cache.k_sc[fi] + (size_t)h * cache.kv_vram_cap * 8, (size_t)ref_seen * 8 * 2, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(vs.data() + (size_t)h * ref_seen * 8,
                                      cache.v_sc[fi] + (size_t)h * cache.kv_vram_cap * 8, (size_t)ref_seen * 8 * 2, cudaMemcpyDeviceToHost));
            }
            CUDA_CHECK(cudaMemcpy(qc.data(), cache.qsa_k_cmp[fi], (size_t)ref_groups * 128 * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < kq.size(); ++i) if (kq[i] != ref_kq8[fi][i]) kv_diffs++;
            for (size_t i = 0; i < vq.size(); ++i) if (vq[i] != ref_vq8[fi][i]) kv_diffs++;
            for (size_t i = 0; i < ks.size(); ++i) if (ks[i] != ref_ksc[fi][i] || vs[i] != ref_vsc[fi][i]) kv_diffs++;
            for (size_t i = 0; i < qc.size(); ++i) if (qc[i] != ref_qcmp[fi][i]) qsa_diffs++;
        }

        int tok_diffs_t1 = 0;
        for (int i = 0; i < N_REF; ++i) if (rej_toks[i] != (int)ref_seq[i + 1]) tok_diffs_t1++;
        bool state_ok = (rej_seen == clean_seen) && (rej_seen == ref_seen) &&
                        (rej_ple_p1 == clean_ple_p1) && (rej_ple_p2 == clean_ple_p2) &&
                        (ple_conv_diffs == 0) && (gdn_conv_diffs == 0) && (gdn_rec_diffs == 0) &&
                        (kv_diffs == 0) && (qsa_diffs == 0) && (tok_diffs_t1 == 0) && (rej_toks == clean_toks);
        fprintf(stderr, "[SELFTEST ROLLBACK] %s | seen=%d/%d ple_ctx=(%lld,%lld) | bit-exact diffs: ple_conv=%zu gdn_conv=%zu gdn_rec=%zu kv_q8_sc=%zu qsa_cmp=%zu | t1_tok_diffs=%d/%d\n",
                state_ok ? "PASS" : "FAIL", rej_seen, ref_seen,
                (long long)rej_ple_p1, (long long)rej_ple_p2,
                ple_conv_diffs, gdn_conv_diffs, gdn_rec_diffs, kv_diffs, qsa_diffs, tok_diffs_t1, N_REF);
        return state_ok;
    }
