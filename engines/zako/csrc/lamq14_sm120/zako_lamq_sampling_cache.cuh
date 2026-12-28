#pragma once
// BlackwellLAMQEngine member module: GPU/CPU sampling, grammar/vocab, prefix cache snapshot/restore, prefill, and decode_step.

    struct SamplingParams {
        float temperature = 0.0f;
        float think_temperature = -1.0f; // < 0 disables phase-split
        float top_p = 0.95f;
        int top_k = 20;
        float min_p = 0.0f;
        float presence_penalty = 0.0f;
        float frequency_penalty = 0.0f;
        float repetition_penalty = 1.0f;
        uint64_t seed = 42;
        bool stop_on_eos = false;
        static constexpr int DEFAULT_THINKING_TOKEN_BUDGET = 65536;
        static int default_thinking_token_budget() {
            int b = DEFAULT_THINKING_TOKEN_BUDGET;
            if (const char* env = std::getenv("ZAKO_THINKING_TOKEN_BUDGET")) {
                if (env[0] != '\0') {
                    int v = std::atoi(env);
                    b = (v <= 0) ? 0 : v;
                }
            }
            return b;
        }
        int start_in_think = -1;         // -1 auto-detect from prompt, 0 false, 1 true
        int64_t think_start_id = 248068; // Qwen4 <think>
        int64_t think_end_id = 248069;   // Qwen4 </think>
        int64_t tool_call_id = 248058;   // Qwen4 <tool_call>
        int thinking_token_budget = default_thinking_token_budget(); // >0 forces </think> after N think tokens; 0 = unlimited

        float effective_temperature(bool in_think) const {
            return (in_think && think_temperature >= 0.0f) ? think_temperature : temperature;
        }
        bool detect_in_think_from_prompt(const std::vector<int64_t>& prompt_ids) const {
            if (start_in_think >= 0) return start_in_think != 0;
            bool in_think = false;
            for (int64_t id : prompt_ids) {
                if (id == think_start_id) in_think = true;
                else if (id == think_end_id) in_think = false;
            }
            return in_think;
        }
        void update_think_state(bool& in_think, int64_t tok) const {
            if (tok == think_start_id) in_think = true;
            else if (tok == think_end_id || (tool_call_id >= 0 && tok == tool_call_id)) in_think = false;
        }
        mutable zako_think_guard::ThinkLoopGuard think_loop_guard;
        bool apply_think_budget(bool& in_think, int& think_tokens_generated, int64_t& tok) const {
            return zako_think_guard::apply_think_budget_guarded(
                think_loop_guard, thinking_token_budget, think_start_id, think_end_id,
                in_think, think_tokens_generated, tok, tool_call_id);
        }
        bool has_penalties() const {
            return (presence_penalty != 0.0f) || (frequency_penalty != 0.0f) ||
                   (std::fabs(repetition_penalty - 1.0f) > 1e-6f);
        }
        bool is_greedy_unpenalized() const {
            const float max_t = (think_temperature >= 0.0f)
                ? std::max(temperature, think_temperature)
                : temperature;
            return (max_t <= 1e-6f) && !has_penalties();
        }
    };

    struct CandProb { int id; double p; };

    static void build_target_dist(
        float* logits,
        const SamplingParams& sp,
        const std::unordered_map<int, int>& token_counts,
        std::vector<CandProb>& out_dist,
        bool in_think = false
    ) {
        out_dist.clear();
        if (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f || std::fabs(sp.repetition_penalty - 1.0f) > 1e-6f) {
            for (const auto& kv : token_counts) {
                int tid = kv.first;
                int cnt = kv.second;
                if (cnt <= 0 || tid < 0 || tid >= VOCAB) continue;
                float v = logits[tid];
                if (std::fabs(sp.repetition_penalty - 1.0f) > 1e-6f) {
                    v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
                }
                v -= sp.presence_penalty;
                v -= sp.frequency_penalty * (float)cnt;
                logits[tid] = v;
            }
        }
        const float eff_temp = sp.effective_temperature(in_think);
        if (eff_temp <= 1e-6f) {
            int best_i = 0;
            float best_v = logits[0];
            for (int i = 1; i < VOCAB; ++i) {
                if (logits[i] > best_v) { best_v = logits[i]; best_i = i; }
            }
            out_dist.push_back({best_i, 1.0});
            return;
        }
        int k = (sp.top_k > 0 && sp.top_k < VOCAB) ? sp.top_k : 256;
        struct Cand { float v; int id; };
        float max_logit = -1e30f;
        for (int i = 0; i < VOCAB; ++i) {
            if (logits[i] > max_logit) max_logit = logits[i];
        }
        float cut = max_logit - 20.0f * eff_temp;
        std::vector<Cand> cands;
        cands.reserve(512);
        for (int i = 0; i < VOCAB; ++i) {
            float v = logits[i];
            if (v >= cut) cands.push_back({v, i});
        }
        auto cand_better = [](const Cand& a, const Cand& b) {
            return (a.v > b.v) || (a.v == b.v && a.id < b.id);
        };
        if ((int)cands.size() > k) {
            std::nth_element(cands.begin(), cands.begin() + k, cands.end(), cand_better);
            cands.resize(k);
        } else if (cands.empty()) {
            cands.push_back({max_logit, 0});
        }
        std::sort(cands.begin(), cands.end(), cand_better);

        float inv_t = 1.0f / eff_temp;
        float max_v = cands[0].v;
        std::vector<double> probs(cands.size());
        double sum_p = 0.0;
        for (size_t i = 0; i < cands.size(); ++i) {
            probs[i] = std::exp((double)(cands[i].v - max_v) * inv_t);
            sum_p += probs[i];
        }
        for (double& x : probs) x /= sum_p;

        size_t keep = cands.size();
        if (sp.min_p > 0.0f) {
            double thresh = (double)sp.min_p * probs[0];
            keep = 1;
            while (keep < cands.size() && probs[keep] >= thresh) ++keep;
        }
        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            double cum = 0.0;
            size_t np = 0;
            for (; np < keep; ++np) {
                cum += probs[np];
                if (cum >= (double)sp.top_p) { ++np; break; }
            }
            keep = std::max<size_t>(1, np);
        }
        double total = 0.0;
        for (size_t i = 0; i < keep; ++i) total += probs[i];
        out_dist.reserve(keep);
        for (size_t i = 0; i < keep; ++i) {
            out_dist.push_back({cands[i].id, probs[i] / total});
        }
    }


    static void build_target_dist_from_cands(
        const float* vals,
        const int* ids,
        int cnt,
        const SamplingParams& sp,
        std::vector<CandProb>& out_dist,
        bool in_think = false
    ) {
        out_dist.clear();
        struct Cand { float v; int id; };
        std::vector<Cand> cands;
        cands.reserve((size_t)std::max(1, cnt));
        for (int i = 0; i < cnt; ++i) cands.push_back({vals[i], ids[i]});
        int k = (sp.top_k > 0 && sp.top_k < VOCAB) ? sp.top_k : 256;
        if ((int)cands.size() > k) {
            std::nth_element(cands.begin(), cands.begin() + k, cands.end(),
                             [](const Cand& a, const Cand& b){ return a.v > b.v; });
            cands.resize(k);
        } else if (cands.empty()) {
            cands.push_back({0.0f, 0});
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b){ return a.v > b.v; });
        const float eff_temp = sp.effective_temperature(in_think);
        if (eff_temp <= 1e-6f) {
            out_dist.push_back({cands[0].id, 1.0});
            return;
        }
        float inv_t = 1.0f / eff_temp;
        float max_v = cands[0].v;
        std::vector<double> probs(cands.size());
        double sum_p = 0.0;
        for (size_t i = 0; i < cands.size(); ++i) {
            probs[i] = std::exp((double)(cands[i].v - max_v) * inv_t);
            sum_p += probs[i];
        }
        for (double& x : probs) x /= sum_p;
        size_t keep = cands.size();
        if (sp.min_p > 0.0f) {
            double thresh = (double)sp.min_p * probs[0];
            keep = 1;
            while (keep < cands.size() && probs[keep] >= thresh) ++keep;
        }
        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            double cum = 0.0;
            size_t np = 0;
            for (; np < keep; ++np) {
                cum += probs[np];
                if (cum >= (double)sp.top_p) { ++np; break; }
            }
            keep = std::max<size_t>(1, np);
        }
        double total = 0.0;
        for (size_t i = 0; i < keep; ++i) total += probs[i];
        out_dist.reserve(keep);
        for (size_t i = 0; i < keep; ++i) {
            out_dist.push_back({cands[i].id, probs[i] / total});
        }
    }

    bool can_use_gpu_topk64(const SamplingParams& sp, float eff_temp) const {
        return apx_gpu_topk
            && eff_temp > 1e-6f
            && sp.top_k > 0
            && sp.top_k <= lamq::kLamqTopKMax
            && sp.top_k < VOCAB
            && !sp.has_penalties();
    }

    static void build_dist_from_sorted_topk(
        const float* vals,
        const int32_t* ids,
        int K,
        const SamplingParams& sp,
        std::vector<CandProb>& out_dist,
        bool in_think = false
    ) {
        out_dist.clear();
        if (K <= 0) return;
        const float eff_temp = sp.effective_temperature(in_think);
        if (eff_temp <= 1e-6f) {
            out_dist.push_back({ids[0], 1.0});
            return;
        }
        const float max_v = vals[0];
        const float cut = max_v - 20.0f * eff_temp;
        int n_keep = 0;
        while (n_keep < K && vals[n_keep] >= cut) ++n_keep;
        if (n_keep == 0) n_keep = 1;

        const float inv_t = 1.0f / eff_temp;
        std::vector<double> probs((size_t)n_keep);
        double sum_p = 0.0;
        for (int i = 0; i < n_keep; ++i) {
            probs[i] = std::exp((double)(vals[i] - max_v) * inv_t);
            sum_p += probs[i];
        }
        for (double& x : probs) x /= sum_p;

        size_t keep = (size_t)n_keep;
        if (sp.min_p > 0.0f) {
            double thresh = (double)sp.min_p * probs[0];
            keep = 1;
            while (keep < (size_t)n_keep && probs[keep] >= thresh) ++keep;
        }
        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            double cum = 0.0;
            size_t np = 0;
            for (; np < keep; ++np) {
                cum += probs[np];
                if (cum >= (double)sp.top_p) { ++np; break; }
            }
            keep = std::max<size_t>(1, np);
        }
        double total = 0.0;
        for (size_t i = 0; i < keep; ++i) total += probs[i];
        out_dist.reserve(keep);
        for (size_t i = 0; i < keep; ++i) {
            out_dist.push_back({ids[i], probs[i] / total});
        }
    }

    void run_gpu_topk64_batch(int B, int K) {
        dim3 g1(lamq::kLamqTopKBlocks, B);
        lamq::lamq_topk64_stage1_kernel<<<g1, 256, 0, stream>>>(
            d_logits, d_topk64_stage1_v, d_topk64_stage1_i, VOCAB, K);
        lamq::lamq_topk64_stage2_kernel<<<B, 256, 0, stream>>>(
            d_topk64_stage1_v, d_topk64_stage1_i, d_scand_v, d_scand_i, K);
        const size_t total = (size_t)B * K;
        CUDA_CHECK(cudaMemcpyAsync(h_scand_v_pin, d_scand_v, total * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_scand_i_pin, d_scand_i, total * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    }

    void launch_filter_logits_gpu(int n_rows, float temperature) {
        qwen4_filter_logits_kernel<<<n_rows, 256, 0, stream>>>(
            d_logits, VOCAB, 20.0f * temperature, d_scand_v, d_scand_i, d_scand_cnt);
        CUDA_CHECK(cudaMemcpyAsync(h_scand_cnt_pin, d_scand_cnt, (size_t)n_rows * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_scand_v_pin, d_scand_v, (size_t)n_rows * SAMPLE_CAND_CAP * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_scand_i_pin, d_scand_i, (size_t)n_rows * SAMPLE_CAND_CAP * sizeof(int), cudaMemcpyDeviceToHost, stream));
    }

    void build_dist_from_gpu_row(
        int row,
        const SamplingParams& sp,
        const std::unordered_map<int, int>& token_counts,
        std::vector<CandProb>& out_dist,
        bool in_think = false
    ) {
        int cnt = h_scand_cnt_pin[row];
        if (cnt > 0 && cnt <= SAMPLE_CAND_CAP) {
            build_target_dist_from_cands(
                h_scand_v_pin + (size_t)row * SAMPLE_CAND_CAP,
                h_scand_i_pin + (size_t)row * SAMPLE_CAND_CAP,
                cnt, sp, out_dist, in_think);
            return;
        }
        // Exact overflow fallback: copy only this single row D2H
        CUDA_CHECK(cudaMemcpy(h_logits_pin, d_logits + (size_t)row * VOCAB, (size_t)VOCAB * sizeof(float), cudaMemcpyDeviceToHost));
        build_target_dist(h_logits_pin, sp, token_counts, out_dist, in_think);
    }

    static int sample_from_dist(const std::vector<CandProb>& dist, std::mt19937_64& rng) {
        double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
        double acc = 0.0;
        for (const auto& c : dist) {
            acc += c.p;
            if (r <= acc) return c.id;
        }
        return dist.back().id;
    }

    static double lookup_prob(const std::vector<CandProb>& dist, int tok_id) {
        for (const auto& c : dist) {
            if (c.id == tok_id) return c.p;
        }
        return 0.0;
    }

    static bool load_qwen_bytelevel_vocab(
        const std::string& vocab_path,
        int vocab_size,
        std::vector<std::string>& out_pieces
    ) {
        std::ifstream f(vocab_path, std::ios::binary);
        if (!f) return false;
        std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (buf.empty()) return false;

        // Build inverse GPT-2/Qwen ByteLevel BPE unicode -> raw byte lookup table
        int16_t cp_to_byte[512];
        for (int i = 0; i < 512; ++i) cp_to_byte[i] = -1;
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        int next_cp = 256;
        for (int b = 0; b < 256; ++b) {
            if (direct[b]) cp_to_byte[b] = (int16_t)b;
            else cp_to_byte[next_cp++] = (int16_t)b;
        }

        auto append_utf8 = [](std::string& dst, uint32_t cp) {
            if (cp < 0x80u) {
                dst.push_back((char)cp);
            } else if (cp < 0x800u) {
                dst.push_back((char)(0xC0u | (cp >> 6)));
                dst.push_back((char)(0x80u | (cp & 0x3Fu)));
            } else if (cp < 0x10000u) {
                dst.push_back((char)(0xE0u | (cp >> 12)));
                dst.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
                dst.push_back((char)(0x80u | (cp & 0x3Fu)));
            } else {
                dst.push_back((char)(0xF0u | (cp >> 18)));
                dst.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
                dst.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
                dst.push_back((char)(0x80u | (cp & 0x3Fu)));
            }
        };

        auto parse_hex4 = [](const char* p, uint32_t& out) -> bool {
            uint32_t v = 0;
            for (int i = 0; i < 4; ++i) {
                unsigned char c = (unsigned char)p[i];
                uint32_t d = 0;
                if (c >= '0' && c <= '9') d = c - '0';
                else if (c >= 'a' && c <= 'f') d = 10 + (c - 'a');
                else if (c >= 'A' && c <= 'F') d = 10 + (c - 'A');
                else return false;
                v = (v << 4) | d;
            }
            out = v;
            return true;
        };

        auto decode_bytelevel = [&](const std::string& utf8_tok) -> std::string {
            std::string raw;
            raw.reserve(utf8_tok.size());
            size_t i = 0, n = utf8_tok.size();
            while (i < n) {
                unsigned char c0 = (unsigned char)utf8_tok[i];
                uint32_t cp = 0;
                size_t adv = 1;
                if (c0 < 0x80u) {
                    cp = c0;
                    adv = 1;
                } else if ((c0 & 0xE0u) == 0xC0u && i + 1 < n) {
                    cp = ((uint32_t)(c0 & 0x1Fu) << 6) | ((uint32_t)((unsigned char)utf8_tok[i + 1] & 0x3Fu));
                    adv = 2;
                } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < n) {
                    cp = ((uint32_t)(c0 & 0x0Fu) << 12) |
                         ((uint32_t)((unsigned char)utf8_tok[i + 1] & 0x3Fu) << 6) |
                         ((uint32_t)((unsigned char)utf8_tok[i + 2] & 0x3Fu));
                    adv = 3;
                } else if ((c0 & 0xF8u) == 0xF0u && i + 3 < n) {
                    cp = ((uint32_t)(c0 & 0x07u) << 18) |
                         ((uint32_t)((unsigned char)utf8_tok[i + 1] & 0x3Fu) << 12) |
                         ((uint32_t)((unsigned char)utf8_tok[i + 2] & 0x3Fu) << 6) |
                         ((uint32_t)((unsigned char)utf8_tok[i + 3] & 0x3Fu));
                    adv = 4;
                } else {
                    raw.push_back((char)c0);
                    ++i;
                    continue;
                }
                if (cp < 512u && cp_to_byte[cp] >= 0) {
                    raw.push_back((char)cp_to_byte[cp]);
                } else {
                    raw.append(utf8_tok, i, adv);
                }
                i += adv;
            }
            return raw;
        };

        out_pieces.assign((size_t)vocab_size, std::string());
        const char* s = buf.data();
        const size_t n = buf.size();
        size_t p = 0;
        auto skip_ws = [&]() {
            while (p < n && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
        };
        skip_ws();
        if (p >= n || s[p] != '{') return false;
        ++p;

        int loaded = 0;
        while (p < n) {
            skip_ws();
            if (p >= n || s[p] == '}') break;
            if (s[p] == ',') { ++p; continue; }
            if (s[p] != '"') return false;
            ++p;
            std::string key_utf8;
            while (p < n && s[p] != '"') {
                if (s[p] == '\\') {
                    ++p;
                    if (p >= n) return false;
                    char esc = s[p++];
                    switch (esc) {
                        case '"':  key_utf8.push_back('"'); break;
                        case '\\': key_utf8.push_back('\\'); break;
                        case '/':  key_utf8.push_back('/'); break;
                        case 'b':  key_utf8.push_back('\b'); break;
                        case 'f':  key_utf8.push_back('\f'); break;
                        case 'n':  key_utf8.push_back('\n'); break;
                        case 'r':  key_utf8.push_back('\r'); break;
                        case 't':  key_utf8.push_back('\t'); break;
                        case 'u': {
                            if (p + 4 > n) return false;
                            uint32_t u1 = 0;
                            if (!parse_hex4(s + p, u1)) return false;
                            p += 4;
                            if (u1 >= 0xD800u && u1 <= 0xDBFFu && p + 6 <= n && s[p] == '\\' && s[p + 1] == 'u') {
                                uint32_t u2 = 0;
                                if (parse_hex4(s + p + 2, u2) && u2 >= 0xDC00u && u2 <= 0xDFFFu) {
                                    p += 6;
                                    uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                                    append_utf8(key_utf8, cp);
                                    break;
                                }
                            }
                            append_utf8(key_utf8, u1);
                            break;
                        }
                        default:
                            key_utf8.push_back(esc);
                            break;
                    }
                } else {
                    key_utf8.push_back(s[p++]);
                }
            }
            if (p >= n || s[p] != '"') return false;
            ++p;
            skip_ws();
            if (p >= n || s[p] != ':') return false;
            ++p;
            skip_ws();
            if (p >= n) return false;
            char* endp = nullptr;
            long long id = std::strtoll(s + p, &endp, 10);
            if (endp == s + p) return false;
            p = (size_t)(endp - s);
            if (id >= 0 && id < vocab_size) {
                out_pieces[(size_t)id] = decode_bytelevel(key_utf8);
                ++loaded;
            }
        }
        return loaded > 0;
    }

    bool ensure_grammar_ready() {
        if (!grammar_vocab_loaded) {
            std::vector<std::string> pieces;
            const std::string vocab_path = loaded_model_dir + "/vocab.json";
            if (!load_qwen_bytelevel_vocab(vocab_path, VOCAB, pieces)) {
                fprintf(stderr, "[GRAMMAR] Failed to load tokenizer vocab from %s\n", vocab_path.c_str());
                return false;
            }
            grammar_mask.init(pieces, {248046, 248044, 151645, 151643});
            grammar_vocab_loaded = true;
        }
        if (grammar_mask_buf.vocab_size() != VOCAB) {
            CUDA_CHECK(grammar_mask_buf.allocate(VOCAB, 1));
        }
        return true;
    }

    int sample_next_token(const SamplingParams& sp, const std::unordered_map<int, int>& token_counts, std::mt19937_64& rng, bool in_think = false, zako_grammar::JsonGrammarMask* grammar = nullptr) {
        const float eff_temp = sp.effective_temperature(in_think);
        const bool use_grammar = (grammar != nullptr && grammar->mode() != zako_grammar::GrammarMode::NONE);
        if (use_grammar) {
            if (grammar_mask_buf.vocab_size() != VOCAB) {
                CUDA_CHECK(grammar_mask_buf.allocate(VOCAB, 1));
            }
            const int n_allowed = grammar->build_bitmask(grammar_mask_buf.host_ptr(0));
            if (n_allowed <= 0) {
                CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, 4, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                return *h_out_tok_pin;
            }
            CUDA_CHECK(grammar_mask_buf.upload_async(0, stream));
            int K = zako_grammar::kConstrainedTopKMax;
            if (eff_temp <= 1e-6f && !sp.has_penalties()) {
                K = 1;
            } else if (!sp.has_penalties() && sp.top_k > 0 && sp.top_k <= zako_grammar::kConstrainedTopKMax) {
                K = sp.top_k;
            }
            CUDA_CHECK(zako_grammar::launch_topk64_constrained(
                d_logits,
                grammar_mask_buf.device_ptr(0),
                d_topk64_stage1_v,
                d_topk64_stage1_i,
                d_scand_v,
                d_scand_i,
                VOCAB,
                K,
                1,
                stream));
            CUDA_CHECK(cudaMemcpyAsync(h_scand_v_pin, d_scand_v, (size_t)K * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_scand_i_pin, d_scand_i, (size_t)K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            float vals[zako_grammar::kConstrainedTopKMax];
            int32_t ids[zako_grammar::kConstrainedTopKMax];
            int valid_k = 0;
            for (int i = 0; i < K; ++i) {
                int32_t tid = h_scand_i_pin[i];
                float v = h_scand_v_pin[i];
                if (tid < 0 || tid >= VOCAB || !std::isfinite(v)) continue;
                vals[valid_k] = v;
                ids[valid_k] = tid;
                ++valid_k;
            }
            if (valid_k == 0) {
                CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, 4, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                return *h_out_tok_pin;
            }
            if (sp.has_penalties()) {
                struct Cand { float v; int32_t id; };
                Cand cands[zako_grammar::kConstrainedTopKMax];
                for (int i = 0; i < valid_k; ++i) {
                    float v = vals[i];
                    auto it = token_counts.find((int)ids[i]);
                    if (it != token_counts.end() && it->second > 0) {
                        if (std::fabs(sp.repetition_penalty - 1.0f) > 1e-6f) {
                            v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
                        }
                        v -= sp.presence_penalty;
                        v -= sp.frequency_penalty * (float)it->second;
                    }
                    cands[i] = {v, ids[i]};
                }
                std::sort(cands, cands + valid_k, [](const Cand& a, const Cand& b) {
                    return (a.v > b.v) || (a.v == b.v && a.id < b.id);
                });
                if (sp.top_k > 0 && sp.top_k < valid_k) valid_k = sp.top_k;
                for (int i = 0; i < valid_k; ++i) {
                    vals[i] = cands[i].v;
                    ids[i] = cands[i].id;
                }
            }
            if (eff_temp <= 1e-6f) {
                return ids[0];
            }
            std::vector<CandProb> dist;
            build_dist_from_sorted_topk(vals, ids, valid_k, sp, dist, in_think);
            return sample_from_dist(dist, rng);
        }
        if (eff_temp <= 1e-6f && !sp.has_penalties()) {
            CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, 4, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return *h_out_tok_pin;
        }
        std::vector<CandProb> dist;
        if (can_use_gpu_topk64(sp, eff_temp)) {
            run_gpu_topk64_batch(1, sp.top_k);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            build_dist_from_sorted_topk(h_scand_v_pin, h_scand_i_pin, sp.top_k, sp, dist, in_think);
        } else if (apx_gpu_topk && !sp.has_penalties() && eff_temp > 1e-6f) {
            launch_filter_logits_gpu(1, eff_temp);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            build_dist_from_gpu_row(0, sp, token_counts, dist, in_think);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(h_logits_pin, d_logits, (size_t)VOCAB * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            build_target_dist(h_logits_pin, sp, token_counts, dist, in_think);
        }
        return sample_from_dist(dist, rng);
    }

    static size_t prefix_cache_max_bytes() {
        size_t mb = 2048; // Default 2 GiB host RAM pool: fits full 128K session (~1.54 GiB) or ~8x 10K sessions
        if (const char* env = std::getenv("ZAKO_PREFIX_CACHE_MB")) {
            long v = std::atol(env);
            if (v >= 128 && v <= 16384) mb = (size_t)v;
        }
        return mb * 1024ULL * 1024ULL;
    }

    static bool prefix_cache_gdn_use_fp32() {
        const char* env = std::getenv("ZAKO_LAMQ_PREFIX_GDN_FP32");
        return env && std::atoi(env) != 0;
    }

    static size_t prefix_cache_max_slots() {
        size_t slots = 8;
        if (const char* env = std::getenv("ZAKO_PREFIX_CACHE_SESSIONS")) {
            long v = std::atol(env);
            if (v >= 1 && v <= 32) slots = (size_t)v;
        }
        return slots;
    }

    size_t prefix_cache_entry_bytes(int plen) const {
        const size_t kv_per_tok = ((cache.kv_mode == 3) ? 6400ULL : 11520ULL)
                                  + (cache.keep_l0_k ? (2ULL * (512ULL - cache.kv_bpt_v())) : 0ULL);
        // StateTier per-value-channel INT8 GDN checkpoints: 40 * 32 * 128 * (128 + 4) = 20.625 MiB (+ conv/dflash ~24 MiB)
        // vs 80 MiB raw FP32 (+ conv/dflash ~84 MiB).
        const size_t fixed_bytes = prefix_cache_gdn_use_fp32()
            ? (size_t)84 * 1024 * 1024
            : (size_t)24 * 1024 * 1024;
        return fixed_bytes + (size_t)plen * kv_per_tok;
    }

    bool prefix_cache_fits(int plen) const {
        if (plen < 64 || plen > cache.max_seq) return false;
        return prefix_cache_entry_bytes(plen) <= prefix_cache_max_bytes();
    }

    int find_best_prefix_slot(const std::vector<int64_t>& prompt_ids) const {
        if (!prefix_cache_enabled) return -1;
        int total = (int)prompt_ids.size();
        int best_idx = -1;
        int best_len = 0;
        for (int i = 0; i < (int)prefix_cache_pool.size(); ++i) {
            const auto& e = prefix_cache_pool[i];
            if (!e.valid || e.prefix_len <= best_len || e.prefix_len >= total) continue;
            if (std::equal(e.tokens.begin(), e.tokens.end(), prompt_ids.begin())) {
                best_len = e.prefix_len;
                best_idx = i;
            }
        }
        return best_idx;
    }

    void evict_prefix_cache_for(size_t need_bytes, int keep_idx, size_t max_slots_after) {
        const size_t budget = prefix_cache_max_bytes();
        auto total_bytes = [&]() {
            size_t s = 0;
            for (const auto& e : prefix_cache_pool) if (e.valid) s += e.est_bytes;
            return s;
        };
        while ((total_bytes() + need_bytes > budget || prefix_cache_pool.size() > max_slots_after) &&
               !prefix_cache_pool.empty()) {
            int victim = -1;
            uint64_t oldest = UINT64_MAX;
            for (int i = 0; i < (int)prefix_cache_pool.size(); ++i) {
                if (i == keep_idx) continue;
                if (prefix_cache_pool[i].last_used < oldest) {
                    oldest = prefix_cache_pool[i].last_used;
                    victim = i;
                }
            }
            if (victim < 0) break;
            prefix_cache_pool.erase(prefix_cache_pool.begin() + victim);
            if (keep_idx > victim) keep_idx--;
        }
    }

    bool uva_slice_valid(int f, int tok0, int cnt) const {
        if (cnt <= 0) return true;
        if (f < 0 || f >= 10 || tok0 < 0 || cache.kv_uva_cap <= 0 || tok0 > cache.kv_uva_cap - cnt) {
            return false;
        }
        return cache.k_q8_uva[f] != nullptr && cache.v_q8_uva[f] != nullptr &&
               cache.k_sc_uva[f] != nullptr && cache.v_sc_uva[f] != nullptr;
    }

    void save_prefix_snapshot(const int64_t* toks, int plen, int matched_idx = -1) {
        if (!prefix_cache_enabled || !prefix_cache_fits(plen)) return;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const size_t need = prefix_cache_entry_bytes(plen);
        const size_t max_slots = prefix_cache_max_slots();

        // Update existing non-base tip in-place (incremental KV delta copy); keep base checkpoint intact as fallback
        bool in_place = (matched_idx >= 0 && matched_idx < (int)prefix_cache_pool.size() &&
                         prefix_cache_pool[matched_idx].valid && !prefix_cache_pool[matched_idx].is_base &&
                         plen > prefix_cache_pool[matched_idx].prefix_len);
        int target_idx = -1;
        int copy_start = 0;
        int old_ngrp = 0;
        if (in_place) {
            size_t delta_bytes = need > prefix_cache_pool[matched_idx].est_bytes
                                     ? (need - prefix_cache_pool[matched_idx].est_bytes)
                                     : 0;
            // Re-verify matched_idx after any eviction
            uint64_t target_stamp = prefix_cache_pool[matched_idx].last_used;
            evict_prefix_cache_for(delta_bytes, matched_idx, max_slots);
            for (int i = 0; i < (int)prefix_cache_pool.size(); ++i) {
                if (prefix_cache_pool[i].last_used == target_stamp) { target_idx = i; break; }
            }
            if (target_idx < 0) in_place = false;
        }
        if (in_place) {
            copy_start = prefix_cache_pool[target_idx].prefix_len;
            old_ngrp = (copy_start + 3) / 4;
        } else {
            evict_prefix_cache_for(need, matched_idx, max_slots > 0 ? max_slots - 1 : 0);
            prefix_cache_pool.emplace_back();
            target_idx = (int)prefix_cache_pool.size() - 1;
            prefix_cache_pool[target_idx].is_base = (matched_idx < 0);
        }

        PrefixCache& dst = prefix_cache_pool[target_idx];
        dst.valid = false;
        dst.prefix_len = plen;
        dst.est_bytes = need;
        dst.tokens.assign(toks, toks + plen);
        // Compute PLE n-gram context deterministically at snap_boundary (plen >= 64)
        // to avoid racing with prefetch_thr which already advanced ple_cpu for the next chunk.
        dst.ple_p1 = toks[plen - 2];
        dst.ple_p2 = toks[plen - 1];

        dst.ple_conv.resize(9 * CH);
        CUDA_CHECK(cudaMemcpy(dst.ple_conv.data(), cache.ple_conv, 9 * CH * 2, cudaMemcpyDeviceToHost));
        const bool use_fp32_gdn = prefix_cache_gdn_use_fp32();
        dst.gdn_rec_q8_mode = !use_fp32_gdn;
        int gdn_ev_layer[2] = {-1, -1};
        const size_t gdn_layer_bytes = (size_t)32 * 128 * 128 * sizeof(float);
        if (!use_fp32_gdn) {
            for (int b = 0; b < 2; ++b) {
                if (!gdn_restore_stage[b]) CUDA_CHECK(cudaMallocHost(&gdn_restore_stage[b], gdn_layer_bytes));
                if (!gdn_restore_ev[b]) CUDA_CHECK(cudaEventCreateWithFlags(&gdn_restore_ev[b], cudaEventDisableTiming));
            }
        }
        float** gdn_stage = gdn_restore_stage;
        cudaEvent_t* gdn_ev = gdn_restore_ev;
        int stage_idx = 0;
        for (int g = 0; g < 40; ++g) {
            if (!cache.gdn_conv[g]) continue;
            dst.gdn_conv[g].resize(3 * CH);
            CUDA_CHECK(cudaMemcpyAsync(dst.gdn_conv[g].data(), cache.gdn_conv[g], 3 * CH * 2, cudaMemcpyDeviceToHost, stream));
            if (use_fp32_gdn) {
                dst.gdn_rec_q8[g].clear();
                dst.gdn_rec_sc[g].clear();
                dst.gdn_rec_fp32[g].resize((size_t)32 * 128 * 128);
                CUDA_CHECK(cudaMemcpyAsync(dst.gdn_rec_fp32[g].data(), cache.gdn_rec[g], gdn_layer_bytes, cudaMemcpyDeviceToHost, stream));
            } else {
                dst.gdn_rec_fp32[g].clear();
                dst.gdn_rec_q8[g].resize((size_t)32 * 128 * 128);
                dst.gdn_rec_sc[g].resize((size_t)32 * 128);
                if (gdn_ev_layer[stage_idx] >= 0) {
                    const int prev_g = gdn_ev_layer[stage_idx];
                    CUDA_CHECK(cudaEventSynchronize(gdn_ev[stage_idx]));
                    zako::gdn_quantize_per_v_f32_to_q8(
                        gdn_stage[stage_idx], dst.gdn_rec_q8[prev_g].data(), dst.gdn_rec_sc[prev_g].data(), 32, 128, 128);
                    gdn_ev_layer[stage_idx] = -1;
                }
                CUDA_CHECK(cudaMemcpyAsync(gdn_stage[stage_idx], cache.gdn_rec[g], gdn_layer_bytes, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaEventRecord(gdn_ev[stage_idx], stream));
                gdn_ev_layer[stage_idx] = g;
                stage_idx ^= 1;
            }
        }
        if (!use_fp32_gdn) {
            for (int i = 0; i < 2; ++i) {
                const int b = (stage_idx + i) & 1;
                if (gdn_ev_layer[b] >= 0) {
                    const int prev_g = gdn_ev_layer[b];
                    CUDA_CHECK(cudaEventSynchronize(gdn_ev[b]));
                    zako::gdn_quantize_per_v_f32_to_q8(
                        gdn_stage[b], dst.gdn_rec_q8[prev_g].data(), dst.gdn_rec_sc[prev_g].data(), 32, 128, 128);
                    gdn_ev_layer[b] = -1;
                }
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        int n_grp = (plen + 3) / 4;
        int vram_start = std::min(copy_start, cache.kv_vram_cap);
        int vram_end   = std::min(plen, cache.kv_vram_cap);
        int vram_cnt   = std::max(0, vram_end - vram_start);
        int uva_start  = std::max(copy_start, cache.kv_vram_cap);
        int uva_end    = std::max(plen, cache.kv_vram_cap);
        int uva_cnt    = std::max(0, uva_end - uva_start);
        const size_t v_bpt = cache.kv_bpt_v();
        for (int f = 0; f < 10; ++f) {
            const size_t k_bpt = cache.kv_bpt_k(f);
            dst.qsa_k_raw[f].resize(128 * 128);
            dst.qsa_k_cmp[f].resize((size_t)n_grp * 128);
            for (int h = 0; h < 2; ++h) {
                dst.k_q8[f][h].resize((size_t)plen * k_bpt);
                dst.v_q8[f][h].resize((size_t)plen * v_bpt);
                dst.k_sc[f][h].resize((size_t)plen * 8);
                dst.v_sc[f][h].resize((size_t)plen * 8);
                if (cache.d_vram_page_tbl != nullptr && shared_kv_pool.total_pages > 0 &&
                    bound_slot >= 0 && bound_slot < (int)shared_kv_pool.page_tables.size()) {
                    const auto& tbl = shared_kv_pool.page_tables[bound_slot];
                    const int pshift = cache.kv_page_shift;
                    const int ptok = 1 << pshift;
                    const int lp0 = copy_start >> pshift;
                    const int lp1 = (plen - 1) >> pshift;
                    for (int lp = lp0; lp <= lp1; ++lp) {
                        const int tok0 = std::max(copy_start, lp << pshift);
                        const int tok1 = std::min(plen, (lp + 1) << pshift);
                        const int cnt = tok1 - tok0;
                        if (cnt <= 0) continue;
                        const int pp = (lp >= 0 && lp < (int)tbl.size()) ? tbl[lp] : -1;
                        if (pp >= 0) {
                            const int v_off = (pp << pshift) + (tok0 - (lp << pshift));
                            CUDA_CHECK(cudaMemcpy(dst.k_q8[f][h].data() + (size_t)tok0 * k_bpt,
                                cache.k_q8[f] + ((size_t)h * cache.kv_vram_cap + v_off) * k_bpt, (size_t)cnt * k_bpt, cudaMemcpyDeviceToHost));
                            CUDA_CHECK(cudaMemcpy(dst.v_q8[f][h].data() + (size_t)tok0 * v_bpt,
                                cache.v_q8[f] + ((size_t)h * cache.kv_vram_cap + v_off) * v_bpt, (size_t)cnt * v_bpt, cudaMemcpyDeviceToHost));
                            CUDA_CHECK(cudaMemcpy(dst.k_sc[f][h].data() + (size_t)tok0 * 8,
                                cache.k_sc[f] + ((size_t)h * cache.kv_vram_cap + v_off) * 8, (size_t)cnt * 8 * sizeof(__half), cudaMemcpyDeviceToHost));
                            CUDA_CHECK(cudaMemcpy(dst.v_sc[f][h].data() + (size_t)tok0 * 8,
                                cache.v_sc[f] + ((size_t)h * cache.kv_vram_cap + v_off) * 8, (size_t)cnt * 8 * sizeof(__half), cudaMemcpyDeviceToHost));
                        } else {
                            if (!uva_slice_valid(f, tok0, cnt)) {
                                dst.valid = false;
                                return;
                            }
                            std::memcpy(dst.k_q8[f][h].data() + (size_t)tok0 * k_bpt,
                                cache.k_q8_uva[f] + ((size_t)h * cache.kv_uva_cap + tok0) * k_bpt, (size_t)cnt * k_bpt);
                            std::memcpy(dst.v_q8[f][h].data() + (size_t)tok0 * v_bpt,
                                cache.v_q8_uva[f] + ((size_t)h * cache.kv_uva_cap + tok0) * v_bpt, (size_t)cnt * v_bpt);
                            std::memcpy(dst.k_sc[f][h].data() + (size_t)tok0 * 8,
                                cache.k_sc_uva[f] + ((size_t)h * cache.kv_uva_cap + tok0) * 8, (size_t)cnt * 8 * sizeof(__half));
                            std::memcpy(dst.v_sc[f][h].data() + (size_t)tok0 * 8,
                                cache.v_sc_uva[f] + ((size_t)h * cache.kv_uva_cap + tok0) * 8, (size_t)cnt * 8 * sizeof(__half));
                        }
                    }
                } else {
                    if (vram_cnt > 0) {
                        CUDA_CHECK(cudaMemcpy(dst.k_q8[f][h].data() + (size_t)vram_start * k_bpt,
                            cache.k_q8[f] + ((size_t)h * cache.kv_vram_cap + vram_start) * k_bpt, (size_t)vram_cnt * k_bpt, cudaMemcpyDeviceToHost));
                        CUDA_CHECK(cudaMemcpy(dst.v_q8[f][h].data() + (size_t)vram_start * v_bpt,
                            cache.v_q8[f] + ((size_t)h * cache.kv_vram_cap + vram_start) * v_bpt, (size_t)vram_cnt * v_bpt, cudaMemcpyDeviceToHost));
                        CUDA_CHECK(cudaMemcpy(dst.k_sc[f][h].data() + (size_t)vram_start * 8,
                            cache.k_sc[f] + ((size_t)h * cache.kv_vram_cap + vram_start) * 8, (size_t)vram_cnt * 8 * sizeof(__half), cudaMemcpyDeviceToHost));
                        CUDA_CHECK(cudaMemcpy(dst.v_sc[f][h].data() + (size_t)vram_start * 8,
                            cache.v_sc[f] + ((size_t)h * cache.kv_vram_cap + vram_start) * 8, (size_t)vram_cnt * 8 * sizeof(__half), cudaMemcpyDeviceToHost));
                    }
                    if (uva_cnt > 0) {
                        int uva_src_off = uva_start - cache.kv_vram_cap;
                        if (!uva_slice_valid(f, uva_src_off, uva_cnt)) {
                            dst.valid = false;
                            return;
                        }
                        std::memcpy(dst.k_q8[f][h].data() + (size_t)uva_start * k_bpt,
                            cache.k_q8_uva[f] + ((size_t)h * cache.kv_uva_cap + uva_src_off) * k_bpt, (size_t)uva_cnt * k_bpt);
                        std::memcpy(dst.v_q8[f][h].data() + (size_t)uva_start * v_bpt,
                            cache.v_q8_uva[f] + ((size_t)h * cache.kv_uva_cap + uva_src_off) * v_bpt, (size_t)uva_cnt * v_bpt);
                        std::memcpy(dst.k_sc[f][h].data() + (size_t)uva_start * 8,
                            cache.k_sc_uva[f] + ((size_t)h * cache.kv_uva_cap + uva_src_off) * 8, (size_t)uva_cnt * 8 * sizeof(__half));
                        std::memcpy(dst.v_sc[f][h].data() + (size_t)uva_start * 8,
                            cache.v_sc_uva[f] + ((size_t)h * cache.kv_uva_cap + uva_src_off) * 8, (size_t)uva_cnt * 8 * sizeof(__half));
                    }
                }
            }
            CUDA_CHECK(cudaMemcpy(dst.qsa_k_raw[f].data(), cache.qsa_k_raw[f], 128 * 128 * 2, cudaMemcpyDeviceToHost));
            int grp_start = in_place ? old_ngrp : 0;
            if (n_grp > grp_start) {
                CUDA_CHECK(cudaMemcpy(dst.qsa_k_cmp[f].data() + (size_t)grp_start * 128,
                    cache.qsa_k_cmp[f] + (size_t)grp_start * 128, (size_t)(n_grp - grp_start) * 128 * 2, cudaMemcpyDeviceToHost));
            }
        }
        dst.has_df = dflash.enabled;
        dst.df_ctx_len = dflash.enabled ? dflash.ctx_len : 0;
        if (dflash.enabled) {
            size_t df_n = (size_t)DF_SLIDING_WIN * DF_KV_HEADS * DF_HEAD_DIM;
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                dst.df_k[l].resize(df_n);
                dst.df_v[l].resize(df_n);
                CUDA_CHECK(cudaMemcpy(dst.df_k[l].data(), dflash.d_k_cache[l], df_n * 2, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(dst.df_v[l].data(), dflash.d_v_cache[l], df_n * 2, cudaMemcpyDeviceToHost));
            }
        }
        dst.last_used = ++prefix_cache_lru_clock;
        dst.valid = true;
    }

    bool restore_prefix_snapshot(int idx) {
        PrefixCache& pc = prefix_cache_pool[idx];
        pc.last_used = ++prefix_cache_lru_clock;
        int plen = pc.prefix_len;
        const bool paged_shared = (cache.d_vram_page_tbl != nullptr && shared_kv_pool.total_pages > 0 &&
                                   bound_slot >= 0 && bound_slot < (int)shared_kv_pool.page_tables.size());
        if (paged_shared) {
            ensure_kv_pages_for_slot(bound_slot, 0, plen);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        int vram_len = std::min(plen, cache.kv_vram_cap);
        int uva_len  = std::max(0, plen - cache.kv_vram_cap);
        if (!paged_shared && uva_len > 0) CUDA_CHECK(cudaStreamSynchronize(stream));
        ple_cpu.set_ctx(pc.ple_p1, pc.ple_p2);
        CUDA_CHECK(cudaMemcpyAsync(cache.ple_conv, pc.ple_conv.data(), 9 * CH * 2, cudaMemcpyHostToDevice, stream));
        bool gdn_ev_pending[2] = {false, false};
        const size_t gdn_layer_bytes = (size_t)32 * 128 * 128 * sizeof(float);
        if (pc.gdn_rec_q8_mode) {
            for (int b = 0; b < 2; ++b) {
                if (!gdn_restore_stage[b]) {
                    CUDA_CHECK(cudaMallocHost(&gdn_restore_stage[b], gdn_layer_bytes));
                }
                if (!gdn_restore_ev[b]) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&gdn_restore_ev[b], cudaEventDisableTiming));
                }
            }
        }
        int stage_idx = 0;
        for (int g = 0; g < 40; ++g) {
            if (!cache.gdn_conv[g]) continue;
            CUDA_CHECK(cudaMemcpyAsync(cache.gdn_conv[g], pc.gdn_conv[g].data(), 3 * CH * 2, cudaMemcpyHostToDevice, stream));
            if (pc.gdn_rec_q8_mode) {
                if (gdn_ev_pending[stage_idx]) {
                    CUDA_CHECK(cudaEventSynchronize(gdn_restore_ev[stage_idx]));
                    gdn_ev_pending[stage_idx] = false;
                }
                zako::gdn_dequantize_per_v_q8_to_f32(
                    pc.gdn_rec_q8[g].data(), pc.gdn_rec_sc[g].data(), gdn_restore_stage[stage_idx], 32, 128, 128);
                CUDA_CHECK(cudaMemcpyAsync(cache.gdn_rec[g], gdn_restore_stage[stage_idx], gdn_layer_bytes, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaEventRecord(gdn_restore_ev[stage_idx], stream));
                gdn_ev_pending[stage_idx] = true;
                stage_idx ^= 1;
            } else {
                CUDA_CHECK(cudaMemcpyAsync(cache.gdn_rec[g], pc.gdn_rec_fp32[g].data(), gdn_layer_bytes, cudaMemcpyHostToDevice, stream));
            }
        }
        if (pc.gdn_rec_q8_mode) {
            for (int b = 0; b < 2; ++b) {
                if (gdn_ev_pending[b]) CUDA_CHECK(cudaEventSynchronize(gdn_restore_ev[b]));
            }
        }
        const size_t v_bpt = cache.kv_bpt_v();
        int n_grp = (plen + 3) / 4;
        for (int f = 0; f < 10; ++f) {
            const size_t k_bpt = cache.kv_bpt_k(f);
            for (int h = 0; h < 2; ++h) {
                if (paged_shared) {
                    const auto& tbl = shared_kv_pool.page_tables[bound_slot];
                    const int pshift = cache.kv_page_shift;
                    const int lp1 = (plen - 1) >> pshift;
                    for (int lp = 0; lp <= lp1; ++lp) {
                        const int tok0 = lp << pshift;
                        const int tok1 = std::min(plen, (lp + 1) << pshift);
                        const int cnt = tok1 - tok0;
                        if (cnt <= 0) continue;
                        const int pp = (lp >= 0 && lp < (int)tbl.size()) ? tbl[lp] : -1;
                        if (pp >= 0) {
                            const int v_off = pp << pshift;
                            CUDA_CHECK(cudaMemcpyAsync(cache.k_q8[f] + ((size_t)h * cache.kv_vram_cap + v_off) * k_bpt,
                                pc.k_q8[f][h].data() + (size_t)tok0 * k_bpt, (size_t)cnt * k_bpt, cudaMemcpyHostToDevice, stream));
                            CUDA_CHECK(cudaMemcpyAsync(cache.v_q8[f] + ((size_t)h * cache.kv_vram_cap + v_off) * v_bpt,
                                pc.v_q8[f][h].data() + (size_t)tok0 * v_bpt, (size_t)cnt * v_bpt, cudaMemcpyHostToDevice, stream));
                            CUDA_CHECK(cudaMemcpyAsync(cache.k_sc[f] + ((size_t)h * cache.kv_vram_cap + v_off) * 8,
                                pc.k_sc[f][h].data() + (size_t)tok0 * 8, (size_t)cnt * 8 * sizeof(__half), cudaMemcpyHostToDevice, stream));
                            CUDA_CHECK(cudaMemcpyAsync(cache.v_sc[f] + ((size_t)h * cache.kv_vram_cap + v_off) * 8,
                                pc.v_sc[f][h].data() + (size_t)tok0 * 8, (size_t)cnt * 8 * sizeof(__half), cudaMemcpyHostToDevice, stream));
                        } else {
                            if (!uva_slice_valid(f, tok0, cnt)) {
                                cache.reset(stream);
                                ple_cpu.reset_ctx();
                                dflash.reset(stream);
                                return false;
                            }
                            std::memcpy(cache.k_q8_uva[f] + ((size_t)h * cache.kv_uva_cap + tok0) * k_bpt,
                                pc.k_q8[f][h].data() + (size_t)tok0 * k_bpt, (size_t)cnt * k_bpt);
                            std::memcpy(cache.v_q8_uva[f] + ((size_t)h * cache.kv_uva_cap + tok0) * v_bpt,
                                pc.v_q8[f][h].data() + (size_t)tok0 * v_bpt, (size_t)cnt * v_bpt);
                            std::memcpy(cache.k_sc_uva[f] + ((size_t)h * cache.kv_uva_cap + tok0) * 8,
                                pc.k_sc[f][h].data() + (size_t)tok0 * 8, (size_t)cnt * 8 * sizeof(__half));
                            std::memcpy(cache.v_sc_uva[f] + ((size_t)h * cache.kv_uva_cap + tok0) * 8,
                                pc.v_sc[f][h].data() + (size_t)tok0 * 8, (size_t)cnt * 8 * sizeof(__half));
                        }
                    }
                } else {
                    if (vram_len > 0) {
                        CUDA_CHECK(cudaMemcpyAsync(cache.k_q8[f] + (size_t)h * cache.kv_vram_cap * k_bpt,
                            pc.k_q8[f][h].data(), (size_t)vram_len * k_bpt, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(cache.v_q8[f] + (size_t)h * cache.kv_vram_cap * v_bpt,
                            pc.v_q8[f][h].data(), (size_t)vram_len * v_bpt, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(cache.k_sc[f] + (size_t)h * cache.kv_vram_cap * 8,
                            pc.k_sc[f][h].data(), (size_t)vram_len * 8 * sizeof(__half), cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(cache.v_sc[f] + (size_t)h * cache.kv_vram_cap * 8,
                            pc.v_sc[f][h].data(), (size_t)vram_len * 8 * sizeof(__half), cudaMemcpyHostToDevice, stream));
                    }
                    if (uva_len > 0) {
                        if (!uva_slice_valid(f, 0, uva_len)) {
                            cache.reset(stream);
                            ple_cpu.reset_ctx();
                            dflash.reset(stream);
                            return false;
                        }
                        std::memcpy(cache.k_q8_uva[f] + (size_t)h * cache.kv_uva_cap * k_bpt,
                            pc.k_q8[f][h].data() + (size_t)vram_len * k_bpt, (size_t)uva_len * k_bpt);
                        std::memcpy(cache.v_q8_uva[f] + (size_t)h * cache.kv_uva_cap * v_bpt,
                            pc.v_q8[f][h].data() + (size_t)vram_len * v_bpt, (size_t)uva_len * v_bpt);
                        std::memcpy(cache.k_sc_uva[f] + (size_t)h * cache.kv_uva_cap * 8,
                            pc.k_sc[f][h].data() + (size_t)vram_len * 8, (size_t)uva_len * 8 * sizeof(__half));
                        std::memcpy(cache.v_sc_uva[f] + (size_t)h * cache.kv_uva_cap * 8,
                            pc.v_sc[f][h].data() + (size_t)vram_len * 8, (size_t)uva_len * 8 * sizeof(__half));
                    }
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(cache.qsa_k_raw[f], pc.qsa_k_raw[f].data(), 128 * 128 * 2, cudaMemcpyHostToDevice, stream));
            if (n_grp > 0) {
                CUDA_CHECK(cudaMemcpyAsync(cache.qsa_k_cmp[f], pc.qsa_k_cmp[f].data(), (size_t)n_grp * 128 * 2, cudaMemcpyHostToDevice, stream));
            }
            if (n_grp < cache.max_groups) {
                CUDA_CHECK(cudaMemsetAsync(cache.qsa_k_cmp[f] + (size_t)n_grp * 128, 0,
                    (size_t)(cache.max_groups - n_grp) * 128 * 2, stream));
            }
        }
        if (dflash.enabled && pc.has_df) {
            size_t df_n = (size_t)DF_SLIDING_WIN * DF_KV_HEADS * DF_HEAD_DIM;
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                CUDA_CHECK(cudaMemcpyAsync(dflash.d_k_cache[l], pc.df_k[l].data(), df_n * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(dflash.d_v_cache[l], pc.df_v[l].data(), df_n * 2, cudaMemcpyHostToDevice, stream));
            }
            dflash.ctx_len = pc.df_ctx_len;
        } else if (dflash.enabled) {
            dflash.reset(stream);
        }
        cache.seen_tokens = plen;
        prefix_cache_hits++;
        return true;
    }

    struct PrefillState {
        std::vector<int64_t> prompt_ids;
        std::vector<std::pair<int, int>> chunks;
        size_t ci = 0;
        int total = 0;
        int start_off = 0;
        int matched_idx = -1;
        int snap_boundary = 0;
        int base_boundary = -1;
        int df_win_start = 0;
        bool cache_hit = false;
        bool want_snapshot = false;
        bool initialized = false;
        uint32_t cached_tokens = 0;
        double pf_cpu_s = 0.0;
        std::chrono::steady_clock::time_point t_pf_all0;
        int remaining_tokens() const {
            if (!initialized) return total;
            return (ci < chunks.size()) ? (total - chunks[ci].first) : 0;
        }
    };

    bool prefill_begin_state(PrefillState& ps, std::vector<int64_t>&& pids) {
        static constexpr int CONTEXT_SAFETY_MARGIN = 16;
        const int max_prompt_len = std::max(1, cache.max_seq - CONTEXT_SAFETY_MARGIN);
        if (pids.empty() || static_cast<int>(pids.size()) >= max_prompt_len) return false;
        ps = PrefillState{};
        ps.prompt_ids = std::move(pids);
        ps.total = static_cast<int>(ps.prompt_ids.size());
        ps.t_pf_all0 = std::chrono::steady_clock::now();
        last_cached_tokens = 0;

        ps.matched_idx = prefix_cache_enabled ? find_best_prefix_slot(ps.prompt_ids) : -1;
        if (ps.matched_idx >= 0 && restore_prefix_snapshot(ps.matched_idx)) {
            ps.start_off = cache.seen_tokens;
            ps.cached_tokens = static_cast<uint32_t>(std::min(ps.start_off, ps.total));
            last_cached_tokens = ps.cached_tokens;
            ps.cache_hit = true;
        } else {
            ps.matched_idx = -1;
            cache.reset(stream);
            ple_cpu.reset_ctx();
            dflash.reset(stream);
        }
        CUDA_CHECK(cudaMemsetAsync(d_exp_counts, 0, 40 * 256 * 4, stream));
        exp_counts_pin_primed = false;

        ps.want_snapshot = prefix_cache_enabled && prefix_cache_fits(ps.total - 1) &&
                           (!ps.cache_hit || (ps.total - 1 - ps.start_off) >= 256);
        ps.snap_boundary = ps.want_snapshot
            ? ((ps.total - 1 >= MAX_CHUNK) ? (((ps.total - 1) / MAX_CHUNK) * MAX_CHUNK) : (ps.total - 1))
            : ps.total;
        if (ps.want_snapshot && !ps.cache_hit && ps.total >= 2 * MAX_CHUNK) {
            static constexpr int64_t IM_START_ID = 248045;
            int im_seen = 0, turn_pos = -1;
            for (int i = ps.total - 1; i >= 0; --i) {
                if (ps.prompt_ids[i] == IM_START_ID && ++im_seen == 2) { turn_pos = i; break; }
            }
            if (turn_pos >= MAX_CHUNK) {
                int cand = (turn_pos / MAX_CHUNK) * MAX_CHUNK;
                if (cand >= MAX_CHUNK && cand < ps.snap_boundary && prefix_cache_fits(cand)) {
                    if (ps.snap_boundary - cand < 256) ps.snap_boundary = cand;
                    else ps.base_boundary = cand;
                }
            }
        }
        ps.df_win_start = dump_dflash_fp ? 0 : std::max(0, ps.total - DF_SLIDING_WIN);
        for (int off = ps.start_off; off < ps.total; ) {
            int step_cap = pf_chunk;
            if (ps.base_boundary > 0 && off < ps.base_boundary && off + step_cap > ps.base_boundary)
                step_cap = ps.base_boundary - off;
            if (ps.want_snapshot && off < ps.snap_boundary && off + step_cap > ps.snap_boundary)
                step_cap = ps.snap_boundary - off;
            int chunk = std::min(step_cap, ps.total - off);
            ps.chunks.push_back({off, chunk});
            off += chunk;
        }
        ps.initialized = true;
        return !ps.chunks.empty();
    }

    int prefill_step_chunk(
        PrefillState& ps,
        const SamplingParams& sp,
        const std::unordered_map<int, int>& token_counts,
        std::mt19937_64& rng,
        zako_grammar::JsonGrammarMask* grammar,
        int& out_tok
    ) {
        if (!ps.initialized || ps.ci >= ps.chunks.size()) return -1;
        const int off = ps.chunks[ps.ci].first;
        const int chunk = ps.chunks[ps.ci].second;
        const bool is_last = (ps.ci + 1 == ps.chunks.size());

        auto tc0 = std::chrono::steady_clock::now();
        ple_cpu.lookup_bf16_overlapped(ps.prompt_ids.data() + off, chunk, h_ple_emb_pin, [&]() {
            embed_cpu.lookup_bf16(ps.prompt_ids.data() + off, chunk, h_x_emb_pin);
        });
        ps.pf_cpu_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();

        CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, static_cast<size_t>(chunk) * H * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, static_cast<size_t>(chunk) * H * 2, cudaMemcpyHostToDevice, stream));
        const bool use_df_tc = (dflash.enabled && !dump_dflash_fp && (off + chunk > ps.df_win_start));
        const int df_tap_skip = use_df_tc ? std::max(0, ps.df_win_start - off) : -1;
        const int df_tap_n = use_df_tc ? (chunk - df_tap_skip) : 0;
        run_body(chunk, cache.seen_tokens, nullptr, is_last, false, false, 0, df_tap_skip, df_tap_n);
        cache.seen_tokens += chunk;

        if (ps.base_boundary > 0 && cache.seen_tokens == ps.base_boundary) {
            save_prefix_snapshot(ps.prompt_ids.data(), ps.base_boundary, -1);
            if (!prefix_cache_pool.empty() && prefix_cache_pool.back().valid &&
                prefix_cache_pool.back().prefix_len == ps.base_boundary) {
                ps.matched_idx = static_cast<int>(prefix_cache_pool.size()) - 1;
            }
        }
        if (ps.want_snapshot && cache.seen_tokens == ps.snap_boundary) {
            save_prefix_snapshot(ps.prompt_ids.data(), ps.snap_boundary, ps.matched_idx);
        }
        ps.ci++;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!is_last) return 0;

        double pf_wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ps.t_pf_all0).count();
        if (ps.total >= 256) {
            fprintf(stderr, "[PREFILL %d] cache_hit=%d start=%d cpu_emb_ple=%.3fs wall=%.3fs (wall_tps=%.1f)\n",
                    ps.total, (int)ps.cache_hit, ps.start_off, ps.pf_cpu_s, pf_wall_s,
                    static_cast<double>(ps.total) / std::max(1e-6, pf_wall_s));
        }
        bool in_think = sp.detect_in_think_from_prompt(ps.prompt_ids);
        out_tok = sample_next_token(sp, token_counts, rng, in_think, grammar);
        return (out_tok >= 0) ? 1 : -1;
    }

    int prefill(const std::vector<int64_t>& prompt_ids, const SamplingParams& sp, const std::unordered_map<int, int>& token_counts, std::mt19937_64& rng, zako_grammar::JsonGrammarMask* grammar = nullptr) {
        last_cached_tokens = 0;
        static constexpr int CONTEXT_SAFETY_MARGIN = 16;
        int max_prompt_len = std::max(1, cache.max_seq - CONTEXT_SAFETY_MARGIN);
        if (prompt_ids.empty() || (int)prompt_ids.size() >= max_prompt_len) {
            fprintf(stderr, "[ERROR] Context overflow: prompt_len=%zu >= max_seq-%d (%d)\n",
                    prompt_ids.size(), CONTEXT_SAFETY_MARGIN, max_prompt_len);
            return -1;
        }
        int total = (int)prompt_ids.size();
        int start_off = 0;
        bool cache_hit = false;
        int matched_idx = prefix_cache_enabled ? find_best_prefix_slot(prompt_ids) : -1;
        if (matched_idx >= 0) {
            restore_prefix_snapshot(matched_idx);
            start_off = cache.seen_tokens;
            last_cached_tokens = std::min(start_off, total);
            cache_hit = true;
        } else {
            cache.reset(stream);
            ple_cpu.reset_ctx();
            dflash.reset(stream);
        }
        CUDA_CHECK(cudaMemsetAsync(d_exp_counts, 0, 40 * 256 * 4, stream));
        exp_counts_pin_primed = false;

        bool want_snapshot = prefix_cache_enabled && prefix_cache_fits(total - 1) && (!cache_hit || (total - 1 - start_off) >= 256);
        int snap_boundary = want_snapshot
            ? ((total - 1 >= MAX_CHUNK) ? (((total - 1) / MAX_CHUNK) * MAX_CHUNK) : (total - 1))
            : total;
        int base_boundary = -1;
        if (want_snapshot && !cache_hit && total >= 2 * MAX_CHUNK) {
            static constexpr int64_t IM_START_ID = 248045;
            int im_seen = 0;
            int turn_pos = -1;
            for (int i = total - 1; i >= 0; --i) {
                if (prompt_ids[i] == IM_START_ID) {
                    if (++im_seen == 2) { turn_pos = i; break; }
                }
            }
            if (turn_pos >= MAX_CHUNK) {
                int cand = (turn_pos / MAX_CHUNK) * MAX_CHUNK;
                if (cand >= MAX_CHUNK && cand < snap_boundary && prefix_cache_fits(cand)) {
                    if (snap_boundary - cand < 256) {
                        snap_boundary = cand;
                    } else {
                        base_boundary = cand;
                    }
                }
            }
        }
        if (dump_dflash_fp) dump_dflash_seq_start();
        int df_win_start = dump_dflash_fp ? 0 : std::max(0, total - DF_SLIDING_WIN);

        // Wave 10: Double-buffered async CPU embed/PLE thread overlapping 100% with GPU run_body
        // Wave 18: Streaming TC DFlash2 tap accumulation removes MAX_CHUNK=128 clamp for non-dump prefill!
        std::vector<std::pair<int,int>> chunks;
        for (int off = start_off; off < total; ) {
            int step_cap = pf_chunk;
            if (dflash.enabled && dump_dflash_fp) {
                if (off >= df_win_start) step_cap = MAX_CHUNK;
                else if (off + step_cap > df_win_start) step_cap = df_win_start - off;
            }
            if (base_boundary > 0 && off < base_boundary && off + step_cap > base_boundary) {
                step_cap = base_boundary - off;
            }
            if (want_snapshot && off < snap_boundary && off + step_cap > snap_boundary) {
                step_cap = snap_boundary - off;
            }
            int chunk = std::min(step_cap, total - off);
            chunks.push_back({off, chunk});
            off += chunk;
        }
        cudaEvent_t h2d_ev[2] = {nullptr, nullptr};
        if (chunks.size() > 1) {
            CUDA_CHECK(cudaEventCreateWithFlags(&h2d_ev[0], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&h2d_ev[1], cudaEventDisableTiming));
        }
        uint16_t* x_buf[2] = {h_x_emb_pin, h_x_emb_alt};
        uint16_t* p_buf[2] = {h_ple_emb_pin, h_ple_emb_alt};

        auto t_pf_all0 = std::chrono::steady_clock::now();
        double pf_cpu_s = 0.0;
        bool slot_in_use[2] = {false, false};
        std::thread prefetch_thr;

        if (!chunks.empty()) {
            auto tc0 = std::chrono::steady_clock::now();
            ple_cpu.lookup_bf16_overlapped(prompt_ids.data() + chunks[0].first, chunks[0].second, p_buf[0], [&]() {
                embed_cpu.lookup_bf16(prompt_ids.data() + chunks[0].first, chunks[0].second, x_buf[0]);
            });
            pf_cpu_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
        }
        for (size_t ci = 0; ci < chunks.size(); ++ci) {
            int off = chunks[ci].first;
            int chunk = chunks[ci].second;
            int slot = (int)(ci & 1);
            bool is_last = (ci + 1 == chunks.size());
            if (prefetch_thr.joinable()) {
                auto tw0 = std::chrono::steady_clock::now();
                prefetch_thr.join();
                pf_cpu_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
            }
            CUDA_CHECK(cudaMemcpyAsync(d_x_emb, x_buf[slot], (size_t)chunk * H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, p_buf[slot], (size_t)chunk * H * 2, cudaMemcpyHostToDevice, stream));
            if (h2d_ev[slot]) {
                CUDA_CHECK(cudaEventRecord(h2d_ev[slot], stream));
                slot_in_use[slot] = true;
            }
            if (debug_norms && off == 0) {
                double xn = 0, pn = 0;
                for (int i = 0; i < H; ++i) {
                    double xv = bf16_to_f32_cpu(x_buf[slot][i]); xn += xv * xv;
                    double pv = bf16_to_f32_cpu(p_buf[slot][i]); pn += pv * pv;
                }
                fprintf(stderr, "DBG x_emb[0,:4]: [%.5f, %.5f, %.5f, %.5f] norm=%.5f\n",
                        bf16_to_f32_cpu(x_buf[slot][0]), bf16_to_f32_cpu(x_buf[slot][1]), bf16_to_f32_cpu(x_buf[slot][2]), bf16_to_f32_cpu(x_buf[slot][3]), std::sqrt(xn));
                fprintf(stderr, "DBG ple_emb[0,:4]: [%.5f, %.5f, %.5f, %.5f] norm=%.5f\n",
                        bf16_to_f32_cpu(p_buf[slot][0]), bf16_to_f32_cpu(p_buf[slot][1]), bf16_to_f32_cpu(p_buf[slot][2]), bf16_to_f32_cpu(p_buf[slot][3]), std::sqrt(pn));
            }
            if (ci + 1 < chunks.size()) {
                int next_off = chunks[ci + 1].first;
                int next_len = chunks[ci + 1].second;
                int next_slot = (int)((ci + 1) & 1);
                if (slot_in_use[next_slot]) {
                    CUDA_CHECK(cudaEventSynchronize(h2d_ev[next_slot]));
                }
                prefetch_thr = std::thread([this, &prompt_ids, next_off, next_len, xb = x_buf[next_slot], pb = p_buf[next_slot]]() {
                    ple_cpu.lookup_bf16_overlapped(prompt_ids.data() + next_off, next_len, pb, [&]() {
                        embed_cpu.lookup_bf16(prompt_ids.data() + next_off, next_len, xb);
                    });
                });
            }
            static bool prof_pf = (std::getenv("ZAKO_PROF_PF") != nullptr);
            bool use_df_tc = (dflash.enabled && !dump_dflash_fp && (off + chunk > df_win_start));
            int df_tap_skip = use_df_tc ? std::max(0, df_win_start - off) : -1;
            int df_tap_n    = use_df_tc ? (chunk - df_tap_skip) : 0;
            run_body(chunk, cache.seen_tokens, nullptr, is_last, false, prof_pf && ci == 0, 0, df_tap_skip, df_tap_n);
            if (use_df_tc) {
                // Committed inside run_body() before lm_head (d_df_ctx_f32 aliases d_logits with 0 extra VRAM)
            } else if (dflash.enabled && (off + chunk > df_win_start)) {
                dflash.commit_ctx(chunk, nullptr, cache.seen_tokens, stream, 0);
                if (dump_dflash_fp) dump_dflash_tokens(prompt_ids.data() + off, chunk, 1);
            }
            cache.seen_tokens += chunk;
            if (base_boundary > 0 && cache.seen_tokens == base_boundary) {
                save_prefix_snapshot(prompt_ids.data(), base_boundary, -1);
                if (!prefix_cache_pool.empty() && prefix_cache_pool.back().valid &&
                    prefix_cache_pool.back().prefix_len == base_boundary) {
                    matched_idx = (int)prefix_cache_pool.size() - 1;
                }
            }
            if (want_snapshot && cache.seen_tokens == snap_boundary) {
                save_prefix_snapshot(prompt_ids.data(), snap_boundary, matched_idx);
            }
        }
        if (prefetch_thr.joinable()) prefetch_thr.join();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double pf_wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf_all0).count();
        if (h2d_ev[0]) { cudaEventDestroy(h2d_ev[0]); cudaEventDestroy(h2d_ev[1]); }
        if (total >= 256) fprintf(stderr, "[PREFILL %d] cache_hit=%d start=%d cpu_emb_ple=%.3fs wall=%.3fs (wall_tps=%.1f)\n", total, (int)cache_hit, start_off, pf_cpu_s, pf_wall_s, (double)total / std::max(1e-6, pf_wall_s));
        bool in_think = sp.detect_in_think_from_prompt(prompt_ids);
        return sample_next_token(sp, token_counts, rng, in_think, grammar);
    }

    void capture_decode_graph() {
        if (graph_ready) return;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, H * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, H * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, 4, cudaMemcpyHostToDevice, stream));
        run_body(1, 0, d_pos_t1, true);
        CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamEndCapture(stream, &decode_graph));
        CUDA_CHECK(cudaGraphInstantiate(&decode_graph_exec, decode_graph, nullptr, nullptr, 0));
        graph_ready = true;
    }

    // Single-token decode step (100% CUDA-Graph accelerated — 1 single graph launch/tok!)
    double acc_emb_s = 0.0, acc_ple_s = 0.0, acc_gpu_s = 0.0;
    int acc_steps = 0;

    int decode_step(int64_t tok_id, const SamplingParams& sp, const std::unordered_map<int, int>& token_counts, std::mt19937_64& rng, bool use_graph = true, bool in_think = false, zako_grammar::JsonGrammarMask* grammar = nullptr) {
        if (cache.seen_tokens >= cache.max_seq) return -1;
        auto t0 = std::chrono::steady_clock::now();
        ple_cpu.lookup_bf16_overlapped(&tok_id, 1, h_ple_emb_pin, [&]() {
            embed_cpu.lookup_bf16(&tok_id, 1, h_x_emb_pin);
        });
        auto t1 = std::chrono::steady_clock::now();
        auto t2 = std::chrono::steady_clock::now();
        *h_pos_pin = cache.seen_tokens;

        int out_tok;
        const bool use_grammar = (grammar != nullptr && grammar->mode() != zako_grammar::GrammarMode::NONE);
        const bool raw_need_sample = !(sp.effective_temperature(in_think) <= 1e-6f && !sp.has_penalties());
        const bool need_sample = raw_need_sample || use_grammar;
        if (raw_need_sample && !spec_sample_graphs_ready) capture_spec_sample_graphs();
        if (use_graph) {
            if (!graph_ready) capture_decode_graph();
            CUDA_CHECK(cudaGraphLaunch(decode_graph_exec, stream));
            if (!need_sample) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                out_tok = *h_out_tok_pin;
            } else {
                out_tok = sample_next_token(sp, token_counts, rng, in_think, grammar);
            }
        } else {
            CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, H * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_t1, h_pos_pin, 4, cudaMemcpyHostToDevice, stream));
            run_body(1, 0, d_pos_t1, true);
            out_tok = sample_next_token(sp, token_counts, rng, in_think, grammar);
        }
        auto t3 = std::chrono::steady_clock::now();
        acc_emb_s += std::chrono::duration<double>(t1 - t0).count();
        acc_ple_s += std::chrono::duration<double>(t2 - t1).count();
        acc_gpu_s += std::chrono::duration<double>(t3 - t2).count();
        acc_steps++;
        cache.seen_tokens += 1;
        return out_tok;
    }

    int sample_batch_row(
        int row,
        const SamplingParams& sp,
        const std::unordered_map<int, int>& token_counts,
        std::mt19937_64& rng,
        bool in_think = false,
        zako_grammar::JsonGrammarMask* grammar = nullptr
    ) {
        const float eff_temp = sp.effective_temperature(in_think);
        const bool use_grammar = (grammar != nullptr && grammar->mode() != zako_grammar::GrammarMode::NONE);
        if (!use_grammar && eff_temp <= 1e-6f && !sp.has_penalties()) {
            return h_out_tok_pin[row];
        }
        CUDA_CHECK(cudaMemcpy(h_logits_pin, d_logits + (size_t)row * VOCAB, (size_t)VOCAB * sizeof(float), cudaMemcpyDeviceToHost));
        if (use_grammar) {
            if (grammar_mask_buf.vocab_size() != VOCAB) {
                CUDA_CHECK(grammar_mask_buf.allocate(VOCAB, 1));
            }
            const int n_allowed = grammar->build_bitmask(grammar_mask_buf.host_ptr(0));
            if (n_allowed > 0) {
                const uint32_t* mask = grammar_mask_buf.host_ptr(0);
                for (int i = 0; i < VOCAB; ++i) {
                    if (((mask[i >> 5] >> (i & 31)) & 1u) == 0u) h_logits_pin[i] = -1e30f;
                }
            }
        }
        if (eff_temp <= 1e-6f && !sp.has_penalties()) {
            int best = 0;
            float bv = h_logits_pin[0];
            for (int i = 1; i < VOCAB; ++i) {
                if (h_logits_pin[i] > bv) { bv = h_logits_pin[i]; best = i; }
            }
            return best;
        }
        std::vector<CandProb> dist;
        build_target_dist(h_logits_pin, sp, token_counts, dist, in_think);
        return sample_from_dist(dist, rng);
    }

    std::vector<int> decode_batch_step(
        const std::vector<int>& slots,
        const std::vector<int64_t>& tok_ids,
        const std::vector<const SamplingParams*>& sps,
        const std::vector<const std::unordered_map<int, int>*>& counts,
        const std::vector<std::mt19937_64*>& rngs,
        const std::vector<bool>& in_thinks,
        const std::vector<zako_grammar::JsonGrammarMask*>& grammars
    ) {
        const int B = static_cast<int>(slots.size());
        std::vector<int> out(B, -1);
        if (B <= 0) return out;
        if (B == 1) {
            bind_slot(slots[0]);
            out[0] = decode_step(tok_ids[0], *sps[0], *counts[0], *rngs[0], false, in_thinks[0], grammars[0]);
            sync_bound_slot();
            return out;
        }
        std::vector<int> batch_pos(B);
        for (int b = 0; b < B; ++b) {
            batch_pos[b] = slot_caches[slots[b]].seen_tokens;
            if (batch_pos[b] >= slot_caches[slots[b]].max_seq) return out;
            ensure_kv_pages_for_slot(slots[b], batch_pos[b], batch_pos[b] + 1);
        }
        std::vector<int64_t> batch_ple_p0(B);
        std::vector<int64_t> batch_ple_p1(B);
        for (int b = 0; b < B; ++b) {
            batch_ple_p0[b] = slot_caches[slots[b]].ple_p0;
            batch_ple_p1[b] = slot_caches[slots[b]].ple_p1;
        }
        ple_cpu.lookup_bf16_batch_independent_overlapped(
            tok_ids.data(), B, batch_ple_p0.data(), batch_ple_p1.data(), h_ple_emb_pin, [&]() {
                embed_cpu.lookup_bf16(tok_ids.data(), B, h_x_emb_pin);
            });
        for (int b = 0; b < B; ++b) {
            slot_caches[slots[b]].ple_p0 = batch_ple_p0[b];
            slot_caches[slots[b]].ple_p1 = batch_ple_p1[b];
        }
        CUDA_CHECK(cudaMemcpyAsync(d_x_emb, h_x_emb_pin, (size_t)B * H * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pin, (size_t)B * H * 2, cudaMemcpyHostToDevice, stream));
        bool all_greedy = true;
        bool all_topk64 = (B <= MAX_VERIFY_T);
        int max_k = 1;
        for (int b = 0; b < B; ++b) {
            const auto& sp = *sps[b];
            const float eff_temp = sp.effective_temperature(in_thinks[b]);
            const bool use_grammar = (grammars[b] != nullptr && grammars[b]->mode() != zako_grammar::GrammarMode::NONE);
            const bool is_greedy = (!use_grammar && eff_temp <= 1e-6f && !sp.has_penalties());
            if (!is_greedy) all_greedy = false;
            if (!is_greedy) {
                if (use_grammar || sp.has_penalties() || sp.top_k <= 0 || sp.top_k > lamq::kLamqTopKMax) {
                    all_topk64 = false;
                } else if (sp.top_k > max_k) {
                    max_k = sp.top_k;
                }
            }
        }
        const int need_logits = all_greedy ? 0 : 1;
        run_body(B, 0, nullptr, true, false, false, need_logits, -1, 0, slots.data(), batch_pos.data());
        if (!all_greedy && all_topk64) {
            run_gpu_topk64_batch(B, max_k);
            CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<CandProb> dist;
            for (int b = 0; b < B; ++b) {
                const auto& sp = *sps[b];
                const float eff_temp = sp.effective_temperature(in_thinks[b]);
                if (eff_temp <= 1e-6f) {
                    out[b] = h_out_tok_pin[b];
                } else {
                    build_dist_from_sorted_topk(
                        h_scand_v_pin + (size_t)b * max_k,
                        h_scand_i_pin + (size_t)b * max_k,
                        sp.top_k, sp, dist, in_thinks[b]);
                    out[b] = sample_from_dist(dist, *rngs[b]);
                }
                slot_caches[slots[b]].seen_tokens += 1;
            }
        } else {
            CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pin, d_out_tok, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int b = 0; b < B; ++b) {
                out[b] = sample_batch_row(b, *sps[b], *counts[b], *rngs[b], in_thinks[b], grammars[b]);
                slot_caches[slots[b]].seen_tokens += 1;
            }
        }
        cache.seen_tokens = slot_caches[bound_slot].seen_tokens;
        cache.ple_p0 = slot_caches[bound_slot].ple_p0;
        cache.ple_p1 = slot_caches[bound_slot].ple_p1;
        ple_cpu.set_ctx(cache.ple_p0, cache.ple_p1);
        acc_steps += B;
        return out;
    }
