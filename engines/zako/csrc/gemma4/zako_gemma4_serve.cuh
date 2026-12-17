#pragma once

#include "zako_gemma4_types.cuh"

namespace gemma4 {

inline zako_grammar::GrammarMode Gemma4Engine::parse_grammar_mode_str(const std::string& s) {
    if (s == "json_object" || s == "json" || s == "object") {
        return zako_grammar::GrammarMode::JSON_OBJECT;
    }
    if (s == "json_value" || s == "value") {
        return zako_grammar::GrammarMode::JSON_VALUE;
    }
    return zako_grammar::GrammarMode::NONE;
}

inline void Gemma4Engine::parse_csv_strings(const std::string& csv, std::vector<std::string>& out) {
    out.clear();
    if (csv.empty() || csv == "-") return;
    size_t pos = 0;
    while (pos < csv.size()) {
        size_t c = csv.find(',', pos);
        if (c == std::string::npos) c = csv.size();
        if (c > pos) out.push_back(csv.substr(pos, c - pos));
        if (c == csv.size()) break;
        pos = c + 1;
    }
}

inline bool Gemma4Engine::parse_i32_csv_local(const std::string& csv, std::vector<int32_t>& out) {
    out.clear();
    if (csv.empty()) return false;
    size_t pos = 0;
    while (pos < csv.size()) {
        size_t c = csv.find(',', pos);
        if (c == std::string::npos) c = csv.size();
        if (c == pos) return false;
        std::string tok = csv.substr(pos, c - pos);
        char* end = nullptr;
        long v = std::strtol(tok.c_str(), &end, 10);
        if (!end || *end != '\0') return false;
        out.push_back(static_cast<int32_t>(v));
        if (c == csv.size()) break;
        pos = c + 1;
    }
    return !out.empty();
}

inline int Gemma4Engine::run_serve_batch(const SamplingParams& default_sp) {
    std::vector<int32_t> eos_ids = {cfg.eos_token_id, cfg.eot_token_id};
    const int slot_seq_cap = use_paged_global_kv
        ? max_seq
        : ((total_kv_slots > 1)
            ? std::max(64, (max_seq / total_kv_slots) & ~15)
            : max_seq);

    slot_scheduler.init(max_batch_slots, max_parked_slots);
    IdleKvRetention slot_retention;
    slot_retention.init(total_kv_slots, max_batch_slots, max_parked_slots);

    if (static_cast<int>(slot_prefix_caches.size()) < total_kv_slots) {
        const int sliding_cache_cap = std::min(max_seq, cfg.sliding_window + chunk_cap);
        slot_prefix_caches.resize(static_cast<size_t>(total_kv_slots));
        for (int sid = 0; sid < total_kv_slots; ++sid) {
            slot_prefix_caches[static_cast<size_t>(sid)].configure(cfg.sliding_window, sliding_cache_cap);
            slot_prefix_caches[static_cast<size_t>(sid)].load_env_override();
        }
    }

    std::vector<zako_grammar::BatchSlotState> slots(static_cast<size_t>(total_kv_slots));
    for (int sid = 0; sid < total_kv_slots; ++sid) {
        auto& s = slots[static_cast<size_t>(sid)];
        s.slot_id        = sid;
        s.status         = zako_grammar::SlotStatus::IDLE;
        s.kv_slot_offset = sid * slot_seq_cap;
        if (vocab_loaded) {
            s.grammar.init(vocab_pieces, eos_ids);
        }
    }
    bool slot_grammars_inited = vocab_loaded;

    struct SlotRuntime {
        SamplingParams sp{};
        uint64_t rng = 42ULL;
        std::unordered_map<int32_t, int> token_counts;
        std::vector<ProbCand> scratch_dist;
        int32_t next_tok = 0;
        int pos = 0;
        int prematched_reuse_len = 0;
        int64_t prefix_hit_ns = 0;
        double pf_tps = 0.0;
        std::chrono::steady_clock::time_point t_dec0{};
        bool has_next_tok = false;
    };
    std::vector<SlotRuntime> rt(static_cast<size_t>(total_kv_slots));

    struct PendingReq {
        std::string rid;
        int max_new = 64;
        std::vector<int32_t> prompt;
        std::vector<int32_t> stops;
        SamplingParams sp{};
    };
    std::deque<PendingReq> pending;

    auto ensure_slot_grammars = [&]() -> bool {
        if (slot_grammars_inited) return true;
        if (!ensure_vocab_loaded()) return false;
        for (int sid = 0; sid < total_kv_slots; ++sid) {
            slots[static_cast<size_t>(sid)].grammar.init(vocab_pieces, eos_ids);
        }
        slot_grammars_inited = true;
        return true;
    };

    // Evicts the least-recently-used IDLE_WARM slot holding global KV pages.
    // Complexity: Time O(S + P_victim), Space O(1).
    auto evict_lru_warm_slot = [&](int exclude_sid) -> int32_t {
        const int victim = slot_retention.pick_lru_warm_victim(
            exclude_sid,
            [&](int sid) { return slot_global_kv_page_count(*this, sid) > 0; });
        if (victim < 0) return 0;
        const int32_t pages_before = slot_global_kv_page_count(*this, victim);
        slot_prefix_caches[static_cast<size_t>(victim)].reset();
        release_global_kv_pages(victim);
        slot_retention.mark_idle_cold(victim);
        return pages_before;
    };

    struct EvictCallbackGuard {
        zako_kv::PagedKvPool* pool;
        ~EvictCallbackGuard() {
            if (pool) pool->set_evict_callback(nullptr);
        }
    } evict_guard{use_paged_global_kv ? &global_kv_pool : nullptr};

    if (use_paged_global_kv) {
        global_kv_pool.set_evict_callback([&](int32_t min_pages) -> int32_t {
            int32_t freed = 0;
            while (freed < min_pages) {
                const int32_t f = evict_lru_warm_slot(-1);
                if (f <= 0) break;
                freed += f;
            }
            return freed;
        });
    }

    auto release_batch_slot = [&](int sid, bool retain_kv) {
        if (sid < 0 || sid >= total_kv_slots) return;
        auto& s = slots[static_cast<size_t>(sid)];
        s.status = zako_grammar::SlotStatus::IDLE;
        s.request_id.clear();
        s.kv_len = 0;
        s.cached_prefix_len = 0;
        s.generated_tokens = 0;
        s.prompt_tokens.clear();
        s.generated_history.clear();
        s.stop_tokens.clear();
        s.finish_reason.clear();
        s.grammar.reset(zako_grammar::GrammarMode::NONE, {});

        auto& pcache = slot_prefix_caches[static_cast<size_t>(sid)];
        if (retain_kv && pcache.enabled && pcache.valid_len > 0) {
            const int64_t done_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            slot_retention.mark_idle_warm(sid, done_ns);
        } else {
            pcache.reset();
            release_global_kv_pages(sid);
            slot_retention.mark_idle_cold(sid);
        }
    };

    auto step_slot_token = [&](int sid, int32_t tok) -> bool {
        auto& s = slots[static_cast<size_t>(sid)];
        s.generated_history.push_back(tok);
        s.generated_tokens += 1;
        s.kv_len += 1;
        if (s.grammar.mode() != zako_grammar::GrammarMode::NONE) {
            s.grammar.advance(tok);
            if (s.grammar.is_done()) {
                s.status = zako_grammar::SlotStatus::FINISHED;
                s.finish_reason = "stop";
                return true;
            }
        }
        if (s.is_stop_token(tok)) {
            s.status = zako_grammar::SlotStatus::FINISHED;
            s.finish_reason = "stop";
            return true;
        }
        if (s.generated_tokens >= s.max_new_tokens) {
            s.status = zako_grammar::SlotStatus::FINISHED;
            s.finish_reason = "length";
            return true;
        }
        if (s.kv_len >= slot_seq_cap) {
            s.status = zako_grammar::SlotStatus::FINISHED;
            s.finish_reason = "length";
            return true;
        }
        return false;
    };

    auto admit_pending = [&]() {
        while (!pending.empty() && slot_retention.active_count() < slot_retention.max_active()) {
            const PendingReq& front = pending.front();
            const int prompt_len = static_cast<int>(front.prompt.size());
            if (prompt_len <= 0 || prompt_len >= slot_seq_cap) {
                std::printf("ERR %s prompt_too_long\n", front.rid.c_str());
                std::fflush(stdout);
                pending.pop_front();
                continue;
            }

            const char* pc_env = std::getenv("ZAKO_GEMMA4_PREFIX_CACHE");
            const bool pc_enabled = (pc_env == nullptr) || (std::atoi(pc_env) != 0);
            for (int i = 0; i < total_kv_slots; ++i) {
                slot_prefix_caches[static_cast<size_t>(i)].enabled = pc_enabled;
            }

            // O(S * L) LCP scan across IDLE_WARM slots with cold-first / LRU-warm fallback.
            PrefixMatchResult match = PrefixSlotMatcher::select_idle_slot(
                slot_retention, slot_prefix_caches, front.prompt, prompt_len);
            if (match.slot_id < 0) break;

            if (use_paged_global_kv) {
                const int32_t needed_pages =
                    (prompt_len + kGemma4KvPageTokens - 1) >> kGemma4KvPageShift;
                auto incremental_pages_needed = [&]() -> int32_t {
                    if (match.reuse_len <= 0) return needed_pages;
                    const int32_t cur_slot_pages = slot_global_kv_page_count(*this, match.slot_id);
                    const int32_t keep_pages =
                        (match.reuse_len + kGemma4KvPageTokens - 1) >> kGemma4KvPageShift;
                    const int32_t reused_pages = std::min(cur_slot_pages, keep_pages);
                    return (needed_pages > reused_pages) ? (needed_pages - reused_pages) : 0;
                };
                auto avail_pages = [&]() -> int32_t {
                    return global_kv_pool.total_free_count() + global_kv_pool.max_expandable_pages();
                };

                int32_t inc_needed = incremental_pages_needed();
                while (avail_pages() < inc_needed) {
                    if (evict_lru_warm_slot(match.slot_id) <= 0) break;
                }
                if (avail_pages() < inc_needed && match.reuse_len == 0 &&
                    slot_global_kv_page_count(*this, match.slot_id) > 0) {
                    slot_prefix_caches[static_cast<size_t>(match.slot_id)].reset();
                    release_global_kv_pages(match.slot_id);
                    slot_retention.mark_idle_cold(match.slot_id);
                    match.was_warm = false;
                }
                if (avail_pages() < inc_needed) {
                    if (slot_retention.active_count() > 0 || slot_retention.parked_count() > 0) {
                        // Backpressure: wait for active/parked slots to finish and release pages
                        break;
                    }
                    if (match.reuse_len > 0) {
                        slot_prefix_caches[static_cast<size_t>(match.slot_id)].reset();
                        release_global_kv_pages(match.slot_id);
                        slot_retention.mark_idle_cold(match.slot_id);
                        match.reuse_len = 0;
                        match.was_warm = false;
                        inc_needed = needed_pages;
                    }
                    if (avail_pages() < inc_needed) {
                        std::printf("ERR %s kv_oom\n", front.rid.c_str());
                        std::fflush(stdout);
                        pending.pop_front();
                        continue;
                    }
                }
            }

            const int sid = match.slot_id;
            if (!slot_retention.mark_active(sid)) break;

            PendingReq req = std::move(pending.front());
            pending.pop_front();
            zako_grammar::GrammarMode gm = req.sp.grammar_mode;
            if (gm != zako_grammar::GrammarMode::NONE) {
                if (!ensure_slot_grammars()) {
                    std::fprintf(stderr, "[zako-gemma4] WARNING: grammar requested for rid=%s but tokenizer unavailable; falling back to NONE\n",
                                 req.rid.c_str());
                    gm = zako_grammar::GrammarMode::NONE;
                }
            }
            auto& s = slots[static_cast<size_t>(sid)];
            s.status            = zako_grammar::SlotStatus::PREFILL;
            s.request_id        = std::move(req.rid);
            s.kv_len            = 0;
            s.cached_prefix_len = 0;
            s.max_new_tokens    = req.max_new;
            s.generated_tokens  = 0;
            s.prompt_tokens     = std::move(req.prompt);
            s.generated_history.clear();
            s.stop_tokens       = std::move(req.stops);
            s.finish_reason.clear();
            s.sampling.temperature        = req.sp.temp;
            s.sampling.top_p              = req.sp.top_p;
            s.sampling.top_k              = req.sp.top_k;
            s.sampling.min_p              = req.sp.min_p;
            s.sampling.presence_penalty   = req.sp.pres;
            s.sampling.frequency_penalty  = req.sp.freq;
            s.sampling.repetition_penalty = req.sp.rep;
            s.sampling.seed               = req.sp.seed;
            if (gm != zako_grammar::GrammarMode::NONE && slot_grammars_inited) {
                s.grammar.reset(gm, req.sp.schema_keys);
            } else {
                s.grammar.reset(zako_grammar::GrammarMode::NONE, {});
            }

            auto& r = rt[static_cast<size_t>(sid)];
            r.sp = req.sp;
            r.sp.grammar_mode = gm;
            r.rng = (req.sp.seed == 0ULL) ? 0x9e3779b97f4a7c15ULL : req.sp.seed;
            r.token_counts.clear();
            r.scratch_dist.clear();
            r.next_tok = 0;
            r.pos = 0;
            r.prematched_reuse_len = match.reuse_len;
            r.prefix_hit_ns = match.match_ns;
            r.pf_tps = 0.0;
            r.has_next_tok = false;
        }
    };

    std::printf("READY\n");
    std::fflush(stdout);

    std::string stdin_buf;
    bool stdin_eof = false;
    bool quit_requested = false;

    auto process_line = [&](std::string line) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
            line.pop_back();
        }
        if (line.empty()) return;
        if (line == "QUIT") {
            quit_requested = true;
            return;
        }
        if (line == "STEP") {
            return;
        }
        if (line.rfind("PING", 0) == 0) {
            std::string payload = (line.size() > 5) ? line.substr(5) : "";
            if (payload.empty()) std::printf("PONG\n");
            else                 std::printf("PONG %s\n", payload.c_str());
            std::fflush(stdout);
            return;
        }
        std::istringstream iss(line);
        std::string cmd;
        if (!(iss >> cmd)) return;

        if (cmd == "PARK") {
            std::string rid;
            if (!(iss >> rid)) return;
            for (int sid = 0; sid < total_kv_slots; ++sid) {
                auto& s = slots[static_cast<size_t>(sid)];
                if (s.is_active() && s.request_id == rid) {
                    if (slot_retention.park_slot(sid)) {
                        std::printf("PARKED %s\n", rid.c_str());
                    } else {
                        std::printf("ERR %s park_failed\n", rid.c_str());
                    }
                    std::fflush(stdout);
                    return;
                }
            }
            std::printf("ERR %s not_found\n", rid.c_str());
            std::fflush(stdout);
            return;
        }

        if (cmd == "RESUME") {
            std::string rid;
            if (!(iss >> rid)) return;
            for (int sid = 0; sid < total_kv_slots; ++sid) {
                auto& s = slots[static_cast<size_t>(sid)];
                if (s.is_active() && s.request_id == rid) {
                    if (slot_retention.resume_slot(sid)) {
                        std::printf("RESUMED %s\n", rid.c_str());
                    } else {
                        std::printf("ERR %s resume_failed\n", rid.c_str());
                    }
                    std::fflush(stdout);
                    return;
                }
            }
            std::printf("ERR %s not_found\n", rid.c_str());
            std::fflush(stdout);
            return;
        }

        if (cmd == "CANCEL") {
            std::string rid;
            if (!(iss >> rid)) return;
            // Remove from pending queue first
            for (auto it = pending.begin(); it != pending.end(); ++it) {
                if (it->rid == rid) {
                    std::printf("DONE %s 0 0.00 0.00 1.000 cached_tokens=0 prefix_hit_ns=0 cancelled=1\n", rid.c_str());
                    std::fflush(stdout);
                    pending.erase(it);
                    return;
                }
            }
            for (int sid = 0; sid < total_kv_slots; ++sid) {
                auto& s = slots[static_cast<size_t>(sid)];
                if (s.is_active() && s.request_id == rid) {
                    auto& r = rt[static_cast<size_t>(sid)];
                    double dec_sec = r.has_next_tok
                        ? std::chrono::duration<double>(std::chrono::steady_clock::now() - r.t_dec0).count()
                        : 0.0;
                    double dec_tps = (dec_sec > 1e-9 && s.generated_tokens > 0)
                        ? (static_cast<double>(s.generated_tokens) / dec_sec) : 0.0;
                    std::printf("DONE %s %d %.2f %.2f 1.000 cached_tokens=%d prefix_hit_ns=%lld cancelled=1\n",
                                rid.c_str(), s.generated_tokens, r.pf_tps, dec_tps,
                                s.cached_prefix_len, static_cast<long long>(r.prefix_hit_ns));
                    std::fflush(stdout);
                    const bool kv_consistent =
                        (s.status == zako_grammar::SlotStatus::DECODE) &&
                        (r.pos > 0) &&
                        (slot_prefix_caches[static_cast<size_t>(sid)].valid_len == r.pos);
                    release_batch_slot(sid, kv_consistent);
                    return;
                }
            }
            return;
        }

        if (cmd == "ADD") {
            std::string rid, stops_csv, ids_csv;
            int req_max_new = 0;
            if (!(iss >> rid >> req_max_new >> stops_csv >> ids_csv)) {
                std::printf("ERR %s bad_request\n", rid.empty() ? "-" : rid.c_str());
                std::fflush(stdout);
                return;
            }
            PendingReq req;
            req.rid = rid;
            req.max_new = std::max(1, req_max_new);
            req.sp = default_sp;
            std::string kv_tok;
            while (iss >> kv_tok) {
                size_t eq = kv_tok.find('=');
                if (eq == std::string::npos) continue;
                std::string k = kv_tok.substr(0, eq);
                std::string v = kv_tok.substr(eq + 1);
                if (k == "temp" || k == "temperature") req.sp.temp = std::strtof(v.c_str(), nullptr);
                else if (k == "top_p") req.sp.top_p = std::strtof(v.c_str(), nullptr);
                else if (k == "top_k") req.sp.top_k = std::atoi(v.c_str());
                else if (k == "min_p") req.sp.min_p = std::strtof(v.c_str(), nullptr);
                else if (k == "pres" || k == "presence_penalty") req.sp.pres = std::strtof(v.c_str(), nullptr);
                else if (k == "freq" || k == "frequency_penalty") req.sp.freq = std::strtof(v.c_str(), nullptr);
                else if (k == "rep" || k == "repetition_penalty") req.sp.rep = std::strtof(v.c_str(), nullptr);
                else if (k == "seed") req.sp.seed = std::strtoull(v.c_str(), nullptr, 10);
                else if (k == "grammar") req.sp.grammar_mode = parse_grammar_mode_str(v);
                else if (k == "schema_keys") parse_csv_strings(v, req.sp.schema_keys);
            }
            if (!parse_i32_csv_local(ids_csv, req.prompt)) {
                std::printf("ERR %s invalid_prompt_ids\n", rid.c_str());
                std::fflush(stdout);
                return;
            }
            if (stops_csv == "-" || stops_csv == "default") {
                req.stops = {cfg.eos_token_id, cfg.eot_token_id};
            } else {
                parse_i32_csv_local(stops_csv, req.stops);
            }
            pending.push_back(std::move(req));
            return;
        }

        std::printf("ERR - bad_request\n");
        std::fflush(stdout);
    };

    while (!quit_requested) {
        bool has_work = (slot_retention.active_count() > 0) || !pending.empty();
        if (!stdin_eof) {
            struct pollfd pfd{};
            pfd.fd = STDIN_FILENO;
            pfd.events = POLLIN;
            int timeout_ms = has_work ? 0 : 20;
            int pr = ::poll(&pfd, 1, timeout_ms);
            if (pr > 0 && (pfd.revents & (POLLIN | POLLHUP))) {
                char chunk[4096];
                ssize_t nread = ::read(STDIN_FILENO, chunk, sizeof(chunk));
                if (nread <= 0) {
                    stdin_eof = true;
                } else {
                    stdin_buf.append(chunk, static_cast<size_t>(nread));
                    size_t nl = std::string::npos;
                    while ((nl = stdin_buf.find('\n')) != std::string::npos) {
                        std::string line = stdin_buf.substr(0, nl);
                        stdin_buf.erase(0, nl + 1);
                        process_line(std::move(line));
                        if (quit_requested) break;
                    }
                }
            }
        }
        if (quit_requested) break;

        admit_pending();

        if (slot_retention.active_count() == 0) {
            if (stdin_eof && pending.empty()) {
                if (!stdin_buf.empty()) {
                    std::string tail = std::move(stdin_buf);
                    stdin_buf.clear();
                    process_line(std::move(tail));
                    admit_pending();
                    if (slot_retention.active_count() == 0 && pending.empty()) break;
                } else {
                    break;
                }
            }
            continue;
        }

        // 1) Prefill any ACTIVE slots in PREFILL state
        for (int sid = 0; sid < total_kv_slots; ++sid) {
            if (slot_retention.state(sid) != SlotRetentionState::ACTIVE) continue;
            auto& s = slots[static_cast<size_t>(sid)];
            if (s.status != zako_grammar::SlotStatus::PREFILL) continue;
            auto& r = rt[static_cast<size_t>(sid)];
            bind_slot_kv(sid);

            const int prompt_len = static_cast<int>(s.prompt_tokens.size());
            if (prompt_len <= 0 || prompt_len >= slot_seq_cap) {
                std::printf("ERR %s prompt_too_long\n", s.request_id.c_str());
                std::fflush(stdout);
                release_batch_slot(sid, false);
                continue;
            }

            auto& pcache = slot_prefix_caches[static_cast<size_t>(sid)];
            int cached_len = r.prematched_reuse_len;
            if (cached_len > 0 && cached_len >= prompt_len) {
                cached_len = prompt_len - 1;
            }
            if (cached_len <= 0) {
                cached_len = 0;
                pcache.reset();
                release_global_kv_pages(sid);
            } else {
                // Preserve [0 .. cached_len - 1] zero-copy and reclaim tail global pages > cached_len.
                trim_slot_global_kv_pages(*this, sid, cached_len);
            }
            int compute_tokens = prompt_len - cached_len;
            auto t_pf0 = std::chrono::steady_clock::now();
            int pos = cached_len;
            bool prefill_oom = false;
            while (pos < prompt_len) {
                int c = std::min(chunk_cap, prompt_len - pos);
                bool compute_last = (pos + c == prompt_len);
                if (!prepare_global_write_range(sid, pos, c)) {
                    std::fprintf(stderr,
                        "[zako-gemma4-batch] KV OOM during prefill rid=%s slot=%d pos=%d c=%d\n",
                        s.request_id.c_str(), sid, pos, c);
                    std::printf("ERR %s kv_oom\n", s.request_id.c_str());
                    std::fflush(stdout);
                    release_batch_slot(sid, false);
                    prefill_oom = true;
                    break;
                }
                CUDA_CHECK(cudaMemcpyAsync(
                    d_token_ids, s.prompt_tokens.data() + pos,
                    static_cast<size_t>(c) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream));
                forward_device(c, pos, nullptr, compute_last);
                pos += c;
            }
            if (prefill_oom) continue;

            CUDA_CHECK(cudaStreamSynchronize(stream));
            double pf_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
            r.pf_tps = (pf_sec > 1e-9 && compute_tokens > 0)
                ? (static_cast<double>(compute_tokens) / pf_sec) : 0.0;
            pcache.commit_prefill(s.prompt_tokens.data(), cached_len, prompt_len);
            dedup_or_register_cow_prefix_pages(sid, s.prompt_tokens.data(), prompt_len);
            r.pos = prompt_len;
            for (int32_t t : s.prompt_tokens) r.token_counts[t]++;

            s.cached_prefix_len = cached_len;
            s.kv_len            = prompt_len;
            s.status            = zako_grammar::SlotStatus::DECODE;
            zako_grammar::JsonGrammarMask* active_g =
                (s.grammar.mode() != zako_grammar::GrammarMode::NONE) ? &s.grammar : nullptr;
            r.next_tok = sample_token_with_grammar(
                r.sp, r.rng, r.token_counts, r.scratch_dist, active_g, sid);
            r.has_next_tok = true;
            r.t_dec0 = std::chrono::steady_clock::now();
        }

        // 2) One round-robin decode step across all ACTIVE DECODE slots
        for (int sid = 0; sid < total_kv_slots; ++sid) {
            if (slot_retention.state(sid) != SlotRetentionState::ACTIVE) continue;
            auto& s = slots[static_cast<size_t>(sid)];
            if (s.status != zako_grammar::SlotStatus::DECODE) continue;
            auto& r = rt[static_cast<size_t>(sid)];
            int32_t tok = r.next_tok;

            std::printf("TOK %s %d\n", s.request_id.c_str(), tok);
            std::fflush(stdout);
            r.token_counts[tok]++;

            bool finished = step_slot_token(sid, tok);
            if (finished || r.pos + 1 >= slot_seq_cap) {
                double dec_sec = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - r.t_dec0).count();
                double dec_tps = (dec_sec > 1e-9 && s.generated_tokens > 0)
                    ? (static_cast<double>(s.generated_tokens) / dec_sec) : 0.0;
                std::fprintf(stderr,
                    "[zako-gemma4-batch] DONE rid=%s slot=%d n=%d cached=%d prefix_hit_ns=%lld pf=%.2f dec=%.2f reason=%s\n",
                    s.request_id.c_str(), sid, s.generated_tokens, s.cached_prefix_len,
                    static_cast<long long>(r.prefix_hit_ns), r.pf_tps, dec_tps, s.finish_reason.c_str());
                std::printf("DONE %s %d %.2f %.2f 1.000 cached_tokens=%d prefix_hit_ns=%lld\n",
                            s.request_id.c_str(), s.generated_tokens, r.pf_tps, dec_tps,
                            s.cached_prefix_len, static_cast<long long>(r.prefix_hit_ns));
                std::fflush(stdout);
                release_batch_slot(sid, true);
                continue;
            }

            if (!prepare_global_write_range(sid, r.pos, 1)) {
                double dec_sec = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - r.t_dec0).count();
                double dec_tps = (dec_sec > 1e-9 && s.generated_tokens > 0)
                    ? (static_cast<double>(s.generated_tokens) / dec_sec) : 0.0;
                std::fprintf(stderr,
                    "[zako-gemma4-batch] KV OOM backpressure rid=%s slot=%d pos=%d\n",
                    s.request_id.c_str(), sid, r.pos);
                std::printf("DONE %s %d %.2f %.2f 1.000 cached_tokens=%d prefix_hit_ns=%lld\n",
                            s.request_id.c_str(), s.generated_tokens, r.pf_tps, dec_tps,
                            s.cached_prefix_len, static_cast<long long>(r.prefix_hit_ns));
                std::fflush(stdout);
                release_batch_slot(sid, false);
                continue;
            }

            forward_decode_b1_slot(sid, tok, r.pos);
            slot_prefix_caches[static_cast<size_t>(sid)].append_token(tok);
            r.pos += 1;
            zako_grammar::JsonGrammarMask* active_g =
                (s.grammar.mode() != zako_grammar::GrammarMode::NONE) ? &s.grammar : nullptr;
            r.next_tok = sample_token_with_grammar(
                r.sp, r.rng, r.token_counts, r.scratch_dist, active_g, sid);
        }
    }
    return 0;
}

} // namespace gemma4
