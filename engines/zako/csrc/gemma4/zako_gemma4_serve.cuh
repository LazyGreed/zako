#pragma once

#include "zako_gemma4_types.cuh"
#include "../include/zako_ipc_uds.hpp"
#include <atomic>
#include <condition_variable>
#include <csignal>
#include <mutex>
#include <thread>
#include <unordered_set>

namespace gemma4 {

// Detects degenerate exact-period suffix repetition loops in generated token history:
// - short period 1..5 tokens repeated >= 8 consecutive times (e.g. "កូនកូនកូន...")
// - line/phrase period 6..64 tokens repeated >= 4 consecutive times
inline bool detect_exact_repeat_loop(
    const std::vector<int32_t>& hist,
    int max_period = 64)
{
    const int n = static_cast<int>(hist.size());
    if (n < 8) return false;
    const int p_max = std::min(max_period, n / 4);
    for (int p = 1; p <= p_max; ++p) {
        const int need_reps = (p <= 5) ? 8 : 4;
        if (n < p * need_reps) continue;
        const int base = n - p * need_reps;
        bool match = true;
        for (int r = 1; r < need_reps && match; ++r) {
            const int off = base + r * p;
            for (int i = 0; i < p; ++i) {
                if (hist[static_cast<size_t>(base + i)] != hist[static_cast<size_t>(off + i)]) {
                    match = false;
                    break;
                }
            }
        }
        if (match) return true;
    }
    return false;
}

inline uint64_t mix_unseeded_rng(uint64_t seq) {
    uint64_t t = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    uint64_t z = t ^ (seq * 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return (z == 0ULL) ? 0x9e3779b97f4a7c15ULL : z;
}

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

inline int Gemma4Engine::run_serve_batch(const SamplingParams& default_sp, zako_ipc::ZkipUdsClient* uds_client) {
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
        uint64_t uds_req_id = 0;
        SamplingParams sp{};
        uint64_t rng = 42ULL;
        std::unordered_map<int32_t, int> token_counts;
        std::vector<ProbCand> scratch_dist;
        int32_t next_tok = 0;
        bool want_logprobs = false;
        uint8_t top_logprobs = 0;
        zako_ipc::ZkipUdsClient::TokLogprobEntry next_lp{};
        int pos = 0;
        int prematched_reuse_len = 0;
        int64_t prefix_hit_ns = 0;
        double pf_tps = 0.0;
        std::chrono::steady_clock::time_point t_dec0{};
        bool has_next_tok = false;

        // 1-chunk prefill interleaving state
        bool prefill_started = false;
        int  prefill_cached_len = 0;
        int  prefill_pos = 0;
    int prefill_skip_count = 0;
        std::chrono::steady_clock::time_point t_pf0{};

        // Multimodal vision/audio prefill state (nullptr/false for text-only requests)
        VisionPrefillPlan plan;
        bool            has_vision = false;
        VisionShmPacket vis_pkt{};
        __nv_bfloat16*  d_vis_emb  = nullptr;
        int             n_vis      = 0;
        int             vis_offset = 0;
        bool            has_audio  = false;
        AudioShmPacket  aud_pkt{};
        __nv_bfloat16*  d_aud_emb  = nullptr;
        int             n_aud      = 0;
        int             aud_offset = 0;

        // Thinking-channel budget & exact-period repetition loop guard
        bool   in_think          = false;
        int    think_tokens      = 0;
        bool   force_close_think = false;
        uint32_t loop_cuts       = 0;

        // Assistant speculative decoding state (active_decode == 1)
        long   spec_drafted     = 0;
        long   spec_accepted    = 0;
        long   spec_rounds      = 0;
        double spec_ema_acc     = 0.60;
        int    spec_skip_rounds = 0;
        int    backbone_h_row   = 0;
    };
    std::vector<SlotRuntime> rt(static_cast<size_t>(total_kv_slots));
    uint64_t unseeded_req_seq = 0;

    const char* pf_chunk_env = std::getenv("ZAKO_GEMMA4_PREFILL_CHUNK");
    const int interleave_chunk = std::max(
        16, std::min(chunk_cap, (pf_chunk_env && pf_chunk_env[0] != '\0') ? std::atoi(pf_chunk_env) : 512));
    const char* batch_spec_env = std::getenv("ZAKO_GEMMA4_BATCH_SPEC");
    const bool batch_spec_enabled = (batch_spec_env == nullptr) || (std::atoi(batch_spec_env) != 0);
    const char* gamma_env = std::getenv("ZAKO_GEMMA4_GAMMA");
    const int batch_spec_gamma = std::max(
        1, (gamma_env && gamma_env[0] != '\0') ? std::atoi(gamma_env) : 4);
    int last_h_norm_slot = -1;

    DecodeBatchPlan batch_plan;
    batch_plan.reserve(static_cast<size_t>(total_kv_slots));
    std::vector<int>                active_decode_slots;
    std::vector<BatchSampleSlotRef> batch_sample_refs;
    std::vector<int32_t>            batch_sampled_toks;
    std::vector<int32_t>            spec_verify_ids;
    std::vector<int32_t>            spec_target_preds;
    active_decode_slots.reserve(static_cast<size_t>(total_kv_slots));
    batch_sample_refs.reserve(static_cast<size_t>(total_kv_slots));
    batch_sampled_toks.reserve(static_cast<size_t>(total_kv_slots));

    struct PendingReq {
        uint64_t uds_req_id = 0;
        std::string rid;
        int max_new = 64;
        std::vector<int32_t> prompt;
        std::vector<int32_t> stops;
        SamplingParams sp{};
        bool want_logprobs = false;
        uint8_t top_logprobs = 0;
        VisionPrefillPlan plan;
        bool has_vision = false;
        VisionShmPacket vis_pkt{};
        bool has_audio = false;
        AudioShmPacket aud_pkt{};
    };
    std::deque<PendingReq> pending;
    std::mutex uds_write_mu;
    std::mutex uds_q_mu;
    std::unordered_set<uint64_t> uds_live_ids;
    size_t uds_main_pending_count = 0;
    const size_t uds_pending_cap = static_cast<size_t>(std::max(1, total_kv_slots)) * 4u;
    auto emit_err = [&](const std::string& rid, uint64_t req_id, uint16_t code, const char* msg) {
        if (uds_client) {
            std::lock_guard<std::mutex> lk(uds_write_mu);
            uds_client->send_err(req_id, code, msg);
        } else {
            std::printf("ERR %s %s\n", rid.c_str(), msg);
            std::fflush(stdout);
        }
    };
    auto emit_tok = [&](int sid, int32_t tok) {
        auto& s = slots[static_cast<size_t>(sid)];
        auto& r = rt[static_cast<size_t>(sid)];
        if (uds_client) {
            const uint32_t tok_flags =
                (r.in_think || tok == kGemma4StartChannelTok) ? zako_ipc::FLAG_IN_THINK : 0u;
            const uint32_t tok_u32 = static_cast<uint32_t>(tok);
            std::lock_guard<std::mutex> lk(uds_write_mu);
            if (r.want_logprobs) {
                uds_client->send_tok_with_logprobs(r.uds_req_id, tok_flags, &tok_u32, &r.next_lp, 1u);
            } else {
                uds_client->send_tok(r.uds_req_id, tok_flags, &tok_u32, 1u);
            }
        } else {
            std::printf("TOK %s %d\n", s.request_id.c_str(), tok);
            std::fflush(stdout);
        }
    };

    struct VisCleanupGuard {
        std::vector<SlotRuntime>* rt_vec;
        cudaStream_t st;
        ~VisCleanupGuard() {
            if (!rt_vec) return;
            bool synced = false;
            for (auto& r : *rt_vec) {
                if (r.d_vis_emb != nullptr) {
                    if (!synced && st) {
                        cudaStreamSynchronize(st);
                        synced = true;
                    }
                    cudaFree(r.d_vis_emb);
                    r.d_vis_emb = nullptr;
                }
                if (r.d_aud_emb != nullptr) {
                    if (!synced && st) {
                        cudaStreamSynchronize(st);
                        synced = true;
                    }
                    cudaFree(r.d_aud_emb);
                    r.d_aud_emb = nullptr;
                }
            }
        }
    } vis_cleanup_guard{&rt, stream};

    auto unlink_vis_shm_safe = [](const std::string& raw) {
        std::string clean = vis_detail::sanitize_shm_name(raw);
        if (!clean.empty()) {
            std::string unlink_name = "/" + clean;
            ::shm_unlink(unlink_name.c_str());
        }
    };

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
        if (use_paged_global_kv && zako_kv::is_dynamic_kv_enabled()) {
            global_kv_pool.shrink_idle_slabs(
                zako_kv::PagedKvPool::steady_now_ns(),
                zako_kv::dynamic_kv_shrink_idle_sec() * 1000000000LL,
                zako_kv::dynamic_kv_min_warm_slabs());
        }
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
        if (last_h_norm_slot == sid) {
            last_h_norm_slot = -1;
        }

        auto& r = rt[static_cast<size_t>(sid)];
        if (r.d_vis_emb != nullptr || r.d_aud_emb != nullptr) {
            if (stream) CUDA_CHECK(cudaStreamSynchronize(stream));
            if (r.d_vis_emb != nullptr) {
                cudaFree(r.d_vis_emb);
                r.d_vis_emb = nullptr;
            }
            if (r.d_aud_emb != nullptr) {
                cudaFree(r.d_aud_emb);
                r.d_aud_emb = nullptr;
            }
        }
        r.n_vis = 0;
        r.vis_offset = 0;
        r.vis_pkt = VisionShmPacket{};
        r.n_aud = 0;
        r.aud_offset = 0;
        r.aud_pkt = AudioShmPacket{};
        r.in_think = false;
        if (uds_client && r.uds_req_id != 0) {
            std::lock_guard<std::mutex> lk(uds_q_mu);
            uds_live_ids.erase(r.uds_req_id);
        }
        r.uds_req_id = 0;
        r.think_tokens = 0;
        r.want_logprobs = false;
        r.top_logprobs = 0;
        r.force_close_think = false;
        if (r.has_vision || r.has_audio) {
            retain_kv = false;
            r.has_vision = false;
            r.has_audio = false;
        }

        auto& pcache = slot_prefix_caches[static_cast<size_t>(sid)];
        if (retain_kv && pcache.enabled && pcache.valid_len > 0) {
            const int64_t done_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            slot_retention.mark_idle_warm(sid, done_ns, pcache.valid_len, false);
        } else {
            pcache.reset();
            release_global_kv_pages(sid);
            slot_retention.mark_idle_cold(sid);
            if (use_paged_global_kv && zako_kv::is_dynamic_kv_enabled()) {
                global_kv_pool.shrink_idle_slabs(
                    zako_kv::PagedKvPool::steady_now_ns(),
                    zako_kv::dynamic_kv_shrink_idle_sec() * 1000000000LL,
                    zako_kv::dynamic_kv_min_warm_slabs());
            }
        }
    };

    auto step_slot_token = [&](int sid, int32_t tok) -> bool {
        auto& s = slots[static_cast<size_t>(sid)];
        auto& r = rt[static_cast<size_t>(sid)];
        s.generated_history.push_back(tok);
        s.generated_tokens += 1;
        s.kv_len += 1;
        if (!r.in_think && tok != kGemma4StartChannelTok && tok != kGemma4EndChannelTok &&
            s.grammar.mode() != zako_grammar::GrammarMode::NONE) {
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
        if (tok == kGemma4StartChannelTok) {
            r.in_think = true;
            r.think_tokens = 0;
            r.force_close_think = false;
        } else if (tok == kGemma4EndChannelTok) {
            r.in_think = false;
            r.force_close_think = false;
        } else if (r.in_think) {
            r.think_tokens += 1;
            const bool rep_loop = detect_exact_repeat_loop(s.generated_history);
            if ((r.sp.think_budget > 0 && r.think_tokens >= r.sp.think_budget) || rep_loop) {
                if (rep_loop) r.loop_cuts += 1;
                r.force_close_think = true;
            }
        } else if (detect_exact_repeat_loop(s.generated_history)) {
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
                emit_err(front.rid, front.uds_req_id, 3u, "prompt_too_long");
                if (uds_client && front.uds_req_id != 0) {
                    std::lock_guard<std::mutex> lk(uds_q_mu);
                    uds_live_ids.erase(front.uds_req_id);
                }
                pending.pop_front();
                continue;
            }

            static const bool pc_enabled = []() {
                const char* pc_env = std::getenv("ZAKO_GEMMA4_PREFIX_CACHE");
                return (pc_env == nullptr) || (std::atoi(pc_env) != 0);
            }();
            for (int i = 0; i < total_kv_slots; ++i) {
                slot_prefix_caches[static_cast<size_t>(i)].enabled = pc_enabled;
            }

            // O(S * L) LCP scan across IDLE_WARM slots with cold-first / LRU-warm fallback.
            // Image-bearing prompts bypass prefix reuse (effective_prompt_len = 0) so image spans
            // are never cross-contaminated across prompts while preserving warm text slots.
            PrefixMatchResult match = PrefixSlotMatcher::select_idle_slot(
                slot_retention, slot_prefix_caches, front.prompt,
                (front.has_vision || front.has_audio) ? 0 : prompt_len);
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
                        emit_err(front.rid, front.uds_req_id, 8u, "kv_oom");
                        if (uds_client && front.uds_req_id != 0) {
                            std::lock_guard<std::mutex> lk(uds_q_mu);
                            uds_live_ids.erase(front.uds_req_id);
                        }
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
            r.uds_req_id = req.uds_req_id;
            r.sp = req.sp;
            r.sp.grammar_mode = gm;
            r.rng = req.sp.has_seed
                ? ((req.sp.seed == 0ULL) ? 0x9e3779b97f4a7c15ULL : req.sp.seed)
                : mix_unseeded_rng(++unseeded_req_seq);
            r.in_think = req.sp.starts_in_think;
            r.want_logprobs = req.want_logprobs;
            r.top_logprobs = req.top_logprobs;
            r.think_tokens = 0;
            r.force_close_think = false;
            r.token_counts.clear();
            r.scratch_dist.clear();
            r.next_tok = 0;
            r.pos = 0;
            r.prematched_reuse_len = match.reuse_len;
            r.prefix_hit_ns = match.match_ns;
            r.pf_tps = 0.0;
            r.has_next_tok = false;
            r.prefill_started = false;
            r.prefill_cached_len = 0;
            r.prefill_pos = 0; r.prefill_skip_count = 0;
            r.plan = std::move(req.plan);
            r.has_vision = req.has_vision;
            r.vis_pkt = std::move(req.vis_pkt);
            r.d_vis_emb = nullptr;
            r.n_vis = 0;
            r.vis_offset = 0;
            r.has_audio = req.has_audio;
            r.aud_pkt = std::move(req.aud_pkt);
            r.d_aud_emb = nullptr;
            r.n_aud = 0;
            r.aud_offset = 0;
            r.spec_drafted = 0;
            r.spec_accepted = 0;
            r.spec_rounds = 0;
            r.spec_ema_acc = 0.60;
            r.spec_skip_rounds = 0;
            r.backbone_h_row = 0;
        }
        if (uds_client) {
            std::lock_guard<std::mutex> lk(uds_q_mu);
            uds_main_pending_count = pending.size();
        }
    };

    auto emit_done = [&](int sid, bool cancelled) {
        auto& s = slots[static_cast<size_t>(sid)];
        auto& r = rt[static_cast<size_t>(sid)];
        double dec_sec = r.has_next_tok
            ? std::chrono::duration<double>(std::chrono::steady_clock::now() - r.t_dec0).count()
            : 0.0;
        double dec_tps = (dec_sec > 1e-9 && s.generated_tokens > 1)
            ? (static_cast<double>(s.generated_tokens - 1) / dec_sec) : 0.0;
        double acc = (r.spec_rounds > 0)
            ? (static_cast<double>(r.spec_rounds + r.spec_accepted) / static_cast<double>(r.spec_rounds))
            : 1.0;
        if (!cancelled) {
            std::fprintf(stderr,
                "[zako-gemma4-batch] DONE rid=%s slot=%d n=%d cached=%d prefix_hit_ns=%lld pf=%.2f dec=%.2f acc=%.3f reason=%s\n",
                s.request_id.c_str(), sid, s.generated_tokens, s.cached_prefix_len,
                static_cast<long long>(r.prefix_hit_ns), r.pf_tps, dec_tps, acc, s.finish_reason.c_str());
        }
        if (uds_client) {
            zako_ipc::ZkipDone d{};
            d.completion_tokens = static_cast<uint32_t>(std::max(0, s.generated_tokens));
            d.cached_tokens     = static_cast<uint32_t>(std::max(0, s.cached_prefix_len));
            d.prefill_tps       = static_cast<float>(r.pf_tps);
            d.decode_tps        = static_cast<float>(dec_tps);
            d.avg_accept        = static_cast<float>(acc);
            d.prefix_hit_ns     = static_cast<uint64_t>(std::max<int64_t>(0, r.prefix_hit_ns));
            d.vram_mib          = 0.0f;
            d.think_loop_cuts   = r.loop_cuts;
            std::lock_guard<std::mutex> lk(uds_write_mu);
            uds_client->send_done(r.uds_req_id, cancelled ? zako_ipc::FLAG_CANCELLED : 0u, d);
        } else {
            if (cancelled) {
                std::printf("DONE %s %d %.2f %.2f %.3f cached_tokens=%d prefix_hit_ns=%lld cancelled=1\n",
                            s.request_id.c_str(), s.generated_tokens, r.pf_tps, dec_tps, acc,
                            s.cached_prefix_len, static_cast<long long>(r.prefix_hit_ns));
            } else {
                std::printf("DONE %s %d %.2f %.2f %.3f cached_tokens=%d prefix_hit_ns=%lld\n",
                            s.request_id.c_str(), s.generated_tokens, r.pf_tps, dec_tps, acc,
                            s.cached_prefix_len, static_cast<long long>(r.prefix_hit_ns));
            }
            std::fflush(stdout);
        }
    };

    warmup_batch_decode_graphs(*this, total_kv_slots);

    if (!uds_client) {
        std::printf("READY\n");
        std::fflush(stdout);
    }

    std::string stdin_buf;
    bool stdin_eof = false;
    bool quit_requested = false;

    std::condition_variable uds_q_cv;
    std::deque<PendingReq> uds_incoming;
    std::vector<uint64_t> uds_cancels;
    std::atomic<bool> uds_quit{false};
    std::thread uds_reader;
    struct UdsReaderJoinGuard {
        std::thread* t = nullptr;
        zako_ipc::ZkipUdsClient* c = nullptr;
        std::atomic<bool>* q = nullptr;
        ~UdsReaderJoinGuard() {
            if (q) q->store(true);
            if (c && c->is_open()) ::shutdown(c->fd(), SHUT_RDWR);
            if (t && t->joinable()) t->join();
        }
    } uds_join_guard;

    if (uds_client) {
        std::signal(SIGPIPE, SIG_IGN);
        uds_join_guard.t = &uds_reader;
        uds_join_guard.c = uds_client;
        uds_join_guard.q = &uds_quit;
        uds_reader = std::thread([&]() {
            auto unlink_shm_list = [&](const std::string& raw_list) {
                size_t start = 0;
                while (start <= raw_list.size()) {
                    size_t bar = raw_list.find('|', start);
                    std::string tok = (bar == std::string::npos)
                        ? raw_list.substr(start)
                        : raw_list.substr(start, bar - start);
                    if (!tok.empty()) unlink_vis_shm_safe(tok);
                    if (bar == std::string::npos) break;
                    start = bar + 1;
                }
            };
            zako_ipc::ZkipHeader hdr{};
            std::vector<uint8_t> payload;
            while (!uds_quit.load() && zako_ipc::poll_readable(uds_client->fd(), -1) &&
                   uds_client->recv_frame(hdr, payload)) {
                const auto op = static_cast<zako_ipc::Opcode>(hdr.msg_type);
                if (op == zako_ipc::Opcode::QUIT) break;
                if (op == zako_ipc::Opcode::PING) {
                    std::lock_guard<std::mutex> lk(uds_write_mu);
                    if (!uds_client->send_pong(hdr.req_id, payload.data(), static_cast<uint32_t>(payload.size()))) break;
                    continue;
                }
                if (op == zako_ipc::Opcode::CANCEL) {
                    {
                        std::lock_guard<std::mutex> lk(uds_q_mu);
                        uds_cancels.push_back(hdr.req_id);
                    }
                    uds_q_cv.notify_one();
                    continue;
                }
                if (op != zako_ipc::Opcode::ADD) {
                    std::lock_guard<std::mutex> lk(uds_write_mu);
                    if (!uds_client->send_err(hdr.req_id, 1u, "unsupported_opcode")) break;
                    continue;
                }
                zako_ipc::ZkipAddReq areq;
                if (!zako_ipc::decode_add_payload(payload.data(), payload.size(), areq)) {
                    std::lock_guard<std::mutex> lk(uds_write_mu);
                    if (!uds_client->send_err(hdr.req_id, 2u, "bad_add_payload")) break;
                    continue;
                }
                if (areq.prompt_ids.empty() || static_cast<int>(areq.prompt_ids.size()) >= slot_seq_cap) {
                    if (!areq.vis_shm.empty()) unlink_shm_list(areq.vis_shm);
                    std::lock_guard<std::mutex> lk(uds_write_mu);
                    if (!uds_client->send_err(hdr.req_id, 3u, "invalid_prompt_length")) break;
                    continue;
                }
                if (std::any_of(areq.prompt_ids.begin(), areq.prompt_ids.end(),
                                [&](uint32_t id) { return id >= static_cast<uint32_t>(cfg.vocab_size); })) {
                    if (!areq.vis_shm.empty()) unlink_shm_list(areq.vis_shm);
                    std::lock_guard<std::mutex> lk(uds_write_mu);
                    if (!uds_client->send_err(hdr.req_id, 3u, "invalid_prompt_token")) break;
                    continue;
                }
                if (hdr.req_id == 0) {
                    if (!areq.vis_shm.empty()) unlink_shm_list(areq.vis_shm);
                    std::lock_guard<std::mutex> lk(uds_write_mu);
                    if (!uds_client->send_err(hdr.req_id, 11u, "invalid_req_id")) break;
                    continue;
                }
                bool is_dup = false;
                bool is_full = false;
                {
                    std::lock_guard<std::mutex> lk(uds_q_mu);
                    if (uds_live_ids.find(hdr.req_id) != uds_live_ids.end()) {
                        is_dup = true;
                    } else if ((uds_incoming.size() + uds_main_pending_count) >= uds_pending_cap) {
                        is_full = true;
                    }
                }
                if (is_dup) {
                    if (!areq.vis_shm.empty()) unlink_shm_list(areq.vis_shm);
                    std::lock_guard<std::mutex> lk(uds_write_mu);
                    if (!uds_client->send_err(hdr.req_id, 11u, "duplicate_req_id")) break;
                    continue;
                }
                if (is_full) {
                    if (!areq.vis_shm.empty()) unlink_shm_list(areq.vis_shm);
                    std::lock_guard<std::mutex> lk(uds_write_mu);
                    if (!uds_client->send_err(hdr.req_id, 12u, "queue_full")) break;
                    continue;
                }
                PendingReq req;
                req.uds_req_id = hdr.req_id;
                req.rid = std::to_string(hdr.req_id);
                req.max_new = std::max(1, zako_ipc::clamp_u32_to_i32(areq.hdr.max_new));
                req.prompt.reserve(areq.prompt_ids.size());
                for (uint32_t id : areq.prompt_ids) req.prompt.push_back(static_cast<int32_t>(id));
                if (areq.stop_ids.empty()) {
                    req.stops = {cfg.eos_token_id, cfg.eot_token_id};
                } else {
                    req.stops.reserve(areq.stop_ids.size());
                    for (uint32_t id : areq.stop_ids) req.stops.push_back(static_cast<int32_t>(id));
                }
                req.sp = default_sp;
                req.sp.temp  = zako_ipc::sanitize_f32(areq.hdr.temperature, default_sp.temp, 0.0f, 100.0f);
                req.sp.top_p = zako_ipc::sanitize_f32(areq.hdr.top_p, default_sp.top_p, 0.0f, 1.0f);
                req.sp.top_k = zako_ipc::clamp_u32_to_i32(areq.hdr.top_k);
                req.sp.min_p = zako_ipc::sanitize_f32(areq.hdr.min_p, default_sp.min_p, 0.0f, 1.0f);
                req.sp.pres  = zako_ipc::sanitize_f32(areq.hdr.presence_penalty, 0.0f, -10.0f, 10.0f);
                req.sp.freq  = zako_ipc::sanitize_f32(areq.hdr.frequency_penalty, 0.0f, -10.0f, 10.0f);
                req.sp.rep   = zako_ipc::sanitize_f32(areq.hdr.repetition_penalty, 1.0f, 0.1f, 10.0f);
                req.sp.seed            = areq.hdr.seed;
                req.sp.has_seed        = (areq.hdr.seed != 0ULL);
                req.sp.think_budget    = zako_ipc::clamp_u32_to_i32(areq.hdr.think_budget);
                req.sp.starts_in_think = (hdr.flags & zako_ipc::FLAG_IN_THINK) != 0u;
                req.want_logprobs = (hdr.flags & zako_ipc::FLAG_LOGPROBS) != 0u;
                req.top_logprobs = static_cast<uint8_t>(std::min<uint32_t>(areq.hdr._pad0 & 0xFFu, zako_ipc::MAX_TOP_LOGPROBS));
                req.sp.grammar_mode = zako_grammar::grammar_mode_from_u8(areq.hdr.grammar_mode);
                if (!areq.schema_keys.empty()) {
                    parse_csv_strings(areq.schema_keys, req.sp.schema_keys);
                }

                std::string ipc_vis_shm;
                std::string ipc_aud_shm;
                if (!areq.vis_shm.empty()) {
                    size_t start = 0;
                    while (start <= areq.vis_shm.size()) {
                        size_t bar = areq.vis_shm.find('|', start);
                        std::string tok = (bar == std::string::npos)
                            ? areq.vis_shm.substr(start)
                            : areq.vis_shm.substr(start, bar - start);
                        if (!tok.empty()) {
                            std::string clean = vis_detail::sanitize_shm_name(tok);
                            if (clean.rfind("zako_aud_", 0) == 0) ipc_aud_shm = tok;
                            else ipc_vis_shm = tok;
                        }
                        if (bar == std::string::npos) break;
                        start = bar + 1;
                    }
                }
                if (!ipc_vis_shm.empty()) {
                    if (!vision || !vision->is_loaded()) {
                        unlink_vis_shm_safe(ipc_vis_shm);
                        if (!ipc_aud_shm.empty()) unlink_vis_shm_safe(ipc_aud_shm);
                        std::lock_guard<std::mutex> lk(uds_write_mu);
                        if (!uds_client->send_err(hdr.req_id, 4u, "vision_not_loaded")) break;
                        continue;
                    }
                    std::string vis_err;
                    if (!vision->read_vis_shm(ipc_vis_shm, req.vis_pkt, &vis_err)) {
                        if (!ipc_aud_shm.empty()) unlink_vis_shm_safe(ipc_aud_shm);
                        std::fprintf(stderr, "[zako-gemma4-batch] read_vis_shm failed rid=%s: %s\n",
                                     req.rid.c_str(), vis_err.c_str());
                        std::lock_guard<std::mutex> lk(uds_write_mu);
                        if (!uds_client->send_err(hdr.req_id, 5u, "vision_shm_error")) break;
                        continue;
                    }
                    if (!req.plan.prepare(req.prompt, req.vis_pkt, vision->config(), slot_seq_cap, chunk_cap)) {
                        if (!ipc_aud_shm.empty()) unlink_vis_shm_safe(ipc_aud_shm);
                        std::lock_guard<std::mutex> lk(uds_write_mu);
                        if (!uds_client->send_err(hdr.req_id, 5u, "invalid_vision_span")) break;
                        continue;
                    }
                    req.has_vision = true;
                }
                if (!ipc_aud_shm.empty()) {
                    if (!vision || !vision->supports_audio()) {
                        unlink_vis_shm_safe(ipc_aud_shm);
                        std::lock_guard<std::mutex> lk(uds_write_mu);
                        if (!uds_client->send_err(hdr.req_id, 9u, "audio_not_loaded")) break;
                        continue;
                    }
                    std::string aud_err;
                    if (!vision->read_aud_shm(ipc_aud_shm, req.aud_pkt, &aud_err)) {
                        std::fprintf(stderr, "[zako-gemma4-batch] read_aud_shm failed rid=%s: %s\n",
                                     req.rid.c_str(), aud_err.c_str());
                        std::lock_guard<std::mutex> lk(uds_write_mu);
                        if (!uds_client->send_err(hdr.req_id, 10u, "audio_shm_error")) break;
                        continue;
                    }
                    req.has_audio = true;
                }
                {
                    std::lock_guard<std::mutex> lk(uds_q_mu);
                    uds_live_ids.insert(req.uds_req_id);
                    uds_incoming.push_back(std::move(req));
                }
                uds_q_cv.notify_one();
            }
            uds_quit.store(true);
            uds_q_cv.notify_all();
        });
    }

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
                    emit_done(sid, true);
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
            std::string vis_shm;
            std::string aud_shm;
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
                else if (k == "seed") { req.sp.seed = std::strtoull(v.c_str(), nullptr, 10); req.sp.has_seed = true; }
                else if (k == "think_budget") req.sp.think_budget = std::atoi(v.c_str());
                else if (k == "in_think") req.sp.starts_in_think = (std::atoi(v.c_str()) != 0);
                else if (k == "grammar") req.sp.grammar_mode = parse_grammar_mode_str(v);
                else if (k == "schema_keys") parse_csv_strings(v, req.sp.schema_keys);
                else if (k == "vis_shm") vis_shm = v;
                else if (k == "aud_shm") aud_shm = v;
            }
            if (!parse_i32_csv_local(ids_csv, req.prompt) ||
                std::any_of(req.prompt.begin(), req.prompt.end(),
                            [this](int32_t id) { return id < 0 || id >= cfg.vocab_size; })) {
                if (!vis_shm.empty()) unlink_vis_shm_safe(vis_shm);
                if (!aud_shm.empty()) unlink_vis_shm_safe(aud_shm);
                std::printf("ERR %s invalid_prompt_ids\n", rid.c_str());
                std::fflush(stdout);
                return;
            }
            if (!vis_shm.empty()) {
                if (!vision || !vision->is_loaded()) {
                    unlink_vis_shm_safe(vis_shm);
                    if (!aud_shm.empty()) unlink_vis_shm_safe(aud_shm);
                    std::printf("ERR %s vision_not_loaded\n", rid.c_str());
                    std::fflush(stdout);
                    return;
                }
                std::string vis_err;
                if (!vision->read_vis_shm(vis_shm, req.vis_pkt, &vis_err)) {
                    if (!aud_shm.empty()) unlink_vis_shm_safe(aud_shm);
                    std::fprintf(stderr, "[zako-gemma4-batch] read_vis_shm failed rid=%s: %s\n",
                                 rid.c_str(), vis_err.c_str());
                    std::printf("ERR %s vision_shm_error\n", rid.c_str());
                    std::fflush(stdout);
                    return;
                }
                if (!req.plan.prepare(req.prompt, req.vis_pkt, vision->config(), slot_seq_cap, chunk_cap)) {
                    if (!aud_shm.empty()) unlink_vis_shm_safe(aud_shm);
                    std::printf("ERR %s invalid_vision_span\n", rid.c_str());
                    std::fflush(stdout);
                    return;
                }
                req.has_vision = true;
            }
            if (!aud_shm.empty()) {
                if (!vision || !vision->supports_audio()) {
                    unlink_vis_shm_safe(aud_shm);
                    std::printf("ERR %s audio_not_loaded\n", rid.c_str());
                    std::fflush(stdout);
                    return;
                }
                std::string aud_err;
                if (!vision->read_aud_shm(aud_shm, req.aud_pkt, &aud_err)) {
                    std::fprintf(stderr, "[zako-gemma4-batch] read_aud_shm failed rid=%s: %s\n",
                                 rid.c_str(), aud_err.c_str());
                    std::printf("ERR %s audio_shm_error\n", rid.c_str());
                    std::fflush(stdout);
                    return;
                }
                req.has_audio = true;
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
        if (uds_client) {
            std::vector<uint64_t> cancels_now;
            {
                std::unique_lock<std::mutex> lk(uds_q_mu);
                if (!has_work && uds_incoming.empty() && uds_cancels.empty() && !uds_quit.load()) {
                    uds_q_cv.wait_for(lk, std::chrono::milliseconds(20));
                }
                while (!uds_incoming.empty()) {
                    pending.push_back(std::move(uds_incoming.front()));
                    uds_incoming.pop_front();
                }
                uds_main_pending_count = pending.size();
                cancels_now.swap(uds_cancels);
            }
            for (uint64_t cid : cancels_now) {
                for (auto it = pending.begin(); it != pending.end();) {
                    if (cid == 0 || it->uds_req_id == cid) {
                        zako_ipc::ZkipDone d{};
                        d.avg_accept = 1.0f;
                        {
                            std::lock_guard<std::mutex> lk(uds_write_mu);
                            uds_client->send_done(it->uds_req_id, zako_ipc::FLAG_CANCELLED, d);
                        }
                        {
                            std::lock_guard<std::mutex> lk(uds_q_mu);
                            uds_live_ids.erase(it->uds_req_id);
                        }
                        it = pending.erase(it);
                    } else {
                        ++it;
                    }
                }
                for (int sid = 0; sid < total_kv_slots; ++sid) {
                    auto& s = slots[static_cast<size_t>(sid)];
                    auto& r = rt[static_cast<size_t>(sid)];
                    if (s.is_active() && (cid == 0 || r.uds_req_id == cid)) {
                        emit_done(sid, true);
                        const bool kv_consistent =
                            (s.status == zako_grammar::SlotStatus::DECODE) &&
                            (r.pos > 0) &&
                            (slot_prefix_caches[static_cast<size_t>(sid)].valid_len == r.pos);
                        release_batch_slot(sid, kv_consistent);
                    }
                }
            }
            if (uds_client) {
                std::lock_guard<std::mutex> lk(uds_q_mu);
                uds_main_pending_count = pending.size();
            }
            if (uds_quit.load()) {
                quit_requested = true;
                break;
            }
        } else if (!stdin_eof) {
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

        // 1) Prefill ACTIVE slots in PREFILL state using Shortest-Remaining-Prefill-First (SRPT):
        //    - Pick the PREFILL slot with the fewest remaining unprefilled tokens so short
        //      interactive requests never suffer head-of-line blocking behind long batch prefills.
        //    - Run 1 chunk per outer-loop tick (interleave_chunk when decode is active, full
        //      chunk_cap when decode is idle) so newly arriving short requests on UDS are
        //      admitted within one chunk without losing cold-prefill throughput.
        static const int srpt_max_wait_chunks = []() {
            const char* env = std::getenv("ZAKO_GEMMA4_SRPT_MAX_WAIT_CHUNKS");
            return std::max(1, (env && env[0] != '\0') ? std::atoi(env) : 4);
        }();
        int active_decode_count = 0;
        int prefill_candidate_count = 0;
        int best_prefill_sid = -1;
        int best_prefill_rem = INT32_MAX;
        int starved_sid = -1;
        int max_skip_seen = -1;
        for (int sid = 0; sid < total_kv_slots; ++sid) {
            if (slot_retention.state(sid) != SlotRetentionState::ACTIVE) continue;
            const auto& st = slots[static_cast<size_t>(sid)];
            if (st.status == zako_grammar::SlotStatus::DECODE) {
                active_decode_count++;
            } else if (st.status == zako_grammar::SlotStatus::PREFILL) {
                prefill_candidate_count++;
                const auto& r_cand = rt[static_cast<size_t>(sid)];
                const int plen = static_cast<int>(st.prompt_tokens.size());
                const int pos = r_cand.prefill_started
                    ? r_cand.prefill_pos
                    : std::min(std::max(0, plen - 1), std::max(0, r_cand.prematched_reuse_len));
                const int rem = std::max(0, plen - pos);
                if (r_cand.prefill_skip_count >= srpt_max_wait_chunks &&
                    r_cand.prefill_skip_count > max_skip_seen) {
                    max_skip_seen = r_cand.prefill_skip_count;
                    starved_sid = sid;
                }
                if (rem < best_prefill_rem) {
                    best_prefill_rem = rem;
                    best_prefill_sid = sid;
                }
            }
        }
        if (starved_sid >= 0) best_prefill_sid = starved_sid;
        if (best_prefill_sid >= 0) {
            for (int sid = 0; sid < total_kv_slots; ++sid) {
                if (slot_retention.state(sid) != SlotRetentionState::ACTIVE) continue;
                if (slots[static_cast<size_t>(sid)].status != zako_grammar::SlotStatus::PREFILL) continue;
                if (sid == best_prefill_sid) rt[static_cast<size_t>(sid)].prefill_skip_count = 0;
                else                         rt[static_cast<size_t>(sid)].prefill_skip_count++;
            }
        }

        for (int sid = best_prefill_sid; sid >= 0; sid = -1) {
            auto& s = slots[static_cast<size_t>(sid)];
            auto& r = rt[static_cast<size_t>(sid)];
            bind_slot_kv(sid);

            const int prompt_len = static_cast<int>(s.prompt_tokens.size());
            if (prompt_len <= 0 || prompt_len >= slot_seq_cap) {
                emit_err(s.request_id, r.uds_req_id, 3u, "prompt_too_long");
                release_batch_slot(sid, false);
                continue;
            }

            auto& pcache = slot_prefix_caches[static_cast<size_t>(sid)];
            if (!r.prefill_started) {
                int cached_len = r.prematched_reuse_len;
                if (cached_len > 0 && cached_len >= prompt_len) {
                    cached_len = prompt_len - 1;
                }
                if (cached_len <= 0) {
                    cached_len = 0;
                    pcache.reset();
                    release_global_kv_pages(sid);
                } else {
                    trim_slot_global_kv_pages(*this, sid, cached_len);
                }
                r.prefill_cached_len = cached_len;
                r.prefill_pos        = cached_len;
                r.t_pf0              = std::chrono::steady_clock::now();
                r.prefill_started    = true;
                if (r.has_vision) {
                    const int est_vis = r.vis_pkt.total_soft_tokens(vision->config().pooling_kernel_size);
                    if (est_vis > 0) {
                        const size_t vis_bytes = static_cast<size_t>(est_vis) *
                                                 static_cast<size_t>(cfg.hidden_size) * sizeof(__nv_bfloat16);
                        cudaError_t alloc_err = cudaMalloc(&r.d_vis_emb, vis_bytes);
                        if (alloc_err != cudaSuccess) {
                            std::fprintf(stderr, "[zako-gemma4-batch] vision alloc failed rid=%s: %s\n",
                                         s.request_id.c_str(), cudaGetErrorString(alloc_err));
                            emit_err(s.request_id, r.uds_req_id, 6u, "vision_oom");
                            release_batch_slot(sid, false);
                            continue;
                        }
                        std::string vis_err;
                        if (!vision->encode(r.vis_pkt, r.d_vis_emb, r.n_vis, stream, &vis_err)) {
                            std::fprintf(stderr, "[zako-gemma4-batch] vision encode failed rid=%s: %s\n",
                                         s.request_id.c_str(), vis_err.c_str());
                            emit_err(s.request_id, r.uds_req_id, 7u, "vision_encode_failed");
                            release_batch_slot(sid, false);
                            continue;
                        }
                    }
                }
                if (r.has_audio) {
                    const int est_aud = r.aud_pkt.total_tokens;
                    if (est_aud > 0) {
                        const size_t aud_bytes = static_cast<size_t>(est_aud) *
                                                 static_cast<size_t>(cfg.hidden_size) * sizeof(__nv_bfloat16);
                        cudaError_t alloc_err = cudaMalloc(&r.d_aud_emb, aud_bytes);
                        if (alloc_err != cudaSuccess) {
                            std::fprintf(stderr, "[zako-gemma4-batch] audio alloc failed rid=%s: %s\n",
                                         s.request_id.c_str(), cudaGetErrorString(alloc_err));
                            emit_err(s.request_id, r.uds_req_id, 10u, "audio_oom");
                            release_batch_slot(sid, false);
                            continue;
                        }
                        std::string aud_err;
                        if (!vision->encode_audio(r.aud_pkt, r.d_aud_emb, r.n_aud, stream, &aud_err)) {
                            std::fprintf(stderr, "[zako-gemma4-batch] audio encode failed rid=%s: %s\n",
                                         s.request_id.c_str(), aud_err.c_str());
                            emit_err(s.request_id, r.uds_req_id, 11u, "audio_encode_failed");
                            release_batch_slot(sid, false);
                            continue;
                        }
                    }
                }
            }

            const bool interleaved = (active_decode_count > 0);
            const int step_cap     = interleaved ? interleave_chunk : chunk_cap;
            bool prefill_oom       = false;

            while (r.prefill_pos < prompt_len) {
                const int c = r.plan.step(r.prefill_pos, prompt_len, step_cap);
                bool compute_last = (r.prefill_pos + c == prompt_len);
                if (!prepare_global_write_range(sid, r.prefill_pos, c)) {
                    std::fprintf(stderr,
                        "[zako-gemma4-batch] KV OOM during prefill rid=%s slot=%d pos=%d c=%d\n",
                        s.request_id.c_str(), sid, r.prefill_pos, c);
                    emit_err(s.request_id, r.uds_req_id, 8u, "kv_oom");
                    release_batch_slot(sid, false);
                    prefill_oom = true;
                    break;
                }
                const int32_t* chunk_ptr = s.prompt_tokens.data() + r.prefill_pos;
                CUDA_CHECK(cudaMemcpyAsync(
                    d_token_ids, chunk_ptr,
                    static_cast<size_t>(c) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream));
                forward_device(c, r.prefill_pos, nullptr, compute_last, false,
                               r.d_vis_emb, r.n_vis, r.vis_offset,
                               r.d_aud_emb, r.n_aud, r.aud_offset);
                if (r.d_vis_emb != nullptr && r.n_vis > r.vis_offset) {
                    const int img_tok = vision ? vision->config().image_token_id : 258880;
                    int chunk_img = 0;
                    for (int i = 0; i < c; ++i) {
                        if (chunk_ptr[i] == img_tok) ++chunk_img;
                    }
                    r.vis_offset += chunk_img;
                }
                if (r.d_aud_emb != nullptr && r.n_aud > r.aud_offset) {
                    const int aud_tok = vision ? vision->config().audio_token_id : 258881;
                    int chunk_aud = 0;
                    for (int i = 0; i < c; ++i) {
                        if (chunk_ptr[i] == aud_tok) ++chunk_aud;
                    }
                    r.aud_offset += chunk_aud;
                }
                r.prefill_pos += c;
                last_h_norm_slot = -1;
                // Yield after 1 chunk when decode is active or other prefills/pending work wait;
                // when decode is idle and this is the sole prefill, keep streaming without loop overhead.
                if (active_decode_count > 0 || prefill_candidate_count > 1 || !pending.empty()) {
                    break;
                }
            }
            if (prefill_oom) {
                break;
            }
            if (r.prefill_pos < prompt_len) {
                break;
            }

            // Prefill complete for this slot
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (r.d_vis_emb != nullptr) {
                cudaFree(r.d_vis_emb);
                r.d_vis_emb = nullptr;
            }
            r.n_vis = 0;
            r.vis_offset = 0;
            r.vis_pkt = VisionShmPacket{};
            if (r.d_aud_emb != nullptr) {
                cudaFree(r.d_aud_emb);
                r.d_aud_emb = nullptr;
            }
            r.n_aud = 0;
            r.aud_offset = 0;
            r.aud_pkt = AudioShmPacket{};
            const int compute_tokens = prompt_len - r.prefill_cached_len;
            double pf_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - r.t_pf0).count();
            r.pf_tps = (pf_sec > 1e-9 && compute_tokens > 0)
                ? (static_cast<double>(compute_tokens) / pf_sec) : 0.0;
            if (r.has_vision || r.has_audio) {
                pcache.reset();
            } else {
                pcache.commit_prefill(s.prompt_tokens.data(), r.prefill_cached_len, prompt_len);
                dedup_or_register_cow_prefix_pages(sid, s.prompt_tokens.data(), prompt_len);
            }
            r.pos = prompt_len;

            s.cached_prefix_len = r.prefill_cached_len;
            s.kv_len            = prompt_len;
            s.status            = zako_grammar::SlotStatus::DECODE;
            zako_grammar::JsonGrammarMask* active_g =
                (!r.in_think && s.grammar.mode() != zako_grammar::GrammarMode::NONE) ? &s.grammar : nullptr;
            r.next_tok = sample_token_with_grammar(
                r.sp, r.rng, r.token_counts, r.scratch_dist, active_g, sid);
            if (r.want_logprobs) {
                compute_logits_logprobs(*this, d_logits, r.next_tok, r.top_logprobs, r.next_lp);
            }
            r.has_next_tok   = true;
            r.t_dec0         = std::chrono::steady_clock::now();
            last_h_norm_slot = sid;
            r.backbone_h_row = 0;
            active_decode_count++;
            if (interleaved) break;
        }

        // 2) Decode step across ACTIVE DECODE slots:
        //    - B == 1: Assistant speculative decoding (when enabled, unconstrained, and within seq cap)
        //    - B >= 2: True B=N batched decode (1x weight reads, 1 cudaStreamSynchronize)
        active_decode_slots.clear();
        for (int sid = 0; sid < total_kv_slots; ++sid) {
            if (slot_retention.state(sid) == SlotRetentionState::ACTIVE &&
                slots[static_cast<size_t>(sid)].status == zako_grammar::SlotStatus::DECODE) {
                active_decode_slots.push_back(sid);
            }
        }

        if (active_decode_slots.size() == 1) {
            const int sid = active_decode_slots[0];
            auto& s = slots[static_cast<size_t>(sid)];
            auto& r = rt[static_cast<size_t>(sid)];
            const int32_t tok = r.next_tok;

            emit_tok(sid, tok);
            r.token_counts[tok]++;

            bool finished = step_slot_token(sid, tok);
            if (finished || r.pos + 1 >= slot_seq_cap) {
                emit_done(sid, false);
                release_batch_slot(sid, true);
                continue;
            }

            const bool has_grammar = (s.grammar.mode() != zako_grammar::GrammarMode::NONE);
            const int  max_g       = has_assistant ? std::min(batch_spec_gamma, logits_batch_cap - 1) : 0;
            const int  target_g    = (r.spec_rounds >= 3 && r.spec_ema_acc < 0.52) ? std::min(2, max_g) : max_g;
            const int  rem_gen     = s.max_new_tokens - s.generated_tokens;
            const int  cur_gamma   = std::min(target_g, std::min(rem_gen, slot_seq_cap - r.pos - 1));
            const bool can_spec    = batch_spec_enabled && has_assistant && !has_grammar && !r.want_logprobs &&
                                     !r.force_close_think &&
                                     (last_h_norm_slot == sid) && (r.spec_skip_rounds <= 0) &&
                                     (cur_gamma > 0) && (r.pos + cur_gamma < slot_seq_cap);

            if (can_spec) {
                bind_slot_kv(sid);
                const Gemma4SharedKVView sliding_kv = make_shared_kv_view(assistant.cfg.backbone_sliding_kv_layer);
                const Gemma4SharedKVView global_kv  = make_shared_kv_view(assistant.cfg.backbone_global_kv_layer);
                const float* h_backbone_ptr = d_h_norm + static_cast<int64_t>(r.backbone_h_row) * cfg.hidden_size;

                std::vector<int32_t> drafted = assistant.draft_tokens(
                    tok, h_backbone_ptr, d_embed_tokens,
                    sliding_kv, global_kv, r.pos, cur_gamma, stream);
                const int d_len = static_cast<int>(drafted.size());
                const int B_ver = 1 + d_len;

                if (!prepare_global_write_range(sid, r.pos, B_ver)) {
                    std::fprintf(stderr,
                        "[zako-gemma4-batch] KV OOM backpressure (spec) rid=%s slot=%d pos=%d B=%d\n",
                        s.request_id.c_str(), sid, r.pos, B_ver);
                    s.finish_reason = "length";
                    emit_done(sid, false);
                    release_batch_slot(sid, false);
                    continue;
                }

                r.spec_drafted += d_len;
                r.spec_rounds  += 1;

                spec_verify_ids.resize(static_cast<size_t>(B_ver));
                spec_target_preds.resize(static_cast<size_t>(B_ver));
                spec_verify_ids[0] = tok;
                for (int k = 0; k < d_len; ++k) {
                    spec_verify_ids[static_cast<size_t>(1 + k)] = drafted[static_cast<size_t>(k)];
                }

                forward_verify_batch_slot(*this, sid, spec_verify_ids.data(), B_ver, r.pos);

                int  n_acc    = 0;
                bool hit_stop = false;
                if (r.sp.is_greedy()) {
                    apply_gpu_penalties_and_suppress(d_logits, B_ver, r.sp, r.token_counts, nullptr);
                    argmax_batch(B_ver, spec_target_preds.data());
                    for (int k = 0; k < d_len; ++k) {
                        const int32_t d_tok = drafted[static_cast<size_t>(k)];
                        if (d_tok == spec_target_preds[static_cast<size_t>(k)]) {
                            n_acc++;
                            emit_tok(sid, d_tok);
                            r.token_counts[d_tok]++;
                            if (step_slot_token(sid, d_tok)) {
                                hit_stop = true;
                                break;
                            }
                            if (r.force_close_think) {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    r.next_tok = r.force_close_think
                        ? kGemma4EndChannelTok
                        : spec_target_preds[static_cast<size_t>(n_acc)];
                } else {
                    const bool use_gpu_topk = can_use_gpu_topk(r.sp);
                    if (use_gpu_topk) {
                        apply_gpu_penalties_and_suppress(d_logits, B_ver, r.sp, r.token_counts, drafted.data());
                        run_gpu_topk_batch(B_ver, r.sp.top_k);
                    } else {
                        const size_t need = static_cast<size_t>(B_ver) * static_cast<size_t>(cfg.vocab_size);
                        if (h_logits.size() < need) h_logits.resize(need);
                        CUDA_CHECK(cudaMemcpyAsync(
                            h_logits.data(), d_logits, need * sizeof(float),
                            cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                    }

                    int32_t bonus_or_resamp = 0;
                    for (int k = 0; k <= d_len; ++k) {
                        if (use_gpu_topk) {
                            const int64_t off = static_cast<int64_t>(k) * r.sp.top_k;
                            build_dist_from_sorted_topk(
                                h_topk_vals.data() + off, h_topk_idxs.data() + off,
                                r.sp.top_k, r.sp, r.scratch_dist);
                        } else {
                            float* row = h_logits.data() + static_cast<int64_t>(k) * cfg.vocab_size;
                            build_filtered_dist(row, cfg.vocab_size, r.sp, r.token_counts, r.scratch_dist);
                        }
                        if (k == d_len) {
                            bonus_or_resamp = sample_from_dist(r.scratch_dist, r.rng);
                            break;
                        }
                        const int32_t d_tok = drafted[static_cast<size_t>(k)];
                        double p_d = 0.0;
                        int d_idx = -1;
                        for (int ci = 0; ci < static_cast<int>(r.scratch_dist.size()); ++ci) {
                            if (r.scratch_dist[static_cast<size_t>(ci)].id == d_tok) {
                                p_d = static_cast<double>(r.scratch_dist[static_cast<size_t>(ci)].val);
                                d_idx = ci;
                                break;
                            }
                        }
                        if (p_d > 0.0 && next_rand01(r.rng) < p_d) {
                            n_acc++;
                            emit_tok(sid, d_tok);
                            r.token_counts[d_tok]++;
                            if (step_slot_token(sid, d_tok)) {
                                hit_stop = true;
                                break;
                            }
                            if (r.force_close_think) {
                                bonus_or_resamp = kGemma4EndChannelTok;
                                break;
                            }
                        } else {
                            double rem_sum = 1.0 - p_d;
                            if (d_idx >= 0) r.scratch_dist[static_cast<size_t>(d_idx)].val = 0.0f;
                            if (rem_sum <= 1e-9) {
                                bonus_or_resamp = d_tok;
                            } else {
                                double target = next_rand01(r.rng) * rem_sum;
                                double cdf = 0.0;
                                bonus_or_resamp = r.scratch_dist.back().id;
                                for (const auto& c : r.scratch_dist) {
                                    cdf += static_cast<double>(c.val);
                                    if (cdf >= target) { bonus_or_resamp = c.id; break; }
                                }
                            }
                            break;
                        }
                    }
                    r.next_tok = r.force_close_think ? kGemma4EndChannelTok : bonus_or_resamp;
                }

                r.spec_accepted += n_acc;
                if (d_len > 0) {
                    double r_acc = static_cast<double>(n_acc) / static_cast<double>(d_len);
                    r.spec_ema_acc = 0.65 * r.spec_ema_acc + 0.35 * r_acc;
                    if (r.spec_rounds >= 3 && r.spec_ema_acc < 0.44) {
                        r.spec_skip_rounds = 6;
                    }
                }

                if (!(r.has_vision || r.has_audio)) {
                    slot_prefix_caches[static_cast<size_t>(sid)].append_verified(
                        spec_verify_ids.data(), 1 + n_acc, B_ver);
                }
                r.pos += 1 + n_acc;
                last_h_norm_slot = sid;
                r.backbone_h_row = n_acc;

                if (hit_stop || r.pos >= slot_seq_cap) {
                    emit_done(sid, false);
                    release_batch_slot(sid, true);
                }
            } else {
                if (r.spec_skip_rounds > 0) r.spec_skip_rounds--;
                if (!prepare_global_write_range(sid, r.pos, 1)) {
                    std::fprintf(stderr,
                        "[zako-gemma4-batch] KV OOM backpressure rid=%s slot=%d pos=%d\n",
                        s.request_id.c_str(), sid, r.pos);
                    s.finish_reason = "length";
                    emit_done(sid, false);
                    release_batch_slot(sid, false);
                    continue;
                }
                forward_decode_b1_slot(sid, tok, r.pos);
                if (!(r.has_vision || r.has_audio)) {
                    slot_prefix_caches[static_cast<size_t>(sid)].append_token(tok);
                }
                r.pos += 1;
                zako_grammar::JsonGrammarMask* active_g =
                    (!r.in_think && s.grammar.mode() != zako_grammar::GrammarMode::NONE) ? &s.grammar : nullptr;
                r.next_tok = r.force_close_think
                    ? kGemma4EndChannelTok
                    : sample_token_with_grammar(
                        r.sp, r.rng, r.token_counts, r.scratch_dist, active_g, sid);
                if (r.want_logprobs) {
                    compute_logits_logprobs(*this, d_logits, r.next_tok, r.top_logprobs, r.next_lp);
                }
                last_h_norm_slot = sid;
                r.backbone_h_row = 0;
            }
        } else if (active_decode_slots.size() >= 2) {
            batch_plan.clear();
            for (int sid : active_decode_slots) {
                auto& s = slots[static_cast<size_t>(sid)];
                auto& r = rt[static_cast<size_t>(sid)];
                const int32_t tok = r.next_tok;

                emit_tok(sid, tok);
                r.token_counts[tok]++;

                bool finished = step_slot_token(sid, tok);
                if (finished || r.pos + 1 >= slot_seq_cap) {
                    emit_done(sid, false);
                    release_batch_slot(sid, true);
                    continue;
                }
                if (!prepare_global_write_range(sid, r.pos, 1)) {
                    std::fprintf(stderr,
                        "[zako-gemma4-batch] KV OOM backpressure rid=%s slot=%d pos=%d\n",
                        s.request_id.c_str(), sid, r.pos);
                    s.finish_reason = "length";
                    emit_done(sid, false);
                    release_batch_slot(sid, false);
                    continue;
                }
                batch_plan.push(sid, tok, r.pos);
            }

            const int B = batch_plan.size();
            if (B >= 2) {
                float* d_logits_B = detail::batch_logits_ptr(*this, B);
                forward_decode_batch_slots(
                    *this, B,
                    batch_plan.slots.data(),
                    batch_plan.tokens.data(),
                    batch_plan.positions.data(),
                    d_logits_B);
                last_h_norm_slot = -1;

                batch_sample_refs.resize(static_cast<size_t>(B));
                batch_sampled_toks.resize(static_cast<size_t>(B));
                for (int i = 0; i < B; ++i) {
                    const int sid = batch_plan.slots[static_cast<size_t>(i)];
                    auto& s = slots[static_cast<size_t>(sid)];
                    auto& r = rt[static_cast<size_t>(sid)];
                    batch_sample_refs[static_cast<size_t>(i)] = BatchSampleSlotRef{
                        &r.sp,
                        &r.rng,
                        &r.token_counts,
                        &r.scratch_dist,
                        (!r.in_think && s.grammar.mode() != zako_grammar::GrammarMode::NONE) ? &s.grammar : nullptr,
                        sid
                    };
                }
                sample_batch_slots(
                    *this, B, d_logits_B,
                    batch_sample_refs.data(),
                    batch_sampled_toks.data());

                for (int i = 0; i < B; ++i) {
                    const int sid = batch_plan.slots[static_cast<size_t>(i)];
                    auto& r = rt[static_cast<size_t>(sid)];
                    if (!(r.has_vision || r.has_audio)) {
                        slot_prefix_caches[static_cast<size_t>(sid)].append_token(
                            batch_plan.tokens[static_cast<size_t>(i)]);
                    }
                    r.pos      += 1;
                    r.next_tok  = r.force_close_think
                        ? kGemma4EndChannelTok
                        : batch_sampled_toks[static_cast<size_t>(i)];
                    if (r.want_logprobs) {
                        compute_logits_logprobs(
                            *this,
                            d_logits_B + static_cast<int64_t>(i) * cfg.vocab_size,
                            r.next_tok,
                            r.top_logprobs,
                            r.next_lp);
                    }
                }
            } else if (B == 1) {
                const int sid     = batch_plan.slots[0];
                const int32_t tok = batch_plan.tokens[0];
                const int32_t pos = batch_plan.positions[0];
                auto& s = slots[static_cast<size_t>(sid)];
                auto& r = rt[static_cast<size_t>(sid)];
                forward_decode_b1_slot(sid, tok, pos);
                if (!(r.has_vision || r.has_audio)) {
                    slot_prefix_caches[static_cast<size_t>(sid)].append_token(tok);
                }
                r.pos += 1;
                zako_grammar::JsonGrammarMask* active_g =
                    (!r.in_think && s.grammar.mode() != zako_grammar::GrammarMode::NONE) ? &s.grammar : nullptr;
                r.next_tok = r.force_close_think
                    ? kGemma4EndChannelTok
                    : sample_token_with_grammar(
                        r.sp, r.rng, r.token_counts, r.scratch_dist, active_g, sid);
                if (r.want_logprobs) {
                    compute_logits_logprobs(*this, d_logits, r.next_tok, r.top_logprobs, r.next_lp);
                }
                last_h_norm_slot = sid;
                r.backbone_h_row = 0;
            }
        }
    }
    return 0;
}

} // namespace gemma4
