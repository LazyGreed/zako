#pragma once
// CPU embedding/PLE staging & prefetch, NVMe cold expert cache, and VRAM stage decode cache.

// ========================================================================
// Core Target Forward Pass (B=1, B=8 verify, B<=256 prefill, or B<=16 multi-slot!)
// ========================================================================
inline void Qwen4IQEngine::dequant_embed_row_to_bf16(const uint8_t* raw, uint32_t gtype, int n_elems, __nv_bfloat16* dst) {
    if (gtype == GGML_TYPE_Q8_0) {
        const block_q8_0* blks = reinterpret_cast<const block_q8_0*>(raw);
        for (int bi = 0; bi < n_elems / 32; ++bi) {
            float d = __half2float(blks[bi].d);
            for (int j = 0; j < 32; ++j) dst[bi * 32 + j] = __float2bfloat16((float)blks[bi].qs[j] * d);
        }
    } else if (gtype == GGML_TYPE_Q5_K) {
        float tmp[HIDDEN_SIZE];
        bw_contract::dequant_q5_k_row_f32(raw, n_elems, tmp);
        for (int i = 0; i < n_elems; ++i) dst[i] = __float2bfloat16(tmp[i]);
    } else if (gtype == GGML_TYPE_IQ4_NL) {
        float tmp[32];
        for (int bi = 0; bi < n_elems / 32; ++bi) {
            bw_contract::PleCodec::dequant_block_iq4_nl(raw + (size_t)bi * 18, tmp);
            for (int j = 0; j < 32; ++j) dst[bi * 32 + j] = __float2bfloat16(tmp[j]);
        }
    } else if (gtype == GGML_TYPE_F16) {
        const uint16_t* src16 = reinterpret_cast<const uint16_t*>(raw);
        for (int i = 0; i < n_elems; ++i) dst[i] = __float2bfloat16(bw_contract::fp16_bits_to_f32(src16[i]));
    } else {
        memcpy(dst, raw, (size_t)n_elems * sizeof(__nv_bfloat16));
    }
}

// Wave 65B: CPU on-demand embed_tokens lookup (16 MiB direct-mapped hot-token cache)
inline const __nv_bfloat16* Qwen4IQEngine::cpu_get_embed_row(int64_t tok) {
    size_t ci = (size_t)(((uint64_t)tok * 11400714819323198485ULL) >> (64 - EMB_CACHE_BITS)) & (EMB_CACHE_SLOTS - 1);
    EmbCacheEntry& ent = emb_cache[ci];
    if (tok < 0 || tok >= VOCAB_SIZE) tok = 0;
    if (ent.tok != tok) {
        uint8_t raw[8192];
        ssize_t got = pread_exact(embed_fd, raw, embed_row_bytes, embed_file_off + (uint64_t)tok * embed_row_bytes, embed_direct_io);
        if (got == (ssize_t)embed_row_bytes) {
            dequant_embed_row_to_bf16(raw, embed_gtype, HIDDEN_SIZE, ent.vals);
        } else {
            memset(ent.vals, 0, sizeof(ent.vals));
        }
        ent.tok = tok;
    }
    return ent.vals;
}

inline void Qwen4IQEngine::cpu_embed_widen_to_device(int B) {
    CUDA_CHECK(cudaMemcpyAsync(h_ple_tok_tmp, d_tok_ids, (size_t)B * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    // Wave 85: Parallel NVMe QD=B embed fetch for non-colliding misses
    int miss_idx[16];
    size_t miss_ci[16];
    int n_miss = 0;
    if (B > 1 && B <= 16) {
        for (int b = 0; b < B; ++b) {
            int64_t tok = h_ple_tok_tmp[b];
            if (tok < 0 || tok >= VOCAB_SIZE) tok = 0;
            size_t ci = (size_t)(((uint64_t)tok * 11400714819323198485ULL) >> (64 - EMB_CACHE_BITS)) & (EMB_CACHE_SLOTS - 1);
            if (emb_cache[ci].tok != tok) {
                bool dup = false;
                for (int j = 0; j < n_miss; ++j) if (miss_ci[j] == ci) { dup = true; break; }
                if (!dup) { miss_idx[n_miss] = b; miss_ci[n_miss] = ci; n_miss++; }
            }
        }
        if (n_miss > 1) {
            using SelfT = std::remove_pointer_t<decltype(this)>;
            struct EmbCtx { SelfT* self; int* miss_idx; } ectx{this, miss_idx};
            auto ework = [](int i, void* p) {
                auto* c = reinterpret_cast<EmbCtx*>(p);
                c->self->cpu_get_embed_row(c->self->h_ple_tok_tmp[c->miss_idx[i]]);
            };
            cpu_parallel_for(n_miss, std::min(cpu_cold_threads, n_miss), ework, &ectx);
        }
    }
    for (int b = 0; b < B; ++b) {
        const __nv_bfloat16* row = cpu_get_embed_row(h_ple_tok_tmp[b]);
        __nv_bfloat16* dst = h_embed_hyper_tmp + (size_t)b * HC_DIM;
        memcpy(dst + 0 * HIDDEN_SIZE, row, HIDDEN_SIZE * sizeof(__nv_bfloat16));
        memcpy(dst + 1 * HIDDEN_SIZE, row, HIDDEN_SIZE * sizeof(__nv_bfloat16));
        memcpy(dst + 2 * HIDDEN_SIZE, row, HIDDEN_SIZE * sizeof(__nv_bfloat16));
        memcpy(dst + 3 * HIDDEN_SIZE, row, HIDDEN_SIZE * sizeof(__nv_bfloat16));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_hyper, h_embed_hyper_tmp, (size_t)B * HC_DIM * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
}

inline void Qwen4IQEngine::cpu_df_embed_anchor_to_device(int64_t anchor) {
    const __nv_bfloat16* row = cpu_get_embed_row(anchor);
    memcpy(h_df_anchor_emb, row, HIDDEN_SIZE * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpyAsync(d_df_x, h_df_anchor_emb, HIDDEN_SIZE * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_df_x + HIDDEN_SIZE, d_df_mask7, 7 * HIDDEN_SIZE * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
}

// Wave 65B: 12-thread parallel per-head on-demand PLE IQ4_NL lookup (lock-free 16-bank 20 MiB hot-row cache, NVMe QD=12!)
// Wave 105: Split PLE staging (before Layer 0, reusing embed sync) from host NVMe lookup + H2D commit!
inline void Qwen4IQEngine::cpu_ple_stage_inputs(int B, bool is_multi_slot, bool tok_already_staged) {
    if (!tok_already_staged) {
        CUDA_CHECK(cudaMemcpyAsync(h_ple_tok_tmp, d_tok_ids, (size_t)B * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    }
    if (is_multi_slot) {
        CUDA_CHECK(cudaMemcpyAsync(h_ple_slots_tmp, d_batch_slots, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_ple_prev_tmp, d_ple_prev_all, (size_t)max_slots * 2 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    } else {
        CUDA_CHECK(cudaMemcpyAsync(h_ple_prev_tmp, d_ple_prev, 2 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

inline void Qwen4IQEngine::cpu_ple_compute_host(int B, bool is_multi_slot) {

    using SelfT = std::remove_pointer_t<decltype(this)>;
    struct PleJobCtx {
        SelfT* self;
        int B;
        bool is_multi_slot;
        std::atomic<uint64_t> misses{0};
    } jctx{this, B, is_multi_slot, 0};

    auto worker = [](int h, void* pctx) {
        auto* ctx = reinterpret_cast<PleJobCtx*>(pctx);
        SelfT* s = ctx->self;
        const size_t row_bytes = s->ple_codec.row_bytes;
        constexpr size_t BANK_BITS = PLE_CACHE_BITS - 4; // 16,384 slots per head bank
        constexpr size_t BANK_SIZE = (1ULL << BANK_BITS);
        constexpr size_t BANK_MASK = BANK_SIZE - 1;
        PleCacheEntry* bank = s->ple_cache.data() + (size_t)h * BANK_SIZE;
        int64_t vs = s->h_ple_vsz[h];
        int64_t off_h = s->h_ple_offs[h];
        uint64_t local_misses = 0;
        float row_f32[PLE_HEAD_DIM];

        for (int b = 0; b < ctx->B; ++b) {
            int64_t t0 = s->h_ple_tok_tmp[b];
            int64_t t1, t2;
            if (ctx->is_multi_slot) {
                int sl = s->h_ple_slots_tmp[b];
                int vt = s->batch_verify_vt;
                if (vt > 1) {
                    int k = b % vt;
                    t1 = (k >= 1) ? s->h_ple_tok_tmp[b - 1] : s->h_ple_prev_tmp[sl * 2 + 1];
                    t2 = (k >= 2) ? s->h_ple_tok_tmp[b - 2] : ((k == 1) ? s->h_ple_prev_tmp[sl * 2 + 1] : s->h_ple_prev_tmp[sl * 2 + 0]);
                } else {
                    t1 = s->h_ple_prev_tmp[sl * 2 + 1];
                    t2 = s->h_ple_prev_tmp[sl * 2 + 0];
                }
            } else {
                t1 = (b >= 1) ? s->h_ple_tok_tmp[b - 1] : s->h_ple_prev_tmp[1];
                t2 = (b >= 2) ? s->h_ple_tok_tmp[b - 2] : ((b == 1) ? s->h_ple_prev_tmp[1] : s->h_ple_prev_tmp[0]);
            }
            if (t1 == PLE_EOS_ID) t2 = PLE_EOS_ID;
            int64_t mixed = (t0 * s->h_ple_mult[0]) ^ (t1 * s->h_ple_mult[1]);
            if (h >= 8) mixed ^= (t2 * s->h_ple_mult[2]);
            int64_t rem = mixed % vs;
            if (rem < 0) rem += vs;
            int64_t row = rem + off_h;

            size_t ci = (size_t)(((uint64_t)row * 11400714819323198485ULL) >> (64 - BANK_BITS)) & BANK_MASK;
            PleCacheEntry& ent = bank[ci];
            if (ent.row != row) {
                off_t foff = (off_t)(s->ple_file_off + (uint64_t)row * row_bytes);
                ssize_t got = pread_exact(s->ple_fd, ent.raw, row_bytes, (uint64_t)foff, s->ple_direct_io);
                if (got != (ssize_t)row_bytes) {
                    memset(ent.raw, 0, row_bytes);
                }
                ent.row = row;
                local_misses++;
            }
            __nv_bfloat16* out_h = s->h_ple_emb_tmp + (size_t)b * PLE_IN_DIM + h * PLE_HEAD_DIM;
            s->ple_codec.dequant_row_f32(ent.raw, row_f32);
            for (int i = 0; i < PLE_HEAD_DIM; ++i) {
                out_h[i] = __float2bfloat16(row_f32[i]);
            }
        }
        if (local_misses > 0) ctx->misses.fetch_add(local_misses, std::memory_order_relaxed);
    };

    cpu_parallel_for(16, cpu_cold_threads, worker, &jctx);
    uint64_t dm = jctx.misses.load(std::memory_order_relaxed);
    if (dm > 0) {
        uint64_t prev_bucket = ple_cache_misses >> 12;
        ple_cache_misses += dm;
        if ((ple_cache_misses >> 12) > prev_bucket) {
            posix_fadvise(ple_fd, (off_t)ple_file_off, (off_t)ple_file_bytes, POSIX_FADV_DONTNEED);
        }
    }
}

inline void Qwen4IQEngine::cpu_ple_commit_h2d(int B) {
    CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_tmp, (size_t)B * PLE_IN_DIM * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
}

// Wave 113: Parallel QD=12 host embed prefetch for arbitrary chunk B<=512 (zero GPU sync!)
inline void Qwen4IQEngine::cpu_embed_prefetch_range(const int64_t* toks, int B, __nv_bfloat16* out_hyper) {
    if (B > 1) {
        int miss_idx[512];
        size_t miss_ci[512];
        int n_miss = 0;
        for (int b = 0; b < B; ++b) {
            int64_t tok = toks[b];
            if (tok < 0 || tok >= VOCAB_SIZE) tok = 0;
            size_t ci = (size_t)(((uint64_t)tok * 11400714819323198485ULL) >> (64 - EMB_CACHE_BITS)) & (EMB_CACHE_SLOTS - 1);
            if (emb_cache[ci].tok != tok) {
                bool dup = false;
                for (int j = 0; j < n_miss; ++j) if (miss_ci[j] == ci) { dup = true; break; }
                if (!dup && n_miss < 512) { miss_idx[n_miss] = b; miss_ci[n_miss] = ci; n_miss++; }
            }
        }
        if (n_miss > 1) {
            using SelfT = std::remove_pointer_t<decltype(this)>;
            struct EmbRangeCtx { SelfT* self; const int64_t* toks; int* miss_idx; } ectx{this, toks, miss_idx};
            auto ework = [](int i, void* p) {
                auto* c = reinterpret_cast<EmbRangeCtx*>(p);
                c->self->cpu_get_embed_row(c->toks[c->miss_idx[i]]);
            };
            cpu_parallel_for(n_miss, std::min(cpu_cold_threads, n_miss), ework, &ectx);
        }
    }
    for (int b = 0; b < B; ++b) {
        const __nv_bfloat16* row = cpu_get_embed_row(toks[b]);
        __nv_bfloat16* dst = out_hyper + (size_t)b * HC_DIM;
        memcpy(dst + 0 * HIDDEN_SIZE, row, HIDDEN_SIZE * sizeof(__nv_bfloat16));
        memcpy(dst + 1 * HIDDEN_SIZE, row, HIDDEN_SIZE * sizeof(__nv_bfloat16));
        memcpy(dst + 2 * HIDDEN_SIZE, row, HIDDEN_SIZE * sizeof(__nv_bfloat16));
        memcpy(dst + 3 * HIDDEN_SIZE, row, HIDDEN_SIZE * sizeof(__nv_bfloat16));
    }
}

// Wave 113: Lock-free 12T host PLE compute directly from host token slice (zero GPU sync!)
inline void Qwen4IQEngine::cpu_ple_compute_range(const int64_t* toks, int B, int64_t prev0, int64_t prev1, __nv_bfloat16* out_ple) {
    using SelfT = std::remove_pointer_t<decltype(this)>;
    struct PleRangeCtx {
        SelfT* self;
        const int64_t* toks;
        int B;
        int64_t prev0;
        int64_t prev1;
        __nv_bfloat16* out_ple;
        std::atomic<uint64_t> misses{0};
    } jctx{this, toks, B, prev0, prev1, out_ple, 0};

    auto worker = [](int h, void* pctx) {
        auto* ctx = reinterpret_cast<PleRangeCtx*>(pctx);
        SelfT* s = ctx->self;
        const size_t row_bytes = s->ple_codec.row_bytes;
        constexpr size_t BANK_BITS = PLE_CACHE_BITS - 4;
        constexpr size_t BANK_SIZE = (1ULL << BANK_BITS);
        constexpr size_t BANK_MASK = BANK_SIZE - 1;
        PleCacheEntry* bank = s->ple_cache.data() + (size_t)h * BANK_SIZE;
        int64_t vs = s->h_ple_vsz[h];
        int64_t off_h = s->h_ple_offs[h];
        uint64_t local_misses = 0;
        float row_f32[PLE_HEAD_DIM];

#ifdef __linux__
        // sm_120+/sm_121a: Batched O_DIRECT PLE reads via io_uring (QD=32/worker -> ~37x faster NVMe IOPS!).
        if (s->gpu_sm_major >= 12 && s->ple_direct_io && ctx->B >= 32 && row_bytes <= 4096) {
            constexpr int QD = 32;
            constexpr size_t SLOT_BYTES = 8192;
            struct io_uring_params up{};
            int rfd = zako_io_uring_setup(QD, &up);
            if (rfd >= 0) {
                size_t sq_sz = up.sq_off.array + up.sq_entries * sizeof(unsigned);
                size_t cq_sz = up.cq_off.cqes + up.cq_entries * sizeof(struct io_uring_cqe);
                void* sq_ptr = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQ_RING);
                void* cq_ptr = mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_CQ_RING);
                auto* sqes = (struct io_uring_sqe*)mmap(nullptr, up.sq_entries * sizeof(struct io_uring_sqe), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQES);
                void* io_bufs = nullptr;
                bool mem_ok = (sq_ptr != MAP_FAILED && cq_ptr != MAP_FAILED && sqes != MAP_FAILED &&
                               posix_memalign(&io_bufs, 4096, QD * SLOT_BYTES) == 0 && io_bufs != nullptr);
                if (mem_ok) {
                    unsigned* sq_tail = (unsigned*)((char*)sq_ptr + up.sq_off.tail);
                    unsigned* sq_mask = (unsigned*)((char*)sq_ptr + up.sq_off.ring_mask);
                    unsigned* sq_arr  = (unsigned*)((char*)sq_ptr + up.sq_off.array);
                    unsigned* cq_head = (unsigned*)((char*)cq_ptr + up.cq_off.head);
                    unsigned* cq_tail = (unsigned*)((char*)cq_ptr + up.cq_off.tail);
                    unsigned* cq_mask = (unsigned*)((char*)cq_ptr + up.cq_off.ring_mask);
                    auto* cqes = (struct io_uring_cqe*)((char*)cq_ptr + up.cq_off.cqes);

                    struct PendMiss { int b; size_t ci; int64_t row; size_t head; };
                    PendMiss pend[QD];
                    int n_pend = 0;

                    auto flush_pend = [&]() {
                        if (n_pend == 0) return;
                        unsigned tail = *sq_tail;
                        for (int i = 0; i < n_pend; ++i) {
                            uint64_t foff = s->ple_file_off + (uint64_t)pend[i].row * row_bytes;
                            uint64_t a_off = foff & ~4095ULL;
                            size_t hd = (size_t)(foff - a_off);
                            size_t a_len = (hd + row_bytes + 4095ULL) & ~4095ULL;
                            pend[i].head = hd;
                            unsigned idx = tail & *sq_mask;
                            struct io_uring_sqe* sqe = &sqes[idx];
                            memset(sqe, 0, sizeof(*sqe));
                            sqe->opcode = IORING_OP_READ;
                            sqe->fd = s->ple_fd;
                            sqe->off = a_off;
                            sqe->addr = (uint64_t)((uint8_t*)io_bufs + (size_t)i * SLOT_BYTES);
                            sqe->len = (uint32_t)a_len;
                            sqe->user_data = (uint64_t)i;
                            sq_arr[idx] = idx;
                            tail++;
                        }
                        __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
                        int got_c = 0;
                        int res_ok[QD];
                        for (int i = 0; i < n_pend; ++i) res_ok[i] = -1;
                        while (got_c < n_pend) {
                            int to_sub = (got_c == 0) ? n_pend : 0;
                            int r = zako_io_uring_enter(rfd, (unsigned)to_sub, (unsigned)(n_pend - got_c), IORING_ENTER_GETEVENTS);
                            if (r < 0 && errno == EINTR) continue;
                            unsigned ch = *cq_head;
                            unsigned ct = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                            while (ch != ct) {
                                struct io_uring_cqe* cqe = &cqes[ch & *cq_mask];
                                int slot = (int)cqe->user_data;
                                if (slot >= 0 && slot < n_pend) res_ok[slot] = cqe->res;
                                ch++;
                                got_c++;
                            }
                            __atomic_store_n(cq_head, ch, __ATOMIC_RELEASE);
                            if (r < 0) break;
                        }
                        for (int i = 0; i < n_pend; ++i) {
                            PleCacheEntry& ent = bank[pend[i].ci];
                            if (res_ok[i] >= (int)(pend[i].head + row_bytes)) {
                                memcpy(ent.raw, (uint8_t*)io_bufs + (size_t)i * SLOT_BYTES + pend[i].head, row_bytes);
                            } else {
                                memset(ent.raw, 0, row_bytes);
                            }
                            ent.row = pend[i].row;
                            local_misses++;
                            __nv_bfloat16* out_h = ctx->out_ple + (size_t)pend[i].b * PLE_IN_DIM + h * PLE_HEAD_DIM;
                            s->ple_codec.dequant_row_f32(ent.raw, row_f32);
                            for (int k = 0; k < PLE_HEAD_DIM; ++k) out_h[k] = __float2bfloat16(row_f32[k]);
                        }
                        n_pend = 0;
                    };

                    for (int b = 0; b < ctx->B; ++b) {
                        int64_t t0 = ctx->toks[b];
                        int64_t t1 = (b >= 1) ? ctx->toks[b - 1] : ctx->prev1;
                        int64_t t2 = (b >= 2) ? ctx->toks[b - 2] : ((b == 1) ? ctx->prev1 : ctx->prev0);
                        if (t1 == PLE_EOS_ID) t2 = PLE_EOS_ID;
                        int64_t mixed = (t0 * s->h_ple_mult[0]) ^ (t1 * s->h_ple_mult[1]);
                        if (h >= 8) mixed ^= (t2 * s->h_ple_mult[2]);
                        int64_t rem = mixed % vs;
                        if (rem < 0) rem += vs;
                        int64_t row = rem + off_h;

                        size_t ci = (size_t)(((uint64_t)row * 11400714819323198485ULL) >> (64 - BANK_BITS)) & BANK_MASK;
                        bool ci_pending = false;
                        for (int p = 0; p < n_pend; ++p) {
                            if (pend[p].ci == ci) { ci_pending = true; break; }
                        }
                        if (ci_pending) flush_pend();

                        PleCacheEntry& ent = bank[ci];
                        if (ent.row == row) {
                            __nv_bfloat16* out_h = ctx->out_ple + (size_t)b * PLE_IN_DIM + h * PLE_HEAD_DIM;
                            s->ple_codec.dequant_row_f32(ent.raw, row_f32);
                            for (int k = 0; k < PLE_HEAD_DIM; ++k) out_h[k] = __float2bfloat16(row_f32[k]);
                        } else {
                            pend[n_pend++] = {b, ci, row, 0};
                            if (n_pend == QD) flush_pend();
                        }
                    }
                    flush_pend();
                    free(io_bufs);
                    munmap(sqes, up.sq_entries * sizeof(struct io_uring_sqe));
                    munmap(cq_ptr, cq_sz);
                    munmap(sq_ptr, sq_sz);
                    close(rfd);
                    if (local_misses > 0) ctx->misses.fetch_add(local_misses, std::memory_order_relaxed);
                    return;
                }
                if (io_bufs) free(io_bufs);
                if (sqes != MAP_FAILED) munmap(sqes, up.sq_entries * sizeof(struct io_uring_sqe));
                if (cq_ptr != MAP_FAILED) munmap(cq_ptr, cq_sz);
                if (sq_ptr != MAP_FAILED) munmap(sq_ptr, sq_sz);
                close(rfd);
            }
        }
#endif

        for (int b = 0; b < ctx->B; ++b) {
            int64_t t0 = ctx->toks[b];
            int64_t t1 = (b >= 1) ? ctx->toks[b - 1] : ctx->prev1;
            int64_t t2 = (b >= 2) ? ctx->toks[b - 2] : ((b == 1) ? ctx->prev1 : ctx->prev0);
            if (t1 == PLE_EOS_ID) t2 = PLE_EOS_ID;
            int64_t mixed = (t0 * s->h_ple_mult[0]) ^ (t1 * s->h_ple_mult[1]);
            if (h >= 8) mixed ^= (t2 * s->h_ple_mult[2]);
            int64_t rem = mixed % vs;
            if (rem < 0) rem += vs;
            int64_t row = rem + off_h;

            size_t ci = (size_t)(((uint64_t)row * 11400714819323198485ULL) >> (64 - BANK_BITS)) & BANK_MASK;
            PleCacheEntry& ent = bank[ci];
            if (ent.row != row) {
                off_t foff = (off_t)(s->ple_file_off + (uint64_t)row * row_bytes);
                ssize_t got = pread_exact(s->ple_fd, ent.raw, row_bytes, (uint64_t)foff, s->ple_direct_io);
                if (got != (ssize_t)row_bytes) {
                    memset(ent.raw, 0, row_bytes);
                }
                ent.row = row;
                local_misses++;
            }
            __nv_bfloat16* out_h = ctx->out_ple + (size_t)b * PLE_IN_DIM + h * PLE_HEAD_DIM;
            s->ple_codec.dequant_row_f32(ent.raw, row_f32);
            for (int i = 0; i < PLE_HEAD_DIM; ++i) {
                out_h[i] = __float2bfloat16(row_f32[i]);
            }
        }
        if (local_misses > 0) ctx->misses.fetch_add(local_misses, std::memory_order_relaxed);
    };

    cpu_parallel_for(16, cpu_cold_threads, worker, &jctx);
    uint64_t dm = jctx.misses.load(std::memory_order_relaxed);
    if (dm > 0) {
        uint64_t prev_bucket = ple_cache_misses >> 12;
        ple_cache_misses += dm;
        if ((ple_cache_misses >> 12) > prev_bucket) {
            posix_fadvise(ple_fd, (off_t)ple_file_off, (off_t)ple_file_bytes, POSIX_FADV_DONTNEED);
        }
    }
}

// Wave 65: Repurpose idle d_exp_stage slab (~332 MiB) during decode as dynamic hot-expert VRAM cache (0 extra VRAM!)
inline uint8_t* Qwen4IQEngine::alloc_nvme_slot(int l, int e, bool& hit, uint8_t* pin_mask) {
    size_t set_idx = (((uint64_t)(l * NUM_EXPERTS + e) * 11400714819323198485ULL) >> 58) & (NVME_EXP_SETS - 1);
    size_t base = set_idx * NVME_EXP_WAYS;
    uint8_t pm = pin_mask ? *pin_mask : 0;
    for (size_t w = 0; w < NVME_EXP_WAYS; ++w) {
        auto& sl = nvme_exp_slots[base + w];
        if (sl.layer == l && sl.exp == e) {
            sl.ref = 1;
            if (pin_mask) *pin_mask |= (uint8_t)(1u << w);
            hit = true;
            return nvme_exp_data + (base + w) * nvme_slot_bytes;
        }
    }
    hit = false;
    size_t victim = 0;
    for (size_t w = 0; w < NVME_EXP_WAYS; ++w) {
        if ((pm & (1u << w)) == 0 && nvme_exp_slots[base + w].layer < 0) { victim = w; goto found_v; }
    }
    // Second-chance (Clock) replacement: protect recently hit & batch-pinned experts
    {
        size_t hand = nvme_set_rr[set_idx] % NVME_EXP_WAYS;
        for (size_t step = 0; step < NVME_EXP_WAYS * 2; ++step) {
            if ((pm & (1u << hand)) == 0) {
                auto& cand = nvme_exp_slots[base + hand];
                if (cand.ref == 0) {
                    victim = hand;
                    nvme_set_rr[set_idx] = (uint8_t)((hand + 1) % NVME_EXP_WAYS);
                    goto found_v;
                }
                cand.ref = 0;
            }
            hand = (hand + 1) % NVME_EXP_WAYS;
        }
        for (size_t w = 0; w < NVME_EXP_WAYS; ++w) {
            if ((pm & (1u << w)) == 0) { victim = w; goto found_v; }
        }
        victim = hand;
        nvme_set_rr[set_idx] = (uint8_t)((hand + 1) % NVME_EXP_WAYS);
    }
found_v:
    size_t idx = base + victim;
    nvme_exp_slots[idx].layer = l;
    nvme_exp_slots[idx].exp = e;
    nvme_exp_slots[idx].ref = 1;
    if (pin_mask) *pin_mask |= (uint8_t)(1u << victim);
    return nvme_exp_data + idx * nvme_slot_bytes;
}

inline void Qwen4IQEngine::read_nvme_blob(int l, int e, uint8_t* dst, uint8_t* dio_scratch) const {
    size_t bsz = exp_blob_bytes(l, e);
    uint64_t foff = use_lamq ? h_lamq_entries[(size_t)l * NUM_EXPERTS + e].file_off : (layers[l].exp_file_off + (uint64_t)e * bsz);
    auto pread_exact = [&](uint8_t* buf, size_t need, off_t off, size_t min_need) -> bool {
        size_t done = 0;
        while (done < need) {
            ssize_t r = pread(exp_direct_fd, buf + done, need - done, off + (off_t)done);
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return (done >= min_need);
            done += (size_t)r;
        }
        return true;
    };
    if (exp_direct_io) {
        constexpr uint64_t ALIGN = 4096;
        uint64_t a_off = foff & ~(ALIGN - 1);
        size_t head = (size_t)(foff - a_off);
        size_t a_len = (head + bsz + ALIGN - 1) & ~(ALIGN - 1);
        const bool dst_aligned = (((uintptr_t)dst & (ALIGN - 1)) == 0);
        const bool dst_in_nvme_pool = (nvme_exp_data != nullptr &&
                                       dst >= nvme_exp_data &&
                                       dst < nvme_exp_data + NVME_EXP_SLOTS * nvme_slot_bytes);
        if (head == 0 && a_len <= nvme_slot_bytes && dst_aligned && (a_len == bsz || dst_in_nvme_pool)) {
            if (!pread_exact(dst, a_len, (off_t)a_off, bsz)) {
                fprintf(stderr, "[FATAL] O_DIRECT pread_exact(direct) failed (l=%d e=%d a_len=%zu a_off=%llu errno=%d)\n",
                        l, e, a_len, (unsigned long long)a_off, errno);
                abort();
            }
        } else {
            if (!pread_exact(dio_scratch, a_len, (off_t)a_off, head + bsz)) {
                fprintf(stderr, "[FATAL] O_DIRECT pread_exact failed (l=%d e=%d a_len=%zu a_off=%llu errno=%d)\n",
                        l, e, a_len, (unsigned long long)a_off, errno);
                abort();
            }
            memcpy(dst, dio_scratch + head, bsz);
        }
    } else {
        if (!pread_exact(dst, bsz, (off_t)foff, bsz)) {
            fprintf(stderr, "[FATAL] buffered pread_exact failed (l=%d e=%d bsz=%zu foff=%llu errno=%d)\n",
                    l, e, bsz, (unsigned long long)foff, errno);
            abort();
        }
    }
}

inline const uint8_t* Qwen4IQEngine::get_nvme_cold_expert(int l, int e) {
    bool hit = false;
    uint8_t* dst = alloc_nvme_slot(l, e, hit);
    if (hit) return dst;
    read_nvme_blob(l, e, dst, nvme_dio_tmp);
    nvme_exp_misses++;
    return dst;
}

// Split Phase 1: check cache hits and allocate unpinned slots for misses without mutating on set overflow.
inline bool Qwen4IQEngine::plan_nvme_experts(int l, const int* eids, int n_eids, const uint8_t** hit_ptrs, uint8_t* is_hit, NvmeMissJob* jobs, int& n_jobs) {
    n_jobs = 0;
    if (n_eids <= 0) return true;
    uint8_t set_pin[NVME_EXP_SETS]{};
    uint8_t set_miss_cnt[NVME_EXP_SETS]{};
    for (int i = 0; i < n_eids; ++i) {
        is_hit[i] = 0;
        hit_ptrs[i] = nullptr;
        int e = eids[i];
        size_t set_idx = (((uint64_t)(l * NUM_EXPERTS + e) * 11400714819323198485ULL) >> 58) & (NVME_EXP_SETS - 1);
        size_t base = set_idx * NVME_EXP_WAYS;
        bool found = false;
        for (size_t w = 0; w < NVME_EXP_WAYS; ++w) {
            auto& sl = nvme_exp_slots[base + w];
            if (sl.layer == l && sl.exp == e) {
                sl.ref = 1;
                set_pin[set_idx] |= (uint8_t)(1u << w);
                hit_ptrs[i] = nvme_exp_data + (base + w) * nvme_slot_bytes;
                is_hit[i] = 1;
                found = true;
                break;
            }
        }
        if (!found) set_miss_cnt[set_idx]++;
    }
    for (size_t s = 0; s < NVME_EXP_SETS; ++s) {
        if (set_miss_cnt[s] > 0) {
            int pinned = __builtin_popcount((unsigned)set_pin[s]);
            if (pinned + (int)set_miss_cnt[s] > (int)NVME_EXP_WAYS) return false;
        }
    }
    for (int i = 0; i < n_eids; ++i) {
        if (is_hit[i]) continue;
        int e = eids[i];
        size_t set_idx = (((uint64_t)(l * NUM_EXPERTS + e) * 11400714819323198485ULL) >> 58) & (NVME_EXP_SETS - 1);
        bool h2 = false;
        uint8_t* dst = alloc_nvme_slot(l, e, h2, &set_pin[set_idx]);
        if (h2) {
            hit_ptrs[i] = dst;
            is_hit[i] = 1;
        } else {
            jobs[n_jobs++] = {e, dst};
        }
    }
    return true;
}

// Split Phase 2: execute planned O_DIRECT NVMe reads concurrently across pinned CPU threads.
inline void Qwen4IQEngine::exec_nvme_miss_jobs(int l, const NvmeMissJob* jobs, int n_jobs) {
    if (n_jobs <= 0) return;
    nvme_exp_misses += (uint64_t)n_jobs;
    if (n_jobs == 1 || cpu_cold_threads <= 1) {
        for (int j = 0; j < n_jobs; ++j) read_nvme_blob(l, jobs[j].e, jobs[j].dst, nvme_dio_tmp);
    } else {
        struct NvmeCtx { const Qwen4IQEngine* self; int l; const NvmeMissJob* jobs; size_t dio_cap; } nctx{this, l, jobs, nvme_dio_cap};
        auto nwork = [](int idx, void* p) {
            auto* c = reinterpret_cast<NvmeCtx*>(p);
            thread_local uint8_t* tls_dio = nullptr;
            thread_local size_t   tls_cap = 0;
            if (tls_cap < c->dio_cap) {
                if (tls_dio) free(tls_dio);
                tls_dio = reinterpret_cast<uint8_t*>(aligned_alloc(4096, c->dio_cap));
                tls_cap = c->dio_cap;
            }
            c->self->read_nvme_blob(c->l, c->jobs[idx].e, c->jobs[idx].dst, tls_dio);
        };
        cpu_parallel_for(n_jobs, std::min(cpu_cold_threads, n_jobs), nwork, &nctx);
    }
}

inline void Qwen4IQEngine::fetch_nvme_experts_parallel(int l, const int* eids, int n_eids, const uint8_t** out_ptrs) {
    if (n_eids <= 0) return;
    struct MissJob { int e; uint8_t* dst; };
    MissJob jobs[256];
    int n_jobs = 0;
    uint8_t set_pin[NVME_EXP_SETS]{};
    int overflow[256];
    int n_ov = 0;

    // Pass 1: pin all cache hits in this batch first so misses can NEVER evict a hit!
    uint8_t is_hit[256]{};
    for (int i = 0; i < n_eids; ++i) {
        int e = eids[i];
        size_t set_idx = (((uint64_t)(l * NUM_EXPERTS + e) * 11400714819323198485ULL) >> 58) & (NVME_EXP_SETS - 1);
        size_t base = set_idx * NVME_EXP_WAYS;
        for (size_t w = 0; w < NVME_EXP_WAYS; ++w) {
            auto& sl = nvme_exp_slots[base + w];
            if (sl.layer == l && sl.exp == e) {
                sl.ref = 1;
                set_pin[set_idx] |= (uint8_t)(1u << w);
                out_ptrs[i] = nvme_exp_data + (base + w) * nvme_slot_bytes;
                is_hit[i] = 1;
                break;
            }
        }
    }
    // Pass 2: allocate unpinned victim slots for misses
    for (int i = 0; i < n_eids; ++i) {
        if (is_hit[i]) continue;
        int e = eids[i];
        size_t set_idx = (((uint64_t)(l * NUM_EXPERTS + e) * 11400714819323198485ULL) >> 58) & (NVME_EXP_SETS - 1);
        if (set_pin[set_idx] == 0xFFu) {
            overflow[n_ov++] = i;
            continue;
        }
        bool h2 = false;
        uint8_t* dst = alloc_nvme_slot(l, e, h2, &set_pin[set_idx]);
        out_ptrs[i] = dst;
        if (!h2) {
            jobs[n_jobs++] = {e, dst};
        }
    }
    if (n_jobs > 0) {
        nvme_exp_misses += (uint64_t)n_jobs;
        if (n_jobs == 1 || cpu_cold_threads <= 1) {
            for (int j = 0; j < n_jobs; ++j) read_nvme_blob(l, jobs[j].e, jobs[j].dst, nvme_dio_tmp);
        } else {
            struct NvmeCtx { const Qwen4IQEngine* self; int l; const MissJob* jobs; size_t dio_cap; } nctx{this, l, jobs, nvme_dio_cap};
            auto nwork = [](int idx, void* p) {
                auto* c = reinterpret_cast<NvmeCtx*>(p);
                thread_local uint8_t* tls_dio = nullptr;
                thread_local size_t   tls_cap = 0;
                if (tls_cap < c->dio_cap) {
                    if (tls_dio) free(tls_dio);
                    tls_dio = reinterpret_cast<uint8_t*>(aligned_alloc(4096, c->dio_cap));
                    tls_cap = c->dio_cap;
                }
                c->self->read_nvme_blob(c->l, c->jobs[idx].e, c->jobs[idx].dst, tls_dio);
            };
            cpu_parallel_for(n_jobs, std::min(cpu_cold_threads, n_jobs), nwork, &nctx);
        }
    }
    // Rare >8-way same-set overflow fallback: avoid evicting pinned out_ptrs[] in the same batch!
    if (n_ov > 0) {
        if (!use_lamq) {
            static thread_local uint8_t* tls_ov_buf = nullptr;
            static thread_local size_t   tls_ov_cap = 0;
            size_t need_ov = (size_t)n_ov * nvme_slot_bytes;
            if (tls_ov_cap < need_ov) {
                if (tls_ov_buf) free(tls_ov_buf);
                tls_ov_buf = reinterpret_cast<uint8_t*>(aligned_alloc(4096, need_ov));
                tls_ov_cap = tls_ov_buf ? need_ov : 0;
            }
            for (int k = 0; k < n_ov; ++k) {
                int i = overflow[k];
                uint8_t* ov_dst = tls_ov_buf + (size_t)k * nvme_slot_bytes;
                read_nvme_blob(l, eids[i], ov_dst, nvme_dio_tmp);
                nvme_exp_misses++;
                out_ptrs[i] = ov_dst;
            }
        } else {
            for (int k = 0; k < n_ov; ++k) {
                int i = overflow[k];
                out_ptrs[i] = get_nvme_cold_expert(l, eids[i]);
            }
        }
    }
}

inline void Qwen4IQEngine::evict_stage_decode_cache() {
    if (!stage_cache_active) return;
    std::array<bool, NUM_LAYERS> dirty{};
    for (const auto& s : stage_cache_slots) {
        auto& lw = layers[s.layer];
        if (!lw.in_vram[s.exp] && !lw.is_nvme[s.exp]) {
            lw.h_cold_host_ptrs[s.exp] = h_exp_uva + (size_t)(lw.h_ptrs[s.exp] - d_exp_uva_dev);
            dirty[s.layer] = true;
        }
    }
    for (int l = 0; l < NUM_LAYERS; ++l) {
        if (!dirty[l] || !layers[l].d_exp_ptrs_gpu_only) continue;
        auto& lw = layers[l];
        std::array<const uint8_t*, NUM_EXPERTS> gpu_only{};
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            gpu_only[e] = lw.in_vram[e] ? lw.h_ptrs[e] : nullptr;
        }
        CUDA_CHECK(cudaMemcpy(lw.d_exp_ptrs_gpu_only, gpu_only.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    }
    stage_cache_slots.clear();
    std::fill(stage_slot_of.begin(), stage_slot_of.end(), -1);
    stage_promo_q.clear();
    stage_cache_active = false;
}

inline void Qwen4IQEngine::populate_stage_decode_cache() {
    if (!use_stage_decode_cache || stage_cache_active || d_exp_stage == nullptr || exp_stage_cap == 0) return;
    if (!use_cpu_cold_moe || vram_experts >= total_experts) return;
    uint64_t sum_h = 0;
    for (uint32_t c : h_exp_hist) sum_h += c;
    std::vector<std::pair<int, int>> cands;
    if (sum_h >= 64) {
        std::vector<std::pair<uint32_t, int>> ranked;
        ranked.reserve(total_experts - vram_experts);
        for (int l = 0; l < NUM_LAYERS; ++l) {
            for (int e = 0; e < NUM_EXPERTS; ++e) {
                if (!layers[l].in_vram[e]) {
                    uint32_t c = h_exp_hist[(size_t)l * NUM_EXPERTS + e];
                    if (c > 0) ranked.push_back({c, l * NUM_EXPERTS + e});
                }
            }
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
        cands.reserve(ranked.size());
        for (const auto& r : ranked) cands.push_back({r.second / NUM_EXPERTS, r.second % NUM_EXPERTS});
    }
    if (cands.size() < 256) {
        std::vector<uint8_t> seen(NUM_LAYERS * NUM_EXPERTS, 0);
        for (const auto& p : cands) seen[p.first * NUM_EXPERTS + p.second] = 1;
        for (const auto& le : expert_init_order) {
            if (!layers[le.first].in_vram[le.second] && !layers[le.first].is_nvme[le.second] && !seen[le.first * NUM_EXPERTS + le.second]) {
                cands.push_back(le);
                seen[le.first * NUM_EXPERTS + le.second] = 1;
                if (cands.size() >= 320) break;
            }
        }
    }
    size_t off = 0;
    std::array<bool, NUM_LAYERS> dirty{};
    for (int l = 0; l < NUM_LAYERS; ++l) {
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            layers[l].h_ptrs_gpu_only[e] = (layers[l].in_vram[e] || (use_lamq && gpu_cold_pct == 100 && !layers[l].is_nvme[e])) ? layers[l].h_ptrs[e] : nullptr;
        }
    }
    for (const auto& le : cands) {
        auto& lw = layers[le.first];
        if (lw.in_vram[le.second] || lw.is_nvme[le.second]) continue;
        size_t bsz = exp_blob_bytes(le.first, le.second);
        size_t bsz_a = use_lamq ? lamq_max_blob_bytes : align256(bsz);
        if (off + bsz_a > exp_stage_cap) break;
        const uint8_t* hsrc = h_exp_uva + (size_t)(lw.h_ptrs[le.second] - d_exp_uva_dev);
        uint8_t* dst = d_exp_stage + off;
        CUDA_CHECK(cudaMemcpyAsync(dst, hsrc, bsz, cudaMemcpyHostToDevice, exp_copy_stream));
        lw.h_ptrs_gpu_only[le.second] = dst;
        lw.h_cold_host_ptrs[le.second] = nullptr;
        stage_slot_of[le.first * NUM_EXPERTS + le.second] = (int)stage_cache_slots.size();
        stage_cache_slots.push_back({le.first, le.second, off});
        dirty[le.first] = true;
        off += bsz_a;
    }
    if (!stage_cache_slots.empty()) {
        CUDA_CHECK(cudaEventRecord(ev_stage_done, exp_copy_stream));
        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_stage_done, 0));
        for (int l = 0; l < NUM_LAYERS; ++l) {
            if (dirty[l] && layers[l].d_exp_ptrs_gpu_only) {
                CUDA_CHECK(cudaMemcpyAsync(layers[l].d_exp_ptrs_gpu_only, layers[l].h_ptrs_gpu_only.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
            }
        }
        stage_cache_active = true;
    }
}

// Wave 70A: Incremental delta update of idle-slab GDDR7 decode cache (only copies changed slots!)
inline void Qwen4IQEngine::update_stage_decode_cache_incremental() {
    if (!use_stage_decode_cache || d_exp_stage == nullptr || exp_stage_cap == 0) return;
    if (!use_cpu_cold_moe || vram_experts >= total_experts) return;
    if (!stage_cache_active || stage_cache_slots.empty()) {
        populate_stage_decode_cache();
        return;
    }
    const int cap_slots = (int)stage_cache_slots.size();
    std::vector<std::pair<uint32_t, int>> ranked;
    ranked.reserve(total_experts - vram_experts);
    for (int l = 0; l < NUM_LAYERS; ++l) {
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            if (!layers[l].in_vram[e]) {
                uint32_t sc = h_exp_short[(size_t)l * NUM_EXPERTS + e] * 2u + (h_exp_hist[(size_t)l * NUM_EXPERTS + e] >> 3);
                if (sc > 0) ranked.push_back({sc, l * NUM_EXPERTS + e});
            }
        }
    }
    if (ranked.empty()) return;
    int want_n = std::min(cap_slots, (int)ranked.size());
    std::partial_sort(ranked.begin(), ranked.begin() + want_n, ranked.end(),
                      [](const auto& a, const auto& b){ return a.first > b.first; });
    std::vector<uint8_t> in_top(NUM_LAYERS * NUM_EXPERTS, 0);
    for (int i = 0; i < want_n; ++i) in_top[ranked[i].second] = 1;

    std::vector<uint8_t> already_cached(NUM_LAYERS * NUM_EXPERTS, 0);
    std::vector<int> free_slots;
    std::array<bool, NUM_LAYERS> dirty{};
    for (int si = 0; si < cap_slots; ++si) {
        auto& sl = stage_cache_slots[si];
        int key = sl.layer * NUM_EXPERTS + sl.exp;
        if (sl.layer < 0 || layers[sl.layer].in_vram[sl.exp] || !in_top[key]) {
            if (sl.layer >= 0) stage_slot_of[key] = -1;
            if (sl.layer >= 0 && !layers[sl.layer].in_vram[sl.exp]) {
                auto& lw = layers[sl.layer];
                lw.h_cold_host_ptrs[sl.exp] = h_exp_uva + (size_t)(lw.h_ptrs[sl.exp] - d_exp_uva_dev);
                dirty[sl.layer] = true;
            }
            free_slots.push_back(si);
        } else {
            already_cached[key] = 1;
        }
    }
    if (free_slots.empty()) return;

    int fi = 0, copied = 0;
    for (int i = 0; i < want_n && fi < (int)free_slots.size(); ++i) {
        int key = ranked[i].second;
        if (already_cached[key]) continue;
        int l = key / NUM_EXPERTS, e = key % NUM_EXPERTS;
        auto& lw = layers[l];
        if (lw.in_vram[e] || lw.is_nvme[e]) continue;
        int si = free_slots[fi++];
        size_t off = stage_cache_slots[si].off;
        if (off + lw.blob_bytes > exp_stage_cap) continue;
        const uint8_t* hsrc = h_exp_uva + (size_t)(lw.h_ptrs[e] - d_exp_uva_dev);
        CUDA_CHECK(cudaMemcpyAsync(d_exp_stage + off, hsrc, lw.blob_bytes, cudaMemcpyHostToDevice, exp_copy_stream));
        stage_cache_slots[si] = {l, e, off};
        stage_slot_of[key] = si;
        lw.h_cold_host_ptrs[e] = nullptr;
        dirty[l] = true;
        copied++;
    }
    if (copied > 0) {
        CUDA_CHECK(cudaEventRecord(ev_stage_done, exp_copy_stream));
        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_stage_done, 0));
        for (int l = 0; l < NUM_LAYERS; ++l) {
            if (!dirty[l] || !layers[l].d_exp_ptrs_gpu_only) continue;
            auto& gpu_only = layers[l].h_ptrs_gpu_only;
            for (int e = 0; e < NUM_EXPERTS; ++e) {
                gpu_only[e] = layers[l].in_vram[e] ? layers[l].h_ptrs[e] : nullptr;
            }
            for (const auto& sl : stage_cache_slots) {
                if (sl.layer == l && !layers[l].in_vram[sl.exp]) {
                    gpu_only[sl.exp] = d_exp_stage + sl.off;
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(layers[l].d_exp_ptrs_gpu_only, gpu_only.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
        }
    }
}

