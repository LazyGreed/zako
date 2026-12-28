#pragma once
// State reset, slot binding, KV page pool, batched slot prefill/decode, and bounded prefix cache.

// Defined in engine_iq_matmul_graphs.cuh (included later in engine_iq.cu)
inline bool dflash2_draft_body_batch(
    Qwen4IQEngine& eng, int B_slots, int vt,
    const int* h_lanes, const int* h_ctx_lens, const int64_t* h_anchors,
    int64_t* d_out_blocks, bool tree_mode = false);
inline bool dflash2_commit_ctx_batch(
    Qwen4IQEngine& eng, int total_acc,
    const int* h_src_rows, const int* h_lanes, const int* h_pos);

// Slot-prefill opt-in is read directly so this header does not depend on the
// forward header that defines qsa_slot_prefill_enabled().
inline bool qsa_slot_prefill_opt_in() {
    const char* value = std::getenv("ZAKO_QSA_SLOT_PREFILL");
    return value != nullptr && std::atoi(value) != 0;
}

inline void Qwen4IQEngine::ensure_slot_gdn_bf16(int lane) {
    if (!use_gdn_state_bf16 || !d_gdn_state_bf16_ptrs || lane < 0 || lane >= MAX_BATCH_SLOTS) return;
    if (slot_gdn_fp32_dirty[lane]) {
        k_gdn_sync_fp32_to_bf16_slot<<<dim3(256, 30), 256, 0, stream>>>(d_gdn_commit_desc, d_gdn_state_bf16_ptrs, lane);
        slot_gdn_fp32_dirty[lane] = false;
    }
}

inline void Qwen4IQEngine::ensure_slot_gdn_fp32(int lane) {
    if (!use_gdn_state_bf16 || !d_gdn_state_bf16_ptrs || lane < 0 || lane >= MAX_BATCH_SLOTS) return;
    if (slot_gdn_bf16_dirty[lane]) {
        k_gdn_sync_bf16_to_fp32_slot<<<dim3(256, 30), 256, 0, stream>>>(d_gdn_commit_desc, d_gdn_state_bf16_ptrs, lane);
        slot_gdn_bf16_dirty[lane] = false;
    }
}

inline void Qwen4IQEngine::reset_state() {
    cur_pos = 0;
    df_ctx_len = 0;
    spec_guard.reset(0);
    CUDA_CHECK(replayssm_ring.reset_slot(cur_bound_lane, stream));
    int64_t eos2[2] = {PLE_EOS_ID, PLE_EOS_ID};
    CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, eos2, sizeof(eos2), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(d_ple_conv_state, 0, 9 * HC_DIM * sizeof(__nv_bfloat16), stream));
    for (int i = 0; i < 30; ++i) {
        CUDA_CHECK(cudaMemsetAsync(d_gdn_state[i], 0, 32 * 128 * 128 * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_gdn_conv_state[i], 0, 3 * GDN_QKV_DIM * sizeof(float), stream));
    }
    if (use_gdn_state_bf16 && d_gdn_state_bf16_ptrs && cur_bound_lane >= 0 && cur_bound_lane < MAX_BATCH_SLOTS) {
        k_gdn_zero_bf16_slot<<<dim3(256, 30), 256, 0, stream>>>(d_gdn_state_bf16_ptrs, cur_bound_lane);
        slot_gdn_bf16_dirty[cur_bound_lane] = false;
        slot_gdn_fp32_dirty[cur_bound_lane] = false;
    }
    for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
        CUDA_CHECK(cudaMemsetAsync(d_idx_tail[q], 0, 3 * 128 * sizeof(__nv_bfloat16), stream));
    }
    int z = 0;
    int64_t one = 1;
    CUDA_CHECK(cudaMemcpyAsync(d_pos, &z, sizeof(int), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &z, sizeof(int), cudaMemcpyHostToDevice, stream));
    if (has_dflash) {
        CUDA_CHECK(cudaMemcpyAsync(d_df_anchor, &one, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

inline void Qwen4IQEngine::bind_slot(int slot) {
    int lane = (slot >= 0 && slot < max_slots) ? slot : slot_scheduler.compute_lane(slot);
    if (lane < 0 || lane >= max_slots) lane = (slot >= 0) ? (slot % max_slots) : 0;
    d_ple_prev       = d_ple_prev_all + (size_t)lane * 2;
    d_ple_conv_state = d_ple_conv_state_all + (size_t)lane * 9 * HC_DIM;
    for (int i = 0; i < 30; ++i) {
        d_gdn_state[i]      = d_gdn_state_all[i] + (size_t)lane * (32ULL * 128ULL * 128ULL);
        d_gdn_conv_state[i] = d_gdn_conv_state_all[i] + (size_t)lane * (3ULL * GDN_QKV_DIM);
    }
    for (int l = 0; l < DF_NUM_LAYERS; ++l) {
        if (d_df_k_cache_all[l]) {
            d_df_k_cache[l] = d_df_k_cache_all[l] + (size_t)lane * (size_t)DF_SLIDING_WIN * 2 * 128;
            d_df_v_cache[l] = d_df_v_cache_all[l] + (size_t)lane * (size_t)DF_SLIDING_WIN * 2 * 128;
        }
    }
    cur_kv_base = lane * slot_max_seq;
    cur_bound_lane = lane;
}

inline int Qwen4IQEngine::effective_kv_mode(int q, bool is_k) const {
    return (keep_l0_k && q == 0 && is_k) ? 0 : kv_mode;
}

inline size_t Qwen4IQEngine::kv_token_bytes_for(int q, bool is_k) const {
    const int m = effective_kv_mode(q, is_k);
    if (m == 0) return 2ULL * 256ULL * sizeof(__nv_bfloat16);
    if (m == 1) return 2ULL * 256ULL * sizeof(int8_t);
    if (m == 4) return 2ULL * 132ULL;
    if (m == 5) return 2ULL * 100ULL;
    return 2ULL * 128ULL * sizeof(uint8_t);
}

inline size_t Qwen4IQEngine::kv_scale_elems_for(int q, bool is_k) const {
    const int m = effective_kv_mode(q, is_k);
    return (m >= 1 && m <= 3) ? (2ULL * 8ULL) : 0ULL;
}

inline size_t Qwen4IQEngine::kv_data_bytes_per_page_for(int q, bool is_k) const {
    return (size_t)KV_PAGE_TOKENS * kv_token_bytes_for(q, is_k);
}

inline size_t Qwen4IQEngine::kv_scale_bytes_per_page_for(int q, bool is_k) const {
    return (size_t)KV_PAGE_TOKENS * kv_scale_elems_for(q, is_k) * sizeof(half);
}

inline size_t Qwen4IQEngine::kv_data_bytes_per_page() const {
    return kv_data_bytes_per_page_for(/*q=*/1, /*is_k=*/false);
}

inline size_t Qwen4IQEngine::kv_scale_bytes_per_page() const {
    return kv_scale_bytes_per_page_for(/*q=*/1, /*is_k=*/false);
}

inline size_t Qwen4IQEngine::kv_bytes_per_page_all_layers() const {
    size_t total = 0;
    for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
        total += kv_data_bytes_per_page_for(q, true) + kv_data_bytes_per_page_for(q, false);
        total += kv_scale_bytes_per_page_for(q, true) + kv_scale_bytes_per_page_for(q, false);
    }
    return total;
}

inline void Qwen4IQEngine::sync_slot_kv_page_table(int slot) {
    if (!h_kv_page_table_mapped || slot < 0 || slot >= total_slots) return;
    const int32_t* row = kv_pool.slot_page_table_row(slot);
    if (!row) return;
    std::memcpy(h_kv_page_table_mapped + (size_t)slot * kv_num_pages,
                row, (size_t)kv_num_pages * sizeof(int32_t));
}

inline void Qwen4IQEngine::copy_kv_phys_page(int32_t dst_phys, int32_t src_phys) {
    if (dst_phys < 0 || src_phys < 0 || dst_phys >= kMaxPhysPages || src_phys >= kMaxPhysPages) return;
    for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
        const size_t k_db = kv_data_bytes_per_page_for(q, true);
        const size_t v_db = kv_data_bytes_per_page_for(q, false);
        const size_t k_sb = kv_scale_bytes_per_page_for(q, true);
        const size_t v_sb = kv_scale_bytes_per_page_for(q, false);
        CUDA_CHECK(cudaMemcpyAsync(h_k_page_ptrs[q][dst_phys], h_k_page_ptrs[q][src_phys], k_db, cudaMemcpyDefault, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_v_page_ptrs[q][dst_phys], h_v_page_ptrs[q][src_phys], v_db, cudaMemcpyDefault, stream));
        if (k_sb > 0) {
            CUDA_CHECK(cudaMemcpyAsync(h_ks_page_ptrs[q][dst_phys], h_ks_page_ptrs[q][src_phys], k_sb, cudaMemcpyDefault, stream));
        }
        if (v_sb > 0) {
            CUDA_CHECK(cudaMemcpyAsync(h_vs_page_ptrs[q][dst_phys], h_vs_page_ptrs[q][src_phys], v_sb, cudaMemcpyDefault, stream));
        }
    }
}

inline bool Qwen4IQEngine::prepare_slot_kv_write_page(int slot, int logical_pg) {
    if (!d_kv_page_table || slot < 0 || slot >= total_slots || logical_pg < 0 || logical_pg >= kv_num_pages) return true;
    const int32_t* row = kv_pool.slot_page_table_row(slot);
    if (!row) return false;
    const int32_t phys = row[logical_pg];
    if (phys < 0) return false;
    if (kv_pool.page_refcount(phys) <= 1U) return true;
    const int32_t writable = kv_pool.prepare_write_page(
        slot, logical_pg,
        [this](int32_t dst_phys, int32_t src_phys) { copy_kv_phys_page(dst_phys, src_phys); });
    if (writable < 0) return false;
    sync_slot_kv_page_table(slot);
    return true;
}

inline void Qwen4IQEngine::init_kv_page_pool() {
    const size_t pt_bytes = (size_t)total_slots * kv_num_pages * sizeof(int);
    if (!h_kv_page_table_mapped) {
        CUDA_CHECK(cudaHostAlloc(&h_kv_page_table_mapped, pt_bytes, cudaHostAllocMapped));
        CUDA_CHECK(cudaHostGetDevicePointer(&d_kv_page_table, h_kv_page_table_mapped, 0));
    }
    const int base_vram_pages = (kv_vram_pages_allocated > 0) ? kv_vram_pages_allocated : kv_num_pages;
    const int vram_pages = std::min(base_vram_pages, kMaxPhysPages);
    for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
        const size_t k_db = kv_data_bytes_per_page_for(q, true);
        const size_t v_db = kv_data_bytes_per_page_for(q, false);
        const size_t k_sb = kv_scale_bytes_per_page_for(q, true);
        const size_t v_sb = kv_scale_bytes_per_page_for(q, false);
        if (!h_k_page_ptrs[q]) {
            CUDA_CHECK(cudaHostAlloc(&h_k_page_ptrs[q], (size_t)kMaxPhysPages * sizeof(void*), cudaHostAllocMapped));
            CUDA_CHECK(cudaHostGetDevicePointer(&d_k_page_ptrs[q], h_k_page_ptrs[q], 0));
            std::memset(h_k_page_ptrs[q], 0, (size_t)kMaxPhysPages * sizeof(void*));
        }
        if (!h_v_page_ptrs[q]) {
            CUDA_CHECK(cudaHostAlloc(&h_v_page_ptrs[q], (size_t)kMaxPhysPages * sizeof(void*), cudaHostAllocMapped));
            CUDA_CHECK(cudaHostGetDevicePointer(&d_v_page_ptrs[q], h_v_page_ptrs[q], 0));
            std::memset(h_v_page_ptrs[q], 0, (size_t)kMaxPhysPages * sizeof(void*));
        }
        if (k_sb > 0 && !h_ks_page_ptrs[q]) {
            CUDA_CHECK(cudaHostAlloc(&h_ks_page_ptrs[q], (size_t)kMaxPhysPages * sizeof(half*), cudaHostAllocMapped));
            CUDA_CHECK(cudaHostGetDevicePointer(&d_ks_page_ptrs[q], h_ks_page_ptrs[q], 0));
            std::memset(h_ks_page_ptrs[q], 0, (size_t)kMaxPhysPages * sizeof(half*));
        }
        if (v_sb > 0 && !h_vs_page_ptrs[q]) {
            CUDA_CHECK(cudaHostAlloc(&h_vs_page_ptrs[q], (size_t)kMaxPhysPages * sizeof(half*), cudaHostAllocMapped));
            CUDA_CHECK(cudaHostGetDevicePointer(&d_vs_page_ptrs[q], h_vs_page_ptrs[q], 0));
            std::memset(h_vs_page_ptrs[q], 0, (size_t)kMaxPhysPages * sizeof(half*));
        }
        uint8_t* k_base = static_cast<uint8_t*>(d_k_cache[q]);
        uint8_t* v_base = static_cast<uint8_t*>(d_v_cache[q]);
        uint8_t* ks_base = (k_sb > 0) ? reinterpret_cast<uint8_t*>(d_k_scales[q]) : nullptr;
        uint8_t* vs_base = (v_sb > 0) ? reinterpret_cast<uint8_t*>(d_v_scales[q]) : nullptr;
        for (int p = 0; p < vram_pages; ++p) {
            h_k_page_ptrs[q][p] = k_base + (size_t)p * k_db;
            h_v_page_ptrs[q][p] = v_base + (size_t)p * v_db;
            if (k_sb > 0) h_ks_page_ptrs[q][p] = reinterpret_cast<half*>(ks_base + (size_t)p * k_sb);
            if (v_sb > 0) h_vs_page_ptrs[q][p] = reinterpret_cast<half*>(vs_base + (size_t)p * v_sb);
        }
    }

    const bool dyn_kv = zako_kv::is_dynamic_kv_enabled();
    kv_dynamic_uses_async_pool = false;
    if (dyn_kv && !kv_in_uva) {
        int mem_pool_supported = 0;
        if (cudaDeviceGetAttribute(&mem_pool_supported, cudaDevAttrMemoryPoolsSupported, 0) == cudaSuccess &&
            mem_pool_supported) {
            cudaMemPool_t pool = nullptr;
            if (cudaDeviceGetDefaultMemPool(&pool, 0) == cudaSuccess && pool != nullptr) {
                uint64_t zero_thresh = 0;
                cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &zero_thresh);
                kv_dynamic_uses_async_pool = true;
            }
        }
    }

    auto on_alloc_host_slab = [this, dyn_kv](int32_t first_phys, int32_t num_pages) -> bool {
        if (first_phys < 0 || num_pages <= 0 || first_phys + num_pages > kMaxPhysPages) {
            return false;
        }
        size_t slab_data_bytes = 0, slab_scale_bytes = 0;
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            slab_data_bytes  += (size_t)num_pages * (kv_data_bytes_per_page_for(q, true) + kv_data_bytes_per_page_for(q, false));
            slab_scale_bytes += (size_t)num_pages * (kv_scale_bytes_per_page_for(q, true) + kv_scale_bytes_per_page_for(q, false));
        }

        void* d_data = nullptr;
        void* d_scales = nullptr;
        bool alloc_async_vram = false;

        if (dyn_kv && kv_dynamic_uses_async_pool) {
            if (cudaMallocAsync(&d_data, slab_data_bytes, stream) == cudaSuccess) {
                bool scales_ok = true;
                if (slab_scale_bytes > 0) {
                    if (cudaMallocAsync(&d_scales, slab_scale_bytes, stream) != cudaSuccess) {
                        cudaFreeAsync(d_data, stream);
                        d_data = nullptr;
                        scales_ok = false;
                    }
                }
                if (scales_ok) {
                    alloc_async_vram = true;
                    kv_dynamic_slabs_owned[first_phys] = DynamicKvSlab{d_data, d_scales, true};
                }
            }
            if (!alloc_async_vram) {
                cudaGetLastError(); // clear async VRAM OOM before host pinned fallback
            }
        }

        if (!alloc_async_vram) {
            void* h_data = nullptr;
            if (cudaHostAlloc(&h_data, slab_data_bytes, cudaHostAllocMapped) != cudaSuccess) {
                return false;
            }
            if (cudaHostGetDevicePointer(&d_data, h_data, 0) != cudaSuccess) {
                cudaFreeHost(h_data);
                return false;
            }

            void* h_scales = nullptr;
            if (slab_scale_bytes > 0) {
                if (cudaHostAlloc(&h_scales, slab_scale_bytes, cudaHostAllocMapped) != cudaSuccess) {
                    cudaFreeHost(h_data);
                    return false;
                }
                if (cudaHostGetDevicePointer(&d_scales, h_scales, 0) != cudaSuccess) {
                    cudaFreeHost(h_scales);
                    cudaFreeHost(h_data);
                    return false;
                }
            }

            if (dyn_kv) {
                kv_dynamic_slabs_owned[first_phys] = DynamicKvSlab{h_data, h_scales, false};
            } else {
                kv_host_slabs_owned.push_back(h_data);
                if (h_scales) kv_host_slabs_owned.push_back(h_scales);
            }
        }

        uint8_t* d_data_u8 = static_cast<uint8_t*>(d_data);
        uint8_t* d_scales_u8 = static_cast<uint8_t*>(d_scales);
        size_t data_off = 0, scale_off = 0;
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            const size_t k_db = kv_data_bytes_per_page_for(q, true);
            const size_t v_db = kv_data_bytes_per_page_for(q, false);
            const size_t k_sb = kv_scale_bytes_per_page_for(q, true);
            const size_t v_sb = kv_scale_bytes_per_page_for(q, false);
            uint8_t* dk_base = d_data_u8 + data_off; data_off += (size_t)num_pages * k_db;
            uint8_t* dv_base = d_data_u8 + data_off; data_off += (size_t)num_pages * v_db;
            uint8_t* dks_base = (d_scales_u8 && k_sb > 0) ? (d_scales_u8 + scale_off) : nullptr;
            scale_off += (size_t)num_pages * k_sb;
            uint8_t* dvs_base = (d_scales_u8 && v_sb > 0) ? (d_scales_u8 + scale_off) : nullptr;
            scale_off += (size_t)num_pages * v_sb;
            for (int32_t i = 0; i < num_pages; ++i) {
                const int32_t p = first_phys + i;
                h_k_page_ptrs[q][p] = dk_base + (size_t)i * k_db;
                h_v_page_ptrs[q][p] = dv_base + (size_t)i * v_db;
                if (k_sb > 0) h_ks_page_ptrs[q][p] = reinterpret_cast<half*>(dks_base + (size_t)i * k_sb);
                if (v_sb > 0) h_vs_page_ptrs[q][p] = reinterpret_cast<half*>(dvs_base + (size_t)i * v_sb);
            }
        }
        return true;
    };

    kv_pool.mem_guard().refresh_from_env();
    kv_pool.init(
        KV_PAGE_TOKENS,
        total_slots,
        kv_num_pages,
        vram_pages,
        16,
        kv_bytes_per_page_all_layers(),
        std::move(on_alloc_host_slab));
    if (dyn_kv) {
        kv_pool.set_free_host_slab_callback([this](int32_t first_phys, int32_t num_pages) {
            auto it = kv_dynamic_slabs_owned.find(first_phys);
            if (it == kv_dynamic_slabs_owned.end()) return;
            if (uva_pf_stream) {
                cudaStreamSynchronize(uva_pf_stream);
            }
            if (stream) {
                cudaStreamSynchronize(stream);
            } else {
                cudaDeviceSynchronize();
            }
            for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
                const size_t k_sb = kv_scale_bytes_per_page_for(q, true);
                const size_t v_sb = kv_scale_bytes_per_page_for(q, false);
                for (int32_t i = 0; i < num_pages; ++i) {
                    const int32_t p = first_phys + i;
                    if (p >= 0 && p < kMaxPhysPages) {
                        h_k_page_ptrs[q][p] = nullptr;
                        h_v_page_ptrs[q][p] = nullptr;
                        if (k_sb > 0) h_ks_page_ptrs[q][p] = nullptr;
                        if (v_sb > 0) h_vs_page_ptrs[q][p] = nullptr;
                    }
                }
            }
            const bool was_async = it->second.is_async_vram;
            if (was_async) {
                if (it->second.data_ptr) cudaFreeAsync(it->second.data_ptr, stream);
                if (it->second.scales_ptr) cudaFreeAsync(it->second.scales_ptr, stream);
            } else {
                if (it->second.data_ptr) cudaFreeHost(it->second.data_ptr);
                if (it->second.scales_ptr) cudaFreeHost(it->second.scales_ptr);
            }
            kv_dynamic_slabs_owned.erase(it);
            if (was_async) {
                if (stream) cudaStreamSynchronize(stream);
                cudaMemPool_t pool = nullptr;
                if (cudaDeviceGetDefaultMemPool(&pool, 0) == cudaSuccess && pool != nullptr) {
                    cudaMemPoolTrimTo(pool, 0);
                }
            }
        });
    }
    radix_kv.reset(&kv_pool);
    kv_pool.set_evict_callback([this](int32_t min_pages) {
        return radix_kv.evict_lru_leaves(kv_pool, min_pages);
    });
    slot_kv_reserved_pages.assign((size_t)total_slots, 0);
    std::memcpy(h_kv_page_table_mapped, kv_pool.page_table_data(), pt_bytes);

    const size_t host_cap_mib = kv_pool.mem_guard().cap_bytes() / zako_kv::MemAvailableGuard::kMiB;
    printf("[zako-kv] paged_kv=1 dynamic_kv=%d slot_max_seq=%d vram_pages=%d host_kv_cap_mib=%zu parked_slots=%d\n",
           dyn_kv ? 1 : 0, slot_max_seq, kv_pool.vram_pages(), host_cap_mib, max_parked_slots);
}

inline int Qwen4IQEngine::kv_expandable_pages() const {
    if (!d_kv_page_table) return 0;
    const int avail_cap = std::max(0, kMaxPhysPages - (int)kv_pool.total_pages());
    return std::min(avail_cap, (int)kv_pool.max_expandable_pages());
}

inline int Qwen4IQEngine::kv_total_capacity_pages() const {
    if (!d_kv_page_table) return kv_num_pages;
    return (int)kv_pool.total_pages() + kv_expandable_pages();
}

inline int Qwen4IQEngine::kv_total_free_and_expandable_pages() const {
    if (!d_kv_page_table) return 0;
    return (int)kv_pool.total_free_count() + kv_expandable_pages();
}

inline int Qwen4IQEngine::kv_free_tokens() const {
    return kv_total_free_and_expandable_pages() * KV_PAGE_TOKENS;
}

inline int Qwen4IQEngine::kv_pages_needed_for(int tokens) const {
    return (tokens <= 0) ? 0 : ((tokens + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS);
}

inline int Qwen4IQEngine::kv_total_reserved_pages() const {
    int tot = 0;
    for (int s = 0; s < (int)slot_kv_reserved_pages.size(); ++s) tot += slot_kv_reserved_pages[s];
    return tot;
}

inline int Qwen4IQEngine::kv_unreserved_pages() const {
    return std::max(0, kv_total_capacity_pages() - kv_total_reserved_pages());
}

inline bool Qwen4IQEngine::ensure_slot_kv_pages(int slot, int needed_tokens) {
    if (!d_kv_page_table || slot < 0 || slot >= total_slots) return true;
    if (!kv_pool.ensure_slot_pages(slot, needed_tokens)) return false;
    sync_slot_kv_page_table(slot);
    return true;
}

inline void Qwen4IQEngine::release_slot_kv_pages(int slot) {
    if (!d_kv_page_table || slot < 0 || slot >= total_slots) return;
    if (slot < (int)slot_kv_reserved_pages.size()) slot_kv_reserved_pages[slot] = 0;
    kv_pool.release_slot(slot);
    sync_slot_kv_page_table(slot);
    if (zako_kv::is_dynamic_kv_enabled()) {
        kv_pool.shrink_idle_slabs(
            zako_kv::PagedKvPool::steady_now_ns(),
            zako_kv::dynamic_kv_shrink_idle_sec() * 1000000000LL,
            zako_kv::dynamic_kv_min_warm_slabs());
    }
}

inline void Qwen4IQEngine::reset_slot(int slot) {
    release_slot_kv_pages(slot);
    bind_slot(slot);
    CUDA_CHECK(replayssm_ring.reset_slot(cur_bound_lane, stream));
    int lane = (slot >= 0 && slot < max_slots) ? slot : slot_scheduler.compute_lane(slot);
    if (lane >= 0 && lane < MAX_BATCH_SLOTS) { slot_df_ctx_len[lane] = 0; slot_df_valid[lane] = false; }
    if (has_dflash) {
        const size_t df_slot_bytes = (size_t)DF_SLIDING_WIN * 2 * 128 * sizeof(__nv_bfloat16);
        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            if (d_df_k_cache[l]) CUDA_CHECK(cudaMemsetAsync(d_df_k_cache[l], 0, df_slot_bytes, stream));
            if (d_df_v_cache[l]) CUDA_CHECK(cudaMemsetAsync(d_df_v_cache[l], 0, df_slot_bytes, stream));
        }
    }
    int64_t eos2[2] = {PLE_EOS_ID, PLE_EOS_ID};
    CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, eos2, sizeof(eos2), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(d_ple_conv_state, 0, 9 * HC_DIM * sizeof(__nv_bfloat16), stream));
    for (int i = 0; i < 30; ++i) {
        CUDA_CHECK(cudaMemsetAsync(d_gdn_state[i], 0, 32ULL * 128ULL * 128ULL * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_gdn_conv_state[i], 0, 3ULL * GDN_QKV_DIM * sizeof(float), stream));
    }
    if (use_gdn_state_bf16 && d_gdn_state_bf16_ptrs && cur_bound_lane >= 0 && cur_bound_lane < MAX_BATCH_SLOTS) {
        k_gdn_zero_bf16_slot<<<dim3(256, 30), 256, 0, stream>>>(d_gdn_state_bf16_ptrs, cur_bound_lane);
        slot_gdn_bf16_dirty[cur_bound_lane] = false;
        slot_gdn_fp32_dirty[cur_bound_lane] = false;
    }
    for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
        QsaSlotView v;
        __nv_bfloat16* tail_ptr = idx_slot_view(q, slot, &v) ? v.tail : ((slot == 0) ? d_idx_tail[q] : nullptr);
        if (tail_ptr) {
            CUDA_CHECK(cudaMemsetAsync(tail_ptr, 0, 3 * 128 * sizeof(__nv_bfloat16), stream));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

inline void Qwen4IQEngine::register_slot_prefix_pages(int slot, const std::vector<int64_t>& prompt_ids) {
    const int n = (int)prompt_ids.size();
    if (d_kv_page_table == nullptr || n < KV_PAGE_TOKENS) return;
    const int full_pages = n / KV_PAGE_TOKENS;
    uint64_t prev_hash = 0ULL;
    int32_t page_toks[KV_PAGE_TOKENS];
    bool pt_dirty = false;
    for (int pg = 0; pg < full_pages; ++pg) {
        const int base = pg * KV_PAGE_TOKENS;
        for (int j = 0; j < KV_PAGE_TOKENS; ++j) {
            page_toks[j] = static_cast<int32_t>(prompt_ids[base + j]);
        }
        const uint64_t h = zako_kv::hash_prefix_page(prev_hash, page_toks, KV_PAGE_TOKENS);
        if (kv_pool.attach_prefix_page(slot, pg, h)) {
            pt_dirty = true;
        } else {
            kv_pool.register_prefix_page(slot, pg, h);
        }
        prev_hash = h;
    }
    if (pt_dirty) sync_slot_kv_page_table(slot);
}

static size_t radix_dflash_cap_bytes() {
    size_t mib = 256ULL;
    if (const char* env = std::getenv("ZAKO_RADIX_DFLASH_CAP_MIB")) {
        long v = std::atol(env);
        if (v >= 0) mib = static_cast<size_t>(v);
    }
    return mib * 1024ULL * 1024ULL;
}

inline void Qwen4IQEngine::ensure_ckpt_copy_resources() {
    if (!ckpt_copy_stream) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&ckpt_copy_stream, cudaStreamNonBlocking));
    }
    if (!ckpt_ready_ev) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ckpt_ready_ev, cudaEventDisableTiming));
    }
    if (!ckpt_copied_ev) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ckpt_copied_ev, cudaEventDisableTiming));
    }
    if (!h_ckpt_gdn_stage) {
        constexpr size_t gdn_total_bytes = 30ULL * 32ULL * 128ULL * 128ULL * sizeof(float);
        if (cudaMallocHost(&h_ckpt_gdn_stage, gdn_total_bytes) != cudaSuccess) {
            cudaGetLastError();
            h_ckpt_gdn_stage = nullptr;
        }
    }
}

inline std::shared_ptr<zako_kv::RadixGdnCheckpoint> Qwen4IQEngine::capture_slot_gdn_checkpoint(
    int slot, int pos, bool has_next_tok, int64_t next_tok, bool save_dflash
) {
    ensure_ckpt_copy_resources();
    const int saved_kv_base = cur_kv_base;
    const int saved_paged_slot = cur_paged_slot;
    bind_slot(slot);

    auto ckpt = std::make_shared<zako_kv::RadixGdnCheckpoint>();
    ckpt->pos = pos;
    ckpt->has_next_tok = has_next_tok;
    ckpt->next_tok = next_tok;

    cudaStream_t cpy_s = (ckpt_copy_stream != nullptr) ? ckpt_copy_stream : stream;
    if (ckpt_copy_stream != nullptr && ckpt_ready_ev != nullptr) {
        CUDA_CHECK(cudaStreamWaitEvent(cpy_s, ckpt_ready_ev, 0));
    }

    CUDA_CHECK(cudaMemcpyAsync(ckpt->ple_prev, d_ple_prev, 2 * sizeof(int64_t), cudaMemcpyDeviceToHost, cpy_s));
    ckpt->ple_conv.resize(9ULL * HC_DIM);
    CUDA_CHECK(cudaMemcpyAsync(ckpt->ple_conv.data(), d_ple_conv_state, ckpt->ple_conv.size() * 2, cudaMemcpyDeviceToHost, cpy_s));

    constexpr size_t gdn_rows_l = 32ULL * 128ULL;
    constexpr size_t gdn_l = gdn_rows_l * 128ULL;
    constexpr size_t conv_l = 3ULL * GDN_QKV_DIM;
    ckpt->gdn_state_q8.resize(30ULL * gdn_l);
    ckpt->gdn_state_sc.resize(30ULL * gdn_rows_l);
    ckpt->gdn_conv.resize(30ULL * conv_l);

    std::vector<float> fallback_gdn_stage;
    float* gdn_stage = h_ckpt_gdn_stage;
    if (!gdn_stage) {
        fallback_gdn_stage.resize(30ULL * gdn_l);
        gdn_stage = fallback_gdn_stage.data();
    }
    for (int i = 0; i < 30; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(ckpt->gdn_conv.data() + i * conv_l, d_gdn_conv_state[i], conv_l * sizeof(float), cudaMemcpyDeviceToHost, cpy_s));
        CUDA_CHECK(cudaMemcpyAsync(gdn_stage + i * gdn_l, d_gdn_state[i], gdn_l * sizeof(float), cudaMemcpyDeviceToHost, cpy_s));
    }

    const size_t df_s = (size_t)std::min(pos, DF_SLIDING_WIN);
    const size_t df_e = df_s * 2ULL * 128ULL;
    const size_t df_bytes = (size_t)DF_NUM_LAYERS * 2ULL * df_e * sizeof(uint16_t);
    const size_t df_cap = radix_dflash_cap_bytes();
    if (save_dflash && has_dflash && df_e > 0 &&
        (radix_kv.dflash_ckpt_bytes() + df_bytes) <= df_cap) {
        ckpt->df_k.resize((size_t)DF_NUM_LAYERS * df_e);
        ckpt->df_v.resize((size_t)DF_NUM_LAYERS * df_e);
        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            CUDA_CHECK(cudaMemcpyAsync(ckpt->df_k.data() + l * df_e, d_df_k_cache[l], df_e * sizeof(uint16_t), cudaMemcpyDeviceToHost, cpy_s));
            CUDA_CHECK(cudaMemcpyAsync(ckpt->df_v.data() + l * df_e, d_df_v_cache[l], df_e * sizeof(uint16_t), cudaMemcpyDeviceToHost, cpy_s));
        }
        ckpt->has_dflash_saved = true;
        ckpt->df_ctx_len_saved = pos;
        ckpt->df_bytes = df_bytes;
    }

    if (ckpt_copied_ev != nullptr) {
        CUDA_CHECK(cudaEventRecord(ckpt_copied_ev, cpy_s));
    }
    CUDA_CHECK(cudaStreamSynchronize(cpy_s));
    for (int i = 0; i < 30; ++i) {
        quantize_gdn_f32_to_q8(
            gdn_stage + i * gdn_l,
            ckpt->gdn_state_q8.data() + i * gdn_l,
            ckpt->gdn_state_sc.data() + i * gdn_rows_l,
            gdn_rows_l
        );
    }
    ckpt->bytes = ckpt->ple_conv.size() * 2
                + ckpt->gdn_state_q8.size()
                + ckpt->gdn_state_sc.size() * sizeof(float)
                + ckpt->gdn_conv.size() * sizeof(float)
                + ckpt->df_bytes;

    cur_kv_base = saved_kv_base;
    cur_paged_slot = saved_paged_slot;
    return ckpt;
}

inline std::string Qwen4IQEngine::drain_radix_telemetry_line() {
    if (!radix_telemetry_enabled || !radix_kv.has_pending_deltas()) return {};
    bool cleared = false;
    std::vector<std::pair<bool, uint64_t>> events;
    if (!radix_kv.drain_deltas(events, cleared)) return {};
    if (!cleared && events.empty()) return {};
    std::string line;
    line.reserve(16 + (cleared ? 6 : 0) + events.size() * 19);
    line += "KV_DELTA";
    if (cleared) line += " CLEAR";
    char buf[24];
    for (const auto& ev : events) {
        int n = std::snprintf(buf, sizeof(buf), " %c%016llx", ev.first ? '+' : '-', (unsigned long long)ev.second);
        if (n > 0) line.append(buf, static_cast<size_t>(n));
    }
    line.push_back('\n');
    return line;
}

template <typename EmitFn>
inline void Qwen4IQEngine::flush_radix_telemetry_stdout(EmitFn&& emit) {
    std::string line = drain_radix_telemetry_line();
    if (!line.empty()) emit(std::move(line));
}

inline void Qwen4IQEngine::insert_slot_radix_prefix(
    int slot, const std::vector<int64_t>& prompt_ids, int pos_aligned,
    bool save_gdn_ckpt, bool has_next_tok, int64_t next_tok, bool save_dflash
) {
    if (d_kv_page_table == nullptr || pos_aligned < KV_PAGE_TOKENS) return;
    const int full_pages = pos_aligned / KV_PAGE_TOKENS;
    const int aligned_toks = full_pages * KV_PAGE_TOKENS;
    if (aligned_toks > (int)prompt_ids.size()) return;
    const auto& spages = kv_pool.slot_pages(slot);
    if ((int)spages.size() < full_pages) return;

    std::vector<int64_t> prefix_ids(prompt_ids.begin(), prompt_ids.begin() + aligned_toks);
    std::vector<int32_t> pages(spages.begin(), spages.begin() + full_pages);
    std::shared_ptr<zako_kv::RadixGdnCheckpoint> ckpt;
    if (save_gdn_ckpt) {
        ckpt = capture_slot_gdn_checkpoint(slot, aligned_toks, has_next_tok, next_tok, save_dflash);
    }
    radix_kv.insert_prefix(kv_pool, prefix_ids, pages, std::move(ckpt));
    size_t max_gdn_bytes = 4096ULL * 1024ULL * 1024ULL;
    if (const char* env = std::getenv("ZAKO_RADIX_GDN_MB")) {
        long mb = std::atol(env);
        if (mb > 0) max_gdn_bytes = (size_t)mb * 1024ULL * 1024ULL;
    }
    radix_kv.trim_gdn_checkpoints(max_gdn_bytes);
}

inline bool Qwen4IQEngine::restore_slot_radix_prefix(
    int slot, const std::vector<int64_t>& prompt_ids,
    int& out_matched_tokens, bool* out_has_next, int64_t* out_next_tok, bool* out_has_dflash
) {
    out_matched_tokens = 0;
    if (out_has_next) *out_has_next = false;
    if (out_next_tok) *out_next_tok = 0;
    if (out_has_dflash) *out_has_dflash = false;
    const int n_prompt = (int)prompt_ids.size();
    if (d_kv_page_table == nullptr || n_prompt <= KV_PAGE_TOKENS) return false;

    // Leave at least 1 tail token so prefill_slot_chunk always runs and populates DFlash2.
    std::vector<int64_t> match_ids;
    const std::vector<int64_t>* match_ptr = &prompt_ids;
    if ((n_prompt % KV_PAGE_TOKENS) == 0) {
        match_ids.assign(prompt_ids.begin(), prompt_ids.end() - 1);
        match_ptr = &match_ids;
    }
    auto m = radix_kv.match_prefix(*match_ptr);
    if (m.ckpt_pages <= 0 || !m.gdn_ckpt) return false;

    reset_slot(slot);
    for (int pg = 0; pg < m.ckpt_pages; ++pg) {
        if (!kv_pool.attach_phys_page(slot, pg, m.phys_pages[(size_t)pg])) {
            reset_slot(slot);
            return false;
        }
    }
    sync_slot_kv_page_table(slot);

    const int saved_kv_base = cur_kv_base;
    const int saved_paged_slot = cur_paged_slot;
    bind_slot(slot);
    const auto& ckpt = *m.gdn_ckpt;
    CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, ckpt.ple_prev, 2 * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_state, ckpt.ple_conv.data(), ckpt.ple_conv.size() * 2, cudaMemcpyHostToDevice, stream));

    constexpr size_t gdn_rows_l = 32ULL * 128ULL;
    constexpr size_t gdn_l = gdn_rows_l * 128ULL;
    constexpr size_t conv_l = 3ULL * GDN_QKV_DIM;
    std::vector<float> gdn_layer_tmp(gdn_l);
    for (int i = 0; i < 30; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(d_gdn_conv_state[i], ckpt.gdn_conv.data() + i * conv_l, conv_l * sizeof(float), cudaMemcpyHostToDevice, stream));
        dequantize_gdn_q8_to_f32(
            ckpt.gdn_state_q8.data() + i * gdn_l,
            ckpt.gdn_state_sc.data() + i * gdn_rows_l,
            gdn_layer_tmp.data(),
            gdn_rows_l
        );
        CUDA_CHECK(cudaMemcpyAsync(d_gdn_state[i], gdn_layer_tmp.data(), gdn_l * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    if (use_gdn_state_bf16 && d_gdn_state_bf16_ptrs && cur_bound_lane >= 0 && cur_bound_lane < MAX_BATCH_SLOTS) {
        k_gdn_sync_fp32_to_bf16_slot<<<dim3(256, 30), 256, 0, stream>>>(d_gdn_commit_desc, d_gdn_state_bf16_ptrs, cur_bound_lane);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        slot_gdn_bf16_dirty[cur_bound_lane] = false;
        slot_gdn_fp32_dirty[cur_bound_lane] = false;
    }
    bool restored_df = false;
    if (has_dflash && ckpt.has_dflash_saved && ckpt.df_ctx_len_saved == m.ckpt_tokens) {
        const size_t df_s = (size_t)std::min(ckpt.df_ctx_len_saved, DF_SLIDING_WIN);
        const size_t df_e = df_s * 2ULL * 128ULL;
        if (df_e > 0 && ckpt.df_k.size() >= (size_t)DF_NUM_LAYERS * df_e &&
            ckpt.df_v.size() >= (size_t)DF_NUM_LAYERS * df_e) {
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                CUDA_CHECK(cudaMemcpyAsync(d_df_k_cache[l], ckpt.df_k.data() + l * df_e, df_e * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_df_v_cache[l], ckpt.df_v.data() + l * df_e, df_e * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            }
            df_ctx_len = ckpt.df_ctx_len_saved;
            if (d_df_ctx_len) {
                CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &df_ctx_len, sizeof(int), cudaMemcpyHostToDevice, stream));
            }
            int lane = (slot >= 0 && slot < max_slots) ? slot : slot_scheduler.compute_lane(slot);
            if (lane >= 0 && lane < MAX_BATCH_SLOTS) {
                slot_df_valid[lane] = true;
                slot_df_ctx_len[lane] = df_ctx_len;
            }
            restored_df = true;
        }
    }
    if (out_has_dflash) *out_has_dflash = restored_df;
    cur_kv_base = saved_kv_base;
    cur_paged_slot = saved_paged_slot;

    out_matched_tokens = m.ckpt_tokens;
    if (out_has_next) *out_has_next = ckpt.has_next_tok;
    if (out_next_tok) *out_next_tok = ckpt.next_tok;
    return true;
}

// Run ONE prefill chunk [off, off + B) for a specific slot, saving interval/end checkpoints when enabled.
inline bool Qwen4IQEngine::prefill_slot_chunk(
    int slot,
    const std::vector<int64_t>& prompt_ids,
    int off,
    int B,
    bool is_last,
    bool populate_dflash,
    int64_t* out_first_tok,
    int matched_idx,
    const std::vector<int64_t>* cache_key_ids
) {
    const bool has_custom_keys = (cache_key_ids != nullptr && cache_key_ids->size() == prompt_ids.size());
    const std::vector<int64_t>& key_ids = has_custom_keys ? *cache_key_ids : prompt_ids;
    const int n = (int)prompt_ids.size();
    if (B <= 0 || off < 0 || off + B > n) return false;
    if (d_kv_page_table != nullptr) {
        if (!ensure_slot_kv_pages(slot, off + B + (is_last ? 1 : 0))) {
            return false;
        }
        int pg0 = off / KV_PAGE_TOKENS;
        int pg1 = (off + B - 1) / KV_PAGE_TOKENS;
        for (int pg = pg0; pg <= pg1; ++pg) {
            if (!prepare_slot_kv_write_page(slot, pg)) {
                cudaStreamSynchronize(stream);
                return false;
            }
        }
        cur_paged_slot = slot;
    }
    bind_slot(slot);
    const int df_win_start = std::max(0, n - DF_SLIDING_WIN);
    const int ckpt_iv = gdn_checkpoint_interval();
    int done = 0;
    while (done < B) {
        int sub_off = off + done;
        int sub_B = std::min(pf_chunk, B - done);
        if (ckpt_iv > 0) {
            int next_ckpt = ((sub_off / ckpt_iv) + 1) * ckpt_iv;
            if (sub_off + sub_B > next_ckpt && next_ckpt < n) {
                sub_B = next_ckpt - sub_off;
            }
        }
        const int last_pg_pos = (n / KV_PAGE_TOKENS) * KV_PAGE_TOKENS;
        if (d_kv_page_table != nullptr && use_prefix_cache && last_pg_pos >= KV_PAGE_TOKENS &&
            last_pg_pos < n && sub_off < last_pg_pos && sub_off + sub_B > last_pg_pos) {
            sub_B = last_pg_pos - sub_off;
        }
        bool sub_last = is_last && (done + sub_B == B);
        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, prompt_ids.data() + sub_off, (size_t)sub_B * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        cur_vis_map = d_active_vis_map ? (d_active_vis_map + sub_off) : nullptr;
        cur_mrope_pos = d_active_mrope_pos ? (d_active_mrope_pos + sub_off) : nullptr;
        forward_target_body(sub_B, false, qsa_prefill_sparse(n), nullptr, sub_off, sub_last, false);
        cur_vis_map = nullptr;
        cur_mrope_pos = nullptr;
        if (populate_dflash && has_dflash && sub_off + sub_B > df_win_start) {
            int skip = std::max(0, df_win_start - sub_off);
            if (skip == 0) {
                dflash2_commit_ctx(sub_B, nullptr, sub_off);
            } else {
                dflash2_commit_ctx(sub_B - skip, nullptr, sub_off + skip, skip);
            }
            df_ctx_len = sub_off + sub_B;
            int lane = (slot >= 0 && slot < max_slots) ? slot : slot_scheduler.compute_lane(slot);
            if (lane >= 0 && lane < MAX_BATCH_SLOTS) slot_df_ctx_len[lane] = sub_off + sub_B;
        }
        done += sub_B;
        const int new_pos = off + done;
        const bool hit_iv_ckpt = (ckpt_iv > 0 && (new_pos % ckpt_iv) == 0);
        const bool hit_tail_pg_ckpt = (d_kv_page_table != nullptr && last_pg_pos >= KV_PAGE_TOKENS && new_pos == last_pg_pos);
        if ((d_active_vis_emb == nullptr || has_custom_keys) && use_prefix_cache && !sub_last && new_pos < n && (hit_iv_ckpt || hit_tail_pg_ckpt)) {
            if (d_kv_page_table != nullptr) {
                ensure_ckpt_copy_resources();
                CUDA_CHECK(cudaEventRecord(ckpt_ready_ev, stream));
                insert_slot_radix_prefix(slot, key_ids, new_pos, /*save_gdn_ckpt=*/true, /*has_next_tok=*/false, 0, populate_dflash && has_dflash && (new_pos > df_win_start));
                CUDA_CHECK(cudaStreamWaitEvent(stream, ckpt_copied_ev, 0));
            } else if (hit_iv_ckpt) {
                std::vector<int64_t> prefix_slice(key_ids.begin(), key_ids.begin() + new_pos);
                save_prefix_cache_slot(PrefixLayout::BatchSlot, slot, prefix_slice, 0, false, populate_dflash && has_dflash && df_win_start == 0, -1);
            }
            bind_slot(slot);
            if (d_kv_page_table != nullptr) cur_paged_slot = slot;
        }
    }
    if (is_last) {
        if (populate_dflash && has_dflash) {
            df_ctx_len = n;
            int lane = (slot >= 0 && slot < max_slots) ? slot : slot_scheduler.compute_lane(slot);
            if (lane >= 0 && lane < MAX_BATCH_SLOTS) { slot_df_ctx_len[lane] = n; slot_df_valid[lane] = true; }
        }
        if (use_gdn_state_bf16 && d_gdn_state_bf16_ptrs && cur_bound_lane >= 0 && cur_bound_lane < MAX_BATCH_SLOTS) {
            k_gdn_sync_fp32_to_bf16_slot<<<dim3(256, 30), 256, 0, stream>>>(d_gdn_commit_desc, d_gdn_state_bf16_ptrs, cur_bound_lane);
            slot_gdn_bf16_dirty[cur_bound_lane] = false;
            slot_gdn_fp32_dirty[cur_bound_lane] = false;
        }
        int64_t first_tok = 0;
        CUDA_CHECK(cudaMemcpyAsync(&first_tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (out_first_tok) *out_first_tok = first_tok;
        if ((d_active_vis_emb == nullptr || has_custom_keys) && use_prefix_cache && n >= 64) {
            if (d_kv_page_table != nullptr) {
                if (n >= KV_PAGE_TOKENS && (n % KV_PAGE_TOKENS) == 0) {
                    ensure_ckpt_copy_resources();
                    CUDA_CHECK(cudaEventRecord(ckpt_ready_ev, stream));
                    insert_slot_radix_prefix(slot, key_ids, n, /*save_gdn_ckpt=*/true, /*has_next_tok=*/true, first_tok, populate_dflash && has_dflash);
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ckpt_copied_ev, 0));
                }
            } else {
                save_prefix_cache_slot(PrefixLayout::BatchSlot, slot, key_ids, first_tok, true, populate_dflash && has_dflash, matched_idx);
            }
        }
        if (d_active_vis_emb == nullptr || has_custom_keys) {
            register_slot_prefix_pages(slot, key_ids);
        }
    } else {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    cur_kv_base = 0;
    cur_paged_slot = -1;
    return true;
}

// Prefill a prompt into a specific slot (0..max_slots-1) and return its first generated token!
inline int64_t Qwen4IQEngine::prefill_slot(int slot, const std::vector<int64_t>& prompt_ids, int& out_pos, double& pf_sec, bool populate_dflash) {
    reset_slot(slot);
    auto t0 = std::chrono::high_resolution_clock::now();
    int n = (int)prompt_ids.size();
    if (d_kv_page_table != nullptr) {
        if (!ensure_slot_kv_pages(slot, n + 1)) {
            fprintf(stderr, "[FATAL] Paged KV pool exhausted during prefill_slot(slot=%d, n=%d, free=%d)\n",
                    slot, n, kv_free_tokens());
            exit(1);
        }
        cur_paged_slot = slot;
    }
    int pos = 0;
    int df_win_start = std::max(0, n - DF_SLIDING_WIN);
    bool do_pf_pipe = (use_prefill_ple_pipe && (embed_on_demand || ple_on_demand) && pf_chunk <= 32768 && n > 0);
    __nv_bfloat16* emb_bufs[2] = {h_embed_hyper_tmp, h_embed_hyper_pf_alt};
    __nv_bfloat16* ple_bufs[2] = {h_ple_emb_tmp, h_ple_emb_pf_alt};
    bool ev_recorded[2] = {false, false};
    std::future<void> next_pf_fut;
    auto compute_chunk_host = [&](int p_off, int B_len, int buf_slot) {
        if (ev_recorded[buf_slot]) {
            CUDA_CHECK(cudaEventSynchronize(ev_pf_h2d_done[buf_slot]));
        }
        if (embed_on_demand) {
            cpu_embed_prefetch_range(prompt_ids.data() + p_off, B_len, emb_bufs[buf_slot]);
        }
        if (ple_on_demand) {
            int64_t prev0 = (p_off >= 2) ? prompt_ids[p_off - 2] : PLE_EOS_ID;
            int64_t prev1 = (p_off >= 1) ? prompt_ids[p_off - 1] : PLE_EOS_ID;
            cpu_ple_compute_range(prompt_ids.data() + p_off, B_len, prev0, prev1, ple_bufs[buf_slot]);
        }
    };
    if (do_pf_pipe) {
        compute_chunk_host(0, std::min(pf_chunk, n), 0);
    }
    int chunk_idx = 0;
    for (int off = 0; off < n; off += pf_chunk, ++chunk_idx) {
        int B = std::min(pf_chunk, n - off);
        bool is_last = (off + B == n);
        int cur_slot = chunk_idx & 1;
        if (do_pf_pipe && chunk_idx > 0 && next_pf_fut.valid()) {
            next_pf_fut.get();
        }
        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, prompt_ids.data() + off, (size_t)B * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        if (do_pf_pipe && !is_last && B > 64) {
            int next_p = off + B;
            int next_B = std::min(pf_chunk, n - next_p);
            int next_slot = cur_slot ^ 1;
            next_pf_fut = std::async(std::launch::async, [&, next_p, next_B, next_slot]() {
                compute_chunk_host(next_p, next_B, next_slot);
            });
        }
        forward_target_body(
            B, false, qsa_prefill_sparse(n), nullptr, pos, is_last, false,
            (do_pf_pipe && embed_on_demand) ? emb_bufs[cur_slot] : nullptr,
            (do_pf_pipe && ple_on_demand)   ? ple_bufs[cur_slot] : nullptr,
            do_pf_pipe ? ev_pf_h2d_done[cur_slot] : nullptr
        );
        if (do_pf_pipe) ev_recorded[cur_slot] = true;
        if (populate_dflash && has_dflash && off + B > df_win_start) {
            int skip = std::max(0, df_win_start - off);
            if (skip == 0) {
                dflash2_commit_ctx(B, nullptr, off);
            } else {
                dflash2_commit_ctx(B - skip, nullptr, off + skip, skip);
            }
        }
        pos += B;
    }
    if (populate_dflash && has_dflash) {
        df_ctx_len = pos;
        int lane = (slot >= 0 && slot < max_slots) ? slot : slot_scheduler.compute_lane(slot);
        if (lane >= 0 && lane < MAX_BATCH_SLOTS) { slot_df_ctx_len[lane] = pos; slot_df_valid[lane] = true; }
    }
    if (use_gdn_state_bf16 && d_gdn_state_bf16_ptrs && cur_bound_lane >= 0 && cur_bound_lane < MAX_BATCH_SLOTS) {
        k_gdn_sync_fp32_to_bf16_slot<<<dim3(256, 30), 256, 0, stream>>>(d_gdn_commit_desc, d_gdn_state_bf16_ptrs, cur_bound_lane);
        slot_gdn_bf16_dirty[cur_bound_lane] = false;
        slot_gdn_fp32_dirty[cur_bound_lane] = false;
    }
    int64_t first_tok = 0;
    CUDA_CHECK(cudaMemcpyAsync(&first_tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    register_slot_prefix_pages(slot, prompt_ids);
    auto t1 = std::chrono::high_resolution_clock::now();
    pf_sec = std::chrono::duration<double>(t1 - t0).count();
    out_pos = pos;
    cur_kv_base = 0;
    cur_paged_slot = -1;
    return first_tok;
}

// Multi-slot batched decode CUDA Graph safety guard & lazy per-B capture/replay (gated by ZAKO_BATCH_CUDAGRAPH=1).
// Paged-KV safe: d_kv_page_table / d_k_page_ptrs / d_batch_slots / d_batch_pos / d_tok_ids are fixed device pointers
// updated via mapped host page table + cudaMemcpyAsync before graph launch.
// Cold-MoE CPU/NVMe fallback excluded: requires all experts VRAM-resident (vram_experts >= total_experts, !use_lamq, exp_direct_fd < 0).
inline bool Qwen4IQEngine::can_use_batch_cudagraph(int B, bool topk32) const {
    if (!use_batch_cudagraph) return false;
    if (batch_cg_index(B) < 0) return false;
    if (B > max_slots || B > max_verify_T || B > MAX_BATCH_SLOTS) return false;
    if (in_graph_capture || profile_layers != 0) return false;
    if (embed_on_demand || use_lamq || exp_direct_fd >= 0) return false;
    if (vram_experts < total_experts) return false;
    if (topk32 && (!w_lm_head.is_s8tc || !d_lm_top32_v || !d_lm_top32_i)) return false;
    if (ple_on_demand && (!h_ple_tok_tmp || !h_ple_slots_tmp || !h_ple_prev_tmp || !h_ple_emb_tmp)) return false;
    return true;
}

inline void Qwen4IQEngine::clear_batch_verify_graphs() {
    for (auto& kv : graph_batch_verify_fwd)    if (kv.second) cudaGraphExecDestroy(kv.second);
    graph_batch_verify_fwd.clear();
    for (auto& kv : graph_batch_verify_commit) if (kv.second) cudaGraphExecDestroy(kv.second);
    graph_batch_verify_commit.clear();
    for (auto& kv : graph_batch_df_commit)     if (kv.second) cudaGraphExecDestroy(kv.second);
    graph_batch_df_commit.clear();
}

inline void Qwen4IQEngine::clear_batch_decode_graphs() {
    auto clr = [](cudaGraphExec_t& g) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } };
    for (int i = 0; i < BATCH_CG_N; ++i) {
        clr(graph_batch_decode[i]);
        clr(graph_batch_decode_topk32[i]);
        clr(graph_batch_ple_l0[i]);
        clr(graph_batch_ple_tail[i]);
        clr(graph_batch_ple_tail_topk32[i]);
    }
    clear_batch_verify_graphs();
}

// Batched DFlash2 verify forward CUDA Graph safety guard (ZAKO_VERIFY_CUDAGRAPH; default ON with use_batch_cudagraph).
// Paged-KV safe: d_kv_page_table / d_k_page_ptrs / d_v_page_ptrs / d_batch_slots / d_batch_pos / d_batch_slot_ids
// are fixed device pointers updated via mapped page table + async H2D before graph replay.
inline bool Qwen4IQEngine::can_use_batch_verify_cudagraph(
    int B_slots, int vt, bool any_sample, bool all_gpu_top32
) const {
    if (!verify_cudagraph_enabled(use_batch_cudagraph)) return false;
    if (B_slots < 2 || B_slots > MAX_BATCH_SLOTS || B_slots > max_slots) return false;
    if (vt < 2 || vt > 16) return false;
    const int T_tot = B_slots * vt;
    if (T_tot <= 0 || T_tot > max_verify_T || T_tot > 256) return false;
    if (in_graph_capture || profile_layers != 0 || route_trace_fp != nullptr) return false;
    if (embed_on_demand || ple_on_demand || use_lamq || exp_direct_fd >= 0) return false;
    if (vram_experts < total_experts) return false;
    if (!all_gpu_top32) return false;
    if (any_sample && (!w_lm_head.is_s8tc || !d_lm_top32_v || !d_lm_top32_i)) return false;
    return true;
}

inline bool Qwen4IQEngine::can_use_batch_verify_commit_cudagraph(int B_slots, int vt) const {
    if (!verify_cudagraph_enabled(use_batch_cudagraph)) return false;
    if (B_slots < 2 || B_slots > MAX_BATCH_SLOTS || B_slots > max_slots) return false;
    if (vt < 2 || vt > 16) return false;
    const int T_tot = B_slots * vt;
    if (T_tot <= 0 || T_tot > max_verify_T || T_tot > 256) return false;
    if (in_graph_capture || profile_layers != 0) return false;
    if (embed_on_demand || ple_on_demand || use_lamq || exp_direct_fd >= 0) return false;
    if (vram_experts < total_experts) return false;
    if (!d_batch_slot_ids || !d_batch_n_acc || !d_gdn_commit_desc) return false;
    return true;
}

inline cudaGraphExec_t Qwen4IQEngine::ensure_batch_verify_fwd_graph(int B_slots, int vt, bool lm_topk32, bool tree_mode) {
    const uint32_t key = batch_verify_cg_key(B_slots, vt, lm_topk32, tree_mode);
    auto it = graph_batch_verify_fwd.find(key);
    if (it != graph_batch_verify_fwd.end() && it->second != nullptr) {
        return it->second;
    }
    const int T_tot = B_slots * vt;
    const int prev_vt = batch_verify_vt;
    const bool prev_tree = tree_verify_active;
    batch_verify_vt = vt;
    tree_verify_active = tree_mode;
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaGraph_t gr = nullptr;
    cudaGraphExec_t ex = nullptr;
    in_graph_capture = true;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    forward_target_body(T_tot, /*is_verify=*/true, /*use_sparse=*/false, nullptr, 0,
                        /*run_lm_head=*/true, /*is_multi_slot=*/true,
                        nullptr, nullptr, nullptr, 0, NUM_LAYERS, /*lm_topk32=*/lm_topk32);
    CUDA_CHECK(cudaStreamEndCapture(stream, &gr));
    in_graph_capture = false;
    batch_verify_vt = prev_vt;
    tree_verify_active = prev_tree;
    CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphDestroy(gr));
    graph_batch_verify_fwd[key] = ex;
    fprintf(stderr, "[CUDAGRAPH] Captured batch verify fwd graph B_slots=%d vt=%d T=%d topk32=%d tree=%d paged_kv=%d\n",
            B_slots, vt, T_tot, lm_topk32 ? 1 : 0, tree_mode ? 1 : 0, d_kv_page_table != nullptr ? 1 : 0);
    return ex;
}

inline cudaGraphExec_t Qwen4IQEngine::ensure_batch_verify_commit_graph(int B_slots, int vt, bool tree_mode) {
    const uint32_t key = batch_commit_cg_key(B_slots, vt, tree_mode);
    auto it = graph_batch_verify_commit.find(key);
    if (it != graph_batch_verify_commit.end() && it->second != nullptr) {
        return it->second;
    }
    const int32_t* acc_nodes_arg = tree_mode ? d_tree_acc_nodes : nullptr;
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaGraph_t gr = nullptr;
    cudaGraphExec_t ex = nullptr;
    in_graph_capture = true;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    q4iq::GdnBatchCommitDesc gdn_desc{
        d_gdn_commit_desc, d_gdn_conv_ptrs, d_gdn_preconv_ptrs,
        d_batch_slot_ids, d_batch_n_acc, B_slots, vt, 30,
        use_gdn_state_bf16 ? d_gdn_state_bf16_ptrs : nullptr,
        acc_nodes_arg
    };
    q4iq::launch_gdn_batch_commit_fused(gdn_desc, stream);
    k_ple_dilated_conv_add_batch_commit<<<dim3(32, B_slots), 256, 0, stream>>>(
        d_ple_gvn, d_ple_conv_state_all, d_batch_slot_ids, d_batch_n_acc, vt, acc_nodes_arg);
    k_ple_prev_commit_batch_verify<<<1, 32, 0, stream>>>(
        d_ple_prev_all, d_batch_slot_ids, d_tok_ids, d_batch_n_acc, B_slots, vt, acc_nodes_arg);
    if (tree_mode && dflash_tree_bufs_ready) {
        const bool paged_on = (d_kv_page_table != nullptr);
        k_qsa_kv_tree_compact_batch_iq<<<dim3(B_slots, NUM_QSA_LAYERS), 128, 0, stream>>>(
            d_qsa_k_caches, d_qsa_v_caches, d_qsa_k_scales, d_qsa_v_scales,
            d_tree_slot_base_pos, d_tree_acc_nodes, d_batch_n_acc, vt, kv_mode,
            paged_on ? d_kv_page_table : nullptr, paged_on ? kv_num_pages : 0, d_batch_slot_ids,
            paged_on ? nullptr : d_tree_slot_kv_base,
            paged_on ? d_qsa_k_page_ptrs_all : nullptr,
            paged_on ? d_qsa_v_page_ptrs_all : nullptr,
            paged_on ? d_qsa_ks_page_ptrs_all : nullptr,
            paged_on ? d_qsa_vs_page_ptrs_all : nullptr,
            keep_l0_k);
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &gr));
    in_graph_capture = false;
    CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphDestroy(gr));
    graph_batch_verify_commit[key] = ex;
    fprintf(stderr, "[CUDAGRAPH] Captured batch verify commit graph B_slots=%d vt=%d tree=%d gdn_bf16=%d\n",
            B_slots, vt, tree_mode ? 1 : 0, (use_gdn_state_bf16 && d_gdn_state_bf16_ptrs) ? 1 : 0);
    return ex;
}

inline cudaGraphExec_t Qwen4IQEngine::ensure_batch_df_commit_graph(int total_acc) {
    if (!has_dflash || total_acc <= 0 || total_acc > 256 || total_acc > pf_chunk) return nullptr;
    auto al256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    size_t off = 0;
    const size_t off_src_rows = off; off += al256((size_t)total_acc * sizeof(int));
    const size_t off_lanes    = off; off += al256((size_t)total_acc * sizeof(int));
    const size_t off_pos      = off; off += al256((size_t)total_acc * sizeof(int));
    const size_t off_taps     = off; off += al256((size_t)total_acc * 10240 * sizeof(__nv_bfloat16));
    const size_t off_q8_10240 = off; off += al256((size_t)total_acc * 320 * sizeof(block_q8_1));
    const size_t off_q8_2048  = off; off += al256((size_t)total_acc * 64 * sizeof(block_q8_1));
    if (d_phase_arena == nullptr || phase_arena_bytes < off) return nullptr;

    auto it = graph_batch_df_commit.find(total_acc);
    if (it != graph_batch_df_commit.end() && it->second != nullptr) {
        return it->second;
    }

    uint8_t* arena = d_phase_arena;
    int*           d_src_rows = reinterpret_cast<int*>(arena + off_src_rows);
    int*           d_lanes    = reinterpret_cast<int*>(arena + off_lanes);
    int*           d_pos      = reinterpret_cast<int*>(arena + off_pos);
    __nv_bfloat16* d_taps     = reinterpret_cast<__nv_bfloat16*>(arena + off_taps);
    block_q8_1*    d_q8_10240 = reinterpret_cast<block_q8_1*>(arena + off_q8_10240);
    block_q8_1*    d_q8_2048  = reinterpret_cast<block_q8_1*>(arena + off_q8_2048);

    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaGraph_t gr = nullptr;
    cudaGraphExec_t ex = nullptr;
    in_graph_capture = true;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    k_df_gather_taps_batch_q8<<<dim3(total_acc, 10240 / 128), 128, 0, stream>>>(
        d_df_taps, d_src_rows, d_taps, d_q8_10240);
    matmul_iq(df_fc, d_taps, d_q8_10240, d_df_ctx_h, total_acc, false, false, /*exact_verify=*/true);
    k_df_plain_rmsnorm_q8<<<total_acc, 256, 0, stream>>>(d_df_ctx_h, df_hnorm, d_df_ctx_h, d_q8_2048);
    for (int l = 0; l < DF_NUM_LAYERS; ++l) {
        GMat kv_m = df_layers[l].qkv.slice_rows(2048, 512);
        matmul_iq(kv_m, d_df_ctx_h, d_q8_2048, d_df_ctx_kv, total_acc, false, false, /*exact_verify=*/true);
        k_df_store_ctx_kv_batch<<<dim3(total_acc, 2), 128, 0, stream>>>(
            d_df_ctx_kv, df_layers[l].k_norm, d_df_k_cache_all[l], d_df_v_cache_all[l], d_lanes, d_pos);
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &gr));
    in_graph_capture = false;
    CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphDestroy(gr));
    graph_batch_df_commit[total_acc] = ex;
    return ex;
}

inline void Qwen4IQEngine::ensure_batch_decode_graph(int B, bool topk32) {
    int idx = batch_cg_index(B);
    if (idx < 0 || !can_use_batch_cudagraph(B, topk32)) return;
    auto cap = [&](auto fn) -> cudaGraphExec_t {
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ex = nullptr;
        in_graph_capture = true;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        fn();
        CUDA_CHECK(cudaStreamEndCapture(stream, &gr));
        in_graph_capture = false;
        CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(gr));
        return ex;
    };
    if (ple_on_demand) {
        if (!graph_batch_ple_l0[idx]) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            graph_batch_ple_l0[idx] = cap([&]() {
                forward_target_body(B, false, false, nullptr, 0, /*run_lm_head=*/false, /*is_multi_slot=*/true,
                                    nullptr, nullptr, nullptr, 0, 1, /*lm_topk32=*/false);
            });
        }
        cudaGraphExec_t& tail = topk32 ? graph_batch_ple_tail_topk32[idx] : graph_batch_ple_tail[idx];
        if (!tail) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            tail = cap([&]() {
                forward_target_body(B, false, false, nullptr, 0, /*run_lm_head=*/true, /*is_multi_slot=*/true,
                                    nullptr, nullptr, nullptr, 1, NUM_LAYERS, /*lm_topk32=*/topk32);
            });
            fprintf(stderr, "[CUDAGRAPH] Captured split-PLE batch decode graph B=%d topk32=%d paged_kv=%d\n",
                    B, topk32 ? 1 : 0, d_kv_page_table != nullptr ? 1 : 0);
        }
    } else {
        cudaGraphExec_t& full = topk32 ? graph_batch_decode_topk32[idx] : graph_batch_decode[idx];
        if (!full) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            full = cap([&]() {
                forward_target_body(B, false, false, nullptr, 0, /*run_lm_head=*/true, /*is_multi_slot=*/true,
                                    nullptr, nullptr, nullptr, 0, NUM_LAYERS, /*lm_topk32=*/topk32);
            });
            fprintf(stderr, "[CUDAGRAPH] Captured full-step batch decode graph B=%d topk32=%d paged_kv=%d\n",
                    B, topk32 ? 1 : 0, d_kv_page_table != nullptr ? 1 : 0);
        }
    }
}

// Asynchronous multi-slot batched decode launcher (returns immediately while GPU executes so CPU bookkeeping overlaps!)
inline void Qwen4IQEngine::forward_batch_decode_launch(int B, const int* h_slots, const int64_t* h_toks, const int* h_pos, bool topk32) {
    for (int b = 0; b < B; ++b) {
        int sl = h_slots[b];
        int lane = (sl >= 0 && sl < max_slots) ? sl : slot_scheduler.compute_lane(sl);
        if (lane >= 0 && lane < MAX_BATCH_SLOTS) {
            ensure_slot_gdn_fp32(lane);
            slot_gdn_fp32_dirty[lane] = true;
            slot_gdn_bf16_dirty[lane] = false;
        }
        h_io->batch_toks[b]    = h_toks[b];
        h_io->batch_slots[b]   = h_slots[b];
        h_io->batch_pos[b]         = h_pos[b];
        h_io->batch_kv_base[b]     = h_slots[b] * slot_max_seq;
        h_io->batch_mrope_delta[b] = (sl >= 0 && sl < MAX_BATCH_SLOTS) ? slot_mrope_delta[sl] : 0;
        if (d_kv_page_table != nullptr) {
            if (!ensure_slot_kv_pages(h_slots[b], h_pos[b] + 1) ||
                !prepare_slot_kv_write_page(h_slots[b], h_pos[b] / KV_PAGE_TOKENS)) {
                fprintf(stderr, "[FATAL] Paged KV pool exhausted in forward_batch_decode_launch(slot=%d, pos=%d)\n",
                        h_slots[b], h_pos[b]);
                exit(1);
            }
        }
    }
    const bool use_cg = can_use_batch_cudagraph(B, topk32);
    if (use_cg) {
        ensure_batch_decode_graph(B, topk32);
    }
    CUDA_CHECK(cudaMemcpyAsync(d_tok_ids,           h_io->batch_toks,        (size_t)B * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_batch_slots,       h_io->batch_slots,       (size_t)B * sizeof(int),     cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_batch_pos,         h_io->batch_pos,         (size_t)B * sizeof(int),     cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_batch_kv_base,     h_io->batch_kv_base,     (size_t)B * sizeof(int),     cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_batch_mrope_delta, h_io->batch_mrope_delta, (size_t)B * sizeof(int),     cudaMemcpyHostToDevice, stream));
    if (use_cg) {
        int idx = batch_cg_index(B);
        if (ple_on_demand) {
            // Overlap Layer 0 CUDA Graph with host PLE lookup: queue 256B D2H + event BEFORE L0,
            // launch L0 immediately (zero GPU bubble!), then sync only on the D2H event while L0 runs.
            for (int b = 0; b < B; ++b) {
                h_ple_tok_tmp[b]   = h_toks[b];
                h_ple_slots_tmp[b] = h_slots[b];
            }
            static cudaEvent_t ev_ple_prev_d2h = nullptr;
            if (!ev_ple_prev_d2h) {
                CUDA_CHECK(cudaEventCreateWithFlags(&ev_ple_prev_d2h, cudaEventDisableTiming));
            }
            CUDA_CHECK(cudaMemcpyAsync(h_ple_prev_tmp, d_ple_prev_all, (size_t)max_slots * 2 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaEventRecord(ev_ple_prev_d2h, stream));
            CUDA_CHECK(cudaGraphLaunch(graph_batch_ple_l0[idx], stream));
            CUDA_CHECK(cudaEventSynchronize(ev_ple_prev_d2h));
            cpu_ple_compute_host(B, /*is_multi_slot=*/true);
            cpu_ple_commit_h2d(B);
            CUDA_CHECK(cudaGraphLaunch(topk32 ? graph_batch_ple_tail_topk32[idx] : graph_batch_ple_tail[idx], stream));
        } else {
            CUDA_CHECK(cudaGraphLaunch(topk32 ? graph_batch_decode_topk32[idx] : graph_batch_decode[idx], stream));
        }
    } else {
        forward_target_body(B, false, false, nullptr, 0, /*run_lm_head=*/true, /*is_multi_slot=*/true,
                            nullptr, nullptr, nullptr, 0, NUM_LAYERS, /*lm_topk32=*/topk32);
    }
    if (!topk32) {
        CUDA_CHECK(cudaMemcpyAsync(h_io->batch_out_ids, d_out_ids, (size_t)B * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    }
}

inline void Qwen4IQEngine::forward_batch_decode_sync() {
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

// Lockstep Continuous Batched Decode for B (1..max_slots) concurrent users!
inline void Qwen4IQEngine::forward_batch_decode(int B, const int* h_slots, const int64_t* h_toks, const int* h_pos, int64_t* h_out_toks) {
    forward_batch_decode_launch(B, h_slots, h_toks, h_pos, /*topk32=*/false);
    forward_batch_decode_sync();
    std::memcpy(h_out_toks, h_io->batch_out_ids, (size_t)B * sizeof(int64_t));
}

// Lockstep Continuous Batched Decode returning full-vocab FP32 logits [B, VOCAB_SIZE] for per-slot T>0 / penalty sampling.
inline void Qwen4IQEngine::forward_batch_decode_logits(int B, const int* h_slots, const int64_t* h_toks, const int* h_pos, float* h_logits_out) {
    for (int b = 0; b < B; ++b) {
        int sl = h_slots[b];
        int lane = (sl >= 0 && sl < max_slots) ? sl : slot_scheduler.compute_lane(sl);
        if (lane >= 0 && lane < MAX_BATCH_SLOTS) {
            ensure_slot_gdn_fp32(lane);
            slot_gdn_fp32_dirty[lane] = true;
            slot_gdn_bf16_dirty[lane] = false;
        }
        h_io->batch_toks[b]    = h_toks[b];
        h_io->batch_slots[b]   = h_slots[b];
        h_io->batch_pos[b]         = h_pos[b];
        h_io->batch_kv_base[b]     = h_slots[b] * slot_max_seq;
        h_io->batch_mrope_delta[b] = (sl >= 0 && sl < MAX_BATCH_SLOTS) ? slot_mrope_delta[sl] : 0;
        if (d_kv_page_table != nullptr) {
            if (!ensure_slot_kv_pages(h_slots[b], h_pos[b] + 1) ||
                !prepare_slot_kv_write_page(h_slots[b], h_pos[b] / KV_PAGE_TOKENS)) {
                fprintf(stderr, "[FATAL] Paged KV pool exhausted in forward_batch_decode_logits(slot=%d, pos=%d)\n",
                        h_slots[b], h_pos[b]);
                exit(1);
            }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_tok_ids,           h_io->batch_toks,        (size_t)B * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_batch_slots,       h_io->batch_slots,       (size_t)B * sizeof(int),     cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_batch_pos,         h_io->batch_pos,         (size_t)B * sizeof(int),     cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_batch_kv_base,     h_io->batch_kv_base,     (size_t)B * sizeof(int),     cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_batch_mrope_delta, h_io->batch_mrope_delta, (size_t)B * sizeof(int),     cudaMemcpyHostToDevice, stream));
    forward_target_body(B, false, false, nullptr, 0, /*run_lm_head=*/false, /*is_multi_slot=*/true);
    compute_output_hc_hidden(d_normed, B, d_q8_2048);
    compute_full_lm_logits(B, h_logits_out);
}

// Fast GPU Top-32 Batched Decode (zero FP32 full-vocab matmul, zero 8MB D2H copy, <0.02ms CPU sampling!)
inline void Qwen4IQEngine::forward_batch_decode_topk32(int B, const int* h_slots, const int64_t* h_toks, const int* h_pos) {
    forward_batch_decode_launch(B, h_slots, h_toks, h_pos, /*topk32=*/true);
    forward_batch_decode_sync();
}

// Single-active-slot DFlash2 speculative decode step inside --serve-batch (paged-KV safe!)
inline int Qwen4IQEngine::forward_slot_dflash_step(
    int slot, int pos, int64_t anchor, int max_acc,
    const std::vector<int64_t>& stops, int64_t* h_out_toks
) {
    if (!has_dflash || max_acc <= 0) return 0;
    int vt = df_verify_T;
    if (d_kv_page_table != nullptr) {
        if (!ensure_slot_kv_pages(slot, pos + vt)) return 0;
        int pg0 = pos / KV_PAGE_TOKENS;
        int pg1 = (pos + vt - 1) / KV_PAGE_TOKENS;
        for (int pg = pg0; pg <= pg1; ++pg) {
            if (!prepare_slot_kv_write_page(slot, pg)) return 0;
        }
        cur_paged_slot = slot;
    }
    int lane = (slot >= 0 && slot < max_slots) ? slot : slot_scheduler.compute_lane(slot);
    if (lane < 0 || lane >= max_slots) lane = 0;
    bind_slot(slot);
    ensure_slot_gdn_fp32(lane);
    h_io->in.pos = pos;
    h_io->in.df_ctx_len = slot_df_ctx_len[lane];
    h_io->in.anchor = anchor;
    CUDA_CHECK(cudaMemcpyAsync(d_step_in, &h_io->in, sizeof(StepIn), cudaMemcpyHostToDevice, stream));
    if (embed_on_demand) cpu_df_embed_anchor_to_device(anchor);
    cudaGraphExec_t g_df = ensure_df_draft_graph(lane);
    if (g_df) CUDA_CHECK(cudaGraphLaunch(g_df, stream));
    else      dflash2_draft_body(d_df_ctx_len, 0);
    CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, (size_t)vt * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
    cur_mrope_delta = (slot >= 0 && slot < MAX_BATCH_SLOTS) ? slot_mrope_delta[slot] : 0;
    forward_target_body(vt, true, false, d_pos, 0, true, false);
    cur_mrope_delta = 0;
    k_df_pack_step_res<<<1, 32, 0, stream>>>(d_out_ids, d_df_block, d_step_out, vt);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int n_acc = std::min(h_io->out.n_acc, max_acc);
    if (n_acc < 1) n_acc = 1;
    for (int k = 0; k < n_acc; ++k) {
        h_out_toks[k] = h_io->out.verify_ids[k];
        for (auto st : stops) {
            if (h_out_toks[k] == st) { n_acc = k + 1; goto stop_clamp; }
        }
    }
stop_clamp:
    commit_verify_state_body(n_acc, d_pos, 0);
    slot_gdn_fp32_dirty[lane] = true;
    slot_gdn_bf16_dirty[lane] = false;
    CUDA_CHECK(cudaStreamSynchronize(stream));
    df_ctx_len = pos + n_acc;
    slot_df_ctx_len[lane] = pos + n_acc;
    slot_df_valid[lane] = true;
    cur_kv_base = 0;
    cur_paged_slot = -1;
    return n_acc;
}

// Single-active-slot T>0 / penalty DFlash2 speculative decode inside --serve-batch (GPU top-32 fast-path + exact Leviathan rejection!)
inline int Qwen4IQEngine::forward_slot_dflash_step_sampled(
    int slot, int pos, int64_t anchor, int max_acc,
    const std::vector<int64_t>& stops,
    const SamplingParams& sp, std::mt19937_64& rng,
    std::unordered_map<int64_t, int>& gen_counts,
    std::unordered_set<int64_t>& recent_set,
    bool& in_think, int& think_tokens_generated,
    std::vector<float>& h_logits_scratch,
    int64_t* h_out_toks
) {
    if (!has_dflash || max_acc <= 0) return 0;
    const int vt = df_verify_T;
    if (d_kv_page_table != nullptr) {
        if (!ensure_slot_kv_pages(slot, pos + vt)) return 0;
        const int pg0 = pos / KV_PAGE_TOKENS;
        const int pg1 = (pos + vt - 1) / KV_PAGE_TOKENS;
        for (int pg = pg0; pg <= pg1; ++pg) {
            if (!prepare_slot_kv_write_page(slot, pg)) return 0;
        }
        cur_paged_slot = slot;
    }
    int lane = (slot >= 0 && slot < max_slots) ? slot : slot_scheduler.compute_lane(slot);
    if (lane < 0 || lane >= max_slots) lane = 0;
    bind_slot(slot);
    ensure_slot_gdn_fp32(lane);
    h_io->in.pos = pos;
    h_io->in.df_ctx_len = slot_df_ctx_len[lane];
    h_io->in.anchor = anchor;
    CUDA_CHECK(cudaMemcpyAsync(d_step_in, &h_io->in, sizeof(StepIn), cudaMemcpyHostToDevice, stream));
    if (embed_on_demand) cpu_df_embed_anchor_to_device(anchor);
    cudaGraphExec_t g_df = ensure_df_draft_graph(lane);
    if (g_df) CUDA_CHECK(cudaGraphLaunch(g_df, stream));
    else      dflash2_draft_body(d_df_ctx_len, 0);
    CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, (size_t)vt * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));

    const bool use_gpu_top32 = can_use_gpu_top32(true, w_lm_head.is_s8tc, sp);
    int64_t h_df_blk[64];
    CUDA_CHECK(cudaMemcpyAsync(h_df_blk, d_df_block, (size_t)vt * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    cur_mrope_delta = (slot >= 0 && slot < MAX_BATCH_SLOTS) ? slot_mrope_delta[slot] : 0;
    if (use_gpu_top32) {
        forward_target_body(vt, true, false, d_pos, 0, /*run_lm_head=*/true, /*is_multi_slot=*/false,
                            nullptr, nullptr, nullptr, 0, NUM_LAYERS, /*lm_topk32=*/true);
        cur_mrope_delta = 0;
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        forward_target_body(vt, true, false, d_pos, 0, /*run_lm_head=*/false, /*is_multi_slot=*/false);
        cur_mrope_delta = 0;
        compute_output_hc_hidden(d_normed, vt, d_q8_2048);
        if (h_logits_scratch.size() < (size_t)vt * (size_t)VOCAB_SIZE) {
            h_logits_scratch.resize((size_t)vt * (size_t)VOCAB_SIZE);
        }
        compute_full_lm_logits(vt, h_logits_scratch.data());
    }

    int n_acc = 0;
    const int lim = std::min(vt, max_acc);
    for (int k = 0; k < lim; ++k) {
        const int64_t next_draft = (k + 1 < lim) ? h_df_blk[k + 1] : -1;
        auto [tok, accepted] = use_gpu_top32
            ? sample_from_topk(h_io->lm_top32_v + (size_t)k * 32, h_io->lm_top32_i + (size_t)k * 32, 32,
                               gen_counts, recent_set, sp, rng, next_draft, in_think)
            : sample_from_full_logits(h_logits_scratch.data() + (size_t)k * (size_t)VOCAB_SIZE, VOCAB_SIZE,
                                      gen_counts, recent_set, sp, rng, next_draft, in_think);
        const bool forced_end = sp.apply_think_budget(in_think, think_tokens_generated, tok);
        h_out_toks[k] = tok;
        gen_counts[tok]++;
        recent_set.insert(tok);
        n_acc = k + 1;
        bool hit_stop = false;
        for (auto st : stops) if (tok == st) { hit_stop = true; break; }
        if (hit_stop || forced_end || !accepted) break;
    }
    if (n_acc < 1) n_acc = 1;
    commit_verify_state_body(n_acc, d_pos, 0);
    slot_gdn_fp32_dirty[lane] = true;
    slot_gdn_bf16_dirty[lane] = false;
    CUDA_CHECK(cudaStreamSynchronize(stream));
    df_ctx_len = pos + n_acc;
    slot_df_ctx_len[lane] = pos + n_acc;
    slot_df_valid[lane] = true;
    cur_kv_base = 0;
    cur_paged_slot = -1;
    return n_acc;
}

// Commit 1-token DFlash2 context taps for active slots after a standard lockstep batched decode step
// so slots never lose DFlash2 eligibility when temporarily falling back to 2b!
inline void Qwen4IQEngine::commit_batch_decode_dflash_taps(int B, const int* h_slots, const int* h_pos) {
    if (!has_dflash || B <= 0) return;
    int h_src_rows[MAX_BATCH_SLOTS], h_lanes[MAX_BATCH_SLOTS], h_dst_pos[MAX_BATCH_SLOTS];
    int n_valid = 0;
    for (int b = 0; b < B && n_valid < MAX_BATCH_SLOTS; ++b) {
        int sl = h_slots[b];
        int lane = (sl >= 0 && sl < max_slots) ? sl : slot_scheduler.compute_lane(sl);
        if (lane >= 0 && lane < MAX_BATCH_SLOTS && slot_df_valid[lane]) {
            h_src_rows[n_valid] = b;
            h_lanes[n_valid]    = lane;
            h_dst_pos[n_valid]  = h_pos[b];
            slot_df_ctx_len[lane] = h_pos[b] + 1;
            n_valid++;
        }
    }
    if (n_valid == 1) {
        bind_slot(h_slots[h_src_rows[0]]);
        dflash2_commit_ctx(1, nullptr, h_dst_pos[0], h_src_rows[0]);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else if (n_valid > 1) {
        if (!dflash2_commit_ctx_batch(*this, n_valid, h_src_rows, h_lanes, h_dst_pos)) {
            for (int i = 0; i < n_valid; ++i) {
                bind_slot(h_slots[h_src_rows[i]]);
                dflash2_commit_ctx(1, nullptr, h_dst_pos[i], h_src_rows[i]);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    cur_kv_base = 0;
    cur_paged_slot = -1;
}

// Batched commit for B_slots concurrent DFlash2 verify slots (exact GDN/PLE/DFlash2 state commit, zero rollback!)
inline void Qwen4IQEngine::commit_verify_state_batch(
    int B_slots, int vt, const int* h_slots, const int* h_pos, const int* h_n_acc,
    bool tree_mode, const int32_t* h_acc_nodes
) {
    const bool use_commit_cg = can_use_batch_verify_commit_cudagraph(B_slots, vt);
    const int* h_slots_src = h_slots;
    const int* h_n_acc_src = h_n_acc;
    if (h_io != nullptr && B_slots <= MAX_BATCH_SLOTS) {
        std::memcpy(h_io->batch_slot_ids, h_slots, (size_t)B_slots * sizeof(int));
        std::memcpy(h_io->batch_n_acc,    h_n_acc, (size_t)B_slots * sizeof(int));
        h_slots_src = h_io->batch_slot_ids;
        h_n_acc_src = h_io->batch_n_acc;
    }
    cudaGraphExec_t g_commit = use_commit_cg ? ensure_batch_verify_commit_graph(B_slots, vt, tree_mode) : nullptr;
    CUDA_CHECK(cudaMemcpyAsync(d_batch_slot_ids, h_slots_src, (size_t)B_slots * sizeof(int), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_batch_n_acc,    h_n_acc_src, (size_t)B_slots * sizeof(int), cudaMemcpyHostToDevice, stream));
    if (g_commit != nullptr) {
        CUDA_CHECK(cudaGraphLaunch(g_commit, stream));
    } else {
        const int32_t* acc_nodes_arg = tree_mode ? d_tree_acc_nodes : nullptr;
        q4iq::GdnBatchCommitDesc gdn_desc{
            d_gdn_commit_desc, d_gdn_conv_ptrs, d_gdn_preconv_ptrs,
            d_batch_slot_ids, d_batch_n_acc, B_slots, vt, 30,
            use_gdn_state_bf16 ? d_gdn_state_bf16_ptrs : nullptr,
            acc_nodes_arg
        };
        q4iq::launch_gdn_batch_commit_fused(gdn_desc, stream);
        k_ple_dilated_conv_add_batch_commit<<<dim3(32, B_slots), 256, 0, stream>>>(
            d_ple_gvn, d_ple_conv_state_all, d_batch_slot_ids, d_batch_n_acc, vt, acc_nodes_arg);
        k_ple_prev_commit_batch_verify<<<1, 32, 0, stream>>>(
            d_ple_prev_all, d_batch_slot_ids, d_tok_ids, d_batch_n_acc, B_slots, vt, acc_nodes_arg);
        if (tree_mode && dflash_tree_bufs_ready) {
            const bool paged_on = (d_kv_page_table != nullptr);
            k_qsa_kv_tree_compact_batch_iq<<<dim3(B_slots, NUM_QSA_LAYERS), 128, 0, stream>>>(
                d_qsa_k_caches, d_qsa_v_caches, d_qsa_k_scales, d_qsa_v_scales,
                d_tree_slot_base_pos, d_tree_acc_nodes, d_batch_n_acc, vt, kv_mode,
                paged_on ? d_kv_page_table : nullptr, paged_on ? kv_num_pages : 0, d_batch_slot_ids,
                paged_on ? nullptr : d_tree_slot_kv_base,
                paged_on ? d_qsa_k_page_ptrs_all : nullptr,
                paged_on ? d_qsa_v_page_ptrs_all : nullptr,
                paged_on ? d_qsa_ks_page_ptrs_all : nullptr,
                paged_on ? d_qsa_vs_page_ptrs_all : nullptr,
                keep_l0_k);
        }
    }
    if (use_gdn_state_bf16 && d_gdn_state_bf16_ptrs) {
        for (int b = 0; b < B_slots; ++b) {
            int sl = h_slots[b];
            int lane = (sl >= 0 && sl < max_slots) ? sl : slot_scheduler.compute_lane(sl);
            if (lane >= 0 && lane < MAX_BATCH_SLOTS) {
                slot_gdn_bf16_dirty[lane] = true;
                slot_gdn_fp32_dirty[lane] = false;
            }
        }
    }
    if (has_dflash) {
        int h_src_rows_stk[256], h_lanes_stk[256], h_dst_pos_stk[256];
        int* h_src_rows = (h_io != nullptr) ? h_io->df_commit_src_rows : h_src_rows_stk;
        int* h_lanes    = (h_io != nullptr) ? h_io->df_commit_lanes    : h_lanes_stk;
        int* h_dst_pos  = (h_io != nullptr) ? h_io->df_commit_pos      : h_dst_pos_stk;
        int total_acc = 0;
        for (int b = 0; b < B_slots; ++b) {
            int sl = h_slots[b];
            int lane = (sl >= 0 && sl < max_slots) ? sl : slot_scheduler.compute_lane(sl);
            if (lane < 0 || lane >= max_slots) lane = 0;
            for (int k = 0; k < h_n_acc[b] && total_acc < 256; ++k) {
                const int node_k = (tree_mode && h_acc_nodes != nullptr) ? h_acc_nodes[(size_t)b * vt + k] : k;
                h_src_rows[total_acc] = b * vt + node_k;
                h_lanes[total_acc]    = lane;
                h_dst_pos[total_acc]  = h_pos[b] + k;
                total_acc++;
            }
            slot_df_ctx_len[lane] = h_pos[b] + h_n_acc[b];
            slot_df_valid[lane] = true;
        }
        bool batched_ok = false;
        if (B_slots > 1 && total_acc > 0) {
            cudaGraphExec_t g_df_commit = use_commit_cg ? ensure_batch_df_commit_graph(total_acc) : nullptr;
            if (g_df_commit != nullptr) {
                auto al256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
                size_t off = 0;
                const size_t off_src_rows = off; off += al256((size_t)total_acc * sizeof(int));
                const size_t off_lanes    = off; off += al256((size_t)total_acc * sizeof(int));
                const size_t off_pos      = off; off += al256((size_t)total_acc * sizeof(int));
                int* d_src_rows = reinterpret_cast<int*>(d_phase_arena + off_src_rows);
                int* d_lanes    = reinterpret_cast<int*>(d_phase_arena + off_lanes);
                int* d_pos      = reinterpret_cast<int*>(d_phase_arena + off_pos);
                CUDA_CHECK(cudaMemcpyAsync(d_src_rows, h_src_rows, (size_t)total_acc * sizeof(int), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_lanes,    h_lanes,    (size_t)total_acc * sizeof(int), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_pos,      h_dst_pos,  (size_t)total_acc * sizeof(int), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaGraphLaunch(g_df_commit, stream));
                batched_ok = true;
            } else {
                batched_ok = dflash2_commit_ctx_batch(*this, total_acc, h_src_rows, h_lanes, h_dst_pos);
            }
        }
        if (!batched_ok) {
            for (int b = 0; b < B_slots; ++b) {
                bind_slot(h_slots[b]);
                dflash2_commit_ctx(h_n_acc[b], nullptr, h_pos[b], b * vt,
                                   tree_mode ? (d_tree_acc_nodes + (size_t)b * vt) : nullptr);
            }
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cur_kv_base = 0;
    cur_paged_slot = -1;
}

// Batched Multi-Slot DFlash2 Speculative Decode Step (B_slots = 2..10, Greedy + T>0 GPU Top-32 + CPU fallback!)
inline bool Qwen4IQEngine::forward_batch_dflash_step(
    int B_slots,
    const int* h_slots,
    const int* h_pos,
    const int64_t* h_anchors,
    const int* h_max_acc,
    const std::vector<int64_t>* const* h_stops,
    const SamplingParams* const* h_sps,
    std::mt19937_64* const* h_rngs,
    std::unordered_map<int64_t, int>* const* h_gen_counts,
    std::unordered_set<int64_t>* const* h_recent_sets,
    bool* const* h_in_think,
    int* const* h_think_gen,
    std::vector<float>& h_logits_scratch,
    int* h_out_n_acc,
    int64_t* h_out_toks,
    uint64_t* const* h_tree_rngs
) {
    if (!has_dflash || B_slots < 2 || B_slots > MAX_BATCH_SLOTS) return false;
    const int vt = df_verify_T;
    const int T_tot = B_slots * vt;
    if (T_tot > max_verify_T || T_tot > 256) return false;

    // 1. Ensure PagedKvPool pages + COW writable pages for every slot across [pos, pos + vt)
    if (d_kv_page_table != nullptr) {
        for (int b = 0; b < B_slots; ++b) {
            if (!ensure_slot_kv_pages(h_slots[b], h_pos[b] + vt)) return false;
            const int pg0 = h_pos[b] / KV_PAGE_TOKENS;
            const int pg1 = (h_pos[b] + vt - 1) / KV_PAGE_TOKENS;
            for (int pg = pg0; pg <= pg1; ++pg) {
                if (!prepare_slot_kv_write_page(h_slots[b], pg)) return false;
            }
        }
    }

    int h_lanes[MAX_BATCH_SLOTS], h_ctx_lens[MAX_BATCH_SLOTS];
    for (int b = 0; b < B_slots; ++b) {
        int sl = h_slots[b];
        int lane = (sl >= 0 && sl < max_slots) ? sl : slot_scheduler.compute_lane(sl);
        if (lane < 0 || lane >= max_slots) lane = 0;
        h_lanes[b]    = lane;
        h_ctx_lens[b] = slot_df_ctx_len[lane];
        ensure_slot_gdn_bf16(lane);
    }

    // Check sampling / penalty eligibility upfront so tree path can run with zero redundant drafting
    bool any_sample = false;
    bool all_sampled = true;
    bool all_gpu_top32 = w_lm_head.is_s8tc && (T_tot <= 256);
    bool any_penalty = false;
    for (int b = 0; b < B_slots; ++b) {
        const SamplingParams& sp = *h_sps[b];
        if (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f ||
            (sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f)) {
            any_penalty = true;
        }
        if (sp.effective_temperature(*h_in_think[b]) <= 0.0f) {
            all_sampled = false;
        }
        if (sp.needs_sampling(*h_in_think[b])) {
            any_sample = true;
            if (!can_use_gpu_top32(true, w_lm_head.is_s8tc, sp)) {
                all_gpu_top32 = false;
            }
        }
    }

    // Opt-in true branching iso-budget skinny-tree multi-slot path (ZAKO_DFLASH_TREE=1)
    // Auto-gated to T > 0 (all active slots sampled) unless ZAKO_DFLASH_TREE_FORCE_GREEDY=1,
    // so greedy batches stay 100% on the exact linear path (0% regression, exact char parity).
    if (use_dflash_tree && vt >= 2 && vt <= q4iq::DF_TREE_MAX_N &&
        w_lm_head.is_s8tc && h_tree_rngs != nullptr && !any_penalty &&
        (all_sampled || df_tree_force_greedy) &&
        (!any_sample || all_gpu_top32)) {
        ensure_dflash_tree_buffers();
        for (int b = 0; b < B_slots; ++b) {
            h_tree_slot_base_pos[b] = h_pos[b];
            h_tree_slot_kv_base[b]  = h_slots[b] * slot_max_seq;
            h_tree_rng[b]           = *h_tree_rngs[b];
            const SamplingParams& sp = *h_sps[b];
            h_tree_vparams[b].temp  = sp.effective_temperature(*h_in_think[b]);
            h_tree_vparams[b].top_k = sp.top_k;
            h_tree_vparams[b].top_p = sp.top_p;
            h_tree_vparams[b].min_p = sp.min_p;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_tree_slot_base_pos, h_tree_slot_base_pos, (size_t)B_slots * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tree_slot_kv_base,  h_tree_slot_kv_base,  (size_t)B_slots * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tree_rng,           h_tree_rng,           (size_t)B_slots * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tree_vparams,       h_tree_vparams,       (size_t)B_slots * sizeof(q4iq::DFlashTreeVerifyParams), cudaMemcpyHostToDevice, stream));

        if (dflash2_draft_body_batch(*this, B_slots, vt, h_lanes, h_ctx_lens, h_anchors, d_tok_ids, /*tree_mode=*/true)) {
            int h_flat_slots_stk[256], h_flat_pos_stk[256], h_flat_kv_base_stk[256], h_flat_mrope_delta_stk[256];
            int* h_flat_slots       = (h_io != nullptr) ? h_io->batch_flat_slots       : h_flat_slots_stk;
            int* h_flat_pos         = (h_io != nullptr) ? h_io->batch_flat_pos         : h_flat_pos_stk;
            int* h_flat_kv_base     = (h_io != nullptr) ? h_io->batch_flat_kv_base     : h_flat_kv_base_stk;
            int* h_flat_mrope_delta = (h_io != nullptr) ? h_io->batch_flat_mrope_delta : h_flat_mrope_delta_stk;
            const int* h_slots_src = h_slots;
            if (h_io != nullptr && B_slots <= MAX_BATCH_SLOTS) {
                std::memcpy(h_io->batch_slot_ids, h_slots, (size_t)B_slots * sizeof(int));
                h_slots_src = h_io->batch_slot_ids;
            }
            for (int b = 0; b < B_slots; ++b) {
                int sl = h_slots[b];
                int kvb = sl * slot_max_seq;
                int md = (sl >= 0 && sl < MAX_BATCH_SLOTS) ? slot_mrope_delta[sl] : 0;
                for (int k = 0; k < vt; ++k) {
                    int idx = b * vt + k;
                    h_flat_slots[idx]       = sl;
                    h_flat_pos[idx]         = h_pos[b] + k;
                    h_flat_kv_base[idx]     = kvb;
                    h_flat_mrope_delta[idx] = md;
                }
            }

            const bool use_verify_cg = can_use_batch_verify_cudagraph(B_slots, vt, any_sample, all_gpu_top32);
            cudaGraphExec_t g_verify_fwd = use_verify_cg
                ? ensure_batch_verify_fwd_graph(B_slots, vt, /*lm_topk32=*/any_sample, /*tree_mode=*/true)
                : nullptr;
            CUDA_CHECK(cudaMemcpyAsync(d_batch_slots,       h_flat_slots,       (size_t)T_tot * sizeof(int),   cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_batch_pos,         h_flat_pos,         (size_t)T_tot * sizeof(int),   cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_batch_kv_base,     h_flat_kv_base,     (size_t)T_tot * sizeof(int),   cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_batch_mrope_delta, h_flat_mrope_delta, (size_t)T_tot * sizeof(int),   cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_batch_slot_ids,    h_slots_src,        (size_t)B_slots * sizeof(int), cudaMemcpyHostToDevice, stream));

            batch_verify_vt = vt;
            if (g_verify_fwd != nullptr) {
                CUDA_CHECK(cudaGraphLaunch(g_verify_fwd, stream));
            } else {
                const bool prev_tree = tree_verify_active;
                tree_verify_active = true;
                forward_target_body(T_tot, /*is_verify=*/true, /*use_sparse=*/false, nullptr, 0,
                                    /*run_lm_head=*/true, /*is_multi_slot=*/true,
                                    nullptr, nullptr, nullptr, 0, NUM_LAYERS, /*lm_topk32=*/any_sample);
                tree_verify_active = prev_tree;
            }
            batch_verify_vt = 1;

            if (!any_sample) {
                k_i64_to_i32_iq<<<(T_tot + 255) / 256, 256, 0, stream>>>(d_out_ids, d_tree_argmax_i32, T_tot);
            }
            q4iq::DFlashTreeVerifyParams default_vp{};
            q4iq::k_df_tree_verify_lossless_batch_iq<<<B_slots, 32, 0, stream>>>(
                d_tree_plans,
                any_sample ? d_lm_top32_v : nullptr,
                any_sample ? d_lm_top32_i : nullptr,
                d_tree_vparams,
                default_vp,
                d_tree_rng,
                d_tree_acc_nodes,
                d_tree_acc_toks,
                d_tree_n_acc,
                B_slots,
                /*tree_stride=*/vt,
                /*topk_k=*/32,
                /*out_stride=*/vt,
                !any_sample ? d_tree_argmax_i32 : nullptr,
                nullptr
            );
            CUDA_CHECK(cudaMemcpyAsync(h_tree_n_acc,     d_tree_n_acc,     (size_t)B_slots * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_tree_acc_toks,  d_tree_acc_toks,  (size_t)T_tot * sizeof(int64_t),   cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_tree_acc_nodes, d_tree_acc_nodes, (size_t)T_tot * sizeof(int32_t),   cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_tree_rng,       d_tree_rng,       (size_t)B_slots * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            for (int b = 0; b < B_slots; ++b) {
                *h_tree_rngs[b] = h_tree_rng[b];
                const int raw_n_acc = std::clamp((int)h_tree_n_acc[b], 1, std::min(vt, h_max_acc[b]));
                const SamplingParams& sp = *h_sps[b];
                auto& gc = *h_gen_counts[b];
                auto& rs = *h_recent_sets[b];
                bool& in_th = *h_in_think[b];
                int& th_gen = *h_think_gen[b];
                const auto& stops = *h_stops[b];
                int64_t* out_b = h_out_toks + (size_t)b * 8;
                int n_acc = 0;
                for (int k = 0; k < raw_n_acc; ++k) {
                    int64_t tok = h_tree_acc_toks[(size_t)b * vt + k];
                    const bool forced_end = sp.apply_think_budget(in_th, th_gen, tok);
                    out_b[k] = tok;
                    gc[tok]++;
                    rs.insert(tok);
                    n_acc = k + 1;
                    bool hit_stop = false;
                    for (auto st : stops) if (tok == st) { hit_stop = true; break; }
                    if (hit_stop || forced_end) break;
                }
                if (n_acc < 1) n_acc = 1;
                h_out_n_acc[b] = n_acc;
            }
            commit_verify_state_batch(B_slots, vt, h_slots, h_pos, h_out_n_acc, /*tree_mode=*/true, h_tree_acc_nodes);
            return true;
        }
    }

    // 2. True batched [B_slots, 8] DFlash2 drafting (1 shared read of DFlash2 layers + d_df_lm_q4,
    //    deterministic greedy argmax tokens even for T > 0, zero sync between draft and verify!)
    if (dflash2_draft_body_batch(*this, B_slots, vt, h_lanes, h_ctx_lens, h_anchors, d_tok_ids)) {
        CUDA_CHECK(cudaMemcpyAsync(h_io->draft_blk, d_tok_ids, (size_t)T_tot * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    } else {
        for (int b = 0; b < B_slots; ++b) {
            int lane = h_lanes[b];
            bind_slot(h_slots[b]);
            h_io->batch_in[b].pos        = h_pos[b];
            h_io->batch_in[b].df_ctx_len = h_ctx_lens[b];
            h_io->batch_in[b].anchor     = h_anchors[b];
            CUDA_CHECK(cudaMemcpyAsync(d_step_in, &h_io->batch_in[b], sizeof(StepIn), cudaMemcpyHostToDevice, stream));
            if (embed_on_demand) cpu_df_embed_anchor_to_device(h_anchors[b]);
            cudaGraphExec_t g_df = ensure_df_draft_graph(lane);
            if (g_df) CUDA_CHECK(cudaGraphLaunch(g_df, stream));
            else      dflash2_draft_body(d_df_ctx_len, 0);
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids + (size_t)b * vt, d_df_block, (size_t)vt * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_io->draft_blk + (size_t)b * vt, d_df_block, (size_t)vt * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
            if (embed_on_demand) CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }

    // 3. Build flat [T_tot] per-token slot/pos/kv_base arrays + [B_slots] unique slot IDs (pinned for async H2D)
    int h_flat_slots_stk[256], h_flat_pos_stk[256], h_flat_kv_base_stk[256], h_flat_mrope_delta_stk[256];
    int* h_flat_slots       = (h_io != nullptr) ? h_io->batch_flat_slots       : h_flat_slots_stk;
    int* h_flat_pos         = (h_io != nullptr) ? h_io->batch_flat_pos         : h_flat_pos_stk;
    int* h_flat_kv_base     = (h_io != nullptr) ? h_io->batch_flat_kv_base     : h_flat_kv_base_stk;
    int* h_flat_mrope_delta = (h_io != nullptr) ? h_io->batch_flat_mrope_delta : h_flat_mrope_delta_stk;
    const int* h_slots_src = h_slots;
    if (h_io != nullptr && B_slots <= MAX_BATCH_SLOTS) {
        std::memcpy(h_io->batch_slot_ids, h_slots, (size_t)B_slots * sizeof(int));
        h_slots_src = h_io->batch_slot_ids;
    }
    for (int b = 0; b < B_slots; ++b) {
        int sl = h_slots[b];
        int kvb = sl * slot_max_seq;
        int md = (sl >= 0 && sl < MAX_BATCH_SLOTS) ? slot_mrope_delta[sl] : 0;
        for (int k = 0; k < vt; ++k) {
            int idx = b * vt + k;
            h_flat_slots[idx]       = sl;
            h_flat_pos[idx]         = h_pos[b] + k;
            h_flat_kv_base[idx]     = kvb;
            h_flat_mrope_delta[idx] = md;
        }
    }

    // 4. Sampling mode already computed above (any_sample, all_gpu_top32)

    // 5. ONE Batched Target Verify Forward Pass over all T_tot = B_slots * vt tokens!
    //    Capture/replay via per-(B_slots, vt, lm_topk32) CUDA Graph when safe (ZAKO_VERIFY_CUDAGRAPH).
    const bool use_verify_cg = can_use_batch_verify_cudagraph(B_slots, vt, any_sample, all_gpu_top32);
    cudaGraphExec_t g_verify_fwd = nullptr;
    if (use_verify_cg) {
        g_verify_fwd = ensure_batch_verify_fwd_graph(B_slots, vt, /*lm_topk32=*/any_sample);
    }
    CUDA_CHECK(cudaMemcpyAsync(d_batch_slots,       h_flat_slots,       (size_t)T_tot * sizeof(int),   cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_batch_pos,         h_flat_pos,         (size_t)T_tot * sizeof(int),   cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_batch_kv_base,     h_flat_kv_base,     (size_t)T_tot * sizeof(int),   cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_batch_mrope_delta, h_flat_mrope_delta, (size_t)T_tot * sizeof(int),   cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_batch_slot_ids,    h_slots_src,        (size_t)B_slots * sizeof(int), cudaMemcpyHostToDevice, stream));

    batch_verify_vt = vt;
    if (!any_sample) {
        if (g_verify_fwd != nullptr) {
            CUDA_CHECK(cudaGraphLaunch(g_verify_fwd, stream));
        } else {
            forward_target_body(T_tot, /*is_verify=*/true, /*use_sparse=*/false, nullptr, 0,
                                /*run_lm_head=*/true, /*is_multi_slot=*/true);
        }
        CUDA_CHECK(cudaMemcpyAsync(h_io->verify_ids, d_out_ids, (size_t)T_tot * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else if (all_gpu_top32) {
        if (g_verify_fwd != nullptr) {
            CUDA_CHECK(cudaGraphLaunch(g_verify_fwd, stream));
        } else {
            forward_target_body(T_tot, /*is_verify=*/true, /*use_sparse=*/false, nullptr, 0,
                                /*run_lm_head=*/true, /*is_multi_slot=*/true,
                                nullptr, nullptr, nullptr, 0, NUM_LAYERS, /*lm_topk32=*/true);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        forward_target_body(T_tot, /*is_verify=*/true, /*use_sparse=*/false, nullptr, 0,
                            /*run_lm_head=*/false, /*is_multi_slot=*/true);
        compute_output_hc_hidden(d_normed, T_tot, d_q8_2048);
        if (h_logits_scratch.size() < (size_t)T_tot * (size_t)VOCAB_SIZE) {
            h_logits_scratch.resize((size_t)T_tot * (size_t)VOCAB_SIZE);
        }
        compute_full_lm_logits(T_tot, h_logits_scratch.data());
    }
    batch_verify_vt = 1;

    // 6. Per-slot greedy / lossless Dirac-delta Leviathan rejection + apply_think_budget
    //    (draft tokens are always deterministic argmax; T > 0 target verification performs lossless rejection sampling!)
    auto verify_slot_cpu = [&](int b) {
        const int lim = std::min(vt, h_max_acc[b]);
        const SamplingParams& sp = *h_sps[b];
        auto& rng = *h_rngs[b];
        auto& gc  = *h_gen_counts[b];
        auto& rs  = *h_recent_sets[b];
        bool& in_th = *h_in_think[b];
        int& th_gen = *h_think_gen[b];
        const auto& stops = *h_stops[b];
        int64_t* out_b = h_out_toks + (size_t)b * 8;
        int n_acc = 0;

        for (int k = 0; k < lim; ++k) {
            const int idx = b * vt + k;
            const int64_t next_draft = (k + 1 < lim) ? h_io->draft_blk[idx + 1] : -1;
            int64_t tok = 0;
            bool accepted = false;
            const bool need_s = sp.needs_sampling(in_th);
            if (!any_sample) {
                tok = h_io->verify_ids[idx];
                accepted = (next_draft >= 0 && tok == next_draft);
            } else if (all_gpu_top32) {
                const float* tv = h_io->lm_top32_v + (size_t)idx * 32;
                const int32_t* ti = h_io->lm_top32_i + (size_t)idx * 32;
                if (need_s) {
                    auto res = sample_from_topk(tv, ti, 32, gc, rs, sp, rng, next_draft, in_th);
                    tok = res.first; accepted = res.second;
                } else {
                    int best_j = 0;
                    for (int j = 1; j < 32; ++j) if (tv[j] > tv[best_j]) best_j = j;
                    tok = (int64_t)ti[best_j];
                    accepted = (next_draft >= 0 && tok == next_draft);
                }
            } else {
                float* lv = h_logits_scratch.data() + (size_t)idx * (size_t)VOCAB_SIZE;
                if (need_s) {
                    auto res = sample_from_full_logits(lv, VOCAB_SIZE, gc, rs, sp, rng, next_draft, in_th);
                    tok = res.first; accepted = res.second;
                } else {
                    int best_j = 0;
                    for (int j = 1; j < VOCAB_SIZE; ++j) if (lv[j] > lv[best_j]) best_j = j;
                    tok = (int64_t)best_j;
                    accepted = (next_draft >= 0 && tok == next_draft);
                }
            }
            const bool forced_end = sp.apply_think_budget(in_th, th_gen, tok);
            out_b[k] = tok;
            gc[tok]++;
            rs.insert(tok);
            n_acc = k + 1;
            bool hit_stop = false;
            for (auto st : stops) if (tok == st) { hit_stop = true; break; }
            if (hit_stop || forced_end || !accepted) break;
        }
        if (n_acc < 1) n_acc = 1;
        h_out_n_acc[b] = n_acc;
    };

    if (any_sample && !all_gpu_top32 && B_slots > 1) {
        std::vector<std::future<void>> futs;
        futs.reserve(B_slots);
        for (int b = 0; b < B_slots; ++b) {
            futs.push_back(std::async(std::launch::async, [&, b]() { verify_slot_cpu(b); }));
        }
        for (auto& f : futs) f.get();
    } else {
        for (int b = 0; b < B_slots; ++b) verify_slot_cpu(b);
    }

    // 7. Batched GDN + PLE + DFlash2 state commit (exact accepted prefix per slot!)
    commit_verify_state_batch(B_slots, vt, h_slots, h_pos, h_out_n_acc);
    return true;
}

inline size_t Qwen4IQEngine::kv_token_bytes_per_layer() const {
    if (kv_mode == 0) return 2ULL * 256ULL * sizeof(__nv_bfloat16);
    if (kv_mode == 1) return 2ULL * 256ULL * sizeof(int8_t);
    if (kv_mode == 4) return 2ULL * 132ULL;
    if (kv_mode == 5) return 2ULL * 100ULL;
    return 2ULL * 128ULL * sizeof(uint8_t);
}

inline bool Qwen4IQEngine::serial_prefix_ready() const {
    // The batch page pool can exist while forward_target_body uses lane zero's contiguous KV.
    return cur_paged_slot == -1 && cur_kv_base == 0 && cur_bound_lane == 0 &&
           (!use_gdn_state_bf16 || (d_gdn_state_bf16_ptrs && d_gdn_commit_desc));
}

inline bool Qwen4IQEngine::qsa_prefill_sparse(int tokens) const {
    const bool opt_in = qsa_slot_prefill_opt_in();
    if (!opt_in || d_kv_page_table != nullptr || idx_slot_cfg.groups == 0) return false;
    if (cur_kv_base < 0) return false;
    if (cur_kv_base != 0) {
        // Nonzero bases are single-request slot windows on an exact boundary.
        if (slot_max_seq <= 0 || max_slots <= 1) return false;
        if ((cur_kv_base % slot_max_seq) != 0) return false;
        const int s = cur_kv_base / slot_max_seq;
        if (s <= 0 || s >= max_slots) return false;
        if ((long long)cur_kv_base + (long long)slot_max_seq > (long long)max_seq) return false;
    }
    return qsa_prefill_sparse_active(opt_in, true, tokens);
}

inline size_t Qwen4IQEngine::prefix_snapshot_bytes(int pos, int df_len, bool include_idx, PrefixLayout layout) const {
    size_t b = sizeof(PrefixCacheEntry) + (size_t)pos * sizeof(int64_t);
    b += 9ULL * HC_DIM * sizeof(uint16_t);
    const bool serial = layout == PrefixLayout::SerialContiguous;
    const bool paged = !serial && d_kv_page_table != nullptr;
    b += prefix_gdn_state_shape_bytes(prefix_gdn_exact_fp32(serial, paged));
    b += 30ULL * 3ULL * GDN_QKV_DIM * sizeof(float);
    for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
        b += (size_t)pos * (kv_token_bytes_for(q, true) + kv_token_bytes_for(q, false));
        b += (size_t)pos * (kv_scale_elems_for(q, true) + kv_scale_elems_for(q, false)) * sizeof(uint16_t);
    }
    if (include_idx) {
        b += (size_t)NUM_QSA_LAYERS * 3ULL * 128ULL * sizeof(uint16_t);
        size_t n_grp = (size_t)((pos + 3) / 4);
        b += (size_t)NUM_QSA_LAYERS * n_grp * (128ULL + sizeof(float));
    }
    if (has_dflash && df_len > 0) {
        size_t df_s = (size_t)std::min(df_len, DF_SLIDING_WIN);
        b += (size_t)DF_NUM_LAYERS * 2ULL * df_s * 2ULL * 128ULL * sizeof(uint16_t);
    }
    b += (size_t)HIDDEN_SIZE * sizeof(uint16_t);
    b += (size_t)(HIDDEN_SIZE / 32) * sizeof(block_q8_1);
    return b;
}

inline size_t Qwen4IQEngine::prefix_cache_max_bytes() {
    size_t mb = PREFIX_CACHE_MAX_BYTES >> 20; // Default 4096 MiB
    if (const char* env = std::getenv("ZAKO_PREFIX_CACHE_MB")) {
        long v = std::atol(env);
        if (v >= 128 && v <= 32768) mb = (size_t)v;
    }
    return mb << 20;
}

inline size_t Qwen4IQEngine::prefix_cache_max_slots() {
    size_t slots = 32;
    if (const char* env = std::getenv("ZAKO_PREFIX_CACHE_SESSIONS")) {
        long v = std::atol(env);
        if (v >= 1 && v <= 256) slots = (size_t)v;
    }
    return slots;
}

inline int Qwen4IQEngine::gdn_checkpoint_interval() {
    int iv = 4096;
    if (const char* env = std::getenv("ZAKO_GDN_CHECKPOINT_INTERVAL")) {
        int v = std::atoi(env);
        if (v <= 0) return 0;
        if (v >= KV_PAGE_TOKENS && v <= 65536) {
            iv = (v / KV_PAGE_TOKENS) * KV_PAGE_TOKENS;
        }
    }
    return iv;
}

inline void Qwen4IQEngine::quantize_gdn_f32_to_q8(const float* src, int8_t* dst_q8, float* dst_sc, size_t n_rows) {
    for (size_t r = 0; r < n_rows; ++r) {
        gdn_quantize_row_f32_to_q8(src + r * 128ULL, dst_q8 + r * 128ULL, dst_sc + r);
    }
}

inline void Qwen4IQEngine::dequantize_gdn_q8_to_f32(const int8_t* src_q8, const float* src_sc, float* dst, size_t n_rows) {
    for (size_t r = 0; r < n_rows; ++r) {
        gdn_dequantize_row_q8_to_f32(src_q8 + r * 128ULL, src_sc[r], dst + r * 128ULL);
    }
}

inline int Qwen4IQEngine::find_best_prefix_cache(const std::vector<int64_t>& ids, PrefixLayout layout) const {
    int N = (int)ids.size();
    int best_idx = -1;
    int best_len = 0;
    const int ckpt_iv = gdn_checkpoint_interval();
    const int interval = layout == PrefixLayout::SerialContiguous ? ckpt_iv : 0;
    // Dense contiguous batch FP4 KV: a partial snapshot is resumable only at a
    // cold-prefill chunk boundary (see prefix_partial_batch_reuse_safe).
    const bool dense_batch_fp4 = layout == PrefixLayout::BatchSlot && d_kv_page_table == nullptr &&
                                 kv_mode == 3 && !qsa_slot_prefill_opt_in();
    for (int i = 0; i < (int)prefix_cache_pool.size(); ++i) {
        const auto& e = prefix_cache_pool[i];
        int P = (int)e.tokens.size();
        if (!e.valid || e.layout != layout || P == 0 || P > N || P <= best_len) continue;
        if (P == N && !e.has_next_tok) continue;
        if (dense_batch_fp4 && !prefix_partial_batch_reuse_safe(P, N, pf_chunk, ckpt_iv)) continue;
        if (layout == PrefixLayout::SerialContiguous) {
            // Prompt length sets the DFlash window. Reuse only the same cold prefill split.
            if (e.source_total != N || e.checkpoint_interval != interval || e.prefill_chunk != pf_chunk) continue;
            if (P < N && (e.has_next_tok || interval <= 0 || P != ((N - 1) / interval) * interval)) continue;
        }
        bool match = true;
        for (int j = 0; j < P; ++j) {
            if (e.tokens[j] != ids[j]) { match = false; break; }
        }
        if (match) {
            best_len = P;
            best_idx = i;
        }
    }
    return best_idx;
}

inline void Qwen4IQEngine::save_prefix_cache_slot(
    PrefixLayout layout,
    int slot,
    const std::vector<int64_t>& ids,
    int64_t next_tok,
    bool has_next_tok,
    bool save_dflash,
    int matched_idx,
    int source_total
) {
    const int P = (int)ids.size();
    const bool serial = layout == PrefixLayout::SerialContiguous;
    const int interval = serial ? gdn_checkpoint_interval() : 0;
    if (serial && (slot != 0 || !serial_prefix_ready() || cur_pos != P ||
                   (has_next_tok ? source_total != P : source_total <= P) ||
                   (has_dflash && (!save_dflash || df_ctx_len != P)))) return;
    const bool use_paged = !serial && d_kv_page_table != nullptr;
    // Index snapshots are per request: slot 0 keeps the legacy full window, other
    // requests join only when the slot-prefill path is opted in.
    const bool include_idx = !use_paged && (slot == 0 || qsa_slot_prefill_opt_in());
    const bool do_df = (save_dflash && has_dflash);
    const int saved_df_len = do_df ? df_ctx_len : 0;
    const size_t need = prefix_snapshot_bytes(P, saved_df_len, include_idx, layout);
    const size_t budget = prefix_cache_max_bytes();
    const size_t max_entries = prefix_cache_max_slots();
    if (P < 64 || need > budget) return;

    // Identical tokens can represent a final prompt or checkpoints from different prefill splits.
    int exact_idx = -1;
    for (int i = 0; i < (int)prefix_cache_pool.size(); ++i) {
        const auto& e = prefix_cache_pool[i];
        if (serial && (e.source_total != source_total || e.has_next_tok != has_next_tok ||
                       e.checkpoint_interval != interval || e.prefill_chunk != pf_chunk)) continue;
        if (e.valid && e.layout == layout && (int)e.tokens.size() == P && e.tokens == ids) {
            exact_idx = i;
            break;
        }
    }
    if (exact_idx >= 0) {
        auto& e = prefix_cache_pool[exact_idx];
        if ((!has_next_tok || e.has_next_tok) && (!do_df || e.has_dflash_saved)) {
            e.last_used = ++prefix_cache_lru_clock;
            return;
        }
    }

    auto total_bytes = [&]() {
        size_t s = 0;
        for (const auto& e : prefix_cache_pool) if (e.valid) s += e.bytes;
        return s;
    };
    auto evict_for = [&](size_t add_bytes, int keep_i, size_t max_after) {
        while ((total_bytes() + add_bytes > budget || prefix_cache_pool.size() > max_after) &&
               !prefix_cache_pool.empty()) {
            int victim = -1;
            uint64_t oldest = UINT64_MAX;
            for (int i = 0; i < (int)prefix_cache_pool.size(); ++i) {
                if (i == keep_i) continue;
                if (prefix_cache_pool[i].last_used < oldest) {
                    oldest = prefix_cache_pool[i].last_used;
                    victim = i;
                }
            }
            if (victim < 0) break;
            qsa_index_snapshot_clear(&prefix_cache_pool[victim].idx); // evicted snapshot never resurrects
            prefix_cache_pool[victim].idx_generation = 0;
            prefix_cache_pool.erase(prefix_cache_pool.begin() + victim);
            if (keep_i > victim) keep_i--;
        }
    };

    int target_idx = -1;
    if (exact_idx >= 0) {
        size_t delta = need > prefix_cache_pool[exact_idx].bytes ? (need - prefix_cache_pool[exact_idx].bytes) : 0;
        uint64_t stamp = prefix_cache_pool[exact_idx].last_used;
        evict_for(delta, exact_idx, max_entries);
        for (int i = 0; i < (int)prefix_cache_pool.size(); ++i) {
            if (prefix_cache_pool[i].last_used == stamp) { target_idx = i; break; }
        }
    } else {
        bool in_place = (has_next_tok && matched_idx >= 0 && matched_idx < (int)prefix_cache_pool.size() &&
                         prefix_cache_pool[matched_idx].valid && prefix_cache_pool[matched_idx].layout == layout &&
                         !prefix_cache_pool[matched_idx].is_base);
        if (in_place) {
            size_t delta = need > prefix_cache_pool[matched_idx].bytes ? (need - prefix_cache_pool[matched_idx].bytes) : 0;
            uint64_t stamp = prefix_cache_pool[matched_idx].last_used;
            evict_for(delta, matched_idx, max_entries);
            for (int i = 0; i < (int)prefix_cache_pool.size(); ++i) {
                if (prefix_cache_pool[i].last_used == stamp) { target_idx = i; break; }
            }
        }
        if (target_idx < 0) {
            evict_for(need, matched_idx, max_entries > 0 ? max_entries - 1 : 0);
            prefix_cache_pool.emplace_back();
            target_idx = (int)prefix_cache_pool.size() - 1;
            // Interval checkpoints (!has_next_tok) and fresh bases stay base so branches don't clobber them
            prefix_cache_pool[target_idx].is_base = (!has_next_tok || matched_idx < 0);
        }
    }

    const int saved_kv_base = cur_kv_base;
    const int saved_paged_slot = cur_paged_slot;
    if (!serial) bind_slot(slot);

    PrefixCacheEntry& c = prefix_cache_pool[target_idx];
    c.layout = layout;
    c.source_total = source_total;
    c.checkpoint_interval = interval;
    c.prefill_chunk = pf_chunk;
    c.last_used = ++prefix_cache_lru_clock;
    c.valid = false;
    c.has_next_tok = has_next_tok;
    c.has_dflash_saved = do_df;
    c.tokens = ids;
    c.next_tok = next_tok;
    c.pos = P;
    c.df_ctx_len_saved = saved_df_len;
    c.bytes = need;
    c.idx_generation = 0;
    qsa_index_snapshot_clear(&c.idx); // a replacement never inherits the old window

    CUDA_CHECK(cudaMemcpyAsync(c.ple_prev, d_ple_prev, 2 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    c.ple_conv.resize(9ULL * HC_DIM);
    CUDA_CHECK(cudaMemcpyAsync(c.ple_conv.data(), d_ple_conv_state, c.ple_conv.size() * 2, cudaMemcpyDeviceToHost, stream));

    constexpr size_t gdn_rows_l = 32ULL * 128ULL;
    constexpr size_t gdn_l = gdn_rows_l * 128ULL;
    constexpr size_t conv_l = 3ULL * GDN_QKV_DIM;
    const bool exact_gdn = prefix_gdn_exact_fp32(serial, use_paged);
    if (exact_gdn) {
        c.gdn_state_fp32.resize(30ULL * gdn_l);
        c.gdn_state_q8.clear();
        c.gdn_state_sc.clear();
    } else {
        c.gdn_state_q8.resize(30ULL * gdn_l);
        c.gdn_state_sc.resize(30ULL * gdn_rows_l);
        c.gdn_state_fp32.clear();
    }
    c.gdn_conv.resize(30ULL * conv_l);
    std::vector<float> gdn_layer_tmp(exact_gdn ? 0 : gdn_l);
    for (int i = 0; i < 30; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(c.gdn_conv.data() + i * conv_l, d_gdn_conv_state[i], conv_l * sizeof(float), cudaMemcpyDeviceToHost, stream));
        if (exact_gdn) {
            CUDA_CHECK(cudaMemcpyAsync(c.gdn_state_fp32.data() + i * gdn_l, d_gdn_state[i], gdn_l * sizeof(float), cudaMemcpyDeviceToHost, stream));
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(gdn_layer_tmp.data(), d_gdn_state[i], gdn_l * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        quantize_gdn_f32_to_q8(
            gdn_layer_tmp.data(),
            c.gdn_state_q8.data() + i * gdn_l,
            c.gdn_state_sc.data() + i * gdn_rows_l,
            gdn_rows_l
        );
    }

    size_t total_k_bytes = 0, total_v_bytes = 0, total_ks_elems = 0, total_vs_elems = 0;
    for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
        total_k_bytes  += (size_t)P * kv_token_bytes_for(q, true);
        total_v_bytes  += (size_t)P * kv_token_bytes_for(q, false);
        total_ks_elems += (size_t)P * kv_scale_elems_for(q, true);
        total_vs_elems += (size_t)P * kv_scale_elems_for(q, false);
    }
    c.k_cache.resize(total_k_bytes);
    c.v_cache.resize(total_v_bytes);
    c.k_scales.resize(total_ks_elems);
    c.v_scales.resize(total_vs_elems);

    if (use_paged) {
        const int32_t* pt_row = kv_pool.slot_page_table_row(slot);
        const int n_pages = kv_pages_needed_for(P);
        size_t k_off = 0, v_off = 0, ks_off = 0, vs_off = 0;
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            const size_t k_tb = kv_token_bytes_for(q, true);
            const size_t v_tb = kv_token_bytes_for(q, false);
            const size_t ks_te = kv_scale_elems_for(q, true);
            const size_t vs_te = kv_scale_elems_for(q, false);
            for (int pg = 0; pg < n_pages; ++pg) {
                const int32_t phys = pt_row ? pt_row[pg] : -1;
                if (phys < 0 || phys >= kMaxPhysPages) {
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    prefix_cache_pool.erase(prefix_cache_pool.begin() + target_idx);
                    cur_kv_base = saved_kv_base;
                    cur_paged_slot = saved_paged_slot;
                    return;
                }
                const int tok_in_pg = std::min(KV_PAGE_TOKENS, P - pg * KV_PAGE_TOKENS);
                CUDA_CHECK(cudaMemcpyAsync(c.k_cache.data() + k_off + (size_t)pg * KV_PAGE_TOKENS * k_tb, h_k_page_ptrs[q][phys], (size_t)tok_in_pg * k_tb, cudaMemcpyDefault, stream));
                CUDA_CHECK(cudaMemcpyAsync(c.v_cache.data() + v_off + (size_t)pg * KV_PAGE_TOKENS * v_tb, h_v_page_ptrs[q][phys], (size_t)tok_in_pg * v_tb, cudaMemcpyDefault, stream));
                if (ks_te > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(c.k_scales.data() + ks_off + (size_t)pg * KV_PAGE_TOKENS * ks_te, h_ks_page_ptrs[q][phys], (size_t)tok_in_pg * ks_te * 2, cudaMemcpyDefault, stream));
                }
                if (vs_te > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(c.v_scales.data() + vs_off + (size_t)pg * KV_PAGE_TOKENS * vs_te, h_vs_page_ptrs[q][phys], (size_t)tok_in_pg * vs_te * 2, cudaMemcpyDefault, stream));
                }
            }
            k_off  += (size_t)P * k_tb;
            v_off  += (size_t)P * v_tb;
            ks_off += (size_t)P * ks_te;
            vs_off += (size_t)P * vs_te;
        }
        qsa_index_snapshot_clear(&c.idx);
    } else {
        const size_t n_grp = include_idx ? (size_t)((P + 3) / 4) : 0ULL;
        QsaIndexRef idx_refs[NUM_QSA_LAYERS];
        bool idx_refs_ok = include_idx;
        if (include_idx) {
            for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
                QsaSlotView v;
                if (idx_slot_view(q, slot, &v)) {
                    idx_refs[q] = {v.k_grp, v.k_sc, v.tail, v.groups};
                } else if (slot == 0) {
                    idx_refs[q] = {d_idx_k_grp[q], d_idx_k_sc[q], d_idx_tail[q], (size_t)max_groups};
                } else {
                    idx_refs_ok = false;
                    break;
                }
            }
            if (idx_refs_ok) {
                c.idx_generation = ++prefix_cache_generation_clock;
                if (!qsa_index_snapshot_prepare(&c.idx, NUM_QSA_LAYERS, (int)n_grp, slot, c.idx_generation)) {
                    idx_refs_ok = false;
                    c.idx_generation = 0;
                }
            }
        }
        if (!idx_refs_ok) {
            qsa_index_snapshot_clear(&c.idx);
            c.idx_generation = 0;
        }
        size_t k_off = 0, v_off = 0, ks_off = 0, vs_off = 0;
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            const size_t k_tb = kv_token_bytes_for(q, true);
            const size_t v_tb = kv_token_bytes_for(q, false);
            const size_t ks_te = kv_scale_elems_for(q, true);
            const size_t vs_te = kv_scale_elems_for(q, false);
            const uint8_t* k_src = static_cast<const uint8_t*>(d_k_cache[q]) + (size_t)cur_kv_base * k_tb;
            const uint8_t* v_src = static_cast<const uint8_t*>(d_v_cache[q]) + (size_t)cur_kv_base * v_tb;
            CUDA_CHECK(cudaMemcpyAsync(c.k_cache.data() + k_off, k_src, (size_t)P * k_tb, cudaMemcpyDefault, stream));
            CUDA_CHECK(cudaMemcpyAsync(c.v_cache.data() + v_off, v_src, (size_t)P * v_tb, cudaMemcpyDefault, stream));
            if (ks_te > 0) {
                CUDA_CHECK(cudaMemcpyAsync(c.k_scales.data() + ks_off, d_k_scales[q] + (size_t)cur_kv_base * ks_te, (size_t)P * ks_te * 2, cudaMemcpyDefault, stream));
            }
            if (vs_te > 0) {
                CUDA_CHECK(cudaMemcpyAsync(c.v_scales.data() + vs_off, d_v_scales[q] + (size_t)cur_kv_base * vs_te, (size_t)P * vs_te * 2, cudaMemcpyDefault, stream));
            }
            k_off  += (size_t)P * k_tb;
            v_off  += (size_t)P * v_tb;
            ks_off += (size_t)P * ks_te;
            vs_off += (size_t)P * vs_te;
            if (idx_refs_ok) {
                CUDA_CHECK(cudaMemcpyAsync(c.idx.idx_tail.data() + q * 3ULL * 128ULL, idx_refs[q].tail, 3ULL * 128ULL * 2, cudaMemcpyDeviceToHost, stream));
                if (n_grp > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(c.idx.idx_k_grp.data() + q * n_grp * 128ULL, idx_refs[q].k_grp, n_grp * 128ULL, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(c.idx.idx_k_sc.data() + q * n_grp, idx_refs[q].k_sc, n_grp * sizeof(float), cudaMemcpyDeviceToHost, stream));
                }
            }
        }
        if (idx_refs_ok) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (!qsa_index_snapshot_seal(&c.idx)) {
                qsa_index_snapshot_clear(&c.idx);
                c.idx_generation = 0;
            }
        }
    }

    if (do_df) {
        size_t df_s = (size_t)std::min(saved_df_len, DF_SLIDING_WIN);
        size_t df_e = df_s * 2ULL * 128ULL;
        c.df_k.resize((size_t)DF_NUM_LAYERS * df_e);
        c.df_v.resize((size_t)DF_NUM_LAYERS * df_e);
        if (df_e > 0) {
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                CUDA_CHECK(cudaMemcpyAsync(c.df_k.data() + l * df_e, d_df_k_cache[l], df_e * 2, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(c.df_v.data() + l * df_e, d_df_v_cache[l], df_e * 2, cudaMemcpyDeviceToHost, stream));
            }
        }
    } else {
        c.df_k.clear();
        c.df_v.clear();
    }

    if (has_next_tok) {
        c.last_mixed.resize(HIDDEN_SIZE);
        c.last_q8_2048.resize(HIDDEN_SIZE / 32);
        CUDA_CHECK(cudaMemcpyAsync(c.last_mixed.data(), d_mixed, HIDDEN_SIZE * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(c.last_q8_2048.data(), d_q8_2048, (HIDDEN_SIZE / 32) * sizeof(block_q8_1), cudaMemcpyDeviceToHost, stream));
    } else {
        c.last_mixed.clear();
        c.last_q8_2048.clear();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    c.valid = true;

    cur_kv_base = saved_kv_base;
    cur_paged_slot = saved_paged_slot;
}

inline bool Qwen4IQEngine::restore_prefix_cache_slot(PrefixLayout layout, int slot, int idx, bool restore_dflash) {
    if (idx < 0 || idx >= (int)prefix_cache_pool.size()) return false;
    PrefixCacheEntry& c = prefix_cache_pool[idx];
    if (!c.valid || c.layout != layout) return false;
    const int P = c.pos;
    const bool serial = layout == PrefixLayout::SerialContiguous;
    const bool use_paged = !serial && d_kv_page_table != nullptr;
    size_t total_k_bytes = 0, total_v_bytes = 0, total_ks_elems = 0, total_vs_elems = 0;
    for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
        total_k_bytes  += (size_t)P * kv_token_bytes_for(q, true);
        total_v_bytes  += (size_t)P * kv_token_bytes_for(q, false);
        total_ks_elems += (size_t)P * kv_scale_elems_for(q, true);
        total_vs_elems += (size_t)P * kv_scale_elems_for(q, false);
    }
    if (P < 64 || P > max_seq || P != (int)c.tokens.size()) return false;
    if (serial && (slot != 0 || !serial_prefix_ready())) return false;
    constexpr size_t gdn_rows_l = 32ULL * 128ULL;
    constexpr size_t gdn_l = gdn_rows_l * 128ULL;
    constexpr size_t conv_l = 3ULL * GDN_QKV_DIM;
    const bool exact_gdn = prefix_gdn_exact_fp32(serial, use_paged);
    // Resolve the destination request window and validate the index snapshot
    // before any GDN/KV state is mutated. A rejected snapshot is dropped so it
    // can never be retried as stale bytes.
    const size_t expected_groups = (size_t)((P + 3) / 4);
    QsaIndexRef idx_refs[NUM_QSA_LAYERS];
    bool restore_idx = false;
    if (!use_paged) {
        // Legacy dense batch saves no index outside slot 0, so restoring into
        // slot 0 must not require one; serial and opt-in paths still do.
        const bool idx_required = serial || qsa_slot_prefill_opt_in();
        if (idx_required || c.idx.valid) {
            bool refs_ok = true;
            for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
                QsaSlotView v;
                if (idx_slot_view(q, slot, &v)) {
                    idx_refs[q] = {v.k_grp, v.k_sc, v.tail, v.groups};
                } else if (slot == 0) {
                    idx_refs[q] = {d_idx_k_grp[q], d_idx_k_sc[q], d_idx_tail[q], (size_t)max_groups};
                } else {
                    refs_ok = false;
                    break;
                }
            }
            restore_idx = refs_ok && c.idx_generation != 0 &&
                          qsa_index_snapshot_validate(c.idx, idx_refs, NUM_QSA_LAYERS,
                                                      (int)expected_groups, c.idx_generation);
            if (!restore_idx) {
                qsa_index_snapshot_clear(&c.idx);
                c.idx_generation = 0;
                return false; // required or present index hit cold-falls-back
            }
        }
    }
    // Validate the cached representation before touching device state.
    if (c.gdn_conv.size() != 30ULL * conv_l) return false;
    if (exact_gdn) {
        if (c.gdn_state_fp32.size() != 30ULL * gdn_l) return false;
    } else if (c.gdn_state_q8.size() != 30ULL * gdn_l ||
               c.gdn_state_sc.size() != 30ULL * gdn_rows_l) {
        return false;
    }
    if (c.k_cache.size() != total_k_bytes || c.v_cache.size() != total_v_bytes ||
        c.k_scales.size() != total_ks_elems || c.v_scales.size() != total_vs_elems) return false;
    if (serial) {
        if (c.ple_conv.size() != 9ULL * HC_DIM) return false;
        if (c.has_next_tok && (c.last_mixed.size() != HIDDEN_SIZE || c.last_q8_2048.size() != HIDDEN_SIZE / 32)) return false;
        const size_t df_e = (size_t)DF_NUM_LAYERS * std::min(P, DF_SLIDING_WIN) * 2ULL * 128ULL;
        if (has_dflash && (!restore_dflash || !c.has_dflash_saved || c.df_ctx_len_saved != P ||
                           c.df_k.size() != df_e || c.df_v.size() != df_e)) return false;
    }
    c.last_used = ++prefix_cache_lru_clock;

    if (use_paged) {
        release_slot_kv_pages(slot);
        if (!ensure_slot_kv_pages(slot, P + 1)) {
            return false;
        }
    }

    const int saved_kv_base = cur_kv_base;
    const int saved_paged_slot = cur_paged_slot;
    if (!serial) bind_slot(slot);
    CUDA_CHECK(replayssm_ring.reset_slot(cur_bound_lane, stream));
    if (!use_paged && slot == 0) {
        cur_pos = P;
        spec_guard.reset(P);
    }

    CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, c.ple_prev, 2 * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_state, c.ple_conv.data(), c.ple_conv.size() * 2, cudaMemcpyHostToDevice, stream));

    std::vector<float> gdn_layer_tmp(exact_gdn ? 0 : gdn_l);
    for (int i = 0; i < 30; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(d_gdn_conv_state[i], c.gdn_conv.data() + i * conv_l, conv_l * sizeof(float), cudaMemcpyHostToDevice, stream));
        if (exact_gdn) {
            CUDA_CHECK(cudaMemcpyAsync(d_gdn_state[i], c.gdn_state_fp32.data() + i * gdn_l, gdn_l * sizeof(float), cudaMemcpyHostToDevice, stream));
            continue;
        }
        dequantize_gdn_q8_to_f32(
            c.gdn_state_q8.data() + i * gdn_l,
            c.gdn_state_sc.data() + i * gdn_rows_l,
            gdn_layer_tmp.data(),
            gdn_rows_l
        );
        CUDA_CHECK(cudaMemcpyAsync(d_gdn_state[i], gdn_layer_tmp.data(), gdn_l * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    if (use_gdn_state_bf16 && d_gdn_state_bf16_ptrs && cur_bound_lane >= 0 && cur_bound_lane < MAX_BATCH_SLOTS) {
        k_gdn_sync_fp32_to_bf16_slot<<<dim3(256, 30), 256, 0, stream>>>(d_gdn_commit_desc, d_gdn_state_bf16_ptrs, cur_bound_lane);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        slot_gdn_bf16_dirty[cur_bound_lane] = false;
        slot_gdn_fp32_dirty[cur_bound_lane] = false;
    }

    if (use_paged) {
        const int32_t* pt_row = kv_pool.slot_page_table_row(slot);
        const int n_pages = kv_pages_needed_for(P);
        size_t k_off = 0, v_off = 0, ks_off = 0, vs_off = 0;
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            const size_t k_tb = kv_token_bytes_for(q, true);
            const size_t v_tb = kv_token_bytes_for(q, false);
            const size_t ks_te = kv_scale_elems_for(q, true);
            const size_t vs_te = kv_scale_elems_for(q, false);
            for (int pg = 0; pg < n_pages; ++pg) {
                const int32_t phys = pt_row ? pt_row[pg] : -1;
                if (phys < 0 || phys >= kMaxPhysPages) {
                    cur_kv_base = saved_kv_base;
                    cur_paged_slot = saved_paged_slot;
                    return false;
                }
                const int tok_in_pg = std::min(KV_PAGE_TOKENS, P - pg * KV_PAGE_TOKENS);
                CUDA_CHECK(cudaMemcpyAsync(h_k_page_ptrs[q][phys], c.k_cache.data() + k_off + (size_t)pg * KV_PAGE_TOKENS * k_tb, (size_t)tok_in_pg * k_tb, cudaMemcpyDefault, stream));
                CUDA_CHECK(cudaMemcpyAsync(h_v_page_ptrs[q][phys], c.v_cache.data() + v_off + (size_t)pg * KV_PAGE_TOKENS * v_tb, (size_t)tok_in_pg * v_tb, cudaMemcpyDefault, stream));
                if (ks_te > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(h_ks_page_ptrs[q][phys], c.k_scales.data() + ks_off + (size_t)pg * KV_PAGE_TOKENS * ks_te, (size_t)tok_in_pg * ks_te * 2, cudaMemcpyDefault, stream));
                }
                if (vs_te > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(h_vs_page_ptrs[q][phys], c.v_scales.data() + vs_off + (size_t)pg * KV_PAGE_TOKENS * vs_te, (size_t)tok_in_pg * vs_te * 2, cudaMemcpyDefault, stream));
                }
            }
            k_off  += (size_t)P * k_tb;
            v_off  += (size_t)P * v_tb;
            ks_off += (size_t)P * ks_te;
            vs_off += (size_t)P * vs_te;
        }
    } else {
        const size_t n_grp = (size_t)((P + 3) / 4);
        size_t k_off = 0, v_off = 0, ks_off = 0, vs_off = 0;
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            const size_t k_tb = kv_token_bytes_for(q, true);
            const size_t v_tb = kv_token_bytes_for(q, false);
            const size_t ks_te = kv_scale_elems_for(q, true);
            const size_t vs_te = kv_scale_elems_for(q, false);
            uint8_t* k_dst = static_cast<uint8_t*>(d_k_cache[q]) + (size_t)cur_kv_base * k_tb;
            uint8_t* v_dst = static_cast<uint8_t*>(d_v_cache[q]) + (size_t)cur_kv_base * v_tb;
            CUDA_CHECK(cudaMemcpyAsync(k_dst, c.k_cache.data() + k_off, (size_t)P * k_tb, cudaMemcpyDefault, stream));
            CUDA_CHECK(cudaMemcpyAsync(v_dst, c.v_cache.data() + v_off, (size_t)P * v_tb, cudaMemcpyDefault, stream));
            if (ks_te > 0) {
                CUDA_CHECK(cudaMemcpyAsync(d_k_scales[q] + (size_t)cur_kv_base * ks_te, c.k_scales.data() + ks_off, (size_t)P * ks_te * 2, cudaMemcpyDefault, stream));
            }
            if (vs_te > 0) {
                CUDA_CHECK(cudaMemcpyAsync(d_v_scales[q] + (size_t)cur_kv_base * vs_te, c.v_scales.data() + vs_off, (size_t)P * vs_te * 2, cudaMemcpyDefault, stream));
            }
            k_off  += (size_t)P * k_tb;
            v_off  += (size_t)P * v_tb;
            ks_off += (size_t)P * ks_te;
            vs_off += (size_t)P * vs_te;
            if (restore_idx) {
                CUDA_CHECK(cudaMemcpyAsync(idx_refs[q].tail, c.idx.idx_tail.data() + q * 3ULL * 128ULL, 3ULL * 128ULL * 2, cudaMemcpyHostToDevice, stream));
                if (n_grp > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(idx_refs[q].k_grp, c.idx.idx_k_grp.data() + q * n_grp * 128ULL, n_grp * 128ULL, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(idx_refs[q].k_sc, c.idx.idx_k_sc.data() + q * n_grp, n_grp * sizeof(float), cudaMemcpyHostToDevice, stream));
                }
            }
        }
    }

    if (restore_dflash && has_dflash && c.has_dflash_saved) {
        df_ctx_len = c.df_ctx_len_saved;
        size_t df_s = (size_t)std::min(df_ctx_len, DF_SLIDING_WIN);
        size_t df_e = df_s * 2ULL * 128ULL;
        if (df_e > 0 && c.df_k.size() >= (size_t)DF_NUM_LAYERS * df_e) {
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                CUDA_CHECK(cudaMemcpyAsync(d_df_k_cache[l], c.df_k.data() + l * df_e, df_e * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_df_v_cache[l], c.df_v.data() + l * df_e, df_e * 2, cudaMemcpyHostToDevice, stream));
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &df_ctx_len, sizeof(int), cudaMemcpyHostToDevice, stream));
    } else if (serial) {
        df_ctx_len = 0;
        CUDA_CHECK(cudaMemsetAsync(d_df_ctx_len, 0, sizeof(int), stream));
    }
    if (!serial) {
        int lane = (slot >= 0 && slot < max_slots) ? slot : slot_scheduler.compute_lane(slot);
        if (lane >= 0 && lane < MAX_BATCH_SLOTS) {
            slot_df_valid[lane] = restore_dflash && has_dflash && c.has_dflash_saved;
            slot_df_ctx_len[lane] = slot_df_valid[lane] ? df_ctx_len : 0;
        }
    }

    if (c.last_mixed.size() == HIDDEN_SIZE) {
        CUDA_CHECK(cudaMemcpyAsync(d_mixed, c.last_mixed.data(), HIDDEN_SIZE * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
    }
    if (c.last_q8_2048.size() == (HIDDEN_SIZE / 32)) {
        CUDA_CHECK(cudaMemcpyAsync(d_q8_2048, c.last_q8_2048.data(), (HIDDEN_SIZE / 32) * sizeof(block_q8_1), cudaMemcpyHostToDevice, stream));
    }
    if (!use_paged && slot == 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_out_ids, &c.next_tok, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cur_kv_base = saved_kv_base;
    cur_paged_slot = saved_paged_slot;
    return true;
}
