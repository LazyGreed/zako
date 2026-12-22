#pragma once
// Expert profiler, EWMA/offline hot-cold expert rebalancing, and step latency profiler.

inline void Qwen4IQEngine::enable_expert_profiler() {
    if (!d_exp_hist) {
        vram_alloc(&d_exp_hist, NUM_LAYERS * NUM_EXPERTS * sizeof(uint32_t), "d_exp_hist");
        CUDA_CHECK(cudaMemset(d_exp_hist, 0, NUM_LAYERS * NUM_EXPERTS * sizeof(uint32_t)));
        // Re-capture T=1 graphs with profiler enabled!
        capture_graphs();
    }
}

// Wave 12: Between-turn / post-prefill zero-extra-VRAM Normalized Per-Layer EWMA Dynamic Hot-Expert Residency!
// Swaps hot UVA/NVMe LAMQ & Q4IQ experts into VRAM slots (same-size-bucket 1-to-1, 0-DIFF, zero mid-decode stalls).
inline int Qwen4IQEngine::adapt_hot_experts_ewma(int max_swaps_per_layer, float ewma_decay,
                           float swap_margin, uint32_t min_cold_count) {
    if (!use_dynamic_residency || vram_experts >= total_experts || vram_experts == 0) return 0;
    if (d_exp_hist == nullptr && h_exp_short.empty()) return 0;

    std::vector<uint32_t> counts(NUM_LAYERS * NUM_EXPERTS, 0);
    if (d_exp_hist != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(counts.data(), d_exp_hist, counts.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemsetAsync(d_exp_hist, 0, counts.size() * sizeof(uint32_t), stream));
    }
    // Fold any host-side short counts and clear them
    for (size_t i = 0; i < counts.size() && i < h_exp_short.size(); ++i) {
        counts[i] += h_exp_short[i];
        h_exp_short[i] = 0;
    }
    if (use_class_lru) {
        for (int l = 0; l < NUM_LAYERS; ++l) {
            const size_t base = (size_t)l * NUM_EXPERTS;
            for (int e = 0; e < NUM_EXPERTS; ++e) {
                if (counts[base + e] > 0) class_lru.touch(l, e, counts[base + e]);
            }
        }
    }

    // 1. Update normalized per-layer EWMA routing frequencies (invariant to prompt length!)
    bool any_counts = false;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        double sum_c = 0.0;
        const size_t base = (size_t)l * NUM_EXPERTS;
        for (int e = 0; e < NUM_EXPERTS; ++e) sum_c += (double)counts[base + e];
        if (sum_c > 0.0) {
            any_counts = true;
            float inv_c = (float)((1.0 - (double)ewma_decay) / sum_c);
            for (int e = 0; e < NUM_EXPERTS; ++e) {
                h_exp_ewma[base + e] = h_exp_ewma[base + e] * ewma_decay + (float)counts[base + e] * inv_c;
            }
        }
    }
    if (!any_counts) return 0;

    std::array<bool, NUM_LAYERS> dirty{};

    // 2. Safe same-size-bucket NVMe -> DDR5 (UVA) promotion (0 SSD writes, 0 buffer overflow!)
    if (nvme_cold_pct > 0 && nvme_dio_tmp) {
        struct NvmeSwap { float gain; int l, ne, de; };
        std::vector<NvmeSwap> ncands;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            auto& lw = layers[l];
            const size_t base = (size_t)l * NUM_EXPERTS;
            std::vector<std::pair<float, int>> nv_list, dd_list;
            for (int e = 0; e < NUM_EXPERTS; ++e) {
                float sc = h_exp_ewma[base + e];
                if (lw.is_nvme[e] && counts[base + e] >= min_cold_count && sc > 1e-5f) {
                    nv_list.push_back({sc, e});
                } else if (!lw.in_vram[e] && !lw.is_nvme[e] && stage_slot_of[l * NUM_EXPERTS + e] < 0) {
                    dd_list.push_back({sc, e});
                }
            }
            if (nv_list.empty() || dd_list.empty()) continue;
            std::sort(dd_list.begin(), dd_list.end());
            std::sort(nv_list.begin(), nv_list.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
            std::vector<uint8_t> d_used(dd_list.size(), 0);
            int picked = 0;
            for (size_t ni = 0; ni < nv_list.size() && picked < 2; ++ni) {
                int ne = nv_list[ni].second;
                float ns = nv_list[ni].first;
                size_t nsz = exp_blob_bytes(l, ne);
                for (size_t di = 0; di < dd_list.size(); ++di) {
                    if (d_used[di]) continue;
                    float ds = dd_list[di].first;
                    if (ns <= ds * swap_margin + 1e-6f) break;
                    int de = dd_list[di].second;
                    if (!use_lamq || exp_blob_bytes(l, de) == nsz) {
                        d_used[di] = 1;
                        ncands.push_back({ns - ds, l, ne, de});
                        picked++;
                        break;
                    }
                }
            }
        }
        if (!ncands.empty()) {
            std::sort(ncands.begin(), ncands.end(), [](const NvmeSwap& a, const NvmeSwap& b){ return a.gain > b.gain; });
            int nlim = std::min(8, (int)ncands.size());
            for (int i = 0; i < nlim; ++i) {
                int l = ncands[i].l, ne = ncands[i].ne, de = ncands[i].de;
                auto& lw = layers[l];
                if (!lw.is_nvme[ne] || lw.in_vram[de] || lw.is_nvme[de]) continue;
                size_t host_off = (size_t)(lw.h_ptrs[de] - d_exp_uva_dev);
                uint8_t* ddr5_ptr = h_exp_uva + host_off;
                read_nvme_blob(l, ne, ddr5_ptr, nvme_dio_tmp);
                lw.is_nvme[ne] = false;
                lw.is_nvme[de] = true;
                lw.h_ptrs[ne] = d_exp_uva_dev + host_off;
                lw.h_ptrs[de] = nullptr;
                lw.h_ptrs_staged[ne] = d_exp_uva_dev + host_off;
                lw.h_ptrs_staged[de] = nullptr;
                lw.h_cold_host_ptrs[ne] = ddr5_ptr;
                lw.h_cold_host_ptrs[de] = nullptr;
                dirty[l] = true;
            }
        }
    }

    // 3. Same-size-bucket 1-to-1 VRAM <-> UVA swaps (ZERO extra VRAM, ZERO dynamic RAM alloc, 0-DIFF!)
    struct SwapCand { float gain; int l, he, ve; };
    std::vector<SwapCand> cands;
    cands.reserve(NUM_LAYERS * max_swaps_per_layer);
    size_t max_bsz = 0;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        auto& lw = layers[l];
        const size_t base = (size_t)l * NUM_EXPERTS;
        std::vector<std::pair<float, int>> vram_list, host_list;
        vram_list.reserve(NUM_EXPERTS);
        host_list.reserve(NUM_EXPERTS);
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            float sc = h_exp_ewma[base + e];
            if (lw.in_vram[e]) {
                vram_list.push_back({sc, e});
            } else if (!lw.is_nvme[e] && counts[base + e] >= min_cold_count && sc > 1e-5f) {
                host_list.push_back({sc, e});
            }
        }
        if (vram_list.empty() || host_list.empty()) continue;
        std::sort(vram_list.begin(), vram_list.end());
        std::sort(host_list.begin(), host_list.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
        std::vector<uint8_t> v_used(vram_list.size(), 0);
        int picked = 0;
        std::vector<bool> class_lru_avail;
        if (use_class_lru) { class_lru_avail.assign(NUM_EXPERTS, false); for (int e = 0; e < NUM_EXPERTS; ++e) class_lru_avail[e] = lw.in_vram[e]; }
        for (size_t hi = 0; hi < host_list.size() && picked < max_swaps_per_layer; ++hi) {
            float hs = host_list[hi].first;
            int he = host_list[hi].second;
            size_t bsz = exp_blob_bytes(l, he);
            if (use_class_lru) {
                int ve = class_lru.pick_victim(l, class_lru_avail, use_lamq ? bsz : 0,
                                               [&](int e) { return exp_blob_bytes(l, e); });
                if (ve >= 0) {
                    float vs = h_exp_ewma[base + ve];
                    if (hs > vs * swap_margin + 1e-6f) {
                        class_lru_avail[ve] = false;
                        cands.push_back({hs - vs, l, he, ve});
                        if (bsz > max_bsz) max_bsz = bsz;
                        picked++;
                        continue;
                    }
                }
            }
            for (size_t vi = 0; vi < vram_list.size(); ++vi) {
                if (v_used[vi]) continue;
                float vs = vram_list[vi].first;
                if (hs <= vs * swap_margin + 1e-6f) break;
                int ve = vram_list[vi].second;
                if (!use_lamq || exp_blob_bytes(l, ve) == bsz) {
                    v_used[vi] = 1;
                    cands.push_back({hs - vs, l, he, ve});
                    if (bsz > max_bsz) max_bsz = bsz;
                    picked++;
                    break;
                }
            }
        }
    }

    int total_swaps = 0;
    if (!cands.empty() && h_swap_bounce && swap_bounce_cap >= max_bsz && max_bsz > 0) {
        std::sort(cands.begin(), cands.end(), [](const SwapCand& a, const SwapCand& b){ return a.gain > b.gain; });
        int max_global_swaps = use_lamq ? 48 : 32;
        int n_swaps = std::min((int)cands.size(), max_global_swaps);
        int chunk_limit = std::max(1, (int)(swap_bounce_cap / max_bsz));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        struct ExecSwap {
            int l, he, ve;
            size_t bsz, host_off;
            uint8_t* vptr;
            uint8_t* hptr_host;
            uint8_t* bounce;
            const uint8_t* staged_ptr;
        };
        std::vector<ExecSwap> execs;
        execs.reserve(chunk_limit);
        for (int base_i = 0; base_i < n_swaps; base_i += chunk_limit) {
            int end_i = std::min(n_swaps, base_i + chunk_limit);
            execs.clear();
            if (cold_backup_inflight && ev_cold_backup_done) {
                CUDA_CHECK(cudaEventSynchronize(ev_cold_backup_done));
                cold_backup_ring.mark_all_staged_ready();
                cold_backup_inflight = false;
            }
            bool any_d2h = false;
            for (int i = base_i; i < end_i; ++i) {
                int l = cands[i].l, he = cands[i].he, ve = cands[i].ve;
                auto& lw = layers[l];
                if (lw.in_vram[he] || lw.is_nvme[he] || !lw.in_vram[ve]) continue;
                uint8_t* vptr = const_cast<uint8_t*>(lw.h_ptrs[ve]);
                size_t host_off = (size_t)(lw.h_ptrs[he] - d_exp_uva_dev);
                uint8_t* hptr_host = h_exp_uva + host_off;
                size_t bsz = exp_blob_bytes(l, he);
                const uint8_t* pre_src = nullptr;
                size_t pre_sz = 0;
                uint8_t* bounce = nullptr;
                if (cold_backup_ring.enabled() && cold_backup_ring.take_backup(l, ve, &pre_src, &pre_sz) && pre_sz == bsz) {
                    // Zero-stall hit: cold expert already backed up in pinned RAM; skip D2H completely.
                    bounce = const_cast<uint8_t*>(pre_src);
                } else {
                    bounce = h_swap_bounce + (size_t)execs.size() * max_bsz;
                    CUDA_CHECK(cudaMemcpyAsync(bounce, vptr, bsz, cudaMemcpyDeviceToHost, exp_copy_stream));
                    any_d2h = true;
                }
                cold_backup_ring.invalidate(l, he);
                execs.push_back({l, he, ve, bsz, host_off, vptr, hptr_host, bounce, lw.h_ptrs_staged[he]});
                dirty[l] = true;
            }
            if (execs.empty()) continue;
            if (any_d2h) {
                CUDA_CHECK(cudaStreamSynchronize(exp_copy_stream));
            }
            for (const auto& sw : execs) {
                CUDA_CHECK(cudaMemcpyAsync(sw.vptr, sw.hptr_host, sw.bsz, cudaMemcpyHostToDevice, exp_copy_stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(exp_copy_stream));
            for (const auto& sw : execs) {
                memcpy(sw.hptr_host, sw.bounce, sw.bsz);
                auto& lw = layers[sw.l];
                lw.h_ptrs[sw.he] = sw.vptr;
                lw.h_ptrs_staged[sw.he] = sw.vptr;
                lw.h_ptrs[sw.ve] = d_exp_uva_dev + sw.host_off;
                lw.h_ptrs_staged[sw.ve] = sw.staged_ptr;
                lw.in_vram[sw.he] = true;
                lw.in_vram[sw.ve] = false;
                total_swaps++;
            }
        }
    }

    // 4. Upload updated pointer tables for any dirty layer (VRAM swaps or NVMe promotions)
    bool any_dirty = false;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        if (!dirty[l]) continue;
        any_dirty = true;
        auto& lw = layers[l];
        CUDA_CHECK(cudaMemcpyAsync(lw.d_exp_ptrs, lw.h_ptrs.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, exp_copy_stream));
        CUDA_CHECK(cudaMemcpyAsync(lw.d_exp_ptrs_staged, lw.h_ptrs_staged.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, exp_copy_stream));
        if (lw.d_uva_mask) {
            lw.h_uva_mask.fill(0u);
            for (int e = 0; e < NUM_EXPERTS; ++e) {
                if (!lw.in_vram[e] && !lw.is_nvme[e]) lw.h_uva_mask[e >> 5] |= (1u << (e & 31));
            }
            CUDA_CHECK(cudaMemcpyAsync(lw.d_uva_mask, lw.h_uva_mask.data(), 8 * sizeof(uint32_t), cudaMemcpyHostToDevice, exp_copy_stream));
        }
        if (lw.d_exp_ptrs_gpu_only) {
            auto& gpu_only = lw.h_ptrs_gpu_only;
            for (int e = 0; e < NUM_EXPERTS; ++e) {
                if (lw.in_vram[e] || (use_lamq && gpu_cold_pct == 100 && !lw.is_nvme[e])) {
                    gpu_only[e] = lw.h_ptrs[e];
                    lw.h_cold_host_ptrs[e] = nullptr;
                } else if (!lw.is_nvme[e]) {
                    gpu_only[e] = nullptr;
                    lw.h_cold_host_ptrs[e] = h_exp_uva + (size_t)(lw.h_ptrs[e] - d_exp_uva_dev);
                } else if (!use_lamq) {
                    gpu_only[e] = nullptr;
                    lw.h_cold_host_ptrs[e] = nullptr;
                }
            }
            for (const auto& sl : stage_cache_slots) {
                if (sl.layer == l && !lw.in_vram[sl.exp]) {
                    gpu_only[sl.exp] = d_exp_stage + sl.off;
                    lw.h_cold_host_ptrs[sl.exp] = nullptr;
                }
            }
            if (use_lamq && h_lamq_ptrs_pinned) {
                const uint8_t** pin_p = h_lamq_ptrs_pinned + (size_t)l * NUM_EXPERTS;
                memcpy(pin_p, gpu_only.data(), NUM_EXPERTS * sizeof(uint8_t*));
                CUDA_CHECK(cudaMemcpyAsync(lw.d_exp_ptrs_gpu_only, pin_p, NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, exp_copy_stream));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(lw.d_exp_ptrs_gpu_only, gpu_only.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, exp_copy_stream));
            }
        }
    }
    if (any_dirty) {
        static cudaEvent_t ewma_swap_done_evt = nullptr;
        if (!ewma_swap_done_evt) CUDA_CHECK(cudaEventCreateWithFlags(&ewma_swap_done_evt, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(ewma_swap_done_evt, exp_copy_stream));
        CUDA_CHECK(cudaStreamWaitEvent(stream, ewma_swap_done_evt, 0));
        update_stage_decode_cache_incremental();
    }
    if (use_class_lru) class_lru.end_turn_decay();
    rebalance_epoch++;
    prefetch_cold_expert_backups(16);
    return total_swaps;
}

// Online LFU/LRU expert residency promotion: swap hot host experts into VRAM between requests!
inline int Qwen4IQEngine::rebalance_experts(int max_swaps_per_layer) {
    if (use_dynamic_residency && vram_experts < total_experts) return adapt_hot_experts_ewma(max_swaps_per_layer, 0.70f, 1.15f, 1);
    if (!use_dynamic_residency || d_exp_hist == nullptr || vram_experts >= total_experts || vram_experts == 0) return 0;
    std::vector<uint32_t> cnts(NUM_LAYERS * NUM_EXPERTS, 0);
    CUDA_CHECK(cudaMemcpy(cnts.data(), d_exp_hist, cnts.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    int total_swaps = 0;
    std::vector<uint8_t> tmp_buf;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        auto& lw = layers[l];
        std::vector<std::pair<uint32_t, int>> vram_list, host_list;
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            uint32_t c = cnts[l * NUM_EXPERTS + e];
            if (lw.in_vram[e]) vram_list.push_back({c, e});
            else               host_list.push_back({c, e});
        }
        if (vram_list.empty() || host_list.empty()) continue;
        std::sort(vram_list.begin(), vram_list.end()); // ascending (coldest VRAM first)
        std::sort(host_list.begin(), host_list.end(), [](auto& a, auto& b){ return a.first > b.first; }); // descending (hottest host first)
        size_t bsz = lw.blob_bytes;
        if (tmp_buf.size() < bsz) tmp_buf.resize(bsz);
        int lim = std::min({max_swaps_per_layer, (int)vram_list.size(), (int)host_list.size()});
        bool layer_dirty = false;
        for (int k = 0; k < lim; ++k) {
            uint32_t hc = host_list[k].first, vc = vram_list[k].first;
            if (hc < 8 || hc < vc * 2 + 4) break;
            int he = host_list[k].second, ve = vram_list[k].second;
            // Swap bytes between d_exp_vram slot (ve) and h_exp_uva slot (he)
            uint8_t* vptr = const_cast<uint8_t*>(lw.h_ptrs[ve]);
            size_t host_off = (size_t)(lw.h_ptrs[he] - d_exp_uva_dev);
            uint8_t* hptr_host = h_exp_uva + host_off;
            const uint8_t* staged_ptr = lw.h_ptrs_staged[he];
            CUDA_CHECK(cudaMemcpy(tmp_buf.data(), vptr, bsz, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(vptr, hptr_host, bsz, cudaMemcpyHostToDevice));
            memcpy(hptr_host, tmp_buf.data(), bsz);
            // Update pointer tables
            lw.h_ptrs[he] = vptr;
            lw.h_ptrs_staged[he] = vptr;
            lw.h_ptrs[ve] = d_exp_uva_dev + host_off;
            lw.h_ptrs_staged[ve] = staged_ptr;
            lw.in_vram[he] = true;
            lw.in_vram[ve] = false;
            layer_dirty = true;
            total_swaps++;
        }
        if (layer_dirty) {
            CUDA_CHECK(cudaMemcpy(lw.d_exp_ptrs, lw.h_ptrs.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(lw.d_exp_ptrs_staged, lw.h_ptrs_staged.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice));
            if (lw.d_uva_mask) {
                lw.h_uva_mask.fill(0u);
                for (int e = 0; e < NUM_EXPERTS; ++e) {
                    if (!lw.in_vram[e] && !lw.is_nvme[e]) lw.h_uva_mask[e >> 5] |= (1u << (e & 31));
                }
                CUDA_CHECK(cudaMemcpy(lw.d_uva_mask, lw.h_uva_mask.data(), 8 * sizeof(uint32_t), cudaMemcpyHostToDevice));
            }
            if (lw.d_exp_ptrs_gpu_only) {
                std::array<const uint8_t*, NUM_EXPERTS> gpu_only{};
                for (int e = 0; e < NUM_EXPERTS; ++e) {
                    if (lw.in_vram[e]) {
                        gpu_only[e] = lw.h_ptrs[e];
                        lw.h_cold_host_ptrs[e] = nullptr;
                    } else if (!lw.is_nvme[e]) {
                        gpu_only[e] = nullptr;
                        lw.h_cold_host_ptrs[e] = h_exp_uva + (size_t)(lw.h_ptrs[e] - d_exp_uva_dev);
                    } else {
                        gpu_only[e] = nullptr;
                        lw.h_cold_host_ptrs[e] = nullptr;
                    }
                }
                CUDA_CHECK(cudaMemcpy(lw.d_exp_ptrs_gpu_only, gpu_only.data(), NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice));
            }
        }
    }
    if (total_swaps > 0) {
        // Invalidate captured CUDA graphs so next decode step uses updated expert pointers?
        // Actually d_exp_ptrs is dereferenced inside the kernel, so device pointer array address is unchanged!
        // Graphs remain 100% valid with ZERO recapture overhead!
    }
    return total_swaps;
}

inline void Qwen4IQEngine::dump_expert_profile(const std::string& path) {
    if (!d_exp_hist) return;
    std::vector<uint32_t> h(NUM_LAYERS * NUM_EXPERTS);
    CUDA_CHECK(cudaMemcpy(h.data(), d_exp_hist, h.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "Cannot write %s\n", path.c_str()); return; }
    uint32_t magic = 0x50453451u; // "Q4EP"
    fwrite(&magic, 4, 1, f);
    fwrite(h.data(), 4, h.size(), f);
    fclose(f);
    uint64_t tot = 0; for (auto c : h) tot += c;
    printf("Dumped measured expert profile (%s, total routing hits=%llu)\n", path.c_str(), (unsigned long long)tot);
}

inline void Qwen4IQEngine::profile_step_latency() {
    auto bench = [&](const char* name, auto fn, int iters) {
        for (int i = 0; i < 3; ++i) fn();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int i = 0; i < iters; ++i) fn();
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
        printf("  [PROFILE] %-22s: %.3f ms\n", name, ms / iters);
    };
    int p0 = 64;
    CUDA_CHECK(cudaMemcpyAsync(d_pos, &p0, sizeof(int), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &p0, sizeof(int), cudaMemcpyHostToDevice, stream));
    if (graph_t1_dense) {
        bench("T=1 dense (graph)",  [&]() { CUDA_CHECK(cudaGraphLaunch(graph_t1_dense, stream)); }, 30);
    } else if (graph_t1_ple_l0 && graph_t1_ple_tail_dense) {
        bench("T=1 PLE-split (graph)", [&]() {
            CUDA_CHECK(cudaGraphLaunch(graph_t1_ple_l0, stream));
            CUDA_CHECK(cudaGraphLaunch(graph_t1_ple_tail_dense, stream));
        }, 30);
        for (int k = 0; k < TV_PLE_N; ++k) {
            if (graph_tv_ple_l0[k] && graph_tv_ple_tail_dense[k]) {
                char lbl[48];
                snprintf(lbl, sizeof(lbl), "T=%d verify PLE-split (graph)", TV_PLE_B[k]);
                bench(lbl, [&, k]() {
                    CUDA_CHECK(cudaGraphLaunch(graph_tv_ple_l0[k], stream));
                    CUDA_CHECK(cudaGraphLaunch(graph_tv_ple_tail_dense[k], stream));
                }, 20);
            }
        }
    } else {
        bench("T=1 dense (eager)",  [&]() { forward_target_body(1, false, false, d_pos, 0, true); }, 10);
    }
    if (graph_t8_dense) bench("T=8 verify (graph)", [&]() { CUDA_CHECK(cudaGraphLaunch(graph_t8_dense, stream)); }, 20);
    if (graph_t16_dense) bench("T=16 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t16_dense, stream)); }, 15);
    if (graph_t32_dense) bench("T=32 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t32_dense, stream)); }, 10);
    if (graph_t64_dense) bench("T=64 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t64_dense, stream)); }, 10);
    if (graph_t128_dense) bench("T=128 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t128_dense, stream)); }, 8);
    if (has_dflash) {
        bench("DFlash2 draft (graph)", [&]() { CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream)); }, 50);
        bench("DF+Verify mega (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_df_verify_dense, stream)); }, 20);
        bench("commit(acc=5, graph)",  [&]() { CUDA_CHECK(cudaGraphLaunch(graph_commit[4], stream)); }, 30);
    }
    reset_state();
}


inline void Qwen4IQEngine::prefetch_cold_expert_backups(int max_experts) {
    if (!cold_backup_ring.enabled() || !exp_copy_stream || !ev_cold_backup_done || !h_exp_uva) return;
    if (cold_backup_inflight) {
        if (cudaEventQuery(ev_cold_backup_done) != cudaSuccess) return;
        cold_backup_ring.mark_all_staged_ready();
        cold_backup_inflight = false;
    }
    struct ColdCand { float score; int l, e; size_t bsz; };
    std::vector<ColdCand> cands;
    cands.reserve(256);
    for (int l = 0; l < NUM_LAYERS; ++l) {
        const auto& lw = layers[l];
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            if (!lw.in_vram[e] || cold_backup_ring.is_staged_or_ready(l, e)) continue;
            size_t bsz = exp_blob_bytes(l, e);
            if (bsz == 0 || bsz > cold_backup_ring.slot_stride()) continue;
            float sc = (!h_exp_ewma.empty()) ? h_exp_ewma[(size_t)l * NUM_EXPERTS + e] : 0.0f;
            cands.push_back({sc, l, e, bsz});
        }
    }
    if (cands.empty()) return;
    int take = std::min((int)cands.size(), std::max(1, max_experts));
    std::partial_sort(cands.begin(), cands.begin() + take, cands.end(),
                      [](const ColdCand& a, const ColdCand& b) { return a.score < b.score; });
    int staged = 0;
    for (int i = 0; i < take; ++i) {
        uint8_t* dst = nullptr;
        if (!cold_backup_ring.stage_backup(cands[i].l, cands[i].e, cands[i].bsz, &dst)) continue;
        const uint8_t* vptr = layers[cands[i].l].h_ptrs[cands[i].e];
        if (cudaMemcpyAsync(dst, vptr, cands[i].bsz, cudaMemcpyDeviceToHost, exp_copy_stream) == cudaSuccess) {
            staged++;
        } else {
            cold_backup_ring.invalidate(cands[i].l, cands[i].e);
        }
    }
    if (staged > 0) {
        CUDA_CHECK(cudaEventRecord(ev_cold_backup_done, exp_copy_stream));
        cold_backup_inflight = true;
    }
}
