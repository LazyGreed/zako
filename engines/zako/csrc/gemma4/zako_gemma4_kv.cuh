#pragma once

#include "zako_gemma4_types.cuh"

namespace gemma4 {

inline Gemma4SharedKVView Gemma4Engine::make_shared_kv_view(int layer_idx) const {
    Gemma4SharedKVView v{};
    if (layer_idx >= 0 && layer_idx < static_cast<int>(layers.size())) {
        v.k_cache    = kv_caches[layer_idx].k_cache;
        v.v_cache    = kv_caches[layer_idx].v_cache;
        v.cache_cap  = kv_caches[layer_idx].cache_cap;
        v.k_scale    = layers[layer_idx].k_scale;
        v.v_scale    = layers[layer_idx].v_scale;
        v.use_fp8_kv = use_fp8_kv;
    }
    return v;
}

inline void Gemma4Engine::sync_global_page_table_row(int slot) {
    if (!use_paged_global_kv || h_global_page_table == nullptr) return;
    const int32_t* src = global_kv_pool.slot_page_table_row(slot);
    if (src == nullptr) return;
    int32_t* dst = h_global_page_table + static_cast<size_t>(slot) * static_cast<size_t>(global_max_logical_pages);
    std::memcpy(dst, src, static_cast<size_t>(global_max_logical_pages) * sizeof(int32_t));
}

inline void Gemma4Engine::cow_copy_global_page(int32_t dst_phys, int32_t src_phys) {
    const size_t n_gl = global_layer_indices.size();
    for (size_t g = 0; g < n_gl; ++g) {
        const size_t pb = global_layer_page_bytes[g];
        CUDA_CHECK(cudaMemcpyAsync(
            h_k_page_ptrs[g][dst_phys], h_k_page_ptrs[g][src_phys],
            pb, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            h_v_page_ptrs[g][dst_phys], h_v_page_ptrs[g][src_phys],
            pb, cudaMemcpyDeviceToDevice, stream));
    }
}

inline bool Gemma4Engine::ensure_global_kv_pages(int slot, int needed_tokens) {
    if (!use_paged_global_kv) return true;
    if (!global_kv_pool.ensure_slot_pages(slot, needed_tokens)) {
        return false;
    }
    sync_global_page_table_row(slot);
    return true;
}

inline bool Gemma4Engine::prepare_global_write_range(int slot, int start_pos, int count) {
    if (!use_paged_global_kv || count <= 0) return true;
    const int needed_tokens = start_pos + count;
    if (!global_kv_pool.ensure_slot_pages(slot, needed_tokens)) {
        return false;
    }
    const int first_lg = std::max(0, start_pos >> kGemma4KvPageShift);
    const int last_lg  = std::max(first_lg, (needed_tokens - 1) >> kGemma4KvPageShift);
    bool synced_stream = false;
    const int32_t* row = global_kv_pool.slot_page_table_row(slot);
    for (int lg = first_lg; lg <= last_lg; ++lg) {
        const int32_t cur_phys = (row != nullptr) ? row[lg] : -1;
        if (cur_phys >= 0 && global_kv_pool.page_refcount(cur_phys) > 1U && !synced_stream) {
            if (stream) CUDA_CHECK(cudaStreamSynchronize(stream));
            synced_stream = true;
        }
        const int32_t w_phys = global_kv_pool.prepare_write_page(
            slot, lg, [this](int32_t dst_phys, int32_t src_phys) {
                cow_copy_global_page(dst_phys, src_phys);
            });
        if (w_phys < 0) {
            sync_global_page_table_row(slot);
            return false;
        }
    }
    sync_global_page_table_row(slot);
    return true;
}

inline void Gemma4Engine::dedup_or_register_cow_prefix_pages(int slot, const int32_t* tokens, int n_tokens) {
    if (!use_paged_global_kv || tokens == nullptr || n_tokens < kGemma4KvPageTokens) return;
    const int full_pages = n_tokens >> kGemma4KvPageShift;
    uint64_t h = 0ULL;
    bool table_changed = false;
    for (int lg = 0; lg < full_pages; ++lg) {
        h = zako_kv::hash_prefix_page(
            h, tokens + static_cast<size_t>(lg) * static_cast<size_t>(kGemma4KvPageTokens),
            static_cast<size_t>(kGemma4KvPageTokens));
        if (global_kv_pool.attach_prefix_page(slot, lg, h)) {
            table_changed = true;
        } else {
            global_kv_pool.register_prefix_page(slot, lg, h);
        }
    }
    if (table_changed) {
        sync_global_page_table_row(slot);
    }
}

inline void Gemma4Engine::release_global_kv_pages(int slot) {
    if (!use_paged_global_kv) return;
    if (stream) CUDA_CHECK(cudaStreamSynchronize(stream));
    global_kv_pool.release_slot(slot);
    sync_global_page_table_row(slot);
}

inline void Gemma4Engine::bind_slot_kv(int slot_id) {
    if (total_kv_slots > 1 && slot_id >= 0 && slot_id < total_kv_slots) {
        kv_caches = slot_kv_caches[static_cast<size_t>(slot_id)];
    }
}

inline bool Gemma4Engine::ensure_vocab_loaded() {
    if (vocab_loaded) return true;
    if (tokenizer_path.empty()) return false;
    auto t0 = std::chrono::steady_clock::now();
    if (!load_hf_tokenizer_vocab(tokenizer_path, cfg.vocab_size, vocab_pieces)) {
        std::fprintf(stderr, "[zako-gemma4] Failed to load tokenizer vocab from %s\n", tokenizer_path.c_str());
        return false;
    }
    std::vector<int32_t> eos_ids = {cfg.eos_token_id, cfg.eot_token_id};
    single_grammar.init(vocab_pieces, eos_ids);
    vocab_loaded = true;
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[zako-gemma4] Loaded %d tokenizer pieces for GPU JSON grammar in %.3fs\n",
                 cfg.vocab_size, sec);
    return true;
}

} // namespace gemma4
