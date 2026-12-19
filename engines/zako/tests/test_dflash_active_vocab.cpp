#include <cassert>
#include <cstdio>
#include <vector>
#include "dflash_active_vocab.hpp"

int main() {
    using bw_contract::ActiveVocabTable;
    ActiveVocabTable tbl;
    tbl.init(152064, 40000, 1024);
    assert(tbl.enabled());
    assert(tbl.base_count() == 40000);
    assert(tbl.active_count() == 40000);

    // Inject prompt tokens: mix of in-base, out-of-base, duplicates, and out-of-range
    std::vector<int64_t> prompt = {5, 100, 50001, 50001, 140000, 152063, -1, 999999};
    int added = tbl.inject_prompt_tokens(prompt.data(), static_cast<int>(prompt.size()));
    assert(added == 3);
    assert(tbl.active_count() == 40003);
    assert(tbl.dynamic_count() == 3);

    // Round-trip full <-> active mapping
    for (int32_t full_id : {0, 39999, 50001, 140000, 152063}) {
        int32_t idx = tbl.full_to_active(full_id);
        assert(idx >= 0);
        assert(tbl.active_to_full(idx) == full_id);
    }
    assert(tbl.full_to_active(60000) == -1);

    // Cap at 1,024 dynamic prompt tokens
    std::vector<int32_t> big_prompt;
    for (int i = 0; i < 2000; ++i) big_prompt.push_back(50000 + i);
    int added2 = tbl.inject_prompt_tokens(big_prompt.data(), static_cast<int>(big_prompt.size()));
    assert(added2 == 1024);
    assert(tbl.active_count() == 41024);
    assert(tbl.full_to_active(50000) >= 40000);
    assert(tbl.full_to_active(51023) >= 40000);
    assert(tbl.full_to_active(51024) == -1);

    // Selector cache capacity math (16 MiB @ 512 B/row = 32,768 rows)
    assert(ActiveVocabTable::selector_cache_entries(16, 512) == 32768);

    std::printf("PASS: test_dflash_active_vocab (active=%d, dynamic=%d)\n",
                tbl.active_count(), tbl.dynamic_count());
    return 0;
}
