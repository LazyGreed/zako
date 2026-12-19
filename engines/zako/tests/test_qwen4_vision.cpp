#include "qwen4_vision.cuh"
#include <cassert>
#include <cstdio>
#include <fstream>
#include <unistd.h>

static void test_mrope_plan_text_and_vision() {
    // Text-only prompt: 1D positions, all -1 vis_map, delta = 0
    std::vector<int64_t> text_ids = {10, 20, 30, 40};
    std::vector<q4vis::ZkviImageDesc> no_imgs;
    std::vector<std::array<int32_t, 3>> pos;
    std::vector<int32_t> vis_map;
    int32_t delta = 99;
    std::string err;
    assert(q4vis::build_qwen4_multimodal_plan(text_ids, no_imgs, pos, vis_map, delta, &err));
    assert(delta == 0);
    assert(pos.size() == 4 && vis_map.size() == 4);
    for (int i = 0; i < 4; ++i) {
        assert(pos[i][0] == i && pos[i][1] == i && pos[i][2] == i);
        assert(vis_map[i] == -1);
    }

    // Vision prompt: [BOS, <|vision_start|>, 6x <|image_pad|> (mh=2, mw=3 -> grid 4x6), <|vision_end|>, text]
    std::vector<int64_t> mm_ids = {
        1, q4vis::QWEN4_BOI_TOKEN_ID,
        q4vis::QWEN4_IMAGE_TOKEN_ID, q4vis::QWEN4_IMAGE_TOKEN_ID, q4vis::QWEN4_IMAGE_TOKEN_ID,
        q4vis::QWEN4_IMAGE_TOKEN_ID, q4vis::QWEN4_IMAGE_TOKEN_ID, q4vis::QWEN4_IMAGE_TOKEN_ID,
        q4vis::QWEN4_EOI_TOKEN_ID, 42
    };
    std::vector<q4vis::ZkviImageDesc> imgs = {{4, 6, 24, 6}};
    assert(q4vis::build_qwen4_multimodal_plan(mm_ids, imgs, pos, vis_map, delta, &err));
    // Prefix tokens 0,1 -> pos 0,1
    assert((pos[0] == std::array<int32_t, 3>{0, 0, 0}) && vis_map[0] == -1);
    assert((pos[1] == std::array<int32_t, 3>{1, 1, 1}) && vis_map[1] == -1);
    // Image tokens at base p0 = 2, mh=2, mw=3:
    // (0,0)->(2,2,2), (0,1)->(2,2,3), (0,2)->(2,2,4), (1,0)->(2,3,2), (1,1)->(2,3,3), (1,2)->(2,3,4)
    assert((pos[2] == std::array<int32_t, 3>{2, 2, 2}) && vis_map[2] == 0);
    assert((pos[4] == std::array<int32_t, 3>{2, 2, 4}) && vis_map[4] == 2);
    assert((pos[5] == std::array<int32_t, 3>{2, 3, 2}) && vis_map[5] == 3);
    assert((pos[7] == std::array<int32_t, 3>{2, 3, 4}) && vis_map[7] == 5);
    // Next token after image starts at 2 + max(2, 3) = 5
    assert((pos[8] == std::array<int32_t, 3>{5, 5, 5}) && vis_map[8] == -1);
    assert((pos[9] == std::array<int32_t, 3>{6, 6, 6}) && vis_map[9] == -1);
    // cur_pos = 7, n = 10 -> delta = -3
    assert(delta == -3);
}

static void test_zkvi_roundtrip_bf16() {
    std::string name = "zako_vis_ut_" + std::to_string(::getpid());
    std::string path = "/tmp/" + name;
    {
        std::ofstream f(path, std::ios::binary);
        f.write("ZKVI", 4);
        uint32_t hdr[5] = {1, 1, 4, q4vis::Q4VIS_PATCH_DIM, 1}; // BF16
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        uint32_t grid[4] = {2, 2, 4, 1};
        f.write(reinterpret_cast<const char*>(grid), sizeof(grid));
        int32_t coords[8] = {0, 0, 0, 1, 1, 0, 1, 1};
        f.write(reinterpret_cast<const char*>(coords), sizeof(coords));
        std::vector<uint16_t> patches(4 * q4vis::Q4VIS_PATCH_DIM, q4vis::f32_to_bf16_bits(0.5f));
        f.write(reinterpret_cast<const char*>(patches.data()), static_cast<std::streamsize>(patches.size() * 2));
    }
    q4vis::ZkviPayload p;
    std::string err;
    assert(q4vis::read_zkvi_shm(name, p, &err, "/tmp"));
    assert(p.n_images == 1 && p.total_patches == 4 && p.grids[0].n_soft_tokens == 1);
    assert(std::fabs(p.patches_f32[0] - 0.5f) < 1e-3f);
    ::unlink(path.c_str());

    // Traversal rejection
    assert(!q4vis::read_zkvi_shm("../etc/passwd", p, &err, "/tmp"));
}

static void test_vision_cache_key_ids() {
    auto make_payload = [](float fill, float tweak) {
        q4vis::ZkviPayload p;
        p.n_images = 1;
        p.total_patches = 8;
        p.patch_dim = q4vis::Q4VIS_PATCH_DIM;
        p.flags = 0;
        p.grids = {{2, 4, 8, 2}};
        p.coords.resize(16, 0);
        p.patches_f32.assign(8 * q4vis::Q4VIS_PATCH_DIM, fill);
        p.patches_f32[17] = tweak;
        return p;
    };
    const int64_t IMG = q4vis::QWEN4_IMAGE_TOKEN_ID;
    std::vector<int64_t> prompt = {10, 20, IMG, IMG, 30, 40};
    auto p1a = make_payload(0.25f, 0.5f);
    auto p1b = make_payload(0.25f, 0.5f);
    auto p2  = make_payload(0.25f, 0.75f);

    std::vector<int64_t> k1a, k1b, k2;
    int end1a = -1, end1b = -1, end2 = -1;
    std::string err;
    assert(q4vis::build_qwen4_cache_key_ids(prompt, p1a, k1a, end1a, &err));
    assert(q4vis::build_qwen4_cache_key_ids(prompt, p1b, k1b, end1b, &err));
    assert(q4vis::build_qwen4_cache_key_ids(prompt, p2,  k2,  end2,  &err));

    assert(end1a == 4 && end1b == 4 && end2 == 4);
    assert(k1a == k1b);
    assert(k1a[0] == 10 && k1a[1] == 20 && k1a[4] == 30 && k1a[5] == 40);
    assert(k1a[2] >= q4vis::QWEN4_VIS_CACHE_KEY_TAG);
    assert(k1a[3] >= q4vis::QWEN4_VIS_CACHE_KEY_TAG);
    assert(k1a[2] != k1a[3]);
    assert(k1a[2] != k2[2]);
    assert(k1a[3] != k2[3]);
}

int main() {
    test_mrope_plan_text_and_vision();
    test_zkvi_roundtrip_bf16();
    test_vision_cache_key_ids();
    printf("[test_qwen4_vision] ALL PASSED\n");
    return 0;
}
