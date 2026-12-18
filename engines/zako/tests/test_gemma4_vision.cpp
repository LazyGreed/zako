#include "zako_gemma4_vision.cuh"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using namespace gemma4;

static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static bool write_shm_bytes(const std::string& name, const std::vector<uint8_t>& buf) {
    std::string path = "/dev/shm/" + name;
    int fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (fd < 0) return false;
    size_t written = 0;
    while (written < buf.size()) {
        ssize_t n = ::write(fd, buf.data() + written, buf.size() - written);
        if (n <= 0) { ::close(fd); return false; }
        written += static_cast<size_t>(n);
    }
    ::close(fd);
    return true;
}

static bool shm_exists(const std::string& name) {
    struct stat st{};
    return ::stat(("/dev/shm/" + name).c_str(), &st) == 0;
}

static void test_shm_roundtrip_f32() {
    const std::string shm_name = "zkvi_test_f32_" + std::to_string(::getpid());
    const uint32_t H_p = 6, W_p = 6;
    const uint32_t N_p = H_p * W_p;
    const uint32_t P_dim = 768;

    VisionShmHeader hdr{};
    std::memcpy(hdr.magic, ZKVI_SHM_MAGIC, 4);
    hdr.version       = 1;
    hdr.num_images    = 1;
    hdr.total_patches = N_p;
    hdr.patch_dim     = P_dim;
    hdr.flags         = 0; // FP32

    VisionImageEntryWire grid{H_p, W_p, N_p, 4};

    std::vector<VisionPatchCoord> coords(N_p);
    for (uint32_t r = 0; r < H_p; ++r) {
        for (uint32_t c = 0; c < W_p; ++c) {
            coords[r * W_p + c] = {static_cast<int32_t>(r), static_cast<int32_t>(c)};
        }
    }

    std::vector<float> patches(N_p * P_dim);
    for (size_t i = 0; i < patches.size(); ++i) {
        patches[i] = static_cast<float>((static_cast<int>(i % 19) - 9)) * 0.125f;
    }

    std::vector<uint8_t> raw;
    auto append = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        raw.insert(raw.end(), b, b + n);
    };
    append(&hdr, sizeof(hdr));
    append(&grid, sizeof(grid));
    append(coords.data(), coords.size() * sizeof(VisionPatchCoord));
    append(patches.data(), patches.size() * sizeof(float));

    assert(write_shm_bytes(shm_name, raw));
    assert(shm_exists(shm_name));

    VisionShmPacket pkt{};
    std::string err;
    assert(read_vis_shm(shm_name, pkt, &err));
    assert(!shm_exists(shm_name)); // shm_unlink verified
    assert(pkt.images.size() == 1);
    assert(pkt.images[0].h_patches == 6 && pkt.images[0].w_patches == 6);
    assert(pkt.total_patches() == static_cast<int>(N_p));
    assert(pkt.total_soft_tokens(3) == 4);
    assert(pkt.pos_row[13] == 2 && pkt.pos_col[13] == 1);
    assert(pkt.patches_bf16.size() == N_p * P_dim);
    for (size_t i = 0; i < 64; ++i) {
        assert(std::fabs(bf16_to_f32(pkt.patches_bf16[i]) - patches[i]) < 1e-4f);
    }
    std::printf("[PASS] test_shm_roundtrip_f32\n");
}

static void test_shm_roundtrip_bf16_and_validation() {
    const std::string shm_name = "zkvi_test_bf16_" + std::to_string(::getpid());
    VisionShmHeader hdr{};
    std::memcpy(hdr.magic, ZKVI_SHM_MAGIC, 4);
    hdr.version       = 1;
    hdr.num_images    = 2;
    hdr.total_patches = 18;
    hdr.patch_dim     = 768;
    hdr.flags         = 1; // BF16

    VisionImageEntryWire grids[2] = {{3, 3, 9, 1}, {3, 3, 9, 1}};
    std::vector<VisionPatchCoord> coords(18, {1, 2});
    std::vector<uint16_t> patches(18 * 768, 0x3F80u); // 1.0f in BF16

    std::vector<uint8_t> raw;
    auto append = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        raw.insert(raw.end(), b, b + n);
    };
    append(&hdr, sizeof(hdr));
    append(grids, sizeof(grids));
    append(coords.data(), coords.size() * sizeof(VisionPatchCoord));
    append(patches.data(), patches.size() * sizeof(uint16_t));

    assert(write_shm_bytes(shm_name, raw));
    VisionShmPacket pkt{};
    std::string err;
    assert(read_vis_shm("/" + shm_name, pkt, &err));
    assert(!shm_exists(shm_name));
    assert(pkt.images.size() == 2);
    assert(pkt.images[0].patch_offset == 0 && pkt.images[1].patch_offset == 9);
    assert(pkt.total_soft_tokens(3) == 2);
    assert(pkt.patches_bf16[0] == 0x3F80u);

    // Legacy packets may omit the count. A nonzero count must match each grid.
    grids[0].n_soft_tokens = 0;
    std::memcpy(raw.data() + sizeof(hdr), grids, sizeof(grids));
    assert(write_shm_bytes(shm_name, raw));
    assert(read_vis_shm(shm_name, pkt, &err) && pkt.total_soft_tokens() == 2);
    grids[1].n_soft_tokens = 2;
    std::memcpy(raw.data() + sizeof(hdr), grids, sizeof(grids));
    assert(write_shm_bytes(shm_name, raw));
    assert(!read_vis_shm(shm_name, pkt, &err));
    assert(!shm_exists(shm_name));

    grids[0] = {3, 6, 18, 1}; // Under-reporting would allocate one row for two outputs.
    hdr.num_images = 1;
    std::memcpy(raw.data(), &hdr, sizeof(hdr));
    std::memcpy(raw.data() + sizeof(hdr), grids, sizeof(grids[0]));
    assert(write_shm_bytes(shm_name, raw));
    assert(!read_vis_shm(shm_name, pkt, &err));
    assert(!shm_exists(shm_name));

    // Reject path traversal
    assert(!read_vis_shm("../etc/passwd", pkt, &err));

    // Reject bad magic and verify cleanup
    const std::string bad_name = "zkvi_test_bad_" + std::to_string(::getpid());
    raw[0] = 'X';
    assert(write_shm_bytes(bad_name, raw));
    assert(!read_vis_shm(bad_name, pkt, &err));
    assert(!shm_exists(bad_name));
    std::printf("[PASS] test_shm_roundtrip_bf16_and_validation\n");
}

static void test_g4vis_sidecar_header(const std::string& g4vis_path) {
    int fd = ::open(g4vis_path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::printf("[SKIP] g4vis sidecar not present at %s\n", g4vis_path.c_str());
        return;
    }
    struct stat st{};
    assert(::fstat(fd, &st) == 0);
    const uint64_t fsz = static_cast<uint64_t>(st.st_size);
    void* mapped = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    assert(mapped != MAP_FAILED);

    G4VisFileHeader hdr{};
    Gemma4VisionConfig cfg{};
    std::unordered_map<std::string, G4VisTensorEntry> index;
    std::string err;
    bool ok = vis_detail::parse_g4vis_file_meta(
        static_cast<const uint8_t*>(mapped), fsz, hdr, cfg, index, &err);
    ::munmap(mapped, fsz);
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);

    assert(ok && err.empty());
    assert(hdr.n_tensors == 356);
    assert(index.size() == 356);
    assert(cfg.hidden_size == 1152);
    assert(cfg.intermediate_size == 4304);
    assert(cfg.num_layers == 27);
    assert(cfg.num_heads == 16);
    assert(cfg.head_dim == 72);
    assert(cfg.patch_size == 16);
    assert(cfg.pooling_kernel_size == 3);
    assert(cfg.position_embedding_size == 10240);
    assert(cfg.proj_out_dim == 2816);
    assert(cfg.standardize == true);
    assert(cfg.image_token_id == 258880);
    assert(std::fabs(cfg.rope_theta - 100.0f) < 1e-5f);
    assert(index.count("patch_embedder.input_proj") == 1);
    assert(index.count("patch_embedder.position_embedding_table") == 1);
    assert(index.count("std_bias") == 1);
    assert(index.count("std_scale") == 1);
    assert(index.count("embed_vision.embedding_projection") == 1);
    assert(index.count("L0.attn.q_proj") == 1);
    assert(index.count("L26.mlp.down_proj") == 1);
    std::printf("[PASS] test_g4vis_sidecar_header (%u tensors, %llu bytes)\n",
                hdr.n_tensors, static_cast<unsigned long long>(fsz));
}

static void test_prefill_boundaries() {
    VisionPrefillPlan text;
    assert(text.step(0, 1500, 1024) == 1024);
    assert(text.step(1024, 1500, 512) == 476);
    for (bool unified : {false, true}) {
        Gemma4VisionConfig cfg;
        cfg.is_unified = unified;
        cfg.image_token_id = unified ? 12345 : 258880;
        const int32_t image = cfg.image_token_id;
        for (int length : {512, 560, 1024, 1120}) {
            VisionShmPacket pkt;
            pkt.images = {{48, 3 * (length / 16), 0, length}};
            for (int prefix : {0, 1, 511, 512, 1023, 1024}) {
                std::vector<int32_t> ids(prefix, 9);
                ids.insert(ids.end(), length, image);
                ids.push_back(7);
                VisionPrefillPlan plan;
                assert(plan.prepare(ids, pkt, cfg, 4096, 1120));
                for (int target : {16, 512, 560, 1024, 1120, 4096}) {
                    int n = static_cast<int>(ids.size());
                    for (int pos = 0; pos < n;) {
                        int c = plan.step(pos, n, target);
                        assert(c > 0 && c <= 1120 && pos + c <= n);
                        if (c > target) assert(pos == prefix && c == length);
                        pos += c;
                        assert(pos <= prefix || pos >= prefix + length);
                    }
                }
            }
        }

        VisionShmPacket pkt;
        pkt.images = {{60, 84, 0, 560}, {84, 120, 5040, 1120}};
        std::vector<int32_t> ids(560, image);
        ids.push_back(cfg.audio_token_id);
        ids.insert(ids.end(), 1120, image);
        ids.push_back(17);
        VisionPrefillPlan plan;
        const int n = static_cast<int>(ids.size());
        assert(plan.prepare(ids, pkt, cfg, 4096, 1120));
        assert(plan.step(0, n, 0) == 560);
        assert(plan.step(0, n, 512) == 560);
        assert(plan.step(560, n, 1120) == 1);
        assert(plan.step(561, n, 512) == 1120);
        assert(plan.step(1681, n, 1120) == 1);
        auto long_prompt = ids;
        long_prompt.insert(long_prompt.begin(), 4095, 1);
        const int long_n = static_cast<int>(long_prompt.size());
        assert(plan.prepare(long_prompt, pkt, cfg, 8192, 4096));
        assert(plan.step(0, long_n, 4096) == 4095);
        assert(plan.step(4095, long_n, 4096) == n);
        assert(!plan.prepare(ids, pkt, cfg, 4096, 1024));
        assert(!plan.prepare(ids, pkt, cfg, n - 1, 1120));
        std::swap(pkt.images[0], pkt.images[1]);
        assert(!plan.prepare(ids, pkt, cfg, 4096, 1120));
        std::swap(pkt.images[0], pkt.images[1]);
        ids.push_back(image);
        assert(!plan.prepare(ids, pkt, cfg, 4096, 1120));
        ids.resize(n - 2);
        assert(!plan.prepare(ids, pkt, cfg, 4096, 1120));
        pkt.images[0].soft_tokens = 559;
        assert(pkt.total_soft_tokens() < 0);
        pkt.images[0] = {61, 84, 0, 0};
        assert(pkt.total_soft_tokens() < 0);
        pkt.images[0] = {3, 3363, 0, 0};
        assert(pkt.total_soft_tokens() < 0);
    }
    std::printf("[PASS] test_prefill_boundaries\n");
}

int main(int argc, char** argv) {
    test_prefill_boundaries();
    test_shm_roundtrip_f32();
    test_shm_roundtrip_bf16_and_validation();
    const std::string default_path =
        "../../models/Gemma-4-26B-A4B-IT-NVFP4/gemma4_26b_a4b_vision.g4vis";
    test_g4vis_sidecar_header(argc > 1 ? argv[1] : default_path);
    return 0;
}
