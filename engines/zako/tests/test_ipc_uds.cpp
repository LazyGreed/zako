#include "zako_ipc_uds.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

using namespace zako_ipc;

static int g_tests_passed = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

static ZkipAddReq make_sample_add(uint32_t n_prompt) {
    ZkipAddReq req{};
    req.hdr.max_new            = 4096;
    req.hdr.temperature        = 0.7f;
    req.hdr.think_temperature  = 0.6f;
    req.hdr.top_p              = 0.95f;
    req.hdr.min_p              = 0.05f;
    req.hdr.top_k              = 40;
    req.hdr.presence_penalty   = 0.1f;
    req.hdr.frequency_penalty  = 0.2f;
    req.hdr.repetition_penalty = 1.05f;
    req.hdr._pad0              = 0;
    req.hdr.seed               = 0x0123456789ABCDEFULL;
    req.hdr.think_budget       = 2048;
    req.hdr.grammar_mode       = 2;
    req.hdr.mode_id            = 1;
    req.stop_ids               = {151645u, 151643u, 2u};
    req.prompt_ids.resize(n_prompt);
    for (uint32_t i = 0; i < n_prompt; ++i) {
        req.prompt_ids[i] = (i * 2654435761u) & 0x0003FFFFu;
    }
    req.vis_shm     = "/zako_vis_shm_0_42";
    req.schema_keys = "answer,confidence,citations";
    return req;
}

static void test_header_and_rejection() {
    uint8_t raw[ZKIP_HEADER_LEN];
    ZkipHeader h{};
    std::memcpy(h.magic, ZKIP_MAGIC, 4);
    h.version     = ZKIP_VERSION;
    h.msg_type    = static_cast<uint16_t>(Opcode::TOK);
    h.req_id      = 0x1122334455667788ULL;
    h.payload_len = 20;
    h.flags       = FLAG_IN_THINK;
    encode_header(h, raw);

    CHECK(get_le32(raw) == ZKIP_MAGIC_LE);
    ZkipHeader dec{};
    CHECK(decode_header(raw, dec));
    CHECK(dec.version == 1);
    CHECK(dec.msg_type == static_cast<uint16_t>(Opcode::TOK));
    CHECK(dec.req_id == h.req_id);
    CHECK(dec.payload_len == 20);
    CHECK(dec.flags == FLAG_IN_THINK);

    // Oversize > 16 MiB rejected
    uint8_t bad_len[ZKIP_HEADER_LEN];
    std::memcpy(bad_len, raw, ZKIP_HEADER_LEN);
    put_le32(bad_len + 16, ZKIP_MAX_PAYLOAD + 1u);
    CHECK(!decode_header(bad_len, dec));

    // Bad magic rejected
    uint8_t bad_magic[ZKIP_HEADER_LEN];
    std::memcpy(bad_magic, raw, ZKIP_HEADER_LEN);
    bad_magic[0] = 'X';
    CHECK(!decode_header(bad_magic, dec));

    // Bad version rejected
    uint8_t bad_ver[ZKIP_HEADER_LEN];
    std::memcpy(bad_ver, raw, ZKIP_HEADER_LEN);
    put_le16(bad_ver + 4, 2u);
    CHECK(!decode_header(bad_ver, dec));

    // Unknown opcode rejected
    uint8_t bad_op[ZKIP_HEADER_LEN];
    std::memcpy(bad_op, raw, ZKIP_HEADER_LEN);
    put_le16(bad_op + 6, 0x00FFu);
    CHECK(!decode_header(bad_op, dec));

    ++g_tests_passed;
}

static void test_add_131k_codec_and_bench() {
    ZkipAddReq req = make_sample_add(131072u);
    std::vector<uint8_t> buf;
    CHECK(encode_add_payload(req, buf));

    const size_t expected_len = ADD_HEADER_LEN + req.stop_ids.size() * 4u +
                                req.prompt_ids.size() * 4u + req.vis_shm.size() +
                                req.schema_keys.size();
    CHECK(buf.size() == expected_len);

    ZkipAddReq dec{};
    CHECK(decode_add_payload(buf.data(), buf.size(), dec));
    CHECK(dec.hdr.max_new == req.hdr.max_new);
    CHECK(dec.hdr.seed == req.hdr.seed);
    CHECK(dec.hdr.think_budget == req.hdr.think_budget);
    CHECK(dec.hdr.grammar_mode == req.hdr.grammar_mode);
    CHECK(dec.hdr.mode_id == req.hdr.mode_id);
    CHECK(dec.stop_ids == req.stop_ids);
    CHECK(dec.prompt_ids == req.prompt_ids);
    CHECK(dec.vis_shm == req.vis_shm);
    CHECK(dec.schema_keys == req.schema_keys);

    // Benchmark 131K ADD encode & decode
    constexpr int iters = 200;
    auto t0 = std::chrono::steady_clock::now();
    size_t sink = 0;
    for (int i = 0; i < iters; ++i) {
        CHECK(encode_add_payload(req, buf));
        sink += buf.size();
    }
    auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        CHECK(decode_add_payload(buf.data(), buf.size(), dec));
        sink += dec.prompt_ids.back();
    }
    auto t2 = std::chrono::steady_clock::now();

    // Benchmark TOK header+payload encode/decode ns/frame
    constexpr int tok_iters = 200000;
    uint8_t tok_hdr_raw[ZKIP_HEADER_LEN];
    uint8_t tok_pay[20];
    ZkipHeader th{};
    std::memcpy(th.magic, ZKIP_MAGIC, 4);
    th.version     = ZKIP_VERSION;
    th.msg_type    = static_cast<uint16_t>(Opcode::TOK);
    th.req_id      = 7;
    th.payload_len = 20;
    th.flags       = FLAG_IN_THINK;
    std::vector<uint32_t> tok_out;
    tok_out.reserve(4);
    auto t3 = std::chrono::steady_clock::now();
    for (int i = 0; i < tok_iters; ++i) {
        th.req_id = static_cast<uint64_t>(i);
        encode_header(th, tok_hdr_raw);
        put_le16(tok_pay + 0, 4u);
        put_le16(tok_pay + 2, 0u);
        put_le32(tok_pay + 4, static_cast<uint32_t>(i));
        put_le32(tok_pay + 8, static_cast<uint32_t>(i + 1));
        put_le32(tok_pay + 12, static_cast<uint32_t>(i + 2));
        put_le32(tok_pay + 16, static_cast<uint32_t>(i + 3));
        asm volatile("" : : "r"(tok_hdr_raw), "r"(tok_pay) : "memory");
        ZkipHeader dh{};
        CHECK(decode_header(tok_hdr_raw, dh));
        CHECK(decode_tok_payload(tok_pay, dh.payload_len, tok_out));
        sink += dh.req_id + tok_out[3];
    }
    auto t4 = std::chrono::steady_clock::now();

    const double enc_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    const double dec_us = std::chrono::duration<double, std::micro>(t2 - t1).count() / iters;
    const double tok_ns = std::chrono::duration<double, std::nano>(t4 - t3).count() / tok_iters;
    std::printf("CPP_BENCH: tok_enc_dec=%.1f ns/frame | add_131k_enc=%.1f us | add_131k_dec=%.1f us (sink=%zu)\n",
                tok_ns, enc_us, dec_us, sink);

    ++g_tests_passed;
}

static void test_cpp_uds_roundtrip_and_rtt() {
    const std::string sock_path = "/dev/shm/zako_ipc_test_cpp_" + std::to_string(::getpid()) + ".sock";
    ::unlink(sock_path.c_str());

    int lfd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    CHECK(lfd >= 0);
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);
    CHECK(::bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0);
    CHECK(::chmod(sock_path.c_str(), 0600) == 0);
    CHECK(::listen(lfd, 4) == 0);

    std::thread server_thr([&]() {
        int cfd = ::accept(lfd, nullptr, nullptr);
        CHECK(cfd >= 0);
        ZkipUdsClient srv;
        srv.attach_fd(cfd);

        ZkipHeader hdr{};
        std::vector<uint8_t> pay;

        // Expect READY
        CHECK(srv.recv_frame(hdr, pay));
        CHECK(hdr.msg_type == static_cast<uint16_t>(Opcode::READY));
        ZkipReady r{};
        CHECK(decode_ready_payload(pay.data(), pay.size(), r));
        CHECK(r.max_slots == 8 && r.max_ctx == 131072 && r.caps_flags == 0xF);

        // Send 131K ADD
        ZkipAddReq req = make_sample_add(131072u);
        CHECK(srv.send_add(101, FLAG_HAS_VIS_SHM | FLAG_HAS_GRAMMAR, req));

        // Expect TOK, KV_DELTA, DONE, ERR
        CHECK(srv.recv_frame(hdr, pay));
        CHECK(hdr.msg_type == static_cast<uint16_t>(Opcode::TOK) && hdr.flags == FLAG_IN_THINK);
        std::vector<uint32_t> toks;
        CHECK(decode_tok_payload(pay.data(), pay.size(), toks));
        CHECK(toks.size() == 4 && toks[0] == 11 && toks[3] == 44);

        CHECK(srv.recv_frame(hdr, pay));
        CHECK(hdr.msg_type == static_cast<uint16_t>(Opcode::KV_DELTA));
        ZkipKvDelta kv{};
        CHECK(decode_kv_delta_payload(pay.data(), pay.size(), kv));
        CHECK(kv.clear && kv.inserted.size() == 2 && kv.evicted.size() == 1);

        CHECK(srv.recv_frame(hdr, pay));
        CHECK(hdr.msg_type == static_cast<uint16_t>(Opcode::DONE));
        ZkipDone d{};
        CHECK(decode_done_payload(pay.data(), pay.size(), d));
        CHECK(d.completion_tokens == 256 && d.cached_tokens == 131072 && d.prefix_hit_ns == 123456789ULL);

        CHECK(srv.recv_frame(hdr, pay));
        CHECK(hdr.msg_type == static_cast<uint16_t>(Opcode::ERR));
        ZkipErr e{};
        CHECK(decode_err_payload(pay.data(), pay.size(), e));
        CHECK(e.code == 503 && e.message == "engine busy");

        // PARK/PARKED, RESUME/RESUMED, CANCEL
        CHECK(srv.send_park(102));
        CHECK(srv.recv_frame(hdr, pay) && hdr.msg_type == static_cast<uint16_t>(Opcode::PARKED));
        CHECK(srv.send_resume(103));
        CHECK(srv.recv_frame(hdr, pay) && hdr.msg_type == static_cast<uint16_t>(Opcode::RESUMED));
        CHECK(srv.send_cancel(104));

        // RTT loop (5000 PING/PONG)
        const char ping_msg[16] = {'r','t','t','-','c','h','e','c','k','-','1','6','b','y','t','e'};
        for (int i = 0; i < 100; ++i) {
            CHECK(srv.send_ping(200, ping_msg, 16));
            CHECK(srv.recv_frame(hdr, pay) && hdr.msg_type == static_cast<uint16_t>(Opcode::PONG));
        }
        constexpr int rtt_iters = 5000;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < rtt_iters; ++i) {
            CHECK(srv.send_ping(200, ping_msg, 16));
            CHECK(srv.recv_frame(hdr, pay) && hdr.msg_type == static_cast<uint16_t>(Opcode::PONG));
        }
        auto t1 = std::chrono::steady_clock::now();
        const double rtt_ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / rtt_iters;
        std::printf("CPP_UDS_RTT: cpp_to_cpp_uds_rtt=%.0f ns (%.2f us) over %d iters\n",
                    rtt_ns, rtt_ns / 1000.0, rtt_iters);

        CHECK(srv.send_quit(999));
    });

    // Engine client side
    ZkipUdsClient cli;
    CHECK(cli.connect_path(sock_path));
    CHECK(cli.send_ready(0, 8, 131072, 0xF));

    ZkipHeader hdr{};
    std::vector<uint8_t> pay;
    while (cli.recv_frame(hdr, pay)) {
        switch (static_cast<Opcode>(hdr.msg_type)) {
            case Opcode::ADD: {
                ZkipAddReq req{};
                CHECK(decode_add_payload(pay.data(), pay.size(), req));
                CHECK(req.prompt_ids.size() == 131072u);
                CHECK(req.vis_shm == "/zako_vis_shm_0_42");
                const uint32_t toks[4] = {11, 22, 33, 44};
                CHECK(cli.send_tok(hdr.req_id, FLAG_IN_THINK, toks, 4));
                const uint64_t ins[2] = {0x1111222233334444ULL, 0x5555666677778888ULL};
                const uint64_t ev[1]  = {0x9999AAAABBBBCCCCULL};
                CHECK(cli.send_kv_delta(hdr.req_id, true, ins, 2, ev, 1));
                ZkipDone d{};
                d.completion_tokens = 256;
                d.cached_tokens     = 131072;
                d.prefill_tps       = 4096.25f;
                d.decode_tps        = 112.5f;
                d.avg_accept        = 3.25f;
                d.prefix_hit_ns     = 123456789ULL;
                d.vram_mib          = 24576.5f;
                CHECK(cli.send_done(hdr.req_id, 0, d));
                CHECK(cli.send_err(1002, 503, "engine busy"));
                break;
            }
            case Opcode::PARK:
                CHECK(cli.send_parked(hdr.req_id));
                break;
            case Opcode::RESUME:
                CHECK(cli.send_resumed(hdr.req_id));
                break;
            case Opcode::CANCEL:
                CHECK(hdr.flags == FLAG_CANCELLED);
                break;
            case Opcode::PING:
                CHECK(cli.send_pong(hdr.req_id, pay.data(), static_cast<uint32_t>(pay.size())));
                break;
            case Opcode::QUIT:
                cli.close();
                goto done_loop;
            default:
                CHECK(false);
        }
    }
done_loop:
    server_thr.join();
    ::close(lfd);
    ::unlink(sock_path.c_str());

    ++g_tests_passed;
}

static int run_cross_lang_client(const std::string& sock_path) {
    ZkipUdsClient cli;
    // Retry briefly while Rust server binds
    bool connected = false;
    for (int i = 0; i < 100; ++i) {
        if (cli.connect_path(sock_path)) {
            connected = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(connected);

    CHECK(cli.send_ready(0, 8, 131072, 0x0000000Fu));

    ZkipHeader hdr{};
    std::vector<uint8_t> pay;
    bool got_add    = false;
    bool got_park   = false;
    bool got_resume = false;
    bool got_cancel = false;
    int  ping_count = 0;

    while (cli.recv_frame(hdr, pay)) {
        switch (static_cast<Opcode>(hdr.msg_type)) {
            case Opcode::ADD: {
                ZkipAddReq req{};
                CHECK(decode_add_payload(pay.data(), pay.size(), req));
                CHECK(hdr.req_id == 1001);
                CHECK(hdr.flags == (FLAG_HAS_VIS_SHM | FLAG_HAS_GRAMMAR));
                CHECK(req.hdr.max_new == 4096);
                CHECK(std::fabs(req.hdr.temperature - 0.7f) < 1e-6f);
                CHECK(std::fabs(req.hdr.think_temperature - 0.6f) < 1e-6f);
                CHECK(req.hdr.seed == 0x0123456789ABCDEFULL);
                CHECK(req.hdr.think_budget == 2048);
                CHECK(req.hdr.grammar_mode == 2);
                CHECK(req.hdr.mode_id == 1);
                CHECK(req.stop_ids.size() == 3 && req.stop_ids[0] == 151645u);
                CHECK(req.prompt_ids.size() == 131072u);
                CHECK(req.prompt_ids[131071] == ((131071u * 2654435761u) & 0x0003FFFFu));
                CHECK(req.vis_shm == "/zako_vis_shm_0_42");
                CHECK(req.schema_keys == "answer,confidence,citations");
                got_add = true;

                const uint32_t toks[4] = {11, 22, 33, 44};
                CHECK(cli.send_tok(hdr.req_id, FLAG_IN_THINK, toks, 4));
                const uint64_t ins[2] = {0x1111222233334444ULL, 0x5555666677778888ULL};
                const uint64_t ev[1]  = {0x9999AAAABBBBCCCCULL};
                CHECK(cli.send_kv_delta(hdr.req_id, true, ins, 2, ev, 1));
                ZkipDone d{};
                d.completion_tokens = 256;
                d.cached_tokens     = 131072;
                d.prefill_tps       = 4096.25f;
                d.decode_tps        = 112.5f;
                d.avg_accept        = 3.25f;
                d.prefix_hit_ns     = 123456789ULL;
                d.vram_mib          = 24576.5f;
                CHECK(cli.send_done(hdr.req_id, 0, d));
                CHECK(cli.send_err(1002, 503, "engine busy"));
                break;
            }
            case Opcode::PARK:
                got_park = true;
                CHECK(cli.send_parked(hdr.req_id));
                break;
            case Opcode::RESUME:
                got_resume = true;
                CHECK(cli.send_resumed(hdr.req_id));
                break;
            case Opcode::CANCEL:
                CHECK(hdr.flags == FLAG_CANCELLED);
                got_cancel = true;
                break;
            case Opcode::PING:
                ++ping_count;
                CHECK(cli.send_pong(hdr.req_id, pay.data(), static_cast<uint32_t>(pay.size())));
                break;
            case Opcode::QUIT:
                cli.close();
                CHECK(got_add && got_park && got_resume && got_cancel && ping_count == 5100);
                std::printf("CROSS_LANG_CPP_CLIENT: PASS (131K ADD + all opcodes + %d PING/PONG)\n",
                            ping_count);
                return 0;
            default:
                CHECK(false);
        }
    }
    return 1;
}

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--cross-lang") == 0) {
        return run_cross_lang_client(argv[2]);
    }
    test_header_and_rejection();
    test_add_131k_codec_and_bench();
    test_cpp_uds_roundtrip_and_rtt();
    std::printf("CPP_TESTS: %d/3 PASS\n", g_tests_passed);
    return 0;
}
