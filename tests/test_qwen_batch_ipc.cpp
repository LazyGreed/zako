// g++ -std=c++17 -pthread tests/test_qwen_batch_ipc.cpp -o /tmp/test_qwen_batch_ipc
#include "../engines/zako/csrc/core/qwen_batch_ipc.hpp"
#include <cassert>
#include <future>

using namespace zako_ipc;

static std::vector<uint8_t> receive(ZkipUdsClient& client, Opcode op, uint64_t id, uint32_t flags = 0) {
    ZkipHeader h{};
    std::vector<uint8_t> payload;
    assert(client.recv_frame(h, payload));
    assert(h.msg_type == static_cast<uint16_t>(op) && h.req_id == id && h.flags == flags);
    return payload;
}

int main() {
    alarm(10);
    const std::string path = "/tmp/qwen_batch_" + std::to_string(getpid()) + ".sock";
    enum class Exit { Quit, Eof, ParkConflict };
    for (auto exit : {Exit::Quit, Exit::Eof, Exit::ParkConflict}) {
        std::promise<std::string> added[3], cancelled;
        std::atomic<int> quits{0};
        BatchBridge bridge;
        auto start = std::async(std::launch::async, [&] {
            return bridge.start(path, 131072, 1,
                [&](std::string id, uint32_t flags, const ZkipAddReq& req) {
                    assert(req.hdr.seed == 1234567890123ULL && req.stop_ids == std::vector<uint32_t>{42});
                    assert(flags == FLAG_IN_THINK && req.hdr.think_budget == 7);
                    added[req.prompt_ids.at(0)].set_value(id);
                }, [&](std::string id) { cancelled.set_value(id); }, [&] { ++quits; });
        });
        ZkipUdsClient a, b;
        for (auto* client : {&a, &b}) {
            while (!client->connect_path(path)) usleep(1000);
            auto payload = receive(*client, Opcode::READY, 0);
            ZkipReady ready{};
            assert(decode_ready_payload(payload.data(), payload.size(), ready));
            assert(ready.max_slots == 2 && ready.max_ctx == 131072 && ready.caps_flags == 257);
        }
        assert(start.get());
        ZkipAddReq req;
        req.hdr.seed = 1234567890123ULL;
        req.hdr.think_budget = 7;
        req.stop_ids = {42};
        req.prompt_ids = {0};
        req.hdr.mode_id = 1;
        assert(a.send_add(5, 0, req));
        receive(a, Opcode::ERR, 5);
        req.hdr.mode_id = 0;
        assert(a.send_add(5, FLAG_IN_THINK, req));
        assert(a.send_add(6, FLAG_IN_THINK, req));
        receive(a, Opcode::ERR, 6);
        req.prompt_ids = {1};
        assert(b.send_add(5, FLAG_IN_THINK, req));
        auto first = added[0].get_future().get();
        auto second = added[1].get_future().get();
        assert(first != second);
        if (exit == Exit::ParkConflict) {
            assert(a.send_park(6));
            receive(a, Opcode::ERR, 6);
            assert(a.send_park(5));
            char byte;
            assert(::recv(a.fd(), &byte, 1, 0) == 0);
            assert(::recv(b.fd(), &byte, 1, 0) == 0);
            continue;
        }
        assert(a.send_cancel(6) && a.send_cancel(5));
        assert(cancelled.get_future().get() == first);
        bridge.token(second, 987, true);
        bridge.done(first, 0, 0, 0, 0, 1, true);
        receive(a, Opcode::DONE, 5, FLAG_CANCELLED);
        auto tok = receive(b, Opcode::TOK, 5, FLAG_IN_THINK);
        std::vector<uint32_t> ids;
        assert(decode_tok_payload(tok.data(), tok.size(), ids) && ids == std::vector<uint32_t>{987});
        req.prompt_ids = {2};
        assert(a.send_add(5, FLAG_IN_THINK, req));
        auto third = added[2].get_future().get();
        assert(first != third);
        bridge.token(first, 999, false);
        bridge.error(third, "oom_kv");
        receive(a, Opcode::ERR, 5);
        bridge.done(second, 1, 128, 250.5, 12.5, 2.5);
        auto payload = receive(b, Opcode::DONE, 5);
        ZkipDone done{};
        assert(decode_done_payload(payload.data(), payload.size(), done));
        assert(done.completion_tokens == 1 && done.cached_tokens == 128 && done.prefill_tps == 250.5 &&
               done.decode_tps == 12.5 && done.avg_accept == 2.5);
        if (exit == Exit::Eof) a.close();
        else assert(a.send_quit(7));
        ZkipHeader h{};
        assert(!b.recv_frame(h, payload));
        while (!quits.load()) usleep(1000);
    }
}
