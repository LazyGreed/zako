#pragma once

#include "../include/zako_ipc_uds.hpp"
#include <algorithm>
#include <atomic>
#include <csignal>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace zako_ipc {

constexpr uint32_t CAP_NATIVE_BATCH = 1u << 8;

// A connection owns one request until its terminal frame has been written.
// Scheduler IDs include a generation so late cancellation cannot affect reuse.
class BatchBridge {
    struct Peer {
        ZkipUdsClient socket;
        std::thread reader;
        std::mutex mutex;
        std::string active;
        uint64_t wire_id = 0;
    } peers[2];
    ZkipUdsServer server;
    std::atomic<bool> stopped{false};

    void stop() {
        if (!stopped.exchange(true)) {
            for (auto& p : peers) if (p.socket.is_open()) ::shutdown(p.socket.fd(), SHUT_RDWR);
        }
    }

    template<class Send>
    void emit(const std::string& id, bool terminal, Send send) {
        auto& p = peers[id.at(0) - '0'];
        std::lock_guard<std::mutex> lock(p.mutex);
        if (p.active != id || stopped.load()) return;
        if (!send(p.socket, p.wire_id)) stop();
        if (terminal) p.active.clear();
    }

    template<class Add, class Cancel>
    void read_requests(int index, Add add, Cancel cancel) {
        auto& p = peers[index];
        auto& client = p.socket;
        ZkipHeader h{};
        std::vector<uint8_t> payload;
        uint64_t generation = 0;
        while (!stopped.load() && poll_readable(client.fd(), -1) && client.recv_frame(h, payload)) {
            auto op = static_cast<Opcode>(h.msg_type);
            if (op == Opcode::QUIT) break;
            std::unique_lock<std::mutex> lock(p.mutex);
            if (op == Opcode::PING) {
                if (!client.send_pong(h.req_id, payload.data(), h.payload_len)) break;
            } else if (op == Opcode::CANCEL) {
                if (!p.active.empty() && (h.req_id == p.wire_id || h.req_id == 0)) {
                    auto id = p.active;
                    lock.unlock();
                    cancel(id);
                }
            } else if (!p.active.empty() && p.wire_id == h.req_id) {
                // An ERR for this ID would also terminate the active generation.
                break;
            } else if (op != Opcode::ADD) {
                if (!client.send_err(h.req_id, 1, "unsupported_opcode")) break;
            } else if (!p.active.empty()) {
                if (!client.send_err(h.req_id, 5, "busy")) break;
            } else {
                ZkipAddReq req;
                if (!decode_add_payload(payload.data(), payload.size(), req) || req.prompt_ids.empty()) {
                    if (!client.send_err(h.req_id, 2, "bad_add_payload")) break;
                    continue;
                }
                if (req.hdr.mode_id || req.hdr.grammar_mode ||
                    !req.schema_keys.empty() || (h.flags & FLAG_HAS_GRAMMAR)) {
                    if (!client.send_err(h.req_id, 3, "unsupported_batch_options")) break;
                    continue;
                }
                auto id = std::to_string(index) + ":" + std::to_string(++generation);
                p.active = id;
                p.wire_id = h.req_id;
                lock.unlock(); // Scheduler callbacks may take the queue lock or emit an error.
                add(id, h.flags, req);
            }
        }
    }

public:
    template<class Add, class Cancel, class Quit>
    bool start(const std::string& path, uint32_t ctx, uint32_t caps, Add add, Cancel cancel, Quit quit) {
        std::signal(SIGPIPE, SIG_IGN);
        if (!server.listen_path(path)) return false;
        for (int i = 0; i < 2; ++i) {
            auto& client = peers[i].socket;
            pollfd fds[] = {{server.fd(), POLLIN, 0}, {peers[0].socket.fd(), 0, 0}};
            if (::poll(fds, i + 1, 30000) <= 0 || !(fds[0].revents & POLLIN) ||
                !server.accept_client(client)) return false;
            const timeval timeout{5, 0};
            if (::setsockopt(client.fd(), SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) ||
                ::setsockopt(client.fd(), SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) ||
                !client.send_ready(0, 2, ctx, caps | CAP_NATIVE_BATCH)) return false;
        }
        for (int i = 0; i < 2; ++i) {
            peers[i].reader = std::thread([this, i, add, cancel, quit]() {
                read_requests(i, add, cancel);
                stop();
                quit();
            });
        }
        return true;
    }

    void token(const std::string& id, uint32_t tok, bool thinking,
               const ZkipUdsClient::TokLogprobEntry* lp = nullptr) {
        emit(id, false, [&](auto& client, uint64_t wire) {
            const uint32_t fl = thinking ? FLAG_IN_THINK : 0;
            if (lp) return client.send_tok_with_logprobs(wire, fl, &tok, lp, 1);
            return client.send_tok(wire, fl, &tok, 1);
        });
    }
    void done(const std::string& id, int count, int cached, double pf, double dec, double avg, bool cancelled = false) {
        ZkipDone stats{uint32_t(count), uint32_t(cached), float(pf), float(dec), float(avg)};
        emit(id, true, [&](auto& client, uint64_t wire) {
            return client.send_done(wire, cancelled ? FLAG_CANCELLED : 0, stats);
        });
    }
    void error(const std::string& id, const std::string& message) {
        emit(id, true, [&](auto& client, uint64_t wire) { return client.send_err(wire, 4, message); });
    }
    ~BatchBridge() {
        stop();
        for (auto& p : peers) if (p.reader.joinable()) p.reader.join();
    }
};


// Single-socket req_id-multiplexed UDS bridge for continuous batching (max_slots > 1).
// Does not set CAP_NATIVE_BATCH so zako-worker multiplexes up to max_slots in-flight requests
// over one socket, routing frames by wire req_id.
class MuxBatchBridge {
    ZkipUdsServer server;
    ZkipUdsClient client;
    std::thread reader;
    std::mutex state_mu; // guards active, by_wire (never held across UDS I/O)
    std::mutex write_mu; // serializes client.send_* and client.scratch_
    std::unordered_map<std::string, uint64_t> active;
    std::unordered_map<uint64_t, std::string> by_wire;
    std::atomic<bool> stopped{false};

    static bool is_fatal_write_errno(int err) {
        return err != EAGAIN && err != EWOULDBLOCK && err != ENOBUFS && err != ENOMEM;
    }

    template<class Fn>
    bool send_locked(Fn&& fn, bool* fatal_out = nullptr) {
        if (stopped.load(std::memory_order_acquire)) {
            if (fatal_out) *fatal_out = true;
            return false;
        }
        std::lock_guard<std::mutex> wlock(write_mu);
        if (stopped.load(std::memory_order_acquire)) {
            if (fatal_out) *fatal_out = true;
            return false;
        }
        errno = 0;
        const bool ok = fn(client);
        if (!ok) {
            const int err = errno;
            const bool fatal = is_fatal_write_errno(err);
            if (fatal_out) *fatal_out = fatal;
            if (fatal) stop();
        } else if (fatal_out) {
            *fatal_out = false;
        }
        return ok;
    }

    void stop() {
        if (!stopped.exchange(true)) {
            if (client.is_open()) ::shutdown(client.fd(), SHUT_RDWR);
        }
    }

    template<class Send>
    void emit(const std::string& id, bool terminal, Send send) {
        uint64_t wire_id = 0;
        {
            std::lock_guard<std::mutex> slock(state_mu);
            auto it = active.find(id);
            if (it == active.end() || stopped.load(std::memory_order_acquire)) return;
            wire_id = it->second;
        }
        bool fatal = false;
        (void)send_locked([&](ZkipUdsClient& c) { return send(c, wire_id); }, &fatal);
        if (terminal) {
            std::lock_guard<std::mutex> slock(state_mu);
            auto it = active.find(id);
            if (it != active.end()) {
                auto bit = by_wire.find(wire_id);
                if (bit != by_wire.end() && bit->second == id) by_wire.erase(bit);
                active.erase(it);
            }
        }
    }

    template<class Add, class Cancel>
    void read_requests(Add add, Cancel cancel) {
        ZkipHeader h{};
        std::vector<uint8_t> payload;
        uint64_t generation = 0;
        while (!stopped.load(std::memory_order_acquire) &&
               poll_readable(client.fd(), -1) && client.recv_frame(h, payload)) {
            auto op = static_cast<Opcode>(h.msg_type);
            if (op == Opcode::QUIT) break;
            if (op == Opcode::PING) {
                bool fatal = false;
                if (!send_locked([&](ZkipUdsClient& c) {
                        return c.send_pong(h.req_id, payload.data(), h.payload_len);
                    }, &fatal) && fatal) break;
                continue;
            }
            if (op == Opcode::CANCEL) {
                if (h.req_id == 0) {
                    std::vector<std::string> ids;
                    {
                        std::lock_guard<std::mutex> slock(state_mu);
                        ids.reserve(active.size());
                        for (const auto& kv : active) ids.push_back(kv.first);
                    }
                    for (const auto& id : ids) cancel(id);
                } else {
                    std::string id;
                    {
                        std::lock_guard<std::mutex> slock(state_mu);
                        auto it = by_wire.find(h.req_id);
                        if (it != by_wire.end()) id = it->second;
                    }
                    if (!id.empty()) cancel(id);
                }
                continue;
            }
            if (op != Opcode::ADD) {
                bool fatal = false;
                if (!send_locked([&](ZkipUdsClient& c) {
                        return c.send_err(h.req_id, 1, "unsupported_opcode");
                    }, &fatal) && fatal) break;
                continue;
            }
            bool busy = false;
            {
                std::lock_guard<std::mutex> slock(state_mu);
                busy = (by_wire.find(h.req_id) != by_wire.end());
            }
            if (busy) {
                bool fatal = false;
                if (!send_locked([&](ZkipUdsClient& c) {
                        return c.send_err(h.req_id, 5, "busy");
                    }, &fatal) && fatal) break;
                continue;
            }
            ZkipAddReq req;
            if (!decode_add_payload(payload.data(), payload.size(), req) || req.prompt_ids.empty()) {
                bool fatal = false;
                if (!send_locked([&](ZkipUdsClient& c) {
                        return c.send_err(h.req_id, 2, "bad_add_payload");
                    }, &fatal) && fatal) break;
                continue;
            }
            if (req.hdr.mode_id || req.hdr.grammar_mode ||
                !req.schema_keys.empty() || (h.flags & FLAG_HAS_GRAMMAR)) {
                bool fatal = false;
                if (!send_locked([&](ZkipUdsClient& c) {
                        return c.send_err(h.req_id, 3, "unsupported_batch_options");
                    }, &fatal) && fatal) break;
                continue;
            }
            auto id = "m:" + std::to_string(++generation);
            {
                std::lock_guard<std::mutex> slock(state_mu);
                active.emplace(id, h.req_id);
                by_wire.emplace(h.req_id, id);
            }
            add(id, h.flags, req);
        }
    }

public:
    template<class Add, class Cancel, class Quit>
    bool start(const std::string& path, uint32_t max_slots, uint32_t ctx, uint32_t caps,
               Add add, Cancel cancel, Quit quit) {
        std::signal(SIGPIPE, SIG_IGN);
        if (!server.listen_path(path)) return false;
        pollfd fds[] = {{server.fd(), POLLIN, 0}};
        if (::poll(fds, 1, 30000) <= 0 || !(fds[0].revents & POLLIN) ||
            !server.accept_client(client)) return false;
        const timeval timeout{5, 0};
        if (::setsockopt(client.fd(), SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) ||
            ::setsockopt(client.fd(), SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) ||
            !client.send_ready(0, max_slots, ctx, caps)) return false;
        reader = std::thread([this, add, cancel, quit]() {
            read_requests(add, cancel);
            stop();
            quit();
        });
        return true;
    }

    void token(const std::string& id, uint32_t tok, bool thinking,
               const ZkipUdsClient::TokLogprobEntry* lp = nullptr) {
        emit(id, false, [&](auto& c, uint64_t wire) {
            const uint32_t fl = thinking ? FLAG_IN_THINK : 0;
            if (lp) return c.send_tok_with_logprobs(wire, fl, &tok, lp, 1);
            return c.send_tok(wire, fl, &tok, 1);
        });
    }
    void done(const std::string& id, int count, int cached, double pf, double dec, double avg, bool cancelled = false) {
        ZkipDone stats{uint32_t(count), uint32_t(cached), float(pf), float(dec), float(avg)};
        emit(id, true, [&](auto& c, uint64_t wire) {
            return c.send_done(wire, cancelled ? FLAG_CANCELLED : 0, stats);
        });
    }
    void error(const std::string& id, const std::string& message) {
        emit(id, true, [&](auto& c, uint64_t wire) { return c.send_err(wire, 4, message); });
    }
    ~MuxBatchBridge() {
        stop();
        if (reader.joinable()) reader.join();
    }
};

} // namespace zako_ipc
