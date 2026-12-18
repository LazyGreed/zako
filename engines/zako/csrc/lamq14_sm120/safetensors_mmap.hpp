#pragma once
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace lamq {

struct TensorView {
    std::string dtype;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (auto s : shape) n *= s;
        return n;
    }
};

// Minimal, zero-dependency mmap safetensors reader.
class SafetensorsFile {
public:
    SafetensorsFile() = default;
    explicit SafetensorsFile(const std::string& path) { open(path); }
    ~SafetensorsFile() { close(); }

    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;
    SafetensorsFile(SafetensorsFile&& o) noexcept { *this = std::move(o); }
    SafetensorsFile& operator=(SafetensorsFile&& o) noexcept {
        if (this != &o) {
            close();
            fd_ = o.fd_; base_ = o.base_; size_ = o.size_; data_offset_ = o.data_offset_;
            tensors_ = std::move(o.tensors_);
            o.fd_ = -1; o.base_ = nullptr; o.size_ = 0;
        }
        return *this;
    }

    void open(const std::string& path) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("SafetensorsFile: cannot open " + path);
        struct stat st{};
        if (fstat(fd_, &st) != 0) { ::close(fd_); fd_ = -1; throw std::runtime_error("fstat failed: " + path); }
        if (st.st_size < 8) {
            ::close(fd_); fd_ = -1;
            throw std::runtime_error("SafetensorsFile: file too small (< 8 bytes): " + path);
        }
        size_ = static_cast<size_t>(st.st_size);
        base_ = static_cast<const uint8_t*>(::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0));
        if (base_ == MAP_FAILED) { base_ = nullptr; ::close(fd_); fd_ = -1; size_ = 0; throw std::runtime_error("mmap failed: " + path); }
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base_, 8);
        if (hdr_len > size_ - 8) {
            close();
            throw std::runtime_error("SafetensorsFile: header length exceeds file size: " + path);
        }
        data_offset_ = 8 + static_cast<size_t>(hdr_len);
        std::string hdr(reinterpret_cast<const char*>(base_ + 8), static_cast<size_t>(hdr_len));
        try {
            parse_header(hdr);
        } catch (...) {
            close();
            throw;
        }
    }

    void close() {
        if (base_) { ::munmap(const_cast<uint8_t*>(base_), size_); base_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        size_ = 0; data_offset_ = 0;
        tensors_.clear();
    }

    bool has(const std::string& name) const { return tensors_.count(name) > 0; }
    const void* tensor_ptr(const std::string& name) const { return get(name).data; }
    const TensorView& get(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("SafetensorsFile: missing tensor " + name);
        return it->second;
    }
    const std::unordered_map<std::string, TensorView>& all() const { return tensors_; }

private:
    static void skip_ws(const std::string& s, size_t& i) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
    }
    static std::string parse_str(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '"') throw std::runtime_error("JSON: expected string");
        ++i;
        std::string out;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) { ++i; out.push_back(s[i++]); }
            else out.push_back(s[i++]);
        }
        if (i < s.size()) ++i;
        return out;
    }
    static int64_t parse_int(const std::string& s, size_t& i) {
        skip_ws(s, i);
        size_t start = i;
        if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        return std::stoll(s.substr(start, i - start));
    }
    static void skip_val(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size()) return;
        if (s[i] == '"') { parse_str(s, i); return; }
        if (s[i] == '{') {
            ++i;
            while (i < s.size()) {
                skip_ws(s, i);
                if (s[i] == '}') { ++i; return; }
                parse_str(s, i); skip_ws(s, i); if (s[i] == ':') ++i;
                skip_val(s, i); skip_ws(s, i); if (s[i] == ',') ++i;
            }
            return;
        }
        if (s[i] == '[') {
            ++i;
            while (i < s.size()) {
                skip_ws(s, i);
                if (s[i] == ']') { ++i; return; }
                skip_val(s, i); skip_ws(s, i); if (s[i] == ',') ++i;
            }
            return;
        }
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
    }

    void parse_header(const std::string& s) {
        size_t i = 0; skip_ws(s, i);
        if (i >= s.size() || s[i] != '{') return;
        ++i;
        while (i < s.size()) {
            skip_ws(s, i);
            if (i >= s.size() || s[i] == '}') break;
            std::string key = parse_str(s, i);
            skip_ws(s, i); if (i < s.size() && s[i] == ':') ++i;
            if (key == "__metadata__") {
                skip_val(s, i);
            } else {
                skip_ws(s, i); if (s[i] == '{') ++i;
                TensorView tv;
                uint64_t off0 = 0, off1 = 0;
                while (i < s.size()) {
                    skip_ws(s, i);
                    if (s[i] == '}') { ++i; break; }
                    std::string fk = parse_str(s, i);
                    skip_ws(s, i); if (s[i] == ':') ++i;
                    if (fk == "dtype") {
                        tv.dtype = parse_str(s, i);
                    } else if (fk == "shape") {
                        skip_ws(s, i); if (s[i] == '[') ++i;
                        while (i < s.size()) {
                            skip_ws(s, i);
                            if (s[i] == ']') { ++i; break; }
                            tv.shape.push_back(parse_int(s, i));
                            skip_ws(s, i); if (s[i] == ',') ++i;
                        }
                    } else if (fk == "data_offsets") {
                        skip_ws(s, i); if (s[i] == '[') ++i;
                        off0 = static_cast<uint64_t>(parse_int(s, i));
                        skip_ws(s, i); if (s[i] == ',') ++i;
                        off1 = static_cast<uint64_t>(parse_int(s, i));
                        skip_ws(s, i); if (s[i] == ']') ++i;
                    } else {
                        skip_val(s, i);
                    }
                    skip_ws(s, i); if (s[i] == ',') ++i;
                }
                if (off0 > off1 || off1 > size_ - data_offset_) {
                    throw std::runtime_error("SafetensorsFile: tensor data_offsets out of bounds for " + key);
                }
                tv.data = base_ + data_offset_ + off0;
                tv.nbytes = static_cast<size_t>(off1 - off0);
                tensors_.emplace(std::move(key), std::move(tv));
            }
            skip_ws(s, i); if (i < s.size() && s[i] == ',') ++i;
        }
    }

    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
    size_t data_offset_ = 0;
    std::unordered_map<std::string, TensorView> tensors_;
};

} // namespace lamq
