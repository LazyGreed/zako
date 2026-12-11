#pragma once
#include <string>
#include <vector>
#include <map>
#include <stdexcept>
#include <fstream>
#include <sstream>
#include <cctype>
#include <cstdlib>

namespace lamq {

struct JsonVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } type = J_NULL;
    bool bval = false;
    double nval = 0.0;
    std::string sval;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    bool has(const std::string& k) const { return type == J_OBJ && obj.count(k) > 0; }
    const JsonVal& operator[](const std::string& k) const {
        auto it = obj.find(k);
        if (it == obj.end()) throw std::runtime_error("JSON missing key: " + k);
        return it->second;
    }
    const JsonVal& operator[](size_t i) const { return arr.at(i); }
    int64_t as_i64() const { return (int64_t)nval; }
    int as_int() const { return (int)nval; }
    double as_double() const { return nval; }
    const std::string& as_str() const { return sval; }
    bool as_bool() const { return bval; }
};

class JsonParser {
    const char* s;
    size_t p = 0, n = 0;

    void skip_ws() { while (p < n && std::isspace((unsigned char)s[p])) ++p; }
    char peek() { skip_ws(); return p < n ? s[p] : '\0'; }

    std::string parse_str() {
        skip_ws();
        if (s[p++] != '"') throw std::runtime_error("Expected '\"'");
        std::string out;
        while (p < n && s[p] != '"') {
            if (s[p] == '\\') {
                ++p;
                char c = s[p++];
                if (c == 'n') out.push_back('\n');
                else if (c == 't') out.push_back('\t');
                else if (c == 'r') out.push_back('\r');
                else out.push_back(c);
            } else {
                out.push_back(s[p++]);
            }
        }
        if (p < n) ++p;
        return out;
    }

    JsonVal parse_val() {
        char c = peek();
        JsonVal v;
        if (c == '"') { v.type = JsonVal::J_STR; v.sval = parse_str(); return v; }
        if (c == '{') {
            v.type = JsonVal::J_OBJ; ++p;
            if (peek() == '}') { ++p; return v; }
            while (true) {
                std::string k = parse_str();
                skip_ws();
                if (s[p++] != ':') throw std::runtime_error("Expected ':'");
                v.obj[k] = parse_val();
                char nc = peek();
                if (nc == ',') { ++p; continue; }
                if (nc == '}') { ++p; break; }
                throw std::runtime_error("Expected ',' or '}'");
            }
            return v;
        }
        if (c == '[') {
            v.type = JsonVal::J_ARR; ++p;
            if (peek() == ']') { ++p; return v; }
            while (true) {
                v.arr.push_back(parse_val());
                char nc = peek();
                if (nc == ',') { ++p; continue; }
                if (nc == ']') { ++p; break; }
                throw std::runtime_error("Expected ',' or ']'");
            }
            return v;
        }
        if (c == 't') { v.type = JsonVal::J_BOOL; v.bval = true; p += 4; return v; }
        if (c == 'f') { v.type = JsonVal::J_BOOL; v.bval = false; p += 5; return v; }
        if (c == 'n') { v.type = JsonVal::J_NULL; p += 4; return v; }
        // Number
        v.type = JsonVal::J_NUM;
        char* endp = nullptr;
        v.nval = std::strtod(s + p, &endp);
        p = (size_t)(endp - s);
        return v;
    }

public:
    static JsonVal parse(const std::string& text) {
        JsonParser jp;
        jp.s = text.c_str();
        jp.n = text.size();
        return jp.parse_val();
    }
    static JsonVal parse_file(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("Cannot open JSON: " + path);
        std::stringstream ss;
        ss << f.rdbuf();
        return parse(ss.str());
    }
};

} // namespace lamq
