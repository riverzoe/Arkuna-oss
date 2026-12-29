#include "arkuna/runtime/json_grammar.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace arkuna {
namespace runtime {

// ============================================================================
// JsonValue helpers & RFC 8259 parser
// ============================================================================

const JsonValue* JsonValue::get(const char* key) const noexcept {
    if (type != Type::Object || !key) return nullptr;
    for (size_t i = 0; i < obj_keys.size(); ++i) {
        if (obj_keys[i] == key) return &obj_vals[i];
    }
    return nullptr;
}

const JsonValue* JsonValue::get(const std::string& key) const noexcept {
    return get(key.c_str());
}

namespace {

inline bool is_json_ws(uint8_t c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

inline int hex_digit_val(uint8_t c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

inline void append_utf8(uint32_t cp, std::string& out) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

inline int encode_utf8_bytes(uint32_t cp, uint8_t out[4]) noexcept {
    if (cp <= 0x7Fu) {
        out[0] = static_cast<uint8_t>(cp);
        return 1;
    } else if (cp <= 0x7FFu) {
        out[0] = static_cast<uint8_t>(0xC0u | (cp >> 6));
        out[1] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
        return 2;
    } else if (cp <= 0xFFFFu) {
        out[0] = static_cast<uint8_t>(0xE0u | (cp >> 12));
        out[1] = static_cast<uint8_t>(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
        return 3;
    } else if (cp <= 0x10FFFFu) {
        out[0] = static_cast<uint8_t>(0xF0u | (cp >> 18));
        out[1] = static_cast<uint8_t>(0x80u | ((cp >> 12) & 0x3Fu));
        out[2] = static_cast<uint8_t>(0x80u | ((cp >> 6) & 0x3Fu));
        out[3] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
        return 4;
    }
    return 0;
}

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src) {}

    bool parse(JsonValue& out, std::string* err) {
        skip_ws();
        if (!parse_value(out, 0, err)) return false;
        skip_ws();
        if (pos_ != s_.size()) {
            set_err(err, "trailing characters after JSON value");
            return false;
        }
        return true;
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    static void set_err(std::string* err, const std::string& msg) {
        if (err) *err = msg;
    }

    void skip_ws() noexcept {
        while (pos_ < s_.size() && is_json_ws(static_cast<uint8_t>(s_[pos_]))) ++pos_;
    }

    bool parse_hex4(uint16_t& out) noexcept {
        if (pos_ + 4 > s_.size()) return false;
        uint16_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const int d = hex_digit_val(static_cast<uint8_t>(s_[pos_ + i]));
            if (d < 0) return false;
            v = static_cast<uint16_t>((v << 4) | d);
        }
        pos_ += 4;
        out = v;
        return true;
    }

    bool parse_string(std::string& out, std::string* err) {
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            set_err(err, "expected '\"'");
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const uint8_t c = static_cast<uint8_t>(s_[pos_++]);
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) {
                    set_err(err, "unterminated escape");
                    return false;
                }
                const char e = s_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint16_t u1 = 0;
                        if (!parse_hex4(u1)) {
                            set_err(err, "invalid \\uXXXX escape");
                            return false;
                        }
                        if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                            if (pos_ + 2 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                                pos_ += 2;
                                uint16_t u2 = 0;
                                if (!parse_hex4(u2) || u2 < 0xDC00u || u2 > 0xDFFFu) {
                                    set_err(err, "invalid UTF-16 low surrogate");
                                    return false;
                                }
                                const uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                                append_utf8(cp, out);
                            } else {
                                set_err(err, "unpaired UTF-16 high surrogate");
                                return false;
                            }
                        } else if (u1 >= 0xDC00u && u1 <= 0xDFFFu) {
                            set_err(err, "unpaired UTF-16 low surrogate");
                            return false;
                        } else {
                            append_utf8(u1, out);
                        }
                        break;
                    }
                    default:
                        set_err(err, "invalid escape character");
                        return false;
                }
            } else if (c < 0x20u) {
                set_err(err, "unescaped control character in string");
                return false;
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        set_err(err, "unterminated string");
        return false;
    }

    bool parse_number(JsonValue& out, std::string* err) {
        const size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size()) {
            set_err(err, "invalid number");
            return false;
        }
        bool has_frac_exp = false;
        if (s_[pos_] == '0') {
            ++pos_;
        } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        } else {
            set_err(err, "invalid number");
            return false;
        }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            has_frac_exp = true;
            ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
                set_err(err, "invalid fraction in number");
                return false;
            }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            has_frac_exp = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
                set_err(err, "invalid exponent in number");
                return false;
            }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        out.type = JsonValue::Type::Number;
        out.raw_num = s_.substr(start, pos_ - start);
        char* endp = nullptr;
        out.num_val = std::strtod(out.raw_num.c_str(), &endp);
        out.is_int = !has_frac_exp;
        if (out.is_int) {
            errno = 0;
            char* iend = nullptr;
            const long long iv = std::strtoll(out.raw_num.c_str(), &iend, 10);
            if (errno == 0 && iend && *iend == '\0') out.int_val = static_cast<int64_t>(iv);
            else out.is_int = false;
        }
        return true;
    }

    bool parse_value(JsonValue& out, int depth, std::string* err) {
        if (depth > 128) {
            set_err(err, "JSON nesting depth exceeded");
            return false;
        }
        skip_ws();
        if (pos_ >= s_.size()) {
            set_err(err, "unexpected EOF");
            return false;
        }
        const char c = s_[pos_];
        if (c == '"') {
            out.type = JsonValue::Type::String;
            return parse_string(out.str_val, err);
        }
        if (c == '{') {
            ++pos_;
            out.type = JsonValue::Type::Object;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            while (true) {
                skip_ws();
                std::string k;
                if (!parse_string(k, err)) return false;
                skip_ws();
                if (pos_ >= s_.size() || s_[pos_] != ':') {
                    set_err(err, "expected ':' after object key");
                    return false;
                }
                ++pos_;
                JsonValue v;
                if (!parse_value(v, depth + 1, err)) return false;
                out.obj_keys.push_back(std::move(k));
                out.obj_vals.push_back(std::move(v));
                skip_ws();
                if (pos_ >= s_.size()) {
                    set_err(err, "unterminated object");
                    return false;
                }
                if (s_[pos_] == '}') {
                    ++pos_;
                    return true;
                }
                if (s_[pos_] != ',') {
                    set_err(err, "expected ',' or '}' in object");
                    return false;
                }
                ++pos_;
            }
        }
        if (c == '[') {
            ++pos_;
            out.type = JsonValue::Type::Array;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            while (true) {
                JsonValue v;
                if (!parse_value(v, depth + 1, err)) return false;
                out.arr_val.push_back(std::move(v));
                skip_ws();
                if (pos_ >= s_.size()) {
                    set_err(err, "unterminated array");
                    return false;
                }
                if (s_[pos_] == ']') {
                    ++pos_;
                    return true;
                }
                if (s_[pos_] != ',') {
                    set_err(err, "expected ',' or ']' in array");
                    return false;
                }
                ++pos_;
            }
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            out.type = JsonValue::Type::Bool;
            out.bool_val = true;
            return true;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            out.type = JsonValue::Type::Bool;
            out.bool_val = false;
            return true;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            out.type = JsonValue::Type::Null;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out, err);
        }
        set_err(err, "unexpected character in JSON");
        return false;
    }
};

void serialize_json_str(const std::string& s, std::string& out) {
    out.push_back('"');
    for (uint8_t c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

void serialize_json_impl(const JsonValue& v, std::string& out) {
    switch (v.type) {
        case JsonValue::Type::Null:   out += "null"; break;
        case JsonValue::Type::Bool:   out += v.bool_val ? "true" : "false"; break;
        case JsonValue::Type::Number:
            if (!v.raw_num.empty()) out += v.raw_num;
            else {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.17g", v.num_val);
                out += buf;
            }
            break;
        case JsonValue::Type::String: serialize_json_str(v.str_val, out); break;
        case JsonValue::Type::Array:
            out.push_back('[');
            for (size_t i = 0; i < v.arr_val.size(); ++i) {
                if (i) out.push_back(',');
                serialize_json_impl(v.arr_val[i], out);
            }
            out.push_back(']');
            break;
        case JsonValue::Type::Object:
            out.push_back('{');
            for (size_t i = 0; i < v.obj_keys.size(); ++i) {
                if (i) out.push_back(',');
                serialize_json_str(v.obj_keys[i], out);
                out.push_back(':');
                serialize_json_impl(v.obj_vals[i], out);
            }
            out.push_back('}');
            break;
    }
}

// ============================================================================
// UTF-8 validation & GPT-2 ByteLevel decoder helpers
// ============================================================================

inline bool is_complete_valid_utf8(const uint8_t* data, size_t len) noexcept {
    size_t i = 0;
    while (i < len) {
        const uint8_t b0 = data[i];
        if (b0 < 0x80u) {
            ++i;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1 >= len) return false;
            if ((data[i + 1] & 0xC0u) != 0x80u) return false;
            i += 2;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2 >= len) return false;
            const uint8_t b1 = data[i + 1];
            const uint8_t b2 = data[i + 2];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
            if (b0 == 0xE0u && b1 < 0xA0u) return false; // overlong
            if (b0 == 0xEDu && b1 > 0x9Fu) return false; // surrogate
            i += 3;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3 >= len) return false;
            const uint8_t b1 = data[i + 1];
            const uint8_t b2 = data[i + 2];
            const uint8_t b3 = data[i + 3];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
            if (b0 == 0xF0u && b1 < 0x90u) return false; // overlong
            if (b0 == 0xF4u && b1 > 0x8Fu) return false; // > U+10FFFF
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

void build_gpt2_unicode_to_byte(int16_t u2b[512]) noexcept {
    for (int i = 0; i < 512; ++i) u2b[i] = -1;
    bool present[256] = {};
    for (int b = 33; b <= 126; ++b) { u2b[b] = static_cast<int16_t>(b); present[b] = true; }
    for (int b = 161; b <= 172; ++b) { u2b[b] = static_cast<int16_t>(b); present[b] = true; }
    for (int b = 174; b <= 255; ++b) { u2b[b] = static_cast<int16_t>(b); present[b] = true; }
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (!present[b]) {
            u2b[256 + n] = static_cast<int16_t>(b);
            ++n;
        }
    }
}

bool decode_utf8_next(const std::string& s, size_t& pos, uint32_t& out_cp) noexcept {
    if (pos >= s.size()) return false;
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        out_cp = b0;
        ++pos;
        return true;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
        out_cp = ((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3Fu);
        pos += 2;
        return true;
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
        out_cp = ((b0 & 0x0Fu) << 12) |
                 ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 6) |
                 (static_cast<uint8_t>(s[pos + 2]) & 0x3Fu);
        pos += 3;
        return true;
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
        out_cp = ((b0 & 0x07u) << 18) |
                 ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 12) |
                 ((static_cast<uint8_t>(s[pos + 2]) & 0x3Fu) << 6) |
                 (static_cast<uint8_t>(s[pos + 3]) & 0x3Fu);
        pos += 4;
        return true;
    }
    ++pos;
    return false;
}

bool has_byte_level_decoder(const JsonValue* dec) noexcept {
    if (!dec || !dec->is_object()) return false;
    const JsonValue* t = dec->get("type");
    if (t && t->is_string() && t->str_val == "ByteLevel") return true;
    const JsonValue* arr = dec->get("decoders");
    if (arr && arr->is_array()) {
        for (const auto& item : arr->arr_val) {
            if (has_byte_level_decoder(&item)) return true;
        }
    }
    return false;
}

void decode_vocab_token_bytes(
    const std::string& raw,
    bool is_byte_level,
    const int16_t u2b[512],
    std::vector<uint8_t>& out)
{
    out.clear();
    if (is_byte_level) {
        size_t pos = 0;
        bool ok = true;
        out.reserve(raw.size());
        while (pos < raw.size()) {
            uint32_t cp = 0;
            if (!decode_utf8_next(raw, pos, cp) || cp >= 512 || u2b[cp] < 0) {
                ok = false;
                break;
            }
            out.push_back(static_cast<uint8_t>(u2b[cp]));
        }
        if (ok) return;
        out.clear();
    }
    // Fallback: <0xXX> byte fallback token
    if (raw.size() == 6 && raw[0] == '<' && raw[1] == '0' && raw[2] == 'x' && raw[5] == '>') {
        const int hi = hex_digit_val(static_cast<uint8_t>(raw[3]));
        const int lo = hex_digit_val(static_cast<uint8_t>(raw[4]));
        if (hi >= 0 && lo >= 0) {
            out.push_back(static_cast<uint8_t>((hi << 4) | lo));
            return;
        }
    }
    // SentencePiece U+2581 (\xE2\x96\x81) -> ASCII space
    for (size_t i = 0; i < raw.size();) {
        if (i + 2 < raw.size() &&
            static_cast<uint8_t>(raw[i]) == 0xE2u &&
            static_cast<uint8_t>(raw[i + 1]) == 0x96u &&
            static_cast<uint8_t>(raw[i + 2]) == 0x81u) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(static_cast<uint8_t>(raw[i++]));
        }
    }
}

} // namespace

bool parse_json(const std::string& input, JsonValue& out, std::string* out_err) {
    JsonParser p(input);
    return p.parse(out, out_err);
}

std::string serialize_json_canonical(const JsonValue& v) {
    std::string out;
    serialize_json_impl(v, out);
    return out;
}

// ============================================================================
// VocabByteTable
// ============================================================================

std::string VocabByteTable::resolve_tokenizer_json_path(const std::string& path_or_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p(path_or_dir);
    if (fs::is_regular_file(p, ec)) return p.string();
    fs::path c1 = p / "tokenizer.json";
    if (fs::is_regular_file(c1, ec)) return c1.string();
    fs::path c2 = p / "tokenizer-compat" / "tokenizer.json";
    if (fs::is_regular_file(c2, ec)) return c2.string();
    return "";
}

bool VocabByteTable::load_from_file(
    const std::string& path_or_dir,
    const std::vector<int32_t>& extra_eos_ids,
    size_t padded_vocab_size,
    std::string* out_err)
{
    const std::string resolved = resolve_tokenizer_json_path(path_or_dir);
    if (resolved.empty()) {
        if (out_err) *out_err = "tokenizer.json not found at " + path_or_dir;
        return false;
    }

    std::ifstream ifs(resolved, std::ios::binary);
    if (!ifs) {
        if (out_err) *out_err = "failed to open " + resolved;
        return false;
    }
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

    JsonValue root;
    if (!parse_json(content, root, out_err)) return false;

    const JsonValue* model = root.get("model");
    const JsonValue* vocab_obj = model ? model->get("vocab") : nullptr;
    if (!vocab_obj || !vocab_obj->is_object()) {
        if (out_err) *out_err = "tokenizer.json missing model.vocab object";
        return false;
    }

    is_byte_level_ = has_byte_level_decoder(root.get("decoder"));
    int16_t u2b[512];
    build_gpt2_unicode_to_byte(u2b);

    int32_t max_id = -1;
    for (size_t i = 0; i < vocab_obj->obj_keys.size(); ++i) {
        const auto& val = vocab_obj->obj_vals[i];
        if (val.is_number() && val.int_val > max_id) {
            max_id = static_cast<int32_t>(val.int_val);
        }
    }
    const JsonValue* added = root.get("added_tokens");
    if (added && added->is_array()) {
        for (const auto& a : added->arr_val) {
            const JsonValue* idv = a.get("id");
            if (idv && idv->is_number() && idv->int_val > max_id) {
                max_id = static_cast<int32_t>(idv->int_val);
            }
        }
    }
    if (max_id < 0) {
        if (out_err) *out_err = "tokenizer.json contains empty vocab";
        return false;
    }

    resolved_path_ = resolved;
    vocab_size_ = std::max<size_t>(static_cast<size_t>(max_id) + 1, padded_vocab_size);
    words_per_row_ = static_cast<int32_t>((vocab_size_ + 31) / 32);

    std::vector<std::vector<uint8_t>> tmp_bytes(vocab_size_);
    is_special_.assign(vocab_size_, 1);

    std::vector<uint8_t> decoded;
    for (size_t i = 0; i < vocab_obj->obj_keys.size(); ++i) {
        const auto& key = vocab_obj->obj_keys[i];
        const auto& val = vocab_obj->obj_vals[i];
        if (!val.is_number()) continue;
        const int64_t id = val.int_val;
        if (id < 0 || static_cast<size_t>(id) >= vocab_size_) continue;
        decode_vocab_token_bytes(key, is_byte_level_, u2b, decoded);
        tmp_bytes[static_cast<size_t>(id)] = decoded;
        is_special_[static_cast<size_t>(id)] = 0;
    }

    std::vector<int32_t> auto_eos;
    if (added && added->is_array()) {
        for (const auto& a : added->arr_val) {
            const JsonValue* idv = a.get("id");
            const JsonValue* ctv = a.get("content");
            const JsonValue* spv = a.get("special");
            if (!idv || !idv->is_number() || !ctv || !ctv->is_string()) continue;
            const int64_t id = idv->int_val;
            if (id < 0 || static_cast<size_t>(id) >= vocab_size_) continue;
            const bool sp = spv && spv->is_bool() && spv->bool_val;
            if (sp) {
                tmp_bytes[static_cast<size_t>(id)].clear();
                is_special_[static_cast<size_t>(id)] = 1;
            } else {
                // Non-special added_tokens represent literal UTF-8 content, NOT ByteLevel-encoded
                tmp_bytes[static_cast<size_t>(id)].assign(ctv->str_val.begin(), ctv->str_val.end());
                is_special_[static_cast<size_t>(id)] = 0;
            }
            const std::string& tok_s = ctv->str_val;
            if (tok_s == "<|im_end|>" || tok_s == "<|endoftext|>" || tok_s == "<|eot|>" ||
                tok_s == "<|end_of_text|>" || tok_s == "</s>") {
                auto_eos.push_back(static_cast<int32_t>(id));
            }
        }
    }

    // Flatten byte pool
    size_t total_bytes = 0;
    for (const auto& v : tmp_bytes) total_bytes += v.size();
    byte_pool_.clear();
    byte_pool_.reserve(total_bytes);
    tok_offset_.assign(vocab_size_, 0);
    tok_len_.assign(vocab_size_, 0);
    for (size_t id = 0; id < vocab_size_; ++id) {
        tok_offset_[id] = static_cast<uint32_t>(byte_pool_.size());
        tok_len_[id] = static_cast<uint32_t>(tmp_bytes[id].size());
        byte_pool_.insert(byte_pool_.end(), tmp_bytes[id].begin(), tmp_bytes[id].end());
    }

    // EOS set
    eos_token_ids_.clear();
    const auto& src_eos = !extra_eos_ids.empty() ? extra_eos_ids : auto_eos;
    for (int32_t e : src_eos) {
        if (e >= 0 && static_cast<size_t>(e) < vocab_size_) {
            if (std::find(eos_token_ids_.begin(), eos_token_ids_.end(), e) == eos_token_ids_.end()) {
                eos_token_ids_.push_back(e);
            }
        }
    }

    // Precompute masks & buckets
    all_valid_bitmask_.assign(static_cast<size_t>(words_per_row_), 0xFFFFFFFFu);
    if ((vocab_size_ & 31) != 0 && words_per_row_ > 0) {
        all_valid_bitmask_.back() = (1u << (vocab_size_ & 31)) - 1u;
    }
    pure_ws_bitmask_.assign(static_cast<size_t>(words_per_row_), 0u);
    free_string_safe_bitmask_.assign(static_cast<size_t>(words_per_row_), 0u);
    pure_ws_tokens_.clear();
    string_nontrivial_tokens_.clear();
    for (int b = 0; b < 256; ++b) {
        no_ws_buckets_[b].clear();
        leading_ws_buckets_[b].clear();
    }

    for (size_t id = 0; id < vocab_size_; ++id) {
        if (is_special_[id]) continue;
        const uint32_t len = tok_len_[id];
        if (len == 0) continue;
        const uint8_t* ptr = byte_pool_.data() + tok_offset_[id];

        // Leading whitespace buckets
        uint32_t ws_prefix = 0;
        while (ws_prefix < len && is_json_ws(ptr[ws_prefix])) ++ws_prefix;
        if (ws_prefix == len) {
            pure_ws_tokens_.push_back(PureWsToken{static_cast<int32_t>(id), len});
            set_bit(pure_ws_bitmask_.data(), static_cast<int32_t>(id));
        } else if (ws_prefix == 0) {
            no_ws_buckets_[ptr[0]].push_back(static_cast<int32_t>(id));
        } else {
            leading_ws_buckets_[ptr[ws_prefix]].push_back(static_cast<int32_t>(id));
        }

        // Unconstrained string fast path
        bool has_ctrl = false;
        bool has_quote = false;
        bool has_bslash = false;
        bool ctrl_before_quote = false;
        for (uint32_t i = 0; i < len; ++i) {
            const uint8_t c = ptr[i];
            if (c < 0x20u) {
                has_ctrl = true;
                if (!has_quote) ctrl_before_quote = true;
            } else if (c == '"') {
                has_quote = true;
            } else if (c == '\\') {
                has_bslash = true;
            }
        }
        if (!has_ctrl && !has_quote && !has_bslash && is_complete_valid_utf8(ptr, len)) {
            set_bit(free_string_safe_bitmask_.data(), static_cast<int32_t>(id));
        } else if (!ctrl_before_quote) {
            string_nontrivial_tokens_.push_back(static_cast<int32_t>(id));
        }
    }
    return true;
}

// ============================================================================
// PdaFrame equality & PDA transition helpers
// ============================================================================

bool PdaFrame::operator==(const PdaFrame& o) const noexcept {
    if (kind != o.kind || node_idx != o.node_idx) return false;
    switch (kind) {
        case FrameKind::RootDone:
            return ws_budget == o.ws_budget;
        case FrameKind::ValueStart:
            return ws_budget == o.ws_budget;
        case FrameKind::Object:
            return obj_phase == o.obj_phase &&
                   ws_budget == o.ws_budget &&
                   seen_lo == o.seen_lo && seen_hi == o.seen_hi &&
                   esc == o.esc && utf8_rem == o.utf8_rem && utf8_kind == o.utf8_kind &&
                   esc_u_val == o.esc_u_val && high_surr == o.high_surr &&
                   key_match_lo == o.key_match_lo && key_match_hi == o.key_match_hi &&
                   key_pos == o.key_pos && pending_prop == o.pending_prop &&
                   key_can_be_additional == o.key_can_be_additional;
        case FrameKind::Array:
            return arr_phase == o.arr_phase && arr_count == o.arr_count && ws_budget == o.ws_budget;
        case FrameKind::String:
            return esc == o.esc && utf8_rem == o.utf8_rem && utf8_kind == o.utf8_kind &&
                   esc_u_val == o.esc_u_val && high_surr == o.high_surr;
        case FrameKind::EnumString:
            return esc == o.esc && utf8_rem == o.utf8_rem && utf8_kind == o.utf8_kind &&
                   esc_u_val == o.esc_u_val && high_surr == o.high_surr &&
                   enum_pos == o.enum_pos &&
                   enum_mask_lo == o.enum_mask_lo && enum_mask_hi == o.enum_mask_hi;
        case FrameKind::Number:
            return num_phase == o.num_phase && allow_frac_exp == o.allow_frac_exp;
        case FrameKind::Literal:
            return lit_pos == o.lit_pos;
    }
    return false;
}

namespace {

inline bool bit128_get(uint64_t lo, uint64_t hi, int idx) noexcept {
    if (idx < 0 || idx >= 128) return false;
    return idx < 64 ? (((lo >> idx) & 1ULL) != 0ULL) : (((hi >> (idx - 64)) & 1ULL) != 0ULL);
}

inline void bit128_set(uint64_t& lo, uint64_t& hi, int idx) noexcept {
    if (idx < 0 || idx >= 128) return;
    if (idx < 64) lo |= (1ULL << idx);
    else hi |= (1ULL << (idx - 64));
}

inline void bit128_clear(uint64_t& lo, uint64_t& hi, int idx) noexcept {
    if (idx < 0 || idx >= 128) return;
    if (idx < 64) lo &= ~(1ULL << idx);
    else hi &= ~(1ULL << (idx - 64));
}

inline void bit128_fill_n(uint64_t& lo, uint64_t& hi, size_t n) noexcept {
    if (n == 0) { lo = 0; hi = 0; }
    else if (n < 64) { lo = (1ULL << n) - 1ULL; hi = 0; }
    else if (n == 64) { lo = ~0ULL; hi = 0; }
    else if (n < 128) { lo = ~0ULL; hi = (1ULL << (n - 64)) - 1ULL; }
    else { lo = ~0ULL; hi = ~0ULL; }
}

struct BranchSet {
    union {
        char uninit_;
        PdaBranch items[JsonGrammarState::MAX_BRANCHES];
    };
    int count = 0;

    BranchSet() noexcept : uninit_(0), count(0) {}
    ~BranchSet() noexcept {}
    BranchSet(const BranchSet& o) noexcept : count(o.count) {
        for (int i = 0; i < count; ++i) items[i] = o.items[i];
    }
    BranchSet& operator=(const BranchSet& o) noexcept {
        if (this != &o) {
            count = o.count;
            for (int i = 0; i < count; ++i) items[i] = o.items[i];
        }
        return *this;
    }

    void clear() noexcept { count = 0; }

    void push_unique(const PdaBranch& b) noexcept {
        for (int i = 0; i < count; ++i) {
            if (items[i] == b) return;
        }
        if (count < JsonGrammarState::MAX_BRANCHES) {
            items[count++] = b;
        }
    }
};

// Advance UTF-8 validator inside a JSON string.
// Returns: 1 = ok (emits byte to string matcher), 0 = invalid byte.
inline int advance_utf8_byte(PdaFrame& f, uint8_t b) noexcept {
    if (f.utf8_rem > 0) {
        if ((b & 0xC0u) != 0x80u) return 0;
        switch (f.utf8_kind) {
            case 1: if (b < 0xA0u) return 0; break;
            case 2: if (b > 0x9Fu) return 0; break;
            case 3: if (b < 0x90u) return 0; break;
            case 4: if (b > 0x8Fu) return 0; break;
            default: break;
        }
        f.utf8_kind = 0;
        --f.utf8_rem;
        return 1;
    }
    if (b < 0x80u) return 1;
    if (b >= 0xC2u && b <= 0xDFu) { f.utf8_rem = 1; f.utf8_kind = 0; return 1; }
    if (b >= 0xE0u && b <= 0xEFu) {
        f.utf8_rem = 2;
        f.utf8_kind = (b == 0xE0u) ? 1 : (b == 0xEDu ? 2 : 0);
        return 1;
    }
    if (b >= 0xF0u && b <= 0xF4u) {
        f.utf8_rem = 3;
        f.utf8_kind = (b == 0xF0u) ? 3 : (b == 0xF4u ? 4 : 0);
        return 1;
    }
    return 0;
}

// Feed decoded byte(s) into EnumString matcher
inline bool match_enum_decoded_bytes(PdaFrame& f, const SchemaNode& node, const uint8_t* bytes, int nbytes) noexcept {
    for (int k = 0; k < nbytes; ++k) {
        const uint8_t c = bytes[k];
        const uint16_t pos = f.enum_pos;
        uint64_t nlo = 0, nhi = 0;
        const size_t n = std::min<size_t>(node.enum_strings.size(), 128);
        for (size_t i = 0; i < n; ++i) {
            if (!bit128_get(f.enum_mask_lo, f.enum_mask_hi, static_cast<int>(i))) continue;
            const auto& val = node.enum_strings[i];
            if (pos < val.size() && static_cast<uint8_t>(val[pos]) == c) {
                bit128_set(nlo, nhi, static_cast<int>(i));
            }
        }
        if (nlo == 0 && nhi == 0) return false;
        f.enum_mask_lo = nlo;
        f.enum_mask_hi = nhi;
        f.enum_pos = static_cast<uint16_t>(pos + 1);
    }
    return true;
}

inline bool enum_can_close(const PdaFrame& f, const SchemaNode& node) noexcept {
    const size_t n = std::min<size_t>(node.enum_strings.size(), 128);
    for (size_t i = 0; i < n; ++i) {
        if (!bit128_get(f.enum_mask_lo, f.enum_mask_hi, static_cast<int>(i))) continue;
        if (node.enum_strings[i].size() == f.enum_pos) return true;
    }
    return false;
}

// Feed decoded byte(s) into Object key matcher
inline bool match_key_decoded_bytes(PdaFrame& f, const SchemaNode& node, const uint8_t* bytes, int nbytes) noexcept {
    for (int k = 0; k < nbytes; ++k) {
        const uint8_t c = bytes[k];
        const uint16_t pos = f.key_pos;
        uint64_t nlo = 0, nhi = 0;
        const size_t n = std::min<size_t>(node.prop_names.size(), 128);
        for (size_t i = 0; i < n; ++i) {
            if (!bit128_get(f.key_match_lo, f.key_match_hi, static_cast<int>(i))) continue;
            const auto& name = node.prop_names[i];
            if (pos < name.size() && static_cast<uint8_t>(name[pos]) == c) {
                bit128_set(nlo, nhi, static_cast<int>(i));
            }
        }
        f.key_match_lo = nlo;
        f.key_match_hi = nhi;
        f.key_pos = static_cast<uint16_t>(pos + 1);
        if (!f.key_can_be_additional && nlo == 0 && nhi == 0) return false;
    }
    return true;
}

// Step a JSON string's escape / UTF-8 state machine on raw byte `b`.
// Returns: 0 = reject, 1 = consumed (still inside string), 2 = closing '"' consumed.
// If `out_decoded_len > 0`, `out_decoded[0..len-1]` contains the decoded UTF-8 byte(s).
inline int step_json_string_byte(
    PdaFrame& f, uint8_t b, uint8_t out_decoded[4], int& out_decoded_len) noexcept
{
    out_decoded_len = 0;
    if (f.esc == EscState::None) {
        if (f.utf8_rem == 0) {
            if (f.high_surr != 0) {
                // High surrogate MUST be followed by \uDC00..\uDFFF
                if (b != '\\') return 0;
                f.esc = EscState::EscChar;
                return 1;
            }
            if (b == '"') return 2;
            if (b == '\\') {
                f.esc = EscState::EscChar;
                return 1;
            }
            if (b < 0x20u) return 0;
        }
        if (!advance_utf8_byte(f, b)) return 0;
        out_decoded[0] = b;
        out_decoded_len = 1;
        return 1;
    }
    if (f.esc == EscState::EscChar) {
        if (f.high_surr != 0 && b != 'u') return 0;
        switch (b) {
            case '"':  out_decoded[0] = '"';  out_decoded_len = 1; f.esc = EscState::None; return 1;
            case '\\': out_decoded[0] = '\\'; out_decoded_len = 1; f.esc = EscState::None; return 1;
            case '/':  out_decoded[0] = '/';  out_decoded_len = 1; f.esc = EscState::None; return 1;
            case 'b':  out_decoded[0] = '\b'; out_decoded_len = 1; f.esc = EscState::None; return 1;
            case 'f':  out_decoded[0] = '\f'; out_decoded_len = 1; f.esc = EscState::None; return 1;
            case 'n':  out_decoded[0] = '\n'; out_decoded_len = 1; f.esc = EscState::None; return 1;
            case 'r':  out_decoded[0] = '\r'; out_decoded_len = 1; f.esc = EscState::None; return 1;
            case 't':  out_decoded[0] = '\t'; out_decoded_len = 1; f.esc = EscState::None; return 1;
            case 'u':  f.esc = EscState::EscU0; f.esc_u_val = 0; return 1;
            default:   return 0;
        }
    }
    const int d = hex_digit_val(b);
    if (d < 0) return 0;
    f.esc_u_val = static_cast<uint16_t>((f.esc_u_val << 4) | d);
    if (f.esc == EscState::EscU0) { f.esc = EscState::EscU1; return 1; }
    if (f.esc == EscState::EscU1) { f.esc = EscState::EscU2; return 1; }
    if (f.esc == EscState::EscU2) { f.esc = EscState::EscU3; return 1; }
    // EscU3 completed 4 hex digits
    const uint16_t u = f.esc_u_val;
    f.esc = EscState::None;
    f.esc_u_val = 0;
    if (f.high_surr != 0) {
        if (u < 0xDC00u || u > 0xDFFFu) return 0;
        const uint32_t cp = 0x10000u + (((f.high_surr - 0xD800u) << 10) | (u - 0xDC00u));
        f.high_surr = 0;
        out_decoded_len = encode_utf8_bytes(cp, out_decoded);
        return 1;
    }
    if (u >= 0xD800u && u <= 0xDBFFu) {
        f.high_surr = u;
        return 1;
    }
    if (u >= 0xDC00u && u <= 0xDFFFu) {
        return 0;
    }
    out_decoded_len = encode_utf8_bytes(u, out_decoded);
    return 1;
}

// Forward declaration
void step_branch_byte(
    const CompiledJsonGrammar& g,
    const PdaBranch& br,
    uint8_t b,
    BranchSet& out,
    int recurse_depth = 0) noexcept;

inline void pop_and_step(
    const CompiledJsonGrammar& g,
    const PdaBranch& br,
    uint8_t b,
    BranchSet& out,
    int recurse_depth) noexcept
{
    if (br.depth <= 1) return;
    PdaBranch next = br;
    --next.depth;
    step_branch_byte(g, next, b, out, recurse_depth + 1);
}

inline void pop_only(const PdaBranch& br, BranchSet& out) noexcept {
    if (br.depth <= 1) return;
    PdaBranch next = br;
    --next.depth;
    out.push_unique(next);
}

inline void start_value_for_node(
    const CompiledJsonGrammar& g,
    const PdaBranch& base_br,
    int32_t node_idx,
    uint8_t b,
    BranchSet& out,
    int recurse_depth) noexcept
{
    if (recurse_depth > 16 || base_br.depth >= PdaBranch::MAX_DEPTH) return;
    const auto& nodes = g.nodes();
    if (node_idx < 0 || static_cast<size_t>(node_idx) >= nodes.size()) return;
    const SchemaNode& node = nodes[static_cast<size_t>(node_idx)];

    switch (node.kind) {
        case SchemaKind::Union:
            for (int32_t child : node.branches) {
                start_value_for_node(g, base_br, child, b, out, recurse_depth + 1);
            }
            return;
        case SchemaKind::Any: {
            if (b == '{') {
                PdaBranch br = base_br;
                PdaFrame f{};
                f.kind = FrameKind::Object;
                f.node_idx = g.any_node();
                f.obj_phase = ObjPhase::KeyOrEnd;
                br.frames[br.depth++] = f;
                out.push_unique(br);
            } else if (b == '[') {
                PdaBranch br = base_br;
                PdaFrame f{};
                f.kind = FrameKind::Array;
                f.node_idx = g.any_node();
                f.arr_phase = ArrPhase::ValOrEnd;
                br.frames[br.depth++] = f;
                out.push_unique(br);
            } else if (b == '"') {
                PdaBranch br = base_br;
                PdaFrame f{};
                f.kind = FrameKind::String;
                f.node_idx = node_idx;
                br.frames[br.depth++] = f;
                out.push_unique(br);
            } else if (b == 't' || b == 'f' || b == 'n') {
                for (int32_t lit_idx : node.branches) {
                    const SchemaNode& ln = nodes[static_cast<size_t>(lit_idx)];
                    if (!ln.literal.empty() && static_cast<uint8_t>(ln.literal[0]) == b) {
                        PdaBranch br = base_br;
                        PdaFrame f{};
                        f.kind = FrameKind::Literal;
                        f.node_idx = lit_idx;
                        f.lit_pos = 1;
                        br.frames[br.depth++] = f;
                        out.push_unique(br);
                    }
                }
            } else if (b == '-' || (b >= '0' && b <= '9')) {
                PdaBranch br = base_br;
                PdaFrame f{};
                f.kind = FrameKind::Number;
                f.node_idx = node_idx;
                f.allow_frac_exp = true;
                f.num_phase = (b == '-') ? NumPhase::AfterMinus : (b == '0' ? NumPhase::Zero : NumPhase::Digits);
                br.frames[br.depth++] = f;
                out.push_unique(br);
            }
            return;
        }
        case SchemaKind::Object:
            if (b == '{') {
                PdaBranch br = base_br;
                PdaFrame f{};
                f.kind = FrameKind::Object;
                f.node_idx = node_idx;
                f.obj_phase = ObjPhase::KeyOrEnd;
                br.frames[br.depth++] = f;
                out.push_unique(br);
            }
            return;
        case SchemaKind::Array:
            if (b == '[') {
                PdaBranch br = base_br;
                PdaFrame f{};
                f.kind = FrameKind::Array;
                f.node_idx = node_idx;
                f.arr_phase = ArrPhase::ValOrEnd;
                br.frames[br.depth++] = f;
                out.push_unique(br);
            }
            return;
        case SchemaKind::String:
            if (b == '"') {
                PdaBranch br = base_br;
                PdaFrame f{};
                f.kind = FrameKind::String;
                f.node_idx = node_idx;
                br.frames[br.depth++] = f;
                out.push_unique(br);
            }
            return;
        case SchemaKind::EnumStrings:
            if (b == '"' && !node.enum_strings.empty()) {
                PdaBranch br = base_br;
                PdaFrame f{};
                f.kind = FrameKind::EnumString;
                f.node_idx = node_idx;
                f.enum_pos = 0;
                bit128_fill_n(f.enum_mask_lo, f.enum_mask_hi, node.enum_strings.size());
                br.frames[br.depth++] = f;
                out.push_unique(br);
            }
            return;
        case SchemaKind::Integer:
        case SchemaKind::Number:
            if (b == '-' || (b >= '0' && b <= '9')) {
                PdaBranch br = base_br;
                PdaFrame f{};
                f.kind = FrameKind::Number;
                f.node_idx = node_idx;
                f.allow_frac_exp = (node.kind == SchemaKind::Number);
                f.num_phase = (b == '-') ? NumPhase::AfterMinus : (b == '0' ? NumPhase::Zero : NumPhase::Digits);
                br.frames[br.depth++] = f;
                out.push_unique(br);
            }
            return;
        case SchemaKind::Boolean:
            for (int32_t lit_idx : node.branches) {
                const SchemaNode& ln = nodes[static_cast<size_t>(lit_idx)];
                if (!ln.literal.empty() && static_cast<uint8_t>(ln.literal[0]) == b) {
                    PdaBranch br = base_br;
                    PdaFrame f{};
                    f.kind = FrameKind::Literal;
                    f.node_idx = lit_idx;
                    f.lit_pos = 1;
                    br.frames[br.depth++] = f;
                    out.push_unique(br);
                }
            }
            return;
        case SchemaKind::Null:
            if (!node.branches.empty()) {
                const int32_t lit_idx = node.branches[0];
                const SchemaNode& ln = nodes[static_cast<size_t>(lit_idx)];
                if (!ln.literal.empty() && static_cast<uint8_t>(ln.literal[0]) == b) {
                    PdaBranch br = base_br;
                    PdaFrame f{};
                    f.kind = FrameKind::Literal;
                    f.node_idx = lit_idx;
                    f.lit_pos = 1;
                    br.frames[br.depth++] = f;
                    out.push_unique(br);
                }
            }
            return;
        case SchemaKind::Literal:
            if (!node.literal.empty() && static_cast<uint8_t>(node.literal[0]) == b) {
                if (node.literal.size() == 1 && !node.literal_is_number) {
                    out.push_unique(base_br);
                } else {
                    PdaBranch br = base_br;
                    PdaFrame f{};
                    f.kind = FrameKind::Literal;
                    f.node_idx = node_idx;
                    f.lit_pos = 1;
                    br.frames[br.depth++] = f;
                    out.push_unique(br);
                }
            }
            return;
    }
}

void step_branch_byte(
    const CompiledJsonGrammar& g,
    const PdaBranch& br,
    uint8_t b,
    BranchSet& out,
    int recurse_depth) noexcept
{
    if (br.depth <= 0 || recurse_depth > 16) return;
    const auto& nodes = g.nodes();
    const PdaFrame& top = br.frames[br.depth - 1];

    switch (top.kind) {
        case FrameKind::RootDone:
            if (is_json_ws(b) && top.ws_budget > 0) {
                PdaBranch nb = br;
                nb.frames[nb.depth - 1].ws_budget--;
                out.push_unique(nb);
            }
            return;

        case FrameKind::ValueStart: {
            if (is_json_ws(b)) {
                if (top.ws_budget > 0) {
                    PdaBranch nb = br;
                    nb.frames[nb.depth - 1].ws_budget--;
                    out.push_unique(nb);
                }
                return;
            }
            PdaBranch popped = br;
            const int32_t nid = top.node_idx;
            --popped.depth;
            start_value_for_node(g, popped, nid, b, out, recurse_depth + 1);
            return;
        }

        case FrameKind::String: {
            PdaBranch nb = br;
            uint8_t dec[4];
            int dlen = 0;
            const int rc = step_json_string_byte(nb.frames[nb.depth - 1], b, dec, dlen);
            if (rc == 1) out.push_unique(nb);
            else if (rc == 2) pop_only(nb, out);
            return;
        }

        case FrameKind::EnumString: {
            PdaBranch nb = br;
            PdaFrame& f = nb.frames[nb.depth - 1];
            const SchemaNode& node = nodes[static_cast<size_t>(f.node_idx)];
            uint8_t dec[4];
            int dlen = 0;
            const int rc = step_json_string_byte(f, b, dec, dlen);
            if (rc == 0) return;
            if (rc == 2) {
                if (enum_can_close(f, node)) pop_only(nb, out);
                return;
            }
            if (dlen > 0 && !match_enum_decoded_bytes(f, node, dec, dlen)) return;
            out.push_unique(nb);
            return;
        }

        case FrameKind::Number: {
            PdaBranch nb = br;
            PdaFrame& f = nb.frames[nb.depth - 1];
            const bool is_dig = (b >= '0' && b <= '9');
            switch (f.num_phase) {
                case NumPhase::AfterMinus:
                    if (b == '0') { f.num_phase = NumPhase::Zero; out.push_unique(nb); }
                    else if (b >= '1' && b <= '9') { f.num_phase = NumPhase::Digits; out.push_unique(nb); }
                    return;
                case NumPhase::Zero:
                    if (f.allow_frac_exp && b == '.') { f.num_phase = NumPhase::Dot; out.push_unique(nb); return; }
                    if (f.allow_frac_exp && (b == 'e' || b == 'E')) { f.num_phase = NumPhase::Exp; out.push_unique(nb); return; }
                    if (!is_dig) pop_and_step(g, nb, b, out, recurse_depth);
                    return;
                case NumPhase::Digits:
                    if (is_dig) { out.push_unique(nb); return; }
                    if (f.allow_frac_exp && b == '.') { f.num_phase = NumPhase::Dot; out.push_unique(nb); return; }
                    if (f.allow_frac_exp && (b == 'e' || b == 'E')) { f.num_phase = NumPhase::Exp; out.push_unique(nb); return; }
                    pop_and_step(g, nb, b, out, recurse_depth);
                    return;
                case NumPhase::Dot:
                    if (is_dig) { f.num_phase = NumPhase::Frac; out.push_unique(nb); }
                    return;
                case NumPhase::Frac:
                    if (is_dig) { out.push_unique(nb); return; }
                    if (b == 'e' || b == 'E') { f.num_phase = NumPhase::Exp; out.push_unique(nb); return; }
                    pop_and_step(g, nb, b, out, recurse_depth);
                    return;
                case NumPhase::Exp:
                    if (b == '+' || b == '-') { f.num_phase = NumPhase::ExpSign; out.push_unique(nb); return; }
                    if (is_dig) { f.num_phase = NumPhase::ExpDigits; out.push_unique(nb); return; }
                    return;
                case NumPhase::ExpSign:
                    if (is_dig) { f.num_phase = NumPhase::ExpDigits; out.push_unique(nb); }
                    return;
                case NumPhase::ExpDigits:
                    if (is_dig) { out.push_unique(nb); return; }
                    pop_and_step(g, nb, b, out, recurse_depth);
                    return;
                case NumPhase::Start:
                    return;
            }
            return;
        }

        case FrameKind::Literal: {
            PdaBranch nb = br;
            PdaFrame& f = nb.frames[nb.depth - 1];
            const SchemaNode& node = nodes[static_cast<size_t>(f.node_idx)];
            if (f.lit_pos < node.literal.size()) {
                if (static_cast<uint8_t>(node.literal[f.lit_pos]) == b) {
                    f.lit_pos++;
                    if (f.lit_pos == node.literal.size() && !node.literal_is_number) {
                        pop_only(nb, out);
                    } else {
                        out.push_unique(nb);
                    }
                }
                return;
            }
            // Numeric literal completed: pop and re-process delimiter byte
            if (node.literal_is_number) {
                pop_and_step(g, nb, b, out, recurse_depth);
            }
            return;
        }

        case FrameKind::Object: {
            PdaBranch nb = br;
            PdaFrame& f = nb.frames[nb.depth - 1];
            const SchemaNode& node = nodes[static_cast<size_t>(f.node_idx)];

            auto start_key = [&]() {
                f.obj_phase = ObjPhase::KeyStr;
                f.ws_budget = 0;
                f.esc = EscState::None;
                f.utf8_rem = 0;
                f.utf8_kind = 0;
                f.esc_u_val = 0;
                f.high_surr = 0;
                f.key_pos = 0;
                f.pending_prop = -1;
                f.key_can_be_additional = node.allow_additional;
                // Keep all known properties in match mask so we can detect & reject duplicates even when allow_additional==true
                bit128_fill_n(f.key_match_lo, f.key_match_hi, node.prop_names.size());
                if (!node.allow_additional) {
                    // Reject immediately if no unseen property exists
                    const uint64_t avail_lo = f.key_match_lo & ~f.seen_lo;
                    const uint64_t avail_hi = f.key_match_hi & ~f.seen_hi;
                    if (avail_lo == 0 && avail_hi == 0) return;
                    f.key_match_lo = avail_lo;
                    f.key_match_hi = avail_hi;
                }
                out.push_unique(nb);
            };

            switch (f.obj_phase) {
                case ObjPhase::KeyOrEnd:
                    if (is_json_ws(b)) {
                        if (f.ws_budget > 0) { f.ws_budget--; out.push_unique(nb); }
                        return;
                    }
                    if (b == '}') {
                        if ((f.seen_lo & node.req_lo) == node.req_lo &&
                            (f.seen_hi & node.req_hi) == node.req_hi) {
                            pop_only(nb, out);
                        }
                        return;
                    }
                    if (b == '"') start_key();
                    return;

                case ObjPhase::CommaKey:
                    if (is_json_ws(b)) {
                        if (f.ws_budget > 0) { f.ws_budget--; out.push_unique(nb); }
                        return;
                    }
                    if (b == '"') start_key();
                    return;

                case ObjPhase::KeyStr: {
                    uint8_t dec[4];
                    int dlen = 0;
                    const int rc = step_json_string_byte(f, b, dec, dlen);
                    if (rc == 0) return;
                    if (rc == 2) {
                        const size_t n = std::min<size_t>(node.prop_names.size(), 128);
                        int matched_idx = -1;
                        for (size_t i = 0; i < n; ++i) {
                            if (!bit128_get(f.key_match_lo, f.key_match_hi, static_cast<int>(i))) continue;
                            if (node.prop_names[i].size() == f.key_pos) {
                                matched_idx = static_cast<int>(i);
                                break;
                            }
                        }
                        if (matched_idx >= 0) {
                            if (bit128_get(f.seen_lo, f.seen_hi, matched_idx)) return; // duplicate key
                            f.pending_prop = static_cast<int16_t>(matched_idx);
                            f.obj_phase = ObjPhase::AfterKey;
                            f.ws_budget = 24;
                            out.push_unique(nb);
                        } else if (f.key_can_be_additional) {
                            f.pending_prop = -1;
                            f.obj_phase = ObjPhase::AfterKey;
                            f.ws_budget = 24;
                            out.push_unique(nb);
                        }
                        return;
                    }
                    if (dlen > 0 && !match_key_decoded_bytes(f, node, dec, dlen)) return;
                    out.push_unique(nb);
                    return;
                }

                case ObjPhase::AfterKey:
                    if (is_json_ws(b)) {
                        if (f.ws_budget > 0) { f.ws_budget--; out.push_unique(nb); }
                        return;
                    }
                    if (b == ':') {
                        f.obj_phase = ObjPhase::AfterVal;
                        f.ws_budget = 24;
                        int32_t vnode = g.any_node();
                        if (f.pending_prop >= 0 && static_cast<size_t>(f.pending_prop) < node.prop_nodes.size()) {
                            bit128_set(f.seen_lo, f.seen_hi, f.pending_prop);
                            vnode = node.prop_nodes[static_cast<size_t>(f.pending_prop)];
                        } else if (node.additional_node >= 0) {
                            vnode = node.additional_node;
                        }
                        if (nb.depth >= PdaBranch::MAX_DEPTH) return;
                        PdaFrame vf{};
                        vf.kind = FrameKind::ValueStart;
                        vf.node_idx = vnode;
                        vf.ws_budget = 24;
                        nb.frames[nb.depth++] = vf;
                        out.push_unique(nb);
                    }
                    return;

                case ObjPhase::AfterVal:
                    if (is_json_ws(b)) {
                        if (f.ws_budget > 0) { f.ws_budget--; out.push_unique(nb); }
                        return;
                    }
                    if (b == '}') {
                        if ((f.seen_lo & node.req_lo) == node.req_lo &&
                            (f.seen_hi & node.req_hi) == node.req_hi) {
                            pop_only(nb, out);
                        }
                        return;
                    }
                    if (b == ',') {
                        // Reject ',' if additionalProperties==false and all known properties are already seen
                        if (!node.allow_additional) {
                            uint64_t all_lo = 0, all_hi = 0;
                            bit128_fill_n(all_lo, all_hi, node.prop_names.size());
                            if ((all_lo & ~f.seen_lo) == 0 && (all_hi & ~f.seen_hi) == 0) return;
                        }
                        f.obj_phase = ObjPhase::CommaKey;
                        f.ws_budget = 24;
                        out.push_unique(nb);
                    }
                    return;

                case ObjPhase::WaitValue:
                    return;
            }
            return;
        }

        case FrameKind::Array: {
            PdaBranch nb = br;
            PdaFrame& f = nb.frames[nb.depth - 1];
            const SchemaNode& node = nodes[static_cast<size_t>(f.node_idx)];
            const int32_t item_node = (node.item_node >= 0) ? node.item_node : g.any_node();

            switch (f.arr_phase) {
                case ArrPhase::ValOrEnd:
                    if (is_json_ws(b)) {
                        if (f.ws_budget > 0) { f.ws_budget--; out.push_unique(nb); }
                        return;
                    }
                    if (b == ']') {
                        if (f.arr_count >= node.min_items) pop_only(nb, out);
                        return;
                    }
                    if (f.arr_count < node.max_items) {
                        f.arr_count++;
                        f.arr_phase = ArrPhase::AfterVal;
                        f.ws_budget = 24;
                        PdaBranch start_br = nb;
                        start_value_for_node(g, start_br, item_node, b, out, recurse_depth + 1);
                    }
                    return;

                case ArrPhase::CommaVal:
                    if (is_json_ws(b)) {
                        if (f.ws_budget > 0) { f.ws_budget--; out.push_unique(nb); }
                        return;
                    }
                    if (f.arr_count < node.max_items) {
                        f.arr_count++;
                        f.arr_phase = ArrPhase::AfterVal;
                        f.ws_budget = 24;
                        PdaBranch start_br = nb;
                        start_value_for_node(g, start_br, item_node, b, out, recurse_depth + 1);
                    }
                    return;

                case ArrPhase::AfterVal:
                    if (is_json_ws(b)) {
                        if (f.ws_budget > 0) { f.ws_budget--; out.push_unique(nb); }
                        return;
                    }
                    if (b == ']') {
                        if (f.arr_count >= node.min_items) pop_only(nb, out);
                        return;
                    }
                    if (b == ',' && f.arr_count < node.max_items) {
                        f.arr_phase = ArrPhase::CommaVal;
                        f.ws_budget = 24;
                        out.push_unique(nb);
                    }
                    return;
            }
            return;
        }
    }
}

void step_branch_set(
    const CompiledJsonGrammar& g,
    const BranchSet& cur,
    uint8_t b,
    BranchSet& next) noexcept
{
    next.clear();
    for (int i = 0; i < cur.count; ++i) {
        step_branch_byte(g, cur.items[i], b, next, 0);
    }
}

bool simulate_token_allowed(
    const CompiledJsonGrammar& g,
    const BranchSet& start,
    const uint8_t* bytes,
    uint32_t len) noexcept
{
    BranchSet s0 = start;
    BranchSet s1;
    BranchSet* cur = &s0;
    BranchSet* nxt = &s1;
    for (uint32_t i = 0; i < len; ++i) {
        step_branch_set(g, *cur, bytes[i], *nxt);
        if (nxt->count == 0) return false;
        std::swap(cur, nxt);
    }
    return cur->count > 0;
}

// ============================================================================
// Schema Compiler
// ============================================================================

class SchemaCompiler {
public:
    SchemaCompiler(std::vector<SchemaNode>& nodes, const JsonValue& root_schema)
        : nodes_(nodes), root_schema_(root_schema) {
        lit_true_ = add_literal("true", false);
        lit_false_ = add_literal("false", false);
        lit_null_ = add_literal("null", false);

        // Pre-create canonical Any node (branches store true/false/null literal node indices)
        any_idx_ = static_cast<int32_t>(nodes_.size());
        SchemaNode any_node;
        any_node.kind = SchemaKind::Any;
        any_node.branches = {lit_true_, lit_false_, lit_null_};
        nodes_.push_back(std::move(any_node));
    }

    int32_t any_idx() const noexcept { return any_idx_; }

    int32_t compile(const JsonValue& schema, std::string* err, std::unordered_set<std::string>& visiting_refs) {
        if (schema.is_bool()) {
            return schema.bool_val ? any_idx_ : add_empty_union();
        }
        if (!schema.is_object()) {
            if (err) *err = "JSON schema node must be an object or boolean";
            return -1;
        }

        // $ref support (#/$defs/Name or #/definitions/Name)
        if (const JsonValue* refv = schema.get("$ref"); refv && refv->is_string()) {
            const std::string& ref = refv->str_val;
            if (visiting_refs.count(ref)) {
                return any_idx_; // recursive ref cycle guard
            }
            const JsonValue* target = resolve_local_ref(ref);
            if (!target) {
                if (err) *err = "unresolved $ref: " + ref;
                return -1;
            }
            visiting_refs.insert(ref);
            const int32_t res = compile(*target, err, visiting_refs);
            visiting_refs.erase(ref);
            return res;
        }

        // const
        if (const JsonValue* cv = schema.get("const")) {
            return compile_const_value(*cv);
        }

        // enum
        if (const JsonValue* ev = schema.get("enum"); ev && ev->is_array()) {
            return compile_enum(*ev);
        }

        // anyOf / oneOf
        const JsonValue* union_v = schema.get("anyOf");
        if (!union_v) union_v = schema.get("oneOf");
        if (union_v && union_v->is_array()) {
            std::vector<int32_t> children;
            for (const auto& sub : union_v->arr_val) {
                const int32_t c = compile(sub, err, visiting_refs);
                if (c < 0) return -1;
                children.push_back(c);
            }
            SchemaNode u;
            u.kind = SchemaKind::Union;
            u.branches = std::move(children);
            return push_node(std::move(u));
        }

        // type: array (union like ["string", "null"])
        if (const JsonValue* tv = schema.get("type"); tv && tv->is_array()) {
            std::vector<int32_t> children;
            for (const auto& titem : tv->arr_val) {
                if (!titem.is_string()) continue;
                const int32_t c = compile_single_type(titem.str_val, schema, err, visiting_refs);
                if (c < 0) return -1;
                children.push_back(c);
            }
            if (children.size() == 1) return children[0];
            SchemaNode u;
            u.kind = SchemaKind::Union;
            u.branches = std::move(children);
            return push_node(std::move(u));
        }

        if (const JsonValue* tv = schema.get("type"); tv && tv->is_string()) {
            return compile_single_type(tv->str_val, schema, err, visiting_refs);
        }

        // Infer type from structural keywords
        if (schema.get("properties") || schema.get("required") || schema.get("additionalProperties")) {
            return compile_object(schema, err, visiting_refs);
        }
        if (schema.get("items") || schema.get("minItems") || schema.get("maxItems")) {
            return compile_array(schema, err, visiting_refs);
        }
        return any_idx_;
    }

    int32_t make_json_object_root() {
        SchemaNode obj;
        obj.kind = SchemaKind::Object;
        obj.allow_additional = true;
        obj.additional_node = any_idx_;
        return push_node(std::move(obj));
    }

private:
    std::vector<SchemaNode>& nodes_;
    const JsonValue& root_schema_;
    int32_t lit_true_ = -1;
    int32_t lit_false_ = -1;
    int32_t lit_null_ = -1;
    int32_t any_idx_ = -1;

    int32_t push_node(SchemaNode&& n) {
        const int32_t idx = static_cast<int32_t>(nodes_.size());
        nodes_.push_back(std::move(n));
        return idx;
    }

    int32_t add_literal(const std::string& lit, bool is_num) {
        SchemaNode n;
        n.kind = SchemaKind::Literal;
        n.literal = lit;
        n.literal_is_number = is_num;
        return push_node(std::move(n));
    }

    int32_t add_empty_union() {
        SchemaNode n;
        n.kind = SchemaKind::Union;
        return push_node(std::move(n));
    }

    const JsonValue* resolve_local_ref(const std::string& ref) const {
        if (ref.rfind("#/", 0) != 0) return nullptr;
        const JsonValue* cur = &root_schema_;
        size_t pos = 2;
        while (pos < ref.size() && cur) {
            size_t slash = ref.find('/', pos);
            std::string seg = (slash == std::string::npos) ? ref.substr(pos) : ref.substr(pos, slash - pos);
            // RFC 6901 unescape
            for (size_t i = 0; i + 1 < seg.size(); ++i) {
                if (seg[i] == '~' && seg[i + 1] == '1') { seg.replace(i, 2, "/"); }
                else if (seg[i] == '~' && seg[i + 1] == '0') { seg.replace(i, 2, "~"); }
            }
            cur = cur->get(seg);
            if (slash == std::string::npos) break;
            pos = slash + 1;
        }
        return cur;
    }

    int32_t compile_const_value(const JsonValue& v) {
        switch (v.type) {
            case JsonValue::Type::String: {
                SchemaNode n;
                n.kind = SchemaKind::EnumStrings;
                n.enum_strings.push_back(v.str_val);
                return push_node(std::move(n));
            }
            case JsonValue::Type::Null:   return lit_null_;
            case JsonValue::Type::Bool:   return v.bool_val ? lit_true_ : lit_false_;
            case JsonValue::Type::Number: return add_literal(v.raw_num, true);
            case JsonValue::Type::Object: {
                SchemaNode obj;
                obj.kind = SchemaKind::Object;
                obj.allow_additional = false;
                for (size_t i = 0; i < v.obj_keys.size() && i < 128; ++i) {
                    const int32_t sub = compile_const_value(v.obj_vals[i]);
                    obj.prop_names.push_back(v.obj_keys[i]);
                    obj.prop_nodes.push_back(sub);
                    bit128_set(obj.req_lo, obj.req_hi, static_cast<int>(i));
                }
                return push_node(std::move(obj));
            }
            case JsonValue::Type::Array:
                return add_literal(serialize_json_canonical(v), false);
        }
        return any_idx_;
    }

    int32_t compile_enum(const JsonValue& arr) {
        std::vector<std::string> str_vals;
        std::vector<int32_t> other_nodes;
        for (const auto& item : arr.arr_val) {
            if (item.is_string()) {
                str_vals.push_back(item.str_val);
            } else {
                other_nodes.push_back(compile_const_value(item));
            }
        }
        if (!str_vals.empty()) {
            std::sort(str_vals.begin(), str_vals.end());
            str_vals.erase(std::unique(str_vals.begin(), str_vals.end()), str_vals.end());
            SchemaNode sn;
            sn.kind = SchemaKind::EnumStrings;
            sn.enum_strings = std::move(str_vals);
            const int32_t sidx = push_node(std::move(sn));
            if (other_nodes.empty()) return sidx;
            other_nodes.push_back(sidx);
        }
        if (other_nodes.size() == 1) return other_nodes[0];
        SchemaNode u;
        u.kind = SchemaKind::Union;
        u.branches = std::move(other_nodes);
        return push_node(std::move(u));
    }

    int32_t compile_object(const JsonValue& schema, std::string* err, std::unordered_set<std::string>& visiting_refs) {
        SchemaNode obj;
        obj.kind = SchemaKind::Object;

        const JsonValue* props = schema.get("properties");
        std::unordered_map<std::string, int> prop_index;
        if (props && props->is_object()) {
            for (size_t i = 0; i < props->obj_keys.size(); ++i) {
                if (obj.prop_names.size() >= 128) break;
                const int32_t child = compile(props->obj_vals[i], err, visiting_refs);
                if (child < 0) return -1;
                const int idx = static_cast<int>(obj.prop_names.size());
                obj.prop_names.push_back(props->obj_keys[i]);
                obj.prop_nodes.push_back(child);
                prop_index[props->obj_keys[i]] = idx;
            }
        }

        if (const JsonValue* req = schema.get("required"); req && req->is_array()) {
            for (const auto& r : req->arr_val) {
                if (!r.is_string()) continue;
                auto it = prop_index.find(r.str_val);
                if (it != prop_index.end()) {
                    bit128_set(obj.req_lo, obj.req_hi, it->second);
                }
            }
        }

        if (const JsonValue* ap = schema.get("additionalProperties")) {
            if (ap->is_bool()) {
                obj.allow_additional = ap->bool_val;
                obj.additional_node = any_idx_;
            } else if (ap->is_object()) {
                obj.allow_additional = true;
                obj.additional_node = compile(*ap, err, visiting_refs);
                if (obj.additional_node < 0) return -1;
            }
        }
        return push_node(std::move(obj));
    }

    int32_t compile_array(const JsonValue& schema, std::string* err, std::unordered_set<std::string>& visiting_refs) {
        SchemaNode arr;
        arr.kind = SchemaKind::Array;
        arr.item_node = any_idx_;
        if (const JsonValue* items = schema.get("items")) {
            arr.item_node = compile(*items, err, visiting_refs);
            if (arr.item_node < 0) return -1;
        }
        if (const JsonValue* mi = schema.get("minItems"); mi && mi->is_number()) {
            arr.min_items = std::max<int32_t>(0, static_cast<int32_t>(mi->int_val));
        }
        if (const JsonValue* ma = schema.get("maxItems"); ma && ma->is_number()) {
            arr.max_items = std::max<int32_t>(0, static_cast<int32_t>(ma->int_val));
        }
        return push_node(std::move(arr));
    }

    int32_t compile_single_type(
        const std::string& t,
        const JsonValue& schema,
        std::string* err,
        std::unordered_set<std::string>& visiting_refs)
    {
        if (t == "object") return compile_object(schema, err, visiting_refs);
        if (t == "array") return compile_array(schema, err, visiting_refs);
        if (t == "string") {
            SchemaNode n; n.kind = SchemaKind::String;
            return push_node(std::move(n));
        }
        if (t == "integer") {
            SchemaNode n; n.kind = SchemaKind::Integer;
            return push_node(std::move(n));
        }
        if (t == "number") {
            SchemaNode n; n.kind = SchemaKind::Number;
            return push_node(std::move(n));
        }
        if (t == "boolean") {
            SchemaNode n; n.kind = SchemaKind::Boolean;
            n.branches = {lit_true_, lit_false_};
            return push_node(std::move(n));
        }
        if (t == "null") {
            SchemaNode n; n.kind = SchemaKind::Null;
            n.branches = {lit_null_};
            return push_node(std::move(n));
        }
        return any_idx_;
    }
};

void compute_bitmask_from_branches(
    const CompiledJsonGrammar& g,
    const VocabByteTable& vocab,
    const BranchSet& start_set,
    bool is_complete,
    uint32_t* out_words)
{
    const int32_t W = vocab.words_per_row();
    std::memset(out_words, 0, static_cast<size_t>(W) * sizeof(uint32_t));

    if (start_set.count == 0) {
        for (int32_t eos : vocab.eos_token_ids()) vocab.set_bit(out_words, eos);
        return;
    }

    // Fast path 1: single unconstrained free-form string at clean boundary (esc=None, utf8_rem=0, high_surr=0)
    if (start_set.count == 1) {
        const PdaBranch& br = start_set.items[0];
        if (br.depth > 0) {
            const PdaFrame& top = br.frames[br.depth - 1];
            if (top.kind == FrameKind::String &&
                top.esc == EscState::None && top.utf8_rem == 0 && top.high_surr == 0) {
                std::memcpy(out_words, vocab.free_string_safe_bitmask().data(),
                            static_cast<size_t>(W) * sizeof(uint32_t));
                for (int32_t id : vocab.string_nontrivial_tokens()) {
                    uint32_t len = 0;
                    const uint8_t* ptr = vocab.token_bytes(id, len);
                    if (len > 0 && simulate_token_allowed(g, start_set, ptr, len)) {
                        vocab.set_bit(out_words, id);
                    }
                }
                return;
            }
            // Fast path 2: ROOT_DONE only — allow bounded trailing ws + EOS
            if (top.kind == FrameKind::RootDone) {
                const uint32_t budget = top.ws_budget;
                for (const auto& tw : vocab.pure_ws_tokens()) {
                    if (tw.len <= budget) vocab.set_bit(out_words, tw.id);
                }
                for (int32_t eos : vocab.eos_token_ids()) vocab.set_bit(out_words, eos);
                return;
            }
            // Fast path 3: Object KeyStr with allow_additional and NO matching known properties left
            if (top.kind == FrameKind::Object && top.obj_phase == ObjPhase::KeyStr &&
                top.key_can_be_additional && top.key_match_lo == 0 && top.key_match_hi == 0 &&
                top.esc == EscState::None && top.utf8_rem == 0 && top.high_surr == 0) {
                std::memcpy(out_words, vocab.free_string_safe_bitmask().data(),
                            static_cast<size_t>(W) * sizeof(uint32_t));
                for (int32_t id : vocab.string_nontrivial_tokens()) {
                    uint32_t len = 0;
                    const uint8_t* ptr = vocab.token_bytes(id, len);
                    if (len > 0 && simulate_token_allowed(g, start_set, ptr, len)) {
                        vocab.set_bit(out_words, id);
                    }
                }
                return;
            }
        }
    }

    // General bucketed scan
    bool has_non_root_ws = false;
    uint32_t max_non_root_ws = 0;
    uint32_t min_non_root_ws = 0xFFFFFFFFu;
    uint32_t max_root_ws = 0;
    bool has_root_done = false;
    for (int i = 0; i < start_set.count; ++i) {
        const PdaBranch& br = start_set.items[i];
        if (br.depth <= 0) continue;
        const PdaFrame& top = br.frames[br.depth - 1];
        if (top.kind == FrameKind::RootDone) {
            has_root_done = true;
            max_root_ws = std::max<uint32_t>(max_root_ws, top.ws_budget);
        } else {
            BranchSet tmp;
            step_branch_byte(g, br, ' ', tmp, 0);
            for (int j = 0; j < tmp.count; ++j) {
                if (tmp.items[j].depth <= 0) continue;
                const PdaFrame& tf = tmp.items[j].frames[tmp.items[j].depth - 1];
                const uint32_t allow_ws = static_cast<uint32_t>(tf.ws_budget) + 1u;
                if (tf.kind == FrameKind::RootDone) {
                    has_root_done = true;
                    max_root_ws = std::max<uint32_t>(max_root_ws, allow_ws);
                } else {
                    has_non_root_ws = true;
                    max_non_root_ws = std::max<uint32_t>(max_non_root_ws, allow_ws);
                    min_non_root_ws = std::min<uint32_t>(min_non_root_ws, allow_ws);
                }
            }
        }
    }

    const uint32_t max_pure_ws = std::max<uint32_t>(
        has_non_root_ws ? max_non_root_ws : 0u,
        has_root_done ? max_root_ws : 0u);
    if (max_pure_ws > 0) {
        for (const auto& tw : vocab.pure_ws_tokens()) {
            if (tw.len <= max_pure_ws) vocab.set_bit(out_words, tw.id);
        }
    }

    // Determine valid first non-ws byte buckets directly from start_set
    BranchSet after_ws;
    if (has_non_root_ws) {
        BranchSet non_root;
        for (int i = 0; i < start_set.count; ++i) {
            if (start_set.items[i].depth > 0 &&
                start_set.items[i].frames[start_set.items[i].depth - 1].kind != FrameKind::RootDone) {
                non_root.push_unique(start_set.items[i]);
            }
        }
        step_branch_set(g, non_root, ' ', after_ws);
        // Strip any RootDone branches from after_ws for non-ws tokens (trailing ws followed by non-ws is illegal)
        BranchSet filtered;
        for (int i = 0; i < after_ws.count; ++i) {
            if (after_ws.items[i].depth > 0 &&
                after_ws.items[i].frames[after_ws.items[i].depth - 1].kind != FrameKind::RootDone) {
                filtered.push_unique(after_ws.items[i]);
            }
        }
        after_ws = filtered;
    }

    BranchSet probe;
    for (int b = 0; b < 256; ++b) {
        const uint8_t ub = static_cast<uint8_t>(b);
        if (is_json_ws(ub)) continue;

        const auto& nbuck = vocab.no_ws_bucket(ub);
        if (!nbuck.empty()) {
            step_branch_set(g, start_set, ub, probe);
            if (probe.count > 0) {
                for (int32_t id : nbuck) {
                    uint32_t len = 0;
                    const uint8_t* ptr = vocab.token_bytes(id, len);
                    if (len == 1) {
                        vocab.set_bit(out_words, id);
                    } else if (simulate_token_allowed(g, probe, ptr + 1, len - 1)) {
                        vocab.set_bit(out_words, id);
                    }
                }
            }
        }

        if (after_ws.count > 0) {
            const auto& wbuck = vocab.leading_ws_bucket(ub);
            if (!wbuck.empty()) {
                step_branch_set(g, after_ws, ub, probe);
                if (probe.count > 0) {
                    for (int32_t id : wbuck) {
                        uint32_t len = 0;
                        const uint8_t* ptr = vocab.token_bytes(id, len);
                        uint32_t ws_off = 0;
                        while (ws_off < len && is_json_ws(ptr[ws_off])) ++ws_off;
                        if (ws_off > max_non_root_ws) continue;
                        if (ws_off > min_non_root_ws) {
                            if (simulate_token_allowed(g, start_set, ptr, len)) {
                                vocab.set_bit(out_words, id);
                            }
                            continue;
                        }
                        if (ws_off + 1 == len) {
                            vocab.set_bit(out_words, id);
                        } else if (simulate_token_allowed(g, probe, ptr + ws_off + 1, len - ws_off - 1)) {
                            vocab.set_bit(out_words, id);
                        }
                    }
                }
            }
        }
    }

    if (is_complete) {
        for (int32_t eos : vocab.eos_token_ids()) vocab.set_bit(out_words, eos);
    }

    // Safety fallback: never return an all-zero mask
    uint32_t any_bit = 0;
    for (int32_t w = 0; w < W; ++w) any_bit |= out_words[w];
    if (any_bit == 0) {
        for (int32_t eos : vocab.eos_token_ids()) vocab.set_bit(out_words, eos);
    }
}

void build_initial_mask(CompiledJsonGrammar& g, const VocabByteTable& vocab, std::vector<uint32_t>& out_mask) {
    out_mask.assign(static_cast<size_t>(vocab.words_per_row()), 0u);
    BranchSet bs;
    PdaBranch br;
    br.depth = 2;
    br.frames[0] = PdaFrame{};
    br.frames[0].kind = FrameKind::RootDone;
    br.frames[0].ws_budget = 4;
    br.frames[1] = PdaFrame{};
    br.frames[1].kind = FrameKind::ValueStart;
    br.frames[1].node_idx = g.root_node();
    br.frames[1].ws_budget = 4;
    bs.push_unique(br);
    compute_bitmask_from_branches(g, vocab, bs, false, out_mask.data());
}

} // namespace

// ============================================================================
// CompiledJsonGrammar
// ============================================================================

std::shared_ptr<CompiledJsonGrammar> CompiledJsonGrammar::compile_json_object(
    const VocabByteTable& vocab,
    std::string* out_err)
{
    (void)out_err;
    auto g = std::make_shared<CompiledJsonGrammar>();
    g->mode_ = "json_object";
    JsonValue empty_root;
    empty_root.type = JsonValue::Type::Object;
    SchemaCompiler sc(g->nodes_, empty_root);
    g->any_node_ = sc.any_idx();
    g->root_node_ = sc.make_json_object_root();
    g->words_per_row_ = vocab.words_per_row();
    build_initial_mask(*g, vocab, g->initial_bitmask_);
    return g;
}

std::shared_ptr<CompiledJsonGrammar> CompiledJsonGrammar::compile_json_schema(
    const VocabByteTable& vocab,
    const std::string& schema_json,
    std::string* out_err)
{
    JsonValue root;
    if (!parse_json(schema_json, root, out_err)) return nullptr;

    auto g = std::make_shared<CompiledJsonGrammar>();
    g->mode_ = "json_schema";
    SchemaCompiler sc(g->nodes_, root);
    g->any_node_ = sc.any_idx();
    std::unordered_set<std::string> visiting;
    g->root_node_ = sc.compile(root, out_err, visiting);
    if (g->root_node_ < 0) return nullptr;
    g->words_per_row_ = vocab.words_per_row();
    build_initial_mask(*g, vocab, g->initial_bitmask_);
    return g;
}

// ============================================================================
// JsonGrammarState
// ============================================================================

JsonGrammarState::JsonGrammarState(std::shared_ptr<const CompiledJsonGrammar> grammar)
    : grammar_(std::move(grammar))
{
    if (!grammar_) return;
    PdaBranch br;
    br.depth = 2;
    br.frames[0] = PdaFrame{};
    br.frames[0].kind = FrameKind::RootDone;
    br.frames[0].ws_budget = 4;
    br.frames[1] = PdaFrame{};
    br.frames[1].kind = FrameKind::ValueStart;
    br.frames[1].node_idx = grammar_->root_node();
    br.frames[1].ws_budget = 4;
    branches_.push_back(br);
    is_initial_ = true;
}

bool JsonGrammarState::is_complete() const noexcept {
    for (const auto& br : branches_) {
        if (br.depth == 1 && br.frames[0].kind == FrameKind::RootDone) return true;
    }
    return false;
}

bool JsonGrammarState::compute_bitmask(const VocabByteTable& vocab, uint32_t* out_words) const {
    if (!grammar_ || !out_words) return false;
    if (is_initial_ && !grammar_->initial_bitmask().empty() &&
        static_cast<int32_t>(grammar_->initial_bitmask().size()) == vocab.words_per_row()) {
        std::memcpy(out_words, grammar_->initial_bitmask().data(),
                    static_cast<size_t>(vocab.words_per_row()) * sizeof(uint32_t));
        return true;
    }
    BranchSet start;
    for (const auto& br : branches_) start.push_unique(br);
    compute_bitmask_from_branches(*grammar_, vocab, start, is_complete(), out_words);
    return !branches_.empty();
}

bool JsonGrammarState::advance_token(const VocabByteTable& vocab, int32_t token_id) {
    if (!grammar_ || branches_.empty()) return false;
    uint32_t len = 0;
    const uint8_t* ptr = vocab.token_bytes(token_id, len);
    if (!ptr || len == 0) {
        return !branches_.empty();
    }
    BranchSet a;
    for (const auto& br : branches_) a.push_unique(br);
    BranchSet b;
    for (uint32_t i = 0; i < len; ++i) {
        step_branch_set(*grammar_, a, ptr[i], b);
        if (b.count == 0) {
            branches_.clear();
            is_initial_ = false;
            return false;
        }
        a = b;
    }
    branches_.assign(a.items, a.items + a.count);
    is_initial_ = false;
    return !branches_.empty();
}

} // namespace runtime
} // namespace arkuna
