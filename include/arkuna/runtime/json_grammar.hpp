#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace arkuna {
namespace runtime {

// ============================================================================
// Self-contained RFC 8259 JSON DOM (reused for tokenizer.json & json_schema)
// ============================================================================

struct JsonValue {
    enum class Type : uint8_t {
        Null = 0,
        Bool,
        Number,
        String,
        Array,
        Object,
    };

    Type type = Type::Null;
    bool bool_val = false;
    double num_val = 0.0;
    int64_t int_val = 0;
    bool is_int = false;
    std::string raw_num;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::vector<std::string> obj_keys;
    std::vector<JsonValue> obj_vals;

    const JsonValue* get(const char* key) const noexcept;
    const JsonValue* get(const std::string& key) const noexcept;
    bool is_null() const noexcept { return type == Type::Null; }
    bool is_bool() const noexcept { return type == Type::Bool; }
    bool is_number() const noexcept { return type == Type::Number; }
    bool is_string() const noexcept { return type == Type::String; }
    bool is_array() const noexcept { return type == Type::Array; }
    bool is_object() const noexcept { return type == Type::Object; }
};

bool parse_json(const std::string& input, JsonValue& out, std::string* out_err = nullptr);
std::string serialize_json_canonical(const JsonValue& v);

// ============================================================================
// Vocabulary byte table & fast leading-byte buckets for bitmask generation
// ============================================================================

class VocabByteTable {
public:
    struct PureWsToken {
        int32_t id = 0;
        uint32_t len = 0;
    };

    static std::string resolve_tokenizer_json_path(const std::string& path_or_dir);

    bool load_from_file(
        const std::string& path_or_dir,
        const std::vector<int32_t>& extra_eos_ids = {},
        size_t padded_vocab_size = 0,
        std::string* out_err = nullptr);

    size_t vocab_size() const noexcept { return vocab_size_; }
    int32_t words_per_row() const noexcept { return words_per_row_; }
    const std::string& resolved_path() const noexcept { return resolved_path_; }

    const uint8_t* token_bytes(int32_t id, uint32_t& out_len) const noexcept {
        if (id < 0 || static_cast<size_t>(id) >= tok_offset_.size()) {
            out_len = 0;
            return nullptr;
        }
        out_len = tok_len_[static_cast<size_t>(id)];
        return byte_pool_.data() + tok_offset_[static_cast<size_t>(id)];
    }

    bool is_special(int32_t id) const noexcept {
        return id < 0 || static_cast<size_t>(id) >= is_special_.size() || is_special_[static_cast<size_t>(id)] != 0;
    }

    const std::vector<int32_t>& eos_token_ids() const noexcept { return eos_token_ids_; }
    const std::vector<uint32_t>& all_valid_bitmask() const noexcept { return all_valid_bitmask_; }
    const std::vector<uint32_t>& pure_ws_bitmask() const noexcept { return pure_ws_bitmask_; }
    const std::vector<PureWsToken>& pure_ws_tokens() const noexcept { return pure_ws_tokens_; }
    const std::vector<int32_t>& no_ws_bucket(uint8_t first_byte) const noexcept { return no_ws_buckets_[first_byte]; }
    const std::vector<int32_t>& leading_ws_bucket(uint8_t first_non_ws) const noexcept {
        return leading_ws_buckets_[first_non_ws];
    }
    const std::vector<uint32_t>& free_string_safe_bitmask() const noexcept { return free_string_safe_bitmask_; }
    const std::vector<int32_t>& string_nontrivial_tokens() const noexcept { return string_nontrivial_tokens_; }

    void set_bit(uint32_t* words, int32_t tok_id) const noexcept {
        if (tok_id >= 0 && static_cast<size_t>(tok_id) < vocab_size_) {
            words[tok_id >> 5] |= (1u << (tok_id & 31));
        }
    }

private:
    std::string resolved_path_;
    size_t vocab_size_ = 0;
    int32_t words_per_row_ = 0;
    bool is_byte_level_ = false;

    std::vector<uint8_t> byte_pool_;
    std::vector<uint32_t> tok_offset_;
    std::vector<uint32_t> tok_len_;
    std::vector<uint8_t> is_special_;

    std::vector<int32_t> eos_token_ids_;
    std::vector<uint32_t> all_valid_bitmask_;
    std::vector<uint32_t> pure_ws_bitmask_;
    std::vector<PureWsToken> pure_ws_tokens_;
    std::vector<int32_t> no_ws_buckets_[256];
    std::vector<int32_t> leading_ws_buckets_[256];
    std::vector<uint32_t> free_string_safe_bitmask_;
    std::vector<int32_t> string_nontrivial_tokens_;
};

// ============================================================================
// Compiled JSON / JSON-Schema PDA grammar & mutable generation state
// ============================================================================

enum class SchemaKind : uint8_t {
    Any = 0,
    Object,
    Array,
    String,
    Integer,
    Number,
    Boolean,
    Null,
    Union,
    EnumStrings,
    Literal,
};

struct SchemaNode {
    SchemaKind kind = SchemaKind::Any;

    // Object
    std::vector<std::string> prop_names;
    std::vector<int32_t> prop_nodes;
    uint64_t req_lo = 0;
    uint64_t req_hi = 0;
    bool allow_additional = true;
    int32_t additional_node = -1; // -1 => Any

    // Array
    int32_t item_node = -1; // -1 => Any
    int32_t min_items = 0;
    int32_t max_items = 2147483647;

    // Union
    std::vector<int32_t> branches;

    // EnumStrings (sorted unique raw UTF-8 strings)
    std::vector<std::string> enum_strings;

    // Literal (exact JSON token bytes, e.g., "true", "false", "null", "42", "-3.14")
    std::string literal;
    bool literal_is_number = false;
};

enum class FrameKind : uint8_t {
    RootDone = 0,
    ValueStart,
    Object,
    Array,
    String,
    EnumString,
    Number,
    Literal,
};

enum class ObjPhase : uint8_t {
    KeyOrEnd = 0,
    KeyStr,
    AfterKey,   // expecting ':'
    WaitValue,  // before value (used transiently)
    AfterVal,   // expecting ',' or '}'
    CommaKey,   // expecting '"' for next key
};

enum class ArrPhase : uint8_t {
    ValOrEnd = 0,
    AfterVal,   // expecting ',' or ']'
    CommaVal,   // expecting next item value
};

enum class EscState : uint8_t {
    None = 0,
    EscChar,
    EscU0,
    EscU1,
    EscU2,
    EscU3,
};

enum class NumPhase : uint8_t {
    Start = 0,
    AfterMinus,
    Zero,
    Digits,
    Dot,
    Frac,
    Exp,
    ExpSign,
    ExpDigits,
};

struct PdaFrame {
    FrameKind kind = FrameKind::RootDone;
    int32_t node_idx = 0;

    // Common string/utf8/escape state (used by String, EnumString, Object::KeyStr)
    EscState esc = EscState::None;
    uint8_t utf8_rem = 0;
    uint8_t utf8_kind = 0; // 0=normal, 1=E0 (next >= A0), 2=ED (next <= 9F), 3=F0 (next >= 90), 4=F4 (next <= 8F)
    uint16_t esc_u_val = 0;
    uint16_t high_surr = 0; // non-zero when waiting for \uDC00..\uDFFF low surrogate

    // Object state
    ObjPhase obj_phase = ObjPhase::KeyOrEnd;
    uint64_t seen_lo = 0;
    uint64_t seen_hi = 0;
    uint64_t key_match_lo = 0;
    uint64_t key_match_hi = 0;
    uint16_t key_pos = 0;
    int16_t pending_prop = -1; // >=0 known property index, -1 additional property
    bool key_can_be_additional = false;

    // Array state
    ArrPhase arr_phase = ArrPhase::ValOrEnd;
    int32_t arr_count = 0;

    // EnumString state (supports up to 128 enum strings directly via 128-bit mask; fallback scan otherwise)
    uint16_t enum_pos = 0;
    uint64_t enum_mask_lo = 0;
    uint64_t enum_mask_hi = 0;

    // Number state
    NumPhase num_phase = NumPhase::Start;
    bool allow_frac_exp = true;

    // Literal state
    uint16_t lit_pos = 0;

    // Leading/trailing/structural whitespace budget (4 at root lead/trail, 24 per delimiter inside objects/arrays)
    uint8_t ws_budget = 24;

    bool operator==(const PdaFrame& o) const noexcept;
};

static_assert(std::is_trivially_copyable_v<PdaFrame>, "PdaFrame must be trivially copyable");

struct PdaBranch {
    static constexpr int MAX_DEPTH = 64;
    union {
        char uninit_;
        PdaFrame frames[MAX_DEPTH];
    };
    int depth = 0;

    PdaBranch() noexcept : uninit_(0), depth(0) {}
    ~PdaBranch() noexcept {}
    PdaBranch(const PdaBranch& o) noexcept : depth(o.depth) {
        if (depth > 0) {
            std::memcpy(frames, o.frames, static_cast<size_t>(depth) * sizeof(PdaFrame));
        }
    }
    PdaBranch& operator=(const PdaBranch& o) noexcept {
        if (this != &o) {
            depth = o.depth;
            if (depth > 0) {
                std::memcpy(frames, o.frames, static_cast<size_t>(depth) * sizeof(PdaFrame));
            }
        }
        return *this;
    }

    bool operator==(const PdaBranch& o) const noexcept {
        if (depth != o.depth) return false;
        for (int i = 0; i < depth; ++i) {
            if (!(frames[i] == o.frames[i])) return false;
        }
        return true;
    }
};

class CompiledJsonGrammar {
public:
    static std::shared_ptr<CompiledJsonGrammar> compile_json_object(
        const VocabByteTable& vocab,
        std::string* out_err = nullptr);

    static std::shared_ptr<CompiledJsonGrammar> compile_json_schema(
        const VocabByteTable& vocab,
        const std::string& schema_json,
        std::string* out_err = nullptr);

    const std::vector<SchemaNode>& nodes() const noexcept { return nodes_; }
    int32_t root_node() const noexcept { return root_node_; }
    int32_t any_node() const noexcept { return any_node_; }
    int32_t words_per_row() const noexcept { return words_per_row_; }
    const std::vector<uint32_t>& initial_bitmask() const noexcept { return initial_bitmask_; }
    const std::string& mode() const noexcept { return mode_; }

private:
    std::string mode_;
    std::vector<SchemaNode> nodes_;
    int32_t root_node_ = 0;
    int32_t any_node_ = 0;
    int32_t words_per_row_ = 0;
    std::vector<uint32_t> initial_bitmask_;
};

class JsonGrammarState {
public:
    static constexpr int MAX_BRANCHES = 16;

    JsonGrammarState() = default;
    explicit JsonGrammarState(std::shared_ptr<const CompiledJsonGrammar> grammar);

    bool valid() const noexcept { return grammar_ != nullptr && !branches_.empty(); }
    bool is_complete() const noexcept;
    bool is_initial() const noexcept { return is_initial_; }

    // Writes vocab.words_per_row() uint32 words into out_words.
    // Returns true if at least one token (possibly EOS) is permitted.
    bool compute_bitmask(const VocabByteTable& vocab, uint32_t* out_words) const;

    // Advances the PDA across all bytes of token_id. Returns true if state remains viable.
    bool advance_token(const VocabByteTable& vocab, int32_t token_id);

private:
    std::shared_ptr<const CompiledJsonGrammar> grammar_;
    std::vector<PdaBranch> branches_;
    bool is_initial_ = true;
};

} // namespace runtime
} // namespace arkuna
