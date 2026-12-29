#include "arkuna/runtime/json_grammar.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using arkuna::runtime::CompiledJsonGrammar;
using arkuna::runtime::JsonGrammarState;
using arkuna::runtime::JsonValue;
using arkuna::runtime::VocabByteTable;
using arkuna::runtime::parse_json;

namespace {

int32_t find_exact_token(const VocabByteTable& vocab, const std::string& bytes) {
    const size_t V = vocab.vocab_size();
    for (size_t id = 0; id < V; ++id) {
        if (vocab.is_special(static_cast<int32_t>(id))) continue;
        uint32_t len = 0;
        const uint8_t* ptr = vocab.token_bytes(static_cast<int32_t>(id), len);
        if (len == bytes.size() && len > 0 && std::memcmp(ptr, bytes.data(), len) == 0) {
            return static_cast<int32_t>(id);
        }
    }
    return -1;
}

bool mask_allows(const uint32_t* mask, int32_t tok_id) {
    if (tok_id < 0) return false;
    return ((mask[tok_id >> 5] >> (tok_id & 31)) & 1u) != 0u;
}

size_t popcount_mask(const uint32_t* mask, int32_t words) {
    size_t total = 0;
    for (int32_t w = 0; w < words; ++w) {
        total += static_cast<size_t>(__builtin_popcount(mask[w]));
    }
    return total;
}

void assert_token_str_allowed(
    const VocabByteTable& vocab,
    const uint32_t* mask,
    const std::string& s,
    bool expected,
    const char* label)
{
    const int32_t tid = find_exact_token(vocab, s);
    if (tid < 0) {
        std::fprintf(stderr, "SKIP missing exact token for %s\n", label);
        return;
    }
    const bool got = mask_allows(mask, tid);
    if (got != expected) {
        std::fprintf(stderr, "FAIL [%s] token id=%d expected=%d got=%d\n",
                     label, tid, expected ? 1 : 0, got ? 1 : 0);
        std::exit(1);
    }
}

void feed_byte_tokens(
    const VocabByteTable& vocab,
    JsonGrammarState& st,
    const std::string& text)
{
    std::vector<uint32_t> mask(static_cast<size_t>(vocab.words_per_row()));
    for (size_t i = 0; i < text.size(); ++i) {
        const std::string ch(1, text[i]);
        const int32_t tid = find_exact_token(vocab, ch);
        assert(tid >= 0 && "single-byte token missing in vocab");
        assert(st.compute_bitmask(vocab, mask.data()));
        if (!mask_allows(mask.data(), tid)) {
            std::fprintf(stderr, "FAIL feed_byte_tokens rejected byte 0x%02x ('%c') at idx=%zu of %s\n",
                         static_cast<unsigned char>(text[i]), text[i], i, text.c_str());
            std::exit(1);
        }
        assert(st.advance_token(vocab, tid));
    }
}

void test_byte_decoding(const VocabByteTable& vocab, const char* name) {
    // Check ASCII, space prefix, newline, UTF-8 "東京", quote/backslash
    assert(find_exact_token(vocab, "{") >= 0);
    assert(find_exact_token(vocab, "}") >= 0);
    assert(find_exact_token(vocab, " ") >= 0);
    assert(find_exact_token(vocab, "\n") >= 0);
    assert(find_exact_token(vocab, "\"") >= 0);
    assert(find_exact_token(vocab, "\\") >= 0);
    // "東京" in UTF-8: \xE6\x9D\xB1\xE4\xBA\xAC
    const std::string tokyo = "\xE6\x9D\xB1\xE4\xBA\xAC";
    assert(find_exact_token(vocab, tokyo) >= 0 || find_exact_token(vocab, "\xE6\x9D\xB1") >= 0);
    // Special tokens must never be in normal buckets / free_string_safe
    const auto& free_mask = vocab.free_string_safe_bitmask();
    for (int32_t eos : vocab.eos_token_ids()) {
        assert(vocab.is_special(eos));
        assert(!mask_allows(free_mask.data(), eos));
    }
    std::printf("[json_grammar] PASS byte decoding (%s, vocab=%zu, words=%d, eos=%zu)\n",
                name, vocab.vocab_size(), vocab.words_per_row(), vocab.eos_token_ids().size());
}

void test_json_object_mode(const VocabByteTable& vocab, const char* name) {
    std::string err;
    auto g = CompiledJsonGrammar::compile_json_object(vocab, &err);
    assert(g != nullptr);
    const int32_t W = vocab.words_per_row();
    std::vector<uint32_t> mask(static_cast<size_t>(W));

    JsonGrammarState st(g);
    assert(st.compute_bitmask(vocab, mask.data()));
    assert_token_str_allowed(vocab, mask.data(), "{", true, "root {");
    assert_token_str_allowed(vocab, mask.data(), " {", true, "root ws {");
    assert_token_str_allowed(vocab, mask.data(), "```", false, "root reject fence");
    assert_token_str_allowed(vocab, mask.data(), "Hello", false, "root reject text");
    assert_token_str_allowed(vocab, mask.data(), "[", false, "root reject array");
    for (int32_t eos : vocab.eos_token_ids()) {
        assert(!mask_allows(mask.data(), eos));
    }

    // Feed a rich nested object
    const std::string sample = R"({"city":"Tokyo","coords":[35.68,-139.7],"ok":true,"empty":null,"esc":"a\nb\"c\\d"})";
    feed_byte_tokens(vocab, st, sample);

    // At RootDone: EOS allowed, "}\n" handled on earlier token, non-ws rejected
    assert(st.is_complete());
    assert(st.compute_bitmask(vocab, mask.data()));
    for (int32_t eos : vocab.eos_token_ids()) {
        assert(mask_allows(mask.data(), eos));
    }
    assert_token_str_allowed(vocab, mask.data(), "\n", true, "root_done allow newline");
    assert_token_str_allowed(vocab, mask.data(), "a", false, "root_done reject text");
    assert_token_str_allowed(vocab, mask.data(), "{", false, "root_done reject {");

    // Exhaust trailing_ws_budget (4 bytes)
    const int32_t nl = find_exact_token(vocab, "\n");
    for (int i = 0; i < 4; ++i) {
        assert(st.compute_bitmask(vocab, mask.data()));
        assert(mask_allows(mask.data(), nl));
        assert(st.advance_token(vocab, nl));
    }
    assert(st.compute_bitmask(vocab, mask.data()));
    assert(!mask_allows(mask.data(), nl)); // budget exhausted!
    for (int32_t eos : vocab.eos_token_ids()) {
        assert(mask_allows(mask.data(), eos));
    }

    // Check bounded leading whitespace at root (4 bytes) prevents infinite whitespace runaway
    JsonGrammarState lead_st(g);
    for (int i = 0; i < 4; ++i) {
        assert(lead_st.compute_bitmask(vocab, mask.data()));
        assert(mask_allows(mask.data(), nl));
        assert(lead_st.advance_token(vocab, nl));
    }
    assert(lead_st.compute_bitmask(vocab, mask.data()));
    assert_token_str_allowed(vocab, mask.data(), "\n", false, "root_lead reject ws after budget");
    assert_token_str_allowed(vocab, mask.data(), " ", false, "root_lead reject space after budget");
    assert_token_str_allowed(vocab, mask.data(), " {", false, "root_lead reject ' {' after budget");
    assert_token_str_allowed(vocab, mask.data(), "{", true, "root_lead still allow '{' after budget");
    const int32_t lbrace = find_exact_token(vocab, "{");
    assert(lead_st.advance_token(vocab, lbrace));

    // Check single token "}\n" completes cleanly
    JsonGrammarState st2(g);
    feed_byte_tokens(vocab, st2, R"({"a":1)");
    const int32_t close_nl = find_exact_token(vocab, "}\n");
    if (close_nl >= 0) {
        assert(st2.compute_bitmask(vocab, mask.data()));
        assert(mask_allows(mask.data(), close_nl));
        assert(st2.advance_token(vocab, close_nl));
        assert(st2.is_complete());
    }
    std::printf("[json_grammar] PASS json_object (%s)\n", name);
}

bool check_schema_accepts(const VocabByteTable& vocab, const std::shared_ptr<CompiledJsonGrammar>& g, const std::string& json_text) {
    JsonGrammarState st(g);
    std::vector<uint32_t> mask(static_cast<size_t>(vocab.words_per_row()));
    for (size_t i = 0; i < json_text.size(); ++i) {
        const std::string ch(1, json_text[i]);
        const int32_t tid = find_exact_token(vocab, ch);
        if (tid < 0) return false;
        st.compute_bitmask(vocab, mask.data());
        if (!mask_allows(mask.data(), tid)) return false;
        if (!st.advance_token(vocab, tid)) return false;
    }
    if (!st.is_complete()) return false;
    st.compute_bitmask(vocab, mask.data());
    for (int32_t eos : vocab.eos_token_ids()) {
        if (!mask_allows(mask.data(), eos)) return false;
    }
    return true;
}

void test_json_schema_mode(const VocabByteTable& vocab, const char* name) {
    const std::string schema = R"({
      "type": "object",
      "$defs": {
        "tag": { "type": "string" }
      },
      "properties": {
        "name": { "type": "string" },
        "score": { "type": "integer" },
        "ratio": { "type": ["number", "null"] },
        "status": { "type": "string", "enum": ["ok", "fail"] },
        "tags": { "type": "array", "items": { "$ref": "#/$defs/tag" }, "minItems": 1, "maxItems": 3 },
        "meta": { "anyOf": [{ "const": "v1" }, { "type": "boolean" }] }
      },
      "required": ["name", "score", "status", "tags"],
      "additionalProperties": false
    })";
    std::string err;
    auto g = CompiledJsonGrammar::compile_json_schema(vocab, schema, &err);
    if (!g) {
        std::fprintf(stderr, "FAIL compile_json_schema: %s\n", err.c_str());
        std::exit(1);
    }

    // Valid cases
    assert(check_schema_accepts(vocab, g,
        R"({"name":"arkuna","score":100,"status":"ok","tags":["gpu","hip"]})"));
    assert(check_schema_accepts(vocab, g,
        R"({"name":"rocm","score":-42,"ratio":-12.34e+5,"status":"fail","tags":["rdna4"],"meta":"v1"})"));
    assert(check_schema_accepts(vocab, g,
        R"({"name":"x","score":0,"ratio":null,"status":"ok","tags":["a","b","c"],"meta":true})"));

    // Valid pretty-printed multi-line 4-space indented JSON
    assert(check_schema_accepts(vocab, g,
        "{\n    \"name\": \"arkuna\",\n    \"score\": 100,\n    \"status\": \"ok\",\n    \"tags\": [\n        \"gpu\",\n        \"hip\"\n    ]\n}"));

    // Reject missing required key
    assert(!check_schema_accepts(vocab, g,
        R"({"name":"arkuna","score":100,"status":"ok"})"));
    // Reject unknown additional property
    assert(!check_schema_accepts(vocab, g,
        R"({"name":"arkuna","score":100,"status":"ok","tags":["a"],"extra":1})"));
    // Reject duplicate key
    assert(!check_schema_accepts(vocab, g,
        R"({"name":"a","name":"b","score":1,"status":"ok","tags":["a"]})"));
    // Reject fractional integer
    assert(!check_schema_accepts(vocab, g,
        R"({"name":"a","score":1.5,"status":"ok","tags":["a"]})"));
    // Reject exponent on integer
    assert(!check_schema_accepts(vocab, g,
        R"({"name":"a","score":1e2,"status":"ok","tags":["a"]})"));
    // Reject invalid enum value
    assert(!check_schema_accepts(vocab, g,
        R"({"name":"a","score":1,"status":"warn","tags":["a"]})"));
    // Reject minItems=0
    assert(!check_schema_accepts(vocab, g,
        R"({"name":"a","score":1,"status":"ok","tags":[]})"));
    // Reject maxItems=4
    assert(!check_schema_accepts(vocab, g,
        R"({"name":"a","score":1,"status":"ok","tags":["a","b","c","d"]})"));
    // Reject invalid meta anyOf
    assert(!check_schema_accepts(vocab, g,
        R"({"name":"a","score":1,"status":"ok","tags":["a"],"meta":"v2"})"));

    std::printf("[json_grammar] PASS json_schema (%s)\n", name);
}

void bench_muse_latency(const VocabByteTable& vocab) {
    const std::string schema = R"({
      "type": "object",
      "properties": {
        "name": { "type": "string" },
        "score": { "type": "integer" },
        "status": { "type": "string", "enum": ["ok", "fail"] },
        "tags": { "type": "array", "items": { "type": "string" }, "minItems": 1, "maxItems": 3 }
      },
      "required": ["name", "score", "status", "tags"],
      "additionalProperties": false
    })";
    std::string err;
    auto g = CompiledJsonGrammar::compile_json_schema(vocab, schema, &err);
    assert(g != nullptr);

    struct Probe {
        const char* label;
        const char* prefix;
    };
    const Probe probes[] = {
        {"root_init", ""},
        {"obj_key_start", "{"},
        {"free_string", R"({"name":")"},
        {"integer", R"({"name":"arkuna","score":)"},
        {"enum_string", R"({"name":"arkuna","score":100,"status":")"},
        {"array_val", R"({"name":"arkuna","score":100,"status":"ok","tags":[)"},
        {"root_done", R"({"name":"arkuna","score":100,"status":"ok","tags":["gpu"]})"},
    };

    std::vector<uint32_t> mask(static_cast<size_t>(vocab.words_per_row()));
    double sum_us = 0.0;
    double max_us = 0.0;
    int n_probes = 0;

    for (const auto& p : probes) {
        JsonGrammarState st(g);
        feed_byte_tokens(vocab, st, p.prefix);
        // Warm once + average 20 runs
        st.compute_bitmask(vocab, mask.data());
        const int iters = 20;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            st.compute_bitmask(vocab, mask.data());
        }
        auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        const size_t pc = popcount_mask(mask.data(), vocab.words_per_row());
        std::printf("  [bench] %-14s avg=%.1f us (allowed=%zu / %zu)\n", p.label, us, pc, vocab.vocab_size());
        sum_us += us;
        max_us = std::max(max_us, us);
        n_probes++;
    }
    const double avg_us = sum_us / n_probes;
    std::printf("[json_grammar] BENCH Muse-Glimmer-202K avg=%.1f us max=%.1f us\n", avg_us, max_us);
    if (max_us >= 1000.0) {
        std::fprintf(stderr, "FAIL latency budget exceeded: max_us=%.1f >= 1000.0\n", max_us);
        std::exit(1);
    }
}

} // namespace

int main() {
    // Self-test JSON parser surrogate decoding
    JsonValue jv;
    std::string err;
    assert(parse_json(R"({"emoji":"\uD83D\uDE00","arr":[1,2.5,true,false,null]})", jv, &err));
    assert(jv.get("emoji")->str_val == "\xF0\x9F\x98\x80");
    std::printf("[json_grammar] PASS RFC 8259 parser & UTF-16 surrogate pair test\n");

    const char* env_models = std::getenv("ARKUNA_MODEL_DIR");
    const std::string model_root = (env_models && env_models[0] != '\0') ? std::string(env_models) : std::string("../models");
    struct TokSpec {
        const char* name;
        std::string path;
        std::vector<int32_t> eos;
        size_t padded_vocab;
    };
    const TokSpec specs[] = {
        {"Muse-Glimmer-1.5-30B", model_root + "/Muse-Glimmer-1.5-30B/tokenizer.json", {200001, 200008}, 202048},
    };

    int loaded_count = 0;
    for (const auto& s : specs) {
        VocabByteTable vocab;
        auto t0 = std::chrono::steady_clock::now();
        if (!vocab.load_from_file(s.path.c_str(), s.eos, s.padded_vocab, &err)) {
            std::fprintf(stderr, "[json_grammar] SKIP %s (not found): %s\n", s.name, err.c_str());
            continue;
        }
        ++loaded_count;
        auto t1 = std::chrono::steady_clock::now();
        const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("[json_grammar] Loaded %s in %.1f ms (pure_ws=%zu, nontrivial_str=%zu)\n",
                    s.name, load_ms, vocab.pure_ws_tokens().size(), vocab.string_nontrivial_tokens().size());
        test_byte_decoding(vocab, s.name);
        test_json_object_mode(vocab, s.name);
        test_json_schema_mode(vocab, s.name);
        bench_muse_latency(vocab);
    }
    if (loaded_count == 0) {
        std::fprintf(stderr, "FAIL: no supported model tokenizer.json found under %s\n", model_root.c_str());
        return 1;
    }

    std::printf("[json_grammar] ALL TESTS PASSED!\n");
    return 0;
}
