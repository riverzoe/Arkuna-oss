#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "arkuna/models/muse_glimmer/engine.hpp"

using namespace arkuna::models::muse_glimmer;

static std::vector<int32_t> parse_csv_tokens(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

int main(int argc, char** argv) {
    const char* env_models = std::getenv("ARKUNA_MODEL_DIR");
    const std::string model_root = (env_models && env_models[0] != '\0') ? std::string(env_models) : std::string("../models");
    std::string bin_path = model_root + "/muse_glimmer_15_30b_q2_3bit.r9700bin";
    if (!std::filesystem::exists(bin_path)) {
        bin_path = model_root + "/muse_glimmer_15_30b_rocmfp4.r9700bin";
    }
    int device_id = 0;
    int tp_size = 1;
    std::vector<int> tp_devices;
    int32_t max_seq = 4096;
    int32_t gen_tokens = 64;
    std::string tokens_csv = "200000,9906,11,1268,527,499,30";
    std::string dump_logits_path;
    std::string drafter_path;
    int32_t draft_len = 7;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) bin_path = argv[++i];
        else if (a == "--device" && i + 1 < argc) device_id = std::atoi(argv[++i]);
        else if (a == "--tp" && i + 1 < argc) tp_size = std::atoi(argv[++i]);
        else if (a == "--devices" && i + 1 < argc) {
            std::stringstream ds(argv[++i]);
            std::string item;
            tp_devices.clear();
            while (std::getline(ds, item, ',')) {
                if (!item.empty()) tp_devices.push_back(std::stoi(item));
            }
        }
        else if (a == "--max-seq" && i + 1 < argc) max_seq = std::atoi(argv[++i]);
        else if (a == "--gen" && i + 1 < argc) gen_tokens = std::atoi(argv[++i]);
        else if (a == "--tokens" && i + 1 < argc) tokens_csv = argv[++i];
        else if (a == "--dump-logits" && i + 1 < argc) dump_logits_path = argv[++i];
        else if (a == "--drafter" && i + 1 < argc) drafter_path = argv[++i];
        else if (a == "--draft-len" && i + 1 < argc) draft_len = std::atoi(argv[++i]);
    }

    auto prompt = parse_csv_tokens(tokens_csv);
    if (prompt.empty()) {
        std::fprintf(stderr, "Empty prompt tokens\n");
        return 1;
    }

    MuseGlimmerEngine engine;
    if (tp_size > 1) {
        if (tp_devices.empty()) tp_devices = {0, 1};
        engine.set_tp_devices(tp_devices);
        device_id = tp_devices[0];
    } else if (tp_devices.size() == 1) {
        device_id = tp_devices[0];
    }
    engine.init(bin_path, device_id, max_seq);

    auto print_vram = [&](const char* label) {
        if (engine.tp_size() == 2) {
            for (int r = 0; r < 2; ++r) {
                const int d = tp_devices[r];
                ARKUNA_HIP_CHECK(hipSetDevice(d));
                size_t free_b = 0, total_b = 0;
                ARKUNA_HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
                std::printf("  VRAM[%s] GPU %d (rank %d): used=%.2f GiB / %.2f GiB (free=%.2f GiB)\n",
                            label, d, r,
                            (total_b - free_b) / (1024.0 * 1024.0 * 1024.0),
                            total_b / (1024.0 * 1024.0 * 1024.0),
                            free_b / (1024.0 * 1024.0 * 1024.0));
            }
            ARKUNA_HIP_CHECK(hipSetDevice(tp_devices[0]));
        } else {
            size_t free_b = 0, total_b = 0;
            ARKUNA_HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
            std::printf("  VRAM[%s] GPU %d: used=%.2f GiB / %.2f GiB (free=%.2f GiB)\n",
                        label, device_id,
                        (total_b - free_b) / (1024.0 * 1024.0 * 1024.0),
                        total_b / (1024.0 * 1024.0 * 1024.0),
                        free_b / (1024.0 * 1024.0 * 1024.0));
        }
    };
    print_vram("target");

    // 1. Prompt prefill (token-by-token eager first for exact logits dump)
    engine.set_use_hip_graph(false);
    for (size_t i = 0; i < prompt.size(); ++i) {
        const bool is_last = (i + 1 == prompt.size());
        engine.step_forward(prompt[i], static_cast<int32_t>(i), is_last);
    }

    std::vector<float> logits_eager;
    engine.copy_logits_to_host(logits_eager);

    // Top-5 logits
    std::vector<int32_t> idx(logits_eager.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int32_t>(i);
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                      [&](int32_t a, int32_t b) { return logits_eager[a] > logits_eager[b]; });
    std::printf("Eager Top-5 after prompt (%zu tokens):\n", prompt.size());
    for (int k = 0; k < 5; ++k) {
        std::printf("  #%d: tok=%d logit=%.4f\n", k + 1, idx[k], logits_eager[idx[k]]);
    }

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(logits_eager.data()),
                  static_cast<std::streamsize>(logits_eager.size() * sizeof(float)));
        std::printf("Dumped %zu FP32 logits to %s\n", logits_eager.size(), dump_logits_path.c_str());
    }

    // 2. Verify HIP Graph parity vs Eager on the exact same prompt
    engine.reset_state();
    engine.set_use_hip_graph(true);
    for (size_t i = 0; i < prompt.size(); ++i) {
        const bool is_last = (i + 1 == prompt.size());
        engine.step_forward(prompt[i], static_cast<int32_t>(i), is_last);
    }
    std::vector<float> logits_graph;
    engine.copy_logits_to_host(logits_graph);

    float max_diff = 0.0f;
    for (size_t i = 0; i < logits_eager.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(logits_eager[i] - logits_graph[i]));
    }
    std::printf("HIP Graph vs Eager max_abs_diff = %.3e\n", max_diff);
    if (max_diff > 1e-4f) {
        std::fprintf(stderr, "FAIL: HIP Graph mismatch!\n");
        return 1;
    }

    // 3. Benchmark B=1 Greedy Decode with HIP Graph
    int32_t cur_tok = idx[0];
    int32_t pos = static_cast<int32_t>(prompt.size());
    // Warmup 2 steps
    for (int w = 0; w < 2; ++w) {
        cur_tok = engine.step_decode_greedy(cur_tok, pos++);
    }

    std::vector<int32_t> generated;
    generated.reserve(gen_tokens);
    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < gen_tokens; ++s) {
        cur_tok = engine.step_decode_greedy(cur_tok, pos++);
        generated.push_back(cur_tok);
    }
    auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    std::printf("B=1 Decode (HIP Graph): %d tokens in %.3fs -> %.2f tok/s\n",
                gen_tokens, sec, static_cast<double>(gen_tokens) / sec);
    std::printf("Generated IDs:");
    for (int i = 0; i < std::min<int>(24, static_cast<int>(generated.size())); ++i) {
        std::printf(" %d", generated[i]);
    }
    std::printf("\n");

    // 4. Benchmark Prefill B=32 (256 tokens) and B=256/512 (512 tokens, WMMA b64) with HIP Graph
    engine.reset_state();
    std::vector<int32_t> pf_toks(512, prompt[0]);
    // Warmup B=32
    engine.step_prefill_batch32(pf_toks.data(), 0);
    ARKUNA_HIP_CHECK(hipStreamSynchronize(engine.stream()));
    engine.reset_state();

    auto tp0 = std::chrono::steady_clock::now();
    for (int off = 0; off < 256; off += 32) {
        engine.step_prefill_batch32(pf_toks.data() + off, off);
    }
    ARKUNA_HIP_CHECK(hipStreamSynchronize(engine.stream()));
    auto tp1 = std::chrono::steady_clock::now();
    const double pf32_sec = std::chrono::duration<double>(tp1 - tp0).count();
    std::printf("Prefill B=32  (HIP Graph + WMMA b32): 256 tokens in %.3fs -> %.1f tok/s\n",
                pf32_sec, 256.0 / pf32_sec);

    // Warmup B=256 (step_prefill_batch512)
    engine.reset_state();
    engine.step_prefill_batch512(pf_toks.data(), 0);
    ARKUNA_HIP_CHECK(hipStreamSynchronize(engine.stream()));
    engine.reset_state();

    auto tp2 = std::chrono::steady_clock::now();
    engine.step_prefill_batch512(pf_toks.data(), 0);
    ARKUNA_HIP_CHECK(hipStreamSynchronize(engine.stream()));
    auto tp3 = std::chrono::steady_clock::now();
    const double pf512_sec = std::chrono::duration<double>(tp3 - tp2).count();
    std::printf("Prefill B=256 (HIP Graph + WMMA b64): 512 tokens in %.3fs -> %.1f tok/s\n",
                pf512_sec, 512.0 / pf512_sec);

    // 5. Optional DFlash-2 Speculative Decoding Verification & Benchmark
    if (!drafter_path.empty()) {
        engine.init_drafter(drafter_path);
        print_vram("with_drafter");
        engine.reset_state();
        engine.set_use_hip_graph(true);

        // Prefill prompt (ingests target aux hidden states into DFlash-2 KV cache)
        for (size_t i = 0; i < prompt.size(); ++i) {
            const bool is_last = (i + 1 == prompt.size());
            engine.step_forward(prompt[i], static_cast<int32_t>(i), is_last);
        }
        std::vector<float> logits_df;
        engine.copy_logits_to_host(logits_df);
        int32_t first_tok = static_cast<int32_t>(
            std::max_element(logits_df.begin(), logits_df.end()) - logits_df.begin());

        // Warmup 1 DFlash-2 step
        int32_t cur = first_tok;
        int32_t p = static_cast<int32_t>(prompt.size());
        auto w_emitted = engine.step_speculative_mtp(cur, p, draft_len);
        (void)w_emitted;

        // Reset and run timed greedy DFlash-2 generation, checking exact parity vs B=1!
        engine.reset_state();
        for (size_t i = 0; i < prompt.size(); ++i) {
            const bool is_last = (i + 1 == prompt.size());
            engine.step_forward(prompt[i], static_cast<int32_t>(i), is_last);
        }
        ARKUNA_HIP_CHECK(hipStreamSynchronize(engine.stream()));
        cur = first_tok;
        p = static_cast<int32_t>(prompt.size());
        std::vector<int32_t> df_gen;
        int32_t steps = 0;
        auto td0 = std::chrono::steady_clock::now();
        while (static_cast<int32_t>(df_gen.size()) < gen_tokens) {
            auto emitted = engine.step_speculative_mtp(cur, p, draft_len);
            ++steps;
            for (int32_t t : emitted) {
                df_gen.push_back(t);
                if (static_cast<int32_t>(df_gen.size()) >= gen_tokens) break;
            }
        }
        auto td1 = std::chrono::steady_clock::now();
        const double df_sec = std::chrono::duration<double>(td1 - td0).count();
        const double avg_acc = static_cast<double>(df_gen.size()) / std::max(1, steps);
        std::printf("DFlash-2 (D=%d, HIP Graph): %zu tokens in %.3fs (%d steps, avg_acc=%.2f, %.2f ms/step) -> %.2f tok/s\n",
                    draft_len, df_gen.size(), df_sec, steps, avg_acc,
                    (df_sec * 1000.0) / std::max(1, steps),
                    static_cast<double>(df_gen.size()) / df_sec);

        // Micro-benchmark standalone Verify(B=1+D) latency to isolate verify vs draft+ingest
        std::vector<int32_t> v_toks(draft_len + 1, first_tok);
        engine.step_verify_batch(v_toks.data(), static_cast<int32_t>(prompt.size()), draft_len + 1, nullptr);
        ARKUNA_HIP_CHECK(hipStreamSynchronize(engine.stream()));
        auto tv0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 10; ++r) {
            engine.step_verify_batch(v_toks.data(), static_cast<int32_t>(prompt.size()), draft_len + 1, nullptr);
        }
        ARKUNA_HIP_CHECK(hipStreamSynchronize(engine.stream()));
        auto tv1 = std::chrono::steady_clock::now();
        const double verify_ms = std::chrono::duration<double, std::milli>(tv1 - tv0).count() / 10.0;
        const double total_step_ms = (df_sec * 1000.0) / std::max(1, steps);
        std::printf("  Step breakdown: verify(B=%d)=%.2f ms, draft+ingest+sample=%.2f ms\n",
                    draft_len + 1, verify_ms, total_step_ms - verify_ms);
        std::printf("DFlash-2 IDs:");
        for (int i = 0; i < std::min<int>(24, static_cast<int>(df_gen.size())); ++i) {
            std::printf(" %d", df_gen[i]);
        }
        std::printf("\n");
        // Check exact greedy parity vs B=1 (generated[0..])
        // Note: B=1 ran 2 warmup steps before recording generated[], so compare cleanly from a fresh run
        engine.reset_state();
        for (size_t i = 0; i < prompt.size(); ++i) {
            engine.step_forward(prompt[i], static_cast<int32_t>(i), i + 1 == prompt.size());
        }
        int32_t b1_cur = first_tok;
        int32_t b1_pos = static_cast<int32_t>(prompt.size());
        int32_t matches = 0;
        for (size_t i = 0; i < df_gen.size(); ++i) {
            b1_cur = engine.step_decode_greedy(b1_cur, b1_pos++);
            if (b1_cur == df_gen[i]) ++matches;
        }
        std::printf("  Greedy Parity (DFlash-2 vs B=1): %d / %zu exact match\n", matches, df_gen.size());
        if (matches != static_cast<int32_t>(df_gen.size())) {
            std::fprintf(stderr, "FAIL: DFlash-2 greedy parity mismatch!\n");
            return 1;
        }
    }

    return 0;
}
