#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "arkuna/kernels/common.hpp"
#include "arkuna/kernels/dspark.hpp"
#include "arkuna/kernels/wmma_gemm.hpp"
#include "arkuna/kernels/muse_glimmer.hpp"
#include "arkuna/kernels/sampling.hpp"
#include "arkuna/models/muse_glimmer/config.hpp"

using namespace arkuna::kernels;
namespace cfg = arkuna::models::muse_glimmer::config;

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static std::vector<float> dequant_q8(const std::vector<BlockQ8>& blocks) {
    std::vector<float> out(blocks.size() * 32);
    for (size_t i = 0; i < blocks.size(); ++i) {
        for (int j = 0; j < 32; ++j) {
            out[i * 32 + j] = static_cast<float>(blocks[i].qs[j]) * blocks[i].d;
        }
    }
    return out;
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

int main(int argc, char** argv) {
    int n_devs_init = 0;
    ARKUNA_HIP_CHECK(hipGetDeviceCount(&n_devs_init));
    int dev = (argc > 1) ? std::atoi(argv[1]) : ((n_devs_init > 1) ? 1 : 0);
    ARKUNA_HIP_CHECK(hipSetDevice(dev));
    hipDeviceProp_t prop{};
    ARKUNA_HIP_CHECK(hipGetDeviceProperties(&prop, dev));
    std::printf("Testing Muse-Glimmer HIP kernels on GPU %d: %s\n", dev, prop.name);

    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 1. Test BF16 Embedding + Weightless RMSNorm
    {
        const int32_t V = 64, H = 6656, B = 2;
        std::vector<uint16_t> h_tab(V * H);
        for (auto& v : h_tab) v = f32_to_bf16(nd(rng));
        std::vector<int32_t> h_toks = {7, 42};
        std::vector<float> ref(B * H);
        for (int b = 0; b < B; ++b) {
            double ss = 0.0;
            for (int i = 0; i < H; ++i) {
                float v = bf16_to_f32(h_tab[h_toks[b] * H + i]);
                ref[b * H + i] = v;
                ss += double(v) * double(v);
            }
            float inv = 1.0f / std::sqrt(float(ss / H) + cfg::RMS_NORM_EPS);
            for (int i = 0; i < H; ++i) ref[b * H + i] *= inv;
        }

        uint16_t* d_tab; int32_t* d_toks; float* d_out;
        ARKUNA_HIP_CHECK(hipMalloc(&d_tab, h_tab.size() * sizeof(uint16_t)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_toks, B * sizeof(int32_t)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_out, B * H * sizeof(float)));
        ARKUNA_HIP_CHECK(hipMemcpy(d_tab, h_tab.data(), h_tab.size() * 2, hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(d_toks, h_toks.data(), B * 4, hipMemcpyHostToDevice));

        launch_muse_embed_bf16_norm_batch_dev(d_tab, d_toks, d_out, H, cfg::RMS_NORM_EPS, B);
        ARKUNA_HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> got(B * H);
        ARKUNA_HIP_CHECK(hipMemcpy(got.data(), d_out, B * H * 4, hipMemcpyDeviceToHost));
        float err = max_abs_diff(got, ref);
        std::printf("  [1] embed_bf16_norm: max_abs_err=%.3e\n", err);
        if (err > 1e-4f) return 1;
        ARKUNA_HIP_CHECK(hipFree(d_tab)); ARKUNA_HIP_CHECK(hipFree(d_toks)); ARKUNA_HIP_CHECK(hipFree(d_out));
    }

    // 2. Test Fused Post-Norm + Residual Add + Pre-Norm + Q8
    {
        const int32_t H = 6656, B = 2;
        std::vector<float> h_res(B * H), h_in(B * H), h_pw(H), h_nw(H);
        for (auto& v : h_res) v = nd(rng);
        for (auto& v : h_in) v = nd(rng);
        for (auto& v : h_pw) v = nd(rng) * 0.2f;
        for (auto& v : h_nw) v = nd(rng) * 0.2f;

        std::vector<float> ref_res = h_res;
        std::vector<float> ref_norm(B * H);
        for (int b = 0; b < B; ++b) {
            double ss1 = 0.0;
            for (int i = 0; i < H; ++i) ss1 += double(h_in[b * H + i]) * h_in[b * H + i];
            float inv1 = 1.0f / std::sqrt(float(ss1 / H) + cfg::POST_NORM_EPS);
            double ss2 = 0.0;
            for (int i = 0; i < H; ++i) {
                ref_res[b * H + i] += h_in[b * H + i] * inv1 * (1.0f + h_pw[i]);
                ss2 += double(ref_res[b * H + i]) * ref_res[b * H + i];
            }
            float inv2 = 1.0f / std::sqrt(float(ss2 / H) + cfg::RMS_NORM_EPS);
            for (int i = 0; i < H; ++i) {
                ref_norm[b * H + i] = ref_res[b * H + i] * inv2 * (1.0f + h_nw[i]);
            }
        }

        float *d_res, *d_in, *d_pw, *d_nw;
        BlockQ8* d_q8;
        ARKUNA_HIP_CHECK(hipMalloc(&d_res, B * H * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&d_in, B * H * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&d_pw, H * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&d_nw, H * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&d_q8, B * (H / 32) * sizeof(BlockQ8)));
        ARKUNA_HIP_CHECK(hipMemcpy(d_res, h_res.data(), B * H * 4, hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(d_in, h_in.data(), B * H * 4, hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(d_pw, h_pw.data(), H * 4, hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(d_nw, h_nw.data(), H * 4, hipMemcpyHostToDevice));

        launch_muse_post_norm_add_pre_norm_q8_batch(
            d_res, d_in, d_pw, d_nw, d_q8, H, cfg::POST_NORM_EPS, cfg::RMS_NORM_EPS, B);
        ARKUNA_HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> got_res(B * H);
        std::vector<BlockQ8> got_q8(B * (H / 32));
        ARKUNA_HIP_CHECK(hipMemcpy(got_res.data(), d_res, B * H * 4, hipMemcpyDeviceToHost));
        ARKUNA_HIP_CHECK(hipMemcpy(got_q8.data(), d_q8, got_q8.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));
        float err_res = max_abs_diff(got_res, ref_res);
        float err_q8 = max_abs_diff(dequant_q8(got_q8), ref_norm);
        std::printf("  [2] post_norm_add_pre_norm_q8: res_err=%.3e q8_err=%.3e\n", err_res, err_q8);
        if (err_res > 1e-4f || err_q8 > 0.05f) return 1;
        ARKUNA_HIP_CHECK(hipFree(d_res)); ARKUNA_HIP_CHECK(hipFree(d_in));
        ARKUNA_HIP_CHECK(hipFree(d_pw)); ARKUNA_HIP_CHECK(hipFree(d_nw)); ARKUNA_HIP_CHECK(hipFree(d_q8));
    }

    // 3. Test QK-Norm + RoPE + KV Store + GQA + Sigmoid Gate + Q8 (both SWA RoPE and Full NoPE)
    for (int mode = 0; mode < 2; ++mode) {
        const bool is_swa = (mode == 0);
        const bool apply_rope = is_swa;
        const int32_t n_q = 32, n_kv = 2, hd = 128, cap = 64, swa_win = 4, T = 6;

        std::vector<float> h_q_all(T * n_q * hd), h_k_all(T * n_kv * hd), h_v_all(T * n_kv * hd), h_g_all(T * n_q * hd);
        for (auto& v : h_q_all) v = nd(rng);
        for (auto& v : h_k_all) v = nd(rng);
        for (auto& v : h_v_all) v = nd(rng);
        for (auto& v : h_g_all) v = nd(rng);

        // CPU reference
        std::vector<float> ref_k_cache(T * n_kv * hd), ref_v_cache(T * n_kv * hd);
        std::vector<float> ref_q_proc = h_q_all;
        auto apply_qk_rope = [&](float* vec, int pos, float scale) {
            double ss = 0.0;
            for (int d = 0; d < hd; ++d) ss += double(vec[d]) * vec[d];
            float inv = 1.0f / std::sqrt(float(ss / hd) + cfg::RMS_NORM_EPS) * scale;
            for (int d = 0; d < hd; ++d) vec[d] *= inv;
            if (apply_rope) {
                for (int d = 0; d < hd / 2; ++d) {
                    float ang = float(pos) * std::pow(cfg::ROPE_THETA, -2.0f * d / hd);
                    float c = std::cos(ang), s = std::sin(ang);
                    float x0 = vec[d], x1 = vec[d + hd / 2];
                    vec[d] = x0 * c - x1 * s;
                    vec[d + hd / 2] = x1 * c + x0 * s;
                }
            }
        };
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < n_q; ++h) apply_qk_rope(&ref_q_proc[(t * n_q + h) * hd], t, cfg::QK_SCALE_FACTOR);
            for (int h = 0; h < n_kv; ++h) {
                std::vector<float> kv(hd);
                for (int d = 0; d < hd; ++d) kv[d] = h_k_all[(t * n_kv + h) * hd + d];
                apply_qk_rope(kv.data(), t, 1.0f);
                for (int d = 0; d < hd; ++d) {
                    ref_k_cache[(t * n_kv + h) * hd + d] = __half2float(__float2half(kv[d]));
                    ref_v_cache[(t * n_kv + h) * hd + d] = __half2float(__float2half(h_v_all[(t * n_kv + h) * hd + d]));
                }
            }
        }
        // Reference attention at last token t = T - 1
        const int t_last = T - 1;
        const int t_start = is_swa ? std::max(0, t_last - swa_win + 1) : 0;
        const float attn_scale = 1.0f / std::sqrt(float(hd));
        std::vector<float> ref_out(n_q * hd, 0.0f);
        for (int qh = 0; qh < n_q; ++qh) {
            int kvh = qh / (n_q / n_kv);
            std::vector<float> scores;
            float mx = -1e30f;
            for (int t = t_start; t <= t_last; ++t) {
                float dot = 0.0f;
                for (int d = 0; d < hd; ++d) {
                    dot += ref_q_proc[(t_last * n_q + qh) * hd + d] * ref_k_cache[(t * n_kv + kvh) * hd + d];
                }
                dot *= attn_scale;
                scores.push_back(dot);
                mx = std::max(mx, dot);
            }
            float sum = 0.0f;
            for (auto& s : scores) { s = std::exp(s - mx); sum += s; }
            for (int idx = 0; idx < (int)scores.size(); ++idx) {
                float w = scores[idx] / sum;
                int t = t_start + idx;
                for (int d = 0; d < hd; ++d) {
                    ref_out[qh * hd + d] += w * ref_v_cache[(t * n_kv + kvh) * hd + d];
                }
            }
            for (int d = 0; d < hd; ++d) {
                float g = h_g_all[(t_last * n_q + qh) * hd + d];
                ref_out[qh * hd + d] *= 1.0f / (1.0f + std::exp(-g));
            }
        }

        float *d_q, *d_k, *d_v, *d_g;
        __half *d_kc, *d_vc;
        int32_t* d_pos0;
        BlockQ8* d_q8;
        ARKUNA_HIP_CHECK(hipMalloc(&d_q, T * n_q * hd * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&d_k, T * n_kv * hd * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&d_v, T * n_kv * hd * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&d_g, T * n_q * hd * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&d_kc, cap * n_kv * hd * sizeof(__half)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_vc, cap * n_kv * hd * sizeof(__half)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_pos0, 4));
        ARKUNA_HIP_CHECK(hipMalloc(&d_q8, T * (n_q * hd / 32) * sizeof(BlockQ8)));

        ARKUNA_HIP_CHECK(hipMemcpy(d_q, h_q_all.data(), h_q_all.size() * 4, hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(d_k, h_k_all.data(), h_k_all.size() * 4, hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(d_v, h_v_all.data(), h_v_all.size() * 4, hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(d_g, h_g_all.data(), h_g_all.size() * 4, hipMemcpyHostToDevice));
        int32_t pos0 = 0;
        ARKUNA_HIP_CHECK(hipMemcpy(d_pos0, &pos0, 4, hipMemcpyHostToDevice));

        launch_muse_qk_norm_rope_kv_store_batch_dev(
            d_q, d_k, d_v, d_kc, d_vc, d_pos0, n_q, n_kv, hd, cap,
            is_swa, apply_rope, cfg::ROPE_THETA, cfg::QK_SCALE_FACTOR, cfg::RMS_NORM_EPS, T);
        launch_muse_gqa_gated_q8_batch_dev(
            d_q, d_kc, d_vc, d_g, d_q8, d_pos0, n_q, n_kv, hd, cap,
            swa_win, is_swa, attn_scale, T);
        ARKUNA_HIP_CHECK(hipDeviceSynchronize());

        std::vector<BlockQ8> got_q8_all(T * (n_q * hd / 32));
        ARKUNA_HIP_CHECK(hipMemcpy(got_q8_all.data(), d_q8, got_q8_all.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));
        std::vector<BlockQ8> got_last(got_q8_all.begin() + t_last * (n_q * hd / 32), got_q8_all.end());
        float err = max_abs_diff(dequant_q8(got_last), ref_out);
        std::printf("  [3.%d] qk_norm_rope+gqa_gated_q8 (%s): max_abs_err=%.3e\n", mode, is_swa ? "SWA+RoPE" : "Full+NoPE", err);
        if (err > 0.03f) return 1;

        ARKUNA_HIP_CHECK(hipFree(d_q)); ARKUNA_HIP_CHECK(hipFree(d_k));
        ARKUNA_HIP_CHECK(hipFree(d_v)); ARKUNA_HIP_CHECK(hipFree(d_g));
        ARKUNA_HIP_CHECK(hipFree(d_kc)); ARKUNA_HIP_CHECK(hipFree(d_vc));
        ARKUNA_HIP_CHECK(hipFree(d_pos0)); ARKUNA_HIP_CHECK(hipFree(d_q8));
    }

    // 4. Test BF16 LM-Head + output_multiplier + tanh softcap
    {
        const int32_t V = 256, K = 6656, B = 2;
        std::vector<uint16_t> h_w(V * K);
        std::vector<float> h_x(B * K);
        for (auto& v : h_w) v = f32_to_bf16(nd(rng) * 0.1f);
        for (auto& v : h_x) v = nd(rng);

        std::vector<float> ref(B * V);
        for (int b = 0; b < B; ++b) {
            for (int m = 0; m < V; ++m) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += double(bf16_to_f32(h_w[m * K + k])) * h_x[b * K + k];
                ref[b * V + m] = cfg::FINAL_LOGIT_SOFTCAPPING *
                    std::tanh(float(acc) * (cfg::OUTPUT_MULTIPLIER / cfg::FINAL_LOGIT_SOFTCAPPING));
            }
        }

        uint16_t* d_w; float *d_x, *d_y;
        ARKUNA_HIP_CHECK(hipMalloc(&d_w, h_w.size() * 2));
        ARKUNA_HIP_CHECK(hipMalloc(&d_x, h_x.size() * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&d_y, ref.size() * 4));
        ARKUNA_HIP_CHECK(hipMemcpy(d_w, h_w.data(), h_w.size() * 2, hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice));

        launch_muse_lm_head_bf16_softcap_batch(
            d_w, d_x, d_y, V, K, cfg::OUTPUT_MULTIPLIER, cfg::FINAL_LOGIT_SOFTCAPPING, B);
        ARKUNA_HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> got(B * V);
        ARKUNA_HIP_CHECK(hipMemcpy(got.data(), d_y, ref.size() * 4, hipMemcpyDeviceToHost));
        float err = max_abs_diff(got, ref);
        std::printf("  [4] lm_head_bf16_softcap: max_abs_err=%.3e\n", err);
        if (err > 1e-3f) return 1;

        ARKUNA_HIP_CHECK(hipFree(d_w)); ARKUNA_HIP_CHECK(hipFree(d_x)); ARKUNA_HIP_CHECK(hipFree(d_y));
    }

    // 5. Test Phase 1 Chunk-32 SoA + 1-bit XOR Swizzle GEMV (single, pair, quad; K=6656 tail + M=67)
    {
        static constexpr int8_t k_cb16[16] = {0, 1, 2, 3, 4, 6, 8, 10, 0, -1, -2, -3, -4, -6, -8, -10};
        auto ue4m3_f32 = [](uint8_t x) -> float {
            if (x > 0x7eu) return 0.0f;
            uint32_t exp = (x >> 3) & 0xFu;
            uint32_t man = x & 0x7u;
            if (exp == 0u) return static_cast<float>(man) * (1.0f / 1024.0f);
            uint32_t bits = ((exp + 119u) << 23) | (man << 20);
            float f;
            std::memcpy(&f, &bits, 4);
            return f;
        };
        auto make_fp4_weights = [&](int32_t M, int32_t K, std::vector<uint8_t>& out) {
            const int32_t nb = K / 32;
            out.resize(static_cast<size_t>(M) * nb * sizeof(BlockRoCmFP4Fast));
            std::uniform_int_distribution<int> byte_dist(0, 255);
            std::uniform_int_distribution<int> scale_dist(0x20, 0x48);
            for (size_t i = 0; i < static_cast<size_t>(M) * nb; ++i) {
                auto* b = reinterpret_cast<BlockRoCmFP4Fast*>(out.data()) + i;
                for (int j = 0; j < 16; ++j) b->qs[j] = static_cast<uint8_t>(byte_dist(rng));
                b->e = static_cast<uint8_t>(scale_dist(rng));
            }
        };
        auto make_q8 = [&](int32_t B, int32_t K, std::vector<BlockQ8>& out) {
            const int32_t nb = K / 32;
            out.resize(static_cast<size_t>(B) * nb);
            std::uniform_int_distribution<int> q_dist(-127, 127);
            for (auto& blk : out) {
                for (int j = 0; j < 32; ++j) blk.qs[j] = static_cast<int8_t>(q_dist(rng));
                blk.d = 0.01f + std::fabs(nd(rng)) * 0.02f;
            }
        };
        auto ref_gemv_fp4_q8 = [&](const uint8_t* w_raw, const std::vector<BlockQ8>& x_q8,
                                   int32_t M, int32_t K, int32_t B, std::vector<float>& y_ref) {
            const int32_t nb = K / 32;
            const auto* wb = reinterpret_cast<const BlockRoCmFP4Fast*>(w_raw);
            y_ref.assign(static_cast<size_t>(B) * M, 0.0f);
            for (int32_t b = 0; b < B; ++b) {
                for (int32_t m = 0; m < M; ++m) {
                    double acc = 0.0;
                    for (int32_t ib = 0; ib < nb; ++ib) {
                        const auto& wblk = wb[static_cast<size_t>(m) * nb + ib];
                        const auto& xblk = x_q8[static_cast<size_t>(b) * nb + ib];
                        int32_t sumi = 0;
                        for (int j = 0; j < 16; ++j) {
                            sumi += static_cast<int32_t>(k_cb16[wblk.qs[j] & 0xFu]) * xblk.qs[j];
                            sumi += static_cast<int32_t>(k_cb16[wblk.qs[j] >> 4]) * xblk.qs[j + 16];
                        }
                        acc += static_cast<double>(ue4m3_f32(wblk.e) * xblk.d) * static_cast<double>(sumi);
                    }
                    y_ref[static_cast<size_t>(b) * M + m] = static_cast<float>(acc);
                }
            }
        };

        const int32_t K = 6656; // 208 blocks = 6*32 + 16 tail
        const int32_t M_single = 67; // non-multiple of 4
        std::vector<uint8_t> h_w0, h_w1, h_w2, h_w3;
        make_fp4_weights(M_single, K, h_w0);
        make_fp4_weights(32, K, h_w1);
        make_fp4_weights(16, K, h_w2);
        make_fp4_weights(19, K, h_w3);

        uint8_t *d_w0, *d_w1, *d_w2, *d_w3;
        ARKUNA_HIP_CHECK(hipMalloc(&d_w0, h_w0.size()));
        ARKUNA_HIP_CHECK(hipMalloc(&d_w1, h_w1.size()));
        ARKUNA_HIP_CHECK(hipMalloc(&d_w2, h_w2.size()));
        ARKUNA_HIP_CHECK(hipMalloc(&d_w3, h_w3.size()));
        ARKUNA_HIP_CHECK(hipMemcpy(d_w0, h_w0.data(), h_w0.size(), hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(d_w1, h_w1.data(), h_w1.size(), hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(d_w2, h_w2.data(), h_w2.size(), hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(d_w3, h_w3.data(), h_w3.size(), hipMemcpyHostToDevice));

        for (int32_t B : {1, 4, 6, 8}) {
            std::vector<BlockQ8> h_x;
            make_q8(B, K, h_x);
            std::vector<float> ref0, ref1, ref2, ref3;
            ref_gemv_fp4_q8(h_w0.data(), h_x, M_single, K, B, ref0);
            ref_gemv_fp4_q8(h_w1.data(), h_x, 32, K, B, ref1);
            ref_gemv_fp4_q8(h_w2.data(), h_x, 16, K, B, ref2);
            ref_gemv_fp4_q8(h_w3.data(), h_x, 19, K, B, ref3);

            BlockQ8* d_x;
            float *d_y0, *d_y1, *d_y2, *d_y3;
            ARKUNA_HIP_CHECK(hipMalloc(&d_x, h_x.size() * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_y0, ref0.size() * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&d_y1, ref1.size() * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&d_y2, ref2.size() * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&d_y3, ref3.size() * 4));
            ARKUNA_HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(BlockQ8), hipMemcpyHostToDevice));

            // Single
            launch_gemv_rocmfp4_fast_q8_batch(d_w0, d_x, d_y0, M_single, K, B);
            ARKUNA_HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> got0(ref0.size());
            ARKUNA_HIP_CHECK(hipMemcpy(got0.data(), d_y0, got0.size() * 4, hipMemcpyDeviceToHost));
            float e_s = max_abs_diff(got0, ref0);

            // Pair
            launch_gemv_rocmfp4_fast_q8_pair_batch(d_w0, d_y0, M_single, d_w1, d_y1, 32, d_x, K, B);
            ARKUNA_HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> got1(ref1.size());
            ARKUNA_HIP_CHECK(hipMemcpy(got0.data(), d_y0, got0.size() * 4, hipMemcpyDeviceToHost));
            ARKUNA_HIP_CHECK(hipMemcpy(got1.data(), d_y1, got1.size() * 4, hipMemcpyDeviceToHost));
            float e_p = std::max(max_abs_diff(got0, ref0), max_abs_diff(got1, ref1));

            // Quad
            launch_gemv_rocmfp4_fast_q8_quad_batch(
                d_w0, d_y0, M_single, d_w1, d_y1, 32, d_w2, d_y2, 16, d_w3, d_y3, 19, d_x, K, B);
            ARKUNA_HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> got2(ref2.size()), got3(ref3.size());
            ARKUNA_HIP_CHECK(hipMemcpy(got0.data(), d_y0, got0.size() * 4, hipMemcpyDeviceToHost));
            ARKUNA_HIP_CHECK(hipMemcpy(got1.data(), d_y1, got1.size() * 4, hipMemcpyDeviceToHost));
            ARKUNA_HIP_CHECK(hipMemcpy(got2.data(), d_y2, got2.size() * 4, hipMemcpyDeviceToHost));
            ARKUNA_HIP_CHECK(hipMemcpy(got3.data(), d_y3, got3.size() * 4, hipMemcpyDeviceToHost));
            float e_q = std::max({max_abs_diff(got0, ref0), max_abs_diff(got1, ref1),
                                  max_abs_diff(got2, ref2), max_abs_diff(got3, ref3)});

            std::printf("  [5.B=%d] chunk32_soa (K=6656, M=67): single=%.3e pair=%.3e quad=%.3e\n", B, e_s, e_p, e_q);
            if (e_s > 5e-3f || e_p > 5e-3f || e_q > 5e-3f) return 1;

            ARKUNA_HIP_CHECK(hipFree(d_x));
            ARKUNA_HIP_CHECK(hipFree(d_y0)); ARKUNA_HIP_CHECK(hipFree(d_y1));
            ARKUNA_HIP_CHECK(hipFree(d_y2)); ARKUNA_HIP_CHECK(hipFree(d_y3));
        }

        ARKUNA_HIP_CHECK(hipFree(d_w0)); ARKUNA_HIP_CHECK(hipFree(d_w1));
        ARKUNA_HIP_CHECK(hipFree(d_w2)); ARKUNA_HIP_CHECK(hipFree(d_w3));
    }

    // 6. Test Phase 2 Tiled FP8 WMMA Prefill (One-Hot Lane Probe + SQNR >= 100 dB)
    {
        auto fp8_e4m3_to_f32 = [](uint8_t u) -> float {
            const float sgn = (u & 0x80u) ? -1.0f : 1.0f;
            const int exp = (u >> 3) & 0xFu;
            const int man = u & 0x7u;
            if (exp == 0) return sgn * std::ldexp(static_cast<float>(man), -9);
            if (exp == 15 && man == 7) return 0.0f;
            return sgn * std::ldexp(1.0f + static_cast<float>(man) * 0.125f, exp - 7);
        };
        static constexpr int8_t k_cb16[16] = {0, 1, 2, 3, 4, 6, 8, 10, 0, -1, -2, -3, -4, -6, -8, -10};
        auto ue4m3_f32 = [](uint8_t x) -> float {
            if (x > 0x7eu) return 0.0f;
            uint32_t exp = (x >> 3) & 0xFu;
            uint32_t man = x & 0x7u;
            if (exp == 0u) return static_cast<float>(man) * (1.0f / 1024.0f);
            uint32_t bits = ((exp + 119u) << 23) | (man << 20);
            float f;
            std::memcpy(&f, &bits, 4);
            return f;
        };

        // 6a. One-Hot Lane Probe: b=19, m=43, k=37 (tests half, sub, blk=1, nibble parity, and epilogue transpose!)
        {
            const int32_t B = 64, M = 64, K = 64, nb = K / 32;
            std::vector<uint8_t> h_w(static_cast<size_t>(M) * nb * sizeof(BlockRoCmFP4Fast), 0);
            std::vector<BlockQ8> h_x(static_cast<size_t>(B) * nb);
            std::memset(h_x.data(), 0, h_x.size() * sizeof(BlockQ8));

            const int b_hot = 19, m_hot = 43, k_hot = 37;
            const int ib_hot = k_hot / 32, ki = k_hot % 32;
            auto* wb = reinterpret_cast<BlockRoCmFP4Fast*>(h_w.data()) + (m_hot * nb + ib_hot);
            // Weight code = 3 (+3), scale = 0x40 (exp=8 -> 2.0)
            if (ki < 16) wb->qs[ki] = 0x03u;
            else wb->qs[ki - 16] = 0x30u;
            wb->e = 0x40u;
            // Activation FP8 = 0x3C (exp=7, man=4 -> 1.5), scale = 0.5
            reinterpret_cast<uint8_t*>(h_x[b_hot * nb + ib_hot].qs)[ki] = 0x3Cu;
            h_x[b_hot * nb + ib_hot].d = 0.5f;
            const float expected = 3.0f * ue4m3_f32(0x40u) * fp8_e4m3_to_f32(0x3Cu) * 0.5f;

            uint8_t* d_w; BlockQ8* d_x; float* d_y;
            ARKUNA_HIP_CHECK(hipMalloc(&d_w, h_w.size()));
            ARKUNA_HIP_CHECK(hipMalloc(&d_x, h_x.size() * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_y, static_cast<size_t>(B) * M * 4));
            ARKUNA_HIP_CHECK(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(BlockQ8), hipMemcpyHostToDevice));
            wmma::launch_gemm_rocmfp4_fp8_batch(d_w, d_x, d_y, M, K, B);
            ARKUNA_HIP_CHECK(hipDeviceSynchronize());

            std::vector<float> got(static_cast<size_t>(B) * M);
            ARKUNA_HIP_CHECK(hipMemcpy(got.data(), d_y, got.size() * 4, hipMemcpyDeviceToHost));
            int bad = 0;
            for (int b = 0; b < B; ++b) {
                for (int m = 0; m < M; ++m) {
                    const float want = (b == b_hot && m == m_hot) ? expected : 0.0f;
                    if (std::fabs(got[b * M + m] - want) > 1e-5f) {
                        if (bad < 5) std::printf("    ONE-HOT FAIL at (b=%d, m=%d): got=%.6f want=%.6f\n", b, m, got[b * M + m], want);
                        ++bad;
                    }
                }
            }
            std::printf("  [6a] fp8_wmma_tiled one-hot probe (b=%d,m=%d,k=%d): expected=%.4f bad=%d\n",
                        b_hot, m_hot, k_hot, expected, bad);
            if (bad != 0) return 1;
            ARKUNA_HIP_CHECK(hipFree(d_w)); ARKUNA_HIP_CHECK(hipFree(d_x)); ARKUNA_HIP_CHECK(hipFree(d_y));
        }

        // 6b. Exact FP4xFP8 SQNR test across tile shapes: 64x64, 64x128, 128x128, plus tail M=300
        struct Case { int32_t B, M, K; const char* tag; };
        const Case cases[] = {
            {64, 300, 256, "64x64/tailM"},
            {64, 2048, 256, "64x128"},
            {256, 2048, 256, "64x128@B256"},
            {256, 16384, 128, "128x128@B256"},
        };
        for (const auto& cs : cases) {
            const int32_t nb = cs.K / 32;
            std::vector<uint8_t> h_w(static_cast<size_t>(cs.M) * nb * sizeof(BlockRoCmFP4Fast));
            std::uniform_int_distribution<int> byte_dist(0, 255);
            std::uniform_int_distribution<int> sc_dist(0x28, 0x44);
            for (size_t i = 0; i < static_cast<size_t>(cs.M) * nb; ++i) {
                auto* b = reinterpret_cast<BlockRoCmFP4Fast*>(h_w.data()) + i;
                for (int j = 0; j < 16; ++j) b->qs[j] = static_cast<uint8_t>(byte_dist(rng));
                b->e = static_cast<uint8_t>(sc_dist(rng));
            }
            std::vector<BlockQ8> h_x(static_cast<size_t>(cs.B) * nb);
            std::uniform_int_distribution<int> fp8_dist(0, 120);
            for (auto& blk : h_x) {
                for (int j = 0; j < 32; ++j) {
                    const uint8_t sgn = (byte_dist(rng) & 1) ? 0x80u : 0x00u;
                    reinterpret_cast<uint8_t*>(blk.qs)[j] = sgn | static_cast<uint8_t>(fp8_dist(rng) & 0x77);
                }
                blk.d = 0.01f + std::fabs(nd(rng)) * 0.02f;
            }
            uint8_t* d_w; BlockQ8* d_x; float* d_y;
            ARKUNA_HIP_CHECK(hipMalloc(&d_w, h_w.size()));
            ARKUNA_HIP_CHECK(hipMalloc(&d_x, h_x.size() * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_y, static_cast<size_t>(cs.B) * cs.M * 4));
            ARKUNA_HIP_CHECK(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(BlockQ8), hipMemcpyHostToDevice));
            wmma::launch_gemm_rocmfp4_fp8_batch(d_w, d_x, d_y, cs.M, cs.K, cs.B);
            ARKUNA_HIP_CHECK(hipDeviceSynchronize());

            std::vector<float> got(static_cast<size_t>(cs.B) * cs.M);
            ARKUNA_HIP_CHECK(hipMemcpy(got.data(), d_y, got.size() * 4, hipMemcpyDeviceToHost));

            double sig_pow = 0.0, err_pow = 0.0;
            const auto* wb = reinterpret_cast<const BlockRoCmFP4Fast*>(h_w.data());
            // Check sampled/full grid (fast even for M=16384 by sampling 64 rows x 64 batch)
            const int b_step = std::max(1, cs.B / 32);
            const int m_step = std::max(1, cs.M / 64);
            for (int b = 0; b < cs.B; b += b_step) {
                for (int m = 0; m < cs.M; m += m_step) {
                    double acc = 0.0;
                    for (int ib = 0; ib < nb; ++ib) {
                        const auto& wblk = wb[static_cast<size_t>(m) * nb + ib];
                        const auto& xblk = h_x[static_cast<size_t>(b) * nb + ib];
                        double blk_sum = 0.0;
                        for (int j = 0; j < 16; ++j) {
                            const float xl = fp8_e4m3_to_f32(reinterpret_cast<const uint8_t*>(xblk.qs)[j]);
                            const float xh = fp8_e4m3_to_f32(reinterpret_cast<const uint8_t*>(xblk.qs)[j + 16]);
                            blk_sum += static_cast<double>(k_cb16[wblk.qs[j] & 0xFu]) * xl;
                            blk_sum += static_cast<double>(k_cb16[wblk.qs[j] >> 4]) * xh;
                        }
                        acc += blk_sum * (static_cast<double>(ue4m3_f32(wblk.e)) * xblk.d);
                    }
                    const double diff = static_cast<double>(got[static_cast<size_t>(b) * cs.M + m]) - acc;
                    sig_pow += acc * acc;
                    err_pow += diff * diff;
                }
            }
            const double sqnr = (err_pow > 0.0) ? (10.0 * std::log10(sig_pow / err_pow)) : 160.0;
            std::printf("  [6b] fp8_wmma_tiled %-14s (B=%d,M=%d,K=%d): SQNR=%.2f dB\n", cs.tag, cs.B, cs.M, cs.K, sqnr);
            if (sqnr < 100.0) return 1;
            ARKUNA_HIP_CHECK(hipFree(d_w)); ARKUNA_HIP_CHECK(hipFree(d_x)); ARKUNA_HIP_CHECK(hipFree(d_y));
        }
    }

    // 7. Test Phase 3 WPERM preshuffle + DP4A (B=1..4) + TM=1 INT8 WMMA (B=5..16) + Zero-B-LDS FP8 WMMA (B=32,64,256)
    {
        static constexpr int8_t k_cb16[16] = {0, 1, 2, 3, 4, 6, 8, 10, 0, -1, -2, -3, -4, -6, -8, -10};
        auto ue4m3_f32 = [](uint8_t x) -> float {
            if (x > 0x7eu) return 0.0f;
            uint32_t exp = (x >> 3) & 0xFu;
            uint32_t man = x & 0x7u;
            if (exp == 0u) return static_cast<float>(man) * (1.0f / 1024.0f);
            uint32_t bits = ((exp + 119u) << 23) | (man << 20);
            float f; std::memcpy(&f, &bits, 4); return f;
        };
        auto fp8_e4m3_to_f32 = [](uint8_t b) -> float {
            uint32_t s = (b >> 7) & 1u, e = (b >> 3) & 0xFu, m = b & 7u;
            if (e == 15u && m == 7u) return 0.0f;
            float v = (e == 0u) ? (static_cast<float>(m) * (1.0f / 512.0f)) : std::ldexp(1.0f + m * 0.125f, static_cast<int>(e) - 7);
            return s ? -v : v;
        };
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> sc_dist(0x28, 0x44);
        std::uniform_int_distribution<int> i8_dist(-127, 127);
        std::uniform_int_distribution<int> fp8_dist(0, 120);

        auto make_fp4 = [&](int32_t M, int32_t K, std::vector<uint8_t>& out) {
            const int32_t nb = K / 32;
            out.resize(static_cast<size_t>(M) * nb * sizeof(BlockRoCmFP4Fast));
            for (size_t i = 0; i < static_cast<size_t>(M) * nb; ++i) {
                auto* b = reinterpret_cast<BlockRoCmFP4Fast*>(out.data()) + i;
                for (int j = 0; j < 16; ++j) b->qs[j] = static_cast<uint8_t>(byte_dist(rng));
                b->e = static_cast<uint8_t>(sc_dist(rng));
            }
        };
        auto ref_q8 = [&](const std::vector<uint8_t>& w, const std::vector<BlockQ8>& x, int32_t M, int32_t K, int32_t B) {
            const int32_t nb = K / 32;
            std::vector<float> ref(static_cast<size_t>(B) * M, 0.0f);
            const auto* wb = reinterpret_cast<const BlockRoCmFP4Fast*>(w.data());
            for (int b = 0; b < B; ++b) {
                for (int m = 0; m < M; ++m) {
                    double acc = 0.0;
                    for (int ib = 0; ib < nb; ++ib) {
                        const auto& wblk = wb[static_cast<size_t>(m) * nb + ib];
                        const auto& xblk = x[static_cast<size_t>(b) * nb + ib];
                        int32_t si = 0;
                        for (int j = 0; j < 16; ++j) {
                            si += static_cast<int32_t>(k_cb16[wblk.qs[j] & 0xFu]) * static_cast<int32_t>(xblk.qs[j]);
                            si += static_cast<int32_t>(k_cb16[wblk.qs[j] >> 4]) * static_cast<int32_t>(xblk.qs[j + 16]);
                        }
                        acc += static_cast<double>(ue4m3_f32(wblk.e) * xblk.d) * static_cast<double>(si);
                    }
                    ref[static_cast<size_t>(b) * M + m] = static_cast<float>(acc);
                }
            }
            return ref;
        };

        // [7a] WPERM Q8 single, pair, quad across B = 1, 4, 5, 6, 8, 16 (K=6656)
        {
            const int32_t K = 6656, nb = K / 32;
            const int32_t M0 = 128, M1 = 64, M2 = 48, M3 = 80;
            std::vector<uint8_t> w0, w1, w2, w3;
            make_fp4(M0, K, w0); make_fp4(M1, K, w1); make_fp4(M2, K, w2); make_fp4(M3, K, w3);
            uint8_t *dw0_v1, *dw1_v1, *dw2_v1, *dw3_v1;
            uint8_t *dw0, *dw1, *dw2, *dw3;
            ARKUNA_HIP_CHECK(hipMalloc(&dw0_v1, w0.size())); ARKUNA_HIP_CHECK(hipMalloc(&dw0, w0.size()));
            ARKUNA_HIP_CHECK(hipMalloc(&dw1_v1, w1.size())); ARKUNA_HIP_CHECK(hipMalloc(&dw1, w1.size()));
            ARKUNA_HIP_CHECK(hipMalloc(&dw2_v1, w2.size())); ARKUNA_HIP_CHECK(hipMalloc(&dw2, w2.size()));
            ARKUNA_HIP_CHECK(hipMalloc(&dw3_v1, w3.size())); ARKUNA_HIP_CHECK(hipMalloc(&dw3, w3.size()));
            ARKUNA_HIP_CHECK(hipMemcpy(dw0_v1, w0.data(), w0.size(), hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dw1_v1, w1.data(), w1.size(), hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dw2_v1, w2.data(), w2.size(), hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dw3_v1, w3.data(), w3.size(), hipMemcpyHostToDevice));
            launch_rocmfp4_preshuffle_wperm(dw0_v1, dw0, M0, K);
            launch_rocmfp4_preshuffle_wperm(dw1_v1, dw1, M1, K);
            launch_rocmfp4_preshuffle_wperm(dw2_v1, dw2, M2, K);
            launch_rocmfp4_preshuffle_wperm(dw3_v1, dw3, M3, K);

            for (int32_t B : {1, 4, 5, 6, 8, 16}) {
                std::vector<BlockQ8> hx(static_cast<size_t>(B) * nb);
                for (auto& blk : hx) {
                    for (int j = 0; j < 32; ++j) blk.qs[j] = static_cast<int8_t>(i8_dist(rng));
                    blk.d = 0.002f + std::fabs(nd(rng)) * 0.01f;
                }
                BlockQ8* dx; float *dy0, *dy1, *dy2, *dy3;
                ARKUNA_HIP_CHECK(hipMalloc(&dx, hx.size() * sizeof(BlockQ8)));
                ARKUNA_HIP_CHECK(hipMalloc(&dy0, static_cast<size_t>(B) * M0 * 4));
                ARKUNA_HIP_CHECK(hipMalloc(&dy1, static_cast<size_t>(B) * M1 * 4));
                ARKUNA_HIP_CHECK(hipMalloc(&dy2, static_cast<size_t>(B) * M2 * 4));
                ARKUNA_HIP_CHECK(hipMalloc(&dy3, static_cast<size_t>(B) * M3 * 4));
                ARKUNA_HIP_CHECK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(BlockQ8), hipMemcpyHostToDevice));

                auto r0 = ref_q8(w0, hx, M0, K, B);
                auto r1 = ref_q8(w1, hx, M1, K, B);
                auto r2 = ref_q8(w2, hx, M2, K, B);
                auto r3 = ref_q8(w3, hx, M3, K, B);

                std::vector<float> got0(r0.size()), got1(r1.size()), got2(r2.size()), got3(r3.size());
                launch_gemv_rocmfp4_wperm_q8_batch(dw0, dx, dy0, M0, K, B);
                ARKUNA_HIP_CHECK(hipDeviceSynchronize());
                ARKUNA_HIP_CHECK(hipMemcpy(got0.data(), dy0, got0.size() * 4, hipMemcpyDeviceToHost));
                float e_single = max_abs_diff(got0, r0);

                launch_gemv_rocmfp4_wperm_q8_pair_batch(dw0, dy0, M0, dw1, dy1, M1, dx, K, B);
                ARKUNA_HIP_CHECK(hipDeviceSynchronize());
                ARKUNA_HIP_CHECK(hipMemcpy(got0.data(), dy0, got0.size() * 4, hipMemcpyDeviceToHost));
                ARKUNA_HIP_CHECK(hipMemcpy(got1.data(), dy1, got1.size() * 4, hipMemcpyDeviceToHost));
                float e_pair = std::max(max_abs_diff(got0, r0), max_abs_diff(got1, r1));

                launch_gemv_rocmfp4_wperm_q8_quad_batch(dw0, dy0, M0, dw1, dy1, M1, dw2, dy2, M2, dw3, dy3, M3, dx, K, B);
                ARKUNA_HIP_CHECK(hipDeviceSynchronize());
                ARKUNA_HIP_CHECK(hipMemcpy(got0.data(), dy0, got0.size() * 4, hipMemcpyDeviceToHost));
                ARKUNA_HIP_CHECK(hipMemcpy(got1.data(), dy1, got1.size() * 4, hipMemcpyDeviceToHost));
                ARKUNA_HIP_CHECK(hipMemcpy(got2.data(), dy2, got2.size() * 4, hipMemcpyDeviceToHost));
                ARKUNA_HIP_CHECK(hipMemcpy(got3.data(), dy3, got3.size() * 4, hipMemcpyDeviceToHost));
                float e_quad = std::max({max_abs_diff(got0, r0), max_abs_diff(got1, r1), max_abs_diff(got2, r2), max_abs_diff(got3, r3)});

                std::printf("  [7a.B=%2d] wperm_q8 (K=6656): single=%.3e pair=%.3e quad=%.3e\n", B, e_single, e_pair, e_quad);
                if (e_single > 1e-3f || e_pair > 1e-3f || e_quad > 1e-3f) return 1;
                ARKUNA_HIP_CHECK(hipFree(dx)); ARKUNA_HIP_CHECK(hipFree(dy0)); ARKUNA_HIP_CHECK(hipFree(dy1));
                ARKUNA_HIP_CHECK(hipFree(dy2)); ARKUNA_HIP_CHECK(hipFree(dy3));
            }
            ARKUNA_HIP_CHECK(hipFree(dw0_v1)); ARKUNA_HIP_CHECK(hipFree(dw1_v1));
            ARKUNA_HIP_CHECK(hipFree(dw2_v1)); ARKUNA_HIP_CHECK(hipFree(dw3_v1));
            ARKUNA_HIP_CHECK(hipFree(dw0)); ARKUNA_HIP_CHECK(hipFree(dw1));
            ARKUNA_HIP_CHECK(hipFree(dw2)); ARKUNA_HIP_CHECK(hipFree(dw3));

            // Also cover DKS=1 (M=16384, K=128) and DKS=2 (pair M=12800+12800, K=1024) at B=1, 6
            for (const auto& cfg_t : std::vector<std::tuple<int32_t, int32_t, int32_t, const char*>>{
                     {16384, 0, 128, "DKS1-single"},
                     {12800, 12800, 1024, "DKS2-pair"}}) {
                const auto [Ma, Mb, Kt, tag] = cfg_t;
                const int32_t nbt = Kt / 32;
                std::vector<uint8_t> wa, wb;
                make_fp4(Ma, Kt, wa);
                if (Mb > 0) make_fp4(Mb, Kt, wb);
                uint8_t *dwa_v1, *dwa, *dwb_v1 = nullptr, *dwb = nullptr;
                ARKUNA_HIP_CHECK(hipMalloc(&dwa_v1, wa.size())); ARKUNA_HIP_CHECK(hipMalloc(&dwa, wa.size()));
                ARKUNA_HIP_CHECK(hipMemcpy(dwa_v1, wa.data(), wa.size(), hipMemcpyHostToDevice));
                launch_rocmfp4_preshuffle_wperm(dwa_v1, dwa, Ma, Kt);
                if (Mb > 0) {
                    ARKUNA_HIP_CHECK(hipMalloc(&dwb_v1, wb.size())); ARKUNA_HIP_CHECK(hipMalloc(&dwb, wb.size()));
                    ARKUNA_HIP_CHECK(hipMemcpy(dwb_v1, wb.data(), wb.size(), hipMemcpyHostToDevice));
                    launch_rocmfp4_preshuffle_wperm(dwb_v1, dwb, Mb, Kt);
                }
                for (int32_t Bt : {1, 6}) {
                    std::vector<BlockQ8> hx(static_cast<size_t>(Bt) * nbt);
                    for (auto& blk : hx) {
                        for (int j = 0; j < 32; ++j) blk.qs[j] = static_cast<int8_t>(i8_dist(rng));
                        blk.d = 0.002f + std::fabs(nd(rng)) * 0.01f;
                    }
                    BlockQ8* dx; float *dya, *dyb = nullptr;
                    ARKUNA_HIP_CHECK(hipMalloc(&dx, hx.size() * sizeof(BlockQ8)));
                    ARKUNA_HIP_CHECK(hipMalloc(&dya, static_cast<size_t>(Bt) * Ma * 4));
                    if (Mb > 0) ARKUNA_HIP_CHECK(hipMalloc(&dyb, static_cast<size_t>(Bt) * Mb * 4));
                    ARKUNA_HIP_CHECK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(BlockQ8), hipMemcpyHostToDevice));
                    if (Mb == 0) {
                        launch_gemv_rocmfp4_wperm_q8_batch(dwa, dx, dya, Ma, Kt, Bt);
                    } else {
                        launch_gemv_rocmfp4_wperm_q8_pair_batch(dwa, dya, Ma, dwb, dyb, Mb, dx, Kt, Bt);
                    }
                    ARKUNA_HIP_CHECK(hipDeviceSynchronize());
                    std::vector<float> ga(static_cast<size_t>(Bt) * Ma);
                    ARKUNA_HIP_CHECK(hipMemcpy(ga.data(), dya, ga.size() * 4, hipMemcpyDeviceToHost));
                    auto ra = ref_q8(wa, hx, Ma, Kt, Bt);
                    float err = max_abs_diff(ga, ra);
                    if (Mb > 0) {
                        std::vector<float> gb(static_cast<size_t>(Bt) * Mb);
                        ARKUNA_HIP_CHECK(hipMemcpy(gb.data(), dyb, gb.size() * 4, hipMemcpyDeviceToHost));
                        err = std::max(err, max_abs_diff(gb, ref_q8(wb, hx, Mb, Kt, Bt)));
                    }
                    std::printf("  [7a.%s B=%d] wperm_q8: max_err=%.3e\n", tag, Bt, err);
                    if (err > 1e-3f) return 1;
                    ARKUNA_HIP_CHECK(hipFree(dx)); ARKUNA_HIP_CHECK(hipFree(dya));
                    if (dyb) ARKUNA_HIP_CHECK(hipFree(dyb));
                }
                ARKUNA_HIP_CHECK(hipFree(dwa_v1)); ARKUNA_HIP_CHECK(hipFree(dwa));
                if (dwb_v1) ARKUNA_HIP_CHECK(hipFree(dwb_v1));
                if (dwb) ARKUNA_HIP_CHECK(hipFree(dwb));
            }
        }

        // [7b] WPERM FP8 tiled WMMA (zero B-side LDS) across B = 32, 64, 256
        struct Case { int32_t B, M, K; const char* tag; };
        const Case cases[] = {
            {32,  256,   256, "32x64@B32"},
            {32,  16384, 256, "32x128@B32"},
            {64,  256,   256, "64x64@B64"},
            {64,  4096,  256, "64x128@B64"},
            {256, 4096,  256, "64x128@B256"},
            {256, 16384, 128, "128x128@B256"},
            {32,  256,  6656, "32x64@K6656"},
            {256, 4096, 6656, "64x128@K6656"},
        };
        for (const auto& cs : cases) {
            const int32_t nb = cs.K / 32;
            std::vector<uint8_t> h_w;
            make_fp4(cs.M, cs.K, h_w);
            std::vector<BlockQ8> h_x(static_cast<size_t>(cs.B) * nb);
            for (auto& blk : h_x) {
                for (int j = 0; j < 32; ++j) {
                    const uint8_t sgn = (byte_dist(rng) & 1) ? 0x80u : 0x00u;
                    reinterpret_cast<uint8_t*>(blk.qs)[j] = sgn | static_cast<uint8_t>(fp8_dist(rng) & 0x77);
                }
                blk.d = 0.01f + std::fabs(nd(rng)) * 0.02f;
            }
            uint8_t *d_wv1, *d_wp; BlockQ8* d_x; float* d_y;
            ARKUNA_HIP_CHECK(hipMalloc(&d_wv1, h_w.size()));
            ARKUNA_HIP_CHECK(hipMalloc(&d_wp, h_w.size()));
            ARKUNA_HIP_CHECK(hipMalloc(&d_x, h_x.size() * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_y, static_cast<size_t>(cs.B) * cs.M * 4));
            ARKUNA_HIP_CHECK(hipMemcpy(d_wv1, h_w.data(), h_w.size(), hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(BlockQ8), hipMemcpyHostToDevice));
            launch_rocmfp4_preshuffle_wperm(d_wv1, d_wp, cs.M, cs.K);
            wmma::launch_gemm_rocmfp4_wperm_fp8_batch(d_wp, d_x, d_y, cs.M, cs.K, cs.B);
            ARKUNA_HIP_CHECK(hipDeviceSynchronize());

            std::vector<float> got(static_cast<size_t>(cs.B) * cs.M);
            ARKUNA_HIP_CHECK(hipMemcpy(got.data(), d_y, got.size() * 4, hipMemcpyDeviceToHost));

            double sig_pow = 0.0, err_pow = 0.0;
            const auto* wb = reinterpret_cast<const BlockRoCmFP4Fast*>(h_w.data());
            const int b_step = std::max(1, cs.B / 32);
            const int m_step = std::max(1, cs.M / 64);
            for (int b = 0; b < cs.B; b += b_step) {
                for (int m = 0; m < cs.M; m += m_step) {
                    double acc = 0.0;
                    for (int ib = 0; ib < nb; ++ib) {
                        const auto& wblk = wb[static_cast<size_t>(m) * nb + ib];
                        const auto& xblk = h_x[static_cast<size_t>(b) * nb + ib];
                        double blk_sum = 0.0;
                        for (int j = 0; j < 16; ++j) {
                            const float xl = fp8_e4m3_to_f32(reinterpret_cast<const uint8_t*>(xblk.qs)[j]);
                            const float xh = fp8_e4m3_to_f32(reinterpret_cast<const uint8_t*>(xblk.qs)[j + 16]);
                            blk_sum += static_cast<double>(k_cb16[wblk.qs[j] & 0xFu]) * xl;
                            blk_sum += static_cast<double>(k_cb16[wblk.qs[j] >> 4]) * xh;
                        }
                        acc += blk_sum * (static_cast<double>(ue4m3_f32(wblk.e)) * xblk.d);
                    }
                    const double diff = static_cast<double>(got[static_cast<size_t>(b) * cs.M + m]) - acc;
                    sig_pow += acc * acc;
                    err_pow += diff * diff;
                }
            }
            const double sqnr = (err_pow > 0.0) ? (10.0 * std::log10(sig_pow / err_pow)) : 160.0;
            // Also verify direct parity against Phase 2 v1 kernel for B >= 64
            float v1_diff = 0.0f;
            if (cs.B >= 64) {
                float* d_y_v1;
                ARKUNA_HIP_CHECK(hipMalloc(&d_y_v1, static_cast<size_t>(cs.B) * cs.M * 4));
                wmma::launch_gemm_rocmfp4_fp8_batch(d_wv1, d_x, d_y_v1, cs.M, cs.K, cs.B);
                ARKUNA_HIP_CHECK(hipDeviceSynchronize());
                std::vector<float> ref_v1(got.size());
                ARKUNA_HIP_CHECK(hipMemcpy(ref_v1.data(), d_y_v1, ref_v1.size() * 4, hipMemcpyDeviceToHost));
                v1_diff = max_abs_diff(got, ref_v1);
                ARKUNA_HIP_CHECK(hipFree(d_y_v1));
            }
            std::printf("  [7b] wperm_fp8_wmma %-14s (B=%d,M=%d,K=%d): SQNR=%.2f dB  vs_v1_diff=%.3e\n",
                        cs.tag, cs.B, cs.M, cs.K, sqnr, v1_diff);
            const double min_sqnr = (cs.K > 512) ? 125.0 : 140.0;
            if (sqnr < min_sqnr || v1_diff > 1e-6f) return 1;
            ARKUNA_HIP_CHECK(hipFree(d_wv1)); ARKUNA_HIP_CHECK(hipFree(d_wp));
            ARKUNA_HIP_CHECK(hipFree(d_x)); ARKUNA_HIP_CHECK(hipFree(d_y));
        }

        // [7c] Multi-matrix fused WPERM FP8 WMMA prefill (pair & quad) exactness across B=32,128,256
        {
            const int32_t K = 256, nb = K / 32;
            const int32_t qm[4] = {2048, 128, 128, 2048};
            const int32_t pm[2] = {9984, 9984};
            std::vector<uint8_t> hq_w[4], hp_w[2];
            uint8_t *dq_v1[4], *dq_wp[4], *dp_v1[2], *dp_wp[2];
            std::uniform_int_distribution<int> byte_d(0, 255), sc_d(0x28, 0x3C);
            for (int m = 0; m < 4; ++m) {
                hq_w[m].resize(size_t(qm[m]) * nb * 17);
                for (size_t i = 0; i < size_t(qm[m]) * nb; ++i) {
                    auto* b = reinterpret_cast<BlockRoCmFP4Fast*>(hq_w[m].data()) + i;
                    for (int j = 0; j < 16; ++j) b->qs[j] = uint8_t(byte_d(rng));
                    b->e = uint8_t(sc_d(rng));
                }
                ARKUNA_HIP_CHECK(hipMalloc(&dq_v1[m], hq_w[m].size()));
                ARKUNA_HIP_CHECK(hipMalloc(&dq_wp[m], hq_w[m].size()));
                ARKUNA_HIP_CHECK(hipMemcpy(dq_v1[m], hq_w[m].data(), hq_w[m].size(), hipMemcpyHostToDevice));
                launch_rocmfp4_preshuffle_wperm(dq_v1[m], dq_wp[m], qm[m], K);
            }
            for (int m = 0; m < 2; ++m) {
                hp_w[m].resize(size_t(pm[m]) * nb * 17);
                for (size_t i = 0; i < size_t(pm[m]) * nb; ++i) {
                    auto* b = reinterpret_cast<BlockRoCmFP4Fast*>(hp_w[m].data()) + i;
                    for (int j = 0; j < 16; ++j) b->qs[j] = uint8_t(byte_d(rng));
                    b->e = uint8_t(sc_d(rng));
                }
                ARKUNA_HIP_CHECK(hipMalloc(&dp_v1[m], hp_w[m].size()));
                ARKUNA_HIP_CHECK(hipMalloc(&dp_wp[m], hp_w[m].size()));
                ARKUNA_HIP_CHECK(hipMemcpy(dp_v1[m], hp_w[m].data(), hp_w[m].size(), hipMemcpyHostToDevice));
                launch_rocmfp4_preshuffle_wperm(dp_v1[m], dp_wp[m], pm[m], K);
            }
            for (int32_t B : {32, 128, 256}) {
                std::vector<BlockQ8> hx(size_t(B) * nb);
                for (auto& xb : hx) {
                    xb.d = 0.01f + std::fabs(nd(rng)) * 0.01f;
                    for (int j = 0; j < 32; ++j) xb.qs[j] = static_cast<int8_t>(byte_d(rng) & 0x77);
                }
                BlockQ8* dx;
                ARKUNA_HIP_CHECK(hipMalloc(&dx, hx.size() * sizeof(BlockQ8)));
                ARKUNA_HIP_CHECK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(BlockQ8), hipMemcpyHostToDevice));

                float *yq_s[4], *yq_m[4], *yp_s[2], *yp_m[2];
                for (int m = 0; m < 4; ++m) {
                    ARKUNA_HIP_CHECK(hipMalloc(&yq_s[m], size_t(B) * qm[m] * 4));
                    ARKUNA_HIP_CHECK(hipMalloc(&yq_m[m], size_t(B) * qm[m] * 4));
                    wmma::launch_gemm_rocmfp4_wperm_fp8_batch(dq_wp[m], dx, yq_s[m], qm[m], K, B);
                }
                wmma::launch_gemm_rocmfp4_wperm_fp8_quad_batch(
                    dq_wp[0], yq_m[0], qm[0], dq_wp[1], yq_m[1], qm[1],
                    dq_wp[2], yq_m[2], qm[2], dq_wp[3], yq_m[3], qm[3], dx, K, B);
                for (int m = 0; m < 2; ++m) {
                    ARKUNA_HIP_CHECK(hipMalloc(&yp_s[m], size_t(B) * pm[m] * 4));
                    ARKUNA_HIP_CHECK(hipMalloc(&yp_m[m], size_t(B) * pm[m] * 4));
                    wmma::launch_gemm_rocmfp4_wperm_fp8_batch(dp_wp[m], dx, yp_s[m], pm[m], K, B);
                }
                wmma::launch_gemm_rocmfp4_wperm_fp8_pair_batch(
                    dp_wp[0], yp_m[0], pm[0], dp_wp[1], yp_m[1], pm[1], dx, K, B);
                ARKUNA_HIP_CHECK(hipDeviceSynchronize());

                float q_diff = 0.0f, p_diff = 0.0f;
                for (int m = 0; m < 4; ++m) {
                    std::vector<float> a(size_t(B) * qm[m]), b(a.size());
                    ARKUNA_HIP_CHECK(hipMemcpy(a.data(), yq_s[m], a.size() * 4, hipMemcpyDeviceToHost));
                    ARKUNA_HIP_CHECK(hipMemcpy(b.data(), yq_m[m], b.size() * 4, hipMemcpyDeviceToHost));
                    q_diff = std::max(q_diff, max_abs_diff(a, b));
                    ARKUNA_HIP_CHECK(hipFree(yq_s[m])); ARKUNA_HIP_CHECK(hipFree(yq_m[m]));
                }
                for (int m = 0; m < 2; ++m) {
                    std::vector<float> a(size_t(B) * pm[m]), b(a.size());
                    ARKUNA_HIP_CHECK(hipMemcpy(a.data(), yp_s[m], a.size() * 4, hipMemcpyDeviceToHost));
                    ARKUNA_HIP_CHECK(hipMemcpy(b.data(), yp_m[m], b.size() * 4, hipMemcpyDeviceToHost));
                    p_diff = std::max(p_diff, max_abs_diff(a, b));
                    ARKUNA_HIP_CHECK(hipFree(yp_s[m])); ARKUNA_HIP_CHECK(hipFree(yp_m[m]));
                }
                std::printf("  [7c.B=%3d] wperm_fp8_multi: quad_vs_single=%.3e pair_vs_single=%.3e\n", B, q_diff, p_diff);
                if (q_diff > 1e-6f || p_diff > 1e-6f) return 1;
                ARKUNA_HIP_CHECK(hipFree(dx));
            }
            for (int m = 0; m < 4; ++m) { ARKUNA_HIP_CHECK(hipFree(dq_v1[m])); ARKUNA_HIP_CHECK(hipFree(dq_wp[m])); }
            for (int m = 0; m < 2; ++m) { ARKUNA_HIP_CHECK(hipFree(dp_v1[m])); ARKUNA_HIP_CHECK(hipFree(dp_wp[m])); }
        }
    }

    // 8. Test Phase 4 DFlash-2 Fusions & 2-Bit Symmetric Group-128 WPERM LM-Head Screening
    {
        // [8a] launch_rmsnorm_bf16_and_q8_batch (H=6656, B=6)
        const int32_t H = 6656, B = 6;
        std::vector<float> hx(static_cast<size_t>(B) * H);
        std::vector<uint16_t> hw(H);
        for (auto& v : hx) v = nd(rng);
        for (auto& v : hw) v = f32_to_bf16(0.5f + std::fabs(nd(rng)) * 0.5f);

        float *dx, *d_ref_norm, *d_fus_norm;
        uint16_t* dw;
        BlockQ8 *d_ref_q8, *d_fus_q8;
        ARKUNA_HIP_CHECK(hipMalloc(&dx, hx.size() * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&dw, hw.size() * 2));
        ARKUNA_HIP_CHECK(hipMalloc(&d_ref_norm, hx.size() * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&d_fus_norm, hx.size() * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&d_ref_q8, static_cast<size_t>(B) * (H / 32) * sizeof(BlockQ8)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_fus_q8, static_cast<size_t>(B) * (H / 32) * sizeof(BlockQ8)));
        ARKUNA_HIP_CHECK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));

        launch_rmsnorm_bf16_batch(dx, dw, d_ref_norm, H, B, 1e-5f);
        launch_quantize_q8(d_ref_norm, d_ref_q8, B * H);
        launch_rmsnorm_bf16_and_q8_batch(dx, dw, d_fus_norm, d_fus_q8, H, B, 1e-5f);
        ARKUNA_HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> ref_n(hx.size()), fus_n(hx.size());
        std::vector<BlockQ8> ref_q(static_cast<size_t>(B) * (H / 32)), fus_q(ref_q.size());
        ARKUNA_HIP_CHECK(hipMemcpy(ref_n.data(), d_ref_norm, hx.size() * 4, hipMemcpyDeviceToHost));
        ARKUNA_HIP_CHECK(hipMemcpy(fus_n.data(), d_fus_norm, hx.size() * 4, hipMemcpyDeviceToHost));
        ARKUNA_HIP_CHECK(hipMemcpy(ref_q.data(), d_ref_q8, ref_q.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));
        ARKUNA_HIP_CHECK(hipMemcpy(fus_q.data(), d_fus_q8, fus_q.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));
        const float n_err = max_abs_diff(fus_n, ref_n);
        const float q_err = max_abs_diff(dequant_q8(fus_q), dequant_q8(ref_q));
        std::printf("  [8a] rmsnorm_bf16_and_q8 (H=6656,B=6): norm_err=%.3e q8_err=%.3e\n", n_err, q_err);
        if (n_err > 1e-5f || q_err > 1e-4f) return 1;

        // [8b] Fused dflash2_grouped_conv_f32 (side=0 Q8, side=1 residual add)
        const int32_t gs = 16, delta_dim = 4 * (H / gs);
        std::vector<float> h_delta(static_cast<size_t>(B) * delta_dim);
        std::vector<uint16_t> h_base(4 * H);
        std::vector<float> h_res(hx.size());
        for (auto& v : h_delta) v = nd(rng) * 0.2f;
        for (auto& v : h_base) v = f32_to_bf16(nd(rng) * 0.5f);
        for (auto& v : h_res) v = nd(rng);
        float *d_delta, *d_conv_ref, *d_res_ref, *d_res_fus;
        uint16_t* d_base;
        ARKUNA_HIP_CHECK(hipMalloc(&d_delta, h_delta.size() * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&d_base, h_base.size() * 2));
        ARKUNA_HIP_CHECK(hipMalloc(&d_conv_ref, hx.size() * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&d_res_ref, hx.size() * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&d_res_fus, hx.size() * 4));
        ARKUNA_HIP_CHECK(hipMemcpy(d_delta, h_delta.data(), h_delta.size() * 4, hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(d_base, h_base.data(), h_base.size() * 2, hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(d_res_ref, h_res.data(), hx.size() * 4, hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(d_res_fus, h_res.data(), hx.size() * 4, hipMemcpyHostToDevice));

        launch_dflash2_grouped_conv_f32(dx, d_delta, d_base, d_conv_ref, B, H, gs, 0);
        launch_quantize_q8(d_conv_ref, d_ref_q8, B * H);
        launch_dflash2_grouped_conv_f32(dx, d_delta, d_base, nullptr, B, H, gs, 0, nullptr, d_fus_q8, nullptr);
        launch_dflash2_grouped_conv_f32(dx, d_delta, d_base, d_conv_ref, B, H, gs, 1);
        launch_add_f32(d_res_ref, d_conv_ref, d_res_ref, B * H);
        launch_dflash2_grouped_conv_f32(dx, d_delta, d_base, nullptr, B, H, gs, 1, nullptr, nullptr, d_res_fus);
        ARKUNA_HIP_CHECK(hipDeviceSynchronize());

        ARKUNA_HIP_CHECK(hipMemcpy(ref_q.data(), d_ref_q8, ref_q.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));
        ARKUNA_HIP_CHECK(hipMemcpy(fus_q.data(), d_fus_q8, fus_q.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));
        ARKUNA_HIP_CHECK(hipMemcpy(ref_n.data(), d_res_ref, hx.size() * 4, hipMemcpyDeviceToHost));
        ARKUNA_HIP_CHECK(hipMemcpy(fus_n.data(), d_res_fus, hx.size() * 4, hipMemcpyDeviceToHost));
        const float c_q_err = max_abs_diff(dequant_q8(fus_q), dequant_q8(ref_q));
        const float c_r_err = max_abs_diff(fus_n, ref_n);
        std::printf("  [8b] grouped_conv fused (H=6656,B=6): side0_q8_err=%.3e side1_res_err=%.3e\n", c_q_err, c_r_err);
        if (c_q_err > 1e-5f || c_r_err > 1e-6f) return 1;

        ARKUNA_HIP_CHECK(hipFree(dx)); ARKUNA_HIP_CHECK(hipFree(dw));
        ARKUNA_HIP_CHECK(hipFree(d_ref_norm)); ARKUNA_HIP_CHECK(hipFree(d_fus_norm));
        ARKUNA_HIP_CHECK(hipFree(d_ref_q8)); ARKUNA_HIP_CHECK(hipFree(d_fus_q8));
        ARKUNA_HIP_CHECK(hipFree(d_delta)); ARKUNA_HIP_CHECK(hipFree(d_base));
        ARKUNA_HIP_CHECK(hipFree(d_conv_ref)); ARKUNA_HIP_CHECK(hipFree(d_res_ref)); ARKUNA_HIP_CHECK(hipFree(d_res_fus));

        // [8c] 2-bit group-128 WPERM quantize + screen (DP4A B=1 & WMMA B=5) + Top-128 exact BF16 rerank -> Top-16
        const int32_t V = 512, K = 6656, D = 5;
        std::vector<uint16_t> h_lm(static_cast<size_t>(V) * K);
        for (auto& v : h_lm) v = f32_to_bf16(nd(rng) * 0.05f);
        std::vector<float> h_hn(static_cast<size_t>(D) * K);
        for (auto& v : h_hn) v = nd(rng);
        // Inject strong positive signal on 3 known rows per batch item so Top-1 is deterministic
        std::vector<int32_t> planted(D);
        for (int b = 0; b < D; ++b) {
            const int32_t target_id = 37 + b * 97;
            planted[b] = target_id;
            for (int k = 0; k < K; ++k) {
                h_lm[static_cast<size_t>(target_id) * K + k] = f32_to_bf16(h_hn[static_cast<size_t>(b) * K + k] * 0.08f);
            }
        }
        uint16_t* d_lm; float *d_hn, *d_scores, *d_t256v, *d_t128e, *d_t16v;
        uint8_t* d_w2; BlockQ8* d_hq8; int32_t *d_t256i, *d_t128i, *d_t16i;
        ARKUNA_HIP_CHECK(hipMalloc(&d_lm, h_lm.size() * 2));
        ARKUNA_HIP_CHECK(hipMalloc(&d_w2, static_cast<size_t>(V >> 4) * (K >> 7) * 544));
        ARKUNA_HIP_CHECK(hipMalloc(&d_hn, h_hn.size() * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&d_hq8, static_cast<size_t>(D) * (K / 32) * sizeof(BlockQ8)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_scores, static_cast<size_t>(D) * V * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&d_t256i, static_cast<size_t>(D) * 256 * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&d_t256v, static_cast<size_t>(D) * 256 * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&d_t128i, static_cast<size_t>(D) * 128 * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&d_t128e, static_cast<size_t>(D) * 128 * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&d_t16i, static_cast<size_t>(D) * 16 * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&d_t16v, static_cast<size_t>(D) * 16 * 4));
        ARKUNA_HIP_CHECK(hipMemcpy(d_lm, h_lm.data(), h_lm.size() * 2, hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(d_hn, h_hn.data(), h_hn.size() * 4, hipMemcpyHostToDevice));

        launch_quantize_bf16_to_w2_g128_wperm(d_lm, d_w2, V, K);
        launch_quantize_q8(d_hn, d_hq8, D * K);
        // Check DP4A (B=1) vs WMMA (B=5) parity on row 0
        launch_gemv_w2_g128_wperm_q8_batch(d_w2, d_hq8, d_scores, V, K, 1);
        std::vector<float> s_b1(V);
        ARKUNA_HIP_CHECK(hipMemcpy(s_b1.data(), d_scores, V * 4, hipMemcpyDeviceToHost));
        launch_gemv_w2_g128_wperm_q8_batch(d_w2, d_hq8, d_scores, V, K, D);
        std::vector<float> s_b5(V), s_all(static_cast<size_t>(D) * V);
        ARKUNA_HIP_CHECK(hipMemcpy(s_b5.data(), d_scores, V * 4, hipMemcpyDeviceToHost));
        ARKUNA_HIP_CHECK(hipMemcpy(s_all.data(), d_scores, s_all.size() * 4, hipMemcpyDeviceToHost));
        const float w2_parity = max_abs_diff(s_b1, s_b5);

        launch_topk128_rerank_bf16_top16_batch(
            d_scores, d_lm, d_hn, d_t256i, d_t256v, d_t128i, d_t128e, d_t16i, d_t16v,
            V, K, D, cfg::OUTPUT_MULTIPLIER, cfg::FINAL_LOGIT_SOFTCAPPING);
        ARKUNA_HIP_CHECK(hipDeviceSynchronize());

        std::vector<int32_t> top16_i(static_cast<size_t>(D) * 16);
        std::vector<float> top16_v(static_cast<size_t>(D) * 16);
        ARKUNA_HIP_CHECK(hipMemcpy(top16_i.data(), d_t16i, top16_i.size() * 4, hipMemcpyDeviceToHost));
        ARKUNA_HIP_CHECK(hipMemcpy(top16_v.data(), d_t16v, top16_v.size() * 4, hipMemcpyDeviceToHost));
        int top1_ok = 0;
        float max_exact_err = 0.0f;
        for (int b = 0; b < D; ++b) {
            if (top16_i[b * 16] == planted[b]) ++top1_ok;
            // Verify Top-1 exact softcapped BF16 dot matches CPU
            double acc = 0.0;
            const int id = top16_i[b * 16];
            for (int k = 0; k < K; ++k) acc += double(bf16_to_f32(h_lm[static_cast<size_t>(id) * K + k])) * h_hn[static_cast<size_t>(b) * K + k];
            const float ref_v = cfg::FINAL_LOGIT_SOFTCAPPING * std::tanh(float(acc) * (cfg::OUTPUT_MULTIPLIER / cfg::FINAL_LOGIT_SOFTCAPPING));
            const float e = std::fabs(top16_v[b * 16] - ref_v);
            if (id != planted[b] || e > 1e-3f) {
                std::printf("    [8c diag] b=%d planted=%d got_id=%d got_v=%.6f ref_v=%.6f err=%.3e rough_planted=%.3f rough_got=%.3f\n",
                            b, planted[b], id, top16_v[b * 16], ref_v, e, s_all[b * V + planted[b]], s_all[b * V + id]);
            }
            max_exact_err = std::max(max_exact_err, e);
        }
        std::printf("  [8c] w2_g128_wperm+rerank128 (V=512,K=6656,D=5): dp4a_vs_wmma=%.3e top1_ok=%d/%d exact_err=%.3e\n",
                    w2_parity, top1_ok, D, max_exact_err);
        if (w2_parity > 1e-3f || top1_ok != D || max_exact_err > 1e-4f) return 1;

        ARKUNA_HIP_CHECK(hipFree(d_lm)); ARKUNA_HIP_CHECK(hipFree(d_w2));
        ARKUNA_HIP_CHECK(hipFree(d_hn)); ARKUNA_HIP_CHECK(hipFree(d_hq8));
        ARKUNA_HIP_CHECK(hipFree(d_scores));
        ARKUNA_HIP_CHECK(hipFree(d_t256i)); ARKUNA_HIP_CHECK(hipFree(d_t256v));
        ARKUNA_HIP_CHECK(hipFree(d_t128i)); ARKUNA_HIP_CHECK(hipFree(d_t128e));
        ARKUNA_HIP_CHECK(hipFree(d_t16i)); ARKUNA_HIP_CHECK(hipFree(d_t16v));

        // [8d] 8-Warp Flash-Decoding DFlash-2 Attention + Fused QK Norm/RoPE + Ring Buffer Wrap (ctx=2500, cap=2304, B=8,16)
        {
            const int32_t NQ = 16, NKV = 4, HD = 128, SWA = 2048, CAP = 2304, CTX = 2500;
            const size_t cache_elems = size_t(CAP) * NKV * HD;
            std::vector<__half> hkc_ring(cache_elems), hvc_ring(cache_elems);
            std::vector<__half> hkc_lin(size_t(CTX) * NKV * HD), hvc_lin(size_t(CTX) * NKV * HD);
            const int32_t win_lo = std::max(0, CTX - SWA);
            for (int32_t t = win_lo; t < CTX; ++t) {
                for (int32_t j = 0; j < NKV * HD; ++j) {
                    const __half kv = __float2half(nd(rng) * 0.5f);
                    const __half vv = __float2half(nd(rng) * 0.5f);
                    hkc_lin[size_t(t) * NKV * HD + j] = kv;
                    hvc_lin[size_t(t) * NKV * HD + j] = vv;
                    hkc_ring[size_t(t % CAP) * NKV * HD + j] = kv;
                    hvc_ring[size_t(t % CAP) * NKV * HD + j] = vv;
                }
            }
            std::vector<uint16_t> hqw(HD), hkw(HD);
            for (int d = 0; d < HD; ++d) { hqw[d] = f32_to_bf16(0.5f + nd(rng) * 0.2f); hkw[d] = f32_to_bf16(0.5f + nd(rng) * 0.2f); }
            __half *dkc_r, *dvc_r, *dkc_l, *dvc_l;
            uint16_t *dqw, *dkw;
            ARKUNA_HIP_CHECK(hipMalloc(&dkc_r, cache_elems * 2));
            ARKUNA_HIP_CHECK(hipMalloc(&dvc_r, cache_elems * 2));
            ARKUNA_HIP_CHECK(hipMalloc(&dkc_l, hkc_lin.size() * 2));
            ARKUNA_HIP_CHECK(hipMalloc(&dvc_l, hvc_lin.size() * 2));
            ARKUNA_HIP_CHECK(hipMalloc(&dqw, HD * 2));
            ARKUNA_HIP_CHECK(hipMalloc(&dkw, HD * 2));
            ARKUNA_HIP_CHECK(hipMemcpy(dkc_r, hkc_ring.data(), cache_elems * 2, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dvc_r, hvc_ring.data(), cache_elems * 2, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dkc_l, hkc_lin.data(), hkc_lin.size() * 2, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dvc_l, hvc_lin.data(), hvc_lin.size() * 2, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dqw, hqw.data(), HD * 2, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dkw, hkw.data(), HD * 2, hipMemcpyHostToDevice));

            auto deq_q8 = [](const std::vector<BlockQ8>& q) {
                std::vector<float> out(q.size() * 32);
                for (size_t i = 0; i < q.size(); ++i)
                    for (int j = 0; j < 32; ++j) out[i * 32 + j] = q[i].d * float(q[i].qs[j]);
                return out;
            };
            for (int32_t B : {8, 16}) {
                std::vector<float> hq(size_t(B) * NQ * HD), hk(size_t(B) * NKV * HD), hv(size_t(B) * NKV * HD);
                for (auto& v : hq) v = nd(rng) * 0.8f;
                for (auto& v : hk) v = nd(rng) * 0.8f;
                for (auto& v : hv) v = nd(rng) * 0.8f;
                float *dq1, *dk1, *dq2, *dk2, *dv, *do_ref;
                BlockQ8 *dq8_ref, *dq8_got;
                ARKUNA_HIP_CHECK(hipMalloc(&dq1, hq.size() * 4)); ARKUNA_HIP_CHECK(hipMalloc(&dk1, hk.size() * 4));
                ARKUNA_HIP_CHECK(hipMalloc(&dq2, hq.size() * 4)); ARKUNA_HIP_CHECK(hipMalloc(&dk2, hk.size() * 4));
                ARKUNA_HIP_CHECK(hipMalloc(&dv, hv.size() * 4));
                ARKUNA_HIP_CHECK(hipMalloc(&do_ref, hq.size() * 4));
                ARKUNA_HIP_CHECK(hipMalloc(&dq8_ref, size_t(B) * NQ * 4 * sizeof(BlockQ8)));
                ARKUNA_HIP_CHECK(hipMalloc(&dq8_got, size_t(B) * NQ * 4 * sizeof(BlockQ8)));
                ARKUNA_HIP_CHECK(hipMemcpy(dq1, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(dk1, hk.data(), hk.size() * 4, hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(dq2, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(dk2, hk.data(), hk.size() * 4, hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(dv, hv.data(), hv.size() * 4, hipMemcpyHostToDevice));

                launch_head_rmsnorm_rope_bf16_batch(dq1, dqw, NQ, HD, B, CTX, 500000.0f, 1e-5f);
                launch_head_rmsnorm_rope_bf16_batch(dk1, dkw, NKV, HD, B, CTX, 500000.0f, 1e-5f);
                launch_dspark_block_attn_f32(dq1, dkc_l, dvc_l, dk1, dv, do_ref, NQ, NKV, HD, B, CTX, SWA);
                launch_quantize_q8(do_ref, dq8_ref, B * NQ * HD);

                launch_qk_head_rmsnorm_rope_bf16_batch(dq2, dqw, dk2, dkw, NQ, NKV, HD, B, CTX, 500000.0f, 1e-5f);
                launch_dflash2_block_attn_8warp_q8(dq2, dkc_r, dvc_r, dk2, dv, dq8_got, NQ, NKV, HD, B, CTX, SWA, CAP);
                ARKUNA_HIP_CHECK(hipDeviceSynchronize());

                std::vector<BlockQ8> hr(size_t(B) * NQ * 4), hg(hr.size());
                ARKUNA_HIP_CHECK(hipMemcpy(hr.data(), dq8_ref, hr.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));
                ARKUNA_HIP_CHECK(hipMemcpy(hg.data(), dq8_got, hg.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));
                const float err = max_abs_diff(deq_q8(hg), deq_q8(hr));
                std::printf("  [8d.B=%2d] dflash2_8warp_ring_attn (ctx=%d,cap=%d): max_err=%.3e\n", B, CTX, CAP, err);
                if (err > 1.5e-2f) return 1;

                ARKUNA_HIP_CHECK(hipFree(dq1)); ARKUNA_HIP_CHECK(hipFree(dk1));
                ARKUNA_HIP_CHECK(hipFree(dq2)); ARKUNA_HIP_CHECK(hipFree(dk2));
                ARKUNA_HIP_CHECK(hipFree(dv)); ARKUNA_HIP_CHECK(hipFree(do_ref));
                ARKUNA_HIP_CHECK(hipFree(dq8_ref)); ARKUNA_HIP_CHECK(hipFree(dq8_got));
            }
            ARKUNA_HIP_CHECK(hipFree(dkc_r)); ARKUNA_HIP_CHECK(hipFree(dvc_r));
            ARKUNA_HIP_CHECK(hipFree(dkc_l)); ARKUNA_HIP_CHECK(hipFree(dvc_l));
            ARKUNA_HIP_CHECK(hipFree(dqw)); ARKUNA_HIP_CHECK(hipFree(dkw));
        }
    }

    // [9a] Q8_0 Intra-WG Split-K WMMA (B=6,8; M=1664, 1680 tail, 6656)
    {
        struct Q8Case { int32_t M, K, B; const char* tag; };
        const Q8Case qcases[] = {
            {1664, 6656, 6, "conv_B6"},
            {1664, 6656, 8, "conv_B8"},
            {1680, 6656, 6, "tail_B6"},
            {256,  6656, 6, "small_B6"},
        };
        std::uniform_int_distribution<int> i8_d(-100, 100);
        for (const auto& cs : qcases) {
            const int32_t nb = cs.K / 32;
            std::vector<BlockQ8_0> h_w(static_cast<size_t>(cs.M) * nb);
            std::vector<BlockQ8> h_x(static_cast<size_t>(cs.B) * nb);
            for (auto& wb : h_w) {
                wb.d = __float2half(0.005f + std::fabs(nd(rng)) * 0.01f);
                for (int j = 0; j < 32; ++j) wb.qs[j] = static_cast<int8_t>(i8_d(rng));
            }
            for (auto& xb : h_x) {
                xb.d = 0.005f + std::fabs(nd(rng)) * 0.01f;
                for (int j = 0; j < 32; ++j) xb.qs[j] = static_cast<int8_t>(i8_d(rng));
            }
            void* dw; BlockQ8* dx; float* dy;
            ARKUNA_HIP_CHECK(hipMalloc(&dw, h_w.size() * sizeof(BlockQ8_0)));
            ARKUNA_HIP_CHECK(hipMalloc(&dx, h_x.size() * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&dy, static_cast<size_t>(cs.B) * cs.M * 4));
            ARKUNA_HIP_CHECK(hipMemcpy(dw, h_w.data(), h_w.size() * sizeof(BlockQ8_0), hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dx, h_x.data(), h_x.size() * sizeof(BlockQ8), hipMemcpyHostToDevice));
            wmma::launch_gemm_q8_0_q8_batch(dw, dx, dy, cs.M, cs.K, cs.B);
            ARKUNA_HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> got(static_cast<size_t>(cs.B) * cs.M);
            ARKUNA_HIP_CHECK(hipMemcpy(got.data(), dy, got.size() * 4, hipMemcpyDeviceToHost));
            // Spot-check 64 rows across batch (including last 16 tail rows)
            float err = 0.0f;
            for (int b = 0; b < cs.B; ++b) {
                for (int m_idx = 0; m_idx < cs.M; ++m_idx) {
                    if (m_idx >= 32 && m_idx < cs.M - 32 && (m_idx % 97) != 0) continue;
                    double acc = 0.0;
                    for (int ib = 0; ib < nb; ++ib) {
                        const auto& wb = h_w[static_cast<size_t>(m_idx) * nb + ib];
                        const auto& xb = h_x[static_cast<size_t>(b) * nb + ib];
                        int32_t si = 0;
                        for (int j = 0; j < 32; ++j) si += int32_t(wb.qs[j]) * int32_t(xb.qs[j]);
                        acc += double(__half2float(wb.d) * xb.d) * double(si);
                    }
                    err = std::max(err, std::fabs(got[static_cast<size_t>(b) * cs.M + m_idx] - static_cast<float>(acc)));
                }
            }
            std::printf("  [9a.%s] gemm_q8_0_q8_wmma_dks (M=%d,K=%d,B=%d): max_err=%.3e\n",
                        cs.tag, cs.M, cs.K, cs.B, err);
            if (err > 1e-2f) return 1;
            ARKUNA_HIP_CHECK(hipFree(dw)); ARKUNA_HIP_CHECK(hipFree(dx)); ARKUNA_HIP_CHECK(hipFree(dy));
        }
    }

    // [9b] Fused WPERM Gate+Up + SwiGLU + BlockQ8 accuracy + 200-iter microbenchmark
    {
        auto deq_q8 = [](const std::vector<BlockQ8>& q) {
            std::vector<float> out(q.size() * 32);
            for (size_t i = 0; i < q.size(); ++i)
                for (int j = 0; j < 32; ++j) out[i * 32 + j] = q[i].d * float(q[i].qs[j]);
            return out;
        };
        std::uniform_int_distribution<int> byte_d(0, 255), sc_d(0x28, 0x3C), i8_d(-64, 64);
        const int32_t M_chk = 256, K_chk = 6656, nb = K_chk / 32;
        std::vector<uint8_t> hg(static_cast<size_t>(M_chk) * nb * 17), hu(static_cast<size_t>(M_chk) * nb * 17);
        for (size_t i = 0; i < static_cast<size_t>(M_chk) * nb; ++i) {
            auto* bg = reinterpret_cast<BlockRoCmFP4Fast*>(hg.data()) + i;
            auto* bu = reinterpret_cast<BlockRoCmFP4Fast*>(hu.data()) + i;
            for (int j = 0; j < 16; ++j) { bg->qs[j] = uint8_t(byte_d(rng)); bu->qs[j] = uint8_t(byte_d(rng)); }
            bg->e = uint8_t(sc_d(rng)); bu->e = uint8_t(sc_d(rng));
        }
        uint8_t *dg1, *du1, *dg, *du;
        ARKUNA_HIP_CHECK(hipMalloc(&dg1, hg.size())); ARKUNA_HIP_CHECK(hipMalloc(&dg, hg.size()));
        ARKUNA_HIP_CHECK(hipMalloc(&du1, hu.size())); ARKUNA_HIP_CHECK(hipMalloc(&du, hu.size()));
        ARKUNA_HIP_CHECK(hipMemcpy(dg1, hg.data(), hg.size(), hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(du1, hu.data(), hu.size(), hipMemcpyHostToDevice));
        launch_rocmfp4_preshuffle_wperm(dg1, dg, M_chk, K_chk);
        launch_rocmfp4_preshuffle_wperm(du1, du, M_chk, K_chk);

        for (int32_t B : {1, 4, 6, 8}) {
            std::vector<BlockQ8> hx(static_cast<size_t>(B) * nb);
            for (auto& xb : hx) {
                xb.d = 0.002f + std::fabs(nd(rng)) * 0.004f;
                for (int j = 0; j < 32; ++j) xb.qs[j] = static_cast<int8_t>(i8_d(rng));
            }
            BlockQ8 *dx, *dy_ref, *dy_f2, *dy_f4;
            float *d_fg, *d_fu;
            ARKUNA_HIP_CHECK(hipMalloc(&dx, hx.size() * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_fg, static_cast<size_t>(B) * M_chk * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&d_fu, static_cast<size_t>(B) * M_chk * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&dy_ref, static_cast<size_t>(B) * (M_chk / 32) * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&dy_f2, static_cast<size_t>(B) * (M_chk / 32) * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&dy_f4, static_cast<size_t>(B) * (M_chk / 32) * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(BlockQ8), hipMemcpyHostToDevice));

            launch_gemv_rocmfp4_wperm_q8_pair_batch(dg, d_fg, M_chk, du, d_fu, M_chk, dx, K_chk, B);
            launch_muse_swiglu_q8_batch(d_fg, d_fu, dy_ref, M_chk, B, nullptr, false);
            launch_gemv_rocmfp4_wperm_q8_swiglu_q8_batch(dg, du, dx, dy_f2, M_chk, K_chk, B, nullptr, 2);
            launch_gemv_rocmfp4_wperm_q8_swiglu_q8_batch(dg, du, dx, dy_f4, M_chk, K_chk, B, nullptr, 4);
            ARKUNA_HIP_CHECK(hipDeviceSynchronize());

            std::vector<BlockQ8> hr(static_cast<size_t>(B) * (M_chk / 32)), h2(hr.size()), h4(hr.size());
            ARKUNA_HIP_CHECK(hipMemcpy(hr.data(), dy_ref, hr.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));
            ARKUNA_HIP_CHECK(hipMemcpy(h2.data(), dy_f2, h2.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));
            ARKUNA_HIP_CHECK(hipMemcpy(h4.data(), dy_f4, h4.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));
            const float e2 = max_abs_diff(deq_q8(h2), deq_q8(hr));
            const float e4 = max_abs_diff(deq_q8(h4), deq_q8(hr));
            std::printf("  [9b.B=%d] fused_mlp_swiglu_q8: dks2_err=%.3e dks4_err=%.3e\n", B, e2, e4);
            if (e2 > 1e-2f || e4 > 1e-2f) return 1;
            ARKUNA_HIP_CHECK(hipFree(dx)); ARKUNA_HIP_CHECK(hipFree(d_fg)); ARKUNA_HIP_CHECK(hipFree(d_fu));
            ARKUNA_HIP_CHECK(hipFree(dy_ref)); ARKUNA_HIP_CHECK(hipFree(dy_f2)); ARKUNA_HIP_CHECK(hipFree(dy_f4));
        }
        ARKUNA_HIP_CHECK(hipFree(dg1)); ARKUNA_HIP_CHECK(hipFree(dg));
        ARKUNA_HIP_CHECK(hipFree(du1)); ARKUNA_HIP_CHECK(hipFree(du));

        // 200-iter microbenchmark at exact Muse-Glimmer MLP shape (M=19968, K=6656)
        const int32_t BM = 19968, BK = 6656, bnb = BK / 32;
        const size_t wbytes = static_cast<size_t>(BM) * bnb * 17;
        uint8_t *bwg, *bwu; BlockQ8 *bx, *byq; float *bfg, *bfu;
        ARKUNA_HIP_CHECK(hipMalloc(&bwg, wbytes)); ARKUNA_HIP_CHECK(hipMalloc(&bwu, wbytes));
        ARKUNA_HIP_CHECK(hipMemset(bwg, 0x33, wbytes)); ARKUNA_HIP_CHECK(hipMemset(bwu, 0x33, wbytes));
        ARKUNA_HIP_CHECK(hipMalloc(&bx, 8ULL * bnb * sizeof(BlockQ8)));
        ARKUNA_HIP_CHECK(hipMemset(bx, 0x01, 8ULL * bnb * sizeof(BlockQ8)));
        ARKUNA_HIP_CHECK(hipMalloc(&byq, 8ULL * (BM / 32) * sizeof(BlockQ8)));
        ARKUNA_HIP_CHECK(hipMalloc(&bfg, 8ULL * BM * 4));
        ARKUNA_HIP_CHECK(hipMalloc(&bfu, 8ULL * BM * 4));
        hipEvent_t ev0, ev1;
        ARKUNA_HIP_CHECK(hipEventCreate(&ev0)); ARKUNA_HIP_CHECK(hipEventCreate(&ev1));
        for (int32_t B : {1, 6}) {
            auto time_it = [&](auto fn) -> float {
                for (int w = 0; w < 10; ++w) fn();
                ARKUNA_HIP_CHECK(hipEventRecord(ev0));
                for (int r = 0; r < 200; ++r) fn();
                ARKUNA_HIP_CHECK(hipEventRecord(ev1));
                ARKUNA_HIP_CHECK(hipEventSynchronize(ev1));
                float ms = 0.0f;
                ARKUNA_HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
                return ms * 1000.0f / 200.0f;
            };
            const float t_unfused = time_it([&]() {
                launch_gemv_rocmfp4_wperm_q8_pair_batch(bwg, bfg, BM, bwu, bfu, BM, bx, BK, B);
                launch_muse_swiglu_q8_batch(bfg, bfu, byq, BM, B, nullptr, false);
            });
            const float t_dks2 = time_it([&]() {
                launch_gemv_rocmfp4_wperm_q8_swiglu_q8_batch(bwg, bwu, bx, byq, BM, BK, B, nullptr, 2);
            });
            const float t_dks4 = time_it([&]() {
                launch_gemv_rocmfp4_wperm_q8_swiglu_q8_batch(bwg, bwu, bx, byq, BM, BK, B, nullptr, 4);
            });
            std::printf("  [9b.bench M=19968,K=6656,B=%d] unfused=%.2f us  fused_dks2=%.2f us  fused_dks4=%.2f us\n",
                        B, t_unfused, t_dks2, t_dks4);
        }
        ARKUNA_HIP_CHECK(hipEventDestroy(ev0)); ARKUNA_HIP_CHECK(hipEventDestroy(ev1));
        ARKUNA_HIP_CHECK(hipFree(bwg)); ARKUNA_HIP_CHECK(hipFree(bwu));
        ARKUNA_HIP_CHECK(hipFree(bx)); ARKUNA_HIP_CHECK(hipFree(byq));
        ARKUNA_HIP_CHECK(hipFree(bfg)); ARKUNA_HIP_CHECK(hipFree(bfu));

        // Optional dual-GPU 210W vs 300W microbench across TP=2 shapes for B=5..8
        if (std::getenv("ARKUNA_BENCH_W2_DUAL")) {
            int n_dev = 0;
            ARKUNA_HIP_CHECK(hipGetDeviceCount(&n_dev));
            const int max_g = (n_dev >= 2) ? 2 : 1;
            const int dp4a_env = std::getenv("ARKUNA_WPERM_DP4A_MAX_B") ? std::atoi(std::getenv("ARKUNA_WPERM_DP4A_MAX_B")) : 4;
            std::printf("  [9b.dual] ARKUNA_WPERM_DP4A_MAX_B=%d (iters=100)\n", dp4a_env);
            for (int g = 0; g < max_g; ++g) {
                ARKUNA_HIP_CHECK(hipSetDevice(g));
                hipEvent_t e0, e1;
                ARKUNA_HIP_CHECK(hipEventCreate(&e0)); ARKUNA_HIP_CHECK(hipEventCreate(&e1));
                auto bench_fn = [&](auto fn) -> float {
                    for (int w = 0; w < 10; ++w) fn();
                    ARKUNA_HIP_CHECK(hipEventRecord(e0));
                    for (int r = 0; r < 100; ++r) fn();
                    ARKUNA_HIP_CHECK(hipEventRecord(e1));
                    ARKUNA_HIP_CHECK(hipEventSynchronize(e1));
                    float ms = 0.0f;
                    ARKUNA_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
                    return ms * 1000.0f / 100.0f;
                };
                // Shapes: mlp_gate_up_swiglu [9984,6656], mlp_down [6656,9984], qkvg [4352,6656], lm_head [101024,6656]
                constexpr int32_t MAX_MB = 8;
                uint8_t *w_big, *w_big2;
                BlockQ8 *x_q, *y_q;
                float *y_f;
                const size_t max_w = size_t(101024) * (6656 / 32) * 17;
                ARKUNA_HIP_CHECK(hipMalloc(&w_big, max_w));
                ARKUNA_HIP_CHECK(hipMalloc(&w_big2, size_t(9984) * (6656 / 32) * 17));
                ARKUNA_HIP_CHECK(hipMemset(w_big, 0x33, max_w));
                ARKUNA_HIP_CHECK(hipMemset(w_big2, 0x33, size_t(9984) * (6656 / 32) * 17));
                ARKUNA_HIP_CHECK(hipMalloc(&x_q, size_t(MAX_MB) * (9984 / 32) * sizeof(BlockQ8)));
                ARKUNA_HIP_CHECK(hipMemset(x_q, 0x01, size_t(MAX_MB) * (9984 / 32) * sizeof(BlockQ8)));
                ARKUNA_HIP_CHECK(hipMalloc(&y_q, size_t(MAX_MB) * (9984 / 32) * sizeof(BlockQ8)));
                ARKUNA_HIP_CHECK(hipMalloc(&y_f, size_t(MAX_MB) * 101024 * sizeof(float)));
                for (int32_t B : {5, 6, 7, 8}) {
                    const float t_gu = bench_fn([&]() {
                        launch_gemv_rocmfp4_wperm_q8_swiglu_q8_batch(w_big, w_big2, x_q, y_q, 9984, 6656, B, nullptr, 4);
                    });
                    const float t_dn = bench_fn([&]() {
                        launch_gemv_rocmfp4_wperm_q8_batch(w_big, x_q, y_f, 6656, 9984, B);
                    });
                    const float t_qk = bench_fn([&]() {
                        launch_gemv_rocmfp4_wperm_q8_batch(w_big, x_q, y_f, 4352, 6656, B);
                    });
                    const float t_op = bench_fn([&]() {
                        launch_gemv_rocmfp4_wperm_q8_batch(w_big, x_q, y_f, 6656, 2048, B);
                    });
                    const float t_lm = bench_fn([&]() {
                        launch_gemv_rocmfp4_wperm_q8_batch(w_big, x_q, y_f, 101024, 6656, B);
                    });
                    std::printf("    GPU%d B=%d: mlp_gu=%.1f us  mlp_dn=%.1f us  qkvg=%.1f us  o_proj=%.1f us  lm=%.1f us\n",
                                g, B, t_gu, t_dn, t_qk, t_op, t_lm);
                }
                ARKUNA_HIP_CHECK(hipFree(w_big)); ARKUNA_HIP_CHECK(hipFree(w_big2));
                ARKUNA_HIP_CHECK(hipFree(x_q)); ARKUNA_HIP_CHECK(hipFree(y_q)); ARKUNA_HIP_CHECK(hipFree(y_f));
                ARKUNA_HIP_CHECK(hipEventDestroy(e0)); ARKUNA_HIP_CHECK(hipEventDestroy(e1));
            }
            ARKUNA_HIP_CHECK(hipSetDevice(0));
        }
    }

    // [9c] Fused QK-Norm + RoPE + KV-Store + 8-Warp Flash-Decoding GQA + Sigmoid Gate + Q8
    {
        const int32_t NQ = cfg::NUM_ATTENTION_HEADS, NKV = cfg::NUM_KEY_VALUE_HEADS, HD = cfg::HEAD_DIM;
        const float attn_scale = 1.0f / std::sqrt(float(HD));
        auto run_case = [&](int32_t B, int32_t pos0, int32_t cap, bool is_swa, const char* tag) -> bool {
            const size_t q_elems = size_t(B) * NQ * HD;
            const size_t kv_elems = size_t(B) * NKV * HD;
            const size_t cache_elems = size_t(cap) * NKV * HD;
            std::vector<float> hq(q_elems), hk(kv_elems), hv(kv_elems), hg(q_elems);
            for (auto& v : hq) v = nd(rng);
            for (auto& v : hk) v = nd(rng);
            for (auto& v : hv) v = nd(rng);
            for (auto& v : hg) v = nd(rng);
            std::vector<__half> hkc(cache_elems), hvc(cache_elems);
            for (auto& v : hkc) v = __float2half(nd(rng) * 0.5f);
            for (auto& v : hvc) v = __float2half(nd(rng) * 0.5f);

            float *dq_ref, *dk, *dv, *dg;
            __half *dkc_ref, *dvc_ref, *dkc_f, *dvc_f;
            BlockQ8 *do_ref, *do_f;
            int32_t* d_pos;
            ARKUNA_HIP_CHECK(hipMalloc(&dq_ref, q_elems * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&dk, kv_elems * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&dv, kv_elems * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&dg, q_elems * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&dkc_ref, cache_elems * 2));
            ARKUNA_HIP_CHECK(hipMalloc(&dvc_ref, cache_elems * 2));
            ARKUNA_HIP_CHECK(hipMalloc(&dkc_f, cache_elems * 2));
            ARKUNA_HIP_CHECK(hipMalloc(&dvc_f, cache_elems * 2));
            ARKUNA_HIP_CHECK(hipMalloc(&do_ref, size_t(B) * NQ * 4 * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&do_f, size_t(B) * NQ * 4 * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_pos, 4));
            ARKUNA_HIP_CHECK(hipMemcpy(dq_ref, hq.data(), q_elems * 4, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dk, hk.data(), kv_elems * 4, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dv, hv.data(), kv_elems * 4, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dg, hg.data(), q_elems * 4, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dkc_ref, hkc.data(), cache_elems * 2, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dvc_ref, hvc.data(), cache_elems * 2, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dkc_f, hkc.data(), cache_elems * 2, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dvc_f, hvc.data(), cache_elems * 2, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(d_pos, &pos0, 4, hipMemcpyHostToDevice));

            // Fused kernel (reads pristine hq into dq_ref before unfused modifies it in-place)
            launch_muse_fused_qkv_gqa_decode_gated_q8_batch_dev(
                dq_ref, dk, dv, dkc_f, dvc_f, dg, do_f, d_pos,
                NQ, NKV, HD, cap, int32_t(cfg::SLIDING_WINDOW), is_swa, is_swa,
                cfg::ROPE_THETA, cfg::QK_SCALE_FACTOR, cfg::RMS_NORM_EPS, attn_scale, B);
            // Unfused reference
            launch_muse_qk_norm_rope_kv_store_batch_dev(
                dq_ref, dk, dv, dkc_ref, dvc_ref, d_pos,
                NQ, NKV, HD, cap, is_swa, is_swa,
                cfg::ROPE_THETA, cfg::QK_SCALE_FACTOR, cfg::RMS_NORM_EPS, B);
            launch_muse_gqa_gated_q8_batch_dev(
                dq_ref, dkc_ref, dvc_ref, dg, do_ref, d_pos,
                NQ, NKV, HD, cap, int32_t(cfg::SLIDING_WINDOW), is_swa, attn_scale, B, nullptr, false);
            ARKUNA_HIP_CHECK(hipDeviceSynchronize());

            std::vector<BlockQ8> hr(size_t(B) * NQ * 4), hf(hr.size());
            ARKUNA_HIP_CHECK(hipMemcpy(hr.data(), do_ref, hr.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));
            ARKUNA_HIP_CHECK(hipMemcpy(hf.data(), do_f, hf.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));
            std::vector<uint16_t> kr(cache_elems), kf(cache_elems), vr(cache_elems), vf(cache_elems);
            ARKUNA_HIP_CHECK(hipMemcpy(kr.data(), dkc_ref, cache_elems * 2, hipMemcpyDeviceToHost));
            ARKUNA_HIP_CHECK(hipMemcpy(kf.data(), dkc_f, cache_elems * 2, hipMemcpyDeviceToHost));
            ARKUNA_HIP_CHECK(hipMemcpy(vr.data(), dvc_ref, cache_elems * 2, hipMemcpyDeviceToHost));
            ARKUNA_HIP_CHECK(hipMemcpy(vf.data(), dvc_f, cache_elems * 2, hipMemcpyDeviceToHost));
            size_t kv_diff = 0;
            for (size_t i = 0; i < cache_elems; ++i) {
                if (kr[i] != kf[i] || vr[i] != vf[i]) ++kv_diff;
            }
            float max_e = 0.0f;
            for (size_t i = 0; i < hr.size(); ++i)
                for (int j = 0; j < 32; ++j)
                    max_e = std::max(max_e, std::fabs(hr[i].d * hr[i].qs[j] - hf[i].d * hf[i].qs[j]));
            std::printf("  [9c.%s] fused_qkv_gqa_8warp: kv_bit_diffs=%zu max_err=%.3e\n", tag, kv_diff, max_e);
            ARKUNA_HIP_CHECK(hipFree(dq_ref)); ARKUNA_HIP_CHECK(hipFree(dk)); ARKUNA_HIP_CHECK(hipFree(dv));
            ARKUNA_HIP_CHECK(hipFree(dg)); ARKUNA_HIP_CHECK(hipFree(dkc_ref)); ARKUNA_HIP_CHECK(hipFree(dvc_ref));
            ARKUNA_HIP_CHECK(hipFree(dkc_f)); ARKUNA_HIP_CHECK(hipFree(dvc_f));
            ARKUNA_HIP_CHECK(hipFree(do_ref)); ARKUNA_HIP_CHECK(hipFree(do_f)); ARKUNA_HIP_CHECK(hipFree(d_pos));
            return (kv_diff == 0 && max_e < 5e-3f);
        };
        if (!run_case(6, 2046, 2304, true, "SWA_wrap_B6")) return 1;
        if (!run_case(1, 1536, 2048, false, "Full_B1")) return 1;
        if (!run_case(6, 1536, 2048, false, "Full_B6")) return 1;
    }

    // [9d] RDNA 4 32Q:2KV FP16-WMMA Prefill FlashAttention (B=32, 256; SWA + Full; Q8 + FP8)
    {
        auto fp8_to_f32 = [](uint8_t b) -> float {
            uint32_t s = (b >> 7) & 1u, e = (b >> 3) & 0xFu, m = b & 7u;
            if (e == 15u && m == 7u) return 0.0f;
            float v = (e == 0u) ? (float(m) * (1.0f / 512.0f)) : std::ldexp(1.0f + m * 0.125f, int(e) - 7);
            return s ? -v : v;
        };
        const int32_t NQ = cfg::NUM_ATTENTION_HEADS, NKV = cfg::NUM_KEY_VALUE_HEADS, HD = cfg::HEAD_DIM;
        const float attn_scale = 1.0f / std::sqrt(float(HD));
        struct PCase { int32_t B, pos0, cap; bool is_swa, use_fp8; const char* tag; };
        const PCase pcases[] = {
            {32,  2000, 2304, true,  false, "SWA_B32_Q8"},
            {32,  2000, 2304, true,  true,  "SWA_B32_FP8"},
            {256, 2000, 2304, true,  true,  "SWA_B256_FP8"},
            {256,  512, 2048, false, true,  "Full_B256_FP8"},
            {32,   512, 2048, false, false, "Full_B32_Q8"},
        };
        for (const auto& pc : pcases) {
            const size_t q_elems = size_t(pc.B) * NQ * HD;
            const size_t cache_elems = size_t(pc.cap) * NKV * HD;
            std::vector<float> hq(q_elems), hg(q_elems);
            for (auto& v : hq) v = nd(rng) * 0.8f;
            for (auto& v : hg) v = nd(rng);
            std::vector<__half> hkc(cache_elems), hvc(cache_elems);
            for (auto& v : hkc) v = __float2half(nd(rng) * 0.5f);
            for (auto& v : hvc) v = __float2half(nd(rng) * 0.5f);

            float *dq, *dg; __half *dkc, *dvc; BlockQ8 *do_wmma, *do_sc; int32_t* d_pos;
            ARKUNA_HIP_CHECK(hipMalloc(&dq, q_elems * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&dg, q_elems * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&dkc, cache_elems * 2));
            ARKUNA_HIP_CHECK(hipMalloc(&dvc, cache_elems * 2));
            ARKUNA_HIP_CHECK(hipMalloc(&do_wmma, size_t(pc.B) * NQ * 4 * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&do_sc, size_t(pc.B) * NQ * 4 * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_pos, 4));
            ARKUNA_HIP_CHECK(hipMemcpy(dq, hq.data(), q_elems * 4, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dg, hg.data(), q_elems * 4, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dkc, hkc.data(), cache_elems * 2, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dvc, hvc.data(), cache_elems * 2, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(d_pos, &pc.pos0, 4, hipMemcpyHostToDevice));

            // WMMA FlashAttention (default path)
            unsetenv("ARKUNA_MUSE_SCALAR_PREFILL_ATTN");
            launch_muse_gqa_gated_q8_batch_dev(
                dq, dkc, dvc, dg, do_wmma, d_pos,
                NQ, NKV, HD, pc.cap, int32_t(cfg::SLIDING_WINDOW), pc.is_swa, attn_scale, pc.B, nullptr, pc.use_fp8);
            ARKUNA_HIP_CHECK(hipDeviceSynchronize());
            std::vector<BlockQ8> hw(size_t(pc.B) * NQ * 4);
            ARKUNA_HIP_CHECK(hipMemcpy(hw.data(), do_wmma, hw.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));

            // Spot-check exact FP32 CPU reference on tokens b in {0, 15, B/2, B-1} and heads h in {0, 15, 16, 31}
            double sig_pow = 0.0, err_pow = 0.0;
            float max_e = 0.0f;
            const int b_list[4] = {0, 15, pc.B / 2, pc.B - 1};
            const int h_list[4] = {0, 15, 16, 31};
            for (int b : b_list) {
                const int32_t pos = pc.pos0 + b;
                const int32_t t_start = pc.is_swa ? std::max(0, pos - int32_t(cfg::SLIDING_WINDOW) + 1) : 0;
                for (int h : h_list) {
                    const int kv_h = h / (NQ / NKV);
                    std::vector<float> scores(pos - t_start + 1);
                    float m = -1e30f;
                    for (int32_t t = t_start; t <= pos; ++t) {
                        const int32_t slot = pc.is_swa ? (t % pc.cap) : t;
                        const size_t base = (size_t(slot) * NKV + kv_h) * HD;
                        float dot = 0.0f;
                        for (int d = 0; d < HD; ++d) dot += hq[(size_t(b) * NQ + h) * HD + d] * __half2float(hkc[base + d]);
                        scores[t - t_start] = dot * attn_scale;
                        m = std::max(m, scores[t - t_start]);
                    }
                    float ls = 0.0f;
                    std::vector<float> o(HD, 0.0f);
                    for (int32_t t = t_start; t <= pos; ++t) {
                        const float p = std::exp(scores[t - t_start] - m);
                        ls += p;
                        const int32_t slot = pc.is_swa ? (t % pc.cap) : t;
                        const size_t base = (size_t(slot) * NKV + kv_h) * HD;
                        for (int d = 0; d < HD; ++d) o[d] += p * __half2float(hvc[base + d]);
                    }
                    for (int d = 0; d < HD; ++d) {
                        const float g = hg[(size_t(b) * NQ + h) * HD + d];
                        const float ref = (o[d] / ls) * (1.0f / (1.0f + std::exp(-g)));
                        const auto& blk = hw[(size_t(b) * NQ + h) * 4 + (d / 32)];
                        const float got = pc.use_fp8
                            ? (blk.d * fp8_to_f32(reinterpret_cast<const uint8_t*>(blk.qs)[d & 31]))
                            : (blk.d * float(blk.qs[d & 31]));
                        const float e = got - ref;
                        sig_pow += double(ref) * ref;
                        err_pow += double(e) * e;
                        max_e = std::max(max_e, std::fabs(e));
                    }
                }
            }
            const double sqnr = (err_pow > 0.0) ? (10.0 * std::log10(sig_pow / err_pow)) : 120.0;
            std::printf("  [9d.%s] wmma_prefill_gqa: SQNR=%.1f dB max_err=%.3e\n", pc.tag, sqnr, max_e);
            if (pc.use_fp8) {
                if (sqnr < 32.0) return 1;
            } else {
                if (max_e > 1.5e-2f) return 1;
            }
            ARKUNA_HIP_CHECK(hipFree(dq)); ARKUNA_HIP_CHECK(hipFree(dg));
            ARKUNA_HIP_CHECK(hipFree(dkc)); ARKUNA_HIP_CHECK(hipFree(dvc));
            ARKUNA_HIP_CHECK(hipFree(do_wmma)); ARKUNA_HIP_CHECK(hipFree(do_sc));
            ARKUNA_HIP_CHECK(hipFree(d_pos));
        }
    }

    // [9e] Shared-KV 16Q:1KV Split-K Flash-Decoding (Full NoPE layers, short + 128K ctx parity & bench)
    {
        auto run_splitk_case = [&](int32_t NQ, int32_t NKV, int32_t B, int32_t pos0, int32_t cap, bool do_bench, const char* tag) -> bool {
            constexpr int32_t HD = 128;
            const float attn_scale = 1.0f / std::sqrt(float(HD));
            const int32_t num_splits = (B == 1) ? 128 : 64;
            const size_t q_elems = size_t(B) * NQ * HD;
            const size_t kv_elems = size_t(B) * NKV * HD;
            const size_t cache_elems = size_t(cap) * NKV * HD;
            const size_t split_o_elems = size_t(B) * NQ * num_splits * HD;
            const size_t split_ml_elems = size_t(B) * NQ * num_splits;

            std::mt19937 rng(9501 + B * 37 + NQ + pos0);
            std::normal_distribution<float> nd(0.0f, 0.8f);
            std::vector<float> hq(q_elems), hk(kv_elems), hv(kv_elems), hg(q_elems);
            for (auto& v : hq) v = nd(rng);
            for (auto& v : hk) v = nd(rng);
            for (auto& v : hv) v = nd(rng);
            for (auto& v : hg) v = nd(rng);
            std::vector<__half> hkc(cache_elems), hvc(cache_elems);
            const size_t fill_elems = std::min<size_t>(cache_elems, size_t(pos0 + B) * NKV * HD);
            for (size_t i = 0; i < fill_elems; ++i) {
                hkc[i] = __float2half(nd(rng) * 0.35f);
                hvc[i] = __float2half(nd(rng) * 0.35f);
            }

            float *dq_ref, *dq_sk, *dk, *dv, *dg, *d_so;
            float2* d_sml;
            __half *dkc_ref, *dvc_ref, *dkc_sk, *dvc_sk;
            BlockQ8 *do_ref, *do_sk;
            int32_t* d_pos;
            ARKUNA_HIP_CHECK(hipMalloc(&dq_ref, q_elems * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&dq_sk, q_elems * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&dk, kv_elems * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&dv, kv_elems * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&dg, q_elems * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&d_so, split_o_elems * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&d_sml, split_ml_elems * sizeof(float2)));
            ARKUNA_HIP_CHECK(hipMalloc(&dkc_ref, cache_elems * 2));
            ARKUNA_HIP_CHECK(hipMalloc(&dvc_ref, cache_elems * 2));
            ARKUNA_HIP_CHECK(hipMalloc(&dkc_sk, cache_elems * 2));
            ARKUNA_HIP_CHECK(hipMalloc(&dvc_sk, cache_elems * 2));
            ARKUNA_HIP_CHECK(hipMalloc(&do_ref, size_t(B) * NQ * 4 * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&do_sk, size_t(B) * NQ * 4 * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_pos, 4));

            ARKUNA_HIP_CHECK(hipMemcpy(dq_ref, hq.data(), q_elems * 4, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dq_sk, hq.data(), q_elems * 4, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dk, hk.data(), kv_elems * 4, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dv, hv.data(), kv_elems * 4, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dg, hg.data(), q_elems * 4, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dkc_ref, hkc.data(), cache_elems * 2, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dvc_ref, hvc.data(), cache_elems * 2, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dkc_sk, hkc.data(), cache_elems * 2, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dvc_sk, hvc.data(), cache_elems * 2, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(d_pos, &pos0, 4, hipMemcpyHostToDevice));

            launch_muse_fused_qkv_gqa_decode_gated_q8_batch_dev(
                dq_ref, dk, dv, dkc_ref, dvc_ref, dg, do_ref, d_pos,
                NQ, NKV, HD, cap, int32_t(cfg::SLIDING_WINDOW), false, false,
                cfg::ROPE_THETA, cfg::QK_SCALE_FACTOR, cfg::RMS_NORM_EPS, attn_scale, B);
            launch_muse_gqa16_splitk_decode_gated_q8_batch_dev(
                dq_sk, dk, dv, dkc_sk, dvc_sk, dg, do_sk, d_so, d_sml, d_pos,
                NQ, NKV, HD, cap, cfg::ROPE_THETA, cfg::QK_SCALE_FACTOR, cfg::RMS_NORM_EPS, attn_scale, B);
            ARKUNA_HIP_CHECK(hipDeviceSynchronize());

            std::vector<BlockQ8> hr(size_t(B) * NQ * 4), hs(hr.size());
            ARKUNA_HIP_CHECK(hipMemcpy(hr.data(), do_ref, hr.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));
            ARKUNA_HIP_CHECK(hipMemcpy(hs.data(), do_sk, hs.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));

            // Check written KV rows only (fast at 128K!)
            const size_t check_off = size_t(pos0) * NKV * HD;
            const size_t check_n = size_t(B) * NKV * HD;
            std::vector<uint16_t> kr(check_n), ks(check_n), vr(check_n), vs(check_n);
            ARKUNA_HIP_CHECK(hipMemcpy(kr.data(), dkc_ref + check_off, check_n * 2, hipMemcpyDeviceToHost));
            ARKUNA_HIP_CHECK(hipMemcpy(ks.data(), dkc_sk + check_off, check_n * 2, hipMemcpyDeviceToHost));
            ARKUNA_HIP_CHECK(hipMemcpy(vr.data(), dvc_ref + check_off, check_n * 2, hipMemcpyDeviceToHost));
            ARKUNA_HIP_CHECK(hipMemcpy(vs.data(), dvc_sk + check_off, check_n * 2, hipMemcpyDeviceToHost));
            size_t kv_diff = 0;
            for (size_t i = 0; i < check_n; ++i) {
                if (kr[i] != ks[i] || vr[i] != vs[i]) ++kv_diff;
            }
            float max_e = 0.0f;
            for (size_t i = 0; i < hr.size(); ++i)
                for (int j = 0; j < 32; ++j)
                    max_e = std::max(max_e, std::fabs(hr[i].d * hr[i].qs[j] - hs[i].d * hs[i].qs[j]));

            double old_us = 0.0, new_us = 0.0;
            if (do_bench) {
                hipEvent_t e0, e1;
                ARKUNA_HIP_CHECK(hipEventCreate(&e0));
                ARKUNA_HIP_CHECK(hipEventCreate(&e1));
                constexpr int ITERS = 50;
                for (int w = 0; w < 5; ++w) {
                    launch_muse_fused_qkv_gqa_decode_gated_q8_batch_dev(
                        dq_ref, dk, dv, dkc_ref, dvc_ref, dg, do_ref, d_pos,
                        NQ, NKV, HD, cap, int32_t(cfg::SLIDING_WINDOW), false, false,
                        cfg::ROPE_THETA, cfg::QK_SCALE_FACTOR, cfg::RMS_NORM_EPS, attn_scale, B);
                }
                ARKUNA_HIP_CHECK(hipEventRecord(e0));
                for (int r = 0; r < ITERS; ++r) {
                    launch_muse_fused_qkv_gqa_decode_gated_q8_batch_dev(
                        dq_ref, dk, dv, dkc_ref, dvc_ref, dg, do_ref, d_pos,
                        NQ, NKV, HD, cap, int32_t(cfg::SLIDING_WINDOW), false, false,
                        cfg::ROPE_THETA, cfg::QK_SCALE_FACTOR, cfg::RMS_NORM_EPS, attn_scale, B);
                }
                ARKUNA_HIP_CHECK(hipEventRecord(e1));
                ARKUNA_HIP_CHECK(hipEventSynchronize(e1));
                float ms = 0.0f;
                ARKUNA_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
                old_us = (ms * 1000.0) / ITERS;

                for (int w = 0; w < 5; ++w) {
                    launch_muse_gqa16_splitk_decode_gated_q8_batch_dev(
                        dq_sk, dk, dv, dkc_sk, dvc_sk, dg, do_sk, d_so, d_sml, d_pos,
                        NQ, NKV, HD, cap, cfg::ROPE_THETA, cfg::QK_SCALE_FACTOR, cfg::RMS_NORM_EPS, attn_scale, B);
                }
                ARKUNA_HIP_CHECK(hipEventRecord(e0));
                for (int r = 0; r < ITERS; ++r) {
                    launch_muse_gqa16_splitk_decode_gated_q8_batch_dev(
                        dq_sk, dk, dv, dkc_sk, dvc_sk, dg, do_sk, d_so, d_sml, d_pos,
                        NQ, NKV, HD, cap, cfg::ROPE_THETA, cfg::QK_SCALE_FACTOR, cfg::RMS_NORM_EPS, attn_scale, B);
                }
                ARKUNA_HIP_CHECK(hipEventRecord(e1));
                ARKUNA_HIP_CHECK(hipEventSynchronize(e1));
                ARKUNA_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
                new_us = (ms * 1000.0) / ITERS;
                ARKUNA_HIP_CHECK(hipEventDestroy(e0));
                ARKUNA_HIP_CHECK(hipEventDestroy(e1));
            }
            if (do_bench) {
                std::printf("  [9e.%s] gqa16_splitk (pos=%d,B=%d): kv_bit_diffs=%zu max_err=%.3e | old=%.1f us -> new=%.1f us (%.2fx)\n",
                            tag, pos0, B, kv_diff, max_e, old_us, new_us, old_us / std::max(0.1, new_us));
            } else {
                std::printf("  [9e.%s] gqa16_splitk (pos=%d,B=%d): kv_bit_diffs=%zu max_err=%.3e\n",
                            tag, pos0, B, kv_diff, max_e);
            }
            ARKUNA_HIP_CHECK(hipFree(dq_ref)); ARKUNA_HIP_CHECK(hipFree(dq_sk));
            ARKUNA_HIP_CHECK(hipFree(dk)); ARKUNA_HIP_CHECK(hipFree(dv));
            ARKUNA_HIP_CHECK(hipFree(dg)); ARKUNA_HIP_CHECK(hipFree(d_so));
            ARKUNA_HIP_CHECK(hipFree(d_sml));
            ARKUNA_HIP_CHECK(hipFree(dkc_ref)); ARKUNA_HIP_CHECK(hipFree(dvc_ref));
            ARKUNA_HIP_CHECK(hipFree(dkc_sk)); ARKUNA_HIP_CHECK(hipFree(dvc_sk));
            ARKUNA_HIP_CHECK(hipFree(do_ref)); ARKUNA_HIP_CHECK(hipFree(do_sk));
            ARKUNA_HIP_CHECK(hipFree(d_pos));
            return (kv_diff == 0 && max_e < 2.5e-2f);
        };
        if (!run_splitk_case(32, 2, 1, 0, 256, false, "TP1_pos0_B1")) return 1;
        if (!run_splitk_case(32, 2, 8, 19, 256, false, "TP1_pos19_B8")) return 1;
        if (!run_splitk_case(16, 1, 1, 131072, 131200, true, "TP2_128K_B1")) return 1;
        if (!run_splitk_case(16, 1, 8, 131072, 131200, true, "TP2_128K_B8")) return 1;
    }

    // [10a/10b] Asymmetric Dual-R9700 TP=2 P2P Kernels (AllReduce+Norm, Embed Broadcast, Vocab Gather)
    {
        int dev_count = 0;
        ARKUNA_HIP_CHECK(hipGetDeviceCount(&dev_count));
        int can01 = 0, can10 = 0;
        if (dev_count >= 2) {
            hipDeviceProp_t p0{}, p1{};
            ARKUNA_HIP_CHECK(hipGetDeviceProperties(&p0, 0));
            ARKUNA_HIP_CHECK(hipGetDeviceProperties(&p1, 1));
            if (p0.totalGlobalMem >= (16ULL << 30) && p1.totalGlobalMem >= (16ULL << 30)) {
                ARKUNA_HIP_CHECK(hipDeviceCanAccessPeer(&can01, 0, 1));
                ARKUNA_HIP_CHECK(hipDeviceCanAccessPeer(&can10, 1, 0));
            }
        }
        if (can01 && can10) {
            for (int g = 0; g < 2; ++g) {
                ARKUNA_HIP_CHECK(hipSetDevice(g));
                hipError_t pe = hipDeviceEnablePeerAccess(1 - g, 0);
                if (pe == hipErrorPeerAccessAlreadyEnabled) (void)hipGetLastError();
                else ARKUNA_HIP_CHECK(pe);
            }

            constexpr int32_t MAX_B = 256;
            constexpr int32_t H = static_cast<int32_t>(cfg::HIDDEN_SIZE);
            constexpr int32_t V_HALF = static_cast<int32_t>(cfg::VOCAB_SIZE / 2);
            constexpr int32_t V_FULL = static_cast<int32_t>(cfg::VOCAB_SIZE);
            constexpr int32_t MAX_VB = 6;
            hipStream_t st[2]{};
            void* inbox[2][2]{};
            uint64_t* flags[2][2]{};
            int32_t* pos_in[2][2]{};
            uint64_t* d_seq[2]{};
            float *d_res[2]{}, *d_in[2]{}, *d_post_w[2]{}, *d_pre_w[2]{}, *d_tap0 = nullptr;
            BlockQ8* d_q8[2]{};
            int32_t *d_tok0 = nullptr, *d_pos0_src = nullptr, *d_pos0_dst1 = nullptr;
            uint16_t* d_emb0 = nullptr;
            float *d_lhalf[2]{}, *d_lfull0 = nullptr;
            uint64_t* d_lflags0 = nullptr;

            for (int g = 0; g < 2; ++g) {
                ARKUNA_HIP_CHECK(hipSetDevice(g));
                ARKUNA_HIP_CHECK(hipStreamCreateWithFlags(&st[g], hipStreamNonBlocking));
                for (int s = 0; s < 2; ++s) {
                    ARKUNA_HIP_CHECK(hipExtMallocWithFlags(&inbox[g][s], size_t(MAX_B) * H * sizeof(float), hipDeviceMallocFinegrained));
                    ARKUNA_HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&flags[g][s]), size_t(MAX_B) * sizeof(uint64_t), hipDeviceMallocFinegrained));
                    ARKUNA_HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&pos_in[g][s]), sizeof(int32_t), hipDeviceMallocFinegrained));
                    ARKUNA_HIP_CHECK(hipMemset(flags[g][s], 0, size_t(MAX_B) * sizeof(uint64_t)));
                    ARKUNA_HIP_CHECK(hipMemset(pos_in[g][s], 0, sizeof(int32_t)));
                }
                ARKUNA_HIP_CHECK(hipMalloc(&d_seq[g], sizeof(uint64_t)));
                ARKUNA_HIP_CHECK(hipMemset(d_seq[g], 0, sizeof(uint64_t)));
                ARKUNA_HIP_CHECK(hipMalloc(&d_res[g], size_t(MAX_B) * H * sizeof(float)));
                ARKUNA_HIP_CHECK(hipMalloc(&d_in[g], size_t(MAX_B) * H * sizeof(float)));
                ARKUNA_HIP_CHECK(hipMalloc(&d_post_w[g], H * sizeof(float)));
                ARKUNA_HIP_CHECK(hipMalloc(&d_pre_w[g], H * sizeof(float)));
                ARKUNA_HIP_CHECK(hipMalloc(&d_q8[g], size_t(MAX_B) * (H / 32) * sizeof(BlockQ8)));
                ARKUNA_HIP_CHECK(hipMalloc(&d_lhalf[g], size_t(MAX_VB) * V_HALF * sizeof(float)));
            }
            ARKUNA_HIP_CHECK(hipSetDevice(0));
            ARKUNA_HIP_CHECK(hipMalloc(&d_tap0, size_t(MAX_B) * H * sizeof(float)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_tok0, size_t(MAX_B) * sizeof(int32_t)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_pos0_src, sizeof(int32_t)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_emb0, 64ULL * H * sizeof(uint16_t)));
            ARKUNA_HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&d_lfull0), size_t(MAX_VB) * V_FULL * sizeof(float), hipDeviceMallocFinegrained));
            ARKUNA_HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&d_lflags0), 64ULL * sizeof(uint64_t), hipDeviceMallocFinegrained));
            ARKUNA_HIP_CHECK(hipMemset(d_lflags0, 0, 64ULL * sizeof(uint64_t)));
            ARKUNA_HIP_CHECK(hipSetDevice(1));
            ARKUNA_HIP_CHECK(hipMalloc(&d_pos0_dst1, sizeof(int32_t)));

            auto make_desc = [&](int g) {
                MuseTp2P2PDesc d{};
                int p = 1 - g;
                d.peer_inbox[0] = inbox[p][0]; d.peer_inbox[1] = inbox[p][1];
                d.peer_flags[0] = flags[p][0]; d.peer_flags[1] = flags[p][1];
                d.peer_pos0[0] = pos_in[p][0]; d.peer_pos0[1] = pos_in[p][1];
                d.my_inbox[0] = inbox[g][0]; d.my_inbox[1] = inbox[g][1];
                d.my_flags[0] = flags[g][0]; d.my_flags[1] = flags[g][1];
                d.my_pos0[0] = pos_in[g][0]; d.my_pos0[1] = pos_in[g][1];
                d.d_seq_base = d_seq[g];
                return d;
            };
            MuseTp2P2PDesc p2p[2] = {make_desc(0), make_desc(1)};

            // [10a] Fused P2P AllReduce + PostNorm + ResidualAdd + PreNorm + Q8/FP8 in concurrent HIP Graphs (50 iters)
            struct ARCase { int32_t B; bool use_fp8; const char* tag; };
            const ARCase acases[] = {
                {1, false, "B1_FP32"}, {6, false, "B6_FP32"},
                {32, true, "B32_BF16"}, {256, true, "B256_BF16"},
            };
            std::vector<float> h_post_w(H), h_pre_w(H);
            for (auto& v : h_post_w) v = nd(rng) * 0.2f;
            for (auto& v : h_pre_w) v = nd(rng) * 0.2f;
            for (int g = 0; g < 2; ++g) {
                ARKUNA_HIP_CHECK(hipSetDevice(g));
                ARKUNA_HIP_CHECK(hipMemcpy(d_post_w[g], h_post_w.data(), H * 4, hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(d_pre_w[g], h_pre_w.data(), H * 4, hipMemcpyHostToDevice));
            }
            for (const auto& ac : acases) {
                const size_t elems = size_t(ac.B) * H;
                std::vector<float> h_res(elems), h_in0(elems), h_in1(elems), h_sum(elems);
                for (size_t i = 0; i < elems; ++i) {
                    h_res[i] = nd(rng) * 0.5f;
                    h_in0[i] = nd(rng) * 0.5f;
                    h_in1[i] = nd(rng) * 0.5f;
                    if (ac.use_fp8) {
                        h_sum[i] = bf16_to_f32(f32_to_bf16(h_in0[i])) + bf16_to_f32(f32_to_bf16(h_in1[i]));
                    } else {
                        h_sum[i] = h_in0[i] + h_in1[i];
                    }
                }
                for (int g = 0; g < 2; ++g) {
                    ARKUNA_HIP_CHECK(hipSetDevice(g));
                    ARKUNA_HIP_CHECK(hipMemcpy(d_res[g], h_res.data(), elems * 4, hipMemcpyHostToDevice));
                    ARKUNA_HIP_CHECK(hipMemcpy(d_in[g], g == 0 ? h_in0.data() : h_in1.data(), elems * 4, hipMemcpyHostToDevice));
                }
                hipGraphExec_t ge[2]{};
                for (int g = 0; g < 2; ++g) {
                    ARKUNA_HIP_CHECK(hipSetDevice(g));
                    hipGraph_t gr = nullptr;
                    ARKUNA_HIP_CHECK(hipStreamBeginCapture(st[g], hipStreamCaptureModeGlobal));
                    launch_muse_tp2_allreduce_post_norm_add_pre_norm_q8_batch(
                        d_res[g], d_in[g], d_post_w[g], d_pre_w[g], d_q8[g], p2p[g], 1ULL,
                        H, cfg::POST_NORM_EPS, cfg::RMS_NORM_EPS, ac.B, st[g], ac.use_fp8,
                        g == 0 ? d_tap0 : nullptr);
                    launch_muse_tp2_bump_seq(d_seq[g], 1ULL, st[g]);
                    ARKUNA_HIP_CHECK(hipStreamEndCapture(st[g], &gr));
                    ARKUNA_HIP_CHECK(hipGraphInstantiate(&ge[g], gr, nullptr, nullptr, 0));
                    ARKUNA_HIP_CHECK(hipGraphDestroy(gr));
                }
                std::atomic<int> ready{0};
                auto run_tp = [&](int g) {
                    ARKUNA_HIP_CHECK(hipSetDevice(g));
                    ready.fetch_add(1);
                    while (ready.load() < 2) {}
                    for (int it = 0; it < 50; ++it) ARKUNA_HIP_CHECK(hipGraphLaunch(ge[g], st[g]));
                    ARKUNA_HIP_CHECK(hipStreamSynchronize(st[g]));
                    ARKUNA_HIP_CHECK(hipGraphExecDestroy(ge[g]));
                };
                std::thread t0(run_tp, 0), t1(run_tp, 1);
                t0.join(); t1.join();

                // Verify bit-identity between Rank 0 and Rank 1 residuals after 50 iterations
                std::vector<float> r0(elems), r1(elems), tap0(elems);
                ARKUNA_HIP_CHECK(hipSetDevice(0));
                ARKUNA_HIP_CHECK(hipMemcpy(r0.data(), d_res[0], elems * 4, hipMemcpyDeviceToHost));
                ARKUNA_HIP_CHECK(hipMemcpy(tap0.data(), d_tap0, elems * 4, hipMemcpyDeviceToHost));
                ARKUNA_HIP_CHECK(hipSetDevice(1));
                ARKUNA_HIP_CHECK(hipMemcpy(r1.data(), d_res[1], elems * 4, hipMemcpyDeviceToHost));
                size_t bit_diffs = 0;
                for (size_t i = 0; i < elems; ++i) {
                    if (std::memcmp(&r0[i], &r1[i], 4) != 0 || std::memcmp(&r0[i], &tap0[i], 4) != 0) ++bit_diffs;
                }
                // Compare against 50-iter single-GPU reference on GPU 0
                float *d_ref_res = nullptr, *d_ref_sum = nullptr;
                BlockQ8* d_ref_q8 = nullptr;
                ARKUNA_HIP_CHECK(hipSetDevice(0));
                ARKUNA_HIP_CHECK(hipMalloc(&d_ref_res, elems * 4));
                ARKUNA_HIP_CHECK(hipMalloc(&d_ref_sum, elems * 4));
                ARKUNA_HIP_CHECK(hipMalloc(&d_ref_q8, size_t(ac.B) * (H / 32) * sizeof(BlockQ8)));
                ARKUNA_HIP_CHECK(hipMemcpy(d_ref_res, h_res.data(), elems * 4, hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(d_ref_sum, h_sum.data(), elems * 4, hipMemcpyHostToDevice));
                for (int it = 0; it < 50; ++it) {
                    launch_muse_post_norm_add_pre_norm_q8_batch(
                        d_ref_res, d_ref_sum, d_post_w[0], d_pre_w[0], d_ref_q8,
                        H, cfg::POST_NORM_EPS, cfg::RMS_NORM_EPS, ac.B, st[0], ac.use_fp8);
                }
                ARKUNA_HIP_CHECK(hipStreamSynchronize(st[0]));
                std::vector<float> rref(elems);
                ARKUNA_HIP_CHECK(hipMemcpy(rref.data(), d_ref_res, elems * 4, hipMemcpyDeviceToHost));
                const float ref_err = max_abs_diff(r0, rref);
                ARKUNA_HIP_CHECK(hipFree(d_ref_res));
                ARKUNA_HIP_CHECK(hipFree(d_ref_sum));
                ARKUNA_HIP_CHECK(hipFree(d_ref_q8));
                std::printf("  [10a.%s] tp2_ar_post_add_pre (50x graph): r0_vs_r1_bit_diffs=%zu vs_1gpu_err=%.3e\n",
                            ac.tag, bit_diffs, ref_err);
                const float tol = ac.use_fp8 ? 5e-2f : 2.5e-4f;
                if (bit_diffs != 0 || ref_err > tol) return 1;
            }

            // [10b] Layer-0 Embed Broadcast + Vocab-Parallel Softcap & Gather (B=6)
            {
                std::vector<uint16_t> h_emb(64ULL * H);
                for (auto& v : h_emb) v = f32_to_bf16(nd(rng) * 0.5f);
                std::vector<int32_t> h_tok = {3, 17, 0, 63, 11, 29};
                int32_t h_pos0 = 1234;
                std::vector<float> h_lh0(size_t(MAX_VB) * V_HALF), h_lh1(size_t(MAX_VB) * V_HALF);
                for (auto& v : h_lh0) v = nd(rng) * 4.0f;
                for (auto& v : h_lh1) v = nd(rng) * 4.0f;
                ARKUNA_HIP_CHECK(hipSetDevice(0));
                ARKUNA_HIP_CHECK(hipMemcpy(d_emb0, h_emb.data(), h_emb.size() * 2, hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(d_tok0, h_tok.data(), MAX_VB * 4, hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(d_pos0_src, &h_pos0, 4, hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(d_lhalf[0], h_lh0.data(), h_lh0.size() * 4, hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipSetDevice(1));
                ARKUNA_HIP_CHECK(hipMemcpy(d_lhalf[1], h_lh1.data(), h_lh1.size() * 4, hipMemcpyHostToDevice));

                std::atomic<int> ready{0};
                auto run_bcast_gather = [&](int g) {
                    ARKUNA_HIP_CHECK(hipSetDevice(g));
                    ready.fetch_add(1);
                    while (ready.load() < 2) {}
                    if (g == 0) {
                        launch_muse_tp2_rank0_embed_bcast_pre_norm_q8_batch_dev(
                            d_emb0, d_tok0, d_pos0_src, d_pre_w[0], d_res[0], d_q8[0],
                            p2p[0], 1ULL, H, cfg::RMS_NORM_EPS, MAX_VB, st[0], false);
                        launch_muse_tp2_rank0_softcap_wait_logits(
                            d_lhalf[0], d_lfull0, d_lflags0, d_seq[0], 2ULL,
                            V_HALF, MAX_VB, cfg::OUTPUT_MULTIPLIER, cfg::FINAL_LOGIT_SOFTCAPPING, st[0]);
                    } else {
                        launch_muse_tp2_rank1_recv_embed_pre_norm_q8_batch_dev(
                            d_pos0_dst1, d_pre_w[1], d_res[1], d_q8[1],
                            p2p[1], 1ULL, H, cfg::RMS_NORM_EPS, MAX_VB, st[1], false);
                        launch_muse_tp2_rank1_softcap_send_logits(
                            d_lhalf[1], d_lfull0, d_lflags0, d_seq[1], 2ULL,
                            V_HALF, MAX_VB, cfg::OUTPUT_MULTIPLIER, cfg::FINAL_LOGIT_SOFTCAPPING, st[1]);
                    }
                    launch_muse_tp2_bump_seq(d_seq[g], 3ULL, st[g]);
                    ARKUNA_HIP_CHECK(hipStreamSynchronize(st[g]));
                };
                std::thread t0(run_bcast_gather, 0), t1(run_bcast_gather, 1);
                t0.join(); t1.join();

                int32_t got_pos = -1;
                std::vector<float> x0(size_t(MAX_VB) * H), x1(size_t(MAX_VB) * H), lf(size_t(MAX_VB) * V_FULL);
                ARKUNA_HIP_CHECK(hipSetDevice(0));
                ARKUNA_HIP_CHECK(hipMemcpy(x0.data(), d_res[0], x0.size() * 4, hipMemcpyDeviceToHost));
                ARKUNA_HIP_CHECK(hipMemcpy(lf.data(), d_lfull0, lf.size() * 4, hipMemcpyDeviceToHost));
                ARKUNA_HIP_CHECK(hipSetDevice(1));
                ARKUNA_HIP_CHECK(hipMemcpy(&got_pos, d_pos0_dst1, 4, hipMemcpyDeviceToHost));
                ARKUNA_HIP_CHECK(hipMemcpy(x1.data(), d_res[1], x1.size() * 4, hipMemcpyDeviceToHost));
                const float emb_err = max_abs_diff(x0, x1);
                const float mult_over_cap = cfg::OUTPUT_MULTIPLIER / cfg::FINAL_LOGIT_SOFTCAPPING;
                float logit_err = 0.0f;
                for (int b = 0; b < MAX_VB; ++b) {
                    for (int c = 0; c < V_HALF; ++c) {
                        const float r0 = cfg::FINAL_LOGIT_SOFTCAPPING * std::tanh(h_lh0[size_t(b) * V_HALF + c] * mult_over_cap);
                        const float r1 = cfg::FINAL_LOGIT_SOFTCAPPING * std::tanh(h_lh1[size_t(b) * V_HALF + c] * mult_over_cap);
                        logit_err = std::max(logit_err, std::fabs(lf[size_t(b) * V_FULL + c] - r0));
                        logit_err = std::max(logit_err, std::fabs(lf[size_t(b) * V_FULL + V_HALF + c] - r1));
                    }
                }
                std::printf("  [10b] tp2_embed_bcast_and_vocab_gather (B=%d): pos=%d/%d emb_err=%.3e logit_err=%.3e\n",
                            MAX_VB, got_pos, h_pos0, emb_err, logit_err);
                if (got_pos != h_pos0 || emb_err != 0.0f || logit_err > 1e-5f) return 1;
            }

            // [10c] Zero-atomic Distributed Vocab-Parallel Top-K + Sampling (B=1,6,8,16; Greedy + T=0.7 top_k=40 top_p=0.95)
            {
                constexpr int32_t MAX_TB = MUSE_TP2_TOPK_MAX_B;
                MuseTp2TopKEntry* d_chunks[2]{};
                MuseTp2TopKEntry* d_merged0 = nullptr;
                MuseTp2TopKEntry* d_tk_inbox[2]{};
                uint64_t* d_tk_flags[2]{};
                float* d_tlhalf[2]{};
                float* d_tfull0 = nullptr;
                int32_t *d_draft0 = nullptr, *d_acc0 = nullptr, *d_mat0 = nullptr;
                int32_t *d_ref_acc = nullptr, *d_ref_mat = nullptr;
                for (int g = 0; g < 2; ++g) {
                    ARKUNA_HIP_CHECK(hipSetDevice(g));
                    ARKUNA_HIP_CHECK(hipMalloc(&d_chunks[g], size_t(MAX_TB) * MUSE_TP2_TOPK_CHUNKS * MUSE_TP2_TOPK_MAX_K * sizeof(MuseTp2TopKEntry)));
                    ARKUNA_HIP_CHECK(hipMalloc(&d_tlhalf[g], size_t(MAX_TB) * V_HALF * sizeof(float)));
                }
                ARKUNA_HIP_CHECK(hipSetDevice(0));
                ARKUNA_HIP_CHECK(hipMalloc(&d_merged0, size_t(MAX_TB) * MUSE_TP2_TOPK_MAX_K * sizeof(MuseTp2TopKEntry)));
                for (int s = 0; s < 2; ++s) {
                    ARKUNA_HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&d_tk_inbox[s]), size_t(MAX_TB) * MUSE_TP2_TOPK_MAX_K * sizeof(MuseTp2TopKEntry), hipDeviceMallocFinegrained));
                    ARKUNA_HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&d_tk_flags[s]), size_t(MAX_TB) * sizeof(uint64_t), hipDeviceMallocFinegrained));
                    ARKUNA_HIP_CHECK(hipMemset(d_tk_flags[s], 0, size_t(MAX_TB) * sizeof(uint64_t)));
                }
                ARKUNA_HIP_CHECK(hipMalloc(&d_tfull0, size_t(MAX_TB) * V_FULL * sizeof(float)));
                ARKUNA_HIP_CHECK(hipMalloc(&d_draft0, size_t(MAX_TB) * sizeof(int32_t)));
                ARKUNA_HIP_CHECK(hipMalloc(&d_acc0, size_t(MAX_TB) * sizeof(int32_t)));
                ARKUNA_HIP_CHECK(hipMalloc(&d_mat0, sizeof(int32_t)));
                ARKUNA_HIP_CHECK(hipMalloc(&d_ref_acc, size_t(MAX_TB) * sizeof(int32_t)));
                ARKUNA_HIP_CHECK(hipMalloc(&d_ref_mat, sizeof(int32_t)));
                for (int g = 0; g < 2; ++g) {
                    ARKUNA_HIP_CHECK(hipSetDevice(g));
                    ARKUNA_HIP_CHECK(hipMemset(d_seq[g], 0, sizeof(uint64_t)));
                }
                MuseTp2TopKP2PDesc tkp2p[2]{};
                for (int g = 0; g < 2; ++g) {
                    tkp2p[g].rank0_inbox[0] = d_tk_inbox[0];
                    tkp2p[g].rank0_inbox[1] = d_tk_inbox[1];
                    tkp2p[g].rank0_flags[0] = d_tk_flags[0];
                    tkp2p[g].rank0_flags[1] = d_tk_flags[1];
                    tkp2p[g].d_seq_base = d_seq[g];
                }

                const int bs[4] = {1, 6, 8, 16};
                int mismatches = 0;
                for (int B : bs) {
                    std::vector<float> h_l0(size_t(B) * V_HALF), h_l1(size_t(B) * V_HALF), h_lf(size_t(B) * V_FULL);
                    for (int b = 0; b < B; ++b) {
                        for (int c = 0; c < V_HALF; ++c) {
                            h_l0[size_t(b) * V_HALF + c] = nd(rng) * 3.5f;
                            h_l1[size_t(b) * V_HALF + c] = nd(rng) * 3.5f;
                        }
                        // Plant distinct peaks across both halves to exercise cross-rank merge
                        const int peak0 = (b * 131 + 17) % V_HALF;
                        const int peak1 = (b * 197 + 53) % V_HALF;
                        h_l0[size_t(b) * V_HALF + peak0] = 10.0f + float(b % 2) * 0.5f;
                        h_l1[size_t(b) * V_HALF + peak1] = 10.0f + float((b + 1) % 2) * 0.5f;
                        std::memcpy(h_lf.data() + size_t(b) * V_FULL, h_l0.data() + size_t(b) * V_HALF, V_HALF * 4);
                        std::memcpy(h_lf.data() + size_t(b) * V_FULL + V_HALF, h_l1.data() + size_t(b) * V_HALF, V_HALF * 4);
                    }
                    std::vector<int32_t> h_draft(std::max(1, B - 1));
                    for (size_t j = 0; j < h_draft.size(); ++j) {
                        h_draft[j] = ((j % 2 == 0) ? ((int(j) * 131 + 17) % V_HALF) : (V_HALF + (int(j) * 197 + 53) % V_HALF));
                    }
                    ARKUNA_HIP_CHECK(hipSetDevice(0));
                    ARKUNA_HIP_CHECK(hipMemcpy(d_tlhalf[0], h_l0.data(), h_l0.size() * 4, hipMemcpyHostToDevice));
                    ARKUNA_HIP_CHECK(hipMemcpy(d_tfull0, h_lf.data(), h_lf.size() * 4, hipMemcpyHostToDevice));
                    ARKUNA_HIP_CHECK(hipMemcpy(d_draft0, h_draft.data(), h_draft.size() * 4, hipMemcpyHostToDevice));
                    launch_muse_logit_softcap_inplace(d_tfull0, int64_t(B) * V_FULL, cfg::OUTPUT_MULTIPLIER, cfg::FINAL_LOGIT_SOFTCAPPING, st[0]);
                    ARKUNA_HIP_CHECK(hipStreamSynchronize(st[0]));
                    ARKUNA_HIP_CHECK(hipSetDevice(1));
                    ARKUNA_HIP_CHECK(hipMemcpy(d_tlhalf[1], h_l1.data(), h_l1.size() * 4, hipMemcpyHostToDevice));
                    ARKUNA_HIP_CHECK(hipStreamSynchronize(st[1]));

                    for (int mode = 0; mode < 2; ++mode) {
                        arkuna::runtime::SamplingConfig sc{};
                        if (mode == 0) {
                            sc.temperature = 0.0f;
                        } else {
                            sc.temperature = 0.7f;
                            sc.top_k = 40;
                            sc.top_p = 0.95f;
                        }
                        const int32_t K = sc.is_greedy() ? 1 : sc.top_k;
                        const uint64_t seed = 0x123456789ABCDEF0ULL + uint64_t(B * 17 + mode);
                        const int32_t D = B - 1;

                        // Single-GPU reference
                        ARKUNA_HIP_CHECK(hipSetDevice(0));
                        if (D == 0) {
                            launch_sample_single_f32(d_tfull0, V_FULL, sc, seed, d_ref_acc, nullptr, st[0]);
                        } else {
                            launch_rejection_sample_batch_f32(d_tfull0, d_draft0, nullptr, V_FULL, D, sc, seed, d_ref_acc, d_ref_mat, st[0]);
                        }
                        ARKUNA_HIP_CHECK(hipStreamSynchronize(st[0]));

                        // Distributed TP=2 Top-K + sample
                        std::atomic<int> ready{0};
                        auto run_tk = [&](int g) {
                            ARKUNA_HIP_CHECK(hipSetDevice(g));
                            ready.fetch_add(1);
                            while (ready.load() < 2) {}
                            if (g == 0) {
                                launch_muse_tp2_local_topk_stage1(
                                    d_tlhalf[0], d_chunks[0], V_HALF, 0, B, K,
                                    cfg::OUTPUT_MULTIPLIER, cfg::FINAL_LOGIT_SOFTCAPPING, st[0]);
                                launch_muse_tp2_rank0_merge_wait_topk(
                                    d_chunks[0], d_merged0, tkp2p[0], 1ULL, B, K, st[0]);
                                launch_muse_tp2_sample_from_merged_topk(
                                    d_merged0, (D > 0 ? d_draft0 : nullptr), nullptr, D, K, sc, seed,
                                    d_acc0, (D > 0 ? d_mat0 : nullptr), nullptr, st[0]);
                            } else {
                                launch_muse_tp2_local_topk_stage1(
                                    d_tlhalf[1], d_chunks[1], V_HALF, V_HALF, B, K,
                                    cfg::OUTPUT_MULTIPLIER, cfg::FINAL_LOGIT_SOFTCAPPING, st[1]);
                                launch_muse_tp2_rank1_merge_send_topk(
                                    d_chunks[1], tkp2p[1], 1ULL, B, K, st[1]);
                            }
                            launch_muse_tp2_bump_seq(d_seq[g], 1ULL, st[g]);
                            ARKUNA_HIP_CHECK(hipStreamSynchronize(st[g]));
                        };
                        std::thread t0(run_tk, 0), t1(run_tk, 1);
                        t0.join(); t1.join();

                        ARKUNA_HIP_CHECK(hipSetDevice(0));
                        int32_t m_got = 0, m_ref = 0;
                        std::vector<int32_t> a_got(B), a_ref(B);
                        ARKUNA_HIP_CHECK(hipMemcpy(a_got.data(), d_acc0, B * 4, hipMemcpyDeviceToHost));
                        ARKUNA_HIP_CHECK(hipMemcpy(a_ref.data(), d_ref_acc, B * 4, hipMemcpyDeviceToHost));
                        if (D > 0) {
                            ARKUNA_HIP_CHECK(hipMemcpy(&m_got, d_mat0, 4, hipMemcpyDeviceToHost));
                            ARKUNA_HIP_CHECK(hipMemcpy(&m_ref, d_ref_mat, 4, hipMemcpyDeviceToHost));
                        }
                        if (m_got != m_ref) ++mismatches;
                        const int n_chk = (D == 0) ? 1 : (m_ref + 1);
                        for (int j = 0; j < n_chk; ++j) {
                            if (a_got[j] != a_ref[j]) ++mismatches;
                        }
                    }
                }
                std::printf("  [10c] tp2_dist_topk_sample (B=1,6,8,16; greedy+stoch): mismatches=%d\n", mismatches);
                if (mismatches != 0) return 1;

                for (int g = 0; g < 2; ++g) {
                    ARKUNA_HIP_CHECK(hipSetDevice(g));
                    ARKUNA_HIP_CHECK(hipFree(d_chunks[g]));
                    ARKUNA_HIP_CHECK(hipFree(d_tlhalf[g]));
                }
                ARKUNA_HIP_CHECK(hipSetDevice(0));
                ARKUNA_HIP_CHECK(hipFree(d_merged0));
                for (int s = 0; s < 2; ++s) {
                    ARKUNA_HIP_CHECK(hipFree(d_tk_inbox[s]));
                    ARKUNA_HIP_CHECK(hipFree(d_tk_flags[s]));
                }
                ARKUNA_HIP_CHECK(hipFree(d_tfull0));
                ARKUNA_HIP_CHECK(hipFree(d_draft0));
                ARKUNA_HIP_CHECK(hipFree(d_acc0));
                ARKUNA_HIP_CHECK(hipFree(d_mat0));
                ARKUNA_HIP_CHECK(hipFree(d_ref_acc));
                ARKUNA_HIP_CHECK(hipFree(d_ref_mat));
            }

            for (int g = 0; g < 2; ++g) {
                ARKUNA_HIP_CHECK(hipSetDevice(g));
                for (int s = 0; s < 2; ++s) {
                    ARKUNA_HIP_CHECK(hipFree(inbox[g][s]));
                    ARKUNA_HIP_CHECK(hipFree(flags[g][s]));
                    ARKUNA_HIP_CHECK(hipFree(pos_in[g][s]));
                }
                ARKUNA_HIP_CHECK(hipFree(d_seq[g]));
                ARKUNA_HIP_CHECK(hipFree(d_res[g]));
                ARKUNA_HIP_CHECK(hipFree(d_in[g]));
                ARKUNA_HIP_CHECK(hipFree(d_post_w[g]));
                ARKUNA_HIP_CHECK(hipFree(d_pre_w[g]));
                ARKUNA_HIP_CHECK(hipFree(d_q8[g]));
                ARKUNA_HIP_CHECK(hipFree(d_lhalf[g]));
                ARKUNA_HIP_CHECK(hipStreamDestroy(st[g]));
            }
            ARKUNA_HIP_CHECK(hipSetDevice(0));
            ARKUNA_HIP_CHECK(hipFree(d_tap0)); ARKUNA_HIP_CHECK(hipFree(d_tok0));
            ARKUNA_HIP_CHECK(hipFree(d_pos0_src)); ARKUNA_HIP_CHECK(hipFree(d_emb0));
            ARKUNA_HIP_CHECK(hipFree(d_lfull0)); ARKUNA_HIP_CHECK(hipFree(d_lflags0));
            ARKUNA_HIP_CHECK(hipSetDevice(1));
            ARKUNA_HIP_CHECK(hipFree(d_pos0_dst1));
        } else {
            std::printf("  [10] SKIPPED (need 2 >=16GiB peer-accessible GPUs)\n");
        }
    }

    // 11. Test Split-K FP16-WMMA Full-Attention Prefill (B = 32, 128, 256 at pos0 = 4113, both Q8 & FP8)
    {
        ARKUNA_HIP_CHECK(hipSetDevice(dev));
        constexpr int32_t NQ = 16, NKV = 1, HD = 128, POS0 = 4113, MAX_B = 256, CAP = POS0 + MAX_B + 16;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
        std::vector<float> h_q(static_cast<size_t>(MAX_B) * NQ * HD);
        std::vector<float> h_g(static_cast<size_t>(MAX_B) * NQ * HD);
        std::vector<__half> h_kc(static_cast<size_t>(CAP) * NKV * HD);
        std::vector<__half> h_vc(static_cast<size_t>(CAP) * NKV * HD);
        for (auto& v : h_q) v = nd(rng) * 0.5f;
        for (auto& v : h_g) v = nd(rng);
        for (auto& v : h_kc) v = __float2half(nd(rng) * 0.4f);
        for (auto& v : h_vc) v = __float2half(nd(rng) * 0.4f);

        float *d_q = nullptr, *d_g = nullptr, *d_split_o = nullptr;
        float2* d_split_ml = nullptr;
        __half *d_kc = nullptr, *d_vc = nullptr;
        BlockQ8 *d_ref = nullptr, *d_got = nullptr;
        int32_t* d_pos0 = nullptr;
        ARKUNA_HIP_CHECK(hipMalloc(&d_q, h_q.size() * sizeof(float)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_g, h_g.size() * sizeof(float)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_kc, h_kc.size() * sizeof(__half)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_vc, h_vc.size() * sizeof(__half)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_split_o, static_cast<size_t>(MAX_B) * NQ * 4 * HD * sizeof(float)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_split_ml, static_cast<size_t>(MAX_B) * NQ * 32 * sizeof(float2)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_ref, static_cast<size_t>(MAX_B) * (NQ * 4) * sizeof(BlockQ8)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_got, static_cast<size_t>(MAX_B) * (NQ * 4) * sizeof(BlockQ8)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_pos0, sizeof(int32_t)));
        ARKUNA_HIP_CHECK(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(d_g, h_g.data(), h_g.size() * sizeof(float), hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(d_kc, h_kc.data(), h_kc.size() * sizeof(__half), hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(d_vc, h_vc.data(), h_vc.size() * sizeof(__half), hipMemcpyHostToDevice));
        const int32_t p0_val = POS0;
        ARKUNA_HIP_CHECK(hipMemcpy(d_pos0, &p0_val, sizeof(int32_t), hipMemcpyHostToDevice));

        auto fp8_to_f32 = [](uint8_t b) -> float {
            uint32_t s = (b >> 7) & 1u, e = (b >> 3) & 0xFu, m = b & 7u;
            if (e == 15u && m == 7u) return 0.0f;
            float v = (e == 0u) ? (static_cast<float>(m) * (1.0f / 512.0f)) : std::ldexp(1.0f + m * 0.125f, static_cast<int>(e) - 7);
            return s ? -v : v;
        };

        for (int32_t B : {32, 128, 256}) {
            for (bool fp8 : {false, true}) {
                launch_muse_gqa_gated_q8_batch_dev(
                    d_q, d_kc, d_vc, d_g, d_ref, d_pos0, NQ, NKV, HD, CAP, 2048, false, attn_scale, B, nullptr, fp8, nullptr, nullptr);
                launch_muse_gqa_gated_q8_batch_dev(
                    d_q, d_kc, d_vc, d_g, d_got, d_pos0, NQ, NKV, HD, CAP, 2048, false, attn_scale, B, nullptr, fp8, d_split_o, d_split_ml);
                ARKUNA_HIP_CHECK(hipDeviceSynchronize());

                const size_t n_blks = static_cast<size_t>(B) * (NQ * 4);
                std::vector<BlockQ8> hr(n_blks), hg(n_blks);
                ARKUNA_HIP_CHECK(hipMemcpy(hr.data(), d_ref, n_blks * sizeof(BlockQ8), hipMemcpyDeviceToHost));
                ARKUNA_HIP_CHECK(hipMemcpy(hg.data(), d_got, n_blks * sizeof(BlockQ8), hipMemcpyDeviceToHost));
                float max_err = 0.0f;
                for (size_t bi = 0; bi < n_blks; ++bi) {
                    for (int j = 0; j < 32; ++j) {
                        const float vr = fp8
                            ? (fp8_to_f32(reinterpret_cast<const uint8_t*>(hr[bi].qs)[j]) * hr[bi].d)
                            : (static_cast<float>(hr[bi].qs[j]) * hr[bi].d);
                        const float vg = fp8
                            ? (fp8_to_f32(reinterpret_cast<const uint8_t*>(hg[bi].qs)[j]) * hg[bi].d)
                            : (static_cast<float>(hg[bi].qs[j]) * hg[bi].d);
                        max_err = std::max(max_err, std::fabs(vr - vg));
                    }
                }
                std::printf("  [11] wmma_prefill_splitk (B=%3d, pos0=%d, fp8=%d): max_err=%.3e\n",
                            B, POS0, fp8 ? 1 : 0, max_err);
                if (max_err > 5e-3f) return 1;
            }
        }
        ARKUNA_HIP_CHECK(hipFree(d_q)); ARKUNA_HIP_CHECK(hipFree(d_g));
        ARKUNA_HIP_CHECK(hipFree(d_kc)); ARKUNA_HIP_CHECK(hipFree(d_vc));
        ARKUNA_HIP_CHECK(hipFree(d_split_o)); ARKUNA_HIP_CHECK(hipFree(d_split_ml));
        ARKUNA_HIP_CHECK(hipFree(d_ref)); ARKUNA_HIP_CHECK(hipFree(d_got));
        ARKUNA_HIP_CHECK(hipFree(d_pos0));
    }

    // 12. Test Native FP8 E4M3FN Full-Attention KV Store + Split-K Decode (B=1, 8) + WMMA Prefill (B=32, 128)
    {
        int n_dev12 = 0;
        ARKUNA_HIP_CHECK(hipGetDeviceCount(&n_dev12));
        ARKUNA_HIP_CHECK(hipSetDevice(n_dev12 > 1 ? 1 : 0));
        constexpr int32_t NQ = 16, NKV = 1, HD = 128, CAP = 256, PRE_B = 128;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
        std::vector<float> h_q(static_cast<size_t>(CAP) * NQ * HD);
        std::vector<float> h_k(static_cast<size_t>(CAP) * NKV * HD);
        std::vector<float> h_v(static_cast<size_t>(CAP) * NKV * HD);
        std::vector<float> h_g(static_cast<size_t>(CAP) * NQ * HD);
        for (auto& x : h_q) x = nd(rng) * 0.5f;
        for (auto& x : h_k) x = nd(rng) * 0.5f;
        for (auto& x : h_v) x = nd(rng) * 0.5f;
        for (auto& x : h_g) x = nd(rng);

        float *d_q16 = nullptr, *d_q8 = nullptr, *d_k = nullptr, *d_v = nullptr, *d_g = nullptr, *d_so = nullptr;
        float2 *d_sml = nullptr, *d_scf8 = nullptr;
        __half *d_kc16 = nullptr, *d_vc16 = nullptr;
        uint8_t *d_kcf8 = nullptr, *d_vcf8 = nullptr;
        BlockQ8 *d_out16 = nullptr, *d_outf8 = nullptr, *d_outf8_ref = nullptr;
        int32_t* d_pos0 = nullptr;

        ARKUNA_HIP_CHECK(hipMalloc(&d_q16, h_q.size() * sizeof(float)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_q8, h_q.size() * sizeof(float)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_k, h_k.size() * sizeof(float)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_v, h_v.size() * sizeof(float)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_g, h_g.size() * sizeof(float)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_kc16, h_k.size() * sizeof(__half)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_vc16, h_v.size() * sizeof(__half)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_kcf8, h_k.size() * sizeof(uint8_t)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_vcf8, h_v.size() * sizeof(uint8_t)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_scf8, static_cast<size_t>(CAP) * NKV * sizeof(float2)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_so, static_cast<size_t>(PRE_B) * NQ * 128 * HD * sizeof(float)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_sml, static_cast<size_t>(PRE_B) * NQ * 128 * sizeof(float2)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_out16, static_cast<size_t>(PRE_B) * (NQ * 4) * sizeof(BlockQ8)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_outf8, static_cast<size_t>(PRE_B) * (NQ * 4) * sizeof(BlockQ8)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_outf8_ref, static_cast<size_t>(PRE_B) * (NQ * 4) * sizeof(BlockQ8)));
        ARKUNA_HIP_CHECK(hipMalloc(&d_pos0, sizeof(int32_t)));

        ARKUNA_HIP_CHECK(hipMemcpy(d_q16, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(d_q8, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), hipMemcpyHostToDevice));
        ARKUNA_HIP_CHECK(hipMemcpy(d_g, h_g.data(), h_g.size() * sizeof(float), hipMemcpyHostToDevice));

        // 12a. Prefill B=128 at pos0=0
        int32_t p0 = 0;
        ARKUNA_HIP_CHECK(hipMemcpy(d_pos0, &p0, sizeof(int32_t), hipMemcpyHostToDevice));
        launch_muse_qk_norm_rope_kv_store_batch_dev(
            d_q16, d_k, d_v, d_kc16, d_vc16, d_pos0, NQ, NKV, HD, CAP, false, false, 500000.0f, 3.87f, 1e-5f, PRE_B);
        launch_muse_gqa_gated_q8_batch_dev(
            d_q16, d_kc16, d_vc16, d_g, d_out16, d_pos0, NQ, NKV, HD, CAP, 2048, false, attn_scale, PRE_B, nullptr, false, d_so, d_sml);

        launch_muse_qk_norm_rope_kv_store_fp8_batch_dev(
            d_q8, d_k, d_v, d_kcf8, d_vcf8, d_scf8, d_pos0, NQ, NKV, HD, CAP, false, false, 500000.0f, 3.87f, 1e-5f, PRE_B);
        // Scalar FP8-KV reference (d_split_o = nullptr)
        launch_muse_gqa_gated_q8_fp8kv_batch_dev(
            d_q8, d_kcf8, d_vcf8, d_scf8, d_g, d_outf8_ref, d_pos0, NQ, NKV, HD, CAP, attn_scale, PRE_B, nullptr, false, nullptr, nullptr);
        // WMMA Split-K FP8-KV
        launch_muse_gqa_gated_q8_fp8kv_batch_dev(
            d_q8, d_kcf8, d_vcf8, d_scf8, d_g, d_outf8, d_pos0, NQ, NKV, HD, CAP, attn_scale, PRE_B, nullptr, false, d_so, d_sml);
        ARKUNA_HIP_CHECK(hipDeviceSynchronize());

        auto q8_compare = [&](const BlockQ8* da, const BlockQ8* db, int32_t B_cnt, float& out_max, double& out_sqnr) {
            const size_t nb = static_cast<size_t>(B_cnt) * NQ * 4;
            std::vector<BlockQ8> r(nb), g(nb);
            ARKUNA_HIP_CHECK(hipMemcpy(r.data(), da, nb * sizeof(BlockQ8), hipMemcpyDeviceToHost));
            ARKUNA_HIP_CHECK(hipMemcpy(g.data(), db, nb * sizeof(BlockQ8), hipMemcpyDeviceToHost));
            float mx = 0.0f;
            double sig = 0.0, err = 0.0;
            for (size_t i = 0; i < nb; ++i) {
                for (int j = 0; j < 32; ++j) {
                    const float vr = r[i].d * r[i].qs[j];
                    const float vg = g[i].d * g[i].qs[j];
                    const float d = std::fabs(vr - vg);
                    mx = std::max(mx, d);
                    sig += static_cast<double>(vr) * vr;
                    err += static_cast<double>(d) * d;
                }
            }
            out_max = mx;
            out_sqnr = (err > 0.0) ? (10.0 * std::log10(sig / err)) : 999.0;
        };
        float err_wmma_vs_scalar = 0.0f, err_pre = 0.0f;
        double sqnr_wmma_vs_scalar = 0.0, sqnr_pre = 0.0;
        q8_compare(d_outf8_ref, d_outf8, PRE_B, err_wmma_vs_scalar, sqnr_wmma_vs_scalar);
        q8_compare(d_out16, d_outf8, PRE_B, err_pre, sqnr_pre);
        std::printf("  [12a] muse_fp8kv_wmma_prefill (B=%d): vs_scalar_err=%.3e (SQNR=%.1f dB) | vs_fp16kv_err=%.3e (SQNR=%.2f dB)\n",
                    PRE_B, err_wmma_vs_scalar, sqnr_wmma_vs_scalar, err_pre, sqnr_pre);
        if (err_wmma_vs_scalar > 6e-3f || sqnr_wmma_vs_scalar < 45.0 || sqnr_pre < 23.5) return 1;

        // 12b. Split-K Verify B=8 at pos0=128
        p0 = PRE_B;
        ARKUNA_HIP_CHECK(hipMemcpy(d_pos0, &p0, sizeof(int32_t), hipMemcpyHostToDevice));
        launch_muse_gqa16_splitk_decode_gated_q8_batch_dev(
            d_q16 + static_cast<size_t>(PRE_B) * NQ * HD,
            d_k + static_cast<size_t>(PRE_B) * NKV * HD,
            d_v + static_cast<size_t>(PRE_B) * NKV * HD,
            d_kc16, d_vc16,
            d_g + static_cast<size_t>(PRE_B) * NQ * HD,
            d_out16, d_so, d_sml, d_pos0, NQ, NKV, HD, CAP, 500000.0f, 3.87f, 1e-5f, attn_scale, 8);
        launch_muse_gqa16_splitk_decode_gated_q8_fp8kv_batch_dev(
            d_q8 + static_cast<size_t>(PRE_B) * NQ * HD,
            d_k + static_cast<size_t>(PRE_B) * NKV * HD,
            d_v + static_cast<size_t>(PRE_B) * NKV * HD,
            d_kcf8, d_vcf8, d_scf8,
            d_g + static_cast<size_t>(PRE_B) * NQ * HD,
            d_outf8, d_so, d_sml, d_pos0, NQ, NKV, HD, CAP, 500000.0f, 3.87f, 1e-5f, attn_scale, 8);
        launch_muse_gqa_gated_q8_fp8kv_batch_dev(
            d_q8 + static_cast<size_t>(PRE_B) * NQ * HD,
            d_kcf8, d_vcf8, d_scf8,
            d_g + static_cast<size_t>(PRE_B) * NQ * HD,
            d_outf8_ref, d_pos0, NQ, NKV, HD, CAP, attn_scale, 8, nullptr, false, nullptr, nullptr);
        ARKUNA_HIP_CHECK(hipDeviceSynchronize());

        float err_dec_vs_scalar = 0.0f, err_dec = 0.0f;
        double sqnr_dec_vs_scalar = 0.0, sqnr_dec = 0.0;
        q8_compare(d_outf8_ref, d_outf8, 8, err_dec_vs_scalar, sqnr_dec_vs_scalar);
        q8_compare(d_out16, d_outf8, 8, err_dec, sqnr_dec);
        std::printf("  [12b] muse_fp8kv_gqa16_splitk (B=8 @ pos=128..135): vs_scalar_err=%.3e (SQNR=%.1f dB) | vs_fp16kv_err=%.3e (SQNR=%.2f dB)\n",
                    err_dec_vs_scalar, sqnr_dec_vs_scalar, err_dec, sqnr_dec);
        if (err_dec_vs_scalar > 1e-5f || sqnr_dec_vs_scalar < 100.0 || sqnr_dec < 23.5) return 1;

        ARKUNA_HIP_CHECK(hipFree(d_q16)); ARKUNA_HIP_CHECK(hipFree(d_q8));
        ARKUNA_HIP_CHECK(hipFree(d_k)); ARKUNA_HIP_CHECK(hipFree(d_v)); ARKUNA_HIP_CHECK(hipFree(d_g));
        ARKUNA_HIP_CHECK(hipFree(d_kc16)); ARKUNA_HIP_CHECK(hipFree(d_vc16));
        ARKUNA_HIP_CHECK(hipFree(d_kcf8)); ARKUNA_HIP_CHECK(hipFree(d_vcf8)); ARKUNA_HIP_CHECK(hipFree(d_scf8));
        ARKUNA_HIP_CHECK(hipFree(d_so)); ARKUNA_HIP_CHECK(hipFree(d_sml));
        ARKUNA_HIP_CHECK(hipFree(d_out16)); ARKUNA_HIP_CHECK(hipFree(d_outf8)); ARKUNA_HIP_CHECK(hipFree(d_outf8_ref));
        ARKUNA_HIP_CHECK(hipFree(d_pos0));
    }

    // 13. Phase Q2: FWHT128 Fused Epilogues + Single-Stream Arkuna3BitPlane (G128 & G32) + GPU-1 Microbench
    {
        ARKUNA_HIP_CHECK(hipSetDevice(dev));
        auto cpu_fwht128_inplace = [](float* x, int32_t dim) {
            constexpr float kScale = 0.08838834764831845f; // 1 / sqrt(128)
            for (int32_t base = 0; base < dim; base += 128) {
                float* v = x + base;
                for (int h = 1; h < 128; h <<= 1) {
                    for (int i = 0; i < 128; i += (h << 1)) {
                        for (int j = i; j < i + h; ++j) {
                            const float a = v[j];
                            const float b = v[j + h];
                            v[j]     = a + b;
                            v[j + h] = a - b;
                        }
                    }
                }
                for (int i = 0; i < 128; ++i) v[i] *= kScale;
            }
        };
        auto fp8_to_f32 = [](uint8_t b) -> float {
            uint32_t s = (b >> 7) & 1u, e = (b >> 3) & 0xFu, m = b & 7u;
            if (e == 15u && m == 7u) return 0.0f;
            float v = (e == 0u) ? (static_cast<float>(m) * (1.0f / 512.0f)) : std::ldexp(1.0f + m * 0.125f, static_cast<int>(e) - 7);
            return s ? -v : v;
        };
        auto dequant_act = [&](const std::vector<BlockQ8>& blks, bool is_fp8) {
            std::vector<float> out(blks.size() * 32);
            for (size_t i = 0; i < blks.size(); ++i) {
                for (int j = 0; j < 32; ++j) {
                    out[i * 32 + j] = is_fp8
                        ? (fp8_to_f32(reinterpret_cast<const uint8_t*>(blks[i].qs)[j]) * blks[i].d)
                        : (static_cast<float>(blks[i].qs[j]) * blks[i].d);
                }
            }
            return out;
        };
        auto ue4m3_f32 = [](uint8_t x) -> float {
            if (x > 0x7eu) return 0.0f;
            uint32_t exp = (x >> 3) & 0xFu;
            uint32_t man = x & 0x7u;
            if (exp == 0u) return static_cast<float>(man) * (1.0f / 1024.0f);
            uint32_t bits = ((exp + 119u) << 23) | (man << 20);
            float f; std::memcpy(&f, &bits, 4); return f;
        };

        // [13a] FWHT128 Fused Epilogues: centered_rmsnorm, post_norm_add_pre_norm, swiglu, and TP=2 P2P AllReduce
        {
            const int32_t H = 6656, I = 9984, B = 2;
            std::vector<float> hx(B * H), hin(B * H), hpw(H), hnw(H), hg(B * I), hu(B * I);
            for (auto& v : hx) v = nd(rng);
            for (auto& v : hin) v = nd(rng);
            for (auto& v : hpw) v = nd(rng) * 0.2f;
            for (auto& v : hnw) v = nd(rng) * 0.2f;
            for (auto& v : hg) v = nd(rng);
            for (auto& v : hu) v = nd(rng);

            std::vector<float> ref_cnorm(B * H), ref_res = hx, ref_pnorm(B * H), ref_swi(B * I);
            for (int b = 0; b < B; ++b) {
                double ss = 0.0;
                for (int i = 0; i < H; ++i) ss += double(hx[b * H + i]) * hx[b * H + i];
                float inv = 1.0f / std::sqrt(float(ss / H) + cfg::RMS_NORM_EPS);
                for (int i = 0; i < H; ++i) ref_cnorm[b * H + i] = hx[b * H + i] * inv * (1.0f + hnw[i]);
                cpu_fwht128_inplace(&ref_cnorm[b * H], H);

                double ss1 = 0.0;
                for (int i = 0; i < H; ++i) ss1 += double(hin[b * H + i]) * hin[b * H + i];
                float inv1 = 1.0f / std::sqrt(float(ss1 / H) + cfg::POST_NORM_EPS);
                double ss2 = 0.0;
                for (int i = 0; i < H; ++i) {
                    ref_res[b * H + i] += hin[b * H + i] * inv1 * (1.0f + hpw[i]);
                    ss2 += double(ref_res[b * H + i]) * ref_res[b * H + i];
                }
                float inv2 = 1.0f / std::sqrt(float(ss2 / H) + cfg::RMS_NORM_EPS);
                for (int i = 0; i < H; ++i) ref_pnorm[b * H + i] = ref_res[b * H + i] * inv2 * (1.0f + hnw[i]);
                cpu_fwht128_inplace(&ref_pnorm[b * H], H);

                for (int i = 0; i < I; ++i) {
                    const float g = hg[b * I + i];
                    ref_swi[b * I + i] = (g / (1.0f + std::exp(-g))) * hu[b * I + i];
                }
                cpu_fwht128_inplace(&ref_swi[b * I], I);
            }

            float *dx, *din, *dpw, *dnw, *dg, *du;
            BlockQ8 *dq_h, *dq_i;
            ARKUNA_HIP_CHECK(hipMalloc(&dx, B * H * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&din, B * H * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&dpw, H * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&dnw, H * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&dg, B * I * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&du, B * I * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&dq_h, B * (H / 32) * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&dq_i, B * (I / 32) * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMemcpy(dpw, hpw.data(), H * 4, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dnw, hnw.data(), H * 4, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dg, hg.data(), B * I * 4, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(du, hu.data(), B * I * 4, hipMemcpyHostToDevice));

            for (bool fp8 : {false, true}) {
                const float tol = fp8 ? 0.16f : 0.04f;
                ARKUNA_HIP_CHECK(hipMemcpy(dx, hx.data(), B * H * 4, hipMemcpyHostToDevice));
                launch_muse_centered_rmsnorm_q8_batch(dx, dnw, dq_h, H, cfg::RMS_NORM_EPS, B, nullptr, fp8, true);
                ARKUNA_HIP_CHECK(hipDeviceSynchronize());
                std::vector<BlockQ8> gq_h(B * (H / 32));
                ARKUNA_HIP_CHECK(hipMemcpy(gq_h.data(), dq_h, gq_h.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));
                const float e_cn = max_abs_diff(dequant_act(gq_h, fp8), ref_cnorm);

                ARKUNA_HIP_CHECK(hipMemcpy(dx, hx.data(), B * H * 4, hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(din, hin.data(), B * H * 4, hipMemcpyHostToDevice));
                launch_muse_post_norm_add_pre_norm_q8_batch(
                    dx, din, dpw, dnw, dq_h, H, cfg::POST_NORM_EPS, cfg::RMS_NORM_EPS, B, nullptr, fp8, nullptr, true);
                ARKUNA_HIP_CHECK(hipDeviceSynchronize());
                ARKUNA_HIP_CHECK(hipMemcpy(gq_h.data(), dq_h, gq_h.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));
                const float e_pn = max_abs_diff(dequant_act(gq_h, fp8), ref_pnorm);

                launch_muse_swiglu_q8_batch(dg, du, dq_i, I, B, nullptr, fp8, true);
                ARKUNA_HIP_CHECK(hipDeviceSynchronize());
                std::vector<BlockQ8> gq_i(B * (I / 32));
                ARKUNA_HIP_CHECK(hipMemcpy(gq_i.data(), dq_i, gq_i.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));
                const float e_sw = max_abs_diff(dequant_act(gq_i, fp8), ref_swi);

                std::printf("  [13a] fwht128_epilogues (fp8=%d): cnorm=%.3e pnorm=%.3e swiglu=%.3e\n",
                            fp8 ? 1 : 0, e_cn, e_pn, e_sw);
                if (e_cn > tol || e_pn > tol || e_sw > tol) return 1;
            }
            ARKUNA_HIP_CHECK(hipFree(dx)); ARKUNA_HIP_CHECK(hipFree(din));
            ARKUNA_HIP_CHECK(hipFree(dpw)); ARKUNA_HIP_CHECK(hipFree(dnw));
            ARKUNA_HIP_CHECK(hipFree(dg)); ARKUNA_HIP_CHECK(hipFree(du));
            ARKUNA_HIP_CHECK(hipFree(dq_h)); ARKUNA_HIP_CHECK(hipFree(dq_i));

            // Test TP=2 P2P AllReduce + wave_half16x8_fwht128_inplace (dim=6656) if 2 peer GPUs exist
            int can01 = 0, can10 = 0;
            if (n_devs_init >= 2) {
                ARKUNA_HIP_CHECK(hipDeviceCanAccessPeer(&can01, 0, 1));
                ARKUNA_HIP_CHECK(hipDeviceCanAccessPeer(&can10, 1, 0));
            }
            if (can01 && can10) {
                std::vector<float> hin0(B * H), hin1(B * H);
                for (size_t i = 0; i < hin.size(); ++i) {
                    hin0[i] = 0.6f * hin[i] + 0.1f;
                    hin1[i] = 0.4f * hin[i] - 0.1f; // hin0 + hin1 == hin!
                }
                void* inbox[2][2]{};
                uint64_t* flags[2][2]{};
                uint64_t* d_seq[2]{};
                float *d_res2[2]{}, *d_in2[2]{}, *d_pw2[2]{}, *d_nw2[2]{};
                BlockQ8* d_q82[2]{};
                hipStream_t st2[2]{};
                for (int g = 0; g < 2; ++g) {
                    ARKUNA_HIP_CHECK(hipSetDevice(g));
                    (void)hipDeviceEnablePeerAccess(1 - g, 0);
                    (void)hipGetLastError();
                    ARKUNA_HIP_CHECK(hipStreamCreate(&st2[g]));
                    for (int s = 0; s < 2; ++s) {
                        ARKUNA_HIP_CHECK(hipExtMallocWithFlags(&inbox[g][s], B * H * 4, hipDeviceMallocFinegrained));
                        ARKUNA_HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&flags[g][s]), B * 8, hipDeviceMallocFinegrained));
                        ARKUNA_HIP_CHECK(hipMemset(flags[g][s], 0, B * 8));
                    }
                    ARKUNA_HIP_CHECK(hipMalloc(&d_seq[g], 8));
                    ARKUNA_HIP_CHECK(hipMemset(d_seq[g], 0, 8));
                    ARKUNA_HIP_CHECK(hipMalloc(&d_res2[g], B * H * 4));
                    ARKUNA_HIP_CHECK(hipMalloc(&d_in2[g], B * H * 4));
                    ARKUNA_HIP_CHECK(hipMalloc(&d_pw2[g], H * 4));
                    ARKUNA_HIP_CHECK(hipMalloc(&d_nw2[g], H * 4));
                    ARKUNA_HIP_CHECK(hipMalloc(&d_q82[g], B * (H / 32) * sizeof(BlockQ8)));
                    ARKUNA_HIP_CHECK(hipMemcpy(d_res2[g], hx.data(), B * H * 4, hipMemcpyHostToDevice));
                    ARKUNA_HIP_CHECK(hipMemcpy(d_in2[g], (g == 0 ? hin0 : hin1).data(), B * H * 4, hipMemcpyHostToDevice));
                    ARKUNA_HIP_CHECK(hipMemcpy(d_pw2[g], hpw.data(), H * 4, hipMemcpyHostToDevice));
                    ARKUNA_HIP_CHECK(hipMemcpy(d_nw2[g], hnw.data(), H * 4, hipMemcpyHostToDevice));
                }
                MuseTp2P2PDesc desc[2];
                for (int g = 0; g < 2; ++g) {
                    for (int s = 0; s < 2; ++s) {
                        desc[g].peer_inbox[s] = inbox[1 - g][s];
                        desc[g].peer_flags[s] = flags[1 - g][s];
                        desc[g].my_inbox[s]   = inbox[g][s];
                        desc[g].my_flags[s]   = flags[g][s];
                    }
                    desc[g].d_seq_base = d_seq[g];
                }
                auto run_ar = [&](int g) {
                    ARKUNA_HIP_CHECK(hipSetDevice(g));
                    launch_muse_tp2_allreduce_post_norm_add_pre_norm_q8_batch(
                        d_res2[g], d_in2[g], d_pw2[g], d_nw2[g], d_q82[g], desc[g], 1ULL,
                        H, cfg::POST_NORM_EPS, cfg::RMS_NORM_EPS, B, st2[g], false, nullptr, 0, 0, true);
                    ARKUNA_HIP_CHECK(hipStreamSynchronize(st2[g]));
                };
                std::thread t0(run_ar, 0), t1(run_ar, 1);
                t0.join(); t1.join();

                for (int g = 0; g < 2; ++g) {
                    ARKUNA_HIP_CHECK(hipSetDevice(g));
                    std::vector<BlockQ8> gq(B * (H / 32));
                    ARKUNA_HIP_CHECK(hipMemcpy(gq.data(), d_q82[g], gq.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));
                    const float e_ar = max_abs_diff(dequant_act(gq, false), ref_pnorm);
                    std::printf("  [13a.TP2] rank%d wave_half16x8_fwht128_allreduce: q8_err=%.3e\n", g, e_ar);
                    if (e_ar > 0.04f) return 1;
                    for (int s = 0; s < 2; ++s) {
                        ARKUNA_HIP_CHECK(hipFree(inbox[g][s]));
                        ARKUNA_HIP_CHECK(hipFree(flags[g][s]));
                    }
                    ARKUNA_HIP_CHECK(hipFree(d_seq[g]));
                    ARKUNA_HIP_CHECK(hipFree(d_res2[g])); ARKUNA_HIP_CHECK(hipFree(d_in2[g]));
                    ARKUNA_HIP_CHECK(hipFree(d_pw2[g]));  ARKUNA_HIP_CHECK(hipFree(d_nw2[g]));
                    ARKUNA_HIP_CHECK(hipFree(d_q82[g]));
                    ARKUNA_HIP_CHECK(hipStreamDestroy(st2[g]));
                }
                ARKUNA_HIP_CHECK(hipSetDevice(dev));
            }
        }

        // Helper: unpack single-stream Arkuna3BitPlane SuperTiles on CPU to exact float [M, K]
        auto unpack_3bit_cpu = [&](const std::vector<uint8_t>& buf, int32_t M, int32_t K, bool is_g32) {
            static constexpr float k_cb3[8] = {-13.f, -8.f, -4.f, -1.f, 1.f, 4.f, 8.f, 13.f};
            const size_t tile_b = is_g32 ? ARKUNA_3B_TILE_BYTES_G32 : ARKUNA_3B_TILE_BYTES_G128;
            const int n_tm = M / 16, n_tk = K / 128;
            std::vector<float> w(static_cast<size_t>(M) * K, 0.0f);
            for (int mt = 0; mt < n_tm; ++mt) {
                for (int kt = 0; kt < n_tk; ++kt) {
                    const uint8_t* tp = buf.data() + (static_cast<size_t>(mt) * n_tk + kt) * tile_b;
                    float sc[4][16];
                    if (!is_g32) {
                        for (int r = 0; r < 16; ++r) {
                            __half dh; std::memcpy(&dh, tp + 768 + r * 2, 2);
                            const float d = __half2float(dh);
                            for (int bi = 0; bi < 4; ++bi) sc[bi][r] = d;
                        }
                    } else {
                        for (int bi = 0; bi < 4; ++bi) {
                            for (int r = 0; r < 16; ++r) {
                                sc[bi][r] = ue4m3_f32(tp[768 + bi * 16 + r]);
                            }
                        }
                    }
                    for (int lane = 0; lane < 32; ++lane) {
                        const int sub = lane & 15;
                        const int half = lane >> 4;
                        uint32_t q2[4], q1[2];
                        std::memcpy(q2, tp + lane * 16, 16);
                        std::memcpy(q1, tp + 512 + lane * 8, 8);
                        for (int bi = 0; bi < 4; ++bi) {
                            const uint32_t w2 = q2[bi];
                            const uint32_t w1 = (q1[bi >> 1] >> ((bi & 1) * 4));
                            const float d = sc[bi][sub];
                            float* dst = &w[static_cast<size_t>(mt * 16 + sub) * K + kt * 128 + bi * 32];
                            for (int t = 0; t < 4; ++t) {
                                const uint8_t b2 = static_cast<uint8_t>((w2 >> (t * 8)) & 0xFFu);
                                const uint8_t b1 = static_cast<uint8_t>((w1 >> (t * 8)) & 0x0Fu);
                                const uint8_t c0 = static_cast<uint8_t>((b2 & 3u) | ((b1 & 1u) << 2));
                                const uint8_t c1 = static_cast<uint8_t>(((b2 >> 2) & 3u) | (((b1 >> 1) & 1u) << 2));
                                const uint8_t c2 = static_cast<uint8_t>(((b2 >> 4) & 3u) | (((b1 >> 2) & 1u) << 2));
                                const uint8_t c3 = static_cast<uint8_t>(((b2 >> 6) & 3u) | (((b1 >> 3) & 1u) << 2));
                                dst[half * 8 + t]          = k_cb3[c0] * d;
                                dst[half * 8 + 4 + t]      = k_cb3[c1] * d;
                                dst[16 + half * 8 + t]     = k_cb3[c2] * d;
                                dst[16 + half * 8 + 4 + t] = k_cb3[c3] * d;
                            }
                        }
                    }
                }
            }
            return w;
        };

        // [13b..d] 3-Bit WPERM Q8 DP4A (B=1..5) + INT8 WMMA (B=6..16) + Fused SwiGLU + Tiled FP8 WMMA (B=32..128)
        std::uniform_int_distribution<int> i8_dist(-127, 127);
        std::uniform_int_distribution<int> fp8_dist(0, 120);
        std::uniform_int_distribution<int> bit_dist(0, 1);

        for (bool is_g32 : {false, true}) {
            const int32_t M0 = 128, M1 = 128, K = is_g32 ? 9984 : 6656, nb = K / 32;
            std::vector<float> hw0(static_cast<size_t>(M0) * K), hw1(static_cast<size_t>(M1) * K);
            for (auto& v : hw0) v = nd(rng) * 0.08f;
            for (auto& v : hw1) v = nd(rng) * 0.08f;

            float *df0, *df1;
            uint8_t *dw0, *dw1;
            const size_t b0 = arkuna_3bit_wperm_bytes(M0, K, is_g32);
            const size_t b1 = arkuna_3bit_wperm_bytes(M1, K, is_g32);
            ARKUNA_HIP_CHECK(hipMalloc(&df0, hw0.size() * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&df1, hw1.size() * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&dw0, b0));
            ARKUNA_HIP_CHECK(hipMalloc(&dw1, b1));
            ARKUNA_HIP_CHECK(hipMemcpy(df0, hw0.data(), hw0.size() * 4, hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(df1, hw1.data(), hw1.size() * 4, hipMemcpyHostToDevice));
            launch_quantize_f32_to_3bit_wperm(df0, dw0, M0, K, is_g32, /*apply_fwht128=*/true);
            launch_quantize_f32_to_3bit_wperm(df1, dw1, M1, K, is_g32, /*apply_fwht128=*/true);
            ARKUNA_HIP_CHECK(hipDeviceSynchronize());

            std::vector<uint8_t> h_3b0(b0), h_3b1(b1);
            ARKUNA_HIP_CHECK(hipMemcpy(h_3b0.data(), dw0, b0, hipMemcpyDeviceToHost));
            ARKUNA_HIP_CHECK(hipMemcpy(h_3b1.data(), dw1, b1, hipMemcpyDeviceToHost));
            const auto w0_deq = unpack_3bit_cpu(h_3b0, M0, K, is_g32);
            const auto w1_deq = unpack_3bit_cpu(h_3b1, M1, K, is_g32);

            // Check quantization SQNR vs FWHT128(hw0)
            {
                std::vector<float> hw0_rot = hw0;
                for (int m = 0; m < M0; ++m) cpu_fwht128_inplace(&hw0_rot[static_cast<size_t>(m) * K], K);
                double sp = 0.0, ep = 0.0;
                for (size_t i = 0; i < hw0_rot.size(); ++i) {
                    const double d = static_cast<double>(w0_deq[i]) - hw0_rot[i];
                    sp += static_cast<double>(hw0_rot[i]) * hw0_rot[i];
                    ep += d * d;
                }
                const double sqnr_q = 10.0 * std::log10(sp / ep);
                std::printf("  [13b.%s] quant_3bit+fwht128 (M=%d,K=%d): weight_SQNR=%.2f dB\n",
                            is_g32 ? "G32 " : "G128", M0, K, sqnr_q);
                if (sqnr_q < 13.5) return 1;
            }

            // [13b] Single & Pair GEMV across B = 1, 4, 5, 6, 8, 16
            for (int32_t B : {1, 4, 5, 6, 8, 16}) {
                std::vector<BlockQ8> hx(static_cast<size_t>(B) * nb);
                for (auto& blk : hx) {
                    for (int j = 0; j < 32; ++j) blk.qs[j] = static_cast<int8_t>(i8_dist(rng));
                    blk.d = 0.002f + std::fabs(nd(rng)) * 0.01f;
                }
                std::vector<float> r0(static_cast<size_t>(B) * M0), r1(static_cast<size_t>(B) * M1);
                for (int b = 0; b < B; ++b) {
                    for (int m = 0; m < M0; ++m) {
                        double acc0 = 0.0, acc1 = 0.0;
                        for (int ib = 0; ib < nb; ++ib) {
                            const auto& xb = hx[static_cast<size_t>(b) * nb + ib];
                            double s0 = 0.0, s1 = 0.0;
                            for (int j = 0; j < 32; ++j) {
                                s0 += static_cast<double>(w0_deq[static_cast<size_t>(m) * K + ib * 32 + j]) * xb.qs[j];
                                s1 += static_cast<double>(w1_deq[static_cast<size_t>(m) * K + ib * 32 + j]) * xb.qs[j];
                            }
                            acc0 += s0 * xb.d;
                            acc1 += s1 * xb.d;
                        }
                        r0[static_cast<size_t>(b) * M0 + m] = static_cast<float>(acc0);
                        r1[static_cast<size_t>(b) * M1 + m] = static_cast<float>(acc1);
                    }
                }

                BlockQ8* dx; float *dy0, *dy1;
                ARKUNA_HIP_CHECK(hipMalloc(&dx, hx.size() * sizeof(BlockQ8)));
                ARKUNA_HIP_CHECK(hipMalloc(&dy0, r0.size() * 4));
                ARKUNA_HIP_CHECK(hipMalloc(&dy1, r1.size() * 4));
                ARKUNA_HIP_CHECK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(BlockQ8), hipMemcpyHostToDevice));

                launch_gemv_3bit_wperm_q8_batch(dw0, dx, dy0, M0, K, B, is_g32);
                ARKUNA_HIP_CHECK(hipDeviceSynchronize());
                std::vector<float> g0(r0.size()), g1(r1.size());
                ARKUNA_HIP_CHECK(hipMemcpy(g0.data(), dy0, g0.size() * 4, hipMemcpyDeviceToHost));
                const float e_s = max_abs_diff(g0, r0);

                launch_gemv_3bit_wperm_q8_pair_batch(dw0, dy0, M0, dw1, dy1, M1, dx, K, B, is_g32);
                ARKUNA_HIP_CHECK(hipDeviceSynchronize());
                ARKUNA_HIP_CHECK(hipMemcpy(g0.data(), dy0, g0.size() * 4, hipMemcpyDeviceToHost));
                ARKUNA_HIP_CHECK(hipMemcpy(g1.data(), dy1, g1.size() * 4, hipMemcpyDeviceToHost));
                const float e_p = std::max(max_abs_diff(g0, r0), max_abs_diff(g1, r1));

                // [13c] Fused Gate+Up+SwiGLU+FWHT128+Q8 parity vs unfused pair + swiglu_q8
                float e_f = 0.0f;
                if (B == 1 || B == 4 || B == 5 || B == 6 || B == 8 || B == 16) {
                    BlockQ8 *dq_ref, *dq_fus;
                    const size_t n_ob = static_cast<size_t>(B) * (M0 / 32);
                    ARKUNA_HIP_CHECK(hipMalloc(&dq_ref, n_ob * sizeof(BlockQ8)));
                    ARKUNA_HIP_CHECK(hipMalloc(&dq_fus, n_ob * sizeof(BlockQ8)));
                    launch_muse_swiglu_q8_batch(dy0, dy1, dq_ref, M0, B, nullptr, false, /*rotate_fwht128=*/true);
                    launch_gemv_3bit_wperm_q8_swiglu_q8_batch(dw0, dw1, dx, dq_fus, M0, K, B, is_g32, /*rotate_out_fwht128=*/true);
                    ARKUNA_HIP_CHECK(hipDeviceSynchronize());
                    std::vector<BlockQ8> h_qr(n_ob), h_qf(n_ob);
                    ARKUNA_HIP_CHECK(hipMemcpy(h_qr.data(), dq_ref, n_ob * sizeof(BlockQ8), hipMemcpyDeviceToHost));
                    ARKUNA_HIP_CHECK(hipMemcpy(h_qf.data(), dq_fus, n_ob * sizeof(BlockQ8), hipMemcpyDeviceToHost));
                    e_f = max_abs_diff(dequant_act(h_qr, false), dequant_act(h_qf, false));
                    ARKUNA_HIP_CHECK(hipFree(dq_ref));
                    ARKUNA_HIP_CHECK(hipFree(dq_fus));
                }

                std::printf("  [13b/c.%s B=%2d] 3bit_wperm_q8: single=%.3e pair=%.3e fused_swiglu=%.3e\n",
                            is_g32 ? "G32 " : "G128", B, e_s, e_p, e_f);
                if (e_s > 1e-3f || e_p > 1e-3f || e_f > 2e-3f) return 1;

                ARKUNA_HIP_CHECK(hipFree(dx));
                ARKUNA_HIP_CHECK(hipFree(dy0));
                ARKUNA_HIP_CHECK(hipFree(dy1));
            }

            // [13d] Tiled FP8 WMMA Prefill (B = 32, 64, 128): single & pair
            for (int32_t B : {32, 64, 128}) {
                std::vector<BlockQ8> hx(static_cast<size_t>(B) * nb);
                for (auto& blk : hx) {
                    for (int j = 0; j < 32; ++j) {
                        const uint8_t sgn = bit_dist(rng) ? 0x80u : 0x00u;
                        reinterpret_cast<uint8_t*>(blk.qs)[j] = sgn | static_cast<uint8_t>(fp8_dist(rng) & 0x77);
                    }
                    blk.d = 0.005f + std::fabs(nd(rng)) * 0.01f;
                }
                BlockQ8* dx; float *dy0, *dy1;
                ARKUNA_HIP_CHECK(hipMalloc(&dx, hx.size() * sizeof(BlockQ8)));
                ARKUNA_HIP_CHECK(hipMalloc(&dy0, static_cast<size_t>(B) * M0 * 4));
                ARKUNA_HIP_CHECK(hipMalloc(&dy1, static_cast<size_t>(B) * M1 * 4));
                ARKUNA_HIP_CHECK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(BlockQ8), hipMemcpyHostToDevice));

                launch_gemm_3bit_wperm_fp8_batch(dw0, dx, dy0, M0, K, B, is_g32);
                ARKUNA_HIP_CHECK(hipDeviceSynchronize());
                std::vector<float> gs0(static_cast<size_t>(B) * M0);
                ARKUNA_HIP_CHECK(hipMemcpy(gs0.data(), dy0, gs0.size() * 4, hipMemcpyDeviceToHost));

                launch_gemm_3bit_wperm_fp8_pair_batch(dw0, dy0, M0, dw1, dy1, M1, dx, K, B, is_g32);
                ARKUNA_HIP_CHECK(hipDeviceSynchronize());
                std::vector<float> gp0(static_cast<size_t>(B) * M0), gp1(static_cast<size_t>(B) * M1);
                ARKUNA_HIP_CHECK(hipMemcpy(gp0.data(), dy0, gp0.size() * 4, hipMemcpyDeviceToHost));
                ARKUNA_HIP_CHECK(hipMemcpy(gp1.data(), dy1, gp1.size() * 4, hipMemcpyDeviceToHost));

                double sp = 0.0, ep_s = 0.0, ep_p = 0.0;
                for (int b = 0; b < B; b += 4) {
                    for (int m = 0; m < M0; m += 4) {
                        double a0 = 0.0, a1 = 0.0;
                        for (int ib = 0; ib < nb; ++ib) {
                            const auto& xb = hx[static_cast<size_t>(b) * nb + ib];
                            double s0 = 0.0, s1 = 0.0;
                            for (int j = 0; j < 32; ++j) {
                                const float xv = fp8_to_f32(reinterpret_cast<const uint8_t*>(xb.qs)[j]);
                                s0 += static_cast<double>(w0_deq[static_cast<size_t>(m) * K + ib * 32 + j]) * xv;
                                s1 += static_cast<double>(w1_deq[static_cast<size_t>(m) * K + ib * 32 + j]) * xv;
                            }
                            a0 += s0 * xb.d;
                            a1 += s1 * xb.d;
                        }
                        const size_t idx = static_cast<size_t>(b) * M0 + m;
                        sp += a0 * a0 + a1 * a1;
                        const double ds = static_cast<double>(gs0[idx]) - a0;
                        const double dp0 = static_cast<double>(gp0[idx]) - a0;
                        const double dp1 = static_cast<double>(gp1[idx]) - a1;
                        ep_s += ds * ds;
                        ep_p += dp0 * dp0 + dp1 * dp1;
                    }
                }
                const double sqnr_s = (ep_s > 0.0) ? (10.0 * std::log10((0.5 * sp) / ep_s)) : 160.0;
                const double sqnr_p = (ep_p > 0.0) ? (10.0 * std::log10(sp / ep_p)) : 160.0;
                std::printf("  [13d.%s B=%3d] gemm_3bit_fp8_wmma: single_SQNR=%.1f dB pair_SQNR=%.1f dB\n",
                            is_g32 ? "G32 " : "G128", B, sqnr_s, sqnr_p);
                if (sqnr_s < 100.0 || sqnr_p < 100.0) return 1;

                ARKUNA_HIP_CHECK(hipFree(dx));
                ARKUNA_HIP_CHECK(hipFree(dy0));
                ARKUNA_HIP_CHECK(hipFree(dy1));
            }

            ARKUNA_HIP_CHECK(hipFree(df0)); ARKUNA_HIP_CHECK(hipFree(df1));
            ARKUNA_HIP_CHECK(hipFree(dw0)); ARKUNA_HIP_CHECK(hipFree(dw1));
        }

        // [13e] GPU-1 Microbenchmark on exact TP=2 FFN Shard Shapes (Gate+Up [9984, 6656] + Down [6656, 9984])
        {
            constexpr int32_t H = 6656, I_LOC = 9984, MAX_B = 8, WARMUP = 20, ITERS = 100;
            const size_t fp4_gu_bytes   = static_cast<size_t>(I_LOC) * (H / 32) * sizeof(BlockRoCmFP4Fast);
            const size_t fp4_down_bytes = static_cast<size_t>(H) * (I_LOC / 32) * sizeof(BlockRoCmFP4Fast);
            const size_t b3_gu_bytes    = arkuna_3bit_wperm_bytes(I_LOC, H, /*is_g32=*/false);
            const size_t b3_down_bytes  = arkuna_3bit_wperm_bytes(H, I_LOC, /*is_g32=*/true);

            void *d_fp4_g, *d_fp4_u, *d_fp4_d, *d_b3_g, *d_b3_u, *d_b3_d;
            BlockQ8 *d_xh, *d_xi;
            float *d_yg, *d_yu, *d_yd;
            ARKUNA_HIP_CHECK(hipMalloc(&d_fp4_g, fp4_gu_bytes));
            ARKUNA_HIP_CHECK(hipMalloc(&d_fp4_u, fp4_gu_bytes));
            ARKUNA_HIP_CHECK(hipMalloc(&d_fp4_d, fp4_down_bytes));
            ARKUNA_HIP_CHECK(hipMalloc(&d_b3_g, b3_gu_bytes));
            ARKUNA_HIP_CHECK(hipMalloc(&d_b3_u, b3_gu_bytes));
            ARKUNA_HIP_CHECK(hipMalloc(&d_b3_d, b3_down_bytes));
            ARKUNA_HIP_CHECK(hipMalloc(&d_xh, MAX_B * (H / 32) * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_xi, MAX_B * (I_LOC / 32) * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_yg, MAX_B * I_LOC * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&d_yu, MAX_B * I_LOC * 4));
            ARKUNA_HIP_CHECK(hipMalloc(&d_yd, MAX_B * H * 4));
            ARKUNA_HIP_CHECK(hipMemset(d_fp4_g, 0x33, fp4_gu_bytes));
            ARKUNA_HIP_CHECK(hipMemset(d_fp4_u, 0x33, fp4_gu_bytes));
            ARKUNA_HIP_CHECK(hipMemset(d_fp4_d, 0x33, fp4_down_bytes));
            ARKUNA_HIP_CHECK(hipMemset(d_b3_g, 0x33, b3_gu_bytes));
            ARKUNA_HIP_CHECK(hipMemset(d_b3_u, 0x33, b3_gu_bytes));
            ARKUNA_HIP_CHECK(hipMemset(d_b3_d, 0x33, b3_down_bytes));
            ARKUNA_HIP_CHECK(hipMemset(d_xh, 0x11, MAX_B * (H / 32) * sizeof(BlockQ8)));

            hipEvent_t ev0, ev1;
            ARKUNA_HIP_CHECK(hipEventCreate(&ev0));
            ARKUNA_HIP_CHECK(hipEventCreate(&ev1));
            auto bench_us = [&](auto&& fn) -> double {
                for (int i = 0; i < WARMUP; ++i) fn();
                ARKUNA_HIP_CHECK(hipDeviceSynchronize());
                ARKUNA_HIP_CHECK(hipEventRecord(ev0));
                for (int i = 0; i < ITERS; ++i) fn();
                ARKUNA_HIP_CHECK(hipEventRecord(ev1));
                ARKUNA_HIP_CHECK(hipEventSynchronize(ev1));
                float ms = 0.0f;
                ARKUNA_HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
                return (static_cast<double>(ms) * 1000.0) / ITERS;
            };

            const double fp4_total_mb = static_cast<double>(2 * fp4_gu_bytes + fp4_down_bytes) * 1e-6;
            const double b3_total_mb  = static_cast<double>(2 * b3_gu_bytes + b3_down_bytes) * 1e-6;
            for (int32_t B : {1, 5, 8}) {
                const double us_fp4 = bench_us([&]() {
                    launch_gemv_rocmfp4_wperm_q8_swiglu_q8_batch(d_fp4_g, d_fp4_u, d_xh, d_xi, I_LOC, H, B);
                    launch_gemv_rocmfp4_wperm_q8_batch(d_fp4_d, d_xi, d_yd, H, I_LOC, B);
                });
                const double us_3b_pair = bench_us([&]() {
                    launch_gemv_3bit_wperm_q8_pair_batch(d_b3_g, d_yg, I_LOC, d_b3_u, d_yu, I_LOC, d_xh, H, B, false);
                    launch_muse_swiglu_q8_batch(d_yg, d_yu, d_xi, I_LOC, B, nullptr, false, true);
                    launch_gemv_3bit_wperm_q8_batch(d_b3_d, d_xi, d_yd, H, I_LOC, B, true);
                });
                const double us_3b_fused = bench_us([&]() {
                    launch_gemv_3bit_wperm_q8_swiglu_q8_batch(d_b3_g, d_b3_u, d_xh, d_xi, I_LOC, H, B, false, true);
                    launch_gemv_3bit_wperm_q8_batch(d_b3_d, d_xi, d_yd, H, I_LOC, B, true);
                });
                std::printf("  [13e.B=%d] TP2-FFN-Shard: 4.25bpw_fused=%.1f us (%.0f GB/s) | 3bit_pair=%.1f us (%.0f GB/s, %+.1f%%) | 3bit_fused=%.1f us (%.0f GB/s, %+.1f%%)\n",
                            B,
                            us_fp4, (fp4_total_mb * 1000.0) / us_fp4,
                            us_3b_pair, (b3_total_mb * 1000.0) / us_3b_pair, 100.0 * (us_fp4 / us_3b_pair - 1.0),
                            us_3b_fused, (b3_total_mb * 1000.0) / us_3b_fused, 100.0 * (us_fp4 / us_3b_fused - 1.0));
            }
            ARKUNA_HIP_CHECK(hipEventDestroy(ev0));
            ARKUNA_HIP_CHECK(hipEventDestroy(ev1));
            ARKUNA_HIP_CHECK(hipFree(d_fp4_g)); ARKUNA_HIP_CHECK(hipFree(d_fp4_u)); ARKUNA_HIP_CHECK(hipFree(d_fp4_d));
            ARKUNA_HIP_CHECK(hipFree(d_b3_g));  ARKUNA_HIP_CHECK(hipFree(d_b3_u));  ARKUNA_HIP_CHECK(hipFree(d_b3_d));
            ARKUNA_HIP_CHECK(hipFree(d_xh));    ARKUNA_HIP_CHECK(hipFree(d_xi));
            ARKUNA_HIP_CHECK(hipFree(d_yg));    ARKUNA_HIP_CHECK(hipFree(d_yu));    ARKUNA_HIP_CHECK(hipFree(d_yd));
        }
    }

    // [14] Shared-Prefix Mini-Thought Fork Attention (SWA FP16 + Full FP8 Split-K + Full FP16 Split-K)
    {
        std::printf("\n[14] Shared-Prefix Mini-Thought Fork Attention Parity Tests...\n");
        constexpr int32_t HD = 128;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
        auto dequant_q8 = [](const std::vector<BlockQ8>& blks) {
            std::vector<float> out(blks.size() * 32);
            for (size_t i = 0; i < blks.size(); ++i) {
                for (int j = 0; j < 32; ++j) out[i * 32 + j] = blks[i].d * static_cast<float>(blks[i].qs[j]);
            }
            return out;
        };

        // [14a] SWA Fork Attention (K=4, prefix_len=25, ring cap=24 so prefix wraps, swa_window=16, 4 steps)
        {
            constexpr int32_t NQ = 16, NKV = 1, K = 4, CAP = 24, DCAP = 16, SWA_WIN = 16, PREFIX_LEN = 25, STEPS = 4;
            std::mt19937 rng(1401);
            std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
            const size_t kv_stride = static_cast<size_t>(NKV) * HD;

            // Prefix KV ring buffer (positions 0..24 stored mod 24)
            std::vector<__half> h_k_pref(CAP * kv_stride), h_v_pref(CAP * kv_stride);
            for (size_t i = 0; i < h_k_pref.size(); ++i) {
                h_k_pref[i] = __float2half(dist(rng));
                h_v_pref[i] = __float2half(dist(rng));
            }
            // Generate distinct (q, k, v, gate) for each (step, branch)
            std::vector<std::vector<float>> q_steps(STEPS), k_steps(STEPS), v_steps(STEPS), g_steps(STEPS);
            for (int st = 0; st < STEPS; ++st) {
                q_steps[st].resize(K * NQ * HD);
                k_steps[st].resize(K * kv_stride);
                v_steps[st].resize(K * kv_stride);
                g_steps[st].resize(K * NQ * HD);
                for (float& x : q_steps[st]) x = dist(rng);
                for (float& x : k_steps[st]) x = dist(rng);
                for (float& x : v_steps[st]) x = dist(rng);
                for (float& x : g_steps[st]) x = dist(rng);
            }

            // Reference: run K independent B=1 SWA sequences starting from identical prefix ring buffer
            std::vector<std::vector<BlockQ8>> ref_out(STEPS, std::vector<BlockQ8>(K * NQ * 4));
            __half *dk_ref, *dv_ref;
            float *dq_ref, *dk_in, *dv_in, *dg_in;
            BlockQ8* do_ref;
            int32_t* d_pos;
            ARKUNA_HIP_CHECK(hipMalloc(&dk_ref, h_k_pref.size() * sizeof(__half)));
            ARKUNA_HIP_CHECK(hipMalloc(&dv_ref, h_v_pref.size() * sizeof(__half)));
            ARKUNA_HIP_CHECK(hipMalloc(&dq_ref, NQ * HD * sizeof(float)));
            ARKUNA_HIP_CHECK(hipMalloc(&dk_in, kv_stride * sizeof(float)));
            ARKUNA_HIP_CHECK(hipMalloc(&dv_in, kv_stride * sizeof(float)));
            ARKUNA_HIP_CHECK(hipMalloc(&dg_in, NQ * HD * sizeof(float)));
            ARKUNA_HIP_CHECK(hipMalloc(&do_ref, NQ * 4 * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_pos, sizeof(int32_t)));
            for (int b = 0; b < K; ++b) {
                ARKUNA_HIP_CHECK(hipMemcpy(dk_ref, h_k_pref.data(), h_k_pref.size() * sizeof(__half), hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(dv_ref, h_v_pref.data(), h_v_pref.size() * sizeof(__half), hipMemcpyHostToDevice));
                for (int st = 0; st < STEPS; ++st) {
                    int32_t pos = PREFIX_LEN + st;
                    ARKUNA_HIP_CHECK(hipMemcpy(d_pos, &pos, sizeof(int32_t), hipMemcpyHostToDevice));
                    ARKUNA_HIP_CHECK(hipMemcpy(dq_ref, q_steps[st].data() + b * NQ * HD, NQ * HD * sizeof(float), hipMemcpyHostToDevice));
                    ARKUNA_HIP_CHECK(hipMemcpy(dk_in,  k_steps[st].data() + b * kv_stride, kv_stride * sizeof(float), hipMemcpyHostToDevice));
                    ARKUNA_HIP_CHECK(hipMemcpy(dv_in,  v_steps[st].data() + b * kv_stride, kv_stride * sizeof(float), hipMemcpyHostToDevice));
                    ARKUNA_HIP_CHECK(hipMemcpy(dg_in,  g_steps[st].data() + b * NQ * HD, NQ * HD * sizeof(float), hipMemcpyHostToDevice));
                    launch_muse_fused_qkv_gqa_decode_gated_q8_batch_dev(
                        dq_ref, dk_in, dv_in, dk_ref, dv_ref, dg_in, do_ref, d_pos,
                        NQ, NKV, HD, CAP, SWA_WIN, true, true,
                        cfg::ROPE_THETA, cfg::QK_SCALE_FACTOR, cfg::RMS_NORM_EPS, attn_scale, 1);
                    ARKUNA_HIP_CHECK(hipMemcpy(ref_out[st].data() + b * NQ * 4, do_ref, NQ * 4 * sizeof(BlockQ8), hipMemcpyDeviceToHost));
                }
            }

            // Fork kernel: single read-only prefix ring buffer + [K, DCAP] fork arena
            __half *dk_pref, *dv_pref, *dk_fork, *dv_fork;
            float *dq_b, *dk_b, *dv_b, *dg_b;
            BlockQ8* do_b;
            int32_t* d_fp;
            ARKUNA_HIP_CHECK(hipMalloc(&dk_pref, h_k_pref.size() * sizeof(__half)));
            ARKUNA_HIP_CHECK(hipMalloc(&dv_pref, h_v_pref.size() * sizeof(__half)));
            ARKUNA_HIP_CHECK(hipMalloc(&dk_fork, K * DCAP * kv_stride * sizeof(__half)));
            ARKUNA_HIP_CHECK(hipMalloc(&dv_fork, K * DCAP * kv_stride * sizeof(__half)));
            ARKUNA_HIP_CHECK(hipMalloc(&dq_b, K * NQ * HD * sizeof(float)));
            ARKUNA_HIP_CHECK(hipMalloc(&dk_b, K * kv_stride * sizeof(float)));
            ARKUNA_HIP_CHECK(hipMalloc(&dv_b, K * kv_stride * sizeof(float)));
            ARKUNA_HIP_CHECK(hipMalloc(&dg_b, K * NQ * HD * sizeof(float)));
            ARKUNA_HIP_CHECK(hipMalloc(&do_b, K * NQ * 4 * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_fp, 2 * sizeof(int32_t)));
            ARKUNA_HIP_CHECK(hipMemcpy(dk_pref, h_k_pref.data(), h_k_pref.size() * sizeof(__half), hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dv_pref, h_v_pref.data(), h_v_pref.size() * sizeof(__half), hipMemcpyHostToDevice));

            float max_err = 0.0f;
            for (int st = 0; st < STEPS; ++st) {
                int32_t fp[2] = {PREFIX_LEN, st};
                ARKUNA_HIP_CHECK(hipMemcpy(d_fp, fp, sizeof(fp), hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(dq_b, q_steps[st].data(), K * NQ * HD * sizeof(float), hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(dk_b, k_steps[st].data(), K * kv_stride * sizeof(float), hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(dv_b, v_steps[st].data(), K * kv_stride * sizeof(float), hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(dg_b, g_steps[st].data(), K * NQ * HD * sizeof(float), hipMemcpyHostToDevice));
                launch_muse_fused_qkv_gqa_fork_gated_q8_batch_dev(
                    dq_b, dk_b, dv_b, dk_pref, dv_pref, dk_fork, dv_fork, dg_b, do_b, d_fp,
                    NQ, NKV, HD, CAP, DCAP, SWA_WIN,
                    cfg::ROPE_THETA, cfg::QK_SCALE_FACTOR, cfg::RMS_NORM_EPS, attn_scale, K);
                std::vector<BlockQ8> got(K * NQ * 4);
                ARKUNA_HIP_CHECK(hipMemcpy(got.data(), do_b, got.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));
                auto f_ref = dequant_q8(ref_out[st]);
                auto f_got = dequant_q8(got);
                for (size_t i = 0; i < f_ref.size(); ++i) max_err = std::max(max_err, std::fabs(f_ref[i] - f_got[i]));
            }
            // Verify shared prefix KV was never mutated
            std::vector<__half> chk_k(h_k_pref.size()), chk_v(h_v_pref.size());
            ARKUNA_HIP_CHECK(hipMemcpy(chk_k.data(), dk_pref, chk_k.size() * sizeof(__half), hipMemcpyDeviceToHost));
            ARKUNA_HIP_CHECK(hipMemcpy(chk_v.data(), dv_pref, chk_v.size() * sizeof(__half), hipMemcpyDeviceToHost));
            const bool pref_intact = (std::memcmp(chk_k.data(), h_k_pref.data(), chk_k.size() * sizeof(__half)) == 0) &&
                                     (std::memcmp(chk_v.data(), h_v_pref.data(), chk_v.size() * sizeof(__half)) == 0);
            std::printf("  [14a] SWA Fork Attention (K=%d, pref=%d, cap=%d wrap, steps=%d): max_err=%.3e, prefix_intact=%s\n",
                        K, PREFIX_LEN, CAP, STEPS, max_err, pref_intact ? "YES" : "NO");
            if (!pref_intact || max_err > 1e-4f) return 1;

            ARKUNA_HIP_CHECK(hipFree(dk_ref)); ARKUNA_HIP_CHECK(hipFree(dv_ref));
            ARKUNA_HIP_CHECK(hipFree(dq_ref)); ARKUNA_HIP_CHECK(hipFree(dk_in)); ARKUNA_HIP_CHECK(hipFree(dv_in));
            ARKUNA_HIP_CHECK(hipFree(dg_in));  ARKUNA_HIP_CHECK(hipFree(do_ref)); ARKUNA_HIP_CHECK(hipFree(d_pos));
            ARKUNA_HIP_CHECK(hipFree(dk_pref)); ARKUNA_HIP_CHECK(hipFree(dv_pref));
            ARKUNA_HIP_CHECK(hipFree(dk_fork)); ARKUNA_HIP_CHECK(hipFree(dv_fork));
            ARKUNA_HIP_CHECK(hipFree(dq_b)); ARKUNA_HIP_CHECK(hipFree(dk_b)); ARKUNA_HIP_CHECK(hipFree(dv_b));
            ARKUNA_HIP_CHECK(hipFree(dg_b)); ARKUNA_HIP_CHECK(hipFree(do_b)); ARKUNA_HIP_CHECK(hipFree(d_fp));
        }

        // [14b] Full-Attention FP8 Split-K Fork (K=8, prefix_len=37, 4 steps across BK=16 tile boundary)
        {
            constexpr int32_t NQ = 16, NKV = 1, K = 8, CAP = 64, DCAP = 16, PREFIX_LEN = 37, STEPS = 4;
            std::mt19937 rng(1402);
            std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
            const size_t kv_stride = static_cast<size_t>(NKV) * HD;

            // Build valid FP8 prefix KV by running B=1 store on PREFIX_LEN random tokens
            uint8_t *dk_pref, *dv_pref, *dk_ref, *dv_ref, *dk_fork, *dv_fork;
            float2 *ds_pref, *ds_ref, *ds_fork;
            float *dq_tmp, *dk_tmp, *dv_tmp, *dg_tmp, *d_so;
            float2* d_sml;
            BlockQ8 *do_ref, *do_b;
            int32_t *d_pos, *d_fp;
            ARKUNA_HIP_CHECK(hipMalloc(&dk_pref, CAP * kv_stride));
            ARKUNA_HIP_CHECK(hipMalloc(&dv_pref, CAP * kv_stride));
            ARKUNA_HIP_CHECK(hipMalloc(&ds_pref, CAP * NKV * sizeof(float2)));
            ARKUNA_HIP_CHECK(hipMalloc(&dk_ref, CAP * kv_stride));
            ARKUNA_HIP_CHECK(hipMalloc(&dv_ref, CAP * kv_stride));
            ARKUNA_HIP_CHECK(hipMalloc(&ds_ref, CAP * NKV * sizeof(float2)));
            ARKUNA_HIP_CHECK(hipMalloc(&dk_fork, K * DCAP * kv_stride));
            ARKUNA_HIP_CHECK(hipMalloc(&dv_fork, K * DCAP * kv_stride));
            ARKUNA_HIP_CHECK(hipMalloc(&ds_fork, K * DCAP * NKV * sizeof(float2)));
            ARKUNA_HIP_CHECK(hipMalloc(&dq_tmp, K * NQ * HD * sizeof(float)));
            ARKUNA_HIP_CHECK(hipMalloc(&dk_tmp, K * kv_stride * sizeof(float)));
            ARKUNA_HIP_CHECK(hipMalloc(&dv_tmp, K * kv_stride * sizeof(float)));
            ARKUNA_HIP_CHECK(hipMalloc(&dg_tmp, K * NQ * HD * sizeof(float)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_so, K * NQ * 128 * HD * sizeof(float)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_sml, K * NQ * 128 * sizeof(float2)));
            ARKUNA_HIP_CHECK(hipMalloc(&do_ref, NQ * 4 * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&do_b, K * NQ * 4 * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_pos, sizeof(int32_t)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_fp, 2 * sizeof(int32_t)));

            for (int t = 0; t < PREFIX_LEN; ++t) {
                std::vector<float> hq(NQ * HD), hk(kv_stride), hv(kv_stride);
                for (float& x : hq) x = dist(rng);
                for (float& x : hk) x = dist(rng);
                for (float& x : hv) x = dist(rng);
                ARKUNA_HIP_CHECK(hipMemcpy(d_pos, &t, sizeof(int32_t), hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(dq_tmp, hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(dk_tmp, hk.data(), hk.size() * sizeof(float), hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(dv_tmp, hv.data(), hv.size() * sizeof(float), hipMemcpyHostToDevice));
                launch_muse_qk_norm_rope_kv_store_fp8_batch_dev(
                    dq_tmp, dk_tmp, dv_tmp, dk_pref, dv_pref, ds_pref, d_pos,
                    NQ, NKV, HD, CAP, false, false, cfg::ROPE_THETA, cfg::QK_SCALE_FACTOR, cfg::RMS_NORM_EPS, 1);
            }

            std::vector<std::vector<float>> q_steps(STEPS), k_steps(STEPS), v_steps(STEPS), g_steps(STEPS);
            for (int st = 0; st < STEPS; ++st) {
                q_steps[st].resize(K * NQ * HD);
                k_steps[st].resize(K * kv_stride);
                v_steps[st].resize(K * kv_stride);
                g_steps[st].resize(K * NQ * HD);
                for (float& x : q_steps[st]) x = dist(rng);
                for (float& x : k_steps[st]) x = dist(rng);
                for (float& x : v_steps[st]) x = dist(rng);
                for (float& x : g_steps[st]) x = dist(rng);
            }

            std::vector<std::vector<BlockQ8>> ref_out(STEPS, std::vector<BlockQ8>(K * NQ * 4));
            for (int b = 0; b < K; ++b) {
                ARKUNA_HIP_CHECK(hipMemcpy(dk_ref, dk_pref, CAP * kv_stride, hipMemcpyDeviceToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(dv_ref, dv_pref, CAP * kv_stride, hipMemcpyDeviceToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(ds_ref, ds_pref, CAP * NKV * sizeof(float2), hipMemcpyDeviceToDevice));
                for (int st = 0; st < STEPS; ++st) {
                    int32_t pos = PREFIX_LEN + st;
                    ARKUNA_HIP_CHECK(hipMemcpy(d_pos, &pos, sizeof(int32_t), hipMemcpyHostToDevice));
                    ARKUNA_HIP_CHECK(hipMemcpy(dq_tmp, q_steps[st].data() + b * NQ * HD, NQ * HD * sizeof(float), hipMemcpyHostToDevice));
                    ARKUNA_HIP_CHECK(hipMemcpy(dk_tmp, k_steps[st].data() + b * kv_stride, kv_stride * sizeof(float), hipMemcpyHostToDevice));
                    ARKUNA_HIP_CHECK(hipMemcpy(dv_tmp, v_steps[st].data() + b * kv_stride, kv_stride * sizeof(float), hipMemcpyHostToDevice));
                    ARKUNA_HIP_CHECK(hipMemcpy(dg_tmp, g_steps[st].data() + b * NQ * HD, NQ * HD * sizeof(float), hipMemcpyHostToDevice));
                    launch_muse_gqa16_splitk_decode_gated_q8_fp8kv_batch_dev(
                        dq_tmp, dk_tmp, dv_tmp, dk_ref, dv_ref, ds_ref, dg_tmp, do_ref, d_so, d_sml, d_pos,
                        NQ, NKV, HD, CAP, cfg::ROPE_THETA, cfg::QK_SCALE_FACTOR, cfg::RMS_NORM_EPS, attn_scale, 1);
                    ARKUNA_HIP_CHECK(hipMemcpy(ref_out[st].data() + b * NQ * 4, do_ref, NQ * 4 * sizeof(BlockQ8), hipMemcpyDeviceToHost));
                }
            }

            float max_err = 0.0f;
            for (int st = 0; st < STEPS; ++st) {
                int32_t fp[2] = {PREFIX_LEN, st};
                ARKUNA_HIP_CHECK(hipMemcpy(d_fp, fp, sizeof(fp), hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(dq_tmp, q_steps[st].data(), K * NQ * HD * sizeof(float), hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(dk_tmp, k_steps[st].data(), K * kv_stride * sizeof(float), hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(dv_tmp, v_steps[st].data(), K * kv_stride * sizeof(float), hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(dg_tmp, g_steps[st].data(), K * NQ * HD * sizeof(float), hipMemcpyHostToDevice));
                launch_muse_gqa16_splitk_fork_gated_q8_fp8kv_batch_dev(
                    dq_tmp, dk_tmp, dv_tmp, dk_pref, dv_pref, ds_pref,
                    dk_fork, dv_fork, ds_fork, dg_tmp, do_b, d_so, d_sml, d_fp,
                    NQ, NKV, HD, DCAP, cfg::QK_SCALE_FACTOR, cfg::RMS_NORM_EPS, attn_scale, K);
                std::vector<BlockQ8> got(K * NQ * 4);
                ARKUNA_HIP_CHECK(hipMemcpy(got.data(), do_b, got.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));
                auto f_ref = dequant_q8(ref_out[st]);
                auto f_got = dequant_q8(got);
                for (size_t i = 0; i < f_ref.size(); ++i) max_err = std::max(max_err, std::fabs(f_ref[i] - f_got[i]));
            }
            std::printf("  [14b] Full FP8 Split-K Fork Attention (K=%d, pref=%d, steps=%d): max_err=%.3e\n",
                        K, PREFIX_LEN, STEPS, max_err);
            if (max_err > 1e-4f) return 1;

            ARKUNA_HIP_CHECK(hipFree(dk_pref)); ARKUNA_HIP_CHECK(hipFree(dv_pref)); ARKUNA_HIP_CHECK(hipFree(ds_pref));
            ARKUNA_HIP_CHECK(hipFree(dk_ref));  ARKUNA_HIP_CHECK(hipFree(dv_ref));  ARKUNA_HIP_CHECK(hipFree(ds_ref));
            ARKUNA_HIP_CHECK(hipFree(dk_fork)); ARKUNA_HIP_CHECK(hipFree(dv_fork)); ARKUNA_HIP_CHECK(hipFree(ds_fork));
            ARKUNA_HIP_CHECK(hipFree(dq_tmp));  ARKUNA_HIP_CHECK(hipFree(dk_tmp));  ARKUNA_HIP_CHECK(hipFree(dv_tmp));
            ARKUNA_HIP_CHECK(hipFree(dg_tmp));  ARKUNA_HIP_CHECK(hipFree(d_so));    ARKUNA_HIP_CHECK(hipFree(d_sml));
            ARKUNA_HIP_CHECK(hipFree(do_ref));  ARKUNA_HIP_CHECK(hipFree(do_b));
            ARKUNA_HIP_CHECK(hipFree(d_pos));   ARKUNA_HIP_CHECK(hipFree(d_fp));
        }

        // [14c] Full-Attention FP16 Split-K Fork fallback (K=4, prefix_len=37, 4 steps)
        {
            constexpr int32_t NQ = 16, NKV = 1, K = 4, CAP = 64, DCAP = 16, PREFIX_LEN = 37, STEPS = 4;
            std::mt19937 rng(1403);
            std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
            const size_t kv_stride = static_cast<size_t>(NKV) * HD;

            std::vector<__half> h_k_pref(CAP * kv_stride), h_v_pref(CAP * kv_stride);
            for (size_t i = 0; i < h_k_pref.size(); ++i) {
                h_k_pref[i] = __float2half(dist(rng));
                h_v_pref[i] = __float2half(dist(rng));
            }
            std::vector<std::vector<float>> q_steps(STEPS), k_steps(STEPS), v_steps(STEPS), g_steps(STEPS);
            for (int st = 0; st < STEPS; ++st) {
                q_steps[st].resize(K * NQ * HD);
                k_steps[st].resize(K * kv_stride);
                v_steps[st].resize(K * kv_stride);
                g_steps[st].resize(K * NQ * HD);
                for (float& x : q_steps[st]) x = dist(rng);
                for (float& x : k_steps[st]) x = dist(rng);
                for (float& x : v_steps[st]) x = dist(rng);
                for (float& x : g_steps[st]) x = dist(rng);
            }

            __half *dk_pref, *dv_pref, *dk_ref, *dv_ref, *dk_fork, *dv_fork;
            float *dq_tmp, *dk_tmp, *dv_tmp, *dg_tmp, *d_so;
            float2* d_sml;
            BlockQ8 *do_ref, *do_b;
            int32_t *d_pos, *d_fp;
            ARKUNA_HIP_CHECK(hipMalloc(&dk_pref, h_k_pref.size() * sizeof(__half)));
            ARKUNA_HIP_CHECK(hipMalloc(&dv_pref, h_v_pref.size() * sizeof(__half)));
            ARKUNA_HIP_CHECK(hipMalloc(&dk_ref, h_k_pref.size() * sizeof(__half)));
            ARKUNA_HIP_CHECK(hipMalloc(&dv_ref, h_v_pref.size() * sizeof(__half)));
            ARKUNA_HIP_CHECK(hipMalloc(&dk_fork, K * DCAP * kv_stride * sizeof(__half)));
            ARKUNA_HIP_CHECK(hipMalloc(&dv_fork, K * DCAP * kv_stride * sizeof(__half)));
            ARKUNA_HIP_CHECK(hipMalloc(&dq_tmp, K * NQ * HD * sizeof(float)));
            ARKUNA_HIP_CHECK(hipMalloc(&dk_tmp, K * kv_stride * sizeof(float)));
            ARKUNA_HIP_CHECK(hipMalloc(&dv_tmp, K * kv_stride * sizeof(float)));
            ARKUNA_HIP_CHECK(hipMalloc(&dg_tmp, K * NQ * HD * sizeof(float)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_so, K * NQ * 128 * HD * sizeof(float)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_sml, K * NQ * 128 * sizeof(float2)));
            ARKUNA_HIP_CHECK(hipMalloc(&do_ref, NQ * 4 * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&do_b, K * NQ * 4 * sizeof(BlockQ8)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_pos, sizeof(int32_t)));
            ARKUNA_HIP_CHECK(hipMalloc(&d_fp, 2 * sizeof(int32_t)));
            ARKUNA_HIP_CHECK(hipMemcpy(dk_pref, h_k_pref.data(), h_k_pref.size() * sizeof(__half), hipMemcpyHostToDevice));
            ARKUNA_HIP_CHECK(hipMemcpy(dv_pref, h_v_pref.data(), h_v_pref.size() * sizeof(__half), hipMemcpyHostToDevice));

            std::vector<std::vector<BlockQ8>> ref_out(STEPS, std::vector<BlockQ8>(K * NQ * 4));
            for (int b = 0; b < K; ++b) {
                ARKUNA_HIP_CHECK(hipMemcpy(dk_ref, dk_pref, h_k_pref.size() * sizeof(__half), hipMemcpyDeviceToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(dv_ref, dv_pref, h_v_pref.size() * sizeof(__half), hipMemcpyDeviceToDevice));
                for (int st = 0; st < STEPS; ++st) {
                    int32_t pos = PREFIX_LEN + st;
                    ARKUNA_HIP_CHECK(hipMemcpy(d_pos, &pos, sizeof(int32_t), hipMemcpyHostToDevice));
                    ARKUNA_HIP_CHECK(hipMemcpy(dq_tmp, q_steps[st].data() + b * NQ * HD, NQ * HD * sizeof(float), hipMemcpyHostToDevice));
                    ARKUNA_HIP_CHECK(hipMemcpy(dk_tmp, k_steps[st].data() + b * kv_stride, kv_stride * sizeof(float), hipMemcpyHostToDevice));
                    ARKUNA_HIP_CHECK(hipMemcpy(dv_tmp, v_steps[st].data() + b * kv_stride, kv_stride * sizeof(float), hipMemcpyHostToDevice));
                    ARKUNA_HIP_CHECK(hipMemcpy(dg_tmp, g_steps[st].data() + b * NQ * HD, NQ * HD * sizeof(float), hipMemcpyHostToDevice));
                    launch_muse_gqa16_splitk_decode_gated_q8_batch_dev(
                        dq_tmp, dk_tmp, dv_tmp, dk_ref, dv_ref, dg_tmp, do_ref, d_so, d_sml, d_pos,
                        NQ, NKV, HD, CAP, cfg::ROPE_THETA, cfg::QK_SCALE_FACTOR, cfg::RMS_NORM_EPS, attn_scale, 1);
                    ARKUNA_HIP_CHECK(hipMemcpy(ref_out[st].data() + b * NQ * 4, do_ref, NQ * 4 * sizeof(BlockQ8), hipMemcpyDeviceToHost));
                }
            }

            float max_err = 0.0f;
            for (int st = 0; st < STEPS; ++st) {
                int32_t fp[2] = {PREFIX_LEN, st};
                ARKUNA_HIP_CHECK(hipMemcpy(d_fp, fp, sizeof(fp), hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(dq_tmp, q_steps[st].data(), K * NQ * HD * sizeof(float), hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(dk_tmp, k_steps[st].data(), K * kv_stride * sizeof(float), hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(dv_tmp, v_steps[st].data(), K * kv_stride * sizeof(float), hipMemcpyHostToDevice));
                ARKUNA_HIP_CHECK(hipMemcpy(dg_tmp, g_steps[st].data(), K * NQ * HD * sizeof(float), hipMemcpyHostToDevice));
                launch_muse_gqa16_splitk_fork_gated_q8_batch_dev(
                    dq_tmp, dk_tmp, dv_tmp, dk_pref, dv_pref, dk_fork, dv_fork, dg_tmp, do_b, d_so, d_sml, d_fp,
                    NQ, NKV, HD, DCAP, cfg::QK_SCALE_FACTOR, cfg::RMS_NORM_EPS, attn_scale, K);
                std::vector<BlockQ8> got(K * NQ * 4);
                ARKUNA_HIP_CHECK(hipMemcpy(got.data(), do_b, got.size() * sizeof(BlockQ8), hipMemcpyDeviceToHost));
                auto f_ref = dequant_q8(ref_out[st]);
                auto f_got = dequant_q8(got);
                for (size_t i = 0; i < f_ref.size(); ++i) max_err = std::max(max_err, std::fabs(f_ref[i] - f_got[i]));
            }
            std::printf("  [14c] Full FP16 Split-K Fork Attention (K=%d, pref=%d, steps=%d): max_err=%.3e\n",
                        K, PREFIX_LEN, STEPS, max_err);
            if (max_err > 5e-3f) return 1;

            ARKUNA_HIP_CHECK(hipFree(dk_pref)); ARKUNA_HIP_CHECK(hipFree(dv_pref));
            ARKUNA_HIP_CHECK(hipFree(dk_ref));  ARKUNA_HIP_CHECK(hipFree(dv_ref));
            ARKUNA_HIP_CHECK(hipFree(dk_fork)); ARKUNA_HIP_CHECK(hipFree(dv_fork));
            ARKUNA_HIP_CHECK(hipFree(dq_tmp));  ARKUNA_HIP_CHECK(hipFree(dk_tmp));  ARKUNA_HIP_CHECK(hipFree(dv_tmp));
            ARKUNA_HIP_CHECK(hipFree(dg_tmp));  ARKUNA_HIP_CHECK(hipFree(d_so));    ARKUNA_HIP_CHECK(hipFree(d_sml));
            ARKUNA_HIP_CHECK(hipFree(do_ref));  ARKUNA_HIP_CHECK(hipFree(do_b));
            ARKUNA_HIP_CHECK(hipFree(d_pos));   ARKUNA_HIP_CHECK(hipFree(d_fp));
        }
    }

    std::printf("ALL Muse-Glimmer HIP kernel unit tests PASSED!\n");
    return 0;
}
