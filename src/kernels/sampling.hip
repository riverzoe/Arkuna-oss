#include "arkuna/kernels/sampling.hpp"
#include "arkuna/kernels/common.hpp"
#include "arkuna/kernels/device.cuh"

#include <cmath>

namespace arkuna {
namespace kernels {

namespace {

constexpr int SAMPLE_MAX_K = 256;
constexpr int SAMPLE_CHUNKS = 32;
constexpr int SAMPLE_MAX_B = 16;

__device__ float   g_samp_val[SAMPLE_MAX_B * SAMPLE_CHUNKS * SAMPLE_MAX_K];
__device__ int32_t g_samp_idx[SAMPLE_MAX_B * SAMPLE_CHUNKS * SAMPLE_MAX_K];
__device__ float   g_samp_chunk_max[SAMPLE_MAX_B * SAMPLE_CHUNKS];
__device__ float   g_samp_chunk_z[SAMPLE_MAX_B * SAMPLE_CHUNKS];
__device__ float   g_samp_row_val[SAMPLE_MAX_B * SAMPLE_MAX_K];
__device__ int32_t g_samp_row_idx[SAMPLE_MAX_B * SAMPLE_MAX_K];
__device__ float   g_samp_row_max[SAMPLE_MAX_B];
__device__ float   g_samp_row_z[SAMPLE_MAX_B];
__device__ unsigned int g_samp_done[SAMPLE_MAX_B];

// Deterministic SplitMix64 -> uniform float in [0, 1)
__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float rand_uniform01(uint64_t seed, uint64_t stream_id) {
    uint64_t h = splitmix64(seed ^ (stream_id * 0xD6E8FEB86659FD93ULL));
    return static_cast<float>(h >> 40) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ void insert_topk(
    float* vals, int32_t* ids, int K, float v, int32_t id)
{
    if (v < vals[K - 1] || (v == vals[K - 1] && id >= ids[K - 1])) return;
    int pos = K - 1;
    while (pos > 0 && (v > vals[pos - 1] || (v == vals[pos - 1] && id < ids[pos - 1]))) {
        vals[pos] = vals[pos - 1];
        ids[pos]  = ids[pos - 1];
        --pos;
    }
    vals[pos] = v;
    ids[pos]  = id;
}

__device__ __forceinline__ bool is_in_tail(float v, int32_t id, float tail_v, int32_t tail_id) {
    return (v < tail_v) || (v == tail_v && id > tail_id);
}

// ---------------------------------------------------------------------------
// Penalties + Vocabulary Bitmask (in-place on d_logits[B, V])
// ---------------------------------------------------------------------------
__global__ void apply_penalties_and_bitmask_kernel(
    float* __restrict__ logits_base,
    int32_t V,
    const int32_t* __restrict__ base_counts,
    const int32_t* __restrict__ draft_toks,
    const uint32_t* __restrict__ bitmask,
    int32_t bitmask_words_per_row,
    float rep_pen,
    float freq_pen,
    float pres_pen)
{
    const int32_t v = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    if (v >= V) return;

    float* row = logits_base + static_cast<size_t>(b) * V;
    if (bitmask != nullptr) {
        const int32_t wi = (v >> 5);
        if (wi >= bitmask_words_per_row ||
            (((bitmask[static_cast<size_t>(b) * bitmask_words_per_row + wi] >> (v & 31)) & 1u) == 0u)) {
            row[v] = -INFINITY;
            return;
        }
    }

    if (rep_pen == 1.0f && freq_pen == 0.0f && pres_pen == 0.0f) return;

    int32_t cnt = (base_counts != nullptr) ? base_counts[v] : 0;
    if (draft_toks != nullptr) {
        for (int32_t j = 0; j < b; ++j) {
            if (draft_toks[j] == v) ++cnt;
        }
    }
    if (cnt <= 0) return;

    float l = row[v];
    if (!isfinite(l)) return;
    if (rep_pen != 1.0f && rep_pen > 0.0f) {
        l = (l > 0.0f) ? (l / rep_pen) : (l * rep_pen);
    }
    l -= freq_pen * static_cast<float>(cnt) + pres_pen;
    row[v] = l;
}

// ---------------------------------------------------------------------------
// Stage 1: Extract Top-K (K <= 256) logits + IDs AND exact full-vocab (max, Z)
// ---------------------------------------------------------------------------
__global__ void extract_topk_rows_kernel(
    const float* __restrict__ logits_base,
    int32_t V,
    int32_t K,
    float inv_t)
{
    const int bx = blockIdx.x;
    const int b  = blockIdx.y;
    const int n_chunks = gridDim.x;
    const float* logits = logits_base + static_cast<size_t>(b) * V;

    float tv0 = -INFINITY, tv1 = -INFINITY, tv2 = -INFINITY, tv3 = -INFINITY;
    int32_t ti0 = 0, ti1 = 0, ti2 = 0, ti3 = 0;

    float th_max = -INFINITY;
    float th_z = 0.0f;

    const int stride = n_chunks * 256;
    for (int i = bx * 256 + threadIdx.x; i < V; i += stride) {
        const float v = logits[i];
        if (!isfinite(v)) continue;
        if (inv_t > 0.0f) {
            if (v > th_max) {
                th_z = (th_z > 0.0f) ? (th_z * expf((th_max - v) * inv_t) + 1.0f) : 1.0f;
                th_max = v;
            } else {
                th_z += expf((v - th_max) * inv_t);
            }
        }
        if (v > tv3 || (v == tv3 && i < ti3)) {
            if (v > tv0 || (v == tv0 && i < ti0)) {
                tv3 = tv2; ti3 = ti2; tv2 = tv1; ti2 = ti1; tv1 = tv0; ti1 = ti0; tv0 = v; ti0 = i;
            } else if (v > tv1 || (v == tv1 && i < ti1)) {
                tv3 = tv2; ti3 = ti2; tv2 = tv1; ti2 = ti1; tv1 = v; ti1 = i;
            } else if (v > tv2 || (v == tv2 && i < ti2)) {
                tv3 = tv2; ti3 = ti2; tv2 = v; ti2 = i;
            } else {
                tv3 = v; ti3 = i;
            }
        }
    }

    __shared__ float   s_tv[256 * 4];
    __shared__ int32_t s_ti[256 * 4];
    __shared__ float   s_m[256];
    __shared__ float   s_z[256];
    __shared__ float   s_bv[SAMPLE_MAX_K];
    __shared__ int32_t s_bi[SAMPLE_MAX_K];
    __shared__ int s_is_last;

    s_tv[threadIdx.x * 4 + 0] = tv0; s_ti[threadIdx.x * 4 + 0] = ti0;
    s_tv[threadIdx.x * 4 + 1] = tv1; s_ti[threadIdx.x * 4 + 1] = ti1;
    s_tv[threadIdx.x * 4 + 2] = tv2; s_ti[threadIdx.x * 4 + 2] = ti2;
    s_tv[threadIdx.x * 4 + 3] = tv3; s_ti[threadIdx.x * 4 + 3] = ti3;
    s_m[threadIdx.x] = th_max;
    s_z[threadIdx.x] = th_z;
    __syncthreads();

    if (inv_t > 0.0f) {
        for (int off = 128; off > 0; off >>= 1) {
            if (threadIdx.x < off) {
                const float m0 = s_m[threadIdx.x];
                const float m1 = s_m[threadIdx.x + off];
                const float z0 = s_z[threadIdx.x];
                const float z1 = s_z[threadIdx.x + off];
                const float mn = fmaxf(m0, m1);
                if (isfinite(mn)) {
                    float zn = 0.0f;
                    if (z0 > 0.0f) zn += z0 * expf((m0 - mn) * inv_t);
                    if (z1 > 0.0f) zn += z1 * expf((m1 - mn) * inv_t);
                    s_m[threadIdx.x] = mn;
                    s_z[threadIdx.x] = zn;
                }
            }
            __syncthreads();
        }
    }

    if (threadIdx.x == 0) {
        for (int k = 0; k < K; ++k) { s_bv[k] = -INFINITY; s_bi[k] = 0; }
        for (int i = 0; i < 1024; ++i) {
            if (s_tv[i] > -INFINITY) {
                insert_topk(s_bv, s_bi, K, s_tv[i], s_ti[i]);
            }
        }
        const int base = (b * SAMPLE_CHUNKS + bx) * SAMPLE_MAX_K;
        for (int k = 0; k < K; ++k) {
            __hip_atomic_store(&g_samp_val[base + k], s_bv[k], __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_samp_idx[base + k], s_bi[k], __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        if (inv_t > 0.0f) {
            __hip_atomic_store(&g_samp_chunk_max[b * SAMPLE_CHUNKS + bx], s_m[0], __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_samp_chunk_z[b * SAMPLE_CHUNKS + bx], s_z[0], __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        __threadfence();
        const unsigned int prev = atomicInc(&g_samp_done[b], static_cast<unsigned int>(n_chunks - 1));
        s_is_last = (prev == static_cast<unsigned int>(n_chunks - 1)) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last && threadIdx.x == 0) {
        __threadfence();
        for (int k = 0; k < K; ++k) { s_bv[k] = -INFINITY; s_bi[k] = 0; }
        float row_m = -INFINITY;
        float row_z = 0.0f;
        for (int c = 0; c < n_chunks; ++c) {
            const int base = (b * SAMPLE_CHUNKS + c) * SAMPLE_MAX_K;
            for (int k = 0; k < K; ++k) {
                const float cv = __hip_atomic_load(&g_samp_val[base + k], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                const int32_t ci = __hip_atomic_load(&g_samp_idx[base + k], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                if (cv > -INFINITY) {
                    insert_topk(s_bv, s_bi, K, cv, ci);
                }
            }
            if (inv_t > 0.0f) {
                const float cm = __hip_atomic_load(&g_samp_chunk_max[b * SAMPLE_CHUNKS + c], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                const float cz = __hip_atomic_load(&g_samp_chunk_z[b * SAMPLE_CHUNKS + c], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                if (cz > 0.0f && isfinite(cm)) {
                    const float mn = fmaxf(row_m, cm);
                    float zn = (row_z > 0.0f) ? (row_z * expf((row_m - mn) * inv_t)) : 0.0f;
                    zn += cz * expf((cm - mn) * inv_t);
                    row_m = mn;
                    row_z = zn;
                }
            }
        }
        const int row_base = b * SAMPLE_MAX_K;
        for (int k = 0; k < K; ++k) {
            g_samp_row_val[row_base + k] = s_bv[k];
            g_samp_row_idx[row_base + k] = s_bi[k];
        }
        g_samp_row_max[b] = (inv_t > 0.0f) ? row_m : s_bv[0];
        g_samp_row_z[b] = (inv_t > 0.0f) ? row_z : 1.0f;
    }
}

// Compute filtered top-K probabilities.
// When full_vocab == true, normalizes against exact full-vocab Z = sum_{v=0}^{V-1} exp((l_v - max_l)/T)
// so top_p and min_p cutoffs are mathematically exact over the entire vocabulary!
struct FilterInfo {
    int eff_k = 1;
    float cum_mass = 1.0f;     // cumulative mass of surviving top-K tokens (full_vocab units if full_vocab)
    float target_mass = 1.0f;  // target mass threshold before renormalization (top_p or 1.0)
    bool has_tail = false;     // true when surviving nucleus extends beyond top-K into the full vocab
    float norm_ent = 0.0f;
};

__device__ __forceinline__ FilterInfo filter_and_softmax_topk(
    const float* logits_sorted,
    int K,
    float temperature,
    float top_p,
    float min_p,
    bool full_vocab,
    float row_max,
    float row_z,
    bool compute_entropy,
    float* probs_out)
{
    FilterInfo fi{};
    const float max_l = logits_sorted[0];
    if (!isfinite(max_l)) {
        probs_out[0] = 1.0f;
        for (int k = 1; k < K; ++k) probs_out[k] = 0.0f;
        return fi;
    }
    const float inv_t = 1.0f / fmaxf(temperature, 1e-6f);
    const bool use_full_z = full_vocab && isfinite(row_max) && (row_z > 1e-20f);
    const float ref_max = use_full_z ? row_max : max_l;

    // 1. Compute raw probabilities (full-vocab normalized if full_vocab, else top-K normalized)
    float sum_exp = 0.0f;
    for (int k = 0; k < K; ++k) {
        const float lv = logits_sorted[k];
        const float e = (lv > -INFINITY && isfinite(lv)) ? expf((lv - ref_max) * inv_t) : 0.0f;
        probs_out[k] = e;
        sum_exp += e;
    }
    const float denom = use_full_z ? row_z : sum_exp;
    if (denom <= 1e-20f) {
        probs_out[0] = 1.0f;
        for (int k = 1; k < K; ++k) probs_out[k] = 0.0f;
        return fi;
    }
    const float inv_d = 1.0f / denom;
    for (int k = 0; k < K; ++k) probs_out[k] *= inv_d;

    // 2. min_p cutoff (always keeps token 0)
    int eff_k = K;
    bool stopped = false;
    if (min_p > 0.0f) {
        const float thresh = min_p * probs_out[0];
        for (int k = 1; k < K; ++k) {
            if (probs_out[k] < thresh) {
                eff_k = k;
                stopped = true;
                break;
            }
        }
    }

    // 3. top_p (nucleus) cutoff (always keeps at least 1 token, no off-by-one)
    float cum = 0.0f;
    const bool apply_top_p = (top_p > 0.0f && top_p < 1.0f);
    if (apply_top_p) {
        int new_k = 1;
        for (int k = 0; k < eff_k; ++k) {
            cum += probs_out[k];
            new_k = k + 1;
            if (cum >= top_p) {
                stopped = true;
                break;
            }
        }
        eff_k = new_k;
    } else {
        for (int k = 0; k < eff_k; ++k) cum += probs_out[k];
    }

    fi.eff_k = eff_k;
    fi.cum_mass = cum;
    fi.target_mass = apply_top_p ? fminf(top_p, use_full_z ? 1.0f : cum) : (use_full_z ? 1.0f : cum);
    fi.has_tail = use_full_z && !stopped && (cum < fi.target_mass - 1e-6f);

    if (!fi.has_tail) {
        float nsum = 0.0f;
        for (int k = 0; k < eff_k; ++k) nsum += probs_out[k];
        if (nsum > 1e-20f) {
            const float inv_n = 1.0f / nsum;
            for (int k = 0; k < eff_k; ++k) probs_out[k] *= inv_n;
        } else {
            probs_out[0] = 1.0f;
            fi.eff_k = 1;
        }
        for (int k = fi.eff_k; k < K; ++k) probs_out[k] = 0.0f;
    } else {
        // Leave probs_out in exact full-vocab probability scale (normalized by target_mass at sampling time)
        for (int k = eff_k; k < K; ++k) probs_out[k] = 0.0f;
    }

    if (compute_entropy) {
        if (fi.eff_k <= 1 && !fi.has_tail) {
            fi.norm_ent = 0.0f;
        } else {
            float ent = 0.0f;
            const float norm_scale = fi.has_tail ? (1.0f / fmaxf(fi.target_mass, 1e-12f)) : 1.0f;
            for (int k = 0; k < fi.eff_k; ++k) {
                const float p = probs_out[k] * norm_scale;
                if (p > 1e-12f) ent -= p * logf(p);
            }
            fi.norm_ent = fminf(1.0f, fmaxf(0.0f, ent / logf(static_cast<float>(fi.eff_k + (fi.has_tail ? 1 : 0)))));
        }
    }
    return fi;
}

__device__ __forceinline__ int sample_categorical(const float* probs, int eff_k, float u) {
    float cum = 0.0f;
    for (int k = 0; k < eff_k; ++k) {
        cum += probs[k];
        if (u < cum) return k;
    }
    return eff_k - 1;
}

__device__ __forceinline__ int32_t sample_from_full_tail(
    const float* row_logits,
    int32_t V,
    float tail_v,
    int32_t tail_id,
    float row_max,
    float row_z,
    float inv_t,
    float need_mass,
    float* out_p)
{
    const float inv_z = 1.0f / fmaxf(row_z, 1e-20f);
    float acc = 0.0f;
    int32_t last_id = 0;
    float last_p = 1e-30f;
    for (int32_t i = 0; i < V; ++i) {
        const float v = row_logits[i];
        if (!isfinite(v) || !is_in_tail(v, i, tail_v, tail_id)) continue;
        const float p = expf((v - row_max) * inv_t) * inv_z;
        acc += p;
        last_id = i;
        last_p = p;
        if (acc >= need_mass) {
            if (out_p) *out_p = p;
            return i;
        }
    }
    if (out_p) *out_p = last_p;
    return last_id;
}

// ---------------------------------------------------------------------------
// Stage 2A: Single-row sample from g_samp_row_{val,idx}[0] (+ optional tail scan)
// ---------------------------------------------------------------------------
__global__ void sample_single_from_topk_kernel(
    const float* __restrict__ logits,
    int32_t V,
    int32_t K,
    float temperature,
    float top_p,
    float min_p,
    bool full_vocab,
    uint64_t step_seed,
    int32_t* __restrict__ out_tok,
    float* __restrict__ out_prob,
    float* __restrict__ out_logprob)
{
    if (threadIdx.x != 0) return;

    if (!isfinite(g_samp_row_val[0])) {
        out_tok[0] = 0;
        if (out_prob != nullptr) out_prob[0] = 1.0f;
        if (out_logprob != nullptr) out_logprob[0] = 0.0f;
        return;
    }

    if (temperature <= 0.0f) {
        out_tok[0] = g_samp_row_idx[0];
        if (out_prob != nullptr) out_prob[0] = 1.0f;
        if (out_logprob != nullptr) out_logprob[0] = 0.0f;
        return;
    }

    __shared__ float probs[SAMPLE_MAX_K];
    const float row_max = g_samp_row_max[0];
    const float row_z = g_samp_row_z[0];
    const FilterInfo fi = filter_and_softmax_topk(
        g_samp_row_val, K, temperature, top_p, min_p, full_vocab, row_max, row_z, false, probs);
    const float u = rand_uniform01(step_seed, 0ULL);

    if (!fi.has_tail) {
        const int picked = sample_categorical(probs, fi.eff_k, u);
        out_tok[0] = g_samp_row_idx[picked];
        const float p = fmaxf(probs[picked], 1e-30f);
        if (out_prob != nullptr) out_prob[0] = p;
        if (out_logprob != nullptr) out_logprob[0] = logf(p);
        return;
    }

    const float u_scaled = u * fi.target_mass;
    if (u_scaled < fi.cum_mass) {
        const int picked = sample_categorical(probs, fi.eff_k, u_scaled);
        out_tok[0] = g_samp_row_idx[picked];
        const float p = fmaxf(probs[picked] / fmaxf(fi.target_mass, 1e-12f), 1e-30f);
        if (out_prob != nullptr) out_prob[0] = p;
        if (out_logprob != nullptr) out_logprob[0] = logf(p);
        return;
    }

    float raw_p = 1e-30f;
    const float inv_t = 1.0f / fmaxf(temperature, 1e-6f);
    const int32_t tok = sample_from_full_tail(
        logits, V, g_samp_row_val[K - 1], g_samp_row_idx[K - 1],
        row_max, row_z, inv_t, u_scaled - fi.cum_mass, &raw_p);
    out_tok[0] = tok;
    const float p = fmaxf(raw_p / fmaxf(fi.target_mass, 1e-12f), 1e-30f);
    if (out_prob != nullptr) out_prob[0] = p;
    if (out_logprob != nullptr) out_logprob[0] = logf(p);
}

// ---------------------------------------------------------------------------
// Stage 2B: GPU-resident Strict Rejection Sampling + Optional EARS + Logprobs
// ---------------------------------------------------------------------------
__global__ void rejection_sample_from_topk_kernel(
    const float* __restrict__ target_logits,
    int32_t V,
    const int32_t* __restrict__ draft_toks,
    const float* __restrict__ draft_probs, // nullable -> one-hot (p = 1.0)
    int32_t D,
    int32_t K,
    float temperature,
    float top_p,
    float min_p,
    bool full_vocab,
    float ears_alpha,
    uint64_t step_seed,
    int32_t* __restrict__ out_accepted,
    int32_t* __restrict__ out_matched,
    float* __restrict__ out_logprobs)
{
    if (threadIdx.x != 0) return;

    if (temperature <= 0.0f) {
        int32_t matched = 0;
        for (int32_t j = 0; j < D; ++j) {
            const int row_base = j * SAMPLE_MAX_K;
            const int32_t pred = isfinite(g_samp_row_val[row_base]) ? g_samp_row_idx[row_base] : 0;
            out_accepted[j] = pred;
            if (out_logprobs != nullptr) out_logprobs[j] = 0.0f;
            if (pred == draft_toks[j]) {
                ++matched;
            } else {
                out_matched[0] = matched;
                return;
            }
        }
        const int bonus_base = D * SAMPLE_MAX_K;
        out_accepted[D] = isfinite(g_samp_row_val[bonus_base]) ? g_samp_row_idx[bonus_base] : 0;
        if (out_logprobs != nullptr) out_logprobs[D] = 0.0f;
        out_matched[0] = D;
        return;
    }

    __shared__ float q_probs[SAMPLE_MAX_K];
    int32_t matched = 0;
    const float inv_t = 1.0f / fmaxf(temperature, 1e-6f);

    for (int32_t j = 0; j < D; ++j) {
        const int row_base = j * SAMPLE_MAX_K;
        const float* row_vals = &g_samp_row_val[row_base];
        const int32_t* row_ids = &g_samp_row_idx[row_base];
        const float* row_logits = target_logits + static_cast<size_t>(j) * V;

        if (!isfinite(row_vals[0])) {
            out_accepted[j] = 0;
            if (out_logprobs != nullptr) out_logprobs[j] = 0.0f;
            out_matched[0] = matched;
            return;
        }

        const float row_max = g_samp_row_max[j];
        const float row_z = g_samp_row_z[j];
        const FilterInfo fi = filter_and_softmax_topk(
            row_vals, K, temperature, top_p, min_p, full_vocab, row_max, row_z,
            (ears_alpha > 0.0f), q_probs);

        const int32_t x_j = draft_toks[j];
        int match_pos = -1;
        float q_x = 0.0f;
        for (int k = 0; k < fi.eff_k; ++k) {
            if (row_ids[k] == x_j) {
                match_pos = k;
                q_x = fi.has_tail ? (q_probs[k] / fmaxf(fi.target_mass, 1e-12f)) : q_probs[k];
                break;
            }
        }
        if (match_pos < 0 && fi.has_tail && x_j >= 0 && x_j < V) {
            const float xv = row_logits[x_j];
            if (isfinite(xv) && is_in_tail(xv, x_j, row_vals[K - 1], row_ids[K - 1])) {
                const float raw_qx = expf((xv - row_max) * inv_t) / fmaxf(row_z, 1e-20f);
                q_x = fminf(1.0f, raw_qx / fmaxf(fi.target_mass, 1e-12f));
            }
        }

        const float p_x = (draft_probs != nullptr) ? fmaxf(draft_probs[j], 1e-12f) : 1.0f;
        float accept_ratio = q_x / p_x;
        if (ears_alpha > 0.0f && q_x > 0.0f) {
            accept_ratio *= (1.0f + ears_alpha * fi.norm_ent * 4.0f);
        }
        accept_ratio = fminf(1.0f, fmaxf(0.0f, accept_ratio));

        const float u_acc = rand_uniform01(step_seed, static_cast<uint64_t>(2 * j + 1));
        if (u_acc < accept_ratio) {
            out_accepted[j] = x_j;
            if (out_logprobs != nullptr) out_logprobs[j] = logf(fmaxf(q_x, 1e-30f));
            ++matched;
        } else {
            const float u_res = rand_uniform01(step_seed, static_cast<uint64_t>(2 * j + 2));
            if (!fi.has_tail) {
                float res_sum = 0.0f;
                for (int k = 0; k < fi.eff_k; ++k) {
                    if (k == match_pos) {
                        q_probs[k] = fmaxf(0.0f, q_probs[k] - p_x);
                    }
                    res_sum += q_probs[k];
                }
                int picked = 0;
                if (res_sum > 1e-12f) {
                    const float inv_r = 1.0f / res_sum;
                    __shared__ float r_probs[SAMPLE_MAX_K];
                    for (int k = 0; k < fi.eff_k; ++k) r_probs[k] = q_probs[k] * inv_r;
                    picked = sample_categorical(r_probs, fi.eff_k, u_res);
                } else {
                    picked = sample_categorical(q_probs, fi.eff_k, u_res);
                }
                out_accepted[j] = row_ids[picked];
                if (out_logprobs != nullptr) out_logprobs[j] = logf(fmaxf(q_probs[picked], 1e-30f));
            } else {
                // Full-vocab residual sampling (for deterministic p_x=1.0 draft, mass(x_j)=0 on reject)
                const float inv_tm = 1.0f / fmaxf(fi.target_mass, 1e-12f);
                const float u_scaled = u_res * fi.target_mass;
                if (u_scaled < fi.cum_mass) {
                    const int picked = sample_categorical(q_probs, fi.eff_k, u_scaled);
                    out_accepted[j] = row_ids[picked];
                    if (out_logprobs != nullptr) out_logprobs[j] = logf(fmaxf(q_probs[picked] * inv_tm, 1e-30f));
                } else {
                    float raw_p = 1e-30f;
                    const int32_t tok = sample_from_full_tail(
                        row_logits, V, row_vals[K - 1], row_ids[K - 1],
                        row_max, row_z, inv_t, u_scaled - fi.cum_mass, &raw_p);
                    out_accepted[j] = tok;
                    if (out_logprobs != nullptr) out_logprobs[j] = logf(fmaxf(raw_p * inv_tm, 1e-30f));
                }
            }
            out_matched[0] = matched;
            return;
        }
    }

    // All D draft tokens accepted: sample bonus token from position D
    const int bonus_base = D * SAMPLE_MAX_K;
    const float* b_vals = &g_samp_row_val[bonus_base];
    const int32_t* b_ids = &g_samp_row_idx[bonus_base];
    if (!isfinite(b_vals[0])) {
        out_accepted[D] = 0;
        if (out_logprobs != nullptr) out_logprobs[D] = 0.0f;
        out_matched[0] = D;
        return;
    }
    const float b_max = g_samp_row_max[D];
    const float b_z = g_samp_row_z[D];
    const FilterInfo bfi = filter_and_softmax_topk(
        b_vals, K, temperature, top_p, min_p, full_vocab, b_max, b_z, false, q_probs);
    const float u_bonus = rand_uniform01(step_seed, static_cast<uint64_t>(2 * D + 3));
    if (!bfi.has_tail) {
        const int picked = sample_categorical(q_probs, bfi.eff_k, u_bonus);
        out_accepted[D] = b_ids[picked];
        if (out_logprobs != nullptr) out_logprobs[D] = logf(fmaxf(q_probs[picked], 1e-30f));
    } else {
        const float inv_tm = 1.0f / fmaxf(bfi.target_mass, 1e-12f);
        const float u_scaled = u_bonus * bfi.target_mass;
        if (u_scaled < bfi.cum_mass) {
            const int picked = sample_categorical(q_probs, bfi.eff_k, u_scaled);
            out_accepted[D] = b_ids[picked];
            if (out_logprobs != nullptr) out_logprobs[D] = logf(fmaxf(q_probs[picked] * inv_tm, 1e-30f));
        } else {
            float raw_p = 1e-30f;
            const int32_t tok = sample_from_full_tail(
                target_logits + static_cast<size_t>(D) * V, V,
                b_vals[K - 1], b_ids[K - 1], b_max, b_z, inv_t, u_scaled - bfi.cum_mass, &raw_p);
            out_accepted[D] = tok;
            if (out_logprobs != nullptr) out_logprobs[D] = logf(fmaxf(raw_p * inv_tm, 1e-30f));
        }
    }
    out_matched[0] = D;
}

} // namespace

void launch_apply_penalties_and_bitmask_f32(
    float* d_logits,
    int32_t V,
    int32_t B,
    const int32_t* d_base_counts,
    const int32_t* d_draft_toks,
    const uint32_t* d_bitmask,
    int32_t bitmask_words_per_row,
    float repetition_penalty,
    float frequency_penalty,
    float presence_penalty,
    hipStream_t stream)
{
    if (B <= 0 || V <= 0) return;
    const bool has_pen = (repetition_penalty != 1.0f || frequency_penalty != 0.0f || presence_penalty != 0.0f);
    if (d_bitmask == nullptr && !has_pen) return;
    const dim3 block(256);
    const dim3 grid((V + 255) / 256, B);
    apply_penalties_and_bitmask_kernel<<<grid, block, 0, stream>>>(
        d_logits, V, d_base_counts, d_draft_toks, d_bitmask, bitmask_words_per_row,
        repetition_penalty, frequency_penalty, presence_penalty);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_sample_single_f32(
    const float* d_logits,
    int32_t V,
    const runtime::SamplingConfig& cfg,
    uint64_t step_seed,
    int32_t* d_out_tok,
    float* d_out_prob,
    hipStream_t stream,
    float* d_out_logprob)
{
    const bool full_vocab = !cfg.is_greedy() && (cfg.top_k <= 0 || cfg.top_k > SAMPLE_MAX_K);
    int32_t K = cfg.is_greedy() ? 1 : (full_vocab ? SAMPLE_MAX_K : cfg.top_k);
    if (K > SAMPLE_MAX_K) K = SAMPLE_MAX_K;
    if (K > V) K = V;

    const float inv_t = cfg.is_greedy() ? 0.0f : (1.0f / fmaxf(cfg.temperature, 1e-6f));
    const int n_chunks = (V > 4096) ? SAMPLE_CHUNKS : 1;
    const dim3 grid(n_chunks, 1, 1);
    extract_topk_rows_kernel<<<grid, 256, 0, stream>>>(d_logits, V, K, inv_t);
    ARKUNA_HIP_CHECK(hipGetLastError());

    sample_single_from_topk_kernel<<<1, 1, 0, stream>>>(
        d_logits, V, K, cfg.temperature, cfg.top_p, cfg.min_p, full_vocab && (K < V),
        step_seed, d_out_tok, d_out_prob, d_out_logprob);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

void launch_rejection_sample_batch_f32(
    const float* d_target_logits,
    const int32_t* d_draft_toks,
    const float* d_draft_probs,
    int32_t V,
    int32_t D,
    const runtime::SamplingConfig& cfg,
    uint64_t step_seed,
    int32_t* d_out_accepted,
    int32_t* d_out_matched,
    hipStream_t stream,
    float* d_out_logprobs)
{
    const int32_t B = D + 1;
    const bool full_vocab = !cfg.is_greedy() && (cfg.top_k <= 0 || cfg.top_k > SAMPLE_MAX_K);
    int32_t K = cfg.is_greedy() ? 1 : (full_vocab ? SAMPLE_MAX_K : cfg.top_k);
    if (K > SAMPLE_MAX_K) K = SAMPLE_MAX_K;
    if (K > V) K = V;

    const float inv_t = cfg.is_greedy() ? 0.0f : (1.0f / fmaxf(cfg.temperature, 1e-6f));
    const int n_chunks = (V > 4096) ? SAMPLE_CHUNKS : 1;
    const dim3 grid(n_chunks, B, 1);
    extract_topk_rows_kernel<<<grid, 256, 0, stream>>>(d_target_logits, V, K, inv_t);
    ARKUNA_HIP_CHECK(hipGetLastError());

    rejection_sample_from_topk_kernel<<<1, 1, 0, stream>>>(
        d_target_logits, V, d_draft_toks, d_draft_probs, D, K,
        cfg.temperature, cfg.top_p, cfg.min_p, full_vocab && (K < V),
        cfg.ears_alpha, step_seed, d_out_accepted, d_out_matched, d_out_logprobs);
    ARKUNA_HIP_CHECK(hipGetLastError());
}

} // namespace kernels
} // namespace arkuna
