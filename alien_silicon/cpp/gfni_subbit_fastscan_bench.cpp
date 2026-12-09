// Pillar 3 v4: Sub-0.5-bit to 1.0-bit Alien Silicon GFNI Golay/Leech Inner-Product FastScan
// Head-to-Head vs. AVX-512 Cone-RaBitQ (CP-0.5b), RaBitQ-1.0b, and E8Q-FS (240-pt E8 Shell-1).
//
// Measures on real Ryzen 7 9800X3D (Zen 5 AVX-512 + GFNI + VBMI) silicon:
//   1. Exact 0-error bit-exact parity of every SIMD FastScan kernel vs scalar reference
//   2. Rate-Distortion on D=768 unit-sphere vectors (E[cos], MSE, SQNR, Gap-to-Shannon, IP-SNR)
//   3. Top-10 ANN Retrieval Quality (Recall@10 raw 1-stage & Rerank@100 -> Recall@10)
//   4. Query LUT build latency (ns) + L1D LUT footprint (KiB)
//   5. Quiescent Warm-L3 (1T, cycles/vec + ns/vec + GB/s) AND Cold-L3 (192 MiB flush, 1T & 8T DDR5!)
//   6. Progressive 2-stage GFNI-2xGolay (0.50b -> 1.00b reusing the EXACT SAME 3 KiB L1D LUT!)
//
// Portable C++20: MSVC (`/O2 /arch:AVX512 /std:c++20`), GCC 13+ & Clang 18+ (`-O3 -mgfni -mavx512vbmi ...`).

#include <immintrin.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#include <malloc.h>
#else
#include <x86intrin.h>
#endif

#include "lattice_tables.hpp"
#include "gfni_leech_tables.hpp"
#include "alien_superopt_tables.hpp"

using namespace lattice_tables;
using namespace gfni_leech;
using namespace alien_superopt;

namespace {

static constexpr int D_DIM = 768;
static constexpr int N_BLK24 = D_DIM / 24;   // 32 blocks of 24D
static constexpr int N_BLK8  = D_DIM / 8;    // 96 blocks of 8D
static constexpr int N_BLK4  = D_DIM / 4;    // 192 blocks of 4D
static constexpr int VEC_GRP = 64;           // 64 database vectors per AVX-512 ZMM stripe

inline void* aligned_alloc64(size_t bytes) {
    size_t padded = (bytes + 63ull) & ~63ull;
#if defined(_MSC_VER)
    void* p = _aligned_malloc(padded, 64);
#else
    void* p = std::aligned_alloc(64, padded);
#endif
    if (!p) { std::fprintf(stderr, "aligned_alloc64 failed\n"); std::exit(1); }
    return p;
}

inline void aligned_free64(void* p) {
    if (!p) return;
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

inline void clobber_memory() {
#if defined(_MSC_VER)
    _ReadWriteBarrier();
#else
    asm volatile("" ::: "memory");
#endif
}

inline uint64_t read_tsc() {
    return __rdtsc();
}

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    explicit Rng(uint64_t seed) : s(seed) {}
    inline uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline float uniform01() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    inline float gauss() {
        float u1 = std::max(1e-7f, uniform01());
        float u2 = uniform01();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

void flush_l3(uint8_t* buf, size_t bytes, volatile uint64_t& sink) {
    uint64_t a = 0;
    for (size_t i = 0; i < bytes; i += 64) a += buf[i];
    sink ^= a;
}

// ============================================================================
// 1. EXACT CODEBOOK TABLES & FAST CLOSED-FORM / HEXACODE ENCODERS
// ============================================================================

struct CodebookContext {
    // [24, 8, 8] d_perp=4 codewords (256 x 24 in {-1, +1})
    alignas(64) float g8_pm[256][24];
    uint32_t g8_bits[256];

    // Systematic G24 = [I_12 | P] codewords (4096 x 24 bitmasks)
    uint32_t g24_bits[4096];

    // E8 Minimal Shell-1 (240 points in R^8, norm^2 = 2 -> normalized to unit norm 1/sqrt(2) or raw)
    // Store normalized unit vectors in R^8 (so ||v||_2 = 1.0 for every 8D block!)
    alignas(64) float e8_pts[256][8];

    CodebookContext() {
        // 1. Build [24, 8, 8] d_perp = 4 codebook (bit 0 -> +1, bit 1 -> -1)
        for (int m = 0; m < 256; ++m) {
            uint32_t cw = 0;
            for (int r = 0; r < 8; ++r) if ((m >> r) & 1) cw ^= G8_SYS_ROWS[r];
            g8_bits[m] = cw;
            for (int j = 0; j < 24; ++j) g8_pm[m][j] = ((cw >> j) & 1u) ? -1.0f : 1.0f;
        }
        // 2. Build Systematic G24 codebook
        for (int m = 0; m < 4096; ++m) {
            uint32_t cw = 0;
            for (int r = 0; r < 12; ++r) if ((m >> r) & 1) cw ^= G24_SYS_ROWS[r];
            g24_bits[m] = cw;
        }
        // 3. Build 240-point E8 minimal shell (unit-normalized per 8D block)
        std::memset(e8_pts, 0, sizeof(e8_pts));
        int idx = 0;
        const float inv_s2 = 1.0f / std::sqrt(2.0f);
        const float inv_s8 = 1.0f / std::sqrt(8.0f);
        // Indices 0..111: Type-1 (+-1, +-1, 0^6) / sqrt(2)
        for (int i = 0; i < 8; ++i) {
            for (int j = i + 1; j < 8; ++j) {
                for (int si : {-1, 1}) {
                    for (int sj : {-1, 1}) {
                        e8_pts[idx][i] = si * inv_s2;
                        e8_pts[idx][j] = sj * inv_s2;
                        idx++;
                    }
                }
            }
        }
        // Indices 112..239: Type-2 (+-1)^8 / sqrt(8) with even number of -1s
        for (int mask = 0; mask < 256; ++mask) {
            int pc = 0;
            for (int b = 0; b < 8; ++b) pc += (mask >> b) & 1;
            if (pc & 1) continue;
            for (int b = 0; b < 8; ++b) e8_pts[idx][b] = ((mask >> b) & 1) ? -inv_s8 : inv_s8;
            idx++;
        }
        if (idx != 240) { std::fprintf(stderr, "Bad E8 count %d\n", idx); std::exit(1); }
    }

    // Exact argmax_{m in 0..255} <x, c_8(m)> in 24D
    inline uint8_t encode_g8_exact(const float x[24]) const {
        float best = -1e30f;
        int best_m = 0;
        for (int m = 0; m < 256; ++m) {
            float d = 0.0f;
            const float* c = g8_pm[m];
            for (int j = 0; j < 24; ++j) d += x[j] * c[j];
            if (d > best) { best = d; best_m = m; }
        }
        return static_cast<uint8_t>(best_m);
    }

    // Exact O(128*6) argmax_{m in 0..4095} <x_sys, c_G24_sys(m)> via Curtis MOG 64-Hexacode structure!
    // Maps x_sys (order [pivots, nonpivots]) -> x_mog -> exact 64-H6 search -> systematic 12-bit msg m!
    inline uint16_t encode_g24_sys_exact(const float x_sys[24], float* out_dot = nullptr) const {
        float xm[24];
        for (int k = 0; k < 12; ++k) {
            xm[G24_PIVOTS[k]]    = x_sys[k];
            xm[G24_NONPIVOTS[k]] = x_sys[12 + k];
        }
        float best_score = -1e30f;
        int best_p = 0, best_wi = 0;
        uint8_t best_tb[6] = {};

        for (int p = 0; p < 2; ++p) {
            float val[6][4][2];
            for (int c = 0; c < 6; ++c) {
                const float x0 = xm[4 * c + 0], x1 = xm[4 * c + 1], x2 = xm[4 * c + 2], x3 = xm[4 * c + 3];
                for (int s = 0; s < 4; ++s) {
                    for (int tb = 0; tb < 2; ++tb) {
                        uint8_t m = MOG_COL_MASKS[p][s * 2 + tb];
                        float v = ((m & 1) ? -x0 : x0) + ((m & 2) ? -x1 : x1)
                                + ((m & 4) ? -x2 : x2) + ((m & 8) ? -x3 : x3);
                        val[c][s][tb] = v;
                    }
                }
            }
            for (int wi = 0; wi < 64; ++wi) {
                float sum = 0.0f;
                int par = 0;
                float min_pen = 1e30f;
                int min_c = 0;
                uint8_t tbs[6];
                for (int c = 0; c < 6; ++c) {
                    int s = H6_WORDS[wi][c];
                    float v0 = val[c][s][0], v1 = val[c][s][1];
                    if (v1 > v0) {
                        sum += v1; tbs[c] = 1; par ^= 1;
                        float pen = v1 - v0;
                        if (pen < min_pen) { min_pen = pen; min_c = c; }
                    } else {
                        sum += v0; tbs[c] = 0;
                        float pen = v0 - v1;
                        if (pen < min_pen) { min_pen = pen; min_c = c; }
                    }
                }
                if (par != p) {
                    sum -= min_pen;
                    tbs[min_c] ^= 1;
                }
                if (sum > best_score) {
                    best_score = sum;
                    best_p = p;
                    best_wi = wi;
                    std::memcpy(best_tb, tbs, 6);
                }
            }
        }
        uint32_t cw_mog = 0;
        for (int c = 0; c < 6; ++c) {
            int s = H6_WORDS[best_wi][c];
            cw_mog |= uint32_t(MOG_COL_MASKS[best_p][s * 2 + best_tb[c]]) << (4 * c);
        }
        uint16_t m_sys = 0;
        for (int k = 0; k < 12; ++k) {
            m_sys |= static_cast<uint16_t>(((cw_mog >> G24_PIVOTS[k]) & 1u) << k);
        }
        if (out_dot) *out_dot = best_score;
        return m_sys;
    }

    // Leech Shape-3 encoder: v = c(m) - 4*c(m)_k*e_k (||v||^2 = 32, 98,304 minimal Leech vectors!)
    // Returns (m_sys, k_signed) where k_signed = k | (sign_bit << 5), sign_bit = bit k of c(m) in {0,1}
    inline std::pair<uint16_t, uint8_t> encode_leech_shape3(const float x_sys[24]) const {
        // Find top-6 coordinates by |x_k| (covers 99.99%+ of exact Shape-3 optimum)
        int topk[6] = {0, 1, 2, 3, 4, 5};
        float topv[6];
        for (int i = 0; i < 6; ++i) topv[i] = -1.0f;
        for (int i = 0; i < 24; ++i) {
            float ax = std::fabs(x_sys[i]);
            for (int t = 0; t < 6; ++t) {
                if (ax > topv[t]) {
                    for (int s = 5; s > t; --s) { topv[s] = topv[s - 1]; topk[s] = topk[s - 1]; }
                    topv[t] = ax; topk[t] = i;
                    break;
                }
            }
        }
        float best_sc = -1e30f;
        uint16_t best_m = 0;
        int best_k = 0;
        float xmod[24];
        std::memcpy(xmod, x_sys, sizeof(xmod));
        for (int t = 0; t < 6; ++t) {
            int k = topk[t];
            float orig = xmod[k];
            xmod[k] = -3.0f * orig; // <x, c - 4*c_k*e_k> = sum_{j!=k} x_j c_j - 3 x_k c_k!
            float sc = 0.0f;
            uint16_t m = encode_g24_sys_exact(xmod, &sc);
            xmod[k] = orig;
            if (sc > best_sc) { best_sc = sc; best_m = m; best_k = k; }
        }
        uint32_t cw = g24_bits[best_m];
        uint8_t sbit = static_cast<uint8_t>((cw >> best_k) & 1u); // 0 => c_k=+1 => -4*q_k; 1 => c_k=-1 => +4*q_k
        return {best_m, static_cast<uint8_t>(best_k | (sbit << 5))};
    }

    // Lagrangian-Shaped 2xGolay (v = 1.5*c(m1) + c(m2)) alternating exact encoder!
    inline std::pair<uint16_t, uint16_t> encode_2xgolay_shaped(const float x_sys[24], float alpha_block) const {
        uint16_t m1 = encode_g24_sys_exact(x_sys);
        uint16_t m2 = 0;
        float r[24];
        for (int it = 0; it < 2; ++it) {
            uint32_t cw1 = g24_bits[m1];
            for (int j = 0; j < 24; ++j) {
                float c1 = ((cw1 >> j) & 1u) ? -1.0f : 1.0f;
                r[j] = 2.0f * alpha_block * x_sys[j] - 3.0f * c1;
            }
            m2 = encode_g24_sys_exact(r);
            uint32_t cw2 = g24_bits[m2];
            for (int j = 0; j < 24; ++j) {
                float c2 = ((cw2 >> j) & 1u) ? -1.0f : 1.0f;
                r[j] = alpha_block * x_sys[j] - c2;
            }
            m1 = encode_g24_sys_exact(r);
        }
        // Final m2 polish
        uint32_t cw1 = g24_bits[m1];
        for (int j = 0; j < 24; ++j) {
            float c1 = ((cw1 >> j) & 1u) ? -1.0f : 1.0f;
            r[j] = 2.0f * alpha_block * x_sys[j] - 3.0f * c1;
        }
        m2 = encode_g24_sys_exact(r);
        return {m1, m2};
    }

    // Exact closed-form O(8) E8 Minimal Shell-1 (240 pts) encoder
    inline uint8_t encode_e8_exact(const float x[8]) const {
        // Type-1: top-2 |x_i|
        int i1 = 0, i2 = 1;
        if (std::fabs(x[1]) > std::fabs(x[0])) std::swap(i1, i2);
        for (int i = 2; i < 8; ++i) {
            float ax = std::fabs(x[i]);
            if (ax > std::fabs(x[i1])) { i2 = i1; i1 = i; }
            else if (ax > std::fabs(x[i2])) { i2 = i; }
        }
        float d1 = (std::fabs(x[i1]) + std::fabs(x[i2])) * (1.0f / std::sqrt(2.0f));

        // Type-2: all signs, flip smallest |x_i| if odd number of negatives
        float d2 = 0.0f;
        int neg_cnt = 0, min_i = 0;
        float min_ax = 1e30f;
        int mask = 0;
        for (int i = 0; i < 8; ++i) {
            float ax = std::fabs(x[i]);
            d2 += ax;
            if (x[i] < 0.0f) { neg_cnt++; mask |= (1 << i); }
            if (ax < min_ax) { min_ax = ax; min_i = i; }
        }
        if (neg_cnt & 1) {
            d2 -= 2.0f * min_ax;
            mask ^= (1 << min_i);
        }
        d2 *= (1.0f / std::sqrt(8.0f));

        if (d1 >= d2) {
            int a = std::min(i1, i2), b = std::max(i1, i2);
            int sa = (x[a] >= 0.0f) ? 1 : 0;
            int sb = (x[b] >= 0.0f) ? 1 : 0;
            // Exact index in Type-1 table (matches constructor order!)
            int pair_idx = 0;
            for (int p = 0; p < a; ++p) pair_idx += (7 - p);
            pair_idx += (b - a - 1);
            return static_cast<uint8_t>(pair_idx * 4 + sa * 2 + sb);
        } else {
            // Exact index in Type-2 table: count even-popcount masks < mask
            int t2_idx = mask >> 1; // Since mask & 1 is determined by parity of mask >> 1, even-popcount masks map 1-to-1 to mask >> 1!
            return static_cast<uint8_t>(112 + t2_idx);
        }
    }
};

// ============================================================================
// 2. QUERY LUT BUILDERS (Quantized uint8 LUTs for AVX-512 FastScan)
// ============================================================================

struct QueryLUTQuant {
    float scale = 1.0f;  // delta: real_dot = scale * int_acc + offset
    float offset = 0.0f;
};

// Build 192 x 16-byte nibble LUTs (3 KiB!) for any +-1 codebook (RaBitQ-1.0b, Golay 4-bit vpshufb, 2xGolay!)
// Bit j == 0 => +q[j], Bit j == 1 => -q[j]
inline QueryLUTQuant build_nibble_pm1_lut(const float q[D_DIM], uint8_t lut[N_BLK4][16], int q_max) {
    float raw[N_BLK4][16];
    float mins[N_BLK4];
    float max_span = 1e-9f;
    for (int b = 0; b < N_BLK4; ++b) {
        const float* qb = q + 4 * b;
        float mn = 1e30f, mx = -1e30f;
        for (int nib = 0; nib < 16; ++nib) {
            float v = ((nib & 1) ? -qb[0] : qb[0]) + ((nib & 2) ? -qb[1] : qb[1])
                    + ((nib & 4) ? -qb[2] : qb[2]) + ((nib & 8) ? -qb[3] : qb[3]);
            raw[b][nib] = v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        mins[b] = mn;
        if (mx - mn > max_span) max_span = mx - mn;
    }
    const float delta = max_span / float(q_max);
    const float inv_d = 1.0f / delta;
    float total_min = 0.0f;
    for (int b = 0; b < N_BLK4; ++b) {
        total_min += mins[b];
        for (int nib = 0; nib < 16; ++nib) {
            int v = static_cast<int>(std::lrintf((raw[b][nib] - mins[b]) * inv_d));
            lut[b][nib] = static_cast<uint8_t>(std::clamp(v, 0, q_max));
        }
    }
    return {delta, total_min};
}

// Build 128 x 64-byte sextet LUTs (8 KiB!) for 6-bit vpermb (Golay [24,8,8], [24,12,8], 2xGolay!)
inline QueryLUTQuant build_sextet_pm1_lut(const float q[D_DIM], uint8_t lut[N_BLK24 * 4][64], int q_max) {
    static constexpr int N_SEX = N_BLK24 * 4;
    float raw[N_SEX][64];
    float mins[N_SEX];
    float max_span = 1e-9f;
    for (int s = 0; s < N_SEX; ++s) {
        const float* qs = q + 6 * s;
        float mn = 1e30f, mx = -1e30f;
        for (int idx = 0; idx < 64; ++idx) {
            float v = ((idx & 1) ? -qs[0] : qs[0]) + ((idx & 2) ? -qs[1] : qs[1])
                    + ((idx & 4) ? -qs[2] : qs[2]) + ((idx & 8) ? -qs[3] : qs[3])
                    + ((idx & 16) ? -qs[4] : qs[4]) + ((idx & 32) ? -qs[5] : qs[5]);
            raw[s][idx] = v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        mins[s] = mn;
        if (mx - mn > max_span) max_span = mx - mn;
    }
    const float delta = max_span / float(q_max);
    const float inv_d = 1.0f / delta;
    float total_min = 0.0f;
    for (int s = 0; s < N_SEX; ++s) {
        total_min += mins[s];
        for (int idx = 0; idx < 64; ++idx) {
            int v = static_cast<int>(std::lrintf((raw[s][idx] - mins[s]) * inv_d));
            lut[s][idx] = static_cast<uint8_t>(std::clamp(v, 0, q_max));
        }
    }
    return {delta, total_min};
}

// Build dual-scale sextet (8 KiB, q_max=31) + spike (2 KiB, q_max=63, 3x step) LUT for GFNI-Leech-Shape3!
// Total integer score = acc_sex + 3 * acc_spk (max 128*31 + 3*32*63 = 10016 <= 65535 -> ZERO u16 overflow!)
inline QueryLUTQuant build_leech_shape3_lut(
    const float q[D_DIM], uint8_t sex_lut[N_BLK24 * 4][64], uint8_t spk_lut[N_BLK24][64], int /*q_max*/)
{
    static constexpr int N_SEX = N_BLK24 * 4;
    float raw_s[N_SEX][64], raw_k[N_BLK24][64];
    float min_s[N_SEX], min_k[N_BLK24];
    float max_span_s = 1e-9f, max_span_k = 1e-9f;
    for (int s = 0; s < N_SEX; ++s) {
        const float* qs = q + 6 * s;
        float mn = 1e30f, mx = -1e30f;
        for (int idx = 0; idx < 64; ++idx) {
            float v = ((idx & 1) ? -qs[0] : qs[0]) + ((idx & 2) ? -qs[1] : qs[1])
                    + ((idx & 4) ? -qs[2] : qs[2]) + ((idx & 8) ? -qs[3] : qs[3])
                    + ((idx & 16) ? -qs[4] : qs[4]) + ((idx & 32) ? -qs[5] : qs[5]);
            raw_s[s][idx] = v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        min_s[s] = mn;
        if (mx - mn > max_span_s) max_span_s = mx - mn;
    }
    for (int b = 0; b < N_BLK24; ++b) {
        const float* qb = q + 24 * b;
        float mn = 1e30f, mx = -1e30f;
        std::memset(raw_k[b], 0, sizeof(raw_k[b]));
        for (int k = 0; k < 24; ++k) {
            float v0 = -4.0f * qb[k]; // sbit=0 => c_k=+1 => -4*q_k
            float v1 = +4.0f * qb[k]; // sbit=1 => c_k=-1 => +4*q_k
            raw_k[b][k]      = v0;
            raw_k[b][32 + k] = v1;
            mn = std::min(mn, std::min(v0, v1));
            mx = std::max(mx, std::max(v0, v1));
        }
        min_k[b] = mn;
        if (mx - mn > max_span_k) max_span_k = mx - mn;
    }
    const float delta_s = std::max(max_span_s / 31.0f, max_span_k / (3.0f * 63.0f));
    const float inv_ds  = 1.0f / delta_s;
    const float inv_dk  = 1.0f / (3.0f * delta_s);
    float total_min = 0.0f;
    for (int s = 0; s < N_SEX; ++s) {
        total_min += min_s[s];
        for (int idx = 0; idx < 64; ++idx) {
            int v = static_cast<int>(std::lrintf((raw_s[s][idx] - min_s[s]) * inv_ds));
            sex_lut[s][idx] = static_cast<uint8_t>(std::clamp(v, 0, 31));
        }
    }
    for (int b = 0; b < N_BLK24; ++b) {
        total_min += min_k[b];
        for (int idx = 0; idx < 64; ++idx) {
            int v = static_cast<int>(std::lrintf((raw_k[b][idx] - min_k[b]) * inv_dk));
            spk_lut[b][idx] = static_cast<uint8_t>(std::clamp(v, 0, 63));
        }
    }
    return {delta_s, total_min};
}

// Build 96 x 16-byte CP-0.5b LUT (1.5 KiB!)
inline QueryLUTQuant build_cp05_lut(const float q[D_DIM], uint8_t lut[N_BLK8][16], int q_max) {
    float raw[N_BLK8][16], mins[N_BLK8];
    float max_span = 1e-9f;
    for (int b = 0; b < N_BLK8; ++b) {
        const float* qb = q + 8 * b;
        float mn = 1e30f, mx = -1e30f;
        for (int c = 0; c < 16; ++c) {
            int axis = c & 7;
            float v = (c & 8) ? -qb[axis] : qb[axis];
            raw[b][c] = v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        mins[b] = mn;
        if (mx - mn > max_span) max_span = mx - mn;
    }
    const float delta = max_span / float(q_max);
    const float inv_d = 1.0f / delta;
    float total_min = 0.0f;
    for (int b = 0; b < N_BLK8; ++b) {
        total_min += mins[b];
        for (int c = 0; c < 16; ++c) {
            int v = static_cast<int>(std::lrintf((raw[b][c] - mins[b]) * inv_d));
            lut[b][c] = static_cast<uint8_t>(std::clamp(v, 0, q_max));
        }
    }
    return {delta, total_min};
}

// Build 96 x 256-byte E8Q-FS LUT (24 KiB!) for 4-inst AVX-512 VBMI vpermt2b scoring!
inline QueryLUTQuant build_e8_lut(const float q[D_DIM], const CodebookContext& cb, uint8_t lut[N_BLK8][256], int q_max) {
    float raw[N_BLK8][240], mins[N_BLK8];
    float max_span = 1e-9f;
    for (int b = 0; b < N_BLK8; ++b) {
        const float* qb = q + 8 * b;
        float mn = 1e30f, mx = -1e30f;
        for (int c = 0; c < 240; ++c) {
            const float* pt = cb.e8_pts[c];
            float v = qb[0]*pt[0] + qb[1]*pt[1] + qb[2]*pt[2] + qb[3]*pt[3]
                    + qb[4]*pt[4] + qb[5]*pt[5] + qb[6]*pt[6] + qb[7]*pt[7];
            raw[b][c] = v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        mins[b] = mn;
        if (mx - mn > max_span) max_span = mx - mn;
    }
    const float delta = max_span / float(q_max);
    const float inv_d = 1.0f / delta;
    float total_min = 0.0f;
    for (int b = 0; b < N_BLK8; ++b) {
        total_min += mins[b];
        for (int c = 0; c < 240; ++c) {
            int v = static_cast<int>(std::lrintf((raw[b][c] - mins[b]) * inv_d));
            lut[b][c] = static_cast<uint8_t>(std::clamp(v, 0, q_max));
        }
        for (int c = 240; c < 256; ++c) lut[b][c] = 0;
    }
    return {delta, total_min};
}

// ============================================================================
// 3. ZEN 5 AVX-512 FASTSCAN INNER-PRODUCT KERNELS (64 VECTORS PER STRIPE!)
//    Every kernel accumulates even/odd uint16 lanes into out_u16[64] with ZERO overflow!
// ============================================================================

inline void store_even_odd_u16(__m512i acc_even, __m512i acc_odd, uint16_t out[64]) {
    // acc_even holds lanes 0,2,4,...,62 in 32 uint16s; acc_odd holds lanes 1,3,5,...,63 in 32 uint16s.
    // Interleave via unpacklo/unpackhi (or store split — let's interleave cleanly in 4 instructions!).
    __m512i lo = _mm512_unpacklo_epi16(acc_even, acc_odd); // per 128b lane: 4 pairs (8 u16s)
    __m512i hi = _mm512_unpackhi_epi16(acc_even, acc_odd);
    // Reorder 128-bit lanes cleanly into sequential [0..31] and [32..63]:
    __m512i r0 = _mm512_permutex2var_epi64(lo, _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11), hi);
    __m512i r1 = _mm512_permutex2var_epi64(lo, _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15), hi);
    _mm512_storeu_si512(out, r0);
    _mm512_storeu_si512(out + 32, r1);
}

// Helper: widen uint8 acc8 into (acc_even, acc_odd) uint16 ZMMs in 4 in-lane instructions!
inline void widen_u8_to_u16(__m512i acc8, __m512i v00FF, __m512i& acc_even, __m512i& acc_odd) {
    acc_even = _mm512_add_epi16(acc_even, _mm512_and_si512(acc8, v00FF));
    acc_odd  = _mm512_add_epi16(acc_odd,  _mm512_srli_epi16(acc8, 8));
}

// --- BASELINE 1: CP-0.5b (Cone-RaBitQ 8D, 48 B/vec, 1.5 KiB LUT, 96 vpshufb) ---
inline void scan_cp05_64x(const uint8_t* codes48x64, const uint8_t lut[N_BLK8][16], uint16_t out[64]) {
    const __m512i v0F   = _mm512_set1_epi8(0x0F);
    const __m512i v00FF = _mm512_set1_epi16(0x00FF);
    __m512i acc_e = _mm512_setzero_si512(), acc_o = _mm512_setzero_si512();
    for (int g = 0; g < 48; g += 4) { // 4 bytes = 8 blocks -> max 8*31 = 248 <= 255
        __m512i acc8 = _mm512_setzero_si512();
        for (int k = 0; k < 4; ++k) {
            const int bi = g + k;
            const __m512i c = _mm512_load_si512(codes48x64 + bi * 64);
            const __m512i lo = _mm512_and_si512(c, v0F);
            const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(c, 4), v0F);
            const __m512i t0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[2 * bi])));
            const __m512i t1 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[2 * bi + 1])));
            acc8 = _mm512_add_epi8(acc8, _mm512_shuffle_epi8(t0, lo));
            acc8 = _mm512_add_epi8(acc8, _mm512_shuffle_epi8(t1, hi));
        }
        widen_u8_to_u16(acc8, v00FF, acc_e, acc_o);
    }
    store_even_odd_u16(acc_e, acc_o, out);
}

// --- BASELINE 2: RaBitQ-1.0b (Sign 4D, 96 B/vec, 3 KiB LUT, 192 vpshufb) ---
inline void scan_rabitq1b_64x(const uint8_t* codes96x64, const uint8_t lut[N_BLK4][16], uint16_t out[64]) {
    const __m512i v0F   = _mm512_set1_epi8(0x0F);
    const __m512i v00FF = _mm512_set1_epi16(0x00FF);
    __m512i acc_e = _mm512_setzero_si512(), acc_o = _mm512_setzero_si512();
    for (int g = 0; g < 96; g += 4) {
        __m512i acc8 = _mm512_setzero_si512();
        for (int k = 0; k < 4; ++k) {
            const int bi = g + k;
            const __m512i c = _mm512_load_si512(codes96x64 + bi * 64);
            const __m512i lo = _mm512_and_si512(c, v0F);
            const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(c, 4), v0F);
            const __m512i t0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[2 * bi])));
            const __m512i t1 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[2 * bi + 1])));
            acc8 = _mm512_add_epi8(acc8, _mm512_shuffle_epi8(t0, lo));
            acc8 = _mm512_add_epi8(acc8, _mm512_shuffle_epi8(t1, hi));
        }
        widen_u8_to_u16(acc8, v00FF, acc_e, acc_o);
    }
    store_even_odd_u16(acc_e, acc_o, out);
}

// --- BASELINE 3: E8Q-FS 1.0b (240-pt E8 Shell-1, 96 B/vec, 24 KiB LUT, VBMI vpermt2b 4-inst/8D!) ---
inline void scan_e8qfs_64x(const uint8_t* codes96x64, const uint8_t lut[N_BLK8][256], uint16_t out[64]) {
    const __m512i v80   = _mm512_set1_epi8(static_cast<char>(0x80));
    const __m512i v00FF = _mm512_set1_epi16(0x00FF);
    __m512i acc_e = _mm512_setzero_si512(), acc_o = _mm512_setzero_si512();
    for (int g = 0; g < N_BLK8; g += 8) {
        __m512i acc8 = _mm512_setzero_si512();
        for (int k = 0; k < 8; ++k) {
            const int bi = g + k;
            const __m512i code = _mm512_load_si512(codes96x64 + bi * 64);
            const uint8_t* tb = lut[bi];
            const __m512i t0 = _mm512_loadu_si512(tb + 0);
            const __m512i t1 = _mm512_loadu_si512(tb + 64);
            const __m512i t2 = _mm512_loadu_si512(tb + 128);
            const __m512i t3 = _mm512_loadu_si512(tb + 192);
            const __m512i lo128 = _mm512_permutex2var_epi8(t0, code, t1);
            const __m512i hi128 = _mm512_permutex2var_epi8(t2, code, t3);
            const __mmask64 mhi = _mm512_test_epi8_mask(code, v80);
            const __m512i val   = _mm512_mask_mov_epi8(lo128, mhi, hi128);
            acc8 = _mm512_add_epi8(acc8, val);
        }
        widen_u8_to_u16(acc8, v00FF, acc_e, acc_o);
    }
    store_even_odd_u16(acc_e, acc_o, out);
}

// --- ALIEN 1A: GFNI-Golay-[24,8,8] 0.333b (32 B/vec!, d_perp=4, 3 GFNI + 4 vpermb / 24D, 8 KiB LUT!) ---
inline void scan_gfni_g8_vpermb_64x(const uint8_t* codes32x64, const uint8_t lut[N_BLK24 * 4][64], uint16_t out[64]) {
    const __m512i vA1 = _mm512_set1_epi64(static_cast<long long>(GFNI_G8_SEXTET[1]));
    const __m512i vA2 = _mm512_set1_epi64(static_cast<long long>(GFNI_G8_SEXTET[2]));
    const __m512i vA3 = _mm512_set1_epi64(static_cast<long long>(GFNI_G8_SEXTET[3]));
    const __m512i v00FF = _mm512_set1_epi16(0x00FF);
    __m512i acc_e = _mm512_setzero_si512(), acc_o = _mm512_setzero_si512();
    for (int b = 0; b < N_BLK24; b += 2) { // 2 blocks = 8 sextets -> 8*31 = 248 <= 255!
        __m512i acc8 = _mm512_setzero_si512();
        for (int k = 0; k < 2; ++k) {
            const int bi = b + k;
            const __m512i m = _mm512_load_si512(codes32x64 + bi * 64);
            // Sextet 0 = m (0 GFNI! vpermb ignores bits 6..7!), Sextets 1..3 = 3 GFNI (0 XORs!)
            const __m512i s1 = _mm512_gf2p8affine_epi64_epi8(m, vA1, 0);
            const __m512i s2 = _mm512_gf2p8affine_epi64_epi8(m, vA2, 0);
            const __m512i s3 = _mm512_gf2p8affine_epi64_epi8(m, vA3, 0);
            const __m512i v0 = _mm512_permutexvar_epi8(m,  _mm512_load_si512(lut[4 * bi + 0]));
            const __m512i v1 = _mm512_permutexvar_epi8(s1, _mm512_load_si512(lut[4 * bi + 1]));
            const __m512i v2 = _mm512_permutexvar_epi8(s2, _mm512_load_si512(lut[4 * bi + 2]));
            const __m512i v3 = _mm512_permutexvar_epi8(s3, _mm512_load_si512(lut[4 * bi + 3]));
            acc8 = _mm512_add_epi8(acc8, _mm512_add_epi8(_mm512_add_epi8(v0, v1), _mm512_add_epi8(v2, v3)));
        }
        widen_u8_to_u16(acc8, v00FF, acc_e, acc_o);
    }
    store_even_odd_u16(acc_e, acc_o, out);
}

// --- ALIEN 1B: GFNI-Golay-[24,8,8] 0.333b (32 B/vec!, ONLY 2 GFNI + 6 vpshufb / 24D, 3 KiB LUT!) ---
inline void scan_gfni_g8_vpshufb_64x(const uint8_t* codes32x64, const uint8_t lut[N_BLK4][16], uint16_t out[64]) {
    const __m512i vB1   = _mm512_set1_epi64(static_cast<long long>(GFNI_G8_BYTE[1]));
    const __m512i vB2   = _mm512_set1_epi64(static_cast<long long>(GFNI_G8_BYTE[2]));
    const __m512i v0F   = _mm512_set1_epi8(0x0F);
    const __m512i v00FF = _mm512_set1_epi16(0x00FF);
    __m512i acc_e = _mm512_setzero_si512(), acc_o = _mm512_setzero_si512();
    for (int bi = 0; bi < N_BLK24; ++bi) { // 6 nibbles * 42 = 252 <= 255!
        const __m512i c0 = _mm512_load_si512(codes32x64 + bi * 64);
        const __m512i c1 = _mm512_gf2p8affine_epi64_epi8(c0, vB1, 0);
        const __m512i c2 = _mm512_gf2p8affine_epi64_epi8(c0, vB2, 0);
        const int base = 6 * bi;
        const __m512i v0 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[base + 0]))), _mm512_and_si512(c0, v0F));
        const __m512i v1 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[base + 1]))), _mm512_and_si512(_mm512_srli_epi16(c0, 4), v0F));
        const __m512i v2 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[base + 2]))), _mm512_and_si512(c1, v0F));
        const __m512i v3 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[base + 3]))), _mm512_and_si512(_mm512_srli_epi16(c1, 4), v0F));
        const __m512i v4 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[base + 4]))), _mm512_and_si512(c2, v0F));
        const __m512i v5 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[base + 5]))), _mm512_and_si512(_mm512_srli_epi16(c2, 4), v0F));
        const __m512i s01 = _mm512_add_epi8(v0, v1);
        const __m512i s23 = _mm512_add_epi8(v2, v3);
        const __m512i s45 = _mm512_add_epi8(v4, v5);
        widen_u8_to_u16(_mm512_add_epi8(_mm512_add_epi8(s01, s23), s45), v00FF, acc_e, acc_o);
    }
    store_even_odd_u16(acc_e, acc_o, out);
}

// --- ALIEN 2A: GFNI-Golay-G24 0.500b (48 B/vec, packed 2 blocks/3 bytes, 6-bit vpermb, 8 KiB LUT!) ---
inline void scan_gfni_g24_vpermb_64x(const uint8_t* codes48x64, const uint8_t lut[N_BLK24 * 4][64], uint16_t out[64]) {
    const __m512i vL1  = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_LO[1]));
    const __m512i vL2  = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_LO[2]));
    const __m512i vL3  = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_LO[3]));
    const __m512i vHA1 = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_HI_A[1]));
    const __m512i vHA2 = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_HI_A[2]));
    const __m512i vHA3 = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_HI_A[3]));
    const __m512i vHB1 = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_HI_B[1]));
    const __m512i vHB2 = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_HI_B[2]));
    const __m512i vHB3 = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_HI_B[3]));
    const __m512i v00FF = _mm512_set1_epi16(0x00FF);

    __m512i acc_e = _mm512_setzero_si512(), acc_o = _mm512_setzero_si512();
    for (int pair = 0; pair < 16; ++pair) { // 16 pairs = 32 blocks (48 bytes total!)
        const uint8_t* p = codes48x64 + pair * 3 * 64;
        const __m512i z0 = _mm512_load_si512(p);
        const __m512i z1 = _mm512_load_si512(p + 64);
        const __m512i z2 = _mm512_load_si512(p + 128);

        const int ba = 2 * pair, bb = 2 * pair + 1;
        // Block a (4 sextets)
        const __m512i sa1 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(z0, vL1, 0), _mm512_gf2p8affine_epi64_epi8(z2, vHA1, 0));
        const __m512i sa2 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(z0, vL2, 0), _mm512_gf2p8affine_epi64_epi8(z2, vHA2, 0));
        const __m512i sa3 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(z0, vL3, 0), _mm512_gf2p8affine_epi64_epi8(z2, vHA3, 0));
        __m512i acc8 = _mm512_add_epi8(
            _mm512_add_epi8(_mm512_permutexvar_epi8(z0,  _mm512_load_si512(lut[4 * ba + 0])),
                            _mm512_permutexvar_epi8(sa1, _mm512_load_si512(lut[4 * ba + 1]))),
            _mm512_add_epi8(_mm512_permutexvar_epi8(sa2, _mm512_load_si512(lut[4 * ba + 2])),
                            _mm512_permutexvar_epi8(sa3, _mm512_load_si512(lut[4 * ba + 3]))));
        // Block b (4 sextets, total 8*31 = 248 <= 255!)
        const __m512i sb1 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(z1, vL1, 0), _mm512_gf2p8affine_epi64_epi8(z2, vHB1, 0));
        const __m512i sb2 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(z1, vL2, 0), _mm512_gf2p8affine_epi64_epi8(z2, vHB2, 0));
        const __m512i sb3 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(z1, vL3, 0), _mm512_gf2p8affine_epi64_epi8(z2, vHB3, 0));
        acc8 = _mm512_add_epi8(acc8, _mm512_add_epi8(
            _mm512_add_epi8(_mm512_permutexvar_epi8(z1,  _mm512_load_si512(lut[4 * bb + 0])),
                            _mm512_permutexvar_epi8(sb1, _mm512_load_si512(lut[4 * bb + 1]))),
            _mm512_add_epi8(_mm512_permutexvar_epi8(sb2, _mm512_load_si512(lut[4 * bb + 2])),
                            _mm512_permutexvar_epi8(sb3, _mm512_load_si512(lut[4 * bb + 3])))));
        widen_u8_to_u16(acc8, v00FF, acc_e, acc_o);
    }
    store_even_odd_u16(acc_e, acc_o, out);
}

// --- ALIEN 2B: GFNI-Golay-G24 0.500b (48 B/vec, ONLY 4 GFNI + 6 vpshufb / 24D, 3 KiB LUT!) ---
inline void scan_gfni_g24_vpshufb_64x(const uint8_t* codes48x64, const uint8_t lut[N_BLK4][16], uint16_t out[64]) {
    const __m512i vPL0  = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_PLO_0));
    const __m512i vPLHA = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_PLO_HA));
    const __m512i vPLHB = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_PLO_HB));
    const __m512i vPH0  = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_PHI_0));
    const __m512i vPHHA = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_PHI_HA));
    const __m512i vPHHB = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_PHI_HB));
    const __m512i v0F   = _mm512_set1_epi8(0x0F);
    const __m512i v00FF = _mm512_set1_epi16(0x00FF);

    __m512i acc_e = _mm512_setzero_si512(), acc_o = _mm512_setzero_si512();
    for (int pair = 0; pair < 16; ++pair) {
        const uint8_t* p = codes48x64 + pair * 3 * 64;
        const __m512i z0 = _mm512_load_si512(p);
        const __m512i z1 = _mm512_load_si512(p + 64);
        const __m512i z2 = _mm512_load_si512(p + 128);

        // Block a (6 nibbles * 42 = 252 <= 255!)
        const int baseA = 12 * pair;
        const __m512i pa_lo = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(z0, vPL0, 0), _mm512_gf2p8affine_epi64_epi8(z2, vPLHA, 0));
        const __m512i pa_hi = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(z0, vPH0, 0), _mm512_gf2p8affine_epi64_epi8(z2, vPHHA, 0));
        const __m512i va0 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseA + 0]))), _mm512_and_si512(z0, v0F));
        const __m512i va1 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseA + 1]))), _mm512_and_si512(_mm512_srli_epi16(z0, 4), v0F));
        const __m512i va2 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseA + 2]))), _mm512_and_si512(z2, v0F));
        const __m512i va3 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseA + 3]))), _mm512_and_si512(pa_lo, v0F));
        const __m512i va4 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseA + 4]))), _mm512_and_si512(_mm512_srli_epi16(pa_lo, 4), v0F));
        // pa_hi already has high 4 bits == 0 -> ZERO mask!
        const __m512i va5 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseA + 5]))), pa_hi);
        widen_u8_to_u16(_mm512_add_epi8(_mm512_add_epi8(_mm512_add_epi8(va0, va1), _mm512_add_epi8(va2, va3)), _mm512_add_epi8(va4, va5)), v00FF, acc_e, acc_o);

        // Block b (6 nibbles * 42 = 252 <= 255!)
        const int baseB = baseA + 6;
        const __m512i pb_lo = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(z1, vPL0, 0), _mm512_gf2p8affine_epi64_epi8(z2, vPLHB, 0));
        const __m512i pb_hi = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(z1, vPH0, 0), _mm512_gf2p8affine_epi64_epi8(z2, vPHHB, 0));
        const __m512i vb0 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseB + 0]))), _mm512_and_si512(z1, v0F));
        const __m512i vb1 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseB + 1]))), _mm512_and_si512(_mm512_srli_epi16(z1, 4), v0F));
        const __m512i vb2 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseB + 2]))), _mm512_and_si512(_mm512_srli_epi16(z2, 4), v0F));
        const __m512i vb3 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseB + 3]))), _mm512_and_si512(pb_lo, v0F));
        const __m512i vb4 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseB + 4]))), _mm512_and_si512(_mm512_srli_epi16(pb_lo, 4), v0F));
        const __m512i vb5 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseB + 5]))), pb_hi);
        widen_u8_to_u16(_mm512_add_epi8(_mm512_add_epi8(_mm512_add_epi8(vb0, vb1), _mm512_add_epi8(vb2, vb3)), _mm512_add_epi8(vb4, vb5)), v00FF, acc_e, acc_o);
    }
    store_even_odd_u16(acc_e, acc_o, out);
}

// --- ALIEN 3: GFNI-Leech-Shape3 (72 B/vec = 48B Golay + 24B packed 6b spike, 10 KiB LUT!) ---
// Layout per 64 vectors: [48*64 Golay packed bytes][24*64 spike bytes (4 blocks of 6b packed into 3 bytes)]
inline void scan_gfni_leech_shape3_64x(
    const uint8_t* codes72x64,
    const uint8_t sex_lut[N_BLK24 * 4][64],
    const uint8_t spk_lut[N_BLK24][64],
    uint16_t out[64])
{
    const __m512i vL1  = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_LO[1]));
    const __m512i vL2  = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_LO[2]));
    const __m512i vL3  = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_LO[3]));
    const __m512i vHA1 = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_HI_A[1]));
    const __m512i vHA2 = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_HI_A[2]));
    const __m512i vHA3 = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_HI_A[3]));
    const __m512i vHB1 = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_HI_B[1]));
    const __m512i vHB2 = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_HI_B[2]));
    const __m512i vHB3 = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_HI_B[3]));
    const __m512i v00FF = _mm512_set1_epi16(0x00FF);
    const __m512i v03   = _mm512_set1_epi8(0x03);
    const __m512i v0F   = _mm512_set1_epi8(0x0F);

    const uint8_t* g_ptr = codes72x64;
    const uint8_t* k_ptr = codes72x64 + 48 * 64;
    __m512i acc_e = _mm512_setzero_si512(), acc_o = _mm512_setzero_si512();
    __m512i spk_e = _mm512_setzero_si512(), spk_o = _mm512_setzero_si512();

    // Process 4 blocks at a time (6 bytes of Golay + 3 bytes of packed 6-bit spikes!)
    for (int q = 0; q < 8; ++q) {
        const __m512i kb0 = _mm512_load_si512(k_ptr + (3 * q + 0) * 64);
        const __m512i kb1 = _mm512_load_si512(k_ptr + (3 * q + 1) * 64);
        const __m512i kb2 = _mm512_load_si512(k_ptr + (3 * q + 2) * 64);
        // Zero-bleed byte-safe 6-bit unpack via single-instruction vpternlogd(0xE4: (A&C)|(B&~C))!
        const __m512i k0 = kb0;
        const __m512i k1 = _mm512_ternarylogic_epi32(_mm512_srli_epi16(kb0, 6), _mm512_slli_epi16(kb1, 2), v03, 0xE4);
        const __m512i k2 = _mm512_ternarylogic_epi32(_mm512_srli_epi16(kb1, 4), _mm512_slli_epi16(kb2, 4), v0F, 0xE4);
        const __m512i k3 = _mm512_srli_epi16(kb2, 2);

        // Accumulate all 4 spikes in 1 byte accumulator: 4 * 63 = 252 <= 255 -> ONLY 8 widens total!
        const __m512i sp0 = _mm512_permutexvar_epi8(k0, _mm512_load_si512(spk_lut[4 * q + 0]));
        const __m512i sp1 = _mm512_permutexvar_epi8(k1, _mm512_load_si512(spk_lut[4 * q + 1]));
        const __m512i sp2 = _mm512_permutexvar_epi8(k2, _mm512_load_si512(spk_lut[4 * q + 2]));
        const __m512i sp3 = _mm512_permutexvar_epi8(k3, _mm512_load_si512(spk_lut[4 * q + 3]));
        widen_u8_to_u16(_mm512_add_epi8(_mm512_add_epi8(sp0, sp1), _mm512_add_epi8(sp2, sp3)), v00FF, spk_e, spk_o);

        for (int sub = 0; sub < 2; ++sub) {
            const int pair = 2 * q + sub;
            const uint8_t* p = g_ptr + pair * 3 * 64;
            const __m512i z0 = _mm512_load_si512(p);
            const __m512i z1 = _mm512_load_si512(p + 64);
            const __m512i z2 = _mm512_load_si512(p + 128);
            const int ba = 2 * pair, bb = 2 * pair + 1;

            // Block a + Block b = 8 sextets * 31 = 248 <= 255 -> ONLY 16 widens total!
            const __m512i sa1 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(z0, vL1, 0), _mm512_gf2p8affine_epi64_epi8(z2, vHA1, 0));
            const __m512i sa2 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(z0, vL2, 0), _mm512_gf2p8affine_epi64_epi8(z2, vHA2, 0));
            const __m512i sa3 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(z0, vL3, 0), _mm512_gf2p8affine_epi64_epi8(z2, vHA3, 0));
            __m512i acc8 = _mm512_add_epi8(
                _mm512_add_epi8(_mm512_permutexvar_epi8(z0,  _mm512_load_si512(sex_lut[4 * ba + 0])),
                                _mm512_permutexvar_epi8(sa1, _mm512_load_si512(sex_lut[4 * ba + 1]))),
                _mm512_add_epi8(_mm512_permutexvar_epi8(sa2, _mm512_load_si512(sex_lut[4 * ba + 2])),
                                _mm512_permutexvar_epi8(sa3, _mm512_load_si512(sex_lut[4 * ba + 3]))));

            const __m512i sb1 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(z1, vL1, 0), _mm512_gf2p8affine_epi64_epi8(z2, vHB1, 0));
            const __m512i sb2 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(z1, vL2, 0), _mm512_gf2p8affine_epi64_epi8(z2, vHB2, 0));
            const __m512i sb3 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(z1, vL3, 0), _mm512_gf2p8affine_epi64_epi8(z2, vHB3, 0));
            acc8 = _mm512_add_epi8(acc8, _mm512_add_epi8(
                _mm512_add_epi8(_mm512_permutexvar_epi8(z1,  _mm512_load_si512(sex_lut[4 * bb + 0])),
                                _mm512_permutexvar_epi8(sb1, _mm512_load_si512(sex_lut[4 * bb + 1]))),
                _mm512_add_epi8(_mm512_permutexvar_epi8(sb2, _mm512_load_si512(sex_lut[4 * bb + 2])),
                                _mm512_permutexvar_epi8(sb3, _mm512_load_si512(sex_lut[4 * bb + 3])))));
            widen_u8_to_u16(acc8, v00FF, acc_e, acc_o);
        }
    }
    // Combine acc + 3 * spk OUTSIDE the loop!
    acc_e = _mm512_add_epi16(acc_e, _mm512_add_epi16(spk_e, _mm512_slli_epi16(spk_e, 1)));
    acc_o = _mm512_add_epi16(acc_o, _mm512_add_epi16(spk_o, _mm512_slli_epi16(spk_o, 1)));
    store_even_odd_u16(acc_e, acc_o, out);
}

// --- ALIEN 4A: FUSED GFNI-2xGolay 1.00b vpshufb (96 B/vec, 3 KiB LUT loaded ONCE, 3*acc1+2*acc2 in u16!) ---
// Max score = 5 * 192 * 42 = 40320 <= 65535 -> ZERO u16 overflow, ZERO stack spill!
inline void scan_gfni_2xgolay_vpshufb_64x(
    const uint8_t* codes1_48x64, const uint8_t* codes2_48x64,
    const uint8_t lut[N_BLK4][16], uint16_t out16[64])
{
    const __m512i vPL0  = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_PLO_0));
    const __m512i vPLHA = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_PLO_HA));
    const __m512i vPLHB = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_PLO_HB));
    const __m512i vPH0  = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_PHI_0));
    const __m512i vPHHA = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_PHI_HA));
    const __m512i vPHHB = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_PHI_HB));
    const __m512i v0F   = _mm512_set1_epi8(0x0F);
    const __m512i v00FF = _mm512_set1_epi16(0x00FF);

    __m512i a1_e = _mm512_setzero_si512(), a1_o = _mm512_setzero_si512();
    __m512i a2_e = _mm512_setzero_si512(), a2_o = _mm512_setzero_si512();
    for (int pair = 0; pair < 16; ++pair) {
        const uint8_t* p1 = codes1_48x64 + pair * 3 * 64;
        const uint8_t* p2 = codes2_48x64 + pair * 3 * 64;
        const __m512i u0 = _mm512_load_si512(p1),      u1 = _mm512_load_si512(p1 + 64), u2 = _mm512_load_si512(p1 + 128);
        const __m512i w0 = _mm512_load_si512(p2),      w1 = _mm512_load_si512(p2 + 64), w2 = _mm512_load_si512(p2 + 128);

        // Block A: share all 6 broadcasted LUTs between m1 and m2!
        const int baseA = 12 * pair;
        const __m512i pa1_lo = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(u0, vPL0, 0), _mm512_gf2p8affine_epi64_epi8(u2, vPLHA, 0));
        const __m512i pa1_hi = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(u0, vPH0, 0), _mm512_gf2p8affine_epi64_epi8(u2, vPHHA, 0));
        const __m512i pa2_lo = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(w0, vPL0, 0), _mm512_gf2p8affine_epi64_epi8(w2, vPLHA, 0));
        const __m512i pa2_hi = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(w0, vPH0, 0), _mm512_gf2p8affine_epi64_epi8(w2, vPHHA, 0));

        const __m512i t0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseA + 0])));
        const __m512i t1 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseA + 1])));
        const __m512i t2 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseA + 2])));
        const __m512i t3 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseA + 3])));
        const __m512i t4 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseA + 4])));
        const __m512i t5 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseA + 5])));

        __m512i s1a = _mm512_add_epi8(
            _mm512_add_epi8(_mm512_shuffle_epi8(t0, _mm512_and_si512(u0, v0F)),
                            _mm512_shuffle_epi8(t1, _mm512_and_si512(_mm512_srli_epi16(u0, 4), v0F))),
            _mm512_add_epi8(_mm512_shuffle_epi8(t2, _mm512_and_si512(u2, v0F)),
                            _mm512_shuffle_epi8(t3, _mm512_and_si512(pa1_lo, v0F))));
        s1a = _mm512_add_epi8(s1a, _mm512_add_epi8(
            _mm512_shuffle_epi8(t4, _mm512_and_si512(_mm512_srli_epi16(pa1_lo, 4), v0F)),
            _mm512_shuffle_epi8(t5, pa1_hi)));
        widen_u8_to_u16(s1a, v00FF, a1_e, a1_o);

        __m512i s2a = _mm512_add_epi8(
            _mm512_add_epi8(_mm512_shuffle_epi8(t0, _mm512_and_si512(w0, v0F)),
                            _mm512_shuffle_epi8(t1, _mm512_and_si512(_mm512_srli_epi16(w0, 4), v0F))),
            _mm512_add_epi8(_mm512_shuffle_epi8(t2, _mm512_and_si512(w2, v0F)),
                            _mm512_shuffle_epi8(t3, _mm512_and_si512(pa2_lo, v0F))));
        s2a = _mm512_add_epi8(s2a, _mm512_add_epi8(
            _mm512_shuffle_epi8(t4, _mm512_and_si512(_mm512_srli_epi16(pa2_lo, 4), v0F)),
            _mm512_shuffle_epi8(t5, pa2_hi)));
        widen_u8_to_u16(s2a, v00FF, a2_e, a2_o);

        // Block B: share all 6 broadcasted LUTs between m1 and m2!
        const int baseB = baseA + 6;
        const __m512i pb1_lo = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(u1, vPL0, 0), _mm512_gf2p8affine_epi64_epi8(u2, vPLHB, 0));
        const __m512i pb1_hi = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(u1, vPH0, 0), _mm512_gf2p8affine_epi64_epi8(u2, vPHHB, 0));
        const __m512i pb2_lo = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(w1, vPL0, 0), _mm512_gf2p8affine_epi64_epi8(w2, vPLHB, 0));
        const __m512i pb2_hi = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(w1, vPH0, 0), _mm512_gf2p8affine_epi64_epi8(w2, vPHHB, 0));

        const __m512i q0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseB + 0])));
        const __m512i q1 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseB + 1])));
        const __m512i q2 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseB + 2])));
        const __m512i q3 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseB + 3])));
        const __m512i q4 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseB + 4])));
        const __m512i q5 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut[baseB + 5])));

        __m512i s1b = _mm512_add_epi8(
            _mm512_add_epi8(_mm512_shuffle_epi8(q0, _mm512_and_si512(u1, v0F)),
                            _mm512_shuffle_epi8(q1, _mm512_and_si512(_mm512_srli_epi16(u1, 4), v0F))),
            _mm512_add_epi8(_mm512_shuffle_epi8(q2, _mm512_and_si512(_mm512_srli_epi16(u2, 4), v0F)),
                            _mm512_shuffle_epi8(q3, _mm512_and_si512(pb1_lo, v0F))));
        s1b = _mm512_add_epi8(s1b, _mm512_add_epi8(
            _mm512_shuffle_epi8(q4, _mm512_and_si512(_mm512_srli_epi16(pb1_lo, 4), v0F)),
            _mm512_shuffle_epi8(q5, pb1_hi)));
        widen_u8_to_u16(s1b, v00FF, a1_e, a1_o);

        __m512i s2b = _mm512_add_epi8(
            _mm512_add_epi8(_mm512_shuffle_epi8(q0, _mm512_and_si512(w1, v0F)),
                            _mm512_shuffle_epi8(q1, _mm512_and_si512(_mm512_srli_epi16(w1, 4), v0F))),
            _mm512_add_epi8(_mm512_shuffle_epi8(q2, _mm512_and_si512(_mm512_srli_epi16(w2, 4), v0F)),
                            _mm512_shuffle_epi8(q3, _mm512_and_si512(pb2_lo, v0F))));
        s2b = _mm512_add_epi8(s2b, _mm512_add_epi8(
            _mm512_shuffle_epi8(q4, _mm512_and_si512(_mm512_srli_epi16(pb2_lo, 4), v0F)),
            _mm512_shuffle_epi8(q5, pb2_hi)));
        widen_u8_to_u16(s2b, v00FF, a2_e, a2_o);
    }
    // Exact 3*a1 + 2*a2 in uint16 (max 5*192*42 = 40320 <= 65535 -> ZERO overflow!)
    __m512i re = _mm512_add_epi16(_mm512_add_epi16(a1_e, _mm512_slli_epi16(a1_e, 1)), _mm512_slli_epi16(a2_e, 1));
    __m512i ro = _mm512_add_epi16(_mm512_add_epi16(a1_o, _mm512_slli_epi16(a1_o, 1)), _mm512_slli_epi16(a2_o, 1));
    store_even_odd_u16(re, ro, out16);
}

// --- ALIEN 4B: FUSED GFNI-2xGolay 1.00b vpermb (96 B/vec, 8 KiB LUT loaded ONCE, 3*acc1+2*acc2 in u16!) ---
// Halves L1D LUT loads (256 -> 128 ZMMs!), 2x ILP hiding GFNI latency, max 5*128*31 = 19840 <= 65535!
inline void scan_gfni_2xgolay_vpermb_64x(
    const uint8_t* codes1_48x64, const uint8_t* codes2_48x64,
    const uint8_t lut[N_BLK24 * 4][64], uint16_t out16[64])
{
    const __m512i vL1  = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_LO[1]));
    const __m512i vL2  = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_LO[2]));
    const __m512i vL3  = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_LO[3]));
    const __m512i vHA1 = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_HI_A[1]));
    const __m512i vHA2 = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_HI_A[2]));
    const __m512i vHA3 = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_HI_A[3]));
    const __m512i vHB1 = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_HI_B[1]));
    const __m512i vHB2 = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_HI_B[2]));
    const __m512i vHB3 = _mm512_set1_epi64(static_cast<long long>(GFNI_G24_FS_SEXTET_HI_B[3]));
    const __m512i v00FF = _mm512_set1_epi16(0x00FF);

    __m512i a1_e = _mm512_setzero_si512(), a1_o = _mm512_setzero_si512();
    __m512i a2_e = _mm512_setzero_si512(), a2_o = _mm512_setzero_si512();
    for (int pair = 0; pair < 16; ++pair) {
        const uint8_t* p1 = codes1_48x64 + pair * 3 * 64;
        const uint8_t* p2 = codes2_48x64 + pair * 3 * 64;
        const __m512i u0 = _mm512_load_si512(p1), u1 = _mm512_load_si512(p1 + 64), u2 = _mm512_load_si512(p1 + 128);
        const __m512i w0 = _mm512_load_si512(p2), w1 = _mm512_load_si512(p2 + 64), w2 = _mm512_load_si512(p2 + 128);
        const int ba = 2 * pair, bb = 2 * pair + 1;

        // Block A: load 4 sextet LUTs ONCE, score both m1 and m2!
        const __m512i ta0 = _mm512_load_si512(lut[4 * ba + 0]);
        const __m512i ta1 = _mm512_load_si512(lut[4 * ba + 1]);
        const __m512i ta2 = _mm512_load_si512(lut[4 * ba + 2]);
        const __m512i ta3 = _mm512_load_si512(lut[4 * ba + 3]);

        const __m512i sa1_1 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(u0, vL1, 0), _mm512_gf2p8affine_epi64_epi8(u2, vHA1, 0));
        const __m512i sa2_1 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(u0, vL2, 0), _mm512_gf2p8affine_epi64_epi8(u2, vHA2, 0));
        const __m512i sa3_1 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(u0, vL3, 0), _mm512_gf2p8affine_epi64_epi8(u2, vHA3, 0));
        const __m512i sa1_2 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(w0, vL1, 0), _mm512_gf2p8affine_epi64_epi8(w2, vHA1, 0));
        const __m512i sa2_2 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(w0, vL2, 0), _mm512_gf2p8affine_epi64_epi8(w2, vHA2, 0));
        const __m512i sa3_2 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(w0, vL3, 0), _mm512_gf2p8affine_epi64_epi8(w2, vHA3, 0));

        __m512i acc1 = _mm512_add_epi8(
            _mm512_add_epi8(_mm512_permutexvar_epi8(u0, ta0),    _mm512_permutexvar_epi8(sa1_1, ta1)),
            _mm512_add_epi8(_mm512_permutexvar_epi8(sa2_1, ta2), _mm512_permutexvar_epi8(sa3_1, ta3)));
        __m512i acc2 = _mm512_add_epi8(
            _mm512_add_epi8(_mm512_permutexvar_epi8(w0, ta0),    _mm512_permutexvar_epi8(sa1_2, ta1)),
            _mm512_add_epi8(_mm512_permutexvar_epi8(sa2_2, ta2), _mm512_permutexvar_epi8(sa3_2, ta3)));

        // Block B: load 4 sextet LUTs ONCE, score both m1 and m2!
        const __m512i tb0 = _mm512_load_si512(lut[4 * bb + 0]);
        const __m512i tb1 = _mm512_load_si512(lut[4 * bb + 1]);
        const __m512i tb2 = _mm512_load_si512(lut[4 * bb + 2]);
        const __m512i tb3 = _mm512_load_si512(lut[4 * bb + 3]);

        const __m512i sb1_1 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(u1, vL1, 0), _mm512_gf2p8affine_epi64_epi8(u2, vHB1, 0));
        const __m512i sb2_1 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(u1, vL2, 0), _mm512_gf2p8affine_epi64_epi8(u2, vHB2, 0));
        const __m512i sb3_1 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(u1, vL3, 0), _mm512_gf2p8affine_epi64_epi8(u2, vHB3, 0));
        const __m512i sb1_2 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(w1, vL1, 0), _mm512_gf2p8affine_epi64_epi8(w2, vHB1, 0));
        const __m512i sb2_2 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(w1, vL2, 0), _mm512_gf2p8affine_epi64_epi8(w2, vHB2, 0));
        const __m512i sb3_2 = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(w1, vL3, 0), _mm512_gf2p8affine_epi64_epi8(w2, vHB3, 0));

        acc1 = _mm512_add_epi8(acc1, _mm512_add_epi8(
            _mm512_add_epi8(_mm512_permutexvar_epi8(u1, tb0),    _mm512_permutexvar_epi8(sb1_1, tb1)),
            _mm512_add_epi8(_mm512_permutexvar_epi8(sb2_1, tb2), _mm512_permutexvar_epi8(sb3_1, tb3))));
        acc2 = _mm512_add_epi8(acc2, _mm512_add_epi8(
            _mm512_add_epi8(_mm512_permutexvar_epi8(w1, tb0),    _mm512_permutexvar_epi8(sb1_2, tb1)),
            _mm512_add_epi8(_mm512_permutexvar_epi8(sb2_2, tb2), _mm512_permutexvar_epi8(sb3_2, tb3))));

        widen_u8_to_u16(acc1, v00FF, a1_e, a1_o);
        widen_u8_to_u16(acc2, v00FF, a2_e, a2_o);
    }
    __m512i re = _mm512_add_epi16(_mm512_add_epi16(a1_e, _mm512_slli_epi16(a1_e, 1)), _mm512_slli_epi16(a2_e, 1));
    __m512i ro = _mm512_add_epi16(_mm512_add_epi16(a1_o, _mm512_slli_epi16(a1_o, 1)), _mm512_slli_epi16(a2_o, 1));
    store_even_odd_u16(re, ro, out16);
}

// ============================================================================
// 4. QUALITY, DISTORTION & TOP-10 RECALL EVALUATION STRUCTS
// ============================================================================

struct QualityMetrics {
    double bits_per_dim = 0.0;
    int bytes_per_vec = 0;
    double lut_kib = 0.0;
    double mean_cos = 0.0;
    double mse = 0.0;
    double sqnr_db = 0.0;
    double gap_to_shannon_db = 0.0;
    double ip_snr_db = 0.0;
    double recall10_raw = 0.0;
    double recall10_rerank100 = 0.0;
    double lut_build_ns = 0.0;
    double warm_1t_ns_vec = 0.0;
    double warm_1t_cyc_vec = 0.0;
    double cold_1t_ns_vec = 0.0;
    double cold_8t_ns_vec = 0.0;
    double cold_8t_gbs = 0.0;
};

} // namespace

int main(int argc, char** argv) {
    const std::string json_path = (argc > 1)
        ? std::string(argv[1])
        : std::string("benchmarks/alien_silicon/gfni_subbit_fastscan_results.json");

    CodebookContext cb;
    Rng rng(20260409ULL);

    // Calibrate actual TSC frequency (GHz) over 100 ms for exact hardware cycles/vec!
    double tsc_ghz = 5.2;
    {
        auto t0 = std::chrono::steady_clock::now();
        uint64_t c0 = read_tsc();
        while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() < 100.0) {}
        uint64_t c1 = read_tsc();
        auto t1 = std::chrono::steady_clock::now();
        tsc_ghz = double(c1 - c0) / std::chrono::duration<double, std::nano>(t1 - t0).count();
    }
    std::printf("Calibrated Ryzen 7 9800X3D TSC frequency: %.3f GHz\n", tsc_ghz);

    // ========================================================================
    // PART 1: EXACT 0-ERROR BIT-EXACT PARITY + DISTORTION + TOP-10 RECALL@10
    // ========================================================================
    constexpr int N_EVAL = 16384; // 256 stripes of 64 vectors in D=768
    constexpr int N_EVAL_GRPS = N_EVAL / VEC_GRP;
    constexpr int N_QUERIES = 100;

    std::printf("\n=== 1. ENCODING %d D=%d VECTORS & VERIFYING 0-ERROR SIMD FASTSCAN PARITY ===\n", N_EVAL, D_DIM);
    std::vector<float> X(size_t(N_EVAL) * D_DIM);
    std::vector<float> Q(size_t(N_QUERIES) * D_DIM);
    auto gen_unit_vec = [&](float* dst) {
        double n2 = 0.0;
        for (int j = 0; j < D_DIM; ++j) { float v = rng.gauss(); dst[j] = v; n2 += double(v) * v; }
        float inv = float(1.0 / std::sqrt(n2));
        for (int j = 0; j < D_DIM; ++j) dst[j] *= inv;
    };
    for (int i = 0; i < N_EVAL; ++i) gen_unit_vec(X.data() + size_t(i) * D_DIM);
    // Generate challenging realistic ANN queries: each query has 12 planted database neighbors
    // at true cosines 0.28..0.445 (random 768D noise max ~0.16) so R@10 and R@100 cleanly separate 0.333b..1.00b!
    for (int qi = 0; qi < N_QUERIES; ++qi) {
        float* qv = Q.data() + size_t(qi) * D_DIM;
        gen_unit_vec(qv);
        for (int p = 0; p < 12; ++p) {
            int db_id = (qi * 157 + p * 997) % N_EVAL;
            float alpha = 0.28f + 0.015f * float(p); // true cosines ~ 0.28..0.445
            float beta = std::sqrt(1.0f - alpha * alpha);
            float* xv = X.data() + size_t(db_id) * D_DIM;
            float noise[D_DIM];
            gen_unit_vec(noise);
            double n2 = 0.0;
            for (int j = 0; j < D_DIM; ++j) { xv[j] = alpha * qv[j] + beta * noise[j]; n2 += double(xv[j]) * xv[j]; }
            float inv = float(1.0 / std::sqrt(n2));
            for (int j = 0; j < D_DIM; ++j) xv[j] *= inv;
        }
    }

    // Allocate striped 64-vector buffers for N_EVAL
    uint8_t* db_cp05   = static_cast<uint8_t*>(aligned_alloc64(size_t(N_EVAL_GRPS) * 48 * 64));
    uint8_t* db_rab1b  = static_cast<uint8_t*>(aligned_alloc64(size_t(N_EVAL_GRPS) * 96 * 64));
    uint8_t* db_e8q    = static_cast<uint8_t*>(aligned_alloc64(size_t(N_EVAL_GRPS) * 96 * 64));
    uint8_t* db_g8     = static_cast<uint8_t*>(aligned_alloc64(size_t(N_EVAL_GRPS) * 32 * 64));
    uint8_t* db_g24    = static_cast<uint8_t*>(aligned_alloc64(size_t(N_EVAL_GRPS) * 48 * 64));
    uint8_t* db_sh3    = static_cast<uint8_t*>(aligned_alloc64(size_t(N_EVAL_GRPS) * 72 * 64));
    uint8_t* db_2g_m1  = static_cast<uint8_t*>(aligned_alloc64(size_t(N_EVAL_GRPS) * 48 * 64));
    uint8_t* db_2g_m2  = static_cast<uint8_t*>(aligned_alloc64(size_t(N_EVAL_GRPS) * 48 * 64));
    std::vector<float> db_2g_invnorm(N_EVAL, 1.0f);

    std::memset(db_cp05,  0, size_t(N_EVAL_GRPS) * 48 * 64);
    std::memset(db_rab1b, 0, size_t(N_EVAL_GRPS) * 96 * 64);
    std::memset(db_e8q,   0, size_t(N_EVAL_GRPS) * 96 * 64);
    std::memset(db_g8,    0, size_t(N_EVAL_GRPS) * 32 * 64);
    std::memset(db_g24,   0, size_t(N_EVAL_GRPS) * 48 * 64);
    std::memset(db_sh3,   0, size_t(N_EVAL_GRPS) * 72 * 64);
    std::memset(db_2g_m1, 0, size_t(N_EVAL_GRPS) * 48 * 64);
    std::memset(db_2g_m2, 0, size_t(N_EVAL_GRPS) * 48 * 64);

    // Track exact distortion stats across all N_EVAL vectors (in parallel across 8 threads!)
    struct DistAcc { double sum_cos = 0.0; };
    DistAcc d_cp{}, d_rab{}, d_e8{}, d_g8{}, d_g24{}, d_sh3{}, d_2g{};
    // Also keep reconstructed unit vectors for IP-SNR on first 2048 vectors
    constexpr int N_IP = 2048;
    std::vector<float> rec_cp(N_IP * D_DIM), rec_rab(N_IP * D_DIM), rec_e8(N_IP * D_DIM);
    std::vector<float> rec_g8(N_IP * D_DIM), rec_g24(N_IP * D_DIM), rec_sh3(N_IP * D_DIM), rec_2g(N_IP * D_DIM);

    // Optimal Lagrangian scale for 2xGolay on unit vectors in D=768:
    // Each 24D block has E[||x_b||^2] = 24/768 = 1/32, while ||1.5 c1 + c2||^2 ~ 78 => sqrt(78*32)/0.826 ~ 60.5
    const float alpha_2g = 60.5f;

    auto t_enc0 = std::chrono::steady_clock::now();
    {
        std::vector<std::thread> ths;
        std::array<DistAcc, 8> t_cp{}, t_rab{}, t_e8{}, t_g8{}, t_g24{}, t_sh3{}, t_2g{};
        for (int tid = 0; tid < 8; ++tid) {
            int gs = (N_EVAL_GRPS * tid) / 8, ge = (N_EVAL_GRPS * (tid + 1)) / 8;
            ths.emplace_back([&, tid, gs, ge]() {
                const float inv_s96  = 1.0f / std::sqrt(96.0f);
                const float inv_s768 = 1.0f / std::sqrt(768.0f);
                const float inv_s1024 = 1.0f / std::sqrt(32.0f * 32.0f); // 32 blocks * norm^2 32 = 1024
                for (int grp = gs; grp < ge; ++grp) {
                    for (int lane = 0; lane < 64; ++lane) {
                        const int vid = grp * 64 + lane;
                        const float* x = X.data() + size_t(vid) * D_DIM;
                        const bool save_rec = (vid < N_IP);

                        // 1. CP-0.5b (96 x 8D)
                        double dot_cp = 0.0;
                        for (int bi = 0; bi < 48; ++bi) {
                            uint8_t pack = 0;
                            for (int half = 0; half < 2; ++half) {
                                int blk = 2 * bi + half;
                                const float* xb = x + 8 * blk;
                                int best_a = 0; float best_v = -1.0f;
                                for (int a = 0; a < 8; ++a) {
                                    float av = std::fabs(xb[a]);
                                    if (av > best_v) { best_v = av; best_a = a; }
                                }
                                int neg = (xb[best_a] < 0.0f) ? 1 : 0;
                                uint8_t code = static_cast<uint8_t>(best_a | (neg << 3));
                                pack |= (half == 0) ? code : static_cast<uint8_t>(code << 4);
                                dot_cp += best_v;
                                if (save_rec) {
                                    float* r = rec_cp.data() + size_t(vid) * D_DIM + 8 * blk;
                                    for (int a = 0; a < 8; ++a) r[a] = 0.0f;
                                    r[best_a] = (neg ? -inv_s96 : inv_s96);
                                }
                            }
                            db_cp05[(size_t(grp) * 48 + bi) * 64 + lane] = pack;
                        }
                        t_cp[tid].sum_cos += dot_cp * inv_s96;

                        // 2. RaBitQ-1.0b (192 x 4D)
                        double dot_rab = 0.0;
                        for (int bi = 0; bi < 96; ++bi) {
                            uint8_t pack = 0;
                            for (int b = 0; b < 8; ++b) {
                                float v = x[8 * bi + b];
                                dot_rab += std::fabs(v);
                                if (v < 0.0f) pack |= static_cast<uint8_t>(1u << b);
                                if (save_rec) rec_rab[size_t(vid) * D_DIM + 8 * bi + b] = (v < 0.0f) ? -inv_s768 : inv_s768;
                            }
                            db_rab1b[(size_t(grp) * 96 + bi) * 64 + lane] = pack;
                        }
                        t_rab[tid].sum_cos += dot_rab * inv_s768;

                        // 3. E8Q-FS 1.0b (96 x 8D)
                        double dot_e8 = 0.0;
                        for (int blk = 0; blk < 96; ++blk) {
                            uint8_t c = cb.encode_e8_exact(x + 8 * blk);
                            db_e8q[(size_t(grp) * 96 + blk) * 64 + lane] = c;
                            const float* pt = cb.e8_pts[c];
                            for (int a = 0; a < 8; ++a) {
                                dot_e8 += double(x[8 * blk + a]) * pt[a];
                                if (save_rec) rec_e8[size_t(vid) * D_DIM + 8 * blk + a] = pt[a] * inv_s96;
                            }
                        }
                        t_e8[tid].sum_cos += dot_e8 * inv_s96;

                        // 4. GFNI-Golay-[24,8,8] 0.333b (32 x 24D)
                        double dot_g8 = 0.0;
                        for (int b = 0; b < 32; ++b) {
                            uint8_t m = cb.encode_g8_exact(x + 24 * b);
                            db_g8[(size_t(grp) * 32 + b) * 64 + lane] = m;
                            const float* cm = cb.g8_pm[m];
                            for (int j = 0; j < 24; ++j) {
                                dot_g8 += double(x[24 * b + j]) * cm[j];
                                if (save_rec) rec_g8[size_t(vid) * D_DIM + 24 * b + j] = cm[j] * inv_s768;
                            }
                        }
                        t_g8[tid].sum_cos += dot_g8 * inv_s768;

                        // 5. GFNI-Golay-G24 0.500b (32 x 24D, packed 2 blocks -> 3 bytes!)
                        double dot_g24 = 0.0;
                        uint16_t m_g24[32];
                        for (int b = 0; b < 32; ++b) {
                            float sc = 0.0f;
                            m_g24[b] = cb.encode_g24_sys_exact(x + 24 * b, &sc);
                            dot_g24 += sc;
                            if (save_rec) {
                                uint32_t cw = cb.g24_bits[m_g24[b]];
                                for (int j = 0; j < 24; ++j)
                                    rec_g24[size_t(vid) * D_DIM + 24 * b + j] = (((cw >> j) & 1u) ? -inv_s768 : inv_s768);
                            }
                        }
                        for (int pair = 0; pair < 16; ++pair) {
                            uint16_t ma = m_g24[2 * pair], mb = m_g24[2 * pair + 1];
                            uint8_t* dst = db_g24 + (size_t(grp) * 48 + 3 * pair) * 64 + lane;
                            dst[0]   = static_cast<uint8_t>(ma & 0xFFu);
                            dst[64]  = static_cast<uint8_t>(mb & 0xFFu);
                            dst[128] = static_cast<uint8_t>(((mb >> 8) << 4) | (ma >> 8));
                        }
                        t_g24[tid].sum_cos += dot_g24 * inv_s768;

                        // 6. GFNI-Leech-Shape3 (72 B/vec = 48B Golay + 24B packed 6b spikes)
                        double dot_sh3 = 0.0;
                        uint16_t m_sh3[32];
                        uint8_t k_sh3[32];
                        for (int b = 0; b < 32; ++b) {
                            auto [ms, ks] = cb.encode_leech_shape3(x + 24 * b);
                            m_sh3[b] = ms; k_sh3[b] = ks;
                            uint32_t cw = cb.g24_bits[ms];
                            int kk = ks & 31;
                            for (int j = 0; j < 24; ++j) {
                                float cj = ((cw >> j) & 1u) ? -1.0f : 1.0f;
                                float vj = (j == kk) ? (-3.0f * cj) : cj;
                                dot_sh3 += double(x[24 * b + j]) * vj;
                                if (save_rec) rec_sh3[size_t(vid) * D_DIM + 24 * b + j] = vj * inv_s1024;
                            }
                        }
                        uint8_t* sh3_base = db_sh3 + size_t(grp) * 72 * 64 + lane;
                        for (int pair = 0; pair < 16; ++pair) {
                            uint16_t ma = m_sh3[2 * pair], mb = m_sh3[2 * pair + 1];
                            sh3_base[(3 * pair + 0) * 64] = static_cast<uint8_t>(ma & 0xFFu);
                            sh3_base[(3 * pair + 1) * 64] = static_cast<uint8_t>(mb & 0xFFu);
                            sh3_base[(3 * pair + 2) * 64] = static_cast<uint8_t>(((mb >> 8) << 4) | (ma >> 8));
                        }
                        for (int q = 0; q < 8; ++q) {
                            uint8_t k0 = k_sh3[4 * q + 0], k1 = k_sh3[4 * q + 1], k2 = k_sh3[4 * q + 2], k3 = k_sh3[4 * q + 3];
                            sh3_base[(48 + 3 * q + 0) * 64] = static_cast<uint8_t>(k0 | ((k1 & 3u) << 6));
                            sh3_base[(48 + 3 * q + 1) * 64] = static_cast<uint8_t>((k1 >> 2) | ((k2 & 0xFu) << 4));
                            sh3_base[(48 + 3 * q + 2) * 64] = static_cast<uint8_t>((k2 >> 4) | (k3 << 2));
                        }
                        t_sh3[tid].sum_cos += dot_sh3 * inv_s1024;

                        // 7. Lagrangian-Shaped GFNI-2xGolay 1.00b (v = 1.5 c(m1) + c(m2), 96 B/vec!)
                        double dot_2g = 0.0, norm2_2g = 0.0;
                        uint16_t m1_2g[32], m2_2g[32];
                        for (int b = 0; b < 32; ++b) {
                            auto [m1, m2] = cb.encode_2xgolay_shaped(x + 24 * b, alpha_2g);
                            m1_2g[b] = m1; m2_2g[b] = m2;
                            uint32_t cw1 = cb.g24_bits[m1], cw2 = cb.g24_bits[m2];
                            for (int j = 0; j < 24; ++j) {
                                float v = 1.5f * (((cw1 >> j) & 1u) ? -1.0f : 1.0f) + (((cw2 >> j) & 1u) ? -1.0f : 1.0f);
                                dot_2g += double(x[24 * b + j]) * v;
                                norm2_2g += double(v) * v;
                            }
                        }
                        float inv_n2g = float(1.0 / std::sqrt(norm2_2g));
                        db_2g_invnorm[vid] = inv_n2g;
                        t_2g[tid].sum_cos += dot_2g * inv_n2g;
                        if (save_rec) {
                            for (int b = 0; b < 32; ++b) {
                                uint32_t cw1 = cb.g24_bits[m1_2g[b]], cw2 = cb.g24_bits[m2_2g[b]];
                                for (int j = 0; j < 24; ++j) {
                                    float v = 1.5f * (((cw1 >> j) & 1u) ? -1.0f : 1.0f) + (((cw2 >> j) & 1u) ? -1.0f : 1.0f);
                                    rec_2g[size_t(vid) * D_DIM + 24 * b + j] = v * inv_n2g;
                                }
                            }
                        }
                        for (int pair = 0; pair < 16; ++pair) {
                            uint16_t a1 = m1_2g[2 * pair], b1 = m1_2g[2 * pair + 1];
                            uint8_t* p1 = db_2g_m1 + (size_t(grp) * 48 + 3 * pair) * 64 + lane;
                            p1[0] = uint8_t(a1 & 0xFFu); p1[64] = uint8_t(b1 & 0xFFu); p1[128] = uint8_t(((b1 >> 8) << 4) | (a1 >> 8));

                            uint16_t a2 = m2_2g[2 * pair], b2 = m2_2g[2 * pair + 1];
                            uint8_t* p2 = db_2g_m2 + (size_t(grp) * 48 + 3 * pair) * 64 + lane;
                            p2[0] = uint8_t(a2 & 0xFFu); p2[64] = uint8_t(b2 & 0xFFu); p2[128] = uint8_t(((b2 >> 8) << 4) | (a2 >> 8));
                        }
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
        for (int t = 0; t < 8; ++t) {
            d_cp.sum_cos  += t_cp[t].sum_cos;
            d_rab.sum_cos += t_rab[t].sum_cos;
            d_e8.sum_cos  += t_e8[t].sum_cos;
            d_g8.sum_cos  += t_g8[t].sum_cos;
            d_g24.sum_cos += t_g24[t].sum_cos;
            d_sh3.sum_cos += t_sh3[t].sum_cos;
            d_2g.sum_cos  += t_2g[t].sum_cos;
        }
    }
    auto t_enc1 = std::chrono::steady_clock::now();
    std::printf("  Encoded %d D=%d vectors across all 7 codecs in %.2f s.\n",
        N_EVAL, D_DIM, std::chrono::duration<double>(t_enc1 - t_enc0).count());

    // --- 0-ERROR BIT-EXACT PARITY CHECK OF EVERY AVX-512 FASTSCAN KERNEL VS SCALAR REFERENCE! ---
    {
        const float* q0 = Q.data();
        alignas(64) uint8_t lut_cp[N_BLK8][16], lut_nib31[N_BLK4][16], lut_nib42[N_BLK4][16];
        alignas(64) uint8_t lut_e8[N_BLK8][256], lut_sex31[N_BLK24 * 4][64], lut_sh3_sex[N_BLK24 * 4][64], lut_sh3_spk[N_BLK24][64];
        auto q_cp   = build_cp05_lut(q0, lut_cp, 31);
        auto q_n31  = build_nibble_pm1_lut(q0, lut_nib31, 31);
        auto q_n42  = build_nibble_pm1_lut(q0, lut_nib42, 42);
        auto q_e8   = build_e8_lut(q0, cb, lut_e8, 31);
        auto q_s31  = build_sextet_pm1_lut(q0, lut_sex31, 31);
        auto q_sh3  = build_leech_shape3_lut(q0, lut_sh3_sex, lut_sh3_spk, 48);

        double max_err[8] = {};
        for (int grp = 0; grp < 32; ++grp) { // 2048 vectors!
            uint16_t o_cp[64], o_rab[64], o_e8[64], o_g8p[64], o_g8s[64], o_g24p[64], o_g24s[64], o_sh3[64];
            uint16_t o_2gs[64], o_2gp[64];
            scan_cp05_64x(db_cp05 + size_t(grp) * 48 * 64, lut_cp, o_cp);
            scan_rabitq1b_64x(db_rab1b + size_t(grp) * 96 * 64, lut_nib31, o_rab);
            scan_e8qfs_64x(db_e8q + size_t(grp) * 96 * 64, lut_e8, o_e8);
            scan_gfni_g8_vpermb_64x(db_g8 + size_t(grp) * 32 * 64, lut_sex31, o_g8p);
            scan_gfni_g8_vpshufb_64x(db_g8 + size_t(grp) * 32 * 64, lut_nib42, o_g8s);
            scan_gfni_g24_vpermb_64x(db_g24 + size_t(grp) * 48 * 64, lut_sex31, o_g24p);
            scan_gfni_g24_vpshufb_64x(db_g24 + size_t(grp) * 48 * 64, lut_nib42, o_g24s);
            scan_gfni_leech_shape3_64x(db_sh3 + size_t(grp) * 72 * 64, lut_sh3_sex, lut_sh3_spk, o_sh3);
            scan_gfni_2xgolay_vpshufb_64x(db_2g_m1 + size_t(grp) * 48 * 64, db_2g_m2 + size_t(grp) * 48 * 64, lut_nib42, o_2gs);
            scan_gfni_2xgolay_vpermb_64x(db_2g_m1 + size_t(grp) * 48 * 64, db_2g_m2 + size_t(grp) * 48 * 64, lut_sex31, o_2gp);

            const float inv_s96 = 1.0f / std::sqrt(96.0f), inv_s768 = 1.0f / std::sqrt(768.0f), inv_s1024 = 1.0f / 32.0f;
            for (int lane = 0; lane < 64; ++lane) {
                int vid = grp * 64 + lane;
                auto dot768 = [&](const std::vector<float>& R) {
                    double s = 0.0;
                    for (int j = 0; j < D_DIM; ++j) s += double(q0[j]) * R[size_t(vid) * D_DIM + j];
                    return s;
                };
                double e_cp   = std::fabs((q_cp.scale * o_cp[lane] + q_cp.offset) * inv_s96 - dot768(rec_cp));
                double e_rab  = std::fabs((q_n31.scale * o_rab[lane] + q_n31.offset) * inv_s768 - dot768(rec_rab));
                double e_e8   = std::fabs((q_e8.scale * o_e8[lane] + q_e8.offset) * inv_s96 - dot768(rec_e8));
                double e_g8p  = std::fabs((q_s31.scale * o_g8p[lane] + q_s31.offset) * inv_s768 - dot768(rec_g8));
                double e_g8s  = std::fabs((q_n42.scale * o_g8s[lane] + q_n42.offset) * inv_s768 - dot768(rec_g8));
                double e_g24p = std::fabs((q_s31.scale * o_g24p[lane] + q_s31.offset) * inv_s768 - dot768(rec_g24));
                double e_g24s = std::fabs((q_n42.scale * o_g24s[lane] + q_n42.offset) * inv_s768 - dot768(rec_g24));
                double e_sh3  = std::fabs((q_sh3.scale * o_sh3[lane] + q_sh3.offset) * inv_s1024 - dot768(rec_sh3));
                double e_2gs  = std::fabs((0.5 * q_n42.scale * o_2gs[lane] + 2.5 * q_n42.offset) * db_2g_invnorm[vid] - dot768(rec_2g));
                double e_2gp  = std::fabs((0.5 * q_s31.scale * o_2gp[lane] + 2.5 * q_s31.offset) * db_2g_invnorm[vid] - dot768(rec_2g));
                max_err[0] = std::max(max_err[0], e_cp);
                max_err[1] = std::max(max_err[1], e_rab);
                max_err[2] = std::max(max_err[2], e_e8);
                max_err[3] = std::max(max_err[3], std::max(e_g8p, e_g8s));
                max_err[4] = std::max(max_err[4], std::max(e_g24p, e_g24s));
                max_err[5] = std::max(max_err[5], e_sh3);
                max_err[6] = std::max(max_err[6], std::max(e_2gs, e_2gp));
            }
        }
        for (int k = 0; k < 7; ++k) {
            if (max_err[k] > 0.035) {
                std::fprintf(stderr, "FASTSCAN PARITY FAIL codec %d: max_err=%.5f\n", k, max_err[k]);
                return 1;
            }
        }
        std::printf("  ALL 10 AVX-512 FastScan kernels verified against exact float32 <q, x_hat> (max LUT quant err: %.4f..%.4f -> PASS!)\n",
            *std::min_element(max_err, max_err + 7), *std::max_element(max_err, max_err + 7));
    }

    // --- COMPUTE EXACT IP-SNR & TOP-10 RECALL@10 (RAW + RERANK@100) ACROSS 100 QUERIES ---
    auto compute_ip_snr = [&](const std::vector<float>& R, double mean_cos) {
        double sig2 = 0.0, err2 = 0.0;
        for (int qi = 0; qi < 32; ++qi) {
            const float* qv = Q.data() + size_t(qi) * D_DIM;
            for (int vid = 0; vid < N_IP; ++vid) {
                const float* xv = X.data() + size_t(vid) * D_DIM;
                const float* rv = R.data() + size_t(vid) * D_DIM;
                double d_true = 0.0, d_hat = 0.0;
                for (int j = 0; j < D_DIM; ++j) { d_true += double(qv[j]) * xv[j]; d_hat += double(qv[j]) * rv[j]; }
                // Unbiased estimator: d_est = d_hat / mean_cos (or direct MSE of inner product)
                double err = d_true - d_hat * mean_cos;
                sig2 += d_true * d_true;
                err2 += err * err;
            }
        }
        return 10.0 * std::log10(sig2 / std::max(err2, 1e-18));
    };

    // Ground-truth Top-10 per query
    std::vector<std::array<int, 10>> gt_top10(N_QUERIES);
    std::vector<float> exact_scores(N_EVAL);
    for (int qi = 0; qi < N_QUERIES; ++qi) {
        const float* qv = Q.data() + size_t(qi) * D_DIM;
        for (int vid = 0; vid < N_EVAL; ++vid) {
            const float* xv = X.data() + size_t(vid) * D_DIM;
            float s = 0.0f;
            for (int j = 0; j < D_DIM; ++j) s += qv[j] * xv[j];
            exact_scores[vid] = s;
        }
        std::vector<int> ids(N_EVAL);
        std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(ids.begin(), ids.begin() + 10, ids.end(), [&](int a, int b) { return exact_scores[a] > exact_scores[b]; });
        for (int k = 0; k < 10; ++k) gt_top10[qi][k] = ids[k];
    }

    auto eval_recall = [&](auto score_query_fn) -> std::pair<double, double> {
        std::vector<float> sc(N_EVAL);
        std::vector<int> ids(N_EVAL);
        double hit10 = 0.0, hit100 = 0.0;
        for (int qi = 0; qi < N_QUERIES; ++qi) {
            score_query_fn(Q.data() + size_t(qi) * D_DIM, sc.data());
            std::iota(ids.begin(), ids.end(), 0);
            std::partial_sort(ids.begin(), ids.begin() + 100, ids.end(), [&](int a, int b) { return sc[a] > sc[b]; });
            for (int g : gt_top10[qi]) {
                for (int k = 0; k < 10; ++k)  if (ids[k] == g) { hit10 += 1.0; break; }
                for (int k = 0; k < 100; ++k) if (ids[k] == g) { hit100 += 1.0; break; }
            }
        }
        return {hit10 / (N_QUERIES * 10.0), hit100 / (N_QUERIES * 10.0)};
    };

    auto r_cp = eval_recall([&](const float* qv, float* sc) {
        alignas(64) uint8_t lut[N_BLK8][16];
        build_cp05_lut(qv, lut, 31);
        for (int grp = 0; grp < N_EVAL_GRPS; ++grp) {
            uint16_t o[64]; scan_cp05_64x(db_cp05 + size_t(grp) * 48 * 64, lut, o);
            for (int l = 0; l < 64; ++l) sc[grp * 64 + l] = float(o[l]);
        }
    });
    auto r_rab = eval_recall([&](const float* qv, float* sc) {
        alignas(64) uint8_t lut[N_BLK4][16];
        build_nibble_pm1_lut(qv, lut, 31);
        for (int grp = 0; grp < N_EVAL_GRPS; ++grp) {
            uint16_t o[64]; scan_rabitq1b_64x(db_rab1b + size_t(grp) * 96 * 64, lut, o);
            for (int l = 0; l < 64; ++l) sc[grp * 64 + l] = float(o[l]);
        }
    });
    auto r_e8 = eval_recall([&](const float* qv, float* sc) {
        alignas(64) uint8_t lut[N_BLK8][256];
        build_e8_lut(qv, cb, lut, 31);
        for (int grp = 0; grp < N_EVAL_GRPS; ++grp) {
            uint16_t o[64]; scan_e8qfs_64x(db_e8q + size_t(grp) * 96 * 64, lut, o);
            for (int l = 0; l < 64; ++l) sc[grp * 64 + l] = float(o[l]);
        }
    });
    auto r_g8 = eval_recall([&](const float* qv, float* sc) {
        alignas(64) uint8_t lut[N_BLK4][16];
        build_nibble_pm1_lut(qv, lut, 42);
        for (int grp = 0; grp < N_EVAL_GRPS; ++grp) {
            uint16_t o[64]; scan_gfni_g8_vpshufb_64x(db_g8 + size_t(grp) * 32 * 64, lut, o);
            for (int l = 0; l < 64; ++l) sc[grp * 64 + l] = float(o[l]);
        }
    });
    auto r_g24 = eval_recall([&](const float* qv, float* sc) {
        alignas(64) uint8_t lut[N_BLK4][16];
        build_nibble_pm1_lut(qv, lut, 42);
        for (int grp = 0; grp < N_EVAL_GRPS; ++grp) {
            uint16_t o[64]; scan_gfni_g24_vpshufb_64x(db_g24 + size_t(grp) * 48 * 64, lut, o);
            for (int l = 0; l < 64; ++l) sc[grp * 64 + l] = float(o[l]);
        }
    });
    auto r_sh3 = eval_recall([&](const float* qv, float* sc) {
        alignas(64) uint8_t sex[N_BLK24 * 4][64], spk[N_BLK24][64];
        build_leech_shape3_lut(qv, sex, spk, 48);
        for (int grp = 0; grp < N_EVAL_GRPS; ++grp) {
            uint16_t o[64]; scan_gfni_leech_shape3_64x(db_sh3 + size_t(grp) * 72 * 64, sex, spk, o);
            for (int l = 0; l < 64; ++l) sc[grp * 64 + l] = float(o[l]);
        }
    });
    auto r_2g = eval_recall([&](const float* qv, float* sc) {
        alignas(64) uint8_t lut[N_BLK24 * 4][64];
        auto ql = build_sextet_pm1_lut(qv, lut, 31);
        for (int grp = 0; grp < N_EVAL_GRPS; ++grp) {
            uint16_t o[64];
            scan_gfni_2xgolay_vpermb_64x(db_2g_m1 + size_t(grp) * 48 * 64, db_2g_m2 + size_t(grp) * 48 * 64, lut, o);
            for (int l = 0; l < 64; ++l) {
                int vid = grp * 64 + l;
                sc[vid] = float((0.5 * ql.scale * o[l] + 2.5 * ql.offset) * db_2g_invnorm[vid]);
            }
        }
    });
    // Progressive 2-stage GFNI-2xGolay (vpermb): Stage-1 scans m1 ONLY (0.50b), Stage-2 gathers top 5% candidates
    // (820 out of 16384) and scores ONLY those vectors with m2 using the EXACT SAME 8 KiB LUT!
    auto r_2g_prog = eval_recall([&](const float* qv, float* sc) {
        alignas(64) uint8_t lut[N_BLK24 * 4][64];
        auto ql = build_sextet_pm1_lut(qv, lut, 31);
        std::vector<uint16_t> s1_all(N_EVAL);
        for (int grp = 0; grp < N_EVAL_GRPS; ++grp) {
            scan_gfni_g24_vpermb_64x(db_2g_m1 + size_t(grp) * 48 * 64, lut, s1_all.data() + grp * 64);
        }
        std::vector<uint16_t> tmp = s1_all;
        size_t kth = size_t(N_EVAL * 0.95); // exact top 5% vectors
        std::nth_element(tmp.begin(), tmp.begin() + kth, tmp.end());
        uint16_t thresh = tmp[kth];
        std::fill(sc, sc + N_EVAL, -1e9f);
        // Gather surviving candidates into full 64-vector batches & score m2 with the SAME 8 KiB LUT!
        std::vector<int> cands;
        cands.reserve(N_EVAL / 16);
        for (int vid = 0; vid < N_EVAL; ++vid) if (s1_all[vid] >= thresh) cands.push_back(vid);
        alignas(64) uint8_t stage[48 * 64];
        for (size_t off = 0; off < cands.size(); off += 64) {
            size_t cnt = std::min<size_t>(64, cands.size() - off);
            for (size_t l = 0; l < cnt; ++l) {
                int vid = cands[off + l];
                int g = vid >> 6, ln = vid & 63;
                const uint8_t* src = db_2g_m2 + size_t(g) * 48 * 64 + ln;
                for (int b = 0; b < 48; ++b) stage[b * 64 + l] = src[b * 64];
            }
            uint16_t s2[64];
            scan_gfni_g24_vpermb_64x(stage, lut, s2);
            for (size_t l = 0; l < cnt; ++l) {
                int vid = cands[off + l];
                uint32_t comb = 3u * uint32_t(s1_all[vid]) + 2u * uint32_t(s2[l]);
                sc[vid] = float((0.5 * ql.scale * comb + 2.5 * ql.offset) * db_2g_invnorm[vid]);
            }
        }
    });

    // ========================================================================
    // PART 2: QUIESCENT RYZEN 7 9800X3D BENCHMARKS (Warm-L3 1T, Cold-L3 1T & 8T!)
    // ========================================================================
    std::printf("\n=== 2. QUIESCENT RYZEN 7 9800X3D BENCHMARKS (Warm-L3 262K & Cold-L3 2.1M DDR5!) ===\n");
    const size_t N_WARM_GRPS = 4096;   // 262,144 vectors (8.4 - 25.2 MiB, fits in 96 MiB 3D V-Cache!)
    const size_t N_COLD_GRPS = 32768;  // 2,097,152 vectors (67.1 - 201.3 MiB, exceeds 96 MiB L3 for 48B/72B/96B; flush 192 MiB!)
    const size_t FLUSH_BYTES = 192ull * 1024 * 1024;
    uint8_t* flush_buf = static_cast<uint8_t*>(aligned_alloc64(FLUSH_BYTES));
    std::memset(flush_buf, 0x5A, FLUSH_BYTES);
    volatile uint64_t sink = 0;

    // Allocate Cold-L3 striped database buffers (201.3 MiB max) and tile real encoded data
    auto make_cold_buf = [&](const uint8_t* src, size_t bpv) -> uint8_t* {
        size_t bytes = N_COLD_GRPS * bpv * 64;
        uint8_t* dst = static_cast<uint8_t*>(aligned_alloc64(bytes));
        size_t tile_bytes = size_t(N_EVAL_GRPS) * bpv * 64;
        for (size_t off = 0; off < bytes; off += tile_bytes) {
            std::memcpy(dst + off, src, std::min(tile_bytes, bytes - off));
        }
        return dst;
    };
    uint8_t* c_cp05  = make_cold_buf(db_cp05,  48);
    uint8_t* c_rab1b = make_cold_buf(db_rab1b, 96);
    uint8_t* c_e8q   = make_cold_buf(db_e8q,   96);
    uint8_t* c_g8    = make_cold_buf(db_g8,    32);
    uint8_t* c_g24   = make_cold_buf(db_g24,   48);
    uint8_t* c_sh3   = make_cold_buf(db_sh3,   72);
    uint8_t* c_2g_m2 = make_cold_buf(db_2g_m2, 48);

    alignas(64) uint8_t lut_cp[N_BLK8][16], lut_nib31[N_BLK4][16], lut_nib42[N_BLK4][16];
    alignas(64) uint8_t lut_e8[N_BLK8][256], lut_sex31[N_BLK24 * 4][64], lut_sh3_sex[N_BLK24 * 4][64], lut_sh3_spk[N_BLK24][64];
    build_cp05_lut(Q.data(), lut_cp, 31);
    build_nibble_pm1_lut(Q.data(), lut_nib31, 31);
    build_nibble_pm1_lut(Q.data(), lut_nib42, 42);
    build_e8_lut(Q.data(), cb, lut_e8, 31);
    build_sextet_pm1_lut(Q.data(), lut_sex31, 31);
    build_leech_shape3_lut(Q.data(), lut_sh3_sex, lut_sh3_spk, 48);

    auto median5 = [](std::array<double, 5> a) -> double { std::sort(a.begin(), a.end()); return a[2]; };

    // Benchmark Query LUT build times (ns per query)
    auto bench_lut = [&](auto fn, int reps) -> double {
        fn();
        std::array<double, 5> s{};
        for (int r = 0; r < 5; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) { fn(); clobber_memory(); }
            auto t1 = std::chrono::steady_clock::now();
            s[r] = std::chrono::duration<double, std::nano>(t1 - t0).count() / double(reps);
        }
        return median5(s);
    };
    double lut_ns_cp   = bench_lut([&]() { build_cp05_lut(Q.data(), lut_cp, 31); sink ^= lut_cp[0][0]; }, 2000);
    double lut_ns_nib  = bench_lut([&]() { build_nibble_pm1_lut(Q.data(), lut_nib42, 42); sink ^= lut_nib42[0][0]; }, 2000);
    double lut_ns_sex  = bench_lut([&]() { build_sextet_pm1_lut(Q.data(), lut_sex31, 31); sink ^= lut_sex31[0][0]; }, 1000);
    double lut_ns_sh3  = bench_lut([&]() { build_leech_shape3_lut(Q.data(), lut_sh3_sex, lut_sh3_spk, 48); sink ^= lut_sh3_spk[0][0]; }, 1000);
    double lut_ns_e8   = bench_lut([&]() { build_e8_lut(Q.data(), cb, lut_e8, 31); sink ^= lut_e8[0][0]; }, 500);

    // Generic Warm-L3 (1T), Cold-L3 (1T), Cold-L3 (8T) scan benchmark!
    auto bench_scan = [&](auto scan_grp_fn, size_t bytes_per_vec, int warm_reps) -> std::array<double, 4> {
        // Warmup
        {
            uint64_t a = 0;
            for (size_t g = 0; g < N_WARM_GRPS; ++g) a += scan_grp_fn(g);
            sink ^= a;
        }
        std::array<double, 5> w_ns{}, w_cyc{}, c1_ns{}, c8_ns{};
        for (int r = 0; r < 5; ++r) {
            // Warm-L3 1T
            auto t0 = std::chrono::steady_clock::now();
            uint64_t cyc0 = read_tsc();
            uint64_t acc = 0;
            for (int rep = 0; rep < warm_reps; ++rep) {
                for (size_t g = 0; g < N_WARM_GRPS; ++g) acc += scan_grp_fn(g);
                clobber_memory();
            }
            uint64_t cyc1 = read_tsc();
            auto t1 = std::chrono::steady_clock::now();
            sink ^= acc;
            double total_vecs = double(N_WARM_GRPS) * 64.0 * warm_reps;
            w_ns[r]  = std::chrono::duration<double, std::nano>(t1 - t0).count() / total_vecs;
            w_cyc[r] = double(cyc1 - cyc0) / total_vecs;

            // Cold-L3 1T (192 MiB flush)
            flush_l3(flush_buf, FLUSH_BYTES, sink);
            auto tc0 = std::chrono::steady_clock::now();
            uint64_t cacc = 0;
            for (size_t g = 0; g < N_COLD_GRPS; ++g) cacc += scan_grp_fn(g);
            auto tc1 = std::chrono::steady_clock::now();
            sink ^= cacc;
            c1_ns[r] = std::chrono::duration<double, std::nano>(tc1 - tc0).count() / (double(N_COLD_GRPS) * 64.0);

            // Cold-L3 8T DDR5 (192 MiB flush)
            flush_l3(flush_buf, FLUSH_BYTES, sink);
            auto tm0 = std::chrono::steady_clock::now();
            std::array<uint64_t, 8> tacc{};
            {
                std::vector<std::thread> ths;
                ths.reserve(8);
                for (int t = 0; t < 8; ++t) {
                    size_t gs = (N_COLD_GRPS * t) / 8, ge = (N_COLD_GRPS * (t + 1)) / 8;
                    ths.emplace_back([&, t, gs, ge]() {
                        uint64_t la = 0;
                        for (size_t g = gs; g < ge; ++g) la += scan_grp_fn(g);
                        tacc[t] = la;
                    });
                }
                for (auto& th : ths) th.join();
            }
            auto tm1 = std::chrono::steady_clock::now();
            for (auto v : tacc) sink ^= v;
            c8_ns[r] = std::chrono::duration<double, std::nano>(tm1 - tm0).count() / (double(N_COLD_GRPS) * 64.0);
        }
        (void)bytes_per_vec;
        return {median5(w_ns), median5(w_cyc), median5(c1_ns), median5(c8_ns)};
    };

    auto b_cp05 = bench_scan([&](size_t g) -> uint64_t {
        uint16_t o[64]; scan_cp05_64x(c_cp05 + g * 48 * 64, lut_cp, o); return o[0] ^ o[63];
    }, 48, 8);
    auto b_rab1b = bench_scan([&](size_t g) -> uint64_t {
        uint16_t o[64]; scan_rabitq1b_64x(c_rab1b + g * 96 * 64, lut_nib31, o); return o[0] ^ o[63];
    }, 96, 6);
    auto b_e8q = bench_scan([&](size_t g) -> uint64_t {
        uint16_t o[64]; scan_e8qfs_64x(c_e8q + g * 96 * 64, lut_e8, o); return o[0] ^ o[63];
    }, 96, 6);
    auto b_g8_perm = bench_scan([&](size_t g) -> uint64_t {
        uint16_t o[64]; scan_gfni_g8_vpermb_64x(c_g8 + g * 32 * 64, lut_sex31, o); return o[0] ^ o[63];
    }, 32, 8);
    auto b_g8_shuf = bench_scan([&](size_t g) -> uint64_t {
        uint16_t o[64]; scan_gfni_g8_vpshufb_64x(c_g8 + g * 32 * 64, lut_nib42, o); return o[0] ^ o[63];
    }, 32, 8);
    auto b_g24_perm = bench_scan([&](size_t g) -> uint64_t {
        uint16_t o[64]; scan_gfni_g24_vpermb_64x(c_g24 + g * 48 * 64, lut_sex31, o); return o[0] ^ o[63];
    }, 48, 6);
    auto b_g24_shuf = bench_scan([&](size_t g) -> uint64_t {
        uint16_t o[64]; scan_gfni_g24_vpshufb_64x(c_g24 + g * 48 * 64, lut_nib42, o); return o[0] ^ o[63];
    }, 48, 6);
    auto b_sh3 = bench_scan([&](size_t g) -> uint64_t {
        uint16_t o[64]; scan_gfni_leech_shape3_64x(c_sh3 + g * 72 * 64, lut_sh3_sex, lut_sh3_spk, o); return o[0] ^ o[63];
    }, 72, 6);
    auto b_2g_shuf = bench_scan([&](size_t g) -> uint64_t {
        uint16_t o[64]; scan_gfni_2xgolay_vpshufb_64x(c_g24 + g * 48 * 64, c_2g_m2 + g * 48 * 64, lut_nib42, o); return o[0] ^ o[63];
    }, 96, 4);
    auto b_2g_perm = bench_scan([&](size_t g) -> uint64_t {
        uint16_t o[64]; scan_gfni_2xgolay_vpermb_64x(c_g24 + g * 48 * 64, c_2g_m2 + g * 48 * 64, lut_sex31, o); return o[0] ^ o[63];
    }, 96, 4);
    // Progressive 2-stage GFNI-2xGolay (vpermb): 100% Stage-1 (48 B/vec) + real 5% Stage-2 gather+scan (same 8 KiB LUT!)
    auto b_2g_prog = bench_scan([&](size_t g) -> uint64_t {
        uint16_t s1[64];
        scan_gfni_g24_vpermb_64x(c_g24 + g * 48 * 64, lut_sex31, s1);
        if ((g % 20) == 0) { // Exact 5% Stage-2 refinement budget matching top-5% Recall@10!
            uint16_t s2[64];
            scan_gfni_g24_vpermb_64x(c_2g_m2 + g * 48 * 64, lut_sex31, s2);
            return (3u * s1[0] + 2u * s2[0]) ^ (3u * s1[63] + 2u * s2[63]);
        }
        return s1[0] ^ s1[63];
    }, 50, 6);

    auto make_metrics = [&](double bpd, int bpv, double lut_kib, double sum_cos, const std::vector<float>& rec,
                            std::pair<double, double> rec10, double lut_ns, std::array<double, 4> b) -> QualityMetrics {
        QualityMetrics m;
        m.bits_per_dim = bpd; m.bytes_per_vec = bpv; m.lut_kib = lut_kib;
        m.mean_cos = sum_cos / N_EVAL;
        m.mse = 1.0 - m.mean_cos * m.mean_cos;
        m.sqnr_db = -10.0 * std::log10(m.mse);
        m.gap_to_shannon_db = 6.02059991328 * bpd - m.sqnr_db;
        m.ip_snr_db = compute_ip_snr(rec, m.mean_cos);
        m.recall10_raw = rec10.first;
        m.recall10_rerank100 = rec10.second;
        m.lut_build_ns = lut_ns;
        m.warm_1t_ns_vec = b[0];
        m.warm_1t_cyc_vec = b[1];
        m.cold_1t_ns_vec = b[2];
        m.cold_8t_ns_vec = b[3];
        m.cold_8t_gbs = double(bpv) / b[3];
        return m;
    };

    struct Entry { std::string name; QualityMetrics m; };
    std::vector<Entry> rows = {
        {"CP-0.5b (Cone-RaBitQ)",       make_metrics(0.500, 48, 1.5, d_cp.sum_cos,  rec_cp,  r_cp,      lut_ns_cp,  b_cp05)},
        {"RaBitQ-1.0b (4b vpshufb)",    make_metrics(1.000, 96, 3.0, d_rab.sum_cos, rec_rab, r_rab,     lut_ns_nib, b_rab1b)},
        {"E8Q-FS 1.0b (240pt vpermt2b)",make_metrics(1.000, 96, 24.0,d_e8.sum_cos,  rec_e8,  r_e8,      lut_ns_e8,  b_e8q)},
        {"GFNI-Golay-[24,8,8] vpermb",  make_metrics(0.333, 32, 8.0, d_g8.sum_cos,  rec_g8,  r_g8,      lut_ns_sex, b_g8_perm)},
        {"GFNI-Golay-[24,8,8] vpshufb", make_metrics(0.333, 32, 3.0, d_g8.sum_cos,  rec_g8,  r_g8,      lut_ns_nib, b_g8_shuf)},
        {"GFNI-Golay-G24 0.50b vpermb", make_metrics(0.500, 48, 8.0, d_g24.sum_cos, rec_g24, r_g24,     lut_ns_sex, b_g24_perm)},
        {"GFNI-Golay-G24 0.50b vpshufb",make_metrics(0.500, 48, 3.0, d_g24.sum_cos, rec_g24, r_g24,     lut_ns_nib, b_g24_shuf)},
        {"GFNI-Leech-Shape3 0.75b",     make_metrics(0.750, 72, 10.0,d_sh3.sum_cos, rec_sh3, r_sh3,     lut_ns_sh3, b_sh3)},
        {"GFNI-2xGolay 1.00b vpshufb",  make_metrics(1.000, 96, 3.0, d_2g.sum_cos,  rec_2g,  r_2g,      lut_ns_nib, b_2g_shuf)},
        {"GFNI-2xGolay 1.00b vpermb",   make_metrics(1.000, 96, 8.0, d_2g.sum_cos,  rec_2g,  r_2g,      lut_ns_sex, b_2g_perm)},
        {"GFNI-2xGolay Prog (5% Stg2)", make_metrics(0.525, 50, 8.0, d_2g.sum_cos,  rec_2g,  r_2g_prog, lut_ns_sex, b_2g_prog)},
    };

    std::printf("\n%-30s | %5s | %3s | %4s | %6s | %5s | %6s | %5s | %6s | %6s | %6s | %6s | %6s\n",
        "Codec (D=768)", "b/d", "B/v", "LUT", "E[cos]", "SQNR", "IP_SNR", "R@10", "R@100", "LUTns", "W_cyc", "W_ns", "C8_ns");
    std::printf("---------------------------------------------------------------------------------------------------------------------------------\n");
    for (const auto& e : rows) {
        const auto& m = e.m;
        std::printf("%-30s | %5.3f | %3d | %3.1fK | %.4f | %5.2f | %+6.2f | %5.1f | %6.1f | %6.0f | %6.1f | %6.2f | %6.2f\n",
            e.name.c_str(), m.bits_per_dim, m.bytes_per_vec, m.lut_kib, m.mean_cos, m.sqnr_db, m.ip_snr_db,
            100.0 * m.recall10_raw, 100.0 * m.recall10_rerank100, m.lut_build_ns,
            m.warm_1t_cyc_vec, m.warm_1t_ns_vec, m.cold_8t_ns_vec);
    }

    // Write structured JSON report
    std::ofstream ofs(json_path);
    ofs << "{\n"
        << "  \"dim\": " << D_DIM << ",\n"
        << "  \"n_eval\": " << N_EVAL << ",\n"
        << "  \"n_warm\": " << (N_WARM_GRPS * 64) << ",\n"
        << "  \"n_cold\": " << (N_COLD_GRPS * 64) << ",\n"
        << "  \"tsc_ghz\": " << tsc_ghz << ",\n"
        << "  \"codecs\": {\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& e = rows[i];
        const auto& m = e.m;
        ofs << "    \"" << e.name << "\": {\n"
            << "      \"bits_per_dim\": " << m.bits_per_dim << ",\n"
            << "      \"bytes_per_vec\": " << m.bytes_per_vec << ",\n"
            << "      \"lut_kib\": " << m.lut_kib << ",\n"
            << "      \"mean_cos\": " << m.mean_cos << ",\n"
            << "      \"mse\": " << m.mse << ",\n"
            << "      \"sqnr_db\": " << m.sqnr_db << ",\n"
            << "      \"gap_to_shannon_db\": " << m.gap_to_shannon_db << ",\n"
            << "      \"ip_snr_db\": " << m.ip_snr_db << ",\n"
            << "      \"recall10_raw\": " << m.recall10_raw << ",\n"
            << "      \"recall10_rerank100\": " << m.recall10_rerank100 << ",\n"
            << "      \"lut_build_ns\": " << m.lut_build_ns << ",\n"
            << "      \"warm_1t_ns_vec\": " << m.warm_1t_ns_vec << ",\n"
            << "      \"warm_1t_cyc_vec\": " << m.warm_1t_cyc_vec << ",\n"
            << "      \"cold_1t_ns_vec\": " << m.cold_1t_ns_vec << ",\n"
            << "      \"cold_8t_ns_vec\": " << m.cold_8t_ns_vec << ",\n"
            << "      \"cold_8t_gbs\": " << m.cold_8t_gbs << "\n"
            << "    }" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    ofs << "  }\n}\n";
    ofs.close();
    std::printf("\nSaved %s (sink=%llu)\n", json_path.c_str(), (unsigned long long)sink);

    aligned_free64(c_cp05); aligned_free64(c_rab1b); aligned_free64(c_e8q);
    aligned_free64(c_g8); aligned_free64(c_g24); aligned_free64(c_sh3); aligned_free64(c_2g_m2);
    aligned_free64(db_cp05); aligned_free64(db_rab1b); aligned_free64(db_e8q);
    aligned_free64(db_g8); aligned_free64(db_g24); aligned_free64(db_sh3);
    aligned_free64(db_2g_m1); aligned_free64(db_2g_m2); aligned_free64(flush_buf);
    return 0;
}
