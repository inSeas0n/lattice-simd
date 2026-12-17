// Zen 5 AVX-512 + GFNI + VBMI V4 Exact-Integer Lattice Quantization & Batched GEMV Suite
// 100% V3 32-lane bitplane wire-format compatible | Dual-compiler portable (MSVC 2022 + Clang 18.1)
// Lattices: E8 (8D), BW16 (16D), Leech Lambda_24 (24D, 3-way exact shootout)
// Baselines: Z^D-3b, Z^D-4b, FP16-Dense (F16C), FP32-Dense | Batch sizes M in {1, 8, 16}

#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#include <malloc.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "lattice_tables.hpp"
#include "lattice_avx512_v4_unrolled.hpp"

using namespace lattice_tables;
using namespace lattice_avx512_v4;

namespace {

inline void* aligned_alloc64(size_t bytes) {
    size_t padded = (bytes + 63ull) & ~63ull;
    if (padded == 0) padded = 64;
#ifdef _MSC_VER
    void* p = _aligned_malloc(padded, 64);
#else
    void* p = nullptr;
    if (posix_memalign(&p, 64, padded) != 0) p = nullptr;
#endif
    if (!p) { std::fprintf(stderr, "aligned_alloc64 failed (%zu B)\n", bytes); std::exit(1); }
    return p;
}

inline void aligned_free64(void* p) {
#ifdef _MSC_VER
    if (p) _aligned_free(p);
#else
    std::free(p);
#endif
}

LATTICE_V4_FORCEINLINE int ctz32(uint32_t x) {
#ifdef _MSC_VER
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return static_cast<int>(idx);
#else
    return __builtin_ctz(x);
#endif
}

LATTICE_V4_FORCEINLINE int ctz64(uint64_t x) {
#ifdef _MSC_VER
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<int>(idx);
#else
    return __builtin_ctzll(x);
#endif
}

LATTICE_V4_FORCEINLINE int popcnt32(uint32_t x) {
#ifdef _MSC_VER
    return static_cast<int>(__popcnt(x));
#else
    return __builtin_popcount(x);
#endif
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

inline float f16_to_f32_scalar(uint16_t h) {
    __m128i v = _mm_cvtsi32_si128(static_cast<int>(h));
    return _mm_cvtss_f32(_mm_cvtph_ps(v));
}

inline uint16_t f32_to_f16_scalar(float f) {
    __m128 v = _mm_set_ss(f);
    return static_cast<uint16_t>(_mm_cvtsi128_si32(_mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT)));
}

inline int32_t arith_shr(int32_t x, int shift) { return (x >= 0) ? (x >> shift) : ~((~x) >> shift); }
inline int32_t floor_div_int(int32_t a, int32_t b) { int32_t q = a / b; if (a % b < 0) --q; return q; }

// ============================================================================
// 1. PORTABLE EXACT-INTEGER SCALAR REFERENCES (E8, BW16, Leech24)
// ============================================================================

inline void q_e8_int_scalar(const int16_t Y[8], int shift, int16_t q_out[8]) {
    const int32_t F = 1 << shift, step = F << 1;
    int32_t best_d = 1 << 30;
    for (int h = 0; h < 2; ++h) {
        int32_t xs[8], ds[8]; int par = 0, best_j = 0, best_del = 1 << 30, dist2 = 0;
        for (int i = 0; i < 8; ++i) {
            int32_t w = int32_t(Y[i]) - h * F, x = arith_shr(w + F, shift + 1), d = w - x * step;
            xs[i] = x; ds[i] = d; par ^= (x & 1);
            int32_t ad = d >= 0 ? d : -d, del = (step - 2 * ad) * step;
            if (del < best_del) { best_del = del; best_j = i; }
            dist2 += d * d;
        }
        if (par) { xs[best_j] += (ds[best_j] >= 0) ? 1 : -1; dist2 += best_del; }
        if (dist2 < best_d) { best_d = dist2; for (int i = 0; i < 8; ++i) q_out[i] = int16_t(h + (xs[i] << 1)); }
    }
}

inline void encode_e8_int_scalar(const int16_t u[8], int k, bool half_rate, uint8_t r_out[8]) {
    int32_t c[8];
    for (int j = 0; j < 8; ++j) {
        int32_t s = 0; for (int i = 0; i < 8; ++i) s += int32_t(u[i]) * int32_t(G_E8_INV4[i][j]);
        c[j] = s >> 2;
    }
    if (!half_rate) { int32_t m = (1 << k) - 1; for (int j = 0; j < 8; ++j) r_out[j] = uint8_t(c[j] & m); }
    else {
        for (int j = 0; j < 8; ++j) {
            int32_t sj = int32_t(H_E8_S[j][j]) << k, qj = floor_div_int(c[j], sj);
            r_out[j] = uint8_t(c[j] - qj * sj);
            for (int col = j; col < 8; ++col) if (H_E8_S[j][col]) c[col] -= qj * (int32_t(H_E8_S[j][col]) << k);
        }
    }
}

inline void decode_e8_int_scalar(const uint8_t r[8], int k, bool half_rate, int16_t u_out[8]) {
    int16_t v0[8], q[8]; mul_G_E8_scalar(r, v0);
    if (!half_rate) { q_e8_int_scalar(v0, k, q); for (int i = 0; i < 8; ++i) u_out[i] = int16_t(v0[i] - (q[i] << k)); }
    else {
        int16_t Yh[8];
        for (int p = 0; p < 4; ++p) { Yh[2*p] = int16_t((v0[2*p]+v0[2*p+1])>>1); Yh[2*p+1] = int16_t((v0[2*p+1]-v0[2*p])>>1); }
        q_e8_int_scalar(Yh, k, q);
        for (int p = 0; p < 4; ++p) { u_out[2*p] = int16_t(v0[2*p]-((q[2*p]-q[2*p+1])<<k)); u_out[2*p+1] = int16_t(v0[2*p+1]-((q[2*p]+q[2*p+1])<<k)); }
    }
}

static constexpr uint8_t BW16_BASE_U[4][4] = {{0,0,0,0},{0,1,0,1},{0,0,1,1},{0,1,1,0}};
inline void q_bw16_int_scalar(const int16_t Y[16], int shift, int16_t q_out[16]) {
    const int32_t F = 1 << shift, step = F << 1;
    int32_t x0[16], x1[16], d0[16], d1[16], del0[16], del1[16], sgn0[16], sgn1[16];
    for (int i = 0; i < 16; ++i) {
        int32_t yi = Y[i];
        int32_t a0 = arith_shr(yi + F, shift + 1), r0 = yi - a0 * step, ad0 = r0 >= 0 ? r0 : -r0;
        x0[i] = a0; d0[i] = r0 * r0; del0[i] = (step - 2 * ad0) * step; sgn0[i] = r0 >= 0 ? 1 : -1;
        int32_t w1 = yi - F, a1 = arith_shr(w1 + F, shift + 1), r1 = w1 - a1 * step, ad1 = r1 >= 0 ? r1 : -r1;
        x1[i] = a1; d1[i] = r1 * r1; del1[i] = (step - 2 * ad1) * step; sgn1[i] = r1 >= 0 ? 1 : -1;
    }
    int32_t best_dist = 1 << 30; int bu = 0, bs0 = 0, bs1 = 0, bs2 = 0, bs3 = 0;
    for (int u = 0; u < 4; ++u) {
        int32_t qc[4][2][2];
        for (int q = 0; q < 4; ++q) for (int s = 0; s < 2; ++s) {
            int32_t bd = 0, md = 1 << 30; int par = 0;
            for (int j = 0; j < 4; ++j) {
                int bit = BW16_BASE_U[u][j] ^ s, idx = 4 * q + j;
                bd += bit ? d1[idx] : d0[idx]; par ^= ((bit ? x1[idx] : x0[idx]) & 1);
                md = std::min(md, bit ? del1[idx] : del0[idx]);
            }
            qc[q][s][par] = bd; qc[q][s][par ^ 1] = bd + md;
        }
        int32_t L[2][2], R[2][2]; int Ls[2][2], Rs[2][2];
        for (int xs = 0; xs < 2; ++xs) for (int p = 0; p < 2; ++p) {
            int32_t l0 = std::min(qc[0][0][0]+qc[1][xs][p], qc[0][0][1]+qc[1][xs][p^1]);
            int32_t l1 = std::min(qc[0][1][0]+qc[1][1^xs][p], qc[0][1][1]+qc[1][1^xs][p^1]);
            L[xs][p] = std::min(l0, l1); Ls[xs][p] = l1 < l0 ? 1 : 0;
            int32_t r0 = std::min(qc[2][0][0]+qc[3][xs][p], qc[2][0][1]+qc[3][xs][p^1]);
            int32_t r1 = std::min(qc[2][1][0]+qc[3][1^xs][p], qc[2][1][1]+qc[3][1^xs][p^1]);
            R[xs][p] = std::min(r0, r1); Rs[xs][p] = r1 < r0 ? 1 : 0;
        }
        for (int xs = 0; xs < 2; ++xs) for (int p = 0; p < 2; ++p) {
            int32_t tot = L[xs][p] + R[xs][p];
            if (tot < best_dist) { best_dist = tot; bu = u; bs0 = Ls[xs][p]; bs1 = bs0 ^ xs; bs2 = Rs[xs][p]; bs3 = bs2 ^ xs; }
        }
    }
    int qs[4] = {bs0, bs1, bs2, bs3}; int32_t xw[16], delw[16], sgnw[16], cw[16];
    int par = 0, best_j = 0; int32_t best_del = 1 << 30;
    for (int q = 0; q < 4; ++q) for (int j = 0; j < 4; ++j) {
        int i = 4 * q + j, bit = BW16_BASE_U[bu][j] ^ qs[q];
        cw[i] = bit; xw[i] = bit ? x1[i] : x0[i]; delw[i] = bit ? del1[i] : del0[i]; sgnw[i] = bit ? sgn1[i] : sgn0[i];
        par ^= (xw[i] & 1); if (delw[i] < best_del) { best_del = delw[i]; best_j = i; }
    }
    if (par) xw[best_j] += sgnw[best_j];
    for (int i = 0; i < 16; ++i) q_out[i] = int16_t(cw[i] + (xw[i] << 1));
}

inline void encode_bw16_int_scalar(const int16_t u[16], int k, bool half_rate, uint8_t r_out[16]) {
    int32_t c[16];
    for (int j = 0; j < 16; ++j) {
        int32_t s = 0; for (int i = 0; i < 16; ++i) s += int32_t(u[i]) * int32_t(G_BW16_INV4[i][j]);
        c[j] = s >> 2;
    }
    if (!half_rate) { int32_t m = (1 << k) - 1; for (int j = 0; j < 16; ++j) r_out[j] = uint8_t(c[j] & m); }
    else {
        for (int j = 0; j < 16; ++j) {
            int32_t sj = int32_t(H_BW16_S[j][j]) << k, qj = floor_div_int(c[j], sj);
            r_out[j] = uint8_t(c[j] - qj * sj);
            for (int col = j; col < 16; ++col) if (H_BW16_S[j][col]) c[col] -= qj * (int32_t(H_BW16_S[j][col]) << k);
        }
    }
}

inline void decode_bw16_int_scalar(const uint8_t r[16], int k, bool half_rate, int16_t u_out[16]) {
    int16_t v0[16], q[16]; mul_G_BW16_scalar(r, v0);
    if (!half_rate) { q_bw16_int_scalar(v0, k, q); for (int i = 0; i < 16; ++i) u_out[i] = int16_t(v0[i] - (q[i] << k)); }
    else {
        int16_t Y[16];
        for (int p = 0; p < 8; ++p) { Y[2*p] = int16_t(v0[2*p]+v0[2*p+1]); Y[2*p+1] = int16_t(v0[2*p+1]-v0[2*p]); }
        q_bw16_int_scalar(Y, k + 1, q);
        for (int p = 0; p < 8; ++p) { u_out[2*p] = int16_t(v0[2*p]-((q[2*p]-q[2*p+1])<<k)); u_out[2*p+1] = int16_t(v0[2*p+1]-((q[2*p]+q[2*p+1])<<k)); }
    }
}

inline int32_t eval_leech_cw_scalar_ref(
    int h, int p, int wi,
    const int32_t d_near[24][4], const int32_t z_near[24][4], const int32_t del_z[24][4],
    uint8_t out_tbs[6], uint8_t out_zfs[6])
{
    constexpr int32_t INF = 1 << 28;
    int32_t dp[4] = {0, INF, INF, INF};
    uint8_t bp_tb[6][4], bp_zf[6][4], czp[6][2];
    for (int c = 0; c < 6; ++c) {
        int off = 4 * c, s = H6_WORDS[wi][c];
        int32_t ndp[4] = {INF, INF, INF, INF};
        for (int tb = 0; tb < 2; ++tb) {
            uint8_t mask = MOG_COL_MASKS[p][s * 2 + tb];
            int32_t bd = 0, md = INF; int zp = 0;
            for (int r = 0; r < 4; ++r) {
                int res = h + (((mask >> r) & 1) << 1);
                bd += d_near[off + r][res]; zp ^= (z_near[off + r][res] & 1); md = std::min(md, del_z[off + r][res]);
            }
            czp[c][tb] = uint8_t(zp);
            for (int zf = 0; zf < 2; ++zf) {
                int zc = zp ^ zf, xm = (tb << 1) | zc;
                int32_t cost = zf ? (bd + md) : bd;
                for (int ps = 0; ps < 4; ++ps) {
                    int ns = ps ^ xm, v = dp[ps] + cost;
                    if (v < ndp[ns]) { ndp[ns] = v; bp_tb[c][ns] = uint8_t(tb); bp_zf[c][ns] = uint8_t(zf); }
                }
            }
        }
        std::memcpy(dp, ndp, sizeof(dp));
    }
    int st = (p << 1) | h;
    for (int c = 5; c >= 0; --c) {
        uint8_t tb = bp_tb[c][st], zf = bp_zf[c][st];
        out_tbs[c] = tb; out_zfs[c] = zf;
        st ^= ((tb << 1) | (czp[c][tb] ^ zf));
    }
    return dp[(p << 1) | h];
}

inline void q_leech24_oracle_scalar(const int16_t Y[24], int shift, int16_t q_out[24]) {
    const int32_t F = 1 << shift, half = F << 1, step = F << 2;
    int32_t z_near[24][4], d_near[24][4], del_z[24][4], sgn_z[24][4];
    for (int i = 0; i < 24; ++i) for (int r = 0; r < 4; ++r) {
        int32_t w = int32_t(Y[i]) - r * F, z = arith_shr(w + half, shift + 2), rem = w - z * step;
        int32_t ar = rem >= 0 ? rem : -rem;
        z_near[i][r] = z; d_near[i][r] = rem * rem; del_z[i][r] = (step - 2 * ar) * step; sgn_z[i][r] = rem >= 0 ? 1 : -1;
    }
    int32_t best_valid = 1 << 28; int win_sec = 0, win_wi = 0; uint8_t btbs[6]{}, bzfs[6]{};
    for (int sec = 0; sec < 4; ++sec) for (int wi = 0; wi < 64; ++wi) {
        uint8_t tbs[6], zfs[6];
        int32_t d = eval_leech_cw_scalar_ref(sec >> 1, sec & 1, wi, d_near, z_near, del_z, tbs, zfs);
        if (d < best_valid) { best_valid = d; win_sec = sec; win_wi = wi; std::memcpy(btbs, tbs, 6); std::memcpy(bzfs, zfs, 6); }
    }
    int h = win_sec >> 1, p = win_sec & 1;
    for (int c = 0; c < 6; ++c) {
        int off = 4 * c, s = H6_WORDS[win_wi][c]; uint8_t mask = MOG_COL_MASKS[p][s * 2 + btbs[c]];
        int br = 0; int32_t md = 1 << 28;
        for (int r = 0; r < 4; ++r) { int res = h + (((mask >> r) & 1) << 1); if (del_z[off + r][res] < md) { md = del_z[off + r][res]; br = r; } }
        for (int r = 0; r < 4; ++r) {
            int res = h + (((mask >> r) & 1) << 1);
            int32_t zr = z_near[off + r][res] + ((bzfs[c] && r == br) ? sgn_z[off + r][res] : 0);
            q_out[off + r] = int16_t(res + (zr << 2));
        }
    }
}

inline void encode_leech24_int_scalar(const int16_t u[24], int k, bool half_rate, uint8_t r_out[24]) {
    int32_t c[24];
    for (int j = 0; j < 24; ++j) {
        int32_t s = 0; for (int i = 0; i < 24; ++i) s += int32_t(u[i]) * int32_t(G_L24_INV8[i][j]);
        c[j] = s >> 3;
    }
    if (!half_rate) { int32_t m = (1 << k) - 1; for (int j = 0; j < 24; ++j) r_out[j] = uint8_t(c[j] & m); }
    else {
        for (int j = 0; j < 24; ++j) {
            int32_t sj = int32_t(H_L24_S[j][j]) << k, qj = floor_div_int(c[j], sj);
            r_out[j] = uint8_t(c[j] - qj * sj);
            for (int col = j; col < 24; ++col) if (H_L24_S[j][col]) c[col] -= qj * (int32_t(H_L24_S[j][col]) << k);
        }
    }
}

inline void decode_leech24_int_scalar(const uint8_t r[24], int k, bool half_rate, int16_t u_out[24]) {
    int16_t v0[24], q[24]; mul_G_L24_scalar(r, v0);
    if (!half_rate) { q_leech24_oracle_scalar(v0, k, q); for (int i = 0; i < 24; ++i) u_out[i] = int16_t(v0[i] - (q[i] << k)); }
    else {
        int16_t Yh[24];
        for (int p = 0; p < 12; ++p) { Yh[2*p] = int16_t((v0[2*p]+v0[2*p+1])>>1); Yh[2*p+1] = int16_t((v0[2*p+1]-v0[2*p])>>1); }
        q_leech24_oracle_scalar(Yh, k, q);
        for (int p = 0; p < 12; ++p) { u_out[2*p] = int16_t(v0[2*p]-((q[2*p]-q[2*p+1])<<k)); u_out[2*p+1] = int16_t(v0[2*p+1]-((q[2*p]+q[2*p+1])<<k)); }
    }
}

// ============================================================================
// 2. V3-COMPATIBLE BITPLANE UNPACK, PRE-ROTATED QUERY & MULTI-QUERY CONTRACTION
// ============================================================================

inline void pack_32lanes_bitplane(const uint8_t in[32], int w, uint8_t* dst) {
    uint32_t p[4] = {0, 0, 0, 0};
    for (int i = 0; i < 32; ++i) {
        uint32_t v = in[i];
        for (int b = 0; b < w; ++b) p[b] |= (((v >> b) & 1u) << i);
    }
    std::memcpy(dst, p, size_t(w) * 4);
}

template <int W>
LATTICE_V4_FORCEINLINE __m512i unpack_32lanes_ct(const uint8_t* src) {
    uint32_t p0, p1;
    std::memcpy(&p0, src, 4);
    std::memcpy(&p1, src + 4, 4);
    __m512i v = _mm512_maskz_set1_epi16(static_cast<__mmask32>(p0), 1);
    v = _mm512_mask_add_epi16(v, static_cast<__mmask32>(p1), v, _mm512_set1_epi16(2));
    if constexpr (W >= 3) {
        uint32_t p2; std::memcpy(&p2, src + 8, 4);
        v = _mm512_mask_add_epi16(v, static_cast<__mmask32>(p2), v, _mm512_set1_epi16(4));
    }
    if constexpr (W >= 4) {
        uint32_t p3; std::memcpy(&p3, src + 12, 4);
        v = _mm512_mask_add_epi16(v, static_cast<__mmask32>(p3), v, _mm512_set1_epi16(8));
    }
    return v;
}

// Pre-rotate M queries into transposed layout q_rot_t[D * M] (so q_rot_t[i * M + q] is contiguous!).
// LAT_ID: 0=Z^D, 1=E8, 2=BW16, 3=Leech24, 4=FP16, 5=FP32
inline void prepare_q_rot(int lat_id, bool half_rate, int D, int M, const float* q_in, float* q_rot_t) {
    for (int qi = 0; qi < M; ++qi) {
        const float* q = q_in + size_t(qi) * D;
        if (!half_rate || lat_id == 0 || lat_id >= 4) {
            for (int i = 0; i < D; ++i) q_rot_t[size_t(i) * M + qi] = q[i];
        } else if (lat_id == 1 || lat_id == 3) {
            for (int p = 0; p < D / 2; ++p) {
                float a = q[2 * p], b = q[2 * p + 1];
                q_rot_t[size_t(2 * p) * M + qi]     = a + b;
                q_rot_t[size_t(2 * p + 1) * M + qi] = b - a;
            }
        } else { // BW16 HALF=1 (GS_BW16 is unhalved -> 0.5x scale on q_rot)
            for (int p = 0; p < D / 2; ++p) {
                float a = q[2 * p], b = q[2 * p + 1];
                q_rot_t[size_t(2 * p) * M + qi]     = 0.5f * (a + b);
                q_rot_t[size_t(2 * p + 1) * M + qi] = 0.5f * (b - a);
            }
        }
    }
}

template <int D_BLK>
LATTICE_V4_FORCEINLINE void fuse_dot32_m1(const __m512i u[D_BLK], const float* q_rot, __m512& acc_lo, __m512& acc_hi) {
    // 2-level pairwise block accumulation: cuts FP32 rounding error ~4x AND hides FMA latency!
    __m512 bl0 = _mm512_setzero_ps(), bh0 = _mm512_setzero_ps();
    __m512 bl1 = _mm512_setzero_ps(), bh1 = _mm512_setzero_ps();
    for (int i = 0; i < D_BLK; i += 2) {
        __m512 q0 = _mm512_set1_ps(q_rot[i]);
        __m512 q1 = _mm512_set1_ps(q_rot[i + 1]);
        bl0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(u[i]))),          q0, bl0);
        bh0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(u[i], 1))),    q0, bh0);
        bl1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(u[i + 1]))),      q1, bl1);
        bh1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(u[i + 1], 1))),q1, bh1);
    }
    acc_lo = _mm512_add_ps(acc_lo, _mm512_add_ps(bl0, bl1));
    acc_hi = _mm512_add_ps(acc_hi, _mm512_add_ps(bh0, bh1));
}

// Register-tiled multi-query contraction with 2-level block accumulation (zero load-to-FMA stall, ~4x tighter FP32 parity!)
template <int D_BLK, int M>
LATTICE_V4_FORCEINLINE void fuse_dot32_multi(const __m512i u[D_BLK], const float* q_rot_t, float acc_buf[M][32]) {
    if constexpr (M == 8) {
        __m512 al0 = _mm512_setzero_ps(), ah0 = _mm512_setzero_ps();
        __m512 al1 = _mm512_setzero_ps(), ah1 = _mm512_setzero_ps();
        __m512 al2 = _mm512_setzero_ps(), ah2 = _mm512_setzero_ps();
        __m512 al3 = _mm512_setzero_ps(), ah3 = _mm512_setzero_ps();
        __m512 al4 = _mm512_setzero_ps(), ah4 = _mm512_setzero_ps();
        __m512 al5 = _mm512_setzero_ps(), ah5 = _mm512_setzero_ps();
        __m512 al6 = _mm512_setzero_ps(), ah6 = _mm512_setzero_ps();
        __m512 al7 = _mm512_setzero_ps(), ah7 = _mm512_setzero_ps();
        for (int i = 0; i < D_BLK; ++i) {
            __m512 fl = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(u[i])));
            __m512 fh = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(u[i], 1)));
            const float* qp = q_rot_t + size_t(i) * 8;
            __m512 q0 = _mm512_set1_ps(qp[0]); al0 = _mm512_fmadd_ps(fl, q0, al0); ah0 = _mm512_fmadd_ps(fh, q0, ah0);
            __m512 q1 = _mm512_set1_ps(qp[1]); al1 = _mm512_fmadd_ps(fl, q1, al1); ah1 = _mm512_fmadd_ps(fh, q1, ah1);
            __m512 q2 = _mm512_set1_ps(qp[2]); al2 = _mm512_fmadd_ps(fl, q2, al2); ah2 = _mm512_fmadd_ps(fh, q2, ah2);
            __m512 q3 = _mm512_set1_ps(qp[3]); al3 = _mm512_fmadd_ps(fl, q3, al3); ah3 = _mm512_fmadd_ps(fh, q3, ah3);
            __m512 q4 = _mm512_set1_ps(qp[4]); al4 = _mm512_fmadd_ps(fl, q4, al4); ah4 = _mm512_fmadd_ps(fh, q4, ah4);
            __m512 q5 = _mm512_set1_ps(qp[5]); al5 = _mm512_fmadd_ps(fl, q5, al5); ah5 = _mm512_fmadd_ps(fh, q5, ah5);
            __m512 q6 = _mm512_set1_ps(qp[6]); al6 = _mm512_fmadd_ps(fl, q6, al6); ah6 = _mm512_fmadd_ps(fh, q6, ah6);
            __m512 q7 = _mm512_set1_ps(qp[7]); al7 = _mm512_fmadd_ps(fl, q7, al7); ah7 = _mm512_fmadd_ps(fh, q7, ah7);
        }
        _mm512_store_ps(acc_buf[0], _mm512_add_ps(_mm512_load_ps(acc_buf[0]), al0)); _mm512_store_ps(acc_buf[0] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[0] + 16), ah0));
        _mm512_store_ps(acc_buf[1], _mm512_add_ps(_mm512_load_ps(acc_buf[1]), al1)); _mm512_store_ps(acc_buf[1] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[1] + 16), ah1));
        _mm512_store_ps(acc_buf[2], _mm512_add_ps(_mm512_load_ps(acc_buf[2]), al2)); _mm512_store_ps(acc_buf[2] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[2] + 16), ah2));
        _mm512_store_ps(acc_buf[3], _mm512_add_ps(_mm512_load_ps(acc_buf[3]), al3)); _mm512_store_ps(acc_buf[3] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[3] + 16), ah3));
        _mm512_store_ps(acc_buf[4], _mm512_add_ps(_mm512_load_ps(acc_buf[4]), al4)); _mm512_store_ps(acc_buf[4] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[4] + 16), ah4));
        _mm512_store_ps(acc_buf[5], _mm512_add_ps(_mm512_load_ps(acc_buf[5]), al5)); _mm512_store_ps(acc_buf[5] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[5] + 16), ah5));
        _mm512_store_ps(acc_buf[6], _mm512_add_ps(_mm512_load_ps(acc_buf[6]), al6)); _mm512_store_ps(acc_buf[6] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[6] + 16), ah6));
        _mm512_store_ps(acc_buf[7], _mm512_add_ps(_mm512_load_ps(acc_buf[7]), al7)); _mm512_store_ps(acc_buf[7] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[7] + 16), ah7));
    } else {
        alignas(64) float fl_buf[D_BLK][16];
        alignas(64) float fh_buf[D_BLK][16];
        for (int i = 0; i < D_BLK; ++i) {
            __m256i lo16 = _mm512_castsi512_si256(u[i]);
            __m256i hi16 = _mm512_extracti64x4_epi64(u[i], 1);
            _mm512_store_ps(fl_buf[i], _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(lo16)));
            _mm512_store_ps(fh_buf[i], _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(hi16)));
        }
        for (int qb = 0; qb < M; qb += 8) {
            __m512 al0 = _mm512_setzero_ps(), ah0 = _mm512_setzero_ps();
            __m512 al1 = _mm512_setzero_ps(), ah1 = _mm512_setzero_ps();
            __m512 al2 = _mm512_setzero_ps(), ah2 = _mm512_setzero_ps();
            __m512 al3 = _mm512_setzero_ps(), ah3 = _mm512_setzero_ps();
            __m512 al4 = _mm512_setzero_ps(), ah4 = _mm512_setzero_ps();
            __m512 al5 = _mm512_setzero_ps(), ah5 = _mm512_setzero_ps();
            __m512 al6 = _mm512_setzero_ps(), ah6 = _mm512_setzero_ps();
            __m512 al7 = _mm512_setzero_ps(), ah7 = _mm512_setzero_ps();
            for (int i = 0; i < D_BLK; ++i) {
                __m512 fl = _mm512_load_ps(fl_buf[i]);
                __m512 fh = _mm512_load_ps(fh_buf[i]);
                const float* qp = q_rot_t + size_t(i) * M + qb;
                __m512 q0 = _mm512_set1_ps(qp[0]); al0 = _mm512_fmadd_ps(fl, q0, al0); ah0 = _mm512_fmadd_ps(fh, q0, ah0);
                __m512 q1 = _mm512_set1_ps(qp[1]); al1 = _mm512_fmadd_ps(fl, q1, al1); ah1 = _mm512_fmadd_ps(fh, q1, ah1);
                __m512 q2 = _mm512_set1_ps(qp[2]); al2 = _mm512_fmadd_ps(fl, q2, al2); ah2 = _mm512_fmadd_ps(fh, q2, ah2);
                __m512 q3 = _mm512_set1_ps(qp[3]); al3 = _mm512_fmadd_ps(fl, q3, al3); ah3 = _mm512_fmadd_ps(fh, q3, ah3);
                __m512 q4 = _mm512_set1_ps(qp[4]); al4 = _mm512_fmadd_ps(fl, q4, al4); ah4 = _mm512_fmadd_ps(fh, q4, ah4);
                __m512 q5 = _mm512_set1_ps(qp[5]); al5 = _mm512_fmadd_ps(fl, q5, al5); ah5 = _mm512_fmadd_ps(fh, q5, ah5);
                __m512 q6 = _mm512_set1_ps(qp[6]); al6 = _mm512_fmadd_ps(fl, q6, al6); ah6 = _mm512_fmadd_ps(fh, q6, ah6);
                __m512 q7 = _mm512_set1_ps(qp[7]); al7 = _mm512_fmadd_ps(fl, q7, al7); ah7 = _mm512_fmadd_ps(fh, q7, ah7);
            }
            _mm512_store_ps(acc_buf[qb + 0], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 0]), al0)); _mm512_store_ps(acc_buf[qb + 0] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 0] + 16), ah0));
            _mm512_store_ps(acc_buf[qb + 1], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 1]), al1)); _mm512_store_ps(acc_buf[qb + 1] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 1] + 16), ah1));
            _mm512_store_ps(acc_buf[qb + 2], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 2]), al2)); _mm512_store_ps(acc_buf[qb + 2] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 2] + 16), ah2));
            _mm512_store_ps(acc_buf[qb + 3], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 3]), al3)); _mm512_store_ps(acc_buf[qb + 3] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 3] + 16), ah3));
            _mm512_store_ps(acc_buf[qb + 4], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 4]), al4)); _mm512_store_ps(acc_buf[qb + 4] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 4] + 16), ah4));
            _mm512_store_ps(acc_buf[qb + 5], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 5]), al5)); _mm512_store_ps(acc_buf[qb + 5] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 5] + 16), ah5));
            _mm512_store_ps(acc_buf[qb + 6], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 6]), al6)); _mm512_store_ps(acc_buf[qb + 6] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 6] + 16), ah6));
            _mm512_store_ps(acc_buf[qb + 7], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 7]), al7)); _mm512_store_ps(acc_buf[qb + 7] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 7] + 16), ah7));
        }
    }
}

// ============================================================================
// 3. E8 CPU V4: ZERO-MULTIPLY HALF-SHIFT DUALITY + FUSED mul_H_E8 + DIRECT RES
//    Exact identity: (dist1 - dist0)/(2F) = 4F - sum|d0| + par1*(2*min|d0|) - par0*(2F - 2*max|d0|)
// ============================================================================

template <int SHIFT>
LATTICE_V4_FORCEINLINE void q_e8_res_v4(const __m512i Y[8], __m512i res_out[8]) {
    constexpr int F = 1 << SHIFT;
    constexpr int STEP = 1 << (SHIFT + 1);
    const __m512i vF = _mm512_set1_epi16(int16_t(F));
    const __m512i vStep = _mm512_set1_epi16(int16_t(STEP));
    const __m512i v4F = _mm512_set1_epi16(int16_t(4 * F));
    const __m512i vOne = _mm512_set1_epi16(1);

    __m512i d0[8], ad[8];
    __m512i par0 = _mm512_setzero_si512();
    __m512i neg_p = _mm512_setzero_si512();
    __m512i sum_ad = _mm512_setzero_si512();
    __m512i max_ad = _mm512_setzero_si512();
    __m512i min_ad = _mm512_set1_epi16(int16_t(F + 1));

    for (int i = 0; i < 8; ++i) {
        __m512i x0 = _mm512_srai_epi16(_mm512_add_epi16(Y[i], vF), SHIFT + 1);
        __m512i d  = _mm512_sub_epi16(Y[i], _mm512_slli_epi16(x0, SHIFT + 1));
        __m512i a  = _mm512_abs_epi16(d);
        d0[i] = d; ad[i] = a;
        par0 = _mm512_xor_si512(par0, x0);
        neg_p = _mm512_xor_si512(neg_p, d);
        sum_ad = _mm512_add_epi16(sum_ad, a);
        max_ad = _mm512_max_epi16(max_ad, a);
        min_ad = _mm512_min_epi16(min_ad, a);
    }

    const __mmask32 need0 = _mm512_test_epi16_mask(par0, vOne);
    const __mmask32 need1 = static_cast<__mmask32>(need0 ^ _mm512_movepi16_mask(neg_p));
    const __m512i pen0 = _mm512_sub_epi16(vStep, _mm512_slli_epi16(max_ad, 1));
    const __m512i pen1 = _mm512_slli_epi16(min_ad, 1);
    const __m512i rhs  = _mm512_mask_add_epi16(sum_ad, need0, sum_ad, pen0);
    const __m512i lhs  = _mm512_mask_add_epi16(v4F, need1, v4F, pen1);
    const __mmask32 pick1 = _mm512_cmplt_epi16_mask(lhs, rhs);

    const __m512i target_ad = _mm512_mask_blend_epi16(pick1, max_ad, min_ad);
    __mmask32 pending = static_cast<__mmask32>((need0 & ~pick1) | (need1 & pick1));

    for (int i = 0; i < 8; ++i) {
        const __mmask32 hit = static_cast<__mmask32>(pending & _mm512_cmpeq_epi16_mask(ad[i], target_ad));
        pending = static_cast<__mmask32>(pending & ~hit);
        const __mmask32 neg = _mm512_movepi16_mask(d0[i]);
        __m512i r = _mm512_mask_add_epi16(d0[i], static_cast<__mmask32>(pick1 & neg), d0[i], vF);
        r = _mm512_mask_sub_epi16(r, static_cast<__mmask32>(pick1 & ~neg), r, vF);
        const __mmask32 rneg = static_cast<__mmask32>(neg ^ pick1);
        r = _mm512_mask_add_epi16(r, static_cast<__mmask32>(hit & rneg), r, vStep);
        r = _mm512_mask_sub_epi16(r, static_cast<__mmask32>(hit & ~rneg), r, vStep);
        res_out[i] = r;
    }
}

template <int K, bool HALF>
LATTICE_V4_FORCEINLINE void decode_e8_res_v4(const uint8_t* packed, __m512i res_out[8]) {
    __m512i r[8], Y[8];
    const uint8_t* ptr = packed;
    auto uo = [&]<int J>() {
        constexpr int W = HALF ? (K + (H_E8_S[J][J] == 2 ? 1 : 0)) : K;
        r[J] = unpack_32lanes_ct<W>(ptr);
        ptr += 4 * W;
    };
    uo.template operator()<0>(); uo.template operator()<1>(); uo.template operator()<2>(); uo.template operator()<3>();
    uo.template operator()<4>(); uo.template operator()<5>(); uo.template operator()<6>(); uo.template operator()<7>();
    if constexpr (!HALF) mul_G_E8_avx512(r, Y);
    else                 mul_H_E8_avx512(r, Y);
    q_e8_res_v4<K>(Y, res_out);
}

// ============================================================================
// 4. BW16 CPU V4: ZERO-MULTIPLY HALF-SHIFT DUALITY + QUARTER-TRELLIS + 0x6CA0
//    Exact linear objective: d_{c_i}^2 = F * |d_{c_i}| - |d0|*(F - |d0|), del = F * 4*(F - |d_{c_i}|)!
//    Zero vpmullw, zero x1/d1/del1/sgn1 8 KiB stack spill, GPR-only parities!
// ============================================================================

template <int SHIFT>
LATTICE_V4_FORCEINLINE void q_bw16_res_v4(const __m512i Y[16], __m512i res_out[16]) {
    constexpr int F = 1 << SHIFT;
    constexpr int STEP = 1 << (SHIFT + 1);
    const __m512i vF = _mm512_set1_epi16(int16_t(F));
    const __m512i v4F = _mm512_set1_epi16(int16_t(4 * F));
    const __m512i vStep = _mm512_set1_epi16(int16_t(STEP));
    const __m512i vOne = _mm512_set1_epi16(1);

    alignas(64) int16_t d0_s[16][32];
    __m512i a0[16];
    uint32_t p0_m[16], neg_m[16], p1_m[16];
    for (int i = 0; i < 16; ++i) {
        __m512i x0 = _mm512_srai_epi16(_mm512_add_epi16(Y[i], vF), SHIFT + 1);
        __m512i d  = _mm512_sub_epi16(Y[i], _mm512_slli_epi16(x0, SHIFT + 1));
        _mm512_store_si512(d0_s[i], d);
        a0[i] = _mm512_abs_epi16(d);
        p0_m[i]  = static_cast<uint32_t>(_mm512_test_epi16_mask(x0, vOne));
        neg_m[i] = static_cast<uint32_t>(_mm512_movepi16_mask(d));
        p1_m[i]  = p0_m[i] ^ neg_m[i];
    }

    uint32_t neg_q[4];
    for (int q = 0; q < 4; ++q) {
        neg_q[q] = neg_m[4*q] ^ neg_m[4*q + 1] ^ neg_m[4*q + 2] ^ neg_m[4*q + 3];
    }

    auto eval_quarter = [&](int q, int u, __m512i qc[2][2]) {
        const int off = 4 * q;
        const int b1 = (u & 1);
        const int b2 = (u >> 1) & 1;
        const int b3 = b1 ^ b2;
        const __m512i c0 = a0[off + 0];
        const __m512i c1 = b1 ? _mm512_sub_epi16(vF, a0[off + 1]) : a0[off + 1];
        const __m512i c2 = b2 ? _mm512_sub_epi16(vF, a0[off + 2]) : a0[off + 2];
        const __m512i c3 = b3 ? _mm512_sub_epi16(vF, a0[off + 3]) : a0[off + 3];
        const __m512i bd0 = _mm512_add_epi16(_mm512_add_epi16(c0, c1), _mm512_add_epi16(c2, c3));
        const __m512i bd1 = _mm512_sub_epi16(v4F, bd0);
        const __m512i mx  = _mm512_max_epi16(_mm512_max_epi16(c0, c1), _mm512_max_epi16(c2, c3));
        const __m512i mn  = _mm512_min_epi16(_mm512_min_epi16(c0, c1), _mm512_min_epi16(c2, c3));
        const __m512i md0 = _mm512_slli_epi16(_mm512_sub_epi16(vF, mx), 2);
        const __m512i md1 = _mm512_slli_epi16(mn, 2);
        const __m512i bd0f = _mm512_add_epi16(bd0, md0);
        const __m512i bd1f = _mm512_add_epi16(bd1, md1);
        const uint32_t ps0 = p0_m[off] ^ (b1 ? p1_m[off+1] : p0_m[off+1])
                           ^ (b2 ? p1_m[off+2] : p0_m[off+2]) ^ (b3 ? p1_m[off+3] : p0_m[off+3]);
        const uint32_t ps1 = ps0 ^ neg_q[q];
        qc[0][0] = _mm512_mask_blend_epi16(static_cast<__mmask32>(ps0), bd0, bd0f);
        qc[0][1] = _mm512_mask_blend_epi16(static_cast<__mmask32>(ps0), bd0f, bd0);
        qc[1][0] = _mm512_mask_blend_epi16(static_cast<__mmask32>(ps1), bd1, bd1f);
        qc[1][1] = _mm512_mask_blend_epi16(static_cast<__mmask32>(ps1), bd1f, bd1);
    };

    auto merge_pair = [](const __m512i A[2][2], const __m512i B[2][2], __m512i out[2][2], uint32_t out_s[2][2]) {
        for (int xs = 0; xs < 2; ++xs) for (int p = 0; p < 2; ++p) {
            __m512i c0 = _mm512_min_epi16(_mm512_add_epi16(A[0][0], B[xs][p]),
                                          _mm512_add_epi16(A[0][1], B[xs][p ^ 1]));
            __m512i c1 = _mm512_min_epi16(_mm512_add_epi16(A[1][0], B[1 ^ xs][p]),
                                          _mm512_add_epi16(A[1][1], B[1 ^ xs][p ^ 1]));
            __mmask32 pk = _mm512_cmplt_epi16_mask(c1, c0);
            out[xs][p] = _mm512_mask_blend_epi16(pk, c0, c1);
            out_s[xs][p] = static_cast<uint32_t>(pk);
        }
    };

    __m512i best_dist = _mm512_set1_epi16(32767);
    uint32_t best_u0 = 0, best_u1 = 0, best_s0 = 0, best_s1 = 0, best_s2 = 0, best_s3 = 0;

    for (int u = 0; u < 4; ++u) {
        __m512i qcA[2][2], qcB[2][2], L[2][2], R[2][2];
        uint32_t Ls[2][2], Rs[2][2];
        eval_quarter(0, u, qcA);
        eval_quarter(1, u, qcB);
        merge_pair(qcA, qcB, L, Ls);
        eval_quarter(2, u, qcA);
        eval_quarter(3, u, qcB);
        merge_pair(qcA, qcB, R, Rs);

        const uint32_t u0_m = (u & 1) ? 0xFFFFFFFFu : 0u;
        const uint32_t u1_m = (u & 2) ? 0xFFFFFFFFu : 0u;
        for (int xs = 0; xs < 2; ++xs) {
            const uint32_t xs_m = xs ? 0xFFFFFFFFu : 0u;
            for (int p = 0; p < 2; ++p) {
                __m512i tot = _mm512_add_epi16(L[xs][p], R[xs][p]);
                uint32_t lt = static_cast<uint32_t>(_mm512_cmplt_epi16_mask(tot, best_dist));
                best_dist = _mm512_mask_blend_epi16(static_cast<__mmask32>(lt), best_dist, tot);
                best_u0 = (best_u0 & ~lt) | (u0_m & lt);
                best_u1 = (best_u1 & ~lt) | (u1_m & lt);
                uint32_t s0 = Ls[xs][p], s2 = Rs[xs][p];
                best_s0 = (best_s0 & ~lt) | (s0 & lt);
                best_s1 = (best_s1 & ~lt) | ((s0 ^ xs_m) & lt);
                best_s2 = (best_s2 & ~lt) | (s2 & lt);
                best_s3 = (best_s3 & ~lt) | ((s2 ^ xs_m) & lt);
            }
        }
    }

    const uint32_t u_bit[4] = {0u, best_u0, best_u1, best_u0 ^ best_u1};
    const uint32_t q_sgn[4] = {best_s0, best_s1, best_s2, best_s3};
    __m512i adw[16];
    uint32_t cw_m[16];
    uint32_t par = 0u;
    __m512i max_ad = _mm512_setzero_si512();

    for (int q = 0; q < 4; ++q) for (int j = 0; j < 4; ++j) {
        const int i = 4 * q + j;
        const uint32_t bm = u_bit[j] ^ q_sgn[q];
        cw_m[i] = bm;
        par ^= p0_m[i] ^ (bm & neg_m[i]);
        __m512i aw = _mm512_mask_sub_epi16(a0[i], static_cast<__mmask32>(bm), vF, a0[i]);
        adw[i] = aw;
        max_ad = _mm512_max_epi16(max_ad, aw);
    }

    uint32_t pending = par;
    for (int i = 0; i < 16; ++i) {
        const __m512i d = _mm512_load_si512(d0_s[i]);
        const uint32_t bm = cw_m[i];
        const uint32_t neg = neg_m[i];
        const uint32_t hit = pending & static_cast<uint32_t>(_mm512_cmpeq_epi16_mask(adw[i], max_ad));
        pending &= ~hit;
        __m512i r = _mm512_mask_add_epi16(d, static_cast<__mmask32>(bm & neg), d, vF);
        r = _mm512_mask_sub_epi16(r, static_cast<__mmask32>(bm & ~neg), r, vF);
        const uint32_t rneg = neg ^ bm;
        r = _mm512_mask_add_epi16(r, static_cast<__mmask32>(hit & rneg), r, vStep);
        r = _mm512_mask_sub_epi16(r, static_cast<__mmask32>(hit & ~rneg), r, vStep);
        res_out[i] = r;
    }
}

template <int K, bool HALF>
LATTICE_V4_FORCEINLINE void decode_bw16_res_v4(const uint8_t* packed, __m512i res_out[16]) {
    __m512i r[16], Y[16];
    const uint8_t* ptr = packed;
    auto uo = [&]<int J>() {
        constexpr int W = HALF ? (K + (H_BW16_S[J][J] == 2 ? 1 : 0)) : K;
        r[J] = unpack_32lanes_ct<W>(ptr);
        ptr += 4 * W;
    };
    uo.template operator()<0>();  uo.template operator()<1>();  uo.template operator()<2>();  uo.template operator()<3>();
    uo.template operator()<4>();  uo.template operator()<5>();  uo.template operator()<6>();  uo.template operator()<7>();
    uo.template operator()<8>();  uo.template operator()<9>();  uo.template operator()<10>(); uo.template operator()<11>();
    uo.template operator()<12>(); uo.template operator()<13>(); uo.template operator()<14>(); uo.template operator()<15>();
    if constexpr (!HALF) {
        mul_G_BW16_avx512(r, Y);
        q_bw16_res_v4<K>(Y, res_out);
    } else {
        mul_GS_BW16_avx512(r, Y);
        q_bw16_res_v4<K + 1>(Y, res_out);
    }
}

// ============================================================================
// 5. LEECH24 CPU V4 — 3-WAY EXACT SHOOTOUT
//    Solver 0: L24_Horiz_U16_GFNI       (1-vec horizontal exact uint16 vpermw + GFNI 64-word parity)
//    Solver 1: L24_Horiz_U8_VBMI_GFNI   (1-vec horizontal 64-wide uint8 vpermb + GFNI 64-word parity)
//    Solver 2: L24_Vert32_SoA_D6        (32-vec vertical SoA + MOG diff + GF(4) Latin-square D6)
// ============================================================================

// Fast 8x8 in-register int16 transpose across 4 independent 128-bit lanes (32 vectors total).
LATTICE_V4_FORCEINLINE void transpose8x8_4lanes(__m512i r[8]) {
    __m512i t0 = _mm512_unpacklo_epi16(r[0], r[1]), t1 = _mm512_unpackhi_epi16(r[0], r[1]);
    __m512i t2 = _mm512_unpacklo_epi16(r[2], r[3]), t3 = _mm512_unpackhi_epi16(r[2], r[3]);
    __m512i t4 = _mm512_unpacklo_epi16(r[4], r[5]), t5 = _mm512_unpackhi_epi16(r[4], r[5]);
    __m512i t6 = _mm512_unpacklo_epi16(r[6], r[7]), t7 = _mm512_unpackhi_epi16(r[6], r[7]);

    __m512i s0 = _mm512_unpacklo_epi32(t0, t2), s1 = _mm512_unpackhi_epi32(t0, t2);
    __m512i s2 = _mm512_unpacklo_epi32(t1, t3), s3 = _mm512_unpackhi_epi32(t1, t3);
    __m512i s4 = _mm512_unpacklo_epi32(t4, t6), s5 = _mm512_unpackhi_epi32(t4, t6);
    __m512i s6 = _mm512_unpacklo_epi32(t5, t7), s7 = _mm512_unpackhi_epi32(t5, t7);

    r[0] = _mm512_unpacklo_epi64(s0, s4); r[1] = _mm512_unpackhi_epi64(s0, s4);
    r[2] = _mm512_unpacklo_epi64(s1, s5); r[3] = _mm512_unpackhi_epi64(s1, s5);
    r[4] = _mm512_unpacklo_epi64(s2, s6); r[5] = _mm512_unpackhi_epi64(s2, s6);
    r[6] = _mm512_unpacklo_epi64(s3, s7); r[7] = _mm512_unpackhi_epi64(s3, s7);
}

LATTICE_V4_FORCEINLINE void transpose_24x32_to_32x32(const __m512i in[24], int16_t out[32][32]) {
    for (int g = 0; g < 3; ++g) {
        __m512i blk[8];
        for (int i = 0; i < 8; ++i) blk[i] = in[8 * g + i];
        transpose8x8_4lanes(blk);
        for (int r = 0; r < 8; ++r) {
            _mm_store_si128(reinterpret_cast<__m128i*>(&out[0  + r][8 * g]), _mm512_castsi512_si128(blk[r]));
            _mm_store_si128(reinterpret_cast<__m128i*>(&out[8  + r][8 * g]), _mm512_extracti32x4_epi32(blk[r], 1));
            _mm_store_si128(reinterpret_cast<__m128i*>(&out[16 + r][8 * g]), _mm512_extracti32x4_epi32(blk[r], 2));
            _mm_store_si128(reinterpret_cast<__m128i*>(&out[24 + r][8 * g]), _mm512_extracti32x4_epi32(blk[r], 3));
        }
    }
}

LATTICE_V4_FORCEINLINE void transpose_32x32_to_24x32(const int16_t in[32][32], __m512i out[24]) {
    for (int g = 0; g < 3; ++g) {
        __m512i blk[8];
        for (int r = 0; r < 8; ++r) {
            __m128i v0 = _mm_load_si128(reinterpret_cast<const __m128i*>(&in[0  + r][8 * g]));
            __m128i v1 = _mm_load_si128(reinterpret_cast<const __m128i*>(&in[8  + r][8 * g]));
            __m128i v2 = _mm_load_si128(reinterpret_cast<const __m128i*>(&in[16 + r][8 * g]));
            __m128i v3 = _mm_load_si128(reinterpret_cast<const __m128i*>(&in[24 + r][8 * g]));
            __m512i z = _mm512_castsi128_si512(v0);
            z = _mm512_inserti32x4(z, v1, 1);
            z = _mm512_inserti32x4(z, v2, 2);
            z = _mm512_inserti32x4(z, v3, 3);
            blk[r] = z;
        }
        transpose8x8_4lanes(blk);
        for (int i = 0; i < 8; ++i) out[8 * g + i] = blk[i];
    }
}

// Expand 6 bits (1 per MOG column) to 24 bits (4 copies per nibble) via hardware BMI2 PDEP + mul 15!
LATTICE_V4_FORCEINLINE uint32_t expand_6_to_24(uint32_t b6) {
    return _pdep_u32(b6, 0x111111u) * 15u;
}

// Per-half-lattice precomputed 24-coord metrics in ZMMs (reused by both U16 and U8 horizontal solvers!)
struct L24HalfMetrics {
    __m512i remA, aA, aB, dA, dB;
    __m512i col_cu[2], col_tpen[2];
    uint32_t zpA_m, negA_m;
    uint32_t tb24[2];
};

// Compute sum of 4 int16s inside every 64-bit qword (replicated to all 4 lanes of that qword).
LATTICE_V4_FORCEINLINE __m512i sum4_in_qword(__m512i v) {
    __m512i t = _mm512_add_epi16(v, _mm512_ror_epi32(v, 16));
    return _mm512_add_epi16(t, _mm512_shuffle_epi32(t, _MM_PERM_CDAB));
}

// Compute unsigned min of 4 uint16s inside every 64-bit qword (replicated to all 4 lanes of that qword).
LATTICE_V4_FORCEINLINE __m512i min4_in_qword(__m512i v) {
    __m512i t = _mm512_min_epu16(v, _mm512_ror_epi32(v, 16));
    return _mm512_min_epu16(t, _mm512_shuffle_epi32(t, _MM_PERM_CDAB));
}

template <int SHIFT>
LATTICE_V4_FORCEINLINE void l24_build_half_metrics(__m512i Y_v, int h, L24HalfMetrics& out) {
    constexpr int F = 1 << SHIFT;
    constexpr int HALF_S = 1 << (SHIFT + 1);
    const __m512i vHalf = _mm512_set1_epi16(int16_t(HALF_S));
    const __m512i vF = _mm512_set1_epi16(int16_t(F));
    const __m512i vOne = _mm512_set1_epi16(1);

    __m512i w = h ? _mm512_sub_epi16(Y_v, vF) : Y_v;
    __m512i zA = _mm512_srai_epi16(_mm512_add_epi16(w, vHalf), SHIFT + 2);
    __m512i remA = _mm512_sub_epi16(w, _mm512_slli_epi16(zA, SHIFT + 2));
    __m512i aA = _mm512_abs_epi16(remA);
    __m512i aB = _mm512_sub_epi16(vHalf, aA);
    __m512i dA = _mm512_mullo_epi16(aA, aA);
    __m512i e  = _mm512_slli_epi16(_mm512_sub_epi16(vF, aA), SHIFT + 2); // dB - dA = 2*HALF*(F - aA)
    __m512i dB = _mm512_add_epi16(dA, e);

    out.remA = remA; out.aA = aA; out.aB = aB; out.dA = dA; out.dB = dB;
    out.zpA_m  = static_cast<uint32_t>(_mm512_test_epi16_mask(zA, vOne)) & 0xFFFFFFu;
    out.negA_m = static_cast<uint32_t>(_mm512_movepi16_mask(remA)) & 0xFFFFFFu;

    __m512i S0 = sum4_in_qword(dA);
    __m512i E_sum = sum4_in_qword(e);

    // p = 0: sum_p0 = [0, e2+e3, e1+e3, e1+e2] per qword via 2x 1-cycle vpshufb!
    const __m512i shA = _mm512_load_si512(L24_SHUF_P0_A);
    const __m512i shB = _mm512_load_si512(L24_SHUF_P0_B);
    __m512i sum_p0 = _mm512_add_epi16(_mm512_shuffle_epi8(e, shA), _mm512_shuffle_epi8(e, shB));
    __m512i b0_p0 = _mm512_add_epi16(S0, sum_p0);
    __m512i b1_p0 = _mm512_add_epi16(S0, _mm512_sub_epi16(E_sum, sum_p0));
    out.tb24[0] = static_cast<uint32_t>(_mm512_cmplt_epu16_mask(b1_p0, b0_p0)) & 0xFFFFFFu;
    __m512i cu0 = _mm512_min_epu16(b0_p0, b1_p0);
    out.col_cu[0] = cu0;
    out.col_tpen[0] = _mm512_sub_epi16(_mm512_max_epu16(b0_p0, b1_p0), cu0);

    // p = 1: b0 = S0 + [E-e0, e1, e2, e3], b1 = S0 + [e0, E-e1, E-e2, E-e3]
    const __mmask32 m_lane0 = 0x11111111u;
    __m512i e_comp = _mm512_sub_epi16(E_sum, e);
    __m512i b0_p1 = _mm512_add_epi16(S0, _mm512_mask_blend_epi16(m_lane0, e, e_comp));
    __m512i b1_p1 = _mm512_add_epi16(S0, _mm512_mask_blend_epi16(m_lane0, e_comp, e));
    out.tb24[1] = static_cast<uint32_t>(_mm512_cmplt_epu16_mask(b1_p1, b0_p1)) & 0xFFFFFFu;
    __m512i cu1 = _mm512_min_epu16(b0_p1, b1_p1);
    out.col_cu[1] = cu1;
    out.col_tpen[1] = _mm512_sub_epi16(_mm512_max_epu16(b0_p1, b1_p1), cu1);
}

// Compute 64-bit Hexacode parity-flip mask (bit wi == 1 iff xor(tb[c]) != p) via 3x GFNI + vpternlogd + vptestmb!
LATTICE_V4_FORCEINLINE __mmask64 l24_gfni_need64(
    uint32_t tb24, int p, __m512i m0, __m512i m1, __m512i m2, __m512i vDiag)
{
    __m512i t0 = _mm512_gf2p8affine_epi64_epi8(_mm512_set1_epi8(static_cast<char>(tb24 & 0xFFu)), m0, 0);
    __m512i t1 = _mm512_gf2p8affine_epi64_epi8(_mm512_set1_epi8(static_cast<char>((tb24 >> 8) & 0xFFu)), m1, 0);
    __m512i t2 = p
        ? _mm512_gf2p8affine_epi64_epi8(_mm512_set1_epi8(static_cast<char>((tb24 >> 16) & 0xFFu)), m2, 0xFF)
        : _mm512_gf2p8affine_epi64_epi8(_mm512_set1_epi8(static_cast<char>((tb24 >> 16) & 0xFFu)), m2, 0x00);
    __m512i tp = _mm512_ternarylogic_epi32(t0, t1, t2, 0x96);
    return _mm512_test_epi8_mask(tp, vDiag);
}

// Horizontal minimum of 32 unsigned uint16 lanes in one ZMM.
LATTICE_V4_FORCEINLINE uint16_t hmin_epu16(__m512i v) {
    __m256i lo = _mm512_castsi512_si256(v);
    __m256i hi = _mm512_extracti64x4_epi64(v, 1);
    __m256i m16 = _mm256_min_epu16(lo, hi);
    __m128i m8 = _mm_min_epu16(_mm256_castsi256_si128(m16), _mm256_extracti128_si256(m16, 1));
    return static_cast<uint16_t>(_mm_cvtsi128_si32(_mm_minpos_epu16(m8)) & 0xFFFFu);
}

// Horizontal minimum of 64 unsigned uint8 lanes in one ZMM.
LATTICE_V4_FORCEINLINE uint8_t hmin_epu8(__m512i v) {
    __m256i m32 = _mm256_min_epu8(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
    __m128i m16 = _mm_min_epu8(_mm256_castsi256_si128(m32), _mm256_extracti128_si256(m32, 1));
    m16 = _mm_min_epu8(m16, _mm_srli_si128(m16, 8));
    m16 = _mm_min_epu8(m16, _mm_srli_si128(m16, 4));
    m16 = _mm_min_epu8(m16, _mm_srli_si128(m16, 2));
    m16 = _mm_min_epu8(m16, _mm_srli_si128(m16, 1));
    return static_cast<uint8_t>(_mm_cvtsi128_si32(m16) & 0xFFu);
}

// Ultra-fast 1-ZMM packed + 10-op XMM 4-state DP for a single candidate (h, p, wi).
template <int SHIFT>
LATTICE_V4_FORCEINLINE int32_t l24_eval_cw_xmm(
    const L24HalfMetrics& hm, int h, int p, int wi, uint32_t& out_tz)
{
    const uint32_t m24 = H6_MOG_MASK24[p][wi];
    const __mmask32 mk = static_cast<__mmask32>(m24);
    __m512i bd0_v = sum4_in_qword(_mm512_mask_blend_epi16(mk, hm.dA, hm.dB));
    __m512i bd1_v = sum4_in_qword(_mm512_mask_blend_epi16(mk, hm.dB, hm.dA));
    __m512i md0_v = _mm512_slli_epi16(min4_in_qword(_mm512_mask_blend_epi16(mk, hm.aB, hm.aA)), SHIFT + 3);
    __m512i md1_v = _mm512_slli_epi16(min4_in_qword(_mm512_mask_blend_epi16(mk, hm.aA, hm.aB)), SHIFT + 3);

    // Pack all 6 columns' {bd0, bd1, md0, md1} into ONE ZMM (3x 1-cycle masked blends)!
    __m512i pk = _mm512_mask_blend_epi16(0x22222222u, bd0_v, bd1_v);
    pk = _mm512_mask_blend_epi16(0x44444444u, pk, md0_v);
    pk = _mm512_mask_blend_epi16(0x88888888u, pk, md1_v);
    alignas(64) uint16_t q4[32];
    _mm512_store_si512(q4, pk);

    const uint32_t zp0_24 = hm.zpA_m ^ (hm.negA_m & m24);
    const uint32_t zp1_24 = zp0_24 ^ hm.negA_m;

    constexpr uint32_t INF_DP = 0x40000000u;
    __m128i dp = _mm_setr_epi32(0, static_cast<int>(INF_DP), static_cast<int>(INF_DP), static_cast<int>(INF_DP));
    for (int c = 0; c < 6; ++c) {
        const uint32_t bd0 = q4[4 * c + 0], bd1 = q4[4 * c + 1];
        const uint32_t md0 = q4[4 * c + 2], md1 = q4[4 * c + 3];
        const uint32_t zp0 = (0x6996u >> ((zp0_24 >> (4 * c)) & 15u)) & 1u;
        const uint32_t zp1 = (0x6996u >> ((zp1_24 >> (4 * c)) & 15u)) & 1u;
        const uint32_t c00 = zp0 ? (bd0 + md0) : bd0;
        const uint32_t c01 = zp0 ? bd0 : (bd0 + md0);
        const uint32_t c10 = zp1 ? (bd1 + md1) : bd1;
        const uint32_t c11 = zp1 ? bd1 : (bd1 + md1);
        const uint32_t b_tb = 1u << c, b_zf = 1u << (6 + c);
        const int e00 = static_cast<int>((c00 << 12) | (zp0 ? b_zf : 0u));
        const int e01 = static_cast<int>((c01 << 12) | (zp0 ? 0u : b_zf));
        const int e10 = static_cast<int>((c10 << 12) | b_tb | (zp1 ? b_zf : 0u));
        const int e11 = static_cast<int>((c11 << 12) | b_tb | (zp1 ? 0u : b_zf));

        __m128i v0 = _mm_add_epi32(dp,                          _mm_set1_epi32(e00));
        __m128i v1 = _mm_add_epi32(_mm_shuffle_epi32(dp, 0xB1), _mm_set1_epi32(e01));
        __m128i v2 = _mm_add_epi32(_mm_shuffle_epi32(dp, 0x4E), _mm_set1_epi32(e10));
        __m128i v3 = _mm_add_epi32(_mm_shuffle_epi32(dp, 0x1B), _mm_set1_epi32(e11));
        dp = _mm_min_epu32(_mm_min_epu32(v0, v1), _mm_min_epu32(v2, v3));
    }
    const int T = (p << 1) | h;
    uint32_t win = 0u;
    if (T == 0)      win = static_cast<uint32_t>(_mm_cvtsi128_si32(dp));
    else if (T == 1) win = static_cast<uint32_t>(_mm_extract_epi32(dp, 1));
    else if (T == 2) win = static_cast<uint32_t>(_mm_extract_epi32(dp, 2));
    else             win = static_cast<uint32_t>(_mm_extract_epi32(dp, 3));
    out_tz = win & 0xFFFu;
    return static_cast<int32_t>(win >> 12);
}

// Zero-spill BMI2 PEXT + ZMM argmin zero-DP fast-exit check (exact cost == exact LB when returning true!).
LATTICE_V4_FORCEINLINE bool l24_try_fast_exit_pext(
    const L24HalfMetrics& hm, int h, int p, int wi, uint32_t& out_tz)
{
    const uint32_t sel24 = H6_COL_SEL24[wi];
    uint32_t tb6 = _pext_u32(hm.tb24[p], sel24);
    if ((popcnt32(tb6) & 1) != p) {
        __m512i mtp = _mm512_mask_blend_epi16(static_cast<__mmask32>(sel24), _mm512_set1_epi16(-1), hm.col_tpen[p]);
        uint16_t mn = hmin_epu16(mtp);
        uint32_t eq = static_cast<uint32_t>(_mm512_cmpeq_epi16_mask(mtp, _mm512_set1_epi16(static_cast<int16_t>(mn))));
        tb6 ^= (1u << (ctz32(eq) >> 2));
    }
    const uint32_t win_m24 = H6_MOG_MASK24[p][wi] ^ expand_6_to_24(tb6);
    const uint32_t zp_bits = (hm.zpA_m ^ (hm.negA_m & win_m24)) & 0xFFFFFFu;
    if ((popcnt32(zp_bits) & 1) == h) {
        out_tz = tb6;
        return true;
    }
    return false;
}

// Reconstruct all 24 signed int16 residuals in ONE ZMM from (hm, wp, wwi, win_tz).
template <int SHIFT>
LATTICE_V4_FORCEINLINE __m512i l24_reconstruct_res_vec(
    const L24HalfMetrics& hm, int wp, int wwi, uint32_t win_tz)
{
    constexpr int HALF_S = 1 << (SHIFT + 1);
    constexpr int STEP = 1 << (SHIFT + 2);
    const __m512i vHalf = _mm512_set1_epi16(int16_t(HALF_S));
    const __m512i vStep = _mm512_set1_epi16(int16_t(STEP));

    const uint32_t win_m24 = H6_MOG_MASK24[wp][wwi] ^ expand_6_to_24(win_tz & 63u);
    const __mmask32 m = static_cast<__mmask32>(win_m24);
    const __mmask32 negA = static_cast<__mmask32>(hm.negA_m);
    __m512i res = _mm512_mask_add_epi16(hm.remA, static_cast<__mmask32>(m & negA), hm.remA, vHalf);
    res = _mm512_mask_sub_epi16(res, static_cast<__mmask32>(m & ~negA), res, vHalf);

    uint32_t zf6 = (win_tz >> 6) & 63u;
    if (zf6) {
        __m512i ar = _mm512_abs_epi16(res);
        __m512i t1 = _mm512_max_epi16(ar, _mm512_ror_epi32(ar, 16));
        __m512i mx = _mm512_max_epi16(t1, _mm512_shuffle_epi32(t1, _MM_PERM_CDAB));
        uint32_t eq_m = static_cast<uint32_t>(_mm512_cmpeq_epi16_mask(ar, mx));
        uint32_t flip_m = 0u;
        while (zf6) {
            int c = ctz32(zf6);
            zf6 &= zf6 - 1u;
            uint32_t nib = (eq_m >> (4 * c)) & 15u;
            flip_m |= (nib & (0u - nib)) << (4 * c);
        }
        const __mmask32 fm = static_cast<__mmask32>(flip_m);
        const __mmask32 rneg = _mm512_movepi16_mask(res);
        res = _mm512_mask_add_epi16(res, static_cast<__mmask32>(fm & rneg), res, vStep);
        res = _mm512_mask_sub_epi16(res, static_cast<__mmask32>(fm & ~rneg), res, vStep);
    }
    return res;
}

// --- SOLVER 0: L24_Horiz_U16_GFNI (Exact 16-bit vpermw + GFNI 64-word parity + A* Best-First + XMM DP) ---
template <int SHIFT>
LATTICE_V4_FORCEINLINE __m512i q_leech24_horiz_u16_from_hm(const L24HalfMetrics hm[2]) {
    const __m512i p01A = _mm512_load_si512(L24_PAIR01_A_IDX16);
    const __m512i p01B = _mm512_load_si512(L24_PAIR01_B_IDX16);
    const __m256i p2A_rel = _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(L24_PAIR2_A_IDX16)), _mm256_set1_epi16(16));
    const __m256i p2B_rel = _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(L24_PAIR2_B_IDX16)), _mm256_set1_epi16(16));
    const __m512i idx_p0_lo = _mm512_load_si512(L24_P0_IDX16[0]), idx_p0_hi = _mm512_load_si512(L24_P0_IDX16[1]);
    const __m512i idx_p1_lo = _mm512_load_si512(L24_P1_IDX16[0]), idx_p1_hi = _mm512_load_si512(L24_P1_IDX16[1]);
    const __m512i idx_p2_lo = _mm512_load_si512(L24_P2_IDX16[0]), idx_p2_hi = _mm512_load_si512(L24_P2_IDX16[1]);
    const __m512i gm0 = _mm512_load_si512(L24_GFNI_M0);
    const __m512i gm1 = _mm512_load_si512(L24_GFNI_M1);
    const __m512i gm2 = _mm512_load_si512(L24_GFNI_M2);
    const __m512i vDiag = _mm512_set1_epi64(static_cast<long long>(0x8040201008040201ULL));

    __m512i lb[8];
    uint16_t kmin[8];
    for (int sec = 0; sec < 4; ++sec) {
        const int h = sec >> 1, p = sec & 1;
        const __m512i cu = hm[h].col_cu[p];
        const __m512i tp = hm[h].col_tpen[p];
        const __m512i Pu01   = _mm512_add_epi16(_mm512_permutexvar_epi16(p01A, cu), _mm512_permutexvar_epi16(p01B, cu));
        const __m512i Ppen01 = _mm512_min_epu16(_mm512_permutexvar_epi16(p01A, tp), _mm512_permutexvar_epi16(p01B, tp));
        const __m256i cu_hi = _mm512_extracti64x4_epi64(cu, 1);
        const __m256i tp_hi = _mm512_extracti64x4_epi64(tp, 1);
        const __m512i Pu2   = _mm512_castsi256_si512(_mm256_add_epi16(_mm256_permutexvar_epi16(p2A_rel, cu_hi), _mm256_permutexvar_epi16(p2B_rel, cu_hi)));
        const __m512i Ppen2 = _mm512_castsi256_si512(_mm256_min_epu16(_mm256_permutexvar_epi16(p2A_rel, tp_hi), _mm256_permutexvar_epi16(p2B_rel, tp_hi)));
        const __mmask64 need64 = l24_gfni_need64(hm[h].tb24[p], p, gm0, gm1, gm2, vDiag);
        {
            __m512i u = _mm512_add_epi16(_mm512_add_epi16(_mm512_permutexvar_epi16(idx_p0_lo, Pu01), _mm512_permutexvar_epi16(idx_p1_lo, Pu01)), _mm512_permutexvar_epi16(idx_p2_lo, Pu2));
            __m512i pen = _mm512_min_epu16(_mm512_min_epu16(_mm512_permutexvar_epi16(idx_p0_lo, Ppen01), _mm512_permutexvar_epi16(idx_p1_lo, Ppen01)), _mm512_permutexvar_epi16(idx_p2_lo, Ppen2));
            lb[2 * sec + 0] = _mm512_mask_add_epi16(u, static_cast<__mmask32>(need64), u, pen);
            kmin[2 * sec + 0] = hmin_epu16(lb[2 * sec + 0]);
        }
        {
            __m512i u = _mm512_add_epi16(_mm512_add_epi16(_mm512_permutexvar_epi16(idx_p0_hi, Pu01), _mm512_permutexvar_epi16(idx_p1_hi, Pu01)), _mm512_permutexvar_epi16(idx_p2_hi, Pu2));
            __m512i pen = _mm512_min_epu16(_mm512_min_epu16(_mm512_permutexvar_epi16(idx_p0_hi, Ppen01), _mm512_permutexvar_epi16(idx_p1_hi, Ppen01)), _mm512_permutexvar_epi16(idx_p2_hi, Ppen2));
            lb[2 * sec + 1] = _mm512_mask_add_epi16(u, static_cast<__mmask32>(need64 >> 32), u, pen);
            kmin[2 * sec + 1] = hmin_epu16(lb[2 * sec + 1]);
        }
    }

    int32_t best_valid = 1 << 28;
    int win_id = 0;
    uint32_t win_tz = 0u;
    const __m512i vInf16 = _mm512_set1_epi16(-1);
    while (true) {
        int bk = 0;
        uint16_t bv = kmin[0];
        for (int k = 1; k < 8; ++k) if (kmin[k] < bv) { bv = kmin[k]; bk = k; }
        if (static_cast<int32_t>(bv) >= best_valid) break;
        uint32_t eq = static_cast<uint32_t>(_mm512_cmpeq_epi16_mask(lb[bk], _mm512_set1_epi16(static_cast<int16_t>(bv))));
        int bit = ctz32(eq);
        lb[bk] = _mm512_mask_blend_epi16(static_cast<__mmask32>(1u << bit), lb[bk], vInf16);
        if ((eq & (eq - 1u)) == 0u) kmin[bk] = hmin_epu16(lb[bk]);

        int cid = (bk << 5) | bit;
        int ch = cid >> 7, cp = (cid >> 6) & 1, cwi = cid & 63;
        uint32_t ctz = 0u;
        if (l24_try_fast_exit_pext(hm[ch], ch, cp, cwi, ctz)) {
            win_id = cid; win_tz = ctz; best_valid = static_cast<int32_t>(bv);
            break;
        }
        int32_t d_ex = l24_eval_cw_xmm<SHIFT>(hm[ch], ch, cp, cwi, ctz);
        if (d_ex < best_valid) { best_valid = d_ex; win_id = cid; win_tz = ctz; }
    }
    int wh = win_id >> 7, wp = (win_id >> 6) & 1, wwi = win_id & 63;
    return l24_reconstruct_res_vec<SHIFT>(hm[wh], wp, wwi, win_tz);
}

template <int SHIFT>
LATTICE_V4_FORCEINLINE __m512i q_leech24_horiz_u16_one(__m512i Y_v) {
    L24HalfMetrics hm[2];
    l24_build_half_metrics<SHIFT>(Y_v, 0, hm[0]);
    l24_build_half_metrics<SHIFT>(Y_v, 1, hm[1]);
    return q_leech24_horiz_u16_from_hm<SHIFT>(hm);
}

// --- SOLVER 1: L24_Horiz_U8_VBMI_GFNI (Exact Min-Subtracted QSH=1 64-wide VBMI + GFNI + A* Best-First + XMM DP!) ---
// Every Leech24 MOG column cost & penalty is proven EVEN -> >> 1 is 100% BIT-EXACT (0 floor slack at ALL K)!
template <int SHIFT>
LATTICE_V4_FORCEINLINE __m512i q_leech24_horiz_u8_one(__m512i Y_v) {
    L24HalfMetrics hm[2];
    l24_build_half_metrics<SHIFT>(Y_v, 0, hm[0]);
    l24_build_half_metrics<SHIFT>(Y_v, 1, hm[1]);

    const __m512i pa8 = _mm512_load_si512(L24_PAIR_A_IDX8);
    const __m512i pb8 = _mm512_load_si512(L24_PAIR_B_IDX8);
    const __m512i ip0 = _mm512_load_si512(L24_P0_IDX8);
    const __m512i ip1 = _mm512_load_si512(L24_P1_IDX8);
    const __m512i ip2 = _mm512_load_si512(L24_P2_IDX8);
    const __m512i gm0 = _mm512_load_si512(L24_GFNI_M0);
    const __m512i gm1 = _mm512_load_si512(L24_GFNI_M1);
    const __m512i gm2 = _mm512_load_si512(L24_GFNI_M2);
    const __m512i vDiag = _mm512_set1_epi64(static_cast<long long>(0x8040201008040201ULL));

    uint32_t M_sec[4];
    __m512i lb[4];
    for (int sec = 0; sec < 4; ++sec) {
        const int h = sec >> 1, p = sec & 1;
        const __m512i cu = hm[h].col_cu[p];
        const __m512i tp = hm[h].col_tpen[p];
        const __m512i min_c = min4_in_qword(cu);
        // Sum 6 uint16 column mins at lanes 0, 4, 8, 12, 16, 20
        __m512i z = _mm512_maskz_mov_epi16(0x00111111u, min_c);
        __m256i s16 = _mm256_add_epi16(_mm512_castsi512_si256(z), _mm512_extracti64x4_epi64(z, 1));
        __m128i s8 = _mm_add_epi16(_mm256_castsi256_si128(s16), _mm256_extracti128_si256(s16, 1));
        s8 = _mm_add_epi16(s8, _mm_srli_si128(s8, 8));
        M_sec[sec] = static_cast<uint32_t>(_mm_cvtsi128_si32(s8) & 0xFFFFu);

        __m512i cu8 = _mm512_castsi256_si512(_mm512_cvtusepi16_epi8(_mm512_srli_epi16(_mm512_sub_epi16(cu, min_c), 1)));
        __m512i tp8 = _mm512_castsi256_si512(_mm512_cvtusepi16_epi8(_mm512_srli_epi16(tp, 1)));
        __m512i Pu   = _mm512_adds_epu8(_mm512_permutexvar_epi8(pa8, cu8), _mm512_permutexvar_epi8(pb8, cu8));
        __m512i Ppen = _mm512_min_epu8(_mm512_permutexvar_epi8(pa8, tp8), _mm512_permutexvar_epi8(pb8, tp8));
        __mmask64 need64 = l24_gfni_need64(hm[h].tb24[p], p, gm0, gm1, gm2, vDiag);
        __m512i u   = _mm512_adds_epu8(_mm512_adds_epu8(_mm512_permutexvar_epi8(ip0, Pu), _mm512_permutexvar_epi8(ip1, Pu)), _mm512_permutexvar_epi8(ip2, Pu));
        __m512i pen = _mm512_min_epu8(_mm512_min_epu8(_mm512_permutexvar_epi8(ip0, Ppen), _mm512_permutexvar_epi8(ip1, Ppen)), _mm512_permutexvar_epi8(ip2, Ppen));
        lb[sec] = _mm512_mask_adds_epu8(u, need64, u, pen);
    }

    const uint32_t M_min = std::min(std::min(M_sec[0], M_sec[1]), std::min(M_sec[2], M_sec[3]));
    const __m512i v255 = _mm512_set1_epi8(static_cast<char>(0xFF));
    uint8_t smin[4];
    for (int sec = 0; sec < 4; ++sec) {
        uint32_t b = (M_sec[sec] - M_min) >> 1;
        if (b >= 255u) {
            lb[sec] = v255;
            smin[sec] = 255u;
        } else {
            if (b > 0u) lb[sec] = _mm512_adds_epu8(lb[sec], _mm512_set1_epi8(static_cast<char>(b)));
            smin[sec] = hmin_epu8(lb[sec]);
        }
    }

    int32_t best_valid = 1 << 28;
    int win_id = 0;
    uint32_t win_tz = 0u;
    while (true) {
        int bs = (smin[1] < smin[0]) ? 1 : 0;
        int bs2 = (smin[3] < smin[2]) ? 3 : 2;
        if (smin[bs2] < smin[bs]) bs = bs2;
        uint8_t best_e = smin[bs];
        if (best_e == 255u) {
            if (best_valid > static_cast<int32_t>(M_min + 510u)) {
                return q_leech24_horiz_u16_from_hm<SHIFT>(hm);
            }
            break;
        }
        int32_t cur_lb = static_cast<int32_t>(M_min + (uint32_t(best_e) << 1));
        if (cur_lb >= best_valid) break;
        uint64_t eq = static_cast<uint64_t>(_mm512_cmpeq_epi8_mask(lb[bs], _mm512_set1_epi8(static_cast<char>(best_e))));
        int wi = ctz64(eq);
        lb[bs] = _mm512_mask_blend_epi8(static_cast<__mmask64>(1ULL << wi), lb[bs], v255);
        if ((eq & (eq - 1ULL)) == 0ULL) smin[bs] = hmin_epu8(lb[bs]);

        int ch = bs >> 1, cp = bs & 1;
        uint32_t ctz = 0u;
        if (l24_try_fast_exit_pext(hm[ch], ch, cp, wi, ctz)) {
            win_id = (bs << 6) | wi; win_tz = ctz; best_valid = cur_lb;
            break;
        }
        int32_t d_ex = l24_eval_cw_xmm<SHIFT>(hm[ch], ch, cp, wi, ctz);
        if (d_ex < best_valid) { best_valid = d_ex; win_id = (bs << 6) | wi; win_tz = ctz; }
    }
    int wh = win_id >> 7, wp = (win_id >> 6) & 1, wwi = win_id & 63;
    return l24_reconstruct_res_vec<SHIFT>(hm[wh], wp, wwi, win_tz);
}

// --- SOLVER 2: L24_Vert32_SoA_D6 (32-Vec Vertical SoA + MOG complement diff + GF(4) Latin-square D6) ---
template <int SHIFT>
LATTICE_V4_NOINLINE void q_leech24_vert32_d6(const __m512i Y[24], __m512i res_out[24]) {
    constexpr int F = 1 << SHIFT;
    constexpr int HALF_S = 1 << (SHIFT + 1);
    const __m512i vF = _mm512_set1_epi16(int16_t(F));
    const __m512i vHalf = _mm512_set1_epi16(int16_t(HALF_S));

    alignas(64) int16_t Y_h[32][32];
    transpose_24x32_to_32x32(Y, Y_h);

    __m512i best_lb_v = _mm512_set1_epi16(32767);
    __m512i best_id_v = _mm512_setzero_si512();
    alignas(64) uint16_t sec_min_s[4][32];

    for (int h = 0; h < 2; ++h) {
        __m512i col_u[2][6][4], col_tp[2][6][4];
        uint32_t col_tb[2][6][4];
        for (int c = 0; c < 6; ++c) {
            __m512i dA[4], e[4];
            for (int r = 0; r < 4; ++r) {
                __m512i w = h ? _mm512_sub_epi16(Y[4 * c + r], vF) : Y[4 * c + r];
                __m512i z = _mm512_srai_epi16(_mm512_add_epi16(w, vHalf), SHIFT + 2);
                __m512i a = _mm512_abs_epi16(_mm512_sub_epi16(w, _mm512_slli_epi16(z, SHIFT + 2)));
                dA[r] = _mm512_mullo_epi16(a, a);
                e[r]  = _mm512_slli_epi16(_mm512_sub_epi16(vF, a), SHIFT + 2);
            }
            __m512i S0 = _mm512_add_epi16(_mm512_add_epi16(dA[0], dA[1]), _mm512_add_epi16(dA[2], dA[3]));
            __m512i e01 = _mm512_add_epi16(e[0], e[1]), e23 = _mm512_add_epi16(e[2], e[3]);
            __m512i Esum = _mm512_add_epi16(e01, e23);
            __m512i e13 = _mm512_add_epi16(e[1], e[3]), e12 = _mm512_add_epi16(e[1], e[2]);
            auto store_col = [&](int p, int s, __m512i off0) {
                __m512i b0 = _mm512_add_epi16(S0, off0);
                __m512i b1 = _mm512_add_epi16(S0, _mm512_sub_epi16(Esum, off0));
                __mmask32 lt = _mm512_cmplt_epu16_mask(b1, b0);
                col_tb[p][c][s] = static_cast<uint32_t>(lt);
                __m512i mn = _mm512_min_epu16(b0, b1);
                col_u[p][c][s] = mn;
                col_tp[p][c][s] = _mm512_sub_epi16(_mm512_max_epu16(b0, b1), mn);
            };
            store_col(0, 0, _mm512_setzero_si512());
            store_col(0, 1, e23);
            store_col(0, 2, e13);
            store_col(0, 3, e12);
            store_col(1, 0, _mm512_sub_epi16(Esum, e[0]));
            store_col(1, 1, e[1]);
            store_col(1, 2, e[2]);
            store_col(1, 3, e[3]);
        }

        for (int p = 0; p < 2; ++p) {
            const int sec = (h << 1) | p;
            const uint32_t p_m = p ? 0xFFFFFFFFu : 0u;
            __m512i sm_v = _mm512_set1_epi16(32767);
            constexpr int perm_gf4[4] = {0, 2, 3, 1};
            for (int blk = 0; blk < 4; ++blk) {
                __m512i Au[4], Ap[4], Bu[4], Bp[4], Cu[4], Cp[4];
                uint32_t Atb[4], Btb[4], Ctb[4];
                for (int i = 0; i < 4; ++i) {
                    int pid0 = L24_H6_BLK_P0[blk * 4 + i];
                    int pid1 = L24_H6_BLK_P1[blk * 4 + i];
                    int s0a = pid0 >> 2, s0b = pid0 & 3;
                    int s1a = pid1 >> 2, s1b = pid1 & 3;
                    Au[i] = _mm512_add_epi16(col_u[p][0][s0a], col_u[p][1][s0b]);
                    Ap[i] = _mm512_min_epu16(col_tp[p][0][s0a], col_tp[p][1][s0b]);
                    Atb[i] = col_tb[p][0][s0a] ^ col_tb[p][1][s0b] ^ p_m;
                    Bu[i] = _mm512_add_epi16(col_u[p][2][s1a], col_u[p][3][s1b]);
                    Bp[i] = _mm512_min_epu16(col_tp[p][2][s1a], col_tp[p][3][s1b]);
                    Btb[i] = col_tb[p][2][s1a] ^ col_tb[p][3][s1b];
                    Cu[i] = _mm512_add_epi16(col_u[p][4][s0a], col_u[p][5][s0b]);
                    Cp[i] = _mm512_min_epu16(col_tp[p][4][s0a], col_tp[p][5][s0b]);
                    Ctb[i] = col_tb[p][4][s0a] ^ col_tb[p][5][s0b];
                }
                for (int ia = 0; ia < 4; ++ia) {
                    for (int ib = 0; ib < 4; ++ib) {
                        int ic = ia ^ blk ^ perm_gf4[ib];
                        int wi = blk * 16 + ia * 4 + ib;
                        __m512i u = _mm512_add_epi16(_mm512_add_epi16(Au[ia], Bu[ib]), Cu[ic]);
                        __mmask32 need = static_cast<__mmask32>(Atb[ia] ^ Btb[ib] ^ Ctb[ic]);
                        __m512i pen = _mm512_min_epu16(_mm512_min_epu16(Ap[ia], Bp[ib]), Cp[ic]);
                        u = _mm512_mask_add_epi16(u, need, u, pen);
                        sm_v = _mm512_min_epu16(sm_v, u);
                        __mmask32 lt = _mm512_cmplt_epu16_mask(u, best_lb_v);
                        best_lb_v = _mm512_mask_blend_epi16(lt, best_lb_v, u);
                        best_id_v = _mm512_mask_blend_epi16(lt, best_id_v, _mm512_set1_epi16(int16_t((sec << 6) | wi)));
                    }
                }
            }
            _mm512_store_si512(sec_min_s[sec], sm_v);
        }
    }

    alignas(64) uint16_t best_lb_a[32], best_id_a[32];
    alignas(64) int16_t res_h[32][32];
    _mm512_store_si512(best_lb_a, best_lb_v);
    _mm512_store_si512(best_id_a, best_id_v);

    const __m512i gm0 = _mm512_load_si512(L24_GFNI_M0);
    const __m512i gm1 = _mm512_load_si512(L24_GFNI_M1);
    const __m512i gm2 = _mm512_load_si512(L24_GFNI_M2);
    const __m512i vDiag = _mm512_set1_epi64(static_cast<long long>(0x8040201008040201ULL));
    for (int v = 0; v < 32; ++v) {
        __m512i Y_v = _mm512_load_si512(Y_h[v]);
        int win_id = best_id_a[v];
        int wh = win_id >> 7, wp = (win_id >> 6) & 1, wwi = win_id & 63;
        L24HalfMetrics hm_w;
        l24_build_half_metrics<SHIFT>(Y_v, wh, hm_w);
        uint32_t win_tz = 0u;
        if (l24_try_fast_exit_pext(hm_w, wh, wp, wwi, win_tz)) {
            _mm512_store_si512(res_h[v], l24_reconstruct_res_vec<SHIFT>(hm_w, wp, wwi, win_tz));
            continue;
        }
        int32_t best_valid = l24_eval_cw_xmm<SHIFT>(hm_w, wh, wp, wwi, win_tz);
        if (best_valid > static_cast<int32_t>(best_lb_a[v])) {
            bool need_other_h = (sec_min_s[((wh ^ 1) << 1) | 0][v] < best_valid)
                             || (sec_min_s[((wh ^ 1) << 1) | 1][v] < best_valid);
            L24HalfMetrics hm_both[2];
            hm_both[wh] = hm_w;
            if (need_other_h) l24_build_half_metrics<SHIFT>(Y_v, wh ^ 1, hm_both[wh ^ 1]);
            for (int sec = 0; sec < 4; ++sec) {
                if (sec_min_s[sec][v] >= best_valid) continue;
                int ch = sec >> 1, cp = sec & 1;
                const __m512i p01A = _mm512_load_si512(L24_PAIR01_A_IDX16), p01B = _mm512_load_si512(L24_PAIR01_B_IDX16);
                const __m256i p2Ar = _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(L24_PAIR2_A_IDX16)), _mm256_set1_epi16(16));
                const __m256i p2Br = _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(L24_PAIR2_B_IDX16)), _mm256_set1_epi16(16));
                const __m512i cu = hm_both[ch].col_cu[cp], tp = hm_both[ch].col_tpen[cp];
                const __m512i Pu01 = _mm512_add_epi16(_mm512_permutexvar_epi16(p01A, cu), _mm512_permutexvar_epi16(p01B, cu));
                const __m512i Pp01 = _mm512_min_epu16(_mm512_permutexvar_epi16(p01A, tp), _mm512_permutexvar_epi16(p01B, tp));
                const __m256i cuh = _mm512_extracti64x4_epi64(cu, 1), tph = _mm512_extracti64x4_epi64(tp, 1);
                const __m512i Pu2 = _mm512_castsi256_si512(_mm256_add_epi16(_mm256_permutexvar_epi16(p2Ar, cuh), _mm256_permutexvar_epi16(p2Br, cuh)));
                const __m512i Pp2 = _mm512_castsi256_si512(_mm256_min_epu16(_mm256_permutexvar_epi16(p2Ar, tph), _mm256_permutexvar_epi16(p2Br, tph)));
                const __mmask64 need64 = l24_gfni_need64(hm_both[ch].tb24[cp], cp, gm0, gm1, gm2, vDiag);
                for (int hl = 0; hl < 2; ++hl) {
                    __m512i u = _mm512_add_epi16(_mm512_add_epi16(_mm512_permutexvar_epi16(_mm512_load_si512(L24_P0_IDX16[hl]), Pu01), _mm512_permutexvar_epi16(_mm512_load_si512(L24_P1_IDX16[hl]), Pu01)), _mm512_permutexvar_epi16(_mm512_load_si512(L24_P2_IDX16[hl]), Pu2));
                    __m512i pen = _mm512_min_epu16(_mm512_min_epu16(_mm512_permutexvar_epi16(_mm512_load_si512(L24_P0_IDX16[hl]), Pp01), _mm512_permutexvar_epi16(_mm512_load_si512(L24_P1_IDX16[hl]), Pp01)), _mm512_permutexvar_epi16(_mm512_load_si512(L24_P2_IDX16[hl]), Pp2));
                    __m512i lb_v = _mm512_mask_add_epi16(u, static_cast<__mmask32>(hl ? (need64 >> 32) : need64), u, pen);
                    uint32_t msk = static_cast<uint32_t>(_mm512_cmplt_epu16_mask(lb_v, _mm512_set1_epi16(int16_t(best_valid))));
                    while (msk) {
                        int bit = ctz32(msk); msk &= msk - 1u;
                        int cid = (sec << 6) | (hl << 5) | bit;
                        if (cid == win_id) continue;
                        uint32_t ctz = 0u;
                        int32_t d_ex = l24_eval_cw_xmm<SHIFT>(hm_both[ch], ch, cp, (hl << 5) | bit, ctz);
                        if (d_ex < best_valid) {
                            best_valid = d_ex; win_id = cid; win_tz = ctz;
                            msk &= static_cast<uint32_t>(_mm512_cmplt_epu16_mask(lb_v, _mm512_set1_epi16(int16_t(best_valid))));
                        }
                    }
                }
            }
            wh = win_id >> 7; wp = (win_id >> 6) & 1; wwi = win_id & 63;
            _mm512_store_si512(res_h[v], l24_reconstruct_res_vec<SHIFT>(hm_both[wh], wp, wwi, win_tz));
        } else {
            _mm512_store_si512(res_h[v], l24_reconstruct_res_vec<SHIFT>(hm_w, wp, wwi, win_tz));
        }
    }
    transpose_32x32_to_24x32(res_h, res_out);
}

template <int K, bool HALF, int SOLVER_ID>
LATTICE_V4_NOINLINE void decode_leech24_res_v4(const uint8_t* packed, __m512i res_out[24]) {
    __m512i r[24], Y[24];
    const uint8_t* ptr = packed;
    auto uo = [&]<int J>() {
        constexpr int W = HALF ? (K + (H_L24_S[J][J] == 2 ? 1 : 0)) : K;
        r[J] = unpack_32lanes_ct<W>(ptr);
        ptr += 4 * W;
    };
    uo.template operator()<0>();  uo.template operator()<1>();  uo.template operator()<2>();  uo.template operator()<3>();
    uo.template operator()<4>();  uo.template operator()<5>();  uo.template operator()<6>();  uo.template operator()<7>();
    uo.template operator()<8>();  uo.template operator()<9>();  uo.template operator()<10>(); uo.template operator()<11>();
    uo.template operator()<12>(); uo.template operator()<13>(); uo.template operator()<14>(); uo.template operator()<15>();
    uo.template operator()<16>(); uo.template operator()<17>(); uo.template operator()<18>(); uo.template operator()<19>();
    uo.template operator()<20>(); uo.template operator()<21>(); uo.template operator()<22>(); uo.template operator()<23>();
    if constexpr (!HALF) mul_G_L24_avx512(r, Y);
    else                 mul_H_L24_avx512(r, Y);

    if constexpr (SOLVER_ID == 2) {
        q_leech24_vert32_d6<K>(Y, res_out);
    } else {
        alignas(64) int16_t Y_h[32][32];
        alignas(64) int16_t res_h[32][32];
        transpose_24x32_to_32x32(Y, Y_h);
        for (int v = 0; v < 32; ++v) {
            __m512i yv = _mm512_load_si512(Y_h[v]);
            __m512i rv = (SOLVER_ID == 0) ? q_leech24_horiz_u16_one<K>(yv) : q_leech24_horiz_u8_one<K>(yv);
            _mm512_store_si512(res_h[v], rv);
        }
        transpose_32x32_to_24x32(res_h, res_out);
    }
}


// ============================================================================
// 6. BATCHED MULTI-QUERY KERNELS (Z^D-3b/4b, FP16-Dense, FP32-Dense, LATTICES)
//    Output layout: out[(g * M + q) * 32 + lane] (contiguous 1-stream writes!)
// ============================================================================

template <int BITS, int M>
LATTICE_V4_FORCEINLINE void dot_zd_avx512_multi(const uint8_t* packed, int D, const float* q_t, float* out_grp) {
    const uint8_t* ptr = packed;
    const __m512i bias = _mm512_set1_epi16(int16_t(1 << (BITS - 1)));
    if constexpr (M == 1) {
        __m512 acc_lo = _mm512_setzero_ps(), acc_hi = _mm512_setzero_ps();
        for (int ib = 0; ib < D; ib += 16) {
            __m512 bl0 = _mm512_setzero_ps(), bh0 = _mm512_setzero_ps();
            __m512 bl1 = _mm512_setzero_ps(), bh1 = _mm512_setzero_ps();
            for (int k = 0; k < 16; k += 2) {
                __m512i u0 = _mm512_sub_epi16(unpack_32lanes_ct<BITS>(ptr), bias); ptr += 4 * BITS;
                __m512i u1 = _mm512_sub_epi16(unpack_32lanes_ct<BITS>(ptr), bias); ptr += 4 * BITS;
                __m512 q0 = _mm512_set1_ps(q_t[ib + k]), q1 = _mm512_set1_ps(q_t[ib + k + 1]);
                bl0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(u0))),       q0, bl0);
                bh0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(u0, 1))), q0, bh0);
                bl1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(u1))),       q1, bl1);
                bh1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(u1, 1))), q1, bh1);
            }
            acc_lo = _mm512_add_ps(acc_lo, _mm512_add_ps(bl0, bl1));
            acc_hi = _mm512_add_ps(acc_hi, _mm512_add_ps(bh0, bh1));
        }
        _mm512_storeu_ps(out_grp, acc_lo);
        _mm512_storeu_ps(out_grp + 16, acc_hi);
    } else if constexpr (M == 8) {
        alignas(64) float acc_buf[8][32];
        std::memset(acc_buf, 0, sizeof(acc_buf));
        for (int ib = 0; ib < D; ib += 32) {
            __m512 al0 = _mm512_setzero_ps(), ah0 = _mm512_setzero_ps();
            __m512 al1 = _mm512_setzero_ps(), ah1 = _mm512_setzero_ps();
            __m512 al2 = _mm512_setzero_ps(), ah2 = _mm512_setzero_ps();
            __m512 al3 = _mm512_setzero_ps(), ah3 = _mm512_setzero_ps();
            __m512 al4 = _mm512_setzero_ps(), ah4 = _mm512_setzero_ps();
            __m512 al5 = _mm512_setzero_ps(), ah5 = _mm512_setzero_ps();
            __m512 al6 = _mm512_setzero_ps(), ah6 = _mm512_setzero_ps();
            __m512 al7 = _mm512_setzero_ps(), ah7 = _mm512_setzero_ps();
            for (int k = 0; k < 32; ++k) {
                __m512i u = _mm512_sub_epi16(unpack_32lanes_ct<BITS>(ptr), bias);
                ptr += 4 * BITS;
                __m512 fl = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(u)));
                __m512 fh = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(u, 1)));
                const float* qp = q_t + size_t(ib + k) * 8;
                __m512 q0 = _mm512_set1_ps(qp[0]); al0 = _mm512_fmadd_ps(fl, q0, al0); ah0 = _mm512_fmadd_ps(fh, q0, ah0);
                __m512 q1 = _mm512_set1_ps(qp[1]); al1 = _mm512_fmadd_ps(fl, q1, al1); ah1 = _mm512_fmadd_ps(fh, q1, ah1);
                __m512 q2 = _mm512_set1_ps(qp[2]); al2 = _mm512_fmadd_ps(fl, q2, al2); ah2 = _mm512_fmadd_ps(fh, q2, ah2);
                __m512 q3 = _mm512_set1_ps(qp[3]); al3 = _mm512_fmadd_ps(fl, q3, al3); ah3 = _mm512_fmadd_ps(fh, q3, ah3);
                __m512 q4 = _mm512_set1_ps(qp[4]); al4 = _mm512_fmadd_ps(fl, q4, al4); ah4 = _mm512_fmadd_ps(fh, q4, ah4);
                __m512 q5 = _mm512_set1_ps(qp[5]); al5 = _mm512_fmadd_ps(fl, q5, al5); ah5 = _mm512_fmadd_ps(fh, q5, ah5);
                __m512 q6 = _mm512_set1_ps(qp[6]); al6 = _mm512_fmadd_ps(fl, q6, al6); ah6 = _mm512_fmadd_ps(fh, q6, ah6);
                __m512 q7 = _mm512_set1_ps(qp[7]); al7 = _mm512_fmadd_ps(fl, q7, al7); ah7 = _mm512_fmadd_ps(fh, q7, ah7);
            }
            _mm512_store_ps(acc_buf[0], _mm512_add_ps(_mm512_load_ps(acc_buf[0]), al0)); _mm512_store_ps(acc_buf[0] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[0] + 16), ah0));
            _mm512_store_ps(acc_buf[1], _mm512_add_ps(_mm512_load_ps(acc_buf[1]), al1)); _mm512_store_ps(acc_buf[1] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[1] + 16), ah1));
            _mm512_store_ps(acc_buf[2], _mm512_add_ps(_mm512_load_ps(acc_buf[2]), al2)); _mm512_store_ps(acc_buf[2] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[2] + 16), ah2));
            _mm512_store_ps(acc_buf[3], _mm512_add_ps(_mm512_load_ps(acc_buf[3]), al3)); _mm512_store_ps(acc_buf[3] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[3] + 16), ah3));
            _mm512_store_ps(acc_buf[4], _mm512_add_ps(_mm512_load_ps(acc_buf[4]), al4)); _mm512_store_ps(acc_buf[4] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[4] + 16), ah4));
            _mm512_store_ps(acc_buf[5], _mm512_add_ps(_mm512_load_ps(acc_buf[5]), al5)); _mm512_store_ps(acc_buf[5] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[5] + 16), ah5));
            _mm512_store_ps(acc_buf[6], _mm512_add_ps(_mm512_load_ps(acc_buf[6]), al6)); _mm512_store_ps(acc_buf[6] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[6] + 16), ah6));
            _mm512_store_ps(acc_buf[7], _mm512_add_ps(_mm512_load_ps(acc_buf[7]), al7)); _mm512_store_ps(acc_buf[7] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[7] + 16), ah7));
        }
        for (int q = 0; q < 8; ++q) {
            _mm512_storeu_ps(out_grp + q * 32,      _mm512_load_ps(acc_buf[q]));
            _mm512_storeu_ps(out_grp + q * 32 + 16, _mm512_load_ps(acc_buf[q] + 16));
        }
    } else {
        alignas(64) float acc_buf[M][32];
        std::memset(acc_buf, 0, sizeof(acc_buf));
        for (int i = 0; i < D; i += 16) {
            __m512i u[16];
            for (int k = 0; k < 16; ++k) {
                u[k] = _mm512_sub_epi16(unpack_32lanes_ct<BITS>(ptr), bias);
                ptr += 4 * BITS;
            }
            fuse_dot32_multi<16, M>(u, q_t + size_t(i) * M, acc_buf);
        }
        for (int q = 0; q < M; ++q) {
            _mm512_storeu_ps(out_grp + q * 32,      _mm512_load_ps(acc_buf[q]));
            _mm512_storeu_ps(out_grp + q * 32 + 16, _mm512_load_ps(acc_buf[q] + 16));
        }
    }
}

// FP16-Dense peak-bandwidth baseline: 32-vector tiled SoA layout [n_grps][D][32] of uint16_t
template <int M>
LATTICE_V4_FORCEINLINE void dot_fp16_avx512_multi(const uint8_t* raw, int D, const float* q_t, float* out_grp) {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
    if constexpr (M == 1) {
        __m512 acc_lo = _mm512_setzero_ps(), acc_hi = _mm512_setzero_ps();
        for (int ib = 0; ib < D; ib += 32) {
            __m512 bl0 = _mm512_setzero_ps(), bh0 = _mm512_setzero_ps();
            __m512 bl1 = _mm512_setzero_ps(), bh1 = _mm512_setzero_ps();
            for (int k = 0; k < 32; k += 2) {
                const uint16_t* r0 = p + size_t(ib + k) * 32;
                const uint16_t* r1 = r0 + 32;
                __m512 q0 = _mm512_set1_ps(q_t[ib + k]), q1 = _mm512_set1_ps(q_t[ib + k + 1]);
                bl0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(r0))),      q0, bl0);
                bh0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + 16))), q0, bh0);
                bl1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(r1))),      q1, bl1);
                bh1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + 16))), q1, bh1);
            }
            acc_lo = _mm512_add_ps(acc_lo, _mm512_add_ps(bl0, bl1));
            acc_hi = _mm512_add_ps(acc_hi, _mm512_add_ps(bh0, bh1));
        }
        _mm512_storeu_ps(out_grp,      acc_lo);
        _mm512_storeu_ps(out_grp + 16, acc_hi);
    } else if constexpr (M == 8) {
        alignas(64) float acc_buf[8][32];
        std::memset(acc_buf, 0, sizeof(acc_buf));
        for (int ib = 0; ib < D; ib += 32) {
            __m512 al0 = _mm512_setzero_ps(), ah0 = _mm512_setzero_ps();
            __m512 al1 = _mm512_setzero_ps(), ah1 = _mm512_setzero_ps();
            __m512 al2 = _mm512_setzero_ps(), ah2 = _mm512_setzero_ps();
            __m512 al3 = _mm512_setzero_ps(), ah3 = _mm512_setzero_ps();
            __m512 al4 = _mm512_setzero_ps(), ah4 = _mm512_setzero_ps();
            __m512 al5 = _mm512_setzero_ps(), ah5 = _mm512_setzero_ps();
            __m512 al6 = _mm512_setzero_ps(), ah6 = _mm512_setzero_ps();
            __m512 al7 = _mm512_setzero_ps(), ah7 = _mm512_setzero_ps();
            for (int k = 0; k < 32; ++k) {
                const uint16_t* r = p + size_t(ib + k) * 32;
                __m512 fl = _mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(r)));
                __m512 fh = _mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(r + 16)));
                const float* qp = q_t + size_t(ib + k) * 8;
                __m512 q0 = _mm512_set1_ps(qp[0]); al0 = _mm512_fmadd_ps(fl, q0, al0); ah0 = _mm512_fmadd_ps(fh, q0, ah0);
                __m512 q1 = _mm512_set1_ps(qp[1]); al1 = _mm512_fmadd_ps(fl, q1, al1); ah1 = _mm512_fmadd_ps(fh, q1, ah1);
                __m512 q2 = _mm512_set1_ps(qp[2]); al2 = _mm512_fmadd_ps(fl, q2, al2); ah2 = _mm512_fmadd_ps(fh, q2, ah2);
                __m512 q3 = _mm512_set1_ps(qp[3]); al3 = _mm512_fmadd_ps(fl, q3, al3); ah3 = _mm512_fmadd_ps(fh, q3, ah3);
                __m512 q4 = _mm512_set1_ps(qp[4]); al4 = _mm512_fmadd_ps(fl, q4, al4); ah4 = _mm512_fmadd_ps(fh, q4, ah4);
                __m512 q5 = _mm512_set1_ps(qp[5]); al5 = _mm512_fmadd_ps(fl, q5, al5); ah5 = _mm512_fmadd_ps(fh, q5, ah5);
                __m512 q6 = _mm512_set1_ps(qp[6]); al6 = _mm512_fmadd_ps(fl, q6, al6); ah6 = _mm512_fmadd_ps(fh, q6, ah6);
                __m512 q7 = _mm512_set1_ps(qp[7]); al7 = _mm512_fmadd_ps(fl, q7, al7); ah7 = _mm512_fmadd_ps(fh, q7, ah7);
            }
            _mm512_store_ps(acc_buf[0], _mm512_add_ps(_mm512_load_ps(acc_buf[0]), al0)); _mm512_store_ps(acc_buf[0] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[0] + 16), ah0));
            _mm512_store_ps(acc_buf[1], _mm512_add_ps(_mm512_load_ps(acc_buf[1]), al1)); _mm512_store_ps(acc_buf[1] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[1] + 16), ah1));
            _mm512_store_ps(acc_buf[2], _mm512_add_ps(_mm512_load_ps(acc_buf[2]), al2)); _mm512_store_ps(acc_buf[2] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[2] + 16), ah2));
            _mm512_store_ps(acc_buf[3], _mm512_add_ps(_mm512_load_ps(acc_buf[3]), al3)); _mm512_store_ps(acc_buf[3] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[3] + 16), ah3));
            _mm512_store_ps(acc_buf[4], _mm512_add_ps(_mm512_load_ps(acc_buf[4]), al4)); _mm512_store_ps(acc_buf[4] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[4] + 16), ah4));
            _mm512_store_ps(acc_buf[5], _mm512_add_ps(_mm512_load_ps(acc_buf[5]), al5)); _mm512_store_ps(acc_buf[5] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[5] + 16), ah5));
            _mm512_store_ps(acc_buf[6], _mm512_add_ps(_mm512_load_ps(acc_buf[6]), al6)); _mm512_store_ps(acc_buf[6] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[6] + 16), ah6));
            _mm512_store_ps(acc_buf[7], _mm512_add_ps(_mm512_load_ps(acc_buf[7]), al7)); _mm512_store_ps(acc_buf[7] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[7] + 16), ah7));
        }
        for (int q = 0; q < 8; ++q) {
            _mm512_storeu_ps(out_grp + q * 32,      _mm512_load_ps(acc_buf[q]));
            _mm512_storeu_ps(out_grp + q * 32 + 16, _mm512_load_ps(acc_buf[q] + 16));
        }
    } else {
        alignas(64) float acc_buf[M][32];
        alignas(64) float fl_buf[32][16];
        alignas(64) float fh_buf[32][16];
        std::memset(acc_buf, 0, sizeof(acc_buf));
        for (int ib = 0; ib < D; ib += 32) {
            for (int k = 0; k < 32; ++k) {
                const uint16_t* r = p + size_t(ib + k) * 32;
                _mm512_store_ps(fl_buf[k], _mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(r))));
                _mm512_store_ps(fh_buf[k], _mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(r + 16))));
            }
            for (int qb = 0; qb < M; qb += 8) {
                __m512 al0 = _mm512_setzero_ps(), ah0 = _mm512_setzero_ps();
                __m512 al1 = _mm512_setzero_ps(), ah1 = _mm512_setzero_ps();
                __m512 al2 = _mm512_setzero_ps(), ah2 = _mm512_setzero_ps();
                __m512 al3 = _mm512_setzero_ps(), ah3 = _mm512_setzero_ps();
                __m512 al4 = _mm512_setzero_ps(), ah4 = _mm512_setzero_ps();
                __m512 al5 = _mm512_setzero_ps(), ah5 = _mm512_setzero_ps();
                __m512 al6 = _mm512_setzero_ps(), ah6 = _mm512_setzero_ps();
                __m512 al7 = _mm512_setzero_ps(), ah7 = _mm512_setzero_ps();
                for (int k = 0; k < 32; ++k) {
                    __m512 fl = _mm512_load_ps(fl_buf[k]), fh = _mm512_load_ps(fh_buf[k]);
                    const float* qp = q_t + size_t(ib + k) * M + qb;
                    __m512 q0 = _mm512_set1_ps(qp[0]); al0 = _mm512_fmadd_ps(fl, q0, al0); ah0 = _mm512_fmadd_ps(fh, q0, ah0);
                    __m512 q1 = _mm512_set1_ps(qp[1]); al1 = _mm512_fmadd_ps(fl, q1, al1); ah1 = _mm512_fmadd_ps(fh, q1, ah1);
                    __m512 q2 = _mm512_set1_ps(qp[2]); al2 = _mm512_fmadd_ps(fl, q2, al2); ah2 = _mm512_fmadd_ps(fh, q2, ah2);
                    __m512 q3 = _mm512_set1_ps(qp[3]); al3 = _mm512_fmadd_ps(fl, q3, al3); ah3 = _mm512_fmadd_ps(fh, q3, ah3);
                    __m512 q4 = _mm512_set1_ps(qp[4]); al4 = _mm512_fmadd_ps(fl, q4, al4); ah4 = _mm512_fmadd_ps(fh, q4, ah4);
                    __m512 q5 = _mm512_set1_ps(qp[5]); al5 = _mm512_fmadd_ps(fl, q5, al5); ah5 = _mm512_fmadd_ps(fh, q5, ah5);
                    __m512 q6 = _mm512_set1_ps(qp[6]); al6 = _mm512_fmadd_ps(fl, q6, al6); ah6 = _mm512_fmadd_ps(fh, q6, ah6);
                    __m512 q7 = _mm512_set1_ps(qp[7]); al7 = _mm512_fmadd_ps(fl, q7, al7); ah7 = _mm512_fmadd_ps(fh, q7, ah7);
                }
                _mm512_store_ps(acc_buf[qb + 0], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 0]), al0)); _mm512_store_ps(acc_buf[qb + 0] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 0] + 16), ah0));
                _mm512_store_ps(acc_buf[qb + 1], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 1]), al1)); _mm512_store_ps(acc_buf[qb + 1] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 1] + 16), ah1));
                _mm512_store_ps(acc_buf[qb + 2], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 2]), al2)); _mm512_store_ps(acc_buf[qb + 2] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 2] + 16), ah2));
                _mm512_store_ps(acc_buf[qb + 3], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 3]), al3)); _mm512_store_ps(acc_buf[qb + 3] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 3] + 16), ah3));
                _mm512_store_ps(acc_buf[qb + 4], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 4]), al4)); _mm512_store_ps(acc_buf[qb + 4] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 4] + 16), ah4));
                _mm512_store_ps(acc_buf[qb + 5], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 5]), al5)); _mm512_store_ps(acc_buf[qb + 5] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 5] + 16), ah5));
                _mm512_store_ps(acc_buf[qb + 6], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 6]), al6)); _mm512_store_ps(acc_buf[qb + 6] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 6] + 16), ah6));
                _mm512_store_ps(acc_buf[qb + 7], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 7]), al7)); _mm512_store_ps(acc_buf[qb + 7] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 7] + 16), ah7));
            }
        }
        for (int q = 0; q < M; ++q) {
            _mm512_storeu_ps(out_grp + q * 32,      _mm512_load_ps(acc_buf[q]));
            _mm512_storeu_ps(out_grp + q * 32 + 16, _mm512_load_ps(acc_buf[q] + 16));
        }
    }
}

// FP32-Dense peak-bandwidth baseline: 32-vector tiled SoA layout [n_grps][D][32] of float
template <int M>
LATTICE_V4_FORCEINLINE void dot_fp32_avx512_multi(const uint8_t* raw, int D, const float* q_t, float* out_grp) {
    const float* p = reinterpret_cast<const float*>(raw);
    if constexpr (M == 1) {
        __m512 acc_lo = _mm512_setzero_ps(), acc_hi = _mm512_setzero_ps();
        for (int ib = 0; ib < D; ib += 32) {
            __m512 bl0 = _mm512_setzero_ps(), bh0 = _mm512_setzero_ps();
            __m512 bl1 = _mm512_setzero_ps(), bh1 = _mm512_setzero_ps();
            for (int k = 0; k < 32; k += 2) {
                const float* r0 = p + size_t(ib + k) * 32;
                const float* r1 = r0 + 32;
                __m512 q0 = _mm512_set1_ps(q_t[ib + k]), q1 = _mm512_set1_ps(q_t[ib + k + 1]);
                bl0 = _mm512_fmadd_ps(_mm512_load_ps(r0),      q0, bl0);
                bh0 = _mm512_fmadd_ps(_mm512_load_ps(r0 + 16), q0, bh0);
                bl1 = _mm512_fmadd_ps(_mm512_load_ps(r1),      q1, bl1);
                bh1 = _mm512_fmadd_ps(_mm512_load_ps(r1 + 16), q1, bh1);
            }
            acc_lo = _mm512_add_ps(acc_lo, _mm512_add_ps(bl0, bl1));
            acc_hi = _mm512_add_ps(acc_hi, _mm512_add_ps(bh0, bh1));
        }
        _mm512_storeu_ps(out_grp,      acc_lo);
        _mm512_storeu_ps(out_grp + 16, acc_hi);
    } else if constexpr (M == 8) {
        alignas(64) float acc_buf[8][32];
        std::memset(acc_buf, 0, sizeof(acc_buf));
        for (int ib = 0; ib < D; ib += 32) {
            __m512 al0 = _mm512_setzero_ps(), ah0 = _mm512_setzero_ps();
            __m512 al1 = _mm512_setzero_ps(), ah1 = _mm512_setzero_ps();
            __m512 al2 = _mm512_setzero_ps(), ah2 = _mm512_setzero_ps();
            __m512 al3 = _mm512_setzero_ps(), ah3 = _mm512_setzero_ps();
            __m512 al4 = _mm512_setzero_ps(), ah4 = _mm512_setzero_ps();
            __m512 al5 = _mm512_setzero_ps(), ah5 = _mm512_setzero_ps();
            __m512 al6 = _mm512_setzero_ps(), ah6 = _mm512_setzero_ps();
            __m512 al7 = _mm512_setzero_ps(), ah7 = _mm512_setzero_ps();
            for (int k = 0; k < 32; ++k) {
                const float* r = p + size_t(ib + k) * 32;
                __m512 fl = _mm512_load_ps(r), fh = _mm512_load_ps(r + 16);
                const float* qp = q_t + size_t(ib + k) * 8;
                __m512 q0 = _mm512_set1_ps(qp[0]); al0 = _mm512_fmadd_ps(fl, q0, al0); ah0 = _mm512_fmadd_ps(fh, q0, ah0);
                __m512 q1 = _mm512_set1_ps(qp[1]); al1 = _mm512_fmadd_ps(fl, q1, al1); ah1 = _mm512_fmadd_ps(fh, q1, ah1);
                __m512 q2 = _mm512_set1_ps(qp[2]); al2 = _mm512_fmadd_ps(fl, q2, al2); ah2 = _mm512_fmadd_ps(fh, q2, ah2);
                __m512 q3 = _mm512_set1_ps(qp[3]); al3 = _mm512_fmadd_ps(fl, q3, al3); ah3 = _mm512_fmadd_ps(fh, q3, ah3);
                __m512 q4 = _mm512_set1_ps(qp[4]); al4 = _mm512_fmadd_ps(fl, q4, al4); ah4 = _mm512_fmadd_ps(fh, q4, ah4);
                __m512 q5 = _mm512_set1_ps(qp[5]); al5 = _mm512_fmadd_ps(fl, q5, al5); ah5 = _mm512_fmadd_ps(fh, q5, ah5);
                __m512 q6 = _mm512_set1_ps(qp[6]); al6 = _mm512_fmadd_ps(fl, q6, al6); ah6 = _mm512_fmadd_ps(fh, q6, ah6);
                __m512 q7 = _mm512_set1_ps(qp[7]); al7 = _mm512_fmadd_ps(fl, q7, al7); ah7 = _mm512_fmadd_ps(fh, q7, ah7);
            }
            _mm512_store_ps(acc_buf[0], _mm512_add_ps(_mm512_load_ps(acc_buf[0]), al0)); _mm512_store_ps(acc_buf[0] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[0] + 16), ah0));
            _mm512_store_ps(acc_buf[1], _mm512_add_ps(_mm512_load_ps(acc_buf[1]), al1)); _mm512_store_ps(acc_buf[1] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[1] + 16), ah1));
            _mm512_store_ps(acc_buf[2], _mm512_add_ps(_mm512_load_ps(acc_buf[2]), al2)); _mm512_store_ps(acc_buf[2] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[2] + 16), ah2));
            _mm512_store_ps(acc_buf[3], _mm512_add_ps(_mm512_load_ps(acc_buf[3]), al3)); _mm512_store_ps(acc_buf[3] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[3] + 16), ah3));
            _mm512_store_ps(acc_buf[4], _mm512_add_ps(_mm512_load_ps(acc_buf[4]), al4)); _mm512_store_ps(acc_buf[4] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[4] + 16), ah4));
            _mm512_store_ps(acc_buf[5], _mm512_add_ps(_mm512_load_ps(acc_buf[5]), al5)); _mm512_store_ps(acc_buf[5] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[5] + 16), ah5));
            _mm512_store_ps(acc_buf[6], _mm512_add_ps(_mm512_load_ps(acc_buf[6]), al6)); _mm512_store_ps(acc_buf[6] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[6] + 16), ah6));
            _mm512_store_ps(acc_buf[7], _mm512_add_ps(_mm512_load_ps(acc_buf[7]), al7)); _mm512_store_ps(acc_buf[7] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[7] + 16), ah7));
        }
        for (int q = 0; q < 8; ++q) {
            _mm512_storeu_ps(out_grp + q * 32,      _mm512_load_ps(acc_buf[q]));
            _mm512_storeu_ps(out_grp + q * 32 + 16, _mm512_load_ps(acc_buf[q] + 16));
        }
    } else {
        alignas(64) float acc_buf[M][32];
        std::memset(acc_buf, 0, sizeof(acc_buf));
        for (int ib = 0; ib < D; ib += 32) {
            for (int qb = 0; qb < M; qb += 8) {
                __m512 al0 = _mm512_setzero_ps(), ah0 = _mm512_setzero_ps();
                __m512 al1 = _mm512_setzero_ps(), ah1 = _mm512_setzero_ps();
                __m512 al2 = _mm512_setzero_ps(), ah2 = _mm512_setzero_ps();
                __m512 al3 = _mm512_setzero_ps(), ah3 = _mm512_setzero_ps();
                __m512 al4 = _mm512_setzero_ps(), ah4 = _mm512_setzero_ps();
                __m512 al5 = _mm512_setzero_ps(), ah5 = _mm512_setzero_ps();
                __m512 al6 = _mm512_setzero_ps(), ah6 = _mm512_setzero_ps();
                __m512 al7 = _mm512_setzero_ps(), ah7 = _mm512_setzero_ps();
                for (int k = 0; k < 32; ++k) {
                    const float* r = p + size_t(ib + k) * 32;
                    __m512 fl = _mm512_load_ps(r), fh = _mm512_load_ps(r + 16);
                    const float* qp = q_t + size_t(ib + k) * M + qb;
                    __m512 q0 = _mm512_set1_ps(qp[0]); al0 = _mm512_fmadd_ps(fl, q0, al0); ah0 = _mm512_fmadd_ps(fh, q0, ah0);
                    __m512 q1 = _mm512_set1_ps(qp[1]); al1 = _mm512_fmadd_ps(fl, q1, al1); ah1 = _mm512_fmadd_ps(fh, q1, ah1);
                    __m512 q2 = _mm512_set1_ps(qp[2]); al2 = _mm512_fmadd_ps(fl, q2, al2); ah2 = _mm512_fmadd_ps(fh, q2, ah2);
                    __m512 q3 = _mm512_set1_ps(qp[3]); al3 = _mm512_fmadd_ps(fl, q3, al3); ah3 = _mm512_fmadd_ps(fh, q3, ah3);
                    __m512 q4 = _mm512_set1_ps(qp[4]); al4 = _mm512_fmadd_ps(fl, q4, al4); ah4 = _mm512_fmadd_ps(fh, q4, ah4);
                    __m512 q5 = _mm512_set1_ps(qp[5]); al5 = _mm512_fmadd_ps(fl, q5, al5); ah5 = _mm512_fmadd_ps(fh, q5, ah5);
                    __m512 q6 = _mm512_set1_ps(qp[6]); al6 = _mm512_fmadd_ps(fl, q6, al6); ah6 = _mm512_fmadd_ps(fh, q6, ah6);
                    __m512 q7 = _mm512_set1_ps(qp[7]); al7 = _mm512_fmadd_ps(fl, q7, al7); ah7 = _mm512_fmadd_ps(fh, q7, ah7);
                }
                _mm512_store_ps(acc_buf[qb + 0], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 0]), al0)); _mm512_store_ps(acc_buf[qb + 0] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 0] + 16), ah0));
                _mm512_store_ps(acc_buf[qb + 1], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 1]), al1)); _mm512_store_ps(acc_buf[qb + 1] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 1] + 16), ah1));
                _mm512_store_ps(acc_buf[qb + 2], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 2]), al2)); _mm512_store_ps(acc_buf[qb + 2] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 2] + 16), ah2));
                _mm512_store_ps(acc_buf[qb + 3], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 3]), al3)); _mm512_store_ps(acc_buf[qb + 3] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 3] + 16), ah3));
                _mm512_store_ps(acc_buf[qb + 4], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 4]), al4)); _mm512_store_ps(acc_buf[qb + 4] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 4] + 16), ah4));
                _mm512_store_ps(acc_buf[qb + 5], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 5]), al5)); _mm512_store_ps(acc_buf[qb + 5] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 5] + 16), ah5));
                _mm512_store_ps(acc_buf[qb + 6], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 6]), al6)); _mm512_store_ps(acc_buf[qb + 6] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 6] + 16), ah6));
                _mm512_store_ps(acc_buf[qb + 7], _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 7]), al7)); _mm512_store_ps(acc_buf[qb + 7] + 16, _mm512_add_ps(_mm512_load_ps(acc_buf[qb + 7] + 16), ah7));
            }
        }
        for (int q = 0; q < M; ++q) {
            _mm512_storeu_ps(out_grp + q * 32,      _mm512_load_ps(acc_buf[q]));
            _mm512_storeu_ps(out_grp + q * 32 + 16, _mm512_load_ps(acc_buf[q] + 16));
        }
    }
}

template <int LAT_ID, int K, bool HALF, int M, int L24_SOLVER = 0>
LATTICE_V4_NOINLINE void run_scan_range(
    const uint8_t* data, size_t gs, size_t ge, int D, size_t grp_bytes,
    const float* q_rot_t, float* out)
{
    constexpr int d_blk = (LAT_ID == 1) ? 8 : ((LAT_ID == 2) ? 16 : ((LAT_ID == 3) ? 24 : 1));
    const int n_blks = D / d_blk;
    const size_t blk_bytes = grp_bytes / size_t(n_blks);
    for (size_t g = gs; g < ge; ++g) {
        const uint8_t* base = data + g * grp_bytes;
        float* out_grp = out + g * size_t(M) * 32;
        if constexpr (LAT_ID == 0) {
            dot_zd_avx512_multi<K, M>(base, D, q_rot_t, out_grp);
        } else if constexpr (LAT_ID == 4) {
            dot_fp16_avx512_multi<M>(base, D, q_rot_t, out_grp);
        } else if constexpr (LAT_ID == 5) {
            dot_fp32_avx512_multi<M>(base, D, q_rot_t, out_grp);
        } else if constexpr (M == 1) {
            __m512 acc_lo = _mm512_setzero_ps(), acc_hi = _mm512_setzero_ps();
            for (int m = 0; m < n_blks; ++m) {
                const uint8_t* p = base + size_t(m) * blk_bytes;
                if constexpr (LAT_ID == 1) {
                    __m512i res[8];
                    decode_e8_res_v4<K, HALF>(p, res);
                    fuse_dot32_m1<8>(res, q_rot_t + size_t(m) * 8, acc_lo, acc_hi);
                } else if constexpr (LAT_ID == 2) {
                    __m512i res[16];
                    decode_bw16_res_v4<K, HALF>(p, res);
                    fuse_dot32_m1<16>(res, q_rot_t + size_t(m) * 16, acc_lo, acc_hi);
                } else {
                    __m512i res[24];
                    decode_leech24_res_v4<K, HALF, L24_SOLVER>(p, res);
                    fuse_dot32_m1<24>(res, q_rot_t + size_t(m) * 24, acc_lo, acc_hi);
                }
            }
            _mm512_storeu_ps(out_grp,      acc_lo);
            _mm512_storeu_ps(out_grp + 16, acc_hi);
        } else {
            alignas(64) float acc_buf[M][32];
            std::memset(acc_buf, 0, sizeof(acc_buf));
            for (int m = 0; m < n_blks; ++m) {
                const uint8_t* p = base + size_t(m) * blk_bytes;
                if constexpr (LAT_ID == 1) {
                    __m512i res[8];
                    decode_e8_res_v4<K, HALF>(p, res);
                    fuse_dot32_multi<8, M>(res, q_rot_t + size_t(m) * 8 * M, acc_buf);
                } else if constexpr (LAT_ID == 2) {
                    __m512i res[16];
                    decode_bw16_res_v4<K, HALF>(p, res);
                    fuse_dot32_multi<16, M>(res, q_rot_t + size_t(m) * 16 * M, acc_buf);
                } else {
                    __m512i res[24];
                    decode_leech24_res_v4<K, HALF, L24_SOLVER>(p, res);
                    fuse_dot32_multi<24, M>(res, q_rot_t + size_t(m) * 24 * M, acc_buf);
                }
            }
            for (int q = 0; q < M; ++q) {
                _mm512_storeu_ps(out_grp + q * 32,      _mm512_load_ps(acc_buf[q]));
                _mm512_storeu_ps(out_grp + q * 32 + 16, _mm512_load_ps(acc_buf[q] + 16));
            }
        }
    }
}

// ============================================================================
// 7. EXACT VERIFICATION SUITE (12,288 RANDOM + 192 ADVERSARIAL + FP32 DOT PARITY)
// ============================================================================

static constexpr int NUM_L24_SOLVERS = 3;
static const char* const L24_SOLVER_NAMES[NUM_L24_SOLVERS] = {
    "L24_Horiz_U16_GFNI",
    "L24_Horiz_U8_VBMI_GFNI",
    "L24_Vert32_SoA_D6"
};

inline void res_to_u_scalar(int lat_id, bool half_rate, const int16_t* res, int16_t* u_out) {
    const int d = (lat_id == 1) ? 8 : ((lat_id == 2) ? 16 : 24);
    if (!half_rate) {
        for (int i = 0; i < d; ++i) u_out[i] = res[i];
    } else if (lat_id == 1 || lat_id == 3) {
        for (int p = 0; p < d / 2; ++p) {
            u_out[2 * p]     = int16_t(res[2 * p] - res[2 * p + 1]);
            u_out[2 * p + 1] = int16_t(res[2 * p] + res[2 * p + 1]);
        }
    } else { // BW16 HALF=1 (GS_BW16 is unhalved, so res[2p] +/- res[2p+1] is strictly even!)
        for (int p = 0; p < d / 2; ++p) {
            int32_t a = res[2 * p], b = res[2 * p + 1];
            if (((a ^ b) & 1) != 0) {
                std::fprintf(stderr, "FATAL BW16 HALF=1 parity invariant broken: res[%d]=%d res[%d]=%d\n", 2*p, a, 2*p+1, b);
                std::exit(1);
            }
            u_out[2 * p]     = int16_t((a - b) >> 1);
            u_out[2 * p + 1] = int16_t((a + b) >> 1);
        }
    }
}

inline int coord_bitwidth(int lat_id, int k, bool half_rate, int j) {
    if (!half_rate) return k;
    if (lat_id == 1) return k + (H_E8_S[j][j] == 2 ? 1 : 0);
    if (lat_id == 2) return k + (H_BW16_S[j][j] == 2 ? 1 : 0);
    return k + (H_L24_S[j][j] == 2 ? 1 : 0);
}

inline void fill_adversarial_2groups(int lat_id, int k, bool half_rate, uint8_t r_adv[64][24]) {
    const int d = (lat_id == 1) ? 8 : ((lat_id == 2) ? 16 : 24);
    Rng arng(0xA5A5F00DULL + uint64_t(lat_id) * 997 + uint64_t(k) * 31 + (half_rate ? 1 : 0));
    for (int bi = 0; bi < 64; ++bi) {
        for (int j = 0; j < d; ++j) {
            const int w = coord_bitwidth(lat_id, k, half_rate, j);
            const uint8_t mx = uint8_t((1u << w) - 1u);
            const uint8_t mid = uint8_t(1u << (w - 1));
            uint8_t val = 0;
            if (bi == 0) val = 0;
            else if (bi == 1) val = mx;
            else if (bi == 2) val = mid;
            else if (bi == 3) val = (j & 1) ? mx : 0;
            else if (bi == 4) val = (j & 1) ? 0 : mx;
            else if (bi >= 5 && bi < 13) val = (j == ((bi - 5) % d)) ? mx : 0;
            else if (bi >= 13 && bi < 21) val = (j == ((bi - 13) % d)) ? 0 : mx;
            else if (bi >= 21 && bi < 29) {
                int pat = (j + bi) & 3;
                val = (pat == 0) ? 0 : ((pat == 1) ? 1 : ((pat == 2) ? mx : mid));
            } else if (bi >= 29 && bi < 37) {
                int j1 = (bi * 3) % d, j2 = (bi * 7 + 5) % d, j3 = (bi * 11 + 2) % d;
                val = (j == j1 || j == j2 || j == j3) ? mid : 0;
            } else if (bi >= 37 && bi < 48) {
                int col = j >> 2, row = j & 3;
                if (((col + bi) & 1) == 0) val = (row == (bi & 3)) ? mid : 0;
                else val = (row & 1) ? mx : uint8_t(mid - 1);
            } else {
                const uint8_t edge[6] = {0, 1, uint8_t(mid > 0 ? mid - 1 : 0), mid, uint8_t(mx > 0 ? mx - 1 : 0), mx};
                val = edge[arng.next() % 6];
            }
            r_adv[bi][j] = val & mx;
        }
    }
}

struct VerifySummary {
    int e8_rand = 0, e8_adv = 0, e8_mismatch = 0;
    int bw16_rand = 0, bw16_adv = 0, bw16_mismatch = 0;
    int l24_rand = 0, l24_adv = 0;
    int l24_subopt[NUM_L24_SOLVERS] = {0, 0, 0};
    int l24_hnf_fail[NUM_L24_SOLVERS] = {0, 0, 0};
    int l24_ties[NUM_L24_SOLVERS] = {0, 0, 0};
    double max_l1_rel_err = 0.0;
    bool all_passed = false;
};

template <int K, bool HALF>
void verify_blocks_mode(double B, int n_rand_grps, bool count_in_primary, Rng& rng, VerifySummary& vs) {
    constexpr int n_adv_grps = 2; // 64 adversarial blocks per rate -> 3 * 64 = 192 across B={2.5, 3.0, 3.5}
    const int n_tot_grps = n_rand_grps + n_adv_grps;

    // 1. E8 exact verification
    {
        const int bytes_grp = (HALF ? (8 * K + 4) : (8 * K)) * 4;
        std::vector<uint8_t> buf(bytes_grp);
        uint8_t r_adv[64][24] = {};
        fill_adversarial_2groups(1, K, HALF, r_adv);
        for (int g = 0; g < n_tot_grps; ++g) {
            uint8_t r_in[32][8];
            uint8_t* ptr = buf.data();
            for (int j = 0; j < 8; ++j) {
                int w = coord_bitwidth(1, K, HALF, j);
                uint8_t col[32];
                for (int b = 0; b < 32; ++b) {
                    col[b] = (g < n_rand_grps) ? uint8_t(rng.next() & ((1u << w) - 1u))
                                               : r_adv[(g - n_rand_grps) * 32 + b][j];
                    r_in[b][j] = col[b];
                }
                pack_32lanes_bitplane(col, w, ptr);
                ptr += 4 * w;
            }
            __m512i res_v[8];
            decode_e8_res_v4<K, HALF>(buf.data(), res_v);
            alignas(64) int16_t res_a[8][32];
            for (int i = 0; i < 8; ++i) _mm512_store_si512(res_a[i], res_v[i]);
            for (int b = 0; b < 32; ++b) {
                int16_t res_lane[8], u_avx[8], u_sc[8];
                for (int i = 0; i < 8; ++i) res_lane[i] = res_a[i][b];
                res_to_u_scalar(1, HALF, res_lane, u_avx);
                decode_e8_int_scalar(r_in[b], K, HALF, u_sc);
                for (int i = 0; i < 8; ++i) {
                    if (u_avx[i] != u_sc[i]) {
                        ++vs.e8_mismatch;
                        std::fprintf(stderr, "FATAL E8 MISMATCH B=%.1f g=%d b=%d i=%d avx=%d sc=%d\n",
                            B, g, b, i, int(u_avx[i]), int(u_sc[i]));
                        std::exit(1);
                    }
                }
                uint8_t rb[8];
                encode_e8_int_scalar(u_avx, K, HALF, rb);
                if (std::memcmp(rb, r_in[b], 8) != 0) {
                    std::fprintf(stderr, "FATAL E8 HNF ROUNDTRIP FAIL B=%.1f g=%d b=%d\n", B, g, b);
                    std::exit(1);
                }
            }
        }
        if (count_in_primary) { vs.e8_rand += n_rand_grps * 32; vs.e8_adv += n_adv_grps * 32; }
    }

    // 2. BW16 exact verification
    {
        const int bytes_grp = (HALF ? (16 * K + 8) : (16 * K)) * 4;
        std::vector<uint8_t> buf(bytes_grp);
        uint8_t r_adv[64][24] = {};
        fill_adversarial_2groups(2, K, HALF, r_adv);
        for (int g = 0; g < n_tot_grps; ++g) {
            uint8_t r_in[32][16];
            uint8_t* ptr = buf.data();
            for (int j = 0; j < 16; ++j) {
                int w = coord_bitwidth(2, K, HALF, j);
                uint8_t col[32];
                for (int b = 0; b < 32; ++b) {
                    col[b] = (g < n_rand_grps) ? uint8_t(rng.next() & ((1u << w) - 1u))
                                               : r_adv[(g - n_rand_grps) * 32 + b][j];
                    r_in[b][j] = col[b];
                }
                pack_32lanes_bitplane(col, w, ptr);
                ptr += 4 * w;
            }
            __m512i res_v[16];
            decode_bw16_res_v4<K, HALF>(buf.data(), res_v);
            alignas(64) int16_t res_a[16][32];
            for (int i = 0; i < 16; ++i) _mm512_store_si512(res_a[i], res_v[i]);
            for (int b = 0; b < 32; ++b) {
                int16_t res_lane[16], u_avx[16], u_sc[16];
                for (int i = 0; i < 16; ++i) res_lane[i] = res_a[i][b];
                res_to_u_scalar(2, HALF, res_lane, u_avx);
                decode_bw16_int_scalar(r_in[b], K, HALF, u_sc);
                for (int i = 0; i < 16; ++i) {
                    if (u_avx[i] != u_sc[i]) {
                        ++vs.bw16_mismatch;
                        std::fprintf(stderr, "FATAL BW16 MISMATCH B=%.1f g=%d b=%d i=%d avx=%d sc=%d\n",
                            B, g, b, i, int(u_avx[i]), int(u_sc[i]));
                        std::exit(1);
                    }
                }
                uint8_t rb[16];
                encode_bw16_int_scalar(u_avx, K, HALF, rb);
                if (std::memcmp(rb, r_in[b], 16) != 0) {
                    std::fprintf(stderr, "FATAL BW16 HNF ROUNDTRIP FAIL B=%.1f g=%d b=%d\n", B, g, b);
                    std::exit(1);
                }
            }
        }
        if (count_in_primary) { vs.bw16_rand += n_rand_grps * 32; vs.bw16_adv += n_adv_grps * 32; }
    }

    // 3. Leech24 exact verification across ALL 3 solvers!
    {
        const int bytes_grp = (HALF ? (24 * K + 12) : (24 * K)) * 4;
        std::vector<uint8_t> buf(bytes_grp);
        uint8_t r_adv[64][24] = {};
        fill_adversarial_2groups(3, K, HALF, r_adv);
        for (int g = 0; g < n_tot_grps; ++g) {
            uint8_t r_in[32][24];
            uint8_t* ptr = buf.data();
            for (int j = 0; j < 24; ++j) {
                int w = coord_bitwidth(3, K, HALF, j);
                uint8_t col[32];
                for (int b = 0; b < 32; ++b) {
                    col[b] = (g < n_rand_grps) ? uint8_t(rng.next() & ((1u << w) - 1u))
                                               : r_adv[(g - n_rand_grps) * 32 + b][j];
                    r_in[b][j] = col[b];
                }
                pack_32lanes_bitplane(col, w, ptr);
                ptr += 4 * w;
            }
            int16_t u_sc[32][24];
            int32_t d_sc[32];
            for (int b = 0; b < 32; ++b) {
                decode_leech24_int_scalar(r_in[b], K, HALF, u_sc[b]);
                int32_t dd = 0;
                for (int i = 0; i < 24; ++i) dd += int32_t(u_sc[b][i]) * u_sc[b][i];
                d_sc[b] = dd;
            }
            auto check_solver = [&]<int SID>() {
                __m512i res_v[24];
                decode_leech24_res_v4<K, HALF, SID>(buf.data(), res_v);
                alignas(64) int16_t res_a[24][32];
                for (int i = 0; i < 24; ++i) _mm512_store_si512(res_a[i], res_v[i]);
                for (int b = 0; b < 32; ++b) {
                    int16_t res_lane[24], u_avx[24];
                    for (int i = 0; i < 24; ++i) res_lane[i] = res_a[i][b];
                    res_to_u_scalar(3, HALF, res_lane, u_avx);
                    int32_t d_avx = 0;
                    bool same = true;
                    for (int i = 0; i < 24; ++i) {
                        d_avx += int32_t(u_avx[i]) * u_avx[i];
                        if (u_avx[i] != u_sc[b][i]) same = false;
                    }
                    if (d_avx != d_sc[b]) {
                        ++vs.l24_subopt[SID];
                        std::fprintf(stderr, "FATAL %s OPTIMALITY FAIL B=%.1f g=%d b=%d d_avx=%d d_sc=%d\n",
                            L24_SOLVER_NAMES[SID], B, g, b, d_avx, d_sc[b]);
                        std::exit(1);
                    }
                    if (!same) ++vs.l24_ties[SID];
                    uint8_t rb[24];
                    encode_leech24_int_scalar(u_avx, K, HALF, rb);
                    if (std::memcmp(rb, r_in[b], 24) != 0) {
                        ++vs.l24_hnf_fail[SID];
                        std::fprintf(stderr, "FATAL %s HNF ROUNDTRIP FAIL B=%.1f g=%d b=%d\n",
                            L24_SOLVER_NAMES[SID], B, g, b);
                        std::exit(1);
                    }
                }
            };
            check_solver.template operator()<0>();
            check_solver.template operator()<1>();
            check_solver.template operator()<2>();
        }
        if (count_in_primary) { vs.l24_rand += n_rand_grps * 32; vs.l24_adv += n_adv_grps * 32; }
    }
    std::printf("  B=%.1f (K=%d, HALF=%d): E8 (%d+%d), BW16 (%d+%d), Leech24 x3 (%d+%d) -> 0 ERRORS, 100%% HNF (PASS)\n",
        B, K, int(HALF), n_rand_grps * 32, n_adv_grps * 32,
        n_rand_grps * 32, n_adv_grps * 32, n_rand_grps * 32, n_adv_grps * 32);
    std::fflush(stdout);
}

template <int LAT_ID, int K, bool HALF, int L24_SOLVER = 0>
void verify_dot_one(const char* label, double B, Rng& rng, VerifySummary& vs) {
    constexpr int Nt = 1024, Dt = 768, ngt = Nt / 32;
    constexpr int d_blk = (LAT_ID == 1) ? 8 : ((LAT_ID == 2) ? 16 : ((LAT_ID == 3) ? 24 : 1));
    const int n_blks = Dt / d_blk;
    size_t grp_bytes = 0;
    if constexpr (LAT_ID == 0) grp_bytes = size_t(Dt) * K * 4;
    else if constexpr (LAT_ID == 4) grp_bytes = size_t(Dt) * 32 * 2;
    else if constexpr (LAT_ID == 5) grp_bytes = size_t(Dt) * 32 * 4;
    else grp_bytes = size_t(n_blks) * (HALF ? (d_blk * K + d_blk / 2) : (d_blk * K)) * 4;

    uint8_t* data = static_cast<uint8_t*>(aligned_alloc64(size_t(ngt) * grp_bytes));
    if constexpr (LAT_ID == 4) {
        uint16_t* p = reinterpret_cast<uint16_t*>(data);
        for (size_t i = 0; i < size_t(ngt) * Dt * 32; ++i) p[i] = f32_to_f16_scalar(rng.gauss() * 2.0f);
    } else if constexpr (LAT_ID == 5) {
        float* p = reinterpret_cast<float*>(data);
        for (size_t i = 0; i < size_t(ngt) * Dt * 32; ++i) p[i] = rng.gauss() * 2.0f;
    } else {
        uint64_t* p = reinterpret_cast<uint64_t*>(data);
        for (size_t i = 0; i < (size_t(ngt) * grp_bytes) / 8; ++i) p[i] = rng.next();
    }

    // Generate 16 queries and decode ground-truth float64 values ONCE
    std::vector<float> q_in(16 * Dt);
    for (float& x : q_in) x = rng.gauss();

    // Decode ground truth vectors u_f64[Nt][Dt]
    std::vector<double> u_f64(size_t(Nt) * Dt);
    if constexpr (LAT_ID == 0) {
        const int bias = 1 << (K - 1);
        for (int g = 0; g < ngt; ++g) {
            const uint8_t* ptr = data + size_t(g) * grp_bytes;
            for (int i = 0; i < Dt; ++i) {
                __m512i v = unpack_32lanes_ct<K>(ptr);
                ptr += 4 * K;
                alignas(64) int16_t a[32];
                _mm512_store_si512(a, v);
                for (int b = 0; b < 32; ++b) u_f64[size_t(g * 32 + b) * Dt + i] = double(a[b] - bias);
            }
        }
    } else if constexpr (LAT_ID == 4) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(data);
        for (int g = 0; g < ngt; ++g) for (int i = 0; i < Dt; ++i) for (int b = 0; b < 32; ++b) {
            u_f64[size_t(g * 32 + b) * Dt + i] = double(f16_to_f32_scalar(p[(size_t(g) * Dt + i) * 32 + b]));
        }
    } else if constexpr (LAT_ID == 5) {
        const float* p = reinterpret_cast<const float*>(data);
        for (int g = 0; g < ngt; ++g) for (int i = 0; i < Dt; ++i) for (int b = 0; b < 32; ++b) {
            u_f64[size_t(g * 32 + b) * Dt + i] = double(p[(size_t(g) * Dt + i) * 32 + b]);
        }
    } else {
        const size_t blk_bytes = grp_bytes / size_t(n_blks);
        for (int g = 0; g < ngt; ++g) for (int m = 0; m < n_blks; ++m) {
            const uint8_t* p = data + size_t(g) * grp_bytes + size_t(m) * blk_bytes;
            if constexpr (LAT_ID == 1) {
                __m512i res[8]; decode_e8_res_v4<K, HALF>(p, res);
                alignas(64) int16_t ra[8][32]; for (int i = 0; i < 8; ++i) _mm512_store_si512(ra[i], res[i]);
                for (int b = 0; b < 32; ++b) {
                    int16_t rl[8], u[8]; for (int i = 0; i < 8; ++i) rl[i] = ra[i][b];
                    res_to_u_scalar(1, HALF, rl, u);
                    for (int i = 0; i < 8; ++i) u_f64[size_t(g * 32 + b) * Dt + m * 8 + i] = double(u[i]);
                }
            } else if constexpr (LAT_ID == 2) {
                __m512i res[16]; decode_bw16_res_v4<K, HALF>(p, res);
                alignas(64) int16_t ra[16][32]; for (int i = 0; i < 16; ++i) _mm512_store_si512(ra[i], res[i]);
                for (int b = 0; b < 32; ++b) {
                    int16_t rl[16], u[16]; for (int i = 0; i < 16; ++i) rl[i] = ra[i][b];
                    res_to_u_scalar(2, HALF, rl, u);
                    for (int i = 0; i < 16; ++i) u_f64[size_t(g * 32 + b) * Dt + m * 16 + i] = double(u[i]);
                }
            } else {
                __m512i res[24]; decode_leech24_res_v4<K, HALF, L24_SOLVER>(p, res);
                alignas(64) int16_t ra[24][32]; for (int i = 0; i < 24; ++i) _mm512_store_si512(ra[i], res[i]);
                for (int b = 0; b < 32; ++b) {
                    int16_t rl[24], u[24]; for (int i = 0; i < 24; ++i) rl[i] = ra[i][b];
                    res_to_u_scalar(3, HALF, rl, u);
                    for (int i = 0; i < 24; ++i) u_f64[size_t(g * 32 + b) * Dt + m * 24 + i] = double(u[i]);
                }
            }
        }
    }

    auto check_m = [&]<int M>() {
        std::vector<float> q_rot_t(size_t(Dt) * M);
        prepare_q_rot(LAT_ID, HALF, Dt, M, q_in.data(), q_rot_t.data());
        std::vector<float> out(size_t(ngt) * M * 32, 0.0f);
        run_scan_range<LAT_ID, K, HALF, M, L24_SOLVER>(data, 0, ngt, Dt, grp_bytes, q_rot_t.data(), out.data());
        double max_rel = 0.0;
        for (int qi = 0; qi < M; ++qi) {
            const float* qv = q_in.data() + size_t(qi) * Dt;
            for (int v = 0; v < Nt; ++v) {
                double ref = 0.0, l1 = 0.0;
                const double* uv = u_f64.data() + size_t(v) * Dt;
                for (int i = 0; i < Dt; ++i) {
                    double prod = uv[i] * double(qv[i]);
                    ref += prod;
                    l1 += std::fabs(prod);
                }
                int g = v >> 5, b = v & 31;
                double got = double(out[(size_t(g) * M + qi) * 32 + b]);
                double rel = std::fabs(got - ref) / std::max(1.0, l1);
                max_rel = std::max(max_rel, rel);
            }
        }
        vs.max_l1_rel_err = std::max(vs.max_l1_rel_err, max_rel);
        if (max_rel > 2e-7) {
            std::fprintf(stderr, "FATAL FP32 DOT PARITY FAIL %s B=%.1f M=%d max_l1_rel=%.3e > 2e-7!\n",
                label, B, M, max_rel);
            std::exit(1);
        }
        return max_rel;
    };

    double e1 = check_m.template operator()<1>();
    double e8 = check_m.template operator()<8>();
    double e16 = check_m.template operator()<16>();
    std::printf("  %-26s B=%4.1f: M=1 %.2e | M=8 %.2e | M=16 %.2e (PASS)\n", label, B, e1, e8, e16);
    std::fflush(stdout);
    aligned_free64(data);
}

inline VerifySummary run_verify_all() {
    VerifySummary vs;
    Rng rng(20261217ULL);
    std::printf("=== 1A. V4 EXACT DECODE & HNF ROUNDTRIP VERIFICATION (12,288 RANDOM + 192 ADVERSARIAL / LATTICE) ===\n");
    // Primary 3 rates: 3 * 4,096 = 12,288 random + 3 * 64 = 192 adversarial blocks per lattice!
    verify_blocks_mode<2, true> (2.5, 128, true, rng, vs);
    verify_blocks_mode<3, false>(3.0, 128, true, rng, vs);
    verify_blocks_mode<3, true> (3.5, 128, true, rng, vs);
    // Bonus boundary integer rates B=2.0, 4.0 (1,024 random + 64 adversarial each)
    verify_blocks_mode<2, false>(2.0,  32, false, rng, vs);
    verify_blocks_mode<4, false>(4.0,  32, false, rng, vs);
    std::printf("  Summary: E8 (%d+%d, 0 err) | BW16 (%d+%d, 0 err)\n",
        vs.e8_rand, vs.e8_adv, vs.bw16_rand, vs.bw16_adv);
    for (int sid = 0; sid < NUM_L24_SOLVERS; ++sid) {
        std::printf("           %-24s (%d+%d, %d subopt, %d hnf_fail, %d exact boundary ties)\n",
            L24_SOLVER_NAMES[sid], vs.l24_rand, vs.l24_adv, vs.l24_subopt[sid], vs.l24_hnf_fail[sid], vs.l24_ties[sid]);
    }

    std::printf("\n=== 1B. V4 FUSED-DOT FP32 PARITY vs FLOAT64 (N=1024, D=768, M in {1, 8, 16}, tol <= 2e-7) ===\n");
    verify_dot_one<0, 3, false>("Z^D-3b",                 3.0, rng, vs);
    verify_dot_one<0, 4, false>("Z^D-4b",                 4.0, rng, vs);
    verify_dot_one<4, 0, false>("FP16-Dense",            16.0, rng, vs);
    verify_dot_one<5, 0, false>("FP32-Dense",            32.0, rng, vs);
    verify_dot_one<1, 2, true> ("HNV-E8",                 2.5, rng, vs);
    verify_dot_one<1, 3, false>("NV-E8",                  3.0, rng, vs);
    verify_dot_one<1, 3, true> ("HNV-E8",                 3.5, rng, vs);
    verify_dot_one<2, 2, true> ("HNV-BW16",               2.5, rng, vs);
    verify_dot_one<2, 3, false>("NV-BW16",                3.0, rng, vs);
    verify_dot_one<2, 3, true> ("HNV-BW16",               3.5, rng, vs);
    verify_dot_one<3, 2, true,  0>("L24_Horiz_U16_GFNI",      2.5, rng, vs);
    verify_dot_one<3, 3, false, 0>("L24_Horiz_U16_GFNI",      3.0, rng, vs);
    verify_dot_one<3, 3, true,  0>("L24_Horiz_U16_GFNI",      3.5, rng, vs);
    verify_dot_one<3, 2, true,  1>("L24_Horiz_U8_VBMI_GFNI",  2.5, rng, vs);
    verify_dot_one<3, 3, false, 1>("L24_Horiz_U8_VBMI_GFNI",  3.0, rng, vs);
    verify_dot_one<3, 3, true,  1>("L24_Horiz_U8_VBMI_GFNI",  3.5, rng, vs);
    verify_dot_one<3, 2, true,  2>("L24_Vert32_SoA_D6",       2.5, rng, vs);
    verify_dot_one<3, 3, false, 2>("L24_Vert32_SoA_D6",       3.0, rng, vs);
    verify_dot_one<3, 3, true,  2>("L24_Vert32_SoA_D6",       3.5, rng, vs);

    vs.all_passed = true;
    std::printf("  ALL VERIFICATION CHECKS PASSED! Global max_l1_rel_err = %.3e (<= 2.0e-7)\n\n", vs.max_l1_rel_err);
    std::fflush(stdout);
    return vs;
}

// ============================================================================
// 8. SHOOTOUT + FULL WARM-L3 / COLD-L3 (192 MiB FLUSH) 1T & 8T BENCHMARK
// ============================================================================

inline void flush_l3(uint8_t* flush_buf, size_t flush_bytes, volatile uint64_t& sink) {
    uint64_t acc = 0;
    for (size_t i = 0; i < flush_bytes; i += 64) acc += flush_buf[i];
    sink ^= acc;
}

struct BenchRow {
    std::string lattice;
    std::string solver;
    int D = 0;
    double B = 0.0;
    int M = 1;
    int bytes_per_vec = 0;
    double warm_1t_ns_vec = 0.0;
    double cold_1t_ns_vec = 0.0;
    double warm_8t_ns_vec = 0.0;
    double cold_8t_ns_vec = 0.0;
    double cold_8t_ns_qvec = 0.0;
    double cold_8t_gb_s = 0.0;
};

template <int LAT_ID, int K, bool HALF, int M, int L24_SOLVER = 0>
BenchRow bench_entry(
    const std::string& name, const std::string& solver_tag,
    int D, double B, bool fast_mode,
    uint8_t* flush_buf, size_t flush_bytes, volatile uint64_t& sink)
{
    const int bytes_per_vec = (LAT_ID == 4) ? (2 * D)
                            : ((LAT_ID == 5) ? (4 * D) : int(std::llround(D * B / 8.0)));
    const size_t grp_bytes = size_t(bytes_per_vec) * 32;
    const size_t n_warm_grps = (D >= 3072 && LAT_ID >= 4) ? 64 : 128; // fits cleanly in L3 V-Cache!
    const size_t target_cold_bytes = fast_mode ? (120ull * 1024 * 1024) : (160ull * 1024 * 1024);
    const size_t min_cold_grps = (LAT_ID == 3) ? 1024 : 2048;
    const size_t n_cold_grps = std::max<size_t>(min_cold_grps, target_cold_bytes / grp_bytes);
    const size_t n_cold_vecs = n_cold_grps * 32;

    uint8_t* cold_buf = static_cast<uint8_t*>(aligned_alloc64(n_cold_grps * grp_bytes));
    Rng rng(7777ULL + LAT_ID * 131 + D * 3 + K * 17 + int(HALF) * 5 + M * 29 + L24_SOLVER * 53);
    if constexpr (LAT_ID == 4) {
        uint16_t* p = reinterpret_cast<uint16_t*>(cold_buf);
        const size_t cnt = (n_cold_grps * grp_bytes) / 2;
        for (size_t i = 0; i < cnt; ++i) p[i] = uint16_t((rng.next() & 0x3BFFu) | 0x3800u);
    } else if constexpr (LAT_ID == 5) {
        float* p = reinterpret_cast<float*>(cold_buf);
        const size_t cnt = (n_cold_grps * grp_bytes) / 4;
        for (size_t i = 0; i < cnt; ++i) p[i] = float(int(rng.next() & 255u) - 128) * 0.01f;
    } else {
        uint64_t* p = reinterpret_cast<uint64_t*>(cold_buf);
        const size_t cnt = (n_cold_grps * grp_bytes) / 8;
        for (size_t i = 0; i < cnt; ++i) p[i] = rng.next();
    }

    std::vector<float> q_in(size_t(M) * D), q_rot_t(size_t(M) * D);
    for (float& x : q_in) x = rng.gauss();
    prepare_q_rot(LAT_ID, HALF, D, M, q_in.data(), q_rot_t.data());
    std::vector<float> out(n_cold_grps * size_t(M) * 32, 0.0f);

    // Warmup
    run_scan_range<LAT_ID, K, HALF, M, L24_SOLVER>(cold_buf, 0, n_warm_grps, D, grp_bytes, q_rot_t.data(), out.data());

    // 1. Warm-L3 1T
    const int warm_reps_1t = (LAT_ID == 3) ? (fast_mode ? 4 : 8)
                           : ((LAT_ID == 2) ? (fast_mode ? 16 : 32)
                                            : (fast_mode ? 24 : 48));
    const int n_trials = fast_mode ? 3 : 5;
    std::vector<double> w1t;
    for (int t = 0; t < n_trials; ++t) {
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < warm_reps_1t; ++r)
            run_scan_range<LAT_ID, K, HALF, M, L24_SOLVER>(cold_buf, 0, n_warm_grps, D, grp_bytes, q_rot_t.data(), out.data());
        auto t1 = std::chrono::steady_clock::now();
        w1t.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / (double(n_warm_grps) * 32.0 * warm_reps_1t));
    }
    std::sort(w1t.begin(), w1t.end());
    const double warm_1t = w1t[n_trials / 2];

    // 2. Cold-L3 1T
    const size_t st_grps = (LAT_ID == 3) ? std::min<size_t>(n_cold_grps, 1024)
                                         : (fast_mode ? std::min<size_t>(n_cold_grps, 4096) : n_cold_grps);
    std::vector<double> c1t;
    for (int t = 0; t < 3; ++t) {
        flush_l3(flush_buf, flush_bytes, sink);
        auto t0 = std::chrono::steady_clock::now();
        run_scan_range<LAT_ID, K, HALF, M, L24_SOLVER>(cold_buf, 0, st_grps, D, grp_bytes, q_rot_t.data(), out.data());
        auto t1 = std::chrono::steady_clock::now();
        c1t.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / (double(st_grps) * 32.0));
    }
    std::sort(c1t.begin(), c1t.end());
    const double cold_1t = c1t[1];

    // 3. Warm-L3 8T
    const int n_threads = 8;
    const size_t w8_grps = std::min<size_t>(n_cold_grps, std::max<size_t>(256, (24ull * 1024 * 1024) / grp_bytes));
    const int warm_reps_8t = (LAT_ID == 3) ? (fast_mode ? 2 : 4) : (fast_mode ? 8 : 16);
    std::vector<double> w8t;
    for (int t = 0; t < 3; ++t) {
        auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> ths;
        ths.reserve(n_threads);
        for (int ti = 0; ti < n_threads; ++ti) {
            size_t gs = (w8_grps * size_t(ti)) / n_threads;
            size_t ge = (w8_grps * size_t(ti + 1)) / n_threads;
            ths.emplace_back([&, gs, ge]() {
                for (int r = 0; r < warm_reps_8t; ++r)
                    run_scan_range<LAT_ID, K, HALF, M, L24_SOLVER>(cold_buf, gs, ge, D, grp_bytes, q_rot_t.data(), out.data());
            });
        }
        for (auto& th : ths) th.join();
        auto t1 = std::chrono::steady_clock::now();
        w8t.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / (double(w8_grps) * 32.0 * warm_reps_8t));
    }
    std::sort(w8t.begin(), w8t.end());
    const double warm_8t = w8t[1];

    // 4. Cold-L3 8T
    std::vector<double> c8t;
    for (int t = 0; t < 3; ++t) {
        flush_l3(flush_buf, flush_bytes, sink);
        auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> ths;
        ths.reserve(n_threads);
        for (int ti = 0; ti < n_threads; ++ti) {
            size_t gs = (n_cold_grps * size_t(ti)) / n_threads;
            size_t ge = (n_cold_grps * size_t(ti + 1)) / n_threads;
            ths.emplace_back([&, gs, ge]() {
                run_scan_range<LAT_ID, K, HALF, M, L24_SOLVER>(cold_buf, gs, ge, D, grp_bytes, q_rot_t.data(), out.data());
            });
        }
        for (auto& th : ths) th.join();
        auto t1 = std::chrono::steady_clock::now();
        c8t.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / double(n_cold_vecs));
    }
    std::sort(c8t.begin(), c8t.end());
    const double cold_8t = c8t[1];
    const double gb_s = double(bytes_per_vec) / cold_8t;

    for (size_t i = 0; i < std::min<size_t>(256, out.size()); ++i)
        sink ^= static_cast<uint64_t>(std::llround(out[i]));
    aligned_free64(cold_buf);

    BenchRow row{name, solver_tag, D, B, M, bytes_per_vec, warm_1t, cold_1t, warm_8t, cold_8t, cold_8t / double(M), gb_s};
    std::printf("  %-14s %-22s D=%-4d B=%4.1f M=%-2d (%4d B/v): 1T[W=%6.1f C=%6.1f] 8T[W=%6.1f C=%6.1f ns/v | %5.2f ns/qv | %5.1f GB/s]\n",
        row.lattice.c_str(), row.solver.c_str(), row.D, row.B, row.M, row.bytes_per_vec,
        row.warm_1t_ns_vec, row.cold_1t_ns_vec, row.warm_8t_ns_vec, row.cold_8t_ns_vec,
        row.cold_8t_ns_qvec, row.cold_8t_gb_s);
    std::fflush(stdout);
    return row;
}

inline int run_shootout_d768(
    uint8_t* flush_buf, size_t flush_bytes, volatile uint64_t& sink,
    std::vector<BenchRow>& out_rows)
{
    std::printf("=== 2. PRELIMINARY D=768 SHOOTOUT (M in {1, 16}, 1T & 8T, ALL 3 LEECH24 SOLVERS) ===\n");
    // Baselines + E8 + BW16 at D=768 for M=1 and M=16
    auto run_m = [&]<int M>() {
        out_rows.push_back(bench_entry<5, 0, false, M>("FP32-Dense", "AVX512",      768, 32.0, true, flush_buf, flush_bytes, sink));
        out_rows.push_back(bench_entry<4, 0, false, M>("FP16-Dense", "F16C-AVX512", 768, 16.0, true, flush_buf, flush_bytes, sink));
        out_rows.push_back(bench_entry<0, 3, false, M>("Z^D-3b",     "Bitplane",    768,  3.0, true, flush_buf, flush_bytes, sink));
        out_rows.push_back(bench_entry<0, 4, false, M>("Z^D-4b",     "Bitplane",    768,  4.0, true, flush_buf, flush_bytes, sink));
        out_rows.push_back(bench_entry<1, 2, true,  M>("HNV-E8",     "E8_V4",       768,  2.5, true, flush_buf, flush_bytes, sink));
        out_rows.push_back(bench_entry<1, 3, false, M>("NV-E8",      "E8_V4",       768,  3.0, true, flush_buf, flush_bytes, sink));
        out_rows.push_back(bench_entry<1, 3, true,  M>("HNV-E8",     "E8_V4",       768,  3.5, true, flush_buf, flush_bytes, sink));
        out_rows.push_back(bench_entry<2, 2, true,  M>("HNV-BW16",   "BW16_V4",     768,  2.5, true, flush_buf, flush_bytes, sink));
        out_rows.push_back(bench_entry<2, 3, false, M>("NV-BW16",    "BW16_V4",     768,  3.0, true, flush_buf, flush_bytes, sink));
        out_rows.push_back(bench_entry<2, 3, true,  M>("HNV-BW16",   "BW16_V4",     768,  3.5, true, flush_buf, flush_bytes, sink));
    };
    run_m.template operator()<1>();
    run_m.template operator()<16>();

    // Leech24 3-way shootout across B in {2.5, 3.0, 3.5} for M=1 and M=16
    double score_sum[NUM_L24_SOLVERS] = {0.0, 0.0, 0.0};
    auto run_l24_solver = [&]<int SID>() {
        auto r25_1  = bench_entry<3, 2, true,  1,  SID>("HNV-Leech24", L24_SOLVER_NAMES[SID], 768, 2.5, true, flush_buf, flush_bytes, sink);
        auto r30_1  = bench_entry<3, 3, false, 1,  SID>("NV-Leech24",  L24_SOLVER_NAMES[SID], 768, 3.0, true, flush_buf, flush_bytes, sink);
        auto r35_1  = bench_entry<3, 3, true,  1,  SID>("HNV-Leech24", L24_SOLVER_NAMES[SID], 768, 3.5, true, flush_buf, flush_bytes, sink);
        auto r25_16 = bench_entry<3, 2, true,  16, SID>("HNV-Leech24", L24_SOLVER_NAMES[SID], 768, 2.5, true, flush_buf, flush_bytes, sink);
        auto r30_16 = bench_entry<3, 3, false, 16, SID>("NV-Leech24",  L24_SOLVER_NAMES[SID], 768, 3.0, true, flush_buf, flush_bytes, sink);
        auto r35_16 = bench_entry<3, 3, true,  16, SID>("HNV-Leech24", L24_SOLVER_NAMES[SID], 768, 3.5, true, flush_buf, flush_bytes, sink);
        out_rows.push_back(r25_1);  out_rows.push_back(r30_1);  out_rows.push_back(r35_1);
        out_rows.push_back(r25_16); out_rows.push_back(r30_16); out_rows.push_back(r35_16);
        score_sum[SID] = r25_1.cold_8t_ns_vec + r30_1.cold_8t_ns_vec + r35_1.cold_8t_ns_vec;
    };
    run_l24_solver.template operator()<0>();
    run_l24_solver.template operator()<1>();
    run_l24_solver.template operator()<2>();

    int best_sid = 0;
    for (int s = 1; s < NUM_L24_SOLVERS; ++s) {
        if (score_sum[s] < score_sum[best_sid]) best_sid = s;
    }
    std::printf("\n  >>> LEECH24 SHOOTOUT WINNER (D=768 M=1 8T Cold sum): %s (avg %.1f ns/vec vs %.1f, %.1f)\n\n",
        L24_SOLVER_NAMES[best_sid], score_sum[best_sid] / 3.0,
        score_sum[(best_sid + 1) % 3] / 3.0, score_sum[(best_sid + 2) % 3] / 3.0);
    std::fflush(stdout);
    return best_sid;
}

template <int M, int L24_SOLVER>
void run_full_suite_for_m(
    int D, uint8_t* flush_buf, size_t flush_bytes, volatile uint64_t& sink,
    std::vector<BenchRow>& rows)
{
    rows.push_back(bench_entry<5, 0, false, M>("FP32-Dense", "AVX512",      D, 32.0, false, flush_buf, flush_bytes, sink));
    rows.push_back(bench_entry<4, 0, false, M>("FP16-Dense", "F16C-AVX512", D, 16.0, false, flush_buf, flush_bytes, sink));
    rows.push_back(bench_entry<0, 3, false, M>("Z^D-3b",     "Bitplane",    D,  3.0, false, flush_buf, flush_bytes, sink));
    rows.push_back(bench_entry<0, 4, false, M>("Z^D-4b",     "Bitplane",    D,  4.0, false, flush_buf, flush_bytes, sink));
    rows.push_back(bench_entry<1, 2, true,  M>("HNV-E8",     "E8_V4",       D,  2.5, false, flush_buf, flush_bytes, sink));
    rows.push_back(bench_entry<1, 3, false, M>("NV-E8",      "E8_V4",       D,  3.0, false, flush_buf, flush_bytes, sink));
    rows.push_back(bench_entry<1, 3, true,  M>("HNV-E8",     "E8_V4",       D,  3.5, false, flush_buf, flush_bytes, sink));
    rows.push_back(bench_entry<2, 2, true,  M>("HNV-BW16",   "BW16_V4",     D,  2.5, false, flush_buf, flush_bytes, sink));
    rows.push_back(bench_entry<2, 3, false, M>("NV-BW16",    "BW16_V4",     D,  3.0, false, flush_buf, flush_bytes, sink));
    rows.push_back(bench_entry<2, 3, true,  M>("HNV-BW16",   "BW16_V4",     D,  3.5, false, flush_buf, flush_bytes, sink));
    rows.push_back(bench_entry<3, 2, true,  M, L24_SOLVER>("HNV-Leech24", L24_SOLVER_NAMES[L24_SOLVER], D, 2.5, false, flush_buf, flush_bytes, sink));
    rows.push_back(bench_entry<3, 3, false, M, L24_SOLVER>("NV-Leech24",  L24_SOLVER_NAMES[L24_SOLVER], D, 3.0, false, flush_buf, flush_bytes, sink));
    rows.push_back(bench_entry<3, 3, true,  M, L24_SOLVER>("HNV-Leech24", L24_SOLVER_NAMES[L24_SOLVER], D, 3.5, false, flush_buf, flush_bytes, sink));
}

inline void write_json_results(
    const std::string& out_path,
    const VerifySummary& vs,
    int win_l24_solver,
    const std::vector<BenchRow>& shootout_rows,
    const std::vector<BenchRow>& bench_rows)
{
#ifdef _MSC_VER
    const char* compiler_tag = "MSVC-2022";
#elif defined(__clang__)
    const char* compiler_tag = "Clang-18.1";
#else
    const char* compiler_tag = "GCC";
#endif
    auto emit_rows = [](std::ofstream& ofs, const std::vector<BenchRow>& rows) {
        ofs << "[\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& r = rows[i];
            ofs << "    {\"lattice\":\"" << r.lattice
                << "\",\"solver\":\"" << r.solver
                << "\",\"D\":" << r.D
                << ",\"B\":" << std::fixed << std::setprecision(1) << r.B
                << ",\"M\":" << r.M
                << ",\"bytes_per_vec\":" << r.bytes_per_vec
                << std::setprecision(3)
                << ",\"warm_1t_ns_vec\":" << r.warm_1t_ns_vec
                << ",\"cold_1t_ns_vec\":" << r.cold_1t_ns_vec
                << ",\"warm_8t_ns_vec\":" << r.warm_8t_ns_vec
                << ",\"cold_8t_ns_vec\":" << r.cold_8t_ns_vec
                << ",\"cold_8t_ns_qvec\":" << r.cold_8t_ns_qvec
                << ",\"cold_8t_gb_s\":" << r.cold_8t_gb_s
                << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        ofs << "  ]";
    };

    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs) {
        std::fprintf(stderr, "ERROR: Failed to open output JSON path: %s\n", out_path.c_str());
        std::exit(1);
    }
    ofs << "{\n";
    ofs << "  \"metadata\": {\n";
    ofs << "    \"version\": \"cpu_avx512_v4\",\n";
    ofs << "    \"cpu\": \"AMD Ryzen 7 9800X3D (Zen 5 AVX-512+GFNI+VBMI, 96 MiB L3 V-Cache)\",\n";
    ofs << "    \"compiler\": \"" << compiler_tag << "\",\n";
    ofs << "    \"wire_format_compatible_v3\": true,\n";
    ofs << "    \"l3_flush_mib\": 192,\n";
    ofs << "    \"winning_leech24_solver\": \"" << L24_SOLVER_NAMES[win_l24_solver] << "\"\n";
    ofs << "  },\n";
    ofs << "  \"verification\": {\n";
    ofs << "    \"all_passed\": " << (vs.all_passed ? "true" : "false") << ",\n";
    ofs << "    \"e8_random_blocks\": " << vs.e8_rand << ",\n";
    ofs << "    \"e8_adversarial_blocks\": " << vs.e8_adv << ",\n";
    ofs << "    \"e8_mismatches\": " << vs.e8_mismatch << ",\n";
    ofs << "    \"bw16_random_blocks\": " << vs.bw16_rand << ",\n";
    ofs << "    \"bw16_adversarial_blocks\": " << vs.bw16_adv << ",\n";
    ofs << "    \"bw16_mismatches\": " << vs.bw16_mismatch << ",\n";
    ofs << "    \"leech24_random_blocks\": " << vs.l24_rand << ",\n";
    ofs << "    \"leech24_adversarial_blocks\": " << vs.l24_adv << ",\n";
    ofs << "    \"leech24_suboptimal_errors\": [" << vs.l24_subopt[0] << ", " << vs.l24_subopt[1] << ", " << vs.l24_subopt[2] << "],\n";
    ofs << "    \"leech24_hnf_failures\": [" << vs.l24_hnf_fail[0] << ", " << vs.l24_hnf_fail[1] << ", " << vs.l24_hnf_fail[2] << "],\n";
    ofs << "    \"leech24_boundary_ties\": [" << vs.l24_ties[0] << ", " << vs.l24_ties[1] << ", " << vs.l24_ties[2] << "],\n";
    ofs << "    \"max_l1_rel_err\": " << std::scientific << std::setprecision(6) << vs.max_l1_rel_err << "\n";
    ofs << "  },\n";
    ofs << "  \"shootout_d768\": ";
    emit_rows(ofs, shootout_rows);
    ofs << ",\n";
    ofs << "  \"benchmarks\": ";
    emit_rows(ofs, bench_rows);
    ofs << "\n}\n";
    ofs.close();
}

} // namespace

int main(int argc, char** argv) {
    bool verify_only = false;
    bool shootout_only = false;
    bool skip_verify = false;
    int forced_solver = -1;
    std::string out_path = "benchmarks/nested_voronoi/cpu_avx512_v4_results.json";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--verify-only") verify_only = true;
        else if (arg == "--shootout-only") shootout_only = true;
        else if (arg == "--skip-verify") skip_verify = true;
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (arg == "--solver" && i + 1 < argc) forced_solver = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "Usage: %s [--verify-only] [--shootout-only] [--skip-verify] [--solver 0|1|2] [--out <path>]\n", argv[0]);
            return 1;
        }
    }

    VerifySummary vs;
    if (!skip_verify) {
        vs = run_verify_all();
    }
    if (verify_only) return 0;

    const size_t flush_bytes = 192ull * 1024 * 1024;
    uint8_t* flush_buf = static_cast<uint8_t*>(aligned_alloc64(flush_bytes));
    std::memset(flush_buf, 0x5A, flush_bytes);
    volatile uint64_t sink = 0;

    std::vector<BenchRow> shootout_rows;
    int win_solver = run_shootout_d768(flush_buf, flush_bytes, sink, shootout_rows);
    if (forced_solver >= 0 && forced_solver < NUM_L24_SOLVERS) win_solver = forced_solver;

    std::vector<BenchRow> bench_rows;
    if (!shootout_only) {
        std::printf("=== 3. FULL RYZEN 7 9800X3D V4 BENCHMARK (D in {768, 1536, 3072}, M in {1, 8, 16}, Warm/Cold 192 MiB L3 Flush, 1T & 8T) ===\n");
        auto dispatch_solver = [&]<int SID>() {
            for (int D : {768, 1536, 3072}) {
                run_full_suite_for_m<1,  SID>(D, flush_buf, flush_bytes, sink, bench_rows);
                run_full_suite_for_m<8,  SID>(D, flush_buf, flush_bytes, sink, bench_rows);
                run_full_suite_for_m<16, SID>(D, flush_buf, flush_bytes, sink, bench_rows);
            }
        };
        if (win_solver == 0)      dispatch_solver.template operator()<0>();
        else if (win_solver == 1) dispatch_solver.template operator()<1>();
        else                      dispatch_solver.template operator()<2>();

        write_json_results(out_path, vs, win_solver, shootout_rows, bench_rows);
        std::printf("\nSaved V4 AVX-512 benchmark JSON to %s (sink=%llu)\n",
            out_path.c_str(), static_cast<unsigned long long>(sink));
    } else {
        std::printf("Shootout-only complete (winning solver=%s, sink=%llu)\n",
            L24_SOLVER_NAMES[win_solver], static_cast<unsigned long long>(sink));
    }

    aligned_free64(flush_buf);
    return 0;
}
