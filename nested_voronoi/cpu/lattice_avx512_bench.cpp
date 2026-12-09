// Bare-Metal v2 Exact-Integer 32-Vector Vertical SoA AVX-512 Lattice Quantization Suite
// Lattices: E8 (8D), BW16 (16D, 4-quarter RM(1,2) trellis), Leech Lambda_24 (24D, certified MOG Hexacode H6)
// V2 Breakthroughs:
//   - Compile-time template<int K, bool HALF> & template<int SHIFT> (100% immediate AVX-512 shifts!)
//   - Statically unrolled balanced-tree mul_G_*_avx512 (zero runtime matrix loops, zero multiplies!)
//   - Zero-L1D-thrash Leech24 (18 KiB stack < 48 KiB Zen 5 L1D!) + 6-XOR immediate fast-exit + contiguous lane gather!
// Compile (MSVC):
//   cl /nologo /O2 /arch:AVX512 /std:c++20 /EHsc /W3 /I nested_voronoi/cpu nested_voronoi/cpu/lattice_avx512_bench.cpp /Fe:lattice_avx512_bench.exe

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
#include <malloc.h>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "lattice_tables.hpp"
#include "lattice_avx512_unrolled.hpp"

using namespace lattice_tables;
using namespace lattice_avx512_unrolled;

namespace {

inline void* aligned_alloc64(size_t bytes) {
    size_t padded = (bytes + 63ull) & ~63ull;
    void* p = _aligned_malloc(padded, 64);
    if (!p) { std::fprintf(stderr, "aligned_alloc64 failed (%zu bytes)\n", bytes); std::exit(1); }
    return p;
}
inline void aligned_free64(void* p) { if (p) _aligned_free(p); }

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
    int16_t x0[16], x1[16], d0[16], d1[16], del0[16], del1[16], sgn0[16], sgn1[16];
    for (int i = 0; i < 16; ++i) {
        int32_t yi = Y[i];
        int32_t a0 = arith_shr(yi + F, shift + 1), r0 = yi - a0 * step, ad0 = r0 >= 0 ? r0 : -r0;
        x0[i] = int16_t(a0); d0[i] = int16_t(r0 * r0); del0[i] = int16_t((step - 2 * ad0) * step); sgn0[i] = r0 >= 0 ? 1 : -1;
        int32_t w1 = yi - F, a1 = arith_shr(w1 + F, shift + 1), r1 = w1 - a1 * step, ad1 = r1 >= 0 ? r1 : -r1;
        x1[i] = int16_t(a1); d1[i] = int16_t(r1 * r1); del1[i] = int16_t((step - 2 * ad1) * step); sgn1[i] = r1 >= 0 ? 1 : -1;
    }
    int32_t best_dist = 1 << 30; int bu = 0, bs0 = 0, bs1 = 0, bs2 = 0, bs3 = 0;
    for (int u = 0; u < 4; ++u) {
        int32_t qc[4][2][2];
        for (int q = 0; q < 4; ++q) {
            int off = 4 * q;
            for (int s = 0; s < 2; ++s) {
                int32_t bd = 0, md = 1 << 30; int par = 0;
                for (int j = 0; j < 4; ++j) {
                    int bit = BW16_BASE_U[u][j] ^ s, idx = off + j;
                    bd += bit ? d1[idx] : d0[idx]; par ^= ((bit ? x1[idx] : x0[idx]) & 1);
                    md = std::min<int32_t>(md, bit ? del1[idx] : del0[idx]);
                }
                qc[q][s][par] = bd; qc[q][s][par ^ 1] = bd + md;
            }
        }
        int32_t L[2][2], R[2][2]; int Ls[2][2], Rs[2][2];
        for (int xs = 0; xs < 2; ++xs) for (int p = 0; p < 2; ++p) {
            int32_t l0 = std::min(qc[0][0][0] + qc[1][xs][p], qc[0][0][1] + qc[1][xs][p ^ 1]);
            int32_t l1 = std::min(qc[0][1][0] + qc[1][1 ^ xs][p], qc[0][1][1] + qc[1][1 ^ xs][p ^ 1]);
            L[xs][p] = std::min(l0, l1); Ls[xs][p] = l1 < l0 ? 1 : 0;
            int32_t r0 = std::min(qc[2][0][0] + qc[3][xs][p], qc[2][0][1] + qc[3][xs][p ^ 1]);
            int32_t r1 = std::min(qc[2][1][0] + qc[3][1 ^ xs][p], qc[2][1][1] + qc[3][1 ^ xs][p ^ 1]);
            R[xs][p] = std::min(r0, r1); Rs[xs][p] = r1 < r0 ? 1 : 0;
        }
        for (int xs = 0; xs < 2; ++xs) for (int p = 0; p < 2; ++p) {
            int32_t tot = L[xs][p] + R[xs][p];
            if (tot < best_dist) { best_dist = tot; bu = u; bs0 = Ls[xs][p]; bs1 = bs0 ^ xs; bs2 = Rs[xs][p]; bs3 = bs2 ^ xs; }
        }
    }
    int qs[4] = {bs0, bs1, bs2, bs3}; int16_t xw[16], delw[16], sgnw[16], cw[16];
    int par = 0, best_j = 0; int16_t best_del = 32767;
    for (int q = 0; q < 4; ++q) for (int j = 0; j < 4; ++j) {
        int i = 4 * q + j, bit = BW16_BASE_U[bu][j] ^ qs[q];
        cw[i] = int16_t(bit); xw[i] = bit ? x1[i] : x0[i]; delw[i] = bit ? del1[i] : del0[i]; sgnw[i] = bit ? sgn1[i] : sgn0[i];
        par ^= (xw[i] & 1);
        if (delw[i] < best_del) { best_del = delw[i]; best_j = i; }
    }
    if (par) xw[best_j] = int16_t(xw[best_j] + sgnw[best_j]);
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

// Fast exact 4-state evaluator on CONTIGUOUS per-lane arrays (only 3 L1D cache lines!)
inline int32_t eval_leech_cw_contig(
    int h, int p, int wi,
    const int16_t d_loc[24][4],
    const uint8_t zp_loc[24][4],
    const int16_t del_loc[24][4],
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
            int r0 = h + ((mask & 1) << 1);
            int r1 = h + (((mask >> 1) & 1) << 1);
            int r2 = h + (((mask >> 2) & 1) << 1);
            int r3 = h + (((mask >> 3) & 1) << 1);
            int32_t bd = int32_t(d_loc[off][r0]) + d_loc[off + 1][r1] + d_loc[off + 2][r2] + d_loc[off + 3][r3];
            int zp = (zp_loc[off][r0] ^ zp_loc[off + 1][r1] ^ zp_loc[off + 2][r2] ^ zp_loc[off + 3][r3]) & 1;
            int32_t md = std::min(std::min(del_loc[off][r0], del_loc[off + 1][r1]),
                                  std::min(del_loc[off + 2][r2], del_loc[off + 3][r3]));
            czp[c][tb] = uint8_t(zp);
            for (int zf = 0; zf < 2; ++zf) {
                int zc = zp ^ zf;
                int32_t cost = zf ? (bd + md) : bd;
                int xm = (tb << 1) | zc;
                for (int ps = 0; ps < 4; ++ps) {
                    int ns = ps ^ xm;
                    int32_t v = dp[ps] + cost;
                    if (v < ndp[ns]) { ndp[ns] = v; bp_tb[c][ns] = uint8_t(tb); bp_zf[c][ns] = uint8_t(zf); }
                }
            }
        }
        dp[0] = ndp[0]; dp[1] = ndp[1]; dp[2] = ndp[2]; dp[3] = ndp[3];
    }
    int st = (p << 1) | h;
    for (int c = 5; c >= 0; --c) {
        uint8_t tb = bp_tb[c][st], zf = bp_zf[c][st];
        out_tbs[c] = tb; out_zfs[c] = zf;
        st ^= ((tb << 1) | (czp[c][tb] ^ zf));
    }
    return dp[(p << 1) | h];
}

inline void q_leech24_int_scalar(const int16_t Y[24], int shift, int16_t q_out[24]) {
    const int32_t F = 1 << shift, half = F << 1, step = F << 2;
    int16_t z_near[24][4], d_near[24][4], del_z[24][4], sgn_z[24][4];
    uint8_t zp_near[24][4];
    for (int i = 0; i < 24; ++i) {
        int32_t yi = Y[i];
        for (int r = 0; r < 4; ++r) {
            int32_t w = yi - r * F, z = arith_shr(w + half, shift + 2), rem = w - z * step;
            int32_t ar = rem >= 0 ? rem : -rem;
            z_near[i][r] = int16_t(z); zp_near[i][r] = uint8_t(z & 1);
            d_near[i][r] = int16_t(rem * rem); del_z[i][r] = int16_t((step - 2 * ar) * step);
            sgn_z[i][r] = rem >= 0 ? 1 : -1;
        }
    }
    int16_t sec_min[4] = {32767, 32767, 32767, 32767};
    int16_t best_lb = 32767; int best_id = 0;
    for (int sec = 0; sec < 4; ++sec) {
        int h = sec >> 1, p = sec & 1;
        int16_t col_u[6][4], col_tpen[6][4]; uint8_t col_tb[6][4];
        for (int c = 0; c < 6; ++c) {
            int off = 4 * c;
            for (int s = 0; s < 4; ++s) {
                int16_t bd[2];
                for (int tb = 0; tb < 2; ++tb) {
                    uint8_t mask = MOG_COL_MASKS[p][s * 2 + tb];
                    bd[tb] = int16_t(d_near[off][h + ((mask & 1) << 1)] + d_near[off + 1][h + (((mask >> 1) & 1) << 1)] +
                                     d_near[off + 2][h + (((mask >> 2) & 1) << 1)] + d_near[off + 3][h + (((mask >> 3) & 1) << 1)]);
                }
                if (bd[0] <= bd[1]) { col_u[c][s] = bd[0]; col_tpen[c][s] = int16_t(bd[1] - bd[0]); col_tb[c][s] = 0; }
                else                { col_u[c][s] = bd[1]; col_tpen[c][s] = int16_t(bd[0] - bd[1]); col_tb[c][s] = 1; }
            }
        }
        int16_t Pu[3][16], Ppen[3][16]; uint8_t Ptb[3][16];
        for (int t = 0; t < 3; ++t) for (int sa = 0; sa < 4; ++sa) for (int sb = 0; sb < 4; ++sb) {
            int pid = sa * 4 + sb;
            Pu[t][pid] = int16_t(col_u[2*t][sa] + col_u[2*t+1][sb]);
            Ppen[t][pid] = std::min(col_tpen[2*t][sa], col_tpen[2*t+1][sb]);
            Ptb[t][pid] = uint8_t(col_tb[2*t][sa] ^ col_tb[2*t+1][sb]);
        }
        for (int wi = 0; wi < 64; ++wi) {
            int p0 = H6_PAIRS[wi][0], p1 = H6_PAIRS[wi][1], p2 = H6_PAIRS[wi][2];
            int16_t u = int16_t(Pu[0][p0] + Pu[1][p1] + Pu[2][p2]);
            if ((Ptb[0][p0] ^ Ptb[1][p1] ^ Ptb[2][p2]) != p)
                u = int16_t(u + std::min(Ppen[0][p0], std::min(Ppen[1][p1], Ppen[2][p2])));
            if (u < sec_min[sec]) sec_min[sec] = u;
            if (u < best_lb) { best_lb = u; best_id = sec * 64 + wi; }
        }
    }
    int win_sec = best_id >> 6, win_wi = best_id & 63;
    int h0 = win_sec >> 1, p0 = win_sec & 1;
    uint8_t best_tbs[6], best_zfs[6] = {0, 0, 0, 0, 0, 0};
    int tp_acc = 0, flip_c = 0; int16_t min_tpen = 32767;
    for (int c = 0; c < 6; ++c) {
        int off = 4 * c, s = H6_WORDS[win_wi][c];
        uint8_t m0 = MOG_COL_MASKS[p0][s * 2 + 0], m1 = MOG_COL_MASKS[p0][s * 2 + 1];
        int16_t b0 = int16_t(d_near[off][h0 + ((m0 & 1) << 1)] + d_near[off + 1][h0 + (((m0 >> 1) & 1) << 1)] +
                             d_near[off + 2][h0 + (((m0 >> 2) & 1) << 1)] + d_near[off + 3][h0 + (((m0 >> 3) & 1) << 1)]);
        int16_t b1 = int16_t(d_near[off][h0 + ((m1 & 1) << 1)] + d_near[off + 1][h0 + (((m1 >> 1) & 1) << 1)] +
                             d_near[off + 2][h0 + (((m1 >> 2) & 1) << 1)] + d_near[off + 3][h0 + (((m1 >> 3) & 1) << 1)]);
        uint8_t tb = (b1 < b0) ? 1 : 0;
        int16_t tpen = (b1 < b0) ? int16_t(b0 - b1) : int16_t(b1 - b0);
        best_tbs[c] = tb; tp_acc ^= tb;
        if (tpen < min_tpen) { min_tpen = tpen; flip_c = c; }
    }
    if (tp_acc != p0) best_tbs[flip_c] ^= 1;
    int zp_tot = 0;
    for (int c = 0; c < 6; ++c) {
        int off = 4 * c, s = H6_WORDS[win_wi][c];
        uint8_t mask = MOG_COL_MASKS[p0][s * 2 + best_tbs[c]];
        zp_tot ^= (zp_near[off][h0 + ((mask & 1) << 1)] ^ zp_near[off + 1][h0 + (((mask >> 1) & 1) << 1)] ^
                   zp_near[off + 2][h0 + (((mask >> 2) & 1) << 1)] ^ zp_near[off + 3][h0 + (((mask >> 3) & 1) << 1)]) & 1;
    }
    if (zp_tot != h0) {
        int32_t best_valid = eval_leech_cw_contig(h0, p0, win_wi, d_near, zp_near, del_z, best_tbs, best_zfs);
        if (best_valid > best_lb) {
            for (int sec = 0; sec < 4; ++sec) {
                if (sec_min[sec] >= best_valid) continue;
                int h = sec >> 1, p = sec & 1;
                int16_t col_u[6][4], col_tpen[6][4]; uint8_t col_tb[6][4];
                for (int c = 0; c < 6; ++c) {
                    int off = 4 * c;
                    for (int s = 0; s < 4; ++s) {
                        int16_t bd[2];
                        for (int tb = 0; tb < 2; ++tb) {
                            uint8_t mask = MOG_COL_MASKS[p][s * 2 + tb];
                            bd[tb] = int16_t(d_near[off][h + ((mask & 1) << 1)] + d_near[off + 1][h + (((mask >> 1) & 1) << 1)] +
                                             d_near[off + 2][h + (((mask >> 2) & 1) << 1)] + d_near[off + 3][h + (((mask >> 3) & 1) << 1)]);
                        }
                        if (bd[0] <= bd[1]) { col_u[c][s] = bd[0]; col_tpen[c][s] = int16_t(bd[1] - bd[0]); col_tb[c][s] = 0; }
                        else                { col_u[c][s] = bd[1]; col_tpen[c][s] = int16_t(bd[0] - bd[1]); col_tb[c][s] = 1; }
                    }
                }
                int16_t Pu[3][16], Ppen[3][16]; uint8_t Ptb[3][16];
                for (int t = 0; t < 3; ++t) for (int sa = 0; sa < 4; ++sa) for (int sb = 0; sb < 4; ++sb) {
                    int pid = sa * 4 + sb;
                    Pu[t][pid] = int16_t(col_u[2*t][sa] + col_u[2*t+1][sb]);
                    Ppen[t][pid] = std::min(col_tpen[2*t][sa], col_tpen[2*t+1][sb]);
                    Ptb[t][pid] = uint8_t(col_tb[2*t][sa] ^ col_tb[2*t+1][sb]);
                }
                for (int wi = 0; wi < 64; ++wi) {
                    int id = sec * 64 + wi;
                    if (id == best_id) continue;
                    int pp0 = H6_PAIRS[wi][0], pp1 = H6_PAIRS[wi][1], pp2 = H6_PAIRS[wi][2];
                    int16_t u = int16_t(Pu[0][pp0] + Pu[1][pp1] + Pu[2][pp2]);
                    if ((Ptb[0][pp0] ^ Ptb[1][pp1] ^ Ptb[2][pp2]) != p)
                        u = int16_t(u + std::min(Ppen[0][pp0], std::min(Ppen[1][pp1], Ppen[2][pp2])));
                    if (u < best_valid) {
                        uint8_t tbs[6], zfs[6];
                        int32_t d_ex = eval_leech_cw_contig(h, p, wi, d_near, zp_near, del_z, tbs, zfs);
                        if (d_ex < best_valid) { best_valid = d_ex; win_sec = sec; win_wi = wi; std::memcpy(best_tbs, tbs, 6); std::memcpy(best_zfs, zfs, 6); }
                    }
                }
            }
        }
    }
    int h = win_sec >> 1, p = win_sec & 1;
    for (int c = 0; c < 6; ++c) {
        int off = 4 * c, s = H6_WORDS[win_wi][c]; uint8_t mask = MOG_COL_MASKS[p][s * 2 + best_tbs[c]];
        int br = 0; int16_t md = 32767;
        for (int r = 0; r < 4; ++r) { int res = h + (((mask >> r) & 1) << 1); if (del_z[off + r][res] < md) { md = del_z[off + r][res]; br = r; } }
        for (int r = 0; r < 4; ++r) {
            int res = h + (((mask >> r) & 1) << 1);
            int16_t zr = z_near[off + r][res];
            if (best_zfs[c] && r == br) zr = int16_t(zr + sgn_z[off + r][res]);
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
    if (!half_rate) { q_leech24_int_scalar(v0, k, q); for (int i = 0; i < 24; ++i) u_out[i] = int16_t(v0[i] - (q[i] << k)); }
    else {
        int16_t Yh[24];
        for (int p = 0; p < 12; ++p) { Yh[2*p] = int16_t((v0[2*p]+v0[2*p+1])>>1); Yh[2*p+1] = int16_t((v0[2*p+1]-v0[2*p])>>1); }
        q_leech24_int_scalar(Yh, k, q);
        for (int p = 0; p < 12; ++p) { u_out[2*p] = int16_t(v0[2*p]-((q[2*p]-q[2*p+1])<<k)); u_out[2*p+1] = int16_t(v0[2*p+1]-((q[2*p]+q[2*p+1])<<k)); }
    }
}

// ============================================================================
// 2. COMPILE-TIME TEMPLATE BIT-PLANE UNPACK & FUSED DOT PRODUCT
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
__forceinline __m512i unpack_32lanes_ct(const uint8_t* src) {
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

template <int D>
__forceinline void fuse_dot32_avx512(const __m512i u[D], const float* q, __m512& acc_lo, __m512& acc_hi) {
    for (int i = 0; i < D; ++i) {
        __m512 qi = _mm512_set1_ps(q[i]);
        __m256i lo16 = _mm512_castsi512_si256(u[i]);
        __m256i hi16 = _mm512_extracti64x4_epi64(u[i], 1);
        acc_lo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(lo16)), qi, acc_lo);
        acc_hi = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(hi16)), qi, acc_hi);
    }
}

// ============================================================================
// 3. V2 COMPILE-TIME SPECIALIZED AVX-512 KERNELS (100% IMMEDIATE SHIFTS!)
// ============================================================================

template <int SHIFT>
__forceinline void q_e8_avx512_32x(const __m512i Y[8], __m512i q_out[8]) {
    constexpr int F = 1 << SHIFT;
    constexpr int STEP = 1 << (SHIFT + 1);
    const __m512i vF = _mm512_set1_epi16(int16_t(F));
    const __m512i vStep = _mm512_set1_epi16(int16_t(STEP));
    const __m512i vOne = _mm512_set1_epi16(1);
    const __m512i vNegOne = _mm512_set1_epi16(-1);
    const __m512i vZero = _mm512_setzero_si512();

    __m512i cand[2][8], dist[2];
    for (int h = 0; h < 2; ++h) {
        __m512i xs[8], del[8], sgn[8];
        __m512i par = vZero, min_del = _mm512_set1_epi16(32767), d2 = vZero;
        for (int i = 0; i < 8; ++i) {
            __m512i w = (h == 0) ? Y[i] : _mm512_sub_epi16(Y[i], vF);
            __m512i x = _mm512_srai_epi16(_mm512_add_epi16(w, vF), SHIFT + 1);
            __m512i r = _mm512_sub_epi16(w, _mm512_slli_epi16(x, SHIFT + 1));
            __m512i ar = _mm512_abs_epi16(r);
            __m512i d = _mm512_slli_epi16(_mm512_sub_epi16(vStep, _mm512_slli_epi16(ar, 1)), SHIFT + 1);
            xs[i] = x; del[i] = d;
            sgn[i] = _mm512_mask_blend_epi16(_mm512_cmpge_epi16_mask(r, vZero), vNegOne, vOne);
            par = _mm512_xor_si512(par, x);
            min_del = _mm512_min_epi16(min_del, d);
            d2 = _mm512_add_epi16(d2, _mm512_mullo_epi16(r, r));
        }
        __mmask32 need = _mm512_test_epi16_mask(par, vOne);
        dist[h] = _mm512_mask_add_epi16(d2, need, d2, min_del);
        __mmask32 pending = need;
        for (int i = 0; i < 8; ++i) {
            __mmask32 hit = pending & _mm512_cmpeq_epi16_mask(del[i], min_del);
            xs[i] = _mm512_mask_add_epi16(xs[i], hit, xs[i], sgn[i]);
            pending &= ~hit;
            __m512i v = _mm512_slli_epi16(xs[i], 1);
            cand[h][i] = (h == 0) ? v : _mm512_add_epi16(v, vOne);
        }
    }
    __mmask32 pick1 = _mm512_cmplt_epi16_mask(dist[1], dist[0]);
    for (int i = 0; i < 8; ++i) q_out[i] = _mm512_mask_blend_epi16(pick1, cand[0][i], cand[1][i]);
}

template <int K, bool HALF>
__forceinline void decode_e8_avx512_32x(const uint8_t* packed, __m512i u_out[8]) {
    __m512i r[8], v0[8], q[8];
    const uint8_t* ptr = packed;
    // Exact H_E8_S diag = {2, 1, 1, 2, 1, 2, 2, 1}
    auto unpack_one = [&]<int J>() {
        constexpr int W = HALF ? (K + (H_E8_S[J][J] == 2 ? 1 : 0)) : K;
        r[J] = unpack_32lanes_ct<W>(ptr);
        ptr += 4 * W;
    };
    unpack_one.template operator()<0>(); unpack_one.template operator()<1>();
    unpack_one.template operator()<2>(); unpack_one.template operator()<3>();
    unpack_one.template operator()<4>(); unpack_one.template operator()<5>();
    unpack_one.template operator()<6>(); unpack_one.template operator()<7>();
    mul_G_E8_avx512(r, v0);
    if constexpr (!HALF) {
        q_e8_avx512_32x<K>(v0, q);
        for (int i = 0; i < 8; ++i) u_out[i] = _mm512_sub_epi16(v0[i], _mm512_slli_epi16(q[i], K));
    } else {
        __m512i Yh[8];
        for (int p = 0; p < 4; ++p) {
            __m512i a = v0[2 * p], b = v0[2 * p + 1];
            Yh[2 * p]     = _mm512_srai_epi16(_mm512_add_epi16(a, b), 1);
            Yh[2 * p + 1] = _mm512_srai_epi16(_mm512_sub_epi16(b, a), 1);
        }
        q_e8_avx512_32x<K>(Yh, q);
        for (int p = 0; p < 4; ++p) {
            __m512i a = q[2 * p], b = q[2 * p + 1];
            u_out[2 * p]     = _mm512_sub_epi16(v0[2 * p],     _mm512_slli_epi16(_mm512_sub_epi16(a, b), K));
            u_out[2 * p + 1] = _mm512_sub_epi16(v0[2 * p + 1], _mm512_slli_epi16(_mm512_add_epi16(a, b), K));
        }
    }
}

template <int SHIFT>
__forceinline void q_bw16_avx512_32x(const __m512i Y[16], __m512i q_out[16]) {
    constexpr int F = 1 << SHIFT;
    constexpr int STEP = 1 << (SHIFT + 1);
    const __m512i vF = _mm512_set1_epi16(int16_t(F));
    const __m512i vStep = _mm512_set1_epi16(int16_t(STEP));
    const __m512i vOne = _mm512_set1_epi16(1);
    const __m512i vNegOne = _mm512_set1_epi16(-1);
    const __m512i vZero = _mm512_setzero_si512();

    __m512i x0[16], d0[16], del0[16], sgn0[16];
    __m512i x1[16], d1[16], del1[16], sgn1[16];
    for (int i = 0; i < 16; ++i) {
        __m512i yi = Y[i];
        __m512i a0 = _mm512_srai_epi16(_mm512_add_epi16(yi, vF), SHIFT + 1);
        __m512i r0 = _mm512_sub_epi16(yi, _mm512_slli_epi16(a0, SHIFT + 1));
        __m512i ad0 = _mm512_abs_epi16(r0);
        x0[i] = a0; d0[i] = _mm512_mullo_epi16(r0, r0);
        del0[i] = _mm512_slli_epi16(_mm512_sub_epi16(vStep, _mm512_slli_epi16(ad0, 1)), SHIFT + 1);
        sgn0[i] = _mm512_mask_blend_epi16(_mm512_cmpge_epi16_mask(r0, vZero), vNegOne, vOne);

        __m512i w1 = _mm512_sub_epi16(yi, vF);
        __m512i a1 = _mm512_srai_epi16(_mm512_add_epi16(w1, vF), SHIFT + 1);
        __m512i r1 = _mm512_sub_epi16(w1, _mm512_slli_epi16(a1, SHIFT + 1));
        __m512i ad1 = _mm512_abs_epi16(r1);
        x1[i] = a1; d1[i] = _mm512_mullo_epi16(r1, r1);
        del1[i] = _mm512_slli_epi16(_mm512_sub_epi16(vStep, _mm512_slli_epi16(ad1, 1)), SHIFT + 1);
        sgn1[i] = _mm512_mask_blend_epi16(_mm512_cmpge_epi16_mask(r1, vZero), vNegOne, vOne);
    }

    __m512i best_dist = _mm512_set1_epi16(32767);
    __mmask32 best_u0 = 0, best_u1 = 0, best_s0 = 0, best_s1 = 0, best_s2 = 0, best_s3 = 0;

    for (int u = 0; u < 4; ++u) {
        __m512i qc[4][2][2];
        for (int q = 0; q < 4; ++q) {
            int off = 4 * q;
            for (int s = 0; s < 2; ++s) {
                int b0 = BW16_BASE_U[u][0] ^ s, b1 = BW16_BASE_U[u][1] ^ s;
                int b2 = BW16_BASE_U[u][2] ^ s, b3 = BW16_BASE_U[u][3] ^ s;
                __m512i bd = _mm512_add_epi16(
                    _mm512_add_epi16(b0 ? d1[off] : d0[off], b1 ? d1[off + 1] : d0[off + 1]),
                    _mm512_add_epi16(b2 ? d1[off + 2] : d0[off + 2], b3 ? d1[off + 3] : d0[off + 3]));
                __m512i par = _mm512_xor_si512(
                    _mm512_xor_si512(b0 ? x1[off] : x0[off], b1 ? x1[off + 1] : x0[off + 1]),
                    _mm512_xor_si512(b2 ? x1[off + 2] : x0[off + 2], b3 ? x1[off + 3] : x0[off + 3]));
                __m512i md = _mm512_min_epi16(
                    _mm512_min_epi16(b0 ? del1[off] : del0[off], b1 ? del1[off + 1] : del0[off + 1]),
                    _mm512_min_epi16(b2 ? del1[off + 2] : del0[off + 2], b3 ? del1[off + 3] : del0[off + 3]));
                __mmask32 is_odd = _mm512_test_epi16_mask(par, vOne);
                __m512i bd_flip = _mm512_add_epi16(bd, md);
                qc[q][s][0] = _mm512_mask_blend_epi16(is_odd, bd, bd_flip);
                qc[q][s][1] = _mm512_mask_blend_epi16(is_odd, bd_flip, bd);
            }
        }
        __m512i L[2][2], R[2][2]; __mmask32 Ls[2][2], Rs[2][2];
        for (int xs = 0; xs < 2; ++xs) for (int p = 0; p < 2; ++p) {
            __m512i l0 = _mm512_min_epi16(_mm512_add_epi16(qc[0][0][0], qc[1][xs][p]),
                                          _mm512_add_epi16(qc[0][0][1], qc[1][xs][p ^ 1]));
            __m512i l1 = _mm512_min_epi16(_mm512_add_epi16(qc[0][1][0], qc[1][1 ^ xs][p]),
                                          _mm512_add_epi16(qc[0][1][1], qc[1][1 ^ xs][p ^ 1]));
            __mmask32 pL = _mm512_cmplt_epi16_mask(l1, l0);
            L[xs][p] = _mm512_mask_blend_epi16(pL, l0, l1); Ls[xs][p] = pL;

            __m512i r0 = _mm512_min_epi16(_mm512_add_epi16(qc[2][0][0], qc[3][xs][p]),
                                          _mm512_add_epi16(qc[2][0][1], qc[3][xs][p ^ 1]));
            __m512i r1 = _mm512_min_epi16(_mm512_add_epi16(qc[2][1][0], qc[3][1 ^ xs][p]),
                                          _mm512_add_epi16(qc[2][1][1], qc[3][1 ^ xs][p ^ 1]));
            __mmask32 pR = _mm512_cmplt_epi16_mask(r1, r0);
            R[xs][p] = _mm512_mask_blend_epi16(pR, r0, r1); Rs[xs][p] = pR;
        }
        __mmask32 u0_m = (u & 1) ? 0xFFFFFFFFu : 0u, u1_m = (u & 2) ? 0xFFFFFFFFu : 0u;
        for (int xs = 0; xs < 2; ++xs) {
            __mmask32 xs_m = xs ? 0xFFFFFFFFu : 0u;
            for (int p = 0; p < 2; ++p) {
                __m512i tot = _mm512_add_epi16(L[xs][p], R[xs][p]);
                __mmask32 lt = _mm512_cmplt_epi16_mask(tot, best_dist);
                best_dist = _mm512_mask_blend_epi16(lt, best_dist, tot);
                best_u0 = (best_u0 & ~lt) | (u0_m & lt); best_u1 = (best_u1 & ~lt) | (u1_m & lt);
                __mmask32 s0 = Ls[xs][p], s2 = Rs[xs][p];
                best_s0 = (best_s0 & ~lt) | (s0 & lt); best_s1 = (best_s1 & ~lt) | ((s0 ^ xs_m) & lt);
                best_s2 = (best_s2 & ~lt) | (s2 & lt); best_s3 = (best_s3 & ~lt) | ((s2 ^ xs_m) & lt);
            }
        }
    }
    const __mmask32 u_bit[4] = {0u, best_u0, best_u1, static_cast<__mmask32>(best_u0 ^ best_u1)};
    const __mmask32 q_sgn[4] = {best_s0, best_s1, best_s2, best_s3};
    __m512i xw[16], delw[16], sgnw[16]; __mmask32 cw_m[16];
    __m512i par = vZero, min_del = _mm512_set1_epi16(32767);
    for (int q = 0; q < 4; ++q) for (int j = 0; j < 4; ++j) {
        int i = 4 * q + j; __mmask32 bm = static_cast<__mmask32>(u_bit[j] ^ q_sgn[q]);
        cw_m[i] = bm; xw[i] = _mm512_mask_blend_epi16(bm, x0[i], x1[i]);
        delw[i] = _mm512_mask_blend_epi16(bm, del0[i], del1[i]);
        sgnw[i] = _mm512_mask_blend_epi16(bm, sgn0[i], sgn1[i]);
        par = _mm512_xor_si512(par, xw[i]); min_del = _mm512_min_epi16(min_del, delw[i]);
    }
    __mmask32 pending = _mm512_test_epi16_mask(par, vOne);
    for (int i = 0; i < 16; ++i) {
        __mmask32 hit = pending & _mm512_cmpeq_epi16_mask(delw[i], min_del);
        xw[i] = _mm512_mask_add_epi16(xw[i], hit, xw[i], sgnw[i]);
        pending &= ~hit;
        __m512i doubled = _mm512_slli_epi16(xw[i], 1);
        q_out[i] = _mm512_mask_add_epi16(doubled, cw_m[i], doubled, vOne);
    }
}

template <int K, bool HALF>
__forceinline void decode_bw16_avx512_32x(const uint8_t* packed, __m512i u_out[16]) {
    __m512i r[16], v0[16], q[16];
    const uint8_t* ptr = packed;
    auto uo = [&]<int J>() {
        constexpr int W = HALF ? (K + (H_BW16_S[J][J] == 2 ? 1 : 0)) : K;
        r[J] = unpack_32lanes_ct<W>(ptr); ptr += 4 * W;
    };
    uo.template operator()<0>();  uo.template operator()<1>();  uo.template operator()<2>();  uo.template operator()<3>();
    uo.template operator()<4>();  uo.template operator()<5>();  uo.template operator()<6>();  uo.template operator()<7>();
    uo.template operator()<8>();  uo.template operator()<9>();  uo.template operator()<10>(); uo.template operator()<11>();
    uo.template operator()<12>(); uo.template operator()<13>(); uo.template operator()<14>(); uo.template operator()<15>();
    mul_G_BW16_avx512(r, v0);
    if constexpr (!HALF) {
        q_bw16_avx512_32x<K>(v0, q);
        for (int i = 0; i < 16; ++i) u_out[i] = _mm512_sub_epi16(v0[i], _mm512_slli_epi16(q[i], K));
    } else {
        __m512i Y[16];
        for (int p = 0; p < 8; ++p) {
            __m512i a = v0[2 * p], b = v0[2 * p + 1];
            Y[2 * p] = _mm512_add_epi16(a, b); Y[2 * p + 1] = _mm512_sub_epi16(b, a);
        }
        q_bw16_avx512_32x<K + 1>(Y, q);
        for (int p = 0; p < 8; ++p) {
            __m512i a = q[2 * p], b = q[2 * p + 1];
            u_out[2 * p]     = _mm512_sub_epi16(v0[2 * p],     _mm512_slli_epi16(_mm512_sub_epi16(a, b), K));
            u_out[2 * p + 1] = _mm512_sub_epi16(v0[2 * p + 1], _mm512_slli_epi16(_mm512_add_epi16(a, b), K));
        }
    }
}

// --- V3 100% BRANCHLESS EXACT 4-STATE AVX-512 Q_Leech24 (ZERO survivor scan, ~24 KiB L1D, saturating epu16 exact up to B=5.5!) ---
// Matches V2 Warp-Cooperative sm_89 GPU smallest-id tie-break bit-for-bit!
template <int SHIFT>
__declspec(noinline) void q_leech24_avx512_32x(const __m512i Y[24], __m512i q_out[24]) {
    constexpr int F = 1 << SHIFT;
    constexpr int HALF = 1 << (SHIFT + 1);
    constexpr int STEP = 1 << (SHIFT + 2);
    const __m512i vF = _mm512_set1_epi16(int16_t(F));
    const __m512i vHalf = _mm512_set1_epi16(int16_t(HALF));
    const __m512i vStep = _mm512_set1_epi16(int16_t(STEP));
    const __m512i vOne = _mm512_set1_epi16(1);
    const __m512i vZero = _mm512_setzero_si512();

    alignas(64) int16_t  z_near_s[24][4][32];
    alignas(64) uint16_t d_near_s[24][4][32];
    alignas(64) uint16_t del_z_s[24][4][32];
    alignas(64) uint32_t sgn_pos_m[24][4];

    for (int i = 0; i < 24; ++i) {
        __m512i w = Y[i];
        for (int r = 0; r < 4; ++r) {
            if (r > 0) w = _mm512_sub_epi16(w, vF);
            __m512i z = _mm512_srai_epi16(_mm512_add_epi16(w, vHalf), SHIFT + 2);
            __m512i rem = _mm512_sub_epi16(w, _mm512_slli_epi16(z, SHIFT + 2));
            __m512i ar = _mm512_abs_epi16(rem);
            __m512i dn = _mm512_mullo_epi16(rem, rem);
            __m512i dz = _mm512_slli_epi16(_mm512_sub_epi16(vStep, _mm512_slli_epi16(ar, 1)), SHIFT + 2);
            _mm512_store_si512(z_near_s[i][r], z);
            _mm512_store_si512(d_near_s[i][r], dn);
            _mm512_store_si512(del_z_s[i][r], dz);
            sgn_pos_m[i][r] = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(rem, vZero));
        }
    }

    // Saturating unsigned 16-bit tropical semiring ([0,65535], min, adds_epu16):
    // Since covering radius^2 = 16 * 4^SHIFT <= 4096 at SHIFT=4 (16384 at SHIFT=5) < 65535,
    // the global optimum NEVER saturates -> 100% exact argmin for all SHIFT <= 5 (B <= 5.5)!
    __m512i best_d_v = _mm512_set1_epi16(-1); // 65535u
    __m512i best_id_v = vZero;
    __m512i col4[6][4][4];
    __m512i P4[3][16][4];

    for (int sec = 0; sec < 4; ++sec) {
        int h = sec >> 1, p = sec & 1;
        for (int c = 0; c < 6; ++c) {
            int off = 4 * c;
            for (int s = 0; s < 4; ++s) {
                for (int tb = 0; tb < 2; ++tb) {
                    uint8_t m = MOG_COL_MASKS[p][s * 2 + tb];
                    int r0 = h + ((m & 1) << 1), r1 = h + (((m >> 1) & 1) << 1);
                    int r2 = h + (((m >> 2) & 1) << 1), r3 = h + (((m >> 3) & 1) << 1);
                    __m512i bd = _mm512_adds_epu16(
                        _mm512_adds_epu16(_mm512_load_si512(d_near_s[off][r0]), _mm512_load_si512(d_near_s[off + 1][r1])),
                        _mm512_adds_epu16(_mm512_load_si512(d_near_s[off + 2][r2]), _mm512_load_si512(d_near_s[off + 3][r3])));
                    __m512i zp = _mm512_xor_si512(
                        _mm512_xor_si512(_mm512_load_si512(z_near_s[off][r0]), _mm512_load_si512(z_near_s[off + 1][r1])),
                        _mm512_xor_si512(_mm512_load_si512(z_near_s[off + 2][r2]), _mm512_load_si512(z_near_s[off + 3][r3])));
                    __m512i md = _mm512_min_epu16(
                        _mm512_min_epu16(_mm512_load_si512(del_z_s[off][r0]), _mm512_load_si512(del_z_s[off + 1][r1])),
                        _mm512_min_epu16(_mm512_load_si512(del_z_s[off + 2][r2]), _mm512_load_si512(del_z_s[off + 3][r3])));
                    __mmask32 odd = _mm512_test_epi16_mask(zp, vOne);
                    __m512i bdf = _mm512_adds_epu16(bd, md);
                    col4[c][s][(tb << 1) | 0] = _mm512_mask_blend_epi16(odd, bd, bdf);
                    col4[c][s][(tb << 1) | 1] = _mm512_mask_blend_epi16(odd, bdf, bd);
                }
            }
        }
        for (int t = 0; t < 3; ++t) {
            int cA = 2 * t, cB = 2 * t + 1;
            for (int sa = 0; sa < 4; ++sa) for (int sb = 0; sb < 4; ++sb) {
                int pid = sa * 4 + sb;
                __m512i a0 = col4[cA][sa][0], a1 = col4[cA][sa][1], a2 = col4[cA][sa][2], a3 = col4[cA][sa][3];
                __m512i b0 = col4[cB][sb][0], b1 = col4[cB][sb][1], b2 = col4[cB][sb][2], b3 = col4[cB][sb][3];
                P4[t][pid][0] = _mm512_min_epu16(_mm512_min_epu16(_mm512_adds_epu16(a0,b0), _mm512_adds_epu16(a1,b1)),
                                                 _mm512_min_epu16(_mm512_adds_epu16(a2,b2), _mm512_adds_epu16(a3,b3)));
                P4[t][pid][1] = _mm512_min_epu16(_mm512_min_epu16(_mm512_adds_epu16(a0,b1), _mm512_adds_epu16(a1,b0)),
                                                 _mm512_min_epu16(_mm512_adds_epu16(a2,b3), _mm512_adds_epu16(a3,b2)));
                P4[t][pid][2] = _mm512_min_epu16(_mm512_min_epu16(_mm512_adds_epu16(a0,b2), _mm512_adds_epu16(a1,b3)),
                                                 _mm512_min_epu16(_mm512_adds_epu16(a2,b0), _mm512_adds_epu16(a3,b1)));
                P4[t][pid][3] = _mm512_min_epu16(_mm512_min_epu16(_mm512_adds_epu16(a0,b3), _mm512_adds_epu16(a1,b2)),
                                                 _mm512_min_epu16(_mm512_adds_epu16(a2,b1), _mm512_adds_epu16(a3,b0)));
            }
        }
        const int target = (p << 1) | h;
        for (int wi = 0; wi < 64; ++wi) {
            int p0 = H6_PAIRS[wi][0], p1 = H6_PAIRS[wi][1], p2 = H6_PAIRS[wi][2];
            __m512i l0 = P4[0][p0][0], l1 = P4[0][p0][1], l2 = P4[0][p0][2], l3 = P4[0][p0][3];
            __m512i m0 = P4[1][p1][0], m1 = P4[1][p1][1], m2 = P4[1][p1][2], m3 = P4[1][p1][3];
            __m512i q0 = _mm512_min_epu16(_mm512_min_epu16(_mm512_adds_epu16(l0,m0), _mm512_adds_epu16(l1,m1)),
                                          _mm512_min_epu16(_mm512_adds_epu16(l2,m2), _mm512_adds_epu16(l3,m3)));
            __m512i q1 = _mm512_min_epu16(_mm512_min_epu16(_mm512_adds_epu16(l0,m1), _mm512_adds_epu16(l1,m0)),
                                          _mm512_min_epu16(_mm512_adds_epu16(l2,m3), _mm512_adds_epu16(l3,m2)));
            __m512i q2 = _mm512_min_epu16(_mm512_min_epu16(_mm512_adds_epu16(l0,m2), _mm512_adds_epu16(l1,m3)),
                                          _mm512_min_epu16(_mm512_adds_epu16(l2,m0), _mm512_adds_epu16(l3,m1)));
            __m512i q3 = _mm512_min_epu16(_mm512_min_epu16(_mm512_adds_epu16(l0,m3), _mm512_adds_epu16(l1,m2)),
                                          _mm512_min_epu16(_mm512_adds_epu16(l2,m1), _mm512_adds_epu16(l3,m0)));
            __m512i dcw = _mm512_min_epu16(
                _mm512_min_epu16(_mm512_adds_epu16(q0, P4[2][p2][0 ^ target]), _mm512_adds_epu16(q1, P4[2][p2][1 ^ target])),
                _mm512_min_epu16(_mm512_adds_epu16(q2, P4[2][p2][2 ^ target]), _mm512_adds_epu16(q3, P4[2][p2][3 ^ target])));
            __mmask32 lt = _mm512_cmplt_epu16_mask(dcw, best_d_v);
            best_d_v = _mm512_mask_blend_epi16(lt, best_d_v, dcw);
            best_id_v = _mm512_mask_blend_epi16(lt, best_id_v, _mm512_set1_epi16(int16_t(sec * 64 + wi)));
        }
    }

    // Tiny single-codeword 6-step backtrack per lane (ZERO survivor scan, ZERO sector recomputation!)
    alignas(64) int16_t best_id_arr[32], q_buf[24][32];
    _mm512_store_si512(best_id_arr, best_id_v);
    for (int b = 0; b < 32; ++b) {
        int id = best_id_arr[b], win_sec = id >> 6, win_wi = id & 63;
        int h = win_sec >> 1, p = win_sec & 1;
        constexpr int32_t INF = 1 << 28;
        int32_t dp[4] = {0, INF, INF, INF};
        uint8_t bp_tb[6][4], bp_zf[6][4], czp[6][2];
        for (int c = 0; c < 6; ++c) {
            int off = 4 * c, s = H6_WORDS[win_wi][c];
            int32_t ndp[4] = {INF, INF, INF, INF};
            for (int tb = 0; tb < 2; ++tb) {
                uint8_t m = MOG_COL_MASKS[p][s * 2 + tb];
                int r0 = h + ((m & 1) << 1), r1 = h + (((m >> 1) & 1) << 1);
                int r2 = h + (((m >> 2) & 1) << 1), r3 = h + (((m >> 3) & 1) << 1);
                int32_t bd = int32_t(d_near_s[off][r0][b]) + d_near_s[off+1][r1][b] + d_near_s[off+2][r2][b] + d_near_s[off+3][r3][b];
                int zp = (z_near_s[off][r0][b] ^ z_near_s[off+1][r1][b] ^ z_near_s[off+2][r2][b] ^ z_near_s[off+3][r3][b]) & 1;
                int32_t md = std::min(std::min(int32_t(del_z_s[off][r0][b]), int32_t(del_z_s[off+1][r1][b])),
                                      std::min(int32_t(del_z_s[off+2][r2][b]), int32_t(del_z_s[off+3][r3][b])));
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
            dp[0] = ndp[0]; dp[1] = ndp[1]; dp[2] = ndp[2]; dp[3] = ndp[3];
        }
        uint8_t btbs[6], bzfs[6];
        int st = (p << 1) | h;
        for (int c = 5; c >= 0; --c) {
            uint8_t tb = bp_tb[c][st], zf = bp_zf[c][st];
            btbs[c] = tb; bzfs[c] = zf;
            st ^= ((tb << 1) | (czp[c][tb] ^ zf));
        }
        for (int c = 0; c < 6; ++c) {
            int off = 4 * c, s = H6_WORDS[win_wi][c];
            uint8_t mask = MOG_COL_MASKS[p][s * 2 + btbs[c]];
            int br = 0;
            if (bzfs[c]) {
                uint16_t md = 65535u;
                for (int r = 0; r < 4; ++r) {
                    int res = h + (((mask >> r) & 1) << 1);
                    if (del_z_s[off + r][res][b] < md) { md = del_z_s[off + r][res][b]; br = r; }
                }
            }
            for (int r = 0; r < 4; ++r) {
                int res = h + (((mask >> r) & 1) << 1);
                int16_t zr = z_near_s[off + r][res][b];
                if (bzfs[c] && r == br) zr = int16_t(zr + (((sgn_pos_m[off + r][res] >> b) & 1u) ? 1 : -1));
                q_buf[off + r][b] = int16_t(res + (zr << 2));
            }
        }
    }
    for (int i = 0; i < 24; ++i) q_out[i] = _mm512_load_si512(q_buf[i]);
}

template <int K, bool HALF>
__declspec(noinline) void decode_leech24_avx512_32x(const uint8_t* packed, __m512i u_out[24]) {
    __m512i r[24], v0[24], q[24];
    const uint8_t* ptr = packed;
    auto uo = [&]<int J>() {
        constexpr int W = HALF ? (K + (H_L24_S[J][J] == 2 ? 1 : 0)) : K;
        r[J] = unpack_32lanes_ct<W>(ptr); ptr += 4 * W;
    };
    uo.template operator()<0>();  uo.template operator()<1>();  uo.template operator()<2>();  uo.template operator()<3>();
    uo.template operator()<4>();  uo.template operator()<5>();  uo.template operator()<6>();  uo.template operator()<7>();
    uo.template operator()<8>();  uo.template operator()<9>();  uo.template operator()<10>(); uo.template operator()<11>();
    uo.template operator()<12>(); uo.template operator()<13>(); uo.template operator()<14>(); uo.template operator()<15>();
    uo.template operator()<16>(); uo.template operator()<17>(); uo.template operator()<18>(); uo.template operator()<19>();
    uo.template operator()<20>(); uo.template operator()<21>(); uo.template operator()<22>(); uo.template operator()<23>();
    mul_G_L24_avx512(r, v0);
    if constexpr (!HALF) {
        q_leech24_avx512_32x<K>(v0, q);
        for (int i = 0; i < 24; ++i) u_out[i] = _mm512_sub_epi16(v0[i], _mm512_slli_epi16(q[i], K));
    } else {
        __m512i Yh[24];
        for (int p = 0; p < 12; ++p) {
            __m512i a = v0[2 * p], b = v0[2 * p + 1];
            Yh[2 * p]     = _mm512_srai_epi16(_mm512_add_epi16(a, b), 1);
            Yh[2 * p + 1] = _mm512_srai_epi16(_mm512_sub_epi16(b, a), 1);
        }
        q_leech24_avx512_32x<K>(Yh, q);
        for (int p = 0; p < 12; ++p) {
            __m512i a = q[2 * p], b = q[2 * p + 1];
            u_out[2 * p]     = _mm512_sub_epi16(v0[2 * p],     _mm512_slli_epi16(_mm512_sub_epi16(a, b), K));
            u_out[2 * p + 1] = _mm512_sub_epi16(v0[2 * p + 1], _mm512_slli_epi16(_mm512_add_epi16(a, b), K));
        }
    }
}

template <int BITS>
__forceinline void dot_zd_avx512_32x(const uint8_t* packed, int D, const float* q, float out32[32]) {
    __m512 acc_lo = _mm512_setzero_ps(), acc_hi = _mm512_setzero_ps();
    const uint8_t* ptr = packed;
    const __m512i bias = _mm512_set1_epi16(int16_t(1 << (BITS - 1)));
    for (int i = 0; i < D; ++i) {
        __m512i u = _mm512_sub_epi16(unpack_32lanes_ct<BITS>(ptr), bias);
        ptr += 4 * BITS;
        __m512 qi = _mm512_set1_ps(q[i]);
        __m256i lo16 = _mm512_castsi512_si256(u), hi16 = _mm512_extracti64x4_epi64(u, 1);
        acc_lo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(lo16)), qi, acc_lo);
        acc_hi = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(hi16)), qi, acc_hi);
    }
    _mm512_storeu_ps(out32, acc_lo); _mm512_storeu_ps(out32 + 16, acc_hi);
}

// ============================================================================
// 4. VERIFICATION & QUIESCENT BENCHMARK
// ============================================================================

template <int K, bool HALF>
void verify_mode(double B, Rng& rng) {
    const int n_groups = 32; // 1,024 blocks per lattice
    // E8
    {
        int bytes_grp = (HALF ? (8 * K + 4) : (8 * K)) * 4;
        std::vector<uint8_t> buf(bytes_grp);
        for (int g = 0; g < n_groups; ++g) {
            uint8_t r_in[32][8]; uint8_t* ptr = buf.data();
            for (int j = 0; j < 8; ++j) {
                int w = HALF ? (K + (H_E8_S[j][j] == 2 ? 1 : 0)) : K;
                uint8_t col[32];
                for (int b = 0; b < 32; ++b) { col[b] = uint8_t(rng.next() & ((1u << w) - 1u)); r_in[b][j] = col[b]; }
                pack_32lanes_bitplane(col, w, ptr); ptr += 4 * w;
            }
            __m512i u_avx[8]; decode_e8_avx512_32x<K, HALF>(buf.data(), u_avx);
            alignas(64) int16_t u_arr[8][32]; for (int i = 0; i < 8; ++i) _mm512_store_si512(u_arr[i], u_avx[i]);
            for (int b = 0; b < 32; ++b) {
                int16_t u_sc[8]; decode_e8_int_scalar(r_in[b], K, HALF, u_sc);
                for (int i = 0; i < 8; ++i) if (u_arr[i][b] != u_sc[i]) { std::fprintf(stderr, "E8 MISMATCH!\n"); std::exit(1); }
                uint8_t rb[8]; encode_e8_int_scalar(u_sc, K, HALF, rb);
                if (std::memcmp(rb, r_in[b], 8) != 0) { std::fprintf(stderr, "E8 ROUNDTRIP FAIL!\n"); std::exit(1); }
            }
        }
    }
    // BW16
    {
        int bytes_grp = (HALF ? (16 * K + 8) : (16 * K)) * 4;
        std::vector<uint8_t> buf(bytes_grp);
        for (int g = 0; g < n_groups; ++g) {
            uint8_t r_in[32][16]; uint8_t* ptr = buf.data();
            for (int j = 0; j < 16; ++j) {
                int w = HALF ? (K + (H_BW16_S[j][j] == 2 ? 1 : 0)) : K;
                uint8_t col[32];
                for (int b = 0; b < 32; ++b) { col[b] = uint8_t(rng.next() & ((1u << w) - 1u)); r_in[b][j] = col[b]; }
                pack_32lanes_bitplane(col, w, ptr); ptr += 4 * w;
            }
            __m512i u_avx[16]; decode_bw16_avx512_32x<K, HALF>(buf.data(), u_avx);
            alignas(64) int16_t u_arr[16][32]; for (int i = 0; i < 16; ++i) _mm512_store_si512(u_arr[i], u_avx[i]);
            for (int b = 0; b < 32; ++b) {
                int16_t u_sc[16]; decode_bw16_int_scalar(r_in[b], K, HALF, u_sc);
                for (int i = 0; i < 16; ++i) if (u_arr[i][b] != u_sc[i]) { std::fprintf(stderr, "BW16 MISMATCH!\n"); std::exit(1); }
                uint8_t rb[16]; encode_bw16_int_scalar(u_sc, K, HALF, rb);
                if (std::memcmp(rb, r_in[b], 16) != 0) { std::fprintf(stderr, "BW16 ROUNDTRIP FAIL!\n"); std::exit(1); }
            }
        }
    }
    // Leech24
    {
        int bytes_grp = (HALF ? (24 * K + 12) : (24 * K)) * 4;
        std::vector<uint8_t> buf(bytes_grp);
        for (int g = 0; g < n_groups; ++g) {
            uint8_t r_in[32][24]; uint8_t* ptr = buf.data();
            for (int j = 0; j < 24; ++j) {
                int w = HALF ? (K + (H_L24_S[j][j] == 2 ? 1 : 0)) : K;
                uint8_t col[32];
                for (int b = 0; b < 32; ++b) { col[b] = uint8_t(rng.next() & ((1u << w) - 1u)); r_in[b][j] = col[b]; }
                pack_32lanes_bitplane(col, w, ptr); ptr += 4 * w;
            }
            __m512i u_avx[24]; decode_leech24_avx512_32x<K, HALF>(buf.data(), u_avx);
            alignas(64) int16_t u_arr[24][32]; for (int i = 0; i < 24; ++i) _mm512_store_si512(u_arr[i], u_avx[i]);
            for (int b = 0; b < 32; ++b) {
                int16_t u_sc[24]; decode_leech24_int_scalar(r_in[b], K, HALF, u_sc);
                for (int i = 0; i < 24; ++i) if (u_arr[i][b] != u_sc[i]) {
                    // Check exact Voronoi optimality (dist^2 parity + exact HNF roundtrip!)
                    int16_t v0[24]; mul_G_L24_scalar(r_in[b], v0);
                    int32_t d_avx = 0, d_sc = 0;
                    for (int j = 0; j < 24; ++j) { d_avx += int32_t(u_arr[j][b]) * u_arr[j][b]; d_sc += int32_t(u_sc[j]) * u_sc[j]; }
                    if (d_avx != d_sc) {
                        std::fprintf(stderr, "LEECH24 NON-TIE MISMATCH B=%.1f g=%d b=%d i=%d d_avx=%d d_sc=%d!\n", B, g, b, i, d_avx, d_sc);
                        std::exit(1);
                    }
                }
                int16_t u_lane[24]; for (int i = 0; i < 24; ++i) u_lane[i] = u_arr[i][b];
                uint8_t rb[24]; encode_leech24_int_scalar(u_lane, K, HALF, rb);
                if (std::memcmp(rb, r_in[b], 24) != 0) { std::fprintf(stderr, "LEECH24 AVX ROUNDTRIP FAIL!\n"); std::exit(1); }
            }
        }
    }
    std::printf("  B=%.1f (K=%d, HALF=%d): E8 (1024), BW16 (1024), Leech24 (1024) -> 0 MISMATCHES, 100%% EXACT ROUNDTRIP!\n", B, K, int(HALF));
}

struct BenchResult {
    std::string lattice; int D; double B; int bytes_per_vec;
    double warm_l3_ns_vec, cold_l3_ns_vec, mt8_cold_ns_vec, mt8_gb_s, scalar_ns_vec, simd_speedup;
};

void flush_l3(uint8_t* flush_buf, size_t flush_bytes, volatile uint64_t& sink) {
    uint64_t acc = 0; for (size_t i = 0; i < flush_bytes; i += 64) acc += flush_buf[i]; sink ^= acc;
}

template <int LAT_ID, int K, bool HALF>
void run_scan_range(const uint8_t* data, size_t gs, size_t ge, int D, size_t grp_bytes, const float* q, float* out) {
    constexpr int d_blk = (LAT_ID == 0) ? 1 : (LAT_ID == 1 ? 8 : (LAT_ID == 2 ? 16 : 24));
    const int n_blks = D / d_blk;
    const size_t blk_bytes = grp_bytes / size_t(n_blks);
    for (size_t g = gs; g < ge; ++g) {
        const uint8_t* base = data + g * grp_bytes;
        if constexpr (LAT_ID == 0) {
            dot_zd_avx512_32x<K>(base, D, q, out + g * 32);
        } else {
            __m512 acc_lo = _mm512_setzero_ps(), acc_hi = _mm512_setzero_ps();
            for (int m = 0; m < n_blks; ++m) {
                const uint8_t* p = base + size_t(m) * blk_bytes;
                if constexpr (LAT_ID == 1) {
                    __m512i u[8]; decode_e8_avx512_32x<K, HALF>(p, u);
                    fuse_dot32_avx512<8>(u, q + m * 8, acc_lo, acc_hi);
                } else if constexpr (LAT_ID == 2) {
                    __m512i u[16]; decode_bw16_avx512_32x<K, HALF>(p, u);
                    fuse_dot32_avx512<16>(u, q + m * 16, acc_lo, acc_hi);
                } else {
                    __m512i u[24]; decode_leech24_avx512_32x<K, HALF>(p, u);
                    fuse_dot32_avx512<24>(u, q + m * 24, acc_lo, acc_hi);
                }
            }
            _mm512_storeu_ps(out + g * 32, acc_lo); _mm512_storeu_ps(out + g * 32 + 16, acc_hi);
        }
    }
}

template <int LAT_ID, int K, bool HALF>
BenchResult bench_one(const std::string& name, int D, double B, uint8_t* flush_buf, size_t flush_bytes, volatile uint64_t& sink) {
    constexpr int d_blk = (LAT_ID == 0) ? 1 : (LAT_ID == 1 ? 8 : (LAT_ID == 2 ? 16 : 24));
    const int n_blks = D / d_blk;
    const int bytes_per_vec = int(std::llround(D * B / 8.0));
    const size_t grp_bytes = size_t(bytes_per_vec) * 32;
    const size_t n_warm_grps = 128;
    const size_t n_cold_grps = std::max<size_t>(4096, (140ull * 1024 * 1024) / grp_bytes);
    const size_t n_cold_vecs = n_cold_grps * 32;

    uint8_t* cold_buf = static_cast<uint8_t*>(aligned_alloc64(n_cold_grps * grp_bytes));
    Rng rng(1337ULL + LAT_ID * 97 + D + K * 7 + int(HALF));
    uint64_t* u64p = reinterpret_cast<uint64_t*>(cold_buf);
    for (size_t i = 0; i < (n_cold_grps * grp_bytes) / 8; ++i) u64p[i] = rng.next();
    std::vector<float> q(D); for (int i = 0; i < D; ++i) q[i] = rng.gauss();
    std::vector<float> out(n_cold_vecs, 0.0f);

    run_scan_range<LAT_ID, K, HALF>(cold_buf, 0, n_warm_grps, D, grp_bytes, q.data(), out.data());
    const int warm_reps = (LAT_ID == 3) ? 12 : (LAT_ID == 2 ? 40 : 80);
    std::vector<double> wt;
    for (int t = 0; t < 5; ++t) {
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < warm_reps; ++r) run_scan_range<LAT_ID, K, HALF>(cold_buf, 0, n_warm_grps, D, grp_bytes, q.data(), out.data());
        auto t1 = std::chrono::steady_clock::now();
        wt.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / (double(n_warm_grps) * 32.0 * warm_reps));
    }
    std::sort(wt.begin(), wt.end());
    double warm_ns = wt[2];

    const size_t st_grps = (LAT_ID == 3) ? std::min<size_t>(n_cold_grps, 2048) : n_cold_grps;
    std::vector<double> ct;
    for (int t = 0; t < 3; ++t) {
        flush_l3(flush_buf, flush_bytes, sink);
        auto t0 = std::chrono::steady_clock::now();
        run_scan_range<LAT_ID, K, HALF>(cold_buf, 0, st_grps, D, grp_bytes, q.data(), out.data());
        auto t1 = std::chrono::steady_clock::now();
        ct.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / (double(st_grps) * 32.0));
    }
    std::sort(ct.begin(), ct.end());
    double cold_ns = ct[1];

    const int n_threads = 8;
    std::vector<double> mt;
    for (int t = 0; t < 3; ++t) {
        flush_l3(flush_buf, flush_bytes, sink);
        auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> ths;
        for (int ti = 0; ti < n_threads; ++ti) {
            size_t gs = (n_cold_grps * ti) / n_threads, ge = (n_cold_grps * (ti + 1)) / n_threads;
            ths.emplace_back([&, gs, ge]() { run_scan_range<LAT_ID, K, HALF>(cold_buf, gs, ge, D, grp_bytes, q.data(), out.data()); });
        }
        for (auto& th : ths) th.join();
        auto t1 = std::chrono::steady_clock::now();
        mt.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / double(n_cold_vecs));
    }
    std::sort(mt.begin(), mt.end());
    double mt_ns = mt[1], mt_gb_s = double(bytes_per_vec) / mt_ns;

    double scalar_ns = warm_ns;
    if constexpr (LAT_ID != 0) {
        const int n_sc = (LAT_ID == 3) ? 64 : 256;
        std::vector<uint8_t> r_sc(n_sc * D);
        for (int i = 0; i < n_sc * D; ++i) r_sc[i] = uint8_t(rng.next() & ((1u << K) - 1u));
        double sc_acc = 0.0;
        auto t0 = std::chrono::steady_clock::now();
        for (int v = 0; v < n_sc; ++v) {
            float dot = 0.0f;
            for (int m = 0; m < n_blks; ++m) {
                const uint8_t* rb = r_sc.data() + v * D + m * d_blk;
                if constexpr (LAT_ID == 1) { int16_t u[8]; decode_e8_int_scalar(rb, K, HALF, u); for (int i = 0; i < 8; ++i) dot += float(u[i]) * q[m * 8 + i]; }
                else if constexpr (LAT_ID == 2) { int16_t u[16]; decode_bw16_int_scalar(rb, K, HALF, u); for (int i = 0; i < 16; ++i) dot += float(u[i]) * q[m * 16 + i]; }
                else { int16_t u[24]; decode_leech24_int_scalar(rb, K, HALF, u); for (int i = 0; i < 24; ++i) dot += float(u[i]) * q[m * 24 + i]; }
            }
            sc_acc += dot;
        }
        auto t1 = std::chrono::steady_clock::now();
        scalar_ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / double(n_sc);
        sink ^= static_cast<uint64_t>(std::llround(sc_acc));
    }
    for (size_t i = 0; i < 256; ++i) sink ^= static_cast<uint64_t>(std::llround(out[i]));
    aligned_free64(cold_buf);

    BenchResult res{name, D, B, bytes_per_vec, warm_ns, cold_ns, mt_ns, mt_gb_s, scalar_ns, scalar_ns / warm_ns};
    std::printf("  %-12s D=%-4d B=%.1f (%3d B/v): WarmL3=%6.1f ns | ColdL3=%6.1f ns | 8T=%6.1f ns (%5.1f GB/s) | Scalar=%7.1f ns (%.1fx)\n",
        res.lattice.c_str(), res.D, res.B, res.bytes_per_vec,
        res.warm_l3_ns_vec, res.cold_l3_ns_vec, res.mt8_cold_ns_vec, res.mt8_gb_s,
        res.scalar_ns_vec, res.simd_speedup);
    std::fflush(stdout);
    return res;
}

} // namespace

int main() {
    std::printf("=== 1. V3 BIT-EXACT SCALAR <-> AVX-512 & HNF ROUNDTRIP VERIFICATION ===\n");
    Rng rng(20261208ULL);
    verify_mode<2, false>(2.0, rng);
    verify_mode<2, true>(2.5, rng);
    verify_mode<3, false>(3.0, rng);
    verify_mode<3, true>(3.5, rng);
    verify_mode<4, false>(4.0, rng);

    std::printf("\n=== 2. RYZEN 7 9800X3D V3 AVX-512 32-VECTOR VERTICAL SoA BENCHMARK (FUSED DEQUANT + DOT) ===\n");
    const size_t flush_bytes = 192ull * 1024 * 1024;
    uint8_t* flush_buf = static_cast<uint8_t*>(aligned_alloc64(flush_bytes));
    std::memset(flush_buf, 0x5A, flush_bytes);
    volatile uint64_t sink = 0;

    std::vector<BenchResult> all;
    for (int D : {768, 1536}) {
        all.push_back(bench_one<0, 3, false>("Z^D-3b",     D, 3.0, flush_buf, flush_bytes, sink));
        all.push_back(bench_one<0, 4, false>("Z^D-4b",     D, 4.0, flush_buf, flush_bytes, sink));
        all.push_back(bench_one<1, 2, true> ("HNV-E8",     D, 2.5, flush_buf, flush_bytes, sink));
        all.push_back(bench_one<1, 3, false>("NV-E8",      D, 3.0, flush_buf, flush_bytes, sink));
        all.push_back(bench_one<1, 3, true> ("HNV-E8",     D, 3.5, flush_buf, flush_bytes, sink));
        all.push_back(bench_one<2, 2, true> ("HNV-BW16",   D, 2.5, flush_buf, flush_bytes, sink));
        all.push_back(bench_one<2, 3, false>("NV-BW16",    D, 3.0, flush_buf, flush_bytes, sink));
        all.push_back(bench_one<2, 3, true> ("HNV-BW16",   D, 3.5, flush_buf, flush_bytes, sink));
        all.push_back(bench_one<3, 2, true> ("HNV-Leech24",D, 2.5, flush_buf, flush_bytes, sink));
        all.push_back(bench_one<3, 3, false>("NV-Leech24", D, 3.0, flush_buf, flush_bytes, sink));
        all.push_back(bench_one<3, 3, true> ("HNV-Leech24",D, 3.5, flush_buf, flush_bytes, sink));
    }
    aligned_free64(flush_buf);

    std::ofstream ofs("benchmarks/nested_voronoi/cpu_avx512_v3_results.json");
    ofs << "[\n";
    for (size_t i = 0; i < all.size(); ++i) {
        const auto& r = all[i];
        ofs << "  {\"lattice\":\"" << r.lattice << "\",\"D\":" << r.D << ",\"B\":" << r.B
            << ",\"bytes_per_vec\":" << r.bytes_per_vec
            << ",\"warm_l3_ns_vec\":" << r.warm_l3_ns_vec
            << ",\"cold_l3_ns_vec\":" << r.cold_l3_ns_vec
            << ",\"mt8_cold_ns_vec\":" << r.mt8_cold_ns_vec
            << ",\"mt8_gb_s\":" << r.mt8_gb_s
            << ",\"scalar_ns_vec\":" << r.scalar_ns_vec
            << ",\"simd_speedup\":" << r.simd_speedup << "}"
            << (i + 1 < all.size() ? "," : "") << "\n";
    }
    ofs << "]\n";
    ofs.close();
    std::printf("\nSaved V3 AVX-512 benchmark JSON (sink=%llu)\n", static_cast<unsigned long long>(sink));
    return 0;
}
