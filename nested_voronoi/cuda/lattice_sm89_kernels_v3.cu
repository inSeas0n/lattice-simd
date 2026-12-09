// V3 Ultimate Zero-Spill sm_89 NVRTC Exact-Integer Lattice Kernels
// E8 (zero arrays), BW16 (fused dot, bit-packed), Leech24 (1-thread-per-block compact D6-filtered!)

typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

__constant__ uint8_t C_BW16_BASE_U[4][4] = {{0,0,0,0}, {0,1,0,1}, {0,0,1,1}, {0,1,1,0}};
__constant__ uint8_t C_H6_WORDS[64][6] = {
    {0, 0, 0, 0, 0, 0},
    {0, 0, 1, 2, 2, 1},
    {0, 0, 2, 3, 3, 2},
    {0, 0, 3, 1, 1, 3},
    {1, 3, 0, 0, 1, 3},
    {1, 3, 1, 2, 3, 2},
    {1, 3, 2, 3, 2, 1},
    {1, 3, 3, 1, 0, 0},
    {2, 1, 0, 0, 2, 1},
    {2, 1, 1, 2, 0, 0},
    {2, 1, 2, 3, 1, 3},
    {2, 1, 3, 1, 3, 2},
    {3, 2, 0, 0, 3, 2},
    {3, 2, 1, 2, 1, 3},
    {3, 2, 2, 3, 0, 0},
    {3, 2, 3, 1, 2, 1},
    {0, 1, 0, 2, 1, 2},
    {0, 1, 1, 0, 3, 3},
    {0, 1, 2, 1, 2, 0},
    {0, 1, 3, 3, 0, 1},
    {1, 2, 0, 2, 0, 1},
    {1, 2, 1, 0, 2, 0},
    {1, 2, 2, 1, 3, 3},
    {1, 2, 3, 3, 1, 2},
    {2, 0, 0, 2, 3, 3},
    {2, 0, 1, 0, 1, 2},
    {2, 0, 2, 1, 0, 1},
    {2, 0, 3, 3, 2, 0},
    {3, 3, 0, 2, 2, 0},
    {3, 3, 1, 0, 0, 1},
    {3, 3, 2, 1, 1, 2},
    {3, 3, 3, 3, 3, 3},
    {0, 2, 0, 3, 2, 3},
    {0, 2, 1, 1, 0, 2},
    {0, 2, 2, 0, 1, 1},
    {0, 2, 3, 2, 3, 0},
    {1, 1, 0, 3, 3, 0},
    {1, 1, 1, 1, 1, 1},
    {1, 1, 2, 0, 0, 2},
    {1, 1, 3, 2, 2, 3},
    {2, 3, 0, 3, 0, 2},
    {2, 3, 1, 1, 2, 3},
    {2, 3, 2, 0, 3, 0},
    {2, 3, 3, 2, 1, 1},
    {3, 0, 0, 3, 1, 1},
    {3, 0, 1, 1, 3, 0},
    {3, 0, 2, 0, 2, 3},
    {3, 0, 3, 2, 0, 2},
    {0, 3, 0, 1, 3, 1},
    {0, 3, 1, 3, 1, 0},
    {0, 3, 2, 2, 0, 3},
    {0, 3, 3, 0, 2, 2},
    {1, 0, 0, 1, 2, 2},
    {1, 0, 1, 3, 0, 3},
    {1, 0, 2, 2, 1, 0},
    {1, 0, 3, 0, 3, 1},
    {2, 2, 0, 1, 1, 0},
    {2, 2, 1, 3, 3, 1},
    {2, 2, 2, 2, 2, 2},
    {2, 2, 3, 0, 0, 3},
    {3, 1, 0, 1, 0, 3},
    {3, 1, 1, 3, 2, 2},
    {3, 1, 2, 2, 3, 1},
    {3, 1, 3, 0, 1, 0}
};

__constant__ uint8_t C_H6_PAIRS[64][3] = {
    {0, 0, 0},
    {0, 6, 9},
    {0, 11, 14},
    {0, 13, 7},
    {7, 0, 7},
    {7, 6, 14},
    {7, 11, 9},
    {7, 13, 0},
    {9, 0, 9},
    {9, 6, 0},
    {9, 11, 7},
    {9, 13, 14},
    {14, 0, 14},
    {14, 6, 7},
    {14, 11, 0},
    {14, 13, 9},
    {1, 2, 6},
    {1, 4, 15},
    {1, 9, 8},
    {1, 15, 1},
    {6, 2, 1},
    {6, 4, 8},
    {6, 9, 15},
    {6, 15, 6},
    {8, 2, 15},
    {8, 4, 6},
    {8, 9, 1},
    {8, 15, 8},
    {15, 2, 8},
    {15, 4, 1},
    {15, 9, 6},
    {15, 15, 15},
    {2, 3, 11},
    {2, 5, 2},
    {2, 8, 5},
    {2, 14, 12},
    {5, 3, 12},
    {5, 5, 5},
    {5, 8, 2},
    {5, 14, 11},
    {11, 3, 2},
    {11, 5, 11},
    {11, 8, 12},
    {11, 14, 5},
    {12, 3, 5},
    {12, 5, 12},
    {12, 8, 11},
    {12, 14, 2},
    {3, 1, 13},
    {3, 7, 4},
    {3, 10, 3},
    {3, 12, 10},
    {4, 1, 10},
    {4, 7, 3},
    {4, 10, 4},
    {4, 12, 13},
    {10, 1, 4},
    {10, 7, 13},
    {10, 10, 10},
    {10, 12, 3},
    {13, 1, 3},
    {13, 7, 10},
    {13, 10, 13},
    {13, 12, 4}
};

__constant__ uint8_t C_MOG_COL_MASKS[2][8] = {
    {0, 15, 12, 3, 10, 5, 6, 9},
    {14, 1, 2, 13, 4, 11, 8, 7}
};


__device__ __forceinline__ void mul_G_E8_dev(const int r[8], int v0[8]) {
    v0[0] = r[0];
    v0[1] = r[0] + (r[1] << 1);
    v0[2] = r[0] + (r[2] << 1);
    v0[3] = r[0] + (r[3] << 1);
    v0[4] = r[0] + (r[4] << 1);
    v0[5] = r[0] + (r[5] << 1);
    v0[6] = r[0] + (r[6] << 1);
    v0[7] = r[0] + (r[1] << 1) + (r[2] << 1) + (r[3] << 1) + (r[4] << 1) + (r[5] << 1) + (r[6] << 1) + (r[7] << 2);
}

__device__ __forceinline__ void mul_G_BW16_dev(const int r[16], int v0[16]) {
    v0[0] = r[0];
    v0[1] = r[1];
    v0[2] = r[2];
    v0[3] = r[0] + r[1] + r[2] + (r[3] << 1);
    v0[4] = r[4];
    v0[5] = r[0] + r[1] + r[4] + (r[5] << 1);
    v0[6] = r[0] + r[2] + r[4] + (r[6] << 1);
    v0[7] = r[1] + r[2] + r[4] + (r[7] << 1);
    v0[8] = r[8];
    v0[9] = r[0] + r[1] + r[8] + (r[9] << 1);
    v0[10] = r[0] + r[2] + r[8] + (r[10] << 1);
    v0[11] = r[1] + r[2] + r[8] + (r[11] << 1);
    v0[12] = r[0] + r[4] + r[8] + (r[12] << 1);
    v0[13] = r[1] + r[4] + r[8] + (r[13] << 1);
    v0[14] = r[2] + r[4] + r[8] + (r[14] << 1);
    v0[15] = r[0] + r[1] + r[2] + (r[3] << 1) + r[4] + (r[5] << 1) + (r[6] << 1) + (r[7] << 1) + r[8] + (r[9] << 1) + (r[10] << 1) + (r[11] << 1) + (r[12] << 1) + (r[13] << 1) + (r[14] << 1) + (r[15] << 2);
}

__device__ __forceinline__ void mul_G_L24_dev(const int r[24], int v0[24]) {
    v0[0] = r[0];
    v0[1] = r[0] + (r[1] << 1);
    v0[2] = r[0] + (r[2] << 1);
    v0[3] = r[0] + (r[3] << 1);
    v0[4] = r[0] + (r[4] << 1);
    v0[5] = r[0] + (r[5] << 1);
    v0[6] = r[0] + (r[6] << 1);
    v0[7] = r[0] + (r[1] << 1) + (r[2] << 1) + (r[3] << 1) + (r[4] << 1) + (r[5] << 1) + (r[6] << 1) + (r[7] << 2);
    v0[8] = r[0] + (r[8] << 1);
    v0[9] = r[0] + (r[9] << 1);
    v0[10] = r[0] + (r[10] << 1);
    v0[11] = r[0] + (r[1] << 1) + (r[2] << 1) + (r[3] << 1) + (r[8] << 1) + (r[9] << 1) + (r[10] << 1) + (r[11] << 2);
    v0[12] = r[0] + (r[12] << 1);
    v0[13] = r[0] + (r[1] << 1) + (r[5] << 1) + (r[6] << 1) + (r[9] << 1) + (r[10] << 1) + (r[12] << 1) + (r[13] << 2);
    v0[14] = r[0] + (r[2] << 1) + (r[4] << 1) + (r[5] << 1) + (r[8] << 1) + (r[9] << 1) + (r[12] << 1) + (r[14] << 2);
    v0[15] = r[0] + (r[3] << 1) + (r[4] << 1) + (r[6] << 1) + (r[8] << 1) + (r[10] << 1) + (r[12] << 1) + (r[15] << 2);
    v0[16] = r[0] + (r[16] << 1);
    v0[17] = r[0] + (r[1] << 1) + (r[2] << 1) + (r[4] << 1) + (r[5] << 1) + (r[9] << 1) + (r[10] << 1) + (r[16] << 1) + (r[17] << 2);
    v0[18] = r[0] + (r[1] << 1) + (r[4] << 1) + (r[6] << 1) + (r[8] << 1) + (r[9] << 1) + (r[16] << 1) + (r[18] << 2);
    v0[19] = r[0] + (r[1] << 1) + (r[3] << 1) + (r[5] << 1) + (r[6] << 1) + (r[8] << 1) + (r[10] << 1) + (r[16] << 1) + (r[19] << 2);
    v0[20] = r[0] + (r[1] << 1) + (r[2] << 1) + (r[3] << 1) + (r[4] << 1) + (r[8] << 1) + (r[12] << 1) + (r[16] << 1) + (r[20] << 2);
    v0[21] = r[0] + (r[3] << 1) + (r[4] << 1) + (r[5] << 1) + (r[6] << 1) + (r[9] << 1) + (r[12] << 1) + (r[16] << 1) + (r[21] << 2);
    v0[22] = r[0] + (r[2] << 1) + (r[3] << 1) + (r[5] << 1) + (r[10] << 1) + (r[12] << 1) + (r[16] << 1) + (r[22] << 2);
    v0[23] = (r[0] * 5) + (r[2] << 1) + (r[6] << 1) + (r[7] << 2) + (r[8] << 1) + (r[9] << 1) + (r[10] << 1) + (r[11] << 2) + (r[12] << 1) + (r[13] << 2) + (r[14] << 2) + (r[15] << 2) + (r[16] << 1) + (r[17] << 2) + (r[18] << 2) + (r[19] << 2) + (r[20] << 2) + (r[21] << 2) + (r[22] << 2) + (r[23] << 3);
}


template <int W>
__device__ __forceinline__ int unpack_w(const uint32_t* __restrict__ src, int lane) {
    int v = (int)((src[0] >> lane) & 1u) | ((int)((src[1] >> lane) & 1u) << 1);
    if constexpr (W >= 3) v |= ((int)((src[2] >> lane) & 1u) << 2);
    if constexpr (W >= 4) v |= ((int)((src[3] >> lane) & 1u) << 3);
    return v;
}

// ============================================================================
// 1. ZERO-SPILL REGISTER-ONLY Q_E8<SHIFT>
// ============================================================================
template <int SHIFT>
__device__ __forceinline__ void q_e8_dev_ct(const int Y[8], int q_out[8]) {
    constexpr int F = 1 << SHIFT;
    constexpr int STEP = 1 << (SHIFT + 1);
    int best_d = 1 << 30, best_h = 0, best_j_win = -1;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        int par = 0, bj = 0, bdel = 1 << 30, d2 = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int w = Y[i] - (h ? F : 0);
            int x = (w + F) >> (SHIFT + 1);
            int d = w - (x << (SHIFT + 1));
            par ^= (x & 1);
            int ad = d < 0 ? -d : d;
            int del = (STEP - (ad << 1)) << (SHIFT + 1);
            if (del < bdel) { bdel = del; bj = i; }
            d2 += d * d;
        }
        if (par) d2 += bdel;
        if (d2 < best_d) { best_d = d2; best_h = h; best_j_win = par ? bj : -1; }
    }
    const int hf = best_h ? F : 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int w = Y[i] - hf;
        int x = (w + F) >> (SHIFT + 1);
        if (i == best_j_win) { int d = w - (x << (SHIFT + 1)); x += (d >= 0) ? 1 : -1; }
        q_out[i] = best_h + (x << 1);
    }
}

// ============================================================================
// 2. ZERO-SPILL BIT-PACKED FUSED-DOT Q_BW16<SHIFT>
//    Returns winning (best_u, qs_mask, par, best_j) -> caller reconstructs directly into dot!
// ============================================================================
template <int SHIFT>
__device__ __forceinline__ void q_bw16_solve_ct(
    const int Y[16], int& out_u, int& out_qs_mask, int& out_par, int& out_best_j)
{
    constexpr int F = 1 << SHIFT;
    constexpr int STEP = 1 << (SHIFT + 1);
    uint32_t p0[16], p1[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int yi = Y[i];
        int a0 = (yi + F) >> (SHIFT + 1);
        int r0 = yi - (a0 << (SHIFT + 1));
        int ad0 = r0 < 0 ? -r0 : r0;
        p0[i] = (uint32_t)(r0 * r0) | ((uint32_t)((STEP - (ad0 << 1)) << (SHIFT + 1)) << 12) | ((uint32_t)(a0 & 1) << 26);
        int w1 = yi - F;
        int a1 = (w1 + F) >> (SHIFT + 1);
        int r1 = w1 - (a1 << (SHIFT + 1));
        int ad1 = r1 < 0 ? -r1 : r1;
        p1[i] = (uint32_t)(r1 * r1) | ((uint32_t)((STEP - (ad1 << 1)) << (SHIFT + 1)) << 12) | ((uint32_t)(a1 & 1) << 26);
    }

    int best_dist = 1 << 30, best_u = 0, best_s0 = 0, best_s1 = 0, best_s2 = 0, best_s3 = 0;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int qc000, qc001, qc010, qc011, qc100, qc101, qc110, qc111;
        int qc200, qc201, qc210, qc211, qc300, qc301, qc310, qc311;
        #define EVAL_Q(Q, S, O0, O1) do { \
            const int _o = 4 * (Q); \
            uint32_t _v0 = ((C_BW16_BASE_U[u][0]^(S)) ? p1[_o] : p0[_o]); \
            uint32_t _v1 = ((C_BW16_BASE_U[u][1]^(S)) ? p1[_o+1] : p0[_o+1]); \
            uint32_t _v2 = ((C_BW16_BASE_U[u][2]^(S)) ? p1[_o+2] : p0[_o+2]); \
            uint32_t _v3 = ((C_BW16_BASE_U[u][3]^(S)) ? p1[_o+3] : p0[_o+3]); \
            int _bd = (int)((_v0&0xFFFu)+(_v1&0xFFFu)+(_v2&0xFFFu)+(_v3&0xFFFu)); \
            int _md = (int)min(min((_v0>>12)&0x3FFFu,(_v1>>12)&0x3FFFu),min((_v2>>12)&0x3FFFu,(_v3>>12)&0x3FFFu)); \
            int _pr = (int)(((_v0^_v1^_v2^_v3)>>26)&1u); \
            O0 = _pr ? (_bd+_md) : _bd; O1 = _pr ? _bd : (_bd+_md); \
        } while (0)
        EVAL_Q(0,0,qc000,qc001); EVAL_Q(0,1,qc010,qc011);
        EVAL_Q(1,0,qc100,qc101); EVAL_Q(1,1,qc110,qc111);
        EVAL_Q(2,0,qc200,qc201); EVAL_Q(2,1,qc210,qc211);
        EVAL_Q(3,0,qc300,qc301); EVAL_Q(3,1,qc310,qc311);
        #undef EVAL_Q
        auto txp = [&](int xs, int p, int l0, int l1, int r0, int r1) {
            int L = l1<l0?l1:l0, s0 = l1<l0?1:0, R = r1<r0?r1:r0, s2 = r1<r0?1:0;
            int tot = L + R;
            if (tot < best_dist) { best_dist=tot; best_u=u; best_s0=s0; best_s1=s0^xs; best_s2=s2; best_s3=s2^xs; }
        };
        txp(0,0,min(qc000+qc100,qc001+qc101),min(qc010+qc110,qc011+qc111),min(qc200+qc300,qc201+qc301),min(qc210+qc310,qc211+qc311));
        txp(0,1,min(qc000+qc101,qc001+qc100),min(qc010+qc111,qc011+qc110),min(qc200+qc301,qc201+qc300),min(qc210+qc311,qc211+qc310));
        txp(1,0,min(qc000+qc110,qc001+qc111),min(qc010+qc100,qc011+qc101),min(qc200+qc310,qc201+qc311),min(qc210+qc300,qc211+qc301));
        txp(1,1,min(qc000+qc111,qc001+qc110),min(qc010+qc101,qc011+qc100),min(qc200+qc311,qc201+qc310),min(qc210+qc301,qc211+qc300));
    }
    int qs_mask = best_s0 | (best_s1 << 1) | (best_s2 << 2) | (best_s3 << 3);
    int par = 0, bj = 0, bdel = 1 << 30;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int bit = C_BW16_BASE_U[best_u][i & 3] ^ ((qs_mask >> (i >> 2)) & 1);
        uint32_t pv = bit ? p1[i] : p0[i];
        par ^= (int)((pv >> 26) & 1u);
        int dl = (int)((pv >> 12) & 0x3FFFu);
        if (dl < bdel) { bdel = dl; bj = i; }
    }
    out_u = best_u; out_qs_mask = qs_mask; out_par = par; out_best_j = bj;
}

template <int SHIFT>
__device__ __forceinline__ int bw16_reconstruct_coord(int yi, int i, int bit, int par, int best_j) {
    constexpr int F = 1 << SHIFT;
    int w = yi - (bit ? F : 0);
    int x = (w + F) >> (SHIFT + 1);
    if (par && i == best_j) { int r = w - (x << (SHIFT + 1)); x += (r >= 0) ? 1 : -1; }
    return bit + (x << 1);
}

// ============================================================================
// 3. COMPACT ZERO-SPILL 1-THREAD-PER-BLOCK D6-FILTERED Q_Leech24<SHIFT>
//    Cuts V1's 1.8 KiB/thread local-mem footprint by 4x:
//      - Bit-packs (d_near : 12b | del_z : 14b | zp : 1b) into ONE uint32_t m_pk[24][4] (384 B total!)
//      - Drops z_near[24][4] & sgn_z[24][4] completely (recomputes ONLY 24 winning coords at end!)
//      - Packs Ptb[3] into 3 uint16_t bitmasks (6 bytes instead of 192 B!)
//      - Uses 6-XOR immediate z_par == h fast-exit (48.5% exit with ZERO 4-state DP!)
// ============================================================================
__device__ __forceinline__ int eval_leech_cw_pk(
    int h, int p, int wi, const uint32_t m_pk[24][4], int& out_tb_zf)
{
    const int INF = 1 << 28;
    int dp0 = 0, dp1 = INF, dp2 = INF, dp3 = INF;
    uint16_t bp_tb[6], bp_zf[6]; // 4 states x 1 bit = 4 bits per col!
    uint8_t czp[6]; // 2 bits per col
    for (int c = 0; c < 6; ++c) {
        int off = c << 2, s = C_H6_WORDS[wi][c];
        int nd0 = INF, nd1 = INF, nd2 = INF, nd3 = INF;
        int bt = 0, bz = 0, zp_pack = 0;
        #pragma unroll
        for (int tb = 0; tb < 2; ++tb) {
            uint8_t mask = C_MOG_COL_MASKS[p][s * 2 + tb];
            uint32_t v0 = m_pk[off][h + ((mask & 1) << 1)];
            uint32_t v1 = m_pk[off + 1][h + (((mask >> 1) & 1) << 1)];
            uint32_t v2 = m_pk[off + 2][h + (((mask >> 2) & 1) << 1)];
            uint32_t v3 = m_pk[off + 3][h + (((mask >> 3) & 1) << 1)];
            int bd = (int)((v0 & 0xFFFu) + (v1 & 0xFFFu) + (v2 & 0xFFFu) + (v3 & 0xFFFu));
            int md = (int)min(min((v0 >> 12) & 0x3FFFu, (v1 >> 12) & 0x3FFFu),
                              min((v2 >> 12) & 0x3FFFu, (v3 >> 12) & 0x3FFFu));
            int zp = (int)(((v0 ^ v1 ^ v2 ^ v3) >> 26) & 1u);
            zp_pack |= (zp << tb);
            int dpa[4] = {dp0, dp1, dp2, dp3};
            int nda[4] = {nd0, nd1, nd2, nd3};
            #pragma unroll
            for (int zf = 0; zf < 2; ++zf) {
                int zc = zp ^ zf, cost = zf ? (bd + md) : bd, xm = (tb << 1) | zc;
                #pragma unroll
                for (int ps = 0; ps < 4; ++ps) {
                    int ns = ps ^ xm, v = dpa[ps] + cost;
                    if (v < nda[ns]) {
                        nda[ns] = v;
                        bt = (bt & ~(1 << ns)) | (tb << ns);
                        bz = (bz & ~(1 << ns)) | (zf << ns);
                    }
                }
            }
            nd0 = nda[0]; nd1 = nda[1]; nd2 = nda[2]; nd3 = nda[3];
        }
        dp0 = nd0; dp1 = nd1; dp2 = nd2; dp3 = nd3;
        bp_tb[c] = (uint16_t)bt; bp_zf[c] = (uint16_t)bz; czp[c] = (uint8_t)zp_pack;
    }
    int st = (p << 1) | h;
    int res_pack = 0;
    for (int c = 5; c >= 0; --c) {
        int tb = (bp_tb[c] >> st) & 1;
        int zf = (bp_zf[c] >> st) & 1;
        res_pack |= (tb << c) | (zf << (6 + c));
        int zp = (czp[c] >> tb) & 1;
        st ^= ((tb << 1) | (zp ^ zf));
    }
    out_tb_zf = res_pack;
    int fa[4] = {dp0, dp1, dp2, dp3};
    return fa[(p << 1) | h];
}

template <int SHIFT>
__device__ void q_leech24_fast_dev(const int Y[24], int q_out[24]) {
    constexpr int F = 1 << SHIFT;
    constexpr int HALF = 1 << (SHIFT + 1);
    constexpr int STEP = 1 << (SHIFT + 2);
    // Single compact packed table: 24 * 4 * 4 = 384 B (vs 1,800 B in V1!)
    uint32_t m_pk[24][4];
    for (int i = 0; i < 24; ++i) {
        int yi = Y[i];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int w = yi - r * F;
            int z = (w + HALF) >> (SHIFT + 2);
            int rem = w - (z << (SHIFT + 2));
            int ar = rem < 0 ? -rem : rem;
            uint32_t dn = (uint32_t)(rem * rem);
            uint32_t dl = (uint32_t)((STEP - (ar << 1)) << (SHIFT + 2));
            m_pk[i][r] = dn | (dl << 12) | ((uint32_t)(z & 1) << 26);
        }
    }

    int sec_min[4];
    int best_lb = 1 << 28, best_id = 0;
    int16_t Pu[3][16], Ppen[3][16];
    uint16_t Ptb[3];

    auto build_sector_pairs = [&](int sec) {
        int h = sec >> 1, p = sec & 1;
        int16_t cu[6][4], ct[6][4]; uint8_t cb[6];
        for (int c = 0; c < 6; ++c) {
            int off = c << 2; uint8_t cbm = 0;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint8_t m0 = C_MOG_COL_MASKS[p][s * 2], m1 = C_MOG_COL_MASKS[p][s * 2 + 1];
                int b0 = (int)((m_pk[off][h+((m0&1)<<1)]&0xFFFu) + (m_pk[off+1][h+(((m0>>1)&1)<<1)]&0xFFFu) +
                               (m_pk[off+2][h+(((m0>>2)&1)<<1)]&0xFFFu) + (m_pk[off+3][h+(((m0>>3)&1)<<1)]&0xFFFu));
                int b1 = (int)((m_pk[off][h+((m1&1)<<1)]&0xFFFu) + (m_pk[off+1][h+(((m1>>1)&1)<<1)]&0xFFFu) +
                               (m_pk[off+2][h+(((m1>>2)&1)<<1)]&0xFFFu) + (m_pk[off+3][h+(((m1>>3)&1)<<1)]&0xFFFu));
                if (b0 <= b1) { cu[c][s] = (int16_t)b0; ct[c][s] = (int16_t)(b1 - b0); }
                else          { cu[c][s] = (int16_t)b1; ct[c][s] = (int16_t)(b0 - b1); cbm |= (1u << s); }
            }
            cb[c] = cbm;
        }
        for (int t = 0; t < 3; ++t) {
            int cA = t << 1, cB = cA + 1; uint16_t pm = 0;
            for (int sa = 0; sa < 4; ++sa) {
                int tba = (cb[cA] >> sa) & 1;
                for (int sb = 0; sb < 4; ++sb) {
                    int pid = (sa << 2) | sb;
                    Pu[t][pid] = (int16_t)(cu[cA][sa] + cu[cB][sb]);
                    Ppen[t][pid] = min(ct[cA][sa], ct[cB][sb]);
                    if (tba ^ ((cb[cB] >> sb) & 1)) pm |= (uint16_t)(1u << pid);
                }
            }
            Ptb[t] = pm;
        }
    };

    for (int sec = 0; sec < 4; ++sec) {
        build_sector_pairs(sec);
        int p = sec & 1, sm = 1 << 28;
        for (int wi = 0; wi < 64; ++wi) {
            int p0 = C_H6_PAIRS[wi][0], p1 = C_H6_PAIRS[wi][1], p2 = C_H6_PAIRS[wi][2];
            int u = (int)Pu[0][p0] + (int)Pu[1][p1] + (int)Pu[2][p2];
            int tp = ((Ptb[0] >> p0) ^ (Ptb[1] >> p1) ^ (Ptb[2] >> p2)) & 1;
            if (tp != p) u += (int)min(Ppen[0][p0], min(Ppen[1][p1], Ppen[2][p2]));
            if (u < sm) sm = u;
            if (u < best_lb) { best_lb = u; best_id = (sec << 6) | wi; }
        }
        sec_min[sec] = sm;
    }

    // 6-XOR immediate z_par == h fast-exit (48.5% exit with ZERO 4-state DP!)
    int win_sec = best_id >> 6, win_wi = best_id & 63;
    int h0 = win_sec >> 1, p0 = win_sec & 1;
    int best_tb_zf = 0;
    int tp_acc = 0, flip_c = 0, min_tpen = 1 << 28;
    for (int c = 0; c < 6; ++c) {
        int off = c << 2, s = C_H6_WORDS[win_wi][c];
        uint8_t m0 = C_MOG_COL_MASKS[p0][s * 2], m1 = C_MOG_COL_MASKS[p0][s * 2 + 1];
        int b0 = (int)((m_pk[off][h0+((m0&1)<<1)]&0xFFFu) + (m_pk[off+1][h0+(((m0>>1)&1)<<1)]&0xFFFu) +
                       (m_pk[off+2][h0+(((m0>>2)&1)<<1)]&0xFFFu) + (m_pk[off+3][h0+(((m0>>3)&1)<<1)]&0xFFFu));
        int b1 = (int)((m_pk[off][h0+((m1&1)<<1)]&0xFFFu) + (m_pk[off+1][h0+(((m1>>1)&1)<<1)]&0xFFFu) +
                       (m_pk[off+2][h0+(((m1>>2)&1)<<1)]&0xFFFu) + (m_pk[off+3][h0+(((m1>>3)&1)<<1)]&0xFFFu));
        int tb = (b1 < b0) ? 1 : 0;
        int pen = (b1 < b0) ? (b0 - b1) : (b1 - b0);
        best_tb_zf |= (tb << c); tp_acc ^= tb;
        if (pen < min_tpen) { min_tpen = pen; flip_c = c; }
    }
    if (tp_acc != p0) best_tb_zf ^= (1 << flip_c);
    int zp_tot = 0;
    for (int c = 0; c < 6; ++c) {
        int off = c << 2, s = C_H6_WORDS[win_wi][c];
        uint8_t mask = C_MOG_COL_MASKS[p0][s * 2 + ((best_tb_zf >> c) & 1)];
        uint32_t x = m_pk[off][h0+((mask&1)<<1)] ^ m_pk[off+1][h0+(((mask>>1)&1)<<1)] ^
                     m_pk[off+2][h0+(((mask>>2)&1)<<1)] ^ m_pk[off+3][h0+(((mask>>3)&1)<<1)];
        zp_tot ^= (int)((x >> 26) & 1u);
    }

    if (zp_tot != h0) {
        int best_valid = eval_leech_cw_pk(h0, p0, win_wi, m_pk, best_tb_zf);
        if (best_valid > best_lb) {
            for (int sec = 0; sec < 4; ++sec) {
                if (sec_min[sec] >= best_valid) continue;
                build_sector_pairs(sec);
                int h = sec >> 1, p = sec & 1;
                for (int wi = 0; wi < 64; ++wi) {
                    int id = (sec << 6) | wi;
                    if (id == best_id) continue;
                    int pp0 = C_H6_PAIRS[wi][0], pp1 = C_H6_PAIRS[wi][1], pp2 = C_H6_PAIRS[wi][2];
                    int u = (int)Pu[0][pp0] + (int)Pu[1][pp1] + (int)Pu[2][pp2];
                    int tp = ((Ptb[0] >> pp0) ^ (Ptb[1] >> pp1) ^ (Ptb[2] >> pp2)) & 1;
                    if (tp != p) u += (int)min(Ppen[0][pp0], min(Ppen[1][pp1], Ppen[2][pp2]));
                    if (u < best_valid) {
                        int tz = 0;
                        int d_ex = eval_leech_cw_pk(h, p, wi, m_pk, tz);
                        if (d_ex < best_valid) { best_valid = d_ex; win_sec = sec; win_wi = wi; best_tb_zf = tz; }
                    }
                }
            }
        }
    }

    // Reconstruct 24 output coordinates directly from Y[i] (ZERO z_near/sgn_z arrays!)
    int h = win_sec >> 1, p = win_sec & 1;
    for (int c = 0; c < 6; ++c) {
        int off = c << 2, s = C_H6_WORDS[win_wi][c];
        int tb = (best_tb_zf >> c) & 1, zf = (best_tb_zf >> (6 + c)) & 1;
        uint8_t mask = C_MOG_COL_MASKS[p][s * 2 + tb];
        int br = 0;
        if (zf) {
            int md = 1 << 28;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int res = h + (((mask >> r) & 1) << 1);
                int dl = (int)((m_pk[off + r][res] >> 12) & 0x3FFFu);
                if (dl < md) { md = dl; br = r; }
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int res = h + (((mask >> r) & 1) << 1);
            int w = Y[off + r] - res * F;
            int z = (w + HALF) >> (SHIFT + 2);
            if (zf && r == br) { int rem = w - (z << (SHIFT + 2)); z += (rem >= 0) ? 1 : -1; }
            q_out[off + r] = res + (z << 2);
        }
    }
}

// ============================================================================
// 4. GLOBAL KERNELS
// ============================================================================
extern "C" __global__ void kernel_flush_l2(uint32_t* __restrict__ buf, int n_words, uint32_t* __restrict__ sink) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (int i = tid; i < n_words; i += stride) { uint32_t v = buf[i] + 1u; buf[i] = v; acc ^= v; }
    if (tid == 0) *sink = acc;
}

extern "C" __global__ void kernel_fp16_scan(const uint16_t* __restrict__ db, const float* __restrict__ q, float* __restrict__ out, int N, int D) {
    extern __shared__ float sq_fp16[];
    for (int i = threadIdx.x; i < D; i += blockDim.x) sq_fp16[i] = q[i];
    __syncthreads();
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;
    float acc = 0.0f;
    for (int i = 0; i < D; ++i) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(db[(size_t)i * N + tid])); acc = fmaf(f, sq_fp16[i], acc); }
    out[tid] = acc;
}

template <int BITS>
__device__ __forceinline__ void zd_scan_impl(const uint32_t* __restrict__ packed, const float* __restrict__ q, float* __restrict__ out, int ng, int D) {
    extern __shared__ float sq_zd[];
    for (int i = threadIdx.x; i < D; i += blockDim.x) sq_zd[i] = q[i];
    __syncthreads();
    int tid = blockIdx.x * blockDim.x + threadIdx.x, g = tid >> 5, lane = tid & 31;
    if (g >= ng) return;
    const uint32_t* base = packed + (size_t)g * (size_t)D * BITS;
    const float bias = float(1 << (BITS - 1));
    float acc = 0.0f;
    for (int i = 0; i < D; ++i) acc = fmaf(float(unpack_w<BITS>(base + (size_t)i * BITS, lane)) - bias, sq_zd[i], acc);
    out[tid] = acc;
}
extern "C" __global__ void kernel_zd_3b(const uint32_t* p, const float* q, float* o, int ng, int D) { zd_scan_impl<3>(p, q, o, ng, D); }
extern "C" __global__ void kernel_zd_4b(const uint32_t* p, const float* q, float* o, int ng, int D) { zd_scan_impl<4>(p, q, o, ng, D); }

#define DEFINE_E8_K(NAME, K, HALF, UNPACK) \
extern "C" __global__ void NAME(const uint32_t* __restrict__ packed, const float* __restrict__ q, float* __restrict__ out, int ng, int D) { \
    extern __shared__ float sq_e8[]; \
    for (int i = threadIdx.x; i < D; i += blockDim.x) sq_e8[i] = q[i]; \
    __syncthreads(); \
    int tid = blockIdx.x * blockDim.x + threadIdx.x, g = tid >> 5, lane = tid & 31; \
    if (g >= ng) return; \
    constexpr int BW = (HALF) ? (8*(K)+4) : (8*(K)); \
    const int nb = D >> 3; const uint32_t* base = packed + (size_t)g * (size_t)nb * BW; \
    float acc = 0.0f; \
    for (int m = 0; m < nb; ++m) { \
        const uint32_t* ptr = base + (size_t)m * BW; int r[8], v0[8], qv[8]; UNPACK mul_G_E8_dev(r, v0); \
        int qo = m << 3; \
        if constexpr (!(HALF)) { q_e8_dev_ct<K>(v0, qv); _Pragma("unroll") for (int i=0;i<8;++i) acc = fmaf(float(v0[i]-(qv[i]<<(K))), sq_e8[qo+i], acc); } \
        else { int Yh[8]; _Pragma("unroll") for (int p=0;p<4;++p){int a=v0[2*p],b=v0[2*p+1];Yh[2*p]=(a+b)>>1;Yh[2*p+1]=(b-a)>>1;} q_e8_dev_ct<K>(Yh, qv); \
                _Pragma("unroll") for (int p=0;p<4;++p){int a=qv[2*p],b=qv[2*p+1];acc=fmaf(float(v0[2*p]-((a-b)<<(K))),sq_e8[qo+2*p],acc);acc=fmaf(float(v0[2*p+1]-((a+b)<<(K))),sq_e8[qo+2*p+1],acc);} } \
    } \
    out[tid] = acc; \
}
DEFINE_E8_K(kernel_e8_k2_h1, 2, 1, r[0] = unpack_w<3>(ptr + 0, lane); r[1] = unpack_w<2>(ptr + 3, lane); r[2] = unpack_w<2>(ptr + 5, lane); r[3] = unpack_w<3>(ptr + 7, lane); r[4] = unpack_w<2>(ptr + 10, lane); r[5] = unpack_w<3>(ptr + 12, lane); r[6] = unpack_w<3>(ptr + 15, lane); r[7] = unpack_w<2>(ptr + 18, lane);)
DEFINE_E8_K(kernel_e8_k3_h0, 3, 0, r[0] = unpack_w<3>(ptr + 0, lane); r[1] = unpack_w<3>(ptr + 3, lane); r[2] = unpack_w<3>(ptr + 6, lane); r[3] = unpack_w<3>(ptr + 9, lane); r[4] = unpack_w<3>(ptr + 12, lane); r[5] = unpack_w<3>(ptr + 15, lane); r[6] = unpack_w<3>(ptr + 18, lane); r[7] = unpack_w<3>(ptr + 21, lane);)
DEFINE_E8_K(kernel_e8_k3_h1, 3, 1, r[0] = unpack_w<4>(ptr + 0, lane); r[1] = unpack_w<3>(ptr + 4, lane); r[2] = unpack_w<3>(ptr + 7, lane); r[3] = unpack_w<4>(ptr + 10, lane); r[4] = unpack_w<3>(ptr + 14, lane); r[5] = unpack_w<4>(ptr + 17, lane); r[6] = unpack_w<4>(ptr + 21, lane); r[7] = unpack_w<3>(ptr + 25, lane);)

#define DEFINE_BW16_K(NAME, K, HALF, UNPACK) \
extern "C" __global__ void NAME(const uint32_t* __restrict__ packed, const float* __restrict__ q, float* __restrict__ out, int ng, int D) { \
    extern __shared__ float sq_bw[]; \
    for (int i = threadIdx.x; i < D; i += blockDim.x) sq_bw[i] = q[i]; \
    __syncthreads(); \
    int tid = blockIdx.x * blockDim.x + threadIdx.x, g = tid >> 5, lane = tid & 31; \
    if (g >= ng) return; \
    constexpr int BW = (HALF) ? (16*(K)+8) : (16*(K)); \
    const int nb = D >> 4; const uint32_t* base = packed + (size_t)g * (size_t)nb * BW; \
    float acc = 0.0f; \
    for (int m = 0; m < nb; ++m) { \
        const uint32_t* ptr = base + (size_t)m * BW; int r[16], v0[16]; UNPACK mul_G_BW16_dev(r, v0); \
        int qo = m << 4, bu, qsm, pr, bj; \
        if constexpr (!(HALF)) { \
            q_bw16_solve_ct<K>(v0, bu, qsm, pr, bj); \
            _Pragma("unroll") for (int i=0;i<16;++i) { \
                int bit = C_BW16_BASE_U[bu][i&3] ^ ((qsm>>(i>>2))&1); \
                int qi = bw16_reconstruct_coord<K>(v0[i], i, bit, pr, bj); \
                acc = fmaf(float(v0[i] - (qi << (K))), sq_bw[qo + i], acc); \
            } \
        } else { \
            int Y[16]; _Pragma("unroll") for (int p=0;p<8;++p){int a=v0[2*p],b=v0[2*p+1];Y[2*p]=a+b;Y[2*p+1]=b-a;} \
            q_bw16_solve_ct<(K)+1>(Y, bu, qsm, pr, bj); \
            _Pragma("unroll") for (int p=0;p<8;++p) { \
                int i0=2*p, i1=2*p+1; \
                int b0 = C_BW16_BASE_U[bu][i0&3]^((qsm>>(i0>>2))&1), b1 = C_BW16_BASE_U[bu][i1&3]^((qsm>>(i1>>2))&1); \
                int qa = bw16_reconstruct_coord<(K)+1>(Y[i0], i0, b0, pr, bj); \
                int qb = bw16_reconstruct_coord<(K)+1>(Y[i1], i1, b1, pr, bj); \
                acc = fmaf(float(v0[i0] - ((qa - qb) << (K))), sq_bw[qo + i0], acc); \
                acc = fmaf(float(v0[i1] - ((qa + qb) << (K))), sq_bw[qo + i1], acc); \
            } \
        } \
    } \
    out[tid] = acc; \
}
DEFINE_BW16_K(kernel_bw16_k2_h1, 2, 1, r[0] = unpack_w<2>(ptr + 0, lane); r[1] = unpack_w<3>(ptr + 2, lane); r[2] = unpack_w<3>(ptr + 5, lane); r[3] = unpack_w<2>(ptr + 8, lane); r[4] = unpack_w<3>(ptr + 10, lane); r[5] = unpack_w<2>(ptr + 13, lane); r[6] = unpack_w<2>(ptr + 15, lane); r[7] = unpack_w<3>(ptr + 17, lane); r[8] = unpack_w<3>(ptr + 20, lane); r[9] = unpack_w<2>(ptr + 23, lane); r[10] = unpack_w<2>(ptr + 25, lane); r[11] = unpack_w<3>(ptr + 27, lane); r[12] = unpack_w<2>(ptr + 30, lane); r[13] = unpack_w<3>(ptr + 32, lane); r[14] = unpack_w<3>(ptr + 35, lane); r[15] = unpack_w<2>(ptr + 38, lane);)
DEFINE_BW16_K(kernel_bw16_k3_h0, 3, 0, r[0] = unpack_w<3>(ptr + 0, lane); r[1] = unpack_w<3>(ptr + 3, lane); r[2] = unpack_w<3>(ptr + 6, lane); r[3] = unpack_w<3>(ptr + 9, lane); r[4] = unpack_w<3>(ptr + 12, lane); r[5] = unpack_w<3>(ptr + 15, lane); r[6] = unpack_w<3>(ptr + 18, lane); r[7] = unpack_w<3>(ptr + 21, lane); r[8] = unpack_w<3>(ptr + 24, lane); r[9] = unpack_w<3>(ptr + 27, lane); r[10] = unpack_w<3>(ptr + 30, lane); r[11] = unpack_w<3>(ptr + 33, lane); r[12] = unpack_w<3>(ptr + 36, lane); r[13] = unpack_w<3>(ptr + 39, lane); r[14] = unpack_w<3>(ptr + 42, lane); r[15] = unpack_w<3>(ptr + 45, lane);)
DEFINE_BW16_K(kernel_bw16_k3_h1, 3, 1, r[0] = unpack_w<3>(ptr + 0, lane); r[1] = unpack_w<4>(ptr + 3, lane); r[2] = unpack_w<4>(ptr + 7, lane); r[3] = unpack_w<3>(ptr + 11, lane); r[4] = unpack_w<4>(ptr + 14, lane); r[5] = unpack_w<3>(ptr + 18, lane); r[6] = unpack_w<3>(ptr + 21, lane); r[7] = unpack_w<4>(ptr + 24, lane); r[8] = unpack_w<4>(ptr + 28, lane); r[9] = unpack_w<3>(ptr + 32, lane); r[10] = unpack_w<3>(ptr + 35, lane); r[11] = unpack_w<4>(ptr + 38, lane); r[12] = unpack_w<3>(ptr + 42, lane); r[13] = unpack_w<4>(ptr + 45, lane); r[14] = unpack_w<4>(ptr + 49, lane); r[15] = unpack_w<3>(ptr + 53, lane);)

#define DEFINE_LEECH24_K(NAME, K, HALF, UNPACK) \
extern "C" __global__ void NAME(const uint32_t* __restrict__ packed, const float* __restrict__ q, float* __restrict__ out, int ng, int D) { \
    extern __shared__ float sq_l24[]; \
    for (int i = threadIdx.x; i < D; i += blockDim.x) sq_l24[i] = q[i]; \
    __syncthreads(); \
    int tid = blockIdx.x * blockDim.x + threadIdx.x, g = tid >> 5, lane = tid & 31; \
    if (g >= ng) return; \
    constexpr int BW = (HALF) ? (24*(K)+12) : (24*(K)); \
    const int nb = D / 24; const uint32_t* base = packed + (size_t)g * (size_t)nb * BW; \
    float acc = 0.0f; \
    for (int m = 0; m < nb; ++m) { \
        const uint32_t* ptr = base + (size_t)m * BW; int r[24], v0[24], qv[24]; UNPACK mul_G_L24_dev(r, v0); \
        int qo = m * 24; \
        if constexpr (!(HALF)) { \
            q_leech24_fast_dev<K>(v0, qv); \
            _Pragma("unroll") for (int i=0;i<24;++i) acc = fmaf(float(v0[i]-(qv[i]<<(K))), sq_l24[qo+i], acc); \
        } else { \
            int Yh[24]; _Pragma("unroll") for (int p=0;p<12;++p){int a=v0[2*p],b=v0[2*p+1];Yh[2*p]=(a+b)>>1;Yh[2*p+1]=(b-a)>>1;} \
            q_leech24_fast_dev<K>(Yh, qv); \
            _Pragma("unroll") for (int p=0;p<12;++p){int a=qv[2*p],b=qv[2*p+1];acc=fmaf(float(v0[2*p]-((a-b)<<(K))),sq_l24[qo+2*p],acc);acc=fmaf(float(v0[2*p+1]-((a+b)<<(K))),sq_l24[qo+2*p+1],acc);} \
        } \
    } \
    out[tid] = acc; \
}
DEFINE_LEECH24_K(kernel_leech24_k2_h1, 2, 1, r[0] = unpack_w<3>(ptr + 0, lane); r[1] = unpack_w<2>(ptr + 3, lane); r[2] = unpack_w<2>(ptr + 5, lane); r[3] = unpack_w<3>(ptr + 7, lane); r[4] = unpack_w<2>(ptr + 10, lane); r[5] = unpack_w<3>(ptr + 12, lane); r[6] = unpack_w<3>(ptr + 15, lane); r[7] = unpack_w<2>(ptr + 18, lane); r[8] = unpack_w<2>(ptr + 20, lane); r[9] = unpack_w<3>(ptr + 22, lane); r[10] = unpack_w<3>(ptr + 25, lane); r[11] = unpack_w<2>(ptr + 28, lane); r[12] = unpack_w<3>(ptr + 30, lane); r[13] = unpack_w<2>(ptr + 33, lane); r[14] = unpack_w<2>(ptr + 35, lane); r[15] = unpack_w<3>(ptr + 37, lane); r[16] = unpack_w<3>(ptr + 40, lane); r[17] = unpack_w<2>(ptr + 43, lane); r[18] = unpack_w<2>(ptr + 45, lane); r[19] = unpack_w<3>(ptr + 47, lane); r[20] = unpack_w<2>(ptr + 50, lane); r[21] = unpack_w<3>(ptr + 52, lane); r[22] = unpack_w<3>(ptr + 55, lane); r[23] = unpack_w<2>(ptr + 58, lane);)
DEFINE_LEECH24_K(kernel_leech24_k3_h0, 3, 0, r[0] = unpack_w<3>(ptr + 0, lane); r[1] = unpack_w<3>(ptr + 3, lane); r[2] = unpack_w<3>(ptr + 6, lane); r[3] = unpack_w<3>(ptr + 9, lane); r[4] = unpack_w<3>(ptr + 12, lane); r[5] = unpack_w<3>(ptr + 15, lane); r[6] = unpack_w<3>(ptr + 18, lane); r[7] = unpack_w<3>(ptr + 21, lane); r[8] = unpack_w<3>(ptr + 24, lane); r[9] = unpack_w<3>(ptr + 27, lane); r[10] = unpack_w<3>(ptr + 30, lane); r[11] = unpack_w<3>(ptr + 33, lane); r[12] = unpack_w<3>(ptr + 36, lane); r[13] = unpack_w<3>(ptr + 39, lane); r[14] = unpack_w<3>(ptr + 42, lane); r[15] = unpack_w<3>(ptr + 45, lane); r[16] = unpack_w<3>(ptr + 48, lane); r[17] = unpack_w<3>(ptr + 51, lane); r[18] = unpack_w<3>(ptr + 54, lane); r[19] = unpack_w<3>(ptr + 57, lane); r[20] = unpack_w<3>(ptr + 60, lane); r[21] = unpack_w<3>(ptr + 63, lane); r[22] = unpack_w<3>(ptr + 66, lane); r[23] = unpack_w<3>(ptr + 69, lane);)
DEFINE_LEECH24_K(kernel_leech24_k3_h1, 3, 1, r[0] = unpack_w<4>(ptr + 0, lane); r[1] = unpack_w<3>(ptr + 4, lane); r[2] = unpack_w<3>(ptr + 7, lane); r[3] = unpack_w<4>(ptr + 10, lane); r[4] = unpack_w<3>(ptr + 14, lane); r[5] = unpack_w<4>(ptr + 17, lane); r[6] = unpack_w<4>(ptr + 21, lane); r[7] = unpack_w<3>(ptr + 25, lane); r[8] = unpack_w<3>(ptr + 28, lane); r[9] = unpack_w<4>(ptr + 31, lane); r[10] = unpack_w<4>(ptr + 35, lane); r[11] = unpack_w<3>(ptr + 39, lane); r[12] = unpack_w<4>(ptr + 42, lane); r[13] = unpack_w<3>(ptr + 46, lane); r[14] = unpack_w<3>(ptr + 49, lane); r[15] = unpack_w<4>(ptr + 52, lane); r[16] = unpack_w<4>(ptr + 56, lane); r[17] = unpack_w<3>(ptr + 60, lane); r[18] = unpack_w<3>(ptr + 63, lane); r[19] = unpack_w<4>(ptr + 66, lane); r[20] = unpack_w<3>(ptr + 70, lane); r[21] = unpack_w<4>(ptr + 73, lane); r[22] = unpack_w<4>(ptr + 77, lane); r[23] = unpack_w<3>(ptr + 81, lane);)

extern "C" __global__ void kernel_verify_v3(const uint32_t* __restrict__ packed, int16_t* __restrict__ out_u, int ng, int lat_id, int k, int half_rate) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x, g = tid >> 5, lane = tid & 31;
    if (g >= ng) return;
    if (lat_id == 1) {
        int BW = half_rate ? (8*k+4) : (8*k); const uint32_t* ptr = packed + (size_t)g * BW;
        int r[8], v0[8], qv[8], u[8];
        if (k==2&&half_rate) { r[0] = unpack_w<3>(ptr + 0, lane); r[1] = unpack_w<2>(ptr + 3, lane); r[2] = unpack_w<2>(ptr + 5, lane); r[3] = unpack_w<3>(ptr + 7, lane); r[4] = unpack_w<2>(ptr + 10, lane); r[5] = unpack_w<3>(ptr + 12, lane); r[6] = unpack_w<3>(ptr + 15, lane); r[7] = unpack_w<2>(ptr + 18, lane); mul_G_E8_dev(r,v0); int Yh[8]; for(int p=0;p<4;++p){Yh[2*p]=(v0[2*p]+v0[2*p+1])>>1;Yh[2*p+1]=(v0[2*p+1]-v0[2*p])>>1;} q_e8_dev_ct<2>(Yh,qv); for(int p=0;p<4;++p){u[2*p]=v0[2*p]-((qv[2*p]-qv[2*p+1])<<2);u[2*p+1]=v0[2*p+1]-((qv[2*p]+qv[2*p+1])<<2);} }
        else if (k==3&&!half_rate) { r[0] = unpack_w<3>(ptr + 0, lane); r[1] = unpack_w<3>(ptr + 3, lane); r[2] = unpack_w<3>(ptr + 6, lane); r[3] = unpack_w<3>(ptr + 9, lane); r[4] = unpack_w<3>(ptr + 12, lane); r[5] = unpack_w<3>(ptr + 15, lane); r[6] = unpack_w<3>(ptr + 18, lane); r[7] = unpack_w<3>(ptr + 21, lane); mul_G_E8_dev(r,v0); q_e8_dev_ct<3>(v0,qv); for(int i=0;i<8;++i) u[i]=v0[i]-(qv[i]<<3); }
        else { r[0] = unpack_w<4>(ptr + 0, lane); r[1] = unpack_w<3>(ptr + 4, lane); r[2] = unpack_w<3>(ptr + 7, lane); r[3] = unpack_w<4>(ptr + 10, lane); r[4] = unpack_w<3>(ptr + 14, lane); r[5] = unpack_w<4>(ptr + 17, lane); r[6] = unpack_w<4>(ptr + 21, lane); r[7] = unpack_w<3>(ptr + 25, lane); mul_G_E8_dev(r,v0); int Yh[8]; for(int p=0;p<4;++p){Yh[2*p]=(v0[2*p]+v0[2*p+1])>>1;Yh[2*p+1]=(v0[2*p+1]-v0[2*p])>>1;} q_e8_dev_ct<3>(Yh,qv); for(int p=0;p<4;++p){u[2*p]=v0[2*p]-((qv[2*p]-qv[2*p+1])<<3);u[2*p+1]=v0[2*p+1]-((qv[2*p]+qv[2*p+1])<<3);} }
        for (int i=0;i<8;++i) out_u[tid*8+i] = (int16_t)u[i];
    } else if (lat_id == 2) {
        int BW = half_rate ? (16*k+8) : (16*k); const uint32_t* ptr = packed + (size_t)g * BW;
        int r[16], v0[16], u[16], bu, qsm, pr, bj;
        if (k==2&&half_rate) { r[0] = unpack_w<2>(ptr + 0, lane); r[1] = unpack_w<3>(ptr + 2, lane); r[2] = unpack_w<3>(ptr + 5, lane); r[3] = unpack_w<2>(ptr + 8, lane); r[4] = unpack_w<3>(ptr + 10, lane); r[5] = unpack_w<2>(ptr + 13, lane); r[6] = unpack_w<2>(ptr + 15, lane); r[7] = unpack_w<3>(ptr + 17, lane); r[8] = unpack_w<3>(ptr + 20, lane); r[9] = unpack_w<2>(ptr + 23, lane); r[10] = unpack_w<2>(ptr + 25, lane); r[11] = unpack_w<3>(ptr + 27, lane); r[12] = unpack_w<2>(ptr + 30, lane); r[13] = unpack_w<3>(ptr + 32, lane); r[14] = unpack_w<3>(ptr + 35, lane); r[15] = unpack_w<2>(ptr + 38, lane); mul_G_BW16_dev(r,v0); int Y[16]; for(int p=0;p<8;++p){Y[2*p]=v0[2*p]+v0[2*p+1];Y[2*p+1]=v0[2*p+1]-v0[2*p];} q_bw16_solve_ct<3>(Y,bu,qsm,pr,bj); for(int p=0;p<8;++p){int i0=2*p,i1=2*p+1;int qa=bw16_reconstruct_coord<3>(Y[i0],i0,C_BW16_BASE_U[bu][i0&3]^((qsm>>(i0>>2))&1),pr,bj),qb=bw16_reconstruct_coord<3>(Y[i1],i1,C_BW16_BASE_U[bu][i1&3]^((qsm>>(i1>>2))&1),pr,bj);u[i0]=v0[i0]-((qa-qb)<<2);u[i1]=v0[i1]-((qa+qb)<<2);} }
        else if (k==3&&!half_rate) { r[0] = unpack_w<3>(ptr + 0, lane); r[1] = unpack_w<3>(ptr + 3, lane); r[2] = unpack_w<3>(ptr + 6, lane); r[3] = unpack_w<3>(ptr + 9, lane); r[4] = unpack_w<3>(ptr + 12, lane); r[5] = unpack_w<3>(ptr + 15, lane); r[6] = unpack_w<3>(ptr + 18, lane); r[7] = unpack_w<3>(ptr + 21, lane); r[8] = unpack_w<3>(ptr + 24, lane); r[9] = unpack_w<3>(ptr + 27, lane); r[10] = unpack_w<3>(ptr + 30, lane); r[11] = unpack_w<3>(ptr + 33, lane); r[12] = unpack_w<3>(ptr + 36, lane); r[13] = unpack_w<3>(ptr + 39, lane); r[14] = unpack_w<3>(ptr + 42, lane); r[15] = unpack_w<3>(ptr + 45, lane); mul_G_BW16_dev(r,v0); q_bw16_solve_ct<3>(v0,bu,qsm,pr,bj); for(int i=0;i<16;++i){int qi=bw16_reconstruct_coord<3>(v0[i],i,C_BW16_BASE_U[bu][i&3]^((qsm>>(i>>2))&1),pr,bj);u[i]=v0[i]-(qi<<3);} }
        else { r[0] = unpack_w<3>(ptr + 0, lane); r[1] = unpack_w<4>(ptr + 3, lane); r[2] = unpack_w<4>(ptr + 7, lane); r[3] = unpack_w<3>(ptr + 11, lane); r[4] = unpack_w<4>(ptr + 14, lane); r[5] = unpack_w<3>(ptr + 18, lane); r[6] = unpack_w<3>(ptr + 21, lane); r[7] = unpack_w<4>(ptr + 24, lane); r[8] = unpack_w<4>(ptr + 28, lane); r[9] = unpack_w<3>(ptr + 32, lane); r[10] = unpack_w<3>(ptr + 35, lane); r[11] = unpack_w<4>(ptr + 38, lane); r[12] = unpack_w<3>(ptr + 42, lane); r[13] = unpack_w<4>(ptr + 45, lane); r[14] = unpack_w<4>(ptr + 49, lane); r[15] = unpack_w<3>(ptr + 53, lane); mul_G_BW16_dev(r,v0); int Y[16]; for(int p=0;p<8;++p){Y[2*p]=v0[2*p]+v0[2*p+1];Y[2*p+1]=v0[2*p+1]-v0[2*p];} q_bw16_solve_ct<4>(Y,bu,qsm,pr,bj); for(int p=0;p<8;++p){int i0=2*p,i1=2*p+1;int qa=bw16_reconstruct_coord<4>(Y[i0],i0,C_BW16_BASE_U[bu][i0&3]^((qsm>>(i0>>2))&1),pr,bj),qb=bw16_reconstruct_coord<4>(Y[i1],i1,C_BW16_BASE_U[bu][i1&3]^((qsm>>(i1>>2))&1),pr,bj);u[i0]=v0[i0]-((qa-qb)<<3);u[i1]=v0[i1]-((qa+qb)<<3);} }
        for (int i=0;i<16;++i) out_u[tid*16+i] = (int16_t)u[i];
    } else if (lat_id == 3) {
        int BW = half_rate ? (24*k+12) : (24*k); const uint32_t* ptr = packed + (size_t)g * BW;
        int r[24], v0[24], qv[24], u[24];
        if (k==2&&half_rate) { r[0] = unpack_w<3>(ptr + 0, lane); r[1] = unpack_w<2>(ptr + 3, lane); r[2] = unpack_w<2>(ptr + 5, lane); r[3] = unpack_w<3>(ptr + 7, lane); r[4] = unpack_w<2>(ptr + 10, lane); r[5] = unpack_w<3>(ptr + 12, lane); r[6] = unpack_w<3>(ptr + 15, lane); r[7] = unpack_w<2>(ptr + 18, lane); r[8] = unpack_w<2>(ptr + 20, lane); r[9] = unpack_w<3>(ptr + 22, lane); r[10] = unpack_w<3>(ptr + 25, lane); r[11] = unpack_w<2>(ptr + 28, lane); r[12] = unpack_w<3>(ptr + 30, lane); r[13] = unpack_w<2>(ptr + 33, lane); r[14] = unpack_w<2>(ptr + 35, lane); r[15] = unpack_w<3>(ptr + 37, lane); r[16] = unpack_w<3>(ptr + 40, lane); r[17] = unpack_w<2>(ptr + 43, lane); r[18] = unpack_w<2>(ptr + 45, lane); r[19] = unpack_w<3>(ptr + 47, lane); r[20] = unpack_w<2>(ptr + 50, lane); r[21] = unpack_w<3>(ptr + 52, lane); r[22] = unpack_w<3>(ptr + 55, lane); r[23] = unpack_w<2>(ptr + 58, lane); mul_G_L24_dev(r,v0); int Yh[24]; for(int p=0;p<12;++p){Yh[2*p]=(v0[2*p]+v0[2*p+1])>>1;Yh[2*p+1]=(v0[2*p+1]-v0[2*p])>>1;} q_leech24_fast_dev<2>(Yh,qv); for(int p=0;p<12;++p){u[2*p]=v0[2*p]-((qv[2*p]-qv[2*p+1])<<2);u[2*p+1]=v0[2*p+1]-((qv[2*p]+qv[2*p+1])<<2);} }
        else if (k==3&&!half_rate) { r[0] = unpack_w<3>(ptr + 0, lane); r[1] = unpack_w<3>(ptr + 3, lane); r[2] = unpack_w<3>(ptr + 6, lane); r[3] = unpack_w<3>(ptr + 9, lane); r[4] = unpack_w<3>(ptr + 12, lane); r[5] = unpack_w<3>(ptr + 15, lane); r[6] = unpack_w<3>(ptr + 18, lane); r[7] = unpack_w<3>(ptr + 21, lane); r[8] = unpack_w<3>(ptr + 24, lane); r[9] = unpack_w<3>(ptr + 27, lane); r[10] = unpack_w<3>(ptr + 30, lane); r[11] = unpack_w<3>(ptr + 33, lane); r[12] = unpack_w<3>(ptr + 36, lane); r[13] = unpack_w<3>(ptr + 39, lane); r[14] = unpack_w<3>(ptr + 42, lane); r[15] = unpack_w<3>(ptr + 45, lane); r[16] = unpack_w<3>(ptr + 48, lane); r[17] = unpack_w<3>(ptr + 51, lane); r[18] = unpack_w<3>(ptr + 54, lane); r[19] = unpack_w<3>(ptr + 57, lane); r[20] = unpack_w<3>(ptr + 60, lane); r[21] = unpack_w<3>(ptr + 63, lane); r[22] = unpack_w<3>(ptr + 66, lane); r[23] = unpack_w<3>(ptr + 69, lane); mul_G_L24_dev(r,v0); q_leech24_fast_dev<3>(v0,qv); for(int i=0;i<24;++i) u[i]=v0[i]-(qv[i]<<3); }
        else { r[0] = unpack_w<4>(ptr + 0, lane); r[1] = unpack_w<3>(ptr + 4, lane); r[2] = unpack_w<3>(ptr + 7, lane); r[3] = unpack_w<4>(ptr + 10, lane); r[4] = unpack_w<3>(ptr + 14, lane); r[5] = unpack_w<4>(ptr + 17, lane); r[6] = unpack_w<4>(ptr + 21, lane); r[7] = unpack_w<3>(ptr + 25, lane); r[8] = unpack_w<3>(ptr + 28, lane); r[9] = unpack_w<4>(ptr + 31, lane); r[10] = unpack_w<4>(ptr + 35, lane); r[11] = unpack_w<3>(ptr + 39, lane); r[12] = unpack_w<4>(ptr + 42, lane); r[13] = unpack_w<3>(ptr + 46, lane); r[14] = unpack_w<3>(ptr + 49, lane); r[15] = unpack_w<4>(ptr + 52, lane); r[16] = unpack_w<4>(ptr + 56, lane); r[17] = unpack_w<3>(ptr + 60, lane); r[18] = unpack_w<3>(ptr + 63, lane); r[19] = unpack_w<4>(ptr + 66, lane); r[20] = unpack_w<3>(ptr + 70, lane); r[21] = unpack_w<4>(ptr + 73, lane); r[22] = unpack_w<4>(ptr + 77, lane); r[23] = unpack_w<3>(ptr + 81, lane); mul_G_L24_dev(r,v0); int Yh[24]; for(int p=0;p<12;++p){Yh[2*p]=(v0[2*p]+v0[2*p+1])>>1;Yh[2*p+1]=(v0[2*p+1]-v0[2*p])>>1;} q_leech24_fast_dev<3>(Yh,qv); for(int p=0;p<12;++p){u[2*p]=v0[2*p]-((qv[2*p]-qv[2*p+1])<<3);u[2*p+1]=v0[2*p+1]-((qv[2*p]+qv[2*p+1])<<3);} }
        for (int i=0;i<24;++i) out_u[tid*24+i] = (int16_t)u[i];
    }
}
