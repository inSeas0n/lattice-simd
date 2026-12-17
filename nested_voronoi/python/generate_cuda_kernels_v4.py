"""Generate V4 Ultimate Zero-Spill sm_89 NVRTC CUDA Kernels (nested_voronoi/cuda/lattice_sm89_kernels_v4.cu):
  - Baselines: V3 FP16-Dense, V4 Vectorized half2/uint4 FP16-Dense, V3 Z^D-3b/4b
  - E8 V4: half-shift duality (single-shift h=0<->h=1), shift-free max_ad/min_ad, direct residual dot,
    uint4 128-bit vectorized loads (plus coalesced SMEM staging shootout variant)
  - BW16 V4: quarter-streaming register-cut (<= 56 regs vs V3 119 regs), constexpr BW16_BASE_U,
    lop3.b32 3-input XOR parity, packed d0_pk[4] + x0_par_mask direct residual dot (plus 4-lane sub-warp shootout)
  - Leech24 V4 6-Way Exact Shootout (all 0-spill, 100% V3 wire-format compatible, 100% exact Voronoi CVP):
      1. L24_Warp32_P4_Branchless    : 32-lane warp-cooperative branchless exact 4-state P4 trellis
      2. L24_Warp32_D6Pruned         : 32-lane warp-cooperative D6-pruned exact P4 trellis (~50% uniform fast-exit)
      3. L24_SubWarp16_P4_Branchless : 16-lane sub-warp (2 vecs/warp) branchless exact P4 trellis
      4. L24_SubWarp8_P4_Branchless  : 8-lane sub-warp (4 vecs/warp) branchless exact P4 trellis
      5. L24_UniformWarp_Lop3BDD     : 32-lane warp lop3.b32 Golay G24 BDD-pruned exact trellis
      6. L24_Thread1_Reg_D6          : 1-thread-per-vector (32 vecs/warp!), 0 shuffles, bank-conflict-free s_Y[12][128] + s_col[24][128],
                                       half-shift duality + MOG complement diff[r] + GF(4) Latin-square H6 (ic = ia^blk^perm[ib])
                                       + top-6 reg cache (99.9%+ hit!) + 4-reg bit-packed exact 4-state DP + exact rescan safety net!
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def fmt_c_arr(ctype: str, name: str, arr: list[int], hex_fmt: bool = False) -> str:
    vals = ", ".join(f"0x{x:X}u" if hex_fmt else str(x) for x in arr)
    return f"__constant__ {ctype} {name}[{len(arr)}] = {{{vals}}};\n"


def emit_mul_G_dev(fn_name: str, G: list[list[int]]) -> str:
    d = len(G)
    lines = [f"__device__ __forceinline__ void {fn_name}(const int r[{d}], int v0[{d}]) {{"]
    for col in range(d):
        terms: list[str] = []
        for row in range(d):
            val = G[row][col]
            if val == 0:
                continue
            if val == 1:
                terms.append(f"r[{row}]")
            elif val == 2:
                terms.append(f"(r[{row}] << 1)")
            elif val == 4:
                terms.append(f"(r[{row}] << 2)")
            elif val == 8:
                terms.append(f"(r[{row}] << 3)")
            else:
                terms.append(f"(r[{row}] * {val})")
        lines.append(f"    v0[{col}] = {' + '.join(terms)};")
    lines.append("}\n")
    return "\n".join(lines)


def emit_mul_G_L24_to_smem(G: list[list[int]]) -> str:
    """Emit pair-streaming Leech24 G*r -> int16_t s_Y_row[24] (eliminates v0[24] register array!)."""
    d = len(G)
    assert d == 24
    lines = [
        "template <int HALF>",
        "__device__ __forceinline__ void mul_G_L24_to_smem(const int r[24], int16_t dst[24]) {",
    ]
    for p in range(12):
        exprs: list[str] = []
        for col in (2 * p, 2 * p + 1):
            terms: list[str] = []
            for row in range(d):
                val = G[row][col]
                if val == 0:
                    continue
                if val == 1:
                    terms.append(f"r[{row}]")
                elif val == 2:
                    terms.append(f"(r[{row}] << 1)")
                elif val == 4:
                    terms.append(f"(r[{row}] << 2)")
                elif val == 8:
                    terms.append(f"(r[{row}] << 3)")
                else:
                    terms.append(f"(r[{row}] * {val})")
            exprs.append(" + ".join(terms))
        lines.append(f"    {{ int a = {exprs[0]}; int b = {exprs[1]};")
        lines.append(f"      if constexpr (!HALF) {{ dst[{2*p}] = (int16_t)a; dst[{2*p+1}] = (int16_t)b; }}")
        lines.append(f"      else {{ dst[{2*p}] = (int16_t)((a + b) >> 1); dst[{2*p+1}] = (int16_t)((b - a) >> 1); }} }}")
    lines.append("}\n")
    return "\n".join(lines)


def emit_mul_G_L24_to_packed_smem(G: list[list[int]]) -> str:
    """Emit 4-coord column-streaming Leech24 G*r -> bank-conflict-free s_Y[6][128] (4x uint8 mod 64 per uint32).
    Exact invariance for K in {2,3}: adding 64*m shifts z by 4m (K=2) or 2m (K=3), preserving rem and z&1!"""
    d = len(G)
    assert d == 24
    lines = [
        "template <int HALF>",
        "__device__ __forceinline__ void mul_G_L24_to_packed_smem(const int r[24], uint32_t s_Y[6][128], int tid) {",
    ]
    for c in range(6):
        col_exprs: list[str] = []
        for col in range(4 * c, 4 * c + 4):
            terms: list[str] = []
            for row in range(d):
                val = G[row][col]
                if val == 0:
                    continue
                if val == 1:
                    terms.append(f"r[{row}]")
                elif val == 2:
                    terms.append(f"(r[{row}] << 1)")
                elif val == 4:
                    terms.append(f"(r[{row}] << 2)")
                elif val == 8:
                    terms.append(f"(r[{row}] << 3)")
                else:
                    terms.append(f"(r[{row}] * {val})")
            col_exprs.append(" + ".join(terms))
        lines.append(f"    {{ int a0 = {col_exprs[0]}; int b0 = {col_exprs[1]};")
        lines.append(f"      int a1 = {col_exprs[2]}; int b1 = {col_exprs[3]};")
        lines.append("      uint32_t y0 = (uint32_t)(HALF ? ((a0 + b0) >> 1) : a0) & 63u;")
        lines.append("      uint32_t y1 = (uint32_t)(HALF ? ((b0 - a0) >> 1) : b0) & 63u;")
        lines.append("      uint32_t y2 = (uint32_t)(HALF ? ((a1 + b1) >> 1) : a1) & 63u;")
        lines.append("      uint32_t y3 = (uint32_t)(HALF ? ((b1 - a1) >> 1) : b1) & 63u;")
        lines.append(f"      s_Y[{c}][tid] = y0 | (y1 << 8) | (y2 << 16) | (y3 << 24); }}")
    lines.append("}\n")
    return "\n".join(lines)


def emit_unpack_u4(hd: list[int], k: int, half: int, arr_name: str = "r") -> str:
    """Emit streaming u32x4 (128-bit) vectorized loads (<=2 live u32x4s at once) + lane extraction."""
    widths = [(k + (1 if dval == 2 else 0)) if half else k for dval in hd]
    total_w = sum(widths)
    assert total_w % 4 == 0, f"Expected BW divisible by 4, got {total_w}"
    lines: list[str] = []
    loaded: set[int] = set()
    comps = ("x", "y", "z", "w")
    off = 0
    for j, w in enumerate(widths):
        for b in range(w):
            q = (off + b) >> 2
            if q not in loaded:
                lines.append(f"u32x4 _u{q} = ((const u32x4*)ptr)[{q}];")
                loaded.add(q)
        parts = [f"(int)((_u{off >> 2}.{comps[off & 3]} >> lane) & 1u)"]
        for b in range(1, w):
            idx = off + b
            parts.append(f"((int)((_u{idx >> 2}.{comps[idx & 3]} >> lane) & 1u) << {b})")
        lines.append(f"{arr_name}[{j}] = {' | '.join(parts)};")
        off += w
    return " ".join(lines)


def emit_unpack_smem(hd: list[int], k: int, half: int, arr_name: str = "r", buf_name: str = "sp") -> str:
    widths = [(k + (1 if dval == 2 else 0)) if half else k for dval in hd]
    lines: list[str] = []
    off = 0
    for j, w in enumerate(widths):
        lines.append(f"{arr_name}[{j}] = unpack_w<{w}>({buf_name} + {off}, lane);")
        off += w
    return " ".join(lines)


def emit_unpack_bw16_rpk_u4(hd: list[int], k: int, half: int) -> str:
    """Stream u32x4 loads lazily (<=2 live u32x4s!) directly into rpk0 (r0..7) and rpk1 (r8..15)."""
    widths = [(k + (1 if dval == 2 else 0)) if half else k for dval in hd]
    total_w = sum(widths)
    assert total_w % 4 == 0
    lines = ["uint32_t rpk0 = 0u; uint32_t rpk1 = 0u;"]
    loaded: set[int] = set()
    comps = ("x", "y", "z", "w")
    off = 0
    for j, w in enumerate(widths):
        for b in range(w):
            q = (off + b) >> 2
            if q not in loaded:
                lines.append(f"u32x4 _u{q} = ((const u32x4*)ptr)[{q}];")
                loaded.add(q)
        parts = [f"((_u{off >> 2}.{comps[off & 3]} >> lane) & 1u)"]
        for b in range(1, w):
            idx = off + b
            parts.append(f"(((_u{idx >> 2}.{comps[idx & 3]} >> lane) & 1u) << {b})")
        dst = "rpk0" if j < 8 else "rpk1"
        sh = (j & 7) * 4
        expr = " | ".join(parts)
        lines.append(f"{dst} |= ({expr}) << {sh};" if sh else f"{dst} |= ({expr});")
        off += w
    return " ".join(lines)


def build_golay_kasami_tables(l24: dict) -> tuple[list[int], list[int], list[int], list[int], list[int]]:
    """Build exact MOG <-> Systematic [I_12 | P] permutation & 12-bit row bitmasks for Kasami BDD."""
    g24 = np.array(l24["G_golay"], dtype=np.int64) & 1
    mat = g24.copy()
    pivs: list[int] = []
    row_i = 0
    for col in range(24):
        if row_i >= 12:
            break
        hit = next((r for r in range(row_i, 12) if mat[r, col] == 1), None)
        if hit is None:
            continue
        if hit != row_i:
            mat[[row_i, hit]] = mat[[hit, row_i]]
        for r in range(12):
            if r != row_i and mat[r, col] == 1:
                mat[r] ^= mat[row_i]
        pivs.append(col)
        row_i += 1
    nonpivs = [c for c in range(24) if c not in pivs]
    assert len(pivs) == 12 and len(nonpivs) == 12
    P = mat[:, nonpivs] & 1
    assert np.array_equal((P @ P.T) & 1, np.eye(12, dtype=np.int64)), "G24 P must satisfy P @ P^T = I"
    perm = pivs + nonpivs  # sys_idx -> mog_idx
    inv_perm = [0] * 24    # mog_idx -> sys_idx
    for si, mi in enumerate(perm):
        inv_perm[mi] = si
    p_rows = [sum(int(P[r, c]) << c for c in range(12)) for r in range(12)]
    pt_rows = [sum(int(P[c, r]) << c for c in range(12)) for r in range(12)]
    h_rows = [pt_rows[r] | (1 << (12 + r)) for r in range(12)]
    return perm, inv_perm, p_rows, pt_rows, h_rows


CUDA_TEMPLATE = r"""// V4 Ultimate Zero-Spill sm_89 NVRTC Exact-Integer Lattice Kernels
// Auto-generated by nested_voronoi/python/generate_cuda_kernels_v4.py
// 100% V3 wire-format compatible | 0 bytes local spill across ALL kernels

typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

struct __align__(16) u32x4 {
    uint32_t x, y, z, w;
};

template <int IMM8>
__device__ __forceinline__ uint32_t lop3_imm(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(d) : "r"(a), "r"(b), "r"(c), "n"(IMM8));
    return d;
}

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

// Constant tables (all tiny, broadcast via constant cache)
__CONST_TABLES__

__MUL_G_FUNCS__

template <int W>
__device__ __forceinline__ int unpack_w(const uint32_t* __restrict__ src, int lane) {
    int v = (int)((src[0] >> lane) & 1u) | ((int)((src[1] >> lane) & 1u) << 1);
    if constexpr (W >= 3) v |= ((int)((src[2] >> lane) & 1u) << 2);
    if constexpr (W >= 4) v |= ((int)((src[3] >> lane) & 1u) << 3);
    return v;
}

// ============================================================================
// 0. BASELINES (L2 FLUSH, V3 FP16-DENSE, V4 VECTORIZED HALF2/UINT4 FP16, Z^D)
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
    for (int i = 0; i < D; ++i) {
        acc = fmaf(f16_to_f32(db[(size_t)i * N + tid]), sq_fp16[i], acc);
    }
    out[tid] = acc;
}

// V4 Vectorized half2/uint4 FP16 reference column: 8 vectors per thread via 128-bit LDG.E.128!
extern "C" __global__ void kernel_fp16_half2_vec(const uint16_t* __restrict__ db, const float* __restrict__ q, float* __restrict__ out, int N, int D) {
    extern __shared__ float sq_fp16v[];
    for (int i = threadIdx.x; i < D; i += blockDim.x) sq_fp16v[i] = q[i];
    __syncthreads();
    int vec8 = blockIdx.x * blockDim.x + threadIdx.x;
    int n8 = N >> 3;
    if (vec8 >= n8) return;
    const u32x4* db4 = (const u32x4*)db;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    #pragma unroll 4
    for (int i = 0; i < D; ++i) {
        u32x4 v = db4[(size_t)i * (size_t)n8 + (size_t)vec8];
        float qi = sq_fp16v[i];
        a0 = fmaf(f16_to_f32((uint16_t)(v.x & 0xFFFFu)), qi, a0);
        a1 = fmaf(f16_to_f32((uint16_t)(v.x >> 16)),      qi, a1);
        a2 = fmaf(f16_to_f32((uint16_t)(v.y & 0xFFFFu)), qi, a2);
        a3 = fmaf(f16_to_f32((uint16_t)(v.y >> 16)),      qi, a3);
        a4 = fmaf(f16_to_f32((uint16_t)(v.z & 0xFFFFu)), qi, a4);
        a5 = fmaf(f16_to_f32((uint16_t)(v.z >> 16)),      qi, a5);
        a6 = fmaf(f16_to_f32((uint16_t)(v.w & 0xFFFFu)), qi, a6);
        a7 = fmaf(f16_to_f32((uint16_t)(v.w >> 16)),      qi, a7);
    }
    int base = vec8 << 3;
    out[base + 0] = a0; out[base + 1] = a1; out[base + 2] = a2; out[base + 3] = a3;
    out[base + 4] = a4; out[base + 5] = a5; out[base + 6] = a6; out[base + 7] = a7;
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

// ============================================================================
// 1. E8 V4: HALF-SHIFT DUALITY + DIRECT RESIDUAL DOT + UINT4 / COALESCED SMEM
//    Proved identity: d1 = d0 + (d0 < 0 ? F : -F), |d1| = F - |d0|,
//    x1_par = x0_par ^ (d0 < 0), u = d_win (with 1 flip by -/+ STEP if par)!
// ============================================================================
template <int SHIFT>
__device__ __forceinline__ void q_e8_residual_v4(const int Y[8], int res_out[8]) {
    constexpr int F = 1 << SHIFT;
    constexpr int STEP = 1 << (SHIFT + 1);
    int d0[8];
    int par0 = 0, par1 = 0, bj0 = 0, bj1 = 0;
    int mad0 = -1, min_ad0 = F + 1;
    int dist0 = 0, dist1 = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int yi = Y[i];
        int x0 = (yi + F) >> (SHIFT + 1);
        int d = yi - (x0 << (SHIFT + 1));
        d0[i] = d;
        int p0 = x0 & 1;
        int neg = (int)((uint32_t)d >> 31);
        par0 ^= p0;
        par1 ^= (p0 ^ neg);
        int ad = d < 0 ? -d : d;
        int ad1 = F - ad;
        if (ad > mad0) { mad0 = ad; bj0 = i; }
        if (ad < min_ad0) { min_ad0 = ad; bj1 = i; }
        dist0 += ad * ad;
        dist1 += ad1 * ad1;
    }
    if (par0) dist0 += (STEP - (mad0 << 1)) << (SHIFT + 1);
    if (par1) dist1 += (min_ad0 << 1) << (SHIFT + 1);

    const bool win1 = (dist1 < dist0);
    const int win_j = win1 ? (par1 ? bj1 : -1) : (par0 ? bj0 : -1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = d0[i];
        if (win1) d += (d < 0) ? F : -F;
        if (i == win_j) d += (d >= 0) ? -STEP : STEP;
        res_out[i] = d;
    }
}

// Variant 1A: E8 V4 with u32x4 128-bit vectorized loads + direct residual dot + pre-rotated sq_rot for HALF=1
#define DEFINE_E8_V4_U4(NAME, K, HALF, UNPACK_U4) \
extern "C" __global__ void NAME(const uint32_t* __restrict__ packed, const float* __restrict__ q, float* __restrict__ out, int ng, int D) { \
    extern __shared__ float sq_e8[]; \
    if constexpr (!(HALF)) { \
        for (int i = threadIdx.x; i < D; i += blockDim.x) sq_e8[i] = q[i]; \
    } else { \
        for (int p = threadIdx.x; p < (D >> 1); p += blockDim.x) { \
            float q0 = q[2*p], q1 = q[2*p+1]; \
            sq_e8[2*p] = q0 + q1; sq_e8[2*p+1] = q1 - q0; \
        } \
    } \
    __syncthreads(); \
    int tid = blockIdx.x * blockDim.x + threadIdx.x, g = tid >> 5, lane = tid & 31; \
    if (g >= ng) return; \
    constexpr int BW = (HALF) ? (8*(K)+4) : (8*(K)); \
    const int nb = D >> 3; const uint32_t* base = packed + (size_t)g * (size_t)nb * BW; \
    float acc = 0.0f; \
    for (int m = 0; m < nb; ++m) { \
        const uint32_t* ptr = base + (size_t)m * BW; \
        int r[8], v0[8], u[8]; \
        UNPACK_U4 \
        mul_G_E8_dev(r, v0); \
        int qo = m << 3; \
        if constexpr (!(HALF)) { \
            q_e8_residual_v4<K>(v0, u); \
        } else { \
            int Yh[8]; \
            _Pragma("unroll") for (int p = 0; p < 4; ++p) { int a = v0[2*p], b = v0[2*p+1]; Yh[2*p] = (a+b)>>1; Yh[2*p+1] = (b-a)>>1; } \
            q_e8_residual_v4<K>(Yh, u); \
        } \
        _Pragma("unroll") for (int i = 0; i < 8; ++i) acc = fmaf((float)u[i], sq_e8[qo + i], acc); \
    } \
    out[tid] = acc; \
}
DEFINE_E8_V4_U4(kernel_e8_v4_u4_k2_h1, 2, 1, __E8_U4_25__)
DEFINE_E8_V4_U4(kernel_e8_v4_u4_k3_h0, 3, 0, __E8_U4_30__)
DEFINE_E8_V4_U4(kernel_e8_v4_u4_k3_h1, 3, 1, __E8_U4_35__)

// Variant 1B: E8 V4 with coalesced 128-byte warp-striped SMEM staging (2 blocks/tile)
#define DEFINE_E8_V4_SMEM(NAME, K, HALF, UNPACK_SM) \
extern "C" __global__ void NAME(const uint32_t* __restrict__ packed, const float* __restrict__ q, float* __restrict__ out, int ng, int D) { \
    extern __shared__ float sq_e8s[]; \
    constexpr int BW = (HALF) ? (8*(K)+4) : (8*(K)); \
    if constexpr (!(HALF)) { \
        for (int i = threadIdx.x; i < D; i += blockDim.x) sq_e8s[i] = q[i]; \
    } else { \
        for (int p = threadIdx.x; p < (D >> 1); p += blockDim.x) { \
            float q0 = q[2*p], q1 = q[2*p+1]; \
            sq_e8s[2*p] = q0 + q1; sq_e8s[2*p+1] = q1 - q0; \
        } \
    } \
    __shared__ uint32_t s_pk[8][BW * 2]; \
    __syncthreads(); \
    int tid = blockIdx.x * blockDim.x + threadIdx.x, g = tid >> 5, lane = tid & 31, wid = threadIdx.x >> 5; \
    if (g >= ng) return; \
    const int nb = D >> 3; const uint32_t* base = packed + (size_t)g * (size_t)nb * BW; \
    uint32_t* ws = s_pk[wid]; \
    float acc = 0.0f; \
    for (int m = 0; m < nb; m += 2) { \
        const uint32_t* ptr2 = base + (size_t)m * BW; \
        ws[lane] = ptr2[lane]; \
        if (lane + 32 < BW * 2) ws[lane + 32] = ptr2[lane + 32]; \
        __syncwarp(); \
        _Pragma("unroll") for (int b = 0; b < 2; ++b) { \
            const uint32_t* sp = ws + b * BW; \
            int r[8], v0[8], u[8]; \
            UNPACK_SM \
            mul_G_E8_dev(r, v0); \
            int qo = (m + b) << 3; \
            if constexpr (!(HALF)) { \
                q_e8_residual_v4<K>(v0, u); \
            } else { \
                int Yh[8]; \
                _Pragma("unroll") for (int p = 0; p < 4; ++p) { int a = v0[2*p], b2 = v0[2*p+1]; Yh[2*p] = (a+b2)>>1; Yh[2*p+1] = (b2-a)>>1; } \
                q_e8_residual_v4<K>(Yh, u); \
            } \
            _Pragma("unroll") for (int i = 0; i < 8; ++i) acc = fmaf((float)u[i], sq_e8s[qo + i], acc); \
        } \
        __syncwarp(); \
    } \
    out[tid] = acc; \
}
DEFINE_E8_V4_SMEM(kernel_e8_v4_smem_k2_h1, 2, 1, __E8_SM_25__)
DEFINE_E8_V4_SMEM(kernel_e8_v4_smem_k3_h0, 3, 0, __E8_SM_30__)
DEFINE_E8_V4_SMEM(kernel_e8_v4_smem_k3_h1, 3, 1, __E8_SM_35__)

// ============================================================================
// 2. BW16 V4: QUARTER-STREAMING REGISTER-CUT + HALF-SHIFT DUALITY + LOP3 PARITY
//    Drops V3's 106-119 regs down to ~44-56 regs (2x-3x occupancy!)
//    Zero v0[16], zero Y[16], zero p0[16]/p1[16], zero __constant__ BW16_BASE_U!
// ============================================================================
__device__ __forceinline__ int r_get4(uint32_t rpk0, uint32_t rpk1, int idx) {
    return (int)((((idx < 8) ? rpk0 : rpk1) >> ((idx & 7) << 2)) & 0xFu);
}

// On-demand single-quarter mul_G_BW16 (computes only 4 coords v0[4q..4q+3] from rpk0/rpk1!)
template <int Q>
__device__ __forceinline__ void bw16_quarter_v0(uint32_t rpk0, uint32_t rpk1, int out4[4]) {
    int r0 = r_get4(rpk0, rpk1, 0), r1 = r_get4(rpk0, rpk1, 1), r2 = r_get4(rpk0, rpk1, 2);
    if constexpr (Q == 0) {
        out4[0] = r0;
        out4[1] = r1;
        out4[2] = r2;
        out4[3] = r0 + r1 + r2 + (r_get4(rpk0, rpk1, 3) << 1);
    } else if constexpr (Q == 1) {
        int r4 = r_get4(rpk0, rpk1, 4);
        out4[0] = r4;
        out4[1] = r0 + r1 + r4 + (r_get4(rpk0, rpk1, 5) << 1);
        out4[2] = r0 + r2 + r4 + (r_get4(rpk0, rpk1, 6) << 1);
        out4[3] = r1 + r2 + r4 + (r_get4(rpk0, rpk1, 7) << 1);
    } else if constexpr (Q == 2) {
        int r8 = r_get4(rpk0, rpk1, 8);
        out4[0] = r8;
        out4[1] = r0 + r1 + r8 + (r_get4(rpk0, rpk1, 9) << 1);
        out4[2] = r0 + r2 + r8 + (r_get4(rpk0, rpk1, 10) << 1);
        out4[3] = r1 + r2 + r8 + (r_get4(rpk0, rpk1, 11) << 1);
    } else {
        int r4 = r_get4(rpk0, rpk1, 4), r8 = r_get4(rpk0, rpk1, 8);
        out4[0] = r0 + r4 + r8 + (r_get4(rpk0, rpk1, 12) << 1);
        out4[1] = r1 + r4 + r8 + (r_get4(rpk0, rpk1, 13) << 1);
        out4[2] = r2 + r4 + r8 + (r_get4(rpk0, rpk1, 14) << 1);
        int s2 = r_get4(rpk0, rpk1, 3) + r_get4(rpk0, rpk1, 5) + r_get4(rpk0, rpk1, 6) + r_get4(rpk0, rpk1, 7)
               + r_get4(rpk0, rpk1, 9) + r_get4(rpk0, rpk1, 10) + r_get4(rpk0, rpk1, 11)
               + r_get4(rpk0, rpk1, 12) + r_get4(rpk0, rpk1, 13) + r_get4(rpk0, rpk1, 14);
        out4[3] = r0 + r1 + r2 + r4 + r8 + (s2 << 1) + (r_get4(rpk0, rpk1, 15) << 2);
    }
}

// Evaluate 1 quarter (4 coords) for all 4 u in 0..3, s in 0..1 -> packs (qc[s][0] | qc[s][1]<<16) in qc_s0[4], qc_s1[4]!
template <int SHIFT, int HALF>
__device__ __forceinline__ void bw16_eval_quarter(
    const int v4[4], uint32_t& out_d0_pk, uint32_t& out_x0_par4,
    uint32_t qc_s0[4], uint32_t qc_s1[4])
{
    constexpr int F = 1 << SHIFT;
    constexpr int STEP = 1 << (SHIFT + 1);
    int y[4];
    if constexpr (HALF) {
        y[0] = v4[0] + v4[1]; y[1] = v4[1] - v4[0];
        y[2] = v4[2] + v4[3]; y[3] = v4[3] - v4[2];
    } else {
        y[0] = v4[0]; y[1] = v4[1]; y[2] = v4[2]; y[3] = v4[3];
    }
    uint32_t p0[4], p1[4];
    uint32_t dpk = 0u, xpar = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int yi = y[j];
        int a0 = (yi + F) >> (SHIFT + 1);
        int r0 = yi - (a0 << (SHIFT + 1));
        int ad0 = r0 < 0 ? -r0 : r0;
        int ad1 = F - ad0;
        uint32_t pa0 = (uint32_t)(a0 & 1);
        uint32_t pa1 = pa0 ^ ((uint32_t)r0 >> 31);
        p0[j] = (uint32_t)(ad0 * ad0) | ((uint32_t)((STEP - (ad0 << 1)) << (SHIFT + 1)) << 12) | (pa0 << 26);
        p1[j] = (uint32_t)(ad1 * ad1) | ((uint32_t)((ad0 << 1) << (SHIFT + 1)) << 12) | (pa1 << 26);
        dpk |= ((uint32_t)(uint8_t)(int8_t)r0) << (j << 3);
        xpar |= (pa0 << j);
    }
    out_d0_pk = dpk;
    out_x0_par4 = xpar;

    // constexpr RM(1,2) quarter base masks: u=0:(0,0,0,0), u=1:(0,1,0,1), u=2:(0,0,1,1), u=3:(0,1,1,0)
    auto eval_one = [&](uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) -> uint32_t {
        uint32_t bd = (v0 & 0xFFFu) + (v1 & 0xFFFu) + (v2 & 0xFFFu) + (v3 & 0xFFFu);
        uint32_t md = min(min((v0 >> 12) & 0x3FFFu, (v1 >> 12) & 0x3FFFu),
                          min((v2 >> 12) & 0x3FFFu, (v3 >> 12) & 0x3FFFu));
        uint32_t pr = ((lop3_imm<0x96>(v0, v1, v2) ^ v3) >> 26) & 1u;
        uint32_t c0 = pr ? (bd + md) : bd;
        uint32_t c1 = pr ? bd : (bd + md);
        return c0 | (c1 << 16);
    };
    qc_s0[0] = eval_one(p0[0], p0[1], p0[2], p0[3]);
    qc_s1[0] = eval_one(p1[0], p1[1], p1[2], p1[3]);
    qc_s0[1] = eval_one(p0[0], p1[1], p0[2], p1[3]);
    qc_s1[1] = eval_one(p1[0], p0[1], p1[2], p0[3]);
    qc_s0[2] = eval_one(p0[0], p0[1], p1[2], p1[3]);
    qc_s1[2] = eval_one(p1[0], p1[1], p0[2], p0[3]);
    qc_s0[3] = eval_one(p0[0], p1[1], p1[2], p0[3]);
    qc_s1[3] = eval_one(p1[0], p0[1], p0[2], p1[3]);
}

// Combine two quarters (qa, qb) into 4 packed (cost<<1 | s_a) entries for (xs=0/1, p=0/1) packed as 2 uint32_t!
__device__ __forceinline__ void bw16_merge_pair(
    uint32_t a_s0, uint32_t a_s1, uint32_t b_s0, uint32_t b_s1,
    uint32_t& out_xs0, uint32_t& out_xs1)
{
    uint32_t a00 = a_s0 & 0xFFFFu, a01 = a_s0 >> 16, a10 = a_s1 & 0xFFFFu, a11 = a_s1 >> 16;
    uint32_t b00 = b_s0 & 0xFFFFu, b01 = b_s0 >> 16, b10 = b_s1 & 0xFFFFu, b11 = b_s1 >> 16;
    uint32_t l0 = min(a00 + b00, a01 + b01), l1 = min(a10 + b10, a11 + b11);
    uint32_t e00 = (l1 < l0) ? ((l1 << 1) | 1u) : (l0 << 1);
    l0 = min(a00 + b01, a01 + b00); l1 = min(a10 + b11, a11 + b10);
    uint32_t e01 = (l1 < l0) ? ((l1 << 1) | 1u) : (l0 << 1);
    out_xs0 = e00 | (e01 << 16);
    l0 = min(a00 + b10, a01 + b11); l1 = min(a10 + b00, a11 + b01);
    uint32_t e10 = (l1 < l0) ? ((l1 << 1) | 1u) : (l0 << 1);
    l0 = min(a00 + b11, a01 + b10); l1 = min(a10 + b01, a11 + b00);
    uint32_t e11 = (l1 < l0) ? ((l1 << 1) | 1u) : (l0 << 1);
    out_xs1 = e10 | (e11 << 16);
}

// Quarter-Streaming Register-Cut BW16 Solver + Direct Residual Output u_out[16]
template <int K, int HALF>
__device__ __forceinline__ void q_bw16_qstream_v4(
    uint32_t rpk0, uint32_t rpk1, int u_out[16])
{
    constexpr int SHIFT = HALF ? (K + 1) : K;
    constexpr int F = 1 << SHIFT;
    constexpr int STEP = 1 << (SHIFT + 1);
    uint32_t d0_pk[4];
    uint32_t xpar_all = 0u;
    uint32_t qA_s0[4], qA_s1[4], qB_s0[4], qB_s1[4];
    uint32_t L_xs0[4], L_xs1[4];

    { int v4[4]; uint32_t xp; bw16_quarter_v0<0>(rpk0, rpk1, v4); bw16_eval_quarter<SHIFT, HALF>(v4, d0_pk[0], xp, qA_s0, qA_s1); xpar_all |= xp; }
    { int v4[4]; uint32_t xp; bw16_quarter_v0<1>(rpk0, rpk1, v4); bw16_eval_quarter<SHIFT, HALF>(v4, d0_pk[1], xp, qB_s0, qB_s1); xpar_all |= (xp << 4); }
    #pragma unroll
    for (int u = 0; u < 4; ++u) bw16_merge_pair(qA_s0[u], qA_s1[u], qB_s0[u], qB_s1[u], L_xs0[u], L_xs1[u]);

    { int v4[4]; uint32_t xp; bw16_quarter_v0<2>(rpk0, rpk1, v4); bw16_eval_quarter<SHIFT, HALF>(v4, d0_pk[2], xp, qA_s0, qA_s1); xpar_all |= (xp << 8); }
    { int v4[4]; uint32_t xp; bw16_quarter_v0<3>(rpk0, rpk1, v4); bw16_eval_quarter<SHIFT, HALF>(v4, d0_pk[3], xp, qB_s0, qB_s1); xpar_all |= (xp << 12); }

    uint32_t best_dist = 0x7FFFFFFFu;
    int best_u = 0, best_qsm = 0;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        uint32_t r_xs0, r_xs1;
        bw16_merge_pair(qA_s0[u], qA_s1[u], qB_s0[u], qB_s1[u], r_xs0, r_xs1);
        auto check_p = [&](uint32_t le, uint32_t re, int xs) {
            uint32_t tot = (le >> 1) + (re >> 1);
            if (tot < best_dist) {
                best_dist = tot; best_u = u;
                int s0 = le & 1, s2 = re & 1;
                best_qsm = s0 | ((s0 ^ xs) << 1) | (s2 << 2) | ((s2 ^ xs) << 3);
            }
        };
        check_p(L_xs0[u] & 0xFFFFu, r_xs0 & 0xFFFFu, 0);
        check_p(L_xs0[u] >> 16,     r_xs0 >> 16,     0);
        check_p(L_xs1[u] & 0xFFFFu, r_xs1 & 0xFFFFu, 1);
        check_p(L_xs1[u] >> 16,     r_xs1 >> 16,     1);
    }

    constexpr uint32_t BASE_U_MASKS = 0x6CA0u;
    uint32_t u4 = (BASE_U_MASKS >> (best_u << 2)) & 0xFu;
    uint32_t cw16 = ((best_qsm & 1) ? (u4 ^ 0xFu) : u4)
                  | ((((best_qsm >> 1) & 1) ? (u4 ^ 0xFu) : u4) << 4)
                  | ((((best_qsm >> 2) & 1) ? (u4 ^ 0xFu) : u4) << 8)
                  | ((((best_qsm >> 3) & 1) ? (u4 ^ 0xFu) : u4) << 12);

    int par = 0, bj = 0, max_ad = -1;
    int rwin[16];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        uint32_t dpk = d0_pk[q];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int i = (q << 2) | j;
            int d0 = (int)(int8_t)((dpk >> (j << 3)) & 0xFFu);
            int bit = (cw16 >> i) & 1;
            int neg = (int)((uint32_t)d0 >> 31);
            int rw = bit ? (d0 + (neg ? F : -F)) : d0;
            rwin[i] = rw;
            int xpi = ((xpar_all >> i) & 1) ^ (bit & neg);
            par ^= xpi;
            int ad = rw < 0 ? -rw : rw;
            if (ad > max_ad) { max_ad = ad; bj = i; }
        }
    }
    if (par) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i == bj) {
                int rw = rwin[i];
                rwin[i] = rw + ((rw >= 0) ? -STEP : STEP);
            }
        }
    }
    if constexpr (!(HALF)) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) u_out[i] = rwin[i];
    } else {
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int a = rwin[2 * p], b = rwin[2 * p + 1];
            u_out[2 * p]     = (a - b) >> 1;
            u_out[2 * p + 1] = (a + b) >> 1;
        }
    }
}

// Variant 2A: BW16 V4 Quarter-Streaming Register-Cut + u32x4 loads + fused pre-rotated dot!
#define DEFINE_BW16_V4_QSTREAM(NAME, K, HALF, UNPACK_RPK) \
extern "C" __global__ void NAME(const uint32_t* __restrict__ packed, const float* __restrict__ q, float* __restrict__ out, int ng, int D) { \
    extern __shared__ float sq_bw[]; \
    if constexpr (!(HALF)) { \
        for (int i = threadIdx.x; i < D; i += blockDim.x) sq_bw[i] = q[i]; \
    } else { \
        for (int p = threadIdx.x; p < (D >> 1); p += blockDim.x) { \
            float q0 = q[2*p], q1 = q[2*p+1]; \
            sq_bw[2*p] = 0.5f * (q0 + q1); sq_bw[2*p+1] = 0.5f * (q1 - q0); \
        } \
    } \
    __syncthreads(); \
    int tid = blockIdx.x * blockDim.x + threadIdx.x, g = tid >> 5, lane = tid & 31; \
    if (g >= ng) return; \
    constexpr int BW = (HALF) ? (16*(K)+8) : (16*(K)); \
    constexpr int SHIFT = (HALF) ? ((K) + 1) : (K); \
    constexpr int F = 1 << SHIFT; \
    constexpr int STEP = 1 << (SHIFT + 1); \
    const int nb = D >> 4; const uint32_t* base = packed + (size_t)g * (size_t)nb * BW; \
    float acc = 0.0f; \
    for (int m = 0; m < nb; ++m) { \
        const uint32_t* ptr = base + (size_t)m * BW; \
        UNPACK_RPK \
        uint32_t d0_pk[4]; uint32_t xpar_all = 0u; \
        uint32_t qA_s0[4], qA_s1[4], qB_s0[4], qB_s1[4], L_xs0[4], L_xs1[4]; \
        { int v4[4]; uint32_t xp; bw16_quarter_v0<0>(rpk0, rpk1, v4); bw16_eval_quarter<SHIFT, HALF>(v4, d0_pk[0], xp, qA_s0, qA_s1); xpar_all |= xp; } \
        { int v4[4]; uint32_t xp; bw16_quarter_v0<1>(rpk0, rpk1, v4); bw16_eval_quarter<SHIFT, HALF>(v4, d0_pk[1], xp, qB_s0, qB_s1); xpar_all |= (xp << 4); } \
        _Pragma("unroll") for (int u = 0; u < 4; ++u) bw16_merge_pair(qA_s0[u], qA_s1[u], qB_s0[u], qB_s1[u], L_xs0[u], L_xs1[u]); \
        { int v4[4]; uint32_t xp; bw16_quarter_v0<2>(rpk0, rpk1, v4); bw16_eval_quarter<SHIFT, HALF>(v4, d0_pk[2], xp, qA_s0, qA_s1); xpar_all |= (xp << 8); } \
        { int v4[4]; uint32_t xp; bw16_quarter_v0<3>(rpk0, rpk1, v4); bw16_eval_quarter<SHIFT, HALF>(v4, d0_pk[3], xp, qB_s0, qB_s1); xpar_all |= (xp << 12); } \
        uint32_t best_dist = 0x7FFFFFFFu; int best_u = 0, best_qsm = 0; \
        _Pragma("unroll") for (int u = 0; u < 4; ++u) { \
            uint32_t r_xs0, r_xs1; \
            bw16_merge_pair(qA_s0[u], qA_s1[u], qB_s0[u], qB_s1[u], r_xs0, r_xs1); \
            uint32_t tot; \
            tot = ((L_xs0[u] & 0xFFFFu) >> 1) + ((r_xs0 & 0xFFFFu) >> 1); \
            if (tot < best_dist) { best_dist = tot; best_u = u; int s0 = L_xs0[u]&1, s2 = r_xs0&1; best_qsm = s0|(s0<<1)|(s2<<2)|(s2<<3); } \
            tot = (L_xs0[u] >> 17) + (r_xs0 >> 17); \
            if (tot < best_dist) { best_dist = tot; best_u = u; int s0 = (L_xs0[u]>>16)&1, s2 = (r_xs0>>16)&1; best_qsm = s0|(s0<<1)|(s2<<2)|(s2<<3); } \
            tot = ((L_xs1[u] & 0xFFFFu) >> 1) + ((r_xs1 & 0xFFFFu) >> 1); \
            if (tot < best_dist) { best_dist = tot; best_u = u; int s0 = L_xs1[u]&1, s2 = r_xs1&1; best_qsm = s0|((s0^1)<<1)|(s2<<2)|((s2^1)<<3); } \
            tot = (L_xs1[u] >> 17) + (r_xs1 >> 17); \
            if (tot < best_dist) { best_dist = tot; best_u = u; int s0 = (L_xs1[u]>>16)&1, s2 = (r_xs1>>16)&1; best_qsm = s0|((s0^1)<<1)|(s2<<2)|((s2^1)<<3); } \
        } \
        constexpr uint32_t BASE_U_MASKS = 0x6CA0u; \
        uint32_t u4 = (BASE_U_MASKS >> (best_u << 2)) & 0xFu; \
        uint32_t cw16 = ((best_qsm & 1) ? (u4 ^ 0xFu) : u4) | ((((best_qsm >> 1) & 1) ? (u4 ^ 0xFu) : u4) << 4) | ((((best_qsm >> 2) & 1) ? (u4 ^ 0xFu) : u4) << 8) | ((((best_qsm >> 3) & 1) ? (u4 ^ 0xFu) : u4) << 12); \
        int par = 0, bj = 0, max_ad = -1, bj_rw = 0; \
        int qo = m << 4; \
        _Pragma("unroll") for (int q_i = 0; q_i < 4; ++q_i) { \
            uint32_t dpk = d0_pk[q_i]; \
            _Pragma("unroll") for (int j = 0; j < 4; ++j) { \
                int i = (q_i << 2) | j; \
                int d0 = (int)(int8_t)((dpk >> (j << 3)) & 0xFFu); \
                int bit = (cw16 >> i) & 1; \
                int neg = (int)((uint32_t)d0 >> 31); \
                int rw = bit ? (d0 + (neg ? F : -F)) : d0; \
                par ^= (((xpar_all >> i) & 1) ^ (bit & neg)); \
                int ad = rw < 0 ? -rw : rw; \
                if (ad > max_ad) { max_ad = ad; bj = i; bj_rw = rw; } \
                acc = fmaf((float)rw, sq_bw[qo + i], acc); \
            } \
        } \
        if (par) { \
            acc = fmaf((float)((bj_rw >= 0) ? -STEP : STEP), sq_bw[qo + bj], acc); \
        } \
    } \
    out[tid] = acc; \
}
DEFINE_BW16_V4_QSTREAM(kernel_bw16_v4_qs_k2_h1, 2, 1, __BW16_RPK_25__)
DEFINE_BW16_V4_QSTREAM(kernel_bw16_v4_qs_k3_h0, 3, 0, __BW16_RPK_30__)
DEFINE_BW16_V4_QSTREAM(kernel_bw16_v4_qs_k3_h1, 3, 1, __BW16_RPK_35__)

// Variant 2B: BW16 V4 4-Lane Sub-Warp Cooperative (each lane handles 1 quarter -> 8 vecs/warp!)
#define DEFINE_BW16_V4_SW4(NAME, K, HALF) \
extern "C" __global__ void NAME(const uint32_t* __restrict__ packed, const float* __restrict__ q, float* __restrict__ out, int ng, int D) { \
    extern __shared__ float sq_bw4[]; \
    if constexpr (!(HALF)) { \
        for (int i = threadIdx.x; i < D; i += blockDim.x) sq_bw4[i] = q[i]; \
    } else { \
        for (int p = threadIdx.x; p < (D >> 1); p += blockDim.x) { \
            float q0 = q[2*p], q1 = q[2*p+1]; \
            sq_bw4[2*p] = 0.5f * (q0 + q1); sq_bw4[2*p+1] = 0.5f * (q1 - q0); \
        } \
    } \
    constexpr int BW = (HALF) ? (16*(K)+8) : (16*(K)); \
    constexpr int SHIFT = (HALF) ? ((K) + 1) : (K); \
    constexpr int F = 1 << SHIFT; \
    constexpr int STEP = 1 << (SHIFT + 1); \
    __shared__ uint32_t s_pk_bw[8][BW]; \
    __shared__ uint32_t s_rpk_bw[8][32][2]; \
    __syncthreads(); \
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31; \
    int g = blockIdx.x * (blockDim.x >> 5) + wid; \
    if (g >= ng) return; \
    const int nb = D >> 4; const uint32_t* base = packed + (size_t)g * (size_t)nb * BW; \
    uint32_t* ws = s_pk_bw[wid]; \
    float acc = 0.0f; \
    int sub_vec = lane >> 2, q_lane = lane & 3; \
    for (int m = 0; m < nb; ++m) { \
        const uint32_t* ptr = base + (size_t)m * BW; \
        ws[lane] = ptr[lane]; \
        if (lane + 32 < BW) ws[lane + 32] = ptr[lane + 32]; \
        __syncwarp(); \
        { \
            const uint32_t* sp = ws; \
            uint32_t r0 = 0u, r1 = 0u; \
            int off = 0; \
            constexpr uint8_t hd16[16] = {__BW16_HD__}; \
            _Pragma("unroll") for (int j = 0; j < 16; ++j) { \
                int w = (HALF) ? ((K) + (hd16[j] == 2 ? 1 : 0)) : (K); \
                uint32_t v = ((sp[off] >> lane) & 1u) | (((sp[off+1] >> lane) & 1u) << 1); \
                if (w >= 3) v |= (((sp[off+2] >> lane) & 1u) << 2); \
                if (w >= 4) v |= (((sp[off+3] >> lane) & 1u) << 3); \
                off += w; \
                if (j < 8) r0 |= (v << (j << 2)); else r1 |= (v << ((j - 8) << 2)); \
            } \
            s_rpk_bw[wid][lane][0] = r0; s_rpk_bw[wid][lane][1] = r1; \
        } \
        __syncwarp(); \
        int qo = m << 4; \
        _Pragma("unroll") for (int round = 0; round < 4; ++round) { \
            int v_idx = (round << 3) | sub_vec; \
            uint32_t rpk0 = s_rpk_bw[wid][v_idx][0], rpk1 = s_rpk_bw[wid][v_idx][1]; \
            int v4[4]; \
            if (q_lane == 0) bw16_quarter_v0<0>(rpk0, rpk1, v4); \
            else if (q_lane == 1) bw16_quarter_v0<1>(rpk0, rpk1, v4); \
            else if (q_lane == 2) bw16_quarter_v0<2>(rpk0, rpk1, v4); \
            else bw16_quarter_v0<3>(rpk0, rpk1, v4); \
            uint32_t dpk, xp; uint32_t qc0[4], qc1[4]; \
            bw16_eval_quarter<SHIFT, HALF>(v4, dpk, xp, qc0, qc1); \
            uint32_t best_dist = 0x7FFFFFFFu; int best_u = 0, best_qsm = 0; \
            _Pragma("unroll") for (int u = 0; u < 4; ++u) { \
                uint32_t ob0 = __shfl_xor_sync(0xFFFFFFFFu, qc0[u], 1); \
                uint32_t ob1 = __shfl_xor_sync(0xFFFFFFFFu, qc1[u], 1); \
                uint32_t a0 = (q_lane & 1) ? ob0 : qc0[u], a1 = (q_lane & 1) ? ob1 : qc1[u]; \
                uint32_t b0 = (q_lane & 1) ? qc0[u] : ob0, b1 = (q_lane & 1) ? qc1[u] : ob1; \
                uint32_t m0, m1; bw16_merge_pair(a0, a1, b0, b1, m0, m1); \
                uint32_t om0 = __shfl_xor_sync(0xFFFFFFFFu, m0, 2); \
                uint32_t om1 = __shfl_xor_sync(0xFFFFFFFFu, m1, 2); \
                uint32_t l0 = (q_lane & 2) ? om0 : m0, r0_ = (q_lane & 2) ? m0 : om0; \
                uint32_t l1 = (q_lane & 2) ? om1 : m1, r1_ = (q_lane & 2) ? m1 : om1; \
                uint32_t tot; \
                tot = ((l0 & 0xFFFFu) >> 1) + ((r0_ & 0xFFFFu) >> 1); \
                if (tot < best_dist) { best_dist = tot; best_u = u; int s0 = l0&1, s2 = r0_&1; best_qsm = s0|(s0<<1)|(s2<<2)|(s2<<3); } \
                tot = (l0 >> 17) + (r0_ >> 17); \
                if (tot < best_dist) { best_dist = tot; best_u = u; int s0 = (l0>>16)&1, s2 = (r0_>>16)&1; best_qsm = s0|(s0<<1)|(s2<<2)|(s2<<3); } \
                tot = ((l1 & 0xFFFFu) >> 1) + ((r1_ & 0xFFFFu) >> 1); \
                if (tot < best_dist) { best_dist = tot; best_u = u; int s0 = l1&1, s2 = r1_&1; best_qsm = s0|((s0^1)<<1)|(s2<<2)|((s2^1)<<3); } \
                tot = (l1 >> 17) + (r1_ >> 17); \
                if (tot < best_dist) { best_dist = tot; best_u = u; int s0 = (l1>>16)&1, s2 = (r1_>>16)&1; best_qsm = s0|((s0^1)<<1)|(s2<<2)|((s2^1)<<3); } \
            } \
            constexpr uint32_t BASE_U_MASKS = 0x6CA0u; \
            uint32_t u4 = (BASE_U_MASKS >> (best_u << 2)) & 0xFu; \
            uint32_t cw4 = ((best_qsm >> q_lane) & 1) ? (u4 ^ 0xFu) : u4; \
            int qpar = 0, q_bj = 0, q_mad = -1, q_bj_rw = 0; float qdot = 0.0f; \
            _Pragma("unroll") for (int j = 0; j < 4; ++j) { \
                int d0 = (int)(int8_t)((dpk >> (j << 3)) & 0xFFu); \
                int bit = (cw4 >> j) & 1; \
                int neg = (int)((uint32_t)d0 >> 31); \
                int rw = bit ? (d0 + (neg ? F : -F)) : d0; \
                qpar ^= (((xp >> j) & 1) ^ (bit & neg)); \
                int ad = rw < 0 ? -rw : rw; \
                if (ad > q_mad) { q_mad = ad; q_bj = j; q_bj_rw = rw; } \
                qdot = fmaf((float)rw, sq_bw4[qo + (q_lane << 2) + j], qdot); \
            } \
            int par_all = qpar ^ __shfl_xor_sync(0xFFFFFFFFu, qpar, 1); \
            par_all ^= __shfl_xor_sync(0xFFFFFFFFu, par_all, 2); \
            int my_key = (q_mad << 4) | (15 - ((q_lane << 2) | q_bj)); \
            int best_key = max(my_key, __shfl_xor_sync(0xFFFFFFFFu, my_key, 1)); \
            best_key = max(best_key, __shfl_xor_sync(0xFFFFFFFFu, best_key, 2)); \
            if (par_all && my_key == best_key) { \
                qdot = fmaf((float)((q_bj_rw >= 0) ? -STEP : STEP), sq_bw4[qo + (q_lane << 2) + q_bj], qdot); \
            } \
            qdot += __shfl_xor_sync(0xFFFFFFFFu, qdot, 1); \
            qdot += __shfl_xor_sync(0xFFFFFFFFu, qdot, 2); \
            float got = __shfl_sync(0xFFFFFFFFu, qdot, (lane & 7) << 2); \
            if ((lane >> 3) == round) acc += got; \
        } \
    } \
    out[(size_t)g * 32 + lane] = acc; \
}
DEFINE_BW16_V4_SW4(kernel_bw16_v4_sw4_k2_h1, 2, 1)
DEFINE_BW16_V4_SW4(kernel_bw16_v4_sw4_k3_h0, 3, 0)
DEFINE_BW16_V4_SW4(kernel_bw16_v4_sw4_k3_h1, 3, 1)

// ============================================================================
// 3. LEECH24 V4 — SHARED ZERO-SPILL PRIMITIVES & 5-WAY EMPIRICAL SHOOTOUT!
// ============================================================================

// Compute packed coordinate metric for 1 coord `yi` across all 4 residues r=0..3 (ONLY 4 regs!)
template <int SHIFT>
__device__ __forceinline__ void l24_coord_metrics(
    int yi, uint32_t& pk0, uint32_t& pk1, uint32_t& pk2, uint32_t& pk3)
{
    constexpr int F = 1 << SHIFT;
    constexpr int HALF = 1 << (SHIFT + 1);
    constexpr int STEP = 1 << (SHIFT + 2);
    auto one_r = [&](int r) -> uint32_t {
        int w = yi - r * F;
        int z = (w + HALF) >> (SHIFT + 2);
        int rem = w - (z << (SHIFT + 2));
        int ar = rem < 0 ? -rem : rem;
        uint32_t dn = (uint32_t)(rem * rem);
        uint32_t dl = (uint32_t)((STEP - (ar << 1)) << (SHIFT + 2));
        return dn | (dl << 12) | ((uint32_t)(z & 1) << 26);
    };
    pk0 = one_r(0); pk1 = one_r(1); pk2 = one_r(2); pk3 = one_r(3);
}

// Parallel 32-lane exact 4-state codeword evaluator (ZERO loops, ZERO arrays, ZERO spill!)
__device__ __forceinline__ int eval_leech_cw_warp32(
    int lane, int h, int p, int wi, uint32_t pA, uint32_t pB, int& out_tb_zf)
{
    constexpr uint32_t FULL = 0xFFFFFFFFu;
    uint16_t wpk = C_H6_WORDS_PK[wi];
    int c = lane >> 2, r = lane & 3;
    int s = (lane < 24) ? ((wpk >> (c << 1)) & 3) : 0;
    uint8_t m0 = C_MOG_MASK16[(p << 3) | (s << 1)];
    int bit0 = (m0 >> r) & 1;
    uint32_t v0 = bit0 ? pB : pA;
    uint32_t v1 = bit0 ? pA : pB;

    // 4-lane column reduction for tb=0 and tb=1 simultaneously (lanes 0..23)
    int bd0 = (int)(v0 & 0xFFFu), md0 = (int)((v0 >> 12) & 0x3FFFu), zp0 = (int)((v0 >> 26) & 1u);
    int bd1 = (int)(v1 & 0xFFFu), md1 = (int)((v1 >> 12) & 0x3FFFu), zp1 = (int)((v1 >> 26) & 1u);
    bd0 += __shfl_xor_sync(FULL, bd0, 1); bd0 += __shfl_xor_sync(FULL, bd0, 2);
    md0 = min(md0, __shfl_xor_sync(FULL, md0, 1)); md0 = min(md0, __shfl_xor_sync(FULL, md0, 2));
    zp0 ^= __shfl_xor_sync(FULL, zp0, 1); zp0 ^= __shfl_xor_sync(FULL, zp0, 2);
    bd1 += __shfl_xor_sync(FULL, bd1, 1); bd1 += __shfl_xor_sync(FULL, bd1, 2);
    md1 = min(md1, __shfl_xor_sync(FULL, md1, 1)); md1 = min(md1, __shfl_xor_sync(FULL, md1, 2));
    zp1 ^= __shfl_xor_sync(FULL, zp1, 1); zp1 ^= __shfl_xor_sync(FULL, zp1, 2);

    uint32_t c00 = ((uint32_t)(zp0 ? (bd0 + md0) : bd0) << 1) | (uint32_t)zp0;
    uint32_t c01 = ((uint32_t)(zp0 ? bd0 : (bd0 + md0)) << 1) | (uint32_t)(zp0 ^ 1);
    uint32_t c10 = ((uint32_t)(zp1 ? (bd1 + md1) : bd1) << 1) | (uint32_t)zp1;
    uint32_t c11 = ((uint32_t)(zp1 ? bd1 : (bd1 + md1)) << 1) | (uint32_t)(zp1 ^ 1);
    uint32_t col_tb0 = c00 | (c01 << 16);
    uint32_t col_tb1 = c10 | (c11 << 16);

    // Parallel 3-pair x 4-state merge across lanes 0..11!
    int pt = (lane < 12) ? (lane >> 2) : 0;
    int st = lane & 3;
    int st_tb = st >> 1, st_z = st & 1;
    uint32_t A0 = __shfl_sync(FULL, col_tb0, (pt << 3));
    uint32_t A1 = __shfl_sync(FULL, col_tb1, (pt << 3));
    uint32_t B0 = __shfl_sync(FULL, col_tb0, (pt << 3) | 4);
    uint32_t B1 = __shfl_sync(FULL, col_tb1, (pt << 3) | 4);

    auto pick_cz = [](uint32_t tb0, uint32_t tb1, int tb, int z) -> uint32_t {
        uint32_t w = tb ? tb1 : tb0;
        return z ? (w >> 16) : (w & 0xFFFFu);
    };
    uint32_t best_pair = 0x7FFFFFFFu;
    #pragma unroll
    for (int tba = 0; tba < 2; ++tba) {
        int tbb = tba ^ st_tb;
        #pragma unroll
        for (int za = 0; za < 2; ++za) {
            int zb = za ^ st_z;
            uint32_t ea = pick_cz(A0, A1, tba, za);
            uint32_t eb = pick_cz(B0, B1, tbb, zb);
            uint32_t cand = (((ea >> 1) + (eb >> 1)) << 4)
                          | ((uint32_t)tba << 3) | ((ea & 1u) << 2)
                          | ((uint32_t)tbb << 1) | (eb & 1u);
            best_pair = min(best_pair, cand);
        }
    }

    // Parallel 16 state-pair merge across lanes 0..15 into target T = (p<<1)|h!
    int T = (p << 1) | h;
    int s0 = (lane >> 2) & 3, s1 = lane & 3, s2 = s0 ^ s1 ^ T;
    uint32_t vP0 = __shfl_sync(FULL, best_pair, s0);
    uint32_t vP1 = __shfl_sync(FULL, best_pair, 4 + s1);
    uint32_t vP2 = __shfl_sync(FULL, best_pair, 8 + s2);
    uint32_t my_m = (lane < 16)
        ? ((((vP0 >> 4) + (vP1 >> 4) + (vP2 >> 4)) << 12) | (vP0 & 15u) | ((vP1 & 15u) << 4) | ((vP2 & 15u) << 8))
        : 0x7FFFFFFFu;
    my_m = min(my_m, __shfl_xor_sync(FULL, my_m, 8));
    my_m = min(my_m, __shfl_xor_sync(FULL, my_m, 4));
    my_m = min(my_m, __shfl_xor_sync(FULL, my_m, 2));
    my_m = min(my_m, __shfl_xor_sync(FULL, my_m, 1));
    uint32_t win_m = __shfl_sync(FULL, my_m, 0);

    uint32_t bp0 = win_m & 15u, bp1 = (win_m >> 4) & 15u, bp2 = (win_m >> 8) & 15u;
    int tb_bits = (int)(((bp0 >> 3) & 1u) | (((bp0 >> 1) & 1u) << 1)
                      | (((bp1 >> 3) & 1u) << 2) | (((bp1 >> 1) & 1u) << 3)
                      | (((bp2 >> 3) & 1u) << 4) | (((bp2 >> 1) & 1u) << 5));
    int zf_bits = (int)(((bp0 >> 2) & 1u) | ((bp0 & 1u) << 1)
                      | (((bp1 >> 2) & 1u) << 2) | ((bp1 & 1u) << 3)
                      | (((bp2 >> 2) & 1u) << 4) | ((bp2 & 1u) << 5));
    out_tb_zf = tb_bits | (zf_bits << 6);
    return (int)(win_m >> 12);
}

// Parallel convergent 4-lane column residual reconstruction (safe for Warp32, SubWarp16, and SubWarp8!)
template <int SHIFT>
__device__ __forceinline__ int l24_reconstruct_residual_lane(
    int coord, int yi, int h, int p, int wi, int tb_zf, uint32_t pA, uint32_t pB)
{
    constexpr uint32_t FULL = 0xFFFFFFFFu;
    constexpr int F = 1 << SHIFT;
    constexpr int HALF = 1 << (SHIFT + 1);
    constexpr int STEP = 1 << (SHIFT + 2);
    int c = (coord < 24) ? (coord >> 2) : 0;
    int r = coord & 3;
    int s = (coord < 24) ? ((C_H6_WORDS_PK[wi] >> (c << 1)) & 3) : 0;
    int tb = (tb_zf >> c) & 1;
    int zf = (tb_zf >> (6 + c)) & 1;
    uint8_t mask = C_MOG_MASK16[(p << 3) | (s << 1) | tb];
    int bit = (mask >> r) & 1;
    int res = h + (bit << 1);
    uint32_t pk = bit ? pB : pA;
    int dl = (int)((pk >> 12) & 0x3FFFu);
    int key = (dl << 2) | r;
    int bkey = min(key, __shfl_xor_sync(FULL, key, 1));
    bkey = min(bkey, __shfl_xor_sync(FULL, bkey, 2));
    int br = bkey & 3;
    int w = yi - res * F;
    int z = (w + HALF) >> (SHIFT + 2);
    int rem = w - (z << (SHIFT + 2));
    if (zf && r == br) rem += (rem >= 0) ? -STEP : STEP;
    return (coord < 24) ? rem : 0;
}

// ----------------------------------------------------------------------------
// CANDIDATE 1: L24_Warp32_P4_Branchless (32-lane Warp-Cooperative Branchless P4)
// ----------------------------------------------------------------------------
template <int SHIFT>
__device__ __forceinline__ int q_leech24_warp32_p4_branchless(
    int lane, int yi, int& out_win_id, int& out_tb_zf)
{
    constexpr uint32_t FULL = 0xFFFFFFFFu;
    uint32_t pk0, pk1, pk2, pk3;
    l24_coord_metrics<SHIFT>(yi, pk0, pk1, pk2, pk3);

    int sub = lane & 15;
    uint8_t my_mask = C_MOG_MASK16[sub];
    int p_lane = lane >> 4, sa_lane = (lane >> 2) & 3, sb_lane = lane & 3;
    int idx_lane = lane & 15;
    uint32_t my_best = 0x7FFFFFFFu;

    #pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        uint32_t pA = (h == 0) ? pk0 : pk1;
        uint32_t pB = (h == 0) ? pk2 : pk3;
        uint32_t P0_01 = 0u, P0_23 = 0u, P1_01 = 0u, P1_23 = 0u, P2_01 = 0u, P2_23 = 0u;

        #pragma unroll 1
        for (int t = 0; t < 3; ++t) {
            int base_i = (t << 3) | ((lane >> 4) << 2);
            uint32_t a0 = __shfl_sync(FULL, pA, base_i + 0), b0 = __shfl_sync(FULL, pB, base_i + 0);
            uint32_t a1 = __shfl_sync(FULL, pA, base_i + 1), b1 = __shfl_sync(FULL, pB, base_i + 1);
            uint32_t a2 = __shfl_sync(FULL, pA, base_i + 2), b2 = __shfl_sync(FULL, pB, base_i + 2);
            uint32_t a3 = __shfl_sync(FULL, pA, base_i + 3), b3 = __shfl_sync(FULL, pB, base_i + 3);
            uint32_t v0 = (my_mask & 1) ? b0 : a0;
            uint32_t v1 = (my_mask & 2) ? b1 : a1;
            uint32_t v2 = (my_mask & 4) ? b2 : a2;
            uint32_t v3 = (my_mask & 8) ? b3 : a3;
            uint32_t bd = (v0 & 0xFFFu) + (v1 & 0xFFFu) + (v2 & 0xFFFu) + (v3 & 0xFFFu);
            uint32_t md = min(min((v0 >> 12) & 0x3FFFu, (v1 >> 12) & 0x3FFFu),
                              min((v2 >> 12) & 0x3FFFu, (v3 >> 12) & 0x3FFFu));
            uint32_t zp = ((lop3_imm<0x96>(v0, v1, v2) ^ v3) >> 26) & 1u;
            uint32_t c0 = zp ? (bd + md) : bd;
            uint32_t c1 = zp ? bd : (bd + md);
            uint32_t col_c01 = c0 | (c1 << 16);

            uint32_t A0 = __shfl_sync(FULL, col_c01, (p_lane << 3) | (sa_lane << 1));
            uint32_t A1 = __shfl_sync(FULL, col_c01, (p_lane << 3) | (sa_lane << 1) | 1);
            uint32_t B0 = __shfl_sync(FULL, col_c01, 16 | (p_lane << 3) | (sb_lane << 1));
            uint32_t B1 = __shfl_sync(FULL, col_c01, 16 | (p_lane << 3) | (sb_lane << 1) | 1);

            uint32_t a00 = A0 & 0xFFFFu, a01 = A0 >> 16, a10 = A1 & 0xFFFFu, a11 = A1 >> 16;
            uint32_t b00 = B0 & 0xFFFFu, b01 = B0 >> 16, b10 = B1 & 0xFFFFu, b11 = B1 >> 16;
            uint32_t s00 = min(min(a00 + b00, a01 + b01), min(a10 + b10, a11 + b11));
            uint32_t s01 = min(min(a00 + b01, a01 + b00), min(a10 + b11, a11 + b10));
            uint32_t s10 = min(min(a00 + b10, a01 + b11), min(a10 + b00, a11 + b01));
            uint32_t s11 = min(min(a00 + b11, a01 + b10), min(a10 + b01, a11 + b00));
            uint32_t pk01 = s00 | (s01 << 16), pk23 = s10 | (s11 << 16);
            if (t == 0) { P0_01 = pk01; P0_23 = pk23; }
            else if (t == 1) { P1_01 = pk01; P1_23 = pk23; }
            else { P2_01 = pk01; P2_23 = pk23; }
        }

        int T = (p_lane << 1) | h;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            int wi = (b << 4) | idx_lane;
            uint16_t pp = C_H6_PAIRS_PK[wi];
            int l0 = (p_lane << 4) | (pp & 15);
            int l1 = (p_lane << 4) | ((pp >> 4) & 15);
            int l2 = (p_lane << 4) | ((pp >> 8) & 15);
            uint32_t A01 = __shfl_sync(FULL, P0_01, l0), A23 = __shfl_sync(FULL, P0_23, l0);
            uint32_t B01 = __shfl_sync(FULL, P1_01, l1), B23 = __shfl_sync(FULL, P1_23, l1);
            uint32_t C01 = __shfl_sync(FULL, P2_01, l2), C23 = __shfl_sync(FULL, P2_23, l2);
            uint32_t a0 = A01 & 0xFFFFu, a1 = A01 >> 16, a2 = A23 & 0xFFFFu, a3 = A23 >> 16;
            uint32_t b0 = B01 & 0xFFFFu, b1 = B01 >> 16, b2 = B23 & 0xFFFFu, b3 = B23 >> 16;
            uint32_t c0 = C01 & 0xFFFFu, c1 = C01 >> 16, c2 = C23 & 0xFFFFu, c3 = C23 >> 16;
            uint32_t ab0 = min(min(a0 + b0, a1 + b1), min(a2 + b2, a3 + b3));
            uint32_t ab1 = min(min(a0 + b1, a1 + b0), min(a2 + b3, a3 + b2));
            uint32_t ab2 = min(min(a0 + b2, a1 + b3), min(a2 + b0, a3 + b1));
            uint32_t ab3 = min(min(a0 + b3, a1 + b2), min(a2 + b1, a3 + b0));
            uint32_t ct0 = (T == 0) ? c0 : ((T == 1) ? c1 : ((T == 2) ? c2 : c3));
            uint32_t ct1 = (T == 0) ? c1 : ((T == 1) ? c0 : ((T == 2) ? c3 : c2));
            uint32_t ct2 = (T == 0) ? c2 : ((T == 1) ? c3 : ((T == 2) ? c0 : c1));
            uint32_t ct3 = (T == 0) ? c3 : ((T == 1) ? c2 : ((T == 2) ? c1 : c0));
            uint32_t cost = min(min(ab0 + ct0, ab1 + ct1), min(ab2 + ct2, ab3 + ct3));
            uint32_t cid = (uint32_t)((h << 7) | (p_lane << 6) | wi);
            my_best = min(my_best, (cost << 8) | cid);
        }
    }

    my_best = min(my_best, __shfl_xor_sync(FULL, my_best, 16));
    my_best = min(my_best, __shfl_xor_sync(FULL, my_best, 8));
    my_best = min(my_best, __shfl_xor_sync(FULL, my_best, 4));
    my_best = min(my_best, __shfl_xor_sync(FULL, my_best, 2));
    my_best = min(my_best, __shfl_xor_sync(FULL, my_best, 1));
    int win_id = (int)(my_best & 0xFFu);
    int wh = (win_id >> 7) & 1, wp = (win_id >> 6) & 1, wwi = win_id & 63;
    uint32_t pA = wh ? pk1 : pk0, pB = wh ? pk3 : pk2;
    int tz = 0;
    eval_leech_cw_warp32(lane, wh, wp, wwi, pA, pB, tz);
    out_win_id = win_id;
    out_tb_zf = tz;
    return l24_reconstruct_residual_lane<SHIFT>(lane, yi, wh, wp, wwi, tz, pA, pB);
}

// ----------------------------------------------------------------------------
// CANDIDATE 2: L24_Warp32_D6Pruned (32-lane Warp-Cooperative D6-Pruned Exact P4)
//   All 32 lanes compute all 256 D6 LBs in registers -> ~50% uniform fast-exit ->
//   uniform warp-compacted exact 4-state evaluation ONLY on the ~1.2 survivors!
// ----------------------------------------------------------------------------
template <int SHIFT>
__device__ __forceinline__ int q_leech24_warp32_d6pruned(
    int lane, int yi, int& out_win_id, int& out_tb_zf)
{
    constexpr uint32_t FULL = 0xFFFFFFFFu;
    uint32_t pk0, pk1, pk2, pk3;
    l24_coord_metrics<SHIFT>(yi, pk0, pk1, pk2, pk3);

    int sub = lane & 15;
    uint8_t my_mask = C_MOG_MASK16[sub];
    int p_lane = lane >> 4, sa_lane = (lane >> 2) & 3, sb_lane = lane & 3;
    int idx_lane = lane & 15;

    uint32_t lb_pk0 = 0u, lb_pk1 = 0u, lb_pk2 = 0u, lb_pk3 = 0u;
    uint32_t my_best = 0x7FFFFFFFu;

    #pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        uint32_t pA = (h == 0) ? pk0 : pk1;
        uint32_t pB = (h == 0) ? pk2 : pk3;
        uint32_t dAB = (pA & 0xFFFu) | ((pB & 0xFFFu) << 16);
        uint32_t pair0 = 0u, pair1 = 0u, pair2 = 0u;

        #pragma unroll 1
        for (int t = 0; t < 3; ++t) {
            int base_i = (t << 3) | ((lane >> 4) << 2);
            uint32_t r0 = __shfl_sync(FULL, dAB, base_i + 0);
            uint32_t r1 = __shfl_sync(FULL, dAB, base_i + 1);
            uint32_t r2 = __shfl_sync(FULL, dAB, base_i + 2);
            uint32_t r3 = __shfl_sync(FULL, dAB, base_i + 3);
            int b_cost = (int)(((my_mask & 1) ? (r0 >> 16) : (r0 & 0xFFFFu))
                             + ((my_mask & 2) ? (r1 >> 16) : (r1 & 0xFFFFu))
                             + ((my_mask & 4) ? (r2 >> 16) : (r2 & 0xFFFFu))
                             + ((my_mask & 8) ? (r3 >> 16) : (r3 & 0xFFFFu)));
            int b_other = __shfl_xor_sync(FULL, b_cost, 1);
            int cu = min(b_cost, b_other);
            int ct = (b_other >= b_cost) ? (b_other - b_cost) : (b_cost - b_other);
            int cb = (b_other < b_cost) ? 1 : 0;
            uint32_t col_pk = (uint32_t)cu | ((uint32_t)ct << 11) | ((uint32_t)cb << 22);

            uint32_t pkA = __shfl_sync(FULL, col_pk, (p_lane << 3) | (sa_lane << 1));
            uint32_t pkB = __shfl_sync(FULL, col_pk, 16 | (p_lane << 3) | (sb_lane << 1));
            uint32_t Pu = (pkA & 0x7FFu) + (pkB & 0x7FFu);
            uint32_t Ppen = min((pkA >> 11) & 0x7FFu, (pkB >> 11) & 0x7FFu);
            uint32_t Ptb = ((pkA ^ pkB) >> 22) & 1u;
            uint32_t pr = Pu | (Ppen << 12) | (Ptb << 23);
            if (t == 0) pair0 = pr; else if (t == 1) pair1 = pr; else pair2 = pr;
        }

        uint32_t lo_w = 0u, hi_w = 0u;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            int wi = (b << 4) | idx_lane;
            uint16_t pp = C_H6_PAIRS_PK[wi];
            uint32_t q0 = __shfl_sync(FULL, pair0, (p_lane << 4) | (pp & 15));
            uint32_t q1 = __shfl_sync(FULL, pair1, (p_lane << 4) | ((pp >> 4) & 15));
            uint32_t q2 = __shfl_sync(FULL, pair2, (p_lane << 4) | ((pp >> 8) & 15));
            uint32_t u = (q0 & 0xFFFu) + (q1 & 0xFFFu) + (q2 & 0xFFFu);
            int tp = (int)(((lop3_imm<0x96>(q0, q1, q2)) >> 23) & 1u);
            if (tp != p_lane) u += min((q0 >> 12) & 0x7FFu, min((q1 >> 12) & 0x7FFu, (q2 >> 12) & 0x7FFu));
            uint32_t cid = (uint32_t)((h << 7) | (p_lane << 6) | wi);
            my_best = min(my_best, (u << 8) | cid);
            if (b == 0) lo_w = u;
            else if (b == 1) lo_w |= (u << 16);
            else if (b == 2) hi_w = u;
            else hi_w |= (u << 16);
        }
        if (h == 0) { lb_pk0 = lo_w; lb_pk1 = hi_w; }
        else        { lb_pk2 = lo_w; lb_pk3 = hi_w; }
    }

    my_best = min(my_best, __shfl_xor_sync(FULL, my_best, 16));
    my_best = min(my_best, __shfl_xor_sync(FULL, my_best, 8));
    my_best = min(my_best, __shfl_xor_sync(FULL, my_best, 4));
    my_best = min(my_best, __shfl_xor_sync(FULL, my_best, 2));
    my_best = min(my_best, __shfl_xor_sync(FULL, my_best, 1));

    int best_lb = (int)(my_best >> 8);
    int best_id = (int)(my_best & 0xFFu);
    int win_id = best_id;
    int wh = (win_id >> 7) & 1, wp = (win_id >> 6) & 1, wwi = win_id & 63;

    uint32_t pA0 = wh ? pk1 : pk0, pB0 = wh ? pk3 : pk2;
    int c = lane >> 2, r = lane & 3;
    int s0 = (lane < 24) ? ((C_H6_WORDS_PK[wwi] >> (c << 1)) & 3) : 0;
    uint8_t m0 = C_MOG_MASK16[(wp << 3) | (s0 << 1)];
    int bit0 = (m0 >> r) & 1;
    uint32_t v0 = bit0 ? pB0 : pA0;
    uint32_t v1 = bit0 ? pA0 : pB0;
    int b0 = (int)(v0 & 0xFFFu), b1 = (int)(v1 & 0xFFFu);
    b0 += __shfl_xor_sync(FULL, b0, 1); b0 += __shfl_xor_sync(FULL, b0, 2);
    b1 += __shfl_xor_sync(FULL, b1, 1); b1 += __shfl_xor_sync(FULL, b1, 2);
    int tb_c = (b1 < b0) ? 1 : 0;
    int pen_c = (b1 < b0) ? (b0 - b1) : (b1 - b0);
    uint32_t tb_bal = __ballot_sync(FULL, (lane < 24) && (r == 0) && tb_c);
    int tp_acc = __popc(tb_bal) & 1;
    if (tp_acc != wp) {
        int pkey = ((lane < 24) && (r == 0)) ? ((pen_c << 3) | c) : 0x7FFFFFFF;
        pkey = min(pkey, __shfl_xor_sync(FULL, pkey, 16));
        pkey = min(pkey, __shfl_xor_sync(FULL, pkey, 8));
        pkey = min(pkey, __shfl_xor_sync(FULL, pkey, 4));
        int flip_c = __shfl_sync(FULL, pkey, 0) & 7;
        if (c == flip_c) tb_c ^= 1;
    }
    uint32_t v_win = tb_c ? v1 : v0;
    uint32_t zp_bal = __ballot_sync(FULL, (lane < 24) && ((v_win >> 26) & 1u));
    int zp_tot = __popc(zp_bal) & 1;

    int win_tb_zf = 0;
    if (zp_tot == wh) {
        uint32_t tb_fin = __ballot_sync(FULL, (lane < 24) && (r == 0) && tb_c);
        win_tb_zf = (int)((tb_fin & 1u) | ((tb_fin >> 3) & 2u) | ((tb_fin >> 6) & 4u)
                        | ((tb_fin >> 9) & 8u) | ((tb_fin >> 12) & 16u) | ((tb_fin >> 15) & 32u));
        out_win_id = win_id;
        out_tb_zf = win_tb_zf;
        constexpr int F = 1 << SHIFT;
        constexpr int HALF = 1 << (SHIFT + 1);
        int bit_f = bit0 ^ tb_c;
        int res = wh + (bit_f << 1);
        int w = yi - res * F;
        int z = (w + HALF) >> (SHIFT + 2);
        return (lane < 24) ? (w - (z << (SHIFT + 2))) : 0;
    }

    int best_valid = eval_leech_cw_warp32(lane, wh, wp, wwi, pA0, pB0, win_tb_zf);
    if (best_valid > best_lb) {
        auto scan_slot = [&](int h_s, int b_s, uint32_t slot_lb) {
            int cid = (h_s << 7) | (p_lane << 6) | (b_s << 4) | idx_lane;
            bool hit = ((int)slot_lb < best_valid) && (cid != best_id);
            uint32_t msk = __ballot_sync(FULL, hit);
            while (msk) {
                int src = __ffs(msk) - 1;
                msk &= msk - 1u;
                int cand_lb = __shfl_sync(FULL, (int)slot_lb, src);
                if (cand_lb < best_valid) {
                    int cand_id = __shfl_sync(FULL, cid, src);
                    int ch = (cand_id >> 7) & 1, cp = (cand_id >> 6) & 1, cwi = cand_id & 63;
                    uint32_t cA = ch ? pk1 : pk0, cB = ch ? pk3 : pk2;
                    int tz = 0;
                    int d_ex = eval_leech_cw_warp32(lane, ch, cp, cwi, cA, cB, tz);
                    if (d_ex < best_valid) {
                        best_valid = d_ex;
                        win_id = cand_id;
                        win_tb_zf = tz;
                    }
                }
            }
        };
        scan_slot(0, 0, lb_pk0 & 0xFFFFu);
        scan_slot(0, 1, lb_pk0 >> 16);
        scan_slot(0, 2, lb_pk1 & 0xFFFFu);
        scan_slot(0, 3, lb_pk1 >> 16);
        scan_slot(1, 0, lb_pk2 & 0xFFFFu);
        scan_slot(1, 1, lb_pk2 >> 16);
        scan_slot(1, 2, lb_pk3 & 0xFFFFu);
        scan_slot(1, 3, lb_pk3 >> 16);
    }

    wh = (win_id >> 7) & 1; wp = (win_id >> 6) & 1; wwi = win_id & 63;
    out_win_id = win_id;
    out_tb_zf = win_tb_zf;
    return l24_reconstruct_residual_lane<SHIFT>(lane, yi, wh, wp, wwi, win_tb_zf, wh ? pk1 : pk0, wh ? pk3 : pk2);
}

// ----------------------------------------------------------------------------
// CANDIDATE 3: L24_SubWarp16_P4_Branchless (16-lane sub-warp, 2 vecs/warp!)
// ----------------------------------------------------------------------------
template <int SHIFT>
__device__ __forceinline__ void q_leech24_subwarp16_p4(
    int lane, int y_lo, int y_hi, int& out_res_lo, int& out_res_hi, int& out_win_id, int& out_tb_zf)
{
    constexpr uint32_t FULL = 0xFFFFFFFFu;
    int base_l = lane & 16;
    int sl = lane & 15;

    uint32_t lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
    l24_coord_metrics<SHIFT>(y_lo, lo0, lo1, lo2, lo3);
    l24_coord_metrics<SHIFT>(y_hi, hi0, hi1, hi2, hi3);

    int sa_sl = sl >> 2, sb_sl = sl & 3;
    uint32_t my_best = 0x7FFFFFFFu;

    #pragma unroll 1
    for (int sec = 0; sec < 4; ++sec) {
        int h = sec >> 1, p = sec & 1;
        uint32_t lA = h ? lo1 : lo0, lB = h ? lo3 : lo2;
        uint32_t hA = h ? hi1 : hi0, hB = h ? hi3 : hi2;
        uint8_t my_m = C_MOG_MASK16[(p << 3) | (sl & 7)];
        uint32_t P0_01 = 0u, P0_23 = 0u, P1_01 = 0u, P1_23 = 0u, P2_01 = 0u, P2_23 = 0u;

        #pragma unroll 1
        for (int t = 0; t < 3; ++t) {
            uint32_t a0, b0, a1, b1, a2, b2, a3, b3;
            if (t < 2) {
                int bi = base_l | (t << 3) | ((sl >> 3) << 2);
                a0 = __shfl_sync(FULL, lA, bi + 0); b0 = __shfl_sync(FULL, lB, bi + 0);
                a1 = __shfl_sync(FULL, lA, bi + 1); b1 = __shfl_sync(FULL, lB, bi + 1);
                a2 = __shfl_sync(FULL, lA, bi + 2); b2 = __shfl_sync(FULL, lB, bi + 2);
                a3 = __shfl_sync(FULL, lA, bi + 3); b3 = __shfl_sync(FULL, lB, bi + 3);
            } else {
                int bi = base_l | ((sl >> 3) << 2);
                a0 = __shfl_sync(FULL, hA, bi + 0); b0 = __shfl_sync(FULL, hB, bi + 0);
                a1 = __shfl_sync(FULL, hA, bi + 1); b1 = __shfl_sync(FULL, hB, bi + 1);
                a2 = __shfl_sync(FULL, hA, bi + 2); b2 = __shfl_sync(FULL, hB, bi + 2);
                a3 = __shfl_sync(FULL, hA, bi + 3); b3 = __shfl_sync(FULL, hB, bi + 3);
            }
            uint32_t v0 = (my_m & 1) ? b0 : a0;
            uint32_t v1 = (my_m & 2) ? b1 : a1;
            uint32_t v2 = (my_m & 4) ? b2 : a2;
            uint32_t v3 = (my_m & 8) ? b3 : a3;
            uint32_t bd = (v0 & 0xFFFu) + (v1 & 0xFFFu) + (v2 & 0xFFFu) + (v3 & 0xFFFu);
            uint32_t md = min(min((v0 >> 12) & 0x3FFFu, (v1 >> 12) & 0x3FFFu),
                              min((v2 >> 12) & 0x3FFFu, (v3 >> 12) & 0x3FFFu));
            uint32_t zp = ((lop3_imm<0x96>(v0, v1, v2) ^ v3) >> 26) & 1u;
            uint32_t col_c01 = (zp ? (bd + md) : bd) | ((zp ? bd : (bd + md)) << 16);

            uint32_t A0 = __shfl_sync(FULL, col_c01, base_l | (sa_sl << 1));
            uint32_t A1 = __shfl_sync(FULL, col_c01, base_l | (sa_sl << 1) | 1);
            uint32_t B0 = __shfl_sync(FULL, col_c01, base_l | 8 | (sb_sl << 1));
            uint32_t B1 = __shfl_sync(FULL, col_c01, base_l | 8 | (sb_sl << 1) | 1);
            uint32_t a00 = A0 & 0xFFFFu, a01 = A0 >> 16, a10 = A1 & 0xFFFFu, a11 = A1 >> 16;
            uint32_t b00 = B0 & 0xFFFFu, b01 = B0 >> 16, b10 = B1 & 0xFFFFu, b11 = B1 >> 16;
            uint32_t s00 = min(min(a00 + b00, a01 + b01), min(a10 + b10, a11 + b11));
            uint32_t s01 = min(min(a00 + b01, a01 + b00), min(a10 + b11, a11 + b10));
            uint32_t s10 = min(min(a00 + b10, a01 + b11), min(a10 + b00, a11 + b01));
            uint32_t s11 = min(min(a00 + b11, a01 + b10), min(a10 + b01, a11 + b00));
            uint32_t pk01 = s00 | (s01 << 16), pk23 = s10 | (s11 << 16);
            if (t == 0) { P0_01 = pk01; P0_23 = pk23; }
            else if (t == 1) { P1_01 = pk01; P1_23 = pk23; }
            else { P2_01 = pk01; P2_23 = pk23; }
        }

        int T = (p << 1) | h;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            int wi = (b << 4) | sl;
            uint16_t pp = C_H6_PAIRS_PK[wi];
            uint32_t A01 = __shfl_sync(FULL, P0_01, base_l | (pp & 15));
            uint32_t A23 = __shfl_sync(FULL, P0_23, base_l | (pp & 15));
            uint32_t B01 = __shfl_sync(FULL, P1_01, base_l | ((pp >> 4) & 15));
            uint32_t B23 = __shfl_sync(FULL, P1_23, base_l | ((pp >> 4) & 15));
            uint32_t C01 = __shfl_sync(FULL, P2_01, base_l | ((pp >> 8) & 15));
            uint32_t C23 = __shfl_sync(FULL, P2_23, base_l | ((pp >> 8) & 15));
            uint32_t a0 = A01 & 0xFFFFu, a1 = A01 >> 16, a2 = A23 & 0xFFFFu, a3 = A23 >> 16;
            uint32_t b0 = B01 & 0xFFFFu, b1 = B01 >> 16, b2 = B23 & 0xFFFFu, b3 = B23 >> 16;
            uint32_t c0 = C01 & 0xFFFFu, c1 = C01 >> 16, c2 = C23 & 0xFFFFu, c3 = C23 >> 16;
            uint32_t ab0 = min(min(a0 + b0, a1 + b1), min(a2 + b2, a3 + b3));
            uint32_t ab1 = min(min(a0 + b1, a1 + b0), min(a2 + b3, a3 + b2));
            uint32_t ab2 = min(min(a0 + b2, a1 + b3), min(a2 + b0, a3 + b1));
            uint32_t ab3 = min(min(a0 + b3, a1 + b2), min(a2 + b1, a3 + b0));
            uint32_t ct0 = (T == 0) ? c0 : ((T == 1) ? c1 : ((T == 2) ? c2 : c3));
            uint32_t ct1 = (T == 0) ? c1 : ((T == 1) ? c0 : ((T == 2) ? c3 : c2));
            uint32_t ct2 = (T == 0) ? c2 : ((T == 1) ? c3 : ((T == 2) ? c0 : c1));
            uint32_t ct3 = (T == 0) ? c3 : ((T == 1) ? c2 : ((T == 2) ? c1 : c0));
            uint32_t cost = min(min(ab0 + ct0, ab1 + ct1), min(ab2 + ct2, ab3 + ct3));
            my_best = min(my_best, (cost << 8) | (uint32_t)((sec << 6) | wi));
        }
    }

    my_best = min(my_best, __shfl_xor_sync(FULL, my_best, 8));
    my_best = min(my_best, __shfl_xor_sync(FULL, my_best, 4));
    my_best = min(my_best, __shfl_xor_sync(FULL, my_best, 2));
    my_best = min(my_best, __shfl_xor_sync(FULL, my_best, 1));
    int win_id = (int)(my_best & 0xFFu);
    int wh = (win_id >> 7) & 1, wp = (win_id >> 6) & 1, wwi = win_id & 63;
    uint32_t lA = wh ? lo1 : lo0, lB = wh ? lo3 : lo2;
    uint32_t hA = wh ? hi1 : hi0, hB = wh ? hi3 : hi2;
    uint16_t wpk = C_H6_WORDS_PK[wwi];

    // Exact 4-state backpointer recovery inside 16 lanes (convergent shuffles across all 32 lanes!)
    int col_i = (sl < 12) ? (sl >> 1) : 0;
    int tb_i = sl & 1;
    int sym_i = (wpk >> (col_i << 1)) & 3;
    uint8_t cm = C_MOG_MASK16[(wp << 3) | (sym_i << 1) | tb_i];
    int bi_lo = base_l | ((col_i & 3) << 2);
    int bi_hi = base_l | ((col_i & 1) << 2);
    uint32_t la0 = __shfl_sync(FULL, lA, bi_lo + 0), lb0 = __shfl_sync(FULL, lB, bi_lo + 0);
    uint32_t la1 = __shfl_sync(FULL, lA, bi_lo + 1), lb1 = __shfl_sync(FULL, lB, bi_lo + 1);
    uint32_t la2 = __shfl_sync(FULL, lA, bi_lo + 2), lb2 = __shfl_sync(FULL, lB, bi_lo + 2);
    uint32_t la3 = __shfl_sync(FULL, lA, bi_lo + 3), lb3 = __shfl_sync(FULL, lB, bi_lo + 3);
    uint32_t ha0 = __shfl_sync(FULL, hA, bi_hi + 0), hb0 = __shfl_sync(FULL, hB, bi_hi + 0);
    uint32_t ha1 = __shfl_sync(FULL, hA, bi_hi + 1), hb1 = __shfl_sync(FULL, hB, bi_hi + 1);
    uint32_t ha2 = __shfl_sync(FULL, hA, bi_hi + 2), hb2 = __shfl_sync(FULL, hB, bi_hi + 2);
    uint32_t ha3 = __shfl_sync(FULL, hA, bi_hi + 3), hb3 = __shfl_sync(FULL, hB, bi_hi + 3);
    bool is_hi = (col_i >= 4);
    uint32_t ca0 = is_hi ? ha0 : la0, cb0 = is_hi ? hb0 : lb0;
    uint32_t ca1 = is_hi ? ha1 : la1, cb1 = is_hi ? hb1 : lb1;
    uint32_t ca2 = is_hi ? ha2 : la2, cb2 = is_hi ? hb2 : lb2;
    uint32_t ca3 = is_hi ? ha3 : la3, cb3 = is_hi ? hb3 : lb3;

    uint32_t cv0 = (cm & 1) ? cb0 : ca0, cv1 = (cm & 2) ? cb1 : ca1, cv2 = (cm & 4) ? cb2 : ca2, cv3 = (cm & 8) ? cb3 : ca3;
    uint32_t cbd = (cv0 & 0xFFFu) + (cv1 & 0xFFFu) + (cv2 & 0xFFFu) + (cv3 & 0xFFFu);
    uint32_t cmd = min(min((cv0 >> 12) & 0x3FFFu, (cv1 >> 12) & 0x3FFFu), min((cv2 >> 12) & 0x3FFFu, (cv3 >> 12) & 0x3FFFu));
    uint32_t czp = ((lop3_imm<0x96>(cv0, cv1, cv2) ^ cv3) >> 26) & 1u;
    uint32_t cz0 = ((czp ? (cbd + cmd) : cbd) << 1) | czp;
    uint32_t cz1 = ((czp ? cbd : (cbd + cmd)) << 1) | (czp ^ 1u);
    uint32_t c_pack = cz0 | (cz1 << 16);

    int pt = (sl < 12) ? (sl >> 2) : 0, st = sl & 3, st_tb = st >> 1, st_z = st & 1;
    uint32_t PA0 = __shfl_sync(FULL, c_pack, base_l | (pt << 2));
    uint32_t PA1 = __shfl_sync(FULL, c_pack, base_l | (pt << 2) | 1);
    uint32_t PB0 = __shfl_sync(FULL, c_pack, base_l | (pt << 2) | 2);
    uint32_t PB1 = __shfl_sync(FULL, c_pack, base_l | (pt << 2) | 3);
    uint32_t best_pr = 0x7FFFFFFFu;
    #pragma unroll
    for (int tba = 0; tba < 2; ++tba) {
        int tbb = tba ^ st_tb;
        #pragma unroll
        for (int za = 0; za < 2; ++za) {
            int zb = za ^ st_z;
            uint32_t ea = za ? ((tba ? PA1 : PA0) >> 16) : ((tba ? PA1 : PA0) & 0xFFFFu);
            uint32_t eb = zb ? ((tbb ? PB1 : PB0) >> 16) : ((tbb ? PB1 : PB0) & 0xFFFFu);
            uint32_t cand = (((ea >> 1) + (eb >> 1)) << 4)
                          | ((uint32_t)tba << 3) | ((ea & 1u) << 2)
                          | ((uint32_t)tbb << 1) | (eb & 1u);
            best_pr = min(best_pr, cand);
        }
    }

    int T = (wp << 1) | wh;
    int ms0 = sl >> 2, ms1 = sl & 3, ms2 = ms0 ^ ms1 ^ T;
    uint32_t vP0 = __shfl_sync(FULL, best_pr, base_l | ms0);
    uint32_t vP1 = __shfl_sync(FULL, best_pr, base_l | (4 + ms1));
    uint32_t vP2 = __shfl_sync(FULL, best_pr, base_l | (8 + ms2));
    uint32_t my_m = (((vP0 >> 4) + (vP1 >> 4) + (vP2 >> 4)) << 12) | (vP0 & 15u) | ((vP1 & 15u) << 4) | ((vP2 & 15u) << 8);
    my_m = min(my_m, __shfl_xor_sync(FULL, my_m, 8));
    my_m = min(my_m, __shfl_xor_sync(FULL, my_m, 4));
    my_m = min(my_m, __shfl_xor_sync(FULL, my_m, 2));
    my_m = min(my_m, __shfl_xor_sync(FULL, my_m, 1));
    uint32_t bp0 = my_m & 15u, bp1 = (my_m >> 4) & 15u, bp2 = (my_m >> 8) & 15u;
    int tb_bits = (int)(((bp0 >> 3) & 1u) | (((bp0 >> 1) & 1u) << 1)
                      | (((bp1 >> 3) & 1u) << 2) | (((bp1 >> 1) & 1u) << 3)
                      | (((bp2 >> 3) & 1u) << 4) | (((bp2 >> 1) & 1u) << 5));
    int zf_bits = (int)(((bp0 >> 2) & 1u) | ((bp0 & 1u) << 1)
                      | (((bp1 >> 2) & 1u) << 2) | ((bp1 & 1u) << 3)
                      | (((bp2 >> 2) & 1u) << 4) | ((bp2 & 1u) << 5));
    int tz = tb_bits | (zf_bits << 6);
    out_win_id = win_id;
    out_tb_zf = tz;

    // Convergent residual reconstruction (ALL 32 lanes enter both calls!)
    out_res_lo = l24_reconstruct_residual_lane<SHIFT>(sl, y_lo, wh, wp, wwi, tz, lA, lB);
    out_res_hi = l24_reconstruct_residual_lane<SHIFT>(16 + sl, y_hi, wh, wp, wwi, tz, hA, hB);
}

// ----------------------------------------------------------------------------
// CANDIDATE 4: L24_SubWarp8_P4_Branchless (8-lane sub-warp, 4 vecs/warp!)
// ----------------------------------------------------------------------------
template <int SHIFT>
__device__ __forceinline__ void q_leech24_subwarp8_p4(
    int lane, int y0, int y1, int y2, int& r0_out, int& r1_out, int& r2_out, int& out_win_id, int& out_tb_zf)
{
    constexpr uint32_t FULL = 0xFFFFFFFFu;
    int base_l = lane & 24;
    int sl = lane & 7;

    uint32_t a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3;
    l24_coord_metrics<SHIFT>(y0, a0, a1, a2, a3);
    l24_coord_metrics<SHIFT>(y1, b0, b1, b2, b3);
    l24_coord_metrics<SHIFT>(y2, c0, c1, c2, c3);

    uint32_t my_best = 0x7FFFFFFFu;

    #pragma unroll 1
    for (int sec = 0; sec < 4; ++sec) {
        int h = sec >> 1, p = sec & 1;
        uint8_t my_m = C_MOG_MASK16[(p << 3) | sl];
        uint32_t P0_l01 = 0u, P0_l23 = 0u, P0_h01 = 0u, P0_h23 = 0u;
        uint32_t P1_l01 = 0u, P1_l23 = 0u, P1_h01 = 0u, P1_h23 = 0u;
        uint32_t P2_l01 = 0u, P2_l23 = 0u, P2_h01 = 0u, P2_h23 = 0u;

        #pragma unroll 1
        for (int t = 0; t < 3; ++t) {
            uint32_t tA = (t == 0) ? (h ? a1 : a0) : ((t == 1) ? (h ? b1 : b0) : (h ? c1 : c0));
            uint32_t tB = (t == 0) ? (h ? a3 : a2) : ((t == 1) ? (h ? b3 : b2) : (h ? c3 : c2));
            auto eval_col = [&](int off4) -> uint32_t {
                uint32_t x0 = __shfl_sync(FULL, tA, base_l | (off4 + 0)), y0_ = __shfl_sync(FULL, tB, base_l | (off4 + 0));
                uint32_t x1 = __shfl_sync(FULL, tA, base_l | (off4 + 1)), y1_ = __shfl_sync(FULL, tB, base_l | (off4 + 1));
                uint32_t x2 = __shfl_sync(FULL, tA, base_l | (off4 + 2)), y2_ = __shfl_sync(FULL, tB, base_l | (off4 + 2));
                uint32_t x3 = __shfl_sync(FULL, tA, base_l | (off4 + 3)), y3_ = __shfl_sync(FULL, tB, base_l | (off4 + 3));
                uint32_t v0 = (my_m & 1) ? y0_ : x0, v1 = (my_m & 2) ? y1_ : x1, v2 = (my_m & 4) ? y2_ : x2, v3 = (my_m & 8) ? y3_ : x3;
                uint32_t bd = (v0 & 0xFFFu) + (v1 & 0xFFFu) + (v2 & 0xFFFu) + (v3 & 0xFFFu);
                uint32_t md = min(min((v0 >> 12) & 0x3FFFu, (v1 >> 12) & 0x3FFFu), min((v2 >> 12) & 0x3FFFu, (v3 >> 12) & 0x3FFFu));
                uint32_t zp = ((lop3_imm<0x96>(v0, v1, v2) ^ v3) >> 26) & 1u;
                return (zp ? (bd + md) : bd) | ((zp ? bd : (bd + md)) << 16);
            };
            uint32_t colA = eval_col(0);
            uint32_t colB = eval_col(4);

            auto make_pair_st = [&](int sa, int sb, uint32_t& out01, uint32_t& out23) {
                uint32_t A0 = __shfl_sync(FULL, colA, base_l | (sa << 1));
                uint32_t A1 = __shfl_sync(FULL, colA, base_l | (sa << 1) | 1);
                uint32_t B0 = __shfl_sync(FULL, colB, base_l | (sb << 1));
                uint32_t B1 = __shfl_sync(FULL, colB, base_l | (sb << 1) | 1);
                uint32_t a00 = A0 & 0xFFFFu, a01 = A0 >> 16, a10 = A1 & 0xFFFFu, a11 = A1 >> 16;
                uint32_t b00 = B0 & 0xFFFFu, b01 = B0 >> 16, b10 = B1 & 0xFFFFu, b11 = B1 >> 16;
                out01 = min(min(a00 + b00, a01 + b01), min(a10 + b10, a11 + b11))
                      | (min(min(a00 + b01, a01 + b00), min(a10 + b11, a11 + b10)) << 16);
                out23 = min(min(a00 + b10, a01 + b11), min(a10 + b00, a11 + b01))
                      | (min(min(a00 + b11, a01 + b10), min(a10 + b01, a11 + b00)) << 16);
            };
            uint32_t l01, l23, h01, h23;
            make_pair_st(sl >> 2, sl & 3, l01, l23);
            make_pair_st(2 + (sl >> 2), sl & 3, h01, h23);
            if (t == 0) { P0_l01 = l01; P0_l23 = l23; P0_h01 = h01; P0_h23 = h23; }
            else if (t == 1) { P1_l01 = l01; P1_l23 = l23; P1_h01 = h01; P1_h23 = h23; }
            else { P2_l01 = l01; P2_l23 = l23; P2_h01 = h01; P2_h23 = h23; }
        }

        int T = (p << 1) | h;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            int wi = (b << 3) | sl;
            uint16_t pp = C_H6_PAIRS_PK[wi];
            int p0 = pp & 15, p1 = (pp >> 4) & 15, p2 = (pp >> 8) & 15;
            auto fetch_p = [&](uint32_t lo01, uint32_t lo23, uint32_t hi01, uint32_t hi23, int pid, uint32_t& o01, uint32_t& o23) {
                uint32_t x01 = __shfl_sync(FULL, lo01, base_l | (pid & 7));
                uint32_t x23 = __shfl_sync(FULL, lo23, base_l | (pid & 7));
                uint32_t y01 = __shfl_sync(FULL, hi01, base_l | (pid & 7));
                uint32_t y23 = __shfl_sync(FULL, hi23, base_l | (pid & 7));
                o01 = (pid & 8) ? y01 : x01;
                o23 = (pid & 8) ? y23 : x23;
            };
            uint32_t A01, A23, B01, B23, C01, C23;
            fetch_p(P0_l01, P0_l23, P0_h01, P0_h23, p0, A01, A23);
            fetch_p(P1_l01, P1_l23, P1_h01, P1_h23, p1, B01, B23);
            fetch_p(P2_l01, P2_l23, P2_h01, P2_h23, p2, C01, C23);
            uint32_t wa0 = A01 & 0xFFFFu, wa1 = A01 >> 16, wa2 = A23 & 0xFFFFu, wa3 = A23 >> 16;
            uint32_t wb0 = B01 & 0xFFFFu, wb1 = B01 >> 16, wb2 = B23 & 0xFFFFu, wb3 = B23 >> 16;
            uint32_t wc0 = C01 & 0xFFFFu, wc1 = C01 >> 16, wc2 = C23 & 0xFFFFu, wc3 = C23 >> 16;
            uint32_t ab0 = min(min(wa0 + wb0, wa1 + wb1), min(wa2 + wb2, wa3 + wb3));
            uint32_t ab1 = min(min(wa0 + wb1, wa1 + wb0), min(wa2 + wb3, wa3 + wb2));
            uint32_t ab2 = min(min(wa0 + wb2, wa1 + wb3), min(wa2 + wb0, wa3 + wb1));
            uint32_t ab3 = min(min(wa0 + wb3, wa1 + wb2), min(wa2 + wb1, wa3 + wb0));
            uint32_t ct0 = (T == 0) ? wc0 : ((T == 1) ? wc1 : ((T == 2) ? wc2 : wc3));
            uint32_t ct1 = (T == 0) ? wc1 : ((T == 1) ? wc0 : ((T == 2) ? wc3 : wc2));
            uint32_t ct2 = (T == 0) ? wc2 : ((T == 1) ? wc3 : ((T == 2) ? wc0 : wc1));
            uint32_t ct3 = (T == 0) ? wc3 : ((T == 1) ? wc2 : ((T == 2) ? wc1 : wc0));
            uint32_t cost = min(min(ab0 + ct0, ab1 + ct1), min(ab2 + ct2, ab3 + ct3));
            my_best = min(my_best, (cost << 8) | (uint32_t)((sec << 6) | wi));
        }
    }

    my_best = min(my_best, __shfl_xor_sync(FULL, my_best, 4));
    my_best = min(my_best, __shfl_xor_sync(FULL, my_best, 2));
    my_best = min(my_best, __shfl_xor_sync(FULL, my_best, 1));
    int win_id = (int)(my_best & 0xFFu);
    int wh = (win_id >> 7) & 1, wp = (win_id >> 6) & 1, wwi = win_id & 63;
    uint16_t wpk = C_H6_WORDS_PK[wwi];

    // Convergent 8-lane exact 4-state pair-by-pair backpointer recovery!
    // For each pair t in 0..2: all 8 lanes pass pair t's (tA, tB).
    // Lane sl computes (col = 2*t + ((sl>>1)&1), tb = sl&1), then lanes 0..3 merge states st=sl&3!
    uint32_t bp_p0 = 0x7FFFFFFFu, bp_p1 = 0x7FFFFFFFu, bp_p2 = 0x7FFFFFFFu;
    int col_side = (sl >> 1) & 1, tb_sel = sl & 1;
    int st = sl & 3, st_tb = st >> 1, st_z = st & 1;
    #pragma unroll
    for (int t = 0; t < 3; ++t) {
        uint32_t tA = (t == 0) ? (wh ? a1 : a0) : ((t == 1) ? (wh ? b1 : b0) : (wh ? c1 : c0));
        uint32_t tB = (t == 0) ? (wh ? a3 : a2) : ((t == 1) ? (wh ? b3 : b2) : (wh ? c3 : c2));
        int col_idx = (t << 1) | col_side;
        int sym = (wpk >> (col_idx << 1)) & 3;
        uint8_t m = C_MOG_MASK16[(wp << 3) | (sym << 1) | tb_sel];
        int off4 = col_side << 2;
        uint32_t x0 = __shfl_sync(FULL, tA, base_l | (off4 + 0)), y0_ = __shfl_sync(FULL, tB, base_l | (off4 + 0));
        uint32_t x1 = __shfl_sync(FULL, tA, base_l | (off4 + 1)), y1_ = __shfl_sync(FULL, tB, base_l | (off4 + 1));
        uint32_t x2 = __shfl_sync(FULL, tA, base_l | (off4 + 2)), y2_ = __shfl_sync(FULL, tB, base_l | (off4 + 2));
        uint32_t x3 = __shfl_sync(FULL, tA, base_l | (off4 + 3)), y3_ = __shfl_sync(FULL, tB, base_l | (off4 + 3));
        uint32_t v0 = (m & 1) ? y0_ : x0, v1 = (m & 2) ? y1_ : x1, v2 = (m & 4) ? y2_ : x2, v3 = (m & 8) ? y3_ : x3;
        uint32_t bd = (v0 & 0xFFFu) + (v1 & 0xFFFu) + (v2 & 0xFFFu) + (v3 & 0xFFFu);
        uint32_t md = min(min((v0 >> 12) & 0x3FFFu, (v1 >> 12) & 0x3FFFu), min((v2 >> 12) & 0x3FFFu, (v3 >> 12) & 0x3FFFu));
        uint32_t zp = ((lop3_imm<0x96>(v0, v1, v2) ^ v3) >> 26) & 1u;
        uint32_t c_pk = (((zp ? (bd + md) : bd) << 1) | zp) | ((((zp ? bd : (bd + md)) << 1) | (zp ^ 1u)) << 16);

        uint32_t A0 = __shfl_sync(FULL, c_pk, base_l | 0);
        uint32_t A1 = __shfl_sync(FULL, c_pk, base_l | 1);
        uint32_t B0 = __shfl_sync(FULL, c_pk, base_l | 2);
        uint32_t B1 = __shfl_sync(FULL, c_pk, base_l | 3);
        uint32_t bp = 0x7FFFFFFFu;
        #pragma unroll
        for (int tba = 0; tba < 2; ++tba) {
            int tbb = tba ^ st_tb;
            #pragma unroll
            for (int za = 0; za < 2; ++za) {
                int zb = za ^ st_z;
                uint32_t ea = za ? ((tba ? A1 : A0) >> 16) : ((tba ? A1 : A0) & 0xFFFFu);
                uint32_t eb = zb ? ((tbb ? B1 : B0) >> 16) : ((tbb ? B1 : B0) & 0xFFFFu);
                uint32_t cand = (((ea >> 1) + (eb >> 1)) << 4)
                              | ((uint32_t)tba << 3) | ((ea & 1u) << 2)
                              | ((uint32_t)tbb << 1) | (eb & 1u);
                bp = min(bp, cand);
            }
        }
        if (t == 0) bp_p0 = bp; else if (t == 1) bp_p1 = bp; else bp_p2 = bp;
    }

    int T = (wp << 1) | wh;
    uint32_t my_m = 0x7FFFFFFFu;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        int sid = (k << 3) | sl;
        int ms0 = sid >> 2, ms1 = sid & 3, ms2 = ms0 ^ ms1 ^ T;
        uint32_t v0 = __shfl_sync(FULL, bp_p0, base_l | ms0);
        uint32_t v1 = __shfl_sync(FULL, bp_p1, base_l | ms1);
        uint32_t v2 = __shfl_sync(FULL, bp_p2, base_l | ms2);
        uint32_t m = (((v0 >> 4) + (v1 >> 4) + (v2 >> 4)) << 12) | (v0 & 15u) | ((v1 & 15u) << 4) | ((v2 & 15u) << 8);
        my_m = min(my_m, m);
    }
    my_m = min(my_m, __shfl_xor_sync(FULL, my_m, 4));
    my_m = min(my_m, __shfl_xor_sync(FULL, my_m, 2));
    my_m = min(my_m, __shfl_xor_sync(FULL, my_m, 1));
    uint32_t wbp0 = my_m & 15u, wbp1 = (my_m >> 4) & 15u, wbp2 = (my_m >> 8) & 15u;
    int tb_bits = (int)(((wbp0 >> 3) & 1u) | (((wbp0 >> 1) & 1u) << 1)
                      | (((wbp1 >> 3) & 1u) << 2) | (((wbp1 >> 1) & 1u) << 3)
                      | (((wbp2 >> 3) & 1u) << 4) | (((wbp2 >> 1) & 1u) << 5));
    int zf_bits = (int)(((wbp0 >> 2) & 1u) | ((wbp0 & 1u) << 1)
                      | (((wbp1 >> 2) & 1u) << 2) | ((wbp1 & 1u) << 3)
                      | (((wbp2 >> 2) & 1u) << 4) | ((wbp2 & 1u) << 5));
    int tz = tb_bits | (zf_bits << 6);
    out_win_id = win_id;
    out_tb_zf = tz;

    r0_out = l24_reconstruct_residual_lane<SHIFT>(sl,      y0, wh, wp, wwi, tz, wh ? a1 : a0, wh ? a3 : a2);
    r1_out = l24_reconstruct_residual_lane<SHIFT>(8 + sl,  y1, wh, wp, wwi, tz, wh ? b1 : b0, wh ? b3 : b2);
    r2_out = l24_reconstruct_residual_lane<SHIFT>(16 + sl, y2, wh, wp, wwi, tz, wh ? c1 : c0, wh ? c3 : c2);
}

// ----------------------------------------------------------------------------
// CANDIDATE 5: L24_UniformWarp_Lop3BDD_Pruned
//   32-lane warp runs parallel Kasami Golay G24 BDD on hard decisions r_0 & r_1
//   -> prunes half-lattice h whenever D_base(h) >= U_bdd, and feeds U_bdd into
//   the exact D6/4-state warp trellis!
// ----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t warp_golay_bdd_mog(int lane, uint32_t r_mog) {
    constexpr uint32_t FULL = 0xFFFFFFFFu;
    bool sbit = (lane < 24) && (((r_mog >> C_G24_PERM[lane]) & 1u) != 0u);
    uint32_t r_sys = __ballot_sync(FULL, sbit);

    bool b1 = (lane < 12) && ((__popc(r_sys & C_G24_HROW[lane]) & 1) != 0);
    uint32_t s1 = __ballot_sync(FULL, b1);
    bool b2 = (lane < 12) && ((__popc(s1 & C_G24_PROW[lane]) & 1) != 0);
    uint32_t s2 = __ballot_sync(FULL, b2);

    uint32_t err_sys = 0u;
    if (__popc(s1) <= 3) {
        err_sys = s1 << 12;
    } else if (__popc(s2) <= 3) {
        err_sys = s2;
    } else {
        bool hit_l = (lane < 12) && (__popc(s1 ^ C_G24_PROW[lane]) <= 2);
        bool hit_r = (lane >= 12 && lane < 24) && (__popc(s2 ^ C_G24_PTROW[lane - 12]) <= 2);
        uint32_t m_l = __ballot_sync(FULL, hit_l);
        uint32_t m_r = __ballot_sync(FULL, hit_r) >> 12;
        if (m_l) {
            int i = __ffs(m_l) - 1;
            err_sys = (1u << i) | ((s1 ^ C_G24_PROW[i]) << 12);
        } else if (m_r) {
            int j = __ffs(m_r) - 1;
            err_sys = (s2 ^ C_G24_PTROW[j]) | (1u << (12 + j));
        } else {
            err_sys = s1 << 12;
        }
    }
    uint32_t c_sys = r_sys ^ err_sys;
    bool mbit = (lane < 24) && (((c_sys >> C_G24_INV_PERM[lane]) & 1u) != 0u);
    return __ballot_sync(FULL, mbit);
}

template <int SHIFT>
__device__ __forceinline__ int q_leech24_warp32_lop3_bdd_pruned(
    int lane, int yi, int& out_win_id, int& out_tb_zf)
{
    constexpr uint32_t FULL = 0xFFFFFFFFu;
    uint32_t pk0, pk1, pk2, pk3;
    l24_coord_metrics<SHIFT>(yi, pk0, pk1, pk2, pk3);

    int D_base[2];
    int U_bdd = 0x7FFFFFFF;
    int bdd_h = 0;
    uint32_t bdd_cmog = 0u;
    int bdd_zflip_coord = -1;

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t pA = h ? pk1 : pk0, pB = h ? pk3 : pk2;
        int d0 = (lane < 24) ? (int)(pA & 0xFFFu) : 0;
        int d1 = (lane < 24) ? (int)(pB & 0xFFFu) : 0;
        int db = min(d0, d1);
        db += __shfl_xor_sync(FULL, db, 16); db += __shfl_xor_sync(FULL, db, 8);
        db += __shfl_xor_sync(FULL, db, 4);  db += __shfl_xor_sync(FULL, db, 2);
        db += __shfl_xor_sync(FULL, db, 1);
        D_base[h] = db;

        uint32_t r_mog = __ballot_sync(FULL, (lane < 24) && (d1 < d0));
        uint32_t c_mog = warp_golay_bdd_mog(lane, r_mog);
        int bit = (c_mog >> lane) & 1;
        uint32_t pk = bit ? pB : pA;
        int dc = (lane < 24) ? (int)(pk & 0xFFFu) : 0;
        int csum = dc;
        csum += __shfl_xor_sync(FULL, csum, 16); csum += __shfl_xor_sync(FULL, csum, 8);
        csum += __shfl_xor_sync(FULL, csum, 4);  csum += __shfl_xor_sync(FULL, csum, 2);
        csum += __shfl_xor_sync(FULL, csum, 1);
        int zp = __popc(__ballot_sync(FULL, (lane < 24) && ((pk >> 26) & 1u))) & 1;
        int zkey = (lane < 24) ? (((int)((pk >> 12) & 0x3FFFu) << 5) | lane) : 0x7FFFFFFF;
        zkey = min(zkey, __shfl_xor_sync(FULL, zkey, 16));
        zkey = min(zkey, __shfl_xor_sync(FULL, zkey, 8));
        zkey = min(zkey, __shfl_xor_sync(FULL, zkey, 4));
        zkey = min(zkey, __shfl_xor_sync(FULL, zkey, 2));
        zkey = min(zkey, __shfl_xor_sync(FULL, zkey, 1));
        int md_b = zkey >> 5, zc_b = zkey & 31;
        int u_h = csum + ((zp != h) ? md_b : 0);
        if (u_h < U_bdd) {
            U_bdd = u_h; bdd_h = h; bdd_cmog = c_mog;
            bdd_zflip_coord = (zp != h) ? zc_b : -1;
        }
    }

    bool run_h0 = (D_base[0] < U_bdd);
    bool run_h1 = (D_base[1] < U_bdd);
    if (!run_h0 && !run_h1) {
        constexpr int F = 1 << SHIFT;
        constexpr int HALF = 1 << (SHIFT + 1);
        constexpr int STEP = 1 << (SHIFT + 2);
        int bit = (bdd_cmog >> lane) & 1;
        int res = bdd_h + (bit << 1);
        int w = yi - res * F;
        int z = (w + HALF) >> (SHIFT + 2);
        int rem = w - (z << (SHIFT + 2));
        if (lane == bdd_zflip_coord) rem += (rem >= 0) ? -STEP : STEP;
        out_win_id = -1; out_tb_zf = 0;
        return (lane < 24) ? rem : 0;
    }

    int sub = lane & 15;
    uint8_t my_mask = C_MOG_MASK16[sub];
    int p_lane = lane >> 4, sa_lane = (lane >> 2) & 3, sb_lane = lane & 3;
    int idx_lane = lane & 15;
    uint32_t lb_pk0 = 0xFFFFFFFFu, lb_pk1 = 0xFFFFFFFFu, lb_pk2 = 0xFFFFFFFFu, lb_pk3 = 0xFFFFFFFFu;
    uint32_t my_best = ((uint32_t)U_bdd << 8) | 0xFFu;

    #pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        if ((h == 0 && !run_h0) || (h == 1 && !run_h1)) continue;
        uint32_t pA = (h == 0) ? pk0 : pk1;
        uint32_t pB = (h == 0) ? pk2 : pk3;
        uint32_t dAB = (pA & 0xFFFu) | ((pB & 0xFFFu) << 16);
        uint32_t pair0 = 0u, pair1 = 0u, pair2 = 0u;
        #pragma unroll 1
        for (int t = 0; t < 3; ++t) {
            int base_i = (t << 3) | ((lane >> 4) << 2);
            uint32_t r0 = __shfl_sync(FULL, dAB, base_i + 0), r1 = __shfl_sync(FULL, dAB, base_i + 1);
            uint32_t r2 = __shfl_sync(FULL, dAB, base_i + 2), r3 = __shfl_sync(FULL, dAB, base_i + 3);
            int b_cost = (int)(((my_mask & 1) ? (r0 >> 16) : (r0 & 0xFFFFu))
                             + ((my_mask & 2) ? (r1 >> 16) : (r1 & 0xFFFFu))
                             + ((my_mask & 4) ? (r2 >> 16) : (r2 & 0xFFFFu))
                             + ((my_mask & 8) ? (r3 >> 16) : (r3 & 0xFFFFu)));
            int b_other = __shfl_xor_sync(FULL, b_cost, 1);
            int cu = min(b_cost, b_other);
            int ct = (b_other >= b_cost) ? (b_other - b_cost) : (b_cost - b_other);
            int cb = (b_other < b_cost) ? 1 : 0;
            uint32_t col_pk = (uint32_t)cu | ((uint32_t)ct << 11) | ((uint32_t)cb << 22);
            uint32_t pkA = __shfl_sync(FULL, col_pk, (p_lane << 3) | (sa_lane << 1));
            uint32_t pkB = __shfl_sync(FULL, col_pk, 16 | (p_lane << 3) | (sb_lane << 1));
            uint32_t pr = ((pkA & 0x7FFu) + (pkB & 0x7FFu))
                        | (min((pkA >> 11) & 0x7FFu, (pkB >> 11) & 0x7FFu) << 12)
                        | ((((pkA ^ pkB) >> 22) & 1u) << 23);
            if (t == 0) pair0 = pr; else if (t == 1) pair1 = pr; else pair2 = pr;
        }
        uint32_t lo_w = 0u, hi_w = 0u;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            int wi = (b << 4) | idx_lane;
            uint16_t pp = C_H6_PAIRS_PK[wi];
            uint32_t q0 = __shfl_sync(FULL, pair0, (p_lane << 4) | (pp & 15));
            uint32_t q1 = __shfl_sync(FULL, pair1, (p_lane << 4) | ((pp >> 4) & 15));
            uint32_t q2 = __shfl_sync(FULL, pair2, (p_lane << 4) | ((pp >> 8) & 15));
            uint32_t u = (q0 & 0xFFFu) + (q1 & 0xFFFu) + (q2 & 0xFFFu);
            int tp = (int)(((lop3_imm<0x96>(q0, q1, q2)) >> 23) & 1u);
            if (tp != p_lane) u += min((q0 >> 12) & 0x7FFu, min((q1 >> 12) & 0x7FFu, (q2 >> 12) & 0x7FFu));
            uint32_t cid = (uint32_t)((h << 7) | (p_lane << 6) | wi);
            my_best = min(my_best, (u << 8) | cid);
            if (b == 0) lo_w = u; else if (b == 1) lo_w |= (u << 16); else if (b == 2) hi_w = u; else hi_w |= (u << 16);
        }
        if (h == 0) { lb_pk0 = lo_w; lb_pk1 = hi_w; } else { lb_pk2 = lo_w; lb_pk3 = hi_w; }
    }

    my_best = min(my_best, __shfl_xor_sync(FULL, my_best, 16));
    my_best = min(my_best, __shfl_xor_sync(FULL, my_best, 8));
    my_best = min(my_best, __shfl_xor_sync(FULL, my_best, 4));
    my_best = min(my_best, __shfl_xor_sync(FULL, my_best, 2));
    my_best = min(my_best, __shfl_xor_sync(FULL, my_best, 1));
    int best_lb = (int)(my_best >> 8);
    int best_id = (int)(my_best & 0xFFu);

    if (best_lb >= U_bdd) {
        constexpr int F = 1 << SHIFT;
        constexpr int HALF = 1 << (SHIFT + 1);
        constexpr int STEP = 1 << (SHIFT + 2);
        int bit = (bdd_cmog >> lane) & 1;
        int res = bdd_h + (bit << 1);
        int w = yi - res * F;
        int z = (w + HALF) >> (SHIFT + 2);
        int rem = w - (z << (SHIFT + 2));
        if (lane == bdd_zflip_coord) rem += (rem >= 0) ? -STEP : STEP;
        out_win_id = -1; out_tb_zf = 0;
        return (lane < 24) ? rem : 0;
    }

    int best_valid = U_bdd;
    int win_id = -1;
    int win_tb_zf = 0;
    {
        int wh = (best_id >> 7) & 1, wp = (best_id >> 6) & 1, wwi = best_id & 63;
        int tz = 0;
        int d_ex = eval_leech_cw_warp32(lane, wh, wp, wwi, wh ? pk1 : pk0, wh ? pk3 : pk2, tz);
        if (d_ex < best_valid) { best_valid = d_ex; win_id = best_id; win_tb_zf = tz; }
    }
    if (best_valid > best_lb) {
        auto scan_slot = [&](int h_s, int b_s, uint32_t slot_lb) {
            int cid = (h_s << 7) | (p_lane << 6) | (b_s << 4) | idx_lane;
            bool hit = ((int)slot_lb < best_valid) && (cid != best_id);
            uint32_t msk = __ballot_sync(FULL, hit);
            while (msk) {
                int src = __ffs(msk) - 1;
                msk &= msk - 1u;
                int cand_lb = __shfl_sync(FULL, (int)slot_lb, src);
                if (cand_lb < best_valid) {
                    int cand_id = __shfl_sync(FULL, cid, src);
                    int ch = (cand_id >> 7) & 1, cp = (cand_id >> 6) & 1, cwi = cand_id & 63;
                    int tz = 0;
                    int d_ex = eval_leech_cw_warp32(lane, ch, cp, cwi, ch ? pk1 : pk0, ch ? pk3 : pk2, tz);
                    if (d_ex < best_valid) { best_valid = d_ex; win_id = cand_id; win_tb_zf = tz; }
                }
            }
        };
        if (run_h0) {
            scan_slot(0, 0, lb_pk0 & 0xFFFFu); scan_slot(0, 1, lb_pk0 >> 16);
            scan_slot(0, 2, lb_pk1 & 0xFFFFu); scan_slot(0, 3, lb_pk1 >> 16);
        }
        if (run_h1) {
            scan_slot(1, 0, lb_pk2 & 0xFFFFu); scan_slot(1, 1, lb_pk2 >> 16);
            scan_slot(1, 2, lb_pk3 & 0xFFFFu); scan_slot(1, 3, lb_pk3 >> 16);
        }
    }
    if (win_id < 0) {
        constexpr int F = 1 << SHIFT;
        constexpr int HALF = 1 << (SHIFT + 1);
        constexpr int STEP = 1 << (SHIFT + 2);
        int bit = (bdd_cmog >> lane) & 1;
        int res = bdd_h + (bit << 1);
        int w = yi - res * F;
        int z = (w + HALF) >> (SHIFT + 2);
        int rem = w - (z << (SHIFT + 2));
        if (lane == bdd_zflip_coord) rem += (rem >= 0) ? -STEP : STEP;
        out_win_id = -1; out_tb_zf = 0;
        return (lane < 24) ? rem : 0;
    }
    int wh = (win_id >> 7) & 1, wp = (win_id >> 6) & 1, wwi = win_id & 63;
    out_win_id = win_id; out_tb_zf = win_tb_zf;
    return l24_reconstruct_residual_lane<SHIFT>(lane, yi, wh, wp, wwi, win_tb_zf, wh ? pk1 : pk0, wh ? pk3 : pk2);
}

// ============================================================================
// 4. LEECH24 V4 GLOBAL KERNEL WRAPPERS (1 WARP = 1 GROUP OF 32 VECTORS!)
//    Launch with blockDim.x = 128 (4 warps/CTA).
// ============================================================================
template <int K, int HALF>
__device__ __forceinline__ void l24_unpack_group_to_smem(
    int lane, const uint32_t* __restrict__ ptr, uint32_t* s_pk, int16_t s_Y[32][24])
{
    constexpr int BW = HALF ? (24 * K + 12) : (24 * K);
    s_pk[lane] = ptr[lane];
    if (lane + 32 < BW) s_pk[lane + 32] = ptr[lane + 32];
    if (lane + 64 < BW) s_pk[lane + 64] = ptr[lane + 64];
    __syncwarp();
    int r[24];
    const uint8_t* offs = (HALF && K == 2) ? C_L24_OFF_25 : ((!HALF) ? C_L24_OFF_30 : C_L24_OFF_35);
    const uint8_t* ws   = (HALF && K == 2) ? C_L24_W_25   : ((!HALF) ? C_L24_W_30   : C_L24_W_35);
    #pragma unroll
    for (int j = 0; j < 24; ++j) {
        int o = offs[j], w = ws[j];
        int v = (int)((s_pk[o] >> lane) & 1u) | ((int)((s_pk[o + 1] >> lane) & 1u) << 1);
        if (w >= 3) v |= ((int)((s_pk[o + 2] >> lane) & 1u) << 2);
        if (w >= 4) v |= ((int)((s_pk[o + 3] >> lane) & 1u) << 3);
        r[j] = v;
    }
    mul_G_L24_to_smem<HALF>(r, s_Y[lane]);
    __syncwarp();
}

template <int HALF>
__device__ __forceinline__ void l24_load_sq(float* sq, const float* __restrict__ q, int D) {
    if constexpr (!HALF) {
        for (int i = threadIdx.x; i < D; i += blockDim.x) sq[i] = q[i];
    } else {
        for (int p = threadIdx.x; p < (D >> 1); p += blockDim.x) {
            float q0 = q[2 * p], q1 = q[2 * p + 1];
            sq[2 * p] = q0 + q1; sq[2 * p + 1] = q1 - q0;
        }
    }
}

#define DEFINE_L24_WARP32(NAME, K, HALF, SOLVER_FN) \
extern "C" __global__ void NAME(const uint32_t* __restrict__ packed, const float* __restrict__ q, float* __restrict__ out, int ng, int D) { \
    extern __shared__ float sq_l[]; \
    l24_load_sq<HALF>(sq_l, q, D); \
    constexpr int BW = (HALF) ? (24*(K)+12) : (24*(K)); \
    __shared__ uint32_t s_pk[4][BW]; \
    __shared__ int16_t s_Y[4][32][24]; \
    __syncthreads(); \
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31; \
    int g = blockIdx.x * (blockDim.x >> 5) + wid; \
    if (g >= ng) return; \
    const int nb = D / 24; \
    const uint32_t* base = packed + (size_t)g * (size_t)nb * BW; \
    float acc = 0.0f; \
    for (int m = 0; m < nb; ++m) { \
        l24_unpack_group_to_smem<K, HALF>(lane, base + (size_t)m * BW, s_pk[wid], s_Y[wid]); \
        int qo = m * 24; \
        float q_my = (lane < 24) ? sq_l[qo + lane] : 0.0f; \
        _Pragma("unroll 1") for (int v = 0; v < 32; ++v) { \
            int yi = (lane < 24) ? (int)s_Y[wid][v][lane] : 0; \
            int win_id, tz; \
            int res = SOLVER_FN<K>(lane, yi, win_id, tz); \
            float prod = (float)res * q_my; \
            prod += __shfl_xor_sync(0xFFFFFFFFu, prod, 16); \
            prod += __shfl_xor_sync(0xFFFFFFFFu, prod, 8); \
            prod += __shfl_xor_sync(0xFFFFFFFFu, prod, 4); \
            prod += __shfl_xor_sync(0xFFFFFFFFu, prod, 2); \
            prod += __shfl_xor_sync(0xFFFFFFFFu, prod, 1); \
            if (lane == v) acc += prod; \
        } \
    } \
    out[(size_t)g * 32 + lane] = acc; \
}

DEFINE_L24_WARP32(kernel_l24_w32_p4_k2_h1,  2, 1, q_leech24_warp32_p4_branchless)
DEFINE_L24_WARP32(kernel_l24_w32_p4_k3_h0,  3, 0, q_leech24_warp32_p4_branchless)
DEFINE_L24_WARP32(kernel_l24_w32_p4_k3_h1,  3, 1, q_leech24_warp32_p4_branchless)

DEFINE_L24_WARP32(kernel_l24_w32_d6_k2_h1,  2, 1, q_leech24_warp32_d6pruned)
DEFINE_L24_WARP32(kernel_l24_w32_d6_k3_h0,  3, 0, q_leech24_warp32_d6pruned)
DEFINE_L24_WARP32(kernel_l24_w32_d6_k3_h1,  3, 1, q_leech24_warp32_d6pruned)

DEFINE_L24_WARP32(kernel_l24_w32_bdd_k2_h1, 2, 1, q_leech24_warp32_lop3_bdd_pruned)
DEFINE_L24_WARP32(kernel_l24_w32_bdd_k3_h0, 3, 0, q_leech24_warp32_lop3_bdd_pruned)
DEFINE_L24_WARP32(kernel_l24_w32_bdd_k3_h1, 3, 1, q_leech24_warp32_lop3_bdd_pruned)

#define DEFINE_L24_SUBWARP16(NAME, K, HALF) \
extern "C" __global__ void NAME(const uint32_t* __restrict__ packed, const float* __restrict__ q, float* __restrict__ out, int ng, int D) { \
    extern __shared__ float sq_l16[]; \
    l24_load_sq<HALF>(sq_l16, q, D); \
    constexpr int BW = (HALF) ? (24*(K)+12) : (24*(K)); \
    __shared__ uint32_t s_pk[4][BW]; \
    __shared__ int16_t s_Y[4][32][24]; \
    __syncthreads(); \
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31; \
    int g = blockIdx.x * (blockDim.x >> 5) + wid; \
    if (g >= ng) return; \
    const int nb = D / 24; \
    const uint32_t* base = packed + (size_t)g * (size_t)nb * BW; \
    float acc = 0.0f; \
    int sub_id = lane >> 4, sl = lane & 15; \
    for (int m = 0; m < nb; ++m) { \
        l24_unpack_group_to_smem<K, HALF>(lane, base + (size_t)m * BW, s_pk[wid], s_Y[wid]); \
        int qo = m * 24; \
        float q_lo = sq_l16[qo + sl]; \
        float q_hi = (sl < 8) ? sq_l16[qo + 16 + sl] : 0.0f; \
        _Pragma("unroll 1") for (int v2 = 0; v2 < 16; ++v2) { \
            int v = (v2 << 1) | sub_id; \
            int y_lo = (int)s_Y[wid][v][sl]; \
            int y_hi = (sl < 8) ? (int)s_Y[wid][v][16 + sl] : 0; \
            int r_lo, r_hi, win_id, tz; \
            q_leech24_subwarp16_p4<K>(lane, y_lo, y_hi, r_lo, r_hi, win_id, tz); \
            float prod = fmaf((float)r_hi, q_hi, (float)r_lo * q_lo); \
            prod += __shfl_xor_sync(0xFFFFFFFFu, prod, 8); \
            prod += __shfl_xor_sync(0xFFFFFFFFu, prod, 4); \
            prod += __shfl_xor_sync(0xFFFFFFFFu, prod, 2); \
            prod += __shfl_xor_sync(0xFFFFFFFFu, prod, 1); \
            float d0 = __shfl_sync(0xFFFFFFFFu, prod, 0); \
            float d1 = __shfl_sync(0xFFFFFFFFu, prod, 16); \
            if (lane == (v2 << 1)) acc += d0; \
            if (lane == ((v2 << 1) | 1)) acc += d1; \
        } \
    } \
    out[(size_t)g * 32 + lane] = acc; \
}
DEFINE_L24_SUBWARP16(kernel_l24_sw16_p4_k2_h1, 2, 1)
DEFINE_L24_SUBWARP16(kernel_l24_sw16_p4_k3_h0, 3, 0)
DEFINE_L24_SUBWARP16(kernel_l24_sw16_p4_k3_h1, 3, 1)

#define DEFINE_L24_SUBWARP8(NAME, K, HALF) \
extern "C" __global__ void NAME(const uint32_t* __restrict__ packed, const float* __restrict__ q, float* __restrict__ out, int ng, int D) { \
    extern __shared__ float sq_l8[]; \
    l24_load_sq<HALF>(sq_l8, q, D); \
    constexpr int BW = (HALF) ? (24*(K)+12) : (24*(K)); \
    __shared__ uint32_t s_pk[4][BW]; \
    __shared__ int16_t s_Y[4][32][24]; \
    __syncthreads(); \
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31; \
    int g = blockIdx.x * (blockDim.x >> 5) + wid; \
    if (g >= ng) return; \
    const int nb = D / 24; \
    const uint32_t* base = packed + (size_t)g * (size_t)nb * BW; \
    float acc = 0.0f; \
    int sub_id = lane >> 3, sl = lane & 7; \
    for (int m = 0; m < nb; ++m) { \
        l24_unpack_group_to_smem<K, HALF>(lane, base + (size_t)m * BW, s_pk[wid], s_Y[wid]); \
        int qo = m * 24; \
        float q0 = sq_l8[qo + sl], q1 = sq_l8[qo + 8 + sl], q2 = sq_l8[qo + 16 + sl]; \
        _Pragma("unroll 1") for (int v4 = 0; v4 < 8; ++v4) { \
            int v = (v4 << 2) | sub_id; \
            int r0, r1, r2, win_id, tz; \
            q_leech24_subwarp8_p4<K>(lane, (int)s_Y[wid][v][sl], (int)s_Y[wid][v][8 + sl], (int)s_Y[wid][v][16 + sl], r0, r1, r2, win_id, tz); \
            float prod = fmaf((float)r2, q2, fmaf((float)r1, q1, (float)r0 * q0)); \
            prod += __shfl_xor_sync(0xFFFFFFFFu, prod, 4); \
            prod += __shfl_xor_sync(0xFFFFFFFFu, prod, 2); \
            prod += __shfl_xor_sync(0xFFFFFFFFu, prod, 1); \
            float got = __shfl_sync(0xFFFFFFFFu, prod, (lane & 3) << 3); \
            if ((lane >> 2) == v4) acc += got; \
        } \
    } \
    out[(size_t)g * 32 + lane] = acc; \
}
DEFINE_L24_SUBWARP8(kernel_l24_sw8_p4_k2_h1, 2, 1)
DEFINE_L24_SUBWARP8(kernel_l24_sw8_p4_k3_h0, 3, 0)
DEFINE_L24_SUBWARP8(kernel_l24_sw8_p4_k3_h1, 3, 1)

// ----------------------------------------------------------------------------
// CANDIDATE 6: L24_Thread1_Reg_D6 (1-Thread-Per-Vector = 32 Vecs/Warp, 0 Shuffles!)
//   - Bank-conflict-free transposed SMEM: s_Y[12][128] (6 KiB) + s_col[24][128] (12 KiB,
//     warp-privately reused for s_pk[0..2][wid*32+lane]!) -> 21-24 KiB/CTA = 4 CTAs/SM!
//   - 16-bit half-unit column packing (lo16=p0, hi16=p1): exploits Leech uniform-parity
//     column evenness (cu even -> cu>>1 in 9b) & STEP-quantized penalty (ct>>K+2 in 6b)
//     + cb in 1b = 16b -> cuts build_cols calls in HALF (2 calls for h=0,1 vs 4)!
//   - GF(4) Latin-square H6 loop + branchless per-sector top-3 -> global pre-sorted top-6
//     (0.0% warp rescan at B=2.5, 2.0% at B=3.5, 13% at B=3.0!) + factored 4-reg exact DP
//   - Exact s_col rescan safety net -> 100% mathematically exact Voronoi CVP, 0 spill!
// ----------------------------------------------------------------------------
template <int K>
__device__ __forceinline__ uint32_t l24_t1_pack16_d(int b0_h, int diff_u) {
    constexpr int H = 1 << (K + 1);
    uint32_t cu_h = (diff_u < 0) ? (uint32_t)(b0_h + diff_u * H) : (uint32_t)b0_h;
    uint32_t ct_q = (diff_u < 0) ? (uint32_t)(-diff_u) : (uint32_t)diff_u;
    uint32_t cb   = (diff_u < 0) ? 1u : 0u;
    return cu_h | (ct_q << 9) | (cb << 15);
}

template <int K>
__device__ __forceinline__ void l24_t1_build_cols_both(
    int h, const uint32_t s_Y[6][128], uint32_t s_col[24][128], int tid)
{
    constexpr int F = 1 << K;
    constexpr int HALF = 1 << (K + 1);
    const int hF = h << K;
    #pragma unroll 1
    for (int c = 0; c < 6; ++c) {
        uint32_t w4 = s_Y[c][tid];
        auto coord_ae = [&](int yi, int& dA, int& eu) {
            int w = yi - hF;
            int z = (w + HALF) >> (K + 2);
            int rem = w - (z << (K + 2));
            int ar = rem < 0 ? -rem : rem;
            dA = ar * ar;
            eu = F - ar;
        };
        int dA0, eu0, dA1, eu1, dA2, eu2, dA3, eu3;
        coord_ae((int)(w4 & 0xFFu),         dA0, eu0);
        coord_ae((int)((w4 >> 8) & 0xFFu),  dA1, eu1);
        coord_ae((int)((w4 >> 16) & 0xFFu), dA2, eu2);
        coord_ae((int)(w4 >> 24),           dA3, eu3);
        int S0_h = (dA0 + dA1 + dA2 + dA3) >> 1;
        int e01 = eu0 + eu1, e23 = eu2 + eu3;
        int E_sum = e01 + e23;
        int base = c << 2;
        uint32_t p0_0 = l24_t1_pack16_d<K>(S0_h, E_sum);
        uint32_t p0_1 = l24_t1_pack16_d<K>(S0_h + e23 * HALF, e01 - e23);
        uint32_t p0_2 = l24_t1_pack16_d<K>(S0_h + (eu1 + eu3) * HALF, (eu0 + eu2) - (eu1 + eu3));
        uint32_t p0_3 = l24_t1_pack16_d<K>(S0_h + (eu1 + eu2) * HALF, (eu0 + eu3) - (eu1 + eu2));

        uint32_t p1_0 = l24_t1_pack16_d<K>(S0_h + (E_sum - eu0) * HALF, (eu0 << 1) - E_sum);
        uint32_t p1_1 = l24_t1_pack16_d<K>(S0_h + eu1 * HALF, E_sum - (eu1 << 1));
        uint32_t p1_2 = l24_t1_pack16_d<K>(S0_h + eu2 * HALF, E_sum - (eu2 << 1));
        uint32_t p1_3 = l24_t1_pack16_d<K>(S0_h + eu3 * HALF, E_sum - (eu3 << 1));

        s_col[base + 0][tid] = p0_0 | (p1_0 << 16);
        s_col[base + 1][tid] = p0_1 | (p1_1 << 16);
        s_col[base + 2][tid] = p0_2 | (p1_2 << 16);
        s_col[base + 3][tid] = p0_3 | (p1_3 << 16);
    }
}

// 4-Register Bit-Packed Exact 4-State Scalar DP (0 arrays, 0 backtrace, 0 PTX .local!)
// Packs (cost << 12) | tb_bits(0..5) | (zf_bits(0..5) << 6) into dp0, dp1, dp2, dp3!
template <int K>
__device__ __forceinline__ int eval_leech_cw_scalar(
    int h, int p, int wi, const uint32_t s_Y[6][128], int tid, int& out_tb_zf)
{
    constexpr int HALF = 1 << (K + 1);
    const int hF = h << K;
    const uint16_t wpk = C_H6_WORDS_PK[wi];
    constexpr uint32_t INF_DP = 0x10000000u;
    uint32_t dp0 = 0u, dp1 = INF_DP, dp2 = INF_DP, dp3 = INF_DP;

    #pragma unroll 1
    for (int c = 0; c < 6; ++c) {
        int s = (wpk >> (c << 1)) & 3;
        uint8_t m0 = C_MOG_MASK16[(p << 3) | (s << 1)];
        uint32_t w4 = s_Y[c][tid];
        uint32_t bd0 = 0u, bd1 = 0u;
        uint32_t md0 = (uint32_t)HALF, md1 = (uint32_t)HALF;
        uint32_t zp0 = 0u, zp_diff = 0u;

        auto acc_row = [&](int yi, int bit) {
            int w = yi - hF;
            int z = (w + HALF) >> (K + 2);
            int rem = w - (z << (K + 2));
            int ar = rem < 0 ? -rem : rem;
            int a0 = bit ? (HALF - ar) : ar;
            int a1 = HALF - a0;
            bd0 += (uint32_t)(a0 * a0);
            bd1 += (uint32_t)(a1 * a1);
            md0 = min(md0, (uint32_t)a1);
            md1 = min(md1, (uint32_t)a0);
            uint32_t sgn = (uint32_t)rem >> 31;
            zp0 ^= ((uint32_t)z & 1u) ^ (bit ? sgn : 0u);
            zp_diff ^= sgn;
        };
        acc_row((int)(w4 & 0xFFu),         (m0 >> 0) & 1);
        acc_row((int)((w4 >> 8) & 0xFFu),  (m0 >> 1) & 1);
        acc_row((int)((w4 >> 16) & 0xFFu), (m0 >> 2) & 1);
        acc_row((int)(w4 >> 24),           (m0 >> 3) & 1);

        uint32_t zp1 = zp0 ^ zp_diff;
        md0 <<= (K + 3);
        md1 <<= (K + 3);
        uint32_t c00 = zp0 ? (bd0 + md0) : bd0;
        uint32_t c01 = zp0 ? bd0 : (bd0 + md0);
        uint32_t c10 = zp1 ? (bd1 + md1) : bd1;
        uint32_t c11 = zp1 ? bd1 : (bd1 + md1);
        uint32_t b_tb = 1u << c;
        uint32_t b_zf = 1u << (6 + c);
        uint32_t e00 = (c00 << 12) | (zp0 ? b_zf : 0u);
        uint32_t e01 = (c01 << 12) | (zp0 ? 0u : b_zf);
        uint32_t e10 = (c10 << 12) | b_tb | (zp1 ? b_zf : 0u);
        uint32_t e11 = (c11 << 12) | b_tb | (zp1 ? 0u : b_zf);

        uint32_t ndp0 = min(min(dp0 + e00, dp1 + e01), min(dp2 + e10, dp3 + e11));
        uint32_t ndp1 = min(min(dp0 + e01, dp1 + e00), min(dp2 + e11, dp3 + e10));
        uint32_t ndp2 = min(min(dp0 + e10, dp1 + e11), min(dp2 + e00, dp3 + e01));
        uint32_t ndp3 = min(min(dp0 + e11, dp1 + e10), min(dp2 + e01, dp3 + e00));
        dp0 = ndp0; dp1 = ndp1; dp2 = ndp2; dp3 = ndp3;
    }

    int T = (p << 1) | h;
    uint32_t win = (T == 0) ? dp0 : ((T == 1) ? dp1 : ((T == 2) ? dp2 : dp3));
    out_tb_zf = (int)(win & 0xFFFu);
    return (int)(win >> 12);
}

template <int K>
__device__ __forceinline__ void q_leech24_thread1_solve(
    const uint32_t s_Y[6][128], uint32_t s_col[24][128], int tid, int& out_win_id, int& out_win_tz)
{
    constexpr uint32_t INF_K = 0x7FFFFFFFu;
    uint32_t g0 = INF_K, g1 = INF_K, g2 = INF_K, g3 = INF_K, g4 = INF_K, g5 = INF_K;
    uint32_t lim_h0p0 = 0u, lim_h0p1 = 0u, lim_h1p0 = 0u, lim_h1p1 = 0u;

    auto ins_g6 = [&](uint32_t v) {
        uint32_t t;
        t = min(g5, v); g5 = max(g4, t);
        t = min(g4, t); g4 = max(g3, t);
        t = min(g3, t); g3 = max(g2, t);
        t = min(g2, t); g2 = max(g1, t);
        t = min(g1, t); g1 = max(g0, t);
        g0 = min(g0, t);
    };

    #pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        l24_t1_build_cols_both<K>(h, s_Y, s_col, tid);

        #pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            int p_shift = p << 4;
            uint32_t sec_base = (uint32_t)(((h << 1) | p) << 6);

            // Unpack all 24 column metrics ONCE per (h,p) -> 4x fewer SMEM LDS & 0 runtime BFE/LDC!
            // Bit 31 of ut[i] holds cb (so 3-input IADD3 computes XOR parity in bit 31 for free!).
            // Bit 31 of pn[i] is set to 1 (so conditional k += pen adds penalty AND clears bit 31!).
            uint32_t ut[24], pn[24];
            #pragma unroll
            for (int i = 0; i < 24; ++i) {
                uint32_t raw = s_col[i][tid] >> p_shift;
                ut[i] = ((raw & 0x8000u) << 16) | ((raw & 0x1FFu) << 8);
                pn[i] = 0x80000000u | (((raw >> 9) & 0x3Fu) << (K + 9));
            }
            // Fold sector parity p into col 0's bit 31 once (4 ops instead of 32!)
            uint32_t p_bit31 = (uint32_t)p << 31;
            ut[0] ^= p_bit31; ut[1] ^= p_bit31; ut[2] ^= p_bit31; ut[3] ^= p_bit31;

            uint32_t b0 = INF_K, b1 = INF_K;
            uint32_t lim_lo = 0u, lim_hi = 0u;

            auto eval_w = [&](uint32_t au, uint32_t ap,
                              uint32_t bu, uint32_t bp,
                              uint32_t cu, uint32_t cp) {
                uint32_t k = au + bu + cu;
                uint32_t pen = min(ap, min(bp, cp));
                if ((int32_t)k < 0) k += pen;
                uint32_t t = min(b1, k);
                b1 = max(b0, t);
                b0 = min(b0, t);
            };

            auto run_blk = [&](int blk,
                               int p1_0, int p1_1, int p1_2, int p1_3,
                               int p0_0, int p0_1, int p0_2, int p0_3,
                               int c0_e, int c0_o, int c1_e, int c1_o,
                               int c2_e, int c2_o, int c3_e, int c3_o) {
                uint32_t bu0 = (ut[8  + 0] + ut[12 + p1_0]) | 0u, bp0 = min(pn[8  + 0], pn[12 + p1_0]);
                uint32_t bu1 = (ut[8  + 1] + ut[12 + p1_1]) | 1u, bp1 = min(pn[8  + 1], pn[12 + p1_1]);
                uint32_t bu2 = (ut[8  + 2] + ut[12 + p1_2]) | 2u, bp2 = min(pn[8  + 2], pn[12 + p1_2]);
                uint32_t bu3 = (ut[8  + 3] + ut[12 + p1_3]) | 3u, bp3 = min(pn[8  + 3], pn[12 + p1_3]);

                uint32_t cu0 = ut[16 + c0_e] + ut[20 + c0_o], cp0 = min(pn[16 + c0_e], pn[20 + c0_o]);
                uint32_t cu1 = ut[16 + c1_e] + ut[20 + c1_o], cp1 = min(pn[16 + c1_e], pn[20 + c1_o]);
                uint32_t cu2 = ut[16 + c2_e] + ut[20 + c2_o], cp2 = min(pn[16 + c2_e], pn[20 + c2_o]);
                uint32_t cu3 = ut[16 + c3_e] + ut[20 + c3_o], cp3 = min(pn[16 + c3_e], pn[20 + c3_o]);

                uint32_t w_base = sec_base | (uint32_t)(blk << 4);
                uint32_t au, ap;

                au = (ut[0] + ut[4 + p0_0]) | (w_base | 0u);  ap = min(pn[0], pn[4 + p0_0]);
                eval_w(au, ap, bu0, bp0, cu0, cp0);
                eval_w(au, ap, bu1, bp1, cu2, cp2);
                eval_w(au, ap, bu2, bp2, cu3, cp3);
                eval_w(au, ap, bu3, bp3, cu1, cp1);

                au = (ut[1] + ut[4 + p0_1]) | (w_base | 4u);  ap = min(pn[1], pn[4 + p0_1]);
                eval_w(au, ap, bu0, bp0, cu1, cp1);
                eval_w(au, ap, bu1, bp1, cu3, cp3);
                eval_w(au, ap, bu2, bp2, cu2, cp2);
                eval_w(au, ap, bu3, bp3, cu0, cp0);

                au = (ut[2] + ut[4 + p0_2]) | (w_base | 8u);  ap = min(pn[2], pn[4 + p0_2]);
                eval_w(au, ap, bu0, bp0, cu2, cp2);
                eval_w(au, ap, bu1, bp1, cu0, cp0);
                eval_w(au, ap, bu2, bp2, cu1, cp1);
                eval_w(au, ap, bu3, bp3, cu3, cp3);

                au = (ut[3] + ut[4 + p0_3]) | (w_base | 12u); ap = min(pn[3], pn[4 + p0_3]);
                eval_w(au, ap, bu0, bp0, cu3, cp3);
                eval_w(au, ap, bu1, bp1, cu1, cp1);
                eval_w(au, ap, bu2, bp2, cu0, cp0);
                eval_w(au, ap, bu3, bp3, cu2, cp2);
            };

            // Half-sector 0 (blk 0, 1 -> wi in 0..31): exact top-2 with 3 IMNMX/word!
            // C_H6_BLK_P0: blk0=(0,3,1,2), blk1=(1,2,0,3), blk2=(2,1,3,0), blk3=(3,0,2,1)
            // C_H6_BLK_P1: blk0=(0,2,3,1), blk1=(2,0,1,3), blk2=(3,1,0,2), blk3=(1,3,2,0)
            run_blk(0,  0,2,3,1,  0,3,1,2,  0,0, 1,3, 2,1, 3,2);
            run_blk(1,  2,0,1,3,  1,2,0,3,  1,2, 0,1, 3,3, 2,0);
            ins_g6(b0); ins_g6(b1);
            lim_lo = b1 >> 8;

            // Half-sector 1 (blk 2, 3 -> wi in 32..63): exact top-2 with 3 IMNMX/word!
            b0 = INF_K; b1 = INF_K;
            run_blk(2,  3,1,0,2,  2,1,3,0,  2,3, 3,0, 0,2, 1,1);
            run_blk(3,  1,3,2,0,  3,0,2,1,  3,1, 2,2, 1,0, 0,3);
            ins_g6(b0); ins_g6(b1);
            lim_hi = b1 >> 8;

            uint32_t lim_pk = lim_lo | (lim_hi << 16);
            if (h == 0) { if (p == 0) lim_h0p0 = lim_pk; else lim_h0p1 = lim_pk; }
            else        { if (p == 0) lim_h1p0 = lim_pk; else lim_h1p1 = lim_pk; }
        }
    }

    int best_valid = 0x7FFFFFFF;
    int win_id = 0, win_tz = 0;
    #pragma unroll 1
    for (int iter = 0; iter < 6; ++iter) {
        uint32_t cand = (iter == 0) ? g0 : ((iter == 1) ? g1 : ((iter == 2) ? g2 : ((iter == 3) ? g3 : ((iter == 4) ? g4 : g5))));
        bool active = ((int)((cand >> 8) << 1) < best_valid);
        if (!__any_sync(0xFFFFFFFFu, active)) break;
        if (active) {
            int cid = (int)(cand & 0xFFu);
            int tz = 0;
            int d_ex = eval_leech_cw_scalar<K>(cid >> 7, (cid >> 6) & 1, cid & 63, s_Y, tid, tz);
            if (d_ex < best_valid) { best_valid = d_ex; win_id = cid; win_tz = tz; }
        }
    }

    // Half-sector (32-word) exact rescan safety net!
    // s_col ALREADY holds h=1 (both p=0 and p=1) -> scan h=1 halves FIRST with zero rebuild!
    uint32_t g5_lim = g5 >> 8;
    auto rescan_half = [&](int h, int p, int wi_base, uint32_t slim_raw) {
        uint32_t slim = min(g5_lim, slim_raw);
        bool need = (best_valid > (int)(slim << 1));
        if (__any_sync(0xFFFFFFFFu, need)) {
            if (need) {
                int p_shift = p << 4;
                int sec_base = ((h << 1) | p) << 6;
                #pragma unroll 1
                for (int wi = wi_base; wi < wi_base + 32; ++wi) {
                    uint16_t wpk = C_H6_WORDS_PK[wi];
                    uint32_t k0 = s_col[0  + ((wpk >> 0)  & 3)][tid] >> p_shift;
                    uint32_t k1 = s_col[4  + ((wpk >> 2)  & 3)][tid] >> p_shift;
                    uint32_t k2 = s_col[8  + ((wpk >> 4)  & 3)][tid] >> p_shift;
                    uint32_t k3 = s_col[12 + ((wpk >> 6)  & 3)][tid] >> p_shift;
                    uint32_t k4 = s_col[16 + ((wpk >> 8)  & 3)][tid] >> p_shift;
                    uint32_t k5 = s_col[20 + ((wpk >> 10) & 3)][tid] >> p_shift;
                    uint32_t u_h = (k0 & 0x1FFu) + (k1 & 0x1FFu) + (k2 & 0x1FFu)
                                 + (k3 & 0x1FFu) + (k4 & 0x1FFu) + (k5 & 0x1FFu);
                    uint32_t tp = ((lop3_imm<0x96>(k0, k1, k2) ^ lop3_imm<0x96>(k3, k4, k5)) >> 15) & 1u;
                    if ((int)tp != p) {
                        uint32_t m01 = min((k0 >> 9) & 0x3Fu, (k1 >> 9) & 0x3Fu);
                        uint32_t m23 = min((k2 >> 9) & 0x3Fu, (k3 >> 9) & 0x3Fu);
                        uint32_t m45 = min((k4 >> 9) & 0x3Fu, (k5 >> 9) & 0x3Fu);
                        u_h += min(m01, min(m23, m45)) << (K + 1);
                    }
                    if ((int)(u_h << 1) < best_valid) {
                        int tz = 0;
                        int d_ex = eval_leech_cw_scalar<K>(h, p, wi, s_Y, tid, tz);
                        if (d_ex < best_valid) { best_valid = d_ex; win_id = sec_base + wi; win_tz = tz; }
                    }
                }
            }
        }
    };

    rescan_half(1, 0,  0, lim_h1p0 & 0xFFFFu);
    rescan_half(1, 0, 32, lim_h1p0 >> 16);
    rescan_half(1, 1,  0, lim_h1p1 & 0xFFFFu);
    rescan_half(1, 1, 32, lim_h1p1 >> 16);

    uint32_t h0_lim = min(g5_lim, min(min(lim_h0p0 & 0xFFFFu, lim_h0p0 >> 16),
                                      min(lim_h0p1 & 0xFFFFu, lim_h0p1 >> 16)));
    bool need_h0 = (best_valid > (int)(h0_lim << 1));
    if (__any_sync(0xFFFFFFFFu, need_h0)) {
        if (need_h0) l24_t1_build_cols_both<K>(0, s_Y, s_col, tid);
        rescan_half(0, 0,  0, lim_h0p0 & 0xFFFFu);
        rescan_half(0, 0, 32, lim_h0p0 >> 16);
        rescan_half(0, 1,  0, lim_h0p1 & 0xFFFFu);
        rescan_half(0, 1, 32, lim_h0p1 >> 16);
    }

    out_win_id = win_id;
    out_win_tz = win_tz;
}

template <int K, int HALF>
__device__ __forceinline__ void l24_unpack_group_to_packed_smem(
    int wid, int lane, int tid, const uint32_t* __restrict__ ptr, uint32_t s_col[24][128], uint32_t s_Y[6][128])
{
    constexpr int BW = HALF ? (24 * K + 12) : (24 * K);
    const int wbase = wid << 5;
    s_col[0][wbase | lane] = ptr[lane];
    if (lane + 32 < BW) s_col[1][wbase | lane] = ptr[lane + 32];
    if (lane + 64 < BW) s_col[2][wbase | lane] = ptr[lane + 64];
    __syncwarp();
    int r[24];
    const uint8_t* offs = (HALF && K == 2) ? C_L24_OFF_25 : ((!HALF) ? C_L24_OFF_30 : C_L24_OFF_35);
    const uint8_t* ws   = (HALF && K == 2) ? C_L24_W_25   : ((!HALF) ? C_L24_W_30   : C_L24_W_35);
    auto get_pk = [&](int o) -> uint32_t {
        return s_col[o >> 5][wbase | (o & 31)];
    };
    #pragma unroll
    for (int j = 0; j < 24; ++j) {
        int o = offs[j], w = ws[j];
        int v = (int)((get_pk(o) >> lane) & 1u) | ((int)((get_pk(o + 1) >> lane) & 1u) << 1);
        if (w >= 3) v |= ((int)((get_pk(o + 2) >> lane) & 1u) << 2);
        if (w >= 4) v |= ((int)((get_pk(o + 3) >> lane) & 1u) << 3);
        r[j] = v;
    }
    mul_G_L24_to_packed_smem<HALF>(r, s_Y, tid);
    __syncwarp();
}

#define DEFINE_L24_THREAD1_D6(NAME, K, HALF) \
extern "C" __global__ __launch_bounds__(128, 4) void NAME(const uint32_t* __restrict__ packed, const float* __restrict__ q, float* __restrict__ out, int ng, int D) { \
    extern __shared__ float sq_t1[]; \
    l24_load_sq<HALF>(sq_t1, q, D); \
    constexpr int BW = (HALF) ? (24*(K)+12) : (24*(K)); \
    constexpr int F = 1 << (K); \
    constexpr int HALF_S = 1 << ((K) + 1); \
    constexpr int STEP = 1 << ((K) + 2); \
    __shared__ uint32_t s_col[24][128]; \
    __shared__ uint32_t s_Y[6][128]; \
    __syncthreads(); \
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31; \
    int g = blockIdx.x * (blockDim.x >> 5) + wid; \
    if (g >= ng) return; \
    const int nb = D / 24; \
    const uint32_t* base = packed + (size_t)g * (size_t)nb * BW; \
    float acc = 0.0f; \
    _Pragma("unroll 1") for (int m = 0; m < nb; ++m) { \
        int tid_m = tid; \
        asm volatile("" : "+r"(tid_m)); \
        int wid_m = tid_m >> 5, lane_m = tid_m & 31; \
        l24_unpack_group_to_packed_smem<K, HALF>(wid_m, lane_m, tid_m, base + (size_t)m * BW, s_col, s_Y); \
        int win_id, win_tz; \
        q_leech24_thread1_solve<K>(s_Y, s_col, tid_m, win_id, win_tz); \
        int wh = win_id >> 7, wp = (win_id >> 6) & 1, wwi = win_id & 63; \
        uint16_t wpk = C_H6_WORDS_PK[wwi]; \
        int qo = m * 24; \
        _Pragma("unroll 1") for (int c = 0; c < 6; ++c) { \
            int s = (wpk >> (c << 1)) & 3; \
            int tb = (win_tz >> c) & 1; \
            int zf = (win_tz >> (6 + c)) & 1; \
            uint8_t mask = C_MOG_MASK16[(wp << 3) | (s << 1) | tb]; \
            uint32_t w4 = s_Y[c][tid_m]; \
            auto rec_row = [&](int yi, int bit, int& rem_o, int& ar_o) { \
                int w = yi - (wh + (bit << 1)) * F; \
                int z = (w + HALF_S) >> ((K) + 2); \
                int rem = w - (z << ((K) + 2)); \
                rem_o = rem; \
                ar_o = rem < 0 ? -rem : rem; \
            }; \
            int r0, r1, r2, r3, a0, a1, a2, a3; \
            rec_row((int)(w4 & 0xFFu),         (mask >> 0) & 1, r0, a0); \
            rec_row((int)((w4 >> 8) & 0xFFu),  (mask >> 1) & 1, r1, a1); \
            rec_row((int)((w4 >> 16) & 0xFFu), (mask >> 2) & 1, r2, a2); \
            rec_row((int)(w4 >> 24),           (mask >> 3) & 1, r3, a3); \
            if (zf) { \
                int br = 0, mar = a0; \
                if (a1 > mar) { mar = a1; br = 1; } \
                if (a2 > mar) { mar = a2; br = 2; } \
                if (a3 > mar) { mar = a3; br = 3; } \
                if (br == 0) r0 += (r0 >= 0) ? -STEP : STEP; \
                else if (br == 1) r1 += (r1 >= 0) ? -STEP : STEP; \
                else if (br == 2) r2 += (r2 >= 0) ? -STEP : STEP; \
                else r3 += (r3 >= 0) ? -STEP : STEP; \
            } \
            int bq = qo + (c << 2); \
            acc = fmaf((float)r0, sq_t1[bq + 0], acc); \
            acc = fmaf((float)r1, sq_t1[bq + 1], acc); \
            acc = fmaf((float)r2, sq_t1[bq + 2], acc); \
            acc = fmaf((float)r3, sq_t1[bq + 3], acc); \
        } \
    } \
    out[(size_t)g * 32 + lane] = acc; \
}
DEFINE_L24_THREAD1_D6(kernel_l24_t1_d6_k2_h1, 2, 1)
DEFINE_L24_THREAD1_D6(kernel_l24_t1_d6_k3_h0, 3, 0)
DEFINE_L24_THREAD1_D6(kernel_l24_t1_d6_k3_h1, 3, 1)

// ============================================================================
// 5. VERIFICATION KERNELS (E8, BW16, AND ALL 5 LEECH24 SHOOTOUT SOLVERS!)
// ============================================================================
extern "C" __global__ void kernel_verify_e8_bw16_v4(
    const uint32_t* __restrict__ packed, int16_t* __restrict__ out_u, int ng, int lat_id, int k, int half_rate)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x, g = tid >> 5, lane = tid & 31;
    if (g >= ng) return;
    if (lat_id == 1) {
        int BW = half_rate ? (8 * k + 4) : (8 * k);
        const uint32_t* ptr = packed + (size_t)g * BW;
        int r[8], v0[8], u[8];
        if (k == 2 && half_rate) {
            __E8_U4_25__
            mul_G_E8_dev(r, v0);
            int Yh[8], dh[8];
            #pragma unroll
            for (int p = 0; p < 4; ++p) { Yh[2*p] = (v0[2*p]+v0[2*p+1])>>1; Yh[2*p+1] = (v0[2*p+1]-v0[2*p])>>1; }
            q_e8_residual_v4<2>(Yh, dh);
            #pragma unroll
            for (int p = 0; p < 4; ++p) { u[2*p] = dh[2*p] - dh[2*p+1]; u[2*p+1] = dh[2*p] + dh[2*p+1]; }
        } else if (k == 3 && !half_rate) {
            __E8_U4_30__
            mul_G_E8_dev(r, v0);
            q_e8_residual_v4<3>(v0, u);
        } else {
            __E8_U4_35__
            mul_G_E8_dev(r, v0);
            int Yh[8], dh[8];
            #pragma unroll
            for (int p = 0; p < 4; ++p) { Yh[2*p] = (v0[2*p]+v0[2*p+1])>>1; Yh[2*p+1] = (v0[2*p+1]-v0[2*p])>>1; }
            q_e8_residual_v4<3>(Yh, dh);
            #pragma unroll
            for (int p = 0; p < 4; ++p) { u[2*p] = dh[2*p] - dh[2*p+1]; u[2*p+1] = dh[2*p] + dh[2*p+1]; }
        }
        for (int i = 0; i < 8; ++i) out_u[tid * 8 + i] = (int16_t)u[i];
    } else if (lat_id == 2) {
        int BW = half_rate ? (16 * k + 8) : (16 * k);
        const uint32_t* ptr = packed + (size_t)g * BW;
        int u[16];
        if (k == 2 && half_rate) {
            __BW16_RPK_25__
            q_bw16_qstream_v4<2, 1>(rpk0, rpk1, u);
        } else if (k == 3 && !half_rate) {
            __BW16_RPK_30__
            q_bw16_qstream_v4<3, 0>(rpk0, rpk1, u);
        } else {
            __BW16_RPK_35__
            q_bw16_qstream_v4<3, 1>(rpk0, rpk1, u);
        }
        for (int i = 0; i < 16; ++i) out_u[tid * 16 + i] = (int16_t)u[i];
    }
}

// Leech24 verification kernel parameterized by solver_id in (0=w32_p4, 1=w32_d6, 2=sw16_p4, 3=sw8_p4, 4=w32_bdd)
#define DEFINE_L24_VERIFY(NAME, K, HALF) \
extern "C" __global__ void NAME(const uint32_t* __restrict__ packed, int16_t* __restrict__ out_u, int ng, int solver_id) { \
    constexpr int BW = (HALF) ? (24*(K)+12) : (24*(K)); \
    __shared__ uint32_t s_pk[4][BW]; \
    __shared__ int16_t s_Y[4][32][24]; \
    __shared__ int16_t s_res[4][24]; \
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31; \
    int g = blockIdx.x * (blockDim.x >> 5) + wid; \
    if (g >= ng) return; \
    l24_unpack_group_to_smem<K, HALF>(lane, packed + (size_t)g * BW, s_pk[wid], s_Y[wid]); \
    if (solver_id == 0 || solver_id == 1 || solver_id == 4) { \
        _Pragma("unroll 1") for (int v = 0; v < 32; ++v) { \
            int yi = (lane < 24) ? (int)s_Y[wid][v][lane] : 0; \
            int win_id, tz, res; \
            if (solver_id == 0) res = q_leech24_warp32_p4_branchless<K>(lane, yi, win_id, tz); \
            else if (solver_id == 1) res = q_leech24_warp32_d6pruned<K>(lane, yi, win_id, tz); \
            else res = q_leech24_warp32_lop3_bdd_pruned<K>(lane, yi, win_id, tz); \
            if (lane < 24) s_res[wid][lane] = (int16_t)res; \
            __syncwarp(); \
            if (lane < 24) { \
                int out_val = res; \
                if constexpr (HALF) { \
                    int p = lane >> 1; \
                    int a = s_res[wid][2*p], b = s_res[wid][2*p+1]; \
                    out_val = (lane & 1) ? (a + b) : (a - b); \
                } \
                out_u[((size_t)g * 32 + v) * 24 + lane] = (int16_t)out_val; \
            } \
            __syncwarp(); \
        } \
    } else if (solver_id == 2) { \
        int sub_id = lane >> 4, sl = lane & 15; \
        _Pragma("unroll 1") for (int v2 = 0; v2 < 16; ++v2) { \
            int v = (v2 << 1) | sub_id; \
            int r_lo, r_hi, win_id, tz; \
            q_leech24_subwarp16_p4<K>(lane, (int)s_Y[wid][v][sl], (sl < 8) ? (int)s_Y[wid][v][16 + sl] : 0, r_lo, r_hi, win_id, tz); \
            for (int s = 0; s < 2; ++s) { \
                if (sub_id == s) { \
                    s_res[wid][sl] = (int16_t)r_lo; \
                    if (sl < 8) s_res[wid][16 + sl] = (int16_t)r_hi; \
                } \
                __syncwarp(); \
                if (lane < 24) { \
                    int out_val = s_res[wid][lane]; \
                    if constexpr (HALF) { \
                        int p = lane >> 1; \
                        int a = s_res[wid][2*p], b = s_res[wid][2*p+1]; \
                        out_val = (lane & 1) ? (a + b) : (a - b); \
                    } \
                    out_u[((size_t)g * 32 + (v2 << 1) + s) * 24 + lane] = (int16_t)out_val; \
                } \
                __syncwarp(); \
            } \
        } \
    } else { \
        int sub_id = lane >> 3, sl = lane & 7; \
        _Pragma("unroll 1") for (int v4 = 0; v4 < 8; ++v4) { \
            int v = (v4 << 2) | sub_id; \
            int r0, r1, r2, win_id, tz; \
            q_leech24_subwarp8_p4<K>(lane, (int)s_Y[wid][v][sl], (int)s_Y[wid][v][8+sl], (int)s_Y[wid][v][16+sl], r0, r1, r2, win_id, tz); \
            for (int s = 0; s < 4; ++s) { \
                if (sub_id == s) { \
                    s_res[wid][sl] = (int16_t)r0; s_res[wid][8+sl] = (int16_t)r1; s_res[wid][16+sl] = (int16_t)r2; \
                } \
                __syncwarp(); \
                if (lane < 24) { \
                    int out_val = s_res[wid][lane]; \
                    if constexpr (HALF) { \
                        int p = lane >> 1; \
                        int a = s_res[wid][2*p], b = s_res[wid][2*p+1]; \
                        out_val = (lane & 1) ? (a + b) : (a - b); \
                    } \
                    out_u[((size_t)g * 32 + (v4 << 2) + s) * 24 + lane] = (int16_t)out_val; \
                } \
                __syncwarp(); \
            } \
        } \
    } \
}
DEFINE_L24_VERIFY(kernel_verify_l24_k2_h1, 2, 1)
DEFINE_L24_VERIFY(kernel_verify_l24_k3_h0, 3, 0)
DEFINE_L24_VERIFY(kernel_verify_l24_k3_h1, 3, 1)

#define DEFINE_L24_VERIFY_T1(NAME, K, HALF) \
extern "C" __global__ void NAME(const uint32_t* __restrict__ packed, int16_t* __restrict__ out_u, int ng) { \
    constexpr int BW = (HALF) ? (24*(K)+12) : (24*(K)); \
    constexpr int F = 1 << (K); \
    constexpr int HALF_S = 1 << ((K) + 1); \
    constexpr int STEP = 1 << ((K) + 2); \
    __shared__ uint32_t s_col[24][128]; \
    __shared__ uint32_t s_Y[6][128]; \
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31; \
    int g = blockIdx.x * (blockDim.x >> 5) + wid; \
    if (g >= ng) return; \
    l24_unpack_group_to_packed_smem<K, HALF>(wid, lane, tid, packed + (size_t)g * BW, s_col, s_Y); \
    int win_id, win_tz; \
    q_leech24_thread1_solve<K>(s_Y, s_col, tid, win_id, win_tz); \
    int wh = win_id >> 7, wp = (win_id >> 6) & 1, wwi = win_id & 63; \
    uint16_t wpk = C_H6_WORDS_PK[wwi]; \
    int16_t* dst = out_u + ((size_t)g * 32 + lane) * 24; \
    _Pragma("unroll 1") for (int c = 0; c < 6; ++c) { \
        int s = (wpk >> (c << 1)) & 3; \
        int tb = (win_tz >> c) & 1; \
        int zf = (win_tz >> (6 + c)) & 1; \
        uint8_t mask = C_MOG_MASK16[(wp << 3) | (s << 1) | tb]; \
        uint32_t w4 = s_Y[c][tid]; \
        auto rec_row = [&](int yi, int bit, int& rem_o, int& ar_o) { \
            int w = yi - (wh + (bit << 1)) * F; \
            int z = (w + HALF_S) >> ((K) + 2); \
            int rem = w - (z << ((K) + 2)); \
            rem_o = rem; \
            ar_o = rem < 0 ? -rem : rem; \
        }; \
        int r0, r1, r2, r3, a0, a1, a2, a3; \
        rec_row((int)(w4 & 0xFFu),         (mask >> 0) & 1, r0, a0); \
        rec_row((int)((w4 >> 8) & 0xFFu),  (mask >> 1) & 1, r1, a1); \
        rec_row((int)((w4 >> 16) & 0xFFu), (mask >> 2) & 1, r2, a2); \
        rec_row((int)(w4 >> 24),           (mask >> 3) & 1, r3, a3); \
        if (zf) { \
            int br = 0, mar = a0; \
            if (a1 > mar) { mar = a1; br = 1; } \
            if (a2 > mar) { mar = a2; br = 2; } \
            if (a3 > mar) { mar = a3; br = 3; } \
            if (br == 0) r0 += (r0 >= 0) ? -STEP : STEP; \
            else if (br == 1) r1 += (r1 >= 0) ? -STEP : STEP; \
            else if (br == 2) r2 += (r2 >= 0) ? -STEP : STEP; \
            else r3 += (r3 >= 0) ? -STEP : STEP; \
        } \
        int base_c = c << 2; \
        if constexpr (!(HALF)) { \
            dst[base_c + 0] = (int16_t)r0; dst[base_c + 1] = (int16_t)r1; \
            dst[base_c + 2] = (int16_t)r2; dst[base_c + 3] = (int16_t)r3; \
        } else { \
            dst[base_c + 0] = (int16_t)(r0 - r1); dst[base_c + 1] = (int16_t)(r0 + r1); \
            dst[base_c + 2] = (int16_t)(r2 - r3); dst[base_c + 3] = (int16_t)(r2 + r3); \
        } \
    } \
}
DEFINE_L24_VERIFY_T1(kernel_verify_l24_t1_k2_h1, 2, 1)
DEFINE_L24_VERIFY_T1(kernel_verify_l24_t1_k3_h0, 3, 0)
DEFINE_L24_VERIFY_T1(kernel_verify_l24_t1_k3_h1, 3, 1)
"""


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    data = json.loads((repo_root / "benchmarks" / "nested_voronoi" / "lattice_constants.json").read_text(encoding="utf-8"))
    e8, bw, l24 = data["E8"], data["BW16"], data["Leech24"]

    # Group H6 into 4 disjoint 4x4 Latin-square pair blocks (identical to V3)
    h6 = l24["H6_words"]
    adj = defaultdict(set)
    for w in h6:
        t = tuple(w)
        adj[("L", t[:2])].add(("R", t[4:]))
        adj[("R", t[4:])].add(("L", t[:2]))
    visited, h6_grouped = set(), []
    for node in sorted(adj):
        if node not in visited:
            comp, st = set(), [node]
            while st:
                u = st.pop()
                if u not in comp:
                    comp.add(u)
                    visited.add(u)
                    st.extend(adj[u] - comp)
            L_nodes = sorted(x[1] for x in comp if x[0] == "L")
            for w in h6:
                if tuple(w[:2]) in L_nodes:
                    h6_grouped.append(w)
    h6_pairs = [[w[0] * 4 + w[1], w[2] * 4 + w[3], w[4] * 4 + w[5]] for w in h6_grouped]
    h6_pairs_pk = [p[0] | (p[1] << 4) | (p[2] << 8) for p in h6_pairs]
    h6_words_pk = [sum(w[c] << (2 * c) for c in range(6)) for w in h6_grouped]

    # Verify & extract GF(4) Latin-square H6 block tables (ic = ia ^ blk ^ [0,2,3,1][ib])
    h6_blk_p0: list[int] = []
    h6_blk_p1: list[int] = []
    perm_gf4 = (0, 2, 3, 1)
    for blk in range(4):
        sub = h6_pairs[blk * 16 : (blk + 1) * 16]
        p0s = sorted({x[0] for x in sub})
        p1s = sorted({x[1] for x in sub})
        p2s = sorted({x[2] for x in sub})
        assert p0s == p2s and len(p0s) == 4 and len(p1s) == 4
        for ia in range(4):
            for ib in range(4):
                p0, p1, p2 = h6_pairs[blk * 16 + ia * 4 + ib]
                assert p0 == p0s[ia] and p1 == p1s[ib] and p2 == p2s[ia ^ blk ^ perm_gf4[ib]]
        h6_blk_p0.extend(p0s)
        h6_blk_p1.extend(p1s)

    cl = l24["col_lookup"]
    col_masks: list[list[int]] = []
    for p in (0, 1):
        row: list[int] = []
        for s in range(4):
            for tb in (0, 1):
                bits = cl[p][s][tb]
                row.append(bits[0] | (bits[1] << 1) | (bits[2] << 2) | (bits[3] << 3))
        col_masks.append(row)
    col_masks_flat = col_masks[0] + col_masks[1]
    for p in (0, 1):
        for s in range(4):
            assert col_masks[p][2 * s + 1] == (col_masks[p][2 * s] ^ 15)

    perm, inv_perm, p_rows, pt_rows, h_rows = build_golay_kasami_tables(l24)

    e8_hd = [e8["H_S"][i][i] for i in range(8)]
    bw_hd = [bw["H_S"][i][i] for i in range(16)]
    l24_hd = [l24["H_S"][i][i] for i in range(24)]

    def l24_off_w(k: int, half: int) -> tuple[list[int], list[int]]:
        ws = [(k + (1 if dval == 2 else 0)) if half else k for dval in l24_hd]
        offs: list[int] = []
        acc = 0
        for w in ws:
            offs.append(acc)
            acc += w
        return offs, ws

    l24_o25, l24_w25 = l24_off_w(2, 1)
    l24_o30, l24_w30 = l24_off_w(3, 0)
    l24_o35, l24_w35 = l24_off_w(3, 1)

    const_tables = "".join([
        fmt_c_arr("uint16_t", "C_H6_PAIRS_PK", h6_pairs_pk, hex_fmt=True),
        fmt_c_arr("uint16_t", "C_H6_WORDS_PK", h6_words_pk, hex_fmt=True),
        fmt_c_arr("uint8_t", "C_H6_BLK_P0", h6_blk_p0),
        fmt_c_arr("uint8_t", "C_H6_BLK_P1", h6_blk_p1),
        fmt_c_arr("uint8_t", "C_MOG_MASK16", col_masks_flat),
        fmt_c_arr("uint8_t", "C_G24_PERM", perm),
        fmt_c_arr("uint8_t", "C_G24_INV_PERM", inv_perm),
        fmt_c_arr("uint16_t", "C_G24_PROW", p_rows, hex_fmt=True),
        fmt_c_arr("uint16_t", "C_G24_PTROW", pt_rows, hex_fmt=True),
        fmt_c_arr("uint32_t", "C_G24_HROW", h_rows, hex_fmt=True),
        fmt_c_arr("uint8_t", "C_L24_OFF_25", l24_o25),
        fmt_c_arr("uint8_t", "C_L24_W_25", l24_w25),
        fmt_c_arr("uint8_t", "C_L24_OFF_30", l24_o30),
        fmt_c_arr("uint8_t", "C_L24_W_30", l24_w30),
        fmt_c_arr("uint8_t", "C_L24_OFF_35", l24_o35),
        fmt_c_arr("uint8_t", "C_L24_W_35", l24_w35),
    ])

    mul_g_funcs = (
        emit_mul_G_dev("mul_G_E8_dev", e8["G"])
        + "\n"
        + emit_mul_G_L24_to_smem(l24["G"])
        + "\n"
        + emit_mul_G_L24_to_packed_smem(l24["G"])
    )

    replacements = {
        "__CONST_TABLES__": const_tables.rstrip(),
        "__MUL_G_FUNCS__": mul_g_funcs.rstrip(),
        "__E8_U4_25__": emit_unpack_u4(e8_hd, 2, 1),
        "__E8_U4_30__": emit_unpack_u4(e8_hd, 3, 0),
        "__E8_U4_35__": emit_unpack_u4(e8_hd, 3, 1),
        "__E8_SM_25__": emit_unpack_smem(e8_hd, 2, 1),
        "__E8_SM_30__": emit_unpack_smem(e8_hd, 3, 0),
        "__E8_SM_35__": emit_unpack_smem(e8_hd, 3, 1),
        "__BW16_RPK_25__": emit_unpack_bw16_rpk_u4(bw_hd, 2, 1),
        "__BW16_RPK_30__": emit_unpack_bw16_rpk_u4(bw_hd, 3, 0),
        "__BW16_RPK_35__": emit_unpack_bw16_rpk_u4(bw_hd, 3, 1),
        "__BW16_HD__": ", ".join(str(x) for x in bw_hd),
    }

    cu = CUDA_TEMPLATE
    for k_tag, v_val in replacements.items():
        assert k_tag in cu, f"Missing template tag {k_tag}"
        cu = cu.replace(k_tag, v_val)

    out_path = repo_root / "nested_voronoi" / "cuda" / "lattice_sm89_kernels_v4.cu"
    out_path.write_text(cu, encoding="utf-8", newline="\n")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
