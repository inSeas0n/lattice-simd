"""Generate V5 Zero-Spill sm_89 NVRTC CUDA Kernels (nested_voronoi/cuda/lattice_sm89_kernels_v5.cu):
  - Dedicated mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 unit-test kernel
  - Honest Baselines:
      * M=1: FP16-Half2-Vec (u32x4 8-vec/thread), Z^D-3b, Z^D-4b
      * M=4,8: FP16-Half2-Batched (u32x4/u32x2 register-tiled) + FP16-MMA-TC
      * M=16,32,64: FP16-MMA-TC (u32x4 row-major W + mma.sync.aligned.m16n8k16)
  - M=1 Decode-Roofline V5 Shootout & Winners (100% V3/V4 32-lane wire format, 0 spills):
      * E8 V5 (U4 + SMEM4): Fused H_E8/G_E8 CSE, mul-free half-shift duality, IMNMX argmax/argmin, single-flip FMA
      * BW16 V5 (LinU4 + LinSMEM2): Linear-cost duality (0 muls!), uint8-packed L[4]/qA[4] (max 192<=255),
        streaming GS_BW16/G_BW16 (no rpk!), popc parity, IMNMX tie-breaker -> <=48 regs, <1.50 ms target!
      * Leech24 V5 (T1_Slim + T1_Reg): Fused pair-CSE H_L24 mod-64 into s_Y[6][128], g0..g7 top-8 cache
        (crushes B=3.0 warp rescan!), zero dynamic sq[D] SMEM (6 CTAs/SM at <=80 regs!)
  - Batched Multi-Query Engines (0 spills, arbitrary D in {768, 1536, 3072}):
      * M in {4, 8}: Register-Tiled FP32 FMA for E8, BW16, Leech24 (max_l1_rel_err <= 2e-7)
      * M in {16, 32, 64}: FP16 Tensor Core mma.sync.aligned.m16n8k16 for E8, BW16, Leech24
        with 0-bank-conflict XOR-swizzled s_A & s_Q, lossless int->fp16 (|u_i|<=32),
        and zero-extra-SMEM s_col aliasing for Leech24!
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def fmt_c_arr(ctype: str, name: str, arr: list[int], hex_fmt: bool = False) -> str:
    vals = ", ".join(f"0x{x:X}u" if hex_fmt else str(x) for x in arr)
    return f"__constant__ {ctype} {name}[{len(arr)}] = {{{vals}}};\n"


def _fmt_term(row: int, val: int, first: bool) -> str:
    av = abs(val)
    if av == 1:
        core = f"r[{row}]"
    elif av == 2:
        core = f"(r[{row}] << 1)"
    elif av == 3:
        core = f"(r[{row}] * 3)"
    elif av == 4:
        core = f"(r[{row}] << 2)"
    elif av == 8:
        core = f"(r[{row}] << 3)"
    else:
        core = f"(r[{row}] * {av})"
    if first:
        return f"-{core}" if val < 0 else core
    return f" - {core}" if val < 0 else f" + {core}"


def _fmt_lincomb(items: list[tuple[int, int]]) -> str:
    if not items:
        return "0"
    parts: list[str] = []
    for idx, (row, val) in enumerate(items):
        parts.append(_fmt_term(row, val, idx == 0))
    return "".join(parts)


def emit_mul_L24_to_packed_smem_v5(G_list: list[list[int]]) -> str:
    """Emit Leech24 V5 mod-64 packed SMEM transform:
    - HALF=0: G_L24 * r mod 64
    - HALF=1: Fused H_L24 = (G_L24 @ S) // 2 with automatic pair-column CSE mod 64!
    """
    G = np.array(G_list, dtype=np.int64)
    assert G.shape == (24, 24)
    S = np.zeros((24, 24), dtype=np.int64)
    for p in range(12):
        S[2 * p, 2 * p] = 1
        S[2 * p + 1, 2 * p] = 1
        S[2 * p, 2 * p + 1] = -1
        S[2 * p + 1, 2 * p + 1] = 1
    GS = G @ S
    assert np.all(GS % 2 == 0), "Leech24 G@S must be strictly even"
    H = GS // 2

    lines = [
        "template <int HALF>",
        "__device__ __forceinline__ void mul_L24_v5_to_packed_smem(const int r[24], uint32_t s_Y[6][128], int tid) {",
        "    if constexpr (!HALF) {",
    ]
    for c in range(6):
        lines.append("        {")
        for j in range(4):
            col = 4 * c + j
            items = [(row, int(G[row, col])) for row in range(24) if G[row, col] != 0]
            lines.append(f"            uint32_t y{j} = (uint32_t)({_fmt_lincomb(items)}) & 63u;")
        lines.append(f"            s_Y[{c}][tid] = y0 | (y1 << 8) | (y2 << 16) | (y3 << 24);")
        lines.append("        }")
    lines.append("    } else {")
    # Pair-column CSE on fused H_L24 = (G @ S) // 2!
    for c in range(6):
        lines.append("        {")
        for p_loc in range(2):
            col_e = 4 * c + 2 * p_loc
            col_o = col_e + 1
            common: list[tuple[int, int]] = []
            only_e: list[tuple[int, int]] = []
            only_o: list[tuple[int, int]] = []
            for row in range(24):
                ve = int(H[row, col_e])
                vo = int(H[row, col_o])
                if ve != 0 and ve == vo:
                    common.append((row, ve))
                else:
                    if ve != 0:
                        only_e.append((row, ve))
                    if vo != 0:
                        only_o.append((row, vo))
            j0, j1 = 2 * p_loc, 2 * p_loc + 1
            if len(common) >= 2:
                lines.append(f"            int cm{p_loc} = {_fmt_lincomb(common)};")
                e_str = f"cm{p_loc}" + (
                    "".join(_fmt_term(rw, vl, False) for rw, vl in only_e) if only_e else ""
                )
                o_str = f"cm{p_loc}" + (
                    "".join(_fmt_term(rw, vl, False) for rw, vl in only_o) if only_o else ""
                )
            else:
                all_e = [(row, int(H[row, col_e])) for row in range(24) if H[row, col_e] != 0]
                all_o = [(row, int(H[row, col_o])) for row in range(24) if H[row, col_o] != 0]
                e_str = _fmt_lincomb(all_e)
                o_str = _fmt_lincomb(all_o)
            lines.append(f"            uint32_t y{j0} = (uint32_t)({e_str}) & 63u;")
            lines.append(f"            uint32_t y{j1} = (uint32_t)({o_str}) & 63u;")
        lines.append(f"            s_Y[{c}][tid] = y0 | (y1 << 8) | (y2 << 16) | (y3 << 24);")
        lines.append("        }")
    lines.append("    }")
    lines.append("}\n")
    return "\n".join(lines)


def emit_unpack_u4(hd: list[int], k: int, half: int, arr_name: str = "r", ptr_name: str = "ptr4") -> str:
    """Emit streaming u32x4 (128-bit) vectorized loads + lane extraction."""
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
                lines.append(f"u32x4 _u{q} = {ptr_name}[{q}];")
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


def emit_bw16_stream_ht_quarters(hd: list[int], k: int, half: int, ptr_name: str = "ptr4") -> str:
    """Emit zero-rpk lazy u32x4 quarter-streaming unpack + fused GS_BW16/G_BW16 + Hadamard-Tropical exact solver!
    Works identically on global `ptr4` (LDG.128) or warp-staged SMEM `sp4` (LDS.128)."""
    widths = [(k + (1 if dval == 2 else 0)) if half else k for dval in hd]
    assert len(widths) == 16 and sum(widths) % 4 == 0
    offs: list[int] = []
    acc = 0
    for w in widths:
        offs.append(acc)
        acc += w

    comps = ("x", "y", "z", "w")
    loaded: set[int] = set()

    def load_r(j: int) -> str:
        w = widths[j]
        o = offs[j]
        stmts: list[str] = []
        for b in range(w):
            q = (o + b) >> 2
            if q not in loaded:
                stmts.append(f"u32x4 _u{q} = {ptr_name}[{q}];")
                loaded.add(q)
        parts = [f"(int)((_u{o >> 2}.{comps[o & 3]} >> lane) & 1u)"]
        for b in range(1, w):
            idx = o + b
            parts.append(f"((int)((_u{idx >> 2}.{comps[idx & 3]} >> lane) & 1u) << {b})")
        stmts.append(f"int r{j} = {' | '.join(parts)};")
        return " ".join(stmts)

    # Quarter 0: r0, r1, r2, r3
    q0_code = [load_r(0), load_r(1), load_r(2), load_r(3)]
    if half:
        q0_code.append(
            "int t01 = r0 + r1, d10 = r1 - r0; int s2 = r3; "
            "int y0 = t01, y1 = d10, y3 = t01 + (r3 << 1), y2 = y3 + (r2 << 1);"
        )
    else:
        q0_code.append(
            "int s2 = r3; int y0 = r0; int y1 = r1; int y2 = r2; int y3 = r0 + r1 + r2 + (r3 << 1); "
            "uint32_t r012 = (uint32_t)r0 | ((uint32_t)r1 << 8) | ((uint32_t)r2 << 16); asm volatile(\"\" : \"+r\"(r012), \"+r\"(s2));"
        )
    q0_code.append("bw16_q_ht_v5<SHIFT>(y0, y1, y2, y3, d0_pk[0], pn_all, 0, qA);")

    # Quarter 1: r4, r5, r6, r7 -> merge with qA into L_sum[4], L_mm[4]
    q1_code = [load_r(4), load_r(5), load_r(6), load_r(7)]
    if half:
        q1_code.append(
            "int s48 = r4; s2 += r5 + r6 + r7; asm volatile(\"\" : \"+r\"(s2), \"+r\"(s48)); "
            "int y5 = t01 + (r5 << 1), y4 = y5 + (r4 << 1), "
            "y6 = t01 + ((r2 + r4 + r6 + r7) << 1), y7 = d10 + ((r7 - r6) << 1);"
        )
    else:
        q1_code.append(
            "int s48 = r4; s2 += r5 + r6 + r7; asm volatile(\"\" : \"+r\"(s2), \"+r\"(s48), \"+r\"(r012)); "
            "int _a0 = (int)(r012 & 0xFFu); int _a1 = (int)((r012 >> 8) & 0xFFu); int _a2 = (int)(r012 >> 16); "
            "int y4 = r4; int y5 = _a0 + _a1 + r4 + (r5 << 1); "
            "int y6 = _a0 + _a2 + r4 + (r6 << 1); int y7 = _a1 + _a2 + r4 + (r7 << 1);"
        )
    q1_code.append("bw16_q1_merge_L_ht_v5<SHIFT>(y4, y5, y6, y7, d0_pk[1], pn_all, 4, qA, L_sum, L_mm);")

    # Quarter 2: r8, r9, r10, r11 -> overwrite qA[4]
    q2_code = [load_r(8), load_r(9), load_r(10), load_r(11)]
    if half:
        q2_code.append(
            "s48 += r8; s2 += r9 + r10 + r11; asm volatile(\"\" : \"+r\"(s2), \"+r\"(s48)); "
            "int y9 = t01 + (r9 << 1), y8 = y9 + (r8 << 1), "
            "y10 = t01 + ((r2 + r8 + r10 + r11) << 1), y11 = d10 + ((r11 - r10) << 1);"
        )
    else:
        q2_code.append(
            "s48 += r8; s2 += r9 + r10 + r11; asm volatile(\"\" : \"+r\"(s2), \"+r\"(s48), \"+r\"(r012)); "
            "int _b0 = (int)(r012 & 0xFFu); int _b1 = (int)((r012 >> 8) & 0xFFu); int _b2 = (int)(r012 >> 16); "
            "int y8 = r8; int y9 = _b0 + _b1 + r8 + (r9 << 1); "
            "int y10 = _b0 + _b2 + r8 + (r10 << 1); int y11 = _b1 + _b2 + r8 + (r11 << 1);"
        )
    q2_code.append("bw16_q_ht_v5<SHIFT>(y8, y9, y10, y11, d0_pk[2], pn_all, 8, qA);")

    # Quarter 3: r12, r13, r14, r15 -> Hadamard-Tropical finish over all 32 RM(1,4) codewords!
    q3_code = [load_r(12), load_r(13), load_r(14), load_r(15)]
    if half:
        q3_code.append(
            "s2 += r12 + r13; "
            "int y12 = t01 + ((s48 + r12 + r13) << 1), y13 = d10 + ((r13 - r12) << 1), "
            "y15 = t01 + (s2 << 1) + (r15 << 2), y14 = y15 + ((r2 + s48) << 1) + (r14 << 2);"
        )
    else:
        q3_code.append(
            "s2 += r12 + r13 + r14; "
            "int _c0 = (int)(r012 & 0xFFu); int _c1 = (int)((r012 >> 8) & 0xFFu); int _c2 = (int)(r012 >> 16); "
            "int y12 = _c0 + s48 + (r12 << 1); int y13 = _c1 + s48 + (r13 << 1); "
            "int y14 = _c2 + s48 + (r14 << 1); int y15 = _c0 + _c1 + _c2 + s48 + (s2 << 1) + (r15 << 2);"
        )
    q3_code.append(
        "uint32_t best_cid = bw16_q3_finish_ht_v5<SHIFT>(y12, y13, y14, y15, d0_pk[3], pn_all, 12, qA, L_sum, L_mm);"
    )

    return "\n        ".join(q0_code + q1_code + q2_code + q3_code)


def emit_l24_unpack_compile_time(l24_hd: list[int], k: int, half: int) -> str:
    """Emit compile-time constant SMEM unpack for Leech24 (0 constant-memory loads, 0 dynamic branches)."""
    widths = [(k + (1 if dval == 2 else 0)) if half else k for dval in l24_hd]
    lines: list[str] = []
    off = 0
    for j, w in enumerate(widths):
        parts = [f"(int)((s_col[{off >> 5}][wbase | {off & 31}] >> lane) & 1u)"]
        for b in range(1, w):
            idx = off + b
            parts.append(f"((int)((s_col[{idx >> 5}][wbase | {idx & 31}] >> lane) & 1u) << {b})")
        lines.append(f"r[{j}] = {' | '.join(parts)};")
        off += w
    return "\n        ".join(lines)


CUDA_V5_TEMPLATE = r"""// V5 Zero-Spill sm_89 NVRTC Exact-Integer Lattice + FP16 Tensor Core MMA Kernels
// Auto-generated by nested_voronoi/python/generate_cuda_kernels_v5.py
// 100% V3/V4 32-lane bitplane wire-format compatible | 0 bytes local spill across ALL kernels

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

struct __align__(8) u32x2 {
    uint32_t x, y;
};

struct __align__(16) f32x4 {
    float x, y, z, w;
};

struct __align__(8) f32x2 {
    float x, y;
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

// Pack two float32 values (lo -> bits 15:0, hi -> bits 31:16) into IEEE-754 half2.
// PTX cvt.rn.f16x2.f32 d, a, b puts `a` into upper 16b and `b` into lower 16b.
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

// sm_89 Tensor Core MMA: D(16x8 f32) = A(16x16 row f16) * B(16x8 col f16) + C(16x8 f32)
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// 0-bank-conflict XOR swizzles for s_A[32][8] (half2) and s_Q[M][8] (half2):
// Write (vec=0..31, kp fixed): 32 unique banks. Read (vec=g+8*hi, kp=t+4*side): 32 unique banks!
__device__ __forceinline__ int swiz_a(int vec, int kp) {
    return kp ^ ((vec & 4) | (vec >> 3));
}

// Write (m*8+kp linear): 32 unique banks. Read (m=n_base+g, kp=t+4*side): 32 unique banks!
__device__ __forceinline__ int swiz_q(int m, int kp) {
    return kp ^ (m & 4);
}

// Constant tables
__CONST_TABLES__

__MUL_L24_V5_FUNC__

template <int W>
__device__ __forceinline__ int unpack_w(const uint32_t* __restrict__ src, int lane) {
    int v = (int)((src[0] >> lane) & 1u) | ((int)((src[1] >> lane) & 1u) << 1);
    if constexpr (W >= 3) v |= ((int)((src[2] >> lane) & 1u) << 2);
    if constexpr (W >= 4) v |= ((int)((src[3] >> lane) & 1u) << 3);
    return v;
}

// ============================================================================
// 0. INFRASTRUCTURE: L2 FLUSH & MMA.SYNC.M16N8K16 UNIT-TEST KERNEL
// ============================================================================
extern "C" __global__ void kernel_flush_l2(uint32_t* __restrict__ buf, int n_words, uint32_t* __restrict__ sink) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (int i = tid; i < n_words; i += stride) { uint32_t v = buf[i] + 1u; buf[i] = v; acc ^= v; }
    if (tid == 0) *sink = acc;
}

// Exact unit test verifying pack_f16x2, swiz_a, swiz_q, and mma.sync.aligned.m16n8k16!
// A_in: [32, 16] f32 row-major (2 m=16 tiles), B_in: [8, 16] f32 row-major (= 16x8 col-major),
// C_out: [32, 8] f32 row-major. Launch with 1 warp (blockDim.x = 32, gridDim.x = 1).
extern "C" __global__ void kernel_test_mma_m16n8k16(
    const float* __restrict__ A_in, const float* __restrict__ B_in, float* __restrict__ C_out)
{
    __shared__ uint32_t s_A[32][8];
    __shared__ uint32_t s_Q[8][8];
    int lane = threadIdx.x & 31;
    // Each lane packs its own row `lane` of A_in (16 floats -> 8 half2s) into swizzled s_A
    #pragma unroll
    for (int kp = 0; kp < 8; ++kp) {
        s_A[lane][swiz_a(lane, kp)] = pack_f16x2(A_in[lane * 16 + 2 * kp], A_in[lane * 16 + 2 * kp + 1]);
    }
    // Load B_in [8, 16] -> s_Q[8][8]
    for (int idx = lane; idx < 64; idx += 32) {
        int m = idx >> 3, kp = idx & 7;
        s_Q[m][swiz_q(m, kp)] = pack_f16x2(B_in[m * 16 + 2 * kp], B_in[m * 16 + 2 * kp + 1]);
    }
    __syncwarp();
    int g = lane >> 2, t = lane & 3;
    uint32_t b0 = s_Q[g][swiz_q(g, t)];
    uint32_t b1 = s_Q[g][swiz_q(g, t + 4)];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r0 = mt * 16 + g;
        int r1 = r0 + 8;
        uint32_t a0 = s_A[r0][swiz_a(r0, t)];
        uint32_t a1 = s_A[r1][swiz_a(r1, t)];
        uint32_t a2 = s_A[r0][swiz_a(r0, t + 4)];
        uint32_t a3 = s_A[r1][swiz_a(r1, t + 4)];
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        mma_m16n8k16_f32_f16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
        C_out[r0 * 8 + 2 * t]     = c0;
        C_out[r0 * 8 + 2 * t + 1] = c1;
        C_out[r1 * 8 + 2 * t]     = c2;
        C_out[r1 * 8 + 2 * t + 1] = c3;
    }
}

// ============================================================================
// 1. HONEST BASELINES (M=1 FP16-Half2-Vec, Z^D-3b/4b, M=4,8 FP16-Half2-Batched,
//    AND M in {4, 8, 16, 32, 64} FP16-MMA-TC!)
// ============================================================================
extern "C" __global__ void kernel_fp16_half2_vec(
    const uint16_t* __restrict__ db, const float* __restrict__ q, float* __restrict__ out, int N, int D)
{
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
__device__ __forceinline__ void zd_scan_impl(
    const uint32_t* __restrict__ packed, const float* __restrict__ q, float* __restrict__ out, int ng, int D)
{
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

// Batched FP16-Half2-Batched baseline for M=4 (8 vecs/thread via u32x4) and M=8 (4 vecs/thread via u32x2)
// db: [D, N] col-major uint16_t (optimal coalescing), Q: [M, D] float32, out: [N, M] float32.
extern "C" __global__ void kernel_fp16_half2_m4(
    const uint16_t* __restrict__ db, const float* __restrict__ Q, float* __restrict__ out, int N, int D)
{
    __shared__ float sQ[4][32];
    int vec8 = blockIdx.x * blockDim.x + threadIdx.x;
    int n8 = N >> 3;
    const u32x4* db4 = (const u32x4*)db;
    float a[8][4];
    #pragma unroll
    for (int v = 0; v < 8; ++v) { a[v][0] = 0.f; a[v][1] = 0.f; a[v][2] = 0.f; a[v][3] = 0.f; }
    for (int d0 = 0; d0 < D; d0 += 32) {
        if (threadIdx.x < 128) {
            int m = threadIdx.x >> 5, j = threadIdx.x & 31;
            sQ[m][j] = Q[(size_t)m * D + d0 + j];
        }
        __syncthreads();
        if (vec8 < n8) {
            #pragma unroll 4
            for (int j = 0; j < 32; ++j) {
                u32x4 v = db4[(size_t)(d0 + j) * (size_t)n8 + (size_t)vec8];
                float w0 = f16_to_f32((uint16_t)(v.x & 0xFFFFu)), w1 = f16_to_f32((uint16_t)(v.x >> 16));
                float w2 = f16_to_f32((uint16_t)(v.y & 0xFFFFu)), w3 = f16_to_f32((uint16_t)(v.y >> 16));
                float w4 = f16_to_f32((uint16_t)(v.z & 0xFFFFu)), w5 = f16_to_f32((uint16_t)(v.z >> 16));
                float w6 = f16_to_f32((uint16_t)(v.w & 0xFFFFu)), w7 = f16_to_f32((uint16_t)(v.w >> 16));
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    float qm = sQ[m][j];
                    a[0][m] = fmaf(w0, qm, a[0][m]); a[1][m] = fmaf(w1, qm, a[1][m]);
                    a[2][m] = fmaf(w2, qm, a[2][m]); a[3][m] = fmaf(w3, qm, a[3][m]);
                    a[4][m] = fmaf(w4, qm, a[4][m]); a[5][m] = fmaf(w5, qm, a[5][m]);
                    a[6][m] = fmaf(w6, qm, a[6][m]); a[7][m] = fmaf(w7, qm, a[7][m]);
                }
            }
        }
        __syncthreads();
    }
    if (vec8 < n8) {
        int base = vec8 << 3;
        f32x4* out4 = (f32x4*)out;
        #pragma unroll
        for (int v = 0; v < 8; ++v) out4[base + v] = {a[v][0], a[v][1], a[v][2], a[v][3]};
    }
}

extern "C" __global__ void kernel_fp16_half2_m8(
    const uint16_t* __restrict__ db, const float* __restrict__ Q, float* __restrict__ out, int N, int D)
{
    __shared__ float sQ[8][32];
    int vec4 = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = N >> 2;
    const u32x2* db2 = (const u32x2*)db;
    float a[4][8];
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) a[v][m] = 0.f;
    }
    for (int d0 = 0; d0 < D; d0 += 32) {
        {
            int m = threadIdx.x >> 5, j = threadIdx.x & 31;
            sQ[m][j] = Q[(size_t)m * D + d0 + j];
        }
        __syncthreads();
        if (vec4 < n4) {
            #pragma unroll 4
            for (int j = 0; j < 32; ++j) {
                u32x2 v = db2[(size_t)(d0 + j) * (size_t)n4 + (size_t)vec4];
                float w0 = f16_to_f32((uint16_t)(v.x & 0xFFFFu)), w1 = f16_to_f32((uint16_t)(v.x >> 16));
                float w2 = f16_to_f32((uint16_t)(v.y & 0xFFFFu)), w3 = f16_to_f32((uint16_t)(v.y >> 16));
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    float qm = sQ[m][j];
                    a[0][m] = fmaf(w0, qm, a[0][m]); a[1][m] = fmaf(w1, qm, a[1][m]);
                    a[2][m] = fmaf(w2, qm, a[2][m]); a[3][m] = fmaf(w3, qm, a[3][m]);
                }
            }
        }
        __syncthreads();
    }
    if (vec4 < n4) {
        int base = vec4 << 2;
        f32x4* out4 = (f32x4*)out;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            out4[(size_t)(base + v) * 2 + 0] = {a[v][0], a[v][1], a[v][2], a[v][3]};
            out4[(size_t)(base + v) * 2 + 1] = {a[v][4], a[v][5], a[v][6], a[v][7]};
        }
    }
}

// Honest Coalesced FP16-MMA-TC baseline for M in {4, 8, 16, 32, 64}!
// W_col: [D, N] column-major uint16_t (100% coalesced 256B LDG.128 matching FP16-Half2-Vec/Batched!),
// Q_f16: [M, D] row-major uint16_t, out: [N, M] row-major float32. Launch blockDim.x = 128 (4 warps = 128 rows/CTA).
// Each k=32 step runs 2 k=16 MMA passes per __syncthreads() with zero bank-conflict padded s_W[2][16][136]!
template <int M>
__device__ __forceinline__ void fp16_mma_tc_impl(
    const uint16_t* __restrict__ W_col, const uint16_t* __restrict__ Q_f16, float* __restrict__ out, int N, int D)
{
    constexpr int M_PAD = (M < 8) ? 8 : M;
    constexpr int NT = M_PAD / 8;
    __shared__ uint32_t s_Q[2][M_PAD][8];
    __shared__ __align__(16) uint16_t s_W[2][16][136];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int cta_base = blockIdx.x * 128;
    int cta_row = cta_base + (wid << 5);
    const u32x4* W4 = (const u32x4*)W_col;
    const u32x4* Q4 = (const u32x4*)Q_f16;
    const int n8 = N >> 3;
    const int d8 = D >> 3;

    float c0[2][NT], c1[2][NT], c2[2][NT], c3[2][NT];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) { c0[mt][nt] = 0.f; c1[mt][nt] = 0.f; c2[mt][nt] = 0.f; c3[mt][nt] = 0.f; }
    }

    int g = lane >> 2, t = lane & 3;
    int k_sub = tid >> 4, v8 = tid & 15;
    int w0 = wid << 5;
    int r0_0 = w0 + g, r1_0 = r0_0 + 8, r0_1 = w0 + 16 + g, r1_1 = r0_1 + 8;
    int k2 = t << 1;

    for (int k0 = 0; k0 < D; k0 += 32) {
        for (int idx = tid; idx < M_PAD * 4; idx += 128) {
            int m = idx >> 2, q8 = idx & 3;
            int k_s = q8 >> 1, kp_base = (q8 & 1) << 2;
            u32x4 qv = (m < M) ? Q4[(size_t)m * d8 + (k0 >> 3) + q8] : u32x4{0u, 0u, 0u, 0u};
            s_Q[k_s][m][swiz_q(m, kp_base + 0)] = qv.x;
            s_Q[k_s][m][swiz_q(m, kp_base + 1)] = qv.y;
            s_Q[k_s][m][swiz_q(m, kp_base + 2)] = qv.z;
            s_Q[k_s][m][swiz_q(m, kp_base + 3)] = qv.w;
        }
        if (cta_base + (v8 << 3) < N) {
            size_t col8 = (size_t)(cta_base >> 3) + (size_t)v8;
            *(u32x4*)(&s_W[0][k_sub][v8 << 3])     = W4[(size_t)(k0 + k_sub)      * (size_t)n8 + col8];
            *(u32x4*)(&s_W[0][k_sub + 8][v8 << 3]) = W4[(size_t)(k0 + k_sub + 8)  * (size_t)n8 + col8];
            *(u32x4*)(&s_W[1][k_sub][v8 << 3])     = W4[(size_t)(k0 + k_sub + 16) * (size_t)n8 + col8];
            *(u32x4*)(&s_W[1][k_sub + 8][v8 << 3]) = W4[(size_t)(k0 + k_sub + 24) * (size_t)n8 + col8];
        }
        __syncthreads();

        if (cta_row < N) {
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a0_0 = (uint32_t)s_W[ks][k2][r0_0]     | ((uint32_t)s_W[ks][k2 + 1][r0_0] << 16);
                uint32_t a1_0 = (uint32_t)s_W[ks][k2][r1_0]     | ((uint32_t)s_W[ks][k2 + 1][r1_0] << 16);
                uint32_t a2_0 = (uint32_t)s_W[ks][k2 + 8][r0_0] | ((uint32_t)s_W[ks][k2 + 9][r0_0] << 16);
                uint32_t a3_0 = (uint32_t)s_W[ks][k2 + 8][r1_0] | ((uint32_t)s_W[ks][k2 + 9][r1_0] << 16);
                uint32_t a0_1 = (uint32_t)s_W[ks][k2][r0_1]     | ((uint32_t)s_W[ks][k2 + 1][r0_1] << 16);
                uint32_t a1_1 = (uint32_t)s_W[ks][k2][r1_1]     | ((uint32_t)s_W[ks][k2 + 1][r1_1] << 16);
                uint32_t a2_1 = (uint32_t)s_W[ks][k2 + 8][r0_1] | ((uint32_t)s_W[ks][k2 + 9][r0_1] << 16);
                uint32_t a3_1 = (uint32_t)s_W[ks][k2 + 8][r1_1] | ((uint32_t)s_W[ks][k2 + 9][r1_1] << 16);

                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    int qm = (nt << 3) + g;
                    uint32_t b0 = s_Q[ks][qm][swiz_q(qm, t)];
                    uint32_t b1 = s_Q[ks][qm][swiz_q(qm, t + 4)];
                    mma_m16n8k16_f32_f16(c0[0][nt], c1[0][nt], c2[0][nt], c3[0][nt],
                                         a0_0, a1_0, a2_0, a3_0, b0, b1,
                                         c0[0][nt], c1[0][nt], c2[0][nt], c3[0][nt]);
                    mma_m16n8k16_f32_f16(c0[1][nt], c1[1][nt], c2[1][nt], c3[1][nt],
                                         a0_1, a1_1, a2_1, a3_1, b0, b1,
                                         c0[1][nt], c1[1][nt], c2[1][nt], c3[1][nt]);
                }
            }
        }
        __syncthreads();
    }

    if (cta_row < N) {
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int r0 = cta_row + mt * 16 + g;
            int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int col = (nt << 3) + (t << 1);
                if (col < M) {
                    *(f32x2*)(out + (size_t)r0 * M + col) = {c0[mt][nt], c1[mt][nt]};
                    *(f32x2*)(out + (size_t)r1 * M + col) = {c2[mt][nt], c3[mt][nt]};
                }
            }
        }
    }
}

extern "C" __global__ void kernel_fp16_mma_m4 (const uint16_t* W, const uint16_t* Q, float* out, int N, int D) { fp16_mma_tc_impl<4> (W, Q, out, N, D); }
extern "C" __global__ void kernel_fp16_mma_m8 (const uint16_t* W, const uint16_t* Q, float* out, int N, int D) { fp16_mma_tc_impl<8> (W, Q, out, N, D); }
extern "C" __global__ void kernel_fp16_mma_m16(const uint16_t* W, const uint16_t* Q, float* out, int N, int D) { fp16_mma_tc_impl<16>(W, Q, out, N, D); }
extern "C" __global__ void kernel_fp16_mma_m32(const uint16_t* W, const uint16_t* Q, float* out, int N, int D) { fp16_mma_tc_impl<32>(W, Q, out, N, D); }
extern "C" __global__ void kernel_fp16_mma_m64(const uint16_t* W, const uint16_t* Q, float* out, int N, int D) { fp16_mma_tc_impl<64>(W, Q, out, N, D); }

// ============================================================================
// 2. E8 V5: FUSED H_E8/G_E8 CSE + MUL-FREE DUALITY + IMNMX + M=1,4,8,16,32,64
// ============================================================================
template <int HALF>
__device__ __forceinline__ void mul_E8_v5(const int r[8], int Y[8]) {
    if constexpr (!HALF) {
        int r0 = r[0];
        Y[0] = r0;
        Y[1] = r0 + (r[1] << 1);
        Y[2] = r0 + (r[2] << 1);
        Y[3] = r0 + (r[3] << 1);
        Y[4] = r0 + (r[4] << 1);
        Y[5] = r0 + (r[5] << 1);
        Y[6] = r0 + (r[6] << 1);
        Y[7] = r0 + ((r[1] + r[2] + r[3] + r[4] + r[5] + r[6]) << 1) + (r[7] << 2);
    } else {
        // Fused H_E8 = (G_E8 @ S) // 2 with CSE: 11 adds/subs total!
        int r0 = r[0], r1 = r[1];
        int t23 = r[2] + r[3], t45 = r[4] + r[5];
        int y7 = r1 + t23 + t45 + (r[7] << 1);
        Y[0] = r0 + r1;
        Y[1] = r1;
        Y[2] = r0 + t23;
        Y[3] = r[3] - r[2];
        Y[4] = r0 + t45;
        Y[5] = r[5] - r[4];
        Y[6] = y7 + r0 + (r[6] << 1);
        Y[7] = y7;
    }
}

// Multiplication-free exact E8 nearest-point residual!
// Proved identity: (dist1 - dist0)/(2*F) = 4*F - sum(ad) + 2*par1*min_ad0 - 2*par0*(F - mad0).
template <int SHIFT>
__device__ __forceinline__ void q_e8_residual_v5(const int Y[8], int d0[8], bool& win1, int& win_j) {
    constexpr int F = 1 << SHIFT;
    int par0 = 0, par1 = 0, sum_ad = 0;
    int best0 = 0, best1 = 0x7FFFFFFF;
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
        sum_ad += ad;
        best0 = max(best0, (ad << 3) | (7 - i));
        best1 = min(best1, (ad << 3) | i);
    }
    int mad0 = best0 >> 3;
    int min_ad0 = best1 >> 3;
    int lhs = sum_ad + (par0 ? ((F - mad0) << 1) : 0);
    int rhs = (F << 2) + (par1 ? (min_ad0 << 1) : 0);
    win1 = (lhs > rhs);
    win_j = win1 ? (par1 ? (best1 & 7) : -1) : (par0 ? (7 - (best0 & 7)) : -1);
}

template <int SHIFT>
__device__ __forceinline__ void q_e8_finalize_u_v5(const int d0[8], bool win1, int win_j, int u_out[8]) {
    constexpr int F = 1 << SHIFT;
    constexpr int STEP = 1 << (SHIFT + 1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = d0[i];
        if (win1) d += (d < 0) ? F : -F;
        if (i == win_j) d += (d >= 0) ? -STEP : STEP;
        u_out[i] = d;
    }
}

template <int SHIFT>
__device__ __forceinline__ float e8_dot_m1_v5(const int d0[8], bool win1, int win_j, const float* sq, float acc) {
    constexpr int F = 1 << SHIFT;
    constexpr int STEP = 1 << (SHIFT + 1);
    int flip_d = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = d0[i];
        if (win1) d += (d < 0) ? F : -F;
        if (i == win_j) flip_d = d;
        acc = fmaf((float)d, sq[i], acc);
    }
    if (win_j >= 0) {
        acc = fmaf((float)((flip_d >= 0) ? -STEP : STEP), sq[win_j], acc);
    }
    return acc;
}

// Variant E8-1A (M=1): Direct u32x4 loads + fused H_E8 + mul-free duality + single-flip FMA
#define DEFINE_E8_V5_U4(NAME, K, HALF, ...) \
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
    constexpr int BW4 = BW >> 2; \
    const int nb = D >> 3; \
    const u32x4* base4 = (const u32x4*)packed + (size_t)g * (size_t)nb * BW4; \
    float acc = 0.0f; \
    for (int m = 0; m < nb; ++m) { \
        const u32x4* ptr4 = base4 + (size_t)m * BW4; \
        int r[8], Y[8], d0[8]; \
        __VA_ARGS__ \
        mul_E8_v5<HALF>(r, Y); \
        bool win1; int win_j; \
        q_e8_residual_v5<K>(Y, d0, win1, win_j); \
        acc = e8_dot_m1_v5<K>(d0, win1, win_j, sq_e8 + (m << 3), acc); \
    } \
    out[tid] = acc; \
}
DEFINE_E8_V5_U4(kernel_e8_v5_u4_k2_h1, 2, 1, __E8_U4_25__)
DEFINE_E8_V5_U4(kernel_e8_v5_u4_k3_h0, 3, 0, __E8_U4_30__)
DEFINE_E8_V5_U4(kernel_e8_v5_u4_k3_h1, 3, 1, __E8_U4_35__)

// Variant E8-1B (M=1): 4-block coalesced warp-striped SMEM staging + fused H_E8 + mul-free duality
#define DEFINE_E8_V5_SMEM4(NAME, K, HALF, ...) \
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
    __shared__ __align__(16) uint32_t s_pk[8][BW * 4]; \
    __syncthreads(); \
    int tid = blockIdx.x * blockDim.x + threadIdx.x, g = tid >> 5, lane = tid & 31, wid = threadIdx.x >> 5; \
    if (g >= ng) return; \
    const int nb = D >> 3; \
    const u32x4* base4 = (const u32x4*)packed + (size_t)g * (size_t)nb * (BW >> 2); \
    u32x4* ws4 = (u32x4*)s_pk[wid]; \
    float acc = 0.0f; \
    for (int m = 0; m < nb; m += 4) { \
        const u32x4* ptr4 = base4 + (size_t)m * (BW >> 2); \
        if (lane < BW) ws4[lane] = ptr4[lane]; \
        __syncwarp(); \
        _Pragma("unroll") for (int b = 0; b < 4; ++b) { \
            const u32x4* sp4 = ws4 + b * (BW >> 2); \
            int r[8], Y[8], d0[8]; \
            __VA_ARGS__ \
            mul_E8_v5<HALF>(r, Y); \
            bool win1; int win_j; \
            q_e8_residual_v5<K>(Y, d0, win1, win_j); \
            acc = e8_dot_m1_v5<K>(d0, win1, win_j, sq_e8s + ((m + b) << 3), acc); \
        } \
        __syncwarp(); \
    } \
    out[tid] = acc; \
}
DEFINE_E8_V5_SMEM4(kernel_e8_v5_smem4_k2_h1, 2, 1, __E8_SM_25__)
DEFINE_E8_V5_SMEM4(kernel_e8_v5_smem4_k3_h0, 3, 0, __E8_SM_30__)
DEFINE_E8_V5_SMEM4(kernel_e8_v5_smem4_k3_h1, 3, 1, __E8_SM_35__)

// E8 V5 Batched Register-Tiled FP32 FMA (M in {4, 8}), blockDim.x = 256, 0 dynamic SMEM!
#define DEFINE_E8_V5_FP32_BATCH(NAME, M, K, HALF, ...) \
extern "C" __global__ void NAME(const uint32_t* __restrict__ packed, const float* __restrict__ Q, float* __restrict__ out, int ng, int D) { \
    constexpr int BW = (HALF) ? (8*(K)+4) : (8*(K)); \
    __shared__ float sQ[M][32]; \
    __shared__ __align__(16) uint32_t s_pk[8][BW * 4]; \
    int tid_blk = threadIdx.x, wid = tid_blk >> 5, lane = tid_blk & 31; \
    int g = blockIdx.x * 8 + wid; \
    int vec_id = g * 32 + lane; \
    const int nb = D >> 3; \
    const u32x4* base4 = (const u32x4*)packed + (size_t)min(g, ng - 1) * (size_t)nb * (BW >> 2); \
    u32x4* ws4 = (u32x4*)s_pk[wid]; \
    float acc[M]; \
    _Pragma("unroll") for (int qm = 0; qm < M; ++qm) acc[qm] = 0.0f; \
    for (int m = 0; m < nb; m += 4) { \
        int d0_k = m << 3; \
        for (int idx = tid_blk; idx < (M) * 16; idx += 256) { \
            int qm = idx >> 4, p = idx & 15; \
            f32x2 qp = *(const f32x2*)(Q + (size_t)qm * D + d0_k + (p << 1)); \
            if constexpr (!(HALF)) { \
                sQ[qm][2*p] = qp.x; sQ[qm][2*p+1] = qp.y; \
            } else { \
                sQ[qm][2*p] = qp.x + qp.y; sQ[qm][2*p+1] = qp.y - qp.x; \
            } \
        } \
        __syncthreads(); \
        if (g < ng) { \
            const u32x4* ptr4 = base4 + (size_t)m * (BW >> 2); \
            if (lane < BW) ws4[lane] = ptr4[lane]; \
            __syncwarp(); \
            _Pragma("unroll") for (int b = 0; b < 4; ++b) { \
                const u32x4* sp4 = ws4 + b * (BW >> 2); \
                int r[8], Y[8], d0[8], u[8]; \
                __VA_ARGS__ \
                mul_E8_v5<HALF>(r, Y); \
                bool win1; int win_j; \
                q_e8_residual_v5<K>(Y, d0, win1, win_j); \
                q_e8_finalize_u_v5<K>(d0, win1, win_j, u); \
                int qo = b << 3; \
                _Pragma("unroll") for (int qm = 0; qm < M; ++qm) { \
                    float a_m = acc[qm]; \
                    _Pragma("unroll") for (int i = 0; i < 8; ++i) a_m = fmaf((float)u[i], sQ[qm][qo + i], a_m); \
                    acc[qm] = a_m; \
                } \
            } \
        } \
        __syncthreads(); \
    } \
    if (g < ng) { \
        f32x4* out4 = (f32x4*)(out + (size_t)vec_id * (M)); \
        out4[0] = {acc[0], acc[1], acc[2], acc[3]}; \
        if constexpr ((M) == 8) out4[1] = {acc[4], acc[5], acc[6], acc[7]}; \
    } \
}
DEFINE_E8_V5_FP32_BATCH(kernel_e8_v5_m4_k2_h1, 4, 2, 1, __E8_SM_25__)
DEFINE_E8_V5_FP32_BATCH(kernel_e8_v5_m4_k3_h0, 4, 3, 0, __E8_SM_30__)
DEFINE_E8_V5_FP32_BATCH(kernel_e8_v5_m4_k3_h1, 4, 3, 1, __E8_SM_35__)
DEFINE_E8_V5_FP32_BATCH(kernel_e8_v5_m8_k2_h1, 8, 2, 1, __E8_SM_25__)
DEFINE_E8_V5_FP32_BATCH(kernel_e8_v5_m8_k3_h0, 8, 3, 0, __E8_SM_30__)
DEFINE_E8_V5_FP32_BATCH(kernel_e8_v5_m8_k3_h1, 8, 3, 1, __E8_SM_35__)

// E8 V5 Batched FP16 Tensor Core MMA (M in {16, 32, 64}), blockDim.x = 128 (4 warps/CTA)
// 1 warp = 32 vecs (2 m=16 tiles); 4 E8 blocks = 32 dims = 2 k=16 MMA steps per __syncthreads()!
#define DEFINE_E8_V5_MMA(NAME, M, K, HALF, ...) \
extern "C" __global__ void NAME(const uint32_t* __restrict__ packed, const float* __restrict__ Q, float* __restrict__ out, int ng, int D) { \
    constexpr int BW = (HALF) ? (8*(K)+4) : (8*(K)); \
    constexpr int NT = (M) / 8; \
    __shared__ uint32_t s_Q[2][M][8]; \
    __shared__ uint32_t s_A[4][32][8]; \
    __shared__ __align__(16) uint32_t s_pk[4][BW * 4]; \
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31; \
    int grp = blockIdx.x * 4 + wid; \
    int cta_row = grp * 32; \
    const int nb = D >> 3; \
    const u32x4* base4 = (const u32x4*)packed + (size_t)min(grp, ng - 1) * (size_t)nb * (BW >> 2); \
    u32x4* ws4 = (u32x4*)s_pk[wid]; \
    float c0[2][NT], c1[2][NT], c2[2][NT], c3[2][NT]; \
    _Pragma("unroll") for (int mt = 0; mt < 2; ++mt) { \
        _Pragma("unroll") for (int nt = 0; nt < NT; ++nt) { c0[mt][nt] = 0.f; c1[mt][nt] = 0.f; c2[mt][nt] = 0.f; c3[mt][nt] = 0.f; } \
    } \
    int g = lane >> 2, t = lane & 3; \
    for (int m = 0; m < nb; m += 4) { \
        int k0 = m << 3; \
        for (int idx = tid; idx < (M) * 16; idx += 128) { \
            int qm = idx >> 4, p = idx & 15; \
            int ks = p >> 3, kp = p & 7; \
            f32x2 qp = *(const f32x2*)(Q + (size_t)qm * D + k0 + (p << 1)); \
            float q_a = (HALF) ? (qp.x + qp.y) : qp.x; \
            float q_b = (HALF) ? (qp.y - qp.x) : qp.y; \
            s_Q[ks][qm][swiz_q(qm, kp)] = pack_f16x2(q_a, q_b); \
        } \
        __syncthreads(); \
        if (grp < ng) { \
            const u32x4* ptr4 = base4 + (size_t)m * (BW >> 2); \
            if (lane < BW) ws4[lane] = ptr4[lane]; \
            __syncwarp(); \
            _Pragma("unroll") for (int ks = 0; ks < 2; ++ks) { \
                _Pragma("unroll") for (int sb = 0; sb < 2; ++sb) { \
                    const u32x4* sp4 = ws4 + ((ks << 1) | sb) * (BW >> 2); \
                    int r[8], Y[8], d0[8], u[8]; \
                    __VA_ARGS__ \
                    mul_E8_v5<HALF>(r, Y); \
                    bool win1; int win_j; \
                    q_e8_residual_v5<K>(Y, d0, win1, win_j); \
                    q_e8_finalize_u_v5<K>(d0, win1, win_j, u); \
                    int kp_off = sb << 2; \
                    s_A[wid][lane][swiz_a(lane, kp_off + 0)] = pack_f16x2((float)u[0], (float)u[1]); \
                    s_A[wid][lane][swiz_a(lane, kp_off + 1)] = pack_f16x2((float)u[2], (float)u[3]); \
                    s_A[wid][lane][swiz_a(lane, kp_off + 2)] = pack_f16x2((float)u[4], (float)u[5]); \
                    s_A[wid][lane][swiz_a(lane, kp_off + 3)] = pack_f16x2((float)u[6], (float)u[7]); \
                } \
                __syncwarp(); \
                uint32_t a0_0 = s_A[wid][g][swiz_a(g, t)]; \
                uint32_t a1_0 = s_A[wid][g + 8][swiz_a(g + 8, t)]; \
                uint32_t a2_0 = s_A[wid][g][swiz_a(g, t + 4)]; \
                uint32_t a3_0 = s_A[wid][g + 8][swiz_a(g + 8, t + 4)]; \
                uint32_t a0_1 = s_A[wid][16 + g][swiz_a(16 + g, t)]; \
                uint32_t a1_1 = s_A[wid][24 + g][swiz_a(24 + g, t)]; \
                uint32_t a2_1 = s_A[wid][16 + g][swiz_a(16 + g, t + 4)]; \
                uint32_t a3_1 = s_A[wid][24 + g][swiz_a(24 + g, t + 4)]; \
                _Pragma("unroll") for (int nt = 0; nt < NT; ++nt) { \
                    int qm = (nt << 3) + g; \
                    uint32_t b0 = s_Q[ks][qm][swiz_q(qm, t)]; \
                    uint32_t b1 = s_Q[ks][qm][swiz_q(qm, t + 4)]; \
                    mma_m16n8k16_f32_f16(c0[0][nt], c1[0][nt], c2[0][nt], c3[0][nt], a0_0, a1_0, a2_0, a3_0, b0, b1, c0[0][nt], c1[0][nt], c2[0][nt], c3[0][nt]); \
                    mma_m16n8k16_f32_f16(c0[1][nt], c1[1][nt], c2[1][nt], c3[1][nt], a0_1, a1_1, a2_1, a3_1, b0, b1, c0[1][nt], c1[1][nt], c2[1][nt], c3[1][nt]); \
                } \
                __syncwarp(); \
            } \
        } \
        __syncthreads(); \
    } \
    if (grp < ng) { \
        _Pragma("unroll") for (int mt = 0; mt < 2; ++mt) { \
            int r0 = cta_row + mt * 16 + g, r1 = r0 + 8; \
            _Pragma("unroll") for (int nt = 0; nt < NT; ++nt) { \
                int col = (nt << 3) + (t << 1); \
                *(f32x2*)(out + (size_t)r0 * (M) + col) = {c0[mt][nt], c1[mt][nt]}; \
                *(f32x2*)(out + (size_t)r1 * (M) + col) = {c2[mt][nt], c3[mt][nt]}; \
            } \
        } \
    } \
}
DEFINE_E8_V5_MMA(kernel_e8_v5_mma_m16_k2_h1, 16, 2, 1, __E8_SM_25__)
DEFINE_E8_V5_MMA(kernel_e8_v5_mma_m16_k3_h0, 16, 3, 0, __E8_SM_30__)
DEFINE_E8_V5_MMA(kernel_e8_v5_mma_m16_k3_h1, 16, 3, 1, __E8_SM_35__)
DEFINE_E8_V5_MMA(kernel_e8_v5_mma_m32_k2_h1, 32, 2, 1, __E8_SM_25__)
DEFINE_E8_V5_MMA(kernel_e8_v5_mma_m32_k3_h0, 32, 3, 0, __E8_SM_30__)
DEFINE_E8_V5_MMA(kernel_e8_v5_mma_m32_k3_h1, 32, 3, 1, __E8_SM_35__)
DEFINE_E8_V5_MMA(kernel_e8_v5_mma_m64_k2_h1, 64, 2, 1, __E8_SM_25__)
DEFINE_E8_V5_MMA(kernel_e8_v5_mma_m64_k3_h0, 64, 3, 0, __E8_SM_30__)
DEFINE_E8_V5_MMA(kernel_e8_v5_mma_m64_k3_h1, 64, 3, 1, __E8_SM_35__)

// ============================================================================
// 3. BW16 V5: HADAMARD-TROPICAL EXACT SOLVER (0 MULS, 0 POPC IN SOLVER!) +
//    PACKED INT8/INT16 QUARTER SUMS/MIN/MAX + ZERO-RPK STREAMING GS_BW16/G_BW16!
//    Target: <= 48 regs (83% occupancy on sm_89) & M=1 < 1.50 ms!
// ============================================================================
template <int SHIFT>
__device__ __forceinline__ void bw16_prep_q_ht_v5(
    int y0, int y1, int y2, int y3,
    uint32_t& out_dpk, uint32_t& pn_all, int q_shift,
    int& a0, int& a1, int& a2, int& a3)
{
    constexpr int F = 1 << SHIFT;
    auto one = [&](int yi, int j, int& a_o, uint32_t& p_o, uint32_t& n_o, uint32_t& dpk) {
        int x = (yi + F) >> (SHIFT + 1);
        int d = yi - (x << (SHIFT + 1));
        dpk |= ((uint32_t)(uint8_t)(int8_t)d) << (j << 3);
        p_o = (uint32_t)(x & 1);
        n_o = (uint32_t)d >> 31;
        a_o = d < 0 ? -d : d;
    };
    uint32_t dpk = 0u;
    uint32_t p0, p1, p2, p3, n0, n1, n2, n3;
    one(y0, 0, a0, p0, n0, dpk);
    one(y1, 1, a1, p1, n1, dpk);
    one(y2, 2, a2, p2, n2, dpk);
    one(y3, 3, a3, p3, n3, dpk);
    out_dpk = dpk;
    uint32_t nib_p = p0 | (p1 << 1) | (p2 << 2) | (p3 << 3);
    uint32_t nib_n = n0 | (n1 << 1) | (n2 << 2) | (n3 << 3);
    pn_all |= (nib_p << q_shift) | (nib_n << (q_shift + 16));
    asm volatile("" : "+r"(out_dpk), "+r"(pn_all));
}

__device__ __forceinline__ uint32_t bw16_pk3_u8(int s, int h0, int h1) {
    return ((uint32_t)(uint8_t)(int8_t)s)
         | (((uint32_t)h0) << 8)
         | (((uint32_t)h1) << 16);
}

template <int SHIFT>
__device__ __forceinline__ void bw16_q_ht_v5(
    int y0, int y1, int y2, int y3,
    uint32_t& out_dpk, uint32_t& pn_all, int q_shift,
    uint32_t q_out[4])
{
    constexpr int F = 1 << SHIFT;
    int a0, a1, a2, a3;
    bw16_prep_q_ht_v5<SHIFT>(y0, y1, y2, y3, out_dpk, pn_all, q_shift, a0, a1, a2, a3);
    {
        int a01 = a0 + a1, a23 = a2 + a3;
        int h0E = F - max(a0, a1), h1E = min(a0, a1);
        int h0_23E = F - max(a2, a3), h1_23E = min(a2, a3);
        q_out[0] = bw16_pk3_u8(a01 + a23, min(h0E, h0_23E), min(h1E, h1_23E));
        q_out[2] = bw16_pk3_u8(a01 - a23, min(h0E, h1_23E), min(h1E, h0_23E));
    }
    {
        int d01 = a0 - a1, d23 = a2 - a3;
        int h0O = min(F - a0, a1), h1O = min(a0, F - a1);
        int h0_23O = min(F - a2, a3), h1_23O = min(a2, F - a3);
        q_out[1] = bw16_pk3_u8(d01 + d23, min(h0O, h0_23O), min(h1O, h1_23O));
        q_out[3] = bw16_pk3_u8(d01 - d23, min(h0O, h1_23O), min(h1O, h0_23O));
    }
    asm volatile("" : "+r"(q_out[0]), "+r"(q_out[1]), "+r"(q_out[2]), "+r"(q_out[3]));
}

template <int SHIFT>
__device__ __forceinline__ void bw16_q1_merge_L_ht_v5(
    int y0, int y1, int y2, int y3,
    uint32_t& out_dpk, uint32_t& pn_all, int q_shift,
    const uint32_t q0[4], uint32_t L_sum[4], uint32_t L_mm[4])
{
    constexpr int F = 1 << SHIFT;
    int a0, a1, a2, a3;
    bw16_prep_q_ht_v5<SHIFT>(y0, y1, y2, y3, out_dpk, pn_all, q_shift, a0, a1, a2, a3);
    auto merge_u = [&](int u, int s1, int h0_1, int h1_1) {
        uint32_t p0 = q0[u];
        int s0   = (int)(int8_t)(p0 & 0xFFu);
        int h0_0 = (int)((p0 >> 8) & 0xFFu);
        int h1_0 = (int)((p0 >> 16) & 0xFFu);
        int sp = s0 + s1, sm = s0 - s1;
        uint32_t hp0 = (uint32_t)min(h0_0, h0_1), hp1 = (uint32_t)min(h1_0, h1_1);
        uint32_t hm0 = (uint32_t)min(h0_0, h1_1), hm1 = (uint32_t)min(h1_0, h0_1);
        L_sum[u] = ((uint32_t)(uint16_t)(int16_t)sp) | (((uint32_t)(uint16_t)(int16_t)sm) << 16);
        L_mm[u]  = hp0 | (hp1 << 8) | (hm0 << 16) | (hm1 << 24);
    };
    {
        int a01 = a0 + a1, a23 = a2 + a3;
        int h0E = F - max(a0, a1), h1E = min(a0, a1);
        int h0_23E = F - max(a2, a3), h1_23E = min(a2, a3);
        merge_u(0, a01 + a23, min(h0E, h0_23E), min(h1E, h1_23E));
        merge_u(2, a01 - a23, min(h0E, h1_23E), min(h1E, h0_23E));
    }
    {
        int d01 = a0 - a1, d23 = a2 - a3;
        int h0O = min(F - a0, a1), h1O = min(a0, F - a1);
        int h0_23O = min(F - a2, a3), h1_23O = min(a2, F - a3);
        merge_u(1, d01 + d23, min(h0O, h0_23O), min(h1O, h1_23O));
        merge_u(3, d01 - d23, min(h0O, h1_23O), min(h1O, h0_23O));
    }
    asm volatile("" : "+r"(L_sum[0]), "+r"(L_sum[1]), "+r"(L_sum[2]), "+r"(L_sum[3]));
    asm volatile("" : "+r"(L_mm[0]),  "+r"(L_mm[1]),  "+r"(L_mm[2]),  "+r"(L_mm[3]));
}

template <int SHIFT>
__device__ __forceinline__ uint32_t bw16_q3_finish_ht_v5(
    int y0, int y1, int y2, int y3,
    uint32_t& out_dpk, uint32_t& pn_all, int q_shift,
    const uint32_t q2[4], const uint32_t L_sum[4], const uint32_t L_mm[4])
{
    constexpr int F = 1 << SHIFT;
    int a0, a1, a2, a3;
    bw16_prep_q_ht_v5<SHIFT>(y0, y1, y2, y3, out_dpk, pn_all, q_shift, a0, a1, a2, a3);

    // Pack ALL parity flags into 1 register (0 warp divergence, 100% branchless tie-break!)
    uint32_t pflags;
    {
        uint32_t xpL = pn_all & 0xFFu, xpR = (pn_all >> 8) & 0xFFu;
        uint32_t pL0 = (0x6996u >> ((xpL ^ (xpL >> 4)) & 0xFu)) & 1u;
        uint32_t pR0 = (0x6996u >> ((xpR ^ (xpR >> 4)) & 0xFu)) & 1u;
        uint32_t neg = pn_all >> 16;
        uint32_t q0n = neg & 0xFu, q1n = (neg >> 4) & 0xFu, q2n = (neg >> 8) & 0xFu, q3n = neg >> 12;
        uint32_t q01n = q0n ^ q1n, q23n = q2n ^ q3n;
        uint32_t pq0 = (0x6996u >> q0n) & 1u, pq1 = (0x6996u >> q1n) & 1u;
        uint32_t pq2 = (0x6996u >> q2n) & 1u, pq3 = (0x6996u >> q3n) & 1u;
        pflags = pL0 | (pR0 << 1) | (pq0 << 2) | (pq1 << 3) | (pq2 << 4) | (pq3 << 5)
               | ((pq0 ^ pq1) << 6) | ((pq2 ^ pq3) << 7) | (q01n << 8) | (q23n << 12);
        asm volatile("" : "+r"(pflags));
    }

    int best_key = 0x7FFFFFFF;
    auto eval_u = [&](int u, int s3, int h0_3, int h1_3, uint32_t pLu, uint32_t pRu) {
        uint32_t p2 = q2[u];
        int s2_u = (int)(int8_t)(p2 & 0xFFu);
        int h0_2 = (int)((p2 >> 8) & 0xFFu);
        int h1_2 = (int)((p2 >> 16) & 0xFFu);
        int S23p = s2_u + s3, S23m = s2_u - s3;
        int hRp0 = min(h0_2, h0_3), hRp1 = min(h1_2, h1_3);
        int hRm0 = min(h0_2, h1_3), hRm1 = min(h1_2, h0_3);

        uint32_t ls = L_sum[u], lm = L_mm[u];
        int S01p = (int)(int16_t)(ls & 0xFFFFu), S01m = (int)(int16_t)(ls >> 16);
        int hLp0 = (int)(lm & 0xFFu),          hLp1 = (int)((lm >> 8) & 0xFFu);
        int hLm0 = (int)((lm >> 16) & 0xFFu),  hLm1 = (int)(lm >> 24);

        int b6 = u << 4;
        // Balanced RM(1,4) half-cost: S_sh = S << 6, parity penalty = min(hL,hR) << 8 (single LEA!)
        // Exact tie-bit 2: (sL + sR > 0) == (nsL + nsR < 0) where ns = p ? -h : h.
        {
            uint32_t pLa = pLu, pLb = pLu ^ ((pflags >> 6) & 1u);
            uint32_t pRa = pRu, pRb = pRu ^ ((pflags >> 7) & 1u);
            int nsLa = pLa ? -hLp0 : hLp0, nsLb = pLb ? -hLp1 : hLp1;
            int nsRa = pRa ? -hRp0 : hRp0, nsRb = pRb ? -hRp1 : hRp1;
            int S0_sh = ((S01p + S23p) - ((u == 0) ? (F << 3) : 0)) << 6;
            int k0 = (S0_sh  + ((pLa ^ pRa) ? (min(hLp0, hRp0) << 8) : 0)) | (b6 | 0) | ((nsLa + nsRa < 0) ? 4 : 0);
            int k3 = (-S0_sh + ((pLb ^ pRb) ? (min(hLp1, hRp1) << 8) : 0)) | (b6 | 3) | ((nsLb + nsRb < 0) ? 4 : 0);
            int S1_sh = (S01p - S23p) << 6;
            int k1 = (S1_sh  + ((pLa ^ pRb) ? (min(hLp0, hRp1) << 8) : 0)) | (b6 | 1) | ((nsLa + nsRb < 0) ? 4 : 0);
            int k2 = (-S1_sh + ((pLb ^ pRa) ? (min(hLp1, hRp0) << 8) : 0)) | (b6 | 2) | ((nsLb + nsRa < 0) ? 4 : 0);
            best_key = min(best_key, min(min(k0, k3), min(k1, k2)));
        }
        {
            uint32_t pLa = pLu ^ ((pflags >> 3) & 1u), pLb = pLu ^ ((pflags >> 2) & 1u);
            uint32_t pRa = pRu ^ ((pflags >> 5) & 1u), pRb = pRu ^ ((pflags >> 4) & 1u);
            int nsLa = pLa ? -hLm0 : hLm0, nsLb = pLb ? -hLm1 : hLm1;
            int nsRa = pRa ? -hRm0 : hRm0, nsRb = pRb ? -hRm1 : hRm1;
            int S2_sh = (S01m + S23m) << 6;
            int k4 = (S2_sh  + ((pLa ^ pRa) ? (min(hLm0, hRm0) << 8) : 0)) | (b6 | 8)  | ((nsLa + nsRa < 0) ? 4 : 0);
            int k7 = (-S2_sh + ((pLb ^ pRb) ? (min(hLm1, hRm1) << 8) : 0)) | (b6 | 11) | ((nsLb + nsRb < 0) ? 4 : 0);
            int S3_sh = (S01m - S23m) << 6;
            int k5 = (S3_sh  + ((pLa ^ pRb) ? (min(hLm0, hRm1) << 8) : 0)) | (b6 | 9)  | ((nsLa + nsRb < 0) ? 4 : 0);
            int k6 = (-S3_sh + ((pLb ^ pRa) ? (min(hLm1, hRm0) << 8) : 0)) | (b6 | 10) | ((nsLb + nsRa < 0) ? 4 : 0);
            best_key = min(best_key, min(min(k4, k7), min(k5, k6)));
        }
    };

    {
        int a01 = a0 + a1, a23 = a2 + a3;
        int h0E = F - max(a0, a1), h1E = min(a0, a1);
        int h0_23E = F - max(a2, a3), h1_23E = min(a2, a3);
        uint32_t pL0 = pflags & 1u, pR0 = (pflags >> 1) & 1u;
        eval_u(0, a01 + a23, min(h0E, h0_23E), min(h1E, h1_23E), pL0, pR0);
        eval_u(2, a01 - a23, min(h0E, h1_23E), min(h1E, h0_23E),
               pL0 ^ ((pflags >> 10) & 1u) ^ ((pflags >> 11) & 1u),
               pR0 ^ ((pflags >> 14) & 1u) ^ ((pflags >> 15) & 1u));
    }
    {
        int d01 = a0 - a1, d23 = a2 - a3;
        int h0O = min(F - a0, a1), h1O = min(a0, F - a1);
        int h0_23O = min(F - a2, a3), h1_23O = min(a2, F - a3);
        uint32_t pL0 = pflags & 1u, pR0 = (pflags >> 1) & 1u;
        eval_u(1, d01 + d23, min(h0O, h0_23O), min(h1O, h1_23O),
               pL0 ^ ((pflags >> 9) & 1u) ^ ((pflags >> 11) & 1u),
               pR0 ^ ((pflags >> 13) & 1u) ^ ((pflags >> 15) & 1u));
        eval_u(3, d01 - d23, min(h0O, h1_23O), min(h1O, h0_23O),
               pL0 ^ ((pflags >> 9) & 1u) ^ ((pflags >> 10) & 1u),
               pR0 ^ ((pflags >> 13) & 1u) ^ ((pflags >> 14) & 1u));
    }
    uint32_t k6 = (uint32_t)(best_key & 63);
    return ((k6 >> 1) & 0x1Cu) | (k6 & 3u);
}

__device__ __forceinline__ uint32_t bw16_cw16_from_id(uint32_t cid) {
    uint32_t bu = (cid >> 3) & 3u;
    uint32_t xs = (cid >> 2) & 1u;
    uint32_t s0 = (cid >> 1) & 1u;
    uint32_t s2 = cid & 1u;
    uint32_t s1 = s0 ^ xs, s3 = s2 ^ xs;
    constexpr uint32_t BASE_U_MASKS = 0x6CA0u;
    uint32_t u4 = (BASE_U_MASKS >> (bu << 2)) & 0xFu;
    return (s0 ? (u4 ^ 0xFu) : u4)
         | ((s1 ? (u4 ^ 0xFu) : u4) << 4)
         | ((s2 ? (u4 ^ 0xFu) : u4) << 8)
         | ((s3 ? (u4 ^ 0xFu) : u4) << 12);
}

template <int SHIFT>
__device__ __forceinline__ float bw16_dot_m1_v5(
    const uint32_t d0_pk[4], uint32_t pn_all, uint32_t best_cid,
    const float* sq, float acc)
{
    constexpr int F = 1 << SHIFT;
    constexpr int STEP = 1 << (SHIFT + 1);
    uint32_t cw16 = bw16_cw16_from_id(best_cid);
    int par = __popc((pn_all & 0xFFFFu) ^ (cw16 & (pn_all >> 16))) & 1;
    int best_j_key = -1;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        uint32_t dpk = d0_pk[q];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int i = (q << 2) | j;
            int d0 = (int)(int8_t)((dpk >> (j << 3)) & 0xFFu);
            int rw = (cw16 & (1u << i)) ? (d0 + ((d0 < 0) ? F : -F)) : d0;
            int ad = rw < 0 ? -rw : rw;
            int neg = (int)((uint32_t)rw >> 31);
            best_j_key = max(best_j_key, (ad << 5) | ((15 - i) << 1) | neg);
            acc = fmaf((float)rw, sq[i], acc);
        }
    }
    if (par) {
        int bj = 15 - ((best_j_key >> 1) & 15);
        int best_step = (best_j_key & 1) ? STEP : -STEP;
        acc = fmaf((float)best_step, sq[bj], acc);
    }
    return acc;
}

template <int SHIFT>
__device__ __forceinline__ void bw16_reconstruct_rw_v5(
    const uint32_t d0_pk[4], uint32_t pn_all, uint32_t best_cid, int rw_out[16])
{
    constexpr int F = 1 << SHIFT;
    constexpr int STEP = 1 << (SHIFT + 1);
    uint32_t cw16 = bw16_cw16_from_id(best_cid);
    int par = __popc((pn_all & 0xFFFFu) ^ (cw16 & (pn_all >> 16))) & 1;
    int best_j_key = -1;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        uint32_t dpk = d0_pk[q];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int i = (q << 2) | j;
            int d0 = (int)(int8_t)((dpk >> (j << 3)) & 0xFFu);
            int rw = (cw16 & (1u << i)) ? (d0 + ((d0 < 0) ? F : -F)) : d0;
            rw_out[i] = rw;
            int ad = rw < 0 ? -rw : rw;
            best_j_key = max(best_j_key, (ad << 4) | (15 - i));
        }
    }
    if (par) {
        int bj = 15 - (best_j_key & 15);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i == bj) {
                int rw = rw_out[i];
                rw_out[i] = rw + ((rw >= 0) ? -STEP : STEP);
            }
        }
    }
}

// Variant BW16-2A (M=1): Hadamard-Tropical + Lazy u32x4 Quarter Streaming
#define DEFINE_BW16_V5_LIN_U4(NAME, K, HALF, ...) \
extern "C" __global__ __launch_bounds__(256, 4) void NAME(const uint32_t* __restrict__ packed, const float* __restrict__ q, float* __restrict__ out, int ng, int D) { \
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
    constexpr int BW4 = BW >> 2; \
    constexpr int SHIFT = (HALF) ? ((K) + 1) : (K); \
    const int nb = D >> 4; \
    const u32x4* base4 = (const u32x4*)packed + (size_t)g * (size_t)nb * BW4; \
    float acc = 0.0f; \
    for (int m = 0; m < nb; ++m) { \
        const u32x4* ptr4 = base4 + (size_t)m * BW4; \
        uint32_t d0_pk[4], qA[4], L_sum[4], L_mm[4]; \
        uint32_t pn_all = 0u; \
        __VA_ARGS__ \
        acc = bw16_dot_m1_v5<SHIFT>(d0_pk, pn_all, best_cid, sq_bw + (m << 4), acc); \
    } \
    out[tid] = acc; \
}
DEFINE_BW16_V5_LIN_U4(kernel_bw16_v5_lin_u4_k2_h1, 2, 1, __BW16_STREAM_U4_25__)
DEFINE_BW16_V5_LIN_U4(kernel_bw16_v5_lin_u4_k3_h0, 3, 0, __BW16_STREAM_U4_30__)
DEFINE_BW16_V5_LIN_U4(kernel_bw16_v5_lin_u4_k3_h1, 3, 1, __BW16_STREAM_U4_35__)

// Variant BW16-2B (M=1): Hadamard-Tropical + Coalesced 2-Block LDG.128/LDS.128 SMEM Staging
#define DEFINE_BW16_V5_LIN_SMEM2(NAME, K, HALF, ...) \
extern "C" __global__ __launch_bounds__(256, 4) void NAME(const uint32_t* __restrict__ packed, const float* __restrict__ q, float* __restrict__ out, int ng, int D) { \
    extern __shared__ float sq_bws[]; \
    constexpr int BW = (HALF) ? (16*(K)+8) : (16*(K)); \
    constexpr int BW4 = BW >> 2; \
    constexpr int SHIFT = (HALF) ? ((K) + 1) : (K); \
    if constexpr (!(HALF)) { \
        for (int i = threadIdx.x; i < D; i += blockDim.x) sq_bws[i] = q[i]; \
    } else { \
        for (int p = threadIdx.x; p < (D >> 1); p += blockDim.x) { \
            float q0 = q[2*p], q1 = q[2*p+1]; \
            sq_bws[2*p] = 0.5f * (q0 + q1); sq_bws[2*p+1] = 0.5f * (q1 - q0); \
        } \
    } \
    __shared__ __align__(16) uint32_t s_pk[8][BW * 2]; \
    __syncthreads(); \
    int tid = blockIdx.x * blockDim.x + threadIdx.x, g = tid >> 5, lane = tid & 31, wid = threadIdx.x >> 5; \
    if (g >= ng) return; \
    const int nb = D >> 4; \
    const u32x4* base4 = (const u32x4*)packed + (size_t)g * (size_t)nb * BW4; \
    u32x4* ws4 = (u32x4*)s_pk[wid]; \
    float acc = 0.0f; \
    for (int m = 0; m < nb; m += 2) { \
        const u32x4* ptr4 = base4 + (size_t)m * BW4; \
        if (lane < (BW4 << 1)) ws4[lane] = ptr4[lane]; \
        __syncwarp(); \
        _Pragma("unroll 1") for (int b = 0; b < 2; ++b) { \
            const u32x4* sp4 = ws4 + b * BW4; \
            uint32_t d0_pk[4], qA[4], L_sum[4], L_mm[4]; \
            uint32_t pn_all = 0u; \
            __VA_ARGS__ \
            acc = bw16_dot_m1_v5<SHIFT>(d0_pk, pn_all, best_cid, sq_bws + ((m + b) << 4), acc); \
        } \
        __syncwarp(); \
    } \
    out[tid] = acc; \
}
DEFINE_BW16_V5_LIN_SMEM2(kernel_bw16_v5_lin_smem2_k2_h1, 2, 1, __BW16_STREAM_SM_25__)
DEFINE_BW16_V5_LIN_SMEM2(kernel_bw16_v5_lin_smem2_k3_h0, 3, 0, __BW16_STREAM_SM_30__)
DEFINE_BW16_V5_LIN_SMEM2(kernel_bw16_v5_lin_smem2_k3_h1, 3, 1, __BW16_STREAM_SM_35__)

// BW16 V5 Batched Register-Tiled FP32 FMA (M in {4, 8}), blockDim.x = 256, 0 dynamic SMEM!
#define DEFINE_BW16_V5_FP32_BATCH(NAME, M, K, HALF, ...) \
extern "C" __global__ void NAME(const uint32_t* __restrict__ packed, const float* __restrict__ Q, float* __restrict__ out, int ng, int D) { \
    constexpr int BW = (HALF) ? (16*(K)+8) : (16*(K)); \
    constexpr int BW4 = BW >> 2; \
    constexpr int SHIFT = (HALF) ? ((K) + 1) : (K); \
    __shared__ float sQ[M][32]; \
    __shared__ __align__(16) uint32_t s_pk[8][BW * 2]; \
    int tid_blk = threadIdx.x, wid = tid_blk >> 5, lane = tid_blk & 31; \
    int g = blockIdx.x * 8 + wid; \
    int vec_id = g * 32 + lane; \
    const int nb = D >> 4; \
    const u32x4* base4 = (const u32x4*)packed + (size_t)min(g, ng - 1) * (size_t)nb * BW4; \
    u32x4* ws4 = (u32x4*)s_pk[wid]; \
    float acc[M]; \
    _Pragma("unroll") for (int qm = 0; qm < M; ++qm) acc[qm] = 0.0f; \
    for (int m = 0; m < nb; m += 2) { \
        int d0_k = m << 4; \
        for (int idx = tid_blk; idx < (M) * 16; idx += 256) { \
            int qm = idx >> 4, p = idx & 15; \
            f32x2 qp = *(const f32x2*)(Q + (size_t)qm * D + d0_k + (p << 1)); \
            if constexpr (!(HALF)) { \
                sQ[qm][2*p] = qp.x; sQ[qm][2*p+1] = qp.y; \
            } else { \
                sQ[qm][2*p] = 0.5f * (qp.x + qp.y); sQ[qm][2*p+1] = 0.5f * (qp.y - qp.x); \
            } \
        } \
        __syncthreads(); \
        if (g < ng) { \
            const u32x4* ptr4 = base4 + (size_t)m * BW4; \
            if (lane < (BW4 << 1)) ws4[lane] = ptr4[lane]; \
            __syncwarp(); \
            _Pragma("unroll 1") for (int b = 0; b < 2; ++b) { \
                const u32x4* sp4 = ws4 + b * BW4; \
                uint32_t d0_pk[4], qA[4], L_sum[4], L_mm[4]; \
                uint32_t pn_all = 0u; \
                __VA_ARGS__ \
                int rw[16]; \
                bw16_reconstruct_rw_v5<SHIFT>(d0_pk, pn_all, best_cid, rw); \
                int qo = b << 4; \
                _Pragma("unroll") for (int qm = 0; qm < M; ++qm) { \
                    float a_m = acc[qm]; \
                    _Pragma("unroll") for (int i = 0; i < 16; ++i) a_m = fmaf((float)rw[i], sQ[qm][qo + i], a_m); \
                    acc[qm] = a_m; \
                } \
            } \
        } \
        __syncthreads(); \
    } \
    if (g < ng) { \
        f32x4* out4 = (f32x4*)(out + (size_t)vec_id * (M)); \
        out4[0] = {acc[0], acc[1], acc[2], acc[3]}; \
        if constexpr ((M) == 8) out4[1] = {acc[4], acc[5], acc[6], acc[7]}; \
    } \
}
DEFINE_BW16_V5_FP32_BATCH(kernel_bw16_v5_m4_k2_h1, 4, 2, 1, __BW16_STREAM_SM_25__)
DEFINE_BW16_V5_FP32_BATCH(kernel_bw16_v5_m4_k3_h0, 4, 3, 0, __BW16_STREAM_SM_30__)
DEFINE_BW16_V5_FP32_BATCH(kernel_bw16_v5_m4_k3_h1, 4, 3, 1, __BW16_STREAM_SM_35__)
DEFINE_BW16_V5_FP32_BATCH(kernel_bw16_v5_m8_k2_h1, 8, 2, 1, __BW16_STREAM_SM_25__)
DEFINE_BW16_V5_FP32_BATCH(kernel_bw16_v5_m8_k3_h0, 8, 3, 0, __BW16_STREAM_SM_30__)
DEFINE_BW16_V5_FP32_BATCH(kernel_bw16_v5_m8_k3_h1, 8, 3, 1, __BW16_STREAM_SM_35__)

// BW16 V5 Batched FP16 Tensor Core MMA (M in {16, 32, 64}), blockDim.x = 128 (4 warps/CTA)
// 1 BW16 block = 16 dims = exact k=16 MMA step! 2 blocks = 32 dims per __syncthreads()!
#define DEFINE_BW16_V5_MMA(NAME, M, K, HALF, ...) \
extern "C" __global__ void NAME(const uint32_t* __restrict__ packed, const float* __restrict__ Q, float* __restrict__ out, int ng, int D) { \
    constexpr int BW = (HALF) ? (16*(K)+8) : (16*(K)); \
    constexpr int BW4 = BW >> 2; \
    constexpr int SHIFT = (HALF) ? ((K) + 1) : (K); \
    constexpr int NT = (M) / 8; \
    __shared__ uint32_t s_Q[2][M][8]; \
    __shared__ uint32_t s_A[4][32][8]; \
    __shared__ __align__(16) uint32_t s_pk[4][BW * 2]; \
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31; \
    int grp = blockIdx.x * 4 + wid; \
    int cta_row = grp * 32; \
    const int nb = D >> 4; \
    const u32x4* base4 = (const u32x4*)packed + (size_t)min(grp, ng - 1) * (size_t)nb * BW4; \
    u32x4* ws4 = (u32x4*)s_pk[wid]; \
    float c0[2][NT], c1[2][NT], c2[2][NT], c3[2][NT]; \
    _Pragma("unroll") for (int mt = 0; mt < 2; ++mt) { \
        _Pragma("unroll") for (int nt = 0; nt < NT; ++nt) { c0[mt][nt] = 0.f; c1[mt][nt] = 0.f; c2[mt][nt] = 0.f; c3[mt][nt] = 0.f; } \
    } \
    int g = lane >> 2, t = lane & 3; \
    for (int m = 0; m < nb; m += 2) { \
        int k0 = m << 4; \
        for (int idx = tid; idx < (M) * 16; idx += 128) { \
            int qm = idx >> 4, p = idx & 15; \
            int ks = p >> 3, kp = p & 7; \
            f32x2 qp = *(const f32x2*)(Q + (size_t)qm * D + k0 + (p << 1)); \
            float q_a = (HALF) ? (0.5f * (qp.x + qp.y)) : qp.x; \
            float q_b = (HALF) ? (0.5f * (qp.y - qp.x)) : qp.y; \
            s_Q[ks][qm][swiz_q(qm, kp)] = pack_f16x2(q_a, q_b); \
        } \
        __syncthreads(); \
        if (grp < ng) { \
            const u32x4* ptr4 = base4 + (size_t)m * BW4; \
            if (lane < (BW4 << 1)) ws4[lane] = ptr4[lane]; \
            __syncwarp(); \
            _Pragma("unroll 1") for (int ks = 0; ks < 2; ++ks) { \
                const u32x4* sp4 = ws4 + ks * BW4; \
                uint32_t d0_pk[4], qA[4], L_sum[4], L_mm[4]; \
                uint32_t pn_all = 0u; \
                __VA_ARGS__ \
                int rw[16]; \
                bw16_reconstruct_rw_v5<SHIFT>(d0_pk, pn_all, best_cid, rw); \
                _Pragma("unroll") for (int kp = 0; kp < 8; ++kp) { \
                    s_A[wid][lane][swiz_a(lane, kp)] = pack_f16x2((float)rw[2*kp], (float)rw[2*kp+1]); \
                } \
                __syncwarp(); \
                uint32_t a0_0 = s_A[wid][g][swiz_a(g, t)]; \
                uint32_t a1_0 = s_A[wid][g + 8][swiz_a(g + 8, t)]; \
                uint32_t a2_0 = s_A[wid][g][swiz_a(g, t + 4)]; \
                uint32_t a3_0 = s_A[wid][g + 8][swiz_a(g + 8, t + 4)]; \
                uint32_t a0_1 = s_A[wid][16 + g][swiz_a(16 + g, t)]; \
                uint32_t a1_1 = s_A[wid][24 + g][swiz_a(24 + g, t)]; \
                uint32_t a2_1 = s_A[wid][16 + g][swiz_a(16 + g, t + 4)]; \
                uint32_t a3_1 = s_A[wid][24 + g][swiz_a(24 + g, t + 4)]; \
                _Pragma("unroll") for (int nt = 0; nt < NT; ++nt) { \
                    int qm = (nt << 3) + g; \
                    uint32_t b0 = s_Q[ks][qm][swiz_q(qm, t)]; \
                    uint32_t b1 = s_Q[ks][qm][swiz_q(qm, t + 4)]; \
                    mma_m16n8k16_f32_f16(c0[0][nt], c1[0][nt], c2[0][nt], c3[0][nt], a0_0, a1_0, a2_0, a3_0, b0, b1, c0[0][nt], c1[0][nt], c2[0][nt], c3[0][nt]); \
                    mma_m16n8k16_f32_f16(c0[1][nt], c1[1][nt], c2[1][nt], c3[1][nt], a0_1, a1_1, a2_1, a3_1, b0, b1, c0[1][nt], c1[1][nt], c2[1][nt], c3[1][nt]); \
                } \
                __syncwarp(); \
            } \
        } \
        __syncthreads(); \
    } \
    if (grp < ng) { \
        _Pragma("unroll") for (int mt = 0; mt < 2; ++mt) { \
            int r0 = cta_row + mt * 16 + g, r1 = r0 + 8; \
            _Pragma("unroll") for (int nt = 0; nt < NT; ++nt) { \
                int col = (nt << 3) + (t << 1); \
                *(f32x2*)(out + (size_t)r0 * (M) + col) = {c0[mt][nt], c1[mt][nt]}; \
                *(f32x2*)(out + (size_t)r1 * (M) + col) = {c2[mt][nt], c3[mt][nt]}; \
            } \
        } \
    } \
}
DEFINE_BW16_V5_MMA(kernel_bw16_v5_mma_m16_k2_h1, 16, 2, 1, __BW16_STREAM_SM_25__)
DEFINE_BW16_V5_MMA(kernel_bw16_v5_mma_m16_k3_h0, 16, 3, 0, __BW16_STREAM_SM_30__)
DEFINE_BW16_V5_MMA(kernel_bw16_v5_mma_m16_k3_h1, 16, 3, 1, __BW16_STREAM_SM_35__)
DEFINE_BW16_V5_MMA(kernel_bw16_v5_mma_m32_k2_h1, 32, 2, 1, __BW16_STREAM_SM_25__)
DEFINE_BW16_V5_MMA(kernel_bw16_v5_mma_m32_k3_h0, 32, 3, 0, __BW16_STREAM_SM_30__)
DEFINE_BW16_V5_MMA(kernel_bw16_v5_mma_m32_k3_h1, 32, 3, 1, __BW16_STREAM_SM_35__)
DEFINE_BW16_V5_MMA(kernel_bw16_v5_mma_m64_k2_h1, 64, 2, 1, __BW16_STREAM_SM_25__)
DEFINE_BW16_V5_MMA(kernel_bw16_v5_mma_m64_k3_h0, 64, 3, 0, __BW16_STREAM_SM_30__)
DEFINE_BW16_V5_MMA(kernel_bw16_v5_mma_m64_k3_h1, 64, 3, 1, __BW16_STREAM_SM_35__)

// ============================================================================
// 4. LEECH24 V5: FUSED PAIR-CSE H_L24 MOD-64 + TOP-8 CACHE (g0..g7) +
//    SLIM (<=80 REGS, 6 CTAs/SM) vs REG SHOOTOUT + M=4,8 FP32 + M=16,32,64 MMA!
// ============================================================================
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

template <int K>
__device__ __forceinline__ int eval_leech_cw_scalar_v5(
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

// Leech24 V5 Exact Solver (SLIM=1 eliminates ut[24],pn[24] -> <=80 regs, 6 CTAs/SM! SLIM=0 caches ut[24],pn[24] in regs).
// Both use top-8 global cache (g0..g7) to slash B=3.0 warp rescan rate!
template <int K, int SLIM>
__device__ __forceinline__ void q_leech24_thread1_solve_v5(
    const uint32_t s_Y[6][128], uint32_t s_col[24][128], int tid, int& out_win_id, int& out_win_tz)
{
    constexpr uint32_t INF_K = 0x7FFFFFFFu;
    uint32_t g0 = INF_K, g1 = INF_K, g2 = INF_K, g3 = INF_K;
    uint32_t g4 = INF_K, g5 = INF_K, g6 = INF_K, g7 = INF_K;
    uint32_t lim_h0p0 = 0u, lim_h0p1 = 0u, lim_h1p0 = 0u, lim_h1p1 = 0u;

    auto ins_g8 = [&](uint32_t v) {
        uint32_t t;
        t = min(g7, v); g7 = max(g6, t);
        t = min(g6, t); g6 = max(g5, t);
        t = min(g5, t); g5 = max(g4, t);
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
            uint32_t p_bit31 = (uint32_t)p << 31;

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

            if constexpr (SLIM) {
                auto load_up = [&](int idx, uint32_t& u_o, uint32_t& p_o) {
                    uint32_t raw = s_col[idx][tid] >> p_shift;
                    u_o = ((raw & 0x8000u) << 16) | ((raw & 0x1FFu) << 8);
                    p_o = 0x80000000u | (((raw >> 9) & 0x3Fu) << (K + 9));
                };
                auto run_blk_slim = [&](int blk,
                                        int p1_0, int p1_1, int p1_2, int p1_3,
                                        int p0_0, int p0_1, int p0_2, int p0_3,
                                        int c0_e, int c0_o, int c1_e, int c1_o,
                                        int c2_e, int c2_o, int c3_e, int c3_o) {
                    uint32_t uA, pA, uB, pB;
                    load_up(8 + 0, uA, pA); load_up(12 + p1_0, uB, pB); uint32_t bu0 = (uA + uB) | 0u, bp0 = min(pA, pB);
                    load_up(8 + 1, uA, pA); load_up(12 + p1_1, uB, pB); uint32_t bu1 = (uA + uB) | 1u, bp1 = min(pA, pB);
                    load_up(8 + 2, uA, pA); load_up(12 + p1_2, uB, pB); uint32_t bu2 = (uA + uB) | 2u, bp2 = min(pA, pB);
                    load_up(8 + 3, uA, pA); load_up(12 + p1_3, uB, pB); uint32_t bu3 = (uA + uB) | 3u, bp3 = min(pA, pB);

                    load_up(16 + c0_e, uA, pA); load_up(20 + c0_o, uB, pB); uint32_t cu0 = uA + uB, cp0 = min(pA, pB);
                    load_up(16 + c1_e, uA, pA); load_up(20 + c1_o, uB, pB); uint32_t cu1 = uA + uB, cp1 = min(pA, pB);
                    load_up(16 + c2_e, uA, pA); load_up(20 + c2_o, uB, pB); uint32_t cu2 = uA + uB, cp2 = min(pA, pB);
                    load_up(16 + c3_e, uA, pA); load_up(20 + c3_o, uB, pB); uint32_t cu3 = uA + uB, cp3 = min(pA, pB);

                    uint32_t w_base = sec_base | (uint32_t)(blk << 4);
                    uint32_t au, ap;

                    load_up(0, uA, pA); load_up(4 + p0_0, uB, pB);
                    au = ((uA ^ p_bit31) + uB) | (w_base | 0u); ap = min(pA, pB);
                    eval_w(au, ap, bu0, bp0, cu0, cp0); eval_w(au, ap, bu1, bp1, cu2, cp2);
                    eval_w(au, ap, bu2, bp2, cu3, cp3); eval_w(au, ap, bu3, bp3, cu1, cp1);

                    load_up(1, uA, pA); load_up(4 + p0_1, uB, pB);
                    au = ((uA ^ p_bit31) + uB) | (w_base | 4u); ap = min(pA, pB);
                    eval_w(au, ap, bu0, bp0, cu1, cp1); eval_w(au, ap, bu1, bp1, cu3, cp3);
                    eval_w(au, ap, bu2, bp2, cu2, cp2); eval_w(au, ap, bu3, bp3, cu0, cp0);

                    load_up(2, uA, pA); load_up(4 + p0_2, uB, pB);
                    au = ((uA ^ p_bit31) + uB) | (w_base | 8u); ap = min(pA, pB);
                    eval_w(au, ap, bu0, bp0, cu2, cp2); eval_w(au, ap, bu1, bp1, cu0, cp0);
                    eval_w(au, ap, bu2, bp2, cu1, cp1); eval_w(au, ap, bu3, bp3, cu3, cp3);

                    load_up(3, uA, pA); load_up(4 + p0_3, uB, pB);
                    au = ((uA ^ p_bit31) + uB) | (w_base | 12u); ap = min(pA, pB);
                    eval_w(au, ap, bu0, bp0, cu3, cp3); eval_w(au, ap, bu1, bp1, cu1, cp1);
                    eval_w(au, ap, bu2, bp2, cu0, cp0); eval_w(au, ap, bu3, bp3, cu2, cp2);
                };
                run_blk_slim(0, 0,2,3,1, 0,3,1,2, 0,0, 1,3, 2,1, 3,2);
                run_blk_slim(1, 2,0,1,3, 1,2,0,3, 1,2, 0,1, 3,3, 2,0);
                ins_g8(b0); ins_g8(b1); lim_lo = b1 >> 8;

                b0 = INF_K; b1 = INF_K;
                run_blk_slim(2, 3,1,0,2, 2,1,3,0, 2,3, 3,0, 0,2, 1,1);
                run_blk_slim(3, 1,3,2,0, 3,0,2,1, 3,1, 2,2, 1,0, 0,3);
                ins_g8(b0); ins_g8(b1); lim_hi = b1 >> 8;
            } else {
                uint32_t ut[24], pn[24];
                #pragma unroll
                for (int i = 0; i < 24; ++i) {
                    uint32_t raw = s_col[i][tid] >> p_shift;
                    ut[i] = ((raw & 0x8000u) << 16) | ((raw & 0x1FFu) << 8);
                    pn[i] = 0x80000000u | (((raw >> 9) & 0x3Fu) << (K + 9));
                }
                ut[0] ^= p_bit31; ut[1] ^= p_bit31; ut[2] ^= p_bit31; ut[3] ^= p_bit31;

                auto run_blk = [&](int blk,
                                   int p1_0, int p1_1, int p1_2, int p1_3,
                                   int p0_0, int p0_1, int p0_2, int p0_3,
                                   int c0_e, int c0_o, int c1_e, int c1_o,
                                   int c2_e, int c2_o, int c3_e, int c3_o) {
                    uint32_t bu0 = (ut[8+0] + ut[12+p1_0]) | 0u, bp0 = min(pn[8+0], pn[12+p1_0]);
                    uint32_t bu1 = (ut[8+1] + ut[12+p1_1]) | 1u, bp1 = min(pn[8+1], pn[12+p1_1]);
                    uint32_t bu2 = (ut[8+2] + ut[12+p1_2]) | 2u, bp2 = min(pn[8+2], pn[12+p1_2]);
                    uint32_t bu3 = (ut[8+3] + ut[12+p1_3]) | 3u, bp3 = min(pn[8+3], pn[12+p1_3]);

                    uint32_t cu0 = ut[16+c0_e] + ut[20+c0_o], cp0 = min(pn[16+c0_e], pn[20+c0_o]);
                    uint32_t cu1 = ut[16+c1_e] + ut[20+c1_o], cp1 = min(pn[16+c1_e], pn[20+c1_o]);
                    uint32_t cu2 = ut[16+c2_e] + ut[20+c2_o], cp2 = min(pn[16+c2_e], pn[20+c2_o]);
                    uint32_t cu3 = ut[16+c3_e] + ut[20+c3_o], cp3 = min(pn[16+c3_e], pn[20+c3_o]);

                    uint32_t w_base = sec_base | (uint32_t)(blk << 4);
                    uint32_t au, ap;

                    au = (ut[0] + ut[4+p0_0]) | (w_base | 0u);  ap = min(pn[0], pn[4+p0_0]);
                    eval_w(au, ap, bu0, bp0, cu0, cp0); eval_w(au, ap, bu1, bp1, cu2, cp2);
                    eval_w(au, ap, bu2, bp2, cu3, cp3); eval_w(au, ap, bu3, bp3, cu1, cp1);

                    au = (ut[1] + ut[4+p0_1]) | (w_base | 4u);  ap = min(pn[1], pn[4+p0_1]);
                    eval_w(au, ap, bu0, bp0, cu1, cp1); eval_w(au, ap, bu1, bp1, cu3, cp3);
                    eval_w(au, ap, bu2, bp2, cu2, cp2); eval_w(au, ap, bu3, bp3, cu0, cp0);

                    au = (ut[2] + ut[4+p0_2]) | (w_base | 8u);  ap = min(pn[2], pn[4+p0_2]);
                    eval_w(au, ap, bu0, bp0, cu2, cp2); eval_w(au, ap, bu1, bp1, cu0, cp0);
                    eval_w(au, ap, bu2, bp2, cu1, cp1); eval_w(au, ap, bu3, bp3, cu3, cp3);

                    au = (ut[3] + ut[4+p0_3]) | (w_base | 12u); ap = min(pn[3], pn[4+p0_3]);
                    eval_w(au, ap, bu0, bp0, cu3, cp3); eval_w(au, ap, bu1, bp1, cu1, cp1);
                    eval_w(au, ap, bu2, bp2, cu0, cp0); eval_w(au, ap, bu3, bp3, cu2, cp2);
                };
                run_blk(0, 0,2,3,1, 0,3,1,2, 0,0, 1,3, 2,1, 3,2);
                run_blk(1, 2,0,1,3, 1,2,0,3, 1,2, 0,1, 3,3, 2,0);
                ins_g8(b0); ins_g8(b1); lim_lo = b1 >> 8;

                b0 = INF_K; b1 = INF_K;
                run_blk(2, 3,1,0,2, 2,1,3,0, 2,3, 3,0, 0,2, 1,1);
                run_blk(3, 1,3,2,0, 3,0,2,1, 3,1, 2,2, 1,0, 0,3);
                ins_g8(b0); ins_g8(b1); lim_hi = b1 >> 8;
            }

            uint32_t lim_pk = lim_lo | (lim_hi << 16);
            if (h == 0) { if (p == 0) lim_h0p0 = lim_pk; else lim_h0p1 = lim_pk; }
            else        { if (p == 0) lim_h1p0 = lim_pk; else lim_h1p1 = lim_pk; }
        }
    }

    int best_valid = 0x7FFFFFFF;
    int win_id = 0, win_tz = 0;
    #pragma unroll 1
    for (int iter = 0; iter < 8; ++iter) {
        uint32_t cand = (iter < 4)
            ? ((iter == 0) ? g0 : ((iter == 1) ? g1 : ((iter == 2) ? g2 : g3)))
            : ((iter == 4) ? g4 : ((iter == 5) ? g5 : ((iter == 6) ? g6 : g7)));
        bool active = ((int)((cand >> 8) << 1) < best_valid);
        if (!__any_sync(0xFFFFFFFFu, active)) break;
        if (active) {
            int cid = (int)(cand & 0xFFu);
            int tz = 0;
            int d_ex = eval_leech_cw_scalar_v5<K>(cid >> 7, (cid >> 6) & 1, cid & 63, s_Y, tid, tz);
            if (d_ex < best_valid) { best_valid = d_ex; win_id = cid; win_tz = tz; }
        }
    }

    uint32_t g7_lim = g7 >> 8;
    #pragma unroll 1
    for (int hh = 0; hh < 2; ++hh) {
        int h = 1 - hh;
        uint32_t l_p0 = (h == 1) ? lim_h1p0 : lim_h0p0;
        uint32_t l_p1 = (h == 1) ? lim_h1p1 : lim_h0p1;
        uint32_t h_lim = min(g7_lim, min(min(l_p0 & 0xFFFFu, l_p0 >> 16), min(l_p1 & 0xFFFFu, l_p1 >> 16)));
        bool need_h = (best_valid > (int)(h_lim << 1));
        if (!__any_sync(0xFFFFFFFFu, need_h)) continue;
        if (h == 0 && need_h) l24_t1_build_cols_both<K>(0, s_Y, s_col, tid);
        #pragma unroll 1
        for (int seg = 0; seg < 4; ++seg) {
            int p = seg >> 1;
            int wi_base = (seg & 1) << 5;
            uint32_t l_pk = (p == 0) ? l_p0 : l_p1;
            uint32_t slim_raw = (seg & 1) ? (l_pk >> 16) : (l_pk & 0xFFFFu);
            uint32_t slim = min(g7_lim, slim_raw);
            bool need = (best_valid > (int)(slim << 1));
            if (__any_sync(0xFFFFFFFFu, need) && need) {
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
                        int d_ex = eval_leech_cw_scalar_v5<K>(h, p, wi, s_Y, tid, tz);
                        if (d_ex < best_valid) { best_valid = d_ex; win_id = sec_base + wi; win_tz = tz; }
                    }
                }
            }
        }
    }

    out_win_id = win_id;
    out_win_tz = win_tz;
}

template <int K, int HALF>
__device__ __forceinline__ void l24_unpack_v5_to_packed_smem(
    int wid, int lane, int tid, const uint32_t* __restrict__ ptr, uint32_t s_col[24][128], uint32_t s_Y[6][128])
{
    constexpr int BW = HALF ? (24 * K + 12) : (24 * K);
    const int wbase = wid << 5;
    s_col[0][wbase | lane] = ptr[lane];
    if (lane + 32 < BW) s_col[1][wbase | lane] = ptr[lane + 32];
    if (lane + 64 < BW) s_col[2][wbase | lane] = ptr[lane + 64];
    __syncwarp();
    int r[24];
    if constexpr (HALF && K == 2) {
        __L24_UNPACK_25__
    } else if constexpr (!HALF) {
        __L24_UNPACK_30__
    } else {
        __L24_UNPACK_35__
    }
    mul_L24_v5_to_packed_smem<HALF>(r, s_Y, tid);
    __syncwarp();
}

template <int K>
__device__ __forceinline__ void l24_reconstruct_col4_v5(
    uint32_t w4, int wh, int wp, int s, int tb, int zf,
    int& r0, int& r1, int& r2, int& r3)
{
    constexpr int F = 1 << K;
    constexpr int HALF_S = 1 << (K + 1);
    constexpr int STEP = 1 << (K + 2);
    uint8_t mask = C_MOG_MASK16[(wp << 3) | (s << 1) | tb];
    auto rec_row = [&](int yi, int bit, int& rem_o, int& ar_o) {
        int w = yi - (wh + (bit << 1)) * F;
        int z = (w + HALF_S) >> (K + 2);
        int rem = w - (z << (K + 2));
        rem_o = rem;
        ar_o = rem < 0 ? -rem : rem;
    };
    int a0, a1, a2, a3;
    rec_row((int)(w4 & 0xFFu),         (mask >> 0) & 1, r0, a0);
    rec_row((int)((w4 >> 8) & 0xFFu),  (mask >> 1) & 1, r1, a1);
    rec_row((int)((w4 >> 16) & 0xFFu), (mask >> 2) & 1, r2, a2);
    rec_row((int)(w4 >> 24),           (mask >> 3) & 1, r3, a3);
    if (zf) {
        int br = 0, mar = a0;
        if (a1 > mar) { mar = a1; br = 1; }
        if (a2 > mar) { mar = a2; br = 2; }
        if (a3 > mar) { mar = a3; br = 3; }
        if (br == 0) r0 += (r0 >= 0) ? -STEP : STEP;
        else if (br == 1) r1 += (r1 >= 0) ? -STEP : STEP;
        else if (br == 2) r2 += (r2 >= 0) ? -STEP : STEP;
        else r3 += (r3 >= 0) ? -STEP : STEP;
    }
}

// Leech24 V5 M=1 Kernels: SLIM (6 CTAs/SM, 0 dynamic SMEM!) vs REG (4 CTAs/SM, 0 dynamic SMEM!)
#define DEFINE_L24_V5_M1(NAME, K, HALF, SLIM, MIN_CTAS) \
extern "C" __global__ __launch_bounds__(128, MIN_CTAS) void NAME(const uint32_t* __restrict__ packed, const float* __restrict__ q, float* __restrict__ out, int ng, int D) { \
    constexpr int BW = (HALF) ? (24*(K)+12) : (24*(K)); \
    __shared__ uint32_t s_col[24][128]; \
    __shared__ uint32_t s_Y[6][128]; \
    __shared__ float s_q24[24]; \
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31; \
    int g = blockIdx.x * 4 + wid; \
    const int nb = D / 24; \
    const uint32_t* base = packed + (size_t)min(g, ng - 1) * (size_t)nb * BW; \
    float acc = 0.0f; \
    _Pragma("unroll 1") for (int m = 0; m < nb; ++m) { \
        int qo = m * 24; \
        if (tid < 12) { \
            f32x2 qp = *(const f32x2*)(q + qo + (tid << 1)); \
            if constexpr (!(HALF)) { s_q24[2*tid] = qp.x; s_q24[2*tid+1] = qp.y; } \
            else { s_q24[2*tid] = qp.x + qp.y; s_q24[2*tid+1] = qp.y - qp.x; } \
        } \
        __syncthreads(); \
        if (g < ng) { \
            int tid_m = tid; \
            asm volatile("" : "+r"(tid_m)); \
            int wid_m = tid_m >> 5, lane_m = tid_m & 31; \
            l24_unpack_v5_to_packed_smem<K, HALF>(wid_m, lane_m, tid_m, base + (size_t)m * BW, s_col, s_Y); \
            int win_id, win_tz; \
            q_leech24_thread1_solve_v5<K, SLIM>(s_Y, s_col, tid_m, win_id, win_tz); \
            int wh = win_id >> 7, wp = (win_id >> 6) & 1, wwi = win_id & 63; \
            uint16_t wpk = C_H6_WORDS_PK[wwi]; \
            _Pragma("unroll 1") for (int c = 0; c < 6; ++c) { \
                int r0, r1, r2, r3; \
                l24_reconstruct_col4_v5<K>(s_Y[c][tid_m], wh, wp, (wpk >> (c << 1)) & 3, (win_tz >> c) & 1, (win_tz >> (6 + c)) & 1, r0, r1, r2, r3); \
                int bq = c << 2; \
                acc = fmaf((float)r0, s_q24[bq + 0], acc); \
                acc = fmaf((float)r1, s_q24[bq + 1], acc); \
                acc = fmaf((float)r2, s_q24[bq + 2], acc); \
                acc = fmaf((float)r3, s_q24[bq + 3], acc); \
            } \
        } \
        __syncthreads(); \
    } \
    if (g < ng) out[(size_t)g * 32 + lane] = acc; \
}
DEFINE_L24_V5_M1(kernel_l24_v5_t1_slim_k2_h1, 2, 1, 1, 4)
DEFINE_L24_V5_M1(kernel_l24_v5_t1_slim_k3_h0, 3, 0, 1, 4)
DEFINE_L24_V5_M1(kernel_l24_v5_t1_slim_k3_h1, 3, 1, 1, 4)
DEFINE_L24_V5_M1(kernel_l24_v5_t1_reg_k2_h1,  2, 1, 0, 4)
DEFINE_L24_V5_M1(kernel_l24_v5_t1_reg_k3_h0,  3, 0, 0, 4)
DEFINE_L24_V5_M1(kernel_l24_v5_t1_reg_k3_h1,  3, 1, 0, 4)

// Leech24 V5 Batched Register-Tiled FP32 FMA (M in {4, 8}), blockDim.x = 128, 0 dynamic SMEM!
#define DEFINE_L24_V5_FP32_BATCH(NAME, M, K, HALF) \
extern "C" __global__ __launch_bounds__(128, 4) void NAME(const uint32_t* __restrict__ packed, const float* __restrict__ Q, float* __restrict__ out, int ng, int D) { \
    constexpr int BW = (HALF) ? (24*(K)+12) : (24*(K)); \
    __shared__ uint32_t s_col[24][128]; \
    __shared__ uint32_t s_Y[6][128]; \
    __shared__ float sQ[M][24]; \
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31; \
    int g = blockIdx.x * 4 + wid; \
    const int nb = D / 24; \
    const uint32_t* base = packed + (size_t)min(g, ng - 1) * (size_t)nb * BW; \
    float acc[M]; \
    _Pragma("unroll") for (int qm = 0; qm < M; ++qm) acc[qm] = 0.0f; \
    _Pragma("unroll 1") for (int m = 0; m < nb; ++m) { \
        int qo = m * 24; \
        for (int idx = tid; idx < (M) * 12; idx += 128) { \
            int qm = idx / 12, p = idx - qm * 12; \
            f32x2 qp = *(const f32x2*)(Q + (size_t)qm * D + qo + (p << 1)); \
            if constexpr (!(HALF)) { sQ[qm][2*p] = qp.x; sQ[qm][2*p+1] = qp.y; } \
            else { sQ[qm][2*p] = qp.x + qp.y; sQ[qm][2*p+1] = qp.y - qp.x; } \
        } \
        __syncthreads(); \
        if (g < ng) { \
            int tid_m = tid; \
            asm volatile("" : "+r"(tid_m)); \
            int wid_m = tid_m >> 5, lane_m = tid_m & 31; \
            l24_unpack_v5_to_packed_smem<K, HALF>(wid_m, lane_m, tid_m, base + (size_t)m * BW, s_col, s_Y); \
            int win_id, win_tz; \
            q_leech24_thread1_solve_v5<K, 1>(s_Y, s_col, tid_m, win_id, win_tz); \
            int wh = win_id >> 7, wp = (win_id >> 6) & 1, wwi = win_id & 63; \
            uint16_t wpk = C_H6_WORDS_PK[wwi]; \
            _Pragma("unroll 1") for (int c = 0; c < 6; ++c) { \
                int r0, r1, r2, r3; \
                l24_reconstruct_col4_v5<K>(s_Y[c][tid_m], wh, wp, (wpk >> (c << 1)) & 3, (win_tz >> c) & 1, (win_tz >> (6 + c)) & 1, r0, r1, r2, r3); \
                float f0 = (float)r0, f1 = (float)r1, f2 = (float)r2, f3 = (float)r3; \
                int bq = c << 2; \
                _Pragma("unroll") for (int qm = 0; qm < M; ++qm) { \
                    float a_m = acc[qm]; \
                    a_m = fmaf(f0, sQ[qm][bq + 0], a_m); \
                    a_m = fmaf(f1, sQ[qm][bq + 1], a_m); \
                    a_m = fmaf(f2, sQ[qm][bq + 2], a_m); \
                    a_m = fmaf(f3, sQ[qm][bq + 3], a_m); \
                    acc[qm] = a_m; \
                } \
            } \
        } \
        __syncthreads(); \
    } \
    if (g < ng) { \
        f32x4* out4 = (f32x4*)(out + ((size_t)g * 32 + lane) * (M)); \
        out4[0] = {acc[0], acc[1], acc[2], acc[3]}; \
        if constexpr ((M) == 8) out4[1] = {acc[4], acc[5], acc[6], acc[7]}; \
    } \
}
DEFINE_L24_V5_FP32_BATCH(kernel_l24_v5_m4_k2_h1, 4, 2, 1)
DEFINE_L24_V5_FP32_BATCH(kernel_l24_v5_m4_k3_h0, 4, 3, 0)
DEFINE_L24_V5_FP32_BATCH(kernel_l24_v5_m4_k3_h1, 4, 3, 1)
DEFINE_L24_V5_FP32_BATCH(kernel_l24_v5_m8_k2_h1, 8, 2, 1)
DEFINE_L24_V5_FP32_BATCH(kernel_l24_v5_m8_k3_h0, 8, 3, 0)
DEFINE_L24_V5_FP32_BATCH(kernel_l24_v5_m8_k3_h1, 8, 3, 1)

// Leech24 V5 Batched FP16 Tensor Core MMA (M in {16, 32, 64}), blockDim.x = 128 (4 warps/CTA)
// Dedicated s_A[4][32][8] (4 KiB): total SMEM = 25 KiB at M=64 (fits 4 CTAs/SM, 0 bank conflicts, 0 races!).
// Processes pairs of 24-dim blocks (48 dims = 3 exact k=16 MMA steps) with 4-reg half2 carry!
#define DEFINE_L24_V5_MMA(NAME, M, K, HALF, MIN_CTAS) \
extern "C" __global__ __launch_bounds__(128, MIN_CTAS) void NAME(const uint32_t* __restrict__ packed, const float* __restrict__ Q, float* __restrict__ out, int ng, int D) { \
    constexpr int BW = (HALF) ? (24*(K)+12) : (24*(K)); \
    constexpr int NT = (M) / 8; \
    __shared__ uint32_t s_col[24][128]; \
    __shared__ uint32_t s_Y[6][128]; \
    __shared__ uint32_t s_Q[3][M][8]; \
    __shared__ uint32_t s_A[4][32][8]; \
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31; \
    int grp = blockIdx.x * 4 + wid; \
    int cta_row = grp * 32; \
    const int nb = D / 24; \
    const uint32_t* base = packed + (size_t)min(grp, ng - 1) * (size_t)nb * BW; \
    float c0[2][NT], c1[2][NT], c2[2][NT], c3[2][NT]; \
    _Pragma("unroll") for (int mt = 0; mt < 2; ++mt) { \
        _Pragma("unroll") for (int nt = 0; nt < NT; ++nt) { c0[mt][nt] = 0.f; c1[mt][nt] = 0.f; c2[mt][nt] = 0.f; c3[mt][nt] = 0.f; } \
    } \
    int g = lane >> 2, t = lane & 3; \
    auto run_mma_step = [&](int ks) { \
        __syncwarp(); \
        uint32_t a0_0 = s_A[wid][g][swiz_a(g, t)]; \
        uint32_t a1_0 = s_A[wid][g + 8][swiz_a(g + 8, t)]; \
        uint32_t a2_0 = s_A[wid][g][swiz_a(g, t + 4)]; \
        uint32_t a3_0 = s_A[wid][g + 8][swiz_a(g + 8, t + 4)]; \
        uint32_t a0_1 = s_A[wid][16 + g][swiz_a(16 + g, t)]; \
        uint32_t a1_1 = s_A[wid][24 + g][swiz_a(24 + g, t)]; \
        uint32_t a2_1 = s_A[wid][16 + g][swiz_a(16 + g, t + 4)]; \
        uint32_t a3_1 = s_A[wid][24 + g][swiz_a(24 + g, t + 4)]; \
        _Pragma("unroll") for (int nt = 0; nt < NT; ++nt) { \
            int qm = (nt << 3) + g; \
            uint32_t b0 = s_Q[ks][qm][swiz_q(qm, t)]; \
            uint32_t b1 = s_Q[ks][qm][swiz_q(qm, t + 4)]; \
            mma_m16n8k16_f32_f16(c0[0][nt], c1[0][nt], c2[0][nt], c3[0][nt], a0_0, a1_0, a2_0, a3_0, b0, b1, c0[0][nt], c1[0][nt], c2[0][nt], c3[0][nt]); \
            mma_m16n8k16_f32_f16(c0[1][nt], c1[1][nt], c2[1][nt], c3[1][nt], a0_1, a1_1, a2_1, a3_1, b0, b1, c0[1][nt], c1[1][nt], c2[1][nt], c3[1][nt]); \
        } \
        __syncwarp(); \
    }; \
    _Pragma("unroll 1") for (int m = 0; m < nb; m += 2) { \
        int k0 = m * 24; \
        for (int idx = tid; idx < (M) * 24; idx += 128) { \
            int qm = idx / 24, p = idx - qm * 24; \
            int ks = p >> 3, kp = p & 7; \
            f32x2 qp = *(const f32x2*)(Q + (size_t)qm * D + k0 + (p << 1)); \
            float q_a = (HALF) ? (qp.x + qp.y) : qp.x; \
            float q_b = (HALF) ? (qp.y - qp.x) : qp.y; \
            s_Q[ks][qm][swiz_q(qm, kp)] = pack_f16x2(q_a, q_b); \
        } \
        __syncthreads(); \
        if (grp < ng) { \
            uint32_t carry0 = 0u, carry1 = 0u, carry2 = 0u, carry3 = 0u; \
            _Pragma("unroll 1") for (int sub = 0; sub < 2; ++sub) { \
                int tid_m = tid; asm volatile("" : "+r"(tid_m)); \
                int wid_m = tid_m >> 5, lane_m = tid_m & 31; \
                l24_unpack_v5_to_packed_smem<K, HALF>(wid_m, lane_m, tid_m, base + (size_t)(m + sub) * BW, s_col, s_Y); \
                int win_id, win_tz; \
                q_leech24_thread1_solve_v5<K, 1>(s_Y, s_col, tid_m, win_id, win_tz); \
                int wh = win_id >> 7, wp = (win_id >> 6) & 1, wwi = win_id & 63; \
                uint16_t wpk = C_H6_WORDS_PK[wwi]; \
                if (sub == 0) { \
                    _Pragma("unroll 1") for (int c = 0; c < 6; ++c) { \
                        int r0, r1, r2, r3; \
                        l24_reconstruct_col4_v5<K>(s_Y[c][tid_m], wh, wp, (wpk >> (c << 1)) & 3, (win_tz >> c) & 1, (win_tz >> (6 + c)) & 1, r0, r1, r2, r3); \
                        uint32_t h0 = pack_f16x2((float)r0, (float)r1); \
                        uint32_t h1 = pack_f16x2((float)r2, (float)r3); \
                        if (c < 4) { \
                            s_A[wid][lane][swiz_a(lane, (c << 1) + 0)] = h0; \
                            s_A[wid][lane][swiz_a(lane, (c << 1) + 1)] = h1; \
                        } else if (c == 4) { carry0 = h0; carry1 = h1; } \
                        else { carry2 = h0; carry3 = h1; } \
                    } \
                    run_mma_step(0); \
                } else { \
                    s_A[wid][lane][swiz_a(lane, 0)] = carry0; \
                    s_A[wid][lane][swiz_a(lane, 1)] = carry1; \
                    s_A[wid][lane][swiz_a(lane, 2)] = carry2; \
                    s_A[wid][lane][swiz_a(lane, 3)] = carry3; \
                    _Pragma("unroll 1") for (int c = 0; c < 2; ++c) { \
                        int r0, r1, r2, r3; \
                        l24_reconstruct_col4_v5<K>(s_Y[c][tid_m], wh, wp, (wpk >> (c << 1)) & 3, (win_tz >> c) & 1, (win_tz >> (6 + c)) & 1, r0, r1, r2, r3); \
                        s_A[wid][lane][swiz_a(lane, 4 + (c << 1) + 0)] = pack_f16x2((float)r0, (float)r1); \
                        s_A[wid][lane][swiz_a(lane, 4 + (c << 1) + 1)] = pack_f16x2((float)r2, (float)r3); \
                    } \
                    run_mma_step(1); \
                    _Pragma("unroll 1") for (int c = 2; c < 6; ++c) { \
                        int r0, r1, r2, r3; \
                        l24_reconstruct_col4_v5<K>(s_Y[c][tid_m], wh, wp, (wpk >> (c << 1)) & 3, (win_tz >> c) & 1, (win_tz >> (6 + c)) & 1, r0, r1, r2, r3); \
                        int k_off = (c - 2) << 1; \
                        s_A[wid][lane][swiz_a(lane, k_off + 0)] = pack_f16x2((float)r0, (float)r1); \
                        s_A[wid][lane][swiz_a(lane, k_off + 1)] = pack_f16x2((float)r2, (float)r3); \
                    } \
                    run_mma_step(2); \
                } \
            } \
        } \
        __syncthreads(); \
    } \
    if (grp < ng) { \
        _Pragma("unroll") for (int mt = 0; mt < 2; ++mt) { \
            int r0 = cta_row + mt * 16 + g, r1 = r0 + 8; \
            _Pragma("unroll") for (int nt = 0; nt < NT; ++nt) { \
                int col = (nt << 3) + (t << 1); \
                *(f32x2*)(out + (size_t)r0 * (M) + col) = {c0[mt][nt], c1[mt][nt]}; \
                *(f32x2*)(out + (size_t)r1 * (M) + col) = {c2[mt][nt], c3[mt][nt]}; \
            } \
        } \
    } \
}
DEFINE_L24_V5_MMA(kernel_l24_v5_mma_m16_k2_h1, 16, 2, 1, 3)
DEFINE_L24_V5_MMA(kernel_l24_v5_mma_m16_k3_h0, 16, 3, 0, 3)
DEFINE_L24_V5_MMA(kernel_l24_v5_mma_m16_k3_h1, 16, 3, 1, 3)
DEFINE_L24_V5_MMA(kernel_l24_v5_mma_m32_k2_h1, 32, 2, 1, 3)
DEFINE_L24_V5_MMA(kernel_l24_v5_mma_m32_k3_h0, 32, 3, 0, 3)
DEFINE_L24_V5_MMA(kernel_l24_v5_mma_m32_k3_h1, 32, 3, 1, 3)
DEFINE_L24_V5_MMA(kernel_l24_v5_mma_m64_k2_h1, 64, 2, 1, 2)
DEFINE_L24_V5_MMA(kernel_l24_v5_mma_m64_k3_h0, 64, 3, 0, 2)
DEFINE_L24_V5_MMA(kernel_l24_v5_mma_m64_k3_h1, 64, 3, 1, 2)

// ============================================================================
// 5. EXACT DECODE VERIFICATION KERNELS (E8 V5, BW16 V5, LEECH24 V5 SLIM & REG)
// ============================================================================
extern "C" __global__ void kernel_verify_e8_bw16_v5(
    const uint32_t* __restrict__ packed, int16_t* __restrict__ out_u, int ng, int lat_id, int k, int half_rate)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x, g = tid >> 5, lane = tid & 31;
    if (g >= ng) return;
    if (lat_id == 1) {
        int BW = half_rate ? (8 * k + 4) : (8 * k);
        const u32x4* ptr4 = (const u32x4*)packed + (size_t)g * (BW >> 2);
        int r[8], Y[8], d0[8], dh[8], u[8];
        bool win1; int win_j;
        if (k == 2 && half_rate) {
            __E8_U4_25__
            mul_E8_v5<1>(r, Y);
            q_e8_residual_v5<2>(Y, d0, win1, win_j);
            q_e8_finalize_u_v5<2>(d0, win1, win_j, dh);
            #pragma unroll
            for (int p = 0; p < 4; ++p) { u[2*p] = dh[2*p] - dh[2*p+1]; u[2*p+1] = dh[2*p] + dh[2*p+1]; }
        } else if (k == 3 && !half_rate) {
            __E8_U4_30__
            mul_E8_v5<0>(r, Y);
            q_e8_residual_v5<3>(Y, d0, win1, win_j);
            q_e8_finalize_u_v5<3>(d0, win1, win_j, u);
        } else {
            __E8_U4_35__
            mul_E8_v5<1>(r, Y);
            q_e8_residual_v5<3>(Y, d0, win1, win_j);
            q_e8_finalize_u_v5<3>(d0, win1, win_j, dh);
            #pragma unroll
            for (int p = 0; p < 4; ++p) { u[2*p] = dh[2*p] - dh[2*p+1]; u[2*p+1] = dh[2*p] + dh[2*p+1]; }
        }
        for (int i = 0; i < 8; ++i) out_u[tid * 8 + i] = (int16_t)u[i];
    } else {
        int BW = half_rate ? (16 * k + 8) : (16 * k);
        const u32x4* ptr4 = (const u32x4*)packed + (size_t)g * (BW >> 2);
        int rw[16], u[16];
        if (k == 2 && half_rate) {
            constexpr int SHIFT = 3;
            uint32_t d0_pk[4], qA[4], L_sum[4], L_mm[4]; uint32_t pn_all = 0u;
            __BW16_STREAM_U4_25__
            bw16_reconstruct_rw_v5<3>(d0_pk, pn_all, best_cid, rw);
            #pragma unroll
            for (int p = 0; p < 8; ++p) { u[2*p] = (rw[2*p] - rw[2*p+1]) >> 1; u[2*p+1] = (rw[2*p] + rw[2*p+1]) >> 1; }
        } else if (k == 3 && !half_rate) {
            constexpr int SHIFT = 3;
            uint32_t d0_pk[4], qA[4], L_sum[4], L_mm[4]; uint32_t pn_all = 0u;
            __BW16_STREAM_U4_30__
            bw16_reconstruct_rw_v5<3>(d0_pk, pn_all, best_cid, u);
        } else {
            constexpr int SHIFT = 4;
            uint32_t d0_pk[4], qA[4], L_sum[4], L_mm[4]; uint32_t pn_all = 0u;
            __BW16_STREAM_U4_35__
            bw16_reconstruct_rw_v5<4>(d0_pk, pn_all, best_cid, rw);
            #pragma unroll
            for (int p = 0; p < 8; ++p) { u[2*p] = (rw[2*p] - rw[2*p+1]) >> 1; u[2*p+1] = (rw[2*p] + rw[2*p+1]) >> 1; }
        }
        for (int i = 0; i < 16; ++i) out_u[tid * 16 + i] = (int16_t)u[i];
    }
}

#define DEFINE_L24_VERIFY_V5(NAME, K, HALF, SLIM) \
extern "C" __global__ void NAME(const uint32_t* __restrict__ packed, int16_t* __restrict__ out_u, int ng) { \
    constexpr int BW = (HALF) ? (24*(K)+12) : (24*(K)); \
    __shared__ uint32_t s_col[24][128]; \
    __shared__ uint32_t s_Y[6][128]; \
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31; \
    int g = blockIdx.x * 4 + wid; \
    if (g >= ng) return; \
    l24_unpack_v5_to_packed_smem<K, HALF>(wid, lane, tid, packed + (size_t)g * BW, s_col, s_Y); \
    int win_id, win_tz; \
    q_leech24_thread1_solve_v5<K, SLIM>(s_Y, s_col, tid, win_id, win_tz); \
    int wh = win_id >> 7, wp = (win_id >> 6) & 1, wwi = win_id & 63; \
    uint16_t wpk = C_H6_WORDS_PK[wwi]; \
    int16_t* dst = out_u + ((size_t)g * 32 + lane) * 24; \
    _Pragma("unroll 1") for (int c = 0; c < 6; ++c) { \
        int r0, r1, r2, r3; \
        l24_reconstruct_col4_v5<K>(s_Y[c][tid], wh, wp, (wpk >> (c << 1)) & 3, (win_tz >> c) & 1, (win_tz >> (6 + c)) & 1, r0, r1, r2, r3); \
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
DEFINE_L24_VERIFY_V5(kernel_verify_l24_v5_slim_k2_h1, 2, 1, 1)
DEFINE_L24_VERIFY_V5(kernel_verify_l24_v5_slim_k3_h0, 3, 0, 1)
DEFINE_L24_VERIFY_V5(kernel_verify_l24_v5_slim_k3_h1, 3, 1, 1)
DEFINE_L24_VERIFY_V5(kernel_verify_l24_v5_reg_k2_h1,  2, 1, 0)
DEFINE_L24_VERIFY_V5(kernel_verify_l24_v5_reg_k3_h0,  3, 0, 0)
DEFINE_L24_VERIFY_V5(kernel_verify_l24_v5_reg_k3_h1,  3, 1, 0)
"""


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    data = json.loads((repo_root / "benchmarks" / "nested_voronoi" / "lattice_constants.json").read_text(encoding="utf-8"))
    e8, bw, l24 = data["E8"], data["BW16"], data["Leech24"]

    # Group H6 into 4 disjoint 4x4 Latin-square pair blocks (identical to V3/V4)
    h6 = l24["H6_words"]
    adj: dict[tuple[str, tuple[int, ...]], set[tuple[str, tuple[int, ...]]]] = defaultdict(set)
    for w in h6:
        t = tuple(w)
        adj[("L", t[:2])].add(("R", t[4:]))
        adj[("R", t[4:])].add(("L", t[:2]))
    visited: set[tuple[str, tuple[int, ...]]] = set()
    h6_grouped: list[list[int]] = []
    for node in sorted(adj):
        if node not in visited:
            comp: set[tuple[str, tuple[int, ...]]] = set()
            st = [node]
            while st:
                u = st.pop()
                if u not in comp:
                    comp.add(u)
                    visited.add(u)
                    st.extend(adj[u] - comp)
            l_nodes = sorted(x[1] for x in comp if x[0] == "L")
            for w in h6:
                if tuple(w[:2]) in l_nodes:
                    h6_grouped.append(w)

    h6_pairs = [[w[0] * 4 + w[1], w[2] * 4 + w[3], w[4] * 4 + w[5]] for w in h6_grouped]
    h6_words_pk = [sum(w[c] << (2 * c) for c in range(6)) for w in h6_grouped]

    # Verify GF(4) Latin-square H6 block ordering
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

    e8_hd = [e8["H_S"][i][i] for i in range(8)]
    bw_hd = [bw["H_S"][i][i] for i in range(16)]
    l24_hd = [l24["H_S"][i][i] for i in range(24)]

    const_tables = "".join([
        fmt_c_arr("uint16_t", "C_H6_WORDS_PK", h6_words_pk, hex_fmt=True),
        fmt_c_arr("uint8_t", "C_MOG_MASK16", col_masks_flat),
    ])

    mul_l24_v5 = emit_mul_L24_to_packed_smem_v5(l24["G"])

    replacements = {
        "__CONST_TABLES__": const_tables.rstrip(),
        "__MUL_L24_V5_FUNC__": mul_l24_v5.rstrip(),
        "__E8_U4_25__": emit_unpack_u4(e8_hd, 2, 1, ptr_name="ptr4"),
        "__E8_U4_30__": emit_unpack_u4(e8_hd, 3, 0, ptr_name="ptr4"),
        "__E8_U4_35__": emit_unpack_u4(e8_hd, 3, 1, ptr_name="ptr4"),
        "__E8_SM_25__": emit_unpack_u4(e8_hd, 2, 1, ptr_name="sp4"),
        "__E8_SM_30__": emit_unpack_u4(e8_hd, 3, 0, ptr_name="sp4"),
        "__E8_SM_35__": emit_unpack_u4(e8_hd, 3, 1, ptr_name="sp4"),
        "__BW16_STREAM_U4_25__": emit_bw16_stream_ht_quarters(bw_hd, 2, 1, ptr_name="ptr4"),
        "__BW16_STREAM_U4_30__": emit_bw16_stream_ht_quarters(bw_hd, 3, 0, ptr_name="ptr4"),
        "__BW16_STREAM_U4_35__": emit_bw16_stream_ht_quarters(bw_hd, 3, 1, ptr_name="ptr4"),
        "__BW16_STREAM_SM_25__": emit_bw16_stream_ht_quarters(bw_hd, 2, 1, ptr_name="sp4"),
        "__BW16_STREAM_SM_30__": emit_bw16_stream_ht_quarters(bw_hd, 3, 0, ptr_name="sp4"),
        "__BW16_STREAM_SM_35__": emit_bw16_stream_ht_quarters(bw_hd, 3, 1, ptr_name="sp4"),
        "__L24_UNPACK_25__": emit_l24_unpack_compile_time(l24_hd, 2, 1),
        "__L24_UNPACK_30__": emit_l24_unpack_compile_time(l24_hd, 3, 0),
        "__L24_UNPACK_35__": emit_l24_unpack_compile_time(l24_hd, 3, 1),
    }

    cu = CUDA_V5_TEMPLATE
    for k_tag, v_val in replacements.items():
        assert k_tag in cu, f"Missing template tag {k_tag}"
        cu = cu.replace(k_tag, v_val)

    out_path = repo_root / "nested_voronoi" / "cuda" / "lattice_sm89_kernels_v5.cu"
    out_path.write_text(cu, encoding="utf-8", newline="\n")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
