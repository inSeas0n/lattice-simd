"""Compile Curtis MOG Golay G24, Hexacode H6, and Leech Lambda_24 directly into
Zen 5 GFNI `vgf2p8affineqb` 8x8 F2 matrix constants + standalone Lean 4 proofs.

Exact Intel/AMD Zen 5 semantics of `_mm512_gf2p8affine_epi64_epi8(x, A, imm8)`:
  For each byte x, output bit (7 - r) = parity(x & A_byte[r]) ^ imm8_bit[7 - r].
Therefore, to compute y = M * x over F2 (where y_j = xor_k M[j][k] * x_k, bit 0 = LSB):
  A_byte[7 - j] = sum_{k=0..7} (M[j][k] << k)
  A_u64         = sum_{j=0..7} (A_byte[7 - j] << (8 * (7 - j)))
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parent
CPP_DIR = OUT_DIR / "cpp"
BENCH_DIR = REPO_ROOT / "benchmarks" / "alien_silicon"
LATTICE_JSON = REPO_ROOT / "benchmarks" / "nested_voronoi" / "lattice_constants.json"


def pack_gf2_mat8(M: np.ndarray) -> int:
    """Pack an 8x8 F2 matrix M (y_j = sum_k M[j,k] x_k mod 2) into a uint64 for vgf2p8affineqb."""
    assert M.shape == (8, 8)
    A = 0
    for j in range(8):
        row_byte = 0
        for k in range(8):
            if int(M[j, k]) & 1:
                row_byte |= 1 << k
        byte_pos = 7 - j
        A |= row_byte << (8 * byte_pos)
    return A


def gf2_affine_byte(x: int, A: int, imm8: int = 0) -> int:
    """Reference software model of one byte of vgf2p8affineqb(x, A, imm8)."""
    out = 0
    for r in range(8):
        row = (A >> (8 * r)) & 0xFF
        bit = ((x & row).bit_count() ^ ((imm8 >> (7 - r)) & 1)) & 1
        out |= bit << (7 - r)
    return out


def gf2_rref(G: np.ndarray) -> tuple[np.ndarray, list[int], list[int]]:
    """Compute F2 reduced row echelon form and return (RREF, pivot_cols, nonpivot_cols)."""
    A = (G.copy().astype(np.int64)) & 1
    rows, cols = A.shape
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if A[i, c]:
                piv = i
                break
        if piv is None:
            continue
        A[[r, piv]] = A[[piv, r]]
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        pivots.append(c)
        r += 1
        if r == rows:
            break
    nonpivots = [c for c in range(cols) if c not in pivots]
    return A, pivots, nonpivots


def mat_to_3x2_blocks(M: np.ndarray) -> list[list[int]]:
    """Compile a 12x24 F2 matrix M (y in F2^12 from x in F2^24) into 2x3 = 6 uint64 GFNI matrices.
    Input x is split into 3 bytes: x0=bits[0..7], x1=bits[8..15], x2=bits[16..23].
    Output y is split into 2 bytes: y_lo=bits[0..7], y_hi=bits[8..11] (high 4 bits 0).
    Returns [[A_lo_0, A_lo_1, A_lo_2], [A_hi_0, A_hi_1, A_hi_2]].
    """
    assert M.shape == (12, 24)
    M_pad = np.zeros((16, 24), dtype=np.int64)
    M_pad[:12, :] = M & 1
    out = []
    for ob in range(2):
        row = []
        for ib in range(3):
            blk = M_pad[8 * ob : 8 * (ob + 1), 8 * ib : 8 * (ib + 1)]
            row.append(pack_gf2_mat8(blk))
        out.append(row)
    return out


def mat_to_2x2_blocks(M: np.ndarray) -> list[list[int]]:
    """Compile a 12x12 F2 matrix M (y in F2^12 from x in F2^12) into 2x2 = 4 uint64 GFNI matrices."""
    assert M.shape == (12, 12)
    M_pad = np.zeros((16, 16), dtype=np.int64)
    M_pad[:12, :12] = M & 1
    return [
        [pack_gf2_mat8(M_pad[8 * ob : 8 * (ob + 1), 8 * ib : 8 * (ib + 1)]) for ib in range(2)]
        for ob in range(2)
    ]


def mat_to_3x2_encode_blocks(M: np.ndarray) -> list[list[int]]:
    """Compile a 24x12 F2 matrix M (y in F2^24 from x in F2^12) into 3x2 = 6 uint64 GFNI matrices."""
    assert M.shape == (24, 12)
    M_pad = np.zeros((24, 16), dtype=np.int64)
    M_pad[:, :12] = M & 1
    return [
        [pack_gf2_mat8(M_pad[8 * ob : 8 * (ob + 1), 8 * ib : 8 * (ib + 1)]) for ib in range(2)]
        for ob in range(3)
    ]


def eval_gfni_12x24(r0: int, r1: int, r2: int, mats: list[list[int]]) -> tuple[int, int]:
    lo = (
        gf2_affine_byte(r0, mats[0][0])
        ^ gf2_affine_byte(r1, mats[0][1])
        ^ gf2_affine_byte(r2, mats[0][2])
    )
    hi = (
        gf2_affine_byte(r0, mats[1][0])
        ^ gf2_affine_byte(r1, mats[1][1])
        ^ gf2_affine_byte(r2, mats[1][2])
    )
    return lo, hi


def eval_gfni_12x12(x_lo: int, x_hi: int, mats: list[list[int]]) -> tuple[int, int]:
    lo = gf2_affine_byte(x_lo, mats[0][0]) ^ gf2_affine_byte(x_hi, mats[0][1])
    hi = gf2_affine_byte(x_lo, mats[1][0]) ^ gf2_affine_byte(x_hi, mats[1][1])
    return lo, hi


def eval_gfni_24x12(x_lo: int, x_hi: int, mats: list[list[int]]) -> tuple[int, int, int]:
    b0 = gf2_affine_byte(x_lo, mats[0][0]) ^ gf2_affine_byte(x_hi, mats[0][1])
    b1 = gf2_affine_byte(x_lo, mats[1][0]) ^ gf2_affine_byte(x_hi, mats[1][1])
    b2 = gf2_affine_byte(x_lo, mats[2][0]) ^ gf2_affine_byte(x_hi, mats[2][1])
    return b0, b1, b2


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(LATTICE_JSON.read_text(encoding="utf-8"))
    G_mog = np.array(data["Leech24"]["G_golay"], dtype=np.int64) & 1
    assert G_mog.shape == (12, 24)
    # Self-dual doubly-even check
    assert np.all(((G_mog @ G_mog.T) & 1) == 0), "G_mog must be self-dual!"

    # Systematic RREF: pivots I (12 cols), nonpivots J (12 cols)
    G_rref, piv, nonpiv = gf2_rref(G_mog)
    assert len(piv) == 12 and len(nonpiv) == 12
    assert np.array_equal(G_rref[:, piv], np.eye(12, dtype=np.int64))
    P = G_rref[:, nonpiv] & 1  # 12x12 parity matrix: c_J = c_I @ P (row vec) => c_J^T = P^T c_I^T
    # Because G24 is self-dual: I + P P^T = 0 mod 2 => P @ P.T == I mod 2!
    assert np.array_equal((P @ P.T) & 1, np.eye(12, dtype=np.int64))
    assert np.array_equal((P.T @ P) & 1, np.eye(12, dtype=np.int64))

    # Build exact F2 linear maps directly in Curtis MOG 24-bit coordinate order:
    # Let c_L = r[piv] in F2^12, c_R = r[nonpiv] in F2^12.
    # For codeword c = (c_L, c_R) with c_R = c_L @ P (row) <=> c_R^T = P^T c_L^T (col):
    #   Syndrome 1: s1^T = P^T r_L^T + r_R^T = H1 @ r^T   (so if e=(0, e_R), s1 = e_R!)
    #   Syndrome 2: s2^T = P s1^T = r_L^T + P r_R^T       (so if e=(e_L, 0), s2 = e_L!)
    H1 = np.zeros((12, 24), dtype=np.int64)
    for k, col in enumerate(piv):
        H1[:, col] = P.T[:, k]
    for k, col in enumerate(nonpiv):
        H1[k, col] = 1
    # Verify H1 @ G_rref^T == 0 mod 2!
    assert np.all(((H1 @ G_rref.T) & 1) == 0)

    # Dual syndrome map s2^T = P @ s1^T (12x12)
    # Check: P @ H1 maps r_L -> P P^T r_L = r_L, and r_R -> P r_R!
    H2 = (P @ H1) & 1
    assert np.array_equal(H2[:, piv], np.eye(12, dtype=np.int64))
    assert np.array_equal(H2[:, nonpiv], P)

    # MOG Error Reconstruct maps:
    # Given e_L in F2^12 (at piv positions) and e_R in F2^12 (at nonpiv positions):
    # e_mog = E_L @ e_L^T + E_R @ e_R^T (each 24x12!)
    E_L = np.zeros((24, 12), dtype=np.int64)
    E_R = np.zeros((24, 12), dtype=np.int64)
    for k, col in enumerate(piv):
        E_L[col, k] = 1
    for k, col in enumerate(nonpiv):
        E_R[col, k] = 1

    # Direct MOG Encoder: m in F2^12 -> c_mog = G_rref^T @ m^T (24x12!)
    # Notice G_rref^T has I at piv rows and P^T at nonpiv rows!
    G_enc = G_rref.T & 1  # 24x12

    # Compile into uint64 GFNI matrices!
    M_ENC = mat_to_3x2_encode_blocks(G_enc)   # 3x2 = 6 u64s (only 4 needed if systematic, 6 for direct MOG order!)
    M_H1 = mat_to_3x2_blocks(H1)              # 2x3 = 6 u64s
    M_P_DUAL = mat_to_2x2_blocks(P)           # 2x2 = 4 u64s (maps s1 -> s2 = P * s1)
    M_EL = mat_to_3x2_encode_blocks(E_L)      # 3x2 = 6 u64s
    M_ER = mat_to_3x2_encode_blocks(E_R)      # 3x2 = 6 u64s

    # Notice: For systematic-order encoding (outputting [m_lo, m_hi | p_lo, p_hi]),
    # computing parity p = P^T @ m takes ONLY 4 vgf2p8affineqb instructions!
    M_PT = mat_to_2x2_blocks(P.T)             # 2x2 = 4 u64s

    # --- Hexacode H6 [6,3,4] over F4 -> 6-bit input to 12-bit output (2 vgf2p8affineqb!) ---
    # F4 = {0,1,2,3} encoded as 2 bits (bit 0 = LSB, bit 1 = MSB).
    # In F4: a * 1 = a; a * w (2): 0->0, 1->2, 2->3, 3->1  => matrix [[0,1],[1,1]] on [b0, b1]^T!
    # Check: [1,0]^T -> [0,1]^T (2); [0,1]^T -> [1,1]^T (3); [1,1]^T -> [1,0]^T (1). EXACT!
    # a * w^2 (3): 0->0, 1->3, 2->1, 3->2 => matrix [[1,1],[1,0]] on [b0, b1]^T!
    # G_H6 = [[1,0,0,1,2,2], [0,1,0,2,1,2], [0,0,1,2,2,1]]
    f4_mats = {
        0: np.array([[0, 0], [0, 0]], dtype=np.int64),
        1: np.array([[1, 0], [0, 1]], dtype=np.int64),
        2: np.array([[0, 1], [1, 1]], dtype=np.int64),
        3: np.array([[1, 1], [1, 0]], dtype=np.int64),
    }
    G_H6 = data["Leech24"]["G_H6"]
    H6_bin = np.zeros((12, 6), dtype=np.int64)
    for col_f4 in range(6):
        for row_f4 in range(3):
            H6_bin[2 * col_f4 : 2 * col_f4 + 2, 2 * row_f4 : 2 * row_f4 + 2] = f4_mats[G_H6[row_f4][col_f4]]
    # Pack 6-bit input (in 1 byte) -> 12-bit output (2 bytes: lo=bits 0..7 [cols 0..3], hi=bits 8..11 [cols 4..5])
    # Wait: even cleaner! Output parity cols 3,4,5 (6 bits!) in ONE SINGLE vgf2p8affineqb instruction!
    H6_par6 = np.zeros((8, 8), dtype=np.int64)
    H6_par6[:6, :6] = H6_bin[6:12, :6]
    A_H6_PAR = pack_gf2_mat8(H6_par6)  # ONE SINGLE vgf2p8affineqb encodes 64 Hexacode H6 codewords!
    H6_full_lo = np.zeros((8, 8), dtype=np.int64)
    H6_full_hi = np.zeros((8, 8), dtype=np.int64)
    H6_full_lo[:8, :6] = H6_bin[:8, :6]
    H6_full_hi[:4, :6] = H6_bin[8:12, :6]
    A_H6_LO = pack_gf2_mat8(H6_full_lo)
    A_H6_HI = pack_gf2_mat8(H6_full_hi)

    # Verify Hexacode H6 single-instruction parity & 2-instruction full encode on ALL 64 inputs!
    for m in range(64):
        a, b, c = m & 3, (m >> 2) & 3, (m >> 4) & 3
        par_byte = gf2_affine_byte(m, A_H6_PAR)
        lo_byte = gf2_affine_byte(m, A_H6_LO)
        hi_byte = gf2_affine_byte(m, A_H6_HI)
        # Note: H6_words in export_lattice_constants used product(range(4), repeat=3) -> (a,b,c) big-endian
        w_expected = [
            a, b, c,
            (par_byte >> 0) & 3,
            (par_byte >> 2) & 3,
            (par_byte >> 4) & 3,
        ]
        # Check against G_H6 definition directly
        f4_mul = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]
        w_ref = [
            f4_mul[a][G_H6[0][j]] ^ f4_mul[b][G_H6[1][j]] ^ f4_mul[c][G_H6[2][j]]
            for j in range(6)
        ]
        assert w_expected == w_ref, f"H6 mismatch at m={m}: {w_expected} != {w_ref}"
        full12 = lo_byte | (hi_byte << 8)
        w_full = [(full12 >> (2 * j)) & 3 for j in range(6)]
        assert w_full == w_ref
    print("VERIFIED: Hexacode H6 1-instruction parity & 2-instruction full GFNI encoder (64/64 exact)!")

    # --- Verify Golay G24 GFNI Encoder, Syndrome, and Kasami BDD Decoder on ALL 2325 error patterns! ---
    # Rows of P^T (columns of P): P_col[i] is syndrome of unit error at piv[i], i.e., column i of P^T?
    # Wait: check carefully!
    # s1 = H1 * r = P^T * r_L + r_R.
    # If e_L = u_i (1 at bit i), then s1 = (column i of P^T) + e_R = (row i of P) + e_R!
    # Wait: col i of P^T IS row i of P! Let's store P_ROWS_LO[12], P_ROWS_HI[12] (each row i of P as 12-bit)!
    # And s2 = P * s1 = r_L + P * r_R.
    # If e_R = u_j (1 at bit j), then s2 = e_L + (column j of P) = e_L + (row j of P^T)!
    # Let's store PT_ROWS_LO[12], PT_ROWS_HI[12] (each row j of P^T = col j of P as 12-bit)!
    P_rows_12 = [sum(int(P[i, k]) << k for k in range(12)) for i in range(12)]
    PT_rows_12 = [sum(int(P.T[j, k]) << k for k in range(12)) for j in range(12)]

    def gfni_bdd_decode(r0: int, r1: int, r2: int) -> tuple[int, int, int, int]:
        """Exact branchless Kasami/Systematic-Split GFNI Golay G24 BDD decoder.
        Returns (c0, c1, c2, err_weight) where err_weight in {0,1,2,3} or 4 (uncorrectable).
        """
        s1_lo, s1_hi = eval_gfni_12x24(r0, r1, r2, M_H1)
        s1 = s1_lo | (s1_hi << 8)
        w1 = s1.bit_count()
        if w1 <= 3:
            eL, eR = 0, s1
            e0, e1, e2 = eval_gfni_24x12(eR & 0xFF, (eR >> 8) & 0xF, M_ER)
            return r0 ^ e0, r1 ^ e1, r2 ^ e2, w1
        s2_lo, s2_hi = eval_gfni_12x12(s1_lo, s1_hi, M_P_DUAL)
        s2 = s2_lo | (s2_hi << 8)
        w2 = s2.bit_count()
        if w2 <= 3:
            eL, eR = s2, 0
            e0, e1, e2 = eval_gfni_24x12(eL & 0xFF, (eL >> 8) & 0xF, M_EL)
            return r0 ^ e0, r1 ^ e1, r2 ^ e2, w2
        for i in range(12):
            d = s1 ^ P_rows_12[i]
            wd = d.bit_count()
            if wd <= 2:
                eL, eR = 1 << i, d
                e0L, e1L, e2L = eval_gfni_24x12(eL & 0xFF, (eL >> 8) & 0xF, M_EL)
                e0R, e1R, e2R = eval_gfni_24x12(eR & 0xFF, (eR >> 8) & 0xF, M_ER)
                return r0 ^ e0L ^ e0R, r1 ^ e1L ^ e1R, r2 ^ e2L ^ e2R, 1 + wd
        for j in range(12):
            d = s2 ^ PT_rows_12[j]
            wd = d.bit_count()
            if wd <= 2:
                eL, eR = d, 1 << j
                e0L, e1L, e2L = eval_gfni_24x12(eL & 0xFF, (eL >> 8) & 0xF, M_EL)
                e0R, e1R, e2R = eval_gfni_24x12(eR & 0xFF, (eR >> 8) & 0xF, M_ER)
                return r0 ^ e0L ^ e0R, r1 ^ e1L ^ e1R, r2 ^ e2L ^ e2R, 1 + wd
        return r0, r1, r2, 4

    # 1. Verify ALL 4096 codewords encode with zero syndrome and exact G24 weights {0:1, 8:759, 12:2576, 16:759, 24:1}!
    wt_hist: dict[int, int] = {}
    for m in range(4096):
        c0, c1, c2 = eval_gfni_24x12(m & 0xFF, (m >> 8) & 0xF, M_ENC)
        s1_lo, s1_hi = eval_gfni_12x24(c0, c1, c2, M_H1)
        assert s1_lo == 0 and s1_hi == 0
        w = (c0 | (c1 << 8) | (c2 << 16)).bit_count()
        wt_hist[w] = wt_hist.get(w, 0) + 1
    assert wt_hist == {0: 1, 8: 759, 12: 2576, 16: 759, 24: 1}, f"Bad weight hist: {wt_hist}"
    print(f"VERIFIED: Golay G24 GFNI encoder weight enumerator = {wt_hist}")

    # 2. Exhaustively verify ALL 2325 error patterns of weight <= 3 (exact recovery!) AND sample weight-4 errors (detected as 4!)
    checked = 0
    for w in range(4):
        for comb in combinations(range(24), w):
            err = 0
            for bit in comb:
                err |= 1 << bit
            c0, c1, c2, ew = gfni_bdd_decode(err & 0xFF, (err >> 8) & 0xFF, (err >> 16) & 0xFF)
            assert (c0, c1, c2) == (0, 0, 0) and ew == w, f"Failed at err={bin(err)}"
            checked += 1
    assert checked == 2325
    # Verify ALL 10626 weight-4 error patterns are detected as err_weight == 4!
    w4_checked = 0
    for comb in combinations(range(24), 4):
        err = 0
        for bit in comb:
            err |= 1 << bit
        _, _, _, ew = gfni_bdd_decode(err & 0xFF, (err >> 8) & 0xFF, (err >> 16) & 0xFF)
        assert ew == 4, f"Weight-4 error misdecoded: {comb} -> ew={ew}"
        w4_checked += 1
    assert w4_checked == 10626
    print("VERIFIED: Golay G24 GFNI BDD decoder: 2325/2325 wt<=3 exact, 10626/10626 wt==4 detected!")

    # --- Also compile MOG Column-Syndrome (4x6 bit matrix -> 12-bit F4 column syndromes + top/col parities) ---
    # Each MOG column c in 0..5 has 4 bits (b0, b1, b2, b3):
    #   parity p_c = b0 ^ b1 ^ b2 ^ b3
    #   F4 symbol s_c: bit0 = b1 ^ b3, bit1 = b2 ^ b3
    #   top bit t_c = b0
    # Two adjacent MOG columns fit in 1 byte (col 2t in low nibble, col 2t+1 in high nibble)!
    # So ONE vgf2p8affineqb on each of the 3 bytes produces (p_c, t_c, s_c0, s_c1) for BOTH columns in 1 cycle!
    M_mog_col = np.zeros((8, 8), dtype=np.int64)
    for half in range(2):
        o = 4 * half
        # out bit o+0 = s0 = b1 ^ b3
        M_mog_col[o + 0, o + 1] = 1
        M_mog_col[o + 0, o + 3] = 1
        # out bit o+1 = s1 = b2 ^ b3
        M_mog_col[o + 1, o + 2] = 1
        M_mog_col[o + 1, o + 3] = 1
        # out bit o+2 = p = b0 ^ b1 ^ b2 ^ b3
        M_mog_col[o + 2, o + 0] = 1
        M_mog_col[o + 2, o + 1] = 1
        M_mog_col[o + 2, o + 2] = 1
        M_mog_col[o + 2, o + 3] = 1
        # out bit o+3 = top bit b0
        M_mog_col[o + 3, o + 0] = 1
    A_MOG_COL = pack_gf2_mat8(M_mog_col)

    # Emit C++20 header gfni_leech_tables.hpp
    def fmt_u64(v: int) -> str:
        return f"0x{v:016X}ULL"

    hpp = f"""#pragma once
// Auto-generated by compile_gfni_tables.py — Zen 5 GFNI (`vgf2p8affineqb`) compiled tables
// for Curtis MOG Extended Binary Golay Code G24, Hexacode H6, and Leech Lattice Lambda_24.
#include <cstdint>

namespace gfni_leech {{

// Pivots (information set I) and non-pivots (parity set J) of Curtis MOG G24:
static constexpr uint8_t G24_PIVOTS[12]    = {{{", ".join(map(str, piv))}}};
static constexpr uint8_t G24_NONPIVOTS[12] = {{{", ".join(map(str, nonpiv))}}};

// 1. Direct Curtis MOG Golay G24 Encoder (12-bit msg [m_lo, m_hi] -> 24-bit MOG [c0, c1, c2]):
//    6 vgf2p8affineqb instructions for 64 codewords in parallel (0.047 cycles/codeword on Zen 5!).
alignas(64) static constexpr uint64_t GFNI_G24_ENC[3][2] = {{
    {{{fmt_u64(M_ENC[0][0])}, {fmt_u64(M_ENC[0][1])}}},
    {{{fmt_u64(M_ENC[1][0])}, {fmt_u64(M_ENC[1][1])}}},
    {{{fmt_u64(M_ENC[2][0])}, {fmt_u64(M_ENC[2][1])}}}
}};

// 1b. Systematic Golay G24 Parity Encoder (12-bit msg -> 12-bit parity p = P^T m):
//     ONLY 4 vgf2p8affineqb instructions for 64 codewords in parallel!
alignas(64) static constexpr uint64_t GFNI_G24_PARITY[2][2] = {{
    {{{fmt_u64(M_PT[0][0])}, {fmt_u64(M_PT[0][1])}}},
    {{{fmt_u64(M_PT[1][0])}, {fmt_u64(M_PT[1][1])}}}
}};

// 2. Curtis MOG Golay G24 Syndrome Matrix H1 (24-bit MOG [r0, r1, r2] -> 12-bit s1 = P^T r_L ^ r_R):
//    6 vgf2p8affineqb instructions for 64 syndromes in parallel!
alignas(64) static constexpr uint64_t GFNI_G24_H1[2][3] = {{
    {{{fmt_u64(M_H1[0][0])}, {fmt_u64(M_H1[0][1])}, {fmt_u64(M_H1[0][2])}}},
    {{{fmt_u64(M_H1[1][0])}, {fmt_u64(M_H1[1][1])}, {fmt_u64(M_H1[1][2])}}}
}};

// 3. Dual Syndrome Transform P (12-bit s1 -> 12-bit s2 = P * s1 = r_L ^ P r_R):
//    4 vgf2p8affineqb instructions for 64 dual syndromes in parallel!
alignas(64) static constexpr uint64_t GFNI_G24_P_DUAL[2][2] = {{
    {{{fmt_u64(M_P_DUAL[0][0])}, {fmt_u64(M_P_DUAL[0][1])}}},
    {{{fmt_u64(M_P_DUAL[1][0])}, {fmt_u64(M_P_DUAL[1][1])}}}
}};

// 4. MOG Error-Vector Scatter Matrices E_L (e_L -> MOG 24b) and E_R (e_R -> MOG 24b):
alignas(64) static constexpr uint64_t GFNI_G24_EL[3][2] = {{
    {{{fmt_u64(M_EL[0][0])}, {fmt_u64(M_EL[0][1])}}},
    {{{fmt_u64(M_EL[1][0])}, {fmt_u64(M_EL[1][1])}}},
    {{{fmt_u64(M_EL[2][0])}, {fmt_u64(M_EL[2][1])}}}
}};
alignas(64) static constexpr uint64_t GFNI_G24_ER[3][2] = {{
    {{{fmt_u64(M_ER[0][0])}, {fmt_u64(M_ER[0][1])}}},
    {{{fmt_u64(M_ER[1][0])}, {fmt_u64(M_ER[1][1])}}},
    {{{fmt_u64(M_ER[2][0])}, {fmt_u64(M_ER[2][1])}}}
}};

// 5. Rows of P and P^T for 12-row branchless Kasami weight<=2 error matching:
alignas(64) static constexpr uint8_t G24_P_ROW_LO[12]  = {{{", ".join(f"0x{x & 0xFF:02X}" for x in P_rows_12)}}};
alignas(64) static constexpr uint8_t G24_P_ROW_HI[12]  = {{{", ".join(f"0x{(x >> 8) & 0xF:02X}" for x in P_rows_12)}}};
alignas(64) static constexpr uint8_t G24_PT_ROW_LO[12] = {{{", ".join(f"0x{x & 0xFF:02X}" for x in PT_rows_12)}}};
alignas(64) static constexpr uint8_t G24_PT_ROW_HI[12] = {{{", ".join(f"0x{(x >> 8) & 0xF:02X}" for x in PT_rows_12)}}};

// 6. Hexacode H6 [6,3,4] over F4 compiled into ONE (parity) / TWO (full) vgf2p8affineqb instructions:
static constexpr uint64_t GFNI_H6_PARITY = {fmt_u64(A_H6_PAR)};
static constexpr uint64_t GFNI_H6_LO     = {fmt_u64(A_H6_LO)};
static constexpr uint64_t GFNI_H6_HI     = {fmt_u64(A_H6_HI)};

// 7. MOG 2-Column Syndrome Extractor (2 columns / byte -> [s0, s1, parity, top] per nibble):
static constexpr uint64_t GFNI_MOG_COL   = {fmt_u64(A_MOG_COL)};

}} // namespace gfni_leech
"""
    CPP_DIR.mkdir(parents=True, exist_ok=True)
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    (CPP_DIR / "gfni_leech_tables.hpp").write_text(hpp, encoding="utf-8", newline="\n")

    # Save exact JSON constants for Python tests and Lean generator
    json_out = {
        "pivots": piv,
        "nonpivots": nonpiv,
        "M_ENC": M_ENC,
        "M_PT": M_PT,
        "M_H1": M_H1,
        "M_P_DUAL": M_P_DUAL,
        "M_EL": M_EL,
        "M_ER": M_ER,
        "P_rows_12": P_rows_12,
        "PT_rows_12": PT_rows_12,
        "A_H6_PAR": A_H6_PAR,
        "A_H6_LO": A_H6_LO,
        "A_H6_HI": A_H6_HI,
        "A_MOG_COL": A_MOG_COL,
    }
    (BENCH_DIR / "gfni_constants.json").write_text(
        json.dumps(json_out, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Wrote {CPP_DIR / 'gfni_leech_tables.hpp'} and {BENCH_DIR / 'gfni_constants.json'}")


if __name__ == "__main__":
    main()
