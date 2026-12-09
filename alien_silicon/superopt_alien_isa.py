"""Alien Silicon Superoptimizer & Z3 SMT Equivalence Synthesizer for Pillar 3 v4.

Synthesizes and formally proves (via Z3 SMT `unsat` over symbolic bitvectors):
  1. Dual-distance-optimal (d_perp = 4, Hamming sphere-packing ceiling) sub-0.5-bit
     Golay subcodes:
       - [24, 8, 8] (0.333 b/d, 1 byte/24D, systematic I_8 | Q): 3-GFNI vpermb / 2-GFNI vpshufb
       - [24, 11, 8] (0.458 b/d, 44 B/768D, d_perp = 4): beats CP-0.5b with 8.3% fewer bytes
  2. Systematic byte-aligned packed Golay G24 GFNI tables:
       - 4-GFNI + 2-TERNLOG/XOR syndrome (down from 6 GFNI + 4 XOR, 0 scatter ops in BDD!)
       - Packed 2-block (3-byte) 6-bit vpermb AND 4-bit vpshufb FastScan tables
  3. Evolutionary + 3-input Boyar-Peralta `lop3.b32` / `vpternlogd(0x96)` straight-line
     program (SLP) superoptimizer for bit-sliced F2 linear maps (512-wide Zen 5, 32-wide sm_89):
       - Hexacode H6 6->6 parity
       - Golay G24 12->12 parity (P^T)
       - Golay G24 12->12 dual transform (P)
       - Golay G24 24->12 syndrome (P^T r_L ^ r_R, absorbing r_R into final lop3 gates)
  4. Exact `lop3.b32` / `vpternlogd` nonlinear CSA 12-bit popcount threshold circuits:
       - popcnt12_le3 (wt <= 3) and popcnt12_le2 (wt <= 2) with exact imm8 truth tables.

Emits:
  - alien_superopt_tables.hpp  (C++20 / AVX-512 GFNI + CUDA sm_89 inline PTX macros & tables)
  - alien_superopt_results.json (full structured synthesis metrics, circuits, and Z3 proofs)
"""
from __future__ import annotations

import json
import random
import time
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import z3
from compile_gfni_tables import gf2_rref, pack_gf2_mat8

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parent
CPP_DIR = OUT_DIR / "cpp"
BENCH_DIR = REPO_ROOT / "benchmarks" / "alien_silicon"
LATTICE_JSON = REPO_ROOT / "benchmarks" / "nested_voronoi" / "lattice_constants.json"


# ---------------------------------------------------------------------------
# Helpers: Exact lop3 / vpternlogd bit semantics (Intel SDM & NVIDIA PTX ISA)
# ---------------------------------------------------------------------------
def eval_lop3_int(a: int, b: int, c: int, imm8: int) -> int:
    """Bitwise 3-input LUT matching Intel vpternlogd(a,b,c,imm8) and PTX lop3.b32 d,a,b,c,imm8.
    Index bit2=a, bit1=b, bit0=c -> bit (4*a + 2*b + c) of imm8.
    """
    out = 0
    for idx in range(8):
        if (imm8 >> idx) & 1:
            ta = a if (idx & 4) else ~a
            tb = b if (idx & 2) else ~b
            tc = c if (idx & 1) else ~c
            out |= ta & tb & tc
    return out


def eval_lop3_z3(a: z3.BoolRef, b: z3.BoolRef, c: z3.BoolRef, imm8: int) -> z3.BoolRef:
    """Symbolic Z3 Bool semantics of lop3 / vpternlogd."""
    if imm8 == 0x96:
        return z3.Xor(z3.Xor(a, b), c)
    if imm8 == 0x66:
        return z3.Xor(b, c)
    if imm8 == 0x3C:
        return z3.Xor(a, b)
    if imm8 == 0x5A:
        return z3.Xor(a, c)
    if imm8 == 0xE8:
        return z3.Or(z3.And(a, b), z3.And(a, c), z3.And(b, c))
    if imm8 == 0xFE:
        return z3.Or(a, b, c)
    if imm8 == 0x01:
        return z3.Not(z3.Or(a, b, c))
    terms = []
    for idx in range(8):
        if (imm8 >> idx) & 1:
            ta = a if (idx & 4) else z3.Not(a)
            tb = b if (idx & 2) else z3.Not(b)
            tc = c if (idx & 1) else z3.Not(c)
            terms.append(z3.And(ta, tb, tc))
    return z3.Or(*terms) if terms else z3.BoolVal(False)


def z3_gf2_affine_byte(x_bits: list[z3.BoolRef], A: int, imm8: int = 0) -> list[z3.BoolRef]:
    """Symbolic Z3 model of one byte of vgf2p8affineqb(x, A, imm8), LSB-first output."""
    out: list[z3.BoolRef] = [z3.BoolVal(False)] * 8
    for r in range(8):
        row = (A >> (8 * r)) & 0xFF
        acc: z3.BoolRef = z3.BoolVal(bool((imm8 >> (7 - r)) & 1))
        for k in range(8):
            if (row >> k) & 1:
                acc = z3.Xor(acc, x_bits[k])
        out[7 - r] = acc
    return out


def z3_prove_unsat(solver: z3.Solver, label: str) -> float:
    """Strictly assert z3.unsat (never accept unknown or sat)."""
    t0 = time.perf_counter()
    res = solver.check()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if res != z3.unsat:
        model = solver.model() if res == z3.sat else None
        raise RuntimeError(f"Z3 verification FAILED for {label}: result={res}, model={model}")
    return round(dt_ms, 2)


# ---------------------------------------------------------------------------
# 1. Dual-Distance-Optimal (d_perp = 4) Sub-0.5-bit Golay Subcodes
# ---------------------------------------------------------------------------
def synthesize_optimal_subcodes(G_mog: np.ndarray, P: np.ndarray) -> dict[str, Any]:
    """Find dual-distance-optimal (d_perp = 4) [24, 8, 8] and [24, 11, 8] subcodes of G24.

    Because G24 is self-dual with covering radius 4, ANY proper subcode C subset G24 has
    d_perp(C) = d_min(C^perp) <= 4. Achieving d_perp = 4 hits BOTH the G24 covering-radius
    bound AND the Hamming sphere-packing ceiling for all [24, 16] binary codes.

    A 4-dim subspace U subset F2^12 of syndromes defines a [24, 8, 8] subcode with d_perp = 4
    iff every nonzero s in U is a weight-4 coset leader (none of the 2325 wt<=3 syndromes).
    """
    # Systematic G24: G_sys = [I_12 | P] (12x24), parity check H_sys = [P^T | I_12] (12x24)
    I12 = np.eye(12, dtype=np.int64)
    G_sys = np.concatenate([I12, P], axis=1) & 1
    H_sys = np.concatenate([P.T, I12], axis=1) & 1
    assert np.all(((H_sys @ G_sys.T) & 1) == 0)

    # Compute syndrome (12-bit int) of every column of H_sys
    col_syn = [sum(int(H_sys[r, c]) << r for r in range(12)) for c in range(24)]

    # Mark all 2325 syndromes of weight <= 3 (wt 0, 1, 2, 3)
    bad_syn = {0}
    for w in (1, 2, 3):
        for comb in combinations(range(24), w):
            s = 0
            for c in comb:
                s ^= col_syn[c]
            bad_syn.add(s)
    assert len(bad_syn) == 2325

    # All 1771 weight-4 coset-leader syndromes (every one has even parity since wt(col_syn) is odd/even?
    # Note: every row of G_sys has even weight -> sum of all 24 columns of H_sys is 0, and
    # the all-ones vector 1^24 is in G_sys, so sum_c H_sys[r, c] = 0 mod 2; wait: weight-4 syndromes
    # lie in the 11-dim even-syndrome hyperplane!)
    w4_syns = [s for s in range(4096) if s not in bad_syn]
    assert len(w4_syns) == 1771
    w4_set = set(w4_syns)

    # Precompute all 4096 G24 codewords in systematic order for exact evaluation
    msgs = np.arange(4096, dtype=np.int64)
    msg_bits = ((msgs[:, None] >> np.arange(12)) & 1).astype(np.int64)
    g24_words = (msg_bits @ G_sys) & 1  # (4096, 24)
    g24_pm = (1 - 2 * g24_words).astype(np.float64)  # {+1, -1}

    # Fixed Gaussian probe batch for rating subcode spherical covering quality E[cos]
    rng_np = np.random.default_rng(20260409)
    X_probe = rng_np.standard_normal((2000, 24))
    X_probe /= np.linalg.norm(X_probe, axis=1, keepdims=True)

    # --- A. Search for optimal [24, 8, 8] subcode with d_perp = 4 ---
    # Notice: for any syndrome s in F2^12, the functional v_s in F2^24 with syndrome s
    # is simply v_s = (0^12, s) because H_sys = [P^T | I_12]!
    # And for c = (m, m P) in G_sys: <v_s, c> = <s, m P> = <P s^T, m> mod 2!
    # So U = span(s0, s1, s2, s3) defines C = {m in F2^12 : (P s_k)^T m = 0 for k=0..3}!
    rng = random.Random(20260409)
    candidates_8: list[tuple[tuple[int, ...], dict[int, int], float, np.ndarray]] = []
    seen_subspaces: set[frozenset[int]] = set()

    for _trial in range(8000):
        # Greedy build a 4-dim subspace completely inside w4_set
        basis: list[int] = []
        span = {0}
        ok = True
        for _dim in range(4):
            # Sample candidates from w4_syns until one keeps entire coset in w4_set
            found = None
            for _attempt in range(80):
                s = w4_syns[rng.randrange(len(w4_syns))]
                if s in span:
                    continue
                if all((s ^ x) in w4_set for x in span):
                    found = s
                    break
            if found is None:
                ok = False
                break
            basis.append(found)
            span = span | {found ^ x for x in span}
        if not ok or len(span) != 16:
            continue
        key = frozenset(span)
        if key in seen_subspaces:
            continue
        seen_subspaces.add(key)

        # Build the 4 parity constraints on message m in F2^12: (P @ s)^T m = 0
        # Wait: verify! c = (m, p) where p = m @ P (row). <v_s, c> = sum_j s_j p_j = m @ (P @ s).
        S_mat = np.array([[(s >> j) & 1 for j in range(12)] for s in basis], dtype=np.int64)  # 4x12
        M_constraints = (S_mat @ P.T) & 1  # row k = (P @ s_k)^T
        # Find all 256 messages m satisfying M_constraints @ m^T = 0
        mask = np.all(((msg_bits @ M_constraints.T) & 1) == 0, axis=1)
        idx = np.flatnonzero(mask)
        assert len(idx) == 256
        sub_words = g24_words[idx]
        wts = sub_words.sum(axis=1)
        hist: dict[int, int] = {}
        for w in wts:
            hist[int(w)] = hist.get(int(w), 0) + 1
        assert min(k for k in hist if k > 0) == 8

        # Evaluate E[cos] on probe Gaussian batch (with antipodal sign if all-1s is in subcode)
        sub_pm = g24_pm[idx] / np.sqrt(24.0)
        ecos = float(np.mean(np.max(X_probe @ sub_pm.T, axis=1)))
        candidates_8.append((tuple(basis), hist, ecos, sub_words))
        if len(candidates_8) >= 120:
            break

    assert len(candidates_8) > 0, "Failed to find any d_perp=4 [24,8,8] subcode!"
    # Pick best by E[cos] (preferring contains all-1s vector 24 so C = -C is antipodal!)
    candidates_8.sort(key=lambda t: (24 in t[1], t[2]), reverse=True)
    best_basis8, best_hist8, best_ecos8, best_words8 = candidates_8[0]

    # Extract 8x24 generator matrix and permute its 8 pivot columns to positions 0..7
    # so G8_sys = [I_8 | Q_8x16] for ZERO-GFNI sextet-0 / byte-0!
    G8_rref, piv8, nonpiv8 = gf2_rref(best_words8)
    assert len(piv8) == 8 and len(nonpiv8) == 16
    perm8 = piv8 + nonpiv8  # permutation of systematic coordinates
    G8_raw = G8_rref[:8, :]
    G8_sys = G8_raw[:, perm8] & 1  # shape (8, 24), first 8 cols = I_8!
    assert np.array_equal(G8_sys[:, :8], np.eye(8, dtype=np.int64))

    # Exhaustively verify G8_sys:
    #   (1) 256 distinct codewords, d_min = 8, exact weight hist
    #   (2) ALL 256 codewords belong to permuted G24 (H_perm @ c = 0)
    #   (3) d_perp = 4: NO zero col, NO equal pair of cols, NO triple of cols summing to 0!
    cols8 = [sum(int(G8_sys[r, c]) << r for r in range(8)) for c in range(24)]
    assert all(v != 0 for v in cols8), "Zero column!"
    assert len(set(cols8)) == 24, "Duplicate column (d_perp <= 2)!"
    for i, j, k in combinations(range(24), 3):
        assert (cols8[i] ^ cols8[j] ^ cols8[k]) != 0, f"Dependent triple ({i},{j},{k})!"
    # Verify exact d_perp == 4 (some 4-tuple sums to 0, as forced by sphere packing)
    has_dep4 = any((cols8[a] ^ cols8[b] ^ cols8[c] ^ cols8[d]) == 0 for a, b, c, d in combinations(range(24), 4))
    assert has_dep4, "Wait: sphere packing proves d_perp <= 4!"

    # Compile [24, 8, 8] into GFNI matrices:
    # (1) 6-bit vpermb sextet expansion:
    #     sextet 0 (bits 0..5)  = m & 0x3F (0 GFNI — vpermb ignores bits 6..7!)
    #     sextet 1 (bits 6..11) = gfni(m, A_S1)
    #     sextet 2 (bits 12..17)= gfni(m, A_S2)
    #     sextet 3 (bits 18..23)= gfni(m, A_S3)
    A8_sextets = []
    for s_idx in range(4):
        M8 = np.zeros((8, 8), dtype=np.int64)
        M8[:6, :] = G8_sys[:, 6 * s_idx : 6 * (s_idx + 1)].T
        A8_sextets.append(pack_gf2_mat8(M8))
    # (2) 4-bit vpshufb byte-pair expansion:
    #     byte 0 (bits 0..7)  = m (0 GFNI!)
    #     byte 1 (bits 8..15) = gfni(m, A_B1)
    #     byte 2 (bits 16..23)= gfni(m, A_B2)
    A8_bytes = []
    for b_idx in range(3):
        M8 = G8_sys[:, 8 * b_idx : 8 * (b_idx + 1)].T.copy()
        A8_bytes.append(pack_gf2_mat8(M8))
    # (3) 4-bit vpshufb zero-mask nibble expansion (bits 4..7 guaranteed 0 -> NO mask/shift!):
    A8_nibbles = []
    for n_idx in range(6):
        M8 = np.zeros((8, 8), dtype=np.int64)
        M8[:4, :] = G8_sys[:, 4 * n_idx : 4 * (n_idx + 1)].T
        A8_nibbles.append(pack_gf2_mat8(M8))

    # Z3 SMT Verification of [24, 8, 8] GFNI expansion (sextet, byte, nibble) AND d_perp = 4!
    m_z3 = [z3.Bool(f"m8_{i}") for i in range(8)]
    # Ground truth c_j = XOR_{i: G8_sys[i,j]==1} m_i
    c_spec = []
    for j in range(24):
        acc: z3.BoolRef = z3.BoolVal(False)
        for i in range(8):
            if G8_sys[i, j]:
                acc = z3.Xor(acc, m_z3[i])
        c_spec.append(acc)

    # Check 3-GFNI sextets (s0 = m_z3[0..5], s1..3 = gfni)
    s_sextet = z3.Solver()
    diffs = []
    for s_idx in range(4):
        if s_idx == 0:
            bits = m_z3[:6]
        else:
            bits = z3_gf2_affine_byte(m_z3, A8_sextets[s_idx])[:6]
        for b in range(6):
            diffs.append(bits[b] != c_spec[6 * s_idx + b])
    s_sextet.add(z3.Or(*diffs))
    z3_ms_g8_sextet = z3_prove_unsat(s_sextet, "G8_sextet_3GFNI")

    # Check 2-GFNI bytes (b0 = m_z3, b1..2 = gfni)
    s_bytes = z3.Solver()
    diffs = []
    for b_idx in range(3):
        bits = m_z3 if b_idx == 0 else z3_gf2_affine_byte(m_z3, A8_bytes[b_idx])
        for b in range(8):
            diffs.append(bits[b] != c_spec[8 * b_idx + b])
    s_bytes.add(z3.Or(*diffs))
    z3_ms_g8_bytes = z3_prove_unsat(s_bytes, "G8_bytes_2GFNI")

    # Check zero-mask nibbles (bits 4..7 == 0 and bits 0..3 == c_spec)
    s_nib = z3.Solver()
    diffs = []
    for n_idx in range(6):
        bits = z3_gf2_affine_byte(m_z3, A8_nibbles[n_idx])
        for b in range(4):
            diffs.append(bits[b] != c_spec[4 * n_idx + b])
        for b in range(4, 8):
            diffs.append(bits[b] != z3.BoolVal(False))
    s_nib.add(z3.Or(*diffs))
    z3_ms_g8_nib = z3_prove_unsat(s_nib, "G8_nibbles_zero_mask")

    # --- B. Synthesize optimal [24, 11, 8] subcode with d_perp = 4 (0.458 b/d) ---
    # Every weight-4 syndrome s in w4_syns gives a [24, 11, 8] subcode with d_perp = 4!
    # Check weight enumerators across 40 weight-4 syndromes and pick best E[cos] with antipodal symmetry
    best11 = None
    for s in w4_syns[:40]:
        sv = np.array([(s >> j) & 1 for j in range(12)], dtype=np.int64)
        mc = (P @ sv) & 1
        idx11 = np.flatnonzero(((msg_bits @ mc) & 1) == 0)
        assert len(idx11) == 2048
        w11 = g24_words[idx11]
        sub_pm11 = g24_pm[idx11] / np.sqrt(24.0)
        ecos11 = float(np.mean(np.max(X_probe @ sub_pm11.T, axis=1)))
        has_all1 = bool(np.any(w11.sum(axis=1) == 24))
        score11 = (has_all1, ecos11)
        if best11 is None or score11 > best11[0]:
            best11 = (score11, s, w11)
    assert best11 is not None
    (_, best_ecos11), best_syn11, best_words11 = best11
    G11_rref, piv11, nonpiv11 = gf2_rref(best_words11)
    assert len(piv11) == 11 and len(nonpiv11) == 13
    perm11 = piv11 + nonpiv11
    G11_sys = G11_rref[:11, perm11] & 1
    assert np.array_equal(G11_sys[:, :11], np.eye(11, dtype=np.int64))
    # Verify d_perp = 4 on [24, 11, 8]
    cols11 = [sum(int(G11_sys[r, c]) << r for r in range(11)) for c in range(24)]
    assert all(v != 0 for v in cols11) and len(set(cols11)) == 24
    for i, j, k in combinations(range(24), 3):
        assert (cols11[i] ^ cols11[j] ^ cols11[k]) != 0

    # Compile [24, 11, 8] 6-bit sextet GFNI tables (input: m_lo = bits 0..7, m_hi = bits 8..10 in bits 0..2 or 4..6)
    # Packed 2 blocks: z0=m_a[7:0], z1=m_b[7:0], z2=(m_b[10:8]<<4)|m_a[10:8]
    # Sextet 0 (bits 0..5): z0 (0 GFNI!)
    # Sextet 1..3: gfni(z0, A_lo) ^ gfni(z2, A_hi_a/b)
    def compile_packed_sextets(G_k24: np.ndarray, k_bits: int) -> dict[str, list[int]]:
        assert G_k24.shape == (k_bits, 24)
        hi_bits = k_bits - 8
        out_lo, out_hi_a, out_hi_b = [], [], []
        for s_idx in range(4):
            M_lo = np.zeros((8, 8), dtype=np.int64)
            M_ha = np.zeros((8, 8), dtype=np.int64)
            M_hb = np.zeros((8, 8), dtype=np.int64)
            sub = G_k24[:, 6 * s_idx : 6 * (s_idx + 1)].T  # (6, k_bits)
            M_lo[:6, :8] = sub[:, :8]
            M_ha[:6, :hi_bits] = sub[:, 8:k_bits]
            M_hb[:6, 4 : 4 + hi_bits] = sub[:, 8:k_bits]
            out_lo.append(pack_gf2_mat8(M_lo))
            out_hi_a.append(pack_gf2_mat8(M_ha))
            out_hi_b.append(pack_gf2_mat8(M_hb))
        return {"lo": out_lo, "hi_a": out_hi_a, "hi_b": out_hi_b}

    G11_sextet_mats = compile_packed_sextets(G11_sys, 11)

    print(
        f"[S1] Synthesized [24,8,8] d_perp=4 (0.333 b/d, E[cos]={best_ecos8:.5f}, "
        f"hist={best_hist8}, 3-GFNI Z3={z3_ms_g8_sextet}ms, 2-GFNI Z3={z3_ms_g8_bytes}ms)"
    )
    print(
        f"[S1] Synthesized [24,11,8] d_perp=4 (0.458 b/d, E[cos]={best_ecos11:.5f})"
    )

    return {
        "G8_sys": G8_sys.tolist(),
        "G8_perm": perm8,
        "G8_syndrome_basis": list(best_basis8),
        "G8_weight_hist": best_hist8,
        "G8_d_min": 8,
        "G8_d_perp": 4,
        "G8_probe_ecos": round(best_ecos8, 6),
        "G8_A_sextets": A8_sextets,
        "G8_A_bytes": A8_bytes,
        "G8_A_nibbles": A8_nibbles,
        "G8_z3_ms": {
            "sextet_3gfni": z3_ms_g8_sextet,
            "bytes_2gfni": z3_ms_g8_bytes,
            "nibbles_zero_mask": z3_ms_g8_nib,
        },
        "G11_sys": G11_sys.tolist(),
        "G11_perm": perm11,
        "G11_syndrome": best_syn11,
        "G11_d_min": 8,
        "G11_d_perp": 4,
        "G11_probe_ecos": round(best_ecos11, 6),
        "G11_sextet_mats": G11_sextet_mats,
    }


# ---------------------------------------------------------------------------
# 2. Systematic Packed Golay G24 GFNI Tables (4-GFNI Syndrome + FastScan)
# ---------------------------------------------------------------------------
def synthesize_systematic_g24_gfni(P: np.ndarray) -> dict[str, Any]:
    """Compile systematic G24 = [I_12 | P] into:
      - 4-GFNI + 2-TERNLOG/XOR packed syndrome (b0=rL[7:0], b1=rR[7:0], b2=(rR[11:8]<<4)|rL[11:8])
      - Packed 2-block 6-bit vpermb AND 4-bit vpshufb FastScan tables
    and formally prove every matrix via Z3 SMT `unsat`.
    """
    I12 = np.eye(12, dtype=np.int64)
    G_sys = np.concatenate([I12, P], axis=1) & 1  # (12, 24)
    PT = P.T & 1  # (12, 12): p = P^T r_L, s1 = P^T r_L ^ r_R

    # 4-GFNI Packed Syndrome:
    #   b0 = rL[7:0], b1 = rR[7:0], b2 = (rR[11:8] << 4) | rL[11:8]
    #   s1_lo = gfni(b0, S1_LO_B0) ^ gfni(b2, S1_LO_B2) ^ b1   [2 GFNI + 1 vpternlogd(0x96)]
    #   s1_hi = gfni(b0, S1_HI_B0) ^ gfni(b2, S1_HI_B2_FUSED)  [2 GFNI + 1 vpxord]
    #           where S1_HI_B2_FUSED computes PT[8:12, 8:12]*rL[8:12] ^ rR[8:12] in ONE op!
    M_s1_lo_b0 = PT[0:8, 0:8].copy()
    M_s1_lo_b2 = np.zeros((8, 8), dtype=np.int64)
    M_s1_lo_b2[0:8, 0:4] = PT[0:8, 8:12]

    M_s1_hi_b0 = np.zeros((8, 8), dtype=np.int64)
    M_s1_hi_b0[0:4, 0:8] = PT[8:12, 0:8]

    M_s1_hi_b2 = np.zeros((8, 8), dtype=np.int64)
    M_s1_hi_b2[0:4, 0:4] = PT[8:12, 8:12]
    M_s1_hi_b2[0:4, 4:8] = np.eye(4, dtype=np.int64)  # FUSED ^ rR[11:8]!

    A_S1_LO_B0 = pack_gf2_mat8(M_s1_lo_b0)
    A_S1_LO_B2 = pack_gf2_mat8(M_s1_lo_b2)
    A_S1_HI_B0 = pack_gf2_mat8(M_s1_hi_b0)
    A_S1_HI_B2 = pack_gf2_mat8(M_s1_hi_b2)

    # Z3 Proof of 4-GFNI Packed Syndrome
    b0 = [z3.Bool(f"rL_{i}") for i in range(8)]
    b1 = [z3.Bool(f"rR_{i}") for i in range(8)]
    rL_hi = [z3.Bool(f"rL_{8+i}") for i in range(4)]
    rR_hi = [z3.Bool(f"rR_{8+i}") for i in range(4)]
    b2 = rL_hi + rR_hi
    rL = b0 + rL_hi
    rR = b1 + rR_hi

    s1_lo_gfni_0 = z3_gf2_affine_byte(b0, A_S1_LO_B0)
    s1_lo_gfni_2 = z3_gf2_affine_byte(b2, A_S1_LO_B2)
    s1_lo = [eval_lop3_z3(s1_lo_gfni_0[j], s1_lo_gfni_2[j], b1[j], 0x96) for j in range(8)]

    s1_hi_gfni_0 = z3_gf2_affine_byte(b0, A_S1_HI_B0)
    s1_hi_gfni_2 = z3_gf2_affine_byte(b2, A_S1_HI_B2)
    s1_hi = [z3.Xor(s1_hi_gfni_0[j], s1_hi_gfni_2[j]) for j in range(8)]

    solver = z3.Solver()
    diffs = []
    for row in range(12):
        spec: z3.BoolRef = rR[row]
        for col in range(12):
            if PT[row, col]:
                spec = z3.Xor(spec, rL[col])
        actual = s1_lo[row] if row < 8 else s1_hi[row - 8]
        diffs.append(actual != spec)
    # Also prove top 4 bits of s1_hi are identically 0!
    for j in range(4, 8):
        diffs.append(s1_hi[j] != z3.BoolVal(False))
    solver.add(z3.Or(*diffs))
    z3_ms_syn4 = z3_prove_unsat(solver, "G24_sys_4GFNI_syndrome")

    # Packed 2-block FastScan GFNI tables for G_sys = [I_12 | P]:
    # Input: z0 = m_a[7:0], z1 = m_b[7:0], z2 = (m_b[11:8] << 4) | m_a[11:8]
    # (a) 6-bit vpermb (4 sextets per 24D block; sextet 0 is literally z0/z1 -> 0 GFNI!)
    sex_lo, sex_hi_a, sex_hi_b = [], [], []
    for s_idx in range(4):
        sub = G_sys[:, 6 * s_idx : 6 * (s_idx + 1)].T  # (6, 12)
        M_lo = np.zeros((8, 8), dtype=np.int64)
        M_ha = np.zeros((8, 8), dtype=np.int64)
        M_hb = np.zeros((8, 8), dtype=np.int64)
        M_lo[:6, :8] = sub[:, :8]
        M_ha[:6, 0:4] = sub[:, 8:12]
        M_hb[:6, 4:8] = sub[:, 8:12]
        sex_lo.append(pack_gf2_mat8(M_lo))
        sex_hi_a.append(pack_gf2_mat8(M_ha))
        sex_hi_b.append(pack_gf2_mat8(M_hb))

    # (b) 4-bit vpshufb parity bytes (nibbles 0,1,2 are systematic; nibbles 3,4 in p_lo, nibble 5 in p_hi!)
    #     p_lo_a = gfni(z0, P_LO_0) ^ gfni(z2, P_LO_HA)
    #     p_hi_a = gfni(z0, P_HI_0) ^ gfni(z2, P_HI_HA)  [top 4 bits = 0!]
    #     p_lo_b = gfni(z1, P_LO_0) ^ gfni(z2, P_LO_HB)
    #     p_hi_b = gfni(z1, P_HI_0) ^ gfni(z2, P_HI_HB)  [top 4 bits = 0!]
    M_plo_0 = PT[0:8, 0:8].copy()
    M_plo_ha = np.zeros((8, 8), dtype=np.int64)
    M_plo_ha[0:8, 0:4] = PT[0:8, 8:12]
    M_plo_hb = np.zeros((8, 8), dtype=np.int64)
    M_plo_hb[0:8, 4:8] = PT[0:8, 8:12]

    M_phi_0 = np.zeros((8, 8), dtype=np.int64)
    M_phi_0[0:4, 0:8] = PT[8:12, 0:8]
    M_phi_ha = np.zeros((8, 8), dtype=np.int64)
    M_phi_ha[0:4, 0:4] = PT[8:12, 8:12]
    M_phi_hb = np.zeros((8, 8), dtype=np.int64)
    M_phi_hb[0:4, 4:8] = PT[8:12, 8:12]

    nib_mats = {
        "plo_0": pack_gf2_mat8(M_plo_0),
        "plo_ha": pack_gf2_mat8(M_plo_ha),
        "plo_hb": pack_gf2_mat8(M_plo_hb),
        "phi_0": pack_gf2_mat8(M_phi_0),
        "phi_ha": pack_gf2_mat8(M_phi_ha),
        "phi_hb": pack_gf2_mat8(M_phi_hb),
    }

    # Z3 proof of packed 2-block FastScan (both block a and block b, both sextet and nibble!)
    ma = [z3.Bool(f"ma_{i}") for i in range(12)]
    mb = [z3.Bool(f"mb_{i}") for i in range(12)]
    z0_z3 = ma[:8]
    z1_z3 = mb[:8]
    z2_z3 = ma[8:12] + mb[8:12]

    def gsys_spec(m_bits: list[z3.BoolRef]) -> list[z3.BoolRef]:
        out = []
        for col in range(24):
            acc: z3.BoolRef = z3.BoolVal(False)
            for row in range(12):
                if G_sys[row, col]:
                    acc = z3.Xor(acc, m_bits[row])
            out.append(acc)
        return out

    ca_spec = gsys_spec(ma)
    cb_spec = gsys_spec(mb)

    s_fs = z3.Solver()
    diffs = []
    # Check sextets for block a and b
    for s_idx in range(4):
        if s_idx == 0:
            bits_a = z0_z3[:6]
            bits_b = z1_z3[:6]
        else:
            ga0 = z3_gf2_affine_byte(z0_z3, sex_lo[s_idx])
            ga2 = z3_gf2_affine_byte(z2_z3, sex_hi_a[s_idx])
            bits_a = [z3.Xor(ga0[k], ga2[k]) for k in range(6)]
            gb1 = z3_gf2_affine_byte(z1_z3, sex_lo[s_idx])
            gb2 = z3_gf2_affine_byte(z2_z3, sex_hi_b[s_idx])
            bits_b = [z3.Xor(gb1[k], gb2[k]) for k in range(6)]
        for k in range(6):
            diffs.append(bits_a[k] != ca_spec[6 * s_idx + k])
            diffs.append(bits_b[k] != cb_spec[6 * s_idx + k])
    # Check 4-GFNI nibble parity for block a and b
    pa_lo = [z3.Xor(x, y) for x, y in zip(z3_gf2_affine_byte(z0_z3, nib_mats["plo_0"]), z3_gf2_affine_byte(z2_z3, nib_mats["plo_ha"]))]
    pa_hi = [z3.Xor(x, y) for x, y in zip(z3_gf2_affine_byte(z0_z3, nib_mats["phi_0"]), z3_gf2_affine_byte(z2_z3, nib_mats["phi_ha"]))]
    pb_lo = [z3.Xor(x, y) for x, y in zip(z3_gf2_affine_byte(z1_z3, nib_mats["plo_0"]), z3_gf2_affine_byte(z2_z3, nib_mats["plo_hb"]))]
    pb_hi = [z3.Xor(x, y) for x, y in zip(z3_gf2_affine_byte(z1_z3, nib_mats["phi_0"]), z3_gf2_affine_byte(z2_z3, nib_mats["phi_hb"]))]
    for k in range(8):
        diffs.append(pa_lo[k] != ca_spec[12 + k])
        diffs.append(pb_lo[k] != cb_spec[12 + k])
    for k in range(4):
        diffs.append(pa_hi[k] != ca_spec[20 + k])
        diffs.append(pb_hi[k] != cb_spec[20 + k])
    for k in range(4, 8):
        diffs.append(pa_hi[k] != z3.BoolVal(False))
        diffs.append(pb_hi[k] != z3.BoolVal(False))
    s_fs.add(z3.Or(*diffs))
    z3_ms_fs = z3_prove_unsat(s_fs, "G24_packed2block_FastScan")

    print(
        f"[S2] Systematic G24 4-GFNI syndrome (Z3={z3_ms_syn4}ms) & "
        f"packed 2-block FastScan sextet+nibble (Z3={z3_ms_fs}ms) PROVEN!"
    )

    return {
        "S1_4GFNI": {
            "lo_b0": A_S1_LO_B0,
            "lo_b2": A_S1_LO_B2,
            "hi_b0": A_S1_HI_B0,
            "hi_b2_fused": A_S1_HI_B2,
        },
        "FASTSCAN_SEXTET": {"lo": sex_lo, "hi_a": sex_hi_a, "hi_b": sex_hi_b},
        "FASTSCAN_NIBBLE": nib_mats,
        "z3_ms": {"syndrome_4gfni": z3_ms_syn4, "fastscan_packed2block": z3_ms_fs},
    }


# ---------------------------------------------------------------------------
# 3. Evolutionary + 3-Input Boyar-Peralta `lop3(0x96)` Linear SLP Superoptimizer
# ---------------------------------------------------------------------------
def _naive_xor2_count(targets: list[int]) -> int:
    return sum(max(0, t.bit_count() - 1) for t in targets)


def _naive_lop3_count(targets: list[int]) -> int:
    return sum((max(0, t.bit_count() - 1) + 1) // 2 for t in targets)


def _dist3_exact_capped(target: int, basis: list[int], pair_xors: set[int]) -> int:
    """Fast lower-bounded heuristic distance in 3-input XOR gates from basis to target:
      0: target in basis
      1: target = u ^ v or target = u ^ v ^ w (u,v,w in basis)
      2+: upper bound based on min Hamming weight of (target ^ x) for x in basis U pair_xors
    """
    if target in basis:
        return 0
    if target in pair_xors:
        return 1
    for b in basis:
        if (target ^ b) in pair_xors:
            return 1
    # Check 2-step bound: min residual weight when starting from any single basis element
    best_w = target.bit_count()
    for b in basis:
        w = (target ^ b).bit_count()
        best_w = min(best_w, w)
    # Each 3-XOR gate can eliminate at most 2 raw input bits (or 2 basis elements)
    return max(2, (best_w + 1) // 2)


def _peephole_compress_slp(
    n_inputs: int,
    gates: list[tuple[int, int, int]],
    target_masks: list[int],
) -> tuple[list[tuple[int, int, int]], list[int]]:
    """Peephole dead-gate elimination + 2-XOR-into-3-XOR fusion (fanout-1 collapse).
    Each gate is (a, b, c) where c == -1 denotes 2-input XOR (a ^ b), else 3-input lop3(a,b,c,0x96).
    """
    # Compute mask of every wire
    vals = [1 << i for i in range(n_inputs)]
    for a, b, c in gates:
        v = vals[a] ^ vals[b] ^ (0 if c == -1 else vals[c])
        vals.append(v)
    out_wires = [vals.index(t) for t in target_masks]

    # Iteratively fuse fanout-1 2-XOR gates into downstream 2-XOR gates!
    changed = True
    while changed:
        changed = False
        # Recompute fanout (including outputs)
        n_wires = n_inputs + len(gates)
        fanout = [0] * n_wires
        for w in out_wires:
            fanout[w] += 1
        for a, b, c in gates:
            fanout[a] += 1
            fanout[b] += 1
            if c != -1:
                fanout[c] += 1

        # Remove dead gates
        alive = [True] * len(gates)
        for gi in range(len(gates) - 1, -1, -1):
            w = n_inputs + gi
            if fanout[w] == 0:
                alive[gi] = False
                a, b, c = gates[gi]
                fanout[a] -= 1
                fanout[b] -= 1
                if c != -1:
                    fanout[c] -= 1
                changed = True

        # Fuse 2-XOR consumer with 2-XOR producer of fanout 1
        if not changed:
            for gi, (a, b, c) in enumerate(gates):
                if c != -1:
                    continue
                for idx_pos, src in enumerate((a, b)):
                    if src >= n_inputs and fanout[src] == 1:
                        pa, pb, pc = gates[src - n_inputs]
                        if pc == -1:
                            other = b if idx_pos == 0 else a
                            gates[gi] = (pa, pb, other)
                            alive[src - n_inputs] = False
                            changed = True
                            break
                if changed:
                    break

        if changed:
            remap = list(range(n_inputs))
            new_gates = []
            for gi, g in enumerate(gates):
                if alive[gi]:
                    remap.append(n_inputs + len(new_gates))
                    a, b, c = g
                    new_gates.append((remap[a], remap[b], -1 if c == -1 else remap[c]))
                else:
                    remap.append(-1)
            gates = new_gates
            out_wires = [remap[w] for w in out_wires]

    # Verify exactness
    vals = [1 << i for i in range(n_inputs)]
    for a, b, c in gates:
        vals.append(vals[a] ^ vals[b] ^ (0 if c == -1 else vals[c]))
    for idx, t in enumerate(target_masks):
        assert vals[out_wires[idx]] == t
    return gates, out_wires


def _synthesize_once_lop3(
    n_inputs: int,
    target_masks: list[int],
    rng: random.Random,
    allow_triple_intermediate: bool = True,
    noise: float = 0.0,
    prefer_3in_weight: float = 0.05,
    max_cand_triples: int = 350,
) -> tuple[list[tuple[int, int, int]], list[int]]:
    """One randomized trajectory of 3-input Boyar-Peralta SLP synthesis."""
    basis = [1 << i for i in range(n_inputs)]
    basis_map = {v: i for i, v in enumerate(basis)}
    gates: list[tuple[int, int, int]] = []
    remaining = [t for t in set(target_masks) if t not in basis_map]

    # Maintain set of pair XORs of current basis
    pair_xors: dict[int, tuple[int, int]] = {}
    for i in range(len(basis)):
        for j in range(i + 1, len(basis)):
            v = basis[i] ^ basis[j]
            if v not in pair_xors:
                pair_xors[v] = (i, j)

    def add_gate(a: int, b: int, c: int) -> int:
        v = basis[a] ^ basis[b] ^ (0 if c == -1 else basis[c])
        idx = len(basis)
        basis.append(v)
        basis_map[v] = idx
        gates.append((a, b, c))
        for i in range(idx):
            pv = basis[i] ^ v
            if pv not in pair_xors:
                pair_xors[pv] = (i, idx)
        return v

    while remaining:
        # 1. Greedy immediate completion: any target reachable in 1 gate (2-XOR or 3-XOR)!
        completed = False
        # Shuffle remaining order slightly when noise > 0 for evolutionary diversity
        order = list(remaining)
        if noise > 0:
            rng.shuffle(order)
        for t in order:
            if t in pair_xors:
                a, b = pair_xors[t]
                add_gate(a, b, -1)
                remaining.remove(t)
                completed = True
                break
            hit = None
            for idx_b, bv in enumerate(basis):
                need = t ^ bv
                if need in pair_xors:
                    pa, pb = pair_xors[need]
                    if idx_b != pa and idx_b != pb:
                        hit = (pa, pb, idx_b)
                        break
            if hit is not None:
                add_gate(*hit)
                remaining.remove(t)
                completed = True
                break
        if completed:
            continue

        # 2. Score candidate intermediate signals (pairs + targeted triples!)
        # Compute per-target bit support overlap to prioritize high-value pairs & triples
        best_cand: tuple[int, int, int] | None = None
        best_score = -1e18

        # Build candidate pool:
        # (a) All pairs in basis (O(B^2), tiny since B <= 35)
        cands: list[tuple[int, tuple[int, int, int]]] = []
        seen_v = set(basis_map.keys())
        for pv, (a, b) in pair_xors.items():
            if pv not in seen_v:
                cands.append((pv, (a, b, -1)))
                seen_v.add(pv)

        # (b) Targeted 3-input intermediates!
        # A 3-input intermediate z = u ^ v ^ w is super valuable when z is a sub-mask of >= 2 targets!
        if allow_triple_intermediate:
            # Sample triples biased toward pairs that occur as subsets of multiple remaining targets
            triple_scores: list[tuple[int, int, tuple[int, int, int]]] = []
            # Score every basis wire by how many remaining targets share bits with it
            for pv, (a, b) in pair_xors.items():
                # Pick a 3rd wire c that reduces residual weight on multiple targets
                # Fast proxy: overlap count across remaining targets
                overlap_pair = sum(1 for t in remaining if (t & pv) == pv)
                if overlap_pair >= 2 or (pv.bit_count() <= 3 and len(cands) < 250):
                    # Try adding a third basis wire c
                    for c_idx in range(len(basis)):
                        if c_idx == a or c_idx == b:
                            continue
                        zv = pv ^ basis[c_idx]
                        if zv in seen_v or zv == 0:
                            continue
                        ov = sum(1 for t in remaining if (t & zv) == zv)
                        if ov >= 2:
                            triple_scores.append((ov, zv, (a, b, c_idx)))
            triple_scores.sort(key=lambda x: x[0], reverse=True)
            for _ov, zv, g in triple_scores[:max_cand_triples]:
                if zv not in seen_v:
                    cands.append((zv, g))
                    seen_v.add(zv)

            # Also sample random 3-input XORs of basis elements for evolutionary escape
            if noise > 0 and len(basis) >= 3:
                for _ in range(80):
                    a, b, c_idx = rng.sample(range(len(basis)), 3)
                    zv = basis[a] ^ basis[b] ^ basis[c_idx]
                    if zv not in seen_v and zv != 0:
                        cands.append((zv, (a, b, c_idx)))
                        seen_v.add(zv)

        # Evaluate candidates using exact 1-step lookahead (how many remaining targets become
        # distance-1 reachable after adding zv, plus residual weight reduction!)
        pair_set = set(pair_xors.keys())
        for zv, g in cands:
            # New pair XORs introduced by zv are {zv ^ b for b in basis}
            new_one_step = 0
            # Residual distance proxy: how much total Hamming weight drops
            res_gain = 0.0
            for t in remaining:
                tz = t ^ zv
                # Does zv make t reachable in 1 gate (either tz in basis or tz in pair_set)?
                if tz in basis_map or tz in pair_set:
                    new_one_step += 1
                    res_gain += 4.0
                else:
                    # Also check if t ^ zv ^ b in basis (already covered by tz in pair_set!)
                    # Otherwise measure best Hamming weight reduction using zv
                    # Count how many 1-bits of t match zv vs extra bits introduced
                    before_w = t.bit_count()
                    after_w = tz.bit_count()
                    if after_w < before_w:
                        res_gain += (before_w - after_w) * 1.15
            # Tie-breaker: prefer 3-input intermediate when equally good (more compression per gate!)
            is_3in = 1.0 if g[2] != -1 else 0.0
            score = new_one_step * 5.5 + res_gain + prefer_3in_weight * is_3in
            if noise > 0:
                score += rng.gauss(0.0, noise)
            if score > best_score:
                best_score = score
                best_cand = g

        assert best_cand is not None
        add_gate(*best_cand)

    return _peephole_compress_slp(n_inputs, gates, target_masks)


def _synthesize_once_lop3_pair_output(
    n_inputs_L: int,
    target_masks_L: list[int],
    rng: random.Random,
    noise: float = 0.0,
    prefer_3in_weight: float = 0.15,
    max_cand_triples: int = 400,
) -> tuple[list[tuple[int, int, int]], list[int]]:
    """Synthesize s[j] = (M_L * r_L)[j] ^ r_R[j] by building a 3-input lop3 intermediate
    basis B over r_L[0..n_L-1] such that EVERY row target_masks_L[j] is a PAIR u ^ v in B
    (or single wire u in B), then fusing r_R[j] directly into the final output lop3(u, v, r_R[j], 0x96)!
    Input wire layout: 0..n_L-1 = r_L, n_L..n_L+m-1 = r_R.
    """
    m_out = len(target_masks_L)
    basis = [1 << i for i in range(n_inputs_L)]
    basis_map = {v: i for i, v in enumerate(basis)}
    # Intermediate gates only reference wires in r_L + earlier intermediates.
    # Remap intermediate wire indices after synthesis so inputs are 0..(n_L + m_out - 1).
    inter_gates: list[tuple[int, int, int]] = []
    out_specs: dict[int, tuple[int, int]] = {}  # target_mask -> (a, b) with b==-1 if single wire

    pair_xors: dict[int, tuple[int, int]] = {}
    for i in range(len(basis)):
        for j in range(i + 1, len(basis)):
            v = basis[i] ^ basis[j]
            if v not in pair_xors:
                pair_xors[v] = (i, j)

    remaining = []
    for t in set(target_masks_L):
        if t in basis_map:
            out_specs[t] = (basis_map[t], -1)
        elif t in pair_xors:
            out_specs[t] = pair_xors[t]
        else:
            remaining.append(t)

    def add_inter(a: int, b: int, c: int) -> None:
        v = basis[a] ^ basis[b] ^ (0 if c == -1 else basis[c])
        idx = len(basis)
        basis.append(v)
        basis_map[v] = idx
        inter_gates.append((a, b, c))
        for i in range(idx):
            pv = basis[i] ^ v
            if pv not in pair_xors:
                pair_xors[pv] = (i, idx)

    while remaining:
        # Check if any remaining target is now a pair (or single) in basis!
        newly_done = [t for t in remaining if t in basis_map or t in pair_xors]
        if newly_done:
            for t in newly_done:
                out_specs[t] = (basis_map[t], -1) if t in basis_map else pair_xors[t]
                remaining.remove(t)
            continue

        # Candidate pool: pairs + targeted triples in basis
        cands: list[tuple[int, tuple[int, int, int]]] = []
        seen_v = set(basis_map.keys())
        for pv, (a, b) in pair_xors.items():
            if pv not in seen_v:
                cands.append((pv, (a, b, -1)))
                seen_v.add(pv)

        # Every triple u ^ v ^ w such that t ^ (u ^ v ^ w) is ALREADY in basis resolves t immediately!
        urgent_triples: list[tuple[int, int, tuple[int, int, int]]] = []
        for t in remaining:
            for b_idx, bv in enumerate(basis):
                need = t ^ bv  # if we build zv == need, then t = zv ^ bv is a PAIR!
                if need in seen_v:
                    continue
                # Check if need = x ^ y ^ z (i.e. need ^ z in pair_xors)
                for c_idx, cv in enumerate(basis):
                    rem2 = need ^ cv
                    if rem2 in pair_xors:
                        pa, pb = pair_xors[rem2]
                        if c_idx != pa and c_idx != pb:
                            urgent_triples.append((need, (pa, pb, c_idx)))
                            break
        # Deduplicate urgent triples
        for zv, g in urgent_triples:
            if zv not in seen_v:
                cands.append((zv, g))
                seen_v.add(zv)

        # Also overlap-scored triples
        triple_scores: list[tuple[int, int, tuple[int, int, int]]] = []
        for pv, (a, b) in pair_xors.items():
            ov_p = sum(1 for t in remaining if (t & pv) == pv)
            if ov_p >= 2:
                for c_idx in range(len(basis)):
                    if c_idx == a or c_idx == b:
                        continue
                    zv = pv ^ basis[c_idx]
                    if zv in seen_v or zv == 0:
                        continue
                    ov = sum(1 for t in remaining if (t & zv) == zv)
                    if ov >= 2:
                        triple_scores.append((ov, zv, (a, b, c_idx)))
        triple_scores.sort(key=lambda x: x[0], reverse=True)
        for _ov, zv, g in triple_scores[:max_cand_triples]:
            if zv not in seen_v:
                cands.append((zv, g))
                seen_v.add(zv)

        if noise > 0 and len(basis) >= 3:
            for _ in range(80):
                a, b, c_idx = rng.sample(range(len(basis)), 3)
                zv = basis[a] ^ basis[b] ^ basis[c_idx]
                if zv not in seen_v and zv != 0:
                    cands.append((zv, (a, b, c_idx)))
                    seen_v.add(zv)

        # Score candidates: how many remaining targets become a PAIR (zv ^ b == t) immediately!
        pair_set = set(pair_xors.keys())
        best_cand: tuple[int, int, int] | None = None
        best_score = -1e18
        for zv, g in cands:
            now_pair = 0
            now_triple = 0
            res_gain = 0.0
            for t in remaining:
                tz = t ^ zv
                if tz == 0 or tz in basis_map:
                    now_pair += 1
                    res_gain += 6.0
                elif tz in pair_set:
                    now_triple += 1
                    res_gain += 2.2
                else:
                    bw = t.bit_count()
                    aw = tz.bit_count()
                    if aw < bw:
                        res_gain += (bw - aw) * 0.9
            is_3in = 1.0 if g[2] != -1 else 0.0
            score = now_pair * 9.0 + now_triple * 2.5 + res_gain + prefer_3in_weight * is_3in
            if noise > 0:
                score += rng.gauss(0.0, noise)
            if score > best_score:
                best_score = score
                best_cand = g

        assert best_cand is not None
        add_inter(*best_cand)

    # Assemble full gate list over inputs [r_L[0..n_L-1], r_R[0..m_out-1]]:
    # Intermediates sit at wire indices (n_L + m_out) .. (n_L + m_out + len(inter_gates) - 1)
    def remap_L(w: int) -> int:
        return w if w < n_inputs_L else (w + m_out)

    full_gates: list[tuple[int, int, int]] = []
    for a, b, c in inter_gates:
        full_gates.append((remap_L(a), remap_L(b), -1 if c == -1 else remap_L(c)))
    full_target_masks = [target_masks_L[j] | (1 << (n_inputs_L + j)) for j in range(m_out)]
    for j, tL in enumerate(target_masks_L):
        a, b = out_specs[tL]
        rR_wire = n_inputs_L + j
        if b == -1:
            full_gates.append((remap_L(a), rR_wire, -1))
        else:
            full_gates.append((remap_L(a), remap_L(b), rR_wire))
    return _peephole_compress_slp(n_inputs_L + m_out, full_gates, full_target_masks)


def superopt_lop3_linear_map(
    name: str,
    M: np.ndarray,
    n_restarts: int = 36,
    seed: int = 20260409,
    syndrome_split_L: int | None = None,
) -> dict[str, Any]:
    """Evolutionary multi-start 3-input `lop3(0x96)` SLP superoptimizer + Z3 SMT proof."""
    m_out, n_in = M.shape
    target_masks = [sum(int(M[r, c]) << c for c in range(n_in)) for r in range(m_out)]
    naive_xor2 = _naive_xor2_count(target_masks)
    naive_lop3 = _naive_lop3_count(target_masks)

    rng = random.Random(seed)
    best_gates: list[tuple[int, int, int]] | None = None
    best_outs: list[int] | None = None
    best_key = (10**9, 10**9)

    def circuit_depth(gates: list[tuple[int, int, int]]) -> int:
        depths = [0] * n_in
        for a, b, c in gates:
            da = depths[a]
            db = depths[b]
            dc = 0 if c == -1 else depths[c]
            depths.append(1 + max(da, db, dc))
        return max(depths) if depths else 0

    for trial in range(n_restarts):
        noise = 0.0 if trial == 0 else (0.15 if trial < 12 else (0.45 if trial < 32 else 0.9))
        allow_3 = trial % 5 != 4
        pref3 = rng.choice([0.0, 0.05, 0.25, 0.6])
        if syndrome_split_L is not None:
            tL = [sum(int(M[r, c]) << c for c in range(syndrome_split_L)) for r in range(m_out)]
            gates, outs = _synthesize_once_lop3_pair_output(
                syndrome_split_L, tL, rng, noise=noise, prefer_3in_weight=pref3
            )
        else:
            gates, outs = _synthesize_once_lop3(
                n_in, target_masks, rng, allow_triple_intermediate=allow_3, noise=noise, prefer_3in_weight=pref3
            )
        key = (len(gates), circuit_depth(gates))
        if key < best_key:
            best_key = key
            best_gates = gates
            best_outs = outs

    assert best_gates is not None and best_outs is not None

    # Formal Z3 SMT Equivalence Proof (symbolic n_in bits -> m_out bits, strictly unsat!)
    x_z3 = [z3.Bool(f"{name}_x_{i}") for i in range(n_in)]
    wires = list(x_z3)
    for a, b, c in best_gates:
        if c == -1:
            wires.append(z3.Xor(wires[a], wires[b]))
        else:
            wires.append(eval_lop3_z3(wires[a], wires[b], wires[c], 0x96))

    solver = z3.Solver()
    diffs = []
    for r in range(m_out):
        spec: z3.BoolRef = z3.BoolVal(False)
        for c in range(n_in):
            if int(M[r, c]) & 1:
                spec = z3.Xor(spec, x_z3[c])
        diffs.append(wires[best_outs[r]] != spec)
    solver.add(z3.Or(*diffs))
    z3_ms = z3_prove_unsat(solver, f"SLP_lop3_{name}")

    n_3in = sum(1 for _, _, c in best_gates if c != -1)
    n_2in = len(best_gates) - n_3in
    print(
        f"[S3] {name:16s}: {len(best_gates):2d} ops ({n_3in} lop3 + {n_2in} xor2), "
        f"depth={best_key[1]} | naive_xor2={naive_xor2} ({naive_xor2/len(best_gates):.2f}x fewer!) "
        f"| naive_lop3={naive_lop3} | Z3 unsat={z3_ms}ms"
    )
    return {
        "name": name,
        "n_inputs": n_in,
        "n_outputs": m_out,
        "op_count": len(best_gates),
        "lop3_count": n_3in,
        "xor2_count": n_2in,
        "depth": best_key[1],
        "naive_xor2_count": naive_xor2,
        "naive_lop3_count": naive_lop3,
        "compression_vs_naive_xor2": round(naive_xor2 / len(best_gates), 3),
        "gates": [[a, b, c] for (a, b, c) in best_gates],
        "output_wires": best_outs,
        "z3_unsat_ms": z3_ms,
    }


# ---------------------------------------------------------------------------
# 4. Exact `lop3.b32` / `vpternlogd` Nonlinear CSA 12-Bit Popcount Thresholds
# ---------------------------------------------------------------------------
def synthesize_and_prove_lop3_popcnt12() -> dict[str, Any]:
    """Synthesize and Z3-prove branchless bit-sliced 12-bit CSA popcount threshold circuits:
      - wt(s[0..11]) <= 3  (17 lop3 ops!)
      - wt(s[0..11]) <= 2  (19 lop3 ops! or +2 reusing wt<=3 intermediates -> 19 total for BOTH!)

    Every single gate is (dst, a, b, c, imm8) using Intel/PTX lop3 truth table (a=bit2, b=bit1, c=bit0).
    """
    # Truth table helper: compute imm8 from Python lambda (a,b,c) -> 0/1
    def imm(fn) -> int:
        v = 0
        for idx in range(8):
            a = (idx >> 2) & 1
            b = (idx >> 1) & 1
            c = idx & 1
            if fn(a, b, c):
                v |= 1 << idx
        return v

    IMM_XOR3 = imm(lambda a, b, c: a ^ b ^ c)               # 0x96
    IMM_MAJ3 = imm(lambda a, b, c: (a & b) | (a & c) | (b & c))  # 0xE8
    IMM_OR3  = imm(lambda a, b, c: a | b | c)               # 0xFE
    IMM_AND2 = imm(lambda a, b, c: a & b)                   # 0xC0 (uses a,b; c ignored)
    IMM_XOR2 = imm(lambda a, b, c: a ^ b)                   # 0x3C
    IMM_GE4_PART = imm(lambda a, b, c: a | (b & c))         # 0xF8 = twoA | (anyA & anyB)
    IMM_NOR2 = imm(lambda a, b, c: 1 ^ (a | b))             # 0x03 = ~(a | b) -> le3 = ~(t1 | twoB)
    # Wait: fuse ~(twoA | twoB | (anyA & anyB)) AND ~(c1 & c0) cleanly!
    # Check: ge4 = twoB | (twoA | (anyA & anyB)) = t1 | twoB.
    # Let anyAB = anyA | anyB. Wait: when ge4==0 (at most 1 of k0..k5 is 1),
    # weight = 2*anyAB + c0! So wt <= 2 iff !ge4 & !(anyAB & c0)!
    # Can we compute le2 directly from (t1, twoB, ...) ?
    # Wait: le3 = ~(t1 | twoB) [1 op];
    # For le2: let anyAB_and_c0 = (anyA | anyB) & c0 = lop3(anyA, anyB, c0, 0xA8? Wait: (a|b)&c = 0xA8!).
    # CHECK THAT!!
    #   (a | b) & c  is a SINGLE 3-input lop3 instruction!
    #   AND le2 = ~(t1 | twoB | anyAB_and_c0) = lop3(t1, twoB, anyAB_and_c0, 0x01) — ONE SINGLE lop3!!
    # WAIT A SECOND!! COUNT THAT!!
    #   1..8:   4 Full Adders on (s0..s11) -> (u0..u3)[w1], (k0..k3)[w2]         (8 lop3: 0x96, 0xE8)
    #   9..10:  1 Full Adder on (u0, u1, u2) -> (v0)[w1], (k4)[w2]              (2 lop3: 0x96, 0xE8)
    #   11:     k5 = v0 & u3 (w2)                                               (1 op: 0xC0 or AND)
    #   12..13: anyA = OR3(k0,k1,k2), twoA = MAJ3(k0,k1,k2)                     (2 lop3: 0xFE, 0xE8)
    #   14..15: anyB = OR3(k3,k4,k5), twoB = MAJ3(k3,k4,k5)                     (2 lop3: 0xFE, 0xE8)
    #   16:     t1 = twoA | (anyA & anyB)                                       (1 lop3: 0xF8)
    #   --- FOR le3 ONLY: ---
    #   17:     le3 = ~(t1 | twoB)                                              (1 op: ~t1 & ~twoB)
    #   --- FOR le2 (sharing 1..16!): ---
    #   17:     c0 = v0 ^ u3                                                    (1 op: XOR)
    #   18:     p3 = (anyA | anyB) & c0                                         (1 lop3: 0xA8!)
    #   19:     le2 = ~(t1 | twoB | p3)                                         (1 lop3: 0x01!)
    #
    # WAIT A SECOND!
    #   le3 alone  = 17 ops (15 pure 3-input lop3 + 2 binary ops)!
    #   le2 alone  = 19 ops (17 pure 3-input lop3 + 2 binary ops)!
    #   BOTH le3 & le2 together = 20 ops!
    IMM_OR2_AND = imm(lambda a, b, c: (a | b) & c)          # 0xA8
    IMM_NOR3 = imm(lambda a, b, c: 1 ^ (a | b | c))         # 0x01
    assert IMM_XOR3 == 0x96 and IMM_MAJ3 == 0xE8 and IMM_OR3 == 0xFE
    assert IMM_GE4_PART == 0xF8 and IMM_OR2_AND == 0xA8 and IMM_NOR3 == 0x01 and IMM_NOR2 == 0x03

    # Build gate list (inputs are wires 0..11 = s0..s11):
    # Each entry: (name, a, b, c, imm8)
    gates_common = [
        ("u0", 0, 1, 2, IMM_XOR3),      # 12
        ("k0", 0, 1, 2, IMM_MAJ3),      # 13
        ("u1", 3, 4, 5, IMM_XOR3),      # 14
        ("k1", 3, 4, 5, IMM_MAJ3),      # 15
        ("u2", 6, 7, 8, IMM_XOR3),      # 16
        ("k2", 6, 7, 8, IMM_MAJ3),      # 17
        ("u3", 9, 10, 11, IMM_XOR3),    # 18
        ("k3", 9, 10, 11, IMM_MAJ3),    # 19
        ("v0", 12, 14, 16, IMM_XOR3),   # 20: u0 ^ u1 ^ u2
        ("k4", 12, 14, 16, IMM_MAJ3),   # 21: maj(u0, u1, u2)
        ("k5", 20, 18, 0, IMM_AND2),    # 22: v0 & u3
        ("anyA", 13, 15, 17, IMM_OR3),  # 23: k0 | k1 | k2
        ("twoA", 13, 15, 17, IMM_MAJ3), # 24: maj(k0, k1, k2)
        ("anyB", 19, 21, 22, IMM_OR3),  # 25: k3 | k4 | k5
        ("twoB", 19, 21, 22, IMM_MAJ3), # 26: maj(k3, k4, k5)
        ("t1", 24, 23, 25, IMM_GE4_PART), # 27: twoA | (anyA & anyB)
    ]
    gate_le3 = ("le3", 27, 26, 0, IMM_NOR2)   # 28: ~(t1 | twoB)
    gates_le2_ext = [
        ("c0", 20, 18, 0, IMM_XOR2),          # 29: v0 ^ u3
        ("p3", 23, 25, 29, IMM_OR2_AND),      # 30: (anyA | anyB) & c0
        ("le2", 27, 26, 30, IMM_NOR3),        # 31: ~(t1 | twoB | p3)
    ]
    all_gates = gates_common + [gate_le3] + gates_le2_ext

    # 1. Exhaustive 4096-input integer check
    for mask in range(4096):
        w = [(mask >> i) & 1 for i in range(12)]
        for _nm, a, b, c, im in all_gates:
            w.append(eval_lop3_int(w[a], w[b], w[c], im) & 1)
        wt = mask.bit_count()
        assert w[28] == (1 if wt <= 3 else 0), f"le3 mismatch at mask={mask:#x} wt={wt}"
        assert w[31] == (1 if wt <= 2 else 0), f"le2 mismatch at mask={mask:#x} wt={wt}"

    # 2. Formal Z3 SMT Proof (`z3.unsat`) over symbolic 12-bit input!
    s_bits = [z3.Bool(f"s_{i}") for i in range(12)]
    wires = list(s_bits)
    for _nm, a, b, c, im in all_gates:
        wires.append(eval_lop3_z3(wires[a], wires[b], wires[c], im))
    wt_z3 = z3.Sum([z3.If(b, 1, 0) for b in s_bits])
    solver = z3.Solver()
    solver.add(z3.Or(wires[28] != (wt_z3 <= 3), wires[31] != (wt_z3 <= 2)))
    z3_ms = z3_prove_unsat(solver, "CSA_lop3_popcnt12_le2_le3")

    print(
        f"[S4] Branchless CSA lop3 popcnt12: le3={len(gates_common)+1} ops, "
        f"le2={len(gates_common)+3} ops, both={len(all_gates)} ops | Z3 unsat={z3_ms}ms"
    )
    return {
        "le3_op_count": len(gates_common) + 1,
        "le2_op_count": len(gates_common) + 3,
        "joint_op_count": len(all_gates),
        "le3_wire": 28,
        "le2_wire": 31,
        "gates": [{"name": nm, "a": a, "b": b, "c": c, "imm8": im} for nm, a, b, c, im in all_gates],
        "z3_unsat_ms": z3_ms,
    }


# ---------------------------------------------------------------------------
# Emit C++20 / AVX-512 + CUDA sm_89 Header `alien_superopt_tables.hpp`
# ---------------------------------------------------------------------------
def emit_slp_cpp_macro(
    fn_name: str,
    slp: dict[str, Any],
    mode: str,  # "avx512" | "cuda_ptx" | "scalar_u32"
) -> str:
    """Emit an inline C++20 / CUDA function executing a superoptimized lop3/vpternlogd SLP."""
    n_in = slp["n_inputs"]
    n_out = slp["n_outputs"]
    gates = slp["gates"]
    outs = slp["output_wires"]

    lines: list[str] = []
    if mode == "avx512":
        lines.append(f"static inline void {fn_name}_avx512(const __m512i in[{n_in}], __m512i out[{n_out}]) {{")
        for i in range(n_in):
            lines.append(f"    const __m512i w{i} = in[{i}];")
        for gi, (a, b, c) in enumerate(gates):
            wi = n_in + gi
            if c == -1:
                lines.append(f"    const __m512i w{wi} = _mm512_xor_si512(w{a}, w{b});")
            else:
                lines.append(f"    const __m512i w{wi} = _mm512_ternarylogic_epi32(w{a}, w{b}, w{c}, 0x96);")
        for oi, w in enumerate(outs):
            lines.append(f"    out[{oi}] = w{w};")
        lines.append("}")
    elif mode == "cuda_ptx":
        lines.append(f"__device__ __forceinline__ void {fn_name}_lop3(const uint32_t in[{n_in}], uint32_t out[{n_out}]) {{")
        for i in range(n_in):
            lines.append(f"    const uint32_t w{i} = in[{i}];")
        for gi, (a, b, c) in enumerate(gates):
            wi = n_in + gi
            if c == -1:
                lines.append(f"    const uint32_t w{wi} = w{a} ^ w{b};")
            else:
                lines.append(f"    const uint32_t w{wi} = lop3_96(w{a}, w{b}, w{c});")
        for oi, w in enumerate(outs):
            lines.append(f"    out[{oi}] = w{w};")
        lines.append("}")
    else:
        lines.append(f"static inline void {fn_name}_u64(const uint64_t in[{n_in}], uint64_t out[{n_out}]) {{")
        for i in range(n_in):
            lines.append(f"    const uint64_t w{i} = in[{i}];")
        for gi, (a, b, c) in enumerate(gates):
            wi = n_in + gi
            if c == -1:
                lines.append(f"    const uint64_t w{wi} = w{a} ^ w{b};")
            else:
                lines.append(f"    const uint64_t w{wi} = w{a} ^ w{b} ^ w{c};")
        for oi, w in enumerate(outs):
            lines.append(f"    out[{oi}] = w{w};")
        lines.append("}")
    return "\n".join(lines)


def fmt_u64(v: int) -> str:
    return f"0x{v:016X}ULL"


def main() -> None:
    data = json.loads(LATTICE_JSON.read_text(encoding="utf-8"))
    G_mog = np.array(data["Leech24"]["G_golay"], dtype=np.int64) & 1
    G_rref, _piv, nonpiv = gf2_rref(G_mog)
    P = G_rref[:, nonpiv] & 1  # 12x12 self-dual parity matrix (P @ P.T == I mod 2)

    # S1: Dual-distance-optimal subcodes [24, 8, 8] and [24, 11, 8]
    s1 = synthesize_optimal_subcodes(G_mog, P)

    # S2: Systematic byte-aligned packed G24 GFNI tables
    s2 = synthesize_systematic_g24_gfni(P)

    # S3: Superoptimized 3-input lop3(0x96) linear SLPs
    # Build H6 6->6 parity matrix over F2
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
    H6_par = H6_bin[6:12, :6].copy()  # 6x6

    I12 = np.eye(12, dtype=np.int64)
    H_sys = np.concatenate([P.T, I12], axis=1) & 1  # 12x24

    slp_h6 = superopt_lop3_linear_map("H6_parity", H6_par, n_restarts=48, seed=101)
    slp_g24_par = superopt_lop3_linear_map("G24_parity_PT", P.T, n_restarts=120, seed=202)
    slp_g24_dual = superopt_lop3_linear_map("G24_dual_P", P, n_restarts=120, seed=303)
    slp_g24_syn = superopt_lop3_linear_map("G24_syndrome", H_sys, n_restarts=120, seed=404, syndrome_split_L=12)

    # S4: Branchless CSA lop3 popcnt12 (le3 & le2)
    s4 = synthesize_and_prove_lop3_popcnt12()

    # Save structured JSON
    results = {
        "subcodes": s1,
        "systematic_g24_gfni": s2,
        "slp_lop3": {
            "H6_parity": slp_h6,
            "G24_parity_PT": slp_g24_par,
            "G24_dual_P": slp_g24_dual,
            "G24_syndrome": slp_g24_syn,
        },
        "csa_popcnt12_lop3": s4,
        "z3_all_unsat": True,
    }
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    CPP_DIR.mkdir(parents=True, exist_ok=True)
    (BENCH_DIR / "alien_superopt_results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    # Emit alien_superopt_tables.hpp (shared by AVX-512 C++20 benches)
    G8_rows_u32 = [sum(int(s1["G8_sys"][r][c]) << c for c in range(24)) for r in range(8)]
    G11_rows_u32 = [sum(int(s1["G11_sys"][r][c]) << c for c in range(24)) for r in range(11)]
    G24_sys_rows_u32 = [(1 << r) | (sum(int(P[r, c]) << (12 + c) for c in range(12))) for r in range(12)]

    hpp = f"""#pragma once
// Auto-generated by superopt_alien_isa.py — Z3 SMT (unsat) formally verified Alien Silicon
// GFNI + vpternlogd(0x96) + lop3.b32 superoptimized tables & straight-line programs.
#include <cstdint>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace alien_superopt {{

// ============================================================================
// 1. Dual-Distance-Optimal (d_perp = 4) Sub-0.5-bit Golay Subcode [24, 8, 8]
//    Rate = 0.3333 bits/dim (1 byte/24D, 32 B/768D), systematic [I_8 | Q_8x16]
// ============================================================================
static constexpr uint32_t G8_SYS_ROWS[8] = {{
    {", ".join(f"0x{v:06X}U" for v in G8_rows_u32)}
}};
// 6-bit vpermb sextet expansion: sextet 0 = m (0 GFNI!), sextets 1..3 = 3 GFNI!
alignas(64) static constexpr uint64_t GFNI_G8_SEXTET[4] = {{
    {", ".join(fmt_u64(v) for v in s1["G8_A_sextets"])}
}};
// 4-bit vpshufb byte-pair expansion: byte 0 = m (0 GFNI!), bytes 1..2 = 2 GFNI!
alignas(64) static constexpr uint64_t GFNI_G8_BYTE[3] = {{
    {", ".join(fmt_u64(v) for v in s1["G8_A_bytes"])}
}};
// Zero-mask nibble expansion (bits 4..7 = 0):
alignas(64) static constexpr uint64_t GFNI_G8_NIBBLE[6] = {{
    {", ".join(fmt_u64(v) for v in s1["G8_A_nibbles"])}
}};

// ============================================================================
// 1b. Dual-Distance-Optimal (d_perp = 4) Sub-0.5-bit Golay Subcode [24, 11, 8]
//     Rate = 0.4583 bits/dim (44 B/768D), beats CP-0.5b (48 B) with 8.3% fewer bytes!
// ============================================================================
static constexpr uint32_t G11_SYS_ROWS[11] = {{
    {", ".join(f"0x{v:06X}U" for v in G11_rows_u32)}
}};
alignas(64) static constexpr uint64_t GFNI_G11_SEXTET_LO[4]   = {{{", ".join(fmt_u64(v) for v in s1["G11_sextet_mats"]["lo"])}}};
alignas(64) static constexpr uint64_t GFNI_G11_SEXTET_HI_A[4] = {{{", ".join(fmt_u64(v) for v in s1["G11_sextet_mats"]["hi_a"])}}};
alignas(64) static constexpr uint64_t GFNI_G11_SEXTET_HI_B[4] = {{{", ".join(fmt_u64(v) for v in s1["G11_sextet_mats"]["hi_b"])}}};

// ============================================================================
// 2. Systematic Byte-Aligned Packed Golay G24 = [I_12 | P]
//    4-GFNI + 2-TERNLOG/XOR Syndrome (ZERO scatter GFNI ops in BDD!)
// ============================================================================
static constexpr uint32_t G24_SYS_ROWS[12] = {{
    {", ".join(f"0x{v:06X}U" for v in G24_sys_rows_u32)}
}};
static constexpr uint64_t GFNI_SYS_S1_LO_B0       = {fmt_u64(s2["S1_4GFNI"]["lo_b0"])};
static constexpr uint64_t GFNI_SYS_S1_LO_B2       = {fmt_u64(s2["S1_4GFNI"]["lo_b2"])};
static constexpr uint64_t GFNI_SYS_S1_HI_B0       = {fmt_u64(s2["S1_4GFNI"]["hi_b0"])};
static constexpr uint64_t GFNI_SYS_S1_HI_B2_FUSED = {fmt_u64(s2["S1_4GFNI"]["hi_b2_fused"])};

// Packed 2-block (z0=m_a[7:0], z1=m_b[7:0], z2=(m_b[11:8]<<4)|m_a[11:8]) FastScan GFNI tables:
alignas(64) static constexpr uint64_t GFNI_G24_FS_SEXTET_LO[4]   = {{{", ".join(fmt_u64(v) for v in s2["FASTSCAN_SEXTET"]["lo"])}}};
alignas(64) static constexpr uint64_t GFNI_G24_FS_SEXTET_HI_A[4] = {{{", ".join(fmt_u64(v) for v in s2["FASTSCAN_SEXTET"]["hi_a"])}}};
alignas(64) static constexpr uint64_t GFNI_G24_FS_SEXTET_HI_B[4] = {{{", ".join(fmt_u64(v) for v in s2["FASTSCAN_SEXTET"]["hi_b"])}}};

static constexpr uint64_t GFNI_G24_FS_PLO_0  = {fmt_u64(s2["FASTSCAN_NIBBLE"]["plo_0"])};
static constexpr uint64_t GFNI_G24_FS_PLO_HA = {fmt_u64(s2["FASTSCAN_NIBBLE"]["plo_ha"])};
static constexpr uint64_t GFNI_G24_FS_PLO_HB = {fmt_u64(s2["FASTSCAN_NIBBLE"]["plo_hb"])};
static constexpr uint64_t GFNI_G24_FS_PHI_0  = {fmt_u64(s2["FASTSCAN_NIBBLE"]["phi_0"])};
static constexpr uint64_t GFNI_G24_FS_PHI_HA = {fmt_u64(s2["FASTSCAN_NIBBLE"]["phi_ha"])};
static constexpr uint64_t GFNI_G24_FS_PHI_HB = {fmt_u64(s2["FASTSCAN_NIBBLE"]["phi_hb"])};

// ============================================================================
// 3. Superoptimized 3-Input vpternlogd(0x96) Straight-Line Programs
//    (512 codewords in parallel per call on Zen 5 AVX-512!)
// ============================================================================
{emit_slp_cpp_macro("slp_h6_parity", slp_h6, "scalar_u32")}

{emit_slp_cpp_macro("slp_g24_parity", slp_g24_par, "scalar_u32")}

{emit_slp_cpp_macro("slp_g24_dual", slp_g24_dual, "scalar_u32")}

{emit_slp_cpp_macro("slp_g24_syndrome", slp_g24_syn, "scalar_u32")}

#if defined(__AVX512F__)
{emit_slp_cpp_macro("slp_h6_parity", slp_h6, "avx512")}

{emit_slp_cpp_macro("slp_g24_parity", slp_g24_par, "avx512")}

{emit_slp_cpp_macro("slp_g24_dual", slp_g24_dual, "avx512")}

{emit_slp_cpp_macro("slp_g24_syndrome", slp_g24_syn, "avx512")}

// 512-wide bit-sliced CSA vpternlogd 12-bit popcount <= 3 (17 ops) and <= 2 (19 ops)!
static inline __m512i csa_popcnt12_le3_avx512(const __m512i s[12]) {{
    const __m512i u0   = _mm512_ternarylogic_epi32(s[0], s[1], s[2], 0x96);
    const __m512i k0   = _mm512_ternarylogic_epi32(s[0], s[1], s[2], 0xE8);
    const __m512i u1   = _mm512_ternarylogic_epi32(s[3], s[4], s[5], 0x96);
    const __m512i k1   = _mm512_ternarylogic_epi32(s[3], s[4], s[5], 0xE8);
    const __m512i u2   = _mm512_ternarylogic_epi32(s[6], s[7], s[8], 0x96);
    const __m512i k2   = _mm512_ternarylogic_epi32(s[6], s[7], s[8], 0xE8);
    const __m512i u3   = _mm512_ternarylogic_epi32(s[9], s[10], s[11], 0x96);
    const __m512i k3   = _mm512_ternarylogic_epi32(s[9], s[10], s[11], 0xE8);
    const __m512i v0   = _mm512_ternarylogic_epi32(u0, u1, u2, 0x96);
    const __m512i k4   = _mm512_ternarylogic_epi32(u0, u1, u2, 0xE8);
    const __m512i k5   = _mm512_and_si512(v0, u3);
    const __m512i anyA = _mm512_ternarylogic_epi32(k0, k1, k2, 0xFE);
    const __m512i twoA = _mm512_ternarylogic_epi32(k0, k1, k2, 0xE8);
    const __m512i anyB = _mm512_ternarylogic_epi32(k3, k4, k5, 0xFE);
    const __m512i twoB = _mm512_ternarylogic_epi32(k3, k4, k5, 0xE8);
    const __m512i t1   = _mm512_ternarylogic_epi32(twoA, anyA, anyB, 0xF8);
    return _mm512_ternarylogic_epi32(t1, twoB, twoB, 0x03);
}}

static inline __m512i csa_popcnt12_le2_avx512(const __m512i s[12]) {{
    const __m512i u0   = _mm512_ternarylogic_epi32(s[0], s[1], s[2], 0x96);
    const __m512i k0   = _mm512_ternarylogic_epi32(s[0], s[1], s[2], 0xE8);
    const __m512i u1   = _mm512_ternarylogic_epi32(s[3], s[4], s[5], 0x96);
    const __m512i k1   = _mm512_ternarylogic_epi32(s[3], s[4], s[5], 0xE8);
    const __m512i u2   = _mm512_ternarylogic_epi32(s[6], s[7], s[8], 0x96);
    const __m512i k2   = _mm512_ternarylogic_epi32(s[6], s[7], s[8], 0xE8);
    const __m512i u3   = _mm512_ternarylogic_epi32(s[9], s[10], s[11], 0x96);
    const __m512i k3   = _mm512_ternarylogic_epi32(s[9], s[10], s[11], 0xE8);
    const __m512i v0   = _mm512_ternarylogic_epi32(u0, u1, u2, 0x96);
    const __m512i k4   = _mm512_ternarylogic_epi32(u0, u1, u2, 0xE8);
    const __m512i k5   = _mm512_and_si512(v0, u3);
    const __m512i c0   = _mm512_xor_si512(v0, u3);
    const __m512i anyA = _mm512_ternarylogic_epi32(k0, k1, k2, 0xFE);
    const __m512i twoA = _mm512_ternarylogic_epi32(k0, k1, k2, 0xE8);
    const __m512i anyB = _mm512_ternarylogic_epi32(k3, k4, k5, 0xFE);
    const __m512i twoB = _mm512_ternarylogic_epi32(k3, k4, k5, 0xE8);
    const __m512i t1   = _mm512_ternarylogic_epi32(twoA, anyA, anyB, 0xF8);
    const __m512i p3   = _mm512_ternarylogic_epi32(anyA, anyB, c0, 0xA8);
    return _mm512_ternarylogic_epi32(t1, twoB, p3, 0x01);
}}
#endif // __AVX512F__

}} // namespace alien_superopt
"""
    (CPP_DIR / "alien_superopt_tables.hpp").write_text(hpp, encoding="utf-8", newline="\n")
    print(f"Wrote {CPP_DIR / 'alien_superopt_tables.hpp'} and {BENCH_DIR / 'alien_superopt_results.json'}")


if __name__ == "__main__":
    main()
