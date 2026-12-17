"""Standalone Verification Suite for lattice-simd:
  1. SHA-256 checksum integrity (--check-sha256)
  2. Live Z3 SMT unsat formal equivalence of superoptimized lop3/vpternlogd SLP circuits
     (H6_parity, G24_parity_PT, G24_dual_P, G24_syndrome), [24, 8, 8] GFNI affine matrices,
     V4 sm_89 CUDA NV/HNV trellis/packing invariants, and V5 sm_89 Tensor-Core / Fused-Half
     & CPU V4 AVX-512 invariants
  3. Benchmark JSON invariant checks (NSM strict hierarchy, GFNI-2xGolay 7-for-7 Pareto sweep,
     sm_89 14.03 Bv/s FastScan, V4 & V5 sm_89 zero-spill/parity/performance gates,
     CPU V4 AVX-512 parity/performance gates, Stage 4 SphereLUT parity, Stage 2 GO=0/PIVOT=9/KILL=82)
  4. Optional Lean 4.36.0 kernel verification of all 8 positive (83 thms) + 6 negative proofs (--check-lean)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import z3

REPO_ROOT = Path(__file__).resolve().parent


def verify_sha256sums(root: Path) -> None:
    sums_path = root / "SHA256SUMS.txt"
    raw = sums_path.read_bytes()
    if b"\r\n" in raw:
        raise ValueError("SHA256SUMS.txt contains CRLF; expected LF.")
    checked = 0
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        target = root / rel
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError(f"SHA256 mismatch on {rel}: expected {digest}, got {actual}")
        checked += 1
    print(f"[SHA256] Verified {checked} archival files cleanly.")


def _gf2_mul_z3(xs: list[z3.BoolRef], mat: np.ndarray) -> list[z3.BoolRef]:
    outs: list[z3.BoolRef] = []
    for r in range(mat.shape[0]):
        acc: z3.BoolRef = z3.BoolVal(False)
        for c in range(mat.shape[1]):
            if int(mat[r, c]) & 1:
                acc = z3.Xor(acc, xs[c])
        outs.append(acc)
    return outs


def _z3_gfni_byte(x_bits: list[z3.BoolRef], a64: int) -> list[z3.BoolRef]:
    """Symbolic model of x86 GFNI vgf2p8affineqb(x, a64, 0) on 8 Boolean bits."""
    # Intel SDM / Zen 5 GFNI byte layout: row i (output bit 7-i) uses byte i of a64 (bits 7..0 dot x[7..0])
    out: list[z3.BoolRef] = [z3.BoolVal(False)] * 8
    for row in range(8):
        byte_val = (a64 >> (8 * row)) & 0xFF
        acc: z3.BoolRef = z3.BoolVal(False)
        for j in range(8):
            if (byte_val >> j) & 1:
                acc = z3.Xor(acc, x_bits[j])
        out[7 - row] = acc
    return out


def verify_z3_superopt_circuits(root: Path) -> dict[str, int]:
    """Prove exact bit-level equivalence (Z3 unsat) for all superoptimized lop3/GFNI artifacts."""
    superopt = json.loads((root / "benchmarks" / "alien_silicon" / "alien_superopt_results.json").read_text("utf-8"))
    lat = json.loads((root / "benchmarks" / "nested_voronoi" / "lattice_constants.json").read_text("utf-8"))

    # 1. Verify [24, 8, 8] GFNI sextet/byte/nibble expansion via Z3 unsat
    g8_sys = np.array(superopt["subcodes"]["G8_sys"], dtype=np.int64)
    assert g8_sys.shape == (8, 24)
    m8 = [z3.Bool(f"m8_{i}") for i in range(8)]
    c_spec = _gf2_mul_z3(m8, g8_sys.T)

    # Sextet expansion (bits 0..5 direct, sextets 1..3 via GFNI)
    a_sextets = superopt["subcodes"]["G8_A_sextets"]
    s_sex = z3.Solver()
    diffs = []
    for s_idx in range(4):
        bits = m8[:6] if s_idx == 0 else _z3_gfni_byte(m8, int(a_sextets[s_idx]))[:6]
        for b in range(6):
            diffs.append(bits[b] != c_spec[6 * s_idx + b])
    s_sex.add(z3.Or(*diffs))
    assert s_sex.check() == z3.unsat, "G8_A_sextets Z3 equivalence FAILED!"

    # Byte expansion (byte 0 direct, bytes 1..2 via GFNI)
    a_bytes = superopt["subcodes"]["G8_A_bytes"]
    s_byt = z3.Solver()
    diffs = []
    for b_idx in range(3):
        bits = m8 if b_idx == 0 else _z3_gfni_byte(m8, int(a_bytes[b_idx]))
        for b in range(8):
            diffs.append(bits[b] != c_spec[8 * b_idx + b])
    s_byt.add(z3.Or(*diffs))
    assert s_byt.check() == z3.unsat, "G8_A_bytes Z3 equivalence FAILED!"

    # Zero-mask nibble expansion
    a_nibs = superopt["subcodes"]["G8_A_nibbles"]
    s_nib = z3.Solver()
    diffs = []
    for n_idx in range(6):
        bits = _z3_gfni_byte(m8, int(a_nibs[n_idx]))
        for b in range(4):
            diffs.append(bits[b] != c_spec[4 * n_idx + b])
        for b in range(4, 8):
            diffs.append(bits[b])  # upper 4 bits must be identically False (0)!
    s_nib.add(z3.Or(*diffs))
    assert s_nib.check() == z3.unsat, "G8_A_nibbles Z3 equivalence FAILED!"

    # 2. Verify all 4 superoptimized lop3/vpternlogd SLP circuits via Z3 unsat!
    # Reconstruct exact GF(2) reference matrices from lattice_constants.json (G_golay & G_H6)
    g24_rows = np.array(lat["Leech24"]["G_golay"], dtype=np.int64) & 1
    assert g24_rows.shape == (12, 24)
    mat = g24_rows.copy()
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
    p_mat = mat[:, nonpivs] & 1

    f4_mats = {
        0: np.array([[0, 0], [0, 0]], dtype=np.int64),
        1: np.array([[1, 0], [0, 1]], dtype=np.int64),
        2: np.array([[0, 1], [1, 1]], dtype=np.int64),
        3: np.array([[1, 1], [1, 0]], dtype=np.int64),
    }
    g_h6 = lat["Leech24"]["G_H6"]
    h6_bin = np.zeros((12, 6), dtype=np.int64)
    for col_f4 in range(6):
        for row_f4 in range(3):
            h6_bin[2 * col_f4 : 2 * col_f4 + 2, 2 * row_f4 : 2 * row_f4 + 2] = f4_mats[g_h6[row_f4][col_f4]]
    h6_par = h6_bin[6:12, :6].copy()

    slp = superopt["slp_lop3"]
    verified_ops: dict[str, int] = {}

    def eval_slp_z3(entry: dict, target_mat: np.ndarray) -> int:
        n_in = int(entry["n_inputs"])
        gates = entry["gates"]
        out_wires = entry["output_wires"]
        xs = [z3.Bool(f"{entry['name']}_x{i}") for i in range(n_in)]
        wires = list(xs)
        for a, b, c in gates:
            va = wires[a]
            vb = wires[b]
            w = z3.Xor(va, vb) if c < 0 else z3.Xor(z3.Xor(va, vb), wires[c])
            wires.append(w)
        spec = _gf2_mul_z3(xs, target_mat)
        slv = z3.Solver()
        slv.add(z3.Or(*[wires[ow] != sp for ow, sp in zip(out_wires, spec, strict=True)]))
        assert slv.check() == z3.unsat, f"Z3 equivalence FAILED for {entry['name']}!"
        return len(gates)

    h_sys = np.hstack([p_mat.T, np.eye(12, dtype=np.int64)]) & 1
    verified_ops["H6_parity"] = eval_slp_z3(slp["H6_parity"], h6_par)
    verified_ops["G24_parity_PT"] = eval_slp_z3(slp["G24_parity_PT"], p_mat.T)
    verified_ops["G24_dual_P"] = eval_slp_z3(slp["G24_dual_P"], p_mat)
    verified_ops["G24_syndrome"] = eval_slp_z3(slp["G24_syndrome"], h_sys)

    print(
        f"[Z3 UNSAT] Verified GFNI [24,8,8] (sextet/byte/nibble) & lop3 SLPs: "
        f"H6={verified_ops['H6_parity']}, G24_PT={verified_ops['G24_parity_PT']}, "
        f"G24_P={verified_ops['G24_dual_P']}, G24_syn={verified_ops['G24_syndrome']} ops (ALL UNSAT)."
    )
    return verified_ops


def verify_z3_v4_cuda_invariants(root: Path) -> int:
    """Prove V4 sm_89 CUDA NV/HNV bit-level, tropical, and packing invariants via live Z3 unsat."""
    lat = json.loads((root / "benchmarks" / "nested_voronoi" / "lattice_constants.json").read_text("utf-8"))
    checks = 0

    # 1. lop3.b32<0x96> ternary XOR exactness & 4-way chained parity (BitVec 32)
    a32, b32, c32, d32 = z3.BitVecs("v4_a v4_b v4_c v4_d", 32)

    def lop3_0x96(x: z3.BitVecRef, y: z3.BitVecRef, z: z3.BitVecRef) -> z3.BitVecRef:
        return (~x & ~y & z) | (~x & y & ~z) | (x & ~y & ~z) | (x & y & z)

    s1 = z3.Solver()
    s1.add(z3.Or(lop3_0x96(a32, b32, c32) != (a32 ^ b32 ^ c32), lop3_0x96(a32, b32, c32 ^ d32) != (a32 ^ b32 ^ c32 ^ d32)))
    assert s1.check() == z3.unsat, "V4 lop3<0x96> Z3 equivalence FAILED!"
    checks += 1

    # 2. BW16 BASE_U_MASKS = 0x6CA0 quarter-trellis exactness (8 even-weight 4-bit masks)
    base_masks = 0x6CA0
    u_idx = z3.BitVec("bw16_u", 2)
    flip = z3.BitVec("bw16_flip", 1)
    u4 = (z3.BitVecVal(base_masks, 16) >> (z3.ZeroExt(14, u_idx) << 2)) & 0xF
    mask4 = z3.Extract(3, 0, u4) ^ z3.If(flip == 1, z3.BitVecVal(0xF, 4), z3.BitVecVal(0x0, 4))
    parity4 = (
        z3.Extract(0, 0, mask4)
        ^ z3.Extract(1, 1, mask4)
        ^ z3.Extract(2, 2, mask4)
        ^ z3.Extract(3, 3, mask4)
    )
    s2 = z3.Solver()
    s2.add(parity4 != z3.BitVecVal(0, 1))
    assert s2.check() == z3.unsat, "V4 BW16 BASE_U_MASKS even-parity Z3 check FAILED!"
    # Also verify bijectivity: distinct (u_idx, flip) pairs yield distinct 4-bit masks -> covers all 8 even masks
    u_idx2 = z3.BitVec("bw16_u2", 2)
    flip2 = z3.BitVec("bw16_flip2", 1)
    u4_2 = (z3.BitVecVal(base_masks, 16) >> (z3.ZeroExt(14, u_idx2) << 2)) & 0xF
    mask4_2 = z3.Extract(3, 0, u4_2) ^ z3.If(flip2 == 1, z3.BitVecVal(0xF, 4), z3.BitVecVal(0x0, 4))
    s2b = z3.Solver()
    s2b.add(z3.Or(u_idx != u_idx2, flip != flip2), mask4 == mask4_2)
    assert s2b.check() == z3.unsat, "V4 BW16 BASE_U_MASKS bijectivity Z3 check FAILED!"
    checks += 1

    # 3. Leech24 V4.4 16-bit column packing lossless round-trip & non-overlap
    cu_h = z3.BitVec("pack_cuh", 32)
    ct_q = z3.BitVec("pack_ctq", 32)
    cb = z3.BitVec("pack_cb", 32)
    packed = cu_h | (ct_q << 9) | (cb << 15)
    s3 = z3.Solver()
    s3.add(z3.ULE(cu_h, 256), z3.ULE(ct_q, 32), z3.ULE(cb, 1))
    s3.add(
        z3.Or(
            (packed & 0x1FF) != cu_h,
            ((packed >> 9) & 0x3F) != ct_q,
            ((packed >> 15) & 1) != cb,
            z3.UGT(packed, 0xFFFF),
        )
    )
    assert s3.check() == z3.unsat, "V4 pack16Col Z3 round-trip FAILED!"
    checks += 1

    # 4. Leech24 V4.4 Bit-31 XOR-in-IADD3 + Bit-31 wrap-around penalty exactness (K in {2, 3})
    for k_val in (2, 3):
        cuhs = [z3.BitVec(f"k{k_val}_cuh{i}", 32) for i in range(6)]
        ctqs = [z3.BitVec(f"k{k_val}_ctq{i}", 32) for i in range(6)]
        cbs = [z3.BitVec(f"k{k_val}_cb{i}", 32) for i in range(6)]
        p_sec = z3.BitVec(f"k{k_val}_p", 32)
        wid = z3.BitVec(f"k{k_val}_wid", 32)

        uts = [((cbs[i] << 31) | (cuhs[i] << 8)) for i in range(6)]
        uts[0] = uts[0] ^ (p_sec << 31)
        pns = [z3.BitVecVal(0x80000000, 32) | (ctqs[i] << (k_val + 9)) for i in range(6)]

        def bv_umin(x: z3.BitVecRef, y: z3.BitVecRef) -> z3.BitVecRef:
            return z3.If(z3.ULT(x, y), x, y)

        au = (uts[0] + uts[1]) | (wid & 0xFC)
        bu = (uts[2] + uts[3]) | (wid & 0x03)
        cu = uts[4] + uts[5]
        k_sum = au + bu + cu

        ap = bv_umin(pns[0], pns[1])
        bp = bv_umin(pns[2], pns[3])
        cp = bv_umin(pns[4], pns[5])
        pen = bv_umin(ap, bv_umin(bp, cp))
        k_final = z3.If(k_sum < 0, k_sum + pen, k_sum)

        # Mathematical specification
        par_odd = p_sec ^ cbs[0] ^ cbs[1] ^ cbs[2] ^ cbs[3] ^ cbs[4] ^ cbs[5]
        sum_cuh = cuhs[0] + cuhs[1] + cuhs[2] + cuhs[3] + cuhs[4] + cuhs[5]
        min_ctq = bv_umin(bv_umin(ctqs[0], ctqs[1]), bv_umin(bv_umin(ctqs[2], ctqs[3]), bv_umin(ctqs[4], ctqs[5])))
        spec_cost_h = sum_cuh + z3.If(par_odd == 1, min_ctq << (k_val + 1), z3.BitVecVal(0, 32))
        spec_word = (spec_cost_h << 8) | wid

        s4 = z3.Solver()
        for i in range(6):
            s4.add(z3.ULE(cuhs[i], 256), z3.ULE(ctqs[i], 32), z3.ULE(cbs[i], 1))
        s4.add(z3.ULE(p_sec, 1), z3.ULE(wid, 255))
        s4.add(z3.Or(k_final != spec_word, (k_final & 0x80000000) != 0))
        assert s4.check() == z3.unsat, f"V4 Bit-31 XOR-in-IADD3 + wrap penalty Z3 check FAILED for K={k_val}!"
    checks += 1

    # 5. Branchless 3-IMNMX half-sector top-2 insertion invariant (unsigned 32-bit)
    b0, b1, kv = z3.BitVecs("t2_b0 t2_b1 t2_k", 32)
    t_tmp = z3.If(z3.ULT(b1, kv), b1, kv)
    nb1 = z3.If(z3.UGT(b0, t_tmp), b0, t_tmp)
    nb0 = z3.If(z3.ULT(b0, t_tmp), b0, t_tmp)
    # Spec: nb0 = min(b0, kv), nb1 = min(b1, max(b0, kv)) when b0 <= b1
    spec_nb0 = z3.If(z3.ULT(b0, kv), b0, kv)
    max_b0k = z3.If(z3.UGT(b0, kv), b0, kv)
    spec_nb1 = z3.If(z3.ULT(b1, max_b0k), b1, max_b0k)
    s5 = z3.Solver()
    s5.add(z3.ULE(b0, b1))
    s5.add(z3.Or(nb0 != spec_nb0, nb1 != spec_nb1, z3.UGT(nb0, nb1)))
    assert s5.check() == z3.unsat, "V4 3-IMNMX top-2 invariant Z3 check FAILED!"
    checks += 1

    # 6. 4-register bit-packed 4-state DP non-bleed (inductive invariant at every column c = 0..5)
    for c in range(6):
        cost_prev = z3.BitVec(f"dp_cp_{c}", 32)
        tb_prev = z3.BitVec(f"dp_tbp_{c}", 32)
        zf_prev = z3.BitVec(f"dp_zfp_{c}", 32)
        cost_c = z3.BitVec(f"dp_cc_{c}", 32)
        tb_c = z3.BitVec(f"dp_tbc_{c}", 32)
        zf_c = z3.BitVec(f"dp_zfc_{c}", 32)
        acc_prev = (cost_prev << 12) | tb_prev | (zf_prev << 6)
        edge_c = (cost_c << 12) | (tb_c << c) | (zf_c << (6 + c))
        acc_next = acc_prev + edge_c
        s6 = z3.Solver()
        s6.add(
            z3.ULE(cost_prev, 2048 * c),
            z3.ULT(tb_prev, 1 << c),
            z3.ULT(zf_prev, 1 << c),
            z3.ULE(cost_c, 2048),
            z3.ULE(tb_c, 1),
            z3.ULE(zf_c, 1),
        )
        s6.add(
            z3.Or(
                (acc_next >> 12) != (cost_prev + cost_c),
                (acc_next & 0x3F) != (tb_prev | (tb_c << c)),
                ((acc_next >> 6) & 0x3F) != (zf_prev | (zf_c << c)),
                z3.UGE(acc_next, 0x10000000),
            )
        )
        assert s6.check() == z3.unsat, f"V4 4-register DP bit-packing non-bleed Z3 check FAILED at col {c}!"
    checks += 1

    # 7. P4 3-pair tropical merge exactness (universal integer tropical semiring)
    pa = [z3.Int(f"p4_a{i}") for i in range(4)]
    pb = [z3.Int(f"p4_b{i}") for i in range(4)]
    pc = [z3.Int(f"p4_c{i}") for i in range(4)]

    def int_min2(x: z3.ArithRef, y: z3.ArithRef) -> z3.ArithRef:
        return z3.If(x <= y, x, y)

    def int_min4(xs: list[z3.ArithRef]) -> z3.ArithRef:
        return int_min2(int_min2(xs[0], xs[1]), int_min2(xs[2], xs[3]))

    ab = [int_min4([pa[i] + pb[i ^ s] for i in range(4)]) for s in range(4)]
    for t in range(4):
        factored = int_min4([ab[s] + pc[s ^ t] for s in range(4)])
        direct = int_min4([int_min4([pa[i] + pb[j] + pc[i ^ j ^ t] for j in range(4)]) for i in range(4)])
        s7 = z3.Solver()
        s7.add(factored != direct)
        assert s7.check() == z3.unsat, f"V4 P4 tropical merge exactness Z3 check FAILED for t={t}!"
    checks += 1

    # 8. y mod 64 coordinate packing invariance for K in {2, 3} (4F in {16, 32} divides 64)
    for k_val in (2, 3):
        half = 1 << (k_val + 1)
        period = 1 << (k_val + 2)
        y_int, m_int, h_int = z3.Ints(f"m64_y_{k_val} m64_m_{k_val} m64_h_{k_val}")
        w1 = y_int - h_int * (1 << k_val)
        w2 = (y_int + 64 * m_int) - h_int * (1 << k_val)
        # Signed remainder in [-HALF, HALF-1] matches via ((w + HALF) mod period) - HALF
        rem1 = ((w1 + half) % period) - half
        rem2 = ((w2 + half) % period) - half
        s8 = z3.Solver()
        s8.add(z3.Or(h_int == 0, h_int == 1), rem1 != rem2)
        assert s8.check() == z3.unsat, f"V4 mod-64 coordinate invariance Z3 check FAILED for K={k_val}!"
    checks += 1

    # 9. GF(4) Hexacode Latin-square bijection against lattice_constants.json G_H6
    g_h6 = lat["Leech24"]["G_H6"]
    gf4_mul = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]
    h6_ref = set()
    for a in range(4):
        for b in range(4):
            for c in range(4):
                w = tuple(
                    gf4_mul[a][g_h6[0][col]] ^ gf4_mul[b][g_h6[1][col]] ^ gf4_mul[c][g_h6[2][col]]
                    for col in range(6)
                )
                h6_ref.add(w)
    assert len(h6_ref) == 64
    blk_spec = [
        ((0, 2, 3, 1), (0, 3, 1, 2), ((0, 0), (1, 3), (2, 1), (3, 2))),
        ((2, 0, 1, 3), (1, 2, 0, 3), ((1, 2), (0, 1), (3, 3), (2, 0))),
        ((3, 1, 0, 2), (2, 1, 3, 0), ((2, 3), (3, 0), (0, 2), (1, 1))),
        ((1, 3, 2, 0), (3, 0, 2, 1), ((3, 1), (2, 2), (1, 0), (0, 3))),
    ]
    latin = ((0, 2, 3, 1), (1, 3, 2, 0), (2, 0, 1, 3), (3, 1, 0, 2))
    h6_v4 = set()
    for p1, p0, c2 in blk_spec:
        for i in range(4):
            for j in range(4):
                ce, co = c2[latin[i][j]]
                h6_v4.add((i, p0[i], j, p1[j], ce, co))
    assert h6_v4 == h6_ref, "V4 GF(4) Hexacode Latin-square bijection mismatch vs lattice_constants.json!"
    checks += 1

    print(
        f"[Z3 UNSAT] Verified {checks} V4 sm_89 CUDA invariants "
        "(lop3<0x96>, BW16 0x6CA0, pack16Col, Bit-31 XOR-in-IADD3/wrap, 3-IMNMX top-2, "
        "4-reg DP non-bleed, P4 merge, mod-64 coord, GF(4) Hexacode Latin-square)."
    )
    return checks


def _require_z3_unsat(solver: z3.Solver, msg: str) -> None:
    """Fail closed: require strictly z3.unsat (reject both z3.sat and z3.unknown)."""
    res = solver.check()
    assert res == z3.unsat, f"{msg} (Z3 returned {res})"


def verify_z3_v5_and_cpu_v4_invariants(root: Path) -> int:
    """Prove V5 sm_89 Tensor-Core/Fused-Half & CPU V4 AVX-512 invariants via fail-closed Z3 unsat."""
    lat = json.loads((root / "benchmarks" / "nested_voronoi" / "lattice_constants.json").read_text("utf-8"))
    checks = 0

    def _make_pair_rot_s(n: int) -> np.ndarray:
        s_mat = np.zeros((n, n), dtype=np.int64)
        for p in range(n // 2):
            s_mat[2 * p, 2 * p] = 1
            s_mat[2 * p + 1, 2 * p] = 1
            s_mat[2 * p, 2 * p + 1] = -1
            s_mat[2 * p + 1, 2 * p + 1] = 1
        return s_mat

    def _rot_s_z3(v: list[z3.ArithRef]) -> list[z3.ArithRef]:
        out: list[z3.ArithRef] = []
        for p in range(len(v) // 2):
            out.append(v[2 * p] + v[2 * p + 1])
            out.append(v[2 * p + 1] - v[2 * p])
        return out

    def _inv_rot_s_z3(w: list[z3.ArithRef]) -> list[z3.ArithRef]:
        out: list[z3.ArithRef] = []
        for p in range(len(w) // 2):
            out.append(w[2 * p] - w[2 * p + 1])
            out.append(w[2 * p] + w[2 * p + 1])
        return out

    def _row_mul_z3(r: list[z3.ArithRef], mat: np.ndarray) -> list[z3.ArithRef]:
        n_rows, n_cols = mat.shape
        out: list[z3.ArithRef] = []
        for j in range(n_cols):
            terms = [int(mat[i, j]) * r[i] for i in range(n_rows) if int(mat[i, j]) != 0]
            out.append(z3.Sum(terms) if terms else z3.IntVal(0))
        return out

    # 1. Exact fused half-rate matrices (H_E8, H_L24), GS_BW16 odd-row witness [0, 1], & S^{-1}/2 dot identity
    g_e8 = np.array(lat["E8"]["G"], dtype=np.int64)
    g_bw16 = np.array(lat["BW16"]["G"], dtype=np.int64)
    g_l24 = np.array(lat["Leech24"]["G"], dtype=np.int64)

    gs_e8 = g_e8 @ _make_pair_rot_s(8)
    gs_bw16 = g_bw16 @ _make_pair_rot_s(16)
    gs_l24 = g_l24 @ _make_pair_rot_s(24)
    assert bool(np.all(gs_e8 % 2 == 0)), "G_E8 @ S is not everywhere even!"
    assert bool(np.all(gs_l24 % 2 == 0)), "G_L24 @ S is not everywhere even!"
    h_e8 = gs_e8 // 2
    h_l24 = gs_l24 // 2

    # E8 symbolic equivalence + 11-op CSE mul_E8_v5<1>
    r8 = [z3.Int(f"v5_e8_r{i}") for i in range(8)]
    v_e8_rot = _rot_s_z3(_row_mul_z3(r8, g_e8))
    h_e8_mul = _row_mul_z3(r8, h_e8)
    t23 = r8[2] + r8[3]
    t45 = r8[4] + r8[5]
    y7 = r8[1] + t23 + t45 + 2 * r8[7]
    cse_e8 = [
        r8[0] + r8[1],
        r8[1],
        r8[0] + t23,
        r8[3] - r8[2],
        r8[0] + t45,
        r8[5] - r8[4],
        y7 + r8[0] + 2 * r8[6],
        y7,
    ]
    s1a = z3.Solver()
    s1a.add(z3.Or(*[v_e8_rot[j] != 2 * h_e8_mul[j] for j in range(8)], *[cse_e8[j] != h_e8_mul[j] for j in range(8)]))
    _require_z3_unsat(s1a, "V5 E8 fused half-matrix H_E8 Z3 equivalence FAILED")

    # Leech24 symbolic equivalence + AVX-512 CSE mul_H_L24_avx512
    r24 = [z3.Int(f"v5_l24_r{i}") for i in range(24)]
    v_l24_rot = _rot_s_z3(_row_mul_z3(r24, g_l24))
    h_l24_mul = _row_mul_z3(r24, h_l24)
    lt0 = r24[5] + r24[9]
    lt1 = r24[0] + r24[2]
    lt2 = r24[6] + lt0
    lt3 = r24[3] + lt1
    lt4 = r24[1] + r24[4]
    lt5 = r24[8] + r24[9]
    lt6 = r24[1] + lt2
    lt7 = r24[14] + r24[15]
    lt8 = r24[10] + r24[3]
    lt9 = r24[18] + r24[19]
    lt10 = r24[20] + r24[21]
    cse_l24 = [
        r24[0] + r24[1],
        r24[1],
        lt3,
        r24[3] - r24[2],
        (r24[0] + r24[4]) + r24[5],
        r24[5] - r24[4],
        ((r24[5] + lt3) + lt4) + 2 * (r24[6] + r24[7]),
        ((r24[2] + r24[3]) + (r24[5] + lt4)) + 2 * r24[7],
        r24[0] + lt5,
        r24[9] - r24[8],
        ((r24[1] + lt3) + lt5) + 2 * (r24[10] + r24[11]),
        ((r24[1] + r24[2]) + (r24[3] + lt5)) + 2 * r24[11],
        ((r24[0] + r24[10]) + lt6) + 2 * (r24[12] + r24[13]),
        (r24[10] + lt6) + 2 * r24[13],
        ((r24[10] + lt2) + lt3) + 2 * ((r24[4] + r24[8]) + (r24[12] + lt7)),
        ((r24[6] + lt8) + 2 * r24[15]) - (((r24[2] + r24[5]) + r24[9]) + 2 * r24[14]),
        ((r24[10] + lt0) + (lt1 + lt4)) + 2 * (r24[16] + r24[17]),
        ((r24[2] + r24[10]) + (lt0 + lt4)) + 2 * r24[17],
        ((r24[0] + r24[4]) + (lt0 + lt8)) + 2 * (((r24[1] + r24[6]) + (r24[8] + r24[16])) + lt9),
        ((r24[5] + lt8) + 2 * r24[19]) - ((r24[4] + r24[9]) + 2 * r24[18]),
        ((r24[8] + lt1) + lt6) + 2 * (((r24[3] + r24[4]) + (r24[12] + r24[16])) + lt10),
        (lt2 + 2 * r24[21]) - (((r24[1] + r24[2]) + r24[8]) + 2 * r24[20]),
        (
            ((r24[0] + r24[3]) + (r24[8] + lt2))
            + 2
            * (
                (((r24[7] + r24[10]) + (r24[11] + r24[12])) + ((r24[13] + r24[16]) + (r24[17] + lt1)))
                + ((lt7 + lt9) + lt10)
            )
        )
        + 4 * (r24[22] + r24[23]),
        (
            (
                (r24[6] + lt5)
                + 2 * (((r24[0] + r24[7]) + (r24[11] + r24[13])) + ((r24[17] + lt7) + (lt9 + lt10)))
            )
            + 4 * r24[23]
        )
        - (r24[3] + r24[5]),
    ]
    s1b = z3.Solver()
    s1b.add(
        z3.Or(*[v_l24_rot[j] != 2 * h_l24_mul[j] for j in range(24)], *[cse_l24[j] != h_l24_mul[j] for j in range(24)])
    )
    _require_z3_unsat(s1b, "V5 Leech24 fused half-matrix H_L24 Z3 equivalence FAILED")

    # BW16 GS_BW16 exactness, quarter-streaming CSE, sharp odd-row witness [0, 1], & S^{-1}/2 dot identity
    r16 = [z3.Int(f"v5_bw16_r{i}") for i in range(16)]
    v_bw16 = _row_mul_z3(r16, g_bw16)
    v_bw16_rot = _rot_s_z3(v_bw16)
    gs_bw16_mul = _row_mul_z3(r16, gs_bw16)
    t01 = r16[0] + r16[1]
    d10 = r16[1] - r16[0]
    s48 = r16[4] + r16[8]
    s2_sum = z3.Sum([r16[i] for i in (3, 5, 6, 7, 9, 10, 11, 12, 13)])
    y3 = t01 + 2 * r16[3]
    y5 = t01 + 2 * r16[5]
    y9 = t01 + 2 * r16[9]
    y15 = t01 + 2 * s2_sum + 4 * r16[15]
    cse_bw16 = [
        t01,
        d10,
        y3 + 2 * r16[2],
        y3,
        y5 + 2 * r16[4],
        y5,
        t01 + 2 * (r16[2] + r16[4] + r16[6] + r16[7]),
        d10 + 2 * (r16[7] - r16[6]),
        y9 + 2 * r16[8],
        y9,
        t01 + 2 * (r16[2] + r16[8] + r16[10] + r16[11]),
        d10 + 2 * (r16[11] - r16[10]),
        t01 + 2 * (s48 + r16[12] + r16[13]),
        d10 + 2 * (r16[13] - r16[12]),
        y15 + 2 * (r16[2] + s48) + 4 * r16[14],
        y15,
    ]
    s1c = z3.Solver()
    s1c.add(
        z3.Or(
            *[v_bw16_rot[j] != gs_bw16_mul[j] for j in range(16)],
            *[cse_bw16[j] != gs_bw16_mul[j] for j in range(16)],
        )
    )
    _require_z3_unsat(s1c, "V5 BW16 GS_BW16 Z3 equivalence FAILED")

    odd_rows = [i for i in range(16) if bool(np.any(gs_bw16[i] % 2 != 0))]
    assert odd_rows == [0, 1], f"Expected BW16 GS odd rows [0, 1], got {odd_rows}"
    assert bool(np.all(gs_bw16[0] % 2 != 0)) and bool(np.all(gs_bw16[1] % 2 != 0))
    s1d = z3.Solver()
    s1d.add(r16[0] == 0, r16[1] == 0, z3.Or(*[gs_bw16_mul[j] % 2 != 0 for j in range(16)]))
    _require_z3_unsat(s1d, "V5 BW16 rows 2..15 evenness Z3 check FAILED")

    q16 = [z3.Int(f"v5_bw16_q{i}") for i in range(16)]
    x16 = [z3.Int(f"v5_bw16_x{i}") for i in range(16)]
    q16_inv = _inv_rot_s_z3(q16)
    x16_rot = _rot_s_z3(x16)
    for k_val in (2, 3, 4, 5):
        f_val = 1 << k_val
        lhs_vec = [2 * (v_bw16[j] - f_val * q16_inv[j]) for j in range(16)]
        rhs_inv = _inv_rot_s_z3([gs_bw16_mul[j] - (2 * f_val) * q16[j] for j in range(16)])
        s1e = z3.Solver()
        s1e.add(z3.Or(*[lhs_vec[j] != rhs_inv[j] for j in range(16)]))
        _require_z3_unsat(s1e, f"V5 BW16 S^-1/2 coordinate lift Z3 check FAILED for K={k_val}")

    d_a, d_b, x_a, x_b = z3.Ints("v5_adj_da v5_adj_db v5_adj_xa v5_adj_xb")
    s1f = z3.Solver()
    s1f.add(((d_a - d_b) * x_a + (d_a + d_b) * x_b) != (d_a * (x_a + x_b) + d_b * (x_b - x_a)))
    _require_z3_unsat(s1f, "V5 rotS/invRotS pairwise adjoint Z3 check FAILED")

    # Direct 16-dim dot equality 2 * <v0 - 2^K S^{-1} q, x> == <GS*r - 2^{K+1} q, S x> (K=3)
    dot_lhs = 2 * z3.Sum([(v_bw16[j] - 8 * q16_inv[j]) * x16[j] for j in range(16)])
    dot_rhs = z3.Sum([(gs_bw16_mul[j] - 16 * q16[j]) * x16_rot[j] for j in range(16)])
    s1g = z3.Solver()
    s1g.add(dot_lhs != dot_rhs)
    _require_z3_unsat(s1g, "V5 BW16 direct 16-dim dot identity Z3 check FAILED")
    checks += 1

    # 2. Lossless IEEE-754 binary16 residual bound |u_i| <= 2048 for all K <= 5 (E8 <= 64, BW16/L24 <= 128)
    y_z = z3.Int("v5_res_y")
    b1, b2, b3 = z3.Bools("v5_res_b1 v5_res_b2 v5_res_b3")
    for k_val in range(6):
        f_e8 = 1 << k_val
        step_e8 = 2 * f_e8
        d0_e8 = y_z - ((y_z + f_e8) / step_e8) * step_e8
        d_e8 = z3.If(b1, z3.If(d0_e8 < 0, d0_e8 + f_e8, d0_e8 - f_e8), d0_e8)
        u_e8 = z3.If(b2, z3.If(d_e8 >= 0, d_e8 - step_e8, d_e8 + step_e8), d_e8)
        s2a = z3.Solver()
        s2a.add(z3.Or(u_e8 < -step_e8, u_e8 > step_e8, u_e8 < -64, u_e8 > 64, u_e8 < -2048, u_e8 > 2048))
        _require_z3_unsat(s2a, f"V5 E8 fp16 residual bound Z3 check FAILED for K={k_val}")

        for half in (0, 1):
            f_bw = 1 << (k_val + half)
            step_bw = 2 * f_bw
            d0_bw = y_z - ((y_z + f_bw) / step_bw) * step_bw
            d_bw = z3.If(b1, z3.If(d0_bw < 0, d0_bw + f_bw, d0_bw - f_bw), d0_bw)
            rw_bw = z3.If(b2, z3.If(d_bw >= 0, d_bw - step_bw, d_bw + step_bw), d_bw)
            bw_cap = 1 << (k_val + 2)
            s2b = z3.Solver()
            s2b.add(
                z3.Or(
                    d0_bw < -64,
                    d0_bw > 63,
                    rw_bw < -bw_cap,
                    rw_bw > bw_cap,
                    rw_bw < -128,
                    rw_bw > 128,
                    rw_bw < -2048,
                    rw_bw > 2048,
                )
            )
            _require_z3_unsat(s2b, f"V5 BW16 fp16 residual bound Z3 check FAILED for K={k_val}, half={half}")

        f_l24 = 1 << k_val
        half_s = 1 << (k_val + 1)
        step_l24 = 2 * half_s
        w_l24 = z3.If(b1, y_z - f_l24, y_z)
        rem_l24 = w_l24 - ((w_l24 + half_s) / step_l24) * step_l24
        res1_l24 = z3.If(b2, z3.If(rem_l24 < 0, rem_l24 + half_s, rem_l24 - half_s), rem_l24)
        u_l24 = z3.If(b3, z3.If(res1_l24 < 0, res1_l24 + step_l24, res1_l24 - step_l24), res1_l24)
        s2c = z3.Solver()
        s2c.add(z3.Or(u_l24 < -step_l24, u_l24 > step_l24, u_l24 < -128, u_l24 > 128, u_l24 < -2048, u_l24 > 2048))
        _require_z3_unsat(s2c, f"V5 Leech24 fp16 residual bound Z3 check FAILED for K={k_val}")

    n_fp = z3.Int("v5_fp16_n")
    abs_n = z3.If(n_fp < 0, -n_fp, n_fp)
    exact_fp16 = z3.Or(*[z3.And(abs_n % (1 << e) == 0, abs_n / (1 << e) < 2048) for e in range(6)])
    s2d = z3.Solver()
    s2d.add(abs_n <= 2048, z3.Not(exact_fp16))
    _require_z3_unsat(s2d, "V5 IEEE-754 binary16 exact integer coverage |n|<=2048 FAILED")
    s2e = z3.Solver()
    s2e.add(n_fp == 2049, exact_fp16)
    _require_z3_unsat(s2e, "V5 IEEE-754 binary16 sharp boundary 2049 FAILED")
    checks += 1

    # 3. sm_89 mma.sync.aligned.m16n8k16 lane-to-tile bijections (A: 16x16, B: 16x8, C/D: 16x8) & XOR swizzle
    lane = z3.BitVec("v5_mma_lane", 8)
    reg4 = z3.BitVec("v5_mma_reg4", 8)
    reg2 = z3.BitVec("v5_mma_reg2", 8)
    hbit = z3.BitVec("v5_mma_h", 8)
    r16_bv = z3.BitVec("v5_mma_r16", 8)
    c16_bv = z3.BitVec("v5_mma_c16", 8)
    n8_bv = z3.BitVec("v5_mma_n8", 8)

    def _mma_a_fwd(l_v: z3.BitVecRef, reg_v: z3.BitVecRef, h_v: z3.BitVecRef) -> tuple[z3.BitVecRef, z3.BitVecRef]:
        g_v = z3.LShR(l_v, 2)
        t_v = l_v & 3
        return g_v + ((reg_v & 1) << 3), (t_v << 1) + (z3.LShR(reg_v, 1) << 3) + h_v

    def _mma_a_inv(r_v: z3.BitVecRef, c_v: z3.BitVecRef) -> tuple[z3.BitVecRef, z3.BitVecRef, z3.BitVecRef]:
        return ((r_v & 7) << 2) + z3.LShR(c_v & 7, 1), (z3.LShR(c_v, 3) << 1) + z3.LShR(r_v, 3), c_v & 1

    ar, ac = _mma_a_fwd(lane, reg4, hbit)
    al, areg, ah = _mma_a_inv(ar, ac)
    ia_l, ia_reg, ia_h = _mma_a_inv(r16_bv, c16_bv)
    ia_r, ia_c = _mma_a_fwd(ia_l, ia_reg, ia_h)
    s3a = z3.Solver()
    s3a.add(z3.ULT(lane, 32), z3.ULT(reg4, 4), z3.ULT(hbit, 2), z3.ULT(r16_bv, 16), z3.ULT(c16_bv, 16))
    s3a.add(
        z3.Or(
            z3.UGE(ar, 16),
            z3.UGE(ac, 16),
            al != lane,
            areg != reg4,
            ah != hbit,
            z3.UGE(ia_l, 32),
            z3.UGE(ia_reg, 4),
            z3.UGE(ia_h, 2),
            ia_r != r16_bv,
            ia_c != c16_bv,
        )
    )
    _require_z3_unsat(s3a, "V5 MMA m16n8k16 A-tile (16x16) bijection Z3 check FAILED")

    def _mma_b_fwd(l_v: z3.BitVecRef, reg_v: z3.BitVecRef, h_v: z3.BitVecRef) -> tuple[z3.BitVecRef, z3.BitVecRef]:
        g_v = z3.LShR(l_v, 2)
        t_v = l_v & 3
        return (t_v << 1) + (reg_v << 3) + h_v, g_v

    def _mma_b_inv(k_v: z3.BitVecRef, n_v: z3.BitVecRef) -> tuple[z3.BitVecRef, z3.BitVecRef, z3.BitVecRef]:
        return (n_v << 2) + z3.LShR(k_v & 7, 1), z3.LShR(k_v, 3), k_v & 1

    bk, bn = _mma_b_fwd(lane, reg2, hbit)
    bl, breg, bh = _mma_b_inv(bk, bn)
    ib_l, ib_reg, ib_h = _mma_b_inv(c16_bv, n8_bv)
    ib_k, ib_n = _mma_b_fwd(ib_l, ib_reg, ib_h)
    s3b = z3.Solver()
    s3b.add(z3.ULT(lane, 32), z3.ULT(reg2, 2), z3.ULT(hbit, 2), z3.ULT(c16_bv, 16), z3.ULT(n8_bv, 8))
    s3b.add(
        z3.Or(
            z3.UGE(bk, 16),
            z3.UGE(bn, 8),
            bl != lane,
            breg != reg2,
            bh != hbit,
            z3.UGE(ib_l, 32),
            z3.UGE(ib_reg, 2),
            z3.UGE(ib_h, 2),
            ib_k != c16_bv,
            ib_n != n8_bv,
        )
    )
    _require_z3_unsat(s3b, "V5 MMA m16n8k16 B-tile (16x8) bijection Z3 check FAILED")

    def _mma_c_fwd(l_v: z3.BitVecRef, reg_v: z3.BitVecRef) -> tuple[z3.BitVecRef, z3.BitVecRef]:
        g_v = z3.LShR(l_v, 2)
        t_v = l_v & 3
        return g_v + (z3.LShR(reg_v, 1) << 3), (t_v << 1) + (reg_v & 1)

    def _mma_c_inv(r_v: z3.BitVecRef, n_v: z3.BitVecRef) -> tuple[z3.BitVecRef, z3.BitVecRef]:
        return ((r_v & 7) << 2) + z3.LShR(n_v, 1), (z3.LShR(r_v, 3) << 1) + (n_v & 1)

    cr, cn = _mma_c_fwd(lane, reg4)
    cl, creg = _mma_c_inv(cr, cn)
    ic_l, ic_reg = _mma_c_inv(r16_bv, n8_bv)
    ic_r, ic_n = _mma_c_fwd(ic_l, ic_reg)
    s3c = z3.Solver()
    s3c.add(z3.ULT(lane, 32), z3.ULT(reg4, 4), z3.ULT(r16_bv, 16), z3.ULT(n8_bv, 8))
    s3c.add(
        z3.Or(
            z3.UGE(cr, 16),
            z3.UGE(cn, 8),
            cl != lane,
            creg != reg4,
            z3.UGE(ic_l, 32),
            z3.UGE(ic_reg, 4),
            ic_r != r16_bv,
            ic_n != n8_bv,
        )
    )
    _require_z3_unsat(s3c, "V5 MMA m16n8k16 C/D-tile (16x8) bijection Z3 check FAILED")

    # XOR-swizzle involution & 32/32 bank-conflict-free bijections
    vec_bv = z3.BitVec("v5_sw_vec", 8)
    kp_bv = z3.BitVec("v5_sw_kp", 8)
    m_bv = z3.BitVec("v5_sw_m", 8)
    l1_bv, l2_bv = z3.BitVecs("v5_sw_l1 v5_sw_l2", 8)
    mt_bv, hi_bv, side_bv = z3.BitVecs("v5_sw_mt v5_sw_hi v5_sw_side", 8)
    wbase_bv, nt_bv = z3.BitVecs("v5_sw_wbase v5_sw_nt", 8)

    def _swiz_a(v_b: z3.BitVecRef, k_b: z3.BitVecRef) -> z3.BitVecRef:
        return k_b ^ ((v_b & 4) | z3.LShR(v_b, 3))

    def _swiz_q(m_b: z3.BitVecRef, k_b: z3.BitVecRef) -> z3.BitVecRef:
        return k_b ^ (m_b & 4)

    s3d = z3.Solver()
    s3d.add(z3.ULT(vec_bv, 32), z3.ULT(kp_bv, 8), z3.ULT(m_bv, 64))
    s3d.add(
        z3.Or(
            z3.UGE(_swiz_a(vec_bv, kp_bv), 8),
            _swiz_a(vec_bv, _swiz_a(vec_bv, kp_bv)) != kp_bv,
            z3.UGE(_swiz_q(m_bv, kp_bv), 8),
            _swiz_q(m_bv, _swiz_q(m_bv, kp_bv)) != kp_bv,
        )
    )
    _require_z3_unsat(s3d, "V5 SMEM XOR swizzle involution Z3 check FAILED")

    def _bank_a_w(k_b: z3.BitVecRef, l_b: z3.BitVecRef) -> z3.BitVecRef:
        return ((l_b << 3) + _swiz_a(l_b, k_b)) & 31

    def _bank_a_r(mt_b: z3.BitVecRef, hi_b: z3.BitVecRef, sd_b: z3.BitVecRef, l_b: z3.BitVecRef) -> z3.BitVecRef:
        row_b = (mt_b << 4) + (hi_b << 3) + z3.LShR(l_b, 2)
        col_b = (l_b & 3) + (sd_b << 2)
        return ((row_b << 3) + _swiz_a(row_b, col_b)) & 31

    def _bank_q_w(wb_b: z3.BitVecRef, l_b: z3.BitVecRef) -> z3.BitVecRef:
        idx_b = (wb_b << 5) + l_b
        row_b = z3.LShR(idx_b, 3)
        col_b = idx_b & 7
        return ((row_b << 3) + _swiz_q(row_b, col_b)) & 31

    def _bank_q_r(nt_b: z3.BitVecRef, sd_b: z3.BitVecRef, l_b: z3.BitVecRef) -> z3.BitVecRef:
        row_b = (nt_b << 3) + z3.LShR(l_b, 2)
        col_b = (l_b & 3) + (sd_b << 2)
        return ((row_b << 3) + _swiz_q(row_b, col_b)) & 31

    s3e = z3.Solver()
    s3e.add(
        z3.ULT(l1_bv, 32),
        z3.ULT(l2_bv, 32),
        l1_bv != l2_bv,
        z3.ULT(kp_bv, 8),
        z3.ULT(mt_bv, 2),
        z3.ULT(hi_bv, 2),
        z3.ULT(side_bv, 2),
        z3.ULT(wbase_bv, 16),
        z3.ULT(nt_bv, 8),
    )
    s3e.add(
        z3.Or(
            _bank_a_w(kp_bv, l1_bv) == _bank_a_w(kp_bv, l2_bv),
            _bank_a_r(mt_bv, hi_bv, side_bv, l1_bv) == _bank_a_r(mt_bv, hi_bv, side_bv, l2_bv),
            _bank_q_w(wbase_bv, l1_bv) == _bank_q_w(wbase_bv, l2_bv),
            _bank_q_r(nt_bv, side_bv, l1_bv) == _bank_q_r(nt_bv, side_bv, l2_bv),
        )
    )
    _require_z3_unsat(s3e, "V5 SMEM XOR swizzle 32/32 bank-conflict-free bijection Z3 check FAILED")
    checks += 1

    # 4. Zero-multiply linear metric identity (d1^2 - d0^2 == F^2 - 2*F*|d0|, |d0| <= F) for E8/BW16
    f_lm, d0_lm, da_lm, db_lm = z3.Ints("v5_lm_F v5_lm_d0 v5_lm_da v5_lm_db")
    abs_d0 = z3.If(d0_lm < 0, -d0_lm, d0_lm)
    d1_lm = z3.If(d0_lm < 0, d0_lm + f_lm, d0_lm - f_lm)
    abs_d1 = z3.If(d1_lm < 0, -d1_lm, d1_lm)
    step_lm = 2 * f_lm
    flip_a = z3.If(da_lm >= 0, da_lm - step_lm, da_lm + step_lm)
    flip_b = z3.If(db_lm >= 0, db_lm - step_lm, db_lm + step_lm)
    abs_da = z3.If(da_lm < 0, -da_lm, da_lm)
    abs_db = z3.If(db_lm < 0, -db_lm, db_lm)
    s4 = z3.Solver()
    s4.add(f_lm > 0, abs_d0 <= f_lm)
    s4.add(
        z3.Or(
            abs_d1 != f_lm - abs_d0,
            (d1_lm * d1_lm - d0_lm * d0_lm) != (f_lm * f_lm - 2 * f_lm * abs_d0),
            (flip_a * flip_a - da_lm * da_lm) != (step_lm - 2 * abs_da) * step_lm,
            ((flip_a * flip_a - da_lm * da_lm) <= (flip_b * flip_b - db_lm * db_lm)) != (abs_db <= abs_da),
        )
    )
    _require_z3_unsat(s4, "V5 E8/BW16 zero-multiply linear metric identity Z3 check FAILED")
    checks += 1

    # 5. CPU V4 vpternlogd(0x96) 3-way XOR parity + GFNI Hexacode parity + MOG 0x11111111 complement diff
    va, vb, vc = z3.BitVecs("cpu4_a cpu4_b cpu4_c", 32)
    tern96 = (~va & ~vb & vc) | (~va & vb & ~vc) | (va & ~vb & ~vc) | (va & vb & vc)
    s5a = z3.Solver()
    s5a.add(tern96 != (va ^ vb ^ vc))
    _require_z3_unsat(s5a, "CPU V4 vpternlogd(0x96) 3-way XOR Z3 check FAILED")

    m_lane0 = 0x11111111
    d_a_mog = [z3.Int(f"cpu4_mog_dA{i}") for i in range(4)]
    e_mog = [z3.Int(f"cpu4_mog_e{i}") for i in range(4)]
    s0_mog = z3.Sum(d_a_mog)
    e_sum_mog = z3.Sum(e_mog)
    mog_diffs: list[z3.BoolRef] = []
    for c_idx in range(6):
        for p_bit in (0, 1):
            for s_idx in range(4):
                lane0_bit = (m_lane0 >> (4 * c_idx + s_idx)) & 1
                assert lane0_bit == (1 if s_idx == 0 else 0), f"MOG 0x11111111 mismatch at c={c_idx}, s={s_idx}"
                base_mask = (0x0, 0xC, 0xA, 0x6)[s_idx] if p_bit == 0 else (0xE, 0x2, 0x4, 0x8)[s_idx]
                for tb_bit in (0, 1):
                    mask = base_mask ^ (0xF if tb_bit else 0)
                    direct = z3.Sum([d_a_mog[r] + (e_mog[r] if (mask >> r) & 1 else 0) for r in range(4)])
                    if p_bit == 0:
                        sum_p0 = (z3.IntVal(0), e_mog[2] + e_mog[3], e_mog[1] + e_mog[3], e_mog[1] + e_mog[2])[s_idx]
                        fast = s0_mog + (sum_p0 if tb_bit == 0 else e_sum_mog - sum_p0)
                    else:
                        e_comp = e_sum_mog - e_mog[s_idx]
                        if tb_bit == 0:
                            fast = s0_mog + (e_comp if lane0_bit else e_mog[s_idx])
                        else:
                            fast = s0_mog + (e_mog[s_idx] if lane0_bit else e_comp)
                    mog_diffs.append(fast != direct)
    s5b = z3.Solver()
    s5b.add(z3.Or(*mog_diffs))
    _require_z3_unsat(s5b, "CPU V4 MOG 0x11111111 complement diff Z3 check FAILED")

    l24_gfni_m0 = (
        0x1111111182828282,
        0x2424242448484848,
        0x2121212142424242,
        0x1414141488888888,
        0x4141414122222222,
        0x8484848418181818,
        0x8181818112121212,
        0x4444444428282828,
    )
    l24_gfni_m1 = (
        0x1142842811428428,
        0x1142842811428428,
        0x4112248841122488,
        0x4112248841122488,
        0x8122144881221448,
        0x8122144881221448,
        0x2182441821824418,
        0x2182441821824418,
    )
    l24_gfni_m2 = (
        0x1124488282482411,
        0x2411824848821124,
        0x4288142121148842,
        0x8842211414214288,
        0x8441221818224184,
        0x4184182222188441,
        0x2812814444811228,
        0x1228448181442812,
    )
    h6_words_pk = (
        0x0000, 0x0690, 0x0BE0, 0x0D70, 0x0D0D, 0x0B9D, 0x06ED, 0x007D,
        0x0606, 0x0096, 0x0DE6, 0x0B76, 0x0B0B, 0x0D9B, 0x00EB, 0x067B,
        0x0984, 0x0F14, 0x0264, 0x04F4, 0x0489, 0x0219, 0x0F69, 0x09F9,
        0x0F82, 0x0912, 0x0462, 0x02F2, 0x028F, 0x041F, 0x096F, 0x0FFF,
        0x0EC8, 0x0858, 0x0528, 0x03B8, 0x03C5, 0x0555, 0x0825, 0x0EB5,
        0x08CE, 0x0E5E, 0x032E, 0x05BE, 0x05C3, 0x0353, 0x0E23, 0x08B3,
        0x074C, 0x01DC, 0x0CAC, 0x0A3C, 0x0A41, 0x0CD1, 0x01A1, 0x0731,
        0x014A, 0x07DA, 0x0AAA, 0x0C3A, 0x0C47, 0x0AD7, 0x07A7, 0x0137,
    )
    tb_bits = [z3.Bool(f"cpu4_gfni_tb{i}") for i in range(24)]
    p_bool = z3.Bool("cpu4_gfni_p")

    def _gfni_out_bit(x_bits: list[z3.BoolRef], qword: int, bit_idx: int, imm_bit: z3.BoolRef) -> z3.BoolRef:
        row_byte = (qword >> (8 * (7 - bit_idx))) & 0xFF
        acc = imm_bit
        for j in range(8):
            if (row_byte >> j) & 1:
                acc = z3.Xor(acc, x_bits[j])
        return acc

    gfni_diffs: list[z3.BoolRef] = []
    for wi in range(64):
        q_idx = wi // 8
        b_idx = wi % 8
        t0_b = _gfni_out_bit(tb_bits[0:8], l24_gfni_m0[q_idx], b_idx, z3.BoolVal(False))
        t1_b = _gfni_out_bit(tb_bits[8:16], l24_gfni_m1[q_idx], b_idx, z3.BoolVal(False))
        t2_b = _gfni_out_bit(tb_bits[16:24], l24_gfni_m2[q_idx], b_idx, p_bool)
        gfni_res = z3.Xor(z3.Xor(t0_b, t1_b), t2_b)
        w_pk = h6_words_pk[wi]
        ref: z3.BoolRef = p_bool
        for col in range(6):
            sym = (w_pk >> (2 * col)) & 3
            ref = z3.Xor(ref, tb_bits[4 * col + sym])
        gfni_diffs.append(gfni_res != ref)
    s5c = z3.Solver()
    s5c.add(z3.Or(*gfni_diffs))
    _require_z3_unsat(s5c, "CPU V4 GFNI L24_GFNI_M0/M1/M2 Hexacode parity Z3 check FAILED")
    checks += 1

    print(
        f"[Z3 UNSAT] Verified {checks} V5 CUDA & CPU V4 invariants "
        "(H_E8/H_L24/GS_BW16 fused half + odd-row witness + dot lift, fp16 |u|<=2048 & sharp 2049, "
        "mma m16n8k16 A/B/CD bijections + XOR swizzle 32/32 banks, E8/BW16 mul-free metric, "
        "CPU V4 vpternlogd 0x96 + GFNI H6 parity + MOG 0x11111111 diff)."
    )
    return checks


def verify_benchmarks_and_audit(root: Path) -> None:
    nv_manifest = json.loads((root / "benchmarks" / "nested_voronoi" / "final_audit_manifest.json").read_text("utf-8"))
    assert nv_manifest["overall"] == "PASS"
    nsm = nv_manifest["invariants"]["nsm_strict_order"]["values"]
    assert nsm["Z"] > nsm["E8"] > nsm["BW16"] > nsm["Leech24"]

    # Alien Silicon GFNI-2xGolay 7-for-7 Pareto check
    fs = json.loads((root / "benchmarks" / "alien_silicon" / "gfni_subbit_fastscan_results.json").read_text("utf-8"))
    g2x = fs["codecs"]["GFNI-2xGolay 1.00b vpermb"]
    rbq = fs["codecs"]["RaBitQ-1.0b (4b vpshufb)"]
    e8q = fs["codecs"]["E8Q-FS 1.0b (240pt vpermt2b)"]
    for base in (rbq, e8q):
        assert g2x["mean_cos"] > base["mean_cos"]
        assert g2x["mse"] < base["mse"]
        assert g2x["sqnr_db"] > base["sqnr_db"]
        assert g2x["ip_snr_db"] > base["ip_snr_db"]
        assert g2x["recall10_raw"] > base["recall10_raw"]
        assert g2x["cold_1t_ns_vec"] < base["cold_1t_ns_vec"]
        assert g2x["cold_8t_ns_vec"] < base["cold_8t_ns_vec"]

    # CUDA sm_89 14.03 Bv/s & 0 BDD mismatches
    gpu = json.loads((root / "benchmarks" / "alien_silicon" / "golay_lop3_sm89_results.json").read_text("utf-8"))
    assert gpu["k2_bdd"]["all_4096_syndromes_mismatches_lop3"] == 0
    assert gpu["k2_bdd"]["all_4096_syndromes_mismatches_smem_lut"] == 0
    assert gpu["k3_fastscan_1m_d768"]["Golay-[24,8,8] 0.333b"]["cold_l2_bvecs_s"] > 14.0

    # Stage 4 SphereLUT parity + Stage 2 honest GO=0, PIVOT=9, KILL=82 count
    s4_cpu = json.loads((root / "benchmarks" / "spherelut" / "stage4_cpu_avx512_results.json").read_text("utf-8"))
    s4_gpu = json.loads((root / "benchmarks" / "spherelut" / "stage4_cuda_sm89_results.json").read_text("utf-8"))
    assert s4_cpu["parity"]["avx512_vs_scalar_f32_ulp"] == 0
    assert s4_cpu["parity"]["mips_lm_head_top1_match"] is True
    assert s4_gpu["stage2_npz_max_abs_err"] < 2e-5

    sc_text = (root / "benchmarks" / "spherelut" / "stage2_ptq_scorecard.md").read_text("utf-8")
    n_go = len(re.findall(r"\*\*GO\*\*", sc_text))
    n_pivot = len(re.findall(r"\*\*PIVOT\*\*", sc_text))
    n_kill = len(re.findall(r"\*\*KILL\*\*", sc_text))
    assert (n_go, n_pivot, n_kill) == (0, 9, 82), f"Unexpected Stage 2 counts: {(n_go, n_pivot, n_kill)}"

    # V4 sm_89 CUDA NV/HNV zero-spill, exact parity, shootout, and performance gates vs V3
    v3_rows = json.loads((root / "benchmarks" / "nested_voronoi" / "cuda_sm89_v3_results.json").read_text("utf-8"))
    v4 = json.loads((root / "benchmarks" / "nested_voronoi" / "cuda_sm89_v4_results.json").read_text("utf-8"))
    v3_map = {(r["method"], int(r["D"]), float(r["B"])): r for r in v3_rows}
    v4_suite = {(r["method"], int(r["D"]), float(r["B"])): r for r in v4["suite_results"]}

    assert v4["metadata"]["zero_spill_pass"] is True
    assert v4["metadata"]["wire_format_compatible_v3"] is True
    audit = v4["ptx_cubin_audit"]
    assert len(audit) >= 40, f"Expected >=40 audited V4 kernels, got {len(audit)}"
    for krow in audit:
        assert krow["local_bytes"] == 0, f"Spill detected in {krow['kernel']}: {krow['local_bytes']} B"
        assert krow["ptx_local_decls"] == 0, f"PTX .local decl in {krow['kernel']}"
        assert krow["ptx_ld_local"] == 0 and krow["ptx_st_local"] == 0, f"PTX ld/st.local in {krow['kernel']}"

    ver = v4["verification"]
    assert ver["random_blocks_per_lattice"] >= 3072
    assert ver["adversarial_blocks_per_lattice"] >= 192
    assert ver["e8_bit_mismatches"] == 0
    assert ver["bw16_bit_mismatches"] == 0
    assert ver["leech24_suboptimal_errors"] == 0
    assert ver["leech24_hnf_roundtrip_pct"] == 100.0
    assert ver["leech24_solvers_verified"] == 6
    assert len(ver["fused_dot_parity"]) >= 30
    for frow in ver["fused_dot_parity"]:
        assert frow["max_l1_rel_err"] < 1e-5, f"Fused-dot parity exceeded 1e-5 for {frow}"

    shoot_arches = {r["arch"] for r in v4["shootout_d768"]}
    for req_arch in (
        "E8_V4_U4",
        "E8_V4_SMEM",
        "BW16_V4_QStream",
        "BW16_V4_SubWarp4",
        "L24_Warp32_P4_Branchless",
        "L24_Warp32_D6Pruned",
        "L24_SubWarp16_P4_Branchless",
        "L24_SubWarp8_P4_Branchless",
        "L24_UniformWarp_Lop3BDD",
        "L24_Thread1_Reg_D6",
    ):
        assert req_arch in shoot_arches, f"Missing shootout architecture {req_arch}"

    # Performance gates:
    # 1. Leech24 D=768 B=2.5: >=15x faster than V3 and <14.0 ms
    l24_v3_25 = v3_map[("HNV-Leech24", 768, 2.5)]["cold_l2_ms"]
    l24_v4_25 = v4_suite[("HNV-Leech24", 768, 2.5)]["cold_l2_ms"]
    assert l24_v4_25 < 14.0, f"V4 Leech24 D=768 B=2.5 cold_l2_ms={l24_v4_25} >= 14.0"
    assert l24_v3_25 / l24_v4_25 >= 15.0, f"V4 Leech24 D=768 B=2.5 speedup={l24_v3_25 / l24_v4_25:.2f}x < 15x"

    # 2. BW16 beats V3 FP16-Dense (<4.5 ms) across ALL B in {2.5, 3.0, 3.5} at D in {768, 1536} with warm <= cold
    for dim in (768, 1536):
        for meth, rate in (("HNV-BW16", 2.5), ("NV-BW16", 3.0), ("HNV-BW16", 3.5)):
            row = v4_suite[(meth, dim, rate)]
            assert row["cold_l2_ms"] < 4.5, f"V4 {meth} D={dim} B={rate} cold_l2_ms={row['cold_l2_ms']} >= 4.5"
            assert row["warm_l2_ms"] <= row["cold_l2_ms"], (
                f"V4 {meth} D={dim} B={rate} non-monotonic: warm={row['warm_l2_ms']} > cold={row['cold_l2_ms']}"
            )

    # 3. E8 D=768 >= 1.5x faster than V3 and > 90 GB/s across ALL B in {2.5, 3.0, 3.5}
    for meth, rate in (("HNV-E8", 2.5), ("NV-E8", 3.0), ("HNV-E8", 3.5)):
        v3_e8 = v3_map[(meth, 768, rate)]["cold_l2_ms"]
        v4_e8 = v4_suite[(meth, 768, rate)]
        assert v3_e8 / v4_e8["cold_l2_ms"] >= 1.5, f"V4 {meth} D=768 B={rate} speedup < 1.5x"
        assert v4_e8["cold_gb_s"] > 90.0, f"V4 {meth} D=768 B={rate} cold_gb_s={v4_e8['cold_gb_s']} <= 90"

    # 4. Vectorized half2 FP16 baseline present
    assert ("FP16-Half2-Vec", 768, 16.0) in v4_suite and ("FP16-Half2-Vec", 1536, 16.0) in v4_suite

    # V5 sm_89 CUDA Tensor-Core / Fused-Half zero-spill, parity, and quiescent performance gates
    v5 = json.loads((root / "benchmarks" / "nested_voronoi" / "cuda_sm89_v5_results.json").read_text("utf-8"))
    assert v5["metadata"]["zero_spill_pass"] is True
    assert v5["metadata"]["wire_format_compatible_v3"] is True
    v5_audit = v5["ptx_cubin_audit"]
    assert len(v5_audit) >= 80, f"Expected >=80 audited V5 kernels, got {len(v5_audit)}"
    for krow in v5_audit:
        assert krow["local_bytes"] == 0, f"V5 spill detected in {krow['kernel']}: {krow['local_bytes']} B"
        assert krow["ptx_local_decls"] == 0, f"V5 PTX .local decl in {krow['kernel']}"
        assert krow["ptx_ld_local"] == 0 and krow["ptx_st_local"] == 0, f"V5 PTX ld/st.local in {krow['kernel']}"

    v5_ver = v5["verification"]
    assert v5_ver["mma_unit_test_max_abs_err"] == 0.0
    assert v5_ver["random_blocks_per_lattice"] >= 12288
    assert v5_ver["adversarial_blocks_per_lattice"] >= 192
    assert v5_ver["e8_bit_mismatches"] == 0
    assert v5_ver["bw16_bit_mismatches"] == 0
    assert v5_ver["leech24_suboptimal_errors"] == 0
    assert v5_ver["leech24_hnf_roundtrip_pct"] == 100.0
    assert v5_ver["max_fp32_l1_rel_err"] < 1e-5
    assert v5_ver["max_mma_l1_rel_err_f16q"] < 1e-5
    assert v5_ver["max_mma_l1_rel_err_vs_f32q"] < 1e-3

    v5_suite = {(r["method"], int(r["D"]), int(r["M"]), float(r["B"])): r for r in v5["suite_results"]}
    for dim in (768, 3072):
        fp16_vec_ms = v5_suite[("FP16-Half2-Vec", dim, 1, 16.0)]["cold_l2_ms"]
        for meth, rate in (("HNV-E8", 2.5), ("NV-E8", 3.0), ("HNV-E8", 3.5)):
            e8_m1_ms = v5_suite[(meth, dim, 1, rate)]["cold_l2_ms"]
            assert e8_m1_ms < fp16_vec_ms, (
                f"V5 {meth} D={dim} M=1 B={rate} ({e8_m1_ms} ms) did not beat FP16-Half2-Vec ({fp16_vec_ms} ms)"
            )
        for batch_m in (32, 64):
            fp16_mma_ms = v5_suite[("FP16-MMA-TC", dim, batch_m, 16.0)]["cold_l2_ms"]
            for meth, rate in (("HNV-E8", 2.5), ("NV-E8", 3.0), ("HNV-E8", 3.5)):
                e8_row = v5_suite[(meth, dim, batch_m, rate)]
                assert e8_row["cold_l2_ms"] < fp16_mma_ms, (
                    f"V5 {meth} D={dim} M={batch_m} B={rate} ({e8_row['cold_l2_ms']} ms) "
                    f"did not beat FP16-MMA-TC ({fp16_mma_ms} ms)"
                )
                if dim == 768 and batch_m == 64:
                    assert e8_row["cold_tflops"] > 35.0, (
                        f"V5 {meth} D=768 M=64 B={rate} cold_tflops={e8_row['cold_tflops']} <= 35.0"
                    )

    for meth, rate in (("HNV-BW16", 2.5), ("NV-BW16", 3.0), ("HNV-BW16", 3.5)):
        bw_v4_ms = v4_suite[(meth, 768, rate)]["cold_l2_ms"]
        bw_v5_m1 = v5_suite[(meth, 768, 1, rate)]["cold_l2_ms"]
        bw_v5_m64_tf = v5_suite[(meth, 768, 64, rate)]["cold_tflops"]
        assert bw_v5_m1 < bw_v4_ms, f"V5 {meth} D=768 M=1 B={rate} ({bw_v5_m1} ms) did not beat V4 ({bw_v4_ms} ms)"
        assert bw_v5_m1 < 2.6, f"V5 {meth} D=768 M=1 B={rate} cold_l2_ms={bw_v5_m1} >= 2.6"
        assert bw_v5_m64_tf > 18.0, f"V5 {meth} D=768 M=64 B={rate} cold_tflops={bw_v5_m64_tf} <= 18.0"

    for meth, rate in (("HNV-Leech24", 2.5), ("NV-Leech24", 3.0), ("HNV-Leech24", 3.5)):
        l24_v5_m1 = v5_suite[(meth, 768, 1, rate)]["cold_l2_ms"]
        l24_v5_m64_tf = v5_suite[(meth, 768, 64, rate)]["cold_tflops"]
        assert l24_v5_m1 < 15.0, f"V5 {meth} D=768 M=1 B={rate} cold_l2_ms={l24_v5_m1} >= 15.0"
        assert l24_v5_m64_tf > 2.8, f"V5 {meth} D=768 M=64 B={rate} cold_tflops={l24_v5_m64_tf} <= 2.8"

    # CPU V4 AVX-512 parity and performance gates vs CPU V3
    cpu_v3_rows = json.loads((root / "benchmarks" / "nested_voronoi" / "cpu_avx512_v3_results.json").read_text("utf-8"))
    cpu_v4 = json.loads((root / "benchmarks" / "nested_voronoi" / "cpu_avx512_v4_results.json").read_text("utf-8"))
    assert cpu_v4["metadata"]["wire_format_compatible_v3"] is True
    cpu_ver = cpu_v4["verification"]
    assert cpu_ver["all_passed"] is True
    assert cpu_ver["e8_mismatches"] == 0
    assert cpu_ver["bw16_mismatches"] == 0
    assert all(err == 0 for err in cpu_ver["leech24_suboptimal_errors"])
    assert all(fail == 0 for fail in cpu_ver["leech24_hnf_failures"])
    assert cpu_ver["max_l1_rel_err"] < 2e-7

    cpu_v3_map = {(r["lattice"], int(r["D"]), float(r["B"])): r for r in cpu_v3_rows}
    cpu_v4_map = {(r["lattice"], int(r["D"]), int(r["M"]), float(r["B"])): r for r in cpu_v4["benchmarks"]}
    cpu_v4_fp16_ns = cpu_v4_map[("FP16-Dense", 768, 1, 16.0)]["cold_8t_ns_vec"]

    for lat_name, rate in (("HNV-E8", 2.5), ("NV-E8", 3.0), ("HNV-E8", 3.5)):
        v3_ns = cpu_v3_map[(lat_name, 768, rate)]["mt8_cold_ns_vec"]
        v4_ns = cpu_v4_map[(lat_name, 768, 1, rate)]["cold_8t_ns_vec"]
        assert v4_ns < 20.0, f"CPU V4 {lat_name} D=768 M=1 B={rate} cold_8t_ns_vec={v4_ns} >= 20.0"
        assert v4_ns < cpu_v4_fp16_ns, (
            f"CPU V4 {lat_name} D=768 M=1 B={rate} ({v4_ns} ns/v) did not beat FP16-Dense ({cpu_v4_fp16_ns} ns/v)"
        )
        assert v3_ns / v4_ns >= 8.0, f"CPU V4 {lat_name} D=768 M=1 B={rate} speedup={v3_ns / v4_ns:.2f}x < 8x"

    for lat_name, rate in (("HNV-BW16", 2.5), ("NV-BW16", 3.0), ("HNV-BW16", 3.5)):
        v3_ns = cpu_v3_map[(lat_name, 768, rate)]["mt8_cold_ns_vec"]
        v4_ns = cpu_v4_map[(lat_name, 768, 1, rate)]["cold_8t_ns_vec"]
        assert v4_ns < 60.0, f"CPU V4 {lat_name} D=768 M=1 B={rate} cold_8t_ns_vec={v4_ns} >= 60.0"
        if rate == 3.5:
            assert v3_ns / v4_ns >= 15.0, f"CPU V4 {lat_name} D=768 B=3.5 speedup={v3_ns / v4_ns:.2f}x < 15x"

    for lat_name, rate in (("HNV-Leech24", 2.5), ("NV-Leech24", 3.0), ("HNV-Leech24", 3.5)):
        v3_ns = cpu_v3_map[(lat_name, 768, rate)]["mt8_cold_ns_vec"]
        v4_ns = cpu_v4_map[(lat_name, 768, 1, rate)]["cold_8t_ns_vec"]
        v4_m16_qv = cpu_v4_map[(lat_name, 768, 16, rate)]["cold_8t_ns_qvec"]
        assert v4_ns < 450.0, f"CPU V4 {lat_name} D=768 M=1 B={rate} cold_8t_ns_vec={v4_ns} >= 450.0"
        assert v3_ns / v4_ns >= 8.0, f"CPU V4 {lat_name} D=768 M=1 B={rate} speedup={v3_ns / v4_ns:.2f}x < 8x"
        assert v4_m16_qv < 30.0, f"CPU V4 {lat_name} D=768 M=16 B={rate} cold_8t_ns_qvec={v4_m16_qv} >= 30.0"

    e8_v5_peak_tf = v5_suite[("HNV-E8", 768, 64, 2.5)]["cold_tflops"]
    l24_cpu_speedup = (
        cpu_v3_map[("HNV-Leech24", 768, 2.5)]["mt8_cold_ns_vec"]
        / cpu_v4_map[("HNV-Leech24", 768, 1, 2.5)]["cold_8t_ns_vec"]
    )
    print(
        "[Benchmarks] Verified NV NSM hierarchy, GFNI-2xGolay 7/7 Pareto, sm_89 14.03 Bv/s, "
        f"V4 sm_89 ({len(audit)} zero-spill kernels, Leech24 {l24_v3_25 / l24_v4_25:.1f}x vs V3), "
        f"V5 sm_89 ({len(v5_audit)} zero-spill kernels, E8 M=64 {e8_v5_peak_tf:.1f} TF/s), "
        f"CPU V4 AVX-512 (Leech24 {l24_cpu_speedup:.1f}x vs V3), "
        "Stage 4 parity, Stage 2 GO=0/PIVOT=9/KILL=82."
    )


ALLOWED_LEAN_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
FORBIDDEN_LEAN_TOKENS = ("sorryAx", "Lean.ofReduceBool", "Lean.ofReduceNat", "Lean.trustCompiler", "native_decide")


def verify_lean_proofs(root: Path, max_workers: int | None = None) -> None:
    lean_dir = root / "proofs" / "lean"
    pos_files = [
        ("BW16LatticeProof.lean", 7),
        ("Leech24LatticeProof.lean", 11),
        ("LeechGolayGFNIProof.lean", 16),
        ("AlienSuperoptProof.lean", 11),
        ("DualBentK4Proof.lean", 6),
        ("RmsRescalingProof.lean", 5),
        ("CudaV4TrellisProof.lean", 13),
        ("CudaV5CpuV4Proof.lean", 14),
    ]
    neg_files = [
        "BW16LatticeNeg.lean",
        "Leech24LatticeNeg.lean",
        "LeechGolayGFNINeg.lean",
        "AlienSuperoptNeg.lean",
        "CudaV4TrellisNeg.lean",
        "CudaV5CpuV4Neg.lean",
    ]

    # Schedule heaviest Lean proofs first for minimal makespan while preserving deterministic output order.
    heavy_first = [
        "LeechGolayGFNIProof.lean",
        "DualBentK4Proof.lean",
        "AlienSuperoptProof.lean",
        "Leech24LatticeProof.lean",
        "CudaV5CpuV4Proof.lean",
    ]
    all_files = [fname for fname, _ in pos_files] + neg_files
    for fname in all_files:
        assert (lean_dir / fname).is_file(), f"Missing Lean proof file: {lean_dir / fname}"

    schedule_order = [f for f in heavy_first if f in all_files] + [f for f in all_files if f not in heavy_first]
    workers = min(6, os.cpu_count() or 4) if max_workers is None else max_workers

    abort = threading.Event()
    proc_lock = threading.Lock()
    active_procs: set[subprocess.Popen[str]] = set()

    def _run_lean(fname: str) -> subprocess.CompletedProcess[str]:
        cmd = ["lean", str(lean_dir / fname)]
        with proc_lock:
            if abort.is_set():
                return subprocess.CompletedProcess(cmd, -1, "", "aborted")
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            active_procs.add(proc)
        try:
            stdout, stderr = proc.communicate()
            return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
        finally:
            with proc_lock:
                active_procs.discard(proc)

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    futures: dict[str, concurrent.futures.Future[subprocess.CompletedProcess[str]]] = {}
    try:
        futures = {fname: pool.submit(_run_lean, fname) for fname in schedule_order}

        total_thms = 0
        for fname, exp_cnt in pos_files:
            proc = futures[fname].result()
            assert proc.returncode == 0, f"Positive Lean proof {fname} failed:\n{proc.stdout}\n{proc.stderr}"
            combined = proc.stdout + "\n" + proc.stderr
            for bad in FORBIDDEN_LEAN_TOKENS:
                assert bad not in combined, f"Forbidden axiom {bad} in {fname}!"
            axiom_blocks = re.findall(r"depends on axioms:\s*\[([^\]]*)\]", combined, flags=re.DOTALL)
            for block in axiom_blocks:
                axioms = [ax.strip() for ax in block.split(",") if ax.strip()]
                unknown = [ax for ax in axioms if ax not in ALLOWED_LEAN_AXIOMS]
                assert not unknown, f"Disallowed/custom axioms {unknown} in {fname}!"
            free_cnt = len(re.findall(r"does not depend on any axioms", combined))
            cnt = len(axiom_blocks) + free_cnt
            assert cnt == exp_cnt, f"{fname}: expected {exp_cnt} #print axioms lines, got {cnt}"
            total_thms += cnt
            print(f"[Lean POS] {fname:28s}: rc=0, {cnt:2d} theorems, 0 sorryAx, 0 native_decide")

        for fname in neg_files:
            proc = futures[fname].result()
            assert proc.returncode != 0, f"Negative Lean gate {fname} UNEXPECTEDLY SUCCEEDED!"
            print(f"[Lean NEG] {fname:28s}: rc={proc.returncode} (rejected as required)")
    except BaseException:
        with proc_lock:
            abort.set()
            procs_to_stop = list(active_procs)
        for fut in futures.values():
            fut.cancel()
        for proc in procs_to_stop:
            try:
                proc.terminate()
            except OSError:
                pass
        deadline = time.monotonic() + 2.0
        for proc in procs_to_stop:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

    print(f"[Lean ALL] Verified {total_thms} positive theorems + {len(neg_files)} negative gates cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify lattice-simd artifacts, Z3 circuits, and Lean proofs.")
    parser.add_argument("--check-sha256", action="store_true", help="Verify SHA256SUMS.txt")
    parser.add_argument(
        "--check-lean", action="store_true", help="Run all 8 positive (83 thms) + 6 negative Lean 4.36.0 proofs"
    )
    args = parser.parse_args()

    if args.check_sha256:
        verify_sha256sums(REPO_ROOT)
    verify_z3_superopt_circuits(REPO_ROOT)
    verify_z3_v4_cuda_invariants(REPO_ROOT)
    verify_z3_v5_and_cpu_v4_invariants(REPO_ROOT)
    verify_benchmarks_and_audit(REPO_ROOT)
    if args.check_lean:
        verify_lean_proofs(REPO_ROOT)
    print("\nALL LATTICE-SIMD CHECKS PASSED.")


if __name__ == "__main__":
    main()
