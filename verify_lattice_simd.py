"""Standalone Verification Suite for lattice-simd:
  1. SHA-256 checksum integrity (--check-sha256)
  2. Live Z3 SMT unsat formal equivalence of superoptimized lop3/vpternlogd SLP circuits
     (H6_parity, G24_parity_PT, G24_dual_P, G24_syndrome), [24, 8, 8] GFNI affine matrices,
     and V4 sm_89 CUDA NV/HNV trellis, Bit-31 XOR-in-IADD3, pack16, and DP bit-packing invariants
  3. Benchmark JSON invariant checks (NSM strict hierarchy, GFNI-2xGolay 7-for-7 Pareto sweep,
     sm_89 14.03 Bv/s FastScan, V4 sm_89 zero-spill/parity/shootout/performance gates,
     Stage 4 SphereLUT parity, Stage 2 GO=0/PIVOT=9/KILL=82 count)
  4. Optional Lean 4.36.0 kernel verification of all 7 positive (69 thms) + 5 negative proofs (--check-lean)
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

    print(
        "[Benchmarks] Verified NV NSM hierarchy, GFNI-2xGolay 7/7 Pareto, sm_89 14.03 Bv/s, "
        f"V4 sm_89 ({len(audit)} zero-spill kernels, Leech24 {l24_v3_25 / l24_v4_25:.1f}x vs V3), "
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
    ]
    neg_files = [
        "BW16LatticeNeg.lean",
        "Leech24LatticeNeg.lean",
        "LeechGolayGFNINeg.lean",
        "AlienSuperoptNeg.lean",
        "CudaV4TrellisNeg.lean",
    ]

    # Schedule heaviest Lean proofs first for minimal makespan while preserving deterministic output order.
    heavy_first = [
        "LeechGolayGFNIProof.lean",
        "DualBentK4Proof.lean",
        "AlienSuperoptProof.lean",
        "Leech24LatticeProof.lean",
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
        "--check-lean", action="store_true", help="Run all 7 positive (69 thms) + 5 negative Lean 4.36.0 proofs"
    )
    args = parser.parse_args()

    if args.check_sha256:
        verify_sha256sums(REPO_ROOT)
    verify_z3_superopt_circuits(REPO_ROOT)
    verify_z3_v4_cuda_invariants(REPO_ROOT)
    verify_benchmarks_and_audit(REPO_ROOT)
    if args.check_lean:
        verify_lean_proofs(REPO_ROOT)
    print("\nALL LATTICE-SIMD CHECKS PASSED.")


if __name__ == "__main__":
    main()
