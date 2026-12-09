"""Standalone Verification Suite for lattice-simd:
  1. SHA-256 checksum integrity (--check-sha256)
  2. Live Z3 SMT unsat formal equivalence of superoptimized lop3/vpternlogd SLP circuits
     (H6_parity, G24_parity_PT, G24_dual_P, G24_syndrome) & [24, 8, 8] GFNI affine matrices
  3. Benchmark JSON invariant checks (NSM strict hierarchy, GFNI-2xGolay 7-for-7 Pareto sweep,
     sm_89 14.03 Bv/s FastScan, Stage 4 SphereLUT parity, Stage 2 GO=0/PIVOT=9/KILL=82 count)
  4. Optional Lean 4.36.0 kernel verification of all 6 positive + 4 negative proofs (--check-lean)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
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
    print("[Benchmarks] Verified NV NSM hierarchy, GFNI-2xGolay 7/7 Pareto, sm_89 14.03 Bv/s, Stage 4 parity, Stage 2 GO=0/PIVOT=9/KILL=82.")


def verify_lean_proofs(root: Path) -> None:
    lean_dir = root / "proofs" / "lean"
    pos_files = [
        ("BW16LatticeProof.lean", 7),
        ("Leech24LatticeProof.lean", 11),
        ("LeechGolayGFNIProof.lean", 16),
        ("AlienSuperoptProof.lean", 11),
        ("DualBentK4Proof.lean", 6),
        ("RmsRescalingProof.lean", 5),
    ]
    neg_files = [
        "BW16LatticeNeg.lean",
        "Leech24LatticeNeg.lean",
        "LeechGolayGFNINeg.lean",
        "AlienSuperoptNeg.lean",
    ]
    total_thms = 0
    for fname, exp_cnt in pos_files:
        proc = subprocess.run(["lean", str(lean_dir / fname)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Positive Lean proof {fname} failed:\n{proc.stdout}\n{proc.stderr}"
        combined = proc.stdout + "\n" + proc.stderr
        for bad in ("sorryAx", "Lean.ofReduceBool", "native_decide"):
            assert bad not in combined, f"Forbidden axiom {bad} in {fname}!"
        cnt = len(re.findall(r"(depends on axioms:|does not depend on any axioms)", combined))
        assert cnt == exp_cnt, f"{fname}: expected {exp_cnt} #print axioms lines, got {cnt}"
        total_thms += cnt
        print(f"[Lean POS] {fname:28s}: rc=0, {cnt:2d} theorems, 0 sorryAx, 0 native_decide")

    for fname in neg_files:
        proc = subprocess.run(["lean", str(lean_dir / fname)], capture_output=True, text=True, check=False)
        assert proc.returncode != 0, f"Negative Lean gate {fname} UNEXPECTEDLY SUCCEEDED!"
        print(f"[Lean NEG] {fname:28s}: rc={proc.returncode} (rejected as required)")

    print(f"[Lean ALL] Verified {total_thms} positive theorems + {len(neg_files)} negative gates cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify lattice-simd artifacts, Z3 circuits, and Lean proofs.")
    parser.add_argument("--check-sha256", action="store_true", help="Verify SHA256SUMS.txt")
    parser.add_argument("--check-lean", action="store_true", help="Run all 6 positive + 4 negative Lean 4.36.0 proofs")
    args = parser.parse_args()

    if args.check_sha256:
        verify_sha256sums(REPO_ROOT)
    verify_z3_superopt_circuits(REPO_ROOT)
    verify_benchmarks_and_audit(REPO_ROOT)
    if args.check_lean:
        verify_lean_proofs(REPO_ROOT)
    print("\nALL LATTICE-SIMD CHECKS PASSED.")


if __name__ == "__main__":
    main()
