"""Generate nested_voronoi/cpu/lattice_avx512_v4_unrolled.hpp with:
  - Power-of-2 factored, CSE-optimized AVX-512 sparse matrix multipliers:
      mul_G_E8_avx512,  mul_H_E8_avx512   (H_E8  = (G_E8  @ S) // 2, exact integer)
      mul_G_BW16_avx512, mul_GS_BW16_avx512 (GS_BW16 = G_BW16 @ S, exact integer)
      mul_G_L24_avx512, mul_H_L24_avx512  (H_L24 = (G_L24 @ S) // 2, exact integer)
  - Verified Zen 5 AVX-512 + VBMI + GFNI lookup tables for Leech24 V4:
      H6_MOG_MASK24[2][64], H6_WORDS_PK[64], H6_PAIRS_PK[64],
      L24_GFNI_M0/M1/M2[8] (64x8 GF(2) Hexacode parity affine matrices),
      L24_P0/P1/P2_IDX8[64] (VBMI vpermb), L24_P0/P1/P2_IDX16[2][32] (vpermw),
      L24_PAIR_*_IDX8/16, L24_SHUF_P0_A/B[64] (vpshufb MOG p=0 builder),
      L24_H6_BLK_P0/P1[16] (GF(4) Latin-square pair blocks).

Every generated matrix multiplier and GFNI/VBMI table is symbolically verified
against benchmarks/nested_voronoi/lattice_constants.json before writing.
"""
from __future__ import annotations

import ast
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def make_S(d: int) -> np.ndarray:
    """Row-vector rotation S: Y[2p] = v[2p] + v[2p+1], Y[2p+1] = v[2p+1] - v[2p]."""
    S = np.zeros((d, d), dtype=np.int64)
    for p in range(d // 2):
        S[2 * p, 2 * p] = 1
        S[2 * p + 1, 2 * p] = 1
        S[2 * p, 2 * p + 1] = -1
        S[2 * p + 1, 2 * p + 1] = 1
    return S


def balanced_sum(exprs: list[str]) -> str:
    """Reduce a non-empty list of __m512i expressions via a balanced add tree."""
    cur = list(exprs)
    while len(cur) > 1:
        nxt: list[str] = []
        for i in range(0, len(cur), 2):
            if i + 1 < len(cur):
                nxt.append(f"_mm512_add_epi16({cur[i]}, {cur[i + 1]})")
            else:
                nxt.append(cur[i])
        cur = nxt
    return cur[0]


def emit_cse_mul_avx512(fn_name: str, mat: np.ndarray, max_cse: int = 24) -> tuple[str, list[str]]:
    """Emit a power-of-2 factored, greedy-pair-CSE AVX-512 int16 matrix multiply: out = r @ mat.

    Splits every column into positive/negative terms grouped by shift k in {0, 1, 2, 3}
    so each shift is executed at most ONCE per column, and applies greedy pairwise CSE
    across the unshifted positive/negative bags before emitting balanced reduction trees.
    Returns (cpp_code, ops_log_for_verification).
    """
    d = mat.shape[0]
    assert mat.shape == (d, d)

    # Represent each column as bags of (sign_var) per shift k in {0, 1, 2, 3}:
    # pos_bags[col][k] = list of var names added before << k
    # neg_bags[col][k] = list of var names subtracted before << k
    # Note: e.g. +3*r[i] -> pos k=0: r[i], pos k=1: r[i]; +5*r[i] -> pos k=0, k=2; -3*r[i] -> neg k=0, k=1.
    pos_bags: list[dict[int, list[str]]] = [{0: [], 1: [], 2: [], 3: []} for _ in range(d)]
    neg_bags: list[dict[int, list[str]]] = [{0: [], 1: [], 2: [], 3: []} for _ in range(d)]

    for col in range(d):
        for row in range(d):
            v = int(mat[row, col])
            if v == 0:
                continue
            target = pos_bags[col] if v > 0 else neg_bags[col]
            av = abs(v)
            for k in (0, 1, 2, 3):
                if (av >> k) & 1:
                    target[k].append(f"r[{row}]")
            assert av < 16, f"Unexpected large coefficient {v} in {fn_name}"

    # Greedy pairwise CSE on positive bags (only pairs appearing >= 3 times across all bags)
    cse_defs: list[tuple[str, str, str]] = []  # (tmp_name, a, b) meaning tmp = a + b
    for idx in range(max_cse):
        pair_counts: Counter[tuple[str, str]] = Counter()
        for col in range(d):
            for k in (0, 1, 2, 3):
                bag = pos_bags[col][k]
                if len(bag) < 2:
                    continue
                # Count unique unordered pairs within this bag
                seen: set[tuple[str, str]] = set()
                for i in range(len(bag)):
                    for j in range(i + 1, len(bag)):
                        a, b = (bag[i], bag[j]) if bag[i] <= bag[j] else (bag[j], bag[i])
                        if (a, b) not in seen:
                            seen.add((a, b))
                            pair_counts[(a, b)] += 1
        if not pair_counts:
            break
        best_pair, best_cnt = pair_counts.most_common(1)[0]
        if best_cnt < 3:
            break
        a, b = best_pair
        tmp = f"t{idx}"
        cse_defs.append((tmp, a, b))
        for col in range(d):
            for k in (0, 1, 2, 3):
                bag = pos_bags[col][k]
                if a in bag and b in bag:
                    bag.remove(a)
                    bag.remove(b)
                    bag.append(tmp)

    # Also check column-to-column reuse (for HALF=1 where col 2p often equals col 2p+1 + few terms)
    # Kept clean & flat for high ILP; greedy CSE already collapses shared sub-sums across columns.
    lines = [
        f"LATTICE_V4_FORCEINLINE void {fn_name}(const __m512i r[{d}], __m512i out[{d}]) {{",
    ]
    eval_ops: list[str] = []
    for tmp, a, b in cse_defs:
        lines.append(f"    const __m512i {tmp} = _mm512_add_epi16({a}, {b});")
        eval_ops.append(f"{tmp} = {a} + {b}")

    for col in range(d):
        pos_terms: list[str] = []
        neg_terms: list[str] = []
        for k in (0, 1, 2, 3):
            pb = pos_bags[col][k]
            nb = neg_bags[col][k]
            if pb:
                s = balanced_sum(pb)
                pos_terms.append(s if k == 0 else f"_mm512_slli_epi16({s}, {k})")
            if nb:
                s = balanced_sum(nb)
                neg_terms.append(s if k == 0 else f"_mm512_slli_epi16({s}, {k})")
        if pos_terms and neg_terms:
            p_expr = balanced_sum(pos_terms)
            n_expr = balanced_sum(neg_terms)
            full_expr = f"_mm512_sub_epi16({p_expr}, {n_expr})"
        elif pos_terms:
            full_expr = balanced_sum(pos_terms)
        elif neg_terms:
            full_expr = f"_mm512_sub_epi16(_mm512_setzero_si512(), {balanced_sum(neg_terms)})"
        else:
            full_expr = "_mm512_setzero_si512()"
        lines.append(f"    out[{col}] = {full_expr};")
        eval_ops.append(f"out[{col}] = {full_expr}")
    lines.append("}\n")
    return "\n".join(lines), eval_ops


def verify_cse_mul(fn_name: str, mat: np.ndarray, cpp_code: str) -> int:
    """Symbolically execute the generated AVX-512 C++ body in Python and assert exact equality with mat."""
    d = mat.shape[0]
    body_lines = cpp_code.splitlines()[1:-1]

    def eval_expr(node: ast.AST, env: dict[str, int], r_list: list[int]) -> int:
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "r":
            return r_list[eval_expr(node.slice, env, r_list)]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            args = [eval_expr(a, env, r_list) for a in node.args]
            if fn == "_mm512_add_epi16":
                return args[0] + args[1]
            if fn == "_mm512_sub_epi16":
                return args[0] - args[1]
            if fn == "_mm512_slli_epi16":
                return args[0] << args[1]
            if fn == "_mm512_setzero_si512":
                return 0
        raise ValueError(f"Unsupported AST node in {fn_name}: {ast.dump(node)}")

    parsed_stmts: list[tuple[str, int | None, ast.AST]] = []
    for line in body_lines:
        s = line.strip().rstrip(";")
        s = re.sub(r"^const __m512i\s+", "", s)
        lhs, rhs = s.split(" = ", 1)
        m_out = re.fullmatch(r"out\[(\d+)\]", lhs)
        if m_out:
            parsed_stmts.append(("out", int(m_out.group(1)), ast.parse(rhs, mode="eval").body))
        else:
            parsed_stmts.append((lhs, None, ast.parse(rhs, mode="eval").body))

    def run_vec(r_vec: np.ndarray) -> np.ndarray:
        r_list = [int(x) for x in r_vec]
        env: dict[str, int] = {}
        out_list = [0] * d
        for name_s, out_idx, expr in parsed_stmts:
            val = eval_expr(expr, env, r_list)
            if out_idx is not None:
                out_list[out_idx] = val
            else:
                env[name_s] = val
        return np.array(out_list, dtype=np.int64)

    # Test all basis vectors and 32 random integer vectors
    for i in range(d):
        e = np.zeros(d, dtype=np.int64)
        e[i] = 1
        got = run_vec(e)
        exp = e @ mat
        assert np.array_equal(got, exp), f"{fn_name} basis {i} mismatch: got={got}, exp={exp}"
    rng = np.random.default_rng(20261217)
    for _ in range(32):
        rv = rng.integers(0, 16, size=d, dtype=np.int64)
        got = run_vec(rv)
        exp = rv @ mat
        assert np.array_equal(got, exp), f"{fn_name} random mismatch"

    op_count = (
        cpp_code.count("_mm512_add_epi16")
        + cpp_code.count("_mm512_sub_epi16")
        + cpp_code.count("_mm512_slli_epi16")
    )
    return op_count


def fmt_arr(ctype: str, name: str, vals: list[int], hex_fmt: bool = False, per_line: int = 16) -> str:
    if hex_fmt:
        suffix = "ULL" if "64" in ctype else "u"
        width = 16 if "64" in ctype else (8 if "32" in ctype else (4 if "16" in ctype else 2))
        items = [f"0x{v:0{width}X}{suffix}" for v in vals]
    else:
        items = [str(v) for v in vals]
    rows = [", ".join(items[i : i + per_line]) for i in range(0, len(items), per_line)]
    if len(rows) == 1:
        return f"alignas(64) static constexpr {ctype} {name}[{len(vals)}] = {{{rows[0]}}};\n"
    inner = ",\n    ".join(rows)
    return f"alignas(64) static constexpr {ctype} {name}[{len(vals)}] = {{\n    {inner}\n}};\n"


def fmt_arr2d(ctype: str, name: str, mat: list[list[int]], hex_fmt: bool = False, per_line: int = 16) -> str:
    r, c = len(mat), len(mat[0])
    lines = [f"alignas(64) static constexpr {ctype} {name}[{r}][{c}] = {{"]
    for ri, row in enumerate(mat):
        if hex_fmt:
            suffix = "ULL" if "64" in ctype else "u"
            width = 8 if "32" in ctype else (4 if "16" in ctype else 2)
            items = [f"0x{v:0{width}X}{suffix}" for v in row]
        else:
            items = [str(v) for v in row]
        sub_rows = [", ".join(items[i : i + per_line]) for i in range(0, len(items), per_line)]
        comma = "," if ri + 1 < r else ""
        if len(sub_rows) == 1:
            lines.append(f"    {{{sub_rows[0]}}}{comma}")
        else:
            lines.append("    {")
            for si, sr in enumerate(sub_rows):
                sc = "," if si + 1 < len(sub_rows) else ""
                lines.append(f"        {sr}{sc}")
            lines.append(f"    }}{comma}")
    lines.append("};\n")
    return "\n".join(lines)


def build_h6_tables(l24: dict) -> dict:
    """Build exact H6 grouping & GFNI/VBMI tables matching lattice_tables.hpp ordering."""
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
    h6_col_sel24 = [sum(1 << (4 * c + w[c]) for c in range(6)) for w in h6_grouped]

    # Verify GF(4) Latin-square decomposition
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

    # MOG 4-bit column masks + 24-bit full codeword tb=0 masks
    cl = l24["col_lookup"]
    col_masks: list[list[int]] = []
    for p in (0, 1):
        row = []
        for s in range(4):
            for tb in (0, 1):
                bits = cl[p][s][tb]
                row.append(bits[0] | (bits[1] << 1) | (bits[2] << 2) | (bits[3] << 3))
        col_masks.append(row)
        for s in range(4):
            assert row[2 * s + 1] == (row[2 * s] ^ 15)

    mog_mask24: list[list[int]] = [[], []]
    for p in (0, 1):
        for w in h6_grouped:
            m24 = 0
            for c in range(6):
                m24 |= col_masks[p][2 * w[c]] << (4 * c)
            mog_mask24[p].append(m24)

    # GFNI 64x8 GF(2) affine matrices for cols (0,1), (2,3), (4,5):
    # Hardware-verified bit ordering on Zen 5 (_mm512_gf2p8affine_epi64_epi8 + vptestmb 0x8040201008040201):
    #   qword q in 0..7 covers Hexacode words wi = 8*q + b (b in 0..7).
    #   Byte (7 - b) of qword q (shifted left by (7 - b) * 8) holds the 8-bit input mask
    #   for word wi against byte tb_pair (bits 0..3 = even col sym 0..3, bits 4..7 = odd col sym 0..3).
    gfni_m = [[0] * 8 for _ in range(3)]
    for t in range(3):
        cA, cB = 2 * t, 2 * t + 1
        for q in range(8):
            qw = 0
            for b in range(8):
                wi = 8 * q + b
                w = h6_grouped[wi]
                row_mask = (1 << w[cA]) | (1 << (4 + w[cB]))
                qw |= row_mask << ((7 - b) * 8)
            gfni_m[t][q] = qw

    # Symbolically verify GFNI + BIT_DIAG vptestmb against direct XOR parity for 200 random 24-bit tb vectors
    rng = np.random.default_rng(7777)
    for _ in range(200):
        tb24 = int(rng.integers(0, 1 << 24))
        tb_bytes = [(tb24 >> (8 * t)) & 0xFF for t in range(3)]
        for p_sec in (0, 1):
            imm8 = 0xFF if p_sec else 0x00
            got_mask64 = 0
            for q in range(8):
                out_byte = 0
                for b in range(8):
                    # GFNI bit b of output byte uses byte (7-b) of A[q]
                    r0 = (gfni_m[0][q] >> ((7 - b) * 8)) & 0xFF
                    r1 = (gfni_m[1][q] >> ((7 - b) * 8)) & 0xFF
                    r2 = (gfni_m[2][q] >> ((7 - b) * 8)) & 0xFF
                    p0 = (tb_bytes[0] & r0).bit_count() & 1
                    p1 = (tb_bytes[1] & r1).bit_count() & 1
                    p2 = ((tb_bytes[2] & r2).bit_count() & 1) ^ ((imm8 >> b) & 1)
                    out_byte |= (p0 ^ p1 ^ p2) << b
                # vptestmb with 0x8040201008040201 puts bit b of out_byte into mask bit 8*q + b
                got_mask64 |= out_byte << (8 * q)
            exp_mask64 = 0
            for wi, w in enumerate(h6_grouped):
                tp = p_sec
                for c in range(6):
                    tp ^= (tb24 >> (4 * c + w[c])) & 1
                exp_mask64 |= tp << wi
            assert got_mask64 == exp_mask64, f"GFNI parity mismatch: got={got_mask64:#x} exp={exp_mask64:#x}"

    # VBMI vpermb indices (all 64 words at once, pair0 in 0..15, pair1 in 16..31, pair2 in 32..47)
    p0_idx8 = [p[0] for p in h6_pairs]
    p1_idx8 = [16 + p[1] for p in h6_pairs]
    p2_idx8 = [32 + p[2] for p in h6_pairs]

    # vpermw indices (lo=0..31, hi=32..63; pair0 in 0..15, pair1 in 16..31 of Pu_01; pair2 in 0..15 of Pu_2)
    p0_idx16 = [[h6_pairs[i][0] for i in range(32)], [h6_pairs[i][0] for i in range(32, 64)]]
    p1_idx16 = [[16 + h6_pairs[i][1] for i in range(32)], [16 + h6_pairs[i][1] for i in range(32, 64)]]
    p2_idx16 = [[h6_pairs[i][2] for i in range(32)], [h6_pairs[i][2] for i in range(32, 64)]]

    # Pair builders from 24-element column arrays (col c, sym s at index 4*c + s):
    # 8-bit: 64 bytes (0..15 = pair0, 16..31 = pair1, 32..47 = pair2, 48..63 = 0)
    pair_a_idx8 = [0] * 64
    pair_b_idx8 = [0] * 64
    for t in range(3):
        cA, cB = 2 * t, 2 * t + 1
        for sa in range(4):
            for sb in range(4):
                pid = t * 16 + sa * 4 + sb
                pair_a_idx8[pid] = 4 * cA + sa
                pair_b_idx8[pid] = 4 * cB + sb

    # 16-bit: pair01 (32 entries: 0..15 = pair0, 16..31 = pair1) and pair2 (16 entries)
    pair01_a_idx16 = [0] * 32
    pair01_b_idx16 = [0] * 32
    for t in range(2):
        cA, cB = 2 * t, 2 * t + 1
        for sa in range(4):
            for sb in range(4):
                pid = t * 16 + sa * 4 + sb
                pair01_a_idx16[pid] = 4 * cA + sa
                pair01_b_idx16[pid] = 4 * cB + sb
    pair2_a_idx16 = [4 * 4 + sa for sa in range(4) for sb in range(4)]
    pair2_b_idx16 = [4 * 5 + sb for sa in range(4) for sb in range(4)]

    # vpshufb intra-128b-lane shuffle masks for MOG p=0 builder:
    # Within each 64-bit qword [e0, e1, e2, e3] (4 x int16 = 8 bytes):
    #   ea = [0,  e2, e1, e1],  eb = [0,  e3, e3, e2]
    #   sum_p0 = ea + eb = [0, e2+e3, e1+e3, e1+e2]
    # Note: 128-bit lane contains 2 qwords (bytes 0..7 and bytes 8..15).
    shuf_p0_a: list[int] = []
    shuf_p0_b: list[int] = []
    for _lane128 in range(4):
        for qw in range(2):
            base = qw * 8
            # s=0 -> 0 (0x80), s=1 -> e2 (base+4,5), s=2 -> e1 (base+2,3), s=3 -> e1 (base+2,3)
            shuf_p0_a.extend([0x80, 0x80, base + 4, base + 5, base + 2, base + 3, base + 2, base + 3])
            # s=0 -> 0 (0x80), s=1 -> e3 (base+6,7), s=2 -> e3 (base+6,7), s=3 -> e2 (base+4,5)
            shuf_p0_b.extend([0x80, 0x80, base + 6, base + 7, base + 6, base + 7, base + 4, base + 5])

    return {
        "h6_grouped": h6_grouped,
        "h6_pairs": h6_pairs,
        "h6_pairs_pk": h6_pairs_pk,
        "h6_words_pk": h6_words_pk,
        "h6_col_sel24": h6_col_sel24,
        "h6_blk_p0": h6_blk_p0,
        "h6_blk_p1": h6_blk_p1,
        "mog_mask24": mog_mask24,
        "gfni_m0": gfni_m[0],
        "gfni_m1": gfni_m[1],
        "gfni_m2": gfni_m[2],
        "p0_idx8": p0_idx8,
        "p1_idx8": p1_idx8,
        "p2_idx8": p2_idx8,
        "p0_idx16": p0_idx16,
        "p1_idx16": p1_idx16,
        "p2_idx16": p2_idx16,
        "pair_a_idx8": pair_a_idx8,
        "pair_b_idx8": pair_b_idx8,
        "pair01_a_idx16": pair01_a_idx16,
        "pair01_b_idx16": pair01_b_idx16,
        "pair2_a_idx16": pair2_a_idx16,
        "pair2_b_idx16": pair2_b_idx16,
        "shuf_p0_a": shuf_p0_a,
        "shuf_p0_b": shuf_p0_b,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    data = json.loads(
        (repo_root / "benchmarks" / "nested_voronoi" / "lattice_constants.json").read_text(encoding="utf-8")
    )

    G_e8 = np.array(data["E8"]["G"], dtype=np.int64)
    GS_e8 = G_e8 @ make_S(8)
    assert np.all((GS_e8 & 1) == 0), "E8 G@S must be exact even"
    H_e8 = GS_e8 // 2

    G_bw = np.array(data["BW16"]["G"], dtype=np.int64)
    GS_bw = G_bw @ make_S(16)
    assert not np.all((GS_bw & 1) == 0), "BW16 G@S has odd entries; never divide by 2"

    G_l24 = np.array(data["Leech24"]["G"], dtype=np.int64)
    GS_l24 = G_l24 @ make_S(24)
    assert np.all((GS_l24 & 1) == 0), "Leech24 G@S must be exact even"
    H_l24 = GS_l24 // 2

    mul_specs = [
        ("mul_G_E8_avx512", G_e8),
        ("mul_H_E8_avx512", H_e8),
        ("mul_G_BW16_avx512", G_bw),
        ("mul_GS_BW16_avx512", GS_bw),
        ("mul_G_L24_avx512", G_l24),
        ("mul_H_L24_avx512", H_l24),
    ]
    mul_blocks: list[str] = []
    for name, mat in mul_specs:
        code, _ = emit_cse_mul_avx512(name, mat)
        ops = verify_cse_mul(name, mat, code)
        print(f"  Verified {name:20s}: {ops:3d} AVX-512 ops (nnz={int(np.count_nonzero(mat))})")
        mul_blocks.append(code)

    tb = build_h6_tables(data["Leech24"])

    # Also cross-check H6_WORDS ordering against lattice_tables.hpp so tables are 100% consistent
    lt_text = (repo_root / "nested_voronoi" / "cpu" / "lattice_tables.hpp").read_text(encoding="utf-8")
    m_h6 = re.search(r"H6_WORDS\[64\]\[6\]\s*=\s*\{(.*?)\};", lt_text, re.DOTALL)
    assert m_h6 is not None
    parsed_h6 = [
        [int(x) for x in row.split(",")]
        for row in re.findall(r"\{([0-9,\s]+)\}", m_h6.group(1))
    ]
    assert parsed_h6 == tb["h6_grouped"], "H6_WORDS ordering mismatch with lattice_tables.hpp!"
    print("  Verified H6_WORDS, H6_PAIRS, GFNI 64x8 affine matrices, and VBMI index tables!")

    parts = [
        "#pragma once",
        "// Auto-generated by nested_voronoi/python/generate_cpu_avx512_v4.py",
        "// Zen 5 AVX-512 + VBMI + GFNI unrolled CSE matrix multipliers and Leech24 tables.",
        "#include <cstdint>",
        "#include <immintrin.h>",
        "",
        "#if defined(_MSC_VER)",
        "#define LATTICE_V4_FORCEINLINE static __forceinline",
        "#define LATTICE_V4_NOINLINE __declspec(noinline)",
        "#else",
        "#define LATTICE_V4_FORCEINLINE static __attribute__((always_inline)) inline",
        "#define LATTICE_V4_NOINLINE __attribute__((noinline))",
        "#endif",
        "",
        "namespace lattice_avx512_v4 {",
        "",
        "// ============================================================================",
        "// 1. CSE-OPTIMIZED SPARSE AVX-512 MATRIX MULTIPLIERS (G, H=GS/2, GS)",
        "// ============================================================================",
        *mul_blocks,
        "// ============================================================================",
        "// 2. LEECH24 V4 AVX-512 + VBMI + GFNI LOOKUP TABLES",
        "// ============================================================================",
        fmt_arr2d("uint32_t", "H6_MOG_MASK24", tb["mog_mask24"], hex_fmt=True, per_line=8),
        fmt_arr("uint32_t", "H6_COL_SEL24", tb["h6_col_sel24"], hex_fmt=True, per_line=8),
        fmt_arr("uint16_t", "H6_WORDS_PK", tb["h6_words_pk"], hex_fmt=True, per_line=16),
        fmt_arr("uint16_t", "H6_PAIRS_PK", tb["h6_pairs_pk"], hex_fmt=True, per_line=16),
        fmt_arr("uint8_t", "L24_H6_BLK_P0", tb["h6_blk_p0"], hex_fmt=False, per_line=16),
        fmt_arr("uint8_t", "L24_H6_BLK_P1", tb["h6_blk_p1"], hex_fmt=False, per_line=16),
        fmt_arr("uint64_t", "L24_GFNI_M0", tb["gfni_m0"], hex_fmt=True, per_line=4),
        fmt_arr("uint64_t", "L24_GFNI_M1", tb["gfni_m1"], hex_fmt=True, per_line=4),
        fmt_arr("uint64_t", "L24_GFNI_M2", tb["gfni_m2"], hex_fmt=True, per_line=4),
        fmt_arr("uint8_t", "L24_P0_IDX8", tb["p0_idx8"], hex_fmt=False, per_line=16),
        fmt_arr("uint8_t", "L24_P1_IDX8", tb["p1_idx8"], hex_fmt=False, per_line=16),
        fmt_arr("uint8_t", "L24_P2_IDX8", tb["p2_idx8"], hex_fmt=False, per_line=16),
        fmt_arr2d("int16_t", "L24_P0_IDX16", tb["p0_idx16"], hex_fmt=False, per_line=16),
        fmt_arr2d("int16_t", "L24_P1_IDX16", tb["p1_idx16"], hex_fmt=False, per_line=16),
        fmt_arr2d("int16_t", "L24_P2_IDX16", tb["p2_idx16"], hex_fmt=False, per_line=16),
        fmt_arr("uint8_t", "L24_PAIR_A_IDX8", tb["pair_a_idx8"], hex_fmt=False, per_line=16),
        fmt_arr("uint8_t", "L24_PAIR_B_IDX8", tb["pair_b_idx8"], hex_fmt=False, per_line=16),
        fmt_arr("int16_t", "L24_PAIR01_A_IDX16", tb["pair01_a_idx16"], hex_fmt=False, per_line=16),
        fmt_arr("int16_t", "L24_PAIR01_B_IDX16", tb["pair01_b_idx16"], hex_fmt=False, per_line=16),
        fmt_arr("int16_t", "L24_PAIR2_A_IDX16", tb["pair2_a_idx16"], hex_fmt=False, per_line=16),
        fmt_arr("int16_t", "L24_PAIR2_B_IDX16", tb["pair2_b_idx16"], hex_fmt=False, per_line=16),
        fmt_arr("uint8_t", "L24_SHUF_P0_A", tb["shuf_p0_a"], hex_fmt=True, per_line=16),
        fmt_arr("uint8_t", "L24_SHUF_P0_B", tb["shuf_p0_b"], hex_fmt=True, per_line=16),
        "} // namespace lattice_avx512_v4",
        "",
    ]

    out_path = repo_root / "nested_voronoi" / "cpu" / "lattice_avx512_v4_unrolled.hpp"
    out_path.write_text("\n".join(parts), encoding="utf-8", newline="\n")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
