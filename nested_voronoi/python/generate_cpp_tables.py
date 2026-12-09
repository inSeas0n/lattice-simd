"""Generate cpu/lattice_tables.hpp (shared by CPU AVX-512 & sm_89 CUDA kernels)
directly from results/lattice_constants.json.
"""
from __future__ import annotations

import json
from pathlib import Path


def fmt_mat_i8(name: str, M: list[list[int]]) -> str:
    rows, cols = len(M), len(M[0])
    body = ",\n".join("    {" + ", ".join(str(x) for x in r) + "}" for r in M)
    return f"alignas(64) static constexpr int8_t {name}[{rows}][{cols}] = {{\n{body}\n}};\n"


def fmt_mat_u8(name: str, M: list[list[int]]) -> str:
    rows, cols = len(M), len(M[0])
    body = ",\n".join("    {" + ", ".join(str(x) for x in r) + "}" for r in M)
    return f"alignas(64) static constexpr uint8_t {name}[{rows}][{cols}] = {{\n{body}\n}};\n"


def main() -> None:
    data = json.loads(
        (Path(__file__).resolve().parents[2] / "benchmarks" / "nested_voronoi" / "lattice_constants.json").read_text(encoding="utf-8")
    )
    e8 = data["E8"]
    bw = data["BW16"]
    l24 = data["Leech24"]

    # Order H6_words into the 4 disjoint 4x4 blocks (so grp g in 0..3 has 16 codewords!)
    h6 = l24["H6_words"]
    # Group by (w[0]^w[1], ...)? Use exact bipartite components!
    from collections import defaultdict
    adj = defaultdict(set)
    for w in h6:
        t = tuple(w)
        adj[("L", t[:2])].add(("R", t[4:]))
        adj[("R", t[4:])].add(("L", t[:2]))
    visited = set()
    h6_grouped = []
    for node in sorted(adj):
        if node not in visited:
            comp = set()
            st = [node]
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
    assert len(h6_grouped) == 64

    # Pack H6_WORDS as pair indices p0 = w0*4 + w1, p1 = w2*4 + w3, p2 = w4*4 + w5 (0..15)
    h6_pairs = [[w[0] * 4 + w[1], w[2] * 4 + w[3], w[4] * 4 + w[5]] for w in h6_grouped]

    # Pack col_lookup[p][s][tb] as 4-bit mask (bit r = col_lookup[p][s][tb][r])
    col_masks = []
    cl = l24["col_lookup"]
    for p in (0, 1):
        row = []
        for s in range(4):
            for tb in (0, 1):
                bits = cl[p][s][tb]
                m = bits[0] | (bits[1] << 1) | (bits[2] << 2) | (bits[3] << 3)
                row.append(m)
        col_masks.append(row)

    # Also build sparse non-zero lists for G_E8, G_BW16, G_L24 (column-wise: for each output coord i,
    # list of (row j, coeff)) so AVX-512 & CUDA v0 = r @ G is minimal unrolled add/shifts!
    def emit_v0_macro(fn_name: str, G: list[list[int]]) -> str:
        d = len(G)
        lines = [f"// Sparse exact integer v0 = r @ G ({d}D, zero multiplies!)"]
        # Emit portable scalar inline function + AVX-512 inline function
        lines.append(f"static inline void {fn_name}_scalar(const uint8_t* r, int16_t* v0) {{")
        for col in range(d):
            terms = []
            for row in range(d):
                val = G[row][col]
                if val == 0:
                    continue
                if val == 1:
                    terms.append(f"int16_t(r[{row}])")
                elif val == 2:
                    terms.append(f"(int16_t(r[{row}]) << 1)")
                elif val == 4:
                    terms.append(f"(int16_t(r[{row}]) << 2)")
                elif val == 8:
                    terms.append(f"(int16_t(r[{row}]) << 3)")
                else:
                    terms.append(f"(int16_t(r[{row}]) * {val})")
            lines.append(f"    v0[{col}] = static_cast<int16_t>({' + '.join(terms)});")
        lines.append("}\n")
        return "\n".join(lines)

    hdr = [
        "#pragma once",
        "#include <cstdint>",
        "",
        "namespace lattice_tables {",
        "",
        fmt_mat_i8("G_E8", e8["G"]),
        fmt_mat_i8("G_E8_INV4", e8["G_inv_scaled"]),
        fmt_mat_i8("H_E8_S", e8["H_S"]),
        fmt_mat_i8("G_BW16", bw["G"]),
        fmt_mat_i8("G_BW16_INV4", bw["G_inv_scaled"]),
        fmt_mat_i8("H_BW16_S", bw["H_S"]),
        fmt_mat_i8("G_L24", l24["G"]),
        fmt_mat_i8("G_L24_INV8", l24["G_inv_scaled"]),
        fmt_mat_i8("H_L24_S", l24["H_S"]),
        fmt_mat_u8("H6_WORDS", h6_grouped),
        fmt_mat_u8("H6_PAIRS", h6_pairs),
        fmt_mat_u8("MOG_COL_MASKS", col_masks),
        emit_v0_macro("mul_G_E8", e8["G"]),
        emit_v0_macro("mul_G_BW16", bw["G"]),
        emit_v0_macro("mul_G_L24", l24["G"]),
        "} // namespace lattice_tables",
        "",
    ]
    out_path = Path(__file__).resolve().parents[1] / "cpu" / "lattice_tables.hpp"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(hdr), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
