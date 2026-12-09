"""Generate cpu/lattice_avx512_v2.hpp with 100% statically unrolled AVX-512 sparse mul_G
and bit-width unpack helpers for E8, BW16, and Leech Lambda_24.
"""
from __future__ import annotations

import json
from pathlib import Path


def emit_unrolled_mul_G_avx512(fn_name: str, G: list[list[int]]) -> str:
    d = len(G)
    lines = [f"static inline void {fn_name}(const __m512i r[{d}], __m512i v0[{d}]) {{"]
    for col in range(d):
        terms = []
        for row in range(d):
            g = G[row][col]
            if g == 0:
                continue
            if g == 1:
                terms.append(f"r[{row}]")
            elif g == 2:
                terms.append(f"_mm512_slli_epi16(r[{row}], 1)")
            elif g == 3:
                terms.append(f"_mm512_add_epi16(r[{row}], _mm512_slli_epi16(r[{row}], 1))")
            elif g == 4:
                terms.append(f"_mm512_slli_epi16(r[{row}], 2)")
            elif g == 5:
                terms.append(f"_mm512_add_epi16(r[{row}], _mm512_slli_epi16(r[{row}], 2))")
            elif g == 6:
                terms.append(f"_mm512_add_epi16(_mm512_slli_epi16(r[{row}], 1), _mm512_slli_epi16(r[{row}], 2))")
            elif g == 7:
                terms.append(f"_mm512_sub_epi16(_mm512_slli_epi16(r[{row}], 3), r[{row}])")
            elif g == 8:
                terms.append(f"_mm512_slli_epi16(r[{row}], 3)")
            else:
                terms.append(f"_mm512_mullo_epi16(r[{row}], _mm512_set1_epi16({g}))")
        # Balanced reduction tree for maximum Zen 5 ILP!
        while len(terms) > 1:
            nxt = []
            for i in range(0, len(terms), 2):
                if i + 1 < len(terms):
                    nxt.append(f"_mm512_add_epi16({terms[i]}, {terms[i + 1]})")
                else:
                    nxt.append(terms[i])
            terms = nxt
        lines.append(f"    v0[{col}] = {terms[0]};")
    lines.append("}\n")
    return "\n".join(lines)


def main() -> None:
    data = json.loads(
        (Path(__file__).resolve().parents[2] / "benchmarks" / "nested_voronoi" / "lattice_constants.json").read_text(encoding="utf-8")
    )
    out = [
        "#pragma once",
        "#include <immintrin.h>",
        "",
        "namespace lattice_avx512_unrolled {",
        emit_unrolled_mul_G_avx512("mul_G_E8_avx512", data["E8"]["G"]),
        emit_unrolled_mul_G_avx512("mul_G_BW16_avx512", data["BW16"]["G"]),
        emit_unrolled_mul_G_avx512("mul_G_L24_avx512", data["Leech24"]["G"]),
        "} // namespace lattice_avx512_unrolled",
        "",
    ]
    p = Path(__file__).resolve().parents[1] / "cpu" / "lattice_avx512_unrolled.hpp"
    p.write_text("\n".join(out), encoding="utf-8")
    print(f"Wrote {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
