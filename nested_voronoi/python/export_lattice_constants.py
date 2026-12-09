"""Export exact canonical integer constants for E8, BW16, and Leech Lambda_24:
- Generator matrices G, scaled exact inverses G_inv, norm-2 similarities S,
- Similarity coordinate matrices M = G S G^{-1}, row-HNF H_S, exact unimodular
  factors U and U^{-1} (verifying U @ H_S == M and U @ U_inv == I),
- RM(1,4), MOG Hexacode H6, 4 disjoint 4x4 Latin-square blocks, and Golay G24.
"""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np


def row_hnf_with_transform(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute upper-triangular row-HNF H and unimodular integer T such that T @ M == H (det(T) = +-1)."""
    A = [[int(x) for x in row] for row in M]
    m, n = len(A), len(A[0])
    T = [[1 if i == j else 0 for j in range(m)] for i in range(m)]
    r = 0
    for c in range(n):
        while True:
            nz = [i for i in range(r, m) if A[i][c] != 0]
            if not nz:
                break
            if len(nz) == 1:
                p = nz[0]
                A[r], A[p] = A[p], A[r]
                T[r], T[p] = T[p], T[r]
                if A[r][c] < 0:
                    A[r] = [-x for x in A[r]]
                    T[r] = [-x for x in T[r]]
                break
            p = min(nz, key=lambda i: abs(A[i][c]))
            A[r], A[p] = A[p], A[r]
            T[r], T[p] = T[p], T[r]
            if A[r][c] < 0:
                A[r] = [-x for x in A[r]]
                T[r] = [-x for x in T[r]]
            for i in range(r + 1, m):
                if A[i][c] != 0:
                    q = A[i][c] // A[r][c]
                    for j in range(c, n):
                        A[i][j] -= q * A[r][j]
                    for j in range(m):
                        T[i][j] -= q * T[r][j]
        if r < m and A[r][c] != 0:
            for i in range(r):
                q = A[i][c] // A[r][c]
                for j in range(c, n):
                    A[i][j] -= q * A[r][j]
                for j in range(m):
                    T[i][j] -= q * T[r][j]
            r += 1
    return np.array(A[:r], dtype=np.int64), np.array(T, dtype=np.int64)


def upper_tri_inv_scaled(U: np.ndarray, scale: int) -> np.ndarray:
    n = U.shape[0]
    inv = np.zeros((n, n), dtype=np.int64)
    for i in range(n - 1, -1, -1):
        assert scale % int(U[i, i]) == 0
        inv[i, i] = scale // int(U[i, i])
        for j in range(i + 1, n):
            s = sum(int(U[i, k]) * int(inv[k, j]) for k in range(i + 1, j + 1))
            assert (-s) % int(U[i, i]) == 0
            inv[i, j] = (-s) // int(U[i, i])
    return inv


def invert_unimodular(T: np.ndarray) -> np.ndarray:
    """Exact integer inverse of a unimodular matrix T via Gauss-Jordan over Fraction."""
    from fractions import Fraction
    n = T.shape[0]
    aug = [[Fraction(int(T[i, j])) for j in range(n)] + [Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][j] - fac * aug[col][j] for j in range(2 * n)]
    out = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for j in range(n):
            val = aug[i][n + j]
            assert val.denominator == 1
            out[i, j] = int(val.numerator)
    assert np.array_equal(T @ out, np.eye(n, dtype=np.int64))
    return out


def main() -> None:
    S2 = np.array([[1, 1], [-1, 1]], dtype=np.int64)

    # --- 1. E8 (scaled 2*E8_unimod in Z^8: all even or all odd, sum % 4 == 0) ---
    # Row basis G_E8_2 = 2 * G_E8: det = 256
    G_D8 = np.zeros((8, 8), dtype=np.int64)
    G_D8[0, 0] = 2
    for i in range(1, 8):
        G_D8[i, i - 1] = -1
        G_D8[i, i] = 1
    G_E8_raw = np.vstack([np.ones((1, 8), dtype=np.int64), 2 * G_D8])
    G_E8, _ = row_hnf_with_transform(G_E8_raw)
    G_E8_inv4 = upper_tri_inv_scaled(G_E8, 4)
    assert np.array_equal(G_E8 @ G_E8_inv4, 4 * np.eye(8, dtype=np.int64))
    S8 = np.kron(np.eye(4, dtype=np.int64), S2)
    M8_4 = G_E8 @ S8 @ G_E8_inv4
    assert np.all(M8_4 % 4 == 0)
    M8 = M8_4 // 4
    H_E8_S, T8 = row_hnf_with_transform(M8)
    U8 = invert_unimodular(T8)
    assert np.array_equal(U8 @ H_E8_S, M8)

    # --- 2. BW16 = RM(1,4) + 2*D16 ---
    rm14_gen = np.zeros((5, 16), dtype=np.int64)
    rm14_gen[0, :] = 1
    for b in range(4):
        for i in range(16):
            rm14_gen[b + 1, i] = (i >> b) & 1
    G_D16 = np.zeros((16, 16), dtype=np.int64)
    G_D16[0, 0] = 2
    for i in range(1, 16):
        G_D16[i, i - 1] = -1
        G_D16[i, i] = 1
    G_BW16, _ = row_hnf_with_transform(np.vstack([rm14_gen, 2 * G_D16]))
    G_BW16_inv4 = upper_tri_inv_scaled(G_BW16, 4)
    assert np.array_equal(G_BW16 @ G_BW16_inv4, 4 * np.eye(16, dtype=np.int64))
    S16 = np.kron(np.eye(8, dtype=np.int64), S2)
    M16_4 = G_BW16 @ S16 @ G_BW16_inv4
    assert np.all(M16_4 % 4 == 0)
    M16 = M16_4 // 4
    H_BW16_S, T16 = row_hnf_with_transform(M16)
    U16 = invert_unimodular(T16)
    assert np.array_equal(U16 @ H_BW16_S, M16)

    # --- 3. Leech24 via MOG Hexacode H6 & Golay G24 ---
    f4_mul = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]
    G_H6 = [[1, 0, 0, 1, 2, 2], [0, 1, 0, 2, 1, 2], [0, 0, 1, 2, 2, 1]]
    h6_words = [
        [f4_mul[a][G_H6[0][j]] ^ f4_mul[b][G_H6[1][j]] ^ f4_mul[c][G_H6[2][j]] for j in range(6)]
        for a, b, c in product(range(4), repeat=3)
    ]
    col_lookup = [[[[0] * 4 for _ in range(2)] for _ in range(4)] for _ in range(2)]
    for b0, b1, b2, b3 in product([0, 1], repeat=4):
        p = (b0 + b1 + b2 + b3) & 1
        s = (b1 * 1) ^ (b2 * 2) ^ (b3 * 3)
        col_lookup[p][s][b0] = [b0, b1, b2, b3]

    g24_words = []
    for p in (0, 1):
        for hw in h6_words:
            for tb in product([0, 1], repeat=6):
                if (sum(tb) & 1) != p:
                    continue
                v = []
                for c in range(6):
                    v.extend(col_lookup[p][hw[c]][tb[c]])
                g24_words.append(v)
    g24_arr = np.array(g24_words, dtype=np.int64)
    basis, pivots = [], []
    for row in g24_arr:
        v = row.copy()
        for b, piv in zip(basis, pivots):
            if v[piv]:
                v ^= b
        nz = np.flatnonzero(v)
        if len(nz) > 0:
            basis.append(v)
            pivots.append(int(nz[0]))
            if len(basis) == 12:
                break
    G_golay = np.array(basis, dtype=np.int64)
    G_D24 = np.zeros((24, 24), dtype=np.int64)
    G_D24[0, 0] = 2
    for i in range(1, 24):
        G_D24[i, i - 1] = -1
        G_D24[i, i] = 1
    v_odd = np.ones((1, 24), dtype=np.int64)
    v_odd[0, 0] = -3
    G_L24, _ = row_hnf_with_transform(np.vstack([v_odd, 2 * G_golay, 4 * G_D24]))
    G_L24_inv8 = upper_tri_inv_scaled(G_L24, 8)
    assert np.array_equal(G_L24 @ G_L24_inv8, 8 * np.eye(24, dtype=np.int64))
    S24 = np.kron(np.eye(12, dtype=np.int64), S2)
    M24_8 = G_L24 @ S24 @ G_L24_inv8
    assert np.all(M24_8 % 8 == 0)
    M24 = M24_8 // 8
    H_L24_S, T24 = row_hnf_with_transform(M24)
    U24 = invert_unimodular(T24)
    assert np.array_equal(U24 @ H_L24_S, M24)

    out = {
        "E8": {
            "G": G_E8.tolist(),
            "G_inv_scale": 4,
            "G_inv_scaled": G_E8_inv4.tolist(),
            "M": M8.tolist(),
            "H_S": H_E8_S.tolist(),
            "T": T8.tolist(),
            "U": U8.tolist(),
        },
        "BW16": {
            "rm14_gen": rm14_gen.tolist(),
            "G": G_BW16.tolist(),
            "G_inv_scale": 4,
            "G_inv_scaled": G_BW16_inv4.tolist(),
            "M": M16.tolist(),
            "H_S": H_BW16_S.tolist(),
            "T": T16.tolist(),
            "U": U16.tolist(),
        },
        "Leech24": {
            "G_H6": G_H6,
            "H6_words": h6_words,
            "col_lookup": col_lookup,
            "G_golay": G_golay.tolist(),
            "G": G_L24.tolist(),
            "G_inv_scale": 8,
            "G_inv_scaled": G_L24_inv8.tolist(),
            "M": M24.tolist(),
            "H_S": H_L24_S.tolist(),
            "T": T24.tolist(),
            "U": U24.tolist(),
        },
    }
    p_out = Path(__file__).resolve().parents[2] / "benchmarks" / "nested_voronoi" / "lattice_constants.json"
    p_out.parent.mkdir(parents=True, exist_ok=True)
    p_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exported verified canonical constants to {p_out}")
    print("  E8:      H_S diag =", np.diag(H_E8_S).tolist(), "T max abs =", int(np.max(np.abs(T8))))
    print("  BW16:    H_S diag =", np.diag(H_BW16_S).tolist(), "T max abs =", int(np.max(np.abs(T16))))
    print("  Leech24: H_S diag =", np.diag(H_L24_S).tolist(), "T max abs =", int(np.max(np.abs(T24))))


if __name__ == "__main__":
    main()
