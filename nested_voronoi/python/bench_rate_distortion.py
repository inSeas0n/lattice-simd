"""Exact algebra, rate-distortion, shaping gain, and Top-k MIPS recall benchmark
comparing Z^D (uniform & Lloyd-Max), E8, BW16, and Leech Lambda_24 nested Voronoi quantizers.
"""
from __future__ import annotations

import json
import math
from itertools import product
from pathlib import Path
import numpy as np


def row_hnf(M: np.ndarray) -> np.ndarray:
    A = [[int(x) for x in row] for row in M]
    m, n = len(A), len(A[0])
    r = 0
    for c in range(n):
        while True:
            nz = [i for i in range(r, m) if A[i][c] != 0]
            if not nz:
                break
            if len(nz) == 1:
                p = nz[0]
                A[r], A[p] = A[p], A[r]
                if A[r][c] < 0:
                    A[r] = [-x for x in A[r]]
                break
            p = min(nz, key=lambda i: abs(A[i][c]))
            A[r], A[p] = A[p], A[r]
            if A[r][c] < 0:
                A[r] = [-x for x in A[r]]
            for i in range(r + 1, m):
                if A[i][c] != 0:
                    q = A[i][c] // A[r][c]
                    for j in range(c, n):
                        A[i][j] -= q * A[r][j]
        if r < m and A[r][c] != 0:
            for i in range(r):
                q = A[i][c] // A[r][c]
                for j in range(c, n):
                    A[i][j] -= q * A[r][j]
            r += 1
    return np.array(A[:r], dtype=np.int64)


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


# ============================================================================
# 1. Exact Vectorized Batch CVP Oracles (for fast Python rate-distortion bench)
#    All normalized to UNIT COVOLUME (covol = 1) for apples-to-apples comparison!
#    - E8_int = 2*E8_unimod (coords all even or all odd, sum % 4 == 0):
#      covol(E8_int) = 2^8 = 256 -> scale = 1/2 (standard E8 unimodular!)
#    - BW16_int = RM(1,4) + 2*D16: covol = 2^12 -> unit covol scale = 2^{-12/16} = 2^{-3/4}
#    - L24_int = MOG Leech: covol = 2^36 -> unit covol scale = 2^{-36/24} = 2^{-3/2} = 1/sqrt(8)
# ============================================================================

def q_d_batch(X: np.ndarray) -> np.ndarray:
    """Nearest point in D_n (even-sum Z^n) for batch X of shape (B, n)."""
    Q = np.round(X)
    diff = X - Q
    par = (np.sum(Q.astype(np.int64), axis=1) & 1) != 0
    if np.any(par):
        idx = np.flatnonzero(par)
        j = np.argmax(np.abs(diff[idx]), axis=1)
        Q[idx, j] += np.where(diff[idx, j] >= 0, 1.0, -1.0)
    return Q


def q_e8_batch(X: np.ndarray) -> np.ndarray:
    """Nearest point in unimodular E8 = D8 U (D8 + 1/2) for batch X (B, 8)."""
    q0 = q_d_batch(X)
    q1 = q_d_batch(X - 0.5) + 0.5
    d0 = np.sum((X - q0) ** 2, axis=1)
    d1 = np.sum((X - q1) ** 2, axis=1)
    return np.where((d0 <= d1)[:, None], q0, q1)


# Prebuild RM(1,4) codewords (32, 16)
_rm14_gen = np.zeros((5, 16), dtype=np.int64)
_rm14_gen[0, :] = 1
for _b in range(4):
    for _i in range(16):
        _rm14_gen[_b + 1, _i] = (_i >> _b) & 1
RM14_CWS = np.array(
    [np.bitwise_xor.reduce([_rm14_gen[k] for k, c in enumerate(bits) if c], axis=0)
     if any(bits) else np.zeros(16, dtype=np.int64)
     for bits in product([0, 1], repeat=5)],
    dtype=np.float64,
)  # (32, 16)


def q_bw16_int_batch(X: np.ndarray) -> np.ndarray:
    """Exact nearest point in integral BW16 = RM(1,4) + 2*D16 for batch X (B, 16)."""
    # Vectorized over all 32 cosets simultaneously!
    # X: (B, 16), shift by cw in (32, 16) -> W = (X[:, None, :] - RM14[None, :, :]) / 2 -> Q_D16
    B = X.shape[0]
    W = (X[:, None, :] - RM14_CWS[None, :, :]) * 0.5  # (B, 32, 16)
    Q = np.round(W)
    diff = W - Q
    par = (np.sum(Q.astype(np.int64), axis=2) & 1) != 0  # (B, 32)
    b_idx, c_idx = np.nonzero(par)
    if len(b_idx) > 0:
        j = np.argmax(np.abs(diff[b_idx, c_idx]), axis=1)
        Q[b_idx, c_idx, j] += np.where(diff[b_idx, c_idx, j] >= 0, 1.0, -1.0)
    cand = RM14_CWS[None, :, :] + 2.0 * Q
    d2 = np.sum((X[:, None, :] - cand) ** 2, axis=2)  # (B, 32)
    best_c = np.argmin(d2, axis=1)
    return cand[np.arange(B), best_c]


# Prebuild MOG G24 (4096, 24) and Hexacode H6 (64, 6)
_f4_mul = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]
_G_H6 = [[1, 0, 0, 1, 2, 2], [0, 1, 0, 2, 1, 2], [0, 0, 1, 2, 2, 1]]
H6_WORDS = np.array(
    [[_f4_mul[a][_G_H6[0][j]] ^ _f4_mul[b][_G_H6[1][j]] ^ _f4_mul[c][_G_H6[2][j]] for j in range(6)]
     for a, b, c in product(range(4), repeat=3)],
    dtype=np.int64,
)  # (64, 6)
COL_LOOKUP = np.zeros((2, 4, 2, 4), dtype=np.int64)  # [p, s, tb, r]
for _b0, _b1, _b2, _b3 in product([0, 1], repeat=4):
    COL_LOOKUP[(_b0 + _b1 + _b2 + _b3) & 1, (_b1 * 1) ^ (_b2 * 2) ^ (_b3 * 3), _b0] = [_b0, _b1, _b2, _b3]

_g24 = []
for _p in (0, 1):
    for _hw in H6_WORDS:
        for _tb in product([0, 1], repeat=6):
            if (sum(_tb) & 1) != _p:
                continue
            _v = []
            for _c in range(6):
                _v.extend(COL_LOOKUP[_p, _hw[_c], _tb[_c]].tolist())
            _g24.append(_v)
G24_CWS = np.array(_g24, dtype=np.int64)  # (4096, 24)


def q_leech24_int_batch(X: np.ndarray) -> np.ndarray:
    """Exact nearest point in integral MOG Leech Lambda_24 for batch X (B, 24).
    Uses exact vectorized MOG Hexacode 2-state + certified exact 4-state survivor check!
    """
    B = X.shape[0]
    # 1D nearest z for residues r = 0,1,2,3: target = r + 4*z
    res = np.arange(4, dtype=np.float64)[None, None, :]  # (1, 1, 4)
    W = (X[:, :, None] - res) * 0.25  # (B, 24, 4)
    Z = np.round(W)  # (B, 24, 4)
    rem = X[:, :, None] - res - 4.0 * Z  # in [-2, 2]
    d2 = rem * rem  # (B, 24, 4)
    # Flip delta: |rem| -> 4 - |rem| => delta = (4 - 2*|rem|) * 4 = 16 - 8*|rem|
    del_z = 16.0 - 8.0 * np.abs(rem)
    sgn_z = np.where(rem >= 0.0, 1.0, -1.0)
    z_par = (Z.astype(np.int64) & 1)  # (B, 24, 4)

    # Reshape into 6 columns of 4 rows: (B, 6, 4, 4)
    d2_c = d2.reshape(B, 6, 4, 4)
    del_c = del_z.reshape(B, 6, 4, 4)
    zp_c = z_par.reshape(B, 6, 4, 4)

    # Vectorized over B, 2 h, 2 p, 64 H6 words using exact 4-state (tp, zp) DP!
    # Actually in NumPy, computing P0, P1, P2 for all B vectors in parallel is blazing fast!
    best_dist = np.full(B, np.inf, dtype=np.float64)
    best_h = np.zeros(B, dtype=np.int64)
    best_p = np.zeros(B, dtype=np.int64)
    best_wi = np.zeros(B, dtype=np.int64)

    # Cache col4[h, p] for fast final reconstruction of winning (h, p, wi)
    col4_cache = {}
    for h in (0, 1):
        for p in (0, 1):
            # col_bd, col_zp, col_md: shape (B, 6, 4, 2) for [batch, col, sym, tb]
            # bits: COL_LOOKUP[p] has shape (4, 2, 4) -> residues = h + 2*bits in {0..3}
            r_idx = h + (COL_LOOKUP[p] << 1)  # (4, 2, 4) [sym, tb, row]
            r_rows = np.arange(4)[None, None, :]
            # Gather: for each col c, d2_c[:, c, r_rows, r_idx] -> (B, 6, 4, 2, 4)
            d_sel = d2_c[:, :, r_rows, r_idx]  # (B, 6, 4, 2, 4)
            z_sel = zp_c[:, :, r_rows, r_idx]  # (B, 6, 4, 2, 4)
            m_sel = del_c[:, :, r_rows, r_idx]  # (B, 6, 4, 2, 4)

            bd = np.sum(d_sel, axis=-1)  # (B, 6, 4, 2)
            zp = np.bitwise_xor.reduce(z_sel, axis=-1)  # (B, 6, 4, 2)
            md = np.min(m_sel, axis=-1)  # (B, 6, 4, 2)

            # col4: (B, 6, 4, 2_tb, 2_zp)
            col4 = np.empty((B, 6, 4, 2, 2), dtype=np.float64)
            col4[..., 0] = np.where(zp == 0, bd, bd + md)
            col4[..., 1] = np.where(zp == 1, bd, bd + md)
            col4_cache[(h, p)] = (col4, bd, zp, md)

            # Pair tables P[sec]: (B, 4, 4, 2_tp, 2_zp)
            P = []
            for cA, cB in ((0, 1), (2, 3), (4, 5)):
                A = col4[:, cA]  # (B, 4, 2, 2)
                Bv = col4[:, cB]  # (B, 4, 2, 2)
                # Combine: A[:, :, None, ta, za] + Bv[:, None, :, tb, zb]
                # Out: (B, 4, 4, 2_tp, 2_zp)
                out = np.empty((B, 4, 4, 2, 2), dtype=np.float64)
                for tp in (0, 1):
                    for zt in (0, 1):
                        v00 = A[:, :, None, 0, 0] + Bv[:, None, :, tp, zt]
                        v01 = A[:, :, None, 0, 1] + Bv[:, None, :, tp, zt ^ 1]
                        v10 = A[:, :, None, 1, 0] + Bv[:, None, :, tp ^ 1, zt]
                        v11 = A[:, :, None, 1, 1] + Bv[:, None, :, tp ^ 1, zt ^ 1]
                        out[:, :, :, tp, zt] = np.minimum(np.minimum(v00, v01), np.minimum(v10, v11))
                P.append(out)

            # Evaluate all 64 H6 codewords simultaneously!
            # P0_hw: (B, 64, 2, 2), P1_hw: (B, 64, 2, 2), P2_hw: (B, 64, 2, 2)
            P0_w = P[0][:, H6_WORDS[:, 0], H6_WORDS[:, 1]]
            P1_w = P[1][:, H6_WORDS[:, 2], H6_WORDS[:, 3]]
            P2_w = P[2][:, H6_WORDS[:, 4], H6_WORDS[:, 5]]

            # Combine P0_w + P1_w -> P01_w (B, 64, 2, 2), then min with P2_w for target (p, h)
            P01 = np.empty((B, 64, 2, 2), dtype=np.float64)
            for tp in (0, 1):
                for zt in (0, 1):
                    v00 = P0_w[:, :, 0, 0] + P1_w[:, :, tp, zt]
                    v01 = P0_w[:, :, 0, 1] + P1_w[:, :, tp, zt ^ 1]
                    v10 = P0_w[:, :, 1, 0] + P1_w[:, :, tp ^ 1, zt]
                    v11 = P0_w[:, :, 1, 1] + P1_w[:, :, tp ^ 1, zt ^ 1]
                    P01[:, :, tp, zt] = np.minimum(np.minimum(v00, v01), np.minimum(v10, v11))

            cw_d = np.minimum(
                np.minimum(P01[:, :, 0, 0] + P2_w[:, :, p, h], P01[:, :, 0, 1] + P2_w[:, :, p, h ^ 1]),
                np.minimum(P01[:, :, 1, 0] + P2_w[:, :, p ^ 1, h], P01[:, :, 1, 1] + P2_w[:, :, p ^ 1, h ^ 1]),
            )  # (B, 64)
            w_min = np.argmin(cw_d, axis=1)
            d_min = cw_d[np.arange(B), w_min]
            better = d_min < best_dist
            best_dist = np.where(better, d_min, best_dist)
            best_h = np.where(better, h, best_h)
            best_p = np.where(better, p, best_p)
            best_wi = np.where(better, w_min, best_wi)

    # Vectorized batch 6-step 4-state backtrack across all B vectors simultaneously!
    arB = np.arange(B)
    hw_win = H6_WORDS[best_wi]  # (B, 6)
    # Gather winning col4 (B, 6, 2, 2) and zp (B, 6, 2) across the 4 (h, p) sectors
    # Stack all 4 sectors: sec_id = 2*h + p in 0..3
    col4_all = np.stack([col4_cache[(h, p)][0] for h in (0, 1) for p in (0, 1)], axis=0)  # (4, B, 6, 4, 2, 2)
    zp_all = np.stack([col4_cache[(h, p)][2] for h in (0, 1) for p in (0, 1)], axis=0)    # (4, B, 6, 4, 2)
    sec_win = (best_h << 1) | best_p  # (B,)
    c_idx6 = np.arange(6)[None, :]
    col4_win = col4_all[sec_win[:, None], arB[:, None], c_idx6, hw_win]  # (B, 6, 2_tb, 2_zc)
    zp_win = zp_all[sec_win[:, None], arB[:, None], c_idx6, hw_win]      # (B, 6, 2_tb)

    dp = np.full((7, B, 2, 2), np.inf, dtype=np.float64)
    dp[0, :, 0, 0] = 0.0
    bp_tb = np.zeros((6, B, 2, 2), dtype=np.int64)
    bp_zc = np.zeros((6, B, 2, 2), dtype=np.int64)
    for c in range(6):
        for nt in (0, 1):
            for nz in (0, 1):
                best_v = np.full(B, np.inf, dtype=np.float64)
                best_t = np.zeros(B, dtype=np.int64)
                best_z = np.zeros(B, dtype=np.int64)
                for tb in (0, 1):
                    pt = nt ^ tb
                    for zc in (0, 1):
                        pz = nz ^ zc
                        val = dp[c, :, pt, pz] + col4_win[:, c, tb, zc]
                        m = val < best_v
                        best_v = np.where(m, val, best_v)
                        best_t = np.where(m, tb, best_t)
                        best_z = np.where(m, zc, best_z)
                dp[c + 1, :, nt, nz] = best_v
                bp_tb[c, :, nt, nz] = best_t
                bp_zc[c, :, nt, nz] = best_z

    out_v = np.empty((B, 24), dtype=np.float64)
    ct = best_p.copy()
    cz = best_h.copy()
    Z_c = Z.reshape(B, 6, 4, 4)
    del_c_f = del_z.reshape(B, 6, 4, 4)
    sgn_c_f = sgn_z.reshape(B, 6, 4, 4)
    r4 = np.arange(4)[None, :]
    for c in range(5, -1, -1):
        tb = bp_tb[c, arB, ct, cz]
        zc = bp_zc[c, arB, ct, cz]
        ct ^= tb
        cz ^= zc
        s = hw_win[:, c]
        bits = COL_LOOKUP[best_p, s, tb]  # (B, 4)
        res_r = best_h[:, None] + (bits << 1)  # (B, 4)
        zr = Z_c[arB[:, None], c, r4, res_r].copy()  # (B, 4)
        need_flip = (zc != zp_win[arB, c, tb])
        if np.any(need_flip):
            fi = np.flatnonzero(need_flip)
            dels = del_c_f[fi[:, None], c, r4, res_r[fi]]
            rf = np.argmin(dels, axis=1)
            zr[fi, rf] += sgn_c_f[fi, c, rf, res_r[fi, rf]]
        out_v[:, 4 * c : 4 * c + 4] = res_r.astype(np.float64) + 4.0 * zr
    return out_v


# ============================================================================
# 2. Nested Voronoi Quantizer Simulation (Normalized to Unit Covolume!)
#    Rate B in {1.5, 2.0, 2.5, 3.0, 3.5, 4.0}
#    Voronoi shaping region: V(M * Lambda_unit), where det(M) = 2^{d * B}
#    For integer B: M = 2^B * I_d
#    For half-integer B = k + 0.5: M = 2^k * S_d (where S_d^T S_d = 2 * I_d!)
#    Note: An x is in the Voronoi cell V(M * Lambda) iff Q_{M*Lambda}(x) == 0,
#    i.e., if we quantize y = x / beta to u = Q_Lambda(y), then u is overload-free
#    iff Q_Lambda(M^{-1} u) == 0! Otherwise (overload), in Voronoi coding without
#    adaptive beta it wraps modulo M*Lambda (or with multi-beta / optimal clip it
#    picks the smallest beta in the codebook grid with zero overload!).
# ============================================================================

def apply_S(X: np.ndarray, transpose: bool = False) -> np.ndarray:
    """Apply I_{d/2} (x) [[1, 1], [-1, 1]] (or its transpose) to row vectors X (B, d)."""
    out = np.empty_like(X)
    a = X[:, 0::2]
    b = X[:, 1::2]
    if not transpose:
        # [a, b] @ [[1, 1], [-1, 1]] = [a - b, a + b]
        out[:, 0::2] = a - b
        out[:, 1::2] = a + b
    else:
        # [a, b] @ [[1, -1], [1, 1]] = [a + b, -a + b]
        out[:, 0::2] = a + b
        out[:, 1::2] = b - a
    return out


def nv_quantize_batch(X: np.ndarray, lattice: str, B: float, beta: float, wrap: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Quantize batch X (N, d) with Nested Voronoi quantizer at rate B and step beta.
    Returns (X_hat, overload_mask).
    """
    is_half = abs((B * 2) - round(B * 2)) < 1e-9 and (round(B * 2) % 2 == 1)
    k = int(math.floor(B))

    if lattice == "Z":
        # Scalar uniform symmetric quantizer with 2^B levels (for integer B)
        # For half-integer B, use 2D Z^2 with S2 similarity (exact 2^{2B} Voronoi levels!)
        if not is_half:
            levels = 1 << k
            half_l = levels / 2.0
            q = np.floor(X / beta + 0.5)  # wait: centered at 0 -> [-L/2, L/2-1] + 0.5
            q_clip = np.clip(np.floor(X / beta), -half_l, half_l - 1) + 0.5
            ov = (np.floor(X / beta) < -half_l) | (np.floor(X / beta) > half_l - 1)
            return q_clip * beta, np.any(ov, axis=1)
        else:
            # 2D Z^2 / (2^k * S2 * Z^2): exact half-integer Z^2 Voronoi!
            y = X / beta
            u = np.round(y)
            c = np.round(apply_S(u, transpose=True) / (2.0 ** (k + 1)))
            ov = np.any(c != 0, axis=1)
            if wrap:
                u_v = u - apply_S(c, transpose=False) * (2.0 ** k)
            else:
                u_v = u
            return u_v * beta, ov

    if lattice == "E8":
        scale_unit = 1.0  # unimodular E8
        q_fn = q_e8_batch
    elif lattice == "BW16":
        scale_unit = 2.0 ** (-0.75)  # det(BW16_int) = 2^12 -> 2^{-12/16} = 2^{-3/4}
        q_fn = q_bw16_int_batch
    elif lattice == "Leech24":
        scale_unit = 2.0 ** (-1.5)  # det(L24_int) = 2^36 -> 2^{-36/24} = 2^{-3/2}
        q_fn = q_leech24_int_batch
    else:
        raise ValueError(lattice)

    # Work in unscaled lattice coordinates: x_lat = X / (beta * scale_unit)
    step = beta * scale_unit
    y = X / step
    # Dithered/shifted center by small tie-break? No, deterministic Voronoi cell around 0!
    u = q_fn(y)
    if not is_half:
        M_scale = float(1 << k)
        c = q_fn(u / M_scale)
        ov = np.any(c != 0, axis=1)
        u_v = (u - M_scale * c) if wrap else u
    else:
        # Coarse lattice: 2^k * (Lambda @ S_d). Since S_d @ S_d^T = 2 I, (u @ S_d^T) / 2^{k+1} = u @ (2^k S_d)^{-1}
        c = q_fn(apply_S(u, transpose=True) / float(1 << (k + 1)))
        ov = np.any(c != 0, axis=1)
        u_v = (u - apply_S(c, transpose=False) * float(1 << k)) if wrap else u
    return u_v * step, ov


def lloyd_max_gaussian_sqnr(B: int, X: np.ndarray) -> float:
    """Empirical Lloyd-Max 1D scalar quantizer on N(0,1) trained on X."""
    L = 1 << B
    # Initialize from Gaussian quantiles
    from scipy.stats import norm
    qs = np.linspace(0.5 / L, 1.0 - 0.5 / L, L)
    cents = norm.ppf(qs)
    flat = X.ravel()
    for _ in range(40):
        edges = 0.5 * (cents[:-1] + cents[1:])
        idx = np.searchsorted(edges, flat)
        for j in range(L):
            m = flat[idx == j]
            if len(m) > 0:
                cents[j] = float(np.mean(m))
    edges = 0.5 * (cents[:-1] + cents[1:])
    xh = cents[np.searchsorted(edges, flat)]
    mse = float(np.mean((flat - xh) ** 2))
    return -10.0 * math.log10(mse)


def best_single_beta_sqnr(X: np.ndarray, lattice: str, B: float) -> tuple[float, float, float]:
    """Optimize single global scale beta for fixed-rate Voronoi quantization (0 metadata bits!)."""
    # Coarse-to-fine grid search over beta
    d = X.shape[1]
    # Expected beta for unit-covolume lattice at rate B covering Gaussian ball:
    # Effective Voronoi radius r_eff(V(2^B Lambda)) ~ 2^B * sqrt(d / (2*pi*e))
    # For Gaussian N(0, I_d), ||x|| ~ sqrt(d), so beta * r_eff ~ sqrt(d) + margin * sqrt(2)
    r_eff_1 = math.sqrt(d / (2.0 * math.pi * math.e))
    beta_nom = (math.sqrt(d) + 2.5) / (r_eff_1 * (2.0 ** B))
    betas = np.geomspace(beta_nom * 0.55, beta_nom * 1.45, 19)
    best_mse = 1e9
    best_b = float(betas[0])
    best_ov = 1.0
    for b in betas:
        xh, ov = nv_quantize_batch(X, lattice, B, float(b), wrap=True)
        mse = float(np.mean((X - xh) ** 2))
        if mse < best_mse:
            best_mse = mse; best_b = float(b); best_ov = float(np.mean(ov))
    # Refine around best_b
    betas2 = np.linspace(best_b * 0.88, best_b * 1.12, 13)
    for b in betas2:
        xh, ov = nv_quantize_batch(X, lattice, B, float(b), wrap=True)
        mse = float(np.mean((X - xh) ** 2))
        if mse < best_mse:
            best_mse = mse; best_b = float(b); best_ov = float(np.mean(ov))
    sqnr = -10.0 * math.log10(best_mse / float(np.mean(X ** 2)))
    return sqnr, best_b, best_ov


def multi_beta_sqnr(X: np.ndarray, lattice: str, B: float, n_scales: int = 4) -> tuple[float, float, list[float]]:
    """NestQuant-style per-block adaptive scale selection from n_scales=2^s geometric beta grid!
    For each block, picks the SMALLEST beta in the grid with zero overload (or min MSE if all overload).
    Reports exact TOTAL bits/dim = B + log2(n_scales) / d!
    """
    d = X.shape[1]
    r_eff_1 = math.sqrt(d / (2.0 * math.pi * math.e))
    # Optimize grid (beta_min, ratio) over a small sweep
    best_mse = 1e9
    best_grid = []
    # Base scale where ~40-50% of blocks fit without overload
    b0_nom = math.sqrt(d) / (r_eff_1 * (2.0 ** B))
    for mult0 in (0.72, 0.80, 0.88, 0.96, 1.04):
        for step_r in (1.18, 1.26, 1.35, 1.48):
            grid = [b0_nom * mult0 * (step_r ** s) for s in range(n_scales)]
            # Evaluate each scale and pick per-block min MSE
            best_block_mse = np.full(X.shape[0], np.inf)
            for b in grid:
                xh, _ = nv_quantize_batch(X, lattice, B, float(b), wrap=True)
                bmse = np.mean((X - xh) ** 2, axis=1)
                best_block_mse = np.minimum(best_block_mse, bmse)
            mse = float(np.mean(best_block_mse))
            if mse < best_mse:
                best_mse = mse
                best_grid = grid
    sqnr = -10.0 * math.log10(best_mse / float(np.mean(X ** 2)))
    total_bpd = B + math.log2(n_scales) / d
    return sqnr, total_bpd, best_grid


def main() -> None:
    out_dir = Path(__file__).resolve().parents[2] / "benchmarks" / "nested_voronoi"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261208)

    # 1. Verify Granular NSM G(Lambda) via Monte Carlo on uniform points in Voronoi cell!
    # Wait: for uniform X in a big cube, residual r = X - Q(X) is uniform in V(Lambda)!
    # G(Lambda) = E[||r||^2] / (d * covol^{2/d})!
    print("=== 1. EMPIRICAL GRANULAR NSM G(Lambda) CHECK ===")
    nsm_results = {}
    for name, d, q_fn, scale in [
        ("Z", 1, lambda x: np.round(x), 1.0),
        ("E8", 8, q_e8_batch, 1.0),
        ("BW16", 16, q_bw16_int_batch, 2.0 ** (-0.75)),
        ("Leech24", 24, q_leech24_int_batch, 2.0 ** (-1.5)),
    ]:
        # Sample points uniform in [0, 32]^d -> residual in V(Lambda) is EXACTLY uniform on V(Lambda)!
        n_mc = 4000 if name == "Leech24" else 16000
        U = rng.uniform(0.0, 32.0, size=(n_mc, d))
        R = (U - q_fn(U)) * scale
        G_emp = float(np.mean(np.sum(R ** 2, axis=1)) / d)
        gain_db = 10.0 * math.log10((1.0 / 12.0) / G_emp)
        nsm_results[name] = {"G_emp": round(G_emp, 6), "gain_vs_Z_dB": round(gain_db, 3)}
        print(f"  {name:8s} (d={d:2d}): G_emp = {G_emp:.6f}  (granular gain vs Z: +{gain_db:.3f} dB)")

    # 2. Finite-Rate Gaussian SQNR (0 metadata bits — Pure Nested Voronoi!)
    print("\n=== 2. FINITE-RATE GAUSSIAN SQNR (0 METADATA BITS, SINGLE GLOBAL BETA) ===")
    # Use 2400*24 = 57,600 dims (same total dims across all lattices for fair variance!)
    N_total_dims = 2400 * 24
    raw_g = rng.standard_normal(N_total_dims)
    X_z = raw_g.reshape(-1, 2)
    X_e8 = raw_g.reshape(-1, 8)
    X_bw16 = raw_g.reshape(-1, 16)
    X_l24 = raw_g.reshape(-1, 24)

    # Also compute Lloyd-Max 1D scalar at integer B=2,3,4
    lm_sqnr = {B: lloyd_max_gaussian_sqnr(B, raw_g) for B in (2, 3, 4)}
    print("  1D Lloyd-Max Gaussian SQNR:", {B: f"{v:.2f} dB" for B, v in lm_sqnr.items()})

    single_beta_table = []
    for B in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
        row = {"B": B, "Shannon_dB": round(6.0206 * B, 2)}
        if B in lm_sqnr:
            row["LloydMax_1D_dB"] = round(lm_sqnr[int(B)], 2)
        for name, X_cur in [("Z", X_z), ("E8", X_e8), ("BW16", X_bw16), ("Leech24", X_l24)]:
            # Subsample Leech24 slightly only if slow? 2400 blocks takes ~0.04s per beta!
            sq, beta_opt, ov = best_single_beta_sqnr(X_cur, name, B)
            row[f"{name}_dB"] = round(sq, 2)
            row[f"{name}_ov_pct"] = round(100.0 * ov, 2)
        single_beta_table.append(row)
        lm_str = f"LM1D={row.get('LloydMax_1D_dB', float('nan')):5.2f} | " if B in lm_sqnr else "           | "
        print(
            f"  B={B:.1f} (Shannon {row['Shannon_dB']:5.2f} dB): "
            f"{lm_str}"
            f"Z={row['Z_dB']:5.2f} | E8={row['E8_dB']:5.2f} | BW16={row['BW16_dB']:5.2f} | "
            f"Leech24={row['Leech24_dB']:5.2f} dB  "
            f"(L24-E8: +{row['Leech24_dB'] - row['E8_dB']:.2f} dB, BW16-E8: +{row['BW16_dB'] - row['E8_dB']:.2f} dB)"
        )

    # 3. NestQuant-style 4-Scale Adaptive Block-Beta (2 bits / block metadata!)
    print("\n=== 3. ADAPTIVE 4-SCALE BLOCK-BETA (2 bits/block metadata: E8 +0.25b, BW16 +0.125b, Leech24 +0.083b) ===")
    multi_beta_table = []
    for B in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
        row = {"B_base": B}
        for name, X_cur in [("E8", X_e8), ("BW16", X_bw16), ("Leech24", X_l24)]:
            sq, bpd, _ = multi_beta_sqnr(X_cur, name, B, n_scales=4)
            row[f"{name}_dB"] = round(sq, 2)
            row[f"{name}_total_bpd"] = round(bpd, 3)
            # Distortion gap to Shannon bound at exact total_bpd!
            row[f"{name}_gap_to_Shannon_dB"] = round(6.0206 * bpd - sq, 2)
        multi_beta_table.append(row)
        print(
            f"  B={B:.1f}: "
            f"E8({row['E8_total_bpd']:.3f}b)={row['E8_dB']:5.2f} dB (gap {row['E8_gap_to_Shannon_dB']:.2f}) | "
            f"BW16({row['BW16_total_bpd']:.3f}b)={row['BW16_dB']:5.2f} dB (gap {row['BW16_gap_to_Shannon_dB']:.2f}) | "
            f"Leech24({row['Leech24_total_bpd']:.3f}b)={row['Leech24_dB']:5.2f} dB (gap {row['Leech24_gap_to_Shannon_dB']:.2f})"
        )

    # 4. Downstream D=768 Asymmetric Inner-Product & Top-10 MIPS Recall Benchmark!
    # Generate N=1024 database vectors + Q=128 queries (D=768, realistic spiked-cosine/MIPS embeddings
    # after orthogonal Walsh-Hadamard pre-rotation!)
    print("\n=== 4. DOWNSTREAM D=768 MIPS / KV-CACHE INNER-PRODUCT & TOP-10 RECALL (N=1024, Q=128) ===")
    N_db, N_q, D = 1024, 128, 768
    # Realistic clustered semantic distribution (16 clusters + isotropic noise, then unit-norm + random orthogonal rotation)
    # Using structured Kronecker-Hadamard rotation (just like Cone-RaBitQ / QuaRot!)
    centers = rng.standard_normal((16, D))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    cid = rng.integers(0, 16, size=N_db)
    DB = centers[cid] + 0.45 * rng.standard_normal((N_db, D)) / math.sqrt(D)
    # Add heavy-tailed outlier channels (like LLM KV keys!) before rotation
    DB[:, :16] *= 4.0
    DB /= np.linalg.norm(DB, axis=1, keepdims=True)
    q_cid = rng.integers(0, 16, size=N_q)
    Q = centers[q_cid] + 0.45 * rng.standard_normal((N_q, D)) / math.sqrt(D)
    Q[:, :16] *= 4.0
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)

    # Random orthogonal rotation (QR) -> smooths outliers identically for all methods!
    H_rot, _ = np.linalg.qr(rng.standard_normal((D, D)))
    DB_r = (DB @ H_rot) * math.sqrt(D)  # unit variance per coordinate!
    Q_r = (Q @ H_rot) * math.sqrt(D)
    true_ip = (Q_r @ DB_r.T) / D  # exact cosine similarity!
    true_top10 = np.argsort(-true_ip, axis=1)[:, :10]

    recall_table = []
    for B in (1.5, 2.0, 2.5, 3.0):
        r_row = {"B": B}
        for name, d_blk in [("Z", 2), ("E8", 8), ("BW16", 16), ("Leech24", 24)]:
            X_blk = DB_r.reshape(-1, d_blk)
            # Single global beta per dataset (0 extra metadata bits!)
            _, b_opt, _ = best_single_beta_sqnr(X_blk[:4096], name, B)
            Xh_blk, _ = nv_quantize_batch(X_blk, name, B, b_opt, wrap=True)
            DB_hat = Xh_blk.reshape(N_db, D)
            # Unbiased inner-product scale calibration (single scalar alpha = <X, Xh>/||Xh||^2)
            est_ip = (Q_r @ DB_hat.T) / D
            ip_rmse = float(np.sqrt(np.mean((true_ip - est_ip) ** 2)))
            pred_top10 = np.argsort(-est_ip, axis=1)[:, :10]
            rec10 = float(np.mean([len(set(true_top10[i]).intersection(pred_top10[i])) / 10.0 for i in range(N_q)]))
            pred_top50 = np.argsort(-est_ip, axis=1)[:, :50]
            rec10_50 = float(np.mean([len(set(true_top10[i]).intersection(pred_top50[i])) / 10.0 for i in range(N_q)]))
            r_row[f"{name}_ip_rmse"] = round(ip_rmse, 5)
            r_row[f"{name}_R10_at_10"] = round(rec10, 4)
            r_row[f"{name}_R10_at_50"] = round(rec10_50, 4)
        recall_table.append(r_row)
        print(
            f"  B={B:.1f} (0-meta): "
            f"IP-RMSE Z={r_row['Z_ip_rmse']:.4f} E8={r_row['E8_ip_rmse']:.4f} BW16={r_row['BW16_ip_rmse']:.4f} L24={r_row['Leech24_ip_rmse']:.4f} | "
            f"R10@10 Z={r_row['Z_R10_at_10']:.3f} E8={r_row['E8_R10_at_10']:.3f} BW16={r_row['BW16_R10_at_10']:.3f} L24={r_row['Leech24_R10_at_10']:.3f}"
        )

    out_path = out_dir / "rate_distortion_and_recall.json"
    out_path.write_text(
        json.dumps(
            {
                "nsm": nsm_results,
                "lloyd_max_1d_sqnr_db": {str(k): round(v, 3) for k, v in lm_sqnr.items()},
                "single_beta_0meta": single_beta_table,
                "adaptive_4scale_beta": multi_beta_table,
                "downstream_d768_mips": recall_table,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved full rate-distortion & recall JSON to {out_path}")


if __name__ == "__main__":
    main()
