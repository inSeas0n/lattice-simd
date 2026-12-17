/-
  CudaV5CpuV4Proof.lean — Standalone Init-only Lean 4.36.0 Formal Certificate for
  CUDA sm_89 V5 Tensor-Core / Fused-Half Kernels & Zen 5 AVX-512 CPU V4 Kernels.

  Certifies ALL 14 core algebraic, bit-level, Tensor-Core, SMEM swizzle, mul-free metric,
  A* search, GFNI/vpternlogd, and MOG invariants across V5 CUDA and V4 CPU:
    1.  `fused_half_matrix_E8_exact`:
        Exact `((S * (G_E8 * r)) / 2) = H_E8 * r` + 11-op CSE `mul_E8_v5<1>` equivalence.
    2.  `fused_half_matrix_BW16_exact`:
        Exact `S * (G_BW16 * r) = GS_BW16 * r`, quarter-stream CSE equivalence, and exact
        `S^{-1}/2` dot identity `2 * <v0 - 2^K S^{-1} q, x> = <GS*r - 2^{K+1} q, S^T x>`.
    3.  `bw16_gs_odd_rows_witness`:
        Sharp witness that rows 0 & 1 of `GS_BW16` are all-odd while rows 2..15 are all-even
        (justifying unhalved `SHIFT = K + 1` and exact `0.5f` pre-rotated query scaling).
    4.  `fused_half_matrix_L24_exact`:
        Exact `((S * (G_L24 * r)) / 2) = H_L24 * r` + `mul_H_L24_avx512` CSE equivalence.
    5.  `residual_exact_fp16_bound_E8`:
        Universal E8 residual bound `|u_i| <= 2^(K+1) <= 64 <= 2048` (`K <= 5`) -> 100% lossless
        IEEE-754 `binary16` (`fp16`) MMA conversion + sharp boundary `¬ isFp16ExactInt 2049`.
    6.  `residual_exact_fp16_bound_BW16`:
        Universal BW16 residual bound `|rw_i| <= 2^(K+2) <= 128 <= 2048` (`K <= 5`, `HALF <= 1`)
        -> lossless `fp16` MMA conversion + lossless `int8_t` `d0_pk[4]` packing (`[-64, 63]`).
    7.  `residual_exact_fp16_bound_L24`:
        Universal Leech24 residual bound `|u_i| <= 2^(K+2) <= 128 <= 2048` (`K <= 5`)
        -> 100% lossless `fp16` MMA conversion.
    8.  `batched_prerotated_dot_bilinear`:
        Universal multi-query bilinearity for all `M` queries (`HALF=0`, `HALF=1`, and `BW16` `0.5` factor).
    9.  `mma_m16n8k16_tile_bijection`:
        Exhaustive bijections (0 drops, 0 collisions) for `sm_89` `mma.sync.aligned.m16n8k16`
        A-tile (`16x16`), B-tile (`16x8`), C/D-tile (`16x8`), and Leech24 `32x48 = 3*(32x16)` split.
    10. `smem_xor_swizzle_bank_bijection`:
        Exact `swiz_a` (`s_A[32][8]`) & `swiz_q` (`s_Q[M][8]`) involutions (0 address collisions)
        and 32/32 bank-conflict-free bijections on write and MMA read.
    11. `e8_bw16_mul_free_linear_metric_exact`:
        Universal zero-multiply half-shift & flip-delta linear metric identity + exact E8 selection.
    12. `cpu_v4_astar_lower_bound_admissible`:
        Strict admissibility `lb(sec, cw) <= exact_cost(sec, cw)` of `L24_Horiz_U16_GFNI` A* lower
        bound + global minimum optimality of `cur_lb >= best_valid` and `fast_exit` termination.
    13. `cpu_v4_vpternlogd_parity_exact`:
        Exact `_mm512_ternarylogic_epi32(..., 0x96)` 3-way XOR + universal `l24_gfni_need64`
        GFNI `L24_GFNI_M0/M1/M2` + `vptestmb` (`0x8040201008040201`) Hexacode parity exactness.
    14. `cpu_v4_mog_complement_diff_exact`:
        Exact `l24_build_half_metrics` `p=0` (`L24_SHUF_P0_A/B`) and `p=1` (`m_lane0 = 0x11111111`)
        MOG complement diff shortcuts + exhaustive binding to all 128 `H6_MOG_MASK24` entries.

  Axioms: ZERO sorryAx, ZERO native_decide (Lean.ofReduceBool), ZERO Classical.choice, ZERO Mathlib.
-/

namespace Cuda_V5_Cpu_V4_Proof

-- ============================================================================
-- 0. SHARED CHOICE-FREE LINEAR ALGEBRA & ROTATION PRIMITIVES (Init-only)
-- ============================================================================

def sumFin : (n : Nat) → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumFin n (fun i => f i.castSucc) + f (Fin.last n)

def dotFin (n : Nat) (x y : Fin n → Int) : Int :=
  sumFin n (fun i => x i * y i)

def rowMul (n : Nat) (M : Fin n → Fin n → Int) (r : Fin n → Int) (j : Fin n) : Int :=
  sumFin n (fun i => r i * M i j)

def matAt (rows : List (List Int)) (i j : Nat) : Int :=
  (rows.getD i []).getD j 0

def basisVec (n : Nat) (k : Fin n) (i : Fin n) : Int :=
  if i = k then 1 else 0

/-- Orthogonal-up-to-sqrt(2) pair rotation `S` (dimension `2 * m`):
    `(v @ S)[2p] = v[2p] + v[2p+1]`, `(v @ S)[2p+1] = v[2p+1] - v[2p]`.
    Matches pre-rotated query transform `q_a = q0 + q1, q_b = q1 - q0` and `G @ S`. -/
def rotS {m : Nat} (v : Fin (2 * m) → Int) (j : Fin (2 * m)) : Int :=
  let p := j.val / 2
  have h0 : 2 * p < 2 * m := by omega
  have h1 : 2 * p + 1 < 2 * m := by omega
  if j.val % 2 = 0 then v ⟨2 * p, h0⟩ + v ⟨2 * p + 1, h1⟩
  else v ⟨2 * p + 1, h1⟩ - v ⟨2 * p, h0⟩

/-- Unscaled inverse pair rotation `S^T = 2 * S^{-1}` (dimension `2 * m`):
    `(w @ S^T)[2p] = w[2p] - w[2p+1]`, `(w @ S^T)[2p+1] = w[2p] + w[2p+1]`.
    Matches `inv_S_half` / `u = (d0 - d1, d0 + d1)` (up to factor `1/2` for BW16). -/
def invRotS_unscaled {m : Nat} (w : Fin (2 * m) → Int) (j : Fin (2 * m)) : Int :=
  let p := j.val / 2
  have h0 : 2 * p < 2 * m := by omega
  have h1 : 2 * p + 1 < 2 * m := by omega
  if j.val % 2 = 0 then w ⟨2 * p, h0⟩ - w ⟨2 * p + 1, h1⟩
  else w ⟨2 * p, h0⟩ + w ⟨2 * p + 1, h1⟩

private theorem sumFin_congr {n : Nat} {f g : Fin n → Int} (h : ∀ i, f i = g i) :
    sumFin n f = sumFin n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumFin]
    rw [ih (fun i => h i.castSucc), h (Fin.last k)]

private theorem sumFin_add {n : Nat} (f g : Fin n → Int) :
    sumFin n (fun i => f i + g i) = sumFin n f + sumFin n g := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp only [sumFin]
    rw [ih]
    omega

private theorem sumFin_sub {n : Nat} (f g : Fin n → Int) :
    sumFin n (fun i => f i - g i) = sumFin n f - sumFin n g := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp only [sumFin]
    rw [ih]
    omega

private theorem sumFin_mul_left {n : Nat} (c : Int) (f : Fin n → Int) :
    sumFin n (fun i => c * f i) = c * sumFin n f := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp only [sumFin]
    rw [ih, Int.mul_add]

private theorem sumFin_pair_split {m : Nat} (f : Fin (2 * m) → Int) :
    sumFin (2 * m) f =
      sumFin m (fun p => f ⟨2 * p.val, by omega⟩ + f ⟨2 * p.val + 1, by omega⟩) := by
  induction m with
  | zero => rfl
  | succ k ih =>
    have hstep : 2 * (k + 1) = (2 * k + 1) + 1 := by omega
    -- Direct unfolding via Fin cast equivalence:
    change sumFin (2 * k + 1) (fun i => f i.castSucc) + f (Fin.last (2 * k + 1)) =
      sumFin k (fun p => f ⟨2 * p.val, by omega⟩ + f ⟨2 * p.val + 1, by omega⟩) +
      (f ⟨2 * k, by omega⟩ + f ⟨2 * k + 1, by omega⟩)
    change (sumFin (2 * k) (fun i => f i.castSucc.castSucc) + f (Fin.last (2 * k)).castSucc) +
      f (Fin.last (2 * k + 1)) = _
    rw [ih (fun i => f i.castSucc.castSucc)]
    have h0 : (Fin.last (2 * k)).castSucc = (⟨2 * k, by omega⟩ : Fin (2 * (k + 1))) := rfl
    have h1 : Fin.last (2 * k + 1) = (⟨2 * k + 1, by omega⟩ : Fin (2 * (k + 1))) := rfl
    rw [h0, h1]
    have hcongr :
        sumFin k (fun p => f (⟨2 * p.val, by omega⟩ : Fin (2 * k)).castSucc.castSucc +
                           f (⟨2 * p.val + 1, by omega⟩ : Fin (2 * k)).castSucc.castSucc) =
        sumFin k (fun p => f ⟨2 * p.val, by omega⟩ + f ⟨2 * p.val + 1, by omega⟩) := by
      apply sumFin_congr; intro p; rfl
    rw [hcongr]
    omega

private theorem rotS_rowMul {m : Nat} (G : Fin (2 * m) → Fin (2 * m) → Int)
    (r : Fin (2 * m) → Int) (j : Fin (2 * m)) :
    rotS (rowMul (2 * m) G r) j = rowMul (2 * m) (fun i => rotS (G i)) r j := by
  unfold rotS rowMul
  dsimp only
  by_cases hpar : j.val % 2 = 0
  · simp only [hpar, ↓reduceIte]
    rw [← sumFin_add]
    apply sumFin_congr; intro i
    rw [Int.mul_add]
  · simp only [hpar, ↓reduceIte]
    rw [← sumFin_sub]
    apply sumFin_congr; intro i
    rw [Int.mul_sub]

private theorem rotS_rowMul_eq {m : Nat} (G GS : Fin (2 * m) → Fin (2 * m) → Int)
    (hmat : ∀ i j, rotS (G i) j = GS i j) (r : Fin (2 * m) → Int) (j : Fin (2 * m)) :
    rotS (rowMul (2 * m) G r) j = rowMul (2 * m) GS r j := by
  rw [rotS_rowMul]
  unfold rowMul
  apply sumFin_congr; intro i
  dsimp only
  rw [hmat i j]

private theorem rotS_rowMul_eq_two_mul {m : Nat} (G H : Fin (2 * m) → Fin (2 * m) → Int)
    (hmat : ∀ i j, rotS (G i) j = 2 * H i j) (r : Fin (2 * m) → Int) (j : Fin (2 * m)) :
    rotS (rowMul (2 * m) G r) j = 2 * rowMul (2 * m) H r j := by
  rw [rotS_rowMul]
  unfold rowMul
  rw [← sumFin_mul_left]
  apply sumFin_congr; intro i
  dsimp only
  rw [hmat i j]
  have : r i * (2 * H i j) = 2 * (r i * H i j) := by
    rw [← Int.mul_assoc, Int.mul_comm (r i) 2, Int.mul_assoc]
  exact this

private theorem invRotS_rotS {m : Nat} (v : Fin (2 * m) → Int) (j : Fin (2 * m)) :
    invRotS_unscaled (rotS v) j = 2 * v j := by
  unfold invRotS_unscaled rotS
  dsimp only
  have hev : (2 * (j.val / 2)) % 2 = 0 := by omega
  have hodd : ¬ ((2 * (j.val / 2) + 1) % 2 = 0) := by omega
  have hdiv0 : (2 * (j.val / 2)) / 2 = j.val / 2 := by omega
  have hdiv1 : (2 * (j.val / 2) + 1) / 2 = j.val / 2 := by omega
  simp only [hev, hodd, hdiv0, hdiv1, ↓reduceIte]
  by_cases hje : j.val % 2 = 0
  · simp only [hje, ↓reduceIte]
    have hidx : (⟨2 * (j.val / 2), by omega⟩ : Fin (2 * m)) = j := by
      apply Fin.ext; dsimp; omega
    have hv : v ⟨2 * (j.val / 2), by omega⟩ = v j := congrArg v hidx
    rw [hv]; omega
  · simp only [hje, ↓reduceIte]
    have hidx : (⟨2 * (j.val / 2) + 1, by omega⟩ : Fin (2 * m)) = j := by
      apply Fin.ext; dsimp; omega
    have hv : v ⟨2 * (j.val / 2) + 1, by omega⟩ = v j := congrArg v hidx
    rw [hv]; omega

private theorem invRotS_sub_scale {m : Nat} (a b : Fin (2 * m) → Int) (c : Int) (j : Fin (2 * m)) :
    invRotS_unscaled (fun k => a k - c * b k) j =
      invRotS_unscaled a j - c * invRotS_unscaled b j := by
  unfold invRotS_unscaled
  dsimp only
  by_cases hpar : j.val % 2 = 0
  · simp only [hpar, ↓reduceIte]; rw [Int.mul_sub]; omega
  · simp only [hpar, ↓reduceIte]; rw [Int.mul_add]; omega

private theorem dotFin_rotS_adjoint {m : Nat} (d q : Fin (2 * m) → Int) :
    dotFin (2 * m) (invRotS_unscaled d) q = dotFin (2 * m) d (rotS q) := by
  unfold dotFin
  rw [sumFin_pair_split, sumFin_pair_split]
  apply sumFin_congr; intro p
  unfold invRotS_unscaled rotS
  dsimp only
  have hev : (2 * p.val) % 2 = 0 := by omega
  have hodd : ¬ ((2 * p.val + 1) % 2 = 0) := by omega
  have hdiv0 : (2 * p.val) / 2 = p.val := by omega
  have hdiv1 : (2 * p.val + 1) / 2 = p.val := by omega
  simp only [hev, hodd, hdiv0, hdiv1, ↓reduceIte]
  rw [Int.sub_mul, Int.add_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem dotFin_mul_left {n : Nat} (c : Int) (x y : Fin n → Int) :
    dotFin n (fun i => c * x i) y = c * dotFin n x y := by
  unfold dotFin
  rw [← sumFin_mul_left]
  apply sumFin_congr; intro i
  rw [Int.mul_assoc]

private theorem rowMul_basisVec {n : Nat} (M : Fin n → Fin n → Int) (k j : Fin n) :
    rowMul n M (basisVec n k) j = M k j := by
  unfold rowMul basisVec
  -- Prove by a clean auxiliary sum over Fin n with Kronecker delta:
  suffices ∀ (m : Nat) (hm : m ≤ n) (f : Fin n → Int),
      sumFin m (fun i => (if (⟨i.val, by omega⟩ : Fin n) = k then (1 : Int) else 0) * f ⟨i.val, by omega⟩) =
      if k.val < m then f k else 0 by
    have h := this n (Nat.le_refl n) (fun i => M i j)
    have hk : k.val < n := k.isLt
    simp only [hk, ↓reduceIte] at h
    exact h
  intro m hm f
  induction m with
  | zero =>
    simp [sumFin]
  | succ m' ih =>
    simp only [sumFin, Fin.val_castSucc]
    rw [ih (by omega)]
    have hlast : ((⟨m', by omega⟩ : Fin n) = k) ↔ k.val = m' := by
      constructor
      · intro h; have := congrArg Fin.val h; exact this.symm
      · intro h; apply Fin.ext; exact h.symm
    by_cases hlt : k.val < m'
    · have hne : ¬ ((⟨m', by omega⟩ : Fin n) = k) := by
        intro h; have := hlast.mp h; omega
      have hlt2 : k.val < m' + 1 := by omega
      simp [hlt, hlt2, hne]
    · by_cases heq : k.val = m'
      · have heq' : (⟨m', by omega⟩ : Fin n) = k := hlast.mpr heq
        have hlt2 : k.val < m' + 1 := by omega
        simp [hlt, hlt2, heq']
      · have hne : ¬ ((⟨m', by omega⟩ : Fin n) = k) := by
          intro h; exact heq (hlast.mp h)
        have hlt2 : ¬ (k.val < m' + 1) := by omega
        simp [hlt, hlt2, hne]

-- ============================================================================
-- 1. E8 FUSED HALF-MATRIX `H_E8 = (G_E8 @ S) / 2` & 11-OP CSE EQUIVALENCE
-- ============================================================================

def G_E8_rows : List (List Int) := [
  [1, 1, 1, 1, 1, 1, 1, 1],
  [0, 2, 0, 0, 0, 0, 0, 2],
  [0, 0, 2, 0, 0, 0, 0, 2],
  [0, 0, 0, 2, 0, 0, 0, 2],
  [0, 0, 0, 0, 2, 0, 0, 2],
  [0, 0, 0, 0, 0, 2, 0, 2],
  [0, 0, 0, 0, 0, 0, 2, 2],
  [0, 0, 0, 0, 0, 0, 0, 4]
]

def H_E8_rows : List (List Int) := [
  [1, 0, 1, 0, 1, 0, 1, 0],
  [1, 1, 0, 0, 0, 0, 1, 1],
  [0, 0, 1, -1, 0, 0, 1, 1],
  [0, 0, 1, 1, 0, 0, 1, 1],
  [0, 0, 0, 0, 1, -1, 1, 1],
  [0, 0, 0, 0, 1, 1, 1, 1],
  [0, 0, 0, 0, 0, 0, 2, 0],
  [0, 0, 0, 0, 0, 0, 2, 2]
]

def G_E8 (i j : Fin 8) : Int := matAt G_E8_rows i.val j.val
def H_E8 (i j : Fin 8) : Int := matAt H_E8_rows i.val j.val

/-- Exact 11-op CSE `mul_E8_v5<1>` from `generate_cuda_kernels_v5.py:687-697`. -/
def mulH_E8_cse (r : Fin 8 → Int) (j : Fin 8) : Int :=
  let r0 := r ⟨0, by omega⟩; let r1 := r ⟨1, by omega⟩
  let r2 := r ⟨2, by omega⟩; let r3 := r ⟨3, by omega⟩
  let r4 := r ⟨4, by omega⟩; let r5 := r ⟨5, by omega⟩
  let r6 := r ⟨6, by omega⟩; let r7 := r ⟨7, by omega⟩
  let t23 := r2 + r3
  let t45 := r4 + r5
  let y7 := r1 + t23 + t45 + 2 * r7
  match j.val with
  | 0 => r0 + r1
  | 1 => r1
  | 2 => r0 + t23
  | 3 => r3 - r2
  | 4 => r0 + t45
  | 5 => r5 - r4
  | 6 => y7 + r0 + 2 * r6
  | _ => y7

private theorem h_e8_mat_exact : ∀ i : Fin 8, ∀ j : Fin 8, rotS (m := 4) (G_E8 i) j = 2 * H_E8 i j := by
  decide

/-- Theorem 1: For every `r : Fin 8 → Int`, `(G_E8 * r)` rotated by `S` is everywhere even,
    halves identically to `H_E8 * r`, and matches the 11-op CSE kernel `mul_E8_v5<1>`. -/
theorem fused_half_matrix_E8_exact (r : Fin 8 → Int) (j : Fin 8) :
    rotS (m := 4) (rowMul 8 G_E8 r) j % 2 = 0 ∧
    rotS (m := 4) (rowMul 8 G_E8 r) j / 2 = rowMul 8 H_E8 r j ∧
    mulH_E8_cse r j = rowMul 8 H_E8 r j := by
  have h2 : rotS (m := 4) (rowMul 8 G_E8 r) j = 2 * rowMul 8 H_E8 r j :=
    rotS_rowMul_eq_two_mul (m := 4) G_E8 H_E8 h_e8_mat_exact r j
  refine ⟨by omega, by omega, ?_⟩
  rcases j with ⟨jv, hjv⟩
  match jv, hjv with
  | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _ =>
    simp only [mulH_E8_cse, rowMul, sumFin, Fin.castSucc, Fin.last, Fin.castAdd, Fin.castLE,
               Fin.val_mk, H_E8, H_E8_rows, matAt, List.getD, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some]
    omega
  | n + 8, h => exact absurd h (by omega)

-- ============================================================================
-- 2 & 3. BW16 FUSED MATRIX `GS_BW16 = G_BW16 @ S`, QUARTER STREAMING,
--        `S^{-1}/2` DOT IDENTITY, & SHARP ODD-ROWS WITNESS
-- ============================================================================

def G_BW16_rows : List (List Int) := [
  [1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1],
  [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
  [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
  [0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2],
  [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1],
  [0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2],
  [0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 2],
  [0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4]
]

def GS_BW16_rows : List (List Int) := [
  [1, -1, 1, 1, 1, 1, 1, -1, 1, 1, 1, -1, 1, -1, 1, 1],
  [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
  [0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2, 0],
  [0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2],
  [0, 0, 0, 0, 2, 0, 2, 0, 0, 0, 0, 0, 2, 0, 2, 0],
  [0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2],
  [0, 0, 0, 0, 0, 0, 2, -2, 0, 0, 0, 0, 0, 0, 2, 2],
  [0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 2, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 2, 0, 2, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 2, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, -2, 0, 0, 2, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 2, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, -2, 2, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4]
]

def G_BW16 (i j : Fin 16) : Int := matAt G_BW16_rows i.val j.val
def GS_BW16 (i j : Fin 16) : Int := matAt GS_BW16_rows i.val j.val

/-- Exact quarter-streaming `GS_BW16` CSE from `generate_cuda_kernels_v5.py:201-253` (`half=1`). -/
def mulGS_BW16_stream_v5 (r : Fin 16 → Int) (j : Fin 16) : Int :=
  let r0 := r ⟨0, by omega⟩; let r1 := r ⟨1, by omega⟩
  let r2 := r ⟨2, by omega⟩; let r3 := r ⟨3, by omega⟩
  let r4 := r ⟨4, by omega⟩; let r5 := r ⟨5, by omega⟩
  let r6 := r ⟨6, by omega⟩; let r7 := r ⟨7, by omega⟩
  let r8 := r ⟨8, by omega⟩; let r9 := r ⟨9, by omega⟩
  let r10 := r ⟨10, by omega⟩; let r11 := r ⟨11, by omega⟩
  let r12 := r ⟨12, by omega⟩; let r13 := r ⟨13, by omega⟩
  let r14 := r ⟨14, by omega⟩; let r15 := r ⟨15, by omega⟩
  let t01 := r0 + r1
  let d10 := r1 - r0
  let s48 := r4 + r8
  let s2 := r3 + r5 + r6 + r7 + r9 + r10 + r11 + r12 + r13
  let y3 := t01 + 2 * r3
  let y5 := t01 + 2 * r5
  let y9 := t01 + 2 * r9
  let y15 := t01 + 2 * s2 + 4 * r15
  match j.val with
  | 0 => t01
  | 1 => d10
  | 2 => y3 + 2 * r2
  | 3 => y3
  | 4 => y5 + 2 * r4
  | 5 => y5
  | 6 => t01 + 2 * (r2 + r4 + r6 + r7)
  | 7 => d10 + 2 * (r7 - r6)
  | 8 => y9 + 2 * r8
  | 9 => y9
  | 10 => t01 + 2 * (r2 + r8 + r10 + r11)
  | 11 => d10 + 2 * (r11 - r10)
  | 12 => t01 + 2 * (s48 + r12 + r13)
  | 13 => d10 + 2 * (r13 - r12)
  | 14 => y15 + 2 * (r2 + s48) + 4 * r14
  | _ => y15

private theorem h_bw16_gs_exact : ∀ i : Fin 16, ∀ j : Fin 16, rotS (m := 8) (G_BW16 i) j = GS_BW16 i j := by
  decide

/-- Theorem 2: Exact `S * (G_BW16 * r) = GS_BW16 * r`, exact match to V5 quarter-streaming CSE,
    and exact `S^{-1}/2` dot-product identity justifying unhalved `SHIFT = K + 1` and `0.5f`
    pre-rotated query scaling. -/
theorem fused_half_matrix_BW16_exact (K : Nat) (r q x : Fin 16 → Int) :
    (∀ j : Fin 16, rotS (m := 8) (rowMul 16 G_BW16 r) j = rowMul 16 GS_BW16 r j) ∧
    (∀ j : Fin 16, mulGS_BW16_stream_v5 r j = rowMul 16 GS_BW16 r j) ∧
    2 * dotFin 16 (fun j => rowMul 16 G_BW16 r j - (2 ^ K : Int) * invRotS_unscaled (m := 8) q j) x =
      dotFin 16 (fun j => rowMul 16 GS_BW16 r j - (2 ^ (K + 1) : Int) * q j) (rotS (m := 8) x) := by
  have hgs : ∀ j : Fin 16, rotS (m := 8) (rowMul 16 G_BW16 r) j = rowMul 16 GS_BW16 r j :=
    fun j => rotS_rowMul_eq (m := 8) G_BW16 GS_BW16 h_bw16_gs_exact r j
  refine ⟨hgs, ?_, ?_⟩
  · intro j
    rcases j with ⟨jv, hjv⟩
    match jv, hjv with
    | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _
    | 8, _ | 9, _ | 10, _ | 11, _ | 12, _ | 13, _ | 14, _ | 15, _ =>
      simp only [mulGS_BW16_stream_v5, rowMul, sumFin, Fin.castSucc, Fin.last, Fin.castAdd,
                 Fin.castLE, Fin.val_mk, GS_BW16, GS_BW16_rows, matAt, List.getD,
                 List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some]
      omega
    | n + 16, h => exact absurd h (by omega)
  · rw [← dotFin_rotS_adjoint (m := 8), ← dotFin_mul_left]
    unfold dotFin
    apply sumFin_congr; intro j
    dsimp only
    have hpow : (2 ^ (K + 1) : Int) = 2 * (2 ^ K : Int) := by
      rw [Int.pow_succ, Int.mul_comm]
    have hinv : invRotS_unscaled (m := 8) (fun k => rowMul 16 GS_BW16 r k - (2 ^ (K + 1) : Int) * q k) j =
        2 * (rowMul 16 G_BW16 r j - (2 ^ K : Int) * invRotS_unscaled (m := 8) q j) := by
      rw [invRotS_sub_scale (m := 8)]
      have h1 : invRotS_unscaled (m := 8) (rowMul 16 GS_BW16 r) j =
          invRotS_unscaled (m := 8) (rotS (m := 8) (rowMul 16 G_BW16 r)) j := by
        unfold invRotS_unscaled; dsimp only
        by_cases hpar : j.val % 2 = 0 <;> simp only [hpar, ↓reduceIte] <;> rw [hgs, hgs]
      rw [h1, invRotS_rotS (m := 8), hpow, Int.mul_assoc, Int.mul_sub]
    rw [hinv]

private theorem h_bw16_odd_rows_decide :
    (∀ j : Fin 16, GS_BW16 ⟨0, by omega⟩ j % 2 ≠ 0) ∧
    (∀ j : Fin 16, GS_BW16 ⟨1, by omega⟩ j % 2 ≠ 0) ∧
    (∀ i : Fin 16, 2 ≤ i.val → ∀ j : Fin 16, GS_BW16 i j % 2 = 0) := by
  decide

/-- Theorem 3: Sharp witness proving EVERY entry of rows 0 and 1 of `GS_BW16` is odd
    while rows 2..15 are all even, proving `G_BW16 @ S` cannot be halved over `Int`
    (necessitating unhalved `SHIFT = K + 1` and exact `0.5f` query scaling in V5). -/
theorem bw16_gs_odd_rows_witness :
    (∀ j : Fin 16, rotS (m := 8) (rowMul 16 G_BW16 (basisVec 16 ⟨0, by omega⟩)) j % 2 ≠ 0) ∧
    (∀ j : Fin 16, rotS (m := 8) (rowMul 16 G_BW16 (basisVec 16 ⟨1, by omega⟩)) j % 2 ≠ 0) ∧
    (∀ i : Fin 16, 2 ≤ i.val → ∀ j : Fin 16, rotS (m := 8) (rowMul 16 G_BW16 (basisVec 16 i)) j % 2 = 0) ∧
    ¬ (∀ r : Fin 16 → Int, ∀ j : Fin 16, rotS (m := 8) (rowMul 16 G_BW16 r) j % 2 = 0) := by
  have ⟨h0, h1, h2⟩ := h_bw16_odd_rows_decide
  have hr0 : ∀ j : Fin 16, rotS (m := 8) (rowMul 16 G_BW16 (basisVec 16 ⟨0, by omega⟩)) j % 2 ≠ 0 := by
    intro j
    rw [rotS_rowMul_eq (m := 8) G_BW16 GS_BW16 h_bw16_gs_exact, rowMul_basisVec]
    exact h0 j
  refine ⟨hr0, ?_, ?_, ?_⟩
  · intro j
    rw [rotS_rowMul_eq (m := 8) G_BW16 GS_BW16 h_bw16_gs_exact, rowMul_basisVec]
    exact h1 j
  · intro i hi j
    rw [rotS_rowMul_eq (m := 8) G_BW16 GS_BW16 h_bw16_gs_exact, rowMul_basisVec]
    exact h2 i hi j
  · intro hall
    exact hr0 ⟨0, by omega⟩ (hall (basisVec 16 ⟨0, by omega⟩) ⟨0, by omega⟩)

-- ============================================================================
-- 4. LEECH24 FUSED HALF-MATRIX `H_L24 = (G_L24 @ S) / 2` & AVX-512 CSE
-- ============================================================================

def G_L24_rows : List (List Int) := [
  [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 5],
  [0, 2, 0, 0, 0, 0, 0, 2, 0, 0, 0, 2, 0, 2, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0],
  [0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 2, 0, 0, 2, 0, 0, 2, 0, 2, 2],
  [0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2, 2, 2, 2, 0],
  [0, 0, 0, 0, 2, 0, 0, 2, 0, 0, 0, 0, 0, 0, 2, 2, 0, 2, 2, 0, 2, 2, 0, 0],
  [0, 0, 0, 0, 0, 2, 0, 2, 0, 0, 0, 0, 0, 2, 2, 0, 0, 2, 0, 2, 0, 2, 2, 0],
  [0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 2, 0, 2, 0, 0, 2, 2, 0, 2, 0, 2],
  [0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4],
  [0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 2, 0, 0, 2, 2, 0, 0, 2, 2, 2, 0, 0, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 0, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 0, 2, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 4],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 4],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 4],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 4],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 4],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 4],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 4],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8]
]

def H_L24_rows : List (List Int) := [
  [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 3, 2],
  [1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 2, 0, 1, -1, 0, 0],
  [0, 0, 1, -1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, -1, 1, 1, 0, 0, 1, -1, 2, 0],
  [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 2, 0, 1, -1],
  [0, 0, 0, 0, 1, -1, 1, 1, 0, 0, 0, 0, 0, 0, 2, 0, 1, 1, 1, -1, 2, 0, 0, 0],
  [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, -1, 1, 1, 1, 1, 1, 1, 1, -1],
  [0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 2, 0, 1, 1, 1, 1],
  [0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 1, -1, 1, 1, 0, 0, 2, 0, 0, 0, 2, 0, 1, -1, 1, 1],
  [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, -1, 1, 1, 1, -1, 1, 1, 1, 1],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 2, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 0, 0, 0, 0, 2, 0, 2, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, -2, 0, 0, 0, 0, 0, 0, 2, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 2, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 2, 0, 2, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 2, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, -2, 0, 0, 2, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 2, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, -2, 2, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4]
]

def G_L24 (i j : Fin 24) : Int := matAt G_L24_rows i.val j.val
def H_L24 (i j : Fin 24) : Int := matAt H_L24_rows i.val j.val

/-- Exact CSE `mul_H_L24_avx512` from `lattice_avx512_v4_unrolled.hpp:120-156`. -/
def mulH_L24_avx512 (r : Fin 24 → Int) (j : Fin 24) : Int :=
  let r0 := r ⟨0, by omega⟩;   let r1 := r ⟨1, by omega⟩
  let r2 := r ⟨2, by omega⟩;   let r3 := r ⟨3, by omega⟩
  let r4 := r ⟨4, by omega⟩;   let r5 := r ⟨5, by omega⟩
  let r6 := r ⟨6, by omega⟩;   let r7 := r ⟨7, by omega⟩
  let r8 := r ⟨8, by omega⟩;   let r9 := r ⟨9, by omega⟩
  let r10 := r ⟨10, by omega⟩; let r11 := r ⟨11, by omega⟩
  let r12 := r ⟨12, by omega⟩; let r13 := r ⟨13, by omega⟩
  let r14 := r ⟨14, by omega⟩; let r15 := r ⟨15, by omega⟩
  let r16 := r ⟨16, by omega⟩; let r17 := r ⟨17, by omega⟩
  let r18 := r ⟨18, by omega⟩; let r19 := r ⟨19, by omega⟩
  let r20 := r ⟨20, by omega⟩; let r21 := r ⟨21, by omega⟩
  let r22 := r ⟨22, by omega⟩; let r23 := r ⟨23, by omega⟩
  let t0 := r5 + r9;   let t1 := r0 + r2;  let t2 := r6 + t0;  let t3 := r3 + t1
  let t4 := r1 + r4;   let t5 := r8 + r9;  let t6 := r1 + t2;  let t7 := r14 + r15
  let t8 := r10 + r3;  let t9 := r18 + r19; let t10 := r20 + r21
  match j.val with
  | 0  => r0 + r1
  | 1  => r1
  | 2  => t3
  | 3  => r3 - r2
  | 4  => (r0 + r4) + r5
  | 5  => r5 - r4
  | 6  => ((r5 + t3) + t4) + 2 * (r6 + r7)
  | 7  => ((r2 + r3) + (r5 + t4)) + 2 * r7
  | 8  => r0 + t5
  | 9  => r9 - r8
  | 10 => ((r1 + t3) + t5) + 2 * (r10 + r11)
  | 11 => ((r1 + r2) + (r3 + t5)) + 2 * r11
  | 12 => ((r0 + r10) + t6) + 2 * (r12 + r13)
  | 13 => (r10 + t6) + 2 * r13
  | 14 => ((r10 + t2) + t3) + 2 * ((r4 + r8) + (r12 + t7))
  | 15 => ((r6 + t8) + 2 * r15) - (((r2 + r5) + r9) + 2 * r14)
  | 16 => ((r10 + t0) + (t1 + t4)) + 2 * (r16 + r17)
  | 17 => ((r2 + r10) + (t0 + t4)) + 2 * r17
  | 18 => ((r0 + r4) + (t0 + t8)) + 2 * (((r1 + r6) + (r8 + r16)) + t9)
  | 19 => ((r5 + t8) + 2 * r19) - ((r4 + r9) + 2 * r18)
  | 20 => ((r8 + t1) + t6) + 2 * (((r3 + r4) + (r12 + r16)) + t10)
  | 21 => (t2 + 2 * r21) - (((r1 + r2) + r8) + 2 * r20)
  | 22 => (((r0 + r3) + (r8 + t2)) +
           2 * ((((r7 + r10) + (r11 + r12)) + ((r13 + r16) + (r17 + t1))) + ((t7 + t9) + t10))) +
          4 * (r22 + r23)
  | _  => ((((r6 + t5) +
           2 * (((r0 + r7) + (r11 + r13)) + ((r17 + t7) + (t9 + t10)))) + 4 * r23) - (r3 + r5))

private theorem h_l24_mat_exact : ∀ i : Fin 24, ∀ j : Fin 24, rotS (m := 12) (G_L24 i) j = 2 * H_L24 i j := by
  decide

/-- Theorem 4: For every `r : Fin 24 → Int`, `(G_L24 * r)` rotated by `S` is everywhere even,
    halves identically to `H_L24 * r`, and matches the AVX-512 CSE multiplier `mul_H_L24_avx512`. -/
theorem fused_half_matrix_L24_exact (r : Fin 24 → Int) (j : Fin 24) :
    rotS (m := 12) (rowMul 24 G_L24 r) j % 2 = 0 ∧
    rotS (m := 12) (rowMul 24 G_L24 r) j / 2 = rowMul 24 H_L24 r j ∧
    mulH_L24_avx512 r j = rowMul 24 H_L24 r j := by
  have h2 : rotS (m := 12) (rowMul 24 G_L24 r) j = 2 * rowMul 24 H_L24 r j :=
    rotS_rowMul_eq_two_mul (m := 12) G_L24 H_L24 h_l24_mat_exact r j
  refine ⟨by omega, by omega, ?_⟩
  rcases j with ⟨jv, hjv⟩
  match jv, hjv with
  | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _
  | 8, _ | 9, _ | 10, _ | 11, _ | 12, _ | 13, _ | 14, _ | 15, _
  | 16, _ | 17, _ | 18, _ | 19, _ | 20, _ | 21, _ | 22, _ | 23, _ =>
    simp only [mulH_L24_avx512, rowMul, sumFin, Fin.castSucc, Fin.last, Fin.castAdd, Fin.castLE,
               Fin.val_mk, H_L24, H_L24_rows, matAt, List.getD, List.getElem?_cons_zero,
               List.getElem?_cons_succ, Option.getD_some]
    omega
  | n + 24, h => exact absurd h (by omega)

-- ============================================================================
-- 5, 6, 7. UNIVERSAL RESIDUAL MAGNITUDE & LOSSLESS IEEE-754 `binary16` BOUNDS
-- ============================================================================

/-- IEEE-754 `binary16` (`fp16`) exact integer representability:
    11-bit significand `m < 2048` and integer power-of-2 exponent `e ≤ 5` (max finite 65504). -/
def isFp16ExactInt (n : Int) : Prop :=
  ∃ m e : Nat, m < 2048 ∧ e ≤ 5 ∧ m * 2 ^ e = n.natAbs

private theorem isFp16ExactInt_of_le_2048 {n : Int} (h : n.natAbs ≤ 2048) :
    isFp16ExactInt n := by
  by_cases hlt : n.natAbs < 2048
  · exact ⟨n.natAbs, 0, hlt, by omega, by omega⟩
  · exact ⟨1024, 1, by omega, by omega, by omega⟩

private theorem not_isFp16ExactInt_2049 : ¬ isFp16ExactInt 2049 := by
  rintro ⟨m, e, hm, he, hmul⟩
  cases e with
  | zero => simp at hmul; omega
  | succ e' =>
    have hpow : 2 ^ (e' + 1) = 2 * 2 ^ e' := by rw [Nat.pow_succ, Nat.mul_comm]
    rw [hpow] at hmul
    have heven : (m * (2 * 2 ^ e')) % 2 = 0 := by
      rw [← Nat.mul_assoc, Nat.mul_comm m 2, Nat.mul_assoc]
      exact Nat.mul_mod_right 2 (m * 2 ^ e')
    have : (2049 : Int).natAbs = 2049 := rfl
    rw [this] at hmul
    omega

private theorem centered_rem_bounds {F : Int} (hF : 0 < F) (y : Int) :
    let step := 2 * F
    let d0 := y - ((y + F) / step) * step
    (-F ≤ d0) ∧ (d0 < F) := by
  dsimp only
  have hstep : 0 < 2 * F := by omega
  have hdiv := Int.ediv_mul_add_emod (y + F) (2 * F)
  have hlo := Int.emod_nonneg (y + F) (by omega : (2 * F) ≠ 0)
  have hhi := Int.emod_lt_of_pos (y + F) hstep
  exact ⟨by omega, by omega⟩

private theorem half_shift_and_flip_bounds {F : Int} (hF : 0 < F) (d0 : Int)
    (hlo : -F ≤ d0) (hhi : d0 ≤ F) (useShift doFlip : Bool) :
    let step := 2 * F
    let d := if useShift then (if d0 < 0 then d0 + F else d0 - F) else d0
    let u := if doFlip then (if d ≥ 0 then d - step else d + step) else d
    (-step ≤ u) ∧ (u ≤ step) := by
  dsimp only
  cases useShift <;> cases doFlip <;> simp only [Bool.false_eq_true, ↓reduceIte]
  · exact ⟨by omega, by omega⟩
  · split <;> exact ⟨by omega, by omega⟩
  · split <;> exact ⟨by omega, by omega⟩
  · split <;> split <;> exact ⟨by omega, by omega⟩

private theorem half_shift_and_flip_bounds_lt0 {F : Int} (hF : 0 < F) (d0 : Int)
    (hlo : -F ≤ d0) (hhi : d0 ≤ F) (useShift doFlip : Bool) :
    let step := 2 * F
    let d := if useShift then (if d0 < 0 then d0 + F else d0 - F) else d0
    let u := if doFlip then (if d < 0 then d + step else d - step) else d
    (-step ≤ u) ∧ (u ≤ step) := by
  dsimp only
  cases useShift <;> cases doFlip <;> simp only [Bool.false_eq_true, ↓reduceIte]
  · exact ⟨by omega, by omega⟩
  · split <;> exact ⟨by omega, by omega⟩
  · split <;> exact ⟨by omega, by omega⟩
  · split <;> split <;> exact ⟨by omega, by omega⟩

private theorem natAbs_le_of_bounds {x : Int} {B : Nat} (hlo : -(B : Int) ≤ x) (hhi : x ≤ (B : Int)) :
    x.natAbs ≤ B := by
  omega

private theorem pow2_pos_int (k : Nat) : (0 : Int) < (2 ^ k : Int) := by
  have h : 0 < 2 ^ k := Nat.two_pow_pos k
  have hcast : ((2 ^ k : Nat) : Int) = (2 ^ k : Int) := Int.natCast_pow 2 k
  rw [← hcast]
  omega

private theorem pow2_le_of_le {a b : Nat} (h : a ≤ b) : 2 ^ a ≤ 2 ^ b :=
  Nat.pow_le_pow_right (by omega) h

/-- Exact E8 V5 residual reconstruction (`q_e8_residual_v5` + `q_e8_finalize_u_v5`). -/
def e8ResidualOp (K : Nat) (y : Int) (win1 doFlip : Bool) : Int :=
  let F : Int := (2 ^ K : Int)
  let step : Int := 2 * F
  let x0 := (y + F) / step
  let d0 := y - x0 * step
  let d := if win1 then (if d0 < 0 then d0 + F else d0 - F) else d0
  if doFlip then (if d ≥ 0 then d - step else d + step) else d

/-- Theorem 5: Universal E8 residual bound `|u_i| ≤ 2^(K+1)`; for all `K ≤ 5` (`B ≤ 5.5`),
    `|u_i| ≤ 64 ≤ 2048` so IEEE-754 `fp16` MMA conversion is 100% lossless (with sharp boundary `2049`). -/
theorem residual_exact_fp16_bound_E8 (K : Nat) (y : Int) (win1 doFlip : Bool) :
    let u := e8ResidualOp K y win1 doFlip
    u.natAbs ≤ 2 ^ (K + 1) ∧
    (K ≤ 5 → u.natAbs ≤ 64 ∧ u.natAbs ≤ 2048 ∧ isFp16ExactInt u) ∧
    ¬ isFp16ExactInt 2049 := by
  dsimp only
  have hF : (0 : Int) < (2 ^ K : Int) := pow2_pos_int K
  have ⟨hlo, hhi⟩ := centered_rem_bounds hF y
  have hstep_eq : (2 * (2 ^ K : Int)) = ((2 ^ (K + 1) : Nat) : Int) := by
    rw [Int.natCast_pow, Int.pow_succ, Int.mul_comm]; rfl
  have ⟨ulo, uhi⟩ := half_shift_and_flip_bounds hF _ hlo (by omega) win1 doFlip
  have hbound : (e8ResidualOp K y win1 doFlip).natAbs ≤ 2 ^ (K + 1) := by
    apply natAbs_le_of_bounds
    · rw [← hstep_eq]; exact ulo
    · rw [← hstep_eq]; exact uhi
  refine ⟨hbound, ?_, not_isFp16ExactInt_2049⟩
  intro hK
  have h64 : 2 ^ (K + 1) ≤ 64 := pow2_le_of_le (by omega : K + 1 ≤ 6)
  have hu64 : (e8ResidualOp K y win1 doFlip).natAbs ≤ 64 := Nat.le_trans hbound h64
  exact ⟨hu64, by omega, isFp16ExactInt_of_le_2048 (by omega)⟩

/-- Exact BW16 V5 centered remainder `d0` (`bw16_q_ht_v5`) and final residual `rw` (`bw16_reconstruct_rw_v5`). -/
def bw16D0Op (K half : Nat) (y : Int) : Int :=
  let F : Int := (2 ^ (K + half) : Int)
  let step : Int := 2 * F
  y - ((y + F) / step) * step

def bw16ResidualOp (K half : Nat) (y : Int) (cb doFlip : Bool) : Int :=
  let F : Int := (2 ^ (K + half) : Int)
  let step : Int := 2 * F
  let d0 := bw16D0Op K half y
  let d := if cb then (if d0 < 0 then d0 + F else d0 - F) else d0
  if doFlip then (if d ≥ 0 then d - step else d + step) else d

/-- Theorem 6: Universal BW16 residual bound `|rw_i| ≤ 2^(K+2)` (`half ≤ 1`); for all `K ≤ 5`,
    `d0 ∈ [-64, 63] ⊂ int8_t [-128, 127]` (lossless `d0_pk[4]` register packing) and
    `|rw_i| ≤ 128 ≤ 2048` (100% lossless IEEE-754 `fp16` MMA conversion). -/
theorem residual_exact_fp16_bound_BW16 (K half : Nat) (hh : half ≤ 1) (y : Int) (cb doFlip : Bool) :
    let d0 := bw16D0Op K half y
    let rw := bw16ResidualOp K half y cb doFlip
    rw.natAbs ≤ 2 ^ (K + 2) ∧
    (K ≤ 5 → (-64 ≤ d0 ∧ d0 ≤ 63) ∧ (-128 ≤ d0 ∧ d0 ≤ 127) ∧
              rw.natAbs ≤ 128 ∧ rw.natAbs ≤ 2048 ∧ isFp16ExactInt rw) := by
  dsimp only
  have hF : (0 : Int) < (2 ^ (K + half) : Int) := pow2_pos_int (K + half)
  have ⟨hlo, hhi⟩ := centered_rem_bounds hF y
  have hstep_eq : (2 * (2 ^ (K + half) : Int)) = ((2 ^ (K + half + 1) : Nat) : Int) := by
    rw [Int.natCast_pow, Int.pow_succ, Int.mul_comm]; rfl
  have ⟨rlo, rhi⟩ := half_shift_and_flip_bounds hF _ hlo (by omega) cb doFlip
  have hbound1 : (bw16ResidualOp K half y cb doFlip).natAbs ≤ 2 ^ (K + half + 1) := by
    apply natAbs_le_of_bounds
    · rw [← hstep_eq]; exact rlo
    · rw [← hstep_eq]; exact rhi
  have hbound : (bw16ResidualOp K half y cb doFlip).natAbs ≤ 2 ^ (K + 2) :=
    Nat.le_trans hbound1 (pow2_le_of_le (by omega))
  refine ⟨hbound, ?_⟩
  intro hK
  have hF64_nat : 2 ^ (K + half) ≤ 64 := pow2_le_of_le (by omega : K + half ≤ 6)
  have hF64 : (2 ^ (K + half) : Int) ≤ 64 := by
    change ((2 : Nat) : Int) ^ (K + half) ≤ ((64 : Nat) : Int)
    rw [← Int.natCast_pow]
    exact Int.ofNat_le.mpr hF64_nat
  have h128 : 2 ^ (K + 2) ≤ 128 := pow2_le_of_le (by omega : K + 2 ≤ 7)
  have hrw128 : (bw16ResidualOp K half y cb doFlip).natAbs ≤ 128 := Nat.le_trans hbound h128
  have hd0_lo : -64 ≤ bw16D0Op K half y := by unfold bw16D0Op; dsimp only; omega
  have hd0_hi : bw16D0Op K half y ≤ 63 := by unfold bw16D0Op; dsimp only; omega
  exact ⟨⟨hd0_lo, hd0_hi⟩, ⟨by omega, by omega⟩, hrw128, by omega,
         isFp16ExactInt_of_le_2048 (by omega)⟩

/-- Exact Leech24 V5/V4 residual reconstruction (`l24_reconstruct_col4_v5` / `l24_reconstruct_res`). -/
def l24ResidualOp (K : Nat) (y : Int) (h mogBit zf : Bool) : Int :=
  let F : Int := (2 ^ K : Int)
  let halfS : Int := (2 ^ (K + 1) : Int)
  let step : Int := 2 * halfS
  let w := if h then y - F else y
  let zA := (w + halfS) / step
  let remA := w - zA * step
  let res1 := if mogBit then (if remA < 0 then remA + halfS else remA - halfS) else remA
  if zf then (if res1 < 0 then res1 + step else res1 - step) else res1

/-- Theorem 7: Universal Leech24 residual bound `|u_i| ≤ 2^(K+2)`; for all `K ≤ 5`,
    `|u_i| ≤ 128 ≤ 2048` so IEEE-754 `fp16` MMA conversion is 100% lossless. -/
theorem residual_exact_fp16_bound_L24 (K : Nat) (y : Int) (h mogBit zf : Bool) :
    let u := l24ResidualOp K y h mogBit zf
    u.natAbs ≤ 2 ^ (K + 2) ∧
    (K ≤ 5 → u.natAbs ≤ 128 ∧ u.natAbs ≤ 2048 ∧ isFp16ExactInt u) := by
  dsimp only
  have hHS : (0 : Int) < (2 ^ (K + 1) : Int) := pow2_pos_int (K + 1)
  let w := if h then y - (2 ^ K : Int) else y
  have ⟨hlo, hhi⟩ := centered_rem_bounds hHS w
  have hstep_eq : (2 * (2 ^ (K + 1) : Int)) = ((2 ^ (K + 2) : Nat) : Int) := by
    rw [Int.natCast_pow, Int.pow_succ, Int.mul_comm]; rfl
  have ⟨ulo, uhi⟩ := half_shift_and_flip_bounds_lt0 hHS _ hlo (by omega) mogBit zf
  have hbound : (l24ResidualOp K y h mogBit zf).natAbs ≤ 2 ^ (K + 2) := by
    apply natAbs_le_of_bounds
    · rw [← hstep_eq]; exact ulo
    · rw [← hstep_eq]; exact uhi
  refine ⟨hbound, ?_⟩
  intro hK
  have h128 : 2 ^ (K + 2) ≤ 128 := pow2_le_of_le (by omega : K + 2 ≤ 7)
  have hu128 : (l24ResidualOp K y h mogBit zf).natAbs ≤ 128 := Nat.le_trans hbound h128
  exact ⟨hu128, by omega, isFp16ExactInt_of_le_2048 (by omega)⟩

-- ============================================================================
-- 8. MULTI-QUERY PRE-ROTATED DOT-PRODUCT BILINEARITY (`HALF=0`, `HALF=1`, BW16 `0.5`)
-- ============================================================================

private theorem dotFin_linear_right {n : Nat} (d x y : Fin n → Int) (α β : Int) :
    dotFin n d (fun i => α * x i + β * y i) = α * dotFin n d x + β * dotFin n d y := by
  unfold dotFin
  have h1 : sumFin n (fun i => d i * (α * x i + β * y i)) =
      sumFin n (fun i => α * (d i * x i) + β * (d i * y i)) := by
    apply sumFin_congr; intro i
    rw [Int.mul_add]
    have ha : d i * (α * x i) = α * (d i * x i) := by
      rw [← Int.mul_assoc, Int.mul_comm (d i) α, Int.mul_assoc]
    have hb : d i * (β * y i) = β * (d i * y i) := by
      rw [← Int.mul_assoc, Int.mul_comm (d i) β, Int.mul_assoc]
    rw [ha, hb]
  rw [h1, sumFin_add, sumFin_mul_left, sumFin_mul_left]

private theorem dotFin_linear_left {n : Nat} (d1 d2 q : Fin n → Int) (α β : Int) :
    dotFin n (fun i => α * d1 i + β * d2 i) q = α * dotFin n d1 q + β * dotFin n d2 q := by
  unfold dotFin
  have h1 : sumFin n (fun i => (α * d1 i + β * d2 i) * q i) =
      sumFin n (fun i => α * (d1 i * q i) + β * (d2 i * q i)) := by
    apply sumFin_congr; intro i
    rw [Int.add_mul, Int.mul_assoc, Int.mul_assoc]
  rw [h1, sumFin_add, sumFin_mul_left, sumFin_mul_left]

/-- Theorem 8: Exact batched multi-query pre-rotated dot-product identity and bilinearity
    for all dimensions `2*m` and batch sizes `M` (covering `HALF=0`, `HALF=1` for E8/Leech24,
    and the exact `0.5`-scaled `BW16` form `2 * <u, q_m> = <d_win, S^T q_m>`). -/
theorem batched_prerotated_dot_bilinear
    (m M : Nat) (d_win d1 d2 u : Fin (2 * m) → Int) (Q : Fin M → Fin (2 * m) → Int)
    (qm q1 q2 : Fin M) (α β : Int) :
    -- (1) HALF=1 exact adjoint for every query qm (E8 & Leech24)
    dotFin (2 * m) (invRotS_unscaled d_win) (Q qm) = dotFin (2 * m) d_win (rotS (Q qm)) ∧
    -- (2) HALF=1 BW16 0.5-factor exactness
    ((∀ j, 2 * u j = invRotS_unscaled d_win j) →
      2 * dotFin (2 * m) u (Q qm) = dotFin (2 * m) d_win (rotS (Q qm))) ∧
    -- (3) HALF=0 batched query linearity
    dotFin (2 * m) d_win (fun j => α * Q q1 j + β * Q q2 j) =
      α * dotFin (2 * m) d_win (Q q1) + β * dotFin (2 * m) d_win (Q q2) ∧
    -- (4) HALF=1 batched query linearity in pre-rotated space
    dotFin (2 * m) (invRotS_unscaled d_win) (fun j => α * Q q1 j + β * Q q2 j) =
      α * dotFin (2 * m) d_win (rotS (Q q1)) + β * dotFin (2 * m) d_win (rotS (Q q2)) ∧
    -- (5) Batched database-row linearity in pre-rotated space
    dotFin (2 * m) (fun j => α * d1 j + β * d2 j) (rotS (Q qm)) =
      α * dotFin (2 * m) (invRotS_unscaled d1) (Q qm) +
      β * dotFin (2 * m) (invRotS_unscaled d2) (Q qm) := by
  refine ⟨dotFin_rotS_adjoint d_win (Q qm), ?_, dotFin_linear_right _ _ _ _ _, ?_, ?_⟩
  · intro hu
    rw [← dotFin_mul_left, ← dotFin_rotS_adjoint]
    unfold dotFin
    apply sumFin_congr; intro j
    dsimp only
    rw [hu j]
  · rw [dotFin_linear_right, dotFin_rotS_adjoint, dotFin_rotS_adjoint]
  · rw [dotFin_linear_left, dotFin_rotS_adjoint, dotFin_rotS_adjoint]

-- ============================================================================
-- 9. `mma.sync.aligned.m16n8k16` TILE BIJECTIONS & LEECH24 `32x48 = 3*(32x16)` SPLIT
-- ============================================================================

/-- Exact `sm_89` `mma.sync.aligned.m16n8k16` A-tile fragment mapping (`generate_cuda_kernels_v5.py:409-412`):
    `a0 = (g, 2t+0..1)`, `a1 = (g+8, 2t+0..1)`, `a2 = (g, 2t+8..9)`, `a3 = (g+8, 2t+8..9)`. -/
def mmaA_fwd (lane : Fin 32) (reg : Fin 4) (h : Fin 2) : Fin 16 × Fin 16 :=
  let g := lane.val / 4
  let t := lane.val % 4
  (⟨g + 8 * (reg.val % 2), by omega⟩, ⟨2 * t + 8 * (reg.val / 2) + h.val, by omega⟩)

def mmaA_inv (rc : Fin 16 × Fin 16) : Fin 32 × Fin 4 × Fin 2 :=
  let r := rc.1.val
  let c := rc.2.val
  (⟨4 * (r % 8) + (c % 8) / 2, by omega⟩, ⟨2 * (c / 8) + r / 8, by omega⟩, ⟨c % 2, by omega⟩)

/-- Exact `sm_89` `mma.sync.aligned.m16n8k16` B-tile fragment mapping (`generate_cuda_kernels_v5.py:403-404`):
    `b0 = s_Q[g][t]`, `b1 = s_Q[g][t+4]` -> `(k, n) = (2t + 8*reg + h, g)`. -/
def mmaB_fwd (lane : Fin 32) (reg : Fin 2) (h : Fin 2) : Fin 16 × Fin 8 :=
  let g := lane.val / 4
  let t := lane.val % 4
  (⟨2 * t + 8 * reg.val + h.val, by omega⟩, ⟨g, by omega⟩)

def mmaB_inv (kn : Fin 16 × Fin 8) : Fin 32 × Fin 2 × Fin 2 :=
  let k := kn.1.val
  let n := kn.2.val
  (⟨4 * n + (k % 8) / 2, by omega⟩, ⟨k / 8, by omega⟩, ⟨k % 2, by omega⟩)

/-- Exact `sm_89` `mma.sync.aligned.m16n8k16` C/D-tile fragment mapping (`generate_cuda_kernels_v5.py:415-418`):
    `c0=(g,2t), c1=(g,2t+1), c2=(g+8,2t), c3=(g+8,2t+1)`. -/
def mmaC_fwd (lane : Fin 32) (reg : Fin 4) : Fin 16 × Fin 8 :=
  let g := lane.val / 4
  let t := lane.val % 4
  (⟨g + 8 * (reg.val / 2), by omega⟩, ⟨2 * t + reg.val % 2, by omega⟩)

def mmaC_inv (rn : Fin 16 × Fin 8) : Fin 32 × Fin 4 :=
  let r := rn.1.val
  let n := rn.2.val
  (⟨4 * (r % 8) + n / 2, by omega⟩, ⟨2 * (r / 8) + n % 2, by omega⟩)

/-- Exact Leech24 `32x48 = 3*(32x16)` split with `carry0..3` (`generate_cuda_kernels_v5.py:2080-2112`):
    Maps `(sub : Fin 2, c : Fin 6, j : Fin 4)` to `(ks : Fin 3, kp : Fin 8, h : Fin 2)`. -/
def l24Split_fwd (sub : Fin 2) (c : Fin 6) (j : Fin 4) : Fin 3 × Fin 8 × Fin 2 :=
  if sub.val = 0 then
    if hc : c.val < 4 then
      (⟨0, by omega⟩, ⟨2 * c.val + j.val / 2, by omega⟩, ⟨j.val % 2, by omega⟩)
    else
      -- carry0..3 -> ks = 1, kp = 0..3
      (⟨1, by omega⟩, ⟨2 * (c.val - 4) + j.val / 2, by omega⟩, ⟨j.val % 2, by omega⟩)
  else
    if hc : c.val < 2 then
      (⟨1, by omega⟩, ⟨4 + 2 * c.val + j.val / 2, by omega⟩, ⟨j.val % 2, by omega⟩)
    else
      (⟨2, by omega⟩, ⟨2 * (c.val - 2) + j.val / 2, by omega⟩, ⟨j.val % 2, by omega⟩)

def l24Split_inv (k : Fin 3 × Fin 8 × Fin 2) : Fin 2 × Fin 6 × Fin 4 :=
  let d := 16 * k.1.val + 2 * k.2.1.val + k.2.2.val
  (⟨d / 24, by omega⟩, ⟨(d % 24) / 4, by omega⟩, ⟨d % 4, by omega⟩)

/-- Theorem 9: Exhaustive finite bijections (explicit left & right inverses, 0 drops, 0 collisions)
    for `sm_89` `mma.sync.aligned.m16n8k16` A (`16x16=256`), B (`16x8=128`), C/D (`16x8=128`) tiles,
    plus exact 2x16 warp-row partition and Leech24 `32x48 = 3*(32x16)` `carry0..3` split. -/
theorem mma_m16n8k16_tile_bijection :
    -- A-tile (16x16 = 256)
    (∀ (lane : Fin 32) (reg : Fin 4) (h : Fin 2), mmaA_inv (mmaA_fwd lane reg h) = (lane, reg, h)) ∧
    (∀ (r : Fin 16) (c : Fin 16), let p := mmaA_inv (r, c); mmaA_fwd p.1 p.2.1 p.2.2 = (r, c)) ∧
    -- B-tile (16x8 = 128)
    (∀ (lane : Fin 32) (reg : Fin 2) (h : Fin 2), mmaB_inv (mmaB_fwd lane reg h) = (lane, reg, h)) ∧
    (∀ (k : Fin 16) (n : Fin 8), let p := mmaB_inv (k, n); mmaB_fwd p.1 p.2.1 p.2.2 = (k, n)) ∧
    -- C/D-tile (16x8 = 128)
    (∀ (lane : Fin 32) (reg : Fin 4), mmaC_inv (mmaC_fwd lane reg) = (lane, reg)) ∧
    (∀ (r : Fin 16) (n : Fin 8), let p := mmaC_inv (r, n); mmaC_fwd p.1 p.2 = (r, n)) ∧
    -- Leech24 32x48 = 3 * (32x16) carry0..3 split + exact coordinate preservation
    (∀ (sub : Fin 2) (c : Fin 6) (j : Fin 4),
      let res := l24Split_fwd sub c j
      l24Split_inv res = (sub, c, j) ∧
      16 * res.1.val + 2 * res.2.1.val + res.2.2.val = 24 * sub.val + 4 * c.val + j.val) ∧
    (∀ (ks : Fin 3) (kp : Fin 8) (h : Fin 2),
      let p := l24Split_inv (ks, kp, h)
      l24Split_fwd p.1 p.2.1 p.2.2 = (ks, kp, h)) ∧
    -- Warp 32 rows = 2 * 16 (`mt : Fin 2`)
    (∀ (mt : Fin 2) (r : Fin 16), ((16 * mt.val + r.val) / 16 = mt.val) ∧ ((16 * mt.val + r.val) % 16 = r.val)) := by
  decide

-- ============================================================================
-- 10. SMEM XOR SWIZZLE INVOLUTION & 32/32 BANK-CONFLICT-FREE BIJECTIONS
-- ============================================================================

/-- Exact `s_A[32][8]` XOR swizzle (`generate_cuda_kernels_v5.py:350-352`). -/
def swizA (vec kp : Nat) : Nat :=
  kp ^^^ ((vec &&& 4) ||| (vec >>> 3))

/-- Exact `s_Q[M][8]` XOR swizzle (`generate_cuda_kernels_v5.py:355-357`). -/
def swizQ (m kp : Nat) : Nat :=
  kp ^^^ (m &&& 4)

def bankA_write (kp lane : Nat) : Nat :=
  (lane * 8 + swizA lane kp) % 32

def bankA_read (mt hi side lane : Nat) : Nat :=
  let r := 16 * mt + 8 * hi + lane / 4
  let kp := lane % 4 + 4 * side
  (r * 8 + swizA r kp) % 32

def bankQ_write (wbase lane : Nat) : Nat :=
  let idx := 32 * wbase + lane
  let m := idx / 8
  let kp := idx % 8
  (m * 8 + swizQ m kp) % 32

def bankQ_read (nt side lane : Nat) : Nat :=
  let qm := 8 * nt + lane / 4
  let kp := lane % 4 + 4 * side
  (qm * 8 + swizQ qm kp) % 32

/-- Theorem 10: Exhaustive verification that `swizA` and `swizQ` are range-preserving
    self-inverse bijections (0 address collisions) and hit all 32/32 SMEM banks bijectively
    (0 bank conflicts) across all `s_A` writes, `s_A` MMA reads, `s_Q` slice writes, and `s_Q` MMA reads. -/
theorem smem_xor_swizzle_bank_bijection :
    -- (1) swizA range & involution (0 address collisions on s_A[32][8])
    (∀ (vec : Fin 32) (kp : Fin 8), swizA vec.val kp.val < 8 ∧ swizA vec.val (swizA vec.val kp.val) = kp.val) ∧
    -- (2) s_A write: 32/32 unique banks for every kp ∈ 0..7
    (∀ (kp : Fin 8) (l1 l2 : Fin 32), bankA_write kp.val l1.val = bankA_write kp.val l2.val → l1 = l2) ∧
    -- (3) s_A MMA read: 32/32 unique banks for every (mt, hi, side) ∈ {0,1}^3
    (∀ (mt hi side : Fin 2) (l1 l2 : Fin 32),
      bankA_read mt.val hi.val side.val l1.val = bankA_read mt.val hi.val side.val l2.val → l1 = l2) ∧
    -- (4) swizQ range & involution (0 address collisions on s_Q[M][8], M ≤ 64)
    (∀ (m : Fin 64) (kp : Fin 8), swizQ m.val kp.val < 8 ∧ swizQ m.val (swizQ m.val kp.val) = kp.val) ∧
    -- (5) s_Q linear slice write: 32/32 unique banks for every warp-slice wbase ∈ 0..15
    (∀ (wbase : Fin 16) (l1 l2 : Fin 32), bankQ_write wbase.val l1.val = bankQ_write wbase.val l2.val → l1 = l2) ∧
    -- (6) s_Q MMA read: 32/32 unique banks for every nt ∈ 0..7, side ∈ 0..1
    (∀ (nt : Fin 8) (side : Fin 2) (l1 l2 : Fin 32),
      bankQ_read nt.val side.val l1.val = bankQ_read nt.val side.val l2.val → l1 = l2) := by
  decide

-- ============================================================================
-- 11. E8 & BW16 MUL-FREE LINEAR METRIC IDENTITY (`q_e8_residual_v5` / `bw16_q_ht_v5`)
-- ============================================================================

def absInt (x : Int) : Int :=
  if x < 0 then -x else x

def halfShiftRes (F d0 : Int) : Int :=
  if d0 < 0 then d0 + F else d0 - F

def flipRes (step d : Int) : Int :=
  if d ≥ 0 then d - step else d + step

private theorem sq_expand (x : Int) : x ^ 2 = x * x := by
  simp [Int.pow_succ]

private theorem halfShift_abs_and_diff {F d0 : Int} (hd : absInt d0 ≤ F) :
    absInt (halfShiftRes F d0) = F - absInt d0 ∧
    (halfShiftRes F d0) ^ 2 - d0 ^ 2 = F ^ 2 - 2 * F * absInt d0 := by
  unfold absInt halfShiftRes at *
  split at hd
  · rename_i hneg
    have hge : ¬ (d0 + F < 0) := by omega
    simp only [hneg, hge, ↓reduceIte, sq_expand]
    constructor
    · omega
    · rw [Int.add_mul, Int.mul_add, Int.mul_add]
      have hcomm : d0 * F = F * d0 := Int.mul_comm d0 F
      have hmulneg : 2 * F * -d0 = -(2 * (F * d0)) := by
        rw [Int.mul_neg, Int.mul_assoc]
      rw [hcomm, hmulneg]
      omega
  · rename_i hnn
    simp only [hnn, ↓reduceIte, sq_expand]
    by_cases hlt : d0 - F < 0
    · simp only [hlt, ↓reduceIte]
      constructor
      · omega
      · rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
        have hcomm : d0 * F = F * d0 := Int.mul_comm d0 F
        have hassoc : 2 * F * d0 = 2 * (F * d0) := Int.mul_assoc 2 F d0
        rw [hcomm, hassoc]
        omega
    · have hdF : d0 = F := by omega
      simp only [hlt, ↓reduceIte]
      rw [hdF]
      have hassoc : 2 * F * F = 2 * (F * F) := Int.mul_assoc 2 F F
      constructor
      · omega
      · rw [Int.sub_self, Int.zero_mul, hassoc]; omega

private theorem flipDelta_exact (step d : Int) :
    (flipRes step d) ^ 2 - d ^ 2 = (step - 2 * absInt d) * step := by
  unfold flipRes absInt
  simp only [sq_expand]
  by_cases hneg : d < 0
  · have hnge : ¬ (d ≥ 0) := by omega
    simp only [hneg, hnge, ↓reduceIte]
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.sub_mul]
    have h1 : d * step = step * d := Int.mul_comm d step
    have h2 : 2 * -d * step = -(2 * (step * d)) := by
      rw [Int.mul_neg, Int.neg_mul, Int.mul_assoc, Int.mul_comm d step]
    rw [h1, h2]
    omega
  · have hge : d ≥ 0 := by omega
    simp only [hneg, hge, ↓reduceIte]
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.sub_mul]
    have h1 : d * step = step * d := Int.mul_comm d step
    have h2 : 2 * d * step = 2 * (step * d) := by
      rw [Int.mul_assoc, Int.mul_comm d step]
    rw [h1, h2]
    omega

private theorem sumFin8_const (c : Int) : sumFin 8 (fun _ => c) = 8 * c := by
  dsimp [sumFin]; omega

private theorem mul_pos_lt_iff {a b c : Int} (ha : 0 < a) : a * b < a * c ↔ b < c := by
  constructor
  · intro h
    by_cases hlt : b < c
    · exact hlt
    · have hge : c ≤ b := by omega
      have hmul : a * c ≤ a * b := Int.mul_le_mul_of_nonneg_left hge (by omega)
      omega
  · intro h
    have hpos : 0 < c - b := by omega
    have hmul : 0 < a * (c - b) := Int.mul_pos ha hpos
    rw [Int.mul_sub] at hmul
    omega

private theorem mul_pos_le_iff {a b c : Int} (ha : 0 < a) : a * b ≤ a * c ↔ b ≤ c := by
  constructor
  · intro h
    by_cases hle : b ≤ c
    · exact hle
    · have hgt : c < b := by omega
      have hmul : a * c < a * b := (mul_pos_lt_iff ha).mpr hgt
      omega
  · intro h
    exact Int.mul_le_mul_of_nonneg_left h (by omega)

/-- Theorem 11: Universal zero-multiply linear metric identity for E8 & BW16 (GPU V5 & CPU V4):
    1. Half-shift `d1 = d0 ± F` satisfies `|d1| = F - |d0|` and `d1^2 - d0^2 = F^2 - 2*F*|d0|`.
    2. Parity flip `d' = d ∓ 2F` satisfies `(d')^2 - d^2 = (STEP - 2*|d|)*STEP` and preserves exact
       quadratic ordering (`flipDelta da ≤ flipDelta db ↔ |db| ≤ |da|`).
    3. Full 8-coord E8 zero-multiply formula: `dist1 - dist0 = 2*F * (rhs - lhs)` and
       `dist1 < dist0 ↔ lhs > rhs` (exact selection with ZERO multiplications!). -/
theorem e8_bw16_mul_free_linear_metric_exact
    (F : Int) (hF : 0 < F)
    (d0 : Fin 8 → Int) (hd0 : ∀ i, absInt (d0 i) ≤ F)
    (da db : Int)
    (par0 par1 : Bool) (j0 j1 : Fin 8) :
    let step := 2 * F
    -- (1) Single-coordinate linear half-shift identity (E8 & BW16)
    (∀ i, absInt (halfShiftRes F (d0 i)) = F - absInt (d0 i) ∧
          (halfShiftRes F (d0 i)) ^ 2 - (d0 i) ^ 2 = F ^ 2 - 2 * F * absInt (d0 i)) ∧
    -- (2) Parity-flip delta identity & exact ordering preservation
    ((flipRes step da) ^ 2 - da ^ 2 = (step - 2 * absInt da) * step) ∧
    (((flipRes step da) ^ 2 - da ^ 2 ≤ (flipRes step db) ^ 2 - db ^ 2) ↔
      absInt db ≤ absInt da) ∧
    -- (3) Exact 8-coord E8 zero-multiply selection (`q_e8_residual_v5` / `q_e8_res_v4`)
    (let sum0 := sumFin 8 (fun i => (d0 i) ^ 2)
     let sum1 := sumFin 8 (fun i => (halfShiftRes F (d0 i)) ^ 2)
     let sum_ad := sumFin 8 (fun i => absInt (d0 i))
     let dist0 := sum0 + if par0 then (flipRes step (d0 j0)) ^ 2 - (d0 j0) ^ 2 else 0
     let dist1 := sum1 + if par1 then (flipRes step (halfShiftRes F (d0 j1))) ^ 2 -
                                      (halfShiftRes F (d0 j1)) ^ 2 else 0
     let lhs := sum_ad + if par0 then 2 * (F - absInt (d0 j0)) else 0
     let rhs := 4 * F + if par1 then 2 * absInt (d0 j1) else 0
     dist1 - dist0 = 2 * F * (rhs - lhs) ∧ (dist1 < dist0 ↔ lhs > rhs)) := by
  have hstep : 0 < 2 * F := by omega
  refine ⟨fun i => halfShift_abs_and_diff (hd0 i),
          flipDelta_exact (2 * F) da,
          ?_,
          ?_⟩
  · rw [flipDelta_exact (2 * F) da, flipDelta_exact (2 * F) db,
        Int.mul_comm _ (2 * F), Int.mul_comm _ (2 * F), mul_pos_le_iff hstep]
    exact ⟨by omega, by omega⟩
  · dsimp only
    have hsum_diff :
        sumFin 8 (fun i => (halfShiftRes F (d0 i)) ^ 2) - sumFin 8 (fun i => (d0 i) ^ 2) =
        2 * F * (4 * F - sumFin 8 (fun i => absInt (d0 i))) := by
      rw [← sumFin_sub]
      have hcongr :
          sumFin 8 (fun i => (halfShiftRes F (d0 i)) ^ 2 - (d0 i) ^ 2) =
          sumFin 8 (fun i => F ^ 2 - 2 * F * absInt (d0 i)) :=
        sumFin_congr (fun i => (halfShift_abs_and_diff (hd0 i)).2)
      rw [hcongr, sumFin_sub, sumFin8_const, sumFin_mul_left, sq_expand, Int.mul_sub]
      have h8 : 8 * (F * F) = 2 * F * (4 * F) := by
        rw [Int.mul_assoc 2 F (4 * F), Int.mul_comm F (4 * F), Int.mul_assoc 4 F F, ← Int.mul_assoc 2 4 (F * F)]
        rfl
      rw [h8]
    have hflip0 : (flipRes (2 * F) (d0 j0)) ^ 2 - (d0 j0) ^ 2 =
        2 * F * (2 * (F - absInt (d0 j0))) := by
      rw [flipDelta_exact (2 * F) (d0 j0), Int.mul_comm _ (2 * F)]
      congr 1; omega
    have hflip1 : (flipRes (2 * F) (halfShiftRes F (d0 j1))) ^ 2 -
        (halfShiftRes F (d0 j1)) ^ 2 = 2 * F * (2 * absInt (d0 j1)) := by
      rw [flipDelta_exact (2 * F) (halfShiftRes F (d0 j1)), (halfShift_abs_and_diff (hd0 j1)).1, Int.mul_comm _ (2 * F)]
      congr 1; omega
    have hdiff :
        (sumFin 8 (fun i => (halfShiftRes F (d0 i)) ^ 2) +
          if par1 then (flipRes (2 * F) (halfShiftRes F (d0 j1))) ^ 2 -
                       (halfShiftRes F (d0 j1)) ^ 2 else 0) -
        (sumFin 8 (fun i => (d0 i) ^ 2) +
          if par0 then (flipRes (2 * F) (d0 j0)) ^ 2 - (d0 j0) ^ 2 else 0) =
        2 * F * ((4 * F + if par1 then 2 * absInt (d0 j1) else 0) -
                 (sumFin 8 (fun i => absInt (d0 i)) + if par0 then 2 * (F - absInt (d0 j0)) else 0)) := by
      rw [hflip0, hflip1]
      cases par0 <;> cases par1
      · simp only [Bool.false_eq_true, ↓reduceIte, Int.add_zero]; exact hsum_diff
      · simp only [Bool.false_eq_true, ↓reduceIte, Int.add_zero]
        have : 2 * F * (4 * F + 2 * absInt (d0 j1) - sumFin 8 (fun i => absInt (d0 i))) =
            2 * F * (4 * F - sumFin 8 (fun i => absInt (d0 i))) + 2 * F * (2 * absInt (d0 j1)) := by
          rw [← Int.mul_add]; congr 1; omega
        rw [this, ← hsum_diff]; omega
      · simp only [Bool.false_eq_true, ↓reduceIte, Int.add_zero]
        have : 2 * F * (4 * F - (sumFin 8 (fun i => absInt (d0 i)) + 2 * (F - absInt (d0 j0)))) =
            2 * F * (4 * F - sumFin 8 (fun i => absInt (d0 i))) - 2 * F * (2 * (F - absInt (d0 j0))) := by
          rw [← Int.mul_sub]; congr 1; omega
        rw [this, ← hsum_diff]; omega
      · simp only [↓reduceIte]
        have : 2 * F * ((4 * F + 2 * absInt (d0 j1)) -
            (sumFin 8 (fun i => absInt (d0 i)) + 2 * (F - absInt (d0 j0)))) =
            2 * F * (4 * F - sumFin 8 (fun i => absInt (d0 i))) +
            2 * F * (2 * absInt (d0 j1)) - 2 * F * (2 * (F - absInt (d0 j0))) := by
          rw [← Int.mul_add, ← Int.mul_sub]; congr 1; omega
        rw [this, ← hsum_diff]; omega
    refine ⟨hdiff, ?_⟩
    have hlt_iff :
        (sumFin 8 (fun i => (halfShiftRes F (d0 i)) ^ 2) +
          if par1 then (flipRes (2 * F) (halfShiftRes F (d0 j1))) ^ 2 -
                       (halfShiftRes F (d0 j1)) ^ 2 else 0) <
        (sumFin 8 (fun i => (d0 i) ^ 2) +
          if par0 then (flipRes (2 * F) (d0 j0)) ^ 2 - (d0 j0) ^ 2 else 0) ↔
        2 * F * ((4 * F + if par1 then 2 * absInt (d0 j1) else 0) -
                 (sumFin 8 (fun i => absInt (d0 i)) + if par0 then 2 * (F - absInt (d0 j0)) else 0)) <
        2 * F * 0 := by
      rw [← hdiff, Int.mul_zero]
      exact ⟨by omega, by omega⟩
    rw [hlt_iff, mul_pos_lt_iff hstep]
    exact ⟨by omega, by omega⟩

-- ============================================================================
-- 12. CPU V4 A* BEST-FIRST LOWER-BOUND ADMISSIBILITY & TERMINATION OPTIMALITY
-- ============================================================================

def sum6Nat (f : Fin 6 → Nat) : Nat :=
  f ⟨0, by omega⟩ + f ⟨1, by omega⟩ + f ⟨2, by omega⟩ +
  f ⟨3, by omega⟩ + f ⟨4, by omega⟩ + f ⟨5, by omega⟩

def min6Nat (f : Fin 6 → Nat) : Nat :=
  min (min (min (f ⟨0, by omega⟩) (f ⟨1, by omega⟩))
           (min (f ⟨2, by omega⟩) (f ⟨3, by omega⟩)))
      (min (f ⟨4, by omega⟩) (f ⟨5, by omega⟩))

def xor6Bool (v : Fin 6 → Bool) : Bool :=
  xor (xor (xor (xor (xor (v ⟨0, by omega⟩) (v ⟨1, by omega⟩))
                     (v ⟨2, by omega⟩)) (v ⟨3, by omega⟩))
           (v ⟨4, by omega⟩)) (v ⟨5, by omega⟩)

def colCu (b0 b1 : Fin 6 → Nat) (c : Fin 6) : Nat :=
  min (b0 c) (b1 c)

def colCb (b0 b1 : Fin 6 → Nat) (c : Fin 6) : Bool :=
  decide (b1 c < b0 c)

def colTpen (b0 b1 : Fin 6 → Nat) (c : Fin 6) : Nat :=
  max (b0 c) (b1 c) - min (b0 c) (b1 c)

/-- Exact A* lower bound computed in `q_leech24_horiz_u16_from_hm`
    (`lattice_avx512_bench_v4.cpp:1000-1022`). -/
def astarLB (b0 b1 : Fin 6 → Nat) (p : Bool) : Nat :=
  sum6Nat (colCu b0 b1) + if xor6Bool (colCb b0 b1) ≠ p then min6Nat (colTpen b0 b1) else 0

/-- Exact 6-column cost of a valid assignment `(tb, zf)` (`l24_eval_cw_xmm`). -/
def exactColCost (b0 b1 md0 md1 : Fin 6 → Nat) (tb zf : Fin 6 → Bool) : Nat :=
  sum6Nat (fun c => (if tb c then b1 c else b0 c) +
                    (if zf c then (if tb c then md1 c else md0 c) else 0))

private theorem col_ge_cu (b0 b1 md0 md1 : Fin 6 → Nat) (tb zf : Fin 6 → Bool) (c : Fin 6) :
    colCu b0 b1 c ≤ (if tb c then b1 c else b0 c) +
                    (if zf c then (if tb c then md1 c else md0 c) else 0) := by
  unfold colCu
  cases tb c <;> cases zf c <;> simp only [↓reduceIte, Bool.false_eq_true] <;> omega

private theorem col_mismatch_ge_cu_add_tpen (b0 b1 md0 md1 : Fin 6 → Nat) (tb zf : Fin 6 → Bool)
    (c : Fin 6) (hne : tb c ≠ colCb b0 b1 c) :
    colCu b0 b1 c + colTpen b0 b1 c ≤
      (if tb c then b1 c else b0 c) +
      (if zf c then (if tb c then md1 c else md0 c) else 0) := by
  unfold colCu colTpen colCb at *
  by_cases hlt : b1 c < b0 c
  · simp only [hlt, decide_true] at hne
    cases htb : tb c
    · cases zf c <;> simp only [↓reduceIte, Bool.false_eq_true] <;> omega
    · exact absurd htb hne
  · simp only [hlt, decide_false] at hne
    cases htb : tb c
    · exact absurd htb hne
    · cases zf c <;> simp only [↓reduceIte, Bool.false_eq_true] <;> omega

/-- Theorem 12: Strict admissibility of the CPU V4 `L24_Horiz_U16_GFNI` A* lower bound
    (`astarLB <= exactColCost` for every valid top-bit parity assignment) AND global-minimum
    optimality of both `cur_lb >= best_valid` and `fast_exit` (`cost cand == cur_lb`) termination. -/
theorem cpu_v4_astar_lower_bound_admissible
    (b0 b1 md0 md1 : Fin 6 → Nat) (p : Bool) (tb zf : Fin 6 → Bool)
    (hpar : xor6Bool tb = p)
    -- Generic finite A* candidate space `Fin N` (e.g. `N = 256` sectors x codewords)
    (N : Nat) (lb cost : Fin N → Nat) (visited : Fin N → Bool)
    (best_valid cur_lb : Nat) (cand : Fin N)
    (hadm : ∀ x, lb x ≤ cost x)
    (hvis : ∀ x, visited x = true → best_valid ≤ cost x)
    (hunv : ∀ x, visited x = false → cur_lb ≤ lb x) :
    -- (1) Strict lower-bound admissibility
    astarLB b0 b1 p ≤ exactColCost b0 b1 md0 md1 tb zf ∧
    -- (2) Standard A* termination (`cur_lb >= best_valid`) returns a global minimum
    (best_valid ≤ cur_lb → ∀ x : Fin N, best_valid ≤ cost x) ∧
    -- (3) Fast-exit termination (`exact_cost cand = cur_lb <= best_valid`) returns a global minimum
    (cost cand = cur_lb → cur_lb ≤ best_valid → ∀ x : Fin N, cost cand ≤ cost x) := by
  refine ⟨?_, ?_, ?_⟩
  · unfold astarLB exactColCost sum6Nat min6Nat
    dsimp only
    have g0 := col_ge_cu b0 b1 md0 md1 tb zf ⟨0, by omega⟩
    have g1 := col_ge_cu b0 b1 md0 md1 tb zf ⟨1, by omega⟩
    have g2 := col_ge_cu b0 b1 md0 md1 tb zf ⟨2, by omega⟩
    have g3 := col_ge_cu b0 b1 md0 md1 tb zf ⟨3, by omega⟩
    have g4 := col_ge_cu b0 b1 md0 md1 tb zf ⟨4, by omega⟩
    have g5 := col_ge_cu b0 b1 md0 md1 tb zf ⟨5, by omega⟩
    split
    · rename_i hneed
      by_cases h0 : tb ⟨0, by omega⟩ ≠ colCb b0 b1 ⟨0, by omega⟩
      · have m0 := col_mismatch_ge_cu_add_tpen b0 b1 md0 md1 tb zf ⟨0, by omega⟩ h0; omega
      · by_cases h1 : tb ⟨1, by omega⟩ ≠ colCb b0 b1 ⟨1, by omega⟩
        · have m1 := col_mismatch_ge_cu_add_tpen b0 b1 md0 md1 tb zf ⟨1, by omega⟩ h1; omega
        · by_cases h2 : tb ⟨2, by omega⟩ ≠ colCb b0 b1 ⟨2, by omega⟩
          · have m2 := col_mismatch_ge_cu_add_tpen b0 b1 md0 md1 tb zf ⟨2, by omega⟩ h2; omega
          · by_cases h3 : tb ⟨3, by omega⟩ ≠ colCb b0 b1 ⟨3, by omega⟩
            · have m3 := col_mismatch_ge_cu_add_tpen b0 b1 md0 md1 tb zf ⟨3, by omega⟩ h3; omega
            · by_cases h4 : tb ⟨4, by omega⟩ ≠ colCb b0 b1 ⟨4, by omega⟩
              · have m4 := col_mismatch_ge_cu_add_tpen b0 b1 md0 md1 tb zf ⟨4, by omega⟩ h4; omega
              · by_cases h5 : tb ⟨5, by omega⟩ ≠ colCb b0 b1 ⟨5, by omega⟩
                · have m5 := col_mismatch_ge_cu_add_tpen b0 b1 md0 md1 tb zf ⟨5, by omega⟩ h5; omega
                · exfalso
                  have e0 : tb ⟨0, by omega⟩ = colCb b0 b1 ⟨0, by omega⟩ := by
                    cases hb : tb ⟨0, by omega⟩ <;> cases hc : colCb b0 b1 ⟨0, by omega⟩ <;> simp_all
                  have e1 : tb ⟨1, by omega⟩ = colCb b0 b1 ⟨1, by omega⟩ := by
                    cases hb : tb ⟨1, by omega⟩ <;> cases hc : colCb b0 b1 ⟨1, by omega⟩ <;> simp_all
                  have e2 : tb ⟨2, by omega⟩ = colCb b0 b1 ⟨2, by omega⟩ := by
                    cases hb : tb ⟨2, by omega⟩ <;> cases hc : colCb b0 b1 ⟨2, by omega⟩ <;> simp_all
                  have e3 : tb ⟨3, by omega⟩ = colCb b0 b1 ⟨3, by omega⟩ := by
                    cases hb : tb ⟨3, by omega⟩ <;> cases hc : colCb b0 b1 ⟨3, by omega⟩ <;> simp_all
                  have e4 : tb ⟨4, by omega⟩ = colCb b0 b1 ⟨4, by omega⟩ := by
                    cases hb : tb ⟨4, by omega⟩ <;> cases hc : colCb b0 b1 ⟨4, by omega⟩ <;> simp_all
                  have e5 : tb ⟨5, by omega⟩ = colCb b0 b1 ⟨5, by omega⟩ := by
                    cases hb : tb ⟨5, by omega⟩ <;> cases hc : colCb b0 b1 ⟨5, by omega⟩ <;> simp_all
                  unfold xor6Bool at hpar hneed
                  rw [e0, e1, e2, e3, e4, e5] at hpar
                  exact hneed hpar
    · omega
  · intro hstop x
    cases hv : visited x
    · exact Nat.le_trans hstop (Nat.le_trans (hunv x hv) (hadm x))
    · exact hvis x hv
  · intro hcand hle x
    rw [hcand]
    cases hv : visited x
    · exact Nat.le_trans (hunv x hv) (hadm x)
    · exact Nat.le_trans hle (hvis x hv)

-- ============================================================================
-- 13. CPU V4 `vpternlogd` (`0x96`) + GFNI `L24_GFNI_M0/M1/M2` HEXACODE PARITY
-- ============================================================================

def ternlogBit (imm8 : Nat) (a b c : Bool) : Bool :=
  let idx := (if a then 4 else 0) + (if b then 2 else 0) + (if c then 1 else 0)
  ((imm8 >>> idx) &&& 1) == 1

def parity8Bit (x : Nat) : Bool :=
  xor (xor (xor (xor (xor (xor (xor (x.testBit 0) (x.testBit 1))
                               (x.testBit 2)) (x.testBit 3))
                     (x.testBit 4)) (x.testBit 5))
           (x.testBit 6)) (x.testBit 7)

/-- Intel `VGF2P8AFFINEQB(x_byte, qword, imm8)` output bit `bit ∈ 0..7`:
    row `7 - bit` of `qword` dotted over GF(2) with `x_byte`, XORed with bit `bit` of `imm8`. -/
def gf2p8affineOutBit (xByte qword imm8 bit : Nat) : Bool :=
  let row := (qword >>> (8 * (7 - bit))) &&& 0xFF
  xor (parity8Bit (row &&& xByte)) (imm8.testBit bit)

/-- Exact `L24_GFNI_M0/M1/M2` tables from `lattice_avx512_v4_unrolled.hpp:213-226`. -/
def L24_GFNI_M0 : List Nat := [
  0x1111111182828282, 0x2424242448484848, 0x2121212142424242, 0x1414141488888888,
  0x4141414122222222, 0x8484848418181818, 0x8181818112121212, 0x4444444428282828
]

def L24_GFNI_M1 : List Nat := [
  0x1142842811428428, 0x1142842811428428, 0x4112248841122488, 0x4112248841122488,
  0x8122144881221448, 0x8122144881221448, 0x2182441821824418, 0x2182441821824418
]

def L24_GFNI_M2 : List Nat := [
  0x1124488282482411, 0x2411824848821124, 0x4288142121148842, 0x8842211414214288,
  0x8441221818224184, 0x4184182222188441, 0x2812814444811228, 0x1228448181442812
]

/-- Exact `H6_WORDS_PK` table from `lattice_avx512_v4_unrolled.hpp:195-200`. -/
def H6_WORDS_PK : List Nat := [
  0x0000, 0x0690, 0x0BE0, 0x0D70, 0x0D0D, 0x0B9D, 0x06ED, 0x007D,
  0x0606, 0x0096, 0x0DE6, 0x0B76, 0x0B0B, 0x0D9B, 0x00EB, 0x067B,
  0x0984, 0x0F14, 0x0264, 0x04F4, 0x0489, 0x0219, 0x0F69, 0x09F9,
  0x0F82, 0x0912, 0x0462, 0x02F2, 0x028F, 0x041F, 0x096F, 0x0FFF,
  0x0EC8, 0x0858, 0x0528, 0x03B8, 0x03C5, 0x0555, 0x0825, 0x0EB5,
  0x08CE, 0x0E5E, 0x032E, 0x05BE, 0x05C3, 0x0353, 0x0E23, 0x08B3,
  0x074C, 0x01DC, 0x0CAC, 0x0A3C, 0x0A41, 0x0CD1, 0x01A1, 0x0731,
  0x014A, 0x07DA, 0x0AAA, 0x0C3A, 0x0C47, 0x0AD7, 0x07A7, 0x0137
]

def h6Sym (wi : Fin 64) (c : Fin 6) : Fin 4 :=
  ⟨((H6_WORDS_PK.getD wi.val 0) >>> (2 * c.val)) % 4, by omega⟩

/-- Diagonal `vDiag = 0x8040201008040201` used by `_mm512_test_epi8_mask` (`vptestmb`). -/
def VDIAG_QWORD : Nat := 0x8040201008040201

/-- Exact model of `l24_gfni_need64` (`lattice_avx512_bench_v4.cpp:838-848`) at output bit `wi`. -/
def gfniNeed64Bit (tb24 : Nat) (p : Bool) (wi : Fin 64) : Bool :=
  let q := wi.val / 8
  let b := wi.val % 8
  let b0 := tb24 &&& 0xFF
  let b1 := (tb24 >>> 8) &&& 0xFF
  let b2 := (tb24 >>> 16) &&& 0xFF
  let imm2 := if p then 0xFF else 0x00
  let diagByte := (VDIAG_QWORD >>> (8 * b)) &&& 0xFF
  -- Byte `b` of `tp` tested against `diagByte = 1 << b` selects bit `b` of `tp[q][b]`!
  let t0 := gf2p8affineOutBit b0 (L24_GFNI_M0.getD q 0) 0 b
  let t1 := gf2p8affineOutBit b1 (L24_GFNI_M1.getD q 0) 0 b
  let t2 := gf2p8affineOutBit b2 (L24_GFNI_M2.getD q 0) imm2 b
  let tp_b := ternlogBit 0x96 t0 t1 t2
  diagByte.testBit b && tp_b

/-- Reference 6-column Hexacode top-bit parity mismatch `p ^ tb[0,w0] ^ ... ^ tb[5,w5]`. -/
def hexacodeNeedRef (tb24 : Nat) (p : Bool) (wi : Fin 64) : Bool :=
  xor (xor (xor (xor (xor (xor p
    (tb24.testBit (0 + (h6Sym wi ⟨0, by omega⟩).val)))
    (tb24.testBit (4 + (h6Sym wi ⟨1, by omega⟩).val)))
    (tb24.testBit (8 + (h6Sym wi ⟨2, by omega⟩).val)))
    (tb24.testBit (12 + (h6Sym wi ⟨3, by omega⟩).val)))
    (tb24.testBit (16 + (h6Sym wi ⟨4, by omega⟩).val)))
    (tb24.testBit (20 + (h6Sym wi ⟨5, by omega⟩).val))

private theorem ternlog_0x96_bool (a b c : Bool) :
    ternlogBit 0x96 a b c = xor (xor a b) c := by
  cases a <;> cases b <;> cases c <;> decide

private theorem gfni_rows_match_h6 :
    ∀ wi : Fin 64,
      let q := wi.val / 8
      let b := wi.val % 8
      let w0 := (h6Sym wi ⟨0, by omega⟩).val
      let w1 := (h6Sym wi ⟨1, by omega⟩).val
      let w2 := (h6Sym wi ⟨2, by omega⟩).val
      let w3 := (h6Sym wi ⟨3, by omega⟩).val
      let w4 := (h6Sym wi ⟨4, by omega⟩).val
      let w5 := (h6Sym wi ⟨5, by omega⟩).val
      (((L24_GFNI_M0.getD q 0) >>> (8 * (7 - b))) &&& 0xFF = ((1 <<< w0) ||| (1 <<< (4 + w1)))) ∧
      (((L24_GFNI_M1.getD q 0) >>> (8 * (7 - b))) &&& 0xFF = ((1 <<< w2) ||| (1 <<< (4 + w3)))) ∧
      (((L24_GFNI_M2.getD q 0) >>> (8 * (7 - b))) &&& 0xFF = ((1 <<< w4) ||| (1 <<< (4 + w5)))) ∧
      (((VDIAG_QWORD >>> (8 * b)) &&& 0xFF) = 1 <<< b) := by
  decide

private theorem testBit_two_hot :
    ∀ (a b : Fin 4) (k : Fin 8),
      (((1 <<< a.val) ||| (1 <<< (4 + b.val))).testBit k.val) =
        (decide (k.val = a.val) || decide (k.val = 4 + b.val)) := by
  decide

private theorem parity8_two_hot (s0 s1 : Fin 4) (x : Nat) :
    parity8Bit ((((1 <<< s0.val) ||| (1 <<< (4 + s1.val)))) &&& x) =
      xor (x.testBit s0.val) (x.testBit (4 + s1.val)) := by
  unfold parity8Bit
  simp only [Nat.testBit_and]
  have h0 := testBit_two_hot s0 s1 ⟨0, by omega⟩
  have h1 := testBit_two_hot s0 s1 ⟨1, by omega⟩
  have h2 := testBit_two_hot s0 s1 ⟨2, by omega⟩
  have h3 := testBit_two_hot s0 s1 ⟨3, by omega⟩
  have h4 := testBit_two_hot s0 s1 ⟨4, by omega⟩
  have h5 := testBit_two_hot s0 s1 ⟨5, by omega⟩
  have h6 := testBit_two_hot s0 s1 ⟨6, by omega⟩
  have h7 := testBit_two_hot s0 s1 ⟨7, by omega⟩
  dsimp only at h0 h1 h2 h3 h4 h5 h6 h7
  rw [h0, h1, h2, h3, h4, h5, h6, h7]
  rcases s0 with ⟨a, ha⟩; rcases s1 with ⟨b, hb⟩
  dsimp only
  match a, ha, b, hb with
  | 0, _, 0, _ | 0, _, 1, _ | 0, _, 2, _ | 0, _, 3, _
  | 1, _, 0, _ | 1, _, 1, _ | 1, _, 2, _ | 1, _, 3, _
  | 2, _, 0, _ | 2, _, 1, _ | 2, _, 2, _ | 2, _, 3, _
  | 3, _, 0, _ | 3, _, 1, _ | 3, _, 2, _ | 3, _, 3, _ =>
    simp
  | n + 4, h, _, _ => exact absurd h (by omega)
  | _, _, n + 4, h => exact absurd h (by omega)

private theorem testBit_byte_slice (tb24 shift : Nat) (k : Nat) (hk : k < 8) :
    (((tb24 >>> shift) &&& 0xFF).testBit k) = tb24.testBit (shift + k) := by
  rw [Nat.testBit_and, Nat.testBit_shiftRight]
  have hff : (0xFF : Nat).testBit k = true := by
    match k, hk with
    | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _ => decide
    | n + 8, h => exact absurd h (by omega)
  rw [hff, Bool.and_true]

private theorem testBit_imm2 (p : Bool) (b : Nat) (hb : b < 8) :
    (if p then 0xFF else 0x00).testBit b = p := by
  cases p
  · simp [Nat.zero_testBit]
  · match b, hb with
    | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _ => decide
    | n + 8, h => exact absurd h (by omega)

/-- Theorem 13: Universal exactness of CPU V4's `_mm512_ternarylogic_epi32(..., 0x96)` 3-way XOR
    AND `l24_gfni_need64` (3x `vgf2p8affineqb` with exact `L24_GFNI_M0/M1/M2` + `vpternlogd 0x96`
    + `vptestmb 0x8040201008040201`) across ALL `2^24` `tb24` vectors, both parities `p`, and all 64 `H6` words! -/
theorem cpu_v4_vpternlogd_parity_exact
    (x y z : Nat) (i : Nat) (tb24 : Nat) (p : Bool) (wi : Fin 64) :
    -- (1) Bitwise `vpternlogd(..., 0x96)` = exact 3-way XOR
    (ternlogBit 0x96 (x.testBit i) (y.testBit i) (z.testBit i) = (x ^^^ y ^^^ z).testBit i) ∧
    -- (2) Exact GFNI + vpternlogd + vptestmb Hexacode parity over ALL `tb24`, `p`, `wi`
    (gfniNeed64Bit tb24 p wi = hexacodeNeedRef tb24 p wi) := by
  constructor
  · rw [ternlog_0x96_bool, Nat.testBit_xor, Nat.testBit_xor]
  · unfold gfniNeed64Bit gf2p8affineOutBit hexacodeNeedRef
    dsimp only
    have ⟨hr0, hr1, hr2, hdiag⟩ := gfni_rows_match_h6 wi
    rw [hr0, hr1, hr2, hdiag]
    have hdiag_t : ((1 <<< (wi.val % 8))).testBit (wi.val % 8) = true := by
      simp [Nat.testBit_shiftLeft]
    rw [hdiag_t, Bool.true_and, ternlog_0x96_bool]
    rw [parity8_two_hot, parity8_two_hot, parity8_two_hot]
    have hb : wi.val % 8 < 8 := by omega
    rw [testBit_imm2 p (wi.val % 8) hb]
    simp only [Nat.zero_testBit, Bool.xor_false]
    have hs0 : (h6Sym wi ⟨0, by omega⟩).val < 8 := by have := (h6Sym wi ⟨0, by omega⟩).isLt; omega
    have hs1 : 4 + (h6Sym wi ⟨1, by omega⟩).val < 8 := by have := (h6Sym wi ⟨1, by omega⟩).isLt; omega
    have hs2 : (h6Sym wi ⟨2, by omega⟩).val < 8 := by have := (h6Sym wi ⟨2, by omega⟩).isLt; omega
    have hs3 : 4 + (h6Sym wi ⟨3, by omega⟩).val < 8 := by have := (h6Sym wi ⟨3, by omega⟩).isLt; omega
    have hs4 : (h6Sym wi ⟨4, by omega⟩).val < 8 := by have := (h6Sym wi ⟨4, by omega⟩).isLt; omega
    have hs5 : 4 + (h6Sym wi ⟨5, by omega⟩).val < 8 := by have := (h6Sym wi ⟨5, by omega⟩).isLt; omega
    have hb0 : tb24 &&& 0xFF = (tb24 >>> 0) &&& 0xFF := by simp
    rw [hb0]
    rw [testBit_byte_slice tb24 0 _ hs0, testBit_byte_slice tb24 0 _ hs1,
        testBit_byte_slice tb24 8 _ hs2, testBit_byte_slice tb24 8 _ hs3,
        testBit_byte_slice tb24 16 _ hs4, testBit_byte_slice tb24 16 _ hs5]
    have ha1 : 0 + (4 + (h6Sym wi ⟨1, by omega⟩).val) = 4 + (h6Sym wi ⟨1, by omega⟩).val := by omega
    have ha2 : 8 + (4 + (h6Sym wi ⟨3, by omega⟩).val) = 12 + (h6Sym wi ⟨3, by omega⟩).val := by omega
    have ha3 : 16 + (4 + (h6Sym wi ⟨5, by omega⟩).val) = 20 + (h6Sym wi ⟨5, by omega⟩).val := by omega
    rw [ha1, ha2, ha3]
    generalize tb24.testBit (0 + (h6Sym wi ⟨0, by omega⟩).val) = v0
    generalize tb24.testBit (4 + (h6Sym wi ⟨1, by omega⟩).val) = v1
    generalize tb24.testBit (8 + (h6Sym wi ⟨2, by omega⟩).val) = v2
    generalize tb24.testBit (12 + (h6Sym wi ⟨3, by omega⟩).val) = v3
    generalize tb24.testBit (16 + (h6Sym wi ⟨4, by omega⟩).val) = v4
    generalize tb24.testBit (20 + (h6Sym wi ⟨5, by omega⟩).val) = v5
    cases p <;> cases v0 <;> cases v1 <;> cases v2 <;> cases v3 <;> cases v4 <;> cases v5 <;> rfl

-- ============================================================================
-- 14. CPU V4 MOG COMPLEMENT DIFF (`L24_SHUF_P0_A/B`, `m_lane0 = 0x11111111`, `H6_MOG_MASK24`)
-- ============================================================================

def H6_MOG_MASK24_P0 : List Nat := [
  0x000000, 0xCAAC00, 0xA66A00, 0x6CC600, 0x6C006C, 0xA6AC6C, 0xCA6A6C, 0x00C66C,
  0xCA00CA, 0x00ACCA, 0x6C6ACA, 0xA6C6CA, 0xA600A6, 0x6CACA6, 0x006AA6, 0xCAC6A6,
  0xACA0C0, 0x660CC0, 0x0ACAC0, 0xC066C0, 0xC0A0AC, 0x0A0CAC, 0x66CAAC, 0xAC66AC,
  0x66A00A, 0xAC0C0A, 0xC0CA0A, 0x0A660A, 0x0AA066, 0xC00C66, 0xACCA66, 0x666666,
  0x6A60A0, 0xA0CCA0, 0xCC0AA0, 0x06A6A0, 0x0660CC, 0xCCCCCC, 0xA00ACC, 0x6AA6CC,
  0xA0606A, 0x6ACC6A, 0x060A6A, 0xCCA66A, 0xCC6006, 0x06CC06, 0x6A0A06, 0xA0A606,
  0xC6C060, 0x0C6C60, 0x60AA60, 0xAA0660, 0xAAC00C, 0x606C0C, 0x0CAA0C, 0xC6060C,
  0x0CC0AA, 0xC66CAA, 0xAAAAAA, 0x6006AA, 0x60C0C6, 0xAA6CC6, 0xC6AAC6, 0x0C06C6
]

def H6_MOG_MASK24_P1 : List Nat := [
  0xEEEEEE, 0x2442EE, 0x4884EE, 0x8228EE, 0x82EE82, 0x484282, 0x248482, 0xEE2882,
  0x24EE24, 0xEE4224, 0x828424, 0x482824, 0x48EE48, 0x824248, 0xEE8448, 0x242848,
  0x424E2E, 0x88E22E, 0xE4242E, 0x2E882E, 0x2E4E42, 0xE4E242, 0x882442, 0x428842,
  0x884EE4, 0x42E2E4, 0x2E24E4, 0xE488E4, 0xE44E88, 0x2EE288, 0x422488, 0x888888,
  0x848E4E, 0x4E224E, 0x22E44E, 0xE8484E, 0xE88E22, 0x222222, 0x4EE422, 0x844822,
  0x4E8E84, 0x842284, 0xE8E484, 0x224884, 0x228EE8, 0xE822E8, 0x84E4E8, 0x4E48E8,
  0x282E8E, 0xE2828E, 0x8E448E, 0x44E88E, 0x442EE2, 0x8E82E2, 0xE244E2, 0x28E8E2,
  0xE22E44, 0x288244, 0x444444, 0x8EE844, 0x8E2E28, 0x448228, 0x284428, 0xE2E828
]

def h6MogMask24 (p : Bool) (wi : Fin 64) : Nat :=
  if p then H6_MOG_MASK24_P1.getD wi.val 0 else H6_MOG_MASK24_P0.getD wi.val 0

/-- 4-bit MOG column mask for parity `p`, Hexacode symbol `s ∈ 0..3`, and top-bit `tb`. -/
def mogColMask (p : Bool) (s : Fin 4) (tb : Bool) : Nat :=
  let base :=
    if !p then
      match s.val with
      | 0 => 0x0 | 1 => 0xC | 2 => 0xA | _ => 0x6
    else
      match s.val with
      | 0 => 0xE | 1 => 0x2 | 2 => 0x4 | _ => 0x8
  if tb then base ^^^ 0xF else base

/-- Reference direct mask cost over a 4-row MOG column with `dB_r = dA_r + e_r`. -/
def directMaskCost4 (dA0 dA1 dA2 dA3 e0 e1 e2 e3 : Int) (mask : Nat) : Int :=
  (if mask.testBit 0 then dA0 + e0 else dA0) +
  (if mask.testBit 1 then dA1 + e1 else dA1) +
  (if mask.testBit 2 then dA2 + e2 else dA2) +
  (if mask.testBit 3 then dA3 + e3 else dA3)

/-- Exact `l24_build_half_metrics` (`lattice_avx512_bench_v4.cpp:812-835`) column cost using
    `sum_p0 = [0, e2+e3, e1+e3, e1+e2]` for `p=0` and `m_lane0 = 0x11111111` blend for `p=1`. -/
def M_LANE0_MASK : Nat := 0x11111111

def l24BuildHalfCost (dA0 dA1 dA2 dA3 e0 e1 e2 e3 : Int)
    (c : Fin 6) (p : Bool) (s : Fin 4) (tb : Bool) : Int :=
  let S0 := dA0 + dA1 + dA2 + dA3
  let E_sum := e0 + e1 + e2 + e3
  let lane_e := match s.val with | 0 => e0 | 1 => e1 | 2 => e2 | _ => e3
  if !p then
    let sum_p0 := match s.val with | 0 => 0 | 1 => e2 + e3 | 2 => e1 + e3 | _ => e1 + e2
    if !tb then S0 + sum_p0 else S0 + (E_sum - sum_p0)
  else
    let isLane0 := M_LANE0_MASK.testBit (4 * c.val + s.val)
    let e_comp := E_sum - lane_e
    if !tb then S0 + (if isLane0 then e_comp else lane_e)
    else S0 + (if isLane0 then lane_e else e_comp)

private theorem m_lane0_selects_s0 :
    ∀ (c : Fin 6) (s : Fin 4), M_LANE0_MASK.testBit (4 * c.val + s.val) = decide (s.val = 0) := by
  decide

private theorem h6_mog_mask24_exact :
    ∀ (p : Bool) (wi : Fin 64) (c : Fin 6),
      ((h6MogMask24 p wi >>> (4 * c.val)) &&& 15) = mogColMask p (h6Sym wi c) false := by
  decide

private theorem mogColMask_bits :
    ∀ (p tb : Bool) (s : Fin 4) (k : Fin 4),
      (mogColMask p s tb).testBit k.val =
        xor tb (if !p then
                  match s.val with
                  | 0 => false
                  | 1 => decide (k.val = 2 ∨ k.val = 3)
                  | 2 => decide (k.val = 1 ∨ k.val = 3)
                  | _ => decide (k.val = 1 ∨ k.val = 2)
                else
                  match s.val with
                  | 0 => decide (k.val ≠ 0)
                  | 1 => decide (k.val = 1)
                  | 2 => decide (k.val = 2)
                  | _ => decide (k.val = 3)) := by
  decide

/-- Theorem 14: Exactness of CPU V4's `l24_build_half_metrics` MOG complement diff shortcuts:
    1. `m_lane0 = 0x11111111` selects lane `s = 0` in all 6 MOG columns.
    2. For arbitrary integer `dA_0..3, e_0..3`, all columns `c`, parities `p`, symbols `s`, and
       top-bits `tb`, `l24BuildHalfCost` equals `directMaskCost4 (mogColMask p s tb)`.
    3. All 128 entries of `H6_MOG_MASK24[p][wi]` match `mogColMask p (h6Sym wi c) false` nibble-for-nibble. -/
theorem cpu_v4_mog_complement_diff_exact
    (dA0 dA1 dA2 dA3 e0 e1 e2 e3 : Int)
    (c : Fin 6) (p tb : Bool) (s : Fin 4) :
    (∀ (c' : Fin 6) (s' : Fin 4), M_LANE0_MASK.testBit (4 * c'.val + s'.val) = decide (s'.val = 0)) ∧
    (l24BuildHalfCost dA0 dA1 dA2 dA3 e0 e1 e2 e3 c p s tb =
      directMaskCost4 dA0 dA1 dA2 dA3 e0 e1 e2 e3 (mogColMask p s tb)) ∧
    (∀ (p' : Bool) (wi : Fin 64) (c' : Fin 6),
      ((h6MogMask24 p' wi >>> (4 * c'.val)) &&& 15) = mogColMask p' (h6Sym wi c') false) := by
  refine ⟨m_lane0_selects_s0, ?_, h6_mog_mask24_exact⟩
  unfold l24BuildHalfCost directMaskCost4
  rw [m_lane0_selects_s0 c s]
  have hb0 := mogColMask_bits p tb s ⟨0, by omega⟩
  have hb1 := mogColMask_bits p tb s ⟨1, by omega⟩
  have hb2 := mogColMask_bits p tb s ⟨2, by omega⟩
  have hb3 := mogColMask_bits p tb s ⟨3, by omega⟩
  dsimp only [Fin.val_mk] at hb0 hb1 hb2 hb3
  rw [hb0, hb1, hb2, hb3]
  rcases s with ⟨sv, hsv⟩
  cases p <;> cases tb <;>
  match sv, hsv with
  | 0, _ | 1, _ | 2, _ | 3, _ =>
    simp
    try omega
  | n + 4, h => exact absurd h (by omega)

-- ============================================================================
-- AXIOM AUDIT (14 EXPORTED THEOREMS; ZERO sorryAx, ZERO native_decide, ZERO Classical.choice)
-- ============================================================================

#print axioms fused_half_matrix_E8_exact
#print axioms fused_half_matrix_BW16_exact
#print axioms bw16_gs_odd_rows_witness
#print axioms fused_half_matrix_L24_exact
#print axioms residual_exact_fp16_bound_E8
#print axioms residual_exact_fp16_bound_BW16
#print axioms residual_exact_fp16_bound_L24
#print axioms batched_prerotated_dot_bilinear
#print axioms mma_m16n8k16_tile_bijection
#print axioms smem_xor_swizzle_bank_bijection
#print axioms e8_bw16_mul_free_linear_metric_exact
#print axioms cpu_v4_astar_lower_bound_admissible
#print axioms cpu_v4_vpternlogd_parity_exact
#print axioms cpu_v4_mog_complement_diff_exact

end Cuda_V5_Cpu_V4_Proof
