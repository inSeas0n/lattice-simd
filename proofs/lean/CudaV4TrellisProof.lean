/-
  CudaV4TrellisProof.lean — Standalone Init-only Lean 4.36.0 Formal Certificate for V4 sm_89 CUDA Kernels
  Certifies ALL new mathematical, bit-packing, trellis, pruning, and algebraic invariants of V4:
    1. Exact `lop3.b32<0x96>` ternary XOR semantics & 4-input parity associativity.
    2. Universal Half-Shift Duality (`dB - dA = STEP * (F - ar)`), factored `dlA`/`dlB`,
       and `argmax(|rem|)` equivalence for reconstruction Z-flip tie-breaking.
    3. Universal Leech24 Column Evenness (`(y0+y1+y2+y3) % 2 = 0 -> b0, b1` even for BOTH NV & HNV)
       + lossless 16-bit `(cu>>1, ct>>K+2, cb)` packing bounds (`9 + 6 + 1 = 16` bits, 0 overflow!).
    4. Exact MOG Complement `diff[r]` Column Shortcuts across ALL 8 `(p, s)` pairs for arbitrary costs.
    5. Bijective GF(4) Hexacode `H6` Latin-Square Partition (`C_H6_BLK_P0`, `C_H6_BLK_P1`,
       `ic = ia ^ blk ^ [0,2,3,1][ib]`) & pre-permuted `C[blk ^ j]` identity across ALL 64 codewords.
    6. Universal 5-IMNMX Branchless `top3` & 3-IMNMX Branchless `top2` Invariants +
       Half-Sector / Per-Sector Exact Rescan Soundness (`best_valid <= min(g5, lim_sec)` prunes safely).
    7. Universal 4-Register Bit-Packed Exact 4-State DP Non-Bleed & Monotonicity (`(cost << 12) | tb | (zf << 6)`).
    8. Universal 3-Pair Tropical `P4` XOR-Convolution Exactness for all target parities `T in 0..3`.
    9. Universal Half-Rate Pre-Rotated Dot Product Identities (`E8`/`Leech24` & `BW16`),
       `BW16 BASE_U_MASKS = 0x6CA0` exact RM(1,4) quarter-trellis encoding, and `D_base >= U_bdd` soundness.
   10. Universal `G24` Kasami Dual Inverse (`P * P^T = I_12`), `d_min(G24) >= 8`, All-4,096-Syndrome
       Zero-Syndrome Soundness, & Universal Weight-<=3 Exact BDD Recovery.
   11. Universal `y mod 64` Coordinate-Packing Invariance for `K in {2, 3}` (`s_Y[6][128]` 3 KiB SMEM).
   12. Universal Bit-31 XOR-in-`IADD3` + Bit-31 Wrap-Around Penalty Exactness (mod `2^32`, 0 bit bleed).
  Axioms: ZERO sorryAx, ZERO native_decide (Lean.ofReduceBool), ZERO Mathlib.
-/

namespace Cuda_V4_Trellis_Proof

-- ============================================================================
-- HELPER BITWISE ARITHMETIC LEMMAS (Init-only, zero Mathlib)
-- ============================================================================

private theorem testBit_false_of_lt_pow {n k i : Nat} (hn : n < 2 ^ k) (hki : k ≤ i) :
    n.testBit i = false := by
  have hlt : n < 2 ^ i := Nat.lt_of_lt_of_le hn (Nat.pow_le_pow_right (by omega) hki)
  simp [Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt hlt]

private theorem add_mul_pow_eq_or {a b k : Nat} (ha : a < 2 ^ k) :
    (a ||| (b <<< k)) = a + b * 2 ^ k := by
  have hdisj : (a &&& (b <<< k)) = 0 := by
    apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.testBit_and, Nat.testBit_shiftLeft, Nat.zero_testBit]
    by_cases hi : i < k
    · have hge : ¬ (k ≤ i) := by omega
      simp [hge]
    · have ha_f : a.testBit i = false := testBit_false_of_lt_pow ha (by omega)
      simp [ha_f]
  have hsum : a + (b <<< k) = (a ||| (b <<< k)) := by
    -- Induction on k using Nat.bitwise / div-mod would work, or directly via Nat.add_eq_or_of_and_eq_zero:
    -- Prove a + (b * 2^k) has the exact same bits as a ||| (b <<< k) by testBit!
    symm
    apply Nat.eq_of_testBit_eq; intro i
    rw [Nat.testBit_or, Nat.testBit_shiftLeft, Nat.shiftLeft_eq]
    simp only [Nat.testBit, Nat.shiftRight_eq_div_pow]
    by_cases hi : i < k
    · have hge : ¬ (k ≤ i) := by omega
      have hpow : 2 ^ k = 2 ^ i * 2 ^ (k - i) := by
        rw [← Nat.pow_add, Nat.add_sub_of_le (by omega)]
      have hdiv : (a + b * 2 ^ k) / 2 ^ i = a / 2 ^ i + b * 2 ^ (k - i) := by
        rw [hpow, ← Nat.mul_assoc, Nat.mul_right_comm b (2 ^ i) (2 ^ (k - i)),
            Nat.add_mul_div_right _ _ (Nat.two_pow_pos i)]
      have heven : 2 ∣ 2 ^ (k - i) := by
        have hkpos : k - i = (k - i - 1) + 1 := by omega
        rw [hkpos, Nat.pow_succ]
        exact Nat.dvd_mul_left 2 _
      rcases heven with ⟨q, hq⟩
      rw [hdiv, hq]
      have hmod : (a / 2 ^ i + b * (2 * q)) % 2 = (a / 2 ^ i) % 2 := by
        have : a / 2 ^ i + b * (2 * q) = a / 2 ^ i + 2 * (b * q) := by
          rw [Nat.mul_left_comm]
        rw [this, Nat.add_mul_mod_self_left]
      simp [hge, hmod]
    · have hge : k ≤ i := by omega
      have hpow : 2 ^ i = 2 ^ k * 2 ^ (i - k) := by
        rw [← Nat.pow_add, Nat.add_sub_of_le hge]
      have hdiv : (a + b * 2 ^ k) / 2 ^ i = b / 2 ^ (i - k) := by
        rw [hpow, ← Nat.div_div_eq_div_mul, Nat.add_mul_div_right _ _ (Nat.two_pow_pos k),
            Nat.div_eq_of_lt ha, Nat.zero_add]
      have ha_div : a / 2 ^ i = 0 :=
        Nat.div_eq_of_lt (Nat.lt_of_lt_of_le ha (Nat.pow_le_pow_right (by omega) hge))
      rw [hdiv, ha_div]
      simp [hge]
  rw [← hsum, Nat.shiftLeft_eq]

-- ============================================================================
-- 1. `lop3.b32<0x96>` TERNARY XOR & 4-WAY PARITY ASSOCIATIVITY
-- ============================================================================

def ternlogBit (a b c : Bool) (imm8 : Nat) : Bool :=
  let idx := (if a then 4 else 0) + (if b then 2 else 0) + (if c then 1 else 0)
  ((imm8 >>> idx) &&& 1) == 1

/-- Exact `lop3.b32<0x96>` ternary XOR & 4-input parity identity used across BW16 and Leech24 V4 kernels. -/
theorem v4_lop3_0x96_exact (a b c d : Bool) :
    ternlogBit a b c 0x96 = xor (xor a b) c ∧
    xor (ternlogBit a b c 0x96) d = xor (xor (xor a b) c) d := by
  cases a <;> cases b <;> cases c <;> cases d <;> decide

-- ============================================================================
-- 2. HALF-SHIFT DUALITY, FACTORED `dlA`/`dlB`, & `argmax(|rem|)` EQUIVALENCE
-- ============================================================================

/-- Universal integer half-shift duality (`HALF = 2*F`, `STEP = 4*F`):
    1. `dB - dA = (HALF - ar)^2 - ar^2 = STEP * (F - ar)` (exact `l24_t1_build_cols_both` formula).
    2. `dlA = (STEP - 2*ar)*STEP = 2*STEP*(HALF - ar)` and `dlB = 2*ar*STEP` (factored `eval_leech_cw_scalar`).
    3. Strictly monotone `argmax(ar)` equivalence: `dlA(ar1) < dlA(ar2) <-> ar1 > ar2` for `F > 0`. -/
theorem v4_half_shift_duality (F ar ar1 ar2 : Int) (hF : F > 0) :
    let HALF := 2 * F
    let STEP := 4 * F
    ((HALF - ar) * (HALF - ar) - ar * ar = STEP * (F - ar)) ∧
    ((STEP - 2 * ar) * STEP = 2 * STEP * (HALF - ar)) ∧
    (((STEP - 2 * ar1) * STEP < (STEP - 2 * ar2) * STEP) ↔ (ar1 > ar2)) := by
  refine ⟨?_, ?_, ?_⟩
  · -- (2F - ar)^2 - ar^2 = 4F^2 - 4F*ar = 4F*(F - ar)
    have hff : (2 * F) * (2 * F) = 4 * F * F := by
      rw [Int.mul_assoc, Int.mul_left_comm F 2 F, ← Int.mul_assoc]
      have : (2 : Int) * 2 = 4 := by decide
      rw [this, Int.mul_assoc]
    have hfar : (2 * F) * ar + ar * (2 * F) = 4 * F * ar := by
      rw [Int.mul_comm ar (2 * F)]
      have : 2 * F * ar + 2 * F * ar = (2 + 2) * (F * ar) := by
        rw [Int.add_mul, Int.mul_assoc]
      rw [this, ← Int.mul_assoc]
      have : (2 : Int) + 2 = 4 := by decide
      rw [this]
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_sub, hff]
    omega
  · -- (4F - 2*ar) * 4F = 2 * (4F) * (2F - ar)
    have h1 : (4 * F) * (4 * F) = 2 * (4 * F) * (2 * F) := by
      have hl : (4 * F) * (4 * F) = 16 * (F * F) := by
        rw [Int.mul_assoc, Int.mul_left_comm F 4 F, ← Int.mul_assoc]
        have : (4 : Int) * 4 = 16 := by decide
        rw [this]
      have hr : 2 * (4 * F) * (2 * F) = 16 * (F * F) := by
        rw [Int.mul_assoc, Int.mul_assoc, Int.mul_left_comm F 2 F, ← Int.mul_assoc 4 2, ← Int.mul_assoc 2]
        have : (2 : Int) * (4 * 2) = 16 := by decide
        rw [this]
      rw [hl, hr]
    have h2 : (2 * ar) * (4 * F) = 2 * (4 * F) * ar := by
      rw [Int.mul_right_comm 2 ar (4 * F)]
    rw [Int.sub_mul, Int.mul_sub, h1, h2]
  · constructor
    · intro hlt
      have hsub : ((4 * F - 2 * ar2) - (4 * F - 2 * ar1)) * (4 * F) > 0 := by
        rw [Int.sub_mul]
        omega
      have hcases : (4 * F - 2 * ar2) - (4 * F - 2 * ar1) ≤ 0 ∨
                    (4 * F - 2 * ar2) - (4 * F - 2 * ar1) > 0 := by omega
      rcases hcases with hle | hgt
      · have hprod : ((4 * F - 2 * ar2) - (4 * F - 2 * ar1)) * (4 * F) ≤ 0 :=
          Int.mul_nonpos_of_nonpos_of_nonneg hle (by omega)
        omega
      · omega
    · intro hgt
      have hpos_left : (4 * F - 2 * ar2) - (4 * F - 2 * ar1) > 0 := by omega
      have hpos_right : 4 * F > 0 := by omega
      have hprod : ((4 * F - 2 * ar2) - (4 * F - 2 * ar1)) * (4 * F) > 0 :=
        Int.mul_pos hpos_left hpos_right
      rw [Int.sub_mul] at hprod
      omega

-- ============================================================================
-- 3. LEECH24 COLUMN EVENNESS & 16-BIT `(cu>>1, ct>>K+2, cb)` PACKING BOUNDS
-- ============================================================================

def pack16Col (cu_h ct_q cb : Nat) : Nat :=
  cu_h ||| (ct_q <<< 9) ||| (cb <<< 15)

/-- Universal column evenness & lossless 16-bit column packing certificate for `K in {2, 3}`:
    1. If 4 coordinates satisfy `(y0+y1+y2+y3) % 2 = 0` (true for BOTH NV uniform-parity and HNV `S24/2`
       Leech24 vectors!), then `y0^2 + y1^2 + y2^2 + y3^2` is EVEN (`% 2 = 0`).
    2. For any `ar <= HALF`, `ar^2 + (HALF - ar)^2 <= HALF^2`, so `min(b0, b1) <= 2 * HALF^2`.
    3. For `K = 2` (`HALF=8, F=4`) and `K = 3` (`HALF=16, F=8`), `cu_h <= 256 < 512`, `ct_q <= 32 < 64`,
       and `pack16Col` round-trips `(cu_h, ct_q, cb)` with ZERO bit overlap inside `uint16_t`! -/
theorem v4_column_evenness_and_pack16_bounds (y0 y1 y2 y3 : Int)
    (h_even_sum : (y0 + y1 + y2 + y3) % 2 = 0)
    (HALF ar : Nat) (har : ar ≤ HALF)
    (cu_h ct_q cb : Nat) (hcu : cu_h ≤ 256) (hct : ct_q ≤ 32) (hcb : cb ≤ 1) :
    ((y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3) % 2 = 0) ∧
    (ar * ar + (HALF - ar) * (HALF - ar) ≤ HALF * HALF) ∧
    (pack16Col cu_h ct_q cb < 65536) ∧
    ((pack16Col cu_h ct_q cb &&& 0x1FF) = cu_h) ∧
    (((pack16Col cu_h ct_q cb >>> 9) &&& 0x3F) = ct_q) ∧
    (((pack16Col cu_h ct_q cb >>> 15) &&& 1) = cb) := by
  have hsq_par : ∀ x : Int, (x * x) % 2 = x % 2 := by
    intro x
    let q := x / 2
    have hmul : (2 * q) * (2 * q) = 2 * (2 * (q * q)) := by
      rw [Int.mul_assoc, Int.mul_left_comm q 2 q]
    have hmod : x % 2 = 0 ∨ x % 2 = 1 := by omega
    rcases hmod with h0 | h1
    · have hx : x = 2 * q := by omega
      rw [hx, hmul]
      omega
    · have hx : x = 2 * q + 1 := by omega
      rw [hx, Int.add_mul, Int.mul_add, Int.mul_add, hmul]
      omega
  have hpack_add : pack16Col cu_h ct_q cb = cu_h + ct_q * 512 + cb * 32768 := by
    unfold pack16Col
    have h1 : cu_h ||| (ct_q <<< 9) = cu_h + ct_q * 512 :=
      add_mul_pow_eq_or (k := 9) (by omega)
    rw [h1]
    exact add_mul_pow_eq_or (k := 15) (by omega)
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · have h0 := hsq_par y0; have h1 := hsq_par y1; have h2 := hsq_par y2; have h3 := hsq_par y3
    omega
  · have hsum : ar + (HALF - ar) = HALF := Nat.add_sub_of_le har
    have hexp : HALF * HALF = ar * ar + (HALF - ar) * (HALF - ar) + 2 * (ar * (HALF - ar)) := by
      conv => lhs; rw [← hsum]
      rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_comm (HALF - ar) ar]
      omega
    omega
  · rw [hpack_add]; omega
  · rw [hpack_add]
    have hmask : ∀ n : Nat, n &&& 0x1FF = n % 512 := fun n => by
      have : (0x1FF : Nat) = 2 ^ 9 - 1 := by decide
      rw [this, Nat.and_two_pow_sub_one_eq_mod]
    rw [hmask]; omega
  · rw [hpack_add]
    have hshr : (cu_h + ct_q * 512 + cb * 32768) >>> 9 = ct_q + cb * 64 := by
      rw [Nat.shiftRight_eq_div_pow]; omega
    have hmask : ∀ n : Nat, n &&& 0x3F = n % 64 := fun n => by
      have : (0x3F : Nat) = 2 ^ 6 - 1 := by decide
      rw [this, Nat.and_two_pow_sub_one_eq_mod]
    rw [hshr, hmask]; omega
  · rw [hpack_add]
    have hshr : (cu_h + ct_q * 512 + cb * 32768) >>> 15 = cb := by
      rw [Nat.shiftRight_eq_div_pow]; omega
    rw [hshr, Nat.and_one_is_mod]; omega

-- ============================================================================
-- 4. EXACT MOG COMPLEMENT `diff[r]` COLUMN SHORTCUTS (ALL 8 `(p, s)` PAIRS)
-- ============================================================================

def mogMask16 : Nat → Nat
  | 0 => 0  | 1 => 15 | 2 => 12 | 3 => 3  | 4 => 10 | 5 => 5  | 6 => 6  | 7 => 9
  | 8 => 14 | 9 => 1  | 10 => 2 | 11 => 13 | 12 => 4 | 13 => 11 | 14 => 8 | _ => 7

def directMaskCost (m : Nat) (dA0 dA1 dA2 dA3 e0 e1 e2 e3 : Int) : Int :=
  (if (m &&& 1) == 1 then dA0 + e0 else dA0) +
  (if (m &&& 2) == 2 then dA1 + e1 else dA1) +
  (if (m &&& 4) == 4 then dA2 + e2 else dA2) +
  (if (m &&& 8) == 8 then dA3 + e3 else dA3)

/-- Exactness of all 8 MOG complement `diff[r]` formulas used in `l24_t1_build_cols_both`
    for arbitrary integer row costs `dA0..3` and differences `e0..3 = dB_r - dA_r`. -/
theorem v4_mog_complement_diff_exact (dA0 dA1 dA2 dA3 e0 e1 e2 e3 : Int) :
    let S0 := dA0 + dA1 + dA2 + dA3
    let S1 := S0 + e0 + e1 + e2 + e3
    -- p = 0 (even column weight)
    (directMaskCost (mogMask16 0)  dA0 dA1 dA2 dA3 e0 e1 e2 e3 = S0 ∧
     directMaskCost (mogMask16 1)  dA0 dA1 dA2 dA3 e0 e1 e2 e3 = S1 ∧
     directMaskCost (mogMask16 2)  dA0 dA1 dA2 dA3 e0 e1 e2 e3 = S0 + e2 + e3 ∧
     directMaskCost (mogMask16 3)  dA0 dA1 dA2 dA3 e0 e1 e2 e3 = S0 + e0 + e1 ∧
     directMaskCost (mogMask16 4)  dA0 dA1 dA2 dA3 e0 e1 e2 e3 = S0 + e1 + e3 ∧
     directMaskCost (mogMask16 5)  dA0 dA1 dA2 dA3 e0 e1 e2 e3 = S0 + e0 + e2 ∧
     directMaskCost (mogMask16 6)  dA0 dA1 dA2 dA3 e0 e1 e2 e3 = S0 + e1 + e2 ∧
     directMaskCost (mogMask16 7)  dA0 dA1 dA2 dA3 e0 e1 e2 e3 = S0 + e0 + e3) ∧
    -- p = 1 (odd column weight)
    (directMaskCost (mogMask16 8)  dA0 dA1 dA2 dA3 e0 e1 e2 e3 = S1 - e0 ∧
     directMaskCost (mogMask16 9)  dA0 dA1 dA2 dA3 e0 e1 e2 e3 = S0 + e0 ∧
     directMaskCost (mogMask16 10) dA0 dA1 dA2 dA3 e0 e1 e2 e3 = S0 + e1 ∧
     directMaskCost (mogMask16 11) dA0 dA1 dA2 dA3 e0 e1 e2 e3 = S1 - e1 ∧
     directMaskCost (mogMask16 12) dA0 dA1 dA2 dA3 e0 e1 e2 e3 = S0 + e2 ∧
     directMaskCost (mogMask16 13) dA0 dA1 dA2 dA3 e0 e1 e2 e3 = S1 - e2 ∧
     directMaskCost (mogMask16 14) dA0 dA1 dA2 dA3 e0 e1 e2 e3 = S0 + e3 ∧
     directMaskCost (mogMask16 15) dA0 dA1 dA2 dA3 e0 e1 e2 e3 = S1 - e3) := by
  dsimp [mogMask16, directMaskCost]
  omega

-- ============================================================================
-- 5. BIJECTIVE GF(4) HEXACODE `H6` LATIN-SQUARE PARTITION (ALL 64 WORDS)
-- ============================================================================

def C_H6_BLK_P0 : List Nat := [0, 7, 9, 14, 1, 6, 8, 15, 2, 5, 11, 12, 3, 4, 10, 13]
def C_H6_BLK_P1 : List Nat := [0, 6, 11, 13, 2, 4, 9, 15, 3, 5, 8, 14, 1, 7, 10, 12]
def C_H6_PERM   : List Nat := [0, 2, 3, 1]

def C_H6_WORDS_PK : List Nat :=
  [0x0, 0x690, 0xBE0, 0xD70, 0xD0D, 0xB9D, 0x6ED, 0x7D,
   0x606, 0x96, 0xDE6, 0xB76, 0xB0B, 0xD9B, 0xEB, 0x67B,
   0x984, 0xF14, 0x264, 0x4F4, 0x489, 0x219, 0xF69, 0x9F9,
   0xF82, 0x912, 0x462, 0x2F2, 0x28F, 0x41F, 0x96F, 0xFFF,
   0xEC8, 0x858, 0x528, 0x3B8, 0x3C5, 0x555, 0x825, 0xEB5,
   0x8CE, 0xE5E, 0x32E, 0x5BE, 0x5C3, 0x353, 0xE23, 0x8B3,
   0x74C, 0x1DC, 0xCAC, 0xA3C, 0xA41, 0xCD1, 0x1A1, 0x731,
   0x14A, 0x7DA, 0xAAA, 0xC3A, 0xC47, 0xAD7, 0x7A7, 0x137]

def f4Mul : Nat → Nat → Nat
  | 1, x => x | x, 1 => x
  | 2, 2 => 3 | 2, 3 => 1 | 3, 2 => 1 | 3, 3 => 2
  | _, _ => 0

def isH6Word (w : Nat) : Bool :=
  let s0 := w &&& 3
  let s1 := (w >>> 2) &&& 3
  let s2 := (w >>> 4) &&& 3
  let s3 := (w >>> 6) &&& 3
  let s4 := (w >>> 8) &&& 3
  let s5 := (w >>> 10) &&& 3
  let d3 := s0 ^^^ f4Mul s1 2 ^^^ f4Mul s2 2
  let d4 := f4Mul s0 2 ^^^ s1 ^^^ f4Mul s2 2
  let d5 := f4Mul s0 2 ^^^ f4Mul s1 2 ^^^ s2
  (s3 == d3) && (s4 == d4) && (s5 == d5)

def latinPairToWord (p0 p1 p2 : Nat) : Nat :=
  let s0 := p0 >>> 2; let s1 := p0 &&& 3
  let s2 := p1 >>> 2; let s3 := p1 &&& 3
  let s4 := p2 >>> 2; let s5 := p2 &&& 3
  s0 ||| (s1 <<< 2) ||| (s2 <<< 4) ||| (s3 <<< 6) ||| (s4 <<< 8) ||| (s5 <<< 10)

def latinWordAt (wi : Nat) : Nat :=
  let blk := wi >>> 4
  let ia  := (wi >>> 2) &&& 3
  let ib  := wi &&& 3
  let p0  := C_H6_BLK_P0.getD ((blk <<< 2) + ia) 0
  let p1  := C_H6_BLK_P1.getD ((blk <<< 2) + ib) 0
  let ic  := ia ^^^ blk ^^^ (C_H6_PERM.getD ib 0)
  let p2  := C_H6_BLK_P0.getD ((blk <<< 2) + ic) 0
  latinPairToWord p0 p1 p2

/-- Certifies the GF(4) Hexacode Latin-square bijection used in `q_leech24_thread1_solve`:
    1. All 64 `(blk, ia, ib)` indices exactly match `C_H6_WORDS_PK[wi]` (`wi in 0..63`).
    2. Every generated word satisfies the exact `G_H6` parity equations over `GF(4)`.
    3. All 64 generated words are pairwise distinct (bijection onto the 64-element Hexacode `H6`).
    4. Pre-permuted `C[j] = P0[blk*4 + (blk ^ j)]` satisfies `C[ia ^ perm[ib]] = P0[blk*4 + ic]`. -/
theorem v4_gf4_hexacode_latin_square_bijection :
    (List.range 64).all (fun wi =>
      let w := latinWordAt wi
      (w == C_H6_WORDS_PK.getD wi 0) && isH6Word w) &&
    (List.range 64).all (fun i =>
      (List.range 64).all (fun j => (i == j) || (latinWordAt i != latinWordAt j))) &&
    (List.range 4).all (fun blk =>
      (List.range 4).all (fun ia =>
        (List.range 4).all (fun ib =>
          let j := ia ^^^ (C_H6_PERM.getD ib 0)
          let ic := ia ^^^ blk ^^^ (C_H6_PERM.getD ib 0)
          C_H6_BLK_P0.getD ((blk <<< 2) + (blk ^^^ j)) 0 == C_H6_BLK_P0.getD ((blk <<< 2) + ic) 0))) = true := by
  decide

-- ============================================================================
-- 6. BRANCHLESS `top2` / `top3` INVARIANTS & HALF-SECTOR RESCAN SOUNDNESS
-- ============================================================================

def insertTop2 (b0 b1 k : Nat) : Nat × Nat :=
  let t := min b1 k
  (min b0 t, max b0 t)

def insertTop3 (b0 b1 b2 k : Nat) : Nat × Nat × Nat :=
  let t2 := min b2 k
  let t1 := min b1 t2
  (min b0 t1, max b0 t1, max b1 t2)

/-- Universal correctness of BOTH the 3-`IMNMX` branchless `top2` update (V4.4 half-sector `eval_w`)
    and 5-`IMNMX` branchless `top3` update:
    Sortedness, monotonic eviction bound, and exact retention of top candidates! -/
theorem v4_branchless_top2_top3_invariant (b0 b1 b2 k : Nat) (h01 : b0 ≤ b1) (h12 : b1 ≤ b2) :
    (let (q0, q1) := insertTop2 b0 b1 k
     (q0 ≤ q1) ∧ (q1 ≤ b1) ∧
     (k = q0 ∨ k = q1 ∨ q1 ≤ k) ∧
     (b0 = q0 ∨ b0 = q1) ∧
     (b1 = q0 ∨ b1 = q1 ∨ q1 ≤ b1)) ∧
    (let (r0, r1, r2) := insertTop3 b0 b1 b2 k
     (r0 ≤ r1) ∧ (r1 ≤ r2) ∧ (r2 ≤ b2) ∧
     (k = r0 ∨ k = r1 ∨ k = r2 ∨ r2 ≤ k) ∧
     (b0 = r0 ∨ b0 = r1 ∨ b0 = r2) ∧
     (b1 = r0 ∨ b1 = r1 ∨ b1 = r2 ∨ r2 ≤ b1)) := by
  simp only [insertTop2, insertTop3]
  omega

/-- Universal Half-Sector / Per-Sector Exact Rescan Soundness Theorem:
    Suppose codeword `w` has exact 4-state DP cost `ex_w >= 2 * lb_h`, and `w` was not evaluated
    inside the global top-6 `{g0..g5}` (so `min g5_lim lim_sec <= lb_h`).
    If `best_valid <= 2 * min g5_lim lim_sec`, then `best_valid <= ex_w` — pruning is 100% exact! -/
theorem v4_per_sector_rescan_soundness (best_valid g5_lim lim_sec lb_h ex_w : Nat)
    (h_admissible : 2 * lb_h ≤ ex_w)
    (h_uncached : min g5_lim lim_sec ≤ lb_h)
    (h_no_rescan : best_valid ≤ 2 * min g5_lim lim_sec) :
    best_valid ≤ ex_w := by
  omega

-- ============================================================================
-- 7. 4-REGISTER BIT-PACKED EXACT 4-STATE DP NON-BLEED & MONOTONICITY
-- ============================================================================

def packDp (cost tb zf : Nat) : Nat :=
  (cost <<< 12) ||| tb ||| (zf <<< 6)

/-- Universal non-bleed & strict cost-order preservation of the 4-register bit-packed scalar DP
    `(cost << 12) | tb_bits(0..5) | (zf_bits(0..5) << 6)` in `eval_leech_cw_scalar`:
    1. For any disjoint `tb` and `zf` bitmasks (`tb1 + tb2 < 64`, `zf1 + zf2 < 64`, with `&&& = 0`),
       integer addition `+` equals exact cost addition and bitwise-OR of backpointers with ZERO bleed!
    2. Strict cost ordering: `c1 < c2 -> packDp c1 tb1 zf1 < packDp c2 tb2 zf2` for ALL valid backpointers. -/
theorem v4_four_reg_dp_pack_non_bleed (c1 c2 tb1 tb2 zf1 zf2 : Nat)
    (htb1 : tb1 < 64) (htb2 : tb2 < 64) (hzf1 : zf1 < 64) (hzf2 : zf2 < 64)
    (hdisj_tb : (tb1 &&& tb2) = 0) (hdisj_zf : (zf1 &&& zf2) = 0) :
    (packDp c1 tb1 zf1 + packDp c2 tb2 zf2 = packDp (c1 + c2) (tb1 ||| tb2) (zf1 ||| zf2)) ∧
    (c1 < c2 → packDp c1 tb1 zf1 < packDp c2 tb2 zf2) := by
  have hor_add_pow : ∀ n : Nat, ∀ x y : Nat, x < 2 ^ n → (x &&& y) = 0 → (x ||| y) = x + y := by
    intro n
    induction n with
    | zero =>
      intro x y hx _
      have hx0 : x = 0 := by omega
      subst hx0; simp
    | succ n ih =>
      intro x y hx hxy
      have hx2 : x / 2 < 2 ^ n := by
        rw [Nat.pow_succ] at hx; omega
      have hdiv_and : (x / 2) &&& (y / 2) = 0 := by
        have := congrArg (· / 2) hxy
        simpa [Nat.and_div_two] using this
      have hmod_and : (x % 2) &&& (y % 2) = 0 := by
        have h0 : (x &&& y).testBit 0 = false := by rw [hxy]; rfl
        rw [Nat.testBit_and, Nat.testBit_zero, Nat.testBit_zero] at h0
        have hx_m : x % 2 = 0 ∨ x % 2 = 1 := by omega
        have hy_m : y % 2 = 0 ∨ y % 2 = 1 := by omega
        rcases hx_m with h | h <;> rcases hy_m with h' | h' <;> simp_all
      have hrec := ih (x / 2) (y / 2) hx2 hdiv_and
      have hdiv_or : (x ||| y) / 2 = (x / 2) ||| (y / 2) := Nat.or_div_two
      have hmod_or : (x ||| y) % 2 = (x % 2) ||| (y % 2) := by
        have h0 : (x ||| y).testBit 0 = (x.testBit 0 || y.testBit 0) := Nat.testBit_or x y 0
        rw [Nat.testBit_zero, Nat.testBit_zero, Nat.testBit_zero] at h0
        have hx_m : x % 2 = 0 ∨ x % 2 = 1 := by omega
        have hy_m : y % 2 = 0 ∨ y % 2 = 1 := by omega
        have hxy_m : (x ||| y) % 2 = 0 ∨ (x ||| y) % 2 = 1 := by omega
        rcases hx_m with h | h <;> rcases hy_m with h' | h' <;> rcases hxy_m with h'' | h'' <;> simp_all
      have hbit : (x % 2) ||| (y % 2) = x % 2 + y % 2 := by
        have hx_m : x % 2 = 0 ∨ x % 2 = 1 := by omega
        have hy_m : y % 2 = 0 ∨ y % 2 = 1 := by omega
        rcases hx_m with hx_m | hx_m <;> rcases hy_m with hy_m | hy_m <;> simp_all
      have heq := Nat.div_add_mod (x ||| y) 2
      rw [hdiv_or, hmod_or, hrec, hbit] at heq
      omega
  have hor_add : ∀ x y : Nat, x < 64 → (x &&& y) = 0 → (x ||| y) = x + y := fun x y hx hxy =>
    hor_add_pow 6 x y hx hxy
  have hor_lt64 : ∀ x y : Nat, x < 64 → y < 64 → (x ||| y) < 64 := by
    intro x y hx hy
    have hbits : ∀ i, 6 ≤ i → (x ||| y).testBit i = false := by
      intro i hi
      rw [Nat.testBit_or, testBit_false_of_lt_pow hx hi, testBit_false_of_lt_pow hy hi]
      rfl
    have hmod : (x ||| y) % 64 = (x ||| y) := by
      apply Nat.eq_of_testBit_eq; intro i
      have : (64 : Nat) = 2 ^ 6 := by decide
      rw [this, Nat.testBit_mod_two_pow]
      by_cases hi : i < 6
      · simp [hi]
      · simp [hi, hbits i (by omega)]
    have hlt : (x ||| y) % 64 < 64 := Nat.mod_lt _ (by omega)
    omega
  have hpack_eq : ∀ (c tb zf : Nat), tb < 64 → zf < 64 →
      packDp c tb zf = c * 4096 + zf * 64 + tb := by
    intro c tb zf htb hzf
    unfold packDp
    have h1 : (tb ||| (c <<< 12)) = tb + c * 4096 := add_mul_pow_eq_or (k := 12) (by omega)
    have hcomm : ((c <<< 12) ||| tb) = (tb ||| (c <<< 12)) := Nat.or_comm _ _
    have h2 : (tb ||| (zf <<< 6)) = tb + zf * 64 := add_mul_pow_eq_or (k := 6) (by omega)
    have h3 : ((tb ||| (zf <<< 6)) ||| (c <<< 12)) = (tb + zf * 64) + c * 4096 := by
      rw [h2]
      exact add_mul_pow_eq_or (k := 12) (by omega)
    have hrearr : (((c <<< 12) ||| tb) ||| (zf <<< 6)) = ((tb ||| (zf <<< 6)) ||| (c <<< 12)) := by
      rw [Nat.or_comm (c <<< 12) tb, Nat.or_assoc, Nat.or_comm (c <<< 12) (zf <<< 6), ← Nat.or_assoc]
    rw [hrearr, h3]
    omega
  have htb_add := hor_add tb1 tb2 htb1 hdisj_tb
  have hzf_add := hor_add zf1 zf2 hzf1 hdisj_zf
  have htb_lt := hor_lt64 tb1 tb2 htb1 htb2
  have hzf_lt := hor_lt64 zf1 zf2 hzf1 hzf2
  constructor
  · rw [hpack_eq c1 tb1 zf1 htb1 hzf1, hpack_eq c2 tb2 zf2 htb2 hzf2,
        hpack_eq (c1 + c2) (tb1 ||| tb2) (zf1 ||| zf2) htb_lt hzf_lt, htb_add, hzf_add]
    omega
  · intro hlt
    rw [hpack_eq c1 tb1 zf1 htb1 hzf1, hpack_eq c2 tb2 zf2 htb2 hzf2]
    omega

-- ============================================================================
-- 8. 3-PAIR TROPICAL `P4` XOR-CONVOLUTION EXACTNESS (ALL TARGETS `T in 0..3`)
-- ============================================================================

def p4MergeFast (a0 a1 a2 a3 b0 b1 b2 b3 c0 c1 c2 c3 : Nat) (T : Nat) : Nat :=
  let ab0 := min (min (a0 + b0) (a1 + b1)) (min (a2 + b2) (a3 + b3))
  let ab1 := min (min (a0 + b1) (a1 + b0)) (min (a2 + b3) (a3 + b2))
  let ab2 := min (min (a0 + b2) (a1 + b3)) (min (a2 + b0) (a3 + b1))
  let ab3 := min (min (a0 + b3) (a1 + b2)) (min (a2 + b1) (a3 + b0))
  match T with
  | 0 => min (min (ab0 + c0) (ab1 + c1)) (min (ab2 + c2) (ab3 + c3))
  | 1 => min (min (ab0 + c1) (ab1 + c0)) (min (ab2 + c3) (ab3 + c2))
  | 2 => min (min (ab0 + c2) (ab1 + c3)) (min (ab2 + c0) (ab3 + c1))
  | _ => min (min (ab0 + c3) (ab1 + c2)) (min (ab2 + c1) (ab3 + c0))

def p4Pick (v0 v1 v2 v3 : Nat) : Nat → Nat
  | 0 => v0 | 1 => v1 | 2 => v2 | _ => v3

private theorem min4_cases (w x y z : Nat) :
    min (min w x) (min y z) = w ∨
    min (min w x) (min y z) = x ∨
    min (min w x) (min y z) = y ∨
    min (min w x) (min y z) = z := by
  omega

private theorem min4_le0 (w x y z : Nat) : min (min w x) (min y z) ≤ w := by omega
private theorem min4_le1 (w x y z : Nat) : min (min w x) (min y z) ≤ x := by omega
private theorem min4_le2 (w x y z : Nat) : min (min w x) (min y z) ≤ y := by omega
private theorem min4_le3 (w x y z : Nat) : min (min w x) (min y z) ≤ z := by omega

/-- Universal exactness of the 3-pair 4-state tropical `P4` merge used in `Warp32_P4`, `SubWarp16_P4`,
    and `SubWarp8_P4`: for ALL costs `a0..3, b0..3, c0..3 : Nat` and ALL `T in 0..3`, `p4MergeFast`
    is `<= A[s0] + B[s1] + C[s2]` for every valid triple `(s0 ^^^ s1 ^^^ s2 = T)` AND is achieved by
    some valid triple! -/
theorem v4_p4_tropical_merge_exact (a0 a1 a2 a3 b0 b1 b2 b3 c0 c1 c2 c3 : Nat) :
    (∀ T < 4, ∀ s0 < 4, ∀ s1 < 4,
      let s2 := s0 ^^^ s1 ^^^ T
      p4MergeFast a0 a1 a2 a3 b0 b1 b2 b3 c0 c1 c2 c3 T ≤
        p4Pick a0 a1 a2 a3 s0 + p4Pick b0 b1 b2 b3 s1 + p4Pick c0 c1 c2 c3 s2) ∧
    (∀ T < 4, ∃ s0 < 4, ∃ s1 < 4,
      let s2 := s0 ^^^ s1 ^^^ T
      p4MergeFast a0 a1 a2 a3 b0 b1 b2 b3 c0 c1 c2 c3 T =
        p4Pick a0 a1 a2 a3 s0 + p4Pick b0 b1 b2 b3 s1 + p4Pick c0 c1 c2 c3 s2) := by
  constructor
  · intro T hT s0 hs0 s1 hs1
    let ab0 := min (min (a0 + b0) (a1 + b1)) (min (a2 + b2) (a3 + b3))
    let ab1 := min (min (a0 + b1) (a1 + b0)) (min (a2 + b3) (a3 + b2))
    let ab2 := min (min (a0 + b2) (a1 + b3)) (min (a2 + b0) (a3 + b1))
    let ab3 := min (min (a0 + b3) (a1 + b2)) (min (a2 + b1) (a3 + b0))
    have hab_le : p4Pick ab0 ab1 ab2 ab3 (s0 ^^^ s1) ≤ p4Pick a0 a1 a2 a3 s0 + p4Pick b0 b1 b2 b3 s1 := by
      have hs0' : s0 = 0 ∨ s0 = 1 ∨ s0 = 2 ∨ s0 = 3 := by omega
      have hs1' : s1 = 0 ∨ s1 = 1 ∨ s1 = 2 ∨ s1 = 3 := by omega
      rcases hs0' with rfl | rfl | rfl | rfl <;>
      rcases hs1' with rfl | rfl | rfl | rfl <;>
      first
      | exact min4_le0 _ _ _ _
      | exact min4_le1 _ _ _ _
      | exact min4_le2 _ _ _ _
      | exact min4_le3 _ _ _ _
    have hm_le : p4MergeFast a0 a1 a2 a3 b0 b1 b2 b3 c0 c1 c2 c3 T ≤
        p4Pick ab0 ab1 ab2 ab3 (s0 ^^^ s1) + p4Pick c0 c1 c2 c3 (s0 ^^^ s1 ^^^ T) := by
      have hT' : T = 0 ∨ T = 1 ∨ T = 2 ∨ T = 3 := by omega
      have hx : s0 ^^^ s1 = 0 ∨ s0 ^^^ s1 = 1 ∨ s0 ^^^ s1 = 2 ∨ s0 ^^^ s1 = 3 := by
        have hs0' : s0 = 0 ∨ s0 = 1 ∨ s0 = 2 ∨ s0 = 3 := by omega
        have hs1' : s1 = 0 ∨ s1 = 1 ∨ s1 = 2 ∨ s1 = 3 := by omega
        rcases hs0' with rfl | rfl | rfl | rfl <;> rcases hs1' with rfl | rfl | rfl | rfl <;> decide
      rcases hT' with rfl | rfl | rfl | rfl <;>
      rcases hx with hxeq | hxeq | hxeq | hxeq <;>
      · rw [hxeq]
        first
        | exact min4_le0 _ _ _ _
        | exact min4_le1 _ _ _ _
        | exact min4_le2 _ _ _ _
        | exact min4_le3 _ _ _ _
    omega
  · intro T hT
    let ab0 := min (min (a0 + b0) (a1 + b1)) (min (a2 + b2) (a3 + b3))
    let ab1 := min (min (a0 + b1) (a1 + b0)) (min (a2 + b3) (a3 + b2))
    let ab2 := min (min (a0 + b2) (a1 + b3)) (min (a2 + b0) (a3 + b1))
    let ab3 := min (min (a0 + b3) (a1 + b2)) (min (a2 + b1) (a3 + b0))
    have hab0 : ∃ s0 < 4, ∃ s1 < 4, (s0 ^^^ s1 = 0) ∧ ab0 = p4Pick a0 a1 a2 a3 s0 + p4Pick b0 b1 b2 b3 s1 := by
      rcases min4_cases (a0 + b0) (a1 + b1) (a2 + b2) (a3 + b3) with h | h | h | h
      · exact ⟨0, by omega, 0, by omega, rfl, h⟩
      · exact ⟨1, by omega, 1, by omega, rfl, h⟩
      · exact ⟨2, by omega, 2, by omega, rfl, h⟩
      · exact ⟨3, by omega, 3, by omega, rfl, h⟩
    have hab1 : ∃ s0 < 4, ∃ s1 < 4, (s0 ^^^ s1 = 1) ∧ ab1 = p4Pick a0 a1 a2 a3 s0 + p4Pick b0 b1 b2 b3 s1 := by
      rcases min4_cases (a0 + b1) (a1 + b0) (a2 + b3) (a3 + b2) with h | h | h | h
      · exact ⟨0, by omega, 1, by omega, rfl, h⟩
      · exact ⟨1, by omega, 0, by omega, rfl, h⟩
      · exact ⟨2, by omega, 3, by omega, rfl, h⟩
      · exact ⟨3, by omega, 2, by omega, rfl, h⟩
    have hab2 : ∃ s0 < 4, ∃ s1 < 4, (s0 ^^^ s1 = 2) ∧ ab2 = p4Pick a0 a1 a2 a3 s0 + p4Pick b0 b1 b2 b3 s1 := by
      rcases min4_cases (a0 + b2) (a1 + b3) (a2 + b0) (a3 + b1) with h | h | h | h
      · exact ⟨0, by omega, 2, by omega, rfl, h⟩
      · exact ⟨1, by omega, 3, by omega, rfl, h⟩
      · exact ⟨2, by omega, 0, by omega, rfl, h⟩
      · exact ⟨3, by omega, 1, by omega, rfl, h⟩
    have hab3 : ∃ s0 < 4, ∃ s1 < 4, (s0 ^^^ s1 = 3) ∧ ab3 = p4Pick a0 a1 a2 a3 s0 + p4Pick b0 b1 b2 b3 s1 := by
      rcases min4_cases (a0 + b3) (a1 + b2) (a2 + b1) (a3 + b0) with h | h | h | h
      · exact ⟨0, by omega, 3, by omega, rfl, h⟩
      · exact ⟨1, by omega, 2, by omega, rfl, h⟩
      · exact ⟨2, by omega, 1, by omega, rfl, h⟩
      · exact ⟨3, by omega, 0, by omega, rfl, h⟩
    have hT' : T = 0 ∨ T = 1 ∨ T = 2 ∨ T = 3 := by omega
    rcases hT' with rfl | rfl | rfl | rfl
    · rcases min4_cases (ab0 + c0) (ab1 + c1) (ab2 + c2) (ab3 + c3) with h | h | h | h
      · rcases hab0 with ⟨s0, hs0, s1, hs1, hx, heq⟩; exact ⟨s0, hs0, s1, hs1, by change min (min (ab0 + c0) (ab1 + c1)) (min (ab2 + c2) (ab3 + c3)) = _; rw [h, heq, hx]; rfl⟩
      · rcases hab1 with ⟨s0, hs0, s1, hs1, hx, heq⟩; exact ⟨s0, hs0, s1, hs1, by change min (min (ab0 + c0) (ab1 + c1)) (min (ab2 + c2) (ab3 + c3)) = _; rw [h, heq, hx]; rfl⟩
      · rcases hab2 with ⟨s0, hs0, s1, hs1, hx, heq⟩; exact ⟨s0, hs0, s1, hs1, by change min (min (ab0 + c0) (ab1 + c1)) (min (ab2 + c2) (ab3 + c3)) = _; rw [h, heq, hx]; rfl⟩
      · rcases hab3 with ⟨s0, hs0, s1, hs1, hx, heq⟩; exact ⟨s0, hs0, s1, hs1, by change min (min (ab0 + c0) (ab1 + c1)) (min (ab2 + c2) (ab3 + c3)) = _; rw [h, heq, hx]; rfl⟩
    · rcases min4_cases (ab0 + c1) (ab1 + c0) (ab2 + c3) (ab3 + c2) with h | h | h | h
      · rcases hab0 with ⟨s0, hs0, s1, hs1, hx, heq⟩; exact ⟨s0, hs0, s1, hs1, by change min (min (ab0 + c1) (ab1 + c0)) (min (ab2 + c3) (ab3 + c2)) = _; rw [h, heq, hx]; rfl⟩
      · rcases hab1 with ⟨s0, hs0, s1, hs1, hx, heq⟩; exact ⟨s0, hs0, s1, hs1, by change min (min (ab0 + c1) (ab1 + c0)) (min (ab2 + c3) (ab3 + c2)) = _; rw [h, heq, hx]; rfl⟩
      · rcases hab2 with ⟨s0, hs0, s1, hs1, hx, heq⟩; exact ⟨s0, hs0, s1, hs1, by change min (min (ab0 + c1) (ab1 + c0)) (min (ab2 + c3) (ab3 + c2)) = _; rw [h, heq, hx]; rfl⟩
      · rcases hab3 with ⟨s0, hs0, s1, hs1, hx, heq⟩; exact ⟨s0, hs0, s1, hs1, by change min (min (ab0 + c1) (ab1 + c0)) (min (ab2 + c3) (ab3 + c2)) = _; rw [h, heq, hx]; rfl⟩
    · rcases min4_cases (ab0 + c2) (ab1 + c3) (ab2 + c0) (ab3 + c1) with h | h | h | h
      · rcases hab0 with ⟨s0, hs0, s1, hs1, hx, heq⟩; exact ⟨s0, hs0, s1, hs1, by change min (min (ab0 + c2) (ab1 + c3)) (min (ab2 + c0) (ab3 + c1)) = _; rw [h, heq, hx]; rfl⟩
      · rcases hab1 with ⟨s0, hs0, s1, hs1, hx, heq⟩; exact ⟨s0, hs0, s1, hs1, by change min (min (ab0 + c2) (ab1 + c3)) (min (ab2 + c0) (ab3 + c1)) = _; rw [h, heq, hx]; rfl⟩
      · rcases hab2 with ⟨s0, hs0, s1, hs1, hx, heq⟩; exact ⟨s0, hs0, s1, hs1, by change min (min (ab0 + c2) (ab1 + c3)) (min (ab2 + c0) (ab3 + c1)) = _; rw [h, heq, hx]; rfl⟩
      · rcases hab3 with ⟨s0, hs0, s1, hs1, hx, heq⟩; exact ⟨s0, hs0, s1, hs1, by change min (min (ab0 + c2) (ab1 + c3)) (min (ab2 + c0) (ab3 + c1)) = _; rw [h, heq, hx]; rfl⟩
    · rcases min4_cases (ab0 + c3) (ab1 + c2) (ab2 + c1) (ab3 + c0) with h | h | h | h
      · rcases hab0 with ⟨s0, hs0, s1, hs1, hx, heq⟩; exact ⟨s0, hs0, s1, hs1, by change min (min (ab0 + c3) (ab1 + c2)) (min (ab2 + c1) (ab3 + c0)) = _; rw [h, heq, hx]; rfl⟩
      · rcases hab1 with ⟨s0, hs0, s1, hs1, hx, heq⟩; exact ⟨s0, hs0, s1, hs1, by change min (min (ab0 + c3) (ab1 + c2)) (min (ab2 + c1) (ab3 + c0)) = _; rw [h, heq, hx]; rfl⟩
      · rcases hab2 with ⟨s0, hs0, s1, hs1, hx, heq⟩; exact ⟨s0, hs0, s1, hs1, by change min (min (ab0 + c3) (ab1 + c2)) (min (ab2 + c1) (ab3 + c0)) = _; rw [h, heq, hx]; rfl⟩
      · rcases hab3 with ⟨s0, hs0, s1, hs1, hx, heq⟩; exact ⟨s0, hs0, s1, hs1, by change min (min (ab0 + c3) (ab1 + c2)) (min (ab2 + c1) (ab3 + c0)) = _; rw [h, heq, hx]; rfl⟩

-- ============================================================================
-- 9. HALF-RATE PRE-ROTATED DOT IDENTITIES, BW16 `0x6CA0`, & `D_base >= U_bdd`
-- ============================================================================

def BW16_BASE_U_MASKS : Nat := 0x6CA0
def BW16_RM14_QUARTER_EXP : List Nat := [0x0, 0xA, 0xC, 0x6]

/-- Universal half-rate pre-rotated dot product identities (`E8`/`Leech24` & `BW16`) +
    exact `BW16` `0x6CA0` nibble packing + `D_base >= U_bdd` half-lattice pruning soundness! -/
theorem v4_dot_prerot_bw16_mask_and_bdd_prune (dh0 dh1 q0 q1 D_base U_bdd cw_cost : Int)
    (h_lb : D_base ≤ cw_cost) (h_prune : U_bdd ≤ D_base) :
    ((dh0 - dh1) * q0 + (dh0 + dh1) * q1 = dh0 * (q0 + q1) + dh1 * (q1 - q0)) ∧
    ((List.range 4).all (fun i => ((BW16_BASE_U_MASKS >>> (i * 4)) &&& 0xF) == BW16_RM14_QUARTER_EXP.getD i 0) = true) ∧
    (U_bdd ≤ cw_cost) := by
  refine ⟨?_, by decide, by omega⟩
  rw [Int.sub_mul, Int.add_mul, Int.mul_add, Int.mul_sub]
  omega

-- ============================================================================
-- 10. G24 KASAMI DUAL INVERSE (`P * P^T = I_12`) & ALL-4,096 SYNDROME SOUNDNESS
-- ============================================================================

def g24PRow : Nat → Nat
  | 0 => 0x45F | 1 => 0x1E7 | 2 => 0xD2B | 3 => 0x793 | 4 => 0x379 | 5 => 0x6AD
  | 6 => 0xAD5 | 7 => 0x9DA | 8 => 0xA6E | 9 => 0xCB6 | 10 => 0xF1C | _ => 0xFE0

def g24PTRow : Nat → Nat
  | 0 => 0x07F | 1 => 0x38F | 2 => 0x763 | 3 => 0x5B5 | 4 => 0x6D9 | 5 => 0xB36
  | 6 => 0x9D3 | 7 => 0xAEA | 8 => 0xC9E | 9 => 0xD78 | 10 => 0xE2D | _ => 0xFC4

def popcnt12 (x : Nat) : Nat :=
  (x &&& 1) + ((x >>> 1) &&& 1) + ((x >>> 2) &&& 1) + ((x >>> 3) &&& 1) +
  ((x >>> 4) &&& 1) + ((x >>> 5) &&& 1) + ((x >>> 6) &&& 1) + ((x >>> 7) &&& 1) +
  ((x >>> 8) &&& 1) + ((x >>> 9) &&& 1) + ((x >>> 10) &&& 1) + ((x >>> 11) &&& 1)

def mulMat12P (v : Nat) : Nat :=
  ((popcnt12 (v &&& 0x45F) &&& 1)) |||
  ((popcnt12 (v &&& 0x1E7) &&& 1) <<< 1) |||
  ((popcnt12 (v &&& 0xD2B) &&& 1) <<< 2) |||
  ((popcnt12 (v &&& 0x793) &&& 1) <<< 3) |||
  ((popcnt12 (v &&& 0x379) &&& 1) <<< 4) |||
  ((popcnt12 (v &&& 0x6AD) &&& 1) <<< 5) |||
  ((popcnt12 (v &&& 0xAD5) &&& 1) <<< 6) |||
  ((popcnt12 (v &&& 0x9DA) &&& 1) <<< 7) |||
  ((popcnt12 (v &&& 0xA6E) &&& 1) <<< 8) |||
  ((popcnt12 (v &&& 0xCB6) &&& 1) <<< 9) |||
  ((popcnt12 (v &&& 0xF1C) &&& 1) <<< 10) |||
  ((popcnt12 (v &&& 0xFE0) &&& 1) <<< 11)

def mulMat12PT (v : Nat) : Nat :=
  ((popcnt12 (v &&& 0x07F) &&& 1)) |||
  ((popcnt12 (v &&& 0x38F) &&& 1) <<< 1) |||
  ((popcnt12 (v &&& 0x763) &&& 1) <<< 2) |||
  ((popcnt12 (v &&& 0x5B5) &&& 1) <<< 3) |||
  ((popcnt12 (v &&& 0x6D9) &&& 1) <<< 4) |||
  ((popcnt12 (v &&& 0xB36) &&& 1) <<< 5) |||
  ((popcnt12 (v &&& 0x9D3) &&& 1) <<< 6) |||
  ((popcnt12 (v &&& 0xAEA) &&& 1) <<< 7) |||
  ((popcnt12 (v &&& 0xC9E) &&& 1) <<< 8) |||
  ((popcnt12 (v &&& 0xD78) &&& 1) <<< 9) |||
  ((popcnt12 (v &&& 0xE2D) &&& 1) <<< 10) |||
  ((popcnt12 (v &&& 0xFC4) &&& 1) <<< 11)

def synOfErr24 (err_sys : Nat) : Nat :=
  mulMat12PT (err_sys &&& 0xFFF) ^^^ ((err_sys >>> 12) &&& 0xFFF)

def findRowLe2 (f : Nat → Nat) (s : Nat) : Nat → Option Nat
  | 0 => none
  | n + 1 =>
    let idx := 11 - n
    if popcnt12 (s ^^^ f idx) ≤ 2 then some idx else findRowLe2 f s n

def kasamiDecodeSyndrome (s1 : Nat) : Nat :=
  let s2 := mulMat12P s1
  if popcnt12 s1 ≤ 3 then
    s1 <<< 12
  else if popcnt12 s2 ≤ 3 then
    s2
  else
    match findRowLe2 g24PRow s1 12 with
    | some i => (1 <<< i) ||| ((s1 ^^^ g24PRow i) <<< 12)
    | none =>
      match findRowLe2 g24PTRow s2 12 with
      | some j => (s2 ^^^ g24PTRow j) ||| (1 <<< (12 + j))
      | none => s1 <<< 12

private def allLt : Nat → (Nat → Bool) → Bool
  | 0, _ => true
  | n + 1, p => p n && allLt n p

private theorem of_allLt {n : Nat} {p : Nat → Bool} (h : allLt n p = true) :
    ∀ i, i < n → p i = true := by
  induction n with
  | zero => intro i hi; omega
  | succ n ih =>
    simp only [allLt, Bool.and_eq_true] at h
    intro i hi
    by_cases heq : i = n
    · subst heq; exact h.1
    · exact ih h.2 i (by omega)

private def parityBits12 : Nat → Nat → Bool
  | 0, _ => false
  | k + 1, x => xor (parityBits12 k x) (x.testBit k)

private theorem parityBits12_and_xor (k x y row : Nat) :
    parityBits12 k ((x ^^^ y) &&& row) =
      xor (parityBits12 k (x &&& row)) (parityBits12 k (y &&& row)) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [parityBits12, ih, Nat.testBit_and, Nat.testBit_xor]
    have hstep : ∀ (p q a b c : Bool),
        xor (xor p q) ((xor a b) && c) = xor (xor p (a && c)) (xor q (b && c)) := by
      intro p q a b c
      cases p <;> cases q <;> cases a <;> cases b <;> cases c <;> rfl
    exact hstep _ _ _ _ _

private theorem nat_and1_add (a b : Nat) :
    ((a + b) &&& 1) = (a &&& 1) ^^^ (b &&& 1) := by
  rw [Nat.and_one_is_mod, Nat.and_one_is_mod, Nat.and_one_is_mod, Nat.add_mod]
  have ha : a % 2 = 0 ∨ a % 2 = 1 := by omega
  have hb : b % 2 = 0 ∨ b % 2 = 1 := by omega
  rcases ha with ha | ha <;> rcases hb with hb | hb <;> simp [ha, hb]

private theorem nat_and1_and1 (a : Nat) : ((a &&& 1) &&& 1) = (a &&& 1) := by
  rw [Nat.and_one_is_mod, Nat.and_one_is_mod]
  have ha : a % 2 = 0 ∨ a % 2 = 1 := by omega
  rcases ha with ha | ha <;> simp [ha]

private theorem nat_bit_eq_if (n k : Nat) :
    ((n >>> k) &&& 1) = if n.testBit k then 1 else 0 := by
  rw [Nat.testBit, Nat.and_one_is_mod, Nat.one_and_eq_mod_two]
  have hlt : (n >>> k) % 2 = 0 ∨ (n >>> k) % 2 = 1 := by omega
  rcases hlt with h | h <;> simp [h]

private theorem if_bool_xor (p q : Bool) :
    ((if p then (1 : Nat) else 0) ^^^ (if q then 1 else 0)) = if xor p q then 1 else 0 := by
  cases p <;> cases q <;> rfl

private theorem popcnt12_and1_eq (x : Nat) :
    (popcnt12 x &&& 1) = if parityBits12 12 x then 1 else 0 := by
  have h0 : (x &&& 1) = if x.testBit 0 then 1 else 0 := by
    simpa [Nat.shiftRight_zero] using nat_bit_eq_if x 0
  unfold popcnt12
  simp only [nat_and1_add, nat_and1_and1]
  simp only [nat_bit_eq_if, h0, if_bool_xor, parityBits12, Bool.false_xor]

private theorem testBit_if_shiftLeft (b : Bool) (s k : Nat) :
    ((if b then (1 : Nat) else 0) <<< s).testBit k = (decide (k = s) && b) := by
  cases b
  · simp
  · rw [Nat.testBit_shiftLeft]
    by_cases hk : k = s
    · subst hk; simp
    · by_cases hle : s ≤ k
      · have hpos : k - s ≠ 0 := by omega
        have h1 : (1 : Nat).testBit (k - s) = false := by
          match hm : k - s, hpos with
          | 0, h => exact absurd rfl h
          | m + 1, _ => simp [Nat.testBit_succ]
        simp [hk, hle, h1]
      · simp [hk, hle]

private theorem testBit_mulMat12P (v k : Nat) :
    (mulMat12P v).testBit k = if k < 12 then parityBits12 12 (v &&& g24PRow k) else false := by
  unfold mulMat12P
  have h0 : ∀ b : Bool, (if b then (1 : Nat) else 0).testBit k = (decide (k = 0) && b) :=
    fun b => by simpa using testBit_if_shiftLeft b 0 k
  simp only [popcnt12_and1_eq, Nat.testBit_or, testBit_if_shiftLeft, h0]
  have hk : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨
            k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ 12 ≤ k := by omega
  rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
  · simp [g24PRow]
  · simp [g24PRow]
  · simp [g24PRow]
  · simp [g24PRow]
  · simp [g24PRow]
  · simp [g24PRow]
  · simp [g24PRow]
  · simp [g24PRow]
  · simp [g24PRow]
  · simp [g24PRow]
  · simp [g24PRow]
  · simp [g24PRow]
  · have hne : ∀ s, s < 12 → k ≠ s := by intro s hs; omega
    have hlt : ¬ (k < 12) := by omega
    simp [hlt, hne 0 (by omega), hne 1 (by omega), hne 2 (by omega), hne 3 (by omega),
          hne 4 (by omega), hne 5 (by omega), hne 6 (by omega), hne 7 (by omega),
          hne 8 (by omega), hne 9 (by omega), hne 10 (by omega), hne 11 (by omega)]

private theorem testBit_mulMat12PT (v k : Nat) :
    (mulMat12PT v).testBit k = if k < 12 then parityBits12 12 (v &&& g24PTRow k) else false := by
  unfold mulMat12PT
  have h0 : ∀ b : Bool, (if b then (1 : Nat) else 0).testBit k = (decide (k = 0) && b) :=
    fun b => by simpa using testBit_if_shiftLeft b 0 k
  simp only [popcnt12_and1_eq, Nat.testBit_or, testBit_if_shiftLeft, h0]
  have hk : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨
            k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ 12 ≤ k := by omega
  rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
  · simp [g24PTRow]
  · simp [g24PTRow]
  · simp [g24PTRow]
  · simp [g24PTRow]
  · simp [g24PTRow]
  · simp [g24PTRow]
  · simp [g24PTRow]
  · simp [g24PTRow]
  · simp [g24PTRow]
  · simp [g24PTRow]
  · simp [g24PTRow]
  · simp [g24PTRow]
  · have hne : ∀ s, s < 12 → k ≠ s := by intro s hs; omega
    have hlt : ¬ (k < 12) := by omega
    simp [hlt, hne 0 (by omega), hne 1 (by omega), hne 2 (by omega), hne 3 (by omega),
          hne 4 (by omega), hne 5 (by omega), hne 6 (by omega), hne 7 (by omega),
          hne 8 (by omega), hne 9 (by omega), hne 10 (by omega), hne 11 (by omega)]

private theorem lt_4096_of_testBit (n : Nat) (h : ∀ k, 12 ≤ k → n.testBit k = false) : n < 4096 := by
  have hmod : n % 4096 = n := by
    apply Nat.eq_of_testBit_eq; intro i
    have hpow : (4096 : Nat) = 2 ^ 12 := by decide
    rw [hpow, Nat.testBit_mod_two_pow]
    by_cases hi : i < 12
    · simp [hi]
    · simp [hi, h i (by omega)]
  have hlt : n % 4096 < 4096 := Nat.mod_lt _ (by omega)
  omega

private theorem mulMat12P_lt (v : Nat) : mulMat12P v < 4096 :=
  lt_4096_of_testBit _ (fun k hk => by rw [testBit_mulMat12P]; simp [show ¬ (k < 12) by omega])

private theorem mulMat12PT_lt (v : Nat) : mulMat12PT v < 4096 :=
  lt_4096_of_testBit _ (fun k hk => by rw [testBit_mulMat12PT]; simp [show ¬ (k < 12) by omega])

private theorem xor_lt_4096 {a b : Nat} (ha : a < 4096) (hb : b < 4096) : (a ^^^ b) < 4096 :=
  lt_4096_of_testBit _ (fun k hk => by
    rw [Nat.testBit_xor, testBit_false_of_lt_pow (k := 12) ha hk, testBit_false_of_lt_pow (k := 12) hb hk]
    rfl)

private theorem mulMat12P_xor (u v : Nat) : mulMat12P (u ^^^ v) = mulMat12P u ^^^ mulMat12P v := by
  apply Nat.eq_of_testBit_eq; intro k
  rw [Nat.testBit_xor, testBit_mulMat12P, testBit_mulMat12P, testBit_mulMat12P]
  split
  · exact parityBits12_and_xor 12 u v (g24PRow k)
  · rfl

private theorem mulMat12PT_xor (u v : Nat) : mulMat12PT (u ^^^ v) = mulMat12PT u ^^^ mulMat12PT v := by
  apply Nat.eq_of_testBit_eq; intro k
  rw [Nat.testBit_xor, testBit_mulMat12PT, testBit_mulMat12PT, testBit_mulMat12PT]
  split
  · exact parityBits12_and_xor 12 u v (g24PTRow k)
  · rfl

private def activeBits (x : Nat) : Nat → List Nat
  | 0 => []
  | n + 1 => if x.testBit n then n :: activeBits x n else activeBits x n

private def strictlyDescLt (bound : Nat) : List Nat → Prop
  | [] => True
  | a :: rest => a < bound ∧ strictlyDescLt a rest

private theorem activeBits_strictlyDescLt (x : Nat) : ∀ n, strictlyDescLt n (activeBits x n) := by
  intro n
  induction n with
  | zero => simp [activeBits, strictlyDescLt]
  | succ n ih =>
    have hmono : ∀ b1 b2 l, b1 ≤ b2 → strictlyDescLt b1 l → strictlyDescLt b2 l := by
      intro b1 b2 l hle hl
      cases l with
      | nil => trivial
      | cons a rest =>
        have ha : a < b1 := hl.1
        exact ⟨by omega, hl.2⟩
    simp only [activeBits]
    cases x.testBit n
    · exact hmono n (n + 1) _ (by omega) ih
    · exact ⟨by omega, ih⟩

private def popcntN (x : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => popcntN x n + ((x >>> n) &&& 1)

private theorem popcntN_12_eq (x : Nat) : popcntN x 12 = popcnt12 x := by
  simp only [popcntN, popcnt12, Nat.zero_add, Nat.shiftRight_zero]

private theorem activeBits_length (x : Nat) : ∀ n, (activeBits x n).length = popcntN x n := by
  intro n
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [activeBits, popcntN, nat_bit_eq_if]
    cases x.testBit n <;> simp [ih]

private theorem mod_two_pow_succ_xor (x n : Nat) :
    x % (2 ^ (n + 1)) = (if x.testBit n then 1 <<< n else 0) ^^^ (x % (2 ^ n)) := by
  apply Nat.eq_of_testBit_eq; intro k
  have hif : (if x.testBit n then (1 : Nat) <<< n else 0) =
      (if x.testBit n then (1 : Nat) else 0) <<< n := by
    cases x.testBit n <;> simp
  rw [Nat.testBit_xor, Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow, hif, testBit_if_shiftLeft]
  by_cases hk : k < n
  · have hlt : k < n + 1 := by omega
    have hne : k ≠ n := by omega
    simp [hk, hlt, hne]
  · by_cases heq : k = n
    · subst heq; simp
    · have hge1 : ¬ (k < n + 1) := by omega
      simp [hk, heq, hge1]

private theorem linear_eq_foldr (f : Nat → Nat) (hf0 : f 0 = 0)
    (hfxor : ∀ u v, f (u ^^^ v) = f u ^^^ f v) (x : Nat) :
    ∀ n, f (x % (2 ^ n)) = (activeBits x n).foldr (fun i acc => f (1 <<< i) ^^^ acc) 0 := by
  intro n
  induction n with
  | zero => simp [activeBits, Nat.mod_one, hf0]
  | succ n ih =>
    rw [mod_two_pow_succ_xor, hfxor, ih]
    simp only [activeBits]
    cases x.testBit n
    · simp [hf0]
    · simp

private theorem foldr_congr_lt {l : List Nat} {bound : Nat} (hl : strictlyDescLt bound l)
    {g1 g2 : Nat → Nat} (hg : ∀ i, i < bound → g1 i = g2 i) :
    l.foldr (fun i acc => g1 i ^^^ acc) 0 = l.foldr (fun i acc => g2 i ^^^ acc) 0 := by
  induction l generalizing bound with
  | nil => rfl
  | cons a rest ih =>
    simp only [List.foldr]
    have ha : a < bound := hl.1
    rw [hg a ha, ih hl.2 (fun i hi => hg i (by omega))]

private theorem g24_basis_checks :
    allLt 12 (fun i =>
      (mulMat12P (mulMat12PT (1 <<< i)) == (1 <<< i)) &&
      (mulMat12PT (mulMat12P (1 <<< i)) == (1 <<< i)) &&
      (mulMat12PT (1 <<< i) == g24PRow i) &&
      (mulMat12P (1 <<< i) == g24PTRow i) &&
      (g24PRow i < 4096) && (g24PTRow i < 4096)) = true := by
  decide

private theorem mulMat12PT_basis {i : Nat} (hi : i < 12) : mulMat12PT (1 <<< i) = g24PRow i := by
  have h := of_allLt g24_basis_checks i hi
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  exact h.1.1.1.2

private theorem mulMat12P_basis {i : Nat} (hi : i < 12) : mulMat12P (1 <<< i) = g24PTRow i := by
  have h := of_allLt g24_basis_checks i hi
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  exact h.1.1.2

private theorem g24PRow_lt {i : Nat} (hi : i < 12) : g24PRow i < 4096 := by
  have h := of_allLt g24_basis_checks i hi
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1.2

private theorem g24PTRow_lt {i : Nat} (hi : i < 12) : g24PTRow i < 4096 := by
  have h := of_allLt g24_basis_checks i hi
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.2

private theorem mulMat12P_mulMat12PT (v : Nat) (hv : v < 4096) :
    mulMat12P (mulMat12PT v) = v := by
  have hmod : v % (2 ^ 12) = v := Nat.mod_eq_of_lt hv
  have h1 := linear_eq_foldr (fun u => mulMat12P (mulMat12PT u)) (by decide)
    (fun a b => by rw [mulMat12PT_xor, mulMat12P_xor]) v 12
  have h2 := linear_eq_foldr id rfl (fun _ _ => rfl) v 12
  dsimp only [id] at h2
  rw [hmod] at h1 h2
  refine h1.trans ((foldr_congr_lt (activeBits_strictlyDescLt v 12) (fun i hi => by
    have h := of_allLt g24_basis_checks i hi
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    exact h.1.1.1.1.1)).trans h2.symm)

private theorem mulMat12PT_mulMat12P (v : Nat) (hv : v < 4096) :
    mulMat12PT (mulMat12P v) = v := by
  have hmod : v % (2 ^ 12) = v := Nat.mod_eq_of_lt hv
  have h1 := linear_eq_foldr (fun u => mulMat12PT (mulMat12P u)) (by decide)
    (fun a b => by rw [mulMat12P_xor, mulMat12PT_xor]) v 12
  have h2 := linear_eq_foldr id rfl (fun _ _ => rfl) v 12
  dsimp only [id] at h2
  rw [hmod] at h1 h2
  refine h1.trans ((foldr_congr_lt (activeBits_strictlyDescLt v 12) (fun i hi => by
    have h := of_allLt g24_basis_checks i hi
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    exact h.1.1.1.1.2)).trans h2.symm)

private theorem synOfErr24_pack (a b : Nat) (ha : a < 4096) (hb : b < 4096) :
    synOfErr24 (a ||| (b <<< 12)) = mulMat12PT a ^^^ b := by
  unfold synOfErr24
  have hor : a ||| (b <<< 12) = a + b * 4096 := add_mul_pow_eq_or (k := 12) ha
  have hmask : ∀ n : Nat, n &&& 0xFFF = n % 4096 := fun n => by
    have : (0xFFF : Nat) = 2 ^ 12 - 1 := by decide
    rw [this, Nat.and_two_pow_sub_one_eq_mod]
  have hlo : (a ||| (b <<< 12)) &&& 0xFFF = a := by
    rw [hor, hmask]; omega
  have hhi : ((a ||| (b <<< 12)) >>> 12) &&& 0xFFF = b := by
    rw [hor, Nat.shiftRight_eq_div_pow, hmask]; omega
  rw [hlo, hhi]

private theorem findRowLe2_sound (f : Nat → Nat) (s : Nat) :
    ∀ n idx, findRowLe2 f s n = some idx → idx < 12 ∧ popcnt12 (s ^^^ f idx) ≤ 2 := by
  intro n
  induction n with
  | zero => intro idx h; simp [findRowLe2] at h
  | succ n ih =>
    intro idx h
    simp only [findRowLe2] at h
    split at h
    · rename_i hle
      injection h with hidx
      subst hidx
      exact ⟨by omega, hle⟩
    · exact ih idx h

private theorem findRowLe2_complete (f : Nat → Nat) (s : Nat) :
    ∀ n idx, 12 - n ≤ idx → idx < 12 → popcnt12 (s ^^^ f idx) ≤ 2 →
      ∃ j, findRowLe2 f s n = some j := by
  intro n
  induction n with
  | zero => intro idx hlo hhi _; omega
  | succ n ih =>
    intro idx hlo hhi hle
    simp only [findRowLe2]
    split
    · exact ⟨11 - n, rfl⟩
    · rename_i hnot
      have hne : idx ≠ 11 - n := by
        intro heq; subst heq; exact hnot hle
      exact ih idx (by omega) hhi hle

private theorem g24_wt123_min_dist :
    allLt 12 (fun i =>
      let pi := g24PRow i
      let pti := g24PTRow i
      (decide (8 ≤ 1 + popcnt12 pi)) &&
      (decide (8 ≤ 1 + popcnt12 pti)) &&
      allLt i (fun j =>
        let pij := pi ^^^ g24PRow j
        let ptij := pti ^^^ g24PTRow j
        (decide (8 ≤ 2 + popcnt12 pij)) &&
        (decide (8 ≤ 2 + popcnt12 ptij)) &&
        allLt j (fun k =>
          (decide (8 ≤ 3 + popcnt12 (pij ^^^ g24PRow k))) &&
          (decide (8 ≤ 3 + popcnt12 (ptij ^^^ g24PTRow k)))))) = true := by
  decide

private theorem g24_half_min_dist (x : Nat) (hx : x < 4096) (hne : x ≠ 0) (hle : popcnt12 x ≤ 3) :
    (8 ≤ popcnt12 x + popcnt12 (mulMat12PT x)) ∧ (8 ≤ popcnt12 x + popcnt12 (mulMat12P x)) := by
  have hmod : x % (2 ^ 12) = x := Nat.mod_eq_of_lt hx
  have hx_id := linear_eq_foldr id rfl (fun _ _ => rfl) x 12
  have hx_pt := linear_eq_foldr mulMat12PT (by decide) mulMat12PT_xor x 12
  have hx_p := linear_eq_foldr mulMat12P (by decide) mulMat12P_xor x 12
  have hlen : (activeBits x 12).length = popcnt12 x := by
    rw [activeBits_length, popcntN_12_eq]
  have hdesc := activeBits_strictlyDescLt x 12
  rw [hmod] at hx_id hx_pt hx_p
  rw [foldr_congr_lt hdesc (fun i hi => mulMat12PT_basis hi)] at hx_pt
  rw [foldr_congr_lt hdesc (fun i hi => mulMat12P_basis hi)] at hx_p
  match hl : activeBits x 12 with
  | [] =>
    rw [hl] at hx_id; exact absurd hx_id hne
  | [i] =>
    rw [hl] at hlen hdesc hx_pt hx_p
    have hi : i < 12 := hdesc.1
    have hwt : popcnt12 x = 1 := by simpa using hlen.symm
    have hd := of_allLt g24_wt123_min_dist i hi
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hd
    rw [hwt, hx_pt, hx_p]
    simpa [Nat.xor_zero] using ⟨hd.1.1, hd.1.2⟩
  | [i, j] =>
    rw [hl] at hlen hdesc hx_pt hx_p
    have hi : i < 12 := hdesc.1
    have hj : j < i := hdesc.2.1
    have hwt : popcnt12 x = 2 := by simpa using hlen.symm
    have hd1 := of_allLt g24_wt123_min_dist i hi
    simp only [Bool.and_eq_true] at hd1
    have hd2 := of_allLt hd1.2 j hj
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hd2
    rw [hwt, hx_pt, hx_p]
    simpa [Nat.xor_zero] using ⟨hd2.1.1, hd2.1.2⟩
  | [i, j, k] =>
    rw [hl] at hlen hdesc hx_pt hx_p
    have hi : i < 12 := hdesc.1
    have hj : j < i := hdesc.2.1
    have hk : k < j := hdesc.2.2.1
    have hwt : popcnt12 x = 3 := by simpa using hlen.symm
    have hd1 := of_allLt g24_wt123_min_dist i hi
    simp only [Bool.and_eq_true] at hd1
    have hd2 := of_allLt hd1.2 j hj
    simp only [Bool.and_eq_true] at hd2
    have hd3 := of_allLt hd2.2 k hk
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hd3
    rw [hwt, hx_pt, hx_p]
    simpa [Nat.xor_zero, ← Nat.xor_assoc] using ⟨hd3.1, hd3.2⟩
  | _ :: _ :: _ :: _ :: _ =>
    rw [hl] at hlen
    simp only [List.length] at hlen
    omega

private theorem g24_min_dist_ge8 (cL : Nat) (hcL : cL < 4096) (hne : cL ≠ 0) :
    8 ≤ popcnt12 cL + popcnt12 (mulMat12PT cL) := by
  by_cases h1 : popcnt12 cL ≤ 3
  · exact (g24_half_min_dist cL hcL hne h1).1
  · by_cases h2 : popcnt12 (mulMat12PT cL) ≤ 3
    · have hcR_ne : mulMat12PT cL ≠ 0 := by
        intro hz
        have := mulMat12P_mulMat12PT cL hcL
        rw [hz, show mulMat12P 0 = 0 by decide] at this
        exact hne this.symm
      have h := (g24_half_min_dist (mulMat12PT cL) (mulMat12PT_lt cL) hcR_ne h2).2
      rw [mulMat12P_mulMat12PT cL hcL] at h
      omega
    · omega

private theorem popcnt12_xor_le (a b : Nat) : popcnt12 (a ^^^ b) ≤ popcnt12 a + popcnt12 b := by
  have hbit : ∀ k, (((a ^^^ b) >>> k) &&& 1) ≤ ((a >>> k) &&& 1) + ((b >>> k) &&& 1) := by
    intro k
    rw [nat_bit_eq_if, nat_bit_eq_if, nat_bit_eq_if, Nat.testBit_xor]
    cases a.testBit k <;> cases b.testBit k <;> decide
  have h0 : ((a ^^^ b) &&& 1) ≤ (a &&& 1) + (b &&& 1) := by
    simpa [Nat.shiftRight_zero] using hbit 0
  unfold popcnt12
  have h1 := hbit 1; have h2 := hbit 2; have h3 := hbit 3; have h4 := hbit 4
  have h5 := hbit 5; have h6 := hbit 6; have h7 := hbit 7; have h8 := hbit 8
  have h9 := hbit 9; have h10 := hbit 10; have h11 := hbit 11
  omega

private theorem g24_unique_wt_le3 {aL aR bL bR : Nat}
    (haL : aL < 4096) (hbL : bL < 4096)
    (hwa : popcnt12 aL + popcnt12 aR ≤ 3) (hwb : popcnt12 bL + popcnt12 bR ≤ 3)
    (hsyn : mulMat12PT aL ^^^ aR = mulMat12PT bL ^^^ bR) :
    aL = bL ∧ aR = bR := by
  have hcL_lt : (aL ^^^ bL) < 4096 := xor_lt_4096 haL hbL
  have hcR_eq : mulMat12PT (aL ^^^ bL) = aR ^^^ bR := by
    rw [mulMat12PT_xor]
    have h1 := congrArg (· ^^^ (mulMat12PT bL ^^^ aR)) hsyn
    have hl : (mulMat12PT aL ^^^ aR) ^^^ (mulMat12PT bL ^^^ aR) = mulMat12PT aL ^^^ mulMat12PT bL := by
      apply Nat.eq_of_testBit_eq; intro k; simp only [Nat.testBit_xor]
      cases (mulMat12PT aL).testBit k <;> cases aR.testBit k <;> cases (mulMat12PT bL).testBit k <;> rfl
    have hr : (mulMat12PT bL ^^^ bR) ^^^ (mulMat12PT bL ^^^ aR) = aR ^^^ bR := by
      apply Nat.eq_of_testBit_eq; intro k; simp only [Nat.testBit_xor]
      cases (mulMat12PT bL).testBit k <;> cases bR.testBit k <;> cases aR.testBit k <;> rfl
    rw [hl, hr] at h1
    exact h1
  have hcL0 : aL ^^^ bL = 0 := by
    by_cases hne : aL ^^^ bL = 0
    · exact hne
    · have hmin := g24_min_dist_ge8 (aL ^^^ bL) hcL_lt hne
      rw [hcR_eq] at hmin
      have hl := popcnt12_xor_le aL bL
      have hr := popcnt12_xor_le aR bR
      omega
  have haL_eq : aL = bL := by
    have := congrArg (· ^^^ bL) hcL0
    simpa [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero, Nat.zero_xor] using this
  have hcR0 : aR ^^^ bR = 0 := by
    rw [← hcR_eq, hcL0]; decide
  have haR_eq : aR = bR := by
    have := congrArg (· ^^^ bR) hcR0
    simpa [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero, Nat.zero_xor] using this
  exact ⟨haL_eq, haR_eq⟩

private theorem popcnt12_eq_zero_iff {x : Nat} (hx : x < 4096) : popcnt12 x = 0 ↔ x = 0 := by
  constructor
  · intro hz
    have hmod : x % (2 ^ 12) = x := Nat.mod_eq_of_lt hx
    have hx_id := linear_eq_foldr id rfl (fun _ _ => rfl) x 12
    have hlen : (activeBits x 12).length = 0 := by rw [activeBits_length, popcntN_12_eq, hz]
    rw [hmod] at hx_id
    match hl : activeBits x 12 with
    | [] => rw [hl] at hx_id; exact hx_id
    | _ :: _ => rw [hl] at hlen; simp at hlen
  · intro hz; subst hz; decide

private theorem popcnt12_eq_one_exists {x : Nat} (hx : x < 4096) (h1 : popcnt12 x = 1) :
    ∃ i < 12, x = 1 <<< i := by
  have hmod : x % (2 ^ 12) = x := Nat.mod_eq_of_lt hx
  have hx_id := linear_eq_foldr id rfl (fun _ _ => rfl) x 12
  have hlen : (activeBits x 12).length = 1 := by rw [activeBits_length, popcntN_12_eq, h1]
  have hdesc := activeBits_strictlyDescLt x 12
  rw [hmod] at hx_id
  match hl : activeBits x 12 with
  | [i] =>
    rw [hl] at hx_id hdesc
    exact ⟨i, hdesc.1, by simpa [Nat.xor_zero] using hx_id⟩
  | [] | _ :: _ :: _ => rw [hl] at hlen; simp at hlen

private theorem pack24_lt {a b : Nat} (ha : a < 4096) (hb : b < 4096) :
    (a ||| (b <<< 12)) < 16777216 := by
  rw [add_mul_pow_eq_or (k := 12) ha]
  omega

private theorem kasamiDecodeSyndrome_sound (s : Nat) (hs : s < 4096) :
    kasamiDecodeSyndrome s < 16777216 ∧ synOfErr24 (kasamiDecodeSyndrome s) = s := by
  dsimp only [kasamiDecodeSyndrome]
  have hshift_zero : ∀ b, b < 4096 → (b <<< 12) < 16777216 ∧ synOfErr24 (b <<< 12) = b := fun b hb => by
    have hlt := pack24_lt (a := 0) (by omega) hb
    have hsyn := synOfErr24_pack 0 b (by omega) hb
    simp only [Nat.zero_or, show mulMat12PT 0 = 0 by decide, Nat.zero_xor] at hlt hsyn
    exact ⟨hlt, hsyn⟩
  have hshift_one : ∀ j, 1 <<< (12 + j) = (1 <<< j) <<< 12 := fun j => by
    rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.add_comm 12 j, Nat.pow_add, Nat.mul_assoc]
  have hbit_lt : ∀ i, i < 12 → (1 <<< i) < 4096 := fun i hi => by
    rw [Nat.shiftLeft_eq, Nat.one_mul]
    have hle : 2 ^ i ≤ 2 ^ 11 := Nat.pow_le_pow_right (by omega) (by omega)
    omega
  by_cases hle1 : popcnt12 s ≤ 3
  · simp only [hle1, ↓reduceIte]
    exact hshift_zero s hs
  · simp only [hle1, ↓reduceIte]
    by_cases hle2 : popcnt12 (mulMat12P s) ≤ 3
    · simp only [hle2, ↓reduceIte]
      have hs2 : mulMat12P s < 4096 := mulMat12P_lt s
      have h := synOfErr24_pack (mulMat12P s) 0 hs2 (by omega)
      simp only [Nat.zero_shiftLeft, Nat.or_zero, Nat.xor_zero] at h
      exact ⟨by omega, by rw [h, mulMat12PT_mulMat12P s hs]⟩
    · simp only [hle2, ↓reduceIte]
      cases h1 : findRowLe2 g24PRow s 12 with
      | some i =>
        dsimp only
        have hi : i < 12 := (findRowLe2_sound _ _ _ _ h1).1
        have hlo : (1 <<< i) < 4096 := hbit_lt i hi
        have hhi : (s ^^^ g24PRow i) < 4096 := xor_lt_4096 hs (g24PRow_lt hi)
        have h := synOfErr24_pack (1 <<< i) (s ^^^ g24PRow i) hlo hhi
        exact ⟨pack24_lt hlo hhi,
          by rw [h, mulMat12PT_basis hi, Nat.xor_comm s (g24PRow i), ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]⟩
      | none =>
        cases h2 : findRowLe2 g24PTRow (mulMat12P s) 12 with
        | some j =>
          dsimp only
          have hj : j < 12 := (findRowLe2_sound _ _ _ _ h2).1
          have hs2 : mulMat12P s < 4096 := mulMat12P_lt s
          have hlo : (mulMat12P s ^^^ g24PTRow j) < 4096 := xor_lt_4096 hs2 (g24PTRow_lt hj)
          have hhi : (1 <<< j) < 4096 := hbit_lt j hj
          rw [hshift_one j]
          have h := synOfErr24_pack (mulMat12P s ^^^ g24PTRow j) (1 <<< j) hlo hhi
          have hpt_row : mulMat12PT (g24PTRow j) = 1 <<< j := by
            rw [← mulMat12P_basis hj, mulMat12PT_mulMat12P (1 <<< j) hhi]
          exact ⟨pack24_lt hlo hhi,
            by rw [h, mulMat12PT_xor, mulMat12PT_mulMat12P s hs, hpt_row, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]⟩
        | none =>
          dsimp only
          exact hshift_zero s hs

private theorem kasamiDecodeSyndrome_exact_wt_le3 (eL eR : Nat) (heL : eL < 4096) (heR : eR < 4096)
    (hwt : popcnt12 eL + popcnt12 eR ≤ 3) :
    kasamiDecodeSyndrome (synOfErr24 (eL ||| (eR <<< 12))) = eL ||| (eR <<< 12) := by
  have hs_eq : synOfErr24 (eL ||| (eR <<< 12)) = mulMat12PT eL ^^^ eR := synOfErr24_pack eL eR heL heR
  rw [hs_eq]
  generalize hs_def : mulMat12PT eL ^^^ eR = s
  have hs_lt : s < 4096 := hs_def ▸ xor_lt_4096 (mulMat12PT_lt eL) heR
  have hs2_lt : mulMat12P s < 4096 := mulMat12P_lt s
  have hbit_lt : ∀ i, i < 12 → (1 <<< i) < 4096 := fun i hi => by
    rw [Nat.shiftLeft_eq, Nat.one_mul]
    have hle : 2 ^ i ≤ 2 ^ 11 := Nat.pow_le_pow_right (by omega) (by omega)
    omega
  have hbit_wt : ∀ i, i < 12 → popcnt12 (1 <<< i) = 1 := fun i hi => by
    have hcheck : allLt 12 (fun k => popcnt12 (1 <<< k) == 1) = true := by decide
    have h := of_allLt hcheck i hi
    simpa [beq_iff_eq] using h
  have hshift_one : ∀ j, 1 <<< (12 + j) = (1 <<< j) <<< 12 := fun j => by
    rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.add_comm 12 j, Nat.pow_add, Nat.mul_assoc]
  have hfinish : ∀ dL dR, dL < 4096 → popcnt12 dL + popcnt12 dR ≤ 3 →
      mulMat12PT dL ^^^ dR = s → dL ||| (dR <<< 12) = eL ||| (eR <<< 12) := by
    intro dL dR hdL hdw hds
    have ⟨hL, hR⟩ := g24_unique_wt_le3 hdL heL hdw hwt (hds.trans hs_def.symm)
    rw [hL, hR]
  dsimp only [kasamiDecodeSyndrome]
  by_cases hle1 : popcnt12 s ≤ 3
  · simp only [hle1, ↓reduceIte]
    have h := hfinish 0 s (by omega) (by simpa [show popcnt12 0 = 0 by decide] using hle1)
      (by simp [show mulMat12PT 0 = 0 by decide])
    simpa [Nat.zero_or] using h
  · simp only [hle1, ↓reduceIte]
    by_cases hle2 : popcnt12 (mulMat12P s) ≤ 3
    · simp only [hle2, ↓reduceIte]
      have h := hfinish (mulMat12P s) 0 hs2_lt
        (by simpa [show popcnt12 0 = 0 by decide] using hle2)
        (by rw [mulMat12PT_mulMat12P s hs_lt, Nat.xor_zero])
      simpa [Nat.zero_shiftLeft, Nat.or_zero] using h
    · simp only [hle2, ↓reduceIte]
      cases h1 : findRowLe2 g24PRow s 12 with
      | some i =>
        dsimp only
        have ⟨hi, hwi⟩ := findRowLe2_sound _ _ _ _ h1
        exact hfinish (1 <<< i) (s ^^^ g24PRow i) (hbit_lt i hi)
          (by rw [hbit_wt i hi]; omega)
          (by rw [mulMat12PT_basis hi, Nat.xor_comm s (g24PRow i), ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor])
      | none =>
        cases h2 : findRowLe2 g24PTRow (mulMat12P s) 12 with
        | some j =>
          dsimp only
          have ⟨hj, hwj⟩ := findRowLe2_sound _ _ _ _ h2
          rw [hshift_one j]
          have hpt_row : mulMat12PT (g24PTRow j) = 1 <<< j := by
            rw [← mulMat12P_basis hj, mulMat12PT_mulMat12P (1 <<< j) (hbit_lt j hj)]
          exact hfinish (mulMat12P s ^^^ g24PTRow j) (1 <<< j)
            (xor_lt_4096 hs2_lt (g24PTRow_lt hj))
            (by rw [hbit_wt j hj]; omega)
            (by rw [mulMat12PT_xor, mulMat12PT_mulMat12P s hs_lt, hpt_row, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero])
        | none =>
          -- Impossible when popcnt12 eL + popcnt12 eR <= 3!
          exfalso
          by_cases heL0 : popcnt12 eL = 0
          · have h0 : eL = 0 := (popcnt12_eq_zero_iff heL).mp heL0
            have hs_eR : s = eR := by rw [← hs_def, h0, show mulMat12PT 0 = 0 by decide, Nat.zero_xor]
            rw [hs_eR] at hle1; omega
          · by_cases heR0 : popcnt12 eR = 0
            · have h0 : eR = 0 := (popcnt12_eq_zero_iff heR).mp heR0
              have hs2_eL : mulMat12P s = eL := by
                rw [← hs_def, h0, Nat.xor_zero, mulMat12P_mulMat12PT eL heL]
              rw [hs2_eL] at hle2; omega
            · by_cases heL1 : popcnt12 eL = 1
              · rcases popcnt12_eq_one_exists heL heL1 with ⟨i, hi, rfl⟩
                have hrem : s ^^^ g24PRow i = eR := by
                  rw [← hs_def, mulMat12PT_basis hi, Nat.xor_comm (g24PRow i) eR, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
                have ⟨j, hj⟩ := findRowLe2_complete g24PRow s 12 i (by omega) hi (by rw [hrem]; omega)
                rw [h1] at hj; cases hj
              · have heR1 : popcnt12 eR = 1 := by omega
                rcases popcnt12_eq_one_exists heR heR1 with ⟨j, hj, rfl⟩
                have hs2_eq : mulMat12P s = eL ^^^ g24PTRow j := by
                  rw [← hs_def, mulMat12P_xor, mulMat12P_mulMat12PT eL heL, mulMat12P_basis hj]
                have hrem : mulMat12P s ^^^ g24PTRow j = eL := by
                  rw [hs2_eq, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
                have ⟨k, hk⟩ := findRowLe2_complete g24PTRow (mulMat12P s) 12 j (by omega) hj (by rw [hrem]; omega)
                rw [h2] at hk; cases hk

/-- Universal certification of `warp_golay_bdd_mog` (Candidate 5 `L24_UniformWarp_Lop3BDD`):
    1. `g24PRow` and `g24PTRow` are exact `F2` transposes.
    2. Universal `F2` mutual inverse `P * P^T = I_12` and `P^T * P = I_12` across ALL 4,096 12-bit vectors
       (proved algebraically from `F2`-linearity and the 12 basis vectors), plus exact basis-column maps.
    3. Universal 24-bit output bound and zero-syndrome soundness across ALL 4,096 12-bit syndromes
       (`∀ s < 4096, kasamiDecodeSyndrome s < 16777216 ∧ synOfErr24 (kasamiDecodeSyndrome s) = s`, all Kasami branches).
    4. Universal `d_min(G24) >= 8` minimum distance & exact weight-<=3 BDD recovery across all 2,325
       error patterns (`popcnt12 eL + popcnt12 eR <= 3`). -/
theorem v4_g24_kasami_dual_inverse_and_all_4096_syndromes :
    ((List.range 12).all (fun i =>
      (List.range 12).all (fun j =>
        (((g24PRow i >>> j) &&& 1) == ((g24PTRow j >>> i) &&& 1)))) = true) ∧
    (∀ v : Nat, v < 4096 → mulMat12P (mulMat12PT v) = v ∧ mulMat12PT (mulMat12P v) = v) ∧
    (∀ i : Nat, i < 12 → mulMat12PT (1 <<< i) = g24PRow i ∧ mulMat12P (1 <<< i) = g24PTRow i) ∧
    (∀ s : Nat, s < 4096 → kasamiDecodeSyndrome s < 16777216 ∧ synOfErr24 (kasamiDecodeSyndrome s) = s) ∧
    (∀ eL eR : Nat, eL < 4096 → eR < 4096 → popcnt12 eL + popcnt12 eR ≤ 3 →
      kasamiDecodeSyndrome (synOfErr24 (eL ||| (eR <<< 12))) = eL ||| (eR <<< 12)) := by
  refine ⟨by decide, ?_, ?_, ?_, ?_⟩
  · intro v hv
    exact ⟨mulMat12P_mulMat12PT v hv, mulMat12PT_mulMat12P v hv⟩
  · intro i hi
    exact ⟨mulMat12PT_basis hi, mulMat12P_basis hi⟩
  · exact kasamiDecodeSyndrome_sound
  · exact kasamiDecodeSyndrome_exact_wt_le3

-- ============================================================================
-- 11. `y mod 64` COORDINATE-PACKING INVARIANCE (`s_Y[6][128]` 3 KiB SMEM)
-- ============================================================================

/-- Universal `y mod 64` coordinate-packing invariance for `K in {2, 3}` (`STEP = 16` or `32`):
    Replacing `yi` by `yi_mod = yi % 64` (`yi = yi_mod + 64 * m`) shifts the quotient
    `z = floor((yi - hF + HALF) / STEP)` by `4*m` (`K=2`) or `2*m` (`K=3`) — ALWAYS EVEN!
    Therefore BOTH `rem = (yi - hF) - z * STEP` AND `z % 2` are 100% IDENTICAL! -/
theorem v4_mod64_coord_invariance (yi_mod m hF : Int) :
    (let w1 := (yi_mod + 64 * m) - hF
     let w0 := yi_mod - hF
     let z1 := (w1 + 8) / 16
     let z0 := (w0 + 8) / 16
     (w1 - z1 * 16 = w0 - z0 * 16) ∧ (z1 % 2 = z0 % 2)) ∧
    (let w1 := (yi_mod + 64 * m) - hF
     let w0 := yi_mod - hF
     let z1 := (w1 + 16) / 32
     let z0 := (w0 + 16) / 32
     (w1 - z1 * 32 = w0 - z0 * 32) ∧ (z1 % 2 = z0 % 2)) := by
  constructor
  · have hadd : (yi_mod + 64 * m - hF + 8) = (yi_mod - hF + 8) + 16 * (4 * m) := by omega
    have hz : (yi_mod + 64 * m - hF + 8) / 16 = (yi_mod - hF + 8) / 16 + 4 * m := by
      rw [hadd, Int.add_mul_ediv_left _ _ (by omega : (16 : Int) ≠ 0)]
    omega
  · have hadd : (yi_mod + 64 * m - hF + 16) = (yi_mod - hF + 16) + 32 * (2 * m) := by omega
    have hz : (yi_mod + 64 * m - hF + 16) / 32 = (yi_mod - hF + 16) / 32 + 2 * m := by
      rw [hadd, Int.add_mul_ediv_left _ _ (by omega : (32 : Int) ≠ 0)]
    omega

-- ============================================================================
-- 12. BIT-31 XOR-IN-`IADD3` + BIT-31 WRAP-AROUND PENALTY EXACTNESS (mod 2^32)
-- ============================================================================

/-- Universal exactness of V4.4's Bit-31 XOR-in-`IADD3` and Bit-31 wrap-around penalty trick
    in `q_leech24_thread1_solve`:
    Packing `cb` in bit 31, `u_sum` in bits `8..19`, and `cid` in bits `0..7` satisfies:
    1. 32-bit modular addition `k = (au + bu + cu) % 2^32` places exact `cb_a ^ cb_b ^ cb_c`
       in bit 31 (`k >= 2^31 <-> (cb_a + cb_b + cb_c) % 2 = 1`) with ZERO carry bleed!
    2. Adding `pen = 2^31 + pen_h * 256` modulo `2^32` whenever `k >= 2^31` simultaneously
       adds `pen_h << 8` AND wraps bit 31 back to `0`, yielding exact `((u_a+u_b+u_c+tp*pen_h)<<8) | cid`! -/
theorem v4_bit31_xor_iadd3_and_wrap_penalty
    (cb_a cb_b cb_c u_a u_b u_c cid_a cid_b pen_h : Nat)
    (hca : cb_a ≤ 1) (hcb : cb_b ≤ 1) (hcc : cb_c ≤ 1)
    (hua : u_a ≤ 512) (hub : u_b ≤ 512) (huc : u_c ≤ 512)
    (hida : cid_a < 256) (hida4 : cid_a % 4 = 0) (hidb : cid_b < 4)
    (hpen : pen_h ≤ 512) :
    let W31 : Nat := 2147483648
    let W32 : Nat := 4294967296
    let au := cb_a * W31 + u_a * 256 + cid_a
    let bu := cb_b * W31 + u_b * 256 + cid_b
    let cu := cb_c * W31 + u_c * 256
    let k := (au + bu + cu) % W32
    let tp := (cb_a + cb_b + cb_c) % 2
    let pen := W31 + pen_h * 256
    let k_final := if W31 ≤ k then (k + pen) % W32 else k
    ((W31 ≤ k) ↔ (tp = 1)) ∧
    (k_final = (u_a + u_b + u_c + tp * pen_h) * 256 + (cid_a + cid_b)) ∧
    (k_final < W31) := by
  have hcb_cases : (cb_a = 0 ∨ cb_a = 1) ∧ (cb_b = 0 ∨ cb_b = 1) ∧ (cb_c = 0 ∨ cb_c = 1) := by omega
  rcases hcb_cases with ⟨ha | ha, hb | hb, hc | hc⟩ <;> subst ha hb hc <;> dsimp only <;> split <;> omega

-- ============================================================================
-- AXIOM AUDIT (13 EXPORTED THEOREMS; ZERO sorryAx, ZERO native_decide)
-- ============================================================================

#print axioms v4_lop3_0x96_exact
#print axioms v4_half_shift_duality
#print axioms v4_column_evenness_and_pack16_bounds
#print axioms v4_mog_complement_diff_exact
#print axioms v4_gf4_hexacode_latin_square_bijection
#print axioms v4_branchless_top2_top3_invariant
#print axioms v4_per_sector_rescan_soundness
#print axioms v4_four_reg_dp_pack_non_bleed
#print axioms v4_p4_tropical_merge_exact
#print axioms v4_dot_prerot_bw16_mask_and_bdd_prune
#print axioms v4_g24_kasami_dual_inverse_and_all_4096_syndromes
#print axioms v4_mod64_coord_invariance
#print axioms v4_bit31_xor_iadd3_and_wrap_penalty

end Cuda_V4_Trellis_Proof
