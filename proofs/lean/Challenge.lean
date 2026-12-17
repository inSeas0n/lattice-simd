import LatticeSimd

/-!
# The Theorems of lattice-simd, Restated, and Their Axioms (`Challenge.lean`)

`lake build` builds this file. Structured after the Palomar / minimal-import `Challenge.lean`
convention (Pure `Init`-only Lean 4.36.0, `0` Mathlib):
- Each definitional `example` shows by `rfl` how every predicate and operator used by the main
  theorems unfolds into primitive Lean `Init` types (`Nat`, `Int`, `Bool`, `List`, `Option`, `Prop`).
- Each theorem `example` restates all 40 curated headline theorems across all eight core proof
  modules (`BW16LatticeProof`, `Leech24LatticeProof`, `LeechGolayGFNIProof`, `AlienSuperoptProof`,
  `DualBentK4Proof`, `RmsRescalingProof`, `CudaV4TrellisProof`, and `CudaV5CpuV4Proof`) with their
  full un-abbreviated types.
- Every `#guard_msgs` block fails the build unless every audited theorem matches its exact live
  axiom footprint strictly within `{propext, Classical.choice, Quot.sound}` (`1` zero-axiom,
  `4` `[propext]`, `18` `[propext, Quot.sound]`, `17` `[propext, Classical.choice, Quot.sound]`;
  `0` `sorryAx`, `0` `Lean.ofReduceBool`, `0` `Lean.trustCompiler`, `0` custom axioms).
-/

namespace LatticeSimd.Challenge

/-! ## Section 1: Barnes-Wall BW16 & RM(1,4) Quarter-Trellis (`BW16LatticeProof`) -/

section BW16
open BW16Proof

/-! ### Core Definitions (Definitional Unfolding Checks) -/

example : sumInt [] = 0 := rfl
example (a : Int) (as : List Int) : sumInt (a :: as) = a + sumInt as := rfl

example : sumSq [] = 0 := rfl
example (a : Int) (as : List Int) : sumSq (a :: as) = a * a + sumSq as := rfl

example (a b : Int) (as bs : List Int) :
    xorVec (a :: as) (b :: bs) = ((a + b) % 2) :: xorVec as bs := rfl

example :
    rm14Codewords =
      (List.range 32).map (fun mask =>
        (List.range 5).foldl (fun acc k =>
          if (mask / (2 ^ k)) % 2 == 1 then xorVec acc (RM14_GEN.getD k []) else acc
        ) (List.replicate 16 0)) := rfl

example :
    trellisCodewords =
      basePatterns.flatMap (fun u =>
        signPatternsRM12.map (fun s =>
          s.flatMap (fun sb => u.map (fun bit => if sb == 0 then bit else 1 - bit)))) := rfl

example (v : List Int) :
    inBW16 v =
      (if v.length != 16 then false
       else
         let c := v.map (fun x => x % 2)
         if !(rm14Codewords.contains c) then false
         else
           let xs := List.zipWith (fun vi ci => (vi - ci) / 2) v c
           sumInt xs % 2 == 0) := rfl

/-! ### BW16 Headline Theorems -/

example :
    trellisCodewords.length = 32 ∧
    (trellisCodewords.all (fun c => rm14Codewords.contains c)) = true ∧
    (rm14Codewords.all (fun c => trellisCodewords.contains c)) = true :=
  bw16_quarter_trellis_exact

example (c xs : List Int)
    (hc_mem : c ∈ rm14Codewords)
    (hlen : xs.length = 16)
    (heven : sumInt xs % 2 = 0)
    (hnz : ∃ v ∈ List.zipWith (fun ci xi => ci + 2 * xi) c xs, v ≠ 0) :
    8 ≤ sumSq (List.zipWith (fun ci xi => ci + 2 * xi) c xs) :=
  bw16_min_norm_ge_8 c xs hc_mem hlen heven hnz

example :
    let v : List Int := [2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    inBW16 v = true ∧ sumSq v = 8 :=
  bw16_min_norm_sharp

end BW16

/-! ## Section 2: Hexacode H6, Leech Lambda_24 No-Roots & D6 Optimality (`Leech24LatticeProof`) -/

section Leech24
open Leech24Proof

/-! ### Core Definitions (Definitional Unfolding Checks) -/

example : sumInt [] = 0 := rfl
example (a : Int) (as : List Int) : sumInt (a :: as) = a + sumInt as := rfl

example : sumSq [] = 0 := rfl
example (a : Int) (as : List Int) : sumSq (a :: as) = a * a + sumSq as := rfl

example (a b : Nat) : f4Add a b = Nat.xor a b := rfl
example (a b : Nat) (as bs : List Nat) :
    f4HDot (a :: as) (b :: bs) = f4Add (f4Mul a (f4Conj b)) (f4HDot as bs) := rfl

example :
    h6Codewords =
      (List.range 64).map (fun m =>
        let a := m % 4
        let b := (m / 4) % 4
        let c := (m / 16) % 4
        (List.range 6).map (fun j =>
          f4Add (f4Add (f4Mul a ((G_H6.getD 0 []).getD j 0))
                       (f4Mul b ((G_H6.getD 1 []).getD j 0)))
                (f4Mul c ((G_H6.getD 2 []).getD j 0)))) := rfl

example (a b : Int) (t : Bool) : pickCost a b t = (if t then b else a) := rfl
example (a b : Int) : absDiff a b = (if a ≤ b then b - a else a - b) := rfl
example (a b : Int) : greedyBit a b = decide (b < a) := rfl
example (a b : Int) : greedyCost a b = min a b := rfl
example (x y : Int) : minInt x y = (if x ≤ y then x else y) := rfl
example (x0 x1 x2 x3 x4 x5 : Int) :
    min6 x0 x1 x2 x3 x4 x5 =
      minInt x0 (minInt x1 (minInt x2 (minInt x3 (minInt x4 x5)))) := rfl

example (a0 b0 a1 b1 a2 b2 a3 b3 a4 b4 a5 b5 : Int) (p : Bool) :
    d6FastFormula a0 b0 a1 b1 a2 b2 a3 b3 a4 b4 a5 b5 p =
      (let gSum := greedyCost a0 b0 + greedyCost a1 b1 + greedyCost a2 b2 +
                   greedyCost a3 b3 + greedyCost a4 b4 + greedyCost a5 b5
       let gPar := xor (greedyBit a0 b0) (xor (greedyBit a1 b1) (xor (greedyBit a2 b2)
                   (xor (greedyBit a3 b3) (xor (greedyBit a4 b4) (greedyBit a5 b5)))))
       let minPen := min6 (absDiff a0 b0) (absDiff a1 b1) (absDiff a2 b2)
                          (absDiff a3 b3) (absDiff a4 b4) (absDiff a5 b5)
       if gPar == p then gSum else gSum + minPen) := rfl

/-! ### Leech24 Headline Theorems -/

example :
    h6Codewords.length = 64 ∧
    (h6Codewords.filter (fun w => (w.filter (· != 0)).length == 0)).length = 1 ∧
    (h6Codewords.filter (fun w => (w.filter (· != 0)).length == 4)).length = 45 ∧
    (h6Codewords.filter (fun w => (w.filter (· != 0)).length == 6)).length = 18 ∧
    (G_H6.all (fun r1 => G_H6.all (fun r2 => f4HDot r1 r2 == 0))) = true :=
  h6_mds_and_self_dual

example (a b h : Int) (ha : a % 2 = h) (hb : b % 2 = h) :
    (a + b) % 2 = 0 ∧ (b - a) % 2 = 0 :=
  leech24_pair_sum_diff_even a b h ha hb

example (c zs : List Int)
    (hlen : c.length = 24 ∧ zs.length = 24)
    (hcbin : ∀ b ∈ c, b = 0 ∨ b = 1)
    (hcwt : sumInt c = 0 ∨ 8 ≤ sumInt c)
    (hzpar : sumInt zs % 2 = 0)
    (hnz : ∃ v ∈ List.zipWith (fun ci zi => 2 * ci + 4 * zi) c zs, v ≠ 0) :
    32 ≤ sumSq (List.zipWith (fun ci zi => 2 * ci + 4 * zi) c zs) :=
  leech24_even_min_norm_ge_32 c zs hlen hcbin hcwt hzpar hnz

example (c zs : List Int)
    (hlen : c.length = 24 ∧ zs.length = 24)
    (hcbin : ∀ b ∈ c, b = 0 ∨ b = 1)
    (hcdiv4 : sumInt c % 4 = 0)
    (hsum8 : sumInt (List.zipWith (fun ci zi => 1 + 2 * ci + 4 * zi) c zs) % 8 = 4) :
    32 ≤ sumSq (List.zipWith (fun ci zi => 1 + 2 * ci + 4 * zi) c zs) :=
  leech24_odd_min_norm_ge_32 c zs hlen hcbin hcdiv4 hsum8

example (a0 b0 a1 b1 a2 b2 a3 b3 a4 b4 a5 b5 : Int)
    (t0 t1 t2 t3 t4 t5 p : Bool)
    (hp : xor t0 (xor t1 (xor t2 (xor t3 (xor t4 t5)))) = p) :
    d6FastFormula a0 b0 a1 b1 a2 b2 a3 b3 a4 b4 a5 b5 p ≤
      pickCost a0 b0 t0 + pickCost a1 b1 t1 + pickCost a2 b2 t2 +
      pickCost a3 b3 t3 + pickCost a4 b4 t4 + pickCost a5 b5 t5 :=
  d6_parity_lower_bound a0 b0 a1 b1 a2 b2 a3 b3 a4 b4 a5 b5 t0 t1 t2 t3 t4 t5 p hp

example (a0 b0 a1 b1 a2 b2 a3 b3 a4 b4 a5 b5 : Int) (p : Bool) :
    ∃ t0 t1 t2 t3 t4 t5 : Bool,
      xor t0 (xor t1 (xor t2 (xor t3 (xor t4 t5)))) = p ∧
      pickCost a0 b0 t0 + pickCost a1 b1 t1 + pickCost a2 b2 t2 +
      pickCost a3 b3 t3 + pickCost a4 b4 t4 + pickCost a5 b5 t5 =
      d6FastFormula a0 b0 a1 b1 a2 b2 a3 b3 a4 b4 a5 b5 p :=
  d6_parity_achievable a0 b0 a1 b1 a2 b2 a3 b3 a4 b4 a5 b5 p

end Leech24

/-! ## Section 3: Zen 5 GFNI F_2-Linearity & Packing-Ball Exactness (`LeechGolayGFNIProof`) -/

section GFNILeech
open GFNI_Leech_Proof

/-! ### Core Definitions (Definitional Unfolding Checks) -/

example (x : Nat) :
    popcnt8 x =
      (x &&& 1) + ((x >>> 1) &&& 1) + ((x >>> 2) &&& 1) + ((x >>> 3) &&& 1) +
      ((x >>> 4) &&& 1) + ((x >>> 5) &&& 1) + ((x >>> 6) &&& 1) + ((x >>> 7) &&& 1) := rfl

example (x : Nat) : parity8 x = (popcnt8 x &&& 1) := rfl

example (x A imm8 : Nat) :
    gf2p8AffineByte x A imm8 =
      (((parity8 (x &&& (A &&& 0xFF)) ^^^ ((imm8 >>> 7) &&& 1)) <<< 7) |||
       ((parity8 (x &&& ((A >>> 8) &&& 0xFF)) ^^^ ((imm8 >>> 6) &&& 1)) <<< 6) |||
       ((parity8 (x &&& ((A >>> 16) &&& 0xFF)) ^^^ ((imm8 >>> 5) &&& 1)) <<< 5) |||
       ((parity8 (x &&& ((A >>> 24) &&& 0xFF)) ^^^ ((imm8 >>> 4) &&& 1)) <<< 4) |||
       ((parity8 (x &&& ((A >>> 32) &&& 0xFF)) ^^^ ((imm8 >>> 3) &&& 1)) <<< 3) |||
       ((parity8 (x &&& ((A >>> 40) &&& 0xFF)) ^^^ ((imm8 >>> 2) &&& 1)) <<< 2) |||
       ((parity8 (x &&& ((A >>> 48) &&& 0xFF)) ^^^ ((imm8 >>> 1) &&& 1)) <<< 1) |||
       (parity8 (x &&& ((A >>> 56) &&& 0xFF)) ^^^ (imm8 &&& 1))) := rfl

example (w : Nat) :
    golaySyndromeGFNI w =
      (let r0 := w &&& 0xFF
       let r1 := (w >>> 8) &&& 0xFF
       let r2 := (w >>> 16) &&& 0xFF
       let slo := gf2p8AffineByte r0 M_H1_00 0 ^^^ gf2p8AffineByte r1 M_H1_01 0 ^^^ gf2p8AffineByte r2 M_H1_02 0
       let shi := gf2p8AffineByte r0 M_H1_10 0 ^^^ gf2p8AffineByte r1 M_H1_11 0 ^^^ gf2p8AffineByte r2 M_H1_12 0
       slo ||| (shi <<< 8)) := rfl

example (s : Nat) :
    golayDualP s =
      (let slo := s &&& 0xFF
       let shi := (s >>> 8) &&& 0xF
       let dlo := gf2p8AffineByte slo M_P_00 0 ^^^ gf2p8AffineByte shi M_P_01 0
       let dhi := gf2p8AffineByte slo M_P_10 0 ^^^ gf2p8AffineByte shi M_P_11 0
       dlo ||| (dhi <<< 8)) := rfl

example : sumSq [] = 0 := rfl
example (a : Int) (as : List Int) : sumSq (a :: as) = a * a + sumSq as := rfl
example (a b : Int) (as bs : List Int) : vecAdd (a :: as) (b :: bs) = (a + b) :: vecAdd as bs := rfl

/-! ### GFNI & Leech Packing-Ball Headline Theorems -/

example (x y A : Nat) :
    gf2p8AffineByte (x ^^^ y) A 0 = gf2p8AffineByte x A 0 ^^^ gf2p8AffineByte y A 0 :=
  gf2p8AffineByte_xor x y A

example (u v : Nat) :
    golaySyndromeGFNI (u ^^^ v) = golaySyndromeGFNI u ^^^ golaySyndromeGFNI v :=
  golaySyndromeGFNI_xor u v

example (u v : Nat) :
    golayDualP (u ^^^ v) = golayDualP u ^^^ golayDualP v :=
  golayDualP_xor u v

example (w1 w2 wdiff : Nat)
    (htri : wdiff ≤ w1 + w2)
    (hrev : w1 ≤ wdiff + w2)
    (hdmin : wdiff = 0 ∨ 8 ≤ wdiff) :
    (w1 ≤ 3 → w2 ≤ 3 → wdiff = 0) ∧
    (w1 = 4 → w2 ≤ 3 → False) :=
  golay_dmin8_disjoint_spheres_and_wt4_detect w1 w2 wdiff htri hrev hdmin

example (a b : List Int) (F : Int)
    (hlen : a.length = b.length)
    (hF : 0 < F)
    (h_no_roots : 32 * (F * F) ≤ sumSq b)
    (h_ball : sumSq a < 8 * (F * F)) :
    sumSq a < sumSq (vecAdd a b) :=
  leech24_packing_ball_unique_optimal a b F hlen hF h_no_roots h_ball

end GFNILeech

/-! ## Section 4: Alien-Silicon `lop3` Superopt & Algebraic Quantizers (`AlienSuperoptProof`) -/

section AlienSuperopt
open Alien_Superopt_Proof

/-! ### Core Definitions (Definitional Unfolding Checks) -/

example (a b c : Bool) (imm8 : Nat) :
    ternlogBit a b c imm8 =
      (((imm8 >>> ((if a then 4 else 0) + (if b then 2 else 0) + (if c then 1 else 0))) &&& 1) == 1) := rfl

example (b : Bool) : bitOf b = (if b then 1 else 0) := rfl

example (b0 b1 b2 b3 b4 b5 b6 b7 : Bool) :
    pack8Bits b0 b1 b2 b3 b4 b5 b6 b7 =
      (bitOf b0 ||| (bitOf b1 <<< 1) ||| (bitOf b2 <<< 2) ||| (bitOf b3 <<< 3) |||
       (bitOf b4 <<< 4) ||| (bitOf b5 <<< 5) ||| (bitOf b6 <<< 6) ||| (bitOf b7 <<< 7)) := rfl

example (imm8 : Nat) (fa fb fc : Bool) :
    foldImm8 imm8 fa fb fc =
      pack8Bits
        (ternlogBit (xor false fa) (xor false fb) (xor false fc) imm8)
        (ternlogBit (xor false fa) (xor false fb) (xor true  fc) imm8)
        (ternlogBit (xor false fa) (xor true  fb) (xor false fc) imm8)
        (ternlogBit (xor false fa) (xor true  fb) (xor true  fc) imm8)
        (ternlogBit (xor true  fa) (xor false fb) (xor false fc) imm8)
        (ternlogBit (xor true  fa) (xor false fb) (xor true  fc) imm8)
        (ternlogBit (xor true  fa) (xor true  fb) (xor false fc) imm8)
        (ternlogBit (xor true  fa) (xor true  fb) (xor true  fc) imm8) := rfl

example (ws : List Bool) (i : Nat) : getBit ws i = ws.getD i false := rfl
example (a b : Bool) (as bs : List Bool) : zipXor (a :: as) (b :: bs) = xor a b :: zipXor as bs := rfl
example (ws : List Bool) (a b : Nat) :
    evalLinGate ws (a, b, none) = xor (getBit ws a) (getBit ws b) := rfl
example (ws : List Bool) (a b c : Nat) :
    evalLinGate ws (a, b, some c) = ternlogBit (getBit ws a) (getBit ws b) (getBit ws c) 0x96 := rfl
example (ws : List Bool) : evalLinGates [] ws = ws := rfl
example (g : Nat × Nat × Option Nat) (gs : List (Nat × Nat × Option Nat)) (ws : List Bool) :
    evalLinGates (g :: gs) ws = evalLinGates gs (ws ++ [evalLinGate ws g]) := rfl

/-! ### Alien-Silicon Superopt Headline Theorems -/

example (imm8 : Nat) (a b c fa fb fc : Bool) :
    ternlogBit a b c (foldImm8 imm8 fa fb fc) = ternlogBit (xor a fa) (xor b fb) (xor c fc) imm8 :=
  ternlog_foldImm8_sound imm8 a b c fa fb fc

example (gates : List (Nat × Nat × Option Nat)) (u v : List Bool)
    (hlen : u.length = v.length) :
    evalLinGates gates (zipXor u v) = zipXor (evalLinGates gates u) (evalLinGates gates v) :=
  evalLinGates_xor gates u v hlen

example (w : Int)
    (hw : w = 0 ∨ w = 8 ∨ w = 12 ∨ w = 16 ∨ w = 24) :
    let d := 24 - 2 * w
    let n2 := 9 * 24 + 4 * 24 + 12 * d
    (d = 24 ∨ d = 8 ∨ d = 0 ∨ d = -8 ∨ d = -24) ∧
    (n2 = 600 ∨ n2 = 408 ∨ n2 = 312 ∨ n2 = 216 ∨ n2 = 24) ∧
    0 < n2 :=
  golay_2x_five_value_norm_lattice w hw

example (ck qk rest_dot : Int)
    (hck : ck = 1 ∨ ck = -1) :
    (-3 * ck) * (-3 * ck) + 23 = 32 ∧
    (rest_dot + (-3 * ck) * qk) = (rest_dot + ck * qk) - 4 * ck * qk :=
  leech_shape3_constant_norm32_and_linear_dot ck qk rest_dot hck

end AlienSuperopt

/-! ## Section 5: Dual-Bent Kerdock K(4) & Codebook-Histogram P@V (`DualBentK4Proof`) -/

section DualBent
open DualBentK4

/-! ### Core Definitions (Definitional Unfolding Checks) -/

example :
    checkTableSymmetry =
      ((List.range 8).all fun rw =>
        (List.range 8).all fun ra =>
          (kDualBentMask rw ra == kDualBentMask ra rw) &&
          (if rw == ra then kDualBentMask rw ra == 0 else true)) := rfl

example (m : Nat) :
    pfaffian4 m =
      ((((m &&& 1) &&& ((m >>> 5) &&& 1)) ^^^
        (((m >>> 1) &&& 1) &&& ((m >>> 4) &&& 1)) ^^^
        (((m >>> 2) &&& 1) &&& ((m >>> 3) &&& 1))) &&& 1) := rfl

example : invSkew4 = ((List.range 64).filter fun m => pfaffian4 m == 1) := rfl

example (c : Nat → Int) : directPV c [] = 0 := rfl
example (c : Nat → Int) (w : Int) (idx : Nat) (tl : List (Int × Nat)) :
    directPV c ((w, idx) :: tl) = w * c idx + directPV c tl := rfl

example (k : Nat) : histWeight k [] = 0 := rfl
example (k : Nat) (w : Int) (idx : Nat) (tl : List (Int × Nat)) :
    histWeight k ((w, idx) :: tl) = (if idx = k then w else 0) + histWeight k tl := rfl

example (c : Nat → Int) (xs : List (Int × Nat)) : histSum c xs [] = 0 := rfl
example (c : Nat → Int) (xs : List (Int × Nat)) (k : Nat) (ks : List Nat) :
    histSum c xs (k :: ks) = histWeight k xs * c k + histSum c xs ks := rfl

/-! ### Dual-Bent K(4) & Histogram P@V Headline Theorems -/

example : checkTableSymmetry = true :=
  dual_bent_table_56b_symmetric

example : invSkew4.length = 28 :=
  invSkew4_card

example (c : Nat → Int) (ks : List Nat) (hnd : ks.Nodup)
    (xs : List (Int × Nat)) (hall : ∀ p ∈ xs, p.2 ∈ ks) :
    histSum c xs ks = directPV c xs :=
  histogram_pv_exact c ks hnd xs hall

end DualBent

/-! ## Section 6: Double-Quantized NSR, MSE Ordering & KKT Allocation (`RmsRescalingProof`) -/

section RmsRescale
open RmsRescaling

-- All three theorems below are stated directly over primitive `Int` arithmetic with no wrappers.

example (aw bw aa ba : Int)
    (haw : 0 < aw) (hbw : 0 < bw) (haa : 0 < aa) (hba : 0 < ba) :
    (bw + aw) * (ba + aa) - bw * ba > aw * ba + aa * bw :=
  double_quant_nsr_strict aw bw aa ba haw hbw haa hba

example (p q : Int) (hq : 0 < q) (hpq : q < p) :
    2 * (p - q) * (q * q) < (p * p - q * q) * p :=
  mse_rms_lt_unbiased p q hq hpq

example (aw bw aa ba M B : Int)
    (haw : 0 < aw) (hbw : aw < bw)
    (haa : 0 < aa) (hba : aa < ba)
    (hB : 0 < B) (hMB : B < M)
    (hkkt : aw * (ba - aa) * B = aa * (bw - aw) * M) :
    aa * bw < aw * ba :=
  kkt_asymmetric_rate_dominance aw bw aa ba M B haw hbw haa hba hB hMB hkkt

end RmsRescale

/-! ## Section 7: V4 `sm_89` CUDA Trellis, Packing, Tropical Merge & Kasami BDD (`CudaV4TrellisProof`) -/

section CudaV4
open Cuda_V4_Trellis_Proof

/-! ### Core Definitions (Definitional Unfolding Checks) -/

example (cost tb zf : Nat) : packDp cost tb zf = ((cost <<< 12) ||| tb ||| (zf <<< 6)) := rfl

example (v0 v1 v2 v3 : Nat) :
    p4Pick v0 v1 v2 v3 0 = v0 ∧ p4Pick v0 v1 v2 v3 1 = v1 ∧
    p4Pick v0 v1 v2 v3 2 = v2 ∧ p4Pick v0 v1 v2 v3 3 = v3 :=
  ⟨rfl, rfl, rfl, rfl⟩

example (a0 a1 a2 a3 b0 b1 b2 b3 c0 c1 c2 c3 : Nat) :
    p4MergeFast a0 a1 a2 a3 b0 b1 b2 b3 c0 c1 c2 c3 0 =
      (let ab0 := min (min (a0 + b0) (a1 + b1)) (min (a2 + b2) (a3 + b3))
       let ab1 := min (min (a0 + b1) (a1 + b0)) (min (a2 + b3) (a3 + b2))
       let ab2 := min (min (a0 + b2) (a1 + b3)) (min (a2 + b0) (a3 + b1))
       let ab3 := min (min (a0 + b3) (a1 + b2)) (min (a2 + b1) (a3 + b0))
       min (min (ab0 + c0) (ab1 + c1)) (min (ab2 + c2) (ab3 + c3))) := rfl

example (x : Nat) :
    popcnt12 x =
      (x &&& 1) + ((x >>> 1) &&& 1) + ((x >>> 2) &&& 1) + ((x >>> 3) &&& 1) +
      ((x >>> 4) &&& 1) + ((x >>> 5) &&& 1) + ((x >>> 6) &&& 1) + ((x >>> 7) &&& 1) +
      ((x >>> 8) &&& 1) + ((x >>> 9) &&& 1) + ((x >>> 10) &&& 1) + ((x >>> 11) &&& 1) := rfl

example (err_sys : Nat) :
    synOfErr24 err_sys = (mulMat12PT (err_sys &&& 0xFFF) ^^^ ((err_sys >>> 12) &&& 0xFFF)) := rfl

example (s1 : Nat) :
    kasamiDecodeSyndrome s1 =
      (let s2 := mulMat12P s1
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
           | none => s1 <<< 12) := rfl

/-! ### V4 CUDA Trellis Headline Theorems -/

example (F ar ar1 ar2 : Int) (hF : F > 0) :
    let HALF := 2 * F
    let STEP := 4 * F
    ((HALF - ar) * (HALF - ar) - ar * ar = STEP * (F - ar)) ∧
    ((STEP - 2 * ar) * STEP = 2 * STEP * (HALF - ar)) ∧
    (((STEP - 2 * ar1) * STEP < (STEP - 2 * ar2) * STEP) ↔ (ar1 > ar2)) :=
  v4_half_shift_duality F ar ar1 ar2 hF

example (c1 c2 tb1 tb2 zf1 zf2 : Nat)
    (htb1 : tb1 < 64) (htb2 : tb2 < 64) (hzf1 : zf1 < 64) (hzf2 : zf2 < 64)
    (hdisj_tb : (tb1 &&& tb2) = 0) (hdisj_zf : (zf1 &&& zf2) = 0) :
    (packDp c1 tb1 zf1 + packDp c2 tb2 zf2 = packDp (c1 + c2) (tb1 ||| tb2) (zf1 ||| zf2)) ∧
    (c1 < c2 → packDp c1 tb1 zf1 < packDp c2 tb2 zf2) :=
  v4_four_reg_dp_pack_non_bleed c1 c2 tb1 tb2 zf1 zf2 htb1 htb2 hzf1 hzf2 hdisj_tb hdisj_zf

example (a0 a1 a2 a3 b0 b1 b2 b3 c0 c1 c2 c3 : Nat) :
    (∀ T < 4, ∀ s0 < 4, ∀ s1 < 4,
      let s2 := s0 ^^^ s1 ^^^ T
      p4MergeFast a0 a1 a2 a3 b0 b1 b2 b3 c0 c1 c2 c3 T ≤
        p4Pick a0 a1 a2 a3 s0 + p4Pick b0 b1 b2 b3 s1 + p4Pick c0 c1 c2 c3 s2) ∧
    (∀ T < 4, ∃ s0 < 4, ∃ s1 < 4,
      let s2 := s0 ^^^ s1 ^^^ T
      p4MergeFast a0 a1 a2 a3 b0 b1 b2 b3 c0 c1 c2 c3 T =
        p4Pick a0 a1 a2 a3 s0 + p4Pick b0 b1 b2 b3 s1 + p4Pick c0 c1 c2 c3 s2) :=
  v4_p4_tropical_merge_exact a0 a1 a2 a3 b0 b1 b2 b3 c0 c1 c2 c3

example :
    ((List.range 12).all (fun i =>
      (List.range 12).all (fun j =>
        (((g24PRow i >>> j) &&& 1) == ((g24PTRow j >>> i) &&& 1)))) = true) ∧
    (∀ v : Nat, v < 4096 → mulMat12P (mulMat12PT v) = v ∧ mulMat12PT (mulMat12P v) = v) ∧
    (∀ i : Nat, i < 12 → mulMat12PT (1 <<< i) = g24PRow i ∧ mulMat12P (1 <<< i) = g24PTRow i) ∧
    (∀ s : Nat, s < 4096 → kasamiDecodeSyndrome s < 16777216 ∧ synOfErr24 (kasamiDecodeSyndrome s) = s) ∧
    (∀ eL eR : Nat, eL < 4096 → eR < 4096 → popcnt12 eL + popcnt12 eR ≤ 3 →
      kasamiDecodeSyndrome (synOfErr24 (eL ||| (eR <<< 12))) = eL ||| (eR <<< 12)) :=
  v4_g24_kasami_dual_inverse_and_all_4096_syndromes

end CudaV4

/-! ## Section 8: V5 `sm_89` Tensor-Core/Fused-Half & CPU V4 AVX-512 (`CudaV5CpuV4Proof`) -/

section CudaV5CpuV4
open Cuda_V5_Cpu_V4_Proof

/-! ### Core Definitions (Definitional Unfolding Checks) -/

example (f : Fin 0 → Int) : sumFin 0 f = 0 := rfl
example (n : Nat) (f : Fin (n + 1) → Int) :
    sumFin (n + 1) f = sumFin n (fun i => f i.castSucc) + f (Fin.last n) := rfl
example (n : Nat) (x y : Fin n → Int) : dotFin n x y = sumFin n (fun i => x i * y i) := rfl
example (n : Nat) (M : Fin n → Fin n → Int) (r : Fin n → Int) (j : Fin n) :
    rowMul n M r j = sumFin n (fun i => r i * M i j) := rfl

example (m : Nat) (v : Fin (2 * m) → Int) (j : Fin (2 * m)) :
    rotS (m := m) v j =
      (let p := j.val / 2
       if j.val % 2 = 0 then v ⟨2 * p, by omega⟩ + v ⟨2 * p + 1, by omega⟩
       else v ⟨2 * p + 1, by omega⟩ - v ⟨2 * p, by omega⟩) := rfl

example (m : Nat) (w : Fin (2 * m) → Int) (j : Fin (2 * m)) :
    invRotS_unscaled (m := m) w j =
      (let p := j.val / 2
       if j.val % 2 = 0 then w ⟨2 * p, by omega⟩ - w ⟨2 * p + 1, by omega⟩
       else w ⟨2 * p, by omega⟩ + w ⟨2 * p + 1, by omega⟩) := rfl

example (n : Int) :
    isFp16ExactInt n = (∃ m e : Nat, m < 2048 ∧ e ≤ 5 ∧ m * 2 ^ e = n.natAbs) := rfl

example (vec kp : Nat) : swizA vec kp = (kp ^^^ ((vec &&& 4) ||| (vec >>> 3))) := rfl
example (m kp : Nat) : swizQ m kp = (kp ^^^ (m &&& 4)) := rfl

example (x : Int) : absInt x = (if x < 0 then -x else x) := rfl
example (F d0 : Int) : halfShiftRes F d0 = (if d0 < 0 then d0 + F else d0 - F) := rfl
example (step d : Int) : flipRes step d = (if d ≥ 0 then d - step else d + step) := rfl

example (b0 b1 : Fin 6 → Nat) (p : Bool) :
    astarLB b0 b1 p =
      (sum6Nat (colCu b0 b1) + if xor6Bool (colCb b0 b1) ≠ p then min6Nat (colTpen b0 b1) else 0) := rfl

example (b0 b1 md0 md1 : Fin 6 → Nat) (tb zf : Fin 6 → Bool) :
    exactColCost b0 b1 md0 md1 tb zf =
      sum6Nat (fun c => (if tb c then b1 c else b0 c) +
                        (if zf c then (if tb c then md1 c else md0 c) else 0)) := rfl

example (imm8 : Nat) (a b c : Bool) :
    ternlogBit imm8 a b c =
      (((imm8 >>> ((if a then 4 else 0) + (if b then 2 else 0) + (if c then 1 else 0))) &&& 1) == 1) := rfl

example (xByte qword imm8 bit : Nat) :
    gf2p8affineOutBit xByte qword imm8 bit =
      xor (parity8Bit (((qword >>> (8 * (7 - bit))) &&& 0xFF) &&& xByte)) (imm8.testBit bit) := rfl

/-! ### V5 CUDA & CPU V4 Headline Theorems -/

example (r : Fin 8 → Int) (j : Fin 8) :
    rotS (m := 4) (rowMul 8 G_E8 r) j % 2 = 0 ∧
    rotS (m := 4) (rowMul 8 G_E8 r) j / 2 = rowMul 8 H_E8 r j ∧
    mulH_E8_cse r j = rowMul 8 H_E8 r j :=
  fused_half_matrix_E8_exact r j

example (K : Nat) (r q x : Fin 16 → Int) :
    (∀ j : Fin 16, rotS (m := 8) (rowMul 16 G_BW16 r) j = rowMul 16 GS_BW16 r j) ∧
    (∀ j : Fin 16, mulGS_BW16_stream_v5 r j = rowMul 16 GS_BW16 r j) ∧
    2 * dotFin 16 (fun j => rowMul 16 G_BW16 r j - (2 ^ K : Int) * invRotS_unscaled (m := 8) q j) x =
      dotFin 16 (fun j => rowMul 16 GS_BW16 r j - (2 ^ (K + 1) : Int) * q j) (rotS (m := 8) x) :=
  fused_half_matrix_BW16_exact K r q x

example :
    (∀ j : Fin 16, rotS (m := 8) (rowMul 16 G_BW16 (basisVec 16 ⟨0, by omega⟩)) j % 2 ≠ 0) ∧
    (∀ j : Fin 16, rotS (m := 8) (rowMul 16 G_BW16 (basisVec 16 ⟨1, by omega⟩)) j % 2 ≠ 0) ∧
    (∀ i : Fin 16, 2 ≤ i.val → ∀ j : Fin 16, rotS (m := 8) (rowMul 16 G_BW16 (basisVec 16 i)) j % 2 = 0) ∧
    ¬ (∀ r : Fin 16 → Int, ∀ j : Fin 16, rotS (m := 8) (rowMul 16 G_BW16 r) j % 2 = 0) :=
  bw16_gs_odd_rows_witness

example (r : Fin 24 → Int) (j : Fin 24) :
    rotS (m := 12) (rowMul 24 G_L24 r) j % 2 = 0 ∧
    rotS (m := 12) (rowMul 24 G_L24 r) j / 2 = rowMul 24 H_L24 r j ∧
    mulH_L24_avx512 r j = rowMul 24 H_L24 r j :=
  fused_half_matrix_L24_exact r j

example (K : Nat) (y : Int) (win1 doFlip : Bool) :
    let u := e8ResidualOp K y win1 doFlip
    u.natAbs ≤ 2 ^ (K + 1) ∧
    (K ≤ 5 → u.natAbs ≤ 64 ∧ u.natAbs ≤ 2048 ∧ isFp16ExactInt u) ∧
    ¬ isFp16ExactInt 2049 :=
  residual_exact_fp16_bound_E8 K y win1 doFlip

example (K half : Nat) (hh : half ≤ 1) (y : Int) (cb doFlip : Bool) :
    let d0 := bw16D0Op K half y
    let rw := bw16ResidualOp K half y cb doFlip
    rw.natAbs ≤ 2 ^ (K + 2) ∧
    (K ≤ 5 → (-64 ≤ d0 ∧ d0 ≤ 63) ∧ (-128 ≤ d0 ∧ d0 ≤ 127) ∧
              rw.natAbs ≤ 128 ∧ rw.natAbs ≤ 2048 ∧ isFp16ExactInt rw) :=
  residual_exact_fp16_bound_BW16 K half hh y cb doFlip

example (K : Nat) (y : Int) (h mogBit zf : Bool) :
    let u := l24ResidualOp K y h mogBit zf
    u.natAbs ≤ 2 ^ (K + 2) ∧
    (K ≤ 5 → u.natAbs ≤ 128 ∧ u.natAbs ≤ 2048 ∧ isFp16ExactInt u) :=
  residual_exact_fp16_bound_L24 K y h mogBit zf

example :
    (∀ (lane : Fin 32) (reg : Fin 4) (h : Fin 2), mmaA_inv (mmaA_fwd lane reg h) = (lane, reg, h)) ∧
    (∀ (r : Fin 16) (c : Fin 16), let p := mmaA_inv (r, c); mmaA_fwd p.1 p.2.1 p.2.2 = (r, c)) ∧
    (∀ (lane : Fin 32) (reg : Fin 2) (h : Fin 2), mmaB_inv (mmaB_fwd lane reg h) = (lane, reg, h)) ∧
    (∀ (k : Fin 16) (n : Fin 8), let p := mmaB_inv (k, n); mmaB_fwd p.1 p.2.1 p.2.2 = (k, n)) ∧
    (∀ (lane : Fin 32) (reg : Fin 4), mmaC_inv (mmaC_fwd lane reg) = (lane, reg)) ∧
    (∀ (r : Fin 16) (n : Fin 8), let p := mmaC_inv (r, n); mmaC_fwd p.1 p.2 = (r, n)) ∧
    (∀ (sub : Fin 2) (c : Fin 6) (j : Fin 4),
      let res := l24Split_fwd sub c j
      l24Split_inv res = (sub, c, j) ∧
      16 * res.1.val + 2 * res.2.1.val + res.2.2.val = 24 * sub.val + 4 * c.val + j.val) ∧
    (∀ (ks : Fin 3) (kp : Fin 8) (h : Fin 2),
      let p := l24Split_inv (ks, kp, h)
      l24Split_fwd p.1 p.2.1 p.2.2 = (ks, kp, h)) ∧
    (∀ (mt : Fin 2) (r : Fin 16), ((16 * mt.val + r.val) / 16 = mt.val) ∧ ((16 * mt.val + r.val) % 16 = r.val)) :=
  mma_m16n8k16_tile_bijection

example :
    (∀ (vec : Fin 32) (kp : Fin 8), swizA vec.val kp.val < 8 ∧ swizA vec.val (swizA vec.val kp.val) = kp.val) ∧
    (∀ (kp : Fin 8) (l1 l2 : Fin 32), bankA_write kp.val l1.val = bankA_write kp.val l2.val → l1 = l2) ∧
    (∀ (mt hi side : Fin 2) (l1 l2 : Fin 32),
      bankA_read mt.val hi.val side.val l1.val = bankA_read mt.val hi.val side.val l2.val → l1 = l2) ∧
    (∀ (m : Fin 64) (kp : Fin 8), swizQ m.val kp.val < 8 ∧ swizQ m.val (swizQ m.val kp.val) = kp.val) ∧
    (∀ (wbase : Fin 16) (l1 l2 : Fin 32), bankQ_write wbase.val l1.val = bankQ_write wbase.val l2.val → l1 = l2) ∧
    (∀ (nt : Fin 8) (side : Fin 2) (l1 l2 : Fin 32),
      bankQ_read nt.val side.val l1.val = bankQ_read nt.val side.val l2.val → l1 = l2) :=
  smem_xor_swizzle_bank_bijection

example (F : Int) (hF : 0 < F)
    (d0 : Fin 8 → Int) (hd0 : ∀ i, absInt (d0 i) ≤ F)
    (da db : Int)
    (par0 par1 : Bool) (j0 j1 : Fin 8) :
    let step := 2 * F
    (∀ i, absInt (halfShiftRes F (d0 i)) = F - absInt (d0 i) ∧
          (halfShiftRes F (d0 i)) ^ 2 - (d0 i) ^ 2 = F ^ 2 - 2 * F * absInt (d0 i)) ∧
    ((flipRes step da) ^ 2 - da ^ 2 = (step - 2 * absInt da) * step) ∧
    (((flipRes step da) ^ 2 - da ^ 2 ≤ (flipRes step db) ^ 2 - db ^ 2) ↔
      absInt db ≤ absInt da) ∧
    (let sum0 := sumFin 8 (fun i => (d0 i) ^ 2)
     let sum1 := sumFin 8 (fun i => (halfShiftRes F (d0 i)) ^ 2)
     let sum_ad := sumFin 8 (fun i => absInt (d0 i))
     let dist0 := sum0 + if par0 then (flipRes step (d0 j0)) ^ 2 - (d0 j0) ^ 2 else 0
     let dist1 := sum1 + if par1 then (flipRes step (halfShiftRes F (d0 j1))) ^ 2 -
                                      (halfShiftRes F (d0 j1)) ^ 2 else 0
     let lhs := sum_ad + if par0 then 2 * (F - absInt (d0 j0)) else 0
     let rhs := 4 * F + if par1 then 2 * absInt (d0 j1) else 0
     dist1 - dist0 = 2 * F * (rhs - lhs) ∧ (dist1 < dist0 ↔ lhs > rhs)) :=
  e8_bw16_mul_free_linear_metric_exact F hF d0 hd0 da db par0 par1 j0 j1

example (b0 b1 md0 md1 : Fin 6 → Nat) (p : Bool) (tb zf : Fin 6 → Bool)
    (hpar : xor6Bool tb = p)
    (N : Nat) (lb cost : Fin N → Nat) (visited : Fin N → Bool)
    (best_valid cur_lb : Nat) (cand : Fin N)
    (hadm : ∀ x, lb x ≤ cost x)
    (hvis : ∀ x, visited x = true → best_valid ≤ cost x)
    (hunv : ∀ x, visited x = false → cur_lb ≤ lb x) :
    astarLB b0 b1 p ≤ exactColCost b0 b1 md0 md1 tb zf ∧
    (best_valid ≤ cur_lb → ∀ x : Fin N, best_valid ≤ cost x) ∧
    (cost cand = cur_lb → cur_lb ≤ best_valid → ∀ x : Fin N, cost cand ≤ cost x) :=
  cpu_v4_astar_lower_bound_admissible b0 b1 md0 md1 p tb zf hpar N lb cost visited best_valid cur_lb cand hadm hvis hunv

example (x y z : Nat) (i : Nat) (tb24 : Nat) (p : Bool) (wi : Fin 64) :
    (ternlogBit 0x96 (x.testBit i) (y.testBit i) (z.testBit i) = (x ^^^ y ^^^ z).testBit i) ∧
    (gfniNeed64Bit tb24 p wi = hexacodeNeedRef tb24 p wi) :=
  cpu_v4_vpternlogd_parity_exact x y z i tb24 p wi

end CudaV5CpuV4

/-! ## Exact Axiom Audit (Fails Build on Any `sorryAx`, `native_decide`, or Custom Axiom) -/

/-- info: 'BW16Proof.bw16_quarter_trellis_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms BW16Proof.bw16_quarter_trellis_exact

/-- info: 'BW16Proof.bw16_min_norm_ge_8' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms BW16Proof.bw16_min_norm_ge_8

/-- info: 'BW16Proof.bw16_min_norm_sharp' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms BW16Proof.bw16_min_norm_sharp

/-- info: 'Leech24Proof.h6_mds_and_self_dual' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms Leech24Proof.h6_mds_and_self_dual

/-- info: 'Leech24Proof.leech24_pair_sum_diff_even' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Leech24Proof.leech24_pair_sum_diff_even

/-- info: 'Leech24Proof.leech24_even_min_norm_ge_32' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Leech24Proof.leech24_even_min_norm_ge_32

/-- info: 'Leech24Proof.leech24_odd_min_norm_ge_32' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Leech24Proof.leech24_odd_min_norm_ge_32

/-- info: 'Leech24Proof.d6_parity_lower_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Leech24Proof.d6_parity_lower_bound

/-- info: 'Leech24Proof.d6_parity_achievable' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Leech24Proof.d6_parity_achievable

/-- info: 'GFNI_Leech_Proof.gf2p8AffineByte_xor' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms GFNI_Leech_Proof.gf2p8AffineByte_xor

/-- info: 'GFNI_Leech_Proof.golaySyndromeGFNI_xor' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms GFNI_Leech_Proof.golaySyndromeGFNI_xor

/-- info: 'GFNI_Leech_Proof.golayDualP_xor' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms GFNI_Leech_Proof.golayDualP_xor

/-- info: 'GFNI_Leech_Proof.golay_dmin8_disjoint_spheres_and_wt4_detect' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms GFNI_Leech_Proof.golay_dmin8_disjoint_spheres_and_wt4_detect

/-- info: 'GFNI_Leech_Proof.leech24_packing_ball_unique_optimal' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms GFNI_Leech_Proof.leech24_packing_ball_unique_optimal

/-- info: 'Alien_Superopt_Proof.ternlog_foldImm8_sound' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Alien_Superopt_Proof.ternlog_foldImm8_sound

/-- info: 'Alien_Superopt_Proof.evalLinGates_xor' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms Alien_Superopt_Proof.evalLinGates_xor

/-- info: 'Alien_Superopt_Proof.golay_2x_five_value_norm_lattice' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Alien_Superopt_Proof.golay_2x_five_value_norm_lattice

/-- info: 'Alien_Superopt_Proof.leech_shape3_constant_norm32_and_linear_dot' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Alien_Superopt_Proof.leech_shape3_constant_norm32_and_linear_dot

/-- info: 'DualBentK4.dual_bent_table_56b_symmetric' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms DualBentK4.dual_bent_table_56b_symmetric

/-- info: 'DualBentK4.invSkew4_card' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms DualBentK4.invSkew4_card

/-- info: 'DualBentK4.histogram_pv_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms DualBentK4.histogram_pv_exact

/-- info: 'RmsRescaling.double_quant_nsr_strict' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms RmsRescaling.double_quant_nsr_strict

/-- info: 'RmsRescaling.mse_rms_lt_unbiased' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms RmsRescaling.mse_rms_lt_unbiased

/-- info: 'RmsRescaling.kkt_asymmetric_rate_dominance' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms RmsRescaling.kkt_asymmetric_rate_dominance

/-- info: 'Cuda_V4_Trellis_Proof.v4_half_shift_duality' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Cuda_V4_Trellis_Proof.v4_half_shift_duality

/-- info: 'Cuda_V4_Trellis_Proof.v4_four_reg_dp_pack_non_bleed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Cuda_V4_Trellis_Proof.v4_four_reg_dp_pack_non_bleed

/-- info: 'Cuda_V4_Trellis_Proof.v4_p4_tropical_merge_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Cuda_V4_Trellis_Proof.v4_p4_tropical_merge_exact

/-- info: 'Cuda_V4_Trellis_Proof.v4_g24_kasami_dual_inverse_and_all_4096_syndromes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Cuda_V4_Trellis_Proof.v4_g24_kasami_dual_inverse_and_all_4096_syndromes

/-- info: 'Cuda_V5_Cpu_V4_Proof.fused_half_matrix_E8_exact' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Cuda_V5_Cpu_V4_Proof.fused_half_matrix_E8_exact

/-- info: 'Cuda_V5_Cpu_V4_Proof.fused_half_matrix_BW16_exact' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Cuda_V5_Cpu_V4_Proof.fused_half_matrix_BW16_exact

/-- info: 'Cuda_V5_Cpu_V4_Proof.bw16_gs_odd_rows_witness' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Cuda_V5_Cpu_V4_Proof.bw16_gs_odd_rows_witness

/-- info: 'Cuda_V5_Cpu_V4_Proof.fused_half_matrix_L24_exact' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Cuda_V5_Cpu_V4_Proof.fused_half_matrix_L24_exact

/-- info: 'Cuda_V5_Cpu_V4_Proof.residual_exact_fp16_bound_E8' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Cuda_V5_Cpu_V4_Proof.residual_exact_fp16_bound_E8

/-- info: 'Cuda_V5_Cpu_V4_Proof.residual_exact_fp16_bound_BW16' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Cuda_V5_Cpu_V4_Proof.residual_exact_fp16_bound_BW16

/-- info: 'Cuda_V5_Cpu_V4_Proof.residual_exact_fp16_bound_L24' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Cuda_V5_Cpu_V4_Proof.residual_exact_fp16_bound_L24

/-- info: 'Cuda_V5_Cpu_V4_Proof.mma_m16n8k16_tile_bijection' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Cuda_V5_Cpu_V4_Proof.mma_m16n8k16_tile_bijection

/-- info: 'Cuda_V5_Cpu_V4_Proof.smem_xor_swizzle_bank_bijection' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms Cuda_V5_Cpu_V4_Proof.smem_xor_swizzle_bank_bijection

/-- info: 'Cuda_V5_Cpu_V4_Proof.e8_bw16_mul_free_linear_metric_exact' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Cuda_V5_Cpu_V4_Proof.e8_bw16_mul_free_linear_metric_exact

/-- info: 'Cuda_V5_Cpu_V4_Proof.cpu_v4_astar_lower_bound_admissible' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Cuda_V5_Cpu_V4_Proof.cpu_v4_astar_lower_bound_admissible

/-- info: 'Cuda_V5_Cpu_V4_Proof.cpu_v4_vpternlogd_parity_exact' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Cuda_V5_Cpu_V4_Proof.cpu_v4_vpternlogd_parity_exact

end LatticeSimd.Challenge
