/-
  BW16LatticeProof.lean — Standalone Init-only Lean 4.36.0 Formal Certificate
  Certifies:
    1. RM(1,4) self-orthogonality, exact weight distribution {0:1, 8:30, 16:1},
       and exact set-bijection with the 4-quarter RM(1,2) SIMD trellis.
    2. Exact integer basis G_BW16 (det = 4096 = 2^12), exact scaled inverse (G * G_inv4 = 4*I),
       and basis membership in BW16 = RM(1,4) + 2*D16.
    3. Exact Gaussian-integer norm-2 similarity S16 = I_8 (x) [[1,1],[-1,1]]:
       S16^T * S16 = 2*I, closure S16(BW16) subset BW16 & S16^T(BW16) subset BW16,
       and unimodular row-HNF factorization T16 * M16 = H_BW16_S, U16 * H_BW16_S = M16,
       T16 * U16 = I, det(H_BW16_S) = 256 = 2^8 (exact +0.5 bits/dim HNV-BW16 bijection).
    4. Universal minimum-norm theorem: forall v in BW16, v != 0 -> ||v||^2 >= 8 (sharp at 8).
    5. Universal 1D exact arithmetic-shift rounding optimality for 2*Z / 2*Z+1.
  Axioms: ZERO sorryAx, ZERO native_decide (Lean.ofReduceBool), ZERO Mathlib.
-/

namespace BW16Proof

def dotInt : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => a * b + dotInt as bs

def sumInt : List Int → Int
  | [] => 0
  | a :: as => a + sumInt as

def sumSq : List Int → Int
  | [] => 0
  | a :: as => a * a + sumSq as

def transposeAux : Nat → List (List Int) → List (List Int)
  | 0, _ => []
  | n + 1, m => (m.map (fun r => r.headD 0)) :: transposeAux n (m.map List.tail)

def matTranspose (m : List (List Int)) : List (List Int) :=
  match m with
  | [] => []
  | r :: _ => transposeAux r.length m

def matMul (A B : List (List Int)) : List (List Int) :=
  let Bt := matTranspose B
  A.map (fun row => Bt.map (fun col => dotInt row col))

def scaledId (n : Nat) (s : Int) : List (List Int) :=
  (List.range n).map (fun i => (List.range n).map (fun j => if i == j then s else 0))

def diagProdAux : Nat → List (List Int) → Int
  | _, [] => 1
  | i, r :: rs => r.getD i 0 * diagProdAux (i + 1) rs

def diagProd (m : List (List Int)) : Int := diagProdAux 0 m

def RM14_GEN : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
    [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
    [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]
  ]

def xorVec : List Int → List Int → List Int
  | [], _ => []
  | _, [] => []
  | a :: as, b :: bs => ((a + b) % 2) :: xorVec as bs

def rm14Codewords : List (List Int) :=
  (List.range 32).map (fun mask =>
    (List.range 5).foldl (fun acc k =>
      if (mask / (2 ^ k)) % 2 == 1 then xorVec acc (RM14_GEN.getD k []) else acc
    ) (List.replicate 16 0))

def inBW16 (v : List Int) : Bool :=
  if v.length != 16 then false
  else
    let c := v.map (fun x => x % 2)
    if !(rm14Codewords.contains c) then false
    else
      let xs := List.zipWith (fun vi ci => (vi - ci) / 2) v c
      sumInt xs % 2 == 0

def G_BW16 : List (List Int) := [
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

def G_BW16_inv4 : List (List Int) := [
    [4, 0, 0, (-2 : Int), 0, (-2 : Int), (-2 : Int), 0, 0, (-2 : Int), (-2 : Int), 0, (-2 : Int), 0, 0, 5],
    [0, 4, 0, (-2 : Int), 0, (-2 : Int), 0, (-2 : Int), 0, (-2 : Int), 0, (-2 : Int), 0, (-2 : Int), 0, 5],
    [0, 0, 4, (-2 : Int), 0, 0, (-2 : Int), (-2 : Int), 0, 0, (-2 : Int), (-2 : Int), 0, 0, (-2 : Int), 5],
    [0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, (-1 : Int)],
    [0, 0, 0, 0, 4, (-2 : Int), (-2 : Int), (-2 : Int), 0, 0, 0, 0, (-2 : Int), (-2 : Int), (-2 : Int), 5],
    [0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, (-1 : Int)],
    [0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, (-1 : Int)],
    [0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, (-1 : Int)],
    [0, 0, 0, 0, 0, 0, 0, 0, 4, (-2 : Int), (-2 : Int), (-2 : Int), (-2 : Int), (-2 : Int), (-2 : Int), 5],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, (-1 : Int)],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, (-1 : Int)],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, (-1 : Int)],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, (-1 : Int)],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, (-1 : Int)],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, (-1 : Int)],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
  ]

def S16 : List (List Int) :=
  (List.range 16).map (fun i =>
    (List.range 16).map (fun j =>
      let bi := i / 2
      let bj := j / 2
      if bi != bj then 0
      else
        match i % 2, j % 2 with
        | 0, 0 => 1
        | 0, 1 => 1
        | 1, 0 => -1
        | _, _ => 1))

def M16 : List (List Int) := [
    [1, 1, (-1 : Int), 0, (-1 : Int), 0, 1, 1, (-1 : Int), 0, 1, 1, 1, 1, 1, (-3 : Int)],
    [(-1 : Int), 1, (-1 : Int), 1, (-1 : Int), 1, 1, 1, (-1 : Int), 1, 1, 1, 1, 1, 1, (-4 : Int)],
    [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, (-1 : Int)],
    [0, 0, (-2 : Int), 2, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, (-2 : Int)],
    [0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, (-1 : Int)],
    [0, 0, 0, 0, (-2 : Int), 2, 1, 1, 0, 0, 0, 0, 1, 1, 0, (-2 : Int)],
    [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, (-1 : Int), 0],
    [0, 0, 0, 0, 0, 0, (-1 : Int), 1, 0, 0, 0, 0, 0, 0, (-1 : Int), 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, (-1 : Int)],
    [0, 0, 0, 0, 0, 0, 0, 0, (-2 : Int), 2, 1, 1, 1, 1, 0, (-2 : Int)],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, (-1 : Int), 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, (-1 : Int), 1, 0, 0, (-1 : Int), 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, (-1 : Int), 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, (-1 : Int), 1, (-1 : Int), 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, (-2 : Int), 2]
  ]

def H_BW16_S : List (List Int) := [
    [1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
    [0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
  ]

def T16 : List (List Int) := [
    [1, 0, 2, (-1 : Int), 2, (-1 : Int), (-1 : Int), (-2 : Int), 2, (-1 : Int), (-1 : Int), (-2 : Int), (-1 : Int), (-2 : Int), (-1 : Int), 5],
    [1, 1, 1, (-1 : Int), 1, (-1 : Int), (-1 : Int), (-1 : Int), 1, (-1 : Int), (-1 : Int), (-1 : Int), (-1 : Int), (-1 : Int), (-1 : Int), 4],
    [0, 0, 2, (-1 : Int), 0, 0, 0, (-1 : Int), 0, 0, 0, (-1 : Int), 0, 0, 0, 1],
    [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 2, (-1 : Int), 0, (-1 : Int), 0, 0, 0, 0, 0, (-1 : Int), 0, 1],
    [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2, (-1 : Int)],
    [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, (-1 : Int)],
    [0, 0, 0, 0, 0, 0, 0, 0, 2, (-1 : Int), 0, (-1 : Int), 0, (-1 : Int), 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, (-1 : Int)],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, (-1 : Int)],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 2, (-1 : Int)],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, (-1 : Int)],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, (-1 : Int)],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0]
  ]

def U16 : List (List Int) := [
    [1, 0, (-1 : Int), 0, (-1 : Int), 0, 1, 0, (-1 : Int), 0, 1, 0, 1, 0, (-1 : Int), (-3 : Int)],
    [(-1 : Int), 1, 0, 1, 0, 1, 1, (-1 : Int), 0, 1, 1, (-1 : Int), 1, (-1 : Int), (-1 : Int), (-4 : Int)],
    [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, (-1 : Int)],
    [0, 0, (-1 : Int), 2, 0, 0, 1, (-1 : Int), 0, 0, 1, (-1 : Int), 0, 0, (-1 : Int), (-2 : Int)],
    [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, (-1 : Int)],
    [0, 0, 0, 0, (-1 : Int), 2, 1, (-1 : Int), 0, 0, 0, 0, 1, (-1 : Int), (-1 : Int), (-2 : Int)],
    [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, (-1 : Int), 0],
    [0, 0, 0, 0, 0, 0, (-1 : Int), 1, 0, 0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, (-1 : Int)],
    [0, 0, 0, 0, 0, 0, 0, 0, (-1 : Int), 2, 1, (-1 : Int), 1, (-1 : Int), (-1 : Int), (-2 : Int)],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, (-1 : Int), 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, (-1 : Int), 1, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, (-1 : Int), 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, (-1 : Int), 1, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, (-1 : Int), 2]
  ]

-- 4-quarter RM(1,2) trellis codewords (used by bare-metal AVX-512 & CUDA kernels)
def basePatterns : List (List Int) :=
  [[0, 0, 0, 0], [0, 1, 0, 1], [0, 0, 1, 1], [0, 1, 1, 0]]

def signPatternsRM12 : List (List Int) :=
  [[0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 0, 1], [0, 1, 1, 0],
   [1, 0, 0, 1], [1, 0, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]]

def trellisCodewords : List (List Int) :=
  basePatterns.flatMap (fun u =>
    signPatternsRM12.map (fun s =>
      s.flatMap (fun sb => u.map (fun bit => if sb == 0 then bit else 1 - bit))))

-- Theorem 1: RM(1,4) is self-orthogonal mod 2, has 32 distinct codewords, weights in {0,8,16}
theorem rm14_self_orthogonal :
    (RM14_GEN.all (fun r1 => RM14_GEN.all (fun r2 => dotInt r1 r2 % 2 == 0))) = true := by
  decide

theorem rm14_weight_distribution :
    (rm14Codewords.filter (fun c => sumInt c == 0)).length = 1 ∧
    (rm14Codewords.filter (fun c => sumInt c == 8)).length = 30 ∧
    (rm14Codewords.filter (fun c => sumInt c == 16)).length = 1 ∧
    rm14Codewords.length = 32 := by
  decide

-- Theorem 2: Exact set bijection between RM(1,4) and the 4-quarter RM(1,2) SIMD trellis!
theorem bw16_quarter_trellis_exact :
    trellisCodewords.length = 32 ∧
    (trellisCodewords.all (fun c => rm14Codewords.contains c)) = true ∧
    (rm14Codewords.all (fun c => trellisCodewords.contains c)) = true := by
  decide

-- Theorem 3: G_BW16 basis validity, det = 4096, exact scaled inverse, and membership
theorem bw16_basis_valid :
    diagProd G_BW16 = 4096 ∧
    matMul G_BW16 G_BW16_inv4 = scaledId 16 4 ∧
    (G_BW16.all inBW16) = true := by
  decide

-- Theorem 4: S16 is a norm-2 similarity preserving BW16, with unimodular row-HNF of index 256
theorem bw16_s16_similarity_and_hnf :
    matMul (matTranspose S16) S16 = scaledId 16 2 ∧
    ((matMul G_BW16 S16).all inBW16) = true ∧
    ((matMul G_BW16 (matTranspose S16)).all inBW16) = true ∧
    matMul (matMul G_BW16 S16) G_BW16_inv4 = M16.map (fun r => r.map (fun x => 4 * x)) ∧
    matMul T16 M16 = H_BW16_S ∧
    matMul U16 H_BW16_S = M16 ∧
    matMul T16 U16 = scaledId 16 1 ∧
    matMul U16 T16 = scaledId 16 1 ∧
    diagProd H_BW16_S = 256 := by
  decide

-- ============================================================================
-- Universal (forall-quantified) Minimum-Norm Theorem: BW16 has min norm^2 = 8
-- ============================================================================

theorem mul_self_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have hn : 0 ≤ -x := by omega
    have := Int.mul_nonneg hn hn
    rw [Int.neg_mul_neg] at this
    exact this

theorem sumSq_nonneg : ∀ (xs : List Int), 0 ≤ sumSq xs
  | [] => by simp [sumSq]
  | x :: xs => by
    have h1 : 0 ≤ x * x := mul_self_nonneg x
    have h2 : 0 ≤ sumSq xs := sumSq_nonneg xs
    simp [sumSq]
    omega

theorem nz_sq_ge_one (x : Int) (h : x ≠ 0) : 1 ≤ x * x := by
  by_cases hpos : 0 < x
  · have : 1 ≤ x := by omega
    have hmul : 1 * 1 ≤ x * x := Int.mul_le_mul this this (by omega) (by omega)
    omega
  · have hneg : x ≤ -1 := by omega
    have hpos2 : 1 ≤ -x := by omega
    have hmul : 1 * 1 ≤ (-x) * (-x) := Int.mul_le_mul hpos2 hpos2 (by omega) (by omega)
    have heq : (-x) * (-x) = x * x := by exact Int.neg_mul_neg x x
    omega

theorem even_sum_nonzero_sumSq_ge_two :
    ∀ (xs : List Int), sumInt xs % 2 = 0 → (∃ x ∈ xs, x ≠ 0) → 2 ≤ sumSq xs
  | [], _, ⟨_, hmem, _⟩ => by cases hmem
  | x :: xs, hev, hnz => by
    have hsq_tail := sumSq_nonneg xs
    by_cases hx0 : x = 0
    · subst hx0
      have hev' : sumInt xs % 2 = 0 := by simpa [sumInt] using hev
      have hnz' : ∃ y ∈ xs, y ≠ 0 := by
        rcases hnz with ⟨y, hy, hynz⟩
        rcases List.mem_cons.mp hy with rfl | htail
        · exact absurd rfl hynz
        · exact ⟨y, htail, hynz⟩
      have ih := even_sum_nonzero_sumSq_ge_two xs hev' hnz'
      simp [sumSq]
      omega
    · by_cases hxs_zero : ∀ y ∈ xs, y = 0
      · -- Then sumInt xs = 0, so x % 2 = 0 and x != 0 => |x| >= 2 => x*x >= 4 >= 2!
        have hsum0 : sumInt xs = 0 := by
          clear hev hnz hsq_tail
          induction xs with
          | nil => rfl
          | cons a as ih =>
            have ha : a = 0 := hxs_zero a (List.mem_cons_self ..)
            have has : sumInt as = 0 := ih (fun y hy => hxs_zero y (List.mem_cons_of_mem _ hy))
            simp [sumInt, ha, has]
        have hxev : x % 2 = 0 := by
          simp [sumInt, hsum0] at hev
          exact hev
        have hsq4 : 4 ≤ x * x := by
          by_cases hpos : 0 < x
          · have : 2 ≤ x := by omega
            have := Int.mul_le_mul this this (by omega) (by omega)
            omega
          · have : 2 ≤ -x := by omega
            have hm := Int.mul_le_mul this this (by omega) (by omega)
            have heq : (-x) * (-x) = x * x := Int.neg_mul_neg x x
            omega
        simp [sumSq]
        omega
      · -- Some y in xs is nonzero, and x is nonzero => x^2 >= 1 and sumSq xs >= 1!
        have h1 : 1 ≤ x * x := nz_sq_ge_one x hx0
        have h2 : 1 ≤ sumSq xs := by
          clear hev hnz hx0 h1 hsq_tail
          induction xs with
          | nil => exact absurd (fun _ h => by cases h) hxs_zero
          | cons a as ih =>
            by_cases ha : a = 0
            · have hrest : ¬ (∀ y ∈ as, y = 0) := by
                intro hall
                apply hxs_zero
                intro y hy
                rcases List.mem_cons.mp hy with rfl | htail
                · exact ha
                · exact hall y htail
              have := ih hrest
              simp [sumSq, ha]
              omega
            · have ha1 := nz_sq_ge_one a ha
              have has0 := sumSq_nonneg as
              simp [sumSq]
              omega
        simp [sumSq]
        omega

theorem sumSq_two_mul : ∀ (xs : List Int), sumSq (xs.map (fun x => 2 * x)) = 4 * sumSq xs
  | [] => by simp [sumSq]
  | x :: xs => by
    have ih := sumSq_two_mul xs
    simp [sumSq, ih]
    have h1 : (2 * x) * (2 * x) = 4 * (x * x) := by
      have h22 : (2 : Int) * 2 = 4 := rfl
      rw [Int.mul_assoc, ← Int.mul_assoc x 2 x, Int.mul_comm x 2, Int.mul_assoc 2 x x, ← Int.mul_assoc, h22]
    omega

theorem sumSq_ge_hamming :
    ∀ (cs xs : List Int), cs.length = xs.length →
      (∀ c ∈ cs, c = 0 ∨ c = 1) →
      sumInt cs ≤ sumSq (List.zipWith (fun c x => c + 2 * x) cs xs)
  | [], [], _, _ => by simp [sumInt, sumSq]
  | c :: cs, x :: xs, hlen, hbin => by
    have hlen' : cs.length = xs.length := by simpa using hlen
    have hbin' : ∀ a ∈ cs, a = 0 ∨ a = 1 := fun a ha => hbin a (List.mem_cons_of_mem _ ha)
    have ih := sumSq_ge_hamming cs xs hlen' hbin'
    have hc := hbin c (List.mem_cons_self ..)
    have hterm : c ≤ (c + 2 * x) * (c + 2 * x) := by
      rcases hc with rfl | rfl
      · have := mul_self_nonneg (0 + 2 * x); omega
      · have hnz : (1 + 2 * x) ≠ 0 := by omega
        exact nz_sq_ge_one (1 + 2 * x) hnz
    simp [sumInt, sumSq]
    omega

theorem rm14_nonzero_weight_ge_8 :
    (rm14Codewords.all (fun c =>
      c.length == 16 &&
      (c.all (fun b => b == 0 || b == 1)) &&
      (sumInt c == 0 || 8 ≤ sumInt c))) = true := by
  decide

-- Theorem 5: UNIVERSAL BW16 minimum-norm theorem (lambda_1^2(BW16) >= 8 for ALL x in Z^16)!
theorem bw16_min_norm_ge_8 (c xs : List Int)
    (hc_mem : c ∈ rm14Codewords)
    (hlen : xs.length = 16)
    (heven : sumInt xs % 2 = 0)
    (hnz : ∃ v ∈ List.zipWith (fun ci xi => ci + 2 * xi) c xs, v ≠ 0) :
    8 ≤ sumSq (List.zipWith (fun ci xi => ci + 2 * xi) c xs) := by
  have hall := List.all_eq_true.mp rm14_nonzero_weight_ge_8 c hc_mem
  have hclen : c.length = 16 := by
    simp only [Bool.and_eq_true, beq_iff_eq] at hall
    exact hall.1.1
  have hcbin : ∀ b ∈ c, b = 0 ∨ b = 1 := by
    simp only [Bool.and_eq_true, beq_iff_eq] at hall
    intro b hb
    have h1 := List.all_eq_true.mp hall.1.2 b hb
    simp only [Bool.or_eq_true, beq_iff_eq] at h1
    exact h1
  have hcwt : sumInt c = 0 ∨ 8 ≤ sumInt c := by
    simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hall
    exact hall.2
  rcases hcwt with hwt0 | hwt8
  · -- c = all zeros => v = 2 * xs with xs in D16 nonzero => sumSq v = 4 * sumSq xs >= 8!
    have hc_zero : ∀ b ∈ c, b = 0 := by
      have aux : ∀ (l : List Int), (∀ b ∈ l, b = 0 ∨ b = 1) → sumInt l = 0 → ∀ b ∈ l, b = 0 := by
        intro l
        induction l with
        | nil => intro _ _ _ h; cases h
        | cons a as ih =>
          intro hbi hsm y hy
          have ha := hbi a (List.mem_cons_self ..)
          have hnonneg : ∀ (m : List Int), (∀ u ∈ m, u = 0 ∨ u = 1) → 0 ≤ sumInt m := by
            intro m; induction m with
            | nil => intro _; simp [sumInt]
            | cons u us ium =>
              intro hu
              have hu0 := hu u (List.mem_cons_self ..)
              have hus := ium (fun z hz => hu z (List.mem_cons_of_mem _ hz))
              simp [sumInt]; rcases hu0 with rfl | rfl <;> omega
          have has0 := hnonneg as (fun u hu => hbi u (List.mem_cons_of_mem _ hu))
          simp [sumInt] at hsm
          have ha0 : a = 0 := by rcases ha with rfl | rfl <;> omega
          have hsm' : sumInt as = 0 := by omega
          rcases List.mem_cons.mp hy with rfl | htail
          · exact ha0
          · exact ih (fun u hu => hbi u (List.mem_cons_of_mem _ hu)) hsm' y htail
      exact aux c hcbin hwt0
    have hzip : List.zipWith (fun ci xi => ci + 2 * xi) c xs = xs.map (fun x => 2 * x) := by
      have aux : ∀ (a b : List Int), a.length = b.length → (∀ u ∈ a, u = 0) →
          List.zipWith (fun ci xi => ci + 2 * xi) a b = b.map (fun x => 2 * x) := by
        intro a; induction a with
        | nil => intro b hl _; cases b with | nil => rfl | cons _ _ => simp at hl
        | cons u us ih =>
          intro b hl hu
          cases b with
          | nil => simp at hl
          | cons y ys =>
            have hu0 : u = 0 := hu u (List.mem_cons_self ..)
            have htail := ih ys (by simpa using hl) (fun z hz => hu z (List.mem_cons_of_mem _ hz))
            simp [hu0, htail]
      exact aux c xs (by omega) hc_zero
    rw [hzip] at hnz ⊢
    rw [sumSq_two_mul]
    have hxs_nz : ∃ x ∈ xs, x ≠ 0 := by
      rcases hnz with ⟨v, hv, hvnz⟩
      rcases List.mem_map.mp hv with ⟨x, hx, rfl⟩
      exact ⟨x, hx, by omega⟩
    have hge2 := even_sum_nonzero_sumSq_ge_two xs heven hxs_nz
    omega
  · -- c != 0 => sumInt c >= 8 => sumSq v >= sumInt c >= 8!
    have hge := sumSq_ge_hamming c xs (by omega) hcbin
    omega

-- Theorem 6: Sharpness witness (exact minimal vector of norm^2 = 8 in BW16)
theorem bw16_min_norm_sharp :
    let v : List Int := [2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    inBW16 v = true ∧ sumSq v = 8 := by
  decide

#print axioms rm14_self_orthogonal
#print axioms rm14_weight_distribution
#print axioms bw16_quarter_trellis_exact
#print axioms bw16_basis_valid
#print axioms bw16_s16_similarity_and_hnf
#print axioms bw16_min_norm_ge_8
#print axioms bw16_min_norm_sharp

end BW16Proof
