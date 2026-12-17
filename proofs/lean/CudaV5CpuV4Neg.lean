/-
  CudaV5CpuV4Neg.lean — Authentic Negative Soundness Gate for V5 CUDA / V4 CPU Proofs (MUST FAIL lean!)
  Tests two genuine mathematical soundness boundaries that V5 CUDA relies upon:
    1. Attempting to halve `G_BW16 @ S` over `Int` (claiming row 0 of `GS_BW16` is even) — FALSE
       because row 0 of `G_BW16 = [1,0,0,1,0,1,1,0,0,1,1,0,1,0,0,1]` rotates under `S` to
       `[1,-1,1,1,1,1,1,-1,1,1,1,-1,1,-1,1,1]` (every entry odd!).
    2. Claiming IEEE-754 `binary16` (`fp16`, 11-bit significand `m < 2048`, exponent `e <= 5`)
       losslessly represents integer `2049` — FALSE (`2049` is the sharp first non-exact integer).
  Lean 4.36.0 MUST reject this file with a genuine kernel proof failure (`rc = 1`).
-/

namespace Cuda_V5_Cpu_V4_Neg

def bw16Row0 : List Int :=
  [1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1]

def rotSAt (v : List Int) (j : Nat) : Int :=
  let p := j / 2
  let a := v.getD (2 * p) 0
  let b := v.getD (2 * p + 1) 0
  if j % 2 = 0 then a + b else b - a

/-- MUST FAIL: asserts `G_BW16 @ S` row 0 is even AND `2049` is IEEE-754 `fp16`-exact. -/
theorem bad_bw16_halving_and_fp16_2049_fails :
    (∀ j : Fin 16, rotSAt bw16Row0 j.val % 2 = 0) ∧
    (∃ m : Fin 2048, ∃ e : Fin 6, m.val * 2 ^ e.val = 2049) := by
  decide

end Cuda_V5_Cpu_V4_Neg
