/-
  BW16LatticeNeg.lean — Companion Negative Soundness Gate (MUST FAIL lean.exe!)
  Attempts to claim a false tighter minimum norm (9 instead of 8) on BW16;
  must be REJECTED by the Lean 4.36.0 kernel.
-/
def sumSq : List Int → Int
  | [] => 0
  | a :: as => a * a + sumSq as

-- False claim: the BW16 minimal vector [2, 2, 0^14] has norm^2 >= 9
theorem bw16_false_tighter_bound :
    9 ≤ sumSq [2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] := by
  decide
