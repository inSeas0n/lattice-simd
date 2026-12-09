/-
  Leech24LatticeNeg.lean — Companion Negative Soundness Gate (MUST FAIL lean.exe!)
  Attempts to claim a false tighter minimum norm (33 instead of 32) on Leech Lambda_24;
  must be REJECTED by the Lean 4.36.0 kernel.
-/
def sumSq : List Int → Int
  | [] => 0
  | a :: as => a * a + sumSq as

-- False claim: the Leech minimal vector (-3, 1^23) has norm^2 >= 33
theorem leech24_false_tighter_bound :
    33 ≤ sumSq ((-3 : Int) :: List.replicate 23 1) := by
  decide
