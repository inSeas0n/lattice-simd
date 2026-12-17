/-
  CudaV4TrellisNeg.lean — Authentic Negative Soundness Gate for V4 sm_89 CUDA Proofs (MUST FAIL lean!)
  Corrupts the V4 16-bit column packing layout by overlapping `ct_q` at shift `<< 8` instead of `<< 9`
  (leaving only 8 bits for `cu_h <= 256`), and verifies Lean 4.36.0 REJECTS lossless round-trip on the
  real `K = 3` boundary witness `cu_h = 256, ct_q = 1, cb = 0`!
-/

namespace Cuda_V4_Trellis_Neg

def badPack16Col (cu_h ct_q cb : Nat) : Nat :=
  cu_h ||| (ct_q <<< 8) ||| (cb <<< 15)

-- Witness (cu_h = 256, ct_q = 1, cb = 0): bit 8 of cu_h collides with bit 0 of ct_q -> MUST FAIL!
theorem bad_pack16_overlap_roundtrip_fails :
    ((badPack16Col 256 1 0 >>> 8) &&& 0x3F) = 1 ∧
    ((badPack16Col 256 1 0 &&& 0x1FF) = 256) ∧
    (badPack16Col 256 1 0 ≠ badPack16Col 0 1 0) := by
  decide

end Cuda_V4_Trellis_Neg
