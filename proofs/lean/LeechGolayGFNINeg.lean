/-
  LeechGolayGFNINeg.lean — Negative Soundness Check (MUST FAIL lean.exe!)
  Flips 1 single bit of the compiled GFNI syndrome matrix M_H1_00 (`0xFF0F63355936536A` -> `0xFF0F63355936536B`)
  and verifies Lean 4 REJECTS zero-syndrome on actual Golay G24 basis codeword 0x44E881!
-/

namespace GFNI_Leech_Neg

def popcnt8 (x : Nat) : Nat :=
  (x &&& 1) + ((x >>> 1) &&& 1) + ((x >>> 2) &&& 1) + ((x >>> 3) &&& 1) +
  ((x >>> 4) &&& 1) + ((x >>> 5) &&& 1) + ((x >>> 6) &&& 1) + ((x >>> 7) &&& 1)

def parity8 (x : Nat) : Nat := popcnt8 x &&& 1

def gf2p8AffineByte (x A : Nat) : Nat :=
  (parity8 (x &&& (A &&& 0xFF)) <<< 7) |||
  (parity8 (x &&& ((A >>> 8) &&& 0xFF)) <<< 6) |||
  (parity8 (x &&& ((A >>> 16) &&& 0xFF)) <<< 5) |||
  (parity8 (x &&& ((A >>> 24) &&& 0xFF)) <<< 4) |||
  (parity8 (x &&& ((A >>> 32) &&& 0xFF)) <<< 3) |||
  (parity8 (x &&& ((A >>> 40) &&& 0xFF)) <<< 2) |||
  (parity8 (x &&& ((A >>> 48) &&& 0xFF)) <<< 1) |||
  parity8 (x &&& ((A >>> 56) &&& 0xFF))

def badSyndromeLo (w : Nat) : Nat :=
  gf2p8AffineByte (w &&& 0xFF) 0xFF0F63355936536B ^^^
  gf2p8AffineByte ((w >>> 8) &&& 0xFF) 0x000F365395060305 ^^^
  gf2p8AffineByte ((w >>> 16) &&& 0xFF) 0x0000000000030509

theorem corrupted_gfni_h1_still_annihilates_basis0_fails :
    badSyndromeLo 0x44E881 = 0 := by
  decide

end GFNI_Leech_Neg
