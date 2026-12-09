/-
  AlienSuperoptNeg.lean — Authentic Negative Soundness Gate (MUST FAIL lean.exe!)
  Corrupts 1 single bit of the synthesized CSA `popcnt12_le3` gate (`0x03 -> 0x07`)
  and verifies Lean 4 REJECTS equivalence on witness `x = 0x24A` (weight 4)!
-/

namespace Alien_Superopt_Neg

def ternlogBit (a b c : Bool) (imm8 : Nat) : Bool :=
  let idx := (if a then 4 else 0) + (if b then 2 else 0) + (if c then 1 else 0)
  ((imm8 >>> idx) &&& 1) == 1

def badCsaLe3 (x : Nat) : Bool :=
  let w0  := x.testBit 0;  let w1  := x.testBit 1;  let w2  := x.testBit 2
  let w3  := x.testBit 3;  let w4  := x.testBit 4;  let w5  := x.testBit 5
  let w6  := x.testBit 6;  let w7  := x.testBit 7;  let w8  := x.testBit 8
  let w9  := x.testBit 9;  let w10 := x.testBit 10; let w11 := x.testBit 11
  let w12 := ternlogBit w0 w1 w2 0x96
  let w13 := ternlogBit w0 w1 w2 0xE8
  let w14 := ternlogBit w3 w4 w5 0x96
  let w15 := ternlogBit w3 w4 w5 0xE8
  let w16 := ternlogBit w6 w7 w8 0x96
  let w17 := ternlogBit w6 w7 w8 0xE8
  let w18 := ternlogBit w9 w10 w11 0x96
  let w19 := ternlogBit w9 w10 w11 0xE8
  let w20 := ternlogBit w12 w14 w16 0x96
  let w21 := ternlogBit w12 w14 w16 0xE8
  let w22 := ternlogBit w20 w18 w0 0xC0
  let w23 := ternlogBit w13 w15 w17 0xFE
  let w24 := ternlogBit w13 w15 w17 0xE8
  let w25 := ternlogBit w19 w21 w22 0xFE
  let w26 := ternlogBit w19 w21 w22 0xE8
  let w27 := ternlogBit w24 w23 w25 0xF8
  let w28 := ternlogBit w27 w26 w0 0x07
  w28

-- Witness 0x24A (weight 4) disagrees with corrupted 1-bit-flipped gate -> MUST FAIL!
theorem corrupted_csa_le3_rejects_witness_fails :
    badCsaLe3 0x24A = false := by
  decide

end Alien_Superopt_Neg
