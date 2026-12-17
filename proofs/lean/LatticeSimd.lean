import BW16LatticeProof
import Leech24LatticeProof
import LeechGolayGFNIProof
import AlienSuperoptProof
import DualBentK4Proof
import RmsRescalingProof
import CudaV4TrellisProof

/-!
# lattice-simd Umbrella Library (`LatticeSimd.lean`)

Single-import umbrella module exporting all seven positive Pure-`Init` Lean 4.36.0 proof modules:
- `BW16LatticeProof` (`BW16Proof`, 7 printed theorems: RM(1,4) self-orthogonality/weight enumerator, quarter-trellis exactness, BW16 basis/S16 HNF, min norm >= 8 & sharpness)
- `Leech24LatticeProof` (`Leech24Proof`, 11 printed theorems: H6 MDS/self-dual, G24 MOG doubly-even d=8, even unimodular Lambda24/S24 HNF, min norm >= 32 & sharpness, D6 parity lower bound)
- `LeechGolayGFNIProof` (`GFNI_Leech_Proof`, 16 printed theorems: GF(2)-linearity of GFNI affine bytes/Golay syndrome/dual P, H6/G24 GFNI certificates, Kasami exhaustiveness, d_min=8 sphere disjointness, Leech packing-ball uniqueness, Z-parity lower bound)
- `AlienSuperoptProof` (`Alien_Superopt_Proof`, 11 printed theorems: ternlog/lop3 imm8 folding, linear gate XOR homomorphism, 6-op H6 SLP, 4-GFNI syndrome, 12-bit CSA/lop3 popcnt, 2xGolay 5-value norm lattice, Leech Shape-3 linear dot)
- `DualBentK4Proof` (`DualBentK4`, 6 printed theorems: 56-byte dual-bent K(4) symmetry, 16,384-line exhaustive parity, InvSkew4 cardinality, no F2-linear dim-3 Kerdock subcode, PV histogram exactness)
- `RmsRescalingProof` (`RmsRescaling`, 5 printed theorems: double-quantization strict NSR, MMSE < RMS < unbiased MSE ordering, KKT asymmetric rate dominance, exact unit-variance RMS)
- `CudaV4TrellisProof` (`Cuda_V4_Trellis_Proof`, 13 printed theorems: lop3 0x96, half-shift duality, column evenness/pack16 bounds, MOG complement diff, branchless top2/top3, per-sector rescan soundness, 4-reg DP pack non-bleed, P4 tropical merge, G24 Kasami dual inverse, GF(4) hexacode bijection, BW16 dot prerot/BDD prune, mod-64 invariance, bit31/IADD3 wrap penalty)

for minimal-import `Challenge.lean` verification and multi-kernel `lean4export` replay.
-/
