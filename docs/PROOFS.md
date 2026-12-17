# `lattice-simd` (`v1.1.0` archived · `main` `v1.2.0`-ready) Formal Verification Summary

Companion proof inventory to [`../README.md`](../README.md). Every Lean proof is standalone `Init`-only (`leanprover/lean4:v4.36.0`) with zero Mathlib dependency; all eight positive modules are re-exported by [`../proofs/lean/LatticeSimd.lean`](../proofs/lean/LatticeSimd.lean).

## Lean 4.36.0 Proof Matrix (83 Theorems + 6 Negative Gates + Z3 `unsat`)

| Proof File (`proofs/lean/`) | Theorems | Negative Gate | Axioms (`#print axioms`, Lean `4.36.0`) |
| :--- | ---: | :--- | :--- |
| `BW16LatticeProof.lean` | 7 | `BW16LatticeNeg.lean` (`rc=1`) | `0` choice-free, `7` `Classical.choice` |
| `Leech24LatticeProof.lean` | 11 | `Leech24LatticeNeg.lean` (`rc=1`) | `2` choice-free (`1` `[propext]`, `1` `[propext, Quot.sound]`), `9` `Classical.choice` |
| `LeechGolayGFNIProof.lean` | 16 | `LeechGolayGFNINeg.lean` (`rc=1`) | `14` choice-free (`7` `[propext]`, `7` `[propext, Quot.sound]`), `2` `Classical.choice` |
| `AlienSuperoptProof.lean` | 11 | `AlienSuperoptNeg.lean` (`rc=1`) | `9` choice-free (`8` `[propext]`, `1` `[propext, Quot.sound]`), `2` `Classical.choice` |
| `DualBentK4Proof.lean` | 6 | — | `3` choice-free (`1` strictly axiom-free, `2` `[propext]`), `3` `Classical.choice` |
| `RmsRescalingProof.lean` | 5 | — | `0` choice-free, `5` `Classical.choice` |
| `CudaV4TrellisProof.lean` | 13 | `CudaV4TrellisNeg.lean` (`rc=1`) | `5` choice-free (`2` `[propext]`, `3` `[propext, Quot.sound]`), `8` `Classical.choice` |
| `CudaV5CpuV4Proof.lean` | 14 | `CudaV5CpuV4Neg.lean` (`rc=1`) | `14` choice-free (`1` `[propext]`, `13` `[propext, Quot.sound]`), `0` `Classical.choice` |
| **Total** | **83** | **6/6 failing gates** | **1 strictly axiom-free · 47 choice-free · 36 `Classical.choice` · 0 `sorryAx` · 0 `native_decide`** |

Across all 83 theorems under `leanprover/lean4:v4.36.0`, **1 theorem is strictly axiom-free** (`DualBentK4.dual_bent_table_56b_symmetric`), **47 are choice-free** (`1` strictly axiom-free + `21` `[propext]` + `25` `[propext, Quot.sound]`), and **36 use Lean 4's standard classical axioms** (`[propext, Classical.choice, Quot.sound]`), with `0 sorryAx`, `0 native_decide` / `Lean.ofReduceBool`, and `0` custom axioms. *(Note: in Lean `4.36.0`, `Nat.bitwise` depends on `[propext]` via its well-founded definition, which accounts for the 21 `[propext]`-only bitwise/GFNI/XOR-swizzle proofs.)*

`CudaV4TrellisProof.lean` (13 theorems, negative gate `CudaV4TrellisNeg.lean`) formally certifies the V4 `sm_89` CUDA kernel invariants: `lop3<0x96>` ternary XOR & 4-way parity (`v4_lop3_0x96_exact`), half-shift duality (`v4_half_shift_duality`), column-cost evenness & 16-bit lossless `pack16Col` bounds (`v4_column_evenness_and_pack16_bounds`), MOG complement cost-difference exactness (`v4_mog_complement_diff_exact`), GF(4) Hexacode Latin-square bijection (`v4_gf4_hexacode_latin_square_bijection`), branchless 3-`IMNMX` `top2` / 5-`IMNMX` `top3` sorting invariants (`v4_branchless_top2_top3_invariant`), per-sector rescan soundness (`v4_per_sector_rescan_soundness`), 4-register DP bit-packing non-bleed (`v4_four_reg_dp_pack_non_bleed`), `P4` 3-pair tropical merge exactness (`v4_p4_tropical_merge_exact`), `BW16` `0x6CA0` quarter-trellis & BDD pruning (`v4_dot_prerot_bw16_mask_and_bdd_prune`), `G24` Kasami dual inverse across all 4,096 syndromes (`v4_g24_kasami_dual_inverse_and_all_4096_syndromes`), modulo-64 coordinate packing invariance (`v4_mod64_coord_invariance`), and Bit-31 XOR-in-`IADD3` + wrap-around penalty exactness (`v4_bit31_xor_iadd3_and_wrap_penalty`).

`CudaV5CpuV4Proof.lean` (14 choice-free theorems — `1` `[propext]`, `13` `[propext, Quot.sound]`, **0 `Classical.choice`** — paired with negative gate `CudaV5CpuV4Neg.lean`, `rc=1`) formally certifies the V5 `sm_89` CUDA Tensor-Core / fused-half kernels and Zen 5 AVX-512+GFNI+VBMI CPU V4 kernels on `main` (`v1.2.0`-ready):
1. **Fused half-rate matrices & sharp `BW16` parity boundary:** `fused_half_matrix_E8_exact` (`(S * (G_E8 * r)) / 2 = H_E8 * r` + 11-op CSE `mul_E8_v5<1>`), `fused_half_matrix_BW16_exact` (`S * (G_BW16 * r) = GS_BW16 * r`, quarter-streaming CSE, and `S^{-1}/2` dot identity), `bw16_gs_odd_rows_witness` (proving rows 0 and 1 of `GS_BW16` are all-odd while rows 2..15 are all-even, forcing unhalved `SHIFT = K + 1` with `0.5f` query scaling), and `fused_half_matrix_L24_exact` (`(S * (G_L24 * r)) / 2 = H_L24 * r` + `mul_H_L24_avx512` CSE).
2. **Universal lossless IEEE-754 `binary16` (`fp16`) residual bounds:** `residual_exact_fp16_bound_E8` (`|u_i| <= 2^(K+1) <= 64 <= 2048` for `K <= 5`, plus sharp boundary `¬ isFp16ExactInt 2049`), `residual_exact_fp16_bound_BW16` (`|rw_i| <= 2^(K+2) <= 128 <= 2048` and lossless `int8_t` `d0_pk[4]` packing in `[-64, 63]`), and `residual_exact_fp16_bound_L24` (`|u_i| <= 2^(K+2) <= 128 <= 2048` for `K <= 5`).
3. **Batched Tensor-Core MMA & bank-conflict-free SMEM bijections:** `batched_prerotated_dot_bilinear` (universal multi-query bilinearity for `HALF=0`, `HALF=1`, and `BW16` `0.5` scaling), `mma_m16n8k16_tile_bijection` (exhaustive left/right inverse bijections on `sm_89` `mma.sync.aligned.m16n8k16` A `16x16`, B `16x8`, C/D `16x8` fragments plus Leech24 `32x48 = 3*(32x16)` `carry0..3` split), and `smem_xor_swizzle_bank_bijection` (`[propext]`-only proof that `swizA` on `s_A[32][8]` and `swizQ` on `s_Q[M][8]` are collision-free involutions hitting all 32/32 SMEM banks bijectively on write and MMA read).
4. **Zero-multiply linear metric & Zen 5 CPU V4 A*/GFNI/MOG invariants:** `e8_bw16_mul_free_linear_metric_exact` (exact zero-multiply half-shift, flip-delta ordering, and 8-coord E8 selection), `cpu_v4_astar_lower_bound_admissible` (strict admissibility `astarLB <= exactColCost` and global-minimum optimality of both `cur_lb >= best_valid` and `fast_exit` termination), `cpu_v4_vpternlogd_parity_exact` (`vpternlogd 0x96` 3-way XOR + `l24_gfni_need64` `L24_GFNI_M0/M1/M2` + `vptestmb 0x8040201008040201` exactness over all `2^24` `tb24` vectors and 64 `H6` codewords), and `cpu_v4_mog_complement_diff_exact` (`l24_build_half_metrics` `p=0`/`p=1` shortcuts with `m_lane0 = 0x11111111` bound nibble-for-nibble to all 128 `H6_MOG_MASK24` entries).
- **Negative Gate (`CudaV5CpuV4Neg.lean`, `rc=1`):** `bad_bw16_halving_and_fp16_2049_fails` asserts that row 0 of `G_BW16 @ S` is even and that `2049` is `binary16`-exact; Lean 4.36.0 rejects it as required.

## Z3 `unsat` Superoptimizer & V4 CUDA Invariant Proofs

`alien_silicon/superopt_alien_isa.py` and `verify_lattice_simd.py` independently verify bit-exact equivalence across all input assignments via Z3 `unsat` for:

1. **Superoptimized 3-input Boolean SLP circuits & GFNI `[24,8,8]` affine matrices:**
   - `H6_parity`: 6 `lop3`/`vpternlogd` ops vs. 18 naive XOR2 (`3.00×` compression, depth 2).
   - `G24_parity_PT`: 21 ops vs. 72 naive XOR2 (`3.43×` compression).
   - `G24_dual_P`: 20 ops vs. 72 naive XOR2 (`3.60×` compression).
   - `G24_syndrome`: 28 ops vs. 84 naive XOR2 (`3.00×` compression).
2. **V4 `sm_89` CUDA `NV`/`HNV` bit-vector & trellis invariants (9 live Z3 `unsat` checks in `verify_z3_v4_cuda_invariants`):**
   - `lop3<0x96>` 32-bit ternary XOR & 4-way chained parity; `BW16` `BASE_U_MASKS = 0x6CA0` even-parity & bijectivity; `pack16Col` 16-bit lossless round-trip; Bit-31 XOR-in-`IADD3` + wrap-around penalty for `K in {2, 3}`; 3-`IMNMX` `top2` unsigned branchless insertion; 4-register DP bit-packing non-bleed; `P4` 3-pair tropical merge exactness; `y mod 64` invariance for `K in {2, 3}`; and GF(4) Hexacode Latin-square bijection against `lattice_constants.json`.

## Full Verification Commands

```bash
# 1. Run Z3 unsat equivalence & CUDA proofs + benchmark invariant audit + SHA256 check
uv sync --group dev
uv run python verify_lattice_simd.py --check-sha256

# 2. Run pytest & ruff lint
uv run ruff check verify_lattice_simd.py tests/ nested_voronoi/python/generate_cuda_kernels_v4.py nested_voronoi/python/generate_cuda_kernels_v5.py nested_voronoi/python/generate_cpu_avx512_v4.py
uv run pytest tests/ -q

# 3. Verify all 8 positive (83 thms) + 6 negative Lean 4.36.0 proofs (pin leanprover/lean4:v4.36.0)
ELAN_TOOLCHAIN=leanprover/lean4:v4.36.0 ELAN_NO_UPDATE=1 uv run python verify_lattice_simd.py --check-lean
```
