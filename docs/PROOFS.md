# `lattice-simd` (`v1.1.0`) Formal Verification Summary

Companion proof inventory to [`../README.md`](../README.md). Every Lean proof is standalone `Init`-only (`leanprover/lean4:v4.36.0`) with zero Mathlib dependency.

## Lean 4.36.0 Proof Matrix (69 Theorems + 5 Negative Gates + Z3 `unsat`)

| Proof File (`proofs/lean/`) | Theorems | Negative Gate | Axioms (`#print axioms`, Lean `4.36.0`) |
| :--- | ---: | :--- | :--- |
| `BW16LatticeProof.lean` | 7 | `BW16LatticeNeg.lean` (`rc=1`) | `0` choice-free, `7` `Classical.choice` |
| `Leech24LatticeProof.lean` | 11 | `Leech24LatticeNeg.lean` (`rc=1`) | `2` choice-free (`1` `[propext]`, `1` `[propext, Quot.sound]`), `9` `Classical.choice` |
| `LeechGolayGFNIProof.lean` | 16 | `LeechGolayGFNINeg.lean` (`rc=1`) | `14` choice-free (`7` `[propext]`, `7` `[propext, Quot.sound]`), `2` `Classical.choice` |
| `AlienSuperoptProof.lean` | 11 | `AlienSuperoptNeg.lean` (`rc=1`) | `9` choice-free (`8` `[propext]`, `1` `[propext, Quot.sound]`), `2` `Classical.choice` |
| `DualBentK4Proof.lean` | 6 | — | `3` choice-free (`1` strictly axiom-free, `2` `[propext]`), `3` `Classical.choice` |
| `RmsRescalingProof.lean` | 5 | — | `0` choice-free, `5` `Classical.choice` |
| `CudaV4TrellisProof.lean` | 13 | `CudaV4TrellisNeg.lean` (`rc=1`) | `5` choice-free (`2` `[propext]`, `3` `[propext, Quot.sound]`), `8` `Classical.choice` |
| **Total** | **69** | **5/5 failing gates** | **1 strictly axiom-free · 33 choice-free · 36 `Classical.choice` · 0 `sorryAx` · 0 `native_decide`** |

Across all 69 theorems under `leanprover/lean4:v4.36.0`, **1 theorem is strictly axiom-free** (`DualBentK4.dual_bent_table_56b_symmetric`), **33 are choice-free** (`1` strictly axiom-free + `20` `[propext]` + `12` `[propext, Quot.sound]`), and **36 use Lean 4's standard classical axioms** (`[propext, Classical.choice, Quot.sound]`), with `0 sorryAx`, `0 native_decide` / `Lean.ofReduceBool`, and `0` custom axioms. *(Note: in Lean `4.36.0`, `Nat.bitwise` depends on `[propext]` via its well-founded definition, which accounts for the 20 `[propext]`-only bitwise/GFNI proofs.)*

`CudaV4TrellisProof.lean` (13 theorems, negative gate `CudaV4TrellisNeg.lean`) formally certifies the V4 `sm_89` CUDA kernel invariants: `lop3<0x96>` ternary XOR & 4-way parity (`v4_lop3_0x96_exact`), half-shift duality (`v4_half_shift_duality`), column-cost evenness & 16-bit lossless `pack16Col` bounds (`v4_column_evenness_and_pack16_bounds`), MOG complement cost-difference exactness (`v4_mog_complement_diff_exact`), GF(4) Hexacode Latin-square bijection (`v4_gf4_hexacode_latin_square_bijection`), branchless 3-`IMNMX` `top2` / 5-`IMNMX` `top3` sorting invariants (`v4_branchless_top2_top3_invariant`), per-sector rescan soundness (`v4_per_sector_rescan_soundness`), 4-register DP bit-packing non-bleed (`v4_four_reg_dp_pack_non_bleed`), `P4` 3-pair tropical merge exactness (`v4_p4_tropical_merge_exact`), `BW16` `0x6CA0` quarter-trellis & BDD pruning (`v4_dot_prerot_bw16_mask_and_bdd_prune`), `G24` Kasami dual inverse across all 4,096 syndromes (`v4_g24_kasami_dual_inverse_and_all_4096_syndromes`), modulo-64 coordinate packing invariance (`v4_mod64_coord_invariance`), and Bit-31 XOR-in-`IADD3` + wrap-around penalty exactness (`v4_bit31_xor_iadd3_and_wrap_penalty`).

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
# 1. Run Z3 unsat equivalence & V4 CUDA proofs + benchmark invariant audit + SHA256 check
uv sync --group dev
uv run python verify_lattice_simd.py --check-sha256

# 2. Run pytest & ruff lint
uv run ruff check verify_lattice_simd.py tests/ nested_voronoi/python/generate_cuda_kernels_v4.py
uv run pytest tests/ -q

# 3. Verify all 7 positive (69 thms) + 5 negative Lean 4.36.0 proofs
uv run python verify_lattice_simd.py --check-lean
```
