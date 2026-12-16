# `lattice-simd` (`v1.0.1`) Formal Verification Summary

Companion proof inventory to [`../README.md`](../README.md). Every Lean proof is standalone `Init`-only (`leanprover/lean4:v4.36.0`) with zero Mathlib dependency.

## Lean 4.36.0 Proof Matrix (56 Theorems + 4 Negative Gates + Z3 `unsat`)

| Proof File (`proofs/lean/`) | Theorems | Negative Gate | Axioms (`#print axioms`) |
| :--- | ---: | :--- | :--- |
| `BW16LatticeProof.lean` | 7 | `BW16LatticeNeg.lean` (`rc=1`) | `0 sorryAx`, `0 native_decide`; standard `[propext, Classical.choice, Quot.sound]` |
| `Leech24LatticeProof.lean` | 11 | `Leech24LatticeNeg.lean` (`rc=1`) | `0 sorryAx`, `0 native_decide`; 2 axiom-free, 9 standard |
| `LeechGolayGFNIProof.lean` | 16 | `LeechGolayGFNINeg.lean` (`rc=1`) | `0 sorryAx`, `0 native_decide`; 14 constructive/axiom-free, 2 standard |
| `AlienSuperoptProof.lean` | 11 | `AlienSuperoptNeg.lean` (`rc=1`) | `0 sorryAx`, `0 native_decide`; 10 constructive/axiom-free, 1 standard |
| `DualBentK4Proof.lean` | 6 | — | `0 sorryAx`, `0 native_decide`; 3 constructive/axiom-free, 3 standard |
| `RmsRescalingProof.lean` | 5 | — | `0 sorryAx`, `0 native_decide`; 5 standard |
| **Total** | **56** | **4/4 failing gates** | **Zero `sorryAx`, zero `native_decide` / `Lean.ofReduceBool` across all 56 theorems** |

29 of 56 theorems are strictly constructive/axiom-free; 27 use Lean 4's standard classical axioms `[propext, Classical.choice, Quot.sound]` via `omega`/`by_cases`.

## Z3 `unsat` Superoptimizer Equivalence Proofs

`alien_silicon/superopt_alien_isa.py` and `verify_lattice_simd.py` independently verify bit-exact equivalence across all input assignments via Z3 `unsat` for the compressed 3-input Boolean SLP circuits:

- `H6_parity`: 6 `lop3`/`vpternlogd` ops vs. 18 naive XOR2 (`3.00×` compression, depth 2).
- `G24_parity_PT`: 21 ops vs. 72 naive XOR2 (`3.43×` compression).
- `G24_dual_P`: 20 ops vs. 72 naive XOR2 (`3.60×` compression).
- `G24_syndrome`: 28 ops vs. 84 naive XOR2 (`3.00×` compression).

## Full Verification Commands

```bash
# 1. Run Z3 unsat equivalence proofs + benchmark invariant audit + SHA256 check
uv sync --group dev
uv run python verify_lattice_simd.py --check-sha256

# 2. Run pytest & ruff lint
uv run ruff check verify_lattice_simd.py tests/
uv run pytest tests/ -q

# 3. Verify all 6 positive + 4 negative Lean 4.36.0 proofs
uv run python verify_lattice_simd.py --check-lean
```
