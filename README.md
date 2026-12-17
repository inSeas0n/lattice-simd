<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="lattice-simd (v1.1.0 archived, main v1.2.0-ready): Zen 5 AVX-512+GFNI CPU V4 and zero-spill V5 CUDA sm_89 Tensor-Core exact-integer lattice quantization with 83 Lean 4 + Z3 proofs" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/inSeas0n/lattice-simd/releases/tag/v1.1.0"><img src="https://img.shields.io/github/v/release/inSeas0n/lattice-simd?style=flat-square&color=3085ff&label=Release" alt="Release v1.1.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25322631"><img src="https://img.shields.io/badge/v1.1.0_DOI-10.5281%2Fzenodo.25322631-3085ff?style=flat-square" alt="v1.1.0 DOI"></a>
  <a href="https://github.com/inSeas0n/lattice-simd/actions/workflows/verify.yml"><img src="https://img.shields.io/github/actions/workflow/status/inSeas0n/lattice-simd/verify.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/License-MIT_OR_Apache--2.0-30b89b?style=flat-square" alt="License: MIT OR Apache-2.0"></a>
  <a href="https://jordanendres.com/systems#lattice-simd"><img src="https://img.shields.io/badge/Hub-jordanendres.com-7472fe?style=flat-square" alt="Systems Hub"></a>
  <a href="https://jordanendres.com/papers/lattice-simd.pdf"><img src="https://img.shields.io/badge/Preprint-6pp_PDF-0f9d58?style=flat-square" alt="6-Page Preprint PDF"></a>
</p>

<!-- fleet:constellation:start -->
> **[@inSeas0n Research Constellation](https://github.com/inSeas0n)** · [Pillar II · Silicon & ML](https://jordanendres.com/systems) · Related: [`lattice-quantizer-records`](https://github.com/inSeas0n/lattice-quantizer-records) · [`Cone-RaBitQ`](https://github.com/inSeas0n/Cone-RaBitQ) · [`SphereLUT`](https://github.com/inSeas0n/SphereLUT) · [Agent Index](llms.txt) · [All 16 Repos](https://github.com/inSeas0n/inSeas0n/blob/main/docs/CATALOG.md)
<!-- fleet:constellation:end -->

# `lattice-simd` (`v1.1.0` archived · `main` `v1.2.0`-ready)

`lattice-simd` compiles exact-integer Nested Voronoi (`E₈`, `BW₁₆`, Leech `Λ₂₄`) lattice quantizers and evolutionary ternary Boolean (`lop3` / `vpternlogd` / `GFNI`) circuits directly onto Zen 5 AVX-512+GFNI+VBMI and NVIDIA `sm_89` CUDA silicon.

On `main` (`v1.2.0`-ready, extending archived Zenodo `v1.1.0`), it ships **83** standalone `Init`-only Lean `4.36.0` theorems (`47` choice-free, `0 sorryAx`, `0 native_decide`), **6** failing negative gates, Z3 `unsat` circuit/kernel proofs, **82/82** zero-spill V5 `sm_89` Tensor-Core batched GEMM kernels (`E₈` `41.98 TF/s`, `1.37×` vs `FP16-MMA-TC`), **Zen 5 CPU V4** (`8.4×–19.7×` vs V3), Stage 4 `SphereLUT` kernels, and our honest 91-run Stage 2 LLM PTQ kill audit (`GO=0, PIVOT=9, KILL=82`).

### Key Verified Results (`v1.1.0` archived · `main` `v1.2.0`-ready)

| Subsystem | Target Silicon | Key Result | Verification |
| :--- | :--- | :--- | :--- |
| **Exact-Integer `NV`/`HNV` (`E₈`, `BW₁₆`, `Λ₂₄`)** | Zen 5 + `sm_89` | **`Λ₂₄` within `0.84–1.14 dB` of Shannon · `R10@10 = 0.616`** | **`0` mismatches (15,360 blocks) + Lean 4** |
| **V5 `sm_89` Tensor-Core Batched GEMM (`main`)** | NVIDIA `sm_89` CUDA | **`E₈` `0.835 ms` (`M=1`) / `41.98 TF/s` (`M=64`, `1.37×` FP16-TC) · `BW₁₆` `20.02 TF/s` · `Λ₂₄` `0.211 ms/q` (`50×` amort.)** | **`0` spill (82/82), `0.0` MMA err, `12,480` blks + Lean 4** |
| **Zen 5 CPU V4 AVX-512+GFNI+VBMI (`main`)** | AMD Ryzen 7 9800X3D | **`E₈` `15.07 ns/v` (`9.4×–13.6×` vs V3, beats FP16) · `BW₁₆` `47.16 ns/v` (`4.8×–19.7×`) · `Λ₂₄` `367–386 ns/v` (`8.4×–12.3×`)** | **`0` errs (`12,480` blks), `7.52e-8` (57 cfgs), MSVC+Clang** |
| **V4 `sm_89` Zero-Spill `NV`/`HNV` GEMV (`v1.1.0`)** | NVIDIA `sm_89` CUDA | **`Λ₂₄` `10.84 ms` (`19.3×–30.2×` vs V3) · `BW₁₆` `2.94–3.38 ms` · `E₈` `170.5 GB/s`** | **`0` spill (42/42), `12,480` blks + Lean 4 / Z3** |
| **`GFNI-2xGolay 1.00b` (`vpermb`)** | Zen 5 AVX-512+GFNI | **`4.99 dB` SQNR · `0.953` R@10 · `1.33 ns/v` cold 8T** | **7-for-7 Pareto win** vs `E8Q-FS` & `RaBitQ` |
| **Golay `BDD` & Leech Packing** | Zen 5 AVX-512+GFNI | **`0.236 ns/cw` (`30.2×`) · `8.31 ns/vec` (`23.7×`)** | **`0` errors over all `2²⁴` words** + Lean 4 |
| **1M×768d FastScan & `lop3` SLP** | NVIDIA `sm_89` CUDA | **`14.03 Bv/s` (`33.5×` FP16) · `3.0–3.6×` op cut** | **Z3 `unsat` circuit equivalence** |
| **Stage 4 `SphereLUT` + Stage 2 PTQ Kill** | Zen 5 + `sm_89` | **`17.83 eq-TFLOPS` · `21.9×` `lm_head` pruner** | **Honest PTQ audit (`GO=0, KILL=82`)** |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/pareto-silicon-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/pareto-silicon-light.svg">
    <img alt="Zen 5 AVX-512 GFNI Pareto frontier, V4 sm_89 zero-spill NV/HNV breakthrough, CUDA sm_89 14.03 Bv/s FastScan, Z3 lop3 circuit compression, and honest Stage 2 PTQ scorecard" src="assets/pareto-silicon-light.svg" width="100%">
  </picture>
</p>

## 60-Second Quickstart & Verification

```bash
# 1. Z3 unsat equivalence proofs + benchmark invariant audit + SHA256 check
uv sync --group dev
uv run python verify_lattice_simd.py --check-sha256

# 2. Lint & unit test suite
uv run ruff check verify_lattice_simd.py tests/ nested_voronoi/python/generate_cuda_kernels_v4.py nested_voronoi/python/generate_cuda_kernels_v5.py nested_voronoi/python/generate_cpu_avx512_v4.py
uv run pytest tests/ -q

# 3. Verify all 83 Lean 4.36.0 theorems + 6 failing negative gates (pin leanprover/lean4:v4.36.0)
ELAN_TOOLCHAIN=leanprover/lean4:v4.36.0 ELAN_NO_UPDATE=1 uv run python verify_lattice_simd.py --check-lean
```

## Deep-Dive Documentation

- **Three Systems Pillars & Benchmarks:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Unified `S_d` exact-integer `NV`/`HNV`, V5 `sm_89` zero-spill Tensor-Core batched GEMM & wide-`D` L2-cliff roofline, Zen 5 CPU V4 AVX-512+GFNI+VBMI (`L24_Horiz_U16_GFNI`), V4 `sm_89` 6-way Leech24 shootout, `lop3`/GFNI superoptimization, `GFNI-2xGolay` 7-for-7 Pareto breakdown, and Stage 4 `SphereLUT`.
- **Formal Proofs & Z3 Audit:** [`docs/PROOFS.md`](docs/PROOFS.md) — All 83 Lean 4.36.0 theorems across 8 modules (`1` strictly axiom-free, `47` choice-free), 6 negative gates, axiom inventory, and Z3 `unsat` circuits & V4 CUDA trellis/packing invariants.
- **Honest Stage 2 LLM PTQ Kill Audit:** [`docs/lattice_llm_ptq_audit.md`](docs/lattice_llm_ptq_audit.md) · [Lab Note on jordanendres.com](https://jordanendres.com/notes#lattice-llm) · Stage 5 QAT follow-up in [`inSeas0n/SphereLUT`](https://github.com/inSeas0n/SphereLUT).
- **Manuscript & Agent Index:** [`paper/main.tex`](paper/main.tex) · [6-Page Preprint PDF](https://jordanendres.com/papers/lattice-simd.pdf) · [`llms.txt`](llms.txt) · [`AGENTS.md`](AGENTS.md) · [`SHA256SUMS.txt`](SHA256SUMS.txt) · Concept DOI [`10.5281/zenodo.25025977`](https://doi.org/10.5281/zenodo.25025977).

<details>
<summary>BibTeX Citation (lattice-simd v1.1.0)</summary>

```bibtex
@software{endres2026latticesimd,
  author       = {Jordan D. Endres},
  title        = {lattice-simd: Bare-Metal Exact-Integer Nested Voronoi (E8, BW16, Leech24), Alien-Silicon GFNI/lop3 Superoptimization, and SphereLUT Quantization Kernels},
  year         = {2026},
  month        = dec,
  version      = {1.1.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25322631},
  url          = {https://doi.org/10.5281/zenodo.25322631}
}
```

</details>

## Licensing & Attribution

- **Source Code** (`nested_voronoi/`, `alien_silicon/`, `spherelut/`, `verify_lattice_simd.py`, `tests/`): **`MIT OR Apache-2.0`** ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)). **Proofs & Data** (`proofs/lean/`, `benchmarks/`, `SHA256SUMS.txt`): **CC0-1.0** ([LICENSE-DATA-CC0](LICENSE-DATA-CC0)). **Paper & Docs** (`paper/`, `docs/`): **CC-BY-4.0**.
- **Author:** Jordan D. Endres — Independent Researcher ([jordanendres.com](https://jordanendres.com) · [ORCID `0009-0007-1081-324X`](https://orcid.org/0009-0007-1081-324X) · [jdendres93@gmail.com](mailto:jdendres93@gmail.com)).

*AI Assistance Disclosure:* Research tooling, formalization scripts, and manuscript drafts are developed with AI assistance (Gemini 4 Neon xHigh); all mathematical statements, Lean 4 / Z3 proofs, and empirical benchmarks are independently machine-verified and human-reviewed.

*Affiliation Disclaimer:* This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.
