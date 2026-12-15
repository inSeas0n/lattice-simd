<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="lattice-simd (v1.0.1): Zen 5 AVX-512+GFNI and CUDA sm_89 exact-integer lattice quantization with 56 Lean 4 + Z3 proofs" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/inSeas0n/lattice-simd/releases/tag/v1.0.1"><img src="https://img.shields.io/github/v/release/inSeas0n/lattice-simd?style=flat-square&color=3085ff&label=Release" alt="Release v1.0.1"></a>
  <a href="https://doi.org/10.5281/zenodo.25025978"><img src="https://img.shields.io/badge/v1.0.1_DOI-10.5281%2Fzenodo.25025978-3085ff?style=flat-square" alt="v1.0.1 DOI"></a>
  <a href="https://doi.org/10.5281/zenodo.25025977"><img src="https://img.shields.io/badge/Concept_DOI-10.5281%2Fzenodo.25025977-5c6370?style=flat-square" alt="Concept DOI"></a>
  <a href="https://github.com/inSeas0n/lattice-simd/actions/workflows/verify.yml"><img src="https://img.shields.io/github/actions/workflow/status/inSeas0n/lattice-simd/verify.yml?branch=main&style=flat-square&label=CI" alt="Verify lattice-simd"></a>
  <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/Code-MIT_OR_Apache--2.0-3085ff?style=flat-square" alt="Code License: MIT OR Apache-2.0"></a><br>
  <a href="LICENSE-DATA-CC0"><img src="https://img.shields.io/badge/Data_%26_Proofs-CC0--1.0-30b89b?style=flat-square" alt="Data License: CC0-1.0"></a>
  <a href="https://creativecommons.org/licenses/by/4.0/"><img src="https://img.shields.io/badge/Paper-CC--BY--4.0-e5a000?style=flat-square" alt="Paper License: CC-BY-4.0"></a>
  <a href="https://orcid.org/0009-0007-1081-324X"><img src="https://img.shields.io/badge/ORCID-0009--0007--1081--324X-a6ce39?style=flat-square&logo=orcid&logoColor=white" alt="ORCID"></a>
  <a href="https://jordanendres.com/systems#lattice-simd"><img src="https://img.shields.io/badge/Pareto_Hub-lattice--simd-7472fe?style=flat-square" alt="Pareto Hub"></a>
  <a href="https://jordanendres.com/notes#lattice-llm"><img src="https://img.shields.io/badge/Stage_2_PTQ-GO%3D0_%7C_KILL%3D82-fc413f?style=flat-square" alt="Honest LLM PTQ Kill Audit"></a>
</p>

# `lattice-simd` (`v1.0.1`)

**Version `v1.0.1` DOI:** [`10.5281/zenodo.25025978`](https://doi.org/10.5281/zenodo.25025978) *(Concept: [`10.5281/zenodo.25025977`](https://doi.org/10.5281/zenodo.25025977))* · **Showcase:** [jordanendres.com/systems#lattice-simd](https://jordanendres.com/systems#lattice-simd) · **Honest PTQ Audit:** [jordanendres.com/notes#lattice-llm](https://jordanendres.com/notes#lattice-llm)

> **Bare-metal AVX-512, GFNI, VBMI, and CUDA `sm_89` exact-integer lattice quantization ($E_8$, $BW_{16}$, Leech $\Lambda_{24}$), evolutionary `lop3`/`vpternlogd`/GFNI superoptimization, `SphereLUT` kernels, honest LLM PTQ audit, and 56 Lean 4.36.0 + Z3 formal certificates.**

`lattice-simd` consolidates three bare-metal lattice-quantization and formal-verification systems into a single self-contained, reproducible flagship repository accompanied by a publication-grade arXiv manuscript (`paper/main.tex`).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/pareto-silicon-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/pareto-silicon-light.svg">
    <img alt="Zen 5 AVX-512 GFNI Pareto frontier, CUDA sm_89 14.03 Bv/s FastScan, Z3 lop3 circuit compression, and honest Stage 2 PTQ scorecard" src="assets/pareto-silicon-light.svg" width="100%">
  </picture>
</p>

### Headline Hardware & Verification Summary

| Subsystem | Target Silicon | Key Result | Formal / Empirical Proof |
| :--- | :--- | :--- | :--- |
| **`GFNI-2xGolay 1.00b`** (`vpermb`) | Zen 5 AVX-512+GFNI | **`4.99 dB` SQNR · `0.953` R@10 · `1.33 ns/v` cold 8T** | **7-for-7 Pareto win** vs `E8Q-FS` & `RaBitQ` |
| **Golay `BDD` & Leech Packing** | Zen 5 AVX-512+GFNI | **`0.236 ns/cw` (`30.2×`) · `8.31 ns/vec` (`23.7×`)** | **`0` errors over all $2^{24}$ words** + Lean 4 |
| **1M×768d FastScan & `lop3` SLP** | NVIDIA `sm_89` CUDA | **`14.03 Bv/s` (`33.5×` FP16) · `3.0–3.6×` op reduction** | **Z3 `unsat` circuit equivalence** |
| **Stage 4 `SphereLUT` + Stage 2 PTQ** | Zen 5 + `sm_89` | **`17.83 eq-TFLOPS` · `21.9×` `lm_head` pruner** | **Honest 91-run PTQ audit (`GO=0, PIVOT=9, KILL=82`)** |

## Three Consolidated Systems Pillars

### Pillar 1 — Exact-Integer Nested Voronoi (`NV`) & Half-Integer Nested Voronoi (`HNV`) for $E_8, BW_{16}, \Lambda_{24}$ (`nested_voronoi/`)
- **Unified Norm-2 Gaussian Similarity $S_d$:** All three optimal lattices ($`d \in \{8, 16, 24\}`$) close under $`S_d = I_{d/2} \otimes \bigl(\begin{smallmatrix} 1 & 1 \\ -1 & 1 \end{smallmatrix}\bigr)`$ ($S_d^\top S_d = 2 I_d$, index $2^{d/2}$), enabling exact half-integer bitrates $`B \in \{1.5, 2.5, 3.5, 4.5\}`$ alongside integer rates $`B \in \{2.0, 3.0, 4.0\}`$ using pure shift-and-add integer arithmetic and exact Hermite Normal Form (HNF) coset bijections.
- **Saturating Unsigned 16-Bit Tropical Semiring Exact CVP:** Because $\Lambda_{24}$ coordinates share uniform parity (`leech24_pair_sum_diff_even`) and scaled covering radius squared stays $\le 16384$ up to $B = 5.0$, the 4-state MOG Hexacode trellis executes branchlessly in `([0, 65535], min, _mm512_adds_epu16)` inside Zen 5 L1D (`~24 KiB`).
- **Rate-Distortion & Bare-Metal Silicon:**
  - Granular NSM strict hierarchy: $Z = 0.083946 > E_8 = 0.071730 > BW_{16} = 0.068075 > \Lambda_{24} = 0.065728$.
  - Adaptive 4-scale block $\beta$ $\Lambda_{24}$ operates within **`0.84–1.14 dB` of the Shannon bound** (vs. `1.77–2.02 dB` for $E_8$); $D=768$ MIPS `R10@10` at $B=2.5$: `0.469 (Z) -> 0.554 (E8) -> 0.585 (BW16) -> 0.616 (Leech24)`.
  - **Zen 5 AVX-512 (Ryzen 7 9800X3D):** `0` mismatches across 15,360 blocks; `HNV-BW16 D=768 B=3.5 = 526.5 ns` ST (`25.0×` vs. scalar; `116.1 ns` 8T), unrolled `NV-E8 = 255.9 ns` uncontended.
  - **CUDA `sm_89` (RTX 4070 Ti SUPER):** V3 `HNV-E8` (`3.438 ms` at $D=1536$, `1.97×` faster than `FP16-Dense`); V3 fused-dot `HNV-BW16 B=3.5 = 3.907 ms` (`1.17×` faster than `FP16-Dense`); V3 compact bit-packed `HNV-Leech24` achieves a **`4.73×` speedup** over V1 (`988 -> 208.9 ms`).

### Pillar 2 — Alien Silicon Superoptimization: Evolutionary `lop3`/`vpternlogd`/GFNI + `GFNI-2xGolay 1.00b` (`alien_silicon/`)
- **Evolutionary 3-Input Boolean SLP Superoptimizer + Z3 `unsat` Proofs (`superopt_alien_isa.py`):**
  - Discovers depth- and op-minimal ternary XOR (`lop3.b32` / `vpternlogd`) circuits certified bit-exact across all inputs via Z3 `unsat`:
    - Hexacode `H6_parity`: **`6` ops** vs. `18` naive XOR2 (**`3.00×` compression**, depth `2`, `26.89 Tcw/s` on `sm_89`).
    - Extended Golay `G24_parity_PT`: **`21` ops** vs. `72` naive XOR2 (**`3.43×` compression**, `1.74×` GPU speedup).
    - Extended Golay `G24_dual_P`: **`20` ops** vs. `72` naive XOR2 (**`3.60×` compression**).
    - Extended Golay `G24_syndrome`: **`28` ops** vs. `84` naive XOR2 (**`3.00×` compression**).
- **Zen 5 AVX-512 + GFNI + VBMI Breakthroughs (`benchmarks/alien_silicon/gfni_bench_results.json`, `gfni_subbit_fastscan_results.json`):**
  - Extended Golay $G_{24}$ bounded-distance decoding (`BDD`): **`0.236 ns/cw`** warm (`0.151 ns/cw` cold 8T) — **`30.2×` faster than scalar LUT** (`7.12 ns/cw`) and `0` mismatches across all $2^{24}$ binary words (`100.5 ms` exhaustive sweep).
  - Leech $\Lambda_{24}$ packing: **`8.31 ns/vec`** warm (**`23.7×`** vs. base AVX-512 `196.7 ns/vec`); Leech Voronoi CVP: **`171.6 ns/vec`** (**`1.91×`** vs. `326.9 ns/vec`).
  - **`GFNI-2xGolay 1.00b` 7-for-7 Pareto Dominance** ($D = 768$, `vpermb` 8 KiB LUT): beats both `RaBitQ-1.0b` and `E8Q-FS 1.0b` across alignment (`0.8263` vs `0.7982` / `0.8238`), MSE (`0.3172` vs `0.3629` / `0.3213`), SQNR (`4.99 dB` vs `4.40` / `4.93 dB`), IP SNR (`5.06 dB`), raw R@10 (`0.953` vs `0.942` / `0.948`), cold 1T (`1.52 ns/v` vs `1.54` / `1.85`), and cold 8T (`1.33 ns/v`, `72.1 GB/s` vs `1.45` / `1.58`).
- **CUDA `sm_89` FastScan & Zero-LUT `lop3` BDD (`benchmarks/alien_silicon/golay_lop3_sm89_results.json`):**
  - Zero-LUT `lop3` Golay BDD: **`468.1 Gcw/s`** peak (`99.0 Gcw/s` / `606.4 GB/s` cold, `0` mismatches on all 4,096 syndromes).
  - 1M × 768d FastScan (`Golay-[24,8,8] 0.333b`): **`14.03 Bv/s`** cold-L2 (`35.31 Bv/s` warm-L2) — **`33.5×` faster than `FP16-Dense`** and **`2.75×` faster than `RaBitQ-1.0b`** (`5.10 Bv/s`).

### Pillar 3 — Stage 4 Bare-Metal `SphereLUT` Kernels & Honest Stage 2 LLM PTQ Audit (`spherelut/`, `docs/lattice_llm_ptq_audit.md`)
- Bare-metal Zen 5 AVX-512 `VPERMI2B`/`VPERMB` and `sm_89` CUDA `SphereLUT` kernels achieve `0 ULP` scalar/AVX-512 parity, `17.83 eq-TFLOPS` on L3-resident 1B 0.5-bit weights (`3,631 est tok/s`), `6.96×` (`2.0b`) to `20.80×` (`0.5b`) speedups over FP16 on `sm_89` GEMV, and `0.0327 ms` (`21.9×` speedup) on 152K-vocab `Qwen2.5-1.5B` MIPS `lm_head` pruning.
- **Honest Stage 2 PTQ Falsification:** Full 91-run multi-model PTQ scorecard (`GO = 0, PIVOT = 9, KILL = 82`) is archived verbatim in `docs/lattice_llm_ptq_audit.md` and `benchmarks/spherelut/stage2_ptq_scorecard.md`.
- **Stage 5 QAT & Standalone Runtime Follow-Up:** Guided by our Lean 4 NSR/KKT theorems, the full end-to-end Paley-I/Cayley + Block-LDLQ + Sparse-Logit Group STE QAT breakthrough and standalone zero-Python C++20 `CUDA sm_89` / `AVX-512` runtime ship in **[`inSeas0n/SphereLUT`](https://github.com/inSeas0n/SphereLUT)** (`v1.0.0`, DOI [`10.5281/zenodo.25168961`](https://doi.org/10.5281/zenodo.25168961), interactive explorer at [jordanendres.com/spherelut](https://jordanendres.com/spherelut)).

## Formal Verification Summary (56 Lean 4.36.0 Theorems + 4 Negative Gates + Z3 `unsat`)

| Proof File (`proofs/lean/`) | Theorems | Negative Gate | Axioms (`#print axioms`) |
|---|---:|---|---|
| `BW16LatticeProof.lean` | 7 | `BW16LatticeNeg.lean` (`rc=1`) | `0 sorryAx`, `0 native_decide`; standard `[propext, Classical.choice, Quot.sound]` |
| `Leech24LatticeProof.lean` | 11 | `Leech24LatticeNeg.lean` (`rc=1`) | `0 sorryAx`, `0 native_decide`; 2 axiom-free, 9 standard |
| `LeechGolayGFNIProof.lean` | 16 | `LeechGolayGFNINeg.lean` (`rc=1`) | `0 sorryAx`, `0 native_decide`; 14 constructive/axiom-free, 2 standard |
| `AlienSuperoptProof.lean` | 11 | `AlienSuperoptNeg.lean` (`rc=1`) | `0 sorryAx`, `0 native_decide`; 10 constructive/axiom-free, 1 standard |
| `DualBentK4Proof.lean` | 6 | — | `0 sorryAx`, `0 native_decide`; 3 constructive/axiom-free, 3 standard |
| `RmsRescalingProof.lean` | 5 | — | `0 sorryAx`, `0 native_decide`; 5 standard |
| **Total** | **56** | **4/4 failing gates** | **Zero `sorryAx`, zero `native_decide` / `Lean.ofReduceBool` across all 56 theorems** |

*(Note: Every Lean proof is standalone `Init`-only with zero Mathlib dependency. 29 of 56 theorems are strictly constructive/axiom-free; 27 use Lean 4's standard classical axioms `[propext, Classical.choice, Quot.sound]` via `omega`/`by_cases`.)*

## Quick Verification

```bash
# 1. Run Z3 unsat equivalence proofs + benchmark invariant audit + SHA256 check
uv sync --group dev
uv run python verify_lattice_simd.py --check-sha256

# 2. Run pytest & ruff lint
uv run ruff check verify_lattice_simd.py tests/
uv run pytest tests/ -q

# 3. (Optional, requires Lean 4.36.0 on PATH) Verify all 6 positive + 4 negative Lean proofs
uv run python verify_lattice_simd.py --check-lean
```

## Manuscript (`paper/`)

`paper/main.tex` and `paper/references.bib` provide a self-contained, arXiv-ready LaTeX manuscript uniting Exact-Integer `NV`/`HNV`, Alien Silicon `GFNI`/`lop3`, closed-loop `SphereScan` ANN (`Cone-RaBitQ` v2.0.0), and the Stage 4 `SphereLUT` / Stage 2 PTQ audit.

## Author & AI Disclosure

**Jordan D. Endres** — Independent Researcher ([https://jordanendres.com](https://jordanendres.com), [jdendres93@gmail.com](mailto:jdendres93@gmail.com)).

*AI Assistance Disclosure:* This work made use of **Gemini 4 Neon xHigh** AI assistance for AVX-512/GFNI/CUDA kernel engineering, superoptimizer scripting, Lean 4 and Z3 proof authoring, and manuscript drafting. All mathematical statements, formal Lean 4.36.0 kernel proofs, Z3 `unsat` equivalence checks, bare-metal benchmarks, and honest falsification audits were independently verified by the author.

*Affiliation Disclaimer:* This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.

## Licensing

- **Source Code** (`nested_voronoi/`, `alien_silicon/`, `spherelut/`, `verify_lattice_simd.py`, `tests/`): Dual-licensed under **`MIT OR Apache-2.0`** — see [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE).
- **Formal Proof Witnesses & Benchmark Datasets** (`proofs/lean/`, `benchmarks/`, `SHA256SUMS.txt`): **CC0 1.0 Universal (Public Domain)** — see [LICENSE-DATA-CC0](LICENSE-DATA-CC0).
- **Technical Manuscript & Audit Docs** (`paper/`, `docs/`): **CC-BY-4.0**.
