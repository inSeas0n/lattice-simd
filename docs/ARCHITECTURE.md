# `lattice-simd` (`v1.0.1`) Architecture & Three Systems Pillars

Companion deep-dive reference to [`../README.md`](../README.md). Formal proof inventory: [`PROOFS.md`](PROOFS.md). Honest LLM PTQ falsification audit: [`lattice_llm_ptq_audit.md`](lattice_llm_ptq_audit.md).

## Pillar 1 — Exact-Integer Nested Voronoi (`NV`) & Half-Integer Nested Voronoi (`HNV`) for $E_8, BW_{16}, \Lambda_{24}$ (`nested_voronoi/`)

- **Unified Norm-2 Gaussian Similarity $S_d$:** All three optimal lattices ($`d \in \{8, 16, 24\}`$) close under $`S_d = I_{d/2} \otimes \bigl(\begin{smallmatrix} 1 & 1 \\ -1 & 1 \end{smallmatrix}\bigr)`$ ($S_d^\top S_d = 2 I_d$, index $2^{d/2}$), enabling exact half-integer bitrates $`B \in \{1.5, 2.5, 3.5, 4.5\}`$ alongside integer rates $`B \in \{2.0, 3.0, 4.0\}`$ using pure shift-and-add integer arithmetic and exact Hermite Normal Form (HNF) coset bijections.
- **Saturating Unsigned 16-Bit Tropical Semiring Exact CVP:** Because $\Lambda_{24}$ coordinates share uniform parity (`leech24_pair_sum_diff_even`) and scaled covering radius squared stays $\le 16384$ up to $B = 5.0$, the 4-state MOG Hexacode trellis executes branchlessly in `([0, 65535], min, _mm512_adds_epu16)` inside Zen 5 L1D (`~24 KiB`).
- **Rate-Distortion & Bare-Metal Silicon:**
  - Granular NSM strict hierarchy: $Z = 0.083946 > E_8 = 0.071730 > BW_{16} = 0.068075 > \Lambda_{24} = 0.065728$.
  - Adaptive 4-scale block $\beta$ $\Lambda_{24}$ operates within **`0.84–1.14 dB` of the Shannon bound** (vs. `1.77–2.02 dB` for $E_8$); $D=768$ MIPS `R10@10` at $B=2.5$: `0.469 (Z) -> 0.554 (E8) -> 0.585 (BW16) -> 0.616 (Leech24)`.
  - **Zen 5 AVX-512 (Ryzen 7 9800X3D):** `0` mismatches across 15,360 blocks; `HNV-BW16 D=768 B=3.5 = 526.5 ns` ST (`25.0×` vs. scalar; `116.1 ns` 8T), unrolled `NV-E8 = 255.9 ns` uncontended.
  - **CUDA `sm_89` V3 Archival Baseline (RTX 4070 Ti SUPER):** V3 `HNV-E8` (`3.438 ms` at $D=1536$, `1.97×` faster than V3 `FP16-Dense`); V3 fused-dot `HNV-BW16 B=3.5 = 3.907 ms` (`1.17×` faster than V3 `FP16-Dense`, with a non-monotonic `7.427 ms` warm-L2 artifact); V3 compact bit-packed `HNV-Leech24` (`208.9 ms` / `0.61 GB/s` at $D=768, B=2.5$; `4.73×` over V1). All V3 artifacts (`*_v3.*`, `cuda_sm89_v3_results.json`) are preserved untouched for archival `v1.0.1` reproducibility.
  - **CUDA `sm_89` V4 Zero-Spill Breakthrough (`nested_voronoi/python/generate_cuda_kernels_v4.py` -> `nested_voronoi/cuda/lattice_sm89_kernels_v4.cu`, `benchmarks/nested_voronoi/cuda_sm89_v4_results.json`):**
    - **100% V3 Wire-Format Compatible & Zero-Spill Verified:** All **42** compiled V4 kernels pass PTX + CUBIN inspection with `0` local bytes, `0` PTX `.local` declarations, and `0/0` `ld/st.local`. Exact CPU↔GPU parity passes across **12,288 random + 192 adversarial blocks** per lattice and all **6** Leech24 solvers (`0` bit mismatches on `E8`/`BW16`, `0` suboptimal errors and `100%` HNF roundtrip across all 6 Leech24 solvers, and `max_l1_rel_err <= 1.93e-7` across all 31 fused-dot float parity checks).
    - **Empirical 6-Way Leech24 Architecture Shootout (`D=768, N=524,288`, Cold-L2 ms at `B = 2.5 / 3.0 / 3.5`):**
      - `L24_Thread1_Reg_D6` (**Winner**, 1 thread/vec, `128` regs, `15,360 B` SMEM, `4 CTAs/SM`, `0` shuffles): **`11.23 / 13.36 / 12.21 ms`** (`10.84 / 13.50 / 12.00 ms` in full suite) — **`4.2×–4.5×` faster than the best warp-cooperative solver** via `y & 63` modulo-64 SMEM packing (`s_Y[6][128]`), 16-bit dual-parity `s_col[24][128]` packing, register-cached `ut[24]/pn[24]`, **Bit-31 XOR-in-`IADD3` + Bit-31 wrap-around penalty**, compile-time unrolled GF(4) Hexacode Latin-square + 3-`IMNMX` half-sector `top2`, exact per-sector rescan safety net, and 4-register bit-packed exact 4-state DP.
      - `L24_SubWarp16_P4_Branchless` (`121` regs): `50.24 / 50.40 / 50.77 ms`
      - `L24_Warp32_P4_Branchless` (`95–96` regs): `51.12 / 54.23 / 52.29 ms`
      - `L24_SubWarp8_P4_Branchless` (`165` regs): `54.90 / 48.61 / 54.61 ms`
      - `L24_Warp32_D6Pruned` (`144` regs): `52.78 / 55.06 / 58.02 ms`
      - `L24_UniformWarp_Lop3BDD` (`143–148` regs): `97.99 / 94.78 / 98.56 ms`
    - **Full V4 Fused Dequant-GEMV Suite (`11` interleaved Cold/Warm L2 pairs, `p15` 2nd-fastest):**
      - **`L24_Thread1_Reg_D6`:** `D=768` Cold L2 **`10.84 / 13.50 / 12.00 ms`** (`11.8 / 11.3 / 14.9 GB/s` — **`19.3× / 16.7× / 30.2×` faster than V3** `208.9 / 225.4 / 362.4 ms`); `D=1536` **`11.10 / 13.29 / 11.85 ms`** (`8.7× / 14.4× / 21.8×` vs V3).
      - **`BW16_V4_QStream` (`80` regs, `32` `lop3`, `0` SMEM; beats `BW16_V4_SubWarp4` `1.91×`):** `D=768` Cold L2 **`3.38 / 3.38 / 2.94 ms`** (`37.8 / 45.3 / 60.5 GB/s`, `2.56× / 2.54×` vs V3 at `B=2.5/3.0`, strictly monotonic `warm <= cold` across all 6 `(D, B)` rows, beating V3 `FP16-Dense` `4.555 ms` across ALL `B`); `D=1536` **`3.39 / 3.32 / 3.14 ms`** (`2.78×–3.86×` vs V3).
      - **`E8_V4_SMEM` (`39–40` regs; beats `E8_V4_U4` `3.202` vs `3.217 ms`):** `D=768` Cold L2 **`0.978 / 0.981 / 1.046 ms`** (**`130.8 / 156.1 / 170.5 GB/s`**, `2.31×–2.56×` vs V3, beating V4 vectorized `FP16-Half2-Vec` `1.526 ms` / `529.2 GB/s` by **`1.46×–1.56×`**); `D=1536` **`0.991 / 0.984 / 1.058 ms`** (`128.0–167.5 GB/s`, `3.45×–3.50×` vs V3).
      - **Baselines (`D=768` / `D=1536` Cold L2 under V4 protocol):** `FP16-Dense (V3 scalar)` `1.988 / 2.113 ms` (`406.2 / 381.7 GB/s`), `FP16-Half2-Vec (V4 uint4)` `1.526 / 1.485 ms` (`529.2 / 543.1 GB/s`), `Z^D-3b` `0.854 / 1.105 ms`, `Z^D-4b` `0.922 / 1.022 ms`.
      - **Methodology & Cache-Residency Transparency Notes:**
        - V4's `FP16-Dense (V3 scalar)` baseline (`1.988 ms` at `D=768`) is faster than the archival V3 JSON (`4.555 ms`) because V3 used un-interleaved median sampling under workstation contention (which also caused V3's `BW16 B=3.5` warm>cold inversion), whereas V4 uses 11 interleaved Cold/Warm L2 pairs (`p15` 2nd-fastest) on a quiescent GPU.
        - At `D=1536, B=3.5`, `HNV-Leech24`'s working set (`176 MB`) exceeds the `48 MiB` L2 cache (`> 3.5×`), so the 3.5% warm/cold delta (`12.26 ms` vs `11.85 ms`) reflects DRAM streaming variance rather than cache hit behavior, while all 6 `BW16` rows remain strictly `warm <= cold` monotonic.

## Pillar 2 — Alien Silicon Superoptimization: Evolutionary `lop3`/`vpternlogd`/GFNI + `GFNI-2xGolay 1.00b` (`alien_silicon/`)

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

## Pillar 3 — Stage 4 Bare-Metal `SphereLUT` Kernels & Honest Stage 2 LLM PTQ Audit (`spherelut/`, `docs/lattice_llm_ptq_audit.md`)

- Bare-metal Zen 5 AVX-512 `VPERMI2B`/`VPERMB` and `sm_89` CUDA `SphereLUT` kernels achieve `0 ULP` scalar/AVX-512 parity, `17.83 eq-TFLOPS` on L3-resident 1B 0.5-bit weights (`3,631 est tok/s`), `6.96×` (`2.0b`) to `20.80×` (`0.5b`) speedups over FP16 on `sm_89` GEMV, and `0.0327 ms` (`21.9×` speedup) on 152K-vocab `Qwen2.5-1.5B` MIPS `lm_head` pruning.
- **Honest Stage 2 PTQ Falsification:** Full 91-run multi-model PTQ scorecard (`GO = 0, PIVOT = 9, KILL = 82`) is archived verbatim in [`lattice_llm_ptq_audit.md`](lattice_llm_ptq_audit.md) and [`../benchmarks/spherelut/stage2_ptq_scorecard.md`](../benchmarks/spherelut/stage2_ptq_scorecard.md).
- **Stage 5 QAT & Standalone Runtime Follow-Up:** Guided by our Lean 4 NSR/KKT theorems, the full end-to-end Paley-I/Cayley + Block-LDLQ + Sparse-Logit Group STE QAT breakthrough and standalone zero-Python C++20 `CUDA sm_89` / `AVX-512` runtime ship in **[`inSeas0n/SphereLUT`](https://github.com/inSeas0n/SphereLUT)** (interactive explorer at [jordanendres.com/spherelut](https://jordanendres.com/spherelut)).

## Manuscript (`paper/`)

[`../paper/main.tex`](../paper/main.tex) and [`../paper/references.bib`](../paper/references.bib) provide a self-contained, arXiv-ready LaTeX manuscript uniting Exact-Integer `NV`/`HNV`, Alien Silicon `GFNI`/`lop3`, closed-loop `SphereScan` ANN (`Cone-RaBitQ` v2.0.0), and the Stage 4 `SphereLUT` / Stage 2 PTQ audit (6-page PDF at [jordanendres.com/papers/lattice-simd.pdf](https://jordanendres.com/papers/lattice-simd.pdf)).
