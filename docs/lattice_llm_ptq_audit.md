# Honest Stage 2 LLM PTQ Falsification Audit (`GO=0, PIVOT=9, KILL=82`) & Stage 4 Bare-Metal `SphereLUT` Kernels

> **Transparency & Negative-Result Disclosure:** In contrast to the strong vector-search (ANN) and Gaussian/MIPS quantization wins documented in `nested_voronoi/`, `alien_silicon/`, and `Cone-RaBitQ`, our rigorous multi-model Post-Training Quantization (PTQ) evaluation of sub-2-bit spherical and lattice codebooks on live 1.5B–3B LLMs yielded **`GO = 0, PIVOT = 9, KILL = 82`** across 91 evaluated runs (excluding FP16/KV-only baselines). We publish both the negative Stage 2 PTQ scorecard (`benchmarks/spherelut/stage2_ptq_scorecard.md`) and the positive Stage 4 bare-metal `SphereLUT` silicon kernels (`spherelut/`) to prevent hype and delineate exact operating boundaries.

## 1. Stage 2 Quantitative Gate Criteria

All 91 PTQ runs across **SmolLM2-1.7B**, **Qwen2.5-1.5B**, and **Qwen2.5-3B** were evaluated under five strict pre-registered gates:
- **G1 (Perplexity):** WikiText-2 (`WT2`) and `C4` perplexity degradation ceilings relative to FP16.
- **G2 (Zero-Shot Accuracy):** Mean accuracy across `LAMBADA`, `PIQA`, `ARC-Easy`, and `HellaSwag`.
- **G3 (32–36L Layer Telemetry):** End-of-network activation SNR `SNR(dx_L)`, norm ratio `||dx_L|| / ref`, and attention distribution KL divergence.
- **G4 (Deploy Parity):** Bit-accurate Signed-7-Bit LUT / KV / `lm_head` parity (`max_abs_err <= 1.53e-5`).
- **G5 (Roofline & Metadata):** Effective metadata overhead `bpd_meta <= 0.16` and total effective rate `bpd_eff <= 2.25`.

## 2. Aggregate Stage 2 Scorecard (`GO = 0`, `PIVOT = 9`, `KILL = 82`)

| Model | FP16 Ref (`WT2` / `C4` / `ZS%`) | `GO` | `PIVOT` | `KILL` | Best `PIVOT` Run (`bpd_eff = 2.062`) | Best `PIVOT` (`WT2` / `C4` / `ZS%`) |
|---|---|---:|---:|---:|---|---|
| **SmolLM2-1.7B** | `8.12 / 11.83 / 68.25%` | `0` | `2` | `13` | `s3_3ab_ms8d_2.0b_ldlq_e2e` | `14.61 / 17.53 / 57.42%` |
| **Qwen2.5-1.5B** | `9.27 / 14.08 / 65.83%` | `0` | `4` | `58` | `s3_3ab_ms8d_2.0b_ldlq_e2e` | `15.62 / 20.43 / 54.75%` |
| **Qwen2.5-3B** | `8.03 / 12.46 / 70.08%` | `0` | `3` | `11` | `s3_3ab_ms8d_2.0b_ldlq_e2e` | `13.47 / 18.47 / 57.50%` |
| **Total** | — | **`0`** | **`9`** | **`82`** | — | — |

### Root-Cause Diagnosis of Stage 2 PTQ Failures
1. **Track A Dual Weight-Activation (`t1_wa_*`, all `KILL`)**: Quantizing *both* weights and activations to `0.5–2.0 bpd` compounds angular noise quadratically across 28–36 transformer layers (`WT2 > 34,000`, `SNR(dx_L) < 0 dB`). Our formal proof (`proofs/lean/RmsRescalingProof.lean`) certifies that RMS-matched rescaling strictly beats unbiased variance blowup and MMSE attenuation locally, yet local single-layer optimality cannot prevent multi-layer compounding below 2 bits without end-to-end QAT.
2. **Track B Naive Strategy-B Weight-Only (`t2_sb_*`, all `KILL`)**: One-shot per-block spherical quantization without Hessian-aware error feedback (`LDLQ`) collapses (`WT2 = 225–54,556`).
3. **Stage 3 Block-LDLQ + E2E Calibration (`s3_3ab_*`, `9 PIVOT`)**: Adding Hessian-weighted Block-LDLQ with `2.0 bpd` MultiShell-8D (`ms8d_2.0b`) or 4-stage Kerdock $K(4)$ (`k4_2.0b`) cuts perplexity by **3–4 orders of magnitude** (e.g., `Qwen2.5-3B` `WT2 = 13.47`, `ZS = 57.50%`, strictly outperforming Hadamard scalar `W2A16-LDLQ` `WT2 = 19.55`, `ZS = 50.08%` at identical `2.062 bpd`!), earning `PIVOT` rather than `GO` because a `-10.8 pp` to `-12.6 pp` zero-shot gap vs. FP16 remains unacceptable for drop-in PTQ without fine-tuning/QAT.
4. **KV-Cache & `lm_head` Bright Spots**: Weight-intact `2.0 bpd` $E_8$ Key quantization (`t3_kv_e8_2.0b_key_fp16w`) holds `Qwen2.5-1.5B` `WT2 = 10.14` vs. `9.27` FP16 (`SNR = 17.65 dB`), and exact-reranked `0.52 bpd` MIPS `lm_head` pruning matches FP16 top-1 argmax identically.

## 3. Stage 4 Bare-Metal `SphereLUT` Silicon Results (Bit-Exact Verified)

Although sub-2-bit PTQ requires QAT/distillation for lossless LLM accuracy, the **bare-metal `SphereLUT` compute-in-compressed-space kernels** (`spherelut/`) are independently verified to `0 ULP` scalar/AVX-512 parity and `1.53e-5` Stage-2 `.npz` parity and demonstrate the silicon ceiling of LUT-based lattice GEMV:

- **AMD Ryzen 7 9800X3D (Zen 5 AVX-512 + VBMI, 96 MiB 3D V-Cache, `benchmarks/spherelut/stage4_cpu_avx512_results.json`)**:
  - Cold-L3 8T GEMV (`28672 × 4096`): `SphereLUT 2.0b` achieves `0.474 ms` (`62.0 GB/s`, `495.8 eq-GFLOPS`) vs. `INT4` `1.053 ms` (`2.22×` speedup); `NR16 1-Stage 0.5b` achieves `0.123 ms` (`1,910 eq-GFLOPS`, `8.57×` vs. `INT4`).
  - L3 3D V-Cache Resident 1B Model (`77.25 MiB` at `0.5 bpd`): `0.145 ms` full-model scan (`557.2 GB/s`, `17.83 eq-TFLOPS`, `3,631 est tok/s`; cold-L3 `1.283 ms` / `707.6 est tok/s`).
  - `Qwen2.5-1.5B` 151,936-vocab MIPS `lm_head` pruner (`14.59 MiB`): **`0.0343 ms`** total (`554.9 GB/s`, exact top-1 match).
- **NVIDIA RTX 4070 Ti SUPER (`sm_89` CUDA, cold-L2 flushed, `benchmarks/spherelut/stage4_cuda_sm89_results.json`)**:
  - `28672 × 4096` batch-1 GEMV: `FP16-Dense = 0.360 ms` (`0.65 TFLOPS`), `INT4 = 0.187 ms` (`1.26 TFLOPS`), `NR16 4-Stage 2.0b = 0.0518 ms` (`4.53 eq-TFLOPS`, **`6.96×` vs. FP16 / `3.61×` vs. INT4**), `DualBent56B K(4) 0.5b = 0.0173 ms` (`13.55 eq-TFLOPS`, **`20.80×` vs. FP16**).
  - `Qwen2.5-1.5B` 151,936-vocab MIPS `lm_head` pruner: **`0.0327 ms`** (`14.26 eq-TFLOPS`, **`21.9×` faster than `FP16_Dense_LMHead`** `0.717 ms`).

## Licensing
This audit documentation is licensed under **CC-BY-4.0**. The raw Stage 2 scorecard and Stage 4 telemetry JSONs in `benchmarks/spherelut/` are dedicated under **CC0-1.0**.
