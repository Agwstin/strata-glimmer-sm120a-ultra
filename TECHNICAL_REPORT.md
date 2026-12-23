# Zero-VRAM Speculative Tree Verification and SM120a Micro-Kernel Optimization for 30B Local LLM Inference

**Author:** Agustin (with Strata Glimmer SM120a Ultra v1–v4 engineering & ablation suite)  
**Date:** December 23, 2026  
**Hardware:** Single NVIDIA GeForce RTX 5070 Ti 16 GB (Blackwell `sm_120a`, 70 SMs, 896 GB/s GDDR7), AMD Ryzen 7 9800X3D, 32 GB DDR5, Windows 11, CUDA 13.0.48  
**Base Engine:** [Niko1221/Strata](https://github.com/Niko1221/Strata) (`strata-glimmer`, MIT License)  
**Target Models:** Muse Glimmer 1.5 30B — `ora-q8emb` (3.1 bpw IQ/K-quant, 10.7 GB) and `uncensored-rco-q8emb` (abliterated GSQ-RCO, 10.6 GB) + DFlash-2 5-layer block-diffusion drafter (`dflash.gguf`, Q4_K_M)

---

## Abstract

Running 30B-class language models locally on a single 16 GB consumer GPU is doubly constrained by memory capacity (leaving <4.5 GiB for KV cache, drafter weights, and workspace after loading ~10.7 GB of quantized weights) and low-bit dequantization throughput. Starting from an unmodified `strata-glimmer` (`0.1.91`) baseline that already achieves 161.5–168.9 tok/s using DFlash-2 linear speculative decoding (`2.5–2.65×` over 63.8–65.0 tok/s autoregressive `T=1` decoding), we co-design hardware-level SM120a CUDA micro-kernels and an in-graph predecessor-conditioned speculative tree verifier (**SM120a Ultra v4**) that achieves **244.4–252.6 tok/s** (peaks up to **339 tok/s** on math and **314 tok/s** on code refactoring — **3.76×–3.96×** over `T=1` and **+49.6%–+51.3%** over stock Strata) while **reducing** idle VRAM by **0.86 GiB** (`12.81 → 11.95 GiB`) at **512K max context**.

Our key technical contributions are:
1. **Lazy Best-First 16-Node Speculative Tree Builder (`k_dflash_selector_tree16`):** Extracts a topologically ordered 16-node predecessor-conditioned tree directly from a single DFlash-2 forward pass using only **240 lazy edge evaluations** (~15 µs in one 512-thread CUDA block, **15× fewer** than full 3,600-edge lattice expansion), paired with 16-bit ancestor tree attention masks, depth-aware RoPE, and in-place mixed-precision KV (`NVFP4` global + `Q8_0` SWA) and tap compaction running **100% inside a CUDA 13 conditional `While` graph (`cond_loop`)** with zero host synchronization and zero extra VRAM.
2. **Bit-Exact Lossless Verification Parity:** We isolate and eliminate a subtle 1-ULP FP32 softmax reduction-order mismatch (`(suA + pa0) + pa1` vs `suA + (pa0 + pa1)`) in the masked branch of `k_gqa16_splitk_tc`, achieving **6/6 (1,536/1,536 tokens) bit-exact forced-chain parity** against linear causal verification at only `+0.08 ms/round` tree overhead.
3. **Zero-Persistent-Register `Raw-592 cp.async.ca` Staging & SM120a Kernel Co-Design:** By fixing a 4-way shared-memory bank conflict (`576 → 592` B stride) and replacing hoisted 64-bit address arrays (95 regs, 2 CTAs/SM) with magic-constant index arithmetic `(idx * 1821) >> 16` (80 regs, 3 CTAs/SM, `err=0.0e+00`), selectively applied via `GLIMMER_RAW592_MASK=27` (`IQ3_S | IQ3_XXS | IQ2_XS | IQ2_S`), combined with PDL sibling projection overlap, codeword-ownership IQ decoding, `<2,4>` BM=32 wide `T=17..32` kernels, and draft glue cleanup, we cut target+draft round latency from **30.65–31.09 ms/r** down to **23.62–24.52 ms/r** (`-21% to -23%`).
4. **Statistical Validation & Honest Overfitting Audit:** On a **60-prompt held-out multi-domain benchmark** (Code, Math, Prose, Refactoring; 480 full runs), Ultra v4 beats linear DFlash-2 by **+26.19%** (`95% CI: [+21.64%, +30.71%]`, 57/60 wins, Wilcoxon $p = 2.32 \times 10^{-10}$) on `uncensored-rco` and **+25.58%** (`95% CI: [+22.02%, +29.45%]`, **60/60 wins**, $p = 1.63 \times 10^{-11}$) on `ora`. Crucially, this held-out test caught that heuristic missing-mass discounts ($\gamma=0.92, \rho=0.80$) and an experimental zero-VRAM device suffix index that gained `+3.5%` on our 16-prompt dev set **regressed `-4.3%` ($p = 0.003$)** on held-out prompts; we demote both to opt-in flags and report all negative kernel/algorithmic experiments transparently.

---

## 1. End-to-End 5-Stage Progression Ladder

All stages were measured sequentially on the same RTX 5070 Ti (3 repetitions per prompt, median reported, greedy `T=0`, 512 tokens, `low` effort, `ok=True`, `rep_same=True` on every stage; data in [pub_ladder.json](results/pub_ladder.json)).

![Figure 1: 5-Stage System Progression Ladder](figures/fig1_progression_ladder.svg)

### Model A: `ora-q8emb` (Muse Glimmer 1.5 30B, 3.1 bpw)
| Stage | Engine Configuration | Avg tok/s | vs `T=1` | vs Stock Strata | `[math / py / explain / ref]` | `ms/r` | `emit` | VRAM |
|---|---|---:|---:|---:|---|---:|---:|---:|
| **0** | Autoregressive `T=1` (no draft, no suffix) | **63.8** | 1.00× | — | `64 / 64 / 64 / 64` | 15.58 | 1.00 | 10.12 GiB |
| **1** | Stock Strata `0.1.91` + DFlash-2 + Suffix | **168.9** | 2.65× | baseline | `203 / 210 / 74 / 188` | 31.09 | 5.25 | 12.81 GiB |
| **2** | **Ultra v1** (SM120a IQ kernels + PDL overlap + elastic) | **216.5** | 3.39× | +28.2% | `262 / 273 / 94 / 237` | 24.33 | 5.27 | 11.95 GiB |
| **3** | **Ultra v3** (+ Tree-16 v1 + `<2,4>` T=32 BM=32) | **253.9** | 3.98× | +50.3% | `319 / 291 / 131 / 275` | 24.85 | 6.30 | 11.95 GiB |
| **4** | **Ultra v4** (+ Raw-592 `mask=27` + Draft Glue + Bit-Exact Parity) | **252.6** | **3.96×** | **+49.6%** | **`339 / 267 / 122 / 281`** | **24.52** | **6.18** | **11.95 GiB** |

### Model B: `uncensored-rco-q8emb` (Abliterated Muse Glimmer 1.5 30B, GSQ-RCO)
| Stage | Engine Configuration | Avg tok/s | vs `T=1` | vs Stock Strata | `[math / py / explain / ref]` | `ms/r` | `emit` | VRAM |
|---|---|---:|---:|---:|---|---:|---:|---:|
| **0** | Autoregressive `T=1` (no draft, no suffix) | **65.0** | 1.00× | — | `65 / 65 / 65 / 65` | 15.27 | 1.00 | 10.10 GiB |
| **1** | Stock Strata `0.1.91` + DFlash-2 + Suffix | **161.5** | 2.48× | baseline | `198 / 198 / 76 / 173` | 30.65 | 4.95 | 12.79 GiB |
| **2** | **Ultra v1** (SM120a IQ kernels + PDL overlap + elastic) | **206.2** | 3.17× | +27.7% | `255 / 252 / 97 / 221` | 24.02 | 4.95 | 11.93 GiB |
| **3** | **Ultra v3** (+ Tree-16 v1 + `<2,4>` T=32 BM=32) | **235.9** | 3.63× | +46.1% | `255 / 285 / 114 / 289` | 23.91 | 5.66 | 11.93 GiB |
| **4** | **Ultra v4** (+ Raw-592 `mask=27` + Draft Glue + Bit-Exact Parity) | **244.4** | **3.76×** | **+51.3%** | **`259 / 279 / 126 / 314`** | **23.62** | **5.79** | **11.93 GiB** |

---

## 2. 60-Prompt Held-Out Multi-Domain Ablation & Statistical Significance

To eliminate small-sample bias, we constructed a balanced **60-prompt held-out suite** ([bench_pub_standard60.py](bench_pub_standard60.py)): 15 Code Generation (Python/C++/Rust/TS/Go/SQL), 15 Math & Formal Proofs, 15 Open-Ended Systems Prose, and 15 Real-World Refactoring/Schema Edits (`medium` reasoning effort, 384 tokens, `temperature=0`, `reuse=False`, 480 total runs; raw data in [pub_std60_summary.json](results/pub_std60_summary.json)).

![Figure 2: 60-Prompt Held-Out Multi-Domain Ablation](figures/fig2_std60_ablation.svg)

| Model & Configuration | Mean tok/s | Median | `ms/r` | `emit` | Code (15) | Math (15) | Prose (15) | Refactor (15) | Delta vs Linear (95% Boot CI) | Wins | Wilcoxon $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **`unc` Linear (no Raw-592)** | 150.08 | 119.90 | 25.30 | 3.84 | 105.1 | 196.5 | 101.2 | 197.5 | baseline | — | — |
| **`unc` + Raw-592 (`mask=27`)** | 152.21 | 121.72 | 24.95 | 3.84 | 106.5 | 199.6 | 102.8 | 200.0 | `+1.41% [+1.34%, +1.49%]` | **60/60** | `1.63e-11` |
| **`unc` + Tree-16 (Ultra v4 Champion)** | **189.40** | **159.86** | **24.93** | **4.77** | **143.4** | **244.1** | **124.6** | **245.4** | **`+26.19% [+21.64%, +30.71%]`** | **57/60** | **`2.32e-10`** |
| `unc` + Tree-16 v2 ($\gamma=0.92, \rho=0.80$) *(demoted)* | 181.55 | 155.89 | 24.93 | 4.57 | 139.1 | 235.3 | 121.4 | 230.4 | `+20.97% [+16.49%, +25.48%]` | 55/60 | `6.87e-10` |
| `unc` + Tree-16 v2 + DevSuffix *(demoted)* | 181.19 | 158.31 | 24.91 | 4.56 | 140.2 | 229.9 | 121.0 | 233.7 | `+20.72% [+16.60%, +24.99%]` | 57/60 | `3.40e-10` |
| **`ora` Linear (no Raw-592)** | 140.68 | 114.43 | 24.97 | 3.52 | 104.5 | 216.2 | 95.7 | 146.4 | baseline | — | — |
| **`ora` + Tree-16 (Ultra v4 Champion)** | **176.66** | **151.13** | **24.21** | **4.29** | **143.5** | **251.8** | **125.0** | **186.2** | **`+25.58% [+22.02%, +29.45%]`** | **60/60** | **`1.63e-11`** |
| `ora` + Tree-16 v2 + DevSuffix *(demoted)* | 176.53 | 154.63 | 24.22 | 4.29 | 140.8 | 251.0 | 125.4 | 189.0 | `+25.49% [+22.03%, +29.17%]` | 59/60 | `1.71e-11` |

![Figure 3: 60-Prompt Cumulative Ablation & Overfitting Audit](figures/fig3_ablation_overfit_audit.svg)

---

## 3. Technical Design & Prior Art Positioning

### 3.1 Relationship to Prior Work
Block-diffusion speculative decoding was introduced by **DFlash** (2026); tree verification originates with **SpecInfer** (Miao et al., 2023) and has recently been adapted to diffusion drafters in **DDTree**, **GRAFT**, **TreeSpark**, **DForkTree**, **DraftBridge**, and **NVIDIA TensorRT Edge-LLM**. Our system differs along four concrete systems axes:
1. **15× Fewer Selector Edge Evaluations:** Instead of scoring all $15 \times 16^2 = 3,840$ (or $3,600$) parent-child pairs in the full Top-16 lattice, `k_dflash_selector_tree16` performs best-first lazy expansion from node 0 (anchor), computing predecessor-conditioned bilinear selector scores **only for the 15 popped nodes** (`240` frontier edges total, ~15 µs in a single 512-thread CUDA block, zero extra memory).
2. **In-Place Mixed-Precision KV & Tap Compaction Inside CUDA 13 `cond_loop`:** Target verification runs fixed-width $T=16$ inside a single `cudaGraphCondTypeWhile` loop. `k_cond_verify_and_publish_tree16` walks `tree_parent[0..15]`, emits verified tokens directly to mapped pinned host memory, and launches `k_compact_tree_kv` (across mixed `NVFP4` global + `Q8_0` SWA ring buffers) and `k_compact_tree_taps` in-place (exiting in `<1 µs` when the winning path is already contiguous).
3. **Bit-Exact Lossless Greedy Verification:** Initial forced-chain testing (`parent[i]=i-1, depth[i]=i`) matched linear verification on only `4/6` prompts. Root-cause analysis isolated `glimmer_flash_attn_tc.cuh`: the fast unmasked path accumulated `suA += pa0 + pa1`, whereas the masked tree path accumulated sequentially `for (e=0..1) suA += pa`. Aligning the FP32 reduction tree yielded **6/6 (1,536/1,536 tokens) bit-exact parity** with linear causal verification.
4. **SM120a Zero-Persistent-Register `Raw-592 cp.async.ca` Staging:** `Q81Block` (36 B) has 4-byte alignment; staging `16 × 576 B` directly with 16-byte `cp.async.ca` caused a 4-way SMEM bank conflict (`576 / 4 = 144 ≡ 16 mod 32`), and hoisting 64-bit source pointers pushed registers `80 → 95` (dropping occupancy 3→2 CTAs/SM, losing `-1.8% to -4.3%`). Padding row stride to **`592 B`** (`148 ≡ 20 mod 32`, zero bank conflicts) and computing `tk = (idx * 1821) >> 16` in-place with zero persistent loop registers restored **80 regs (3 CTAs/SM)** and `err=0.0e+00`, winning **60/60 held-out prompts** (`p = 1.63e-11`, `-0.35 ms/r` on `unc`, `-0.50 ms/r` on `ora`).

---

## 4. Long-Context Scaling & Needle-in-a-Haystack Retrieval (32K – 200K)

Measured with `--ctx 524288 --kv nvfp4 --kv-swa q8_0 --elastic 1 --prefill-chunk 1024` (segmented FP16 KV staging beyond the 160 MiB pool; [pub_longctx.json](results/pub_longctx.json)).

![Figure 4: Long-Context Scaling on Single RTX 5070 Ti 16 GB](figures/fig4_longctx_scaling.svg)

| Context | Exact Prompt Tokens | Prefill Time | Prefill Speed | Decode Speed | Needles Found | Init VRAM |
|---|---:|---:|---:|---:|---:|---:|
| **32K** | 36,083 | 7.97 s | **4,528 tok/s** | **262.2 tok/s** | **3 / 3** | 11.93 GiB |
| **128K** | 130,560 | 41.21 s | **3,168 tok/s** | **148.2 tok/s** | **3 / 3** | 11.93 GiB |
| **200K** | 199,986 | 75.30 s | **2,656 tok/s** | **136.6 tok/s** | **3 / 3** | 11.93 GiB |

---

## 5. Negative Results & Killed Hypotheses (Zero-BS Audit)

Documenting what failed on real SM120a silicon is as valuable as what succeeded:
1. **Dev-Set Overfitting of Tree-16 v2 ($\gamma=0.92, \rho=0.80$) & Device Suffix-in-Tree:** Improved our 16-prompt dev set (`194.3 → 201.1 tok/s`), but lost **`-4.34%`** (`p = 0.003`) on `unc` across the 60 held-out prompts and tied (`-0.07%`, `p = 0.63`) on `ora`. Both are kept strictly **opt-in** (`GLIMMER_TREE_GAMMA`, `GLIMMER_TREE_RHO`, `GLIMMER_DEV_SUFFIX=1`).
2. **IQ2_S / IQ2_XS Integer Scale Fold:** Folding two 4-bit half-scales into INT32 `IMAD` before float conversion stayed at 79 regs (same 3 CTAs/SM) yet lost **`-10.6% to -15.6%`** on RTX 5070 Ti because Blackwell FP32 `fmaf` has 2× the throughput of INT32 `IMAD`. Killed.
3. **Runtime SwiGLU Block Sparsity (TEAL / CATS):** A live 52-layer GPU probe at `T=16` measured **`0.0%`** 32-column and 256-column union sparsity (only 0.7–5.7% single-channel sparsity). Killed.
4. **R4 Offline/In-Place Weight Repacking:** Expands tensors to 4.5 bpw (+2.6–4.5 GiB VRAM) and slows down `IQ2_XXS` / `IQ3_XXS`. Killed.
5. **Linear Selector $\alpha < 1.0$ Scaling & Uncalibrated Stochastic Draft Sampling (`temp=0.7`):** Both failed live multi-rep A/B tests against stock $\alpha=1.0$ and greedy drafting. Killed / kept opt-in.

---

## 6. Limitations & Reproducibility

- **Single-GPU Scope:** All numbers were collected on a single RTX 5070 Ti (SM120a, 70 SMs, Windows WDDM). Larger SM counts (RTX 5090, 170 SMs) and Linux TCC/native drivers may shift optimal block sizes and split-K thresholds.
- **Drafter Alignment:** `ora-q8emb` achieves higher acceptance (`emit=6.18` vs `5.79` on `bench.py`) because `dflash.gguf` was trained on the unmodified base model rather than the abliterated `uncensored-rco` weights.
- **Reproducibility Artifacts:** All scripts, raw per-prompt JSON logs, diffs (`patch_v4_over_v3.diff`), and SVG figure generators reside under `D:\LLM\Muse5070\paper\`.
