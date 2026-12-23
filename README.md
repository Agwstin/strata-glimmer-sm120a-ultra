# Strata Glimmer SM120a Ultra v4 — 250+ tok/s Local 30B Inference on RTX 5070 Ti 16 GB (0 Extra VRAM)

> **Built on top of [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT License).** Engine fork branch: **[Agwstin/Strata @ feat/glimmer-sm120a-ultra-v4](https://github.com/Agwstin/Strata/tree/feat/glimmer-sm120a-ultra-v4)** | Compiled 5-page paper: **[paper.pdf](paper.pdf)**. All patches, benchmarks, raw JSON logs, and negative results are open and reproducible.

![5-Stage Progression Ladder](figures/fig1_progression_ladder.svg)

## Headline Results (Single RTX 5070 Ti 16 GB, Muse Glimmer 1.5 30B, 512K Max Context)

| Stage | `ora-q8emb` (3.1 bpw) | `uncensored-rco-q8emb` | Speedup vs `T=1` | vs Stock Strata | Idle VRAM |
|---|---:|---:|---:|---:|---:|
| Autoregressive `T=1` (no draft) | 63.8 tok/s | 65.0 tok/s | 1.00× | — | 10.12 GiB |
| Stock Strata `0.1.91` + DFlash-2 + Suffix | 168.9 tok/s | 161.5 tok/s | 2.48× – 2.65× | baseline | 12.81 GiB |
| **SM120a Ultra v4 (Live)** | **252.6 tok/s** *(339 math)* | **244.4 tok/s** *(314 refactor)* | **3.76× – 3.96×** | **+49.6% – +51.3%** | **11.95 GiB (-0.86 GiB)** |

### 60-Prompt Held-Out Multi-Domain Suite (`medium` effort, 384 tok, 480 runs)
![60-Prompt Ablation](figures/fig2_std60_ablation.svg)

- **`ora-q8emb`:** `140.7 → 176.7 tok/s` (**+25.58%**, 95% CI `[+22.0%, +29.5%]`, **60/60 wins**, Wilcoxon $p = 1.63 \times 10^{-11}$)
- **`uncensored-rco-q8emb`:** `150.1 → 189.4 tok/s` (**+26.19%**, 95% CI `[+21.6%, +30.7%]`, **57/60 wins**, Wilcoxon $p = 2.32 \times 10^{-10}$)
- **32K / 128K / 200K Needles:** **3/3 exact retrieval** at every length (`4,528 / 3,168 / 2,656 tok/s` prefill; `262 / 148 / 137 tok/s` decode; `11.93 GiB` init VRAM).

## What's Inside Ultra v4
1. **Lazy Best-First 16-Node Tree-16 (`GLIMMER_TREE16=1`, `tau=1.75`):** Only 240 predecessor-conditioned selector evaluations (~15 µs), 16-bit ancestor tree masks, depth-aware RoPE, and in-place mixed-precision KV/tap compaction **100% inside CUDA 13 `cond_loop`** (0 extra VRAM).
2. **Bit-Exact Lossless Greedy Verification:** Fixed the masked softmax FP32 reduction order (`suA += pa0 + pa1`) in `k_gqa16_splitk_tc` → **6/6 (1,536/1,536 tokens) bit-exact** forced-chain parity (`+0.08 ms/r` overhead).
3. **Zero-Persistent-Register `Raw-592 cp.async.ca` (`GLIMMER_RAW592_MASK=27`):** Bank-conflict-free 592 B stride + magic-mul `(idx * 1821) >> 16` stays at 80 regs (3 CTAs/SM), `err=0.0e+00`, **60/60 wins** ($p = 1.63 \times 10^{-11}$).
4. **SM120a Kernel & Draft Cleanup:** PDL sibling projection overlap, codeword-ownership IQ decoding, `<2,4>` BM=32 `T=17..32` kernels (`-16.6%` T=32 latency), zero-copy draft FFN (`-5 × 359 KB` memcpy/round), native `IQ3_XXS`/`Q2_K` GPU embeddings.
5. **Opt-In Experimental Flags (Demoted After 60-Prompt Held-Out Audit):** `GLIMMER_TREE_GAMMA`, `GLIMMER_TREE_RHO`, `GLIMMER_DEV_SUFFIX=1` (zero-VRAM 6-gram hash index aliased into unused `w.taps` tail).

## Live Upstream PR Series on `Niko1221/Strata`
All standalone optimizations (`<= 600` lines each, zero env vars, cleanroom-verified, ABBA-benchmarked on RTX 5070 Ti):
1. **[#11241](https://github.com/Niko1221/Strata/pull/11241)** (`126 lines`, 2 files) — Zero-copy GPU embedding gather for `IQ3_XXS` and `Q2_K` (`+5.79%` decode, `+1.36%` prefill, unlocks `cond_loop` on raw `ora.gguf`, 4/4 bit-exact).
2. **[#11258](https://github.com/Niko1221/Strata/pull/11258)** (`224 lines`, 3 files) — Segmented FP16 KV prefill staging beyond the 160 MiB tile pool (`+8.64%` 190K prefill, `-7.69 s`, `memcmp == 0` bit-exact).
3. **[#11262](https://github.com/Niko1221/Strata/pull/11262)** (`16 lines`, 1 file) — Raise `SuffixDrafter` `can_wide32/64` minimum thresholds above `T=16`/`T=32` (`+1.53%` host-selector decode, 4/4 bit-exact).
4. **[#11264](https://github.com/Niko1221/Strata/pull/11264)** (`192 lines`, 1 file) — Zero-persistent-register `Raw-592 cp.async.ca` IQ activation staging (`+2.60%` / `-0.76 ms/r` on `unc`, `+4.53%` / `-1.24 ms/r` on `ora`, 4/4 bit-exact).
5. **[Issue #11265](https://github.com/Niko1221/Strata/issues/11265)** — Scope proposal for **Tree-16 in `cond_loop`** (`+25–26%` held-out 60-prompt decode) and **SM120a PDL `SiblingScope` + IQ codeword-ownership kernels**.

## Technical Report & Reproduction
- Compiled 5-page paper (PDF): [paper.pdf](paper.pdf)
- Full Technical Report: [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md)
- arXiv-ready LaTeX: [paper.tex](paper.tex)
- Benchmark scripts: [bench_pub_ladder.py](benchmarks/bench_pub_ladder.py), [bench_pub_standard60.py](benchmarks/bench_pub_standard60.py), [bench_pub_longctx.py](benchmarks/bench_pub_longctx.py)
- Raw JSON results: `results/pub_ladder.json`, `results/pub_std60_summary.json`, `results/pub_longctx.json`
- Clean patch diff (v3→v4): `patches/patch_ultra_v4_over_v0239.diff`


