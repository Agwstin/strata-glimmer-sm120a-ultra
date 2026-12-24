# Strata Glimmer SM120a Ultra v5 — 250–263 tok/s Local 30B Inference (Greedy & Lossless Stochastic `T > 0`) on RTX 5070 Ti 16 GB

> **Built on top of [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT License).** Engine fork branches: **[feat/glimmer-sm120a-ultra-v5](https://github.com/Agwstin/Strata/tree/feat/glimmer-sm120a-ultra-v5)** (live Ultra v5) & **[feat/glimmer-sm120a-ultra-v4](https://github.com/Agwstin/Strata/tree/feat/glimmer-sm120a-ultra-v4)** | Compiled 6-page paper: **[paper.pdf](paper.pdf)**. All patches, benchmarks, raw JSON logs, and negative results are open and reproducible.

![5-Stage Progression Ladder](figures/fig1_progression_ladder.svg)

## Headline Results (Single RTX 5070 Ti 16 GB, Muse Glimmer 1.5 30B, 512K Max Context)

| Stage | `ora-q8emb` (3.1 bpw) | `uncensored-rco-q8emb` | Speedup vs `T=1` | vs Stock Strata | Idle VRAM |
|---|---:|---:|---:|---:|---:|
| Autoregressive `T=1` (no draft) | 63.8 tok/s | 65.0 tok/s | 1.00× | — | 10.12 GiB |
| Stock Strata `0.1.91` + DFlash-2 + Suffix | 168.9 tok/s | 161.5 tok/s | 2.48× – 2.65× | baseline | 12.81 GiB |
| **SM120a Ultra v4/v5 (Greedy `T=0`)** | **252.6 tok/s** *(339 math)* | **244.4 tok/s** *(314 refactor)* | **3.76× – 3.96×** | **+49.6% – +51.3%** | **11.95 GiB (-0.86 GiB)** |
| **SM120a Ultra v5 (Stochastic `T=0.6–0.8`)** | **250.1 – 262.6 tok/s** | **242.2 – 247.5 tok/s** | **3.81×** *(unbounded)* | **+10.6% – +23.3%** *(vs Eager ZE)* | **11.93 – 11.95 GiB (0 extra)** |

### Lossless Stochastic `T > 0` Tree-16 Inside CUDA 13 `cond_loop` (New in Ultra v5)
Target Direct Sampling (`k_verify_exp_race_tree16`) draws exact filtered SplitMix64 exponential-race samples keyed by logical depth `abs_pos = pos + tree_depth[row]` with zero residual distributions and zero extra VRAM:

| Model / Temp (`top_k=40, top_p=0.95`) | Leviathan | Eager Linear ZE | **Tree-16 ZE (`cond_loop`)** | vs Leviathan | vs Eager ZE | ms/r (tok/r) |
|---|---:|---:|---:|---:|---:|---:|
| `uncensored-rco` (`T=0.6`) | 224.63 | 204.63 | **247.52 tok/s** | +10.19% | +20.96% | 24.36 (6.04) |
| `uncensored-rco` (`T=0.7`) | 203.50 | 204.44 | **242.19 tok/s** | +19.01% | +18.47% | 23.66 (5.72) |
| `uncensored-rco` (`T=0.8`) | 232.44 | 210.84 | **245.77 tok/s** | +5.73% | +16.57% | 23.64 (5.79) |
| `ora-q8emb` (`T=0.6`) | 209.77 | 226.23 | **250.13 tok/s** | +19.24% | +10.56% | 23.65 (5.92) |
| `ora-q8emb` (`T=0.7`) | 218.42 | 213.38 | **250.27 tok/s** | +14.58% | +17.29% | 23.66 (5.92) |
| `ora-q8emb` (`T=0.8`) | 229.48 | 212.94 | **262.64 tok/s** | +14.45% | +23.34% | 23.25 (6.10) |

- **Unbounded full-vocab nucleus (`T=0.8, top_k=0, top_p=0.90`):** `48.27` (AR `T=1`) → `130.81` (Eager ZE) → **`183.95 tok/s`** (**+40.6% vs Eager ZE**, **3.81× over AR**, 256/256 math tokens bit-exact vs AR `T=1`).
- **Verification:** `test_tree16_exp_race_parity` passes 5 filter configs bit-exact vs AR + 8,192-draw empirical `TVD=0.0062` (zero out-of-support hits); greedy `T=0` remains 4/4 bit-exact with zero regression.

### 60-Prompt Held-Out Multi-Domain Suite (`medium` effort, 384 tok, 480 runs)
![60-Prompt Ablation](figures/fig2_std60_ablation.svg)

- **`ora-q8emb`:** `140.7 → 176.7 tok/s` (**+25.58%**, 95% CI `[+22.0%, +29.5%]`, **60/60 wins**, Wilcoxon $p = 1.63 \times 10^{-11}$)
- **`uncensored-rco-q8emb`:** `150.1 → 189.4 tok/s` (**+26.19%**, 95% CI `[+21.6%, +30.7%]`, **57/60 wins**, Wilcoxon $p = 2.32 \times 10^{-10}$)
- **32K / 128K / 200K Needles:** **3/3 exact retrieval** at every length (`4,528 / 3,168 / 2,656 tok/s` prefill; `262 / 148 / 137 tok/s` decode; `11.93 GiB` init VRAM).

## What's Inside Ultra v5
1. **Lossless Stochastic `T > 0` Tree-16 Inside CUDA 13 `cond_loop`:** `k_verify_exp_race_tree16` performs Target Direct Sampling keyed by `abs_pos = pos + tree_depth[row]` (256-bit exact FP32 filter support), reusing a single conditional graph across greedy and stochastic modes with **0 extra VRAM** and zero round-latency penalty.
2. **Lazy Best-First 16-Node Tree-16 (`GLIMMER_TREE16=1`, `tau=1.75`):** Only 240 predecessor-conditioned selector evaluations (~15 µs), 16-bit ancestor tree masks, depth-aware RoPE, and in-place mixed-precision KV/tap compaction **100% inside CUDA 13 `cond_loop`** (0 extra VRAM).
3. **Bit-Exact Lossless Greedy Verification:** Fixed the masked softmax FP32 reduction order (`suA += pa0 + pa1`) in `k_gqa16_splitk_tc` → **6/6 (1,536/1,536 tokens) bit-exact** forced-chain parity (`+0.08 ms/r` overhead).
4. **Zero-Persistent-Register `Raw-592 cp.async.ca` (`GLIMMER_RAW592_MASK=27`):** Bank-conflict-free 592 B stride + magic-mul `(idx * 1821) >> 16` stays at 80 regs (3 CTAs/SM), `err=0.0e+00`, **60/60 wins** ($p = 1.63 \times 10^{-11}$).
5. **SM120a Kernel & Draft Cleanup:** PDL sibling projection overlap, codeword-ownership IQ decoding, `<2,4>` BM=32 `T=17..32` kernels (`-16.6%` T=32 latency), zero-copy draft FFN (`-5 × 359 KB` memcpy/round), native `IQ3_XXS`/`Q2_K` GPU embeddings.
6. **Opt-In Experimental Flags (Demoted After 60-Prompt Held-Out Audit):** `GLIMMER_TREE_GAMMA`, `GLIMMER_TREE_RHO`, `GLIMMER_DEV_SUFFIX=1` (zero-VRAM 6-gram hash index aliased into unused `w.taps` tail).

## Live Upstream PR Series on `Niko1221/Strata`
All standalone optimizations (`<= 600` lines each, zero env vars, cleanroom-verified, ABBA-benchmarked on RTX 5070 Ti):
1. **[#11241](https://github.com/Niko1221/Strata/pull/11241)** (`126 lines`, 2 files) — Zero-copy GPU embedding gather for `IQ3_XXS` and `Q2_K` (`+5.79%` decode, `+1.36%` prefill, unlocks `cond_loop` on raw `ora.gguf`, 4/4 bit-exact).
2. **[#11258](https://github.com/Niko1221/Strata/pull/11258)** (`224 lines`, 3 files) — Segmented FP16 KV prefill staging beyond the 160 MiB tile pool (`+8.64%` 190K prefill, `-7.69 s`, `memcmp == 0` bit-exact).
3. **[#11262](https://github.com/Niko1221/Strata/pull/11262)** (`16 lines`, 1 file) — Raise `SuffixDrafter` `can_wide32/64` minimum thresholds above `T=16`/`T=32` (`+1.53%` host-selector decode, 4/4 bit-exact).
4. **[#11264](https://github.com/Niko1221/Strata/pull/11264)** (`192 lines`, 1 file) — Zero-persistent-register `Raw-592 cp.async.ca` IQ activation staging (`+2.60%` / `-0.76 ms/r` on `unc`, `+4.53%` / `-1.24 ms/r` on `ora`, 4/4 bit-exact).
5. **[Issue #11265](https://github.com/Niko1221/Strata/issues/11265)** — Scope proposal for **Tree-16 in `cond_loop`** (`+25–26%` held-out 60-prompt decode) and **SM120a PDL `SiblingScope` + IQ codeword-ownership kernels**.

## Technical Report & Reproduction
- Compiled 6-page paper (PDF): [paper.pdf](paper.pdf)
- Full Technical Report: [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md)
- arXiv-ready LaTeX: [paper.tex](paper.tex)
- Benchmark scripts: [bench_pub_ladder.py](benchmarks/bench_pub_ladder.py), [bench_pub_standard60.py](benchmarks/bench_pub_standard60.py), [bench_pub_longctx.py](benchmarks/bench_pub_longctx.py), [bench_v5_stoch_tree16.py](benchmarks/bench_v5_stoch_tree16.py)
- Raw JSON results: `results/pub_ladder.json`, `results/pub_std60_summary.json`, `results/pub_longctx.json`, `results/v5_stoch_tree16_results.json`
- Clean patch diffs: `patches/patch_ultra_v4_over_v0239.diff`, `patches/patch_v5_over_v4.diff`


