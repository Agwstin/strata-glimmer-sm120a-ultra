"""Ultra v5 Benchmark & Parity Proof: Lossless Stochastic (T > 0) Tree-16 inside CUDA 13 cond_loop.
Tests on RTX 5070 Ti 16 GB:
  1. Same-seed pathwise parity: AR T=1 ZE vs Eager Linear ZE vs Tree-16 cond_loop ZE (temp=0.7/0.8, top_k=40/0).
  2. Real-world T > 0 throughput showdown across temp={0.6, 0.7, 0.8} (4 prompts x 512 tok):
     - AR T=1 ZE
     - Legacy Ultra v4 Leviathan (no cond_loop)
     - Eager Linear ZE (no cond_loop)
     - Ultra v5 Stochastic Tree-16 cond_loop (0 extra VRAM)
  3. Greedy T=0 zero-regression check vs deployed Ultra v4.
"""
import hashlib, json, os, re, statistics as st, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(r"D:\LLM\Muse5070")
sys.path.insert(0, str(ROOT / "lanzadores"))
os.environ.update(
    TEMP=str(ROOT / "cache/tmp"),
    TMP=str(ROOT / "cache/tmp"),
    CUDA_CACHE_PATH=str(ROOT / "cache/cuda"),
    HF_HOME=str(ROOT / "cache/hf"),
    HF_HUB_OFFLINE="1",
    PYTHONDONTWRITEBYTECODE="1",
    PATH=f"{ROOT / 'Strata'};{ROOT / 'cuda-sdk/bin'};{os.environ.get('PATH', '')}",
)
from muse import prompt_ids  # noqa: E402

src = (ROOT / "tune/opt/bench_condloop.py").read_text(encoding="utf-8")
ns = {}
exec(src[src.index("PROMPTS = ["):src.index("PROMPT_IDS =")], ns)
PROMPTS = [(n, prompt_ids(x, "low")) for n, x in ns["PROMPTS"]]

ENV_BASE = {
    **os.environ,
    "GLIMMER_DISABLE_IQ_REPACK": "1",
    "GLIMMER_KV_RESIDENT": "13",
    "GLIMMER_KV_SPLITS_T1": "32",
}


def run_arm(tag: str, exe: Path, model: str, use_draft: bool, suffix: int,
            temp: float, top_k: int, top_p: float, seed: int, max_toks: int,
            reps: int = 1, extra_env=None):
    args = [
        str(exe), "--model", str(ROOT / model),
        "--ctx", "262144", "--parallel", "1",
        "--kv", "nvfp4", "--kv-swa", "q8_0", "--cpu-ffn", "0",
        "--prefill-chunk", "1024", "--elastic", "1", "--serve-stdio",
    ]
    if use_draft:
        args += ["--draft", str(ROOT / "dflash.gguf"), "--draft-k", "15", "--host-selector", "0", "--suffix", str(suffix)]
    else:
        args += ["--suffix", "0"]

    lp = ROOT / "tune" / f"v5_{tag}.stderr.log"
    with lp.open("w", encoding="utf-8") as lf:
        p = subprocess.Popen(
            args, cwd=ROOT, env={**ENV_BASE, **(extra_env or {})},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lf,
            text=True, encoding="utf-8", bufsize=1,
        )
        hello = json.loads(p.stdout.readline())
        assert hello.get("ready"), hello

        def call(ids, mt):
            tm = threading.Timer(180, p.kill)
            tm.start()
            try:
                req = dict(
                    ids=ids, max_tokens=mt, temperature=temp,
                    top_k=top_k, top_p=top_p, min_p=0.0, seed=seed,
                    reuse=False, stream=False, feedback=False,
                )
                p.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
                p.stdin.flush()
                line = p.stdout.readline()
            finally:
                tm.cancel()
            if not line:
                raise RuntimeError(f"Engine died exit={p.poll()}")
            r = json.loads(line)
            if "error" in r:
                raise RuntimeError(r["error"])
            return r

        try:
            call(PROMPTS[0][1], 32)  # warmup + lazy mode=2 graph capture
            out = {}
            for name, ids in PROMPTS:
                rs = [call(ids, max_toks) for _ in range(reps)]
                out[name] = {
                    "tok_s": round(st.median(float(r["tok_s"]) for r in rs), 2),
                    "ms": round(st.median(float(r["ms"]) for r in rs), 3),
                    "emit": round(st.median(len(r["ids"]) / max(1, int(r.get("rounds", 1))) for r in rs), 3),
                    "ids": rs[0]["ids"],
                    "hash": hashlib.sha256(",".join(map(str, rs[0]["ids"])).encode()).hexdigest()[:16],
                    "rep_same": all(r["ids"] == rs[0]["ids"] for r in rs),
                }
        finally:
            try:
                p.stdin.close()
                p.wait(8)
            except Exception:
                p.kill()
                p.wait()

    log = lp.read_text(encoding="utf-8", errors="replace")
    vram = re.findall(r"rank 0 device bytes \d+ \(([0-9.]+) GiB\)", log)
    cl_lines = [ln.strip() for ln in log.splitlines() if "cond_loop" in ln]
    return {
        "tag": tag,
        "vram_gib": float(vram[-1]) if vram else 0.0,
        "cond_loop": cl_lines,
        "mean_tok_s": round(st.mean(v["tok_s"] for v in out.values()), 2),
        "mean_ms": round(st.mean(v["ms"] for v in out.values()), 3),
        "mean_emit": round(st.mean(v["emit"] for v in out.values()), 3),
        "prompts": out,
    }


def first_diff(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return -1 if len(a) == len(b) else n


def main():
    v5 = ROOT / "build-v5/strata-glimmer.exe"
    v4 = ROOT / "Strata/strata-glimmer.exe"
    report = {"parity": {}, "speed": {}, "greedy_check": {}}

    print("=== 1. SAME-SEED PATHWISE PARITY (AR T=1 ZE vs Eager ZE vs Tree-16 cond_loop ZE) ===", flush=True)
    for cfg_name, temp, top_k, top_p, seed in [
        ("t07_k40_p95", 0.7, 40, 0.95, 12345),
        ("t08_k0_p90",  0.8,  0, 0.90, 777),
    ]:
        ar = run_arm(f"par_ar_{cfg_name}", v5, "uncensored-rco-q8emb.gguf", False, 0, temp, top_k, top_p, seed, 256, 1, {"GLIMMER_SPEC_MODE": "ze"})
        eg = run_arm(f"par_eg_{cfg_name}", v5, "uncensored-rco-q8emb.gguf", True,  0, temp, top_k, top_p, seed, 256, 1, {"GLIMMER_SPEC_MODE": "ze", "GLIMMER_STOCH_COND_LOOP": "0"})
        tr = run_arm(f"par_tr_{cfg_name}", v5, "uncensored-rco-q8emb.gguf", True,  0, temp, top_k, top_p, seed, 256, 2, {"GLIMMER_SPEC_MODE": "ze", "GLIMMER_STOCH_COND_LOOP": "1"})
        tr_chain = run_arm(f"par_trch_{cfg_name}", v5, "uncensored-rco-q8emb.gguf", True, 0, temp, top_k, top_p, seed, 256, 1, {"GLIMMER_SPEC_MODE": "ze", "GLIMMER_STOCH_COND_LOOP": "1", "GLIMMER_TREE16": "0"})
        diffs_ar_tr = {k: first_diff(ar["prompts"][k]["ids"], tr["prompts"][k]["ids"]) for k in ar["prompts"]}
        diffs_eg_tr = {k: first_diff(eg["prompts"][k]["ids"], tr["prompts"][k]["ids"]) for k in eg["prompts"]}
        diffs_ch_tr = {k: first_diff(tr_chain["prompts"][k]["ids"], tr["prompts"][k]["ids"]) for k in tr["prompts"]}
        report["parity"][cfg_name] = {
            "ar_tok_s": ar["mean_tok_s"], "eg_tok_s": eg["mean_tok_s"],
            "tr_chain_tok_s": tr_chain["mean_tok_s"], "tr_tok_s": tr["mean_tok_s"],
            "tr_vram_gib": tr["vram_gib"], "tr_cond_loop": tr["cond_loop"],
            "diffs_ar_vs_tree16": diffs_ar_tr,
            "diffs_eager_vs_tree16": diffs_eg_tr,
            "diffs_condchain_vs_tree16": diffs_ch_tr,
            "tr_rep_same": {k: tr["prompts"][k]["rep_same"] for k in tr["prompts"]},
        }
        print(f"[{cfg_name}] AR={ar['mean_tok_s']} | EagerZE={eg['mean_tok_s']} | CondChainZE={tr_chain['mean_tok_s']} | Tree16ZE={tr['mean_tok_s']} tok/s | vram={tr['vram_gib']}GiB", flush=True)
        print(f"   first_diff AR vs Tree16:        {diffs_ar_tr}", flush=True)
        print(f"   first_diff EagerZE vs Tree16:   {diffs_eg_tr}", flush=True)
        print(f"   first_diff CondChain vs Tree16: {diffs_ch_tr}", flush=True)
        print(f"   cond_loop logs: {tr['cond_loop']}", flush=True)

    print("\n=== 2. REAL-WORLD T > 0 THROUGHPUT SHOWDOWN (512 tok, 2 reps, top_k=40, top_p=0.95) ===", flush=True)
    for mtag, model in [("unc", "uncensored-rco-q8emb.gguf"), ("ora", "ora-q8emb.gguf")]:
        report["speed"][mtag] = {}
        for temp in [0.6, 0.7, 0.8]:
            tkey = f"T{int(round(temp*10))}"
            lev = run_arm(f"spd_{mtag}_{tkey}_lev", v5, model, True, 0, temp, 40, 0.95, 42, 512, 2, {"GLIMMER_SPEC_MODE": "leviathan"})
            eg  = run_arm(f"spd_{mtag}_{tkey}_eg",  v5, model, True, 0, temp, 40, 0.95, 42, 512, 2, {"GLIMMER_SPEC_MODE": "ze", "GLIMMER_STOCH_COND_LOOP": "0"})
            tr  = run_arm(f"spd_{mtag}_{tkey}_tr",  v5, model, True, 1, temp, 40, 0.95, 42, 512, 2, {"GLIMMER_SPEC_MODE": "ze", "GLIMMER_STOCH_COND_LOOP": "1"})
            report["speed"][mtag][tkey] = {
                "leviathan_tok_s": lev["mean_tok_s"], "leviathan_ms": lev["mean_ms"], "leviathan_emit": lev["mean_emit"],
                "eager_ze_tok_s": eg["mean_tok_s"], "eager_ze_ms": eg["mean_ms"], "eager_ze_emit": eg["mean_emit"],
                "tree16_ze_tok_s": tr["mean_tok_s"], "tree16_ze_ms": tr["mean_ms"], "tree16_ze_emit": tr["mean_emit"],
                "vs_leviathan_pct": round(100 * (tr["mean_tok_s"] / lev["mean_tok_s"] - 1), 2),
                "vs_eager_ze_pct": round(100 * (tr["mean_tok_s"] / eg["mean_tok_s"] - 1), 2),
                "vram_gib": tr["vram_gib"],
            }
            print(f"[{mtag} {tkey}] Leviathan={lev['mean_tok_s']} ({lev['mean_emit']}tok/r) | EagerZE={eg['mean_tok_s']} | Tree16ZE={tr['mean_tok_s']} ({tr['mean_emit']}tok/r, {tr['mean_ms']}ms/r) | +{report['speed'][mtag][tkey]['vs_leviathan_pct']}% vs Lev, +{report['speed'][mtag][tkey]['vs_eager_ze_pct']}% vs EagerZE", flush=True)

    print("\n=== 3. GREEDY T=0 ZERO-REGRESSION CHECK (Ultra v4 vs Ultra v5) ===", flush=True)
    g4 = run_arm("g_v4", v4, "uncensored-rco-q8emb.gguf", True, 1, 0.0, 0, 1.0, 42, 512, 2)
    g5 = run_arm("g_v5", v5, "uncensored-rco-q8emb.gguf", True, 1, 0.0, 0, 1.0, 42, 512, 2)
    g_match = {k: (g4["prompts"][k]["hash"] == g5["prompts"][k]["hash"]) for k in g4["prompts"]}
    report["greedy_check"] = {
        "v4_tok_s": g4["mean_tok_s"], "v5_tok_s": g5["mean_tok_s"],
        "v4_vram": g4["vram_gib"], "v5_vram": g5["vram_gib"],
        "parity": g_match,
    }
    print(f"[GREEDY T=0] v4={g4['mean_tok_s']} -> v5={g5['mean_tok_s']} tok/s | vram={g4['vram_gib']}->{g5['vram_gib']}GiB | parity={g_match}", flush=True)

    # Strip raw ids arrays before saving JSON
    for k, v in list(report["parity"].items()):
        pass
    outp = ROOT / "tune/v5_stoch_tree16_results.json"
    outp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nSaved full results to", outp)


if __name__ == "__main__":
    main()
