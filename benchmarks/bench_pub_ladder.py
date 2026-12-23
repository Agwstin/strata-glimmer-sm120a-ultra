"""Publication-Grade 5-Stage System Progression Ladder Benchmark.
Runs 3 repetitions per stage on the exact 4-prompt bench.py suite (512 tok, low effort)
across BOTH uncensored-rco-q8emb and ora-q8emb:
  Stage 0: Autoregressive T=1 (no draft, no suffix)
  Stage 1: Stock Strata 0.1.91 + DFlash-2 + Suffix (unmodified upstream SOTA)
  Stage 2: SM120a Ultra v1 (IQ kernel rewrite + PDL overlap + native gpu_emb + elastic)
  Stage 3: SM120a Ultra v3 (+ Tree-16 v1 + <2,4> T=32 BM=32 + can_wide32/64 fix)
  Stage 4: SM120a Ultra v4 (+ Raw-592 mask=27 + Draft Glue + Tree-16 v2 + Zero-VRAM Device Suffix-in-Tree)
"""
import hashlib
import json
import os
import re
import statistics as st
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(r"D:\LLM\Muse5070")
OUT_DIR = ROOT / "paper" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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
from muse import Answer, prompt_ids  # noqa: E402

src = (ROOT / "tune/opt/bench_condloop.py").read_text(encoding="utf-8")
ns = {}
exec(src[src.index("PROMPTS = ["):src.index("PROMPT_IDS =")], ns)
PROMPTS = ns["PROMPTS"]

ENV_BASE = {
    **os.environ,
    "GLIMMER_DISABLE_IQ_REPACK": "1",
    "GLIMMER_KV_RESIDENT": "13",
    "GLIMMER_KV_SPLITS_T1": "32",
}


def run_stage(stage_id: str, exe: Path, model: str, use_draft: bool, elastic: int, reps: int = 3, extra_env=None):
    args = [
        str(exe), "--model", str(ROOT / model),
        "--ctx", "262144", "--parallel", "1",
        "--kv", "nvfp4", "--kv-swa", "q8_0", "--cpu-ffn", "0",
        "--prefill-chunk", "1024", "--elastic", str(elastic), "--serve-stdio",
    ]
    if use_draft:
        args += ["--draft", str(ROOT / "dflash.gguf"), "--draft-k", "15", "--host-selector", "0", "--suffix", "1"]
    else:
        args += ["--suffix", "0"]

    mtag = "unc" if "uncensored" in model else "ora"
    lp = OUT_DIR / f"ladder_{mtag}_{stage_id}.stderr.log"
    pids = [(n, prompt_ids(x, "low")) for n, x in PROMPTS]

    with lp.open("w", encoding="utf-8") as lf:
        t0 = time.perf_counter()
        p = subprocess.Popen(
            args, cwd=ROOT, env={**ENV_BASE, **(extra_env or {})},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lf,
            text=True, encoding="utf-8", bufsize=1,
        )
        hello = json.loads(p.stdout.readline())
        assert hello.get("ready"), hello
        load_s = time.perf_counter() - t0

        def call(ids, mt):
            tm = threading.Timer(240, p.kill)
            tm.start()
            try:
                p.stdin.write(json.dumps(dict(ids=ids, max_tokens=mt, temperature=0, reuse=False, stream=False, feedback=False), separators=(",", ":")) + "\n")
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
            call(pids[0][1], 32)
            call(pids[1][1], 64)
            res = {n: [call(ids, 512) for _ in range(reps)] for n, ids in pids}
        finally:
            try:
                p.stdin.close()
                p.wait(8)
            except Exception:
                p.kill()
                p.wait()

    log = lp.read_text(encoding="utf-8", errors="replace")
    v = re.findall(r"rank 0 device bytes \d+ \(([0-9.]+) GiB\)", log)
    cond = [ln for ln in log.splitlines() if "cond_loop" in ln]
    per_prompt = {}
    for n, rs in res.items():
        tps_list = [float(r["tok_s"]) for r in rs]
        ms_list = [float(r["ms"]) for r in rs]
        em_list = [len(r["ids"]) / max(1, int(r.get("rounds", 1))) for r in rs]
        per_prompt[n] = {
            "tok_s_med": round(st.median(tps_list), 2),
            "tok_s_std": round(st.stdev(tps_list), 2) if len(tps_list) > 1 else 0.0,
            "ms_med": round(st.median(ms_list), 3),
            "emit_med": round(st.median(em_list), 3),
            "rep_same": all(r["ids"] == rs[0]["ids"] for r in rs),
        }

    def txt(r):
        a = Answer(stream=False)
        a(r["ids"])
        return "".join(a.pieces).strip()

    ok = ("84" in txt(res["math"][0])) and ("class " in txt(res["python"][0]))
    avg_tps = round(sum(x["tok_s_med"] for x in per_prompt.values()) / 4.0, 2)
    avg_msr = round(sum(x["ms_med"] for x in per_prompt.values()) / 4.0, 3)
    avg_emit = round(sum(x["emit_med"] for x in per_prompt.values()) / 4.0, 3)
    h = hashlib.sha1(json.dumps([rs[0]["ids"] for rs in res.values()]).encode()).hexdigest()[:8]
    out = {
        "stage": stage_id,
        "model": model,
        "exe": str(exe),
        "use_draft": use_draft,
        "elastic": elastic,
        "vram_gib": float(v[-1]) if v else None,
        "gpu_emb": int("gpu_emb=1" in log),
        "cond_ready": int("cond_loop ready" in log),
        "cond_line": cond[-1] if cond else "",
        "avg_tok_s": avg_tps,
        "avg_ms_r": avg_msr,
        "avg_emit": avg_emit,
        "per_prompt": per_prompt,
        "rep_same": all(x["rep_same"] for x in per_prompt.values()),
        "ok": ok,
        "hash": h,
        "load_s": round(load_s, 1),
    }
    pstr = " / ".join(f"{k}={per_prompt[k]['tok_s_med']:.0f}" for k, _ in PROMPTS)
    print(
        f"  [{mtag}:{stage_id:12s}] {avg_tps:6.1f} tok/s | {avg_msr:6.3f} ms/r | emit={avg_emit:5.2f} | "
        f"[{pstr:17s}] | VRAM={out['vram_gib']} GiB | ok={ok} same={out['rep_same']}",
        flush=True,
    )
    return out


def main():
    v4 = ROOT / "Strata" / "strata-glimmer.exe"
    v3 = ROOT / "Strata" / "strata-glimmer.ultra-v3.exe"
    v1 = ROOT / "Strata" / "strata-glimmer.ultra-v1.exe"
    st0 = ROOT / "Strata" / "strata-glimmer.stock-0.1.91.exe"

    stages = [
        ("s0_ar_t1",   v4,  False, 1),
        ("s1_stock",   st0, True,  0),
        ("s2_ultrav1", v1,  True,  1),
        ("s3_ultrav3", v3,  True,  1),
        ("s4_ultrav4", v4,  True,  1),
    ]
    all_res = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "models": {}}
    for model in ("uncensored-rco-q8emb.gguf", "ora-q8emb.gguf"):
        print(f"\n================ 5-STAGE LADDER: {model} ================", flush=True)
        rows = []
        for sid, exe, draft, el in stages:
            rows.append(run_stage(sid, exe, model, draft, el, reps=3))
        all_res["models"][model] = rows

    out_path = OUT_DIR / "pub_ladder.json"
    out_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
