"""Publication-Grade Long-Context Scaling & 3-Needle Retrieval Benchmark (32K, 128K, 200K).
Measures prefill speed (tok/s), sustained decode speed (tok/s over 192 tokens), 3/3 needle accuracy, and VRAM.
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(r"D:\LLM\Muse5070")
U = ROOT / "tune" / "opt" / "ultra"
OUT_DIR = ROOT / "paper" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "lanzadores"))
from muse import Answer, prompt_ids  # noqa: E402

ENV_BASE = dict(
    os.environ,
    TEMP=str(ROOT / "cache/tmp"),
    TMP=str(ROOT / "cache/tmp"),
    CUDA_CACHE_PATH=str(ROOT / "cache/cuda"),
    HF_HOME=str(ROOT / "cache/hf"),
    HF_HUB_OFFLINE="1",
    PYTHONDONTWRITEBYTECODE="1",
    PATH=f"{ROOT / 'Strata'};{ROOT / 'cuda-sdk/bin'};{os.environ.get('PATH', '')}",
    GLIMMER_DISABLE_IQ_REPACK="1",
    GLIMMER_KV_RESIDENT="13",
    GLIMMER_KV_SPLITS_T1="32",
)


def make_32k_needle():
    want = ["cobalt-419", "amber-802", "cedar-655"]
    filler = (
        "Distributed storage engines partition data across shards using consistent hashing and Raft consensus groups. "
        "Each shard maintains a write-ahead log, an in-memory memtable, and immutable sorted string tables compacted asynchronously. "
    )
    chunks = [filler * 8 for _ in range(115)]
    chunks[10] += f" [ARCHIVE CODE ALPHA: {want[0]}] "
    chunks[55] += f" [ARCHIVE CODE BETA: {want[1]}] "
    chunks[105] += f" [ARCHIVE CODE GAMMA: {want[2]}] "
    txt = (
        "".join(chunks)
        + "\n\nReply ONLY with the three ARCHIVE CODE values (ALPHA, BETA, GAMMA) separated by commas, nothing else."
    )
    return {"ids": prompt_ids(txt, "low"), "want": want}


def run_longctx(model: str = "uncensored-rco-q8emb.gguf"):
    v4 = ROOT / "Strata" / "strata-glimmer.exe"
    prompts = [
        ("32k", make_32k_needle()),
        ("128k", json.loads((U / "p128k.json").read_text(encoding="utf-8"))),
        ("200k", json.loads((U / "p200k.json").read_text(encoding="utf-8"))),
    ]

    args = [
        str(v4), "--model", str(ROOT / model),
        "--ctx", "524288", "--parallel", "1",
        "--kv", "nvfp4", "--kv-swa", "q8_0", "--cpu-ffn", "0",
        "--prefill-chunk", "1024", "--elastic", "1", "--serve-stdio",
        "--draft", str(ROOT / "dflash.gguf"), "--draft-k", "15",
        "--host-selector", "0", "--suffix", "1",
    ]
    lp = OUT_DIR / "pub_longctx.stderr.log"
    results = []
    with lp.open("w", encoding="utf-8") as lf:
        p = subprocess.Popen(
            args, cwd=ROOT, env=ENV_BASE,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lf,
            text=True, encoding="utf-8", bufsize=1,
        )
        hello = json.loads(p.stdout.readline())
        assert hello.get("ready"), hello

        def call(ids, mt):
            tm = threading.Timer(400, p.kill)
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
            call(prompts[0][1]["ids"][:1024], 16)  # warmup
            for label, P in prompts:
                r = call(P["ids"], 256)
                a = Answer(stream=False)
                a(r["ids"])
                ans_txt = "".join(a.pieces).strip()
                hits = sum(1 for w in P["want"] if w in ans_txt)
                pp_s = float(r["pp_s"])
                pp_tps = len(P["ids"]) / max(1e-6, pp_s)
                row = {
                    "label": label,
                    "prompt_tokens": len(P["ids"]),
                    "pp_s": round(pp_s, 2),
                    "pp_tok_s": round(pp_tps, 1),
                    "dec_tok_s": round(float(r["tok_s"]), 1),
                    "ms_r": round(float(r["ms"]), 2),
                    "gen_tokens": len(r["ids"]),
                    "needles_found": hits,
                    "needles_total": len(P["want"]),
                    "want": P["want"],
                    "answer_tail": ans_txt[-120:],
                }
                results.append(row)
                print(
                    f"  [longctx:{label:4s}] n={row['prompt_tokens']:6d} | pp={row['pp_s']:6.2f}s ({row['pp_tok_s']:6.0f} tok/s) | "
                    f"dec={row['dec_tok_s']:5.1f} tok/s ({row['ms_r']:5.2f} ms/r, gen={row['gen_tokens']}) | needles={hits}/{len(P['want'])}",
                    flush=True,
                )
        finally:
            try:
                p.stdin.close()
                p.wait(8)
            except Exception:
                p.kill()
                p.wait()

    txt = lp.read_text(encoding="utf-8", errors="replace")
    v = re.findall(r"rank 0 device bytes \d+ \(([0-9.]+) GiB\)", txt)
    out = {"model": model, "vram_init_gib": float(v[-1]) if v else None, "rows": results}
    (OUT_DIR / "pub_longctx.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_DIR / 'pub_longctx.json'} (init VRAM={out['vram_init_gib']} GiB)", flush=True)


if __name__ == "__main__":
    run_longctx()
