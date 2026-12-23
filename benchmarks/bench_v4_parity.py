"""Priority 0 Forced-Chain Exact Parity Test + Kernel-Only Delta check for Strata Glimmer Ultra v4."""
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
sys.path.insert(0, str(ROOT / "lanzadores"))
from muse import prompt_ids  # noqa: E402

PROMPTS = [
    ("math", "Prove step by step that the sum of the reciprocals of the primes diverges."),
    ("python", "Write a complete Python implementation of an LRU cache with TTL expiration and O(1) operations."),
    ("prose", "Explain why distributed consensus algorithms like Raft separate leader election from log replication."),
    ("dijkstra", "Write a clean C++20 implementation of Dijkstra's shortest path algorithm with path reconstruction."),
    ("refactor", (
        "Refactor this Python function cleanly with strict types:\n"
        "def process(xs):\n  out=[]\n  for x in xs:\n    if x['a']>0: out.append(x['a']*1.21)\n  return out\n"
    )),
    ("sql", "Rewrite three repetitive regional SUM queries into a single PostgreSQL CTE with window functions."),
]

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


def run_config(exe: Path, model: str, tag: str, extra_env: dict, suffix: int = 0, max_tokens: int = 256):
    args = [
        str(exe), "--model", str(ROOT / model), "--ctx", "524288", "--parallel", "1",
        "--kv", "nvfp4", "--kv-swa", "q8_0", "--cpu-ffn", "0",
        "--prefill-chunk", "1024", "--elastic", "1", "--serve-stdio",
        "--draft", str(ROOT / "dflash.gguf"), "--draft-k", "15",
        "--host-selector", "0", "--suffix", str(suffix),
    ]
    log_path = ROOT / "tune" / "paper_bench" / f"{tag}.stderr.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    enc = [(name, prompt_ids(txt, "low")) for name, txt in PROMPTS]
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            args, cwd=ROOT, env={**ENV_BASE, **extra_env},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lf,
            text=True, encoding="utf-8", bufsize=1,
        )
        hello = json.loads(proc.stdout.readline())
        assert hello.get("ready"), hello

        def call(ids, mt):
            tm = threading.Timer(120, proc.kill)
            tm.start()
            try:
                proc.stdin.write(json.dumps(dict(ids=ids, max_tokens=mt, temperature=0, reuse=False, stream=False, feedback=False), separators=(",", ":")) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
            finally:
                tm.cancel()
            r = json.loads(line)
            if "error" in r:
                raise RuntimeError(r["error"])
            return r

        try:
            call(enc[0][1], 32)
            out = {}
            for name, pids in enc:
                r = call(pids, max_tokens)
                out[name] = {
                    "ids": r["ids"],
                    "ms": float(r["ms"]),
                    "tok_s": float(r["tok_s"]),
                    "rounds": int(r["rounds"]),
                    "hash": hashlib.sha1(json.dumps(r["ids"]).encode()).hexdigest()[:10],
                }
        finally:
            try:
                proc.stdin.close()
                proc.wait(8)
            except Exception:
                proc.kill()
                proc.wait()

    txt = log_path.read_text(encoding="utf-8", errors="replace")
    v = re.findall(r"rank 0 device bytes \d+ \(([0-9.]+) GiB\)", txt)
    cond = [ln for ln in txt.splitlines() if "cond_loop" in ln]
    return {"vram": v[-1] if v else "?", "cond": cond[-1] if cond else "", "rows": out}


if __name__ == "__main__":
    v4 = ROOT / "build-v4" / "strata-glimmer.exe"
    model = sys.argv[1] if len(sys.argv) > 1 else "uncensored-rco-q8emb.gguf"
    print(f"=== Priority 0 Forced-Chain Exact Parity Test ({model}, suffix=0) ===", flush=True)
    lin = run_config(v4, model, "p0_linear", {"GLIMMER_TREE16": "0", "GLIMMER_DEV_SUFFIX": "0"}, suffix=0)
    fc = run_config(v4, model, "p0_force_chain", {"GLIMMER_TREE16": "1", "GLIMMER_TREE_FORCE_CHAIN": "1", "GLIMMER_DEV_SUFFIX": "0"}, suffix=0)
    print(f"  linear:      VRAM={lin['vram']} GiB | {lin['cond']}")
    print(f"  force_chain: VRAM={fc['vram']} GiB | {fc['cond']}")
    exact = 0
    for name, _ in PROMPTS:
        a = lin["rows"][name]["ids"]
        b = fc["rows"][name]["ids"]
        first_diff = -1
        for i in range(min(len(a), len(b))):
            if a[i] != b[i]:
                first_diff = i
                break
        if first_diff < 0 and len(a) == len(b):
            exact += 1
            st_s = "BIT-EXACT"
        else:
            st_s = f"diff@{first_diff} ({a[first_diff] if first_diff>=0 else None} vs {b[first_diff] if first_diff>=0 else None})"
        print(
            f"  {name:10s} | lin={lin['rows'][name]['ms']:5.2f}ms ({lin['rows'][name]['tok_s']:5.1f}t/s) "
            f"| fc={fc['rows'][name]['ms']:5.2f}ms ({fc['rows'][name]['tok_s']:5.1f}t/s) | {st_s}",
            flush=True,
        )
    print(f"==> Parity match: {exact}/{len(PROMPTS)} exact", flush=True)
