"""Publication-Grade 60-Prompt Standardized Multi-Domain Ablation Benchmark Suite.
4 balanced categories x 15 diverse prompts = 60 prompts per configuration (3.75x larger than dev suite):
  1. Code Generation (15 HumanEval/MBPP-style multi-language algorithm & systems prompts)
  2. Math & Formal Proofs (15 GSM8K/MATH-style derivations & proofs)
  3. Prose, Reasoning & Systems Explanations (15 MT-Bench-style open-ended technical prose prompts)
  4. Code Refactoring, Schemas & Structured Edits (15 real-world refactoring/extraction prompts)

Computes exact mean, median, p10/p90, paired 95% bootstrap CI (10,000 resamples),
Wilcoxon signed-rank p-value, per-category averages, win/loss/tie counts, ms/r, emit, VRAM.
"""
import hashlib
import json
import math
import os
import random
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
from muse import prompt_ids  # noqa: E402

SUITE60 = [
    # --- Category 1: Code Generation (15 prompts) ---
    ("code", "py_lru_ttl", "Write a complete Python implementation of a thread-safe LRU cache with per-key TTL expiration and O(1) get/put operations using a doubly linked list and dict, plus unit tests."),
    ("code", "cpp_dijkstra", "Write a clean C++20 implementation of Dijkstra's shortest path algorithm using std::priority_queue with path reconstruction and unit tests."),
    ("code", "py_btree", "Implement a clean Python B-Tree (minimum degree t=3) supporting search, insert with node splitting, and in-order traversal, with invariant assertions."),
    ("code", "rs_spsc_ring", "Write a lock-free single-producer single-consumer (SPSC) bounded ring buffer in Rust using Acquire/Release atomics and unit tests."),
    ("code", "py_trie_auto", "Implement a Python prefix Trie supporting insert, delete, prefix frequency ranking, and top-k autocomplete suggestions with tests."),
    ("code", "cpp_arena", "Write a C++20 linear bump arena allocator supporting custom alignment, reset, and typed object placement new, with tests."),
    ("code", "ts_rate_limit", "Implement a TypeScript token-bucket and sliding-window-counter rate limiter supporting burst limits and deterministic clock injection, with unit tests."),
    ("code", "py_topo_kahn", "Write a Python directed graph library implementing Kahn's topological sort, cycle detection with cycle path extraction, and longest path in a DAG."),
    ("code", "go_worker_pool", "Write a clean Go bounded worker pool with context cancellation, backpressure, structured error collection, and graceful shutdown."),
    ("code", "py_aho_corasick", "Implement the Aho-Corasick multi-pattern string matching algorithm in Python including failure links, output links, and overlapping match tests."),
    ("code", "cpp_segtree", "Write a C++20 iterative segment tree with lazy propagation supporting range add and range sum/max queries, with randomized brute-force verification."),
    ("code", "py_consistent_hash", "Implement consistent hashing with virtual nodes in Python supporting node add/remove, key lookup, and distribution balance tests."),
    ("code", "sql_rolling_p95", "Write PostgreSQL queries to compute rolling 7-day active users, per-cohort retention percentages, and hourly p95 API latencies using window functions."),
    ("code", "rs_merkle", "Implement a binary Merkle tree in Rust with SHA-256 hashing, inclusion proof generation, and independent proof verification."),
    ("code", "py_mini_json", "Write a clean recursive-descent JSON parser from scratch in Python (no json module) handling strings with escapes, numbers, arrays, objects, booleans, and null."),

    # --- Category 2: Math & Formal Proofs (15 prompts) ---
    ("math", "prime_recip", "Prove step by step that the sum of the reciprocals of the primes diverges, and derive the asymptotic growth rate of the harmonic series using integral bounds."),
    ("math", "coupon_var", "A fair 6-sided die is rolled repeatedly until all six faces appear at least once. Derive the exact expected number of rolls and exact variance."),
    ("math", "eigen_sym", "Prove rigorously that every real symmetric n x n matrix has only real eigenvalues and that eigenvectors for distinct eigenvalues are orthogonal."),
    ("math", "catalan_gf", "Derive the closed-form formula for the n-th Catalan number C_n using ordinary generating functions and prove it counts valid parenthesizations."),
    ("math", "am_gm_ind", "Prove the AM-GM inequality for all positive integers n using Cauchy's forward-backward induction, and establish the exact equality condition."),
    ("math", "basel_fourier", "Compute the exact value of sum_{n=1}^{inf} 1/n^2 using Parseval's identity on a Fourier series, showing every integration step."),
    ("math", "bayes_screen", "A disease affects 0.4% of a population. A test has 98.5% sensitivity and 97% specificity. Compute the posterior probability after one and after two independent positive tests."),
    ("math", "markov_absorb", "A symmetric random walk starts at state 2 on {0,1,2,3,4,5} with absorbing barriers at 0 and 5. Derive the absorption probabilities and expected time to absorption."),
    ("math", "lagrange_box", "Using Lagrange multipliers, find the dimensions of an open-top rectangular box of fixed surface area S = 108 that maximizes volume, and prove global optimality."),
    ("math", "fermat_euler", "State and prove Euler's totient theorem from elementary group theory, then compute 7^{2026} mod 100 step by step."),
    ("math", "stirling_approx", "Derive the leading term of Stirling's approximation for n! via Laplace's method on the Gamma integral, showing the Gaussian approximation step clearly."),
    ("math", "convex_jensen", "Prove Jensen's inequality for differentiable convex functions and use it to prove that the Kullback-Leibler divergence D_KL(P || Q) >= 0."),
    ("math", "linear_recur", "Solve the linear recurrence a_n = 5 a_{n-1} - 6 a_{n-2} + 2^n with a_0 = 1, a_1 = 4, and verify your closed form for n = 0, 1, 2, 3."),
    ("math", "svd_eckart", "State and prove the Eckart-Young-Mirsky theorem for best rank-k matrix approximation in the Frobenius norm using the singular value decomposition."),
    ("math", "poisson_thin", "Show that independent thinning of a homogeneous Poisson process of rate lambda with retention probability p yields two independent Poisson processes."),

    # --- Category 3: Prose, Reasoning & Systems (15 prompts) ---
    ("prose", "raft_part", "Explain why Raft separates leader election from log replication, and walk through what happens during a network partition in plain, clear prose."),
    ("prose", "rope_swa", "Explain intuitively how transformer attention, rotary position embeddings (RoPE), and sliding-window attention interact in long-context language models."),
    ("prose", "tcp_bbr", "Contrast loss-based TCP congestion control (CUBIC) against BBR, explaining bufferbloat, pacing, and fairness trade-offs in clear prose."),
    ("prose", "pg_mvcc", "Explain how PostgreSQL MVCC achieves snapshot isolation without read locks, and discuss the operational trade-offs of autovacuum and transaction ID wraparound."),
    ("prose", "lsm_vs_btree", "Compare LSM-trees and B-trees for write-heavy storage engines in terms of write amplification, read amplification, space amplification, and compaction pauses."),
    ("prose", "cpu_spectre", "Explain speculative execution, branch prediction, and how Spectre-class side channels leak secrets across isolation boundaries without relying on code snippets."),
    ("prose", "tls_handshake", "Walk through a TLS 1.3 handshake from ClientHello to application data, explaining how forward secrecy, 1-RTT latency, and certificate verification work."),
    ("prose", "gpu_occupancy", "Explain how GPU warp scheduling, register file limits, shared memory bank conflicts, and memory coalescing jointly govern kernel performance."),
    ("prose", "cap_pacelc", "Explain the CAP theorem and PACELC extension using concrete examples from Dynamo-style and Spanner-style distributed databases."),
    ("prose", "gc_generational", "Explain the weak generational hypothesis and how modern concurrent tracing garbage collectors balance pause times, throughput, and memory overhead."),
    ("prose", "zero_trust", "Explain the core architectural principles of Zero Trust network security compared to perimeter-based VPNs, including common migration pitfalls."),
    ("prose", "http3_quic", "Explain why HTTP/3 moved from TCP to QUIC over UDP, focusing on head-of-line blocking, connection migration, and middlebox ossification."),
    ("prose", "quant_errors", "Explain why post-training low-bit quantization degrades certain transformer layers more than others and how activation outliers and group scaling mitigate error."),
    ("prose", "linux_epoll", "Contrast select, epoll, and io_uring in Linux for high-concurrency network servers, focusing on syscall overhead, memory copies, and completion queues."),
    ("prose", "spec_decode", "Explain in clear prose how speculative decoding accelerates autoregressive LLM generation without changing the target model's output distribution."),

    # --- Category 4: Refactoring & Structured Edits (15 prompts) ---
    ("refactor", "orders_py", (
        "Refactor this Python function to eliminate duplication, add strict type annotations, and preserve exact behavior:\n"
        "```python\n"
        "def process_orders(orders):\n"
        "    res = []\n"
        "    for o in orders:\n"
        "        if o['status'] == 'paid' and o['amount'] > 0:\n"
        "            tax = o['amount'] * 0.21\n"
        "            res.append({'id': o['id'], 'net': o['amount'], 'tax': round(tax, 2), 'total': round(o['amount'] + tax, 2), 'kind': 'paid'})\n"
        "        elif o['status'] == 'refunded' and o['amount'] > 0:\n"
        "            tax = o['amount'] * 0.21\n"
        "            res.append({'id': o['id'], 'net': -o['amount'], 'tax': round(-tax, 2), 'total': round(-(o['amount'] + tax), 2), 'kind': 'refund'})\n"
        "    return res\n"
        "```"
    )),
    ("refactor", "config_ts", (
        "Convert this JavaScript config validator to strict TypeScript with discriminated union errors, preserving every validation rule verbatim:\n"
        "```js\n"
        "function validateConfig(cfg) {\n"
        "  if (!cfg || typeof cfg !== 'object') return { ok: false, code: 'INVALID_ROOT', msg: 'Config must be an object' };\n"
        "  if (typeof cfg.host !== 'string' || cfg.host.trim() === '') return { ok: false, code: 'BAD_HOST', msg: 'host required' };\n"
        "  if (!Number.isInteger(cfg.port) || cfg.port < 1 || cfg.port > 65535) return { ok: false, code: 'BAD_PORT', msg: 'port 1..65535' };\n"
        "  if (cfg.retries !== undefined && (!Number.isInteger(cfg.retries) || cfg.retries < 0 || cfg.retries > 10)) return { ok: false, code: 'BAD_RETRIES', msg: 'retries 0..10' };\n"
        "  return { ok: true, value: { host: cfg.host.trim(), port: cfg.port, retries: cfg.retries ?? 3 } };\n"
        "}\n"
        "```"
    )),
    ("refactor", "sql_cte", (
        "Rewrite these repetitive SQL queries into a single clean PostgreSQL CTE query with conditional aggregation and indexing advice:\n"
        "```sql\n"
        "SELECT region, SUM(revenue) AS rev_q1 FROM sales WHERE quarter = '2025-Q1' GROUP BY region;\n"
        "SELECT region, SUM(revenue) AS rev_q2 FROM sales WHERE quarter = '2025-Q2' GROUP BY region;\n"
        "SELECT region, SUM(revenue) AS rev_q3 FROM sales WHERE quarter = '2025-Q3' GROUP BY region;\n"
        "SELECT region, SUM(revenue) AS rev_q4 FROM sales WHERE quarter = '2025-Q4' GROUP BY region;\n"
        "```"
    )),
    ("refactor", "json_logs", (
        "Convert these raw service event logs into a normalized JSON report grouped by service with total_calls, error_count, p95_ms, and root_cause:\n"
        "auth-svc 200 12ms | auth-svc 500 410ms db_timeout | billing-svc 200 28ms | billing-svc 502 920ms upstream_reset | "
        "auth-svc 200 15ms | search-svc 200 44ms | billing-svc 500 880ms upstream_reset | auth-svc 500 390ms db_timeout"
    )),
    ("refactor", "cpp_raii", (
        "Refactor this C-style file/buffer helper into idiomatic C++20 RAII with std::unique_ptr/std::span and zero leaks on error paths:\n"
        "```cpp\n"
        "int read_all(const char* path, char** out, size_t* n) {\n"
        "  FILE* f = fopen(path, \"rb\"); if (!f) return -1;\n"
        "  fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);\n"
        "  if (sz < 0) { fclose(f); return -2; }\n"
        "  char* buf = (char*)malloc(sz); if (!buf) { fclose(f); return -3; }\n"
        "  if (fread(buf, 1, sz, f) != (size_t)sz) { free(buf); fclose(f); return -4; }\n"
        "  fclose(f); *out = buf; *n = (size_t)sz; return 0;\n"
        "}\n"
        "```"
    )),
    ("refactor", "py_dataclass", (
        "Refactor this repetitive class boilerplate into frozen Python dataclasses with validation in __post_init__ and JSON serialization:\n"
        "```python\n"
        "class Metric:\n"
        "  def __init__(self, name, value, unit, tags):\n"
        "    if not name: raise ValueError('name')\n"
        "    self.name = name; self.value = float(value); self.unit = unit; self.tags = dict(tags)\n"
        "  def to_dict(self): return {'name': self.name, 'value': self.value, 'unit': self.unit, 'tags': self.tags}\n"
        "```"
    )),
    ("refactor", "yaml_k8s", (
        "Refactor this repetitive Kubernetes env block into a clean ConfigMap + envFrom deployment manifest with explicit resource limits and probes:\n"
        "```yaml\n"
        "env:\n"
        "  - name: DB_HOST\n    value: pg.internal\n"
        "  - name: DB_PORT\n    value: '5432'\n"
        "  - name: LOG_LEVEL\n    value: info\n"
        "  - name: CACHE_TTL\n    value: '300'\n"
        "```"
    )),
    ("refactor", "js_async", (
        "Refactor this nested callback-hell Node.js code to clean async/await with Promise.all, explicit timeouts, and structured error handling:\n"
        "```js\n"
        "function loadDashboard(uid, cb) {\n"
        "  getUser(uid, (e1, u) => { if (e1) return cb(e1);\n"
        "    getOrders(u.id, (e2, o) => { if (e2) return cb(e2);\n"
        "      getInvoices(u.id, (e3, inv) => { if (e3) return cb(e3); cb(null, { u, o, inv }); });\n"
        "    });\n"
        "  });\n"
        "}\n"
        "```"
    )),
    ("refactor", "csv_to_schema", (
        "Parse the following pipe-delimited product table into a clean JSON Schema + normalized JSON array with integer cents pricing:\n"
        "sku|name|price_usd|stock|active\n"
        "KB-01|Mechanical Keyboard|129.99|42|true\n"
        "MS-04|Wireless Mouse|59.50|0|false\n"
        "MN-27|27in 4K Monitor|389.00|15|true\n"
        "HD-09|USB-C Hub|34.25|108|true"
    )),
    ("refactor", "py_cli_arg", (
        "Refactor this manual sys.argv parsing script into clean Python argparse with subcommands (build, bench, deploy), type checks, and defaults:\n"
        "```python\n"
        "cmd = sys.argv[1]\n"
        "if cmd == 'build': arch = sys.argv[2] if len(sys.argv)>2 else '120a'; jobs = int(sys.argv[3]) if len(sys.argv)>3 else 8\n"
        "elif cmd == 'bench': reps = int(sys.argv[2]); model = sys.argv[3]\n"
        "elif cmd == 'deploy': dry = ('--dry' in sys.argv)\n"
        "```"
    )),
    ("refactor", "rust_error", (
        "Refactor these unwrap()-heavy Rust functions to use a clean custom AppError enum implementing Display + Error + From conversions:\n"
        "```rust\n"
        "fn load_port(path: &str) -> u16 {\n"
        "  let s = std::fs::read_to_string(path).unwrap();\n"
        "  let line = s.lines().next().unwrap();\n"
        "  line.trim().parse::<u16>().unwrap()\n"
        "}\n"
        "```"
    )),
    ("refactor", "sql_migration", (
        "Convert this unsafe single-step PostgreSQL migration into a zero-downtime expand-and-contract migration plan with exact SQL for each phase:\n"
        "```sql\n"
        "ALTER TABLE users RENAME COLUMN full_name TO display_name;\n"
        "ALTER TABLE users ALTER COLUMN display_name SET NOT NULL;\n"
        "CREATE INDEX idx_users_display_name ON users(display_name);\n"
        "```"
    )),
    ("refactor", "openapi_clean", (
        "Write a clean OpenAPI 3.1 YAML spec for two endpoints: POST /v1/jobs (creates an async job returning 202 with job_id) and GET /v1/jobs/{job_id} (returns status pending/running/done/failed, progress, and error object)."
    )),
    ("refactor", "py_retry_dec", (
        "Refactor this inline retry loop into a reusable Python decorator supporting exponential backoff, jitter, exception allowlist, and async support:\n"
        "```python\n"
        "for i in range(5):\n"
        "  try: return fetch(url)\n"
        "  except TimeoutError:\n"
        "    if i == 4: raise\n"
        "    time.sleep(2 ** i)\n"
        "```"
    )),
    ("refactor", "bash_to_py", (
        "Convert this fragile shell backup script into a clean, portable Python 3.12 pathlib/subprocess script with atomic temp-file writes and SHA-256 verification:\n"
        "```bash\n"
        "mkdir -p $2\n"
        "for f in $1/*.gguf; do cp $f $2/; sha256sum $2/$(basename $f) >> $2/SHA256SUMS; done\n"
        "```"
    )),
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


def run_config60(exe: Path, model: str, tag: str, extra_env: dict, use_draft: bool = True, max_tokens: int = 384, effort: str = "medium"):
    args = [
        str(exe), "--model", str(ROOT / model), "--ctx", "524288", "--parallel", "1",
        "--kv", "nvfp4", "--kv-swa", "q8_0", "--cpu-ffn", "0",
        "--prefill-chunk", "1024", "--elastic", "1", "--serve-stdio",
    ]
    if use_draft:
        args += ["--draft", str(ROOT / "dflash.gguf"), "--draft-k", "15", "--host-selector", "0", "--suffix", "1"]
    else:
        args += ["--suffix", "0"]

    lp = OUT_DIR / f"std60_{tag}.stderr.log"
    enc = [(cat, name, prompt_ids(txt, effort)) for cat, name, txt in SUITE60]

    with lp.open("w", encoding="utf-8") as lf:
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            args, cwd=ROOT, env={**ENV_BASE, **extra_env},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lf,
            text=True, encoding="utf-8", bufsize=1,
        )
        hello = json.loads(proc.stdout.readline())
        assert hello.get("ready"), hello
        load_s = time.perf_counter() - t0

        def call(ids, mt):
            tm = threading.Timer(180, proc.kill)
            tm.start()
            try:
                proc.stdin.write(json.dumps(dict(ids=ids, max_tokens=mt, temperature=0, reuse=False, stream=False, feedback=False), separators=(",", ":")) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
            finally:
                tm.cancel()
            if not line:
                raise RuntimeError(f"Engine died exit={proc.poll()}")
            r = json.loads(line)
            if "error" in r:
                raise RuntimeError(r["error"])
            return r

        try:
            call(enc[0][2], 32)  # warmup
            rows = []
            for idx, (cat, name, pids) in enumerate(enc, 1):
                r = call(pids, max_tokens)
                rounds = max(1, int(r.get("rounds", 1)))
                n_tok = len(r.get("ids", []))
                ms_r = float(r.get("ms", 0.0))
                tps = float(r.get("tok_s", 0.0))
                emit = n_tok / rounds
                h = hashlib.sha1(json.dumps(r.get("ids", [])).encode()).hexdigest()[:10]
                rows.append(dict(cat=cat, name=name, n_tok=n_tok, rounds=rounds, ms_r=round(ms_r, 3), tok_s=round(tps, 2), emit=round(emit, 3), hash=h))
                if idx % 15 == 0:
                    print(f"  [{tag:24s}] {idx:2d}/60 done | last={cat}/{name} {tps:5.1f} tok/s ({ms_r:.2f} ms/r)", flush=True)
        finally:
            try:
                proc.stdin.close()
                proc.wait(8)
            except Exception:
                proc.kill()
                proc.wait()

    txt = lp.read_text(encoding="utf-8", errors="replace")
    v = re.findall(r"rank 0 device bytes \d+ \(([0-9.]+) GiB\)", txt)
    cond = [ln for ln in txt.splitlines() if "cond_loop" in ln]
    tps_all = [x["tok_s"] for x in rows]
    tps_sorted = sorted(tps_all)
    by_cat = {}
    for cat in ("code", "math", "prose", "refactor"):
        sub = [x for x in rows if x["cat"] == cat]
        by_cat[cat] = {
            "mean_tps": round(st.mean(x["tok_s"] for x in sub), 2),
            "med_tps": round(st.median(x["tok_s"] for x in sub), 2),
            "mean_msr": round(st.mean(x["ms_r"] for x in sub), 3),
            "mean_emit": round(st.mean(x["emit"] for x in sub), 3),
        }
    out = {
        "tag": tag,
        "model": model,
        "env": extra_env,
        "use_draft": use_draft,
        "load_s": round(load_s, 2),
        "vram_gib": float(v[-1]) if v else None,
        "cond_line": cond[-1] if cond else "",
        "mean_tps": round(st.mean(tps_all), 2),
        "med_tps": round(st.median(tps_all), 2),
        "std_tps": round(st.stdev(tps_all), 2),
        "p10_tps": round(tps_sorted[int(0.10 * len(tps_sorted))], 2),
        "p90_tps": round(tps_sorted[int(0.90 * len(tps_sorted))], 2),
        "mean_msr": round(st.mean(x["ms_r"] for x in rows), 3),
        "mean_emit": round(st.mean(x["emit"] for x in rows), 3),
        "by_cat": by_cat,
        "rows": rows,
    }
    (OUT_DIR / f"std60_{tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"==> [{tag:24s}] MEAN={out['mean_tps']:6.2f} MED={out['med_tps']:6.2f} tok/s | {out['mean_msr']:.2f} ms/r | emit={out['mean_emit']:.2f} | "
        f"code={by_cat['code']['mean_tps']:.1f} math={by_cat['math']['mean_tps']:.1f} prose={by_cat['prose']['mean_tps']:.1f} ref={by_cat['refactor']['mean_tps']:.1f} | VRAM={out['vram_gib']} GiB",
        flush=True,
    )
    return out


def paired_stats(base_rows, test_rows, seed=42):
    diffs = [b["tok_s"] - a["tok_s"] for a, b in zip(base_rows, test_rows)]
    ratios = [b["tok_s"] / max(1e-6, a["tok_s"]) for a, b in zip(base_rows, test_rows)]
    wins = sum(1 for d in diffs if d > 0.5)
    losses = sum(1 for d in diffs if d < -0.5)
    ties = len(diffs) - wins - losses

    rng = random.Random(seed)
    n = len(diffs)
    boot_means = []
    boot_pct = []
    base_tps = [a["tok_s"] for a in base_rows]
    test_tps = [b["tok_s"] for b in test_rows]
    for _ in range(10000):
        idxs = [rng.randrange(n) for _ in range(n)]
        bm = sum(base_tps[i] for i in idxs) / n
        tm = sum(test_tps[i] for i in idxs) / n
        boot_means.append(tm - bm)
        boot_pct.append(100.0 * (tm / bm - 1.0))
    boot_means.sort()
    boot_pct.sort()

    # Exact normal-approx two-sided Wilcoxon signed-rank z-score & p-value
    nz = [d for d in diffs if abs(d) > 1e-9]
    ranked = sorted(enumerate(nz), key=lambda x: abs(x[1]))
    w_pos = 0.0
    w_neg = 0.0
    for rank, (_, val) in enumerate(ranked, 1):
        if val > 0:
            w_pos += rank
        else:
            w_neg += rank
    m = len(nz)
    if m > 0:
        mu = m * (m + 1) / 4.0
        sig = math.sqrt(m * (m + 1) * (2 * m + 1) / 24.0)
        z = (w_pos - mu) / max(1e-9, sig)
        p_val = math.erfc(abs(z) / math.sqrt(2.0))
    else:
        z, p_val = 0.0, 1.0

    return {
        "n": n,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "delta_mean_tps": round(st.mean(test_tps) - st.mean(base_tps), 2),
        "delta_pct": round(100.0 * (st.mean(test_tps) / st.mean(base_tps) - 1.0), 2),
        "ci95_delta_tps": [round(boot_means[250], 2), round(boot_means[9750], 2)],
        "ci95_pct": [round(boot_pct[250], 2), round(boot_pct[9750], 2)],
        "geo_speedup": round(math.exp(st.mean(math.log(r) for r in ratios)), 4),
        "wilcoxon_z": round(z, 3),
        "wilcoxon_p": p_val,
    }


def main():
    v4 = ROOT / "Strata" / "strata-glimmer.exe"
    unc = "uncensored-rco-q8emb.gguf"
    ora = "ora-q8emb.gguf"

    # Full 5-step cumulative ablation on uncensored-rco (60 prompts each = 300 prompts!)
    unc_lin_base = run_config60(v4, unc, "unc_0_linear_noraw", {
        "GLIMMER_TREE16": "0", "GLIMMER_DEV_SUFFIX": "0", "GLIMMER_RAW592_MASK": "0",
    })
    unc_lin_raw = run_config60(v4, unc, "unc_1_linear_raw27", {
        "GLIMMER_TREE16": "0", "GLIMMER_DEV_SUFFIX": "0", "GLIMMER_RAW592_MASK": "27",
    })
    unc_tree_v1 = run_config60(v4, unc, "unc_2_tree16_v1", {
        "GLIMMER_TREE16": "1", "GLIMMER_TREE_GAMMA": "1.0", "GLIMMER_TREE_RHO": "1.0",
        "GLIMMER_DEV_SUFFIX": "0", "GLIMMER_RAW592_MASK": "27",
    })
    unc_tree_v2 = run_config60(v4, unc, "unc_3_tree16_v2", {
        "GLIMMER_TREE16": "1", "GLIMMER_TREE_GAMMA": "0.92", "GLIMMER_TREE_RHO": "0.80",
        "GLIMMER_DEV_SUFFIX": "0", "GLIMMER_RAW592_MASK": "27",
    })
    unc_v4_full = run_config60(v4, unc, "unc_4_ultrav4_full", {
        "GLIMMER_TREE16": "1", "GLIMMER_TREE_GAMMA": "0.92", "GLIMMER_TREE_RHO": "0.80",
        "GLIMMER_DEV_SUFFIX": "1", "GLIMMER_DEV_SUFFIX_H": "0.35", "GLIMMER_RAW592_MASK": "27",
    })

    # Cross-model validation on ora-q8emb (60 prompts each = 180 prompts!)
    ora_lin_base = run_config60(v4, ora, "ora_0_linear_noraw", {
        "GLIMMER_TREE16": "0", "GLIMMER_DEV_SUFFIX": "0", "GLIMMER_RAW592_MASK": "0",
    })
    ora_tree_v1 = run_config60(v4, ora, "ora_2_tree16_v1", {
        "GLIMMER_TREE16": "1", "GLIMMER_TREE_GAMMA": "1.0", "GLIMMER_TREE_RHO": "1.0",
        "GLIMMER_DEV_SUFFIX": "0", "GLIMMER_RAW592_MASK": "27",
    })
    ora_v4_full = run_config60(v4, ora, "ora_4_ultrav4_full", {
        "GLIMMER_TREE16": "1", "GLIMMER_TREE_GAMMA": "0.92", "GLIMMER_TREE_RHO": "0.80",
        "GLIMMER_DEV_SUFFIX": "1", "GLIMMER_DEV_SUFFIX_H": "0.35", "GLIMMER_RAW592_MASK": "27",
    })

    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_prompts": len(SUITE60),
        "unc_stats": {
            "raw27_vs_linear": paired_stats(unc_lin_base["rows"], unc_lin_raw["rows"]),
            "treev1_vs_linear": paired_stats(unc_lin_base["rows"], unc_tree_v1["rows"]),
            "treev2_vs_linear": paired_stats(unc_lin_base["rows"], unc_tree_v2["rows"]),
            "v4full_vs_linear": paired_stats(unc_lin_base["rows"], unc_v4_full["rows"]),
            "v4full_vs_treev1": paired_stats(unc_tree_v1["rows"], unc_v4_full["rows"]),
        },
        "ora_stats": {
            "treev1_vs_linear": paired_stats(ora_lin_base["rows"], ora_tree_v1["rows"]),
            "v4full_vs_linear": paired_stats(ora_lin_base["rows"], ora_v4_full["rows"]),
            "v4full_vs_treev1": paired_stats(ora_tree_v1["rows"], ora_v4_full["rows"]),
        },
    }
    (OUT_DIR / "pub_std60_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ 60-PROMPT STATISTICAL SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
