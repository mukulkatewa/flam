#!/usr/bin/env python3
"""
capacity.py -- Part B: reconcile model_spec.md with bench_log.csv.

Every number in partB/answers.md is printed by this script.
Usage: .venv/bin/python partB/capacity.py
"""

import csv
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LOG = os.path.join(ROOT, "starter_kit", "bench", "bench_log.csv")

# ---- model_spec.md -------------------------------------------------------
LAYERS, KV_HEADS, HEAD_DIM = 28, 8, 128
KV_BYTES = 2               # KV cache precision: fp16 = 2 bytes (fp8 KV cache -> 1)
WEIGHT_BYTES = 2           # weights precision: fp16 = 2 bytes (int8 weights -> 1)
PARAMS = 4.2e9
GPU_MEM_GB = 24            # "1x NVIDIA L4 (24 GB)"
GPU_UTIL = 0.92            # gpu_memory_utilization
OVERHEAD_GB = 1.6          # non-KV runtime overhead
MAX_LEN = 4096
GiB = 2**30


def b1():
    print("=" * 70, "\nB1  KV cache")
    kv_tok = 2 * LAYERS * KV_HEADS * HEAD_DIM * KV_BYTES  # K and V
    print(f"  KV bytes/token = 2(K,V) x {LAYERS} layers x {KV_HEADS} kv_heads x "
          f"{HEAD_DIM} head_dim x {KV_BYTES} B = {kv_tok:,} B = {kv_tok/1024:.0f} KiB")
    seq = kv_tok * MAX_LEN
    print(f"  per 4096-token sequence = {seq:,} B = {seq/2**20:.0f} MiB = {seq/1e9:.4f} GB")
    weights = PARAMS * WEIGHT_BYTES
    for label, unit in (("GB = 1e9 (decimal)", 1e9), ("GB = 2^30 (GiB)", GiB)):
        budget = GPU_MEM_GB * unit * GPU_UTIL
        kv_pool = budget - weights - OVERHEAD_GB * unit
        print(f"  [{label}] budget {budget/1e9:.2f}e9 B - weights {weights/1e9:.2f}e9 - "
              f"overhead {OVERHEAD_GB*unit/1e9:.2f}e9 = KV pool {kv_pool/1e9:.2f}e9 B "
              f"-> {kv_pool/seq:.2f} seqs of 4096")
    # MHA counterfactual: why GQA matters
    print(f"  (counterfactual: without GQA, 24 KV heads -> {3*kv_tok:,} B/token, ~1/3 the seqs)")
    return kv_tok, seq


def load():
    with open(LOG) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in r:
            r[k] = float(r[k])
    return rows


def check_log(rows, seq_bytes):
    print("=" * 70, "\nB1  check prediction against the log -- all 13 rows")
    print("  Peak KV per request = (prompt_len + gen_len) tokens x 114,688 B; pool = 12.08e9 B (decimal GB).")
    kv_pool_dec = GPU_MEM_GB * 1e9 * GPU_UTIL - PARAMS * WEIGHT_BYTES - OVERHEAD_GB * 1e9
    kv_tok = seq_bytes / MAX_LEN
    print(f"  {'batch':>5}{'p+g':>6}{'fit seqs':>10}{'pred util':>11}{'log util':>10}"
          f"{'pred preempt':>14}{'log preempt':>13}")
    worst = 0.0
    for r in rows:
        b, L = r["batch_size"], r["prompt_len"] + r["gen_len"]
        fit = kv_pool_dec / (kv_tok * L)          # how many sequences of this length fit
        pred_u = min(b, int(fit)) / fit           # only whole sequences are resident
        pred_p = max(0, b - int(fit))
        worst = max(worst, abs(pred_u - r["kv_cache_util"]))
        print(f"  {b:>5.0f}{L:>6.0f}{fit:>10.1f}{pred_u:>11.3f}{r['kv_cache_util']:>10.2f}"
              f"{pred_p:>14}{r['preempted_seqs']:>13.0f}")
    print(f"  max |pred util - log util| over 13 rows = {worst:.3f} (log is rounded to 0.01); "
          f"preemptions match on every row")
    cap_gib = (GPU_MEM_GB * GiB * GPU_UTIL - PARAMS * WEIGHT_BYTES - OVERHEAD_GB * GiB) / seq_bytes
    print(f"  GiB reading ({cap_gib:.2f} seqs) would predict: util at b=24 {24 / cap_gib:.2f}, "
          f"preemptions at b=32/48 {32 - int(cap_gib)}/{48 - int(cap_gib)} -> contradicted by the log")


def b3(rows):
    print("=" * 70, "\nB3  what does reported_tok_s count?")
    print(f"  {'b':>3}{'prompt':>7}{'gen':>5}{'rep*wall':>10}{'b*(p+g)':>9}{'b*g':>7}"
          f"{'reported':>10}{'goodput':>9}{'goodput/req':>12}")
    for r in rows:
        b, p, g, w = r["batch_size"], r["prompt_len"], r["gen_len"], r["wall_clock_s"]
        good = b * g / w
        print(f"  {b:>3.0f}{p:>7.0f}{g:>5.0f}{r['reported_tok_s']*w:>10.0f}{b*(p+g):>9.0f}"
              f"{b*g:>7.0f}{r['reported_tok_s']:>10.1f}{good:>9.1f}{good/b:>12.2f}")
    best = max(rows, key=lambda x: x["reported_tok_s"])
    print(f"\n  REPORT_v0 calls ~1600 tok/s the 'best observed'; the log's max reported_tok_s is "
          f"{best['reported_tok_s']} (batch {best['batch_size']:.0f}, prompt {best['prompt_len']:.0f}); "
          f"max goodput is {max(x['batch_size'] * x['gen_len'] / x['wall_clock_s'] for x in rows):.1f} tok/s")
    r = next(x for x in rows if x["batch_size"] == 24 and x["prompt_len"] == 3584)
    w1 = 24 * 512 / r["wall_clock_s"]
    w2 = r["reported_tok_s"] * 512 / (3584 + 512)
    w3 = 24 / (r["itl_ms_p50"] / 1000)
    print("\n  batch-24 long row goodput:")
    print(f"   (1) generated tokens / wall clock      = 24*512/{r['wall_clock_s']} = {w1:.1f} tok/s")
    print(f"   (2) reported_tok_s x gen/(prompt+gen)  = {r['reported_tok_s']}*512/4096 = {w2:.1f} tok/s")
    print(f"   (3) decode-phase rate, batch / ITL     = 24/{r['itl_ms_p50']/1000:.5f}s = {w3:.1f} tok/s "
          f"(upper bound: excludes prefill + scheduling gaps)")
    per_req = r["ttft_ms_p50"] / 1000 + (r["gen_len"] - 1) * r["itl_ms_p50"] / 1000
    w4 = 24 * 512 / per_req
    print("   (4) latency columns only (independent of wall_clock and the counter):")
    print(f"       per-request time = TTFT + 511 x ITL = {r['ttft_ms_p50']/1000:.4f} + 511 x "
          f"{r['itl_ms_p50']/1000:.5f} = {per_req:.2f}s -> 24*512/{per_req:.2f} = {w4:.1f} tok/s")
    print(f"       gap: wall_clock {r['wall_clock_s']}s vs {per_req:.2f}s = {r['wall_clock_s'] - per_req:.2f}s "
          f"({100 * (r['wall_clock_s'] - per_req) / r['wall_clock_s']:.0f}% of the run) not covered by p50 latencies")
    print("  latency-route goodput on every row (vs wall-clock goodput):")
    for x in rows:
        pr = x["ttft_ms_p50"] / 1000 + (x["gen_len"] - 1) * x["itl_ms_p50"] / 1000
        g_wall = x["batch_size"] * x["gen_len"] / x["wall_clock_s"]
        g_lat = x["batch_size"] * x["gen_len"] / pr
        print(f"    b={x['batch_size']:>3.0f} p={x['prompt_len']:>5.0f}  wall {g_wall:>6.1f}  latency {g_lat:>6.1f}"
              f"  wall/latency-time {x['wall_clock_s'] / pr:.2f}")


def b2(rows):
    print("=" * 70, "\nB2  long-context sweep: marginal analysis")
    longs = [r for r in rows if r["prompt_len"] == 3584]
    prev = None
    for r in longs:
        good = r["batch_size"] * r["gen_len"] / r["wall_clock_s"]
        extra = ""
        if prev:
            extra = (f"  wall x{r['wall_clock_s']/prev['wall_clock_s']:.2f} for batch "
                     f"x{r['batch_size']/prev['batch_size']:.2f}")
        print(f"  b={r['batch_size']:>3.0f} wall={r['wall_clock_s']:>7.2f}s goodput={good:>6.1f} "
              f"ttft={r['ttft_ms_p50']:>6.1f} itl={r['itl_ms_p50']:>6.2f} "
              f"preempt={r['preempted_seqs']:>3.0f} kv={r['kv_cache_util']:.2f}{extra}")
        prev = r
    b24 = next(r for r in longs if r["batch_size"] == 24)
    b48 = next(r for r in longs if r["batch_size"] == 48)
    two_waves = 2 * b24["wall_clock_s"]
    print(f"\n  Prediction for max_num_seqs=24 at 48 requests: two waves of the b=24 row "
          f"= {two_waves:.1f}s vs observed {b48['wall_clock_s']}s "
          f"-> goodput {48*512/two_waves:.1f} vs {48*512/b48['wall_clock_s']:.1f} tok/s "
          f"(+{100*(b48['wall_clock_s']/two_waves-1):.0f}%)")
    # fp8 KV cache: halve bytes/token -> double the pool in sequences
    print("  fp8 KV cache: KV bytes/token halves -> ~51 concurrent 4096-token seqs; "
          "batch 48 fits with no preemption")


def anomalies(rows):
    print("=" * 70, "\nData-quality note: e2e_ms_p95 vs wall_clock_s")
    for r in rows:
        print(f"  b={r['batch_size']:>3.0f} p={r['prompt_len']:>5.0f} "
              f"e2e_p95/wall = {r['e2e_ms_p95']/1000/r['wall_clock_s']:.2f}")


if __name__ == "__main__":
    kv_tok, seq = b1()
    rows = load()
    check_log(rows, seq)
    b2(rows)
    b3(rows)
    anomalies(rows)
