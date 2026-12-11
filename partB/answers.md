# Part B — Capacity reconciliation

Every number here is printed by `.venv/bin/python partB/capacity.py` (saved: `capacity_output.txt`).

## B1. KV cache from the spec

**(a) KV-cache bytes per token**

Each layer stores one K and one V vector per KV head (GQA: 8 KV heads, not the 24 query heads):

```
2 (K and V) × 28 layers × 8 KV heads × 128 head_dim × 2 bytes (fp16) = 114,688 B = 112 KiB per token
```

**(b) Max concurrent 4096-token sequences**

```
one sequence     = 114,688 × 4096                  = 469,762,048 B (448 MiB ≈ 0.470 GB)
memory budget    = 24 GB × 0.92                    = 22.08 GB
weights          = 4.2e9 params × 2 B              =  8.40 GB
runtime overhead                                    =  1.60 GB
KV pool          = 22.08 − 8.40 − 1.60              = 12.08 GB
max sequences    = 12.08e9 / 469.76e6               = 25.7  → 25 full sequences
```

Unit choice: if "24 GB" is read as 24 GiB the same arithmetic gives 28.9. The log decides between them (below): the decimal reading matches exactly, so 25 is the answer.

**Check against the log — all 13 rows.** A request's peak KV footprint is `(prompt_len + gen_len)` tokens
× 114,688 B; only whole sequences are resident. So predicted util = min(b, ⌊fit⌋) / fit and predicted
preemptions = max(0, b − ⌊fit⌋), where fit = 12.08e9 / (114,688 × (p + g)).

| batch | p + g | sequences that fit | predicted util | log `kv_cache_util` | predicted preempted | log `preempted_seqs` |
|---|---|---|---|---|---|---|
| 1 | 768 | 137.1 | 0.007 | 0.01 | 0 | 0 |
| 2 | 768 | 137.1 | 0.015 | 0.01 | 0 | 0 |
| 4 | 768 | 137.1 | 0.029 | 0.03 | 0 | 0 |
| 8 | 768 | 137.1 | 0.058 | 0.06 | 0 | 0 |
| 16 | 768 | 137.1 | 0.117 | 0.12 | 0 | 0 |
| 32 | 768 | 137.1 | 0.233 | 0.23 | 0 | 0 |
| 64 | 768 | 137.1 | 0.467 | 0.47 | 0 | 0 |
| 4 | 4096 | 25.7 | 0.156 | 0.16 | 0 | 0 |
| 8 | 4096 | 25.7 | 0.311 | 0.31 | 0 | 0 |
| 16 | 4096 | 25.7 | 0.622 | 0.62 | 0 | 0 |
| 24 | 4096 | 25.7 | 0.933 | 0.93 | 0 | 0 |
| 32 | 4096 | 25.7 | 0.972 | 0.97 | 7 | **7** |
| 48 | 4096 | 25.7 | 0.972 | 0.97 | 23 | **23** |

Max |predicted − logged| util over all 13 rows = **0.005**, i.e. within the log's 2-decimal rounding; preemptions match on
every row (also asserted in `tests/test_core.py`). Util tops out at 0.97, not 1.00, because only 25 whole 4096-token
sequences fit in a 25.7-sequence pool (25/25.7 = 0.972). The GiB reading (28.9 seqs) would predict util 0.83 at b=24 and
4 / 20 preemptions, which the log contradicts.

## B2. The long-context anomaly

**Observation.** Naively, more batch means more throughput. In the 3584-prompt sweep, goodput
(generated tokens/s) rises 70.7 → 112.8 → 163.9 → **200.9** (b = 4…24), then **falls** to 173.0 (b=32)
and 162.3 (b=48), even though the GPU is given more work. Even the harness's own counter falls: 1607 → 1384 → 1299.

**Mechanism (rows b=24, 32, 48).** The KV pool holds 25 sequences (B1). At b=24, `kv_cache_util`
= 0.93 and `preempted_seqs` = 0: everything fits. At b=32 and b=48, util is pinned at 0.97 and
exactly b − 25 sequences are preempted (7, 23). Preempted sequences lose their KV blocks and must
be recomputed (or swapped) and re-queued. The signature in the other columns:
- `itl_ms_p50` stops growing (96.07 → 101.79 → 100.0): the running batch can't exceed ~25, so per-step decode cost plateaus.
- `ttft_ms_p50` jumps (500 → 637 → 955) and `wall_clock_s` grows faster than batch: ×1.55 for ×1.33 batch (24→32), ×1.60 for ×1.50 (32→48). Below the limit it was ×1.22–1.38 for ×1.5–2.
- The extra requests don't add parallelism; they queue behind the limit, and evictions add recomputation work on top.
- Independent check from the latency columns (B3): wall time ÷ the time p50 latencies predict is 1.23 at b=24 but **1.80 at b=32 and 2.91 at b=48** — the run takes far longer than a typical running request does, exactly what queueing and recomputation of preempted requests would produce.

**Proposed change and predicted effect.** Cap admission at the memory limit: `max_num_seqs = 24`
(vLLM-style), so excess requests wait in the queue instead of being admitted and evicted. Prediction
for the 48-request run: two clean waves at the b=24 row's cost, 2 × 61.16 = **122.3 s** vs 151.41 s
observed → goodput **200.9 vs 162.3 tok/s (+24%)**, 0 preemptions. (The b=24 row's 200.9 tok/s is the
best goodput this config can achieve at this length.)
Alternative with more upside: **fp8 KV cache** halves bytes/token (57,344 B) → ~51 concurrent
4096-token sequences, so b=48 fits with no preemption; cost is a small, to-be-measured accuracy risk.

## B3. The misread column

**`reported_tok_s` counts prompt + generated tokens**, not generated tokens. Proof, on every row:
`reported_tok_s × wall_clock_s = batch × (prompt_len + gen_len)` (e.g. b=24 long: 1607.4 × 61.16 =
98,309 ≈ 24 × 4096 = 98,304; all 13 rows match to <0.03%, i.e. rounding of the logged values; see the `rep*wall` vs `b*(p+g)` columns).

Both REPORT_v0 conclusions come from this:
1. *"Long prompts give better throughput"* — long rows read 3584 prompt tokens per 512 generated, so
   the counter is inflated 8× (4096/512) vs 3× (768/256) for short rows. In goodput, b=16 short =
   **294.5** tok/s vs b=16 long = **163.9** tok/s: long prompts are ~44% *worse*.
2. *"Batch 48 → ~3200 tok/s"* — takes the inflated 1607 peak and scales linearly with batch, ignoring that
   memory caps concurrency at 25 (B1). Observed at b=48: 1298.5 (counter), 162.3 (goodput).
   Even the input is wrong: "~1600 tok/s per L4 (best observed)" is not the best observed — the log's
   max `reported_tok_s` is **2267.3** (b=64, short prompts), and the best *goodput* is 755.7 tok/s at that same row.

**Honest goodput of the batch-24 long-prompt row: 200.9 tok/s.**
1. **Workload ÷ wall clock:** 24 × 512 generated tokens / 61.16 s = **200.9 tok/s**. (The counter route,
   1607.4 × 512/4096 = 200.9, is the same measurement rearranged — the counter *is* tokens ÷ wall clock —
   so it confirms the counter's definition, not the number.)
2. **Latency columns only** (uses neither `wall_clock_s` nor the counter): one request takes
   TTFT + 511 × ITL = 0.5005 + 511 × 0.09607 = 49.59 s → 24 × 512 / 49.59 = **247.8 tok/s**.

The two independent routes disagree by 23%, and the disagreement is informative. Across all rows
(`capacity.py`, "latency-route goodput"), wall time ÷ latency-predicted time is 0.98–1.12 for b ≤ 8, 1.12–1.25 for
b = 16–64 without preemption, and jumps to **1.80 (b=32) and 2.91 (b=48)** once preemption starts. p50 TTFT/ITL describe a
*typical running* request; they miss stragglers and time spent waiting or being recomputed. I report **200.9** as the
honest goodput because it is what the system delivered end-to-end; 247.8 is what a median request's latencies would
imply if every request ran in lockstep. Why 19% of the b=24 run (11.6 s) is invisible to the p50 latencies is not
explained by this log (hypothesis: prefill of 24 × 3584 tokens interleaved with decode, plus tail requests);
per-request timings would settle it.

**What the report should have said:** "On one L4, FLM-4B delivers ~200 generated tok/s at 4k context
(b=24) and ~750 at 768 context (b=64; the short sweep is not yet saturated). Concurrency at 4k
context is memory-bound at ~25 sequences; beyond that, throughput *drops*. Plan capacity in
generated tokens per GPU at the expected context length, and cap concurrency at the KV limit.
Long prompts cost more, not less — they consume prefill compute and KV memory."

## B4. Counter to confirm the mechanism

Pull the scheduler's **preemption counter** (in vLLM: `vllm:num_preemptions_total`, read with
`vllm:num_requests_running` and `vllm:gpu_cache_usage_perc`). If B2 is right, during the b=32
and b=48 runs the preemption counter should increase by at least 7 and 23 respectively (more if a
sequence is preempted repeatedly — `preempted_seqs` counts sequences preempted *at least once*),
`num_requests_running` should plateau at ~25 and never reach 32/48, and cache usage should sit at
~97%. In the b ≤ 24 runs the counter should stay at 0. A non-zero count at b=24, or running
requests above 25, would mean the bottleneck is something other than KV memory.

## Data-quality note (not part of the question)
In 12 of 13 rows `e2e_ms_p95` exceeds the run's `wall_clock_s` by 3–18%; since all requests are
submitted together, no request should take longer than the run. Likely the two are measured with
different clocks or start points (e.g. client-side e2e includes connection setup, while wall_clock
starts at first submission). It doesn't change any conclusion above (none use `e2e_ms_p95`), but I
would ask the harness owner before using that column for SLOs.
