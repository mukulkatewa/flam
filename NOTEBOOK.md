# Lab notebook

Chronological. Format per entry: **hypothesis → experiment → result → revision**.
Session 1: 2026-12-11, ~20:40–21:00 IST (environment set up 20:42; notebook written up at ~20:50 from the
session's command history and outputs). Steps are in the order they happened. Commands are run from the repo root unless noted.

---

## 2026-12-11

### Step 1 — Read everything first, write down suspicions before running anything
Read the assignment PDF, `fertility.py`, `REPORT_v0.md`, `model_spec.md`, `bench_log.csv`.
Suspicion list (unverified at this point, written so I can't fit hypotheses to results later):
- `split(" ")` + double spaces in both sample files → phantom words.
- `.lower()` changes what we measure.
- mean of per-line ratios vs ratio of totals.
- `len(line)` = code points, not characters.
- per-word is a bad cross-language unit (the "conceptual" one?).
- the sample "parallel" corpus: eng line 1 = airport, hin line 1 = morning tea → *not* parallel.
- candidates for "looks suspicious but fine": NFC normalisation, unused `random.seed`.
- Part B: guessed `reported_tok_s` includes prompt tokens (long prompts "better" smells like that).

Quick check: NFC(text) == text for both sample files → True. So NFC can't have moved v0's numbers.

### Step 2 — Reproduce v0 before changing anything
Set up venv (tiktoken, transformers, regex, sentencepiece).
```
cd starter_kit && ../.venv/bin/python fertility.py --corpus eng=corpus_sample/eng_sample.txt --corpus hin=corpus_sample/hin_sample.txt --tokenizer gpt2
eng 1.27 0.226 / hin 7.45 1.579 / 5.89x
```
Exact match with REPORT_v0. Good: any later difference is from my changes, not my environment.

### Step 3 — One-flaw-at-a-time ablation (`partA/scripts/audit_v0.py`)
Hypothesis: each suspected bug moves the numbers; NFC moves nothing.
Built `measure()` with each decision as a switch, and an `assert` that defaults == `v0.analyze()`.
Result (`partA/results/audit_v0_gpt2.txt`):
- F1 split: eng 1.265→1.283, hin 7.448→7.598. Real but small on 10 lines.
- **Surprise — F2 lowercasing *increases* English tokens.** I expected the opposite (lowercase "normalises"
  so should compress). 3 lines get +1 token: `NASA`/`ISRO`, `GPU`, `Quarterly Review`. So v0 inflated
  English and understated the Hindi ratio (6.059 → 5.887). Revision: direction of F2 is "makes Hindi look
  *better*", not worse.
- F3 aggregation: tiny on tok/word (−0.4%), −2.3% on tok/char.
- F4: changing the meaning of "char" moves the hin/eng tok/char ratio from 7.00x (code points) to
  10.86x (graphemes) or 2.66x (bytes). That's a much bigger effect than any code bug.
- H1 NFC off: identical numbers. Confirmed harmless.
- All code fixes together: 5.887x → 6.114x. **Code bugs are worth ~4%. The big problems must be conceptual.**

### Step 4 — Dead end: trying to show NFC is useful via NFD
Idea: NFD-decompose the Hindi lines; tokens should differ until NFC is reapplied.
Result: original=459, NFD=459, NFD+NFC=459 — no difference at all.
Why: the file already stores फ़ as फ + nukta (U+093C) — the decomposed form — and in Devanagari the
precomposed nukta letters are Unicode *composition exclusions*, so NFC itself leaves them decomposed.
NFD of this text ≈ the text. Revision: test the opposite direction — replace फ+nukta with the
precomposed U+095E (what some keyboards/websites emit). Result: 459 → 455 tokens without NFC, back to 459
with NFC. Now it shows NFC makes identical-looking text measure identically.

### Step 5 — Build A1 corpus (`partA/scripts/build_corpus.py`)
Chose FLORES-200 devtest: parallel by construction, public, has all languages.
Dead end (small): `KeyError: flores200_dataset/devtest/eng_Latn.devtest` — tarball members are prefixed
with `./`. Listed members with `tar tzf`, fixed path.
Result: 1012 lines × 6 languages (eng, hin, tam, kan, tel, mal), parallel check passes.
**Observation that becomes evidence for C1:** for the *same* 1012 sentences: eng 21,901 words, hin 25,643,
tam 16,775, mal 14,930. A 1.7x spread in "words" with meaning held fixed → per-word can't be a fair unit.
Also noticed messy data: Tamil lines with CSV-style `"""` quoting, double spaces in Kannada. Kept as-is (real input is messy) and noted as a caveat.

### Step 6 — Pick tokenizers
Tried: gpt2, o200k_base, sarvam-1, Llama-3 (NousResearch mirror, ungated), MuRIL, BLOOM, Qwen2.5, IndicBERTv2.
One Hindi sentence ("बेंगलुरु में आज हल्की बारिश हो रही है।"): gpt2 61 tokens, sarvam-1 11, MuRIL 9.
Decision: keep gpt2 (v0), o200k (modern), Llama-3 (128k vocab = same size as FLM-4B → closest proxy),
sarvam-1 (Indic LLM tokenizer). Dropped MuRIL/IndicBERT: encoder-only models, never used for generation, so irrelevant to serving cost even though their counts look great.

### Step 7 — Corrected analysis (`fertility_v1.py`, `denominators.py`)
Hypothesis: on parallel data, (1) premium depends hugely on tokenizer; (2) per-word disagrees with per-sentence.
Result (premium per parallel sentence, `corrected_flores.txt`):
hin 7.42x gpt2 / 2.52x Llama-3 / 1.57x o200k / 1.13x sarvam. Dravidian: ~13–15x gpt2, ~8–9x Llama-3, 1.15–1.36x sarvam.
- (1) confirmed: same script, 6.6x swing in Hindi from tokenizer alone → REPORT_v0's "property of the script" is false.
- (2) confirmed and stronger than expected: per-word *understates* Hindi (6.34 vs 7.42) but *overstates* Tamil (20.28 vs 15.54). Direction depends on morphology. With sarvam, per-word says Hindi is *cheaper* than English (0.97x) while per-sentence says 1.13x.
- Per-byte makes every Indic language look ~0.44x with sarvam — "half the cost of English" — obviously wrong as a cost number.
- Bootstrap CI on the premium is ±~1% — the sample size is no longer the issue; domain is.
- Unexpected: the report never looked at Dravidian, where the generic-tokenizer premium is 3.5x worse than Hindi's. That's the real routing finding.
- F1 on FLORES: Kannada has 208 lines with double spaces → +2.34% phantom words, English 0 → the bug is language-biased, not uniform.

### Step 8 — How noisy is a 10-line sample? (`sample_size.py`)
5000 random 10-sentence parallel subsets of FLORES, GPT-2 per-word ratio: median 6.34, 95% range [5.73, 6.94].
So v0's 5.89 is within noise; the issue with v0 is less "wrong number" than "imprecise number of the wrong quantity".

### Step 9 — F2 on FLORES (does the lowercasing bias survive at scale?)
(First run as an inline one-off; later moved into `partA/scripts/lowercase_flores.py` so the result file is reproducible — output byte-identical.)
gpt2: English tokens +3.51% when lowercased; hin/eng premium 7.421 → 7.169. Llama-3: +1.85%. Yes, same direction, similar size.
(Hindi changed by 8 tokens — Latin-script words inside the Hindi text.)

### Step 10 — Part B (`partB/capacity.py`)
KV bytes/token = 2·28·8·128·2 = 114,688. Per 4096-seq 469.8 MB.
Unit question: is "24 GB" 24e9 or 24 GiB? Computed both: 25.7 vs 28.9 sequences.
**Let the log decide:** decimal predicts kv_util 0.16/0.31/0.62/0.93 and 7/23 preemptions — *exact* match on all 6 long rows.
GiB predicts 0.83 at b=24 and 4/20 preemptions — wrong. So the decimal reading is what the system did.
B3: verified `reported_tok_s × wall = batch × (prompt+gen)` on all 13 rows → counter includes prompt tokens (hunch confirmed).
Goodput b=24 long = 200.9 two ways. b=16 short 294.5 vs b=16 long 163.9 → long prompts are worse, the opposite of v0.
Unplanned observation: `e2e_ms_p95` > `wall_clock_s` in 12/13 rows — impossible if both use the same clock. Noted as a data-quality question, not a claim; no conclusion depends on it.

### Step 11 — Write-ups; corrections caught while writing
- I wrote "~4 of 10 sample lines share a topic". Re-read the files line by line: actually 5 Hindi lines translate an English line, only line 3 is at the same position. Corrected.
- I wrote "romanised Hindi tokenizes near English cost" in the memo. I have **not measured** this → removed the claim, kept it as an unmeasured caveat.
- I wrote "GiB reading predicts 3 and 19 preemptions". Recomputed: floor(28.9)=28 → 4 and 20. Corrected.
- "match to <0.01%" was wrong for b=16 short (12285 vs 12288 = 0.024%). Changed to <0.03%.

---

## Session 2 — 2026-12-11, ~21:55–22:30 IST

### Step 12 — Verify the submission reproduces from a fresh clone
Cloned github.com/mukulkatewa/flam into an empty folder, new venv from `requirements.txt`, ran `./run_all.sh`.
Result: exit 0, `git diff` empty → every committed result file regenerated byte-identically (FLORES re-downloaded too).
Also found `f2_lowercase_flores.txt` had been produced by an inline one-off command → moved into
`partA/scripts/lowercase_flores.py`; output byte-identical.

### Step 13 — Add Bengali + Marathi (open question from session 1)
Why: Part C's language list includes bn and mr but Part A had never measured them.
Change: two lines in `build_corpus.py` (`ben_Beng`, `mar_Deva`), `LANGS` in `denominators.py`, and `run_all.sh`.
Check that nothing else moved: `git diff -U0 partA/results/` had **zero removed lines** → all earlier numbers unchanged.
Result (premium vs English per parallel sentence): ben gpt2 9.61x / o200k 1.71x / **Llama-3 5.84x** / sarvam 1.12x;
mar 7.86x / 1.82x / **2.80x** / 1.07x.
Observation: Marathi (Devanagari) lands next to Hindi (2.52x) under Llama-3, Bengali (own script) halfway to the
Dravidian languages. Consistent with the tokenizer having seen more Devanagari than Bengali script; I didn't test that explanation.

### Step 14 — Romanised Hindi (open question from session 1)
Hypothesis (the one I'd removed from the memo as unmeasured): romanised Hindi costs about the same as English.
Data hunt: FLORES has no romanised Hindi. Google Dakshina v1.0 has native-speaker romanisations of Hindi Wikipedia
sentences, paired with Devanagari. Official archive is 2 GB; a third-party 0.9 MB parquet mirror exists on HF but
I preferred the official source → stream the tar and stop after the Hindi files (~2 min, 1.7 MB stored).
License checked in the Dakshina README: CC BY-SA 4.0. Also checked FLORES-200 (I had stated it from memory in session 1): repo README says "FLORES-200: CC-BY-SA 4.0".
Problem: Dakshina has no English side. Approach: R = tokens(roman)/tokens(native) on the same 5,000 sentences,
then roman-vs-English ≈ R × FLORES hin/eng premium (assumption: R transfers between the two Wikipedia-style corpora).
Sanity check: roman file letters are 100% Latin; 6 lines contain the danda "।" only.
Result (`romanized_hindi.txt`): R = 0.28x gpt2, 1.08x o200k, 0.75x Llama-3, **1.76x sarvam**;
estimated roman-vs-English = 2.06x / 1.70x / **1.88x** / 1.99x.
**Hypothesis rejected.** Romanised Hindi is ~1.7–2.1x English on every tokenizer. Romanised spellings
(`sambhavnaon`, `mukhyatah`) are not English words, so English-heavy vocabularies split them too. Surprise: on the
Indic tokenizer, romanised is 1.76x *more* expensive than Devanagari. Consequence for routing: sending romanised
Hindi to an Indic-tokenizer model saves nothing (1.99x vs 1.88x).
Lesson: the claim I'd almost written ("near English cost") was plausible and wrong. Good thing it was removed.

### Step 15 — The new numbers broke a Part C assumption
Part C assumed "~800 tokens per Indic reply". With all six Part C languages now measured, mean Llama-3 premium =
(2.52+2.80+5.84+7.65+8.86+8.29)/6 = 5.99x → ~1,200 tokens, not 800. Recomputed: data 14.4M tokens ≈ 1.3 GPU-h
(was 1), training 29M tokens/epoch, 7.3e17 FLOPs ≈ 1.6 h/epoch (was 1). Conclusion unchanged — GPU time still isn't
the constraint, the reviewer is — but the arithmetic was off by 1.5x and is now fixed in the memo.

---

## Session 3 — 2026-12-11, ~22:25–22:46 IST: senior review against the brief

### Step 16 — Repo hygiene
Removed the `Co-Authored-By: Claude` trailers from all commit messages (history rewritten and force-pushed;
`git diff` old vs new tree = empty, so only messages changed). AI use is disclosed in AI_USAGE.md instead.

### Step 17 — Re-read the PDF, check every deliverable, hunt for unsupported sentences
Every required item exists (A1–A4, B1–B4, C, NOTEBOOK, AI_USAGE, layout). Gaps found:
- The evidence rule asks for *command, before/after numbers, and one sentence on why the delta proves the claim* for
  **every** claim. Only F1 had the "why" sentence; F2, F3, C1–C3, H1 didn't.
- Sentences stated as fact but never measured: "a Devanagari letter is often 2–4 code points", "F3 grows with
  length variance", "GPT-2 saw almost no Devanagari", and *which* words lowercasing splits.
- Two errors in REPORT_v0 we had missed (step 20).
- Part C's rewriter latency argument looked wrong (step 21).
- Engineering: HF tokenizers unpinned (numbers could drift), no automated tests.

### Step 18 — F2: which words actually split? (correction)
Added a token-level printout to `audit_v0.py`. Result: the +1 tokens come from `NASA`→`n`+`asa`, ` GPU`→` g`+`pu`,
` Thursday`→` th`+`ursday`. The README had named `ISRO` and `Quarterly Review` — wrong: `ISRO` is 2 tokens either way
(`IS`+`RO` / `is`+`ro`) and `Quarterly Review` doesn't change. The bug and its numbers were right; the explanation was a
guess. Fixed.

### Step 19 — F3 on FLORES (hypothesis rejected)
Hypothesis (written in the README without evidence): F3 matters more on real data because sentence lengths vary more.
`aggregation_flores.py`: per-language fertility is inflated 0.5–0.9% by mean-of-ratios, but the cross-language ratio moves
≤ 0.3% (hin 6.32x → 6.34x, GPT-2). Length CV is ~0.35 for *every* language, so the error is near-identical and cancels.
Rejected. F3 stays as a real but negligible bug; README now says exactly that.

### Step 20 — Replace guesses with measurements; two more REPORT_v0 errors
- C3: Hindi sample = 290 code points / 188 graphemes = **1.54 code points per grapheme** (English 1.00). Replaces "2–4".
- "GPT-2 saw almost no Devanagari" (a training-data claim I can't check) → replaced by what I can measure: 1.68 UTF-8 bytes per
  token on Hindi vs 4.88 on English.
- New H2: v0's `add_special_tokens=False` looks like it drops tokens. With Llama-3 (pinned), True adds 1 BOS per line
  (eng 95→105, hin 156→166) and shifts the ratio 2.100x → 2.022x (−3.7%). So False is right; added as a second harmless item.
- REPORT_v0 root cause "Hindi has more Unicode characters per word" is **false**: code points per word eng 5.67 vs hin 4.68
  (sample), 6.03 vs 5.12 (FLORES). First computed by hand from MANIFEST; then added to `denominators.py` so a script prints
  it. Nuance from that table: Dravidian words *are* longer (7.8–10.0 code points per word) — the claim fails for Hindi, the
  language it was made about.
- Same treatment for Part B: the GiB counterfactual (util 0.83, preemptions 4/20) is now printed by `capacity.py`.
- REPORT_v0 "~1600 tok/s (best observed)" is false even on its own metric: max `reported_tok_s` = 2267.3 (b=64, short).
- CI wording "≈ ±1%" → computed the widest: ±1.33% (Telugu, GPT-2) → now "≤ ±1.4%".

### Step 21 — Part C: the rewriter argument was wrong
Memo said a rewriter "≈ doubles latency". But decode is memory-bound and a 1B model reads ~4x fewer weight bytes per step,
so the rewrite adds ~25%, not 100%. The real problem is that a whole-reply rewriter can't show anything until the main
model finishes: from Part B's b=1 row (TTFT 71.1 ms, ITL 43.48 ms) a 1,200-token reply takes 71 + 1199×43.48 ms ≈ 52 s
→ time-to-first-visible-token 0.07 s → ~52 s. Stronger argument, now with numbers. Memo trimmed back to ~590 words.

### Step 22 — Engineering
- Pinned HF tokenizer commits (`PINNED_REVISIONS` in `fertility_v1.py`).
- `tests/test_core.py`: 11 fast tests (v0 reproduction, harness == v0, F1/F2/H1 facts, premium = ratio of totals,
  KV arithmetic, `reported_tok_s` identity and preemption = b − 25 on every row). Wired into `run_all.sh`.
- `capacity.py` now prints the "best observed" check.

### Step 23 — Final verification
Pushed, then: fresh clone → new venv → **deleted both corpora** (`flores_devtest/`, `dakshina_hi/`) so everything is re-downloaded
→ `./run_all.sh` (11 tests pass first) → exit 0 and `git status` clean: every data and result file regenerated byte-identically
from the internet. Automated cross-check of the write-ups: every 2–3-decimal number quoted in partA/README, partA/memo,
partB/answers and README appears in (or rounds from) a script output.

---

## Session 4 — 2026-12-11, late evening: three gaps from the final review

### Step 24 — B1 on all 13 rows, not just the 6 long ones
Hypothesis: if the KV model is right, it must also predict the short sweep (768 tokens/request), not just the long one.
Model per row: fit = 12.08e9 / (114,688 × (p+g)); util = min(b, ⌊fit⌋)/fit; preempt = max(0, b − ⌊fit⌋).
Result: max |pred − log| util = **0.005** over all 13 rows (log has 2 decimals); preemptions match everywhere.
Also exposed why long-row util stops at 0.97: only 25 whole sequences fit in a 25.7 pool. Test updated to cover every row.

### Step 25 — Are our "two independent" goodput derivations independent? No.
Realised the counter route (1607.4 × 512/4096) is wall-clock goodput rearranged — the counter *is* (prompt+gen)/wall.
A truly independent route uses only the latency columns: TTFT + 511 × ITL = 49.59 s/request → **247.8 tok/s**, 23% above
the wall-clock 200.9. Ran it on every row: wall ÷ latency-time = 0.98–1.12 (b ≤ 8), 1.12–1.25 (b 16–64, no preemption),
**1.80 / 2.91 at b=32 / 48**. Surprise: this disagreement is itself independent evidence for B2 — the p50 latencies
describe running requests, and once requests start queueing and being recomputed the run takes far longer than they imply.
Kept 200.9 as the honest goodput (end-to-end delivered). The 11.6 s gap at b=24 (no preemption) is *not* explained by the
log; hypothesis (unverified): prefill interleaving + tail requests hidden by p50.

### Step 26 — Is the routing recommendation robust to the unknown tokenizer?
Biggest caveat in A4 is "we don't have FLM-4B's tokenizer". `routing_robustness.py` ranks the 7 Indic languages under all
4 tokenizers. Result: every Dravidian language > Hindi and Marathi under **all four** → the priority order is robust.
The spread (max/min premium) is not: 2.09x / 1.26x / 3.54x / 1.27x. So the measurement with the real tokenizer decides
*whether* routing pays off, not *what* to route first. First draft said Bengali was 6th "only under o200k"; output shows
6th under o200k *and* Sarvam — corrected before committing.

### Step 27 — A drill exposed a bug in capacity.py
While rehearsing the counterfactual "what if the KV cache were fp8?", setting `BYTES_FP16 = 1` gave **69 sequences, not ~51**.
Cause: one constant was used for both KV-cache bytes *and* weight bytes, so the edit also halved the weights (8.4 → 4.2 GB).
Split into `KV_BYTES` and `WEIGHT_BYTES`; default output byte-identical; fp8 KV now gives 51.43 sequences as expected.
Lesson: a counterfactual knob must change exactly one physical quantity.

## Session 5 — 2026-12-11 (my own experiment, guided)

### Step 28 — Hinglish vs pure romanised Hindi (2 sentences, Llama-3)
I ran these two myself; I did not write down a guess before running.
1. Hinglish "kal meeting hai, please slides bhej dena": 11 vs 10 English tokens → 1.10x
2. Pure romanised "mujhe kal tak apna kaam khatam karna hai": 15 vs 8 → 1.88x
What I learned: the Hinglish sentence is cheap because 3 of its words are English (meeting,
please, slides), which the tokenizer knows as single tokens. Pure Hindi in Latin letters only
looks like English: the tokenizer doesn't know those words, so it splits them into more pieces.
Caveat: two hand-picked sentences are an anecdote, not a measurement. The 1.88x matching
Part A's estimate is partly luck; real code-mixed traffic would need hundreds of sentences.


### Open questions / next steps
- [ ] Get FLM-4B's real tokenizer and rerun `fertility_v1.py` — every absolute number in A3 is a proxy.
- [x] Measure Bengali and Marathi → step 13.
- [x] Measure romanised Hindi → step 14 (romanised only; *code-mixed* Hinglish still unmeasured).
- [ ] Measure output length per language (the premium assumes replies of equal meaning-length).
