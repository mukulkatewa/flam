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

### Open questions / next steps
- [ ] Get FLM-4B's real tokenizer and rerun `fertility_v1.py` — every absolute number in A3 is a proxy.
- [ ] Measure Bengali and Marathi (used in Part C but not in Part A).
- [ ] Measure romanised/code-mixed Hindi premium on a small real sample.
