# AI usage

Tool: Claude Code (Claude Opus), used as a pair-programmer in the terminal.

## Where AI did the work

- **Scripts:** all scripts in `partA/scripts/`, `partB/capacity.py` and `tests/` were written by Claude and run in my terminal session; every number in the write-ups is printed by one of them and regenerates via `./run_all.sh`.
- **Suspicion list for `fertility.py`** came out of a first read-through with Claude; every item was then tested with a one-change ablation before it went in the report.
- **First drafts** of `partA/README.md`, `partA/memo.md`, `partB/answers.md`, `partC/memo.md`.
- **Part C** arithmetic (FLOPs, reviewer throughput) was proposed by Claude; the assumptions are listed explicitly in the memo so they can be challenged.

## Where AI was wrong or misleading (caught and fixed — see NOTEBOOK steps 4, 11, 14, 15, 18–21)

- Claimed "~4 of 10 sample lines share a topic" — wrong on re-reading (5, with only line 3 aligned).
- Wrote "romanised Hindi tokenizes near English cost" in the memo with **no measurement** behind it. Removed; kept only as an unmeasured caveat. This is exactly the "confident claim without evidence" the brief warns about.
- Arithmetic slip: said the GiB reading predicts 3/19 preemptions; it is 4/20.
- Said bench rows matched "to <0.01%"; one row is 0.024%.
- Proposed an NFD experiment to show NFC is useful; it showed nothing, because the Devanagari nukta stays decomposed under NFC (dead end, NOTEBOOK step 4).
- Invented minute-level timestamps for the first notebook draft; replaced with step numbers because the times weren't real.
- Initial expectation (mine and the AI's) that lowercasing would _reduce_ English tokens was wrong — measured +3.5% on FLORES.
- The AI's guess that romanised Hindi costs "about the same as English" was wrong once measured: ~1.9x English (Dakshina, NOTEBOOK step 14). It had already been removed as unmeasured; the measurement shows why that rule matters.
- The README named `ISRO` and `Quarterly Review` as the words lowercasing splits; a token-level printout showed the real ones are `NASA`, `GPU` and `Thursday` (NOTEBOOK step 18). A plausible explanation written without looking at the tokens.
- Part C argued the rewriter "≈ doubles latency"; a ≤1B model decodes much faster than 4B, so that was wrong. The real cost is time-to-first-visible-token (0.07 s → ~52 s), now computed from the Part B log (step 21).
- Several unmeasured sentences ("a Devanagari letter is often 2–4 code points", "F3 grows with length variance", "GPT-2 saw almost no Devanagari") were replaced by measurements: 1.54 code points per grapheme; F3 moves the FLORES ratio ≤ 0.3%; GPT-2 at 1.68 bytes/token on Hindi (step 19–20).
- Part C assumed ~800 tokens per Indic reply (AI estimate); after measuring all six Part C languages it is ~1,200. Arithmetic corrected (NOTEBOOK step 15); conclusion unchanged.

## What was verified, and how

These checks were executed through Claude Code in my own terminal session, at my request; the outputs are in
`partA/results/`, `partB/capacity_output.txt` and NOTEBOOK.md.

- **Reproducibility from scratch:** fresh `git clone` of the submitted repo → new venv from `requirements.txt` →
  `./run_all.sh` → exit 0 and `git diff` empty, i.e. every committed result file regenerates byte-identically (NOTEBOOK step 12).
- **v0 reproduction:** the original `fertility.py` gives exactly REPORT_v0's 1.27 / 7.45 / 5.89x in our environment.
- **Ablation harness is faithful:** `audit_v0.py` asserts that its default settings equal the original `analyze()` before any flaw is flipped.
- **Each claimed flaw moves the numbers; the "harmless" one doesn't:** F1–F3 rows differ from V0; the NFC-off row is identical.
- **Part B model vs log:** predicted KV utilisation (0.16/0.31/0.62/0.93) and preemptions (7, 23) match the log exactly;
  `reported_tok_s × wall_clock_s = batch × (prompt + gen)` on all 13 rows.
- **Adding Bengali/Marathi changed no earlier number** (diff of result files had zero removed lines).
- **Unit tests** (`tests/test_core.py`, 11 tests): v0 reproduction, ablation harness == v0, F1/F2/H1 facts, premium = ratio of totals, KV arithmetic, `reported_tok_s` identity and preemption = batch − 25 on every log row.
- **Tokenizer versions pinned** (HF commit SHAs in `fertility_v1.py`) so the numbers can't drift if a repo is updated.
- **Romanised data sanity:** Dakshina roman file is 100% Latin letters; native and roman files are line-aligned (5,000 pairs).
- **Arithmetic re-checked independently** of the scripts with one-line Python calculations (KV bytes, capacity, Part C FLOPs).
- **Licenses** checked against each project's GitHub README: FLORES-200 "CC-BY-SA 4.0" (facebookresearch/flores), Dakshina "CC BY-SA 4.0" (google-research-datasets/dakshina). The first README draft stated the FLORES license from memory; it was checked afterwards.

Not verified: anything about FLM-4B's real tokenizer (we only have proxies), and the Part C throughput/FLOP figures, which are estimates, not measurements.

## In my own words

- **What I understand well:** a token is a small unit of text that an LLM processes, and the cost of a request
  depends on how many tokens it becomes. Lowercasing is a bug here because it changes the text we measure:
  users send cased text, and the tokenizer treats `NASA` (1 token) and `nasa` (2 tokens) differently.
  Tokens are what we count, but the real question is what we divide them by.
  The problem is that a single word doesn't carry the same amount of meaning across languages. For example, the same 1,012 sentences contain 21,901 words in English but only 14,930 in Malayalam, because Malayalam combines more meaning into a single word.
  So, instead of comparing words, we compare the same number of sentences with the same meaning. That gives us a much fairer comparison across languages.
- **What I'm less sure about (still studying):** Part B's KV-cache arithmetic and the goodput gap(200.9 vs 247.8 tok/s), and the reasoning in Part C. I am working through these before the defense.
