# Part A — Tokenizer audit

All commands are run from the repo root after `pip install -r requirements.txt`.
Every number below is printed by a script in `partA/scripts/` and saved in `partA/results/`.

---

## A1. Eval corpus

**Command:** `.venv/bin/python partA/scripts/build_corpus.py`
(downloads the public FLORES-200 tarball, extracts the devtest split, NFC-normalises, writes
`partA/data/flores_devtest/{lang}.txt` and `MANIFEST.json` with sha256 per file).

| | |
|---|---|
| Source | FLORES-200 (NLLB team), `devtest` split, <https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz> |
| Languages | eng_Latn, hin_Deva, **tam_Taml, kan_Knda, tel_Telu, mal_Mlym** (4 Dravidian), ben_Beng, mar_Deva (added so every Part C language is measured) |
| Size | 1012 sentences per language, line-aligned (same sentence i in every file) |
| Volume | eng 21,901 words / 132 KB; hin 25,643 words / 337 KB; tam 16,775 / 422 KB; kan 16,100 / 375 KB; tel 16,938 / 354 KB; mal 14,930 / 412 KB; ben 19,506 / 349 KB; mar 19,046 / 356 KB (UTF-8) |
| Domain | English Wikinews / Wikijunior / Wikivoyage sentences, professionally translated |
| Preprocessing | `strip()` + Unicode NFC. **No** lowercasing, no punctuation removal, no whitespace collapsing — we measure text as a user would send it |
| Why this corpus | It is *parallel*: the meaning of line i is held constant across languages, so a token count ratio on it is a cost ratio for the same content. The v0 sample is not parallel (see A2-C2) |

**What this corpus cannot tell us.** FLORES is formal, encyclopaedic/news prose translated
*from English*; our traffic is conversational assistant chat, often code-mixed (Hinglish,
English technical terms inside Tamil sentences) and sometimes in romanised script, which FLORES
does not cover — we measured that separately on Dakshina (A3, romanised Hindi), but only for Hindi. Translationese can also be longer or more formal than native text. 1012
sentences gives tight confidence intervals on the *ratio* (≤ ±1.4%, paired bootstrap in
`corrected_flores.txt`) but that precision is about this domain only; the real-traffic premium
could differ by much more than the CI. It also says nothing about **output** length: a model
may answer a Tamil question with more or fewer sentences than an English one. Finally, we do
not have FLM-4B's own tokenizer; all absolute numbers are for open proxies (see A3). We also
noticed FLORES artefacts — stray CSV-style `"""` quotes in some Tamil lines, double spaces in
208 Kannada lines — which we kept, because real input is messy too, but they are a few-percent effect.

---

## A2. Audit of `fertility.py`

Method: `partA/scripts/audit_v0.py` re-implements v0's `analyze()` with every decision as a
switch, **asserts that the defaults reproduce v0 exactly** (eng 1.265, hin 7.448, 5.887x), then
flips one switch at a time. Output: `partA/results/audit_v0_gpt2.txt`.

```
$ .venv/bin/python partA/scripts/audit_v0.py
variant (one change vs v0)                      eng    hin    ratio   eng/c   hin/c    ratio
V0  baseline (reproduces REPORT_v0)           1.265  7.448   5.887x   0.226   1.579   6.998x
F1  split(' ') -> split()                     1.283  7.598   5.922x   0.226   1.579   6.998x
F2  no .lower()                               1.229  7.448   6.059x   0.220   1.579   7.192x
F3  ratio-of-sums aggregation                 1.253  7.403   5.908x   0.221   1.583   7.162x
F4a chars = grapheme clusters                 1.265  7.448   5.887x   0.226   2.450  10.857x
F4b chars = UTF-8 bytes                       1.265  7.448   5.887x   0.226   0.599   2.655x
H1  NFC off (expected: no change)             1.265  7.448   5.887x   0.226   1.579   6.998x
ALL F1+F2+F3 fixed                            1.231  7.525   6.114x   0.214   1.583   7.386x
```

Each claim below has: **Command** · **Before → after** · **Direction & magnitude** · **Why the delta proves it**.

### Code bugs

**F1 — `line.split(" ")` counts empty strings as words** (`fertility.py` line 62).
- Command: `audit_v0.py` (row F1, "F1 detail"); FLORES: `denominators.py` (F1 table).
- Before → after: eng tok/word 1.265 → 1.283, hin 7.448 → 7.598, ratio 5.887x → 5.922x. Affected lines: eng 7 (`books␣␣in`: 8 "words" vs 7), hin 10 (`किताबें␣␣अलमारी`: 6 vs 5).
- Direction & magnitude: fertility **understated** (eng −1.4%, hin −2.0%; ratio −0.6% on the sample). On FLORES the bias is language-dependent: eng 0 double-space lines, **kan 208 lines (+2.34% phantom words)**, tel +1.41%, tam +0.60% — so it understates Kannada's per-word fertility by ~2.3% while leaving English untouched.
- Why the delta proves it: token counts are identical in both rows; only the word count changes, and the changed lines are exactly the ones containing a double space.

**F2 — `.lower()` changes the text being measured** (line 60).
- Command: `audit_v0.py` (row F2, "F2 detail" shows the tokens); FLORES: `lowercase_flores.py`.
- Before → after (no lowercasing): eng tok/word 1.265 → 1.229, hin unchanged 7.448, ratio 5.887x → 6.059x. On FLORES (GPT-2) English tokens 27,994 → 27,044 when *not* lowercased; hin/eng premium 7.169x → 7.421x. Llama-3: English +1.85% when lowercased.
- Direction & magnitude: English cost **inflated** (+2.9% sample, +3.5% FLORES), Hindi untouched (Devanagari has no case) → the Hindi/English ratio is **understated by ~3%**.
- Why the delta proves it: the token-level diff shows exactly three words splitting when lowercased — `NASA`→`n`+`asa`, ` GPU`→` g`+`pu`, ` Thursday`→` th`+`ursday` — and no Hindi line changes; the cased form is what users send, so the cased count is the cost.

**F3 — mean of per-line ratios instead of ratio of totals** (lines 64–67).
- Command: `audit_v0.py` (row F3); FLORES: `aggregation_flores.py`.
- Before → after: sample ratio 5.887x → 5.908x (tok/word), 6.998x → 7.162x (tok/char). FLORES: per-language fertility drops 0.5–0.9% (e.g. eng 1.244 → 1.235), but the cross-language ratio moves ≤ 0.3% (hin 6.32x → 6.34x).
- Direction & magnitude: a real error in each language's absolute fertility (≤ 1%, over-weights short lines), but **negligible for the comparison** — it largely cancels because all languages have similar sentence-length spread (CV ≈ 0.35). I expected it to matter more on FLORES; it doesn't (NOTEBOOK step 19).
- Why the delta proves it: the only change is how the same per-line counts are combined; cost is a sum of tokens, so the ratio of totals is the cost-weighted quantity.

### Conceptual problems (the code does what it says; what it says is wrong)

**C1 — tokens per whitespace word is not a cross-language cost unit.**
- Command: `build_corpus.py` (MANIFEST word counts), `denominators.py`.
- Evidence: the *same* 1012 FLORES sentences contain eng 21,901 / hin 25,643 / tam 16,775 / mal 14,930 whitespace words — a 1.7x spread in the denominator with meaning held fixed (Hindi writes postpositions as separate words, `के लिए`; Dravidian languages agglutinate them).
- Before (per word) → after (per parallel sentence), GPT-2: hin 6.34x → 7.42x (**per-word understates by 15%**), tam 20.28x → 15.54x (**overstates by 31%**), mal 22.24x → 15.16x (overstates by 47%). With Sarvam-1, per-word says Hindi is *cheaper* than English (0.97x) while per sentence it is 1.13x.
- Why the delta proves it: tokens are identical in both columns; only the denominator changes, and the error flips sign with the language's morphology — so it is a bias of the unit, not noise.

**C2 — the v0 "parallel" corpus is not parallel, and is 10 lines.**
- Evidence (inspection): eng line 1 is about airport traffic, hin line 1 is "I like morning tea". 5 of 10 Hindi lines translate *some* English line (book bought yesterday, cricket, train on time, Mysuru next week, books in the cupboard) but only line 3 is at the same position; the other 5 on each side have no counterpart. So a ratio on this sample mixes content differences with tokenizer differences.
- Command (sample size): `sample_size.py` — 5000 random 10-sentence *parallel* subsets of FLORES.
- Result: GPT-2 per-word ratio 95% range **[5.73, 6.94]** around the full-corpus 6.34 — ±10% noise from sample size alone, before any content mismatch.
- Why it proves it: even with perfectly parallel content, 10 sentences cannot pin the ratio to better than ±10%, so v0's two-decimal "5.89x" is false precision.

**C3 — "tok/char" uses Unicode code points (`len(line)`, line 63), not characters.**
- Command: `audit_v0.py` (rows F4a/F4b, "C3 detail").
- Evidence: Hindi averages **1.54 code points per grapheme** on the sample (290 / 188), English exactly 1.00 (a vowel sign or virama is its own code point).
- Before (code points) → after: the hin/eng tok/char ratio is 7.00x, but 10.86x per grapheme and 2.66x per UTF-8 byte — same tokens.
- Why the delta proves it: only the definition of "char" changes, and the "confirming" number moves 4x; a metric this sensitive to an unstated definition can't corroborate anything.

### Report-level reasoning errors (REPORT_v0 §1)

- **"tok/char agrees, so the result is robust."** Both metrics share the numerator (tokens); for totals, tok/char = tok/word ÷ (chars/word) exactly. They are one measurement viewed twice, not independent confirmation — and C3 shows the "agreement" depends on the char definition.
- **"Root cause: Hindi simply has more Unicode characters per word."** The data says the opposite: code points per word are eng 5.67 vs **hin 4.68** on the sample ("Report claim" block of `audit_v0.py`) and eng 6.03 vs **hin 5.12** on FLORES (`denominators.md`, last table). Hindi words are *shorter* in code points, so the stated root cause cannot explain Hindi's premium. (Dravidian words *are* longer, 7.8–10.0 code points, because of agglutination — but that's a fact about words, and C1 shows per-word isn't the cost unit anyway.)
- **"This is a property of the script, not the tokenizer."** Same 1012 Hindi sentences, same script: premium 7.42x (GPT-2), 2.52x (Llama-3), 1.57x (o200k), **1.13x (Sarvam-1)** — a 6.6x swing from the tokenizer alone. GPT-2 averages 1.68 UTF-8 bytes per token on Hindi vs 4.88 on English (`corrected_flores.txt`): with each Devanagari code point taking 3 bytes, it is mostly emitting sub-character byte pieces.
- **"Hindi will cost ~6x more per request."** GPT-2 is not our model's tokenizer, so the number says nothing about our serving cost (A3).

### Looks suspicious, but is fine

**H1 — `unicodedata.normalize("NFC", line)`** (line 49). Normalising before measuring looks like "changing the data", the same worry as F2.
- Command: `audit_v0.py` (row H1, "H1 detail").
- Before → after (NFC off): identical, every number (5.887x / 6.998x); NFC(text) == text for both files.
- It is also *useful*: rewriting फ़ (फ + nukta U+093C, as stored in the file) as the visually identical precomposed U+095E changes GPT-2 Hindi tokens 459 → 455; with NFC it returns to 459.
- Why it's fine: NFC only merges strings Unicode defines as the *same text*; lowercasing (F2) merges *different* strings (`NASA` ≠ `nasa`). Kept in `fertility_v1.py`.

**H2 — `add_special_tokens=False`** (line 33). Looks like it drops tokens the model really sees.
- Command: `audit_v0.py` ("H2" block, Llama-3, pinned revision).
- Before → after (True): +1 BOS token per line (eng 95 → 105, hin 156 → 166); tok/word ratio 2.100x → 2.022x.
- Why it's fine: the BOS token is a fixed per-request overhead, not a property of the language; counting it per *line* would dilute the cross-language comparison by 3.7%. v0's choice is correct.

**H3 — `random.seed(1337)`.** `grep -n random starter_kit/fertility.py` shows only the import and the seed; nothing random is used. Dead code, zero effect.

---

## A3. Corrected analysis

**Commands:**
```
.venv/bin/python partA/scripts/fertility_v1.py --tokenizer <T> --corpus eng=... --corpus hin=... (all 8)
.venv/bin/python partA/scripts/denominators.py     # -> partA/results/denominators.md
```
Tokenizers: **gpt2** (v0's choice, English-only BPE, 50k), **o200k_base** (GPT-4o, 200k),
**Llama-3** (`NousResearch/Meta-Llama-3-8B`, 128k — same vocab size as FLM-4B, our closest
proxy), **Sarvam-1** (`sarvamai/sarvam-1`, 68k, Indic-specialised). Encoder-only Indic tokenizers
(MuRIL, IndicBERT) were tried but excluded: they are not used for generation, so they don't
inform serving cost.

**Headline: token premium vs English for the same 1012 sentences** (95% paired-bootstrap CI ≤ ±1.4%; full output in `partA/results/corrected_flores.txt`):

| lang | gpt2 | o200k | Llama-3 (128k) | Sarvam-1 |
|---|---|---|---|---|
| hin | 7.42x | 1.57x | **2.52x** | 1.13x |
| tam | 15.54x | 1.98x | **7.65x** | 1.16x |
| kan | 13.58x | 1.97x | **8.86x** | 1.21x |
| tel | 12.97x | 1.93x | **8.29x** | 1.15x |
| mal | 15.16x | 1.96x | **8.94x** | 1.36x |
| ben | 9.61x | 1.71x | **5.84x** | 1.12x |
| mar | 7.86x | 1.82x | **2.80x** | 1.07x |

**Denominators disagree** (`denominators.md`, Sarvam-1 shown): per word hin 0.97x / mal 1.99x;
per grapheme hin 1.74x / mal 2.25x; per byte hin 0.44x / mal 0.44x; per parallel sentence hin
1.13x / mal 1.36x. Same tokens, conclusions ranging from "Indic is half the cost" to "over 2x the cost".

### Is the routing order robust to the (unknown) production tokenizer?

`partA/scripts/routing_robustness.py` → `partA/results/routing_robustness.txt`. We can't measure FLM-4B's tokenizer, but a
routing decision needs the *ordering*, not the absolute numbers. Under **all four** tokenizers every Dravidian language
(ta/kn/te/ml) is more expensive than both Hindi and Marathi. What changes is the payoff: the most/least-expensive Indic
spread is 2.09× (gpt2), 1.26× (o200k), **3.54× (Llama-3)**, 1.27× (Sarvam-1). So "Dravidian first" is robust; whether
routing is worth building at all depends on the spread under FLM-4B's real tokenizer — a one-command measurement.
(Bengali's position is *not* robust: 5th of 7 under gpt2 and Llama-3, 6th under o200k and Sarvam-1.)

### Romanised Hindi (closing the caveat above)

Much Hindi traffic is typed in Latin script ("mujhe chai pasand hai"). FLORES has no romanised
Hindi, so we used **Google Dakshina v1.0** (official archive), Hindi `romanized` test split: 5,000
Hindi Wikipedia sentences, each romanised *by native speakers*, paired line-by-line with the
Devanagari original (`partA/scripts/romanized_hindi.py`, output `partA/results/romanized_hindi.txt`).
Dakshina has no English side, so we measure R = tokens(romanised) / tokens(Devanagari) on the same
sentences and estimate the romanised premium vs English as R × (FLORES hin/eng premium).
This assumes R transfers from Dakshina's Wikipedia sentences to FLORES's Wikipedia-style ones (stated, not proven).

| tokenizer | R = roman / native | 95% CI | FLORES hin/eng | romanised vs English (est.) |
|---|---|---|---|---|
| gpt2 | 0.28x | [0.28, 0.28] | 7.42x | 2.06x |
| o200k | 1.08x | [1.07, 1.08] | 1.57x | 1.70x |
| Llama-3 | 0.75x | [0.75, 0.75] | 2.52x | **1.88x** |
| Sarvam-1 | 1.76x | [1.75, 1.77] | 1.13x | 1.99x |

Finding: **romanised Hindi costs ~1.7–2.1x English on every tokenizer** — not "about English
cost" (my earlier unmeasured guess, see NOTEBOOK and AI_USAGE). Romanised spellings
(`sambhavnaon`, `mukhyatah`) aren't English words, so English-heavy vocabularies split them
too. And on the Indic tokenizer romanised text is **1.76x more expensive than the same sentence in
Devanagari**: routing romanised Hindi to an Indic-tokenizer model saves nothing (1.99x vs 1.88x).
A script-based router that keeps Latin-script Hindi on the general model is therefore reasonable
for cost, but capacity planning must count it at ~1.9x, not 1x.

### Which single number should drive routing and cost?

**Tokens per parallel sentence, expressed as a premium over English, measured with the
production tokenizer.**

The purpose of a denominator is to hold constant *the thing the user is paying for*: the
content of the message. Cost, latency, KV-cache memory and context-window consumption all scale
with tokens per *unit of meaning*. Words, graphemes and bytes are units of *writing system*, and
each script and morphology packs different amounts of meaning into them (1.7x spread in words,
3x spread in bytes per sentence across our 8 languages). Only a parallel sentence holds meaning
fixed by construction, so the premium on it reads directly as "a Kannada user asking the same
thing costs 8.86x tokens". Per-byte is the worst choice for routing because it makes Indic
scripts (3 bytes per code point) look *cheaper* than English with any decent tokenizer.

Corrected memo: [`memo.md`](memo.md).
