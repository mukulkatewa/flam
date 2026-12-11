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
sentences gives tight confidence intervals on the *ratio* (±1–2%, paired bootstrap in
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

### Code bugs

**F1 — `line.split(" ")` counts empty strings as words** (line 62).
- Isolation: eng line 7 `"books␣␣in"` → 8 "words" instead of 7; hin line 10 `"किताबें␣␣अलमारी"` → 6 instead of 5.
- Effect on sample: fertility understated, eng −1.4% (1.283→1.265), hin −2.0% (7.598→7.448); ratio 5.922→5.887.
- Effect on FLORES (`denominators.md`): double spaces are language-dependent — eng 0 lines, kan **208 lines (+2.34% phantom words)**, tel +1.41%. So the bug biases the cross-language comparison, understating Kannada's per-word fertility by ~2.3% while leaving English untouched.
- Why the delta proves it: the only change is the tokenisation of whitespace; the token count is identical, so the entire delta is phantom words in the denominator.

**F2 — `.lower()` changes the text being measured** (line 60).
- Isolation: 3 English lines change token count when lowercased (`NASA`, `ISRO`, `GPU`, `Quarterly Review`, each +1 token); 0 Hindi lines change (Devanagari has no case).
- Effect: English fertility *inflated* +2.9% (1.229→1.265), Hindi unchanged, so the Hindi/English ratio is **understated by 2.8%** (6.059→5.887). On FLORES: English GPT-2 tokens +3.51% when lowercased (`partA/scripts/lowercase_flores.py`), Hindi/English premium 7.421→7.169 (−3.4%); Llama-3: +1.85%.
- Direction is counter-intuitive (one expects lowercasing to *help* English): BPE vocabularies learned common acronyms/capitalised words as single tokens; lowercase `nasa` is rarer and splits. Users send cased text, so the cased number is the cost.

**F3 — mean of per-line ratios instead of ratio of totals** (lines 64–67).
- A 5-word line and a 30-word line get equal weight, but cost is driven by total tokens.
- Effect on sample: small for tok/word (ratio 5.887→5.908, −0.4%) but larger for tok/char (6.998→7.162, −2.3%). Small here because the 10 lines have similar lengths; it grows with length variance. Fixed in `fertility_v1.py`; we report it as a real but minor bug.

### Conceptual problems (the code does what it says; what it says is wrong)

**C1 — tokens per whitespace word is not a cross-language cost unit.** A "word" carries a
different amount of meaning in each language: Hindi splits postpositions into separate words
(`के लिए`), Dravidian languages agglutinate them into one long word. Evidence: the *same*
1012 FLORES sentences contain eng 21,901 / hin 25,643 / tam 16,775 / mal 14,930 words — a
1.7x spread in the denominator with meaning held fixed. Consequence (`denominators.md`, GPT-2):

| | per word (v0 metric) | per parallel sentence (cost) | per-word error |
|---|---|---|---|
| hin | 6.34x | 7.42x | **understates by 15%** |
| tam | 20.28x | 15.54x | **overstates by 31%** |
| mal | 22.24x | 15.16x | overstates by 47% |

With an Indic-aware tokenizer (Sarvam-1) per-word even reverses the sign for Hindi: 0.97x
("cheaper than English") vs 1.13x per sentence. The error is not noise; its direction depends
on the language's morphology.

**C2 — the v0 "parallel" corpus is not parallel, and is 10 lines.** Line 1 of `eng_sample.txt`
is about airport traffic; line 1 of `hin_sample.txt` is "I like morning tea". By manual reading,
5 of 10 Hindi lines translate some English line (book bought yesterday, cricket, train on time,
Mysuru next week, books in the cupboard) but only one is at the same line number (line 3); the
other 5 on each side have no counterpart (airport, NASA/ISRO, GPU... vs rain, water, office). So no
same-content comparison is possible on it; any ratio mixes content differences with tokenizer
differences. Sample size alone: drawing random 10-sentence parallel subsets of FLORES
(`sample_size.py`, 5000 draws) gives a per-word GPT-2 ratio 95% range of **[5.73, 6.94]** around
the full-corpus 6.34 — ±10% noise before any bias.

**C3 — "tok/char" uses Unicode code points (`len(line)`), not characters.** A Devanagari
"letter" is often 2–4 code points (consonant + virama + vowel sign). The same tokens give a
Hindi/English per-"char" ratio of 7.00x (code points), 10.86x (grapheme clusters) or 2.66x
(UTF-8 bytes) — F4a/F4b. A metric that moves 4x depending on an unstated definition cannot
"confirm" anything.

### Report-level reasoning errors (REPORT_v0 §1)

- **"tok/char agrees, so the result is robust"** — the two metrics share the same numerator
  (tokens); tok/char = tok/word ÷ (chars/word). They are not independent measurements, so
  agreement is not corroboration (and C3 shows the "agreement" depends on the char definition).
- **"This is a property of the script, not the tokenizer."** Falsified on the same 1012 Hindi
  sentences: Hindi/English premium 7.42x with GPT-2, 2.52x with Llama-3, 1.57x with o200k,
  **1.13x with Sarvam-1**. Same script, 6.6x swing from the tokenizer alone. GPT-2's byte-level
  BPE saw almost no Devanagari, so it falls back to ~1.7 bytes/token (each Devanagari code point is 3 bytes).
- **"Hindi will cost ~6x more per request"** — GPT-2 is not our model's tokenizer, so this number
  says nothing about our serving cost.

### Looks suspicious, but is fine

**H1 — `unicodedata.normalize("NFC", line)`.** Normalising text before measuring looks like
"changing the data" (the same worry as F2). Evidence it is harmless here: NFC(text)==text for both
sample files, and the NFC-off variant reproduces every number exactly (row H1). Evidence it is
*useful*: rewriting फ़ (फ + nukta U+093C, as in the file) as the visually identical precomposed
U+095E changes GPT-2 Hindi tokens 459→455; with NFC applied it goes back to 459. NFC makes
identical-looking text measure identically. Kept in `fertility_v1.py`. Difference to F2: NFC
maps canonically *equivalent* strings (same text, by Unicode definition) to one form;
lowercasing maps *different* strings (`NASA` ≠ `nasa`) together.

**H2 — `random.seed(1337)`** with no randomness used. `grep -n random starter_kit/fertility.py`
shows only the import and the seed. Dead code, zero effect on output — not a bug.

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

**Headline: token premium vs English for the same 1012 sentences** (95% paired-bootstrap CI ≈ ±1%; full output in `partA/results/corrected_flores.txt`):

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
