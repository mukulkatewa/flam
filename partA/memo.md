# A4 — Tokenizer cost: corrected findings and routing recommendation

**To:** leadership · **Re:** REPORT_v0 §1 · **Status:** replaces §1; do not use the "6× Hindi" figure.

## What changed
REPORT_v0 measured the wrong tokenizer (GPT-2, English-only, not ours), with the wrong unit
(tokens per *word*, which means different amounts of content per language), on a 10-line sample
that is not actually parallel. Fixing the code bugs alone moves the number only ~4% (5.89×→6.11×);
the tokenizer and the unit matter far more.

## Corrected headline numbers
Token premium vs English **for the same content** (FLORES-200 devtest, 1012 parallel sentences, 95% CI ≤ ±1.4%):

| | Hindi | Marathi | Bengali | Tamil | Kannada | Telugu | Malayalam |
|---|---|---|---|---|---|---|---|
| GPT-2 (what v0 used) | 7.4× | 7.9× | 9.6× | 15.5× | 13.6× | 13.0× | 15.2× |
| Llama-3 128k vocab (closest proxy to FLM-4B) | **2.5×** | **2.8×** | **5.8×** | **7.7×** | **8.9×** | **8.3×** | **8.9×** |
| Sarvam-1 (Indic-aware) | 1.13× | 1.07× | 1.12× | 1.16× | 1.21× | 1.15× | 1.36× |

Romanised Hindi (Latin script, Dakshina, 5,000 sentences): **~1.9× English** with Llama-3 (1.7–2.1× across all four tokenizers).

So v0 **overstated Hindi** (for a generic 128k tokenizer, 2.5×, not 6×) and **missed the real
problem: the Dravidian languages, at ~8–9×**. The premium is a property of the tokenizer, not
the script: an Indic-aware vocabulary brings every language within 1.4× of English.

## Recommendation
1. **The priority order doesn't depend on the tokenizer; the payoff does.** Under all four tokenizers
   every Dravidian language costs more than Hindi and Marathi (`routing_robustness.txt`), but the gap
   between most and least expensive Indic language ranges from 1.26× (o200k) to 3.54× (Llama-3). So
   re-run `fertility_v1.py --tokenizer hf:<FLM-4B repo>` (one command, ~1 min) to size the payoff before building anything.
2. If FLM-4B behaves like the 128k proxy: **route Dravidian traffic (ta/kn/te/ml) and Bengali to an
   Indic-tokenizer model first; Hindi/Marathi are second priority.** The saving per Dravidian request is
   ~8.9×→~1.2× tokens (~7× fewer); Bengali 5.8×→1.1×; Hindi 2.5×→1.1×. Keep romanised Hindi on the
   general model — the Indic tokenizer is no cheaper for it (2.0× vs 1.9×). Not only cost: at 8.9× a
   Kannada user gets ~460 English-tokens' worth of the 4096 context and fills the KV cache (Part B:
   ~25 sequences per L4) ~9× faster, cutting concurrency for everyone on that GPU.
3. Budget cost per language as *English cost × parallel-sentence premium*, not ×6 for Hindi.

## Biggest caveat
FLORES is formal news-style text translated from English; real traffic is conversational and
code-mixed. The traffic *mix* is unknown: romanised Hindi costs ~1.9×, Devanagari Hindi 2.5×, and
code-mixed text is still unmeasured, so the blended per-user premium depends on a split we haven't
observed. (The romanised figure is itself an estimate: chained through Dakshina's roman/native ratio.) Output length per language is also unmeasured.

## The one metric to monitor in production
**Mean tokens per request (input + output) by detected language, divided by the English mean,
tracked weekly against the predicted premium above.** If the observed Kannada/English ratio is
far from ~8.9× (say outside ±25%), then either the traffic mix (code-mixing, romanisation, topic)
or the tokenizer assumption is wrong, and this analysis must be redone on real traffic.
