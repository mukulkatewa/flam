# Part C — Casual register for 6 Indic languages

**Recommendation: (c) → (a); reject (b).** Use prompt-engineering as the measured baseline *and* as the
generator of synthetic pairs, then distil it into the model with LoRA SFT. Launch-gate on **Hindi + Kannada**,
the only languages we can verify; the other four ship only if automatic guardrails pass, else stay formal.

## Assumptions
- A1. Main model is FLM-4B (Part B); LoRA on 4.2B params fits easily on one A100-80GB.
- A2. Reply ≈ 200 English tokens; measured Indic premiums (Part A, 128k proxy) hi 2.5×, mr 2.8×, bn 5.8×, ta 7.7×, te 8.3×, kn 8.9× → mean 6.0× → ~1,200 tokens per Indic reply.
- A3. One blind pairwise judgment (casual? meaning kept?) ≈ 1 min → 60/h.
- A4. No API → synthetic pairs are generated on our A100 by FLM-4B (few-shot prompted) or an open Indic model.

## Back-of-envelope
- **Data:** 2,000 pairs × 6 langs × ~1,200 tokens = 14.4M tokens; at a conservative 3,000 tok/s (A100 ≈ 6.7× L4 bandwidth) ≈ **1.3 GPU-hours**.
- **Training:** 12k × 2,400 tokens (prompt + reply) = 29M tokens/epoch × 6 × 4.2e9 ≈ 7.3e17 FLOPs; at 125 TFLOPS effective (40% of 312) ≈ **1.6 h/epoch**. GPU time is not the constraint.
- **Reviewer (the constraint):** 10 h/wk × 3 wk = **30 h ≈ 1,800 judgments, hi + kn only.** Day 1–2 baseline 2 h · wk 1 data audit 3 h · wk 2 SFT-vs-prompt 10 h · wk 3 launch eval 10 h · 5 h slack.
- **Against prompt-only long-term:** a 300-token style prompt with Kannada examples is ~2,700 tokens at 8.9× — two-thirds of the 4096 context, and KV memory that cuts concurrency (Part B). SFT moves the style into the weights at zero per-request cost.
- **Against (b):** the rewriter re-generates the whole reply after the main model finishes (≈ doubled user-visible latency, no streaming of the draft), adds a model to serve, ≤1B models are weakest in Dravidian languages, and it needs the same pairs as (a) — the cost of (a) plus permanent serving cost.

## Success metric (per language, hi and kn)
On 150 held-out prompts, blind pairwise vs the current model: **new reply preferred as more natural/casual in ≥ 70%**
(95% CI ≈ ±7 pts, lower bound > 60%), **meaning changed/wrong in ≤ 5%**, **≤ 2-point drop** on the existing task eval.
ta/te/bn/mr ship only if hi+kn pass AND language-ID correct ≥ 99% AND reply length within ±20% of current.

## Kill criterion
- **Day 7:** < 60% of a 100-item reviewer sample of synthetic pairs (hi+kn) judged natural and meaning-preserving → **abandon SFT**, ship best prompt for hi/kn.
- **Day 12:** LoRA not ≥ 10 preference points better than prompt-only on hi+kn → **ship prompt-only**.

## Day-1 experiment
50 realistic prompts each in hi and kn; generate the current reply and replies under 2 casual-style prompts; reviewer makes
100 blind pairwise judgments, current vs best prompt (~2 h). In parallel, measure each prompt's token overhead per language with
`partA/scripts/fertility_v1.py`. This answers what everything depends on: **can the model produce casual register at all when
asked?** If yes, prompting is both the baseline and the SFT data generator; if not, we need another generator — learned on day 1, not day 10.
