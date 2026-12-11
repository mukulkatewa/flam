# Part C — Casual register for 6 Indic languages

**Recommendation: (c) → (a); reject (b).** Prompt-engineering is the measured baseline *and* the generator of
synthetic pairs; then distil it into the model with LoRA SFT. Launch-gate on **Hindi + Kannada** (the only languages
we can verify); the other four ship only if automatic guardrails pass, else stay formal.

## Assumptions
- A1. Main model is FLM-4B (Part B); LoRA on 4.2B params fits easily on one A100-80GB.
- A2. Reply ≈ 200 English tokens; measured premiums (Part A, 128k proxy) hi 2.5×, mr 2.8×, bn 5.8×, ta 7.7×, te 8.3×, kn 8.9× → mean 6.0× → ~1,200 tokens per Indic reply.
- A3. One blind pairwise judgment (casual? meaning kept?) ≈ 1 min → 60/h.
- A4. No API → synthetic pairs come from FLM-4B (few-shot prompted) or an open Indic model on our A100.
- A5. Serving as in Part B (FLM-4B, L4). A ≤1B model decodes ~4× faster per token (memory-bound); its quality in ta/te/kn is assumed weak, not measured.

## Back-of-envelope
- **Data:** 2,000 pairs × 6 langs × 1,200 tokens = 14.4M tokens; at a conservative 3,000 tok/s (A100 ≈ 6.5× the L4's memory bandwidth; the L4 reached 756 tok/s unsaturated in Part B) ≈ **1.3 GPU-h**.
- **Training:** 12k × 2,400 tokens = 29M tokens/epoch × 6 × 4.2e9 ≈ 7.3e17 FLOPs; at 125 TFLOPS effective (40% of 312) ≈ **1.6 h/epoch**. GPU time is not the constraint.
- **Reviewer (the constraint):** 10 h/wk × 3 wk = **30 h ≈ 1,800 judgments, hi + kn only.** Baseline 2 h · data audit 3 h · SFT-vs-prompt 10 h · launch eval 10 h · slack 5 h.
- **Against prompt-only long-term:** a 300-token style prompt with Kannada examples is ~2,700 tokens at 8.9× — two-thirds of the 4096 context, plus KV memory that cuts concurrency (Part B). SFT moves the style into the weights at zero per-request cost.
- **Against (b):** a whole-reply rewriter can't emit a token until the main model finishes. At Part B's single-stream TTFT 71 ms / ITL 43.5 ms, time-to-first-visible-token goes from **0.07 s to ~52 s** for a 1,200-token Indic reply (8.7 s for 200 tokens), plus ~25% for the rewrite itself. It also adds a model to serve and needs the same pairs as (a).

## Success metric (per language, hi and kn)
On 150 held-out prompts, blind pairwise vs the current model: **new reply preferred as more natural/casual in ≥ 70%**
(95% CI ≈ ±7 pts, so the lower bound stays > 60%), **meaning changed/wrong in ≤ 5%**, **≤ 2-point drop** on the existing task eval.
ta/te/bn/mr ship only if hi+kn pass AND language-ID correct ≥ 99% AND reply length within ±20% of current.

## Kill criterion
- **Day 7:** < 60% of a 100-item reviewer sample of synthetic pairs (hi+kn) natural and meaning-preserving → **abandon SFT**, ship the best prompt for hi/kn.
- **Day 12:** LoRA not ≥ 10 preference points better than prompt-only on hi+kn → **ship prompt-only**.

## Day-1 experiment
50 realistic prompts each in hi and kn; generate the current reply and replies under 2 casual-style prompts; the reviewer makes
100 blind pairwise judgments, current vs best prompt (~2 h). In parallel, measure each prompt's token overhead per language with
`partA/scripts/fertility_v1.py`. This answers what everything depends on: **can the model produce casual register at all when
asked?** If yes, prompting is both the baseline and the SFT data generator; if not, we need another generator — learned on day 1, not day 10.
