# Part C — Casual register for 6 Indic languages: recommendation

**Recommendation: (c) → (a).** Start with prompt-engineering as a measured baseline *and* as the
generator of synthetic data, then distil it into the model with a LoRA SFT pass. **Reject (b).**
Launch scope: **Hindi + Kannada** (the only languages we can verify); the other four ship only if
automatic guardrails pass, otherwise they keep the current formal register.

## Assumptions
- A1. Main model is FLM-4B (Part B); LoRA on 4.2B params fits easily on one A100-80GB.
- A2. Typical reply ≈ 150 English words ≈ 200 English tokens. With a generic 128k tokenizer, Indic replies cost ~2.5× (hi) to ~9× (Dravidian) that (Part A) → I assume an average ~800 tokens per Indic reply. Bengali/Marathi were not measured.
- A3. A reviewer can make one blind pairwise judgment (two ~150-word replies: which is more natural-casual, and is the meaning preserved?) in ~1 min → **60 judgments/h**.
- A4. No external API → synthetic pairs must be generated on our A100, by FLM-4B itself (few-shot prompted) or an open Indic model.
- A5. Prompt-only and SFT need the same thing first: evidence that *some* model can write casual text in each language.

## Back-of-envelope
- **Data:** 2,000 pairs × 6 languages = 12,000 pairs × ~800 tokens = **9.6M generated tokens**. A100 (~6.7× L4 memory bandwidth) at a conservative 3,000 generated tok/s ≈ **~1 GPU-hour**; 10× worse is still <1 day.
- **Training:** 12k examples × ~1,600 tokens (prompt + reply) = 19M tokens/epoch × 6 × 4.2e9 FLOPs ≈ 4.8e17 FLOPs; at 125 TFLOPS effective (40% of 312) ≈ **~1 h/epoch**, 3 epochs ≈ 3 h. GPU time is not the constraint; it allows ~10+ data/training iterations in 2 weeks.
- **Reviewer (the real constraint):** 10 h/week × 3 weeks = **30 h ≈ 1,800 judgments, Hindi + Kannada only.** Plan: day 1–2 baseline 2 h (120) · week 1 synthetic-data audit 3 h (180) · week 2 SFT vs prompt eval 10 h (600) · week 3 launch eval 10 h (600) · 5 h slack.
- **Why not prompt-only forever:** a 300-English-token casual-style system prompt with few-shot examples becomes ~2,700 tokens in Kannada at 8.9× (Part A) — two-thirds of the 4096 context, and per Part B it consumes KV memory that cuts concurrent sequences per GPU. SFT moves that style into the weights at zero per-request cost.
- **Why not (b):** the rewriter regenerates the whole reply after the main model finishes → user-visible latency ≈ main + rewrite (can't stream the main model's draft), a second model to serve, ≤1B models are weakest in exactly the Dravidian languages, and it needs the same paired data as (a) anyway — all the cost of (a) plus permanent serving cost.

## Success metric (launch gate, per language, Hindi and Kannada)
On 150 held-out prompts per language, blind pairwise review vs the current model:
**new reply preferred as "more natural/casual" in ≥ 70% of pairs** (95% CI ≈ ±7 pts, so the lower
bound stays above ~63%) **AND meaning changed or wrong in ≤ 5%** **AND ≤ 2-point drop** on our existing task eval.
For ta/te/bn/mr (no reviewer): ship only if hi+kn pass AND automatic checks pass: language-ID
correct ≥ 99% (no drift into English/Hindi) and reply length within ±20% of the current model.

## Kill criterion
- **Day 7:** if < 60% of a 100-item reviewer sample of synthetic casual pairs (hi + kn) are judged "natural casual and meaning-preserving", the synthetic data is the bottleneck → **abandon SFT** and ship the best prompt for hi/kn only.
- **Day 12:** if the LoRA model does not beat prompt-only by ≥ 10 preference points on hi+kn, **ship prompt-only**, because SFT's extra risk isn't buying quality.

## Day-1 experiment
50 realistic prompts each in Hindi and Kannada. Generate (i) current reply, (ii) reply with
2 candidate casual-style prompts. Reviewer does 100 blind pairwise judgments, current vs best prompt (~2 h).
In parallel, measure each prompt's token overhead per language with `partA/scripts/fertility_v1.py`.
This answers the question everything else depends on: **can the model produce casual register at
all when asked?** If yes, prompting is the baseline and the data generator for SFT. If not, the
synthetic data needs a different generator, and we learn that on day 1, not day 10.
