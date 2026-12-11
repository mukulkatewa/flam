# The Audit — Flam AI Intern assignment

Audit of `starter_kit/REPORT_v0.md` (tokenizer cost + serving capacity) before it drives routing and capacity decisions.

## TL;DR
- **Tokenizer (Part A):** v0's "Hindi costs ~6×" used GPT-2 (not our tokenizer) and tokens-per-*word* (not a same-content unit) on a non-parallel 10-line sample. Code bugs move it only ~4%. On 1012 parallel FLORES sentences with a 128k-vocab proxy, Hindi is **2.5×** English (Marathi 2.8×, Bengali 5.8×) and the **Dravidian languages are ~8–9×**. Romanised Hindi (measured on Dakshina) is ~1.9×, not ~1×. An Indic-aware tokenizer brings all of them to **1.1–1.4×**, so the premium comes from the tokenizer, not the script. Use **tokens per parallel sentence** for routing and cost.
- **Capacity (Part B):** KV cache = **114,688 B/token** → **~25** concurrent 4096-token sequences per L4. This matches the log exactly (util and preemptions). `reported_tok_s` counts prompt tokens. Real goodput at b=24 with long prompts is **200.9 tok/s**, not 1607. Long prompts are *worse*. Past 25 sequences, preemption makes throughput *fall*, so "batch 48 → 3200 tok/s" is off by ~20×.
- **Decision (Part C):** prompt-engineering baseline → LoRA SFT on self-generated casual data. Reject the rewriter. Launch-gate on Hindi + Kannada, the languages we can actually review.

## Where things are
| Deliverable | File |
|---|---|
| Lab notebook | [`NOTEBOOK.md`](NOTEBOOK.md) |
| AI usage | [`AI_USAGE.md`](AI_USAGE.md) |
| A1 corpus, A2 audit, A3 analysis | [`partA/README.md`](partA/README.md) |
| A4 memo | [`partA/memo.md`](partA/memo.md) |
| B1–B4 | [`partB/answers.md`](partB/answers.md) (numbers from `partB/capacity.py`) |
| C memo | [`partC/memo.md`](partC/memo.md) |
| Fixed script | `partA/scripts/fertility_v1.py` |
| Tests | `tests/test_core.py` |
| Original materials | `starter_kit/` (unchanged) |

## Reproduce
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./run_all.sh        # runs the unit tests, rebuilds the corpus, regenerates every results file
.venv/bin/python -m unittest discover -s tests -v   # tests only (~1 s)
```
Python 3.12. No GPU needed. The first run downloads FLORES-200 (~25 MB), streams the Hindi part of Google Dakshina (stops early, ~2 min), and fetches 3 HuggingFace tokenizers.

FLORES-200 (© Meta, CC-BY-SA 4.0) devtest files and the Dakshina v1.0 Hindi romanised test split (© Google, CC-BY-SA 4.0) are included under `partA/data/` for reproducibility.
