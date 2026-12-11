#!/usr/bin/env python3
"""
routing_robustness.py -- does the routing recommendation depend on which tokenizer FLM-4B uses?

We don't have FLM-4B's tokenizer, so every absolute premium is a proxy. The *decision* only needs
the ordering: which languages are most expensive relative to English. For each tokenizer, rank
the 7 Indic languages by parallel-sentence premium and check:
  (1) is every Dravidian language (ta/kn/te/ml) more expensive than Hindi and Marathi?
  (2) how big is the spread (max/min premium)? If ~1, routing for cost doesn't matter at all.

Usage: .venv/bin/python partA/scripts/routing_robustness.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fertility_v1 import load_tokenizer, read_lines  # noqa: E402

D = os.path.abspath(os.path.join(HERE, "..", "data", "flores_devtest"))
INDIC = ["hin", "mar", "ben", "tam", "kan", "tel", "mal"]
DRAVIDIAN = {"tam", "kan", "tel", "mal"}
TOKENIZERS = ["gpt2", "o200k_base", "hf:NousResearch/Meta-Llama-3-8B", "hf:sarvamai/sarvam-1"]


def main():
    lines = {l: read_lines(f"{D}/{l}.txt") for l in ["eng"] + INDIC}
    print(f"{'tokenizer':<32}{'ranking, most -> least expensive (premium vs eng)':<70}"
          f"{'Drav > hin,mar?':>16}{'spread':>8}")
    for tk in TOKENIZERS:
        enc = load_tokenizer(tk)
        tot = {l: sum(len(enc(x)) for x in lines[l]) for l in lines}
        prem = {l: tot[l] / tot["eng"] for l in INDIC}
        order = sorted(INDIC, key=prem.get, reverse=True)
        drav_first = min(prem[l] for l in DRAVIDIAN) > max(prem["hin"], prem["mar"])
        spread = max(prem.values()) / min(prem.values())
        rank = " ".join(f"{l}:{prem[l]:.2f}" for l in order)
        print(f"{tk:<32}{rank:<70}{str(drav_first):>16}{spread:>7.2f}x")


if __name__ == "__main__":
    main()
