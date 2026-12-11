#!/usr/bin/env python3
"""
aggregation_flores.py -- bug F3 (mean of per-line ratios vs ratio of totals) on FLORES.

On the 10-line sample F3 was small (-0.4% on the ratio). Is that because the sample lines
have similar lengths? FLORES sentences vary much more in length, so measure it there,
per language, and report the spread of sentence lengths alongside.

Usage: .venv/bin/python partA/scripts/aggregation_flores.py
"""

import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fertility_v1 import load_tokenizer, per_line_counts, read_lines  # noqa: E402

D = os.path.abspath(os.path.join(HERE, "..", "data", "flores_devtest"))
LANGS = ["eng", "hin", "tam", "kan", "tel", "mal", "ben", "mar"]
SAMPLE = os.path.abspath(os.path.join(HERE, "..", "..", "starter_kit", "corpus_sample"))


def stats(rows):
    mean_of_ratios = statistics.mean(r["tokens"] / r["words"] for r in rows if r["words"])
    ratio_of_sums = sum(r["tokens"] for r in rows) / sum(r["words"] for r in rows)
    w = [r["words"] for r in rows]
    return mean_of_ratios, ratio_of_sums, statistics.pstdev(w) / statistics.mean(w)


def main():
    for tk in ["gpt2", "hf:NousResearch/Meta-Llama-3-8B"]:
        enc = load_tokenizer(tk)
        print(f"tokenizer={tk}  (tok/word; v0 = mean of per-line ratios, fixed = ratio of totals)")
        print(f"  {'lang':<5}{'v0':>8}{'fixed':>8}{'v0 err':>9}{'ratio vs eng v0':>17}{'fixed':>8}{'err':>8}{'len CV':>8}")
        res = {l: stats(per_line_counts(read_lines(f"{D}/{l}.txt"), enc)) for l in LANGS}
        for l in LANGS:
            m, s, cv = res[l]
            rm, rs = m / res["eng"][0], s / res["eng"][1]
            print(f"  {l:<5}{m:>8.3f}{s:>8.3f}{100 * (m - s) / s:>+8.1f}%{rm:>16.2f}x{rs:>7.2f}x"
                  f"{100 * (rm - rs) / rs:>+7.1f}%{cv:>8.2f}")
        cv_sample = {l: stats(per_line_counts(read_lines(f"{SAMPLE}/{l}_sample.txt"), enc))[2]
                     for l in ("eng", "hin")}
        print(f"  (len CV = std/mean of words per line; v0 sample: eng {cv_sample['eng']:.2f}, "
              f"hin {cv_sample['hin']:.2f})\n")


if __name__ == "__main__":
    main()
