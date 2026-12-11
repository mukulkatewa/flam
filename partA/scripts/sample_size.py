#!/usr/bin/env python3
"""
sample_size.py -- how much can a 10-sentence corpus (the v0 sample size) be trusted?

Draw many random 10-sentence subsets of FLORES (eng/hin, parallel) and compute
the v0 headline (GPT-2 per-word fertility ratio, hin/eng, ratio of sums) on each.
The spread of that distribution is the noise the v0 report ignored.

Usage: .venv/bin/python partA/scripts/sample_size.py [--k 10] [--draws 5000]
"""

import argparse
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fertility_v1 import load_tokenizer, per_line_counts, read_lines  # noqa: E402

D = os.path.abspath(os.path.join(HERE, "..", "data", "flores_devtest"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--draws", type=int, default=5000)
    ap.add_argument("--tokenizer", default="gpt2")
    a = ap.parse_args()
    enc = load_tokenizer(a.tokenizer)
    e = per_line_counts(read_lines(f"{D}/eng.txt"), enc)
    h = per_line_counts(read_lines(f"{D}/hin.txt"), enc)

    def ratio(idx):
        fe = sum(e[i]["tokens"] for i in idx) / sum(e[i]["words"] for i in idx)
        fh = sum(h[i]["tokens"] for i in idx) / sum(h[i]["words"] for i in idx)
        return fh / fe

    full = ratio(range(len(e)))
    rng = random.Random(0)
    vals = sorted(ratio(rng.sample(range(len(e)), a.k)) for _ in range(a.draws))
    q = lambda p: vals[int(p * (len(vals) - 1))]  # noqa: E731
    print(f"tokenizer={a.tokenizer}  per-word fertility ratio hin/eng")
    print(f"  full corpus (n={len(e)}): {full:.2f}x")
    print(f"  random {a.k}-sentence subsets ({a.draws} draws): "
          f"median {q(.5):.2f}x, 95% range [{q(.025):.2f}, {q(.975):.2f}], "
          f"min {vals[0]:.2f}, max {vals[-1]:.2f}")


if __name__ == "__main__":
    main()
