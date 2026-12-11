#!/usr/bin/env python3
"""
denominators.py -- same tokens, four denominators: how much does the choice move
the "Indic premium vs English"?

For each tokenizer and language we compute  metric(lang) / metric(eng)  where
metric = tokens / denominator, for denominator in
    word (whitespace), grapheme cluster, UTF-8 byte, parallel sentence.
Only the parallel-sentence version holds *meaning* constant; the others hold
constant a unit whose information content differs by language/script.

Also re-runs bug F1 (split(" ") vs split()) on FLORES, where double spaces are
more common than in the toy sample.

Writes partA/results/denominators.md
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fertility_v1 import load_tokenizer, per_line_counts, read_lines  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
D = os.path.join(ROOT, "partA", "data", "flores_devtest")
LANGS = ["eng", "hin", "tam", "kan", "tel", "mal", "ben", "mar"]
TOKENIZERS = ["gpt2", "o200k_base", "hf:NousResearch/Meta-Llama-3-8B", "hf:sarvamai/sarvam-1"]
DENOMS = ["words", "graphemes", "bytes", "sentence"]


def main():
    lines = {l: read_lines(os.path.join(D, f"{l}.txt")) for l in LANGS}
    out = ["# Indic token premium vs English, by denominator (FLORES-200 devtest, 1012 sents)\n",
           "Cell = (tokens/denominator for lang) / (tokens/denominator for eng). "
           "1.00 = same cost as English.\n"]
    for tk in TOKENIZERS:
        enc = load_tokenizer(tk)
        totals = {}
        for l in LANGS:
            rows = per_line_counts(lines[l], enc)
            t = sum(r["tokens"] for r in rows)
            totals[l] = {
                "words": t / sum(r["words"] for r in rows),
                "graphemes": t / sum(r["graphemes"] for r in rows),
                "bytes": t / sum(r["bytes"] for r in rows),
                "sentence": t / len(rows),
            }
        out.append(f"\n## {tk}\n")
        out.append("| lang | per word | per grapheme | per byte | **per parallel sentence** |")
        out.append("|---|---|---|---|---|")
        for l in LANGS:
            cells = [f"{totals[l][d] / totals['eng'][d]:.2f}" for d in DENOMS]
            cells[-1] = f"**{cells[-1]}**"
            out.append(f"| {l} | " + " | ".join(cells) + " |")

    # F1 on FLORES: how many "phantom words" does split(" ") create?
    out.append("\n## F1 (split(' ') vs split()) on FLORES\n")
    out.append("| lang | lines with double space | split(' ') words | split() words | inflation |")
    out.append("|---|---|---|---|---|")
    for l in LANGS:
        a = sum(len(x.split(" ")) for x in lines[l])
        b = sum(len(x.split()) for x in lines[l])
        n = sum("  " in x for x in lines[l])
        out.append(f"| {l} | {n} | {a} | {b} | {100 * (a - b) / b:+.2f}% |")

    # REPORT_v0 root-cause claim: "Hindi has more Unicode characters per word"
    out.append("\n## Code points per whitespace word (tests REPORT_v0's root-cause claim)\n")
    out.append("| lang | code points | words | code points / word |")
    out.append("|---|---|---|---|")
    for l in LANGS:
        cp = sum(len(x) for x in lines[l])
        w = sum(len(x.split()) for x in lines[l])
        out.append(f"| {l} | {cp} | {w} | {cp / w:.2f} |")

    text = "\n".join(out) + "\n"
    print(text)
    with open(os.path.join(ROOT, "partA", "results", "denominators.md"), "w") as f:
        f.write(text)


if __name__ == "__main__":
    main()
