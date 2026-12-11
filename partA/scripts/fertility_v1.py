#!/usr/bin/env python3
"""
fertility_v1.py -- corrected tokenizer cost benchmark.

Changes vs starter_kit/fertility.py (each one is justified with a measured
experiment in partA/results/audit_v0_*.txt and NOTEBOOK.md):

  F1  words = line.split()        (v0: split(" ") counted empty strings as words)
  F2  no lowercasing              (v0: .lower() changed the text we measure;
                                   real traffic is cased)
  F3  ratio of totals             (v0: mean of per-line ratios; short lines got
                                   the same weight as long ones)
  F4  explicit denominators       (v0: "char" = Unicode code point, which is not a
                                   comparable unit across scripts)
  C1  headline = tokens per parallel sentence, relative to English
      (v0: tokens per word -- a "word" is not the same amount of meaning in
       Hindi, Tamil or English, so the denominator did not hold content fixed)
  kept: NFC normalisation (harmless on clean input, protective on messy input)

Usage:
  python partA/scripts/fertility_v1.py --tokenizer gpt2 \
      --corpus eng=partA/data/flores_devtest/eng.txt \
      --corpus hin=partA/data/flores_devtest/hin.txt
  (first --corpus is the reference language; files must be line-parallel)
"""

import argparse
import random
import unicodedata

import regex


# HuggingFace repos can change under the same name; pin the exact commit every number was
# produced with. (tiktoken encodings are fixed by the pinned tiktoken version.)
PINNED_REVISIONS = {
    "NousResearch/Meta-Llama-3-8B": "315b20096dc791d381d514deb5f8bd9c8d6d3061",
    "sarvamai/sarvam-1": "e9607337286ddf496d4a2562b194e489dcf3feea",
}


def load_tokenizer(spec: str, add_special_tokens: bool = False):
    """'gpt2' / 'o200k_base' -> tiktoken; 'hf:<repo>' -> HuggingFace (pinned if known).

    add_special_tokens=False (default, as in v0): count only the tokens of the text itself,
    not BOS/EOS markers, which are a fixed per-request overhead, not a language property.
    """
    if spec.startswith("hf:"):
        from transformers import AutoTokenizer

        repo = spec[3:]
        tok = AutoTokenizer.from_pretrained(repo, revision=PINNED_REVISIONS.get(repo))
        return lambda s: tok.encode(s, add_special_tokens=add_special_tokens)
    import tiktoken

    return tiktoken.get_encoding(spec).encode


def read_lines(path: str):
    """Keep every line (including blanks) so line i stays aligned across languages."""
    with open(path, encoding="utf-8") as f:
        return [unicodedata.normalize("NFC", l.rstrip("\n").strip()) for l in f]


def per_line_counts(lines, encode):
    """For each line: tokens, whitespace words, grapheme clusters, UTF-8 bytes."""
    rows = []
    for line in lines:
        rows.append({
            "tokens": len(encode(line)),
            "words": len(line.split()),
            "graphemes": len(regex.findall(r"\X", line)),
            "bytes": len(line.encode("utf-8")),
        })
    return rows


def summarize(rows):
    T = sum(r["tokens"] for r in rows)
    return {
        "sentences": len(rows),
        "tokens": T,
        "tok_per_sentence": T / len(rows),
        "tok_per_word": T / sum(r["words"] for r in rows),
        "tok_per_grapheme": T / sum(r["graphemes"] for r in rows),
        "bytes_per_token": sum(r["bytes"] for r in rows) / T,
    }


def premium(rows, ref_rows, n_boot=2000, seed=0):
    """
    Parallel-sentence token premium vs the reference language:
        sum(tokens_lang) / sum(tokens_ref)   over the SAME sentences.
    95% CI by paired bootstrap over sentences (resample sentence ids, keep pairs).
    """
    assert len(rows) == len(ref_rows), "corpora are not line-parallel"
    a = [r["tokens"] for r in rows]
    b = [r["tokens"] for r in ref_rows]
    point = sum(a) / sum(b)
    rng = random.Random(seed)
    n = len(a)
    boots = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        boots.append(sum(a[i] for i in idx) / sum(b[i] for i in idx))
    boots.sort()
    return point, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", action="append", required=True, metavar="LANG=PATH")
    ap.add_argument("--tokenizer", default="gpt2")
    args = ap.parse_args()
    encode = load_tokenizer(args.tokenizer)

    data = {}
    for spec in args.corpus:
        lang, path = spec.split("=", 1)
        data[lang] = per_line_counts(read_lines(path), encode)
    ref = next(iter(data))

    print(f"tokenizer: {args.tokenizer}   reference: {ref}")
    print(f"{'lang':<6}{'tok/sent':>10}{'premium':>9}{'95% CI':>16}"
          f"{'tok/word':>10}{'tok/graph':>11}{'bytes/tok':>11}")
    for lang, rows in data.items():
        s = summarize(rows)
        p, lo, hi = premium(rows, data[ref])
        print(f"{lang:<6}{s['tok_per_sentence']:>10.1f}{p:>8.2f}x{f'[{lo:.2f}, {hi:.2f}]':>16}"
              f"{s['tok_per_word']:>10.2f}{s['tok_per_grapheme']:>11.3f}{s['bytes_per_token']:>11.2f}")


if __name__ == "__main__":
    main()
