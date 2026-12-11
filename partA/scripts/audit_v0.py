#!/usr/bin/env python3
"""
audit_v0.py -- one-flaw-at-a-time ablation of starter_kit/fertility.py

Idea: start from the *exact* v0 computation (reproduces REPORT_v0: eng 1.27,
hin 7.45, ratio 5.89x), then flip ONE design decision at a time and report
how each number moves. A claimed flaw is only kept if flipping it moves the
numbers; the "suspicious but harmless" candidate must move them by ~0.

Usage (from repo root):
    .venv/bin/python partA/scripts/audit_v0.py
    .venv/bin/python partA/scripts/audit_v0.py --tokenizer hf:bigscience/bloom
"""

import argparse
import os
import sys
import unicodedata

import regex  # third-party `regex` supports \X (extended grapheme clusters)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "starter_kit"))
import fertility as v0  # noqa: E402  (the untouched original script)

ENG = os.path.join(ROOT, "starter_kit", "corpus_sample", "eng_sample.txt")
HIN = os.path.join(ROOT, "starter_kit", "corpus_sample", "hin_sample.txt")


def read_raw(path, nfc=True):
    """Same as v0.read_lines but NFC can be switched off."""
    out = []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if nfc:
                line = unicodedata.normalize("NFC", line)
            out.append(line)
    return out


def measure(lines, encode, *, lower=True, split="space", agg="mean_of_ratios",
            char_unit="codepoint"):
    """
    Generalised version of v0.analyze with each decision exposed as a switch.
    The default arguments reproduce v0.analyze exactly.

    lower     : True  -> line.lower() before tokenizing (v0 behaviour)
    split     : "space" -> line.split(" ") (v0)   | "ws" -> line.split()
    agg       : "mean_of_ratios" -> average of per-line ratios (v0)
                "ratio_of_sums"  -> total tokens / total words
    char_unit : "codepoint" (v0, len(str)) | "grapheme" (\\X) | "byte" (UTF-8)
    """
    toks, words, chars = [], [], []
    for line in lines:
        if lower:
            line = line.lower()
        t = len(encode(line))
        w = len(line.split(" ")) if split == "space" else len(line.split())
        if char_unit == "codepoint":
            c = len(line)
        elif char_unit == "grapheme":
            c = len(regex.findall(r"\X", line))
        else:
            c = len(line.encode("utf-8"))
        toks.append(t); words.append(w); chars.append(c)

    if agg == "mean_of_ratios":
        fert = sum(t / w for t, w in zip(toks, words)) / len(toks)
        tpc = sum(t / c for t, c in zip(toks, chars)) / len(toks)
    else:
        fert = sum(toks) / sum(words)
        tpc = sum(toks) / sum(chars)
    return fert, tpc, sum(toks), sum(words), sum(chars)


def row(name, eng, hin):
    print(f"{name:<44}{eng[0]:>7.3f}{hin[0]:>7.3f}{hin[0]/eng[0]:>8.3f}x"
          f"{eng[1]:>8.3f}{hin[1]:>8.3f}{hin[1]/eng[1]:>8.3f}x")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="gpt2")
    args = ap.parse_args()
    enc = v0.load_tokenizer(args.tokenizer)

    eng, hin = read_raw(ENG), read_raw(HIN)

    # sanity: our generalised measure() with defaults == original v0.analyze()
    assert abs(measure(eng, enc)[0] - v0.analyze(eng, enc)[0]) < 1e-12
    assert abs(measure(hin, enc)[0] - v0.analyze(hin, enc)[0]) < 1e-12

    print(f"tokenizer: {args.tokenizer}")
    print(f"{'variant (one change vs v0)':<44}{'eng':>7}{'hin':>7}{'ratio':>9}"
          f"{'eng/c':>8}{'hin/c':>8}{'ratio':>9}")
    print(f"{'':<44}{'---- tok/word ----':>23}{'---- tok/char ----':>25}")

    base = dict()
    row("V0  baseline (reproduces REPORT_v0)", measure(eng, enc, **base), measure(hin, enc, **base))
    row("F1  split(' ') -> split()", measure(eng, enc, split="ws"), measure(hin, enc, split="ws"))
    row("F2  no .lower()", measure(eng, enc, lower=False), measure(hin, enc, lower=False))
    row("F3  ratio-of-sums aggregation", measure(eng, enc, agg="ratio_of_sums"),
        measure(hin, enc, agg="ratio_of_sums"))
    row("F4a chars = grapheme clusters", measure(eng, enc, char_unit="grapheme"),
        measure(hin, enc, char_unit="grapheme"))
    row("F4b chars = UTF-8 bytes", measure(eng, enc, char_unit="byte"),
        measure(hin, enc, char_unit="byte"))
    e_nonfc, h_nonfc = read_raw(ENG, nfc=False), read_raw(HIN, nfc=False)
    row("H1  NFC off (expected: no change)", measure(e_nonfc, enc), measure(h_nonfc, enc))
    allfix = dict(lower=False, split="ws", agg="ratio_of_sums")
    row("ALL F1+F2+F3 fixed", measure(eng, enc, **allfix), measure(hin, enc, **allfix))

    # ---- extra evidence -------------------------------------------------
    print("\n-- F1 detail: lines where split(' ') != split() --")
    for lang, lines in (("eng", eng), ("hin", hin)):
        for i, l in enumerate(lines, 1):
            if len(l.split(" ")) != len(l.split()):
                print(f"  {lang} line {i}: split(' ')={len(l.split(' '))} "
                      f"split()={len(l.split())}  parts={l.split(' ')}")

    print("\n-- F2 detail: English lines whose token count changes with lowercasing --")
    dec = None  # token-level view only for tiktoken encodings
    if args.tokenizer in ("gpt2", "o200k_base"):
        import tiktoken
        dec = tiktoken.get_encoding(args.tokenizer)
    for i, l in enumerate(eng, 1):
        a, b = len(enc(l)), len(enc(l.lower()))
        if a != b:
            print(f"  eng line {i}: original={a} lowered={b}  {l!r}")
            if dec is not None:  # show exactly which pieces differ
                ta = [dec.decode([t]) for t in enc(l)]
                tb = [dec.decode([t]) for t in enc(l.lower())]
                print(f"      cased  : {ta}")
                print(f"      lowered: {tb}")
    nh = sum(1 for l in hin if l != l.lower())
    print(f"  hin lines changed by .lower(): {nh} (Devanagari has no case)")

    print("\n-- H1 detail: does NFC change any byte of the input files? --")
    for lang, path in (("eng", ENG), ("hin", HIN)):
        t = open(path, encoding="utf-8").read()
        print(f"  {lang}: NFC(text)==text -> {unicodedata.normalize('NFC', t) == t}")
    # Show NFC is *useful*, not just harmless: the file spells फ़ as फ + U+093C (nukta).
    # Real-world text often uses the single precomposed code point U+095E instead.
    # Same visible text, different code points -> different tokens, unless normalised.
    pre = [l.replace("फ़", "फ़") for l in h_nonfc]  # फ़ -> precomposed
    n_changed = sum(a != b for a, b in zip(pre, h_nonfc))
    t_orig = sum(len(enc(l)) for l in h_nonfc)
    t_pre = sum(len(enc(l)) for l in pre)
    t_pre_nfc = sum(len(enc(unicodedata.normalize("NFC", l))) for l in pre)
    print(f"  precomposed-nukta copy ({n_changed} lines differ): tokens original={t_orig} "
          f"precomposed, no NFC={t_pre}  precomposed + NFC={t_pre_nfc}")

    print("\n-- Report claim 'tok/char independently confirms tok/word' --")
    for lang, lines in (("eng", eng), ("hin", hin)):
        _, _, T, W, C = measure(lines, enc, agg="ratio_of_sums")
        print(f"  {lang}: tokens={T} words={W} codepoints={C} chars/word={C/W:.2f}")
    print("  Both metrics share the numerator (tokens); tok/char = tok/word / (chars/word).")

    print("\n-- C3 detail: code points per grapheme cluster (what len() counts vs what a reader sees) --")
    for lang, lines in (("eng", eng), ("hin", hin)):
        cp = sum(len(l) for l in lines)
        gr = sum(len(regex.findall(r"\X", l)) for l in lines)
        print(f"  {lang}: code points={cp} graphemes={gr} -> {cp / gr:.2f} code points per grapheme")

    # H2: v0 passes add_special_tokens=False to HF tokenizers. Looks like it drops tokens; check.
    print("\n-- H2: add_special_tokens=False (v0, HF tokenizers) vs True, Llama-3, sample --")
    sys.path.insert(0, HERE)
    from fertility_v1 import load_tokenizer  # pinned revision
    spec = "hf:NousResearch/Meta-Llama-3-8B"
    for flag in (False, True):
        e2 = load_tokenizer(spec, add_special_tokens=flag)
        fe = measure(eng, e2, lower=False, split="ws", agg="ratio_of_sums")
        fh = measure(hin, e2, lower=False, split="ws", agg="ratio_of_sums")
        print(f"  add_special_tokens={flag!s:<5}: eng tokens={fe[2]} hin tokens={fh[2]} "
              f"tok/word eng={fe[0]:.3f} hin={fh[0]:.3f} ratio={fh[0] / fe[0]:.3f}x")


if __name__ == "__main__":
    main()
