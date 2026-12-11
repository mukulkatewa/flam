#!/usr/bin/env python3
"""
romanized_hindi.py -- what does romanised Hindi ("mujhe chai pasand hai") cost?

Data: Google Dakshina v1.0 (official GCS bucket), Hindi "romanized" split: Hindi
Wikipedia sentences, each typed in Latin script by native speakers, paired with the
native Devanagari sentence. We use the `test` split (native.txt / roman.txt, line-aligned).

Dakshina has no English side. So we measure, on the SAME sentences,
    R = tokens(romanised) / tokens(native Devanagari)
and then estimate a romanised-Hindi premium vs English by chaining
    premium_roman_vs_eng ~= R x premium_hin_vs_eng (from FLORES).
Assumption (stated, not proven): R measured on Dakshina's Wikipedia sentences
transfers to FLORES's Wikipedia-style sentences.

The archive is 2 GB; we stream it and stop once the Hindi files have been read,
so only ~1 MB is stored (partA/data/dakshina_hi/).

Usage: .venv/bin/python partA/scripts/romanized_hindi.py
"""

import os
import random
import sys
import tarfile
import unicodedata
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fertility_v1 import load_tokenizer, read_lines  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "partA", "data", "dakshina_hi")
FLORES = os.path.join(ROOT, "partA", "data", "flores_devtest")
URL = "https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar"
WANT = {
    "dakshina_dataset_v1.0/hi/romanized/hi.romanized.rejoined.test.native.txt": "native.txt",
    "dakshina_dataset_v1.0/hi/romanized/hi.romanized.rejoined.test.roman.txt": "roman.txt",
}
TOKENIZERS = ["gpt2", "o200k_base", "hf:NousResearch/Meta-Llama-3-8B", "hf:sarvamai/sarvam-1"]


def fetch():
    if all(os.path.exists(os.path.join(OUT, v)) for v in WANT.values()):
        return
    os.makedirs(OUT, exist_ok=True)
    print(f"streaming {URL} (stops after the Hindi files, ~2 min)", file=sys.stderr)
    got = 0
    with urllib.request.urlopen(URL) as r, tarfile.open(fileobj=r, mode="r|") as tar:
        for m in tar:
            if m.name in WANT:
                data = tar.extractfile(m).read().decode("utf-8")
                with open(os.path.join(OUT, WANT[m.name]), "w", encoding="utf-8") as f:
                    f.write(data)
                got += 1
                if got == len(WANT):
                    break
    assert got == len(WANT), "Hindi romanized files not found in archive"


def ratio_ci(a, b, n_boot=2000, seed=0):
    """sum(a)/sum(b) with a paired bootstrap 95% CI over sentences."""
    rng = random.Random(seed)
    n = len(a)
    boots = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        boots.append(sum(a[i] for i in idx) / sum(b[i] for i in idx))
    boots.sort()
    return sum(a) / sum(b), boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def main():
    fetch()
    native = [unicodedata.normalize("NFC", l.strip()) for l in open(os.path.join(OUT, "native.txt"), encoding="utf-8")]
    roman = [unicodedata.normalize("NFC", l.strip()) for l in open(os.path.join(OUT, "roman.txt"), encoding="utf-8")]
    assert len(native) == len(roman), "not line-aligned"
    pairs = [(n, r) for n, r in zip(native, roman) if n and r]
    print(f"Dakshina hi test: {len(pairs)} aligned sentence pairs")
    print(f"  example native: {pairs[0][0][:80]}")
    print(f"  example roman : {pairs[0][1][:80]}")
    eng = read_lines(os.path.join(FLORES, "eng.txt"))
    hin = read_lines(os.path.join(FLORES, "hin.txt"))

    print(f"\n{'tokenizer':<34}{'roman/native R':>15}{'95% CI':>16}"
          f"{'FLORES hin/eng':>16}{'=> roman/eng (est.)':>21}")
    for tk in TOKENIZERS:
        enc = load_tokenizer(tk)
        tn = [len(enc(n)) for n, _ in pairs]
        tr = [len(enc(r)) for _, r in pairs]
        R, lo, hi = ratio_ci(tr, tn)
        p_hin = sum(len(enc(l)) for l in hin) / sum(len(enc(l)) for l in eng)
        print(f"{tk:<34}{R:>14.2f}x{f'[{lo:.2f}, {hi:.2f}]':>16}{p_hin:>15.2f}x{R * p_hin:>20.2f}x")


if __name__ == "__main__":
    main()
