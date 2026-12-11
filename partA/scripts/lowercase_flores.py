#!/usr/bin/env python3
"""
lowercase_flores.py -- bug F2 (v0's .lower()) re-measured on the FLORES corpus.

Does lowercasing change token counts at scale, and in which direction does it
move the Hindi/English premium?

Usage: .venv/bin/python partA/scripts/lowercase_flores.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fertility_v1 import load_tokenizer, read_lines  # noqa: E402

D = os.path.abspath(os.path.join(HERE, "..", "data", "flores_devtest"))


def main():
    eng = read_lines(f"{D}/eng.txt")
    hin = read_lines(f"{D}/hin.txt")
    for tk in ["gpt2", "hf:NousResearch/Meta-Llama-3-8B"]:
        enc = load_tokenizer(tk)
        te = sum(len(enc(l)) for l in eng)
        tel = sum(len(enc(l.lower())) for l in eng)
        th = sum(len(enc(l)) for l in hin)
        thl = sum(len(enc(l.lower())) for l in hin)
        print(f"F2 on FLORES [{tk}] eng tokens cased={te} lowered={tel} "
              f"({100 * (tel - te) / te:+.2f}%); hin cased={th} lowered={thl}; "
              f"hin/eng premium cased={th / te:.3f} lowered={thl / tel:.3f}")


if __name__ == "__main__":
    main()
