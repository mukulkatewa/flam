#!/usr/bin/env python3
"""
build_corpus.py -- build the A1 eval corpus from FLORES-200 (devtest split).

Why FLORES-200: it is *parallel* -- the same 1012 English sentences were
professionally translated into each language -- so "same meaning" is held
constant across languages. That is the property the v0 sample lacked.

Steps:
  1. download the official tarball (public, ~25 MB) to partA/data/raw/
  2. extract only the languages we need (devtest split, 1012 lines each)
  3. preprocess: strip trailing newline, Unicode NFC. Nothing else -- no
     lowercasing, no punctuation removal: we want text as a user would send it.
  4. sanity-check: equal line counts, no empty lines, write a manifest.

Usage:  .venv/bin/python partA/scripts/build_corpus.py
"""

import hashlib
import json
import os
import tarfile
import unicodedata
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(ROOT, "partA", "data", "raw")
OUT = os.path.join(ROOT, "partA", "data", "flores_devtest")
URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
SPLIT = "devtest"

LANGS = {  # our short code -> FLORES code
    "eng": "eng_Latn",
    "hin": "hin_Deva",
    "tam": "tam_Taml",  # Dravidian
    "kan": "kan_Knda",  # Dravidian
    "tel": "tel_Telu",  # Dravidian
    "mal": "mal_Mlym",  # Dravidian
    "ben": "ben_Beng",  # Indo-Aryan, Bengali script (used in Part C)
    "mar": "mar_Deva",  # Indo-Aryan, Devanagari like Hindi (used in Part C)
}


def main():
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    tgz = os.path.join(RAW, "flores200_dataset.tar.gz")
    if not os.path.exists(tgz):
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, tgz)

    manifest = {"source": URL, "split": SPLIT, "preprocessing": "strip + NFC", "files": {}}
    with tarfile.open(tgz) as tar:
        for short, code in LANGS.items():
            member = f"./flores200_dataset/{SPLIT}/{code}.{SPLIT}"
            raw = tar.extractfile(member).read().decode("utf-8")
            lines = [unicodedata.normalize("NFC", l.strip()) for l in raw.split("\n")]
            lines = [l for l in lines if l]  # drop the trailing empty line
            assert all(l for l in lines)
            path = os.path.join(OUT, f"{short}.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            text = "\n".join(lines)
            manifest["files"][short] = {
                "flores_code": code,
                "lines": len(lines),
                "whitespace_words": sum(len(l.split()) for l in lines),
                "codepoints": len(text) - (len(lines) - 1),
                "utf8_bytes": sum(len(l.encode()) for l in lines),
                "sha256": hashlib.sha256(text.encode()).hexdigest()[:16],
            }
            print(f"{short}: {len(lines)} lines -> {path}")

    counts = {m["lines"] for m in manifest["files"].values()}
    assert len(counts) == 1, f"not parallel! line counts {counts}"
    with open(os.path.join(OUT, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print("parallel check OK:", counts.pop(), "lines per language")


if __name__ == "__main__":
    main()
