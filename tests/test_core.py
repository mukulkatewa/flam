"""
Fast regression tests for the facts the write-ups depend on.
Run: .venv/bin/python -m unittest discover -s tests -v
(Needs the GPT-2 encoding, which tiktoken downloads once; no HuggingFace models.)
"""

import csv
import os
import sys
import unicodedata
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "starter_kit"))
sys.path.insert(0, os.path.join(ROOT, "partA", "scripts"))

import fertility as v0  # noqa: E402  original script
import fertility_v1 as v1  # noqa: E402
from audit_v0 import measure, read_raw  # noqa: E402

SAMPLE = os.path.join(ROOT, "starter_kit", "corpus_sample")
LOG = os.path.join(ROOT, "starter_kit", "bench", "bench_log.csv")


class TestV0Reproduction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enc = v0.load_tokenizer("gpt2")
        cls.eng = v0.read_lines(f"{SAMPLE}/eng_sample.txt")
        cls.hin = v0.read_lines(f"{SAMPLE}/hin_sample.txt")

    def test_reproduces_report_v0(self):
        fe, ce = v0.analyze(self.eng, self.enc)
        fh, ch = v0.analyze(self.hin, self.enc)
        self.assertEqual((round(fe, 2), round(ce, 3)), (1.27, 0.226))
        self.assertEqual((round(fh, 2), round(ch, 3)), (7.45, 1.579))
        self.assertEqual(round(fh / fe, 2), 5.89)

    def test_ablation_harness_defaults_equal_v0(self):
        for lines in (self.eng, self.hin):
            self.assertAlmostEqual(measure(lines, self.enc)[0], v0.analyze(lines, self.enc)[0], places=12)
            self.assertAlmostEqual(measure(lines, self.enc)[1], v0.analyze(lines, self.enc)[1], places=12)

    def test_f1_split_space_creates_phantom_words(self):
        self.assertEqual("a  b".split(" "), ["a", "", "b"])
        self.assertEqual(len("a  b".split()), 2)

    def test_f2_lowercasing_changes_english_not_hindi(self):
        self.assertNotEqual(len(self.enc("NASA")), len(self.enc("nasa")))
        self.assertTrue(all(l == l.lower() for l in self.hin))

    def test_h1_nfc_is_noop_on_sample(self):
        nfc_off = read_raw(f"{SAMPLE}/hin_sample.txt", nfc=False)
        self.assertEqual(nfc_off, [unicodedata.normalize("NFC", l) for l in nfc_off])


class TestPremium(unittest.TestCase):
    def test_premium_is_ratio_of_totals(self):
        # totals 40 vs 40 -> 1.0; a mean of per-line ratios would give (3 + 1/3) / 2 = 1.67
        rows = [{"tokens": 30}, {"tokens": 10}]
        ref = [{"tokens": 10}, {"tokens": 30}]
        p, lo, hi = v1.premium(rows, ref, n_boot=200)
        self.assertAlmostEqual(p, 1.0)
        self.assertLessEqual(lo, p)
        self.assertLessEqual(p, hi)

    def test_premium_requires_parallel(self):
        with self.assertRaises(AssertionError):
            v1.premium([{"tokens": 1}], [{"tokens": 1}, {"tokens": 1}])


class TestCapacity(unittest.TestCase):
    def test_kv_bytes_per_token(self):
        self.assertEqual(2 * 28 * 8 * 128 * 2, 114_688)

    def test_max_sequences(self):
        pool = 24e9 * 0.92 - 4.2e9 * 2 - 1.6e9
        self.assertAlmostEqual(pool / (114_688 * 4096), 25.715, places=2)

    def test_reported_tok_s_counts_prompt_plus_generated(self):
        with open(LOG) as f:
            for r in csv.DictReader(f):
                b, p, g = int(r["batch_size"]), int(r["prompt_len"]), int(r["gen_len"])
                got = float(r["reported_tok_s"]) * float(r["wall_clock_s"])
                self.assertAlmostEqual(got / (b * (p + g)), 1.0, delta=0.001)

    def test_kv_model_predicts_every_row(self):
        """Util and preemptions on all 13 rows from the spec alone (sequence length = prompt + gen)."""
        pool = 24e9 * 0.92 - 4.2e9 * 2 - 1.6e9
        with open(LOG) as f:
            for r in csv.DictReader(f):
                b = int(r["batch_size"])
                fit = pool / (114_688 * (int(r["prompt_len"]) + int(r["gen_len"])))
                self.assertEqual(int(r["preempted_seqs"]), max(0, b - int(fit)))
                self.assertAlmostEqual(min(b, int(fit)) / fit, float(r["kv_cache_util"]), delta=0.006)


if __name__ == "__main__":
    unittest.main()
