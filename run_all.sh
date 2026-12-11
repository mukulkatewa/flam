#!/usr/bin/env bash
# Reproduce every number in the submission. ~2-4 min (first run downloads FLORES + tokenizers).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
D=partA/data/flores_devtest

echo "== unit tests";        $PY -m unittest discover -s tests

echo "== v0 reproduction (expect eng 1.27 / hin 7.45 / 5.89x)"
(cd starter_kit && ../$PY fertility.py --corpus eng=corpus_sample/eng_sample.txt --corpus hin=corpus_sample/hin_sample.txt --tokenizer gpt2)

echo "== A2 ablation";        $PY partA/scripts/audit_v0.py 2>/dev/null | tee partA/results/audit_v0_gpt2.txt
echo "== A1 corpus";          $PY partA/scripts/build_corpus.py
echo "== A3 corrected";       : > partA/results/corrected_flores.txt
for t in gpt2 o200k_base hf:NousResearch/Meta-Llama-3-8B hf:sarvamai/sarvam-1; do
  $PY partA/scripts/fertility_v1.py --tokenizer "$t" \
    --corpus eng=$D/eng.txt --corpus hin=$D/hin.txt --corpus tam=$D/tam.txt \
    --corpus kan=$D/kan.txt --corpus tel=$D/tel.txt --corpus mal=$D/mal.txt --corpus ben=$D/ben.txt --corpus mar=$D/mar.txt \
    2>/dev/null | tee -a partA/results/corrected_flores.txt
  echo | tee -a partA/results/corrected_flores.txt
done
echo "== A3 denominators";    $PY partA/scripts/denominators.py 2>/dev/null
echo "== A2 sample size";     $PY partA/scripts/sample_size.py | tee partA/results/sample_size.txt
echo "== A2 F3 on FLORES";   $PY partA/scripts/aggregation_flores.py 2>/dev/null | tee partA/results/aggregation_flores.txt
echo "== A2 F2 on FLORES";   $PY partA/scripts/lowercase_flores.py 2>/dev/null | tee partA/results/f2_lowercase_flores.txt
echo "== A3 routing robustness"; $PY partA/scripts/routing_robustness.py 2>/dev/null | tee partA/results/routing_robustness.txt
echo "== A3 romanised Hindi"; $PY partA/scripts/romanized_hindi.py 2>/dev/null | tee partA/results/romanized_hindi.txt
echo "== B";                  $PY partB/capacity.py | tee partB/capacity_output.txt
