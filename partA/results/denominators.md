# Indic token premium vs English, by denominator (FLORES-200 devtest, 1012 sents)

Cell = (tokens/denominator for lang) / (tokens/denominator for eng). 1.00 = same cost as English.


## gpt2

| lang | per word | per grapheme | per byte | **per parallel sentence** |
|---|---|---|---|---|
| eng | 1.00 | 1.00 | 1.00 | **1.00** |
| hin | 6.34 | 11.39 | 2.90 | **7.42** |
| tam | 20.28 | 20.56 | 4.87 | **15.54** |
| kan | 18.48 | 19.84 | 4.78 | **13.58** |
| tel | 16.77 | 22.35 | 4.84 | **12.97** |
| mal | 22.24 | 25.19 | 4.86 | **15.16** |
| ben | 10.78 | 15.53 | 3.64 | **9.61** |
| mar | 9.03 | 12.91 | 2.92 | **7.86** |

## o200k_base

| lang | per word | per grapheme | per byte | **per parallel sentence** |
|---|---|---|---|---|
| eng | 1.00 | 1.00 | 1.00 | **1.00** |
| hin | 1.34 | 2.41 | 0.62 | **1.57** |
| tam | 2.58 | 2.62 | 0.62 | **1.98** |
| kan | 2.68 | 2.87 | 0.69 | **1.97** |
| tel | 2.49 | 3.32 | 0.72 | **1.93** |
| mal | 2.87 | 3.25 | 0.63 | **1.96** |
| ben | 1.92 | 2.77 | 0.65 | **1.71** |
| mar | 2.09 | 2.98 | 0.67 | **1.82** |

## hf:NousResearch/Meta-Llama-3-8B

| lang | per word | per grapheme | per byte | **per parallel sentence** |
|---|---|---|---|---|
| eng | 1.00 | 1.00 | 1.00 | **1.00** |
| hin | 2.15 | 3.87 | 0.99 | **2.52** |
| tam | 9.98 | 10.12 | 2.40 | **7.65** |
| kan | 12.05 | 12.93 | 3.12 | **8.86** |
| tel | 10.72 | 14.29 | 3.10 | **8.29** |
| mal | 13.11 | 14.85 | 2.87 | **8.94** |
| ben | 6.56 | 9.44 | 2.21 | **5.84** |
| mar | 3.22 | 4.60 | 1.04 | **2.80** |

## hf:sarvamai/sarvam-1

| lang | per word | per grapheme | per byte | **per parallel sentence** |
|---|---|---|---|---|
| eng | 1.00 | 1.00 | 1.00 | **1.00** |
| hin | 0.97 | 1.74 | 0.44 | **1.13** |
| tam | 1.51 | 1.53 | 0.36 | **1.16** |
| kan | 1.65 | 1.77 | 0.43 | **1.21** |
| tel | 1.49 | 1.99 | 0.43 | **1.15** |
| mal | 1.99 | 2.25 | 0.44 | **1.36** |
| ben | 1.26 | 1.81 | 0.42 | **1.12** |
| mar | 1.23 | 1.76 | 0.40 | **1.07** |

## F1 (split(' ') vs split()) on FLORES

| lang | lines with double space | split(' ') words | split() words | inflation |
|---|---|---|---|---|
| eng | 0 | 21901 | 21901 | +0.00% |
| hin | 6 | 25649 | 25643 | +0.02% |
| tam | 75 | 16875 | 16775 | +0.60% |
| kan | 208 | 16477 | 16100 | +2.34% |
| tel | 136 | 17177 | 16938 | +1.41% |
| mal | 54 | 15001 | 14930 | +0.48% |
| ben | 71 | 19586 | 19506 | +0.41% |
| mar | 57 | 19127 | 19046 | +0.43% |

## Code points per whitespace word (tests REPORT_v0's root-cause claim)

| lang | code points | words | code points / word |
|---|---|---|---|
| eng | 131966 | 21901 | 6.03 |
| hin | 131180 | 25643 | 5.12 |
| tam | 154131 | 16775 | 9.19 |
| kan | 138027 | 16100 | 8.57 |
| tel | 132465 | 16938 | 7.82 |
| mal | 149332 | 14930 | 10.00 |
| ben | 130391 | 19506 | 6.68 |
| mar | 133051 | 19046 | 6.99 |
