# AI usage

Tool: Claude Code (Claude Opus), used as a pair-programmer in the terminal.

## Where AI did the work
- **Scripts:** first drafts of all scripts in `partA/scripts/` and `partB/capacity.py` were written by Claude; I ran them, read them, and kept the ones whose output I could reproduce.
- **Suspicion list for `fertility.py`** came out of a first read-through with Claude; every item was then tested with a one-change ablation before it went in the report.
- **First drafts** of `partA/README.md`, `partA/memo.md`, `partB/answers.md`, `partC/memo.md`.
- **Part C** arithmetic (FLOPs, reviewer throughput) was proposed by Claude; the assumptions are listed explicitly in the memo so they can be challenged.

## Where AI was wrong or misleading (caught and fixed — see NOTEBOOK step 11)
- Claimed "~4 of 10 sample lines share a topic" — wrong on re-reading (5, with only line 3 aligned).
- Wrote "romanised Hindi tokenizes near English cost" in the memo with **no measurement** behind it. Removed; kept only as an unmeasured caveat. This is exactly the "confident claim without evidence" the brief warns about.
- Arithmetic slip: said the GiB reading predicts 3/19 preemptions; it is 4/20.
- Said bench rows matched "to <0.01%"; one row is 0.024%.
- Proposed an NFD experiment to show NFC is useful; it showed nothing, because the Devanagari nukta stays decomposed under NFC (dead end, NOTEBOOK step 4).
- Invented minute-level timestamps for the first notebook draft; replaced with step numbers because the times weren't real.
- Initial expectation (mine and the AI's) that lowercasing would *reduce* English tokens was wrong — measured +3.5% on FLORES.

## What I verified myself
<!-- FILL THIS IN YOURSELF, honestly, before submitting. Examples:
- Re-ran every script from a clean venv and got the same numbers.
- Did the KV-cache arithmetic by hand on paper.
- Read fertility.py line by line and can explain each bug without notes.
- Anything you did NOT verify: say so. -->
