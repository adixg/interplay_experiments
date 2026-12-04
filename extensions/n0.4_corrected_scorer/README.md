# N0.4 — Corrected scorer ("verifier v2"): the measurement instrument

Validates and applies the letter-collision correction to all 640k samples.
Gates: (A) corrected gold self-scoring = 100%; (B) reproduces the E4 audit's
corrected metrics; (C) relettering demonstration — semantics-preserving variable
renames break the ORIGINAL scorer on 34–43% of gold solutions, the corrected one on 0%.
Run: `python run.py`. Outputs: `results/corrected_tables.csv` (orig vs corrected,
all runs/bands), `results/summary.json` (gates + corrected paired hacking ladder).
Key result: the corrected verifier revises E4's fine ordering — process variants tie
on hacking; dense mixes dominate strict on pass@1 (see extensions/README.md #1).
