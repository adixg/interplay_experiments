# N0.7 — First-error localization

Fraction of the gold topological order realized before the first divergence,
among flawed samples (corrected instrument; topo-order bug found by the code
reviewer was fixed and this experiment rerun — CACHE_VERSION 3).
Run: `python run.py`. Outputs: `results/first_error.csv`, `summary.json`.
Result (teachers, paired vs outcome, per-prompt): mixes delay the first error by
+5.1 to +6.2pp of the gold prefix (p<1e-3), strict only +2.3pp — consistent with
the dense-signal-completes-steps mechanism and the mixes' overall dominance.
