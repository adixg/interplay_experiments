# N2.2 — Dense vs gated process rewards (the paper's Eq. 3 was never trained)

Discovery D1: the released mixes are answer-gated — wrong-answer rollouts never
receive the dense process signal the paper's Eq. 3 implies. Arms (clean verifier,
2 seeds): ungated_eq3 (the literal paper design), dense_only (R_pv alone);
gated clean arm shared with N2.1. Hypothesis (E4 §3.3 + N0.7): gating causes the
missing-step pathology; dense ungated signal completes steps. Track response-length
training dynamics. Files: make_configs.py, train_grid.sbatch (same prerequisites
as N2.1). Evaluate offline with the clean corrected scorer.
