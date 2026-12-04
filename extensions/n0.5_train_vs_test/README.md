# N0.5 — Train-time process reward vs test-time verification

Verifier-certified best-of-n (unbiased subset estimator) for every model vs the
process-trained models' certified@1. Run: `python run.py`.
Outputs: `results/curves.csv`, `results/exchange_rates.json`.
Result: n* = 2 — two gold-verifier-filtered samples from the outcome model match
any process-trained model's single-sample certified accuracy (base needs n* = 6 to
match outcome, so the scale is calibrated, not degenerate). Gold verifier ⇒ lower
bound for deployable verifiers; 100M/synthetic scope caveat.
