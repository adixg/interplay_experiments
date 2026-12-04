# N0.2 — What makes a problem hackable?

Weighted-binomial logistic regression (IRLS) of P(invalid reasoning | correct
answer) on gold-graph structure, corrected labels, op fixed effects, bootstrap CIs.
Includes the N0.6 secondary analysis. Run: `python run.py`.
Outputs: `results/coefficients.csv`, `results/n06_hacking_vs_solvability.csv`.
Result: reverse/equation-mode problems dominate hackability (log-odds 1–3.6);
process rewards halve forward-mode hacking but barely touch reverse mode —
process supervision's blind spot is where answers are cheapest without valid chains.
Caveats: FE dimensionality varies with label filtering (ridge-stabilized); residual
answer-guessability confound in reverse mode; corrected verifier cannot inspect the
equation-solving tail (stripped).
