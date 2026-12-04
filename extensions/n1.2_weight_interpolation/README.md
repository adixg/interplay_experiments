# N1.2 — Integrity arithmetic (weight interpolation between reward variants)

θ(α) = θ_outcome + α(θ_B − θ_outcome) on two independent lines (B = strict and
B = mix_0.2_0.8; monotonicity on BOTH defeats the single-seed confound), α ∈
{0.25,0.5,0.75,1.25,1.5}; endpoints reuse E4 generations. Rewarded Soups
(arXiv 2306.04488) is the method prior; novelty = integrity metric, extrapolation
α>1, ground-truth verifier. Cluster: `python merge.py` runs inside
`sbatch generate.sbatch` (includes endpoint-reconstruction gates + midpoint smoke);
then `python analyze.py` locally (corrected scoring, degeneration canary).
