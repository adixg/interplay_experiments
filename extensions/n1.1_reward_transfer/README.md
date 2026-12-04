# N1.1 — Reward design × contextual transfer (movie_festival_awards)

Does reasoning INTEGRITY survive transfer to a context with 0% exposure in
pre-training AND RL? 5 checkpoints × ops {4,8,12,16,20} × 200 × 64 ≈ 320k samples
(~1 GPU-h). Headline: the hacking ladder + answer-vs-strict gap on the unseen
context, corrected scorer, stratify by forward/reverse mode (per N0.2).
Cluster: `mkdir -p logs && sbatch generate.sbatch` → rsync `results/generations`
back → `python analyze.py` (includes the mandated garble check).
