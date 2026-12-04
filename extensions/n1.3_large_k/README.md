# N1.3 — Large-k crossover on the integrity dimension

{base, outcome, strict} × teachers ops {12,20} × 150 problems × k=1024. Does
outcome-only (or base, per N0.1's exploration-pruning finding) catch up with
process-trained models at large k on CERTIFIED accuracy? Reports strict vs
answer-only crossover k* separately (their divergence is the novel statistic).
Cluster: `mkdir -p logs && sbatch generate.sbatch` → `python analyze.py` locally.
