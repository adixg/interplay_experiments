# N2.1 — FLAGSHIP: Which verifier imperfections are Goodhartable?

Stochastic outcome-level verifier noise is known benign (arXiv 2510.00915,
2604.07666); the open question is SYSTEMATIC, exploitable, STEP-LEVEL imperfection.
Discoveries D1/D2: the released runs were trained answer-gated AND under the
letter-collision-noisy verifier — so "released" is itself an arm, and the clean
run does not exist yet. N0.4's finding (strict's uniqueness vanishes under the
corrected verifier) is the phenomenon to explain: success criterion = train under
the clean verifier and see whether the strict-vs-mix ranking changes.

Arms (× 2 seeds): clean_mix, clean_strict, fn15, fp15, bias (value-only verifier —
systematic/exploitable), attenuation control (clean, step_weight scaled to match
fn15's E[step component]); released checkpoints = the artifact-noise arm for free.
Files: ../common/reward_v2.py (standalone shim, faithful to the authors' reward
math incl. the answer gate), make_configs.py, calibrate_attenuation.py (local),
train_grid.sbatch (array job; prerequisites in its header). Evaluate offline with
the CLEAN corrected scorer only; in-training val metrics are noise-contaminated.
Smoking-gun probe after training under `bias`: do generated solutions exploit the
unchecked dimension (dependency structure drifts while values stay right)?
