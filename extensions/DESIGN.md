# Extensions — Final Design (post-debate, v2)

Two design-debate agents (a methodology red team and a novelty/literature agent)
reviewed the original EXTENSIONS.md program before implementation. This file is the
binding design: what changed, what was killed, and the per-experiment specs the code
implements. (Full debate outputs are summarized here; the original proposal remains
in `../experiment4/EXTENSIONS.md`.)

## Decisive discoveries from the debate

**D1 — The released mixed rewards are ANSWER-GATED** (`verl/reward_fn.py`:
`if outcome_reward < 1.0: reward = 0.0`; verified directly). As trained:
`R = 1[answer]·(α + (1−α)·R_pv)` — not the paper's Eq. 3. The literal ungated mix
was never trained → N2.2's ungated arms are genuinely novel. (Both reports corrected.)

**D2 — Training rewards used the artifact-noisy verifier** (same `compare()` code
path). The released process runs are therefore already "systematic-FN-noise" runs; a
clean-verifier process-reward run does not exist → it becomes an *arm* of N2.1, not
its control baseline.

**D3 — Config verification**: outcome = `compute_score` (pure answer match) —
resolves the guide's open question; 0.2/0.8 and strict configs verified;
0.5/0.5 yaml absent (weights remain assumed).

**Literature repositioning (novelty agent):** stochastic outcome-level verifier
noise is already studied (arXiv 2510.00915; 2604.07666 shows ≤15% stochastic noise
is benign; 2601.12748 for PRM label noise). The open novelty is **systematic /
exploitable step-level imperfection vs stochastic noise** — "which verifier
imperfections are Goodhartable?" Diversity-collapse under RLVR is well documented
(2606.15455, 2605.00365, 2509.07430) — our novelty is *structural diversity of
verified-correct solutions* × *reward composition*. Weight interpolation must cite
Rewarded Soups (2306.04488) as the method; novelty = integrity metric, extrapolation
α>1, vector transfer, ground-truth verifier.

## Final experiment roster

| ID | Status | Key fixes adopted |
|---|---|---|
| N0.4 corrected scorer | **run first** (hard dependency of N0.1/0.2/0.5/0.7, N1.x evals) | gold self-scoring validation gate: corrected scorer must score every gold solution perfect; also report the original scorer's gold-vs-gold rate (the killer artifact demo) |
| N0.3 self-consistency | run (scorer-independent) | normalized numeric voting (fractions/commas, 1e-9 binning), abstain + deterministic tie-break, **wrong-answer entropy** as the mechanistic confound-free statistic (vote dividend has a ceiling confound) |
| N0.1 diversity | run | canonicalized structures from the CORRECTED parse (names + name-pair edges, values dropped), diversity of {all, answer-correct, strict-correct} samples, empty-parse share reported separately, distinct-4-gram instead of self-BLEU, mean-steps covariate |
| N0.2 hackability | run | corrected labels only (original labels are 34–87% artifact → would learn letter-collision propensity), weighted binomial GLM `P(¬perfect | answer-correct)` with weights `n_answer_correct`, op fixed effects + per-op views; features from gold graphs (depth, fan-in, width, leaves, mode, answer magnitude, gold length); the cross-variant coefficient *shift* is the result. Absorbs N0.6 as a secondary analysis (problem-level hacking vs strict solvability) |
| N0.5 train- vs test-time supervision | run (new, from debate) | with corrected verdicts: verifier-filtered best-of-n for the outcome model at n ∈ {1..64} vs the strict-trained model's pass@1/hacking → the "exchange rate" of train-time process reward in test-time samples |
| N0.6 hacking→failure | folded into N0.2 (stub README) | standalone version underpowered (n=10 runs at model level) |
| N0.7 first-error localization | run | corrected parse; fraction of gold topological order realized before first divergence; tests "process rewards delay the first error" |
| N1.1 reward × transfer | codegen (GPU) | movie_festival_awards, ops {4,8,12,16,20} × 200 × 64 × 5 ckpts ≈ 320k samples ≈ 1 GPU-h; headline = hacking ladder on a 0%-exposure context; corrected scorer for all reported numbers; garble check (empty-answer share + 20 raw dumps) |
| N1.2 integrity arithmetic | codegen (GPU) | fp32 merge of bf16 endpoints; assert identical tensor key sets; α ∈ {0.25,0.5,0.75,1.25,1.5} on TWO independent lines (outcome→strict AND outcome→mix_0.2_0.8) — monotonicity on both defeats the seed-noise confound; α∈{0,1} reuse E4 generations + mandatory endpoint smoke; teachers full grid; resp-length degeneration canary |
| N1.3 large-k crossover | codegen (GPU, lowest Tier-1 priority) | shrunk: {base, outcome, strict} × ops {12,20} × 150 problems × k=1024 ≈ 920k ≈ 2 h; corrected scorer mandatory; report strict vs answer-only crossover-k separately |
| N2.1 verifier noise (flagship) | codegen (training) | reframed arms: {released=artifact-noise (free), clean 0.2/0.8, clean strict, +FN15, +FP15, +BIAS(value-only verifier), attenuation-control (clean, step_weight scaled to match noisy E[step])} × 2 seeds; injection via `custom_reward_function.path` → our shim corrupting the compare() report (per-(sample,node) seeded draws); offline eval on the clean corrected scorer (disjoint code path); in-training val metrics are contaminated — never cite them |
| N2.2 dense vs gated | codegen (training) | arms: dense-ungated `R_pv` only; **ungated literal Eq. 3 at α=0.2 (never trained by the authors — D1)**; released gated 0.2/0.8 + strict are free comparisons; log solution length/step-count training dynamics; length-bonus arm dropped |
| N2.3 curricula | **killed** (design stub only) | 200 steps too short for schedule separation; budget better spent on N2.1/N2.2 |

## Shared infrastructure (implemented in `common/`)

- `e4lib.py` — validated loaders (op, __idx mod 200, rank) + paired bootstrap +
  numeric answer parsing + constants. Every experiment imports this; none re-derive
  pairing.
- `corrected_scorer.py` — verifier v2 (tail-strip correction validated in the E4
  audit), per-run cached `corr_perfect` flags; gold self-scoring validation lives in
  N0.4 and gates everything downstream.
- `vendor/solution_dependency_graph.py` — authors' parser, vendored (MIT),
  so extensions are self-contained.
- `data/` — the 10 val files (both contexts × 5 ops); N1.1 fetches movie_festival.

## Execution order

common → N0.4 (validation gate) → N0.3 → N0.1 → N0.2(+N0.6) → N0.5 → N0.7 →
Tier-1 codegen → Tier-2 codegen → reviewer battle over all code → run Tier 0 → results.
