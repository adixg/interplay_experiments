# E4 Extensions — Research Program

Original proposal: `../experiment4/EXTENSIONS.md`. Binding post-debate design:
`DESIGN.md` (two design-debate agents + three discoveries D1–D3). Every experiment
was implemented against that design, reviewed by adversarial code/results agents,
and Tier 0 has been **run** — results live in each folder's `results/`.

## Status

| Folder | What it answers | Status |
|---|---|---|
| `common/` | validated loaders, paired bootstrap, corrected ("v2") verifier, training reward module | done; reviewer-audited |
| `n0.4_corrected_scorer/` | the measurement instrument + artifact quantification | **RUN** — gates pass; relettered gold: original scorer 57–66% vs corrected 100% |
| `n0.3_self_consistency/` | does reward design change voting gains? | **RUN** — no (RL-generic); verifier-filtered voting dominates (+11–17pp) |
| `n0.1_diversity/` | exploration pruning by reward design | **RUN** — teachers: base 30.5 → outcome 13.1 → process ~10 distinct structures |
| `n0.2_hackability/` | what makes a problem hackable (+ N0.6 secondary) | **RUN** — reverse-mode dominates; process rewards halve forward-mode hacking, barely touch reverse |
| `n0.5_train_vs_test/` | train-time process reward vs test-time verification | **RUN** — exchange rate n\*=2 (base→outcome calibration n\*=6) |
| `n0.7_first_error/` | do process rewards delay the first error? | **RUN** (after topo-order fix) — mixes +5–6pp, strict +2.3pp, all p<10⁻³ |
| `n0.6_hacking_predicts/` | folded into N0.2 (stub) | see `n0.2/results/n06_*.csv` |
| `n1.1_reward_transfer/` | does reasoning integrity transfer to a 0%-exposure context? | code ready — 1 GPU-h (`generate.sbatch` → `analyze.py`) |
| `n1.2_weight_interpolation/` | is integrity a steerable weight-space direction? | code ready — ~2 GPU-h (`merge.py` → `generate.sbatch` → `analyze.py`) |
| `n1.3_large_k/` | does outcome/base catch up at k=1024 on certified accuracy? | code ready — ~2 GPU-h |
| `n2.1_verifier_noise/` | FLAGSHIP: which verifier imperfections are Goodhartable? | training code ready (reward shim, config generator, calibration, array sbatch) |
| `n2.2_dense_vs_gated/` | the paper's literal Eq. 3 (never trained!) vs the gated release | training code ready |
| `n2.3_reward_curricula/` | killed (design stub) | stub |

## One script to run everything

```bash
# Tier 0 locally (~15 min cold, ~2 min warm); python needs pandas+numpy:
PYTHON=/path/to/python bash run_all.sh

# On PACE — also submit the three Tier-1 GPU jobs (re-run later for analyses):
bash run_all.sh --submit-tier1

# On PACE — also launch the Tier-2 training grids (prereqs are checked first):
bash run_all.sh --tier2
```

`run_all.sh` is idempotent and dependency-ordered (n0.4's instrument + gates run
first); it auto-runs any Tier-1 analysis whose generations are already back.
Requires `experiment4/results/{generations,graph_results}` on disk and the val data
in `common/data/` (bundled). Individual experiments can still be run via each
folder's `run.py` / `generate.sbatch` / `analyze.py`.

## Headline Tier-0 findings (reviewer-verified; details in each results/)

1. **The verifier regime decides which reward design looks best.** Released
   (noisy) scorer: strict looks uniquely best. Corrected scorer: the three process
   variants tie on hacking (−4.5pp vs outcome, p<10⁻³ each) and the dense mixes
   dominate strict on pass@1 (+3.1–3.5pp); strict ≈ outcome on accuracy. Zoo's
   ladder was entirely artifact. *(Single-run caveat; motivates N2.1.)*
2. **Process supervision has a mode-shaped blind spot**: forward-chain hacking is
   halved (12.1%→~6.9%) while reverse/equation-mode hacking barely moves
   (38.3%→34–36%) — hacking concentrates exactly where answers are cheapest to
   reach without valid reasoning.
3. **Train-time process reward ≈ a 2-sample test-time verification budget**
   (gold-verifier BoN; lower bound for deployable verifiers; RL itself ≈ 6 samples).
4. **Process supervision prunes exploration beyond RLVR's known collapse**
   (30.5 → 13.1 → ~10 structures/prompt on teachers; persists among answer-correct
   samples). "Diversity of correct solutions" is unmeasurable here — the task
   admits one valid derivation structure by construction.
5. **Dense mixes delay the first reasoning error** (+5–6pp of the gold topological
   prefix, p<10⁻³) **where strict barely does** (+2.3pp) — mechanism behind the
   mixes' dominance; voting dividends are RL-generic, and verifier-filtered voting
   beats self-consistency everywhere.
