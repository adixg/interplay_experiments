# Tier B runbook — new training on PACE (B1 dose-response, B2 budget, B3 zoo gating)

All three reuse the already-installed `e4train` env (verl[vllm] + flash_attn) and the
corrected scorer. Nothing here retrains the N2.1 low-dose anchors — those arms
(`n21_clean_mix`, `n21_fn15_mix`, `n21_fp15_mix`, `n21_bias_mix`, `n21_clean_strict`)
are already trained and reused as curve endpoints.

Set once per shell:
```bash
cd ~/scratch/extensions                      # wherever the extensions/ tree is rsync'd
export EXT_DIR="$PWD"
source "$EXT_DIR/../experiment4/config/e4_env.sh"   # sets INTERPLAY_REPO, MODELS_DIR, etc.
TMPL="$INTERPLAY_REPO/scripts/context/context-10B/rl-200steps/contextzoo_0.9zoo_0.1teacher_process.yaml"
```

---

## B1 — dose-response grid (5 arms × 2 seeds = 10 runs, 1 H100 each, 200 steps)

```bash
cd "$EXT_DIR/n2.3_dose_response"
conda activate e4train
python make_configs.py --template "$TMPL" --reward-path "$EXT_DIR/common/reward_v2.py" --seeds 0 1
mkdir -p logs
sbatch --array=0-$(($(ls configs/*.yaml | wc -l)-1)) train_grid.sbatch
```
Adds FN{0.30,0.50,0.70}, FP{0.50}, graded-bias{0.5}. Each task = 1 H100 × 200 steps
= 480 GPU-min (< the 960 QOS cap). Curve endpoints FN0.15 / FP0.15 / bias1.0 / clean
come from the existing n21_* arms.

## B2 — budget threshold sweep (3 arms × seed0, **2 H100** each, 500 steps)

```bash
cd "$EXT_DIR/n2.4_budget"
conda activate e4train
python make_configs.py --template "$TMPL" --reward-path "$EXT_DIR/common/reward_v2.py" --steps 500 --seeds 0
mkdir -p logs
TRAIN_STEPS=500 N_GPUS=2 sbatch --gres=gpu:H100:2 \
  --array=0-$(($(ls configs/*.yaml | wc -l)-1)) train_grid.sbatch
```
`clean_mix` (control), `bias_mix` (full value-only), `fn50_mix` at 500 steps. 2 GPU ×
8h = 960 GPU-min = the cap. If a run hits the wall before step 500, **just resubmit the
same array index** — verl resumes from `ckpts/<name>`.

## Evaluate B1 + B2 (one job — the harness auto-discovers all `n2.*` checkpoints)

```bash
cd "$EXT_DIR/n2.1_verifier_noise"          # evaluate.sbatch lives here; globs ../n2.*
conda activate e4            # the EVAL env (pinned vllm 0.10.1.1 / transformers 4.55.2)
mkdir -p logs && sbatch --gres=gpu:H100:1 evaluate.sbatch
```
The glob is now step-agnostic (picks `global_step_500` for B2, `global_step_200`
otherwise) and skips arms already generated, so it only does the new ones.

## B3 — zoo-context gating check (EVAL ONLY, no training; low-yield, optional)

```bash
cd "$EXT_DIR/n2.5_zoo_gating"
conda activate e4
mkdir -p logs && sbatch --gres=gpu:H100:1 evaluate_zoo.sbatch
```
Re-generates clean_strict/clean_mix on the zoo eval set only. NB: on the released
checkpoints zoo hacking is already ~5% (vs ~18% teachers) — the phenomenon is
OOD-concentrated, so expect small numbers; this is a generality check.

---

## Local analysis (CPU; after rsync'ing the eval outputs back)

```bash
# B1 / B2 eval outputs live under n2.1_verifier_noise/eval_results/
cd "$EXT_DIR/n2.3_dose_response" && python analyze_dose.py      # dose-response curve
cd "$EXT_DIR/n2.4_budget"        && python analyze_budget.py    # 200-vs-500 gap
# B3 eval output lives under n2.5_zoo_gating/eval_results_zoo/
cd "$EXT_DIR/n2.5_zoo_gating"    && python analyze_zoo.py       # strict-vs-mix in zoo
```

What each answers:
- **analyze_dose** → is the top-dose clean hacking significantly ABOVE clean_mix
  (`exploitation_emerges` in summary.json)? A positive knee converts the N2.1 null
  into a threshold result; a flat curve confirms robustness out to 70% noise.
- **analyze_budget** → does the gameable-minus-clean gap WIDEN from 200→500 steps
  (`widens_with_budget`)? Tests whether the null was just "too few steps."
- **analyze_zoo** → does strict gating still lower hacking in zoo (`gating_helps_in_zoo`)?

## rsync back (from your laptop)
```bash
rsync -avz pace:~/scratch/extensions/n2.1_verifier_noise/eval_results/ \
  "$EXT_DIR/n2.1_verifier_noise/eval_results/"
rsync -avz pace:~/scratch/extensions/n2.5_zoo_gating/eval_results_zoo/ \
  "$EXT_DIR/n2.5_zoo_gating/eval_results_zoo/"
```
