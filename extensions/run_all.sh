#!/usr/bin/env bash
# ============================================================================
# EXTENSIONS — ONE SCRIPT TO RUN EVERYTHING
#
# Runs every experiment that is runnable in the current environment, in
# dependency order, idempotently (warm caches make reruns fast):
#
#   Tier 0 (local CPU, ~15 min cold / ~3 min warm):
#       n0.4 (instrument + gates, MUST be first) -> n0.3 -> n0.1 -> n0.2 ->
#       n0.5 -> n0.7
#   Tier 1 (GPU via SLURM, only with --submit-tier1 on the cluster):
#       sbatch n1.1, n1.2, n1.3 generation jobs; their analyze.py runs
#       automatically on any later invocation once generations are present.
#   Tier 2 (training, only with --tier2 on the cluster):
#       prerequisite checks -> calibration -> config generation -> array sbatch
#       for n2.1 and n2.2.
#
# Usage:
#   bash run_all.sh                       # Tier 0 (+ any ready Tier-1 analyses)
#   bash run_all.sh --submit-tier1        # also submit the three GPU jobs (PACE)
#   bash run_all.sh --tier2               # also launch the training grids (PACE)
#   PYTHON=/path/to/python bash run_all.sh   # override the interpreter
#
# Requirements: python with pandas+numpy (the experiment4 'e4' env works);
# experiment4/results/{generations,graph_results} on disk (Tier 0 inputs).
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")"
EXT=$(pwd)
E4_DIR="$(cd "$EXT/../experiment4" && pwd)"

SUBMIT_T1=0; TIER2=0
for arg in "$@"; do
  case "$arg" in
    --submit-tier1) SUBMIT_T1=1 ;;
    --tier2) TIER2=1 ;;
    *) echo "unknown arg: $arg" >&2; exit 1 ;;
  esac
done

phase() { echo; echo "================ [$(date '+%T')] $* ================"; }

# --- interpreter -------------------------------------------------------------
PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
  # on PACE, activate the e4 conda env if available
  module load anaconda3 2>/dev/null || true
  if command -v conda >/dev/null 2>&1; then
    source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
    conda activate "${E4_CONDA_ENV:-e4}" 2>/dev/null || true
  fi
  PYTHON=$(command -v python3 || command -v python)
fi
"$PYTHON" -c "import pandas, numpy" 2>/dev/null || {
  echo "ERROR: $PYTHON lacks pandas/numpy — set PYTHON=/path/to/python" >&2; exit 1; }
echo "[run_all] python: $PYTHON"

# --- input check -------------------------------------------------------------
[ -d "$E4_DIR/results/generations/zoo/base" ] || {
  echo "ERROR: experiment4 results not found at $E4_DIR/results — Tier 0 needs them" >&2
  exit 1; }

# =========================== TIER 0 (local CPU) ==============================
run_t0() {  # $1 = folder
  phase "TIER 0 — $1"
  ( cd "$EXT/$1" && "$PYTHON" run.py )
}
run_t0 n0.4_corrected_scorer        # gates + shared caches; hard dependency
run_t0 n0.3_self_consistency
run_t0 n0.1_diversity
run_t0 n0.2_hackability             # includes the N0.6 secondary analysis
run_t0 n0.5_train_vs_test
run_t0 n0.7_first_error

# ====================== TIER 1 (GPU generation + analysis) ===================
tier1_jobs=(n1.1_reward_transfer n1.2_weight_interpolation n1.3_large_k)

# analyses for any Tier-1 experiment whose generations are already back
for exp in "${tier1_jobs[@]}"; do
  if [ -d "$EXT/$exp/results/generations" ] && \
     find "$EXT/$exp/results/generations" -name "*_ood_generations.jsonl" -print -quit | grep -q .; then
    phase "TIER 1 analysis — $exp"
    ( cd "$EXT/$exp" && "$PYTHON" analyze.py ) || echo "[run_all] WARN: $exp analyze failed (partial generations?)"
  else
    echo "[run_all] $exp: no generations yet — skipping analysis"
  fi
done

if [ "$SUBMIT_T1" -eq 1 ]; then
  command -v sbatch >/dev/null 2>&1 || { echo "ERROR: --submit-tier1 needs SLURM" >&2; exit 1; }
  for exp in "${tier1_jobs[@]}"; do
    phase "TIER 1 submit — $exp"
    ( cd "$EXT/$exp" && mkdir -p logs && sbatch generate.sbatch )
  done
  echo "[run_all] Tier-1 jobs submitted. When they finish, re-run this script"
  echo "          (locally after rsync, or on the cluster) to get the analyses."
fi

# ========================= TIER 2 (training grids) ===========================
if [ "$TIER2" -eq 1 ]; then
  command -v sbatch >/dev/null 2>&1 || { echo "ERROR: --tier2 needs SLURM" >&2; exit 1; }
  source "$E4_DIR/config/e4_env.sh"
  phase "TIER 2 — prerequisite checks"
  "$PYTHON" -c "import verl" 2>/dev/null || {
    echo "BLOCKED: verl not installed. Run: pip install -e $INTERPLAY_REPO/verl[vllm]" >&2; exit 1; }
  TEMPLATE="$INTERPLAY_REPO/scripts/context/context-10B/rl-200steps/contextzoo_0.9zoo_0.1teacher_process.yaml"
  [ -f "$TEMPLATE" ] || { echo "BLOCKED: template yaml missing: $TEMPLATE" >&2; exit 1; }
  [ -e "$INTERPLAY_REPO/data/context/heldout" ] || {
    echo "BLOCKED: RL training data missing at $INTERPLAY_REPO/data/context/heldout —" >&2
    echo "         prepare it per the authors' README 'Data' section first." >&2; exit 1; }

  phase "TIER 2 — attenuation calibration (n2.1)"
  scale=$(cd "$EXT/n2.1_verifier_noise" && "$PYTHON" calibrate_attenuation.py \
          | tee /dev/stderr | awk '/teachers\/outcome/ {print $NF}' | sed 's/scale=//')
  echo "[run_all] attenuation scale = $scale"

  phase "TIER 2 — config generation + submission"
  ( cd "$EXT/n2.1_verifier_noise" && mkdir -p logs \
    && "$PYTHON" make_configs.py --template "$TEMPLATE" \
         --reward-path "$EXT/common/reward_v2.py" --seeds 0 1 --atten-scale "$scale" \
    && n=$(ls configs/*.yaml | wc -l) \
    && sbatch --array=0-$((n-1)) train_grid.sbatch )
  ( cd "$EXT/n2.2_dense_vs_gated" && mkdir -p logs \
    && "$PYTHON" make_configs.py --template "$TEMPLATE" \
         --reward-path "$EXT/common/reward_v2.py" --seeds 0 1 \
    && n=$(ls configs/*.yaml | wc -l) \
    && sbatch --array=0-$((n-1)) train_grid.sbatch )
  echo "[run_all] Tier-2 grids submitted. Evaluate finished checkpoints with the"
  echo "          experiment4 pipeline and score with the CLEAN corrected scorer."
fi

phase "DONE"
echo "Tier-0 results:  $EXT/n0.*/results/"
echo "Summary:         $EXT/README.md (findings table)"
[ "$SUBMIT_T1" -eq 1 ] || echo "Tier 1 not submitted (use --submit-tier1 on PACE)."
[ "$TIER2" -eq 1 ] || echo "Tier 2 not launched (use --tier2 on PACE after its prerequisites)."
