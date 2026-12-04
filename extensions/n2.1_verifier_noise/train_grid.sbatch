#!/usr/bin/env bash
# N2.1 — Verifier-noise training grid (FLAGSHIP; array job, one GRPO run per task).
#
# PREREQUISITES (documented in README.md — do these once, interactively):
#   1. Full training install:  pip install -e $INTERPLAY_REPO/verl[vllm]
#   2. RL training data present at the paths the released yaml expects
#      (data/context/heldout + data/context/val under the repo root — see the
#      authors' README "Data" section; verify with ls before submitting).
#   3. python calibrate_attenuation.py  (locally)  ->  note the scale
#   4. python make_configs.py --template ... --reward-path ... --seeds 0 1 \
#        --atten-scale <scale>
#
# Submit:  mkdir -p logs && sbatch --array=0-$(($(ls configs/*.yaml | wc -l)-1)) train_grid.sbatch
# Each run ~= the authors' 200-step GRPO budget. After training, merge + evaluate
# each checkpoint with the experiment4 pipeline and score with the CLEAN corrected
# scorer (extensions/common) — never cite in-training val metrics.
#
#SBATCH --job-name=n21-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:H100:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
# NOTE: run 'mkdir -p logs' BEFORE sbatch.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
HERE=$(pwd)
E4_DIR="$(cd "$HERE/../../experiment4" && pwd)"

ENV_NAME="${E4_CONDA_ENV:-e4}"
module load anaconda3 2>/dev/null || module load miniconda3 2>/dev/null || true
if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$ENV_NAME"
fi
source "$E4_DIR/config/e4_env.sh"

python -c "import verl" 2>/dev/null || {
  echo "verl not installed — run: pip install -e $INTERPLAY_REPO/verl[vllm]" >&2; exit 1; }

mapfile -t CONFIGS < <(ls "$HERE"/configs/*.yaml | sort)
idx="${SLURM_ARRAY_TASK_ID:?submit as an array job}"
cfg="${CONFIGS[$idx]}"
name="$(basename "$cfg" .yaml)"
echo "[n2.1] task $idx -> $name"

BASE_CKPT="$MODELS_DIR/$CKPT_PARENT/base"
[ -f "$BASE_CKPT/model.safetensors" ] || { echo "base checkpoint missing" >&2; exit 1; }

cd "$INTERPLAY_REPO"
export PYTHONPATH="$INTERPLAY_REPO:${PYTHONPATH:-}"
# The released template requests trainer.n_gpus_per_node=6 (the authors' node shape);
# this job allocates 1 H100 (override --gres and N_GPUS together to scale up).
N_GPUS="${N_GPUS:-1}"
python -m verl.trainer.main_ppo \
  --config-path "$HERE/configs" \
  --config-name "$name" \
  actor_rollout_ref.model.path="$BASE_CKPT" \
  trainer.default_local_dir="$HERE/ckpts/$name" \
  trainer.n_gpus_per_node="$N_GPUS" \
  trainer.nnodes=1 \
  trainer.total_training_steps="${TRAIN_STEPS:-200}" \
  ${ATTN_SDPA:++actor_rollout_ref.model.override_config.attn_implementation=sdpa}

# merge the final verl checkpoint to an HF folder (same convention as meta_run.sh)
last=$(ls -d "$HERE/ckpts/$name"/global_step_* 2>/dev/null | sort -V | tail -1 || true)
if [ -n "$last" ]; then
  python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir "$last/actor" \
    --target_dir "$last/actor/huggingface" || echo "[n2.1] WARN: merge failed; do it manually"
  echo "[n2.1] HF checkpoint: $last/actor/huggingface"
fi
echo "[n2.1] $name done — evaluate with experiment4/scripts/03_generate.sh conventions"
