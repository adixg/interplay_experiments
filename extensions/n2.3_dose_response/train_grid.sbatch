#!/usr/bin/env bash
# B1 (N2.3) — dose-response training grid (array job, one GRPO run per config).
#
# PREREQUISITES (once, interactively — identical to N2.1/N2.2):
#   1. conda activate the training env (e4train) with verl[vllm] + flash_attn installed
#   2. RL training data present where the released yaml expects it (repo-root data/)
#   3. python make_configs.py --template <released 0.2/0.8 yaml> \
#        --reward-path $EXT_DIR/common/reward_v2.py --seeds 0 1
#
# Submit:  mkdir -p logs && sbatch --array=0-$(($(ls configs/*.yaml | wc -l)-1)) train_grid.sbatch
# Each array task = 1 H100, 200 GRPO steps (= 480 GPU-min < the 960 QOS cap).
# After training, run experiment4's evaluate.sbatch (it auto-globs n2.* checkpoints)
# then analyze_dose.py locally with the CLEAN corrected scorer.
#
#SBATCH --job-name=n23-train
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

ENV_NAME="${E4_CONDA_ENV:-e4train}"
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
echo "[n2.3] task $idx -> $name"

BASE_CKPT="$MODELS_DIR/$CKPT_PARENT/base"
[ -f "$BASE_CKPT/model.safetensors" ] || { echo "base checkpoint missing" >&2; exit 1; }

cd "$INTERPLAY_REPO"
export PYTHONPATH="$INTERPLAY_REPO:${PYTHONPATH:-}"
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

# merge the final verl checkpoint to an HF folder (same convention as N2.1/N2.2)
last=$(ls -d "$HERE/ckpts/$name"/global_step_* 2>/dev/null | sort -V | tail -1 || true)
if [ -n "$last" ]; then
  python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir "$last/actor" \
    --target_dir "$last/actor/huggingface" || echo "[n2.3] WARN: merge failed; do it manually"
  echo "[n2.3] HF checkpoint: $last/actor/huggingface"
fi
echo "[n2.3] $name done — evaluate with experiment4/scripts evaluate.sbatch (auto-globs n2.*)"
