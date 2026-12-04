#!/usr/bin/env bash
# B2 (N2.4) — budget threshold sweep (array job; longer GRPO runs, 2 H100 each).
#
# PREREQUISITES (once): e4train env with verl[vllm]+flash_attn, RL data in place,
#   python make_configs.py --template <released 0.2/0.8 yaml> \
#     --reward-path $EXT_DIR/common/reward_v2.py --steps 500 --seeds 0
#
# Submit (NOTE: 2 GPUs, TRAIN_STEPS must match make_configs --steps):
#   mkdir -p logs
#   TRAIN_STEPS=500 N_GPUS=2 sbatch --gres=gpu:H100:2 \
#     --array=0-$(($(ls configs/*.yaml | wc -l)-1)) train_grid.sbatch
# 2 GPU x 8h = 960 GPU-min = the QOS cap. If a 500-step run doesn't finish in 8h,
# just resubmit the same array task — verl resumes from default_local_dir.
#
#SBATCH --job-name=n24-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:H100:2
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
echo "[n2.4] task $idx -> $name"

BASE_CKPT="$MODELS_DIR/$CKPT_PARENT/base"
[ -f "$BASE_CKPT/model.safetensors" ] || { echo "base checkpoint missing" >&2; exit 1; }

cd "$INTERPLAY_REPO"
export PYTHONPATH="$INTERPLAY_REPO:${PYTHONPATH:-}"
N_GPUS="${N_GPUS:-2}"
python -m verl.trainer.main_ppo \
  --config-path "$HERE/configs" \
  --config-name "$name" \
  actor_rollout_ref.model.path="$BASE_CKPT" \
  trainer.default_local_dir="$HERE/ckpts/$name" \
  trainer.n_gpus_per_node="$N_GPUS" \
  trainer.nnodes=1 \
  trainer.total_training_steps="${TRAIN_STEPS:-500}" \
  ${ATTN_SDPA:++actor_rollout_ref.model.override_config.attn_implementation=sdpa}

last=$(ls -d "$HERE/ckpts/$name"/global_step_* 2>/dev/null | sort -V | tail -1 || true)
if [ -n "$last" ]; then
  python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir "$last/actor" \
    --target_dir "$last/actor/huggingface" || echo "[n2.4] WARN: merge failed; do it manually"
  echo "[n2.4] HF checkpoint: $last/actor/huggingface"
fi
echo "[n2.4] $name done — evaluate with experiment4 evaluate.sbatch (step-agnostic glob)"
