#!/usr/bin/env bash
# N1.1 — Reward design x contextual transfer: GPU generation job.
#
# Evaluates all 5 E4 checkpoints on movie_festival_awards (a context seen in
# NEITHER pre-training NOR RL), ops {4,8,12,16,20} x 200 problems x k=64
# = 320k samples (~1 h on H100). Analysis runs locally afterwards (analyze.py);
# no cluster-side scoring needed.
#
# Submit from the extensions/n1.1_reward_transfer directory, with experiment4/
# as a sibling of extensions/ (as in the repo layout):
#   cd extensions/n1.1_reward_transfer && mkdir -p logs && sbatch generate.sbatch
#
#SBATCH --job-name=n11-transfer
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:H100:1
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# NOTE: run 'mkdir -p logs' BEFORE sbatch.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
HERE=$(pwd)
E4_DIR="$(cd "$HERE/../../experiment4" && pwd)"

# env bootstrap identical to experiment4 (hard-fail on activation problems)
ENV_NAME="${E4_CONDA_ENV:-e4}"
module load anaconda3 2>/dev/null || module load miniconda3 2>/dev/null || true
if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$ENV_NAME"
fi
source "$E4_DIR/config/e4_env.sh"
python "$E4_DIR/src/preflight.py" --repo "$INTERPLAY_REPO" --models-dir "$MODELS_DIR" --gpu

TEMPLATE="movie_festival_awards"
N11_OPS=(4 8 12 16 20)

# 1) data (idempotent)
for op in "${N11_OPS[@]}"; do
  f="$DATA_DIR/$TEMPLATE/val/op${op}_200.jsonl"
  if [ ! -s "$f" ]; then
    hf download "$HF_DATA_REPO" --repo-type dataset \
      --include "$TEMPLATE/val/op${op}_200.jsonl" --local-dir "$DATA_DIR" ||
    huggingface-cli download "$HF_DATA_REPO" --repo-type dataset \
      --include "$TEMPLATE/val/op${op}_200.jsonl" --local-dir "$DATA_DIR"
  fi
  [ -s "$f" ] || { echo "missing $f" >&2; exit 1; }
done

# 2) eval folder
EVAL="$HERE/eval_movie"
mkdir -p "$EVAL"
for op in "${N11_OPS[@]}"; do
  ln -sf "$DATA_DIR/$TEMPLATE/val/op${op}_200.jsonl" "$EVAL/op${op}_200.jsonl"
done

# 3) generation (idempotent per checkpoint; truncation guard as in experiment4)
expected=$(( $(cat "$EVAL"/*.jsonl | wc -l) * SAMPLE_K ))
failed=()
for label in "${E4_LABELS[@]}"; do
  ckpt="$MODELS_DIR/$(e4_subfolder "$label")"
  out="$HERE/results/generations/$label"
  mkdir -p "$out"
  for g in "$out"/*_ood_generations.jsonl; do
    [ -e "$g" ] || continue
    if [ "$(wc -l < "$g")" -ne "$expected" ]; then
      echo "[n1.1] $g truncated — deleting pair"
      rm -f "$g" "${g%_ood_generations.jsonl}_metrics.json"
    fi
  done
  echo "=== [n1.1] generating: $label on $TEMPLATE ==="
  python "$INTERPLAY_REPO/scripts/eval_checkpoints.py" \
    --checkpoints-root "$ckpt" \
    --data-root "$EVAL" \
    --id-op-threshold "$ID_OP_THRESHOLD" \
    --gen-backend vllm --skip-loss \
    --sample-k "$SAMPLE_K" \
    --temperature "$TEMPERATURE" --top-p "$TOP_P" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --output-dir "$out" || failed+=("$label")
done
[ "${#failed[@]}" -eq 0 ] || { echo "[n1.1] FAILED: ${failed[*]}" >&2; exit 1; }
echo "[n1.1] generation complete — rsync results/generations back and run analyze.py locally"
