#!/usr/bin/env bash
# N1.3 — Large-k crossover on the INTEGRITY dimension: GPU generation job.
#
# {base, outcome, strict} x teachers ops {12, 20} x first 150 problems x k=1024
# = 921,600 samples (~2 h on H100). Design per the red-team review: 3 checkpoints
# (mixes add little to the crossover question), 150 problems for tighter CIs.
# Updated hypothesis from N0.1 (exploration pruning): base may overtake process
# variants at large k on CERTIFIED accuracy.
#
#   cd extensions/n1.3_large_k && mkdir -p logs && sbatch generate.sbatch
#
#SBATCH --job-name=n13-largek
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:H100:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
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
python "$E4_DIR/src/preflight.py" --repo "$INTERPLAY_REPO" --models-dir "$MODELS_DIR" --gpu

# eval folder: first 150 problems of teachers op12/op20 (real files, not symlinks —
# head changes content, per the replication guide's X1 recipe)
EVAL="$HERE/eval_largek"
mkdir -p "$EVAL"
for op in 12 20; do
  src="$DATA_DIR/teachers_in_school/val/op${op}_200.jsonl"
  [ -s "$src" ] || { echo "missing $src (run experiment4 download first)" >&2; exit 1; }
  head -n 150 "$src" > "$EVAL/op${op}_150.jsonl"
done

K=1024
expected=$(( 2 * 150 * K ))
LABELS=(base outcome strict)
failed=()
for label in "${LABELS[@]}"; do
  ckpt="$MODELS_DIR/$(e4_subfolder "$label")"
  out="$HERE/results/generations/$label"
  mkdir -p "$out"
  for g in "$out"/*_ood_generations.jsonl; do
    [ -e "$g" ] || continue
    if [ "$(wc -l < "$g")" -ne "$expected" ]; then
      echo "[n1.3] $g truncated — deleting pair"
      rm -f "$g" "${g%_ood_generations.jsonl}_metrics.json"
    fi
  done
  echo "=== [n1.3] generating: $label, k=$K ==="
  python "$INTERPLAY_REPO/scripts/eval_checkpoints.py" \
    --checkpoints-root "$ckpt" \
    --data-root "$EVAL" --id-op-threshold "$ID_OP_THRESHOLD" \
    --gen-backend vllm --skip-loss --sample-k "$K" \
    --temperature "$TEMPERATURE" --top-p "$TOP_P" \
    --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$out" || failed+=("$label")
done
[ "${#failed[@]}" -eq 0 ] || { echo "[n1.3] FAILED: ${failed[*]}" >&2; exit 1; }
echo "[n1.3] done — rsync results/generations back and run analyze.py locally"
