#!/usr/bin/env bash
# N2.1/N2.2 — evaluate trained checkpoints (GPU generation step).
#
# Finds every arm that has a merged global_step_200/actor/huggingface checkpoint
# (N2.1 and N2.2), generates k=64 solutions on the teachers eval set (the context
# where hacking lives), and writes them under eval/<arm>/. Scoring with the CLEAN
# corrected verifier happens locally afterwards (analyze_goodhart.py) — we NEVER
# use the training-time (possibly noisy) metrics.
#
# Submit from the n2.1_verifier_noise directory (sees both experiments' ckpts):
#   mkdir -p logs && sbatch --gres=gpu:H100:1 evaluate.sbatch
# Re-runnable: skips arms already generated.
#
#SBATCH --job-name=n2-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:H100:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# NOTE: run 'mkdir -p logs' before sbatch. 2 GPU x 4h would halve wall if needed.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
HERE=$(pwd)
EXT="$(cd "$HERE/.." && pwd)"
E4_DIR="$(cd "$EXT/../experiment4" && pwd)"

# eval env (NOT the training env — generation uses the pinned eval stack)
module load anaconda3 2>/dev/null || module load miniconda3 2>/dev/null || true
if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${E4_EVAL_ENV:-e4}"
fi
source "$E4_DIR/config/e4_env.sh"
python "$E4_DIR/src/preflight.py" --repo "$INTERPLAY_REPO" --models-dir "$MODELS_DIR" --gpu

EVAL="$E4_DIR/eval/e4_teachers"       # teachers op{12,14,16,18,20}_200.jsonl
[ -d "$EVAL" ] || { echo "missing $EVAL (run experiment4 steps 01-02)"; exit 1; }
OUT="$EXT/n2.1_verifier_noise/eval_results"   # shared output root for both experiments
mkdir -p "$OUT"
expected=$(( $(cat "$EVAL"/*.jsonl | wc -l) * SAMPLE_K ))

# discover the LATEST merged checkpoint per arm across all n2.* experiments
# (step-agnostic: picks global_step_500 for the B2 budget sweep, 200 otherwise)
mapfile -t CKPTS < <(for d in "$EXT"/n2.*/ckpts/*/; do
    hf=$(ls -d "$d"global_step_*/actor/huggingface 2>/dev/null | sort -V | tail -1)
    [ -n "$hf" ] && echo "$hf"
  done)
echo "[eval] found ${#CKPTS[@]} merged checkpoints"

failed=()
for hf in "${CKPTS[@]}"; do
  # arm name = the ckpts/<arm>/ directory three levels up
  arm=$(basename "$(dirname "$(dirname "$(dirname "$hf")")")")
  dst="$OUT/$arm"
  mkdir -p "$dst"
  # truncation guard (same as experiment4)
  for g in "$dst"/*_ood_generations.jsonl; do
    [ -e "$g" ] || continue
    [ "$(wc -l < "$g")" -eq "$expected" ] && { echo "[eval] $arm already done — skip"; continue 2; }
    echo "[eval] $arm truncated — regenerating"; rm -f "$g" "${g%_ood_generations.jsonl}_metrics.json"
  done
  echo "=== [eval] generating: $arm ==="
  python "$INTERPLAY_REPO/scripts/eval_checkpoints.py" \
    --checkpoints-root "$hf" \
    --data-root "$EVAL" --id-op-threshold "$ID_OP_THRESHOLD" \
    --gen-backend vllm --skip-loss --sample-k "$SAMPLE_K" \
    --temperature "$TEMPERATURE" --top-p "$TOP_P" \
    --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$dst" || failed+=("$arm")
done
[ "${#failed[@]}" -eq 0 ] || { echo "[eval] FAILED: ${failed[*]}" >&2; exit 1; }
echo "[eval] done — rsync eval_results/ back and run analyze_goodhart.py locally"
