#!/usr/bin/env bash
# B3 (N2.5) — generalize the gating result to the zoo context (EVAL ONLY, no train).
#
# Re-generates on the ZOO eval set for the freshly-trained gating arms only
# (clean_strict vs clean_mix, both seeds) so we can ask whether strict gating lowers
# clean hacking in zoo as it does in teachers. NB: on the released checkpoints zoo
# hacking is already ~5% vs ~18% in teachers (the phenomenon is OOD-concentrated),
# so expect small absolute numbers — this is a generality/robustness check, not a
# place a large effect should appear.
#
# Submit:  mkdir -p logs && sbatch --gres=gpu:H100:1 evaluate_zoo.sbatch
#
#SBATCH --job-name=n25-eval-zoo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:H100:1
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
HERE=$(pwd)
EXT="$(cd "$HERE/.." && pwd)"
E4_DIR="$(cd "$EXT/../experiment4" && pwd)"

module load anaconda3 2>/dev/null || module load miniconda3 2>/dev/null || true
if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${E4_EVAL_ENV:-e4}"
fi
source "$E4_DIR/config/e4_env.sh"
python "$E4_DIR/src/preflight.py" --repo "$INTERPLAY_REPO" --models-dir "$MODELS_DIR" --gpu

EVAL="$E4_DIR/eval/e4_zoo"
[ -d "$EVAL" ] || { echo "missing $EVAL" >&2; exit 1; }
OUT="$HERE/eval_results_zoo"
mkdir -p "$OUT"
expected=$(( $(cat "$EVAL"/*.jsonl | wc -l) * SAMPLE_K ))

# only the gating-relevant arms (clean_strict vs clean_mix, both seeds)
mapfile -t CKPTS < <(ls -d "$EXT"/n2.1_verifier_noise/ckpts/n21_clean_{strict,mix}_seed*/global_step_*/actor/huggingface 2>/dev/null | sort -V)
echo "[eval-zoo] found ${#CKPTS[@]} gating checkpoints"

failed=()
for hf in "${CKPTS[@]}"; do
  arm=$(basename "$(dirname "$(dirname "$(dirname "$hf")")")")
  dst="$OUT/$arm"; mkdir -p "$dst"
  for g in "$dst"/*_ood_generations.jsonl; do
    [ -e "$g" ] || continue
    [ "$(wc -l < "$g")" -eq "$expected" ] && { echo "[eval-zoo] $arm done — skip"; continue 2; }
    echo "[eval-zoo] $arm truncated — regenerating"; rm -f "$g" "${g%_ood_generations.jsonl}_metrics.json"
  done
  echo "=== [eval-zoo] generating: $arm ==="
  python "$INTERPLAY_REPO/scripts/eval_checkpoints.py" \
    --checkpoints-root "$hf" \
    --data-root "$EVAL" --id-op-threshold "$ID_OP_THRESHOLD" \
    --gen-backend vllm --skip-loss --sample-k "$SAMPLE_K" \
    --temperature "$TEMPERATURE" --top-p "$TOP_P" \
    --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$dst" || failed+=("$arm")
done
[ "${#failed[@]}" -eq 0 ] || { echo "[eval-zoo] FAILED: ${failed[*]}" >&2; exit 1; }
echo "[eval-zoo] done — rsync eval_results_zoo/ back and run analyze_zoo.py locally"
