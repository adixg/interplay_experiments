#!/usr/bin/env bash
# N1.2 — Integrity arithmetic: merge + GPU evaluation job.
#
# Builds 10 merged checkpoints (2 lines x alpha {0.25,0.5,0.75,1.25,1.5}), sanity-
# evals one midpoint at k=4 first, then evaluates all 10 on the full teachers eval
# folder (5 ops x 200 x k=64 = 640k samples, ~1.5 h on H100). alpha=0/1 endpoints
# reuse the E4 generations (no re-eval). Analysis runs locally (analyze.py).
#
#   cd extensions/n1.2_weight_interpolation && mkdir -p logs && sbatch generate.sbatch
#
#SBATCH --job-name=n12-interp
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

EVAL="$E4_DIR/eval/e4_teachers"
[ -d "$EVAL" ] || { echo "missing $EVAL (run experiment4 steps 01-02 first)" >&2; exit 1; }

# 1) merges (CPU, idempotent, with endpoint reconstruction gates inside)
python "$HERE/merge.py" --models-root "$MODELS_DIR" --out "$HERE/merged"

# 2) smoke: one midpoint, 1 op file, k=4 — catches loading/merge breakage cheaply
SMOKE_EVAL="$HERE/eval_smoke"; mkdir -p "$SMOKE_EVAL"
ln -sf "$EVAL/op12_200.jsonl" "$SMOKE_EVAL/op12_200.jsonl"
rm -rf "$HERE/results/smoke" && mkdir -p "$HERE/results/smoke"
python "$INTERPLAY_REPO/scripts/eval_checkpoints.py" \
  --checkpoints-root "$HERE/merged/strict_alpha0.5" \
  --data-root "$SMOKE_EVAL" --id-op-threshold "$ID_OP_THRESHOLD" \
  --gen-backend vllm --skip-loss --sample-k 4 \
  --temperature "$TEMPERATURE" --top-p "$TOP_P" \
  --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$HERE/results/smoke"
python - "$HERE/results/smoke" <<'EOF'
import json, sys, glob
m = json.load(open(glob.glob(sys.argv[1] + "/*_metrics.json")[0]))
acc = m.get("ood", {}).get("answer_accuracy", 0)
assert acc > 0.3, f"midpoint smoke answer accuracy {acc} — merged model looks broken"
print(f"[n1.2 smoke] midpoint op12 answer accuracy = {acc:.3f} OK")
EOF

# 3) full evaluation of all merged models (idempotent, truncation-guarded)
expected=$(( $(cat "$EVAL"/*.jsonl | wc -l) * SAMPLE_K ))
failed=()
for d in "$HERE"/merged/*/; do
  name="$(basename "$d")"
  [ -f "$d/model.safetensors" ] || continue
  out="$HERE/results/generations/$name"
  mkdir -p "$out"
  for g in "$out"/*_ood_generations.jsonl; do
    [ -e "$g" ] || continue
    if [ "$(wc -l < "$g")" -ne "$expected" ]; then
      echo "[n1.2] $g truncated — deleting pair"
      rm -f "$g" "${g%_ood_generations.jsonl}_metrics.json"
    fi
  done
  echo "=== [n1.2] evaluating $name on teachers ==="
  python "$INTERPLAY_REPO/scripts/eval_checkpoints.py" \
    --checkpoints-root "$d" \
    --data-root "$EVAL" --id-op-threshold "$ID_OP_THRESHOLD" \
    --gen-backend vllm --skip-loss --sample-k "$SAMPLE_K" \
    --temperature "$TEMPERATURE" --top-p "$TOP_P" \
    --max-new-tokens "$MAX_NEW_TOKENS" --output-dir "$out" || failed+=("$name")
done
[ "${#failed[@]}" -eq 0 ] || { echo "[n1.2] FAILED: ${failed[*]}" >&2; exit 1; }
echo "[n1.2] done — rsync results/generations back and run analyze.py locally"
