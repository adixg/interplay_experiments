#!/bin/bash
#SBATCH -J eval
#SBATCH -N1 --ntasks=1 --cpus-per-task=4 --mem=64G
#SBATCH --gres=gpu:h100:2
#SBATCH -t 00:45:00
#SBATCH -o logs/%x-%j.out

# E1 evaluation: validation set op 2-20 (200 problems per op), 64 samples per problem, temperature 0.7,
# at most 1,024 new tokens. Submit from the root of this folder. Examples:
#   base model:
#     sbatch -J e1_base --export=ALL,MODEL_ROOT=models/extrapolation_rl/id2-10_0.2easy_0.3medium_0.5hard,CKPT=base,OUT=results/e1/base jobs_eval.sbatch
#   one released RL model (op7-10, op9-12, op11-14 or op17-20):
#     sbatch -J e1_op11-14 --export=ALL,MODEL_ROOT=models/extrapolation_rl/id2-10_0.2easy_0.3medium_0.5hard/rl,CKPT=op11-14_uniform,OUT=results/e1/e1_rl/op11-14 jobs_eval.sbatch
#   Mid 11-14 (our mid-training run):
#     sbatch -J e1_mid --export=ALL,MODEL_ROOT=models/midtrain/mt11-14,CKPT=checkpoint-1907,OUT=results/e1/mt11-14 jobs_eval.sbatch
# Outputs <OUT>/<CKPT>_{id,ood}_generations.jsonl and <OUT>/<CKPT>_metrics.json (answer-only pass@k).

MODEL_ROOT=${MODEL_ROOT:?set MODEL_ROOT, the folder that holds the checkpoint}
CKPT=${CKPT:?set CKPT, the checkpoint folder name inside MODEL_ROOT}
OUT=${OUT:?set OUT, e.g. results/e1/base}
DATA_ROOT=${DATA_ROOT:-data/composition/val}
NGPU=${NGPU:-2}                  # must match --gres

source ~/scratch/DLTProject/pace_env.sh
cd "$SLURM_SUBMIT_DIR"
echo "MODEL_ROOT=$MODEL_ROOT CKPT=$CKPT DATA_ROOT=$DATA_ROOT OUT=$OUT NGPU=$NGPU CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
ls $MODEL_ROOT/$CKPT/model.safetensors >/dev/null || { echo "missing $MODEL_ROOT/$CKPT"; exit 1; }
nvidia-smi --query-gpu=index,name,clocks.sm --format=csv

time python scripts/eval_checkpoints.py \
  --checkpoints-root $MODEL_ROOT --checkpoints-pattern "$CKPT" \
  --data-root $DATA_ROOT --id-op-threshold 10 \
  --gen-backend vllm --skip-loss --vllm-data-parallel-size $NGPU \
  --sample-k 64 --max-new-tokens 1024 --temperature 0.7 --top-p 1.0 \
  --output-dir $OUT
STATUS=$?                        # report a crashed evaluation as a failed job (the commands below would hide it)

wc -l $OUT/${CKPT}_*_generations.jsonl
exit $STATUS
