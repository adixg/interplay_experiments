#!/bin/bash
#SBATCH -J midtrain
#SBATCH -N1 --ntasks=1 --cpus-per-task=16 --mem=64G
#SBATCH --gres=gpu:H100:2
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out

# E1 mid-training (Mid 11-14): 1B tokens (1,907 steps) from the released base model on the op 11-14 mix.
# Submit from the root of this folder, after scripts/prepare_midtrain_data.py and the --pack-only step:
#   sbatch -J mt11-14 --export=ALL,RUN=mt11-14,DATA=data/midtrain/mix11-14_s0.jsonl jobs_midtrain.sbatch
#   RUN    output name -> models/midtrain/$RUN (required)
#   DATA   data file (default: data/midtrain/$RUN.jsonl)
#   CACHE  packed blocks from the --pack-only step (default: models/midtrain/$RUN/packed_blocks.npy)
#   SAVE_STEPS  checkpoint interval (default 191, about 10% of 1907)
#   NGPU, PER_DEVICE  GPUs (must match --gres) and blocks per GPU (NGPU x PER_DEVICE divides 256)

RUN=${RUN:?set RUN, the output name, e.g. mt11-14}
STEPS=1907                       # 1B tokens: 1,907 steps of 256 blocks x 2,048 tokens
NGPU=${NGPU:-2}                  # must match the GPUs requested with --gres
PER_DEVICE=${PER_DEVICE:-128}    # 256 blocks/step in total: 2x128 or 4x64 (no accumulation); smaller values add accumulation
INIT=models/extrapolation_rl/id2-10_0.2easy_0.3medium_0.5hard/base
DATA=${DATA:-data/midtrain/$RUN.jsonl}
CACHE=${CACHE:-models/midtrain/$RUN/packed_blocks.npy}
SAVE_STEPS=${SAVE_STEPS:-191}
OUT=models/midtrain/$RUN

source ~/scratch/DLTProject/pace_env.sh
cd "$SLURM_SUBMIT_DIR"
echo "RUN=$RUN INIT=$INIT DATA=$DATA CACHE=$CACHE STEPS=$STEPS SAVE_STEPS=$SAVE_STEPS OUT=$OUT NGPU=$NGPU PER_DEVICE=$PER_DEVICE CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
[ $((256 % (NGPU * PER_DEVICE))) -eq 0 ] || { echo "256 must be divisible by NGPU x PER_DEVICE (got $((NGPU * PER_DEVICE)))"; exit 1; }
ALLOCATED=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
[ "$ALLOCATED" -eq "$NGPU" ] || { echo "NGPU=$NGPU but $ALLOCATED GPUs allocated; match --gres"; exit 1; }
test -f $INIT/model.safetensors || { echo "missing starting model $INIT"; exit 1; }
test -f $CACHE || { echo "missing $CACHE: run the --pack-only step first"; exit 1; }
nvidia-smi

time torchrun --standalone --nproc_per_node=$NGPU scripts/midtrain.py \
  --model $INIT --data $DATA --packed-cache $CACHE \
  --output-dir $OUT --total-steps $STEPS --per-device-batch $PER_DEVICE --save-steps $SAVE_STEPS
STATUS=$?                        # report a failed training run as such (the listing below would otherwise set the exit code)

ls -la $OUT $OUT/final
exit $STATUS
