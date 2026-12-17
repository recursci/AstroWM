#!/bin/bash

export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export NCCL_P2P_DISABLE=1

echo "============================================================"
echo "         STAGE II: TRAINING (DETECTABILITY WINDOW)          "
echo "============================================================"

DATA_ROOT=cache/data
S2_TRAIN_FILE=$DATA_ROOT/StageII/Window/train.json
S2_VAL_FILE=$DATA_ROOT/StageII/Window/val.json
S2_CONFIG=configs/stage2_window.json
S1_CKPT=cache/checkpoint/AstroWM-StageI
S2_OUTPUT_FILE=AstroWM-StageII-Window
S2_OUTPUT_DIR=cache/checkpoint/$S2_OUTPUT_FILE
SEED=0  # Choose a random seed of your choice.

mkdir -p cache/log

python -m astrowm.training.stage2_train \
    --freeze-backbone \
    --config $S2_CONFIG \
    --init-from $S1_CKPT \
    --train-manifest $S2_TRAIN_FILE \
    --validation-manifest $S2_VAL_FILE \
    --output $S2_OUTPUT_DIR \
    --seed $SEED \
    --global-batch-size 8 \
    --workers 0 2>&1 | tee cache/log/stdout-${S2_OUTPUT_FILE}.txt
