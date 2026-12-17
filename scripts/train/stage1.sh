#!/bin/bash

export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1


echo "============================================================"
echo "                     STAGE I: TRAINING                      "
echo "============================================================"

DATA_ROOT=cache/data
S1_TRAIN_FILE=$DATA_ROOT/StageI/train.json
S1_VAL_FILE=$DATA_ROOT/StageI/val.json
S1_CONFIG=configs/stage1.json
S1_OUTPUT_FILE=AstroWM-StageI
S1_OUTPUT_DIR=cache/checkpoint/$S1_OUTPUT_FILE
SEED=0  # Choose a random seed of your choice.

mkdir -p cache/log

python -m astrowm.training.stage1_train \
    --config $S1_CONFIG \
    --train-manifest $S1_TRAIN_FILE \
    --validation-manifest $S1_VAL_FILE \
    --output $S1_OUTPUT_DIR \
    --seed $SEED \
    --learning-rate 0.0075 \
    --global-batch-size 8 \
    --epochs 60 \
    --patience 10 \
    --workers 4 2>&1 | tee cache/log/stdout-${S1_OUTPUT_FILE}.txt
