#!/bin/bash

export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1

echo "============================================================"
echo "              STAGE I: INFERENCE + EVALUATION               "
echo "============================================================"

DATA_ROOT=cache/data
S1_TEST_FILE=$DATA_ROOT/StageI/test.json
S1_CKPT=cache/checkpoint/AstroWM-StageI
S1_OUTPUT_FILE=AstroWM-StageI
S1_OUTPUT_DIR=cache/results/$S1_OUTPUT_FILE
S1_PRED_FILE=$S1_OUTPUT_DIR/test_pred.npz

mkdir -p $S1_OUTPUT_DIR cache/log

if [ -f "$S1_PRED_FILE" ]; then
    echo "Found $S1_PRED_FILE: inference is skipped, the existing predictions are evaluated."
else
    python scripts/infer_eval/stage1_infer_eval.py predict \
        --checkpoint $S1_CKPT \
        --manifest $S1_TEST_FILE \
        --out $S1_PRED_FILE \
        --device cuda 2>&1 | tee cache/log/stdout-${S1_OUTPUT_FILE}-infer.txt
fi

if [ -d "$S1_OUTPUT_DIR/eval" ]; then
    echo "Found $S1_OUTPUT_DIR/eval: evaluation is skipped, these are the existing scores. Remove the folder to evaluate again."
    cat "$S1_OUTPUT_DIR/eval/eval_summary.json" 2>/dev/null || cat "$S1_OUTPUT_DIR/eval/summary.json"
else
    python scripts/infer_eval/stage1_infer_eval.py evaluate \
        --pred $S1_PRED_FILE \
        --out $S1_OUTPUT_DIR/eval 2>&1 | tee cache/log/stdout-${S1_OUTPUT_FILE}-eval.txt
fi
