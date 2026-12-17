#!/bin/bash

export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export NCCL_P2P_DISABLE=1

echo "============================================================"
echo "  STAGE II: INFERENCE + EVALUATION (DETECTABILITY WINDOW)   "
echo "============================================================"

DATA_ROOT=cache/data
S2_TEST_FILE=$DATA_ROOT/StageII/Window/test.json
S2_CKPT=cache/checkpoint/AstroWM-StageII-Window
S2_OUTPUT_FILE=AstroWM-StageII-Window
S2_OUTPUT_DIR=cache/results/$S2_OUTPUT_FILE
S2_PRED_FILE=$S2_OUTPUT_DIR/test_pred.npz

mkdir -p $S2_OUTPUT_DIR cache/log

if [ -f "$S2_PRED_FILE" ]; then
    echo "Found $S2_PRED_FILE: inference is skipped, the existing predictions are evaluated."
else
    python scripts/infer_eval/stage2_infer_eval.py predict \
        --checkpoint $S2_CKPT \
        --manifest $S2_TEST_FILE \
        --out $S2_PRED_FILE \
        --device cuda \
        --batch-objects 8 2>&1 | tee cache/log/stdout-${S2_OUTPUT_FILE}-infer.txt
fi

if [ -d "$S2_OUTPUT_DIR/eval" ]; then
    echo "Found $S2_OUTPUT_DIR/eval: evaluation is skipped, these are the existing scores. Remove the folder to evaluate again."
    cat "$S2_OUTPUT_DIR/eval/eval_summary.json" 2>/dev/null || cat "$S2_OUTPUT_DIR/eval/summary.json"
else
    python scripts/infer_eval/stage2_infer_eval.py evaluate \
        --pred $S2_PRED_FILE \
        --out $S2_OUTPUT_DIR/eval 2>&1 | tee cache/log/stdout-${S2_OUTPUT_FILE}-eval.txt
fi
