#!/bin/bash

export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

echo "============================================================"
echo "  BENCHMARK, STAGE I: WORLD MODEL PRETRAINING"
echo "============================================================"

BENCHMARK_DIR=${BENCHMARK_DIR:-cache/benchmark}     # the downloaded predictions: <task>/<Model>/test_pred.npz
JOBS=6             # models scored in parallel (one CPU core each; a model takes about ten minutes)
MODELS=""          # empty = every model of the task; or a comma-separated list such as ATAT,MOSES

mkdir -p cache/log
python scripts/benchmark/score.py stage1 --dir $BENCHMARK_DIR --jobs $JOBS ${MODELS:+--models $MODELS} 2>&1 | tee cache/log/stdout-benchmark-stage1.txt
