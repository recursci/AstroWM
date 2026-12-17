#!/bin/bash

export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1

echo "============================================================"
echo "  BENCHMARK, STAGE II: DETECTABILITY WINDOW ESTIMATION"
echo "============================================================"

BENCHMARK_DIR=${BENCHMARK_DIR:-cache/benchmark}     # the downloaded predictions: <task>/<Model>/test_pred.npz
MODELS=""          # empty = every model of the task; or a comma-separated list such as ATAT,MOSES

mkdir -p cache/log
python scripts/benchmark/score.py window --dir $BENCHMARK_DIR ${MODELS:+--models $MODELS} 2>&1 | tee cache/log/stdout-benchmark-stage2_window.txt
