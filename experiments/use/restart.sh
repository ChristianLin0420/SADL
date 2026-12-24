#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONPATH="$PWD/src:$PWD"
python -u -m experiments.use.train joint recovery 40 > ../joint_40_recovery.log 2>&1
python -m experiments.use.evaluate joint_40_recovery > ../eval_joint_40_recovery.log 2>&1
