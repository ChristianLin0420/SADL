#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
p=experiments/cpa_compatibility
pids=()
for seed in 7520 7521 7522 7523 7530 7531 7532 7533; do
    (python "$p/oracle.py" "$seed" && python "$p/joint.py" "$seed") &
    pids+=("$!")
done
python "$p/enumerate_small.py"
python "$p/analyze.py"
for pid in "${pids[@]}"; do wait "$pid"; done
python "$p/figures.py"
