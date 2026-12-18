#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH="$PWD/src:$PWD"
run_rank(){
 python -u -m experiments.rank.train "$1" "$2" 11200
}
run_rank scarce dev
run_rank scarce clock
for c in none slow background random3 joint; do run_rank "$c" stress; done
for strength in tight loose; do run_rank scarce "$strength"; done
