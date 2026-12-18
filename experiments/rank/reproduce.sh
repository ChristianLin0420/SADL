#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH="$PWD/src:$PWD"
E=docs/mh_peira/conditional/rank/evidence
python -m experiments.rank.theory
python -m experiments.rank.screen
python -m experiments.rank.evaluate frozen
for dir in "$E"/models/*; do python -m experiments.rank.evaluate "$(basename "$dir")"; done
python -m experiments.rank.diagnose
python -m experiments.rank.audit
python -m experiments.rank.report
python -m experiments.rank.figures
