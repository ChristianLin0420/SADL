#!/usr/bin/env bash
set -eu
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
out=$1
archive=$2
for case in scarce archive fresh joint easy background; do
  bank="$out/fresh"
  if [ "$case" = archive ]; then bank="$archive"; fi
  python -u -m experiments.preservation.study "$case" "$out/raw/$case" --bank "$bank" --eps .03 --n 40
done
