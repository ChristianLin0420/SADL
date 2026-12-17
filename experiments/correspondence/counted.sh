#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 INTACT_SKIP_UNUSED_PATCH_MEAN=1 WANDB_MODE=disabled MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1
both() {
  local stage=$1 pid status=0
  local ids=()
  for gpu in 0 1; do
    CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu" python -u -m "experiments.correspondence.$stage" "$gpu" >> "runs/correspondence/$stage$gpu.log" 2>&1 &
    ids+=("$!")
  done
  for pid in "${ids[@]}"; do wait "$pid" || status=1; done
  return "$status"
}
date
both counted
python -m experiments.correspondence.measure collect
date
both measure
date
