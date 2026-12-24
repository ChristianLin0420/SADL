#!/usr/bin/env bash
# Run after development and freeze, from the repository root.
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 INTACT_SKIP_UNUSED_PATCH_MEAN=1 WANDB_MODE=disabled MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1
run_pair() {
    local phase="$1"
    shift
    local pids=() status=0
    for device in 0 1; do
        CUDA_VISIBLE_DEVICES="$device" MUJOCO_EGL_DEVICE_ID="$device" python -u -m "$@" "$device" >> "runs/cube/$phase$device.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    return "$status"
}
test -f runs/cube/freeze.json
date
run_pair train experiments.cube.train
python -u -m experiments.cube.measure collect
date
run_pair val experiments.cube.measure val
python -u -m experiments.cube.measure cohorts
date
run_pair test experiments.cube.measure test
date
python -u -m experiments.cube.dispatch
date
