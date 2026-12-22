#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES="$1" CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/deps:$PWD/src:$PWD" PATH=/root/envs/mh_peira_svreg/bin:$PATH
export LC_ALL=C.UTF-8 WANDB_MODE=disabled INTACT_SKIP_UNUSED_PATCH_MEAN=1 SDL_VIDEODRIVER=dummy HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore
shift
date -Is
python -u -m "experiments.cpa_interaction.$@"
date -Is
