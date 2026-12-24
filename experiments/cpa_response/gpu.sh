#!/bin/bash
set -euo pipefail
cd /root/workspaces/agent2_mh_peira_svreg/interaction_6c10218
R=/dev/shm/agent2_fb14
export RSP=$R/response B=$R/choice CUDA_VISIBLE_DEVICES=$1 OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 PYTHONDONTWRITEBYTECODE=1 SDL_VIDEODRIVER=dummy HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONPATH=$PWD/src/model:$PWD/src:$PWD TMPDIR=$R/tmp
shift
mkdir -p "$RSP"
exec /root/envs/mh_peira_svreg/bin/python -u -m "experiments.cpa_response.$@"
