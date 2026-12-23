#!/bin/bash
set -euo pipefail
r=/dev/shm/agent2_fb14
cd /root/workspaces/agent2_mh_peira_svreg/interaction_6c10218
export OPENCV_FOR_THREADS_NUM=1 CUDA_VISIBLE_DEVICES=$1 TMPDIR=$r/tmp PYTHONPATH=$PWD/src/model:$PWD/src:$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 SDL_VIDEODRIVER=dummy WANDB_MODE=disabled PYTHONWARNINGS=ignore INTACT_SKIP_UNUSED_PATCH_MEAN=1 HF_HUB_OFFLINE=1
shift
exec /root/envs/mh_peira_svreg/bin/python -u -m "experiments.cpa_feedback.$@"
