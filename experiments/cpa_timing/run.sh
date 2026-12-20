#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD" PATH=/root/envs/mh_peira_svreg/bin:$PATH
export LC_ALL=C.UTF-8 WANDB_MODE=disabled INTACT_SKIP_UNUSED_PATCH_MEAN=1 SDL_VIDEODRIVER=dummy HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore
P=docs/mh_peira/conditional/timing
[ "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" = "GPU-3a4cdf66-9523-d76b-aa55-817e4655cc7d" ]
date -Is
df -h .
if [ ! -e "$P/check.json" ]; then
  python -u -m experiments.cpa_timing.check
fi
python -u -m experiments.cpa_timing.train
python -u -m experiments.cpa_timing.score
python -u -m experiments.cpa_timing.analysis
date -Is
echo "PushT timing complete"
