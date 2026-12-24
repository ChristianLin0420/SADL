#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source /root/envs/mh_peira_svreg/bin/activate
cd /root/workspaces/agent2_mh_peira_svreg/repo_sadl
export PYTHONPATH="$PWD/src:$PWD"
python -m pytest -q
python -m experiments.linear_dynamics.run_lockin_benchmark --output runs/mh_peira
python -m experiments.linear_dynamics.run_freq_sweep --output runs/mh_peira
python -m experiments.linear_dynamics.run_curvature --output runs/mh_peira
python -m experiments.linear_dynamics.report --output runs/mh_peira
python tools/finalize_mh_evidence.py --root runs/mh_peira
