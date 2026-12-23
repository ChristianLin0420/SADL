#!/bin/bash
set -euo pipefail
r=/dev/shm/agent2_fb14
export OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 OPENCV_FOR_THREADS_NUM=1 RAYON_NUM_THREADS=1 PATH=/root/envs/mh_peira_svreg/bin:$PATH TMPDIR=$r/tmp SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd /root/workspaces/agent2_mh_peira_svreg/repo_sadl
run(){
 local name=$1 g=$2 mark=$3 plan=$4 n=$5
 shift 5
 export CUDA_VISIBLE_DEVICES=$g
 python evaluate.py --task pusht --checkpoint "$r/hf/$mark" --data-dir /root/shared_wm_data/hf/datasets --planner "$plan" --episodes "$n" --seeds "$@" --gpu "$g" --output "$r/run/$name.json" >"$r/logs/$name" 2>&1
}
if [ "$1" = sadl ]; then
 for i in 3072 3073 3074;do
 run sadl$i $((i%2)) checkpoints/intact/single_task/seed$i/pusht direct 100 0 1 42 &
 done
 run lewm3072 1 checkpoints/lewm/single_task/seed3072/pusht cem 100 0 1 42 &
 wait
else
 run "$@"
fi
