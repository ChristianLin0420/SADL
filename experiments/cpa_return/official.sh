#!/bin/bash
set -eu
export RETURN_ROOT=$PWD
r=/dev/shm/agent2_fb14
t=$r/ret
mkdir -p $t/official/src $t/eval
cp -r ../repo_sadl/evaluate.py ../repo_sadl/eval $t/official/
cp -r ../repo_sadl/src/model $t/official/src/
cat experiments/cpa_return/deploy.py >>$t/official/src/model/shared_model.py
export OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 OPENCV_FOR_THREADS_NUM=1 RAYON_NUM_THREADS=1 PATH=/root/envs/mh_peira_svreg/bin:$PATH TMPDIR=$r/tmp SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
best=$(python -c "import json;print(json.load(open('$t/select.json'))['native']['best'])")
cd $t/official
run(){
 export RETURN_SEED=$1 RETURN_ARM=$2 RETURN_MODE=$3 CUDA_VISIBLE_DEVICES=$4
 local tag=$t/eval/${1}_${2}_${3}
 export RETURN_LOG=$tag.jsonl
 test ! -e $tag.json || return 0
 : >$RETURN_LOG
 python evaluate.py --task pusht --checkpoint "$r/hf/checkpoints/intact/single_task/seed$1/pusht" --data-dir /root/shared_wm_data/hf/datasets --planner direct --episodes 100 --seeds 0 1 42 --gpu "$4" --output "$tag.json" >$tag.log 2>&1
}
# Only the single-call distilled actors are Direct. The other two modes pay for search.
for s in 3072 3073 3074;do
 (run $s cpa direct $((s%2)) && run $s cpa raw $(((s+1)%2))) &
 (run $s $best direct $(((s+1)%2)) && run $s $best margin $((s%2))) &
done
wait
