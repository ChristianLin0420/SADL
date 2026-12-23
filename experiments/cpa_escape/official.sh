#!/bin/bash
set -eu
export ESC_ROOT=$PWD
r=/dev/shm/agent2_fb14
t=$r/escape
j=experiments/cpa_escape
mkdir -p $t/official/src $t/eval
cp -r ../repo_sadl/evaluate.py ../repo_sadl/eval $t/official/
cp -r ../repo_sadl/src/model $t/official/src/
cat "$j/deploy.py" >>$t/official/src/model/shared_model.py
export OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 OPENCV_FOR_THREADS_NUM=1 RAYON_NUM_THREADS=1 PATH=/root/envs/mh_peira_svreg/bin:$PATH TMPDIR=$r/tmp SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
until [ "$(find $t/scores -name '*_val.npz'|wc -l)" = 6 ];do sleep 3;done
sleep 1
python -m experiments.cpa_escape.selection $t
cd $t/official
run(){
 export ESC_SEED=$1 ESC_K=$2 ESC_WHICH=$3 CUDA_VISIBLE_DEVICES=$4
 local tag=$t/eval/${1}_${2}_${3}
 export ESC_LOG=$tag.jsonl
 test ! -e $tag.json || return 0
 : >$ESC_LOG
 python evaluate.py --task pusht --checkpoint "$r/hf/checkpoints/intact/single_task/seed3072/pusht" --data-dir /root/shared_wm_data/hf/datasets --planner direct --episodes 100 --seeds 0 --gpu "$4" --output "$tag.json" >$tag.log 2>&1
}
for s in 3072 3073 3074;do for k in 0 1;do
 (run $s $k primary $(((s+k)%2)) && run $s $k best $(((s+k+1)%2))) &
done;done
wait
