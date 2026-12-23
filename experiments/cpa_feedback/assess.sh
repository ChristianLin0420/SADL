#!/bin/bash
set -e
r=/dev/shm/agent2_fb14
p=experiments/cpa_feedback
bash $p/entry.sh 0 assess
jobs=(3072_ref 3073_ref 3074_ref 3072_cpa 3072_continue 3072_weighted 3072_actor 3072_head 3072_body 3072_success 3072_fork 3072_replay 3072_shuffle 3072_state 3072_bc 3072_balanced)
for seed in 3073 3074;do
 for a in continue cpa actor weighted head body;do jobs+=("${seed}_$a");done
done
for seed in 3072 3073 3074;do
 for a in press_96 ordinary_96 press_160 ordinary_160;do jobs+=("${seed}_exp$a");done
done
for ((j=0;j<$1;j++));do
 (
 for ((i=j;i<${#jobs[@]};i+=$1));do
  k=${jobs[i]}
  if [ -f $r/evidence/test$k.npz ];then continue;fi
  case "$k" in *_ref|*_exp*|*_head|*_body) ;; *) until [ -f $r/evidence/adapt$k.npy ];do sleep 2;done;; esac
  bash $p/entry.sh $((j%2)) assess $k >$r/logs/test$k 2>&1 || echo FAIL $k
 done
 ) &
done
wait
