#!/bin/bash
set -e
r=/dev/shm/agent2_fb14
p=experiments/cpa_feedback
bash $p/entry.sh 0 adapt
jobs=(3072_cpa 3072_weighted 3072_actor 3072_continue 3072_fork 3072_success 3072_replay 3072_state 3072_shuffle 3072_balanced 3072_bc 3073_cpa 3074_cpa 3073_weighted 3074_weighted 3073_actor 3074_actor 3073_continue 3074_continue)
for j in {0..5};do
 (
 for ((i=j;i<${#jobs[@]};i+=6));do
  k=${jobs[i]}
  bash $p/entry.sh $((j%2)) adapt ${k%_*} ${k#*_} >$r/logs/adapt$k 2>&1 || echo FAIL $k
 done
 ) &
done
wait
