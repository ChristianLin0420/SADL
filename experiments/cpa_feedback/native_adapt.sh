#!/bin/bash
set -eu
r=/dev/shm/agent2_fb14
p=experiments/cpa_feedback
jobs=(3072_cpa 3072_weighted 3072_actor 3072_continue 3072_fork 3072_success 3072_replay 3072_state 3072_shuffle 3072_balanced 3072_bc 3073_cpa 3074_cpa 3073_weighted 3074_weighted 3073_actor 3074_actor 3073_continue 3074_continue)
for ((j=0;j<$1;j++));do
 (
 for ((i=j;i<${#jobs[@]};i+=$1));do
  k=adapt${jobs[i]}
  name=direct$k
  seeds="0 1 42"
  if [ "$2" = cem ]; then
   case "$k" in *_cpa|*_actor|*_weighted|*_continue|*_fork) ;; *) continue;; esac
   name=cem$k
   seeds=0
  fi
  if [ -f $r/run/$name.json ];then continue;fi
  until [ -f $r/evidence/$k.npy ];do sleep 3;done
  bash $p/native.sh "$name" $((j%2)) "$k" "$2" 100 $seeds || echo FAIL $name
 done
 ) &
done
wait
