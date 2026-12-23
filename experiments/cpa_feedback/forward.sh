#!/bin/bash
set -eu
r=/dev/shm/agent2_fb14
p=experiments/cpa_feedback
if [ ! -f $r/done_images ];then
 bash $p/entry.sh 0 forward
 touch $r/done_images
fi
for g in 0 1;do
 (
 all=(ref3072 lewm lewmS3072 ref3073 ref3074 lewmS3073 lewmS3074 hist4200_A hist4200_E hist4201_A hist4201_E hist4202_A hist4202_E)
 for d in $r/hf/adapt*;do all+=("$(basename $d)");done
 args=()
 for ((j=g;j<${#all[@]};j+=2));do
  if [ ! -e $r/evidence/forward_${all[j]}.npy ];then args+=("${all[j]}");fi
 done
 if [ ${#args[@]} -gt 0 ];then bash $p/entry.sh $g forward "${args[@]}";fi
 if [ "$g" = 0 ];then extra="short_sv short_h1";else extra="short_sig short_slow";fi
 for k in $extra; do until [ -f $r/evidence/$k.npy ];do sleep 3;done;done
 bash $p/entry.sh $g forward $extra
 ) &
done
wait
