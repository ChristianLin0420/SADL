#!/bin/bash
set -eu
r=/dev/shm/agent2_fb14
for g in 0 1;do
 if [ "$g" = 0 ];then k=vision;else k=nonvision;fi
 bash experiments/cpa_feedback/entry.sh $g assess 3072_$k 3073_$k 3074_$k >$r/logs/$k 2>&1 &
done
wait
