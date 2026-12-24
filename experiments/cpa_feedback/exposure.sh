#!/bin/bash
set -eu
r=/dev/shm/agent2_fb14
for s in 3072 3073 3074; do
 for arm in press ordinary;do
 g=$((s%2))
 if [ "$arm" = press ];then g=$((1-g));fi
 bash experiments/cpa_feedback/entry.sh "$g" exposure "$s" "$arm" >$r/logs/exp${s}_$arm 2>&1 &
 done
done
wait
