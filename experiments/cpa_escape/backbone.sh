#!/bin/bash
set -eu
t=/dev/shm/agent2_fb14/escape
mkdir -p $t/frames
for w in 0 1 2 3;do
 bash experiments/cpa_escape/gpu.sh $((w%2)) backbone $w >$t/logs/frames$w 2>&1 &
done
for s in 4200 4201 4202;do
 bash experiments/cpa_escape/gpu.sh $((s%2)) backbone $s A >$t/logs/h${s}_A 2>&1 &
 bash experiments/cpa_escape/gpu.sh $(((s+1)%2)) backbone $s E >$t/logs/h${s}_E 2>&1 &
done
wait
