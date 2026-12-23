#!/bin/bash
set -eu
for w in 0 1 2 3;do
 bash experiments/cpa_escape/gpu.sh $((w%2)) live $w >/dev/shm/agent2_fb14/escape/logs/live$w 2>&1 &
done
wait
