#!/bin/bash
set -eu
r=/dev/shm/agent2_fb14
i=0
for k in slow h1 sig sv; do
 bash experiments/cpa_feedback/entry.sh $((i%2)) short $k >$r/logs/short_$k 2>&1 &
 i=$((i+1))
done
wait
