#!/bin/bash
set -eu
r=/dev/shm/agent2_fb14
for ((j=0;j<$1;j++));do
 bash experiments/cpa_feedback/entry.sh $((j%2)) branch "$j" "$@" >"$r/logs/${4}_$j" 2>&1 &
done
wait
