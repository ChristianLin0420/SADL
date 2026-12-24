#!/bin/bash
set -eu
t=/dev/shm/agent2_fb14/escape
mkdir -p "$t"/{logs,blocks,models,scores}
for ((j=0;j<$1;j++));do
 bash experiments/cpa_escape/gpu.sh $(((j+j/2)%2)) collect $j $1 >"$t/logs/collect$j" 2>&1 &
done
wait
