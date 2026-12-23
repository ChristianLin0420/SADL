#!/bin/bash
set -eu
t=/dev/shm/agent2_fb14/ret
mkdir -p $t/{roots,logs}
for ((j=0;j<$1;j++)); do
 bash experiments/cpa_return/gpu.sh $((j%2)) collect $j $1 >$t/logs/collect$j 2>&1 &
done
wait
