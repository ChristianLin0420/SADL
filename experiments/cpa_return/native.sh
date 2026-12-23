#!/bin/bash
set -eu
p=experiments/cpa_return
t=/dev/shm/agent2_fb14/ret
bash $p/gpu.sh 0 native
for s in 3072 3073 3074;do
 bash $p/gpu.sh $((s%2)) native $s >$t/logs/native$s 2>&1 &
done
wait
