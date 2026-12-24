#!/bin/bash
set -eu
t=/dev/shm/agent2_fb14/ret
mkdir -p $t/{models,runs}
for s in 3072 3073 3074;do for k in 0 1;do
 bash experiments/cpa_return/gpu.sh $(((s+k)%2)) fit $s $k >$t/logs/fit${s}_$k 2>&1 &
done;done
wait
