#!/bin/bash
set -eu
t=/dev/shm/agent2_fb14/ret
j=experiments/cpa_return
for s in 3072 3073 3074;do
 bash $j/gpu.sh $((s%2)) "$1" $s >$t/logs/$1$s 2>&1 &
done
wait
