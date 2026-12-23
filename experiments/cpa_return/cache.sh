#!/bin/bash
set -eu
p=experiments/cpa_return
t=/dev/shm/agent2_fb14/ret
for g in 0 1;do bash $p/gpu.sh $g cache $g >$t/logs/cache$g 2>&1 & done
for s in 3072 3073 3074;do
 for e in 1 0;do bash $p/gpu.sh $(((s+e)%2)) cache $s $e >$t/logs/real${s}_$e 2>&1 & done
done
wait
