#!/bin/bash
set -eu
p=experiments/cpa_return
t=/dev/shm/agent2_fb14/ret
bash $p/gpu.sh 0 cheap
for g in 0 1;do bash $p/gpu.sh $g cheap $g >$t/logs/old$g 2>&1 & done
wait
