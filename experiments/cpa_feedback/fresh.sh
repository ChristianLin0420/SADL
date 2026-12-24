#!/bin/bash
set -eu
r=/dev/shm/agent2_fb14
p=experiments/cpa_feedback
bash $p/branch.sh 2 96000 256 fresh
for j in 0 1;do
 bash $p/entry.sh $j prefix $j >$r/logs/prefix$j 2>&1 &
done
wait
