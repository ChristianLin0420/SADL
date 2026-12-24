#!/bin/bash
set -eu
t=/dev/shm/agent2_fb14/reset
j=experiments/cpa_reset
test -s "$t/tau.json"
for g in 0 1;do
 for role in queue observe;do
    name=agent2_reset_$role$g
    tmux has-session -t "=$name" 2>/dev/null || tmux new-session -d -s "$name" "bash $j/$role.sh $g >>$t/logs/$role$g 2>&1"
 done
done
