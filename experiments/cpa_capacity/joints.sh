#!/bin/bash
set -eu
for seed in {7530..7533};do
 (
 for i in {1..300};do
    if [ -s "runs/capacity/${seed}_updates.pt" ]; then break;fi
    sleep 4
 done
 bash experiments/cpa_capacity/run.sh $((seed%2)) joint "$seed"
 ) >runs/capacity/joint_${seed}_run.log 2>&1 &
done
wait
