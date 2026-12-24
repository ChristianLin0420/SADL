#!/bin/bash
set -eu
for seed in {7530..7533};do
 (
 for i in {1..300};do
    if [ -s "docs/mh_peira/conditional/capacity/${seed}_scores.npz" ]; then break;fi
    sleep 4
 done
 bash experiments/cpa_capacity/run.sh $((seed%2)) export "$seed"
 ) >runs/capacity/export_${seed}_run.log 2>&1 &
done
wait
