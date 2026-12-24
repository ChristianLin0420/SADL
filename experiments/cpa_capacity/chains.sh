#!/bin/bash
set -eu
for s in {7530..7533}; do
 bash experiments/cpa_capacity/chain.sh "$s" >"runs/capacity/chain_$s.log" 2>&1 &
done
wait
