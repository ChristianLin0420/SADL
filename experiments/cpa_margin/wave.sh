#!/bin/bash
set -eu
mkdir -p runs/margin
jobs=()
for seed in {7520..7523}; do
  bash experiments/cpa_margin/run.sh $((seed%2)) "$1" "$seed" "${@:2}" >runs/margin/"$1_$seed".log 2>&1 &
    jobs+=("$!")
done
status=0
for pid in "${jobs[@]}"; do wait "$pid" || status=1; done
exit "$status"
