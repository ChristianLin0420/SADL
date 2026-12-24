#!/bin/bash
set -euo pipefail
jobs=()
for s in {7530..7533};do
  bash experiments/cpa_capacity/run.sh $((s%2)) "$1" "$s" "${@:2}" >"runs/capacity/$1_${s}_${2:-run}.log" 2>&1 &
  jobs+=("$!")
done
status=0
for id in "${jobs[@]}"; do wait "$id" || status=1; done
exit "$status"
