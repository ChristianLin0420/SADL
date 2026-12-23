#!/bin/bash
set -eu
jobs=()
for s in 7540 7541 7542 7543; do
 for j in 0 1;do
  bash experiments/cpa_predictive/run.sh $((s%2)) cache "$s" "$j" > "runs/cpa_predictive/cache_${s}_$j.log" 2>&1 &
 jobs+=("$!")
 done
done
status=0
for pid in "${jobs[@]}"; do wait "$pid" || status=1; done
exit "$status"
