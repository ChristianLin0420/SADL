#!/bin/bash
set -eu
p=experiments/cpa_predictive
jobs=()
for s in 7540 7541 7542 7543; do
 bash "$p/run.sh" "$((s%2))" "$1" "$s" > "runs/cpa_predictive/$1$s.log" 2>&1 &
 jobs+=("$!")
done
status=0
for pid in "${jobs[@]}";do wait "$pid" || status=1; done
exit "$status"
