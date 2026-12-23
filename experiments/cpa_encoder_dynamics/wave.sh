#!/bin/bash
set -euo pipefail
p=experiments/cpa_encoder_dynamics
jobs=()
for s in 7540 7541 7542 7543;do
  bash "$p/run.sh" "$((s%2))" "$1" "$s" "${@:2}" > "runs/encoder_dynamics/$1${s}_${2:-all}.log" 2>&1 &
  jobs+=("$!")
done
status=0
for id in "${jobs[@]}"; do wait "$id" || status=1; done
exit "$status"
