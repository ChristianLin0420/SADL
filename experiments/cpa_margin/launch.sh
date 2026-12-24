#!/bin/bash
set -euo pipefail
jobs=()
for seed in {7520..7523}; do
  for keys in "B" "H S" "RC RF"; do
    gpu=$((seed%2))
    bash experiments/cpa_margin/run.sh "$gpu" study "$seed" $keys >"runs/margin/study_${seed}_${keys%% *}.log" 2>&1 &
    jobs+=("$!")
  done
done
status=0
for pid in "${jobs[@]}"; do wait "$pid" || status=1; done
exit "$status"
