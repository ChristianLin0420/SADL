#!/bin/bash
set -eu
jobs=()
while ! grep -q "fresh ready" runs/cpa_predictive/intervene.log;do sleep 2;done
for s in 7540 7541 7542 7543;do
 bash experiments/cpa_predictive/run.sh $((s%2)) fresh "$s" > "runs/cpa_predictive/fresh$s.log" 2>&1 &
 jobs+=("$!")
done
status=0
for pid in "${jobs[@]}"; do wait "$pid" || status=1; done
exit "$status"
