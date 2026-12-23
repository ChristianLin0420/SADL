#!/bin/bash
# Dispatch only after the preceding process has reached its steady training footprint.
set -euo pipefail
g=$1
E=experiments/cpa_encoder_dynamics
D=runs/encoder_dynamics
arms=(fixed direct replay random grid)
if [[ $g == 1 ]];then arms=(learn directlearn unproj distill shuffle);fi
pids=()
for a in "${arms[@]}"; do
  if test -f "docs/mh_peira/conditional/encoder_dynamics/7540_${a}_off.json"; then continue; fi
  while [[ $(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits) -lt 19000 ]];do sleep 3;done
  log=$D/${a}_$g.log
  : > "$log"
  bash "$E/run.sh" "$g" rescue 7540 "$a" > "$log" 2>&1 &
  pid=$!
  pids+=("$pid")
  while kill -0 "$pid" 2>/dev/null && ! grep -q "^\(${a}_on\|${a}_off\) " "$log"; do sleep 3; done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
