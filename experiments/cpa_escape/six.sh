#!/bin/bash
set -eu
t=/dev/shm/agent2_fb14/escape
for s in 3072 3073 3074;do for k in 0 1;do
 bash experiments/cpa_escape/gpu.sh $(((s+k)%2)) "$1" "$s" "$k" >"$t/logs/$1${s}_$k" 2>&1 &
done;done
wait
