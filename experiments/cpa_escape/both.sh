#!/bin/bash
set -eu
t=/dev/shm/agent2_fb14/escape
for g in 0 1; do
 bash experiments/cpa_escape/gpu.sh "$g" "$1" "$g" >"$t/logs/$1$g" 2>&1 &
done
wait
