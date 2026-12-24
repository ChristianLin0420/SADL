#!/bin/bash
set -eu
t=/dev/shm/agent2_fb14/continuation
mkdir -p "$t"/{logs,out,pilot}
name=$1; n=$2; shift 2
pids=()
for ((i=0;i<n;i++));do
 bash experiments/cpa_continue/gpu.sh $((i%2)) "$name" "$i" "$n" "$@" >"$t/logs/$name$i" 2>&1 &
 pids+=($!)
done
ret=0
for p in "${pids[@]}"; do wait "$p" || ret=1; done
echo "$ret" >"$t/logs/$name.status"
exit "$ret"
