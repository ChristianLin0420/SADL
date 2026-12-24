#!/bin/bash
set -eu
g=$1
export CUDA_VISIBLE_DEVICES=$g
t=/dev/shm/agent2_fb14/reset
j=experiments/cpa_reset
exec 9>"$t/pressure$g.lock"
flock -n 9 || exit 9
while true;do
 for dir in "$t"/models/*_normal;do
   name=${dir##*/}
   [[ -f $t/out/secondary_${name}_cem.json && -f $t/cross_$name.npz && ! -f $t/pressure_$name.json ]] || continue
   grep -q "^\[\"$g\"" "$t/$name.json" || continue
   bash "$j/gpu.sh" "$g" pressure "$name"
 done
 [[ $(find "$t" -maxdepth 1 -name 'pressure_*.json' |wc -l) -ge 12 ]] && break
 sleep 60
done
