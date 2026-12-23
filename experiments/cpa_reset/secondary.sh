#!/bin/bash
set -eu
g=$1
export CUDA_VISIBLE_DEVICES=$g
t=/dev/shm/agent2_fb14/reset
j=experiments/cpa_reset
exec 9>"$t/secondary$g.lock"
flock -n 9 || exit 9
while true;do
 for dir in "$t"/models/*_normal;do
   name=${dir##*/}
   [[ -f $dir/done && -f $t/out/${name}_cem.json ]] || continue
   grep -q "^\[\"$g\"" "$t/$name.json" || continue
   for mode in direct cem;do
     if [[ ! -s $t/out/secondary_${name}_$mode.json ]];then
       echo "$(date -Is) $name $mode"
       bash "$j/gpu.sh" "$g" disjoint "$name" "$mode"
     fi
   done
 done
 [[ $(find "$t/out" -maxdepth 1 -name 'secondary_*_normal_*.json' |wc -l) -ge 24 ]] && break
 sleep 60
done
