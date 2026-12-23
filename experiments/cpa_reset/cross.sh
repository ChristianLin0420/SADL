#!/bin/bash
set -eu
g=$1
export CUDA_VISIBLE_DEVICES=$g
t=/dev/shm/agent2_fb14/reset
j=experiments/cpa_reset
exec 9>"$t/cross$g.lock"
flock -n 9 || exit 9
until [[ -f $t/logs/panel.status ]]; do sleep 5;done
test "$(cat "$t/logs/panel.status")" = "0"
while true;do
 for dir in "$t"/models/*;do
   name=${dir##*/}
   [[ -f $dir/weights_epoch_1.pt && -f $t/out/${name}_cem.json && ! -f $t/cross_$name.npz ]] || continue
   grep -q "^\[\"$g\"" "$t/$name.json" || continue
   echo "$(date -Is) $name"
   bash "$j/gpu.sh" "$g" panel "$name"
 done
 [[ $(find "$t" -maxdepth 1 -name 'cross_*.npz' |wc -l) -ge 36 ]] && break
 sleep 75
done
