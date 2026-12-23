#!/bin/bash
set -euo pipefail
g=$1
export CUDA_VISIBLE_DEVICES=$g
t=/dev/shm/agent2_fb14/reset
j=experiments/cpa_reset
exec 9>"$t/observe$g.lock"
flock -n 9 || exit 9
observe(){
  local dir name mode tag
  for dir in "$t"/models/*;do
    name=${dir##*/}
    test -s "$t/$name.json" || continue
    grep -q "^\[\"$g\"" "$t/$name.json" || continue
    if [[ -s $dir/done && $name != *_prefix_* ]];then
      for mode in direct cem; do
        tag=${name}_$mode
        if [[ ! -s $t/out/$tag.json ]];then
          echo "$(date -Is) eval $tag"
          bash "$j/eval.sh" "$tag" "$g" "$dir" "$mode" 100 0
        fi
      done
    fi
    for mark in 0 2 5 10 20 40 60 80 100;do
      if [[ -s $dir/m$mark.pt && ! -s $t/probes/${name}_$mark.json ]];then
        echo "$(date -Is) probe $name"
        bash "$j/gpu.sh" "$g" probe "$name" >>"$t/logs/probe_$name" 2>&1
        break
      fi
    done
  done
}
until test -f "$t/queue$g.ok";do observe; sleep 45;done
observe
touch "$t/observe$g.ok"
