#!/bin/bash
set -euo pipefail
t=/dev/shm/agent2_fb14/reset
j=experiments/cpa_reset
g=$1
export CUDA_VISIBLE_DEVICES=$g
exec 9>"$t/device$g.lock"
flock -n 9 || exit 9
while tmux has-session -t "=agent2_fit$g" 2>/dev/null; do sleep 10; done
fit(){
  local seed=$1 arm=$2 path=$3 name=${1}_${2}_${3}
  local dir=$t/models/$name
  if [[ ! -e $dir/done ]]; then
    if [[ $arm != prefix && $arm != host ]]; then test -s "$t/tau.json"; fi
    echo "$(date -Is) train $g $name"
    bash "$j/gpu.sh" "$g" train "$seed" "$arm" "$path" >>"$t/logs/$name" 2>&1
  fi
  test -s "$dir/done"
  echo "$(date -Is) done $g $name"
}
if [[ $g = 0 ]];then
  jobs=(9501_host 9502_S 9503_host 9501_J 9502_forward 9503_S)
else
  jobs=(9502_host 9501_S 9503_J 9501_forward 9502_J 9503_forward)
fi
for pair in "${jobs[@]}";do fit "${pair%_*}" "${pair#*_}" normal;done
touch "$t/normal$g.ok"
while [[ ! -f $t/normal0.ok || ! -f $t/normal1.ok ]];do sleep 10;done
for seed in 9501 9502 9503; do
  path=hi
  if (( (g+seed)%2==0 ));then path=lo;fi
  for arm in prefix host S forward J;do fit "$seed" "$arm" "$path";done
done
touch "$t/queue$g.ok"
