#!/bin/bash
# Entrypoint after provision of the existing visual archive and released checkpoints.
set -eu
p=experiments/cpa_feedback
r=/dev/shm/agent2_fb14
mkdir -p "$r"/{tmp,logs,hf,run,evidence}
docs=docs/mh_peira/conditional/feedback
sha256sum -c "$docs/inputs.sha256"
for name in SADL INTACT LeWM;do
 dst=$r/hf
 if [ "$name" = LeWM ];then dst=$r/hf/lewm;fi
 python "$p/download.py" "$docs/$name.json" "$dst" "${HF_HOST:-huggingface.co}"
done
for s in 0 42 3072;do
 tar -xzf "$r/hf/INTACT/intact-goal-e1-single-seed$s.tar.gz" -C "$r/hf" --wildcards 'checkpoints/*pusht*/*.pt'
done
python $p/configure.py "$r/hf"
bash $p/native.sh sadl &
for s in 0 42 3072; do
 g=1
 if [ "$s" = 42 ];then g=0;fi
 bash $p/native.sh intact$s $g checkpoints/intact_goal_pusht_s${s}_p77_v1 direct 100 0 1 42 &
done
for s in 3073 3074;do bash $p/native.sh lewm$s $(((s+1)%2)) checkpoints/lewm/single_task/seed$s/pusht cem 100 0 1 42 & done
wait
bash $p/branch.sh 4 94000 256 pilot &
bash $p/exposure.sh &
wait
for s in 3072 3073 3074;do bash $p/native.sh pure$s $((s%2)) checkpoints/intact/single_task/seed$s/pusht cem 100 0 & done
# Enable this diagnostic only after checking supported regret and conflict.
if [ "${RUN_FEEDBACK_DIAGNOSTIC:-0}" != 1 ];then wait;exit 0;fi
bash $p/branch.sh 6 95000 512 fit
bash $p/train.sh
wait
bash $p/native_adapt.sh 6 direct &
bash $p/native_adapt.sh 4 cem &
bash $p/original.sh &
bash $p/short.sh &
bash $p/assess.sh 6
bash $p/forward.sh &
bash $p/fresh.sh &
bash $p/swap.sh &
wait
(cd "$r"; sha256sum exp*.pt hf/adapt*/*.pt short*.pt hf/lewm_import/*.pt hf/checkpoints/*pusht*/*.pt >weights.sha256)
