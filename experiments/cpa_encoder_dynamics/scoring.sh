#!/bin/bash
set -eu
for g in 0 1;do
 tmux new-session -d -s cpa7540_score$g "bash experiments/cpa_encoder_dynamics/run.sh $g score $g >runs/encoder_dynamics/score$g.log 2>&1"
done
