#!/bin/bash
set -eu
E=experiments/cpa_encoder_dynamics
D=runs/encoder_dynamics
g=$1
shift
tmux new-session -d -s "cpa7540_${*: -1}_$g" "bash $E/run.sh $g $* > $D/${*: -1}_$g.log 2>&1"
