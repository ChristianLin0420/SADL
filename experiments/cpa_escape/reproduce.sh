#!/bin/bash
# Use the prepared staging tree and fresh scratch. All multi-process groups split cards.
set -euo pipefail
j=experiments/cpa_escape
t=/dev/shm/agent2_fb14/escape
if test -e "$t";then echo "Use fresh scratch, existing results at $t";exit 1;fi
mkdir -p "$t"/{blocks,cache,logs,models,scores}
export PYTHONPATH="$PWD/src/model:$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
bash "$j/collect.sh" 8 & collect=$!
bash "$j/both.sh" cache & cache=$!
bash "$j/both.sh" synth
bash "$j/both.sh" trajectory
bash "$j/both.sh" mathcheck
wait "$collect"
test "$(find "$t/blocks" -name '*.npz'|wc -l)" -eq 480
wait "$cache"
test "$(find "$t/cache" -name '*.npz'|wc -l)" -eq 480
bash "$j/six.sh" reader
test "$(find "$t/models" -name '*.pt'|wc -l)" -eq 54
bash "$j/six.sh" update
test "$(find "$t/scores" -name '*_test.npz'|wc -l)" -eq 6
python -m experiments.cpa_escape.selection "$t"
bash "$j/official.sh" & online=$!
bash "$j/six.sh" probe
bash "$j/live.sh"
wait "$online"
bash "$j/backbone.sh"
test "$(find "$t/eval" -name evaluation.txt.json|wc -l)" -eq 12
test "$(find "$t" -name 'hist*.npz'|wc -l)" -eq 12
