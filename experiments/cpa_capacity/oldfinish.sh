#!/bin/bash
set -euo pipefail
p=experiments/cpa_capacity
for n in {1..160}; do
  if [ "$(find runs/capacity -name '752?_conflict_S.npy' | wc -l)" = 4 ] && [ "$(find runs/capacity -name '752?_tint_S.npy' | wc -l)" = 4 ]; then break; fi
  sleep 3
done
bash "$p/wave.sh" solve score
bash "$p/wave.sh" refit
