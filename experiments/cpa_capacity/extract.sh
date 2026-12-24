#!/bin/bash
set -euo pipefail
p=experiments/cpa_capacity
for tag in fit dev shift conflict; do
  until test -s docs/mh_peira/conditional/capacity/${tag}_truth.npz; do
    if ! tmux has-session -t capacity_bank_67c2 2>/dev/null; then exit 1; fi
    sleep 4
  done
  bash "$p/wave.sh" cache "$tag" B H S
done
