#!/bin/bash
# Run in the prepared staging checkout with its original escape data and a fresh output directory.
set -eu
export CUDA_VISIBLE_DEVICES=0,1
j=experiments/cpa_continue
t=/dev/shm/agent2_fb14/continuation
test ! -e "$t" || { echo "Use a fresh output location"; exit 1; }
bash "$j/group.sh" pilot 6 0 32 &
p=$!
bash "$j/group.sh" screen 8
bash "$j/group.sh" tokens 4
bash "$j/group.sh" rich 6
wait "$p"
bash "$j/group.sh" synth 4
bash "$j/group.sh" path 4
bash "$j/group.sh" transition 8
bash "$j/group.sh" library 6
bash "$j/group.sh" refresh 8 0 32
bash "$j/group.sh" feedback 6
cd "$t"
find . -type f ! -name manifest.sha256 -print0 |sort -z |xargs -0 sha256sum >manifest.sha256
