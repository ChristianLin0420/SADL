#!/bin/bash
# Launch from the root of the full committed checkout on the original server.
# A fresh output directory prevents collisions with saved runs.
set -euo pipefail
root=/root/workspaces/agent2_mh_peira_svreg
base="$root/interaction_6c10218"
dest=$(mktemp -d "$root/capacity_replay.XXXXXXXX")
echo "Replay directory $dest"
git archive HEAD experiments src | tar -xf - -C "$dest"
cd "$dest"
p=experiments/cpa_capacity
o=docs/mh_peira/conditional
mkdir -p runs/capacity "$o/capacity"
for d in cross decision gate2a visual dynamic fast margin; do
    test -d "$base/runs/$d"
    ln -s "$base/runs/$d" "runs/$d"
done
for d in decision interaction timing pusht dynamic margin; do
    ln -s "$base/$o/$d" "$o/$d"
done
test -f runs/fast/clips.npy
cp "$o/interaction/val_truth.npz" "$o/capacity/natural_truth.npz"
bash "$p/run.sh" 0 synthetic 0 & pid=$!
bash "$p/run.sh" 1 synthetic 1
wait "$pid"
bash "$p/run.sh" 0 banks
bash "$p/run.sh" 0 factor
bash "$p/wave.sh" cache old B A H S
for tag in fit dev shift conflict arm tint; do
    bash "$p/wave.sh" cache "$tag" B H S
done
bash "$p/wave.sh" head B H S
bash "$p/wave.sh" cert old
bash "$p/wave.sh" cert dev
bash "$p/new.sh" fresh
bash "$p/new.sh" transfer A B H S
bash "$p/new.sh" head B H S
bash "$p/new.sh" cert old
bash "$p/new.sh" cert dev
for wave in wave new; do
    bash "$p/$wave.sh" solve fit
    bash "$p/$wave.sh" solve score
    bash "$p/$wave.sh" transfer sweep
    bash "$p/$wave.sh" refit
    bash "$p/$wave.sh" joint
    bash "$p/$wave.sh" export
done
echo "Finished. Run the CPU analysis in $dest"
