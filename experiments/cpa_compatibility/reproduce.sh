#!/bin/bash
# From the committed checkout on the original GPU host with the earlier development assets.
set -euo pipefail
root=/root/workspaces/agent2_mh_peira_svreg
base="$root/interaction_6c10218"
dest=$(mktemp -d "$root/compatibility.XXXXXXXX")
echo "Work directory $dest"
git archive HEAD experiments src | tar -xf - -C "$dest"
cd "$dest"
p=experiments/cpa_compatibility
o=docs/mh_peira/conditional
mkdir -p runs "$o/compatibility"
for d in cross decision gate2a visual dynamic fast margin capacity; do
    test -d "$base/runs/$d"
    ln -s "$base/runs/$d" "runs/$d"
done
for d in decision interaction timing pusht dynamic margin capacity; do
    ln -s "$base/$o/$d" "$o/$d"
done
ln -s "$(mktemp -d /dev/shm/compatibility.XXXXXXXX)" runs/compatibility
bash "$p/run.sh" 0 banks & banks=$!
bash "$p/run.sh" 1 natural & natural=$!
for step in phase contact; do
    bash "$p/run.sh" 0 "$step" & pid=$!
    bash "$p/run.sh" 1 "$step"
    wait "$pid"
done
wait "$natural"
wait "$banks"
bash "$p/run.sh" 0 recheck repeat
for job in extract model probes diagnose recheck; do
    bash "$p/wave.sh" "$job"
done
echo "Run CPU replay from $dest"
