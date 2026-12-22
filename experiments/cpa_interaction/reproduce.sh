#!/usr/bin/env bash
# Equivalent dependency order for an isolated, empty experiment directory.
set -euo pipefail
cd "$(dirname "$0")/../.."
I=experiments/cpa_interaction
J=docs/mh_peira/conditional/interaction
mkdir -p "$J" runs/cross runs/fast
if [[ -e "$J/cache.json" || -e runs/fast/clips.npy ]]; then
  echo "Use an empty study workspace with the previous PushT caches attached." >&2
  exit 1
fi
cp runs/dynamic/{sweeps,new_sweeps}.npz runs/cross/
worker() {
    local name="$1"
    shift
    bash "$I/exec.sh" "$@" >"runs/cross/$name.log" 2>&1 &
    jobs_to_wait+=("$!")
}
barrier() {
    local pid
    for pid in "${jobs_to_wait[@]}"; do wait "$pid"; done
    jobs_to_wait=()
}
jobs_to_wait=()
worker cache 0 cache
worker verify 0 verify
worker natural 1 natural
worker train_bank 0 scenes train
worker rotation 1 scenes rotation
worker translation 0 scenes translation
barrier
worker patches 0 patches
worker background 1 background prepare
worker export 0 export
worker examples 0 examples
for s in 7520 7521 7522 7523; do worker base$s $((s%2)) base "$s"; done
barrier
worker smoke0 0 smoke 7520
worker smoke1 1 smoke 7521
barrier
for g in 0 1; do
    bash "$I/exec.sh" "$g" score "$g" >"runs/cross/score$g.log" 2>&1 &
    audits+=("$!")
    bash "$I/exec.sh" "$g" native "$g" >"runs/cross/native$g.log" 2>&1 &
    audits+=("$!")
done
for s in 7520 7521 7522 7523; do
    worker "train${s}_0" $((s%2)) train "$s" EC TEC C N P U Y D
    worker "train${s}_1" $((s%2)) train "$s" EF TEF F W Q V H S
done
barrier
for s in 7520 7521 7522 7523; do
    worker replay$s $((s%2)) replay "$s"
    worker negative$s $((s%2)) negative train "$s"
done
barrier
for s in 7520 7521 7522 7523; do
    for k in RC RF; do worker "clean${s}_$k" $((s%2)) background train "$s" "$k"; done
done
barrier
for pid in "${audits[@]}"; do wait "$pid"; done
for g in 0 1; do
    worker "neg_eval$g" "$g" negative score "$g"
    worker "clean_eval$g" "$g" background score "$g"
done
worker archive 0 archive
worker subspace 0 subspace
barrier
bash "$I/exec.sh" 0 provenance
