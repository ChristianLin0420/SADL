#!/bin/bash
set -euo pipefail
s="$1"
p=experiments/cpa_capacity
fire() { bash "$p/run.sh" $((s%2)) "$1" "$s" "${@:2}"; }
await_file() {
 for attempt in {1..360}; do
    if [ -s "$1" ]; then return 0; fi
    sleep 5
 done
 exit 1
}
for k in A B H S; do
 await_file "docs/mh_peira/conditional/capacity/${s}_${k}_train.json"
 if [ "$k" == B ]; then
    await_file runs/capacity/conflict.npz
    await_file runs/capacity/tint.npz
 fi
 fire transfer "$k"
 if [ "$k" != A ]; then fire head "$k"; fi
 if [ "$k" == B ]; then fire solve fit; fi
done
fire solve score
fire cert old
fire cert dev
fire transfer sweep
