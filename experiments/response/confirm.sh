#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/src:$PWD"
D=docs/mh_peira/conditional/response
sha256sum -c "$D/evidence/replay.sha256"
n=$(python -c 'import json; print(json.load(open("docs/mh_peira/conditional/response/policy.json"))["n"])')
run_case() {
    python -u -m experiments.response.run confirm "$1" --eta .15 --n "$n" >"../$1.log" 2>&1 || return 1
    python -u -m experiments.response.eval confirm "$1" --root .. >"../eval_$1.log" 2>&1
}
ids=()
for name in scarce joint easy background none variable random3; do
    run_case "$name" &
    ids+=("$!")
done
bad=0
for id in "${ids[@]}"; do wait "$id" || bad=1; done
exit "$bad"
