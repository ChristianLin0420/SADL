#!/usr/bin/env bash
set -eu
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/src:$PWD"
d=docs/mh_peira/conditional/allocation
sha256sum -c "$d/evidence/compatible.sha256"
n=$(python -c 'import sys,json; print(json.load(open(sys.argv[1]))["n"])' "$d/policy.json")
run_case() {
  python -u -m experiments.allocation.run "$1" --eps .015 --n "$n" --bank "$2" > "../$1.log" 2>&1
}
run_case scarce "$1" &
main=$!
run_case joint "$1" &
joint=$!
run_case easy "$1" &
easy=$!
run_case background "$1" &
bg=$!
run_case archive "$1" &
old=$!
run_case fresh "$2" &
fresh=$!
status=0
for pid in "$main" "$joint" "$easy" "$bg" "$old" "$fresh"; do
  wait "$pid" || status=1
done
exit "$status"
