#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONPATH="$PWD/src:$PWD"
D=docs/mh_peira/conditional/use/evidence
python - <<'PY'
from experiments.use.targets import ROOT
import pandas as pd
d=pd.read_csv(ROOT/"scarce_11000_grid_decision.csv")
assert not d.eligible.any() and d.method.iloc[0]=="C11"
PY
run_condition(){
    name="$1_$3_$2"
    python -u -m experiments.use.train "$1" "$2" "$3" --level .05 --use 1 >"../$name.log" 2>&1
    python -m experiments.use.evaluate "$name" >"../eval_$name.log" 2>&1 &
    workers+=("$!")
}
workers=()
run_condition scarce cal 11100
run_condition scarce control 11100
run_condition scarce time 11100
for c in joint easy background random3 none variable slow; do
    run_condition "$c" stress 11000
done
for id in "${workers[@]}"; do wait "$id"; done
echo completed
