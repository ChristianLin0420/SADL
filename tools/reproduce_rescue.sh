#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD"
PYTHON=/root/envs/mh_peira_svreg/bin/python
mkdir -p runs/mh_rescue
"$PYTHON" -u -m experiments.linear_dynamics.run_rescue > runs/mh_rescue/rescue.log 2>&1
# Bootstrap only metadata; numerical candidates run with the frozen CPU backend.
"$PYTHON" -c 'import torch; from pathlib import Path; from experiments.linear_dynamics.run_stationarity import data_identity; from experiments.linear_dynamics.run_lockin_benchmark import cached_splits; from experiments.linear_dynamics.runner import source_digest,write_json; root=Path("runs/mh_rescue"); seeds=list(range(20,25)); datasets=[cached_splits(root,s) for s in seeds]; write_json(root/"stationarity/frozen_protocol.json",dict(source_digest=source_digest(),seeds=seeds,dimensions=[4,6],iterations=1000,data_identity=data_identity(datasets),objectives=["svreg","h1_joint","mh_joint","peira_only"],windows=64,directions=64,precision="float64"))'
"$PYTHON" - <<'PY'
import json
from pathlib import Path
from experiments.linear_dynamics.runner import write_json
root=Path('runs/mh_rescue')
frozen=json.loads((root/'stationarity/frozen_protocol.json').read_text())
frozen.update(execution_device='cpu',random_direction_backend='cpu',
              note='All 40 candidates recomputed on CPU; partial GPU candidates excluded. Same seeds/budgets and deterministic windows; CPU RNG directions differ from GPU RNG draws.')
path=root/'stationarity_cpu/frozen_protocol.json'
if path.exists():
    assert json.loads(path.read_text())==frozen
else:
    write_json(path,frozen)
PY
  pids=()
  for worker in 0 1 2 3; do
    "$PYTHON" -u tools/parallel_stationarity.py --worker "$worker" > "runs/mh_rescue/worker${worker}.log" 2>&1 &
    pids+=("$!")
  done
  result=0
  for pid in "${pids[@]}"; do wait "$pid" || result=1; done
  [[ "$result" == 0 ]]
"$PYTHON" -c 'import json; from pathlib import Path; from experiments.linear_dynamics.runner import write_json; root=Path("runs/mh_rescue/stationarity_cpu"); rows=[json.loads(p.read_text()) for p in sorted(root.glob("seed*.json"))]; assert len(rows)==40; write_json(root/"stationarity_results.json",rows);write_json(root/"STATIONARITY_COMPLETE.json",dict(candidates=len(rows),stationary=sum(r["full"]["stationary"] for r in rows),saddles=sum(r["full"]["strict_saddle_evidence"] for r in rows)))'
"$PYTHON" tools/report_rescue.py > runs/mh_rescue/report.log 2>&1
echo COMPLETE > runs/mh_rescue/EXTENSION_STATUS.txt
