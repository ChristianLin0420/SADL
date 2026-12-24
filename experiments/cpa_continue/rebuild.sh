#!/bin/bash
set -eu
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
w=${1:-../CPA-review/Feedback/continuation}
python3 -B -m experiments.cpa_continue.report "$w"
python3 -B -m experiments.cpa_continue.results "$w"
python3 -B -m experiments.cpa_continue.transfer "$w"
python3 -B -m experiments.cpa_continue.transfer "$w" refresh
python3 -B -m experiments.cpa_continue.figures
