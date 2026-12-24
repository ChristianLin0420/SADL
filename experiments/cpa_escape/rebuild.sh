#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
w=${1:-../CPA-review/Feedback/escape}
python -m experiments.cpa_escape.report "$w" val cert test
python -m experiments.cpa_escape.audit "$w" live probe support official
python -m experiments.cpa_escape.history "$w"
python -m experiments.cpa_escape.verify "$w"
python -m experiments.cpa_escape.figures
