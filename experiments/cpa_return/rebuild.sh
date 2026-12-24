#!/bin/bash
set -euo pipefail
w=${1:-../CPA-review/Feedback/return}
python experiments/cpa_feedback/check_assignment.py
python -m experiments.cpa_return.report "$w"
python -m experiments.cpa_return.analyze "$w" probe effects repeat official
python -m experiments.cpa_return.support "$w"
python -m experiments.cpa_return.attribution "$w"
python -m experiments.cpa_return.bank_report "$w"
python -m experiments.cpa_return.figures "$w"
python -m experiments.cpa_return.verify "$w"
