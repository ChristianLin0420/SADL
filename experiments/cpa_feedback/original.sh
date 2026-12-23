#!/bin/bash
set -e
p=experiments/cpa_feedback
bash $p/entry.sh 1 convert
bash $p/native.sh originalImported 1 lewm_import cem 100 0
