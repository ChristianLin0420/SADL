#!/bin/bash
set -euo pipefail
p=experiments/cpa_capacity
bash "$p/run.sh" 0 factor
for tag in arm tint; do bash "$p/wave.sh" cache "$tag" B H S; done
