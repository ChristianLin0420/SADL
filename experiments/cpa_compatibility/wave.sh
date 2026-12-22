#!/bin/bash
set -euo pipefail
p=experiments/cpa_compatibility
ids=()
for s in 7520 7521 7530 7531 7522 7523 7532 7533; do
    bash "$p/run.sh" "$((s%2))" "$1" "$s" "${@:2}" >"runs/compatibility/$1$s.log" 2>&1 &
    ids+=("$!")
done
failed=0
for id in "${ids[@]}"; do wait "$id" || failed=1; done
exit "$failed"
