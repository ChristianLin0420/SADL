#!/usr/bin/env bash
# Run on the verified Cube server from the repository root.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/src:$PWD" INTACT_SKIP_UNUSED_PATCH_MEAN=1
out=runs/cube_lift
for receipt in lift_dev0 lift_dev1; do
    until [[ -f "$out/$receipt.exit" ]]; do sleep 15; done
    if [[ $(cat "$out/$receipt.exit") != 0 ]]; then
        printf 'Failed job %s\n' "$receipt"
        exit 1
    fi
done
python -m experiments.cube_lift.verify_fallback val 4300_L
# A paired finite-sample lower bound can establish the registered empirical
# coverage margin before every unresolved bank has finished.
until python -m experiments.cube_lift.gate_ready; do
    if [[ -f "$out/lift_coverage0.exit" ]]; then
        test "$(cat "$out/lift_coverage0.exit")" = 0
        python -u -m experiments.cube_lift.coverage val --workers 8
        python -m experiments.cube_lift.gate_ready
        break
    fi
    sleep 30
done
python -m experiments.cube_lift.analyze val --decide
python -m experiments.cube_lift.figures val
if ! python -c 'from experiments.cube_lift.design import ROOT, read; import sys; sys.exit(not read(ROOT / "development_decision.json")["advance"])'; then
    printf 'Development did not meet the registered rule. Confirmation remains sealed.\n'
    exit 0
fi
keys_a=()
keys_b=()
for arm in L A C; do
    for seed in $(seq 4300 4311); do
        if ((seed % 2 == 0)); then keys_a+=("${seed}_$arm"); else keys_b+=("${seed}_$arm"); fi
    done
done
python -u -m experiments.cube_lift.control test --keys "${keys_a[@]}" --modes base matched >"$out/lift_confirm_even.log" 2>&1 &
p1=$!
python -u -m experiments.cube_lift.control test --keys "${keys_b[@]}" --modes base matched >"$out/lift_confirm_odd.log" 2>&1 &
p2=$!
# Allow both workers to report completion before moving into confirmation analysis.
s1=0
s2=0
wait "$p1" || s1=$?
wait "$p2" || s2=$?
((s1 == 0 && s2 == 0))
python -u -m experiments.cube_lift.control test --keys 4300_L --replay-fallback
python -m experiments.cube_lift.verify_fallback test 4300_L
python -u -m experiments.cube_lift.coverage test --workers 8
python -m experiments.cube_lift.analyze test
python -m experiments.cube_lift.figures test
python -m experiments.cube_lift.report
