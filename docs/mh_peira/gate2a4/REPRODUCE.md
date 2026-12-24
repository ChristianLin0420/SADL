# Reproducing the final PushT confirmation

The fork branch `codex/mh-peira-svreg` was verified against GitHub, local and server checkouts at `a72ce6cd550fcb2a585f7880d023e155655faba4`. The study design is in bd9c25e and d7dc6d0. Revisions ddd6164, d6a152d and e6f501b handle undefined diagnostics, two devices and the immutable common start. The training and measurement receipts record hashes of the code that ran. The tests and report use that code without changes to the decision rule.

## Inspect the archive without training

Run from the research branch root with the [recorded Python environment](environment.txt). The website and figures are already rendered. The first commands require no GPU computation, original dataset or checkpoints. The goal summary uses archived displacements.

```bash
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -m experiments.pusht_confirm.verify
python -m experiments.pusht_confirm.goals
python -m experiments.pusht_confirm.figures
python -m experiments.pusht_confirm.review
```

The [verification run](verification.log) passed 62 tests and the original-file and portable checks. The archived code recomputes the rule, effect directions, paired intervals, group totals, initial equality and episode alignment. The raw audit requires the server. [Training contract](freeze.json) · [Evaluation contract](eval_freeze.json) · [Measurement hashes](measurements.json) · [CEM hashes](plans.json) · [Planning receipts](planning.json) · [Held-out partition](partition.json) · [Render poses](poses.json)

## Recreate the experiment

Use a **fresh output location** for a new run. The completed remote archive is `runs/gate2af` under the root below. The prior PushT inputs from [the earlier run](../gate2a3/REPRODUCE.md) must be present, including `runs/gate2a` data, split, planner template and the `runs/gate2al` partition, ridges and freeze receipts. Dataset path is `/root/shared_wm_data/hf/datasets/pusht_expert_train.h5`. We kept images, optimizer states, raw logs and model checkpoints on the server. The archive includes numeric outputs and hashes. Its contents alone cannot train models.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=1
cd /root/workspaces/agent2_mh_peira_svreg/repo_sadl
source /root/envs/mh_peira_svreg/bin/activate
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export WANDB_MODE=disabled INTACT_SKIP_UNUSED_PATCH_MEAN=1
test ! -e runs/gate2af || { echo 'Use a fresh checkout with the prior runs available.'; exit 1; }
mkdir -p runs/gate2af
nvidia-smi --query-gpu=index,uuid,name,memory.free,driver_version --format=csv
python -u -m experiments.pusht_confirm.design
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m pytest -q tests/test_pusht_locality.py tests/test_pusht_replication.py tests/test_replication_analysis.py tests/test_pusht_extension.py tests/test_pusht.py tests/test_mh_peira_svreg.py tests/test_pusht_locality_eval.py tests/test_pusht_confirm.py tests/test_pusht_confirm_eval.py
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -u -m experiments.pusht_confirm.develop > runs/gate2af/dev.log 2>&1
python -m experiments.pusht_confirm.prepare_freeze
CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 python -u -m experiments.pusht_confirm.locked 0 > runs/gate2af/paired0.log 2>&1 &
pid0=$!
CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 python -u -m experiments.pusht_confirm.locked 1 > runs/gate2af/paired1.log 2>&1 &
pid1=$!
wait "$pid0"
wait "$pid1"
python -u -m experiments.pusht_confirm.evaluate
python -u -m experiments.pusht_confirm.balance
python -u -m experiments.pusht_confirm.analysis
python -u -m experiments.pusht_confirm.audit
python -u -m experiments.pusht_confirm.robustness
python -u -m experiments.pusht_confirm.verify
python -m experiments.pusht_confirm.goals --extract
python -m experiments.pusht_confirm.figures
```

The narrative describes the recorded run. After any genuine rerun reconcile the text, titles and conclusions with its numbers before regenerating the HTML. A fresh directory does not contain the superseded launches. To reproduce the validation-only comparison on the original server, use `python -m experiments.pusht_confirm.restart_audit`. It reads only the curves and completeness indicators of those earlier jobs and verifies no test results exist for them.

## Execution details and deviations

- Two NVIDIA L20Y cards, driver 550.127.08, PyTorch 2.6.0+cu124. The initial plan assigned GPU 1. After authorization for both cards, all final training and CEM used one visible device per process and verified logical device zero against the assigned physical UUID. Training ran one model per card at a time. Final training summed to 22.42 device-hours and peaked at 50,447 MiB allocated, excluding the preflight and superseded attempts. CEM summed to 3.94 worker-hours, with concurrent workers on both cards. Worker times overlap.
- The automatic planner queue checks memory and utilization. After the first two workers per card saturated compute with spare memory, we ran five additional disjoint jobs per card using the same evaluator and nonblocking locks. From a second shell with the same setup, the extra command was `CUDA_VISIBLE_DEVICES=0 python -u -m experiments.pusht_confirm.extra 0` and the matching command with both zeroes replaced by 1 on the other GPU. We started each subsequent job after its predecessor exited. These jobs took ten of the 40 model evaluations already in the design. The default launch suffices to replay every model. Do not start late extra workers while the main workers are closing the queue. CEM deterministic algorithms were off. The recorded trial audit verifies the realized run, without assuming a bitwise-identical simulation replay.
- Smoke seed 4199 initially exposed a reduced-precision pair-count mismatch. We fixed counting before production and verified first predictions, weighted gradients, exact next-step replay and scheduled switch-off. See [development record](development.json) and [log](dev.log). A constant representation in an early baseline also exposed undefined correlations that failed equality on resume. The comparison tolerates corresponding missing correlation entries. Unavailable scale diagnostics are missing. No paired metric in the [omission list](undefined.json) required dropping a seed.
- Before holdout access the first loss mismatch for 4200 (.22619 vs .22515) triggered an all-arm restart. Use the locked launcher above for production. The helper `prepare_freeze` recreates the original training contract without launching the superseded single-card path. It was checked against the frozen file. A newly generated run can differ across processes and hardware. The original serialized per-seed states are retained on the server.
- A and E use the same train order, 224 px inputs, stride five, bf16, 192 features, peak learning rate .0005, cosine scheduling, .01 warmup fraction, weight decay .001 and global norm clip 1. PEIRA ridge is .1. EMA updates use the current moments on the first update and a cosine coefficient from .5 to .05 over 2,509 steps. M and L change only auxiliary pair selection relative to E. Validation uses a .001 standardized ridge. Final held-out probes use the inherited [ridge settings](ridges.json). The nonlinear dictionary uses 512 training features and ridge 1. Inverse action uses ridge 100. M and L include state-dependent sampling, which would be unavailable in a label-free deployment.
- The 10,000 paired percentile draws use seed 24680 for seed-only and task-only intervals. Crossed draws independently resample both axes with seed 261215. The additional task decomposition uses 261216 and the start and target from the original dataset 25 steps apart. The installed stable-worldmodel 0.1.0 implementation checks the joint position and angular thresholds in `envs/pusht/env.py` and accumulates successes in `world/world.py`. The exported XY and angle errors describe only the block at the end. Subgroups, correlations and the previous-launch comparison are exploratory. No multiplicity correction was applied. The [frozen criteria](../Gate-2A4.md) are unchanged.

[Read the findings](RESULTS.md) · [Offline review](review.html)
