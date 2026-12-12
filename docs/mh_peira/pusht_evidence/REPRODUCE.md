# Reproduction and evidence guide

Run from the SADL branch root. The evidence is a snapshot of the completed study. To check the tables or rebuild the figures only, use the recorded Python environment and the two commands below. These two steps read no images or checkpoints.

```bash
export CUDA_VISIBLE_DEVICES=1
python -m experiments.pusht_extension.verify
python -m experiments.pusht_extension.figures
```

## Full run

Use a clean checkout with the same relative layout and the isolated Python 3.10 environment. For a fresh replication, write the new reports to a separate directory with `PUSHT_EVIDENCE_DIR=runs/gate2ax/new_review` for the report step. The figure and verification commands use the archived directory by default. Never replace the original study freeze with a different Git revision. For the existing frozen run, leave its data, outputs and original training files in place, and skip the original study stage. The [original procedure](../GATE2A.md) covers data verification, calibration, training and original planning. The original training commit is c03854c. The [reporting correction](../GATE2A_REPORT_FIX.json) preserves undefined route scores. The extension training source and design were committed at f111a28. The measurements were committed at 64f7c79. Code and split fingerprints are in [design.json](design.json) and [original_freeze.json](original_freeze.json).

```bash
export CUDA_VISIBLE_DEVICES=1
source /root/envs/mh_peira_svreg/bin/activate
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export WANDB_MODE=disabled INTACT_SKIP_UNUSED_PATCH_MEAN=1
nvidia-smi --id=1
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m pytest -q tests/test_pusht_extension.py tests/test_pusht.py tests/test_mh_peira_svreg.py
# After the original study and report
python -m tools.gate2a_cadence
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -u -m experiments.pusht_extension.train
python -u -m experiments.pusht_extension.measure original
python -u -m experiments.pusht_extension.measure early
python -u -m experiments.pusht_extension.plan
python -u -m experiments.pusht_extension.measure stress
python -u -m experiments.pusht_extension.check
python -m experiments.pusht_extension.report
python -m experiments.pusht_extension.figures
python -m experiments.pusht_extension.verify
```

Original artifacts reside in `runs/gate2a`. Extension outputs reside in `runs/gate2ax`. The folder `early/3074_C`, for example, is the early-only model coded E in the tables. Its internal training arm is C with a shorter EMA and an explicit bypass after update 2,509. The stress hook must be applied when reloading the four-coordinate models. The evaluation code handles this automatically. Training can resume at saved snapshots. Results are evaluated only after their own bank is frozen.

The recorded training phase durations total 4.17 hours for the original study, 1.67 for early-only and 4.28 for the stress test. The 21 CEM evaluations total 1.08 hours. Some evaluation overlapped training on the same GPU, so adding these durations overstates elapsed wall time. Peak training allocation was 50,616 MiB. The receipt checks cover physical GPU 1, a single NVIDIA L20Y. No solve required jitter. All 39 focused tests passed with the deterministic CUDA setting. An earlier invocation without that setting failed the reproducibility check. See [tests](test_cuda.log) and [environment](environment.txt). The environment is a resolved snapshot with machine-specific wheel paths.

## File map

- [Checkpoint receipts](receipts.json), [planning receipts](planner_receipts.json), [endpoint hashes](original_finals.json), [early hashes](early_finals.json), [stress hashes](stress_finals.json) and [input hashes](diagnostics_original_inputs.json) document the runs. The split hash, episode IDs and cache metadata remain with the original study. Model weights, the HDF5 file and the raw pixel cache stay on the server.
- [Original gate](original_results.json), [original metrics](original_metrics.csv), [parent classifications](parents.csv) and [validation trajectories](validation.csv) preserve the primary decision. Blank recovery cells mean the case was ineligible or no sustained recovery occurred. Check the status column.
- [Endpoints](endpoints.csv) and [means](means.csv) use H for encoder CLS, Z for projector and agent for pusher. A, B, E and C denote control, late, early-only and continuous H1. Prefix S denotes the four-coordinate intervention. Means weight training seeds equally. Missing CEM values indicate an unrun configuration.
- [Routes](routes.csv) contains one record per seed, site, factor and scene. Spread is RMS variation about the route mean divided by natural test spread. Relative error uses all displacements from the first pose. Jaggedness is the path-length ratio between the central portion of the raw line and its nine-point moving average. Undefined values remain blank. [Robustness](robustness.csv) re-encodes each route separately and reports a post-hoc sweep of ridge strength, without choosing a new primary readout.
- [Action rows](actions.csv) include the cyclic swap on 512 clips and two simulator outcomes on the first 128 clips. The assignment score compares correct versus swapped squared costs. Ties earn half credit. [Planning rows](planner.csv) use simulator units for XY, radians for angle and primitive steps for cadence. [Paired comparisons](paired.json) include differences by seed and intervals.
