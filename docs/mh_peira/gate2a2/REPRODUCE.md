# PushT replication • evidence and reproduction

The completed pilot is [4f7bd16](https://github.com/ChristianLin0420/SADL/commit/4f7bd16bb0f9ef7c94524cd1a8aebf1dd01bb83f). The training code and approved proposal were committed at f9ac01d. The evaluator and statistical rules were committed at 56a71a8. Only the reporting copy operation and presentation were subsequently revised.

## Check the archived tables

From the branch root with Python, pandas, NumPy and Matplotlib installed, the following two modules verify the archived data and rebuild the figures. They need neither model weights nor GPU access.

```bash
export CUDA_VISIBLE_DEVICES=1
python -m experiments.pusht_replication.verify
python -m experiments.pusht_replication.figures
```

The [verification suite](verification.log) passed 46 tests. [Training receipts](training.json) cover 10 parent checkpoints and 50 endpoints. [Planning receipts](planning.json) cover 50 evaluations. All receipts name physical GPU 1. Training phase durations sum to 25.17 hours, CEM evaluation durations to 3.44 hours and peak training allocation to 50,618 MiB on one NVIDIA L20Y. There were zero recorded jitter events. The [software snapshot](environment.txt) includes local wheel paths. The server retains the HDF5 file, cache, optimizer state and weights.

## Reproduce the completed protocol

Use the isolated server environment and a fresh output directory layout. The implementation expects the [original PushT pilot](../GATE2A.md) with its completed split, training cache and CEM configuration in `runs/gate2a`. Keep that unchanged. Archive outputs separately when replicating. The original [follow-up input IDs](../pusht_evidence/diagnostics_original_inputs.json) identify all 512 previous test probes including the 128 simulator forks. The previous planner had 50 tasks with some overlap, yielding 547 unique exclusions. Of 1,322 remaining eligible episodes, seed 24831 drew 562 without replacement, allocating 512 to probes and 50 to CEM. The first 128 new probes are the physical replay cases. No outcome determined selection. The evaluator-only planner manifest assigns unused test episodes to its ignored validation bucket. Training and actual validation IDs remain unchanged.

```bash
export CUDA_VISIBLE_DEVICES=1
source /root/envs/mh_peira_svreg/bin/activate
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export WANDB_MODE=disabled INTACT_SKIP_UNUSED_PATCH_MEAN=1
mkdir -p runs/gate2ar
nvidia-smi --id=1
python -m experiments.pusht_replication.design
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m pytest -q tests/test_pusht_replication.py tests/test_replication_analysis.py tests/test_pusht_extension.py tests/test_pusht.py tests/test_mh_peira_svreg.py > runs/gate2ar/tests.log
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -u -m experiments.pusht_replication.develop
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -u -m experiments.pusht_replication.train
python -u -m experiments.pusht_replication.evaluate
python -m experiments.pusht_replication.analysis
python -m experiments.pusht_replication.figures
python -m experiments.pusht_replication.verify
```

The original run used tmux session `agent2_gpu1` with the CUDA mask set before imports in every shell. The evaluation window waited for `finals.json`. A VPN interruption did not restart either job. In an existing sealed workspace, skip training and evaluation and begin at the analysis step to rebuild the package. The evaluator deliberately rejects a change to its frozen source hashes.

### Records and deviations

- [Train freeze](freeze.json), [development](development.json), [episode partition and image hashes](partition.json), [parent bank](parents.json), [endpoint hashes](finals.json), [evaluation freeze](eval_freeze.json), [measurement hashes](measurements.json) and [CEM hashes](plans.json) document provenance. Development seed 4099 confirmed matching initial predictions, action normalization and exact next-update replay with the shuffled loss. Training used batch 256, tail 120, context three, eight images per clip and stride five. No action enters the PEIRA moments.
- [Shared probe choices](ridges.json) use minimum mean validation squared error in training-standardized target units, independently per layer and factor across 50 models. Ties favor stronger regularization. Position groups chose .001 at both layers. Orientation chose 1 at CLS and 100 after projection. [Training trajectories](curves.csv) always use .001 for eligibility. [Final readouts](endpoints.csv) use the shared choices. The [sensitivity table](sensitivity.csv) includes every candidate.
- The fixed grid moves one body independently with three new offsets, two axes, two sides and two orientations. Each route is encoded in a separate forward pass. Distinctness uses exact output equality. Flat responses have undefined jaggedness. [Route rows](routes.csv) preserve all 4,800 site–model–factor–scene combinations. Position and orientation are diagnostic labels only.
- Action evaluation uses the preceding episode's final action block in cyclic test order, preserving earlier commands. Pair assignment compares the sum of squared distances for correct versus swapped predictions. Undefined cosines receive zero. Relative RMSE is the square root of the ratio of summed squared differential error to summed squared true change, computed within each endpoint. [Action rows](actions.csv) separate swaps and physical forks. [Planner trials](planner.csv) use 300 candidates, 30 iterations, top 30, no actor, five action blocks of five primitive steps, replanning every block, budget 50, goal offset 25, seed 42.
- [Paired comparisons](comparisons.csv) orient all effects so positive favors early H1. For errors this is comparator minus early H1. Bootstrap seed 24680 draws 10,000 samples of the ten paired training seeds. [Conditional intervals](conditional.csv) instead resample task or episode positions jointly across all seeds. They omit retraining uncertainty and any dependence from cyclic donor reuse. [Per-seed deltas](paired_seeds.csv) show leave-one-out effects.
- The original evaluation completed all measurements and planning. Its chained analysis exited during copying because `shutil.copyfile` was passed a directory. The [reporting patch](report-fix.patch) uses `shutil.copy` for the two archival copy operations. The original analysis SHA-256 was `05e35e24b86c6a4c23e9062be803fb454e26c0e77ddf211badce32f8f3bd3ae1`. The corrected SHA-256 is `f50f03259766bb2ab0b248dd964d794fb2e46208413e66ccf3cc22b545bad1d7`. Rerunning analysis matched all 15 previously scored files against the [pre-fix checksums](precopy.sha256). No model, split, seed, readout, comparison or trial was changed.
