# Reproducing Cube action ranking

## Review from archived data

From the SADL repository root with Python, NumPy, pandas and Matplotlib available:

```bash
python -m experiments.action_ranking.check
python -m experiments.action_ranking.figures
```

The checker reconstructs the argmins, distances, empirical regret bounds and first-hit success from the archived arrays. It repeats the paired crossed interval for the main control contrast. The PNG and SVG figures are generated from the exported CSV tables.

## Generate the study

The experiment starts from the existing Cube data, cached frames, split and frozen checkpoints documented in the [prior reproduction guide](../correspondence/REPRODUCE.md). The data and weights stay on the research host. From the repository root using the existing environment:

```bash
source /root/envs/mh_peira_svreg/bin/activate
export CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl
export PYTHONPATH="$PWD/src:$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 INTACT_SKIP_UNUSED_PATCH_MEAN=1
python -m experiments.action_ranking.bank freeze
python -m experiments.action_ranking.bank 0 1
python -m experiments.action_ranking.model val
python -m experiments.action_ranking.analyze val
sha256sum experiments/action_ranking/{model,analyze,control}.py runs/action_ranking/selection.json > runs/action_ranking/score-freeze.sha256
python -m experiments.action_ranking.model test
python -m experiments.action_ranking.analyze test
python -m experiments.action_ranking.analyze stats
python -m experiments.action_ranking.control
python -m experiments.action_ranking.audit
python -m experiments.action_ranking.check
python -m experiments.action_ranking.figures
```

The bank accepts a shard index and shard count. The study built four disjoint shards (indices 0–3) with each EGL context using physical GPU 0. The audit uses the frozen paths and split from the archived run. In a new output directory, the recorded manifests will reflect that run's exact files. The model scorer can resume completed checkpoints and the planner can resume completed seed/score pairs. Verify the archived data and reproduction checks in a clean copy before comparing figures from a new run.

## Artifacts and units

| File | Contents |
|---|---|
| [design.json](design.json), [selection.json](selection.json), [score-freeze.sha256](score-freeze.sha256) | Frozen tasks, model hashes, validation-selected score and scales |
| [candidate_bank.npz](candidate_bank.npz), [candidate_physics.csv](candidate_physics.csv) | Commands, post-action cube trajectories, contact, initial and target positions, and candidate class |
| [scores.npz](scores.npz) | Per-checkpoint arrays with axes task, score channel and candidate. The channel order follows the return in the [scorer](../../../experiments/action_ranking/model.py). |
| [ranking_val.csv](ranking_val.csv), [ranking_test.csv](ranking_test.csv), [ranking_stats.csv](ranking_stats.csv) | Choices, physical regret, Spearman, concordance, pointwise paired crossed intervals and sample counts |
| [control_traces.npz](control_traces.npz), [control.csv](control.csv), [control_stats.csv](control_stats.csv) | All closed-loop actions, positions, first hits, contrasts and device receipts |
| [decision.json](decision.json) | Primary control estimate and performance rule |

The validation and confirmation sets have one start per episode. Physical distances are in cm in the tables, except the physical squared regret and bound columns in m². The true stored physical arrays use meters. “Expert-inclusive” contains the same 128 proposals plus eight diagnostic candidates. “Encoded” means scoring actual simulator endpoint images, which are available only to the diagnostic. Undefined correlations are blank and their contributing case counts are reported. Success intervals use fractions, which become percentage points when multiplied by 100. Bootstraps keep the complete matched array and resample training seeds and goals independently. The plots show pointwise uncertainty.
