# Gate 2A.3 · Integrity and reproducibility

The initial GitHub, server and local revision was `7798cd510761e8b463990274f61c9f89fb1dd616`. The server and local review checkout contain the training protocol commit `70cacf5` and the frozen evaluation commit `27cd28d`. The review files use the frozen training and evaluation sources unchanged. The archived results are sufficient to rebuild the figures in the full research checkout.

The previous 50 checkpoints, training curves and exports matched their SHA-256 records. New episode selection used only IDs and lengths, with seed 24832. The diagnostic development routes and test routes are separate from each other and from both earlier grids. Training used one NVIDIA L20Y, logical CUDA 0 mapped to physical GPU 1. All 48 training checks and three additional evaluation tests passed. Excluded training seed 4098 matched initial predictions and produced identical next updates after restart in W and D. The 20 new runs exited successfully, and the common measurement receipt was written for all 60 endpoints before the planner started.

The original outputs are under `runs/gate2a` and `runs/gate2ar`. The new run is `runs/gate2al` in the remote SADL checkout. These are the reproduction commands for a fresh output directory with those original dependencies available. Do not launch a second training pass in the active workspace.

```bash
export CUDA_VISIBLE_DEVICES=1
cd /root/workspaces/agent2_mh_peira_svreg/repo_sadl
source /root/envs/mh_peira_svreg/bin/activate
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export INTACT_SKIP_UNUSED_PATCH_MEAN=1 WANDB_MODE=disabled
mkdir -p runs/gate2al
nvidia-smi --id=1
python -u -m experiments.pusht_locality.diagnose
python -u -m experiments.pusht_locality.design
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m pytest -q tests/test_pusht_locality.py tests/test_pusht_replication.py tests/test_replication_analysis.py tests/test_pusht_extension.py tests/test_pusht.py tests/test_mh_peira_svreg.py > runs/gate2al/tests.log
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -u -m experiments.pusht_locality.develop
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -u -m experiments.pusht_locality.train
python -u -m experiments.pusht_locality.lags
python -m pytest -q tests/test_pusht_locality_eval.py > runs/gate2al/evaltests.log
python -u -m experiments.pusht_locality.evaluate
python -m experiments.pusht_locality.analysis
python -m experiments.pusht_locality.audit
python -m experiments.pusht_locality.robustness
python -m experiments.pusht_locality.verify
python -m experiments.pusht_locality.figures
python -m experiments.pusht_locality.review
```

## Audit coverage

- The [combined verification run](verification.log) checks all 51 tests, then validates the raw CEM output, endpoint hashes, source hashes, all paired estimates, outcome tables, counts and GPU receipts. The [test environment](environment.txt) describes the installed packages. Some entries refer to server-specific packages. The model weights, original HDF5 dataset and complete optimizer states stay on the server.
- [Training receipt](training.json) and [evaluation receipt](planning.json) cover all six arms. New W and D training took 11.18 summed hours and peaked at 50,460 MiB allocated. CEM took 4.07 summed hours. Probe evaluation, cache setup and I/O add time. Each CEM job used physical GPU 1, with ten solves. CEM did not enforce deterministic algorithms. The audit confirms stored outputs, without rerunning 3,000 simulator trials.
- The [episode split](partition.json) specifies 1,109 exclusions, 512 clips and 50 disjoint test tasks from 760 eligible episodes. The first 128 probe clips supply simulator forks. [Controlled poses](poses.json) record both independent translations. The development and test route definitions differ from the two earlier grids. Scene generation verifies bounds, physical poses, no contact and distinct renders within each route. [Validation results](validation.csv) summarize the separate development grid.
- [Frozen source hashes](freeze.json), [evaluation hashes](eval_freeze.json), [endpoint records](finals.json), [metrics hashes](measurements.json) and [plan hashes](plans.json) record the original execution. [Raw planner hashes](cem_audit.csv) were added on reconnection. Full raw verification requires that workspace. The source and CSV verification module can run in the research checkout without training. Launch from the repository root with the package paths above.
- The fixed basis probe uses 512 training anchors, an exponential radial basis on standardized features, and ridge 1. Inverse probes use ridge 100, predicting normalized 5 × 2 commands from a start latent or a pair. No test-informed optimization was used.
- [Primary contrasts](comparisons.csv) use positive values for an advantage of the first arm on errors, success and readouts. Exploratory ranks use the reported numerical direction, without treating every increase as better. [Paired rows](paired_seeds.csv) contain each seed's effect and the mean after leaving that seed out. [Conditional intervals](conditional.csv) resample tasks at fixed seeds. [Crossed intervals](crossed.csv) and correlations were added after inspecting outcomes and never enter the frozen decision rules.

The code uses the previous study's inputs as described in the [Gate 2A.2 reproduction guide](../gate2a2/REPRODUCE.md). Where a complete prior run is available, `python -m experiments.pusht_locality.verify` checks the tables and `python -m experiments.pusht_locality.figures` redraws all panels. The frozen split and hashes guard against substitutions. [Return to results](RESULTS.md).
