# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

## PushT visual review

Read [the report](MANUSCRIPT.pdf), [the design](PROTOCOL.md) and [the figures](figures/). The matched late visual experiment did not demonstrate an object recovery or planning benefit specific to CPA. Cube remains on hold. The branch is `codex/mh-peira-svreg`. At the start the verified remote ref was `c98b584cb376aa02b9f7fdba181ee9620822a4bf`. We used local base `2b40eea8b801fa4400825c40e88410327f23667c`, including the adaptive synthetic implementation. The archived server code includes the later PushT changes. [GPU environment](environment.txt) records resolved packages. The remote checksum list covers the research scripts present on the server, tests, design and all evidence files. SHA256SUMS adds the portable analysis and report.

## Reproduce the conclusions without a GPU

Start at the repository or review ZIP root with Python, NumPy, pandas, SciPy and Matplotlib. Checksums apply before rerendering. On Linux, sha256sum -c also works.

```bash
A=docs/mh_peira/conditional/pusht
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
shasum -a 256 -c "$A/remote.sha256"
shasum -a 256 -c "$A/SHA256SUMS"
python -m experiments.cpa_pusht.reproduce
```

This verifies receipts and all candidate choices and recomputes the main contrast tables in a temporary directory using archived scores and outcomes. For editable plots and a PDF rebuild in a working copy run

```bash
python -m experiments.cpa_pusht.figures
python -m experiments.cpa_pusht.coverage
(cd docs/mh_peira/conditional/pusht && pdflatex -halt-on-error MANUSCRIPT.tex)
```

## Evidence index

* [All 35 conditions](evidence/summary.csv), [per seed](evidence/per_seed.csv), [simultaneous intervals](evidence/intervals.csv), [decision decomposition](coverage.csv), [goal components](evidence/components.csv), [motion groups](evidence/by_motion.csv) and [coverage groups](evidence/by_coverage.csv). Success is a fraction. Distance is in pixels and wrapped angle in radians.
* [Training](evidence/training.csv), [mask fits](evidence/masks.csv), [activity](evidence/activity.csv), [tensor comparisons](evidence/weights_check.csv), [readout and motion](evidence/representations.csv), [ridge sensitivity](evidence/sensitivity.csv). File hash equality in activity is different from tensor equality in weights_check. Peak allocation is cumulative within the training process. Rank -1 marks steps without a rank calculation.
* [Outcomes](evidence/outcomes.csv.gz), [choices](evidence/decisions.csv.gz), [routes](evidence/routes.csv.gz) and [candidate actions](evidence/bank.npz). Scores in scores_SEED_METHOD.npz include fit parameters. ref_SEED.npz supplies common cap scores. Index 32 is a diagnostic only. Expert rank uses the underlying unfiltered scorer. Helped and hurt compare block position error with A native, using a one-pixel margin. The direct method switches in an alternative low-innovation basis.
* [Inputs](evidence/inputs.json), [split](evidence/split.json), [checks](evidence/checks.txt). Five device receipts identify one physical GPU 0. The 30 trained checkpoints and 50 feature arrays remain on the server under /root/workspaces/agent2_mh_peira_svreg/visual_2b40eea/runs/visual. Their hashes are stored in the fit and audit JSON records. Raw images, checkpoint binaries and the original HDF5 are external dependencies for new training.

## Full visual reproduction on GPU 0

Use a fresh extraction on the research server with the recorded environment, the earlier gate2a episode and pixel cache, and all 40 gate2af exports. The original HDF5 must be available at /root/shared_wm_data/hf/datasets/pusht_expert_train.h5. The commands below keep archived results separate from fresh outputs, since completed fits and features would otherwise be reused. Run once from a fresh, isolated directory. Independent jobs ran concurrently in the original pilot. The serial order below satisfies the same dependencies.

```bash
set -eu
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD"
export PATH=/root/envs/mh_peira_svreg/bin:$PATH
export WANDB_MODE=disabled INTACT_SKIP_UNUSED_PATCH_MEAN=1 SDL_VIDEODRIVER=dummy HF_HUB_OFFLINE=1
base=/root/workspaces/agent2_mh_peira_svreg/repo_sadl
A=docs/mh_peira/conditional/pusht
test ! -e runs
mkdir runs
ln -s "$base/runs/gate2a" runs/gate2a
ln -s "$base/runs/gate2af" runs/gate2af
mv "$A/evidence" "$A/reference_evidence"
mkdir "$A/evidence"
python -m pytest -c /dev/null --rootdir=. --confcutdir=. --import-mode=importlib -q tests/test_cpa_pusht.py
python -m experiments.cpa_pusht.data
python -m experiments.cpa_pusht.tasks
python -m experiments.cpa_pusht.score frozen_heads
python -m experiments.cpa_pusht.train
python -m experiments.cpa_pusht.score tuned_heads
for stage in routes examples sensitivity analysis diagnostics verify figures coverage
do
  python -m "experiments.cpa_pusht.$stage"
done
```

The archived design fixes the seed lists and last-update selection. The simulator table, selected candidates and saved summaries are the reproducibility targets. Timings, process IDs, GPU memory high-water marks and serialized file hashes can differ between runs. The archived report is static and should be checked against any new results before reuse.
