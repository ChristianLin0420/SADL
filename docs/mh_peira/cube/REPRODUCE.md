# Reproducing the Cube comparison

Run from the SADL root. The [proposal](../Cube-proposal.md), [protocol](Protocol.md), [frozen manifest](freeze.json) and [software snapshot](packages.txt) describe this run. The server used Python 3.10, PyTorch 2.6.0+cu124 and two NVIDIA L20Y cards. Code and rules were frozen in c4b95fe on top of e1f46c9. Later modules under experiments/cube_review only score and report. The packaged tables, image samples, compressed traces and PCA subset suffice for offline checks. Use a checkout with the Git paths intact.

## Offline review

```bash
export PYTHONPATH="$PWD/src:$PWD"
python -m experiments.cube_review.check
python -m experiments.cube_review.figures
python -m experiments.cube_review.review
```

The checker uses NumPy 2 and pandas. Matplotlib and markdown-it-py are needed to rebuild the report. It verifies the frozen source and included run hashes, integrates the seed curves, repeats the primary bootstrap, reconstructs the exact original planner JSON checksums and independently recomputes hits and errors. Solver traces are gzip-compressed JSON lines, one object per endpoint keyed by seed and condition. Fields include every observed post-action cube position, target, hit, timing and budget counters. Internal candidate tensors and videos were not retained.

## Full run

Use a fresh output directory for a new run. Avoid overwriting the evidence from the completed study. The original run is under /root/workspaces/agent2_mh_peira_svreg/repo_sadl/runs/cube on the study server, with the isolated environment /root/envs/mh_peira_svreg. Provide at least 160 GB free disk, 65 GB free shared memory, EGL, liblz4 development files and the dependencies above. The source is [SADL's dataset](https://huggingface.co/DavidSunok/SADL/tree/main/datasets). Fetch uses the mirror in fetch.py with file length and full SHA-256 validation. An identical prepositioned file also works.

```bash
source /root/envs/mh_peira_svreg/bin/activate
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 INTACT_SKIP_UNUSED_PATCH_MEAN=1 WANDB_MODE=disabled
python -m experiments.cube.fetch
gcc -fopenmp -O3 -fPIC -shared experiments/cube/frames.c -llz4 -o runs/cube/frames.so
OMP_NUM_THREADS=5 BLOSC_NTHREADS=2 python -u -m experiments.cube.frames
python -m experiments.cube.data
CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 python -m experiments.cube.routes
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m pytest -q tests/test_pusht_locality.py tests/test_pusht_replication.py tests/test_replication_analysis.py tests/test_pusht_extension.py tests/test_pusht.py tests/test_mh_peira_svreg.py tests/test_pusht_locality_eval.py tests/test_pusht_confirm.py tests/test_pusht_confirm_eval.py tests/test_cube.py
python -m experiments.cube.smoke
python -m experiments.cube.measure probe_dev 1
python -m experiments.cube.planning 4299_A
python -m experiments.cube.freeze
bash experiments/cube/run.sh
CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 python -m experiments.cube_review.supplement 0 &
p0=$!
python -m experiments.cube_review.supplement 1 &
p1=$!
wait "$p0" && wait "$p1"
python -m experiments.cube_review.analysis
python -m experiments.cube_review.verify
python -m pip list --format=freeze > docs/mh_peira/cube/packages.txt
python -m experiments.cube_review.check
python -m experiments.cube_review.figures
python -m experiments.cube_review.review
```

The training launcher sets per-process physical masks, verifies device UUIDs, collects all weight hashes, writes validation cohorts before held-out replay, then admits up to three concurrent planning workers per card. Training can resume from the last snapshot. A new run will have different timestamps, driver process IDs, timing measurements and associated metadata hashes. Do not mix records between runs. The written interpretation and fixed example captions describe this specific study. Review them before reusing plots with different results.

The test evaluation uses a fresh standardized probe per snapshot on a common fit set. Columns beginning Z refer to the learned projection and H to encoder CLS. The arm column denotes the treatment except in ridges.csv where the treatment column is explicit and arm is the gripper score. The early suffix means normalized first-half integral, mid is 50%, and unsuffixed endpoint metrics in endpoints.csv are final. Paired contrasts use first condition minus second even when smaller is better. Blank entries denote inapplicable or undefined values. The traces, not an assumption of 50 active tasks for every solve, determine workload.
