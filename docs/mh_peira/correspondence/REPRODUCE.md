# Appendix C · Reproduction and data index

[Manuscript](PAPER.md) · [Analysis rules](PROTOCOL.md) · [Historical Cube setup](../cube/REPRODUCE.md) · [Software versions](../cube/packages.txt)

## Verify offline

Start at the repository root. The rendered review, tables and figures work offline without the simulator. The Python checker needs NumPy, pandas and PyTorch. The renderer needs Matplotlib and markdown-it-py. The archived package contains source, measurements, and coordinate traces. It excludes the simulator dataset, model weights, optimizer checkpoints and image cache.

```bash
export CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -m experiments.correspondence.check
python -m experiments.correspondence.figures
python -m experiments.correspondence.review
```

The regression command was `python -m pytest -m "not gpu" -q tests/test_cube.py tests/test_final_gate.py tests/test_mh_peira_svreg.py`. All 41 selected tests passed. The excluded test requires physical GPU 1. The planner audit checks the actual GPU 0 receipts after the handoff.

The checker reconstructs the hashes for raw suffix logs and archived planner outputs, differentiates the exact objective in float64, validates the pairing identity and scalar Hessian, checks recorded source hashes, reconciles every suffix pair count and learning rate, repeats both decision contrasts and replays the first-hit rule over all archived planner trajectories. The full verifier below additionally uses the original data to recheck world coordinates, device assignments and rollout counts.

## Rebuild the analyses on the research host

Use the original SADL checkout and its matched Python 3.10 environment. This stage requires the retained experiment files. It does not start optimizers, create a simulator rollout or require the temporary image cache.

```bash
cd /root/workspaces/agent2_mh_peira_svreg/repo_sadl
source /root/envs/mh_peira_svreg/bin/activate
export PYTHONPATH="$PWD/src:$PWD" CUDA_VISIBLE_DEVICES=0
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 WANDB_MODE=disabled
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 INTACT_SKIP_UNUSED_PATCH_MEAN=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m experiments.correspondence.analysis
python -m experiments.correspondence.verify
python -m experiments.correspondence.explain
python -m experiments.correspondence.check
python -m experiments.correspondence.figures
python -m experiments.correspondence.review
```

## Historical generation record

This section records completed runs. The current allocation permits only physical GPU 0. Historical training and development modules encode the original two-card assignment internally. They should stay archived under this allocation. Full independent regeneration would require either restoring that allocation or creating a new single-device training manifest and using new device receipts. The one-card planning adapter already exists. No part of offline or analysis replay needs GPU 1.

1. The unpushed Steps 1–3 base was 435629e. The original [Cube procedure](../cube/REPRODUCE.md) created the order, validation split, disjoint routes and SVReg parent checkpoints in runs/cube. The parent and order hashes in [support](support.json) tie them to the new comparison. The temporary image cache was regenerated via `OMP_NUM_THREADS=5 BLOSC_NTHREADS=2 python -u -m experiments.cube.frames`.
2. Under the environment above and the historical device masks, the module prefix was `python -m experiments.correspondence.` followed by `match`, `smoke` and `freeze` in that order. Development used excluded 4299. The training source and protocol were committed as 619d0ab. [Design](design.json) hashes both sources and prior artifacts. The initial `bash experiments/correspondence/run.sh` stopped on count telemetry. Commit 9bf97c8 added the reporting correction. The successful launcher was `bash experiments/correspondence/counted.sh`. It runs the original optimizer through the counting adapter, checks all exports, then evaluates all endpoints.
3. Each of `planning 4299_A retrieve`, `planning 4299_A guide` and `planning 4299_A pure` ran on the excluded goals before `dispatch freeze`. The [planner design](planner_design.json) hashes the planner, development outputs, model manifests and split. Production began with `dispatch` at c13465a. The device handoff ran `single freeze`, then parallel `single worker` processes and `single collect` under physical mask 0. Workers skip completed atomic files and hold per-job locks. A clean run uses a separate output root. Timings, checkpoint serialization and host receipts can change between runs.
4. The complete analysis includes the [original synthetic bank](../final_gate_evidence/RESULTS.md), [PushT confirmation](../gate2a4/REPRODUCE.md), [original Cube study](../cube/RESULTS.md) and [cross-study measurement definitions](../cross_study/METHODS.md). Earlier tables retain their original labels. Earlier Cube L is O here. PushT L refers to a different diagnostic.

## Table dictionary

| Question | Records |
|---|---|
| Which inputs and checkpoints were used? | [Support](support.json), [smoke](smoke.json), [finals](finals.json), [test file hashes](inputs.json), [device handoff](switch.json) |
| What changed in each suffix? | [Training](training.csv), [raw step logs](logs.jsonl.gz), [pair motion](motion.csv), [first-step forks](../cube/pairing.json) |
| What did every seed encode? | [Endpoint scores](endpoints.csv), [ridge sensitivity](ridges.csv), [route scores](routes.csv), [seed deltas](pairs.csv), [effects and omissions](effects.csv) |
| Which goals succeeded? | [Trials](planner.csv), [by seed](seed_results.csv), [by goal](goal_results.csv), [contrasts](downstream_pairs.csv), [all intervals](planner_stats.csv) |
| Was the solver budget correct? | [Solve counters](solves.csv), [timings](planning_times.csv), [audit totals](audit.json), [file hashes](plans.json), [new traces](traces.jsonl.gz), [historical traces](../cube/traces.jsonl.gz) |
| What was retrieved? | [First neighbors](neighbors.csv), [motion summary](retrieval_summary.csv), [bank code](../../../experiments/correspondence/prior.py) |
| What passed? | [Representation decision](decision.json), [utility decision](utility.json), [historical claim ledger](../cross_study/claims.csv) |

Z is the projection and H is encoder CLS. In the ridge table method identifies the condition and arm is a score. Elsewhere arm is the condition code. A is SVReg, E early, L matched late, C shuffled, S adapted Slow and O the historical full-support late condition. Planning keys prefix these letters with P for standard CEM, R for retrieval alone or G for guided CEM. Contrasts subtract the second method from the first. A positive error contrast is unfavorable. “Other” in planner statistics means movement without the lift criterion. In the observed set all such goals were below the start. Zero denotes a measured zero. A blank denotes an undefined or inapplicable value.

All new confidence intervals use 10,000 matched percentile draws with seed 24681. Perturbations of the representation use the seed as the sampling unit. Planner crossed intervals sample seeds and goals independently, then take the Cartesian product for each draw. Trial outcomes are paired across methods. The new intervention and planning amendment are separate questions. Secondary intervals are pointwise and exploratory. Original synthetic comparisons retain the original family adjustment and seed 24680.
