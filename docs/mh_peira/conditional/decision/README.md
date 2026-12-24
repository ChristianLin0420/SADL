# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

Read [the eleven-page review and proofs](MANUSCRIPT.pdf). The directed proposals and shared switched head improved goal reaching. The CPA-specific transfer condition failed. This experiment ends at PushT.

## Evidence map

- [Design](PROTOCOL.md), [contrast definitions](CONTRASTS.md) and [proof source](proofs.tex). Base 5cbb07e9a8a9842ef6547190ce533b30c67a8a84 on codex/mh-peira-svreg. The protocol preceded rollouts. The contrast definitions preceded inspection of the decision comparisons. Idle removal and motion splits are supplementary.
- [Results](summary.csv), [seed rows](seeds.csv), [paired intervals](intervals.csv), [motion groups](motion.csv), [rule selection](calibration.csv), [probability diagnostics](scoring.csv), [idle restriction](ablation.csv) and [measurement audit](proxy.csv). Fractions use a 0 to 1 scale. Angles are radians and distances are simulator pixels. Random denotes native scoring on the random bank. Other rules use the directed bank. A protected decision has no separate ranking AUC. Improved, lost and changed are relative to the corresponding native choice on the directed bank and should be ignored for the action and RGB controls, which lack a native model.
- [All choices](choices.npz) and [test simulator endpoints](endpoints.npz) suffice for reproduction of all 229 intervals. Each column of choices maps to the corresponding method and rule in columns. Rows run over seeds 4200 through 4209 with 256 tasks in order. Indices 0 to 31 are directed and 32 to 63 random. Both zero commands are retained. Outcomes contain pusher XY, block XY, block angle, pusher velocity XY, pusher travel, contact and terminal hit. Axis order is task, candidate, field. The initial and goal arrays contain the first seven fields.
- [Task manifest](evidence/tasks.json), [checkpoint hashes](evidence/weights.json), [test receipts](checks.txt), [environment](environment.txt), [figures](figures/) and [implementation](../../../../experiments/cpa_decision/). The 70 per-head JSON records include training curves and model hashes. The 50 encoders also have four calibration tests and a feature hash each. A margin of 2 denotes fallback to native. All GPU receipts correspond to physical device 0.
- [Complete remote file manifest](remote.sha256) covers 166 files verified on the experiment server. The portable package contains compact choices and all test outcomes instead of the large candidate score matrices. Its SHA256SUMS lists its own files. Full raw scores, training labels, commands, weight binaries and the decision log remain on the server. The original visual data and previous encoders are separate dependencies.

## Portable replay

From the repository root or extracted ZIP root, use Python 3.10+ with NumPy, pandas, SciPy and Matplotlib. Check the hashes before rerendering.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
B=docs/mh_peira/conditional/decision
shasum -a 256 -c "$B/SHA256SUMS"
python -m experiments.cpa_decision.replay
python -m experiments.cpa_decision.figures
(cd "$B" && pdflatex -halt-on-error MANUSCRIPT.tex)
```

The portable replay reconstructs task-level measurements from stored selections, matches ten physical metrics in each seed row, and rebuilds all intervals in a temporary directory. Independent reconstruction of the selections from floating-point model scores is available in the full server archive below. PDF and SVG metadata may vary across renders.

## Complete server evidence

The full raw archive is available on the research host at /root/workspaces/agent2_mh_peira_svreg/decision_5cbb07e/PushT-decision-raw.tar.gz. It contains the experiment evidence, including the 70 fitted decision heads. SHA-256 is b6a6ccfcad9756d3a1debe5da7507bb5e9ffb0a2ba89e2337c1005a0c1a9a792. The large raw transfer was slow, so the local ZIP carries the per-task replay and the complete aggregate tables. To rerun the score audit in the original research directory, use the environment below and run

```bash
cd /root/workspaces/agent2_mh_peira_svreg/decision_5cbb07e
export CUDA_VISIBLE_DEVICES=0 PATH=/root/envs/mh_peira_svreg/bin:$PATH
export PYTHONPATH="$PWD/src:$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c docs/mh_peira/conditional/decision/remote.sha256
python -m experiments.cpa_decision.analysis
python -m experiments.cpa_decision.audit
python -m experiments.cpa_decision.extra
```

The full score analysis regenerates CSV files and can change compressed metadata. Check archived hashes before running it. The score arrays store three switch probabilities, three constant probabilities, six stratum-specific probabilities and the motion probability, in this order. Within each triplet the events are joint hit, pusher proximity and block pose hit. The native cost is minimized. Other scores maximize joint hit probability. The 70 learned heads and frozen feature caches can be inspected under runs/decision on the host.

## Regenerate trajectories and train decision heads only

Use a separate fresh checkout or ZIP extraction on the same server, with the historical dataset, episode manifest, donor pool, fitted visual weights and previous environment present. Visual checkpoints are loaded read-only. The previous pilot is /root/workspaces/agent2_mh_peira_svreg/visual_2b40eea and the HDF5 is /root/shared_wm_data/hf/datasets/pusht_expert_train.h5. Independent processes overlapped in the original run. This serial order preserves dependencies and prevents reuse of existing decision files.

```bash
set -eu
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD"
export PATH=/root/envs/mh_peira_svreg/bin:$PATH
export WANDB_MODE=disabled INTACT_SKIP_UNUSED_PATCH_MEAN=1 SDL_VIDEODRIVER=dummy HF_HUB_OFFLINE=1
base=/root/workspaces/agent2_mh_peira_svreg/visual_2b40eea
B=docs/mh_peira/conditional/decision
test ! -e runs
mkdir runs
for name in visual gate2a gate2af
do
  ln -s "$base/runs/$name" "runs/$name"
done
mv "$B/evidence" "$B/reference_evidence"
mkdir "$B/evidence"
python -m pytest -c /dev/null --rootdir=. --confcutdir=. --import-mode=importlib -q tests/test_cpa_decision.py
for stage in tasks cache fit analysis audit extra figures
do
  python -m "experiments.cpa_decision.$stage"
done
```

Use the stored reference results to compare a regenerated run. Hardware-dependent numerical differences, timing, serialization and receipts can change. Recompute all reported quantities before reusing the manuscript with a different run. No Cube training or visual encoder updates are part of this workflow.
