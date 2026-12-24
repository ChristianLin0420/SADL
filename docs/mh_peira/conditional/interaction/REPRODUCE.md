# Reproducing the PushT interaction experiment

## Recompute the analysis on a CPU

Run from the SADL root or the extracted review archive. Python 3 with NumPy and Matplotlib is sufficient for all reported comparisons and figures. The PDF build uses pdfLaTeX and Latin Modern. The review archive contains raw decision scores, validation truth, cue arrays, compact model receipts and the analysis scripts. It omits the simulator installation, large image inputs and GPU checkpoints. Verify the archive manifest before generating fresh artifacts.

~~~bash
python -m experiments.cpa_interaction.analysis
python -m experiments.cpa_interaction.figures
python -m experiments.cpa_interaction.tables
cd docs/mh_peira/conditional/interaction
pdflatex -halt-on-error report.tex
pdflatex -halt-on-error report.tex
~~~

The analysis verifies the individual score hashes and native scores, paired outcomes, SVD optimality, available score bounds and exact restoration checks. It rebuilds treatment means and changes using actual physical selections. The command-subspace projection additionally requires the saved learned auxiliary heads for regeneration. Its per-context numerical decomposition is included in subspace.npz.

## Train on the original two-card machine

Use an isolated directory with the prior SADL checkout and frozen data. The original image, decision and episode data remain at the locations below. The CPU replay above uses only the delivered evidence. The training rerun needs the existing Python environment, simulator, raw episodes and prior study caches. No data download or installation is implicit. The device check pins the physical UUIDs from the preceding experiment. On different hardware revalidate that mapping before running.

The following Bash commands run from a full checkout containing this branch and write into a fresh directory. The original evidence is excluded. The launcher preserves the dependency order and masks each worker before Python starts. Barriers synchronize full waves for a portable replay. The measured run overlapped ready jobs across waves via tmux.

~~~bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
root=/root/workspaces/agent2_mh_peira_svreg
run=$(mktemp -d "$root/interaction_reproduction.XXXXXXXX")
git archive HEAD | tar -x -C "$run" --exclude='docs/mh_peira/conditional/interaction/*' --exclude='docs/mh_peira/conditional/decision' --exclude='docs/mh_peira/conditional/pusht' --exclude='docs/mh_peira/conditional/timing'
cd "$run"
mkdir -p runs docs/mh_peira/conditional/interaction
for pair in decision_5cbb07e/decision timing_91ea5cc/pusht timing_91ea5cc/timing; do
  study=${pair%/*}
  folder=${pair#*/}
  ln -s "$root/$study/docs/mh_peira/conditional/$folder" "docs/mh_peira/conditional/$folder"
done
ln -s "$root/repo_sadl/runs/gate2a" runs/gate2a
ln -s "$root/visual_2b40eea/runs/visual" runs/visual
ln -s "$root/decision_5cbb07e/runs/decision" runs/decision
ln -s "$root/dynamic_e7e5266/runs/dynamic" runs/dynamic
ln -s "$(mktemp -d /dev/shm/cpa_reproduction.XXXXXXXX)" runs/fast
test -r /root/shared_wm_data/hf/datasets/pusht_expert_train.h5
test -r docs/mh_peira/conditional/decision/evidence/fit.npz
bash experiments/cpa_interaction/reproduce.sh
/root/envs/mh_peira_svreg/bin/python -m experiments.cpa_interaction.analysis
~~~

The measured study ran at /root/workspaces/agent2_mh_peira_svreg/interaction_6c10218. Its persistent model archive is runs/cross/checkpoints under that directory. It includes the A and B parent states with optimizers, every later model's weights, auxiliary readouts and the B transfer heads. The protected arms also need B in deployment. Full temporary learner states and cached clips were stored in a private shared-memory directory. Do not depend on RAM across a restart. Raw checkpoint hashes can differ after serialization on another system. Compare state tensors and numerical outputs as well as file integrity.

## Read the controls

| Keys | Intervention |
|---|---|
| A, B | Acquisition at 768, competition at 1,024 |
| EC, EF | Weighted and ordinary alignment applied during competition |
| TEC, TEF | Same early branches after the 256-update H1 tail |
| H, F, C | Late H1 only, ordinary alignment, weighted alignment |
| Y, D | Absolute-response control, auxiliary with detached encoder |
| P, Q | Weighted and ordinary with 16 projected coordinates preserved |
| N, W | Mispair the second pose across scenes or misalign its commands |
| U, V | Ordinary and weighted with green-channel patch features |
| K, S | Pusher-only response, Slow SVReg adaptation |
| RC, RF | Corrected-input repeat of C and F, unchanged endpoint targets |
| actions, rgb | Command and RGB decision controls without a trained visual encoder |

All head scores use the same candidate ordering. For natural starts the first 32 proposals define the primary endpoint. The last 32 are a separate random comparison. A larger score wins except for the native rollout distance. Matched arrays are ordered by scene, pose and command. The raw key shift in original matched scores supplies a uniform tint and changes only the first frame of four scenes. The corrected repeats use a distinct background on every scene for that key. The contrast names yaw and shift in contrasts.csv refer to the rotation and translation panels respectively. The names fixed and native identify separate decision rules.

## Deviations and failure history

- The first replay counted internal renderer calls and stopped on an assertion. Capturing only the 64 endpoint images per scene at the cue extractor resolved it. All 16,384 commands and their extracted responses matched exactly. The patch arms used this verified replay.
- The simulator retained background color across resets. In the initial run only the first scene in each process had mismatched start colors. The archived original study remains intact. The corrected rerun initialized the tint before any rendering. It checked all state hashes, actions, endpoint cues and validation physics. Rerendering the common goal changes a few edge pixels. The first strict check caught this. We held the stored weak targets constant to isolate the input-image difference. The maximum cue differences are recorded in background.json.
- The fixed visits and treatment settings were evaluated directly on four development seeds. There was no separate induction search. The bootstrap family, subspace decomposition, pixel-level audit and corrected runs are development diagnostics. The same underlying contexts and seeds are reused. The corrected runs add no independent replication units.
- The auxiliary gradient budget applies to projected features. The replay compares combined post-clip visual encoder gradients and the isolated third-batch encoder gradients. Per-step norm fields are full model norms before clipping. GPU peak memory is the allocator high-water mark within a worker. Individual durations overlap.
- Calibration examples, model restarts, rendering replays and derived scores do not add independent task episodes. The experiment used no confirmatory tasks, fallback router, visual Cube training or change to the production SADL launcher.
