# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

[Review the seven-page report](report.pdf) · [Original thresholds](PROTOCOL.md) · [All continuation results](outcomes.csv) · [Implementation](../../../../experiments/cpa_encoder_dynamics/)

**Decision — hold confirmation and Cube.** The predeclared fixed conditional map improved pose-wise success but failed the joint, replay and natural-performance tests. Only one development seed qualified. This directory includes the full unfavorable comparisons.

## Rebuild the review offline

Run at the SADL repository root or the extracted review archive root. The archive includes the four prior outcome files used for rescoring. No GPUs, server, large checkpoint files or PushT installations are needed for these tables. The analysis used Python 3.12, NumPy, pandas and Matplotlib. TeX Live with pdflatex is needed only to rebuild the PDF. The GPU software used the prior Python 3.10 environment with torch 2.6.0+cu124.

```bash
set -e
for m in math_check mechanism results sensitivity audit figures; do
  python -m experiments.cpa_encoder_dynamics."$m"
done
cd docs/mh_peira/conditional/encoder_dynamics
pdflatex -halt-on-error -interaction=nonstopmode report.tex
pdflatex -halt-on-error -interaction=nonstopmode report.tex
```

## Evidence map

| Files | Interpretation |
|---|---|
| stability, fixed, paths, random_init and independence CSVs | Float64 stability, discrete fixed gain, random starts and projection noise. The exact zero saddle is stationary. |
| synthetic0/1.csv, synthetic_summary.csv, synthetic_paired.csv | 3,600 cells paired over 20 seeds. Equal weighting across capacities and contact regimes. Each training example uses the same sensor noise across counterfactual poses. The H1 component is one-step direct energy with coefficient .002. The arm readout rows are frozen for projected corrections. Conflict blocks the useful coordinate. The absent input removes the object before mixing. The zero-head control learns both factors from zero gain. The initial readout is constructed, not an empirical training collapse. |
| branches.csv, pulse.csv, effects.csv, qualification.csv | Bits designate heavy sampling, kept object cue and strong pressure in that order. 1 means enabled. All 36 branches include per-step logs and per-path errors. Short pulses use four paths and a reduced probe fit. Compare full 24-path endpoints for qualification. Factor contrasts average over unselected bits and difference over selected bits. |
| trajectory.csv and trajectory JSON | Added functional measurements every 32 steps by rerunning the eight primary forks. All model state differences were exactly zero at the endpoint. Other branches have functional endpoint measures only. |
| design, fit and dev banks (NPZ) | Starts 85000–85255, 71000–72023 and 73000–73255 respectively. Each uses two independent 16-command banks, eight features and 25 steps per action. The 1,536 pairs require 98,304 matched individual command executions, excluding generation of starting scenes. Fit and dev starts are reused development data. Interaction targets use image measurements. Generic grid and color targets are separate. |
| signal.csv, null.csv and summary tables | For each seed, checkpoint and basis, 16 groups of four disjoint 16-pair batches. First estimates update, second estimates expected decrease, third supplies a scrambled target for the exploratory control, fourth evaluates. Same-start diagnostics use the other action bank. Null controls were added after seeing positive single-step changes. They use equal parameter length. A zero target still evaluates on the true test labels. |
| representation.csv and repr JSON | 52 endpoints. Raw linear and fixed random ReLU expansions on separate rotation paths, and held-out cross-bank scores. Z denotes deployed embeddings. H denotes preprojection features. This sensitivity analysis uses ridge 10. The original path readouts use ridge 1. |
| exposure.csv and 7540 arm receipts | Two matched continuations of H1 from different pressures and ten additional corrections from 101. Every arm has 256 assisted and 256 unassisted steps. Methods share H1 batches. Extra work varies with the correction. Read on and off as update 1280 and 1536. Replay targets acquisition features. Distill targets acquisition differences. Direct targets are visible position and three angle harmonics. Random and shuffled are diagnostic controls. Unprojected CPA bypasses the guard. |
| decision.csv and score files | 40 evaluations. The deployed score consumes the usual history, candidate actions and goal. The original development decoder fits 576 scenes, with 192 calibration scenes. Refit uses a fresh head per checkpoint. Frozen applies the acquisition head. Natural uses 512 starts with 32 commands. Val uses a separate 128-start, 64-command mixed panel, including raw donors. Paired uses 512 unfiltered starts and conflict uses 128 screened pairs. Conflict requires both poses to have some successes and failures. Exclusive means no common successful command while both poses are reachable. Regret is binary best-available success minus chosen success. Calibration is mean top score minus observed success. |
| paired.csv, paired_intervals.csv, cluster.csv | Paired wins and losses. For pose pairs the default event is joint success. The cluster file adds separate within-pair average success. Error differences are oriented so that positive means better. Crossed intervals for the factorial study use 10,000 seed and path draws. Primary rescue intervals use 20,000 start or path draws at quantiles .0125 and .9875 to account for the H1 and replay contrasts separately per endpoint. Cluster sensitivities use ordinary 95% intervals. No interval here certifies training-seed generalization. |
| feedback.csv, feedback_*.npz | **Use these corrected results only.** Recreate the pre-reset source from the episode and verify every selected outcome against the archived truth. The older closed field in score NPZs is retained solely to count mismatches. Its initial state was stepped twice. The suffix protocol uses zero padding for ranking and executes 15 remaining steps. The exploratory renew protocol proposes 32 fresh commands, executes 25 steps after 10 and is a separate budget. Neither is a full receding-horizon benchmark. |
| inventory.csv, *_device.json, models.tsv, checkpoints.sha256 | Timings, allocator peaks, server receipts, hashes for inference copies and local checkpoint manifest. The 12 acquisition and main forks include optimizer state. The other 52 local copies store inference weights only. Inventory hashes refer to original training snapshots. Device tags authenticate the process against physical card UUIDs at launch. |

## Repeat the GPU experiment

Use a fresh run directory in the prepared SADL tree. The base revision was 88d35cb5aafd66c3515529421d8aa3a483f3f907. It requires the existing training and measurement caches from the interaction, compatibility and decision studies, the original PushT training HDF5 and the prior dependencies. The offline archive omits those large training inputs. Restore the existing directory layout for runs/visual, runs/fast, runs/cross, runs/decision and runs/compatibility. Keep the older compatibility and interaction truth files. Existing metrics in this folder are completion receipts, so use a clean copy of this output folder containing only the protocol for a new experiment. The original cache used a dedicated RAM disk. A persistent disk with enough space also works. Preserve the assigned devices. The script below lists the dependencies in order and uses conservative concurrency for replay.

```bash
set -eu
E=experiments/cpa_encoder_dynamics
D=runs/encoder_dynamics
N=docs/mh_peira/conditional/encoder_dynamics
mkdir -p "$D/cache" "$N"
bash "$E/run.sh" 0 forks &
a=$!
bash "$E/run.sh" 1 design &
b=$!
bash "$E/wave.sh" common
wait "$a"
wait "$b"
bash "$E/wave.sh" branches 0 &
a=$!
bash "$E/wave.sh" branches 1
wait "$a"
for g in 0 1; do
  bash "$E/run.sh" "$g" synthetic "$g" &
  bash "$E/run.sh" "$g" transmit "$g" &
done
wait
python -m experiments.cpa_encoder_dynamics.math_check
python -m experiments.cpa_encoder_dynamics.mechanism
# The script above asserts the exact one-seed qualification before intervention.
bash "$E/run.sh" 0 rescue 7540 base &
bash "$E/run.sh" 1 rescue 7540 weak &
wait
bash "$E/queue.sh" 0 &
a=$!
bash "$E/queue.sh" 1
wait "$a"
bash "$E/run.sh" 0 archive > "$N/models.tsv"
for m in score feedback representation; do
  bash "$E/run.sh" 0 "$m" 0 &
  a=$!
  bash "$E/run.sh" 1 "$m" 1
  wait "$a"
done
bash "$E/wave.sh" trajectory
bash "$E/wave.sh" nullcheck
```

The actual run overlapped the CPU forks, branch waves, score jobs and interventions on two cards. Both GPUs sustained high utilization. Starting a sixth full learner on GPU 0 exceeded memory. The failed direct arm was relaunched from 101 and completed. The revised queue waits for the previous process to report training progress before scheduling another. All completed endpoints have 256 updates per stage. The original model backups can be checked using the audit module with the local backup directory as its argument.

## Claim limits

The study examines supervised acquisition and continued H1 learning. It does not identify spontaneous lock-in in a cue-free encoder trained from scratch. The cue-free H1 continuation begins from the same supervised A. The extra panels use existing development starts, one qualifying training seed and no independent confirmation. We used acquisition-to-current head transfer and per-model refits, not an exhaustive bidirectional swap. The main visual intervention uses one fixed learning rate and no tuning sweep. A correlation with predictive loss cannot separate shrinkage from alignment. Learned head dynamics in a scalar model do not establish transformer curvature.
