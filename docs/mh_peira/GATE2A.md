# Can a temporal loss recover object information that a visual world model has lost?

**Gate 2A · proposed protocol for review · 12 December 2026**

Start from [SADL c0bc6ca](https://github.com/ChristianLin0420/SADL/commit/c0bc6ca6df18aa527825cc286aed76b2359cc8e9). This is a design proposal. All new budgets, thresholds and decision rules below are provisional until reviewed and frozen. No visual run is implied.

## What the paper should test

A model can predict the controllable pusher well while losing information about the block it needs to move. A variance floor can keep features spread out without specifying what they encode. PEIRA rewards directions that predictably persist between views. That incentive might help recover object information, but it might also reward the arm, background or camera. The decisive experiment follows **what is readable, what is lost, what returns and whether a planner can use it**.

The [fixed-bank synthetic study](https://github.com/ChristianLin0420/SADL/blob/c0bc6ca6df18aa527825cc286aed76b2359cc8e9/docs/mh_peira/final_gate_evidence/RESULTS.md) found a paired H1 gain of 0.4294 object R² over continued SVReg, with 95% interval [0.3531, 0.5084]. All 68 validation-selected donors finished readable with H1 and with MH. Only 62 also showed object loss on test before intervention. MH gained 0.00000349 R² over H1, with no measurable lead at 100-update resolution. The synthetic result motivates H1 as a baseline intervention. Neither visual transfer nor a strict saddle of the combined objective has been demonstrated.

**Change from the original hypothesis.** The pilot tests whether adding one-lag PEIRA helps in a nonlinear, action-conditioned visual model. The original MH superiority gate failed. Keep additional horizons as a separate falsifiable hypothesis. Report the synthetic null result even if later experiments favor MH. If visual rescue is absent, limit the claim to acquisition or retention where actually measured.

## 1. Freeze a small, paired study

Start with **PushT**, where pusher position and block pose can be assessed separately. Keep **Cube** untouched for a transfer check after the first review. Use single-task LeWM with images and actions only. Keep state labels outside the training objective and planner cost. Store a versioned protocol, code SHA, environment, split and data hashes, checkpoint schedule, evaluation tasks and random streams.

| Path per training seed | First 50% of updates | Last 50% | Question |
|---|---|---|---|
| A · control | SVReg | Continue SVReg | How much recovery happens on its own? |
| B · intervention | Same exact checkpoint as A | Add H1 to SVReg | Does adding H1 change an existing representation? |
| C · from scratch | H1 + SVReg | Continue H1 + SVReg | Does early exposure help acquisition or retention? |

Use seeds 3072, 3073 and 3074. One pass over the frozen training windows defines the total update budget. Save the parent after floor(half the updates). Finish and hash all three parents and their validation classifications before any fork. Continue **every** parent, including those without loss. A and B restart from identical encoder, projector, predictor, normalization buffers, AdamW state, LR schedule, data order, augmentations, dropout and SVReg direction streams. Initialize only the new PEIRA state in B. C shares A's initialization and training order. No extra warmup or optimizer reset at the switch.

This yields nine final models at about **7.5 single-task epoch equivalents** plus calibration and evaluation. Three seeds are a feasibility screen. They cannot support a rate estimate for rare collapse. Never expand the pool after viewing outcomes.

## 2. Establish clean data and control evaluation

1. Check the isolated remote environment and verify logical CUDA 0 maps to physical GPU 1 for both training and rendering. Keep the existing mask through subprocesses. Record GPU UUID, memory, disk and simulator versions. Use the designated workspace, environment and tmux session.
2. Under the shared cache lock, verify or obtain only `pusht_expert_train.h5`. Record the checksum, episode IDs and lengths, frame/action timing and target field definitions. Replay example training states to check block orientation, pusher coordinates, and action alignment.
3. Use the episode-manifest helpers in `src/model/utils.py` with proposed seed 901 and 80/10/10 train/validation/test episodes. Split before windowing. Reject duplicated or crossing episodes, including action histories and goals. Fit all data-dependent scaling on train only. Validate that model and planner use compatible action statistics. The stock training path computes statistics before a random window split.
4. Wire that same manifest into `eval/protocol.py` through the evaluation launcher. Precompute start, goal and planner seed tuples for all models. Reject missing, duplicate or misaligned results. Use training episodes for smoke checks and validation for development. Keep test labels and task outcomes sealed until every final checkpoint and analysis choice is frozen.

## 3. Integrate the visual objective without changing the comparison

- Add a single-rank research configuration alongside the four-rank release. Adapt `train.py`, `src/protocol.py`, `src/train_mixed.py`, `src/engine.py` and `evaluate.py`. The stock launcher requires four devices, and the evaluator can overwrite the device mask. Keep existing release configurations valid.
- Preserve the 224×224 ViT-tiny, 192-dimensional projected latent, three-frame predictor context, eight sampled frames and stride five. H1 means **one sampled interval**, or five primitive steps. Eight frames give seven pairs per window. A later horizon-eight comparison needs longer windows and a matched H1 rerun.
- Target 256 windows in one forward pass on GPU 1, with one population for normalization, SVReg and PEIRA. If memory prevents this, test activation checkpointing, then use the largest feasible common batch among 128 and 64 and freeze the revised budget before the study. Accumulating gradients alone changes the moment estimates.
- Use action-conditioned next-latent MSE plus SVReg in A. Add α times the existing H1 auxiliary loss in B and C. Apply both regularizers to the projected latent used for prediction. Both temporal views receive gradients. Disable SIGReg, SADL supply regularization and actor losses in all arms. Use 64 matched random unit directions, SVReg weight and floor 1, ridge 0.1, first-batch initialization and cosine EMA rate 0.5 to 0.05 over active PEIRA updates. Keep actions in the predictor only.
- Start with AdamW at 5e-4, weight decay 1e-3, 1% warmup, cosine decay and clipping at 1. Use BF16 for the model, FP32 for moments and the existing FP64 solve. Log stabilization and reject nonfinite updates.

## 4. Test and calibrate before spending the full budget

Use a separate development seed 9001. Verify split integrity, gradient routing, zero contribution from disabled losses, one EMA update per optimizer step, frozen evaluation buffers, exact restart state and exported-versus-training latent agreement. Compare A with B at α = 0 on the same inputs. Test a real CEM rollout and confirm the requested episode count, model cost calls and matched goals.

The PEIRA trace sums over dimensions while MSE averages. Transferring α = 0.1 unchanged from k = 4 to 192 could overwhelm the predictor. On 32 fixed training batches from a short SVReg development run, measure the separate gradient norms with respect to the projected latent before clipping. Pick α from {0.001, 0.003, 0.01, 0.03, 0.1} giving the median weighted PEIRA-to-base gradient ratio nearest 0.2 on a log scale, breaking ties toward the smaller weight. Require finite ratios and a median in [0.05, 0.5]. Otherwise stop for review. This is a scale check, not a performance search.

Run a 100-update paired stability check. Record gradient ratios, clipping frequency, conditioning, jitter, actual throughput, peak memory and estimated wall time including CEM. Freeze the same α for B and C. Stop on failed checks, severe instability or an infeasible compute estimate. Keep development data out of the reported seed comparisons.

## 5. Separate loss, recovery and retention

At initialization and every 5% of the update budget, freeze the model in evaluation mode. Fit fresh ridge probes on the same training frames and score fixed validation frames. Standardize features on train only, use ridge 0.001 with the existing probe convention, and report per-coordinate R². Primary readout is mean block x/y R² on the planner latent. Report pusher x/y separately and block orientation via sine/cosine. Repeat on encoder features before projection to locate where content changed.

| Validation history in the control parent | Interpretation |
|---|---|
| Block R² ≥ 0.70 on two consecutive logs before 45%, then below 0.70 at both 45% and 50%, with pusher R² ≥ 0.70 at both late logs | Eligible selective loss |
| Block never satisfies the acquisition rule | Failure to acquire |
| Block and pusher both become unreadable | Broad failure |
| Block stays readable | Retention or ceiling |

Flag ambiguous histories separately. Treat 0.70 as a provisional bridge to the synthetic study. Report continuous curves and peak-to-switch drops so a threshold crossing alone cannot carry the conclusion. Confirm recovery at the second of two consecutive post-switch logs with both readouts ≥ 0.70. Record elapsed updates, censor at the final update, and report final readability separately. Score each frozen parent on test only in the final analysis. Never use that score to redefine eligibility.

For the paper's mechanism, check whether block information remains after accounting for pusher position. Compare a train-fitted pusher-only predictor of block position with a pusher-plus-latent predictor on held-out episodes. Also inspect matched pusher positions with different block poses and stratify by block motion using a train-defined displacement cutoff. Motion is a proxy, not ground-truth contact. These checks reduce the risk of crediting a pusher shortcut.

## 6. Determine whether the recovered content helps control

1. **Primary comparison** is final held-out block R² for B minus A across all three seeds. Report the eligible subset separately for rescue. C minus A addresses early exposure. Keep all individual seed differences and failure cases.
2. **Geometry** includes effective rank, distances against block and pusher state separately, and jaggedness on identical smooth scripted routes moving the pusher or block independently. Check valid poses and nonzero path length. Report raw distances alongside normalized scores. If route rendering is infeasible, mark this endpoint unavailable and label rollout geometry separately.
3. **Planning** uses the same cross-entropy method (CEM) for all nine final models. Use 50 distinct held-out episodes, one fixed start and goal per episode, planner seed 42, goal offset 25, budget 50 actions, horizon 5, replanning every 5 actions, 300 candidates, 30 iterations, top 30, solver batch 1 and no actor warm start. Verify there are 50 valid episodes before training. If fewer, return a revised budget for review. Record paired wins, losses, ties, success rates and final block pose errors. This is a 450-rollout pilot, not a reproduction of the full published evaluation.
4. **Diagnostics** include the direct H1 energy recomputed on the same fixed validation sample for every method, spectrum, alignment, prediction error, gradient balance, step time and memory. Training EMA energy alone is unsuitable for cross-method scoring. Keep energy exploratory and never select checkpoints with it. A separate quality-indicator study would need independent runs.

Report per-seed differences and episode-paired uncertainty conditional on the trained models. Resample entire episode IDs jointly across methods and seeds, never individual frames. Show variation across the three training seeds separately. Avoid treating 450 rollouts as 450 independent training experiments.

## 7. Decide what the evidence warrants

Proposed screening thresholds are practical review criteria, not significance tests or guarantees of non-inferiority.

| Observation | Next decision |
|---|---|
| B–A mean block R² ≥ +0.05, positive in at least two seeds, mean pusher change ≥ −0.02, mean CEM change ≥ −5 percentage points and no >10% rise in mean scripted-route jaggedness on either route | Consider a frozen Cube replication after review. Require the incremental block probe to support the same direction. |
| At least two eligible parents recover under B and remain unreadable under A at the end | Report preliminary paired rescue examples, verify corresponding test transitions, then design a larger fixed donor study. |
| No eligible parents or a ceiling in A | Rescue remains untested. Report acquisition and retention. Consider a separately labeled capacity stress test only after review. |
| Improved probes but worse planning, degraded geometry or missing route evidence | Hold expansion. Inspect rollout errors, goal-distance sensitivity and the relative scale of arm and object features. |
| No reproducible object gain | Stop this configuration. Keep the negative result and avoid tuning on the held-out tasks. |

An unchanged CEM score can justify investigating transfer if the other screens pass. Claim improved control only with positive replicated planning evidence. A simple visual probe benefit cannot establish incumbent causation. That would require a matched manipulation of early pusher dominance. The strict-saddle argument still needs full stationarity and exact joint curvature under stated assumptions.

## 8. Return for review

Provide the frozen manifest, changes and test logs, training and evaluation GPU receipts, parent hashes, per-seed curves, paired CEM records, scripted routes, uncertainty and compute accounting. Separate gains in learning, retention, recovery and planning in the report. Include one failure case whenever available.

If supported, the next paper experiments are a frozen Cube replication, H1 without SVReg to isolate the floor, a future-view shuffle that preserves feature marginals to test temporal pairing, and Slow SVReg as a competing solution. Restore SG, LeWM with SIGReg, and the full task matrix for the larger benchmark. Revisit MH only with a predeclared reason to expect a lag-specific advantage, equal windows and compute accounting. No visual training or later stage is authorized by this document.

## Execution addendum for the approved PushT pilot

This file preserves the original proposal above. Gate 2A was approved in the project chat. The code freeze covers only PushT. The following operational choices were made before the main runs.

- Training uses all stride-one starts with 40 primitive rows wholly inside one training episode. Consume every fifth image and group five actions per sampled interval. Only the first seven action groups feed the predictor. Keep the partial tail batch. Seed-indexed permutations are identical across paths, with the SVReg stream keyed by training seed and absolute step. No random image augmentation. No previous-action actor. Use ordinary BatchNorm over the one-rank batch.
- Use the training episodes to fit primitive action statistics with one degree of freedom. Use the same transform for planning. Keep the 224 by 224 images and ImageNet preprocessing. Cache only training pixels in a sparse memory-mapped array. The source HDF5 contains 2,336,736 images and cannot be expanded into physical RAM all at once.
- Development uses seed 9001 and 64 SVReg warm-up updates, then 32 monitored SVReg updates with a shadow PEIRA calculation. Start both 100-update checks from update 96, with empty PEIRA moments in the active treatment. Require exact equality of the next update when restoring the H1 check. Use deterministic training with CUBLAS_WORKSPACE_CONFIG=:4096:8. An earlier GPU test exposed a small numerical drift after a zero-weight update. Keep the explicit zero-weight bypass.
- Fit fixed-feature probes to 1,024 training episodes. Score 512 validation episodes or 512 sealed test episodes, using the center eight-frame clip in each episode. The ordered episode samples use generator seed 901 within each split. Read out x and y separately then average their R². Read out sine and cosine of orientation. Conditional gain is the additional mean block R² from adding the latent to the pusher coordinates. The motion threshold is the training 75th percentile of sampled displacement. Matched pairs come from different episodes with pusher separation at most 5 and block separation above 50 in simulator units.
- The two smooth routes each have 101 evenly spaced poses. Translate only the pusher or only the block vertically from 150 to 362. Keep angle zero and initial scene seed 901. Report projected path length, endpoint separation, and the nine-point moving-average jaggedness ratio. Route geometry and rank are descriptive.
- Precompute 50 CEM tasks without using target states to filter. Report how many initially meet the simulator's goal test after unsealing. Retain them in the primary comparison. The synthetic threshold of 0.70 is a classification convention. Only validation history defines eligibility. The primary difference is B minus A, and C minus A is secondary. Use 10,000 joint episode bootstrap draws with seed 24680 for the primary block and planning intervals. The intervals condition on these three trained seeds.
- Parent hashes are sealed before continuations. Final hashes are sealed before held-out probes or CEM. All nine endpoints use the same held-out tasks. Keep intermediate checkpoints only for development and restart. Retain all logs, parent and final weights, moment state, and the export used for each evaluation.

### Reproduction in a clean checkout of the frozen source

The isolated server environment is Python 3.10. The working directory is the SADL research checkout inside the agent2 workspace. Use only GPU 1, including in tmux. The exact data file must have SHA-256 `b6ebd9ac94bbe9e383f6e7a9cd92d74e9aa665ea57b758ed3717b0ee7df8d4fb`. Acquire under the shared cache lock. If using a mirror, verify the same digest before publishing the dataset to the cache.

```bash
export CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
source /root/envs/mh_peira_svreg/bin/activate
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled
nvidia-smi --id=1
mkdir -p /root/shared_wm_data/hf
( flock -x 200
  hf download DavidSunok/SADL datasets/pusht_expert_train.h5 --local-dir /root/shared_wm_data/hf
) 200>/root/shared_wm_data/.download.lock
python -m experiments.pusht.data
python -m pytest -q
python train.py --pusht-pilot develop
# Inspect stability, ratio, cost and the training-only CEM smoke result before continuing.
python train.py --pusht-pilot study
python train.py --pusht-pilot report
```

Runs are stored under `runs/gate2a`. Re-executing the study stage resumes from the last completed snapshot at the same code revision. Never copy a partially completed directory into a new configuration.
