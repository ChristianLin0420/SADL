# Cube study proposal · Can predictive alignment preserve or recover object information?

**For review · 16 December 2026 · Approved for execution in the subsequent request.** Base revision [666c18e](https://github.com/ChristianLin0420/SADL/commit/666c18e1ac94e163a590c03ca6f069e7dda999ad) on `codex/mh-peira-svreg`. All numbers below describing the proposed experiment are design choices. The data inventory and feasibility checks remain pending.

**Recommendation.** One independent, bounded Cube study of the object-information hypothesis. Keep the [PushT decision](gate2a4/RESULTS.md) closed. Early H1 missed the reliability criterion there. This study would train from scratch and transfer only the recipe. No checkpoint selection, new PushT runs, repeated seed expansion or leaderboard sweep.

## Why Cube can answer a different question

The original proposal predicts that an action-driven arm can dominate the representation while a persistent object is ignored. In the [synthetic study](final_gate_evidence/RESULTS.md), H1 and MH both improved object readout in the 68 validation-selected cases, with no meaningful incremental MH gain. In PushT the observed selective failures were in the pusher. We never observed selective block loss under the declared event rule.

Cube gives three observable situations. Before contact the gripper can move while a stationary cube still matters. During a grasp the arm may reveal cube position through correlation. After release the representation must retain the cube's new position as the arm moves away. The [content–geometry study, Figure 5 and Appendices C–D](https://arxiv.org/html/2611.35007v1) reports unreliable cube height and contact in some SVReg runs, with weak initial encoders sometimes failing to acquire height. Their settings differ from ours. A model that never learns height and one that learns then forgets require different explanations.

**Main question.** Does early H1 improve acquisition of object information independently of how well the arm is represented? **Stronger question.** If the baseline acquires and subsequently loses that information, does introducing H1 at a shared checkpoint restore it beyond ordinary continued training? A persistent deficit with good arm readout is consistent with competition. Establishing that the arm caused the deficit or that a strict saddle exists requires additional evidence beyond these visual tests.

## 1. Freeze data, simulator and measurement validity

- Start with the single-cube expert dataset named in [SADL's Cube config](../../src/model/config/eval/cube.yaml). Record data and source hashes, camera, action dimension, episode boundaries, action timing, qpos/qvel, cube position and orientation, gripper position and contact fields. Derive dimensions from the actual data. The PushT adapter assumes two action coordinates and a planar state.
- Split by whole episode once, seed 24834. Target 80% world-model training, 10% development, 10% untouched test. Split development equally into probe-fit and validation episodes. Reserve disjoint test episodes for readout and CEM. Fit action statistics only on training episodes. Avoid overlapping windows across splits. Check that repeats or duplicated trajectories cannot cross partitions. Keep the probe-fit set fixed across seeds and checkpoints. Use at most 64 evenly spaced frames per episode for probing and weight episodes equally.
- Validate contact labels against simulator finger–cube collisions. Table contact or gripper closure alone is insufficient. Reconstruct contact from logged states where necessary. Confirm lift height has useful variation, both contact classes are present and the test plan has enough independent episodes. Inspect occlusion and target-marker leakage. Verify action replay, pixel/state synchronization, goal rendering and the start + 25 target convention on development episodes. Keep privileged state outside the loss and planner cost.
- Use one excluded smoke seed 4299 for plumbing, numerical stability, matching initial outputs, resume and runtime. Validate that the probes can recover known coordinates on development controls and fail with episode-shuffled labels. Log the actual simulator error and label support. If height has negligible variation, labels cannot be validated or sample support is insufficient, report the limitation before training. Do not silently change the endpoint.
- Save the manifest, probe definitions, analysis code, data order, scene banks, trial IDs, physical GPU mapping and decision rules before production. A valid run never tunes on the final split.

## 2. Train paired models with one timing intervention

Use twelve fresh seeds 4300–4311. This is a finite pilot, not a powered guarantee. Keep the [PushT base loss](../../src/engine.py), images at 224 px, eight frames at stride five, three-frame context, 192 latent dimensions, batch 256, no stop-gradient, SVReg weight 1, 64 random directions, no SIGReg or SADL supply regularizer. Set peak learning rate .0005, cosine schedule, 1% warmup, weight decay .001 and clip norm 1. Use one shuffled pass over valid training windows. Let T be the largest even number of full batches in one pass and K = T/2. Record the dropped tail. Adjust neither budget nor weight after seeing outcomes.

| Arm | Updates 1 through K | Updates K+1 through T | Purpose |
|---|---|---|---|
| A | SVReg | Continue SVReg | Baseline and natural recovery |
| E | SVReg + H1 | SVReg | Acquisition and persistence |
| L | Reuse A at K | SVReg + H1 | Delayed acquisition or rescue |
| S | Slow SVReg | Slow SVReg | Published alternative adapted to this backbone |

E and L use the same H1 coefficient .003, ridge .1, seven adjacent pairs, and an identical K-update EMA schedule, fresh when H1 starts. L shares the exact A model, optimizer, schedule, batch order and random state up to K. Fork **every seed** regardless of validation performance. Compare L with A at identical remaining compute. Keep the global learning-rate schedule intact and report its integrated weight and measured auxiliary gradients. A later intervention occurs at lower learning rate, so E versus L alone cannot identify timing causally.

S uses the last 24 dimensions for the variance-normalized slowness penalty and a learned residual gate initialized at .1. Use the paper's equation with β = 1 at our fixed SVReg weight 1. Label S a matched-backbone adaptation. It changes the predictor as well as the objective. Verify it separately and keep its result contextual. Do not describe it as an exact reproduction of a tuned published score.

A and E share the entire initial model and optimizer. S shares compatible weights and starts from the same encoder. Freeze initial hashes, baseline losses and inputs. Use both GPUs, one device per seed family, two concurrent training jobs initially. Add disjoint work only when memory and measured throughput permit. The total is 36 full trainings plus 12 half runs, equivalent to 42 full runs and yielding 48 endpoints. Estimate time from Cube throughput, without assuming the PushT window count. One horizon is sufficient here. No MH claim follows from this design.

## 3. Measure acquisition and selective loss over time

Use the same frozen probes at initialization, at 1%, 2% and every 5% through 100%. Fit a fresh standardized linear ridge probe at each snapshot on the same probe-fit frames, penalty 1. Measure projected features first, then encoder CLS. Use 0.001 and 100 as sensitivity checks plus the fixed 512-anchor nonlinear probe. No best-penalty selection.

**Single primary endpoint.** Within each seed, take the time-weighted mean of projected cube-height R² from 0 to 50% using the trapezoidal rule, divided by the interval length. Compare E minus A on untouched test trajectories replayed only after training and the analysis freeze. Early integration detects delayed learning even if endpoints converge. Preserve negative R². Report initialization, midpoint and final values alongside the integral. Use the same held-out test frames for all checkpoints. Save or export the full encoder and projector states needed for replay.

**Validation classification only.** Track height and gripper XYZ readout. Gripper score is the mean of the coordinate R² values. A score ≥ .70 at two consecutive scheduled snapshots defines sustained readability. The cutoff is a proposed operational definition borrowed from the previous work, not a universal property of Cube. Report the continuous curves regardless of classification.

| Condition by K | Interpretation |
|---|---|
| Height never sustained, height below .70 at the last two snapshots and gripper readable at both | Selective non-acquisition by midpoint |
| Height sustained earlier, then height below .70 at the last two snapshots with gripper readable at both | Acquired then selectively lost |
| Height and gripper below .70 at both final midpoint snapshots | Broad failure |
| Both sustained at the last two midpoint snapshots | Retained |
| Other pattern | Indeterminate |

Separately count all loss events, including transient losses that resolved by midpoint. Flag models readable at initialization. Report the validation-defined cohorts before inspecting the test data. A seed that starts weak and later learns has acquired a feature. It has not recovered a lost one. If no seed exhibits acquired-then-lost height, visual rescue is untested. Do not manufacture more donors.

## 4. Test whether the code contains independent cube information

| Measurement | What it distinguishes |
|---|---|
| Free cube XY R², no finger contact and gripper ≥5 cm away | Object position independent of a grasp. Score X and Y separately. Tabletop height may have near-zero variance. |
| Cube height R² and error in cm across full trajectories, by lift and release phase | Vertical motion and accessibility. Use physical errors when within-phase variance is too small for R². |
| Contact ROC-AUC, precision–recall curve and gripper XYZ R² | Contact separation and preservation of arm information |
| Predict cube pose using gripper pose, aperture and recent actions alone, then add the latent | Incremental readout beyond arm correlations. Fit both models on the same probe-fit episodes. Never feed these labels into the JEPA. |
| Same gripper, different visible cube positions, then the reverse | Whether the representation responds to the object and preserves the arm |

Build 24 held-out, collision-free tabletop routes of 41 poses moving only the cube with fixed arm, lighting, camera and target. Use 24 reciprocal arm paths with fixed cube and valid kinematics. Reject occlusions, collisions, invisible movements and unchanged renders using scene-level rules before evaluating models. Score decoded relative displacement error, constant-route count and latent path smoothness. A value of 1 for relative error corresponds to predicting no motion. For height use genuine lift/release pairs matched for similar arm pose where support exists. Report coverage and residual imbalance. Do not treat a floating cube as a valid grasp or claim arm-independent height from an XY-only intervention.

**Recovery analysis.** Compare L against A within each validation-defined cohort. For previously lost height, require two consecutive readable snapshots after K with the gripper retained and both still readable at the end. Report natural recoveries, paired time to sustained recovery, unrecovered cases and test R² at the intervention and endpoint. Distinguish an actual test-confirmed deficit from a validation-only classification. For non-acquisition, describe the same outcome as delayed learning. If fewer than five genuine acquired-then-lost seeds qualify, show case histories only. A causal visual rescue claim needs convincing paired evidence beyond recovery under A.

## 5. Check geometry and downstream utility

- Track direct held-out H1 energy, effective rank, excitation, transmission and spectra, using the existing [PEIRA](https://arxiv.org/html/2605.17671v2) and [SADL](https://arxiv.org/html/2611.21596v1) diagnostics. Examine rank correlations within each training run and across paired endpoints separately. Include initialization strength and disclose ties. Energy is a diagnostic, never a checkpoint selector.
- Measure latent-distance Spearman ρ with gripper distance, cube distance and joint distance on 20,000 held-out cross-episode frame pairs. Show pre-contact path jaggedness, PCA colored by cube XY, height, contact and gripper motion. PCA is descriptive. Inspect failures at both CLS and projection with nonlinear readouts before inferring erased information.
- Use [SADL's Cube task](../../src/model/config/eval/cube.yaml) and the same 50 held-out starts and goals across all 48 endpoints, planner seed 42. Use pure CEM, 300 samples, 30 iterations, 30 elites, five action blocks of five primitives, goal offset 25 and budget 50. Replan every five primitive actions as in final PushT. This explicitly overrides the Cube YAML's five-block replanning setting. Label scores study-specific. No privileged state in the cost, actor warm starts or future action inputs.
- Score 2,400 trials. Audit actual environment calls, first-hit success within 4 cm in 3D, initial distances, final cube position error, vertical error and time to goal. Show all goals and those starting strictly farther than 4 cm separately, plus lift-required tasks identified before model scoring. A stationary object that already satisfies the tolerance cannot demonstrate object manipulation. Report task counts and paired seed, task and crossed intervals. Preserve raw solver traces and compare them with archived summaries.

## 6. Interpret once and close the study

Use 10,000 seed-paired bootstrap draws at seed 24681. Pair by training seed, not by frame. Use crossed seed and task resampling for planning. No pooling with PushT or previous seeds. Show individual effects, validation events, loss and recovery curves, alternative probes, endpoint and geometry tradeoffs, numerical failures and every recorded trial. Highlight the uncertainty of a small sample and exploratory subgroup comparisons.

**Proposed decision rules for review.** A meaningful acquisition advantage requires mean E−A early height R² ≥ .05, a paired 95% interval above zero and positive effects in at least 8 of 12 seeds. For a joint preservation claim also require final mean gripper and free-cube XY R² drops no larger than .05, no more than .05 worsening of controlled cube displacement error, and corroboration by positive incremental cube readout or improved contact discrimination. Report which factor improved. A height-only gain is insufficient to claim independent object retention. Flag any seed-level decrease over .10 at either site. Report planning decreases over five points or jaggedness increases over 10% as explicit tradeoffs. These are proposed practical margins, not statistical equivalence tests.

| Result | Permissible conclusion |
|---|---|
| SVReg never acquires height in some starts and E learns earlier | Improved acquisition under a fixed budget |
| SVReg acquires then loses height while retaining arm information, with fewer events in E | Evidence consistent with prevention |
| L restores a previously acquired, demonstrably lost factor beyond paired A, with arm retained | Evidence for post-loss recovery in those cases |
| Only linear probe or PCA changes, nonlinear and controlled tests are stable | Readout or geometry changed. Erasure remains unestablished. |
| Baseline retains object information or both methods fail | No demonstrated mitigation of the hypothesized failure in this setting |
| Only planning improves | Evidence of utility without identification of the content mechanism |

Return one report and stop. No fallback candidate, additional gate, widened seed bank, new horizon or automatic benchmark expansion. Even a positive result cannot by itself show a strict saddle, an MH advantage or universal superiority.
