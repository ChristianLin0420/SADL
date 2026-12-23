# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

**Decision — retain the released controller.** We found a substantial difference between planning with predicted and observed endpoints. We could repair some prediction error on paired scenes. We did not find a corresponding reliable benefit from extra visual access, a CPA-specific advantage over direct prediction, or evidence of prior loss and recovery in the visual encoder. The prospective development screen failed. We therefore kept the encoder frozen and stopped before joint visual training, independent confirmation and Cube.

[Nine-page review](review.pdf) · [Proofs and limits](THEORY.md) · [Protocol](PROTOCOL.md) · [Implementation](../../../../experiments/cpa_continue/) · [Reproduction](REPRODUCE.md) · [Original plan](../escape/NEXT_PLAN.md)

## 1. Where the decision failed

We evaluated the same eight accessible first plans under one fixed controller continuation. The test here is a development comparison on archived train and validation data. It uses the prior released teacher, three matched reader fits and five-fold cross-fitting by episode or paired scene. All three fits share the data. Results under changed poses below refer to single-change paired scenes. Prior two-change test results are not interchangeable with this panel.

| Validation access | Native success | Paired success | Interpretation |
|---|---:|---:|---|
| Release first plan | 87.11% | 31.84% | Fixed reference |
| Centered reader, predicted endpoint | 82.94% | 38.61% | Primary diagnostic baseline |
| Add current and goal thumbnails | 84.11% | 37.30% | Available online |
| Replace prediction with measured endpoint | 88.15% | 41.21% | Privileged |
| Reveal first hit with predicted endpoint | 87.63% | 39.19% | Privileged |
| Measured endpoint and first hit | 90.10% | 43.29% | Privileged |
| Best observed plan per start | 94.92% | 49.02% | Hindsight ceiling |

The validation estimate for error reduction from thumbnails was **−0.00114**, with one-sided 95% lower limit −0.00286. Native success improved 1.17 points, but paired success fell 1.30. The screen required a positive lower limit. Early tokens and lagged inputs gave reductions 0.00041 and 0.00043 with negative lower limits. These supplementary readers each use a matched wider input path. The evidence concerns the tested readers and features, and cannot prove that no useful visual signal exists.

Measured endpoints reduced centered error by 0.02807 with lower limit 0.02396. Success improved 5.21 native and 2.60 paired points. Even holding the reader fixed and replacing the predicted endpoint at inference gave +3.13 and +0.65. Retraining on actual endpoints and switching back to predictions lost 3.39 paired points relative to the original predicted reader. This pattern supports a rollout limitation. Future observations can also reveal unobserved physics. The gap cannot all be assigned to representation lock-in.

On the 41 mixed native validation menus where all eight plans failed to hit by step 25, the predicted reader achieved 60.98% and the observed-endpoint reader 69.92%. On the corresponding paired subset the rates were 71.61% and 78.28%. This isolates decisions that depend on later completion. The special subsets are outcome-defined and secondary.

[Per-fit screen](screen.csv) · [Paired estimates](effects.csv)

![Access substitutions](screen.png)

## 2. Can we recover the gap by learning a better transition?

The follow-up fits the latent residual from current code, action history, proposed prefix and original prediction. The encoder and continuation are fixed. The regression reader uses an ordinary final-return loss. The other scoring rules factor early and late probabilities or directly minimize latent goal distance. This is a different control family from the centered diagnostic above.

| Validation transition | Native endpoint MSE | Paired endpoint MSE | Native regression | Paired regression | Native distance | Paired distance |
|---|---:|---:|---:|---:|---:|---:|
| Original | .0962 | .1671 | 85.29% | 38.22% | 87.11% | 36.13% |
| Ordinary endpoint correction | .0958 | .1042 | 84.51% | 39.00% | 87.24% | 37.43% |
| Centered action effects | .1025 | .1080 | 85.81% | 39.19% | 88.02% | 38.15% |
| Shuffled assignment | .4891 | .3438 | 74.48% | 32.16% | 75.13% | 28.06% |

The primary lesson is domain dependence. Paired endpoint MSE fell about 38% with ordinary correction. Native endpoint MSE barely changed. With centered correction, paired action-effect error decreased from .0569 to .0434 and cosine agreement rose from .752 to .800. Native cosine fell from .825 to .823. Correspondence matters, as the shuffled control shows. That comparison alone does not establish a special advantage for conditioning.

For goal-distance control, the validation difference was +2.02 points on paired scenes [0.13, 4.04]. Five-fold cross-fitting gave −0.03 [−0.86, 0.81]. Native goal-distance control changed by +0.91 [−1.04, 2.93] on validation and −0.98 [−1.86, −0.13] across folds. This comparison was exploratory, with different training sizes, shared training roots and unadjusted 95% bootstrap intervals. We do not promote it. The ordinary regression control improved paired decisions by 0.78 points on validation and 1.01 across folds with ordinary correction. Native changes had opposite signs.

[All readers](transition.csv) · [Intervals](contrasts.csv) · [First rescue and loss per reader, seed 3072](switches.csv)

![Matched transition contrasts](contrasts.png)

**The repeatable signal was strongest with explicit early and late prediction.** Relative to its matching original model on paired scenes, ordinary transition MSE gained 2.21 points on validation and 1.07 across folds. Centering the effects gained 2.15 and 1.17. Native changes were −0.13 and −0.33 for ordinary correction, −0.91 and −1.14 for the centered variant. In the paired validation comparison the centered method rescued 62 failures and lost 29 wins across fits. On native starts it rescued 12 and lost 19. Ordinary correction produced 63/29 and 12/13. The value of the transition repair is shared. The incremental value of conditioning is unestablished.

![First successes and failures](decisions.png)

## 3. Do different controllers demand different first actions?

The pilot used 256 training episodes and 256 two-pose training roots. Both sides of each pair executed the same 16 physical plans. The deployable comparison uses each side's own eight. We changed the eventual controller first by changing actor weights, then by changing when the same actor receives feedback. Each library has five options. The second study is an exploratory check motivated by the small contrast in the first. It incurs extra inference. Ten measured branches per physical prefix total 102,400 simulator branches and 5,120,000 primitive steps including restoration and the repeated reference. The two libraries share the underlying scenes. All 10,240 reference prefix slots per library agreed on hit outcomes. Endpoints matched on deterministic replay.

The question is what perfect knowledge of the subsequent controller could add to the best common prefix on this table. We compute average controller-specific oracle success minus best controller-averaged common success. This comparison holds each start fixed.

| Library | Native oracle gain | Native rows with gain | Paired oracle gain | Paired rows with gain |
|---|---:|---:|---:|---:|
| Different actor weights | 0.078 pp | 1/256 | 0.156 pp | 4/512 |
| Different replan timing | 0 pp | 0/256 | 0.195 pp | 4/512 |

Actor changes altered at least one outcome on 36 native and 94 paired rows, yet almost always left a shared winner for the controllers that could succeed. The diagnostic questions the usefulness of learning to distinguish these controllers. It does not upper-bound learning benefits from additional training supervision. Object dependence is separate. Under release, 25/256 physical pairs had at least one strict reversal between competing commands and just 13/256 required distinct winning commands. An ordinal reversal can coexist with another shared winning command.

[Actor pilot](pilot.csv) · [Physical contrasts](physical.csv) · [Actor value by start](continuation_value.csv) · [Timing value by start](refresh_continuation_value.csv)

## 4. Transfer to the fifth controller

A frozen-code test fit direct and residual readers for every pair among four source controllers. The fifth was held out during reader training. Selection used estimated span error and coefficient amplification. We fit its coefficients on a separate calibration panel. The final panel has 64 native roots and 64 paired roots from earlier training data. Each model family has six reader fits. The tables below compare success under the held-out continuation, with release denoting its original first plan.

| Transfer test | Release | Selected direct | Selected conditional | Conditional random pair mean |
|---|---:|---:|---:|---:|
| Actor weights, native | 89.06% | 78.65% | 74.74% | 74.52% |
| Actor weights, paired | 25.78% | 30.34% | 29.56% | 29.82% |
| Feedback timing, native | 87.50% | 77.08% | 74.22% | 74.44% |
| Feedback timing, paired | 32.03% | 35.55% | 34.51% | 34.96% |

Direct prediction had better point estimates in all four rows. A conditional reader subtracts a coarse estimate during training, then adds it back. The extra estimate can carry error. We cannot uniquely attribute the gap to that component. The estimated span budgets are too loose to certify a gain. The panel is small and does not test a newly trained encoder.

[Actor selection](selection.csv) · [Actor transfer](transfer.csv) · [Actor comparisons](policy.csv) · [Timing selection](refresh_selection.csv) · [Timing transfer](refresh_transfer.csv) · [Timing comparisons](refresh_policy.csv)

## 5. Theory and controlled recovery

The finite-menu proof measures information by whether access changes the optimum. A greedy policy's regret is bounded by the error of predicting relative action values, including amplification in transferring between controllers. The [proof](THEORY.md) states the assumptions and impossibility example.

Across 10 cases, two menu sizes, two capacities, 20 seeds and three source libraries, all 2,400 numerical inequalities held. Only **62/2,400** oracle error budgets fell below the true value of extra information. The bound is mathematically valid and rarely decisive here. For width three the diverse two-source library averaged 0.8204, versus 0.7954 for a duplicated signal. At width one that ordering reversed slightly, 0.7954 versus 0.7970. Direct target feedback used a different budget. These are controlled comparisons with known population means.

In the separate 20-seed reduced-rank experiment, held-out object R² dropped from 0.9991 to −0.0021 under capacity pressure. Mean decision value fell from 0.9089 to 0.6329. With pressure maintained, conditional supervision restored R² to 0.9951 and value to 0.9075. Direct multi-response supervision achieved 0.9072 and a single repeated response achieved 0.9085. Shuffling gave 0.6330. The conditional arm readout remained at 0.9991. The intervention recovers lost predictive content in this controlled setting. Its specificity to CPA is unsupported.

[Synthetic tables](synth.csv) · [Trajectories](path.csv)

## 6. Decision and paper implications

Retain the original title and the hypothesis. The evidence supports a controlled recovery result and a diagnostic distinction between transition error, controller dependence and representation loss. It does not support a general visual recovery or performance claim. The strongest next comparator is the ordinary transition correction with a factorized early/late reader. This candidate still lacks a reliable native gain and falls short of the planned three-point matched improvement.

For a future decisive trial, prioritize collecting physical decisions with verified incompatible successful actions under object interventions and enough unfiltered native opportunity. Measure whether a current observation supports decision-relevant information beyond the strongest frozen reader before changing the encoder. Do not repeatedly tune a controller library on these validation roots.

We followed the stop rule. No joint visual encoder training, powered independent test, fresh online policy rollout, cross-environment transfer or Cube run was launched. The scorer comparisons use measured branches from one initial commitment followed by the specified continuation. Full published-system retraining, independent screening of a conflict panel, matched extra-root collection and unseen visual generalization remain open. The [design review](../escape/NEXT_PLAN.md) explains the connection to PEIRA, content versus geometry, Fork-JEPA, D-JEPA, INTACT and terminal-value planning. All tables here are our measurements.
