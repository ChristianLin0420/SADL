# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

**Recommendation — retain the released decision system.** The verified training corrections could rescue most recoverable failures with hindsight. The student learned too little of their direction to improve on ordinary prediction. An implementation correction removed most of a large apparent regression. The corrected result still misses the agreed improvement and preservation criteria.

[Nine analytical figures](review.pdf) · [Mathematics and limits](THEORY.md) · [Protocol and corrections](PROTOCOL.md) · [Reproduction](REPRODUCE.md) · [Source](../../../../experiments/cpa_repair/) · [Approved plan](../continuation/NEXT_PLAN.md)

![Matched success differences](overview.png)

## Decision evidence

The ordinary reader combines the probability of an early hit with the probability of a later hit conditional on missing early. Evaluation reuses 256 native starts and 256 matched roots with two poses each. Each branch executes 25 actions followed by a fixed release continuation for 25 more. All alternatives choose among the same eight accessible first plans. This is a finite-menu PushT development comparison with three fits on shared data and one frozen upstream checkpoint. Success percentages pool the three fits. The release starts with command zero. The teacher sees measured successors and success labels, so it is excluded from policy comparisons.

| Method | Native % | Matched poses % |
|---|---:|---:|
| Released choice | 87.11 | 31.84 |
| Frozen predictor distance | 87.11 | 36.13 |
| Reduced mean weight and goal distance | 88.02 | 38.15 |
| Ordinary MSE and early/late reader | 86.46 | 39.06 |
| Contrast-only substitution | 86.85 | 39.65 |
| Ordinary residual | 85.55 | 38.93 |
| Mean-preserving residual MSE | 86.98 | 40.17 |
| Direct set ranking | 85.94 | 38.87 |
| Score only | 82.68 | 37.96 |
| Nearest-success imitation | 85.94 | 38.48 |
| Teacher distillation | 86.33 | 39.13 |
| Unpaired with extra commands | 86.20 | 39.13 |
| **Paired CPA, corrected** | **86.33** | **38.74** |
| Shuffled teacher commands | 86.33 | 39.52 |
| Opposite teacher direction | 86.46 | 39.00 |
| Paired with capped gradient, exploratory | 86.07 | 40.30 |
| Paired without hinge, exploratory | 85.94 | 40.30 |
| Hindsight teacher, diagnostic only | 94.79 | 48.96 |

**The causal comparison of interest is the extra benefit of pairing.** Against equal-command unpaired supervision, paired CPA changes success by +0.13 points on native starts and −0.39 on matched poses. Against centered MSE those differences are −0.65 [−2.34, +0.78] and −1.43 [−3.12, +0.33]. Against release the differences are −0.78 [−4.04, +2.47] and +6.90 [+3.97, +9.70]. The ordinary reader already gains 7.23 points over release on matched poses. The more favorable comparison therefore cannot be credited to CPA. The easy native subset, defined by the lower quartile of training initial-to-goal feature distance, loses 2.47 points versus release [−9.26, +3.70]. The +3 point native goal and −2 point preservation tolerance both fail.

Intervals are descriptive 95% percentiles from 5,000 paired resamples of fit indices and shared roots, averaging poses inside a root. The archived validation panel has been used for previous decisions. These are pointwise summaries with only three fits, without multiplicity correction or independent replication. No comparisons across published benchmark protocols are implied. [Per-fit outcomes](fits.csv) · [Paired differences](paired_deltas.csv)

## 1. Replication and component substitutions

Reconstructed 72 transition/reader pairs across two samplers, three seeds, six splits and two mean weights. All original-sampler scores matched their archive exactly, including the held-out training folds. With original sampling, reducing the mean weight from 1 to 0.1 raises native common MSE from 0.05169 to 0.05951 while reducing contrast MSE from 0.04412 to 0.04299. On native data, the four-component order-averaged contributions in points are −0.792 mean, +0.011 contrast, +0.098 early head and −0.098 continuation head. On matched poses they are −0.038, +0.700, −0.071 and −0.656. Balancing training rows across domains changes matched ordinary versus reduced-weight success from 38.22% to 39.45% and native from 86.46% to 85.29%. The sampler affects conclusions on the paired panel. The native common-error penalty persists. These substitutions involve hybrid predictions and describe the measured models only.

[All 8 and 16 substitutions](swaps.csv) · [Order-averaged contributions](attribution.csv) · [Error decomposition](errors.csv)

## 2. Feasibility and margin

The training-only pilot found 33 native rescues with zero harms across 384 fit-by-start slots. In the full out-of-fold training data, 267 native and 605 paired failures had at least one winning alternative. The scalar mean-preserving path could recover 151 and 270 with hindsight. Projected search recovered **264 and 597**, with zero losses versus the ordinary reader. Protecting the release endpoint as well reduced these to 252 and 577. Without the fidelity constraint, search reached 267 and 605 but could increase measured error. The search checks the exact nonlinear reader at the returned point, keeps a successful baseline when needed and treats failed search as unresolved. It searches a finite subset of feasible updates. The target score gap is 0.01. Larger observed gaps cover fewer failures. [Teacher cases](teacher.csv) · [Coverage at larger margins](margins.csv)

## 3. Controlled dynamics and limits

The 20 paired seeds use two, five and eleven actions, 256 fitting pairs and 128 evaluation pairs per seed and size. The measured score is an arm offset plus 0.8 times the object sign times action. The incumbent predicts the arm offset plus 0.15 times action. A ridge readout predicts projected residuals from action and its interaction with the observed sign. The controlled first-hit case is one transition with a threshold. Dense reward is a normalized linear function with acceptable regret 0.06. The common-winner control fixes the sign. With five or more plans there are multiple acceptable actions.

Under mean preservation, the first-hit study achieves 100% with the sign available, falls to 50% after forced removal, remains at 50% when hidden and returns to 100% with history revealing the sign. Reversing a spurious cue reduces success to 15–16%. Dense mean regret changes from zero to 0.5 and back to zero. All tested certificate implications passed. Maximum absolute distance-identity residual was 7.11 × 10⁻¹⁵. Strict anchoring eliminates all correction capacity at two plans. The loss of information is imposed and the history restores it explicitly. This sanity check neither demonstrates spontaneous visual lock-in nor proves that added history solves PushT. [All 1,800 conditions and seeds](synthetic.csv)

## 4. Why the correction failed

**Implementation audit.** I used a finite placeholder for an empty winner set. That accidentally trained the ranking loss on menus where every command failed. Six instrumented replays reproduced the original paired and unpaired scores exactly. After fixing the mask, I repeated all 33 affected fits including the capped variants. The 31.84% historical paired result and its 152 harms are superseded. Corrected paired endpoint MSE falls from 0.3738 to 0.1050 and matched success reaches 38.74%. All tables use the fix unless labeled legacy. [Gradient replay](replay.csv) · [Historical output-gradient diagnostics](gradient.csv)

**Generalization.** The corrected paired student raises fitting-row success from 53.17% to 57.40% on the combined 1:2 native-to-pose panel. Those rows are out of fold for the incoming predictor but in sample for the student. The student fails to improve either development domain. Refitting the incoming predictor also changes its own training predictions by 0.0288 MSE on average. That distribution change is a plausible contributor. The comparison does not identify it as the cause. [Refit differences](refit.csv)

**Direction and scale.** On matched poses the corrected predicted residual has about 16% of the teacher norm and mean cosine 0.0225. The resulting error relative to predicting zero is 1.018. Even selecting a separate optimal nonnegative scalar with hindsight per fit removes only 0.055% of target squared error on average, versus 4.74% without the hinge. Endpoint fidelity holds on 25.85% of paired rows and 20.05% of native rows. The actual alignment and the sham controls give little evidence that this student has learned the target-specific direction. The bound applies to global scaling, leaving room for a different learned function. [Alignment audit](alignment.csv)

**Post hoc checks.** The capped and no-hinge paired variants both achieve 40.30% matched success, only +0.13 points over centered MSE. For the capped version the interval is [−1.04, +1.30]. Distillation without pairing or hinge reaches 40.56%. These changes improve one panel while leaving native performance below the matched requirement. The corrected paired hinge has about 11.37 times the mean pre-clipping parameter gradient norm of the other losses at sampled updates. Their inner product is negative on 63 of 96 sampled updates. This describes the optimization trajectory. It does not uniquely explain generalization.

## 5. From conditional prediction to decisions

Of 768 native evaluation slots, the corrected student changes 59 choices, rescues one and loses two. On 1,536 matched slots it changes 249 choices, rescues 14 and loses 19. Two rescues arrive early. All 19 losses remove continuation successes. The teacher rescues 64 and 152 with no harms. The sufficient score test certifies 147 native and 208 paired choices, with **zero certified rescues**. Its net lower bounds are −265 and −302 slots. These bounds give no assurance of improvement. Actual rescues outside the certificate demonstrate its conservatism.

Only 27 validation roots contain strict reversals under the same physical commands. Root-averaged assignment is 86.5% for the reader, 86.1% for paired CPA and 85.4% for its equal-command control. Holding the own support fixed for a pose lets us compare crossed commands. Duplicating two competitors in the centering calculation changes four native and six paired decisions for the corrected student. It remains a menu-dependent decision system. [Reversal results](reversals.csv) · [Paired examples](examples.csv) · [Parallel timings](runtime.csv)

## 6. Portability and stop decision

No fresh confirmation, joint encoder training or Cube run was authorized by the development evidence. Test and certification episodes remain reserved. The independent conflict panel, eight-seed confirmation, Cube transfer, inertial transfer and camera, control-frequency and proposal changes remain untested. Only the controlled reward variants, action counts, distractors and menu changes have been checked. The GPU jobs were run in dependency groups with up to 12 concurrent workers on two L20Ys. [Worker receipts](workers.csv)

**Next research decision.** Before allocating more visual training, test whether the residual common to repeated goals at the same physical start and command is predictable from history. Separate the goal-independent measured transition from the goal-dependent teacher adjustment, using the same command support and held-out roots. Compare history against the current code with equal prediction capacity. Require a reduction in held-out residual error and improved continuation choices relative to the ordinary reader and centered MSE. A teacher that succeeds only with realized outcomes cannot establish representation recovery. Keep this recommendation separate from the completed study.
