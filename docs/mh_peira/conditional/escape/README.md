# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

## PushT development decision

**Keep the released controller. Stop this CPA update before confirmation or transfer.** The strongest evidence comes from adding the protected update to the very same frozen reader and keeping the available actions fixed. With learned actors, the update changed 693 decisions. It rescued seven failures and spoiled 14 successes. The remaining 672 switches changed which plan was executed without changing success. The transform alternative rescued eight and lost five in 47 switches. Neither result supports a reliable incremental downstream gain.

[Eight-page visual review](review.pdf) · [Proofs and assumptions](THEORY.md) · [Prospective protocol](PROTOCOL.md) · [Design and literature](../return/NEXT_PLAN.md) · [Implementation](../../../../experiments/cpa_escape/) · [Reproduction](REPRODUCE.md)

## 1. What was tested

We froze the released 3072 controller and compared two sets of eight choices per observation. Each included the original action sequence and either seven geometric variations or seven sequences from existing trained actors. Each sequence ran for 25 primitives, followed by 25 under the released controller. This estimates the effect of one intervention with a fixed continuation. It uses simulator success feedback and additional search. An actor ensemble costs extra inference.

Both GPUs ran concurrent jobs for 3,072 native episodes and 2,304 paired scene roots, each with two poses. The crossover executed 184,320 branches covering 9,216,000 primitive steps. Only the observation's own candidates were available at deployment. The opposite pose's plans were used for diagnostics. Native episode IDs exclude the previous adaptation and development lists. Exposure during upstream pretraining remains possible.

We fit 54 readers across nine objectives, two menus and three initializations. The baseline reader learned on half the training roots. We froze it and used the remaining half to fit a common direction through the five-step predictor. Full-data alternatives received the same update count. The 64 extra features are principal components of a small image thumbnail. The writable space comprises 32 latent directions orthogonal to six fitted position and orientation readouts. Privileged state trained these protections. Deployment sees images, goal and candidate plans. The backbone stayed frozen.

Pooled validation success across domains selected step 0.25 for transforms and 3 for actors. The matched comparison selected a set loss for transforms and ordinal ranking for actors. The primary result uses the nonlinear predictor and greedy choice. [Selection](selection.json) · [All per-fit outputs](test_scores.csv) · [Means](test_means.csv)

## 2. End-to-end success

Percentages average the three reader fits on common starts. The native test has 1,024 episodes. The shifted test has 512 paired roots with two poses each and changes translation and rotation together. Oracle is the best observed choice per start with hindsight.

| Domain and menu | Release | Uniform | Same reader before update | CPA | Selected control | Oracle |
|---|---:|---:|---:|---:|---:|---:|
| Native transforms | 88.18 | 65.71 | 80.53 | 80.63 | 83.89 | 94.63 |
| Native actors | 88.18 | 86.46 | 89.36 | 89.13 | 88.44 | 91.80 |
| Shifted transforms | 22.85 | 19.58 | 29.00 | 28.94 | 30.21 | 40.23 |
| Shifted actors | 22.85 | 24.44 | 28.45 | 28.19 | 28.91 | 35.64 |

| CPA difference in percentage points | Versus release | Versus selected control | Versus unchanged reader |
|---|---:|---:|---:|
| Native transforms | −7.55 [−9.93, −5.37] | −3.26 [−5.34, −1.24] | +0.10 [−0.29, +0.49] |
| Native actors | +0.94 [−0.03, +1.95] | +0.68 [−0.03, +1.43] | −0.23 [−0.81, +0.29] |
| Shifted transforms | +6.09 [+3.91, +8.30] | −1.27 [−2.64, +0.13] | −0.07 [−0.23, 0.00] |
| Shifted actors | +5.34 [+3.52, +7.23] | −0.72 [−2.05, +0.59] | −0.26 [−0.88, +0.39] |

These are descriptive 95% intervals from 10,000 paired resamples of scene roots and reader fits. There is only one upstream teacher and three fits. The 3,072 native fit-start slots share episodes. The [interval table](intervals.csv) also supplies a one-sided multiplicity adjustment. This development study cannot establish equivalence or a population ranking.

**The comparison changes the interpretation.** Against release the actor system rescued 60 and lost 31 across those slots. The unchanged reader rescued 64 and lost 28. The resulting totals are 2,738 and 2,745 respectively. Transform CPA rescued 103 and lost 335 against release. The score-only update achieved 89.06% with actors and 81.28% with transforms on native starts. A latent intervention has no clear advantage here.

![Matched success differences](contrasts.png)

## 3. Why selection is difficult

Changing the menu from transforms to actors raised uniform native success by 20.75 points. The CPA advantage over uniform fell from 14.92 to 2.67 points. Their sum explains the roughly 8.50-point difference between the two systems, up to rounding. Which actions are offered matters. There are 725 mixed-success transform menus and only 136 mixed actor menus. On this sample even perfect actor selection could add only 2.44 points over the original reader. The gap above the validation-selected rank control was 3.35 points. The original +3-point criterion still uses that selected control. [Support](support.csv)

Among the top fifth by score advantage over release, native transform CPA lost 11.60 points against release while actor CPA gained 4.74. A large margin alone is unreliable across menus. These are descriptive bins with ties. No threshold or recalibration was fit on test data. [Margin bins](calibration.csv)

![Outcomes for the earliest gain and loss in each candidate family](switches.png)

For each menu and sign the figure takes the first case in fit then test-row order. On episode 14064 at step 54, actor 3 failed and 2 succeeded. On episode 3231 at step 6 the same switch removed the only winning action. These examples illustrate state dependence. They cannot identify the causal feature behind a switch. [Decision arrays](decisions.npz) · [Episode index](native_index.csv)

## 4. Where the guarantee ends

For normalized action sensitivities and visual features, let Mⱼ denote each empirical matrix gradient of randomized expected return. The three objectives measure native return, paired return and half the difference between correct and swapped visual correspondence. The optimal common slope over a unit nuclear-norm ball equals the smallest spectral norm of a convex mixture of those gradients. Projecting writes into the kernel of the protected readouts preserves their outputs. If the **population** common slope c is positive, a step η in the frozen linear scoring rule improves each soft objective by at least ηc − η²/2. The proof includes the zero-factor stationary point, the limitations of greedy execution and the nonlinear approximation penalty. [Full derivation](THEORY.md)

All six training solutions had rank one or two and dual gaps below 5.2×10⁻¹¹. Maximum measured readout drift over the tested steps was at most 4.03×10⁻⁷. Both GPUs passed 48 total float64 examples with finite-difference error below 8×10⁻¹². Solving the training problem accurately left three obstacles.

1. **Size.** The empirical slopes ranged from 0.000336 to 0.000726. Substituting these into the training bound at η = c gives only about 0.000006 to 0.000026 percentage points of guaranteed improvement in the corresponding soft objectives.
2. **Generalization.** On 768 independent native starts and 512 paired roots every simultaneous Hoeffding lower bound was negative. All three actor fits had a negative estimated paired derivative. The intervals lack precision for tiny gains. [Certification](cert_derivatives.csv)
3. **Deployment.** The validation steps were much larger than those in the bound. The worst held-out scaled logit discrepancy reached 2.96 for the step of 3. A small positive soft slope need never switch a greedy choice. Fixed linear readouts also cannot protect future decision success. [Step measurements](test_steps.csv) · [Directions](directions.csv)

**Does the extra information guide decisions?** On shifted actor menus, CPA changed 17.58% of choices relative to the original reader. Swapping the added visual input between poses changed 14.36% relative to CPA, yet achieved 28.22% versus 28.19% with correct input and 27.90% under the lighting intervention. In crossed physical-plan comparisons with strict preference reversals, actor assignment accuracy fell from 74.06% to 70.13% on just 18 eligible roots. Transforms stayed at 76.89% on 42. An input can affect decisions without improving action assignment. [Intervention tests](probes.csv)

## 5. Representation and generality checks

A separate adaptive rank-two linear predictor first acquired object information with held-out R² of 0.99953. Under changing arm, object and nuisance variances it fell to −0.00049. A single CPA update recovered 0.2099 versus 0.2184 for ordinary policy gradient. Ordinary training after pressure removal reached 0.99944 by step 160. The arm readout remained near 0.9997. This demonstrates reversible loss in a controlled capacity bottleneck. Several variances changed together, and spontaneous loss in a visual model remains unproven. [Trajectory](trajectory.csv)

Across 800 synthetic configurations and seven methods, the multiple-winner case went from 0.347 to 0.454 paired return under CPA and 0.457 under ordinary gradient. With hidden signal the value stayed at 0.356. Shared winners declined from 0.936 to 0.905. Contact cases improved from 0.393 to 0.454 versus 0.451 for ordinary gradient. The 5,600 evaluations vary the generator, action count, capacity and seed. They do not establish a universal advantage. [Synthetic results](synthetic.csv)

On three earlier checkpoint pairs using the actor bank and a unit update, H1 PEIRA + SVReg moved from 86.88% to 86.85% native and 26.17% to 25.59% shifted. SVReg went from 86.33% to 86.30% native and stayed at 24.71% shifted. These use each predictor's latent goal distance with common actions and continuation. There is no consistent benefit across backbones. The Fork-style and ordinal controls share branches here. Full independent retraining of published systems and a compute-matched comparison to search-free controllers remain outside this evidence. [Backbone measurements](backbones.csv)

## 6. Verification and decision

We recomputed 12,288 native decisions starting from raw inputs across menus, fits and primary versus selected control. Identical choices within a start shared a simulation. There were zero discrepancies in action selection, matched outcomes or release results. The original reference achieved 903/1,024. The three actor CPA fits scored 912, 913 and 913. Transform CPA scored 813, 833 and 831. [Live replay](live.csv)

The supplementary official evaluator repeated 100 archived seed-0 starts across 12 settings. Release scored 82%. Transform CPA scored 85% versus 82% for its control. Actor CPA and its control both scored 83.67%. The transform result reverses on the larger fresh panel. These 1,200 trials reuse 100 starts and the evaluation wrapper performs eight-choice search. [Archived evaluation](official.csv)

Neither menu reached the agreed +3 percentage points above its selected control with positive simultaneous lower bounds. On 434 easy native starts the adjusted lower bound against release was −8.45 points for transforms and −0.84 for actors, with a −2-point limit. Only 10 transform and six actor roots required distinct successful indices across poses. Their descriptive matched differences were −8.33 and +8.33 points with negative adjusted lower bounds. These outcome-defined subsets cannot replace independent screening.

**Recommendation.** Retain the analytic result with its assumptions and report the failed transfer from local randomized objectives to actual action selection. The release remains the default. Stop this direction under the agreed rule. No extra test-based tuning, independently screened confirmation, eight-seed expansion, Cube or non-contact visual training was undertaken. Any successor would first have to show measurable action-relevant information beyond the frozen reader on fresh development data with adequate opportunity. The present results do not support a claim of superior CPA control or general visual recovery.
