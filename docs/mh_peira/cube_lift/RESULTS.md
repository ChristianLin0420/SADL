# Cube lift proposal results

[Protocol](PROTOCOL.md) · [Reproduction](REPRODUCE.md) · [Prior planning theory](../action_ranking/THEORY.md)

We tested whether preserving useful grasp-and-lift proposals lets a frozen model exploit its learned representation. The controller kept the ordinary latent cost and the 160 by 8 CEM budget. Only routed goals received intact training snippets in the first four rounds. Task labels informed the fit-side visual estimator and training-only support library. The controller received start and goal images at inference. CUDA and EGL used physical GPU 0.

The frozen rule **advanced to the held-out comparison**.

## Development

| Encoder and proposal | Direction | Standard | Enhanced | Δ points [95% interval] |
|---|---|---:|---:|---:|
| Late H1 · Matched snippets | Lift | 46/576 (7.99%) | 232/576 (40.28%) | +32.29 [+21.18, +43.58] |
| Late H1 · Random snippets | Lift | 46/576 (7.99%) | 146/576 (25.35%) | +17.36 [+9.03, +26.91] |
| Late H1 · Matched snippets | Lower | 378/576 (65.62%) | 378/576 (65.62%) | +0.00 [+0.00, +0.00] |
| Late H1 · Random snippets | Lower | 378/576 (65.62%) | 378/576 (65.62%) | +0.00 [+0.00, +0.00] |

The router activated for 47/48 lifts and 0/48 lower goals. The one-sided exact 95% upper false-route limit was 6.05% over independently sampled goals.

First-solve terminal coverage across 576 late-H1 checkpoint–goal pairs increased from 42.36% to 97.40%. The paired change was +55.03 [+41.84, +67.88] percentage points.

The detailed first-solve replay table covers 10 common checkpoint–goal pairs.

| Proposal | Any-time coverage | Terminal coverage | Elite hit | Mean hit | Returned prefix error (cm) | Returned terminal error (cm) |
|---|---:|---:|---:|---:|---:|---:|
| Standard CEM | 5/10 | 5/10 | 4/10 | 1/10 | 18.68 | 17.72 |
| Matched snippets | 10/10 | 10/10 | 10/10 | 10/10 | 18.45 | 1.70 |
| Random snippets | 9/10 | 8/10 | 8/10 | 7/10 | 18.71 | 6.91 |

| Proposal | Best attainable squared error including mean (m²) | Returned-mean regret (m²) | Square-error sum (m²) | Bilateral contact (steps) |
|---|---:|---:|---:|---:|
| Standard CEM | 0.014359 | 0.024285 | 0.038644 | 6.60 |
| Matched snippets | 0.000015 | 0.000294 | 0.000309 | 20.10 |
| Random snippets | 0.000790 | 0.009410 | 0.010199 | 15.90 |

The table summarizes 3,456 policy-trial rows. The simulator independently executed 2,280 main-trial rows and reused 1,176 coupled fallbacks. The executed trials logged 23,848,960 live-task candidate scores. CUDA batches also included fixed padding. The main workers took a summed 27.0 minutes, with overlap between workers. The independent fallback audit is recorded separately.

| Matched minus random for late H1 | Δ [95% interval] |
|---|---:|
| Lift success (points) | +14.93 [+5.03, +25.17] |
| Lift stopping error (cm) | +0.22 [-1.60, +2.17] |
| Lift bilateral contact (steps) | +5.61 [+0.66, +10.71] |

![Downstream](figures/val_01_downstream.png)

![Candidate coverage](figures/val_02_candidate_coverage.png)

![Examples](figures/val_03_examples.png)


## Confirmation

| Encoder and proposal | Direction | Standard | Enhanced | Δ points [95% interval] |
|---|---|---:|---:|---:|
| SVReg · Matched snippets | Lift | 84/1920 (4.38%) | 563/1920 (29.32%) | +24.95 [+18.96, +31.30] |
| Late H1 · Matched snippets | Lift | 147/1920 (7.66%) | 544/1920 (28.33%) | +20.68 [+14.48, +26.98] |
| Shuffled H1 · Matched snippets | Lift | 129/1920 (6.72%) | 543/1920 (28.28%) | +21.56 [+15.31, +28.02] |
| SVReg · Matched snippets | Lower | 1036/1920 (53.96%) | 1036/1920 (53.96%) | +0.00 [+0.00, +0.00] |
| Late H1 · Matched snippets | Lower | 1159/1920 (60.36%) | 1159/1920 (60.36%) | +0.00 [+0.00, +0.00] |
| Shuffled H1 · Matched snippets | Lower | 1106/1920 (57.60%) | 1106/1920 (57.60%) | +0.00 [+0.00, +0.00] |

The router activated for 150/160 lifts and 0/160 lower goals. The one-sided exact 95% upper false-route limit was 1.85% over independently sampled goals.

First-solve terminal coverage across 480 late-H1 checkpoint–goal pairs increased from 33.54% to 97.92%. The paired change was +64.38 [+51.04, +76.67] percentage points.

The detailed first-solve replay table covers 24 common checkpoint–goal pairs.

| Proposal | Any-time coverage | Terminal coverage | Elite hit | Mean hit | Returned prefix error (cm) | Returned terminal error (cm) |
|---|---:|---:|---:|---:|---:|---:|
| Standard CEM | 6/24 | 2/24 | 0/24 | 0/24 | 16.96 | 14.73 |
| Matched snippets | 24/24 | 21/24 | 21/24 | 20/24 | 17.42 | 2.32 |

| Proposal | Best attainable squared error including mean (m²) | Returned-mean regret (m²) | Square-error sum (m²) | Bilateral contact (steps) |
|---|---:|---:|---:|---:|
| Standard CEM | 0.015299 | 0.013123 | 0.028422 | 2.04 |
| Matched snippets | 0.000281 | 0.000489 | 0.000769 | 12.58 |

The table summarizes 23,040 policy-trial rows. The simulator independently executed 16,920 main-trial rows and reused 6,120 coupled fallbacks. The executed trials logged 183,297,280 live-task candidate scores. CUDA batches also included fixed padding. The main workers took a summed 147.4 minutes, with overlap between workers. The independent fallback audit is recorded separately.

Among routed late-H1 lifts, the descriptive success counts were 132/1800 for standard CEM and 529/1800 for matched snippets. The primary estimate above includes every lift goal.

| Encoder | Standard success (%) | Matched success (%) | Δ points [95% interval] |
|---|---:|---:|---:|
| SVReg | 29.17 | 41.64 | +12.47 [+9.48, +15.65] |
| Late H1 | 34.01 | 44.35 | +10.34 [+7.24, +13.49] |
| Shuffled H1 | 32.16 | 42.94 | +10.78 [+7.66, +14.01] |

Balanced rates weight lifts and lower goals equally. The crossed resample shares seed weights across direction strata and draws independent goal weights within each stratum.

- Late H1 minus SVReg using matched proposals on the balanced tasks was +2.71 [-0.68, +6.20] points in an exploratory absolute comparison.
- Late H1 minus Shuffled H1 using matched proposals on the balanced tasks was +1.41 [-0.89, +3.70] points in an exploratory absolute comparison.

| Difference in lift gains | Δ points [95% interval] | Adjusted lower endpoint |
|---|---:|---:|
| Late H1 minus SVReg | -4.27 [-8.59, -0.21] | -9.38 |
| Late H1 minus Shuffled H1 | -0.89 [-4.43, +2.76] | -5.00 |

![Downstream](figures/test_01_downstream.png)

![Candidate coverage](figures/test_02_candidate_coverage.png)

![Examples](figures/test_03_examples.png)

![Interactions](figures/test_04_interactions.png)


## Independent fallback replay

The independent replay covered 320 goal episodes for seed 4300, including 170 fallback cases. The binary decisions and first-hit times matched on every episode. 6 fallback cases had command differences. The maximum absolute coordinate difference was 1.36 μm.

Repeating standard CEM without the proposal intervention on 40 implicated pack members also produced command differences in 5 cases. The largest coordinate change was 1.19 μm. Hit times agreed throughout.

## Matched-state score audit

On the four selected development lift starts for seed 4300, the ordinary latent planner's mean returned squared error was 0.0382 m² with standard proposals and 0.0003 m² with matched snippets. At the fourth solve from shared baseline states, the corresponding values were 0.0439 and 0.0439 m². This small audit distinguishes the initial coverage change from later replans after the policies visit different states.

Across 93 cross-score rows, the retrospective finite-set regret bound certified 0 returned terminal hits. The inequalities held row by row, but their residual spans did not certify the observed gains.

## Registered decision

- Lift proposal coverage · **Pass**.
- Lift success · **Pass**.
- Lower success and routing margin · **Pass**.
- Independent bitwise fallback · **Unmet**.
- H1-specific interaction · **Unmet**.
- Joint performance recommendation · **Unmet**.

## Theoretical interpretation

For squared terminal position error, the difference between the returned plans equals the change in the best available physical error plus the change in decision regret. The best available error uses a bank that includes the returned mean. The terminal coverage criterion uses scored candidates only. A favorable proposal distribution can improve the attainable error. A high-regret latent choice or the final averaging operation can consume that improvement. The achieved downstream effect is measured at the 4 cm first hit over 50 executed actions, with replanning after each five-command prefix.

The lower-target coupling holds on episodes routed to standard CEM. Under identical commands and identical grading the success difference there equals zero. On routed lower goals the loss can be at most one per goal. Therefore the lower false-activation probability bounds the population success loss under the stated sampling and coupling assumptions.

The PEIRA curvature calculation applies to a realizable independent missing direction under its stated moment conditions. The Cube proposal intervention varies search in frozen checkpoints. The late-H1 and shuffled-H1 interaction with search tests differential planner utility. Stronger claims about temporal correspondence, nonstationary dynamics, or recovery from visual information loss require their own experimental evidence.
