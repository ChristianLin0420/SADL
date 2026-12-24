# Cube · H1 improves acquisition, while rescue remains untested

**Review decision · 16 December 2026.** Close the bounded Cube study. Keep a narrow acquisition result and a separate delayed-learning result. The visual experiment does not establish reversal of incumbent lock-in. All 12 baseline seeds kept the gripper readable and failed to sustain projected height readout. None had a previously readable height signal to rescue. The strongest evidence for extra cube information comes from the late intervention at an identical baseline checkpoint. Global geometry deteriorated, and planning gains are uncertain.

[Approved proposal](../Cube-proposal.md) · [Frozen protocol](Protocol.md) · [Decision record](decision.json) · [Reproduction](REPRODUCE.md) · [All paired estimates](comparisons.csv)

## 1. What the object-information hypothesis predicts

If the action-driven gripper comes to dominate learning, good gripper readout can coexist with poor object readout. A selective deficit alone cannot establish that the arm caused it. The crucial distinction is whether cube information once became readable, whether it is independently accessible and whether reintroducing H1 improves it beyond identical continued training. This study measures accessibility to specified probes. No probe failure proves information-theoretic erasure.

The [synthetic results](../final_gate_evidence/RESULTS.md) motivated selecting one horizon. [PushT](../gate2a4/RESULTS.md) showed selective pusher failures, with no observed selective block loss. Cube lets the two factors vary separately. We used the content and geometry distinction in [Slow SVReg](https://arxiv.org/html/2611.35007v1), alongside the [PEIRA objective](https://arxiv.org/html/2605.17671v2) and [SADL diagnostics](https://arxiv.org/html/2611.21596v1). The matched Slow condition adapts the predictor and loss. None of the numbers below reproduces a published leaderboard protocol.

**Measurements.** We verified 10,000 distinct 201-frame state trajectories, including episode ordering, action alignment, cube pose, single-view 224 px images and hidden goal marker. Five 5-dimensional commands form a block. Twelve development replays gave median one-step gripper and cube errors of 0.30 and 0.32 mm, with median image error 0.27 intensity units. The excluded seed 4299 checked exact resume, model export, matched starts and planner tracing. Reset settling steps were removed from instrumentation before the freeze. State and future commands were excluded from the visual loss and planner cost. Reconstructed finger-pad contact disagreed with the force proxy on 241 of 60,800 test frames. We used the simulated collision labels.

| Whole-episode partition | Episodes | Use |
|---|---:|---|
| Training | 8,000 | 1,296,000 windows, action statistics only here |
| Probe fit | 500 | 32,000 observations, ridge fit and standardization |
| Validation | 500 | 32,000 observations, cohorts frozen before test |
| Readout test | 950 | 60,800 observations, 25,082 contacts and 22,577 free frames |
| Planning test | 50 | Same 50 starts and targets for all 48 endpoints |

**The clock confound.** The initial development control failed. Even after shuffling whole episodes in the coordinate probe's fit inputs, height R² was .998. Expert demonstrations synchronize lifts. Full frame shuffle gave .002 and the episode-shuffled residual control gave −.023. The coordinate control exceeded .99. We added timing controls before production without changing the primary endpoint. On test, a probe-fit time-bin template alone reached height R² .969 and contact AUC .999. This diagnostic gets an explicit clock, whereas the frame probe sees only visual features. Raw height and contact can reward visual cues to phase. The test height SD was 8.13 cm, yet only 3.1% of total variation remained after timing.

[Dataset and replays](data.json) · [Splits](split.json) · [Development controls](development.json) · [Freeze](freeze.json)

## 2. The paired experiment and primary decision

All conditions used the same backbone and compatible initial weights, one shuffled pass, eight frames at stride five, three-frame context, 192 channels, batch 256 and prediction without stop-gradient. SVReg weight 1, 64 directions. No SIGReg or supply penalty. A is continuous SVReg. E adds H1 only for the first 2,531 updates. L starts from A's exact model, optimizer and random state at that midpoint and adds H1 for the last 2,531. Each H1 intervention uses coefficient .003, ridge .1 and a fresh equal-length EMA schedule. S adds normalized slowness on 24 coordinates and a gated residual predictor initialized at .1. All 12 seeds 4300–4311 were included, with no endpoint selection.

**Primary result.** The first-half time average of held-out projected height R² rose from **.498 to .636**. E−A was **+.1385**, median +.1363, 95% paired bootstrap **[+.0728, +.2018]**, positive in **11/12**. The sole negative seed was 4311 (−.085). All three acquisition rules passed. Each of the following endpoint guards also passed under the prespecified mean-based rules.

| E minus A | Change | Paired 95% interval | Decision |
|---|---:|---:|---|
| Primary height integral | +.1385 | +.0728 to +.2018 | ≥ .05, lower > 0, at least 8 positive |
| Gripper XYZ R² | −.0221 | −.0490 to +.0038 | ≥ −.05 |
| Free cube XY R² | +.0194 | −.0062 to +.0400 | ≥ −.05 |
| Controlled cube error | −.0476 | −.0934 to +.0073 | ≤ +.05 |
| Added cube XYZ R² over arm | +.0085 | −.0025 to +.0184 | Positive mean |
| Contact AUC | +.0797 | +.0025 to +.1472 | Positive mean |

Only one of the final two checks was required. These guards limit average deterioration. They are not equivalence tests. We integrated the 0–50% readings by trapezoids and kept negative scores. Estimates use 10,000 paired seed bootstrap samples with seed 24681. Secondary intervals are exploratory and unadjusted. Twelve seeds give limited precision. No frames or older studies were treated as extra training seeds.

![Learning curves and all primary effects](figures/01_acquisition.png)

**Why the distinction matters.** After subtracting probe-fit time-bin means from features and target, the fraction of residual height variance explained in the first half fell from .301 to .247, E−A **−.054 [−.093, −.018]**. At the endpoint E−A was −.078 [−.170, +.016]. Given both time and arm controls, the final extra fraction was +.008 [−.004, +.022] relative to A. This qualifies the positive acquisition result. E makes the overall lift trajectory easier to decode. More precise within-phase height coding under E remains unestablished.

![Timing, arm and conditional tests](figures/02_timing.png)

## 3. What was acquired, lost or learned late?

Two adjacent readings at or above .70 define sustained readability. A loss needs prior acquisition, followed by two low height observations with sustained gripper readout. Validation assigned the cohorts before test evaluation. A and L consequently have identical histories at the fork. No projected feature started above the height cutoff.

| Condition | Validation midpoint, retained / missed / lost / other | Test ever acquired | Test ever lost | Test both readable at end |
|---|---:|---:|---:|---:|
| A · SVReg | 0 / 12 / 0 / 0 | 0 | 0 | 0 |
| E · Early | 5 / 5 / 2 / 0 | 7 | 3 | 4 |
| L · Late | 0 / 12 / 0 / 0 | 3 | 0 | 3 |
| S · Slow | 5 / 5 / 0 / 2 | 9 | 0 | 9 |

The untouched test set confirmed all 12 selective midpoint deficits under A. No baseline seed acquired height even by the end. The baseline still represented free cube XY well (.806), so this is a selective height deficit, not total object loss. The adapted Slow condition retained both factors most often. The test midpoint differed from validation for S, with six misses and one indeterminate. No broad midpoint failure appeared.

![Validation history at every scheduled snapshot](figures/03_events.png)

**Actual histories.** Under L, seeds 4300 and 4305 first sustained height at 80%, and 4308 at 60%. Final projected scores were .758, .750 and .922, versus .543, .520 and .587 for A. Nine L seeds remained below sustained readability. Zero genuine baseline loss cases qualified, so a paired recovery time is undefined. There was no spontaneous recovery cohort either.

Under E, seeds 4303 and 4309 acquired by 15% and 10%, then lost by 25% while H1 was still active. Seed 4300 acquired by 15%, read .935 at midpoint and lost by 65% after withdrawal. Final scores in those three cases were .501, .463 and .312 with gripper R² .979, .975 and .942. None recovered. Each also finished below .70 with both CLS and RBF probes. Withdrawal is a possible explanation for one history only. The late run for 4300 starts from A, never from the failed early model.

![All three late acquisitions and three early losses](figures/04_histories.png)

[Validation cohorts](cohorts.json) · [All events by site and split](events.csv) · [All trajectories](curves.csv) · [Individual endpoints](endpoints.csv)

## 4. Independent object evidence and failure cases

The late intervention gives the clearest evidence of improved accessibility from a common starting point. Final projected height improved in 11/12 by **+.155 [+.100, +.209]**. Free cube XY improved in 12/12 by **+.038 [+.028, +.048]**. Gripper readout also rose, **+.010 [+.004, +.018]**. Unlike E, L improved residual height by +.073 [.043, .101], and the additional fraction beyond time and arm by +.018 [.009, .028]. These are fractions of the smaller residual variance. They cannot be added directly to raw R².

![Paired changes in both factors](figures/05_tradeoffs.png)

| Held-out projected readout, mean | SVReg | Early | Late | Slow |
|---|---:|---:|---:|---:|
| Height R² at initialization | .340 | .340 | .340 | .340 |
| Height R² through halfway | .498 | .636 | .498 | .527 |
| Height R² at midpoint | .476 | .635 | .476 | .616 |
| Final height R² | .445 | .555 | .599 | .668 |
| Gripper XYZ R² | .975 | .953 | .985 | .935 |
| Free X / Y R² | .730 / .883 | .755 / .896 | .786 / .902 | .823 / .962 |
| Added cube XYZ R² over arm | .028 | .037 | .043 | .062 |
| Residual height fraction | .318 | .241 | .391 | .118 |
| Added residual fraction over arm | .013 | .021 | .031 | .017 |
| Height error, cm | 4.66 | 3.97 | 3.78 | 3.31 |
| Touch / released error, cm | 5.56 / 4.09 | 4.55 / 3.65 | 4.33 / 3.47 | 3.88 / 2.97 |
| Contact AUC / AP | .730 / .670 | .810 / .763 | .815 / .773 | .875 / .844 |

The control with gripper XYZ, aperture and three previous actions alone achieved .871 mean cube XYZ R² and .783 height R². After time removal the controls explained .472 of residual height variance. The linear increment from adding the latent measures predictive information beyond these specific controls. Other visual cues can remain.

![Independent cube and reciprocal gripper simulator paths](figures/06_scenes.png)

**Interventions.** The 24 fixed-arm tabletop paths and 24 fixed-cube joint sweeps each had 41 distinct renders. Minimum cube visibility was 186 and 203 pixels respectively. No representation was constant across an entire route. Some Slow cube paths had as few as 22 unique codes. Normalized displacement error uses the probe fit on regular episodes with displacement relative to the first pose. Predicting no motion yields 1. Mean projected errors for A/E/L/S were .801/.753/.735/.488 for the cube and .290/.399/.248/.456 for the gripper. L−A was −.066 [−.090, −.040] for the cube and −.042 [−.082, −.004] for the gripper. E's average gripper error **increased** by .109 [−.017, +.236].

**Height matching.** Of 60,800 test queries, 34,230 (56.3%) had an eligible cross-episode neighbor among 64 candidates. Mean gripper gap was .62 cm and mean absolute height gap 13.90 cm. Relative height-difference errors were .888/.679/.695/.491. E−A was −.210 [−.340, −.075] and L−A −.194 [−.280, −.115]. Matched frames can come from different phases and partners can repeat. These observations complement the time control. They cannot establish a causal height effect at fixed pose. The simulator intervention isolates XY only.

![Displacement, smoothness and pairwise geometry](figures/07_routes.png)

**Probe sensitivity.** Final E−A height was +.111 [−.009, +.220] at projection and −.017 [−.145, +.098] at encoder CLS. With ridge .001 the projected gap shrank to .007. First-half CLS gain was +.053 [−.015, +.116]. L−A remained +.079 [.057, .097] at final CLS and +.246 [.165, .335] with the projected nonlinear dictionary. CLS sustained both factors at the end in 1/3/4/8 seeds for A/E/L/S. Accessibility depends on decoder and site.

**Regressions.** Relative to A, E lost more than .10 projected height R² in seeds 4300, 4305 and 4311. Seed 4305 also lost .102 gripper R². At CLS, four E seeds lost more than .10 in height, three in gripper and one in free XY. L had no such endpoint flags. See [all flags including Slow, per-axis and nonlinear readouts](declines.csv). S led free position and controlled cube readout but had poorer controlled gripper displacement. Its predictor also differs.

![Ridge and nonlinear probes at both sites](figures/08_probes.png)

![Contact precision–recall and phase errors](figures/09_contact.png)

[Route checks](scenes.json) · [All route scores](routes.csv) · [Ridge sensitivity](ridges.csv) · [Precision–recall samples](pr.csv)

## 5. Geometry, optimization and planning

| Endpoint mean | SVReg | Early | Late | Slow |
|---|---:|---:|---:|---:|
| Direct H1 energy | 88.69 | 34.21 | 5.03 | 145.66 |
| Effective rank, projection | 3.38 | 6.01 | 9.92 | 2.69 |
| Excitation / transmission | .022 / .086 | .028 / .204 | .031 / .260 | .022 / .065 |
| Cube distance ρ | .628 | .477 | .460 | .785 |
| Gripper distance ρ | .787 | .642 | .647 | .849 |
| Joint distance ρ | .724 | .569 | .565 | .845 |

**Capacity and distance diverged.** Each distance correlation used the same 20,000 cross-episode frame pairs. E and L increased effective rank while joint-distance ρ dropped by .155 [.043, .263] and .159 [.072, .218] respectively in magnitude. The direct energy was recomputed on stride-five clips starting at frame 80. This fixed phase does not sample all transitions. It differs from the EMA auxiliary loss during optimization.

Median within-run Spearman correlations between energy and height across 23 snapshots were +.216/+.231/−.459/−.212 for A/E/L/S. Across the 12 endpoints within each condition they were +.476/−.713/−.916/+.818. Across paired endpoint differences, energy versus height was −.322 for E−A and −.587 for L−A. Rank versus height changes were +.699 and +.881. Initial height predicted final height weakly for A/E/L (+.035/−.035/+.077), with +.322 for S. Initialization differences within pairs are identically zero, so their correlations are undefined. Ties use average ranks. The saved table records distinct counts. Within-run trends share training time and the late trajectory reuses A through midpoint. Low energy alone is unreliable as a content selector.

![Direct energy and capacity during training](figures/10_geometry.png)

**Roughness.** Every test trajectory first contacted the cube at zero-based sampled index 8 or 9. Zero had the required 20 pre-contact observations. The planned pre-contact jaggedness comparison is undefined. The distinct controlled-route measure flagged increases above 10% on gripper paths for E (+20%) and L (+13%) and on cube paths for L (+35%). For example, L reduced cube displacement error despite increasing mean cube jaggedness from 1.98 to 2.66. This is a practical tradeoff for planning. PCA illustrates one prespecified seed and does not estimate prevalence.

![PCA by object and gripper state](figures/11_pca.png)

**Optimization audit.** The 48 endpoints required 212,604 actual updates with shared prefixes, 128 dropped windows per full pass and 22.74 summed GPU training hours. Physical devices 0 and 1 each produced 24 endpoints. Training ran from 07:53 to 19:20 Shanghai time. All final weights and snapshots passed hash checks. No nonfinite training steps, failed runs or H1 jitter events. The sum of active learning rates was 1.0314 for E and .2341 for L. Mean per-seed median ratios of weighted auxiliary to base gradient norm at the latent were .574 and .478. Measured clipping rates were 18.1%, 51.7%, 24.8% and 22.3% (L suffix only). E saw 42 pre-clip norms above 1,000, A saw eight, L and S saw none. The maximum was 2.38×10⁸ in 4301 E at step 2,300. Clip norm 1 bounded these updates. This is a stability concern. The E–L contrast also changes total learning-rate exposure and whether the auxiliary loss remains active at evaluation.

![Clipping and measured exposure](figures/12_optimization.png)

[Step summaries](training.csv) · [Paired starts and forks](pairing.json) · [Weight hashes and GPU records](finals.json) · [Correlations](correlations.csv) · [Spectra](spectra.csv)

**Planning audit.** The same 50 test starts targeted the recorded cube pose 25 primitive steps later. Pure CEM used 300 samples, 30 iterations, 30 elites, five blocks of five, replanning after one block, seed 42. This study overrides the YAML's replanning interval. No actor initialization or future action input. Success is first arrival within 4 cm of target XYZ during 50 steps. We rechecked every target against the dataset, every hit against physical positions, and every solver budget against the number of still-active tasks. Counting terminated episodes as active would overstate work. Across 480 batched solves we verified 456,120 cost calls, 136,836,000 candidate sequences, 72,526 actions and 1,056 successes in 2,400 trials.

| Success | SVReg | Early | Late | Slow | E−A, crossed 95% interval in points | L−A, crossed 95% interval in points |
|---|---:|---:|---:|---:|---:|---:|
| All 50 | 43.7% | 45.8% | 46.2% | 40.3% | +2.2 [−3.3, +7.5] | +2.5 [−2.7, +8.0] |
| 35 requiring movement | 19.5% | 23.1% | 23.1% | 14.8% | +3.6 [−4.1, +11.2] | +3.6 [−4.1, +11.2] |
| 18 requiring lift | 2.8% | 4.2% | 4.2% | 0.5% | +1.4 [−3.3, +6.5] | +1.4 [−1.9, +6.0] |
| 15 already within 4 cm | 100% | 98.9% | 100% | 100% | −1.1 [−4.4, 0] | 0 [0, 0] |

Movement-only success totals were 82/97/97/62 of 420 trials per condition. Lifting was especially difficult, with 6/9/9/1 hits of 216. The mean movement gain was compatible with a modest decline. For E−A the seed-only interval was [−1.4, +7.9] points and the task-only interval was [−.2, +7.6]. Crossed draws independently resample training seeds and goals while retaining matched outcomes. Neither H1 condition lost five points on average, but across all tasks E lost six on seed 4303 and ten on 4307. L lost twelve on 4307. S lost six on 4305 and twelve on 4307 and 4311. S trailed A by 7.4 points on the exploratory 17 movement goals without a required lift.

![CEM results with paired crossed intervals](figures/13_planning.png)

All-task terminal 3D errors were 8.57/8.33/8.63/8.55 cm and vertical errors were 6.33/6.26/6.26/6.37 cm. For movement only, these were 11.99/11.60/12.06/11.95 and 8.82/8.71/8.71/8.88 cm. Successful movement trials took a pooled mean 14.12/14.18/13.01/12.87 steps. The figure gives each seed equal weight and excludes undefined success-only averages. Conditioning on success changes the populations. The overall rate is dominated by initially easy goals and provides weak evidence about lifting.

![Planning errors, times and goals](figures/14_goals.png)

[Trial ledger](planner.csv) · [All intervals](planner_stats.csv) · [Solver counters](solves.csv) · [Audit](audit.json) · [Source hashes](plans.json) · [Raw traces](traces.jsonl.gz)

## 6. Paper conclusion and stopping decision

**Supported.** A matched H1 intervention mitigates selective non-acquisition of projected cube height in this fixed-budget visual JEPA. Early H1 improves the prespecified trajectory score. Late H1 adds evidence of object accessibility beyond gripper correlations, including improved tabletop displacement and better prediction of deviations from the common expert schedule. Slow SVReg is a strong alternative for sustained raw readout and geometry.

**Unresolved.** Baseline height never met the sustained projected criterion. This design did not test rescue after selective loss. The early arm itself showed three losses, global distance geometry worsened under H1, and the planning contrasts span zero. There is no basis here for a strict saddle, an advantage of multiple horizons, a proven causal arm monopoly, general object erasure, or a reliable planning win.

**Recommendation.** Close Cube and report acquisition and geometry together. Use late H1 as the clearest matched intervention in the mechanism analysis, retaining early H1 as the declared primary test. Keep the synthetic rescue claim separate. No extra seed search, additional benchmark, or model selection follows from this review.
