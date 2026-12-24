# PushT review · What H1 changes and where it fails

**Decision · Hold Cube.** The original midpoint intervention failed its object-readout screen. The strongest positive observation concerns learning a controllable factor early. In one seed a variance-regularized model responded identically to many different pusher positions. Starting H1 at initialization avoided those exact failures. Using it only in the first half also improved action prediction and planning on average. The latter advantage varied substantially by seed.

This is a mechanism study. A useful intervention should preserve actionable information while limiting damage to other factors. A method can improve one of these outcomes and harm another. No leaderboard comparison was run.

## 1. Recover and audit the original pilot

All models use the same single-task visual JEPA predictor and SVReg. The encoder sees images. The predictor receives grouped actions. State labels enter diagnostics only. One H1 lag spans five primitive actions. Each 224 × 224 training window contains eight sampled frames. There are 5,017 updates per full path, batch 256 including a partial tail, one GPU and the same training order per seed. The regularizer uses 64 directions, ridge 0.1 for PEIRA and H1 coefficient 0.003. See the [original design](../GATE2A.md) and the [pre-run follow-up decisions](../PUSHT_EXTENSION.md).

| Path | H1 updates | Block R² | Pusher R² | Recorded action preferred | Simulator pairing | CEM, 5 steps | CEM, 25 steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · SVReg | 0 | .9283 | .7692 | 76.2% | 79.4% | 5/150 | 5/150 |
| B · Late | last 2,509 | .9280 | .7649 | 75.9% | 77.9% | 12/150 | 12/150 |
| E · Early only | first 2,509 | .8509 | .8773 | 87.6% | 91.5% | 25/150 | — |
| C · Continuous | all 5,017 | .9352 | .8469 | 82.6% | 85.0% | 12/150 | 19/150 |

These are equally weighted means over training seeds 3072–3074. Each readout is the average of two coordinate R² scores on the projected features. Probes fit 1,024 training clips and score the same 512 held-out episodes. Each CEM entry uses 50 shared start/goal tasks per seed. A dash means unrun. The original 25-step cadence and corrected five-step cadence use different replanning intervals, so we keep them separate.

**Primary comparison.** A and B inherit the same weights, normalization, Adam state, random streams and schedule at update 2,508. The mean B−A block gain was −0.00023, paired 95% interval [−0.00185, +0.00136], against a +0.05 screen. Only one seed improved. The extra block variance explained beyond pusher coordinates changed from .3427 to .3422. C−A was +.00695 [−.00899, +.01681]. The original three and three additional narrow parents all retained the block at intervention. There is no eligible visual block-rescue denominator. This leaves the [synthetic rescue finding](../final_gate_evidence/RESULTS.md) unconfirmed on pixels. The exploratory comparisons below cannot overturn the original gate.

![When the model learns the two factors](figures/timing.png)

## 2. Move one body at a time

We held the other body, angle and goal fixed. Each factor has 24 deterministic scenes crossing two translation axes, two sides, three offsets and two angles. Each scene has 41 distinct rendered frames, giving 1,968 controlled images across the two factors. Contact and boundary checks passed. The original 101-frame discovery route is excluded.

**The failure replicated across scenes in one seed.** For seed 3074, A gave identical encoder outputs across all 41 pusher positions on 18/24 routes. B did so on 14/24. Both E and C gave 41 distinct vectors on every route. Seeds 3072 and 3073 had no exactly flat pusher routes in any full-width arm. Block routes remained responsive for every full-width model. This establishes spatial replication in one trained model. It gives weak evidence about prevalence across training seeds.

![Controlled response by scene and seed](figures/scenes.png)

## 3. Locate the failure and check the probe

The reversed eligibility check identified one **pusher** loss in A's shared parent for seed 3074. Validation pusher R² reached .839 at 10% and fell to .663 and .682 at 45% and 50%. The block stayed readable. Neither A nor B restored pusher readability for two consecutive later checks. Their test scores were .671 and .666. E and C reached .956 and .729 from the same seeded initial weights, following separate training paths. These are prevention or acquisition comparisons. They do not count as rescue.

The identical outputs are already present at the encoder CLS token. The original batched measurement counted 17/24 constant projected routes for A because one route straddled a batch boundary and had relative spread of only 3.9 × 10⁻⁸. Encoding each scene in its own batch gave 18/24 at both layers. No jaggedness is assigned to a constant path. Even 41 distinct vectors need not carry useful motion. In 3074, normalized pusher translation error was .998 for A, 1.003 for B, .262 for E and .968 for C. A score of 1 equals predicting no displacement. Across seeds E improved mean pusher translation error from .816 to .521 but worsened block error from .277 to .406. C reached .757 and .248 respectively.

**A readout can also fail.** In early-only 3074, the block probe scored .932 at CLS and .673 at the projector. Episode 17369 contributed 72.3% of projected block squared error. Leaving it out for diagnosis gave .909. Keeping all episodes and increasing ridge from .001 to 1 and 100 gave .843 and .925. The primary estimates retain every episode and the original coefficient. Orientation was fragile too, with projected sine/cosine R² of −2.030 in that seed and .203 at ridge 100. This case does not establish that the block was erased by the projector. The worse controlled block displacement still warrants attention.

![Sensitivity of a single readout failure](figures/ridge.png)

## 4. Test action use and downstream control

**Recorded actions.** On each test clip we held three encoded frames and prior commands fixed, then swapped the last five-action block with the preceding episode's block in a cyclic order. A win means the true commands predicted the observed next latent more closely. A tie receives half credit. On 128 of the clips the simulator also executed both commands from the same restored state. The paired assignment asks whether the two predictions match their own rendered futures better than the swapped futures. Mean replay discrepancy over the four position coordinates was .85 simulator units. Restored states approximate the recorded physical history. These interventions test sensitivity to an alternative command drawn from another episode, which can be implausible for the scene.

| Difference | Recorded preference, pp | Simulator pairing, pp | Five-step CEM success, pp |
|---|---:|---:|---:|
| Late minus A | −0.3 [−2.1, 1.6] | −1.6 [−4.4, 1.3] | +4.7 [−0.7, 10.7] |
| Early minus A | +11.4 [9.2, 13.6] | +12.1 [8.7, 15.6] | +13.3 [7.3, 19.3] |
| Early minus late | +11.7 [9.2, 14.1] | +13.7 [10.2, 17.4] | +8.7 [1.3, 16.0] |
| Continuous minus A | +6.4 [3.8, 9.0] | +5.6 [1.2, 10.2] | +4.7 [0.7, 8.7] |

Intervals are descriptive paired 95% percentile intervals from 10,000 resamples of episode IDs, using the same draws for all seeds. They condition on these three trained seeds. They omit seed uncertainty, reuse of action donors in the cyclic permutation, and multiplicity. The scenes are a fixed grid. We do not treat repeated poses, seeds on shared tasks or adjacent checkpoints as independent replications.

![Action discrimination, calibration and planning](figures/control.png)

The relative RMSE of predicted versus rendered latent **differences**, normalized by the error of predicting zero change within each model, was .772 for A, .778 for B, .638 for E and .845 for C. Cosine agreement was .508, .460, .689 and .420 respectively, assigning zero to zero-norm differences. C improved assignment but had worse agreement and relative error. Exact ties fell from 8.3% in A to .8% in C and E. Latent distances depend on the learned geometry.

The mean pusher displacement error under the original decoder was 142.7, 126.7, 28.4 and 28.3 world units for A, B, E and C. Predicting no movement gives 37.4. At ridge 100 those errors were 29.7, 33.5, 17.6 and 27.1. The weakly regularized decoder exaggerates the apparent gap between A and C. The extra coefficients are post-hoc diagnostics only.

## 5. Compare equal exposure and interpret the papers

At five-step replanning the seed success counts out of 50 were A **2/2/1**, B **4/6/2**, E **0/8/17** and C **4/2/6**. Early-only reduced mean final XY error versus A from 50.44 to 31.19, paired difference −19.25 [−27.69, −11.65]. It improved XY error in every seed but missed every goal in 3072. No task began in goal. Early and late share the active EMA duration. They see different learning rates, samples and model states, so timing is specific to this training schedule. C uses a longer EMA schedule from the start. Comparing C to E does not isolate simply switching H1 off.

**[PEIRA](https://arxiv.org/html/2605.17671v2).** We test whether a signal that rewards predictable features also identifies missing task content. Direct negative H1 energy uses current moments on adjacent sampled views. Training uses EMA moments. Within the final 11 validation checkpoints, mean per-seed Spearman correlations of negative energy with effective rank were .970, .936, .639 and .936 for A, B, E and C. For block R² they were −.239, −.412, .418 and .894. The signal tracks rank more consistently here. The original objective's landscape analysis supplies no strict-saddle guarantee for the combined, shared temporal model. We make no MH superiority claim.

![Validation trajectories against PEIRA quality](figures/energy.png)

**[SADL](https://arxiv.org/html/2611.21596v1).** We used the release finite-SNR diagnostics to separate encoder excitation from linear transmission into the projected space. A to B raised transmission from .068 to .122 while excitation fell from .013 to .004. Pusher readout declined in all three seeds. C reached .099 excitation and .523 transmission, with projected rank 26.89 versus 3.75 in A. These are aggregate channel measurements, not object-specific evidence. No corrective SADL loss, SIGReg, demand matching or intent actor was enabled. The comparator is prediction plus SVReg inside the SADL harness.

**[JEPA content and geometry](https://arxiv.org/html/2611.35007v1) and [LeWorldModel](https://arxiv.org/html/2603.19312v1).** We separate what can be decoded, how smooth the paths are and what the planner uses. Continuous H1 improved test pusher R² in 3/3 seeds, but block distance correlation fell from .845 to .611. Mean jaggedness on the 24 controlled block routes increased from 1.981 to 2.997, about 51%. The original single route showed a smaller 27.6% increase. Early-only reached 1.593 on the expanded grid. This helps explain why ranking methods by one geometry score or by linear readout alone would be misleading. No mediation analysis establishes that these changes caused the planning gains.

![Geometry and capacity diagnostics](figures/geometry.png)

## 6. Stress the representation with four coordinates

The projector repeats its first four outputs 48 times. This changes the PEIRA spectrum while retaining the 192-wide interface. It is a constructed bottleneck. No CEM was run here.

| Stress path | Block R² | Pusher R² | Recorded preference | Simulator pairing |
|---|---:|---:|---:|---:|
| SVReg | .7853 | .8281 | 88.7% | 87.0% |
| Late H1 | .8040 | .8089 | 87.8% | 88.4% |
| Continuous H1 | .6240 | .4888 | 75.5% | 76.3% |

![Stress test averages and matched seeds](figures/stress.png)

Two different failures matter. In 3074, the SVReg parent retained the block at .809 validation R². After the midpoint the pusher strengthened and the block fell to .603 in A and .625 in B. Test block R² was .622 and .643. C retained .898 but pusher R² fell to .719 versus .965 under A. This is consistent with competition after the fork. In 3073, C lost both factors between 20% and 25% of training. Final test block/pusher R² were .133/.118 at the projector and .217/.220 at CLS. Projected rank was 3.83 of four, with zero solver jitter. Broad failure can coexist with high rank. Seed 3072 also shows a temporary broad decline in C. None of these post-fork observations alters validation eligibility.

![Stress trajectories separated by training seed](figures/competition.png)

## Recommendation

Keep the synthetic recovery result separate from the visual observation. The defensible visual hypothesis is that temporal regularization **during acquisition** can reduce selective insensitivity to controllable movement. The prevalence of the failure, robustness of early-only planning, and mechanism remain open. The original visual rescue gate stays closed.

Before another task, preregister a fresh-seed PushT replication of A, early-only and continuous H1 with a temporally shuffled early control. Preserve the same update and CEM budgets. Select ridge using training/validation data only and freeze it. Report paired pusher sensitivity, action assignment and planning together with block translation and orientation guardrails. A future rescue test needs a new validation-qualified checkpoint bank after an observed selective loss. Do not choose training donors or timing using these test results. No Cube run was started.

See [reproduction and evidence guide](REPRODUCE.md), [seed results](endpoints.csv), [paired intervals](paired.json), [readout checks](robustness.csv) and [trial outcomes](planner.csv).
