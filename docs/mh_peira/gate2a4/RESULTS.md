# Final PushT review · What does early H1 preserve?

**Gate 2A.4 · 16 December 2026 · Close PushT and hold Cube.** Early H1 avoided the observed validation losses of pusher information, improved action discrimination and left the block closer to its goal. But its pusher motion advantage replicated in only **5 of 10** fresh starts. The transfer rule required at least seven and an interval above zero. The separate comparison of matched lags did pass. This supports a limited claim about the usefulness of nearby pairs. It does not justify advancing the recipe as a reliable way to preserve both bodies.

[Frozen design](../Gate-2A4.md) · [Decision and flags](decision.json) · [Reproduction](REPRODUCE.md) · [Verification](verification.log) · [Per-model table](endpoints.csv) · [All comparisons](comparisons.csv)

## 1. What the comparison isolates

The question is whether an auxiliary alignment loss can keep a predictive representation responsive to a body that the predictor can otherwise ignore. In PushT, the recurring vulnerability has been the **pusher**. The proposed object-loss mechanism would involve the **block**. We tracked them separately. A model can infer pusher location from the surrounding scene and still fail to respond when only the pusher moves. That is why independent motion is the primary test.

| Arm | Training signal added to action-conditioned prediction and SVReg | Role |
|---|---|---|
| A · SVReg | None | Reference |
| E · Early | H1 on all seven adjacent pairs per clip for the first 2,509 updates | Only transfer candidate |
| M · Match 1 | Forward lag one, sampled to match movement sizes | Diagnostic |
| L · Match 2 | Forward lag two, sampled to match movement sizes | Diagnostic |

For M and L, each batch offered the same six source slots per clip. Each joint bin used 2 px for pusher displacement, 2 px for block displacement and 2° for absolute wrapped block rotation. We sampled without replacement to the smaller count in each bin. The two diagnostic arms used training states only to choose pairs. The A and E objectives had no state supervision. We kept every prediction target and every SVReg frame.

![Motion-size distributions before and after matching](figures/matching.png)

The replay checked all 25,090 matched batches against the training logs. Each lag retained **10,384,283 of 38,538,240 pairs (26.95%)**, with 337–494 pairs per batch. The binned histograms matched exactly. Mean pusher movement was 63.25 versus 63.26 px, block movement 3.22 versus 3.27 px and rotation 1.70° versus 1.74°. The largest absolute standardized mean difference was .0074, below the .10 limit.

This comparison covers the overlap in motion magnitude, just over a quarter of the available pairs. Matching removes a substantial difference in typical movement. Direction, identity, starting pose and contact history can still differ. Neither diagnostic arm is a replacement candidate. [Batch support](support.csv) · [Balance](balance.csv) · [Histograms](histograms.csv)

## 2. Training and evidence quality

All 40 models used 224 px images, eight frames at stride five, latent width 192, batch 256 and 5,017 updates. H1 weight was .003 through update 2,509, then zero. SADL supply loss and SIGReg stayed off. Physical GPU 1 ran seeds 4200–4204 and GPU 0 ran 4205–4209. Every pair stayed on the same device. We used the previous probes and held out the last 198 eligible episodes after 1,671 exclusions. The first 148 supplied test clips, including 128 simulator forks. The other 50 supplied the planning tasks. A new grid independently moved each body along 24 routes of 41 poses.

**Restart before testing.** A prior launch produced different first prediction losses under nominally identical seeding. We set aside all nine attempts, including seven complete baselines, before test evaluation. All 40 runs restarted with one serialized initial state per seed. We verified weights, empty optimizer, RNG, first inputs, order and both first losses within each quartet. No result from a superseded run enters the comparisons. Validation-only inspection found one material change among seven completed baselines. The old 4200 A ended with rank zero and both R² near zero. The matched run ended at rank 4.00 with pusher R² .717 and block R² .932. That difference illustrates why a seed number alone was inadequate. [Restart audit](restart_audit.csv) · [Initial states and endpoints](finals.json)

No production model was dropped. Export drift and solve jitter were zero. The rate of clipping was 77.5% for A, 36.7% for E, 37.3% for M and 38.4% for L. The median weighted auxiliary-to-base latent gradient norm ratios on monitored active updates were .582, .734 and .874 for E, M and L. Equal schedules did not equalize gradient magnitudes. [Exposure](exposure.csv) · [Gradients](gradients.csv) · [Run receipts](training.json)

## 3. Independent movement and block protection

For each pose, a frozen linear probe decodes the latent difference from the first pose. We divide the norm of displacement error over a route by the norm of true displacement, then average the 24 routes. **One equals a prediction of zero motion.** Lower errors are better. Effects below use reference error minus treatment error, or treatment minus reference for scores. Intervals are paired 95% bootstrap percentiles over the ten training seeds. The primary representation is the projection Z. H denotes the encoder CLS feature.

| Final projected metric | A | E | M | L |
|---|---:|---:|---:|---:|
| Pusher displacement error ↓ | .789 | .700 | .598 | .773 |
| Block displacement error ↓ | .333 | .287 | .295 | .271 |
| Pusher XY R² | .704 | .835 | .897 | .854 |
| Block XY R² | .856 | .885 | .936 | .934 |
| Block orientation R² | .077 | .195 | .172 | .184 |
| Constant pusher routes / 240 | 48 | 0 | 0 | 0 |
| Constant block routes / 240 | 4 | 0 | 0 | 0 |

![Paired motion and simulator effects by training seed](figures/effects.png)

**E versus A.** Pusher error improved by .0891 [−.1186, .3033], median .0231. Five wins fell short of seven. At CLS, the gain was .1191 [−.1118, .3375] with six wins. The uncertainty already appears in the encoder. The block mean improved .0456 [−.0595, .1957], yet seven pairs worsened. Its median change was −.0305. Removing 4204 leaves a mean of −.0205, the worst omission. All three summaries clear the −.05 margin. The interval includes larger harm, so the rule passing does not establish statistical equivalence. The large block gain in 4204 coincides with a broad baseline failure.

**M versus L.** The pusher gain was .1752 [.0057, .3224], seven wins, with a CLS gain of .1700 [.0347, .2894]. The prespecified matched comparison passes narrowly. Its block change was −.0240 [−.0627, .0095]. This result is consistent with an advantage of closer forward pairs beyond differences in the three binned magnitudes. A narrow lower bound and limited overlap warrant caution. It does not establish a general ordering of temporal horizons.

[Seed effects and every leave-one-out estimate](paired_seeds.csv) · [Individual routes](routes.csv) · [Means](means.csv)

## 4. When information becomes inaccessible

Every run acquired both body positions on validation at some point. Acquisition requires two consecutive snapshots with projected R² ≥ .70. Selective loss requires two later snapshots below .70 while the other body stays above threshold. Recovery requires both above threshold again for two snapshots. Snapshots are 5% apart. These events measure accessibility to this probe at this cadence.

![Validation curves for the four SVReg pusher loss events](figures/cases.png)

A showed four pusher-loss events. Seed 4200 crossed the loss rule at 50% and recovered at 65%. Seeds 4202, 4203 and 4204 lost access at 30% and did not recover. Seed 4204 subsequently lost both bodies. E, M and L recorded zero selective losses. **No arm showed selective block loss.** This is evidence for preventing a particular failure on this sample. The four discordant A/E pairs are few, and there was no intervention on already collapsed models here.

![Trajectories across all ten seeds](figures/trajectories.png)

A had 24 exactly constant pusher routes each in 4202 and 4204 at both sites. E had none, yet 4207 E still scored 1.001 on pusher motion. A nonconstant code can be almost useless for displacement. E's median validation rank fell from 13.04 at switch-off to 6.32 at 55% and 5.99 at the end. Median block R² stayed above .92 at those snapshots. Rank alone misses which information is accessible.

![Encoder and projection readout, including ridge sensitivity](figures/sites.png)

**All four R² drops above .10** came from two seeds.

- **4200.** E’s projected block XY R² fell from .937 to .449, while CLS held at .914 versus .936. The nonlinear projected probe gave .915 versus .915. E’s projected linear score rose from .449 to .670 to .915 as ridge increased from .001 through 1 to 100. This is compatible with readout sensitivity. The declared .001 result still counts. CLS orientation fell from .409 to .077 while projected orientation improved from .095 to .247.
- **4205.** Pusher R² fell .235 at CLS and .165 after projection. Pusher motion error rose from .475 to .925. The weakness is visible before projection. The projected nonlinear scores were similar at .697 and .690.

At the three penalties, E’s mean pusher errors were .700, .716 and .819 against A’s .789, .878 and .935. Mean block errors were .287, .240 and .192 against .333, .291 and .296. Projected orientation is particularly sensitive. E versus A changes from −.069 versus .259 at .001 to .195 versus .077 at the frozen 100. No penalty was selected from these results.

[Validation events](events.csv) · [All trajectories](curves.csv) · [Ridge checks](sensitivity.csv) · [Fixed choices](ridges.json)

## 5. From predictive features to task behavior

The following measurements use ideas from related work to examine this intervention. They do not constitute head-to-head evaluations of the cited methods.

![Energy, rank, excitation, transmission, goal distances and inverse action](figures/diagnostics.png)

- [PEIRA](https://arxiv.org/html/2605.17671v2) motivates comparing direct energy to readout. Final H1 energy fell from 32.43 to 26.55 on average for E. The improvement interval [−1.50, 14.55] includes zero. The lowest E energy (.56 in 4200) coincided with the worst E linear block readout. Within E trajectories the median rank correlations of negative energy with pusher and block R² were .336 and .342. Training progress affects both quantities.
- [SADL](https://arxiv.org/html/2611.21596v1) motivates separating excitation from transmission. Relative excitation rose from .0085 to .0361 and transmission from .0773 to .2532. Final projected rank rose from 3.50 to 5.66. Both capacity measures improved on average even though pusher motion only improved in half the pairs. Available capacity does not identify the body that benefits.
- Following the geometry questions in [Ren et al.](https://arxiv.org/html/2611.35007v1), we compared latent distances with joint pose distances on 20,000 cross-episode pairs, counting one degree like one pixel. Spearman ρ rose from .629 to .758. When block XY distance was in its lowest decile, pusher ρ rose from .293 to .402. Projected pusher path jaggedness fell from 4.78 to 4.59 and block jaggedness from 2.05 to 1.29. The ratio compares raw length with a nine-pose smoothed path. Constant paths have undefined jaggedness and remain in the motion and flatness tests.
- Motivated by [LeWM](https://arxiv.org/html/2603.19312v1), a fixed nonlinear probe tests accessibility beyond a linear decoder. With 512 training anchors, projected pusher R² rose from .603 to .774 and block R² from .805 to .907. The median paired block improvement was only .007.
- The [inverse dynamics question](https://arxiv.org/abs/2610.07540) asks whether the next feature adds information about the five intervening commands beyond the start alone. Added projected R² was .147 for A, .209 for E, .231 for M and .148 for L. Demonstration correlations can help this probe. The simulator forks test the response to alternative actions directly.

![Nonlinear readout versus movement and smoothness](figures/content.png)

### Action and planning outcomes

| Measurement | A | E | M | L |
|---|---:|---:|---:|---:|
| True action preferred | 67.2% | 78.2% | 82.8% | 74.9% |
| Correct simulator assignment | 73.7% | 83.2% | 89.4% | 82.1% |
| Relative differential RMSE ↓ | .847 | .690 | .618 | .637 |
| CEM successes / 500 | 25 | 41 | 43 | 30 |
| Final block XY error, px ↓ | 42.95 | 32.30 | 30.30 | 27.84 |
| Final block angle error, rad ↓ | .479 | .384 | .391 | .384 |

The action preference test replaces the last five-command block with commands from another clip. The fork test asks whether predicted responses pair correctly with the two simulated futures from a common start. Ties get half credit. E’s preference advantage was 10.95 percentage points [4.86, 17.03]. Its assignment advantage was 9.53 points [−.90, 20.16], passing the specified positive-mean rule with uncertainty. M exceeded L by 7.27 points [.94, 12.81] on assignment.

![Action discrimination and final pose errors](figures/action.png)

E’s relative response RMSE improved by .156 [.077, .233] on the latent differential, where one predicts zero difference. Absolute decoded displacement was poorly calibrated. Mean pusher error fell from 254.9 to 77.4 px, still worse than predicting no displacement (39.3 px). Median seed errors were 185.0 and 43.8 px. The linear decoder can extrapolate badly on predicted features, including 402 px for E in 4207.

Within each seed we ranked the four methods by each diagnostic and by CEM success. Median Spearman correlations were .756 for inverse-action gain, .474 for lower pusher error, .445 for assignment, .287 for lower energy and .158 for lower block error. These exploratory ranks have only four points per seed, include ties and cannot establish mediation. [Action rows](actions.csv) · [Associations](associations.csv) · [Trajectory correlations](trajectory_correlations.csv)

![Success counts per seed and paired bootstrap uncertainty](figures/planning.png)

**CEM verification.** Every model used the same 50 tasks and starts, seed 42, a goal 25 primitive steps ahead and a 50-step budget. Each of ten solves optimized five blocks of five actions and executed the first block. The audit verified 400 solves and 172,557,000 sampled sequences against the original logs, checked the model exports, disabled actor warm starts and hidden target actions, and matched every trial’s identity, success, position error and angle error.

E succeeded where A failed 32 times, failed where A succeeded 16 times, and tied on 452 trials. The gain was **3.2 percentage points**. Its seed-only interval was [.2, 6.2] points, its task-only interval [.6, 6.0], and its crossed interval [−1.6, 8.0]. The 500 evaluations per arm share the same ten models and 50 tasks. The crossed interval leaves the success advantage uncertain. M’s 2.6 point gain over L also has a crossed interval spanning zero [−2.0, 7.6].

**The pose result is clearer.** E reduced mean final block XY error for all ten seeds, by 10.64 px [2.99, 18.19] using crossed resampling, and reduced angular error by .095 rad [.033, .163]. M versus L had slightly worse mean pose errors despite higher success. The environment counts reaching a joint pusher and block position distance under 20 px and an angular difference under 20° at any step. The final block pose alone cannot determine success.

![Post hoc analysis of tasks by block motion required](figures/goals.png)

**Exploratory task breakdown.** Six goals kept the block pose exactly fixed while the pusher target moved 114–337 px. These explain every zero-error block result, including failures. On the 44 changed block goals, E solved 36/440 versus 23/440. On the 32 goals where initial block translation or angle alone exceeded or equaled the task tolerance, E solved 30/320 versus 20/320, with 12.90 px [3.24, 22.49] and .115 rad [.017, .217] less final error. Success gain was 3.13 points [−3.13, 9.38] on these goals. These overlapping slices help interpret the outcome and have no role in selection.

[Trial records](planner.csv) · [Raw audit](cem_audit.csv) · [Task intervals](conditional.csv) · [Crossed intervals](crossed.csv) · [Goal movement](goals.csv) · [Goal subsets](goal_subsets.csv)

## 6. Final decision and paper claim

| Frozen criterion for E versus A | Observation | Result |
|---|---|---|
| Pusher gain ≥ .05, at least 7 wins and lower bound > 0 | .089, 5 wins, −.119 lower | **Fail** |
| Block mean, median and worst omitted-seed mean ≥ −.05 | .046, −.031, −.021 | Pass |
| Block XY R² gain ≥ −.05 | .029 | Pass |
| Orientation R² gain ≥ −.05 | .119 | Pass |
| Assignment gain > 0 | +9.53 points | Pass |
| CEM gain ≥ −5 points | +3.20 points | Pass |
| Separate M versus L pusher and balance conditions | .175, 7 wins, .0057 lower, maximum imbalance .0074 | Pass |

The [earlier PushT study](../gate2a3/RESULTS.md) found a .463 pusher gain in 10/10 pairs and a 12.8-point CEM improvement, with a narrow miss on block protection. The fresh confirmation shows smaller, less consistent pusher and planning gains. Both the training starts and evaluation examples changed. The studies are neither paired with one another nor pooled.

**Recommended paper wording.** In this one-pass PushT setting, early H1 PEIRA with SVReg reduced observed selective pusher-loss events, improved discrimination of alternative actions and reduced final block pose error. Forward lag one also improved controlled pusher readout relative to lag two on matched motion magnitudes. The label-free treatment did not consistently preserve independent movement across seeds. Selective loss of block information was absent under the validation definition, so recovery of an already lost object remains untested here.

**Stop here.** Close PushT with both findings. Do not promote a diagnostic arm, retune the cutoffs or begin Cube. These data support a narrower prevention result. They provide no visual evidence of post-collapse rescue, a strict-saddle mechanism, an advantage from combining horizons or universal performance gains.
