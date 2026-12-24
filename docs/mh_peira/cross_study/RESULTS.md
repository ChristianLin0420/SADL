# Predictive alignment helps some factors while changing geometry

**Research review · 17 December 2026 · Steps 1–3**

**The strongest visual result is delayed acquisition of accessible cube information.** Late H1 increased time-adjusted height readout in 10 of 12 seeds. All ten also lost joint-distance fidelity. Seven seeds improved both independent motion tests. Only three reached the sustained height threshold. Those are three different definitions of progress, and the same model need not satisfy all three.

**Recommendation.** Keep the synthetic recovery claim, present PushT as a boundary case and report the original Cube acquisition result alongside its timing limitation. Do not select models by negative energy. One controlled comparison is worth considering if the paper will attribute the effect to correct trajectory correspondence. It has not been run.

[Methods and data dictionary](METHODS.md) · [Claim table](claims.csv) · [Per-seed effects](paired.csv) · [Paper outline](OUTLINE.md)

## 1. What problem did each study actually identify?

The motivating hypothesis is that a predictive model can represent an easy, controllable factor well while neglecting a persistent object. Four observations would carry different weight. A factor may never become readable. A previously readable factor may drop out. A treatment may prevent such a drop. A treatment given after a drop may restore readability beyond untreated continuation. The evidence below separates those histories and uses the original study rules.

| Study and status | Matched comparison | Interpretation |
|---|---|---|
| Synthetic · prespecified H1 rescue replication | +.4294 object R² [.3531, .5084]. Both factors readable at final test for 68/68 H1 versus 25/68 SVReg | Recovery conditional on validation selection. Natural recovery occurred. |
| Synthetic · primary MH superiority | MH−H1 object R² +.0000035. Both confirmed by update 200 at the available logging resolution | No practical MH advantage here. Both endpoints were near ceiling. |
| PushT · final reliability criterion failed | Early H1 pusher displacement gain +.089 [−.119, .303], 5/10 favorable. Four versus zero validation pusher losses | Limited prevention evidence for the pusher. No selective block loss. |
| Cube · primary acquisition criterion passed | Early H1 first-half height R² +.1385 [.0728, .2018], 11/12 favorable | Improved readout of the overall trajectory. Raw height is strongly confounded with phase. |
| Cube · secondary late intervention | Late H1 final height +.155 [.100, .209]. All baseline parents missed sustained height at midpoint | Delayed acquisition after a common checkpoint. No baseline post-loss rescue was tested. |

These are the original estimates. New retrospective estimates below use a common analysis seed, preserve study units and never pool training seeds across studies. Z denotes the learned projection and CLS the encoder token. R² measures accessibility to a fitted decoder. A poor readout cannot establish that all traces of a factor disappeared.

![Three matched factor histories](figures/01_histories.png)

**Synthetic.** We recomputed eligibility for 400 candidates. The 68 selected donors had object R² ≥ .70 initially and < .70 with arm R² ≥ .70 at both final validation logs. All matched restarts used the selected parameters and optimizer state. At intervention only 62 also had a test deficit. Among these 62, final joint readability was 20/62 for continued SVReg and 62/62 for each PEIRA arm. This test-defined subset is descriptive. The primary bank remains 68. Both PEIRA arms recovered on validation in 68/68 versus 33/68 for SVReg. These are not 68 independent demonstrations of test-confirmed loss.

**PushT.** We give the last ten-seed study priority over earlier positive rounds. Every model acquired both positions. SVReg pusher losses occurred in 4200, 4202, 4203 and 4204. The first recovered and the last progressed to broad failure. Early H1 had no selective losses. Earlier late-intervention work found no recovery in five pusher-loss cases. There is no basis to infer block rescue. Lag one beat lag two by .175 [.006, .322] on the matched displacement comparison, but the match covered only 26.95% of candidate pairs and used state labels for diagnostic pairing.

**Cube.** None of the 12 SVReg seeds sustained projected height, even though the final free XY score averaged .806 and gripper XYZ averaged .975. Of the seven Early H1 acquisitions, three were subsequently lost. Late H1 acquired height in three seeds and adapted Slow SVReg in nine. No recovered baseline seed could have entered a prior-loss cohort. Height is a specific vulnerable coordinate, not interchangeable with the entire object.

## 2. Does alignment restore missing directions?

We can answer the spectral part directly for the synthetic experiment. The saved lagged matrices use uncentered, symmetrized cross-moments. Alignment averages the cosine between each cross-moment eigenvector and its image under the associated second-moment matrix. This checks compatibility of directions. It does not label a direction as “object.”

| At test | Smallest eigenvalue at lags 1 / 2 / 4 / 8 | Alignment at lags 1 / 8 | Effective rank | Arm-distance ρ |
|---|---|---|---:|---:|
| SVReg | .095 / .092 / .083 / .061 | .867 / .765 | 2.812 | .905 |
| H1 + SVReg | .944 / .897 / .794 / .579 | .999 / .974 | 3.666 | .722 |
| MH + SVReg | .944 / .896 / .793 / .577 | .999 / .975 | 3.667 | .719 |

![Lagged cross-moment spectra](figures/02_synthetic_spectrum.png)

The donor's smallest lag-one eigenvalue averaged about .0001. H1 lifted the weak direction at all four measured lags even though training used only one. Within SVReg continuations, the smallest lag-one eigenvalue tracked object R² (Spearman .787). Across H1 minus SVReg differences, that correlation fell to .124. Spectral restoration and readable object recovery co-occurred. The size of the former is a poor calibration of the latter.

**PushT has a useful within-run comparison.** The original [validation logs](pusht_lag1.csv) contain lag-one spectra, omitted from the compact curves. We checked all 40 file hashes and the scores at 840 snapshots. At 50%, mean alignment was .672 Early versus .139 SVReg. After H1 withdrawal it fell to .383 versus .137 at the endpoint. The final paired difference was +.246 [.170, .310], positive in 9/10. Independent pusher displacement improved in only 5/10. Moment alignment can move even when independent control of a factor is unreliable. The mean cosine gives each direction equal weight, including weak modes whose directions can be unstable.

![PushT moment alignment and separate Cube covariance concentration](figures/10_modes.png)

For both visual tasks we have direct H1 values, effective rank, excitation and transmission. The archived Cube covariance spectra also let us independently reconstruct effective rank at all 96 endpoint sites. Under SVReg the first four projected components accounted for **96.3%** of variance. Under early H1 they accounted for **82.6%**, under late H1 **58.9%**, and under Slow **99.8%**. Slow still retained both factors in the most runs. Filling more dimensions is not necessary for a high raw readout in this setting.

| Final means | Rank | Excitation | Transmission | Joint-distance ρ | Fraction of steps clipped |
|---|---:|---:|---:|---:|---:|
| PushT SVReg | 3.50 | .0085 | .077 | .629 | .775 |
| PushT Early H1 | 5.66 | .0361 | .253 | .758 | .367 |
| Cube SVReg | 3.38 | .0222 | .086 | .724 | .181 |
| Cube Early H1 | 6.01 | .0284 | .204 | .569 | .517 |
| Cube Late H1 | 9.92 | .0311 | .260 | .565 | .248 on the suffix |
| Cube Slow | 2.69 | .0216 | .065 | .845 | .223 |

PushT and Cube use different physical distance definitions. The directions of the within-task changes are informative. Differences in raw levels across tasks have no common scale. Synthetic arm-only distance is a third measure.

[Per-donor eigenvalues and alignment](lagged_spectra.csv) · [Endpoint variance concentration](concentration.csv) · [Replay proposal and limits](METHODS.md)

## 3. Can energy identify a good model without labels?

**No reliable general selection rule emerged.** All energy associations below use the negative of the directly evaluated H1 energy, so a positive value means lower energy tracks higher readout. These are separate questions about training, final states and the effect of changing the objective.

| Negative H1 energy vs vulnerable readout | Median within-run ρ | Median adjacent-change ρ | Final Pearson r | Final Spearman ρ [95%] |
|---|---:|---:|---:|---:|
| PushT SVReg · pusher | −.380 | −.159 | −.333 | −.055 [−.792, .799] |
| PushT Early · pusher | .336 | .181 | .495 | .539 [−.245, .963] |
| Cube SVReg · height | −.216 | .108 | −.460 | −.476 [−.885, .161] |
| Cube Early · height | −.231 | −.095 | .567 | .713 [.215, .848] |
| Cube Late · height | .459 | .097 | .773 | .916 [.666, 1.000] |
| Cube Slow · height | .212 | .181 | −.912 | −.818 [−1.000, −.340] |

![Within-run versus endpoint correlations](figures/03_energy.png)

A strong final-model correlation can disappear within a run. For Cube Late H1, using only the portion from the shared midpoint yields median ρ .582 for levels and .176 for adjacent changes. In PushT Early H1, the median level correlation for block position is .342 and the change correlation is .156. Change scores reduce the influence of common trends but introduce noise. Nothing here establishes a prospective checkpoint-selection rule.

**Paired intervention effects.** For every seed, subtract SVReg from the treatment on each measure, then correlate those changes across seeds. Improvements in negative energy correlated with improved independent pusher motion at .358 for PushT Early H1, and with improved independent cube motion at .413 and .490 for Cube Early and Late. The corresponding correlations with planning gains were .226, −.145 and −.021, using movement goals for Cube. These small cohorts do not distinguish many of these coefficients from zero.

![Paired changes in capacity, content, geometry and planning](figures/04_paired.png)

A particularly revealing contrast is late H1 versus SVReg on Cube. Rank gain tracked extra residual readout beyond time and arm (ρ .930 [.685, 1.000]) and tracked worse joint geometry (ρ −.881 [−.979, −.603]). Its association with controlled cube displacement gain was only .217. This is exploratory and uses the same 12 seeds. It does not imply that rank caused either change.

## 4. What survives the Cube clock?

The probe-fit time template explains 96.91% of test height variance, leaving 3.09% for deviations from the expert schedule. It also reaches contact ROC AUC .999. The model itself receives no clock in this readout. A frame can still reveal the phase. We therefore ask how much a linear probe explains when the probe-fit mean at each time is removed from both the target and its inputs.

| Cube endpoint | Raw height R² | Residual fraction | Added beyond time and arm | Conditional RMSE, mm | Free XY R² |
|---|---:|---:|---:|---:|---:|
| SVReg | .445 | .318 | .0126 | 10.258 | .806 |
| Early H1 | .555 | .241 | .0209 | 10.173 | .826 |
| Late H1 | .599 | .391 | .0307 | 10.075 | .844 |
| Slow SVReg | .668 | .118 | .0167 | 10.217 | .893 |

Both residual columns divide by variance remaining after time alone. The third column of scores measures how much the representation adds to gripper XYZ, aperture and past actions in that residual space. The last error column uses the full conditional probe. Time alone gave 14.29 mm RMSE. Time plus arm controls gave 10.38 mm.

![Raw and residual height changes](figures/05_clock.png)

**Early H1.** The first-half raw advantage of +.139 coexisted with **−.054 [−.093, −.018]** in residual readout. Both signs survived every single-seed omission. At completion, 9/12 seeds gained raw height but only five gained both raw and residual height. The first-half increment beyond timing and arm changed by +.004 [−.002, .011]. The data support faster readout of the main lift pattern. Timing is a plausible explanation for part of it, without establishing the model's internal strategy.

**Late H1.** Relative to continuation from exactly the same baseline midpoint, the final residual gain was **+.073 [.043, .100]** and the increment over the arm controls was **+.0181 [.0094, .0278]**. Ten of twelve seeds gained both raw and residual height. The latter .0181 fraction amounts to only about .00056 of total test height variance. The conditional probe reduced RMSE against SVReg by **.183 mm [.095, .283]** on average. This is an incremental difference between two probes with privileged control variables, not a robot positioning accuracy or an improvement in terminal planning error.

**Slow SVReg.** The adaptation recorded the strongest raw height, free XY and independent cube motion. Eight seeds improved raw height while losing time-residual readout versus SVReg. Strong low-dimensional organization around a common trajectory can coexist with weak access to differences at the same time. The adaptation also changes the predictor, so this is a contextual comparison.

## 5. Do the gains survive physical interventions and sensitivity checks?

The controlled paths move one body while the other stays fixed. Error is the norm of decoded displacement error divided by the norm of true displacement from the first pose. Predicting no motion gives 1. The next table reports **baseline error minus treatment error**. Positive means improvement.

| Contrast | First factor | Second factor | Both improve | Change in joint ρ |
|---|---:|---:|---:|---:|
| PushT Early vs SVReg | Pusher +.089 | Block +.046 | 3/10 | +.129 |
| Cube Early vs SVReg | Cube +.048 | Gripper −.109 | 2/12 | −.155 |
| Cube Late vs SVReg | Cube +.066 | Gripper +.042 | 7/12 | −.159 |
| Cube Slow vs SVReg | Cube +.313 | Gripper −.166 | 1/12 | +.120 |

![Independent route gains and distance fidelity](figures/06_tradeoff.png)

**A more specific claim survives.** In Cube, late H1 improved free XY in 12/12 seeds and fixed-arm cube displacement in 11/12. The latter gain was .066 [.040, .090]. Fixed-cube gripper gain was .042 [.005, .082]. Only five seeds simultaneously improved both routes and incremental residual height beyond arm controls. The distinction matters when translating a mean effect into reliability for an individual model.

Ten late seeds gained time-residual height while losing joint-distance fidelity. The average cube path also became 35% rougher in the earlier controlled-route audit. Pre-contact trajectory jaggedness remains undefined because there were no trajectories with the required 20 pre-contact observations. The route result cannot substitute for it.

**Height versus tabletop motion.** Among 34,230 matched test queries with mean gripper difference .62 cm and height difference 13.90 cm, the normalized height-difference errors were .888 for SVReg, .679 Early, .695 Late and .491 Slow. The cross-episode matches can still differ in timing, appearance, arm configuration and phase. The simulator isolates tabletop XY. Neither test establishes a causal vertical response with everything else fixed.

**PushT.** Early H1 improved pusher readout at Z (.704 to .835), at CLS (.714 to .849) and under the nonlinear projected probe (.603 to .774). Independent motion improved in only five pairs at Z and six at CLS. Seven pairs worsened on block displacement despite the favorable mean. Omission of seed 4204 takes the block motion gain to −.021. The last study remains a failed reliability test.

### Decoder, omission and optimization checks

| Cube change vs SVReg | Early | Late |
|---|---:|---:|
| Height at projection, ridge .001 / 1 / 100 | +.007 / +.111 / +.160 | +.050 / +.155 / +.240 |
| Height at encoder CLS, ridge 1 | −.017 | +.079 |
| Nonlinear RBF height, projection / CLS | +.097 / +.095 | +.246 / +.146 |
| Leave-one-out mean range, residual fraction | −.108 to −.056 | +.066 to +.082 |
| Leave-one-out mean range, fixed-arm cube gain | +.038 to +.067 | +.059 to +.074 |
| Leave-one-out mean range, joint-distance ρ | −.193 to −.123 | −.197 to −.150 |

![Probe sensitivity and leave-one-out ranges](figures/07_sensitivity.png)

The raw early endpoint effect nearly vanishes at weak ridge and changes sign at CLS. Late improvements are more consistent across the measured probes. Neither the maximum nor minimum penalty was selected for reporting. The raw first-half early effect remained between +.124 and +.159 regardless of which seed was omitted.

**Clipping.** There were 42 Early and 8 baseline updates with pre-clip norms above 1,000, with a maximum of 2.38×10⁸ in 4301 Early. Omitting that pair alone gives +.142 first-half raw R² and −.062 endpoint residual fraction. Removing every pair with any such step leaves just six Early pairs, with +.165 and −.075 respectively. The analogous ten late pairs give +.091 residual fraction and +.070 independent cube gain. These post-treatment exclusions are sensitivity checks only. All primary estimates retain every run. Late clipping statistics cover only the trained suffix. Its shared baseline prefix can contain earlier spikes.

Both treatments used 2,531 active updates, yet early H1 had 1.0314 summed active learning rate versus .2341 late. Early H1 was withdrawn at midpoint and late H1 was active through the final update. Different exposure, starting representations and withdrawal prevent a clean causal conclusion about optimal timing.

### All six qualifying case histories

![Every late acquisition and early loss](figures/08_cases.png)

| Seed and condition | Acquisition confirmed | Loss confirmed | Midpoint → final height R² | Final CLS / projected RBF |
|---|---:|---:|---:|---:|
| 4300 Late | 80% | — | .570 → .758 | .762 / .679 |
| 4305 Late | 80% | — | .521 → .750 | .731 / .696 |
| 4308 Late | 60% | — | .602 → .922 | .854 / .940 |
| 4300 Early | 15% | 65% | .934 → .312 | .271 / .273 |
| 4303 Early | 15% | 25% | .430 → .501 | .411 / .320 |
| 4309 Early | 10% | 25% | .535 → .463 | .412 / .338 |

Two Early losses occurred while H1 remained active. Only 4300 lost height after withdrawal. All three ended with strong gripper readout. Two Late cases narrowly missed .70 with the projected RBF decoder despite crossing it at linear projection and CLS. Seed 4300 Late began from the SVReg midpoint. It was never a rescue attempt on the 4300 Early trajectory.

[Joint sign counts](joint_signs.csv) · [Physical scale](physical_scale.csv) · [Cases](cases.csv) · [Clipping checks](clipping_sensitivity.csv)

## 6. What reached downstream control?

All 4,400 recorded trials enter their respective all-goal tables. No new simulator trials were run. These are first-hit rates under the previous fixed CEM protocols. Parentheses give the crossed 95% interval for the change versus SVReg in percentage points.

| Task and goals | SVReg | Early H1 | Late H1 |
|---|---:|---:|---:|
| PushT · 50 | 25/500 | 41/500, +3.2 (−1.6, +8.0) | Not in final experiment |
| Cube · 50 | 262/600 | 275/600, +2.2 (−3.2, +7.5) | 277/600, +2.5 (−2.7, +8.0) |
| Cube · 35 requiring movement | 82/420 | 97/420, +3.6 (−3.8, +11.0) | 97/420, +3.6 (−3.8, +11.4) |
| Cube · 18 requiring lift | 6/216 | 9/216, +1.4 (−3.7, +6.5) | 9/216, +1.4 (−1.8, +6.0) |

![Paired task success and energy correlations](figures/09_planning.png)

PushT final block position error improved in every pair, averaging 10.64 px lower [6.73, 14.85]. This is useful evidence about terminal proximity, even though threshold success remains uncertain. Fifteen Cube goals already started within tolerance. The movement subset is more relevant to manipulation. The 18 lift goals are nested inside it. Among 216 lift attempts per method, the absolute difference was three additional hits. Many resamples have constant outcomes, particularly for Slow (one lift success). Correlation intervals for such rare outcomes are conditional on nonconstant draws and should not guide model selection.

## 7. Paper decision before any further training

**What the paper can say now.** H1 predictive alignment improved recovery in a controlled linear system, changed which factors were accessible in visual JEPA representations, and improved delayed object learning in a shared-checkpoint Cube comparison. More accessible content sometimes came with less faithful physical distances. Strong raw scores could coincide with weak within-phase coding. The final PushT reliability criterion failed.

**What remains open.** These experiments have not identified a causal arm monopoly, shown rescue of previously lost visual object information, established a strict saddle for the combined objective, justified visual MH superiority, or demonstrated a reliable success-rate gain. The original four-task study and full ablation grid remain incomplete. The current H1 results do not adjudicate every possible multi-horizon quality measure.

**Decision for review.** The acquisition and geometry paper can proceed using these results. If the paper will claim that correct episode-specific temporal correspondence explains the gain, the proposed time-matched cross-episode control is worth running once. It asks a different question from removing time in a probe. It changes the auxiliary training pairs while preserving the common schedule. Changing future identity also changes motion size, so a positive result would still require balance checks and a comparison against ordinary continuation. Such a comparison cannot establish visual rescue or prove arm competition. No new continuation, pair reassignment, spectral inference or benchmark was started.

[Paper outline](OUTLINE.md) · [Audit and methods](METHODS.md) · [Estimates](effects.csv) · [Endpoint correlations](correlations.csv) · [Trajectories](trajectory_summary.csv) · [Planning intervals](planning.csv)

## 8. Explore the endpoint associations

The offline HTML table lets you filter all 652 correlations by environment, method, difference and measurement. Each association uses one endpoint or difference per seed. Correlation intervals here condition on the recorded tasks. Use [planning.csv](planning.csv) for the crossed intervals. Method and target names are defined in the [dictionary](METHODS.md).
