# Gate 2A.3 · What does nearby motion buy on PushT?

**15 December 2026 · PushT only · Gate completed · Hold Cube.** Early H1 improved CEM success from 4.6% to 17.4% (+12.8 percentage points). Correct early pairs helped the model respond to pusher motion. The improvement survived both shuffled controls and appeared at the encoder and the projector. Block motion remains a qualification. Its projected error worsened in six seeds against SVReg, and the worst leave-one-out mean deterioration reached .05106 against a .05000 limit. The miss is small and the uncertainty is wide. Neither a robust block benefit nor robust harm follows from this sample.

**Claim for the paper.** In this one-pass PushT recipe, early H1 PEIRA with SVReg mitigated selective insensitivity to independent pusher motion and improved action discrimination. The control establishes a benefit over this particular within-clip permutation. It changes displacement size, contact timing and the mixture of forward and backward pairs. It cannot isolate the causal contribution of temporal proximity alone. The visual treatment starts before collapse. Rescue after collapse and an advantage from multiple horizons remain unproven here.

[Approved design](../Gate-2A3-proposal.md) · [Reproduction](REPRODUCE.md) · [Decision](decision.json) · [Endpoint data](endpoints.csv) · [Verification](verification.log)

## Closed-loop planning

**Early H1 solved 87 of 500 trials. SVReg solved 23 of 500.** The 12.8 percentage point improvement appeared in nine of ten seeds. Mean final position and angle errors fell in all ten seeds. Absolute success remains low at 17.4%. The strongest evidence for the paper is the agreement between controlled pusher motion, action discrimination and closed-loop outcomes.

![CEM successes by training seed and uncertainty for five paired comparisons](figures/planning.png)

| Method | Solved / 500 | Success | Block position ↓ (px) | Wrapped angle ↓ (rad) |
|---|---:|---:|---:|---:|
| A · SVReg | 23 | 4.6% | 44.47 | .519 |
| S · Cross episode | 17 | 3.4% | 43.75 | .522 |
| W · Within clip | 27 | 5.4% | 43.45 | .511 |
| C · Continuous | 50 | 10.0% | 36.22 | .419 |
| D · Taper | 75 | 15.0% | 28.43 | .393 |
| E · Early | 87 | 17.4% | 28.03 | .376 |

All methods used the same 50 episode and start-frame pairs, five primitive actions between replans, a 25-step goal offset and a 50-step budget. The cross-entropy method (CEM) used seed 42, a horizon of five action blocks, 300 candidates, 30 iterations and 30 elites. Success uses the evaluator's episode flags. The two errors measure final block pose relative to the target and are reported over every trial.

| Success difference in percentage points | Mean | 95% over seeds | 95% over tasks | 95% over both¹ |
|---|---:|---:|---:|---:|
| E − A | +12.8 | +7.2 to +18.4 | +8.4 to +17.4 | +5.2 to +21.2 |
| E − W | +12.0 | +7.6 to +16.4 | +7.4 to +16.8 | +5.4 to +19.8 |
| E − C | +7.4 | +3.8 to +10.6 | +3.2 to +11.8 | +1.2 to +14.2 |
| D − E | −2.4 | −6.8 to +1.6 | −6.0 to +1.0 | −9.0 to +4.4 |

¹ The seed and task intervals were specified in advance. The last column is an exploratory check that independently resamples both axes of the same paired 10 × 50 matrix. Every interval uses 10,000 draws. Ten models per arm share the same tasks and one planner seed. Treating 500 trials per arm as independent would understate dependence. Multiple comparisons are descriptive.

Against A, E alone solved 80 matched trials, A alone solved 16 and they agreed on 404. At the task level E had more successes on 29 tasks, fewer on two and the same count on 19. On seed 4106 E solved two tasks to A's three. The mean position reduction was 16.44 px (seed interval 12.20 to 20.03), and the mean angle reduction was .143 rad (.104 to .177). Thus the planning signal also appears on continuous metrics. The taper has no clear planning advantage over early H1.

[Every CEM trial](planner.csv) · [Raw record audit](cem_audit.csv) · [Seed comparisons](comparisons.csv) · [Task comparisons](conditional.csv) · [Joint resampling](crossed.csv)

## What was held fixed?

These are six matched recipes on the same action-conditioned predictor. A uses prediction plus SVReg. E adds correctly paired H1 for updates 1–2,509. S shuffles futures across episodes. W permutes the seven future frames inside each clip. C keeps H1 for all 5,017 updates. D reduces the weight smoothly over updates 1,506–3,513. The peak H1 weight is .003. S and W change only the auxiliary pairing. Forty trained models were reused and twenty trained afresh. All sixty models saw the same new evaluation tasks. Seeds 4100–4109 were reused, so this tests new episodes and interventions at familiar training seeds.

Each controlled route contains 41 distinct images. One body moves while the other stays fixed. The error is the norm of the displacement residuals from the first pose divided by the norm of the true displacements, averaged across 24 routes per factor. An error of 1 corresponds to predicting zero movement. H denotes the encoder CLS vector and Z the projection consumed by the world model.

| Method | Pusher error ↓ | Block error ↓ | Block R² | Orientation R² | True action | Simulator assignment |
|---|---:|---:|---:|---:|---:|---:|
| A · SVReg | .9565 | .3857 | .828 | .071 | 65.5% | 66.9% |
| S · Cross episode | .962 | .694 | .730 | .058 | 65.4% | 69.7% |
| W · Within clip | .9925 | .368 | .887 | .094 | 68.4% | 70.5% |
| C · Continuous | .656 | .344 | .933 | .378 | 85.9% | 87.7% |
| D · Taper | .543 | .334 | .940 | .277 | 87.2% | 90.9% |
| E · Early | .493 | .356 | .940 | .220 | 89.1% | 92.2% |

All entries use Z. Natural readouts fit 1,024 separate training clips and score 512 new clips. For action preference the predictor chooses between the true and swapped action using next-latent error. Assignment tests whether two predicted transitions match two rendered simulator outcomes from the same initial state, over 128 forks. Both award half credit for ties.

![Physical readout and independent displacement by method](figures/content.png)

## Paired decision rules

![All paired effects, motion trade-offs and leave-one-out comparisons](figures/effects.png)


Positive effects favor the first method. Intervals are percentile intervals for the paired mean over 10,000 draws of ten training seeds. They condition on the test tasks. Trials, routes and video frames are dependent observations.

| Error reduction | Mean | 95% interval | Median | Seeds improved | Worst leave-one-out |
|---|---:|---:|---:|---:|---:|
| E vs W · pusher | .499 | [.345, .645] | .523 | 10/10 | .463 |
| E vs A · pusher | .463 | [.287, .629] | .543 | 10/10 | .423 |
| E vs A · block | .029 | [−.153, .239] | −.038 | 4/10 | −.05106 |
| D vs E · block | .023 | [−.003, .049] | .025 | 7/10 | .015 |
| D vs E · pusher | −.0494 | [−.228, .132] | −.034 | 2/10 | −.119 |
| D vs A · block | .052 | [−.118, .244] | −.013 | 5/10 | −.021 |

**Locality passed.** W preserves both frame marginals and uses the same scenes. W had only four exactly constant projected pusher routes out of 240, compared with 80 for A and zero for E. Yet W's average motion error was close to 1. A model can change its output while conveying very little useful displacement. Simply counting nonconstant features misses this distinction.

**Block protection failed for E.** Seed 4100 had a broad A failure and a block improvement of about .753 with E. Omitting it flips the direction. Seed 4109 goes the other way with .302 error for A and .764 for E. The same comparison at CLS averages a .083 improvement, median .011, with an interval spanning zero. Aggregate positional R² looks healthy at both sites.

**Taper failed the selection rule.** D cleared the block test against A. Relative to E it cleared the seed-count condition and just met the pusher cost limit, but neither the mean nor the median block gain reached .05. D remains a useful diagnostic. Promoting it on these results would change the rule after seeing the outcomes.

## Where does the effect appear?

![Validation trajectories for position, energy and rank](figures/timing.png)

**Acquisition and retention.** All six methods reached the projected pusher criterion in all ten seeds, with a median confirmation time of 10% of training. The methods then diverged. A selective loss requires two consecutive validation snapshots below .7 R² after acquisition, while the other factor remains above the threshold. Recovery requires both above threshold twice. Snapshots are 5% apart. These events measure readout behavior, not a direct test of information erasure.

| Method | Pusher losses | Pusher recoveries | Block losses | Both factors weak at end |
|---|---:|---:|---:|---:|
| A | 7 | 1 | 0 | 1 |
| S | 8 | 1 | 0 | 4 |
| W | 9 | 1 | 0 | 1 |
| C | 4 | 2 | 0 | 0 |
| D | 2 | 0 | 1 | 0 |
| E | 1 | 1 | 1 | 0 |

This pattern supports reduced *loss after acquisition* as a more precise description of E's pusher benefit. The same procedure also flags a late block loss under both E and D. The archived curves lack intermediate model weights, so we cannot retroactively replay every controlled scene at every snapshot. [Curves](curves.csv) · [Event definitions and counts](events.csv)

![Controlled motion and validation examples for seeds 4100, 4107 and 4109](figures/cases.png)

**4100.** A's projected validation pusher and block R² ended at .028 and .064. The encoder's block R² was also .055. E’s projected block R² reached .929. This is a broad baseline failure. Keeping it in the primary estimate and publishing every leave-one-out result makes its influence visible.

**4107.** E’s pusher readout crossed below the criterion at 20% and recovered at 65%. It finished at .714 on validation, yet independent pusher error remained .959 against A’s .984. Clearing a threshold does not ensure accurate displacement.

**4109.** Both E and D registered selective block loss at 75% of training. For E, one episode accounted for 88.6% of validation block squared error at Z. Block R² was .206 at Z and .892 at H. Fresh test clips gave .934 at Z and .920 at H. In the controlled grid, block error was .764 at Z and .454 at H, versus .302 and .301 under A. This pattern implicates the probe and projection in part of the gap, with a residual deficit in the encoder readout. D still had .739 projected error. The 15 CEM successes for E and D on this seed show why planning cannot stand in for the controlled block test.

**4101.** The sole prespecified drop above .10 was D’s CLS orientation R², .121 versus .299 for A. At Z it instead increased to .122 from .081. The nonlinear CLS readout scored .186 for D and .177 for A. This warning depends on site and readout.

![Seed-level changes from encoder CLS to projection and sensitivity to probe regularization](figures/readout.png)

**Readout sensitivity.** With ridge .001, 1 and 100, projected block errors for E were .356, .304 and .196 versus .386, .321 and .317 for A. For 4109, E's .764 fell to .332 at ridge 100, still above A’s .266. E retained the aggregate pusher advantage at all three settings. On validation, projected E orientation R² moved from −.392 through −.212 to .189. We kept the original validation-selected position penalty of .001 and orientation penalties of 1 at H and 100 at Z. The stronger test-time ridge cannot replace the declared primary readout. [Original validation and development scenes](validation.csv) · [All test penalties](sensitivity.csv) · [Individual routes](routes.csv) · [All leave-one-out effects](paired_seeds.csv)

## What else changes with the intervention?

![Lag counts and observed displacements for the two shuffled controls and adjacent pairing](figures/lags.png)

W preserves the source and future lists separately. Their signed separations were −3, −2, +4 and +5 sampled intervals across 44,961,280 pairs. Each interval covers five primitive actions. On 51 monitored batches per seed, 63.5% of W pusher displacements reached at least 80 px compared with 10.6% of E. The distribution shift is large. We cannot attribute the full effect to adjacency or temporal direction. [Lag counts](lags.csv) · [Displacement bins](displacements.csv)

**Optimizer exposure.** E and W each used 2,509 active updates. D had 3,512 nonzero coefficients equivalent to 2,509 full weights. The sum of learning rate times auxiliary weight was .003067 for E and W and .003022 for D. The median weighted auxiliary-to-base latent gradient norm ratio was .588 for E, .518 for W and .447 for D on monitored active updates. Gradient clipping affected 27.3%, 38.1% and 22.3% of all updates, respectively, versus 80.7% for A. The recipes differ in realized optimization dynamics despite nominal matching. [Exposure](exposure.csv) · [Gradient records](gradients.csv)

## What the paper-inspired diagnostics add

![Rank, excitation, transmission, goal distance and inverse-action information](figures/geometry.png)


These analyses use our frozen models. The published training systems were not rerun. The extra probes are descriptive and do not select a checkpoint, readout or schedule.

| Method | Effective rank | Excitation | Transmission | Goal ρ | Pusher ρ with nearby blocks | Action ΔR² | Nonlinear pusher R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 3.42 | .007 | .076 | .626 | .214 | .113 | .575 |
| S | 3.76 | .003 | .115 | .391 | .214 | .060 | .568 |
| W | 3.92 | .003 | .126 | .613 | .228 | .110 | .626 |
| C | 39.79 | .078 | .567 | .512 | .416 | .319 | .832 |
| D | 7.71 | .045 | .357 | .773 | .500 | .338 | .860 |
| E | 6.20 | .045 | .279 | .7955 | .536 | .342 | .877 |

- [PEIRA, Appendix G.2](https://arxiv.org/html/2605.17671v2) compares the energy with downstream readout. We recomputed H1 energy on correct pairs for all arms. Continuous H1 had the most favorable mean energy (−30.44 versus +25.77 for E) and stronger orientation R², but weaker pusher motion and goal geometry. Energy alone would choose a different schedule.
- [SADL, Appendix I](https://arxiv.org/html/2611.21596v1) motivates measuring excitation at H separately from canonical transmission to Z. We measured both at SNR 9. Continuous training had the highest capacity measures. They do not identify which physical factor those directions carry. We did not measure the paper’s full demand deficit or train its supply regularizer.
- [Ren et al., The Content–Geometry Tradeoff](https://arxiv.org/html/2611.35007v1) motivates separating readout from distance structure. Goal ρ compares latent L2 and physical distance on 20,000 fixed cross-episode pairs. Wrapped block-angle differences count as 20 pixels per 20 degrees. The nearby-block column restricts to the lowest decile of block translation distances, so some block and angle variation remains. The controlled routes are the cleaner intervention.
- [LeWorldModel, Table 1](https://arxiv.org/html/2603.19312v1) uses linear and nonlinear physical probes. A fixed 512-center radial basis readout also favors E over W and A on pusher position. This reduces concern that a particular linear fit explains the entire effect. It does not certify information loss.
- [Toso et al., endpoint inverse dynamics](https://arxiv.org/abs/2610.07540) motivates predicting the five primitive commands from both endpoints. We compare a ridge readout against the starting frame alone. E gains .342 R² when the next frame is available versus .110 for W. Actions may correlate with pose in expert demonstrations. A probe cannot establish controllability, hence the separate simulator forks.
- [LpWM, Section 3](https://arxiv.org/html/2608.22764) varies predictor capacity. Our predictor is fixed, so its interaction with H1 remains open. A capacity sweep would answer a different question from the current pairing comparison.

**Training trajectories and planning.** Following the energy analysis, we also examined within-run rank correlations over the 21 validation snapshots. The median correlation of negative energy with pusher R² was .436 for E, .424 for C and −.575 for W. Under W its correlation with effective rank was still +.738. These snapshots share a time trend and are dependent observations. [Trajectory correlations](trajectory_correlations.csv)

Across the six methods within each training seed, the median Spearman correlation with planning success was .844 for simulator assignment, .826 for inverse-action gain, .692 for lower controlled pusher error, .317 for negative energy and .188 for lower controlled block error. These are exploratory summaries of six points per seed. Some seeds reverse the ordering, and several mechanisms change together. They suggest which diagnostics to monitor, without establishing mediation. [All rank correlations](associations.csv)

![True action, fork assignment, differential accuracy and planning outcomes](figures/control.png)

**Action magnitudes and path quality.** Relative fork RMSE divides the prediction-difference RMSE by that of predicting zero difference. It fell from .898 for A and .871 for W to .533 for E. In contrast, mean decoded single-transition pusher error was 27.78 px for E, 25.43 for D and 25.68 for C. A’s 557.15 px mean includes an extreme seed exceeding 3,400 px, with median seed error 155.24 px. This is an unbounded linear extrapolation from predicted latents. Zero displacement averages 37.41 px. Action ranking and calibrated magnitude are separate requirements. [Action rows](actions.csv)

E's projected pusher path jaggedness averaged 3.73 compared with 5.50 for A and 5.00 for W. Block jaggedness was 1.36 versus 3.03 and 1.99. This ratio compares the raw path length with that of a nine-pose moving average. Undefined values on flat paths are omitted, so compare the flat-route counts alongside these means. [Means and geometry](means.csv)

## Before transfer

Keep E as the primary research hypothesis. First use training and validation data to design a comparison that matches physical displacement distributions across temporal lags. Quantify common support and report discarded pairs. Make changes to the loss only in a newly declared experiment. Independently confirm block protection on fresh training seeds and new evaluation scenes before considering Cube. The existing pool has 198 eligible untouched episodes left, too few to repeat this exact split. Avoid silently recycling test data.
