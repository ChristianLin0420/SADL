# Gate 2A.2 · Does early temporal pairing preserve controllable motion?

**PushT • 14 December 2026 • Ten new training seeds • Completed**

**The prespecified screen passed.** Pusher motion was easier to decode after early H1 in all ten seeds versus SVReg, nine versus the shuffled control and all ten versus late H1. Correct action assignment improved in every seed versus SVReg. The planning gain was smaller and less consistent. The main qualification is block motion. Eight seeds had worse block translation error with early H1 even though mean error improved. Keep Cube on hold for review.

**Paper claim supported here.** In this one-pass, action-conditioned PushT model, applying H1 PEIRA with correct pairs during early training reduced selective insensitivity to independent pusher motion. The intervention also improved action discrimination. We cannot conclude that it restores object information after collapse or transfers to a second task. No direct SADL, published JEPA baseline or multi-horizon comparison was run in this replication.

[Approved design](../PushT-replication-proposal.md) · [Pilot and motivation](../pusht_evidence/RESULTS.md) · [Reproduction and audit](REPRODUCE.md) · [All seed results](endpoints.csv) · [Decision record](decision.json)

## 1. What changed on independent motion?

Each scene contains 41 distinct images with one body moving and the other fixed. The primary endpoint is projected pusher displacement error relative to predicting no change. For each route we divide the norm of all readout errors in displacement from the first pose by the norm of the true displacements. We average the 24 route ratios within each seed. Lower is better, and 1 is the zero-motion reference. A constant representation scores 1.

| Schedule | Pusher error ↓ | Block error ↓ | Pusher R² | Block R² | Orientation R² | Simulator assignment | CEM success |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · SVReg | .954 | .371 | .592 | .812 | .078 | 70.9% | 19/500 |
| E · Early H1 | .499 | .350 | .906 | .901 | .154 | 93.0% | 62/500 |
| S · Shuffled early | .966 | .689 | .592 | .725 | .068 | 67.0% | 19/500 |
| B · Late H1 | .958 | .336 | .603 | .831 | .124 | 71.4% | 23/500 |
| C · Continuous H1 | .666 | .326 | .821 | .909 | .269 | 86.5% | 42/500 |

R² is averaged over the two position coordinates or sine and cosine of orientation. All scores use shared validation-selected readouts. Evaluation covered 512 fresh test episodes, 128 simulator forks and 50 separate planning tasks per seed. [Means](means.csv) · [Route-level data](routes.csv)

![Independent translation effects by seed](figures/primary.png)

| Reduction in pusher error with E | Mean | Paired 95% interval | Median | Improved seeds | Leave-one-out means |
|---|---:|---:|---:|---:|---:|
| A minus E | .455 | [.276, .626] | .550 | 10/10 | .415–.506 |
| S minus E | .467 | [.278, .649] | .565 | 9/10 | .425–.519 |
| B minus E | .459 | [.289, .621] | .556 | 10/10 | .419–.507 |
| C minus E, secondary | .167 | [.023, .307] | .188 | 8/10 | .127–.218 |

The A and S comparisons both exceeded the required mean reduction of .05, seven positive seeds and a lower interval bound above zero. B cleared the same timing screen. We used 10,000 paired training-seed bootstrap draws and show the individual effects. The scenes are a fixed grid. Confidence intervals summarize variation over the ten seeds conditional on this split and grid. They are descriptive, with no multiple-comparison adjustment. [Contrasts](comparisons.csv) · [Seed effects and leave-one-out means](paired_seeds.csv)

## 2. Timing, pairing and selective failure

Early and shuffled H1 ran on the first 2,509 of 5,017 steps. Late H1 ran on the last 2,509. The control and late paths inherited the same step-2,508 checkpoint including normalization, optimizer and random state. Continuous H1 had a longer EMA schedule. The early versus late contrast includes differences in learning rate, model state and samples at exposure. It establishes a schedule-specific effect.

Shuffling changed only the H1 pairing. At each lag-one time index it assigned the future view of a different episode, preserving the two marginal sample sets and leaving the action-conditioned prediction loss unchanged. Development tests confirmed the self-moments and gradient routing. The median monitored weighted auxiliary gradient norm was .00108 for E and .00099 for S. The corresponding median unweighted auxiliary-to-base gradient ratios were 196 and 129. Equal coefficients do not equalize gradient magnitudes. Shuffling breaks both temporal continuity and scene identity. It cannot isolate temporal order from scene matching. [Gradient logs](gradients.csv)

![Training trajectories with the shared midpoint](figures/curves.png)

All ten A paths acquired pusher readability on validation. Seven later met the selective-loss rule, versus one E path, which recovered. Validation events require two successive checks with the relevant factor below .70 and the other readable, following two readable checks. The opposite direction matters too. E lost the block selectively in seed 4109. A sustained broad failure occurred in 4100, which remained in all estimates. The extreme 25% probe scores in that shared parent are shown explicitly.

At the intervention, five shared parents had already lost the pusher selectively. **Neither A nor B produced sustained recovery in any of those five.** Nine shared parents retained the block and one had broad failure. No checkpoint qualified for the planned selective block-rescue comparison. Early improvement is evidence about acquisition and retention. The prior synthetic rescue experiment remains a separate result. [Event histories](events.csv) · [All checkpoints](curves.csv)

## 3. Where information disappears

The baseline produced exactly identical projected outputs for all 41 pusher poses in 87 of 240 seed–scene pairs. These failures were concentrated in four trained models, including the broad failure. Late H1 left 57 flat routes and shuffled early left 46. E and C distinguished all 41 poses on every route. The encoder CLS counts agree with these flat-route totals. Location at the encoder is supported by the direct measurement before projection.

![Pusher motion response at encoder and projector](figures/scenes.png)

Exact distinctness alone is insufficient. In 4107, E distinguished every position yet normalized pusher error was .974, almost the no-motion reference. The encoder-level error averaged .925 under A and .463 under E. The paired reduction was .462 [.300, .611]. That improvement also appears before projection.

![Held-out natural readout and isolated motion](figures/readout.png)

**Block trade-off.** E improved mean projected block translation error by .020 [−.152, .223] versus A. The median change was a deterioration of .047. Only 4100 and 4106 improved. Removing 4100 in a leave-one-out diagnostic turns the mean into a .058 deterioration, exceeding the proposed .05 guardrail. This does not change the frozen all-seed decision. It limits any claim of reliable block preservation. The mean natural block-position R² gain was .088 [−.085, .330], and orientation gained .076 [−.009, .128].

![Within-seed gains and harms on separate factors](figures/tradeoffs.png)

**Seed 4109 deserves follow-up.** Early H1 achieved .910 projected pusher R² and 10/50 planning successes. Yet projected block R² was .554 versus .900 for A and .837 for C. E retained .891 block R² at the encoder. Raising the projected readout ridge from .001 to 100 increased E's block R² to .878 and reduced block translation error from .708 to .342. The original validation-selected estimate stays in the main table. Readout conditioning is a plausible contributor. The measurement alone cannot prove that the projector erased the block.

![Sensitivity to ridge strength](figures/ridge.png)

The primary pusher result survived the full prespecified ridge grid. E scored .499, .514 and .595 versus .954, .976 and .982 for A. For blocks, the magnitude and seed-level interpretation are more sensitive. [All coefficients](sensitivity.csv) · [Validation selection](ridges.json)

## 4. Does the predictor use actions?

The action test holds three observed latents and prior commands fixed and substitutes a five-command block from another test episode for the last command block. A preference win means a smaller error to the observed future with the true actions. The simulator check instead branches the restored state, renders both outcomes, and compares the correct and swapped assignments. Ties earn half credit. Mean recorded-versus-replayed position discrepancy was .86 simulator units over both bodies.

| Measurement | SVReg | Early H1 | Shuffled | Late H1 | Continuous |
|---|---:|---:|---:|---:|---:|
| True action preferred | 62.5% | 86.2% | 63.5% | 63.2% | 84.8% |
| Simulator assignment ties | 16.4% | 0% | 11.3% | 13.4% | 0% |
| Relative latent change RMSE ↓ | .888 | .519 | .901 | .914 | .740 |
| Latent change cosine | .347 | .730 | .274 | .315 | .510 |
| Mean CEM XY error ↓ | 44.72 | 28.35 | 46.93 | 44.85 | 39.72 |
| Mean CEM angular error, radians ↓ | .569 | .414 | .556 | .555 | .432 |

E gained 23.7 percentage points [14.7, 31.4] in action preference versus A and 22.1 [14.1, 30.1] in simulator assignment. Assignment improved in all ten seeds. The reduction in relative latent change RMSE was .369 [.289, .448]. A normalized value of 1 is the error of predicting zero latent difference. The cyclic foil can be implausible in a given scene. This is a controlled sensitivity test, with no guarantee of arbitrary action generalization.

Decoded pusher motion needs extra caution. Mean error was 560.2 for A and 28.5 for E versus 37.0 for holding position. A single A model scored 3,424.5, and group medians were 155.3 and 27.1. A probe trained on observed states can extrapolate poorly to predicted latents. Assignment and actual planning outcomes are stronger checks. [Per-episode measurements](actions.csv)

## 5. Downstream planning

![Predictor and planner outcomes](figures/planning.png)

Early H1 improved CEM success by **8.6 percentage points** over A [2.6, 15.6] using the same 50 tasks per seed. E won 56 paired trials that A missed and lost 13 that A solved. The remaining 431 tied. The seed-level gain was positive in seven seeds, tied in two and negative in one. The median gain was only 2 points. Leaving out any one seed left the mean gain between 6.4 and 9.8 points. Mean XY and angular errors fell in all ten seeds. E versus C gained 4.0 points [−1.6, 10.6], leaving their relative planning performance uncertain.

The 2,500 rollouts use a five-primitive replanning interval. Seed-level intervals are the main uncertainty estimate. A separate bootstrap resamples the 50 task IDs jointly across seeds. Its E−A success interval is [5.2, 12.4] points conditional on those models. These are different sources of uncertainty. The 500 trials per arm share trained weights and task identities. [Paired tasks](planner.csv) · [Conditional intervals](conditional.csv)

## 6. Interpretation and decision

![Representation-level diagnostics](figures/geometry.png)

- **[PEIRA](https://arxiv.org/html/2605.17671v2).** Direct held-out H1 energy was −29.97 for C and +27.28 for E. C had the lower energy while E decoded pusher motion more accurately. The original objective's theory does not establish a strict saddle for this combined visual loss. We observed an advantage of paired exposure during learning.
- **[SADL](https://arxiv.org/html/2611.21596v1).** Late H1 increased canonical transmission from .075 to .186, yet projected pusher translation error stayed near .96. C reached effective rank 39.3 versus 6.4 for E. Aggregate capacity alone does not identify which factor is readable. The release diagnostics use SNR 9 and transmission ridge .001. SADL's corrective loss and SIGReg are disabled.
- **[JEPA content and geometry](https://arxiv.org/html/2611.35007v1) and [LeWorldModel](https://arxiv.org/html/2603.19312v1).** E reduced average block jaggedness from 3.07 to 1.36, yet block translation error worsened in eight individual seeds. C had stronger orientation readout and lower mean block translation error than E. Smoothness, independent factor readout and action utility answer different questions. No causal mediation analysis links them here.

**Decision.** Early H1 met both primary comparisons, the timing criterion, simulator-assignment criterion and all four mean guardrails. The block guardrail is fragile. Before expanding, review 4109 and the eight paired block deteriorations. A focused follow-up would compare the current cross-episode shuffle with a nonadjacent within-episode control and measure block effects with a validation-frozen probe and an independent motion grid. Keep a fresh task as a separate transfer test. No Cube training or downloads were performed.
