# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

## PushT decision

**Stop this version before Cube.** The INTACT + SADL host acquired both factors on all three ordinary fits. No host met the sustained selective-loss rule. The proposed exposed CPA loss S reduced both final readouts and both native success rates. The strongest counterexample to using readout as a surrogate came from the compressed auxiliary J. It had the best block readout and worst public CEM performance.

[Design frozen before training](README.md) · [Proofs and counterexample](THEORY.md) · [Reference protocols](BASELINES.md) · [Related work](LITERATURE.md) · [Implementation and reproduction](../../../../experiments/cpa_reset/README.md) · [Run checks](run/receipts.csv)

## 1. How well does the baseline work?

The released INTACT + SADL checkpoints 3072–3074 scored 82, 82 and 87 on the 100 public seed-0 starts. Actor-disabled Pure CEM scored 81 for INTACT + SADL 3072, 81 for LeWM + SADL 3072 and 88 for imported LeWM. All six references used the same start and goal indices. The fresh host’s mean Direct result of 85.67% is comparable with the released models on this setup. The fresh hosts were trained on one GPU each with full batches and an episode split. Literature values have their own epoch counts, seeds and evaluation budgets. This is a within-setup comparison.

| One epoch, three matched seeds | Public Direct | Public CEM | Disjoint Direct | Disjoint CEM |
|---|---:|---:|---:|---:|
| INTACT + SADL host | **85.67** | **80.33** | **87.00** | **79.33** |
| Host + compressed J | 80.00 | 56.67 | 84.33 | 60.33 |
| Host + exposed forward only | 84.00 | 58.00 | 83.67 | 66.33 |
| Host + exposed CPA S | 80.00 | 64.00 | 82.00 | 57.00 |

Each cell averages three final fits with 100 common starts per fit. The public panel reuses 90 training episodes, six probe-fit episodes and four probe-evaluation episodes. The second panel uses 100 different episodes outside training and the public panel. It reuses the probe-evaluation pool and the split-aware evaluator estimates normalizers on training rows. Neither panel is a blind confirmation set. Within each column, planner, budget, start poses and goals match. Direct uses one previous action block. Pure CEM disables the actor and uses 300 candidates × 30 iterations per solve. The training data use the released action scaler across arms.

![Final controllers](run/controllers.png)

S minus host was −5.67 pp for public Direct and −16.33 pp for public CEM. Exploratory 95% paired bootstrap intervals were [−12.0, +0.67] and [−26.67, −7.0]. For disjoint Direct and CEM the differences were −5.0 [−12.67, +2.0] and −22.33 [−35.0, −9.67] pp. We resampled fit IDs and common episode IDs separately, preserving pairing, with 10,000 draws. Three fits give weak coverage for variability across training seeds. There was no confirmatory multiplicity correction. Public CEM improved by 7.33 pp over compressed J but that contrast reversed to −3.33 pp on the disjoint panel. Gains over a damaged control do not meet the advancement rule.

[All evaluations](run/native.csv) · [Binary outcomes](run/roots.csv) · [Wins and losses on common starts](run/paired.csv) · [Intervals](run/comparisons.csv)

## 2. Did the encoder lose an acquired factor?

| Final ordinary fit | Pusher R² | Block R² | Predicted block R² | Code effective rank |
|---|---:|---:|---:|---:|
| Host | .976 | .605 | .593 | 44.5 |
| J | .934 | .751 | .751 | 123.3 |
| Forward only | .891 | .344 | .368 | 57.1 |
| S | .877 | .396 | .399 | 68.9 |

Scores are held-out improvements in ridge prediction over the other body, episode phase and action history. Negative values are possible. Effective rank is the exponential entropy of the empirical covariance spectrum. All 934 probe-fit episodes are disjoint from the 935 scored episodes. The primary probe uses one window per episode. A frozen random-feature readout, shuffled controls, encoder and predicted states are in the tables. These tests measure access to information with specified predictors. Probe failure alone cannot establish irreversible loss.

![Learning curves](run/trajectories.png)

The host first completed two consecutive readings at or above .50 and above the shuffled code for the block at 20%, 60% and 40% of training across the three seeds. It never subsequently dropped by .15 for two consecutive logs. The pusher was already strong early. S never met the two-log block criterion under ordinary training. This is a failure of acquisition under that criterion. The host pattern is consistent with unequal learning speeds. J increased rank and block readability at a cost of .043 in pusher readout, beyond the .03 tolerance. Its planning deficit challenges rank and static probes as stand-alone objectives.

The reference itself was weak. At the original one-window budget the 512-component pixel dictionary had incremental R² of −.208 for the pusher and −.361 for the block. An exploratory eight-window check raised these to .534 and .316 on the same episode groups. The number of independent episodes did not grow. No reference was replaced after seeing these scores.

[Probe measurements](run/probes.csv) · [Acquisition and persistence](run/acquisition.csv) · [Group means](run/means.csv)

## 3. Could reversing the early order expose a hidden problem?

We interchanged two 565-batch blocks while matching binned poses, time and a distance proxy. The initial adjacent-error pairing barely changed the two error distributions. Before the order fits, we paired opposite quantiles within strata. For seed 9501 the mean command errors became .0775 and .2172. Both orders use the same examples. After 1,130 updates each fork shared weights, optimizer and RNG with its parent and received 4,522 identical suffix batches. This manipulation changes command predictability. It does not isolate one body's salience or guarantee actual contact.

| Exposure order | Host block → S | Host pusher → S | Direct change | CEM change |
|---|---:|---:|---:|---:|
| Predictable first | .593 → .428 | .977 → .944 | +2.00 pp | −7.33 pp |
| Less predictable first | .620 → .455 | .977 → .939 | −0.33 pp | −8.33 pp |

![Matched reversals](run/orders.png)

The direction of the small final host block difference was consistent across the three pairs, but neither path produced sustained loss. S lowered block R² in every reversed-order comparison against its host. The isolated +2 pp Direct change failed the companion CEM safeguard. We did not train an extra ranker, change the planner or select a different checkpoint.

## 4. What drove the failure?

**Gradient scale changed during training.** Calibration targeted a median auxiliary-to-host encoder gradient norm ratio of .10 across 64 discarded batches. On the diagnostic batches it rose from .103 to 1.62 for S, .103 to 5.35 for J and .109 to 1.58 for forward. Median S cosine with the host gradient ended at −.09. These are gradients before AdamW and clipping. They identify a plausible mechanism of interference. They do not establish that balancing the gradients would recover performance.

![Gradient audit](run/gradients.png)

**Most of the measured alignment came from the constant channel.** On three S fits and four common diagnostic batches per fit the average constant contribution was .000717, the action innovation contribution .0000844 and its shuffled counterpart .00000199. Actions contributed 10.5% of the sum. The median cosine between the full S gradient at the code and the constant-channel gradient was .893. A real association with actions survives, but the signal includes ordinary temporal persistence. These measurements were made after training. They are not a randomized ablation of individual training terms.

**An independent visual calibration challenges the theorem's premise.** In the reference dictionary we fit orthogonal probe axes in fixed order, pusher x and y followed by four block targets. This order itself favors the pusher if the factors correlate. On one training-only half, all eight pusher–block pairs gave negative diagonal strength differences from −.269 to −.054. On the other half, the smallest absolute derivative at zero was .022 over 40 pair/weight cells. Exact exclusion was not stationary in that projection test. Across 200 related nonzero-share cells, the diagonal sign prediction was right 80% of the time, tying an always-pusher rule. The full first-half derivative predicted 97.5%, and a time-block shift of action innovations also predicted 97.5%. These are dependent cells on two trajectory samples. There is no demonstrated action-specific prediction advantage. The calibration uses a two-axis restriction and does not prove a basin boundary in a learned visual network.

We also evaluated three equal-norm last-projector perturbation directions on the frozen host fits using probe-derived input axes. First derivatives were appreciable. The median pusher-to-block directional derivative of host loss was +.0258. Signed differences of the gradient field depend on perturbation scale and BF16 rounding. The goal stop gradient also makes a generic scalar Hessian interpretation unsafe. No equilibrium or neural strict-saddle result follows.

[Relative gradients](run/pressure.csv) · [Constant and action components](run/components.csv) · [Projection tests](run/rotation.csv) · [Local gradient field](run/directional.csv)

## 5. Does the model predict how an action changes the object?

We generated 128 new pairs with identical pusher start and goal within the pair, varying block translation or orientation. Each pose received the same 16 exogenous 25-step commands. All 4,096 real rollouts are shared across checkpoints. For endpoint code Y and prediction Ŷ define the action effect by subtracting the mean over the 16 commands within a pose. Compute interaction by subtracting those effects across paired poses. Report 1 minus total squared residual over total squared realized effect. Zero corresponds to predicting no variation. Latent scales differ between fitted models, so interpret this alongside success in the physical simulator.

| Ordinary fit | Action effect R² | Interaction R² | Selected success | Success using encoded realized endpoints |
|---|---:|---:|---:|---:|
| Host | .144 | .012 | 7.29% | 8.46% |
| J | .047 | −.043 | 9.24% | 10.68% |
| Forward | .011 | −.081 | 7.29% | 12.76% |
| S | .039 | −.066 | 7.29% | 10.42% |

![Action effects](run/effects.png)

This is a difficult, independent open-loop diagnostic. Uniform choice succeeded on 6.01% of rollouts. Selecting the command nearest the command mean scored 11.72%, and the oracle attained 41.02%. There were **zero** pairs in which both starts were solvable but the successful command sets were disjoint. The panel cannot demonstrate a benefit on those conflicts. Using the true encoded endpoint instead of prediction is an offline diagnostic. It still fell well short of the physical oracle. A planner can fail through proposal coverage, prediction error and misalignment of the goal distance with success. The panel does not separate causal shares of native failure. The public controller comparison is the primary test.

[Panel diagnostics and goal swap](run/intervention.csv) · [Per-scene outcomes](run/intervention_roots.csv)

## 6. What survives from the theory?

For a common diagonal family and rank-one rotation with object share p, let Δ be object minus incumbent strength and D the squared distance between channel response profiles. For the interpolated maximization objective,

    Fβ(p) = Gᵢ + Δp − (1−β)Dp(1−p).
    Fβ″(θ=0) = 2[Δ − (1−β)D],    p = sin² θ.

When 0 < Δ < D, compression can stabilize an inferior incumbent. Exposing a reference at one endpoint removes the quadratic barrier above β = 1 − Δ/D. Exactly zero remains stationary in the population. The proof assumes a common linear projector and standardized responses. A learned ViT with a fixed PCA reference, regularization and actor supervision can violate each assumption. The visual loss multiplier τ does not equal β. [Full conditions, proof and counterexamples](THEORY.md).

![Controlled dynamics](run/ground_truth.png)

The empirical sweep contains 13,200 trajectory summaries over 11 conditions, two optimization variants, 20 seed indices, five weights and six initial shares. They share draws within conditions. At Δ = .28 and D = 1 the predicted crossover is .72. From .01 initial share the empirical profiled optimizer reached .90 in 0/20 trials at β = 0, 7/20 at .75 and 20/20 at 1. The largest absolute difference between analytic and finite-difference starting derivatives in the profiled anchor was 1.57 × 10⁻⁶ or less. At β = 1 the mean final share was .9986. Rare contact, hidden history and camera noise reversed or erased the observable strength advantage. At β = 1 none of those variants recovered substantial object share from .01. The fixed-moment joint update is a tracking approximation. The separate fresh-sample experiment updates a bilinear predictor on independent stochastic minibatches.

In fresh-batch optimization with one channel S reached .999 object projection while arm projection fell to .001. With a spare channel both reached at least .9997. At full rank every method already represented both. The H1 entry here is a passive one-step ridge score on standardized synthetic variables, not a published planning score or a full visual PEIRA run. The controlled effect is real within its assumptions. It does not establish that PushT contains the same failure mode.

[Sweep summaries](run/sweep_summary.csv) · [Fresh-batch summaries](run/sgd_summary.csv) · [Raw controlled data](run/controlled.zip)

## 7. Reproducibility and boundaries

The two L20Y devices ran one full training batch each, with asynchronous simulator, calibration and probe workers. The remote audit validated 42 jobs, 183,132 updates, 17.91 summed device-hours inside training loops, 234 probe checkpoints and 102 evaluation panels of 100 starts each. The 10,200 episode executions reuse starts across models. Peak allocated training memory was about 52.43 GB per process. The first fit began at 16:11 on December 23 and the last evaluations and verification finished at 01:18 on December 24, server time. The training array used 5,652 updates per ordinary fit. Six 1,130-update prefixes and twenty-four 4,522-update continuations shared the early work. The order manipulation and mechanism probes use privileged states only for experimental design and measurement. All ordinary learning terms use images and actions. Cross-products retained their signs. The gradient checks covered direct and factorized score agreement, finite differences, precision, constant, duplicated, reversed, shuffled, rank-deficient and collapsed cases, and rejection of invalid episode grouping and window lengths.

A small replay under the released fast numerical settings failed the strict parameter comparison in six of 8,961,346 elements, maximum discrepancy 5.14 × 10⁻⁵. Deterministic PyTorch and CUBLAS settings reproduced all three auxiliary updates exactly on the diagnostic batch. We kept fast settings for every paired fit. There is no claim of bitwise determinism. The panel cost check first compared goal encodings made at different batch sizes. Matching the native goal batch restored agreement without relaxing tolerance. [Execution checks](run/audit.zip)

The proposal included further tests that remain outside the evidence here. We did not create a blind confirmation sample, train a full suite of extra published hosts and width controls, carry out a full neural Hessian or a matched signed optimizer perturbation trial, reset optimizer memory in an additional fork, measure first-hit curves or initial success on the native sidecars, or trace each internal CEM stage. No capped GPU results are substituted for those missing checks. The panel provides first-hit data for the open-loop commands only. The study does not rank PEIRA, INTACT, LeWM and SADL across different setups.

**Decision against expansion.** No sustained host loss, no .05 recovery beyond continuation, reduced incumbent quality and a large CEM penalty each undermine the proposed expansion. No Cube, additional visual tasks, benchmark record or submission claim is warranted. The result supports a narrower insight about the gap between static information and predictive use. Before another expensive training effort, require an independently demonstrated loss event and a model-independent action test that actually contains conflicting successful choices. A different loss or control system would require a new proposal and untouched data.
