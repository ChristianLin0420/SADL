# Cube action ranking and downstream control

[Protocol](PROTOCOL.md) · [Proofs and assumptions](THEORY.md) · [Reproduction and data](REPRODUCE.md)

## Research question

Late H1 improved the amount of cube-height information accessible to a probe after controlling for time, gripper state and recent commands. It also changed physical geometry in the latent space. In the previous Cube study, standard CEM solved 98/420 movement trials with late H1 and 82/420 with SVReg. The paired interval covered zero, and lift performance was weak. This study asks whether the learned score gives usable action rankings and whether directly scoring the cube component helps a planner. [Previous Cube results](../correspondence/PAPER.md#6-can-the-planner-use-the-improved-representation)

## 1. Fixed actions and fresh planning goals

We verified 60 trained checkpoints across the five Cube methods and twelve training seeds. Ranking uses identical simulator starts and action sequences for all models. The 24 score-selection goals came from validation episodes. Confirmation used 32 new planning goals, half lifts and half lower targets, from the earlier probe-test partition. The original 50 planning episodes were disjoint. The confirmation episodes already contributed to aggregate readout analysis, so independence concerns the planning goal evaluations.

Each start has 128 non-expert proposals drawn from three sources. Unit Gaussian actions approximate a broad first search iteration. Correlated block actions give coherent motion. Random training snippets supply a plausible action source without test labels. We simulated the same bounded raw commands that the model scored. The expert-inclusive reference adds the recorded expert sequence and seven perturbations. The standard environment step reproduced the checked headless physics path. The full-candidate cached rollout matched the production cost under equal batch shapes. An earlier development attempt compared different batch shapes, triggering a 0.06% discrepancy. We archived those incomplete validation scores and recomputed them before selecting a modified score.

![Coverage of the common proposals and expert replay by goal](figures/01_coverage.png)

## 2. Candidate coverage and ranking

Of 16 lift goals, the non-expert bank reached seven at any time during the 25 actions and just one at the terminal step. Of 16 lower targets, it reached 15 by either criterion. The best terminal proposal averaged 8.00 cm from the target on lifts and 0.76 cm on lower targets. Gaussian proposals reached zero lifts, coherent proposals reached four briefly, and training snippets reached seven, with one terminal hit. The supplied expert replay reached every goal. That verifies task reachability from these states and highlights the limited coverage of the fixed proposal mixture. It measures an open-loop bank before adaptive CEM.

Under the standard model score, late H1's mean terminal regret was 8.09 cm versus 9.26 cm for SVReg. The prespecified contrast was −1.165 cm [−2.295, +0.006], so its interval narrowly spans zero. Ten of twelve seeds favored H1 on mean regret. Against shuffled H1, late H1 improved Spearman by .0118 [.0047, .0187] while the regret difference was −.038 cm [−.969, .886]. This is the clearest example of rank and choice quality disagreeing.

| Encoder | Spearman ρ | Ordinary regret (cm) | Actual-image regret (cm) | Signed prediction contribution (cm) | Ordinary first hits |
|---|---:|---:|---:|---:|---:|
| SVReg | .222 | 9.26 | 7.71 | +1.54 | 94/384 |
| Early H1 | .197 | 8.35 | 7.63 | +.72 | 104/384 |
| Late H1 | .225 | 8.09 | 6.15 | +1.94 | 113/384 |
| Shuffled H1 | .213 | 8.13 | 7.57 | +.56 | 115/384 |
| Slow SVReg | .314 | 8.24 | 8.55 | −.31 | 108/384 |

At actual endpoints, late H1 did better than SVReg by −1.56 cm [−3.11, −.07] on the shared proposals. It also beat shuffled H1 by −1.42 cm [−2.65, −.41]. Relative to shuffled H1, replacing actual embeddings with predicted embeddings added +1.38 cm [.23, 2.74] to the regret difference. These are paired diagnostics on the existing predictors. The negative signed contribution for Slow illustrates why the terms cannot be read as fixed causal errors. Across all shared proposals, late H1 decoded simulated endpoints with a mean root-squared XYZ error of 9.40 cm per goal. Using predicted endpoints raised that to 12.69 cm. The retrospective squared-cost regret bound averaged .427 m² while the mean realized squared regret was .020 m². The bound verifies the algebra on this finite set and is too loose here to certify success.

The blend improved late H1's shared-bank Spearman by .0666 [.0428, .0919]. Regret fell by 1.35 cm [−3.03, +.01] and first hits changed by +1.04 percentage points [−6.25, 8.07]. The stronger ordering result therefore did not establish a stronger physical choice. On the expert-inclusive bank, the same blend **increased** late H1 regret by 1.67 cm [.77, 2.70] and reduced first hits by 10.94 points [−17.71, −4.95]. All five models selected a successful trajectory whenever they scored the actual endpoint images in that reference bank. The inclusion of the expert sequence explains why this last diagnostic offers a much easier choice.

![Physical ranking and regret for ordinary and actual-image scores](figures/02_ranking.png)

Readout quality, rank correlation and decision regret answer distinct questions. Under the current tasks, much of the ordinary latent planner's regret persists when the metric is given the true simulator endpoint image. The signed prediction contribution depends on the candidate distribution. Adding expert demonstrations strongly changes the distribution and puts an image close to the goal in the candidate set. Its oracle result is a reachability and instrumentation check. The original latent score can select suitable actions in that reference bank far more often than the modified one.

## 3. Validation and closed-loop control

We fitted ridge readouts from the existing disjoint probe-fit data. Validation selected the equal-weight blend of scaled latent distance and decoded cube distance. Mean regret across A and L was 6.46 cm for the blend, 6.58 cm for XYZ alone and 6.62 cm for the ordinary score. Positive-score medians on the validation bank fix arm-specific scales. The closed-loop comparison evaluates ordinary and blended scores for every A and L checkpoint on the identical 32 confirmation goals. Both use 160 candidates and eight CEM iterations with up to ten replans. This budget differs from the earlier 300-by-30 study. Only the trained readout uses privileged labels. The policy receives current and goal images.

| Encoder and score | All 384 | Lifts /192 | Lower targets /192 | Mean terminal error (cm) |
|---|---:|---:|---:|---:|
| SVReg, ordinary | 98 | 7 | 91 | 12.13 |
| SVReg, blend | 99 | 13 | 86 | 12.02 |
| Late H1, ordinary | 117 | 19 | 98 | 11.52 |
| Late H1, blend | 122 | 32 | 90 | 10.88 |

**Primary.** The blend improved late H1 success by **1.30 percentage points [−7.03, 10.42]**. It won 51 and lost 46 matched trials. Four seeds improved, four regressed and four tied. The rule required at least +5 points and a positive lower limit. Mean terminal error declined by .64 cm [−1.77, .35]. These results give no reliable overall benefit for the modified score.

**Direction matters.** Under late H1, the blend gained +6.77 points [−2.08, 16.67] on lifts and lost 4.17 points [−19.27, 11.98] on lower targets. Eight lift goals remained unsolved across both scores and all 12 late H1 seeds. On lifts, Late H1 with the blend had 2.01 cm smaller final 3D error than SVReg with the same score [−4.10, −.23]. The corresponding vertical gain was 1.94 cm [−4.09, −.11]. These are secondary contrasts. The gain in success was +9.90 points [0.00, 21.35] and the difference between the two encoders' responses to the score change was +3.65 points [−6.77, 14.06]. The comparison suggests a lift-specific use for the representation while leaving a specific H1-by-score interaction undetermined.

The audit reconstructed all 1,536 success flags, first-hit steps and endpoint errors from the trajectories. The matched jobs scored 17,259,520 candidates on physical GPU 0. An auxiliary worker timed out on one unfinished job. The main worker restarted that job in full, preserving the fixed settings and all completed files. The offline verifier reproduced the primary crossed interval and the fixed-bank argmins. All 41 selected regression tests passed. The separate regression test that requires physical GPU 1 was outside this run.

![Closed-loop success and error changes by goal direction](figures/03_control.png)

## 4. Implications for the paper

The findings connect the original object-information hypothesis to a specific planning failure. Late H1's actual-image metric chose physically better actions than SVReg's or the shuffled condition's metric on the common bank. Rollout predictions substantially reduced the advantage over shuffled H1. At the same time, the shared proposals offered almost no successful lift endpoints before adaptation. These observations support measuring reachability, encoded score quality and predictive error together. The ordinary closed-loop comparison favored late H1 by +4.95 points [−4.69, 14.58] on the new goals, directionally consistent with the earlier +3.81-point result on a different budget and task set. Their intervals both span zero. The exploratory lift-error improvements provide a concrete downstream result with the blend, while the prespecified success criterion failed.

For the paper, the synthetic restart remains the recovery evidence. The Cube result concerns accessible information and its use in control after non-acquisition. Correct temporal pairing did not satisfy the earlier mechanism rule. This experiment adds a qualified explanation for why better object readout need not lead to reliable control, and preserves the PushT pose improvement as the clearer downstream outcome.

The [finite-bank regret bound](THEORY.md) requires uniform calibration on the candidate set and says nothing about missing useful proposals. The same calibration need not hold after adapting an action distribution or rolling forward in closed loop. For the decoded score, prediction error, endpoint decoding error and goal decoding error enter the physical objective jointly. The study measures their realized ranking and decision effects. It adds no new evidence of a stationary point, a saddle escape or visual post-loss recovery.

[Per-goal candidate results](candidate_physics.csv) · [All ranking estimates](ranking_stats.csv) · [All control estimates](control_stats.csv) · [Raw model scores](scores.npz) · [Closed-loop trial records](control.csv)
