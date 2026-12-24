---
title: "When Does Readable Object State Improve Control in Latent World Models?"
date: "Research manuscript for review · 17 December 2026"
geometry: margin=0.9in
fontsize: 11pt
colorlinks: true
---

## Abstract

Latent world models can track the agent while leaving a task-relevant object coordinate hard to decode. We distinguish a factor becoming readable, recovering after measured loss, and guiding successful control. We give a local curvature condition for a missing independent direction under predictive alignment and an exact identity for a time-matched shuffle of the auxiliary targets. In 68 synthetic models selected for object loss on validation data, adding lag-one PEIRA to sliced variance regularization (SVReg) yielded joint arm and object readability in 68 models versus 25 with continued SVReg. Multiple lags gave no material additional gain. Early alignment improved final block pose in PushT and height readout in Cube. A time-only template explained 96.9% of Cube height variance, and time-matched shuffling retained much of the residual readout gain. With three sets of frozen Cube models, an image-routed planner using intact training demonstrations improved held-out lift success by 20.7–24.9 percentage points at a fixed CEM sampling budget. Late alignment did not increase the response to this planner. The independent replay agreed on lower-target success in all 5,760 pairs. The original replay reproduced first-hit outcomes while exposing command differences. The evidence locates limitations at representation, prediction and search, and gives a controlled downstream improvement on lift goals.

## 1. What would count as recovery?

Consider a robot lifting a cube. An encoder can predict the gripper from its recent state and commands. During grasp, that prediction can also locate the cube. A decoder might then report good object performance even if the code barely responds to independent cube motion. Conversely, a model might encode cube position on the table yet fail to encode height. Either ambiguity makes a single object score inadequate.

We study the hypothesis that an easily predicted factor can dominate learning and keep a second factor out of the representation. We use *readability* to mean generalization of a specified probe to held-out data. Our tests distinguish four histories. **Acquisition** is the first sustained readable period. **Selective loss** requires an earlier readable period, a subsequent deficit and continued readability of the other factor. **Prevention** compares the frequency of such losses. **Recovery** requires intervening after a deficit, with a matched continuation to measure spontaneous return. Probe failure leaves open whether another decoder could extract the factor.

![Validation trajectories for selected synthetic donors, PushT and Cube](../correspondence/figures/01_histories.png)

*Figure 1. Averages describe different populations.* Synthetic trajectories begin at intervention after validation selection. PushT and Cube begin before training. Individual threshold crossings determine the events reported below. Mean curves cannot establish a loss event.

### Related work

Our visual model follows the action-conditioned latent prediction setting of [LeWorldModel](https://arxiv.org/html/2603.19312v1). The [content and geometry study](https://arxiv.org/html/2611.35007v1) motivates separating independent motion from recovery of state on ordinary trajectories. We use its variance regularizer and include a matched-backbone Slow SVReg adaptation. [PEIRA](https://arxiv.org/html/2605.17671v2) motivates the second-moment objective. We analyze the restricted temporal setting below. [SADL](https://arxiv.org/html/2611.21596v1) supplies the visual codebase and the distinction between encoder excitation and transmission into projected features. We use the SADL codebase with prediction and SVReg as the baseline. The comparison estimates changes within that training recipe. It targets selective factor accessibility, which can vary even in representations that encode other factors accurately.

DINO-WM studies planning in pretrained visual feature space. Recent work measures how action search and the reliability of predicted scores affect control with frozen world models. Our fixed-checkpoint experiment intervenes on finite proposal support and physically grades the resulting candidates and closed-loop trajectories. [Zhou et al.](https://proceedings.mlr.press/v267/zhou25t.html), [Yin et al.](https://arxiv.org/abs/2611.41001), [Tian et al.](https://arxiv.org/abs/2611.27124).

## 2. Objective and theoretical predictions

For a pair of projected frame codes $x$ and $y$ at lag $h$, let $S$ be the average of $xy^\top + yx^\top$, $N$ the average of $xx^\top + yy^\top$ and $Q=(N+\lambda I)^{-1}$. These are uncentered moments. The direct energy is

$$
E_h=-\tfrac12\operatorname{tr}(SQ)+\tfrac12\lambda\operatorname{tr}(N),
\qquad E=\sum_h w_h E_h,\quad \sum_h w_h=1.
$$

The encoder is shared. We train both views, predicting the next code from latent history and actions. The base loss is mean squared prediction error plus SVReg, the average squared positive part of 1 minus the standard deviation along random unit directions. Alignment adds a weighted auxiliary gradient. Holding Q and QSQ fixed at exact current moments gives the same first derivative as E. In training we estimate S and N by moving averages. Only the first update uses the current moments exactly by construction. We distinguish the direct energy evaluated on held-out clips from the quantity used to update the model.

**Prediction 1.** Suppose a previously absent, centered mode of variance v enters an unused coordinate with amplitude $\epsilon$ and has zero cross-moments with existing coordinates at the lags of interest. With common ridge $\lambda$ its energy curvature is $2v(\lambda-\sum_h w_h\rho_h/\lambda)$, where $\rho_h$ is the lag correlation. A highly persistent missing mode can lower alignment energy. For one lag the condition is $\rho_1>\lambda^2$. It gives no universal advantage to more horizons. The total objective includes prediction and variance terms, and contact can violate independence.

**Prediction 2.** At a fixed encoder, permuting future codes while preserving their multiplicities leaves N unchanged. The energy difference equals half the increase in mean squared displacement under Q. Matching primitive time also removes the direct contribution of phase means to this difference. The remaining contrast concerns within-time pairing. Motion plausibility can change with the pairing. The identity makes no prediction about how large the resulting *probe* difference must be.

**Prediction 3.** Even exact readout does not guarantee the correct action ordering. If the latent terminal cost approximates a positive affine transform of physical cost uniformly, a low search error gives a physical regret bound. Readout R² alone supplies no such calibration. We therefore evaluate the unchanged planner first and isolate a separate attempt to improve its proposals. The [theory appendix](../correspondence/THEORY.md) gives proofs, conditions and a counterexample.

## 3. Recovery in a system with known latent factors

The synthetic state contains two action-driven arm coordinates, two object coordinates moved by contact, and four rapidly varying distractors. Their autoregressive coefficients are .92, .995 and .2. A fixed orthonormal mixing map per seed produces 32 noisy observation channels. We calibrate contact on training trajectories. A linear encoder with four outputs and an action-conditioned nonlinear predictor leave meaningful competition for representational capacity.

We trained 400 candidate donors, seeds 40–439. Eligibility required validation object $R^2\ge .70$ initially and below .70 at the final two logs, with arm $R^2\ge .70$ at both. We froze all 68 eligible donors before intervention and matched parameters, Adam moments, optimizer step, sampling and projection streams. Each continuation received 2,000 updates at learning rate .003. The alignment weight and ridge were both .1. H1 used lag one and MH gave equal weight to lags 1, 2, 4 and 8. The 68 donors define a conditional population.

![Population mode response, test readout distributions and lagged spectra](../correspondence/figures/02_modes.png)

*Figure 2. Local theory and observed recovery.* Panel a uses $v=1$ and $\lambda=.1$. Panel b shows individual donors and means. Counts require test arm and object readability together. Panel c reports the smallest eigenvalue of the symmetrized cross-moment at each lag. Overlapping H1 and MH traces reflect nearly identical estimates.

| Continuation | Object R² | Arm R² | Both readable on test | Confirmed on validation | Effective rank | Arm-distance correlation |
|---|---:|---:|---:|---:|---:|---:|
| SVReg | .5645 | .9959 | 25/68 | 33/68 | 2.81 | .905 |
| H1 + SVReg | .9939 | .9967 | 68/68 | 68/68 | 3.67 | .722 |
| MH + SVReg | .9939 | .9967 | 68/68 | 68/68 | 3.67 | .719 |

H1 improved test object readout by .4294 [ .3531, .5084 ]. Of the 62 donors also deficient on test at intervention, 62 regained joint readability with H1 and 20 with SVReg. This subset is descriptive. Both alignment variants confirmed recovery by update 200 at 100-update logging resolution. The MH minus H1 object difference was .0000035 with a multiplicity-adjusted interval of [−.000000031, .00000699]. Neither the .01 superiority margin nor a 100-update advantage was reached. Ceiling performance limits sensitivity. We carried H1 into vision.

The weak lag-one eigenvalue rose from about .0001 at intervention to .944 under H1 and .095 under SVReg. Arm-distance correlation fell despite retained arm decoding. In a separate [stationarity study](../rescue_evidence/RESULTS.md), no combined-objective candidate met the full gradient threshold of $10^{-6}$. Eight of ten relaxed PEIRA-only candidates did, all with readable objects. We found no verified object-deficient saddle. Recovery is an empirical intervention result.

## 4. Two visual environments, two kinds of failure

We used 224-pixel images, eight frames at stride five, a three-frame prediction context, 192-dimensional codes, batches of 256, and 64 random SVReg directions. The visual alignment coefficient was .003 with ridge .1. Early H1 adds alignment in the first half of training. Late H1 begins from the matched SVReg midpoint and adds alignment on the second half. All branches use the same prediction targets, actions and SVReg frames. The body-specific displacement tests each move one body over 24 independent routes of 41 poses. A frozen ridge probe decodes differences relative to the first pose. Error is the norm of displacement error divided by the norm of true displacement, averaged over routes. One is the error of predicting zero motion.

### PushT tests the identity of the vulnerable body

In the final ten-seed confirmation, all runs acquired both positions. Continued SVReg produced four selective validation losses of the pusher and early H1 produced zero. We observed no selective loss of the block. The primary controlled pusher test improved by .089 [−.119, .303] in five of ten seeds. The reliability criterion required at least seven favorable seeds and a positive lower bound. It failed. A separate motion-matched lag-one versus lag-two contrast favored lag one by .175 [.006, .322]. It used state labels to match movements and retained 26.95% of available pairs.

**Downstream pose improved.** Early H1 reduced final block position error by 10.64 pixels [2.99, 18.19] and angular error by .095 radians [.033, .163]. The position improvement held in all ten seeds. Task success rose from 25/500 to 41/500, a change of +3.2 percentage points [−1.6, 8.0] after resampling both seeds and goals. A positive pose result can coexist with uncertain success under a discrete threshold. We give this [final confirmation](../gate2a4/RESULTS.md) priority over the larger earlier pilot estimate.

### Cube tests a specific object coordinate

We split 10,000 expert episodes into 8,000 training, 500 probe-fit, 500 validation, 950 test and 50 planning episodes. We used one pass of 5,062 updates with a midpoint at 2,531. The original primary endpoint was the integrated test height R² through the midpoint, normalized by elapsed training fraction. Early H1 improved this by **.1385 [.0728, .2018]**, favorable in 11/12 seeds. All twelve SVReg parents missed sustained height at midpoint. No parent met the prior-loss criterion. Seven early H1 runs acquired height and three subsequently lost it. The original late intervention acquired height in three and adapted Slow SVReg in nine. Slow uses a learned residual gate initialized at .1 and normalized slowness on 24 coordinates. It changes predictor and loss together.

The projected SVReg endpoint retained gripper XYZ (.975) and free cube XY (.806) despite weak height (.445). A template of mean height at each of 64 episode times, fit without test episodes, scored .9691. Hence we ask how much of the remaining 3.09% is accessible after also accounting for gripper XYZ, aperture and three previous commands.

## 5. Does correct correspondence explain the gain?

We returned to the same twelve parents and froze a support-matched experiment. L uses adjacent source and future frames. C assigns each future to another episode at the identical source time within the update. We retain 54,270,322 of 54,426,624 pair slots per condition. The source and future multisets match exactly. The original full-support late arm remains a separate sensitivity result. A continues SVReg. The test episodes and parents were previously inspected, so this follow-up is targeted.

Let B be the reduction in test height squared error from adding the projected code to gripper and command controls, divided by test squared error of the time template. We subtract means at each time fit on probe-fit episodes and use standardized ridge regression with penalty one. B is a fraction of the time residual. The physical error below is the RMSE of the combined prediction.

![Paired Cube effects and seed-level agreement](../correspondence/figures/03_pairing.png)

*Figure 3. Correct versus shuffled pairing.* Panel d shows each seed suffix. Upper right means improvement in both conditional height and independently controlled tabletop XY motion. Only 4300, 4304 and 4310 satisfy both. The other panels use pointwise paired seed intervals.

| Method | Height R² | Height MAE cm | B | RMSE mm | Gripper R² | Cube XY error ↓ | Gripper error ↓ | Contact AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A · SVReg | .445 | 4.66 | .01262 | 10.258 | .975 | .801 | .290 | .730 |
| E · Early H1 | .555 | 3.97 | .02089 | 10.173 | .953 | .753 | .399 | .810 |
| L · Late H1 | .599 | 3.78 | .03016 | 10.080 | .986 | .739 | .236 | .811 |
| C · Shuffled H1 | .550 | 4.04 | .02805 | 10.102 | .983 | .737 | .243 | .787 |
| S · Slow SVReg | .668 | 3.31 | .01672 | 10.217 | .934 | .488 | .456 | .875 |

**Against continued training.** L increased B by .01753 [.00893, .02826] and reduced RMSE by .178 mm. C also increased B by .01543 [.00759, .02597] and reduced RMSE by .156 mm. Both reduced controlled cube and gripper errors on average. Slow had the strongest raw height and independent cube readout, with higher gripper displacement error.

**Against shuffled pairing.** L increased raw height R² by .0491 [.0236, .0779]. The primary B difference was **.00210 [−.00051, .00474]**, positive in eight seeds. This is .0065 percentage points of total height variance and a .021 mm mean RMSE reduction. L's cube XY error was .00245 higher [−.02131, .02438]. The acceptance rule failed on uncertainty and motion corroboration. The data leave room for an episode-specific contribution. They also show that a large fraction of the observed improvement survives disruption of episode identity.

The intervention changed mean cube displacement from 3.70 to 23.40 cm and gripper displacement from 6.64 to 23.24 cm. Mean absolute vertical changes were much closer, 3.21 and 3.26 cm. Preserving a shared episode phase can preserve plausible vertical transitions despite implausible horizontal jumps. Shuffling does not remove every temporal cue.

**Capacity and geometry.** L raised effective rank from 3.38 to 9.98 and transmission from .086 to .263, yet joint-distance correlation fell from .724 to .567. Slow reached .845 with rank 2.69. Increasing the number of active directions and preserving physical distances are distinct objectives. We report both and retain the numerical failures and sensitivity checks in the [evidence appendix](../correspondence/EVIDENCE.md).

## 6. From readable height to useful actions

### A common bank exposes failures in proposal support and decision quality

Under the original 300 × 30 cross-entropy method (CEM) evaluation, late H1 solved 98/420 movement trials and SVReg solved 82/420. The difference was +3.81 percentage points [−3.57, 11.20]. An approach that averaged eight retrieved demonstrations and narrowed the initial search scale reduced late-H1 success from 98 to 40/420. Lower-goal hits fell from 87 to 39/204. The trial varied both initialization and scale. [Original matched planning results](../correspondence/PAPER.md#6-can-the-planner-use-the-improved-representation).

We then simulated a bank of 128 shared non-expert action sequences from each of 32 fresh starts. One of 16 lifts had a candidate within 4 cm at step 25 and seven did during the rollout. Fifteen of 16 lower goals had a terminal hit. Providing each trial's recorded expert sequence established reachability as an offline check. The fixed bank measures open-loop proposal support before adaptive CEM.

For each bank we scored the same actions twice. The predicted endpoint embedding yields the operational latent cost. The actual terminal image supplies a retrospective score from the same encoder without prediction error. Late H1 reduced mean physical regret against shuffled H1 by 1.42 cm [0.41, 2.65] using actual images. With predicted endpoints the reduction was 0.04 cm [−0.89, 0.97]. Thus geometry in observed images can favor a different action from geometry obtained through predicted embeddings. This diagnostic varies the scoring input on these particular banks. A separately evaluated decoded-score blend improved ordering on the shared bank but gave uncertain aggregate gains in closed loop (+1.30 points [−7.03, 10.42] for late H1) while reducing lower-goal hits. [Ranking results and estimands](../action_ranking/RESULTS.md).

![Physical regret with predicted endpoints and actual simulator images](../action_ranking/figures/02_ranking.png)

*Figure 4. Identical candidates separate scoring behavior from proposal availability. Terminal regret is the extra physical error relative to the best action sequence in the bank. Actual-image scores use simulated endpoints retrospectively.*

### A finite-bank identity guides the intervention

At a fixed simulator state and goal let $J(a)$ be squared terminal position error after 25 commands. Let $B_i$ be the bank scored by planner $i$ and $a_i$ its returned, clipped elite mean. The mean may be a new candidate. Define $A_i=B_i\cup\{a_i\}$, $m_i=\min_{a\in A_i}J(a)$, and $r_i=J(a_i)-m_i$. By definition,

$$
J(a_1)-J(a_0)=(m_1-m_0)+(r_1-r_0).
$$

The first term describes the best attainable physical error in each audited set. The second describes the returned plan's regret within that set. Both can change when a new proposal alters CEM's subsequent search. We measure a bank hit using $B_i$ alone, so an unscored mean cannot inflate candidate coverage. If predicted costs satisfy $U(a)=b+cJ(a)+d(a)$ on $A_i$ with $c>0$, and the returned plan has latent suboptimality $\epsilon=U(a_i)-\min_{A_i}U$, then

$$
r_i\leq \frac{\epsilon+\max_{A_i}d-\min_{A_i}d}{c}.
$$

This follows by comparing $a_i$ with the minimizer of $J$. A sufficient terminal hit has $m_i$ plus this bound at most $.04^2$ m². The retrospective residual spans certified zero of 93 cross-score rows. The closed-loop controller executes five commands and then replans from a new image. We therefore measure first-hit success separately. [Proof and audit details](../cube_lift/THEORY.md).

## 7. A shared Cube lift gain at a fixed sampling budget

### Design and development

The intervention uses a supervised image estimator of cube and gripper position. It was trained on 400 disjoint probe-fit episodes and calibrated on another 100. On each episode it activates if estimated vertical displacement toward the goal exceeds 4 cm plus a 2.37 cm calibration guard. For routed goals, training windows are retrieved by estimated gripper–cube offset, cube height and requested displacement. In the first four CEM rounds, the planner replaces 40 of 160 slots with 20 intact sequences and one smooth perturbation per sequence. Perturbations preserve the gripper commands. Both policies use the same frozen model, ordinary predicted latent cost and 160 × 8 sampling budget with 16 elites. The controller receives RGB and accesses a library of 23,020 labeled training-time windows. Retrieval adds data requirements and computation even with a fixed score count. [Frozen protocol](../cube_lift/PROTOCOL.md).

Development used 48 goals per direction and 12 late-H1 seeds. Matched snippets improved lifts from 7.99% to 40.28%. Random training snippets with the same insertion budget improved lifts to 25.35%. The matched-minus-random difference was +14.93 points [5.03, 25.17]. The random comparison was confined to development. First-solve terminal bank coverage improved by 55.03 points [41.84, 67.88] and no lower goals activated the router. The predeclared rule advanced the fixed intervention.

### Held-out comparison

We used 160 lift and 160 lower goals, one per episode. These episodes supplied unseen **planning outcomes** from a partition previously used for aggregate probing. Each goal used common start conditions for two policies evaluated on 12 frozen seed families in each of three arms. A success is a first 3D hit within 4 cm in up to 50 executed commands. Intervals use 10,000 paired crossed draws over seeds and unique goals, within direction. The 23,040 policy rows include 16,920 independently executed rows and 6,120 reused fallbacks. The lift effect includes all goals, including ten that used fallback.

| Frozen representation | Standard lift | Routed lift | Gain, pp [95% CI] | Lower, coupled | Balanced gain, pp |
|---|---:|---:|---:|---:|---:|
| SVReg | 84/1920 (4.38%) | 563/1920 (29.32%) | 24.95 [18.96, 31.30] | 53.96% | 12.47 |
| Late H1 + SVReg | 147/1920 (7.66%) | 544/1920 (28.33%) | 20.68 [14.48, 26.98] | 60.36% | 10.34 |
| Shuffled H1 + SVReg | 129/1920 (6.72%) | 543/1920 (28.28%) | 21.56 [15.31, 28.02] | 57.60% | 10.78 |

![Terminal proposal coverage, downstream lift effects and H1 interactions](figures/control.png)

*Figure 5. Matched proposals increase terminal coverage and lift success. Panel a uses first solves for 12 late-H1 seeds and 40 audit goals. Panels b and c use closed-loop outcomes from all 160 lift goals and 12 seed families per arm. Paired intervals are pointwise. The claim about H1 uses adjusted lower endpoints.*

On the held-out replay of the first bank (480 late-H1 checkpoint–goal pairs), terminal coverage increased from 33.54% to 97.92% (+64.38 points [51.04, 76.67]). In a separate detailed subset of 24 pairs, successful scored candidates entered the elite set in 21 routed cases versus zero standard cases. The returned mean hit in 20 routed cases versus zero standard cases. Mean returned terminal error fell from 14.73 to 2.32 cm. The mean distance after the first five commands was 16.96 versus 17.42 cm. The longer sequence can benefit even when its first executed prefix leaves substantial error. These subsets measure different quantities from full closed-loop trial success. [Candidate replay and closed-loop records](../cube_lift/RESULTS.md).

Late H1's lift gain minus SVReg's was −4.27 points [−8.59, −0.21]. Its gain minus shuffled H1's was −0.89 [−4.43, 2.76]. Neither adjusted lower endpoint was positive (−9.38 and −5.00). This result supports a proposal intervention shared across the tested representations. Late H1 had the highest balanced success point estimate (44.35%). Its exploratory absolute advantages over SVReg and shuffled H1 were +2.71 [−0.68, 6.20] and +1.41 [−0.89, 3.70] points. Those intervals leave the absolute differences uncertain.

### Lower-target replay and statistical limits

The router activated for 150/160 lifts and 0/160 lower goals. Under independent sampling from the evaluated lower-goal population, the latter count gives an exact one-sided 95% upper false-activation bound of 1.85%. All lower outcomes in the original primary paired table were reused from the standard policy. The original separate replay covered 320 episodes for one late-H1 seed. Success and first-hit time agreed in every episode. Six of 170 fallback command traces differed, with a maximum position discrepancy of 1.36 $\mu$m across the rerun. Repeating standard CEM on 40 selected pack members produced command differences in five cases. The registered bitwise requirement and the joint deployment recommendation remained unmet. [Replay receipts](../cube_lift/evidence/fallback_test_receipt.json), [registered decision](../cube_lift/evidence/confirmation_decision.json).

Let $G$ be the routing decision and $Y_0,Y_1\in\{0,1\}$ be successes for the standard and routed policies. The possible decrement is supported on harmful changes $Y_0=1,Y_1=0$. Partitioning them by the route gives the bound

$$
\mathbb{E}[Y_1-Y_0\mid\mathrm{lower}]
\geq -\Pr(G=1\mid\mathrm{lower})
       -\Pr(G=0,Y_0=1,Y_1=0\mid\mathrm{lower}).
$$

The second probability is zero under exact outcome coupling. A bound on router activation alone then suffices for the risk attributable to routing. With independent numerical executions, compare both outcomes directly.

<!-- AUDIT_RESULT_START -->
We then independently executed both policies on the 160 lower goals for all 36 checkpoints (11,520 executions). For both policies we grouped lower goals into eight-task batches. Both policies obtained the same success rates (54.01%, 60.31%, 57.66% for SVReg, late H1 and shuffled H1). The crossed one-sided lower endpoints were zero on the observed pairs. First-hit timing and executed commands agreed in every fresh pair. Across these goals, 0 had a harmful switch in any checkpoint. Under independent goal draws, the resulting 1.85% upper limit on goal-level harm applies to the evaluated checkpoint suite and execution protocol. The standard replay differed from the archived standard in 272 command traces and 3 binary outcomes. This sensitivity comparison combines a new run and changed batch composition. The original bitwise requirement remains unmet in the registered experiment. [Independent audit, uncertainty and traced controls](FALLBACK_RESULTS.md).

![Independent lower-target outcomes and command sensitivity](figures/fallback.png)

*Figure 6. Independent lower-goal replay. The dashed reference marks the −3 percentage point margin. The crossed intervals collapse at zero because outcomes agree in every sampled pair. The command comparison against the original run changes task-pack composition as well as execution.*
<!-- AUDIT_RESULT_END -->

## 8. Discussion

Predictive alignment recovered a selectively inaccessible factor in the synthetic restart population. The independent-mode derivation gives one condition under which a missing direction decreases PEIRA energy. The contact experiments produced no verified object-deficient stationary point of the joint loss. Recovery in this setup is an intervention result. The synthetic comparison also found substantial natural recovery and near-ceiling outcomes for both single and multi-lag alignment.

The visual evidence addresses acquisition and accessibility. PushT gives a boundary case in which the measured selective losses belong to the pusher. Cube's vulnerable coordinate was height, with a large fraction of its ordinary variation predictable from time. Correct and shuffled H1 both improved the conditional height readout compared with SVReg. Redistributing latent variance increased rank but reduced joint-distance fidelity on Cube. Since time-matched shuffling retains phase and changes motion statistics, this control establishes the magnitude of the measured correspondence advantage under that intervention.

The same encoder can offer useful endpoint distances for observations and less useful ones for predictions. Even a useful score can fail when feasible solutions are rare in the bank. The Cube experiment improves lift success by supplying coherent action sequences under the fixed sampling budget. The labeled router and training demonstrations make it a task-informed policy. Improvements apply to the evaluated simulation distribution and measured first-hit metric. They leave success well below one and provide no independent evidence of a larger proposal response with H1. Evaluation on unseen object geometries, shifted goals and physical robots remains open.

## Reproducibility

The experiment definitions, frozen manifests, code and data tables are indexed in the [supplement](SUPPLEMENT.md). The original synthetic, PushT and Cube results retain their study-specific budgets, measurement definitions and sample units. All newly executed fallback runs used GPU 0.

## References

- Arbel, Terver and Ponce (2026). *PEIRA: Learning Predictive Encoders through Inter-View Regressor Alignment*. [arXiv:2605.17671v2](https://arxiv.org/abs/2605.17671v2).
- Maes et al. (2026). *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels*. [arXiv:2603.19312](https://arxiv.org/abs/2603.19312).
- Ren et al. (2026). *The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps*. [arXiv:2611.35007](https://arxiv.org/abs/2611.35007).
- Sun et al. (2026). *SADL: On the Demand-Supply Geometry of Representation Collapse*. [arXiv:2611.21596](https://arxiv.org/abs/2611.21596).
- Tian, Wen and Li (2026). *A Plan or an Adversarial Example? A Round-Trip Check for Latent World Models*. [arXiv:2611.27124](https://arxiv.org/abs/2611.27124).
- Yin et al. (2026). *Measuring the Planner in Latent World Model Evaluation*. [arXiv:2611.41001](https://arxiv.org/abs/2611.41001).
- Zhou et al. (2025). *DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning*. [ICML](https://proceedings.mlr.press/v267/zhou25t.html).
