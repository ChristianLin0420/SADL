# When does predictive alignment improve access to object state in latent world models?

**Research manuscript for review · 17 December 2026**

## Abstract

A latent world model can make accurate predictions about the part of a scene it controls while leaving other variables hard to decode. We ask whether a predictive alignment loss helps a missing factor become readable, whether the effect depends on pairing frames from the same episode, and whether the result improves control. We derive a local curvature condition for an independent missing mode and an exact identity for permuting auxiliary targets. We then distinguish recovery after loss from acquiring a signal for the first time. Among 68 validation-selected synthetic models, single-horizon alignment restored joint arm and object readability in 68 cases versus 25 with continued variance regularization. Multiple horizons offered no material additional benefit. On PushT the vulnerable body was the pusher. Alignment improved block pose at the end of planning, while independent pusher motion improved in only five of ten seeds. On Cube, early alignment improved integrated height readout by .139 R². A time template alone explained 96.9% of height variance. After controlling for time and gripper state, late alignment improved readout over continued training, but its advantage over time-matched shuffled pairs was uncertain. Standard planning solved 98 of 420 movement trials versus 82 for the baseline. An attempt to improve control by initializing search from visual demonstrations reduced this to 40. These results support selective benefits of alignment and identify where readout, geometric fidelity and control diverge.

## 1. What would count as recovery?

Consider a robot lifting a cube. An encoder can predict the gripper from its recent state and commands. During grasp, that prediction can also locate the cube. A decoder might then report good object performance even if the code barely responds to independent cube motion. Conversely, a model might encode cube position on the table yet fail to encode height. Either ambiguity makes a single object score inadequate.

We study the hypothesis that an easily predicted factor can dominate learning and keep a second factor out of the representation. We use *readability* to mean generalization of a specified probe to held-out data. Our tests distinguish four histories. **Acquisition** is the first sustained readable period. **Selective loss** requires an earlier readable period, a subsequent deficit and continued readability of the other factor. **Prevention** compares the frequency of such losses. **Recovery** requires intervening after a deficit, with a matched continuation to measure spontaneous return. Probe failure leaves open whether another decoder could extract the factor.

![Validation trajectories for selected synthetic donors, PushT and Cube](figures/01_histories.png)

*Figure 1. Averages describe different populations.* Synthetic trajectories begin at intervention after validation selection. PushT and Cube begin before training. Individual threshold crossings determine the events reported below. Mean curves cannot establish a loss event.

### Relation to prior work

Our visual model follows the action-conditioned latent prediction setting of [LeWorldModel](https://arxiv.org/html/2603.19312v1). The [content and geometry study](https://arxiv.org/html/2611.35007v1) motivates separating independent motion from recovery of state on ordinary trajectories. We use its variance regularizer and include a matched-backbone Slow SVReg adaptation. [PEIRA](https://arxiv.org/html/2605.17671v2) motivates the second-moment objective. We analyze the restricted temporal setting below. [SADL](https://arxiv.org/html/2611.21596v1) supplies the visual codebase and the distinction between encoder excitation and transmission into projected features. The benchmark uses neither SADL's supply regularizer nor SIGReg. Our comparisons isolate changes within this training setup. They do not reproduce tuned leaderboard scores.

## 2. Objective and predictions

For a pair of projected frame codes x and y at lag h, let S be the average of xyᵀ + yxᵀ, N the average of xxᵀ + yyᵀ and Q = (N + λI)⁻¹. These are uncentered moments. The direct energy is

    Eₕ = −½ tr(SQ) + ½ λ tr(N).
    E = Σₕ wₕ Eₕ,     Σₕ wₕ = 1.

The encoder is shared. We train both views, predicting the next code from latent history and actions. The base loss is mean squared prediction error plus SVReg, the average squared positive part of 1 minus the standard deviation along random unit directions. Alignment adds a weighted auxiliary gradient. Holding Q and QSQ fixed at exact current moments gives the same first derivative as E. In training we estimate S and N by moving averages. Only the first update uses the current moments exactly by construction. We distinguish the direct energy evaluated on held-out clips from the quantity used to update the model.

**Prediction 1.** Suppose a previously absent, centered mode of variance v enters an unused coordinate with amplitude ε and has zero cross-moments with existing coordinates at the lags of interest. With common ridge λ its energy curvature is 2v(λ − Σₕ wₕρₕ/λ), where ρₕ is the lag correlation. A highly persistent missing mode can lower alignment energy. For one lag the condition is ρ₁ > λ². It gives no universal advantage to more horizons. The total objective includes prediction and variance terms, and contact can violate independence.

**Prediction 2.** At a fixed encoder, permuting future codes while preserving their multiplicities leaves N unchanged. The energy difference equals half the increase in mean squared displacement under Q. Matching primitive time also removes the direct contribution of phase means to this difference. The remaining contrast concerns within-time pairing. Motion plausibility can change with the pairing. The identity makes no prediction about how large the resulting *probe* difference must be.

**Prediction 3.** Even exact readout does not guarantee the correct action ordering. If the latent terminal cost approximates a positive affine transform of physical cost uniformly, a low search error gives a physical regret bound. Readout R² alone supplies no such calibration. We therefore evaluate the unchanged planner first and isolate a separate attempt to improve its proposals. The [theory appendix](THEORY.md) gives proofs, conditions and a counterexample.

## 3. Recovery in a system with known latent factors

The synthetic state contains two action-driven arm coordinates, two object coordinates moved by contact, and four rapidly varying distractors. Their autoregressive coefficients are .92, .995 and .2. A fixed orthonormal mixing map per seed produces 32 noisy observation channels. We calibrate contact on training trajectories. A linear encoder with four outputs and an action-conditioned nonlinear predictor leave meaningful competition for representational capacity.

We trained 400 candidate donors, seeds 40–439. Eligibility required validation object R² ≥ .70 initially and below .70 at the final two logs, with arm R² ≥ .70 at both. We froze all 68 eligible donors before intervention and matched parameters, Adam moments, optimizer step, sampling and projection streams. Each continuation received 2,000 updates at learning rate .003. The alignment weight and ridge were both .1. H1 used lag one and MH gave equal weight to lags 1, 2, 4 and 8. The 68 donors define a conditional population.

![Population mode response, test readout distributions and lagged spectra](figures/02_modes.png)

*Figure 2. Local theory and observed recovery.* Panel a uses v = 1 and λ = .1. Panel b shows individual donors and means. Counts require test arm and object readability together. Panel c reports the smallest eigenvalue of the symmetrized cross-moment at each lag. Overlapping H1 and MH traces reflect nearly identical estimates.

| Continuation | Object R² | Arm R² | Both readable on test | Confirmed on validation | Effective rank | Arm-distance ρ |
|---|---:|---:|---:|---:|---:|---:|
| SVReg | .5645 | .9959 | 25/68 | 33/68 | 2.81 | .905 |
| H1 + SVReg | .9939 | .9967 | 68/68 | 68/68 | 3.67 | .722 |
| MH + SVReg | .9939 | .9967 | 68/68 | 68/68 | 3.67 | .719 |

H1 improved test object readout by .4294 [ .3531, .5084 ]. Of the 62 donors also deficient on test at intervention, 62 regained joint readability with H1 and 20 with SVReg. This subset is descriptive. Both alignment variants confirmed recovery by update 200 at 100-update logging resolution. The MH minus H1 object difference was .0000035 with a multiplicity-adjusted interval of [−.000000031, .00000699]. Neither the .01 superiority margin nor a 100-update advantage was reached. Ceiling performance limits sensitivity. We carried H1 into vision.

The weak lag-one eigenvalue rose from about .0001 at intervention to .944 under H1 and .095 under SVReg. Arm-distance correlation fell despite retained arm decoding. In a separate [stationarity study](../rescue_evidence/RESULTS.md), no combined-objective candidate met the full gradient threshold of 10⁻⁶. Eight of ten relaxed PEIRA-only candidates did, all with readable objects. We found no verified object-deficient saddle. Recovery is an empirical intervention result.

## 4. Two visual environments, two kinds of failure

We used 224-pixel images, eight frames at stride five, a three-frame prediction context, 192-dimensional codes, batches of 256, and 64 random SVReg directions. The visual alignment coefficient was .003 with ridge .1. We kept all baseline prediction targets, actions and SVReg frames unchanged. Both body-specific displacement tests move one body over 24 independent routes of 41 poses. A frozen ridge probe decodes differences relative to the first pose. Error is the norm of displacement error divided by the norm of true displacement, averaged over routes. One is the error of predicting zero motion.

### PushT tests the identity of the vulnerable body

In the final ten-seed confirmation, all runs acquired both positions. Continued SVReg produced four selective validation losses of the pusher and early H1 produced zero. We observed no selective loss of the block. The primary controlled pusher test improved by .089 [−.119, .303] in five of ten seeds. The reliability criterion required at least seven favorable seeds and a positive lower bound. It failed. A separate motion-matched lag-one versus lag-two contrast favored lag one by .175 [.006, .322]. It used state labels to match movements and retained 26.95% of available pairs.

**Downstream pose improved.** Early H1 reduced final block position error by 10.64 pixels [2.99, 18.19] and angular error by .095 radians [.033, .163]. The position improvement held in all ten seeds. Task success rose from 25/500 to 41/500, a change of +3.2 percentage points [−1.6, 8.0] after resampling both seeds and goals. A positive pose result can coexist with uncertain success under a discrete threshold. We give this [final confirmation](../gate2a4/RESULTS.md) priority over the larger earlier pilot estimate.

### Cube tests a specific object coordinate

We split 10,000 expert episodes into 8,000 training, 500 probe-fit, 500 validation, 950 test and 50 planning episodes. We used one pass of 5,062 updates with a midpoint at 2,531. The original primary endpoint was the integrated test height R² through the midpoint, normalized by elapsed training fraction. Early H1 improved this by **.1385 [.0728, .2018]**, favorable in 11/12 seeds. All twelve SVReg parents missed sustained height at midpoint. No parent met the prior-loss criterion. Seven early H1 runs acquired height and three subsequently lost it. The original late intervention acquired height in three and adapted Slow SVReg in nine. Slow uses a learned residual gate initialized at .1 and normalized slowness on 24 coordinates. It changes predictor and loss together.

The projected SVReg endpoint retained gripper XYZ (.975) and free cube XY (.806) despite weak height (.445). A template of mean height at each of 64 episode times, fit without test episodes, scored .9691. Hence we ask how much of the remaining 3.09% is accessible after also accounting for gripper XYZ, aperture and three previous commands.

## 5. Does correct correspondence explain the gain?

We returned to the same twelve parents and froze a support-matched experiment. L uses adjacent source and future frames. C assigns each future to another episode at the identical source time within the update. We retain 54,270,322 of 54,426,624 pair slots per condition. The source and future multisets match exactly. The original full-support late arm remains a separate sensitivity result. A continues SVReg. The test episodes and parents were previously inspected, so this follow-up is targeted.

Let B be the reduction in test height squared error from adding the projected code to gripper and command controls, divided by test squared error of the time template. We subtract means at each time fit on probe-fit episodes and use standardized ridge regression with penalty one. B is a fraction of the time residual. The physical error below is the RMSE of the combined prediction.

![Paired Cube effects and seed-level agreement](figures/03_pairing.png)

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

**Capacity and geometry.** L raised effective rank from 3.38 to 9.98 and transmission from .086 to .263, yet joint-distance correlation fell from .724 to .567. Slow reached .845 with rank 2.69. Increasing the number of active directions and preserving physical distances are distinct objectives. We report both and retain the numerical failures and sensitivity checks in the [evidence appendix](EVIDENCE.md).

## 6. Can the planner use the improved representation?

We froze 50 start and goal pairs. The goal image comes 25 actions after the start. The controller receives images and optimizes predicted terminal squared code distance. Each solve considers 300 five-block proposals for 30 iterations with 30 elites. The first five commands execute before replanning. A trial stops at the first cube position within 4 cm of target or after 50 steps. Fifteen starts already lie within tolerance. The remaining 35 include 18 lifts and 17 lower targets. We report paired percentile intervals from 10,000 independent resamples of training seeds and goals, keeping methods matched. The 420 movement trials reuse 35 distinct goals.

![Success and vertical error by planner, direction and representation](figures/04_planning.png)

*Figure 4. Control depends on direction and proposal distribution.* Standard CEM uses no demonstration initialization. Retrieval averages eight training action sequences and replans at the same frequency. Guided CEM uses that mean and narrows the proposal scale. Panels d–f use movement-required goals.

| Standard CEM | All /600 | Movement /420 | Lift /216 | Lower /204 | Movement error cm ↓ |
|---|---:|---:|---:|---:|---:|
| SVReg | 262 | 82 | 6 | 76 | 11.99 |
| Early H1 | 275 | 97 | 9 | 88 | 11.60 |
| Late H1 | 278 | 98 | 11 | 87 | 12.14 |
| Shuffled H1 | 267 | 88 | 7 | 81 | 12.50 |
| Slow SVReg | 242 | 62 | 1 | 61 | 11.95 |

Late H1 solved 23.3% of movement trials versus 19.5% for SVReg, a paired change of +3.81 points [−3.57, 11.20]. Nine seeds improved, one tied and two regressed. The contrast with shuffled H1 was +2.38 points [−5.00, 10.00]. The paired lift improvement over SVReg was +2.31 points [−.93, 8.33]. Mean 3D error increased by .15 cm [−.70, 1.35]. Reading more height information did not deliver a reliable success gain.

### A direct attempt to improve performance

We evaluated one additional planner with all five representations. For each encoder, 1,024 training episodes supplied 36,864 current and goal image pairs and their 25 intervening commands. At each solve we averaged the normalized commands for eight neighbors under a regularized feature distance. Guided CEM started at that mean with proposal scale .35 instead of 1.0. We separately executed the retrieved mean alone. Neither method received the test action sequence or physical state. Training actions at inference are an additional resource.

The registered practical objective was at least +5 movement points for guided versus standard late H1 with a positive crossed lower limit. **Success fell by 13.81 points [−25.48, −2.62].** Guided late H1 solved 40/420, retrieval alone 29/420. Guided SVReg solved 37/420. Slow benefited most in point estimates, rising from 62 to 80, with a difference interval spanning zero.

The largest decline occurred on lower targets. Standard and guided late H1 solved 87 and 39 of 204 trials respectively. Vertical error increased by 9.18 cm [6.54, 12.04]. In a retrospective check, first retrieved demonstrations averaged a 10.61 cm decrease for goals requiring 17.65 cm. For lifts, demonstrations rose 7.26 cm for a requested 16.13 cm. These observations suggest insufficient progress in the retrieved motions. They cannot separate visual matching errors, action averaging and reduced search scale. We retain standard CEM for the paper and report the full negative result.

## 7. Discussion

The most persuasive evidence for recovery is the synthetic restart, where prior readability and matched natural recovery are both observed. The strongest visual findings concern acquisition on Cube and final pose on PushT. The selective factor differs across environments. Neither experiment independently varies the strength of a dominant arm representation. Calling the visual behavior incumbent lock-in would overstate the mechanism.

Three observations constrain a performance claim. First, height is predictable from phase, so the independent gain is small in physical units. Second, the metric used in planning changes with the representation even when a probe can decode more state. Third, a goal that requires a lift exposes failures hidden by starts already near the goal. Future experiments should measure whether candidate trajectories are ranked by actual task progress on unseen goals before changing a loss or tuning another search procedure. No such follow-up is included here.

We conclude that temporal alignment can help a poorly represented factor become readable. Its value depends on the factor, when it was lost, and how the planner uses the code. Current evidence supports that bounded claim, with no general guarantee of recovery or superior downstream control.

[Proofs and assumptions](THEORY.md) · [Evidence, failures and complete comparisons](EVIDENCE.md) · [Reproduction and data index](REPRODUCE.md)
