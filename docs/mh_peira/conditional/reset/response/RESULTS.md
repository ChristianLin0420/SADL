# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

## PushT · conditional response and decisions

**Decision — retain the unmodified host.** The primary selective CPA policy kept every original action. Direct crossed CPA gained seven successes on the main evaluation, but only three on average after varying the second solve. The reversed-response control came within 0.29 percentage points of crossed CPA in that check. There is evidence of better conditional latent prediction on constructed pairs. The data do not establish that CPA specifically improves control or breaks natural incumbent lock-in.

[Decision rule](../../../../../experiments/cpa_response/PROTOCOL.md) · [Code and reproduction](../../../../../experiments/cpa_response/README.md) · [Prior native benchmark](../RESULTS.md) · [Prior decision study](../next/RESULTS.md) · [Related work and protocols](../BASELINES.md)

### 1. Establish comparable conditions

The earlier public Pure CEM panel averaged 80.33% for our three one-epoch INTACT + SADL hosts. On the same 100 starts released INTACT + SADL and LeWM + SADL seed 3072 each achieved 81%, imported LeWM 88%. Direct had a different action mechanism and averaged 85.67% on the fresh hosts. The earlier public panel included training episodes. No matched PEIRA PushT result was available. These numbers establish the baseline's scale only. This experiment uses new starts, branching supervision and a restricted menu. Cross-panel differences cannot estimate a method effect.

We froze the three host trajectories, using final fits 9501–9503 in a fixed round-robin assignment. Every method faced the same 256 test starts. Each fit saw a different subset of 86, 85 or 85. The first 1,024 unique eligible episodes came from a seeded permutation of 575 remaining validation episodes followed by the probe pool, excluding the earlier natural menu and evaluator episodes. None were used for host training. IDs 0–255 evaluated decisions, 256–447 calibrated thresholds, 448–543 guarded updates and 544–1023 fit the heads. Earlier diagnostics examined this pool. Treat this as development evidence. The fit split mixes episode sources while test is from validation.

The planner uses 300 candidates, 30 elites and 30 iterations, five blocks of five simulator steps and no warm start. Each menu includes the exact original plan and 15 alternatives. Only the first five steps vary. Each branch keeps steps 6–25 identical, then uses a fresh host CEM solve if still unsuccessful. We evaluate first hit by step 50. This isolates the initial decision under a common continuation policy. No modified model controlled the second solve. The simulator supplies training outcomes. A logged-data-only comparison would have a different supervision budget.

[Start inventory](natural.csv) · [Intervention inventory](pairs.csv) · [Device receipts](devices.csv)

### 2. Identify what changes under the same commands

We generated 1,024 pairs differing in object pose, 256 differing in pusher position and 256 differing in background with identical physics. Each pair received the same 16 full commands at both poses. Eight were independent of scene orientation and eight were aimed using the common scene direction. The first 800 object pairs trained residuals, 224 tested them. Pusher and background pairs were diagnostic only. Together with natural menus this produced 65,536 first trajectories and 9,596 natural continuations. Only the original simulator first-hit flag determined success.

**Identification.** On a balanced history-by-command grid, define the row and column averaging projections P and Q, where P averages commands and Q averages histories. For a vector response Y set

    μ = PQY                       H = PY − μ
    A = QY − μ                    Γ = (I − P)(I − Q)Y
    Y = μ + H + A + Γ.

These projections are commuting, self-adjoint and idempotent in the uniform product inner product. Any two different terms have a factor P(I−P) or Q(I−Q) in their inner product, hence are orthogonal. Applying this identity to prediction error e gives an exact sum of four squared errors. A history-only predictor and any additive history plus command predictor have Γ equal to zero. The within-history centered loss penalizes A and Γ jointly.

For two independent history draws and two independent command draws under this product measure, the four-corner contrast is

    Δe = e(h,a) − e(h,b) − e(k,a) + e(k,b).

All additive terms cancel. Each squared interaction contributes the same expectation. Every off-diagonal term vanishes by independence or by conditioning on the common coordinate and using a zero conditional mean. Thus E‖Δe‖² = 4 E‖Γe‖². This holds exactly for draws with replacement within the empirical grid, including coincident draws. The constructed histories share a scene and half the commands depend on it. Identification is conditional on the grid. Any pose-dependent visual effect may enter Γ, including nuisance variation. No population causal identification follows for arbitrary offline data.

### 3. Locate the failure through training

We evaluated nine checkpoints per host on 24 common constructed pairs and eight independent commands. These are training-side diagnostics. At the final checkpoint the average explained energy for the common command component fell from .922 to .539 to −.259 over 5, 15 and 25 steps. For the interaction it fell from .584 to .250 to −.039. Negative scores mean a zero component would give a smaller squared error. These diverse full commands differ from the much narrower natural prefix interventions.

At step 25 the forecast allocated roughly 9% of within-grid energy to pose, 86% to common action and 5% to interaction. Measured codes allocated 21%, 66% and 13%. The forecast interaction had **higher** effective rank than the measured one (21.3 versus 17.5). A broad spectrum can accompany poor response accuracy. We also tracked centered kernel alignment to each fit's final layer representation, class and pooled patch tokens, the projected code, and open-loop forecasts. On eight pairs we computed the first-block action Jacobian by automatic differentiation, its directional finite difference along the pose change and its end-to-end secant. Their latter two representations had mean linear CKA .923. Local sensitivity is present. It does not establish correct long-horizon dynamics.

![Checkpoint and derivative measurements](training.png)

![Response energy by component](energy.png)

[Dynamics](dynamics.csv) · [Jacobians](jacobian.csv)

### 4. Correct forecasts and test preservation

Twelve residual networks used matched initialization within each fit and 600 AdamW updates. Input features are projected and layer-nine visual codes, frozen predictions, displacement, time and commands masked beyond the forecast horizon. The fixed targets are measured future codes at 5, 15 and 25 steps. B minimizes total normalized natural and constructed residual error. C adds twice the normalized within-pose centered error. D adds twice the normalized interaction error instead. Scales come from training-pair host errors at each horizon. G reverses the paired residual targets in the interaction term only, reversing its sign for two poses. All networks retain the same total-error term.

**Preservation.** For frozen prediction p and learned correction d, the guard error is the convex quadratic M(α) = M(0) + 2α⟨p−y,d⟩ + α²‖d‖², with averages over all guard coordinates and horizons. Search the fixed scale grid from 1 to 0. Require M(α) ≤ 1.01 M(0), at least the host-distance reranker's 25-step hit count and at most its loss count on original host hits. Zero reproduces the reference, so this finite search has a feasible point. Rank changes are discrete and these counts need direct testing. E used .5, .125 and .75. This guarantees the aggregate constraints on those guard menus only. It cannot guarantee preservation per episode, at 50 steps, under a new controller or on a new distribution.

| Method | Object interaction MSE ↓ | Pusher-pair MSE ↓ | Background-pair MSE ↓ | Natural rotation R² | Natural block xy R² | Natural pusher R² |
|---|---:|---:|---:|---:|---:|---:|
| A host | .15355 | .10202 | .13188 | −.108 | .507 | .872 |
| B ordinary regression | .12180 | .08763 | .10870 | -0.106 | 0.517 | 0.857 |
| C within pose | **.11937** | **.08613** | .11250 | −.118 | .514 | .859 |
| D crossed | .12174 | .08833 | .11640 | −.109 | .506 | .856 |
| E guarded crossed | .12898 | .09063 | .11922 | −.105 | .518 | .868 |
| G reversed | .19669 | .11765 | .16112 | -0.136 | 0.479 | 0.849 |

All columns use step 25. The first three use double-centered latent errors. Natural scores use the earlier fixed linear decoder, action centering within each menu, xy coordinates and the sine/cosine of rotation. D and E reduce object interaction MSE by 20.7% and 16.0%. C improves it by 22.3%. Similar improvements on pusher and background controls weaken an object-specific interpretation. Natural full-code MSE went from .18169 to .19677 with D and .17816 with E. The benefit depends on what is measured.

![Latent and physical effects](effects.png)

[All horizons](effects.csv) · [By fit](effects_fit.csv) · [By contact anywhere in the menu through that horizon](effects_contact.csv) · [Guard scales](scale.csv)

**Post hoc measurement check.** With a linear probe W, measured code y, prediction p, physical target t and within-menu centering C, set r=C(Wy−t) and d=CW(p−y). The prediction error is exactly ‖r‖²+‖d‖²+2⟨r,d⟩. For host rotation normalized by centered target energy the three terms were 1.1104, .3450 and −.3473. The original decoder already had R² −.1104 on measured future frames. Cancellation makes the predicted score look slightly better. The angle test confounds probe limitations, visual information and dynamics.

We therefore fitted a separate linear diagnostic on centered **measured** codes and physical responses using only the 480 fitting starts. For each host and horizon the ridge is 0.1 times the mean diagonal of the training Gram matrix. At step 25, measured/host forecast/D forecast R² were .763/.491/.498 for block position, .073/.040/.037 for angle and .840/.843/.827 for pusher. The position gap implicates forecasting. The angular response is weak even with the measured frame under both linear probes. This leaves nonlinear accessibility and the size of the rotation signal unresolved. This analysis never changes a policy or the original criterion.

![Readout on measured and predicted frames](probe.png)

[Exact decomposition](attribution.csv) · [Train-only probe](probe.csv)

### 5. Ask whether the correction improves decisions

**Goal-distance identity.** For measured code y, goal g and error e=p−y, expansion gives

    ‖p−g‖² − ‖y−g‖² = 2⟨e,y−g⟩ + ‖e‖².

Within-menu centering removes a constant cost offset. The centered RMS of the signed term fell from 77.08 with A to 68.90 with D. Total cost-error RMS only fell from 48.15 to 47.37, since the terms can offset. Agreement with the best measured-code command increased from 7.0% to 13.7%. Selecting by the actual future code would yield 234/256 successes. The best observed success in each menu yields 245/256. Both are hindsight checks with unavailable outcomes. Neither is deployable.

**Decision system.** The six pooled value models used three matched bootstrap fits each, 500 updates per fit, binary cross-entropy plus squared error on paired advantage against the host. Inputs are scalar distances and norms derived from forecasts, goal, initial code, host command and alternatives. Orthogonal latent basis changes preserve these scalar features by preservation of inner products. H duplicates host features to match width. F uses host and guarded CPA features. For each candidate subtract one across-fit standard deviation from mean paired advantage. Choose the maximum above the calibration threshold. Reject a model with nonpositive net calibration gain. This dispersion is a sensitivity measure, with no pointwise coverage guarantee.

**When can a gain be guaranteed?** Suppose estimated outcome probabilities approximate true continuation values uniformly within ε over a fixed menu. Comparing the estimated maximizer with the true maximizer costs at most ε on each side of the ordering inequality, hence regret is at most 2ε. A predicted advantage above 2ε implies positive true advantage. The experiment does not establish this uniform error bound. For example, two commands with true values 0 and 1 can have exactly predicted endpoint codes and reversed goal distances if the endpoint metric ignores a transient first hit. Even zero endpoint error cannot ensure the right decision.

For each fixed threshold policy, the paired success difference X is in [−1,1]. Hoeffding gives P(mean X − E mean X ≥ t) ≤ exp(−nt²/2) for independent starts, conditional on fitted models. A union bound gives a simultaneous one-sided lower bound mean X − √(2 log(K/.05)/n). For 36 calibration choices and 192 starts, the penalty is 26.18 points. A separate pair of frozen test comparisons at n=256 costs 16.98 points. This screen is conservative and assumes independent roots and fixed rules. The prior use of these episode pools makes this an illustrative calculation. A threshold selected by the empirical rule has no automatic safety certificate.

| Decision | Hits by 25 | Hits by 50 | SR | Rescues / losses vs A | Changed commands |
|---|---:|---:|---:|---:|---:|
| A original host | 190 | 207 | 80.86% | 0 / 0 | 0 |
| Host distance rerank | 190 | 208 | 81.25% | 1 / 0 | 45 |
| B ordinary regression | 188 | 211 | 82.42% | 10 / 6 | 168 |
| C within pose | 191 | 209 | 81.64% | 8 / 6 | 159 |
| D crossed | 188 | 214 | 83.59% | 14 / 7 | 177 |
| E guarded crossed | 190 | 212 | 82.81% | 7 / 2 | 121 |
| G reversed | 187 | 212 | 82.81% | 8 / 3 | 159 |
| Forced host value | 159 | 199 | 77.73% | 10 / 18 | 217 |
| Forced CPA value | 160 | 198 | 77.34% | 10 / 19 | 211 |
| H selective host value | 190 | 207 | 80.86% | 0 / 0 | 0 |
| **F primary selective CPA** | **190** | **207** | **80.86%** | **0 / 0** | **0** |

Calibration never achieved a positive net gain for F. At threshold zero it gained two and lost five. C and G tied at +1 calibration success. The first listed comparator C achieved 205/256 as a selective policy. No model passed the simultaneous screen. F versus selective C was +0.78 points, paired bootstrap 95% interval [−1.17, 2.73]. The forced CPA value model had mean within-menu AUC .819 on mixed-outcome menus and pooled calibration error .090, versus .816 and .087 with host features. Accurate average ordering can coexist with harmful top choices.

Direct D was secondary. Its +2.73 points over A had a paired 95% interval [−0.78, 6.25] and exact two-sided sign p=.189. The respective D/A counts were 71/67, 76/76 and 67/64. Versus C its interval was [−0.78, 4.69] points. E gained 1.95 points over A [−0.39, 4.30]. Intervals resample starts within fixed host strata 10,000 times. They do not quantify uncertainty over new training runs or correct for exploring secondary comparisons.

![Changes in choices](decisions.png)

![Risk and calibration](calibration.png)

![First rescue and first loss by test ID](examples.png)

[All decisions](decisions.csv) · [Hits](hits.csv) · [Per-fit outcomes](summary.csv) · [Primary intervals](intervals.csv) · [Secondary contrasts](secondary.csv) · [Cost](cost.csv) · [Calibration](calibration.csv) · [Thresholds](thresholds.csv) · [Ranking](ranking.csv) · [Reliability](reliability.csv) · [Coverage](coverage.csv)

### 6. Check stability and decide

The independent batch-one audit reproduced all 256 first plans exactly. It checked 807 distinct start-command pairs including their measured states at step 25. The primary results were unchanged. A change in continuation batching changed one guarded distance success to a miss. All scenes passed the identity, shared-command and relevant control checks. Ten original CEM prefixes exceeded the nominal unit box, including test ID 172. The host commands stayed exact. On one fitting start, ID 497, the ordinary sampler exhausted its attempts. The worker resumed with clipped jitter alternatives and the exact host prefix preserved. The largest absolute prefix coordinate was 1.221.

**Post hoc continuation check.** With the first plan fixed we scored seven rules on the same 256 starts using batch one and the original plus three new coupled continuation noise draws. The 7,168 method records reuse repeated commands and first hits. Their independent unit remains the start. D scored 213, 211, 209 and 208. A scored 207, 207, 209 and 206. G scored 211, 210, 209 and 208. Averaging within start before bootstrapping gave D minus A +1.17 points [−1.76, 4.20], D minus C +0.88 [−1.56, 3.52], D minus G +0.29 [−2.05, 2.64]. E minus A was +0.39 [−1.37, 2.15]. This evaluates sensitivity to the continuation, holding the first CEM sample and training fits fixed.

![Continuation sensitivity](stability.png)

[Batch-one check](single.csv) · [Draw-level counts](replicates.csv) · [Paired intervals](stability.csv) · [Underlying decisions](draws.csv)

| Frozen requirement | Observed | Decision |
|---|---|---|
| F gains at least 3 points vs A | 0 points | Fail |
| Simultaneous lower bounds positive vs host and comparator | Both negative | Fail |
| E object interaction error falls at least 15% | 16.0% | Pass |
| E angle action-effect R² increases by at least .10 | +.0036 | Fail |
| E pusher action-effect R² falls by at most .02 | −.0040 | Pass |
| Specific improvement over C | C had lower interaction error and direct control differences remain uncertain | Unestablished |

**Implication for the paper.** The experiment distinguishes inadequate prediction of a represented translation from weak linear access to a small angular response. The strongest falsification is that reversing the conditioning target worsened interaction error while preserving most downstream gains. It would be premature to attribute the gains to incumbent removal. Full modified native replanning, transfer and Cube were conditional and remain closed.

The next useful test would hold the planner fixed and compare measured-frame access to changes in goal-relevant pose across early features and the projected code, using fresh starts and a matched random-feature control. Only if earlier features recover a decision-relevant signal lost at projection would an encoder intervention test the title's mechanism. Otherwise the evidence favors studying prediction or goal-cost mismatch. Do not tune more thresholds on these starts.
