---
title: "Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment"
date: "Preservation and contact-sensitive prediction · 19 December 2026"
fontsize: 10pt
geometry: margin=0.86in
colorlinks: true
urlcolor: teal
header-includes:
  - \usepackage{microtype}
  - \setlength{\parindent}{0pt}
  - \setlength{\parskip}{5pt}
---

## Decision for review

**Keep visual training paused.** The observable response target detected information missing from the code. A constrained update reduced the measured deficit while lowering object readability. The frozen forecast improved average endpoint accuracy and still selected worse actions on average. These results separate three questions that are easy to conflate when studying incumbent lock-in.

1. Can the state predict a switch in how an action affects the scene?
2. Can the encoder acquire that information while preserving arm competence and object position?
3. Does the forecast use the information to select actions that move the object toward the goal?

| Predeclared diagnostic | Estimated change | Paired 95% interval |
|:--|--:|--:|
| Full-view advantage over constant, $10^{-3}$ | +0.593 | [0.517, 0.671] |
| Code risk minus full risk, $10^{-3}$ | +0.241 | [0.196, 0.289] |
| Extra risk reduction vs dense, $10^{-6}$ | +0.427 | [0.227, 0.655] |
| Extra object $R^2$ vs dense, $10^{-3}$ | −0.256 | [−0.389, −0.118] |
| Weighted minus direct, all endpoint error | −0.00658 | [−0.00934, −0.00389] |
| Same contrast, contact endpoint error | +0.01272 | [−0.00144, 0.02695] |
| Same contrast, balanced regret | +0.02350 | [0.00364, 0.04137] |

**What this supports.** A controller can lose action-relevant information even when it preserves a good arm representation. The present experiment establishes a finite-readout deficit under a specific logging distribution. It supplies no evidence that CPA has broken lock-in or improved downstream control over equally equipped H1.

**Scope.** All results concern archived development seeds 11200–11215 with new synthetic episodes. No new visual data, training, donor enrollment or confirmation. Throughout, C10 denotes the archived protected CPA checkpoint with a level objective. H10 denotes the matched protected H1 checkpoint. These are width-three models. Neither is the original unprotected H1 baseline. The six-step protocol, measured decisions, code, paired rows and fitted heads accompany this report.

\newpage

## 1. Replay and the preservation bottleneck

We reconstructed the original 150-step H1 prefix and all 450 CPA continuation updates, including Adam moments, per-replica clocks, auxiliary EMA state, projection and rejection. Each of the 16 C10 final parameter sets matched the archive with maximum absolute error zero. The arm and object readouts also matched exactly. We captured the last proposal before verification. The normalized diagnostic separately replays both directions at the final checkpoint, matching archived probe changes within $10^{-9}$.

The ordinary Adam proposal had already passed the first guard check on every seed after projection. An independent predictor step therefore made no difference there. Dense search compared zero, 64 fractions and additional powers of two on the projected segment. It required nonpositive first-order base change and selected the lowest response risk on separate acceptance episodes. Its mean scale was .25. Allowing the full predictor step at that encoder improved one-step latent MSE from .014247 to .014241.

![](figures/01_step.pdf){width=100%}

The proposed step left more guard slack on average. The highest exact guard was .014999958 and the highest independent score .0165594, under .015 and .03 respectively. Fifteen proposals were selected. Seed 11214 reverted to the ordinary encoder step. The resulting 6.25% fallback fraction exceeds 5% if counted as rejection. A one-step fallback is distinct from the planned longitudinal rejection rate.

For Adam the program improved response risk by $4.27\times10^{-7}$ relative to dense search, about 0.18% of the measured code gap. At common length the gain was $4.29\times10^{-7}$ while object $R^2$ changed by $-2.25\times10^{-4}$. The normalized version versus dense gave $+2.40\times10^{-7}$ and $-2.83\times10^{-4}$ respectively. Refining the step alone did not resolve the conflict.

\newpage

## 2. What the conditional response measures

Write the projected transition before command $a$ as $\Delta x=b+(A+cB)a$. Let $X$ be the observed state, $c$ a pre-command binary switch and $a$ an independent zero-mean command with identity covariance. For fixed training-only projection $U$, drift fit and command coefficient fit, define

$$T=U^\top(\Delta x-\hat b(X)-\hat D a)a^\top,\qquad Z=f_W(X).$$

Let $p=E[c]$, $q(X)=E[c\mid X]$ and $D=A+pB$. The drift term vanishes after multiplying by the independent command and averaging. Thus $J_X=E[T\mid X]=U^\top[(q-p)B+D-\hat D]$. By nesting, $J_Z=E[J_X\mid Z]$. The residual $T-J_X$ is orthogonal to $J_X-J_Z$. Expanding the squared Frobenius risk gives

$$R^*(Z)-R^*(X)=E\|J_X-J_Z\|_F^2=\|U^\top B\|_F^2 E[\operatorname{Var}(q\mid Z)].$$

The constant coefficient error cancels. This population statement assumes unrestricted predictors. Estimated risks additionally depend on the feature class, regularization and sample size. Eight training PCs summarize the 32 observations in the primary full-view fit. They need not contain the exact noisy code. The observed gap cannot be read as an estimate of mutual information.

![](figures/02_signal.pdf){width=100%}

The constant, eight-PC, C10 and H10 risks were .068400, .067807, .068049 and .068056. Full-view and missed-signal lower bounds were .000528 and .000203, both positive. Their mean difference ratio implies a 40.7% loss of the fitted advantage. Raw 32-dimensional ridge achieved .068187. Shifted commands gave .068466, plain displacement .068418 and a direct interaction fit .067807. The last matched the moment fit within uncertainty. This weakens any claim of a unique estimator advantage.

\newpage

## 3. Guarded optimization and a limit on the claim

Let $W$ use input-by-code orientation, $V$ the prefix teacher and $C,S$ the fit and score moments centered on the fit fold. Put $K=W^\top CW+\rho I$, $D_f=K^{-1}W^\top CV$, $F_f=S^{1/2}(V-WD_f)$ and $\rho=10^{-5}$. Differentiating the normal equations yields

$$dD_f=K^{-1}[dW^\top CV-(dW^\top CW+W^\top C dW)D_f],$$
$$dF_f=-S^{1/2}(dW D_f+W dD_f).$$

The full matrix derivative preserves every singular direction in the local constraint. Normalize the positive Adam RMS diagonal by its mean and floor at .05 to obtain $H$. For ordinary step $d_0$, profiled gradient $g$ and clipped base gradient $b$, solve

$$\min_d g^\top d+\tfrac{\mu}{2}\|d-d_0\|_H^2,\quad
\|F_f+dF_f[d]\|_2\le\sqrt{.015},\quad \|d\|_H\le r,\quad b^\top d\le0.$$

The preconditioned slope and radius set $\mu=\|H^{-1/2}g\|/r$. The two-fold response loss differentiates through standardization, quadratic features and the ridge solve, swapping fit and score episodes. Subtracting the frozen reference has zero derivative. The linearized problem is convex. SLSQP supplies numerical candidates using a leading singular subgradient. Ties can affect the solver. Feasibility of zero at the initial point gives no guarantee about a proposed finite move.

We require predicted improvement, lower acceptance risk than the safe baseline and exact refitted checks. Up to two radius halvings precede fallback. All trials use immutable snapshots. No candidate mutates optimizer or EMA state. This tests a local update, leaving long-run moment dynamics unresolved. The ordinary trainer handles rollback during exact replay.

**Compute controls.** Dense screening used 70 fractions and averaged 1.16 s per Adam seed. The program added .091 s. A secondary comparison with the same gradient and verification cap gave simple projection and spectral risk reductions of .313 and .420 in millionths. The object changes were −.289 and −.260 in thousandths. A .15 s incremental deadline reverted one seed per method. Simultaneous intervals for both differences include zero. These are local CPU timings with shared preparation excluded.

**Counterexample.** Suppose the retained variable is arm position, and two independent object coordinates are position and a separate switch cue. Replacing a position slot with the cue can drive the missing-switch risk to zero at constant arm error while discarding position. A contact-dependent transition can therefore be predictable even when goal distance is undecodable. The observed signs are compatible with this mechanism. They do not establish that it occurred.

\newpage

## 4. Forecasting before the command

For the isolated coordinate $o_{j+1}=\phi o_j+c_j B_o a_j+\xi_j$, suppose innovations have conditional mean zero and future logged commands are independent of the state history. Let $J_j=E[T_j\mid Z_0,a_{<j}]$. Iterating conditional expectations gives

$$m_5=\phi^5 E[o_0\mid Z_0]+\sum_{j=0}^4 \phi^{4-j}(U^\top\hat D+J_j)a_j.$$

Here the projected fixed action component is zero in the ideal object channel. For start error $e_0$, response errors $e_j^J$ in operator norm and misspecification $r_j$, the triangle inequality gives

$$\|\hat m_5-m_5\|\le |\hat\phi|^5 e_0+
\sum_j |\hat\phi|^{4-j}
(e_j^J\|a_j\|+|\hat\phi-\phi|\|m_j\|+\|r_j\|).$$

Mixing leakage, state-dependent logging and conditional innovations enter $r_j$. The learned persistence averaged .99096 against simulator .995. A large command amplifies response error. This bound concerns conditional means. With a uniform expected-cost error $\epsilon$, minimizing estimated cost has regret at most $2\epsilon$ relative to the best expected candidate by adding and subtracting its predicted cost. Average endpoint error supplies no such uniform bound.

![](figures/03_contact.pdf){width=100%}

The prefix head masks the current and subsequent actions. A positive weight computed from the prefix leaves the unrestricted squared-risk optimum unchanged by conditioning. Finite networks can still allocate capacity differently. We used opposite-fold strength, capped at the 95th percentile, then normalized for training. Window resampling uses mean weight across commands, a distinct control that can depend on later prefixes.

The first and fifth command contact average precisions were .0565 and .0478. The strongest decile on command one contained only 2.88% contacts. A centered response norm is neither a signed gate nor a calibrated probability. These results challenge its use as a contact weight.

\newpage

## 5a. Acquisition, recovery and specificity

![](figures/04_acquisition.pdf){width=100%}

**The acquisition check failed.** These encoders already had partial object readability at step 600. Panel A gives the history of all 16 checkpoints. Panel B estimates one counterfactual step at the end of the training stream. Reading this as recovery after a documented collapse would require observing high readability, two low readings with preserved arm competence, followed by sustained reacquisition. The planned width-four arm enrolled zero donors because the prerequisites failed. Recovery time, survival curves and sustained recovery are unestimated.

### Can the target be called object-specific?

| Synthetic intervention | Constant minus full risk | Code minus full | Object overlap |
|:--|--:|--:|--:|
| Standard | +.000593 | +.000241 | 99.956% |
| No contact | −.000131 | −.000107 | 44.95% |
| Always contact | −.000138 | −.000110 | 45.45% |
| Varying arm gain | +.039252 | +.039595 | 0.026% |
| Second actuator | +.000234 | −.000048 | 99.95% |
| Matched distractor innovations | −.000171 | −.000140 | 0.150% |

The standard simulator has two arm, two object and four nuisance coordinates mixed into 32 noisy measurements. In the matched stress case the nuisance dynamics instead share the arm's .92 persistence and .05 innovation scale. This removes the reliable four-quiet-mode separation. The gain intervention varies arm actuation with a pre-command nuisance. It selects an almost pure arm subspace (99.97%). The slow second actuator acts on distractors and leaves an object-aligned filter in this variant.

The full view detects changing actuation under both gain and standard conditions. The switched body is unidentifiable from response strength alone. In the constant-switch controls a forced two-dimensional filter has arbitrary overlap. Finite-sample estimation cost can make a fitted gap negative. Stress fits use 64 episodes per split versus 256 in the primary case, so absolute magnitudes also reflect different sample sizes.

\newpage

## 5b. Contact, coverage and physical decisions

The forecast consumed frozen three-dimensional codes. All heads used two 64-unit hidden layers, 400 Adam steps at .003 and batches of 256. The direct head predicted endpoint contributions from prefixes including the current command. The response head predicted a matrix before that command. Both used the same linear start decoder and estimated persistence. We fit a constant isotropic Gaussian scale by unweighted likelihood on separate episodes and used 64 shared antithetic draws for expected Euclidean cost. A constant scale cannot capture contact-dependent tails.

| CPA policy | Balanced regret | Hit | Contact | Near | Far | Arm travel |
|:--|--:|--:|--:|--:|--:|--:|
| Whole code | .25738 | 2.15% | .4818 | .2393 | .0510 | .3154 |
| Direct | .32440 | 2.28% | .6500 | .2685 | .0547 | 1.0615 |
| Uniform | .34824 | 2.02% | .7090 | .2734 | .0623 | 1.2271 |
| Resampled | .35558 | 2.08% | .7088 | .2927 | .0653 | 1.2262 |
| Weighted | .34789 | 1.95% | .7076 | .2735 | .0626 | 1.2165 |
| Weighted within four | .25324 | 3.84% | .4701 | .2386 | .0510 | .3730 |
| Filter + simulated futures | .07235 | 20.77% | .1174 | .0878 | .0119 | .9251 |
| Physical + simulated futures | .06571 | 22.20% | .1052 | .0805 | .0114 | .7505 |

![](figures/05_rank.pdf){width=100%}

Regret subtracts the best realized distance among 32 shared five-command sequences. Each seed contributes 32 contact, 32 near and 32 far starts with goal distance .50. A hit ends within .20. The two privileged comparisons select by averaging 128 fresh futures, so realized regret can remain positive. The weighted top choice predicted 4.28% success against a fresh-future frequency of 2.08%. Whole-code shortlisting kept 160 of 565 reachable banks. It improved observed hit rate here but discarded 405 opportunities. Arm travel still exceeded whole code by .058, above the .02 margin.

\newpage

## 5c. Attribution and guardrails

![](figures/06_contrasts.pdf){width=100%}

**Matched alignment.** Balanced weighted regret was .34789 under CPA and .34474 under H1. The CPA minus H1 difference was +.00315 [−.00365, .00994]. Subtracting their direct-forecast gap gives +.00105 with simultaneous interval [−.01585, .01795]. A CPA-specific benefit would require the interaction to be credibly negative. This is a frozen two-factor comparison. The optimizer factor was withheld.

| Natural starts | Regret | Hit | Arm travel | Mirror benefit |
|:--|--:|--:|--:|--:|
| CPA whole | .09175 | .33% | .3195 | .0042 |
| CPA direct | .09915 | .65% | 1.1367 | .0323 |
| CPA weighted | .10448 | .52% | 1.2784 | .0310 |
| H1 weighted | .10368 | .52% | 1.2869 | .0297 |
| CPA shortlist | .08963 | .26% | .3743 | .0122 |

Natural starts use 96 separately sampled tasks per seed. Against direct, weighted natural regret increased by .00533 [−.00180, .01266]. Noninferiority within .005 was unestablished. Balanced arm movement increased by .1551 [.1190, .1906]. On balanced starts the weighted score changed 98.63% of whole-code choices. Mean excess distance over whole code among the worst five tasks per seed was 1.184. Mirror benefit measures how much better each selected action performs on its own goal than on the opposite assignment, averaged both ways. It was positive at .1525 but did not prevent substantial physical loss.

**Fallback audit.** Logged validation episodes chose a conservative displacement threshold using the static current observation as comparator. On both evaluation panels it returned the original whole-code choice on every C10 task. Its apparent preservation is explained entirely by zero effective overrides. This is a failed deployment rule. Logged transitions cannot validate unexecuted candidate outcomes.

\newpage

## 6. Decision, uncertainty and implications

![](figures/07_flips.pdf){width=100%}

Balanced CPA weighted and direct achieved 30 and 35 successes out of 1,536. Six were shared. Weighting within the structured family also fell short of uniform training on average contact error (.84313 vs .84221). The weighted forecast reduced overall error relative to direct (.66408 vs .67066) and improved Gaussian negative log likelihood (1.665 vs 1.684). Contact-start error rose from .83041 to .84313. The interval includes zero. The proposed forecast failed both required improvement tests.

**Exploratory start substitution.** We replaced only the projected initial state with the current observation, keeping all trained weights, residual scales and command banks fixed. Weighted mean error fell to .18157 and contact error to .68104, versus .22367 and .68682 for direct. Balanced regret still averaged .32068 vs .30524. The difference +.01544 [−.00572, .03728] remains uncertain. Before substitution the selected net command norm averaged 4.02 for weighted, 3.51 for direct and 2.79 across the bank. The change isolates a large start-estimation burden. It leaves the decision error unresolved.

**Inference.** Paired seed bootstrap with 30,000 resamples supplies two-sided 95% intervals and the frozen one-sided 5% decision bounds. The 157-contrast simultaneous analysis uses the 95th percentile of the largest absolute standardized bootstrap deviation. It includes descriptive follow-ups. The risk and readout directions versus dense survive this adjustment. The balanced regret increase versus direct does not. These are exploratory development estimates with repeated use of the same 16 training seeds.

**Decision.** Withhold the joint factorial, width-four donor study, calibration and confirmation. The +.10 object gain and .020 regret reduction against ordinary H1 remain untested here. Keep the original paper question. A useful methodological advance must preserve absolute goal-relevant state while learning the signed effect of actions and improve decisions under matched movement. Current evidence supports the diagnostic distinction. It does not support a successful CPA rescue, a novel optimizer advantage or visual transfer.
