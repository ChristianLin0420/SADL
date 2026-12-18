---
title: "Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment"
date: "Selective conditioning and calibration · 18 December 2026"
fontsize: 10pt
geometry: margin=0.86in
colorlinks: true
urlcolor: teal
header-includes:
  - \usepackage{microtype}
  - \setlength{\parindent}{0pt}
  - \setlength{\parskip}{5pt}
---

## Research question and decision

Can a world model make room for the object that moves only on contact, retain its arm representation and use the object to select better actions? This study tested two links in that claim. First, we measured what ordinary conditioning removes. Second, we tested whether a scorer trained on observable outcomes can exploit the remaining signal.

**Keep visual training paused.** The estimated response subspace restored more signed alignment along the arm and reduced it along the object. The proposed selective update did not improve on the ordinary update. For the existing CPA encoder, a learned scorer improved its logged target but increased physical regret on both new panels.

| Test | Paired estimate | Interpretation |
|:--|--:|:--|
| Object alignment removed above shifted history | +.005607 | Detectable, small |
| Extra object $R^2$ from a feasible selective step | $- .000041$ | Launch criterion failed |
| Projected cost change on logged starts | $- .09131$ | Observable gain |
| Physical regret change on balanced starts | +.06946 | Worse |
| Physical regret change on natural starts | +.01755 | Worse |

The primary unit is the archived training seed. All differences use the same seeds and banks within an evaluation. Lower cost and regret are better. The logged and physical panels have different goal distributions. We also replayed the actual logged choices under alternative metrics, holding the actions fixed.

### Execution of the six-step protocol

1. The mechanism screen passed removal and feasibility, then failed the required comparative update.
2. We implemented the moment and tested theory and derivatives. The conditional training branch stayed closed.
3. We audited existing recovery records and capacity. No prospective donors entered treatment.
4. We fitted and audited action scorers on four frozen encoders.
5. We estimated the available contrasts. A selective encoder effect and its interaction remain unmeasured.
6. We checked the ledger, froze the results and stopped before fresh training seeds, confirmation or images.

All findings here concern synthetic dynamics. The title remains the research hypothesis. The current evidence does not establish the full claim.

\newpage

## 1. What command conditioning subtracts

Two arm coordinates follow an AR(1) with persistence .92, command coefficient .35 and noise .05. The two object coordinates have persistence .995, the same coefficient multiplied by a contact indicator, and noise .01. Four distractors have persistence .2 and noise 1.5. A fixed orthonormal map embeds these in 32 noisy observations. The scarce task has three latent dimensions, arm-biased initialization and roughly 5% contact.

Let $x,y$ denote consecutive observations, $h$ the preceding command history excluding the action between them, and $G=E[hh^\top]$. Write $\mathcal S(D)=D+D^\top$. Define

$$S=\mathcal S(E[xy^\top]),\quad N=E[xx^\top+yy^\top],\quad
M=\mathcal S(A^\top G B),$$

where $A^\top h,B^\top h$ are linear forecasts. At the population least-squares solution the two residuals are orthogonal to history, so their symmetric cross moment is $S-M$. Finite ridge and cross-fitting break the exact sample identity. We fit on two independent 128-episode sets, average the two cross-fold products and evaluate on 64 different episodes. Separate shifts across episodes give the null. The same estimator enters both competing steps.

![](figures/01_history.pdf){width=100%}

**Figure 1.** Per-axis signed traces. Recent means at least one contact in the preceding history. These are global linear forecasts evaluated in each stratum. They do not estimate the effect of intervening on contact. The history signal increases with lag even outside recent contact.

For ten commands, the removed true object trace is .005602 of 1.341635, about **0.42%**. The arm trace removed is 1.18507. The object excess over shifted histories is .005607, with paired 95% interval [.004184, .007179]. Detection alone tells us little about how much useful signal is recoverable.

\newpage

## 2. Selective alignment and estimation error

Use an independently estimated rank-two response basis $U$. The archived estimator uses cross-products of one- and five-step residual responses to command and state interactions. It compares its second eigenvalue with shifted controls and checks subspace agreement on separate data. Both replication checks passed on all 16 scarce seeds. We use fold zero for the basis. Physical axes enter diagnostics only.

For $P=UU^\top$ and $Q=I-P$, set $F=S-QMQ$. For $u=Pu$, $v=Qv$,

$$u^\top F u=u^\top S u,\quad v^\top F v=v^\top(S-M)v,\quad
u^\top Fv=u^\top Sv.$$

Relative to ordinary CPA the change is $PMP+PMQ+QMP$. Only the first term is confined to the estimated response span. A positive trace there can coexist with a negative trace on the true object. For instance take $M$ supported only on the arm with unit mass and rotate the estimated object axis by $\eta$. The true object entry of $M-QMQ$ is $-\sin^2\eta\cos^2\eta$. An exactly aligned projector and an object in the kernel of $M$ give zero change.

**Stability.** Add and subtract $\widehat Q M\widehat Q$ and telescope the two outside factors. Orthogonal projectors have norm at most one. In operator norm,

$$\|\widehat F-F\|\leq\|\Delta S\|+\|\Delta M\|+
2\|M\|\|\widehat P-P\|.$$

Encoding multiplies the bound by at most $\|W\|^2$. For a full rank unnormalized basis $B$ perturbed by $D$, the sine of the largest principal angle is at most $\|D\|/(\sigma_{\min}(B)-\|D\|)$ when the denominator is positive. Project $(B+D)v$ off the old span and bound its length below before normalization. Thus whitening can amplify small errors. For a whitening map $L$ and aligned raw basis $V$, take $B=LV$ and bound $\|D\|$ by $\|\Delta L\|\|V\|+\|\widehat L\|\|\Delta V\|$. If covariance eigenvalues in both estimates exceed $m>0$, the inverse square-root resolvent integral bounds $\|\Delta L\|$ by $\|\Delta C\|/(2m^{3/2})$ for symmetric whitening. A weak eigengap can also destabilize $V$.

**Observed failure.** The mean maximum angle was 15.27 degrees. The mixed block had Frobenius norm .346. The change along the filter was +.05981, along the arm +.10139 and along the true object **−.04158** [−.05571, −.02846]. Replication established repeatability of an estimated direction. Its physical specificity was insufficient.

\newpage

## 3. When selective conditioning can change stability

Consider independent stationary unit-variance modes $a'=pa+bu+\xi$ and $o'=qo+cv+\zeta$, with independent unit commands and innovations of variance $1-p^2-b^2$ and $1-q^2-c^2$. Set $p=.90,q=.92,b=.40$. This example assumes a known object projector. Constant action coefficients do not identify a switched actuator. The example isolates the objective from the estimator.

For history length $h$, the command-explained variance of the arm is $b^2\sum_{j=0}^{h-1}p^{2j}$. The next forecast multiplies the current forecast by $p$. Thus ordinary conditioning gives

$$r=p(1-b^2\textstyle\sum_{j<h}p^{2j}),\qquad
t=q(1-c^2\textstyle\sum_{j<h}q^{2j}).$$

Use $h=0$ for H1, $h=10$ for CPA, and reset only $t=q$ for ideal selective CPA. Write $z=s(a\cos\theta+o\sin\theta)$ and predict $z'$ with $wz+du+ev$. Minimizing prediction error gives $w=p\cos^2\theta+q\sin^2\theta$, $d=sb\cos\theta$, $e=sc\sin\theta$. With $x=\cos\theta,y=\sin\theta$, the profiled objective for $0<s<1$ is

$$\begin{aligned}
J={}&s^2[1-(px^2+qy^2)^2-b^2x^2-c^2y^2]+(1-s)^2\\
&+.1[.1s^2-s^2(rx^2+ty^2)/(2s^2+.1)]
+.05[1-s^2y^2/(s^2+.001)] .
\end{aligned}$$

The last term profiles a ridge decoder of the ideal object. It is a model of retention. The arm-only point has $\theta=e=0,w=p,d=sb$. Its scale solves

$$1-p^2-b^2+.01-.01r/(2s^2+.1)^2+1-1/s=0.$$

The left side is strictly increasing here. The root is .963715 for H1 and .962108 for both conditioned variants. The angular derivative at zero vanishes by symmetry. The scale-angle cross derivative after head optimization vanishes as well. Profiling the nuisance block $A$ gives the angular Schur complement

$$K=2s^2[b^2-c^2-2p(q-p)-.1(t-r)/(2s^2+.1)]-.1s^2/(s^2+.001).$$

A positive nuisance block and negative $K$ give a saddle via the direction $(1,-A^{-1}H_{n\theta})$ in angle-first coordinates. A frozen predictor misses the $-2s^2c^2$ term. Off-diagonal estimated moments can produce a nonzero first derivative, invalidating stationarity at the same point.

\newpage

## 4. The ideal saddle and the observed update

![](figures/02_update.pdf){width=100%}

**Figure 2.** Left, the ideal example depends on actuation strength. Right, paired pointwise 95% intervals for the one-step object advantage. The last three rows use a common step length and different projectors. The true axes require privileged information.

At $c=.20$, H1, CPA and selective CPA have $K=.054239,.008998,-.009444$, respectively. Holding the predictor fixed yields **+.064608** for selective CPA. In float64, the full gradients are below $10^{-11}$ and the smallest nuisance eigenvalue exceeds 1.37. Both profiled perturbations of size .0003 lower selective loss by about $4.25\times10^{-10}$. Centered differences agree within $10^{-7}$. At $c=0$ the two conditioned curvatures coincide. At .18 both are positive and at .22 both are negative.

For an ideal arm decoder the remaining arm error is $\sin^2\theta$. A .015 allowance leaves zero interior. On its positive local boundary feasible angular velocities are nonpositive. The inward derivative at $c=.20$ is +.00115 for selective CPA at fixed scale with the head profiled. At zero allowance the arm-only angle is locally isolated, even though the constraint derivative vanishes. An exact gradient at a stationary saddle stays zero in deterministic gradient descent. Negative curvature describes a possible response to perturbation.

### Gradient used in the archived screen

For fixed $F,N$, set $B=WFW^\top$, $V=WNW^\top$ and $D=(V+.1I)^{-1}$. The energy is $-.5\,\mathrm{tr}(BD)+.05\,\mathrm{tr}(V)$. Since $dD=-D(dV)D$,

$$\nabla_W E=-DWF+(DBD+.1I)WN.$$

Both temporal legs contribute. Detaching the coefficients of $dB,dV$ gives the exact first derivative with current moments. Replacing the coefficients by exponential averages changes the direction. All curvature checks differentiate the actual solve. The EMA diagnostic reconstructs moments at fixed weights over 16 batches with cosine mixing from .5 toward .05. It cannot recover optimizer history.

\newpage

## 5. Paired feasibility and the stopping rule

The 16 archived seeds 11200–11215 began from biased width-three H1 prefixes. H1 uses one-step PEIRA and SVReg. Protected models include a common predictor interaction and a guard on prefix scores. C00 uses ten-command conditioning, C10 adds retention and H10 matches the protection and retention without conditioning. The archived C10 fit used in-batch conditioning. Here we compare two independently fitted moment estimators at the same checkpoint.

For each direct alignment gradient, normalize the descent step to .003 in Frobenius norm. Apply two passes of linearized half-space corrections on the archived guard folds. Halve until both exact errors are within .015 up to $10^{-8}$ and the arm probe drops at most .001. Use separate 128-episode probe-fit and scoring sets. Arm readout participates in feasibility, so these are development probes. An infeasible step counts as zero. No object score selects a step.

| Direction at C10 | Mean accepted length | Arm change | Object change |
|:--|--:|--:|--:|
| Unconditioned H1 | .003000 | −.000058 | +.000062 |
| Shuffled history | .003000 | −.000059 | +.000062 |
| Ordinary CPA | .002193 | −.000192 | +.000231 |
| Selective CPA | .001645 | −.000147 | +.000191 |
| Random rank two | .002512 | −.000197 | +.000234 |
| Shifted response | .002900 | −.000065 | +.000076 |

**Decision.** Both steps passed feasibility in 16/16 seeds, exceeding 12. The paired bootstrap with 30,000 resamples required positive one-sided 95% lower bounds for both mechanism contrasts. Removal passed at +.004380. Selective minus ordinary object gain was −.00004054 [−.00009428, +.00001223], with lower bound **−.00008560**. This fails the rule. It does not establish a harmful population effect. EMA gave −.000032 and the earlier prefix gave +.000042 [−.000012, +.000091].

Post hoc, we shrank the four unprojected directions to the same feasible length within seed. The estimated filter gave +.000021 [−.000015, +.000051], true axes +.000020 [.000008, .000031] and the one-step filter +.000025 [.000010, .000040]. Step length matters. These tiny, exploratory differences cannot replace the primary test or predict a training curve.

\newpage

## 6. Capacity, ambiguity and recovery

Let $X$ be centered observations on one guard scoring half divided by $\sqrt n$. Let $A,O$ be the two centered arm and object target pairs with unit-norm columns. For the projector $L$ onto a width-three code on this sample, optimal in-sample arm and object scores are $\|LA\|_F^2/2$ and $\|LO\|_F^2/2$. Write $T=XV$ for the $r$ retained prefix columns.

If the worst-direction residual variance is at most .015 then its trace is at most $.015r$. Re-centering and optimizing an in-sample decoder can only reduce this residual, giving $\|LT\|_F^2\ge\|T\|_F^2-.015r$. Add nonnegative multiples of these retention and arm constraints. For arm floor $a$, using $P_X$ for projection onto the column space of $X$, we obtain

$$R_o^2\le\frac12\sum_{i=1}^3 \sigma_i^2
\left(P_X[\sqrt t A,\ O,\ \sqrt b T]\right)-ta-\frac b2(\|T\|_F^2-.015r).$$

Indeed, the projected energy of the concatenation is at most the sum of its top three squared singular values. Minimize over $t\in[0,3]$, $b\in[0,4]$ on a .05 grid. Every grid point is an upper bound. The relaxation grants an optimal intercept and decoder and requires only one scoring half.

| Arm floor | Arm alone | Arm and guard |
|:--|--:|--:|
| .921891 | .67213 | .61731 |
| .970000 | .61338 | .60212 |

These seed-mean optimistic ceilings leave room relative to the archived H1 object score of .3860 for a .10 improvement. Mean .70 exceeds the guard-aware bound in this finite design. Held-out probes and other widths require separate evidence.

**Specificity checks.** Mean filter angle increased to 16.73 degrees with persistent background. For a second slow switched actuator it reached 81.15 degrees with only 2/16 active screens. Without contact it was 73.76 degrees with 1/16 active. Raw inactive-filter diagnostics expose ambiguity. Deployment would revert to ordinary conditioning when inactive. Width and initialization alone leave this observation-level statistic unchanged on shared data. These checks cannot estimate selective training outcomes.

\newpage

## 7. What the existing recovery records resolve

![](figures/03_recovery.pdf){width=100%}

**Figure 3.** The left panel follows archived width-three means in arm–object space. Each point represents a training checkpoint. Overlapping error bars are descriptive. The right panel shows the measured fraction jointly readable on the old donor bank. Concentric points indicate identical rates. The shaded interval has no interior measurement.

### Acquisition versus recovery

The 16 width-three prefix histories never reached .70 object readability. An improved probe there would establish acquisition under competition. Calling that recovery would require evidence of prior readability followed by loss.

In the previous width-four screen, 68 out of 400 donors qualified on validation. On the fresh check seven already met both readout thresholds and 61 were below joint readability. We keep all 68. By update 50, all 68 in each of H1, H10 and C10 met both .70 thresholds. The same held at 150, 300 and 450. The first observed pair of consecutive successful checks for those initially below was 50 and 150. No record locates the first crossing inside (0, 50] or excludes temporary loss between measurements.

| Old method | Object at 0 | At 50 | At 450 | Joint at 450 |
|:--|--:|--:|--:|--:|
| H1 | .50942 | .99463 | .99491 | 68/68 |
| H10 | .50942 | .99470 | .99493 | 68/68 |
| C10 | .50942 | .99468 | .99491 | 68/68 |

The historical data do not distinguish recovery speeds. Since the new selective step failed, there was no treatment assignment, new donor cohort, dense early trajectory or prospective preservation test. The outcome for selective recovery is **unresolved**. A higher sample size cannot recover missing time resolution in these records.

\newpage

## 8. Can a frozen model choose better actions?

The independent audit uses four unchanged world models. The baseline minimizes predicted terminal latent distance to the goal after five commands. A strictly increasing transformation would preserve its ranking. We instead regress observable projected costs on the start, goal offset, predicted displacement, stepwise motion, interactions and gap from the baseline winner.

Each seed supplies independent episode sets of 512 for fitting, 256 for uncertainty, 512 for threshold tuning and 1,024 for audit. Each episode supplies 16 nonoverlapping action segments. Four episode-bootstrap regressions use RMS feature scaling, ridge 8 and nonnegative cost clipping. The only training outcome is the executed command sequence's terminal observed distance in the response basis. No simulator object coordinates enter the fit. Goals are new length-.50 offsets in that basis.

Let $b$ be the whole-code winner and $j$ the minimum ensemble-cost candidate. Override only for $m_b-m_j>\tau\sqrt{u_b^2+u_j^2}$. Each $u^2$ adds ensemble variance to residual MSE estimated in gap-by-spread quartile cells, with 32 global pseudo-observations. This width is a heuristic. It ignores covariance and has no guaranteed selected-action coverage.

### Logged estimator

Place the logged sequence at uniform index $J$ in a bank of 32 otherwise independent sequences from the same randomized law. For a frozen policy $\pi$, estimates $m$ and observed projected cost $Y_J$, define

$$\widehat V_\pi=m_\pi+32\,1\{J=\pi\}(Y_J-m_J).$$

Under exchangeability given the start, independent prospective goal and bank, $P(J=j)=1/32$ conditionally. The policy and scores must be blind to $J$ and the outcome, with future disturbances independent of placement. Taking conditional expectations leaves $m_\pi+E[Y_\pi]-m_\pi$. Paired differences use the same log. This argument covers this randomized design and projected cost. Feedback logging, unsupported goals or physical costs require other evidence.

The simulator stores logged commands in float32 and originally sampled alternatives in float64. For a matched-law sensitivity check we rounded all audit candidates to logger precision before scoring with the same frozen models. All baseline and selected indices agreed across the four models. This test addresses finite precision in the evaluation of a fixed policy.

\newpage

## 9. Why the logged improvement reverses

The shared H10/C10 tuning rule minimizes the paired projected change plus one seed standard error. Among $0,.125,.25,.5,1,\infty$, it chose zero. Its tuning score was −.08027 against −.07700 for .125. Zero requires strict improvement and keeps the original winner on ties. The logged audit covers 262,144 windows per model on identical banks.

C10 replaced 94.30% of logged-bank winners. Mean projected change was −.09131 [−.11114, −.07203], compared with the model-only estimate −.08087. H10 reached −.08941. Constant nonzero inverse weights give an effective count of 8,127 selected matches for C10, with 7,650 matches on changed choices. This is a weight diagnostic. Episodes and seeds still cluster the observations. Mean per-seed 99.5th percentile of absolute paired corrections including the prediction term was 7.25, maximum 63.99. Conditional episode SE was .00282, below the .010 target. Across-seed SE was .01032, slightly above it.

![](figures/04_proxy.pdf){width=100%}

**Figure 4.** Replaying the same logged banks with one new paired simulation per choice comparison gives projected change −.09206. The estimate minus replay is +.00075 [−.00409, +.00614]. Dropping background coordinates leaves −.09210. Dropping the arm from the residual gives **+.01652** [.01028, .02291]. Subtracting just its displacement gives +.01586. These are scoring diagnostics with choices fixed.

For physical interpretation, normalize the true object component of the synthetic goal offset to length .50. Object cost rises .01683 [.01027, .02356]. At contact, projected and physical costs rise .21985 and .23705. Outside initial contact they change −.10943 and +.00429. Only about 5.27% of starts were in contact. The favorable average comes from the common free-start regime. This physical mapping is privileged and diagnostic. It was unavailable to the scorer.

\newpage

## 10. Why a larger action bank can hurt

Let $\widehat\Delta$ be the predicted cost of the proposed winner minus that of the default. Let $\Delta_U,\Delta_o$ be the corresponding conditional expected projected and physical differences. If $|\widehat\Delta-\Delta_U|\le\epsilon$ and $|\Delta_U-\Delta_o|\le\delta$ on the selected pair, then

$$\Delta_o\le \widehat\Delta+\epsilon+\delta.$$

A strict switch below $-(\epsilon+\delta)$ improves physical expected cost on that event. Residual quantiles for random actions do not bound selected-pair errors. For instance, uniform individual errors at most $e$ would give $\epsilon=2e$. A simultaneous probability bound over 32 actions must account for 32 opportunities for error.

For observation mixing blocks $B_a,B_o$, the projected terminal displacement contains $U^\top B_a\Delta a+U^\top B_o\Delta o$ plus nuisance and noise. With no object change, an arm displacement in the projected goal direction alone can reduce distance. The reverse triangle inequality bounds this arm-induced shift by $\|U^\top B_a\|\|\Delta a\|$ per action. It gives no useful uniform small guarantee with unrestricted movement. The data show problems in both error terms.

![](figures/05_ranks.pdf){width=100%}

**Figure 5.** The lowest predicted cost is too optimistic. Independent simulator means use 128 trajectories per candidate, with shared shocks within comparisons. At two candidates, predicted, projected and physical changes are −.03348, −.01196 and +.00337. At 32 they are **−.09176, +.02782 and +.06839**. These are nested bank prefixes, rescored at each size because the raw gap changes.

The logged goals move within the learned subspace. Physical goals move the object while holding other target coordinates fixed. On the natural physical panel the estimated projected change is −.04904 and physical change +.01112. Balanced starts with frequent contact reverse even the projected gain. A better predictor of the old target alone cannot resolve this mismatch.

\newpage

## 11. Physical outcomes and attribution

Use 96 starts per seed, 32 five-action sequences, paired evaluation noise and length-.50 goals. Each balanced seed supplies 32 contact, 32 near and 32 far starts. Natural starts are independently sampled from the same simulator. Regret is final object distance minus the smallest realized distance in the same bank. Success means distance at most .20. Mirrored goals measure the advantage of matching commands to the correct goal. They do not increase the sample size.

| Balanced model | Whole regret | Selected regret | Whole success | Selected success |
|:--|--:|--:|--:|--:|
| H1 | .28225 | .32812 | 2.15% | 1.50% |
| C00 | .26107 | .33084 | 2.93% | 1.69% |
| H10 | .26242 | .32264 | 2.54% | 1.89% |
| C10 | .26233 | .33179 | 2.73% | 1.89% |

![](figures/06_risk.pdf){width=100%}

**Figure 6.** Every tested finite positive margin increased C10 mean regret. At margin 1 the override rate fell to 5.92% and regret was .27641. Infinity exactly restored baseline. One regressor alone reached .32894 and the unconditional ensemble .33205. The earlier structured CS scorer remains a historical negative control at .39039 versus .26797 with whole-code scoring on its own weights and older panel.

The right panel uses simultaneous 95% intervals from the maximum absolute standardized deviation over seven contrasts and 30,000 paired seed bootstrap draws. C10 regret rose .06946 [.02415, .11477] balanced and .01755 [.00498, .03012] natural. C10 minus H10 was −.00010 [−.00549, .00529] under whole scoring and +.00915 [−.00307, .02136] after calibration. Their difference was **+.00924** [−.00401, .02249]. Neither specificity nor synergy is established. The intended comparison involving selective CPA was conditional on launch. These estimates concern the four available frozen controls only.

\newpage

## 12. What happened on individual tasks

![](figures/07_paths.pdf){width=100%}

**Figure 7.** First discordant contact example of each sign in ascending seed and task order. Solid lines show the object. Dashed lines show the arm. The star is the goal and the disk is the success region. Reconstructed commands and endpoints were checked against the simulator. The two panels use separate spatial limits.

In task 5 the override moves the object within .09 of the target while the default ends .67 away. In task 0 the default reaches .14 and the override ends .80 away. Both outcomes are possible. Counts across all 1,536 balanced starts give the useful comparison.

* C10 changed 89.71% of decisions. It gained 25 successes and lost 38. The success change was −.85 percentage points [−2.23, +.54]. The bank contained a successful action on 35.42% of starts. Most of those opportunities were missed by both policies.
* Contact regret rose from .47560 to .65369, near regret from .25654 to .28470 and far regret from .05484 to .05696. Average movement grew from .31012 to .98050. The increase of .67038 [.57658, .76419] exceeded the .02 allowance.
* The mirrored-goal benefit rose from .01590 to .06837. A policy can respond to the goal and still choose worse actions. The mean of the five worst cost increases per seed was 1.044.
* On natural starts, C10 regret rose from .08526 to .10281, movement rose .70049 and 11 gains accompanied 15 losses. The .005 regret margin was not established. On the original panel, all 6,144 archived whole choices reproduced across models. C10 regret rose .26299 to .33845.

No variation met the combined downstream standard. The margin sweep is descriptive. We retained the rule chosen using only projected tuning outcomes.

\newpage

## 13. Scope of the paper claim

**What this adds.** The theory gives a restricted case where selective alignment changes the local type of an arm-only stationary point. It also identifies a failure mechanism for an inaccurate response projector. The empirical audit isolates two ways for an arm-dominated representation to look successful. It can restore alignment in a repeatable filter while reducing true object alignment. It can reduce a measured terminal distance by moving the arm while leaving the object behind.

**What remains open.** The same filters appear in both diagnostics. The evidence is consistent with a common source of error. There was no selective training intervention to establish that the projector caused an encoder-level downstream failure. These comparisons cannot establish a general theorem for contact dynamics, prove escape from lock-in, or demonstrate a CPA-specific planning advantage. No visual or external benchmark result follows.

### Recommendation

Keep the existing whole-code policy as the reference and retire this override for deployment. The decisive design question is whether an observable target can distinguish arm-only movement from contact-mediated object displacement. Before investing in visual training, require that ranking improvements survive an arm-motion control on held-out choices, transfer to true object costs and exceed both matched H1 and ordinary CPA at comparable preservation. Use simulator axes only to falsify those claims. A larger candidate bank and a different confidence multiplier do not address the observed error source.

### Reproducibility and limits

The archived screen and calibration share 16 prior development seeds. Independent episodes and new panels reduce reuse of outcomes but cannot substitute for new trained replicas. Confidence intervals describe seed variability under this design. Bridge decompositions, common-length updates, capacity checks and bank-size sweeps are exploratory. The study stopped before confirmatory sample sizing. There is no confirmatory significance claim.

The ledger found 1,188 prior identifiers in documented ranges and 236 CSV files, with no overlap among 304 candidate IDs. Development 12000–12015, calibration 12100–12131 and confirmation 11400–11655 remained unused. Prior reservations also stayed intact.

GPU stages used only physical GPU 0, an NVIDIA L20Y, verified by active CUDA UUID. Math and reporting used CPU. The logged run took 23.29 seconds and peaked at 279.16 MiB of allocated tensors. C10 batched scoring averaged .0318 ms per bank including all rules, excluding simulator work. These are throughput measurements. No new optimizer training or matched-time encoder comparison ran.

The companion files include frozen protocols, per-seed and per-task records, 64 fitted calibration bundles, simulation code, tests, seven figure pairs, checksums and a reproduction guide. The four targeted suites passed all 25 tests.
