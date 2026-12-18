---
title: "Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment"
date: "Isolating object response and evaluating action selection · 18 December 2026"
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

A latent model can spend much of its capacity representing the arm, whose response is predictable on every action. The object moves chiefly during contact. Can we isolate that information, make room for it while preserving the arm, and use it to select better actions?

**We can measure the object response much more accurately in the standard synthetic system. The proposed encoder update and downstream decision rule still fail their respective criteria. Keep visual training paused.**

| Evidence on 16 archived seeds | Prior or baseline | Proposed |
|:--|--:|--:|
| Arm energy entering the filter | 4.971% | **0.043%** |
| Object energy entering the filter | 95.026% | **99.956%** |
| Scored change on old decisions | −.09206 | **+.01835** |
| Physical change on those decisions | +.01683 | +.01683 |
| Feasible CPA step, object $R^2$ gain | +.000231 | +.000200 |
| Balanced physical regret, lower is better | .25043 | .25958 |
| Balanced success | 2.21% | 2.93% |
| Mean arm displacement | .31114 | .37242 |

The first two rows compare equal-budget estimators. The next two rescore identical previous choices. The last three compare whole-code ranking with a new mixture predictor restricted to its top four candidates on independent tasks. They answer different questions.

### How the six decisions were handled

1. Isolate metric, encoding, forecasting and selection errors using paired data.
2. Derive the response estimator and check it on independent folds. The primary identification test passed.
3. Differentiate and test the new alignment term. The required feasible update comparison failed, stopping new encoder training.
4. Train distributional heads on four frozen model families using only observations and commands.
5. Evaluate available paired downstream comparisons. The planned new-encoder factorial and prospective recovery contrasts remain unobserved.
6. Preserve the unused cohorts and report development evidence. No confirmatory or visual training ran.

\newpage

## 1. Which physical change is the model measuring?

The simulator has two arm coordinates with persistence .92, two object coordinates with persistence .995 and four distractors with persistence .2. Independent Gaussian commands enter the arm with gain .35 and the object with gain .35 on contact. The contact test uses the distance before the command. An orthonormal mixing matrix embeds the state into 32 observations with additive noise of standard deviation .05. Each seed fixes its mixing and radius. Arm and object innovation scales are .05 and .01. Distractor noise has scale 1.5.

### Hold the action pair fixed

A score can prefer the wrong action even with perfect prediction if its measurement rewards the wrong movement. We first changed the metric on the same endpoint pairs. No decision was reoptimized. We also applied length-.50 coordinate displacements to noisy observations, preserving other coordinates and noise. Averaging over orthogonal directions exactly gives the normalized projected energy of the block. These interventions measure sensitivity and need not be reachable trajectories.

![](figures/01_isolation.pdf){width=100%}

**Figure 1.** The earlier one- and five-step filter is labeled Old 1 + 5. The one-step control is Old 1. Both means equal arm and object displacements with their joint norm held fixed. The right panel uses the actual previously selected C10 actions on 262,144 natural-start windows. Positive values mean worse than the old whole-code choice.

The original metric preferred the override by .09206. The new metric assigned a **cost increase of .01835** [.01113, .02608], close to the physical increase of .01683. Mean absolute paired discrepancy fell from .12931 to .01744. Outside initial contact the old score changed −.10943, the new +.00561 and the physical +.00429. At initial contact they changed +.21985, +.24194 and +.23705.

Projected goals here are the old offsets, with their object component normalized to length .50 for physical evaluation. In a second audit using the old balanced physical goals, mean absolute discrepancy fell from .11077 to .02587. Sign disagreements among nontrivial physical changes fell from 9.57% to 3.97%. The new measurement reveals harm in an old decision rule.

\newpage

## 2. An observable moment for varying command response

Let $a\sim N(0,I_d)$ be independent of the pre-command switch $c\in\{0,1\}$ and drift plus noise $b$. Allow dependence between $b$ and $c$. Write $p=E[c]$ and let the observation increment be

$$y=b+(A+cB)a.$$

Here $A$ is a constant response and $B$ the additional response. The following identity concerns randomized commands with additive noise. Physical meaning requires a separate assumption about which actuator varies.

**Proposition.** Let $D=E[ya^\top]$, $r=y-Da$ and $w=(\|a\|^2-d)/2$. Then

$$D=A+pB,\qquad G=E[wrr^\top]=p(1-p)BB^\top.$$

**Proof.** The command is centered with identity covariance. Substitution gives $r=b+(c-p)Ba$. Symmetry and centering imply $E[w]=0$ and $E[wa]=0$. Off-diagonal entries of $E[waa^\top]$ are zero. Each diagonal is $(3+d-1-d)/2=1$ by the fourth and second Gaussian moments. The drift term and mixed terms in $E[wrr^\top]$ vanish. The remaining term is $E[(c-p)^2]BB^\top$, as asserted.

For $0<p<1$ and rank-two $B$, the range is exactly the varying output span. With orthonormal state mixing this is the object span when only contact changes the response. Constant or absent contact gives zero. A nonorthogonal camera can make an output direction unsuitable as a readout. Correlated feedback, unobserved action-dependent disturbances and multiple switches require more assumptions.

### What the estimator cannot identify

For several switches the moment becomes $\sum_{ij}\mathrm{Cov}(c_i,c_j)B_iB_j^\top$. Two independent switches contribute according to response variance, irrespective of task relevance. Swapping their semantic roles can preserve the observation law. With a state-dependent arm response and no external cue there is no general way to declare one span the object from this statistic alone.

The stress case below adds a .4 state-dependent gain component in the arm observation directions. It uses a separate pre-command nuisance switch and leaves the original contact sequence intact. It tests observational confounding without implementing a new coupled contact simulator. A fixed linear sensor response to commands is a milder test because its current-command term can be absorbed into $A$.

\newpage

## 3. Estimation, uncertainty and the role of preprocessing

For two disjoint regression fits $D_i=D+E_i$, score independent episodes with $r_i=y-D_i a$. Define $\mathrm{sym}(L)=(L+L^\top)/2$. Conditional on the fits,

$$E[w\,\mathrm{sym}(r_1r_2^\top)]=G+\mathrm{sym}(E_1E_2^\top).$$

Expand the product. The two terms linear in the fit errors vanish because $E[wra^\top]=0$. The residual bias is bounded in operator norm by $\|E_1\|\|E_2\|$. Independence alone need not eliminate it for biased fits. Within each fold we rotate three disjoint episode groups between estimation and scoring, symmetrize and weight by group size.

Let $V$ be a preliminary orthonormal basis, $G_V=V^\top G V$, $\gamma=\lambda_2(G_V)>0$ for the rank-two case, and $e=\|\widehat G_V-G_V\|_2$. Projecting the estimated eigenvector equation onto the null space gives a sine-angle bound of $e/(\gamma-e)$ for $e<\gamma$. Returning to observation space adds the projection error from omitted directions. We report both. This is a perturbation statement, independent of any distributional tail approximation.

For fixed fits and independent episode summaries $Z_i$ with finite variance, $E\|\overline Z-EZ\|_F^2=E\|Z-EZ\|_F^2/n$ for equal episode weights. Thus a sufficient Chebyshev sample size for operator error below $\eta\gamma$ with failure probability $\delta$ is $E\|Z-EZ\|_F^2/(\delta\eta^2\gamma^2)$. Apply separately by rotation with a union bound. Frames within an episode share state. At fixed variance, the bound deteriorates as $[p(1-p)]^{-2}$. The variance itself can depend on $p$. At $p=.05$, the nominal eigenvalue is only .005819.

**Chosen preprocessing.** From 64 disjoint episodes take the top eight observation PCs. Fit a one-step linear prediction from current PC scores and commands. Keep the four orthogonal residual directions with smallest variance. This exploits the simulator's four low-noise coordinates. The estimator then uses unwhitened observation increments within that span. The raw 32-dimensional estimate remains a necessary comparison. This dimension choice was fixed for this experiment and is a major limit on transfer.

\newpage

## 4. What identification passed, and what failed

Each of two independent folds supplies 256 episodes, with 1,024 tested separately. Require the second eigenvalue in each fold to exceed zero and the 95th percentile of 39 cyclic episode shifts of the weight against the already formed residuals. Require mean squared subspace overlap above .5 between folds. Use fold zero after replication. This is a stability rule. It carries no general type-I error guarantee.

![](figures/02_stability.pdf){width=100%}

**Figure 2.** Left, the projected fraction of arm energy on a log scale. Right, a stable response can point almost entirely to the arm. Error bars are small in several cases. The two sample sizes use the same seeds and are not independent replications.

| Standard setting, 256 per fold | Arm fraction | Object fraction | Angle |
|:--|--:|--:|--:|
| Prior one- and five-step | .049711 | .950256 | 17.10° |
| Prior one-step | .004080 | .995881 | 4.67° |
| Raw 32-D moment | .005588 | .130391 | 88.44° |
| New four-dimensional estimate | .000426 | .999559 | 1.51° |

The new estimator passed 16/16. Reduced arm energy was .04928 [.03718, .06184] and object change +.04930 [.03720, .06186] against the old multi-step estimator. Mean arm/object ratio .000427 cleared .10. The stronger one-step control narrows the difference substantially. At 1,024 episodes arm leakage fell to .000118. Mean estimated error divided by the plug-in eigengap fell from .1615 to .0922. The preliminary basis discarded .000015 of object energy on average.

**Ablation.** Keeping the old filter within the new four-dimensional span still yielded .04971 arm fraction. A random pair in the same span yielded .47793. The leading directions of ordinary residual variance yielded .96010. The weighted statistic and preprocessing both matter. Without the preliminary reduction the new moment passed 0/16, even at the larger budget.

\newpage

## 5. Stress tests and the alignment objective

| Condition | Active / 16 | Arm fraction | Object fraction |
|:--|--:|--:|--:|
| No contact | 0 | — | — |
| Always in contact | 0 | — | — |
| Persistent background | 16 | .000426 | .999385 |
| Second slow switched actuator | 16 | .000425 | .999540 |
| Linear sensor effect | 16 | .000426 | .999559 |
| Varying arm gain | 16 | **.999726** | **.000261** |

The exact two-sided 95% binomial interval for zero detections in 16 trials extends to 20.6% for each null. The experiment cannot certify a small universal false-activation rate. The additional slow actuator is largely excluded by the low-innovation prior. With changing arm gain the mean replication score was .99933 even though the angle to the object was 89.65 degrees. Replication does not check semantic relevance.

### Does a cleaner target change local optimization?

Write $S=E[xy^\top+yx^\top]$ for adjacent observation pairs, $N=E[xx^\top+yy^\top]$ and $M$ for the symmetric product of the linear forecasts from preceding commands. Here $y$ denotes the next observation. With replicated basis $U$ let $P=UU^\top$. The candidate numerator is

$$F=S-M+\lambda PNP,\qquad \lambda=.10.$$

For matched H1 omit $M$. The added covariance rewards the estimated span independently of temporal cross-correlation. It is an extra incentive with no guarantee of being a valid lag correlation. The original loss theorem cannot simply be extended to this term. We retain the encoder's full normalization and ridge $\rho=.1$.

Set $L=WFW^\top$, $V=WNW^\top$ and $D=(V+\rho I)^{-1}$. For $E=-\mathrm{tr}(LD)/2+\rho\,\mathrm{tr}(V)/2$, differentiation of both views and the solve gives

$$\nabla_W E=-DWF+(DLD+\rho I)WN.$$

Frozen coefficients computed at current moments reproduce this derivative. EMA coefficients need not. For fixed $N$, the error in the added numerator is at most $2\lambda\|N\|\|\widehat P-P\|$. Even a perfect projector can change how far the optimizer can step while preserving the arm.

\newpage

## 6. A restricted stability result

Consider independent standardized modes with dynamics $a'=pa+bu+\xi$ and $o'=qo+cv+\zeta$, independent unit commands and noise variances $1-p^2-b^2$ and $1-q^2-c^2$. Here $p=.90,q=.92,b=.40$ and $c$ is an action coefficient. This separate example **supplies** the object projector. The preceding estimator would see zero variation for constant gains.

For $z=s(a\cos\theta+o\sin\theta)$ set $x=\cos\theta$, $y=\sin\theta$. The optimal predictor $wz+du+ev$ uses $w=px^2+qy^2,d=sbx,e=scy$. Ordinary conditioning leaves diagonal half-moments $r=p(1-b^2\sum_{j=0}^{h-1}p^{2j})$ and $t=q(1-c^2\sum_{j=0}^{h-1}q^{2j})$, by summing the past command contributions. Use ten lags for CPA and zero for H1. Because $N=2I$, the incentive replaces $t$ by $t+\lambda$.

With prediction error, the active variance hinge, alignment weight $\alpha=.1$ and a .05 profiled ridge retention loss, the head-profiled objective is

$$\begin{aligned}
J={}&s^2[1-(px^2+qy^2)^2-b^2x^2-c^2y^2]+(1-s)^2\\
&+\alpha[\rho s^2-s^2(rx^2+(t+\lambda)y^2)/(2s^2+\rho)]\\
&+.05[1-s^2y^2/(s^2+.001)] .
\end{aligned}$$

At $\theta=0$ the angular derivative vanishes and the scale solves $1-p^2-b^2+\alpha\rho-\alpha\rho r/(2s^2+\rho)^2+1-1/s=0$. The radial-angular cross derivative vanishes after head profiling. The angular Schur complement is

$$K=2s^2[b^2-c^2-2p(q-p)-\alpha(t+\lambda-r)/(2s^2+\rho)]
-.1s^2/(s^2+.001).$$

The added term shifts curvature by $-2\alpha\lambda s^2/(2s^2+\rho)$. A positive nuisance block and negative $K$ give a saddle when this direction is feasible. A mixed projector can introduce a linear term, invalidating stationarity. At a pure arm solution with ideal error $\sin^2\theta$, a .015 allowance leaves both angular directions available locally. At a positive boundary only inward velocities are allowed. Zero allowance isolates the point locally.

\newpage

## 7. Why the encoder experiment stopped

![](figures/03_update.pdf){width=100%}

**Figure 3.** At $c=.20$ the ideal C+ curvature crosses zero narrowly. The right panel shows the different empirical question of one feasible step on actual archived checkpoints. Intervals are pointwise paired 95% bootstraps. A positive estimate favors the new term.

| At $c=.20$ | H1 | H1 + term | CPA | CPA + term |
|:--|--:|--:|--:|--:|
| Fixed-head curvature | .12854 | .11905 | .08305 | .07356 |
| Profiled curvature | .05424 | .04475 | .00900 | **−.00049** |

Full gradients were below $10^{-11}$, the smallest nuisance eigenvalue exceeded 1.37 and analytic curvature agreed with the differentiated solve within $10^{-10}$. Perturbations of $\pm.0003$ reduced the profiled C+ objective by about $2.2\times10^{-11}$ on each side. The finite difference check used tolerance $10^{-7}$. The exact stationary point has zero gradient. This example does not show spontaneous escape.

**Archived launch test.** At C10 we compared alignment-only steps with all other losses held out of the gradient. We estimated the history product on two 128-episode fits, scored on 64 more episodes and used disjoint 128-episode probe-fit and scoring sets. We normalized each direction to .003, projected against both local preservation constraints, then halved to meet the exact .015 guard and a .001 arm tolerance.

All 16 pairs were feasible. Object improvement fell from .00023119 to .00020003. The difference **−.00003115** [−.00006570, −.00000160] had a one-sided lower bound of −.00005988. The rule required a positive lower bound and at least 12 feasible pairs. The true-axis version also fell short by .00003106. Random and shifted controls gave differences of −.00000170 and +.00000117. A fixed-weight EMA reconstruction yielded .00022701 versus .00020280. The failure persists when identification error is nearly eliminated.

\newpage

## 8. Preservation changes the size of the update

Accepted lengths averaged .002193 for CPA and .001794 with the term. The update rule used eight versus twelve total halvings. Four seeds incurred an additional halving. Two checks explain why this matters.

* At equal feasible lengths **before** projection, the added term gave +.00001831 [.00001512, .00002150] extra object readout. A step at the earlier H1 prefix using CPA directions gave +.000018.
* In a post hoc replay, keep each projected direction and take the shorter of the two accepted lengths for both. All pairs remained feasible. Gains were .00018877 and .00020003. The latter was larger in 16/16 pairs at a mean additional arm loss of .000011. This comparison grants a common displacement budget. It changes the decision rule.

At archived H10, adding the same term to unconditioned alignment improved the step by .00006517 [.00004054, .00009231]. Different checkpoints have different local geometry. These observations provide no evidence of a CPA-specific training benefit.

![](figures/04_history.pdf){width=100%}

**Figure 4. Historical evidence only.** Left, the original width-three runs test acquisition. Right, all three methods overlap on the 68 width-four donors. Seven already had joint readability at the fresh recheck and the other 61 met it by update 50. No earlier observation resolves the crossing time.

The failed prerequisite kept the prospective recovery experiment closed. There is no new time-to-recovery estimate. The previous sample-specific optimistic width-three object ceiling of .617 at arm .922 also warns against applying the width-four recovery threshold blindly. The action audit below asks what a new predictor can do with existing representations.

\newpage

## 9. Learning the five-step displacement

Each training seed provides four fixed models. H1 is the one-step baseline. C00 uses protected CPA without retention. H10 and C10 share preservation, a predictor interaction and the old retention treatment. Only C10 of the pair conditions the alignment on command history. All four receive the new target for predictor fitting.

Given start code $z$, five commands $a_{0:4}$ and the estimated orthonormal basis $U$, we train on executed displacements $d=U^\top(x_5-x_0)$. The goal is external to the prediction. The point estimate minimizes squared displacement error. The single Gaussian and two-component isotropic mixture minimize

$$-\log\sum_j \pi_j(z,a)\,\mathcal N(d;\mu_j(z,a),\sigma_j^2(z,a)I).$$

We use a .04 standard deviation floor. No contact or object label assigns the components. For goal offset $g=U^\top(x_g-x_0)$ the mixture estimates expected Euclidean distance by averaging $\|\mu_j+\sigma_j\epsilon-g\|$ over 32 common antithetic draws per component and weighting by $\pi_j$. The point head uses $\|\mu-g\|$. A distribution's mean is generally insufficient for expected distance.

Each head receives 512 fresh randomized episodes with 16 nonoverlapping five-command windows each. Two 64-unit tanh layers, Adam at .003, 400 updates of 256 windows, identical initial arrays and minibatches within seed give comparable budgets. Outputs are padded to seven, with unused outputs ignored. Additional 128-episode test data supply natural-start errors. Encoders remain unchanged. The fitted head count is $16\times4\times3=192$.

### Decision theory

Let $C$ be conditional expected physical cost, $C_U$ expected projected cost and $\widehat C$ the predicted score. For shortlist $L$, if the two suprema of absolute errors over $L$ are bounded by $\delta$ for measurement and $\epsilon$ for forecasting, then

$$C(\arg\min_L\widehat C)-\min_{\rm bank} C
\le 2(\delta+\epsilon)+\min_L C-\min_{\rm bank} C.$$

Apply the two bounds at the predicted winner and the best expected action in $L$, then use predicted optimality. The final gap measures exclusion by shortlisting. Average prediction error and likelihood do not imply the uniform bounds. We measure realized regret separately against the best outcome under common shocks.

\newpage

## 10. Better likelihood can coexist with worse contact prediction

![](figures/05_prediction.pdf){width=100%}

**Figure 5.** At rank one, the unconstrained mixture is most optimistic, yet the independent physical and projected costs both rise above the bank mean. The curves use different noise from model fitting and realized evaluation. The right panel shows mean Euclidean error of the predicted displacement mean on a separate natural-start sample.

| C10 predictor | Negative log likelihood | Overall error | Contact | Free |
|:--|--:|--:|--:|--:|
| Point | — | .16676 | .65708 | .14042 |
| Single Gaussian | −.77371 | .16167 | .68004 | .13374 |
| Mixture | **−1.51935** | **.15489** | .72353 | **.12417** |

The mixture improved likelihood by .74564 nats relative to the Gaussian. A density may exceed one, so negative continuous negative log likelihood is possible. Mean error fell by .00678 while initial-contact error **increased .04349** [.03644, .05054]. The common free regime dominates average prediction error.

### Candidate count

For unrestricted mixture ranking on balanced C10 starts, the predicted cost advantage over whole-code scoring grew from .01238 at two candidates to .04203 at 32. At 32 the independent simulated projected cost instead increased .10705 and physical cost increased .11742. The physical and projected evaluations now largely agree on the direction. The learned scores still select costly actions.

Restricting the mixture to the four best whole-code sequences reduced the 32-candidate expected physical change to −.00191. The observed paired change was +.00915. These estimates use different simulated futures. Neither provides a reliable benefit. Top-four restriction also eliminated many possible successes, as the next section quantifies.

\newpage

## 11. Paired physical evaluation

We use 96 starts per seed, 32 five-command sequences, length-.50 goals and success within .20. Balanced trials have 32 contact, 32 near and 32 far starts. A separate natural panel uses the simulator's occupancy. We share evaluation shocks across candidates and methods. Privileged references use 128 independent continuations per candidate, with the simulator's true starting state. The physical reference uses the true goal. The projected and decoded references use the noisy goal observation.

![](figures/06_decision.pdf){width=100%}

**Figure 6.** Left, the same C10 banks. Phys. uses expected physical distance, Filter uses expected distance through the new filter, Code maps simulated future states through the encoder and a ridge decoder. Mix ranks all candidates. Top 4 is the frozen primary rule. Right, simultaneous 95% intervals based on 30,000 paired training-seed bootstrap draws and the maximum standardized deviation across 14 exploratory contrasts.

| Balanced C10 evaluation | Regret ↓ | Success ↑ | Arm movement |
|:--|--:|--:|--:|
| Expected physical distance, privileged | .07229 | 19.01% | .75018 |
| Expected filter distance, privileged | .08140 | 17.77% | .93882 |
| Expected decoded code, privileged | .24052 | 5.66% | 1.16009 |
| Whole-code prediction | .25043 | 2.21% | .31114 |
| Decoded rollout | .35489 | 2.02% | 1.26997 |
| Point predictor | .28527 | 3.58% | 1.37528 |
| Gaussian predictor | .29613 | 2.54% | 1.30484 |
| Unrestricted mixture | .36967 | 1.76% | 1.15070 |
| **Mixture in top four** | **.25958** | **2.93%** | **.37242** |

The difference between the two best references is .00911. The decoded reference loses much more. That contrast includes compression, the decoder and differing noise treatment. It is evidence for a bottleneck in this readout path, without proving that all object information is absent from the code.

\newpage

## 12. Success counts, tradeoffs and attribution

![](figures/07_paths.pdf){width=98%}

**Figure 7.** First changed success of each sign among contact starts in ascending seed and task order. Solid lines show the object and dashed lines the arm. The goal disk has radius .20. We reconstructed both command sequences and verified simulator endpoints. Panels use different limits.

On the 1,536 balanced C10 tasks the shortlist rule changed 76.30% of actions, gained 40 successes and lost 29. The net increase of .716 percentage points had a simultaneous interval of [−.795, +2.227] points. Of 517 banks containing a successful action, only 150 still had one in the top four. Whole-code scoring succeeded on 34 tasks and reranking succeeded on 45.

| Encoder | Whole regret | Top-four regret | Whole success | Top-four success |
|:--|--:|--:|--:|--:|
| H1 | .26040 | .25652 | 1.56% | 2.80% |
| C00 | .25104 | .25555 | 2.02% | 2.93% |
| H10 | .24870 | .25000 | 1.89% | 3.06% |
| C10 | .25043 | .25958 | 2.21% | 2.93% |

Relative to whole-code C10, balanced regret increased .00915 [−.01122, +.02952]. The gain over ordinary H1 was .00082 against the required .020. Top-four C10 minus H10 was +.00957 [−.00340, +.02255]. The change in that gap from whole-code scoring was +.00785 [−.00423, +.01994]. This is a scorer interaction among old encoders. It cannot establish the effect of training with the proposed term.

\newpage

## 13. Decision and scope of the paper

**Do not advance this variant to visual training.** The estimator improved the fidelity of the observable target under constant arm response. Its usefulness depended on an effective low-noise span. A varying arm response made it select the wrong actuator with high replication. The empirical results therefore support a conditional identification claim with an explicit failure case.

**Downstream safeguards failed.** Top-four reranking raised balanced C10 arm displacement .06127 [.04392, .07863], above the .02 margin. Contact regret rose .46492 to .47612, near regret .23093 to .24314 and far regret .05542 to .05947. Mirrored-goal benefit remained positive but fell from .02329 to .01598. The mean of the worst five cost increases per seed reached .65322.

On natural starts, regret changed .09115 to .09124 with a simultaneous change interval of [−.01160, +.01178], insufficient for the .005 noninferiority margin. Movement rose .04676 [.02905, .06447]. On the older balanced panel at offset 131, top-four regret was .25890 against .26233 for whole-code scoring and .33179 for the old override. Independent balanced evaluation did not reproduce a top-four improvement.

**What changed our understanding.** Measuring the correct endpoint cost is achievable in this synthetic setting. The frozen code and forecast still lose much of that opportunity. A reward can yield a more useful direction at equal length and still lose after preservation checks. The next design should explicitly optimize predicted object gain under the actual preservation constraints, and assess error on contact-sensitive decisions. The whole-code policy remains the reference. The mixture predictor is unsuitable for deployment in its present form.

**Study limits.** The 16 archived seeds provide development evidence. Starts, timing offsets, mirrors and simulated futures are nested observations. Single contrasts use pointwise paired bootstrap intervals unless identified as simultaneous. Supplemental equal-length, preprocessing and stress comparisons do not replace prerequisites. The sign and scale of the ideal Hessian are local to that example.

A ledger of 250 historical CSV files and documented ranges found 1,188 prior identifiers and zero overlaps with 304 proposed IDs. The 16 development, 32 calibration and up to 256 confirmation IDs stayed unused. No new encoder, prospective recovery, full factorial, publication-level power claim or visual evaluation is reported. The supplement provides the estimator, tests, exact reproduction commands, fitted heads, decisions and seven figure pairs.
