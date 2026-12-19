---
title: "Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment"
date: "Joint state and action-effect study · Synthetic review"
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

**Keep visual training paused.** We tested whether a world model could free capacity occupied by arm motion while preserving the object's position and learning how commands move it. The mathematical projection protected the intended linear relationships. It also removed most of the arm information that makes conditioning useful. A separate frozen predictor improved average accuracy. Its learned cost head frequently ignored changes in the goal.

| Predeclared comparison | Estimate | Paired 95% interval |
|:--|--:|--:|
| Reduction in cross-moment deletion vs ordinary CPA | +.21291 | [.18244, .24424] |
| Arm subtraction above shifted history | +.00742 | [.00553, .00937] |
| Object $R^2$ gain vs dense step, $10^{-3}$ | +.195 | [.106, .289] |
| Extra response risk reduction vs dense, $10^{-6}$ | +.077 | [−.027, .177] |
| Signed minus direct endpoint error | −.00803 | [−.01077, −.00541] |
| Same difference at contact starts | −.00690 | [−.02221, .00727] |
| Signed plus cost minus direct balanced regret | +.03062 | [.00267, .05568] |

**What actually ran.** We audited all 16 development seeds, evaluated six simulated dynamics settings, reconstructed the prefix guards and profiled both readouts at archived Adam proposals. We fitted 128 frozen endpoint heads plus their scale, motion and cost networks. We evaluated 3,072 distinct tasks, each with 32 five-command candidates, opposite goals and 128 independent reference futures. Model variants shared tasks and shocks. CUDA work used physical GPU 0 exclusively. CPU calculations used double precision.

**Why the study stopped.** The geometry screen passed. The optimizer selected 10 of 16 proposals against a requirement of 12. The independent predictor missed both the contact-error and regret criteria. The agreed stopping rules therefore withheld the full training factorial, post-collapse donor enrollment, calibration cohort and powered confirmation. No visual workload ran.

**Scope of inference.** C10 denotes archived protected CPA with level retention. H10 denotes similarly equipped H1. “Signed plus cost” describes a policy on those frozen codes. Its results cannot be ascribed to training a new encoder. The title remains our research hypothesis.

\newpage

## 1. Capacity and the controlled comparison

The eight-dimensional simulator mixes two arm, two object and four distractor coordinates into 32 noisy measurements. Arm persistence is .92 and object persistence .995. Each receives .35 times a randomized two-dimensional action, with object actuation restricted to proximity contact. Roughly one transition in twenty begins in contact. This imbalance gives the model an incentive to spend its limited code on the arm.

We used the preceding seed ledger covering 1,188 historical IDs. The intervening archive contained only 11200–11215. All 304 reserved IDs remain unused. We verified archive hashes and froze the design before the new fits. History and response estimation, acceptance, held-out probes, calibration and evaluation use disjoint episode offsets. True state, contact and simulator continuations enter diagnostics only. The inherited filter and archived parameters were fixed.

### A finite-design ceiling

On one centered scoring half, normalize each physical target column to Euclidean norm one. Write $X=QR$ for the normalized observation matrix. Let $A_a=Q^\top Y_a$, $A_o=Q^\top Y_o$, and $H=RV$ for the active prefix teacher map $V$ of width $m$. Any linear code of width $k$ admits a best linear decoder represented by an orthogonal projection $L$ of rank at most $k$ in these coordinates.

An average arm floor $r$ implies $\|LA_a\|_F^2\ge 2r$. A spectral guard budget $e$ implies $\|LH\|_F^2\ge\|H\|_F^2-me$ after granting the best decoder. For $a,t\ge0$, form $B=[\sqrt a A_a,A_o,\sqrt t H]$. Since $\|LB\|_F^2$ cannot exceed the sum of the leading $k$ eigenvalues of $B^\top B$,

$$R^2_o\le \tfrac12\left[\sum_{j=1}^k\lambda_j(B^\top B)-2ar-t(\|H\|_F^2-me)\right].$$

Minimize on the original .05 grid over $[0,3]\times[0,4]$. At arm floor .97, guard .015 and two active teacher coordinates, the seed-mean upper bounds are .60212 for width three and .99605 for width four. Removing the guard relaxes the width-three bound to .61338.

These are optimistic bounds for this design with a linear readout. They neither certify achievability nor constrain every fresh test distribution. The primary width-three study measures acquisition under competition. Width four would support a separate recovery question after two independent low readings following established readability. Zero donors entered treatment, so recovery time and sustained recovery cannot be estimated.

\newpage

## 2. Which history can CPA safely condition on?

Let $h$ contain ten centered, whitened commands preceding the source frame, with $E[hh^\top]=I$. Let $s=U^\top x$ denote a frozen observable object proxy. With pre-action information $X$, command $a$, estimated drift $\hat b$ and linear command coefficient $\hat D$, define

$$T=U^\top(\Delta x-\hat b(X)-\hat D a)a^\top,\qquad
J(X)=E[T\mid X].$$

For $\Delta x=b+(A+cB)a$, independent standardized actions and a pre-command switch $c$, conditioning gives $J(X)=U^\top(A+P(c=1\mid X)B-\hat D)$. A pre-command drift error averages out. This identity fails without suitable exogeneity. Fit $\hat J$ with standardized quadratic ridge on eight training PCs. Center and standardize $y=[s,\operatorname{vec}\hat J]$. Rotate independently fitted critics across geometry splits. Set $C=E[hy^\top]$ and $P=I-CC^\dagger$.

**Proposition.** For any view $v$, linear regression on $Ph$ yields a residual $v'=v-E[vh^\top]Ph$ satisfying $E[v'y^\top]=E[vy^\top]$. The term removed is $E[vh^\top]PC=0$. Every eligible orthogonal projector $Q$ satisfying $QC=0$ has range inside $\ker C^\top$, so $P$ has maximal range. This protects specified cross moments in both temporal views. It provides no automatic guarantee for an optimized code.

![](figures/01_geometry.pdf){width=100%}

**Stronger implication.** For arm coordinates $u$, put $B_a=E[hu^\top]$. Nested orthogonal projections imply $\|QB_a\|_F^2\le\|PB_a\|_F^2$. Thus the maximum attainable fraction of linearly history-predictable arm energy available for subtraction under this exact constraint is $\|PB_a\|_F^2/\|B_a\|_F^2$ when the denominator is positive.

On the fit folds the mean maximum was **1.106%** (range .434%–2.200%), despite 14 of 20 eligible dimensions. A random equal-rank projection retained 74.09%. This is a design-specific incompatibility between exact joint protection and strong arm subtraction in the tested linear class.

\newpage

## 2 continued. Stability and identification

For estimated $\widehat P$ and $\widehat C$, the operator norm of the deleted moment is bounded by

$$\|E[vh^\top]\|_2\big(\|\widehat P\widehat C\|_2+\|C-\widehat C\|_2\big).$$

Add and subtract $\widehat C$, use submultiplicativity and $\|\widehat P\|_2\le1$. The bound assumes population whitening. The held-out experiment refits the linear regression within the fixed span on the scoring block, accounting for its different history covariance. It measures source cross-moment deletion in Frobenius norm. This is a transductive moment diagnostic.

| History treatment | Eligible rank | Deletion | Arm subtraction | Object subtraction |
|:--|--:|--:|--:|--:|
| Ordinary CPA | 20 | .21609 | 79.46% | .773% |
| Random | 14 | .15902 | 58.85% | .565% |
| State only | 18 | .01973 | 7.52% | .036% |
| Effect only | 16 | .00997 | 2.62% | .049% |
| Joint | 14 | .00319 | .89% | .007% |
| Episode shift | 20 | .00404 | .15% | .137% |

Subtraction here measures relative change of the signed temporal cross moment along physical axes. The in-design energy bound on the preceding page concerns source variance. The two quantities have different denominators.

![](figures/02_gradient.pdf){width=100%}

The exploratory sweep removes leading singular directions of $C$. Removing two brought the alignment-gradient cosine with H1 to .99921. At six it reached .99983. The largest principal angle between independently fitted removed subspaces rose from 15.3 to 83.5 degrees. This suggests unstable weak directions.

Under varying gain the response filter overlapped the arm by 99.97%. Under matched nuisance innovations its object overlap was .15%. For a second slow actuator it was 99.95%. No-contact and always-contact overlaps were 44.95% and 45.45%. These forced filters cannot identify the switched body in general. The standard overlap of 99.96% is conditional on simulator structure.

\newpage

## 3. Joint preservation under a finite budget

Define $L_s$ as the squared level reconstruction risk from a linear ridge probe and $L_J$ as the squared risk of predicting the observable moment $T$ from standardized quadratic code features. Predicting $T$ targets $E[T\mid Z]$ under squared loss. Fit on fold A and score on B, then swap. Differentiate through both solves. The mean cosine of their gradients in the inverse Adam metric was −.189. Thirteen of sixteen inner products were negative.

For each guard fold use its fit and score moments $C_f,S_f$ and prefix map $V$. Write $K=W^\top C_f W+\rho I$, $D_f=K^{-1}W^\top C_fV$, and $F_f=S_f^{1/2}(V-WD_f)$. The full derivative includes the changing decoder,

$$dD_f=K^{-1}[dW^\top C_fV-(dW^\top C_fW+W^\top C_fdW)D_f],$$
$$dF_f=-S_f^{1/2}(dW D_f+W dD_f).$$

Let $d_0$ be the best verified step among zero and 64 fractions of the archived projected Adam direction. Selection uses the minimum normalized gain on separate acceptance episodes with a base-descent check. Set $b_i=r_0\|H^{-1/2}g_i\|$, using the original radius $r_0$ and positive diagonal Adam metric $H$. For $i\in\{s,J\}$ solve

$$\max_{d,t}t\quad\text{subject to}\quad
g_i^\top(d-d_0)\le-t b_i,\quad \|d\|_H\le r,$$
$$g_B^\top d\le0,\qquad
\|F_f+dF_f[d]\|_2\le\sqrt{.015}.$$

The affine and convex constraints yield a convex feasible set. SLSQP approximates this program with a secondary distance tie-break. A feasible local direction may violate the nonlinear guard. Refit the decoders, require both measured gains and shrink twice before reverting to $d_0$. We evaluated immutable proposals. The archived Adam statistics and EMA remain unchanged on rejection.

**Local guarantee.** If $\nabla L_i$ is $M_i$-Lipschitz on the relevant segments, upper and lower Taylor bounds give

$$L_i(W+d)-L_i(W+d_0)\le-t b_i+
\tfrac{M_i}{2}(\|d\|^2+\|d_0\|^2).$$

The margin must dominate curvature. Generalization to new episodes additionally requires control of estimation error. A positive linearized margin does not imply either condition. Here $g_B$ is the archived clipped gradient plus .1 times the change of the direct alignment gradient. This is a local counterfactual approximation. A training trajectory under the new alignment would have different moments and optimizer state.

\newpage

## 3 continued. What the update actually achieved

![](figures/03_step.pdf){width=100%}

The max-min program selected 10 of 16 moves. The six fallbacks were 11202, 11205, 11206, 11210, 11212 and 11214. All six final trials improved the state proxy on acceptance data but missed the response requirement. One also failed the numerical solver check. All chosen or fallback steps remained within the .015 guard and .03 independent audit, peaking at .01499999 and .02363024 respectively.

| Step | Object $R^2$, $10^{-3}$ | Arm $R^2$, $10^{-3}$ | Effect gain, $10^{-6}$ | Length |
|:--|--:|--:|--:|--:|
| Historical | −.019 | +.019 | −.037 | .00363 |
| Dense | +.001 | −.003 | +.011 | .00052 |
| Simple projection | +.114 | −.131 | +.079 | .00118 |
| Joint program | +.196 | −.203 | +.087 | .00264 |
| Joint at common length | +.069 | −.082 | +.061 | .00118 |

Object gain over dense survived simultaneous adjustment, but extra effect gain did not clear zero even at the one-sided 95% level. At common length the object difference versus simple was −.0000456 [−.000104, −.0000047]. Its simultaneous interval crosses zero. Simple and program share the two profiled gradients and at most three trials. Average additional CPU time after the .797 s dense scan was .039 s and .070 s respectively.

**Attribution audit.** Holding the historical CPA checkpoint fixed and replacing joint alignment with unconditioned alignment in the base constraint changed average object gain by only $8.33\times10^{-9}$. The analogous difference against ordinary CPA was .0000114. These comparisons and the rank sweep are exploratory.

Direct directional curvature matched finite differences within $1.40\times10^{-7}$ across 128 alignment checks. Every tested alignment gradient was nonzero. These are local slopes and curvatures, with no equilibrium claim. Exact auxiliary gradients matched direct gradients within $2.5\times10^{-16}$ in the rank audit. A 16-block EMA approximation had mean relative error 3.80% for joint protection.

\newpage

## 4. Signed conditional effects and goal costs

At each command $j$, the signed head receives the initial code and the strict command prefix $a_{<j}$. It emits a matrix before seeing $a_j$. The structured mean uses a training-estimated persistence and a linear decoder for the start,

$$\hat s_5=\hat\phi^5\hat s_0+
\sum_{j=0}^4\hat\phi^{4-j}(U^\top\hat D+\hat J_j)a_j.$$

Under isolated linear dynamics, pre-command switching, zero-mean innovations and independent logged commands this represents the conditional mean with exact coefficients. For any finite approximation the triangle inequality weights each coefficient error by $|\hat\phi|^{4-j}\|a_j\|$. Mixing, drift and initial-state errors can remain. The interaction control directly fits endpoint error using a pre-command matrix. The direct head observes each current action when estimating its additive contribution. Weighted training uses capped opposite-fold response norms.

![](figures/04_forecast.pdf){width=100%}

| C10 forecast | All | Contact | Free | Gaussian NLL |
|:--|--:|--:|--:|--:|
| Direct | .66751 | .84952 | .65776 | 1.71595 |
| Interaction | .67656 | .86670 | .66633 | 1.74390 |
| Weighted | .65957 | .84208 | .64975 | 1.69443 |
| Signed | .65949 | .84262 | .64962 | 1.69377 |

The signed head reduced average error. Its upper one-sided 95% bound on contact error change was +.00515, failing the improvement test. Contact average precision at the first and fifth steps was .0553 and .0495, close to the roughly 5% prevalence.

We fitted an input-dependent isotropic Gaussian scale by unweighted likelihood with an auxiliary movement and cost network. Each stage used two hidden layers of width 64 and 400 Adam steps at .003 with 256 windows. Within a seed the eight heads share initialization and batches. Endpoint models train on 8,192 windows and auxiliary networks on a disjoint 8,192. A separate 2,048 windows calibrate the error margin and 2,048 audit the forecast. Networks do not receive physical state or contact flags.

\newpage

## 5a. Why a better forecast can choose a worse action

Generate a training goal $G$ from the pre-command projected observation and an independent length-.50 offset. Let $L$ be the realized projected terminal distance. A separately estimated baseline $b(Z,G)$ receives no command. Fit the residual $L-b(Z,G)$ with squared loss and add the baseline back when scoring.

For the population optimum, conditional expectation gives

$$E[L-b(Z,G)\mid Z,G,A]=E[L\mid Z,G,A]-b(Z,G).$$

The common shift cancels in every pairwise comparison. This identity does not ensure that finite residual regression learns the action-dependent part. On the independent audit the C10 baseline alone had MSE .03345 and signed plus residual cost had .03485. In this goal design the original projected observation is already half a unit from the goal. Many commands produce little object motion.

![](figures/05_mirror.pdf){width=100%}

**Mirrored goals provide a direct diagnostic.** Holding the start and candidate sequences fixed, reverse only the goal offset. Signed endpoint ranking selected the same action on 16.28% of tasks. Signed plus cost repeated the action on 54.23%. A residual head on direct forecasting also repeated it on 54.17%. Mean within-bank rank correlation with expected physical distances fell from .1353 for signed to .0553 with cost.

For action $a$, let $d(a)=C(a,G_-)-C(a,G_+)$. Subtract the across-action mean so any goal-dependent constant cancels. The mean within-bank standard deviation of this contrast was .2616 in the 128-future physical reference, .0672 for signed and .0169 for signed plus cost. Their centered cosine similarities to the reference were .287 and .017. The learned cost score largely suppressed the goal-dependent differences needed for selection.

These follow-up diagnostics reused the original frozen heads. The replay reproduced the choice, ranking and policy files byte for byte. The signed-plus-cost regret penalty versus signed alone was .04755, with simultaneous interval [.01261, .08250]. This localizes a failure of this fitted cost head. It does not show that subtracting a shared baseline is inherently harmful.

\newpage

## 5b. Coverage, selection and movement

For each seed, the balanced panel has 32 contact starts, 32 near and 32 far. A separate panel samples 96 natural starts. Each bank contains 32 five-command sequences. A realized hit ends within .20 of the length-.50 object goal. Physical regret subtracts the minimum realized candidate distance under shared shocks. Ranking uses 64 common antithetic samples for endpoint policies. Simulated filter and physical reference policies average 128 fresh futures unavailable to a deployable model.

| C10 policy | Regret | Hit | Contact | Near | Far | Arm travel |
|:--|--:|--:|--:|--:|--:|--:|
| Whole code | .26836 | 2.73% | .4978 | .2501 | .0572 | .3132 |
| Direct | .30861 | 2.21% | .6110 | .2551 | .0598 | .9107 |
| Interaction | .31828 | 2.54% | .6426 | .2567 | .0558 | .9686 |
| Weighted | .28939 | 3.78% | .5660 | .2453 | .0568 | .9882 |
| Signed | .29167 | 3.13% | .5837 | .2318 | .0595 | .9838 |
| Direct plus cost | .34684 | 1.76% | .6998 | .2774 | .0633 | .8005 |
| Signed plus cost | .33923 | 2.08% | .6714 | .2808 | .0655 | .8043 |
| Motion restriction | .28325 | 2.60% | .5511 | .2455 | .0531 | .3919 |
| Top four, weighted | .25029 | 2.86% | .4495 | .2360 | .0654 | .3682 |
| Simulated filter | .07262 | 21.16% | .1187 | .0799 | .0193 | .9351 |
| Physical reference | .06776 | 21.61% | .1052 | .0805 | .0148 | .7692 |

![](figures/06_decision.pdf){width=100%}

The top-four shortlist kept 159 of 579 reachable banks. Its regret gain against whole code was .01807, below the .020 benchmark, and arm travel rose by .05498 [.04333, .06724], above .02. Relative to direct, signed alone reduced regret by .01694 [.00179, .03344] and gained 14 hits. Neither interval for those gains excluded zero after simultaneous adjustment. Signed travel exceeded whole code by .671. The primary signed-plus-cost score lost .07087 regret against whole code [.03286, .10888] after simultaneous adjustment.

\newpage

## 5c. Uncertainty, fallback and attribution

For a bank with expected physical costs $C_a$, estimates $\hat C_a$ and chosen minimizer $\hat a$, let $a^*$ minimize $C$. If $\max_a|\hat C_a-C_a|\le\epsilon$, then

$$C_{\hat a}-C_{a^*}\le
(C_{\hat a}-\hat C_{\hat a})+(\hat C_{a^*}-C_{a^*})\le2\epsilon.$$

A predicted improvement greater than $2\epsilon$ certifies improvement over the incumbent on that event. This compares expected costs, not hindsight minima. A common additive bank error is irrelevant to order. The same proof holds after subtracting the mean discrepancy across candidates.

We estimated an illustrative margin from the 90th percentile of absolute cost errors on independent logged actions. This is a single-action calibration. Its mean was .2043 while the signed-plus-cost mean maximum discrepancy against the 128-future reference was .6849. Only 23.63% of balanced banks satisfied the margin simultaneously. Finite reference draws, noisy goals and the difference between projected and physical costs limit interpretation.

The movement restriction allowed predicted extra travel of .02 using an observable action-span proxy. Real extra travel averaged .0787. Adding the conservative margin produced **zero overrides** across both C10 panels. Its results equal whole code. Contact and direction remain difficult to resolve from logged transitions.

![](figures/07_match.pdf){width=100%}

The signed-plus-cost H10 regret was .33652, compared with .33923 on C10. Subtracting the direct-forecast gap gives +.00096 with simultaneous interval [−.01526, .01717]. The CPA-specific effect remains unresolved. Of 1,536 balanced tasks, signed plus cost won 28 and lost 30 successes versus direct, with four shared. Its mean mirrored benefit was .00863 versus .11993 under signed ranking. It changed 95.38% of the whole-code choices and lost 1.115 distance units on average among the five worst excess losses per seed.

\newpage

## 6. Paper decision and evidence boundaries

| Natural starts | Regret | Hit | Arm travel |
|:--|--:|--:|--:|
| CPA whole code | .09785 | .65% | .3181 |
| CPA direct | .10257 | .85% | .9246 |
| CPA signed | .10240 | .59% | 1.0239 |
| CPA signed plus cost | .11625 | .85% | .8155 |
| H1 signed plus cost | .11481 | .65% | .8103 |
| CPA top four | .09502 | .65% | .3631 |
| CPA motion restriction | .10037 | .78% | .3891 |

The primary policy increased natural regret by .01368 relative to direct and .01840 relative to whole code. Neither comparison established noninferiority within .005. Its balanced movement exceeded whole code by .49105 [.44542, .53649]. The rank-one success estimate from its endpoint model was 3.08%, versus 2.17% in the independent future reference and 2.08% realized.

### Statistical interpretation

The unit of inference is the training seed. All 16 remain in the analyses, including fallbacks. Paired percentile intervals use 30,000 common seed resamples. Figures use 5,000 for rendering or the marked standard errors. Decisions use one-sided 95% bounds. For the broad 190-contrast family, simultaneous intervals use the .95 quantile of the largest absolute centered bootstrap deviation standardized by bootstrap standard error (3.525). This family includes secondary diagnostics. With a small reused development cohort these are descriptive, approximate intervals. There is no independent confirmation.

### What can enter the paper

1. **Theoretical limit.** Exact joint linear protection restricts how much history-predicted incumbent energy any eligible orthogonal projector can remove. In this simulator the eligible rank substantially overstates useful energy.
2. **Local experimental evidence.** The joint step improved object readout over dense search. Simultaneous improvement in conditional effects was unreliable, and changing only the base alignment toward H1 made almost no difference.
3. **Decision evidence.** Opposite-goal comparisons identify loss of goal-sensitive ordering even with identical codes and endpoint predictors. The matched controls show no supported CPA-specific downstream advantage.

The +.10 object improvement and .020 physical regret improvement against ordinary H1 require new end-to-end training. That claim, the full three-factor interaction, sustained recovery and visual transfer remain open. The next design should explicitly measure the tradeoff between protected information and removable incumbent energy. Keep signed endpoint ranking as a control and require a goal-sensitive advantage over it before using a learned cost score. No additional training is recommended on this exact design.
