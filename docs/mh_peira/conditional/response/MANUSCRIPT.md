---
title: "Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment"
date: "Synthetic study for review · 18 December 2026"
fontsize: 10pt
geometry: margin=0.83in
colorlinks: true
urlcolor: teal
header-includes:
  - \usepackage{microtype}
  - \setlength{\parindent}{0pt}
  - \setlength{\parskip}{5pt}
---

## Abstract

An action-conditioned latent world model can learn an easily controlled arm while losing the object it should manipulate. We study whether conditional predictive alignment (CPA) can dislodge that incumbent while retaining arm information. We separate information in encoded observations, responses in predicted codes and physical consequences of ranked commands. A conditional moment cancels constant actuator response under randomized actions. Independent estimates of its leading subspace agree, but converting it into an encoder reward can promote nuisance variation. Across 128 fresh seeds at width three, protected CPA with this reward gains .0257 in object readout over H1, short of .10. Action regret falls by .00055 against a required .020. Contact response error increases. A matched predictor intervention improves ranking under both objectives. These results bound the claim that changing alignment alone resolves incumbent lock-in. They identify a difference between preserving information and using it in dynamics.

**Decision.** Stop before visual training. The title names the research objective. The evidence supports a restricted stability result and an empirical diagnosis. A claim of reliable recovery with improved downstream decisions remains unsupported.

## Reading guide

The first five sections locate the loss and derive the proposed intervention. Sections 6–10 report the frozen experiment, matched controls and decision. This report follows the one-step PEIRA formulation and SADL action-conditioned prediction protocol documented in the repository’s earlier theory appendix. The evidence package includes every checkpoint, per-seed metrics, individual failures, common-bank choices, implementation, tests and reproducibility instructions for this study. Earlier evidence remains in the parent branch.

\newpage
## 1. What the model retains and what it uses

The arm changes after almost every command. The object changes appreciably only on contact. A prediction model can explain much of its loss through the arm and the persistence of the previous object position. When an early arm representation occupies limited capacity, can changing the objective recover the object, preserve the arm and improve decisions?

**Prior evidence.** Earlier synthetic work separated initialization sensitivity from rescue after collapse. Donor-assisted recovery showed what other checkpoints could supply. It left open whether one learner could recover the signal. The previous checked CPA comparison at width three gained .01057 object $R^2$ over one-step alignment (H1), with paired 99% interval $[-.00060,.02144]$. Joint readability fell from 4 to 2 of 128. A reused-model audit found normalized contact-minus-free gain .00492 versus .00488 for H1, where the simulator gives one. Prior PushT and Cube runs used earlier objectives. Shared Cube proposal gains and incomplete fallback replay cannot establish a CPA advantage. We keep these findings separate.

**Localization.** Reuse only the first 32 older seeds per setting for diagnosis. Fit decoders, a contact classifier and a predictor refit on 16 whole episodes. Evaluate on 16 others. Hold the initial observation fixed and perturb one command by $\pm .1$ on each axis with shared simulator noise. The one-step object Jacobian is $.35cI$, with source contact $c$. Report $\mathrm{tr}(J)/.70$ and $\|J-.35cI\|_F^2/.245$. The five-step counterpart uses paired finite differences against the simulated paths. Contact may switch after step one. The encoded-future comparison uses noise-free future emissions. The predictor starts from a noisy observation.

![](figures/01_path.pdf){width=99%}

**Figure 1.** Checked CPA means and 95% training-seed bootstrap intervals. At width four the two nearly coincident endpoints on the right have horizontal displacement .0700 (physics) and .0690 (encoded). Prediction gives .00231. This is the first contact for seed 7200, with the x command perturbed. The axes have different scales. All example coordinates are in the evidence.

\newpage

## 2. Where the response disappears

| Setting | Contact AP | Encoded | Predicted | Refit | Nonlinear on true code |
|:--|--:|--:|--:|--:|--:|
| Biased three | .312 | .604 | .089 | .102 | .608 |
| Biased four | .795 | .995 | .060 | .087 | .966 |
| Standard six | .816 | .995 | .049 | .085 | .967 |
| Persistent four | .062 | .284 | .096 | .100 | .255 |

The last four columns are signed one-step contact gains. Average precision (AP) is measured at roughly .05 prevalence. At widths four and six the future code contains the response and the source code predicts contact above prevalence. The trained dynamics use little of this signal. A 32-unit refit on frozen codes improves the gain only modestly. H1 shows the same separation at width four (.995 encoded, .059 predicted). At width three and with persistent nuisance, loss is already visible before prediction. These finite readouts cannot certify absence of information for every decoder. Five-step error at width three is 3.10 on contact, 10.36 near the boundary and 1.41 far away. The near-miss result reflects strong sensitivity to switching in the paired simulator branches. Probe fit, observation noise and predictor bias are possible contributors. This motivates a matched state–action interaction head on each objective.

### Alignment and protection

For adjacent rows of a shared code $X,Y$, let $H$ hold the ten strictly previous commands, $P=HH^+$, and $D=I-P$ for CPA or $I$ for H1. With $n$ pairs,
$$
 S=(X^\top DY+Y^\top DX)/n,\quad N=(X^\top X+Y^\top Y)/n,
 \quad Q=(N+\lambda I)^{-1},
$$
$$
 E=-\tfrac12\mathrm{tr}(SQ)+\tfrac{\lambda}{2}\mathrm{tr}(N).
$$
Only the cross moment changes. The difference from H1 is $\mathrm{tr}(X^\top PYQ)/n$, which can have either sign. The exact differential follows by $dQ=-Q(dN)Q$,
$$
 dE=-\tfrac12\langle Q,dS\rangle+
 \tfrac12\langle QSQ+\lambda I,dN\rangle .
$$
Both views receive gradients. Frozen current coefficients reproduce this first derivative. Moving averages introduce approximation. Curvature below uses the direct objective.

Add action-conditioned prediction MSE and the mean squared shortfall of projected standard deviations below one. Checked updates constrain the reconstruction of selected prefix scores on two cross-fitted training folds. A held-out audit measures score preservation. This controls a surrogate for arm preservation and gives no guarantee for arm geometry or object use. We therefore evaluate each separately.

\newpage

## 3. A conditional response moment

Let $\mathcal F$ contain all pre-command variables, including state and observed features. Assume $E[a\mid\mathcal F]=0$, $E[aa^\top\mid\mathcal F]=I$ and $E[\epsilon a^\top\mid\mathcal F]=0$. Suppose
$$
x'=b(s)+(B_0+c(s)B_1)a+\epsilon.
$$
For each pre-command feature $\phi_j$ of zero population mean,
$$
K_j=E[\phi_j(x'-x)a^\top]=E[\phi_jc] B_1.
$$
**Proof.** Condition the increment times $a^\top$ on $\mathcal F$. Drift and the source observation drop out by centering of actions. The innovation term vanishes by assumption. Identity covariance leaves $B_0+cB_1$. Multiply by the feature and integrate. Its mean cancels $B_0$. A persistent action-independent background has zero direct contribution. The argument applies to increments and levels under the same moment conditions.

**Identification limits.** For a single switch, $\sum_j K_jK_j^\top=\|E[\phi c]\|^2 B_1B_1^\top$. Constant contact or features orthogonal to the switch erase the signal. A second switch $d$ produces $E[\phi_jd]B_2$ as well, including cross terms in the product. Alignment cannot distinguish physical usefulness from a nuisance actuator by this identity. Correlated policy actions and action-dependent camera or sensor errors can also invalidate the cancellation. The independent scalar model on the next page has no state-dependent response. Its nonzero object reward is an imposed sensitivity calculation, never a consequence of that model.

**Estimator.** Per seed, fit an eight-dimensional PCA map $U$, covariance $C$ of observations, and $F=(U^\top CU)^{-1/2}$ on 64 independent episodes. Rotate the eight whitened scores and last command jointly, then use all 55 degree-two monomials, with diagonal terms divided by $\sqrt{2}$. The rotation preserves this complete quadratic feature space. Regress score increments on current scores and actions. Let $V$ be residual covariance. Multiply residuals by $V^{-1/2}$ and center features using this same preliminary fold. Fit the concatenated moment twice on independent sets of 128 episodes each.

**Finite centering.** Conditional on the preliminary fold let $\delta=E[f]-\hat\mu$ and $M=E[r a^\top]$ for the transformed residual $r$. Using $f-\hat\mu$ shifts block $j$ by $\delta_jM$. The combined Frobenius norm of this shift is $\|\delta\|\|M\|_F$. Its estimated primary mean is .0170 using a 256-episode reference. This is a plug-in diagnostic with sampling error. The fitted constant response cancels under exact centering. Shared preliminary estimates can leave common bias.

\newpage

## 4. A signed reward and a restricted stability result

Given independent estimates $A,B$ conditional on the preliminary fold, $S_c=(AB^\top+BA^\top)/2$ has conditional expectation $\bar K\bar K^\top$ for the possibly biased conditional mean $\bar K$. The self-product adds a positive semidefinite noise term. In the primary development data the mean self trace was .1465, cross trace .0863, and cross trace after reference recentering .0853. Without contact these were .0568, −.00035 and −.00050. The residual unconditioned cross trace was .00269 in the primary case. Negative finite-sample eigenvalues are retained.

Set $T=FV^{1/2}$, $L=CUF$, $R=TS_cT^\top$ and $G=LRL^\top/\max(\|R\|_2,10^{-12})$. For encoder columns $W$, define $A_W=W^\top CW+\rho I$, $B_W=W^\top GW$. Subtract $\eta J$ from training loss, where
$$
 J=\mathrm{tr}(A_W^{-1}B_W),\qquad
 \nabla_W J=2GW A_W^{-1}-2CW A_W^{-1}B_W A_W^{-1}.
$$
This follows by differentiating the inverse and cycling the trace. Across 16 independent float64 matrix checks, the largest absolute derivative discrepancy was below $1.6\times10^{-15}$. The ridge $\rho=.001$ limits singularity and preserves orthogonal basis invariance. At zero ridge and full column rank this is the sum of Rayleigh scores on the whitened code subspace. A spectral normalization can amplify pure noise. Replication before $T$ need not imply specificity after $T$.

**Local model.** For independent unit-variance modes $u'=pu+\beta a+e$ and $o'=qo+\xi$, take independent white innovations with variances $1-p^2-\beta^2$ and $1-q^2$. Encode $z=s(u\cos\theta+o\sin\theta)$ and predict $bz+da$. For $h$ prior commands the residual arm lag covariance is $r=p(1-\beta^2\sum_{j=0}^{h-1}p^{2j})$, by subtracting products of the two command impulse responses. Write $v=\sin^2\theta$. Minimization over coefficients gives $b=p+(q-p)v$ and $d=s\beta\cos\theta$. For $0<s<1$ the profiled loss before the response term is
$$
 s^2[1-(p+(q-p)v)^2-\beta^2(1-v)] +(1-s)^2
 +\alpha s^2\left[\lambda-\frac{r+(q-r)v}{2s^2+\lambda}\right].
$$
The fitted coefficients have positive curvature for $s>0$. At the arm, angular mixed derivatives vanish by evenness. Interior positive profiled radial curvature therefore makes the full radial and predictor block positive definite by the Schur complement.

\newpage

## 5. When the incumbent loses local stability

For a fixed orthogonal reward with zero arm score and object score $g$, the unregularized reward adds $-\eta g v$. The pure-arm point remains stationary at $b=p,d=s\beta$ and the interior radial root of
$$
1-p^2-\beta^2+\alpha\lambda-\frac{\alpha\lambda r}{(2s^2+\lambda)^2}+1-1/s=0.
$$
Twice differentiating the profiled expression gives angular curvature
$$
\kappa=2s^2\left[\beta^2-2p(q-p)-\frac{\alpha(q-r)}{2s^2+\lambda}\right]-2\eta g.
$$
With a positive radial block and an inactive guard, negative curvature gives a saddle and positive curvature a strict local minimum in this model. At zero curvature the sign test is inconclusive. A tie in scores leaves angular curvature unchanged. A mixed term $2t\sin\theta\cos\theta$ gives gradient $-2\eta t$ at the arm, invalidating stationarity for nonzero $\eta t$. A reward favoring the incumbent can stabilize it. With the actual ridge and unit covariance, the reward is multiplied by $s^2/(s^2+\rho)$. In the scalar example below the implemented ridge changes the curvature shift from −.30000 to −.29968, verified by differentiating the training reward. A nonzero arm score also changes the radial equation. Active constraints may exclude a descent direction.

![](figures/02_stability.pdf){width=99%}

**Figure 2.** Left, analytic curvature and central differences with step $10^{-4}$. Right, mean squared cosines of the two leading left singular subspaces on independent folds, with 95% seed intervals (16 seeds), the .50 threshold and the 95th percentile of 40 episode shifts. Curvature uses the ideal zero-ridge reward.

For $p=.90,q=.95,\beta=.40,\alpha=\lambda=.10,h=10$, the stationary scale is .96211. The other block's smallest eigenvalue is 1.37668. At $g=1$, curvature changes from .06168 to −.23832 for $\eta=.15$. The gradient norm is below $2\cdot10^{-14}$. At $t=.20$ its norm becomes .060. All 64 finite differences match within $10^{-6}$. This calculation does not establish a saddle for contact dynamics, EMA training or a constrained vector encoder.

\newpage

## 6. Frozen synthetic experiment

**Model and data.** The state has two arm coordinates, two object coordinates and four distractors. Arm and object persistence are .92 and .995. Independent standard Gaussian commands enter both with coefficient .35, gated on the object by proximity before the action. Innovation scales are .05 and .01. Distractors have persistence .20 and noise 1.5, or .99 with variance matched. The actuator stress case adds $.90\,1_{\{s_7>1\}}a$ to distractors five and six. Each seed fixes an orthonormal mixing into 32 noisy observations, with sensor noise .05. Radius calibration uses training simulations only. Ground truth constructs the benchmark and biased initialization and evaluates the models. The response objective sees only observations and commands.

**Design.** The primary biased width-three task has mean training contact .0512. We compare 14 methods on the same 128 seeds and five methods on the same IDs in each of six additional conditions. This yields 5,632 final method–seed–condition observations from 128 independent seed clusters. A ledger found no overlap with 948 recorded or reserved prior IDs. Pilot 9100–9115, calibration 9200–9231 and confirmation 9400–9527 are separate. We chose .15 among .01, .05, .15 on validation object readout subject to arm, geometry and stall limits. Pilot .352 versus .280 for H1 fell to .344 versus .334 in calibration. We froze the choice before confirmation.

**Optimization.** Start from the identical H1 encoder, dynamics and Adam state after 150 updates on 32 episodes. Give all methods the same additional 320 episodes for 450 continuation updates, 24 windows per batch, 17 frames after ten history steps, learning rate .003, 64 sliced directions, $\lambda=\alpha=.10$. Use the last checkpoint. The main checked rule uses .015 training tolerance with projection, backtracking and rollback. A held error above .03 or at least 5% fully rejected updates counts as failure. The primary one-sided 95% exact upper bound must be below .05.

**Statistics.** Planning used worst paired calibration standard deviations .1741 for readout and .0201 for regret. Gaussian marginal planning for 80% power at .10 and .020 gave 45 seeds after correction. The floor of 128 applied. This gives no joint power guarantee. We use 10,000 paired training-seed bootstrap draws, retaining every shared goal together. The object family has five 99% intervals. The nine response and nine regret contrasts use 99.722% intervals. The matched family uses ten 99.5% intervals. These Bonferroni adjustments apply within families. Other intervals are descriptive 95% intervals. Inference is conditional on common optimization streams. No test checkpoint selection or seed exclusion was allowed.

\newpage

## 7. Subspace agreement and specificity

The primary response passed development screening. Mean overlap was .970 against a shifted-command cutoff of .315. The leading eigenvalue averaged .04745 versus .00241 under shifts. The smallest averaged −.00193. The no-contact control failed the signal screen (.204 versus .337). We retained it as a negative control by applying the same frozen reward. Replication is measured in residual-whitened coordinates. Deployment in the trace loss changes the metric.

![](figures/03_specificity.pdf){width=99%}

**Figure 3.** Left, explanatory analysis on 16 development seeds. Map the two leading eigenvectors of $R$ back through $U F^{-1}$, orthonormalize, and measure squared projection on the known mixing columns divided by two. Right, final readout means with 95% intervals over 128 seeds. H1 is ordinary one-step alignment. KeepC is checked CPA. RH and RC are checked H1 and CPA with the shared response reward.

| Condition | H1 object | RH object | RC object | RC arm | RC stalls | RC−H1 regret |
|:--|--:|--:|--:|--:|--:|--:|
| Biased three | .372 | .395 | .398 | .965 | 0 | −.00055 |
| Biased four | .995 | .971 | .970 | .995 | 0 | −.00308 |
| Standard six | .995 | .991 | .991 | .996 | 0 | −.01253 |
| Standard three | .504 | .564 | .564 | .797 | 0 | +.00501 |
| Persistent four | −.123 | .813 | .656 | .811 | 82 | +.02974 |
| Second actuator | .376 | .406 | .413 | .962 | 0 | +.00014 |
| No contact | .276 | −.190 | −.192 | .996 | 0 | 0 |

In the primary task the mapped object share fell from .566 before the metric change to .300 after it. With a second actuator, the final nuisance share was .9994 despite .941 overlap. In the persistent condition the mapped object share was .967. RH gained more object readout than RC, with 44 stalls versus 82. RC failed 83 audits or stall checks there and increased regret by .02974 [.02477, .03473]. At width six regret improved by .01253 [.00799, .01714] although H1 already retained the object. This secondary result does not isolate recovery. Without contact all action banks tied and normalization promoted a noisy signal.

\newpage

## 8. Retention under capacity competition

![](figures/04_capacity.pdf){width=99%}

**Figure 4.** Left, individual primary seeds and method means. Dashed lines mark .70 on both probes. Right, object differences between randomized whole-model policies with the same validation arm target .970. The full test arm mismatch is at most .00286. Intervals account for ten comparisons. The capacity comparator mixes H1 with a weaker unprotected CPA objective.

**Primary test.** RC reaches .39800 object $R^2$ versus .37231 for H1. The paired difference .02570 [−.00603, .06026] misses .10. Relative to RH the difference is .00299 [−.00033, .00684]. Relative to checked CPA without the reward it is −.01041 [−.03990, .02155]. All five adjusted object intervals include zero. RC retains .96454 arm versus .98423. Arm distance Spearman drops .01585. The one-sided lower bounds are −.02243 and −.02271, within the −.05 margins. Passing both margins still costs some arm information.

Joint success changes from zero to one of 128. At widths four and six RC reaches 125 and 128 of 128 versus 128 for H1 in each case. There are zero primary RC stalls and zero held errors above .03, for an upper failure bound of .02313. The tight dual comparator has two failures, upper bound .04837. These rates describe selected-score preservation. One successful joint representation shows how much remains unresolved.

**Independent probe fits.** With 12, 64 and 256 nested fit episodes and another 256 test episodes, the object gains are .0114, .0110 and .0100. At 256 the interval is [.00582, .01444]. The original five-step prediction gain is .01641 [−.00808, .04225]. More stable fits support a small readout gain. They also put its magnitude well below the target.

**Capacity matching.** The validation weights mix complete policies in expectation, without mixing encoders within a seed. All ten test comparisons meet the .01 arm mismatch rule. None establishes greater object content. Relative to matched H1 the gain is .00370 [−.02718, .03800]. Relative to matched RH it is .00229 [−.00132, .00647]. This is a finite policy comparison, with no optimal-frontier claim.

\newpage

## 9. Attribution and compute

| Width three | Arm | Object | Hit error | Free error | Regret | Success (%) |
|:--|--:|--:|--:|--:|--:|--:|
| H1 | .9842 | .3723 | .8272 | .0306 | .27140 | 2.08 |
| KeepH | .9843 | .3722 | .8277 | .0304 | .27165 | 2.07 |
| KeepC | .9595 | .4084 | .8158 | .0429 | .26945 | 2.29 |
| RH | .9652 | .3950 | .8729 | .0344 | .27152 | 2.12 |
| RC | .9645 | .3980 | .8668 | .0353 | .27085 | 2.13 |
| All | .9623 | .4002 | .8319 | .0392 | .27248 | 2.14 |
| Hist | .9653 | .3952 | .8731 | .0343 | .27182 | 2.14 |
| Perm | .9605 | .4055 | .8223 | .0420 | .26989 | 2.21 |
| Dual | .9619 | .4041 | .8686 | .0362 | .27179 | 2.23 |
| HeadH | .9860 | .3683 | .7970 | .0298 | .26342 | 2.28 |
| HeadC | .9594 | .4082 | .7751 | .0439 | .26181 | 2.53 |
| Clock | .9845 | .3630 | .7913 | .0304 | .25748 | 2.47 |
| Light03 | .9330 | .4367 | .7967 | .0507 | .26873 | 2.24 |
| Light06 | .6954 | .7123 | .8007 | .0689 | .27758 | 2.39 |

KeepH and KeepC share checked protection. All protects every prefix score. Hist shifts the history across windows. Perm shifts commands across episodes in the reward moment. Dual uses a tight Lagrange penalty. The two Light variants are unprotected CPA at .03 and .06. The heads add a learned command-linear term with coefficients from bounded quadratic code features and no reward.

![](figures/05_compute.pdf){width=97%}

**Figure 5.** Orange time is response estimation. The interaction is $(RC-RH)-(KeepC-KeepH)$, −.03324 [−.04100, −.02590] on object readout. Without the reward CPA gains .03622 [.02904, .04415] over KeepH with an arm cost of .02487. The reward weakens this contrast.

Clock used the frozen ratio of elapsed batch times, giving 1,961 updates. GPU contention changed during execution. H1 took 7.58 s, RC took 26.06 + 6.95 s, and Clock took 13.01 s with 36 audit violations. The intended equal-time comparison was under budget. Its lower regret cannot establish a matched compute result.

\newpage

## 10. Physical action choice and paper decision

Each seed supplies 32 contact, 32 near-miss and 32 far starts, balanced by design. Near misses lie within .25 of the boundary on the outside. Goals shift only the object by .50 and redraw sensor noise. For each start simulate 32 sequences of five Gaussian commands using cloned states and common innovations. Choose the nearest predicted terminal latent to the observed goal. Regret is selected object distance minus the best available object distance. The physical ranking ignores arm cost while the latent goal includes the arm and nuisance features. This mismatch limits attribution.

![](figures/06_decision.pdf){width=99%}

**Figure 6.** Left, adjusted intervals for candidate regret minus each control, with the −.020 target against H1. Right, descriptive 95% intervals by initial proximity. The benchmark uses 12,288 primary goals clustered in 128 paired seeds. It represents a balanced open-loop test.

The oracle reaches .20 distance on 35.16% of banks. All candidates tie on 17.85%. The 10th, 50th and 90th percentiles of random-choice regret are .000, .306 and .790. RC changes 37.48% of H1 choices. Mean regret changes by −.00055 [−.00580, .00454]. Success rises .057 percentage points [−.187, .301] and mean arm displacement increases .01307 [.01005, .01614]. A separate object-probe scorer gives .3476 regret for RC, compared with .3459 for uniform choices. Labels never enter the primary score.

RC contact error increases .03960 [.01204, .06864] versus H1, even as it beats RH by .00608. Free error rises .00462, upper bound .00784 within .02. Signed gain contrast drops from .00579 to .00472. Adding the interaction head to checked H1 and CPA reduces regret by .00824 and .00765 and raises contrasts to .0293 and .0298. The head helps both. RC beats neither head on regret.

**Conclusion.** We can locate a loss between encoding and action prediction, derive a restricted stability criterion and measure a small conditional alignment effect. The proposed reward fails the joint recovery and utility claim. Preserve the negative result, stop synthetic tuning and withhold visual training. Any subsequent transfer decision needs separate review.
