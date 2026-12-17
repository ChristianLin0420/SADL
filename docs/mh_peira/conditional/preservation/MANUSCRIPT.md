---
title: "Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment"
date: "Research manuscript for review · 17 December 2026"
fontsize: 11pt
geometry: margin=0.82in
colorlinks: true
linkcolor: teal
urlcolor: teal
header-includes:
  - \usepackage{microtype}
  - \setlength{\parskip}{5pt}
  - \setlength{\parindent}{0pt}
---

## Abstract

An action-conditioned world model can learn the robot arm at the expense of the manipulated object. We study whether changing the alignment objective can dislodge this incumbent while retaining useful arm information. Conditional Predictive Alignment (CPA) discounts cross-time correlation explained by past commands. We add a constraint on the recoverability of action-responsive features from a frozen checkpoint. In an independent two-mode model we derive a stability transition and solve the constrained competition exactly. In a three-coordinate contact experiment, protected CPA improved object readout by .046 over ordinary one-step alignment (H1), with a paired 99% interval of [.016, .094]. Arm readout fell by .024, within the specified .05 margin. Five-step predicted object readout improved by .034. The effect missed our practical target of .10. Only two of 40 models passed both readability thresholds, and none did on a larger independent evaluation. With four coordinates, H1 and CPA both restored all 40 newly selected donors. We find evidence for controlled redistribution of predictive content. Faster recovery and better visual control remain unestablished.

## 1. Why a useful feature becomes an obstacle

An arm moves in response to almost every command. A block moves only intermittently. A predictor can reduce its error by encoding arm dynamics first. Under finite capacity, the already useful arm direction may also resist entry by a block direction. We call this local resistance *incumbent lock-in*. High effective rank alone cannot tell us which physical variables survived.

We separate three questions. Can an objective change local stability? Can it improve object access while retaining the arm? Does that access enable better predictions and decisions? A local saddle calculation addresses the first question. We use paired interventions for the second and distinguish predictive readout from physical control for the third.

The paper studies a learning intervention without object labels in training. Its main empirical claim is restricted to the synthetic setting. We retain the original failures, the unchanged thresholds and the distinction between an ideal constraint and the implemented penalty.

\newpage

## 2. Learning objective

Let $X,Y$ stack adjacent codes from a shared encoder, with $n$ source–future pairs. Rows of $W$ contain only commands strictly preceding the source, using the same history for both views. With the Moore–Penrose inverse, write $P=WW^+$ and $R=I-P$. Define

$$
S_R=(X^\top RY+Y^\top RX)/n,\qquad
N=(X^\top X+Y^\top Y)/n,\qquad Q=(N+\lambda I)^{-1}.
$$

With positive ridge $\lambda$, minimize
$$
\mathcal L_0=\mathcal L_{\rm pred}+\gamma\mathcal R_{\rm SVReg}
+\alpha E_R,\qquad
E_R=-\tfrac12\operatorname{tr}(S_RQ)+\tfrac{\lambda}{2}\operatorname{tr} N.
$$

The predictor sees the full code and current action. Both temporal views receive gradients. SVReg penalizes squared shortfall of standard deviation below one along random unit directions. Only the cross moment uses the residual projector. Ordinary H1 uses $R=I$. At fixed features the difference $E_R-E_I=\operatorname{tr}(X^\top P Y Q)/n$ is signed. A predictable feature can lose alignment reward. A negative projected cross moment reverses the effect.

**Selective preservation.** Freeze a common checkpoint. On the first training fold, whiten its features and strictly past commands, then take the singular vectors of their cross-covariance. Retain the teacher-side canonical scores whose signed correlation with the corresponding history variates on the second fold exceeds .10 and every nonzero cyclic episode shift. This is a replication heuristic, not a causal identification test. Let $U$ be the selected teacher scores, $Z$ the current code and $L$ an auxiliary decoder. For centered variables the ideal constraint is

$$
e(Z)=\min_L\|U-ZL\|_{\rm op}^2/n\le\epsilon .
$$

The largest squared singular value controls the worst teacher combination. Coordinates may rotate. The teacher, histories and auxiliary decoder add no inference-time inputs. A full-rank teacher can preserve the original lock-in. An empty anchor supplies no protection. We retain both outcomes if encountered.

**Operational version.** We fit an affine ridge decoder by mean squared error on one fold and measure the worst residual direction on another. We penalize constraint violation by dual ascent. This differs from solving the ideal problem exactly. Section 8 measures the discrepancy.

\newpage

## 3. Stability of an occupied direction

Let $u,o$ be independent stationary centered unit-variance arm and object modes,
$$
u_{t+1}=p u_t+\beta a_t+\eta_t,\qquad o_{t+1}=q o_t+\xi_t .
$$
Assume centered i.i.d. unit-variance commands independent of the present state, independent white innovations with positive variances $1-p^2-\beta^2$ and $1-q^2$, and vanishing cross-mode residual covariances. Let $z=s(\cos\theta\,u+\sin\theta\,o)$, $s>0$. Predict by $bz_t+d a_t$. Put $v=\sin^2\theta$. For the previous $H$ commands, the population linear residual lag-one cross moments are
$$
r_u=p(1-\beta^2\textstyle\sum_{j=0}^{H-1}p^{2j}),\qquad r_o=q.
$$
Indeed, the history coefficients in the two arm views are $\beta p^j$ and $\beta p^{j+1}$. Subtract their inner product from $p$.

**Proposition 1.** Suppose the profiled pure-arm radial objective has an interior minimum $s_*\in(0,1)$ with positive second derivative. Define
$$
D(s)=\beta^2-2p(q-p)-\alpha(r_o-r_u)/(2s^2+\lambda).
$$
At $(s_*,0,p,s_*\beta)$ the full gradient vanishes. Angular curvature is $2s_*^2D(s_*)$. Positive curvature gives a strict local minimum in these coordinates. Negative curvature gives a strict saddle.

**Proof.** Orthogonality yields optimal coefficients $b=p+(q-p)v$, $d=s\beta\cos\theta$. Substitution gives the profiled loss
$$
F=s^2[1-(p+(q-p)v)^2-\beta^2(1-v)]
+\gamma(1-s)_+^2+
\alpha s^2\left(\lambda-\frac{r_u+(r_o-r_u)v}{2s^2+\lambda}\right).
$$
Hence $F(s,v)-F(s,0)=s^2[D(s)v-(q-p)^2v^2]$. Since $v=\theta^2+O(\theta^4)$, this yields the stated curvature. Symmetry annihilates the angular mixed derivatives at zero. The predictor Hessian is $2\,\mathrm{diag}(s^2,1)$ and the radial Schur complement is positive by assumption. This proves the full local claims. At zero curvature the second-order test is inconclusive.

**Scope.** We make no stationarity claim about trained nonlinear contact models. In the earlier contact searches a stationary object-deficient point was not established. A negative direction alone cannot certify a saddle. Even a strict saddle need not move from exactly symmetric initialization.

\newpage

## 4. When does escape preserve the incumbent?

**Single crossing.** For $q\ge p>0$, $\beta\ne0$ and $\alpha,\gamma>0$, the curvature sign changes at most once over the sequence of interior stationary scales. Indeed,
$$
F_s(s,0)/(2s)=1-p^2-\beta^2+\alpha\lambda
-\frac{\alpha\lambda r_u}{(2s^2+\lambda)^2}+\gamma(1-1/s).
$$
This increases in $s$ and increases as $r_u$ falls. Its zero moves to smaller $s$. Meanwhile $q-r_u$ increases from a nonnegative value. Thus $D(s_*)$ decreases. A crossing need not occur.

**Proposition 2.** For the ideal teacher $U=u$, the optimal scalar reconstruction error is $1-\mathrm{Cov}(z,u)^2/\mathrm{Var}(z)=v$. At fixed scale and $0<\epsilon<1$, minimizing the profiled loss over the feasible arc is equivalent to minimizing a concave quadratic on $[0,\epsilon]$. The boundary wins if $D(s)<(q-p)^2\epsilon$, the incumbent wins if the inequality is reversed, and both tie at equality. For $D(s)<0$ the loss decreases strictly up to the boundary. A positive budget leaves an open neighborhood of zero angle feasible, preserving the local escape direction. At $\epsilon=0$ that direction disappears.

![](figures/theory.png)

**Figure 1. Stability, displacement and capacity.** Each history length in a uses its own stationary scale. At ten commands, b shows the fixed-scale constrained minimum. Panel c evaluates the distinct capacity argument of Section 5.

At $p=.90,q=.95,\beta=.40,\alpha=.20,\lambda=.10,\gamma=1$, curvature goes from +.11868 for H1 to −.00840 at ten commands. The first negative value occurs at nine. Six budgets, each at 1,001 mixtures, agreed with the explicit scalar decoder and loss difference. Our earlier 11,687-cell sweep verified signs by perturbations and angle-only descent. Near the threshold, 23 of 40 finite samples had negative curvature at eight commands despite positive population curvature. Numerical checks support the calculation under its assumptions.

\newpage

## 5. What can a preservation budget certify?

**Proposition 3 (a conditional decoder guarantee).** Let $A$ contain $m$ centered, variance-one arm targets. Suppose a fixed decoder $B$ has normalized error $\delta=\|A-UB\|_F^2/(nm)$ and observed residual $e=\|U-ZL\|_{\rm op}^2/n$ on the same sample. Absorb intercepts into the fitted predictions. The composed decoder satisfies
$$
R^2_{\rm composed}\ge 1-\left(\sqrt{\delta}+\sqrt{e/m}\|B\|_F\right)^2 .
$$
Add and subtract $UB$, apply the triangle inequality and $\|(U-ZL)B\|_F\le\|U-ZL\|_{\rm op}\|B\|_F$, then normalize. A weak teacher or ill-conditioned decoder can make the guarantee vacuous. It applies to this composed decoder, with actual error on the evaluation sample. It does not certify an independently fitted probe.

**Transfer across samples.** For linear features $X$ centered by the same fit-fold mean, a fixed residual map $M$ gives $e=\lambda_{\max}(M^\top C M)$ with $C=X^\top X/n$. The Rayleigh quotient gives
$$
|e_{\rm eval}-e_{\rm train}|\le\|M\|_{\rm op}^2\|C_{\rm eval}-C_{\rm train}\|_{\rm op}.
$$
This deterministic sensitivity statement requires no independent frames. It supplies no distribution-free generalization rate. A nominal budget alone cannot replace the observed $e$.

**Proposition 4 (capacity).** Normalize each of the four centered target columns of $Y$ to unit Euclidean norm, arm first. Write $C=Y^\top Y$ and $D_t=\mathrm{diag}(\sqrt t,\sqrt t,1,1)$. For width $k$, group-average affine readouts satisfy for every $t\ge0$
$$
tR^2_{\rm arm}+R^2_{\rm obj}\le B_k(t)=\tfrac12\sum_{j=1}^{\min(k,4)}\lambda_j(D_t C D_t).
$$
Even the best evaluation-fit projection of $YD_t$ into the centered code span has rank at most $k$. Its squared norm is bounded by the leading squared singular values. Divide by two for the group means. This applies to nonlinear encoders with affine probes.

For a mean arm floor $a$, minimize $\overline B_k(t)-ta$ with one common weight. Using 4,001 weights in $[0,4]$, the earlier 20 seeds at $k=3,a=.93$ yielded .727 on archived samples and .620 with 1,024 new trajectories per seed. The bound allows oracle fits and need not be attainable. These data are separate from the 40 confirmation seeds.

\newpage

## 6. Experimental design

**Contact system.** Two arm coordinates have persistence .92, command gain .35 and innovation scale .05. Two object coordinates have persistence .995, scale .01 and gain .35 only on contact. A distance threshold is calibrated on separate training trajectories for approximately 5% contact. Four distractors have persistence .2 and innovation scale 1.5. An orthonormal mixing map per seed gives 32 observation channels with noise .05. A linear encoder and nonlinear action-conditioned predictor compete for limited capacity. Initialization puts 99% of squared signal weights on the arm in the primary experiment.

**Common starting point.** Each of 40 seeds (5500–5539) gets 150 H1 updates followed by 450 matched updates. Every continuation starts with the same encoder, predictor and Adam state per seed. We reset the auxiliary statistics for all branches. Windows contain 17 scored frames and ten preceding commands. The batch size is 24, Adam learning rate .003, variance weight one with 64 projections, alignment weight .10 and ridge .10. Probe fits use 12 separate trajectories. The primary test uses 12 further trajectories per seed of length 129. Endpoint test scores alone determine the decision.

**Pilot.** Eight validation seeds (5400–5407) yielded the following changes against H1. We chose the largest object gain within .05 mean arm loss.

| Budget | Object gain | Arm change | Choice |
|---:|---:|---:|---|
| .01 | +.010 | −.006 | |
| .03 | +.035 | −.026 | Frozen |
| .07 | +.075 | −.058 | Outside margin |

The pilot paired SD .0357 suggested a detectable effect of .0193 at nominal 80% power for a two-sided .01 test with 40 pairs. The observed SD was .1006. The pilot understated variability. We report paired percentile intervals using 10,000 seed draws, with two-sided 99% intervals for the five primary object contrasts and 95% descriptive intervals elsewhere. We keep the prespecified .10 practical target and one-sided .05 arm margin.

**Identification.** Cross alignment type (H1 or CPA) with protection. Shuffle history only in the alignment term for the protected shuffle control. Its teacher remains correct. Compare also a rank-matched random anchor, full canonical scores, extra H1 updates, multi-horizon alignment, SVReg and a gated Slow continuation. Every branch shares the H1 prefix. A Slow continuation with a new gate is an adaptation comparator. Earlier from-scratch results are reported separately.

\newpage

## 7. Does the method protect the arm?

![](figures/allocation.png)

**Figure 2. Width-three competition.** The protected arm trajectory initially dips and partially recovers as the multiplier rises. P-H1 and P-shuf. use identical teacher selection. The right panel displays simultaneous comparisons, with the practical target applying to the H1 row.

| Continuation | Object | Arm | Five-step | Arm $\rho$ | Joint |
|---|---:|---:|---:|---:|---:|
| H1 | .326 | .962 | .251 | .793 | 1/40 |
| CPA | .918 | .529 | .792 | .446 | 0/40 |
| Protected H1 | .321 | .966 | .248 | .796 | 1/40 |
| **Protected CPA** | **.372** | **.938** | **.285** | **.767** | **2/40** |
| Protected shuffle | .319 | .967 | .247 | .797 | 1/40 |
| History shuffle | .324 | .963 | .249 | .794 | 1/40 |
| Random anchor | .657 | .699 | .533 | .577 | 3/40 |
| All scores | .344 | .938 | .258 | .767 | 2/40 |
| Longer H1 | .327 | .959 | .264 | .793 | 1/40 |
| Multiple lags | .436 | .864 | .333 | .723 | 3/40 |
| Slow adaptation | .511 | .804 | .444 | .644 | 1/40 |
| SVReg | .304 | .980 | .237 | .815 | 1/40 |

The protected CPA gain was +.046 [.016, .094] versus H1, +.052 [.026, .099] versus protected H1, +.053 [.025, .105] versus protected shuffle, +.048 [.017, .102] versus shuffle and +.068 [.037, .118] versus SVReg. All five intervals exclude zero. The H1 contrast missed the practical target. Arm change was −.024 with a one-sided lower endpoint of −.031. Five-step object gain was +.034 [.011, .066]. Arm-distance Spearman correlation fell .026 [.017, .036]. Effective rank changed by −.003 [−.011, .003]. A nearly unchanged spectrum can accompany meaningful changes in content and geometry.

\newpage

## 8. Attribution and sensitivity

![](figures/audit.png)

**Figure 3. What protection buys.** The training and evaluation residuals can fall on opposite sides of the same tolerance. Panel b uses the observed evaluation residual in Proposition 3. Panel c pairs the same encoders across two sets of test trajectories.

The protection-by-conditioning interaction, $(\mathrm{protected\ CPA}-\mathrm{protected\ H1})-(\mathrm{CPA}-\mathrm{H1})$, was −.540 [−.645, −.446] for object readout and +.405 [.362, .446] for arm readout. The constraint sharply limits substitution. On its own, protecting H1 moved object readout from .326 to .321. Correct alignment history contributed a measurable increment under the same constraint.

**How reliable was protection?** The selection rule retained two directions for every teacher. We cannot infer adaptive rank selection beyond this setting. For protected CPA the final training residual averaged .0303, exceeding .03 on 22/40 seeds. The independent test residual averaged .0354 and exceeded the budget on 24/40. The maximum was .0638. On average the teacher, composed decoder and lower bound scored .981, .944 and .901. Every composed score exceeded its bound. This conditional guarantee coexists with frequent budget violations.

**Influence.** Object R² rose on 36/40 seeds relative to H1. Only one improved both scores. Thirty-one improved the object while losing at most .05 arm R². The median object gain was .030. Seed 5526 gained .598 at an arm cost of .075. Omitting this most influential seed for diagnosis reduces the mean gain to .032. The published primary estimate retains every seed.

**Independent trajectories.** Reapplying all 480 saved encoders with the same probe fits reproduced primary scores within $2\times10^{-15}$. On 256 fresh trajectories per seed, object readout was .474 versus .442 for H1, a gain of .032 [.019, .048]. Arm change was −.023 [−.033, −.014]. Joint success was 0/40 for both. Against protection of all scores the gain shrank to .0067 [.0007, .0146]. The equal-weight arm-plus-object difference versus H1 was .0087 [−.0001, .0199]. The evidence for more total readable content is weak.

\newpage

## 9. Recovery after observed loss

We selected donors that began with validation object R² at least .70, then scored below .70 at both updates 1,900 and 2,000 while maintaining arm R² at least .70. The archived 68 of 400 donors provide an exploratory replication. The independent bank selected 40 of 200 new candidates. Each branch receives the same saved model, Adam moments, batch draws and 600 updates at .003 with 64 windows. Validation uses separate probes. Test scores are collected at the endpoint. No donor is selected by treatment response.

Define $d_t=\max(0,.70-A_t,.70-O_t)$ from validation arm and object scores. Our early recovery statistic is the trapezoidal area over updates 0–100 divided by 100. We measure at 0, 5, 10, 20, 30, 40, 50, 75 and 100. Confirmation requires two successive joint successes. These criteria distinguish early return from endpoint readability.

![](figures/recovery.png)

**Figure 4. Recovery trajectories.** The protected curves nearly coincide. The paired differences retain an influential archived donor. Lower deficit favors faster recovery.

| Fresh continuations | Deficit | Confirmed by 100 | Joint test | Five-step |
|---|---:|---:|---:|---:|
| SVReg | .23005 | 13/40 | 13/40 | −.059 |
| H1 or protected H1 | .01748 | 40/40 | 40/40 | .900 |
| CPA or protected CPA | .01763 | 40/40 | 40/40 | .900 |
| Protected shuffle | .01756 | 40/40 | 40/40 | .900 |

The fresh protected CPA minus protected H1 difference was +.00015 [−.00016, .00047]. Both confirmed at median update 20. All aligned arms recovered 68/68 archived donors, versus 21/68 for continued SVReg. The archive deficit difference was +.00082 [−.00034, .00261]. No logged donor lost arm readability. The budget was never active for aligned restarts. Encoder arrays and endpoint metrics matched exactly for each protected and unprotected counterpart. We cannot attribute a rescue advantage to protection or conditioning.

\newpage

## 10. Boundary conditions and downstream evidence

**Spare capacity.** All six matched continuations achieved joint readability in every width-four and width-six seed. At width four H1 and protected CPA reached .995 object readout, with five-step readout .879 for both. At width six, protected CPA and H1 had arm-distance correlation .616 and .710. Preserved accessibility is compatible with distorted geometry. An earlier from-scratch width-four comparison favored Slow over unprotected CPA for five-step prediction (.939 versus .872).

**Persistent distractors.** At distractor persistence .99, with innovation variance adjusted to keep stationary variance fixed, none of the six arms achieved joint readability. Protected CPA scored .771 on the arm and −.139 on the object. Unprotected CPA scored −.102 and −.036. H1 scored .861 and −.121. The constraint saved much of the arm relative to CPA. It did not discover the relevant object. Persistence unexplained by commands can belong to a background.

**Historical visual evidence only.** Earlier adaptations used three frozen image encoders per environment and 64 updates of the heads and predictor. They used unprotected objectives. In Cube, projected height R² was .369 for CPA, .371 for H1 and .316 for SVReg. Five-step prediction scored −.478, −.629 and .256 respectively. In PushT, CPA and H1 both read out block XY at .830 but one CPA rollout scored −18.824. The independent tabletop displacements cannot establish independent Cube height sensing.

The evaluation adapter reproduced historical paired control contrasts across 1,152 trials. On the fixed candidate bank, CPA and H1 chose identical sequences on all 36 lifts. Four lower-target choices differed, all with higher CPA error. Standard CEM gave both 3/48 lift successes. With routed proposals, CPA reached 16/48 versus H1's 10/48, while shuffled futures and SVReg reached 15/48 each. The balanced routed difference versus H1 was +9.38 percentage points [−6.25, 27.08]. Earlier full-model work also found shared proposal gains. The earlier exact fallback command replay failed despite agreement on later independent lower-target outcomes. That limitation remains open.

**Decision.** The protected method passed the average arm margin and five object contrasts. It missed the prespecified useful effect size and did not establish faster recovery. We have no visual results for protected CPA. No images were used to train it. Neither the earlier planner gains nor the new synthetic improvements establish a downstream advantage.

\newpage

## 11. Related work and implications

[Arbel, Terver and Ponce](https://arxiv.org/abs/2605.17671) motivate predictive alignment through a trace objective. The shared encoder, residualization, prediction loss, sliced variance term and preservation constraint require separate landscape analysis. The strict-saddle conclusion here applies only at the stationary points and under the assumptions stated in Section 3.

[Ren et al.](https://arxiv.org/abs/2611.35007) distinguish readable content from useful geometry and analyze competition between modes. Their work motivates the incumbent question and the need for a Slow comparison. [Sun et al.](https://arxiv.org/abs/2611.21596) study how variation reaches projected representations. We use the SADL research checkout without its supply penalty or SIGReg. Readout through the predictor adds a separate test of usable content.

[Partial CCA](https://proceedings.mlr.press/v32/mukuta14.html) addresses association after eliminating a third variable. [Projected functional regularization](https://openaccess.thecvf.com/content/CVPR2022W/CLVision/papers/Gomez-Villa_Continually_Learning_Self-Supervised_Representations_With_Projected_Functional_Regularization_CVPRW_2022_paper.pdf) learns a projection into previous features for continual self-supervision. [CF-JEPA](https://arxiv.org/abs/2610.00727) factorizes controllability. These precedents limit any broad novelty claim. We use action history twice, discounting its contribution to a temporal cross moment and selecting teacher scores for a spectral error budget. We directly compare full and selective linear score preservation. Neither is a reproduction of the published continual learner. We have no direct benchmark against CF-JEPA.

[Zhang and Li](https://arxiv.org/abs/2609.05461) motivate measuring action selection on a common bank. [Yin et al.](https://arxiv.org/abs/2611.41001) motivate separating search from the learned model. Our proposed evaluation freezes the bank and planner independently. A physical gain from wider proposal support cannot by itself establish improved learning.

**Conclusion.** A useful incumbent creates two different design requirements. The objective must allow another factor to enter, and the optimizer must limit how much incumbent information is lost. Our controlled study shows a measurable effect of correct history under matched protection. Its magnitude is modest and sensitive to the evaluation distribution. The most direct evidence of recovery after measured loss favors alignment generally. A claim of better control would require both a stronger learning result and independent physical decisions under matched search.

**Disclosure.** AI assistance was used for derivations, implementation, experiments, analysis, figures and drafting. This research manuscript is for human review. The accompanying study record distinguishes frozen, exploratory and historical comparisons.

\newpage

## Appendix A. Derivatives and reproducibility

**Alignment.** With $dQ=-Q(dN)Q$ and fixed history,
$$
dE_R=-\tfrac12\operatorname{tr}(Q\,dS_R)
+\tfrac12\operatorname{tr}[(QS_RQ+\lambda I)\,dN].
$$
Consequently $n\nabla_X E_R=X(QS_RQ+\lambda I)-RYQ$ and the future derivative exchanges $X,Y$. A frozen auxiliary with the current exact moments reproduces this first derivative. The Hessian must differentiate the solve. Optimization uses exponential moving averages, initialized at the first batch, with new-batch weight $.05+.225[1+\cos(\pi\min(t,T)/T)]$ thereafter. This changes the gradient. With positive semidefinite marginal moments, $\|\bar Q-Q\|\le\|\bar N-N\|/\lambda^2$ by the resolvent identity. The stability calculation concerns the exact population objective.

**Implementation.** For the linear encoder, $W_s$ denotes student weights, $M_0$ the frozen map from inputs to teacher scores. Split the 32 training episodes in half and apply the first-fold intercept throughout. Write $C_f,C_v$ for the resulting empirical second moments. We compute
$$
L=(W_s^\top C_f W_s+10^{-5}I)^{-1}W_s^\top C_f M_0,\quad
M=M_0-W_sL,\qquad e=\lambda_{\max}(M^\top C_v M).
$$
The gradients propagate through the ridge solve. For a simple top eigenvalue, the derivative with respect to its symmetric matrix is $vv^\top$ for a unit leading eigenvector $v$. At ties the implementation chooses one supporting subgradient. The direct feature implementation uses disjoint episodes and agrees with these sufficient statistics in tests. Its visual integration remains untested.

At each update add $\nu(e-\epsilon)+\frac12(e-\epsilon)_+^2$ and update $\nu\gets\mathrm{clip}_{[0,.5]}(\nu+.02(e-\epsilon))$ from zero, using the pre-update violation. The batch contains independent seed replicas. The optimizer clips gradients per replica. No arm or object labels enter these updates.

**Execution.** One NVIDIA L20Y, physical GPU 0, ran every accelerated job. For 40 width-three replicas the H1 and protected CPA continuations took 3.05 and 5.58 seconds respectively, excluding evaluation. Anchor setup took .094 seconds. The extra H1 comparison used 837 updates in 5.39 seconds. Protected CPA peak tensor allocation was about 165 MiB. These small-model timings do not extrapolate to visual training. The companion archive includes the exact protocol, hashes, paired histories, encoder arrays, analysis code and figure inputs.
