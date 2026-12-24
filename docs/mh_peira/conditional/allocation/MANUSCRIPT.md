---
title: "Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment"
date: "Pre-visual manuscript for review · 18 December 2026"
fontsize: 10pt
geometry: margin=0.85in
colorlinks: true
linkcolor: teal
urlcolor: teal
header-includes:
  - \usepackage{microtype}
  - \setlength{\parskip}{6pt}
  - \setlength{\parindent}{0pt}
  - \raggedbottom
---

## Abstract

A latent world model can devote its capacity to an easily predicted robot arm while losing the sparsely moving object. Conditional Predictive Alignment (CPA) discounts temporal correlations explained by past commands. We derive a stability transition for an independent two-mode model and show why escaping the incumbent can still trade one useful feature for another. We introduce a checked optimizer that limits reconstruction error on selected action-responsive features, characterize the best remaining alignment direction, and test whether the method improves object access at similar arm retention.

In 128 paired runs with three latent coordinates, checked CPA gained .0106 object $R^2$ over one-step alignment (H1) and lost .0089 arm $R^2$. The adjusted interval for the object gain included zero. The original target was +.10. No primary run exceeded .03 held-out teacher error. Tightening a dual penalty achieved the same observed audit count. Checked steps additionally enforced the training constraint throughout. At a validation-matched arm target, none of seven comparisons supported better allocation. With persistent nuisance features, 49 of 128 checked runs stalled. Both checked objectives recovered all 108 previously selected donors at width four. The results support bounded redistribution on the primary distribution and leave a selective efficiency advantage and improved control unestablished.

## What this study contributes

1. A stability calculation connects the conditioning history to escape from a locally preferred arm solution. A capacity bound and residual eigensystem separate this effect from efficient use of the remaining coordinate.
2. The checked update enforces two empirical reconstruction inequalities without adding inference inputs. We separate its effect from calibration using matched dual and full-score controls.
3. A frozen comparison tests actual arm and object readout, joint retention, computational cost and short rollouts. Independent probe fits and a persistent-background counterexample identify limits of the claim.

**Decision for review.** Hold visual training. The paper title states the research problem. The evidence supports a conditional escape mechanism in a restricted model, with important negative findings about downstream benefit.

\newpage

\large

## 1. Why the incumbent persists

A robot arm moves after nearly every command. An object may move only on contact. A predictor can exploit the first signal and leave no usable coordinates for the second. We ask whether a change in the learning objective can recover the missing information and still support action. High rank alone cannot answer this question.

For $n$ adjacent pairs let $X,Y$ contain the two views of the shared encoder. The rows of $H$ contain ten commands ending immediately **before** each source frame. Put $P=HH^+$ and $R=I-P$ for CPA. Ordinary one-step alignment (H1) uses $R=I$. Define

$$
S_R=(X^\top RY+Y^\top RX)/n,\quad
N=(X^\top X+Y^\top Y)/n,\quad Q=(N+\lambda I)^{-1}.
$$

The training objective is full-code action-conditioned prediction error plus a sliced variance penalty plus $\alpha E_R$, where

$$
E_R=-\tfrac12\operatorname{tr}(S_RQ)+\tfrac{\lambda}{2}\operatorname{tr}N.
$$

Averaging squared shortfalls of standard deviation below one over random directions discourages collapse. Prediction receives the current command. Both time views receive gradients. Conditioning changes only the cross moment. In particular $E_R-E_I=\operatorname{tr}(X^\top P Y Q)/n$ has either sign. This asymmetry can remove a reward that maintains an action-responsive incumbent.

**Derivative.** From $dQ=-Q(dN)Q$, the exact derivative is

$$
dE_R=-\tfrac12\langle Q,dS_R\rangle+
\tfrac12\langle Q S_R Q+\lambda I,dN\rangle .
$$

A surrogate using these two frozen coefficients matches first derivatives at the current exact moments. Its Hessian omits coefficient derivatives. Training uses moving averages, so even the first derivative is approximate after initialization. The stationarity statements below concern direct population or fixed-sample energy.

**Connection to the earlier study.** We use the trace form from [PEIRA](https://arxiv.org/abs/2605.17671), the content-versus-geometry question and sliced regularization from the [synthetic content study](https://arxiv.org/abs/2611.35007), and the action-conditioned prediction setting of [SADL](https://arxiv.org/abs/2611.21596). The contact model, projector, constraints and analysis here have separate assumptions. Historical PushT and Cube measurements contain no tests of this checked learner.

\newpage

## 2. When a change in alignment destabilizes the arm

Let independent centered stationary unit-variance modes obey
$$
u'=pu+\beta a+\eta,\qquad o'=qo+\xi .
$$
Commands are independent, centered and standardized. Independent white innovations have variances $1-p^2-\beta^2>0$ and $1-q^2>0$. Write $z=s(\cos\theta\,u+\sin\theta\,o)$ with $s>0$ and $v=\sin^2\theta$. Predict $z'$ by $bz+da$. For a history of length $h$, the lagged command coefficients in $u,u'$ are $\beta p^j,\beta p^{j+1}$ for $j=0,\ldots,h-1$. Thus the residual lag cross moments are
$$
r_u=p(1-\beta^2\textstyle\sum_{j=0}^{h-1}p^{2j}),\qquad r_o=q .
$$

**Proposition 1.** At a pure-arm interior radial minimum $0<s_*<1$ with positive radial curvature, the full objective has a stationary point at $(s_*,0,p,s_*\beta)$. Its angular curvature is
$$
2s_*^2D(s_*),\quad
D(s)=\beta^2-2p(q-p)-\alpha(r_o-r_u)/(2s^2+\lambda).
$$
A negative sign gives a strict saddle. A positive sign gives a strict local minimum in this parameterization.

**Proof.** The least-squares coefficients are $b=p+(q-p)v$ and $d=s\beta\cos\theta$. After profiling, the objective with variance coefficient $\gamma$ becomes
$$
F=s^2[1-(p+(q-p)v)^2-\beta^2(1-v)]
+\gamma(1-s)_+^2+\alpha s^2\left(\lambda-\frac{r_u+(r_o-r_u)v}{2s^2+\lambda}\right).
$$
The first angular derivative vanishes at zero and the second equals twice the derivative in $v$ there. The mixed radial-angular term vanishes. The predictor block is positive definite, so the Schur complement gives the classification. A zero sign needs higher-order analysis.

**Cost of escape.** The minimum mean squared error for reconstructing $u$ from $z$ equals $v$. At fixed scale the loss change is $s^2[vD(s)-(q-p)^2v^2]$. On $[0,\epsilon]$ a minimum occurs at an endpoint. For $D<0$, the learner prefers the full budget. The new object share then equals the arm share surrendered. Instability alone cannot imply improved allocation efficiency. At equality of the endpoint losses both are minimizers. For zero budget the pure rotation is excluded.

This calculation allows no inference of a saddle for the nonlinear contact predictor. In particular, persistence and sparse interaction can correlate the two modes.

\newpage

## 3. How much useful capacity is available?

Let $F$ be the centered observations, $T$ the four centered physical targets scaled to unit column norm, arm first. For any matrix $G$ let $P_G$ project onto its column space. Let $A,O$ be the mean of the two coordinate readout scores for each group.

**Proposition 2.** For affine encoders of width $k$ and affine probes, for every $t\ge0$ and $D_t=\mathrm{diag}(\sqrt t,\sqrt t,1,1)$,
$$
tA+O\le B_F(t)=\tfrac12\sum_{j=1}^{\min(k,4)}
\lambda_j(D_tT^\top P_F T D_t).
$$
For a required teacher span $U\subseteq\mathrm{col}(F)$ of rank $r\le k$, replace the right side by
$$
\tfrac12\|P_U T D_t\|_F^2+
\tfrac12\sum_{j=1}^{\min(k-r,4)}
\lambda_j(D_tT^\top(P_F-P_U)T D_t).
$$

**Proof.** Centering removes the intercept. Optimal same-sample linear prediction projects each target into the code span. Any other affine decoder has at least its residual sum of squares. The sum of explained squares in the best $k$ dimensions equals the sum of leading squared singular values of $P_FTD_t$. Requiring $U$ splits off its fixed contribution. The remaining orthogonal projector has at most $k-r$ dimensions inside the range of $P_F-P_U$. The same argument applies, and choosing the leading left singular vectors attains the bound for a label-informed same-sample encoder. This construction supplies a ceiling only.

**A diagnostic for reallocation.** At common weight $t$ define $s_t=B_F(t)-tA-O$. Paired on identical episodes,
$$
\Delta O=-t\Delta A-\Delta s_t.
$$
At equal arm retention, a positive object gain requires smaller slack. A gain bought by moving along a frontier can leave slack unchanged. Minimizing over a 4,001-point grid from zero to four gives a valid, potentially loose upper bound at an observed arm score. Per-seed minima need not share the same slope. We therefore evaluate frozen policies at a common validation floor separately.

The pilot had H1 object .3445. The mean exact-anchor object ceiling was .6041. At mean H1 arm minus .05 the unrestricted object ceiling was .7108. Both estimates depend on twelve validation episodes. Fit-on-evaluation labels and favorable arbitrary rotations make them optimistic. The nontrivial headroom justified testing the solver.

\newpage

## 4. What the remaining coordinate can learn

On training data let $F_0,F_1$ be the raw adjacent observation matrices and define $S_R,N$ as in Section 1 in observation space. Suppose $N\succ0$. Let $W_0$ be the teacher encoder, $B$ the selected canonical coefficient matrix, $M=W_0B$ and $J=I-BB^+$. The two fixed projectors act on different spaces,
$$
D=I-M(M^\top NM)^+M^\top N,\qquad
W_{\rm exact}=W_0+(W-W_0)J.
$$
$W_{\rm exact}B=M$, so the selected scores are present for every observation. $DWJ$ forms the residual alignment map. Left multiplication removes the least-squares regression on the teacher using the pooled uncentered second moment of eligible source and future observations. Right multiplication confines alignment to the remaining latent directions. For exact protection $DW_{\rm exact}J=DWJ$. For checked residual training we align $DWJ$ and guard $W$ directly. Neither uses extra inference coordinates. Prediction and SVReg see the full code throughout.

**Proposition 3.** For one remaining scalar direction $w$ with $M^\top Nw=0$ and $w^\top Nw=1$, alignment energy equals $\lambda/2-\rho/[2(1+\lambda)]$, where $\rho=w^\top S_Rw$. Let $N=LL^\top$, and $Q_0$ have orthonormal columns spanning $\ker(M^\top L)$. The maximal $\rho$ is the top eigenvalue of
$$
G=Q_0^\top L^{-1} S_R L^{-\top} Q_0.
$$
If $g=\lambda_1(G)-\lambda_2(G)>0$, the squared sine of the whitened angle to the leading line is at most $(\lambda_1-\rho)/g$.

**Proof.** Substitute $w=L^{-\top}Q_0b$ with $\|b\|=1$ and expand in an eigenbasis. Every coefficient outside the leading line costs at least $g$ per unit squared mass. In a tie use distance to the entire leading eigenspace and its next distinct gap. With a completely flat spectrum there is no directional preference. A slow background can attain the top value.

**Combined stationarity.** At fixed unit norm let $J_0$ denote prediction and variance terms. Stationarity requires
$$
(I-bb^\top)\left[\nabla_b J_0-\alpha Gb/(1+\lambda)\right]=0 .
$$
A leading eigenvector solves this only if its tangential task gradient vanishes. Learned scale, the constraints and moving averages further change the dynamics. Logged Rayleigh scores normalize the learned residual after training. For multiple residual directions they are variance-weighted averages. Rank zero gives no residual evidence.

\newpage

## 5. What a checked update guarantees

At the shared checkpoint, whiten teacher features and preceding commands on 16 training episodes. Compute the singular vectors of the whitened cross-covariance. Keep a signed canonical correlation on the other 16 only when it exceeds .10 and all 15 nonzero episode shifts. This selects reproducible action-responsive features. It cannot identify causal arm coordinates by itself.

For each orientation of two additional 32-episode folds fit the student-to-teacher ridge decoder on one, including its intercept, and score it on the other. Let $C_f,C_s$ be observation second moments about the **fit** mean. With $\delta=10^{-5}$ define
$$
L_f=(W^\top C_f W+\delta I)^{-1}W^\top C_f M,\quad
R_f=M-WL_f,\quad e_f=\lambda_{\max}(R_f^\top C_sR_f).
$$

**Algorithm.** Stage the Adam increment $d$ without changing its state. For each fold take a leading residual eigenvector $v$ and differentiate $v^\top R_f^\top C_sR_fv$ through the decoder, holding $v$ fixed. For gradient $g_f$ subtract
$$
g_f\,[\langle g_f,d\rangle+e_f-.98\tau]_+/
\max(\|g_f\|^2,10^{-20})
$$
from the encoder increment. Sweep both folds twice. At ties this uses one valid subgradient per fold. It can miss an outward direction. Recompute **both true spectral errors** for the proposed encoder, halving the entire model step up to twelve times. Commit only if both errors are at most $\tau$. Otherwise retain parameters, Adam moments, per-replica Adam clock and EMA values. The batch schedule advances on attempts. A rejection fraction of .05 or more is a stall.

**Proposition 4.** Starting at a checked feasible point, every stored iterate satisfies the two training inequalities to evaluation precision. Either both checks succeeded, or the previous feasible iterate was retained. Induction proves the claim regardless of linearization error. There is no descent, convergence or unseen-sample guarantee.

For the same decoder and intercept, the change to a new sample is bounded by $\|R_f\|_{\rm op}^2\|C_{\rm new}-C_s\|_{\rm op}$ by the Rayleigh quotient. If a teacher decoder $B_a$ has normalized error $d_a$ on $m$ standardized arm targets there, the composed decoder has $R^2\ge1-(\sqrt{d_a}+\sqrt{e_{\rm new}/m}\|B_a\|_F)^2$ by the triangle inequality. Weak teacher scores can still lose physical content.


\newpage

## 6. Frozen experiment

**Environment.** Two arm coordinates have persistence .92, command coefficient .35 and noise .05. Two object coordinates have persistence .995, noise .01 and the same command coefficient only when the arm is close. Calibrating a contact radius using separate simulation trajectories yielded 5.09% mean training contact. Four nuisance coordinates use persistence .20 and noise 1.5. A fixed orthonormal mixing per seed maps eight coordinates to 32 observations with independent .05 noise. The persistent variant uses nuisance persistence .99 with matched stationary variance. State labels are confined to diagnostics, validation and evaluation.

**Learning.** A linear encoder with 99% arm and 1% object initial weight energy feeds a 32-hidden-unit tanh action predictor. The easy width-six control uses standard initialization. The 32 training episodes each have 129 frames after burn-in. Each model gets 150 H1 warm-up updates. Every continuation clones weights and Adam state, resets the alignment statistics, and trains for 450 updates with 24 windows, ten history commands, 17 scored frames, 64 directions, learning rate .003, $\alpha=.1$ and $\lambda=.1$. Identical data and projection streams pair the methods. Exceptions are the longer clock control and the residual-gated Slow adaptation. The comparison includes unprotected CPA at .03, .06 and .10, H1, multi-horizon alignment, SVReg alone, history shuffles, different anchor bases and exact-score references.

**Development.** On seeds 7000–7015 at training budget .03, checked full-code CPA gave object .3765, residual CPA .3244 and H1 .3445. The chosen candidate met the validation arm and geometry margins. The first calibration IDs 7100–7131 overlapped an earlier Gaussian simulation. We retained those results separately and replaced them before confirmation. On seeds 8100–8131, 8 of 32 held-out audits failed at .03. The maximum positive audit-minus-training gap .013992 plus .001 safety, rounded up to .015, determined the final training budget .015. The second validation pass gave .3573 object and .9538 arm for the candidate. The analysis criteria and policy weights were frozen before confirmation.

**Inference.** The unit is one training seed. The same 128 IDs, 7200–7327, serve all four environments. Paired percentile intervals use 10,000 draws at seed 24680. The worst matched pilot SD .0573 implied a detectable effect of approximately .0179 at 80% power under a Gaussian approximation. Five object contrasts use two-sided 99% intervals. Seven matched contrasts use Bonferroni intervals at family .05. All other two-sided intervals are descriptive 95%. One-sided arm and geometry lower limits must exceed −.05. Binomial inference assumes independent draws from the specified training and audit population. No evaluation checkpoint selection was performed.

\newpage

\normalsize

## 7. Does the candidate improve object access?

The primary endpoint uses twelve probe-fit and twelve separate test episodes. Each score averages two coordinate-wise affine ridge readouts. Joint success requires both group means at least .70 on the same run. Geometry is the Spearman correlation of paired arm and code distances. Five-step prediction rolls the learned predictor forward under real commands without future observations and applies the observation-trained probe.

| Continuation | Arm | Object | Joint /128 | Five-step | Geometry |
|:--|--:|--:|--:|--:|--:|
| H1 | .9640 | .3903 | 4 | .3152 | .7982 |
| Checked CPA | .9551 | .4008 | 2 | .3195 | .7849 |
| Checked H1 | .9705 | .3834 | 2 | .3110 | .8033 |
| Checked shuffled history | .9711 | .3833 | 2 | .3113 | .8037 |
| Full-score checked CPA | .9559 | .4043 | 2 | .3238 | .7846 |
| Dual CPA at .015 | .9551 | .4023 | 2 | .3211 | .7848 |
| Dual CPA at .030 | .9410 | .4189 | 4 | .3302 | .7743 |
| Clock-matched H1 | .9559 | .4002 | 3 | .3408 | .7937 |
| CPA without preservation | .5130 | .9202 | 3 | .8005 | .4502 |
| Weaker CPA at .03 | .9066 | .4595 | 8 | .3592 | .7550 |
| Multi-horizon | .8765 | .4937 | 12 | .3818 | .7303 |
| Slow adaptation | .8414 | .5470 | 7 | .4788 | .6877 |
| SVReg | .9788 | .3716 | 2 | .3027 | .8169 |

**Five planned contrasts.** Checked CPA gained .01057 over H1 [−.00060, .02144], .01744 over checked H1 [.00814, .02680], .01755 over checked shuffled history [.00778, .02721], .01107 over unprotected shuffle [−.00052, .02224] and .02922 over SVReg [.01846, .04071]. Three of five adjusted intervals excluded zero. Mean arm and geometry changes were −.00892 and −.01328 with one-sided lower bounds −.01265 and −.01629. Effective rank moved from 2.892 to 2.894.

The H1 comparison favored CPA for 79 seeds. Its 5th and 95th paired percentiles were −.063 and +.087. The unadjusted 95% interval [.00259, .01887] is positive. The multiplicity-adjusted decision and the unchanged +.10 practical target both fail. Joint retention fell from four seeds to two. Group means hide this scarcity.

\newpage

## 8. Allocation at a common arm floor

![](figures/frontier.png)

**Figure 1.** Separate models trained for equal updates define each point. Lines use frozen mixtures over whole policies. Panel d marks the same validation target as panel c. The raw frontier and rollout tradeoffs run in similar directions.

The .965 target is a validation mean. The candidate policy chooses checked CPA with probability .644 and checked residual H1 otherwise. The full-score policy uses .692 full-score CPA and the same high-retention endpoint. Interpolation is an expected score over randomized choices, with no mixing of latent codes. The residual H1 comparator uses 4.23% unprotected CPA to reach the target. All weights, discrete selections and unsupported points are archived. The .99 target was unsupported. Discrete floor selection can select a shared endpoint and should not be interpreted as a method-specific advantage.

The candidate achieved .96354 realized arm and .39064 object. Competitor arm mismatches were at most .00454. Object differences ranged from −.00481 to −.00204. Against the full-score policy the difference was −.00378 [−.01085, .00499]. Against the residual H1 policy it was −.00481 [−.01218, .00235]. All seven simultaneous intervals contained zero. Matching is approximate and the effects are small enough that residual arm mismatch matters.

At fixed training endpoints the full-score control also matched the candidate closely. The object difference was −.00347 [−.01084, .00517]. Thus neither the single method nor the validation-matched policies show an advantage for selective protection.

\newpage

## 9. Does the empirical safeguard work?

![](figures/reliability.png)

**Figure 2.** Calibration and confirmation use separate seeds. Training errors use the worse of two folds. The audit scores one predetermined decoder and its intercept on independent episodes. Persistent nuisance exposes a failure mode of checked steps.

All 128 primary checked runs stayed feasible. The maximum observed training error was .01473. Projection modified 78.3% of proposals, the mean encoder step norm was 82.4% of its proposed norm, and no halving or rejection was needed. Mean held-out error was .01377, maximum .02603. Zero failures gives a one-sided exact 95% upper limit of 2.31%. At most two failures were allowed. This test concerns a new seed and a twelve-episode audit drawn under the same protocol.

At .030 the dual method exceeded the audit limit 41 times. At .015 the dual method also had zero audit failures. It exceeded the tighter training budget at 61.5% of pre-update measurements and at 54 final checkpoints. The checked rule improved empirical enforcement. These data cannot attribute the audit success uniquely to the solver. The object difference versus the tight dual method was −.00144 [−.00326, .00029].

All 128 primary teachers selected two directions, including after swapping discovery folds. A fixed first-two control matched checked CPA to reported precision. A random two-direction anchor passed its own audit but had mean selected-score error .420 and arm .740. Choosing what to preserve matters. Adaptive rank selection added no demonstrated benefit here.

\newpage

## 10. What the residual experiment rules out

![](figures/mechanism.png)

**Figure 3.** Better alignment of the remaining direction did not consistently produce better object access. The independent replay uses the same frozen encoders. The oracle estimates the best affine readout on the evaluation observations themselves.

At width three the leading conditional eigenvalue averaged .99013 and the eigengap averaged .03212, with minimum .00083. The residual had rank one throughout the final width-three comparison, with minimum pooled second moment .643 across 450-update arms. Exact CPA reached .98875 versus .98802 for exact H1, yet object readout changed by −.00123 [−.00326, .00046]. Checked residual CPA changed object readout by −.00113 versus residual H1 and −.00151 versus its shuffled control. Both intervals included zero.

Deflating the alignment code reduced object readout by .02970 under checked updates and .03125 under the tight dual penalty. The interaction was .00155 [−.00016, .00336]. Restricting learning to the free direction preserved more arm information but did not resolve the allocation problem.

On 256 new test episodes, the gains over H1 for nested independent probe fits of 12, 64 and 256 episodes were .00869, .00917 and .00879. With 256 fit episodes, object scores were .54080 versus .53201. The gain over full protection was .00051 [−.00043, .00139]. Slack relative to the observation-aware support bound increased by .00289 [.00090, .00489] over H1. This diagnostic and the matched comparisons give no evidence of better capacity use.

\newpage

## 11. Prediction, nuisance and post-collapse recovery

![](figures/transfer.png)

**Figure 4.** Short-horizon prediction tests information in simulated rollouts. Recovery curves show validation deficit below .70 for the weaker of the two readouts. Both banks were selected previously and reused without reselection.

Checked CPA gained .00434 five-step object $R^2$ over H1 [−.00261, .01104]. A window containing any contact gave +.01659 [.00234, .03182] and other windows +.00250 [−.00493, .00938]. The paired difference was +.01409 [−.00011, .02906]. Different target variances and an interval spanning zero limit a contact-specific claim. Clock H1 reached .3408 overall and .2908 on contact windows versus .3195 and .2702 for checked CPA.

At widths four and six both main methods met the joint threshold on every standard run. At six, checked CPA lost .0125 five-step readout and .0916 arm geometry. When nuisance persistence reached .99, checked CPA scored −.0924 object versus .0031 for H1. Four spectral audits failed and 49 different runs stalled. The resulting composite failure count was 53/128. Near-boundary rejections and a persistent alternative signal make this an important limit of the method.

Both checked methods recovered all 68 archive and 40 second-bank donors, with median confirmation at update 20. The checked CPA minus checked H1 deficit differences were +.00082 [−.00034, .00261] and +.00015 [−.00016, .00047]. Smaller is better. These data supply no evidence of faster rescue.

\newpage

## 12. Limitations and decision

**Compute.** The 128-replica continuation took 7.19 seconds for H1, 22.22 for checked CPA and 22.70 for 1,402 clock-matched H1 updates. Several synthetic jobs shared physical GPU 0. These are observed times under changing contention. They cannot isolate implementation overhead. Relative to clock H1, checked CPA changed object readout by +.00063 [−.01893, .01804] and five-step prediction by −.02125 [−.04055, −.00426]. A claim of better downstream performance would overstate this evidence.

**Donor failures.** A ridge decoder can shrink a low-variance teacher coordinate even at identical weights. The median teacher Gram condition numbers were about 22,810 and 22,571 in the donor banks, compared with 1.34 in the primary experiment. The all-score control failed the start check for 13/68 and 5/40 donors. We retained all failure IDs, continued unaffected controls and replayed only feasible starts for that control. Of the original cohorts, just 6/68 and 8/40 reached final joint readability under full protection, counting infeasible starts as unsuccessful. Eight and four additional full-score starts stalled, respectively. Conditional-on-feasibility curves require this qualification. Holding all teacher directions fixed can preserve an already poor representation.

**Scope of inference.** A linear synthetic encoder and an affine probe allow an unusually direct test of capacity. The chosen teacher scores are an imperfect proxy for the arm. A signed temporal statistic cannot distinguish every object from a slowly varying background. The stability result assumes independent modes and a profiled predictor. The spectral guarantee applies to fitted folds. The binomial result concerns repeated runs within one environment. None of these results certifies planning, actual contact success or visual transfer.

**Decision.** The primary reliability, mean arm, primary geometry, positive mean prediction, wider joint retention and independent-fit sign requirements passed. The practical object effect, five-way simultaneous comparison, width-three joint retention and matched allocation requirements failed. The stress tests also contained optimizer stalls. These conclusions stand even if the donor feasibility issue is excluded.

The evidence supports a training mechanism for controlling redistribution of predictive content. A stronger paper would need to explain which residual signals are useful for an action decision and show better access to those signals at fixed retention and compute. The current result warrants analysis of the existing contact-conditioned errors before any more training. No visual model was trained.

**Reproducibility.** The accompanying repository contains the frozen policy, paired effects and raw model arrays, all trajectories of logged diagnostics, a separate record of rejected starts, and scripts to reproduce each panel. The original freeze commit is 767b500. A post-run display correction left the audit data unchanged. The companion README documents exact commands and provenance.
