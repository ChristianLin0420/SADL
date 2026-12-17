---
title: "Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment"
date: "Research manuscript for review · 17 December 2026"
fontsize: 11pt
geometry: margin=0.84in
colorlinks: true
linkcolor: teal
urlcolor: teal
header-includes:
  - \usepackage{microtype}
  - \setlength{\parskip}{5pt}
  - \setlength{\parindent}{0pt}
---

## Abstract

An action-conditioned world model may learn the robot while ignoring the object it manipulates. Can a learning objective change which factor occupies a limited representation? We introduce **Conditional Predictive Alignment (CPA)**. It removes the contribution of past commands to the cross moment used for alignment, retaining the original marginal normalization and prediction targets. In a two-mode model, we derive when a stable arm-only solution becomes a strict saddle at the corresponding stationary scale. In a three-coordinate contact experiment, CPA increased mean object readout from .337 to .958 and five-step object prediction from .261 to .831 relative to ordinary lag-one alignment. Arm readout fell from .980 to .507. All 20 paired seeds showed both changes. In four coordinates, both objectives recovered joint readability in all 68 previously selected restarts. A small visual study with frozen encoders found no reliable advantage in Cube control. The results distinguish dislodging an incumbent from preserving both factors. They also identify a limitation of using residual persistence as a proxy for task relevance.

## 1. The problem of an occupied representation

Imagine a gripper reaching down toward a block. Its motion is easy to forecast from the commands. The block moves intermittently, yet its location determines whether a grasp is possible. A world model can reduce prediction error by allocating capacity to the gripper. Adding a variance floor can keep the code active while leaving the block inaccessible to a downstream readout. We call a solution *locked in* when an incumbent prevents local entry of a competing factor. We reserve the formal stability claim for a model where stationarity can be checked.

Three questions guide the paper. Can history conditioning change the stability of an occupied direction? Does the resulting representation retain the incumbent when the rival enters? Does improved object access transfer through a predictor to physical action choices? The first question admits a positive answer under explicit conditions. The other two require separate tests.

**Scope.** We introduce a training objective, analyze its interaction with finite capacity, and test its benefits and costs. The controlled model gives an existence result. The empirical study measures linear accessibility, without identifying all information in the representation. The visual and control results are validation diagnostics. Our criterion for scaling the method to full visual training was unmet.

\newpage

## 2. Conditional Predictive Alignment

### 2.1 What the temporal objective rewards

Consider a shared encoder and projector producing codes $z_t$. Stack $n$ consecutive pairs into matrices $X,Y$ with one pair per row. Let $W$ contain commands strictly before each source frame. The same history explains both views. Define

$$
P=W W^+,\quad R=I-P,\quad
S_R=(X^\top RY+Y^\top RX)/n,\quad
N=(X^\top X+Y^\top Y)/n.
$$

We compute a thin basis for the column space of $W$ without constructing the full projector. With $Q=(N+\lambda I)^{-1}$ and $\lambda>0$, the loss is

$$
\mathcal L=\mathcal L_{\rm pred}
+\gamma\,\mathcal R_{\rm SVReg}
+\alpha\left[-\tfrac12\operatorname{tr}(S_RQ)
+\tfrac\lambda2\operatorname{tr}(N)\right].
$$

Prediction uses the full code and current commands, with gradients through both temporal views. SVReg averages the squared positive part of one minus the standard deviation along random unit projections. The extra training term does not require object labels. At inference the model has no residual projection step. A constant column or time basis must be supplied explicitly. In the primary comparison $W$ contains action histories alone.

**What changes.** Replacing $R$ by $I$ recovers lag-one PEIRA (H1). At fixed parameters the energy difference $E_R-E_I$ is $\operatorname{tr}(X^\top P Y Q)/n$. Thus CPA discounts a *signed* cross moment. A negative projected cross moment reverses the effect. Retaining $N$ prevents normalization solely by an arbitrarily small residual scale. Conditional alignment can still reward backgrounds and can suppress genuinely useful action-dependent changes. We test these risks.

### 2.2 Relation to earlier work

[PEIRA](https://arxiv.org/abs/2605.17671) motivates the trace energy. Its landscape analysis does not transfer automatically to shared temporal encoders with other losses. [Ren et al.](https://arxiv.org/abs/2611.35007) study competition for a coordinate and introduce Slow SVReg. Our analysis adds a history-dependent term to that competition. [Slow feature analysis](https://doi.org/10.1162/089976602317318938) rewards temporal stability. [Partial CCA](https://proceedings.mlr.press/v32/mukuta14.html) already removes the effect of a third variable. The proposed combination residualizes just the cross moment of predictive alignment. We make no priority claim for residualization itself.

[SADL](https://arxiv.org/abs/2611.21596) distinguishes encoder variation and transfer to projected codes. [AnisoWM](https://arxiv.org/abs/2609.37441) adjusts the variance target. Our intervention keeps the SVReg floor and changes the temporal preference. We use the SADL codebase with its supply penalty and SIGReg disabled. We have no direct performance comparison with AnisoWM or [DA-LeWM](https://arxiv.org/abs/2608.18746).

\newpage

## 3. When does the incumbent become unstable?

**Model.** Let $u$ and $o$ be independent centered unit-variance stationary arm and object processes. Assume independent, centered, unit-variance i.i.d. commands $a_t$, independent of the current state, and independent white innovations with variances $1-p^2-\beta^2>0$ and $1-q^2>0$.

$$
u_{t+1}=p u_t+\beta a_t+\eta_t,\qquad
o_{t+1}=q o_t+\xi_t.
$$

A single occupied coordinate has $z=s(\cos\theta\,u+\sin\theta\,o)$ with $s>0$. Predict with $bz_t+d a_t$. Denote the lag-one residual cross moments under the population linear projection by $r_u,r_o$. The residual cross-mode terms vanish in this model. Write $v=\sin^2\theta$.

**Proposition 1 (competition at an occupied coordinate).** Suppose $s_*$ is an interior strict radial minimum of the profiled arm loss with $0<s_*<1$ and positive second derivative. At $(s_*,0,p,s_*\beta)$ the full gradient vanishes. The angular curvature is

$$
\kappa=2s_*^2D(s_*),\qquad
D(s)=\beta^2-2p(q-p)-\frac{\alpha(r_o-r_u)}{2s^2+\lambda}.
$$

A positive $D$ gives a strict local minimum and a negative $D$ gives a strict saddle. The zero case needs higher-order analysis.

**Proof.** Since $z_t$ and $a_t$ are uncorrelated, the optimal prediction coefficients are $b=p+(q-p)v$ and $d=s\beta\cos\theta$. Substitution gives

$$
F(s,v)=s^2\{1-[p+(q-p)v]^2-\beta^2(1-v)\}
+\gamma(1-s)_+^2+\alpha s^2
\left(\lambda-\frac{r_u+(r_o-r_u)v}{2s^2+\lambda}\right).
$$

Consequently $F(s,v)-F(s,0)=s^2[D(s)v-(q-p)^2v^2]$. At zero angle, symmetry kills every angular mixed derivative and the first angular derivative. The angular second derivative equals $2s^2D(s)$ because $v=\theta^2+O(\theta^4)$. The predictor block is $2\operatorname{diag}(s^2,1)$. Its Schur complement in the radial direction equals $F_{ss}>0$. These facts prove the claims for the unprofiled objective. Each method uses its own stationary scale.

**Consequence.** For $p\ne q$, fixed-scale profiled loss is strictly concave in the mixture fraction. Its minima on the interval occur at endpoints. Changing which endpoint is stable can therefore drive *replacement*. The objective supplies no general preference for a balanced mixture. An exactly symmetric stationary initialization can remain there even with a negative direction.

\newpage

## 4. Population predictions and finite data

For $H$ past commands, the population projection coefficients of $u_t$ are $\beta p^j$ for $0\le j<H$. Those of $u_{t+1}$ are $\beta p^{j+1}$. Thus

$$
r_u=p\left(1-\beta^2\sum_{j=0}^{H-1}p^{2j}\right),
\qquad r_o=q.
$$

For $p>0$ this weakens the arm's alignment advantage. At $\beta=0$ the effect disappears. If the object is also predictable from the same history, its own residual moment may fall. Cross-mode covariances can even destroy stationarity of the pure-arm solution.

**Corollary (a single crossing).** Suppose $q\ge p>0$, $\alpha,\gamma>0$ and $\beta\ne0$. For stationary scales in $(0,1)$, the sign of curvature can change at most once as history grows. Divide $F_s(s,0)$ by $2s$ to obtain

$$
1-p^2-\beta^2+\alpha\lambda-\frac{\alpha\lambda r_u}{(2s^2+\lambda)^2}+\gamma(1-1/s).
$$

This is strictly increasing in $s$ and increases as $r_u$ falls. Its zero thus moves to smaller $s$. Meanwhile $q-r_u$ increases from a nonnegative value, so $D(s_*)$ strictly decreases. A crossing need not occur. In Figure 1 the first negative integer history is nine commands.

For unconditioned multiple lags, replace $r_o-r_u$ by the weighted mean of $q^h-p^h$ in Proposition 1. The gap can grow even as both correlations decay. For a new independent coordinate of variance $v_0$ and amplitude $\epsilon$, PEIRA alone adds $\lambda v_0\epsilon^2-\rho v_0\epsilon^2/(\lambda+2v_0\epsilon^2)$. Its curvature is negative for $\rho>\lambda^2$. The two tests ask different questions.

![](figures/stability.png)

**Figure 1. Stability of a pure arm.** The contour is zero curvature. At the marked example ($q=.95,\beta=.40$), curvature changes from +.11868 for H1 to −.00840 for CPA. In the last panel the finite-sample estimate can cross zero before the population threshold.

We held $p=.90,\gamma=1,\lambda=.10$ fixed and swept 29 object persistences and 31 action strengths. At $\alpha=.20$, negative curvature occurred in 605/899 cells for H1, 631 for equally weighted lags 1, 2, 4, 8 and 738 for CPA. Across 11,687 settings including other weights, signs agreed with centered perturbations and growth or contraction after 200 angle-only gradient steps from .001 radians. In 40 independent samples of 4,096 transitions, 23 estimates were negative at $H=8$, even though the population curvature was +.00082. At $H=10$, 37 were negative. Nonzero sample gradients prevent saddle certification.

\newpage

## 5. Competition in a contact-driven system

Two arm coordinates have autoregression .92 and action gain .35. Two object coordinates persist at .995 and receive .35 times the action only during contact. Four distractors persist at .20. Gaussian innovation scales are .05, .01 and 1.5 respectively. Contact is a distance threshold calibrated with separate training trajectories. The observed mean frequency for the 5% target was 5.41%. A fixed orthonormal mixing map gives 32 channels with observation noise .05. A linear encoder competes for capacity with a nonlinear action-conditioned predictor. Arm-biased initialization assigns 99% of the squared signal weights to the arm.

A four-seed validation pilot examined alignment weights .03, .10, .30. We retained .10 and froze the comparison on seeds 5200–5219. All methods use 600 Adam steps at .003, 24 windows of 17 frames per step, 64 variance directions and matched data streams. The preceding ten commands determine CPA. Ridge probes fit on separate trajectories evaluate held-out arm and object coordinates. Joint readability requires both scores to reach .70 in the same seed. A probe trained on observed codes also decodes future codes predicted recursively using recorded commands.

![](figures/capacity.png)

**Figure 2. The cost of object entry.** A line in the middle panel joins the same seed under H1 and CPA. No endpoint lies in the shaded joint region. The separate dose study interpolates between the two objectives by removing a fraction of the projected cross moment while holding the marginal scale term fixed.

| Three coordinates | Object R² | Arm R² | Five-step object R² | Arm $\rho$ | Joint |
|---|---:|---:|---:|---:|---:|
| SVReg | .307 | .989 | .234 | .857 | 0/20 |
| Slow SVReg | .361 | .922 | .307 | .792 | 0/20 |
| H1 | .337 | .980 | .261 | .826 | 0/20 |
| Multiple lags | .448 | .894 | .341 | .759 | 2/20 |
| Shuffled history | .340 | .981 | .266 | .827 | 0/20 |
| Time only | .339 | .981 | .266 | .835 | 0/20 |
| Time and actions | .909 | .552 | .770 | .479 | 2/20 |
| **CPA** | **.958** | .507 | **.831** | .446 | 0/20 |

\newpage

## 6. Object entry, displacement and joint recovery

At three coordinates CPA gained .621 object R² over H1 [ .530, .727 ] and .618 over shuffled history [ .527, .724 ]. The five-step gain over H1 was .569 [ .471, .680 ]. Arm R² fell by .473 [ .441, .504 ] and arm-distance Spearman correlation fell by .379 [ .343, .414 ]. Intervals use 10,000 paired seed draws. The one-sided lower limit on the arm difference was −.499, below our −.05 margin. The method failed the protection criterion. On 20 additional seeds, removing 0%, 25%, 50%, 75% and 100% of the projected moment produced 0, 1, 1, 2 and 0 jointly readable models, respectively. We did not select a new treatment from this follow-up.

**Proposition 2 (a capacity bound for any encoder with affine probes).** Let $Y$ contain four centered target columns scaled to unit Euclidean norm on the evaluation set. Let $C=Y^\top Y$. For width $k$, the sum of arm and object scores satisfies

$$
R^2_{\rm arm}+R^2_{\rm obj}\le\tfrac12\sum_{j=1}^{\min(k,4)}\lambda_j(C)
$$

with eigenvalues ordered from largest to smallest. Indeed, centering predictions can only improve squared error for centered targets. Even the best test-set affine fit projects onto a subspace of dimension at most $k$. Its total explained sum of squares is $\operatorname{tr}(P_Z YY^\top)$, bounded by the leading eigenvalue sum. Each factor score averages two coordinates. This proves the bound, including for held-out fits. At $k=3$ our empirical upper bound averaged 1.662. Keeping mean arm R² above .930 would cap mean object R² at .732. In eight of the 20 seeds, even the upper bound under individual arm protection was below .70. The observed .958 object score was incompatible with that protection level, although a more modest gain could still be feasible.

![](figures/boundaries.png)

**Figure 3. Sensitivity to capacity and persistence.** History conditioning is especially risky with persistent distractors. At distractor AR .99, CPA obtained arm R² −.076 and object R² −.024. H1 obtained .851 and −.075. The experiment varied distractor innovation scale to preserve stationary variance. A negative R² indicates larger squared error than the evaluation mean.


\newpage

## 7. Does a lost factor return?

Entry at three coordinates does not imply recovery after a measured loss. We distinguish first acquisition, selective loss, prevention and recovery. Loss requires previous readability followed by a deficit while the other factor stays readable. A restart tests recovery by changing the objective only after observing that deficit. Continued training measures spontaneous return.

**Conditional restart population.** In an earlier bank of 400 synthetic models at width four, 68 had object R² at least .70 on validation initially, then below .70 at both final logs, with arm R² at least .70 at both. We verified the frozen bank and each selected dataset before loading the weights and Adam state. We repeated the intervention with four continuations, fresh paired streams, 64 windows per step and 600 updates at .003. The test set was scored only at the endpoint. Two successive joint successes confirm recovery on validation.

| Continuation | Test object R² | Arm R² | Joint test | Confirmed on validation | Five-step object R² |
|---|---:|---:|---:|---:|---:|
| Continued SVReg | .544 | .996 | 27/68 | 20/68 | −.201 |
| H1 | .994 | .997 | 68/68 | 68/68 | .904 |
| Shuffled history | .994 | .997 | 68/68 | 68/68 | .904 |
| CPA | .994 | .997 | 68/68 | 68/68 | .905 |

The difference in final object readout between CPA and H1 was $2.55\times10^{-6}$ with a paired 95% interval of $[-0.40,5.51]\times10^{-6}$. In each aligned arm, 64 models confirmed joint readability by update 50 and four more by 100. This result is compatible with a ceiling. It supplies no incremental recovery evidence for conditioning. The earlier 2,000-update study found 25/68 joint successes under continued SVReg and 68/68 under both H1 and multiple lags. The differing sample streams, schedules and logging intervals limit direct comparisons across studies.

**Why the shuffled controls differ.** Shuffling histories retains correct temporal pairs while breaking their association with past commands. Shuffling futures changes the temporal relation itself. In the new four-coordinate from-scratch study, H1 and CPA both reached .994 object R². Shuffled futures reached .724 and continued SVReg .581. The history shuffle reached .994. Under tight capacity, removing relevant history can change *which* factor wins. At width four, correct alignment alone already recovers both factors.

**Competing baseline.** The four-coordinate Slow adaptation also reached .994 object R², with higher five-step object R² (.939 versus .872 for CPA) and better arm-distance correlation (.794 versus .708). No single alignment recipe dominated these measures.

\newpage

## 8. Visual transfer through a fixed encoder

The failed arm-protection criterion prevented full end-to-end retraining. To check the transfer mechanism at lower cost, we froze three previously learned SVReg image encoders per environment. We adapted the projector, action encoder and predictor for 64 AdamW steps at .00005, using the same 1,024 clips and batch draws per parent. Each clip has eight frames at stride five. The visual auxiliary weight was .003. The history contains ten primitive commands before each source image. The Slow adaptation adds normalized slowness on 24 coordinates and a newly initialized residual gate. Its short warm start is a stress test and should not be compared to fully trained Slow models as an estimate of their potential.

We fitted affine ridge probes to 256 separate clips and evaluated 256 validation clips per environment. Probe-fit clips came from a designated split in Cube and separate training episodes in PushT. Encoder, projected and predicted codes were measured at the final image time. The predictor receives the first three frames followed by five action blocks. The projected probe also decodes predicted latents.

![](figures/visual.png)

**Figure 4. The readout advantage does not survive rollout reliably.** Horizontal scales vary by stage. Every point is retained. A negative score means the decoded prediction has larger squared error than the evaluation mean.

Cube height R² increased from .316 under SVReg adaptation to .369 under CPA, close to .371 for H1 and .370 for shuffled histories. At the rollout endpoint SVReg scored .256, CPA −.478 and H1 −.629. All three CPA parents scored below zero. Cube height is strongly phase-dependent in the earlier study, where a time template explained 96.91% of ordinary variance. These raw scores alone cannot establish independent height sensing.

PushT block XY readout averaged .830 for both H1 and CPA versus .818 for SVReg. CPA's individual rollout scores were .700, .470 and −18.824. The last parent raised mean error sharply. Even the two better parents trailed their SVReg continuations (.718 and .635). Training a new projector against a frozen encoder can change the coordinate system faster than the predictor adapts. We did not identify this as the cause. These data address accessibility and prediction after short adaptation, without demonstrating visual post-loss recovery.

\newpage

## 9. Physical choices under a common planner

[Zhang and Li](https://arxiv.org/abs/2609.05461) motivate measuring action choices separately from planning success. [Yin et al.](https://arxiv.org/abs/2611.41001) show why changing the search itself matters. We first reused a validation bank of 128 physically executed non-expert sequences per start. Of 12 lifts, five had a terminal hit. Nine of 12 lower targets had a hit. Regret is extra terminal position error over the best of the same candidates, measured in centimetres. The actual endpoint image is available only retrospectively.

| Adaptation | Image regret ↓ | Predicted regret ↓ | Standard lift | Standard lower | Routed lift | Routed lower |
|---|---:|---:|---:|---:|---:|---:|
| SVReg | 6.26 | 7.38 | 5 | 20 | 15 | 20 |
| H1 | 6.22 | 6.34 | 3 | 20 | 10 | 20 |
| CPA | 6.14 | 6.62 | 3 | 23 | 16 | 23 |
| Shuffled history | 6.22 | 6.46 | 4 | 19 | 12 | 19 |
| Shuffled future | 6.14 | 6.38 | 3 | 19 | 15 | 19 |
| Slow adaptation | 6.70 | 9.97 | 3 | 16 | 5 | 16 |

**Closed loop.** Each count is out of 48 trials on 16 goals and three matched parents. Goals came from validation episodes excluded from the two previous planning banks. Each policy was executed independently. Success requires reaching within 4 cm of the 3D goal by 50 commands. CEM uses 160 samples, eight rounds and 16 elites, replanning after five of 25 commands. The routed controller replaces up to 40 slots in early rounds with coherent demonstration actions and perturbations. It uses a labeled training library and a separate supervised image estimator, adding information and computation. The standard controller uses neither.

![](figures/control.png)

**Figure 5. Fixed-budget control.** All 1,152 first-hit outcomes and 12,931,840 live candidate scores were checked from trajectories and work counters. The router fired for 15 lifts and zero lower goals. Paired resampling shares parent weights across both directions and samples whole goals within direction.

\newpage

## 10. What can be attributed to conditioning?

The primary standard-CEM success rates, balanced equally across directions, were 26/96 for CPA, 23/96 for H1, 23/96 for shuffled history and 25/96 for SVReg. The CPA gain over SVReg was **1.04 percentage points** [−11.46, 12.50], below the five-point target. Relative to H1 it was +3.13 [−10.42, 15.63]. The lower-target difference versus H1 was +6.25 [−20.83, 31.25]. These data cannot establish noninferiority at −3 points. All observed H1 and CPA standard lift hits coincided. A resampled zero difference in this small sample does not imply equal performance in the population.

With routed proposals CPA reached 39/96, H1 30/96, shuffled history 31/96 and SVReg 35/96. The CPA advantage over H1 on lifts was +12.50 points [0.00, 31.25]. Its balanced advantage was +9.38 [−6.25, 27.08]. Both the paired uncertainty and the nearly equal routed lift result for shuffled futures (15 versus 16) caution against attribution to correct correspondence. Intervals are exploratory percentile summaries from 10,000 crossed draws. Three parent seeds do not characterize training variability reliably.

### Comparison with earlier full-model evidence

In our previous Cube study, the full H1 and shuffled models used different training protocols from these short adaptations. Late H1 beat continued SVReg on conditional height readout. Its advantage over same-time shuffled futures was .00210 [−.00051, .00474] of the time residual. In the earlier frozen-model planning study the same proposal improvement raised lift success by 24.95, 20.68 and 21.56 points for SVReg, late H1 and shuffled H1 respectively. Those gains belong to the shared planner. Independent lower-target replay agreed across 5,760 new pairs, while the original exact command replay check failed. We keep the original decision unchanged.

### Limitations and implications

The main evidence supports a change in the local incentives for representation learning. Real contact violates the independence assumptions. We found no stationary object-deficient saddle in the earlier full-parameter contact searches. High residual correlation can also come from irrelevant background. The visual study uses previously inspected checkpoints and validation data. Full retraining, comparisons to additional recent architectures, Reacher, TwoRoom, distribution shifts and physical robots remain untested for CPA.

**Conclusion.** Conditioning can strongly displace a dominant factor. In our hardest test, preserving both factors would require limiting that displacement. With more capacity, ordinary H1 already restored the missing object. A practically useful objective must retain the incumbent to a task-appropriate degree and transmit the newly accessible information to the predictor. Current evidence does not support deploying CPA as a general improvement.

\newpage

## Appendix A. Additional theory and estimation

### Occupied subspaces

Consider mutually independent standardized modes with diagonal dynamics and separate independent action channels. A width-$k$ encoder contains $k$ occupied orthogonal rows. Row $i$ has scale $s_i$ and rotates toward an absent independent mode $j$. The remaining rows stay fixed. Let $p_i,p_j$ be their lag-one coefficients and $\beta_i,\beta_j$ their respective action gains. Assume the projection leaves vanishing cross-mode residual moments. Use summed squared prediction loss times $c>0$ and a full linear predictor of all actions. Then the second variation along the profiled path is

$$
2s_i^2\left[c\{\beta_i^2-\beta_j^2-2p_i(p_j-p_i)\}
-\alpha\frac{r_j-r_i}{2s_i^2+\lambda}\right].
$$

To see this, the unconditional code covariance remains diagonal and unchanged along the path, so every population sliced variance stays fixed. Independence makes the optimal state regressor diagonal. The rotated row's action-explained variance is $s_i^2(\beta_i^2\cos^2\theta+\beta_j^2\sin^2\theta)$. Substitute this and the rotated autocorrelation into the scalar calculation. All other rows cancel. Prediction averaged over coordinates corresponds to $c=1/k$. At an actual smooth stationary point, negativity along one such realizable path suffices for a negative Hessian direction. Positivity on these paths cannot establish full stability. Shared actions, nonlinear encoders or a restricted predictor can invalidate the diagonal calculation.

### Auxiliary gradient and EMA

Using $dQ=-Q(dN)Q$, the direct differential of the alignment term is

$$
dE_R=-\tfrac12\operatorname{tr}(Q\,dS_R)+
\tfrac12\operatorname{tr}((QS_RQ+\lambda I)\,dN).
$$

Thus $n\nabla_XE_R=X(QS_RQ+\lambda I)-RYQ$, with the symmetric expression for $Y$. Fixing both matrices at current moments recovers this first derivative. The direct Hessian differentiates the solve too. In optimization, exponential moving averages start at the first batch. The new-batch weight then follows $.05+.225(1+\cos(\pi\min(t,T)/T))$. With spectral norm and positive ridge, the resolvent identity implies

$$
\|\bar Q-Q\|\le\|\bar N-N\|/\lambda^2,\quad
\|\bar Q\bar S_R\bar Q-Q S_R Q\|
\le\|\bar S_R-S_R\|/\lambda^2+
2\|S_R\|\|\bar N-N\|/\lambda^3 .
$$

These are sensitivity bounds. The moving-average direction may differ materially from the population gradient. Finite-sample projection also consumes degrees of freedom. For independent rows with zero means, fixed rank-$d$ design independent of the pair and identical cross moments, only the diagonal terms of $X^\top RY$ contribute in expectation. Its expected normalized cross moment is scaled by $1-d/n$. Overlapping windows need not satisfy this calculation.


\newpage

## Appendix B. Independent motion and reproducibility

A readout can exploit correlations between a robot and an object in demonstration videos. To break those correlations at evaluation time, we moved one body while holding the other fixed. We reused 24 paths per body, each with 41 poses. In Cube we measured tabletop motion in XY and end-effector motion in XYZ. In PushT we translated either the pusher or the block without contact. These paths test transfer from ordinary training scenes. They do not independently vary Cube height.

![](figures/checks.png)

**Figure 6. Recovery and controlled movement.** In panel a each point is one of the 68 selected donors. In b and c each dot is a parent mean over paths. Lower displacement error is better. The dashed reference of 1 is the error obtained by predicting no movement. Horizontal bars show means.

We applied a projected-code probe fitted on the 256 separate clips. We subtracted the first pose from each decoded and each true trajectory. Path error is the Frobenius norm of the displacement residual divided by that of the true displacement. Each path receives equal weight. Across 24 reruns of the four adaptation conditions, all archived encoder, projector and rollout scores reproduced exactly before evaluating movement.

| Mean relative error | Cube XY | Arm XYZ | PushT block | Pusher |
|---|---:|---:|---:|---:|
| SVReg | .8577 | .2603 | .3291 | .9186 |
| H1 | .8392 | .2841 | .3214 | .9040 |
| CPA | .8400 | .2818 | .3207 | .9040 |
| Shuffled history | .8399 | .2823 | .3216 | .9040 |

Relative to SVReg, CPA reduced the mean Cube error by .0177 while raising the arm error by .0215. H1 and shuffled history showed similar changes. On PushT, differences between these three alignment variants were below .001 for both bodies. The larger variation across parents cautions against interpreting a small mean shift as a history-specific effect.

**Reproduction.** The companion directory includes the protocol, code entry points, paired data and plots. We used the complete 12-condition CPU replication for synthetic confirmation. After a connection interruption, ten GPU conditions were complete. All 4,000 overlapping checkpoint records agreed on joint readability. The maximum absolute difference in object R² was .000045. All accelerator runs used GPU 0.

**Research disclosure.** AI assistance was used for implementation, analysis, figures and writing. This is a research draft for human review. The cited work establishes context for the design and does not establish priority for the particular objective.

\newpage

## Appendix C. Which decisions actually changed?

Aggregate improvements can be driven by a small set of goals. We therefore paired choices and outcomes within each parent and goal, preserving the original order. This exploratory analysis uses two separate validation sets. We cannot link an individual ranking decision to a later control outcome.

![](figures/pairing.png)

**Figure 7. Individual decisions.** Panel a compares the sequence selected from the same 128 candidates. The red cells show the additional terminal error of CPA in centimetres. Panels b–e pair independently executed routed trials on 16 lift goals. The reference method changes in each panel. The three rows use the same parent order throughout.

**Fixed candidate bank.** CPA, H1 and shuffled history chose identical actions on all 36 lift comparisons. Average regret was 7.95 cm. On lower targets, CPA differed from H1 in four of 36 comparisons. All four increased terminal error, by .24, 6.78, 11.15 and 1.99 cm. Three differences came from one parent. Mean lower-target regret was 5.28 cm for CPA and 4.72 cm for H1. The small change in the overall mean masks the concentration of these errors.

**Routed lift trials.** Against H1, CPA alone succeeded seven times and H1 alone succeeded once. Nine trials succeeded for both methods and 31 failed for both. The eight discordant trials covered five distinct goals. Against either SVReg or shuffled futures, the split was five wins and four losses.

To isolate dependence on the planner, we subtracted each method difference under standard search from its difference under routed search on the same parent and goal. The resulting lift interaction was +12.50 percentage points [0.00, 31.25] against H1, +10.42 [−4.17, 31.25] against shuffled history and +2.08 [−18.75, 18.75] against shuffled futures. This small study cannot separate a reproducible conditioning effect from sensitivity to which candidate sequences the planner explores.
