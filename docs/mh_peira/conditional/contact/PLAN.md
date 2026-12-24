---
title: "Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment"
date: "Proposed synthetic study for review · 18 December 2026"
fontsize: 11pt
geometry: margin=0.9in
colorlinks: true
urlcolor: teal
header-includes:
  - \usepackage{microtype}
  - \setlength{\parindent}{0pt}
  - \setlength{\parskip}{5pt}
---

## 1. Establish what actually limits the update

**Question.** Can CPA preserve arm competence while freeing enough capacity to predict when a command will move the object, and can that prediction improve physical action selection?

[Verified snapshot](https://github.com/ChristianLin0420/SADL/tree/6f25305509b603bbab80de6a4f7980e1eb2ae53a) · [Previous experimental report](https://github.com/ChristianLin0420/SADL/blob/6f25305509b603bbab80de6a4f7980e1eb2ae53a/docs/mh_peira/conditional/isolation/MANUSCRIPT.pdf)

The new observation filter preserved 99.956% of object energy on the standard simulator. With privileged continuations its regret was .08140, close to the physical reference of .07229. Decoding simulated latent endpoints raised regret to .24052. The constrained CPA update lost .00003115 object $R^2$ relative to ordinary CPA. The proposed experiment targets **retention of conditional action effects** through this bottleneck.

### First eliminate a simpler explanation

Reanalysis of the [stored step lengths](https://github.com/ChristianLin0420/SADL/blob/6f25305509b603bbab80de6a4f7980e1eb2ae53a/docs/mh_peira/conditional/isolation/evidence/steps.csv) and [probe changes](https://github.com/ChristianLin0420/SADL/blob/6f25305509b603bbab80de6a4f7980e1eb2ae53a/docs/mh_peira/conditional/isolation/evidence/updates.csv) gives the following post hoc split.

| Extra halvings for the proposed direction | Seeds | Mean extra object $R^2$ |
|:--|--:|--:|
| One | 4 | −.00014223 |
| None | 12 | +.00000587 |
| All | 16 | −.00003115 |

This grouping depends on the update outcome. It motivates a controlled comparison. It cannot identify a causal effect of backtracking.

* Replay seeds 11200–11215 using both the archived normalized step and actual Adam proposals. Reconstruct optimizer and EMA state from the original training stream if absent. Require weight and readout agreement before claiming exact replay.
* Compare current halving, a dense verified line search on the same direction, independent predictor step sizes and the new direction in Step 3. Match gradient calls, guard evaluations and elapsed time in separate views. Report all seeds, including failures.
* Freeze the protocol and hash inputs before any new fit. Maintain physical GPU 0 only. Preserve prior negative results. No visual training.

**Decision.** If step refinement alone explains the gain, credit it as an implementation finding. A learning contribution requires an advantage over that control.

\newpage

## 2. Derive a shared, label-free response target

The previous filter $U$ identifies **where** variation occurs under specific assumptions. The new target estimates **when and in which direction** it affects the next observation. Use the same target to measure encoder information loss and train the forecast.

Let $X$ denote the information available before the current command, $a\sim N(0,I)$, and $\Delta x=b+(A+cB)a$. Assume $a$ is independent of $(X,b,c)$, and $c$ is a binary pre-command switch with prevalence $p$. Let $q(X)=P(c=1\mid X)$, $D=E[\Delta x a^\top]$ and $Z=f_W(X)$. Freeze $U$ and the nuisance fits on independent episodes. Form

$$T=U^\top(\Delta x-\hat b(X)-Da)a^\top.$$

Since $E[a]=0$ and $E[aa^\top]=I$, any pre-action drift predictor independent of the current draw cancels in expectation. With the population $D=A+pB$,

$$J_X=E[T\mid X]=(q(X)-p)U^\top B,\qquad J_Z=E[J_X\mid Z].$$

For squared Frobenius loss the difference of optimal risks is exactly

$$R^*(Z)-R^*(X)=E\|J_X-J_Z\|_F^2
=\|U^\top B\|_F^2 E[\operatorname{Var}(q(X)\mid Z)].$$

**Proof.** Expand $T-J_Z=(T-J_X)+(J_X-J_Z)$. The cross term has zero conditional expectation given $X$. Substitute the displayed conditional means. A fixed error in $D$ adds the same matrix offset to both means, which cancels in their difference. The identity requires nested information and unrestricted population regression. A finite fitted gap also contains approximation and estimation errors.

### Feasibility test

Fit matched full-observation and latent critics to executed one-step transitions with disjoint fit, nuisance, scoring and audit episodes. Rotate episode folds. Compare against a constant, shifted commands, plain displacement prediction and a same-capacity generic interaction head. Measure signed held-out excess risk and contact precision–recall using simulator labels only for evaluation.

Require positive lower paired bounds for both full-view signal over the constant and recoverable signal missed by the code. Include no-contact, always-contact, varying arm gain, a second actuator and a noise-matched control that removes the four-quiet-mode advantage. If varying arm gain mimics the object, report nonidentifiability. Without a relevant external cue do not assign object semantics to that result.

\newpage

## 3. Spend the preservation budget on a measurable effect

**Proposed optimizer.** Profile a small ridge readout of $T$ from a fixed quadratic feature map of the code. Fit on one episode fold and evaluate on another, then swap. Differentiate through the regularized readout solve. Subtract the frozen full-view risk as a reference. Denote the resulting cross-fitted excess by $L_R(W)$. A linear probe alone can miss a symmetric proximity switch. Keep the same probe class and dimension controls for every encoder.

Keep the actual prefix teacher, two guard folds and ridge decoders. In the code's input-by-latent convention, let $V$ be the teacher map and $C_f,S_f$ the fit and scoring second moments for fold $f$. Define

$$D_f=(W^\top C_fW+\rho I)^{-1}W^\top C_fV,\qquad
F_f(W)=S_f^{1/2}(V-WD_f).$$

The guard is exactly $\|F_f(W)\|_2^2\le .015$. For $K=W^\top C_fW+\rho I$,

$$dD_f=K^{-1}[dW^\top C_fV-(dW^\top C_fW+W^\top C_fdW)D_f].$$

Thus $dF_f=-S_f^{1/2}(dW D_f+W dD_f)$. This includes decoder adaptation. It avoids selecting one worst eigenvector when several directions tie.

### Proposed local program

Let $d_0$ be the best verified ordinary update including zero, $g_R=\nabla L_R$, and $g_B$ the current base-objective gradient. Use a positive diagonal Adam metric $H$. In the small synthetic model solve

$$\min_d\quad g_R^\top d+\frac{\mu}{2}\|d-d_0\|_H^2$$
$$\text{subject to}\quad \|F_f+dF_f[d]\|_2\le\sqrt{.015}\quad(f=1,2),$$
$$\|d\|_H\le r,\qquad g_B^\top d\le0.$$

The linearized spectral norm constraints are convex. Zero is feasible at a feasible point. The proximal objective alone does not guarantee response improvement. Require a negative predicted response change and measured improvement over the safe baseline on a separate acceptance batch. Refit both decoders and check the **exact** guard before committing. Shrink the radius on mismatch, otherwise fall back to $d_0$. Move predictor parameters on their own verified step. Restore parameters, Adam state and EMA consistently after rejection.

\newpage

## 4. Forecast action effects before each command

A predictor can score well on common free motion while ignoring the actions that move the object. The prior mixture reduced average error to .15489, but contact error increased to .72353 from .68004 for a Gaussian. The proposed model predicts the action response **before** seeing the command it multiplies.

For a five-command sequence predict

$$J_j=E[T_{t+j}\mid Z_t,a_t,\ldots,a_{t+j-1}],\quad j=0,\ldots,4.$$

Use the same observable $T$ as Step 2 at each executed step. A causal rollout may use earlier commands. It must not see the current command, future observations or true contact flags when emitting $J_j$. Use independent episode splits and out-of-fold predictions. The baseline sees identical inputs and model capacity.

### How the response enters planning

In the ideal isolated object channel let $o_{j+1}=\phi o_j+c_j B_o a_j+\xi_j$, with zero-mean innovations and open-loop iid logging. For the corresponding projected coordinates $U^\top D=pB_o$. Iterated expectation then gives

$$E[o_5\mid Z_0,a_{0:4}]=\phi^5E[o_0\mid Z_0]
+\sum_{j=0}^4\phi^{4-j}(U^\top D+J_j)a_j.$$

Future commands carry no additional information about prior switches under this law. With fixed $\phi,D$, the conditional-mean error is bounded by the propagated start error plus $\sum_j|\phi|^{4-j}\|\hat J_j-J_j\|_2\|a_j\|$. This connects the training target to planning and explains why large shortlisted commands can amplify small errors. Include explicit residual terms for estimated dynamics, observation mixing and nonrandom logging. Estimate the drift and start from training observations. Use true $\phi$ only as a diagnostic.

**Training and ranking.** Use a bounded weight increasing with the norm of an out-of-fold pre-command response estimate from the same prefix information. For fixed positive input-only weights, squared-loss conditional means are unchanged. Test uniform weighting and a matched-frequency sampling control. Never weight on realized future motion without correcting the estimand. Keep an unweighted proper distributional loss for the endpoint residual around the structured mean. Evaluate expected Euclidean cost using shared samples. Mean distance alone cannot represent expected distance. Audit predicted probability of success within .20 as a separate quantity.

Test all 32 actions and log the original top-four rule as a control. Only 150 of 517 previously reachable banks retained a success there. Keep whole-code scoring as the fallback. Freeze a switch rule on separate observable validation data and require a matched movement audit.

\newpage

## 5. Attribute any improvement to its source

**Run the two diagnostic branches independently.** A failure of Step 3 still permits the frozen predictor audit. A failed response target closes both dependent branches. Require a positive one-sided 95% paired lower bound for additional held-out object readout and response-risk reduction over the strongest preregistered simple optimizer, with at least 12/16 feasible pairs and no preservation breach. Include actual-step and common-length results. If the new predictor fails to improve contact error and selected physical regret over its matched frozen control, withhold joint scaling. Keep the decision criteria fixed after data inspection.

If both pass, run a $2\times2\times2$ factorial at matched widths, batches, optimizer state and data.

| Factor | Control | Proposed treatment |
|:--|:--|:--|
| Alignment | Protected H1 | Protected CPA |
| Encoder step | Verified line search | Response-risk program |
| Predictor | Matched direct forecast | Prefix response forecast |

Apply the same target, retention and base protection across relevant pairs. Add ordinary H1, historical C10, weight-only and objective-only controls, randomized target and solver-only ablations. Evaluate a frozen predictor refit before joint optimization. Separate a true representation gain from merely allocating extra predictor capacity.

**Measurement.** Width three tests acquisition. For width four require prior readability, two independent low checks and preserved arm before enrollment. Freeze donor IDs on validation. Retain every enrolled donor and report censoring, sustained joint readability on two checks, and recovery times at 0, 1, 5, 10, 20, 50, 150, 300 and 450 steps. If donors are insufficient, label recovery unresolved.

Reuse the five-step, 32-command, length-.50 goal protocol with 96 balanced and 96 independent natural starts per seed. Evaluate common shocks and 128 fresh simulator futures per diagnostic candidate. Report contact, near and far results, calibration by predicted rank, regret, success flips, coverage, mirror benefit, arm displacement, tails and override rates. Count training seeds as independent units and cluster donor continuations.

For regret $R$, compare full CPA against identically equipped H1, then against CPA without the new components. Estimate the change of the CPA–H1 gap between the full and control treatments. A negative simultaneous interval on this interaction is required for synergy. A shared gain belongs to the shared components. Report planned comparisons even when negative.

\newpage

## 6. Freeze the decision and defend the contribution

**Before running**, audit historical IDs, freeze numerical criteria for response detection and forecast comparisons, define the optimizer hyperparameter grid, and record exclusions, fallbacks and compute caps. Use archived data for diagnosis only. Subject to ledger verification, reserve 12000–12015 for development, 12100–12131 for independent calibration and 11400–11655 for a single powered confirmation. Leave the 11300 series untouched. Use paired seed and donor variation with simultaneous intervals. Report inadequate power if the reserve cannot support the claims.

Retain the original +.10 object $R^2$ gain and .020 regret improvement versus ordinary H1, .05 arm and geometry margins, .015 training guard, .03 independent audit and 5% rejection limit. Require better success and incremental regret benefit against matched alternatives, positive mirrored-goal benefit, and noninferiority within .005 natural regret and .02 arm movement against matched controls and the same encoder's whole-code policy. Return results for review before any visual work.

**Planned figures.** Show accepted progress against guard slack, effect predictability across observation and code, contact calibration by horizon, acquisition and recovery with at-risk counts, coverage and error by rank, matched factorial contrasts, and paired successes and failures. Include all interventions and failure cases in the release.

### Novelty assessment

This is a focused prior-art check. The candidate contribution is a single observable conditional-response target that measures information missing from a compressed state, directs a guard-constrained update, and enters the actual multi-step forecast. No priority claim is established.

* [PEIRA](https://arxiv.org/abs/2605.17671), [SADL](https://zju3dv.github.io/SADL/) and [SVReg](https://arxiv.org/abs/2611.35007) motivate the separation of alignment, encoder capacity and task content. Their results do not supply a stability guarantee for this constrained objective.
* [Gradient Episodic Memory](https://arxiv.org/abs/1706.08840) and [TRGP](https://arxiv.org/abs/2202.02931) establish precedents for constrained and projected updates. Compare against simpler projection and line search. The solver itself is standard optimization.
* [Causal Influence Detection](https://proceedings.neurips.cc/paper/2021/file/c1722a7941d61aad6e651a35b65a9c3e-Paper.pdf) and [residualized treatment-effect learning](https://arxiv.org/abs/1712.04912) motivate controls for selective interaction sampling and residual learning.
* [Do-JEPA](https://arxiv.org/abs/2609.37378) learns effects from branched interventions. [D-JEPA](https://arxiv.org/abs/2609.24749) learns local decision relations. Our proposed differentiator is to learn pre-command response from single executed randomized trajectories and explicitly quantify its loss under compression. If the coupled design cannot beat matched components, narrow the contribution accordingly.
