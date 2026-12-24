---
title: "Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment"
date: "Proposed synthetic experiment for review"
fontsize: 10pt
geometry: margin=0.87in
colorlinks: true
urlcolor: teal
header-includes:
  - \usepackage{microtype}
  - \setlength{\parindent}{0pt}
  - \setlength{\parskip}{5pt}
---

## 1. Freeze the question and establish feasibility

**Question.** Can CPA remove redundant arm predictability while retaining the object's current position and the signed effect of future commands, so that a fixed-capacity world model makes better choices? This is a targeted claim about incumbent lock-in. The study does not require winning every environment.

**Branch snapshot.** Local SADL at d48fa1c includes the response study (5282a5b). The live GitHub branch codex/mh-peira-svreg returned 6f25305 at verification. Local files are clean. Prepare the next study from the newer local revision, recording the full hashes of both references and all inputs.

### Why this experiment

* The last verified step reduced response risk by $4.27\times10^{-7}$ against dense search while object $R^2$ fell by .000256. We need an object-state constraint that remains active as the model learns action effects.
* Supplying the observed initial position cut weighted endpoint error from .664 to .182. Balanced regret still averaged .321, versus .305 for direct forecasting under the same substitution. Both stages need an independent test.
* The arm-gain intervention selected 99.97% arm overlap. An observable effect has no unique object identity without structural assumptions. Identify the intended channel on development interventions before using object-specific language.

### New paired check of the archived shortlist

Using the same 16 training seeds, compare the response shortlist with each encoder's own whole-code policy. These are exploratory percentile intervals from 30,000 paired seed draws.

| Balanced panel | CPA change | H1 change | CPA minus H1 change, 95% interval |
|:--|--:|--:|--:|
| Success, percentage points | +1.69 | +1.37 | +0.33 [−0.13, +0.78] |
| Physical regret | −.00414 | −.00529 | +.00116 [−.00379, +.00550] |
| Arm travel | +.05767 | +.05477 | +.00290 [−.00469, +.01049] |

Both movement increases exceed .02. The top-four rule remains a shared control. The primary selector will score all 32 candidates.

**Before fitting**, audit training IDs and episode offsets, freeze metric signs, all candidate grids, compute caps and exclusion rules. Use 11200–11215 for archive diagnostics only. Recompute the guarded linear capacity ceiling per width. The earlier mean width-three ceiling of .602 at an arm floor of .97 applies to that finite design. Use width three for acquisition and width four for verified post-collapse recovery. Keep physical GPU 0 as the only CUDA device. Keep visual training paused.

\newpage

## 2. Make the conditioning rule protect state and action effects

The proposed change acts on the history used by CPA. Earlier selective conditioning masked the observation-space subtraction. Here the model chooses which combinations of command history are eligible for subtraction, based on what they would erase.

Let $H$ contain the last ten commands strictly before the source frame. Whiten on training episodes, drop numerically null directions and denote the result by $h$ with $E[hh^\top]=I$. Freeze the estimated response subspace $U$. Define the observable state proxy $s=U^\top x$ and the signed response moment

$$T=U^\top(\Delta x-\hat b(X)-\hat D a)a^\top.$$

Fit $J(X)=E[T\mid X]$ on independent episodes. Use only pre-command features at prediction time. Form the centered, standardized protected vector $y=[s,\operatorname{vec}\hat J(X)]$. Cross-fit the nuisance, response and geometry estimates by episode. Simulator state and contact labels enter evaluation only.

Let $C=E[hy^\top]$ and let $P=I-CC^\dagger$ project onto $\ker C^\top$. Regress both temporal views on the same retained history basis $P h$ with orthogonal least squares in the population argument. Keep the PEIRA normalization and SVReg controls fixed.

**Proposition to verify.** Among orthogonal projections $Q$ with $QC=0$, $P$ preserves the largest eligible history space. For any square-integrable view $v$, subtracting its linear prediction from $Ph$ preserves its cross moment with $y$:

$$E[(v-E[vh^\top]Ph)y^\top]=E[vy^\top]-E[vh^\top]PC=E[vy^\top].$$

Every admissible range lies in $\ker C^\top$, proving maximality by inclusion. For estimated projection $\hat P$, the magnitude of the deleted cross moment is bounded by $\|E[vh^\top]\|_2(\|\hat P\hat C\|_2+\|C-\hat C\|_2)$. This exposes estimation error and singular-value truncation. Ridge, finite folds and EMA introduce further discrepancies. Measure them explicitly.

**Limits.** This protects linear moments of the residualized views. It does not guarantee preservation through the learned encoder, nonlinear sufficiency or improved control. A history-predictable object can consume almost all useful directions. Measure remaining arm-predictive energy, effective history rank and principal angles. Compare with ordinary CPA, state-only, effect-only, randomly removed directions of equal rank, shifted histories and the previous observation mask. If the protected span is unstable or no useful arm variation is removed, record failure.

**Falsification.** Repeat no-contact, always-contact, variable arm gain, second actuator and matched-noise controls. Report principal angles and physical object overlap only after fitting. Reject a semantic interpretation where a swapped actuator fits the observations equally well. Fit the projection on one episode block and evaluate deletion on another. Use the same learned basis for both temporal views and detach its nuisance estimates. Compare $P=I$ with ordinary CPA and $P=0$ with the matched unconditioned objective as implementation checks.

## 3. Require the encoder to acquire both quantities

Fit an absolute-state ridge decoder and quadratic signed-response readout on one fold, score on another and swap. Differentiate through both solves. Include an object displacement diagnostic to detect reliance on static persistence. Keep true state, arm movement and task reward outside the update rule.

\newpage

### Test the feasible tradeoff before scaling

At each actual Adam proposal compare with the best verified simple step $d_0$ and zero. Let $L_s$ and $L_J$ be cross-fitted state and response risks and $b_s,b_J>0$ fixed development scales. Within the same trust region and base-descent constraint, maximize $t$ subject to

$$\nabla L_i^\top(d-d_0)\le -t b_i,\quad i\in\{s,J\},\qquad
\|F_f+dF_f[d]\|_2\le\sqrt{.015}.$$

Here $F_f$ is the existing prefix residual with a refitted decoder. Break ties by minimum Adam-metric distance from $d_0$. On separate observable acceptance episodes require improvement in both losses over the baseline during acquisition. After acquisition also cap state loss against a frozen readable reference to prevent cumulative drift. Refit both exact guards. On rejection restore model, optimizer and EMA atomically. Log infeasible steps and fallback rates.

**Why this is testable.** With locally $M_i$-Lipschitz gradients, the true loss difference is at most $-t b_i+M_i(\|d\|^2+\|d_0\|^2)/2$. A positive predicted margin alone is insufficient. Compare predicted and measured changes. At a zero-signal stationary point, inspect direct-energy curvature and finite perturbations in feasible directions before inferring a capacity limit. Check gradients in double precision and verify invariance to an orthogonal change of basis in $U$.

**Archive screen.** Require 12/16 feasible pairs, no exact guard breach and positive one-sided 95% lower bounds for extra held-out object readout and response-risk reduction against dense search and the matched simple projection. Report common-length, gradient-budget, guard-call and wall-clock comparisons. A failed screen closes joint scaling. The frozen forecasting diagnostic remains informative.

## 4. Train the forecast on signed effects and goal-conditioned costs

Use the same decoded state and signed response in the five-command rollout. At command $j$, predict the response using only the initial code and earlier commands. Multiply by the current command after prediction. Train on uniformly sampled logged trajectories. Compare direct forecasts, generic action interactions, signed response and the prior norm-weighted objective. Report true contact only as an audit label. Use a learned conditional residual distribution with a proper likelihood and shared draws for expected Euclidean distance.

Generate training goals from pre-action data with independent offsets. Let $L$ denote observed projected terminal distance and $A$ the full action sequence. Fit an independent baseline $b(Z,G)$, then regress $L-b(Z,G)$ on the code, goal and commands. Adding back this baseline recovers the same population conditional mean because it is fixed given $Z,G$. Candidate order is invariant to this common shift. Compare the learned cost residual against the structured rollout cost, using equal predictor capacity. Do not train with privileged candidate outcomes. Test whether the extra readout helps frozen H1 equally.

**Frozen forecast screen.** Use fresh episodes on the same 16 archived encoders. Prevent an observation shortcut by giving every primary scorer only the start code, common goal information and candidate commands. Keep the observed start as a diagnostic. Compare all 32 actions without a fallback first. Require positive one-sided 95% paired lower bounds for reductions in contact-start endpoint error and balanced physical regret versus the matched direct forecaster. Record success, expected regret, large-command errors, tail loss and arm travel. A movement violation blocks deployment even if the forecast passes. Keep the encoder and forecast tests independent until both pass.

\newpage

## 5. Test action choice and isolate the CPA effect

Score all 32 five-step candidates with shared samples. Keep whole-code choice available. Calibrate forecast errors and arm-motion estimates on disjoint validation episodes. Compare unconstrained selection with a rule that only changes the whole-code choice when its estimated cost improvement exceeds a predeclared error margin and predicted extra arm travel stays inside budget. Count every fallback. Require a positive realized gain. A policy that never changes its choice cannot establish an improvement.

If true expected physical cost $C$ and estimated cost $\hat C$ satisfy $\sup_a|C(a)-\hat C(a)|\le\epsilon$ on a bank, the estimated minimizer's expected regret is at most $2\epsilon$ against that bank's expected optimum. A predicted improvement above $2\epsilon$ over the incumbent suffices for a true improvement on that event. Include projection error, goal noise, action-dependent forecast error and sampling error in the discrepancy. Logged average error does not certify this event. Estimate simultaneous bank error with fresh simulator futures for diagnosis only. Report observed coverage and failure cases.

Run a matched $3\times2\times2$ design on development seeds only after both archive screens pass.

| Factor | Levels |
|:--|:--|
| Temporal alignment | Protected H1, ordinary CPA, history projection from Step 2 |
| Encoder update | Verified ordinary step, joint state and response step |
| Forecast | Matched direct, structured signed response and cost residual |

Also retain ordinary H1, historical C10, whole-code and top-four controls. Share data, training width, capacity, optimizer state, banks and movement constraints. Test frozen heads before end-to-end updates. Compare the full method against equally equipped H1 and ordinary CPA. Estimate the change in the CPA–H1 regret gap between full and control treatments. Require a negative simultaneous interval for synergy. A common improvement belongs to the shared components.

## 6. Decide the paper claim before visual training

Reserve 12000–12015 for development, 12100–12131 for calibration and 11400–11655 for one powered confirmation after the ID audit. Keep the 11300 series untouched. Estimate paired variance and donor availability before confirmation. Use 96 balanced and 96 natural starts per seed, mirrored .50 goals, .20 success radius, common shocks and 128 fresh simulator futures per candidate. Use paired seed intervals, cluster repeated donor continuations and adjust the declared primary family simultaneously.

Require +.10 object $R^2$ and .020 regret reduction versus ordinary H1, incremental regret and success gains over matched alternatives, positive mirror benefit, arm and geometry losses within .05, guard .015, external audit .03 and rejection at most 5%. Require natural regret and arm travel noninferiority within .005 and .02 against matched and whole-code controls. For recovery require prior readability, two low checks, preserved arm and two sustained high checks using the archived thresholds. Retain censored donors. Report insufficient power explicitly.

Return state–effect tradeoffs, history deletion by factor, contact calibration by horizon, donor survival with at-risk counts, rank error, movement versus regret, paired flips and factorial intervals. Stop for review. The proposed methodological contribution depends on these results. No priority or visual-transfer claim is assumed.
