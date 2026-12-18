---
title: "Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment"
date: "Action selection study for review · 18 December 2026"
fontsize: 10pt
geometry: margin=0.86in
colorlinks: true
urlcolor: teal
header-includes:
  - \usepackage{microtype}
  - \setlength{\parindent}{0pt}
  - \setlength{\parskip}{5pt}
---

## Abstract

A world model can preserve a dominant arm, encode some information about a manipulated object and still choose commands that move the object away from its goal. We study this failure with a common bank of five-command sequences. We train forward models to estimate the cost of a command sequence and the benefit of assigning it to a particular goal. We derive the conditions under which such estimates imply small decision regret and test whether conditioning predictive alignment on past commands adds value.

**Development failed.** Across 16 fresh paired training seeds, structured conditional predictive alignment (CS) reached object $R^2=.401$ against .388 for identically equipped one-step alignment (HS). The simultaneous interval for the difference includes zero. CS incurred .3904 physical regret against .3809 for HS and .2630 for retention-only CPA (C10). Changing just the scoring rule on the CS checkpoint increased regret by .1224. All 16 primary CS runs preserved the guard, but none reached .70 object readability.

**What explains the failure?** On actions selected by CS, it predicted projected cost .1575 below the bank average. Independent simulations from true starts estimated projected cost .0055 above average. The directional benefit was exaggerated and the even cost underestimated. These two errors reinforce each other during minimization. At width four the object was nearly perfectly readable, yet the structured scoring deficit persisted.

**Decision.** Keep the paper's motivation and reject this specific decision head for visual transfer. The data support a diagnosis of action selection failure. They do not establish that CPA breaks incumbent lock-in or improves downstream control. We stopped before fresh calibration and confirmation. No visual model was trained.

## Scope and provenance

This research report extends the [recovery and predictive-use study](https://github.com/ChristianLin0420/SADL/tree/7530d06f1f72fbdd9c3c359e88dd6ecf52f4cfa7/docs/mh_peira/conditional/use). The archived screen uses prior checkpoints. Development uses new seeds. The underlying simulation, accounting identities and code lineage are explicit below. Earlier visual interventions changed the proposal bank and evaluation procedure. Their results supply motivation only. They provide no evidence for this CPA learner.

\newpage

## 1. Can the target distinguish useful actions?

The state has two arm coordinates, two object coordinates and four distractors. At each step the arm retains .92 of its state and adds .35 times a randomized two-dimensional command. The object retains .995 and receives the same input only if the pre-command arm and object are within a calibrated radius. Independent innovations have scales .05 and .01. Distractors have persistence .2 and innovation scale 1.5. A fixed orthonormal mixing embeds these eight coordinates into 32 channels with .05 sensor noise. The radius uses training data only and targets 5% contact.

For each evaluation seed, draw 32 starts in contact, 32 within .25 outside contact and 32 farther away. Draw an object goal .50 away and 32 candidate sequences of five independent standard normal commands. Use common innovations across candidates. Success requires terminal object distance at most .20. **Regret** is distance minus the best realized distance in the bank. We include ties. This measures a single open-loop choice. It does not measure closed-loop task completion.

![](figures/01_screen.pdf){width=99%}

**Figure 1.** Reused seeds 11000–11015. The left panel asks whether any of the first $k$ commands succeeds. Only the first rank is actually selected. C10 rolls out the learned model. Other scores use the true start and separate simulated futures in code space, the conditional observation subspace or physical object space. Model comparisons reuse the same candidate set.

Mean C10 regret was .26609. Using 128 planning draws gave .19344 in code space, .10158 through the response filters and .07127 using the physical object. The projected gain .16451 exceeded the .020 screen. At 32 draws, projected regret was .10200. Archived seeds 11100–11131 gave .26503, .19139, .09599 and .06702 respectively at 128 draws. The screen verified 27,648 historical choices across six model variants. True-start information and simulator access make these optimistic references. Even the physical expectation pays for future shocks and sampling error.

\newpage

## 2. What conditional alignment can identify

Let $x_t=M s_t+\nu_t$. For mode $i$, write its transition as
$$
s_{i,t+1}=p_i s_{i,t}+c_i(s_t) B_i a_t+\epsilon_{i,t}.
$$
Suppose commands are independent of pre-command variables, centered with identity covariance, and innovations are conditionally orthogonal to the source command. Let $\phi_j$ be a centered feature measured before the command. Then
$$
K_{h,j}=E[\phi_j(x_{t+h}-x_t)a_t^\top]
=\sum_i p_i^{h-1} E[\phi_j c_i] M_i B_i.
$$

**Derivation.** Expand the recurrence. Initial state terms vanish by conditional centering. Later commands vanish by conditioning immediately before each command. The switch multiplying that later command is already known, even if past actions affected it. The source command contributes its identity second moment. A constant arm response vanishes since $E\phi_j=0$. This argument uses population centering. A feature estimated on a finite dependent sample can leak a residual arm term.

Concatenate feature blocks. For a single switched mode with positive persistence, $K_5=p^4 K_1$. In a common coordinate system the symmetric product is $p^4 K_1 K_1^\top$. It identifies the responder's range if the actuator spans it and a feature correlates with the switch. A perturbation of operator norm $\eta$ and smallest nonzero eigenvalue $\gamma>\eta$ implies subspace sine error at most $\eta/(\gamma-\eta)$, by projecting the perturbed eigen-equation onto the true null space. Back-transformation may amplify this error.

**Estimator.** Fit PCA, action controls and one-step residual whitening on 64 separate episodes. Within each of two 256-episode folds form cross-horizon products between independent halves, average both orders and symmetrize. Map the two leading filters back by the whitening transpose and orthonormalize. Require within-fold replication above .50 and a second eigenvalue above the 95th percentile of 20 episode shifts in both folds. This is a screening heuristic. Training abstains on failure. The mask was active on 16/16 primary seeds, 1/16 no-contact seeds and 2/16 with a second slow actuator.

**Identifiability limit.** Two switched modes with the same persistence and aligned switch features can contribute indistinguishable mixtures. A rank-two estimator has no basis for choosing which actuator matters to a goal. If the feature is independent of the switch the moment can be zero. Neither persistence nor repeatability establishes object identity.

\newpage

## 3. From action forecasts to action quality

For a fixed training filter $U$, logged displacement $y=U^\top(x_{t+5}-x_t)$ and prospective offset $d=U^\top(g-x_t)$, set
$$
c_\pm=\|y\mp d\|_2-\|d\|_2,\quad
e=(c_++c_-)/2,\quad b=(c_--c_+)/2.
$$
Subtracting the standing-still distance changes no within-bank ordering. Swapping the sign of $d$ preserves $e$ and reverses $b$. The score is $\hat e-\hat b$. By the triangle inequality $e\ge0$ and $|b|\le\|d\|$. The networks impose parity only. They need not satisfy these magnitude constraints. In the figures we additionally center each component over the bank, so a negative plotted value is allowed.

**Statistical target.** With squared loss, fixed features and a sufficiently rich predictor, the population minimizers are the conditional means of $e,b$ given the available information $I$. This follows by expanding squared error about each conditional mean. Their difference is the expected signed cost. The norm of the conditional mean displacement generally differs from expected distance. Moreover
$$
(\hat e-e)^2+(\hat b-b)^2
=\tfrac12\{(\hat c_+-c_+)^2+(\hat c_--c_-)^2\}.
$$
The decomposition changes no statistical information. Any advantage must come from inductive bias or optimization. Prediction requires support and stable conditional outcome laws across training and evaluation. Randomized commands alone do not repair distribution shift.

**Implementation.** Concatenate the current code and all five forecast changes from the forward model. Append upper-triangular entries of the encoded goal offset outer product and a constant. Let $h$ be their learned affine map, $v$ a linear map of the signed encoded offset and $w$ a readout. The structured architecture predicts $e=w^\top\tanh h$, $b=v^\top\tanh h$. The direct control predicts $c_\pm=w^\top\tanh(h\pm v)$. Both have width 32, two sign evaluations and 928 added parameters at width three. The whole model has 1,369 parameters. No second physical goal is needed at inference.

Training directions come from projecting differences of 32 independent pairs of training observations, then drawing lengths uniformly from .25 to .75. The synthetic offset is mapped back through $U$ and encoded. Its label uses the actual logged outcome for the actual logged command only. The 12 five-step transitions in each 17-frame window overlap. Filter fits, goal directions and trajectory windows use separate episode samples. Evaluation goals have extra noise outside this plane. Physical labels never enter these losses. The incumbent-biased initialization itself uses known synthetic mixing directions.

\newpage

## 4. What connects regression to decisions?

Fix a bank. Let $J_j$ denote expected physical distance conditioned on the observed start, observed goal and commands. Let $Q_j$ be the expected projected score available to the compressed predictor. Allow a bank-wide offset $c$ and suppose
$$
\max_j |Q_j-J_j-c| \le \delta,\qquad
\max_j|\hat e_j-e_j^*|\le\epsilon_e,\quad
\max_j|\hat b_j-b_j^*|\le\epsilon_b .
$$
Here the starred components are conditional means. We can split $\delta$ by inserting expected projected cost conditioned on the full observations. The two terms describe information lost in compression and disagreement of projected and physical scores. Under deployment shift a separate conditional-law discrepancy must also be bounded.

**Proposition.** For $\hat j=\arg\min_j(\hat e_j-\hat b_j)$ and $j^*=\arg\min_j J_j$,
$$
J_{\hat j}-J_{j^*}\le 2(\epsilon_e+\epsilon_b+\delta).
$$
The absolute score error after subtracting $c$ is at most the sum by triangle inequality. Insert both estimated scores in the excess risk. The middle difference is nonpositive by minimization, leaving two errors. A unique best action with a gap larger than this bound cannot be displaced. Exact ties require no arbitrary ranking assumptions for regret.

**Why average prediction error can mislead.** Let $r_j=\hat J_j-J_j-c$. Even without independent candidates, $E\max_j|r_j|\le\sqrt{\sum_j E r_j^2}$ by the norm inequality and Jensen. Thus a bound from bank-averaged mean squared error alone can scale as $2\sqrt{32\,{\rm MSE}}$. The MSE here concerns the deployment bank and the desired cost. Logged training risk supplies no such certificate. For instance, one bad candidate with true cost 1 and estimate $-\epsilon$ among 31 zero-cost actions incurs regret 1 with MSE $(1+\epsilon)^2/32$.

For realized distances $D_j$ and a choice measurable from planning information $\mathcal I$, the expected measured regret equals
$$
E[J_{\hat j}-\min_j J_j]+E[\min_j J_j-E(\min_j D_j\mid\mathcal I)].
$$
The second term is nonnegative and common for comparisons with common information and banks. True-start references change that information. Their advantage cannot be attributed entirely to the learned predictor.

\newpage

## 5. Local stationarity and curvature

Consider independent standardized arm and object modes with persistences $p=.90,q=.95$. The arm has command coefficient $u=.4$. A scalar code is $s(a\cos\theta+o\sin\theta)$. Regressing the arm on $h$ independent past commands removes variance $u^2\sum_{j<h}p^{2j}$. The remaining one-step arm cross moment is $r_h=p(1-u^2\sum_{j<h}p^{2j})$. Assume the object is independent of those commands. This assumption isolates the incumbent mechanism. Contact dynamics violate it.

For the inherited auxiliary-free population energy, the angular alignment term is
$-\alpha s^2(r_h\cos^2\theta+q\sin^2\theta)/(2s^2+\rho)$.
The arm-only predictor coefficients are $p,su$. Combining prediction, variance stabilization and profiled object retention gives angular curvature at the stationary scale
$$
K_h=2s^2\left[u^2-2p(q-p)-\frac{\alpha(q-r_h)}{2s^2+\rho}\right]
-\frac{2\lambda s^2}{s^2+\rho_D}.
$$
We use $\alpha=\rho=.1,\lambda=.05,\rho_D=.001$. The scale is the positive root below one of
$1-p^2-u^2+\alpha\rho-\alpha\rho r_h/(2s^2+\rho)^2+1-1/s=0$.
Angular mixed derivatives with scale and predictor vanish by symmetry. The inherited direct-energy check verifies their positive block and stationarity in float64.

**A solvable decision extension.** Let $A$ be an independent random sign. A bounded one-dimensional response $\beta A o$ and larger positive goal have centered even cost zero and directional benefit $\beta A o$. Predict benefit with $wA(a\cos\theta+o\sin\theta)$. Unit variances, independence and ridge .01 give risk $\beta^2-2\beta w\sin\theta+1.01w^2$. At $(0,0)$ both derivatives vanish. Profiling $w$ yields $K_h-2\beta^2/1.01$. In a smooth general model with positive definite head block, implicit differentiation gives $H_{\theta\theta}-H_{\theta w}H_{ww}^{-1}H_{w\theta}$. Singular heads or active constraints require separate treatment.

| History | Base | $\beta=.10$ | $\beta=.20$ |
|---|---:|---:|---:|
| H1, zero | +.02539 | +.00559 | −.05382 |
| CPA, ten | −.03821 | −.05801 | −.11742 |

Autograd, the formula and symmetric $10^{-4}$ perturbations of the local extension agree within $10^{-7}$. A fixed zero head contributes no escape gradient. A strong decision target can destabilize either method. The calculation cannot establish a CPA-specific advantage in neural training with EMA and checked updates.

\newpage

## 6. Matched experiment and information retention

Each of 16 seeds (11200–11215) supplies a biased width-three linear encoder, the same initial H1 checkpoint at update 150, the same draws and 450 continuation steps. H1 uses one-step PEIRA and SVReg. Protected H and C rows add a common action interaction to the predictor and check preservation of prefix scores. C conditions the one-step cross moment on ten preceding commands. The training implementation uses EMA moments. The .015 guard checks proposed Adam updates against two folds. Independent audit error above .03 or at least 5% rejected updates marks failure.

The loss combines one-step prediction, SVReg, .1 alignment, .05 retention and unit-weight cost regression for the new arms. The alternating ridge decoder fits the selected response filter on one fold and evaluates retention on the other. The cost gradients flow through the forecast and the encoder unless detached in the Stop control. H and C share 24 windows per update, Adam learning rate .003, fixed rank two, command banks and evaluation shocks. Unsupported targets revert to whole-code scoring without retention or decision supervision.

![](figures/03_content.pdf){width=99%}

**Figure 2.** Content trajectory and capacity. A held-out linear probe measures the average $R^2$ across each pair of coordinates. The apparent spread is across seeds. CS adds .03307 to its .36752 common prefix. None of the 16 primary prefixes had previously crossed .70 at a recorded checkpoint. This is persistent low readability. There is no verified post-collapse rescue in this cohort.

**Capacity diagnostic.** Let $T$ be standardized, centered target columns of norm one and $P_X$ projection onto the centered observation span. With $D_t=\mathrm{diag}(\sqrt t,\sqrt t,1,1)$, any width-three code spans a subspace of that span. The weighted sum $tR^2_a+R^2_o$ for least-squares fit on the same sample is at most half the sum of the largest three squared singular values of $P_XTD_t$. This follows by maximizing projected energy over rank-three projectors. Minimizing over a grid of $t$ at arm .97 gives a mean optimistic in-sample ceiling .66005. It neither bounds individual held-out probes exactly nor guarantees feasible training under the guard.

\newpage

## 7. Do the new heads improve decisions?

| Model | Arm $R^2$ | Object $R^2$ | Regret | Success | Whole regret |
|:---|---:|---:|---:|---:|---:|
| Ordinary H1 | .9719 | .3860 | .27413 | 1.95% | .27413 |
| H00 | .9749 | .3795 | .26943 | 2.34% | .26943 |
| C00 | .9465 | .4225 | .26849 | 2.73% | .26849 |
| H10 | .9552 | .4016 | .26360 | 2.60% | .26360 |
| C10 | .9499 | .4077 | .26299 | 3.06% | .26299 |
| H11 | .9558 | .4020 | .27006 | 2.34% | .27006 |
| C11 | .9529 | .4028 | .27220 | 2.28% | .27220 |
| HD | .9561 | .3868 | .33692 | 1.89% | .2618 |
| CD | .9509 | .3913 | .33413 | 1.89% | .2677 |
| HS | .9616 | .3882 | .38095 | 1.37% | .2668 |
| **CS** | **.9509** | **.4006** | **.39039** | **.78%** | **.26797** |
| HStop | .9553 | .4016 | .38501 | .91% | .2667 |
| CStop | .9500 | .4078 | .39400 | .98% | .2668 |
| CHist | .9616 | .3875 | .38231 | 1.24% | .2661 |
| CShift | .9719 | .3917 | .26405 | 2.86% | .2800 |

**Table 1.** Mean over 16 training seeds with all 96 original goals per seed. Lower regret and higher success are better. Whole regret always scores the same checkpoint with whole-code distance. The D and S rows are trained jointly. Stop disconnects decision gradients at the encoder while updating the predictor. The baseline losses continue to update the encoder. Hist rolls histories across batch elements. Shift substitutes an episode-shifted action filter for both retention and goal construction with unchanged activation.

The 00 rows use the common protected interaction predictor, 10 adds retention and 11 adds the previous centered response loss. The prespecified CS learner uses retention in place of the 11 combination and adds structured cost regression. The direct head outperforms the structured head but both hurt decisions. The shifted control also beats CS, undermining a mechanistic claim that the correctly identified target alone ensures good choices. Its altered score and training targets change how the model trades movement against goal direction.

**Frozen model control.** On the 16 archived development seeds, starting with unchanged C10 weights, direct and structured readouts give .34650 and .40707 regret against .26609 whole. With H10 these become .33689 and .40406 against .26618. The failure already appears when no encoder or forward-model parameter can change.

\newpage

## 8. CPA specificity and uncertainty

Define $R$ as the seed-level mean regret. The primary specificity contrast is $R_{CS}-R_{HS}$. The interaction subtracts the old matched difference $R_{C10}-R_{H10}$. Negative values favor CPA. For object readout, positive values favor CPA. The model comparison preserves matched commands, data, initialization and budget. Head sizes agree in each matched pair.

![](figures/04_effects.pdf){width=99%}

**Figure 3.** First-choice regret and success. Of 1,536 balanced banks, 574 contain a success and 19.01% have all candidates tied. Conditional success averages within-seed feasible fractions. The original primary denominator includes all banks.

| Contrast | Estimate | Simultaneous 95% interval |
|:---|---:|---:|
| Object CS minus H1 | +.01458 | [−.03109, .06025] |
| Object CS minus HS | +.01239 | [−.00344, .02823] |
| Regret CS minus H1 | +.11626 | [.08107, .15144] |
| Regret CS minus HS | +.00944 | [−.00651, .02540] |
| Regret interaction | +.01005 | [−.00528, .02538] |
| Regret CS minus C10 | +.12740 | [.09590, .15889] |
| Regret CS minus CD | +.05626 | [.01735, .09518] |
| Success CS minus HS | −.59 pp | [−1.24, .07] pp |
| Regret CS minus own whole | +.12242 | [.08498, .15986] |

**Inference.** The unit is the training seed. Draw 30,000 shared multinomial resamples of 16 seeds and compute the 95th percentile of the maximum absolute centered contrast divided by its original standard error across these nine rows. Intervals use that multiplier. These are exploratory simultaneous bands, with a reporting family assembled during analysis. They have no confirmatory status. The pointwise interval for object CS minus HS is [.00178, .02480]. Its apparent advantage weakens under simultaneous reporting and arm matching. A weak point estimate or overlapping interval cannot establish equivalence.

\newpage

## 9. The selected action exposes a cost prediction error

Keep CS fixed and change only the final scoring rule. On the same 1,536 banks, whole-code regret is .26797. Therefore
$$
.39039-.26299=(.39039-.26797)+(.26797-.26299).
$$
The .12242 scoring change accounts for about 96% of the .12740 difference along this comparison path. The remaining .00498 has a paired pointwise interval [−.00426, .01502]. This algebra conditions on a particular order of interventions. It gives no architecture-independent causal fraction.

![](figures/02_cost.pdf){width=99%}

**Figure 4.** Ranking diagnostic on fresh development seeds. Each cost is centered by its candidate-bank average. References use 128 independent noisy continuations per action from the true start. For the even and odd decomposition we reflect the noisy requested goal about the observed start, as in training. The physical goal reversal on the next page instead keeps goal sensor noise fixed.

On selected actions the estimated even component was −.01106 and the reference was +.08084. Estimated directional credit was +.14647 against +.07533. Errors in the two terms have opposite signs and amplify one another in their difference. Predicted net change was −.15753. Projected change was +.00551 and expected physical change +.03959, with pointwise paired 95% interval [.02340, .05728] for the latter. Some lower-ranked actions are better on average. Rank itself is a post-selection diagnostic.

Replacing only the even component by its privileged expectation gives .21630 regret, replacing only the directional component gives .20454, and replacing both gives .09599. Physical expected ranking gives .07345. These replacements also restore missing start information. They are diagnostics with privileged access.

**Shortcut and support checks.** Zeroing the rollout start while retaining the encoded goal difference and commands leaves 72.79% of choices unchanged and gives .38973 regret. Start information can still enter through the goal difference. Nearly 99.94% of projected goal lengths fall in the training range but the mean off-plane norm is .398. Using clean physical offsets gives .34412. Returning goals to the first training plane at length .50 gives .40806. Neither single perturbation closes the deficit.

\newpage

## 10. Why more goal sensitivity can hurt

For each original and opposing physical goal choose an action, compute the mean oracle-relative regret $R$ across both goals, and swap the two selected actions to obtain $S$. Write $P=(R+S)/2$ and $B=(S-R)/2$. The exact identity $R=P-B$ separates the cost of the chosen pair under random assignment from the credit for assigning each action correctly. Oracle subtraction cancels in $B$. These are realized physical diagnostics on two actions. The training loss uses one candidate and observation-space offsets.

![](figures/05_mechanism.pdf){width=99%}

**Figure 5.** Assignment and pair quality, followed by physical regret for each start condition. The natural-start sample is separate. Its contact frequency is close to that of the simulator, and 47.33% of its banks tie. The balanced condition deliberately oversamples contact.

Against C10, CS gains .02686 assignment credit (pointwise interval [.00718, .04487]) but pays .15531 more pair cost [.13710, .17382]. Mirrored regret rises .12846 [.10839, .15011]. Correct-goal benefit $2B$ remains positive. Optimizing directional response alone would miss the loss in pair quality.

| Evaluation | C10 | CD | CS |
|:---|---:|---:|---:|
| Contact | .47567 | .6662 | .82852 |
| Near | .24919 | .2758 | .27920 |
| Far | .06411 | .0604 | .06345 |
| Natural | .08484 | .1038 | .10928 |
| Mean arm displacement | .31675 | .8530 | 1.27377 |

Mean movement rises .95703 [.89813, 1.01092] against C10. Extra movement is associated with higher cost, particularly in contact. It is not a causal estimate of a movement penalty. Both structured learners move far more than the original models. A relative safeguard against HS alone consequently passes even while absolute behavior worsens.

\newpage

## 11. Paired physical examples and robustness

![](figures/06_paths.pdf){width=99%}

**Figure 6.** Identical start, candidate commands, noise and CS weights. Each panel is the lexicographically first contact example with the indicated discordance. Circle radius is .20. In the first example the structured choice finishes .13 away. In the second it drives the object 1.76 from the goal. Contact occurs before a step. Dashed motion shows why trajectory magnitude matters.

There are 512 contact starts. Structured scoring gains nine successes and loses 27 relative to whole-code scoring. Across all 1,536 starts it gains 12 and loses 39. No bank succeeds under both policies. This last observation depends on the low success counts.

| Condition | HS object | CS object | C10 regret | HS regret | CS regret | CS failures |
|:---|---:|---:|---:|---:|---:|---:|
| Width three | .388 | .401 | .263 | .381 | .390 | 0/16 |
| Width four | .995 | .995 | .262 | .374 | .374 | 0/16 |
| Standard three | .620 | .630 | .265 | .409 | .413 | 0/16 |
| Persistent background | .798 | .385 | .269 | .380 | .399 | 8/16 |
| Second slow actuator | −.204 | −.201 | .267 | .267 | .272 | 5/16 |
| No contact | .385 | .384 | .000 | .000 | .000 | 0/16 |

The same seeds recur. Both width-four learners achieve joint readability on all seeds. The scorer still fails despite high readout. For persistent background, eight CS runs stall and one of these also exceeds the audit threshold. For a second slow actuator, 14/16 seeds abstain and five CS runs stall. Negative probe scores mean prediction worse than a mean reference. No-contact banks all tie and no evaluated action succeeds. Zero regret there conveys no control skill.

\newpage

## 12. Preservation, stopping and claims

**Guard sensitivity.** The following rows hold seeds fixed and vary allowed deviation of protected scores. The two extra levels were specified as diagnostic checks after the primary failure.

| Guard | HS arm | CS arm | HS object | CS object | HS regret | CS regret |
|:---|---:|---:|---:|---:|---:|---:|
| .0075 | .9671 | .9596 | .3719 | .3825 | .3759 | .3897 |
| .0150 | .9616 | .9509 | .3882 | .4006 | .3809 | .3904 |
| .0250 | .9544 | .9412 | .4057 | .4194 | .3828 | .3914 |

Both learners exceed the independent .03 audit on one seed at .025. Twelve seeds have overlapping arm ranges. Linear interpolation across guard settings to each overlap midpoint yields mean CS minus HS object +.00032 and regret +.00420. Excluding four nonoverlapping seeds and matching on learned performance can bias this comparison. No interpolated policy was deployed. Zero primary CS failures in 16 seeds still allows a one-sided 95% upper failure probability of 17.1% under independent Bernoulli sampling.

**Compute.** The synchronized budget run reached 400 HS steps in 15.13 s and 380 CS steps in 15.01 s. Regrets were .38671 and .38941. Each pair uses its common prefix. Timing excludes setup and target estimation. The 450-step main batches took 21.3 s (six H arms) and 21.9 s (eight C arms) across all seeds. Batch seconds cannot be interpreted as single-model latencies. Training used one NVIDIA L20Y with physical UUID verified on every launch. There were 240 primary continuations, 400 stress continuations, 32 timing continuations, 64 guard sensitivities and 64 frozen readouts. The 800 fits reuse 16 new and 16 archived training seeds.

**Development decision.** Five of 14 grouped checks failed. Object gain missed +.10 and CS did not beat C00 in object readout. Regret missed the .020 improvement over H1 and the matched superiority rule. Success fell below HS. The arm and geometry margins passed, but equal zero joint recovery is a weak pass. The normalized contact error fell from .87250 to .83852 while free error rose .01105. Neither change ensured good rankings. All planned primary results are reported. Seeds 11300–11331 and 11400–11655 remain unused.

**Research conclusion.** Conditional moments can isolate a switched response under explicit assumptions. A stationary arm-only solution can acquire negative profiled curvature. These facts do not imply that training escapes a low-information state, that retained information calibrates action costs, or that a greedy planner uses it well. Preserve the original mechanism question. Retain whole-code C10 and H10 as controls and reject the current learned decision head for visual training. Evidence for a CPA-specific performance claim remains insufficient.
