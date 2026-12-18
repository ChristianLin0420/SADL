---
title: "Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment"
date: "Synthetic methods and evidence · 18 December 2026"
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

A robot arm responds to almost every command. A manipulated object responds intermittently. A latent model can concentrate its capacity on the arm or retain the object and still underuse it in prediction. We investigate whether learning to preserve and forecast a common conditional target addresses both problems. We estimate persistent action effects from randomized trajectories, use them to define fixed readout targets and train the actual predictor on centered action responses. We derive a local curvature result, an unbiased two-probe gradient estimator and a diagnostic that separates goal assignment from the quality of the actions selected.

In 32 calibration seeds, the proposed combination improves object readout by .019 over ordinary one-step alignment. Normalized contact error falls .039. Regret falls only .0032 against a .020 target. With an identical predictor and both losses, the incremental object effect of conditional alignment is −.0006. The model assigns actions more effectively to opposing goals but selects a pair with higher average cost. A previously collapsed cohort recovers rapidly with ordinary continuation. These results constrain a claim of reliable recovery and control improvement.

**Review decision.** None of the four combined settings met development requirements. We retained 32 calibration seeds for a diagnostic audit of one fixed setting. The reserved confirmation population remains unopened. No visual training was run. This is a synthetic research report. The title states the research objective.

## Motivation and prior evidence

One-step PEIRA with sliced variance regularization (H1) is our reference. CPA subtracts alignment attributable to previous commands. Our prior normalized response reward weakened CPA's incremental object advantage from .0362 to .0030. Earlier PushT and Cube trials used other objectives. Shared lift proposals and fallback replay limitations preclude crediting those results to this learner.

A related question in [INTACT](https://arxiv.org/abs/2607.26056) concerns using local transitions and goals to learn an inverse action mapping. We keep a forward model and score the same candidate sequences for all methods. This paper was supplied after the design was recorded and served as context only. The parent branch contains the previous derivations and experimental record at [db95112](https://github.com/ChristianLin0420/SADL/tree/db9511203d35d177e209c0c2cd9f7d3355d6a644/docs/mh_peira/conditional/response).

\newpage

## 1. How much error can a predictor address?

Use the first 32 archived seeds, 9400–9431, from each of two conditions as exploratory data. For each start, use the archived 32 five-command sequences and the same goal observation. Compare five ways to score them. A sixth score uses the realized physical distance and therefore has zero regret by construction.

- **Learned** rolls out the saved model from a noisy observation.
- **Mean code** simulates 32 independent continuations per candidate from the true starting state. Compute distance from the average encoded endpoint to the observed goal.
- **Mean cost** averages 32 latent distances. Nonlinearity of distance can change the ordering.
- **Realized** encodes the actual endpoint without future sensor noise. This includes hindsight.
- **Mean physical** ranks by mean object distance across the independent continuations. Evaluate the winner on separate noise. Even this reference pays for unpredictable shocks and finite Monte Carlo sampling.

![](figures/01_paths.pdf){width=100%}

**Figure 1.** Left, the original score. Right, replace the whole-code distance with the distance through a training-derived linear readout. Reference paths have true-state access. Realized endpoints and planning continuations share no innovation draws. All learned whole-code mean regrets per seed reproduced within $10^{-6}$.

At width three, checked CPA with an interaction head scores .26046 regret. Mean code yields .18525, mean cost .18167 and realized code .16340. Expected physical ranking yields .07112. At width four, checked CPA without the head scores .28237, .13248 for mean code and .08656 for realized code. The true start removes initial-state uncertainty and all conditional estimates are finite. These gaps cannot be assigned entirely to the predictor. The alternative learned target scorer actually increases width-three regret to .30082. We keep the original score primary.

**Capacity.** For centered observations $X$ and unit-column-norm centered arm and object targets $T$, set $P_X=XX^+$ and $D_t=\mathrm{diag}(\sqrt t,\sqrt t,1,1)$. Projection onto any width-$k$ linear code lies inside the observation span. The maximal weighted sum of projected target energies is the sum of the largest $k$ squared singular values of $P_XTD_t$. Hence $tA+O\le \frac12\sum_{i\le k}\lambda_i(D_t T^\top P_X T D_t)$ for mean arm and object readout $A,O$. On 16 development seeds the optimistic ceiling averages .676 at arm .97. This leaves room for the stated +.10 target. It gives no guarantee of reaching that ceiling.

\newpage

## 2. A target for persistent conditional effects

Let $x_t=M s_t+\nu_t$, and let coordinate block $i$ evolve as
$$
 s_{i,t+1}=p_i s_{i,t}+c_i(s_t)B_i a_t+\epsilon_{i,t}.
$$
The state, switches and centered feature vector $\phi_t$ are available before $a_t$. In the simulator each new command has conditional mean zero and identity covariance given all preceding variables. Innovations and observation errors are orthogonal to the source command conditional on the pre-command variables. For horizon $h\ge1$ define
$$
 K_{h,j}=E[\phi_{t,j}(x_{t+h}-x_t)a_t^\top]
 =\sum_i p_i^{h-1} E[\phi_{t,j} c_i]M_i B_i.
$$

**Proof.** Expand each recurrence for $h$ steps. Drift and initial observation terms vanish by conditional centering. For each later command, condition just before it occurs. Its switch, the source command and the feature are then fixed, and its conditional expectation is zero. The source term contributes the identity command covariance and persists for $h-1$ steps. Constant response vanishes under exact feature centering. This argument concerns a population moment. It does not differentiate a discontinuous contact trajectory.

With only one switched actuator at persistence $p>0$, concatenate moment blocks across features to obtain $K_5=p^4 K_1$. The population symmetric cross product is $p^4K_1K_1^\top$. Its range equals the switched response span when the actuator has full output rank and at least one feature correlates with the switch. The object retains $.995^4=.98015$ at five steps. A fast nuisance retains $.2^4=.0016$. With multiple switches there are cross terms. A second equally persistent switched actuator cannot generally be distinguished by horizon alone. A feedback policy, a hidden switch independent of the features, or a camera that moves with commands can invalidate identification.

**Stability.** In one fixed whitened coordinate system write the rank-two population product as $S$ with second eigenvalue $\gamma>0$ and perturbation $E$. The estimated leading two eigenvalues are at least $\gamma-\|E\|_2$ by the variational principle. Project the perturbed eigenvector equation onto the null space of $S$ to obtain
$$
 \|\sin\Theta\|_2\le\|E\|_2/(\gamma-\|E\|_2).
$$
This is useful for $\|E\|_2<\gamma/2$. Mapping filters back can amplify error if whitening is ill conditioned. We therefore measure reproducibility after the transformation. Shared preprocessing, finite centering and temporal dependence prevent interpreting the screen as a calibrated significance test.

\newpage

## 3. Estimation and the local objective

Use a separate 64-episode preliminary sample to obtain eight observation principal components, a fixed rotation of standardized scores and the last command, 55 quadratic features, means and a one-step residual whitening matrix. Fit each horizon's increment on current scores and the current action. Subtract that fit and use the same residual whitening at both horizons. If centering misses by $\delta_j$, the shift in a residual moment is $\delta_j E[r_h a^\top]$. The variance reduction from subtracting the fitted command term can reduce this bias. On 128 reference episodes per calibration seed, the plug-in norm of this shift averaged .01856 at one step and .05516 at five. These noisy estimates include reference sampling error.

Each of two independent 256-episode folds is divided into halves A and B. Form
$$
 \hat S=\tfrac12\left[\operatorname{sym}(\hat K_{1,A}\hat K_{5,B}^\top)+
 \operatorname{sym}(\hat K_{1,B}\hat K_{5,A}^\top)\right].
$$
Here $\operatorname{sym}(V)=(V+V^\top)/2$. Independence removes the within-half noise cross term conditional on the preliminary sample. Convert the top two eigenvectors to observation filters via the transpose of the PCA and whitening map. Orthonormalize to obtain $U$. A filter is a covector. Mapping it back as a state displacement changes the metric. Comparisons to the earlier reward therefore confound metric choice and supervision.

Require each fold's post-transform two-half overlap to exceed .50 and its second eigenvalue to exceed zero and the 95th percentile of 20 episode shifts. If either fails, disable both losses. All 16 primary development seeds passed. All 16 no-contact seeds abstained. Stable discovery passed the screen for 31 of 32 calibration seeds. The target uses observations and actions only. Physical labels define the environment and biased initialization and are used for evaluation and development selection.

![](figures/02_targets.pdf){width=99%}

**Figure 2.** Fast and slow refer to added switched nuisance actuators. The single-horizon filter had greater average object overlap than the cross-horizon filter on the primary development sample. The slow nuisance is a counterexample. In the right panel the dashed marker is the fixed diagnostic retention weight. The curvature analysis concerns a separate, idealized model.

\newpage

## 4. Retention and stability of the incumbent

For column encoder $W$, fixed target $U$ and observation covariance $C_f$ on fold $f$, solve
$$
 D_f=(W^\top C_fW+\lambda_D I)^{-1} W^\top C_fU_f,\qquad \lambda_D=.001.
$$
Alternate folds each update. Freeze $D_f$ while penalizing $\mathrm{tr}[(WD_f-U_f)^\top C_{1-f}(WD_f-U_f)]/2$. This is a two-coordinate mean squared error with centered intercepts. Targets and readouts from a fold are paired so arbitrary orthogonal basis rotations cancel. Supervise dynamics on separate windows.

For adjacent latent views $X,Y$ with $n$ rows, previous-command design $H$, define $R=I-HH^+$ for CPA or $I$ for H1. Let $S=(X^\top RY+Y^\top RX)/n$, $N=(X^\top X+Y^\top Y)/n$ and $Q=(N+\lambda I)^{-1}$. Add $\alpha[-\mathrm{tr}(SQ)+\lambda\mathrm{tr}(N)]/2$ to action prediction MSE and sliced variance regularization. Both temporal views receive gradients. Only the lagged cross moment is conditioned. The analytic result uses exact moments. Moving-average training, detached alternating fits and constrained optimizer updates need separate checks.

**Restricted proposition.** Let $u'=pu+\beta a+e$ and $o'=qo+\xi$ be independent stationary unit modes with independent, standardized commands and innovations of variances $1-p^2-\beta^2$ and $1-q^2$. Set $z=s(u\cos\theta+o\sin\theta)$, $0<s<1$, predict $bz+da$, and assume an externally supplied object target. This independent model would not itself generate a switched response target. The residual arm lag with $h$ previous commands is $r=p(1-\beta^2\sum_{j<h}p^{2j})$, by subtracting the products of the projected command coefficients.

Write $v=\sin^2\theta$. Optimizing the predictor gives $b=p+(q-p)v$ and $d=s\beta\cos\theta$. Completing the scalar ridge square gives profiled retention $1-s^2v/(s^2+\lambda_D)$. The scalar objective at weight $w$ becomes
$$
 s^2[1-(p+(q-p)v)^2-\beta^2(1-v)]+(1-s)^2
 +\alpha s^2[\lambda-(r+(q-r)v)/(2s^2+\lambda)]
 +w[1-s^2v/(s^2+\lambda_D)].
$$
At the arm, the radial derivative divided by $2s$ is
$1-p^2-\beta^2+\alpha\lambda-\alpha\lambda r/(2s^2+\lambda)^2+1-1/s$.
The angular derivative vanishes. Evenness makes angular mixed derivatives with the scale and predictor zero. At a positive radial minimum, the positive predictor block and its radial Schur complement establish stability in those directions.

\newpage

## 5. When retention changes curvature

Differentiating the profiled objective gives
$$
 \kappa=2s^2\left[\beta^2-2p(q-p)-\frac{\alpha(q-r)}{2s^2+\lambda}
 -\frac{w}{s^2+\lambda_D}\right].
$$
A negative direction is feasible at an interior point. An active constraint may exclude it. Positive curvature with the positive complementary block gives a local minimum in this model. A zero value is inconclusive. For $p=.90,q=.95,\beta=.40,\alpha=\lambda=.10$ the critical weights are .06271 for H1 and .03088 for ten-command CPA. At $w=.05$, H1 curvature is +.02539 and CPA curvature is −.03421. The CPA radial-predictor block has minimum eigenvalue 1.377 and the gradient norm is below $2\times10^{-14}$. Central differences at $10^{-4}$ agree within $10^{-6}$ across 24 cases.

For target $o+\delta u$, the profile has a mixed term. At the adjusted radial root the angular gradient becomes $-2w\delta s^2/(s^2+\lambda_D)$. It is about −.01998 at $\delta=.2,w=.05$ for CPA. The arm then fails stationarity. At exact absence with an orthogonal target the fitted decoder is zero. A step with a frozen zero decoder has no retention gradient and its fixed-decoder angular curvature stays at the base value. Refitting on the same population gives the profile gradient by the envelope identity, yet an exactly stationary iterate still needs a perturbation. Cross-fitting, active guards and nonzero initialization matter in practice. No universal escape theorem follows.

## 6. Predictive use and the policy of action sampling

For each logged sequence $A$ and $h\in\{1,5\}$ let $q(A)=D^\top F_\psi^{(h)}(z_t,A)$ and $T=U^\top x_{t+h}-b_h(x_t)$. The baseline is the preliminary linear forecast with the direct command coefficient set to zero. Draw two independent command sequences $A',A''$ from the known distribution and average both horizons with equal weight. The loss contribution for each horizon is
$$
 (q(A)-q(A')-T)^\top(q(A)-q(A'')-T)/2 .
$$
The divisor averages over the two target coordinates. We detach the starting code and readout for this term. The actual deployed predictor receives gradients through the rollout. Encoder changes can still arise through later prediction gradients, common clipping and checked-step acceptance. The complete update is therefore a routed training rule. It does not follow the gradient of the fully profiled, undetached energy.


\newpage

### Identification of what the predictor uses

Conditional on the logged transition and current model, each independent probe has mean $\bar q=E_{A'}q(A')$. The expectation of the cross product equals $\|q(A)-\bar q-T\|^2/2$. Using the same probe on both sides adds half its total conditional variance. Under dominated differentiation the independent-probe gradient is unbiased for the centered loss in the predictor parameters. Exact enumeration with three commands verified both the value and gradient. The sampled cross product may be negative.

With $Z=z_t$ and independent randomized actions, the best centered forecast is
$$
g^*(Z,A)=E[y_{t+h}\mid Z,A]-E[y_{t+h}\mid Z].
$$
Indeed, the centered forecast space is orthogonal to any function of $Z$. The pre-command baseline satisfies $E[b_h(x_t)\mid Z,A]=E[b_h(x_t)\mid Z]$ and projects to zero. Subtracting the conditional mean therefore gives the orthogonal projection. Squared risk decomposes as irreducible residual plus $E\|g-g^*\|^2$. A predictor that ignores commands has centered output zero and loses $E\|g^*\|^2$ before normalization. If the code discards the switch, conditional expectation averages over switches. Incomplete predictor capacity and finite fits can further reduce the improvement. A misspecified probe distribution with mean error $e$ shifts a squared error by at most $2\|e\|\|g-T\|+\|e\|^2$.

**Bridge to decisions.** If the estimated cost differs from the intended cost by at most $\epsilon$ for every candidate, the selected candidate's excess cost is at most $2\epsilon$. Add and subtract estimated costs at the selected and optimal candidates and use optimality under the estimate. For latent terminal distance, the reverse triangle inequality bounds distance error by endpoint error plus goal encoding error in the same norm. Moving to physical distance adds twice a uniform metric mismatch bound. Mean response error provides neither uniform bound. Regret against a realized oracle also includes unpredictable innovations.

### Protocol and stopping rule

Training uses physical GPU 0, 17-frame windows with ten extra history steps, batch 24, Adam .003 and 64 sliced directions. Each seed shares the same 150-update H1 prefix on 32 episodes, optimizer state and 450 continuation decisions on those episodes plus 320 others. Two independent training guard folds limit prefix-score loss to .015. A held audit above .03 or rejection of at least 5% of updates flags failure. All failures stay in the tables. Model selection uses validation data. Labels do not enter the auxiliary targets, losses or deployment score.

\newpage

## 7. Development, calibration and capacity

The primary state has two arm, two object and four nuisance coordinates. The arm persists at .92 and the object at .995. Both action coefficients are .35. Object motion requires contact, calibrated to about 5% on training simulations. Noisy observations mix all eight modes into 32 dimensions. The biased encoder allocates 99% of initial state-projection energy to the arm. Bias alone does not certify prior object loss.

The seed audit found no overlap of 304 reserved IDs with 1,124 documented or reserved prior IDs. On 16 development seeds (11000–11015), test retention weights .05 and .25 and use weights 1 and 4, plus each zero-weight ablation. Require +.10 object readout and .020 lower regret over ordinary H1, improvements over matched H1 and CPA with the head, preservation, response, and goal criteria. The development baseline had .42467 object readout and .27979 regret. The best combined choice by regret reached .44801 and .27136. All four combinations failed both magnitude requirements. The diagnostic choice is .05 and 1. No fresh confirmation was launched.

![](figures/03_capacity.pdf){width=99%}

**Figure 3.** At width three, high arm readout and a high joint success rate remain hard to combine. Light03 is an unguarded low-weight comparator. On the right the recovery curves nearly coincide. Recovery is measured on new episodes for previously selected width-four models.

At calibration (11100–11131), the combined model's arm readout fell .01821 and arm geometry .03393 relative to H1. Both means meet the .05 margins. The mean distance to the linear capacity ceiling increased .00617 [−.00667, .02004]. At a matched mean arm score, interpolations between H1 and the two unguarded CPA controls gave candidate differences of −.00107 and −.00128 in object readout. These were fitted on the same calibration sample and are exploratory. No calibrated policy was evaluated on confirmation seeds.

Zero of 32 combined models had an audit violation or stall. The one-sided exact 95% upper bound is 8.94%, insufficient to certify a failure rate below 5%. Zero reached the .70 joint readout threshold. The independent 256-episode probe gives a small object advantage of .01367 [.00946, .01834] over H1.

\newpage

## 8. Which change earns the gain?

The ordinary H1 reference lacks the new interaction head. H and C with two digits denote protected H1 and CPA with identical quadratic code–command interaction heads. The first digit enables retention and the second enables centered prediction. All measurements below use the fixed 32-seed calibration cohort.

| Model | Arm | Object | Contact error | Free error | Regret | Goal benefit |
|:--|--:|--:|--:|--:|--:|--:|
| H1 | .9795 | .4199 | .8133 | .0362 | .27263 | −.00211 |
| H00 | .9809 | .4155 | .7894 | .0357 | .26323 | .00871 |
| H10 | .9646 | .4418 | .7743 | .0488 | .26222 | .01528 |
| H01 | .9678 | .4304 | .7761 | .0373 | .27141 | .01708 |
| H11 | .9650 | .4395 | .7747 | .0380 | .26838 | .02143 |
| C00 | .9573 | .4342 | .7873 | .0511 | .26506 | .01351 |
| C10 | .9600 | .4412 | .7738 | .0508 | .26503 | .01572 |
| C01 | .9579 | .4338 | .7845 | .0387 | .26879 | .02402 |
| C11 | .9613 | .4389 | .7745 | .0385 | .26946 | .02591 |

![](figures/04_factorial.pdf){width=99%}

**Figure 4.** Paired effects of adding retention, then predictive use. C11 versus H11 isolates alignment with both terms enabled. Each comparison holds common actions and initial states fixed. Intervals resample whole training seeds 10,000 times. All intervals in this report are descriptive and unadjusted. They do not support confirmatory superiority claims.

The CPA object advantage over H1 with a matched head decreases from .01876 [.00965, .02785] to −.00060 [−.00709, .00632] after adding both terms. The difference of these differences is −.01936 [−.02967, −.00933]. The within-CPA interaction between the two terms is −.00183 on object readout and +.00071 on regret. There is no positive complementarity on these outcomes. Relative to H1, C11 raises object readout .01896 [.00633, .03183] and changes regret by −.00317 [−.01160, .00523].

\newpage

## 9. Does the model use the recovered information?

![](figures/05_response.pdf){width=99%}

**Figure 5.** At a fixed noisy observation, perturb each command component by $\pm.01$ and decode the predicted object through the fitted linear probe. The simulator Jacobian is $.35cI$ at source contact $c$. Plot squared Frobenius discrepancy divided by .245. The dashed reference lacks an interaction head.

C11 reduces contact error by .03877 [.01965, .05807] versus ordinary H1. Free-motion error increases .00232 [−.00252, .00695]. Against H11, the contact advantage is only .00016 with a paired difference interval [−.00860, .00795]. Five-step object prediction changes by −.00673 [−.02230, .00935] versus H1. The direct target-distance scorer raises C11 regret from .26946 to .3208.

**Controlled interventions.** With the 16 development encoders frozen, predictive use improves correct-goal benefit from .01203 to .01879, while regret increases from .26560 to .26926. The joint experiment can indirectly change encoders through the prediction objective even though the centered term detaches its input. With both terms on, shifting histories gives .43970 object readout and .26823 regret. Shifting commands during target construction gives .4146 and .2881. The latter shift is a negative control for the target, with activation fixed to the ordinary screen. The single-horizon target gives .44115 and .27183. A generic PCA target gives .4344 and .2652. Full-score protection gives .4376 and .2714. The earlier reward with a matched head gives .4197 and .2667. The observed pattern rules out crediting all improvements to the proposed conditioning or horizon choice.

**Compute.** At 450 updates the two individual implementations took 15.8 and 17.0 seconds, outside the planned 5% equality margin. A separate continuation-only timing check stopped every five updates against a common 15-second budget. H11 ran 435 updates in 15.07 seconds and C11 ran 410 in 15.19. Regret was .26963 versus .27136. The comparison excludes common setup and uses one order on a shared GPU. Timing is descriptive. All primary results retain their fixed step count.

\newpage

## 10. Why better goal assignment can coexist with worse regret

Every calibration seed supplies 32 contact, 32 near-miss and 32 far starts. The near-miss band is .25 beyond the contact boundary. Construct a goal .50 away in object space and its mirror. Keep start, sensor noise, arm and distractors fixed. Score the same 32 five-command sequences using whole-code terminal distance. Execute all with common innovations. Physical regret is excess object distance over the best candidate. The primary result includes all ties, uses the original goal and weights the three starting strata equally. This is a balanced open-loop decision problem.

Let $R$ be mean regret when the two selected sequences are assigned to their requested goals and $S$ the mean after swapping them. Define pair cost $P=(R+S)/2$, assignment credit $B=(S-R)/2$ and correct-goal benefit $2B$. Substitution gives $R=P-B$. Random assignment holds the chosen pair fixed. Thus a model can improve assignment while choosing a more costly pair.

![](figures/06_goals.pdf){width=99%}

**Figure 6.** Left, paired differences on the two mirrored goals. Right, physical success on the original goals. Success means distance at most .20. Candidates reach the success region in 35.84% of banks. All candidates tie for 17.06%.

Against C00, C11 gains .00620 [.00083, .01184] in assignment credit while pair cost increases .00989 [.00410, .01670]. Mirrored regret therefore increases .00369 [−.00333, .01057]. Against H11 the extra credit is .00224 and the cost rises .00318. This accounting is exact on the paired sample. It does not identify a causal explanation for why the model chose that pair.

Ordinary success increases from 1.86% for H1 to 2.31% for C11, a .46 percentage point change [−.10, 1.04]. Mean arm displacement increases .06975 [.04930, .09412]. More responsive choices can carry meaningful movement costs. The whole-code scorer also values the arm and nuisance coordinates. An auxiliary response gain alone therefore provides no guarantee of lower physical regret.

**Natural starts.** On a separate 96 uniformly sampled starts per calibration seed, contact prevalence is 5.70%, 49.09% of banks tie and oracle coverage is 11.10%. Regret is .09191 for C11, .08766 for H11 and .08830 for ordinary H1. This secondary check offers no downstream advantage.

\newpage

## 11. Recovery, counterexamples and decision

**Verified post-collapse cohort.** We checked each archived donor against its validation trajectory, original model identity and bank digest. All 68 originally had object readout at least .70, then two consecutive sub-.70 object checks with arm readout at least .70. On fresh diagnostic episodes the initial mean was .5094 and 61 still fell below .70. Retain all 68. Continue from each archived model and Adam state with identical data across methods. The wider code makes the benchmark nearly saturated by the first 50-update check. H1 alone reaches .99463 mean object readout at that point. This resolution cannot establish relative recovery speed.

All nine methods reach 68/68 joint readability by update 450. H1 regret is .25154, H11 .24415, C00 .2292 and C11 .2447. C11 changes regret by −.00681 [−.01337, −.00020] versus H1 and +.00059 [−.00298, .00427] versus H11. It does worse than C00 by .01549 [.00905, .02206]. This cohort is historical and selection-conditioned. Recovery with a common continuation cannot be attributed to the proposed terms.

**Stress tests, 16 paired development seeds per row.** The same seed IDs recur across settings. The two new terms were fixed before these comparisons.

| Setting | H1 object | H11 object | C11 object | C11 joint | C11 stalls | C11−H1 regret |
|:--|--:|--:|--:|--:|--:|--:|
| Biased four | .9953 | .9953 | .9953 | 16 | 0 | −.0054 |
| Standard six | .9950 | .9950 | .9950 | 16 | 0 | −.0006 |
| Standard three | .4951 | .5367 | .5315 | 1 | 0 | +.0200 |
| Persistent background | −.1073 | .6570 | .1110 | 3 | 10 | +.0215 |
| Fast actuator | .4251 | .4499 | .4487 | 1 | 0 | −.0090 |
| Slow actuator | −.2732 | −.2827 | −.2666 | 0 | 3 | +.0226 |
| No contact | .2575 | .2572 | .2565 | 0 | 0 | .0000 |

A second switched actuator with persistence .995 is an explicit identifiability failure. The screen activates on 3 of 16 seeds. On the no-contact control it activates on none. With persistent background, substantial average content recovery coexists with rejection stalls. Negative readout means a probe performs worse than the evaluation-mean reference.

**Decision.** Stop here. The theory describes a restricted way to destabilize an incumbent. The measurements separate retained content, local command response, and choice quality. They do not demonstrate reliable CPA-specific recovery and downstream superiority. The combined method misses both development thresholds, so confirmation and visual transfer remain pending. The complete release includes 2,692 continuations, including diagnostic repeats, and the individual failures. These are not 2,692 independent seeds.
