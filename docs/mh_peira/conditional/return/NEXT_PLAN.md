# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

**Proposal for review after e130e41.** The following study is prospective. Only the descriptive archive audit has been run. Keep the released controller as the default. Do not promote the previous loss. No Cube training before review of an independent PushT result.

## 1. Separate the source of improvement from the mechanism

The previous [study](README.md) found that the blind training error 0.509 passed the 0.55 interaction budget. Unrestricted CPA lost 171 baseline wins while rescuing 63, and validation selected no switches. The simplest explanation of the more promising learned-actor result deserves a direct check.

Use U for the value of sampling uniformly within each accessible menu, S for the scored choice and O for the best measured choice. A change of menu alters S by exactly ΔU + Δ(S−U). Report release, U, S−U, O−S, rescue and harm. The identity is descriptive. A changing S−U also reflects different opportunity and difficulty. A true incremental comparison keeps the menu fixed.

| Prior native 3072, 512 common starts | Reference plus transforms | Eight learned actors |
|---|---:|---:|
| Uniform expected success U | 63.53% | 84.89% |
| Release | 86.52% | 86.52% |
| Raw CPA, scorer 3072 | 80.86% | 86.72% |
| Raw CPA minus uniform | +17.33 pp | +1.83 pp |
| MSE, scorer 3072 | 83.01% | 88.87% |
| Oracle O | 94.73% | 91.41% |
| Menus with both a success and a failure | 384 | 90 |

On the shifted learned-actor bank only 4/256 pairs required distinct successful actor indices. The independent versus shared-index oracle gap was 0.78 points. At identical actor index, two observations generally produce different physical actions. A claim about physical action interactions needs actual crossed plans. These are exploratory panels used in design. [Audit](opportunity.csv) · [Scored transforms](scores.csv) · [Scored actors](learned.csv). Recompute the menu audit with `python3 -B -m experiments.cpa_return.opportunity` from the review checkout, using the previous sibling archive.

**Hypothesis.** A visual feature direction missing from the incumbent representation can improve a frozen predictor's decisions on natural states and paired interventions, and correct feature correspondence explains part of the gain. Test whether a limited number of latent directions can achieve those objectives simultaneously. A failure to find a usable direction is a useful stopping result.

## 2. Derive a testable representation update

Let x contain only available history and goal. Fix a menu of feasible plans, including the reference, at one commitment. The return vector Y in [0,1]^K comes from executing each plan with the same specified continuation. A future policy change requires new measurements. Let b(x) be baseline logits and π₀ = softmax(b). Estimate b on training folds with a strong frozen-code reader. Freeze it before estimating a visual update, or use a prespecified release-biased finite logit prior. A deterministic release is a separate comparator.

Let φ(x) be a bounded earlier visual feature, normalized to norm ≤1. The latent is z. Write into the same latent through the columns of an orthonormal matrix N satisfying PN=0 for fixed protected linear readouts P. If no protected capacity remains, record infeasibility. Let dₐ be a frozen action-dependent readout from these latent directions through the predictor, with norm ≤1. For example, use the normalized projection of the baseline rollout score's gradient with respect to z onto N. Do not provide simulator state or paired examples to the deployed encoder. Set

    z' = z + η N H φ(x)
    sₐ(η) = bₐ + η dₐᵀ H φ(x),       πη = softmax(s(η)),       ‖H‖* ≤ 1.

The nuclear norm is the sum of singular values. Train with one visual feature path shared by all actions. Freeze or stop the gradient through b, d, φ for this first update. The linearized scoring rule uses a correction in latent coordinates. Run the actual nonlinear predictor on z' as a separate required test. Only improvements surviving that substitution support a native world-model claim. Pz' = Pz exactly. This protects only the declared linear functions and does not guarantee closed-loop preservation. A gradient through φ or varying d after the update needs a fresh analysis.

**Return gradient.** Write D for the matrix of rows dₐᵀ and J(η) = E[πηᵀY]. Direct differentiation gives

    M = E[Dᵀ (diag π₀ − π₀π₀ᵀ) Y φᵀ],       J'(0) = ⟨M,H⟩.

For binary hits the coefficient of candidate a is π₀ₐ(Yₐ − π₀ᵀY). Every winning action receives a nonnegative coefficient and every losing action a nonpositive one. A row of ties contributes exactly zero. This eliminates arbitrary winner labels. There is no theorem that every winning probability increases after a shared, constrained update. Highly concentrated π₀ can give tiny gradients. Report that failure explicitly.

**Which gradients should agree?** Form three training objectives on disjoint root groups as needed.

1. J₁ is expected return on unfiltered native starts.
2. J₂ is expected return on paired interventions using only each row's accessible plans.
3. J₃ = (J₂ − Jswap)/2, where only the added φ is swapped between the paired images, keeping each row's original menu, b, D, history, goal and measured Y fixed. J₃(0)=0. This is an attribution test. Pairing must hold nuisances fixed. Include nuisance swaps and matched arbitrary pairings. A positive J₃ alone can arise from damage on swapped inputs, hence J₂ is essential.

With gᵢ = Dᵢᵀ(diag πᵢ − πᵢπᵢᵀ)Yᵢ, a two-row group's contribution to M₃ equals (g₁−g₀)(φ₁−φ₀)ᵀ/4. Both common visual content and identical action gradients cancel. No paired identity enters deployment. For object specificity, repeat on the same physical plan set under both poses and intervene on visual nuisances separately.

### Proposition A. A common improving direction and its capacity requirement

For m objectives and their matrix derivatives define

    γ = max_{‖H‖*≤1} minⱼ ⟨Mⱼ,H⟩ = min_{w∈Δₘ} ‖Σⱼ wⱼ Mⱼ‖op.

The inner minimum over indices equals the minimum over simplex mixtures. Compact convex sets and a bilinear objective allow minimax interchange. Duality between nuclear and operator norms then proves equality. Thus γ>0 exactly when zero lies outside the convex hull of the matrices. If the minimizing mixture has a simple positive top singular value, its leading outer product is the unique maximizing response and hence a saddle solution. With ties, solve the primal over the active singular subspace. An arbitrary top vector may fail another objective.

When γ>0 there exists a solution of rank at most m. Decompose an optimal H into signed unit rank-one atoms by its singular value decomposition. Its nuclear norm is one by scaling. A dual minimizer puts every positively weighted atom in its exposed maximizing face, since the weighted payoff already equals the maximum. The m-dimensional payoff vectors of these atoms lie on the hyperplane w·v=γ. Carathéodory's theorem on this affine space represents the same payoff with at most m atoms. Their convex mixture has rank ≤m. For the proposed three objectives, at most three latent update directions suffice for the **local linear problem**. This says nothing about three channels sufficing for general control. Use the minimum measured directional payoff of the actual solution for every numerical bound. A dual minimum alone is an upper bound on achievable minimum gain.

### Proposition B. Finite-step improvement and the escape mechanism

For one context write rₐ=dₐᵀHφ. Then |rₐ|≤1. Twice differentiating yields

    Jx''(η) = Eπη[(Yₐ−EπηY)(rₐ−Eπηr)²].

Its magnitude is bounded by Varπη(r) ≤ 1. Expectation, and the half difference defining J₃, preserve this bound. Therefore all objectives obey

    Jⱼ(η) − Jⱼ(0) ≥ η ⟨Mⱼ,H⟩ − η²/2,    η≥0.

For a feasible direction with minimum population payoff c>0, η=c gives gain at least c²/2. This holds for the randomized linearized policy. If actual nonlinear logits differ by at most δ in maximum norm, the extra return discrepancy is at most δ by integrating the softmax derivative and using bounded returns. Measure that error on held-out states and report the limitation of sample maxima. Greedy argmax can stay unchanged and is evaluated separately.

If an adapter is parameterized as UVᵀ and both factors are zero, both first derivatives vanish. For the rank-r solution H=U₀V₀ᵀ, moving to (tU₀,tV₀) gives each objective improvement at least t²c−t⁴/2. Thus the zero adapter admits a simultaneous second-order escape when c>0. This identifies a specific optimization obstruction. It cannot prove that ordinary JEPA training naturally encountered this stationary point. Test the ordinary one-factor-zero and standard random initializations as controls.

### Proposition C. Independent verification and the deterministic incumbent

Estimate H on training roots. On independent certification roots calculate each per-root directional derivative along this fixed H. The derivatives lie in [−1/2,1/2] by Cauchy–Schwarz since Var(Y) ≤ 1/4 and Var(r) ≤ 1 under the action distribution. This also bounds the scaled swap contrast. For independent roots, Hoeffding and a union bound give simultaneous lower bounds

    cⱼ = mean derivativeⱼ − √(log(m/α) / (2 nⱼ)).

For m=3, α=0.05 and 1,024 independent roots per objective the penalty is 0.0447. It can dominate the available signal. Determine feasibility and certification sample size from development before holding out the final data. Average all variants within each root before counting n. If the minimum cⱼ is positive the finite-step bound applies with confidence ≥1−α using that minimum as the step. If it is nonpositive, call the result uncertified. A negative lower bound is not evidence of impossibility. A separate test may still measure empirical performance. Never select H or competing model families on the certification sample. If a candidate grid is screened there, expand the correction. Use independent test data for release comparisons.

The native lower bound relative to the deterministic release additionally subtracts Vrelease−J₁(0). Unless this deficit is covered there is no guarantee against the release. For a locked policy report exact paired rescues minus harms on independent starts. The guarantee is one-intervention and distribution-specific. No repeated-replanning, unconstrained encoder-training or unseen-environment guarantee follows.

**A cheap impossibility check for greedy deployment.** Each logit can move by at most η. Thus a greedy winner whose baseline lead exceeds 2η cannot change. For binary hits, the greatest possible improvement over the frozen greedy reader is bounded by the frequency of baseline losses with a winning alternative within 2η of the baseline maximum logit. Subtract the release advantage over that reader when testing feasibility relative to release. Use 2(η+δ) with a uniform nonlinear remainder δ. For the largest allowed step, measure this ceiling on development before training. If the target already exceeds it, skip that deployment configuration. This check is separate from the stochastic return guarantee.

[Algebra checks](../../../../experiments/cpa_return/check_next_plan.py) ran locally via `python3 -B -m experiments.cpa_return.check_next_plan`. Two finite differences agreed to within 5.86×10⁻¹² on one generated example. All 202 sampled step inequalities held. The checks include a degenerate singular subspace and an example where randomized success rises from 0.2689 to 0.3100 with no change in greedy action. These are checks of formulas, not learning results.

## 3. Falsify cheaply before spending visual compute

- Verify double-precision directional derivatives by central differences and autodiff. Check the finite-step bound, rank reconstruction, primal feasibility, dual upper bound, duality gap below 1e−6 on small problems, permutation invariance, and protected readout equality. Include opposing gradients giving γ=0, a rank-one positive case, a repeated top singular value and a three-objective instance requiring a mixture. Never label numerical failure as infeasibility.
- Run controlled dynamics with two and four contexts, single and multiple winners, shared winners, action-independent nuisance, hidden information, partial history and changing contact. Vary candidate count, latent capacity and saturation. Use 20 paired model seeds, fresh roots and train/test splits by generator. Compare ordinary training, forced erasure and naturally observed loss separately. Draw learning trajectories, spectra, common derivative margins, assignment and action regret, plus arm and object readouts.
- Use the archived banks only for development. Compare a strong frozen reader against the extra feature path before any expensive fit. Log both score-only and visual gradients. If the extra feature path is uninformative or protection removes all capacity, identify which assumption failed. Reject the representation explanation if a same-budget score-only control matches it. An observed derivative or a synthetic win alone cannot authorize transfer.

## 4. One matched PushT study

Freeze two independent proposal families, the released plan with generic perturbations and a diverse ensemble trained only on the designated training split. Keep the release as an option. Cross every method with each menu. Preserve the initial history and use measured success within 50 primitives for one 25-step commitment and one frozen continuation. Include a full crossed physical bank for mechanism tests and own-menu-only deployment. Never optimize with partner-only actions and then claim those choices are available online.

Start with 1,024 new paired roots and 1,024 ordinary training starts, 256 separate validation roots per domain and three paired development fits, shared across methods. Stratify diagnostic collection using independent screening rolls, never enrich the unfiltered primary endpoint. Reserve certification and final test roots by episode, goal, generator and scene ancestor. Determine the final independent sample size before opening outcomes. At 10% paired discordance a three-point difference requires about 872 independent starts for one fixed comparison under a normal approximation at 80% power and one-sided 2.5% error. Inflate for multiplicity and training variance using a paired simulation from development. Target at least eight matched training seeds for confirmation. If data are insufficient, retain the development label.

Core controls are release, frozen-reader MSE and set-aware ranking, paired advantage regression, prior span CPA, ordinary low-rank policy-gradient adaptation, unconstrained common-gradient adaptation, the proposed update, shuffled correspondence and an equal-budget score-only update. Include random protected directions, no protection and actor-only ablations in development. Compare a Fork-style successor contrast and a D-JEPA-style ordinal reader on identical branches. Use H1 PEIRA + SVReg and SADL/INTACT backbones where their input and variable-action interfaces support the test. Record unmatched pretraining, additional outcome supervision and inference cost. Search, single-pass deployment and pure planning get separate tables.

The primary endpoint is actual unfiltered native success versus the strongest matched validation-selected comparator. Retain the previous +3 pp practical bar with a positive simultaneous lower bound, nonzero switches and easy-start lower bound above −2 pp versus release on an independently defined easy stratum. Require a positive matched gain on the independently screened conflict panel. Count any candidate family selection in multiplicity control. Report all rescues, harms, ties, abstention, score calibration, regret, latency and paired root intervals. On native search verify results in the original simulator evaluator. On the acquisition cohort keep the prior rotation threshold and quantify ordinary variation. Require acquisition, selective loss, stable incumbent functions, restored object readout and a downstream effect with fresh readers before claiming recovered lock-in. If the cohort only shows retention or predictive underuse, say so.

## 5. Test generality by changing the environment and the source of information

After PushT review, freeze the loss, horizon normalization, feature selection rule, nuclear budget, optimizer, decision-system interface and selection procedure. Fit parameters from scratch per environment with the same rule. Only change the environment adapter, feasible controls, dimensional interfaces, native step duration and return definition. Separately test transfer of frozen weights where dimensions permit. Algorithm transfer and weight transfer are different claims.

| Domain | Intervention | Required negative or preservation test |
|---|---|---|
| PushT | Object pose at matched pusher state and goal | Lighting, camera and trajectory nuisance. Preserve native wins. |
| Cube | Cube placement or grasp relation at matched feasible arm and goal | Lift success and low-target preservation reported separately. Recheck fallback replay. |
| Reacher or equivalent non-contact control | Vary dynamics or a history-dependent factor with the same immediate pose and goal, using an adapter that supports the intervention | Remove identifying history. Predict no learnable conditional benefit when observations are indistinguishable. |
| Controlled nonvisual dynamics | Vary which latent coordinate governs action response | Permute state coordinates, action order and number of choices. Include shared-optimum cases. |

The algorithm needs a meaningful frozen predictor, an earlier feature source, bounded outcomes and intervention coverage. In logged-only data identification requires adequate randomized support or explicit causal assumptions. In a continuous action space the guarantee covers the finite sampled menu. For stochastic outcomes use independent replicates or justified unbiased estimates. For cross-environment common gradients, map to truly shared parameter coordinates first. Without that mapping fit the same algorithm separately and keep guarantees per environment. Do not transfer a PushT confidence bound to Cube.

## 6. Resource priority and decision

GPU 0 and GPU 1 run alternating matched seeds and different proposal families, with common cached branches and individually logged device identities. Prioritize independent data and true simulator comparisons over redundant hyperparameter sweeps. Benchmark one and two workers per GPU, increase concurrency only while completed roots/hour improves, and back up each completed group. If resources close, retain matched comparisons and report missing power. Do not start Cube automatically.

Publish the preregistered outcomes including failures. Plot the direction margin versus realized improvement, the three-objective trade-off, raw and calibrated rescue/harm curves, single-pass versus search, fixed-menu proposal decompositions and longitudinal representation trajectories. Show both successful and failed interventions selected by a fixed rule. Stop this method if no matched downstream improvement survives, if gains reside entirely in proposal quality or if preserving declared functions prevents a useful direction.

## Prior-art boundary

[PEIRA](https://arxiv.org/abs/2605.17671) analyzes a particular self-distillation objective. [Fork-JEPA](https://arxiv.org/abs/2611.28350) measures action differences at a shared state. [D-JEPA](https://arxiv.org/abs/2609.24749) aligns the ordinal geometry of candidate futures. [INTACT](https://arxiv.org/abs/2607.26056) learns search-free inverse control. [Multi-task learning as multi-objective optimization](https://papers.neurips.cc/paper/7334-multi-task-learning-as-multi-objective-optimization.pdf), [low-rank greedy optimization](https://arxiv.org/abs/1106.1622) and [LoRA-GA](https://arxiv.org/abs/2407.05000) establish related optimization tools. The research hypothesis is the combination of the paired visual intervention contrast, a protected low-rank representation update and a test of simultaneous realized decision gain. The optimization tools alone are established. Priority and empirical novelty remain open.
