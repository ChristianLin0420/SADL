# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

## Decision for review

**First establish whether access to an earlier visual representation can change a consequential decision that the current planning code cannot support.** Spend the next allocation on one frozen-host experiment. Learn a small additional predictive representation only if the earlier features pass that test. Keep Cube and full encoder retraining closed for now.

The proposed change is to fit an extra latent distance under a fixed prediction-error budget, with a mathematical test for whether information at a given layer can repair the required decisions. The host encoder, projector, predictor, Direct path, normalization and existing distance stay frozen. CEM receives one additional squared-distance term. Extra training branches and outcome information must be charged to this method and its controls. This is a proposal for a simulator-assisted method. It changes the supervision regime of the previous logged-only auxiliary.

[Previous report](../RESULTS.md) · [Prior art and decision identities](../CONTROL_PRIOR_ART.md) · [Reanalysis](audit.py) · [Certificate checks](certificate.py)

## 1. Diagnose what failed in the existing models

![Paired latent and planning changes](paired.png)

I joined the final-layer readouts, the matched simulator measurements and native controllers for 36 final models. Each comparison uses the same seed and training order as the host. There are three seeds, three orders and three auxiliary arms. Reused episodes and shared prefixes make the 27 comparisons dependent. These counts are descriptive, and they cannot establish causality.

| Change versus matched host | J | Forward | CPA S |
|---|---:|---:|---:|
| Higher effective rank | 9/9 | 9/9 | 9/9 |
| Better block readout at encoder, projector and predicted state, each | 9/9 | 0/9 | 0/9 |
| Better pusher readout at projector | 0/9 | 0/9 | 0/9 |
| Better prediction of action effects | 0/9 | 0/9 | 0/9 |
| Better prediction of pose × command interaction | 0/9 | 0/9 | 0/9 |
| Higher within-menu success AUC | 6/9 | 8/9 | 8/9 |
| Better public Direct | 0/9 | 4/9 | 3/9 |
| Better public CEM | 0/9 | 0/9 | 0/9 |

The fixed-menu AUC and native CEM evaluate different distributions. Their disagreement makes average pairwise ranking an unsafe selection criterion. The action-effect metric measures variation in each model's own latent units. Include a common external physical measurement in every future comparison.

For ordinary training, block R² at encoder → code → teacher-forced predicted successor was .722 → .605 → .593 for the host, .824 → .751 → .751 for J, and .476 → .396 → .399 for S. Most of S's block deficit was already visible at the encoder. The readout changes across layers are differences between fitted probes, not a conserved quantity or a measure of mutual information. J's advantage survives a fixed random-feature check at the code (.739 versus .571), yet its public CEM success fell 23.67 points. The auxiliary gradient scale drifted sharply. S's constant channel supplied 89.46% of the measured score. Neither scale drift nor passive dominance was causally isolated.

Two further checks set the priorities.

- Across 300 training-disjoint episode × seed comparisons, S rescued 20 CEM failures and broke 87 host successes. Even a hindsight selector choosing only between those two completed policies could gain at most 6.67 points over the host. To gain three points at the same 20 rescues it could afford at most 11 losses. No disjoint episode was rescued in all three seeds. A switch between the existing models has poor evidence of repeatability.
- Among 128 matched simulator pairs, 35 had no solvable pose, 81 had only one and just 12 had both. All 12 shared a successful action. For the observed binary outcomes every pair allowed one command to attain both individual maxima. That is an oracle statement within each pair. The oracle is given the pair and the outcome table. A universal action or an implementable policy need not exist. The current panel cannot establish the necessity of pose information for choosing between those commands.

[All 27 contrasts](paired_latents.csv) · [Ordinary layer means](ordinary.csv) · [Per-controller rescue and damage counts](switches.csv)

## 2. Establish that a decision requires the missing information

**Run this first.** Use the three stored host fits. Draw fresh roots from the deployment distribution and, separately, construct randomized physically valid pairs differing only in a candidate factor. Keep the goal, controller memory, elapsed time, robot pose, previous commands and action menu fixed within a pair. Reject inconsistent histories and record every rejection. Use matched histories generated through the simulator when instantaneous state edits would reveal the intervention. Tie all variants of a root to the same split. No old development root enters confirmation.

Start with 256 unselected deployment roots and 256 separate paired roots. This is an exploratory cost cap. Propose 16 distinct feasible first chunks per root using a frozen randomized proposal rule and include the baseline's actual executed chunk. For pairs, use the union of proposals from both poses, mask their provenance and randomize menu order jointly. Keep both executed chunks in the 16. Replay a five-primitive chunk and then switch to the same baseline continuation rule up to the original 50-step first-hit horizon. Carry every realized action into controller memory. Use the same reset and solver randomness where the simulator permits it. The first pass costs at most 12,288 branches at one draw apiece. Stochastic outcomes need independent repeats or simultaneous confidence bounds before certifying gaps.

For each paired root, let Qᵢ(a) be the true conditional probability of success under the shared continuation. Define rᵢ(a) = max_b Qᵢ(b) − Qᵢ(a) and G = ½ min_a [r₁(a)+r₂(a)]. This is the cost to an oracle of having to choose the same command on both poses. For any distributions p₁,p₂ over actual choices,

    average regret ≥ G · [1 − TV(p₁,p₂)].

Proof and limitations appear in the [prior-art note](../CONTROL_PRIOR_ART.md). Shared action mass must pay the common-command cost. A third good choice can invalidate a two-command reversal. For a stochastic system, use lower bounds for the row maxima and upper bounds for each tested action, with simultaneous coverage. Clamp the resulting lower bound on G at zero.

**Decision.** Require a genuine positive gap in fresh pairs, a nontrivial error by the host, and an external measurement that can distinguish the poses. Separately measure reachable improvement on unselected roots. For a one-switch policy the maximum gain in the tested menu is E[max Q − Q(host)]. Stop this route if its upper confidence limit is below the proposed +3 pp investment target. This ceiling applies to the specified one-switch family. Enriched pairs estimate mechanism, never natural prevalence. Inconclusive coverage means a larger pre-budgeted measurement or an inconclusive result. Do not train on a panel with no informative conflicts.

## 3. Locate the bottleneck before proposing a correction

Freeze the layer list and readout family on training roots. First screen the ordinary checkpoints at 0, 2, 5, 10, 20, 40, 60, 80 and 100%. Extend to the two order paths only after checking early evidence. Use ViT blocks 3, 6, 9 and 12, pooled patches and CLS separately, the planning projector, teacher-forced predictions and free rollouts at one, three and five action blocks. Measure expected errors on separate episode groups at matched probe capacity and with fitted transforms from probe-training data only.

| Question | Measurement and visualization | What would change the recommendation |
|---|---|---|
| Was decision information present, then lost? | Layer × time maps of conditional block and arm errors, nonlinear probes, crossed action gap error, conflict success and matched uncertainty. Repeat at equal probe sample sizes. | Keep the earlier two-checkpoint .50 acquisition, .15 sustained loss and .03 incumbent-tolerance definitions. Require a simultaneous decline on action conflicts in ≥2/3 seeds. A gap present from initialization is failure to acquire. |
| Which subspace was displaced? | Whiten on training folds. Plot encoder and projector covariance spectra, canonical correlations, principal angles between conditional pusher and object subspaces, and the projection of true action displacements onto each subspace. Compare to time-only, action-only, background, random-subspace and permuted-pose controls. | If only the coordinate system changes while independently refitted probes and conflict performance persist, reject the loss claim. |
| Does the model use the factor? | Randomize the same command over matched starts. Plot predicted versus measured block translation and circular angle change. Decompose common motion, action effect, pose effect and the difference of action effects across poses. Audit excitation, conditional error and sign by contact and horizon. | A high state probe with poor free rollout indicates a dynamics problem. Separate hidden velocity by matching history. |
| Where does control fail? | Record early, middle and last CEM samples, elite sets, mean or returned plans and executed chunks. Compare predicted endpoint, encoded actual endpoint and measured success at identical candidate IDs. Show top-choice regret, host wins lost and failures rescued. | If the achievable candidate is absent, report coverage failure. If encoded real endpoints still rank badly, isolate the goal distance. If only predictions fail, prioritize dynamics. |
| Is the effect specific to the proposed factor? | Intervene on valid rendered histories. Hold the goal fixed, swap the block only, then swap the pusher only. Remove a fitted subspace or substitute a matched counterpart and compare to equal-norm random and goal-swap controls. | Require a change in the correct command and measured return. Off-manifold activation patches are sensitivity tests only. |

The strongest negative control is a capacity-matched reader of the complete existing controller inputs. A successful reader with those inputs supports predictive underuse. To claim representation lock-in, require earlier access, later deterioration, retained incumbent quality and a matched path or controlled intervention reversing the loss. Distinct deterministic codes alone do not establish an information-theoretic deficiency. A controlled bottleneck can demonstrate mechanism if natural loss is absent. Label it as induced and withhold a claim about prevalence.

## 4. Fit one constrained predictive extension, with a feasibility test

### Proposed method

Keep the full host frozen. Fit an auxiliary multi-step predictor of a fixed train-whitened early visual feature from current image history and the proposed physical action sequence. Train it on measured successors only, with pose and contact labels excluded. The goal embedding uses the same feature basis. In the restricted control, give the predictor only the original planning code, action history, goals and actions. In the extended version add equalized early visual features. Use matched widths and budgets, including a widened code-only control. The restriction must retain all deployment inputs except the extra early visual tap. Cache the extra features only on observed images. Use a single shared predictor across interventions, with no scene IDs or pose labels. If the new predictor is nonlinear, all the guarantees below are conditional on freezing its feature maps before fitting the metric.

Define v(x,a,g) as the predicted feature minus goal feature. Let d₀ be the original goal cost and learn

    d_M(x,a,g) = d₀(x,a,g) + vᵀ M v,      M ⪰ 0.

For M = LᵀL the extra term is an ordinary squared distance in the new representation. It is evaluated per candidate. No menu-dependent head is needed. The Direct path runs the original tensors with no shared state change. The baseline latent and its own scores are exactly preserved as components. The combined CEM rankings may change.

Use the same physical actions across matched poses. Supervise the extra distance only on consequential choices and protected successes. Exclude all-failure rows from repair constraints and retain them in total success. For deterministic training panels, designate a verified winning witness w per solvable row by a fixed rule, choosing the host action when it succeeds. Compare it to every loser b. All-success rows need no constraints. For uncertain outcomes, use simultaneous lower and upper bounds to determine which choices are safe. Do not train on uncertain labels as though they were verified. This is extra interventional supervision and must also go to the competing methods.

Let e be the auxiliary forecast error relative to the encoded actual endpoint at the same horizon. Fix a positive scale ρ and predictive error budget τ on training data. Use B = I + ρ E_train[eeᵀ] and tr(BM) ≤ τ. This simultaneously limits total metric weight and the measured forecast error of the added latent. It prevents arbitrary rescaling from solving a margin test. Use standardized features, equalized candidate and time budgets and a fixed d₀ scale. Freeze ρ and τ before development outcomes. The suggested first normalized setting gives equal trace costs to identity and the training error covariance and caps mean added squared forecast error at 10% of host error on matching training rows. Report the actual cost in both arms.

### A checkable decision-margin certificate

For each required winner–loser comparison i define cᵢ = d₀(b) − d₀(w), Dᵢ = v_b v_bᵀ − v_w v_wᵀ. Maximize the worst margin

    γ* = max_{M ⪰ 0, tr(BM) ≤ τ} min_i [cᵢ + tr(MDᵢ)].

The following identity supplies both a constructive lower bound and an impossibility test for a fixed representation, budget and witness list.

    γ* = min_{λ in the probability simplex}
          λᵀc + τ max{0, λmax(B^(-1/2) (Σᵢ λᵢDᵢ) B^(-1/2))}.

**Proof.** Replace the minimum by the minimum of a convex combination over λ. The feasible sets are compact and convex because B is positive definite. Bilinearity gives equality after exchanging max and min by finite-dimensional convex minimax. Write N = B^(1/2) M B^(1/2). The support function over positive semidefinite N of trace at most τ places all its trace on the top eigenvector when the top eigenvalue is positive and otherwise uses zero. This yields the stated expression. Also tr(BM) = tr(M) + ρ E_train‖Le‖², so measured added prediction error is at most τ/ρ. This is an empirical training bound.

**How to compute it.** Start from a 32-dimensional whitened feature basis on each side. Alternate a simplex player that emphasizes low individual margins with the metric player that returns the top eigenvector of the weighted, whitened difference or zero. Average the metric and the simplex iterates. Track the best primal lower bound and best dual upper bound at each iteration. Stop at a gap of 0.001 in standardized cost units or report unresolved at a fixed iteration budget. Check both bounds against a direct semidefinite solver on small panels. Never declare infeasibility solely because optimization stalled.

**Interpretation.** Any feasible M gives a lower bound by its smallest verified margin. Any simplex λ gives an upper bound. An upper bound at or below zero rules out strict simultaneous satisfaction in that class. A positive lower bound ensures a verified winner beats every loser for each constrained fixed menu. With deterministic binary outcomes and exact argmin selection on those menus, every constrained host success is preserved and every constrained solvable failure is rescued. If one chooses arbitrary witnesses among tied winners, infeasibility rules out that assignment only. Use unique-winner panels or check alternative witnesses before arguing the entire decision task is impossible. A slack solution has no hard guarantee on violated rows.

**Cost of compression.** If deployment keeps the top r eigenvectors of M, margin i can decrease by at most λ_{r+1}(M)(‖v_b‖²+‖v_w‖²). This follows from the spectral norm of the omitted matrix. Verify every compressed margin before deploying. Estimate the minimum certified rank for each layer under a common cap, for example 16 added dimensions. Failure of this truncation test does not prove no other rank-r map exists.

**Candidate contribution.** Compare an upper bound for the restricted input against a strictly positive lower bound for the earlier-layer extension, then test that separation on independent roots. Repeat across checkpoints and matched orders. The strongest mechanism would be an initially feasible planning code that later becomes infeasible in this class, while a budget-matched earlier representation remains feasible and restores control. A positive certificate on the existing code alone redirects the claim toward underuse. Failure in both classes is evidence against this intervention. A stronger training margin alone cannot identify neural information loss.

[Small numerical check](certificate.py) uses two poses with opposite uniquely successful actions. A restricted map has optimal worst margin zero. With one pose × command coordinate a rank-one solution achieves 1.6 in toy cost units at the same unit trace budget. It also verifies 200 random weak-duality and truncation checks. These are proof checks, not visual results.

## 5. Test the causal claim with matched controls and native planning

**Hardware and data.** Use existing checkpoints. GPU 0 scores the original-code controls and GPU 1 scores the earlier-layer models, swapping devices by seed. Run simulator workers separately and stream immutable episode records. Profile the common 256-root slice before promising throughput. Use the same branch data for every method. Keep native starts and enriched twins separate. Hold out all variants of a scene, goal and trajectory together. No privileged state, simulation label, candidate outcome or hindsight witness enters the test-time policy.

**Controls.** Use the unchanged INTACT + SADL host, a PSD metric on existing predicted codes, ordinary same-budget auxiliary prediction, an early-feature predictor with the same Euclidean weight, the proposed method, and a control with shuffled pose–action pairing. Match the number of parameters and fit attempts. Include the same-state response objective from [Fork-JEPA](https://arxiv.org/abs/2611.28350), the executed-candidate ordinal approach of [D-JEPA](https://arxiv.org/abs/2609.24749), and a margin/ranking baseline motivated by [DA-LeWM](https://arxiv.org/abs/2608.18746) when their supervision and compute are available. Label adaptations explicitly. Benchmark the full model against the strongest eligible matched supervised control. Keep logged-only [LeWM](https://arxiv.org/abs/2603.19312), [SADL](https://arxiv.org/abs/2611.21596), [INTACT](https://arxiv.org/abs/2607.26056) and our temporal [PEIRA](https://arxiv.org/abs/2605.17671) adaptation in a separate supervision stratum. The original PEIRA objective supplies no published PushT rank for this adaptation.

**Sequence.** First solve the restricted and extended problems on training roots, then test both on fresh conflict and preservation roots without retuning. Score fixed menus, then test a single changed first action with original continuation. Only a successful first-action test justifies full native receding-horizon CEM. Keep the original 300 × 30 candidate budget, horizon, first-hit accounting and action history. Compare both equal planning slots and matched end-to-end time. A changed metric may change the next proposal distribution and any aggregate command returned by CEM. The fixed-menu theorem does not cover those changes. Audit actual first actions and recurrent solver state. Re-evaluate Direct with action hashes to check the architectural preservation claim.

**Downstream guarantee.** Let b denote the incumbent and π the modified policy. Pay one reward at the first hit, then absorb. Use the full observation history including time, actions and solver memory. For the actual executed chunks, the finite-horizon identity is

    SR(π) − SR(b) = Σ_t E_{d_t^π, π}[Q_t^b(h_t,a_t) − V_t^b(h_t)].

It follows by telescoping the baseline value along the new trajectories, with zero terminal value. Thus a nonnegative baseline advantage at every reached decision and strictly positive total expected advantage suffice for improvement. The identity holds on the new policy's occupancy. Replaying only old states cannot certify it. Log paired continuations from a random subsample of new-policy histories, with clone checks and actual budget remaining. A failed clone invalidates that attribution. Full paired episode success is still the primary test. See the [proof and scope](../CONTROL_PRIOR_ART.md) and [policy improvement literature](https://arxiv.org/abs/1502.05477).

**Finite-sample rule.** Freeze all models and thresholds before opening confirmation data. For a fixed pair of controllers define W as the probability that only the new one succeeds and L the probability that only the incumbent succeeds. Then ΔSR = W − L exactly. For n independent common roots with one paired draw each, subtract a one-sided exact binomial upper bound on L from a lower bound on W, spending α/(2K) per tail for K predeclared claims. Marginal binomial coverage and the union bound give simultaneous lower bounds with probability at least 1−α, without assuming W and L are independent. This can be conservative. Either certify frozen policy pairs individually or draw a paired fit index independently per fresh root from a frozen finite ensemble. The latter estimates the ensemble mean, not a future training population. Do not treat the same root crossed with multiple seeds as independent. Report separate seed sensitivity, and budget an independent-seed replication study for a training-method claim. Repeated looks require a separate sequential design.

## 6. Decide with one frozen rule

The following are **proposed** investment thresholds. They are deliberately separate from theorems.

| Evidence | Requirement before claiming the improvement |
|---|---|
| Actual loss and reversal | Reproduce the earlier acquisition and sustained-loss event on at least two of three development seeds. Restore ≥.05 conditional block R² beyond matched continuation, preserve pusher R² within .03 and improve conflict decisions. An earlier feature branch can bypass lost information. Claim recovery of the original encoder only if the original code itself recovers. |
| Prospective feasibility | Before seeing new controller scores, predict which source layer and rank can support the decisions. Require held-out winner margins and better actual returns than the matched code-only control. Failure to obtain a tight numerical bound is inconclusive. |
| Downstream benefit | Target at least +3 pp native success versus the unchanged host with a simultaneous lower bound above zero and a positive lower bound over the strongest matched alternative. Also require a positive result at matched wall time. A metric-only result earns a narrower claim. |
| Preservation | Verify that bypassed Direct actions match exactly under matched execution. Require a simultaneous lower bound above −1 pp on a predeclared easy-root set. Report every lost host success alongside rescues. |
| Confirmation and scope | Size confirmation by simulation with paired discordance and seed variability from separate development data, targeting 90% power. The existing 100 roots and three seeds cannot certify a small gain. Freeze at least eight new paired fits for the broader training claim if power and resources permit. If not, report the narrower conditional result. |

Stop if there is no action conflict, no supported representational claim, no downstream improvement or insufficient preservation. If a code-only metric suffices, report that as a simpler control result. Do not describe it as breaking representation lock-in. If only an artificially constrained system exhibits lock-in, keep its proof and experiments separate from natural PushT results. Cube requires a successful PushT decision and separate review. Apply the same tests to other hosts using their original predictors and controllers without task-specific proposal engineering.

### What could be new

[Value equivalence](https://arxiv.org/abs/2011.03506), [action-sufficient goal representations](https://proceedings.mlr.press/v306/hyeon26a.html), [large-margin metric learning](https://www.cs.cornell.edu/~kilian/papers/jmlr08_lmnn.pdf), outcome-based ranking and same-state counterfactual learning are established ideas. A [recent LENS manuscript listing](https://acceptodds.com/papers/iclr2027-27943) is especially close on frozen-model latent reweighting. Its [OpenReview PDF](https://openreview.net/pdf?id=shrZrxHBY2) was challenge-blocked in this review, so priority and exact overlap remain unresolved. Our earlier [interaction design](../../interaction/PLAN.md) already studied common-command regret. The contribution worth testing is a **time-resolved separation between a certificate of infeasibility in the incumbent representation and a constructive, prediction-budgeted correction from earlier features**, followed by a replicated native control gain. The algebra alone would be insufficient for a strong novelty claim.

### Reproduce this review

From this directory, use Python with NumPy, pandas and Matplotlib.

~~~bash
python audit.py
python certificate.py
~~~

Only saved data and a two-state numerical check were used for this proposal. No new model, physical rollout or downstream gain is reported.
