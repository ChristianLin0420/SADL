# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

**For review, following f9c73a4.** Start with one question. Can a predictor using only information available before action recover the *part* of the observed successor that changes an incorrect choice, while leaving successful decisions intact? The archived data support a narrow test. They do not yet justify another joint encoder run.

## 1. What failed, measured on the archived runs

The ordinary transition model minimizes endpoint mean squared error (MSE). Its centered counterpart minimizes squared deviations across commands plus 0.1 times squared mean error. For prediction errors eₐ over K plans the following identity is exact.

    average ‖eₐ‖² = ‖mean(e)‖² + average ‖eₐ − mean(e)‖².

The centered loss reduced the price of moving the whole predicted scene tenfold. Centering a *latent* vector can change which action wins. If every predicted endpoint pₐ moves by c, the change in the difference between negative squared goal distances for a and b is −2〈c,pₐ−pᵦ〉. A common scalar score offset would cancel. This identity explains why an improvement in relative latent prediction alone is insufficient. The actual learned score is nonlinear, so the next check measures the effect directly.

### Evidence from the five folds

All comparisons below use the same early/late decision architecture and compare the centered correction to the ordinary MSE correction. The previous headline comparisons to the frozen predictor include improvements shared by both methods.

| Difference from ordinary MSE | Native folds | Native validation | Paired folds | Paired validation |
|---|---:|---:|---:|---:|
| Change in success, pp | −0.81 | −0.78 | +0.10 | −0.07 |
| Early rescues / early losses | 34 / 54 | 4 / 9 | 18 / 10 | 1 / 3 |
| Late rescues / late losses | 24 / 29 | 7 / 8 | 104 / 106 | 25 / 24 |
| Net wins | −25 | −6 | +6 | −1 |

An early rescue means a previously unsuccessful rollout becomes a success during the first 25 steps. An early loss means the removed success had occurred during that period. These counts do not identify which network head caused the change. Native cross-fit mean-component MSE rose from 0.05617 to 0.06501 (+15.7%), while centered MSE barely changed, 0.04468 to 0.04449. The original optimization traded a large increase in the common error for a small relative-error reduction. [Counts and errors](switch_audit.csv)

### Controlled substitutions without retraining

I recovered the 48 validation cache blocks and verified their inputs against the earlier archive. CPU inference reproduced all 4,608 original validation choices across both models and three fits. Maximum absolute score discrepancy was 1.02×10⁻⁶ or less. The validation sample consists of 256 native starts and 256 paired roots with two poses each, shared across fits. No prior test or certification rows entered this audit. [Checks](swap_checks.csv)

For each fit, decompose the two predictions into menu mean and centered component. Independently swap mean, centered component and reader in every combination. Average the marginal contribution of each swap over all six replacement orders. These are Shapley attributions of the recorded differences. They rely on hybrid models and cannot establish a population causal mechanism.

| Attribution, percentage points | Native | Paired |
|---|---:|---:|
| Mean endpoint | −0.781 | −0.054 |
| Differences among plans | 0.000 | +0.662 |
| Reader | 0.000 | −0.673 |
| Combined | −0.781 | −0.065 |

The mean change hurt native success in all three fits. The reader change hurt paired success in all three. The paired contrast contribution was positive in two fits. Keep the ordinary mean and reader fixed for the next causal comparison. [All substitutions](swap_cells.csv) · [Per-fit attributions](swap_attribution.csv)

| Validation substitution | Native wins / 768 | Paired wins / 1,536 |
|---|---:|---:|
| Ordinary MSE + its reader | 664 | 600 |
| Replace the entire model | 658 | 599 |
| Replace only the centered action differences | 667 | 609 |
| Also keep the release endpoint fixed | 666 | 609 |
| Original released decision | 669 | 489 |

The contrast-only change gains 0.39 and 0.59 points. Native changes across fits are −1, +4 and 0 wins. This is too small and variable to justify adoption. Even exact preservation of the release endpoint and score still lost 31 release wins on native data because competitors can overtake it. [Direct comparisons](projection_check.csv) · [Choices](projection_choices.npz)

### How much opportunity exists if the predictor could see the future?

Use the actual measured endpoint of every plan. Keep the ordinary reader. Move 0, ¼, ½, ¾ or all the way along each of three paths. Count the best success per row with hindsight. This is a ceiling **only for choosing among these five scores on each given path**. It uses forbidden future inputs for diagnosis. It is neither a deployable policy nor a ceiling on all possible models.

| Path | Native rescues / harms at full step | Native hindsight rescuable | Paired rescues / harms at full step | Paired hindsight rescuable |
|---|---:|---:|---:|---:|
| Full endpoint substitution | 32 / 8 | 32 | 69 / 35 | 75 |
| Preserve ordinary mean | 24 / 2 | 25 | 64 / 32 | 70 |
| Preserve mean and release endpoint | 25 / 3 | 26 | 62 / 32 | 68 |

Even exact endpoint substitution hurts some initial wins. Latent fidelity and decision fidelity separate empirically. The last path needs 24 net wins to reach +3 points against this ordinary reader on these slots, or 24 of 26 possible rescues with no more than two losses if all 26 are captured. A stronger comparator increases the requirement. This is a feasibility warning. A scalar step sweep alone is a poor next investment. [Path data](endpoint_paths.csv)

## 2. The proposed learning problem

Train a residual transition using **measured successor corrections constrained by the set of successful decisions**. Keep the visual encoder, ordinary MSE transition and early/late reader fixed during the identification experiment. The learning signal should say which parts of the measured transition the reader must get right and when the incumbent is already successful. All branch outcomes and successor observations are training-only targets.

Let p be the baseline K×d predicted endpoints, t the measured endpoints and r the release index. P subtracts the menu mean. A stricter projection sets row r to zero and centers the remaining rows. For either projection let d=P(t−p). These are orthogonal projectors on the relevant feasible subspaces. The stricter variant has no nontrivial capacity at K=2. Use mean-only for the primary study, with release anchoring as an ablation. Repeating the same baseline action under several labels would change the mean. Deduplicate commands or define fixed quadrature weights and a reference support in advance.

**Fidelity guarantee.** Under squared Frobenius distance, p+d is the closest admissible endpoint matrix to t. For any admissible correction u,

    ‖t−p−u‖² = ‖t−p‖² − ‖d‖² + ‖u−d‖².

It follows that the ball ‖u−d‖ ≤ ‖d‖ contains exactly the admissible updates with non-increasing measured endpoint error. On the scalar path u=αd, the improvement is α(2−α)‖d‖². The guarantee is per measured training row. A learned prediction on a new input does not inherit it automatically.

**Decision constraint.** Let s(p+u) be the actual frozen nonlinear reader evaluated with the same actions, history and goal. On deterministic training branches let W be all successful candidates. Define

    margin(u) = max over W of sₐ(p+u) − max outside W of sₐ(p+u).

On mixed rows require a positive margin m. If the original winner succeeds, require retention of a successful action. If the original winner fails, require a successful replacement. All-win rows need no ranking change. All-failure rows provide transition supervision only. No arbitrary winner label. Use a tie rule based on stable physical IDs. For stochastic outcomes use repeated branches and a predeclared acceptable expected-regret tolerance, with uncertain ties excluded from the hard constraints.

**Training teacher.** Among verified feasible corrections inside the fidelity ball, select the one closest to d, with smaller norm as the tie break. Start with the scalar path. Expand with projected updates in the span of measured per-command errors, using the exact reader. Project into the ball and recompute the nonlinear margin after each step. Do not count optimizer failure as mathematical infeasibility. Keep the zero correction for protected original wins when no positive-margin candidate is found. Record unresolved failure rows and use their ordinary transition labels. Compare with a sham target of matching norm, a shuffled command target, and closest-success imitation without measured latent supervision.

**Student.** Learn uθ using only current representation, causal history and physical action sequences. Enforce P in the forward pass. Keep the original goal-dependent reader. Train against the feasible teacher correction and on the success-set margin through that reader. For the world-dynamics claim the correction must be independent of the goal given a fixed physical command and current history. Fit the same correction to multiple achievable goals per start where feasible. If a goal-conditioned variant wins, label it a goal-conditioned decision module. Evaluate command independence under different distractor menus. The conditioned extension compares residuals across matched contexts for the same physical actions. Include a control with exactly the same targets and branch count but no pairing. A positive result from residual distillation alone cannot establish CPA specificity.

## 3. A guarantee that can fail visibly

For a mixed training or held-out row suppose the verified teacher wins with margin m>0. If the largest student–teacher logit error is strictly below m/2, the student must choose a winning action. To see this, compare the teacher's best winner with each loser. The two errors use at most twice the maximum discrepancy. This is a finite greedy guarantee and makes no smoothness assumption. It gives no protection for uncovered rows.

An empirical accounting test follows. Let R be original failures with a verified rescue and student error below half the teacher margin. Let U be original successes without this certificate, excluding all-win rows. Then

    student wins − original wins ≥ |R| − |U|.

Every certified rescue improves the outcome, every certified original win survives, and at worst all uncovered original wins fail. The quantities are observable from held-out branch tables after predictions are locked. No oracle input can enter deployment. Report the bound even if negative. A lower confidence bound on expected improvement requires new independent roots and a fixed policy. Use actual paired win differences as the primary endpoint. This retrospective certificate is a mechanism diagnostic. It does not authorize a claim of population safety.

**Falsifier.** Determine whether the student can predict the required correction with its available inputs. Compare cross-fitted teacher coverage, student transfer and direct supervised success-set ranking. If a direct ranker wins equally, remove the claim that latent correction is essential. If incompatible commands require information absent from the observations, no student can match the teacher. Test the impossibility case explicitly.

## 4. Six steps for execution after review

| Step | Work | Required evidence and decision |
|---|---|---|
| 1. Replicate the diagnosis | Regenerate the five out-of-fold transition/reader checkpoints for all three fits. Repeat the 2×2×2 swap table, early and late head substitutions and timing counts. Test equal domain weighting because the earlier sampler included two paired poses per native example. Cross the original and equal-domain sampler with 1.0 versus 0.1 mean-error weights. | Isolate changes in the mean, action effects, sampling balance and reader. Do not select a method from the old test set. If a sampling correction explains the apparent benefit, keep it as the baseline. |
| 2. Measure feasibility before fitting | Use training-only branch data to construct faithful corrections for 128 native and 128 paired roots, then the full training folds only if promising. Count retained wins, uncovered wins, feasible rescues, margin distributions and hindsight gains for scalar versus expanded corrections. | For the proposed target require room for a three-point matched gain after accounting for baseline deficits. Prefer at least six points of teacher headroom in this pilot so the student can lose half. Six points is a proposed planning heuristic. If the verified targets lack headroom, stop that formulation and investigate candidate coverage or reader limitations. |
| 3. Test the mathematics in controlled dynamics | Use 20 paired seeds, 2/5/11 plans, first-hit and dense reward, multiple acceptable actions, common winner, hidden and history-visible factors, random menu padding, misleading distractors and injected arm pressure. Check both projections, the distance identity, zero capacity, and the greedy certificate. | Report exact regret, teacher feasibility, margin transfer and acquired–lost–recovered trajectories. Require zero violations in the hypotheses' domain. Show the hidden case fails and the adequate-history case can recover. |
| 4. Train one frozen-encoder study | Fit three matched development seeds on the previous 1,024 training roots per domain. Generate teacher targets out of fold so each teacher's errors are honest. Use the same held-out calibration rules and budget across arms. Learn the correction on out-of-fold baseline predictions. Refit the baseline on all training data and measure any transfer mismatch. | Compare ordinary MSE plus early/late reader, the strongest frozen distance or reader control, contrast-only swap, exact mean preservation plus ordinary MSE, direct set-ranking, paired and unpaired teacher distillation, and a score-only intervention. Keep the same labels, updates, actions, corrections budget and continuation. Require added benefit beyond the simple controls. |
| 5. Test CPA-specific recovery and performance | Use identical physical commands on independent matched-pose panels. Measure first-acquired content, loss under pressure, ordinary recovery, CPA recovery, decision assignment, trajectory geometry and early/late rescues. Probe on disjoint trajectories. Try a visual update only with evidence of previously acquired loss and extra accessible present-time information. | Keep the original +3 pp native bar above the strongest matched control, positive simultaneous lower bounds versus it and release, easy-start lower bound above −2 pp and positive independent conflict-panel gain. Predeclare coverage and report zero-switch outcomes. Use fresh episodes, simulation-based paired power and at least eight independent training seeds for confirmation. No post-test threshold changes. |
| 6. Test portability | After PushT review, evaluate Cube lift versus lower targets and a non-contact inertial task. Test command rescaling, control frequency, camera changes, unseen goals and different proposal families. Use the same algorithm and dimensionless normalization. | Report success, relative regret, harms, inference cost, and degradation under menu changes separately. Verify Cube fallback replay. A task-specific parameter adjustment is a separate adaptation result. Do not pool improvements across tasks to hide degradation. |

**Compute order.** Run the paired checkpoint reconstructions on both GPUs first, interleave seeds and methods across devices, cache all outputs, and use CPU workers for bootstrap and invariance tests. Run the inexpensive controlled problems and teacher feasibility checks concurrently. Stop before student training if verified reachable rescues are insufficient. Save every completed group locally. Avoid any further controller-library expansion until a genuinely controller-dependent setting is demonstrated.

**Required figures.** Paired mean-error versus effect-error decomposition, 2×2×2 replacement plot, early/late rescues and losses, teacher coverage versus margin, student errors against half-margin, action switch maps with identical commands, trajectories of content/geometry and paired success, and gain versus compute. Show seed-level dispersion and unsuccessful cases alongside successful ones.

## 5. What is general and what remains speculative

The basic input is a visual or nonvisual history, a set of feasible commands and their measured consequences. Training needs interventions or defensible identification of action effects. The geometry assumes a common endpoint coordinate system. Fixed release anchoring is optional. For returns in [0,1] replace success by the set within ε of the best expected return. On certified rows regret is at most ε, and it is at most one otherwise. Dense, stochastic and multi-step tasks need their own uncertainty and distribution checks.

For arbitrary candidate lists, centering a correction on each list changes a command's prediction as its competitors change. An action-only correction with zero sum on every possible list must be trivial under unrestricted replacement. Holding all but one command fixed shows that every correction would be equal, then the zero sum forces zero. To claim a planner-independent transition, use a fixed, state-dependent reference distribution of commands, independent of the query list and goal. Subtract its expected correction, using deterministic quadrature or a cached common draw. The exact mean guarantee then concerns that support only. Compare against list-dependent centering. If list dependence persists, call the method a candidate-set decision model. No claim here covers all continuous actions or arbitrary offline logs.

**Literature boundary.** [Fork-JEPA](https://arxiv.org/abs/2611.28350) motivates physical action comparisons. [D-JEPA](https://arxiv.org/abs/2609.24749) already uses outcome-aligned candidate geometry. [Dueling networks](https://proceedings.mlr.press/v48/wangf16.html) factor scalar values and advantages. [C-learning](https://arxiv.org/abs/2011.12363) studies horizon-aware reachability, and [high-confidence policy improvement](https://proceedings.mlr.press/v37/thomas15.html) motivates independent improvement checks. Splitting scores, using horizons, projecting a mean or proving an elementary margin inequality alone would be weak novelty claims. The proposed contribution to test is the combination of physically measured latent corrections, successful-action sets and a quantified link between conditional information recovery and transferred greedy decisions. No novelty or empirical advantage is assumed.

## Reproducibility

The audit uses CPU inference with PyTorch 2.11, NumPy and the archived checkpoints. Run from the SADL review checkout.

~~~bash
python3 -B -m experiments.cpa_continue.diagnose ../CPA-review/Feedback/continuation
~~~

[Source](../../../../experiments/cpa_continue/diagnose.py) · [Archived validation block checksums](validation_cache.sha256) · [Per-row decision indices](projection_choices.npz). The additional validation_cache directory contains archived escape/cache blocks 0_064 through 0_079 and 1_128 through 1_159. The sibling escape/blocks directory supplies physical states and histories. The original 605-file archive remains unchanged. The CPU reader uses the input tensor's device for a zero buffer. No new fitting or simulation was performed. All results are post hoc development diagnostics.
