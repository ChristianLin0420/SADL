# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

**Review proposal following 3a319c0.** Retire the common-gradient update. First run a small experiment to locate the failure using stored transitions. Authorize joint visual training only if a richer observation carries useful conditional information and the proposed learning signal can extract it. The following measurements use archived development evidence. All prospective treatments and performance targets remain untested.

## 1. Separate missing decisions from poor calibration

I rejoined the original two hit indicators with the archived action scores, checking menu order, outcomes and selected actions against the saved decisions. Run the following from the review checkout.

```bash
python3 docs/mh_peira/conditional/escape/audit_next.py ../CPA-review/Feedback/escape
```

[Script](audit_next.py) · [Per-fit counts](opportunity_next.csv) · [Study](README.md) · [Scoring code](../../../../experiments/cpa_escape/update.py)

Each column below has 3,072 fit-start slots from three fits on the same 1,024 rows. Shifted rows comprise two poses for each of 512 roots. Counts across fits describe behavior. They cannot be treated as independent replications.

| Question | Native actors | Native transforms | Shifted actors | Shifted transforms |
|---|---:|---:|---:|---:|
| Wrong original reader choice, but some available plan wins | 75 | 433 | 221 | 345 |
| Of these, no candidate succeeds by step 25 | 42 | 137 | 181 | 288 |
| Choices changed at the training-bound step | 0 | 0 | 0 | 0 |
| Linearized score at validation step, rescues / harms | 5 / 7 | 7 / 3 | 9 / 18 | 0 / 3 |
| Deployed nonlinear score, rescues / harms | 7 / 14 | 8 / 5 | 15 / 23 | 0 / 2 |
| Maximum rescues choosing the best saved step per row | 7 | 44 | 15 | 30 |

The last row allows a clairvoyant choice among the unchanged reader and nonlinear CPA steps 0.25, 1 and 3 at every start. It incurs zero losses by construction. For binary success the maximum possible improvement is the number of original failures where any saved choice wins, divided by the number of slots. The native ceilings over the reader are **0.23 and 1.43 percentage points**. Even adding release to this perfect switch gives at most 90.30% on actors and 91.60% on transforms. Those are different comparators from the main +3-point matched test. This calculation rules out recalibrating this finite set as a remedy for the reader gap. It says nothing about a different direction or every continuous step.

The native reference succeeded by step 25 on 713 starts and by step 50 on 903. On shifted starts those counts were 44 and 234. On 162 of 224 mixed shifted actor menus and 280 of 391 mixed shifted transform menus, every candidate failed to hit by step 25. The continuation distinguished the outcomes. In particular, 42/75 native and 181/221 shifted recoverable actor mistakes require a late success.

**Interpretation.** The previous [reader](../../../../experiments/cpa_escape/reader.py) already learned from 50-step labels. Its explicit visual rollout ended after 25 actions. The update depended on a frozen predictor and reader, a thumbnail feature path and restricted latent directions. A prefix can predict later success. These data do not establish that a longer rollout will fix the problem. The small linearized gains show that nonlinear deployment error alone cannot explain the failure. The [earlier acquisition audit](../feedback/README.md) also failed to establish prior visual acquisition of object rotation. A recovery claim needs longitudinal evidence.

## 2. First identify which component loses the information

Use archived training roots with five-fold splits by episode or scene ancestor. Keep paired poses together. Use validation for selection. Treat every previously opened test row as exploratory. At each row provide the same eight commands, goal, previous command history and matched readout budget. Fit both direct scalar and action-centered outcome predictors. Include the frozen release, a strong frozen-code reader and a direct pixel/history scorer. No new simulation is needed for these comparisons.

| Access for diagnostic readout | If it helps on held-out roots | Research decision |
|---|---|---|
| Actual first-hit flag, actual step-25 latent, goal and realized action tail | End-of-prefix information can support a better decision | Separate errors in predicting the prefix from errors in valuing it |
| Same readout with predicted first hit and predicted endpoint, testing both mixed substitutions too | Localizes accuracy lost to hit prediction versus latent rollout | Repair the component with the larger reproducible deficit |
| Actual step-25 simulator state and goal, then raw observation/history if available | An endpoint signal is inaccessible to the latent reader | Test richer appearance, velocity or memory. Check readout capacity |
| Current frozen code versus trainable early visual/history tokens, both with a strong predictor | A deployable visual path adds information a matched reader can use | Proceed to CPA only if the conditional benefit survives controls |

The endpoint substitutions are privileged diagnostics. Report separate first-hit-only access to avoid attributing a known early success to a better latent. Compare the continuation readout on all-prefix-miss menus as a secondary panel. Train on observed and predicted inputs with matched folds, and also cross-evaluate to detect input distribution shift. Generate predicted endpoints with the original weights if the cache is unavailable. Current-state and future-state diagnostics serve different purposes. An advantage from seeing the future alone cannot justify representation learning.

**Pre-training screen.** Freeze a comparison of held-out greedy return, centered score error, paired physical-plan reversals and rescue/harm before fitting. Require an advantage from present-time visual/history access over a capacity-matched frozen-code reader on held-out decision-relevant cases, with a positive paired lower bound for the predeclared conditional error reduction and no negative point estimate in native success. Verify that at least one affordable fixed menu has enough remaining opportunity for the final target. If only true endpoints improve, prioritize addressing transition prediction. If all present-time models are tied, report insufficient evidence of recoverable information and stop visual CPA training. Use acquired-then-lost visual readouts to distinguish recovery from first acquisition.

## 3. Proposed learning method and falsifiable theory

**Learn which differences between successor states change what a controller can accomplish next.** On training data only, restore the same endpoint and run a small collection of frozen continuation policies. A weak grasp and a stable grasp might look equally close to the goal yet respond differently to the same subsequent motion. The learned state should preserve that difference when it changes how we choose the first motion. A single reference continuation remains in deployment. All compared methods have the same candidate generator, supervision budget and execution cost.

### The estimand

Let X be the available visual history, goal and fixed action menu. C is the incumbent information, a function of X including the goal, actual action sequences and all allowed side information. For a prefix a followed by policy j let H indicate an early hit, and let Lⱼ denote a later hit. With fixed durations,

    Yⱼ = H + (1−H)Lⱼ
    Qⱼ(X,a) = E[Yⱼ | X, do(a), then j].

This handles early termination without double counting. For general bounded outcomes use the measured return including the prescribed continuation. On each menu subtract the mean across actions using operator P. Put

    Bⱼ(C) = E[P Qⱼ(X) | C],       Dⱼ(X) = P Qⱼ(X) − Bⱼ(C).

These are action vectors. P discards action-independent variation and D isolates the part unavailable from C under the specified distribution. If C already determines X on support, the population distinction is empty. Use a declared restricted predictor class as a separate test of underuse. Approximation error in a weak reader can masquerade as missing information. Use nested, capacity-matched readers, cross-fitting and a full-code negative control. On physical intervention panels, hold actual commands fixed across worlds and randomize order. On ordinary rows the menu can itself reveal pose. Include that information in C.

### What would make the representation worth learning?

For a fixed deployment policy j, let V(X) = E maxₐ Qⱼ(X,a) and V(C) = E maxₐ E[Qⱼ(X,a) | C]. Then

    I = V(X) − V(C) ≥ 0.

Conditional Jensen gives the inequality. Equality holds precisely when a C-measurable optimal action is also optimal almost surely for X within each context, allowing ties. Subtract the expected value of that coarse optimum from the fine maximum. A nonnegative gap averages to zero precisely when it vanishes almost surely. Thus even a large omitted response D can have zero decision value. A common winner is the critical negative control.

For any C-based incumbent r and a greedy policy selecting the largest predicted centered score S,

    J(greedy S) − J(r) = I + [V(C) − J(r)] − [V(X) − J(greedy S)].

The second term is ordinary reader underuse. The first is the extra information sought by our paper. A win against a weak r cannot identify I. On finite fully observed interventions use repeated physical commands and true grouped expectations. On natural images finite model comparisons estimate accessible gains within declared classes. Do not interpret a sample maximum over noisy rollouts as a Bayes optimum.

### Proposed intervention design and guarantee

Choose continuation policies for the **conditional differences they expose**. Let T be a small training library. For a target j, suppose on the claimed distribution

    Dⱼ = Σₜ wⱼₜ Dₜ + uⱼ,      ‖wⱼ‖₁ ≤ κ,       E span(uⱼ) ≤ ρ,

where span is the largest minus smallest action entry, and weights are fixed across contexts. Fit weights on training roots. For reconstruction score S = estimated Bⱼ + Σₜ wⱼₜ estimated Dₜ, suppose mean span error is ≤β for Bⱼ and ≤ε for each training contrast. Then

    J(greedy S) − J(r) ≥ I + [V(C) − J(r)] − β − κε − ρ.

**Proof.** The true gap between the optimal action and the predicted maximizer is bounded by the difference of their two score errors. That difference is bounded by their error vector's span. Apply subadditivity, absolute homogeneity and the assumed mean bounds, then substitute the identity above. This covers a finite greedy choice directly. It is informative only if the recovered advantage exceeds the error budget. The result depends on the specified continuation and initial distribution. A learned nonlinear decoder outside the reconstruction class needs its own error estimate.

**Failure test.** Two contexts with identical C and identical library responses but opposite unique target winners cannot be distinguished by those responses. With two equally likely contexts and complementary binary rewards, any shared decision loses half a point of expected reward. If the target is itself in the library, one-hot reconstruction is trivial. Demonstrate transfer by holding out an entire continuation from representation training and using a fixed small calibration split for its weights and B. Context-dependent policy mixtures, arbitrary new controllers and repeated replanning require fresh evidence.

**Design rule.** On a small training-only calibration panel, approximate the matrix with columns Dⱼ over shared context-action rows. For a fixed number of continuations select the subset minimizing worst cross-validated reconstruction span plus a penalty for coefficient amplification, using training-fold errors. Compare random, duplicate, high-return-only and unconditioned response selection. Use paired roots for cross-validation, noise-corrected spectra where replicates exist and held-out realized return as the deciding outcome. High rank alone is insufficient. This selection on conditional action differences and its integration into the visual prediction bottleneck are the proposed research contribution. Their novelty and practical advantage remain open.

## 4. Implement the minimal method and try to break it first

**Implementation after review.** Use a shared observation/history encoder, an action-conditioned latent transition, and a continuation readout of the predicted endpoint, goal and required action-history tail. Predict early success separately. For stochastic transitions use an appropriate predictive distribution or a direct conditional-mean head. Plugging an average state into a nonlinear value function has no general justification. Block the new score from reading raw pixels or candidate identity outside the latent path. Keep the original controller available and fixed. Fit the incumbent action scores out of fold. Train response outputs through the visual bottleneck against the centered vector of branch outcomes minus the frozen incumbent estimates.

    loss = visual successor prediction
           + λ × average squared error on conditional response vectors
           + μ × original behavior prediction on ordinary trajectories.

For deterministic shared interventions, include the difference of those residual vectors between poses in the response term and compare equal-weight, no-pair and shuffled-pair variants. With stochastic labels use replicated means. Preserve natural sampling through logged inclusion weights if oversampling conflicts. Under squared loss the population target is the conditional mean of the training label, by conditional variance decomposition. A misspecified incumbent shifts that target. The paired term can merely reweight contrasts, so it has to beat an equal-budget ordinary learner. Tune only on training/validation and record the weights. Behavior replay offers no safety theorem. Test preservation independently.

**First run controlled dynamics.** Use 20 paired seeds per setting, three or more contexts, action permutations, small and large menus, signal visible now versus only in history versus hidden, deterministic and stochastic transitions, early versus delayed rewards, and training libraries with known rank and deliberately missing directions. Induce acquisition, incumbent pressure and subsequent recovery in a separate training trajectory. Include a shared winner despite large response changes. Compare exact information value, reconstruction residual, coefficient norm, measured greedy regret and the bound. The theory fails operationally if most budgets are vacuous. Reject any pipeline that reports recovery from hidden information, uses partner-only candidates at deployment or fails action permutation tests.

## 5. One matched visual experiment

1. **Pilot data.** Use a training-only subset of 256 native and 256 paired roots to check restoration, timing and response diversity. Save the full step-25 simulator state, goal, elapsed time, hit flag, history and RNG. Verify identical continuation replay. Use the release and several frozen same-interface policies spanning different feedback behavior. Replaying the same continuation twice is a noise control. Inspect if the library actually changes useful action ordering before paying for a larger collection.
2. **Freeze design.** Select one shared deployable menu by training-only coverage and fixed compute, including release. Every method gets the same menu and branch labels. The old combined 15-plan oracle covered 975/1,024 native starts. This is a retrospective ceiling and adding plans costs compute. Test a fixed mixed eight-plan menu on fresh development data first. Prespecify the fallback when there is insufficient headroom. Keep the prior +3-point target. Do not select the menu on final scores.
3. **Matched comparisons.** Compare release, best frozen reader, ordinary end-to-end final-return regression, an explicit early-hit plus terminal-value model, generic multi-policy value prediction, response prediction without conditioning, the proposed method, and a score-only learner with identical observations. Compare selected against random continuations and against spending the same simulator budget on more single-policy roots. Include a Fork-style physical successor difference and D-JEPA-style ordinal control. Exact paper reproductions require their own verified implementations. Report direct INTACT and search methods separately. Use earlier H1 PEIRA + SVReg and SVReg checkpoints for the transfer check. Equalize measured simulator steps, label access, trainable parameters, updates and inference candidates where possible. Tabulate remaining cost differences.
4. **Causal attribution.** Independently screen a conflict panel with shared physical plans. Include common winners, no winners and nuisance-only changes. Measure held-out arm and object decoding, response error, goal geometry, intervention swaps, decision regret, rescue and harm across pre-pressure, pressure and recovery checkpoints. Freeze and refit the same probe family at each checkpoint. Swap recovered encoder and predictor separately where compatible. Require prior acquisition, subsequent degradation and recovery beyond ordinary matched optimization before using the title's mechanism claim. Gains only in a direct scorer or a stronger proposal generator have a different explanation.
5. **Resource priority.** GPU 0 and GPU 1 can run matched arms on different roots and then alternate method assignments across seeds. Cache branch endpoints, benchmark workers by verified roots per hour, and mirror partial evidence before increasing concurrency. Run three matched fits for development. Skip expensive confirmation if a simpler value model matches CPA, if the information screen fails, or if the result depends on privileged input. Prefer collecting a reusable matched panel to an open-ended sweep.

## 6. Confirm the claim and test portability

| Test | Change | Keep fixed | What would count against the method |
|---|---|---|---|
| Fresh PushT native | New episodes and goals | Prefix budget, release continuation and accessible plans | More rescues offset by lost wins |
| PushT interventions | Object pose at matched arm and goal, plus appearance-only changes | Identical physical plans on diagnostic pairs | Gains survive shuffled correspondence or vanish with shared commands |
| Held-out continuation | New feedback controller with limited head calibration | Encoder, predictor and data budget | No advantage over generic multi-policy learning |
| Cube after PushT review | Grasp relation and placement | Same learning rule, training design and resource accounting | Lift gain costs lower-target wins or fallback replay differs |
| Non-contact control | Reacher-like system with inertial or delayed dynamics and informative history | Same algorithm and hidden-history negative control | Benefit requires contact labels or environment-specific state at inference |

Each environment supplies its own feasible intervention, goal and bounded return. No object mask, simulator pose, contact label or alternate policy is required at deployment. Training needs restored branches or randomized overlap with justified counterfactual estimation. Single-action logs alone are generally insufficient. Guarantees cover the available menu and frozen continuation. Evaluate repeated online decisions as a separate endpoint under their induced distribution.

**Decision rule for review.** Before opening any new test outcomes, fix one candidate, the strongest validation-selected equal-budget comparator, splits, seeds, menu and code digest. Plan at least eight matched training seeds and calculate fresh root counts by paired simulation from development discordance with training variance, multiplicity and cluster dependence. Keep 1,024 new native and 512 new paired roots as development targets only if disjoint data are available. Reserve untouched confirmation IDs first. Use unfiltered native success as primary. Require ≥3 percentage points over the selected comparator, simultaneous lower bounds above zero against that comparator and release, and a lower bound above −2 points versus release on the independently defined easy stratum. Require a positive matched lower bound on independent conflicts and report all switched outcomes. Use prespecified family-wise 5% inference across these comparisons with paired root and seed resampling, checking coverage by simulation. Insufficient sample size yields a development result. A positive behavioral result with no acquisition-loss-recovery sequence supports utilization only. Stop before Cube for review.

**Figures to deliver.** Plot attainable rescues versus reached rescues, first-hit versus later recovery, true versus predicted endpoint substitution, conditional response spectra versus held-out return, per-root gain versus harm, and aligned longitudinal object/arm/geometry/decision trajectories. Show first successes and failures by a fixed ordering. Report actual throughput and cost per successful episode.

### Literature boundary

- [PEIRA](https://arxiv.org/abs/2605.17671) studies stability for its own objective. [The Content-Geometry Tradeoff](https://arxiv.org/abs/2611.35007) motivates separate content and geometry measurements. Neither supplies the proposed greedy control guarantee.
- [Fork-JEPA](https://arxiv.org/abs/2611.28350) motivates action comparisons from identical starts. [D-JEPA](https://arxiv.org/abs/2609.24749) makes ordinal candidate prediction a necessary control. [INTACT](https://arxiv.org/abs/2607.26056) motivates a separate direct-control comparison.
- [TD-MPC](https://proceedings.mlr.press/v162/hansen22a.html) already combines short rollouts with a learned terminal value. [Value equivalence](https://arxiv.org/abs/2011.03506), [predictive representations of state](https://papers.neurips.cc/paper/1983-predictive-representations-of-state.pdf), [auxiliary value prediction](https://papers.neurips.cc/paper_files/paper/2019/hash/3cf2559725a9fdfa602ec8c887440f32-Abstract.html) and [successor features](https://arxiv.org/abs/1606.05312) establish related principles. Learning multiple values, adding a terminal critic or using a low-rank factorization alone would be weak novelty claims. A deeper priority review is needed before claiming a new method.
