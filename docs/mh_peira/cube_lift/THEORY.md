# What the lift intervention tests

## Finite-bank coverage and decision error

For a fixed start simulator state, goal position p*, and 25-action command a, let J(a) = ‖p(a) − p*‖² in m². The production planner minimizes predicted latent endpoint distance U(a). In the cross-score audit V(a) is the squared distance obtained by encoding the actual simulated endpoint image. V uses simulator outcomes and serves as a retrospective diagnostic.

Let B_i be the commands scored by planner i and a_i its returned command. CEM returns the clipped final elite mean, which need not belong to B_i. Define A_i = B_i ∪ {a_i}, m_i = min over A_i of J, and r_i = J(a_i) − m_i.

```text
J(a_1) − J(a_0) = (m_1 − m_0) + (r_1 − r_0).
```

The left and right sides compare commands at the same state. The oracle term describes an attainable error for each bank. The nonnegative regret within each bank can increase or decrease across policies. Coverage refers specifically to whether B_i contains a hit. Adding a_i to the regret reference set ensures that the realized command has a nonnegative regret even when its mean lands closer to the target than all scored candidates. Terminal coverage uses action 25. Any-time coverage checks every action through 25. Both are scored by offline replay starting from the archived integration state.

For constants b and c > 0 with U(a) = b + cJ(a) + d(a) on A_i, write ε_i = U(a_i) − min over A_i of U. Let a* minimize J.

```text
c[J(a_i) − J(a*)]
  = U(a_i) − U(a*) + d(a*) − d(a_i)
  ≤ ε_i + max_A d − min_A d.
```

A sufficient hit certificate adds this bound divided by c to m_i and checks against .04². The audit computes a positive reference slope from the finite-bank spreads of V and J. The slope and residual span are retrospective. They estimate no uniform bound on new commands. The signed difference J(argmin U) − J(argmin V) describes how substituting predicted images in latent space changes the selected action on the audited set. The signed difference J(a_i) − J(argmin U) compares a returned mean with the lowest-scored candidate in that set. It combines selection over adaptive sampling and averaging, with feasible-set dependence in both terms. See [the previous proof and diagnostics](../action_ranking/THEORY.md).

In closed loop, the solver executes five primitive actions and replans. Its observed binary first hit over 50 executed actions is a separate physical outcome. Success under a terminal open-loop certificate depends on executing the full certified sequence from the audited state.

## Direction routing and the lower-target bound

Define G as the image router's single decision at the episode start. Let Y₀ and Y₁ be binary success for the standard and routed policies, coupled with the same action samples and simulator restart. For G = 0, verifying equality of executed commands and success timing establishes equality of Y₀ and Y₁ for the fallback.

```text
Y₁ − Y₀ ≥ −1[G = 1]
E[Y₁ − Y₀ | lower] ≥ −Pr(G = 1 | lower).
```

This is a bound for a fixed router over lower goals drawn from the evaluated population. The upper confidence limit on activation uses whole goals as the unit. The one-sided exact binomial upper limit after zero activations in n independent goals is 1 − .05^(1/n). The calibration quantile comes from labeled probe-fit episodes. Conditional lower-goal calibration is checked on the planning data. Identical replay and a one-sided paired interval also assess lower-target performance directly.

## The development rule with unfinished banks

A physical terminal hit is a witness for coverage. A negative label requires checking every scored candidate. During the audit, set each unresolved enhanced label to zero and each unresolved standard label to one to compute the smallest possible full-sample gain. For an unrouted goal policy coupling gives a zero difference regardless of its unknown coverage. The opposite assignments give the largest possible gain. Each unknown label belongs to {0, 1}, so every eventual full-sample estimate lies within those limits. When the lower limit exceeds the registered 10 points, the empirical coverage condition is established even with unfinished banks. This finite-sample argument uses no statistical extrapolation and leaves the final paired uncertainty calculation unchanged.

The intact commands in the first routed CEM round are shared across checkpoints. A command can supply a witness to multiple banks only after matching the recorded command, initial integration state and target. Offline evaluation uses the original MuJoCo simulator. Comparing latent scores, fitting the router, and choosing actions never uses these witnesses.

## Relation to PEIRA

For a stationary independent mode with variance v and lag-one correlation ρ₁ appended to an unused representation direction, the exact H1 energy has local curvature 2v(λ − ρ₁/λ). The negative-curvature condition is ρ₁ > λ². The derivation requires vanishing cross moments, a realizable encoder direction, and direct differentiation of the solve. A stationary point of the full objective also depends on the prediction and variance terms. Cube involves contact, a shared encoder and a trained predictor. The [prior theory](../correspondence/THEORY.md) gives the assumptions and the matched-pair identity.

The proposal intervention changes the finite set searched by the planner and uses identical frozen checkpoints, image routing, training library and budget across the three representation arms. The difference in their policy gains estimates whether late H1 benefits differentially from this controlled change. A visual post-loss recovery claim would require evidence that the visual baseline acquired and then lost the signal and that alignment restored it. The earlier visual analyses address acquisition and information geometry.
