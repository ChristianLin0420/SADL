# Appendix A · What the objective can establish

[Manuscript](PAPER.md) · [Direct implementation](../../../src/mh_peira_svreg/mh_peira.py) · [Numerical checks](../../../experiments/correspondence/check.py)

## A1. Exact first variation

For a finite batch or a population with finite second moments, write S = E[xyᵀ + yxᵀ], N = E[xxᵀ + yyᵀ] and Q = (N + λI)⁻¹. For λ > 0 the solve exists since N is positive semidefinite. Use the same definitions separately at every lag. From dQ = −Q(dN)Q and cyclicity of trace,

    dE = −½ tr(Q dS) + ½ tr((QSQ + λI) dN).
    ∂E/∂xᵢ = ((QSQ + λI)xᵢ − Qyᵢ) / n.
    ∂E/∂yᵢ = ((QSQ + λI)yᵢ − Qxᵢ) / n.

The n pairs have equal weight. Reused frames accumulate gradients from both roles. Thus evaluating Q and QSQ at the current exact moments and treating them as constants in the linear functional of S and N recovers the gradient. A second derivative must differentiate those matrices too. The [earlier audit](../MATHEMATICS.md) discusses the shared encoder constraint.

The implementation initializes each moment with the first batch, then uses new-batch weight .05 + .225(1 + cos(π min(t,T)/T)) for t ≥ 1. Q and QSQ are formed from the stored moments. The discrepancy in the x gradient, multiplied by n, is (Q̄S̄Q̄ − QSQ)x − (Q̄ − Q)y. With spectral norm, the resolvent identity gives ‖Q̄ − Q‖ ≤ ‖N̄ − N‖/λ². Adding and subtracting Q̄SQ̄ gives

    ‖Q̄S̄Q̄ − QSQ‖ ≤ ‖S̄ − S‖/λ² + 2‖S‖ ‖N̄ − N‖/λ³.

This bound quantifies a possible error source. It does not assert small drift. No global convergence claim follows. The implementation uses full-precision moment inputs, double-precision solves and gradient clipping after combining losses. The [original PEIRA result](https://arxiv.org/html/2605.17671v2) has a different scope.

## A2. Independent mode and the joint objective

**Proposition.** Suppose a scalar stationary signal u with mean zero, variance v > 0 and signed lag correlations ρₕ is appended at amplitude ε to an unused coordinate. Suppose all contemporaneous and lagged cross-moments with the existing coordinates vanish. With nonnegative weights summing to one,

    ΔE(ε) = Σₕ wₕ [λₕvε² − ρₕvε²/(λₕ + 2vε²)].
    ΔE″(0) = 2v Σₕ wₕ (λₕ − ρₕ/λₕ).

**Proof.** The additional blocks in S and N are the scalars 2ρₕvε² and 2vε². Cross blocks vanish, so the old terms cancel. Differentiate the scalar difference twice. With common λ the curvature is negative exactly when the weighted mean correlation exceeds λ². For a stationary AR mode with 0 < φ < 1, ρₕ = φʰ ≤ φ. Adding positive weight at larger lags weakens this local effect under common ridge. For an oscillation with uniformly random phase the correlation is cos(hω) and can change sign. This argument explains why more lags need not help even when the object is persistent.

For a twice differentiable parameter path that realizes this mode, the direct combined objective has curvature κ_pred + κ_var + αΔE″(0). A sufficient local condition for a negative direction at a stationary point is κ_pred + κ_var < −αΔE″(0). This requires a common full gradient of zero, a realizable tangent, and smoothness or a suitable one-sided argument at a hinge. Other coordinates may already be occupied. A shared contact-driven encoder need not permit this path. An encoder-only negative direction at a nonstationary point cannot certify a saddle. The 40 full-parameter searches supply no verified instance. See the [stationarity report](../rescue_evidence/RESULTS.md).

## A3. Exact permutation identity and phase preservation

**Proposition.** Fix the encoder, n retained source and future pairs and an arbitrary bijection π of the future rows. Denote correct and permuted moments by L and C. The following holds at the same parameters, before any independent optimizer step.

    N_C = N_L,   Q_C = Q_L = Q,
    E_C − E_L = ½ tr[Q(S_L − S_C)]
              = (1/2n) Σᵢ [‖xᵢ − yπ(i)‖²_Q − ‖xᵢ − yᵢ‖²_Q].

**Proof.** A bijection preserves the sum of future outer products. Expand each square under Q and cancel the two marginal sums. The sign depends on pairing. Both sides define the same differentiable function of shared encoder parameters if Q is differentiated and π is held fixed. Once training paths differ, Q can differ too.

For permutations within source time t, subtract within-bin means from x and y. The cross-sums of means and residuals vanish separately in either pairing. The phase mean product is unchanged. Consequently the difference above depends only on paired residual cross-products under the common Q. In a population idealization with independently redrawn futures conditional on t, the expected permuted cross-moment still contains the symmetrized product of conditional means. The difference is the symmetrized average conditional cross-covariance. Our finite rotation excludes same-episode matches, so its residual cross-product need not be zero. This explains how the control retains phase structure. It does not isolate a pure episode-identity effect from physical jump size.

**Support proof.** In a time bin with n rows and largest episode count m, each retained row from that episode needs a partner outside it. At most min(n, 2(n−m)) rows can remain. Remove max(0, 2m−n) rows of that episode, group equal episodes contiguously and rotate by floor(n′/2) among n′ retained rows. Each group now has size at most floor(n′/2), so no retained index lands inside its own group. Empty bins contribute no rows. This attains the upper bound and preserves the matched marginals. See [matching code](../../../experiments/correspondence/match.py).

At the first production update C minus L energy was positive for all twelve parents, mean 3.258, range 2.043 to 4.213. This is a manipulation check. Later gradients, clipping and model states diverge.

## A4. Why an excellent decoder can coexist with poor planning

**Counterexample.** Let the state be object and arm error relative to the goal and the code be (object, M × arm) for M > 1. Both variables are perfectly linearly decodable. Two reachable endpoints (0, 1) and (1, 0) have squared latent costs M² and 1. A planner with exact dynamics minimizing that cost chooses the larger object error. Scaling the object coordinate instead reverses the decision without changing optimal linear readout.

**A sufficient condition.** On a common candidate set let J be the true terminal physical cost and Ĵ the model score. Suppose |Ĵ(a) − b − cJ(a)| ≤ δ for all candidates, with c > 0. Let â be ε-optimal for Ĵ and a* minimize J. Then

    cJ(â) + b ≤ Ĵ(â) + δ ≤ Ĵ(a*) + ε + δ ≤ cJ(a*) + b + ε + 2δ.

Thus physical regret relative to the best candidate is at most (2δ + ε)/c. For a distance threshold, an attainable margin larger than this bound suffices for that terminal choice. Readout alone does not bound δ. A different proposal may change the best attainable candidate, while receding-horizon execution may change terminal outcomes. Our success data do not estimate a uniform bound. Testing model scores against physical outcomes for the *same* candidates would directly address this gap.

## A5. Numerical checks

The [offline checker](../../../experiments/correspondence/check.py) uses 96 double-precision pairs and a fixed within-group permutation. Energy identity error was 8.9 × 10⁻¹⁶ and maximum gradient discrepancy was 1.7 × 10⁻¹⁷ or less. Direct-energy Hessians at correlations −.25, 0, .01, .5 and .995 agreed with the formula within 3.6 × 10⁻¹⁵. These checks catch sign and factor errors. The algebra carries the claims.
