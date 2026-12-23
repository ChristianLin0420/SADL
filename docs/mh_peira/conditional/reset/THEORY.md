# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

## Theory note for the reset

This is a candidate result for a controlled model. Sections 1–5 give derivations. Section 6 defines the unproved transfer to the visual system. [Decision and proposed experiments](README.md) · [Priority checks](LITERATURE.md) · [Executable checks](check_reset.py)

### 1. Where the extra barrier comes from

Let x and y be the same fixed dictionary of current and successor observations at a chosen action horizon. Assume both have mean zero and identity covariance. Let a common rank-k code be Uᵀx and Uᵀy with UᵀU = I and P = UUᵀ. Include a constant test ψ₀ = 1 and action tests ψ₁…ψₘ. For the exact regression equivalence assume E[ψψᵀ | x] = I, as with orthonormal tests of independently randomized actions. Define Cⱼ = E[ψⱼ x yᵀ]. Regress Uᵀy on features ψⱼ Uᵀx, using a separate matrix per channel. The feature covariance has jk block E[ψⱼψₖ UᵀxxᵀU] = δⱼₖ I. Least squares therefore explains

    J(P) = ∑ⱼ ‖Uᵀ Cⱼ U‖²_F = ∑ⱼ ‖P Cⱼ P‖²_F.

Minimum squared error is k − J. This is a profiled, whitened, bilinear, no-stop-gradient predictor. The predictor must be refitted for each P. A separate action-only regressor, when included, adds ∑ⱼ ‖Uᵀ E[ψⱼy]‖², a linear trace term, since its features are orthogonal to the products above. Carry that term unchanged on both sides of a comparison. Our worked example has zero action-only covariance. Nothing here asserts that a Transformer has already fitted these regressions.

The same current and future bottleneck occurs twice in J. To expose an interaction when one side is weak, replace one endpoint at a time by the full reference, averaging the two explained energies.

    S(P) = ½ ∑ⱼ (‖P Cⱼ‖²_F + ‖Cⱼ P‖²_F) = tr(P M)
    M = ½ ∑ⱼ (Cⱼ Cⱼᵀ + Cⱼᵀ Cⱼ).

These are forward regressions with different compression at the two ends. No time reversal, object coordinates, reward, simulator label or goal-conditioned output is needed. A reported action-only analysis excludes ψ₀. Any fixed nonnegative channel weights can equivalently be absorbed into the matrices by their square roots when defining the scores. The plain regression equivalence above uses unit weights.

### 2. Exact barrier, intervention and falsifiable predictions

Assume the Cⱼ are simultaneously diagonal in an orthonormal basis. For each coordinate i let cᵢ be the vector of its diagonal coefficients over channels, with strength Gᵢ = ‖cᵢ‖². The same expression holds for rotating one selected coordinate i into one missing o, keeping the remaining selected coordinate axes fixed. Let p = sin² θ be signal share, Δ = Gₒ − Gᵢ and D = ‖cₒ−cᵢ‖². Ignore constants from untouched axes. Expansion gives

    J = ‖(1−p)cᵢ + p cₒ‖² = Gᵢ + Δp − Dp(1−p)
    S = (1−p)Gᵢ + pGₒ
    Fβ = (1−β)J + βS = Gᵢ + Δp − (1−β)Dp(1−p).

We maximize Fβ. The parameter β interpolates two mathematical objectives. It is not a neural loss coefficient. For 0 < Δ < D, p = 0 is locally stable under J despite a strictly better endpoint p = 1. The second angular derivative of Fβ at zero is 2[Δ−(1−β)D]. The sign changes at βc = 1−Δ/D. At equality the leading gain is quartic. If D = 0 no such barrier exists. If Δ ≤ 0 this argument gives no preference for the object.

For gradient ascent in θ,

    dp/dt = 4p(1−p)[Δ−(1−β)D(1−2p)].

Below threshold, the separatrix is p* = ½[1−Δ/((1−β)D)]. Above threshold all nonzero initializations in (0,1) move toward the stronger mode. Time to p₁ > p₀ is bounded above by [logit(p₁)−logit(p₀)] / [4(Δ−(1−β)D)] by integrating the logit derivative. The bound is exact at β = 1. Exactly zero remains stationary even then. An SGD escape result would additionally need a nonzero seed, excitation or a perturbation argument.

**Why this comparison is informative.** For any rank-k projector J ≤ S, as proved below. In the common diagonal basis S is maximized on the k largest strengths and there J = S. Thus the globally optimal value and at least one optimal coordinate subspace are identical for every β. An eigengap makes that subspace unique. An observed change in the basin cannot be attributed to a preference for a different optimal endpoint in this model. For selection among many modes, every omitted stronger mode yields an improving rotation under S. A coordinate incumbent is locally attracting for J only if every feasible exchange has negative maximization curvature, barring degenerate cases. For diagonal matrices the quadratic terms in independent exchange coordinates sum, by expanding the projector to second order. A single scan cannot certify a local minimum of a neural network.

A useful preservation example adds a third independent coordinate with strength 0.90 and capacity two, with pusher 0.90, nuisance 0.36 and object 0.64. In the common diagonal model the top two retain the pusher and the object. Rotation of the nuisance leaves the pusher exactly unchanged. With only one channel of capacity no objective can preserve both independent dimensions exactly. The code figure illustrates the harder tradeoff at rank one.

### 3. From representation to a real decision in the example

Let Xᵢ, Xₒ, εᵢ, εₒ be independent standard normal, and A an independent uniform sign. Set Yᵢ = 0.6 Xᵢ + 0.8 εᵢ and Yₒ = 0.8 A Xₒ + 0.6 εₒ. Use ψ = (1,A). The two C matrices are diag(0.6,0) and diag(0,0.8). Thus Δ = 0.28, D = 1 and βc = 0.72. At β = 0 a stronger object cannot invade from below 36% share. At β = 1 the time to move from 1% to 90% is log(891)/1.12 ≈ 6.06 in gradient-flow units.

The decision is to choose the sign A before the transition to maximize Pr(Yₒ > 0). For Z = √(1−p) Xᵢ + √p Xₒ, the conditional mean of Xₒ is √p Z. Thus A = sign Z is optimal. The conditional noise in A Yₒ is independent normal, so success equals the probability that two centered unit Gaussians of correlation 0.8√p have the same sign. By rotational symmetry their sign-disagreement wedges occupy angle 2 arccos(0.8√p) out of 2π. Hence

    Pr(success) = ½ + arcsin(0.8√p) / π.

It increases from 50% at zero to 79.52% at full recovery. This is a statement about a specified decision problem with an optimal readout. The arm carries no reward here. Choosing a reward on the arm reverses the preference. The example uses a signed action response and does not model contact physics.

![Analytic limit](mechanism.png)

### 4. Beyond independent modes, a certificate and its failure

Set Q = I−P. The four blocks PCP, PCQ, QCP and QCQ are orthogonal under the Frobenius inner product. Consequently

    ℓ(P) = S(P)−J(P) = ½∑ⱼ (‖PCⱼQ‖² + ‖QCⱼP‖²) ≥ 0.
    E = ∑ⱼ ‖Cⱼ‖²,    E−S(P) ≤ E−J(P) ≤ 2[E−S(P)].

For a leading projector Pₛ of M and an optimal P* for J, 0 ≤ J(P*)−J(Pₛ) ≤ ℓ(Pₛ). Indeed J(P*) ≤ S(P*) ≤ S(Pₛ). Also E−J(Pₛ) ≤ 2[E−J(P*)]. This type of two-mode approximation bound is related to truncated higher-order SVD. The sharper data-dependent check is whether the off-diagonal energy ℓ itself is small. For a candidate P̂, replace the right side by S(Pₛ)−S(P̂)+ℓ(P̂). This checks both optimization and compression losses.

For δ = λₖ(M)−λₖ₊₁(M) > 0, the diagonal mass lost inside the top-k subspace equals mass moved outside. Each such unit costs at least δ. Thus S(Pₛ)−S(P*) ≥ δ ‖Pₛ−P*‖²_F/2. Combining gives ‖Pₛ−P*‖²_F ≤ 2ℓ(Pₛ)/δ. If ‖M̂−M‖op ≤ η, an empirical leading projector loses at most 2kη on S by applying the trace inequality to each projector. Carry that term plus ℓ evaluated at the empirical projector into the J gap. A sample confidence statement needs a justified η. Report split stability and uncertainty, never substitute the empirical eigengap alone for a population guarantee.

**Counterexample checked in code.** At rank one take C₁ = .8 e₁e₂ᵀ, C₂ = .5 e₃e₃ᵀ and C₃ = .1 e₁e₁ᵀ. M = diag(.33,.32,.25). S selects axis one, whose J is just .01. Axis three attains .25. A directed response needs both endpoints to be represented and a single coordinate can capture only one. The very large leakage .32 warns against deployment. This is a matrix counterexample to a universal approximation claim about captured energy. It does not require that a particular robot realizes these matrices.

**A finite-action bridge.** For an independent whitened current x and goal g, consider a decision score q = ∑ⱼ ψⱼ(a) xᵀCⱼg with supₐ ‖ψ(a)‖ ≤ B on the candidate set. Replace Cⱼ with PCⱼP. Cauchy–Schwarz and independence give expected maximum absolute score error ≤ B√(E−J(P)). The selected-action regret under q is at most twice this by adding and subtracting the approximate scores of the best and chosen actions. For a true conditional utility u and deployed score s, add twice each expected supremum discrepancy between u and q and between the projected approximation and s. Add search suboptimality if s is not maximized. Under dependent goals replace the independence step by an appropriate fourth-moment bound or measure the error directly. This bound is about expected utility on a candidate set. It cannot certify native closed-loop success, where state visitation, proposal coverage, score mismatch and replanning matter.

### 5. Statistical estimator for images

For each training window define X, Y, and the physical command chunk A. H includes the pre-action information used to model behavior. Use fixed tests rⱼ(A) and ξⱼ = rⱼ(A)−mⱼ(H), mⱼ = E[rⱼ | H]. A moment E[ξⱼ f(X)g(Y)ᵀ] with X measurable in H equals E[f(X) Cov(rⱼ,g(Y) | H)ᵀ] with the corresponding vector convention. It targets state dependence when f is centered. If g(Y)=a(H)+B r(A)+noise and Var(r|H) is constant with mean-independent noise, this weighted moment vanishes for state-independent B. Varying exploration variance can mimic interaction. An action sequence responding to intermediate observations can also carry policy feedback. Logged action moments are associations. Independent randomized open-loop commands on cloned starts are needed for the proposed physical check.

For a fixed feature g, cross-fit m and n(H)=E[g(Y)|H]. Subtracting both estimates produces a conditional moment bias equal to the product of their errors, since both true residuals have conditional mean zero. This is a known residual covariance argument. For moving g, a stale n requires rechecking that condition. The proposed simple logged implementation uses only cross-fitted m and explicitly retains its first-order nuisance bias. No double-robustness claim.

Estimate ‖E Z‖² for a matrix moment Z from the inner product of two independent episode-batch means. Its expectation is correct for fixed transforms. Squaring a single batch mean adds its sampling variance. With independent groups, normalized code and reference rows z and f, a pair i,l contributes for the exposed score

    ½ [∑ⱼ wⱼ ξᵢⱼ ξₗⱼ] [
       (zᵢ · zₗ)(f'ᵢ · f'ₗ) + (fᵢ · fₗ)(z'ᵢ · z'ₗ) ].

Primes denote successors. The compressed comparator uses (zᵢ · zₗ)(z'ᵢ · z'ₗ). Do not zero negative estimates. Use disjoint episodes, exclude overlapping same-trajectory pairs and split matched roots together. A shared batch-normalization statistic, online whitening and shared augmentation RNG can break independence. Either use independent normalization groups or report the resulting minibatch objective and compare to a fixed-normalizer diagnostic. Per-row external features are detached. Both learned endpoints receive gradients across the two terms.

### 6. Exact scope in an end-to-end system

With z = Uᵀφ and fixed whitened φ, this construction recovers the trace formula. With a learned nonlinear encoder z, the mixed moments are observable but there need not exist a common projector in that reference span. Further, if maximizing a host score H(θ) + τ S(θ), the local angular curvature is H″ + τ S″. An adverse host curvature can overwhelm the new term, or a nonzero first derivative can invalidate stationary-point language. Test the actual optimizer, residual alignment, rank, gradients and endpoint interventions. Do not equate βc with a chosen τ. The field still needs a credible test for real path dependence, a noise analysis of the estimator, and evidence that the model uses the recovered signal. No strict-saddle theorem about the whole visual JEPA is claimed.
