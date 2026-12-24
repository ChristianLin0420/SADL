# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

## The local result, its proof and its limits

The [prospective derivation](../return/NEXT_PLAN.md) is the starting point. We consider one commitment followed by the same frozen continuation. Each row supplies measured returns Y in [0,1]^K on a finite feasible menu. A policy observes history, current image and goal. Only during training and evaluation do we cross the states and compare their outcomes. A single stochastic outcome is a sample of the response, not an exact conditional mean. The calculations apply to the population under matched sampling or a specified empirical table.

### 1. Protection and scoring

Let P be fixed linear readouts of a code z and let N have orthonormal columns in the nullspace of P. The proposed representation is z' = z + ηNHφ(x), with the nuclear norm of H at most one and ‖φ‖₂ ≤ 1. Then Pz'−Pz = ηPNHφ = 0 identically. The representation displacement has norm at most |η|. This is conditional on a nonempty writable subspace. The six measured readouts are coordinate functions of arm and object position plus sine and cosine of orientation. Fitting those readouts uses privileged training state. Protecting them does not prove that all object information or nonlinear behavior has been preserved.

For a fixed predictor and frozen readout, b is the original logit vector. For each action compute gₐ = Nᵀ∇z bₐ by differentiating the entire five-block rollout, holding the goal and submitted actions fixed. Put cₐ=max(1,‖gₐ‖₂) and dₐ=gₐ/cₐ. D has rows dₐᵀ. The proved score is b+ηDHφ. The related nonlinear comparator bₐ+(bₐ(z')−bₐ(z))/cₐ has this derivative. The practical control experiment scores the actual bₐ(z') without the scaling. These are three distinct policies. All primary decisions use a deterministic argmax on the practical scores. No gradient passes through the proposal generator.

### 2. Directional derivative and paired evidence

With π = softmax(b), r = DHφ and J(η) = E[softmax(b+ηr)ᵀY], differentiation gives π'ₐ=πₐ(rₐ−πᵀr) at zero. Therefore J'(0) = ⟨M,H⟩ with M = E[Dᵀ(diag π−ππᵀ)Y φᵀ]. The coefficient of candidate a is πₐ(Yₐ−πᵀY). For binary outcomes every successful alternative has nonnegative weight and every failure has nonpositive weight. A constant return row contributes exactly zero. Shared parameter changes can still hurt some winners. Saturation can remove almost all gradient.

We use native return, paired return and half the difference between paired return and the return after swapping only the new visual feature. Write vᵢ = Dᵢᵀ(diag πᵢ−πᵢπᵢᵀ)Yᵢ. For a pair, the third derivative matrix is (v₁−v₀)(φ₁−φ₀)ᵀ/4 by expanding the two averages. Common visual observations and equal response gradients cancel. The two menus can differ. This identity tests information use within a policy interface. It does not isolate physical action effects. For the separate physical test we hold the same 16 actual plans available to both poses. Even that test cannot identify unobserved actions or exclude differences in reachability.

### 3. Common direction and rank

Define γ = max over ‖H‖*≤1 of minⱼ ⟨Mⱼ,H⟩. Replace the minimum by the minimum over convex combinations w of the objectives. The two sets are convex and compact, and the objective is continuous bilinear. Minimax interchange and nuclear/operator duality yield γ = min over w in the simplex of ‖Σⱼ wⱼMⱼ‖op. This minimum is positive exactly when the compact convex hull excludes zero. No positive solution excludes a strictly first-order common direction in this class only.

Suppose γ>0. A primal optimizer must have unit nuclear norm by scaling. Its singular value decomposition is a convex combination of unit rank-one atoms. Under a minimizing w each atom pays at most γ on the mixture. Their weighted average equals γ by primal and dual optimality, so each nonzero weight lies in the exposed maximizing face. Its vector of m objective payoffs lies in the affine hyperplane w·v=γ. Carathéodory's theorem on that hyperplane yields a mixture of at most m of the atoms with the same payoffs. Its rank is at most m. If the maximal singular value is simple a single leading outer product suffices. At multiplicity, choosing one arbitrary singular vector may violate other objectives.

The implemented column generation alternates a leading singular atom with a finite simplex linear program. A feasible atom mixture gives a lower bound and every feasible w gives an upper bound. The maintained primal mixture is used for the update. The six empirical gaps were below 5.2×10⁻¹¹, and the solutions had rank one or two. This rank guarantee concerns one local step. It does not give a sufficient total dimension for a world model. [Direction evidence](directions.csv)

### 4. Finite step, saddle and policy mismatch

At any η, differentiating twice gives the per-row second derivative Eπ[(Y−EπY)(r−Eπr)²]. Its magnitude is at most Varπ(r) ≤ 1 since |r|≤1 and 0≤Y≤1. Averaging, and the scaled difference for the swap objective, preserve the bound. Thus for each j and η≥0,

    Jⱼ(η)−Jⱼ(0) ≥ η⟨Mⱼ,H⟩ − η²/2.

If the minimum population slope is c>0 then η=c guarantees at least c²/2 for each objective. For H=UVᵀ initialized at U=V=0, both parameter gradients vanish. A feasible H=U₀V₀ᵀ with positive minimum slope gives the path (tU₀,tV₀) and simultaneous lower gain t²c−t⁴/2. This is positive for sufficiently small nonzero t. Negative curvature for each negative-return objective along that path follows by differentiating at zero. A nonzero aggregate gradient ensures a stationary zero-factor saddle for that aggregate by also negating the direction. It is a specific parameterization result. The experiment does not establish that ordinary JEPA training reached such a saddle.

If a nonlinear score differs from the proved linear score by at most δ in sup norm, integrate its softmax directional derivative between the two scores. The derivative has absolute value at most δ since the return is bounded and the perturbation has magnitude at most δ. Subtract δ from the lower bound. The step tables measure deviations of the scaled nonlinear score on finite samples. A measured maximum is not a uniform population bound. For greedy decisions a baseline gap greater than 2η cannot be overturned by the linearized score. Outside that condition even the direction of the greedy return change is uncontrolled. Subtract the initial deficit relative to release when considering any comparison with a deterministic incumbent.

### 5. Independent slopes

Within one root the derivative is a covariance between a variable in [0,1] and one in [−1,1], of magnitude at most 1/2 by Cauchy–Schwarz. This remains true after averaging poses and for half the swap difference. Conditional on the fixed training solution and independent roots, a simultaneous one-sided Hoeffding lower bound is the empirical mean minus sqrt(log(m/α)/(2n)). We give m=3 within a fit and m=18 over all fits and menus, at α=.05. These bounds concern the sampled domains. They do not transfer from the single-change generator to the two-change test. The lower bounds are all negative. The test is inconclusive for small positive slopes, and several empirical slopes also change sign. [Independent measurements](cert_derivatives.csv)

### 6. Verification

Both CUDA devices ran 24 float64 examples apiece. Maximum autograd discrepancy was 2.61×10⁻¹⁸ or less, finite difference discrepancy below 8×10⁻¹², permutation error below 1.2×10⁻¹⁶, with 240 checked inequalities. The analytic and automatic Hessians agreed at both zero-factor examples. A tied diagonal case required a mixture in our solver and opposing matrices had zero common value. The checks demonstrate implementation consistency only. [GPU 0](proof0.json) · [GPU 1](proof1.json) · [Solver](../../../../experiments/cpa_escape/direction.py)

The optimization builds on established minimax, low-rank and multi-objective methods. The [prior-art discussion](../return/NEXT_PLAN.md) places it relative to PEIRA, Fork-JEPA, D-JEPA, INTACT and low-rank gradient initialization. No priority claim is made.
