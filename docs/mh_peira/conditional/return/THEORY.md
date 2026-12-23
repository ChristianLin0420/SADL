# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

## What this experiment identifies

Fix the goal, simulator protocol, information available at the decision time, plan duration and reference continuation. Write Qᵢ(a) for the expected 50-step success of playing the 25-action block a at pose i and returning to the reference. The observed deterministic indicator is the response on this simulation path. In stochastic domains a single path cannot identify the expected response. Our repeated simulations check reproducibility in the same environment only.

### Assignment and choice

For any finite common action bank let sp(v) = max v − min v. Let S be the predicted score, E = S − Q, A = sp((E₀ + E₁)/2) and B = sp(E₁ − E₀)/2. Define Δ(V,a,b) = [V₁(a) − V₁(b) − V₀(a) + V₀(b)]/2.

1. The value difference of assigning a to pose 1 and b to pose 0 versus the reverse equals Δ(Q,a,b). Taking a maximum over a,b shows sup |Δ(S,a,b) − Δ(Q,a,b)| = B. On a wrong decision, including an adverse tie, zero lies between these two signed gaps. Its regret is at most B.
2. For each pose, let Fᵢ be the available subset of the common bank. Let b maximize Qᵢ there and a maximize Sᵢ there. Then Qᵢ(b) − Qᵢ(a) ≤ Eᵢ(a) − Eᵢ(b) ≤ sp(Eᵢ). Writing Eᵢ as the mean plus or minus half the difference and using sp(u+v) ≤ sp(u)+sp(v) gives regret ≤ A+B. For an approximate score maximizer, add the score shortfall. For a comparator using the pooled bank add its advantage over the optimum in Fᵢ. If absolute label errors are uniformly bounded by ε, the empirical regret bound extends to expected regret with +2ε by comparing the two values. No such uniform bound was verified for new stochastic systems.
3. For multiple states, replace the mean by any common weighted mean with nonnegative weights summing to one and B by maxᵢ sp(Eᵢ−mean E). The same proof holds. For a score L-Lipschitz in the complete changing code z with L>0, |Δ(S,a,b)| ≤ L‖z₁−z₀‖ by the triangle inequality. Thus ‖z₁−z₀‖ ≥ (|Δ(Q,a,b)|−B)₊/L. A separate action path, object-correlated proposals or extra visual features preclude an encoder-only reading of that bound. This experiment certifies no Lipschitz constant and no learned invariance.

### Why passing the average budget can be uninformative

For every additive Sᵢ(a)=uᵢ+v(a), the row difference is constant across actions. Therefore B = B₀ = sp(Q₁−Q₀)/2 exactly. For binary returns this is one on reversal pairs, one half when the difference visits zero and one sign only, and zero if the difference is constant. On the 512 training pairs mean B₀ was 0.50879. Consequently every additive scorer is feasible for the empirical constraint mean B ≤ 0.55, including an action-blind constant. This does not say it minimizes the rest of the objective. On shifted data B₀ was 0.45117, CPA 0.46476. A direct quantitative diagnostic follows from the reverse triangle inequality,

    mean B₀ − mean B ≤ mean sp(S₁ − S₀) / 2.

A strictly positive left side would rule out the additive family on this measured panel. A nonpositive one does not prove additivity. Indeed, pairing mattered against the shuffled control. A low worst-case span also need not rank actions correctly. Shrinking score differences can lower span error on ties while removing signal on reversals. The loss is sensitive to score units, so a large B from an ordinal comparator alone cannot establish worse decisions.

### How much can conditioning matter under the actual interface?

For binary outcomes and a common bank, compare the oracle using one action per pose with an oracle that knows the pair but must choose the same action for both. If neither succeeds, if only one pose is solvable, or if a shared winner exists, the two have equal optimal mean success. When both are solvable with disjoint winner sets, the independent oracle gets 1 and the shared oracle gets 1/2. Thus their difference is exactly the conflict frequency divided by two.

Apply this separately to physical plans and to transform indices. The latter compares row-specific transforms of each pose's own reference plan. Identical indices can produce different physical actions. On shifted pairs the pooled value of conditioning by this definition was 11/512 = 2.15 points. For feasible transform indices it was 7/512 = 1.37 points. Only five conflicts coincide. This is a difference of two hindsight optima, **not an upper bound on improvements over the released policy or any learned baseline**. Conditioning could also improve selection on the many one-sided cases. Requiring a three-point policy lift purely from these oracle differences has no justification.

### What protects the reference?

For a single switch with baseline action r define d(a) = Q(a)−Q(r). If all prediction errors |d̂(a)−d(a)| ≤ ε simultaneously and the selected d̂(a)>ε then d(a)>0. Keeping r has d(r)=0. Thus expected performance is no worse under these assumptions. Validation selection alone cannot establish that condition. With binary matched outcomes the exact sample change is (wins rescued − wins lost)/N by cancellation of agreements. Zero switches guarantees equality by construction.

For a more targeted future objective, let Y(a) be the paired binary outcome contrast with r. For fixed deployment conditioning and action, the squared error against Y decomposes into Var(Y | x,a) + (d̂−E[Y | x,a])². Its population minimizer recovers the conditional advantage under representative sampling and matched continuation. This is ordinary conditional regression and is not a novelty claim. Under unrestricted coverage it can exploit pairing, but a finite fit can still miscalibrate rare losses. The next independent falsifier should compare it to strong all-action regression under identical interventions, measure realized downside on changed decisions and test across held-out environments. None of those guarantees follows from small empirical B.

See the [design proofs](../feedback/NEXT_PLAN.md), [source audit](../feedback/NEXT_SOURCES.md), [interaction data](budget.csv), [support data](availability.csv) and [computational checks](../../../../experiments/cpa_return/verify.py).
