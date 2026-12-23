# What conditional predictive alignment can guarantee

## Decision value

Fix an episode distribution, goal, menu, first action duration, continuation and evaluation budget. X contains the available history and menu, including actual proposed commands. C is any deterministic coarsening retaining all the side information a reference reader uses. Each feasible index is available under both information sets. A policy restricted to C can always be run with X. Assume finite menus, bounded responses, and either controlled execution of the commands or sufficient identification assumptions. Let Q(X,a) be the expected return conditional on X under that intervention. With a first hit H and a later hit L, the success label is H + (1−H)L. No independence assumption is needed.

For Z equal to X or C write V(Z) = E maxₐ E[Q(X,a)|Z]. Choose the lowest-index conditional maximizer r*(C) for measurability. Then

    I = V(X)−V(C) = E[maxₐ Q(X,a) − Q(X,r*(C))] ≥ 0.

The equality uses iterated expectation. The integrand is nonnegative, so I is zero exactly when a C-measurable optimizer attains the fine optimum almost surely, including cases with ties. Observations can differ arbitrarily on actions that never need to be selected. For any C-policy r and X-policy g, adding and subtracting both optima gives

    J(g)−J(r) = I + (V(C)−J(r)) − (V(X)−J(g)).

Thus a gain over r can come entirely from using C better. Finite neural readouts on different inputs estimate accessibility within model classes. They cannot determine the Bayes terms on natural images. Unique codes, a powerful proposal generator or sparse support can make the distinction unidentifiable. The physical diagnostics hold first commands fixed across the two poses. The production-style readers see only their own commands.

## Greedy selection from a finite response library

Let P subtract the within-menu mean. For controller j define Bⱼ=E[PQⱼ|C] and Dⱼ=PQⱼ−Bⱼ. Centering keeps all preferences unchanged. The population minimizer over unrestricted X-functions of squared error on centered observed outcomes minus a fixed estimate of Bⱼ equals PQⱼ minus that estimate. This follows by expanding the square around the conditional mean. The cross term has zero conditional expectation. If the estimated baseline is wrong, the residual includes its error. Cross-fitting limits direct in-sample reuse but cannot prove that this nuisance estimate is accurate.

For target j and fixed weights w, write Dⱼ = Σ wₜDₜ + u. Define span v = max v − min v. Assume mean span error β for the target baseline, at most ε for each response estimate, mean span of u at most ρ, and sum of absolute weights at most κ. For reconstructed score S = estimated Bⱼ + Σ wₜ estimated Dₜ, the expected regret of its maximizer g is bounded by β + κε + ρ.

**Proof.** Let a maximize Qⱼ and b maximize S at the current history. Put e = S − PQⱼ. The true gap is S(a)−S(b)+e(b)−e(a) ≤ span e. Apply subadditivity and absolute homogeneity of span to the baseline, source errors and residual. Take expectations with fixed weights and substitute into the preceding identity. Thus

    J(g)−J(r) ≥ I + (V(C)−J(r)) − β − κε − ρ.

No first-order or randomized-policy approximation occurs here. An approximate maximizer adds its score shortfall to the error budget. Fixed calibration weights can be treated as fixed on independent evaluation data. Input-dependent weights require a different expectation bound. If two equally likely contexts have identical C and library responses but opposing unique binary winners on two actions, every rule using only that information earns at most 1/2 while the informed optimum is 1. No unrestricted transfer guarantee follows.

**Finite diagnostics.** In the synthetic test the exact response tables supply the unknown means. We test the inequality with the actual errors, including estimation error in the coarse target. A certificate over the optimal coarse action requires the budget to be below I. This is an oracle calculation and supplies no predictive confidence interval. In the PushT pilot the fixed offset is the fitted reference output or zero. We subtract that same offset from observed labels and predictions, so the finite residual identity is exact with β absorbed into the residual. We verify the span inequality on measured tables. No estimate of the population I or uniform approximation quality is claimed.

## Is the continuation library informative?

At a fixed start let Yₐⱼ be the measured binary outcomes of candidate a followed by controller j. The expected benefit of being told the identity of a uniformly sampled controller when choosing the prefix, assuming perfect table knowledge, is

    G = meanⱼ maxₐ Yₐⱼ − maxₐ meanⱼ Yₐⱼ.

The maximizer of the second term loses one unit for each individually solvable controller that it fails to satisfy. Divide by the number of controllers. This proves nonnegativity and gives the exact zero condition, a shared winner on all individually solvable controllers. Columns with no successful action place no constraint. Restricting to rows where every controller has a winner would miss some conflicts. The two-controller comparison to release, physical pose conflict and G are different statistics.

G is a property of this finite experiment. A small G limits gains from observing controller identity at test time. Auxiliary supervision might still regularize a predictor even when G is zero. Each method uses the same first plans. Changing feedback cadence also changes computation and cannot constitute a matched runtime improvement.
