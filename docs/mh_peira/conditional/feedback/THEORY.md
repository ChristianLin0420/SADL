# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

## What the experiment can identify

Fix a pair of initial poses, one goal, identical initial command history, a finite common bank B, a deterministic feedback policy π, and a success deadline. Define Qᵢ(b) as the return obtained after executing five primitive commands b from pose i and following π thereafter. Let Vᵢ be its maximum over B and ρᵢ(b) = Vᵢ − Qᵢ(b). All measured first blocks use the environment's relative action coordinates. We use the RMS difference over the ten coordinates for distance. The action space is [−1,1] per component and the simulator applies a scale of 100. The bank is common to the two poses, including both reference proposals. No observation, candidate generator, or score can access a future label at deployment.

### 1. Finite-bank necessity, including its sharp form

Let Γ(r) be the minimum of (ρ₀(b) + ρ₁(c))/2 over b,c in B whose distance is at most r. It is nonincreasing since every feasible set is nested. For any deterministic policy whose two outputs are in B, its average regret is at least Γ of their measured separation, by feasibility. If the entire fixed-goal, fixed-history map from code to action is L-Lipschitz, this lower bound is at least Γ(L times code separation). Thus Γ(r) greater than an allowed regret requires more than r/L of separation when L > 0. No global L is estimated here.

For binary outcomes let Wᵢ be the winning prefixes. If either W is empty, the other row can use its own optimizer in both rows at zero regret. An intersection likewise gives zero. Otherwise the sets are disjoint and nonempty. Put d* = min distance between a member of W₀ and a member of W₁. Below d* at least one loss is incurred, and using one winner twice attains that bound. At or above d*, both can win. Consequently

    Γ(r) = ½ 1{W₀ and W₁ nonempty, disjoint, and d* > r}.

We report the empirical distribution of d* with zeros in nonconflicts. Γ(0) is the exact difference between unrestricted per-pose and best common-prefix success under the frozen continuation. It measures a cost of forcing a shared first block. It does not force the later policy to ignore pose. Critically, this differs from the gain available by correcting a poor shared choice. Extending B can create or remove conflicts. Nothing here certifies a lower bound for unrestricted continuous policies or a gain for learning a new encoder.

If every Q estimate has uniform absolute error at most ε on the frozen bank, maxima and selected entries each move by at most ε. Therefore every regret, its average and its minimum over any fixed feasible set move by at most 2ε. This holds simultaneously in r. Under n independent bounded [0,1] repetitions per cell, the usual two-sided Hoeffding bound and a union bound over M cells give ε = sqrt(log(2M/α)/(2n)). Deterministic replays test implementation fidelity. They add no independent contexts.

### 2. What changes in the training signal

Select the nearest winning first block in standardized action coordinates for each pose, retaining the original if no winner exists. On deterministic conflicts every changed target corrects a failed prefix under the reference continuation. For detached labels bᵢ and normalized actor outputs μᵢ, put eᵢ = μᵢ − bᵢ. All squares below are coordinate means. Define M as the squared midpoint error and C as the squared error of the difference. Expansion cancels cross terms and gives

    I = (‖e₀‖² + ‖e₁‖²)/2 = M + C/4
    CPA = I/2 + C/4 = M/2 + 3C/8.

Weighted imitation minimizes I over the same conflict rows. The balanced implementation evaluates M + C/4 as a numerical control. Relative to I, CPA halves the midpoint coefficient and multiplies the difference coefficient by 1.5. With unconstrained outputs and identical targets both share the zero-error minimizer. Their optimization dynamics differ. For a coordinate rescaled to ordinary scalar squares the Hessian of I is the identity and that of CPA has eigenvalues 1/2 and 3/2 along common and antisymmetric modes. This is a reweighting of two directions. It cannot identify an unobserved interaction by itself.

For p coordinates, C = ‖μ₁−μ₀−(b₁−b₀)‖₂²/p. Differentiating at equal predictions yields −2(J₁−J₀)ᵀ(b₁−b₀)/p, where J is the Jacobian through the actual shared actor and its visual inputs under the declared goal stop. Nonidentical inputs need not give a nonzero parameter gradient. A shared additive bias cancels exactly. The logged gradients are measured at the actual models, not a synthetic equality point. A nonzero gradient says that a computational path exists. It cannot establish that the encoder is necessary for a return change. The common share in conditional.csv is the squared norm of the average policy update on the two poses divided by the mean squared update, in standardized coordinates. This is a fraction of command displacement energy, not explained reward.

### 3. Separating first actions and later feedback

With reference π, candidate μ, and the real initial distribution, define H(μ,π) to execute μ's first block and then π using the observed state and previous executed action. Algebra gives

    J(μ) − J(π) = [J(H(μ,π)) − J(π)] + [J(μ) − J(H(μ,π))].

The first term tests an intervention on the executed prefix. The second includes later action and occupancy changes. The comparison is exact for this order of replacement and the measured sample, with no linearization. Prefix experiments use the same 3072 continuation as data collection. For 3073 and 3074 compare their hybrids against their own unadapted hybrids to isolate the additional effect of adaptation. Changing from 3072 as a whole combines training seed and adaptation.

More generally make success absorbing and augment the state by time and observed history. Set terminal value zero and pay a unit reward at the first success. Taking the conditional expectation of reward plus next reference value minus current reference value under μ yields the reference advantage of μ's action. Summing over time telescopes all value terms apart from the negative initial reference value, so the difference in expected return equals the sum of expected reference advantages on μ's visited histories. A guarantee would require controlling those advantages or bounding the change of distribution. Selected successful training prefixes alone provide neither. Replay and a finite preservation check do not imply a uniform preservation guarantee.

### 4. Prediction versus goal geometry

For a goal embedding g, a predicted endpoint p and its true image encoding t, the squared-distance score error equals 2〈t−g,p−t〉 + ‖p−t‖². Even exact action differences allow a common translation of the endpoints and hence a different ordering. Separately, exact endpoint scores can disagree with success after feedback. Replacing p by t holding actions, scorer and future controller fixed measures the net change attributable to this substitution. Offsetting gains and losses must be reported. A near-zero average cannot prove a perfect predictor or locate all failures in geometry. We measure centered effect R² as one minus the total squared error between within-start centered predicted and encoded endpoints divided by the total centered encoded energy. The scores compare five-action endpoints with a 25-action goal. No extrapolation to long-horizon CEM follows.

The interpretation is informed by [Fork-JEPA](https://arxiv.org/abs/2611.28350), [How World Models Misjudge Actions](https://arxiv.org/abs/2612.32755), [Planning from Imitation](https://arxiv.org/abs/2612.22322) and the [prior comparison](../downstream_review/SOURCES.md). The original [PEIRA](https://arxiv.org/abs/2605.17671) result does not supply a convergence or control guarantee for the actor objective here.
