# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

## What can be preserved

Let the K rows of p and t denote predicted and measured endpoints in the same frozen feature space, using the same physical commands. Put e = t − p. For mean preservation take P = I − 11ᵀ/K. For release protection also set the first row and column of P to zero and use the centering projector on K−1 remaining commands. Each is symmetric and idempotent. Its range is exactly the allowed changes, of dimension (K−1)d or (K−2)d respectively for K ≥ 2 and d channels. In particular strict protection at K = 2 permits only zero.

Write D = Pe. For any admissible U, the components (I−P)e and D−U are orthogonal. Thus

    ‖e−U‖² = ‖e‖² − ‖D‖² + ‖U−D‖².

Consequently D uniquely minimizes measured squared error in the allowed space. Non-increasing error is equivalent to membership in the ball about D of radius ‖D‖ within that space. The improvement at αD is α(2−α)‖D‖². The proof requires the measured e. On unseen scenes the student enforces the linear constraint alone. A different goal can change which admissible correction wins. A fixed release endpoint can also lose when another score overtakes it.

For a predictor f evaluated individually on an action, requiring ∑ f(a) = 0 on every possible menu forces f = 0 whenever arbitrary single replacements are possible on the common domain. Subtract the equations for menus differing in one command. All values then agree and the sum forces that constant to vanish. A fixed reference distribution removes query-list dependence by subtracting its expectation, but then only that distribution has zero mean. In the experiment, the original pose's own support centers the crossed commands for assignment. The deployed candidate set remains list-dependent. Even a goal-blind network can indirectly see goal information through that support.

## Why the teacher can win while the student fails

For a mixed menu define W as candidates that succeed within the recorded horizon and m as the maximum teacher score on W less the maximum outside W. If m > 0 and the largest absolute student score discrepancy δ is below m/2, every losing score is below the student's score at the teacher's best winner. Indeed the gap is at least m−2δ > 0. This applies to the actual nonlinear scores. The converse fails, since a constant score shift can make δ arbitrarily large with no ranking change. Stable ordering breaks ties in the stored menu. For expected reward in [0,1], if W includes only ε-optimal commands, certified decisions have regret ≤ ε. The result requires known or reliably bounded expected rewards and gives no stochastic confidence from a single observation.

Let R count certified rescues on original failures. Let U count mixed original wins without the certificate. All-win rows stay wins and all-failure rows cannot get worse. Every other original success either remains successful by the certificate or is in U. Summing yields a net change ≥ R−U. The bound can be negative. Our labels come from recorded actions, so this test is retrospective. The teacher is selected using those outcomes, and its performance has no policy interpretation.

Let X contain everything accessible before acting, including any proposal information. Let T denote the verified or fallback correction. For a square-integrable student f, conditioning on X gives

    E ‖T−f(X)‖² = E ‖T−E[T|X]‖² + E ‖E[T|X]−f(X)‖².

The cross term vanishes by the defining conditional expectation identity. If two equiprobable hidden states have the same X and disjoint winning sets, any randomized rule on X wins with probability at most 1/2, by summing its probability mass on the two sets. Adding a discriminating history can remove this obstruction. The controlled sign experiment constructs such pairs, with disjoint correct action signs. This is a possible mechanism. The PushT inputs are not known to be indistinguishable.

## Can scaling alone fix transfer?

Stack one fit's validation rows within a domain. For nonzero stacked target T and prediction U, define ρ = ⟨T,U⟩/(‖T‖‖U‖) and r = ‖U‖/‖T‖. Expansion gives

    ‖T−αU‖² / ‖T‖² = 1 − 2αρr + α²r².

At α = 1, improvement over zero requires 2ρ > r. Completing the square gives the best nonnegative scalar α* = max(0,ρ)/r and the maximum fraction of squared target error it can remove, max(0,ρ)². A zero prediction removes zero. This is an optimistic diagnostic using validation targets, never a fitted deployment parameter. It bounds a single global rescaling within each fit and domain under this metric. A change of direction, retraining, per-input scaling or the discrete decision objective is outside the bound. [Checked per fit](alignment.csv)

## Loss and implementation checks

On mixed menus the student hinge is the squared positive part of 0.01 minus the winning gap. For other menus it is zero, including its derivative. A finite sentinel −2 in the earlier maximum over an empty winner set instead produced (2.01 + max score)² on all-failure menus with bounded probability scores. Its gradient pushed down the highest score, despite there being no successful alternative. For an unbounded score head the sentinel could even exceed real losing or winning scores. The corrected code masks nonmixed rows explicitly, uses the floating-point minimum for excluded entries, and averages over the full batch. Every correction worker checks an all-win row, an all-failure row, a mixed inversion outside [−2,2] and a satisfied mixed constraint. The historical runs remain identifiable as legacy rows. The teacher considers only mixed rows with bounded scores for margin feasibility.

In the capped diagnostic, g is the regression derivative in output space and h the weighted decision derivative per row. Choose λ = min(1, ‖g‖/(2‖h‖)) for nonzero h. Then ⟨g,g+λh⟩ ≥ ‖g‖²/2 by Cauchy–Schwarz. This protects a first-order descent direction in free output coordinates. Shared parameters, the centered projection, extra paired predictions, finite steps and AdamW preconditioning prevent extending that claim to training loss or decisions. The gradient replay separately records full parameter norms before clipping.

For the assignment diagnostic, choose physical commands a,b whose successes reverse across poses 0,1. The correct association has larger total score exactly when s₀(a)−s₁(a) > s₀(b)−s₁(b). Additive pose-only and command-only terms cancel in this difference. Average strict wins within each eligible root before averaging roots. This statistic measures a ranking interaction. It need not imply improved greedy decisions among eight own proposals.
