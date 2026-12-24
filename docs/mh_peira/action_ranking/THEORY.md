# Why action ranking requires more than readable state

[Protocol](PROTOCOL.md) · [Results](RESULTS.md)

Let x be the common start, g the target image and a an action sequence in a fixed feasible set A. Let p(a) be the simulated terminal cube position and p* the goal position. The physical score is J(a) = ‖p(a) − p*‖². Define two versions of the same latent criterion.

- U(a) = ‖ẑ(a) − z(g)‖² uses the model's predicted terminal code.
- V(a) = ‖z(o(a)) − z(g)‖² uses the encoder on the simulator's terminal image o(a).

The planner can use U. Computing V for every action is an oracle diagnostic. Both scores target a terminal state. A transient hit followed by departure can succeed in the closed-loop task while having large terminal J.

## A finite-set bound

If a_U approximately minimizes U with ε ≥ 0, a* minimizes J, and U = b + cJ + d on A with c > 0, then

    c[J(a_U) − J(a*)] ≤ ε + d(a*) − d(a_U)
                      ≤ ε + max_A d − min_A d.

Use U(a_U) ≤ U(a*) + ε and substitute the definition of d. Affine offsets therefore cancel. A uniform absolute error bound δ gives the weaker numerator ε + 2δ. If J(a*) is strictly within the success threshold and the regret bound fits inside that margin, the selected open-loop terminal state meets the same threshold. This result is conditional on reachability in A and controls only a terminal choice. It imposes no guarantees on receding-horizon CEM.

The exported bound uses a positive diagnostic slope from the spread of V and J in each evaluated bank. It is a retrospective scale for comparison. It gives no out-of-sample bound. We compute the residual span over the finite bank and check the inequality for exact argmin. An analogous inequality holds between U and V with c = 1.

## Three observable quantities

For deterministic tie breaking let a_V minimize V on the same A. The following identity uses one physical unit for every term, here distance in cm to aid interpretation.

    D(a_U) − D(a*) = [D(a_V) − D(a*)] + [D(a_U) − D(a_V)],
    where D(a) = √J(a).

The first bracket is nonnegative. It measures how selecting by the encoded terminal image changes the outcome relative to the best candidate. The second bracket is signed. Model prediction can accidentally improve the selected action under the physical criterion. The brackets compare choices and depend on the action set. They are neither causal effects of two independent subsystems nor upper bounds on closed-loop performance. Repeating the same comparison on the expert-inclusive bank tests sensitivity to reachable manipulation.

Proposal coverage is reported as the best attainable physical distance or the existence of a threshold hit over A. A deficit can arise even with perfect ranking. Conversely, adding exact expert actions changes the distribution of outcomes and can improve oracle coverage without improving the planner. Inspect rank correlation and decision regret together. Perfect ranking requires only a strictly increasing score transform. A high rank correlation can still miss the best candidate.

## Decoded XYZ criterion

Let P(z) = Wz + b be a fixed ridge readout fitted on the disjoint probe-fit episodes. The modified score uses the squared distance between P of the predicted terminal image code and P of the target code. Its affine offset cancels. Define errors

    e_d = P(z(o(a))) − p(a),
    e_m = W[ẑ(a) − z(o(a))],
    e_g = P(z(g)) − p*.

The modified score equals ‖p(a) − p* + e_d + e_m − e_g‖². If the combined error norm is bounded by η, then its deviation from J is at most 2‖p(a) − p*‖η + η². These are pointwise errors and can have opposing signs. Training-probe R² controls none of them uniformly. Encoding actual simulator endpoints removes e_m from this diagnostic, leaving terminal and goal decoding errors.

This analysis extends the prior exact PEIRA moment and independent-mode results. Those results concern how a missing direction can lower an objective under specific assumptions. They do not imply good action ordering, causal visual incumbent lock-in or stationarity of the combined objective. The task-supervised readout tests whether accessible cube information can improve a planner when used directly. It does not test whether PEIRA alone learns the correct planning metric. The ordinary criterion follows the latent terminal score in [LeWorldModel](https://arxiv.org/html/2603.19312v1). See [prior PEIRA derivations](../correspondence/THEORY.md) and [the original PEIRA objective](https://arxiv.org/html/2605.17671v2).
