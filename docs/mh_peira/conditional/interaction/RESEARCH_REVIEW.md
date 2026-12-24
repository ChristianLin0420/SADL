# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

## Literature review and theoretical scope

**Recommendation — keep training on hold.** The [acquisition records](acquisition.csv) show four acquired representations and zero qualifying losses. In the [corrected paired comparisons](contrasts.csv), weighting changed refitted success by −0.98 percentage points, native rollout by −0.39 and success on matched scenes by −0.49. Each pointwise 95% interval includes zero. The paired repeat reuses the same scenes and seeds. It tests sensitivity to rendering and cannot establish equivalence or independent replication.

### What the literature already establishes

| Primary source | Result and limit for CPA |
|---|---|
| [The Content–Geometry Tradeoff, Appendix A.5, Proposition A.2](https://arxiv.org/html/2611.35007v1) | Two independent stationary modes with separate action drivers compete for one coordinate, under gradient flow with an optimal least-squares predictor and SVReg. The local growth rate concerns a perturbation at an incumbent equilibrium. A finite decrease in visual probe quality alone cannot establish that mechanism in a nonlinear shared encoder. |
| [PEIRA, Propositions 4.3–4.4 and Appendix B](https://arxiv.org/pdf/2605.17671v2#page=6) | The stable-equilibrium characterization uses the two-encoder functional objective under Assumption A and distinct canonical correlations, with a regularization cutoff. The [shared-encoder discussion](https://arxiv.org/pdf/2605.17671v2#page=25) invokes symmetric views. Applying this result to directional temporal transitions with auxiliary losses, Adam and EMA requires a new argument. |
| [Fork-JEPA, §§3.3–3.6, Propositions 2–3](https://arxiv.org/html/2611.28350v1) | Matched differences identify local linear response on the excited span when both branches start from the same state, differenced residuals are conditionally mean zero and the design has full second moment on that span. Its planning bound concerns finite candidates, deterministic fully observed dynamics, isometric reference features, bounded distances and Lipschitz dynamics. CPA needs separate evidence for a state-dependent effect, including coverage within each state class. |
| [Predictive Representations of State](https://proceedings.neurips.cc/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html) and [Hilbert Space Embeddings of Predictive State Representations](https://proceedings.mlr.press/r11/boots13a.html) | Action-conditional predictions of future observations and conditional operators over continuous actions and observations are established representation strategies. A new operator parameterization alone has a high novelty burden. |
| [Modelling Transition Dynamics in MDPs with RKHS Embeddings, Theorem 3.2](https://arxiv.org/pdf/1206.4655#page=5) | A discounted planning guarantee retains iteration error, value-function approximation error and worst-input embedding error multiplied by a function norm. An average embedding loss on observed commands supplies none of the required uniform control by itself. |
| [The Value Equivalence Principle](https://arxiv.org/abs/2011.03506) and [Successor Features for Transfer in Reinforcement Learning](https://arxiv.org/abs/1606.05312) | Planning guarantees depend on the policy and value classes or the reward family. Successor-feature reward transfer assumes shared dynamics. Moving from PushT to Cube changes the dynamics, which calls for independent evidence of transfer. |
| [Action-Sufficient Goal Representations](https://proceedings.mlr.press/v306/hyeon26a.html) and [Le Cam meets LeCun](https://arxiv.org/abs/1402.4884) | Action sufficiency can fail despite exact value sufficiency in hierarchical goal-conditioned control. Generic feature quality can be studied through decision-theoretic deficiency. CPA should specify which state distinctions and downstream decisions it preserves. |
| [INTACT](https://arxiv.org/abs/2607.26056) | The proposed inverse operator shares action semantics across local transitions and longer-range goals. This is a useful competing explanation for downstream gains when an action head changes. Holding the decision system fixed remains important for attributing a recovery effect to the encoder. |

### What the current derivation permits

The [projection proof](proofs.tex) and [implementation](../../../../experiments/cpa_interaction/subspace.py) apply separately to each observed command bank. Holding its centered feature matrix fixed, an unrestricted row fit gives the projection onto the command span for every positive relative weight. The projection uses all outcome labels on that bank. It is an oracle calculation, with no out-of-bank prediction guarantee.

On the corrected panels, [mean mixed errors](auxiliary.csv) are 0.1178 for weighted and 0.1129 for ordinary alignment. The zero-interaction reference is 0.1137. About 0.0444 and 0.0439 lie outside their respective learned spans. Each span was learned independently. The in-span remainder combines information lost in encoding, readout restrictions, sampling error and optimization. It cannot uniquely diagnose any of these causes. The [gradient audit](gradtable.tex) also shows different encoder gradient magnitudes despite similar average feature-gradient budgets.

### A task-independent statement to demand of a modification

Let a command be a fixed intervention sequence and let its expected outcome feature be μ(x,a). For a declared family of terminal utilities suppose the expected utility at each candidate admits the approximation

$$U_w(x,a)=b_w(x)+\langle w,\mu(x,a)\rangle+r_w(x,a),\quad \|w\|\le B,\quad |r_w(x,a)|\le\eta.$$

Suppose a predictor using only the encoded state and commands gives an estimate of μ with maximum pairwise difference error ε over the candidate bank, in the norm dual to the one on w. If the decision rule maximizes its predicted linear utility, its regret is at most **Bε + 2η**. Subtract the predicted scores of the optimal and selected commands. Their difference is nonpositive. The remaining contrast error is bounded by duality and the two utility residuals. The result holds for every member of this family. An optimality margin greater than the bound preserves the unique best action. When the deployed scorer differs, include its maximum pairwise score discrepancy as an extra term.

This elementary consequence is a specification for a future theorem, with no novelty claim. It highlights three requirements.

1. **Control the full action contrast.** Across-state centering deletes common effects that can determine the winning command. Any anchor must predict those effects on the same scale as the interaction.
2. **Make the utility class explicit.** For a discontinuous success event, a conditional mean of position and orientation can lose probability mass information. Include the event in a fixed feature family, bound the approximation residual, or justify a margin condition. A goal-dependent feature requires declaring the goal among the inputs. Independent randomization or valid identification conditions are needed to interpret observational estimates as intervention effects.
3. **Prove a property of the learning update.** A credible contribution would show when an update reduces lost, decision-relevant contrasts while bounding degradation of incumbent contrasts under finite resources. State what happens when the two requirements are incompatible. Demonstrate identifiability, control of estimation error on held-out commands and a failure condition for the proposed optimizer. Projection identities or generic regret inequalities alone do not establish that property.

This review is a targeted primary-source comparison. The cited results constrain novelty claims, and the literature search cannot establish a first-of-its-kind claim.

### Additional challenge from direct decision learning

[Do Latent World Models Really Select the Right Actions?](https://arxiv.org/abs/2609.05461) measures ranking quality by executing the candidates already considered. [D-JEPA](https://arxiv.org/abs/2609.24749) learns decision-relevant relations between candidates using executed outcomes and realizes them in native planning geometry. [Decision-Metric Alignment](https://arxiv.org/abs/2608.18746) treats candidate margins, ranking and latent distortion explicitly. [INTACT](https://arxiv.org/abs/2607.26056) ties local action supervision to goal-conditioned action production. These comparisons make a new ranker or a new gap diagnostic a weak standalone contribution. Test a common-world-model update under the same deployment interface as the controls.

The proposed mathematical tools have precedents in [optimal transport](https://arxiv.org/abs/1803.00567), [decision-focused learning to rank](https://proceedings.mlr.press/v162/mandi22a.html) and [multiple-gradient descent](https://www.numdam.org/item/CRMATH_2012__350_5-6_313_0/). Their application to paired command selection helps distinguish what current measurements can establish. The method would still need to explain when preserving incumbent skill permits a previously ignored state distinction to change downstream decisions.

### Independent decision audit

On the two equally weighted matched panels, the corrected weighted scorer achieves 18.99% versus 34.53% under a uniform draw. Keeping its two choices but allowing the best possible reassignment across the two poses reaches 23.58%. A policy that preserves the exact same command marginal in every block cannot exceed this ceiling. The finding concerns a fixed action distribution. A constraint protecting useful incumbent outcomes can still allow that distribution to change.

For a fixed scorer, taking the best score among two uniformly drawn commands succeeds on 39.38% of matched cases, while taking the best among all 32 succeeds on 18.99%. On the natural panel, the corresponding rates are 33.93% and 54.10%. The score is evaluated with repeated frames, zero context and a different command generator on matched scenes. The panels do not isolate the cause of the reversal. Changing the candidate budget solely on these development results would hide this limitation.
