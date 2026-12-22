# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

## Decision for review

Test whether a capacity-limited model can recover object information by learning **how the effect of a command changes with object pose**. Keep visual prediction, H1 PEIRA and SVReg. Replace the shared subtraction step with an auxiliary alignment loss on matched physical interventions. Begin with one fixed-budget PushT experiment. Cube and the confirmatory test pool stay closed.

[Verified branch snapshot](https://github.com/ChristianLin0420/SADL/commit/6c102183b3cbc398165c73eee29fe33b9206adf5) · [Prior report](https://github.com/ChristianLin0420/SADL/blob/6c102183b3cbc398165c73eee29fe33b9206adf5/docs/mh_peira/conditional/dynamic/report.pdf) · [Primary literature](RELATED_NEXT.md) · [New numerical comparison](split.csv)

![Archived split audit and finite example](comparison.png)

### Why this direction

The two-seed development study observed no qualifying prior orientation acquisition at the specified visit. All four dynamic blocks reverted to H1. The final rejected proposals averaged 54.30% success versus 55.08% for identically supervised, same-parent H1. The retained 55.86% came from H1. The model can usefully represent position while failing to retain a distinction that changes which command works.

I checked whether splitting the shared mask by response probability alone could help. I retained the stored projected matrices, whitening, direction definitions and median split, but allowed an independent mask for each low and high group. I dropped the global requirement for that comparison. I solved on fitting data only, then checked the corresponding separate episodes. Zero of eight low or high solutions passed both checks. Exact rational witnesses exclude any qualifying PSD mask on five of those eight fit/check pairs, even after dropping leakage from the upper bound. These five include two from an unstable parent. The remaining three are inconclusive and have proposed leakage of .209, .181 and .372 against .10. This post-hoc calculation uses no new trajectories. It cannot rule out other partitions, different features, learned nonlinear conditioning or a larger function class.

| Idea | What it addresses | Main limitation | Priority |
|---|---|---|---|
| Two masks for the current response split | Conflict between groups | Five within-group pairs still excluded | Low |
| Same-state action differences | Action-independent distracting motion | Pusher response still dominates and prior work already does this | Required baseline |
| Crossed pose and action alignment | Competition between shared and pose-specific action effects | Needs matched physical interventions and a reliable target | Primary |
| Additional dedicated object channels | Lack of representational capacity | Extra width alone could explain recovery | Equal-width ablation only |
| Larger or inverse-dynamics decision head | Predictive underuse | Can succeed with unchanged encoder | Secondary diagnostic |

## Six steps

### 1. Establish a decision that genuinely needs the object

Build randomized blocks with two physical object orientations, two or more identical candidate sequences, a common goal, fixed pusher state, velocity, nuisance rendering and valid initialization. Use a fresh reset, verify the commanded pose and velocity, and hash the full state before branching. Vary orientation first, then test translation separately. Give both pose rows the identical proposal set, including idle. Randomize candidate order jointly. Avoid leaking pose through the proposal generator, history, goals, metadata or row index. Use a symmetric proposal mixture and match the final decision protocol on an additional natural-start panel.

For a physical utility matrix \(U_{ia}\) define
\[
G=\frac1n\sum_i\max_a U_{ia}-\max_a\frac1n\sum_i U_{ia}.
\]
The first term is the best pose-aware value. Every pose-blind randomized selector uses one distribution over columns, giving a convex combination of the column means. Its regret is at least \(G\), achieved by the best shared action. Thus \(G>0\) exactly when the rows have no common maximizing command. An interaction contrast can be nonzero even if \(G=0\). For two equally likely poses and binary success, if both are reachable and their successful actions are disjoint, \(G=0.5\).

Estimate \(G\) for a prespecified distribution of matched scenes. Report reachability for both poses, common successes and gaps on all blocks. Report the conflict subset as a mechanism check. Keep simulator truth evaluation-only. Use development scenes for design decisions and leave fresh evaluation outcomes sealed. If the upper confidence limit on mean \(G\) is below the targeted gain from pose information on that panel, do not use that panel to support the intended claim.

### 2. State the mechanism and show when it can change capacity allocation

For a fixed context let \(Y\) be a matrix of independently measured visual outcomes with poses in rows and commands in columns. Center across commands with \(Q=I-\mathbf1\mathbf1^\top/k\). Let \(P\) subtract each matched block's mean across poses. The proposed auxiliary objective for prediction error \(E=\hat Y-Y\) is
\[
 L_\lambda = \|EQ\|_F^2+\lambda\|PEQ\|_F^2.
\]
Keep the ordinary absolute prediction objective. The first term matches ordinary action contrasts up to a known scaling. The second equals the error in pose-dependent action contrasts up to normalization. For two poses and two actions it is proportional to squared error on the four-outcome mixed difference. A row-only or common command effect cancels. Pusher changes caused by contact can survive, so measure object motion with a separately validated frozen visual feature and include a pusher-only negative control. Use a weak RGB target for the first test, retain an unprivileged frozen-feature control and report all supervision.

**Restricted capacity theorem.** Suppose \(YQ=\alpha u b^\top+\beta o c^\top\) with orthonormal left and right pairs, \(Pu=0\), \(Po=o\), and \(\alpha>\beta>0\). Among rank-one predictions, ordinary alignment selects the shared component. Weighted alignment selects the pose component precisely when \((1+\lambda)\beta^2>\alpha^2\), with a tie at equality. To see this, left-multiply by the invertible \(D=(I+\lambda P)^{1/2}\). Rank is unchanged and the two singular values become \(\alpha,\sqrt{1+\lambda}\beta\). Best rank-one approximation keeps the larger one, and inversion restores the original scale.

For a left direction \(w=u\cos\theta+o\sin\theta\), optimizing the right coefficients gives residual loss
\[
\alpha^2+t\beta^2-\frac{\alpha^2\cos^2\theta+t^2\beta^2\sin^2\theta}{\cos^2\theta+t\sin^2\theta},\qquad t=1+\lambda.
\]
Its second derivative at zero is \(2t(\alpha^2-t\beta^2)\). A previously stable shared optimum becomes unstable along that path. This applies to the profiled rank-one prediction problem. Under this model, one slot cannot preserve both components exactly. The general singular-value rule is standard. Test the distinctive claim that the predicted transition occurs when object and arm responses actually compete in a world model. Compare the rank-one loss, its curvature and empirical gradients under nonorthogonal modes, noise, partial contact and additional prediction losses. Never infer a neural optimization guarantee from this example.

**Representation necessity.** Let \(d_i\) be the independently measured difference between two actions for pose \(i\). If a common \(L\)-Lipschitz head has no side input revealing the pose, \(L>0\), and its errors are bounded by \(e_i\), then the triangle inequality implies
\[
\|z_1-z_0\|\ge (\|d_1-d_0\|-e_1-e_0)_+/L .
\]
An aliased pair incurs mean squared first-difference error at least \(\|d_1-d_0\|^2/4\), since the best common prediction is the midpoint. A positive bound requires independent target sensitivity. This is pairwise separation, with no guarantee of full pose decodability. A self-generated latent target can become zero after collapse.

**Connection to physical value.** Let the deployed score matrix be \(S\). Per row the regret of its maximizer is at most \(\sqrt{2}\|(S-U)_{i,:}Q\|_2\), by comparing the two selected coordinates and applying Cauchy–Schwarz. Thus average regret is bounded by \(\sqrt{2/n}\|(S-U)Q\|_F\). If that is below \(G\), the deployed policy beats every selector that ignores the matched pose under the same inputs. The bound can be loose. The squared score error decomposes exactly into a block mean term and an interaction term because \(P\) is orthogonal. Reducing the second term while losing the first can still worsen decisions. The physical guarantee uses the full deployed score and actual utility. An auxiliary visual readout alone cannot certify it.

### 3. Implement one learning intervention and a preservation control

Use the existing 192-dimensional representation, H1 optimizer, update count and absolute world-model objective. Train a shared low-rank response readout from the pre-action representation, commands and a common goal. Backpropagate the interaction loss into the encoder, then discard that readout before the locked downstream evaluation. Avoid normalization that mixes poses in the forward pass. Normalize the relative loss scale across methods, report actual encoder gradient norms after clipping and include a gradient-matched ordinary contrast. Freeze a small fixed set of candidate weights on independent development data in advance. Keep zero as the required control.

Preserve the incumbent in a controlled linear ablation by freezing an existing orthogonal output projector \(B\) and allowing changes only through \(z'=Bz_0+(I-B)r_\theta\), with \(z_0\) fixed. Then \(Bz'=Bz_0\) exactly. Any readout factoring solely through \(B\) remains unchanged. This holds even if training changes the residual, provided \(z_0\) and its normalization are truly frozen. A downstream layer that renormalizes the combined vector can break the assertion. Match teacher cost, frozen path and rank in the comparator. A learned pusher proxy may be imperfect. Never claim full pusher preservation from the algebra alone.

### 4. Separate prevention, recovery and acquisition

Use a controlled visual stress test with verified early pose acquisition, followed by pusher-dominated training. Freeze the induction schedule on separate development seeds. At fixed visits measure rotation, translation, pusher error, rank and prediction use, with original and nuisance-shifted renders. Retain the previous rotation criterion of earlier error at most .90, deterioration at least .10 and pusher deterioration at most .05. Use all prespecified seeds. If the unmodified reference does not lose acquired pose, label the result acquisition or underuse. Keep natural PushT separate from induced loss.

Start intervention both before and after the fixed competition interval on the same saved ancestors. The primary claim is post-loss rescue. Include matched restoration, gradient, EMA and exact next-step checks. A failure to acquire the initial pose means the experiment cannot support the paper's recovery claim. No selecting favorable checkpoints or dropping seeds.

### 5. Compare on one bounded PushT run

A proposed development budget is 256 independent training scene groups with two poses and 32 commands each, totaling 16,384 training branches. This matches the prior auxiliary rollout count but reduces the number of independent contexts. Use four new development seeds, for example 7520–7523 after checking availability, assigned in pairs across GPUs. Run one full learner per card with parallel generation and readout workers. Do not infer final power from these four seeds.

Primary comparison is weighted versus ordinary action alignment with the same fixed-width model, readout, absolute anchor, loss scale, training images, commands, gradient budget and restarts. A Fork-JEPA-style loss-only control must be labeled as such unless all published components are implemented. Add H1 alone, equally supervised H1, shuffled pose pairing, proper paired blocks with the wrong action correspondence, and a detached-encoder version. Include Slow SVReg as a representation baseline under its documented objective. Reuse identical training trajectories only when state, supervision and updates are identical.

Refit the frozen decision architecture identically for each saved encoder. Compare fixed-head transfer as a diagnostic. Test pusher-matched swaps of the proposed object component, random subspace swaps of equal dimension and a frozen-encoder control. Verify whether the preferred command changes in the physically correct direction. Record all harmful interventions and fallbacks. These swaps are mechanistic diagnostics and may move off the data manifold.

### 6. Decide once, using a physical endpoint

Freeze primary comparisons and confidence intervals before unsealing any confirmation scenes. Compare recovery against the strongest matched first-difference control, including arm preservation, and compare natural-start switched success against that control and matched H1. Retain the original practical objective of at least +3 percentage points with a positive simultaneous lower bound, a positive large-target lower bound and a small-target lower bound above −3 points. Require an upper bound below .05 on pusher error increase. Add a positive lower bound on regret reduction on the prespecified matched scene distribution. Use independent source clusters and model seeds, account for multiple primary contrasts and size the fresh study using observed development disagreement.

If only the stronger head wins, attribute the gain to decision learning. If weighting helps only after adding capacity, identify the capacity contribution. If the induced study improves but natural PushT does not, report the restricted setting. If ordinary action contrasts explain the effect, the CPA-specific claim remains unsupported. Stop before Cube and review. No further sequence of synthetic screens is proposed.

## Reproduce this planning audit

From the earlier SADL checkout, with NumPy, SciPy, Clarabel 0.11.1 and Matplotlib available, run the scripts below. The split calculation reads committed matrices, writes only beside these scripts and never trains. Optimization can vary numerically by platform. The saved rational factors permit a solver-independent check.

~~~bash
python ../CPA-review/PushT-next/verify_split.py
python ../CPA-review/PushT-next/check_split.py
python ../CPA-review/PushT-next/illustration.py
~~~

The proposal changes the supervision design and therefore requires a controlled simulator that supports matched resets. No weight, study size or new architecture is approved by the previous protocol. This is a review proposal.
