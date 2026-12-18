# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

**Six-step proposal for review · 18 December 2026**
[Verified branch snapshot](https://github.com/ChristianLin0420/SADL/tree/6694b52d7424e944295c324ced862b24d99a2ae9) · [Previous report](../selective/MANUSCRIPT.pdf)

## Decision to make

Can a model discover a rarely moving object from observations and randomized commands, recover its predictive information under competition with the arm, and make better physical decisions while retaining arm competence? Keep the original question and the H1 comparison. Treat an improvement shared equally by all encoders as a useful shared method. A CPA-specific claim needs an incremental effect under identical treatment.

On the previous 16 seeds, ten-command conditioning removed about 0.42% of the signed object alignment. Simply restoring that quantity offers limited leverage. The old filter restored +.10139 along the arm and −.04158 along the true object. At fixed choices, the estimated projected benefit of −.09206 became a cost of +.01652 after excluding the arm. Physical cost rose .01683. On independent balanced starts the C10 override raised regret by .06946. These are development findings. They motivate the following falsifiable proposal.

## 1. Establish where the failure enters

Use only archived seeds 11200–11215 for diagnosis. Freeze H1, C00, H10 and C10 checkpoints, banks, starts, goals, action indices and noise. H10 and C10 share guard and retention. C10 also conditions temporal alignment on history. Keep the earlier whole-code policy and the failed calibrated policy visible.

* First change only the metric on identical endpoint pairs. Report arm leakage, projected versus physical differences, sign disagreements, and contact, near-contact and far strata. Next allow reranking, explicitly separated from the fixed-choice test.
* Construct paired diagnostic observations by changing arm position while holding the object fixed, and vice versa, with the same noise, goal and background. Keep displacement magnitudes matched. Label these observation interventions as sensitivity tests. Evaluate reachable, paired command trajectories separately.
* Compare a ground-truth object projection of simulated endpoints, a decoded latent endpoint, and a predictor rollout. Use independent continuations for expected costs and fresh shocks for evaluation. Track how much of the available improvement survives each stage. Privileged references are diagnostic only.

If even a true object target on frozen predictions cannot recover useful ranking, prioritize the predictor comparison in Step 4. Do not spend the experiment tuning a confidence threshold on the old proxy.

## 2. Identify changing action response without relying on a contact classifier

The current benchmark has a randomized Gaussian command $a$ independent of the pre-action state. Consider a one-step observation increment

$$y=b+(A+cB)a,$$

where $A$ is constant arm response, $B$ is the object response, $c$ is the binary pre-command contact switch with mean $p$, and $(b,c)$ is independent of $a$. The drift and additive noise in $b$ may depend on contact. Fit the average response $D=E[ya^\top]=A+pB$. Then $r=y-Da=b+(c-p)Ba$.

For $d$ command coordinates let $w=(\|a\|^2-d)/2$. Gaussian symmetry gives $Ew=0$, $E[wa]=0$, $E[waa^\top]=I$. Expanding the residual product gives

$$G=E[wrr^\top]=p(1-p)BB^\top.$$

This isolates **variation in command response**. The constant arm term cancels even when the switch is difficult to predict. In the current orthonormal simulator, the range of a rank-two $B$ identifies the two object displacement directions. With $p=.05$ and gain .35 the two population eigenvalues are only .00582. Sampling error is a serious risk.

Fit $D_1,D_2$ on disjoint episode folds and form the symmetric cross product of their two residuals on a third fold. For fixed fit errors $E_i=D_i-D$, conditional expectation equals $G+\mathrm{sym}(E_1E_2^\top)$, where sym averages a matrix and its transpose. Thus the extra operator error is at most $\|E_1\|\|E_2\|$. Quantify held-out sampling error separately by episode. Use Euclidean observation coordinates for the primary estimate. If reducing dimension, freeze a training-only orthogonal basis and report discarded signal separately.

Prove and numerically check the identity, the fit-error term and the leading-subspace perturbation bound. Compare against the old one- and five-step response filters at equal sample budgets. Derive the no-contact and always-contact nulls. With multiple varying actuators $G$ contains covariance terms and may identify several causes. Include a second slow switched actuator, state-dependent arm gain, persistent background and command-dependent observation noise. Report ambiguity and abstention. A feedback policy or different camera model requires a new derivation.

**Proposed diagnostic thresholds for approval.** On development require at least 12/16 replicated detections, paired evidence of reduced arm leakage and preserved object sensitivity, and mean squared projection of equal-length arm-only displacements at most 10% of object-only projection. Require a null false-activation audit with uncertainty. Use training-only shuffled commands and fold stability to decide activation. For the shuffle null, permute the weights against already formed residuals by whole episode. Shuffling the command inside the fitted residual could introduce an artificial effect. Never orient a filter using physical axes. Allow one predeclared sample-size comparison at matched budgets, e.g. 256 versus 1,024 episodes per fold. Stop if identification is unreliable. These are new engineering criteria, separate from the original paper thresholds.

## 3. Test whether the isolated signal changes representation learning

Keep the CPA history adjustment and total variance normalization. Use the new moment as a positive term in the symmetric alignment numerator. For the replicated rank-two basis $U$, let $P=UU^\top$, and let $N$ be the unconditioned sum of source and future second moments. Use $R=PNP$ so the added moment has the same units as the existing numerator. This deliberately rewards an observed direction and requires a separate justification from temporal alignment.

$$F_C=S-M+\lambda R,\qquad F_H=S+\lambda R.$$

Insert $W F W^\top$ into the direct PEIRA solve with the original ridge. Use the same $R$, matched coefficient, training folds, retention target and optimization budget for protected H1 and CPA. Set the added term to zero on abstention and keep those seeds in the results. Preserve the archived H10/C10 baselines. Include a control with the new retention target alone, the earlier selective formula $S-QMQ$, a random rank-two projector and shifted commands. Isolate gain from changing the target versus adding the new term.

Derive the change in profiled curvature for an ideal orthogonal object mode. With $N=2I$, scalar code scale $s$, alignment weight $\alpha$ and ridge $\rho$, the new term contributes $-2\alpha\lambda s^2/(2s^2+\rho)$ to angular curvature at the pure arm when other stationary parameters are unchanged. Check the gradient first for mixed projectors, profile the predictor Hessian and test feasible perturbations under active preservation constraints. Verify direct gradients, both temporal legs, EMA and finite differences.

Before training, repeat the archived guard-projected and common-length update comparisons. Require a positive paired lower bound on the extra feasible object gain over matched CPA without the added term, and at least 12/16 feasible pairs. If it fails, report the result. No tuning on the confirmation cohort.

## 4. Make the predictor use the object information

Train a small matched distributional head to forecast the five-step displacement in the frozen response basis, conditioned only on the latent start and candidate commands. The training target is $U^\top(x_{t+5}-x_t)$ from the executed sequence. Fit a two-component mixture with a variance floor to allow both small and large displacements. The components carry no assigned contact labels. Compare with a single Gaussian of similar capacity and the previous point predictor. Score by expected Euclidean distance to the projected goal over the predicted distribution. Use shared sampling draws across candidates.

First freeze the encoder so gains can be attributed to prediction. Compare held-out likelihood, contact-versus-free response error, rank-conditioned bias, physical regret and success. Use prospective randomized goals independent of logged actions. Audit whether real object-only goals and projected training goals differ. Use only observations and commands for fitting and deployment. Keep physical states, contact flags, unexecuted outcomes and future simulator draws out of fitting, selection at inference and per-episode fallback.

Retain whole-code scoring as default. Compare direct distributional ranking and one conservative alternative that reranks the best four whole-code candidates. Report whether the shortlist omitted reachable successes. Freeze one choice on development. The archived override stays a negative control. Reject apparent improvements driven by an arm penalty, universal abstention or decreased opportunities to move the object.

## 5. Establish CPA-specific downstream benefit

Use an equal-budget factorial comparison of H1 versus CPA, new alignment term off versus on, and whole-code versus the same frozen scoring procedure. Match new retention across all four learner cells. Keep ordinary H1 and historical C10/H10 as anchors. Pair initialization, batch order, predictor capacity, training budget, candidate banks and shocks. Report wall time separately.

* Width three tests acquisition under capacity competition. Report arm-matched object readout, full preservation distributions, geometry and independent audit failures. The prior .617 guard-aware mean ceiling is sample-specific. Keep the +.10 object improvement criterion against ordinary H1.
* Width four tests recovery only on validation-frozen donors with prior readability followed by two independent low checks and preserved arm. Keep every enrolled donor, record the initial recheck and measure updates 0, 1, 5, 10, 20, 50, 150, 300 and 450. Report two consecutive joint scores at least .70, censored recovery time and area under the readout curve. Require incremental recovery against both matched alternatives. If donors are insufficient, mark recovery unresolved.
* Keep 32 sequences, five commands, .50 goals and .20 success tolerance. Use 96 balanced and 96 natural starts per seed and independent noise for diagnostic references. Preserve contact, near and far results, arm displacement, mirrored-goal benefit, success flips and adverse tails. Sweep bank sizes 2–32 only for diagnosis.

Report the CPA versus H1 contrast at fixed target and scorer, the new-term contrast within CPA and their difference in differences. For synergy with decision learning also subtract the matching whole-code gap from the deployed gap. Lower regret is better. Require simultaneous evidence for each claimed advantage. A shared head gain supports the head. A readout gain alone supports representation learning.

## 6. Freeze once and return a decision

Recheck the seed ledger before allocating 12000–12015 to development and 12100–12131 to independent calibration. Preserve 11300-series reservations and 11400–11655 for a single powered confirmation only after the earlier comparisons pass. Predefine coefficient selection, matched comparisons, training budgets, stopping rules and fallback. Keep episode and donor clusters intact. Size confirmation from paired seed variability with simultaneous intervals for primary comparisons, noninferiority and rejection rates. Report inadequate power if the reserve cannot support the claim.

Retain the original .05 preservation and geometry margins, .03 independent audit, 5% rejection limit, .020 regret improvement against ordinary H1, positive mirrored-goal benefit and improved success against the strongest prespecified matched control. Require incremental physical improvement over equally equipped H1 and conventional CPA. Require noninferiority within .005 natural regret and .02 arm movement against both the matched scorer control and the same encoder's whole-code policy. A failed physical outcome cannot be rescued by proxy accuracy.

Return seven figures covering filter leakage, estimator stability versus data, feasible curvature and updates, acquisition and recovery with risk counts, prediction and ranking errors, paired physical outcomes, and matched trajectory successes and failures. Include per-seed results, code, frozen configurations, GPU receipts and all negative findings. Use only physical GPU 0. Keep visual training paused for review.
