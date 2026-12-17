# Can better lift proposals turn readable cube state into successful control?

**Approved design · 17 December 2026.** The [base revision](https://github.com/ChristianLin0420/SADL/commit/09753cf50a67e0bd9a832a4c7f667c03013e2a41) contains the ranking and closed-loop baseline.

**Recommendation.** Change how the planner proposes actions on likely lifts. Keep the ordinary predicted latent score, world models, CEM budget and execution rule fixed. Protect lower targets by making a single image-based decision at the start, with an exact baseline path for every uncertain or downward goal. Test downstream performance and the role of H1 separately.

## What the existing evidence says

The [action-ranking study](../action_ranking/RESULTS.md) reports 19/192 lift successes and 98/192 lower successes for late H1 with standard CEM. The decoded score blend produced 32/192 and 90/192 respectively. Its overall gain was 1.30 percentage points with a 95% interval from −7.03 to +10.42. The [earlier retrieval experiment](../correspondence/PAPER.md#6-can-the-planner-use-the-improved-representation) averaged eight demonstrations and reduced initial search scale to .35. Lower successes fell from 87 to 39 out of 204 under that separate budget. Neither comparison isolates a change to proposal support.

I rechecked the [saved candidate trajectories](../action_ranking/candidate_bank.npz) and [closed-loop trajectories](../action_ranking/control_traces.npz). These retrospective counts inform the design only.

| Previous lift evidence | Count | Design implication |
|---|---:|---|
| Goals with some proposal that raised the cube over 4 cm | 15/16 | Measure accurate placement and sustained contact as well as upward motion. |
| Goals with a 3D target hit at any time / at step 25 | 7/16 and 1/16 | Record transient hits and final position separately. |
| Individual successful trajectories that later finished outside tolerance | 14/15 | Inspect when the cube passes through the target and whether it stays nearby. |
| Failed late-H1 ordinary trials with peak rise at most 1 cm | 95/173 | Examine approach, grasp and initial lift. |
| Failed trials with rise above 4 cm | 69/173 | Check height, horizontal alignment and release. In 53 of those 69 the cube ended over 4 cm below its peak. |

The first three rows use the 128 shared actions per goal, excluding expert anchors. The other rows use 12 seeds and 16 lift goals with adaptive CEM. These are different experiments. A fall from peak may be intentional correction. It does not by itself establish grasp failure. The 4 cm rise diagnostic is distinct from the 4 cm **3D goal radius**.

## Theory and falsifiable claims

The [independent-mode calculation](../correspondence/THEORY.md) gives H1 energy curvature 2v(λ − ρ₁/λ) along an unused, uncorrelated coordinate. With v positive and λ = .1 it is negative for ρ₁ above .01. Cube can violate the independence and free-coordinate assumptions. The combined loss has other curvature terms. Neither a visual saddle nor recovery after observed loss follows from this result. The question here is whether the frozen model can use object information when plausible manipulation sequences are available.

**Separate proposal quality from decision quality.** At a matched start let J be true squared terminal position error, U predicted latent cost, and Bᵢ the scored bank for planner i. Record the final executed plan aᵢ as well. The [existing CEM code](../../../experiments/action_ranking/control.py) returns a clipped elite mean that may never have been scored. For the retrospective audit include that mean in Aᵢ = Bᵢ ∪ {aᵢ}. Also report coverage of Bᵢ alone. Let mᵢ = min over Aᵢ of J and rᵢ = J(aᵢ) − mᵢ. Then

    J(a₁) − J(a₀) = (m₁ − m₀) + (r₁ − r₀).

A gain in attainable cost helps the chosen plan only if added regret does not consume it. With a fixed budget the two banks need not be nested. Measure gained and lost hits. With U = b + cJ + d and c > 0 on Aᵢ, the [finite-set bound](../action_ranking/THEORY.md) gives

    rᵢ ≤ [U(aᵢ) − min U + max d − min d] / c.

The first difference captures search and the final mean. The residual span captures score distortion across that bank. A sufficient terminal-hit condition is that mᵢ plus the bound is at most .04² in m². Report the fraction certified, including zero. This is a retrospective diagnostic. It cannot certify adaptive success after executing only five commands. For an exact choice from a fixed bank, hit probability factors as coverage probability times conditional hit probability given coverage, when coverage is positive. Audit both. Do not multiply open-loop rates to forecast closed-loop success.

**Protect lower goals by construction.** Let G indicate that a shared image router activates lift proposals at the start. Couple the two policies with identical random streams and execution on G = 0 for the whole episode. For binary success Y,

    E[Y_new − Y_base | lower] ≥ −Pr(G = 1 | lower).

This follows because the difference vanishes off G and is at least −1 on G. Test the identity on fallback trajectories. It fails if batching or numerical changes alter that path. A single initial decision avoids accumulating routing errors at successive replans. True direction is used for evaluation only. The guarantee is relative to the sampled population of lower goals.

## Six steps

### 1. Freeze the comparison and measure the real baseline

- Use all twelve paired seed families 4300–4311 for continued SVReg (A), late H1 + SVReg (L), and time-matched shuffled H1 (C). Recheck checkpoint, dataset and split hashes. No world-model retraining. Use the same ordinary latent endpoint score throughout.
- Exclude every previous planning and ranking episode. Draw 48 fresh development goals per direction from validation and target 160 per direction from the existing test partition, one goal per unique episode. Use a fixed seeded episode permutation and draw one eligible start uniformly. Preserve the original ±4 cm height-change eligibility, 25-action goal spacing and image rules. Freeze IDs before scoring. These are fresh planning tasks from a previously probed population. If support is short, report it before confirmation.
- On development first solves, save all eight rounds of 160 actual proposals and the final elite mean. Replay them from the identical simulator state. Log raw bounded commands, selected indices, contact, rise, goal error and first hit. The prior 128-candidate bank did not measure adaptive CEM coverage. If baseline coverage is already high and mean selection alone fails, report the diagnosis before spending the full confirmation budget.
- Use physical GPU 0 only. Set CUDA_VISIBLE_DEVICES=0, MUJOCO_GL=egl and MUJOCO_EGL_DEVICE_ID=0. Verify CUDA UUID against physical 0 and the rendering device. Run bounded CPU physics workers and record wall time, memory and candidate counts. No GPU 1 jobs or fallback.

### 2. Route only confident lifts

Use one fixed visual estimator shared by all methods and seeds. Fit a small image regressor for cube XYZ and gripper XYZ using disjoint probe-fit labels. Hold out whole probe-fit episodes for calibration. Freeze it before planner development. It receives only current and goal pixels at inference. Report this supervision and latency separately. No direction flag, episode time, simulator coordinates, future commands or test labels enter the controller.

Estimate the initial height difference from the images. Subtract the one-sided 99th percentile of signed overestimation on held-out calibration pairs. Activate the lift branch only when the resulting lower estimate exceeds +4 cm. The calibration quantile is a design choice and offers no automatic conditional coverage on lower targets. Report routing recall on lifts and false activations on lower goals, including by requested height. Do not adjust the threshold after looking at confirmation. Preserve the exact standard CEM path for all other episodes. Keep the routing decision fixed throughout an episode.

### 3. Propose intact manipulation sequences at equal search cost

Build a library solely from training episodes. Index 25-command windows by the same estimator's gripper-to-cube offset, initial height and requested cube displacement. Standardize features using training windows. Include examples of acquiring the cube, lifting while already in contact, and approaching the target with sustained height. At replans query using the latest and goal images. Enforce diversity by taking at most one neighbor per training episode. If support is missing, fill slots with ordinary samples.

For routed lifts, retain the original mean and 119 standard samples in each of rounds 1–4. Replace the other 40 slots with 20 intact sequences and one smooth perturbation of each. Use five-command blocks with Gaussian noise of .1 normalized standard deviations, keeping gripper commands intact. Clip to the original raw bounds and score exactly those commands. Keep the standard initial spread, elite update, last four rounds and final elite mean unchanged. Never initialize search at an average demonstration. Use separate random streams so unchanged slots receive the baseline random draws. The complete budget remains 160 × 8 scores per solve, 16 elites, five executed actions and 50 maximum actions. Log retrieval overhead and duplicate rates.

### 4. Check whether better proposals survive scoring and averaging

On development compare standard, the routed method and a matched control using random training snippets with identical slots and perturbations. That control tests the value of matching the object and gripper configuration. Report results for all goals and routed goals. Replay matched starts, then audit a fixed subset of later states shared across planners. Show how many usable plans enter the bank, survive elite selection, and survive averaging. Grade first-five-command progress separately from the full plan. Determine whether a hit was lost during proposal generation, selection or averaging by comparing the same physical trajectory set at each stage.

Cross-score each frozen bank with A, L and C on identical commands. Compare true J, encoded simulator endpoint V, predicted U and the actual mean. Use the existing signed V-to-U decomposition for exact argmins and list the mean effect separately. Track peak rise, two-finger contact where validated, gap from peak to final height, horizontal and vertical error, time within tolerance, and first-hit success. Contact alone cannot certify a grasp.

**Proposed development stop rule.** Advance the single fixed design only if L improves mean first-solve terminal coverage by at least 10 percentage points on lifts, improves closed-loop lift success, and produces zero lower false activations on the 48 development lower goals. Otherwise return the failure analysis and keep confirmation sealed. No tuning loop or score substitution.

### 5. Confirm the frozen policy in closed loop

Run standard versus routed CEM on matched goals, simulator resets, noise streams and seeds. The full design has up to 11,520 paired comparisons across the three encoders, equivalent to 23,040 policy trials if run separately. Verify the fallback path by separate deterministic replays with unchanged batch shapes. Once verified, reuse identical fallback trajectories, tag them explicitly and never count copies as independent evidence. Include every goal in primary estimates, even misrouted or uncertain ones.

For coverage, preselect a balanced audit of 40 fresh lift goals across all 12 L seeds and both planners before seeing any confirmation outcome. Replay every first-solve candidate, plus each returned mean. Keep this subset fixed for mechanism estimates. For the deployment endpoint, success means a 3D hit within 4 cm at any of 50 steps. Preserve first-hit termination and call the final observed error the stopping error. Record latency, actions used, per-goal wins and losses, and direction-specific failures.

### 6. Apply joint decision rules and return one review package

Proposed margins are practical targets for review. Estimate paired changes in percentage points using 10,000 crossed bootstrap draws over seeds and unique goals, resampling goals within direction. Preserve model and policy pairing. Preflight sensitivity on development data before unsealing test. Twelve seed families may limit precision even with more goals.

| Claim | Proposed requirement |
|---|---|
| L has better lift proposals | At least +10 points in terminal coverage of scored first-solve banks, with a positive lower 95% interval endpoint. Report transient coverage separately. |
| L solves more lifts | At least +5 points in closed-loop lift success, with a positive lower 95% endpoint. |
| Lower performance is preserved | Lower success difference has a one-sided 95% lower bound above −3 points. Require the one-sided 95% upper bound on false routing to be below 3% and verified identical fallback. |
| Benefit is specific to H1 | Compare L's planner gain against A's and C's via paired differences of differences. Require positive lower bounds against both with multiplicity control for these two contrasts. Otherwise describe a shared planner benefit or inconclusive specificity. |

Require the first three together for a performance recommendation. For the shared router count independent goals once. Under independent draws from a fixed lower population, zero activations out of 160 give a one-sided exact binomial upper bound of 1 − .05^(1/160) ≈ 1.85%. Report this bound alongside the paired success interval, especially when observed differences are all zero. State the sampling assumption. Also report the equal-direction overall result, error distributions, lower losses and runtime. If coverage improves without actual success, retain standard CEM and quantify where the advantage disappeared.

Return the frozen manifest, code diff, reproducible commands, per-goal traces and paired intervals. Show four figures covering proposal-to-elite-to-mean survival, first-hit versus terminal coverage, matched lift and lower success with the margins drawn, and A/L/C interactions. Include representative paired trajectories chosen by a fixed rule with failed lifts and any lower regressions. Keep the synthetic recovery claim, visual acquisition evidence and downstream control result distinct.
