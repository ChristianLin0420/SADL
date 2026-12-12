# PushT replication before Cube

**Proposed for review • 12 December 2026 • No runs launched**

## What would change the paper's claim?

Test whether correct temporal pairing during early learning helps a visual world model distinguish independent pusher motion and use actions while retaining block information. Treat visual recovery after an observed loss as a separate question. The original midpoint block-rescue screen remains closed.

The previous three-seed pilot found exact pusher insensitivity in one baseline model. Early-only H1 achieved 0, 8 and 17 planning successes out of 50 per seed. A single episode dominated one block probe. These observations motivate new seeds, unseen evaluation cases and explicit readout checks. They are exploratory and excluded from the replication estimates.

## 1. Freeze data, seeds and decisions

- Use ten new training seeds 4100–4109 and the full 192-dimensional PushT model. Keep the original training split and fixed optimizer, data order per seed, batch size 256, 5,017 updates, eight frames, sampling stride five and three-frame context. H1 uses coefficient .003 and ridge .1. Train on pixels and actions alone.
- Before evaluation, remove every previous test probe, simulator fork and planner episode from the eligible test pool. Sample 512 new clips from distinct eligible episodes and 50 separate planning episodes. Fix the first 128 clips for simulator forks. Verify availability, split membership and action alignment before training. Archive IDs, seeds and hashes. Freeze a new 24-scene grid for each factor, keeping the old grid for comparison only.
- Fit readouts on training clips. Choose one shared ridge per readout site and target group from .001, 1 and 100 by average validation error across all paths and seeds. Standardize targets on train for selection and break ties toward stronger regularization. Freeze before test access. Report the original .001 setting and all other candidates as sensitivity checks.

## 2. Isolate the temporal signal

| Path | H1 schedule | Comparison |
|---|---|---|
| A · SVReg | None | Common control |
| E · Early | First 2,509 updates | Primary intervention |
| S · Shuffled early | First 2,509 updates | Contribution of paired views |
| B · Late | Last 2,509 updates | Equal exposure at a different time |
| C · Continuous | All 5,017 updates | Benefit and cost of continuing |

All paths use prediction plus SVReg. Fork A and B from the same step-2,508 state, including optimizer and RNG. Keep initialization, minibatches, predictor, SVReg streams and training budget matched. E, S and B have identical active EMA duration. C has a longer EMA schedule. E versus C therefore cannot isolate withdrawal alone.

For S, permute future views across different episodes within each minibatch at each sampled time, solely inside the PEIRA cross-moment. Use an independent deterministic stream. Preserve both view marginals, gradients and pairing in the prediction loss. Verify no same-episode pairs, unchanged self-moments, restored state on resume and finite gradients. Report auxiliary gradient norms. This intervention breaks temporal and scene correspondence together. A positive result would motivate a within-episode lag control.

## 3. Run integrity checks

Use the isolated environment, GPU 1 and the existing PushT cache. Validate a separate development seed before freezing source and config. Check checkpoint replay, identical initial predictions, fork hashes, action scaling and CUDA assignment. Preserve every run and failure. Do not tune after opening test data.

## 4. Measure the mechanism

The primary measure is scripted pusher translation error in projected features. Divide the norm of the decoded displacement error across a route by the norm of its true displacement. One equals predicting no change. Average over fixed scenes within each seed. Report A minus E and S minus E, so positive favors early H1. Also compare B minus E to assess timing.

At encoder CLS and projector record distinct outputs, normalized response, position and orientation R², block translation error, rank, H1 energy, excitation, transmission and jaggedness. Encode each route as a separate batch. Keep flat paths marked as failures with undefined smoothness. Plot per-seed trajectories and error distributions. Separate failure to acquire from loss after acquisition using the existing two-checkpoint rule.

## 5. Check action use and planning

Measure true-action preference on 512 clips and correct prediction-to-render assignment on 128 paired simulator forks. Count ties as half credit and show their frequency. Report relative latent RMSE and decoded displacement error. Run the same 50 CEM tasks per seed and path, replanning every five primitive actions. Keep XY error, angle error, success, and paired wins and losses. No task filtering by outcome.

This yields 50 endpoints, 45 full training passes after sharing the A/B prefix, and 2,500 CEM trials. Prior timings suggest about 25 hours of training and 3–4 hours of planning on GPU 1, plus readouts and verification. Reserve roughly 30–35 hours. This is a feasibility budget, not a power calculation.

## 6. Decide before expanding

Use training seed as the primary replication unit. Show all ten paired effects, means, medians, 95% paired seed-bootstrap intervals and leave-one-seed-out means. Keep episode-level resampling separate and preserve pairing. Do not pool repeated tasks as independent replications.

### Proposed review thresholds

- Require E to reduce mean normalized pusher error by at least .05 against both A and S, with positive differences in at least 7/10 seeds for each comparison and both paired intervals above zero. Require comparable evidence against B before claiming an early-timing advantage.
- Require improved mean simulator assignment over A. Report planning as a downstream outcome. A change in success alone cannot establish the mechanism.
- Flag any mean block translation error increase above .05, block position or orientation R² drop above .05, or planning success loss exceeding five percentage points versus A. Treat these as practical screens. Show uncertainty and individual failures even if the means pass.
- If the primary comparisons and guardrails pass, return for review of a frozen Cube replication. If S performs similarly to E, withhold a temporal-pairing claim. If meaningful block harm or broad collapse recurs, investigate that failure on PushT first. If late rescue remains the central question, build a separate validation-qualified donor bank and intervene only after confirmed loss.

No Cube, extra horizons, donor search or visual benchmark expansion is included.
