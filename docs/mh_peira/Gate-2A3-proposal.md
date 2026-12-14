# Gate 2A.3 · Does nearby motion matter, and what happens to the block?

**Proposal for review · 14 December 2026 · PushT only**

[Gate 2A.2 evidence](./gate2a2/RESULTS.md) · [Seed-level paired results](./gate2a2/paired_seeds.csv)

Start from branch `codex/mh-peira-svreg`, commit `7798cd5`. Early H1 reduced projected pusher-motion error in 10/10 seeds versus SVReg and 9/10 versus cross-episode shuffling. Block translation error worsened in 8/10 seeds. The mean block gain of .020 became a .058 deterioration when the broadly failed baseline seed 4100 was left out. This motivates two focused comparisons before transfer.

## 1. Diagnose the existing checkpoints first

Verify hashes for all 50 endpoints. Work on the original training and validation episodes and a separate development grid. Keep every seed. For A, E and C, compare controlled translations and orientation at encoder CLS and projected features. Check the full ridge grid, the fraction of squared error contributed by the worst episode and the distribution of errors across scenes. Highlight 4100, 4107 and 4109 against the full distribution. Use the saved validation curves for acquisition and loss timing. Intermediate weights were not preserved at every checkpoint.

If the direction changes with ridge, report readout sensitivity. If a deficit remains at the projector while CLS remains readable, localize it to the downstream readout or projection. Widespread deficits at both sites warrant an encoder investigation. These are diagnostics, not proof that information has been erased.

## 2. Freeze the comparison and protect the holdout

Reuse seeds 4100–4109 to match existing training randomness. Keep all ten in every comparison. This estimates paired changes for these seeds. It is not an independent replication over new training seeds.

Verify the remaining test pool by identifier and length before launching. The prior manifests imply 760 eligible episodes after the two earlier studies. Reserve 512 unseen clips for readout, 128 of them for action forks and 50 additional episodes for planning. Freeze a new independent grid of 24 routes per factor with 41 poses each. Verify no overlap with earlier routes, no contact, no duplicate renders within a route and no drift in the fixed body. Archive IDs and hashes. Keep unused cases sealed.

Keep the Gate 2A.2 readout settings frozen. Both positional probes use ridge .001. Orientation uses 1 at CLS and 100 at the projector. Show .001, 1 and 100 for sensitivity without choosing the preferred setting on test. Fit on identical train-only clips. No tuning of model weights, thresholds or schedules on the new test set.

## 3. Add two matched training arms

| Arm | Status | Purpose |
|---|---|---|
| A · SVReg | Reuse | Absolute baseline |
| E · Early H1 | Reuse | Primary reference, first 2,509 updates |
| S · Cross-episode shuffle | Reuse | Reproduce the original negative control |
| C · Continuous H1 | Reuse | Compare the acquisition and retention trade-off |
| W · Within-clip shuffle | Train | Separate nearby pairing from shared scene content |
| D · Gradual removal | Train | Test whether tapering reduces block harm |

**W.** Keep the source list 0–6 and future list 1–7. For each eight-frame clip and active update, cyclically shift the future list by three or four positions using a separate deterministic stream. This produces absolute separations of 2–5 sampled intervals. Verify exact marginal preservation, zero self-pairs, zero adjacent pairs, gradients to both views, unchanged prediction targets and deterministic resume. The PEIRA cross-moment is symmetric. Reversing a pair alone cannot test temporal direction. W tests locality within the same scene and changes the displacement distribution. Report the resulting lag and displacement histograms.

**D.** Use correctly paired H1 and alpha .003. For one-based updates through 1,506 use the full weight. From 1,506 through 3,513 use multiplier `(1 + cos(pi * (t - 1506) / 2007)) / 2`. Use zero thereafter. This symmetric taper has the same nominal sum of weights as 2,509 full updates. Keep E's EMA schedule through 2,509 and hold its minimum update rate during the tail. Verify coefficients and log the learning-rate-weighted exposure, auxiliary gradient norms and clipping. Equal nominal weights do not guarantee equal optimization effects.

Run an excluded development seed for integrity checks. For both new arms match initialization, data order, batch 256, 5,017 updates, eight sampled frames, five primitive actions per interval, SVReg direction streams and optimizer settings. Reserve physical GPU 1 only. Keep original outputs immutable and checkpoint the new arms separately.

## 4. Evaluate all six arms together

Freeze every endpoint before opening the reserved data. Re-evaluate all 60 models on the identical new tasks. Use the prior normalized displacement error, where 1 equals predicting no movement. Record pusher and block readout, block orientation, exact flat routes, rank, excitation, canonical transmission, H1 energy, jaggedness, true-action preference and paired simulator assignment. Include CEM with five-primitive replanning, 50 tasks per endpoint, success and final pose errors. Never compare scores from different grids as paired outcomes.

## 5. Apply proposed decision rules

Use training seeds as paired units. Show all ten effects, means, medians, 10,000 paired bootstrap draws and every leave-one-seed-out mean. Report task uncertainty separately. Make E versus W the primary contrast and D versus E the prespecified secondary comparison.

- **Locality.** Require W minus E pusher error of at least .05 on average, improvement in at least 7/10 seeds and a paired 95% interval above zero. Require improvement over A as well, with the same criteria. If W performs similarly, withhold a claim that adjacent pairing is necessary. A noisy interval is inconclusive.
- **Block protection.** For a transfer candidate, require mean and median block-error deterioration versus A of at most .05, with no leave-one-seed-out mean deterioration above .05. Flag any seed with a position or orientation R² loss above .10 and examine both sites. Require mean position and orientation R² drops no greater than .05 each.
- **Taper.** Prefer D over E only if D reduces mean and median block error by at least .05, improves it in at least 7/10 seeds, and increases mean pusher error by at most .05. If D wins, treat it as a candidate requiring an independent confirmation. E versus W alone does not establish the mechanism for D.
- **Action and control.** Require higher mean simulator assignment than A and no planning success decrease greater than five percentage points. Report success alongside position and angle errors. Keep the claim about factor preservation distinct from performance gains.

These are proposed practical screens. A passing result does not prove equivalence or generalization. A failed guardrail is a result to report. Avoid repeated optimization on the same holdout.

## 6. Return the evidence and stop

Deliver paired effect plots, seed-level block and pusher trade-offs, CLS versus projector comparisons, lag distributions, probe sensitivity, action and CEM results, audit files and reproduction commands. Report negative results and any broad failures. Make a separate recommendation on Cube. No transfer run is part of this plan.

**Estimated cost.** Reuse 40 endpoints, train 20, evaluate 60, and run 3,000 CEM trials. Gate 2A.2 timings imply roughly 11–12 hours of training and 4–5 hours of planning. Reserve 17–20 hours on GPU 1 including diagnostics, I/O and verification. This estimate assumes the original checkpoints and cache remain available.
