# Post-collapse rescue and full stationarity extension

Frozen before new training, 2026-12-11. Parent evidence: 7af34e2.

## Protocol

- Fresh seeds 20–39; k=4 and k=6; biased initialization. Reuse the original
  generator, train-only contact calibration, 17-frame windows and split sizes.
- Donor: 2,000 SVReg updates, lr=.01, weight=1, batch=64. Log every 100 updates.
  Eligible only if validation object R² was >=.7 at step zero and is <.7 at
  both final snapshots, with arm R²>=.7 at both. Selection never reads test scores.
  Report every attempted seed and the eligible fraction, even if zero qualify.
- Continue all donors for 2,000 updates under SVReg, H1 PEIRA+SVReg, or
  MH PEIRA+SVReg. Primary analysis uses eligible donors only; all others are
  labeled unselected controls. Each arm starts with identical encoder, predictor,
  Adam moments and sampling/projection RNG states. Set lr=.003 for all arms.
  Prediction and SVReg weight=1 are shared; PEIRA alpha=.1, ridge=.1,
  horizons H1=(1), MH=(1,2,4,8); reset PEIRA EMA/schedule at intervention.
- Primary outcome: final held-out object R² and paired differences, MH–SVReg
  and MH–H1, with 10,000 paired seed bootstrap resamples and 95% intervals.
  Secondary: test recovery with arm retention (both R²>=.7), validation recovery
  sustained over two logs, time to that event (nonrecoveries censored at 2,000),
  effective rank and trajectory jaggedness. No test-based selection or tuning.
- No confirmatory superiority claim with fewer than five eligible seeds per k.
  Report unadjusted intervals and small-sample limits. No expanding seeds based
  on observed treatment effects. Keep earlier Gate 1 evidence unchanged.

## Stationarity

For seeds 20–24, k=4/6 and SVReg/H1 joint/MH joint/PEIRA-only, use 64 fixed
training windows and 64 fixed unit directions. In float64 first optimize an
arm-constrained candidate, then relax every encoder and predictor parameter
with deterministic full-batch L-BFGS. Record full gradient norms before/after,
termination, content probes, and exact object-subspace Hessians with differentiable
solves. A point is stationary only if the full gradient norm is <1e-6.
Verify every negative direction by symmetric and one-sided perturbations at
1e-2,1e-3,1e-4; a strict-saddle label additionally needs negative curvature and
an actual descending perturbation. PEIRA-only has unused predictor parameters,
whose gradients are explicitly zero. A minimum reached after unconstrained
optimization is not evidence that the original arm-only point was an equilibrium.
This is finite-sample exact-moment analysis, not an EMA landscape theorem.

## Execution ledger

Ruling: reuse frozen hyperparameters rather than tune on new seeds; this isolates
the horizon intervention, at the cost of potentially missing other useful settings.
Ruling: train interventions for all donors but restrict primary inference to
validation-qualified donors; this retains a fixed replica/RNG contract, at modest
extra compute cost. Unselected runs cannot establish post-collapse rescue.

No visual downloads/training. Review results before any visual phase.
