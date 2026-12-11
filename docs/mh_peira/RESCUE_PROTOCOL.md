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
  Secondary: final test readability with arm retention (both R²>=.7), validation recovery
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

## Verification and review ledger

- Training source frozen at a626a6b after the remote suite passed 53/53.
- Initial four feature tests observed RED (missing APIs) → GREEN. An interrupted
  endpoint checkpoint exposed a missing test-evaluation resume path, RED → GREEN.
- Fresh whole-extension review found no Critical findings and three Important
  findings: incomplete donor-state identity, missing stationarity data identity,
  and ambiguous test recovery labeling. Three regressions observed RED → GREEN;
  direct cache-rejection coverage was added, and the full remote suite is 53/53.
- Every continuation contract now fingerprints consumed donor model, Adam state,
  sampling/projection RNG and eligibility. Stationarity freezes consumed-array
  hashes before accepting cached result files. Test endpoint means readability;
  validation transition defines recovery. No deferred Minor findings.
- Ruling: evaluate independent stationarity candidates in four concurrent
  processes, all masked to physical GPU 1, to use the otherwise idle accelerator.
  Identical seeds, windows, directions, FP64 objectives and iteration budgets
  are retained. Completed sequential candidates are reused after contract checks;
  the in-flight interrupted candidate is recomputed. Cost: higher peak memory.
- The reviewer declined to judge actual GPU assignment, eligible counts,
  convergence and empirical outcomes. These require direct artifact verification
  and are reported separately; a passing source review supplies no result evidence.
- Ruling: the final 40 stationarity analyses run on the remote CPU. A timing-only
  check took 6.94 seconds on CPU versus minutes for GPU small-matrix L-BFGS.
  All 40 are recomputed with CPU-generated fixed directions and identical seed
  labels, window sampling, precision, objectives and budgets. CPU and CUDA RNG
  draws differ: partial GPU candidates are kept in raw runs/stationarity but
  excluded from final inference. This is a computation-backend change, not a
  result-based choice of windows or solver tolerances. Cost: discarded GPU
  compute and a different reproducible projection sample. Final outputs use
  runs/mh_rescue/stationarity_cpu; all rescue training remains on physical GPU 1.

## Reproduction

On the existing isolated research server:

```bash
cd /root/workspaces/agent2_mh_peira_svreg/repo_sadl
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD"
/root/envs/mh_peira_svreg/bin/python -m pytest -q
bash tools/reproduce_rescue.sh
```

All runs verify frozen source/data/configuration identities. The launcher creates
stationarity metadata once and runs four disjoint workers on the remote CPU.
It computes the 40 predeclared CPU-backend candidates. Full checkpoints and data remain under runs/mh_rescue;
the committed review package contains numerical endpoints, curves and diagnostics.
