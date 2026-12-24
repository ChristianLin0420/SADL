# Post-collapse rescue and stationarity results

Parent Gate 0–1 results are unchanged. Fresh seeds 20–39, k=4/6; 40 donor runs and 120 matched continuations. All continuations use the same donor parameters, Adam moments, sample/projection streams, lr=.003, SVReg=1, 2,000 updates and batch=64. H1 and MH differ only in horizons, with alpha=.1. No visual training.

## Validation-selected donors

| k | Attempts | Eligible | Eligible also collapsed on test at intervention |
|---:|---:|---:|---:|
| 4 | 20 | 2 | 2 |
| 6 | 20 | 0 | 0 |

Eligible means initially readable validation object content followed by object R²<.7 and arm R²≥.7 at both final donor logs. Test scores never selected donors. All attempted seeds and unselected controls are retained.

## Primary results: eligible donors only

| k | Method | n | Final object R² [95% interval] | Final test readability + arm retention | Sustained validation recovery | Restricted mean time (updates) |
|---:|---|---:|---|---:|---:|---:|
| 4 | svreg | 2 | 0.3266 [0.2959, 0.3573] | 0 | 0 | 2000 |
| 4 | h1_svreg | 2 | 0.9929 [0.9904, 0.9955] | 2 | 2 | 200 |
| 4 | mh_svreg | 2 | 0.9929 [0.9904, 0.9955] | 2 | 2 | 200 |
| 6 | svreg | 0 | NA | 0 | 0 | NA |
| 6 | h1_svreg | 0 | NA | 0 | 0 | NA |
| 6 | mh_svreg | 0 | NA | 0 | 0 | NA |

Nonrecoveries are censored at 2,000 updates in restricted time. Validation recovery requires arm and object R²≥.7 at two consecutive logs. Endpoint test readability is a separate outcome. No superiority claim is made with fewer than five eligible seeds per dimension.

- k=4, mh_svreg minus svreg: Δ=+0.6663, 95% paired bootstrap [+0.6331, +0.6996], n=2.
- k=4, mh_svreg minus h1_svreg: Δ=+1.483e-06, 95% paired bootstrap [-7.905e-06, +1.087e-05], n=2.

### Individual eligible checkpoints

| Seed | k | Donor test object R² | Continued SVReg | H1 + SVReg | MH + SVReg |
|---:|---:|---:|---:|---:|---:|
| 24 | 4 | 0.0047 | 0.3573 | 0.9904 | 0.9904 |
| 28 | 4 | 0.3378 | 0.2959 | 0.9955 | 0.9955 |

Intervals use 10,000 paired seed resamples and are unadjusted for multiple comparisons; small eligible samples limit inference.

## Full-parameter stationarity

Forty deterministic float64 analyses on the remote CPU: seeds 20–24 × k=4/6 × four objectives. Partial GPU analyses are excluded; CPU-generated fixed projection directions use the same seeds but differ from GPU RNG draws. Each starts at an arm-constrained candidate and then relaxes all encoder and predictor parameters with up to 1,000 full-batch L-BFGS iterations. Stationarity threshold: full gradient norm <1e-6.

| Objective | Candidates | Constrained stationary | Relaxed stationary | Relaxed stationary with object R²<.7 | Verified object-direction saddles |
|---|---:|---:|---:|---:|---:|
| svreg | 10 | 0 | 0 | 0 | 0 |
| h1_joint | 10 | 0 | 0 | 0 | 0 |
| mh_joint | 10 | 0 | 0 | 0 | 0 |
| peira_only | 10 | 0 | 8 | 0 | 0 |

| Objective | Relaxed full-gradient norm range | Relaxed validation object R² range |
|---|---|---|
| svreg | 0.00279–0.0104 | -0.2770–0.5060 |
| h1_joint | 0.00101–0.00605 | 0.9919–0.9955 |
| mh_joint | 0.0015–0.00657 | 0.9854–0.9956 |
| peira_only | 3.59e-08–2.59e-06 | 0.9917–0.9948 |

Exact object-subspace Hessians include differentiable solve derivatives; one-sided and symmetric finite perturbations are recorded at 1e-2, 1e-3 and 1e-4. A negative restricted eigenvalue at a nonstationary point is not saddle evidence. Positive object curvature does not certify a full local minimum. L-BFGS follows descent and is not an exhaustive stationary-point search. Fixed projections and current moments differ from stochastic EMA training.

## Review decision

Keep visual training on hold. Interpret rescue versus SVReg separately from MH versus H1, and distinguish low-gradient candidates from verified stationary points. The evidence here is finite-sample synthetic evidence, not a general landscape theorem.
