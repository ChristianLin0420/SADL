# MH-PEIRA-SVReg: Gates 0–1 evidence

**NO-GO for the full hypothesis; review failure modes before visual training**

## Frozen protocol

Core: 400/400 runs, seeds 0–19, k=4/6, standard and biased initialization. Pilot seeds: 1000/1001. 2000 Adam updates, batch 64, 17 frames. No visual datasets or visual training.

All methods use the same linear encoder and two-layer tanh action predictor, except Slow SVReg's documented gated residual and slow channel. Initializations and training samples match across methods. Main statistics use final checkpoints. No test scores selected hyperparameters.

## Main benchmark

| k | Initialization | Method | Object R² mean ± SD | Retained | Arm R² |
|---:|---|---|---:|---:|---:|
| 4 | biased | MH-PEIRA+SVReg | 0.994 ± 0.002 | 100% | 0.997 |
| 4 | biased | PEIRA h=1 | 0.994 ± 0.002 | 100% | 0.997 |
| 4 | biased | SG | 0.994 ± 0.002 | 100% | 0.996 |
| 4 | biased | Slow SVReg (0.1) | 0.994 ± 0.002 | 100% | 0.997 |
| 4 | biased | SVReg | 0.783 ± 0.296 | 65% | 0.996 |
| 4 | standard | MH-PEIRA+SVReg | 0.994 ± 0.001 | 100% | 0.997 |
| 4 | standard | PEIRA h=1 | 0.994 ± 0.002 | 100% | 0.997 |
| 4 | standard | SG | 0.994 ± 0.002 | 100% | 0.996 |
| 4 | standard | Slow SVReg (0.1) | 0.960 ± 0.154 | 95% | 0.996 |
| 4 | standard | SVReg | 0.859 ± 0.234 | 80% | 0.997 |
| 6 | biased | MH-PEIRA+SVReg | 0.994 ± 0.002 | 100% | 0.997 |
| 6 | biased | PEIRA h=1 | 0.994 ± 0.002 | 100% | 0.997 |
| 6 | biased | SG | 0.994 ± 0.002 | 100% | 0.996 |
| 6 | biased | Slow SVReg (0.1) | 0.994 ± 0.002 | 100% | 0.997 |
| 6 | biased | SVReg | 0.892 ± 0.189 | 85% | 0.997 |
| 6 | standard | MH-PEIRA+SVReg | 0.994 ± 0.002 | 100% | 0.997 |
| 6 | standard | PEIRA h=1 | 0.994 ± 0.002 | 100% | 0.997 |
| 6 | standard | SG | 0.994 ± 0.002 | 100% | 0.996 |
| 6 | standard | Slow SVReg (0.1) | 0.994 ± 0.001 | 100% | 0.997 |
| 6 | standard | SVReg | 0.961 ± 0.089 | 95% | 0.997 |

## Paired object recovery

MH minus SVReg, matched seeds; 95% paired bootstrap intervals:

- k=4 biased: +0.212 [+0.094, +0.347].
- k=4 standard: +0.135 [+0.043, +0.244].
- k=6 biased: +0.103 [+0.031, +0.190].
- k=6 standard: +0.033 [-0.000, +0.075].

## Curvature

Independent scalar competition is an analytically constructed positive control with unit variances; it differs from contact dynamics. Its stationary-point results:

- svreg: gradient norm 4.72e-15, object curvature +0.0240, finite even difference +1.20e-08.
- peira_only: gradient norm 6.50e-09, object curvature -0.5372, finite even difference -2.69e-07.
- joint: gradient norm 1.42e-09, object curvature -0.2326, finite even difference -1.16e-07.

Contact analysis: 120 arm-constrained candidates using the benchmark's tanh MLP and 64 SVReg directions, including 0 passing full-gradient stationarity and 0 stationary joint-objective saddles. Nonstationary negative-curvature candidates do not establish strict saddles. These use exact current moments rather than EMA.

## Frequency and limitations

Circle sweep: 384/384 runs, eight seeds, frequencies 0.05–1.0 rad/frame, noise σ=0.3. Mean high-frequency MH−SVReg differences range from +0.011 to +0.012 R². A shared temporal encoder sees signed lag correlation, so longer horizons need not preserve oscillatory signals.

Frequency preservation requires the lower 95% interval to exceed 80% of the population linear oracle (0.847), and paired lower bounds against both SVReg and Slow gate=1 to exceed −0.05 R² at every tested frequency. Gate=1 versus gate=0.1 paired differences are included in frequency_statistics.json. Passed: True.

## Initialization control

Added 80 rank- and distractor-matched controls: the same four signal columns, zero distractors, 50/50 arm/object energy, compared with the 99/1 biased starts. Initial probe scores, signal rank and distractor share are recorded. Main standard starts contain distractors and cannot alone establish an incumbency effect. Acquisition, loss, and recovery are distinct events. Arm-selective persistent loss requires object R²<0.7 and arm R²≥0.7 at both final snapshots; initialization susceptibility requires a positive paired lower confidence bound versus the matched control. See matched_initialization_statistics.json.

The bootstrap intervals describe this synthetic protocol and are not adjusted for multiple comparisons. A negative or null result is retained. Full landscape guarantees, nonlinear visual encoders, action augmentation, and label-free quality calibration remain unestablished.

## Artifacts

- core_per_seed.csv and statistics.json
- object_recovery.png / .svg; paired_improvement.png / .svg
- frequency_recovery.png / .svg; contact_curvature.png / .svg
- decision.json; frozen_config.json in the parent directory

## Additional review details

Object-readout improvement versus SVReg is supported for the biased k=4/6 conditions. This is separate from evidence that a rank-matched initialization caused incumbent lock-in; both matched-control intervals touch zero. Single-horizon PEIRA and Slow SVReg also reach about 0.994 object R², so these runs do not establish a distinct multi-horizon advantage.

The biased MH runs begin with readable object information and retain it. This study measures retention/prevention from biased starts; it does not demonstrate rescue after switching from a separately verified collapsed checkpoint.

Trajectory jaggedness below is measured on held-out stochastic rollouts, not scripted smooth visual routes. It is descriptive and must not be equated with the visual paper's scripted-route score.

| k | Init | Method | Jaggedness mean | Arm distance ρ mean | Effective rank mean |
|---:|---|---|---:|---:|---:|
| 4 | biased | MH-PEIRA+SVReg | 3.660 | 0.708 | 3.631 |
| 4 | biased | PEIRA h=1 | 3.661 | 0.713 | 3.625 |
| 4 | biased | SG | 3.733 | 0.474 | 2.542 |
| 4 | biased | Slow SVReg (0.1) | 3.656 | 0.731 | 3.643 |
| 4 | biased | SVReg | 3.642 | 0.810 | 3.287 |
| 4 | standard | MH-PEIRA+SVReg | 3.660 | 0.708 | 3.631 |
| 4 | standard | PEIRA h=1 | 3.661 | 0.713 | 3.624 |
| 4 | standard | SG | 3.715 | 0.508 | 2.832 |
| 4 | standard | Slow SVReg (0.1) | 3.654 | 0.745 | 3.600 |
| 4 | standard | SVReg | 3.651 | 0.796 | 3.390 |
| 6 | biased | MH-PEIRA+SVReg | 3.691 | 0.622 | 3.568 |
| 6 | biased | PEIRA h=1 | 3.694 | 0.615 | 3.356 |
| 6 | biased | SG | 5.058 | 0.479 | 3.695 |
| 6 | biased | Slow SVReg (0.1) | 3.639 | 0.829 | 3.533 |
| 6 | biased | SVReg | 3.635 | 0.858 | 3.238 |
| 6 | standard | MH-PEIRA+SVReg | 3.691 | 0.622 | 3.568 |
| 6 | standard | PEIRA h=1 | 3.684 | 0.628 | 3.314 |
| 6 | standard | SG | 5.463 | 0.542 | 4.188 |
| 6 | standard | Slow SVReg (0.1) | 3.641 | 0.821 | 3.544 |
| 6 | standard | SVReg | 3.636 | 0.847 | 3.384 |

The finalizer adds endpoint labels and clarifies decision-field names. It changes no scores, confidence intervals, thresholds, trained parameters, or frozen training source. Reproduce it after the report with `python tools/finalize_mh_evidence.py --root runs/mh_peira`.
