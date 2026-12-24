# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

[Research report](MANUSCRIPT.pdf) · [Proof source](MANUSCRIPT.tex) · [Original plan](PLAN.pdf) · [Design before fitting](FREEZE.md) · [Evidence](evidence/) · [Figures](figures/)

**Hold visual training.** This release covers the six synthetic steps from base 36f75ae968329e66a445a3bde502c26b3d848ced. The directional benefit over H1 under the specified common-command distribution is reproduced by simple positive spectral selection. The primary strict policy abstained because the required bounds were unavailable. The archive showed no CPA-specific decision gain. The independent confirmation cohort stays unused.

## Verify first

Use the standalone ZIP root. The earlier release provides the inputs and supporting modules. The 75 tests were run on the portable set of tests. The full upstream repository contains other suites. The file remote.sha256 covers 80+ files produced on the server and SHA256SUMS also covers local analysis and documentation. Verify before regenerating in another copy. Execution changes runtime logs, default compression timestamps, process receipts and PDF metadata.

~~~bash
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
D=docs/mh_peira/conditional/direction
python -S -m experiments.theory.verify
python -S -m experiments.direction.verify
~~~

## Rebuild

Use a Python 3.10 environment with an NVIDIA device at physical index 0. The server used Python 3.10.12, L20Y and PyTorch 2.6.0+cu124. The verification receipts match the active CUDA context to the physical UUID. Numerical checks, analytic integration and figure assembly also run on CPU. Local analysis used Python 3.12, pandas 2.3.0, NumPy 2.2.6, Matplotlib 3.10.3 and TeX Live 2022.

~~~bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install numpy==2.2.6 pandas==2.3.3 scipy==1.15.3 scikit-learn==1.7.2 matplotlib==3.10.8 pytest==9.0.2
python -m pytest -c /dev/null --rootdir="$PWD" --confcutdir="$PWD" --import-mode=importlib -q tests/test*.py
mkdir -p "$D/evidence" "$D/figures"
python -u -m experiments.direction.train
python -u -m experiments.direction.estimate
python -u -m experiments.direction.controlled
python -m experiments.direction.decision
python -m experiments.direction.diagnostics
python -m experiments.direction.replay
python -m experiments.direction.probe
python -m experiments.direction.math_checks
python -m experiments.direction.analysis
python -m experiments.direction.figures
(cd "$D" && pdflatex -halt-on-error -interaction=nonstopmode MANUSCRIPT.tex)
~~~

## How to audit the result

* **Step 1.** plan.py reproduces the pre-study illustration separately. math_checks.py produces hessian.csv for 136 candidates and flows.csv.gz for scalar trajectories. A history of nuisance is the ideal competitor-only subtraction. The object control reverses that selection. Mixed removes both equally and H1 removes neither. The Hessian uses a local graph followed by Cholesky orthonormalization and the tied linear regressor. Loss levels compare points within an objective.
* **Step 2.** estimate.py samples the Gaussian model and applies a random orthogonal change of coordinates in state and history spaces. Separate 4096-command pilot and 8192-pair drift fit precede the two independent operator replicates. The 16 seeds share paired draws across stress conditions. Most stress conditions use four folds of 32768 pairs each. The main study uses nested prefixes of four 131072-pair folds. Absent and constant switches retain the main additive noise covariance. Identification is measured with operator error and principal overlap. The stress gain case adds a second switch under the same command. The swap moves only the competing factor on proximity. The labels are used for evaluating overlaps. The independent pilot requires a separate arm-only actuation environment. Only diagnostic masks include truth.
* **Step 3.** src/mh_peira_svreg/direction.py contains the spectral and robust solvers, candidate comparison, bounds check, direct cross-moment adjustment and retraction. The trace cap is two. The 10 percent leakage checks constrain current and next correlations with the inferred plane. Candidate scaling is feasible on the fitted design only. The raw score uses half of the split difference as an error proxy. Empirical adds the split gap test and rounded .07914 contrast threshold in the controlled setting, fixed at the .402 design point across the sweep. Archive empirical uses a positive score threshold with no claimed fold model. Only the strict policy would require a true bound. The missing certificate is represented by infinite uncertainty, so strict is H1 in this release. The supplementary covariance certificate was developed after the primary runs. It is a separate path calculation under the known Gaussian law. It never changes the deployed mask.
* **Step 4.** controlled.csv.gz contains 16 seeds × 7 strengths × 12 methods × 3 fits × 8 times, without discards. Masks are learned at .402 using the pilot and rotated back into simulation coordinates to evaluate the learning objective. Frozen canonical masks and free-plane weights are in masks/ and the fit NPZs. The primary controlled arm constraint uses the known basis. The stochastic and joint updates keep the head in the same output coordinates and take horizontal encoder steps. The saved profile head is the pre-update optimum at the last recorded update and can be reconstructed exactly at the endpoint using the encoder. The supplemental pilot.csv run explicitly reprojects the free rows after every proposed step. Its first invalid numerical run was excluded and replaced using the same seeds and optimizer. Both closed-form and reprojected paths have a numerical assertion. The archive used explicit projection from the start.
* **Step 5.** decision.csv contains per-code posterior cost and intervention frequency on fresh tests. qda.csv contains the supplementary fitted quadratic discriminant readout with diagnostic contact labels. The diagnostic can access more supervision than ordinary training. The two-axis indicator is a sufficient criterion in the aligned problem. The exact posterior evaluation handles unequal fractions. In an oblique pilot, the indicator is only a representation diagnostic. calibration.csv is a post-design Wishart experiment with fresh independent draws. The sufficient statistic is simulated without materializing millions of samples. No claim of distribution-free calibration is intended.
* **Step 6.** The original simulator uses radii from rank/evidence/ and proposals from budget/evidence/new. The 16 seeds, 11200–11215, were previously used. Fresh episode offsets are in FREEZE.md. Each 32-dimensional initial code uses an action-response anchor followed by leading components in its complement. No oracle labels enter that start. The 26 width-four methods and five width-three and width-six diagnostics share minibatches at each width. Saved model files contain method labels. Each free/fixed pair shares all initial parameters. The scalar removal is .10 for the 20-dimensional history and .50 for the four-dimensional Gaussian history. Both match a trace budget of two. Uniform removes all directions. The fixed rank controls, prior budget, and leakage-constrained spectral selection use matched bounds. The practical history coordinates use batch Cholesky whitening. The frozen selector uses population-standardized independent actions. The coordinate mismatch is a limitation in transfer. Additive uses normalized H plus uniform alignment. Reverse, sham, oracle and additive are diagnostic controls.
* **Decision comparison.** The archive table compares native whole-code rollout, a separate supervised cost probe with two 64-unit hidden layers trained for 500 updates on 256 trajectories and a simulator reference using 128 common futures. Candidate sets and opposite goals are replayed from prior C10 choices. Primary regret subtracts the best realized distance across 32. Avoidable regret subtracts the best available choice. The columns harm, change and delta refer to the old C10 whole-code choice. harmH1 and gainH1 in per_seed.csv use current protected H1. Shared failures mean positive regret for both protected H1 and protected spectral. Tail is the mean of the five largest increases within each seed. summary.csv includes both candidate banks. intervals.csv contains the paired 260-contrast simultaneous bootstrap, with signed differences method minus control. The pilot and supervised probes were supplemental. Zero observed variation is descriptive. It does not establish equivalence. No visual data were accessed.

## Limits

The solution proves a strict lower local basin for the stated conditional model and a finite slope criterion along a designated path. No theorem transfers the population basin, arm semantics, Gaussian history strengths or exact tracking assumption to arbitrary neural training. The shared-command model is a one-step law. The original archive gives a negative result for incremental CPA performance. The proposed optimization is restricted to feasible candidates under the leakage caps. A proof of optimality for the fully constrained matrix program is outside the evidence.
