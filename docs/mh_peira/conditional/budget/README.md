# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

[Review report](MANUSCRIPT.pdf) · [Editable source](MANUSCRIPT.tex) · [Plan](PLAN.md) · [Protocol](FREEZE.md) · [Decision](evidence/decision.json) · [Tables and weights](evidence/) · [Figures](figures/)

## Scope

The study asks whether removing arm predictability can preserve object position and response to commands while improving goal-directed decisions. The matrix selection, local update and predictor screens all failed. Per the frozen protocol the 12-cell training study, donor intervention, 32-seed calibration and powered confirmation were withheld. No new end-to-end or visual training ran. The preliminary numeric screens use only the same 16 archived development seeds. Prior data and code come from the standalone joint release at a8cf44e7d9e5dcd21ab41bbf063fed01d437b683. The live branch returned 6f25305 at the start of this study. This package includes the historical dependencies.

## Verify before regenerating

Run from the standalone ZIP root or the research checkout. Integrity checks are standard-library only. Checksums cover the shipped files. New runs overwrite experiment outputs and have machine-dependent runtime, GPU receipts and PDF metadata. Regenerate in a separate copy.

~~~bash
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src:$PWD"
D=docs/mh_peira/conditional/budget
python -S -m experiments.contact.verify
python -S -m experiments.joint.verify
python -S -m experiments.budget.verify
~~~

## Environment and execution

GPU execution used Python 3.10.12, PyTorch 2.6.0+cu124, NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.3, scikit-learn 1.7.2 and pytest 9.0.2. PyTorch allocated a tensor on the sole visible device and queried the CUDA driver context UUID for a match to physical device 0. All four GPU receipts are in evidence/old and evidence/new. CPU-only double precision was used for geometry and the local solves. No external datasets or credentials are needed. The report and figures were built locally with Python 3.12, NumPy 2.2.6, pandas 2.3.0, Matplotlib 3.10.3 and TeX Live 2022. The earlier environment record is in the joint release.

~~~bash
python -m pytest -c /dev/null --rootdir="$PWD" --confcutdir="$PWD" --import-mode=importlib -q tests/test_budget.py tests/test_joint.py tests/test_contact_response.py tests/test_action_cost.py tests/test_isolation.py tests/test_response.py tests/test_selective.py tests/test_shared_target.py
python -m experiments.budget.replay
python -m experiments.budget.controls
python -m experiments.budget.geometry
python -m experiments.budget.certificate
python -m experiments.budget.transfer
python -m experiments.budget.steps
python -m experiments.budget.forecast
python -m experiments.budget.evaluate
python -m experiments.budget.report
python -m experiments.budget.outcomes
python -m experiments.budget.figures
(cd "$D" && pdflatex -halt-on-error -interaction=nonstopmode MANUSCRIPT.tex)
~~~

The first pytest discovery inherited the parent SADL configuration and imported a different package. The explicit configuration above fixes discovery. All 53 tests passed on the server. The first fit wrote the second group under old/new. The fitter now resolves both paths from a common root. We moved the existing weights and logs into new before evaluation. No checkpoint was chosen based on its audit score.

## Code and evidence map

* src/mh_peira_svreg/budget.py contains the contraction dual solver, residual gain regression, differentiable profiled risk, goal contrast and importance weights. Tests check diagonal and zero-budget solutions, gradients, null and shuffled controls, paired labels and sampling identities.
* replay.csv and capacity.csv reconstruct the historical feasibility calculation. control_error.csv compares archived and replayed control cells. geometry.csv contains per-seed physical audits and validation decisions. The p and q columns there describe the selected candidate for that seed. Identify actual zero fallbacks via energy or contractions.npz. The hard-only row is the unconstrained-in-validation historical rule. The matched control caps its validation leakage by the selected rule. The interpolation row is a raw directional diagnostic. The simple comparator searches 101 interpolation values with a feasible continuous scale.
* grid.csv has 49 solutions per seed, including the fixed 10% pair. The gap is a normalized primal-dual bound. The independent decomposition inequality is optimized at equal 10% caps in certificate.csv. All modifications in transfer.csv are sensitivity analyses. No change to the primary rule was made. angles.csv and moments.npz support the gradient checks.
* steps.csv, trials.csv and alignment.csv record the proposal comparison. The original checkpoint and Adam direction are immutable. Program fallback means using the best feasible dense comparison, including zero. The matched rows equalize length and recheck feasibility. These rows measure local changes only.
* old and new are two sets of freshly trained predictors using identical folds. Old includes direct, interaction, weighted and signed, with joint meaning the previous signed-plus-cost ranking. New includes residual, sampled, separate and paired. The scale and movement models have no goal input. The paired scorer uses one observed goal at inference. The paired term is evaluated on the two goals of a single logged endpoint at training. In policy_means.csv the previous joint score is called signed_cost. The output of a bank's motion heuristic and its logged margin apply to its primary policy only. Movement is an observable proxy on the decision side and a physical measurement on audit.
* Each heads file has eight batched endpoint models plus auxiliary parameters, normalization, readout and calibration. The forecast and horizon tables are disjoint from training. training.csv logs every 100 steps for both phases. Timings and peak allocated MiB are cumulative within each group and seed. Do not sum over heads.
* policy.csv reports first-goal metrics. choices.csv.gz includes the opposite-goal choice. Each task is repeated across models and policies. The two runs intentionally repeat whole-code and privileged controls. banks.csv.gz includes the maximum error in estimated relative costs across all candidates and both goals. diagnostics.csv contains within-bank order and contrast estimates. ranks.csv is ordered by predicted cost. Only predicted ranks of endpoint policies use their own forecast hit probabilities. The scalar cost diagnostics inherit endpoint probabilities. Never use simulator-only measurements for deployment.
* intervals.csv has pointwise percentile intervals and simultaneous intervals across 111 contrasts. The primary_lower column uses only the nine frozen outcomes. Gains are positive when favorable. Natural deltas use paired minus whole code. The C-H gap is CPA gain minus H1 gain. calibration.csv and outcomes.csv are diagnostic, with outcomes broken down by realized hit or miss. Units of inference are training seeds. No recovery-time or formal visual claim follows from these records.
