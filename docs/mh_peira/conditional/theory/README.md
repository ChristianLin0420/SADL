# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

[13-page review and proofs](MANUSCRIPT.pdf) · [TeX](MANUSCRIPT.tex) · [Frozen comparison](FREEZE.md) · [Figures](figures/) · [Results](evidence/) · [Intervals](evidence/intervals.csv)

**Hold visual training.** The controlled population model has a genuine rank-four local minimum. The archived shared-command simulator does not establish that premise for H1. The extra term fails the joint preservation and incremental downstream criteria. All observations here concern synthetic data. The simulator seeds are development seeds reused to preserve the previous candidate banks. No confirmation cohort was opened.

## Reproduction

Use the portable release root. Base checkout 65a9c16a341562cf1b4c742568e5a07ba5f34144 on codex/mh-peira-svreg. The release contains the preceding portable archive and new source and evidence. The inputs checksum records the frozen design and parent manifest. It is a local record without third-party preregistration. Check the supplied outputs before regenerating. Rebuild in a separate copy since outputs, GPU receipts, runtimes, PDF metadata and compressed files can change.

~~~bash
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src:$PWD"
D=docs/mh_peira/conditional/theory
python -S -m experiments.budget.verify
python -S -m experiments.theory.verify
~~~

The GPU server ran Python 3.10.12 and NVIDIA L20Y with CUDA 12.4 PyTorch. For a new Python 3.10 environment the following commands install the direct dependencies. The command sequence regenerates the study. Plotting and report assembly can be done separately on CPU. The review used macOS Python 3.12 for analysis and TeX Live 2022. The 63 tests cover the nine portable test files. The parent repository includes additional unrelated tests.

~~~bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install numpy==2.2.6 pandas==2.3.3 scipy==1.15.3 scikit-learn==1.7.2 matplotlib==3.10.8 pytest==9.0.2
python -m pytest -c /dev/null --rootdir="$PWD" --confcutdir="$PWD" --import-mode=importlib -q tests/test*.py
mkdir -p "$D/figures" "$D/evidence"
python -m experiments.theory.pop
python -m experiments.theory.dynamics
python -m experiments.theory.sample
python -m experiments.theory.bridge
python -u -m experiments.theory.train
python -m experiments.theory.transfer
python -m experiments.theory.replay
python -m experiments.theory.history
python -m experiments.theory.analysis
python -m experiments.theory.figures
(cd "$D" && pdflatex -halt-on-error -interaction=nonstopmode MANUSCRIPT.tex)
~~~

## Evidence and implementation

* src/mh_peira_svreg/theory.py implements the sample covariance of action responses with quadratic state features, symmetric fold products, input projection energy with a differentiable solve, and observed drift residualization. A singular row Gram matrix raises an error. No eigenvalue clipping is used. Arithmetic checks and exact angle calculations use CPU float64. CUDA for simulator training and the empirical-operator free-plane study is checked by UUID against physical index 0. See device.json and bridge_device.json.
* Steps 1 and 3 use pop.py and dynamics.py. population.csv, curvature.csv and angles.csv.gz contain the exact matrix, finite difference, block Hessian, stop-gradient and joint head records. Bridge uses the same conditional law with estimated H and an exact population baseline. The full two-angle chart and its predictor start at matched fitted weights. In the supplemental history construction, the label nuisance refers to a previous command explaining the competing factor. history.py and history.csv add an existence and reversal example after the main runs. The header critical is an absolute weight, while ratio always uses the original H1 threshold.
* Steps 2 and 4 use sample.py and bridge.py. finite.csv has all folds by size, noise level, method and mixing seed. The interval calculations condition on fitted maps. Object and plane overlaps divide the sum of squared cosines by two. Only the constraint uses the arm span. The main sample study never fits to object labels. teacher.csv tests an additional arm pilot, mixed and random spans. The pilot requires a separate intervention environment. risk uses a fitted plane and rank-four code, plane_only removes the code bottleneck, and code_only supplies the true plane. bound is the oracle upper bound on the sum of squared sines for cross-fit. The pooled square and cross product use both folds. The same-fold square uses one. Each conditional risk is measured relative to the full-state rule. The known contact radius, Gaussian model and randomized action assumptions matter.
* Step 5 uses replay.py with the original C10 indices from budget/evidence/new/choices.csv.gz. The common candidate bank is preselected by earlier models. The two choices have different proposal provenance. A tie selects the first one. Full scoring evaluates all 32. Each method supplies its own fixed rollout parameters. The frozen selector uses the whole latent distance without a new trained decision head. Simulator labels enter scoring only. choices.csv.gz has 86,016 rows. Each row includes the opposite-goal choice. Expected regret uses 128 shared futures. Regret subtracts the best of 32 realized distances. Avoidable regret subtracts the best allowed distance. Arm travel measures net displacement. Harm and delta in choices compare with archived C10 whole, while harmCPA, gainCPA and tail in per_seed.csv compare with the newly trained CPA. Shared failures are positive regret for both CPA and H1. Tail averages the five largest regret increases in each seed including ties.
* Step 6 uses train.py and analysis.py. All 14 methods share data, steps, directions and draws within seed. Each fold uses 256 independent trajectories with dependent time samples. Fold 401 uses 128 trajectories for the fixed preprocessing, and 404 and 405 use 64 each for fitting and scoring ordinary least squares probes. Physical labels are used for the specified starting construction, oracle comparison and scoring. Inputs to the fitted H exclude physical state. Weights are inference snapshots in method order from train.py. The intervention uses unit Frobenius norm even for the shuffled control. Only H and quadratic controls use fitted preprocessing. This is an added information and compute budget. The inverse and quadratic heads have weight .1. Bilinear adds a trainable action by code interaction. A separate diagnostic in transfer.py uses offset 406 for empirical additive derivatives. It does not identify the nonlinear optimizer's stationary points.
* The comparative results in intervals.csv are CPA+H minus control. A beneficial regret change is negative. Balanced and natural objectives are distinct. No method was chosen by the table. Tables ending in _summary have across-seed means and sample standard deviations. The controlled and archive experiments use distinct seeds. Derived visualizations and the history, empirical bridge and arm pilot diagnostics are supplementary. No joint stochastic optimization or multi-step performance guarantee is claimed.
