# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

[Research report](MANUSCRIPT.pdf) · [Proofs in LaTeX](MANUSCRIPT.tex) · [Study design and pilot amendment](FREEZE.md) · [Primary table](evidence/confirm/summary.csv) · [Simultaneous intervals](evidence/intervals.csv) · [Verification](evidence/verification.txt)

**Decision for review** — finish synthetic work. A capped switching decision model improved the shared fallback. CPA-specific superiority failed. A bounded PushT transfer pilot is the next useful experiment, after review. No visual training occurred.

## Reproduce

Start at the branch or extracted ZIP root. Use a second copy for regeneration because CSV files, logs and checkpoints are written in place. Verify the original files before rebuilding. The local reports use Python 3.12.9, NumPy 2.2.6 and TeX Live 2022. The server used Python 3.10.12, PyTorch 2.6.0+cu124 and an NVIDIA L20Y. The 321 remote digests cover the frozen design, final deployed study source and primary data. They exclude environment-dependent summary tables. The full study manifest also protects the local report and figures.

~~~bash
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
A=docs/mh_peira/conditional/adaptive
sha256sum -c "$A/remote.sha256"
sha256sum -c "$A/SHA256SUMS"
python -m experiments.adaptive.verify
python -m experiments.adaptive.figures
(cd "$A" && pdflatex -halt-on-error MANUSCRIPT.tex)
~~~

The portable verification and plotting steps require NumPy, pandas and Matplotlib. The full study additionally uses the isolated server environment. The version inventory is in evidence/environment.txt. Start with the archived synthetic inputs, no visual data. CUDA verification checks the UUID of the active context against physical index 0. The legacy test_gpu1_isolation requires the opposite mask and is explicitly deselected. The new test_physical_gpu_zero checks the requested assignment.

~~~bash
python -m pytest -c /dev/null --rootdir=. --confcutdir=. --import-mode=importlib -q --deselect=tests/test_mh_peira_svreg.py::test_gpu1_isolation tests/test_adaptive_cpa.py tests/test_direction.py tests/test_theory.py tests/test_mh_peira_svreg.py
python -m experiments.adaptive.transfer pilot
python -m experiments.adaptive.power
python -m experiments.adaptive.transfer dev
python -m experiments.adaptive.transfer confirm
python -m experiments.adaptive.mechanism
python -m experiments.adaptive.identify
python -m experiments.adaptive.controlled
python -m experiments.adaptive.posterior
python -m experiments.adaptive.path
python -m experiments.adaptive.analysis
python -m experiments.adaptive.audit
python -m experiments.adaptive.verify
python -m experiments.adaptive.figures
~~~

## Evidence map and limits

- [Mechanism](evidence/certificate.csv) gives the exact two-axis rates. [Transverse roots](evidence/transverse.csv) use a four-variable finite difference chart. [Signed trials](evidence/tilt.csv) contain joint endpoints. The fold is an asymptotic condition.
- [Identification](evidence/identification.csv) uses one switch per object and competing factor. The column operator_error is the spectral norm of a projector difference. The column first is physical overlap of the first-moment plane. Hidden and collinear settings have undefined estimates. Paired measurement errors, gain labels and isolated arm trials are extra experimental capabilities. The additional independent-noise variant retains shared background resets. The arm estimate is evaluated against a known Gaussian error model.
- [Selector](evidence/selector.csv) records empirical mask leakage. In the asymmetric case a plug-in estimate uses the model-specific diagonal solution. The score is not a certificate. [Path optimization](evidence/path.csv) solves the full symmetric matrix program over finite differences. The estimated gate ignores unavailable uncertainty bounds and is only a diagnostic. Valid means positive ground-truth decrease on every segment. The start and target are evaluated directly. This test does not provide a neural convergence guarantee. The shift setting changes the competition law and re-estimates its moments. It is a stress test, not zero-shot transfer.
- [Controlled endpoints](evidence/mechanism.csv), [trajectories](evidence/controlled.csv.gz), [conditional posterior](evidence/posterior.csv) and [decision cost curves](evidence/prices.csv.gz) cover both profile and joint runs. File suffix 0 is noisy joint and 1 is population profile. Rows in each NPZ follow seed then method order. The controlled initialization uses a physical low-object configuration for everyone except direct controls. Oracle rows access true anchors and designed masks. The four arm estimates are shared across methods. The new conditional controller is evaluated separately in transfer.
- [Development](evidence/dev/summary.csv), [pilot](evidence/pilot/summary.csv), [sizing](evidence/size.json), [confirmation](evidence/confirm/per_seed.csv) and [individual choices](evidence/confirm/choices.csv.gz) include both bank sizes. Transfer checkpoints contain learned encoders and predictors. The replay switch head is stored in heads files. Supervised diagnostic heads are regenerated from fixed seeds. Both the adaptive spectral and strict CPA policies share the adaptive H1 fallback without intervention labels. Only one copy is counted. The adaptive tolerance uses empirical repairs. The original fixed and free baselines retain their training rules. No repeated confirmation selection.
- Regret uses the best realized outcome among all 32. Avoidable uses only offered actions. Expected uses mean cost under 128 independent future noise draws shared across candidates. Travel is net displacement. The opposite column stores choices for the mirrored target. Tail averages the five largest signed regret increases within each seed. The capped branch was frozen after pilot and before the 64-seed run. [Matched cap replay](evidence/cap_audit.csv) is post hoc. Simultaneous intervals exclude this exploratory check. Candidate labels and task-level observations are dependent within a seed.
- The focused test suite passed 56 tests. An earlier run failed the historical GPU 1 assertion with mask 0. A malformed selection attempted to collect unrelated repository tests and failed on missing visual dependencies in the isolated export. A Python 3.10 syntax issue in the path audit was fixed before measurement. A replay launched before its summary existed was rerun after analysis. The primary training results were retained. A server timing log is recorded per phase. The archived results were checked locally against the server digests.

## PushT handoff

The [read-only checkpoint inventory](evidence/pusht_preflight.txt) contains 40 matching weight digests for 4200–4209, arms A/E/M/L, at runs/gate2af in the original remote checkout. Cross-check with the sibling [frozen manifest](../../gate2a4/finals.json). Weights and visual data are excluded from this package. No inference on images has been run here. Previous holdouts have already been analyzed and should be treated as development evidence.

The first comparison after approval should cache training-only latent transitions for existing A and E encoders on GPU 0. Match held-out candidates, goals, movement estimates and controller class across encoders. Keep A with its native controller as the reference. Fit a direct low-rank response control and compare native, constant-gate and state-gate decisions on the same feasible bank. The two-mode enumerator scales exponentially in horizon, so begin with the existing short action chunks. Check for mode collapse, relevant response directions and task-conditioned changes before spending compute on encoder training. A missing interaction assignment must stay labeled as observational. A matched H1/spectral/CPA training comparison can follow within the same PushT pilot. State labels are for audit only. Keep Cube outside this review.
