# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

[Review PDF](MANUSCRIPT.pdf) · [Plan](PLAN.md) · [Frozen choices](DESIGN.md) · [Results](evidence/means.csv) · [Paired contrasts](evidence/paired.csv) · [Seven figures](figures/)

**Stop before visual training.** The estimator passed on the primary synthetic distribution. The feasible direction comparison failed. We completed the independent test of frozen prediction and action selection. This study extends SADL commit 6694b52d7424e944295c324ced862b24d99a2ae9. All commands below start at the repository or extracted ZIP root.

## Integrity and tests

~~~bash
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
D=docs/mh_peira/conditional/isolation
E="$D/evidence"
python -B -S -m experiments.isolation.verify
printf '[pytest]\n' > "$D/replay.ini"
python -m pytest -q -c "$D/replay.ini" --rootdir="$PWD" --confcutdir="$PWD" --import-mode=importlib tests/test_action_cost.py tests/test_response.py tests/test_shared_target.py tests/test_selective.py tests/test_isolation.py
~~~

The offline verifier needs only the standard library. SHA256SUMS is relative to project root and covers the new code, protocol, evidence, figures and report. server.sha256 within evidence is relative to that folder. Verification also recomputes study decisions and key per-seed arithmetic. The tests use an explicit pytest configuration so a parent checkout cannot inject another src package. The GPU host used Python 3.10.12 and torch 2.6.0+cu124 in the existing [environment](../response/evidence/versions.txt). The first server test invocation inherited a parent path and failed during import. Isolating pytest configuration resolved collection. All 31 tests then passed.

## Replay in a separate copy

The study uses the archived checkpoints provided in the ZIP. Preserve the historical.npz file, a subset of logged indices and frozen choices from the previous audit. To regenerate it from a full repository, call extract() in experiments.isolation.log_replay. The historical ledger requires the full pre-study tree. Run python -m experiments.isolation.ledger 256 there for the original count. The portable subset intentionally omits unrelated historical records.

The following overwrites numerical outputs in the copy. Verify the original first. GPU stages check a single visible CUDA device and match the active context UUID to physical GPU 0. No other GPU is needed. The original server run used runs/iso1218/code. The three independent identification batches ran concurrently on CPU. Serial reproduction is equivalent. The screen and training inputs use distinct observations. GPU timings, file metadata, gzip headers, plot fonts and floating-point rounding can differ.

~~~bash
# Use the exports, D and E variables above.
python -m experiments.isolation.identify scarce
python -m experiments.isolation.identify none always gain
python -m experiments.isolation.identify background slow sensor
python -m experiments.isolation.screen
python -m experiments.isolation.theory
python -m experiments.isolation.steps
python -m experiments.isolation.heads archive
python -m experiments.isolation.evaluate
python -m experiments.isolation.diagnose
python -m experiments.isolation.log_replay
python -m experiments.isolation.report
python -m experiments.isolation.figures
(cd "$D" && pandoc MANUSCRIPT.md --from=markdown-implicit_figures --pdf-engine=xelatex -o MANUSCRIPT.pdf)
~~~

Use report and figures alone on a CPU to rebuild the summaries from recorded data. The report text is manually authored. The fresh encoder and confirmation arms were conditional and stayed closed. The test of common projected length, projector ablations and reference replays are explanatory analyses after the decision.

## File guide

* Identification uses 11200–11215, offsets 140–142. Each case has a CSV and an NPZ containing filters and reduced moment matrices. In identification tables quiet denotes the proposed four-dimensional fit, raw the 32-dimensional moment, full the prior two-horizon filter. The active field is a deployable decision only for quiet, raw and full. Single, shifted and random are diagnostic bases with no activation decision. Single and shifted share the old full fit's spectral metadata. Use their geometric scores only. The four-mode basis assumes a known dimensionality and lower innovation noise. Null filters are scored before abstention.
* interventions records equal-length sensitivity and ablations. logged and replay_means hold fixed prior choices at offset 124. gate and updates record the strict launch decision. steps verifies accepted steps, common projected lengths and EMA. The latter reconstructs a fixed-weight 16-batch cosine schedule with mixing from .5 toward .05. theory records every example including Hessian, finite differences and local boundary derivative. K is the Schur complement.
* archive has 16 NPZ bundles, one per seed. Each stores input transformations, weights and common antithetic draws for three predictor types and four encoders. The order is point, Gaussian, mixture, each with H1, C00, H10, C10. Fit, held-out likelihood and decoder data use offsets 161, 162 and 163. The training curves are in learning.csv. Forecast risk is squared error for point and negative log likelihood for probabilistic predictors.
* Panel names archive, balanced and natural denote offsets 131, 171 and 173. actions.csv.gz contains 55,296 rows for whole, mix and short. These include matched bank fingerprints and mirrored choices. The independent experimental unit remains the seed. Available denotes a realized success among the top four by the original score. Policy reports all methods, tail cost (mean worst five increases), oracle comparisons and gains and losses per seed. Means averages counts over seeds. Paired comparisons use 14 simultaneous intervals. Intervals.csv (lowercase filename) holds pointwise exploratory intervals. Seed columns in grouped means are identifiers averaged by the table writer and have no analytic meaning.
* The physical references, task strata, true axes, probe outcomes and arm tolerances are diagnostic or development measurements. The primary estimator and learned heads use observations and randomized commands only. The arm probe enters the archived step feasibility procedure. No physical label selects an action in a deployed scorer.
