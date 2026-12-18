# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

[Read the manuscript](MANUSCRIPT.pdf) · [Development rules](DESIGN.md) · [Decision](evidence/decision.json) · [Figures](figures/)

Stop before confirmation and visual training. The paper reports a synthetic development study. It preserves the prior negative results. The combined learner fails both the +.10 object readout and .020 regret requirements. No fresh confirmation seeds were trained or evaluated.

## Evidence guide

- Step 1 — references.csv, paths_scarce.csv, paths_joint.csv, capacity.csv and slack.csv. These use archival or development data. The two paths files report one seed per method, metric and scoring assumption. Conditional forecasts have privileged state access.
- Step 2 — the filter tables ending in 11000.csv or 11100.csv, centering.csv, signals.csv and curvature.csv. The training-only NPZ files hold the actual targets, preliminary covariance, baseline operators, activation and validation-fold statistics. The columns named full0 and full1 in CSV files are object overlaps for evaluation. Independent episode shifts act on commands. The slow case holds persistence fixed at .995 for a competing actuator. The no-contact case measures abstention and produces undefined contact errors.
- Step 3 — src/mh_peira_svreg/shared_target.py implements response filters, decoder, retention and centered use losses. experiments/use/train.py provides the actual predictor update. The 10 CPU mathematical and implementation tests cover derivatives, iid probe centering, contact branches, gradient routing, rollout parity and label independence. GPU receipts accompany all training. The timing control with the common wall-clock budget was added after the fixed-step timing failed the 5% tolerance. We kept both.
- Step 4 — *_results.csv files hold every training seed. *_goals.csv.gz files contain actions chosen for the original and mirrored goals, primary regrets, target choices, reversal benefits and common oracle distances. Prefix states, final weights, checkpoint curves, model identities and GPU metadata are in evidence/models. The frozen comparison trains only the predictor. The restart cohort uses 68 previously validated width-four donors with fresh evaluation offsets 88 and 89. Prefix Adam moments and matrices are exported in donors.npz. The original bank digest and IDs are in donors.json.
- Step 5 — *_decision.csv records the eligibility rules. The best unsuccessful development setting was retained as a diagnostic. Calibration is a disjoint validation sample. Raw arm movement, natural start sensitivity, complete failures, arm matching and larger refits are included. No new arm-motion margin or confirmation multiplicity family was selected after the stop. The nominal sample size in decision.json only describes two H1 contrasts under a Gaussian approximation. New confirmation would have required at least 128 seeds and an independently locked design.
- Step 6 — means.csv, paired.csv, failures.csv, assignment.csv, decomposition.csv, matching.csv and natural.csv. All 95% intervals are exploratory training-seed resamples. Seeds recur across cases. The 2692 count includes 128 timing continuations and 612 historical recovery continuations. It is not a count of independent training datasets. Neither frozen timing nor control selection licenses a claim of superiority.

## Model keys

H1 is ordinary one-step alignment. KeepH and KeepC are protected without the interaction head. H and C followed by two digits are protected H1 or CPA with the head. First digit 0/1/2 means retention 0/.05/.25. Second digit 0/1/2 means predictive use 0/1/4. Only development includes digit 2. Hist shifts histories. All protects all prefix scores. Generic targets the top two observation principal components. Shift uses a shifted command moment. Single uses the one-step moment. Single and Shift retain the same activation mask for attribution. Old uses the prior normalized reward with the new head. Light03 and Light06 are unguarded lower-weight CPA. Clock holds training seconds approximately fixed. The target scorer is diagnostic even when training abstains.

## Reproduce the evidence

Use the repository root or extracted review ZIP. The training host used Python 3.10.12, PyTorch 2.6.0+cu124, an NVIDIA L20Y and the parent response study environment. Prior dependency versions are in docs/mh_peira/conditional/response/evidence/versions.txt. The actual runs used a private checkout under runs/use1023/code. The original read-only donor bank is optional for portable replay.

~~~bash
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/src:$PWD"
D=docs/mh_peira/conditional/use
E="$D/evidence"
python -m experiments.use.verify
python -m pytest -q -c /dev/null --rootdir=. --import-mode=importlib tests/test_shared_target.py tests/test_response.py
python -m experiments.use.theory
python -m experiments.use.bound
python -m experiments.use.frontier
python -m experiments.use.assignment
python -m experiments.use.sensitivity
python -m experiments.use.report
python -m experiments.use.figures
(cd "$D" && pandoc MANUSCRIPT.md --from=markdown-implicit_figures --pdf-engine=xelatex -o MANUSCRIPT.pdf)
~~~

The first command verifies 301 immutable server hashes and checks all training receipts, IDs and starts. Run it before making new outputs. To replay saved GPU models on CPU, run the following in a disposable copy. Recompression timestamps, library versions, host arithmetic and measured runtime may differ. The archived Mac and Linux pilot replays agree in every action choice and to within 7e-15 in logged numbers. The seed ledger was run from a complete local snapshot after cloud file reads timed out. Use the full checkout for this audit, since the portable subset omits other historical studies.

~~~bash
python -m experiments.use.ledger 256
python -m experiments.use.replay scarce
python -m experiments.use.replay joint
for folder in "$E"/models/*; do
    python -m experiments.use.evaluate "$(basename "$folder")"
done
~~~

## Repeat training in a disposable copy

These commands assume GPU 0 and a writable parent directory for the run logs. The pilot freeze and grid are serial, as are all training groups below. Seeds 9400–9431 were used only for archival scoring. The following commands reproduce the already made development decision. The diagnostics launcher asserts the stop and fixed C11 choice. Never replace signed historical evidence with a rerun.

~~~bash
for case in scarce none variable slow background joint easy random3; do
    python -m experiments.use.targets "$case" 11000 16
done
python -m experiments.use.targets scarce 11100 32
python -m experiments.use.train scarce freeze 11000
python -m experiments.use.train scarce grid 11000
python -m experiments.use.evaluate scarce_11000_grid scarce_11000_freeze
bash experiments/use/diagnostics.sh
bash experiments/use/restart.sh
bash experiments/use/clock_check.sh
~~~

For exact historical fold inputs retain the archived NPZ files. The original bank was validated via experiments.use.recovery with the previously trusted bank at ../../mh_final_gate. If that path is absent, the restart uses the exported numerical archive, generates original train trajectories from the verified radii and reuses joint_40.npz. For safety, only mount an original bank from a trusted local source. Historical intermediate serialized objects are unnecessary for the portable replay. Main results, the failed development decision and the new probes are independent of an internet connection. The ZIP contains the required legacy checkpoints and synthetic modules.
