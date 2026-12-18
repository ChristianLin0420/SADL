# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

[Manuscript](MANUSCRIPT.pdf) · [Design record](DESIGN.md) · [Decision](evidence/decision.json) · [Figures](figures/) · [Primary table](evidence/means.csv) · [Paired inference](evidence/contrasts.csv) · [Failure diagnosis](evidence/mechanism.csv)

**Development stopped.** No fresh calibration, confirmation or visual training. Start from the root of the repository or the extracted review archive. The code extends the previous study at 7530d06. Review numerical integrity before regenerating anything. All file hashes use paths relative to the project root.

~~~bash
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH="$PWD/src:$PWD"
D=docs/mh_peira/conditional/rank
E="$D/evidence"
python -S -m experiments.rank.verify
(cd "$E" && sha256sum -c server.sha256)
python -m pytest -q -c /dev/null --rootdir=. --import-mode=importlib tests/test_action_cost.py tests/test_response.py tests/test_shared_target.py
~~~

The first verification uses only the standard library. Use shasum -a 256 -c on macOS in the second check. The Linux GPU environment used Python 3.10.12, torch 2.6.0+cu124 and the earlier response study environment. See docs/mh_peira/conditional/response/evidence/versions.txt. CPU analysis needs PyTorch, NumPy, pandas, SciPy and Matplotlib. The 17 tests passed both locally and on the server. The local portable replay used float64 arithmetic. The 32-bit training weights and device receipts are preserved.

## Replay without training

Run only in a disposable copy. Replay replaces derived tables and plots. Compression timestamps and rendering can differ. Verify untouched archives first. In a full repository, run python -m experiments.rank.ledger 256 to audit seed columns and earlier documented bank ranges. The portable subset omits unrelated historical data. The recorded early ledger used 155 historical CSV files, with the previous 11000 and 11100 ranges excluded by construction. The extended audit includes their CSV files and found zero overlap across 190 files. The ledger checks recorded seed IDs and does not prove stochastic independence.

~~~bash
bash experiments/rank/reproduce.sh
(cd "$D" && pandoc MANUSCRIPT.md --from=markdown-implicit_figures --pdf-engine=xelatex -o MANUSCRIPT.pdf)
~~~

## Repeat training on a CUDA host

Start from a disposable copy and run the exports above. Keep the archived use inputs in place. Training, including the frozen readout stage, verifies a single visible GPU and compares the CUDA context UUID with physical device 0. The original research checkout ran in runs/rank1218/code. Nothing reads confirmation seeds. The training entry point restricts the new population to development. The two supplemental guard checks are included last.

~~~bash
python -m experiments.rank.screen
python -m experiments.rank.theory
python -m experiments.rank.targets scarce none background slow random3 joint
python -m experiments.rank.frozen
bash experiments/rank/run.sh
bash experiments/rank/reproduce.sh
~~~

The frozen trainer requires the .020 privileged screen to pass. The main trainer requires the screen and a completed frozen receipt. Run in a fresh output directory for strict sequencing. The frozen stage uses archived H10 and C10 arrays. The shared prefix is recreated on each training invocation. Timing controls are hardware dependent. The reference receipt contains the original number of updates, duration, maximum allocated GPU memory, software versions, steps and initial model digest across the receipt and model metadata. The model arrays contain the trained weights. Prefix checkpoints and score curves support the recovery analysis. Training can be repeated from the prefix recipe. Final optimizer states are not exported.

## Where to find each result

1. screen11000.csv and screen11100.csv report ranking, stratum, top-k success coverage and physical regret. The screen rank column is the realized midrank of the selected action. hashes*.csv identify all original banks and outcomes. The projected scorer averages two unsquared distances in the two training filters. The planning paths use separate shocks, including shared terminal sensor noise across candidates.
2. curvature.csv checks direct derivatives of the local decision model attached to the inherited angular curvature. tests/test_action_cost.py verifies sign symmetry, cost identities, encoder gradient routing, independent NumPy rollout parity, the bounded perturbation example and stationary curvature.
3. frozen.csv and the four head files isolate readout-only fitting. Each model uses a fixed stored H10 or C10 encoder and predictor. Their inherited world-model metrics and curves refer to these original checkpoints. Models under evidence/models contain all 736 new continuation endpoints. Arrays for inactive cost paths are omitted. Code lives under experiments/rank and src/mh_peira_svreg/action_cost.py.
4. scarce_11200_dev.csv contains every primary model and seed. The corresponding goals file stores choices on the original and mirrored requests. Regret is the first goal. Pair and credit store the mirrored decomposition. The best_rank column is the position of the first realized minimizer in the predicted ordering. For raw fallback ties all bank actions remain in the denominator. The five stress files use the same seed identifiers. Curves cover the shared prefix and the continuation. Timed runs have fewer observations. Guard sensitivity and arm interpolation appear in guard.csv and matched_arm.csv.
5. decision.json records the frozen checks. contrasts.csv uses a nine-contrast exploratory family. all_intervals.csv and mechanism.csv contain distinct, wider reporting families. Each has descriptive paired percentile and simultaneous intervals. The stopping rule uses the development means. No downstream success can be inferred from passing a subset of checks.
6. diagnostics.csv, components.npz, paths.csv.gz, ranks.csv and discordant.csv support the scorer audit. components.npz contains learned centered components and realized physical references on the balanced tasks. The separate diagnostic table uses expected projected distances for comparison. CShift uses a different training target and should not be interpreted as calibrated to the primary filters. plots use seed-level summary tables and actual trajectories. Two discordant cases are selected by a fixed lexicographic rule after observing the failure.

A missing contact metric is expected in the no-contact case. The historical mask and historical stop remain unchanged. An initial frozen launch stopped before fitting because the archived arrays had not yet been staged. An evaluation key collision and local test discovery issue were corrected before producing the final evidence.
