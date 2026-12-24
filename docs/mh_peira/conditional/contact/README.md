# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

[Review](MANUSCRIPT.pdf) · [Theory and results](MANUSCRIPT.md) · [Six-step plan](PLAN.md) · [Frozen design](FREEZE.md) · [Decisions](evidence/decision.json) · [Contrasts](evidence/intervals.csv) · [Plots](figures/)

Run at the SADL root from revision 6f25305509b603bbab80de6a4f7980e1eb2ae53a plus these changes, or from the extracted research subset. Use a scratch copy because replays regenerate evidence. The ZIP includes required inputs. Use the original checkout for the complete historical ID audit. All commands use physical GPU 0 only. Numeric analysis uses CPU float64. The only CUDA workloads are the historical training replay and frozen heads with their audits.

## Reproduce the evidence

Use Python 3.10.12 and the archived environment in evidence/versions.txt (Torch 2.6.0+cu124, single L20Y). The GPU stages verify the CUDA context UUID against nvidia-smi. CPU stages also work on a laptop with torch, scipy, matplotlib, pandas, scikit-learn and pytest. Environment files document the original installation. The subset requires no visual datasets.

~~~bash
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
D=docs/mh_peira/conditional/contact
python -S -m experiments.contact.verify
# Full history only
python -m experiments.contact.ledger 256
# Recreate the historical run and response screen
python -m experiments.contact.replay
python -m experiments.contact.target
# Verified positive target required for the following two branches
python -m experiments.contact.step
python -m experiments.contact.forecast
python -m experiments.contact.evaluate
# Exploratory diagnostic controls
python -m experiments.contact.budget
python -m experiments.contact.sensitivity
# Regenerate analysis and test
python -m experiments.contact.report
python -m experiments.contact.figures
python -m pytest -q --rootdir="$PWD" --confcutdir="$PWD" --import-mode=importlib tests/test_contact_response.py tests/test_action_cost.py tests/test_isolation.py tests/test_response.py tests/test_selective.py tests/test_shared_target.py
(cd "$D" && pandoc MANUSCRIPT.md --from=markdown-implicit_figures --pdf-engine=xelatex -o MANUSCRIPT.pdf)
~~~

Exact file hashes apply to the shipped artifacts before regeneration. Timings, container identifiers, compiler metadata, numerical libraries and bootstrap plotting backends can differ. Figures use 5,000 seed resamples for rendering. Tables use 30,000. Table means retain all 16 seeds and intervals use paired differences. The report is an authored interpretation of the archived run.

## Record map

* replay.csv compares C10 parameters and arm/object probes. adam.npz holds pre-step parameters, moments, gradients, ages, metric and proposals. The trainer reconstructs EMA state during replay. The candidates are functional counterfactuals, with no persistent optimizer or EMA commits.
* risk.csv contains both audit and swapped-fold results. The fitted gap includes regularization, estimation and differing dimensions. The quadratic interaction control has the same number of fitted action coefficients as the moment regression. Contacts, state coordinates and physical mixing are held out of the new fits. Historical normalized halving also reproduces its old arm-probe screen. No privileged probe selects the proposed step.
* steps.csv records changes from each starting point. Risk is a reduction. Positive object and arm values are improvements. The separate row gives the dense encoder with a full predictor step. The normalized rows have no predictor proposal. lines.csv contains every segment evaluation. budget.csv compares equal extra gradient and trial caps and a secondary .15 s incremental deadline after caching the dense line. Its cap uses the observed number of program trials. Treat this timing comparison as descriptive.
* Each heads file contains eight predictors, preprocessing, decoder, scalar noise estimates and validation thresholds. training.csv contains losses with different targets. forecast.csv and horizon.csv contain common audit metrics. Only the latter is conditioned on a response output. Each sample in an episode remains in the same split. The resampling control uses mean window weights and may alter the per-command estimand.
* policy.csv gives realized hindsight regret and a separate expected regret against the lowest mean physical distance, estimated using 128 shared future draws for every candidate. Expected regret and the privileged reference share draws. choices.csv.gz contains actions for both goals, successes, distances, gap and movement. flips.csv compares paired success. ranks.csv reports predicted and realized probabilities, Brier score and cumulative coverage. substitute.csv replaces only the start term. All developmental results are descriptive.
* paired.csv, intervals.csv and decision.json implement the stopping rule. The full prospective three-factor test, sustained recovery, power claim, GPU visual pilot and deployment remain outside this release after both prerequisites failed. No data from reserved training IDs were fitted.

The initial seed check used the preceding isolation ledger and confirmed the intervening results were restricted to the same 16 seeds. Run ledger.py on the full tree to repeat the CSV and bank scan. The ledger checks documented training IDs only. It cannot certify absence of unrecorded experiments.

The completed full-tree scan in evidence/ledger.txt covered 271 CSV files with documented seed fields, 1,188 historical IDs and 304 reserved IDs. The two sets were disjoint. The incremental comparison also checked every CSV changed after 6694b52 through 6f25305. All integer training IDs in that increment belonged to 11200–11215.
