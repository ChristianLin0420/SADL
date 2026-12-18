# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

Read [the manuscript](MANUSCRIPT.pdf), [frozen design](FROZEN.md), [decision](evidence/decision.json), [all method means](evidence/means.csv), [primary intervals](evidence/contract.csv) and [individual reliability failures](evidence/failures.csv). The candidate failed the joint claim. No visual training was authorized for this study.

## Evidence map

- Step 1 uses [path.csv](evidence/path.csv), [examples.csv](evidence/examples.csv) and localization.json. Earlier allocation checkpoints come from the parent repository. The matched branches hold simulator innovations fixed within a start.
- Steps 2 and 3 use curvature.csv, bias.csv, derivatives.csv, discovery.json, overlap.csv and modes.csv. The latter and the extra matrix gradient checks are explanatory analyses after the freeze. The discovery log records the decision to proceed. The receipt field bias_bound is a scale diagnostic, not a population bias certificate. Use the independent estimate in bias.csv.
- Step 4 uses pilot_scarce.csv and cal_scarce.csv. Only the Large pilot arm uses the selected .15 for RC. The pilot RC label uses .05. Calibration and confirmation use .15 for all rewarded methods. The 16 development and 32 calibration seeds contribute 208 and 320 additional continuations respectively.
- Step 5 uses confirm_CASE.csv and confirm_CASE_goals.csv.gz. The compressed files contain individual choice indices, physical regrets, arm costs, oracle distances, choice-bank hashes and probe scores. Group 0 denotes contact, 1 near and 2 far. In the zero-contact control the nominal radius for stratification is .35, and physical contact never occurs. The bank has 32 action sequences per goal. Raw receipts, model weights, training traces and audit scores live under evidence/raw. All five methods in secondary conditions and all 14 methods in scarce share their initial model within condition.
- Step 6 uses paired.csv, factorial.csv, matched.csv, banks.csv and reliability.csv. The paired and contract tables use RC minus the named method. Lower is better for regret, hit, free and armcost. The two-sided 90% interval endpoints for arm, geometry and free in contract.csv implement the specified one-sided 95% checks. All rows include failed seeds. The decision JSON has separate Boolean conditions. Means for time and memory apply to a vectorized batch, never multiply by the seed count.

## Reproduce from the repository root

Base commit bc0c525adb9eda9640829b571310a8e1faf30179 on codex/mh-peira-svreg. Use the study Python 3.10.12 environment with torch 2.6.0+cu124 and [recorded versions](evidence/versions.txt). Training and localization used physical GPU 0, NVIDIA L20Y. The analysis, checks and plotting can run on CPU. The audit reads immutable historical files. Generate new results in a separate directory.

~~~bash
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/src:$PWD"
D=docs/mh_peira/conditional/response
python -m pytest -q tests/test_response.py
python -m experiments.response.verify
python -m experiments.response.report
python -m experiments.response.figures
python -m experiments.response.theory
python -m experiments.response.derivatives
python -m experiments.response.interpret
~~~

With Pandoc and XeLaTeX installed, render the paper from its own folder.

~~~bash
(cd "$D" && pandoc MANUSCRIPT.md --from=markdown-implicit_figures --pdf-engine=xelatex -o MANUSCRIPT.pdf)
~~~

For independent training, use a fresh archive of the committed source. GNU sha256sum is required by the launcher. The portable review ZIP has the synthetic dependencies and previous models needed for the focused reproduction. Run the historical ledger audit in the full repository.

~~~bash
python -m experiments.response.ledger 256
ROOT="$PWD"
OUT=$(mktemp -d)
mkdir -p "$OUT/response/fixed" "$OUT/allocation"
git archive HEAD src/mh_peira_svreg experiments tests/test_response.py "$D" | tar -xf - -C "$OUT/response/fixed"
ln -s "$ROOT/docs/mh_peira/conditional/allocation/evidence/raw" "$OUT/allocation/raw"
cd "$OUT/response/fixed"
export PYTHONPATH="$PWD/src:$PWD"
python -m experiments.response.localize
python -m experiments.response.discovery
python -m experiments.response.run pilot scarce
python -m experiments.response.eval pilot scarce --root ..
python -m experiments.response.run cal scarce --eta .15
python -m experiments.response.eval cal scarce --root ..
bash experiments/response/confirm.sh
~~~

The runs write into the parent of fixed. The shell verifies the archived replay source before running seven conditions in parallel. The Clock step count uses measured elapsed time and can vary. For an exact update-count replay of this particular control, the archived value was 1,961. The original elapsed-time ratio did not achieve equal runtime. All primary arms were fixed at 450 continuation steps. The environment conditions reuse seed IDs, so there are 128 clusters. A new replication has its own hashes and should retain the historical manifest unchanged. To rebuild analyses on fresh outputs in this scratch copy only, use the following.

~~~bash
cp -R ../raw "$D/evidence/"
cp ../*.csv ../*.csv.gz ../localization.json ../discovery.json "$D/evidence/"
python -m experiments.response.report
python -m experiments.response.figures
~~~

## Audit trail and deviations

The frozen hashes were checked on the server before opening confirmation results. The local Git commit grouping was created afterwards. The release changes one console-only display line in eval.py and points confirm.sh to the corresponding replay hashes. The no-contact evaluation had completed both exports before attempting to print the nonexistent contact column. The rerun of that evaluation matched the original CSV and decompressed goal records byte for byte. See print.patch, eval_none.log and replay.log. Empty contact metrics remain undefined.

The first calibration launch encountered an incomplete source transfer during import. The corrected checkout was compared against the pushed base, and cal_fixed.log records the successful run. The development pilot was snapshotted before a delayed transfer finished. The original snapshot hashes and results are used here. The guard logs mark a stall when at least 5% of steps are fully rejected. Audit error on unguarded methods is descriptive. The primary results use final checkpoints without any changes in response to the test sets.

The primary +.10 object requirement, .020 regret target, margins, families, sample-size rule and mixture weights are in FROZEN.md and policy.json. The response reward is a single synthetic proposal under randomized commands. The theory and experiments do not establish a new visual result.
