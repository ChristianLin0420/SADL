# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

[14-page report](MANUSCRIPT.pdf) · [Mechanism protocol](DESIGN.md) · [Calibration protocol](CALIBRATION.md) · [Outcome](evidence/decision.json) · [Figures](figures) · [Paired intervals](evidence/paired.csv)

The screen failed at the feasible update comparison. The frozen action audit proceeded independently. The manuscript covers all six decisions, including the branches that stayed closed. This study extends SADL branch codex/mh-peira-svreg at 71495d08715b6786e34d1e8ee58faba5f5ce8403. The ZIP includes the required archived inputs. Commands start at the project root.

## Verify the untouched copy

~~~bash
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH="$PWD/src:$PWD"
D=docs/mh_peira/conditional/selective
E="$D/evidence"
python -S -m experiments.selective.verify
python -m pytest -q --rootdir="$PWD" --confcutdir="$PWD" --import-mode=importlib tests/test_action_cost.py tests/test_response.py tests/test_shared_target.py tests/test_selective.py
~~~

Verification uses the Python standard library. It checks the release, original server files, decision, 16 paired update differences and 18,432 physical action records in 48 matched seed-panel groups. SHA256SUMS covers the study code, tests, protocols, report, figures and evidence. The server digest in evidence is relative to that directory. Use Python 3.10.12, torch 2.6.0+cu124 and the packages recorded in [versions](../response/evidence/versions.txt) for the GPU experiments. The original run used the existing remote research environment and the isolated runs/sel1218/code directory. Use an available NVIDIA GPU 0 only. UUID and mask are checked before the scoring runs.

## Reproduce in a disposable copy

These commands overwrite derived tables, weights and figures. Verify the release before running. Compression metadata, GPU timings, floating point and PDF output can differ. The ledger was run against the full historical tree at the base revision. Only the relevant earlier artifacts are in the portable ZIP. To repeat the complete ledger on the full checkout, run python -m experiments.selective.ledger 256. It checks recorded IDs and documented ranges.

~~~bash
# Use the exports and D and E variables from above.
mkdir -p "$E"
python -m experiments.selective.screen
python -m experiments.selective.theory
python -m experiments.selective.capacity
# This path requires the failed screen. Keep all world models frozen.
python -m experiments.selective.logged
python -m experiments.selective.selection
python -m experiments.selective.physical
python -m experiments.selective.bridge
python -m experiments.selective.precision
python -m experiments.selective.report
python -m experiments.selective.figures
(cd "$D" && pandoc MANUSCRIPT.md --from=markdown-implicit_figures --pdf-engine=xelatex -o MANUSCRIPT.pdf)
~~~

CPU-only analysis of the saved observations can run screen, theory, capacity, bridge, report and figures, skipping GPU modules. For an additional CPU physical replay use python -m experiments.selective.physical cpu in a separate copy. It changes the device record. The report source is manually authored.

## Evidence index

* blocks, updates and gate give the paired launch test. theory, capacity, matched, history and diagnostics contain the exact example, bound, common-step controls, archived checks and uncertainty. The raw filter values in inactive stress conditions are evaluation diagnostics. All scarce filters activated. No selective encoder training entry point was used or needed.
* logged and log_summary hold split estimates and effective counts. calibrators contains the coefficients, uncertainty bins, randomized indices, outcomes and selected predictions by model and seed. tuning and threshold use only the tune split. The chosen policy is the string 0.0 and retains the baseline on ties. Only ensemble ignores ties. precision repeats scoring with equal precision for every candidate.
* policy, panel_means, paired and panel_intervals give per-seed outcomes and aggregate statistics. choices.csv.gz has the chosen rule, default and mirror indices. The bank hash covers starts, commands, goals and realized states. Recreate candidate banks from seed and panel offsets 67, 131 and 133. Columns gain and loss count success flips. The table of panel means averages those counts over seeds. The decision file sums them. Movement is arm displacement. Tail is the mean of the five largest cost changes per seed. The seven-contrast family and the broader descriptive family have separate intervals.
* bridge fixes logged actions and changes the measurement, using the simulator after the decision. ranks, size and examples support the selection and path figures. time uses batched synchronized scoring. Device records cover fitting, physical scoring and the precision check. The tests log covers all four targeted suites.
* The historical CS comparison uses rank/evidence/scarce_11200_dev.csv under the same parent directory. Archive-only outcomes are labeled throughout. No new calibration seed cohort, training comparison, donor assignment or visual evaluation took place.
