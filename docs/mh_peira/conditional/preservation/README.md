# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

[Manuscript, 12 pages](MANUSCRIPT.pdf) · [Editable version](MANUSCRIPT.md) · [Frozen contract](FROZEN.md) · [Decision](evidence/decision.json) · [Visual evaluation plan](VISUAL_PROTOCOL.md)

**Pre-visual decision.** The protected objective gained .046 object R² over H1 while meeting the mean arm margin. It improved five-step prediction and cleared the five planned comparisons. The gain missed the .10 practical threshold. It did not establish a recovery speed advantage, and its realized preservation error frequently exceeded the budget. No visual models were trained. No benchmark, including the additional generalization tasks, is presented as new visual evidence.

## Evidence map

| Study | Original observations and derived quantities | Visualization |
|---|---|---|
| Stability and capacity | [Scalar calculation](evidence/scalar.log), [bounds](evidence/bounds.csv), [per-seed](evidence/seed_bounds.csv) | [Theory](figures/theory.pdf) |
| Factorial comparison | [Means](evidence/means.csv), [paired effects](evidence/effects.csv), [individual endpoints](evidence/endpoints.csv) | [Allocation](figures/allocation.pdf) |
| Constraint and robustness | [Independent data](evidence/independent.csv), [influence and summed readout](evidence/sensitivity.csv) | [Diagnostics](figures/audit.pdf) |
| Recovery | [Fresh bank](evidence/fresh/BANK_FROZEN.json), [all learning curves](evidence/curves.csv), [raw arrays and records](evidence/raw) | [Recovery](figures/recovery.pdf) |
| Downstream preparation | [Historical adapter check](evidence/historical_dry_run.csv), [original evaluation](../README.md) | [Earlier, unprotected decisions](../figures/pairing.pdf) |

The archive contains 1,936 method-by-seed records and 12,800 checkpoints of diagnostic values. Counts are 88 pilot continuations, 480 primary width-three continuations, 720 capacity and nuisance controls and 648 recovery continuations. These share starts and should not be counted as independent observations. The 200 fresh donor candidates are separate. The 480 saved primary encoders were re-evaluated on 256 independent trajectories each. These are the same training seeds. The 20-seed feasibility study uses the previous study's calibration radii and separate simulation streams.

### Table conventions

- KeepCPA and KeepH1 denote protected alignment. KeepShuffle uses intact teacher selection and shifted alignment histories. Shuffle has no constraint. Random and All protect a random matched rank and the full canonical basis respectively. ExtraH1 uses clock-based extra updates. SV, MH and Slow are continuations following the common H1 warm start except for the separate donor experiments, whose warm start is SVReg.
- All effects are protected CPA minus the indicated reference. Interaction subtracts CPA minus H1 from protected CPA minus protected H1. The lo99 and hi99 columns give two-sided 99% paired intervals. Only the five prespecified primary object contrasts use those simultaneous intervals. The lower column is the one-sided 95% lower endpoint. The wins column counts positive differences, including when lower is preferable.
- Curves record validation on donor and pilot trials, test probes on the other synthetic comparisons. They are descriptive. The last test update was fixed before confirmation. Deficit is the time-normalized area under the joint deficit on validation. A missing confirmation step denotes censoring. Data from fresh and archive restarts remain separate. The zero in violation for unprotected arms is a placeholder because there is no dual update. Heldout and final_train store the observed spectral residual on the respective fold, even for inactive controls. Certificate uses the actual held-out residual. The rank column is effective rank, cca_rank is the selected teacher rank. Runtime and peak allocation refer to a whole vectorized batch of replicas and are repeated per row.
- The test threshold was .70 on both arm and object readouts. The separate .03 tolerance is the spectral teacher reconstruction error. It is distinct from the .05 arm noninferiority margin. Recovery means two consecutive validation successes. Final test readability is reported separately.

## Replay from the checkout

Base 97b1648. The [implementation](../../../../src/mh_peira_svreg/preservation.py), [nonlinear feature interface](../../../../src/mh_peira_svreg/feature_preservation.py), [runner](../../../../experiments/preservation/study.py) and [checks](../../../../tests/test_preservation.py) use the existing SADL synthetic environment. The following reanalysis needs only the checkout including its original historical evidence. It rewrites the derived tables and plots. Run from the repository root.

~~~bash
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/src:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
d=docs/mh_peira/conditional/preservation
sha256sum -c "$d/evidence/frozen.sha256"
python -m experiments.preservation.independent
python -m experiments.preservation.verify
python -m experiments.preservation.scalar
python -m experiments.preservation.feasibility
python -m experiments.preservation.downstream
python -m experiments.preservation.figures
python -m pytest -q -m 'not gpu' tests/test_preservation.py tests/test_preservation_report.py tests/test_conditional.py tests/test_mh_peira_svreg.py tests/test_final_gate.py
(cd "$d" && pandoc MANUSCRIPT.md --from=markdown-implicit_figures --pdf-engine=xelatex -o MANUSCRIPT.pdf)
~~~

Use a distinct output tree for fresh training. The archived intervention requires the existing 400-candidate checkpoint bank and its data on the research server. The independent donor bank can be created without those assets. Never load untrusted model or pickle files.

~~~bash
out=runs/preservation_replication
python -u -m experiments.preservation.bank "$out/fresh"
python -u -m experiments.preservation.study pilot "$out/raw/pilot"
bash experiments/preservation/run.sh "$out" runs/mh_final_gate
~~~

For the frozen replication keep epsilon at .03 even if pilot measurements differ. Use an isolated checkout for reanalysis of a rerun, supplying its raw directory and matching fresh bank in place of the archived copies. Keep source hashes with the run. The additional H1 step count is determined by measured speed and may vary. It was 837 here. Seeds are batched in the exact recorded order. The updated donor reader accepts an independently frozen variable-size bank and retains the old default requirement of 68 donors.

## Verification and exceptions

All accelerated runs used logical 0 on physical GPU 0, NVIDIA L20Y, UUID GPU-3a4cdf66-9523-d76b-aa55-817e4655cc7d. Each run records its own device, seed order and initial state digest. Server Python 3.10.12, Torch 2.6.0+cu124. CPU reanalysis used Python 3.12.9, Torch 2.11.0, NumPy 2.2.6, pandas 2.3.0 and Matplotlib 3.10.3. The local checkout was authoritative. Sources were staged separately in the remote repository under runs/protect/source. The server's existing branch and earlier evidence were left untouched. The fresh and archived runs kept their own Adam states. The archive's original cohort files and fresh candidate checkpoints remain server-side.

- [Remote tests](evidence/checked.log) passed 51, [CPU tests](evidence/local_tests.log) passed 50. Both omit the historical physical GPU 1 test. The remote suite adds a CUDA parametrization. Tests compare explicit feature-level values and gradients with sufficient statistics, finite differences, duplicated scores, collapsed inputs, rank boundaries, dual restart, missing trials and feasibility.
- The first pilot stopped during held-out shape validation before writing a score. The corrected path accepts both flattened and episode-shaped inputs. A fresh restart generated the full pilot used for selection. Two legacy tests failed in an initial staging attempt because the old report script was absent. After including it, all selected tests passed. The original failure log is retained as tests.log.
- The [hash list](evidence/frozen.sha256) records the contract and core training source before confirmation. The standalone feature API was added after the frozen training implementation. All hashed sources match. The remote results archive and its local transfer shared SHA-256 3c9b1c85aa16dc3b4a44f9a7eaaaf6d4cd39e9d1065316991900c30c9d444d3d. Every archived aligned encoder and metric record matched its protected counterpart in both recovery banks.
- The nonlinear interface has synthetic equivalence tests only. The historical Cube adapter check reads saved records. It performs no visual training, physical execution or new evaluation of protected CPA. New full-model comparisons, Reacher, TwoRoom and the proposed fresh replay check remain conditional on review.
