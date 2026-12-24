# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

[PushT interaction study and proofs](interaction/report.pdf) · [Development results and replication](interaction/README.md)

[Manuscript PDF](MANUSCRIPT.pdf) · [Markdown](MANUSCRIPT.md) · [Protocol and dated study sequence](PROTOCOL.md) · [Decision](evidence/decision.json)

**Decision.** CPA displaces an incumbent under scarcity. The arm-preservation requirement failed. Do not promote the short adaptation to a full training result. The 68-donor replay shows successful recovery under H1, CPA and shuffled history. It cannot identify an extra benefit of conditioning. No independent visual recovery or superior control claim follows.

## Evidence index

| Question | Data | Figure |
|---|---|---|
| Does history change stability? | [Grid](evidence/map.csv), [empirical checks](evidence/empirical.csv) | [Stability](figures/stability.pdf) |
| What happens when three coordinates are occupied? | [Raw](evidence/confirm/scarce.csv), [bound](evidence/capacity.csv), [dose](evidence/dose.csv) | [Capacity](figures/capacity.pdf) |
| Where does the method fail? | [Means](evidence/contact_means.csv), [paired effects](evidence/contact_effects.csv) | [Boundary conditions](figures/boundaries.pdf) |
| Does information recover? | [Paired restarts](evidence/donors.csv), [raw curves](evidence/restart) | [Restart and isolated motion](figures/checks.pdf) |
| Does readable state survive prediction? | [Readouts](evidence/visual_scores.csv), [motion](evidence/motion.csv) | [Visual](figures/visual.pdf) |
| Does it help planning? | [Ranking](evidence/ranking.csv), [trials](evidence/trials.csv), [intervals](evidence/control_effects.csv), [trajectories](evidence/control) | [Control](figures/control.pdf) |
| When did CPA change a decision? | [Top choices](evidence/choices.csv), [paired outcomes and interactions](evidence/interactions.csv) | [Per-goal comparisons](figures/pairing.pdf) |

In interactions.csv the paired counts refer to routed trials. The delta and interval columns give the routed CPA advantage minus the standard CPA advantage in percentage points. The routing and ranking experiments use different goal sets.

The frozen decision's joint field checks for a nondecrease. Both treatments have zero joint successes at k=3. True in this field conveys no improvement. All conditions were required to scale training. No new end-to-end training, external competitor retraining, Reacher, TwoRoom or robot validation was undertaken.

## Reproduce the evidence

Run from the SADL checkout. Set PYTHONPATH before training. CPU analysis uses NumPy, pandas, Matplotlib, SciPy and PyTorch. The archived evidence is sufficient to regenerate the tables and figures, without model weights. The analysis re-creates the test labels for the capacity bound with the original generator and recorded training-calibrated radii. PDF production uses Pandoc and XeLaTeX.

```bash
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
out=docs/mh_peira/conditional/evidence
python -m experiments.conditional.rotation
python -m experiments.conditional.phase "$out"
python -m experiments.conditional.analyze
python -m experiments.conditional.figures
python -m pytest -q -m 'not gpu' tests/test_conditional.py tests/test_mh_peira_svreg.py tests/test_cube.py tests/test_final_gate.py
(cd docs/mh_peira/conditional && pandoc MANUSCRIPT.md --from=markdown-implicit_figures --pdf-engine=xelatex -o MANUSCRIPT.pdf)
```

For a fresh run use a clean output tree. The contact runner skips completed cells. The visual diagnostic also skips existing records. Keep all original frozen trials separate. Use the same remote environment as the Cube study, including MuJoCo, hdf5plugin, the verified image cache and the upstream SADL assets. Checkpoints, datasets and the earlier lookup library remain server-side. The reference commands assume this branch is installed in the server checkout. In this run source files were staged separately under runs/cpa/source and inherited data were read from the project checkout.

```bash
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 INTACT_SKIP_UNUSED_PATCH_MEAN=1 SDL_VIDEODRIVER=dummy
python -m experiments.conditional.contact pilot runs/cpa/pilot
python -m experiments.conditional.contact confirm runs/cpa/confirm --cases scarce joint limited easy rare frequent short background object standard
python -m experiments.conditional.contact confirm runs/cpa/replication --cpu
python -m experiments.conditional.dose
python -m experiments.conditional.restart
python -m experiments.conditional.visual cube 4300 4301 4302
python -m experiments.conditional.visual pusht 4200 4201 4202
python -m experiments.conditional.visual cube 4300 4301 4302 --audit
python -m experiments.conditional.visual pusht 4200 4201 4202 --audit
for seed in 4300 4301 4302; do python -m experiments.conditional.downstream "$seed"; done
```

For reanalysis, copy the 12 CPU files to evidence/confirm, the ten complete GPU cases to evidence/device/confirm and the pilot, restart, visual (except model weights) and control directories to evidence. Keep the newly generated dose table. The raw downstream archives include trajectories, contacts, commands and first-hit timing. The ranking table stores choices and regret summaries. The original action bank and the learned weights are necessary to score new candidates. Prior assets are described in the [parent supplement](../paper/SUPPLEMENT.md).

## Execution record and exceptions

- Local base 8343229435b42b0fa54bbc1bccc5dd028410d12d. Acceleration used physical GPU 0 exclusively, UUID GPU-3a4cdf66-9523-d76b-aa55-817e4655cc7d. EGL ordinal 0 was checked for control. The historical GPU 1 test is excluded. See [remote tests](evidence/remote_tests.log) and [CPU tests](evidence/tests.log).
- During remote confirmation SSH disconnected. Ten complete GPU cells were recovered. Two unfinished files, medium and scalar, were excluded from device comparison. All 12 cells were independently run on CPU and the complete CPU series is used throughout. In 4,000 shared checkpoint rows all joint flags agreed, maximum absolute object R² difference was 0.000045 and five-step R² difference 0.00660. Partial files were never pooled.
- The initial staged test run and first restart launcher found the old checkout first on the Python path. Correcting import precedence resolved this. An initial Cube sampling check rejected a nonfinite terminal placeholder before optimization. The corrected sampler requires all 50 action slots to be finite and excludes the last slot in Cube. The local machine lacked h5py in the test interpreter, so Cube tests ran remotely.
- Control trials are fresh relative to the two archived planning banks but still belong to the validation partition. The visual diagnostic has three parent families per environment. The crossed intervals with three parents are exploratory. All follow-ups remain separate. No headline result uses a pooled sample count across studies.
- Remote environment used Python 3.10.12, PyTorch 2.6.0+cu124, NumPy 2.2.6, SciPy 1.15.3, h5py 3.16.0, hdf5plugin 6.0.0 and MuJoCo 3.8.1. Local replication and analysis used Python 3.12.9, PyTorch 2.11.0, NumPy 2.2.6, SciPy 1.16.0, pandas 2.3.0 and Matplotlib 3.10.3.
- All 24 motion audit reruns matched the archived stage scores exactly. The motion archive matched its remote SHA-256 on transfer. The 1,152 per-path summaries in motion.csv and the 1,152 independent control trial records in trials.csv concern separate experiments.
- Final verification passed 43 local tests and 50 remote tests. The local command omitted tests/test_cube.py. In the staged remote checkout we ran from the repository root, appended runs/cpa/source/experiments to the experiments package search path and passed pytest the override `-o 'pythonpath=runs/cpa/source/src src .'` to give the staged loss precedence over the base checkout. In an integrated checkout the ordinary test command above is sufficient.
