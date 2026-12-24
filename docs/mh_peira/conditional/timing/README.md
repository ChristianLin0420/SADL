# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

## PushT timing study • December 22, 2026

Start with [the full report](review.pdf) or [the five-page proof appendix](proofs.pdf). The original frozen [design](plan.tex) and [protocol with operational amendments](PROTOCOL.md) remain separate from the results. The user later authorized both GPUs. No Cube experiment ran.

**Decision** — Hold Cube. On the 512 fresh starts, early CPA scored 58.40% versus 59.77% late and 59.20% for common H1. The early-minus-late simultaneous 95% interval was −4.85 to +2.11 percentage points. The study was designated estimation-only before evaluation. The three-point target, attribution, object-recovery and preservation criteria were unmet. The timing theorem requires a condition on the direction and accumulated strength of the effective drive. A fixed calibrated mask failed to sustain its proxy conditions as features evolved.

## Evidence map

| Files | Contents |
|---|---|
| [summary](summary.csv), [seeds](seeds.csv), [paired counts](pairs.csv) | Per-rule outcomes of 10 matched seeds, fresh, replication and displacement subgroups. Success is a fraction. |
| [contrasts](contrasts.csv), [leave-one-out](paired_seeds.csv) | Fifteen frozen comparisons. CL means CE minus CL, HC means CE minus HC. Positive favors early CPA. Rotation and agent use reference error minus CE error. Interactions subtract the matching early-minus-late control. |
| [curves](curves.csv), [pulses](pulses.csv), [dose](dose.csv), [masks](masks.csv), [audit](audit.csv) | Response and geometry per checkpoint, short interventions, 64-update loss summaries, initial mask properties, and full-step integrity and dose audit. H is the encoder, Z the projection. Peak memory is the running worker maximum. Zero spread implies missing normalized sensitivity. |
| [head calibration](heads.csv), [ranking](ranking.csv), [sensitivity](sensitivity.csv), [by device](by_device.csv) | Threshold 2 means complete fallback. The counterfactual comparison has 24 matched pairs. Within-start ranking uses only moving candidates with both labels available. |
| [decisions](choices.npz), [physical outcomes](endpoints.npz), [case metadata](cases.json), [case trajectories](cases.npz) | Selected actions and true outcomes for replay, plus two exact paired examples. First 512 tasks are fresh. Last 256 are archival replication. |
| [power](power.json), [math checks](theory.json), [pilot](pilot.json), [full gradient check](check.json) | Historical variance planning, numerical checks, development seeds 7310 and 7311, and matched gradient checks. |
| [checksums](remote.sha256), [replay log](replay.txt), [full diagnostics](details.txt) | Server hashes cover raw and portable files. The CPU verifier checks portable input and source hashes, then reconstructs and compares 11 tables. |

Every 74xx arm JSON contains the endpoint hashes, per-path errors, feature displacement profiles and loss summaries. The corresponding head JSON contains the calibration trials, losses and hashes. The archive stores each complete log separately on the server and in the accompanying training log tar. The 90 encoder weights, full head outputs, raw frames, action banks and HDF5 dataset remain on the server. The portable package supports decision replay and analysis, without retraining.

## Portable replay

Run from the repository or extracted package root. The tested local interpreter used Python 3.12.9, NumPy 2.2.6, SciPy 1.16.0, pandas 2.3.0, Matplotlib 3.10.3 and TeX Live 2022. Verification does not require CUDA, PyTorch or a simulator.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.cpa_timing.verify
python -m experiments.cpa_timing.plots
python -m experiments.cpa_timing.supplement
python -m experiments.cpa_timing.measure_summary
python -m experiments.cpa_timing.proof
cd docs/mh_peira/conditional/timing
pdflatex -halt-on-error proofs.tex
pdflatex -halt-on-error review.tex
```

To re-create the portable tables in place use `python -m experiments.cpa_timing.analysis`. The analysis assumes the frozen episode order, all arms and both device receipts. The verifier writes temporary copies only. The choices array is indexed by method/rule, seed, task. Each physical outcome row contains seven state coordinates followed by pusher travel, contact and success. Candidate indices 0–31 define the directed bank. Indices 32–63 are the diagnostic donor bank.

## Remote execution record

SADL base `91ea5cc2455e229d816ac517ac365d9c7bfe62f1` plus the timing package on `codex/mh-peira-svreg`. The isolated run directory is `/root/workspaces/agent2_mh_peira_svreg/timing_91ea5cc`. The environment is `/root/envs/mh_peira_svreg` with Python 3.10.12, torch 2.6.0+cu124, NumPy 2.2.6, SciPy 1.15.3, pandas 2.3.3, Matplotlib 3.10.8, h5py 3.16.0 and stable-worldmodel 0.1.0.

For an independent rerun, use a fresh full branch checkout with a new empty timing evidence directory containing the design and protocol. Preserve the completed run. Link the immutable inputs from the same workspace. The server's HDF5 path and episode metadata must match. These commands assume the original two UUIDs. The original study started GPU 1 during seed 7401. The reproduction splits work from the outset. The two workers independently check the common validation cache.

```bash
W=/root/workspaces/agent2_mh_peira_svreg
mkdir -p runs
ln -s "$W/repo_sadl/runs/gate2a" runs/gate2a
ln -s "$W/visual_2b40eea/runs/visual" runs/visual
ln -s "$W/decision_5cbb07e/runs/decision" runs/decision
# Use the full prior decision evidence directory from the server in the fresh checkout.
D=docs/mh_peira/conditional
mkdir -p "$D/decision/evidence"
cp -a "$W/decision_5cbb07e/$D/decision/evidence/." "$D/decision/evidence/"
export PATH=/root/envs/mh_peira_svreg/bin:$PATH PYTHONPATH="$PWD/src:$PWD"
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy WANDB_MODE=disabled INTACT_SKIP_UNUSED_PATCH_MEAN=1 HF_HUB_OFFLINE=1
python -m experiments.cpa_timing.theory > "$D/timing/theory.json"
python -m experiments.cpa_timing.power
python -m experiments.cpa_timing.bank
python -m experiments.cpa_timing.paired
python -m experiments.cpa_timing.pilot
bash experiments/cpa_timing/run.sh > timing.log 2>&1 &
first=$!
until test -s "$D/timing/train_gpu.json"; do kill -0 "$first" || exit 1; sleep 5; done
bash experiments/cpa_timing/second.sh > second.log 2>&1
wait "$first"
python -m experiments.cpa_timing.audit
```

The primary worker runs full-gradient checks, training, then scoring and analysis. It waits for GPU 1 receipts for seeds 7406–7409. The same training module can resume a crash from its own state. A rerun in a different directory regenerates the absolute generator path in the bank manifest. The compressed files may have new header timestamps. Reproduction should compare the arrays and paired metrics along with the recorded environment.
