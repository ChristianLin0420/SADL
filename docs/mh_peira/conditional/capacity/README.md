# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

## PushT development study of protected recovery

Start with [the six-page report](report.pdf) and [the development protocol](PROTOCOL.md). The parent revision is 67c2fa66c6d628c355b3b90e5d1d634cbc5f61ed. The archived cohort informed the radius choice. The four new visual runs provide a seed replication on shared development scenes. We kept confirmation and Cube closed.

The comparison asks whether a shared, bounded, fixed-width residual can exploit preprojection features while preserving 16 specified functions. No new encoder met the prescribed selective-loss criterion. This limits the experiment to testing protected decision recovery on paired scenes. It cannot establish recovery after observed lock-in. The ceiling is an upper bound for affine updates. Neither it nor the single-comparison optimum predicts the achievable test success of the neural policy.

## Portable replay

From the root of the extracted review or checkout, use Python 3.12.9, NumPy 2.2.6 and Matplotlib 3.10.3 for the analysis used here. The following commands overwrite derived tables and plots. Work on a copy to retain original file checksums.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for job in analyze verify detail power figures; do
    python experiments/cpa_capacity/$job.py
done
cd docs/mh_peira/conditional/capacity
pdflatex -interaction=nonstopmode -halt-on-error report.tex
pdflatex -interaction=nonstopmode -halt-on-error report.tex
```

TeX is needed only to typeset the report. The prose and headline tables are curated. Inspect the machine-readable results for exact numbers. The bootstrap resamples model seeds and scenes, retaining both poses per scene. The two cohorts reuse scenes and must stay separate. Individual comparisons are dependent.

| Files | What to check |
|---|---|
| phase and contact CSVs | Analytic thresholds, noise and contact controls. These use designed scores. |
| fresh and archive CSVs | Per-seed estimates, means, simultaneous intervals, sweeps and solver traces. The refit files describe a different decision architecture. |
| bounds.csv, attribution.csv, budget.csv | Individual feasibility, matching bound, realized shared capacity and threshold transitions. |
| *_witness.npz, *_factors.npz | Comparison indices, dual weights, incompatibility edges and projected update inputs for independent NumPy verification. |
| *_truth.npz, *_scores.npz, *_random.npz, *_refit.npz | Physical outcomes and per-command predictions. Natural uses the original 32 proposals. All poses in a block share commands. |
| screen.csv, labels.csv, support.csv, random.csv | Conflict enrichment, image-label agreement, proposal coverage and shifted controls. |
| *_replay.json, replay.csv | Independent server-side float64 reconstruction from features and weights. CPU analysis checks the recorded receipts. |
| *_train.json, *_gpu.json | Step logs, checkpoint hashes, peak memory and device assignment. A and B share a prefix. H and S independently continue B. |
| power.csv | Conditional planning simulation using assumed effects and pilot variance. This is not observed power. |

## Full GPU reproduction

Use the committed SADL checkout with the existing development assets on the training server. Run `bash experiments/cpa_capacity/reproduce.sh` at the checkout root. This wrapper creates an isolated directory under `/root/workspaces/agent2_mh_peira_svreg`, links the earlier assets and schedules four seed jobs across devices 0 and 1 with stage barriers. In the original run we overlapped extraction and scoring as checkpoints became available. The wrapper is a replay recipe. The individual stages ran during the original experiment. The complete wrapper has only been syntax checked.

The server uses `/root/envs/mh_peira_svreg` with PyTorch 2.6 and CUDA 12.4, the original PushT environment and simulator, the existing interaction, decision, margin and visual caches, and the memory-mapped training clips. Recreate missing caches from the earlier studies before attempting a full replay. Raw videos, the training environment and large backbone snapshots are separate from the portable bundle. The original server directory is `/root/workspaces/agent2_mh_peira_svreg/interaction_6c10218/runs/capacity`. The review ZIP includes the compact decoder and residual weights under heads.tar.gz.

## Corrections and limits

The initial pusher basis used repeated contexts and failed the rank assertion. Eight distinct contexts provided 16 independent readouts. All affected heads were rebuilt. A dimension check stopped an early nonlinear refit before training because development and training inputs had been combined. The corrected refit takes exactly the first 256 training contexts. The nonlinear refit changes supervision, architecture and which frames are adapted. Its improvement is shared by controls and cannot be attributed to CPA. The physics-only perturbation leaves the reset frames unchanged. It tests transfer with an unobserved dynamics change. Neither shifted performance nor the finite score perturbation radius guarantees arbitrary distributional robustness.
