# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

This package studies one intervention on a frozen encoder. Begin with `docs/mh_peira/conditional/predictive/report.pdf`. The frozen rule in `PROTOCOL.md` declined the visual continuation. No Cube data are used.

## CPU review from the unpacked archive or the full repository

Use Python 3.12, NumPy 2.2.6, pandas 2.3.0 and Matplotlib 3.10.3 as in the review environment. Run from the root, in a copy if retaining exact original bytes matters. The scripts write derived files in place. Leave Python assertions on. There is no PyTorch or simulator dependency in this block.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for job in verify analyze audit figures cases; do
  python -m experiments.cpa_predictive."$job"
done
cd docs/mh_peira/conditional/predictive
cat decision.json
pdflatex -halt-on-error -interaction=nonstopmode report.tex
```

The zip includes action and outcome panels under the sibling compatibility directory. The optional independent CPU command reconstruction additionally requires the separate cache. From the root, set CACHE to the path of backup/runs/cpa_predictive and run

```bash
(cd "$CACHE" && shasum -a 256 -c SHA256SUMS)
python -m experiments.cpa_predictive.commands "$CACHE"
python -m experiments.cpa_predictive.audit
```

The 399 hashed cache entries include 160 embedding and hidden-input shards, 160 projected feature arrays, 64 exact-batch arrays, 14 intervention blocks and the fresh panel. The accompanying backup also contains earlier compatibility panels and readout inputs. Store the checkpoint backup separately. This is a derivative cache. It does not contain the original full image dataset.

## Regeneration on the original server

Requires the complete SADL branch, its previous stages and the original data. Baseline b761d12. Use the existing Python environment /root/envs/mh_peira_svreg with PyTorch 2.6.0+cu124. The launcher sets one CUDA mask per subprocess. The existing verification routine asserts the two server-specific GPU UUIDs. Checkpoint hashes are in cache_SEED_LANE.json. The replay depends on the prior encoder_dynamics/score files, compatibility scenes, decision and cross frames, encoder design, sweeps and visual data. Use a new working copy with the previous runs restored and an empty runs/cpa_predictive. The scripts reuse existing caches. A different server needs its physical assignment checked first.

```bash
set -e
p=experiments/cpa_predictive
r=runs/cpa_predictive
mkdir -p "$r" docs/mh_peira/conditional/predictive
bash "$p/run.sh" 0 intervene >"$r/intervene.log" 2>&1 & sim=$!
bash "$p/cache.sh" & cache=$!
bash "$p/wave.sh" synthetic & synthetic=$!
wait "$cache"
wait "$sim"
bash "$p/fresh.sh"
wait "$synthetic"
bash "$p/wave.sh" features
bash "$p/wave.sh" exchange
bash "$p/wave.sh" decisions & decisions=$!
bash "$p/wave.sh" independent
bash "$p/wave.sh" decompose
wait "$decisions"
bash "$p/wave.sh" fold
python -m experiments.cpa_predictive.commands "$r"
```

Follow with the CPU block. This replay order places explicit dependencies between waves. In the actual run the simulator and independent jobs overlapped. Cache uses four workers per physical GPU and two models per worker. Each other wave uses two workers per physical GPU. 7540 and 7542 ran on device 0, 7541 and 7543 on device 1. The simulator uses eight CPU workers. The 40 receipts identify final stage assignments. The archive manifest describes the original cache. Regeneration may produce different file digests due to archive metadata, platform numerics or ordering. Never use a regenerated manifest to verify the original cache.

## Reading the evidence

* geometry and brackets test the exact construction and bounds. controls contains independent algebraic examples. The empirical visual optimizer uses two-block symmetrized products with design-split geometry. The bound applies to the matrices supplied to the solver.
* synthetic7540 through synthetic7543 are compute shards of the 20 synthetic seeds. synthetic_all averages by width. synthetic_paired gives contrasts against H1 and controlled_contrasts compares forced joint to each other arm. The stored margin and dual in each cell belong to the joint proposal. joint_policy keeps H1 when the predicted margin is negative.
* feasibility is the four-stage, four-seed record. The four rows for phase 101 alone define the decision. intervals contains pointwise intervals. The lower column of feasibility uses the one-sided adjusted quantile. risk and check arrays hold root-level statistics. old8 uses eight singular command contrasts fitted to the bank. rich conditions on 64 coordinates. expanded uses the whole candidate span. The comparison pre uses the 192-dimensional CLS, separate from the 2048-dimensional final hidden layer.
* decomposition is the exact difference from the retained predictor. conditional_optimum is a cross-bank estimate at fixed base, subject to sampling error. commands reconstructs the primary difference as a sum by template and horizon. It uses the fact that subtracting any common linear combination of retained regressors leaves both OLS residuals unchanged.
* compiled files store final layer parameters and full-precision rerun scores. Fitting geometry uses half-precision stored hidden inputs. This approximation is checked in fold.csv. Initially the cache batch differed from the prior evaluation, changing some near ties. The final replay uses the same batching as the original. Decisions for all original panels reproduced exactly.
* downstream rows with head actual are the compiled scores for interventions and original refitted scores for unchanged. refit uses cached swaps. incumbent, acquired and reverse are frozen-head diagnostics. Paths report normalized shift error over 24 sweeps with 41 samples. decision_means pools seeds equally. Wins, losses and indices per changed root are in switches. Paired rows include both poses so count joint changes once per seed and root.
* Values labeled success on paired and conflict panels average the individual poses. The joint endpoint requires both to succeed. Regret on visual panels is binary proposal coverage less pose success. Synthetic regret uses squared goal distance. These quantities have different units.
* Development comparisons are exploratory. Only the fresh interaction test has the frozen release rule. No performance estimate here measures post-continuation recovery, visual robustness to shifted cameras, logged support, a closed-loop improvement or Cube transfer.
