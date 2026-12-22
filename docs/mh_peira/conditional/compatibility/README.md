# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

## Review order

Read [the six-page report](report.pdf) and [the development protocol](PROTOCOL.md). The code extends 2537e8c on codex/mh-peira-svreg. Only the eight existing visual backbones were used. The original experiment allocated even seeds to physical GPU 0 and odd seeds to physical GPU 1, verified by per-process receipts. Four learners ran concurrently per card, with 13 update variants batched per learner. No model selection used the final natural or conflict outcomes. All panels remain research development data.

**Conclusion.** The controlled results support the capacity theorem. On PushT, conditioned CPA and its two primary competitors each recorded zero robust conflict successes. Scene CPA gained no natural successes against generic and lost three. The visual replication prerequisite failed. The study ended before new visual training, closed-loop evaluation, confirmation or Cube.

## Read the machine-readable evidence

| Artifacts | Interpretation |
|---|---|
| phase0/1, learn0/1, exact, contact0/1 CSVs | Analytic transfer, noisy linear regression, exhaustive scalar banks and nonlinear stochastic simulation. The exact and contact tests use separate simplified learners. |
| means.csv, seeds.csv, contrasts.csv | Fractions by method, seed and paired difference. Positive differences favor CPA for success and favor the reference for error. Intervals use 20,000 paired bootstrap draws. Only primary rows use the prespecified family. A zero-event bootstrap has no information about unseen positive outcomes. |
| labels.csv, screen.csv, repeat.json | Branch label quality, ordered conflict screening and deterministic repeatability. Fourfold weighting uses a training-only proxy. The simulation budget is identical across fitted arms. |
| ablation.csv | Counts comparing full scene CPA against removing its contextual block, permuting the block across scenes, a separately trained global map and the matched generic ranker. |
| fit_checks.csv and seed fit arrays | Monotone objective per step, block allocation, protected drift, precision differences, elapsed solver time and memory. Free is unprotected by design. |
| capacity.csv, oracle and primal CSVs | Individual, global and contextual support. Primal bounds exploit evaluation labels and serve only as mathematical witnesses. |
| joint CSVs, matching and cover JSON | Global and conditional shared upper bounds. Covers partition candidate scenes into mutually incompatible sets. The shared range in the report sums per-seed bounds. |
| Per-seed dev, natural, paired, conflict and factors arrays | Frozen raw scores, action-bank coefficients for capacity calculations and ablations. The last channel of each truth array y is the physical success indicator. |
| Per-seed probes and continuations.json | Displacement errors on 24 controlled paths per axis. In probe arrays the first entry removes the contextual term, then eight fixed training goals follow. B has a single entry. Earlier H and Slow probes were copied from the parent study. |
| GPU and replay JSON | Exact device assignment and float64 disagreements for all 104 residual fits. The only winner change is in the old global comparator on seed 7531. |

The controlled synthetic test and the frozen PushT experiment estimate different quantities. A goal-conditioned action improvement alone would not identify restored object representation. The original visual encoders had not satisfied the .10 selective-loss criterion. The random linear checks use nuisance rotations, synthetic bank comparisons cover one scalar free direction, and contact transfer changes several physical factors together. The contact ridge model has different feature capacity across arms. Only the protected construction has the equal-local-capacity theorem.

## Portable CPU verification

Work in a copy of the extracted bundle or checkout. Tested with Python 3.12.9, NumPy 2.2.6, SciPy 1.16.0, pandas 2.3.0 and Matplotlib 3.10.3. The replay writes derived results in place. To verify the starting bundle use the first command before regenerating any artifacts.

```bash
shasum -a 256 -c SHA256SUMS
bash experiments/cpa_compatibility/replay.sh
cd docs/mh_peira/conditional/compatibility
pdflatex -halt-on-error report.tex
pdflatex -halt-on-error report.tex
```

The included PyTorch weights under runs/compatibility are optional for CPU analysis. Raw datasets, visual backbones and historical decoder weights stay on the training server. Exact training requires the full committed SADL source and server assets.

## Server pipeline

Run `bash experiments/cpa_compatibility/reproduce.sh` from the full research checkout on the original host with the existing environment /root/envs/mh_peira_svreg and the assets under /root/workspaces/agent2_mh_peira_svreg/interaction_6c10218. Then run the CPU replay in the printed output directory. The wrapper creates a new directory, uses a fresh memory-backed cache and links prior development inputs. It was syntax checked. The individual stages ran during this study with overlapping workers. The wrapper schedules barriers for reproducibility. On the original host, PyTorch was 2.6.0+cu124. Raw paired simulation used eight CPU workers and natural start generation used three. The memory-backed cache is temporary. The ZIP preserves the fit parameters and numerical analysis independently of that cache.

Two early checks stopped failed synthetic runs. The zero free direction amplified machine precision in the normalization step. The corrected construction sets an exactly absent projected axis to zero. A singleton feature dimension in the contact design was removed before rerunning. Both final synthetic shards passed. One residual solver accuracy comparison crossed a near tie. The original float32 deployment remains the recorded policy. All timing, raw metrics and limitations apply to this development study only.
