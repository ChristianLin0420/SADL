# Independent Cube lower-target replay

[Manuscript](MANUSCRIPT.md) · [Protocol](FALLBACK_PROTOCOL.md) · [Paired records](evidence/independent_pairs.csv) · [Full summary](evidence/independent_summary.json) · [Raw file manifest](evidence/independent_files.csv)

We independently executed 11,520 policy episodes on GPU 0 with all 160 lower goals and 36 checkpoints from the original confirmation. Each outcome came from a new closed-loop simulation. Both policies used the original planner and fixed eight-task batches. This replication groups lower goals together, changing batch membership relative to the original mixed-direction evaluation. The router activated for zero lower goals. The same checkpoint and goal are paired under the two policies.

| Representation | Standard /1920 | Routed /1920 | Wins | Losses | First-hit discrepancies | Command discrepancies | One-sided lower 95% bound (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SVReg | 1037 | 1037 | 0 | 0 | 0 | 0 | +0.000 |
| Late H1 | 1158 | 1158 | 0 | 0 | 0 | 0 | +0.000 |
| Shuffled H1 | 1107 | 1107 | 0 | 0 | 0 | 0 | +0.000 |

Across 5,760 pairs, we observed 0 wins and 0 losses. All three one-sided crossed lower bounds cleared the predeclared −3 percentage point benchmark. The resampling draws whole goals and seed families. When all paired binary outcomes agree, resampling from those cells yields an interval of zero width. It summarizes the observed table. A separate conservative sensitivity analysis counts any goal with a harmful result for at least one evaluated checkpoint. There were 0/160 such goals. The exact upper limit is 1.85% given independent Bernoulli goal draws for this fixed collection of checkpoints and the paired execution protocol.

![Independent lower-target outcome and command comparisons](figures/fallback.png)

First-hit timing and executed commands agreed in every fresh pair. The largest position difference was 0.000 μm. Comparing the newly executed standard policy against archived standard trials, 272 of 5,760 command traces and 3 first-hit times differed. The fresh standard policy gained success on 2 pairs and lost success on 1. This comparison combines independent numerical execution with different task-pack membership.

| Encoder | Seed | Goal | Archived best distance (cm) | Replay best distance (cm) |
|---|---:|---:|---:|---:|
| SVReg | 4304 | 277 | 4.06534 | 3.98496 |
| Late H1 | 4307 | 381 | 3.93549 | 4.20780 |
| Shuffled H1 | 4303 | 413 | 4.41951 | 3.75046 |

## Recorded stage comparisons

In the preselected lower-only packs, the first traced run and the independent standard repeat differed at a recorded stage for 0/48 pairs. The first standard run and the independent matched-policy run differed at a recorded stage for 0/48 pairs. In a targeted follow-up, we used the original mixed-direction task packs containing the six historic fallback discrepancies at late-H1 seed 4300. Across the 20 lower goals in those packs, the corresponding counts were 0 and 0. The process records SHA-256 hashes of full tensors rather than rounding numerical comparisons. Trace capture synchronizes some GPU operations, so these controls characterize the traced executions. The historic traces did not record every intermediate tensor.

The mixed-pack controls did not reproduce the original fallback divergence at any recorded stage. The source of the original command differences remains unresolved.

[Lower-only receipt](evidence/trace_receipt.json) · [Mixed-pack receipt](evidence/mixed_trace_receipt.json)

## Status of the original registration

The original coupled comparison had six command differences in 170 independently rerun fallback episodes, even though recorded first-hit behavior agreed. The bitwise condition failed. The follow-up measures outcome reliability under a repeated execution protocol on the same goal population and does not revise the original decision. The shared lift effect and the unsuccessful H1 interaction test retain their original uncertainty estimates.

The fresh main trials evaluated 105,830,400 live-task candidate scores. They took 113.3 summed worker minutes, with overlap on GPU 0. CUDA UUID was `GPU-3a4cdf66-9523-d76b-aa55-817e4655cc7d` and EGL used physical ordinal zero. [GPU and source receipts](evidence/RUN_RECEIPT.md).
