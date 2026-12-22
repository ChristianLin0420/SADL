# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

[Full report and proofs](report.pdf) · [Reproduction](REPRODUCE.md) · [Frozen settings](FREEZE.md) · [Plan](PLAN.md) · [Research context](RELATED_NEXT.md)

**Hold Cube.** The four PushT seeds acquired orientation. None crossed the prespecified selective-loss threshold. This run measures retention and decision use. There is no post-loss recovery estimate. The proposed interaction weighting failed the primary performance screen. The original improvement under the world model's own rollout score disappeared when a rendering mismatch was corrected.

| Natural-start decision | H1 | Ordinary differences | Weighted interaction | Weighted minus ordinary, paired 95% interval |
|---|---:|---:|---:|---:|
| Original refitted head | 52.54% | 54.10% | 51.76% | −2.34 pp [−7.81, +3.32] |
| Corrected refitted head | 52.54% | 55.08% | 54.10% | −0.98 pp [−7.03, +5.66] |
| Original native rollout | 24.22% | 25.39% | 32.03% | +6.64 pp [−0.20, +13.28] |
| Corrected native rollout | 24.22% | 28.32% | 27.93% | −0.39 pp [−7.62, +6.64] |

The same H1 reference applies to both rows of each decision rule. H1 never saw the matched auxiliary images. The rendering repeat reused the same four seeds, ordinary batches, commands, target labels and natural evaluation starts. The intervals are pointwise, with paired resampling over scenes and seeds. The [contrast file](contrasts.csv) includes a simultaneous development screen. Four training seeds give limited precision. These data cannot establish equivalence.

![Matched decisions and uncertainty](decisions.png)

## What we learned

- **Retention.** Error rose from 0.315 to 0.366 during competition and fell to 0.326 with H1 alone. Each seed's increase was below 0.10. Under corrected inputs the weighted model had rotation error 0.505 versus 0.453 for ordinary alignment. [Acquisition criteria](acquisition.csv) and [visual probes](probes_seed.csv) include the individual seeds.
- **Interaction prediction.** About 22.7% of standardized action energy varied across poses in training. An unrestricted rank-eight fit on each scene could capture nearly all that interaction. The learned weighted head's mixed MSE was 0.1183, above the zero-interaction reference of 0.1137. Decomposition at the learned command basis locates about 0.044 outside the span and 0.074 in coefficient error inside it. This latter term includes perception, prediction and optimization. [Theory figure](mechanism.png), [rank oracle](rank.csv) and [per-seed decomposition](auxiliary_seed.csv) give the evidence.
- **Physical decision use.** Only five rotation and eleven translation pairs strictly required different commands to succeed on both poses. Across these scenes neither corrected arm solved both poses on any seed. [Examples](examples.png), [paired swaps](matched_seed.csv), [natural outcomes](decisions_seed.csv), [physical failures](outcome.png) and [changed selections](changed_actions.csv) separate these claims.
- **Attribution.** The projected-feature gradient budget was closely matched. The resulting encoder gradients differed substantially. The detached control and H1 matched exactly. Protected coordinates improved pusher preservation while weighted decision success remained lower than its matched control. [Training](training_seed.csv), [gradient checks](checks.json), [background audit](background.json), [code and device records](provenance.json) and [server weights](server_archive.json) document the checks and limits.

This is a bounded visual development study with an image-derived acquisition curriculum, controlled matched rollouts and a fixed downstream architecture. No confirmation pool or Cube data were opened. The corrected repeats and the command-subspace analysis are sensitivity checks. The paper's original question remains open.
