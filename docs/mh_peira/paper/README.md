# Paper review package

- [Manuscript](MANUSCRIPT.md) · [PDF](MANUSCRIPT.pdf)
- [Supplement and derivations](SUPPLEMENT.md) · [PDF](SUPPLEMENT.pdf)
- [Cube lift confirmation](../cube_lift/RESULTS.md) · [Independent lower-target replay](FALLBACK_RESULTS.md) · [Replay protocol](FALLBACK_PROTOCOL.md)
- [Stage and task-level evidence](evidence/RUN_RECEIPT.md) · [Control figure](figures/control.pdf) · [Fallback figure](figures/fallback.pdf)

The main results use three different definitions of progress. The synthetic restart tests recovery after validation-selected loss. PushT and Cube visual experiments test factor accessibility under held-out probes and independent motion. The Cube action proposal experiment changes search at fixed checkpoints and measures first-hit success.

## Decisions retained from the studies

| Question | Result | Scope |
|---|---|---|
| Post-loss synthetic rescue | +.4294 object R² and 68/68 joint readable outcomes with H1, versus 25/68 SVReg | Validation-selected donors with natural recovery |
| Incremental benefit of more horizons | Prespecified superiority criterion unmet | Endpoints near ceiling |
| Combined-objective saddle with missing object state | No verified example | Searched contact candidates and tested stationarity criteria |
| Visual acquisition | Early H1 improved integrated Cube height readout | Raw height includes strong demonstration phase |
| Correct versus shuffled temporal pairing | Conditional height contrast +.00210 [−.00051, .00474] | Time-matched control retains phase and alters motion |
| Improved Cube lift success | +20.68 to +24.95 percentage points across three representations | Fixed scoring budget with labeled fit-side routing and training demonstrations |
| H1-specific planner benefit | Interaction criterion unmet | Paired gain differences on the confirmation goals |
| Original fallback replay | Success and hit-time agreement with six differing fallback command traces | The joint registered recommendation remained unmet |

## Build the review artifacts

From this directory, run Pandoc with XeLaTeX. Disabling implicit figures keeps each explanatory caption adjacent to its image. The figure source emits PNG, SVG and PDF files from the archived summaries.

```bash
pandoc MANUSCRIPT.md --from=markdown-implicit_figures --pdf-engine=xelatex -o MANUSCRIPT.pdf
pandoc SUPPLEMENT.md --from=markdown-implicit_figures --pdf-engine=xelatex -o SUPPLEMENT.pdf
```
