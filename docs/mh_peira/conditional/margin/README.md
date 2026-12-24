# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

[Six-page report with proofs](report.pdf) · [Study protocol](PROTOCOL.md) · [Evidence](evidence.png) · [Mechanism](mechanism.png) · [Prior literature review](../interaction/RESEARCH_REVIEW.md)

**Decision — hold Cube.** The pooled scorer improved use of frozen features on deliberately paired interventions. The protected update did not demonstrate selective recovery or a robust downstream advantage. This development experiment uses four existing PushT seeds. No confirmation split, Cube run or visual backbone update took place.

## Evidence index

- [Summary](summary.csv), [individual seeds](seeds.csv), [paired comparisons](contrasts.csv), [scene decisions](blocks.csv), [exact controlled sweeps](controlled.csv), [certificate and shift checks](diagnostics.csv), [auxiliary-only readout](auxiliary.csv), [optimization history](updates.csv).
- Success, regret and interval endpoints are fractions. Contrasts subtract the reference. A matched win is an improvement in the mean of the two poses. Each natural win is one seed and episode. The interval adjustment in the report applies only where primary equals one. Wins and losses use the sign of the raw metric, so positive changes in error indicate degradation. The pusher and orientation columns in summary.csv use squared standardized prediction error on corrected starts. controlled.csv separately restores the earlier normalized intervention-sweep metric, including the original reference B check. These supplementary sweeps were added after the primary comparison.
- B is the frozen incumbent with a pooled head. original_B is the archived switched head with newly rescored clean paired frames. original_H is historical context with the original renderer and should be excluded from clean comparisons. H and S are archived H1 and Slow, RC and RF the corrected earlier branches, each fitted with the new pooled protocol. The ordinary and direct comparators isolate losses, without reproducing complete Fork-JEPA or D-JEPA systems.
- The frozen gate used the original B head. Its four protected trial steps reduced both losses. The full experiment used a new pooled head to expose it to the deployment contexts. The sharper box bound, controlled sweep replay and cross-scoring under damping are additional analyses. All controls reuse development scenes, and the extra dynamics check is a PushT stress test only.
- Each score archive contains natural, matched, tint and damped scores plus projected start features. Damped paired goals are recomputed under damping 0.5. The altered physics and goal image both change together. The physical tables, scripts and original paired scene manifest specify row order. The learner uses visual thresholds as weak supervision. The exact content of the two-expert labels changed from three conditional events to two. The 16 protected coordinates do not constrain the full decision score.
- Output receipts include device IDs, frozen transfer discrepancies, full-batch steps, state hashes, replay and run timing. Cached inputs live under runs/margin on the study machine. The separate weights archive contains the 20 pooled networks and seven residuals per B network. Computing the residual standardization statistics requires the same cached training features. The previous encoder weights are still in runs/cross/checkpoints.

## Portable CPU verification

From the checkout root or the extracted review bundle root, use Python with NumPy, PyTorch, pytest and Matplotlib. No private inputs are needed for the commands below. The independent score replay in replay.py additionally requires GPU feature caches. The portable analysis verifies all reported action outcomes from saved scores and checks the GPU receipts.

~~~bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1
python -m pytest -q experiments/cpa_margin/test_margin.py
for job in analyze controlled diagnose figures; do
    python -m "experiments.cpa_margin.$job"
done
cd docs/mh_peira/conditional/margin
pdflatex -halt-on-error report.tex
pdflatex -halt-on-error report.tex
~~~

## Two-card reproduction from the full research checkout

The [base commit](https://github.com/ChristianLin0420/SADL/tree/59c9f1753d41361d9ad2aae945fa48a91eac837d) contains the historical implementation. Use the new checkout including this directory. Original server working directory was /root/workspaces/agent2_mh_peira_svreg/interaction_6c10218. The scripts expect its matching data, local dependency tree, original imagery and installed PyTorch 2.6.0+cu124 in /root/envs/mh_peira_svreg. The following Bash replay writes into a fresh directory. Avoid running it over existing evidence. Masking and physical UUID verification occur per CUDA worker. These commands stage read-only dependencies and use the same twelve parallel workers in the training wave.

~~~bash
set -euo pipefail
root=/root/workspaces/agent2_mh_peira_svreg
base=$root/interaction_6c10218
dest=$(mktemp -d "$root/margin_replay.XXXXXXXX")
git archive HEAD experiments src | tar -xf - -C "$dest"
cd "$dest"
mkdir -p runs/margin docs/mh_peira/conditional/margin
for d in cross decision gate2a visual dynamic; do
    ln -s "$base/runs/$d" "runs/$d"
done
for d in decision interaction timing pusht; do
    ln -s "$base/docs/mh_peira/conditional/$d" "docs/mh_peira/conditional/$d"
done
if [ -d "$base/deps" ]; then ln -s "$base/deps" deps; fi
p=experiments/cpa_margin
bash "$p/wave.sh" frozen B RC RF H S
bash "$p/wave.sh" encode cls
bash "$p/wave.sh" audit
bash "$p/run.sh" 0 shift
bash "$p/wave.sh" encode damped
bash "$p/launch.sh"
bash "$p/wave.sh" replay
bash "$p/wave.sh" sweeps
~~~

The prior archive requires the original simulation packages and development data as described in [the original run record](../interaction/REPRODUCE.md). Model hashes may differ after serialization. The local analysis uses Python 3 with PyTorch 2.11.0. Numerical tolerances in the replay check scores within 0.000003 and require identical greedy actions. Read the diagnostic uncertainty estimates as exploratory. No model was selected by these results.
