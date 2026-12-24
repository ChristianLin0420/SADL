# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

[Read the development report](report.pdf) · [Frozen plan](plan.pdf) · [Acceptance rules](FREEZE.md) · [Diagnostic notes](NOTES.md)

**Stop before the 140 endpoints and Cube.** Neither seed admitted a conditional update. The observed 55.86% after fallback is H1 performance. Three of four opportunities have a rigorous upper bound below the required margin for the stored joint moments. The other candidate fails on the separate check. The two-seed pilot cannot support a general treatment-effect claim.

## Reproduce the tables and figures

Run from the SADL repository root or the root of the extracted review archive. The numerical replay uses NumPy only. The figures also use pandas and Matplotlib. The report needs a LaTeX installation with Latin Modern. For a byte-level audit, verify the delivered manifest before regenerating any files.

```bash
python -m experiments.cpa_dynamic.analysis
python -m experiments.cpa_dynamic.figures
python -m experiments.cpa_dynamic.panels
cd docs/mh_peira/conditional/dynamic
pdflatex -halt-on-error report.tex
pdflatex -halt-on-error report.tex
```

The verifier reconstructs Gram weights and tests the Schur complements with rational arithmetic. It checks stored scores against file hashes, replays empirical guard decisions and paired physical outcomes, and checks interval calculations. The 115 certificates cover 16 prefix snapshots and seven block-parent designs with five different sets of constraints each. They share data. The number of decisions on the dynamic CPA path is four. The word “joint” in a certificate means that the same matrix must satisfy both fit and check inequalities.

## Evidence guide

* [Directional quantities](directions.csv), [guards](guards.csv) and [loss events](loss_events.csv) separate subspace feasibility from preservation, predictive improvement and actual deployment. Zero masks are ineligible.
* [Probes](probes.csv) reports Z for projected features and H for encoder features. [Switched decisions](decisions.csv), [all decision rules](rules.csv) and [paired changes](contrasts.csv) use proportions. The bootstraps are descriptive and paired across both axes. The random rule uses the second, generic bank.
* H denotes uninterrupted H1. L is the local plain H1 branch from CPA's parent. HP adds weak supervision to H1 on its own policy path. R is the original unguarded refreshed CPA. C and S are the dynamic and mean spectral proposals. CA removes auxiliary action supervision from C. The suffix policy denotes what remained after guard checks. The same arm is a supervised H1 continuation of CPA's exact parent. At visit 2 it uses HP2 for 7510 and zero-mask S2 for 7511. The latter also differs from HP2's own parent. No aliased state counts twice as independent evidence.
* The two numbered pilot JSON files record all transitions. The scores, risks and outcomes are compressed arrays. Array prefixes are checkpoint identities. See the matched JSON files for same-parent aliases. The cases file holds exact physical paths for the first discordant validation examples. Original GPU receipts record the active CUDA UUID. Full weights remain on the server.
* The proof and block JSON files include projected matrices, the normalization, integer factors and verifier outputs. An inconclusive upper bound does not establish feasibility. The raw direction audits, support statistics and sensitivity to minibatch whitening are independent of downstream validation.
* Physical truth was used only for diagnostic measurement, scene checks and scoring. The training-only visual auxiliary and empirical guard do use additional branch images and command sequences. The strict guard abstained. The estimated concentration widths are illustrative because assessment images were reused.

## Reproduce visual training on the original server

Use a fresh, isolated copy of the branch with the archived PushT HDF5 and prior frozen resources available at the same paths. The original run used the server checkout ending in dynamic_e7e5266, derived from the timing checkout at e7e5266. It used the existing isolated mh_peira_svreg environment plus a local Clarabel installation. Package versions and training source hashes are in 7510_checkpoints.json and 7511_checkpoints.json. The analysis and plotting files were finalized locally after the training receipts. The original archived data dependencies are runs/gate2a, runs/visual, runs/decision, and the prior decision and pusht evidence directories. The release archive is for portable analysis. Visual retraining requires those existing data resources and the SADL codebase.

The following Bash sequence gives a clean rerun. Use a fresh output directory for the evidence so existing receipts cannot trigger the next stage prematurely. Preserve the original evidence. The original execution overlapped lighter analyses, validation scoring and preparation on both cards and recovered the step-768 archive by verified replay. The schedule below starts archive workers early and includes the replay as a reproducibility check.

```bash
set -euo pipefail
U=experiments/cpa_dynamic
T=docs/mh_peira/conditional/dynamic
export CUDA_VISIBLE_DEVICES=0
/root/envs/mh_peira_svreg/bin/python -m pip install --target ./deps --no-deps clarabel==0.11.1
bash "$U/exec.sh" 0 theory
bash "$U/exec.sh" 0 witness
for g in 0 1; do
    bash "$U/exec.sh" "$g" common "751$g" &
done
until test -f "$T/gpu0/probes.json" && test -f "$T/gpu1/probes.json"; do sleep 5; done
bash "$U/exec.sh" 0 prepare &
bash "$U/exec.sh" 0 validation &
bash "$U/exec.sh" 0 scenes &
wait_for_banks() {
    until test -f "$T/training_data.json" && test -f "$T/new_scenes.json" && test -f "$T/validation.json"; do sleep 3; done
}
wait_for_banks
for g in 0 1; do
    (
        s="751$g"
        until test -f "runs/dynamic/${s}_warm.pt"; do sleep 5; done
        bash "$U/exec.sh" "$g" archive "$s" &
        bash "$U/exec.sh" "$g" trajectory "$s" &
        bash "$U/exec.sh" "$g" sanity "$s"
        until test -f "$T/${s}_fork.json"; do sleep 5; done
        bash "$U/exec.sh" "$g" score "$s" &
        bash "$U/exec.sh" "$g" pilot "$s"
        wait
        bash "$U/exec.sh" "$g" replay "$s"
        bash "$U/exec.sh" "$g" audit "$s"
        bash "$U/exec.sh" "$g" matched "$s"
        bash "$U/exec.sh" "$g" checkpoints "$s"
    ) &
done
wait
bash "$U/exec.sh" 0 cases
```

Replay is included to recreate exact step-768 verification receipts. The original prefix workers saved rolling checkpoints. One legacy spectral SLSQP solve failed on the refreshed baseline's second parent. The legacy CPA objective was solved in isolation with identical constraints and tolerance. The interrupted worker recovered with the pilot option `--resume-block2` after verifying stored checkpoint hashes. The separate dynamic solver did not inherit a new tolerance. GPU 0 and GPU 1 are each assigned one full learner, with lighter workers alongside them. A second full training process would exceed either card's available memory.
