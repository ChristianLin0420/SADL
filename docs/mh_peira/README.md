# MH-PEIRA-SVReg research additions

This branch implements the approved Gates 0–1 milestone. The upstream SADL
training/evaluation path remains available; no visual integration was attempted.

Read MATHEMATICS.md for the exact-energy derivation and the limits of the
strict-saddle argument. PROGRESS.md records execution, review fixes and rulings.
RESULTS.md contains the completed synthetic study and the go/no-go conclusion.

## Reproduce remotely

Use Python 3.10 and the recorded environment lock. In the isolated remote shell:

```bash
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source /root/envs/mh_peira_svreg/bin/activate
cd /root/workspaces/agent2_mh_peira_svreg/repo_sadl
export PYTHONPATH="$PWD/src:$PWD"
python -m pytest -q
bash tools/reproduce_mh_peira.sh
```

The runners reuse only an identical contract and verify hashes of every consumed
split, action array, mixing matrix and probe target. Changed code/data requires
a new output directory. Checkpoint resume verifies its embedded contract and
restores optimizer, loss EMA and random-generator states. Three checkpoint files
are retained per independent-replica cohort: best.pt, epoch1.pt, last.pt. Results
always score the last checkpoint; best.pt is selected by mean validation score
within the cohort and is not used for main test statistics.

The frozen training source is commit 276170744f19fd7d63245ed49bca30993a8bb848.
Presentation-only tools and subsequent documentation do not change that source
digest. The full 400-run core matrix, 80 matched initialization controls and
384 frequency runs are independent parameter/data replicas computed in batches.
Pilot seeds 1000/1001 are separate from core seeds 0–19. The frequency study uses
eight independently generated circle datasets and frozen contact-pilot settings.

Dataset generation never uses held-out episodes for contact calibration.
The 99/1 initialization describes coefficient subspace energy, not information
loss: initial state probes, rank, distractor shares and acquisition/loss/recovery
events are all recorded. Raw generated datasets and checkpoints stay in runs/;
the review package includes numeric evidence and figures.

GitHub origin is intended to be ChristianLin0420/SADL. Fork creation and pushing
require a signed-in GitHub session; the remote research checkout uses pinned
upstream history until that access is available.
