# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

[Review manuscript](MANUSCRIPT.pdf) · [Editable text](MANUSCRIPT.md) · [Theory](THEORY.md) · [Frozen contract](FROZEN.md) · [Verdict](evidence/decision.json)

**Hold visual training.** The selected method met the primary preservation criterion. The tight dual control also passed the audit. The gain over equal-update H1 was +.01057 object R² against a +.10 target. The 99% paired interval included zero. No prespecified matched comparison established better allocation. Both donor banks were reused.

## Review map

| Question | Evidence |
|---|---|
| What changed in learning? | [Residual maps and checked Adam](../../../../src/mh_peira_svreg/allocation.py), [common-prefix driver](../../../../experiments/allocation/run.py), [tests](../../../../tests/test_allocation.py) |
| Was there headroom? | [Exact reference](evidence/reference.json), [development rules](DESIGN.md), [fixed policies](policy.json) |
| What was actually measured? | [7,774 endpoints](evidence/endpoints.csv), [49,516 logged points](evidence/curves.csv), [raw records and final model weights](evidence/raw), [means](evidence/means.csv), [paired intervals](evidence/effects.csv) |
| Is the allocation better? | [Validation-supported policy grid](evidence/frontier.csv), [frontier](figures/frontier.pdf), [mechanism](figures/mechanism.pdf) |
| Is preservation reliable? | [Training and held-out errors](figures/reliability.pdf), [initial failures](evidence/initial_failures.csv), [recovery and transfer](figures/transfer.pdf) |
| Did the probes replicate? | [Nested fits and oracle](evidence/audit.csv), [paired effects](evidence/audit_effects.csv), [independent NumPy rollout replay](evidence/prediction_replay.csv) |

### Reading the tables

- H1 is ordinary one-step alignment. CPA conditions both sides of the cross moment on preceding commands. Light03 and Light06 change the coefficient of unprotected CPA. Dual means a .030 penalty target and DualTight means .015. Check uses .015 at confirmation. Res means residual-only alignment. Exact holds the teacher span fixed. Shuffle shifts the history by one sampled window with intact anchor selection. Random, Fixed2 and All change the protected directions. Slow is the same residual-gated adaptation as in the prior work. All methods retain the common H1 prefix except the donor banks.
- In endpoints the training maximum across both folds at the **last** update is train. For checked methods max_train is the maximum over accepted or retained iterates. Held is the single audit of the method's chosen anchor. Selected always audits the CCA anchor. Budget applies only to constrained arms. Failed combines held > .03 with stalls. Unprotected arms have no enforced budget. Dual_exceed is a pre-update fraction only for Dual arms. Project, backtrack, reject and relative_move describe proposals, first-trial failures, complete rollbacks and realized/proposed encoder step norms. A stall means at least 5% full rollbacks. No stalled run was silently removed. Peak is allocated MiB, seconds are for a whole vectorized batch and are repeated across seeds. Recovered bank logs include probe overhead. The primary checked batch peaked at 548 MiB by the PyTorch allocator.
- Joint means arm and object both reach .70. Hit and miss are five-step predicted object R² with and without any contact during those five steps. Geometry is Spearman correlation on 2,048 distance pairs. Donor curves use validation, final metrics use test. Confirmation time is the second consecutive joint validation success. Missing time denotes censoring. Deficit integrates max(0, .70 − min(arm, object)) over updates 0–100 divided by 100. Treat interrupted All starts as unsuccessful in unconditional recovery denominators. All donor means and paired contrasts are restricted to the feasible subset.
- Effects are CheckCPA minus the reference except ablations, whose definitions appear in report.py. Lo and hi are 95%, lo99 and hi99 are 99%, lower is one-sided 95%. Sim and sim_hi are the Bonferroni limits for seven contrasts. P05 and p95 are empirical seed quantiles. Frontier suffixes d, l, h refer to the candidate policy difference and seven-way limits, while lo and hi are intervals on each mean. Unsupported policies have missing scores. Oracle fits on evaluation labels and has no decision weight.
- The diagnostic 7100 run and its .010 buffered follow-up are isolated in [exploratory](evidence/exploratory), excluded from all counts. The [overlap](evidence/collision.log) was resolved with [a new ledger check](evidence/ledger.log). The other development stages are pilot (.030), cal (.030 on 8100–8131) and buffered (.015 on the original pilot IDs).
- Freeze 767b500 precedes confirmation. [Original hashes](evidence/frozen.sha256) were checked on the server. A pandas groupby attribute conflict affected printing after the CSV was written. The [two-line patch](evidence/display-fix.patch) selects the column explicitly and points the launcher to the [release hashes](evidence/compatible.sha256). Reanalysis produced a byte-identical audit CSV. verify.py reconstructs both original lines and verifies both sets of hashes. The [raw checksums](evidence/raw.sha256) cover 179 server files. Files under exploratory and the pilot exact reference sit outside that manifest.
- The batch launcher returned failure when the original All preflight rejected 13 archive and 5 second-bank starts. [Recovery code](../../../../experiments/allocation/recover.py) kept both failure logs, completed the independent methods and restricted only the blocked control to viable starts, slicing the original draws. Recovery receipts list both initial fold errors for every donor. On the eligible All runs 8 archive and 4 second-bank optimizers stalled. Additional stalls occurred for 2 width-six All, 99 persistent All and 49 persistent CheckCPA runs. See the manuscript for conservative denominators. A missing or stalled comparator cannot support a go decision.

## Reproduce the analysis

Run from the SADL repository root with the research dependencies installed. The checkout includes the earlier donor manifests required by the verifier. Reanalysis uses CPU and never trains a model. Training runs used the GPU 0 shell below. The graphics require Matplotlib, and the manuscript uses Pandoc and XeLaTeX.

~~~bash
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/src:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
d=docs/mh_peira/conditional/allocation
python -m experiments.allocation.verify
python -m pytest -q -m 'not gpu' tests/test_allocation.py tests/test_preservation.py tests/test_conditional.py tests/test_mh_peira_svreg.py tests/test_final_gate.py
python -m experiments.allocation.ledger 128
python -m experiments.allocation.design
python -m experiments.allocation.audit
python -m experiments.allocation.check_predictions
python -m experiments.allocation.report
python -m experiments.allocation.figures
python -m experiments.allocation.verify
(cd "$d" && pandoc MANUSCRIPT.md --from=markdown-implicit_figures --pdf-engine=xelatex -o MANUSCRIPT.pdf)
~~~

## Reproduce the training

Use a new isolated checkout named source with a fresh parent for outputs. Never direct a rerun into the archived evidence. The main protocol uses the same 128 seed IDs and ordering for all four settings. The clock comparison is timing-dependent. GPU receipts check the active CUDA context UUID against physical index zero. Python 3.10.12, PyTorch 2.6.0+cu124 and NVIDIA L20Y were used. The original server output directory is runs/allocation relative to the research checkout. The restart experiments require trusted archived donor checkpoints and trajectories on that server, which are excluded from the review archive.

~~~bash
# From the new source checkout, with the exports above
archive=/root/workspaces/agent2_mh_peira_svreg/repo_sadl/runs/mh_final_gate
second=/root/workspaces/agent2_mh_peira_svreg/repo_sadl/runs/protect/fresh
python -u -m experiments.allocation.reference
python -u -m experiments.allocation.run pilot
python -u -m experiments.allocation.run cal
python -u -m experiments.allocation.run buffered --eps .015
bash experiments/allocation/confirm.sh "$archive" "$second"
~~~

For a replay of this release the training buffer, matched policies and n remain fixed. For the two known All preflight failures, check the logs for the infeasible initial checkpoint exception. After the batch jobs finish, resume the missing controls with these commands. Existing methods with completed JSON are skipped.

~~~bash
python -u -m experiments.allocation.recover archive "$archive"
python -u -m experiments.allocation.recover fresh "$second"
~~~

To analyze newly generated data, copy the new raw tree and reference.json into a separate analysis checkout under the evidence path and generate its own raw.sha256. Rebuild tables and plots there. Release-specific verification counts and hashes apply to the archived data. The current compute budget, per-method timing, selected masks, condition numbers, per-run test metrics and hardware receipts are in the raw tree.
