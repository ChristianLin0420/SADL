# Final synthetic rescue gate

Fixed candidate pool: **400** fresh k=4 donors (seeds 40–439). Validation-selected bank: **68** donors; **204** matched continuations. Eligible donors also below the object threshold with arm retained on test at intervention: 62/68.

All 400 donor attempts finished before the bank was frozen and any rescue began. Test scores did not select checkpoints. Candidate pool and hyperparameters were not expanded or tuned after outcomes. Each arm uses the same sliced donor parameters, Adam moments, optimizer step and sampling/projection streams. H1 and MH differ only in horizons.

## Primary endpoint results

| Method | n | Final object R² [95% CI] | Test readable + arm retained | Validation recovery | Restricted confirmation time [95% CI], updates |
|---|---:|---|---:|---:|---|
| svreg | 68 | 0.5645 [0.4854, 0.6407] | 25/68 | 33/68 | 1393 [1215, 1562] |
| h1_svreg | 68 | 0.9939 [0.9933, 0.9943] | 68/68 | 68/68 | 200 [200, 200] |
| mh_svreg | 68 | 0.9939 [0.9933, 0.9944] | 68/68 | 68/68 | 200 [200, 200] |

Validation recovery requires two consecutive logs with arm and object R²>=.7; time is the confirming log. Nonrecoveries are censored at 2,000 updates. Final test readability is a separate outcome.

## MH minus H1: predeclared primary family

| Endpoint | Mean difference [98.3333% Bonferroni-adjusted interval] |
|---|---|
| object_r2 | 3.491e-06 [-3.065e-08, 6.99e-06] |
| time_advantage | 0 [0, 0] |
| arm_r2 | -4.813e-06 [-9.444e-06, -2.727e-07] |

Positive time advantage means MH recovers faster. Meaningful MH benefit requires object lower bound >+.01 or time lower bound >100 updates, plus object and arm lower bounds >-.01, n>=20, and complete treatment pairs.

## H1 minus SVReg: rescue replication

- object_r2: 0.4294 [0.3531, 0.5084] (95% paired interval).
- arm_r2: 0.0008904 [0.0006616, 0.001147] (95% paired interval).

## Geometry (descriptive)

| Method | Arm R² [95% CI] | Effective rank [95% CI] | Jaggedness [95% CI] | Arm distance correlation [95% CI] |
|---|---|---|---|---|
| svreg | 0.9959 [0.9956, 0.9961] | 2.812 [2.745, 2.888] | 3.605 [3.573, 3.637] | 0.9051 [0.8912, 0.9186] |
| h1_svreg | 0.9967 [0.9967, 0.9968] | 3.666 [3.636, 3.694] | 3.64 [3.608, 3.672] | 0.722 [0.7044, 0.7391] |
| mh_svreg | 0.9967 [0.9966, 0.9968] | 3.667 [3.637, 3.695] | 3.641 [3.608, 3.672] | 0.7191 [0.7014, 0.7363] |

Geometry uses stochastic held-out trajectories, not the visual paper’s scripted-route score.

## Frozen gate decisions

- Adequate donor bank (n>=20): **True**.
- PEIRA rescue replication supported: **True**.
- Meaningful MH benefit over H1: **False**.
- Visual training: **on hold pending review**.

## Interpretation for review

The frozen PEIRA rescue replication gate passes.
The multi-horizon practical-benefit gate does not pass. This study supplies no reason to prefer MH over H1 under this protocol.

All 68 donors were selected using validation collapse. Of these, 6 were already readable with arm retention on test before intervention; 62 had lost test object readout while retaining arm readout. Final test readability must not be called 68 independent test-collapse rescues. The primary analysis retains every validation-selected donor; test-baseline transitions are descriptive.

Recovery time has 100-update logging resolution. Equal confirmation times do not establish identical sub-100-update dynamics. Continued SVReg can recover some checkpoints, so the observed failure is not uniformly irreversible. Higher effective rank and lower arm-only distance correlation describe a representation change; they do not establish uniformly better geometry.

If reviewing the next visual milestone, H1+SVReg is the simpler empirical candidate when the rescue gate passes and the MH gate does not. Any visual pilot still requires the user’s review; neither a full visual study nor a multi-horizon mechanism claim is authorized by these data alone.

Failure to meet superiority does not establish general equivalence. Intervals are conditional on validation-selected donors from this generator and fixed protocol. The minimum sample is an adequacy threshold, not a formal power guarantee. Bootstrap uses 10,000 paired donor-seed resamples; its nominal coverage is approximate. Finite sample sizes, shared evaluation protocol and fixed capacity limit generalization. This gate supplies no new stationary-point or strict-saddle evidence; earlier combined-objective nonconvergence remains unresolved.

## Reproduction

Run on the isolated remote research server with the recorded Python 3.10 environment:

```bash
cd /root/workspaces/agent2_mh_peira_svreg/repo_sadl
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/src:$PWD"
/root/envs/mh_peira_svreg/bin/python -m experiments.linear_dynamics.run_final_gate --stage donors
/root/envs/mh_peira_svreg/bin/python -m experiments.linear_dynamics.run_final_gate --stage rescue
/root/envs/mh_peira_svreg/bin/python tools/report_final_gate.py
```
