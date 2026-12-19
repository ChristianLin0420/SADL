# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

[Review report](MANUSCRIPT.pdf) · [Plan](PLAN.md) · [Frozen choices](FREEZE.md) · [Decision](evidence/decision.json) · [Tables](evidence/) · [Figures](figures/)

This is a synthetic development study extending d48fa1cd7d5ec080143bfe8f9a64cc4c860cd8d3. Use the repository with these changes or the standalone ZIP, from the root. The archive includes the preceding contact release because the new experiments use its historical Adam proposal, observation filter, prefix teacher and encoder weights. No remote services or datasets are required once the package and environment are available.

## Integrity

~~~bash
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
D=docs/mh_peira/conditional/joint
python -S -m experiments.contact.verify
python -S -m experiments.joint.verify
~~~

Hashes validate the shipped files before rerunning. A regenerated numerical result can differ at floating-point precision. Timing, device receipts, package metadata and PDF metadata are machine-dependent. Full-tree historical audit uses the preceding release's ledger and the subsequent seed fields, recorded in evidence/ledger.txt. All new data use archived training IDs and disjoint episode offsets. No reserved training seeds or visual workloads were launched.

## Reproduce

Run in a scratch copy. Python 3.10.12, torch 2.6.0+cu124, single L20Y with matching physical GPU 0 UUID. See evidence/versions.txt. CPU work uses double precision. The training and scoring scripts validate hardware before CUDA work. GPU stages require the matching CUDA stack. Numerical reports and figures can be regenerated from the shipped tables on CPU. The following commands use the environment variables above.

~~~bash
python -m experiments.joint.geometry
python -m experiments.joint.steps
python -m experiments.joint.forecast
python -m experiments.joint.evaluate
python -m experiments.joint.steps --alignment ordinary
python -m experiments.joint.steps --alignment none
python -m experiments.joint.stability
python -m experiments.joint.energy
python -m experiments.joint.report
python -m experiments.joint.figures
python -m pytest -q --rootdir="$PWD" --confcutdir="$PWD" --import-mode=importlib tests/test_joint.py tests/test_contact_response.py tests/test_action_cost.py tests/test_isolation.py tests/test_response.py tests/test_selective.py tests/test_shared_target.py
(cd "$D" && pandoc MANUSCRIPT.md --from=markdown-implicit_figures --pdf-engine=xelatex -o MANUSCRIPT.pdf)
~~~

The report is an authored interpretation. Rebuilding it typesets the Markdown. The forecast script trains frozen heads, and evaluate replays the banks from those weights. The first development execution encountered a five-step reshape in the two-output auxiliary pass. Correcting the output dimension and starting the fit over resolved it. The test suite includes a variable-length regression check. Added diagnostics reproduced identical checksums for ranks.csv, choices.csv.gz and policy.csv.

## Reading the artifacts

* geometry.csv reports removal on disjoint episodes. The old control uses the earlier masked symmetric subtraction for alignment, and a masked forecast for source deletion. The two are distinct diagnostics. capacity.csv is a single-fold upper bound. energy.csv is an in-design decomposition. stability.csv varies the protected rank retrospectively. Its EMA result is a 16-block diagnostic with a cosine schedule. The reported principal angles compare removed spaces in original command coordinates.
* moments.npz stores direct alignment inputs and noise denominators. alignment.csv compares alignment-only derivatives at one common checkpoint. steps.csv records positive gains from that checkpoint, including fallbacks. trials.csv logs every accepted and rejected move, with normalized gains versus the dense step on acceptance episodes. The controls prefixed ordinary and none replace only the alignment term in the base constraint. The archived Adam metric, direction and checkpoint are held fixed. Joint acceptance is tested without applying a persistent parameter update.
* heads contains the four separate endpoint networks for each frozen encoder, their cost/scale/motion networks and preprocessing. Training logs separate phases. Forecast and horizon rows cover the endpoint models. The signed and signed-plus-cost policies share their endpoint, as do direct and direct_cost. The independent action-free baseline and cost head use the same code and goal. No physical simulator labels train the heads.
* In policy.csv, joint denotes the signed forecast with residual-cost ranking on archived C10 or H10. It does not denote a jointly trained encoder. Short is the historical whole-code top four reranked by the weighted forecast. Physical and filter are privileged references. The movement control uses a measured action span as an observable proxy. Switch adds an error margin. The margin is calibrated for logged transitions, with no uniform bank guarantee.
* choices.csv.gz contains both goal choices for every task. regret subtracts minimum realized candidate distance. expected subtracts minimum reference mean cost. Mirror scores average the cost of using the opposite assignment minus own assignment. Tail is the mean excess over whole code among five worst tasks per seed. diagnostics.csv includes forecast rank correlation, mirrored-choice agreement, command magnitude, maximum bank error and margin coverage. For joint and direct_cost, rank probabilities come from the corresponding endpoint models. Cost is the scalar ranking estimate. Success, truth and coverage refer to physical outcomes.
* paired.csv and intervals.csv use 16 paired seeds with a common bootstrap draw. The simultaneous interval family includes exploratory contrasts. The original decision uses the frozen one-sided bounds. No prospective interaction, post-collapse donor or visual claims are authorized by these results.
