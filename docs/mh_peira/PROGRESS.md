## PushT crossed interactions · 22 December 2026

The [development report and proofs](conditional/interaction/report.pdf) and [replay guide](conditional/interaction/README.md) cover four paired seeds on both GPUs. All acquired orientation and none crossed the fixed loss threshold. Corrected weighted alignment reached 54.10% versus 55.08% for ordinary differences. The initial native rollout advantage disappeared after the background correction. Hold Cube. No confirmatory data were used.

## Cross-environment review · Steps 1–3 · 17 December 2026

The [retrospective review](cross_study/review.html) separates synthetic recovery from limited pusher prevention in PushT and delayed height acquisition in Cube. Late H1 improved both independent Cube motions in seven of twelve pairs. Ten gained residual height readout while losing joint-distance fidelity. Its incremental height RMSE reduction over SVReg after timing and arm controls averaged 0.183 mm. Negative H1 energy did not consistently rank planning gains. We recommend limiting claims to measured accessibility and tradeoffs. No new training, spectral inference or temporal reassignment was performed.

[Analysis](cross_study/RESULTS.md) · [Audit and reproduction](cross_study/METHODS.md) · [Proposed paper outline](cross_study/OUTLINE.md) · [Endpoint associations](cross_study/correlations.csv)

## Cube · Final bounded study · 16 December 2026

**Close Cube.** Early H1 improved first-half projected height R² by .139 [.073, .202] in 11/12 paired seeds. All baseline seeds failed to sustain projected height, so post-loss rescue is untested. A common lift schedule explains .969 of height variance. Early H1 reduced residual readout. Late H1 improved it, free-object readout and both controlled displacement tests. Distance geometry deteriorated. The 2,400 verified CEM trials give inconclusive evidence of planning benefit.

[Review](cube/review.html) · [Results](cube/RESULTS.md) · [Protocol](cube/Protocol.md) · [Reproduction](cube/REPRODUCE.md) · [Trial audit](cube/audit.json)

## Gate 2A.4 · Final PushT decision · 16 December 2026

**Close PushT and hold Cube.** In 40 matched runs early H1 eliminated observed validation pusher-loss events (4/10 to 0/10), but independent motion improved in only five pairs. The mean pusher gain was .089 [−.119, .303]. Block protection passed with substantial seed variability. The matched lag-one advantage over lag two was .175 [.006, .322] on 26.95% shared support. All 2,000 CEM outcomes were verified. Early H1 solved 41/500 versus 25/500, with a crossed gain interval of −1.6 to +8.0 percentage points. Block position error fell 10.64 px. No selective block loss was observed. The evidence supports a limited prevention claim and does not demonstrate visual post-collapse rescue or multi-horizon superiority.

[Final review](gate2a4/review.html) · [Analysis](gate2a4/RESULTS.md) · [Frozen decision](gate2a4/decision.json) · [CEM audit](gate2a4/cem_audit.csv) · [Reproduction](gate2a4/REPRODUCE.md)

## Gate 2A.3 · PushT locality and taper · 15 December 2026

The [completed study](gate2a3/RESULTS.md) covered 60 models and 3,000 verified CEM trials. Early H1 improved pusher motion over both SVReg and within-clip shuffling in 10/10 pairs. It solved 87/500 trials versus 23/500 with SVReg. The worst leave-one-out block-motion deterioration was .05106 against a .05 limit. The taper did not meet the required improvement. Hold Cube for review. [Figures and analysis](gate2a3/review.html) · [Trial audit](gate2a3/cem_audit.csv) · [Reproduction](gate2a3/REPRODUCE.md)

## Gate 2A.2 · PushT replication · 14 December 2026

The [ten-seed replication](gate2a2/RESULTS.md) passed its paired pusher-motion and timing screen. Early H1 reduced normalized translation error by .455 versus SVReg and .467 versus shuffled early H1. Planning success rose from 19 to 62 of 500 trials. The block-motion mean passed its guardrail, but eight seed pairs deteriorated. The five midpoint pusher-loss cases did not recover with late H1 or continued SVReg. No selective block-loss parent qualified. Hold Cube for review. See the [reproduction guide](gate2a2/REPRODUCE.md) and [decision](gate2a2/decision.json).

## Gate 2A · PushT · 12 December 2026

**Hold Cube pending review.** The recovered pilot and six follow-up steps are complete. See the [review](pusht_evidence/RESULTS.md), [figures and data](pusht_evidence/) and [reproduction guide](pusht_evidence/REPRODUCE.md). The original midpoint block gain was −0.00023 R². All six full-width and narrow parents retained block information at the switch. A reversed pusher-loss case did not recover with late H1. Starting H1 early avoided exact pusher insensitivity in that seed. Early-only H1 reached 25/150 five-step planning successes versus 5/150 with SVReg, with substantial seed variation. Continuous H1 increased block jaggedness and produced a broad content failure under a four-coordinate bottleneck. The synthetic rescue finding has no confirmed visual replication yet.

The remote training freeze is c03854c and the reporting correction is 75b33d2. All 27 checkpoints, 21 endpoints and 1,050 planning rows were audited. Source for the additional PushT runs is in experiments/pusht_extension. No Cube data or training was used.

# Execution ledger — MH-PEIRA-SVReg Gates 0–1

## Latest status — final synthetic gate (2026-12-12)

The prior rescue branch was published and verified at bd525dd. The user then
authorized the larger fixed donor-bank gate. Source frozen at f890cad; full
protocol/rulings are in FINAL_GATE_PROTOCOL.md and results in
final_gate_evidence/RESULTS.md. Earlier entries below are historical.

- 400 fresh k=4 donor attempts, seeds 40–439; 68 validation-selected checkpoints
  frozen before 204 matched SVReg/H1/MH continuations. No candidate expansion,
  hyperparameter tuning, held-out selection, missing selected cases or failures.
- Mean final object R²: SVReg .5645, H1 .9939, MH .9939. Test readability with
  arm retention: 25/68, 68/68, 68/68. Sustained two-log validation recovery:
  33/68, 68/68, 68/68. Both PEIRA arms confirm at update 200, the earliest
  possible confirming log at 100-update resolution.
- H1–SVReg object difference +.4294, paired 95% interval [.3531,.5084].
  The predeclared rescue-replication gate passes. MH–H1 object difference
  +3.49e-6, Bonferroni-adjusted interval [-3.07e-8,6.99e-6]; time advantage zero.
  The predeclared meaningful-MH-benefit gate fails. No equivalence theorem.
- Six validation-selected donors were already test-readable at intervention;
  62 also had test readout loss. Keep the primary analysis validation-selected;
  do not label final test readability as 68 test-collapse rescues.
- Artifact audit confirms bank hash, method/seed pairing, model/Adam identities,
  matched sampling/projection streams, complete finite curves and independently
  recomputed recovery times/statistics. Maximum initial validation probe drift
  after slicing: 3.94e-7. Final suite: 62 passed; three pre-existing deprecations.
- All training used physical GPU 1; GPU 0 remained idle in observed checks.
  Approximately 12.9 minutes initial pipeline wall time. Raw datasets and
  checkpoints remain under runs/mh_final_gate on the isolated research server.
- Recommendation for review: the empirical PEIRA rescue claim is strengthened;
  H1 is the simpler candidate for a later conditional visual pilot. Do not prefer
  MH on these data or claim a verified strict-saddle mechanism. Visual training
  remains on hold. No new stationarity/frequency/visual runs were added.
- Fresh review findings (one Critical, three Important) were fixed with observed
  failing regressions followed by the green full suite. No deferred Minor items.
  Reviewer set-asides on execution and yield were checked against receipts and
  artifacts; actual bootstrap coverage remains approximate, not certified.

## Current status — post-collapse extension (2026-12-11)

The original branch was published and verified at 7af34e2; historical pending
publication entries below are superseded. The user then authorized the rescue
and stationarity extension. See RESCUE_PROTOCOL.md and rescue_evidence/RESULTS.md.

- Training source frozen at a626a6b, after fresh review and 53 passing tests.
  All three Important review findings fixed with observed RED→GREEN regressions;
  donor continuation and changed-data cache rejection verified directly.
- Completed 40 fresh donor attempts and 120 matched continuations. Validation
  selected only seeds 24 and 28 at k=4; no k=6 donors qualified. Both also had
  object test R² below .7 before intervention. No test-based selection/tuning.
- Both H1+SVReg and MH+SVReg recovered the two donors, final mean object R²=.9929,
  with sustained validation recovery confirmed at 200 updates. Continued SVReg
  ended at .3266. Arm readout remained high. MH–H1 mean Δ=1.48e-6; no distinct
  multi-horizon advantage. n=2 is below the predeclared minimum for superiority.
- Forty full-parameter FP64 stationarity analyses completed on the remote CPU,
  with partial GPU analyses excluded. Eight PEIRA-only points passed full-gradient
  norm <1e-6; no predictive joint/SVReg candidate did, and no object-direction
  strict saddle was established. Solver nonconvergence is an explicit limitation.
- GPU 1 assignment was verified for all rescue training. No visual data or runs.
  Complete data/checkpoints remain under runs/mh_rescue; review evidence is committed.
- Reproduction command completed successfully with frozen cache contracts.
  Final tests: 53 passed, three pre-existing test-only NumPy deprecations.
- Recommendation: keep visual training on hold. These two checkpoint rescues
  support a narrow empirical claim, not a general recovery or saddle theorem.

Rulings and their costs (frozen hyperparameters, all-donor controls, parallelism,
and CPU stationarity backend) are recorded in RESCUE_PROTOCOL.md. No deferred
Minor findings remain. Reviewer set-asides were checked against execution logs,
GPU UUID receipts, per-seed endpoints and full-gradient convergence records.

Approved plan: current chat, 2026-12-11. Source: proposal.md supplied by user.

1. Fork: pending authenticated GitHub access. Connector has no fork endpoint;
   remote gh and isolated browser are signed out. Do not copy browser credentials.
2. Remote preflight: reachable; NVIDIA L20Y GPU 1, 81,559 MiB total, initially
   1 MiB used; driver 550.127.08; 508 GiB disk free; Python 3.10 available.
3. Checkout: pin SADL 45dc31a0c7019231932fe28dce28d49037a8cdda and
   PEIRA fb69bfc50705db0754f5534471487e63651aaf0a.
4. Environment: Python 3.10 + torch 2.6.0/cu124 + torchvision 0.21.0 installed.
   Research dependencies installed. SciPy mirror wheel verified against official
   PyPI SHA256. Exact runtime and package freeze are in workspace setup/.
   Full SADL requirements are still being resolved separately; no visual work.
5. Mathematical audit: MATHEMATICS.md written before implementation.
6–7. Losses and tests: remote RED 24 missing-feature failures; initial GREEN
   24 math/state tests. GPU PID assertion exposed container/host namespace mismatch;
   verify active CUDA context UUID with driver API instead. GPU check passes.
   Environment/probe RED 6 failures → GREEN. Runner RED 2 → GREEN.
   Curvature RED 2 → GREEN. Recovery RED 1 → GREEN. Pre-review suite: 36 passed
   under existing remote Python3.11/torch2.3.1. This is bootstrap evidence, not
   the final isolated-environment verification.
   FINAL Gate 0: 45 passed under isolated Python3.10/torch2.6.0+cu124, 3 NumPy
   test-interoperability deprecation warnings; no failures. Log: setup/gate0-final.log.
   Three scientific decision regression tests also observed RED→GREEN.
8–11. Synthetic implementation complete; no experiments launched yet. Pilot,
   frozen benchmark, Hessians and frequency sweep pending environment verification.
12. Evidence, review, commits and fork push: pending.

## Rulings

- Clone pinned upstream while fork authentication is pending; configure the
  intended fork as origin and retain upstream separately. This permits all
  scientific work without exposing credentials; fork/push remain incomplete.
- The user specified a dedicated remote workspace and feature branch. Use
  that isolation rather than creating a second nested worktree.
- Pin torch 2.6.0 and torchvision 0.21.0 from the official cu124 index, compatible
  with the recorded driver; check dependency constraints and CUDA at runtime.
- Use the approved first milestone only: no visual data downloads or Gates 2–4.
- Local files are an editing/review mirror; all Python, tests, downloads and
  training execute remotely with CUDA_VISIBLE_DEVICES=1.
- Fresh read-only review by research_code_review found no Critical issues, but
  Important autocast, replica projection, initialization confound, decision logic,
  curvature architecture and provenance issues. Fix in one regression-tested pass.
  Regression RED: 7 failures → GREEN: 42 passed (bootstrap environment).
- Add 80 matched initialization sensitivity runs (20 seeds × k4/6 × SVReg/MH):
  same signal rank, zero distractors, 50/50 versus 99/1 signal energy. This resolves
  a concrete causal confound while preserving the 400 approved core runs. Cost:
  extra GPU time; without it, between-initialization differences are ambiguous.
- Independent SVReg directions are drawn for each replica in a vectorized PRNG
  call; the reproducible cohort stream matches across SVReg/Slow/MH. Samples and
  parameters remain independent across replicas, and all RNG state is checkpointed.
- Contact Hessians now use the actual tanh MLP prediction path, 64 projections,
  and 64 predeclared seeded windows. Exact-moment energy still differs from EMA
  dynamics; full stationarity is necessary before a saddle claim.
- Distinguish first acquisition, first loss, and subsequent recovery. A readable
  step-0 encoder is not evidence of recovery; 99/1 coefficients may be full rank.
- Decision criteria are frozen before pilot: arm-selective persistent loss at both
  final snapshots (object R2<.7, arm R2>=.7), positive matched-initialization paired
  95% bootstrap lower bound, positive MH-vs-SVReg object improvement lower bound,
  stationary joint contact saddle evidence, and frequency preservation at every
  omega. Frequency requires lower R2 interval >=80% of linear oracle .84746 and
  paired lower bounds vs SVReg and Slow gate=1 >=-.05. Intervals unadjusted for
  multiple comparisons; positive evidence would motivate review, not prove theory.
- Upgrade cache atomicity from Minor to Important: interruption could otherwise
  trap deterministic data generation in repeated EOF errors. Preserve corrupted
  caches and regenerate with atomic replacement; test included in 7 RED failures.

## Commits so far

- 4228345: setup protocol and mathematical audit.
- d272d4d: losses and exact-gradient/state tests.
- 38209a8: synthetic runners, probes, curvature and report.

## Review set-asides

Empirical results, final-environment tests, runtime, GPU occupancy and fork
publication were not judged by the source reviewer. The implementer must verify
each using the final artifacts; no reviewer opinion substitutes for those checks.

## Shared interfaces

- Loss input [B,T,D], uncentered moments; diagnostics detach; T>max(horizons).
- Exact gradients and Hessians use current moments; EMA training is approximate.
- Benchmark train/validation/test episodes and pilot/evaluation seeds are disjoint.
- Methods share data, initial encoder and predictor where method permits.

## Completed Gates 0–1 (2026-12-11)

- All 45 tests passed again after full SADL requirements installation; 3 NumPy
  interoperability deprecations in test-only Tensor/NumPy matrix multiplication.
  `pip check`: no broken requirements. All research, stable_pretraining,
  stable_worldmodel and h5py imports passed. PEIRA upstream: 2 passed, 2 skipped
  (optional references), compile warnings recorded in the full test log.
- Pilot: 22 settings × 2 seeds = 44 parameter replicas, 1,000 updates each.
  Frozen settings and source digest are recorded in evidence/frozen_config.json.
- Main: 400/400 runs, seeds 0–19, 2,000 updates, no failed runs.
- Matched initialization sensitivity: 80/80 runs, preserving signal rank and
  removing the distractor confound. Affected main runs retain their original labels.
- Frequency: 384/384 runs (8 seeds × 8 frequencies × 6 methods), no failures.
- Curvature: 3 independent-population controls + 120 contact candidates using
  the same tanh prediction path; exact FP64 Hessians and full gradient checks.
- k=3 fallback was not triggered because arm-selective persistent content loss
  occurred in k=4/6 baseline runs. No visual datasets downloaded or training run.
- GPU execution remained on physical GPU 1; initial and post-study device queries
  are in workspace setup/. GPU 0 remained at 1 MiB in the observed queries.
- All code/review tests and matrix runs execute remotely. Local workspace is a
  review mirror; root PROGRESS.md and runs/ link to this notebook and run tree.

### Results and interpretation

| Biased initialization | SVReg object R² | MH object R² | Paired difference, 95% bootstrap |
|---|---:|---:|---|
| k=4, 20 seeds | 0.783 | 0.994 | +0.212 [0.094, 0.347] |
| k=6, 20 seeds | 0.892 | 0.994 | +0.103 [0.031, 0.190] |

Object retention rose from 65%/85% to 100%/100%. Single-horizon PEIRA and Slow
SVReg also reached about 0.994, so multi-horizon superiority is not established.
Frequency preservation met the predeclared criterion. Matched-initialization
contrasts had intervals touching zero; none of 40 joint contact candidates
passed full-gradient stationarity. The constructed population control has the
expected positive SVReg and negative PEIRA/joint object curvature. These control
results do not establish the full contact hypothesis. Recommendation: NO-GO for
that full hypothesis; return evidence for review before visual training.

### Final review disposition

- Precision, independent replica projections, first acquisition vs recovery,
  complete consumed-data fingerprints, embedded checkpoint contracts, matched
  initialization sensitivity, correct curvature architecture, and scientific
  decision criteria addressed. Regression checks: 7 RED failures → GREEN and
  3 decision-logic RED failures → GREEN. Final suite 45/45.
- Cache interruption concern regraded Important and fixed with atomic replacement
  and deterministic regeneration; its regression is included above.
- Set-aside empirical/runtime/environment/GPU checks now verified directly.
  Fork publication is the remaining external-access blocker.
- No deferred Minor findings remain from the code review.
- Presentation-only finalizer adds readable endpoint labels and distinguishes
  supported object readout improvement from unconfirmed initialization causality.
  No score, threshold, confidence interval or training-source digest changed.

### Remaining GitHub step

Branch: codex/mh-peira-svreg. Fork ChristianLin0420/SADL still returns 404.
GitHub connector has no fork action; remote gh and isolated browser are signed out;
no matching GitHub HTTPS credential is available locally. No credentials copied.
The prepared branch and evidence are committed locally on the research server;
fork creation and publication require the user's GitHub sign-in. Preserve this
branch and all run artifacts while awaiting that step.
