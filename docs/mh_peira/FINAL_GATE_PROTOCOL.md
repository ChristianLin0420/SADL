# Final synthetic rescue gate — frozen protocol

2026-12-12. Parent: bd525ddeeeee512cc88c9921059d06f3bc0233b4.
User authorization: implement a larger validation-selected donor bank and matched
SVReg/H1/MH rescue, returning evidence before visual training.

## Fixed design

- Candidate seeds 40–439 inclusive: 400 independent k=4 donor attempts, grouped
  in ascending cohorts of 20. No new k=6 or visual runs; earlier evidence stays
  unchanged. Reuse the original contact generator and training-only calibration.
- Donor SVReg: biased initialization, 2,000 updates, lr=.01, SVReg weight=1,
  batch 64, 17 frames, validation logging every 100 updates.
- Eligible iff initial validation object R²>=.7, and object R²<.7 with arm R²>=.7
  at both updates 1,900 and 2,000. Selection ignores test scores. Record every
  attempted seed and freeze the complete manifest before any continuation.
- Minimum 20 eligible donors for confirmatory interpretation. The fixed pool
  never expands based on donor yield or treatment outcomes. Use every eligible
  donor; no cherry-picking or dropping failed treatments. Any numerical failure
  is reported and blocks a positive gate decision until resolved.
- Continue selected replicas only, preserving model/predictor, Adam moments and
  step count. Retain each cohort's checkpoint sampling/projection RNG state;
  filtering changes subsequent draw shapes equally for all three treatments.
  Selected replicas remain independent; no cross-replica gradients/statistics.
- Matched treatments: SVReg, H1 PEIRA+SVReg, MH PEIRA+SVReg. All use 2,000
  further updates, lr=.003, SVReg=1, batch64, identical predictor, gradients
  through both temporal views, and matched sample/projection RNG states.
  PEIRA alpha=.1, ridge=.1, H1=(1), MH=(1,2,4,8), equal horizon weights;
  reset PEIRA EMA and schedule at intervention, as in the prior rescue study.
- No tuning on candidate seeds, validation rescue outcomes, or test scores.

## Outcomes and decision rules

Primary MH-versus-H1 family: paired final test object R² difference; paired
restricted validation recovery-time advantage (H1 time minus MH time); paired
final test arm R² difference. Use 10,000 paired donor-seed bootstrap resamples,
seed 24680, with two-sided 98.3333% intervals (Bonferroni for three endpoints;
familywise coverage at least 95% under the bootstrap approximation).

Recovery time is the confirming log of the first two consecutive validation
logs with object and arm R²>=.7. Set nonrecoveries to the 2,000-update censoring
limit; report recovery incidence separately. Final test readability with arm
retention is a distinct endpoint; donor test readability never selects the bank.

Meaningful MH benefit requires n>=20, no missing/failed selected treatment,
either object-R² lower bound >+.01 or recovery-time advantage lower bound
>100 updates, plus object-R² and arm-R² lower bounds >-.01. Geometry (effective
rank, stochastic-rollout jaggedness, arm-distance correlation) is descriptive,
not an alternative route to claim superiority after seeing the results.

Separate PEIRA-rescue replication gate: H1 minus continued SVReg object-R²
95% paired-bootstrap lower bound >+.05, H1 final test readability with arm
retention >=80%, and H1-minus-SVReg arm-R² 95% lower bound >-.01, n>=20.
These are conjunctive requirements. Also report MH versus SVReg descriptively.
No inference about general equivalence follows from failure of superiority.

No strict-saddle claim or fresh stationarity search in this gate. Prior nonlinear
stationarity nonconvergence remains a limitation. Visual training stays on hold
until review, regardless of either gate's result.

## Tasks and verification

1. Test bank completeness, validation-only selection, immutable freeze, exact
   replica/Adam slicing and matched RNG restoration before implementation.
2. Implement donor-only stage, freeze barrier, selected-only continuation stage,
   provenance checks and deterministic reporting. Test decision thresholds and
   pairing/missing-treatment rejection. Watch new tests fail then pass remotely.
3. One fresh whole-extension review before training; fix Important findings with
   regressions, run full suite, commit/freeze source and protocol.
4. Run all 400 donors remotely with CUDA_VISIBLE_DEVICES=1. Freeze/audit bank;
   then run all matched continuations. Preserve checkpoints and data remotely.
5. Audit completeness, checkpoint identities, optimizer steps, initial validation
   equality, final RNG equality, curves and report. Commit code/evidence, return
   CSV/JSON, uncertainty intervals, plots and recommendation for review.

## Execution ledger

Pre-flight: bank selection consumes donor validation curves, intervention consumes
the frozen selected checkpoint and RNG/Adam state, reporting consumes all selected
treatments. Reject incomplete bank, changed donor, changed data/source or missing
pair before allowing a positive decision.

Ruling: focus on k=4, the only dimension with eligible donors in the previous
round — improves the chance of an adequate bank, at the cost of no new k=6 claim.
Ruling: fixed 400 candidates and minimum 20 eligible donors — limits selection
flexibility, at the cost of compute and possible insufficient yield; 20 is an
adequacy threshold rather than a formal power guarantee.
Ruling: reuse frozen settings and train only eligible replicas after slicing
model/Adam state — isolates horizons and saves compute, at the cost of forgoing
retuning and changing draw shapes relative to continuing the unfiltered cohort.
All three treatments use the same new shapes and restored streams.

### Pre-training verification and review

- Initial four feature tests observed RED (missing module) → GREEN. Real sliced
  checkpoint continuation and changed-data rejection were then verified remotely.
- Fresh whole-extension review found one Critical report syntax error and three
  Important issues: incomplete/nonfinite validation acceptance; duplicated step-0
  resume snapshot; and insufficient authentication of recovery/baseline/method
  labels in the report audit. Each was reproduced by a failing regression before
  repair. Exact validation grids and finite scores are now required; recovery
  times are recomputed from checkpoint curves and exported labels authenticated.
- Full suite after the fix pass: 62 passed, three pre-existing test-only NumPy
  interoperability deprecations. No deferred Minor findings. The shared phase
  resume correction changes code only; prior committed results stay untouched.
- Reviewer declined to judge physical GPU assignment, realized yield, efficacy
  and actual interval coverage. Execution receipts and artifact checks will judge
  assignment/yield/efficacy; bootstrap coverage remains explicitly approximate.
- No stationarity or visual experiments are included in this gate.

### Completed evidence

- Frozen training source: f890cadf75d80a1e8d43a082b50fd6bac4cb1c4d.
  All 400 donor attempts completed; the validation-only bank contains 68 donors
  and was frozen before all 204 matched continuations. No pool expansion/tuning.
- The final artifact audit verifies the complete bank, parent and selected state
  identities, method/seed labels, Adam steps, matched final sampling streams,
  baseline scores and recovery times recomputed from complete finite curves.
  Initial validation probe differences after slicing were below 4e-7.
- Both PEIRA arms end with all 68 test-readable representations and all 68
  validation recoveries; continued SVReg has 25 final test-readable cases and
  33 two-log validation recoveries. Six selected donors were already readable
  on test at intervention, so the primary bank is validation-selected, not
  selected on held-out test failure.
- The predeclared rescue-replication gate passes. The predeclared meaningful-MH
  benefit gate fails: MH–H1 object delta is approximately 3.49e-6, with adjusted
  interval [-3.07e-8,6.99e-6], and logged confirmation-time advantage is zero.
- Training was confined to physical GPU 1 and it is idle after completion.
  Final remote suite: 62 passed, three pre-existing NumPy test deprecations.
  No new theory claim, visual downloads or visual training. Return for review.
