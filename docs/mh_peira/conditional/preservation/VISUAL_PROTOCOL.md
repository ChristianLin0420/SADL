# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

## Visual evaluation plan for review

**Status.** No visual training has been authorized in this round. The frozen synthetic comparison failed the prespecified .10 object effect size. This document defines the next evaluation if a visual study is later approved. It is a design proposal, not a registered or completed visual experiment.

### 1. Protect the comparison

- Start with Cube and PushT. Draw new parent training seeds. Reserve planning starts by episode before training, excluding previously used tasks. Keep training, anchor fitting, null calibration, probe fitting, development, model selection and final evaluation separated by episode. Only training episodes enter either teacher fold. Freeze IDs and file hashes.
- Compare H1, CPA, protected H1, protected CPA, protected shuffled history, H1 shuffled future, all-score preservation and continued SVReg under one common pre-intervention H1 parent per seed. Evaluate full-training Slow SVReg and CF-JEPA as separate architecture comparisons with their own validation budgets if implementations can be matched. Include a clean SVReg from-scratch reference. No shared early scores should be counted as independent seeds.
- Use the original one-GPU training path on physical GPU 0. Verify UUID before allocating a model. Keep update and data counts identical. Match total compute with an extended H1 run as a secondary comparison. Log memory, time, rank, decoder conditioning and violations. Never allow the teacher into inference. Record and report failures.
- Fit teacher variates only from images and strictly earlier commands. Keep phase and time-only controls. Correct history, history shift and future shift answer distinct questions. Use the same anchor for the protected arms. Preserve episode independence in score and decoder folds. Synthetic rank two must not be hard-coded for images.
- The supplied feature-level operator accepts explicit fold IDs. Before launch, test end-to-end gradients, encoder normalization, AMP, checkpoint restoration including teacher and dual state, overlap-free folds, inference parity and all-rank cases on development clips. An inactive constraint is a measured outcome.

### 2. Test each link from object to action

| Hypothesis | Intervention and measurement | Evidence against the claim |
|---|---|---|
| The object is accessible independently of the robot | Render valid paired states, hold other bodies, phase, camera and goal fixed. Vary Cube height separately from XY. Report supported interventions, occlusion, prior action and contact strata. On PushT translate the pusher or the block alone. | A raw improvement disappears after controlling for time, or robot readout deteriorates beyond margin. |
| Information survives projection and prediction | Report encoder, projection and action-conditioned predicted coordinates after one and five steps. Fit the predicted-code probe on observed projected codes. Track normalized displacement error, distance correlation and jaggedness. | Only the observed endpoint improves, or extra readout comes at a large geometric cost. |
| Scores improve physical choices | Freeze a common non-expert sequence bank and simulator state. Execute all candidates. Record coverage, regret versus best, disagreement and wins among disagreements. Use unconditional regret as the primary ranking endpoint. | Scores choose identical actions, or improvement comes only from changed coverage. |
| Physical performance improves | Run paired standard CEM first. Freeze 160 candidates, eight rounds, 16 elites, 25 planned actions, five executed and 50 maximum commands for Cube. Score first entry within 4 cm. Run a separate paired fixed-router condition, including its supervised cost. | Only the router improves or lower-target performance falls. |
| Transfer holds | Repeat on independent PushT goals with its original success definition and frozen CEM. Reacher and TwoRoom follow only for a broader generalization claim. | Domain-specific gain must be described at that scope. |

Independent vertical variation may be infeasible at a fixed gripper pose under rigid contact. Report feasible strata and unsupported pairs. Never substitute phase-correlated vertical motion for this intervention. Re-execute fallback trajectories with recorded commands from identical initial states and RNGs. Compare action hashes, first divergent command, state tolerance and outcome. Keep any failure visible.

### 3. Statistical design

Run a separate development pilot with at least five parent seeds and 32 goals per direction. Estimate variance of paired success differences across parents, goals and their interaction. For a crossed design the first approximation for the variance is parent variance divided by parent count plus goal variance divided by goal count plus interaction variance divided by the product. Simulate joint power with paired pilot residuals, preserving shared seeds across goal directions. Freeze a design for at least 80% joint power and state sensitivity to estimated variance. If the affordable design falls short, label estimates exploratory. The three historical parents cannot determine a reliable sample size.

Evaluate protected CPA minus each matched reference. For Cube require a balanced standard-CEM improvement of at least five percentage points over SVReg, a positive lift contrast versus H1, a positive simultaneous lower endpoint versus protected history shuffle, and a lower-target noninferiority lower endpoint above −3 points. Require a reduction of physical regret versus protected H1, independent PushT confirmation and protection of arm readout and geometry. Prespecify task-specific geometric and PushT margins using only the pilot before launching confirmation. Use familywise correction across declared primary comparisons. Cross-resample training seeds and goals, preserve within-goal pairing and use the same parent draw across directions. Report raw discordance counts and show every seed.

If prediction falls while observation improves, place a single matched multi-step prediction intervention in a separate experiment with both H1 and CPA. Keep the primary result unchanged. Only assign a model-specific effect when the method comparison under fixed search supports it.

### 4. What is already verified

The [evaluation adapter](../../../../experiments/preservation/downstream.py) checks complete matched support and identical bank best distances, then calculates paired choice, regret, routed interaction and success contrasts. [Historical dry run](evidence/historical_dry_run.csv) reproduces all 24 previous standard/routed success contrasts across four references, three success measures and two planners. These are historical unprotected models. Reuse of the adapter on a new bank requires identical physical candidates, goal IDs and direction metadata and prior validation of trajectory and action hashes. No new planner calls or image training were made.
