# Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment

## Confirmation contract

Freeze on December 18, 2026 after development, before training any confirmation
seed. Keep 7000–7015 for validation and use 8100–8131 for calibration. See
DESIGN.md for the first attempt whose IDs overlapped prior work. At .03, the
new maximum positive gap was .01399215. Lock .015 for all checked arms
and tight dual arms, .03 for original dual arms and the audit threshold.
Use 7200 onward in one vectorized batch per environment, with n in policy.json
(at least 128, 80% Gaussian planning power for .03 paired matched effects at
the worst pilot SD, Bonferroni for seven). At n=128, two failures allowed.
Use the same seed IDs across conditions. No independence across conditions.

- Width three, common 150 H1 prefix, 450 decisions, batch 24, Adam .003, fixed
  data and projection stream, final checkpoint, usual 12-fit and 12-test episodes.
  Candidate CheckCPA uses all code channels and checked steps. All protects
  every teacher score with the same checked solver. Use two disjoint 32-episode
  training folds from offset 4M for alternating decoder fit and scoring. Decoder
  zero and its fit intercept alone determine the final .03 test event. Projection
  target .98 times training tolerance, two sweeps, up to 12 halvings and full
  Adam rollback. Flag stalled if at least 5% fully rejected. Fail the decision
  on missing or invalid runs, count stalls and candidate held-out errors above
  .03 as failures. Require one-sided Clopper–Pearson 95% upper limit below .05.
- Require original object +.10 vs H1, all five lower limits positive (H1,
  CheckH1, CheckShuffle, Shuffle, SV, 99% two-sided paired percentile
  intervals), 95% one-sided arm lower limit above −.05, nondecreasing joint
  success at k=3, within five percentage points for k=4 biased and k=6 standard,
  and positive mean five-command prediction difference. Also require arm distance
  Spearman lower one-sided 95% difference above −.05 and positive mean object
  effect versus H1 with each independent nested fit on 256 fresh evaluation
  episodes. Use offsets 13M for nested fitting, 12M for evaluation. Oracle and
  support slack are descriptive. Report k=4 persistent distractors separately.
- Fixed 450-step validation policy grid and weights in policy.json. For each
  arm floor show best eligible individual method within each family, plus
  the validation-maximizing linear interpolation between bracketing endpoints.
  The focal checked, All and dual lines must include their designated focal
  member. No extrapolation. This compares expected scores of randomized choices
  of entire runs. No seedwise mixing of codes. At .965 compare candidate
  against seven policies. Require absolute test mean arm mismatch at most .01
  for each pair and all object lower limits positive at two-sided Bonferroni
  family .05. Report unadjusted endpoint contrasts as well. Interpolation
  is validation-matched in expectation, never a guarantee of matched test arms.
- Use 10,000 paired training-seed bootstrap draws at 24680. For factorial
  contrasts use tight dual at the same .015 as checked. Compare CPA versus
  residual CPA, checked versus dual, their difference of differences, checked
  residual H1, correct versus shuffled, All versus selective, fixed rank and
  random anchors. Additional H1 compute uses the observed continuation time
  ratio including setup, clipped at five times. Record actual timings.
- Archive and earlier fresh bank are both reused, with validation curves
  and final test at 600. Report normalized validation deficit over 0–100,
  second consecutive joint success and terminal readability. No speed claim.
  These diagnostics have no decision weight. No visual training is authorized
  in this study. Require all decision conditions before recommending it.
